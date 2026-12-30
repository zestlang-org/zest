//! Thin `.zig` AST extractor bridging `std.zig.Ast` (for both `.zig` and `.zest`
//! files) into the pure Core Zest `doc_model.DocStore`.
//!
//! Why: `std.zig.Ast` parsing and filesystem-relative import resolution are the only
//! parts of `zest_doc` that need `.zig`; all querying, terminal formatting, Markdown
//! emission, and HTML generation live in `-fzest`-verified `.zest` modules.
//!
//! How:
//! - Parses each file with `.is_zest = std.mem.endsWith(u8, path, ".zest")` so
//!   contextual `.zest` `interface { ... }` declarations parse natively.
//! - Extracts `//!` module overviews, contiguous `///` doc comments directly above
//!   declarations, exact 1-based `line`/`end_line` locations, body-stripped signatures,
//!   generic type constructors (`pub fn Foo(...) type` returning a container),
//!   `@import("rel.zig")` submodules / re-exports, and `test "example: <Target> ..."` blocks.

const std = @import("std");
const Ast = std.zig.Ast;
const Allocator = std.mem.Allocator;
const model = @import("doc_model.zest");
const DocStore = model.DocStore;
const SymbolKind = model.SymbolKind;

/// Options controlling extraction of one source file into a `DocStore`.
pub const ExtractOptions = struct {
    /// Canonical dot-separated import path (e.g. `"std.zest"`, `"std.zest.gpu.trace"`).
    import_path: []const u8,
    /// Repo-relative (or display) path recorded in `[src: path:line]` badges.
    src_path: []const u8,
    /// When `true`, extract non-`pub` internal declarations as well (`-u`).
    include_unexported: bool = false,
};

/// Result of extracting one file: the new package index plus any discovered local
/// `@import("rel.{zig,zest}")` paths normalized relative to the workspace root.
pub const ExtractResult = struct {
    pkg_idx: u32,
    discovered_imports: std.ArrayList([]u8),

    pub fn deinit(self: *ExtractResult, gpa: Allocator) void {
        for (self.discovered_imports.items) |p| gpa.free(p);
        self.discovered_imports.deinit(gpa);
    }
};

/// Parses `source` (sentinel-terminated) and appends its package, symbols, and
/// `test "example: ..."` blocks into `store`.
pub fn extractSource(
    gpa: Allocator,
    store: *DocStore,
    source: [:0]const u8,
    opts: ExtractOptions,
) !ExtractResult {
    const is_zest = std.mem.endsWith(u8, opts.src_path, ".zest");
    var tree = try Ast.parse(gpa, source, .{ .is_zest = is_zest });
    defer tree.deinit(gpa);

    var overview_buf: std.ArrayList(u8) = .empty;
    defer overview_buf.deinit(gpa);
    try collectContainerDocComment(gpa, &tree, &overview_buf);

    const pkg_idx = try store.addPackage(gpa, opts.import_path, opts.src_path, overview_buf.items);
    var res: ExtractResult = .{
        .pkg_idx = pkg_idx,
        .discovered_imports = .empty,
    };
    errdefer res.deinit(gpa);

    var ctx: Extractor = .{
        .gpa = gpa,
        .tree = &tree,
        .store = store,
        .pkg_idx = pkg_idx,
        .src_path = opts.src_path,
        .include_unexported = opts.include_unexported,
        .discovered_imports = &res.discovered_imports,
        .line_table = try buildLineTable(gpa, source),
        .submod_imports = .empty,
    };
    defer gpa.free(ctx.line_table);
    defer ctx.deinitSubmodImports();

    for (tree.rootDecls()) |decl| {
        try ctx.visitDecl(decl, model.no_index, false);
    }

    store.finishPackage(pkg_idx);
    return res;
}

/// Extracts the exact source lines `[start_line, end_line]` (1-based, inclusive)
/// from `source` for `zest_doc -src`.
pub fn sliceSourceLines(source: []const u8, start_line: u32, end_line: u32) []const u8 {
    if (start_line == 0 or source.len == 0) return "";
    const target_start = start_line;
    const target_end = if (end_line >= start_line) end_line else start_line;

    var cur_line: u32 = 1;
    var start_byte: usize = 0;
    var found_start = (target_start == 1);
    var end_byte: usize = source.len;

    for (source, 0..) |ch, i| {
        if (ch == '\n') {
            if (cur_line == target_end) {
                end_byte = i;
                break;
            }
            cur_line += 1;
            if (!found_start and cur_line == target_start) {
                start_byte = i + 1;
                found_start = true;
            }
        }
    }
    if (!found_start or start_byte > end_byte) return "";
    return source[start_byte..end_byte];
}

const Extractor = struct {
    gpa: Allocator,
    tree: *const Ast,
    store: *DocStore,
    pkg_idx: u32,
    src_path: []const u8,
    include_unexported: bool,
    discovered_imports: *std.ArrayList([]u8),
    /// Byte offset of the start of each 1-based line (`line_table[0] == 0`).
    line_table: []usize,
    /// Maps local `const alias = @import("...")` identifier names to normalized paths.
    submod_imports: std.StringHashMapUnmanaged([]u8),

    fn deinitSubmodImports(self: *Extractor) void {
        var it = self.submod_imports.valueIterator();
        while (it.next()) |v| self.gpa.free(v.*);
        self.submod_imports.deinit(self.gpa);
    }

    fn lineOfOffset(self: *const Extractor, offset: usize) u32 {
        // Binary search for the largest index `i` with `line_table[i] <= offset`.
        var lo: usize = 0;
        var hi: usize = self.line_table.len;
        while (lo + 1 < hi) {
            const mid = lo + (hi - lo) / 2;
            if (self.line_table[mid] <= offset) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        return @intCast(lo + 1);
    }

    fn lineOfToken(self: *const Extractor, tok: Ast.TokenIndex) u32 {
        return self.lineOfOffset(self.tree.tokenStart(tok));
    }

    fn visitDecl(self: *Extractor, node: Ast.Node.Index, parent_idx: u32, inside_interface: bool) Allocator.Error!void {
        const tag = self.tree.nodeTag(node);
        switch (tag) {
            .test_decl => {
                if (parent_idx == model.no_index) {
                    try self.visitTestExample(node);
                }
            },
            .global_var_decl, .local_var_decl, .aligned_var_decl, .simple_var_decl => {
                try self.visitVarDecl(node, parent_idx, inside_interface);
            },
            .fn_decl => {
                const proto_node = self.tree.nodeData(node).node_and_node[0];
                const body_node = self.tree.nodeData(node).node_and_node[1];
                try self.visitFnDecl(node, proto_node, body_node, parent_idx, inside_interface);
            },
            .fn_proto, .fn_proto_multi, .fn_proto_one, .fn_proto_simple => {
                try self.visitFnProtoOnly(node, parent_idx, inside_interface);
            },
            else => {},
        }
    }

    fn visitVarDecl(self: *Extractor, node: Ast.Node.Index, parent_idx: u32, _: bool) !void {
        const decl = self.tree.fullVarDecl(node) orelse return;
        const is_pub = decl.visib_token != null;
        if (!is_pub and !self.include_unexported) return;

        const name_tok = decl.ast.mut_token + 1;
        if (self.tree.tokenTag(name_tok) != .identifier) return;
        const name = self.tree.tokenSlice(name_tok);
        const is_const = self.tree.tokenTag(decl.ast.mut_token) == .keyword_const;

        const first_tok = self.tree.firstToken(node);
        const last_tok = self.tree.lastToken(node);
        const start_line = self.lineOfToken(first_tok);
        const end_line = self.lineOfToken(last_tok);

        var doc_buf: std.ArrayList(u8) = .empty;
        defer doc_buf.deinit(self.gpa);
        try self.collectDocCommentBefore(first_tok, &doc_buf);

        var target_import_buf: std.ArrayList(u8) = .empty;
        defer target_import_buf.deinit(self.gpa);
        var target_name_buf: std.ArrayList(u8) = .empty;
        defer target_name_buf.deinit(self.gpa);

        const init_node = decl.ast.init_node.unwrap();
        var kind: SymbolKind = if (is_const) .constant else .variable;
        var container_node: ?Ast.Node.Index = null;

        if (is_const and init_node != null) {
            const init_idx = init_node.?;
            if (self.extractImportPath(init_idx)) |raw_imp| {
                kind = .submodule;
                try self.resolveLocalImport(raw_imp, &target_import_buf);
                if (parent_idx == model.no_index and target_import_buf.items.len > 0) {
                    const dup = try self.gpa.dupe(u8, target_import_buf.items);
                    errdefer self.gpa.free(dup);
                    const gop = try self.submod_imports.getOrPut(self.gpa, name);
                    if (gop.found_existing) self.gpa.free(gop.value_ptr.*);
                    gop.value_ptr.* = dup;
                }
            } else if (try self.extractReexport(init_idx, &target_import_buf, &target_name_buf)) {
                kind = .reexport;
            } else if (self.isInterfaceDecl(init_idx)) {
                kind = .interface_decl;
                container_node = init_idx;
            } else if (self.isContainerDecl(init_idx)) {
                kind = .type_decl;
                container_node = init_idx;
            }
        }

        var sig_buf: std.ArrayList(u8) = .empty;
        defer sig_buf.deinit(self.gpa);
        if (container_node) |cnode| {
            try self.buildContainerSignature(first_tok, cnode, kind, &sig_buf);
        } else {
            try self.buildRawNodeText(first_tok, last_tok, true, &sig_buf);
        }

        const sym_idx = try self.store.addSymbol(self.gpa, .{
            .pkg_idx = self.pkg_idx,
            .parent_idx = parent_idx,
            .kind = kind,
            .is_pub = is_pub,
            .name = name,
            .signature = sig_buf.items,
            .doc = doc_buf.items,
            .src_path = self.src_path,
            .line = start_line,
            .end_line = end_line,
            .target_import = target_import_buf.items,
            .target_name = target_name_buf.items,
        });

        // Recurse into struct/enum/union/opaque/interface members so methods appear under the type.
        if (container_node) |cnode| {
            var buf: [2]Ast.Node.Index = undefined;
            if (self.tree.fullContainerDecl(&buf, cnode)) |cdecl| {
                const is_iface = (kind == .interface_decl);
                for (cdecl.ast.members) |member| {
                    try self.visitDecl(member, sym_idx, is_iface);
                }
            }
        }
    }

    fn visitFnDecl(
        self: *Extractor,
        fn_node: Ast.Node.Index,
        proto_node: Ast.Node.Index,
        body_node: Ast.Node.Index,
        parent_idx: u32,
        inside_interface: bool,
    ) !void {
        var proto_buf: [1]Ast.Node.Index = undefined;
        const proto = self.tree.fullFnProto(&proto_buf, proto_node) orelse return;
        const name_tok = proto.name_token orelse return;
        const is_pub = proto.visib_token != null or inside_interface;
        if (!is_pub and !self.include_unexported) return;

        const name = self.tree.tokenSlice(name_tok);
        const first_tok = self.tree.firstToken(proto_node);
        const proto_last_tok = self.tree.lastToken(proto_node);
        const fn_last_tok = self.tree.lastToken(fn_node);

        var doc_buf: std.ArrayList(u8) = .empty;
        defer doc_buf.deinit(self.gpa);
        try self.collectDocCommentBefore(first_tok, &doc_buf);

        var sig_buf: std.ArrayList(u8) = .empty;
        defer sig_buf.deinit(self.gpa);
        try self.buildRawNodeText(first_tok, proto_last_tok, false, &sig_buf);

        // Detect Go-style generic type constructors: `pub fn SlotMap(comptime T: type) type { return struct { ... }; }`
        // (including nested generic types such as `Uring.TaskHandle(comptime T: type) type`).
        const returned_container = self.findReturnedContainer(proto, body_node);
        const kind: SymbolKind = if (returned_container != null)
            .type_decl
        else if (parent_idx != model.no_index)
            .method
        else
            .function;

        const sym_idx = try self.store.addSymbol(self.gpa, .{
            .pkg_idx = self.pkg_idx,
            .parent_idx = parent_idx,
            .kind = kind,
            .is_pub = is_pub,
            .name = name,
            .signature = sig_buf.items,
            .doc = doc_buf.items,
            .src_path = self.src_path,
            .line = self.lineOfToken(first_tok),
            .end_line = self.lineOfToken(fn_last_tok),
        });

        if (returned_container) |cnode| {
            var cbuf: [2]Ast.Node.Index = undefined;
            if (self.tree.fullContainerDecl(&cbuf, cnode)) |cdecl| {
                for (cdecl.ast.members) |member| {
                    try self.visitDecl(member, sym_idx, false);
                }
            }
        }
    }

    fn visitFnProtoOnly(
        self: *Extractor,
        proto_node: Ast.Node.Index,
        parent_idx: u32,
        inside_interface: bool,
    ) !void {
        var proto_buf: [1]Ast.Node.Index = undefined;
        const proto = self.tree.fullFnProto(&proto_buf, proto_node) orelse return;
        const name_tok = proto.name_token orelse return;
        const is_pub = proto.visib_token != null or inside_interface;
        if (!is_pub and !self.include_unexported) return;

        const first_tok = self.tree.firstToken(proto_node);
        const last_tok = self.tree.lastToken(proto_node);

        var doc_buf: std.ArrayList(u8) = .empty;
        defer doc_buf.deinit(self.gpa);
        try self.collectDocCommentBefore(first_tok, &doc_buf);

        var sig_buf: std.ArrayList(u8) = .empty;
        defer sig_buf.deinit(self.gpa);
        try self.buildRawNodeText(first_tok, last_tok, true, &sig_buf);

        _ = try self.store.addSymbol(self.gpa, .{
            .pkg_idx = self.pkg_idx,
            .parent_idx = parent_idx,
            .kind = if (parent_idx != model.no_index) .method else .function,
            .is_pub = is_pub,
            .name = self.tree.tokenSlice(name_tok),
            .signature = sig_buf.items,
            .doc = doc_buf.items,
            .src_path = self.src_path,
            .line = self.lineOfToken(first_tok),
            .end_line = self.lineOfToken(last_tok),
        });
    }

    fn visitTestExample(self: *Extractor, test_node: Ast.Node.Index) !void {
        const data = self.tree.nodeData(test_node).opt_token_and_node;
        const name_tok = data[0].unwrap() orelse return;
        const body_node = data[1];

        const tok_tag = self.tree.tokenTag(name_tok);
        if (tok_tag != .string_literal) return;
        const raw_lit = self.tree.tokenSlice(name_tok);
        if (raw_lit.len < 2 or raw_lit[0] != '"' or raw_lit[raw_lit.len - 1] != '"') return;
        const test_name = std.mem.trim(u8, raw_lit[1 .. raw_lit.len - 1], " \t");

        const prefix = "example:";
        if (!std.mem.startsWith(u8, test_name, prefix)) return;

        var target_name: []const u8 = "";
        var title: []const u8 = "Example";
        var unesc_buf: std.ArrayList(u8) = .empty;
        defer unesc_buf.deinit(self.gpa);
        const decoded_name = try unescapeBasicLiteral(self.gpa, test_name, &unesc_buf);
        const after_prefix = std.mem.trim(u8, decoded_name[prefix.len..], " \t");
        if (after_prefix.len > 0) {
            if (std.mem.indexOfAny(u8, after_prefix, " \t")) |sp| {
                target_name = after_prefix[0..sp];
                const rest = std.mem.trim(u8, after_prefix[sp..], " \t-:");
                if (rest.len > 0) title = rest;
            } else {
                target_name = after_prefix;
                title = after_prefix;
            }
        }

        const first_tok = self.tree.firstToken(test_node);
        const body_first = self.tree.firstToken(body_node);
        const body_last = self.tree.lastToken(body_node);

        // Extract inner body inside `{ ... }` and dedent cleanly.
        const open_start = self.tree.tokenStart(body_first);
        const close_start = self.tree.tokenStart(body_last);
        const inner_start = if (self.tree.tokenTag(body_first) == .l_brace and open_start + 1 <= self.tree.source.len)
            open_start + 1
        else
            open_start;
        const inner_end = if (close_start >= inner_start) close_start else inner_start;
        const raw_body = self.tree.source[inner_start..inner_end];

        var dedented: std.ArrayList(u8) = .empty;
        defer dedented.deinit(self.gpa);
        try dedentBlock(self.gpa, raw_body, &dedented);
        if (std.mem.trim(u8, dedented.items, " \t\r\n").len == 0) return;

        _ = try self.store.addExample(self.gpa, .{
            .pkg_idx = self.pkg_idx,
            .target_name = target_name,
            .title = title,
            .code = dedented.items,
            .src_path = self.src_path,
            .line = self.lineOfToken(first_tok),
            .end_line = self.lineOfToken(body_last),
        });
    }

    fn isContainerDecl(self: *const Extractor, node: Ast.Node.Index) bool {
        return switch (self.tree.nodeTag(node)) {
            .container_decl,
            .container_decl_trailing,
            .container_decl_two,
            .container_decl_two_trailing,
            .container_decl_arg,
            .container_decl_arg_trailing,
            => true,
            else => false,
        };
    }

    fn isInterfaceDecl(self: *const Extractor, node: Ast.Node.Index) bool {
        if (!self.isContainerDecl(node)) return false;
        const main_tok = self.tree.nodeMainToken(node);
        return self.tree.tokenTag(main_tok) == .identifier and
            std.mem.eql(u8, self.tree.tokenSlice(main_tok), "interface");
    }

    /// Finds the returned `struct`/`enum`/`union`/`opaque` inside a generic type constructor
    /// like `pub fn SlotMap(comptime T: type) type { return struct { ... }; }`.
    fn findReturnedContainer(
        self: *const Extractor,
        proto: Ast.full.FnProto,
        body_node: Ast.Node.Index,
    ) ?Ast.Node.Index {
        const ret_node = proto.ast.return_type.unwrap() orelse return null;
        if (self.tree.nodeTag(ret_node) != .identifier) return null;
        if (!std.mem.eql(u8, self.tree.tokenSlice(self.tree.nodeMainToken(ret_node)), "type")) return null;

        var stmts_buf: [2]Ast.Node.Index = undefined;
        const stmts = self.tree.blockStatements(&stmts_buf, body_node) orelse return null;
        for (stmts) |stmt| {
            if (self.tree.nodeTag(stmt) != .@"return") continue;
            const ret_expr = self.tree.nodeData(stmt).opt_node.unwrap() orelse continue;
            if (self.isContainerDecl(ret_expr)) return ret_expr;
            // Handle `return blk: { ... break :blk struct { ... }; };`
            if (self.tree.nodeTag(ret_expr) == .block or
                self.tree.nodeTag(ret_expr) == .block_semicolon or
                self.tree.nodeTag(ret_expr) == .block_two or
                self.tree.nodeTag(ret_expr) == .block_two_semicolon)
            {
                var inner_buf: [2]Ast.Node.Index = undefined;
                if (self.tree.blockStatements(&inner_buf, ret_expr)) |inner| {
                    for (inner) |istmt| {
                        if (self.tree.nodeTag(istmt) != .@"break") continue;
                        const brk_val = self.tree.nodeData(istmt).opt_token_and_opt_node[1].unwrap() orelse continue;
                        if (self.isContainerDecl(brk_val)) return brk_val;
                    }
                }
            }
        }
        return null;
    }

    /// If `node` is `@import("rel.zig")` or `@import("rel.zest")`, returns the raw path string.
    fn extractImportPath(self: *const Extractor, node: Ast.Node.Index) ?[]const u8 {
        var params_buf: [2]Ast.Node.Index = undefined;
        const params = self.tree.builtinCallParams(&params_buf, node) orelse return null;
        if (params.len != 1) return null;
        const main_tok = self.tree.nodeMainToken(node);
        if (!std.mem.eql(u8, self.tree.tokenSlice(main_tok), "@import")) return null;
        const arg_node = params[0];
        if (self.tree.nodeTag(arg_node) != .string_literal) return null;
        const lit = self.tree.tokenSlice(self.tree.nodeMainToken(arg_node));
        if (lit.len < 2 or lit[0] != '"' or lit[lit.len - 1] != '"') return null;
        return lit[1 .. lit.len - 1];
    }

    /// Recognizes `@import("rel.zig").Foo` or `@import("rel.zig").Foo.Bar` re-exports.
    fn extractReexport(
        self: *Extractor,
        node: Ast.Node.Index,
        out_import: *std.ArrayList(u8),
        out_member: *std.ArrayList(u8),
    ) !bool {
        if (self.tree.nodeTag(node) != .field_access) return false;
        var segs: std.ArrayList([]const u8) = .empty;
        defer segs.deinit(self.gpa);

        var cur = node;
        while (self.tree.nodeTag(cur) == .field_access) {
            const pair = self.tree.nodeData(cur).node_and_token;
            try segs.append(self.gpa, self.tree.tokenSlice(pair[1]));
            cur = pair[0];
        }
        if (self.extractImportPath(cur)) |raw_imp| {
            try self.resolveLocalImport(raw_imp, out_import);
        } else if (self.tree.nodeTag(cur) == .identifier) {
            const ident = self.tree.tokenSlice(self.tree.nodeMainToken(cur));
            const target_path = self.submod_imports.get(ident) orelse return false;
            try out_import.appendSlice(self.gpa, target_path);
        } else {
            return false;
        }

        var i = segs.items.len;
        while (i > 0) {
            i -= 1;
            if (out_member.items.len > 0) try out_member.append(self.gpa, '.');
            try out_member.appendSlice(self.gpa, segs.items[i]);
        }
        return true;
    }

    /// Resolves a relative `@import("...")` against `self.src_path`'s directory and
    /// records local `.zig`/`.zest` file imports for recursive discovery.
    fn resolveLocalImport(self: *Extractor, raw_imp: []const u8, out_resolved: *std.ArrayList(u8)) !void {
        if (!std.mem.endsWith(u8, raw_imp, ".zig") and !std.mem.endsWith(u8, raw_imp, ".zest")) {
            try out_resolved.appendSlice(self.gpa, raw_imp);
            return;
        }
        const dir = std.fs.path.dirname(self.src_path) orelse "";
        const joined = if (dir.len == 0)
            try self.gpa.dupe(u8, raw_imp)
        else
            try std.fs.path.join(self.gpa, &.{ dir, raw_imp });
        defer self.gpa.free(joined);

        const norm = try normalizeRelPath(self.gpa, joined);
        errdefer self.gpa.free(norm);
        try out_resolved.appendSlice(self.gpa, norm);
        try self.discovered_imports.append(self.gpa, norm);
    }

    fn collectDocCommentBefore(self: *const Extractor, first_tok: Ast.TokenIndex, out: *std.ArrayList(u8)) !void {
        if (first_tok == 0) return;
        var start = first_tok;
        while (start > 0 and self.tree.tokenTag(start - 1) == .doc_comment) {
            start -= 1;
        }
        var tok = start;
        while (tok < first_tok) : (tok += 1) {
            const raw = self.tree.tokenSlice(tok);
            const stripped = stripDocPrefix(raw, "///");
            if (out.items.len > 0) try out.append(self.gpa, '\n');
            try out.appendSlice(self.gpa, stripped);
        }
    }

    fn buildContainerSignature(
        self: *const Extractor,
        first_tok: Ast.TokenIndex,
        cnode: Ast.Node.Index,
        kind: SymbolKind,
        out: *std.ArrayList(u8),
    ) !void {
        const main_tok = self.tree.nodeMainToken(cnode);
        const start_byte = self.tree.tokenStart(first_tok);
        // Walk forward from `main_tok` to the container's opening `{` so `enum(u8)`,
        // `packed struct(u32)`, and `union(Tag)` retain their full type headers.
        var brace_tok = main_tok;
        const limit = @min(self.tree.lastToken(cnode), self.tree.tokens.len);
        while (brace_tok <= limit) : (brace_tok += 1) {
            if (self.tree.tokenTag(brace_tok) == .l_brace) break;
        }
        const sig_end = if (brace_tok <= limit and self.tree.tokenTag(brace_tok) == .l_brace)
            self.tree.tokenStart(brace_tok)
        else
            self.tree.tokenStart(main_tok) + self.tree.tokenSlice(main_tok).len;
        if (sig_end > start_byte) {
            try out.appendSlice(self.gpa, std.mem.trim(u8, self.tree.source[start_byte..sig_end], " \t\r\n"));
        } else {
            try out.appendSlice(self.gpa, kind.label());
        }
    }

    fn buildRawNodeText(
        self: *const Extractor,
        first_tok: Ast.TokenIndex,
        last_tok: Ast.TokenIndex,
        strip_semicolon: bool,
        out: *std.ArrayList(u8),
    ) !void {
        const start_byte = self.tree.tokenStart(first_tok);
        const end_byte = self.tree.tokenStart(last_tok) + self.tree.tokenSlice(last_tok).len;
        var slice = std.mem.trim(u8, self.tree.source[start_byte..end_byte], " \t\r\n");
        if (strip_semicolon and slice.len > 0 and slice[slice.len - 1] == ';') {
            slice = std.mem.trimEnd(u8, slice[0 .. slice.len - 1], " \t\r\n");
        }
        try out.appendSlice(self.gpa, slice);
    }
};

/// Collects leading `//!` container doc comments at the top of a file.
fn collectContainerDocComment(gpa: Allocator, tree: *const Ast, out: *std.ArrayList(u8)) !void {
    var tok: Ast.TokenIndex = 0;
    while (tok < tree.tokens.len) : (tok += 1) {
        if (tree.tokenTag(tok) != .container_doc_comment) break;
        const stripped = stripDocPrefix(tree.tokenSlice(tok), "//!");
        if (out.items.len > 0) try out.append(gpa, '\n');
        try out.appendSlice(gpa, stripped);
    }
}

fn stripDocPrefix(raw: []const u8, prefix: []const u8) []const u8 {
    var s = raw;
    if (std.mem.startsWith(u8, s, prefix)) s = s[prefix.len..];
    if (s.len > 0 and s[0] == ' ') s = s[1..];
    return std.mem.trimEnd(u8, s, " \t\r");
}

fn buildLineTable(gpa: Allocator, source: []const u8) ![]usize {
    var table: std.ArrayList(usize) = .empty;
    errdefer table.deinit(gpa);
    try table.append(gpa, 0);
    for (source, 0..) |ch, i| {
        if (ch == '\n') try table.append(gpa, i + 1);
    }
    return table.toOwnedSlice(gpa);
}

/// Normalizes POSIX/Windows separators and resolves `.` / `..` segments cleanly,
/// preserving leading `/` for POSIX absolute paths.
pub fn normalizeRelPath(gpa: Allocator, raw: []const u8) ![]u8 {
    const is_abs = raw.len > 0 and (raw[0] == '/' or raw[0] == '\\');
    var parts: std.ArrayList([]const u8) = .empty;
    defer parts.deinit(gpa);

    var it = std.mem.tokenizeAny(u8, raw, "/\\");
    while (it.next()) |seg| {
        if (std.mem.eql(u8, seg, ".")) continue;
        if (std.mem.eql(u8, seg, "..")) {
            if (parts.items.len > 0 and !std.mem.eql(u8, parts.items[parts.items.len - 1], "..")) {
                _ = parts.pop();
            } else if (!is_abs) {
                try parts.append(gpa, seg);
            }
        } else {
            try parts.append(gpa, seg);
        }
    }

    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    if (is_abs) try out.append(gpa, '/');
    for (parts.items, 0..) |seg, i| {
        if (i > 0) try out.append(gpa, '/');
        try out.appendSlice(gpa, seg);
    }
    return out.toOwnedSlice(gpa);
}

fn unescapeBasicLiteral(gpa: Allocator, raw: []const u8, out: *std.ArrayList(u8)) ![]const u8 {
    var i: usize = 0;
    while (i < raw.len) : (i += 1) {
        if (raw[i] == '\\' and i + 1 < raw.len) {
            i += 1;
            const ch: u8 = switch (raw[i]) {
                'n' => '\n',
                'r' => '\r',
                't' => '\t',
                '"' => '"',
                '\\' => '\\',
                else => raw[i],
            };
            try out.append(gpa, ch);
        } else {
            try out.append(gpa, raw[i]);
        }
    }
    return out.items;
}

fn dedentBlock(gpa: Allocator, raw: []const u8, out: *std.ArrayList(u8)) !void {
    const trimmed_outer = std.mem.trim(u8, raw, "\r\n");
    if (trimmed_outer.len == 0) return;

    var min_indent: usize = std.math.maxInt(usize);
    var line_it = std.mem.splitScalar(u8, trimmed_outer, '\n');
    while (line_it.next()) |line| {
        const stripped = std.mem.trimEnd(u8, line, " \t\r");
        if (stripped.len == 0) continue;
        var indent: usize = 0;
        while (indent < stripped.len and (stripped[indent] == ' ' or stripped[indent] == '\t')) : (indent += 1) {}
        if (indent < min_indent) min_indent = indent;
    }
    if (min_indent == std.math.maxInt(usize)) min_indent = 0;

    line_it = std.mem.splitScalar(u8, trimmed_outer, '\n');
    var first = true;
    while (line_it.next()) |line| {
        if (!first) try out.append(gpa, '\n');
        first = false;
        const stripped = std.mem.trimEnd(u8, line, " \t\r");
        if (stripped.len >= min_indent) {
            try out.appendSlice(gpa, stripped[min_indent..]);
        } else {
            try out.appendSlice(gpa, stripped);
        }
    }
}

test "extract: interfaces, generic type constructors, re-exports, and examples" {
    const gpa = std.testing.allocator;
    const src: [:0]const u8 =
        \\//! Safe demo module.
        \\//!
        \\//! Extended details.
        \\
        \\/// Re-exported handle type.
        \\pub const Handle = @import("zest/slot_map.zest").Handle;
        \\
        \\/// Submodule namespace.
        \\pub const gpu = @import("zest/gpu.zig");
        \\
        \\/// Go-style structural reader interface.
        \\pub const Reader = interface {
        \\    /// Reads bytes into `dst`.
        \\    fn read(self: *Self, dst: []u8) usize;
        \\};
        \\
        \\/// Growable generational arena.
        \\pub fn SlotMap(comptime T: type) type {
        \\    return struct {
        \\        const Self = @This();
        \\        /// Inserts a value and returns its handle.
        \\        pub fn insert(self: *Self, val: T) u32 {
        \\            _ = self;
        \\            _ = val;
        \\            return 1;
        \\        }
        \\    };
        \\}
        \\
        \\/// Internal helper hidden without -u.
        \\fn helper() void {}
        \\
        \\test "example: SlotMap.insert Basic insert" {
        \\    var m = SlotMap(u32){};
        \\    _ = m.insert(42);
        \\}
    ;

    var store = model.DocStore.init();
    defer store.deinit(gpa);

    var res = try extractSource(gpa, &store, src, .{
        .import_path = "std.zest",
        .src_path = "lib/std/zest.zest",
    });
    defer res.deinit(gpa);

    try std.testing.expectEqual(@as(usize, 2), res.discovered_imports.items.len);
    try std.testing.expectEqualStrings("lib/std/zest/slot_map.zest", res.discovered_imports.items[0]);
    try std.testing.expectEqualStrings("lib/std/zest/gpu.zig", res.discovered_imports.items[1]);

    // Package overview.
    try std.testing.expectEqualStrings("Safe demo module.", store.str(store.packages.items[0].synopsis));

    // Find interface & method.
    const reader_idx = store.findChildSymbol(0, model.no_index, "Reader", true);
    try std.testing.expect(reader_idx != model.no_index);
    try std.testing.expectEqual(SymbolKind.interface_decl, store.symbols.items[reader_idx].kind);
    const read_idx = store.findChildSymbol(0, reader_idx, "read", true);
    try std.testing.expect(read_idx != model.no_index);
    try std.testing.expectEqual(SymbolKind.method, store.symbols.items[read_idx].kind);

    // Generic type constructor classified as type_decl with attached method `insert`.
    const sm_idx = store.findChildSymbol(0, model.no_index, "SlotMap", true);
    try std.testing.expect(sm_idx != model.no_index);
    try std.testing.expectEqual(SymbolKind.type_decl, store.symbols.items[sm_idx].kind);
    const ins_idx = store.findChildSymbol(0, sm_idx, "insert", true);
    try std.testing.expect(ins_idx != model.no_index);
    try std.testing.expectEqual(SymbolKind.method, store.symbols.items[ins_idx].kind);

    // Private helper skipped when include_unexported == false.
    try std.testing.expectEqual(model.no_index, store.findChildSymbol(0, model.no_index, "helper", true));

    // Example extracted and linked to SlotMap.insert.
    store.resolveCrossRefs();
    try std.testing.expectEqual(@as(usize, 1), store.examples.items.len);
    try std.testing.expectEqual(ins_idx, store.examples.items[0].target_sym_idx);
    try std.testing.expectEqualStrings("Basic insert", store.str(store.examples.items[0].title));
}

test "extract: preserves enum/packed/union headers, module re-exports, and absolute paths" {
    const gpa = std.testing.allocator;

    const abs = try normalizeRelPath(gpa, "/home/phil/git/zest/lib/../lib/std/zest.zig");
    defer gpa.free(abs);
    try std.testing.expectEqualStrings("/home/phil/git/zest/lib/std/zest.zig", abs);

    const src: [:0]const u8 =
        \\pub const uring = @import("zest/uring.zig");
        \\pub const Uring = uring.Uring;
        \\pub const BackendKind = enum(u8) { sim, vulkan };
        \\pub const BufferUsage = packed struct(u32) { storage: bool = true, _pad: u31 = 0 };
        \\pub const Device = union(BackendKind) { sim: u32, vulkan: u32 };
        \\test "example: Device \"quoted\" title" {
        \\    const d = 1;
        \\    _ = d;
        \\}
        \\test "example: Device Empty skipped" {}
    ;

    var store = model.DocStore.init();
    defer store.deinit(gpa);
    var res = try extractSource(gpa, &store, src, .{
        .import_path = "std.zest",
        .src_path = "lib/std/zest.zig",
    });
    defer res.deinit(gpa);

    const u_idx = store.findChildSymbol(0, model.no_index, "Uring", true);
    try std.testing.expect(u_idx != model.no_index);
    try std.testing.expectEqual(SymbolKind.reexport, store.symbols.items[u_idx].kind);
    try std.testing.expectEqualStrings("lib/std/zest/uring.zig", store.str(store.symbols.items[u_idx].target_import));
    try std.testing.expectEqualStrings("Uring", store.str(store.symbols.items[u_idx].target_name));

    const bk_idx = store.findChildSymbol(0, model.no_index, "BackendKind", true);
    try std.testing.expectEqualStrings("pub const BackendKind = enum(u8)", store.str(store.symbols.items[bk_idx].signature));

    const bu_idx = store.findChildSymbol(0, model.no_index, "BufferUsage", true);
    try std.testing.expectEqualStrings("pub const BufferUsage = packed struct(u32)", store.str(store.symbols.items[bu_idx].signature));

    const dv_idx = store.findChildSymbol(0, model.no_index, "Device", true);
    try std.testing.expectEqualStrings("pub const Device = union(BackendKind)", store.str(store.symbols.items[dv_idx].signature));

    try std.testing.expectEqual(@as(usize, 1), store.examples.items.len);
    try std.testing.expectEqualStrings("\"quoted\" title", store.str(store.examples.items[0].title));
}
