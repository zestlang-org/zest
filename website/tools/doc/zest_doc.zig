//! Thin `.zig` CLI wrapper for `zest_doc` — Zest's Go-inspired (`go doc` + `pkg.go.dev`)
//! documentation viewer, static Markdown/HTML generator, and CI freshness gate.
//!
//! Why: Per `AGENTS.md`, only OS CLI parsing, directory traversal, and file I/O live
//! here; the data model, query engine, terminal formatter, Markdown generator, and
//! HTML generator all live in `-fzest`-verified `.zest` modules.
//!
//! Usage:
//!   zest_doc [-all] [-src] [-short] [-u] [-c] [--root <file>] <query|file> [Symbol]
//!   zest_doc --emit-md   --root lib/std/zest.zig --out docs/reference/api
//!   zest_doc --emit-html --root lib/std/zest.zig --out zest-out/api-html [--version 0.4.0]
//!   zest_doc --check     --root lib/std/zest.zig --out docs/reference/api

const std = @import("std");
const Dir = std.Io.Dir;
const Allocator = std.mem.Allocator;
const model = @import("doc_model.zest");
const query = @import("doc_query.zest");
const emit_term = @import("emit_term.zest");
const emit_md = @import("emit_md.zest");
const emit_html = @import("emit_html.zest");
const extract = @import("extract.zig");

const Mode = enum {
    term,
    emit_md,
    emit_html,
    check,
};

const CliArgs = struct {
    mode: Mode = .term,
    flags: query.QueryFlags = .{},
    root_path: ?[]const u8 = null,
    out_dir: ?[]const u8 = null,
    version: []const u8 = "0.4.0",
    target: ?[]const u8 = null,
    symbol_arg: ?[]const u8 = null,
};

pub fn main(init: std.process.Init) !void {
    const io = init.io;
    const gpa = init.gpa;
    const arena = init.arena.allocator();

    const argv = try init.minimal.args.toSlice(arena);
    const cli = parseArgs(argv[1..]) catch |err| {
        if (err == error.HelpRequested) {
            try writeStdout(io, usage_text);
            return;
        }
        try writeStderr(io, "error: invalid arguments\n\n");
        try writeStderr(io, usage_text);
        std.process.exit(2);
    };

    const default_root = "lib/std/zest.zig";
    var store = model.DocStore.init();
    defer store.deinit(gpa);

    if (cli.mode == .term) {
        if (cli.target) |tgt| {
            if (isExistingFile(io, tgt)) {
                const pkg_idx = try loadRecursive(gpa, io, &store, tgt, cli.flags.unexported);
                store.resolveCrossRefs();
                const sym_q = cli.symbol_arg orelse "";
                const res = if (sym_q.len == 0)
                    query.QueryResult{ .kind = .package_doc, .pkg_idx = pkg_idx }
                else
                    query.resolveInPackage(&store, pkg_idx, sym_q, cli.flags);
                try renderTermResult(gpa, io, &store, res, cli.flags, tgt);
                return;
            }
        }

        const root = cli.root_path orelse default_root;
        _ = try loadRecursive(gpa, io, &store, root, cli.flags.unexported);
        store.resolveCrossRefs();

        const base_query = cli.target orelse "std.zest";
        var joined_query: std.ArrayList(u8) = .empty;
        defer joined_query.deinit(gpa);
        const full_query = if (cli.symbol_arg) |sym_arg| blk: {
            try joined_query.appendSlice(gpa, base_query);
            try joined_query.append(gpa, '.');
            try joined_query.appendSlice(gpa, sym_arg);
            break :blk joined_query.items;
        } else base_query;
        const res = query.resolveQuery(&store, full_query, cli.flags);
        try renderTermResult(gpa, io, &store, res, cli.flags, full_query);
        return;
    }

    const root = cli.root_path orelse default_root;
    const out_dir = cli.out_dir orelse {
        try writeStderr(io, "error: --out <dir> is required for --emit-md, --emit-html, and --check\n");
        std.process.exit(2);
    };

    _ = try loadRecursive(gpa, io, &store, root, false);
    store.resolveCrossRefs();

    switch (cli.mode) {
        .emit_md => {
            try emitMarkdownDir(gpa, io, &store, out_dir);
        },
        .emit_html => {
            try emitHtmlDir(gpa, io, &store, out_dir, cli.version);
        },
        .check => {
            const ok = try checkMarkdownDir(gpa, io, &store, out_dir);
            if (!ok) std.process.exit(1);
        },
        .term => unreachable,
    }
}

const usage_text =
    \\Usage:
    \\  zest_doc [-all] [-src] [-short] [-u] [-c] [--root <file>] <query|file> [Symbol]
    \\  zest_doc --emit-md   --root <file> --out <dir>
    \\  zest_doc --emit-html --root <file> --out <dir> [--version <ver>]
    \\  zest_doc --check     --root <file> --out <dir>
    \\
    \\Flags:
    \\  -all             Show full doc comments for package and all symbols
    \\  -src             Print exact source code and line range for a symbol
    \\  -short           Compact one-line-per-symbol summary
    \\  -u               Include unexported (non-pub) declarations
    \\  -c               Case-sensitive symbol matching
    \\  --root <file>    Package root file (default: lib/std/zest.zig)
    \\  --out <dir>      Output directory for --emit-md, --emit-html, or --check
    \\  --version <ver>  Version badge for --emit-html (default: 0.4.0)
    \\
;

fn parseArgs(args: []const []const u8) !CliArgs {
    var cli: CliArgs = .{};
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        if (std.mem.eql(u8, arg, "-h") or std.mem.eql(u8, arg, "--help")) {
            return error.HelpRequested;
        } else if (std.mem.eql(u8, arg, "-all") or std.mem.eql(u8, arg, "--all")) {
            cli.flags.all = true;
        } else if (std.mem.eql(u8, arg, "-src") or std.mem.eql(u8, arg, "--src")) {
            cli.flags.src = true;
        } else if (std.mem.eql(u8, arg, "-short") or std.mem.eql(u8, arg, "--short")) {
            cli.flags.short = true;
        } else if (std.mem.eql(u8, arg, "-u")) {
            cli.flags.unexported = true;
        } else if (std.mem.eql(u8, arg, "-c")) {
            cli.flags.case_sensitive = true;
        } else if (std.mem.eql(u8, arg, "--emit-md")) {
            cli.mode = .emit_md;
        } else if (std.mem.eql(u8, arg, "--emit-html")) {
            cli.mode = .emit_html;
        } else if (std.mem.eql(u8, arg, "--check")) {
            cli.mode = .check;
        } else if (std.mem.eql(u8, arg, "--root")) {
            i += 1;
            if (i >= args.len) return error.MissingArg;
            cli.root_path = args[i];
        } else if (std.mem.eql(u8, arg, "--out")) {
            i += 1;
            if (i >= args.len) return error.MissingArg;
            cli.out_dir = args[i];
        } else if (std.mem.eql(u8, arg, "--version")) {
            i += 1;
            if (i >= args.len) return error.MissingArg;
            cli.version = args[i];
        } else if (arg.len > 0 and arg[0] == '-') {
            return error.UnknownFlag;
        } else if (cli.target == null) {
            cli.target = arg;
        } else if (cli.symbol_arg == null) {
            cli.symbol_arg = arg;
        } else {
            return error.UnexpectedArg;
        }
    }
    return cli;
}

fn isExistingFile(io: std.Io, s: []const u8) bool {
    if (!std.mem.endsWith(u8, s, ".zig") and
        !std.mem.endsWith(u8, s, ".zest") and
        std.mem.indexOfScalar(u8, s, '/') == null and
        std.mem.indexOfScalar(u8, s, '\\') == null)
    {
        return false;
    }
    const st = Dir.cwd().statFile(io, s, .{}) catch return false;
    return st.kind == .file;
}

/// Loads `root_path` and transitively discovers every local `.zig`/`.zest` `@import`
/// reachable from it (skipping `*_test.{zig,zest}` and escaping paths outside `std/zest`
/// except `root_path` itself). Returns the package index of `root_path`.
fn loadRecursive(
    gpa: Allocator,
    io: std.Io,
    store: *model.DocStore,
    root_path: []const u8,
    include_unexported: bool,
) !u32 {
    const norm_root = try extract.normalizeRelPath(gpa, root_path);
    defer gpa.free(norm_root);

    // Restrict transitive import crawling to the root file's subtree (`lib/std/zest` for
    // `lib/std/zest.zig`) so `@import("../std.zig")` doesn't drag in the whole Zig stdlib.
    const scope_prefix = deriveScopePrefix(gpa, norm_root) catch null;
    defer if (scope_prefix) |sp| gpa.free(sp);

    var queue: std.ArrayList([]u8) = .empty;
    defer {
        for (queue.items) |q| gpa.free(q);
        queue.deinit(gpa);
    }
    var visited: std.StringHashMapUnmanaged(void) = .empty;
    defer visited.deinit(gpa);

    const root_copy = try gpa.dupe(u8, norm_root);
    errdefer if (queue.items.len == 0) gpa.free(root_copy);
    try queue.append(gpa, root_copy);
    try visited.put(gpa, root_copy, {});

    var root_pkg_idx: u32 = 0;
    var q_idx: usize = 0;
    while (q_idx < queue.items.len) : (q_idx += 1) {
        const path = queue.items[q_idx];
        const raw = Dir.cwd().readFileAlloc(io, path, gpa, .unlimited) catch |err| {
            if (q_idx == 0) return err;
            continue;
        };
        defer gpa.free(raw);

        const src_z = try gpa.allocSentinel(u8, raw.len, 0);
        defer gpa.free(src_z);
        @memcpy(src_z[0..raw.len], raw);

        const imp_path = try deriveImportPath(gpa, path);
        defer gpa.free(imp_path);

        var res = try extract.extractSource(gpa, store, src_z, .{
            .import_path = imp_path,
            .src_path = path,
            .include_unexported = include_unexported,
        });
        defer res.deinit(gpa);

        if (q_idx == 0) root_pkg_idx = res.pkg_idx;

        for (res.discovered_imports.items) |imp| {
            if (isTestFile(imp)) continue;
            if (scope_prefix) |sp| {
                if (!std.mem.startsWith(u8, imp, sp)) continue;
            }
            if (visited.contains(imp)) continue;
            const owned = try gpa.dupe(u8, imp);
            queue.append(gpa, owned) catch |err| {
                gpa.free(owned);
                return err;
            };
            try visited.put(gpa, owned, {});
        }
    }

    // Sort packages deterministically for reproducible Markdown/HTML output (preserving query lookups).
    return root_pkg_idx;
}

fn deriveScopePrefix(gpa: Allocator, norm_root: []const u8) ![]u8 {
    if (std.mem.endsWith(u8, norm_root, ".zig")) {
        return std.fmt.allocPrint(gpa, "{s}/", .{norm_root[0 .. norm_root.len - 4]});
    }
    if (std.mem.endsWith(u8, norm_root, ".zest")) {
        return std.fmt.allocPrint(gpa, "{s}/", .{norm_root[0 .. norm_root.len - 5]});
    }
    return gpa.dupe(u8, "");
}

fn isTestFile(path: []const u8) bool {
    return std.mem.endsWith(u8, path, "_test.zig") or std.mem.endsWith(u8, path, "_test.zest");
}

/// Converts `"lib/std/zest/gpu/trace.zest"` -> `"std.zest.gpu.trace"`, preserving
/// relative path segments for non-`std/` files so same-named files never collide.
fn deriveImportPath(gpa: Allocator, path: []const u8) ![]u8 {
    var rel = path;
    if (std.mem.indexOf(u8, rel, "lib/std/")) |idx| {
        rel = rel[idx + "lib/".len ..];
    } else if (std.mem.startsWith(u8, rel, "std/")) {
        // Keep `std/...` prefix.
    } else {
        while (rel.len > 0 and (rel[0] == '/' or rel[0] == '\\')) rel = rel[1..];
        if (std.mem.startsWith(u8, rel, "./")) rel = rel[2..];
    }

    if (std.mem.endsWith(u8, rel, ".zest")) {
        rel = rel[0 .. rel.len - 5];
    } else if (std.mem.endsWith(u8, rel, ".zig")) {
        rel = rel[0 .. rel.len - 4];
    }

    const out = try gpa.dupe(u8, rel);
    for (out) |*ch| {
        if (ch.* == '/' or ch.* == '\\') ch.* = '.';
    }
    return out;
}

fn renderTermResult(
    gpa: Allocator,
    io: std.Io,
    store: *const model.DocStore,
    res: query.QueryResult,
    flags: query.QueryFlags,
    raw_query: []const u8,
) !void {
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(gpa);

    switch (res.kind) {
        .not_found => {
            var msg: std.ArrayList(u8) = .empty;
            defer msg.deinit(gpa);
            try msg.appendSlice(gpa, "zest_doc: no documentation found for '");
            try msg.appendSlice(gpa, raw_query);
            try msg.appendSlice(gpa, "'\n");
            try writeStderr(io, msg.items);
            std.process.exit(1);
        },
        .package_doc => {
            try emit_term.emitPackageTerm(store, gpa, res.pkg_idx, flags, &out);
        },
        .symbol_doc => {
            var src_snippet: []const u8 = "";
            var owned_file: ?[]u8 = null;
            defer if (owned_file) |f| gpa.free(f);

            if (flags.src) {
                const sym = store.symbols.items[res.sym_idx];
                const src_path = store.str(sym.src_path);
                if (Dir.cwd().readFileAlloc(io, src_path, gpa, .unlimited)) |bytes| {
                    owned_file = bytes;
                    src_snippet = extract.sliceSourceLines(bytes, sym.line, sym.end_line);
                } else |_| {}
            }
            try emit_term.emitSymbolTerm(store, gpa, res.sym_idx, res.alias_sym_idx, flags, src_snippet, &out);
        },
    }
    try writeStdout(io, out.items);
}

fn sortedPackageOrder(gpa: Allocator, store: *const model.DocStore) ![]u32 {
    const order = try gpa.alloc(u32, store.packages.items.len);
    for (order, 0..) |*slot, i| slot.* = @intCast(i);

    const Ctx = struct {
        store: *const model.DocStore,
        fn lessThan(ctx: @This(), a: u32, b: u32) bool {
            const sa = ctx.store.str(ctx.store.packages.items[a].import_path);
            const sb = ctx.store.str(ctx.store.packages.items[b].import_path);
            return std.mem.order(u8, sa, sb) == .lt;
        }
    };
    std.mem.sort(u32, order, Ctx{ .store = store }, Ctx.lessThan);
    return order;
}

fn validateSafeOutDir(out_dir: []const u8) !void {
    const trimmed = std.mem.trim(u8, out_dir, " \t\r\n");
    if (trimmed.len == 0 or
        std.mem.eql(u8, trimmed, ".") or
        std.mem.eql(u8, trimmed, "..") or
        std.mem.eql(u8, trimmed, "/") or
        std.mem.eql(u8, trimmed, "\\") or
        std.mem.endsWith(u8, trimmed, "/.") or
        std.mem.endsWith(u8, trimmed, "/.."))
    {
        return error.UnsafeOutputDirectory;
    }
}

fn emitMarkdownDir(gpa: Allocator, io: std.Io, store: *const model.DocStore, out_dir: []const u8) !void {
    try validateSafeOutDir(out_dir);
    try Dir.cwd().createDirPath(io, out_dir);

    var expected: std.StringHashMapUnmanaged(void) = .empty;
    defer {
        var it = expected.keyIterator();
        while (it.next()) |k| gpa.free(k.*);
        expected.deinit(gpa);
    }

    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(gpa);

    try emit_md.emitApiIndexMd(store, gpa, &buf);
    try writeJoined(gpa, io, out_dir, "README.md", buf.items);
    try putOwnedKey(gpa, &expected, "README.md");

    const order = try sortedPackageOrder(gpa, store);
    defer gpa.free(order);
    for (order) |pkg_idx| {
        buf.clearRetainingCapacity();
        try emit_md.emitPackageMd(store, gpa, pkg_idx, &buf);
        const slug = store.str(store.packages.items[pkg_idx].slug);
        const fname = try std.fmt.allocPrint(gpa, "{s}.md", .{slug});
        defer gpa.free(fname);
        try writeJoined(gpa, io, out_dir, fname, buf.items);
        try putOwnedKey(gpa, &expected, fname);
    }

    // Remove only stale `.md` files left over from deleted packages.
    try removeStaleByExt(gpa, io, out_dir, ".md", &expected);
}

fn putOwnedKey(gpa: Allocator, map: *std.StringHashMapUnmanaged(void), key: []const u8) !void {
    if (map.contains(key)) return;
    const copy = try gpa.dupe(u8, key);
    errdefer gpa.free(copy);
    try map.put(gpa, copy, {});
}

fn removeStaleByExt(
    gpa: Allocator,
    io: std.Io,
    out_dir: []const u8,
    ext: []const u8,
    expected: *const std.StringHashMapUnmanaged(void),
) !void {
    var stale: std.ArrayList([]u8) = .empty;
    defer {
        for (stale.items) |s| gpa.free(s);
        stale.deinit(gpa);
    }
    var dir = try Dir.cwd().openDir(io, out_dir, .{ .iterate = true });
    defer dir.close(io);
    var it = dir.iterate();
    while (try it.next(io)) |entry| {
        if (entry.kind != .file) continue;
        if (!std.mem.endsWith(u8, entry.name, ext)) continue;
        if (!expected.contains(entry.name)) {
            try stale.append(gpa, try gpa.dupe(u8, entry.name));
        }
    }
    for (stale.items) |fname| {
        const path = try std.fs.path.join(gpa, &.{ out_dir, fname });
        defer gpa.free(path);
        Dir.cwd().deleteFile(io, path) catch {};
    }
}

fn checkMarkdownDir(gpa: Allocator, io: std.Io, store: *const model.DocStore, out_dir: []const u8) !bool {
    var ok = true;
    var expected: std.StringHashMapUnmanaged(void) = .empty;
    defer {
        var it = expected.keyIterator();
        while (it.next()) |k| gpa.free(k.*);
        expected.deinit(gpa);
    }

    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(gpa);

    // Check README.md.
    try emit_md.emitApiIndexMd(store, gpa, &buf);
    try putOwnedKey(gpa, &expected, "README.md");
    if (!try fileMatches(gpa, io, out_dir, "README.md", buf.items)) {
        ok = false;
    }

    // Check each package `.md`.
    const order = try sortedPackageOrder(gpa, store);
    defer gpa.free(order);
    for (order) |pkg_idx| {
        buf.clearRetainingCapacity();
        try emit_md.emitPackageMd(store, gpa, pkg_idx, &buf);
        const slug = store.str(store.packages.items[pkg_idx].slug);
        const fname = try std.fmt.allocPrint(gpa, "{s}.md", .{slug});
        defer gpa.free(fname);
        try putOwnedKey(gpa, &expected, fname);
        if (!try fileMatches(gpa, io, out_dir, fname, buf.items)) {
            ok = false;
        }
    }

    // Check for unexpected stale `.md` files in `out_dir`.
    if (Dir.cwd().openDir(io, out_dir, .{ .iterate = true })) |dir_const| {
        var dir = dir_const;
        defer dir.close(io);
        var it = dir.iterate();
        while (try it.next(io)) |entry| {
            if (entry.kind != .file) continue;
            if (!std.mem.endsWith(u8, entry.name, ".md")) continue;
            if (!expected.contains(entry.name)) {
                const msg = try std.fmt.allocPrint(gpa, "stale: {s}/{s}\n", .{ out_dir, entry.name });
                defer gpa.free(msg);
                try writeStderr(io, msg);
                ok = false;
            }
        }
    } else |_| {}

    return ok;
}

fn fileMatches(gpa: Allocator, io: std.Io, out_dir: []const u8, fname: []const u8, expected: []const u8) !bool {
    const path = try std.fs.path.join(gpa, &.{ out_dir, fname });
    defer gpa.free(path);
    const actual = Dir.cwd().readFileAlloc(io, path, gpa, .unlimited) catch {
        const msg = try std.fmt.allocPrint(gpa, "missing: {s}\n", .{path});
        defer gpa.free(msg);
        try writeStderr(io, msg);
        return false;
    };
    defer gpa.free(actual);
    if (!std.mem.eql(u8, actual, expected)) {
        const msg = try std.fmt.allocPrint(gpa, "drifted: {s}\n", .{path});
        defer gpa.free(msg);
        try writeStderr(io, msg);
        return false;
    }
    return true;
}

fn emitHtmlDir(gpa: Allocator, io: std.Io, store: *const model.DocStore, out_dir: []const u8, version: []const u8) !void {
    try validateSafeOutDir(out_dir);
    try Dir.cwd().createDirPath(io, out_dir);

    var expected_html: std.StringHashMapUnmanaged(void) = .empty;
    defer {
        var it = expected_html.keyIterator();
        while (it.next()) |k| gpa.free(k.*);
        expected_html.deinit(gpa);
    }

    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(gpa);

    try emit_html.emitHtmlStyles(gpa, &buf);
    try writeJoined(gpa, io, out_dir, "style.css", buf.items);

    buf.clearRetainingCapacity();
    try emit_html.emitHtmlSearchJs(gpa, &buf);
    try writeJoined(gpa, io, out_dir, "search.js", buf.items);

    buf.clearRetainingCapacity();
    try emit_html.emitSearchDataJs(store, gpa, &buf);
    try writeJoined(gpa, io, out_dir, "search-data.js", buf.items);

    buf.clearRetainingCapacity();
    try emit_html.emitHtmlIndex(store, gpa, version, &buf);
    try writeJoined(gpa, io, out_dir, "index.html", buf.items);
    try putOwnedKey(gpa, &expected_html, "index.html");

    const order = try sortedPackageOrder(gpa, store);
    defer gpa.free(order);
    for (order) |pkg_idx| {
        buf.clearRetainingCapacity();
        try emit_html.emitHtmlPackage(store, gpa, pkg_idx, version, &buf);
        const slug = store.str(store.packages.items[pkg_idx].slug);
        const fname = try std.fmt.allocPrint(gpa, "{s}.html", .{slug});
        defer gpa.free(fname);
        try writeJoined(gpa, io, out_dir, fname, buf.items);
        try putOwnedKey(gpa, &expected_html, fname);
    }

    try removeStaleByExt(gpa, io, out_dir, ".html", &expected_html);
}

fn writeJoined(gpa: Allocator, io: std.Io, dir: []const u8, fname: []const u8, data: []const u8) !void {
    const path = try std.fs.path.join(gpa, &.{ dir, fname });
    defer gpa.free(path);
    try Dir.cwd().writeFile(io, .{ .sub_path = path, .data = data });
}

fn writeStdout(io: std.Io, bytes: []const u8) !void {
    var buf: [4096]u8 = undefined;
    var w = std.Io.File.stdout().writer(io, &buf);
    try w.interface.writeAll(bytes);
    try w.interface.flush();
}

fn writeStderr(io: std.Io, bytes: []const u8) !void {
    var buf: [4096]u8 = undefined;
    var w = std.Io.File.stderr().writer(io, &buf);
    try w.interface.writeAll(bytes);
    try w.interface.flush();
}
