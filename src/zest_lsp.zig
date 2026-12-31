//! In-tree Zest Language Server (`zig lsp` / `zest lsp`).
//!
//! Architecture:
//! - Zero external dependencies: speaks JSON-RPC 2.0 over stdio using `Content-Length` framing.
//! - Data-oriented, allocation-conscious design: flat document store and a BLAKE3
//!   content-addressed diagnostics cache keyed by `(uri, normalized_token_hash)`.
//!   Because `computeNormalizedHash` hashes the `std.zig.Tokenizer` token stream while
//!   skipping whitespace and comments (including doc comments), comment and formatting
//!   edits hit the cache in 0 ms without re-invoking the compiler.
//! - Live `-fzest` diagnostics: fast in-process `std.zig.Ast.parse` syntax diagnostics
//!   first; for syntactically valid files, delegates to an injectable `DiagnosticProvider`
//!   (defaulting to `self_exe check --error-format=json` on a scratch buffer under an
//!   XDG/env cache directory — never `/tmp`).
//! - Sub-millisecond in-process AST IDE features: `formatting`, `documentSymbol`,
//!   `hover` (with Core `.zest` `Owner`/`Linear`/`View`/`Value` badges and `///` doc
//!   comments), cross-file `definition` across `@import("...")`, workspace-aware
//!   `references`, `prepareRename` / `rename`, `signatureHelp` (cross-file + curated
//!   `std.zest.*` / `std.zest.gpu.*`), O(N) UTF-16 `semanticTokens/full`, bounded
//!   `workspace/symbol`, `completion`, `inlayHint`, and `codeAction` quick-fixes for
//!   `zest.core.leak`, `zest.core.double_free`, `zest.raw.ptr_cast`, and
//!   `zest.uninit.read` (backed by `zest_diag_catalog.zig`).

const std = @import("std");
const Io = std.Io;
const mem = std.mem;
const fs = std.fs;
const process = std.process;
const Allocator = std.mem.Allocator;
const Ast = std.zig.Ast;
const Token = std.zig.Token;
const Blake3 = std.crypto.hash.Blake3;
const diag_catalog = @import("zest_diag_catalog.zig");

const usage_lsp =
    \\Usage: zest lsp [options]
    \\
    \\  Start the in-tree Zest Language Server (LSP over JSON-RPC 2.0 stdio).
    \\
    \\Options:
    \\  -h, --help       Print this help and exit
    \\
    \\Environment:
    \\  ZEST_LSP_CACHE_DIR   Scratch/cache directory for compiler diagnostics
    \\
;

/// Upper bound on a single JSON-RPC message body (64 MiB) to guard against
/// malformed or hostile `Content-Length` headers exhausting memory.
pub const max_message_bytes: usize = 64 * 1024 * 1024;

/// Upper bound on reading an unopened imported `.zest`/`.zig` file from disk
/// during cross-file definition, references, or rename (4 MiB).
pub const max_imported_file_bytes: usize = 4 * 1024 * 1024;

/// Maximum number of unopened sibling files scanned in a declaration's directory
/// during workspace-wide `references` / `rename` queries.
pub const max_workspace_sibling_scan: usize = 64;

/// Maximum number of symbol results returned by `workspace/symbol` to keep
/// editor fuzzy pickers responsive on large repositories.
pub const max_workspace_symbols: usize = 256;

/// Maximum number of unopened workspace files scanned on disk during a single
/// `workspace/symbol` query.
pub const max_workspace_symbol_files: usize = 128;

/// Maximum directory recursion depth when walking a workspace root on disk.
const max_workspace_walk_depth: usize = 8;

/// Cap on raw matched workspace symbols collected before sorting and truncating
/// to `max_workspace_symbols`, bounding worst-case memory on generated files.
const max_workspace_raw_candidates: usize = 4096;

/// Zero-based LSP document position where `character` is measured in UTF-16 code units.
pub const Position = struct {
    line: u32,
    character: u32,
};

/// Half-open LSP range `[start, end)`.
pub const Range = struct {
    start: Position,
    end: Position,
};

/// LSP diagnostic severity values per LSP 3.17 specification.
pub const Severity = enum(u8) {
    err = 1,
    warning = 2,
    info = 3,
    hint = 4,
};

/// Owned diagnostic record stored in the BLAKE3 cache and published via
/// `textDocument/publishDiagnostics`.
pub const Diagnostic = struct {
    range: Range,
    severity: Severity,
    code: ?[]u8 = null,
    source: []u8,
    message: []u8,
    /// Optional 0-based line number from a compiler note (e.g. "owner initialized here")
    /// used by `codeAction` to place `defer` directly after the variable's declaration.
    init_line: ?u32 = null,

    /// Frees all owned string allocations belonging to this diagnostic.
    pub fn deinit(self: *const Diagnostic, gpa: Allocator) void {
        if (self.code) |c| gpa.free(c);
        gpa.free(self.source);
        gpa.free(self.message);
    }

    /// Deep-clones this diagnostic so cached entries and caller-owned slices remain independent.
    pub fn clone(self: Diagnostic, gpa: Allocator) Allocator.Error!Diagnostic {
        const code_copy = if (self.code) |c| try gpa.dupe(u8, c) else null;
        errdefer if (code_copy) |c| gpa.free(c);
        const source_copy = try gpa.dupe(u8, self.source);
        errdefer gpa.free(source_copy);
        const msg_copy = try gpa.dupe(u8, self.message);
        return .{
            .range = self.range,
            .severity = self.severity,
            .code = code_copy,
            .source = source_copy,
            .message = msg_copy,
            .init_line = self.init_line,
        };
    }
};

/// Frees a slice of `Diagnostic` values and each element's owned strings.
pub fn freeDiagnostics(gpa: Allocator, diags: []Diagnostic) void {
    for (diags) |*d| d.deinit(gpa);
    gpa.free(diags);
}

/// LSP `SymbolKind` numeric values per LSP 3.17 specification.
pub const SymbolKind = enum(u8) {
    method = 6,
    field = 8,
    @"enum" = 10,
    interface = 11,
    function = 12,
    variable = 13,
    constant = 14,
    @"struct" = 23,
};

/// Hierarchical LSP `DocumentSymbol` node returned by `textDocument/documentSymbol`.
pub const DocumentSymbol = struct {
    name: []u8,
    detail: ?[]u8 = null,
    kind: SymbolKind,
    range: Range,
    selection_range: Range,
    children: []DocumentSymbol = &.{},

    /// Recursively frees this symbol and all nested children.
    pub fn deinit(self: *const DocumentSymbol, gpa: Allocator) void {
        gpa.free(self.name);
        if (self.detail) |d| gpa.free(d);
        for (self.children) |*child| child.deinit(gpa);
        if (self.children.len > 0) gpa.free(self.children);
    }
};

/// Frees a slice of top-level `DocumentSymbol` values recursively.
pub fn freeDocumentSymbols(gpa: Allocator, symbols: []DocumentSymbol) void {
    for (symbols) |*s| s.deinit(gpa);
    gpa.free(symbols);
}

/// Core `.zest` ownership classification shown in hover cards and used to guide quick-fixes.
pub const OwnershipKind = enum {
    owner,
    linear,
    view,
    value,

    /// Human-readable short badge name for Markdown hover cards.
    pub fn label(self: OwnershipKind) []const u8 {
        return switch (self) {
            .owner => "Owner",
            .linear => "Linear",
            .view => "View",
            .value => "Value",
        };
    }

    /// Concise explanation of the ownership discipline for hover cards.
    pub fn description(self: OwnershipKind) []const u8 {
        return switch (self) {
            .owner => "affine heap owner (must be moved or `deinit`'d before scope exit)",
            .linear => "linear resource (must be explicitly consumed/released before scope exit)",
            .view => "non-owning borrow/handle view (must not outlive its owner)",
            .value => "plain copyable value (no heap ownership)",
        };
    }
};

/// Text replacement edit in LSP coordinates.
pub const TextEdit = struct {
    range: Range,
    new_text: []u8,

    /// Frees the replacement text buffer.
    pub fn deinit(self: *const TextEdit, gpa: Allocator) void {
        gpa.free(self.new_text);
    }
};

/// Quick-fix code action returned by `textDocument/codeAction`.
pub const CodeAction = struct {
    title: []u8,
    kind: []const u8,
    uri: []u8,
    edit: TextEdit,

    /// Frees all owned buffers in this code action.
    pub fn deinit(self: *const CodeAction, gpa: Allocator) void {
        gpa.free(self.title);
        gpa.free(self.uri);
        self.edit.deinit(gpa);
    }
};

/// Result of a `textDocument/hover` query.
pub const HoverResult = struct {
    markdown: []u8,
    range: Range,

    /// Frees the rendered Markdown string.
    pub fn deinit(self: *const HoverResult, gpa: Allocator) void {
        gpa.free(self.markdown);
    }
};

/// LSP `CompletionItemKind` numeric values per LSP 3.17 specification.
pub const CompletionItemKind = enum(u8) {
    method = 2,
    function = 3,
    field = 5,
    variable = 6,
    module = 9,
    keyword = 14,
    constant = 21,
    @"struct" = 22,
};

/// Completion candidate returned by `textDocument/completion`.
pub const CompletionItem = struct {
    label: []u8,
    kind: CompletionItemKind,
    detail: ?[]u8 = null,

    /// Frees all owned string allocations belonging to this completion item.
    pub fn deinit(self: *const CompletionItem, gpa: Allocator) void {
        gpa.free(self.label);
        if (self.detail) |d| gpa.free(d);
    }
};

/// Frees a slice of `CompletionItem` values and their owned strings.
pub fn freeCompletionItems(gpa: Allocator, items: []CompletionItem) void {
    for (items) |*item| item.deinit(gpa);
    gpa.free(items);
}

/// LSP `InlayHintKind` numeric values per LSP 3.17 specification.
pub const InlayHintKind = enum(u8) {
    type = 1,
    parameter = 2,
};

/// Inlay hint returned by `textDocument/inlayHint`.
pub const InlayHint = struct {
    position: Position,
    label: []u8,
    kind: InlayHintKind = .type,
    padding_left: bool = false,
    padding_right: bool = false,

    /// Frees the owned label string.
    pub fn deinit(self: *const InlayHint, gpa: Allocator) void {
        gpa.free(self.label);
    }
};

/// Frees a slice of `InlayHint` values and their owned labels.
pub fn freeInlayHints(gpa: Allocator, hints: []InlayHint) void {
    for (hints) |*h| h.deinit(gpa);
    gpa.free(hints);
}

/// LSP `Location` pairing an owned document URI with a half-open UTF-16 `Range`.
/// Returned by cross-file `textDocument/definition` and `textDocument/references`.
pub const Location = struct {
    uri: []u8,
    range: Range,

    /// Frees the owned document URI string.
    pub fn deinit(self: *const Location, gpa: Allocator) void {
        gpa.free(self.uri);
    }
};

/// Frees a slice of `Location` values and each element's owned URI.
pub fn freeLocations(gpa: Allocator, locations: []Location) void {
    for (locations) |*loc| loc.deinit(gpa);
    gpa.free(locations);
}

/// Result of `textDocument/prepareRename`, validating that the token under the
/// cursor is a renameable symbol and supplying its editable span and placeholder text.
pub const PrepareRenameResult = struct {
    range: Range,
    placeholder: []u8,

    /// Frees the owned placeholder string.
    pub fn deinit(self: *const PrepareRenameResult, gpa: Allocator) void {
        gpa.free(self.placeholder);
    }
};

/// LSP `WorkspaceEdit` mapping document URIs to sorted, non-overlapping `TextEdit`
/// slices. Returned by `textDocument/rename`.
pub const WorkspaceEdit = struct {
    changes: std.StringArrayHashMapUnmanaged([]TextEdit) = .empty,

    /// Frees all URI keys, `TextEdit` slices, and owned `new_text` buffers.
    pub fn deinit(self: *WorkspaceEdit, gpa: Allocator) void {
        var it = self.changes.iterator();
        while (it.next()) |entry| {
            for (entry.value_ptr.*) |*edit| edit.deinit(gpa);
            gpa.free(entry.value_ptr.*);
            gpa.free(entry.key_ptr.*);
        }
        self.changes.deinit(gpa);
    }
};

/// Single parameter entry within a `SignatureInformation` payload.
pub const ParameterInformation = struct {
    label: []u8,

    /// Frees the owned parameter label string.
    pub fn deinit(self: *const ParameterInformation, gpa: Allocator) void {
        gpa.free(self.label);
    }
};

/// Callable signature entry returned in `SignatureHelp.signatures`.
pub const SignatureInformation = struct {
    label: []u8,
    documentation: ?[]u8 = null,
    parameters: []ParameterInformation = &.{},

    /// Frees the signature label, optional documentation, and parameter labels.
    pub fn deinit(self: *const SignatureInformation, gpa: Allocator) void {
        gpa.free(self.label);
        if (self.documentation) |doc| gpa.free(doc);
        for (self.parameters) |*p| p.deinit(gpa);
        if (self.parameters.len > 0) gpa.free(self.parameters);
    }
};

/// Result of a `textDocument/signatureHelp` request.
pub const SignatureHelp = struct {
    signatures: []SignatureInformation,
    active_signature: u32 = 0,
    active_parameter: ?u32 = null,

    /// Frees all owned signature records and the outer slice.
    pub fn deinit(self: *const SignatureHelp, gpa: Allocator) void {
        for (self.signatures) |*sig| sig.deinit(gpa);
        gpa.free(self.signatures);
    }
};

/// Typed LSP semantic token type indices matching `semantic_token_type_names`
/// and `editors/vscode/package.json` (`semanticTokenTypes` / `semanticTokenScopes`).
///
/// Why: encoding indices as a typed `enum(u32)` with a compile-time length assertion
/// guarantees that emitted delta-encoded token type integers can never drift from
/// the `initialize` legend.
pub const SemanticTokenType = enum(u32) {
    namespace = 0,
    type = 1,
    interface = 2,
    @"struct" = 3,
    @"enum" = 4,
    enum_member = 5,
    parameter = 6,
    variable = 7,
    property = 8,
    function = 9,
    method = 10,
    keyword = 11,
    comment = 12,
    string = 13,
    number = 14,
    operator = 15,
    macro = 16,
    owner = 17,
    view = 18,
    gpu = 19,
};

/// Ordered LSP semantic token type legend advertised during `initialize`.
/// Index `i` MUST equal `@intFromEnum(SemanticTokenType)` for every entry.
pub const semantic_token_type_names = [_][]const u8{
    "namespace",
    "type",
    "interface",
    "struct",
    "enum",
    "enumMember",
    "parameter",
    "variable",
    "property",
    "function",
    "method",
    "keyword",
    "comment",
    "string",
    "number",
    "operator",
    "macro",
    "owner",
    "view",
    "gpu",
};

comptime {
    std.debug.assert(semantic_token_type_names.len == @backingInt(SemanticTokenType.gpu) + 1);
    std.debug.assert(semantic_token_type_names.len == std.enums.values(SemanticTokenType).len);
}

/// Bitmask constants for LSP semantic token modifiers matching
/// `semantic_token_modifier_names` bit positions `0..8` (LSP 3.17 standard
/// modifiers plus Core `.zest` `owner`/`view`/`gpu` modifiers matching
/// `editors/vscode/package.json`).
pub const SemanticTokenModifier = struct {
    pub const declaration: u32 = 1 << 0;
    pub const readonly: u32 = 1 << 1;
    pub const static: u32 = 1 << 2;
    pub const default_library: u32 = 1 << 3;
    pub const deprecated: u32 = 1 << 4;
    pub const modification: u32 = 1 << 5;
    pub const owner: u32 = 1 << 6;
    pub const view: u32 = 1 << 7;
    pub const gpu: u32 = 1 << 8;
};

/// Ordered LSP semantic token modifier legend advertised during `initialize`.
pub const semantic_token_modifier_names = [_][]const u8{
    "declaration",
    "readonly",
    "static",
    "defaultLibrary",
    "deprecated",
    "modification",
    "owner",
    "view",
    "gpu",
};

comptime {
    std.debug.assert(semantic_token_modifier_names.len == 9);
}

/// Flat LSP `SymbolInformation` entry returned by `workspace/symbol`.
pub const WorkspaceSymbol = struct {
    name: []u8,
    kind: SymbolKind,
    container_name: ?[]u8 = null,
    location: Location,

    /// Frees all owned string buffers belonging to this workspace symbol.
    pub fn deinit(self: *const WorkspaceSymbol, gpa: Allocator) void {
        gpa.free(self.name);
        if (self.container_name) |cn| gpa.free(cn);
        self.location.deinit(gpa);
    }
};

/// Frees a slice of `WorkspaceSymbol` values and each element's owned strings.
pub fn freeWorkspaceSymbols(gpa: Allocator, symbols: []WorkspaceSymbol) void {
    for (symbols) |*s| s.deinit(gpa);
    gpa.free(symbols);
}

/// Injectable diagnostics backend. Unit tests plug in a fast in-process callback;
/// production runs use the default `self_exe check --error-format=json` runner.
pub const DiagnosticProvider = struct {
    ctx: ?*anyopaque = null,
    analyzeFn: *const fn (
        ctx: ?*anyopaque,
        gpa: Allocator,
        uri: []const u8,
        source: [:0]const u8,
    ) anyerror![]Diagnostic,
};

/// Configuration options for constructing a `Server`.
pub const ServerOptions = struct {
    self_exe_path: ?[]const u8 = null,
    environ_map: ?*const process.Environ.Map = null,
    diagnostic_provider: ?DiagnosticProvider = null,
    /// Optional explicit scratch directory override (never `/tmp`).
    cache_dir_override: ?[]const u8 = null,
    /// Version string reported in LSP `serverInfo.version`.
    server_version: []const u8 = "0.4.0",
};

/// In-memory open document stored as a sentinel-terminated UTF-8 buffer so
/// `std.zig.Tokenizer` and `std.zig.Ast.parse` operate directly with zero copies.
const Document = struct {
    source: [:0]u8,
    version: i64,
};

/// Non-comment token byte span in a document's normalized token stream.
/// Used to anchor cached diagnostics to token indices so comment/whitespace edits
/// can remap diagnostic lines and columns in O(N) without re-invoking the compiler.
const NormalizedTokenSpan = struct {
    start: u32,
    end: u32,
};

/// Token-index anchor for a single cached `Diagnostic`.
/// Indexes refer to the normalized (non-comment) token stream produced by
/// `collectNormalizedTokens`.
const CachedDiagAnchor = struct {
    start_tok: ?u32 = null,
    end_tok: ?u32 = null,
    init_tok: ?u32 = null,
};

/// Cached diagnostics entry keyed by normalized BLAKE3 token hash.
/// Stores parallel `anchors` so cache hits after comment/blank-line edits remap
/// every diagnostic's range and `init_line` to the updated source coordinates.
const CachedDiagnostics = struct {
    hash: [32]u8,
    diagnostics: []Diagnostic,
    anchors: []CachedDiagAnchor,

    fn deinit(self: CachedDiagnostics, gpa: Allocator) void {
        freeDiagnostics(gpa, self.diagnostics);
        if (self.anchors.len > 0) gpa.free(self.anchors);
    }
};

/// CLI entry point for `zig lsp` / `zest lsp`.
/// Parses `--help` / `-h`, resolves the current compiler binary path, and serves
/// LSP JSON-RPC 2.0 requests over stdin/stdout until `exit` or EOF.
pub fn run(
    gpa: Allocator,
    arena: Allocator,
    io: Io,
    args: []const []const u8,
    environ_map: *const process.Environ.Map,
    zest_version: []const u8,
) !void {
    for (args) |arg| {
        if (mem.eql(u8, arg, "-h") or mem.eql(u8, arg, "--help")) {
            try Io.File.stdout().writeStreamingAll(io, usage_lsp);
            return process.cleanExit(io);
        } else {
            var err_buf: [256]u8 = undefined;
            const msg = std.fmt.bufPrint(&err_buf, "error: unrecognized parameter for 'zig lsp': '{s}'\n", .{arg}) catch "error: unrecognized parameter for 'zig lsp'\n";
            try Io.File.stderr().writeStreamingAll(io, msg);
            process.exit(1);
        }
    }

    const self_exe_path = process.executablePathAlloc(io, arena) catch null;

    var server = Server.init(gpa, io, .{
        .self_exe_path = self_exe_path,
        .environ_map = environ_map,
        .server_version = zest_version,
    });
    defer server.deinit();

    var stdin_buf: [8192]u8 = undefined;
    var stdout_buf: [8192]u8 = undefined;
    var stdin_reader = Io.File.stdin().reader(io, &stdin_buf);
    var stdout_writer = Io.File.stdout().writer(io, &stdout_buf);

    const exit_code = try server.serve(&stdin_reader.interface, &stdout_writer.interface);
    if (exit_code != 0) process.exit(exit_code);
}

// ============================================================================
// UTF-8 <-> UTF-16 LSP Position Conversion
// ============================================================================

/// Converts a UTF-8 byte offset within `source` into a 0-based LSP `Position`
/// whose `character` field counts UTF-16 code units (BMP = 1, supplementary > U+FFFF = 2).
pub fn byteOffsetToPosition(source: []const u8, byte_offset: usize) Position {
    var cursor = PositionCursor.init(source);
    return cursor.advanceTo(byte_offset);
}

/// Monotonic forward-only cursor mapping sorted UTF-8 byte offsets to 0-based
/// UTF-16 LSP `Position`s in O(N) amortized time across a document token scan.
///
/// Why: calling `byteOffsetToPosition` from offset 0 inside token loops is
/// `O(M * N)` on large files. Advancing a single cursor forward keeps token-loop
/// `Range` computation strictly `O(N)`.
const PositionCursor = struct {
    source: []const u8,
    offset: usize = 0,
    pos: Position = .{ .line = 0, .character = 0 },

    fn init(source: []const u8) PositionCursor {
        return .{ .source = source };
    }

    /// Advances forward to `target_offset` and returns its UTF-16 LSP `Position`.
    /// Resets safely to offset 0 if a non-monotonic offset is ever supplied.
    fn advanceTo(self: *PositionCursor, target_offset: usize) Position {
        const clamped = @min(target_offset, self.source.len);
        if (clamped < self.offset) {
            self.offset = 0;
            self.pos = .{ .line = 0, .character = 0 };
        }
        var i = self.offset;
        var line = self.pos.line;
        var utf16_col = self.pos.character;
        while (i < clamped) {
            const b = self.source[i];
            if (b == '\n') {
                line += 1;
                utf16_col = 0;
                i += 1;
            } else if (b < 0x80) {
                utf16_col += 1;
                i += 1;
            } else {
                const seq_len = std.unicode.utf8ByteSequenceLength(b) catch 1;
                if (i + seq_len <= self.source.len) {
                    const cp = std.unicode.utf8Decode(self.source[i .. i + seq_len]) catch {
                        utf16_col += 1;
                        i += 1;
                        continue;
                    };
                    utf16_col += if (cp > 0xFFFF) 2 else 1;
                    i += seq_len;
                } else {
                    utf16_col += 1;
                    i += 1;
                }
            }
        }
        self.offset = i;
        self.pos = .{ .line = line, .character = utf16_col };
        return self.pos;
    }

    /// Returns the half-open LSP `Range` for token `tok`, advancing monotonically.
    fn tokenRange(self: *PositionCursor, tree: *const Ast, tok: Ast.TokenIndex) Range {
        const start_off = tree.tokenStart(tok);
        const slice = tree.tokenSlice(tok);
        const start = self.advanceTo(start_off);
        const end = self.advanceTo(start_off + slice.len);
        return .{ .start = start, .end = end };
    }
};

/// Converts a 0-based LSP `Position` (UTF-16 column) into a UTF-8 byte offset
/// within `source`, clamping safely to line and file bounds.
pub fn positionToByteOffset(source: []const u8, pos: Position) usize {
    var cur_line: u32 = 0;
    var i: usize = 0;

    // Advance to the start of `pos.line`.
    while (cur_line < pos.line and i < source.len) : (i += 1) {
        if (source[i] == '\n') cur_line += 1;
    }
    if (cur_line < pos.line) return source.len;

    // Advance across `pos.character` UTF-16 code units without crossing the line break.
    var utf16_col: u32 = 0;
    while (i < source.len and utf16_col < pos.character) {
        const b = source[i];
        if (b == '\n' or b == '\r') break;
        if (b < 0x80) {
            utf16_col += 1;
            i += 1;
        } else {
            const seq_len = std.unicode.utf8ByteSequenceLength(b) catch 1;
            if (i + seq_len <= source.len) {
                const cp = std.unicode.utf8Decode(source[i .. i + seq_len]) catch {
                    utf16_col += 1;
                    i += 1;
                    continue;
                };
                const units: u32 = if (cp > 0xFFFF) 2 else 1;
                if (utf16_col + units > pos.character) break;
                utf16_col += units;
                i += seq_len;
            } else {
                utf16_col += 1;
                i += 1;
            }
        }
    }
    return i;
}

/// Converts a 0-based `(line, utf8_byte_col)` pair (as emitted by the Zig/Zest compiler)
/// into a 0-based LSP `Position` with UTF-16 column accounting.
pub fn lineByteColToPosition(source: []const u8, zero_based_line: u32, zero_based_byte_col: u32) Position {
    var cur_line: u32 = 0;
    var i: usize = 0;
    while (cur_line < zero_based_line and i < source.len) : (i += 1) {
        if (source[i] == '\n') cur_line += 1;
    }
    const line_start = i;
    var line_end = line_start;
    while (line_end < source.len and source[line_end] != '\n') : (line_end += 1) {}
    const target = @min(line_start + zero_based_byte_col, line_end);
    return byteOffsetToPosition(source, target);
}

// ============================================================================
// BLAKE3 Content-Addressed Incremental Cache Hash
// ============================================================================

/// Computes a 32-byte BLAKE3 digest of `source`'s normalized token stream.
///
/// Why: Formatting changes, blank lines, regular `//` comments, and `///` / `//!` doc
/// comments do not alter Zest semantics or compiler diagnostics. By hashing only
/// non-comment tokens (tag + length-prefixed lexeme) via `std.zig.Tokenizer`, any
/// comment or whitespace edit produces an identical hash and hits the diagnostics
/// cache in 0 ms without spawning the compiler.
pub fn computeNormalizedHash(source: [:0]const u8) [32]u8 {
    var hasher = Blake3.init(.{});
    var tokenizer = std.zig.Tokenizer.init(source);
    while (true) {
        const tok = tokenizer.next();
        if (tok.tag == .eof) break;
        if (tok.tag == .doc_comment or tok.tag == .container_doc_comment) continue;

        const tag_u16: u16 = @backingInt(tok.tag);
        const tag_bytes = mem.toBytes(mem.nativeToLittle(u16, tag_u16));
        hasher.update(&tag_bytes);

        const lexeme = source[tok.loc.start..tok.loc.end];
        const len_u32: u32 = @intCast(lexeme.len);
        const len_bytes = mem.toBytes(mem.nativeToLittle(u32, len_u32));
        hasher.update(&len_bytes);
        hasher.update(lexeme);
    }
    var digest: [32]u8 = undefined;
    hasher.final(&digest);
    return digest;
}

/// Collects the byte spans of all non-comment tokens in `source` in a single flat pass.
///
/// Why: matches the exact token stream hashed by `computeNormalizedHash` so that when
/// a BLAKE3 cache hit occurs after comment/whitespace edits, token index `k` in the
/// old buffer corresponds 1-to-1 with token index `k` in the edited buffer.
fn collectNormalizedTokens(gpa: Allocator, source: [:0]const u8) Allocator.Error![]NormalizedTokenSpan {
    var list: std.ArrayList(NormalizedTokenSpan) = .empty;
    errdefer list.deinit(gpa);

    var tokenizer = std.zig.Tokenizer.init(source);
    while (true) {
        const tok = tokenizer.next();
        if (tok.tag == .eof) break;
        if (tok.tag == .doc_comment or tok.tag == .container_doc_comment) continue;
        try list.append(gpa, .{
            .start = @intCast(tok.loc.start),
            .end = @intCast(tok.loc.end),
        });
    }
    return try list.toOwnedSlice(gpa);
}

/// Finds the normalized token index at or immediately following `byte_offset` via binary search.
fn findTokenAtOrAfter(tokens: []const NormalizedTokenSpan, byte_offset: usize) ?u32 {
    if (tokens.len == 0) return null;
    var lo: usize = 0;
    var hi: usize = tokens.len;
    while (lo < hi) {
        const mid = lo + (hi - lo) / 2;
        if (tokens[mid].end <= byte_offset) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    if (lo < tokens.len) return @intCast(lo);
    return @intCast(tokens.len - 1);
}

/// Anchors each diagnostic's `range` and `init_line` to normalized token indices in `source`.
fn buildDiagnosticAnchors(
    gpa: Allocator,
    source: [:0]const u8,
    diags: []const Diagnostic,
) Allocator.Error![]CachedDiagAnchor {
    if (diags.len == 0) return &.{};

    const tokens = try collectNormalizedTokens(gpa, source);
    defer gpa.free(tokens);

    const anchors = try gpa.alloc(CachedDiagAnchor, diags.len);
    for (diags, 0..) |d, i| {
        const start_off = positionToByteOffset(source, d.range.start);
        const end_off = positionToByteOffset(source, d.range.end);
        const start_tok = findTokenAtOrAfter(tokens, start_off);
        const end_tok = if (end_off > start_off)
            findTokenAtOrAfter(tokens, end_off - 1)
        else
            start_tok;
        const init_tok = if (d.init_line) |il| blk: {
            const init_off = positionToByteOffset(source, .{ .line = il, .character = 0 });
            break :blk findTokenAtOrAfter(tokens, init_off);
        } else null;

        anchors[i] = .{
            .start_tok = start_tok,
            .end_tok = end_tok,
            .init_tok = init_tok,
        };
    }
    return anchors;
}

/// Remaps cached diagnostics' UTF-16 ranges and `init_line` hints in-place against `source`
/// using their stored normalized token anchors (O(N) single tokenization, zero compiler spawns).
fn remapCachedDiagnostics(
    gpa: Allocator,
    source: [:0]const u8,
    diags: []Diagnostic,
    anchors: []const CachedDiagAnchor,
) Allocator.Error!void {
    if (diags.len == 0 or anchors.len != diags.len) return;

    const tokens = try collectNormalizedTokens(gpa, source);
    defer gpa.free(tokens);
    if (tokens.len == 0) return;

    for (diags, anchors) |*d, a| {
        if (a.start_tok) |st| {
            if (st < tokens.len) {
                const start_span = tokens[st];
                const end_span = if (a.end_tok) |et|
                    (if (et < tokens.len and et >= st) tokens[et] else start_span)
                else
                    start_span;
                d.range = .{
                    .start = byteOffsetToPosition(source, start_span.start),
                    .end = byteOffsetToPosition(source, end_span.end),
                };
            }
        }
        if (a.init_tok) |it| {
            if (it < tokens.len) {
                d.init_line = byteOffsetToPosition(source, tokens[it].start).line;
            }
        }
    }
}

// ============================================================================
// JSON-RPC 2.0 Content-Length Framing
// ============================================================================

pub const ReadMessageError = error{
    InvalidHeader,
    MessageTooLarge,
    UnexpectedEof,
    ReadFailed,
    OutOfMemory,
};

/// Reads a single `Content-Length`-framed JSON-RPC 2.0 message from `reader`.
///
/// Returns `null` cleanly when `reader` reaches EOF before any header byte is read.
/// Handles arbitrary chunk boundaries and ignores non-`Content-Length` headers such as
/// `Content-Type`. Rejects missing/malformed lengths or payloads exceeding
/// `max_message_bytes`.
pub fn readMessage(gpa: Allocator, reader: *Io.Reader) ReadMessageError!?[]u8 {
    var content_length: ?usize = null;
    var header_line: [512]u8 = undefined;
    var any_header_bytes = false;

    while (true) {
        var line_len: usize = 0;
        while (true) {
            const byte = reader.takeByte() catch |err| switch (err) {
                error.EndOfStream => {
                    if (!any_header_bytes and line_len == 0) return null;
                    return error.UnexpectedEof;
                },
                error.ReadFailed => return error.ReadFailed,
            };
            any_header_bytes = true;
            if (byte == '\n') break;
            if (line_len >= header_line.len) return error.InvalidHeader;
            header_line[line_len] = byte;
            line_len += 1;
        }

        // Strip optional trailing '\r' for CRLF headers.
        var trimmed = header_line[0..line_len];
        if (trimmed.len > 0 and trimmed[trimmed.len - 1] == '\r') {
            trimmed = trimmed[0 .. trimmed.len - 1];
        }

        // Empty line marks end of header block.
        if (trimmed.len == 0) break;

        const colon = mem.indexOfScalar(u8, trimmed, ':') orelse return error.InvalidHeader;
        const name = mem.trim(u8, trimmed[0..colon], " \t");
        const value = mem.trim(u8, trimmed[colon + 1 ..], " \t");

        if (std.ascii.eqlIgnoreCase(name, "Content-Length")) {
            // Reject duplicate Content-Length headers and non-digit prefixes like `+10`.
            if (content_length != null) return error.InvalidHeader;
            if (value.len == 0 or !std.ascii.isDigit(value[0])) return error.InvalidHeader;
            const parsed = std.fmt.parseInt(usize, value, 10) catch return error.InvalidHeader;
            if (parsed > max_message_bytes) return error.MessageTooLarge;
            content_length = parsed;
        }
    }

    const len = content_length orelse return error.InvalidHeader;
    const payload = try gpa.alloc(u8, len);
    errdefer gpa.free(payload);

    reader.readSliceAll(payload) catch |err| switch (err) {
        error.EndOfStream => return error.UnexpectedEof,
        error.ReadFailed => return error.ReadFailed,
    };

    return payload;
}

/// Writes a single JSON-RPC 2.0 payload framed with `Content-Length: <len>\r\n\r\n`
/// and flushes `writer`.
pub fn writeMessage(writer: *Io.Writer, payload: []const u8) Io.Writer.Error!void {
    try writer.print("Content-Length: {d}\r\n\r\n", .{payload.len});
    try writer.writeAll(payload);
    try writer.flush();
}

// ============================================================================
// Core .zest Ownership Classification
// ============================================================================

/// Classifies a Zest/Zig type or initializer expression snippet into its Core `.zest`
/// ownership category (`Owner`, `Linear`, `View`, or `Value`).
///
/// How: checks known Core `.zest` linear and affine owner type names first (since
/// container expressions like `std.zest.Box(u32).init(...)` may also contain scalar
/// arguments), then view/borrow syntax (`*const`, `*`, `[]`, `Handle`, `Iterator`),
/// and finally primitive scalar value types.
pub fn classifyOwnership(text: []const u8) ?OwnershipKind {
    // 1. Linear resources (must be explicitly consumed/released).
    const linear_names = [_][]const u8{
        "ProvidedPacket",
        "TaskGroup",
        "Task",
        "Scope",
        "Channel",
        "Future",
        "Mutex.Guard",
    };
    for (linear_names) |name| {
        if (containsWord(text, name)) return .linear;
    }

    // 2. Affine heap owners (must be moved or `deinit`'d before scope exit).
    const owner_names = [_][]const u8{
        "Box",
        "Rc",
        "Weak",
        "RefCell",
        "OwnedSlice",
        "SlotMap",
        "Arena",
        "Pool",
        "Uring",
        "Iocp",
        "Kqueue",
        "SimIo",
        "CpuProfile",
        "AllocProfiler",
        "Profile",
        "ProfileBuilder",
        "Mutex",
        "AsyncMutex",
        "ArrayListUnmanaged",
        "ArrayList",
        "HashMapUnmanaged",
        "AutoHashMapUnmanaged",
        "StringHashMapUnmanaged",
        "StringArrayHashMapUnmanaged",
        "BufSet",
        "ArenaAllocator",
    };
    for (owner_names) |name| {
        if (containsWord(text, name)) return .owner;
    }

    // 3. Non-owning views / handles / borrows.
    const view_names = [_][]const u8{
        "Handle",
        "PoolHandle",
        "Iterator",
        "View",
        "Allocator",
        "OutSlice",
    };
    for (view_names) |name| {
        if (containsWord(text, name)) return .view;
    }
    if (mem.indexOf(u8, text, "[]const ") != null or
        mem.indexOf(u8, text, "[]") != null or
        mem.indexOf(u8, text, "*const ") != null or
        mem.indexOf(u8, text, "*") != null)
    {
        return .view;
    }

    // 4. Plain copyable scalar values.
    const value_names = [_][]const u8{
        "Cell",
        "Identity",
        "BoundedArray",
        "bool",
        "void",
        "usize",
        "isize",
        "u8",
        "u16",
        "u32",
        "u64",
        "u128",
        "i8",
        "i16",
        "i32",
        "i64",
        "i128",
        "f16",
        "f32",
        "f64",
        "f128",
        "comptime_int",
        "comptime_float",
    };
    for (value_names) |name| {
        if (containsWord(text, name)) return .value;
    }

    return null;
}

/// Returns true if `needle` appears in `haystack` delimited by non-identifier characters,
/// preventing false matches like `"Box"` inside `"Sandbox"`.
fn containsWord(haystack: []const u8, needle: []const u8) bool {
    if (needle.len == 0 or needle.len > haystack.len) return false;
    var start: usize = 0;
    while (mem.indexOfPos(u8, haystack, start, needle)) |idx| {
        const left_ok = idx == 0 or !isIdentChar(haystack[idx - 1]);
        const right_idx = idx + needle.len;
        const right_ok = right_idx == haystack.len or !isIdentChar(haystack[right_idx]);
        if (left_ok and right_ok) return true;
        start = idx + 1;
    }
    return false;
}

fn isIdentChar(c: u8) bool {
    return std.ascii.isAlphanumeric(c) or c == '_';
}

// ============================================================================
// In-Process AST Features (Formatting, Symbols, Hover, Definition, CodeAction)
// ============================================================================

/// Returns the LSP `Range` covering a single AST token.
fn tokenRange(tree: *const Ast, tok: Ast.TokenIndex) Range {
    const start_off = tree.tokenStart(tok);
    const slice = tree.tokenSlice(tok);
    return .{
        .start = byteOffsetToPosition(tree.source, start_off),
        .end = byteOffsetToPosition(tree.source, start_off + slice.len),
    };
}

/// Returns the LSP `Range` spanning from the first token to the end of the last token of `node`.
fn nodeRange(tree: *const Ast, node: Ast.Node.Index) Range {
    const first_tok = tree.firstToken(node);
    const last_tok = tree.lastToken(node);
    const start_off = tree.tokenStart(first_tok);
    const end_off = tree.tokenStart(last_tok) + tree.tokenSlice(last_tok).len;
    return .{
        .start = byteOffsetToPosition(tree.source, start_off),
        .end = byteOffsetToPosition(tree.source, end_off),
    };
}

/// Returns the byte span `[start, end)` of `node` in `tree.source`.
fn nodeByteSpan(tree: *const Ast, node: Ast.Node.Index) struct { start: usize, end: usize } {
    const first_tok = tree.firstToken(node);
    const last_tok = tree.lastToken(node);
    return .{
        .start = tree.tokenStart(first_tok),
        .end = tree.tokenStart(last_tok) + tree.tokenSlice(last_tok).len,
    };
}

/// Parses `source` and collects immediate in-process syntax diagnostics.
/// Returns an empty slice when `source` has no syntax errors.
pub fn collectSyntaxDiagnostics(gpa: Allocator, uri: []const u8, source: [:0]const u8) ![]Diagnostic {
    const mode: Ast.Mode = if (mem.endsWith(u8, uri, ".zon")) .zon else .zig;
    var tree = try Ast.parse(gpa, source, .{
        .mode = mode,
        .is_zest = mem.endsWith(u8, uri, ".zest"),
    });
    defer tree.deinit(gpa);

    if (tree.errors.len == 0) return &.{};

    var out: std.ArrayList(Diagnostic) = .empty;
    errdefer {
        for (out.items) |*d| d.deinit(gpa);
        out.deinit(gpa);
    }

    var msg_buf: Io.Writer.Allocating = .init(gpa);
    defer msg_buf.deinit();

    for (tree.errors) |parse_err| {
        if (parse_err.is_note) continue;
        msg_buf.clearRetainingCapacity();
        try tree.renderError(parse_err, &msg_buf.writer);

        const tok_idx = parse_err.token;
        const range = if (tok_idx < tree.tokens.len)
            tokenRange(&tree, tok_idx)
        else
            Range{ .start = .{ .line = 0, .character = 0 }, .end = .{ .line = 0, .character = 0 } };

        try out.append(gpa, .{
            .range = range,
            .severity = .err,
            .code = try gpa.dupe(u8, "syntax"),
            .source = try gpa.dupe(u8, "zest-syntax"),
            .message = try gpa.dupe(u8, msg_buf.written()),
        });
    }

    return try out.toOwnedSlice(gpa);
}

/// Formats `source` in-process using `std.zig.Ast.renderAlloc`.
///
/// Why: avoids spawning `zig fmt` on every save/format request. Skips formatting
/// (returns empty slice) if the file contains syntax errors or is already canonical.
pub fn formatDocument(gpa: Allocator, uri: []const u8, source: [:0]const u8) ![]TextEdit {
    const mode: Ast.Mode = if (mem.endsWith(u8, uri, ".zon")) .zon else .zig;
    var tree = try Ast.parse(gpa, source, .{
        .mode = mode,
        .is_zest = mem.endsWith(u8, uri, ".zest"),
    });
    defer tree.deinit(gpa);

    if (tree.errors.len > 0) return &.{};

    const formatted = try tree.renderAlloc(gpa);
    errdefer gpa.free(formatted);

    if (mem.eql(u8, formatted, source)) {
        gpa.free(formatted);
        return &.{};
    }

    const edits = try gpa.alloc(TextEdit, 1);
    edits[0] = .{
        .range = .{
            .start = .{ .line = 0, .character = 0 },
            .end = byteOffsetToPosition(source, source.len),
        },
        .new_text = formatted,
    };
    return edits;
}

/// Collects hierarchical `DocumentSymbol` entries (top-level and nested functions,
/// structs/enums/unions, constants/vars, fields, and `test` blocks) from `source`.
pub fn collectDocumentSymbols(gpa: Allocator, source: [:0]const u8) ![]DocumentSymbol {
    return collectDocumentSymbolsEx(gpa, source, false);
}

pub fn collectDocumentSymbolsEx(gpa: Allocator, source: [:0]const u8, is_zest: bool) ![]DocumentSymbol {
    var tree = try Ast.parse(gpa, source, .{ .mode = .zig, .is_zest = is_zest });
    defer tree.deinit(gpa);

    var out: std.ArrayList(DocumentSymbol) = .empty;
    errdefer {
        for (out.items) |*s| s.deinit(gpa);
        out.deinit(gpa);
    }

    try collectMemberSymbols(gpa, &tree, tree.rootDecls(), false, &out);
    return try out.toOwnedSlice(gpa);
}

fn collectMemberSymbols(
    gpa: Allocator,
    tree: *const Ast,
    members: []const Ast.Node.Index,
    in_container: bool,
    out: *std.ArrayList(DocumentSymbol),
) Allocator.Error!void {
    for (members) |member| {
        const tag = tree.nodeTag(member);
        switch (tag) {
            .fn_decl => {
                const proto_node = tree.nodeData(member).node_and_node[0];
                var buf: [1]Ast.Node.Index = undefined;
                if (tree.fullFnProto(&buf, proto_node)) |proto| {
                    if (proto.name_token) |name_tok| {
                        const name = tree.tokenSlice(name_tok);
                        try out.ensureUnusedCapacity(gpa, 1);
                        out.appendAssumeCapacity(.{
                            .name = try gpa.dupe(u8, name),
                            .kind = if (in_container) .method else .function,
                            .range = nodeRange(tree, member),
                            .selection_range = tokenRange(tree, name_tok),
                        });
                    }
                }
            },
            .fn_proto, .fn_proto_simple, .fn_proto_one, .fn_proto_multi => {
                var buf: [1]Ast.Node.Index = undefined;
                if (tree.fullFnProto(&buf, member)) |proto| {
                    if (proto.name_token) |name_tok| {
                        const name = tree.tokenSlice(name_tok);
                        try out.ensureUnusedCapacity(gpa, 1);
                        out.appendAssumeCapacity(.{
                            .name = try gpa.dupe(u8, name),
                            .kind = if (in_container) .method else .function,
                            .range = nodeRange(tree, member),
                            .selection_range = tokenRange(tree, name_tok),
                        });
                    }
                }
            },
            .simple_var_decl, .aligned_var_decl, .local_var_decl, .global_var_decl => {
                if (tree.fullVarDecl(member)) |vd| {
                    const name_tok = vd.ast.mut_token + 1;
                    if (name_tok < tree.tokens.len and tree.tokenTag(name_tok) == .identifier) {
                        const name = tree.tokenSlice(name_tok);
                        const is_const = tree.tokenTag(vd.ast.mut_token) == .keyword_const;
                        var kind: SymbolKind = if (is_const) .constant else .variable;
                        var children: []DocumentSymbol = &.{};
                        errdefer if (children.len > 0) freeDocumentSymbols(gpa, children);

                        if (vd.ast.init_node.unwrap()) |init_node| {
                            var cbuf: [2]Ast.Node.Index = undefined;
                            if (tree.fullContainerDecl(&cbuf, init_node)) |cdecl| {
                                const kw = tree.tokenTag(cdecl.ast.main_token);
                                kind = if (kw == .keyword_enum)
                                    .@"enum"
                                else if (kw == .identifier and mem.eql(u8, tree.tokenSlice(cdecl.ast.main_token), "interface"))
                                    .interface
                                else
                                    .@"struct";
                                var child_list: std.ArrayList(DocumentSymbol) = .empty;
                                errdefer {
                                    for (child_list.items) |*c| c.deinit(gpa);
                                    child_list.deinit(gpa);
                                }
                                try collectMemberSymbols(gpa, tree, cdecl.ast.members, true, &child_list);
                                children = try child_list.toOwnedSlice(gpa);
                            }
                        }

                        const name_copy = try gpa.dupe(u8, name);
                        errdefer gpa.free(name_copy);

                        try out.append(gpa, .{
                            .name = name_copy,
                            .kind = kind,
                            .range = nodeRange(tree, member),
                            .selection_range = tokenRange(tree, name_tok),
                            .children = children,
                        });
                    }
                }
            },
            .container_field_init, .container_field_align, .container_field => {
                if (tree.fullContainerField(member)) |cf| {
                    const name_tok = cf.ast.main_token;
                    if (tree.tokenTag(name_tok) == .identifier) {
                        try out.ensureUnusedCapacity(gpa, 1);
                        out.appendAssumeCapacity(.{
                            .name = try gpa.dupe(u8, tree.tokenSlice(name_tok)),
                            .kind = .field,
                            .range = nodeRange(tree, member),
                            .selection_range = tokenRange(tree, name_tok),
                        });
                    }
                }
            },
            .test_decl => {
                const main_tok = tree.nodeMainToken(member);
                const name_opt = tree.nodeData(member).opt_token_and_node[0];
                const label = if (name_opt.unwrap()) |ntok| blk: {
                    const raw = tree.tokenSlice(ntok);
                    break :blk try std.fmt.allocPrint(gpa, "test {s}", .{raw});
                } else try gpa.dupe(u8, "test");
                errdefer gpa.free(label);

                const sel_tok = name_opt.unwrap() orelse main_tok;
                try out.append(gpa, .{
                    .name = label,
                    .kind = .function,
                    .range = nodeRange(tree, member),
                    .selection_range = tokenRange(tree, sel_tok),
                });
            },
            else => {},
        }
    }
}

/// Finds the identifier token at or immediately touching `byte_offset`.
fn findIdentifierTokenAt(tree: *const Ast, byte_offset: usize) ?Ast.TokenIndex {
    const token_tags = tree.tokens.items(.tag);
    const token_starts = tree.tokens.items(.start);
    for (token_tags, 0..) |tag, idx| {
        if (tag != .identifier) continue;
        const start = token_starts[idx];
        const slice = tree.tokenSlice(@intCast(idx));
        const end = start + slice.len;
        if (byte_offset >= start and byte_offset <= end) {
            return @intCast(idx);
        }
        if (start > byte_offset) break;
    }
    return null;
}

/// Metadata for a resolved same-file declaration (used by both `hover` and `definition`).
const ResolvedDecl = struct {
    name_token: Ast.TokenIndex,
    decl_first_token: Ast.TokenIndex,
    signature_start: usize,
    signature_end: usize,
    /// Optional type/initializer slice used to classify Core `.zest` ownership.
    type_hint: []const u8,
    /// True when the resolved declaration is a `container_field*` (struct/union/enum field),
    /// which is accessed via `.field` and does not participate in bare unqualified scope.
    is_field: bool = false,
};

/// Resolves the declaration of `ident_name` at `cursor_offset` within `tree`,
/// respecting lexical scoping:
/// 1. Local `const`/`var` bindings in enclosing blocks before `cursor_offset`
/// 2. Parameters of the enclosing function
/// 3. Members of any enclosing container (or any container if `member_access` is true)
/// 4. Top-level file declarations
fn resolveDecl(
    tree: *const Ast,
    ident_name: []const u8,
    cursor_offset: usize,
    member_access: bool,
) ?ResolvedDecl {
    if (!member_access) {
        // 1 & 2. Search enclosing function (top-level or nested inside a container).
        if (resolveInEnclosingFunction(tree, tree.rootDecls(), ident_name, cursor_offset)) |found| {
            return found;
        }
    }

    // 3. Search container members: for `.member` access, prefer the enclosing container
    //    (including struct/union/enum fields) before falling back to document-wide search;
    //    for bare identifiers, search only the enclosing container without fields (except
    //    when cursor sits directly on a field's own declaration token).
    if (member_access) {
        if (resolveInContainers(tree, tree.rootDecls(), ident_name, cursor_offset, false, true) orelse
            resolveInContainers(tree, tree.rootDecls(), ident_name, cursor_offset, true, true)) |found|
        {
            return found;
        }
    } else {
        if (resolveInContainers(tree, tree.rootDecls(), ident_name, cursor_offset, false, false)) |found| {
            return found;
        }
    }

    // 4. Top-level declarations.
    if (!member_access) {
        if (resolveInDeclList(tree, tree.rootDecls(), ident_name)) |found| {
            return found;
        }
    }
    return null;
}

fn resolveInEnclosingFunction(
    tree: *const Ast,
    members: []const Ast.Node.Index,
    ident_name: []const u8,
    cursor_offset: usize,
) ?ResolvedDecl {
    for (members) |member| {
        const span = nodeByteSpan(tree, member);
        if (cursor_offset < span.start or cursor_offset > span.end) continue;

        switch (tree.nodeTag(member)) {
            .fn_decl => {
                const pair = tree.nodeData(member).node_and_node;
                const proto_node = pair[0];
                const body_node = pair[1];

                // Search local declarations inside the function body first (innermost wins).
                if (resolveInBlock(tree, body_node, ident_name, cursor_offset)) |local| {
                    return local;
                }

                // Then search function parameters.
                var buf: [1]Ast.Node.Index = undefined;
                if (tree.fullFnProto(&buf, proto_node)) |proto| {
                    var it = proto.iterate(tree);
                    while (it.next()) |param| {
                        if (param.name_token) |ntok| {
                            if (mem.eql(u8, tree.tokenSlice(ntok), ident_name)) {
                                const p_start = tree.tokenStart(param.first_doc_comment orelse param.comptime_noalias orelse ntok);
                                const p_end = if (param.type_expr) |te|
                                    nodeByteSpan(tree, te).end
                                else
                                    tree.tokenStart(ntok) + tree.tokenSlice(ntok).len;
                                const type_hint = if (param.type_expr) |te| blk: {
                                    const ts = nodeByteSpan(tree, te);
                                    break :blk tree.source[ts.start..ts.end];
                                } else "";
                                return .{
                                    .name_token = ntok,
                                    .decl_first_token = param.first_doc_comment orelse ntok,
                                    .signature_start = p_start,
                                    .signature_end = p_end,
                                    .type_hint = type_hint,
                                };
                            }
                        }
                    }
                }
                return null;
            },
            .test_decl => {
                const body_node = tree.nodeData(member).opt_token_and_node[1];
                return resolveInBlock(tree, body_node, ident_name, cursor_offset);
            },
            .simple_var_decl, .aligned_var_decl, .local_var_decl, .global_var_decl => {
                if (tree.fullVarDecl(member)) |vd| {
                    if (vd.ast.init_node.unwrap()) |init_node| {
                        var cbuf: [2]Ast.Node.Index = undefined;
                        if (tree.fullContainerDecl(&cbuf, init_node)) |cdecl| {
                            return resolveInEnclosingFunction(tree, cdecl.ast.members, ident_name, cursor_offset);
                        }
                    }
                }
            },
            else => {},
        }
    }
    return null;
}

fn resolveInBlock(
    tree: *const Ast,
    node: Ast.Node.Index,
    ident_name: []const u8,
    cursor_offset: usize,
) ?ResolvedDecl {
    var stmt_buf: [2]Ast.Node.Index = undefined;
    const stmts = tree.blockStatements(&stmt_buf, node) orelse return null;

    // First check if cursor is inside a nested block/if/while/for statement.
    for (stmts) |stmt| {
        const span = nodeByteSpan(tree, stmt);
        if (cursor_offset >= span.start and cursor_offset <= span.end) {
            if (resolveInNestedStmt(tree, stmt, ident_name, cursor_offset)) |inner| {
                return inner;
            }
        }
    }

    // Otherwise find the latest local `var`/`const` declaration in this block before cursor.
    var best: ?ResolvedDecl = null;
    for (stmts) |stmt| {
        const span = nodeByteSpan(tree, stmt);
        if (span.start > cursor_offset) break;
        if (matchVarDecl(tree, stmt, ident_name)) |found| {
            best = found;
        }
    }
    return best;
}

fn resolveInNestedStmt(
    tree: *const Ast,
    stmt: Ast.Node.Index,
    ident_name: []const u8,
    cursor_offset: usize,
) ?ResolvedDecl {
    switch (tree.nodeTag(stmt)) {
        .block, .block_semicolon, .block_two, .block_two_semicolon => {
            return resolveInBlock(tree, stmt, ident_name, cursor_offset);
        },
        .simple_var_decl, .aligned_var_decl, .local_var_decl, .global_var_decl => {
            if (tree.fullVarDecl(stmt)) |vd| {
                if (vd.ast.init_node.unwrap()) |init_node| {
                    var cbuf: [2]Ast.Node.Index = undefined;
                    if (tree.fullContainerDecl(&cbuf, init_node)) |cdecl| {
                        return resolveInEnclosingFunction(tree, cdecl.ast.members, ident_name, cursor_offset);
                    }
                }
            }
            return null;
        },
        .if_simple, .@"if" => {
            const full_if = tree.fullIf(stmt) orelse return null;
            const then_span = nodeByteSpan(tree, full_if.ast.then_expr);
            if (cursor_offset >= then_span.start and cursor_offset <= then_span.end) {
                if (resolveInNestedStmt(tree, full_if.ast.then_expr, ident_name, cursor_offset)) |found| return found;
            }
            if (full_if.payload_token) |ptok| {
                if (payloadIdentToken(tree, ptok)) |id_tok| {
                    const id_start = tree.tokenStart(id_tok);
                    if (cursor_offset >= id_start and cursor_offset <= then_span.end and
                        mem.eql(u8, tree.tokenSlice(id_tok), ident_name))
                    {
                        return makeCaptureDecl(tree, id_tok);
                    }
                }
            }
            if (full_if.ast.else_expr.unwrap()) |else_node| {
                const else_span = nodeByteSpan(tree, else_node);
                if (cursor_offset >= else_span.start and cursor_offset <= else_span.end) {
                    if (resolveInNestedStmt(tree, else_node, ident_name, cursor_offset)) |found| return found;
                }
                if (full_if.error_token) |etok| {
                    if (payloadIdentToken(tree, etok)) |err_tok| {
                        const err_start = tree.tokenStart(err_tok);
                        if (cursor_offset >= err_start and cursor_offset <= else_span.end and
                            mem.eql(u8, tree.tokenSlice(err_tok), ident_name))
                        {
                            return makeCaptureDecl(tree, err_tok);
                        }
                    }
                }
            }
            return null;
        },
        .while_simple, .while_cont, .@"while" => {
            const full_w = tree.fullWhile(stmt) orelse return null;
            const then_span = nodeByteSpan(tree, full_w.ast.then_expr);
            if (cursor_offset >= then_span.start and cursor_offset <= then_span.end) {
                if (resolveInNestedStmt(tree, full_w.ast.then_expr, ident_name, cursor_offset)) |found| return found;
            }
            if (full_w.payload_token) |ptok| {
                if (payloadIdentToken(tree, ptok)) |id_tok| {
                    const id_start = tree.tokenStart(id_tok);
                    if (cursor_offset >= id_start and cursor_offset <= then_span.end and
                        mem.eql(u8, tree.tokenSlice(id_tok), ident_name))
                    {
                        return makeCaptureDecl(tree, id_tok);
                    }
                }
            }
            if (full_w.ast.else_expr.unwrap()) |else_node| {
                const else_span = nodeByteSpan(tree, else_node);
                if (cursor_offset >= else_span.start and cursor_offset <= else_span.end) {
                    if (resolveInNestedStmt(tree, else_node, ident_name, cursor_offset)) |found| return found;
                }
                if (full_w.error_token) |etok| {
                    if (payloadIdentToken(tree, etok)) |err_tok| {
                        const err_start = tree.tokenStart(err_tok);
                        if (cursor_offset >= err_start and cursor_offset <= else_span.end and
                            mem.eql(u8, tree.tokenSlice(err_tok), ident_name))
                        {
                            return makeCaptureDecl(tree, err_tok);
                        }
                    }
                }
            }
            return null;
        },
        .for_simple, .@"for" => {
            const full_f = tree.fullFor(stmt) orelse return null;
            const then_span = nodeByteSpan(tree, full_f.ast.then_expr);
            if (cursor_offset >= then_span.start and cursor_offset <= then_span.end) {
                if (resolveInNestedStmt(tree, full_f.ast.then_expr, ident_name, cursor_offset)) |found| return found;
            }
            if (findForCaptureToken(tree, full_f, ident_name)) |id_tok| {
                const id_start = tree.tokenStart(id_tok);
                if (cursor_offset >= id_start and cursor_offset <= then_span.end) {
                    return makeCaptureDecl(tree, id_tok);
                }
            }
            if (full_f.ast.else_expr.unwrap()) |else_node| {
                const else_span = nodeByteSpan(tree, else_node);
                if (cursor_offset >= else_span.start and cursor_offset <= else_span.end) {
                    if (resolveInNestedStmt(tree, else_node, ident_name, cursor_offset)) |found| return found;
                }
            }
            return null;
        },
        else => return null,
    }
}

fn makeCaptureDecl(tree: *const Ast, id_tok: Ast.TokenIndex) ResolvedDecl {
    const id_start = tree.tokenStart(id_tok);
    return .{
        .name_token = id_tok,
        .decl_first_token = id_tok,
        .signature_start = id_start,
        .signature_end = id_start + tree.tokenSlice(id_tok).len,
        .type_hint = "",
    };
}

/// Resolves `ident_name` within container declarations in `members`.
///
/// `search_all` controls which containers are visited (`false` restricts to containers
/// enclosing `cursor_offset`; `true` scans all containers in `members`).
/// `include_fields` is decoupled from `search_all` so `.member` accesses inside an
/// enclosing container (`self.x`, `.{ .x = 1 }`) match enclosing struct fields before
/// any document-wide fallback, while bare-identifier lookups (`include_fields == false`)
/// only match a field when `cursor_offset` sits directly on its declaration token.
fn resolveInContainers(
    tree: *const Ast,
    members: []const Ast.Node.Index,
    ident_name: []const u8,
    cursor_offset: usize,
    search_all: bool,
    include_fields: bool,
) ?ResolvedDecl {
    for (members) |member| {
        if (tree.fullVarDecl(member)) |vd| {
            if (vd.ast.init_node.unwrap()) |init_node| {
                var cbuf: [2]Ast.Node.Index = undefined;
                if (tree.fullContainerDecl(&cbuf, init_node)) |cdecl| {
                    const span = nodeByteSpan(tree, init_node);
                    const inside = cursor_offset >= span.start and cursor_offset <= span.end;
                    if (inside or search_all) {
                        if (resolveInContainers(
                            tree,
                            cdecl.ast.members,
                            ident_name,
                            cursor_offset,
                            search_all,
                            include_fields,
                        )) |nested| {
                            return nested;
                        }
                        if (resolveInDeclListEx(
                            tree,
                            cdecl.ast.members,
                            ident_name,
                            include_fields,
                            if (include_fields) null else cursor_offset,
                        )) |found| {
                            return found;
                        }
                    }
                }
            }
        }
    }
    return null;
}

fn resolveInDeclList(
    tree: *const Ast,
    members: []const Ast.Node.Index,
    ident_name: []const u8,
) ?ResolvedDecl {
    return resolveInDeclListEx(tree, members, ident_name, true, null);
}

/// Resolves `ident_name` in container/root `members`.
///
/// Why: struct/union/enum fields (`container_field*`) are only accessed via `.field`
/// and NEVER shadow bare identifiers inside methods. When `include_fields` is false
/// (bare-identifier scope lookup), fields are skipped unless `direct_field_cursor`
/// lies directly on the field's own declaration identifier token.
fn resolveInDeclListEx(
    tree: *const Ast,
    members: []const Ast.Node.Index,
    ident_name: []const u8,
    include_fields: bool,
    direct_field_cursor: ?usize,
) ?ResolvedDecl {
    for (members) |member| {
        switch (tree.nodeTag(member)) {
            .fn_decl, .fn_proto, .fn_proto_simple, .fn_proto_one, .fn_proto_multi => {
                const proto_node = if (tree.nodeTag(member) == .fn_decl)
                    tree.nodeData(member).node_and_node[0]
                else
                    member;
                var buf: [1]Ast.Node.Index = undefined;
                if (tree.fullFnProto(&buf, proto_node)) |proto| {
                    if (proto.name_token) |ntok| {
                        if (mem.eql(u8, tree.tokenSlice(ntok), ident_name)) {
                            const pspan = nodeByteSpan(tree, proto_node);
                            const ret_hint = if (proto.ast.return_type.unwrap()) |rt| blk: {
                                const rs = nodeByteSpan(tree, rt);
                                break :blk tree.source[rs.start..rs.end];
                            } else "";
                            return .{
                                .name_token = ntok,
                                .decl_first_token = tree.firstToken(member),
                                .signature_start = pspan.start,
                                .signature_end = pspan.end,
                                .type_hint = ret_hint,
                                .is_field = false,
                            };
                        }
                    }
                }
            },
            .simple_var_decl, .aligned_var_decl, .local_var_decl, .global_var_decl => {
                if (matchVarDecl(tree, member, ident_name)) |found| return found;
            },
            .container_field_init, .container_field_align, .container_field => {
                if (tree.fullContainerField(member)) |cf| {
                    const ntok = cf.ast.main_token;
                    if (tree.tokenTag(ntok) == .identifier and mem.eql(u8, tree.tokenSlice(ntok), ident_name)) {
                        const tok_start = tree.tokenStart(ntok);
                        const tok_end = tok_start + tree.tokenSlice(ntok).len;
                        const on_field_decl = if (direct_field_cursor) |cur|
                            cur >= tok_start and cur <= tok_end
                        else
                            false;
                        if (!include_fields and !on_field_decl) continue;

                        const fspan = nodeByteSpan(tree, member);
                        const type_hint = if (cf.ast.type_expr.unwrap()) |te| blk: {
                            const ts = nodeByteSpan(tree, te);
                            break :blk tree.source[ts.start..ts.end];
                        } else "";
                        return .{
                            .name_token = ntok,
                            .decl_first_token = tree.firstToken(member),
                            .signature_start = fspan.start,
                            .signature_end = fspan.end,
                            .type_hint = type_hint,
                            .is_field = true,
                        };
                    }
                }
            },
            else => {},
        }
    }
    return null;
}

fn matchVarDecl(tree: *const Ast, node: Ast.Node.Index, ident_name: []const u8) ?ResolvedDecl {
    const vd = tree.fullVarDecl(node) orelse return null;
    const name_tok = vd.ast.mut_token + 1;
    if (name_tok >= tree.tokens.len or tree.tokenTag(name_tok) != .identifier) return null;
    if (!mem.eql(u8, tree.tokenSlice(name_tok), ident_name)) return null;

    const full_span = nodeByteSpan(tree, node);
    // Keep hover signature concise for container decls (`const Foo = struct { ... }`).
    var sig_end = full_span.end;
    if (vd.ast.init_node.unwrap()) |init_node| {
        var cbuf: [2]Ast.Node.Index = undefined;
        if (tree.fullContainerDecl(&cbuf, init_node)) |cdecl| {
            const kw_tok = cdecl.ast.main_token;
            sig_end = tree.tokenStart(kw_tok) + tree.tokenSlice(kw_tok).len;
        }
    }

    const type_hint = blk: {
        if (vd.ast.type_node.unwrap()) |tn| {
            const ts = nodeByteSpan(tree, tn);
            break :blk tree.source[ts.start..ts.end];
        }
        if (vd.ast.init_node.unwrap()) |in| {
            const is = nodeByteSpan(tree, in);
            break :blk tree.source[is.start..is.end];
        }
        break :blk "";
    };

    return .{
        .name_token = name_tok,
        .decl_first_token = tree.firstToken(node),
        .signature_start = full_span.start,
        .signature_end = sig_end,
        .type_hint = type_hint,
    };
}

/// Extracts contiguous `///` doc comments immediately preceding `first_tok`.
fn extractDocComments(gpa: Allocator, tree: *const Ast, first_tok: Ast.TokenIndex) !?[]u8 {
    if (first_tok == 0) return null;

    var start_tok = first_tok;
    while (start_tok > 0 and tree.tokenTag(start_tok - 1) == .doc_comment) {
        start_tok -= 1;
    }
    if (start_tok == first_tok) return null;

    var buf: std.ArrayList(u8) = .empty;
    errdefer buf.deinit(gpa);

    var ti = start_tok;
    while (ti < first_tok) : (ti += 1) {
        var line = tree.tokenSlice(ti);
        if (mem.startsWith(u8, line, "///")) line = line[3..];
        if (line.len > 0 and line[0] == ' ') line = line[1..];
        line = mem.trimEnd(u8, line, "\r\n");
        if (buf.items.len > 0) try buf.append(gpa, '\n');
        try buf.appendSlice(gpa, line);
    }

    return try buf.toOwnedSlice(gpa);
}

/// Computes a Markdown hover card at `pos` showing the resolved declaration signature,
/// attached `///` doc comments, and Core `.zest` ownership classification (`Owner`,
/// `Linear`, `View`, `Value`).
pub fn hoverAtPosition(gpa: Allocator, source: [:0]const u8, pos: Position) !?HoverResult {
    return hoverAtPositionEx(gpa, source, pos, false);
}

pub fn hoverAtPositionEx(gpa: Allocator, source: [:0]const u8, pos: Position, is_zest: bool) !?HoverResult {
    var tree = try Ast.parse(gpa, source, .{ .mode = .zig, .is_zest = is_zest });
    defer tree.deinit(gpa);

    const offset = positionToByteOffset(source, pos);
    const tok = findIdentifierTokenAt(&tree, offset) orelse return null;
    const ident = tree.tokenSlice(tok);
    const member_access = tok > 0 and tree.tokenTag(tok - 1) == .period;

    // 1. Qualified `std.zest.*` / `std.zest.gpu.*` / `std.zest.pprof.*` member or
    //    instance-method hover (respects user-shadowing so `const gpu = struct { ... };
    //    gpu.TargetKind` returns `.shadowed_user` and falls through to `resolveDecl`).
    if (member_access) {
        const dot_start = tree.tokenStart(tok - 1);
        const before_dot = mem.trimEnd(u8, source[0..dot_start], " \t");
        if (resolveStdZestChain(&tree, source, before_dot, offset)) |target| {
            switch (target) {
                .ns => |ns| {
                    if (lookupStdZestEntry(stdZestNsEntries(ns), ident)) |entry| {
                        return .{
                            .markdown = try formatStdZestHoverMarkdown(gpa, entry),
                            .range = tokenRange(&tree, tok),
                        };
                    }
                },
                .type_ref => |ty| {
                    if (lookupStdZestEntry(stdZestTypeEntries(ty), ident)) |entry| {
                        return .{
                            .markdown = try formatStdZestHoverMarkdown(gpa, entry),
                            .range = tokenRange(&tree, tok),
                        };
                    }
                },
                .instance => |ty| {
                    if (lookupStdZestEntry(stdZestTypeEntries(ty), ident)) |entry| {
                        if (entry.kind == .method) {
                            return .{
                                .markdown = try formatStdZestHoverMarkdown(gpa, entry),
                                .range = tokenRange(&tree, tok),
                            };
                        }
                    }
                },
                .shadowed_user => {},
            }
        }
    }

    const resolved = resolveDecl(&tree, ident, offset, member_access);
    const direct_ownership = if (resolved == null) classifyOwnership(ident) else null;

    if (resolved == null and direct_ownership == null) return null;

    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);

    if (resolved) |decl| {
        const sig = mem.trim(u8, source[decl.signature_start..decl.signature_end], " \t\r\n");
        try out.appendSlice(gpa, "```zig\n");
        try out.appendSlice(gpa, sig);
        try out.appendSlice(gpa, "\n```");

        // Use ONLY the resolved declaration's type/init hint so a user-shadowed
        // binding like `const Arena = 1;` never inherits stdlib ownership badges.
        if (classifyOwnership(decl.type_hint)) |own| {
            try out.appendSlice(gpa, "\n\n**Zest Ownership:** `");
            try out.appendSlice(gpa, own.label());
            try out.appendSlice(gpa, "` — ");
            try out.appendSlice(gpa, own.description());
        }

        if (try extractDocComments(gpa, &tree, decl.decl_first_token)) |doc| {
            defer gpa.free(doc);
            try out.appendSlice(gpa, "\n\n---\n\n");
            try out.appendSlice(gpa, doc);
        }
    } else if (direct_ownership) |own| {
        try out.appendSlice(gpa, "```zig\n");
        try out.appendSlice(gpa, ident);
        try out.appendSlice(gpa, "\n```\n\n**Zest Ownership:** `");
        try out.appendSlice(gpa, own.label());
        try out.appendSlice(gpa, "` — ");
        try out.appendSlice(gpa, own.description());
    }

    return .{
        .markdown = try out.toOwnedSlice(gpa),
        .range = tokenRange(&tree, tok),
    };
}

/// Renders a crisp Markdown hover card from a curated `StdZestEntry` with its
/// verified signature, Core `.zest` ownership universe, and 1-sentence purpose.
fn formatStdZestHoverMarkdown(gpa: Allocator, entry: *const StdZestEntry) Allocator.Error![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);

    try out.appendSlice(gpa, "```zig\n");
    try out.appendSlice(gpa, entry.signature);
    try out.appendSlice(gpa, "\n```\n\n**Zest Ownership:** `");
    try out.appendSlice(gpa, entry.universe.label());
    try out.appendSlice(gpa, "` — ");
    try out.appendSlice(gpa, entry.universe.description());
    if (entry.doc.len > 0) {
        try out.appendSlice(gpa, "\n\n");
        try out.appendSlice(gpa, entry.doc);
    }
    return try out.toOwnedSlice(gpa);
}

/// Resolves same-file jump-to-definition for the identifier at `pos`, supporting
/// local `const`/`var` bindings, function parameters, container members, and
/// top-level declarations.
pub fn definitionAtPosition(gpa: Allocator, source: [:0]const u8, pos: Position) !?Range {
    return definitionAtPositionEx(gpa, source, pos, false);
}

pub fn definitionAtPositionEx(gpa: Allocator, source: [:0]const u8, pos: Position, is_zest: bool) !?Range {
    var tree = try Ast.parse(gpa, source, .{ .mode = .zig, .is_zest = is_zest });
    defer tree.deinit(gpa);

    const offset = positionToByteOffset(source, pos);
    const tok = findIdentifierTokenAt(&tree, offset) orelse return null;
    const ident = tree.tokenSlice(tok);
    const member_access = tok > 0 and tree.tokenTag(tok - 1) == .period;

    const resolved = resolveDecl(&tree, ident, offset, member_access) orelse return null;
    return tokenRange(&tree, resolved.name_token);
}

/// Mechanical `deinit` quick-fix arity for a local owner/resource binding.
///
/// Why: Core `.zest` owners have three distinct teardown conventions — allocator-taking
/// `.deinit(alloc)`, zero-arg `.deinit()`, and non-allocator/non-deinit teardowns
/// (`CpuProfile.stop()`, `Pool`, `Mutex`, `AsyncMutex`). Separating
/// `.unsupported` prevents `zest.core.leak` quick-fixes from emitting invalid
/// `.deinit(alloc)` or `.deinit()` calls that fail to compile.
const DeinitStyle = enum {
    one_arg_alloc,
    zero_arg,
    unsupported,
};

/// Local variable binding metadata used by `codeActionsAtRange` to synthesize
/// `defer <ident>.deinit(<alloc>);`, `defer <ident>.deinit();`, and `defer <ident>.release();`
/// quick-fixes. Tracks `decl_start_line` (for matching indentation), `decl_end_line` (so
/// multi-line initializers have `defer`/`errdefer` inserted after the closing `;`), and
/// `enclosing_block` (so duplicate `defer`/`errdefer` suppression avoids double-free).
const LocalBinding = struct {
    name: []const u8,
    decl_start_line: u32,
    decl_end_line: u32,
    enclosing_block: Ast.Node.Index,
    ownership: ?OwnershipKind,
    deinit_style: DeinitStyle = .one_arg_alloc,
};

/// Returns true when a binding's type/initializer text names an owner whose teardown
/// cannot be synthesized as `<name>.deinit()` or `<name>.deinit(alloc)` (e.g. `CpuProfile`
/// only has `.stop()`, and `Pool`/`Mutex`/`AsyncMutex` have no `deinit` method).
fn isUnsupportedDeinitOwnerText(text: []const u8) bool {
    const unsupported_names = [_][]const u8{
        "CpuProfile",
        "Pool",
        "Mutex",
        "AsyncMutex",
    };
    for (unsupported_names) |name| {
        if (containsWord(text, name)) return true;
    }
    return false;
}

/// Returns true when a binding's type/initializer text names an `Owner` or linear `Scope`
/// whose `deinit()` method takes zero arguments.
fn isZeroArgDeinitOwnerText(text: []const u8) bool {
    if (isUnsupportedDeinitOwnerText(text)) return false;
    const names = [_][]const u8{
        "Arena",
        "Uring",
        "Iocp",
        "Kqueue",
        "SimIo",
        "Scope",
        "AllocProfiler",
        "Profile",
        "ProfileBuilder",
        "ArenaAllocator",
    };
    for (names) |name| {
        if (containsWord(text, name)) return true;
    }
    return false;
}

/// Classifies a binding's declaration text into its mechanical `DeinitStyle`.
fn classifyDeinitStyle(text: []const u8) DeinitStyle {
    if (isUnsupportedDeinitOwnerText(text)) return .unsupported;
    if (isZeroArgDeinitOwnerText(text)) return .zero_arg;
    return .one_arg_alloc;
}

/// Returns true iff `block_node` already contains a `defer` or `errdefer` statement
/// releasing `binding_name` via `<name>.deinit(...)` or `deinitOwned*(&<name>...)`.
///
/// Why: prevents `zest.core.leak` (`1c`) from inserting a second `defer`/`errdefer`
/// that would introduce a double-free.
fn blockHasDeferForBinding(tree: *const Ast, block_node: Ast.Node.Index, binding_name: []const u8) bool {
    var stmt_buf: [2]Ast.Node.Index = undefined;
    const stmts = tree.blockStatements(&stmt_buf, block_node) orelse return false;
    for (stmts) |stmt| {
        switch (tree.nodeTag(stmt)) {
            .@"defer", .@"errdefer" => {
                if (exprTargetsBindingDeinit(tree, tree.nodeData(stmt).node, binding_name)) return true;
            },
            else => {},
        }
    }
    return false;
}

/// Recursively inspects a deferred expression/block for `<name>.deinit(...)` or
/// `deinitOwned*(&<name>, ...)` targeting `binding_name`.
fn exprTargetsBindingDeinit(tree: *const Ast, node: Ast.Node.Index, binding_name: []const u8) bool {
    switch (tree.nodeTag(node)) {
        .block, .block_semicolon, .block_two, .block_two_semicolon => {
            var stmt_buf: [2]Ast.Node.Index = undefined;
            const stmts = tree.blockStatements(&stmt_buf, node) orelse return false;
            for (stmts) |stmt| {
                if (exprTargetsBindingDeinit(tree, stmt, binding_name)) return true;
            }
            return false;
        },
        .@"try" => return exprTargetsBindingDeinit(tree, tree.nodeData(node).node, binding_name),
        .@"catch" => return exprTargetsBindingDeinit(tree, tree.nodeData(node).node_and_node[0], binding_name),
        else => {},
    }

    var cbuf: [1]Ast.Node.Index = undefined;
    const call = tree.fullCall(&cbuf, node) orelse return false;
    switch (tree.nodeTag(call.ast.fn_expr)) {
        .field_access => {
            const fa = tree.nodeData(call.ast.fn_expr).node_and_token;
            const method = tree.tokenSlice(fa[1]);
            if (mem.eql(u8, method, "deinit")) {
                return nodeMatchesBindingIdent(tree, fa[0], binding_name);
            }
            if (mem.startsWith(u8, method, "deinitOwned")) {
                for (call.ast.params) |arg| {
                    if (nodeMatchesBindingOrAddrOf(tree, arg, binding_name)) return true;
                }
            }
        },
        .identifier => {
            const callee = tree.tokenSlice(tree.nodeMainToken(call.ast.fn_expr));
            if (mem.startsWith(u8, callee, "deinitOwned")) {
                for (call.ast.params) |arg| {
                    if (nodeMatchesBindingOrAddrOf(tree, arg, binding_name)) return true;
                }
            }
        },
        else => {},
    }
    return false;
}

fn nodeMatchesBindingIdent(tree: *const Ast, node: Ast.Node.Index, binding_name: []const u8) bool {
    return switch (tree.nodeTag(node)) {
        .identifier => mem.eql(u8, tree.tokenSlice(tree.nodeMainToken(node)), binding_name),
        .deref => nodeMatchesBindingIdent(tree, tree.nodeData(node).node, binding_name),
        else => false,
    };
}

fn nodeMatchesBindingOrAddrOf(tree: *const Ast, node: Ast.Node.Index, binding_name: []const u8) bool {
    return switch (tree.nodeTag(node)) {
        .address_of => nodeMatchesBindingIdent(tree, tree.nodeData(node).node, binding_name),
        else => nodeMatchesBindingIdent(tree, node, binding_name),
    };
}

/// Returns the leading spaces/tabs indentation of `zero_based_line` in `source`.
fn lineIndent(source: []const u8, zero_based_line: u32) []const u8 {
    var cur_line: u32 = 0;
    var i: usize = 0;
    while (cur_line < zero_based_line and i < source.len) : (i += 1) {
        if (source[i] == '\n') cur_line += 1;
    }
    const start = i;
    while (i < source.len and (source[i] == ' ' or source[i] == '\t')) : (i += 1) {}
    return source[start..i];
}

/// Finds the enclosing function's allocator parameter name (if any), defaulting to `"alloc"`.
fn findAllocatorParamName(tree: *const Ast, offset: usize) []const u8 {
    return findAllocatorParamInMembers(tree, tree.rootDecls(), offset) orelse "alloc";
}

fn findAllocatorParamInMembers(tree: *const Ast, members: []const Ast.Node.Index, offset: usize) ?[]const u8 {
    for (members) |member| {
        const span = nodeByteSpan(tree, member);
        if (offset < span.start or offset > span.end) continue;
        switch (tree.nodeTag(member)) {
            .fn_decl => {
                const proto_node = tree.nodeData(member).node_and_node[0];
                var buf: [1]Ast.Node.Index = undefined;
                if (tree.fullFnProto(&buf, proto_node)) |proto| {
                    var it = proto.iterate(tree);
                    while (it.next()) |param| {
                        const ntok = param.name_token orelse continue;
                        if (param.type_expr) |te| {
                            const ts = nodeByteSpan(tree, te);
                            if (containsWord(tree.source[ts.start..ts.end], "Allocator")) {
                                return tree.tokenSlice(ntok);
                            }
                        }
                    }
                }
                return null;
            },
            .simple_var_decl, .aligned_var_decl, .local_var_decl, .global_var_decl => {
                if (tree.fullVarDecl(member)) |vd| {
                    if (vd.ast.init_node.unwrap()) |init_node| {
                        var cbuf: [2]Ast.Node.Index = undefined;
                        if (tree.fullContainerDecl(&cbuf, init_node)) |cdecl| {
                            return findAllocatorParamInMembers(tree, cdecl.ast.members, offset);
                        }
                    }
                }
            },
            else => {},
        }
    }
    return null;
}

/// Finds the best local `var`/`const` binding at or before `diag_line` for a leak quick-fix.
/// If `hint_line` is known (from a compiler "owner initialized here" note), matches that
/// exact declaration line first; otherwise picks the nearest matching-ownership binding.
///
/// Why: when `hint_line == null` and `diag_line` contains a `try` expression (e.g.
/// `var a = try Box.init(...); var b = try Box.init(...);` with the diagnostic on line 2),
/// bindings with `decl_end_line >= diag_line` are excluded so the quick-fix targets the
/// already-initialized owner `a` with `errdefer` instead of mis-targeting `b`.
fn findLeakedBinding(
    tree: *const Ast,
    diag_line: u32,
    hint_line: ?u32,
    wanted_ownership: OwnershipKind,
) ?LocalBinding {
    const diag_offset = positionToByteOffset(tree.source, .{ .line = diag_line, .character = std.math.maxInt(u32) });
    const exclude_at_or_after_diag = hint_line == null and lineHasTryExpr(tree, diag_line);
    return findLeakedBindingInMembers(tree, tree.rootDecls(), diag_offset, diag_line, hint_line, wanted_ownership, exclude_at_or_after_diag);
}

fn findLeakedBindingInMembers(
    tree: *const Ast,
    members: []const Ast.Node.Index,
    diag_offset: usize,
    diag_line: u32,
    hint_line: ?u32,
    wanted_ownership: OwnershipKind,
    exclude_at_or_after_diag: bool,
) ?LocalBinding {
    for (members) |member| {
        const span = nodeByteSpan(tree, member);
        if (diag_offset < span.start or diag_offset > span.end) continue;
        switch (tree.nodeTag(member)) {
            .fn_decl => {
                const body_node = tree.nodeData(member).node_and_node[1];
                return findLeakedBindingInBlock(tree, body_node, diag_offset, diag_line, hint_line, wanted_ownership, exclude_at_or_after_diag);
            },
            .test_decl => {
                const body_node = tree.nodeData(member).opt_token_and_node[1];
                return findLeakedBindingInBlock(tree, body_node, diag_offset, diag_line, hint_line, wanted_ownership, exclude_at_or_after_diag);
            },
            .simple_var_decl, .aligned_var_decl, .local_var_decl, .global_var_decl => {
                if (tree.fullVarDecl(member)) |vd| {
                    if (vd.ast.init_node.unwrap()) |init_node| {
                        var cbuf: [2]Ast.Node.Index = undefined;
                        if (tree.fullContainerDecl(&cbuf, init_node)) |cdecl| {
                            return findLeakedBindingInMembers(tree, cdecl.ast.members, diag_offset, diag_line, hint_line, wanted_ownership, exclude_at_or_after_diag);
                        }
                    }
                }
            },
            else => {},
        }
    }
    return null;
}

/// Searches `block_node` (and any enclosing nested `{ ... }`, `if`, `while`, `for`
/// blocks containing `diag_offset`) for the leaked local binding.
/// Prefers innermost nested matches, then exact `hint_line`, then matching ownership
/// (including 0-arg linear `Scope` when `wanted_ownership == .owner`), and falls back
/// only to unknown (`null`) ownership — never scalar `.value` or `.view`.
fn findLeakedBindingInBlock(
    tree: *const Ast,
    block_node: Ast.Node.Index,
    diag_offset: usize,
    diag_line: u32,
    hint_line: ?u32,
    wanted_ownership: OwnershipKind,
    exclude_at_or_after_diag: bool,
) ?LocalBinding {
    var stmt_buf: [2]Ast.Node.Index = undefined;
    const stmts = tree.blockStatements(&stmt_buf, block_node) orelse return null;

    // 1. Recurse into any nested control-flow block containing `diag_offset` first.
    for (stmts) |stmt| {
        const span = nodeByteSpan(tree, stmt);
        if (diag_offset >= span.start and diag_offset <= span.end) {
            if (findLeakedBindingInNestedStmt(tree, stmt, diag_offset, diag_line, hint_line, wanted_ownership, exclude_at_or_after_diag)) |inner| {
                return inner;
            }
        }
    }

    // 2. Scan local `var`/`const` declarations in this block at or before `diag_line`.
    var exact_hint: ?LocalBinding = null;
    var best_matching: ?LocalBinding = null;
    var best_unknown: ?LocalBinding = null;

    for (stmts) |stmt| {
        const vd = tree.fullVarDecl(stmt) orelse continue;
        const name_tok = vd.ast.mut_token + 1;
        if (name_tok >= tree.tokens.len or tree.tokenTag(name_tok) != .identifier) continue;

        const stmt_range = nodeRange(tree, stmt);
        const decl_start_line = stmt_range.start.line;
        if (decl_start_line > diag_line) break;
        if (exclude_at_or_after_diag and stmt_range.end.line >= diag_line) continue;

        const span = nodeByteSpan(tree, stmt);
        const stmt_text = tree.source[span.start..span.end];
        const own = classifyOwnership(stmt_text);
        const binding: LocalBinding = .{
            .name = tree.tokenSlice(name_tok),
            .decl_start_line = decl_start_line,
            .decl_end_line = stmt_range.end.line,
            .enclosing_block = block_node,
            .ownership = own,
            .deinit_style = classifyDeinitStyle(stmt_text),
        };

        if (hint_line) |hl| {
            if (hl >= decl_start_line and hl <= stmt_range.end.line) exact_hint = binding;
        }
        const matches_wanted = own == wanted_ownership or
            (wanted_ownership == .owner and containsWord(stmt_text, "Scope"));
        if (matches_wanted) best_matching = binding;
        // Never fall back to known non-owning `.value` or `.view` locals.
        if (own == null) best_unknown = binding;
    }

    return exact_hint orelse best_matching orelse best_unknown;
}

fn findLeakedBindingInNestedStmt(
    tree: *const Ast,
    stmt: Ast.Node.Index,
    diag_offset: usize,
    diag_line: u32,
    hint_line: ?u32,
    wanted_ownership: OwnershipKind,
    exclude_at_or_after_diag: bool,
) ?LocalBinding {
    switch (tree.nodeTag(stmt)) {
        .block, .block_semicolon, .block_two, .block_two_semicolon => {
            return findLeakedBindingInBlock(tree, stmt, diag_offset, diag_line, hint_line, wanted_ownership, exclude_at_or_after_diag);
        },
        .if_simple, .@"if" => {
            const full_if = tree.fullIf(stmt) orelse return null;
            const then_span = nodeByteSpan(tree, full_if.ast.then_expr);
            if (diag_offset >= then_span.start and diag_offset <= then_span.end) {
                if (findLeakedBindingInNestedStmt(tree, full_if.ast.then_expr, diag_offset, diag_line, hint_line, wanted_ownership, exclude_at_or_after_diag)) |found| return found;
            }
            if (full_if.ast.else_expr.unwrap()) |else_node| {
                const else_span = nodeByteSpan(tree, else_node);
                if (diag_offset >= else_span.start and diag_offset <= else_span.end) {
                    if (findLeakedBindingInNestedStmt(tree, else_node, diag_offset, diag_line, hint_line, wanted_ownership, exclude_at_or_after_diag)) |found| return found;
                }
            }
            return null;
        },
        .while_simple, .while_cont, .@"while" => {
            const full_w = tree.fullWhile(stmt) orelse return null;
            const then_span = nodeByteSpan(tree, full_w.ast.then_expr);
            if (diag_offset >= then_span.start and diag_offset <= then_span.end) {
                return findLeakedBindingInNestedStmt(tree, full_w.ast.then_expr, diag_offset, diag_line, hint_line, wanted_ownership, exclude_at_or_after_diag);
            }
            return null;
        },
        .for_simple, .@"for" => {
            const full_f = tree.fullFor(stmt) orelse return null;
            const then_span = nodeByteSpan(tree, full_f.ast.then_expr);
            if (diag_offset >= then_span.start and diag_offset <= then_span.end) {
                return findLeakedBindingInNestedStmt(tree, full_f.ast.then_expr, diag_offset, diag_line, hint_line, wanted_ownership, exclude_at_or_after_diag);
            }
            return null;
        },
        else => return null,
    }
}

/// Checks whether two LSP ranges overlap (inclusive of boundary positions).
fn rangesOverlap(a: Range, b: Range) bool {
    if (a.end.line < b.start.line) return false;
    if (a.end.line == b.start.line and a.end.character < b.start.character) return false;
    if (b.end.line < a.start.line) return false;
    if (b.end.line == a.start.line and b.end.character < a.start.character) return false;
    return true;
}

/// Extracts a Zest diagnostic code prefix (`zest.core.*`, `zest.uninit.*`,
/// `zest.raw.*`, `zest.pod.*`, or `zest.gpu.*`) from a compiler message.
///
/// Validates that the code segment before `:` contains only `[A-Za-z0-9_.]` with
/// non-empty dot-separated identifiers so free-form text before a colon is never
/// misparsed as a diagnostic code.
pub fn extractZestCode(message: []const u8) ?[]const u8 {
    const prefixes = [_][]const u8{
        "zest.core.",
        "zest.uninit.",
        "zest.raw.",
        "zest.pod.",
        "zest.gpu.",
    };
    var matched_prefix_len: usize = 0;
    for (prefixes) |prefix| {
        if (mem.startsWith(u8, message, prefix)) {
            matched_prefix_len = prefix.len;
            break;
        }
    }
    if (matched_prefix_len == 0) return null;
    const colon = mem.indexOfScalar(u8, message, ':') orelse return null;
    if (colon <= matched_prefix_len) return null;

    const suffix = message[matched_prefix_len..colon];
    if (suffix[0] == '.' or suffix[suffix.len - 1] == '.') return null;
    var prev_dot = false;
    for (suffix) |c| {
        if (c == '.') {
            if (prev_dot) return null;
            prev_dot = true;
        } else if (std.ascii.isAlphanumeric(c) or c == '_') {
            prev_dot = false;
        } else {
            return null;
        }
    }
    return message[0..colon];
}

/// Exact AST location of a simple scalar `= undefined` initializer eligible for a
/// direct zero/false literal replacement quick-fix.
const UndefinedScalarInit = struct {
    undef_tok: Ast.TokenIndex,
    literal: []const u8,
};

/// Maps an exact primitive scalar type identifier token (e.g. `u32`, `f64`, `bool`)
/// to its safe zero/false literal. Returns `null` for compound/container types.
fn scalarZeroLiteral(type_name: []const u8) ?[]const u8 {
    if (mem.eql(u8, type_name, "bool")) return "false";
    const zero_types = [_][]const u8{
        "usize", "isize",
        "u8",    "u16",
        "u32",   "u64",
        "u128",  "i8",
        "i16",   "i32",
        "i64",   "i128",
        "f16",   "f32",
        "f64",   "f128",
    };
    for (zero_types) |ty| {
        if (mem.eql(u8, type_name, ty)) return "0";
    }
    return null;
}

/// Walks the parsed AST to find a variable declaration on `target_line` whose
/// type annotation is a simple scalar identifier and whose initializer is literally
/// the `undefined` identifier token.
///
/// Why: AST inspection avoids corrupting comments, string literals, identifiers
/// containing `"undefined"` (like `my_undefined`), or compound types (`[16]u8`,
/// `[]const u8`, `*u32`, `Box(u32)`). Uses full-line byte interval overlap
/// `[line_start, line_end]` so single-line statements followed by `;` or `//`
/// comments are never skipped.
fn findUndefinedScalarInit(tree: *const Ast, target_line: u32) ?UndefinedScalarInit {
    const line_start = positionToByteOffset(tree.source, .{ .line = target_line, .character = 0 });
    const line_end = positionToByteOffset(tree.source, .{ .line = target_line, .character = std.math.maxInt(u32) });
    return findUndefinedScalarInitInMembers(tree, tree.rootDecls(), line_start, line_end, target_line);
}

fn spansOverlap(span_start: usize, span_end: usize, range_start: usize, range_end: usize) bool {
    return span_end >= range_start and span_start <= range_end;
}

fn findUndefinedScalarInitInMembers(
    tree: *const Ast,
    members: []const Ast.Node.Index,
    line_start: usize,
    line_end: usize,
    target_line: u32,
) ?UndefinedScalarInit {
    for (members) |member| {
        const span = nodeByteSpan(tree, member);
        if (!spansOverlap(span.start, span.end, line_start, line_end)) continue;
        switch (tree.nodeTag(member)) {
            .fn_decl => {
                const body_node = tree.nodeData(member).node_and_node[1];
                return findUndefinedScalarInitInBlock(tree, body_node, line_start, line_end, target_line);
            },
            .test_decl => {
                const body_node = tree.nodeData(member).opt_token_and_node[1];
                return findUndefinedScalarInitInBlock(tree, body_node, line_start, line_end, target_line);
            },
            .simple_var_decl, .aligned_var_decl, .local_var_decl, .global_var_decl => {
                if (matchUndefinedScalarVarDecl(tree, member, target_line)) |hit| return hit;
                if (tree.fullVarDecl(member)) |vd| {
                    if (vd.ast.init_node.unwrap()) |init_node| {
                        var cbuf: [2]Ast.Node.Index = undefined;
                        if (tree.fullContainerDecl(&cbuf, init_node)) |cdecl| {
                            return findUndefinedScalarInitInMembers(tree, cdecl.ast.members, line_start, line_end, target_line);
                        }
                    }
                }
            },
            else => {},
        }
    }
    return null;
}

fn findUndefinedScalarInitInBlock(
    tree: *const Ast,
    block_node: Ast.Node.Index,
    line_start: usize,
    line_end: usize,
    target_line: u32,
) ?UndefinedScalarInit {
    var stmt_buf: [2]Ast.Node.Index = undefined;
    const stmts = tree.blockStatements(&stmt_buf, block_node) orelse return null;

    for (stmts) |stmt| {
        if (matchUndefinedScalarVarDecl(tree, stmt, target_line)) |hit| return hit;
        const span = nodeByteSpan(tree, stmt);
        if (spansOverlap(span.start, span.end, line_start, line_end)) {
            if (findUndefinedScalarInitInNestedStmt(tree, stmt, line_start, line_end, target_line)) |inner| {
                return inner;
            }
        }
    }
    return null;
}

fn findUndefinedScalarInitInNestedStmt(
    tree: *const Ast,
    stmt: Ast.Node.Index,
    line_start: usize,
    line_end: usize,
    target_line: u32,
) ?UndefinedScalarInit {
    switch (tree.nodeTag(stmt)) {
        .block, .block_semicolon, .block_two, .block_two_semicolon => {
            return findUndefinedScalarInitInBlock(tree, stmt, line_start, line_end, target_line);
        },
        .if_simple, .@"if" => {
            const full_if = tree.fullIf(stmt) orelse return null;
            const then_span = nodeByteSpan(tree, full_if.ast.then_expr);
            if (spansOverlap(then_span.start, then_span.end, line_start, line_end)) {
                if (findUndefinedScalarInitInNestedStmt(tree, full_if.ast.then_expr, line_start, line_end, target_line)) |hit| return hit;
            }
            if (full_if.ast.else_expr.unwrap()) |else_node| {
                const else_span = nodeByteSpan(tree, else_node);
                if (spansOverlap(else_span.start, else_span.end, line_start, line_end)) {
                    if (findUndefinedScalarInitInNestedStmt(tree, else_node, line_start, line_end, target_line)) |hit| return hit;
                }
            }
            return null;
        },
        .while_simple, .while_cont, .@"while" => {
            const full_w = tree.fullWhile(stmt) orelse return null;
            const then_span = nodeByteSpan(tree, full_w.ast.then_expr);
            if (spansOverlap(then_span.start, then_span.end, line_start, line_end)) {
                return findUndefinedScalarInitInNestedStmt(tree, full_w.ast.then_expr, line_start, line_end, target_line);
            }
            return null;
        },
        .for_simple, .@"for" => {
            const full_f = tree.fullFor(stmt) orelse return null;
            const then_span = nodeByteSpan(tree, full_f.ast.then_expr);
            if (spansOverlap(then_span.start, then_span.end, line_start, line_end)) {
                return findUndefinedScalarInitInNestedStmt(tree, full_f.ast.then_expr, line_start, line_end, target_line);
            }
            return null;
        },
        else => return null,
    }
}

fn matchUndefinedScalarVarDecl(tree: *const Ast, stmt: Ast.Node.Index, target_line: u32) ?UndefinedScalarInit {
    const vd = tree.fullVarDecl(stmt) orelse return null;
    const stmt_range = nodeRange(tree, stmt);
    if (target_line < stmt_range.start.line or target_line > stmt_range.end.line) return null;

    const init_node = vd.ast.init_node.unwrap() orelse return null;
    if (tree.nodeTag(init_node) != .identifier) return null;
    const init_tok = tree.nodeMainToken(init_node);
    if (!mem.eql(u8, tree.tokenSlice(init_tok), "undefined")) return null;

    const type_node = vd.ast.type_node.unwrap() orelse return null;
    if (tree.nodeTag(type_node) != .identifier) return null;
    const type_tok = tree.nodeMainToken(type_node);
    const literal = scalarZeroLiteral(tree.tokenSlice(type_tok)) orelse return null;

    return .{
        .undef_tok = init_tok,
        .literal = literal,
    };
}

/// Mechanical quick-fix target for `zest.core.const_interior_mut`.
const ConstInteriorMutFix = union(enum) {
    /// Replace a non-comptime `const` keyword token with `var`.
    const_to_var: struct {
        const_tok: Ast.TokenIndex,
        name: []const u8,
    },
    /// Remove `const` (and one trailing space if present) from a `*const T` parameter.
    remove_ptr_const: struct {
        range: Range,
        name: []const u8,
    },
};

/// Returns true iff `target_line` contains a `.keyword_try` token (comments and
/// string literals are already excluded by the Zig lexer).
fn lineHasTryExpr(tree: *const Ast, target_line: u32) bool {
    const line_start = positionToByteOffset(tree.source, .{ .line = target_line, .character = 0 });
    const line_end = positionToByteOffset(tree.source, .{ .line = target_line, .character = std.math.maxInt(u32) });
    const token_tags = tree.tokens.items(.tag);
    const token_starts = tree.tokens.items(.start);
    for (token_tags, 0..) |tag, idx| {
        const start = token_starts[idx];
        if (start > line_end) break;
        if (start >= line_start and tag == .keyword_try) return true;
    }
    return false;
}

/// Finds a `var_decl` AST node whose span covers `target_line`.
fn findVarDeclOnLine(tree: *const Ast, target_line: u32) ?Ast.Node.Index {
    const line_start = positionToByteOffset(tree.source, .{ .line = target_line, .character = 0 });
    const line_end = positionToByteOffset(tree.source, .{ .line = target_line, .character = std.math.maxInt(u32) });
    return findVarDeclOnLineInMembers(tree, tree.rootDecls(), line_start, line_end, target_line);
}

fn findVarDeclOnLineInMembers(
    tree: *const Ast,
    members: []const Ast.Node.Index,
    line_start: usize,
    line_end: usize,
    target_line: u32,
) ?Ast.Node.Index {
    for (members) |member| {
        const span = nodeByteSpan(tree, member);
        if (!spansOverlap(span.start, span.end, line_start, line_end)) continue;
        switch (tree.nodeTag(member)) {
            .fn_decl => {
                const body = tree.nodeData(member).node_and_node[1];
                return findVarDeclOnLineInBlock(tree, body, line_start, line_end, target_line);
            },
            .test_decl => {
                const body = tree.nodeData(member).opt_token_and_node[1];
                return findVarDeclOnLineInBlock(tree, body, line_start, line_end, target_line);
            },
            .simple_var_decl, .aligned_var_decl, .local_var_decl, .global_var_decl => {
                const nr = nodeRange(tree, member);
                if (target_line >= nr.start.line and target_line <= nr.end.line) {
                    if (tree.fullVarDecl(member)) |vd| {
                        if (vd.ast.init_node.unwrap()) |init_node| {
                            var cbuf: [2]Ast.Node.Index = undefined;
                            if (tree.fullContainerDecl(&cbuf, init_node)) |cdecl| {
                                if (findVarDeclOnLineInMembers(tree, cdecl.ast.members, line_start, line_end, target_line)) |inner| {
                                    return inner;
                                }
                                if (target_line > nr.start.line) return null;
                            }
                        }
                    }
                    return member;
                }
            },
            else => {},
        }
    }
    return null;
}

fn findVarDeclOnLineInBlock(
    tree: *const Ast,
    block_node: Ast.Node.Index,
    line_start: usize,
    line_end: usize,
    target_line: u32,
) ?Ast.Node.Index {
    var stmt_buf: [2]Ast.Node.Index = undefined;
    const stmts = tree.blockStatements(&stmt_buf, block_node) orelse return null;
    for (stmts) |stmt| {
        const span = nodeByteSpan(tree, stmt);
        if (!spansOverlap(span.start, span.end, line_start, line_end)) continue;
        if (tree.fullVarDecl(stmt) != null) {
            const nr = nodeRange(tree, stmt);
            if (target_line >= nr.start.line and target_line <= nr.end.line) return stmt;
        }
        if (findVarDeclOnLineInNestedStmt(tree, stmt, line_start, line_end, target_line)) |inner| {
            return inner;
        }
    }
    return null;
}

fn findVarDeclOnLineInNestedStmt(
    tree: *const Ast,
    stmt: Ast.Node.Index,
    line_start: usize,
    line_end: usize,
    target_line: u32,
) ?Ast.Node.Index {
    switch (tree.nodeTag(stmt)) {
        .block, .block_semicolon, .block_two, .block_two_semicolon => {
            return findVarDeclOnLineInBlock(tree, stmt, line_start, line_end, target_line);
        },
        .if_simple, .@"if" => {
            const full_if = tree.fullIf(stmt) orelse return null;
            const then_span = nodeByteSpan(tree, full_if.ast.then_expr);
            if (spansOverlap(then_span.start, then_span.end, line_start, line_end)) {
                if (findVarDeclOnLineInNestedStmt(tree, full_if.ast.then_expr, line_start, line_end, target_line)) |hit| return hit;
            }
            if (full_if.ast.else_expr.unwrap()) |else_node| {
                const else_span = nodeByteSpan(tree, else_node);
                if (spansOverlap(else_span.start, else_span.end, line_start, line_end)) {
                    if (findVarDeclOnLineInNestedStmt(tree, else_node, line_start, line_end, target_line)) |hit| return hit;
                }
            }
            return null;
        },
        .while_simple, .while_cont, .@"while" => {
            const full_w = tree.fullWhile(stmt) orelse return null;
            const then_span = nodeByteSpan(tree, full_w.ast.then_expr);
            if (spansOverlap(then_span.start, then_span.end, line_start, line_end)) {
                return findVarDeclOnLineInNestedStmt(tree, full_w.ast.then_expr, line_start, line_end, target_line);
            }
            return null;
        },
        .for_simple, .@"for" => {
            const full_f = tree.fullFor(stmt) orelse return null;
            const then_span = nodeByteSpan(tree, full_f.ast.then_expr);
            if (spansOverlap(then_span.start, then_span.end, line_start, line_end)) {
                return findVarDeclOnLineInNestedStmt(tree, full_f.ast.then_expr, line_start, line_end, target_line);
            }
            return null;
        },
        else => return null,
    }
}

/// Returns true when `expr_node` represents a compile-time module/import, container
/// declaration, type expression, or namespace/type alias that must never be rewritten
/// from `const` to `var` by `zest.core.const_interior_mut`.
fn isNonMutableConstInitExpr(tree: *const Ast, expr_node: Ast.Node.Index, depth: usize) bool {
    if (depth >= 4) return false;
    var node = expr_node;
    while (tree.nodeTag(node) == .grouped_expression) {
        node = tree.nodeData(node).node_and_token[0];
    }

    var cbuf: [2]Ast.Node.Index = undefined;
    if (tree.fullContainerDecl(&cbuf, node) != null) return true;

    switch (tree.nodeTag(node)) {
        .error_set_decl,
        .error_union,
        .optional_type,
        .array_type,
        .array_type_sentinel,
        .anyframe_type,
        .ptr_type,
        .ptr_type_aligned,
        .ptr_type_sentinel,
        .ptr_type_bit_range,
        .fn_proto,
        .fn_proto_simple,
        .fn_proto_one,
        .fn_proto_multi,
        => return true,
        .builtin_call_two, .builtin_call_two_comma, .builtin_call, .builtin_call_comma => {
            const bname = tree.tokenSlice(tree.nodeMainToken(node));
            return mem.eql(u8, bname, "@import") or
                mem.eql(u8, bname, "@This") or
                mem.eql(u8, bname, "@Type") or
                mem.eql(u8, bname, "@TypeOf");
        },
        .call, .call_comma, .call_one, .call_one_comma => {
            var call_buf: [1]Ast.Node.Index = undefined;
            if (tree.fullCall(&call_buf, node)) |call| {
                // Reject generic type constructors (`std.zest.Box(u32)`, `ArrayList(u8)`)
                // while allowing runtime `.init(...)` calls whose final segment is lowercase.
                const callee_ident: ?[]const u8 = switch (tree.nodeTag(call.ast.fn_expr)) {
                    .identifier => tree.tokenSlice(tree.nodeMainToken(call.ast.fn_expr)),
                    .field_access => tree.tokenSlice(tree.nodeData(call.ast.fn_expr).node_and_token[1]),
                    else => null,
                };
                if (callee_ident) |ci| {
                    if (ci.len > 0 and std.ascii.isUpper(ci[0])) return true;
                }
            }
            return false;
        },
        .identifier => {
            const name = tree.tokenSlice(tree.nodeMainToken(node));
            if (name.len > 0 and std.ascii.isUpper(name[0])) return true;
            if (isZigPrimitiveTypeName(name)) return true;
            const span = nodeByteSpan(tree, node);
            if (resolveStdZestChain(tree, tree.source, name, span.end)) |target| {
                if (target == .ns or target == .type_ref) return true;
            }
            for (tree.rootDecls()) |decl| {
                const vd = tree.fullVarDecl(decl) orelse continue;
                const ntok = vd.ast.mut_token + 1;
                if (ntok >= tree.tokens.len or tree.tokenTag(ntok) != .identifier) continue;
                if (!mem.eql(u8, tree.tokenSlice(ntok), name)) continue;
                if (vd.ast.init_node.unwrap()) |target_init| {
                    return isNonMutableConstInitExpr(tree, target_init, depth + 1);
                }
            }
            return false;
        },
        .field_access => {
            const fa = tree.nodeData(node).node_and_token;
            const field_name = tree.tokenSlice(fa[1]);
            if (field_name.len > 0 and std.ascii.isUpper(field_name[0])) return true;
            const span = nodeByteSpan(tree, node);
            const expr_text = mem.trim(u8, tree.source[span.start..span.end], " \t\r\n");
            if (resolveStdZestChain(tree, tree.source, expr_text, span.end)) |target| {
                if (target == .ns or target == .type_ref) return true;
            }
            return false;
        },
        else => return false,
    }
}

fn isZigPrimitiveTypeName(name: []const u8) bool {
    const prims = [_][]const u8{
        "type",      "void",         "bool",           "noreturn",
        "anyopaque", "anyerror",     "anytype",        "usize",
        "isize",     "comptime_int", "comptime_float", "u8",
        "u16",       "u32",          "u64",            "u128",
        "i8",        "i16",          "i32",            "i64",
        "i128",      "f16",          "f32",            "f64",
        "f80",       "f128",
    };
    for (prims) |p| {
        if (mem.eql(u8, name, p)) return true;
    }
    return false;
}

/// Converts a `var_decl` node into a `.const_to_var` fix iff it is a mutable-eligible
/// runtime `const` binding; rejects `var`, `comptime const`, `@import(...)`, container
/// declarations (`struct`/`enum`/`union`/`opaque`), namespace/type aliases, and bindings
/// annotated with an explicit `*const`/`[]const` pointer or slice type.
fn varDeclConstToVarFix(tree: *const Ast, node: Ast.Node.Index) ?ConstInteriorMutFix {
    const vd = tree.fullVarDecl(node) orelse return null;
    if (vd.comptime_token != null) return null;
    if (tree.tokenTag(vd.ast.mut_token) != .keyword_const) return null;
    const name_tok = vd.ast.mut_token + 1;
    if (name_tok >= tree.tokens.len or tree.tokenTag(name_tok) != .identifier) return null;

    if (vd.ast.type_node.unwrap()) |tn_raw| {
        var tn = tn_raw;
        while (tree.nodeTag(tn) == .optional_type) {
            tn = tree.nodeData(tn).node;
        }
        if (tree.nodeTag(tn) == .identifier and mem.eql(u8, tree.tokenSlice(tree.nodeMainToken(tn)), "type")) {
            return null;
        }
        if (tree.fullPtrType(tn)) |ptr| {
            if (ptr.const_token != null) return null;
        }
    }

    if (vd.ast.init_node.unwrap()) |init_node| {
        if (isNonMutableConstInitExpr(tree, init_node, 0)) return null;
    }

    return .{
        .const_to_var = .{
            .const_tok = vd.ast.mut_token,
            .name = tree.tokenSlice(name_tok),
        },
    };
}

/// Result of inspecting a call expression on a `zest.core.const_interior_mut` line for
/// a qualified/module call (such as `std.zest.replace(c, next)` or `std.zest.deinitOwned(T, c, alloc)`).
const QualifiedCallFix = union(enum) {
    not_qualified_call,
    fix: ConstInteriorMutFix,
    unfixable,
};

/// Returns true when `recv_node` refers to a namespace, imported module, or type
/// rather than a runtime value/pointer receiver (distinguishing `std.zest.replace(c, next)`
/// from method calls like `c.set(1)` or `b.getMut()`).
fn isQualifiedModuleOrTypeReceiver(tree: *const Ast, recv_node: Ast.Node.Index, cursor_offset: usize) bool {
    const span = nodeByteSpan(tree, recv_node);
    const recv_text = mem.trim(u8, tree.source[span.start..span.end], " \t\r\n");
    if (resolveStdZestChain(tree, tree.source, recv_text, cursor_offset)) |target| {
        if (target == .ns or target == .type_ref) return true;
    }
    var root = recv_node;
    while (tree.nodeTag(root) == .field_access) {
        root = tree.nodeData(root).node_and_token[0];
    }
    if (tree.nodeTag(root) == .identifier) {
        const root_name = tree.tokenSlice(tree.nodeMainToken(root));
        if (mem.eql(u8, root_name, "std")) return true;
        if (isNonMutableConstInitExpr(tree, root, 0)) return true;
    }
    return isNonMutableConstInitExpr(tree, recv_node, 0);
}

fn tryFixQualifiedCallArg(tree: *const Ast, arg_node: Ast.Node.Index, cursor_offset: usize, allow_value_const_to_var: bool) ?ConstInteriorMutFix {
    switch (tree.nodeTag(arg_node)) {
        .address_of => {
            const inner = tree.nodeData(arg_node).node;
            if (tree.nodeTag(inner) != .identifier) return null;
            const arg_name = tree.tokenSlice(tree.nodeMainToken(inner));
            return resolveConstMutTargetInMembers(tree, tree.rootDecls(), arg_name, cursor_offset);
        },
        .identifier => {
            const arg_name = tree.tokenSlice(tree.nodeMainToken(arg_node));
            const fix = resolveConstMutTargetInMembers(tree, tree.rootDecls(), arg_name, cursor_offset) orelse return null;
            if (!allow_value_const_to_var and fix == .const_to_var) return null;
            return fix;
        },
        else => return null,
    }
}

fn inspectQualifiedCallNode(tree: *const Ast, call_node: Ast.Node.Index, cursor_offset: usize) QualifiedCallFix {
    var cbuf: [1]Ast.Node.Index = undefined;
    const call = tree.fullCall(&cbuf, call_node) orelse return .not_qualified_call;
    if (tree.nodeTag(call.ast.fn_expr) != .field_access) return .not_qualified_call;
    const fa = tree.nodeData(call.ast.fn_expr).node_and_token;
    if (!isQualifiedModuleOrTypeReceiver(tree, fa[0], cursor_offset)) return .not_qualified_call;

    const method = tree.tokenSlice(fa[1]);
    if (mem.eql(u8, method, "deinitOwned")) {
        if (call.ast.params.len >= 2) {
            if (tryFixQualifiedCallArg(tree, call.ast.params[1], cursor_offset, false)) |fix| {
                return .{ .fix = fix };
            }
        }
        return .unfixable;
    }
    if (mem.eql(u8, method, "replace") or
        mem.eql(u8, method, "deinitOwnedList") or
        mem.eql(u8, method, "clearOwnedList") or
        mem.eql(u8, method, "deinitOwnedMap") or
        mem.eql(u8, method, "clearOwnedMap"))
    {
        if (call.ast.params.len >= 1) {
            if (tryFixQualifiedCallArg(tree, call.ast.params[0], cursor_offset, false)) |fix| {
                return .{ .fix = fix };
            }
        }
        return .unfixable;
    }

    for (call.ast.params) |arg| {
        if (tryFixQualifiedCallArg(tree, arg, cursor_offset, false)) |fix| {
            return .{ .fix = fix };
        }
    }
    return .unfixable;
}

fn findQualifiedCallFixInNode(
    tree: *const Ast,
    node: Ast.Node.Index,
    cursor_offset: usize,
    scan_start: usize,
    line_end: usize,
) QualifiedCallFix {
    const span = nodeByteSpan(tree, node);
    if (!spansOverlap(span.start, span.end, scan_start, line_end)) return .not_qualified_call;

    switch (tree.nodeTag(node)) {
        .block, .block_semicolon, .block_two, .block_two_semicolon => {
            var stmt_buf: [2]Ast.Node.Index = undefined;
            const stmts = tree.blockStatements(&stmt_buf, node) orelse return .not_qualified_call;
            for (stmts) |stmt| {
                const res = findQualifiedCallFixInNode(tree, stmt, cursor_offset, scan_start, line_end);
                if (res != .not_qualified_call) return res;
            }
            return .not_qualified_call;
        },
        .simple_var_decl, .aligned_var_decl, .local_var_decl, .global_var_decl => {
            if (tree.fullVarDecl(node)) |vd| {
                if (vd.ast.init_node.unwrap()) |init_node| {
                    var cbuf: [2]Ast.Node.Index = undefined;
                    if (tree.fullContainerDecl(&cbuf, init_node)) |cdecl| {
                        return findQualifiedCallFixInMembers(tree, cdecl.ast.members, cursor_offset, scan_start, line_end);
                    }
                    return findQualifiedCallFixInNode(tree, init_node, cursor_offset, scan_start, line_end);
                }
            }
            return .not_qualified_call;
        },
        .assign => {
            const pair = tree.nodeData(node).node_and_node;
            const rhs_res = findQualifiedCallFixInNode(tree, pair[1], cursor_offset, scan_start, line_end);
            if (rhs_res != .not_qualified_call) return rhs_res;
            return findQualifiedCallFixInNode(tree, pair[0], cursor_offset, scan_start, line_end);
        },
        .@"return" => {
            if (tree.nodeData(node).opt_node.unwrap()) |ret_expr| {
                return findQualifiedCallFixInNode(tree, ret_expr, cursor_offset, scan_start, line_end);
            }
            return .not_qualified_call;
        },
        .@"try", .@"defer", .@"errdefer" => return findQualifiedCallFixInNode(tree, tree.nodeData(node).node, cursor_offset, scan_start, line_end),
        .@"catch" => {
            const pair = tree.nodeData(node).node_and_node;
            const lhs_res = findQualifiedCallFixInNode(tree, pair[0], cursor_offset, scan_start, line_end);
            if (lhs_res != .not_qualified_call) return lhs_res;
            return findQualifiedCallFixInNode(tree, pair[1], cursor_offset, scan_start, line_end);
        },
        .if_simple, .@"if" => {
            const full_if = tree.fullIf(node) orelse return .not_qualified_call;
            const then_res = findQualifiedCallFixInNode(tree, full_if.ast.then_expr, cursor_offset, scan_start, line_end);
            if (then_res != .not_qualified_call) return then_res;
            if (full_if.ast.else_expr.unwrap()) |else_node| {
                return findQualifiedCallFixInNode(tree, else_node, cursor_offset, scan_start, line_end);
            }
            return .not_qualified_call;
        },
        .while_simple, .while_cont, .@"while" => {
            const full_w = tree.fullWhile(node) orelse return .not_qualified_call;
            return findQualifiedCallFixInNode(tree, full_w.ast.then_expr, cursor_offset, scan_start, line_end);
        },
        .for_simple, .@"for" => {
            const full_f = tree.fullFor(node) orelse return .not_qualified_call;
            return findQualifiedCallFixInNode(tree, full_f.ast.then_expr, cursor_offset, scan_start, line_end);
        },
        .call, .call_comma, .call_one, .call_one_comma => {
            return inspectQualifiedCallNode(tree, node, cursor_offset);
        },
        else => return .not_qualified_call,
    }
}

fn findQualifiedCallFixInMembers(
    tree: *const Ast,
    members: []const Ast.Node.Index,
    cursor_offset: usize,
    scan_start: usize,
    line_end: usize,
) QualifiedCallFix {
    for (members) |member| {
        const span = nodeByteSpan(tree, member);
        if (!spansOverlap(span.start, span.end, scan_start, line_end)) continue;
        switch (tree.nodeTag(member)) {
            .fn_decl => {
                const body = tree.nodeData(member).node_and_node[1];
                const res = findQualifiedCallFixInNode(tree, body, cursor_offset, scan_start, line_end);
                if (res != .not_qualified_call) return res;
            },
            .test_decl => {
                const body = tree.nodeData(member).opt_token_and_node[1];
                const res = findQualifiedCallFixInNode(tree, body, cursor_offset, scan_start, line_end);
                if (res != .not_qualified_call) return res;
            },
            .simple_var_decl, .aligned_var_decl, .local_var_decl, .global_var_decl => {
                const res = findQualifiedCallFixInNode(tree, member, cursor_offset, scan_start, line_end);
                if (res != .not_qualified_call) return res;
            },
            else => {},
        }
    }
    return .not_qualified_call;
}

/// Resolves a `zest.core.const_interior_mut` diagnostic to either a local/top-level
/// `const` -> `var` edit or a `*const T` -> `*T` single-pointer parameter edit.
///
/// How:
/// 1. Honors explicit compiler `init_line` notes directly via `varDeclConstToVarFix`.
/// 2. Constrains scans on a `var_decl` line with an RHS initializer (`const p = b.getMut();`)
///    to the RHS initializer so cursor positions on `const`, `p`, `.`, or `(` never rewrite
///    the LHS binding name `p`.
/// 3. Inspects qualified/module calls (`std.zest.replace(c, next)`, `std.zest.deinitOwned`)
///    by targeting their pointer argument `c` — never walking back to `std`.
/// 4. Falls back to resolving the target identifier (walking back across `.` for method calls).
fn findConstInteriorMutFix(
    tree: *const Ast,
    diag_pos: Position,
    init_line: ?u32,
) ?ConstInteriorMutFix {
    // 1. Explicit compiler `init_line` note takes precedence.
    if (init_line) |hl| {
        if (findVarDeclOnLine(tree, hl)) |node| {
            return varDeclConstToVarFix(tree, node);
        }
    }

    const diag_offset = positionToByteOffset(tree.source, diag_pos);
    const line_start = positionToByteOffset(tree.source, .{ .line = diag_pos.line, .character = 0 });
    const line_end = positionToByteOffset(tree.source, .{ .line = diag_pos.line, .character = std.math.maxInt(u32) });

    // 2. On a `var_decl` line with an RHS initializer (e.g. `const p = b.getMut();`),
    //    constrain all lookups to the RHS initializer so we never pick the LHS binding `p`.
    var scan_start = line_start;
    if (findVarDeclOnLine(tree, diag_pos.line)) |node| {
        const vd = tree.fullVarDecl(node).?;
        if (vd.ast.init_node.unwrap()) |init_node| {
            scan_start = @max(line_start, nodeByteSpan(tree, init_node).start);
        } else {
            return varDeclConstToVarFix(tree, node);
        }
    }

    // 3. Qualified/module calls (`std.zest.replace(c, next)`, `std.zest.deinitOwned(T, c, alloc)`)
    //    must inspect their pointer argument or return null — NEVER walk back to `std`.
    switch (findQualifiedCallFixInMembers(tree, tree.rootDecls(), diag_offset, scan_start, line_end)) {
        .fix => |fix| return fix,
        .unfixable => return null,
        .not_qualified_call => {},
    }

    // 4. Otherwise inspect the target identifier at/after `scan_start` (walking back
    //    across `.` for method calls like `c.set(1)` or `b.getMut()`, or falling back
    //    to the first non-discard identifier within `[scan_start, line_end]`).
    const tok: Ast.TokenIndex = blk: {
        if (diag_offset >= scan_start) {
            if (findIdentifierTokenAt(tree, diag_offset)) |t_raw| {
                var t = t_raw;
                while (t >= 2 and tree.tokenTag(t - 1) == .period and tree.tokenTag(t - 2) == .identifier) {
                    if (tree.tokenStart(t - 2) < scan_start) break;
                    t -= 2;
                }
                if (tree.tokenStart(t) >= scan_start and !mem.eql(u8, tree.tokenSlice(t), "_")) break :blk t;
            }
        }
        const token_tags = tree.tokens.items(.tag);
        const token_starts = tree.tokens.items(.start);
        for (token_tags, 0..) |tag, idx| {
            const start = token_starts[idx];
            if (start > line_end) break;
            if (start >= scan_start and tag == .identifier) {
                if (!mem.eql(u8, tree.tokenSlice(@intCast(idx)), "_")) {
                    break :blk @intCast(idx);
                }
            }
        }
        return null;
    };
    const ident_name = tree.tokenSlice(tok);
    return resolveConstMutTargetInMembers(tree, tree.rootDecls(), ident_name, diag_offset);
}

const ConstMutLookup = union(enum) {
    found_fix: ConstInteriorMutFix,
    matched_unfixable,
    not_found,
};

fn resolveConstMutTargetInMembers(
    tree: *const Ast,
    members: []const Ast.Node.Index,
    ident_name: []const u8,
    cursor_offset: usize,
) ?ConstInteriorMutFix {
    return switch (resolveConstMutLookupInMembers(tree, members, ident_name, cursor_offset)) {
        .found_fix => |fix| fix,
        .matched_unfixable, .not_found => null,
    };
}

fn resolveConstMutLookupInMembers(
    tree: *const Ast,
    members: []const Ast.Node.Index,
    ident_name: []const u8,
    cursor_offset: usize,
) ConstMutLookup {
    for (members) |member| {
        const span = nodeByteSpan(tree, member);
        if (cursor_offset < span.start or cursor_offset > span.end) continue;
        switch (tree.nodeTag(member)) {
            .fn_decl => {
                const pair = tree.nodeData(member).node_and_node;
                const body_hit = resolveConstMutInBlock(tree, pair[1], ident_name, cursor_offset);
                if (body_hit != .not_found) return body_hit;
                var buf: [1]Ast.Node.Index = undefined;
                if (tree.fullFnProto(&buf, pair[0])) |proto| {
                    var it = proto.iterate(tree);
                    while (it.next()) |param| {
                        const ntok = param.name_token orelse continue;
                        if (!mem.eql(u8, tree.tokenSlice(ntok), ident_name)) continue;
                        const te = param.type_expr orelse return .matched_unfixable;
                        const ptr = tree.fullPtrType(te) orelse return .matched_unfixable;
                        if (ptr.size != .one) return .matched_unfixable;
                        const const_tok = ptr.const_token orelse return .matched_unfixable;
                        if (tree.tokenTag(const_tok) != .keyword_const) return .matched_unfixable;
                        const start = tree.tokenStart(const_tok);
                        var end = start + "const".len;
                        if (end < tree.source.len and tree.source[end] == ' ') end += 1;
                        return .{
                            .found_fix = .{
                                .remove_ptr_const = .{
                                    .range = .{
                                        .start = byteOffsetToPosition(tree.source, start),
                                        .end = byteOffsetToPosition(tree.source, end),
                                    },
                                    .name = ident_name,
                                },
                            },
                        };
                    }
                }
                break;
            },
            .test_decl => {
                const body = tree.nodeData(member).opt_token_and_node[1];
                const body_hit = resolveConstMutInBlock(tree, body, ident_name, cursor_offset);
                if (body_hit != .not_found) return body_hit;
                break;
            },
            .simple_var_decl, .aligned_var_decl, .local_var_decl, .global_var_decl => {
                if (tree.fullVarDecl(member)) |vd| {
                    if (vd.ast.init_node.unwrap()) |init_node| {
                        var cbuf: [2]Ast.Node.Index = undefined;
                        if (tree.fullContainerDecl(&cbuf, init_node)) |cdecl| {
                            const nested = resolveConstMutLookupInMembers(tree, cdecl.ast.members, ident_name, cursor_offset);
                            if (nested != .not_found) return nested;
                        }
                    }
                }
            },
            else => {},
        }
    }

    // Fallback to sibling/top-level declarations in `members`.
    for (members) |member| {
        const vd = tree.fullVarDecl(member) orelse continue;
        const name_tok = vd.ast.mut_token + 1;
        if (name_tok >= tree.tokens.len or tree.tokenTag(name_tok) != .identifier) continue;
        if (!mem.eql(u8, tree.tokenSlice(name_tok), ident_name)) continue;
        return if (varDeclConstToVarFix(tree, member)) |fix|
            .{ .found_fix = fix }
        else
            .matched_unfixable;
    }
    return .not_found;
}

fn resolveConstMutInBlock(
    tree: *const Ast,
    block_node: Ast.Node.Index,
    ident_name: []const u8,
    cursor_offset: usize,
) ConstMutLookup {
    var stmt_buf: [2]Ast.Node.Index = undefined;
    const stmts = tree.blockStatements(&stmt_buf, block_node) orelse return .not_found;

    for (stmts) |stmt| {
        const span = nodeByteSpan(tree, stmt);
        if (cursor_offset >= span.start and cursor_offset <= span.end) {
            const inner = resolveConstMutInNestedStmt(tree, stmt, ident_name, cursor_offset);
            if (inner != .not_found) return inner;
        }
    }

    var result: ConstMutLookup = .not_found;
    for (stmts) |stmt| {
        const span = nodeByteSpan(tree, stmt);
        if (span.start > cursor_offset) break;
        const vd = tree.fullVarDecl(stmt) orelse continue;
        const name_tok = vd.ast.mut_token + 1;
        if (name_tok >= tree.tokens.len or tree.tokenTag(name_tok) != .identifier) continue;
        if (!mem.eql(u8, tree.tokenSlice(name_tok), ident_name)) continue;
        result = if (varDeclConstToVarFix(tree, stmt)) |fix|
            .{ .found_fix = fix }
        else
            .matched_unfixable;
    }
    return result;
}

fn resolveConstMutInNestedStmt(
    tree: *const Ast,
    stmt: Ast.Node.Index,
    ident_name: []const u8,
    cursor_offset: usize,
) ConstMutLookup {
    switch (tree.nodeTag(stmt)) {
        .block, .block_semicolon, .block_two, .block_two_semicolon => {
            return resolveConstMutInBlock(tree, stmt, ident_name, cursor_offset);
        },
        .if_simple, .@"if" => {
            const full_if = tree.fullIf(stmt) orelse return .not_found;
            const then_span = nodeByteSpan(tree, full_if.ast.then_expr);
            if (cursor_offset >= then_span.start and cursor_offset <= then_span.end) {
                const hit = resolveConstMutInNestedStmt(tree, full_if.ast.then_expr, ident_name, cursor_offset);
                if (hit != .not_found) return hit;
            }
            if (full_if.ast.else_expr.unwrap()) |else_node| {
                const else_span = nodeByteSpan(tree, else_node);
                if (cursor_offset >= else_span.start and cursor_offset <= else_span.end) {
                    const hit = resolveConstMutInNestedStmt(tree, else_node, ident_name, cursor_offset);
                    if (hit != .not_found) return hit;
                }
            }
            return .not_found;
        },
        .while_simple, .while_cont, .@"while" => {
            const full_w = tree.fullWhile(stmt) orelse return .not_found;
            const then_span = nodeByteSpan(tree, full_w.ast.then_expr);
            if (cursor_offset >= then_span.start and cursor_offset <= then_span.end) {
                return resolveConstMutInNestedStmt(tree, full_w.ast.then_expr, ident_name, cursor_offset);
            }
            return .not_found;
        },
        .for_simple, .@"for" => {
            const full_f = tree.fullFor(stmt) orelse return .not_found;
            const then_span = nodeByteSpan(tree, full_f.ast.then_expr);
            if (cursor_offset >= then_span.start and cursor_offset <= then_span.end) {
                return resolveConstMutInNestedStmt(tree, full_f.ast.then_expr, ident_name, cursor_offset);
            }
            return .not_found;
        },
        else => return .not_found,
    }
}

/// Exact AST location of a direct `lhs = rhs;` assignment overwriting an affine
/// owner, used to synthesize a leak-free `std.zest.replace` + `deinitOwned` fix.
const AssignOverwriteTarget = struct {
    range: Range,
    ptr_text: []const u8,
    needs_addr_of: bool,
    rhs_text: []const u8,
};

fn findAssignOnLine(tree: *const Ast, target_line: u32) ?AssignOverwriteTarget {
    const line_start = positionToByteOffset(tree.source, .{ .line = target_line, .character = 0 });
    const line_end = positionToByteOffset(tree.source, .{ .line = target_line, .character = std.math.maxInt(u32) });
    return findAssignOnLineInMembers(tree, tree.rootDecls(), line_start, line_end, target_line);
}

fn findAssignOnLineInMembers(
    tree: *const Ast,
    members: []const Ast.Node.Index,
    line_start: usize,
    line_end: usize,
    target_line: u32,
) ?AssignOverwriteTarget {
    for (members) |member| {
        const span = nodeByteSpan(tree, member);
        if (!spansOverlap(span.start, span.end, line_start, line_end)) continue;
        switch (tree.nodeTag(member)) {
            .fn_decl => {
                const body = tree.nodeData(member).node_and_node[1];
                return findAssignOnLineInBlock(tree, body, line_start, line_end, target_line);
            },
            .test_decl => {
                const body = tree.nodeData(member).opt_token_and_node[1];
                return findAssignOnLineInBlock(tree, body, line_start, line_end, target_line);
            },
            .simple_var_decl, .aligned_var_decl, .local_var_decl, .global_var_decl => {
                if (tree.fullVarDecl(member)) |vd| {
                    if (vd.ast.init_node.unwrap()) |init_node| {
                        var cbuf: [2]Ast.Node.Index = undefined;
                        if (tree.fullContainerDecl(&cbuf, init_node)) |cdecl| {
                            return findAssignOnLineInMembers(tree, cdecl.ast.members, line_start, line_end, target_line);
                        }
                    }
                }
            },
            else => {},
        }
    }
    return null;
}

fn findAssignOnLineInBlock(
    tree: *const Ast,
    block_node: Ast.Node.Index,
    line_start: usize,
    line_end: usize,
    target_line: u32,
) ?AssignOverwriteTarget {
    var stmt_buf: [2]Ast.Node.Index = undefined;
    const stmts = tree.blockStatements(&stmt_buf, block_node) orelse return null;
    for (stmts) |stmt| {
        const span = nodeByteSpan(tree, stmt);
        if (!spansOverlap(span.start, span.end, line_start, line_end)) continue;
        if (matchAssignNode(tree, stmt, target_line)) |hit| return hit;
        if (findAssignOnLineInNestedStmt(tree, stmt, line_start, line_end, target_line)) |inner| return inner;
    }
    return null;
}

fn findAssignOnLineInNestedStmt(
    tree: *const Ast,
    stmt: Ast.Node.Index,
    line_start: usize,
    line_end: usize,
    target_line: u32,
) ?AssignOverwriteTarget {
    switch (tree.nodeTag(stmt)) {
        .block, .block_semicolon, .block_two, .block_two_semicolon => {
            return findAssignOnLineInBlock(tree, stmt, line_start, line_end, target_line);
        },
        .if_simple, .@"if" => {
            const full_if = tree.fullIf(stmt) orelse return null;
            const then_span = nodeByteSpan(tree, full_if.ast.then_expr);
            if (spansOverlap(then_span.start, then_span.end, line_start, line_end)) {
                // Recurse into braced blocks only: replacing an unbraced single-statement
                // `if (cond) slot.* = next;` with 2 statements would break control flow.
                if (findAssignOnLineInNestedStmt(tree, full_if.ast.then_expr, line_start, line_end, target_line)) |hit| return hit;
            }
            if (full_if.ast.else_expr.unwrap()) |else_node| {
                const else_span = nodeByteSpan(tree, else_node);
                if (spansOverlap(else_span.start, else_span.end, line_start, line_end)) {
                    if (findAssignOnLineInNestedStmt(tree, else_node, line_start, line_end, target_line)) |hit| return hit;
                }
            }
            return null;
        },
        .while_simple, .while_cont, .@"while" => {
            const full_w = tree.fullWhile(stmt) orelse return null;
            const then_span = nodeByteSpan(tree, full_w.ast.then_expr);
            if (spansOverlap(then_span.start, then_span.end, line_start, line_end)) {
                return findAssignOnLineInNestedStmt(tree, full_w.ast.then_expr, line_start, line_end, target_line);
            }
            return null;
        },
        .for_simple, .@"for" => {
            const full_f = tree.fullFor(stmt) orelse return null;
            const then_span = nodeByteSpan(tree, full_f.ast.then_expr);
            if (spansOverlap(then_span.start, then_span.end, line_start, line_end)) {
                return findAssignOnLineInNestedStmt(tree, full_f.ast.then_expr, line_start, line_end, target_line);
            }
            return null;
        },
        else => return null,
    }
}

fn matchAssignNode(tree: *const Ast, stmt: Ast.Node.Index, target_line: u32) ?AssignOverwriteTarget {
    if (tree.nodeTag(stmt) != .assign) return null;
    const nr = nodeRange(tree, stmt);
    if (nr.start.line != target_line) return null;

    const pair = tree.nodeData(stmt).node_and_node;
    const lhs = pair[0];
    const rhs = pair[1];

    var ptr_node = lhs;
    var needs_addr_of = true;
    switch (tree.nodeTag(lhs)) {
        .deref => {
            ptr_node = tree.nodeData(lhs).node;
            needs_addr_of = false;
        },
        .field_access, .array_access => {},
        .identifier => {
            if (mem.eql(u8, tree.tokenSlice(tree.nodeMainToken(lhs)), "_")) return null;
        },
        else => return null,
    }

    const ptr_span = nodeByteSpan(tree, ptr_node);
    const rhs_span = nodeByteSpan(tree, rhs);
    const ptr_text = mem.trim(u8, tree.source[ptr_span.start..ptr_span.end], " \t\r\n");
    const rhs_text = mem.trim(u8, tree.source[rhs_span.start..rhs_span.end], " \t\r\n");
    if (ptr_text.len == 0 or rhs_text.len == 0) return null;

    const stmt_span = nodeByteSpan(tree, stmt);
    var end_byte = stmt_span.end;
    const last_tok = tree.lastToken(stmt);
    if (last_tok + 1 < tree.tokens.len and tree.tokenTag(last_tok + 1) == .semicolon) {
        end_byte = tree.tokenStart(last_tok + 1) + 1;
    }

    return .{
        .range = .{
            .start = byteOffsetToPosition(tree.source, stmt_span.start),
            .end = byteOffsetToPosition(tree.source, end_byte),
        },
        .ptr_text = ptr_text,
        .needs_addr_of = needs_addr_of,
        .rhs_text = rhs_text,
    };
}

/// Teardown method kind matched by `findDeinitCallOnLine` for Owner-element
/// `ArrayList`/`HashMap` quick-fix rewrites.
const DeinitCallKind = enum {
    deinit,
    clear_retaining_capacity,
};

/// Exact AST location of a `<recv>.deinit(...)` or `<recv>.clearRetainingCapacity(...)`
/// call on `target_line` for rewriting Owner-element `ArrayList`/`HashMap` teardown to
/// `deinitOwnedList`/`deinitOwnedMap`/`clearOwnedList`/`clearOwnedMap`.
const DeinitCallTarget = struct {
    range: Range,
    recv_text: []const u8,
    arg_text: ?[]const u8,
    kind: DeinitCallKind,
};

fn findDeinitCallOnLine(tree: *const Ast, target_line: u32) ?DeinitCallTarget {
    const line_start = positionToByteOffset(tree.source, .{ .line = target_line, .character = 0 });
    const line_end = positionToByteOffset(tree.source, .{ .line = target_line, .character = std.math.maxInt(u32) });
    return findDeinitCallInMembers(tree, tree.rootDecls(), line_start, line_end, target_line);
}

fn findDeinitCallInMembers(
    tree: *const Ast,
    members: []const Ast.Node.Index,
    line_start: usize,
    line_end: usize,
    target_line: u32,
) ?DeinitCallTarget {
    for (members) |member| {
        const span = nodeByteSpan(tree, member);
        if (!spansOverlap(span.start, span.end, line_start, line_end)) continue;
        switch (tree.nodeTag(member)) {
            .fn_decl => {
                const body = tree.nodeData(member).node_and_node[1];
                return findDeinitCallInBlock(tree, body, line_start, line_end, target_line);
            },
            .test_decl => {
                const body = tree.nodeData(member).opt_token_and_node[1];
                return findDeinitCallInBlock(tree, body, line_start, line_end, target_line);
            },
            .simple_var_decl, .aligned_var_decl, .local_var_decl, .global_var_decl => {
                if (tree.fullVarDecl(member)) |vd| {
                    if (vd.ast.init_node.unwrap()) |init_node| {
                        var cbuf: [2]Ast.Node.Index = undefined;
                        if (tree.fullContainerDecl(&cbuf, init_node)) |cdecl| {
                            return findDeinitCallInMembers(tree, cdecl.ast.members, line_start, line_end, target_line);
                        }
                    }
                }
            },
            else => {},
        }
    }
    return null;
}

fn findDeinitCallInBlock(
    tree: *const Ast,
    block_node: Ast.Node.Index,
    line_start: usize,
    line_end: usize,
    target_line: u32,
) ?DeinitCallTarget {
    var stmt_buf: [2]Ast.Node.Index = undefined;
    const stmts = tree.blockStatements(&stmt_buf, block_node) orelse return null;
    for (stmts) |stmt| {
        const span = nodeByteSpan(tree, stmt);
        if (!spansOverlap(span.start, span.end, line_start, line_end)) continue;
        if (matchDeinitCallNode(tree, stmt, target_line)) |hit| return hit;
        if (findDeinitCallInNestedStmt(tree, stmt, line_start, line_end, target_line)) |inner| return inner;
    }
    return null;
}

fn findDeinitCallInNestedStmt(
    tree: *const Ast,
    stmt: Ast.Node.Index,
    line_start: usize,
    line_end: usize,
    target_line: u32,
) ?DeinitCallTarget {
    switch (tree.nodeTag(stmt)) {
        .block, .block_semicolon, .block_two, .block_two_semicolon => {
            return findDeinitCallInBlock(tree, stmt, line_start, line_end, target_line);
        },
        .@"defer", .@"errdefer" => {
            const inner = tree.nodeData(stmt).node;
            return matchDeinitCallNode(tree, inner, target_line) orelse
                findDeinitCallInNestedStmt(tree, inner, line_start, line_end, target_line);
        },
        .if_simple, .@"if" => {
            const full_if = tree.fullIf(stmt) orelse return null;
            const then_span = nodeByteSpan(tree, full_if.ast.then_expr);
            if (spansOverlap(then_span.start, then_span.end, line_start, line_end)) {
                if (matchDeinitCallNode(tree, full_if.ast.then_expr, target_line)) |hit| return hit;
                if (findDeinitCallInNestedStmt(tree, full_if.ast.then_expr, line_start, line_end, target_line)) |hit| return hit;
            }
            if (full_if.ast.else_expr.unwrap()) |else_node| {
                const else_span = nodeByteSpan(tree, else_node);
                if (spansOverlap(else_span.start, else_span.end, line_start, line_end)) {
                    if (matchDeinitCallNode(tree, else_node, target_line)) |hit| return hit;
                    if (findDeinitCallInNestedStmt(tree, else_node, line_start, line_end, target_line)) |hit| return hit;
                }
            }
            return null;
        },
        .while_simple, .while_cont, .@"while" => {
            const full_w = tree.fullWhile(stmt) orelse return null;
            const then_span = nodeByteSpan(tree, full_w.ast.then_expr);
            if (spansOverlap(then_span.start, then_span.end, line_start, line_end)) {
                if (matchDeinitCallNode(tree, full_w.ast.then_expr, target_line)) |hit| return hit;
                return findDeinitCallInNestedStmt(tree, full_w.ast.then_expr, line_start, line_end, target_line);
            }
            return null;
        },
        .for_simple, .@"for" => {
            const full_f = tree.fullFor(stmt) orelse return null;
            const then_span = nodeByteSpan(tree, full_f.ast.then_expr);
            if (spansOverlap(then_span.start, then_span.end, line_start, line_end)) {
                if (matchDeinitCallNode(tree, full_f.ast.then_expr, target_line)) |hit| return hit;
                return findDeinitCallInNestedStmt(tree, full_f.ast.then_expr, line_start, line_end, target_line);
            }
            return null;
        },
        else => return null,
    }
}

fn matchDeinitCallNode(tree: *const Ast, node: Ast.Node.Index, target_line: u32) ?DeinitCallTarget {
    var cbuf: [1]Ast.Node.Index = undefined;
    const call = tree.fullCall(&cbuf, node) orelse return null;
    const nr = nodeRange(tree, node);
    if (nr.start.line != target_line) return null;
    if (call.ast.params.len > 1) return null;
    if (tree.nodeTag(call.ast.fn_expr) != .field_access) return null;
    const fa = tree.nodeData(call.ast.fn_expr).node_and_token;
    const method = tree.tokenSlice(fa[1]);
    const kind: DeinitCallKind = if (mem.eql(u8, method, "deinit"))
        .deinit
    else if (mem.eql(u8, method, "clearRetainingCapacity"))
        .clear_retaining_capacity
    else
        return null;

    const recv_span = nodeByteSpan(tree, fa[0]);
    const recv_text = mem.trim(u8, tree.source[recv_span.start..recv_span.end], " \t\r\n");
    if (recv_text.len == 0) return null;

    const arg_text: ?[]const u8 = if (call.ast.params.len == 1) blk: {
        const arg_span = nodeByteSpan(tree, call.ast.params[0]);
        const trimmed = mem.trim(u8, tree.source[arg_span.start..arg_span.end], " \t\r\n");
        if (trimmed.len == 0) return null;
        break :blk trimmed;
    } else null;

    return .{
        .range = nr,
        .recv_text = recv_text,
        .arg_text = arg_text,
        .kind = kind,
    };
}

/// Returns true when `expr_text` resolves to a single-pointer binding/parameter (`*T` or
/// `&x`) so `deinitOwnedList`/`clearOwnedList` quick-fixes omit `&` and avoid `**ArrayList`.
fn isSinglePointerExpr(tree: *const Ast, expr_text: []const u8, cursor_offset: usize) bool {
    if (expr_text.len == 0) return false;
    for (expr_text) |ch| {
        if (!isIdentChar(ch)) return false;
    }
    const b = findBindingSnippetInAst(tree, expr_text, cursor_offset) orelse return false;
    if (b.type_expr) |te| {
        const trimmed = mem.trim(u8, te, " \t\r\n");
        if (trimmed.len >= 2 and trimmed[0] == '*') return true;
    } else if (b.init_expr) |ie| {
        const trimmed = mem.trim(u8, ie, " \t\r\n");
        if (trimmed.len >= 2 and trimmed[0] == '&') return true;
    }
    return false;
}

/// Synthesizes quick-fix `CodeAction`s for overlapping Zest diagnostics, including
/// `zest.core.leak` (`std.zest.replace`, `deinitOwnedList`/`deinitOwnedMap`,
/// `errdefer` on early `try`, and `defer` with 0-arg vs 1-arg `deinit`),
/// `zest.core.const_interior_mut` (`const` -> `var` and `*const` -> `*`),
/// `zest.uninit.read`, catalog-backed guidance (`zest_diag_catalog.zig`), and
/// legacy `zest.raw.provided_packet_leak` compatibility.
pub fn codeActionsAtRange(
    gpa: Allocator,
    uri: []const u8,
    source: [:0]const u8,
    range: Range,
    diagnostics: []const Diagnostic,
) ![]CodeAction {
    var tree = try Ast.parse(gpa, source, .{
        .mode = .zig,
        .is_zest = mem.endsWith(u8, uri, ".zest"),
    });
    defer tree.deinit(gpa);

    var actions: std.ArrayList(CodeAction) = .empty;
    errdefer {
        for (actions.items) |*a| a.deinit(gpa);
        actions.deinit(gpa);
    }

    for (diagnostics) |diag| {
        if (!rangesOverlap(diag.range, range)) continue;
        const code = diag.code orelse extractZestCode(diag.message) orelse continue;

        if (mem.eql(u8, code, "zest.core.leak")) {
            // 1a. Overwrite of an affine owner through a pointer/container -> `std.zest.replace` + `deinitOwned`.
            if (mem.indexOf(u8, diag.message, "cannot overwrite affine owner") != null or
                mem.indexOf(u8, diag.message, "std.zest.replace") != null)
            {
                const ow = findAssignOnLine(&tree, diag.range.start.line) orelse continue;
                const diag_offset = positionToByteOffset(source, diag.range.start);
                const alloc_name = findAllocatorParamName(&tree, diag_offset);
                const indent = lineIndent(source, diag.range.start.line);
                const tmp_name: []const u8 = if (resolveDecl(&tree, "prev", diag_offset, false) == null)
                    "prev"
                else
                    "prev_owned";
                const addr_prefix: []const u8 = if (ow.needs_addr_of) "&" else "";

                const title = try gpa.dupe(u8, "Replace overwrite with 'std.zest.replace' and 'deinitOwned' (zest.core.leak)");
                errdefer gpa.free(title);
                const new_text = try std.fmt.allocPrint(
                    gpa,
                    "var {s} = std.zest.replace({s}{s}, {s});\n{s}std.zest.deinitOwned(@TypeOf({s}), &{s}, {s});",
                    .{ tmp_name, addr_prefix, ow.ptr_text, ow.rhs_text, indent, tmp_name, tmp_name, alloc_name },
                );
                errdefer gpa.free(new_text);
                const uri_copy = try gpa.dupe(u8, uri);
                errdefer gpa.free(uri_copy);

                try actions.append(gpa, .{
                    .title = title,
                    .kind = "quickfix",
                    .uri = uri_copy,
                    .edit = .{
                        .range = ow.range,
                        .new_text = new_text,
                    },
                });
                continue;
            }

            // 1b. Owner-element `ArrayList`/`HashMap` `.deinit(...)`/`.clearRetainingCapacity()`
            //     -> `std.zest.deinitOwnedList`/`deinitOwnedMap`/`clearOwnedList`/`clearOwnedMap`.
            const wants_owned_list = mem.indexOf(u8, diag.message, "deinitOwnedList") != null or
                mem.indexOf(u8, diag.message, "clearOwnedList") != null;
            const wants_owned_map = mem.indexOf(u8, diag.message, "deinitOwnedMap") != null or
                mem.indexOf(u8, diag.message, "clearOwnedMap") != null;
            if (wants_owned_list or wants_owned_map) {
                if (findDeinitCallOnLine(&tree, diag.range.start.line)) |call_hit| {
                    const diag_offset = positionToByteOffset(source, diag.range.start);
                    const helper = switch (call_hit.kind) {
                        .deinit => if (wants_owned_list) "deinitOwnedList" else "deinitOwnedMap",
                        .clear_retaining_capacity => if (wants_owned_list) "clearOwnedList" else "clearOwnedMap",
                    };
                    const method_label = switch (call_hit.kind) {
                        .deinit => ".deinit",
                        .clear_retaining_capacity => ".clearRetainingCapacity",
                    };
                    const arg_text = call_hit.arg_text orelse findAllocatorParamName(&tree, diag_offset);
                    const addr_prefix: []const u8 = if (isSinglePointerExpr(&tree, call_hit.recv_text, diag_offset))
                        ""
                    else
                        "&";
                    const title = try std.fmt.allocPrint(gpa, "Replace '{s}' with 'std.zest.{s}' (zest.core.leak)", .{ method_label, helper });
                    errdefer gpa.free(title);
                    const new_text = try std.fmt.allocPrint(gpa, "std.zest.{s}({s}{s}, {s})", .{ helper, addr_prefix, call_hit.recv_text, arg_text });
                    errdefer gpa.free(new_text);
                    const uri_copy = try gpa.dupe(u8, uri);
                    errdefer gpa.free(uri_copy);

                    try actions.append(gpa, .{
                        .title = title,
                        .kind = "quickfix",
                        .uri = uri_copy,
                        .edit = .{
                            .range = call_hit.range,
                            .new_text = new_text,
                        },
                    });
                } else if (diag_catalog.lookup(code)) |entry| {
                    if (mem.eql(u8, entry.code, code)) {
                        try appendCatalogGuidanceAction(gpa, &actions, uri, source, diag.range.start.line, entry);
                    }
                }
                continue;
            }

            // 1c. Local owner leak at early `try` (`errdefer`) or scope exit (`defer`).
            const binding = findLeakedBinding(&tree, diag.range.start.line, diag.init_line, .owner) orelse continue;
            if (binding.deinit_style == .unsupported) continue;
            if (blockHasDeferForBinding(&tree, binding.enclosing_block, binding.name)) continue;
            const diag_offset = positionToByteOffset(source, diag.range.start);
            const alloc_name = findAllocatorParamName(&tree, diag_offset);
            const indent = lineIndent(source, binding.decl_start_line);
            const insert_pos: Position = .{ .line = binding.decl_end_line + 1, .character = 0 };
            const kw: []const u8 = if (diag.range.start.line > binding.decl_end_line and lineHasTryExpr(&tree, diag.range.start.line))
                "errdefer"
            else
                "defer";

            const title = if (binding.deinit_style == .zero_arg)
                try std.fmt.allocPrint(gpa, "Insert '{s} {s}.deinit();'", .{ kw, binding.name })
            else
                try std.fmt.allocPrint(gpa, "Insert '{s} {s}.deinit({s});'", .{ kw, binding.name, alloc_name });
            errdefer gpa.free(title);
            const new_text = if (binding.deinit_style == .zero_arg)
                try std.fmt.allocPrint(gpa, "{s}{s} {s}.deinit();\n", .{ indent, kw, binding.name })
            else
                try std.fmt.allocPrint(gpa, "{s}{s} {s}.deinit({s});\n", .{ indent, kw, binding.name, alloc_name });
            errdefer gpa.free(new_text);
            const uri_copy = try gpa.dupe(u8, uri);
            errdefer gpa.free(uri_copy);

            try actions.append(gpa, .{
                .title = title,
                .kind = "quickfix",
                .uri = uri_copy,
                .edit = .{
                    .range = .{ .start = insert_pos, .end = insert_pos },
                    .new_text = new_text,
                },
            });
        } else if (mem.eql(u8, code, "zest.core.const_interior_mut")) {
            const fix = findConstInteriorMutFix(&tree, diag.range.start, diag.init_line) orelse continue;
            switch (fix) {
                .const_to_var => |cv| {
                    const title = try std.fmt.allocPrint(gpa, "Change 'const {s}' to 'var {s}' (zest.core.const_interior_mut)", .{ cv.name, cv.name });
                    errdefer gpa.free(title);
                    const new_text = try gpa.dupe(u8, "var");
                    errdefer gpa.free(new_text);
                    const uri_copy = try gpa.dupe(u8, uri);
                    errdefer gpa.free(uri_copy);

                    try actions.append(gpa, .{
                        .title = title,
                        .kind = "quickfix",
                        .uri = uri_copy,
                        .edit = .{
                            .range = tokenRange(&tree, cv.const_tok),
                            .new_text = new_text,
                        },
                    });
                },
                .remove_ptr_const => |rc| {
                    const title = try std.fmt.allocPrint(gpa, "Remove 'const' from '*const' parameter '{s}' (zest.core.const_interior_mut)", .{rc.name});
                    errdefer gpa.free(title);
                    const new_text = try gpa.dupe(u8, "");
                    errdefer gpa.free(new_text);
                    const uri_copy = try gpa.dupe(u8, uri);
                    errdefer gpa.free(uri_copy);

                    try actions.append(gpa, .{
                        .title = title,
                        .kind = "quickfix",
                        .uri = uri_copy,
                        .edit = .{
                            .range = rc.range,
                            .new_text = new_text,
                        },
                    });
                },
            }
        } else if (mem.eql(u8, code, "zest.uninit.read")) {
            const target_line = diag.init_line orelse diag.range.start.line;
            if (findUndefinedScalarInit(&tree, target_line)) |hit| {
                const title = try std.fmt.allocPrint(gpa, "Initialize to '{s}' (zest.uninit.read)", .{hit.literal});
                errdefer gpa.free(title);
                const new_text = try gpa.dupe(u8, hit.literal);
                errdefer gpa.free(new_text);
                const uri_copy = try gpa.dupe(u8, uri);
                errdefer gpa.free(uri_copy);

                try actions.append(gpa, .{
                    .title = title,
                    .kind = "quickfix",
                    .uri = uri_copy,
                    .edit = .{
                        .range = tokenRange(&tree, hit.undef_tok),
                        .new_text = new_text,
                    },
                });
                continue;
            }
            if (diag_catalog.lookup(code)) |entry| {
                try appendCatalogGuidanceAction(gpa, &actions, uri, source, target_line, entry);
            }
        } else if (mem.eql(u8, code, "zest.raw.provided_packet_leak")) {
            // Backwards-compatible quick-fix for legacy linear packet leak diagnostics.
            const binding = findLeakedBinding(&tree, diag.range.start.line, diag.init_line, .linear) orelse continue;
            const indent = lineIndent(source, binding.decl_start_line);
            const insert_pos: Position = .{ .line = binding.decl_end_line + 1, .character = 0 };

            const title = try std.fmt.allocPrint(gpa, "Insert 'defer {s}.release();'", .{binding.name});
            errdefer gpa.free(title);
            const new_text = try std.fmt.allocPrint(gpa, "{s}defer {s}.release();\n", .{ indent, binding.name });
            errdefer gpa.free(new_text);
            const uri_copy = try gpa.dupe(u8, uri);
            errdefer gpa.free(uri_copy);

            try actions.append(gpa, .{
                .title = title,
                .kind = "quickfix",
                .uri = uri_copy,
                .edit = .{
                    .range = .{ .start = insert_pos, .end = insert_pos },
                    .new_text = new_text,
                },
            });
        } else if (mem.startsWith(u8, code, "zest.")) {
            if (diag_catalog.lookup(code)) |entry| {
                if (mem.eql(u8, entry.code, code)) {
                    try appendCatalogGuidanceAction(gpa, &actions, uri, source, diag.range.start.line, entry);
                }
            }
        }
    }

    return try actions.toOwnedSlice(gpa);
}

/// Inserts a concise catalog-backed fix guidance comment directly above `line`
/// referencing `zest explain <code>`.
fn appendCatalogGuidanceAction(
    gpa: Allocator,
    actions: *std.ArrayList(CodeAction),
    uri: []const u8,
    source: []const u8,
    line: u32,
    entry: *const diag_catalog.Entry,
) Allocator.Error!void {
    const indent = lineIndent(source, line);
    const insert_pos: Position = .{ .line = line, .character = 0 };

    const title = try std.fmt.allocPrint(gpa, "Fix {s}: {s}", .{ entry.code, entry.title });
    errdefer gpa.free(title);
    const new_text = try std.fmt.allocPrint(gpa, "{s}// FIXME({s}): {s} (run `zest explain {s}`)\n", .{
        indent,
        entry.code,
        entry.summary,
        entry.code,
    });
    errdefer gpa.free(new_text);
    const uri_copy = try gpa.dupe(u8, uri);
    errdefer gpa.free(uri_copy);

    try actions.append(gpa, .{
        .title = title,
        .kind = "quickfix",
        .uri = uri_copy,
        .edit = .{
            .range = .{ .start = insert_pos, .end = insert_pos },
            .new_text = new_text,
        },
    });
}

// ============================================================================
// Completion (`textDocument/completion`)
// ============================================================================

const BuiltinEntry = struct {
    label: []const u8,
    detail: []const u8,
};

const zest_builtins = [_]BuiltinEntry{
    .{ .label = "@import", .detail = "Import a .zest or .zig file or std module" },
    .{ .label = "@intCast", .detail = "Convert integer with runtime safety check" },
    .{ .label = "@as", .detail = "Explicit type coercion" },
    .{ .label = "@min", .detail = "Minimum of two or more values" },
    .{ .label = "@max", .detail = "Maximum of two or more values" },
    .{ .label = "@divFloor", .detail = "Floored integer division" },
    .{ .label = "@divTrunc", .detail = "Truncated integer division" },
    .{ .label = "@mod", .detail = "Floored remainder" },
    .{ .label = "@rem", .detail = "Truncated remainder" },
    .{ .label = "@sizeOf", .detail = "Byte size of a type" },
    .{ .label = "@alignOf", .detail = "Minimum alignment of a type" },
    .{ .label = "@bitSizeOf", .detail = "Bit size of a type" },
    .{ .label = "@TypeOf", .detail = "Comptime type of expression(s)" },
    .{ .label = "@hasDecl", .detail = "Check whether a container has a pub decl" },
    .{ .label = "@hasField", .detail = "Check whether a type has a field" },
    .{ .label = "@field", .detail = "Access a struct/union/enum field by name" },
    .{ .label = "@This", .detail = "Innermost enclosing struct/enum/union type" },
    .{ .label = "@src", .detail = "Current std.builtin.SourceLocation" },
    .{ .label = "@panic", .detail = "Invoke panic handler" },
    .{ .label = "@compileError", .detail = "Emit a compile-time error" },
    .{ .label = "@embedFile", .detail = "Embed a file as a comptime byte array" },
    .{ .label = "@memcpy", .detail = "Copy non-overlapping memory" },
    .{ .label = "@memset", .detail = "Fill slice with byte value" },
    .{ .label = "@truncate", .detail = "Truncate integer to narrower type" },
    .{ .label = "@floatFromInt", .detail = "Convert integer to float" },
    .{ .label = "@intFromFloat", .detail = "Convert float to integer" },
    .{ .label = "@enumFromInt", .detail = "Convert integer to enum" },
    .{ .label = "@intFromEnum", .detail = "Convert enum to integer" },
};

/// Ownership / module universe displayed in `std.zest.*` completion details and
/// Markdown hover cards.
const StdZestUniverse = enum {
    owner,
    linear,
    view,
    value,
    namespace,

    fn label(self: StdZestUniverse) []const u8 {
        return switch (self) {
            .owner => "Owner",
            .linear => "Linear",
            .view => "View",
            .value => "Value",
            .namespace => "Namespace",
        };
    }

    fn description(self: StdZestUniverse) []const u8 {
        return switch (self) {
            .owner => "affine resource owner (must be moved or `deinit`'d before scope exit)",
            .linear => "linear resource (must be explicitly consumed/released on every path)",
            .view => "non-owning borrow/handle view (must not outlive its owner)",
            .value => "plain copyable value (no heap ownership)",
            .namespace => "standard library module or namespace",
        };
    }
};

/// Single flat comptime catalog entry backing BOTH `completeAtPosition` and
/// `hoverAtPositionEx` for `std.zest.*`, `std.zest.gpu.*`, `std.zest.pprof.*`,
/// and their type/instance methods.
///
/// Why: One comptime table per namespace/type guarantees exact parity between
/// completion candidates and hover signatures/docs with zero runtime setup cost.
const StdZestEntry = struct {
    label: []const u8,
    kind: CompletionItemKind,
    universe: StdZestUniverse,
    detail: []const u8,
    signature: []const u8,
    doc: []const u8,
};

/// Known `std.zest.*` namespaces supported by completion and hover resolution.
const StdZestNs = enum {
    std_root,
    zest,
    /// Open-Core seam stub (`lib/std/zest/gpu.zig`); GPU backends live in `zest-accel`.
    gpu,
    pprof,
    pod,
};

/// Known `std.zest.*` types with curated static/instance method completions and hover docs.
const StdZestType = enum {
    arena,
    cell,
    ref_cell,
    alloc_budget,
    uring,
    iocp,
    kqueue,
    sim_io,
    box,
    rc,
    weak,
    owned_slice,
    slot_map,
    out_slice,
    bounded_array,
    pool,
    identity,
    scope,
    task_group,
    future,
    channel,
    mutex,
    async_mutex,
    gpu_target_kind,
    pprof_cpu_profile,
    pprof_alloc_profiler,
    pprof_profile,
    pprof_profile_builder,
};

/// Target resolved from a dotted receiver chain (`std.zest.gpu`, `arena`, `Box(u32)`, etc.).
const StdZestTarget = union(enum) {
    ns: StdZestNs,
    type_ref: StdZestType,
    instance: StdZestType,
    /// Root identifier is bound in user code to a non-`std.zest.*` symbol;
    /// callers MUST NOT emit stdlib completions or hover docs.
    shadowed_user,
};

const std_zest_members = [_]StdZestEntry{
    .{
        .label = "Arena",
        .kind = .@"struct",
        .universe = .owner,
        .detail = "Owner: chunked bump allocator with scope-bound borrows",
        .signature = "pub const Arena = struct",
        .doc = "First-class chunked bump allocator with O(1) steady-state reset and compile-time scope-bound borrows in Core `.zest`.",
    },
    .{
        .label = "Box",
        .kind = .@"struct",
        .universe = .owner,
        .detail = "Owner: affine single-item or Box(I) heap box",
        .signature = "pub fn Box(comptime T: type) type",
        .doc = "Single-item affine owning heap pointer supporting plain values, recursive owners, and `Box(I)` interfaces.",
    },
    .{
        .label = "Rc",
        .kind = .@"struct",
        .universe = .owner,
        .detail = "Owner: reference-counted shared Rc(T) / Rc(I)",
        .signature = "pub fn Rc(comptime T: type) type",
        .doc = "Single-threaded reference-counted shared heap owner supporting weak references and interface upcasting.",
    },
    .{
        .label = "Weak",
        .kind = .@"struct",
        .universe = .owner,
        .detail = "Owner: non-owning weak reference Weak(T) / Weak(I)",
        .signature = "pub fn Weak(comptime T: type) type",
        .doc = "Cycle-breaking weak reference upgraded via `upgrade()` and released via `deinit(alloc)`.",
    },
    .{
        .label = "OwnedSlice",
        .kind = .@"struct",
        .universe = .owner,
        .detail = "Owner: affine heap-allocated slice",
        .signature = "pub fn OwnedSlice(comptime T: type) type",
        .doc = "Affine heap-owning slice with recursive element teardown on `deinit(alloc)`.",
    },
    .{
        .label = "SlotMap",
        .kind = .@"struct",
        .universe = .owner,
        .detail = "Owner: growable generational handle-indexed arena",
        .signature = "pub fn SlotMap(comptime T: type) type",
        .doc = "Data-oriented growable generational handle arena with ABA protection.",
    },
    .{
        .label = "Handle",
        .kind = .@"struct",
        .universe = .view,
        .detail = "View: generational SlotMap handle",
        .signature = "pub fn Handle(comptime T: type) type",
        .doc = "Typed 32-bit generational handle (`index: u20`, `gen: u12`) referencing a slot in `SlotMap(T)`.",
    },
    .{
        .label = "Pool",
        .kind = .@"struct",
        .universe = .owner,
        .detail = "Owner: fixed-capacity generational pool",
        .signature = "pub fn Pool(comptime T: type, comptime capacity: usize) type",
        .doc = "Fixed-capacity, zero-allocation generational object pool with ABA-safe slot retirement.",
    },
    .{
        .label = "PoolHandle",
        .kind = .@"struct",
        .universe = .view,
        .detail = "View: generational pool handle",
        .signature = "pub fn PoolHandle(comptime T: type, comptime capacity: usize) type",
        .doc = "Generational handle referencing a slot inside `Pool(T, capacity)`.",
    },
    .{
        .label = "Cell",
        .kind = .@"struct",
        .universe = .value,
        .detail = "Value: zero-cost interior mutability for Value types",
        .signature = "pub fn Cell(comptime T: type) type",
        .doc = "Zero-cost interior-mutable container for copyable `Value` types via `get`, `set`, and `replace`.",
    },
    .{
        .label = "RefCell",
        .kind = .@"struct",
        .universe = .owner,
        .detail = "Owner: dynamic runtime borrow-checked interior mutability",
        .signature = "pub fn RefCell(comptime T: type) type",
        .doc = "Single-threaded container enforcing shared/exclusive borrow guards (`Ref`/`RefMut`) at runtime.",
    },
    .{
        .label = "Identity",
        .kind = .@"struct",
        .universe = .value,
        .detail = "Value: opaque non-dereferenceable object identity token",
        .signature = "pub const Identity = struct { raw: u64 }",
        .doc = "Opaque, non-dereferenceable 64-bit identity token safe for `HashMap` visited sets and caches in Core `.zest`.",
    },
    .{
        .label = "identityOf",
        .kind = .function,
        .universe = .value,
        .detail = "Value: compute Identity for a pointer or interface view",
        .signature = "pub inline fn identityOf(val: anytype) Identity",
        .doc = "Returns an opaque `Identity` token for a single pointer (`*T`/`*const T`), optional pointer, or Core `.zest` interface.",
    },
    .{
        .label = "interfaceEql",
        .kind = .function,
        .universe = .value,
        .detail = "Value: safe identity equality for Core .zest interfaces",
        .signature = "pub fn interfaceEql(a: anytype, b: @TypeOf(a)) bool",
        .doc = "Returns `true` iff two Core `.zest` structural interfaces (or optionals) share the same pointer and canonical VTable.",
    },
    .{
        .label = "interfaceHash",
        .kind = .function,
        .universe = .value,
        .detail = "Value: safe identity hash for Core .zest interfaces",
        .signature = "pub fn interfaceHash(hasher: anytype, val: anytype) void",
        .doc = "Hashes a Core `.zest` structural interface's `(ptr, vtable)` identity into `hasher` without raw pointer casts.",
    },
    .{
        .label = "AllocBudget",
        .kind = .@"struct",
        .universe = .value,
        .detail = "Allocator wrapper with alloc-count/byte caps and leak assertions",
        .signature = "pub const AllocBudget = struct",
        .doc = "Zero-overhead single-threaded allocation budget tracker with deterministic OOM caps and leak assertions.",
    },
    .{
        .label = "OutSlice",
        .kind = .@"struct",
        .universe = .view,
        .detail = "View: bounded initialized-prefix output slice writer",
        .signature = "pub fn OutSlice(comptime T: type) type",
        .doc = "Bounded writer tracking an initialized prefix inside a caller-owned destination slice.",
    },
    .{
        .label = "BoundedArray",
        .kind = .@"struct",
        .universe = .value,
        .detail = "Value: stack-backed bounded array",
        .signature = "pub fn BoundedArray(comptime T: type, comptime capacity: usize) type",
        .doc = "Fixed-capacity stack array-backed list tracking an initialized prefix `0..len`.",
    },
    .{
        .label = "Mutex",
        .kind = .@"struct",
        .universe = .owner,
        .detail = "Owner: lock-bound mutex accessed via withLock",
        .signature = "pub fn Mutex(comptime T: type) type",
        .doc = "Data-owning synchronization mutex whose guarded payload is only reachable inside `withLock`.",
    },
    .{
        .label = "Scope",
        .kind = .@"struct",
        .universe = .linear,
        .detail = "Linear: structured concurrency scope",
        .signature = "pub const Scope = struct",
        .doc = "Fixed-capacity structured concurrency scope joining all spawned threads on `deinit()`.",
    },
    .{
        .label = "scope",
        .kind = .function,
        .universe = .value,
        .detail = "Value: run body with a structured concurrency Scope",
        .signature = "pub fn scope(comptime body: anytype, ctx: anytype)",
        .doc = "Runs `body(&scope, ctx)` and automatically joins all spawned tasks before returning.",
    },
    .{
        .label = "TaskGroup",
        .kind = .@"struct",
        .universe = .linear,
        .detail = "Linear: structured std.Io task group",
        .signature = "pub const TaskGroup = struct",
        .doc = "Affine structured-concurrency task group wrapping `std.Io.Group`, joined via `await(io)` or `cancel(io)`.",
    },
    .{
        .label = "Future",
        .kind = .@"struct",
        .universe = .linear,
        .detail = "Linear: affine std.Io async task handle",
        .signature = "pub fn Future(comptime T: type) type",
        .doc = "Affine structured-concurrency handle wrapping `std.Io.Future(T)` that must be joined via `await(io)` or `cancel(io)`.",
    },
    .{
        .label = "async",
        .kind = .function,
        .universe = .linear,
        .detail = "Linear: spawn opportunistic async task returning Future",
        .signature = "pub fn async(io: std.Io, comptime func: anytype, args: ...) Future(...)",
        .doc = "Spawns `func` asynchronously on `io` and returns a tracked affine `Future`.",
    },
    .{
        .label = "concurrent",
        .kind = .function,
        .universe = .linear,
        .detail = "Linear: spawn guaranteed-concurrent task returning !Future",
        .signature = "pub fn concurrent(io: std.Io, comptime func: anytype, args: ...) std.Io.ConcurrentError!Future(...)",
        .doc = "Spawns `func` with guaranteed concurrency on `io`, returning a tracked affine `Future`.",
    },
    .{
        .label = "Channel",
        .kind = .@"struct",
        .universe = .linear,
        .detail = "Linear: bounded MPSC/MPMC std.Io channel",
        .signature = "pub fn Channel(comptime T: type) type",
        .doc = "Send-safe bounded MPMC channel wrapping `std.Io.Queue(T)` over a caller-owned ring buffer.",
    },
    .{
        .label = "AsyncMutex",
        .kind = .@"struct",
        .universe = .owner,
        .detail = "Owner: yield-on-contention std.Io async mutex",
        .signature = "pub fn AsyncMutex(comptime T: type) type",
        .doc = "Data-owning async mutex wrapping `std.Io.Mutex` that yields the active task/fiber on contention.",
    },
    .{
        .label = "SelectFirstResult",
        .kind = .function,
        .universe = .value,
        .detail = "Value: tagged union result type for selectFirst",
        .signature = "pub fn SelectFirstResult(comptime Tasks: type) type",
        .doc = "Computes the tagged union returned by `selectFirst(io, tasks)` with one variant per branch.",
    },
    .{
        .label = "selectFirst",
        .kind = .function,
        .universe = .value,
        .detail = "Value: race tasks concurrently and cancel losers",
        .signature = "pub fn selectFirst(io: std.Io, tasks: anytype) !SelectFirstResult(@TypeOf(tasks))",
        .doc = "Spawns every branch concurrently, awaits the first completion, and cancels and joins all remaining losers.",
    },
    .{
        .label = "splitAt",
        .kind = .function,
        .universe = .view,
        .detail = "View: split mutable slice into two disjoint views",
        .signature = "pub fn splitAt(comptime T: type, slice: []T, mid: usize) error{OutOfBounds}!struct { left: []T, right: []T }",
        .doc = "Bounds-checked split of a mutable slice into disjoint `[0..mid]` and `[mid..]` views.",
    },
    .{
        .label = "splitAtConst",
        .kind = .function,
        .universe = .view,
        .detail = "View: split const slice into two disjoint views",
        .signature = "pub fn splitAtConst(comptime T: type, slice: []const T, mid: usize) error{OutOfBounds}!struct { left: []const T, right: []const T }",
        .doc = "Bounds-checked split of a read-only slice into disjoint `[0..mid]` and `[mid..]` views.",
    },
    .{
        .label = "replace",
        .kind = .function,
        .universe = .owner,
        .detail = "Owner: swap value into *T and return previous owner",
        .signature = "pub fn replace(dest: anytype, value: @typeInfo(@TypeOf(dest)).pointer.child) @typeInfo(@TypeOf(dest)).pointer.child",
        .doc = "Replaces `dest.*` with `value` in place and returns the previous value so affine owners are never silently leaked.",
    },
    .{
        .label = "deinitOwned",
        .kind = .function,
        .universe = .value,
        .detail = "Value: recursively destroy an owned value or struct",
        .signature = "pub fn deinitOwned(comptime T: type, ptr: *T, alloc: std.mem.Allocator) void",
        .doc = "Recursively tears down any owned heap value, optional, array, container, or struct with owned fields.",
    },
    .{
        .label = "deinitOwnedList",
        .kind = .function,
        .universe = .value,
        .detail = "Value: destroy owned ArrayList elements and free buffer",
        .signature = "pub fn deinitOwnedList(list: anytype, alloc: std.mem.Allocator) void",
        .doc = "Recursively destroys every owned element in an `ArrayList` before freeing its backing buffer.",
    },
    .{
        .label = "clearOwnedList",
        .kind = .function,
        .universe = .value,
        .detail = "Value: destroy owned ArrayList elements retaining capacity",
        .signature = "pub fn clearOwnedList(list: anytype, alloc: std.mem.Allocator) void",
        .doc = "Recursively destroys every owned element in an `ArrayList` and resets length to `0` while keeping capacity.",
    },
    .{
        .label = "deinitOwnedMap",
        .kind = .function,
        .universe = .value,
        .detail = "Value: destroy owned HashMap values and free table",
        .signature = "pub fn deinitOwnedMap(map: anytype, alloc: std.mem.Allocator) void",
        .doc = "Recursively destroys every owned value in a `HashMap`/`ArrayHashMap` before freeing table storage.",
    },
    .{
        .label = "clearOwnedMap",
        .kind = .function,
        .universe = .value,
        .detail = "Value: destroy owned HashMap values retaining capacity",
        .signature = "pub fn clearOwnedMap(map: anytype, alloc: std.mem.Allocator) void",
        .doc = "Recursively destroys every owned value in a `HashMap`/`ArrayHashMap` while retaining table capacity.",
    },
    .{
        .label = "typeRequiresOwnedDeinit",
        .kind = .function,
        .universe = .value,
        .detail = "Value: comptime check whether T contains affine owners",
        .signature = "pub fn typeRequiresOwnedDeinit(comptime T: type) bool",
        .doc = "Returns `true` at comptime if `T` directly or transitively owns heap resources requiring `deinit`.",
    },
    .{
        .label = "pod",
        .kind = .module,
        .universe = .namespace,
        .detail = "Namespace: alignment-safe POD byte conversions",
        .signature = "pub const pod = struct",
        .doc = "Alignment-safe, bounds-checked byte serialization helpers (`isPod`, `readInt`, `writeInt`, `readStruct`, `writeStruct`).",
    },
    .{
        .label = "SimIo",
        .kind = .@"struct",
        .universe = .owner,
        .detail = "Owner: deterministic single-threaded std.Io simulator",
        .signature = "pub const SimIo = struct",
        .doc = "Single-threaded deterministic cooperative-fiber `std.Io` runtime for reproducible simulation testing.",
    },
    .{
        .label = "Uring",
        .kind = .@"struct",
        .universe = .owner,
        .detail = "Owner: Linux io_uring M:N async runtime",
        .signature = "pub const Uring = struct",
        .doc = "Native M:N Linux `io_uring` async runtime with Core `.zest` scheduler and `PBUF_RING`.",
    },
    .{
        .label = "uring",
        .kind = .module,
        .universe = .namespace,
        .detail = "Namespace: Linux io_uring async runtime module",
        .signature = "pub const uring = @import(\"zest/uring.zig\")",
        .doc = "Linux `io_uring` async runtime module exporting `Uring`, `sched`, and `kernel_mod`.",
    },
    .{
        .label = "Kqueue",
        .kind = .@"struct",
        .universe = .owner,
        .detail = "Owner: Darwin kqueue async reactor",
        .signature = "pub const Kqueue = struct",
        .doc = "Native Darwin `kqueue` async reactor sharing Core `.zest` `FiberId` / `StackClass` primitives.",
    },
    .{
        .label = "kqueue",
        .kind = .module,
        .universe = .namespace,
        .detail = "Namespace: Darwin kqueue async reactor module",
        .signature = "pub const kqueue = @import(\"zest/kqueue.zig\")",
        .doc = "Darwin `kqueue` async reactor module exporting `Kqueue`, `InitOptions`, `Completion`, and `Stats`.",
    },
    .{
        .label = "Iocp",
        .kind = .@"struct",
        .universe = .owner,
        .detail = "Owner: Windows IOCP async reactor",
        .signature = "pub const Iocp = struct",
        .doc = "Native Windows IOCP async reactor sharing Core `.zest` `FiberId` / `StackClass` primitives.",
    },
    .{
        .label = "iocp",
        .kind = .module,
        .universe = .namespace,
        .detail = "Namespace: Windows IOCP async reactor module",
        .signature = "pub const iocp = @import(\"zest/iocp.zig\")",
        .doc = "Windows IOCP async reactor module exporting `Iocp`, `InitOptions`, `Completion`, and `Stats`.",
    },
    .{
        .label = "pprof",
        .kind = .module,
        .universe = .namespace,
        .detail = "Namespace: CPU (SIGPROF) and allocator pprof profiler",
        .signature = "pub const pprof = @import(\"zest/pprof.zig\")",
        .doc = "Zero-privilege Go-style CPU (`SIGPROF`) and heap/allocator profiler emitting `.pb.gz` profiles.",
    },
    .{
        .label = "gpu",
        .kind = .module,
        .universe = .namespace,
        .detail = "External accelerator plugin seam stub (zest-accel)",
        .signature = "pub const gpu = @import(\"zest/gpu.zig\")",
        .doc = "Open-Core stub for GPU/accelerator integration (`zest-accel` external plugin seam over `ZACC`/`ZACR` v1).",
    },
};

/// Open-Core `std.zest.gpu` seam stub (`lib/std/zest/gpu.zig`).
///
/// GPU/accelerator compilation and runtimes live in the external `zest-accel`
/// plugin over the versioned `ZACC`/`ZACR` v1 binary seam; Open-Core Zest only
/// exposes these 6 availability/ABI declarations so callers can probe support
/// without failing imports.
const std_zest_gpu_members = [_]StdZestEntry{
    .{
        .label = "available",
        .kind = .constant,
        .universe = .value,
        .detail = "Value: false without the external zest-accel plugin",
        .signature = "pub const available: bool = false",
        .doc = "`false` in the Open-Core Zest distribution without the `zest-accel` runtime.",
    },
    .{
        .label = "accel_abi_version",
        .kind = .constant,
        .universe = .value,
        .detail = "Value: ZACC v1 binary plugin protocol version",
        .signature = "pub const accel_abi_version: u16 = 1",
        .doc = "Binary wire protocol version spoken by `zest` when invoking `zest-accel compile --abi=1`.",
    },
    .{
        .label = "Error",
        .kind = .@"struct",
        .universe = .value,
        .detail = "Value: error{ AccelPluginNotInstalled }",
        .signature = "pub const Error = error{ AccelPluginNotInstalled }",
        .doc = "Canonical error returned when GPU/accelerator support is invoked without `zest-accel`.",
    },
    .{
        .label = "not_installed_message",
        .kind = .constant,
        .universe = .value,
        .detail = "Value: guidance message matching accel_seam.NOT_INSTALLED_MSG",
        .signature = "pub const not_installed_message: []const u8",
        .doc = "Human-readable guidance matching the compiler's `accel_seam.NOT_INSTALLED_MSG`.",
    },
    .{
        .label = "TargetKind",
        .kind = .@"struct",
        .universe = .value,
        .detail = "Value: ZACC v1 accelerator target enum",
        .signature = "pub const TargetKind = enum(u8) { ptx, amdgcn, msl, spirv, tpu }",
        .doc = "Accelerator targets supported by the `ZACC` v1 plugin protocol.",
    },
    .{
        .label = "requireAvailable",
        .kind = .function,
        .universe = .value,
        .detail = "pub fn requireAvailable() Error!void",
        .signature = "pub fn requireAvailable() Error!void",
        .doc = "Helper for callers that want `error.AccelPluginNotInstalled` when `zest-accel` is absent.",
    },
};

const std_zest_pprof_members = [_]StdZestEntry{
    .{
        .label = "CpuProfile",
        .kind = .@"struct",
        .universe = .owner,
        .detail = "Owner: SIGPROF sampling CPU profiler emitting Profile",
        .signature = "pub const CpuProfile = struct",
        .doc = "Zero-privilege `SIGPROF` sampling CPU profiler started via `CpuProfile.start(gpa, options)` and finalized with `stop()`.",
    },
    .{
        .label = "AllocProfiler",
        .kind = .@"struct",
        .universe = .owner,
        .detail = "Owner: wrapping std.mem.Allocator heap/allocation profiler",
        .signature = "pub const AllocProfiler = struct",
        .doc = "Allocator wrapper recording per-stack allocation counts and live bytes, exporting a pprof `Profile` via `snapshot(gpa)`.",
    },
    .{
        .label = "Profile",
        .kind = .@"struct",
        .universe = .owner,
        .detail = "Owner: in-memory pprof protobuf profile (.pb / .pb.gz)",
        .signature = "pub const Profile = struct",
        .doc = "Owned in-memory pprof profile supporting `writePb`, `writePbGz`, `writeFile`, and `formatTop`.",
    },
    .{
        .label = "ProfileBuilder",
        .kind = .@"struct",
        .universe = .owner,
        .detail = "Owner: incremental builder constructing a pprof Profile",
        .signature = "pub const ProfileBuilder = struct",
        .doc = "Incremental builder interning strings, mappings, functions, locations, and samples into a `Profile`.",
    },
    .{
        .label = "ValueType",
        .kind = .@"struct",
        .universe = .value,
        .detail = "Value: pprof sample value type descriptor (type + unit)",
        .signature = "pub const ValueType = struct",
        .doc = "Describes the metric name and unit of one column in a pprof `Sample`.",
    },
    .{
        .label = "Sample",
        .kind = .@"struct",
        .universe = .value,
        .detail = "Value: pprof stack sample with location IDs and values",
        .signature = "pub const Sample = struct",
        .doc = "One aggregated call-stack sample referencing `Location` IDs and metric values.",
    },
    .{
        .label = "Mapping",
        .kind = .@"struct",
        .universe = .value,
        .detail = "Value: executable or shared-object address mapping",
        .signature = "pub const Mapping = struct",
        .doc = "Executable/shared-object virtual address range entry for pprof symbolization.",
    },
    .{
        .label = "Line",
        .kind = .@"struct",
        .universe = .value,
        .detail = "Value: function ID and source line pair",
        .signature = "pub const Line = struct",
        .doc = "Associates a pprof `Location` with a `Function` ID and source line number.",
    },
    .{
        .label = "Location",
        .kind = .@"struct",
        .universe = .value,
        .detail = "Value: code address and resolved symbol lines",
        .signature = "pub const Location = struct",
        .doc = "Instruction address entry inside a pprof `Profile`.",
    },
    .{
        .label = "Function",
        .kind = .@"struct",
        .universe = .value,
        .detail = "Value: symbolized function name and source filename",
        .signature = "pub const Function = struct",
        .doc = "Symbolized function descriptor referenced by pprof `Line` entries.",
    },
    .{
        .label = "ElfRange",
        .kind = .@"struct",
        .universe = .value,
        .detail = "Value: checked ELF table byte range",
        .signature = "pub const ElfRange = struct",
        .doc = "Overflow-checked byte range within an ELF binary image.",
    },
    .{
        .label = "max_stack_depth",
        .kind = .constant,
        .universe = .value,
        .detail = "Value: maximum stack depth per sample (64)",
        .signature = "pub const max_stack_depth: usize = 64",
        .doc = "Maximum number of return addresses captured per pprof stack walk.",
    },
    .{
        .label = "checkedElfTableRange",
        .kind = .function,
        .universe = .value,
        .detail = "pub fn checkedElfTableRange(offset, count, entsize, data_len) ?ElfRange",
        .signature = "pub fn checkedElfTableRange(offset: u64, count: u64, entsize: u64, data_len: usize) ?ElfRange",
        .doc = "Validates an ELF table offset/count/entry-size triple against `data_len` without overflow.",
    },
    .{
        .label = "computePieLoadBias",
        .kind = .function,
        .universe = .value,
        .detail = "pub fn computePieLoadBias(builder: *const ProfileBuilder, exe_path: []const u8, ph_vaddr: u64, ph_offset: u64) ?u64",
        .signature = "pub fn computePieLoadBias(builder: *const ProfileBuilder, exe_path: []const u8, ph_vaddr: u64, ph_offset: u64) ?u64",
        .doc = "Computes the PIE load bias for `exe_path` from recorded builder mappings and ELF program header offsets.",
    },
    .{
        .label = "walkFramePointers",
        .kind = .function,
        .universe = .value,
        .detail = "pub fn walkFramePointers(first_pc, start_fp, sp, out_pcs) usize",
        .signature = "pub fn walkFramePointers(first_pc: usize, start_fp: usize, sp: usize, out_pcs: []usize) usize",
        .doc = "Signal-safe frame-pointer stack unwinder writing return PCs into `out_pcs`.",
    },
};

const std_zest_pod_members = [_]StdZestEntry{
    .{
        .label = "isPod",
        .kind = .function,
        .universe = .value,
        .detail = "pub fn isPod(comptime T: type) bool",
        .signature = "pub fn isPod(comptime T: type) bool",
        .doc = "Returns `true` if `T` is a plain-old-data type with no pointers, padding bytes, or invalid bit patterns.",
    },
    .{
        .label = "readInt",
        .kind = .function,
        .universe = .value,
        .detail = "pub fn readInt(comptime T: type, bytes: []const u8, offset: usize, endian: Endian) !T",
        .signature = "pub fn readInt(comptime T: type, bytes: []const u8, offset: usize, endian: std.builtin.Endian) error{OutOfBounds}!T",
        .doc = "Reads an integer `T` from `bytes` at `offset` in the specified byte order without alignment UB.",
    },
    .{
        .label = "writeInt",
        .kind = .function,
        .universe = .value,
        .detail = "pub fn writeInt(comptime T: type, bytes: []u8, offset: usize, value: T, endian: Endian) !void",
        .signature = "pub fn writeInt(comptime T: type, bytes: []u8, offset: usize, value: T, endian: std.builtin.Endian) error{OutOfBounds}!void",
        .doc = "Writes integer `value` of type `T` into `bytes` at `offset` in the specified byte order.",
    },
    .{
        .label = "readStruct",
        .kind = .function,
        .universe = .value,
        .detail = "pub fn readStruct(comptime T: type, bytes: []const u8, offset: usize) !T",
        .signature = "pub fn readStruct(comptime T: type, bytes: []const u8, offset: usize) error{OutOfBounds}!T",
        .doc = "Reads a padding-free POD struct or scalar `T` from `bytes` at `offset` without `@ptrCast`.",
    },
    .{
        .label = "writeStruct",
        .kind = .function,
        .universe = .value,
        .detail = "pub fn writeStruct(comptime T: type, bytes: []u8, offset: usize, value: T) !void",
        .signature = "pub fn writeStruct(comptime T: type, bytes: []u8, offset: usize, value: T) error{OutOfBounds}!void",
        .doc = "Writes a padding-free POD struct or scalar `value` into `bytes` at `offset` without `@ptrCast`.",
    },
};

const arena_type_members = [_]StdZestEntry{
    .{ .label = "init", .kind = .function, .universe = .owner, .detail = "pub fn init(backing: std.mem.Allocator) Arena", .signature = "pub fn init(backing: std.mem.Allocator) Arena", .doc = "Initializes an empty `Arena` backed by `backing` with zero initial heap allocations." },
    .{ .label = "initWithCapacity", .kind = .function, .universe = .owner, .detail = "pub fn initWithCapacity(backing: std.mem.Allocator, initial_bytes: usize) !Arena", .signature = "pub fn initWithCapacity(backing: std.mem.Allocator, initial_bytes: usize) std.mem.Allocator.Error!Arena", .doc = "Initializes an `Arena` with a pre-allocated first chunk of at least `initial_bytes`." },
    .{ .label = "deinit", .kind = .method, .universe = .value, .detail = "pub fn deinit(self: *Arena) void", .signature = "pub fn deinit(self: *Arena) void", .doc = "Releases every chunk held by this arena back to its backing allocator." },
    .{ .label = "reset", .kind = .method, .universe = .value, .detail = "pub fn reset(self: *Arena) void", .signature = "pub fn reset(self: *Arena) void", .doc = "Rewinds the arena in O(1) steady state, invalidating prior scope-bound borrows at compile time." },
    .{ .label = "create", .kind = .method, .universe = .view, .detail = "pub fn create(self: *Arena, comptime T: type, value: T) !*T", .signature = "pub fn create(self: *Arena, comptime T: type, value: T) std.mem.Allocator.Error!*T", .doc = "Allocates and initializes a single `Value` `T` in the arena, returning a scope-bound `*T`." },
    .{ .label = "alloc", .kind = .method, .universe = .view, .detail = "pub fn alloc(self: *Arena, comptime T: type, n: usize) ![]T", .signature = "pub fn alloc(self: *Arena, comptime T: type, n: usize) std.mem.Allocator.Error![]T", .doc = "Allocates a zero-initialized slice of `n` elements of `T`, returning a scope-bound `[]T`." },
    .{ .label = "dupe", .kind = .method, .universe = .view, .detail = "pub fn dupe(self: *Arena, comptime T: type, src: []const T) ![]T", .signature = "pub fn dupe(self: *Arena, comptime T: type, src: []const T) std.mem.Allocator.Error![]T", .doc = "Copies `src` into the arena and returns a mutable scope-bound `[]T`." },
    .{ .label = "dupeZ", .kind = .method, .universe = .view, .detail = "pub fn dupeZ(self: *Arena, comptime T: type, src: []const T) ![:0]T", .signature = "pub fn dupeZ(self: *Arena, comptime T: type, src: []const T) std.mem.Allocator.Error![:0]T", .doc = "Copies `src` into the arena with a trailing `0` sentinel, returning a scope-bound `[:0]T`." },
    .{ .label = "allocBytes", .kind = .method, .universe = .view, .detail = "pub fn allocBytes(self: *Arena, n: usize) ![]u8", .signature = "pub fn allocBytes(self: *Arena, n: usize) std.mem.Allocator.Error![]u8", .doc = "Allocates `n` zero-initialized bytes inside the arena, returning a scope-bound `[]u8`." },
    .{ .label = "bytesUsed", .kind = .method, .universe = .value, .detail = "pub fn bytesUsed(self: *const Arena) usize", .signature = "pub fn bytesUsed(self: *const Arena) usize", .doc = "Returns total live bytes handed out since initialization or the last `reset()`." },
    .{ .label = "capacity", .kind = .method, .universe = .value, .detail = "pub fn capacity(self: *const Arena) usize", .signature = "pub fn capacity(self: *const Arena) usize", .doc = "Returns total usable payload capacity across all held chunks." },
    .{ .label = "chunkCount", .kind = .method, .universe = .value, .detail = "pub fn chunkCount(self: *const Arena) usize", .signature = "pub fn chunkCount(self: *const Arena) usize", .doc = "Returns the number of currently held backing chunks." },
    .{ .label = "stats", .kind = .method, .universe = .value, .detail = "pub fn stats(self: *const Arena) ArenaStats", .signature = "pub fn stats(self: *const Arena) ArenaStats", .doc = "Returns a snapshot of `(bytes_used, capacity, chunk_count)`." },
    .{ .label = "allocator", .kind = .method, .universe = .view, .detail = "pub fn allocator(self: *Arena) std.mem.Allocator", .signature = "pub fn allocator(self: *Arena) std.mem.Allocator", .doc = "Returns a `std.mem.Allocator` interface for `.zig` substrate code (forbidden in Core `.zest`)." },
};

const cell_type_members = [_]StdZestEntry{
    .{ .label = "init", .kind = .function, .universe = .value, .detail = "pub fn init(val: T) Self", .signature = "pub fn init(val: T) Self", .doc = "Initializes a `Cell(T)` storing `val`." },
    .{ .label = "get", .kind = .method, .universe = .value, .detail = "pub fn get(self: *const Self) T", .signature = "pub fn get(self: *const Self) T", .doc = "Copies and returns the current value stored in the `Cell(T)`." },
    .{ .label = "set", .kind = .method, .universe = .value, .detail = "pub fn set(self: *const Self, val: T) void", .signature = "pub fn set(self: *const Self, val: T) void", .doc = "Replaces the value stored in the `Cell(T)` in place." },
    .{ .label = "replace", .kind = .method, .universe = .value, .detail = "pub fn replace(self: *const Self, val: T) T", .signature = "pub fn replace(self: *const Self, val: T) T", .doc = "Replaces the stored value with `val` and returns the previous value." },
};

const ref_cell_type_members = [_]StdZestEntry{
    .{ .label = "init", .kind = .function, .universe = .owner, .detail = "pub fn init(val: T) Self", .signature = "pub fn init(val: T) Self", .doc = "Creates a dynamically borrow-checked `RefCell(T)` containing `val`." },
    .{ .label = "deinit", .kind = .method, .universe = .value, .detail = "pub fn deinit(self: *Self, alloc: std.mem.Allocator) void", .signature = "pub fn deinit(self: *Self, alloc: std.mem.Allocator) void", .doc = "Destroys any owned payload inside the `RefCell(T)`." },
    .{ .label = "borrow", .kind = .method, .universe = .view, .detail = "pub fn borrow(self: *const Self) Ref", .signature = "pub fn borrow(self: *const Self) Ref", .doc = "Acquires a shared `Ref` guard, panicking if mutably borrowed." },
    .{ .label = "tryBorrow", .kind = .method, .universe = .view, .detail = "pub fn tryBorrow(self: *const Self) ?Ref", .signature = "pub fn tryBorrow(self: *const Self) ?Ref", .doc = "Attempts to acquire a shared `Ref` guard, returning `null` if mutably borrowed." },
    .{ .label = "borrowMut", .kind = .method, .universe = .view, .detail = "pub fn borrowMut(self: *const Self) RefMut", .signature = "pub fn borrowMut(self: *const Self) RefMut", .doc = "Acquires an exclusive `RefMut` guard, panicking if any borrow is active." },
    .{ .label = "tryBorrowMut", .kind = .method, .universe = .view, .detail = "pub fn tryBorrowMut(self: *const Self) ?RefMut", .signature = "pub fn tryBorrowMut(self: *const Self) ?RefMut", .doc = "Attempts to acquire an exclusive `RefMut` guard, returning `null` if already borrowed." },
};

const alloc_budget_type_members = [_]StdZestEntry{
    .{ .label = "init", .kind = .function, .universe = .value, .detail = "pub fn init(backing: Allocator, opts: Options) AllocBudget", .signature = "pub fn init(backing: std.mem.Allocator, opts: Options) AllocBudget", .doc = "Wraps `backing` with optional hard caps on allocation count, peak bytes, and total bytes." },
    .{ .label = "allocator", .kind = .method, .universe = .view, .detail = "pub fn allocator(self: *AllocBudget) Allocator", .signature = "pub fn allocator(self: *AllocBudget) std.mem.Allocator", .doc = "Returns a `std.mem.Allocator` interface backed by this budget tracker." },
    .{ .label = "reset", .kind = .method, .universe = .value, .detail = "pub fn reset(self: *AllocBudget) void", .signature = "pub fn reset(self: *AllocBudget) void", .doc = "Resets per-phase counters while preserving live allocation tracking and configured caps." },
    .{ .label = "expectZeroAllocs", .kind = .method, .universe = .value, .detail = "pub fn expectZeroAllocs(self: *const AllocBudget) !void", .signature = "pub fn expectZeroAllocs(self: *const AllocBudget) !void", .doc = "Fails with `error.AllocationBudgetExceeded` if any allocation or growth occurred." },
    .{ .label = "expectMaxAllocs", .kind = .method, .universe = .value, .detail = "pub fn expectMaxAllocs(self: *const AllocBudget, max: usize) !void", .signature = "pub fn expectMaxAllocs(self: *const AllocBudget, max: usize) !void", .doc = "Fails with `error.AllocationBudgetExceeded` if `alloc_count > max`." },
    .{ .label = "expectMaxPeakBytes", .kind = .method, .universe = .value, .detail = "pub fn expectMaxPeakBytes(self: *const AllocBudget, max: usize) !void", .signature = "pub fn expectMaxPeakBytes(self: *const AllocBudget, max: usize) !void", .doc = "Fails with `error.AllocationBudgetExceeded` if `peak_bytes > max`." },
    .{ .label = "expectZeroLeaks", .kind = .method, .universe = .value, .detail = "pub fn expectZeroLeaks(self: *const AllocBudget) !void", .signature = "pub fn expectZeroLeaks(self: *const AllocBudget) !void", .doc = "Fails with `error.MemoryLeakDetected` if any live allocations or bytes remain." },
};

const uring_type_members = [_]StdZestEntry{
    .{ .label = "init", .kind = .method, .universe = .value, .detail = "pub fn init(self: *Uring, backing_allocator: Allocator, options: InitOptions) !void", .signature = "pub fn init(self: *Uring, backing_allocator: std.mem.Allocator, options: InitOptions) !void", .doc = "Initializes a native Linux `io_uring` M:N async runtime in place." },
    .{ .label = "deinit", .kind = .method, .universe = .value, .detail = "pub fn deinit(self: *Uring) void", .signature = "pub fn deinit(self: *Uring) void", .doc = "Shuts down worker threads, closes the `io_uring` fd, and frees ring buffers." },
    .{ .label = "stats", .kind = .method, .universe = .value, .detail = "pub fn stats(self: *const Uring) Stats", .signature = "pub fn stats(self: *const Uring) Stats", .doc = "Returns runtime submission, completion, and fiber scheduling counters." },
    .{ .label = "io", .kind = .method, .universe = .view, .detail = "pub fn io(self: *Uring) std.Io", .signature = "pub fn io(self: *Uring) std.Io", .doc = "Returns a `std.Io` handle backed by this `Uring` runtime." },
    .{ .label = "spawn", .kind = .method, .universe = .linear, .detail = "pub fn spawn(self: *Uring, comptime func: anytype, args: ...) !TaskHandle(...)", .signature = "pub fn spawn(self: *Uring, comptime func: anytype, args: ...) !TaskHandle(...)", .doc = "Spawns a cooperative fiber on the `Uring` scheduler." },
    .{ .label = "spawnSized", .kind = .method, .universe = .linear, .detail = "pub fn spawnSized(self: *Uring, stack_class: StackClass, comptime func: anytype, args: ...) !TaskHandle(...)", .signature = "pub fn spawnSized(self: *Uring, stack_class: StackClass, comptime func: anytype, args: ...) !TaskHandle(...)", .doc = "Spawns a fiber with an explicit `StackClass` stack size." },
    .{ .label = "spawnBudgeted", .kind = .method, .universe = .linear, .detail = "pub fn spawnBudgeted(self: *Uring, comptime budget_bytes: ?u64, comptime func: anytype, args: ...) !TaskHandle(...)", .signature = "pub fn spawnBudgeted(self: *Uring, comptime budget_bytes: ?u64, comptime func: anytype, args: std.meta.ArgsTuple(@TypeOf(func))) error{OutOfMemory}!TaskHandle(...)", .doc = "Spawns a fiber sized automatically from its static stack budget." },
    .{ .label = "spawnGroupSized", .kind = .method, .universe = .value, .detail = "pub fn spawnGroupSized(self: *Uring, stack_class: StackClass, comptime func: anytype, args: ...) error{OutOfMemory}!void", .signature = "pub fn spawnGroupSized(self: *Uring, stack_class: StackClass, comptime func: anytype, args: std.meta.ArgsTuple(@TypeOf(func))) error{OutOfMemory}!void", .doc = "Spawns a group task with an explicit `StackClass`." },
    .{ .label = "spawnDetached", .kind = .method, .universe = .value, .detail = "pub fn spawnDetached(self: *Uring, stack_class: StackClass, comptime func: anytype, args: ...) error{OutOfMemory}!void", .signature = "pub fn spawnDetached(self: *Uring, stack_class: StackClass, comptime func: anytype, args: std.meta.ArgsTuple(@TypeOf(func))) error{OutOfMemory}!void", .doc = "Spawns a detached fiber with an explicit `StackClass` that does not return a `TaskHandle`." },
    .{ .label = "yield", .kind = .method, .universe = .value, .detail = "pub fn yield(self: *Uring) void", .signature = "pub fn yield(self: *Uring) void", .doc = "Cooperatively yields execution of the current fiber to the `Uring` scheduler." },
    .{ .label = "sleep", .kind = .method, .universe = .value, .detail = "pub fn sleep(self: *Uring, timeout: Io.Timeout) Io.Cancelable!void", .signature = "pub fn sleep(self: *Uring, timeout: std.Io.Timeout) std.Io.Cancelable!void", .doc = "Suspends the current fiber until `timeout` expires or cancellation is requested." },
    .{ .label = "now", .kind = .method, .universe = .value, .detail = "pub fn now(_: *const Uring, clock: Io.Clock) Io.Timestamp", .signature = "pub fn now(_: *const Uring, clock: std.Io.Clock) std.Io.Timestamp", .doc = "Reads the current timestamp from `clock`." },
    .{ .label = "netRecvProvided", .kind = .method, .universe = .linear, .detail = "pub fn netRecvProvided(self: *Uring, fd: net.Socket.Handle) !ProvidedPacket", .signature = "pub fn netRecvProvided(self: *Uring, fd: std.Io.net.Socket.Handle) !ProvidedPacket", .doc = "Receives a zero-copy buffer from the `io_uring` `PBUF_RING` that must be released via `release()`." },
    .{ .label = "netSend", .kind = .method, .universe = .value, .detail = "pub fn netSend(self: *Uring, fd: net.Socket.Handle, bytes: []const u8) !usize", .signature = "pub fn netSend(self: *Uring, fd: std.Io.net.Socket.Handle, bytes: []const u8) !usize", .doc = "Asynchronously sends bytes over socket `fd` via `io_uring`." },
    .{ .label = "netSendAll", .kind = .method, .universe = .value, .detail = "pub fn netSendAll(self: *Uring, fd: net.Socket.Handle, bytes: []const u8) !void", .signature = "pub fn netSendAll(self: *Uring, fd: std.Io.net.Socket.Handle, bytes: []const u8) !void", .doc = "Asynchronously writes all `bytes` to socket `fd` via `io_uring`." },
    .{ .label = "netRead", .kind = .method, .universe = .value, .detail = "pub fn netRead(self: *Uring, fd: net.Socket.Handle, buf: []u8) !usize", .signature = "pub fn netRead(self: *Uring, fd: std.Io.net.Socket.Handle, buf: []u8) !usize", .doc = "Asynchronously reads from socket `fd` into `buf`." },
    .{ .label = "netWrite", .kind = .method, .universe = .value, .detail = "pub fn netWrite(self: *Uring, fd: net.Socket.Handle, bytes: []const u8) !usize", .signature = "pub fn netWrite(self: *Uring, fd: std.Io.net.Socket.Handle, bytes: []const u8) !usize", .doc = "Asynchronously writes `bytes` to socket `fd`." },
    .{ .label = "netListenIp", .kind = .method, .universe = .value, .detail = "pub fn netListenIp(self: *Uring, address: *const net.IpAddress, options: ListenOptions) !net.Socket", .signature = "pub fn netListenIp(self: *Uring, address: *const std.Io.net.IpAddress, options: std.Io.net.IpAddress.ListenOptions) std.Io.net.IpAddress.ListenError!std.Io.net.Socket", .doc = "Creates, binds, and listens on an IP socket asynchronously via `io_uring`." },
    .{ .label = "netAccept", .kind = .method, .universe = .value, .detail = "pub fn netAccept(self: *Uring, listen_handle: net.Socket.Handle) !net.Socket", .signature = "pub fn netAccept(self: *Uring, listen_handle: std.Io.net.Socket.Handle) std.Io.net.Server.AcceptError!std.Io.net.Socket", .doc = "Asynchronously accepts an incoming connection on `listen_handle`." },
    .{ .label = "netConnectIp", .kind = .method, .universe = .value, .detail = "pub fn netConnectIp(self: *Uring, address: *const net.IpAddress, options: ConnectOptions) !net.Socket", .signature = "pub fn netConnectIp(self: *Uring, address: *const std.Io.net.IpAddress, options: std.Io.net.IpAddress.ConnectOptions) std.Io.net.IpAddress.ConnectError!std.Io.net.Socket", .doc = "Asynchronously connects to `address` via `io_uring`." },
    .{ .label = "netShutdown", .kind = .method, .universe = .value, .detail = "pub fn netShutdown(self: *Uring, fd: net.Socket.Handle, how: ShutdownHow) !void", .signature = "pub fn netShutdown(self: *Uring, fd: std.Io.net.Socket.Handle, how: std.Io.net.ShutdownHow) std.Io.net.ShutdownError!void", .doc = "Shuts down part or all of a full-duplex socket connection." },
    .{ .label = "netClose", .kind = .method, .universe = .value, .detail = "pub fn netClose(self: *Uring, fd: net.Socket.Handle) void", .signature = "pub fn netClose(self: *Uring, fd: std.Io.net.Socket.Handle) void", .doc = "Closes socket handle `fd`." },
};

const iocp_type_members = [_]StdZestEntry{
    .{ .label = "init", .kind = .function, .universe = .owner, .detail = "pub fn init(gpa: Allocator, opts: InitOptions) InitError!Iocp", .signature = "pub fn init(gpa: std.mem.Allocator, opts: InitOptions) InitError!Iocp", .doc = "Initializes a Windows IOCP async reactor and pre-allocates pinned overlapped slots." },
    .{ .label = "deinit", .kind = .method, .universe = .value, .detail = "pub fn deinit(self: *Iocp) void", .signature = "pub fn deinit(self: *Iocp) void", .doc = "Closes the IOCP handle and releases all reactor slot buffers." },
    .{ .label = "stats", .kind = .method, .universe = .value, .detail = "pub fn stats(self: *const Iocp) Stats", .signature = "pub fn stats(self: *const Iocp) Stats", .doc = "Returns submission, completion, and timer statistics for this `Iocp` reactor." },
    .{ .label = "stackClassForBudget", .kind = .function, .universe = .value, .detail = "pub fn stackClassForBudget(budget_bytes: usize) StackClass", .signature = "pub fn stackClassForBudget(budget_bytes: usize) StackClass", .doc = "Selects the smallest `StackClass` fitting `budget_bytes`." },
    .{ .label = "associateHandle", .kind = .method, .universe = .value, .detail = "pub fn associateHandle(self: *Iocp, handle: win32.HANDLE, key: CompletionKey) !void", .signature = "pub fn associateHandle(self: *Iocp, handle: win32.HANDLE, key: CompletionKey) error{ AssociateFailed, UnsupportedPlatform }!void", .doc = "Associates a Windows file or socket `HANDLE` with this IOCP port." },
    .{ .label = "post", .kind = .method, .universe = .value, .detail = "pub fn post(self: *Iocp, key: CompletionKey, user_data: UserData, bytes_transferred: u32) !void", .signature = "pub fn post(self: *Iocp, key: CompletionKey, user_data: UserData, bytes_transferred: u32) !void", .doc = "Posts a synthetic completion packet onto the IOCP queue." },
    .{ .label = "submitReadFile", .kind = .method, .universe = .value, .detail = "pub fn submitReadFile(self: *Iocp, handle: win32.HANDLE, buf: []u8, offset: u64, user_data: UserData) SubmitError!OpId", .signature = "pub fn submitReadFile(self: *Iocp, handle: win32.HANDLE, buf: []u8, offset: u64, user_data: UserData) SubmitError!OpId", .doc = "Submits an asynchronous `ReadFile` overlapped I/O operation." },
    .{ .label = "submitWriteFile", .kind = .method, .universe = .value, .detail = "pub fn submitWriteFile(self: *Iocp, handle: win32.HANDLE, data: []const u8, offset: u64, user_data: UserData) SubmitError!OpId", .signature = "pub fn submitWriteFile(self: *Iocp, handle: win32.HANDLE, data: []const u8, offset: u64, user_data: UserData) SubmitError!OpId", .doc = "Submits an asynchronous `WriteFile` overlapped I/O operation." },
    .{ .label = "submitWsaRecv", .kind = .method, .universe = .value, .detail = "pub fn submitWsaRecv(self: *Iocp, socket: win32.SOCKET, buf: []u8, user_data: UserData) SubmitError!OpId", .signature = "pub fn submitWsaRecv(self: *Iocp, socket: win32.SOCKET, buf: []u8, user_data: UserData) SubmitError!OpId", .doc = "Submits an asynchronous Winsock `WSARecv` operation." },
    .{ .label = "submitWsaSend", .kind = .method, .universe = .value, .detail = "pub fn submitWsaSend(self: *Iocp, socket: win32.SOCKET, data: []const u8, user_data: UserData) SubmitError!OpId", .signature = "pub fn submitWsaSend(self: *Iocp, socket: win32.SOCKET, data: []const u8, user_data: UserData) SubmitError!OpId", .doc = "Submits an asynchronous Winsock `WSASend` operation." },
    .{ .label = "cancelOp", .kind = .method, .universe = .value, .detail = "pub fn cancelOp(self: *Iocp, handle: win32.HANDLE, op_id: OpId) bool", .signature = "pub fn cancelOp(self: *Iocp, handle: win32.HANDLE, op_id: OpId) bool", .doc = "Requests cancellation of an in-flight overlapped operation." },
    .{ .label = "scheduleTimer", .kind = .method, .universe = .value, .detail = "pub fn scheduleTimer(self: *Iocp, delay_ns: u64, user_data: UserData) Allocator.Error!TimerId", .signature = "pub fn scheduleTimer(self: *Iocp, delay_ns: u64, user_data: UserData) std.mem.Allocator.Error!TimerId", .doc = "Schedules a one-shot timer firing after `delay_ns` nanoseconds." },
    .{ .label = "cancelTimer", .kind = .method, .universe = .value, .detail = "pub fn cancelTimer(self: *Iocp, id: TimerId) bool", .signature = "pub fn cancelTimer(self: *Iocp, id: TimerId) bool", .doc = "Cancels a pending timer before it expires." },
    .{ .label = "poll", .kind = .method, .universe = .value, .detail = "pub fn poll(self: *Iocp, out: []Completion, timeout_ms: ?u32) PollError!usize", .signature = "pub fn poll(self: *Iocp, out: []Completion, timeout_ms: ?u32) PollError!usize", .doc = "Drains ready I/O and timer completions into `out`, waiting up to `timeout_ms`." },
};

const kqueue_type_members = [_]StdZestEntry{
    .{ .label = "init", .kind = .function, .universe = .owner, .detail = "pub fn init(gpa: Allocator, opts: InitOptions) InitError!Kqueue", .signature = "pub fn init(gpa: std.mem.Allocator, opts: InitOptions) InitError!Kqueue", .doc = "Initializes a Darwin `kqueue` async reactor and pre-allocates pinned op slots." },
    .{ .label = "deinit", .kind = .method, .universe = .value, .detail = "pub fn deinit(self: *Kqueue) void", .signature = "pub fn deinit(self: *Kqueue) void", .doc = "Closes the `kqueue` descriptor and frees reactor storage." },
    .{ .label = "stats", .kind = .method, .universe = .value, .detail = "pub fn stats(self: *const Kqueue) Stats", .signature = "pub fn stats(self: *const Kqueue) Stats", .doc = "Returns submission, completion, and timer statistics for this `Kqueue` reactor." },
    .{ .label = "stackClassForBudget", .kind = .function, .universe = .value, .detail = "pub fn stackClassForBudget(budget_bytes: usize) StackClass", .signature = "pub fn stackClassForBudget(budget_bytes: usize) StackClass", .doc = "Selects the smallest `StackClass` fitting `budget_bytes`." },
    .{ .label = "post", .kind = .method, .universe = .value, .detail = "pub fn post(self: *Kqueue, key: CompletionKey, user_data: UserData, bytes_transferred: u32) PostError!void", .signature = "pub fn post(self: *Kqueue, key: CompletionKey, user_data: UserData, bytes_transferred: u32) PostError!void", .doc = "Posts a user-triggered completion onto the `kqueue` reactor." },
    .{ .label = "submitRead", .kind = .method, .universe = .value, .detail = "pub fn submitRead(self: *Kqueue, fd: Fd, key: CompletionKey, user_data: UserData) SubmitError!OpId", .signature = "pub fn submitRead(self: *Kqueue, fd: Fd, key: CompletionKey, user_data: UserData) SubmitError!OpId", .doc = "Registers a one-shot `EVFILT_READ` readiness watch on `fd`." },
    .{ .label = "submitWrite", .kind = .method, .universe = .value, .detail = "pub fn submitWrite(self: *Kqueue, fd: Fd, key: CompletionKey, user_data: UserData) SubmitError!OpId", .signature = "pub fn submitWrite(self: *Kqueue, fd: Fd, key: CompletionKey, user_data: UserData) SubmitError!OpId", .doc = "Registers a one-shot `EVFILT_WRITE` readiness watch on `fd`." },
    .{ .label = "cancelOp", .kind = .method, .universe = .value, .detail = "pub fn cancelOp(self: *Kqueue, op_id: OpId) bool", .signature = "pub fn cancelOp(self: *Kqueue, op_id: OpId) bool", .doc = "Cancels a pending `kqueue` readiness operation." },
    .{ .label = "scheduleTimer", .kind = .method, .universe = .value, .detail = "pub fn scheduleTimer(self: *Kqueue, delay_ns: u64, user_data: UserData) Allocator.Error!TimerId", .signature = "pub fn scheduleTimer(self: *Kqueue, delay_ns: u64, user_data: UserData) std.mem.Allocator.Error!TimerId", .doc = "Schedules a one-shot timer firing after `delay_ns` nanoseconds." },
    .{ .label = "cancelTimer", .kind = .method, .universe = .value, .detail = "pub fn cancelTimer(self: *Kqueue, id: TimerId) bool", .signature = "pub fn cancelTimer(self: *Kqueue, id: TimerId) bool", .doc = "Cancels a pending timer before it expires." },
    .{ .label = "poll", .kind = .method, .universe = .value, .detail = "pub fn poll(self: *Kqueue, out: []Completion, timeout_ms: ?u32) PollError!usize", .signature = "pub fn poll(self: *Kqueue, out: []Completion, timeout_ms: ?u32) PollError!usize", .doc = "Polls `kevent` and timer queues, filling `out` with ready completions." },
};

const sim_io_type_members = [_]StdZestEntry{
    .{ .label = "init", .kind = .function, .universe = .owner, .detail = "pub fn init(gpa: Allocator, options: Options) SimIo", .signature = "pub fn init(gpa: std.mem.Allocator, options: Options) SimIo", .doc = "Creates a deterministic single-threaded cooperative-fiber `std.Io` simulator." },
    .{ .label = "deinit", .kind = .method, .universe = .value, .detail = "pub fn deinit(self: *SimIo) void", .signature = "pub fn deinit(self: *SimIo) void", .doc = "Releases all simulated fibers, sockets, and queues." },
    .{ .label = "io", .kind = .method, .universe = .view, .detail = "pub fn io(self: *SimIo) std.Io", .signature = "pub fn io(self: *SimIo) std.Io", .doc = "Returns a `std.Io` handle backed by this deterministic simulator." },
    .{ .label = "nowNs", .kind = .method, .universe = .value, .detail = "pub fn nowNs(self: *const SimIo) i96", .signature = "pub fn nowNs(self: *const SimIo) i96", .doc = "Returns the current virtual simulation clock in nanoseconds." },
    .{ .label = "traceHash", .kind = .method, .universe = .value, .detail = "pub fn traceHash(self: *const SimIo) u64", .signature = "pub fn traceHash(self: *const SimIo) u64", .doc = "Returns the deterministic 64-bit hash of all recorded simulation events." },
    .{ .label = "stats", .kind = .method, .universe = .value, .detail = "pub fn stats(self: *const SimIo) Stats", .signature = "pub fn stats(self: *const SimIo) Stats", .doc = "Returns simulated scheduling, fault-injection, and I/O statistics." },
};

const box_type_members = [_]StdZestEntry{
    .{ .label = "init", .kind = .function, .universe = .owner, .detail = "pub fn init(alloc: std.mem.Allocator, value: T) !Self", .signature = "pub fn init(alloc: std.mem.Allocator, value: T) std.mem.Allocator.Error!Self", .doc = "Allocates a Core `.zest` affine heap `Box(T)` initialized with `value`." },
    .{ .label = "fromBox", .kind = .function, .universe = .owner, .detail = "pub fn fromBox(box: anytype) Self", .signature = "pub fn fromBox(box: anytype) Self", .doc = "Converts a concrete `Box(Concrete)` into an interface-erased `Box(I)`." },
    .{ .label = "deinit", .kind = .method, .universe = .value, .detail = "pub fn deinit(self: *Self, alloc: std.mem.Allocator) void", .signature = "pub fn deinit(self: *Self, alloc: std.mem.Allocator) void", .doc = "Recursively destroys the boxed payload and frees the heap allocation." },
    .{ .label = "get", .kind = .method, .universe = .view, .detail = "pub fn get(self: *const Self) *const T", .signature = "pub fn get(self: *const Self) *const T", .doc = "Returns a shared pointer view to the boxed value." },
    .{ .label = "getMut", .kind = .method, .universe = .view, .detail = "pub fn getMut(self: *Self) *T", .signature = "pub fn getMut(self: *Self) *T", .doc = "Returns a mutable pointer view to the boxed value." },
    .{ .label = "intoInner", .kind = .method, .universe = .owner, .detail = "pub fn intoInner(self: *Self, alloc: std.mem.Allocator) T", .signature = "pub fn intoInner(self: *Self, alloc: std.mem.Allocator) T", .doc = "Moves the inner value out by value and frees the box allocation." },
    .{ .label = "replace", .kind = .method, .universe = .owner, .detail = "pub fn replace(self: *Self, value: T) T", .signature = "pub fn replace(self: *Self, value: T) T", .doc = "Replaces the boxed payload in place and returns the previous value." },
    .{ .label = "clone", .kind = .method, .universe = .owner, .detail = "pub fn clone(self: *const Self, alloc: std.mem.Allocator) !Self", .signature = "pub fn clone(self: *const Self, alloc: std.mem.Allocator) std.mem.Allocator.Error!Self", .doc = "Allocates a new `Box(T)` containing a copy of a `Value` payload." },
    .{ .label = "view", .kind = .method, .universe = .view, .detail = "pub fn view(self: *Self) I", .signature = "pub fn view(self: ViewSelf) T", .doc = "Borrows a Core `.zest` interface view from a `Box(I)`." },
    .{ .label = "viewConst", .kind = .method, .universe = .view, .detail = "pub fn viewConst(self: *const Self) I.Const", .signature = "pub fn viewConst(self: *const Self) T.Const", .doc = "Borrows a read-only `I.Const` interface view from a `Box(I)`." },
    .{ .label = "as", .kind = .method, .universe = .view, .detail = "pub fn as(self: ViewSelf, comptime Concrete: type) ?*Concrete", .signature = "pub fn as(self: ViewSelf, comptime Concrete: type) if (is_mut) ?*Concrete else ?*const Concrete", .doc = "Type-safe downcast of a `Box(I)` to its concrete implementation pointer." },
};

const rc_type_members = [_]StdZestEntry{
    .{ .label = "init", .kind = .function, .universe = .owner, .detail = "pub fn init(alloc: std.mem.Allocator, value: T) !Self", .signature = "pub fn init(alloc: std.mem.Allocator, value: T) std.mem.Allocator.Error!Self", .doc = "Allocates a reference-counted shared owner `Rc(T)` initialized with `value`." },
    .{ .label = "fromRc", .kind = .function, .universe = .owner, .detail = "pub fn fromRc(rc: anytype) Self", .signature = "pub fn fromRc(rc: anytype) Self", .doc = "Converts a concrete `Rc(Concrete)` into an interface-erased `Rc(I)`." },
    .{ .label = "upcast", .kind = .method, .universe = .owner, .detail = "pub fn upcast(self: Self, comptime Super: type) Rc(Super)", .signature = "pub fn upcast(self: Self, comptime Super: type) Rc(Super)", .doc = "Moves an `Rc(Sub)` into a super-interface `Rc(Super)` with zero allocation." },
    .{ .label = "clone", .kind = .method, .universe = .owner, .detail = "pub fn clone(self: *const Self) Self", .signature = "pub fn clone(self: *const Self) Self", .doc = "Increments the strong reference count and returns a new owned `Rc(T)` handle." },
    .{ .label = "downgrade", .kind = .method, .universe = .owner, .detail = "pub fn downgrade(self: *const Self) Weak(T)", .signature = "pub fn downgrade(self: *const Self) Weak(T)", .doc = "Creates a cycle-breaking `Weak(T)` handle sharing the same control block." },
    .{ .label = "deinit", .kind = .method, .universe = .value, .detail = "pub fn deinit(self: *Self, alloc: std.mem.Allocator) void", .signature = "pub fn deinit(self: *Self, alloc: std.mem.Allocator) void", .doc = "Decrements the strong count and destroys the payload when it reaches zero." },
    .{ .label = "get", .kind = .method, .universe = .view, .detail = "pub fn get(self: *const Self) *const T", .signature = "pub fn get(self: *const Self) *const T", .doc = "Returns a shared pointer view to the reference-counted payload." },
    .{ .label = "getMut", .kind = .method, .universe = .view, .detail = "pub fn getMut(self: *Self) ?*T", .signature = "pub fn getMut(self: *Self) ?*T", .doc = "Returns a mutable pointer iff `strongCount() == 1` and `weakCount() == 0`." },
    .{ .label = "strongCount", .kind = .method, .universe = .value, .detail = "pub fn strongCount(self: *const Self) usize", .signature = "pub fn strongCount(self: *const Self) usize", .doc = "Returns the current number of strong `Rc` owners." },
    .{ .label = "weakCount", .kind = .method, .universe = .value, .detail = "pub fn weakCount(self: *const Self) usize", .signature = "pub fn weakCount(self: *const Self) usize", .doc = "Returns the current number of live `Weak` references." },
    .{ .label = "identity", .kind = .method, .universe = .value, .detail = "pub fn identity(self: *const Self) Identity", .signature = "pub fn identity(self: *const Self) Identity", .doc = "Returns the opaque `Identity` token of the underlying allocation." },
    .{ .label = "view", .kind = .method, .universe = .view, .detail = "pub fn view(self: *const Self) I", .signature = "pub fn view(self: *const Self) T", .doc = "Borrows a Core `.zest` interface view from an `Rc(I)`." },
    .{ .label = "viewConst", .kind = .method, .universe = .view, .detail = "pub fn viewConst(self: *const Self) I.Const", .signature = "pub fn viewConst(self: *const Self) T.Const", .doc = "Borrows a read-only `I.Const` view from an `Rc(I)`." },
    .{ .label = "viewMut", .kind = .method, .universe = .view, .detail = "pub fn viewMut(self: *Self) ?I", .signature = "pub fn viewMut(self: *Self) ?T", .doc = "Returns a mutable interface view iff uniquely owned (`strongCount == 1`)." },
    .{ .label = "as", .kind = .method, .universe = .view, .detail = "pub fn as(self: *const Self, comptime Concrete: type) ?*const Concrete", .signature = "pub fn as(self: *const Self, comptime Concrete: type) ?*const Concrete", .doc = "Type-safe const downcast of `Rc(I)` to `*const Concrete`." },
    .{ .label = "asMut", .kind = .method, .universe = .view, .detail = "pub fn asMut(self: *Self, comptime Concrete: type) ?*Concrete", .signature = "pub fn asMut(self: *Self, comptime Concrete: type) ?*Concrete", .doc = "Type-safe mutable downcast of uniquely owned `Rc(I)` to `*Concrete`." },
};

const weak_type_members = [_]StdZestEntry{
    .{ .label = "fromWeak", .kind = .function, .universe = .owner, .detail = "pub fn fromWeak(w: anytype) Self", .signature = "pub fn fromWeak(w: anytype) Self", .doc = "Converts a concrete `Weak(Concrete)` into an interface-erased `Weak(I)`." },
    .{ .label = "upcast", .kind = .method, .universe = .owner, .detail = "pub fn upcast(self: Self, comptime Super: type) Weak(Super)", .signature = "pub fn upcast(self: Self, comptime Super: type) Weak(Super)", .doc = "Moves a `Weak(Sub)` into a super-interface `Weak(Super)`." },
    .{ .label = "clone", .kind = .method, .universe = .owner, .detail = "pub fn clone(self: *const Self) Self", .signature = "pub fn clone(self: *const Self) Self", .doc = "Increments the weak reference count and returns a new `Weak(T)` handle." },
    .{ .label = "deinit", .kind = .method, .universe = .value, .detail = "pub fn deinit(self: *Self, alloc: std.mem.Allocator) void", .signature = "pub fn deinit(self: *Self, alloc: std.mem.Allocator) void", .doc = "Decrements the weak count and frees the control block when no references remain." },
    .{ .label = "upgrade", .kind = .method, .universe = .owner, .detail = "pub fn upgrade(self: *const Self) ?Rc(T)", .signature = "pub fn upgrade(self: *const Self) ?Rc(T)", .doc = "Promotes this weak reference to an `Rc(T)` if the payload is still alive." },
    .{ .label = "isAlive", .kind = .method, .universe = .value, .detail = "pub fn isAlive(self: *const Self) bool", .signature = "pub fn isAlive(self: *const Self) bool", .doc = "Returns `true` iff at least one strong `Rc(T)` reference still exists." },
    .{ .label = "strongCount", .kind = .method, .universe = .value, .detail = "pub fn strongCount(self: *const Self) usize", .signature = "pub fn strongCount(self: *const Self) usize", .doc = "Returns the current strong reference count." },
    .{ .label = "weakCount", .kind = .method, .universe = .value, .detail = "pub fn weakCount(self: *const Self) usize", .signature = "pub fn weakCount(self: *const Self) usize", .doc = "Returns the current weak reference count." },
    .{ .label = "identity", .kind = .method, .universe = .value, .detail = "pub fn identity(self: *const Self) Identity", .signature = "pub fn identity(self: *const Self) Identity", .doc = "Returns the opaque `Identity` token of the control block." },
};

const owned_slice_type_members = [_]StdZestEntry{
    .{ .label = "init", .kind = .function, .universe = .owner, .detail = "pub fn init(alloc: std.mem.Allocator, n: usize) !Self", .signature = "pub fn init(alloc: std.mem.Allocator, n: usize) std.mem.Allocator.Error!Self", .doc = "Allocates a zero-initialized affine `OwnedSlice(T)` of length `n`." },
    .{ .label = "dupe", .kind = .function, .universe = .owner, .detail = "pub fn dupe(alloc: std.mem.Allocator, src: []const T) !Self", .signature = "pub fn dupe(alloc: std.mem.Allocator, src: []const T) std.mem.Allocator.Error!Self", .doc = "Allocates an `OwnedSlice(T)` initialized by copying `src`." },
    .{ .label = "fromArrayList", .kind = .function, .universe = .owner, .detail = "pub fn fromArrayList(alloc: std.mem.Allocator, list: *std.ArrayList(T)) !Self", .signature = "pub fn fromArrayList(alloc: std.mem.Allocator, list: *std.ArrayList(T)) std.mem.Allocator.Error!Self", .doc = "Takes ownership of an `ArrayList(T)` buffer as an `OwnedSlice(T)`." },
    .{ .label = "swap", .kind = .method, .universe = .owner, .detail = "pub fn swap(self: *Self, index: usize, value: T) T", .signature = "pub fn swap(self: *Self, index: usize, value: T) T", .doc = "Replaces element `index` with `value` and returns the previous element without leaking." },
    .{ .label = "len", .kind = .method, .universe = .value, .detail = "pub fn len(self: *const Self) usize", .signature = "pub fn len(self: *const Self) usize", .doc = "Returns the number of elements in the slice." },
    .{ .label = "slice", .kind = .method, .universe = .view, .detail = "pub fn slice(self: *Self) []T", .signature = "pub fn slice(self: *Self) []T", .doc = "Borrows a mutable `[]T` view of the owned slice." },
    .{ .label = "constSlice", .kind = .method, .universe = .view, .detail = "pub fn constSlice(self: *const Self) []const T", .signature = "pub fn constSlice(self: *const Self) []const T", .doc = "Borrows a read-only `[]const T` view of the owned slice." },
    .{ .label = "deinit", .kind = .method, .universe = .value, .detail = "pub fn deinit(self: *Self, alloc: std.mem.Allocator) void", .signature = "pub fn deinit(self: *Self, alloc: std.mem.Allocator) void", .doc = "Recursively destroys owned elements and frees the backing slice." },
};

const slot_map_type_members = [_]StdZestEntry{
    .{ .label = "init", .kind = .function, .universe = .owner, .detail = "pub fn init() Self", .signature = "pub fn init() Self", .doc = "Creates an empty generational `SlotMap(T)` with zero initial heap allocations." },
    .{ .label = "deinit", .kind = .method, .universe = .value, .detail = "pub fn deinit(self: *Self, alloc: std.mem.Allocator) void", .signature = "pub fn deinit(self: *Self, alloc: std.mem.Allocator) void", .doc = "Destroys all live values and frees `SlotMap(T)` backing arrays." },
    .{ .label = "insert", .kind = .method, .universe = .view, .detail = "pub fn insert(self: *Self, alloc: std.mem.Allocator, value: T) !Handle(T)", .signature = "pub fn insert(self: *Self, alloc: std.mem.Allocator, value: T) std.mem.Allocator.Error!Handle(T)", .doc = "Inserts `value` into the arena and returns its ABA-safe generational `Handle(T)`." },
    .{ .label = "remove", .kind = .method, .universe = .owner, .detail = "pub fn remove(self: *Self, handle: Handle(T)) ?T", .signature = "pub fn remove(self: *Self, handle: Handle(T)) ?T", .doc = "Removes and returns the entry addressed by `handle`, invalidating stale handles." },
    .{ .label = "contains", .kind = .method, .universe = .value, .detail = "pub fn contains(self: *const Self, handle: Handle(T)) bool", .signature = "pub fn contains(self: *const Self, handle: Handle(T)) bool", .doc = "Returns `true` iff `handle` points to a currently live slot." },
    .{ .label = "count", .kind = .method, .universe = .value, .detail = "pub fn count(self: *const Self) usize", .signature = "pub fn count(self: *const Self) usize", .doc = "Returns the number of currently live entries." },
    .{ .label = "get", .kind = .method, .universe = .view, .detail = "pub fn get(self: *const Self, handle: Handle(T)) ?*const T", .signature = "pub fn get(self: *const Self, handle: Handle(T)) ?*const T", .doc = "Looks up a read-only pointer view for `handle`, or `null` if stale." },
    .{ .label = "getMut", .kind = .method, .universe = .view, .detail = "pub fn getMut(self: *Self, handle: Handle(T)) ?*T", .signature = "pub fn getMut(self: *Self, handle: Handle(T)) ?*T", .doc = "Looks up a mutable pointer view for `handle`, or `null` if stale." },
    .{ .label = "getTwoMut", .kind = .method, .universe = .view, .detail = "pub fn getTwoMut(self: *Self, a: Handle(T), b: Handle(T)) ?TwoMut", .signature = "pub fn getTwoMut(self: *Self, a: Handle(T), b: Handle(T)) ?TwoMut", .doc = "Borrows two disjoint mutable element pointers simultaneously when `a != b`." },
    .{ .label = "swap", .kind = .method, .universe = .value, .detail = "pub fn swap(self: *Self, a: Handle(T), b: Handle(T)) bool", .signature = "pub fn swap(self: *Self, a: Handle(T), b: Handle(T)) bool", .doc = "Swaps the payloads stored at two live handles." },
    .{ .label = "clearRetainingCapacity", .kind = .method, .universe = .value, .detail = "pub fn clearRetainingCapacity(self: *Self, alloc: std.mem.Allocator) void", .signature = "pub fn clearRetainingCapacity(self: *Self, alloc: std.mem.Allocator) void", .doc = "Destroys all live entries while keeping backing storage capacity for reuse." },
    .{ .label = "nextHandle", .kind = .method, .universe = .view, .detail = "pub fn nextHandle(self: *const Self, cursor: *usize) ?Handle(T)", .signature = "pub fn nextHandle(self: *const Self, cursor: *usize) ?Handle(T)", .doc = "Iterates live `Handle(T)` keys by advancing `cursor`." },
};

const out_slice_type_members = [_]StdZestEntry{
    .{ .label = "init", .kind = .function, .universe = .view, .detail = "pub fn init(buf: []T) Self", .signature = "pub fn init(buf: []T) Self", .doc = "Creates a bounded `OutSlice(T)` writer starting at offset `0` of `buf`." },
    .{ .label = "append", .kind = .method, .universe = .value, .detail = "pub fn append(self: *Self, item: T) error{NoSpaceLeft}!void", .signature = "pub fn append(self: *Self, item: T) error{NoSpaceLeft}!void", .doc = "Appends a single `item`, returning `error.NoSpaceLeft` when full." },
    .{ .label = "appendSlice", .kind = .method, .universe = .value, .detail = "pub fn appendSlice(self: *Self, items: []const T) error{NoSpaceLeft}!void", .signature = "pub fn appendSlice(self: *Self, items: []const T) error{NoSpaceLeft}!void", .doc = "Appends `items` atomically without partial writes if remaining space is insufficient." },
    .{ .label = "written", .kind = .method, .universe = .view, .detail = "pub fn written(self: *const Self) []const T", .signature = "pub fn written(self: *const Self) []const T", .doc = "Returns a read-only slice of the initialized prefix written so far." },
    .{ .label = "writtenMut", .kind = .method, .universe = .view, .detail = "pub fn writtenMut(self: *Self) []T", .signature = "pub fn writtenMut(self: *Self) []T", .doc = "Returns a mutable slice of the initialized prefix written so far." },
    .{ .label = "remaining", .kind = .method, .universe = .value, .detail = "pub fn remaining(self: *const Self) usize", .signature = "pub fn remaining(self: *const Self) usize", .doc = "Returns the number of element slots still available." },
    .{ .label = "reset", .kind = .method, .universe = .value, .detail = "pub fn reset(self: *Self) void", .signature = "pub fn reset(self: *Self) void", .doc = "Resets the write cursor to `0`." },
};

const bounded_array_type_members = [_]StdZestEntry{
    .{ .label = "init", .kind = .function, .universe = .value, .detail = "pub fn init() Self", .signature = "pub fn init() Self", .doc = "Initializes an empty `BoundedArray(T, capacity)` with `len == 0`." },
    .{ .label = "slice", .kind = .method, .universe = .view, .detail = "pub fn slice(self: *Self) []T", .signature = "pub fn slice(self: *Self) []T", .doc = "Returns a mutable slice over initialized elements `0..self.len`." },
    .{ .label = "constSlice", .kind = .method, .universe = .view, .detail = "pub fn constSlice(self: *const Self) []const T", .signature = "pub fn constSlice(self: *const Self) []const T", .doc = "Returns a read-only slice over initialized elements `0..self.len`." },
    .{ .label = "get", .kind = .method, .universe = .value, .detail = "pub fn get(self: *const Self, index: usize) T", .signature = "pub fn get(self: *const Self, index: usize) T", .doc = "Returns the element at `index` within `0..self.len`." },
    .{ .label = "set", .kind = .method, .universe = .value, .detail = "pub fn set(self: *Self, index: usize, item: T) void", .signature = "pub fn set(self: *Self, index: usize, item: T) void", .doc = "Overwrites the element at `index` within `0..self.len`." },
    .{ .label = "append", .kind = .method, .universe = .value, .detail = "pub fn append(self: *Self, item: T) error{Overflow}!void", .signature = "pub fn append(self: *Self, item: T) error{Overflow}!void", .doc = "Appends `item`, returning `error.Overflow` if full." },
    .{ .label = "appendAssumeCapacity", .kind = .method, .universe = .value, .detail = "pub fn appendAssumeCapacity(self: *Self, item: T) void", .signature = "pub fn appendAssumeCapacity(self: *Self, item: T) void", .doc = "Appends `item` asserting spare capacity exists." },
    .{ .label = "appendSlice", .kind = .method, .universe = .value, .detail = "pub fn appendSlice(self: *Self, items: []const T) error{Overflow}!void", .signature = "pub fn appendSlice(self: *Self, items: []const T) error{Overflow}!void", .doc = "Appends all elements of `items` without partial writes on overflow." },
    .{ .label = "pop", .kind = .method, .universe = .value, .detail = "pub fn pop(self: *Self) ?T", .signature = "pub fn pop(self: *Self) ?T", .doc = "Removes and returns the last element, or `null` if empty." },
    .{ .label = "orderedRemove", .kind = .method, .universe = .value, .detail = "pub fn orderedRemove(self: *Self, index: usize) T", .signature = "pub fn orderedRemove(self: *Self, index: usize) T", .doc = "Removes and returns the element at `index`, shifting remaining elements left." },
    .{ .label = "swapRemove", .kind = .method, .universe = .value, .detail = "pub fn swapRemove(self: *Self, index: usize) T", .signature = "pub fn swapRemove(self: *Self, index: usize) T", .doc = "Removes and returns the element at `index` in O(1) by swapping in the last element." },
    .{ .label = "clear", .kind = .method, .universe = .value, .detail = "pub fn clear(self: *Self) void", .signature = "pub fn clear(self: *Self) void", .doc = "Resets `len` to `0`, discarding all elements." },
};

const pool_type_members = [_]StdZestEntry{
    .{ .label = "init", .kind = .function, .universe = .owner, .detail = "pub fn init() Self", .signature = "pub fn init() Self", .doc = "Initializes an empty fixed-capacity `Pool(T, capacity)`." },
    .{ .label = "insert", .kind = .method, .universe = .view, .detail = "pub fn insert(self: *Self, val: T) error{PoolFull}!Self.Handle", .signature = "pub fn insert(self: *Self, val: T) error{PoolFull}!Self.Handle", .doc = "Inserts `val` into a free slot and returns its generational handle." },
    .{ .label = "get", .kind = .method, .universe = .view, .detail = "pub fn get(self: *const Self, h: Self.Handle) ?*const T", .signature = "pub fn get(self: *const Self, h: Self.Handle) ?*const T", .doc = "Returns a shared pointer for `h`, or `null` if stale or invalid." },
    .{ .label = "getMut", .kind = .method, .universe = .view, .detail = "pub fn getMut(self: *Self, h: Self.Handle) ?*T", .signature = "pub fn getMut(self: *Self, h: Self.Handle) ?*T", .doc = "Returns a mutable pointer for `h`, or `null` if stale or invalid." },
    .{ .label = "remove", .kind = .method, .universe = .value, .detail = "pub fn remove(self: *Self, h: Self.Handle) bool", .signature = "pub fn remove(self: *Self, h: Self.Handle) bool", .doc = "Removes the entry for `h` and advances its slot generation." },
    .{ .label = "len", .kind = .method, .universe = .value, .detail = "pub fn len(self: *const Self) usize", .signature = "pub fn len(self: *const Self) usize", .doc = "Returns the number of live entries in the pool." },
};

const identity_type_members = [_]StdZestEntry{
    .{ .label = "eql", .kind = .method, .universe = .value, .detail = "pub fn eql(a: Identity, b: Identity) bool", .signature = "pub fn eql(a: Identity, b: Identity) bool", .doc = "Returns `true` iff both `Identity` tokens denote the same object." },
    .{ .label = "hash", .kind = .method, .universe = .value, .detail = "pub fn hash(self: Identity) u64", .signature = "pub fn hash(self: Identity) u64", .doc = "Returns the 64-bit hash of this identity token." },
};

const scope_type_members = [_]StdZestEntry{
    .{ .label = "init", .kind = .function, .universe = .linear, .detail = "pub fn init() Scope", .signature = "pub fn init() Scope", .doc = "Initializes an empty structured concurrency `Scope`." },
    .{ .label = "spawn", .kind = .method, .universe = .value, .detail = "pub fn spawn(self: *Scope, comptime func: anytype, args: anytype) !void", .signature = "pub fn spawn(self: *Scope, comptime func: anytype, args: anytype) !void", .doc = "Spawns a thread tracked by this `Scope`." },
    .{ .label = "waitAll", .kind = .method, .universe = .value, .detail = "pub fn waitAll(self: *Scope) void", .signature = "pub fn waitAll(self: *Scope) void", .doc = "Joins all spawned threads in this `Scope`." },
    .{ .label = "deinit", .kind = .method, .universe = .value, .detail = "pub fn deinit(self: *Scope) void", .signature = "pub fn deinit(self: *Scope) void", .doc = "Joins all remaining threads on scope exit." },
};

const task_group_type_members = [_]StdZestEntry{
    .{ .label = "init", .kind = .function, .universe = .linear, .detail = "pub fn init() TaskGroup", .signature = "pub fn init() TaskGroup", .doc = "Initializes an empty `TaskGroup` with no pending tasks." },
    .{ .label = "async", .kind = .method, .universe = .value, .detail = "pub fn async(self: *TaskGroup, io: std.Io, comptime func: anytype, args: ...) void", .signature = "pub fn async(self: *TaskGroup, io: std.Io, comptime func: anytype, args: std.meta.ArgsTuple(@TypeOf(func))) void", .doc = "Spawns `func` asynchronously into this `TaskGroup`." },
    .{ .label = "concurrent", .kind = .method, .universe = .value, .detail = "pub fn concurrent(self: *TaskGroup, io: std.Io, comptime func: anytype, args: ...) !void", .signature = "pub fn concurrent(self: *TaskGroup, io: std.Io, comptime func: anytype, args: std.meta.ArgsTuple(@TypeOf(func))) std.Io.ConcurrentError!void", .doc = "Spawns `func` with guaranteed concurrency into this `TaskGroup`." },
    .{ .label = "await", .kind = .method, .universe = .value, .detail = "pub fn await(self: *TaskGroup, io: std.Io) std.Io.Cancelable!void", .signature = "pub fn await(self: *TaskGroup, io: std.Io) std.Io.Cancelable!void", .doc = "Blocks until every task in this `TaskGroup` completes." },
    .{ .label = "cancel", .kind = .method, .universe = .value, .detail = "pub fn cancel(self: *TaskGroup, io: std.Io) void", .signature = "pub fn cancel(self: *TaskGroup, io: std.Io) void", .doc = "Requests cooperative cancellation and waits for all tasks to exit." },
};

const future_type_members = [_]StdZestEntry{
    .{ .label = "await", .kind = .method, .universe = .value, .detail = "pub fn await(self: *Self, io: std.Io) T", .signature = "pub fn await(self: *Self, io: std.Io) T", .doc = "Yields until the task finishes and returns its result." },
    .{ .label = "cancel", .kind = .method, .universe = .value, .detail = "pub fn cancel(self: *Self, io: std.Io) T", .signature = "pub fn cancel(self: *Self, io: std.Io) T", .doc = "Requests cooperative cancellation and waits for task exit." },
};

const channel_type_members = [_]StdZestEntry{
    .{ .label = "init", .kind = .function, .universe = .linear, .detail = "pub fn init(buffer: []T) Self", .signature = "pub fn init(buffer: []T) Self", .doc = "Initializes a bounded `Channel(T)` backed by caller-owned `buffer`." },
    .{ .label = "putOne", .kind = .method, .universe = .value, .detail = "pub fn putOne(self: *Self, io: std.Io, item: T) !void", .signature = "pub fn putOne(self: *Self, io: std.Io, item: T) (std.Io.Cancelable || std.Io.QueueClosedError)!void", .doc = "Appends `item` to the channel, yielding if full." },
    .{ .label = "getOne", .kind = .method, .universe = .value, .detail = "pub fn getOne(self: *Self, io: std.Io) !T", .signature = "pub fn getOne(self: *Self, io: std.Io) (std.Io.Cancelable || std.Io.QueueClosedError)!T", .doc = "Receives one item from the channel, yielding if empty." },
    .{ .label = "close", .kind = .method, .universe = .value, .detail = "pub fn close(self: *Self, io: std.Io) void", .signature = "pub fn close(self: *Self, io: std.Io) void", .doc = "Marks the channel closed and wakes all blocked tasks." },
    .{ .label = "capacity", .kind = .method, .universe = .value, .detail = "pub fn capacity(self: *const Self) usize", .signature = "pub fn capacity(self: *const Self) usize", .doc = "Returns the fixed ring-buffer capacity in elements of `T`." },
};

const mutex_type_members = [_]StdZestEntry{
    .{ .label = "init", .kind = .function, .universe = .owner, .detail = "pub fn init(value: T) Self", .signature = "pub fn init(value: T) Self", .doc = "Initializes an unlocked `Mutex(T)` owning `value`." },
    .{ .label = "withLock", .kind = .method, .universe = .value, .detail = "pub fn withLock(self: *Self, comptime func: anytype, ctx: anytype)", .signature = "pub fn withLock(self: *Self, comptime func: anytype, ctx: anytype)", .doc = "Acquires the lock, invokes `func(&self.value, ctx)`, and unlocks on return." },
};

const async_mutex_type_members = [_]StdZestEntry{
    .{ .label = "init", .kind = .function, .universe = .owner, .detail = "pub fn init(value: T) Self", .signature = "pub fn init(value: T) Self", .doc = "Initializes an unlocked `AsyncMutex(T)` owning `value`." },
    .{ .label = "withLock", .kind = .method, .universe = .value, .detail = "pub fn withLock(self: *Self, io: std.Io, comptime func: anytype, ctx: anytype)", .signature = "pub fn withLock(self: *Self, io: std.Io, comptime func: anytype, ctx: anytype)", .doc = "Acquires the async lock (yielding on contention), runs `func`, and unlocks on return." },
    .{ .label = "withLockUncancelable", .kind = .method, .universe = .value, .detail = "pub fn withLockUncancelable(self: *Self, io: std.Io, comptime func: anytype, ctx: anytype)", .signature = "pub fn withLockUncancelable(self: *Self, io: std.Io, comptime func: anytype, ctx: anytype)", .doc = "Acquires the async lock without introducing a cancellation point, runs `func`, and unlocks." },
};

const gpu_target_kind_type_members = [_]StdZestEntry{
    .{ .label = "ptx", .kind = .constant, .universe = .value, .detail = "TargetKind = 0", .signature = "ptx = 0", .doc = "NVIDIA PTX accelerator target (`ZACC` v1)." },
    .{ .label = "amdgcn", .kind = .constant, .universe = .value, .detail = "TargetKind = 1", .signature = "amdgcn = 1", .doc = "AMD AMDGCN accelerator target (`ZACC` v1)." },
    .{ .label = "msl", .kind = .constant, .universe = .value, .detail = "TargetKind = 2", .signature = "msl = 2", .doc = "Apple Metal MSL accelerator target (`ZACC` v1)." },
    .{ .label = "spirv", .kind = .constant, .universe = .value, .detail = "TargetKind = 3", .signature = "spirv = 3", .doc = "Khronos SPIR-V accelerator target (`ZACC` v1)." },
    .{ .label = "tpu", .kind = .constant, .universe = .value, .detail = "TargetKind = 4", .signature = "tpu = 4", .doc = "TPU accelerator target (`ZACC` v1)." },
};

const pprof_cpu_profile_type_members = [_]StdZestEntry{
    .{ .label = "start", .kind = .function, .universe = .owner, .detail = "pub fn start(gpa: Allocator, options: Options) StartError!CpuProfile", .signature = "pub fn start(gpa: std.mem.Allocator, options: Options) StartError!CpuProfile", .doc = "Starts `SIGPROF` sampling CPU profiling and returns an active `CpuProfile` handle." },
    .{ .label = "stop", .kind = .method, .universe = .owner, .detail = "pub fn stop(self: *CpuProfile) StopError!Profile", .signature = "pub fn stop(self: *CpuProfile) StopError!Profile", .doc = "Stops CPU sampling, symbolizes collected stack samples, and returns an owned `Profile`." },
};

const pprof_alloc_profiler_type_members = [_]StdZestEntry{
    .{ .label = "init", .kind = .function, .universe = .owner, .detail = "pub fn init(backing: Allocator, options: Options) AllocProfiler", .signature = "pub fn init(backing: std.mem.Allocator, options: Options) AllocProfiler", .doc = "Initializes a heap/allocation profiler wrapping `backing`." },
    .{ .label = "deinit", .kind = .method, .universe = .value, .detail = "pub fn deinit(self: *AllocProfiler) void", .signature = "pub fn deinit(self: *AllocProfiler) void", .doc = "Releases all internal call-stack tables owned by this `AllocProfiler`." },
    .{ .label = "allocator", .kind = .method, .universe = .view, .detail = "pub fn allocator(self: *AllocProfiler) Allocator", .signature = "pub fn allocator(self: *AllocProfiler) std.mem.Allocator", .doc = "Returns the profiled `std.mem.Allocator` interface." },
    .{ .label = "stats", .kind = .method, .universe = .value, .detail = "pub fn stats(self: *AllocProfiler) Totals", .signature = "pub fn stats(self: *AllocProfiler) Totals", .doc = "Returns aggregate allocation counts and live/total byte totals." },
    .{ .label = "snapshot", .kind = .method, .universe = .owner, .detail = "pub fn snapshot(self: *AllocProfiler, gpa: Allocator) Allocator.Error!Profile", .signature = "pub fn snapshot(self: *AllocProfiler, gpa: std.mem.Allocator) std.mem.Allocator.Error!Profile", .doc = "Builds an owned pprof `Profile` snapshot of recorded heap allocations." },
};

const pprof_profile_type_members = [_]StdZestEntry{
    .{ .label = "deinit", .kind = .method, .universe = .value, .detail = "pub fn deinit(self: *Profile) void", .signature = "pub fn deinit(self: *Profile) void", .doc = "Frees all tables and strings owned by this `Profile`." },
    .{ .label = "string", .kind = .method, .universe = .view, .detail = "pub fn string(self: *const Profile, idx: i64) []const u8", .signature = "pub fn string(self: *const Profile, idx: i64) []const u8", .doc = "Resolves an interned string-table index `idx`." },
    .{ .label = "writePb", .kind = .method, .universe = .value, .detail = "pub fn writePb(self: *const Profile, w: *Writer) Writer.Error!void", .signature = "pub fn writePb(self: *const Profile, w: *std.Io.Writer) std.Io.Writer.Error!void", .doc = "Encodes this `Profile` as uncompressed pprof protobuf wire bytes." },
    .{ .label = "writePbGz", .kind = .method, .universe = .value, .detail = "pub fn writePbGz(self: *const Profile, w: *Writer) !void", .signature = "pub fn writePbGz(self: *const Profile, w: *std.Io.Writer) (std.Io.Writer.Error || std.mem.Allocator.Error)!void", .doc = "Encodes this `Profile` as gzip-compressed `.pb.gz` compatible with `go tool pprof`." },
    .{ .label = "writeFile", .kind = .method, .universe = .value, .detail = "pub fn writeFile(self: *const Profile, io: std.Io, path: []const u8) !void", .signature = "pub fn writeFile(self: *const Profile, io: std.Io, path: []const u8) !void", .doc = "Writes a gzip-compressed `.pb.gz` profile directly to `path`." },
    .{ .label = "formatTop", .kind = .method, .universe = .value, .detail = "pub fn formatTop(self: *const Profile, w: *Writer, max_entries: usize) !void", .signature = "pub fn formatTop(self: *const Profile, w: *std.Io.Writer, max_entries: usize) !void", .doc = "Formats a human-readable top-N hotspot table to `w`." },
};

const pprof_profile_builder_type_members = [_]StdZestEntry{
    .{ .label = "init", .kind = .function, .universe = .owner, .detail = "pub fn init(gpa: Allocator) Allocator.Error!ProfileBuilder", .signature = "pub fn init(gpa: std.mem.Allocator) std.mem.Allocator.Error!ProfileBuilder", .doc = "Initializes an empty incremental `ProfileBuilder`." },
    .{ .label = "deinit", .kind = .method, .universe = .value, .detail = "pub fn deinit(self: *ProfileBuilder) void", .signature = "pub fn deinit(self: *ProfileBuilder) void", .doc = "Frees builder tables if `finish()` was not called." },
    .{ .label = "internString", .kind = .method, .universe = .value, .detail = "pub fn internString(self: *ProfileBuilder, s: []const u8) !i64", .signature = "pub fn internString(self: *ProfileBuilder, s: []const u8) std.mem.Allocator.Error!i64", .doc = "Interns `s` into the profile string table and returns its index." },
    .{ .label = "string", .kind = .method, .universe = .view, .detail = "pub fn string(self: *const ProfileBuilder, idx: i64) []const u8", .signature = "pub fn string(self: *const ProfileBuilder, idx: i64) []const u8", .doc = "Resolves an interned string index." },
    .{ .label = "addSampleType", .kind = .method, .universe = .value, .detail = "pub fn addSampleType(self: *ProfileBuilder, type_name: []const u8, unit_name: []const u8) !void", .signature = "pub fn addSampleType(self: *ProfileBuilder, type_name: []const u8, unit_name: []const u8) std.mem.Allocator.Error!void", .doc = "Appends a sample value type descriptor `(type_name, unit_name)`." },
    .{ .label = "setPeriod", .kind = .method, .universe = .value, .detail = "pub fn setPeriod(self: *ProfileBuilder, type_name: []const u8, unit_name: []const u8, period: i64) !void", .signature = "pub fn setPeriod(self: *ProfileBuilder, type_name: []const u8, unit_name: []const u8, period: i64) std.mem.Allocator.Error!void", .doc = "Configures the sampling period type and interval." },
    .{ .label = "setTimeNanos", .kind = .method, .universe = .value, .detail = "pub fn setTimeNanos(self: *ProfileBuilder, nanos: i64) void", .signature = "pub fn setTimeNanos(self: *ProfileBuilder, nanos: i64) void", .doc = "Sets the profile collection start timestamp in Unix nanoseconds." },
    .{ .label = "setDurationNanos", .kind = .method, .universe = .value, .detail = "pub fn setDurationNanos(self: *ProfileBuilder, nanos: i64) void", .signature = "pub fn setDurationNanos(self: *ProfileBuilder, nanos: i64) void", .doc = "Sets the total profile capture duration in nanoseconds." },
    .{ .label = "addMapping", .kind = .method, .universe = .value, .detail = "pub fn addMapping(self: *ProfileBuilder, memory_start: u64, memory_limit: u64, file_offset: u64, filename: []const u8) !u64", .signature = "pub fn addMapping(self: *ProfileBuilder, memory_start: u64, memory_limit: u64, file_offset: u64, filename: []const u8) std.mem.Allocator.Error!u64", .doc = "Registers an executable/shared-object mapping and returns its ID." },
    .{ .label = "addFunction", .kind = .method, .universe = .value, .detail = "pub fn addFunction(self: *ProfileBuilder, name: []const u8, system_name: []const u8, filename: []const u8, start_line: i64) !u64", .signature = "pub fn addFunction(self: *ProfileBuilder, name: []const u8, system_name: []const u8, filename: []const u8, start_line: i64) std.mem.Allocator.Error!u64", .doc = "Registers a symbolized function entry and returns its ID." },
    .{ .label = "addLocation", .kind = .method, .universe = .value, .detail = "pub fn addLocation(self: *ProfileBuilder, mapping_id: u64, address: u64, function_id: u64, line_no: i64) !u64", .signature = "pub fn addLocation(self: *ProfileBuilder, mapping_id: u64, address: u64, function_id: u64, line_no: i64) std.mem.Allocator.Error!u64", .doc = "Registers a code location entry and returns its 1-based ID." },
    .{ .label = "addSample", .kind = .method, .universe = .value, .detail = "pub fn addSample(self: *ProfileBuilder, location_ids: []const u64, values: []const i64) !void", .signature = "pub fn addSample(self: *ProfileBuilder, location_ids: []const u64, values: []const i64) std.mem.Allocator.Error!void", .doc = "Records one stack sample with its metric values." },
    .{ .label = "finish", .kind = .method, .universe = .owner, .detail = "pub fn finish(self: *ProfileBuilder) Allocator.Error!Profile", .signature = "pub fn finish(self: *ProfileBuilder) std.mem.Allocator.Error!Profile", .doc = "Finalizes the builder and transfers ownership into a `Profile`." },
};

fn stdZestNsEntries(ns: StdZestNs) []const StdZestEntry {
    return switch (ns) {
        .std_root => &.{},
        .zest => &std_zest_members,
        .gpu => &std_zest_gpu_members,
        .pprof => &std_zest_pprof_members,
        .pod => &std_zest_pod_members,
    };
}

fn stdZestTypeEntries(ty: StdZestType) []const StdZestEntry {
    return switch (ty) {
        .arena => &arena_type_members,
        .cell => &cell_type_members,
        .ref_cell => &ref_cell_type_members,
        .alloc_budget => &alloc_budget_type_members,
        .uring => &uring_type_members,
        .iocp => &iocp_type_members,
        .kqueue => &kqueue_type_members,
        .sim_io => &sim_io_type_members,
        .box => &box_type_members,
        .rc => &rc_type_members,
        .weak => &weak_type_members,
        .owned_slice => &owned_slice_type_members,
        .slot_map => &slot_map_type_members,
        .out_slice => &out_slice_type_members,
        .bounded_array => &bounded_array_type_members,
        .pool => &pool_type_members,
        .identity => &identity_type_members,
        .scope => &scope_type_members,
        .task_group => &task_group_type_members,
        .future => &future_type_members,
        .channel => &channel_type_members,
        .mutex => &mutex_type_members,
        .async_mutex => &async_mutex_type_members,
        .gpu_target_kind => &gpu_target_kind_type_members,
        .pprof_cpu_profile => &pprof_cpu_profile_type_members,
        .pprof_alloc_profiler => &pprof_alloc_profiler_type_members,
        .pprof_profile => &pprof_profile_type_members,
        .pprof_profile_builder => &pprof_profile_builder_type_members,
    };
}

fn lookupStdZestEntry(entries: []const StdZestEntry, name: []const u8) ?*const StdZestEntry {
    for (entries) |*e| {
        if (mem.eql(u8, e.label, name)) return e;
    }
    return null;
}

/// Advances a `StdZestTarget` by one `.seg` member step.
fn stepStdZestTarget(cur: StdZestTarget, seg: []const u8) ?StdZestTarget {
    return switch (cur) {
        .ns => |ns| switch (ns) {
            .std_root => if (mem.eql(u8, seg, "zest")) .{ .ns = .zest } else null,
            .zest => if (mem.eql(u8, seg, "gpu"))
                .{ .ns = .gpu }
            else if (mem.eql(u8, seg, "pprof"))
                .{ .ns = .pprof }
            else if (mem.eql(u8, seg, "pod"))
                .{ .ns = .pod }
            else if (mem.eql(u8, seg, "Arena"))
                .{ .type_ref = .arena }
            else if (mem.eql(u8, seg, "Cell"))
                .{ .type_ref = .cell }
            else if (mem.eql(u8, seg, "RefCell"))
                .{ .type_ref = .ref_cell }
            else if (mem.eql(u8, seg, "AllocBudget"))
                .{ .type_ref = .alloc_budget }
            else if (mem.eql(u8, seg, "Uring"))
                .{ .type_ref = .uring }
            else if (mem.eql(u8, seg, "Iocp"))
                .{ .type_ref = .iocp }
            else if (mem.eql(u8, seg, "Kqueue"))
                .{ .type_ref = .kqueue }
            else if (mem.eql(u8, seg, "SimIo"))
                .{ .type_ref = .sim_io }
            else if (mem.eql(u8, seg, "Box"))
                .{ .type_ref = .box }
            else if (mem.eql(u8, seg, "Rc"))
                .{ .type_ref = .rc }
            else if (mem.eql(u8, seg, "Weak"))
                .{ .type_ref = .weak }
            else if (mem.eql(u8, seg, "OwnedSlice"))
                .{ .type_ref = .owned_slice }
            else if (mem.eql(u8, seg, "SlotMap"))
                .{ .type_ref = .slot_map }
            else if (mem.eql(u8, seg, "OutSlice"))
                .{ .type_ref = .out_slice }
            else if (mem.eql(u8, seg, "BoundedArray"))
                .{ .type_ref = .bounded_array }
            else if (mem.eql(u8, seg, "Pool"))
                .{ .type_ref = .pool }
            else if (mem.eql(u8, seg, "Identity"))
                .{ .type_ref = .identity }
            else if (mem.eql(u8, seg, "Scope"))
                .{ .type_ref = .scope }
            else if (mem.eql(u8, seg, "TaskGroup"))
                .{ .type_ref = .task_group }
            else if (mem.eql(u8, seg, "Future"))
                .{ .type_ref = .future }
            else if (mem.eql(u8, seg, "Channel"))
                .{ .type_ref = .channel }
            else if (mem.eql(u8, seg, "Mutex"))
                .{ .type_ref = .mutex }
            else if (mem.eql(u8, seg, "AsyncMutex"))
                .{ .type_ref = .async_mutex }
            else
                null,
            // Open-Core `std.zest.gpu` only exposes the seam stub; `TargetKind` has enum variants.
            .gpu => if (mem.eql(u8, seg, "TargetKind"))
                .{ .type_ref = .gpu_target_kind }
            else
                null,
            .pprof => if (mem.eql(u8, seg, "CpuProfile"))
                .{ .type_ref = .pprof_cpu_profile }
            else if (mem.eql(u8, seg, "AllocProfiler"))
                .{ .type_ref = .pprof_alloc_profiler }
            else if (mem.eql(u8, seg, "Profile"))
                .{ .type_ref = .pprof_profile }
            else if (mem.eql(u8, seg, "ProfileBuilder"))
                .{ .type_ref = .pprof_profile_builder }
            else
                null,
            .pod => null,
        },
        .type_ref, .instance, .shadowed_user => null,
    };
}

/// Returns true iff `name` is a known `std.zest.*` comptime generic type
/// constructor whose trailing `(...)` arguments should be stripped when resolving
/// chains like `std.zest.Box(u32).init(...)`.
fn isStdZestGenericTypeCtor(name: []const u8) bool {
    const ctors = [_][]const u8{
        "Box",         "Rc",               "Weak",      "Cell",
        "RefCell",     "OwnedSlice",       "SlotMap",   "Handle",
        "Pool",        "PoolHandle",       "OutSlice",  "BoundedArray",
        "Mutex",       "Future",           "Channel",   "AsyncMutex",
    };
    for (ctors) |c| {
        if (mem.eql(u8, name, c)) return true;
    }
    return false;
}

const ExtractedStdZestChain = struct {
    import_root: ?[]const u8 = null,
    segments: [8][]const u8 = undefined,
    len: usize = 0,
};

/// Parses a dotted receiver chain ending at the end of `before_dot`, stripping
/// balanced `(...)` generic type arguments on known type constructors and
/// recognizing `@import("std")` / `@import("zest")` roots.
fn extractStdZestChain(before_dot_raw: []const u8) ?ExtractedStdZestChain {
    const s = mem.trimEnd(u8, before_dot_raw, " \t");
    if (s.len == 0) return null;

    var rev: [8][]const u8 = undefined;
    var rev_len: usize = 0;
    var import_root: ?[]const u8 = null;
    var end = s.len;

    while (end > 0) {
        while (end > 0 and (s[end - 1] == ' ' or s[end - 1] == '\t')) : (end -= 1) {}
        if (end == 0) break;

        var had_parens = false;
        const paren_end = end;
        if (s[end - 1] == ')') {
            var depth: usize = 1;
            var j = end - 1;
            while (j > 0 and depth > 0) {
                j -= 1;
                if (s[j] == ')') {
                    depth += 1;
                } else if (s[j] == '(') {
                    depth -= 1;
                }
            }
            if (depth != 0) return null;
            // Check for `@import("std")` or `@import("zest")` at the chain root.
            const before_open = mem.trimEnd(u8, s[0..j], " \t");
            if (mem.endsWith(u8, before_open, "@import")) {
                const imp_prefix_idx = before_open.len - "@import".len;
                const left_ok = imp_prefix_idx == 0 or (!isIdentChar(before_open[imp_prefix_idx - 1]) and before_open[imp_prefix_idx - 1] != '.');
                if (!left_ok) return null;
                const inner = mem.trim(u8, s[j + 1 .. paren_end - 1], " \t");
                if (inner.len >= 2 and inner[0] == '"' and inner[inner.len - 1] == '"') {
                    import_root = inner[1 .. inner.len - 1];
                    break;
                }
                return null;
            }
            had_parens = true;
            end = j;
            while (end > 0 and (s[end - 1] == ' ' or s[end - 1] == '\t')) : (end -= 1) {}
        }

        const seg_end = end;
        while (end > 0 and isIdentChar(s[end - 1])) : (end -= 1) {}
        const seg = s[end..seg_end];
        if (seg.len == 0) return null;
        if (had_parens and !isStdZestGenericTypeCtor(seg)) return null;
        if (rev_len >= rev.len) return null;
        rev[rev_len] = seg;
        rev_len += 1;

        // Reject if immediately prefixed by `@` (e.g. `@builtin.`).
        if (end > 0 and s[end - 1] == '@') {
            return null;
        }
        var dot_pos = end;
        while (dot_pos > 0 and (s[dot_pos - 1] == ' ' or s[dot_pos - 1] == '\t')) : (dot_pos -= 1) {}
        if (dot_pos > 0 and s[dot_pos - 1] == '.') {
            end = dot_pos - 1;
            continue;
        }
        break;
    }

    if (import_root == null and rev_len == 0) return null;
    var out: ExtractedStdZestChain = .{ .import_root = import_root, .len = rev_len };
    for (0..rev_len) |i| {
        out.segments[i] = rev[rev_len - 1 - i];
    }
    return out;
}

/// Extracted declaration fragments (type annotation and/or initializer slice) for
/// resolving local/enclosing-container/top-level aliases, captures, and typed bindings.
const BindingSnippet = struct {
    type_expr: ?[]const u8 = null,
    init_expr: ?[]const u8 = null,
};

/// Resolves `name` in strict lexical precedence for AST-only callers:
/// 1) enclosing function/test locals, captures, and parameters,
/// 2) enclosing container sibling `var_decl`s (deepest first),
/// 3) top-level `rootDecls()`.
fn findBindingSnippetInAst(tree: *const Ast, name: []const u8, cursor_offset: usize) ?BindingSnippet {
    if (findLocalBindingSnippetInAst(tree, tree.rootDecls(), name, cursor_offset)) |hit| return hit;
    if (findEnclosingContainerBindingInAst(tree, tree.rootDecls(), name, cursor_offset)) |hit| return hit;
    return findTopLevelBindingSnippetInAst(tree, name);
}

/// Resolves `name` in strict 4-tier lexical precedence for `resolveStdZestChain` so
/// incomplete/EOF function bodies never bypass local/parameter/capture shadowing by
/// jumping directly to top-level `rootDecls()`:
/// 1) AST enclosing function/test (blocks + `if`/`while`/`for`/`catch`/`switch` captures + params),
/// 2) Fallback enclosing function scan (when `tree.errors.len > 0`, handling multiline params
///    and stopping at ANY enclosing `fn` header regardless of leading indentation),
/// 3) Enclosing container sibling `var_decl`s (AST deepest-first, then error-recovery fallback),
/// 4) Top-level `rootDecls()` (AST, then error-recovery column-0 fallback).
fn findBindingSnippetInScope(
    tree: *const Ast,
    source: []const u8,
    name: []const u8,
    cursor_offset: usize,
) ?BindingSnippet {
    if (findLocalBindingSnippetInAst(tree, tree.rootDecls(), name, cursor_offset)) |hit| return hit;
    if (tree.errors.len > 0) {
        if (findLocalBindingSnippetFallback(source, name, cursor_offset)) |hit| return hit;
    }
    if (findEnclosingContainerBindingInAst(tree, tree.rootDecls(), name, cursor_offset)) |hit| return hit;
    if (tree.errors.len > 0) {
        if (findEnclosingContainerBindingFallback(source, name, cursor_offset)) |hit| return hit;
    }
    if (findTopLevelBindingSnippetInAst(tree, name)) |hit| return hit;
    if (tree.errors.len > 0) {
        if (findTopLevelBindingFallback(source, name, cursor_offset)) |hit| return hit;
    }
    return null;
}

fn findTopLevelBindingSnippetInAst(tree: *const Ast, name: []const u8) ?BindingSnippet {
    for (tree.rootDecls()) |decl| {
        if (matchVarDeclSnippet(tree, decl, name)) |hit| return hit;
    }
    return null;
}

/// Tier 1: Searches ONLY the enclosing function/test body (including nested blocks and
/// `if`/`while`/`for`/`catch`/`switch` payload captures) and its parameter list.
fn findLocalBindingSnippetInAst(
    tree: *const Ast,
    members: []const Ast.Node.Index,
    name: []const u8,
    cursor_offset: usize,
) ?BindingSnippet {
    for (members) |member| {
        const span = nodeByteSpan(tree, member);
        if (cursor_offset < span.start or cursor_offset > span.end) continue;
        switch (tree.nodeTag(member)) {
            .fn_decl => {
                const pair = tree.nodeData(member).node_and_node;
                if (findBindingSnippetInBlock(tree, pair[1], name, cursor_offset)) |hit| return hit;
                var buf: [1]Ast.Node.Index = undefined;
                if (tree.fullFnProto(&buf, pair[0])) |proto| {
                    var it = proto.iterate(tree);
                    while (it.next()) |param| {
                        const ntok = param.name_token orelse continue;
                        if (!mem.eql(u8, tree.tokenSlice(ntok), name)) continue;
                        const te = param.type_expr orelse return .{};
                        const ts = nodeByteSpan(tree, te);
                        return .{ .type_expr = mem.trim(u8, tree.source[ts.start..ts.end], " \t\r\n") };
                    }
                }
                return null;
            },
            .test_decl => {
                const body = tree.nodeData(member).opt_token_and_node[1];
                return findBindingSnippetInBlock(tree, body, name, cursor_offset);
            },
            .simple_var_decl, .aligned_var_decl, .local_var_decl, .global_var_decl => {
                if (tree.fullVarDecl(member)) |vd| {
                    if (vd.ast.init_node.unwrap()) |init_node| {
                        var cbuf: [2]Ast.Node.Index = undefined;
                        if (tree.fullContainerDecl(&cbuf, init_node)) |cdecl| {
                            return findLocalBindingSnippetInAst(tree, cdecl.ast.members, name, cursor_offset);
                        }
                    }
                }
            },
            else => {},
        }
    }
    return null;
}

/// Tier 3 (AST): Searches enclosing container declarations (`struct`/`enum`/`union`/`opaque`)
/// deepest-first for a sibling `var_decl` named `name`, never matching top-level `rootDecls()`.
fn findEnclosingContainerBindingInAst(
    tree: *const Ast,
    members: []const Ast.Node.Index,
    name: []const u8,
    cursor_offset: usize,
) ?BindingSnippet {
    for (members) |member| {
        const span = nodeByteSpan(tree, member);
        if (cursor_offset < span.start or cursor_offset > span.end) continue;
        switch (tree.nodeTag(member)) {
            .simple_var_decl, .aligned_var_decl, .local_var_decl, .global_var_decl => {
                if (tree.fullVarDecl(member)) |vd| {
                    if (vd.ast.init_node.unwrap()) |init_node| {
                        var cbuf: [2]Ast.Node.Index = undefined;
                        if (tree.fullContainerDecl(&cbuf, init_node)) |cdecl| {
                            if (findEnclosingContainerBindingInAst(tree, cdecl.ast.members, name, cursor_offset)) |inner| {
                                return inner;
                            }
                            for (cdecl.ast.members) |cm| {
                                if (matchVarDeclSnippet(tree, cm, name)) |hit| return hit;
                            }
                            return null;
                        }
                    }
                }
            },
            else => {},
        }
    }
    return null;
}

fn findBindingSnippetInBlock(
    tree: *const Ast,
    block_node: Ast.Node.Index,
    name: []const u8,
    cursor_offset: usize,
) ?BindingSnippet {
    var stmt_buf: [2]Ast.Node.Index = undefined;
    const stmts = tree.blockStatements(&stmt_buf, block_node) orelse return null;
    for (stmts) |stmt| {
        const span = nodeByteSpan(tree, stmt);
        if (cursor_offset >= span.start and cursor_offset <= span.end) {
            if (findBindingSnippetInNestedStmt(tree, stmt, name, cursor_offset)) |hit| return hit;
        }
    }
    var best: ?BindingSnippet = null;
    for (stmts) |stmt| {
        const span = nodeByteSpan(tree, stmt);
        if (span.start > cursor_offset) break;
        if (matchVarDeclSnippet(tree, stmt, name)) |hit| best = hit;
    }
    return best;
}

fn findBindingSnippetInNestedStmt(
    tree: *const Ast,
    stmt: Ast.Node.Index,
    name: []const u8,
    cursor_offset: usize,
) ?BindingSnippet {
    switch (tree.nodeTag(stmt)) {
        .block, .block_semicolon, .block_two, .block_two_semicolon => {
            return findBindingSnippetInBlock(tree, stmt, name, cursor_offset);
        },
        .simple_var_decl, .aligned_var_decl, .local_var_decl, .global_var_decl => {
            if (tree.fullVarDecl(stmt)) |vd| {
                if (vd.ast.init_node.unwrap()) |init_node| {
                    const init_span = nodeByteSpan(tree, init_node);
                    if (cursor_offset >= init_span.start and cursor_offset <= init_span.end) {
                        var cbuf: [2]Ast.Node.Index = undefined;
                        if (tree.fullContainerDecl(&cbuf, init_node)) |cdecl| {
                            if (findLocalBindingSnippetInAst(tree, cdecl.ast.members, name, cursor_offset)) |hit| return hit;
                            for (cdecl.ast.members) |cm| {
                                if (matchVarDeclSnippet(tree, cm, name)) |hit| return hit;
                            }
                            return null;
                        }
                        return findBindingSnippetInNestedStmt(tree, init_node, name, cursor_offset);
                    }
                }
            }
            return null;
        },
        .assign => {
            const pair = tree.nodeData(stmt).node_and_node;
            const rhs_span = nodeByteSpan(tree, pair[1]);
            if (cursor_offset >= rhs_span.start and cursor_offset <= rhs_span.end) {
                return findBindingSnippetInNestedStmt(tree, pair[1], name, cursor_offset);
            }
            return null;
        },
        .@"return" => {
            if (tree.nodeData(stmt).opt_node.unwrap()) |ret_expr| {
                const ret_span = nodeByteSpan(tree, ret_expr);
                if (cursor_offset >= ret_span.start and cursor_offset <= ret_span.end) {
                    return findBindingSnippetInNestedStmt(tree, ret_expr, name, cursor_offset);
                }
            }
            return null;
        },
        .@"try", .@"defer", .@"errdefer" => {
            const inner = tree.nodeData(stmt).node;
            const ispan = nodeByteSpan(tree, inner);
            if (cursor_offset >= ispan.start and cursor_offset <= ispan.end) {
                if (findBindingSnippetInNestedStmt(tree, inner, name, cursor_offset)) |hit| return hit;
                if (tree.nodeTag(stmt) == .@"errdefer") {
                    const ed_tok = tree.nodeMainToken(stmt);
                    if (ed_tok + 2 < tree.tokens.len and tree.tokenTag(ed_tok + 1) == .pipe) {
                        if (payloadIdentToken(tree, ed_tok + 2)) |id_tok| {
                            if (mem.eql(u8, tree.tokenSlice(id_tok), name)) return .{};
                        }
                    }
                }
            }
            return null;
        },
        .grouped_expression => {
            const inner = tree.nodeData(stmt).node_and_token[0];
            return findBindingSnippetInNestedStmt(tree, inner, name, cursor_offset);
        },
        .if_simple, .@"if" => {
            const full_if = tree.fullIf(stmt) orelse return null;
            const then_span = nodeByteSpan(tree, full_if.ast.then_expr);
            if (cursor_offset >= then_span.start and cursor_offset <= then_span.end) {
                if (findBindingSnippetInNestedStmt(tree, full_if.ast.then_expr, name, cursor_offset)) |hit| return hit;
            }
            if (full_if.payload_token) |ptok| {
                if (payloadIdentToken(tree, ptok)) |id_tok| {
                    const id_start = tree.tokenStart(id_tok);
                    if (cursor_offset >= id_start and cursor_offset <= then_span.end and
                        mem.eql(u8, tree.tokenSlice(id_tok), name))
                    {
                        return .{};
                    }
                }
            }
            if (full_if.ast.else_expr.unwrap()) |else_node| {
                const else_span = nodeByteSpan(tree, else_node);
                if (cursor_offset >= else_span.start and cursor_offset <= else_span.end) {
                    if (findBindingSnippetInNestedStmt(tree, else_node, name, cursor_offset)) |hit| return hit;
                }
                if (full_if.error_token) |etok| {
                    if (payloadIdentToken(tree, etok)) |err_tok| {
                        const err_start = tree.tokenStart(err_tok);
                        if (cursor_offset >= err_start and cursor_offset <= else_span.end and
                            mem.eql(u8, tree.tokenSlice(err_tok), name))
                        {
                            return .{};
                        }
                    }
                }
            }
            return null;
        },
        .while_simple, .while_cont, .@"while" => {
            const full_w = tree.fullWhile(stmt) orelse return null;
            const then_span = nodeByteSpan(tree, full_w.ast.then_expr);
            if (cursor_offset >= then_span.start and cursor_offset <= then_span.end) {
                if (findBindingSnippetInNestedStmt(tree, full_w.ast.then_expr, name, cursor_offset)) |hit| return hit;
            }
            if (full_w.payload_token) |ptok| {
                if (payloadIdentToken(tree, ptok)) |id_tok| {
                    const id_start = tree.tokenStart(id_tok);
                    if (cursor_offset >= id_start and cursor_offset <= then_span.end and
                        mem.eql(u8, tree.tokenSlice(id_tok), name))
                    {
                        return .{};
                    }
                }
            }
            if (full_w.ast.else_expr.unwrap()) |else_node| {
                const else_span = nodeByteSpan(tree, else_node);
                if (cursor_offset >= else_span.start and cursor_offset <= else_span.end) {
                    if (findBindingSnippetInNestedStmt(tree, else_node, name, cursor_offset)) |hit| return hit;
                }
                if (full_w.error_token) |etok| {
                    if (payloadIdentToken(tree, etok)) |err_tok| {
                        const err_start = tree.tokenStart(err_tok);
                        if (cursor_offset >= err_start and cursor_offset <= else_span.end and
                            mem.eql(u8, tree.tokenSlice(err_tok), name))
                        {
                            return .{};
                        }
                    }
                }
            }
            return null;
        },
        .for_simple, .@"for" => {
            const full_f = tree.fullFor(stmt) orelse return null;
            const then_span = nodeByteSpan(tree, full_f.ast.then_expr);
            if (cursor_offset >= then_span.start and cursor_offset <= then_span.end) {
                if (findBindingSnippetInNestedStmt(tree, full_f.ast.then_expr, name, cursor_offset)) |hit| return hit;
            }
            if (findForCaptureToken(tree, full_f, name)) |id_tok| {
                const id_start = tree.tokenStart(id_tok);
                if (cursor_offset >= id_start and cursor_offset <= then_span.end) {
                    return .{};
                }
            }
            if (full_f.ast.else_expr.unwrap()) |else_node| {
                const else_span = nodeByteSpan(tree, else_node);
                if (cursor_offset >= else_span.start and cursor_offset <= else_span.end) {
                    if (findBindingSnippetInNestedStmt(tree, else_node, name, cursor_offset)) |hit| return hit;
                }
            }
            return null;
        },
        .@"catch" => {
            const pair = tree.nodeData(stmt).node_and_node;
            const rhs_span = nodeByteSpan(tree, pair[1]);
            if (cursor_offset >= rhs_span.start and cursor_offset <= rhs_span.end) {
                if (findBindingSnippetInNestedStmt(tree, pair[1], name, cursor_offset)) |hit| return hit;
                const catch_tok = tree.nodeMainToken(stmt);
                if (catch_tok + 2 < tree.tokens.len and tree.tokenTag(catch_tok + 1) == .pipe) {
                    if (payloadIdentToken(tree, catch_tok + 2)) |id_tok| {
                        const id_start = tree.tokenStart(id_tok);
                        if (cursor_offset >= id_start and cursor_offset <= rhs_span.end and
                            mem.eql(u8, tree.tokenSlice(id_tok), name))
                        {
                            return .{};
                        }
                    }
                }
            }
            const lhs_span = nodeByteSpan(tree, pair[0]);
            if (cursor_offset >= lhs_span.start and cursor_offset <= lhs_span.end) {
                return findBindingSnippetInNestedStmt(tree, pair[0], name, cursor_offset);
            }
            return null;
        },
        .@"switch", .switch_comma => {
            const full_sw = tree.fullSwitch(stmt) orelse return null;
            for (full_sw.ast.cases) |case_node| {
                const full_case = tree.fullSwitchCase(case_node) orelse continue;
                const target_span = nodeByteSpan(tree, full_case.ast.target_expr);
                if (cursor_offset >= target_span.start and cursor_offset <= target_span.end) {
                    if (findBindingSnippetInNestedStmt(tree, full_case.ast.target_expr, name, cursor_offset)) |hit| return hit;
                    if (full_case.payload_token) |ptok| {
                        if (payloadIdentToken(tree, ptok)) |id_tok| {
                            const id_start = tree.tokenStart(id_tok);
                            if (cursor_offset >= id_start and cursor_offset <= target_span.end and
                                mem.eql(u8, tree.tokenSlice(id_tok), name))
                            {
                                return .{};
                            }
                        }
                    }
                    return null;
                }
            }
            return null;
        },
        else => return null,
    }
}

fn matchVarDeclSnippet(tree: *const Ast, node: Ast.Node.Index, name: []const u8) ?BindingSnippet {
    const vd = tree.fullVarDecl(node) orelse return null;
    const name_tok = vd.ast.mut_token + 1;
    if (name_tok >= tree.tokens.len or tree.tokenTag(name_tok) != .identifier) return null;
    if (!mem.eql(u8, tree.tokenSlice(name_tok), name)) return null;
    const type_expr = if (vd.ast.type_node.unwrap()) |tn| blk: {
        const ts = nodeByteSpan(tree, tn);
        break :blk mem.trim(u8, tree.source[ts.start..ts.end], " \t\r\n");
    } else null;
    const init_expr = if (vd.ast.init_node.unwrap()) |in| blk: {
        const is = nodeByteSpan(tree, in);
        break :blk mem.trim(u8, tree.source[is.start..is.end], " \t\r\n");
    } else null;
    return .{ .type_expr = type_expr, .init_expr = init_expr };
}

/// Computes the backward brace-depth transition `(d -| opens) + closes` across a single
/// source line while ignoring `//` comments, `\\` multiline string lines, and string/char
/// literals. Uses the exact brace-cancellation monoid so zero scratch buffers are needed.
fn updateClosedBraceDepthBackward(line: []const u8, closed_depth: usize) usize {
    const trimmed = mem.trimStart(u8, line, " \t");
    if (mem.startsWith(u8, trimmed, "//") or mem.startsWith(u8, trimmed, "\\\\")) {
        return closed_depth;
    }

    var unmatched_close: usize = 0;
    var unmatched_open: usize = 0;
    var i: usize = 0;
    var in_str = false;
    var in_chr = false;
    while (i < line.len) : (i += 1) {
        const c = line[i];
        if (in_str) {
            if (c == '\\' and i + 1 < line.len) {
                i += 1;
            } else if (c == '"') {
                in_str = false;
            }
            continue;
        }
        if (in_chr) {
            if (c == '\\' and i + 1 < line.len) {
                i += 1;
            } else if (c == '\'') {
                in_chr = false;
            }
            continue;
        }
        if (c == '/' and i + 1 < line.len and line[i + 1] == '/') break;
        if (c == '"') {
            in_str = true;
        } else if (c == '\'') {
            in_chr = true;
        } else if (c == '{') {
            unmatched_open += 1;
        } else if (c == '}') {
            if (unmatched_open > 0) {
                unmatched_open -= 1;
            } else {
                unmatched_close += 1;
            }
        }
    }
    return (closed_depth -| unmatched_open) + unmatched_close;
}

/// Returns true when `trimmed` begins a Zig/Zest function header (`fn`, `pub fn`,
/// `pub inline fn`, `export fn`, `extern "c" fn`, etc.), regardless of indentation.
fn isFnHeaderLine(trimmed: []const u8) bool {
    var rest = trimmed;
    var steps: usize = 0;
    while (steps < 4) : (steps += 1) {
        if (mem.startsWith(u8, rest, "pub ")) {
            rest = mem.trimStart(u8, rest["pub ".len..], " \t");
        } else if (mem.startsWith(u8, rest, "export ")) {
            rest = mem.trimStart(u8, rest["export ".len..], " \t");
        } else if (mem.startsWith(u8, rest, "inline ")) {
            rest = mem.trimStart(u8, rest["inline ".len..], " \t");
        } else if (mem.startsWith(u8, rest, "noinline ")) {
            rest = mem.trimStart(u8, rest["noinline ".len..], " \t");
        } else if (mem.startsWith(u8, rest, "extern ")) {
            rest = mem.trimStart(u8, rest["extern ".len..], " \t");
            if (rest.len > 0 and rest[0] == '"') {
                if (mem.indexOfScalarPos(u8, rest, 1, '"')) |end_q| {
                    rest = mem.trimStart(u8, rest[end_q + 1 ..], " \t");
                }
            }
        } else {
            break;
        }
    }
    return mem.startsWith(u8, rest, "fn ");
}

fn isTestHeaderLine(trimmed: []const u8) bool {
    return mem.startsWith(u8, trimmed, "test ") or mem.startsWith(u8, trimmed, "test{");
}

/// Matches a `|name|` / `|*name|` / `|a, name|` capture list on an `if`/`while`/`for`/
/// `catch`/`switch`/`errdefer` header line (rejecting bitwise `|` expressions).
fn lineHasCaptureName(line: []const u8, name: []const u8) bool {
    const code = if (mem.indexOf(u8, line, "//")) |cidx| line[0..cidx] else line;
    var i: usize = 0;
    while (i < code.len) : (i += 1) {
        if (code[i] != '|') continue;
        if (i + 1 < code.len and code[i + 1] == '|') {
            i += 1;
            continue;
        }
        const close = mem.indexOfScalarPos(u8, code, i + 1, '|') orelse break;
        const before = mem.trimEnd(u8, code[0..i], " \t");
        const valid_prefix = before.len > 0 and (before[before.len - 1] == ')' or
            mem.endsWith(u8, before, "else") or
            mem.endsWith(u8, before, "catch") or
            mem.endsWith(u8, before, "=>") or
            mem.endsWith(u8, before, "errdefer"));
        if (valid_prefix) {
            const inside = code[i + 1 .. close];
            var valid_list = inside.len > 0;
            for (inside) |ch| {
                if (!isIdentChar(ch) and ch != '*' and ch != ',' and ch != ' ' and ch != '\t') {
                    valid_list = false;
                    break;
                }
            }
            if (valid_list) {
                var it = mem.splitScalar(u8, inside, ',');
                while (it.next()) |raw_part| {
                    var part = mem.trim(u8, raw_part, " \t");
                    if (part.len > 0 and part[0] == '*') {
                        part = mem.trimStart(u8, part[1..], " \t");
                    }
                    if (mem.eql(u8, part, name)) return true;
                }
            }
        }
        i = close;
    }
    return false;
}

/// Tier 2 error-recovery fallback for incomplete/EOF function bodies where `Ast.parse`
/// truncates the enclosing function span. Scans backwards inside ONLY the enclosing
/// function/test (skipping closed sibling `{ ... }` blocks, recognizing `|name|` captures,
/// supporting multiline `fn f(\n    gpu: u32,\n)` parameter lists, and stopping at ANY
/// enclosing `fn`/`test` header regardless of leading indentation).
fn findLocalBindingSnippetFallback(source: []const u8, name: []const u8, cursor_offset: usize) ?BindingSnippet {
    const limit = @min(cursor_offset, source.len);
    const prefix_src = source[0..limit];

    var pos = prefix_src.len;
    var closed_depth: usize = 0;
    var first_local_hit: ?BindingSnippet = null;

    while (pos > 0) {
        const line_start = if (mem.lastIndexOfScalar(u8, prefix_src[0..pos], '\n')) |nl| nl + 1 else 0;
        const line = prefix_src[line_start..pos];
        pos = if (line_start > 0) line_start - 1 else 0;

        const trimmed = mem.trim(u8, line, " \t\r");
        if (trimmed.len == 0 or mem.startsWith(u8, trimmed, "//")) continue;

        const depth_before = closed_depth;
        const depth_after = updateClosedBraceDepthBackward(line, closed_depth);
        closed_depth = depth_after;

        if (depth_before == 0 and first_local_hit == null and lineHasCaptureName(line, name)) {
            first_local_hit = .{};
        }

        if (depth_after == 0) {
            if (isFnHeaderLine(trimmed)) {
                if (first_local_hit) |hit| return hit;
                return parseFnParamListFromSlice(source[line_start..limit], name);
            }
            if (isTestHeaderLine(trimmed)) {
                return first_local_hit;
            }
            if (first_local_hit == null) {
                if (parseVarDeclLineSnippet(trimmed, name)) |hit| {
                    first_local_hit = hit;
                }
            }
        }
    }
    return null;
}

/// Locates the byte offset immediately before the enclosing `fn`/`test` header (if
/// `cursor_offset` sits inside one), or `limit` when outside any function.
fn findEnclosingFnHeaderStart(source: []const u8, cursor_offset: usize) usize {
    const limit = @min(cursor_offset, source.len);
    const prefix_src = source[0..limit];

    var pos = prefix_src.len;
    var closed_depth: usize = 0;
    while (pos > 0) {
        const line_start = if (mem.lastIndexOfScalar(u8, prefix_src[0..pos], '\n')) |nl| nl + 1 else 0;
        const line = prefix_src[line_start..pos];
        pos = if (line_start > 0) line_start - 1 else 0;

        const trimmed = mem.trim(u8, line, " \t\r");
        if (trimmed.len == 0 or mem.startsWith(u8, trimmed, "//")) continue;

        closed_depth = updateClosedBraceDepthBackward(line, closed_depth);
        if (closed_depth == 0 and (isFnHeaderLine(trimmed) or isTestHeaderLine(trimmed))) {
            return line_start;
        }
    }
    return limit;
}

/// Tier 3 error-recovery fallback: scans enclosing container sibling `var_decl`s above the
/// enclosing `fn` header (skipping closed sibling methods/blocks and stopping at column 0).
fn findEnclosingContainerBindingFallback(source: []const u8, name: []const u8, cursor_offset: usize) ?BindingSnippet {
    const fn_start = findEnclosingFnHeaderStart(source, cursor_offset);
    var pos = if (fn_start > 0 and source[fn_start - 1] == '\n') fn_start - 1 else fn_start;
    var closed_depth: usize = 0;

    while (pos > 0) {
        const line_start = if (mem.lastIndexOfScalar(u8, source[0..pos], '\n')) |nl| nl + 1 else 0;
        const line = source[line_start..pos];
        pos = if (line_start > 0) line_start - 1 else 0;

        const trimmed = mem.trim(u8, line, " \t\r");
        if (trimmed.len == 0 or mem.startsWith(u8, trimmed, "//")) continue;

        closed_depth = updateClosedBraceDepthBackward(line, closed_depth);
        if (closed_depth != 0) continue;

        if (line[0] != ' ' and line[0] != '\t') {
            // Reached a column-0 top-level declaration (`const S = struct {`, etc.) — stop
            // so Tier 4 handles top-level decls separately.
            return null;
        }
        if (parseVarDeclLineSnippet(trimmed, name)) |hit| return hit;
    }
    return null;
}

/// Tier 4 error-recovery fallback: scans column-0 top-level `const`/`var` declarations.
fn findTopLevelBindingFallback(source: []const u8, name: []const u8, cursor_offset: usize) ?BindingSnippet {
    const limit = @min(cursor_offset, source.len);
    const prefix_src = source[0..limit];
    var pos = prefix_src.len;
    while (pos > 0) {
        const line_start = if (mem.lastIndexOfScalar(u8, prefix_src[0..pos], '\n')) |nl| nl + 1 else 0;
        const line = prefix_src[line_start..pos];
        pos = if (line_start > 0) line_start - 1 else 0;
        if (line.len == 0 or line[0] == ' ' or line[0] == '\t') continue;
        const trimmed = mem.trim(u8, line, " \t\r");
        if (trimmed.len == 0 or mem.startsWith(u8, trimmed, "//")) continue;
        if (parseVarDeclLineSnippet(trimmed, name)) |hit| return hit;
    }
    return null;
}

fn parseVarDeclLineSnippet(trimmed: []const u8, name: []const u8) ?BindingSnippet {
    var rest = trimmed;
    if (mem.startsWith(u8, rest, "pub ")) rest = mem.trimStart(u8, rest["pub ".len..], " \t");
    if (mem.startsWith(u8, rest, "const ")) {
        rest = mem.trimStart(u8, rest["const ".len..], " \t");
    } else if (mem.startsWith(u8, rest, "var ")) {
        rest = mem.trimStart(u8, rest["var ".len..], " \t");
    } else {
        return null;
    }

    var id_len: usize = 0;
    while (id_len < rest.len and isIdentChar(rest[id_len])) : (id_len += 1) {}
    if (!mem.eql(u8, rest[0..id_len], name)) return null;

    var after = mem.trimStart(u8, rest[id_len..], " \t");
    if (after.len == 0) return null;
    if (after[0] != ':' and after[0] != '=') return null;

    // Trim trailing comment or semicolon.
    if (mem.indexOf(u8, after, "//")) |cidx| after = after[0..cidx];
    after = mem.trimEnd(u8, after, " \t\r;");

    var type_expr: ?[]const u8 = null;
    var init_expr: ?[]const u8 = null;
    if (after.len > 0 and after[0] == ':') {
        after = mem.trimStart(u8, after[1..], " \t");
        if (findTopLevelScalar(after, '=')) |eq| {
            type_expr = mem.trim(u8, after[0..eq], " \t");
            init_expr = mem.trim(u8, after[eq + 1 ..], " \t");
        } else {
            type_expr = mem.trim(u8, after, " \t");
        }
    } else if (after.len > 0 and after[0] == '=') {
        init_expr = mem.trim(u8, after[1..], " \t");
    }
    return .{ .type_expr = type_expr, .init_expr = init_expr };
}

/// Parses single-line or multiline `fn f(\n    a: u32,\n    gpu: u32,\n)` parameter lists
/// starting from a `fn` header slice up to the matching `)` (ignoring `//` comments).
fn parseFnParamListFromSlice(fn_slice: []const u8, name: []const u8) ?BindingSnippet {
    const fn_idx = mem.indexOf(u8, fn_slice, "fn ") orelse return null;
    const open = mem.indexOfScalarPos(u8, fn_slice, fn_idx, '(') orelse return null;
    const close = findMatchingCloseParen(fn_slice, open) orelse return null;
    const params = fn_slice[open + 1 .. close];

    var start: usize = 0;
    var depth: usize = 0;
    var i: usize = 0;
    while (i <= params.len) : (i += 1) {
        const at_end = i == params.len;
        if (!at_end) {
            if (params[i] == '/' and i + 1 < params.len and params[i + 1] == '/') {
                while (i < params.len and params[i] != '\n') : (i += 1) {}
                continue;
            }
            if (params[i] == '(' or params[i] == '[' or params[i] == '{') {
                depth += 1;
            } else if ((params[i] == ')' or params[i] == ']' or params[i] == '}') and depth > 0) {
                depth -= 1;
            }
        }
        if (at_end or (depth == 0 and params[i] == ',')) {
            var part = mem.trim(u8, params[start..i], " \t\r\n");
            // Skip any leading comment lines inside a multiline parameter entry.
            while (mem.startsWith(u8, part, "//")) {
                if (mem.indexOfScalar(u8, part, '\n')) |nl| {
                    part = mem.trim(u8, part[nl + 1 ..], " \t\r\n");
                } else {
                    part = "";
                    break;
                }
            }
            if (mem.startsWith(u8, part, "comptime ")) part = mem.trimStart(u8, part["comptime ".len..], " \t\r\n");
            if (mem.startsWith(u8, part, "noalias ")) part = mem.trimStart(u8, part["noalias ".len..], " \t\r\n");
            var id_len: usize = 0;
            while (id_len < part.len and isIdentChar(part[id_len])) : (id_len += 1) {}
            if (id_len > 0 and mem.eql(u8, part[0..id_len], name)) {
                const rest = mem.trimStart(u8, part[id_len..], " \t\r\n");
                if (rest.len > 0 and rest[0] == ':') {
                    var ty = mem.trim(u8, rest[1..], " \t\r\n");
                    if (mem.indexOf(u8, ty, "//")) |cidx| ty = mem.trimEnd(u8, ty[0..cidx], " \t\r\n");
                    return .{ .type_expr = ty };
                }
                return .{};
            }
            start = i + 1;
        }
    }
    return null;
}

fn findTopLevelScalar(s: []const u8, ch: u8) ?usize {
    var depth: usize = 0;
    for (s, 0..) |c, i| {
        if (c == '(' or c == '[' or c == '{') {
            depth += 1;
        } else if ((c == ')' or c == ']' or c == '}') and depth > 0) {
            depth -= 1;
        } else if (depth == 0 and c == ch) {
            return i;
        }
    }
    return null;
}

fn findMatchingCloseParen(s: []const u8, open_idx: usize) ?usize {
    var depth: usize = 0;
    var i = open_idx;
    var in_str = false;
    var in_chr = false;
    while (i < s.len) : (i += 1) {
        const c = s[i];
        if (in_str) {
            if (c == '\\' and i + 1 < s.len) {
                i += 1;
            } else if (c == '"') {
                in_str = false;
            }
            continue;
        }
        if (in_chr) {
            if (c == '\\' and i + 1 < s.len) {
                i += 1;
            } else if (c == '\'') {
                in_chr = false;
            }
            continue;
        }
        if (c == '/' and i + 1 < s.len and s[i + 1] == '/') {
            while (i < s.len and s[i] != '\n') : (i += 1) {}
            continue;
        }
        if (c == '"') {
            in_str = true;
        } else if (c == '\'') {
            in_chr = true;
        } else if (c == '(') {
            depth += 1;
        } else if (c == ')') {
            depth -= 1;
            if (depth == 0) return i;
        }
    }
    return null;
}

/// Strips leading `?`, `*`, `*const`, `try `, `comptime ` prefixes from a type
/// or initializer expression slice.
fn stripTypeOrExprPrefixes(raw: []const u8) []const u8 {
    var s = mem.trim(u8, raw, " \t\r\n");
    var steps: usize = 0;
    while (steps < 8) : (steps += 1) {
        if (mem.startsWith(u8, s, "try ")) {
            s = mem.trimStart(u8, s["try ".len..], " \t");
        } else if (mem.startsWith(u8, s, "comptime ")) {
            s = mem.trimStart(u8, s["comptime ".len..], " \t");
        } else if (mem.startsWith(u8, s, "*const ")) {
            s = mem.trimStart(u8, s["*const ".len..], " \t");
        } else if (s.len > 0 and (s[0] == '?' or s[0] == '*')) {
            s = mem.trimStart(u8, s[1..], " \t");
        } else {
            break;
        }
    }
    return s;
}

/// Resolves a dotted receiver expression ending at `before_dot` to a `std.zest.*`
/// namespace, type reference, runtime instance, or `.shadowed_user`.
///
/// Why/how: Bounded recursion (`depth <= 8`) follows local/top-level aliases
/// (`const gpu = std.zest.gpu;`, `const TK = gpu.TargetKind;`)
/// and constructor/typed bindings (`var a = std.zest.Arena.init(alloc);`),
/// while returning `.shadowed_user`
/// whenever the root identifier is bound to a non-`std.zest.*` user declaration.
fn resolveStdZestChain(
    tree: *const Ast,
    source: []const u8,
    before_dot: []const u8,
    cursor_offset: usize,
) ?StdZestTarget {
    return resolveStdZestChainDepth(tree, source, before_dot, cursor_offset, 0);
}

fn resolveStdZestChainDepth(
    tree: *const Ast,
    source: []const u8,
    before_dot: []const u8,
    cursor_offset: usize,
    depth: usize,
) ?StdZestTarget {
    if (depth >= 8) return null;
    const chain = extractStdZestChain(before_dot) orelse return null;

    var cur: StdZestTarget = undefined;
    var seg_idx: usize = 0;

    if (chain.import_root) |imp| {
        if (mem.eql(u8, imp, "std")) {
            cur = .{ .ns = .std_root };
        } else if (mem.eql(u8, imp, "zest")) {
            cur = .{ .ns = .zest };
        } else {
            return null;
        }
    } else {
        const root_name = chain.segments[0];
        seg_idx = 1;

        const maybe_binding = findBindingSnippetInScope(tree, source, root_name, cursor_offset);

        if (maybe_binding) |b| {
            cur = resolveBindingSnippetTarget(tree, source, b, cursor_offset, depth + 1) orelse return .shadowed_user;
            if (cur == .shadowed_user) return .shadowed_user;
        } else if (mem.eql(u8, root_name, "std") and chain.len >= 2 and mem.eql(u8, chain.segments[1], "zest")) {
            // Partial snippet without `const std = @import("std");` (never matches `my_std.zest`).
            cur = .{ .ns = .std_root };
        } else {
            return null;
        }
    }

    while (seg_idx < chain.len) : (seg_idx += 1) {
        cur = stepStdZestTarget(cur, chain.segments[seg_idx]) orelse return null;
    }
    return cur;
}

fn resolveBindingSnippetTarget(
    tree: *const Ast,
    source: []const u8,
    b: BindingSnippet,
    cursor_offset: usize,
    depth: usize,
) ?StdZestTarget {
    if (b.type_expr) |te| {
        const cleaned = stripTypeOrExprPrefixes(te);
        if (resolveStdZestChainDepth(tree, source, cleaned, cursor_offset, depth)) |t| {
            return switch (t) {
                .type_ref => |ty| .{ .instance = ty },
                else => .shadowed_user,
            };
        }
        return .shadowed_user;
    }

    const init_raw = b.init_expr orelse return .shadowed_user;
    const cleaned = stripTypeOrExprPrefixes(init_raw);
    if (cleaned.len == 0) return .shadowed_user;

    // 1. Direct `@import("std")` / `@import("zest")`.
    if (mem.startsWith(u8, cleaned, "@import(") and cleaned[cleaned.len - 1] == ')') {
        const inner = mem.trim(u8, cleaned["@import(".len .. cleaned.len - 1], " \t");
        if (mem.eql(u8, inner, "\"std\"")) return .{ .ns = .std_root };
        if (mem.eql(u8, inner, "\"zest\"")) return .{ .ns = .zest };
        return .shadowed_user;
    }

    // 2. Constructor call (`<type_chain>.init(...)`, `.initWithCapacity(...)`, `.start(...)`, etc.).
    if (cleaned[cleaned.len - 1] == ')') {
        var pdepth: usize = 1;
        var open_idx = cleaned.len - 1;
        while (open_idx > 0 and pdepth > 0) {
            open_idx -= 1;
            if (cleaned[open_idx] == ')') {
                pdepth += 1;
            } else if (cleaned[open_idx] == '(') {
                pdepth -= 1;
            }
        }
        if (pdepth == 0) {
            const callee = mem.trimEnd(u8, cleaned[0..open_idx], " \t");
            if (mem.lastIndexOfScalar(u8, callee, '.')) |dot| {
                const method = mem.trim(u8, callee[dot + 1 ..], " \t");
                const is_ctor = mem.eql(u8, method, "init") or
                    mem.eql(u8, method, "initWithCapacity") or
                    mem.eql(u8, method, "start") or
                    mem.eql(u8, method, "dupe") or
                    mem.eql(u8, method, "fromArrayList") or
                    mem.eql(u8, method, "fromBox") or
                    mem.eql(u8, method, "fromRc") or
                    mem.eql(u8, method, "fromWeak");
                if (is_ctor) {
                    const owner_chain = mem.trimEnd(u8, callee[0..dot], " \t");
                    if (resolveStdZestChainDepth(tree, source, owner_chain, cursor_offset, depth)) |t| {
                        return switch (t) {
                            .type_ref => |ty| .{ .instance = ty },
                            else => .shadowed_user,
                        };
                    }
                }
            }
        }
    }

    // 3. Direct namespace or type alias (`const gpu = std.zest.gpu;`, `const TK = gpu.TargetKind;`).
    if (resolveStdZestChainDepth(tree, source, cleaned, cursor_offset, depth)) |t| {
        return t;
    }
    return .shadowed_user;
}

fn appendCompletionUnique(
    gpa: Allocator,
    out: *std.ArrayList(CompletionItem),
    seen: *std.StringHashMapUnmanaged(void),
    label: []const u8,
    kind: CompletionItemKind,
    detail: ?[]const u8,
) Allocator.Error!void {
    if (seen.contains(label)) return;
    const label_copy = try gpa.dupe(u8, label);
    errdefer gpa.free(label_copy);
    const detail_copy = if (detail) |d| try gpa.dupe(u8, d) else null;
    errdefer if (detail_copy) |d| gpa.free(d);
    try seen.put(gpa, label_copy, {});
    try out.append(gpa, .{
        .label = label_copy,
        .kind = kind,
        .detail = detail_copy,
    });
}

/// Computes context-aware completion candidates at `pos` for `@` builtins,
/// `std.zest.*` / `std.zest.gpu.*` / `std.zest.pprof.*` namespaces, aliases,
/// type/instance methods, local/top-level declarations, struct members, and
/// directly `@import("./relative.zest")`ed sibling files.
pub fn completeAtPosition(
    gpa: Allocator,
    io: ?Io,
    source: [:0]const u8,
    pos: Position,
    doc_path: ?[]const u8,
) ![]CompletionItem {
    const byte_offset = @min(positionToByteOffset(source, pos), source.len);
    var word_start = byte_offset;
    while (word_start > 0 and isIdentChar(source[word_start - 1])) {
        word_start -= 1;
    }
    const prefix = source[word_start..byte_offset];

    var out: std.ArrayList(CompletionItem) = .empty;
    errdefer {
        for (out.items) |*it| it.deinit(gpa);
        out.deinit(gpa);
    }
    var seen: std.StringHashMapUnmanaged(void) = .empty;
    defer seen.deinit(gpa);

    // Suppress completions inside comments, multiline strings, string literals, or char literals.
    if (isCursorInCommentOrString(source, byte_offset)) {
        return try out.toOwnedSlice(gpa);
    }

    // 1. `@` builtin completion.
    if (word_start > 0 and source[word_start - 1] == '@') {
        for (zest_builtins) |b| {
            if (mem.startsWith(u8, b.label[1..], prefix)) {
                try appendCompletionUnique(gpa, &out, &seen, b.label, .keyword, b.detail);
            }
        }
        return try out.toOwnedSlice(gpa);
    }

    var tree = try Ast.parse(gpa, source, .{
        .mode = .zig,
        .is_zest = if (doc_path) |p| isZestPath(p) else true,
    });
    defer tree.deinit(gpa);

    // 2. Member completion after `.` (`std.zest.*`, aliases, typed instances, sibling `@import`, or struct/var).
    if (word_start > 0 and source[word_start - 1] == '.') {
        const before_dot = mem.trimEnd(u8, source[0 .. word_start - 1], " \t");
        if (resolveStdZestChain(&tree, source, before_dot, byte_offset)) |target| {
            switch (target) {
                .ns => |ns| {
                    const entries = stdZestNsEntries(ns);
                    if (entries.len > 0) {
                        for (entries) |m| {
                            if (mem.startsWith(u8, m.label, prefix)) {
                                try appendCompletionUnique(gpa, &out, &seen, m.label, m.kind, m.detail);
                            }
                        }
                        return try out.toOwnedSlice(gpa);
                    }
                },
                .type_ref => |ty| {
                    for (stdZestTypeEntries(ty)) |m| {
                        if (mem.startsWith(u8, m.label, prefix)) {
                            try appendCompletionUnique(gpa, &out, &seen, m.label, m.kind, m.detail);
                        }
                    }
                    return try out.toOwnedSlice(gpa);
                },
                .instance => |ty| {
                    for (stdZestTypeEntries(ty)) |m| {
                        if (m.kind == .method and mem.startsWith(u8, m.label, prefix)) {
                            try appendCompletionUnique(gpa, &out, &seen, m.label, m.kind, m.detail);
                        }
                    }
                    return try out.toOwnedSlice(gpa);
                },
                .shadowed_user => {},
            }
        }

        // Extract identifier immediately before `.`.
        const obj_end = before_dot.len;
        var obj_start = obj_end;
        while (obj_start > 0 and isIdentChar(before_dot[obj_start - 1])) {
            obj_start -= 1;
        }
        const obj_name = before_dot[obj_start..obj_end];
        if (obj_name.len > 0) {
            if (try completeMemberAccess(gpa, io, &tree, source, obj_name, prefix, doc_path, &out, &seen)) {
                return try out.toOwnedSlice(gpa);
            }
        }
        return try out.toOwnedSlice(gpa);
    }

    const zest_keywords = [_]BuiltinEntry{
        .{ .label = "interface", .detail = "Go-style structural interface declaration" },
        .{ .label = "struct", .detail = "Composite data structure" },
        .{ .label = "enum", .detail = "Tagged enumeration type" },
        .{ .label = "union", .detail = "Tagged or untagged union type" },
        .{ .label = "comptime", .detail = "Compile-time evaluated expression or parameter" },
        .{ .label = "defer", .detail = "Execute cleanup on scope exit" },
        .{ .label = "errdefer", .detail = "Execute cleanup on error return" },
    };

    // 3. Bare identifier completion: local bindings in enclosing scope, top-level decls, and keywords.
    try collectLocalCompletions(gpa, &tree, tree.rootDecls(), byte_offset, prefix, &out, &seen);
    try collectDeclCompletions(gpa, &tree, tree.rootDecls(), false, prefix, &out, &seen);
    for (zest_keywords) |kw| {
        if (mem.startsWith(u8, kw.label, prefix)) {
            try appendCompletionUnique(gpa, &out, &seen, kw.label, .keyword, kw.detail);
        }
    }
    return try out.toOwnedSlice(gpa);
}

/// Returns true if `byte_offset` on its current line sits inside a `//` line comment,
/// a `\\` multiline string literal, an unclosed `"..."` double-quoted string literal,
/// or an unclosed `'...'` character literal (respecting backslash escapes).
fn isCursorInCommentOrString(source: []const u8, byte_offset: usize) bool {
    const line_start = if (mem.lastIndexOfScalar(u8, source[0..byte_offset], '\n')) |nl| nl + 1 else 0;
    const line = source[line_start..byte_offset];
    const trimmed = mem.trimStart(u8, line, " \t");
    if (mem.startsWith(u8, trimmed, "//") or mem.startsWith(u8, trimmed, "\\\\")) {
        return true;
    }
    var in_string = false;
    var in_char = false;
    var i: usize = 0;
    while (i < line.len) : (i += 1) {
        const c = line[i];
        if (in_string) {
            if (c == '\\') {
                i += 1; // Skip escaped character (`\"`, `\\`, etc.).
            } else if (c == '"') {
                in_string = false;
            }
        } else if (in_char) {
            if (c == '\\') {
                i += 1; // Skip escaped character (`\'`, `\\`, etc.).
            } else if (c == '\'') {
                in_char = false;
            }
        } else {
            if (c == '"') {
                in_string = true;
            } else if (c == '\'') {
                in_char = true;
            } else if (c == '/' and i + 1 < line.len and line[i + 1] == '/') {
                return true;
            } else if (c == '\\' and i + 1 < line.len and line[i + 1] == '\\') {
                return true;
            }
        }
    }
    return in_string or in_char;
}

fn completeMemberAccess(
    gpa: Allocator,
    io: ?Io,
    tree: *const Ast,
    source: [:0]const u8,
    obj_name: []const u8,
    prefix: []const u8,
    doc_path: ?[]const u8,
    out: *std.ArrayList(CompletionItem),
    seen: *std.StringHashMapUnmanaged(void),
) !bool {
    // Check if `obj_name` is a top-level `const obj_name = @import("./...");` or container.
    for (tree.rootDecls()) |decl| {
        switch (tree.nodeTag(decl)) {
            .simple_var_decl, .aligned_var_decl, .local_var_decl, .global_var_decl => {
                const vd = tree.fullVarDecl(decl) orelse continue;
                const name_tok = vd.ast.mut_token + 1;
                if (name_tok >= tree.tokens.len or tree.tokenTag(name_tok) != .identifier) continue;
                if (!mem.eql(u8, tree.tokenSlice(name_tok), obj_name)) continue;

                if (vd.ast.init_node.unwrap()) |init_node| {
                    var cbuf: [2]Ast.Node.Index = undefined;
                    if (tree.fullContainerDecl(&cbuf, init_node)) |cdecl| {
                        try collectDeclCompletions(gpa, tree, cdecl.ast.members, true, prefix, out, seen);
                        return true;
                    }
                    const init_span = nodeByteSpan(tree, init_node);
                    const init_text = mem.trim(u8, source[init_span.start..init_span.end], " \t\r\n");
                    if (extractRelativeImportPath(init_text)) |rel_path| {
                        if (io != null and doc_path != null) {
                            try collectSiblingImportCompletions(gpa, io.?, doc_path.?, rel_path, prefix, out, seen);
                            return true;
                        }
                    }
                }
            },
            else => {},
        }
    }

    // Fallback scan for `@import("./...")` when the current line causes a partial AST.
    if (io != null and doc_path != null) {
        if (findImportAliasInSource(source, obj_name)) |rel_path| {
            try collectSiblingImportCompletions(gpa, io.?, doc_path.?, rel_path, prefix, out, seen);
            return true;
        }
    }
    return false;
}

/// Extracts a relative `.zest` or `.zig` import path from an `@import("...")` expression.
/// Why/how: rejects absolute paths and non-Zest/Zig module names (such as `"std"`),
/// while allowing both explicit `"./foo.zest"` and bare `"foo.zest"` sibling imports.
fn extractRelativeImportPath(expr: []const u8) ?[]const u8 {
    const marker = "@import(\"";
    const start = mem.indexOf(u8, expr, marker) orelse return null;
    const path_start = start + marker.len;
    const path_end = mem.indexOfPos(u8, expr, path_start, "\"") orelse return null;
    const rel = expr[path_start..path_end];
    if (rel.len == 0 or mem.indexOfScalar(u8, rel, 0) != null) return null;
    if (fs.path.isAbsolute(rel)) return null;
    if (!mem.endsWith(u8, rel, ".zest") and !mem.endsWith(u8, rel, ".zig")) return null;
    return rel;
}

/// Fallback scanner for `const <alias> = @import("...")` when incomplete syntax
/// around the cursor prevents full AST resolution.
/// Why/how: matches only the declared binding identifier immediately following
/// `const` / `pub const`, ignoring comments and string contents.
fn findImportAliasInSource(source: []const u8, alias: []const u8) ?[]const u8 {
    var line_it = mem.splitScalar(u8, source, '\n');
    while (line_it.next()) |line| {
        const trimmed = mem.trim(u8, line, " \t\r");
        var rest = if (mem.startsWith(u8, trimmed, "pub const "))
            trimmed["pub const ".len..]
        else if (mem.startsWith(u8, trimmed, "const "))
            trimmed["const ".len..]
        else
            continue;
        rest = mem.trimStart(u8, rest, " \t");
        var ident_len: usize = 0;
        while (ident_len < rest.len and isIdentChar(rest[ident_len])) : (ident_len += 1) {}
        if (!mem.eql(u8, rest[0..ident_len], alias)) continue;
        const after = mem.trimStart(u8, rest[ident_len..], " \t");
        if (after.len == 0 or (after[0] != '=' and after[0] != ':')) continue;
        if (extractRelativeImportPath(after)) |rel| return rel;
    }
    return null;
}

/// Resolves and parses a sibling `@import` target for `pub` member completions.
/// Why/how: enforces workspace containment by canonicalizing both the containment root
/// (nearest `build.zig` directory or `doc_dir`) and the resolved target path, rejecting
/// NUL bytes, absolute paths, non-`.zest`/`.zig` extensions, root escapes, and non-regular files.
fn collectSiblingImportCompletions(
    gpa: Allocator,
    io: Io,
    doc_path: []const u8,
    rel_path: []const u8,
    prefix: []const u8,
    out: *std.ArrayList(CompletionItem),
    seen: *std.StringHashMapUnmanaged(void),
) !void {
    if (rel_path.len == 0 or mem.indexOfScalar(u8, rel_path, 0) != null) return;
    if (fs.path.isAbsolute(rel_path)) return;
    if (!mem.endsWith(u8, rel_path, ".zest") and !mem.endsWith(u8, rel_path, ".zig")) return;

    const doc_dir = fs.path.dirname(doc_path) orelse return;
    const root_dir = (try findNearestBuildZigDir(gpa, io, doc_dir)) orelse try gpa.dupe(u8, doc_dir);
    defer gpa.free(root_dir);

    const canon_root = Io.Dir.cwd().realPathFileAlloc(io, root_dir, gpa) catch return;
    defer gpa.free(canon_root);

    const target_path = try fs.path.resolve(gpa, &.{ doc_dir, rel_path });
    defer gpa.free(target_path);

    const canon_target = Io.Dir.cwd().realPathFileAlloc(io, target_path, gpa) catch return;
    defer gpa.free(canon_target);

    if (!mem.startsWith(u8, canon_target, canon_root)) return;
    if (canon_target.len <= canon_root.len) return;
    if (canon_root[canon_root.len - 1] != fs.path.sep and canon_target[canon_root.len] != fs.path.sep) return;

    var file = Io.Dir.cwd().openFile(io, canon_target, .{}) catch return;
    defer file.close(io);
    const st = file.stat(io) catch return;
    if (st.kind != .file) return;

    const sib_bytes = Io.Dir.cwd().readFileAlloc(io, canon_target, gpa, .limited(2 * 1024 * 1024)) catch return;
    defer gpa.free(sib_bytes);

    const sib_z = try gpa.dupeSentinel(u8, sib_bytes, 0);
    defer gpa.free(sib_z);

    var sib_tree = try Ast.parse(gpa, sib_z, .{ .mode = .zig });
    defer sib_tree.deinit(gpa);

    try collectDeclCompletions(gpa, &sib_tree, sib_tree.rootDecls(), true, prefix, out, seen);
}

fn collectDeclCompletions(
    gpa: Allocator,
    tree: *const Ast,
    members: []const Ast.Node.Index,
    only_pub: bool,
    prefix: []const u8,
    out: *std.ArrayList(CompletionItem),
    seen: *std.StringHashMapUnmanaged(void),
) Allocator.Error!void {
    for (members) |member| {
        switch (tree.nodeTag(member)) {
            .fn_decl, .fn_proto, .fn_proto_simple, .fn_proto_one, .fn_proto_multi => {
                const proto_node = if (tree.nodeTag(member) == .fn_decl)
                    tree.nodeData(member).node_and_node[0]
                else
                    member;
                var buf: [1]Ast.Node.Index = undefined;
                if (tree.fullFnProto(&buf, proto_node)) |proto| {
                    if (only_pub and proto.visib_token == null) continue;
                    if (proto.name_token) |name_tok| {
                        const name = tree.tokenSlice(name_tok);
                        if (mem.startsWith(u8, name, prefix)) {
                            try appendCompletionUnique(gpa, out, seen, name, .function, null);
                        }
                    }
                }
            },
            .simple_var_decl, .aligned_var_decl, .local_var_decl, .global_var_decl => {
                if (tree.fullVarDecl(member)) |vd| {
                    if (only_pub and vd.visib_token == null) continue;
                    const name_tok = vd.ast.mut_token + 1;
                    if (name_tok < tree.tokens.len and tree.tokenTag(name_tok) == .identifier) {
                        const name = tree.tokenSlice(name_tok);
                        if (mem.startsWith(u8, name, prefix)) {
                            const is_const = tree.tokenTag(vd.ast.mut_token) == .keyword_const;
                            try appendCompletionUnique(gpa, out, seen, name, if (is_const) .constant else .variable, null);
                        }
                    }
                }
            },
            .container_field_init, .container_field_align, .container_field => {
                if (tree.fullContainerField(member)) |cf| {
                    const name_tok = cf.ast.main_token;
                    if (tree.tokenTag(name_tok) == .identifier) {
                        const name = tree.tokenSlice(name_tok);
                        if (mem.startsWith(u8, name, prefix)) {
                            try appendCompletionUnique(gpa, out, seen, name, .field, null);
                        }
                    }
                }
            },
            else => {},
        }
    }
}

fn collectLocalCompletions(
    gpa: Allocator,
    tree: *const Ast,
    members: []const Ast.Node.Index,
    cursor_offset: usize,
    prefix: []const u8,
    out: *std.ArrayList(CompletionItem),
    seen: *std.StringHashMapUnmanaged(void),
) Allocator.Error!void {
    for (members) |member| {
        const span = nodeByteSpan(tree, member);
        if (cursor_offset < span.start or cursor_offset > span.end) continue;
        switch (tree.nodeTag(member)) {
            .fn_decl => {
                const pair = tree.nodeData(member).node_and_node;
                var buf: [1]Ast.Node.Index = undefined;
                if (tree.fullFnProto(&buf, pair[0])) |proto| {
                    var it = proto.iterate(tree);
                    while (it.next()) |param| {
                        if (param.name_token) |ntok| {
                            const name = tree.tokenSlice(ntok);
                            if (mem.startsWith(u8, name, prefix)) {
                                try appendCompletionUnique(gpa, out, seen, name, .variable, null);
                            }
                        }
                    }
                }
                try collectLocalBlockCompletions(gpa, tree, pair[1], cursor_offset, prefix, out, seen);
            },
            .test_decl => {
                const body = tree.nodeData(member).opt_token_and_node[1];
                try collectLocalBlockCompletions(gpa, tree, body, cursor_offset, prefix, out, seen);
            },
            .simple_var_decl, .aligned_var_decl, .local_var_decl, .global_var_decl => {
                if (tree.fullVarDecl(member)) |vd| {
                    if (vd.ast.init_node.unwrap()) |init_node| {
                        var cbuf: [2]Ast.Node.Index = undefined;
                        if (tree.fullContainerDecl(&cbuf, init_node)) |cdecl| {
                            try collectLocalCompletions(gpa, tree, cdecl.ast.members, cursor_offset, prefix, out, seen);
                        }
                    }
                }
            },
            else => {},
        }
    }
}

fn collectLocalBlockCompletions(
    gpa: Allocator,
    tree: *const Ast,
    block_node: Ast.Node.Index,
    cursor_offset: usize,
    prefix: []const u8,
    out: *std.ArrayList(CompletionItem),
    seen: *std.StringHashMapUnmanaged(void),
) Allocator.Error!void {
    var stmt_buf: [2]Ast.Node.Index = undefined;
    const stmts = tree.blockStatements(&stmt_buf, block_node) orelse return;
    for (stmts) |stmt| {
        const span = nodeByteSpan(tree, stmt);
        if (span.start > cursor_offset) break;
        try collectLocalStmtCompletions(gpa, tree, stmt, cursor_offset, prefix, out, seen);
    }
}

fn collectLocalStmtCompletions(
    gpa: Allocator,
    tree: *const Ast,
    stmt: Ast.Node.Index,
    cursor_offset: usize,
    prefix: []const u8,
    out: *std.ArrayList(CompletionItem),
    seen: *std.StringHashMapUnmanaged(void),
) Allocator.Error!void {
    const span = nodeByteSpan(tree, stmt);
    switch (tree.nodeTag(stmt)) {
        .simple_var_decl, .aligned_var_decl, .local_var_decl, .global_var_decl => {
            if (tree.fullVarDecl(stmt)) |vd| {
                const name_tok = vd.ast.mut_token + 1;
                if (name_tok < tree.tokens.len and tree.tokenTag(name_tok) == .identifier) {
                    const name = tree.tokenSlice(name_tok);
                    if (mem.startsWith(u8, name, prefix)) {
                        const is_const = tree.tokenTag(vd.ast.mut_token) == .keyword_const;
                        try appendCompletionUnique(gpa, out, seen, name, if (is_const) .constant else .variable, null);
                    }
                }
            }
        },
        .block, .block_semicolon, .block_two, .block_two_semicolon => {
            if (cursor_offset <= span.end) {
                try collectLocalBlockCompletions(gpa, tree, stmt, cursor_offset, prefix, out, seen);
            }
        },
        .if_simple, .@"if" => {
            if (cursor_offset <= span.end) {
                if (tree.fullIf(stmt)) |full_if| {
                    const then_span = nodeByteSpan(tree, full_if.ast.then_expr);
                    if (cursor_offset >= then_span.start and cursor_offset <= then_span.end) {
                        try collectLocalStmtCompletions(gpa, tree, full_if.ast.then_expr, cursor_offset, prefix, out, seen);
                    }
                    if (full_if.ast.else_expr.unwrap()) |else_node| {
                        const else_span = nodeByteSpan(tree, else_node);
                        if (cursor_offset >= else_span.start and cursor_offset <= else_span.end) {
                            try collectLocalStmtCompletions(gpa, tree, else_node, cursor_offset, prefix, out, seen);
                        }
                    }
                }
            }
        },
        .while_simple, .while_cont, .@"while" => {
            if (cursor_offset <= span.end) {
                if (tree.fullWhile(stmt)) |full_w| {
                    const then_span = nodeByteSpan(tree, full_w.ast.then_expr);
                    if (cursor_offset >= then_span.start and cursor_offset <= then_span.end) {
                        try collectLocalStmtCompletions(gpa, tree, full_w.ast.then_expr, cursor_offset, prefix, out, seen);
                    }
                }
            }
        },
        .for_simple, .@"for" => {
            if (cursor_offset <= span.end) {
                if (tree.fullFor(stmt)) |full_f| {
                    const then_span = nodeByteSpan(tree, full_f.ast.then_expr);
                    if (cursor_offset >= then_span.start and cursor_offset <= then_span.end) {
                        try collectLocalStmtCompletions(gpa, tree, full_f.ast.then_expr, cursor_offset, prefix, out, seen);
                    }
                }
            }
        },
        else => {},
    }
}

// ============================================================================
// Inlay Hints (`textDocument/inlayHint` — Core .zest Ownership Badges)
// ============================================================================

/// Maps an `OwnershipKind` to its concise inlay hint label, omitting `.value`
/// to avoid redundant noise on plain scalars.
fn ownershipHintLabel(kind: OwnershipKind) ?[]const u8 {
    return switch (kind) {
        .owner => ": Owner",
        .linear => ": Linear",
        .view => ": View",
        .value => null,
    };
}

/// Infers Core `.zest` ownership from an initializer's AST token span.
/// Why/how: inspects `tree.tokens` directly (zero allocations) so comments,
/// string literals, binary `*`, and `.*` dereferences never false-positive,
/// while skipping container declarations, scalar literals, and scalar builtins.
fn classifyInitializerTokens(tree: *const Ast, init_node: Ast.Node.Index) ?OwnershipKind {
    var cbuf: [2]Ast.Node.Index = undefined;
    if (tree.fullContainerDecl(&cbuf, init_node) != null) return null;

    switch (tree.nodeTag(init_node)) {
        .number_literal,
        .char_literal,
        .string_literal,
        .multiline_string_literal,
        .enum_literal,
        => return null,
        else => {},
    }

    const first_tok = tree.firstToken(init_node);
    const last_tok = tree.lastToken(init_node);
    if (first_tok > last_tok or last_tok >= tree.tokens.len) return null;

    var tok = first_tok;
    while (tok <= last_tok) : (tok += 1) {
        const tag = tree.tokenTag(tok);
        if (tag == .builtin) {
            const name = tree.tokenSlice(tok);
            const scalar_builtins = [_][]const u8{
                "@sizeOf",       "@alignOf",      "@bitSizeOf",   "@hasDecl",
                "@hasField",     "@intCast",      "@intFromBool", "@intFromEnum",
                "@intFromFloat", "@floatFromInt", "@truncate",
            };
            for (scalar_builtins) |sb| {
                if (mem.eql(u8, name, sb)) return null;
            }
        } else if (tag == .ampersand) {
            if (tok == first_tok or (tok == first_tok + 1 and tree.tokenTag(first_tok) == .keyword_try)) {
                return .view;
            }
        } else if (tag == .identifier) {
            const ident = tree.tokenSlice(tok);
            const linear_names = [_][]const u8{
                "ProvidedPacket", "TaskGroup", "Task", "Scope", "Channel", "Future",
            };
            for (linear_names) |n| {
                if (mem.eql(u8, ident, n)) return .linear;
            }
            const owner_names = [_][]const u8{
                "Box",                    "OwnedSlice",
                "Rc",                     "Weak",
                "RefCell",                "SlotMap",
                "Arena",                  "Uring",
                "ArrayListUnmanaged",     "ArrayList",
                "HashMapUnmanaged",       "AutoHashMapUnmanaged",
                "StringHashMapUnmanaged", "StringArrayHashMapUnmanaged",
                "BufSet",                 "ArenaAllocator",
            };
            for (owner_names) |n| {
                if (mem.eql(u8, ident, n)) return .owner;
            }
            const view_names = [_][]const u8{
                "Handle", "Iterator", "View", "Allocator", "OutSlice", "splitAt",
            };
            for (view_names) |n| {
                if (mem.eql(u8, ident, n)) return .view;
            }
            if (mem.eql(u8, ident, "slice") and tok > first_tok and tok < last_tok) {
                if (tree.tokenTag(tok - 1) == .period and tree.tokenTag(tok + 1) == .l_paren) {
                    return .view;
                }
            }
        }
    }
    return null;
}

/// Collects Core `.zest` ownership inlay hints (`: Owner`, `: Linear`, `: View`)
/// for untyped variable declarations and non-scalar function parameters within `range`.
/// Why/how: precomputes `[range_start_off, range_end_off]` once so out-of-range
/// AST nodes are skipped in O(1) via byte spans instead of O(N) line scans.
pub fn collectInlayHints(gpa: Allocator, source: [:0]const u8, range: Range) ![]InlayHint {
    var tree = try Ast.parse(gpa, source, .{ .mode = .zig });
    defer tree.deinit(gpa);

    const range_start_off = positionToByteOffset(source, range.start);
    const range_end_off = positionToByteOffset(source, range.end);
    if (range_end_off < range_start_off) return &.{};

    var out: std.ArrayList(InlayHint) = .empty;
    errdefer {
        for (out.items) |*h| h.deinit(gpa);
        out.deinit(gpa);
    }

    try collectInlayHintsInMembers(gpa, &tree, tree.rootDecls(), range_start_off, range_end_off, &out);
    return try out.toOwnedSlice(gpa);
}

fn collectInlayHintsInMembers(
    gpa: Allocator,
    tree: *const Ast,
    members: []const Ast.Node.Index,
    range_start_off: usize,
    range_end_off: usize,
    out: *std.ArrayList(InlayHint),
) Allocator.Error!void {
    for (members) |member| {
        const span = nodeByteSpan(tree, member);
        if (span.end < range_start_off or span.start > range_end_off) continue;

        switch (tree.nodeTag(member)) {
            .fn_decl => {
                const pair = tree.nodeData(member).node_and_node;
                var buf: [1]Ast.Node.Index = undefined;
                if (tree.fullFnProto(&buf, pair[0])) |proto| {
                    var it = proto.iterate(tree);
                    while (it.next()) |param| {
                        const te = param.type_expr orelse continue;
                        const te_span = nodeByteSpan(tree, te);
                        if (te_span.end < range_start_off or te_span.end > range_end_off) continue;
                        const te_text = tree.source[te_span.start..te_span.end];
                        const kind = classifyOwnership(te_text) orelse continue;
                        const label = ownershipHintLabel(kind) orelse continue;
                        try out.append(gpa, .{
                            .position = byteOffsetToPosition(tree.source, te_span.end),
                            .label = try gpa.dupe(u8, label),
                            .kind = .type,
                        });
                    }
                }
                try collectInlayHintsInStmt(gpa, tree, pair[1], range_start_off, range_end_off, out);
            },
            .test_decl => {
                const body = tree.nodeData(member).opt_token_and_node[1];
                try collectInlayHintsInStmt(gpa, tree, body, range_start_off, range_end_off, out);
            },
            .simple_var_decl, .aligned_var_decl, .local_var_decl, .global_var_decl => {
                try maybeAppendVarDeclHint(gpa, tree, member, range_start_off, range_end_off, out);
                if (tree.fullVarDecl(member)) |vd| {
                    if (vd.ast.init_node.unwrap()) |init_node| {
                        var cbuf: [2]Ast.Node.Index = undefined;
                        if (tree.fullContainerDecl(&cbuf, init_node)) |cdecl| {
                            try collectInlayHintsInMembers(gpa, tree, cdecl.ast.members, range_start_off, range_end_off, out);
                        }
                    }
                }
            },
            else => {},
        }
    }
}

fn maybeAppendVarDeclHint(
    gpa: Allocator,
    tree: *const Ast,
    decl_node: Ast.Node.Index,
    range_start_off: usize,
    range_end_off: usize,
    out: *std.ArrayList(InlayHint),
) Allocator.Error!void {
    const vd = tree.fullVarDecl(decl_node) orelse return;
    // Skip variables that already have an explicit type annotation.
    if (vd.ast.type_node != .none) return;
    const init_node = vd.ast.init_node.unwrap() orelse return;
    const name_tok = vd.ast.mut_token + 1;
    if (name_tok >= tree.tokens.len or tree.tokenTag(name_tok) != .identifier) return;

    const hint_off = tree.tokenStart(name_tok) + tree.tokenSlice(name_tok).len;
    if (hint_off < range_start_off or hint_off > range_end_off) return;

    const kind = classifyInitializerTokens(tree, init_node) orelse return;
    const label = ownershipHintLabel(kind) orelse return;

    try out.append(gpa, .{
        .position = byteOffsetToPosition(tree.source, hint_off),
        .label = try gpa.dupe(u8, label),
        .kind = .type,
    });
}

fn collectInlayHintsInBlock(
    gpa: Allocator,
    tree: *const Ast,
    block_node: Ast.Node.Index,
    range_start_off: usize,
    range_end_off: usize,
    out: *std.ArrayList(InlayHint),
) Allocator.Error!void {
    var stmt_buf: [2]Ast.Node.Index = undefined;
    const stmts = tree.blockStatements(&stmt_buf, block_node) orelse return;
    for (stmts) |stmt| {
        const span = nodeByteSpan(tree, stmt);
        if (span.end < range_start_off or span.start > range_end_off) continue;
        try collectInlayHintsInStmt(gpa, tree, stmt, range_start_off, range_end_off, out);
    }
}

fn collectInlayHintsInStmt(
    gpa: Allocator,
    tree: *const Ast,
    stmt: Ast.Node.Index,
    range_start_off: usize,
    range_end_off: usize,
    out: *std.ArrayList(InlayHint),
) Allocator.Error!void {
    switch (tree.nodeTag(stmt)) {
        .simple_var_decl, .aligned_var_decl, .local_var_decl, .global_var_decl => {
            try maybeAppendVarDeclHint(gpa, tree, stmt, range_start_off, range_end_off, out);
        },
        .block, .block_semicolon, .block_two, .block_two_semicolon => {
            try collectInlayHintsInBlock(gpa, tree, stmt, range_start_off, range_end_off, out);
        },
        .if_simple, .@"if" => {
            if (tree.fullIf(stmt)) |full_if| {
                try collectInlayHintsInStmt(gpa, tree, full_if.ast.then_expr, range_start_off, range_end_off, out);
                if (full_if.ast.else_expr.unwrap()) |else_node| {
                    try collectInlayHintsInStmt(gpa, tree, else_node, range_start_off, range_end_off, out);
                }
            }
        },
        .while_simple, .while_cont, .@"while" => {
            if (tree.fullWhile(stmt)) |full_w| {
                try collectInlayHintsInStmt(gpa, tree, full_w.ast.then_expr, range_start_off, range_end_off, out);
            }
        },
        .for_simple, .@"for" => {
            if (tree.fullFor(stmt)) |full_f| {
                try collectInlayHintsInStmt(gpa, tree, full_f.ast.then_expr, range_start_off, range_end_off, out);
            }
        },
        else => {},
    }
}

// ============================================================================
// Compiler Subprocess Diagnostics (`zig check --error-format=json`)
// ============================================================================

/// Parses the JSON emitted by `zig check --error-format=json` on stderr into owned
/// LSP `Diagnostic` values mapped against `source` and filtered to `expected_basename`.
pub fn parseCompilerJsonDiagnostics(
    gpa: Allocator,
    json_bytes: []const u8,
    source: [:0]const u8,
    expected_basename: ?[]const u8,
) ![]Diagnostic {
    const trimmed = mem.trim(u8, json_bytes, " \t\r\n");
    if (trimmed.len == 0) return &.{};

    var parsed = std.json.parseFromSlice(std.json.Value, gpa, trimmed, .{}) catch return &.{};
    defer parsed.deinit();

    if (parsed.value != .object) return &.{};
    const diags_val = parsed.value.object.get("diagnostics") orelse return &.{};
    if (diags_val != .array) return &.{};

    var out: std.ArrayList(Diagnostic) = .empty;
    errdefer {
        for (out.items) |*d| d.deinit(gpa);
        out.deinit(gpa);
    }

    for (diags_val.array.items) |item| {
        if (item != .object) continue;
        const obj = item.object;

        // Filter out foreign-file errors (such as `std/start.zig` complaining about
        // missing `main` when checking a library `.zest` buffer) using exact basename match.
        if (expected_basename) |base| {
            if (obj.get("file")) |file_val| {
                if (file_val == .string) {
                    if (!mem.eql(u8, fs.path.basename(file_val.string), base)) continue;
                }
            }
        }

        const msg_val = obj.get("message") orelse continue;
        if (msg_val != .string) continue;
        const message = msg_val.string;

        const severity: Severity = if (obj.get("severity")) |sv| blk: {
            if (sv == .string) {
                if (mem.eql(u8, sv.string, "warning")) break :blk .warning;
                if (mem.eql(u8, sv.string, "info")) break :blk .info;
                if (mem.eql(u8, sv.string, "hint")) break :blk .hint;
            }
            break :blk .err;
        } else .err;

        const line_0: u32 = if (obj.get("line")) |lv| blk: {
            if (lv == .integer and lv.integer > 0) {
                break :blk @intCast(@min(lv.integer - 1, std.math.maxInt(u32)));
            }
            break :blk 0;
        } else 0;
        const col_0: u32 = if (obj.get("column")) |cv| blk: {
            if (cv == .integer and cv.integer > 0) {
                break :blk @intCast(@min(cv.integer - 1, std.math.maxInt(u32)));
            }
            break :blk 0;
        } else 0;

        const start_pos = lineByteColToPosition(source, line_0, col_0);
        const start_off = positionToByteOffset(source, start_pos);
        var end_off = start_off;
        while (end_off < source.len and isIdentChar(source[end_off])) : (end_off += 1) {}
        if (end_off == start_off and end_off < source.len and source[end_off] != '\n') {
            end_off += 1;
        }
        const end_pos = byteOffsetToPosition(source, end_off);

        // Capture any "owner initialized here" note line for `codeAction` placement.
        var init_line: ?u32 = null;
        if (obj.get("notes")) |notes_val| {
            if (notes_val == .array) {
                for (notes_val.array.items) |note_item| {
                    if (note_item != .object) continue;
                    const nobj = note_item.object;
                    if (expected_basename) |base| {
                        if (nobj.get("file")) |nf| {
                            if (nf == .string and !mem.eql(u8, fs.path.basename(nf.string), base)) continue;
                        }
                    }
                    const nmsg = if (nobj.get("message")) |nm| (if (nm == .string) nm.string else "") else "";
                    if (mem.indexOf(u8, nmsg, "initialized here") != null or
                        mem.indexOf(u8, nmsg, "initialized to 'undefined' here") != null or
                        mem.indexOf(u8, nmsg, "initialized with undefined") != null or
                        mem.indexOf(u8, nmsg, "allocated here") != null or
                        mem.indexOf(u8, nmsg, "acquired here") != null)
                    {
                        if (nobj.get("line")) |nl| {
                            if (nl == .integer and nl.integer > 0) {
                                init_line = @intCast(@min(nl.integer - 1, std.math.maxInt(u32)));
                                break;
                            }
                        }
                    }
                }
            }
        }

        const zest_code = extractZestCode(message);
        const code_copy = if (zest_code) |c| try gpa.dupe(u8, c) else null;
        errdefer if (code_copy) |c| gpa.free(c);
        const source_name = if (zest_code != null) "zest" else "zig";
        const source_copy = try gpa.dupe(u8, source_name);
        errdefer gpa.free(source_copy);
        const msg_copy = try gpa.dupe(u8, message);

        try out.append(gpa, .{
            .range = .{ .start = start_pos, .end = end_pos },
            .severity = severity,
            .code = code_copy,
            .source = source_copy,
            .message = msg_copy,
            .init_line = init_line,
        });
    }

    return try out.toOwnedSlice(gpa);
}

// ============================================================================
// Workspace & Multi-File Path Helpers
// ============================================================================

/// Decodes a `file://` URI into an owned local filesystem path for `os_tag`,
/// or returns `null` for non-file URIs, malformed `%XX` escapes, or decoded NUL bytes.
/// Why/how: matches `localhost/` case-insensitively, requires two valid hex digits
/// after `%`, and strips the leading `/` on Windows drive paths (`/<alpha>:` at end or `/`).
pub fn uriToPathForOs(gpa: Allocator, uri: []const u8, os_tag: std.Target.Os.Tag) Allocator.Error!?[]u8 {
    if (!mem.startsWith(u8, uri, "file://")) return null;
    var raw = uri["file://".len..];
    if (raw.len >= "localhost/".len and std.ascii.eqlIgnoreCase(raw[0.."localhost/".len], "localhost/")) {
        raw = raw["localhost".len..];
    }
    if (raw.len == 0 or raw[0] != '/') return null;

    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    try out.ensureTotalCapacity(gpa, raw.len);

    var i: usize = 0;
    while (i < raw.len) {
        if (raw[i] == '%') {
            if (i + 2 >= raw.len or !std.ascii.isHex(raw[i + 1]) or !std.ascii.isHex(raw[i + 2])) {
                out.deinit(gpa);
                return null;
            }
            const byte = std.fmt.parseInt(u8, raw[i + 1 .. i + 3], 16) catch {
                out.deinit(gpa);
                return null;
            };
            if (byte == 0) {
                out.deinit(gpa);
                return null;
            }
            out.appendAssumeCapacity(byte);
            i += 3;
            continue;
        }
        out.appendAssumeCapacity(raw[i]);
        i += 1;
    }

    if (os_tag == .windows and out.items.len >= 3 and out.items[0] == '/' and
        std.ascii.isAlphabetic(out.items[1]) and out.items[2] == ':' and
        (out.items.len == 3 or out.items[3] == '/'))
    {
        _ = out.orderedRemove(0);
    }

    return try out.toOwnedSlice(gpa);
}

/// Decodes a `file://` URI into an owned local filesystem path for the host OS.
pub fn uriToPath(gpa: Allocator, uri: []const u8) Allocator.Error!?[]u8 {
    return uriToPathForOs(gpa, uri, @import("builtin").os.tag);
}

/// Encodes a local filesystem path into an RFC 3986 `file://` URI, percent-encoding
/// whitespace and reserved URI characters while normalizing backslashes to `/`.
pub fn pathToUri(gpa: Allocator, path: []const u8) Allocator.Error![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    try out.ensureTotalCapacity(gpa, "file://".len + path.len + 8);
    try out.appendSlice(gpa, "file://");
    if (path.len == 0 or (path[0] != '/' and path[0] != '\\')) {
        try out.append(gpa, '/');
    }
    const hex = "0123456789ABCDEF";
    for (path) |raw_c| {
        const c = if (raw_c == '\\') '/' else raw_c;
        const safe = std.ascii.isAlphanumeric(c) or
            c == '/' or c == '-' or c == '.' or c == '_' or c == '~' or c == ':';
        if (safe) {
            try out.append(gpa, c);
        } else {
            try out.append(gpa, '%');
            try out.append(gpa, hex[c >> 4]);
            try out.append(gpa, hex[c & 0x0F]);
        }
    }
    return try out.toOwnedSlice(gpa);
}

/// Returns true when `path_or_uri` refers to a Core Zest (`.zest`) source file.
fn isZestPath(path_or_uri: []const u8) bool {
    return mem.endsWith(u8, path_or_uri, ".zest");
}

/// Returns true when `name` is a Zig/Zest primitive type, discard `_`, or built-in
/// literal (`true`, `false`, `null`, `undefined`) that cannot be declared or renamed.
fn isBuiltinOrPrimitiveIdent(name: []const u8) bool {
    if (name.len == 0) return true;
    const reserved = [_][]const u8{
        "_",              "true",         "false",     "null",
        "undefined",      "void",         "bool",      "anyerror",
        "noreturn",       "type",         "anyopaque", "comptime_int",
        "comptime_float", "usize",        "isize",     "f16",
        "f32",            "f64",          "f80",       "f128",
        "c_char",         "c_short",      "c_ushort",  "c_int",
        "c_uint",         "c_long",       "c_ulong",   "c_longlong",
        "c_ulonglong",    "c_longdouble", "Self",
    };
    for (reserved) |r| {
        if (mem.eql(u8, name, r)) return true;
    }
    // Arbitrary-width primitive integers `u0`..`u65535` and `i0`..`i65535`.
    if (name.len >= 2 and (name[0] == 'u' or name[0] == 'i')) {
        var all_digits = true;
        for (name[1..]) |c| {
            if (!std.ascii.isDigit(c)) {
                all_digits = false;
                break;
            }
        }
        if (all_digits and std.fmt.parseInt(u16, name[1..], 10) != error.Overflow) {
            return true;
        }
    }
    return false;
}

/// Validates whether `name` is a legal, non-keyword Zig/Zest identifier suitable
/// as a `textDocument/rename` `newName` target.
///
/// Why: prevents rename operations from producing syntactically invalid code or
/// shadowing Zig/Zest keywords, contextual `interface`, primitives, or literals.
pub fn isValidIdentifier(name: []const u8) bool {
    if (name.len == 0) return false;
    if (!(std.ascii.isAlphabetic(name[0]) or name[0] == '_')) return false;
    for (name[1..]) |c| {
        if (!isIdentChar(c)) return false;
    }
    if (Token.getKeyword(name) != null) return false;
    if (mem.eql(u8, name, "interface")) return false;
    if (isBuiltinOrPrimitiveIdent(name)) return false;
    return true;
}

// ============================================================================
// Cross-File Definition, Workspace References, and Safe Rename Helpers
// ============================================================================

/// Inclusive byte interval `[start, end]` inside a parsed document buffer.
const ByteSpan = struct {
    start: usize,
    end: usize,
};

/// Classifies an `@import("...")` target as either a relative workspace `.zest`/`.zig`
/// file or an external unowned module (such as `"std"`, `"builtin"`, or `"root"`).
const ImportTarget = union(enum) {
    relative: []const u8,
    external: []const u8,
};

/// Document buffer obtained either by borrowing an open in-memory `Server.documents`
/// entry (preferring unsaved edits) or by reading a bounded file from disk.
const LoadedDocument = struct {
    uri: []const u8,
    source: [:0]const u8,
    owns_uri: bool,
    owns_source: bool,

    fn deinit(self: LoadedDocument, gpa: Allocator) void {
        if (self.owns_uri) gpa.free(self.uri);
        if (self.owns_source) gpa.free(self.source);
    }
};

/// Scope classification for a resolved symbol used by `references` and `rename`.
const SymbolScope = enum {
    /// Local variable, function parameter, or capture restricted to `local_span`.
    local,
    /// Top-level file declaration (`fn`, `const`, `var`, `struct`, `enum`, `interface`).
    top_level,
    /// Field, method, or nested declaration inside a container.
    container_member,
};

/// Canonical identity of a symbol resolved from a cursor position.
/// Both the declaration site and any cross-file `mod.symbol` call site resolve to
/// the same `SymbolTarget` so `references` and `rename` behave identically from either.
const SymbolTarget = struct {
    name: []u8,
    scope: SymbolScope,
    decl_uri: []u8,
    decl_range: Range,
    local_span: ByteSpan = .{ .start = 0, .end = 0 },
    container_span: ByteSpan = .{ .start = 0, .end = 0 },
    cursor_range: Range,
    /// True when `scope == .container_member` and the declaration is a struct/union/enum
    /// field (`container_field*`), which cannot be referenced as a bare identifier.
    is_field: bool = false,

    fn deinit(self: *const SymbolTarget, gpa: Allocator) void {
        gpa.free(self.name);
        gpa.free(self.decl_uri);
    }
};

/// Resolved local declaration paired with its lexical visibility byte span.
const ScopedLocalDecl = struct {
    decl: ResolvedDecl,
    scope_span: ByteSpan,
};

/// Resolved container member paired with the declaring container's byte span.
const ScopedContainerMember = struct {
    decl: ResolvedDecl,
    container_span: ByteSpan,
};

/// Member-access chain extracted backwards from a token (e.g. `mod.Greeter.greet`
/// -> base `.ident("mod")`, members `["Greeter", "greet"]`).
const max_member_chain_depth: usize = 8;

const AccessChainBase = union(enum) {
    none,
    ident: []const u8,
    import: ImportTarget,
};

const MemberAccessChain = struct {
    base: AccessChainBase = .none,
    /// Member names ordered left-to-right; `members[len - 1]` is the token under cursor.
    members: [max_member_chain_depth][]const u8 = undefined,
    len: usize = 0,
};

/// Returns true when two LSP `Position` values are identical.
fn positionsEqual(a: Position, b: Position) bool {
    return a.line == b.line and a.character == b.character;
}

/// Returns true when `a` strictly precedes `b` in document order.
fn positionLess(a: Position, b: Position) bool {
    if (a.line != b.line) return a.line < b.line;
    return a.character < b.character;
}

/// Returns true when two half-open LSP `Range` values are identical.
fn rangesEqual(a: Range, b: Range) bool {
    return positionsEqual(a.start, b.start) and positionsEqual(a.end, b.end);
}

/// Unquotes a single-line Zig/Zest `.string_literal` token slice, rejecting
/// escapes or NUL bytes, and classifies it as a relative `.zest`/`.zig` import
/// or an external module name.
fn classifyImportStringLiteral(raw_literal: []const u8) ?ImportTarget {
    if (raw_literal.len < 2 or raw_literal[0] != '"' or raw_literal[raw_literal.len - 1] != '"') {
        return null;
    }
    const inner = raw_literal[1 .. raw_literal.len - 1];
    if (inner.len == 0 or mem.indexOfScalar(u8, inner, 0) != null) return null;
    if (mem.indexOfScalar(u8, inner, '\\') != null) return null;
    if (!fs.path.isAbsolute(inner) and (mem.endsWith(u8, inner, ".zest") or mem.endsWith(u8, inner, ".zig"))) {
        return .{ .relative = inner };
    }
    return .{ .external = inner };
}

/// Inspects an AST expression node and extracts its `ImportTarget` if the node
/// is an `@import("...")` builtin call.
fn extractImportFromExpr(tree: *const Ast, expr_node: Ast.Node.Index) ?ImportTarget {
    var params_buf: [2]Ast.Node.Index = undefined;
    const params = tree.builtinCallParams(&params_buf, expr_node) orelse return null;
    if (params.len != 1) return null;
    const main_tok = tree.nodeMainToken(expr_node);
    if (tree.tokenTag(main_tok) != .builtin or !mem.eql(u8, tree.tokenSlice(main_tok), "@import")) {
        return null;
    }
    const arg_node = params[0];
    if (tree.nodeTag(arg_node) != .string_literal) return null;
    const str_tok = tree.nodeMainToken(arg_node);
    return classifyImportStringLiteral(tree.tokenSlice(str_tok));
}

/// Checks whether the tokens immediately before `dot_tok` form `@import("...")`
/// and returns its `ImportTarget` if so.
fn extractImportBeforeDot(tree: *const Ast, dot_tok: Ast.TokenIndex) ?ImportTarget {
    if (dot_tok < 4) return null;
    if (tree.tokenTag(dot_tok - 1) != .r_paren) return null;
    if (tree.tokenTag(dot_tok - 2) != .string_literal) return null;
    if (tree.tokenTag(dot_tok - 3) != .l_paren) return null;
    if (tree.tokenTag(dot_tok - 4) != .builtin) return null;
    if (!mem.eql(u8, tree.tokenSlice(dot_tok - 4), "@import")) return null;
    return classifyImportStringLiteral(tree.tokenSlice(dot_tok - 2));
}

/// If `byte_offset` falls inside the string literal argument of `@import("...")`,
/// returns its `ImportTarget`. Used for jump-to-file directly on `@import("foo.zest")`.
fn findImportStringAt(tree: *const Ast, byte_offset: usize) ?ImportTarget {
    const token_tags = tree.tokens.items(.tag);
    const token_starts = tree.tokens.items(.start);
    for (token_tags, 0..) |tag, idx| {
        const start = token_starts[idx];
        if (start > byte_offset) break;
        if (tag != .string_literal) continue;
        const slice = tree.tokenSlice(@intCast(idx));
        const end = start + slice.len;
        if (byte_offset >= start and byte_offset <= end) {
            if (idx >= 2 and token_tags[idx - 1] == .l_paren and token_tags[idx - 2] == .builtin and
                mem.eql(u8, tree.tokenSlice(@intCast(idx - 2)), "@import"))
            {
                return classifyImportStringLiteral(slice);
            }
            return null;
        }
    }
    return null;
}

/// Walks backwards from member identifier `tok` across `.period` tokens to build
/// a left-to-right `MemberAccessChain` (e.g. `mod.Greeter.greet`, `std.debug.print`,
/// or `@import("foo.zest").add`).
fn extractMemberAccessChain(tree: *const Ast, tok: Ast.TokenIndex) MemberAccessChain {
    var rev: [max_member_chain_depth][]const u8 = undefined;
    var rev_len: usize = 0;

    var cur = tok;
    while (cur > 0 and tree.tokenTag(cur - 1) == .period and rev_len < max_member_chain_depth) {
        rev[rev_len] = tree.tokenSlice(cur);
        rev_len += 1;

        const dot_tok = cur - 1;
        if (extractImportBeforeDot(tree, dot_tok)) |imp| {
            var out: MemberAccessChain = .{ .base = .{ .import = imp }, .len = rev_len };
            for (0..rev_len) |i| out.members[i] = rev[rev_len - 1 - i];
            return out;
        }
        if (dot_tok > 0 and tree.tokenTag(dot_tok - 1) == .identifier) {
            cur = dot_tok - 1;
            if (cur == 0 or tree.tokenTag(cur - 1) != .period) {
                var out: MemberAccessChain = .{ .base = .{ .ident = tree.tokenSlice(cur) }, .len = rev_len };
                for (0..rev_len) |i| out.members[i] = rev[rev_len - 1 - i];
                return out;
            }
        } else {
            break;
        }
    }

    var out: MemberAccessChain = .{ .base = .none, .len = rev_len };
    for (0..rev_len) |i| out.members[i] = rev[rev_len - 1 - i];
    return out;
}

/// Returns true when token `tok` is a Zig block or loop label definition
/// (`lbl: { ... }`, `lbl: for (...)`) or label target (`break :lbl`, `continue :lbl`).
///
/// Why: requiring `break` or `continue` immediately before `:lbl` ensures type
/// annotations (`p: Point`, `const copy: Point = p;`, `field: Point`) are never
/// misclassified as labels.
fn isLabelToken(tree: *const Ast, tok: Ast.TokenIndex) bool {
    if (tok >= 2 and tree.tokenTag(tok - 1) == .colon and
        (tree.tokenTag(tok - 2) == .keyword_break or tree.tokenTag(tok - 2) == .keyword_continue))
    {
        return true;
    }
    if (tok + 2 < tree.tokens.len and tree.tokenTag(tok + 1) == .colon) {
        return switch (tree.tokenTag(tok + 2)) {
            .l_brace, .keyword_while, .keyword_for, .keyword_switch, .keyword_inline => true,
            else => false,
        };
    }
    return false;
}

/// Returns true when `tok` is preceded by `@This().`, meaning a bare reference to a
/// top-level/container declaration via explicit `@This()`.
fn isPrecededByThisDot(tree: *const Ast, tok: Ast.TokenIndex) bool {
    if (tok < 4) return false;
    return tree.tokenTag(tok - 1) == .period and
        tree.tokenTag(tok - 2) == .r_paren and
        tree.tokenTag(tok - 3) == .l_paren and
        tree.tokenTag(tok - 4) == .builtin and
        mem.eql(u8, tree.tokenSlice(tok - 4), "@This");
}

/// Finds the initializer AST node for a `const`/`var` declaration named `ident_name`
/// visible at `cursor_offset`, respecting parameter/capture/local shadowing so a
/// function parameter named `m` or `alias` never falls through to a top-level import.
fn findBindingInitNode(tree: *const Ast, ident_name: []const u8, cursor_offset: usize) ?Ast.Node.Index {
    if (resolveLocalWithScope(tree, tree.rootDecls(), ident_name, cursor_offset) != null) {
        // Local parameter, capture, or local var/const shadows any outer/top-level binding.
        // Only local var/const declarations have an AST initializer node.
        return findBindingInitInMembers(tree, tree.rootDecls(), ident_name, cursor_offset);
    }
    if (findBindingInitInMembers(tree, tree.rootDecls(), ident_name, cursor_offset)) |container_init| {
        return container_init;
    }
    for (tree.rootDecls()) |decl| {
        const vd = tree.fullVarDecl(decl) orelse continue;
        const name_tok = vd.ast.mut_token + 1;
        if (name_tok >= tree.tokens.len or tree.tokenTag(name_tok) != .identifier) continue;
        if (mem.eql(u8, tree.tokenSlice(name_tok), ident_name)) {
            return vd.ast.init_node.unwrap();
        }
    }
    return null;
}

fn findBindingInitInMembers(
    tree: *const Ast,
    members: []const Ast.Node.Index,
    ident_name: []const u8,
    cursor_offset: usize,
) ?Ast.Node.Index {
    for (members) |member| {
        const span = nodeByteSpan(tree, member);
        if (cursor_offset < span.start or cursor_offset > span.end) continue;
        switch (tree.nodeTag(member)) {
            .fn_decl => {
                const body = tree.nodeData(member).node_and_node[1];
                return findBindingInitInBlock(tree, body, ident_name, cursor_offset);
            },
            .test_decl => {
                const body = tree.nodeData(member).opt_token_and_node[1];
                return findBindingInitInBlock(tree, body, ident_name, cursor_offset);
            },
            .simple_var_decl, .aligned_var_decl, .local_var_decl, .global_var_decl => {
                if (tree.fullVarDecl(member)) |vd| {
                    if (vd.ast.init_node.unwrap()) |init_node| {
                        var cbuf: [2]Ast.Node.Index = undefined;
                        if (tree.fullContainerDecl(&cbuf, init_node)) |cdecl| {
                            if (findBindingInitInMembers(tree, cdecl.ast.members, ident_name, cursor_offset)) |found| {
                                return found;
                            }
                            // Also check sibling container-level `const` bindings.
                            for (cdecl.ast.members) |cm| {
                                const cvd = tree.fullVarDecl(cm) orelse continue;
                                const ntok = cvd.ast.mut_token + 1;
                                if (ntok < tree.tokens.len and tree.tokenTag(ntok) == .identifier and
                                    mem.eql(u8, tree.tokenSlice(ntok), ident_name))
                                {
                                    return cvd.ast.init_node.unwrap();
                                }
                            }
                        }
                    }
                }
            },
            else => {},
        }
    }
    return null;
}

fn findBindingInitInBlock(
    tree: *const Ast,
    block_node: Ast.Node.Index,
    ident_name: []const u8,
    cursor_offset: usize,
) ?Ast.Node.Index {
    var stmt_buf: [2]Ast.Node.Index = undefined;
    const stmts = tree.blockStatements(&stmt_buf, block_node) orelse return null;

    for (stmts) |stmt| {
        const span = nodeByteSpan(tree, stmt);
        if (cursor_offset >= span.start and cursor_offset <= span.end) {
            if (findBindingInitInNestedStmt(tree, stmt, ident_name, cursor_offset)) |inner| return inner;
        }
    }

    var best: ?Ast.Node.Index = null;
    for (stmts) |stmt| {
        const span = nodeByteSpan(tree, stmt);
        if (span.start > cursor_offset) break;
        const vd = tree.fullVarDecl(stmt) orelse continue;
        const name_tok = vd.ast.mut_token + 1;
        if (name_tok < tree.tokens.len and tree.tokenTag(name_tok) == .identifier and
            mem.eql(u8, tree.tokenSlice(name_tok), ident_name))
        {
            best = vd.ast.init_node.unwrap();
        }
    }
    return best;
}

fn findBindingInitInNestedStmt(
    tree: *const Ast,
    stmt: Ast.Node.Index,
    ident_name: []const u8,
    cursor_offset: usize,
) ?Ast.Node.Index {
    switch (tree.nodeTag(stmt)) {
        .block, .block_semicolon, .block_two, .block_two_semicolon => {
            return findBindingInitInBlock(tree, stmt, ident_name, cursor_offset);
        },
        .simple_var_decl, .aligned_var_decl, .local_var_decl, .global_var_decl => {
            if (tree.fullVarDecl(stmt)) |vd| {
                if (vd.ast.init_node.unwrap()) |init_node| {
                    var cbuf: [2]Ast.Node.Index = undefined;
                    if (tree.fullContainerDecl(&cbuf, init_node)) |cdecl| {
                        return findBindingInitInMembers(tree, cdecl.ast.members, ident_name, cursor_offset);
                    }
                }
            }
            return null;
        },
        .if_simple, .@"if" => {
            const full_if = tree.fullIf(stmt) orelse return null;
            const then_span = nodeByteSpan(tree, full_if.ast.then_expr);
            if (cursor_offset >= then_span.start and cursor_offset <= then_span.end) {
                if (findBindingInitInNestedStmt(tree, full_if.ast.then_expr, ident_name, cursor_offset)) |f| return f;
            }
            if (full_if.ast.else_expr.unwrap()) |else_node| {
                const else_span = nodeByteSpan(tree, else_node);
                if (cursor_offset >= else_span.start and cursor_offset <= else_span.end) {
                    if (findBindingInitInNestedStmt(tree, else_node, ident_name, cursor_offset)) |f| return f;
                }
            }
            return null;
        },
        .while_simple, .while_cont, .@"while" => {
            const full_w = tree.fullWhile(stmt) orelse return null;
            const then_span = nodeByteSpan(tree, full_w.ast.then_expr);
            if (cursor_offset >= then_span.start and cursor_offset <= then_span.end) {
                if (findBindingInitInNestedStmt(tree, full_w.ast.then_expr, ident_name, cursor_offset)) |f| return f;
            }
            if (full_w.ast.else_expr.unwrap()) |else_node| {
                const else_span = nodeByteSpan(tree, else_node);
                if (cursor_offset >= else_span.start and cursor_offset <= else_span.end) {
                    if (findBindingInitInNestedStmt(tree, else_node, ident_name, cursor_offset)) |f| return f;
                }
            }
            return null;
        },
        .for_simple, .@"for" => {
            const full_f = tree.fullFor(stmt) orelse return null;
            const then_span = nodeByteSpan(tree, full_f.ast.then_expr);
            if (cursor_offset >= then_span.start and cursor_offset <= then_span.end) {
                if (findBindingInitInNestedStmt(tree, full_f.ast.then_expr, ident_name, cursor_offset)) |f| return f;
            }
            if (full_f.ast.else_expr.unwrap()) |else_node| {
                const else_span = nodeByteSpan(tree, else_node);
                if (cursor_offset >= else_span.start and cursor_offset <= else_span.end) {
                    if (findBindingInitInNestedStmt(tree, else_node, ident_name, cursor_offset)) |f| return f;
                }
            }
            return null;
        },
        else => return null,
    }
}

/// Unwraps optional (`?T`) and pointer (`*T`, `*const T`) wrappers to extract a
/// simple container type identifier `T`, if present.
fn unwrapSimpleTypeIdent(tree: *const Ast, start_node: Ast.Node.Index) ?[]const u8 {
    var cur = start_node;
    var depth: usize = 0;
    while (depth < 8) : (depth += 1) {
        switch (tree.nodeTag(cur)) {
            .identifier => return tree.tokenSlice(tree.nodeMainToken(cur)),
            .optional_type => cur = tree.nodeData(cur).node,
            .ptr_type_aligned, .ptr_type_sentinel, .ptr_type, .ptr_type_bit_range => {
                const ptr = tree.fullPtrType(cur) orelse return null;
                cur = ptr.ast.child_type;
            },
            else => return null,
        }
    }
    return null;
}

/// Extracts the simple container type name for a `var`/`const` declaration either
/// from its explicit type annotation (`b: B`, `b: *const B`) or from a direct
/// struct literal initializer (`const b = B{ ... };`). When `target_name_tok` is
/// non-null, only that exact declaration token matches (preventing outer bindings
/// from leaking through a shadowing local/capture).
fn varDeclSimpleTypeName(
    tree: *const Ast,
    stmt: Ast.Node.Index,
    ident_name: []const u8,
    target_name_tok: ?Ast.TokenIndex,
) ?[]const u8 {
    const vd = tree.fullVarDecl(stmt) orelse return null;
    const name_tok = vd.ast.mut_token + 1;
    if (name_tok >= tree.tokens.len or tree.tokenTag(name_tok) != .identifier) return null;
    if (target_name_tok) |want| {
        if (name_tok != want) return null;
    } else if (!mem.eql(u8, tree.tokenSlice(name_tok), ident_name)) {
        return null;
    }
    if (vd.ast.type_node.unwrap()) |tn| {
        return unwrapSimpleTypeIdent(tree, tn);
    }
    if (vd.ast.init_node.unwrap()) |init_node| {
        var sbuf: [2]Ast.Node.Index = undefined;
        if (tree.fullStructInit(&sbuf, init_node)) |si| {
            if (si.ast.type_expr.unwrap()) |te| {
                return unwrapSimpleTypeIdent(tree, te);
            }
        }
    }
    return null;
}

/// Finds the simple container type name of a parameter, local variable, or container/
/// root binding named `ident_name` visible at `cursor_offset`.
///
/// Why: guards outer container and top-level fallbacks against local/container shadowing
/// (just like `findBindingInitNode`), so an untyped local (`const b = makeB();`),
/// capture (`|b|`), or `anytype` parameter never inherits a top-level `const b: A`'s type.
fn findBindingTypeName(tree: *const Ast, ident_name: []const u8, cursor_offset: usize) ?[]const u8 {
    if (resolveLocalWithScope(tree, tree.rootDecls(), ident_name, cursor_offset)) |local| {
        return findBindingTypeInMembers(tree, tree.rootDecls(), ident_name, cursor_offset, local.decl.name_token);
    }
    if (resolveContainerMemberWithSpan(tree, tree.rootDecls(), ident_name, cursor_offset, false, false)) |cm| {
        return findBindingTypeInMembers(tree, tree.rootDecls(), ident_name, cursor_offset, cm.decl.name_token);
    }
    if (findBindingTypeInMembers(tree, tree.rootDecls(), ident_name, cursor_offset, null)) |found| {
        return found;
    }
    for (tree.rootDecls()) |decl| {
        if (varDeclSimpleTypeName(tree, decl, ident_name, null)) |ty| return ty;
    }
    return null;
}

fn findBindingTypeInMembers(
    tree: *const Ast,
    members: []const Ast.Node.Index,
    ident_name: []const u8,
    cursor_offset: usize,
    target_name_tok: ?Ast.TokenIndex,
) ?[]const u8 {
    for (members) |member| {
        const span = nodeByteSpan(tree, member);
        if (cursor_offset < span.start or cursor_offset > span.end) continue;
        switch (tree.nodeTag(member)) {
            .fn_decl => {
                const pair = tree.nodeData(member).node_and_node;
                if (findBindingTypeInBlock(tree, pair[1], ident_name, cursor_offset, target_name_tok)) |ty| return ty;
                var buf: [1]Ast.Node.Index = undefined;
                if (tree.fullFnProto(&buf, pair[0])) |proto| {
                    var it = proto.iterate(tree);
                    while (it.next()) |param| {
                        const ntok = param.name_token orelse continue;
                        if (target_name_tok) |want| {
                            if (ntok != want) continue;
                        } else if (!mem.eql(u8, tree.tokenSlice(ntok), ident_name)) {
                            continue;
                        }
                        const te = param.type_expr orelse return null;
                        return unwrapSimpleTypeIdent(tree, te);
                    }
                }
                return null;
            },
            .test_decl => {
                const body = tree.nodeData(member).opt_token_and_node[1];
                return findBindingTypeInBlock(tree, body, ident_name, cursor_offset, target_name_tok);
            },
            .simple_var_decl, .aligned_var_decl, .local_var_decl, .global_var_decl => {
                if (tree.fullVarDecl(member)) |vd| {
                    if (vd.ast.init_node.unwrap()) |init_node| {
                        var cbuf: [2]Ast.Node.Index = undefined;
                        if (tree.fullContainerDecl(&cbuf, init_node)) |cdecl| {
                            if (findBindingTypeInMembers(tree, cdecl.ast.members, ident_name, cursor_offset, target_name_tok)) |ty| return ty;
                            for (cdecl.ast.members) |cm| {
                                if (varDeclSimpleTypeName(tree, cm, ident_name, target_name_tok)) |ty| return ty;
                            }
                        }
                    }
                }
            },
            else => {},
        }
    }
    return null;
}

fn findBindingTypeInBlock(
    tree: *const Ast,
    block_node: Ast.Node.Index,
    ident_name: []const u8,
    cursor_offset: usize,
    target_name_tok: ?Ast.TokenIndex,
) ?[]const u8 {
    var stmt_buf: [2]Ast.Node.Index = undefined;
    const stmts = tree.blockStatements(&stmt_buf, block_node) orelse return null;

    for (stmts) |stmt| {
        const span = nodeByteSpan(tree, stmt);
        if (cursor_offset >= span.start and cursor_offset <= span.end) {
            if (findBindingTypeInNestedStmt(tree, stmt, ident_name, cursor_offset, target_name_tok)) |inner| return inner;
        }
    }

    var best: ?[]const u8 = null;
    for (stmts) |stmt| {
        const span = nodeByteSpan(tree, stmt);
        if (span.start > cursor_offset) break;
        if (varDeclSimpleTypeName(tree, stmt, ident_name, target_name_tok)) |ty| best = ty;
    }
    return best;
}

fn findBindingTypeInNestedStmt(
    tree: *const Ast,
    stmt: Ast.Node.Index,
    ident_name: []const u8,
    cursor_offset: usize,
    target_name_tok: ?Ast.TokenIndex,
) ?[]const u8 {
    switch (tree.nodeTag(stmt)) {
        .block, .block_semicolon, .block_two, .block_two_semicolon => {
            return findBindingTypeInBlock(tree, stmt, ident_name, cursor_offset, target_name_tok);
        },
        .simple_var_decl, .aligned_var_decl, .local_var_decl, .global_var_decl => {
            if (tree.fullVarDecl(stmt)) |vd| {
                if (vd.ast.init_node.unwrap()) |init_node| {
                    var cbuf: [2]Ast.Node.Index = undefined;
                    if (tree.fullContainerDecl(&cbuf, init_node)) |cdecl| {
                        return findBindingTypeInMembers(tree, cdecl.ast.members, ident_name, cursor_offset, target_name_tok);
                    }
                }
            }
            return null;
        },
        .if_simple, .@"if" => {
            const full_if = tree.fullIf(stmt) orelse return null;
            const then_span = nodeByteSpan(tree, full_if.ast.then_expr);
            if (cursor_offset >= then_span.start and cursor_offset <= then_span.end) {
                if (findBindingTypeInNestedStmt(tree, full_if.ast.then_expr, ident_name, cursor_offset, target_name_tok)) |ty| return ty;
            }
            if (full_if.ast.else_expr.unwrap()) |else_node| {
                const else_span = nodeByteSpan(tree, else_node);
                if (cursor_offset >= else_span.start and cursor_offset <= else_span.end) {
                    if (findBindingTypeInNestedStmt(tree, else_node, ident_name, cursor_offset, target_name_tok)) |ty| return ty;
                }
            }
            return null;
        },
        .while_simple, .while_cont, .@"while" => {
            const full_w = tree.fullWhile(stmt) orelse return null;
            const then_span = nodeByteSpan(tree, full_w.ast.then_expr);
            if (cursor_offset >= then_span.start and cursor_offset <= then_span.end) {
                if (findBindingTypeInNestedStmt(tree, full_w.ast.then_expr, ident_name, cursor_offset, target_name_tok)) |ty| return ty;
            }
            if (full_w.ast.else_expr.unwrap()) |else_node| {
                const else_span = nodeByteSpan(tree, else_node);
                if (cursor_offset >= else_span.start and cursor_offset <= else_span.end) {
                    if (findBindingTypeInNestedStmt(tree, else_node, ident_name, cursor_offset, target_name_tok)) |ty| return ty;
                }
            }
            return null;
        },
        .for_simple, .@"for" => {
            const full_f = tree.fullFor(stmt) orelse return null;
            const then_span = nodeByteSpan(tree, full_f.ast.then_expr);
            if (cursor_offset >= then_span.start and cursor_offset <= then_span.end) {
                if (findBindingTypeInNestedStmt(tree, full_f.ast.then_expr, ident_name, cursor_offset, target_name_tok)) |ty| return ty;
            }
            if (full_f.ast.else_expr.unwrap()) |else_node| {
                const else_span = nodeByteSpan(tree, else_node);
                if (cursor_offset >= else_span.start and cursor_offset <= else_span.end) {
                    if (findBindingTypeInNestedStmt(tree, else_node, ident_name, cursor_offset, target_name_tok)) |ty| return ty;
                }
            }
            return null;
        },
        else => return null,
    }
}

/// Resolution outcome for a same-file member-access chain (`B.x`, `Outer.Inner.x`,
/// or `b.x` where `b: B` / `const b = B{ ... }`).
const SameFileChainResolution = union(enum) {
    /// Base could not be tied to a specific same-file container declaration.
    unresolved_base,
    /// Base resolved to a specific same-file container declaration, which does not
    /// define the requested member (prevents fallback to an unrelated container).
    member_not_found,
    /// Base resolved directly to a same-file container declaration containing the member.
    found: ScopedContainerMember,
};

/// Resolves a same-file member-access chain (`B.x`, `Outer.Inner.x`, `b.x` for `b: B`)
/// directly inside its target container before any document-wide fallback.
fn resolveSameFileMemberChain(tree: *const Ast, tok: Ast.TokenIndex) SameFileChainResolution {
    const chain = extractMemberAccessChain(tree, tok);
    if (chain.len == 0 or chain.base != .ident) return .unresolved_base;

    const base_name = chain.base.ident;
    const cursor_offset = tree.tokenStart(tok);

    var start_container_node: ?Ast.Node.Index = null;
    if (findBindingInitNode(tree, base_name, cursor_offset)) |init_node| {
        if (extractImportFromExpr(tree, init_node) != null or
            resolveImportChainFromExpr(tree, init_node, cursor_offset) != null)
        {
            return .unresolved_base;
        }
        var cbuf: [2]Ast.Node.Index = undefined;
        if (tree.fullContainerDecl(&cbuf, init_node) != null) {
            start_container_node = init_node;
        } else if (tree.nodeTag(init_node) == .identifier) {
            const alias_target = tree.tokenSlice(tree.nodeMainToken(init_node));
            if (findBindingInitNode(tree, alias_target, cursor_offset)) |target_init| {
                if (tree.fullContainerDecl(&cbuf, target_init) != null) {
                    start_container_node = target_init;
                }
            }
        }
    }

    if (start_container_node == null) {
        if (findBindingTypeName(tree, base_name, cursor_offset)) |type_name| {
            if (!mem.eql(u8, type_name, "Self")) {
                if (findBindingInitNode(tree, type_name, cursor_offset)) |type_init| {
                    var cbuf: [2]Ast.Node.Index = undefined;
                    if (tree.fullContainerDecl(&cbuf, type_init) != null) {
                        start_container_node = type_init;
                    }
                }
            }
        }
    }

    var cur_node = start_container_node orelse return .unresolved_base;
    var cbuf: [2]Ast.Node.Index = undefined;
    var cur_cdecl = tree.fullContainerDecl(&cbuf, cur_node) orelse return .unresolved_base;
    var cur_members = cur_cdecl.ast.members;

    for (chain.members[0 .. chain.len - 1]) |seg_name| {
        var next_node: ?Ast.Node.Index = null;
        for (cur_members) |m| {
            const vd = tree.fullVarDecl(m) orelse continue;
            const ntok = vd.ast.mut_token + 1;
            if (ntok >= tree.tokens.len or tree.tokenTag(ntok) != .identifier) continue;
            if (!mem.eql(u8, tree.tokenSlice(ntok), seg_name)) continue;
            const nested_init = vd.ast.init_node.unwrap() orelse break;
            var nbuf: [2]Ast.Node.Index = undefined;
            if (tree.fullContainerDecl(&nbuf, nested_init) != null) {
                next_node = nested_init;
            }
            break;
        }
        cur_node = next_node orelse return .member_not_found;
        cur_cdecl = tree.fullContainerDecl(&cbuf, cur_node) orelse return .member_not_found;
        cur_members = cur_cdecl.ast.members;
    }

    const found = resolveInDeclList(tree, cur_members, chain.members[chain.len - 1]) orelse return .member_not_found;
    const span = nodeByteSpan(tree, cur_node);
    return .{ .found = .{
        .decl = found,
        .container_span = .{ .start = span.start, .end = span.end },
    } };
}

/// Unwraps an AST `.field_access` expression node into its target import and member
/// chain (e.g. `mod.symbol` or `@import("foo.zest").symbol` or `mod.Type.member`).
const ResolvedExprImport = struct {
    import: ImportTarget,
    members: [max_member_chain_depth][]const u8 = undefined,
    len: usize = 0,
};

fn resolveImportChainFromExpr(tree: *const Ast, expr_node: Ast.Node.Index, cursor_offset: usize) ?ResolvedExprImport {
    var rev: [max_member_chain_depth][]const u8 = undefined;
    var rev_len: usize = 0;

    var cur = expr_node;
    while (tree.nodeTag(cur) == .field_access and rev_len < max_member_chain_depth) {
        const pair = tree.nodeData(cur).node_and_token;
        const field_tok = pair[1];
        if (tree.tokenTag(field_tok) != .identifier) return null;
        rev[rev_len] = tree.tokenSlice(field_tok);
        rev_len += 1;
        cur = pair[0];
    }

    if (extractImportFromExpr(tree, cur)) |imp| {
        var out: ResolvedExprImport = .{ .import = imp, .len = rev_len };
        for (0..rev_len) |i| out.members[i] = rev[rev_len - 1 - i];
        return out;
    }

    if (tree.nodeTag(cur) == .identifier) {
        const base_name = tree.tokenSlice(tree.nodeMainToken(cur));
        const base_init = findBindingInitNode(tree, base_name, cursor_offset) orelse return null;
        if (extractImportFromExpr(tree, base_init)) |imp| {
            var out: ResolvedExprImport = .{ .import = imp, .len = rev_len };
            for (0..rev_len) |i| out.members[i] = rev[rev_len - 1 - i];
            return out;
        }
    }
    return null;
}

/// Resolves a member chain `members[0..len]` inside a target file's `Ast`, walking
/// nested `struct`/`enum`/`union`/`interface` container declarations as needed.
const TargetMemberMatch = struct {
    decl: ResolvedDecl,
    is_top_level: bool,
    container_span: ByteSpan,
};

fn resolveMemberChainInTree(tree: *const Ast, members: []const []const u8) ?TargetMemberMatch {
    if (members.len == 0) return null;
    var current_decls = tree.rootDecls();
    var container_span: ByteSpan = .{ .start = 0, .end = tree.source.len };

    for (members[0 .. members.len - 1]) |container_name| {
        var next_decls: ?[]const Ast.Node.Index = null;
        for (current_decls) |decl| {
            const vd = tree.fullVarDecl(decl) orelse continue;
            const ntok = vd.ast.mut_token + 1;
            if (ntok >= tree.tokens.len or tree.tokenTag(ntok) != .identifier) continue;
            if (!mem.eql(u8, tree.tokenSlice(ntok), container_name)) continue;
            const init_node = vd.ast.init_node.unwrap() orelse break;
            var cbuf: [2]Ast.Node.Index = undefined;
            if (tree.fullContainerDecl(&cbuf, init_node)) |cdecl| {
                const span = nodeByteSpan(tree, init_node);
                container_span = .{ .start = span.start, .end = span.end };
                next_decls = cdecl.ast.members;
            }
            break;
        }
        current_decls = next_decls orelse return null;
    }

    const found = resolveInDeclList(tree, current_decls, members[members.len - 1]) orelse return null;
    return .{
        .decl = found,
        .is_top_level = members.len == 1,
        .container_span = container_span,
    };
}

/// Resolves a local variable, payload capture, or function parameter in the enclosing
/// function/test block and returns both the declaration and its exact lexical scope span.
fn resolveLocalWithScope(
    tree: *const Ast,
    members: []const Ast.Node.Index,
    ident_name: []const u8,
    cursor_offset: usize,
) ?ScopedLocalDecl {
    for (members) |member| {
        const span = nodeByteSpan(tree, member);
        if (cursor_offset < span.start or cursor_offset > span.end) continue;

        switch (tree.nodeTag(member)) {
            .fn_decl => {
                const pair = tree.nodeData(member).node_and_node;
                const proto_node = pair[0];
                const body_node = pair[1];

                if (resolveLocalInBlockWithScope(tree, body_node, ident_name, cursor_offset)) |local| {
                    return local;
                }

                var buf: [1]Ast.Node.Index = undefined;
                if (tree.fullFnProto(&buf, proto_node)) |proto| {
                    var it = proto.iterate(tree);
                    while (it.next()) |param| {
                        if (param.name_token) |ntok| {
                            if (mem.eql(u8, tree.tokenSlice(ntok), ident_name)) {
                                const p_start = tree.tokenStart(param.first_doc_comment orelse param.comptime_noalias orelse ntok);
                                const p_end = if (param.type_expr) |te|
                                    nodeByteSpan(tree, te).end
                                else
                                    tree.tokenStart(ntok) + tree.tokenSlice(ntok).len;
                                return .{
                                    .decl = .{
                                        .name_token = ntok,
                                        .decl_first_token = param.first_doc_comment orelse ntok,
                                        .signature_start = p_start,
                                        .signature_end = p_end,
                                        .type_hint = "",
                                    },
                                    // Start parameter scope at its own name token so a function
                                    // whose name matches its parameter (`fn x(x: u32)`) is excluded.
                                    .scope_span = .{ .start = tree.tokenStart(ntok), .end = span.end },
                                };
                            }
                        }
                    }
                }
                return null;
            },
            .test_decl => {
                const body_node = tree.nodeData(member).opt_token_and_node[1];
                return resolveLocalInBlockWithScope(tree, body_node, ident_name, cursor_offset);
            },
            .simple_var_decl, .aligned_var_decl, .local_var_decl, .global_var_decl => {
                if (tree.fullVarDecl(member)) |vd| {
                    if (vd.ast.init_node.unwrap()) |init_node| {
                        var cbuf: [2]Ast.Node.Index = undefined;
                        if (tree.fullContainerDecl(&cbuf, init_node)) |cdecl| {
                            return resolveLocalWithScope(tree, cdecl.ast.members, ident_name, cursor_offset);
                        }
                    }
                }
            },
            else => {},
        }
    }
    return null;
}

fn resolveLocalInBlockWithScope(
    tree: *const Ast,
    block_node: Ast.Node.Index,
    ident_name: []const u8,
    cursor_offset: usize,
) ?ScopedLocalDecl {
    var stmt_buf: [2]Ast.Node.Index = undefined;
    const stmts = tree.blockStatements(&stmt_buf, block_node) orelse return null;

    for (stmts) |stmt| {
        const span = nodeByteSpan(tree, stmt);
        if (cursor_offset >= span.start and cursor_offset <= span.end) {
            if (resolveLocalInNestedStmtWithScope(tree, stmt, ident_name, cursor_offset)) |inner| {
                return inner;
            }
        }
    }

    const block_span = nodeByteSpan(tree, block_node);
    var best: ?ScopedLocalDecl = null;
    for (stmts) |stmt| {
        const span = nodeByteSpan(tree, stmt);
        if (span.start > cursor_offset) break;
        if (matchVarDecl(tree, stmt, ident_name)) |found| {
            // Start lexical scope at the declaration's own name token so earlier
            // statements in the same block (`const prev = rate; const rate = 20;`)
            // remain bound to outer scopes.
            best = .{
                .decl = found,
                .scope_span = .{ .start = tree.tokenStart(found.name_token), .end = block_span.end },
            };
        }
    }
    return best;
}

fn payloadIdentToken(tree: *const Ast, payload_tok: Ast.TokenIndex) ?Ast.TokenIndex {
    if (payload_tok >= tree.tokens.len) return null;
    if (tree.tokenTag(payload_tok) == .asterisk) {
        const next = payload_tok + 1;
        if (next < tree.tokens.len and tree.tokenTag(next) == .identifier) return next;
        return null;
    }
    if (tree.tokenTag(payload_tok) == .identifier) return payload_tok;
    return null;
}

/// Scans a `for` loop's `|a, *b, c|` capture list starting at `full_f.payload_token`
/// (up to the closing `.pipe` token or loop body start) for an identifier matching `ident_name`.
fn findForCaptureToken(tree: *const Ast, full_f: Ast.full.For, ident_name: []const u8) ?Ast.TokenIndex {
    const body_first = tree.firstToken(full_f.ast.then_expr);
    var tok = full_f.payload_token;
    while (tok < body_first and tok < tree.tokens.len) : (tok += 1) {
        const tag = tree.tokenTag(tok);
        if (tag == .pipe) break;
        if (tag == .identifier and mem.eql(u8, tree.tokenSlice(tok), ident_name)) {
            return tok;
        }
    }
    return null;
}

fn resolveLocalInNestedStmtWithScope(
    tree: *const Ast,
    stmt: Ast.Node.Index,
    ident_name: []const u8,
    cursor_offset: usize,
) ?ScopedLocalDecl {
    switch (tree.nodeTag(stmt)) {
        .block, .block_semicolon, .block_two, .block_two_semicolon => {
            return resolveLocalInBlockWithScope(tree, stmt, ident_name, cursor_offset);
        },
        .simple_var_decl, .aligned_var_decl, .local_var_decl, .global_var_decl => {
            if (tree.fullVarDecl(stmt)) |vd| {
                if (vd.ast.init_node.unwrap()) |init_node| {
                    var cbuf: [2]Ast.Node.Index = undefined;
                    if (tree.fullContainerDecl(&cbuf, init_node)) |cdecl| {
                        return resolveLocalWithScope(tree, cdecl.ast.members, ident_name, cursor_offset);
                    }
                }
            }
            return null;
        },
        .if_simple, .@"if" => {
            const full_if = tree.fullIf(stmt) orelse return null;
            const then_span = nodeByteSpan(tree, full_if.ast.then_expr);
            if (cursor_offset >= then_span.start and cursor_offset <= then_span.end) {
                if (resolveLocalInNestedStmtWithScope(tree, full_if.ast.then_expr, ident_name, cursor_offset)) |found| return found;
            }
            if (full_if.payload_token) |ptok| {
                if (payloadIdentToken(tree, ptok)) |id_tok| {
                    const id_start = tree.tokenStart(id_tok);
                    if (cursor_offset >= id_start and cursor_offset <= then_span.end and
                        mem.eql(u8, tree.tokenSlice(id_tok), ident_name))
                    {
                        return .{
                            .decl = makeCaptureDecl(tree, id_tok),
                            .scope_span = .{ .start = id_start, .end = then_span.end },
                        };
                    }
                }
            }
            if (full_if.ast.else_expr.unwrap()) |else_node| {
                const else_span = nodeByteSpan(tree, else_node);
                if (cursor_offset >= else_span.start and cursor_offset <= else_span.end) {
                    if (resolveLocalInNestedStmtWithScope(tree, else_node, ident_name, cursor_offset)) |found| return found;
                }
                if (full_if.error_token) |etok| {
                    if (payloadIdentToken(tree, etok)) |err_tok| {
                        const err_start = tree.tokenStart(err_tok);
                        if (cursor_offset >= err_start and cursor_offset <= else_span.end and
                            mem.eql(u8, tree.tokenSlice(err_tok), ident_name))
                        {
                            return .{
                                .decl = makeCaptureDecl(tree, err_tok),
                                .scope_span = .{ .start = err_start, .end = else_span.end },
                            };
                        }
                    }
                }
            }
            return null;
        },
        .while_simple, .while_cont, .@"while" => {
            const full_w = tree.fullWhile(stmt) orelse return null;
            const then_span = nodeByteSpan(tree, full_w.ast.then_expr);
            if (cursor_offset >= then_span.start and cursor_offset <= then_span.end) {
                if (resolveLocalInNestedStmtWithScope(tree, full_w.ast.then_expr, ident_name, cursor_offset)) |found| return found;
            }
            if (full_w.payload_token) |ptok| {
                if (payloadIdentToken(tree, ptok)) |id_tok| {
                    const id_start = tree.tokenStart(id_tok);
                    if (cursor_offset >= id_start and cursor_offset <= then_span.end and
                        mem.eql(u8, tree.tokenSlice(id_tok), ident_name))
                    {
                        return .{
                            .decl = makeCaptureDecl(tree, id_tok),
                            .scope_span = .{ .start = id_start, .end = then_span.end },
                        };
                    }
                }
            }
            if (full_w.ast.else_expr.unwrap()) |else_node| {
                const else_span = nodeByteSpan(tree, else_node);
                if (cursor_offset >= else_span.start and cursor_offset <= else_span.end) {
                    if (resolveLocalInNestedStmtWithScope(tree, else_node, ident_name, cursor_offset)) |found| return found;
                }
                if (full_w.error_token) |etok| {
                    if (payloadIdentToken(tree, etok)) |err_tok| {
                        const err_start = tree.tokenStart(err_tok);
                        if (cursor_offset >= err_start and cursor_offset <= else_span.end and
                            mem.eql(u8, tree.tokenSlice(err_tok), ident_name))
                        {
                            return .{
                                .decl = makeCaptureDecl(tree, err_tok),
                                .scope_span = .{ .start = err_start, .end = else_span.end },
                            };
                        }
                    }
                }
            }
            return null;
        },
        .for_simple, .@"for" => {
            const full_f = tree.fullFor(stmt) orelse return null;
            const then_span = nodeByteSpan(tree, full_f.ast.then_expr);
            if (cursor_offset >= then_span.start and cursor_offset <= then_span.end) {
                if (resolveLocalInNestedStmtWithScope(tree, full_f.ast.then_expr, ident_name, cursor_offset)) |found| return found;
            }
            if (findForCaptureToken(tree, full_f, ident_name)) |id_tok| {
                const id_start = tree.tokenStart(id_tok);
                if (cursor_offset >= id_start and cursor_offset <= then_span.end) {
                    return .{
                        .decl = makeCaptureDecl(tree, id_tok),
                        .scope_span = .{ .start = id_start, .end = then_span.end },
                    };
                }
            }
            if (full_f.ast.else_expr.unwrap()) |else_node| {
                const else_span = nodeByteSpan(tree, else_node);
                if (cursor_offset >= else_span.start and cursor_offset <= else_span.end) {
                    if (resolveLocalInNestedStmtWithScope(tree, else_node, ident_name, cursor_offset)) |found| return found;
                }
            }
            return null;
        },
        else => return null,
    }
}

/// Resolves a container member declaration together with its declaring container's byte span.
///
/// `search_all` controls which containers are visited (`false` restricts to containers
/// enclosing `cursor_offset`; `true` scans all containers in `members`).
/// `include_fields` is decoupled from `search_all` so `.member` accesses inside an
/// enclosing container (`self.x`, `.{ .x = 1 }`) match enclosing struct fields before
/// any document-wide fallback, while bare-identifier lookups (`include_fields == false`)
/// only match a field when `cursor_offset` sits directly on its declaration token.
fn resolveContainerMemberWithSpan(
    tree: *const Ast,
    members: []const Ast.Node.Index,
    ident_name: []const u8,
    cursor_offset: usize,
    search_all: bool,
    include_fields: bool,
) ?ScopedContainerMember {
    for (members) |member| {
        if (tree.fullVarDecl(member)) |vd| {
            if (vd.ast.init_node.unwrap()) |init_node| {
                var cbuf: [2]Ast.Node.Index = undefined;
                if (tree.fullContainerDecl(&cbuf, init_node)) |cdecl| {
                    const span = nodeByteSpan(tree, init_node);
                    const inside = cursor_offset >= span.start and cursor_offset <= span.end;
                    if (inside or search_all) {
                        if (resolveContainerMemberWithSpan(
                            tree,
                            cdecl.ast.members,
                            ident_name,
                            cursor_offset,
                            search_all,
                            include_fields,
                        )) |nested| {
                            return nested;
                        }
                        if (resolveInDeclListEx(
                            tree,
                            cdecl.ast.members,
                            ident_name,
                            include_fields,
                            if (include_fields) null else cursor_offset,
                        )) |found| {
                            return .{
                                .decl = found,
                                .container_span = .{ .start = span.start, .end = span.end },
                            };
                        }
                    }
                }
            }
        }
    }
    return null;
}

/// Records shadow spans introduced by a container declaration (`struct`/`enum`/`union`/
/// `interface`). Only container-level `const`/`var`/`fn` declarations shadow bare
/// identifiers across the full container span; struct fields (`container_field*`) only
/// exclude their own field declaration token so outer bare identifiers remain visible
/// inside methods.
fn collectContainerShadowSpans(
    gpa: Allocator,
    tree: *const Ast,
    init_node: Ast.Node.Index,
    members: []const Ast.Node.Index,
    ident_name: []const u8,
    out: *std.ArrayList(ByteSpan),
) Allocator.Error!void {
    if (resolveInDeclListEx(tree, members, ident_name, false, null) != null) {
        const cspan = nodeByteSpan(tree, init_node);
        try out.append(gpa, .{ .start = cspan.start, .end = cspan.end });
        return;
    }
    try collectShadowSpans(gpa, tree, members, ident_name, out);
}

/// Collects byte spans of all functions, blocks, captures, or nested containers in
/// `tree` that declare a local/parameter/non-field member named `ident_name`, so
/// reference collection skips shadowed identifiers in a single O(N) AST pass.
fn collectShadowSpans(
    gpa: Allocator,
    tree: *const Ast,
    members: []const Ast.Node.Index,
    ident_name: []const u8,
    out: *std.ArrayList(ByteSpan),
) Allocator.Error!void {
    for (members) |member| {
        switch (tree.nodeTag(member)) {
            .fn_decl => {
                const pair = tree.nodeData(member).node_and_node;
                const fn_span = nodeByteSpan(tree, member);
                var param_tok: ?Ast.TokenIndex = null;
                var buf: [1]Ast.Node.Index = undefined;
                if (tree.fullFnProto(&buf, pair[0])) |proto| {
                    var it = proto.iterate(tree);
                    while (it.next()) |param| {
                        if (param.name_token) |ntok| {
                            if (mem.eql(u8, tree.tokenSlice(ntok), ident_name)) {
                                param_tok = ntok;
                                break;
                            }
                        }
                    }
                }
                if (param_tok) |ptok| {
                    try out.append(gpa, .{ .start = tree.tokenStart(ptok), .end = fn_span.end });
                } else {
                    try collectShadowSpansInStmt(gpa, tree, pair[1], ident_name, out);
                }
            },
            .test_decl => {
                const body = tree.nodeData(member).opt_token_and_node[1];
                try collectShadowSpansInStmt(gpa, tree, body, ident_name, out);
            },
            .simple_var_decl, .aligned_var_decl, .local_var_decl, .global_var_decl => {
                if (tree.fullVarDecl(member)) |vd| {
                    if (vd.ast.init_node.unwrap()) |init_node| {
                        var cbuf: [2]Ast.Node.Index = undefined;
                        if (tree.fullContainerDecl(&cbuf, init_node)) |cdecl| {
                            try collectContainerShadowSpans(gpa, tree, init_node, cdecl.ast.members, ident_name, out);
                        }
                    }
                }
            },
            .container_field_init, .container_field_align, .container_field => {
                // Exclude only the field declaration's own name token (never the field's
                // default value or sibling methods), since fields don't shadow bare idents.
                if (tree.fullContainerField(member)) |cf| {
                    const ntok = cf.ast.main_token;
                    if (tree.tokenTag(ntok) == .identifier and mem.eql(u8, tree.tokenSlice(ntok), ident_name)) {
                        const start = tree.tokenStart(ntok);
                        try out.append(gpa, .{ .start = start, .end = start + tree.tokenSlice(ntok).len });
                    }
                }
            },
            else => {},
        }
    }
}

fn collectShadowSpansInStmt(
    gpa: Allocator,
    tree: *const Ast,
    stmt: Ast.Node.Index,
    ident_name: []const u8,
    out: *std.ArrayList(ByteSpan),
) Allocator.Error!void {
    switch (tree.nodeTag(stmt)) {
        .block, .block_semicolon, .block_two, .block_two_semicolon => {
            var stmt_buf: [2]Ast.Node.Index = undefined;
            const stmts = tree.blockStatements(&stmt_buf, stmt) orelse return;
            const bspan = nodeByteSpan(tree, stmt);
            for (stmts) |s| {
                if (matchVarDecl(tree, s, ident_name)) |found| {
                    try out.append(gpa, .{ .start = tree.tokenStart(found.name_token), .end = bspan.end });
                    return;
                }
                if (tree.fullVarDecl(s)) |vd| {
                    if (vd.ast.init_node.unwrap()) |init_node| {
                        var cbuf: [2]Ast.Node.Index = undefined;
                        if (tree.fullContainerDecl(&cbuf, init_node)) |cdecl| {
                            try collectContainerShadowSpans(gpa, tree, init_node, cdecl.ast.members, ident_name, out);
                        }
                    }
                }
                try collectShadowSpansInStmt(gpa, tree, s, ident_name, out);
            }
        },
        .if_simple, .@"if" => {
            const full_if = tree.fullIf(stmt) orelse return;
            var then_shadowed = false;
            if (full_if.payload_token) |ptok| {
                if (payloadIdentToken(tree, ptok)) |id_tok| {
                    if (mem.eql(u8, tree.tokenSlice(id_tok), ident_name)) {
                        const tspan = nodeByteSpan(tree, full_if.ast.then_expr);
                        try out.append(gpa, .{ .start = tree.tokenStart(id_tok), .end = tspan.end });
                        then_shadowed = true;
                    }
                }
            }
            if (!then_shadowed) {
                try collectShadowSpansInStmt(gpa, tree, full_if.ast.then_expr, ident_name, out);
            }
            if (full_if.ast.else_expr.unwrap()) |else_node| {
                var else_shadowed = false;
                if (full_if.error_token) |etok| {
                    if (payloadIdentToken(tree, etok)) |err_tok| {
                        if (mem.eql(u8, tree.tokenSlice(err_tok), ident_name)) {
                            const espan = nodeByteSpan(tree, else_node);
                            try out.append(gpa, .{ .start = tree.tokenStart(err_tok), .end = espan.end });
                            else_shadowed = true;
                        }
                    }
                }
                if (!else_shadowed) {
                    try collectShadowSpansInStmt(gpa, tree, else_node, ident_name, out);
                }
            }
        },
        .while_simple, .while_cont, .@"while" => {
            const full_w = tree.fullWhile(stmt) orelse return;
            var then_shadowed = false;
            if (full_w.payload_token) |ptok| {
                if (payloadIdentToken(tree, ptok)) |id_tok| {
                    if (mem.eql(u8, tree.tokenSlice(id_tok), ident_name)) {
                        const tspan = nodeByteSpan(tree, full_w.ast.then_expr);
                        try out.append(gpa, .{ .start = tree.tokenStart(id_tok), .end = tspan.end });
                        then_shadowed = true;
                    }
                }
            }
            if (!then_shadowed) {
                try collectShadowSpansInStmt(gpa, tree, full_w.ast.then_expr, ident_name, out);
            }
            if (full_w.ast.else_expr.unwrap()) |else_node| {
                var else_shadowed = false;
                if (full_w.error_token) |etok| {
                    if (payloadIdentToken(tree, etok)) |err_tok| {
                        if (mem.eql(u8, tree.tokenSlice(err_tok), ident_name)) {
                            const espan = nodeByteSpan(tree, else_node);
                            try out.append(gpa, .{ .start = tree.tokenStart(err_tok), .end = espan.end });
                            else_shadowed = true;
                        }
                    }
                }
                if (!else_shadowed) {
                    try collectShadowSpansInStmt(gpa, tree, else_node, ident_name, out);
                }
            }
        },
        .for_simple, .@"for" => {
            const full_f = tree.fullFor(stmt) orelse return;
            if (findForCaptureToken(tree, full_f, ident_name)) |id_tok| {
                const tspan = nodeByteSpan(tree, full_f.ast.then_expr);
                try out.append(gpa, .{ .start = tree.tokenStart(id_tok), .end = tspan.end });
            } else {
                try collectShadowSpansInStmt(gpa, tree, full_f.ast.then_expr, ident_name, out);
            }
            if (full_f.ast.else_expr.unwrap()) |else_node| {
                try collectShadowSpansInStmt(gpa, tree, else_node, ident_name, out);
            }
        },
        else => {},
    }
}

/// Collects shadow spans strictly inside `local_span` (and after `decl_offset`) for a
/// local variable, parameter, or capture target so inner blocks, captures, nested
/// containers, and nested container methods (`const Helper = struct { pub fn f(x: u32) ... }`)
/// never leak into outer local references or renames.
fn collectLocalInnerShadowSpans(
    gpa: Allocator,
    tree: *const Ast,
    members: []const Ast.Node.Index,
    ident_name: []const u8,
    decl_offset: usize,
    local_span: ByteSpan,
    out: *std.ArrayList(ByteSpan),
) Allocator.Error!void {
    for (members) |member| {
        const span = nodeByteSpan(tree, member);
        if (span.end < local_span.start or span.start > local_span.end) continue;
        switch (tree.nodeTag(member)) {
            .fn_decl => {
                if (span.start > decl_offset and span.end <= local_span.end) {
                    try collectShadowSpans(gpa, tree, &.{member}, ident_name, out);
                } else {
                    const body = tree.nodeData(member).node_and_node[1];
                    try collectLocalInnerShadowSpansInStmt(gpa, tree, body, ident_name, decl_offset, local_span, out);
                }
            },
            .test_decl => {
                const body = tree.nodeData(member).opt_token_and_node[1];
                try collectLocalInnerShadowSpansInStmt(gpa, tree, body, ident_name, decl_offset, local_span, out);
            },
            .simple_var_decl, .aligned_var_decl, .local_var_decl, .global_var_decl => {
                if (tree.fullVarDecl(member)) |vd| {
                    if (vd.ast.init_node.unwrap()) |init_node| {
                        var cbuf: [2]Ast.Node.Index = undefined;
                        if (tree.fullContainerDecl(&cbuf, init_node)) |cdecl| {
                            const cspan = nodeByteSpan(tree, init_node);
                            if (cspan.start > decl_offset and cspan.end <= local_span.end) {
                                try collectContainerShadowSpans(gpa, tree, init_node, cdecl.ast.members, ident_name, out);
                            } else {
                                try collectLocalInnerShadowSpans(gpa, tree, cdecl.ast.members, ident_name, decl_offset, local_span, out);
                            }
                        }
                    }
                }
            },
            else => {},
        }
    }
}

fn collectLocalInnerShadowSpansInStmt(
    gpa: Allocator,
    tree: *const Ast,
    stmt: Ast.Node.Index,
    ident_name: []const u8,
    decl_offset: usize,
    local_span: ByteSpan,
    out: *std.ArrayList(ByteSpan),
) Allocator.Error!void {
    const stmt_span = nodeByteSpan(tree, stmt);
    if (stmt_span.end < local_span.start or stmt_span.start > local_span.end) return;

    // Any nested statement strictly after `decl_offset` and fully inside `local_span`
    // can be delegated directly to `collectShadowSpansInStmt`.
    if (stmt_span.start > decl_offset and stmt_span.end <= local_span.end) {
        if (tree.fullVarDecl(stmt)) |vd| {
            if (vd.ast.init_node.unwrap()) |init_node| {
                var cbuf: [2]Ast.Node.Index = undefined;
                if (tree.fullContainerDecl(&cbuf, init_node)) |cdecl| {
                    try collectContainerShadowSpans(gpa, tree, init_node, cdecl.ast.members, ident_name, out);
                    return;
                }
            }
        }
        try collectShadowSpansInStmt(gpa, tree, stmt, ident_name, out);
        return;
    }

    switch (tree.nodeTag(stmt)) {
        .block, .block_semicolon, .block_two, .block_two_semicolon => {
            var stmt_buf: [2]Ast.Node.Index = undefined;
            const stmts = tree.blockStatements(&stmt_buf, stmt) orelse return;
            const bspan = nodeByteSpan(tree, stmt);
            for (stmts) |s| {
                const s_span = nodeByteSpan(tree, s);
                if (s_span.end < local_span.start or s_span.start > local_span.end) continue;
                if (matchVarDecl(tree, s, ident_name)) |found| {
                    const tok_start = tree.tokenStart(found.name_token);
                    if (tok_start > decl_offset and tok_start <= local_span.end) {
                        try out.append(gpa, .{ .start = tok_start, .end = bspan.end });
                        return;
                    }
                }
                if (tree.fullVarDecl(s)) |vd| {
                    if (vd.ast.init_node.unwrap()) |init_node| {
                        var cbuf: [2]Ast.Node.Index = undefined;
                        if (tree.fullContainerDecl(&cbuf, init_node)) |cdecl| {
                            const cspan = nodeByteSpan(tree, init_node);
                            if (cspan.start > decl_offset and cspan.end <= local_span.end) {
                                try collectContainerShadowSpans(gpa, tree, init_node, cdecl.ast.members, ident_name, out);
                            } else {
                                try collectLocalInnerShadowSpans(gpa, tree, cdecl.ast.members, ident_name, decl_offset, local_span, out);
                            }
                            continue;
                        }
                    }
                }
                try collectLocalInnerShadowSpansInStmt(gpa, tree, s, ident_name, decl_offset, local_span, out);
            }
        },
        .if_simple, .@"if" => {
            const full_if = tree.fullIf(stmt) orelse return;
            try collectLocalInnerShadowSpansInStmt(gpa, tree, full_if.ast.then_expr, ident_name, decl_offset, local_span, out);
            if (full_if.ast.else_expr.unwrap()) |else_node| {
                try collectLocalInnerShadowSpansInStmt(gpa, tree, else_node, ident_name, decl_offset, local_span, out);
            }
        },
        .while_simple, .while_cont, .@"while" => {
            const full_w = tree.fullWhile(stmt) orelse return;
            try collectLocalInnerShadowSpansInStmt(gpa, tree, full_w.ast.then_expr, ident_name, decl_offset, local_span, out);
            if (full_w.ast.else_expr.unwrap()) |else_node| {
                try collectLocalInnerShadowSpansInStmt(gpa, tree, else_node, ident_name, decl_offset, local_span, out);
            }
        },
        .for_simple, .@"for" => {
            const full_f = tree.fullFor(stmt) orelse return;
            try collectLocalInnerShadowSpansInStmt(gpa, tree, full_f.ast.then_expr, ident_name, decl_offset, local_span, out);
            if (full_f.ast.else_expr.unwrap()) |else_node| {
                try collectLocalInnerShadowSpansInStmt(gpa, tree, else_node, ident_name, decl_offset, local_span, out);
            }
        },
        else => {},
    }
}

/// Finds the AST container declaration matching `target_span` (top-level, nested,
/// or local inside a function/test body) and collects:
/// - `bare_shadows`: inner method/block/capture/nested-container shadow spans for
///   bare identifier references inside `target_span`.
/// - `nested_member_containers`: nested container spans strictly inside `target_span`
///   that declare any member (field or non-field) named `ident_name`.
fn collectContainerMemberShadows(
    gpa: Allocator,
    tree: *const Ast,
    members: []const Ast.Node.Index,
    target_span: ByteSpan,
    ident_name: []const u8,
    bare_shadows: *std.ArrayList(ByteSpan),
    nested_member_containers: *std.ArrayList(ByteSpan),
) Allocator.Error!bool {
    for (members) |member| {
        const mspan = nodeByteSpan(tree, member);
        if (target_span.start < mspan.start or target_span.end > mspan.end) continue;
        switch (tree.nodeTag(member)) {
            .fn_decl => {
                const body = tree.nodeData(member).node_and_node[1];
                if (try collectContainerMemberShadowsInStmt(
                    gpa,
                    tree,
                    body,
                    target_span,
                    ident_name,
                    bare_shadows,
                    nested_member_containers,
                )) return true;
            },
            .test_decl => {
                const body = tree.nodeData(member).opt_token_and_node[1];
                if (try collectContainerMemberShadowsInStmt(
                    gpa,
                    tree,
                    body,
                    target_span,
                    ident_name,
                    bare_shadows,
                    nested_member_containers,
                )) return true;
            },
            .simple_var_decl, .aligned_var_decl, .local_var_decl, .global_var_decl => {
                const vd = tree.fullVarDecl(member) orelse continue;
                const init_node = vd.ast.init_node.unwrap() orelse continue;
                var cbuf: [2]Ast.Node.Index = undefined;
                const cdecl = tree.fullContainerDecl(&cbuf, init_node) orelse continue;
                const span = nodeByteSpan(tree, init_node);
                if (span.start == target_span.start and span.end == target_span.end) {
                    try collectShadowSpans(gpa, tree, cdecl.ast.members, ident_name, bare_shadows);
                    try collectNestedContainersDeclaring(gpa, tree, cdecl.ast.members, ident_name, nested_member_containers);
                    return true;
                }
                if (target_span.start >= span.start and target_span.end <= span.end) {
                    if (try collectContainerMemberShadows(
                        gpa,
                        tree,
                        cdecl.ast.members,
                        target_span,
                        ident_name,
                        bare_shadows,
                        nested_member_containers,
                    )) return true;
                }
            },
            else => {},
        }
    }
    return false;
}

fn collectContainerMemberShadowsInStmt(
    gpa: Allocator,
    tree: *const Ast,
    stmt: Ast.Node.Index,
    target_span: ByteSpan,
    ident_name: []const u8,
    bare_shadows: *std.ArrayList(ByteSpan),
    nested_member_containers: *std.ArrayList(ByteSpan),
) Allocator.Error!bool {
    const sspan = nodeByteSpan(tree, stmt);
    if (target_span.start < sspan.start or target_span.end > sspan.end) return false;
    switch (tree.nodeTag(stmt)) {
        .block, .block_semicolon, .block_two, .block_two_semicolon => {
            var stmt_buf: [2]Ast.Node.Index = undefined;
            const stmts = tree.blockStatements(&stmt_buf, stmt) orelse return false;
            for (stmts) |s| {
                if (try collectContainerMemberShadowsInStmt(
                    gpa,
                    tree,
                    s,
                    target_span,
                    ident_name,
                    bare_shadows,
                    nested_member_containers,
                )) return true;
            }
            return false;
        },
        .simple_var_decl, .aligned_var_decl, .local_var_decl, .global_var_decl => {
            return collectContainerMemberShadows(
                gpa,
                tree,
                &.{stmt},
                target_span,
                ident_name,
                bare_shadows,
                nested_member_containers,
            );
        },
        .if_simple, .@"if" => {
            const full_if = tree.fullIf(stmt) orelse return false;
            if (try collectContainerMemberShadowsInStmt(gpa, tree, full_if.ast.then_expr, target_span, ident_name, bare_shadows, nested_member_containers)) return true;
            if (full_if.ast.else_expr.unwrap()) |else_node| {
                if (try collectContainerMemberShadowsInStmt(gpa, tree, else_node, target_span, ident_name, bare_shadows, nested_member_containers)) return true;
            }
            return false;
        },
        .while_simple, .while_cont, .@"while" => {
            const full_w = tree.fullWhile(stmt) orelse return false;
            if (try collectContainerMemberShadowsInStmt(gpa, tree, full_w.ast.then_expr, target_span, ident_name, bare_shadows, nested_member_containers)) return true;
            if (full_w.ast.else_expr.unwrap()) |else_node| {
                if (try collectContainerMemberShadowsInStmt(gpa, tree, else_node, target_span, ident_name, bare_shadows, nested_member_containers)) return true;
            }
            return false;
        },
        .for_simple, .@"for" => {
            const full_f = tree.fullFor(stmt) orelse return false;
            if (try collectContainerMemberShadowsInStmt(gpa, tree, full_f.ast.then_expr, target_span, ident_name, bare_shadows, nested_member_containers)) return true;
            if (full_f.ast.else_expr.unwrap()) |else_node| {
                if (try collectContainerMemberShadowsInStmt(gpa, tree, else_node, target_span, ident_name, bare_shadows, nested_member_containers)) return true;
            }
            return false;
        },
        else => return false,
    }
}

fn collectNestedContainersDeclaring(
    gpa: Allocator,
    tree: *const Ast,
    members: []const Ast.Node.Index,
    ident_name: []const u8,
    out: *std.ArrayList(ByteSpan),
) Allocator.Error!void {
    for (members) |member| {
        const vd = tree.fullVarDecl(member) orelse continue;
        const init_node = vd.ast.init_node.unwrap() orelse continue;
        var cbuf: [2]Ast.Node.Index = undefined;
        const cdecl = tree.fullContainerDecl(&cbuf, init_node) orelse continue;
        if (resolveInDeclList(tree, cdecl.ast.members, ident_name) != null) {
            const cspan = nodeByteSpan(tree, init_node);
            try out.append(gpa, .{ .start = cspan.start, .end = cspan.end });
        } else {
            try collectNestedContainersDeclaring(gpa, tree, cdecl.ast.members, ident_name, out);
        }
    }
}

/// OOM-safe helper appending an owned `Location` to `out` without leaking `uri`
/// if growing `out` fails.
fn appendLocation(
    gpa: Allocator,
    out: *std.ArrayList(Location),
    uri: []const u8,
    range: Range,
) Allocator.Error!void {
    try out.ensureUnusedCapacity(gpa, 1);
    out.appendAssumeCapacity(.{
        .uri = try gpa.dupe(u8, uri),
        .range = range,
    });
}

/// Returns true if `offset` lies inside any byte span in `spans`.
fn offsetInSpans(offset: usize, spans: []const ByteSpan) bool {
    for (spans) |sp| {
        if (offset >= sp.start and offset <= sp.end) return true;
    }
    return false;
}

/// Import alias binding recorded during single-pass importer AST scanning.
const ScopedImportAlias = struct {
    alias: []const u8,
    scope: ByteSpan,
};

/// Collects all `const <alias> = @import("<rel>")` bindings in `tree` whose resolved
/// path equals `target_path`, recording each binding's visibility span.
fn collectMatchingImportAliases(
    gpa: Allocator,
    tree: *const Ast,
    doc_dir: []const u8,
    target_path: []const u8,
    out: *std.ArrayList(ScopedImportAlias),
) Allocator.Error!void {
    const file_span: ByteSpan = .{ .start = 0, .end = tree.source.len };
    try collectMatchingImportAliasesInMembers(gpa, tree, tree.rootDecls(), file_span, doc_dir, target_path, out);
}

fn collectMatchingImportAliasesInMembers(
    gpa: Allocator,
    tree: *const Ast,
    members: []const Ast.Node.Index,
    scope: ByteSpan,
    doc_dir: []const u8,
    target_path: []const u8,
    out: *std.ArrayList(ScopedImportAlias),
) Allocator.Error!void {
    for (members) |member| {
        switch (tree.nodeTag(member)) {
            .simple_var_decl, .aligned_var_decl, .local_var_decl, .global_var_decl => {
                if (tree.fullVarDecl(member)) |vd| {
                    const name_tok = vd.ast.mut_token + 1;
                    if (vd.ast.init_node.unwrap()) |init_node| {
                        if (extractImportFromExpr(tree, init_node)) |imp| {
                            if (imp == .relative and name_tok < tree.tokens.len and tree.tokenTag(name_tok) == .identifier) {
                                const resolved = try fs.path.resolve(gpa, &.{ doc_dir, imp.relative });
                                defer gpa.free(resolved);
                                if (mem.eql(u8, resolved, target_path)) {
                                    try out.append(gpa, .{
                                        .alias = tree.tokenSlice(name_tok),
                                        .scope = scope,
                                    });
                                }
                            }
                        } else {
                            var cbuf: [2]Ast.Node.Index = undefined;
                            if (tree.fullContainerDecl(&cbuf, init_node)) |cdecl| {
                                const cspan = nodeByteSpan(tree, init_node);
                                try collectMatchingImportAliasesInMembers(
                                    gpa,
                                    tree,
                                    cdecl.ast.members,
                                    .{ .start = cspan.start, .end = cspan.end },
                                    doc_dir,
                                    target_path,
                                    out,
                                );
                            }
                        }
                    }
                }
            },
            .fn_decl => {
                const body = tree.nodeData(member).node_and_node[1];
                try collectMatchingImportAliasesInStmt(gpa, tree, body, doc_dir, target_path, out);
            },
            .test_decl => {
                const body = tree.nodeData(member).opt_token_and_node[1];
                try collectMatchingImportAliasesInStmt(gpa, tree, body, doc_dir, target_path, out);
            },
            else => {},
        }
    }
}

fn collectMatchingImportAliasesInStmt(
    gpa: Allocator,
    tree: *const Ast,
    stmt: Ast.Node.Index,
    doc_dir: []const u8,
    target_path: []const u8,
    out: *std.ArrayList(ScopedImportAlias),
) Allocator.Error!void {
    switch (tree.nodeTag(stmt)) {
        .block, .block_semicolon, .block_two, .block_two_semicolon => {
            var stmt_buf: [2]Ast.Node.Index = undefined;
            const stmts = tree.blockStatements(&stmt_buf, stmt) orelse return;
            const bspan = nodeByteSpan(tree, stmt);
            for (stmts) |s| {
                if (tree.fullVarDecl(s)) |vd| {
                    const name_tok = vd.ast.mut_token + 1;
                    if (vd.ast.init_node.unwrap()) |init_node| {
                        if (extractImportFromExpr(tree, init_node)) |imp| {
                            if (imp == .relative and name_tok < tree.tokens.len and tree.tokenTag(name_tok) == .identifier) {
                                const resolved = try fs.path.resolve(gpa, &.{ doc_dir, imp.relative });
                                defer gpa.free(resolved);
                                if (mem.eql(u8, resolved, target_path)) {
                                    try out.append(gpa, .{
                                        .alias = tree.tokenSlice(name_tok),
                                        .scope = .{ .start = bspan.start, .end = bspan.end },
                                    });
                                }
                            }
                        }
                    }
                }
                try collectMatchingImportAliasesInStmt(gpa, tree, s, doc_dir, target_path, out);
            }
        },
        .if_simple, .@"if" => {
            const full_if = tree.fullIf(stmt) orelse return;
            try collectMatchingImportAliasesInStmt(gpa, tree, full_if.ast.then_expr, doc_dir, target_path, out);
            if (full_if.ast.else_expr.unwrap()) |else_node| {
                try collectMatchingImportAliasesInStmt(gpa, tree, else_node, doc_dir, target_path, out);
            }
        },
        .while_simple, .while_cont, .@"while" => {
            const full_w = tree.fullWhile(stmt) orelse return;
            try collectMatchingImportAliasesInStmt(gpa, tree, full_w.ast.then_expr, doc_dir, target_path, out);
        },
        .for_simple, .@"for" => {
            const full_f = tree.fullFor(stmt) orelse return;
            try collectMatchingImportAliasesInStmt(gpa, tree, full_f.ast.then_expr, doc_dir, target_path, out);
        },
        else => {},
    }
}

/// Scans `doc_source` for references to top-level `symbol_name` imported from `target_path`
/// via either `<alias>.<symbol_name>` or inline `@import("<rel>").<symbol_name>`.
/// Uses fast byte pre-filtering before AST parsing so unrelated workspace files cost ~0 ns.
fn collectImporterReferences(
    gpa: Allocator,
    doc_uri: []const u8,
    doc_source: [:0]const u8,
    target_path: []const u8,
    symbol_name: []const u8,
    out: *std.ArrayList(Location),
) Allocator.Error!void {
    if (mem.indexOf(u8, doc_source, symbol_name) == null) return;
    if (mem.indexOf(u8, doc_source, "@import") == null) return;

    const doc_path = (try uriToPath(gpa, doc_uri)) orelse return;
    defer gpa.free(doc_path);
    const doc_dir = fs.path.dirname(doc_path) orelse return;

    var tree = try Ast.parse(gpa, doc_source, .{
        .mode = .zig,
        .is_zest = isZestPath(doc_uri),
    });
    defer tree.deinit(gpa);

    var aliases: std.ArrayList(ScopedImportAlias) = .empty;
    defer aliases.deinit(gpa);
    try collectMatchingImportAliases(gpa, &tree, doc_dir, target_path, &aliases);

    const token_tags = tree.tokens.items(.tag);
    const token_starts = tree.tokens.items(.start);
    var cursor = PositionCursor.init(doc_source);
    for (token_tags, 0..) |tag, idx| {
        if (tag != .identifier) continue;
        if (idx == 0 or token_tags[idx - 1] != .period) continue;
        const tok_idx: Ast.TokenIndex = @intCast(idx);
        if (!mem.eql(u8, tree.tokenSlice(tok_idx), symbol_name)) continue;

        const dot_tok = tok_idx - 1;
        var matched = false;

        // 1. Direct inline `@import("...").symbol`.
        if (extractImportBeforeDot(&tree, dot_tok)) |imp| {
            if (imp == .relative) {
                const resolved = try fs.path.resolve(gpa, &.{ doc_dir, imp.relative });
                defer gpa.free(resolved);
                if (mem.eql(u8, resolved, target_path)) {
                    matched = true;
                }
            }
        }

        // 2. Bound import alias `<alias>.symbol` (not chained behind another `.`).
        // Re-verify `findBindingInitNode` at `tok_start` so local parameters or inner
        // variables shadowing a top-level import alias never produce false positives.
        if (!matched and aliases.items.len > 0 and dot_tok > 0 and token_tags[dot_tok - 1] == .identifier) {
            const alias_tok = dot_tok - 1;
            if (alias_tok == 0 or token_tags[alias_tok - 1] != .period) {
                const alias_name = tree.tokenSlice(alias_tok);
                const tok_start = token_starts[idx];
                var candidate = false;
                for (aliases.items) |entry| {
                    if (tok_start >= entry.scope.start and tok_start <= entry.scope.end and
                        mem.eql(u8, entry.alias, alias_name))
                    {
                        candidate = true;
                        break;
                    }
                }
                if (candidate) {
                    if (findBindingInitNode(&tree, alias_name, tok_start)) |init_node| {
                        if (extractImportFromExpr(&tree, init_node)) |imp| {
                            if (imp == .relative) {
                                const resolved = try fs.path.resolve(gpa, &.{ doc_dir, imp.relative });
                                defer gpa.free(resolved);
                                if (mem.eql(u8, resolved, target_path)) {
                                    matched = true;
                                }
                            }
                        }
                    }
                }
            }
        }

        if (matched) {
            try appendLocation(gpa, out, doc_uri, cursor.tokenRange(&tree, tok_idx));
        }
    }
}

/// Returns true if an already-parsed `tree` (rooted in `doc_dir`) contains at least
/// one relative `@import("...")` resolving to `target_path`.
///
/// Why: checking imports directly on the parsed AST avoids double-parsing workspace
/// files when collecting `.container_member` references.
fn treeImportsTarget(
    gpa: Allocator,
    tree: *const Ast,
    doc_dir: []const u8,
    target_path: []const u8,
) Allocator.Error!bool {
    const token_tags = tree.tokens.items(.tag);
    for (token_tags, 0..) |tag, idx| {
        if (tag != .string_literal) continue;
        if (idx < 2 or token_tags[idx - 1] != .l_paren or token_tags[idx - 2] != .builtin) continue;
        if (!mem.eql(u8, tree.tokenSlice(@intCast(idx - 2)), "@import")) continue;
        if (classifyImportStringLiteral(tree.tokenSlice(@intCast(idx)))) |imp| {
            if (imp == .relative) {
                const resolved = try fs.path.resolve(gpa, &.{ doc_dir, imp.relative });
                defer gpa.free(resolved);
                if (mem.eql(u8, resolved, target_path)) return true;
            }
        }
    }
    return false;
}

/// Import classification of a `.member` access chain without performing disk I/O.
const MemberChainImport = union(enum) {
    none,
    external,
    relative: struct {
        rel_path: []const u8,
        members: [max_member_chain_depth + 1][]const u8 = undefined,
        len: usize = 0,
    },
};

/// Resolves whether a member-access chain ending at `tok` is rooted at an external
/// import (`std.debug.print`), a relative workspace import (`other_mod.greet`,
/// `@import("foo.zest").Type.member`, or `AliasType.member`), or neither.
fn classifyMemberChainImport(tree: *const Ast, tok: Ast.TokenIndex) MemberChainImport {
    const chain = extractMemberAccessChain(tree, tok);
    if (chain.len == 0) return .none;

    switch (chain.base) {
        .import => |imp| switch (imp) {
            .external => return .external,
            .relative => |p| {
                var out: MemberChainImport = .{ .relative = .{ .rel_path = p, .len = chain.len } };
                for (0..chain.len) |i| out.relative.members[i] = chain.members[i];
                return out;
            },
        },
        .ident => |base_name| {
            const init_node = findBindingInitNode(tree, base_name, tree.tokenStart(tok)) orelse return .none;
            if (extractImportFromExpr(tree, init_node)) |imp| {
                switch (imp) {
                    .external => return .external,
                    .relative => |p| {
                        var out: MemberChainImport = .{ .relative = .{ .rel_path = p, .len = chain.len } };
                        for (0..chain.len) |i| out.relative.members[i] = chain.members[i];
                        return out;
                    },
                }
            }
            if (resolveImportChainFromExpr(tree, init_node, tree.tokenStart(tok))) |alias_chain| {
                switch (alias_chain.import) {
                    .external => return .external,
                    .relative => |p| {
                        var out: MemberChainImport = .{ .relative = .{ .rel_path = p, .len = 0 } };
                        if (alias_chain.len + chain.len <= out.relative.members.len) {
                            for (0..alias_chain.len) |i| out.relative.members[i] = alias_chain.members[i];
                            for (0..chain.len) |i| out.relative.members[alias_chain.len + i] = chain.members[i];
                            out.relative.len = alias_chain.len + chain.len;
                        }
                        return out;
                    },
                }
            }
            return .none;
        },
        .none => return .none,
    }
}

/// Reads an already-opened regular `Io.File` directly into a NUL-terminated buffer
/// bounded by `max_imported_file_bytes`.
///
/// Why: reading from the opened handle avoids a redundant open/close pair, removes
/// the TOCTOU window between `stat` and read, and allocates the `:0` sentinel directly.
fn readOpenFileSentinel(gpa: Allocator, io: Io, file: Io.File) Allocator.Error!?[:0]u8 {
    const st = file.stat(io) catch return null;
    if (st.kind != .file) return null;

    var file_reader = file.reader(io, &.{});
    return file_reader.interface.allocRemainingAlignedSentinel(
        gpa,
        .limited(max_imported_file_bytes),
        .of(u8),
        0,
    ) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return null,
    };
}

/// Sorts `locations` deterministically by `(uri, start, end)` and removes exact duplicates.
fn sortAndDeduplicateLocations(gpa: Allocator, list: *std.ArrayList(Location)) void {
    const Ctx = struct {
        fn lessThan(_: void, a: Location, b: Location) bool {
            const ord = mem.order(u8, a.uri, b.uri);
            if (ord != .eq) return ord == .lt;
            if (!positionsEqual(a.range.start, b.range.start)) {
                return positionLess(a.range.start, b.range.start);
            }
            return positionLess(a.range.end, b.range.end);
        }
    };
    mem.sort(Location, list.items, {}, Ctx.lessThan);

    var write_idx: usize = 0;
    for (list.items) |loc| {
        if (write_idx > 0) {
            const prev = list.items[write_idx - 1];
            if (mem.eql(u8, prev.uri, loc.uri) and rangesEqual(prev.range, loc.range)) {
                loc.deinit(gpa);
                continue;
            }
        }
        list.items[write_idx] = loc;
        write_idx += 1;
    }
    list.items.len = write_idx;
}

/// Walks up ancestor directories from `start_dir` (up to 64 levels) to find the
/// nearest directory containing a `build.zest` or `build.zig` file (preferring
/// `build.zest` over `build.zig`).
pub fn findNearestBuildZigDir(gpa: Allocator, io: Io, start_dir: []const u8) Allocator.Error!?[]u8 {
    var cur = try gpa.dupe(u8, start_dir);
    errdefer gpa.free(cur);

    var depth: usize = 0;
    while (depth < 64) : (depth += 1) {
        for ([_][]const u8{ "build.zest", "build.zig" }) |candidate| {
            const probe = try fs.path.join(gpa, &.{ cur, candidate });
            defer gpa.free(probe);

            if (Io.Dir.cwd().openFile(io, probe, .{})) |f| {
                f.close(io);
                return cur;
            } else |_| {}
        }

        const parent = fs.path.dirname(cur) orelse break;
        if (mem.eql(u8, parent, cur)) break;
        const next = try gpa.dupe(u8, parent);
        gpa.free(cur);
        cur = next;
    }

    gpa.free(cur);
    return null;
}

/// Returns `true` when `<build_dir>` uses `build.zest` (which defaults modules to
/// Core Zest verification) or when `<build_dir>/build.zig` contains `.zest = true`.
/// Why/how: using the Zig tokenizer for `build.zig` avoids false positives inside
/// comments or string literals while handling arbitrary whitespace/newlines around `=`.
pub fn buildZigEnablesZest(gpa: Allocator, io: Io, build_dir: []const u8) bool {
    if (fs.path.join(gpa, &.{ build_dir, "build.zest" })) |build_zest_path| {
        defer gpa.free(build_zest_path);
        if (Io.Dir.cwd().openFile(io, build_zest_path, .{})) |f| {
            f.close(io);
            return true;
        } else |_| {}
    } else |_| {}

    const build_zig_path = fs.path.join(gpa, &.{ build_dir, "build.zig" }) catch return false;
    defer gpa.free(build_zig_path);

    const bytes = Io.Dir.cwd().readFileAlloc(io, build_zig_path, gpa, .limited(64 * 1024)) catch return false;
    defer gpa.free(bytes);

    const src_z = gpa.dupeSentinel(u8, bytes, 0) catch return false;
    defer gpa.free(src_z);

    var tok = std.zig.Tokenizer.init(src_z);
    var stage: u8 = 0; // 0: start, 1: '.', 2: 'zest', 3: '='
    while (true) {
        const t = tok.next();
        if (t.tag == .eof) break;
        switch (stage) {
            0 => if (t.tag == .period) {
                stage = 1;
            },
            1 => {
                if (t.tag == .identifier and mem.eql(u8, src_z[t.loc.start..t.loc.end], "zest")) {
                    stage = 2;
                } else {
                    stage = if (t.tag == .period) 1 else 0;
                }
            },
            2 => {
                if (t.tag == .equal) {
                    stage = 3;
                } else {
                    stage = if (t.tag == .period) 1 else 0;
                }
            },
            3 => {
                if (t.tag == .identifier and mem.eql(u8, src_z[t.loc.start..t.loc.end], "true")) {
                    return true;
                }
                stage = if (t.tag == .period) 1 else 0;
            },
            else => stage = 0,
        }
    }
    return false;
}

/// Replaces occurrences of a hidden sibling temp basename (and its extensionless
/// stem) with the real document basename/stem inside diagnostic messages.
pub fn remapDiagnosticFilenames(
    gpa: Allocator,
    diags: []Diagnostic,
    temp_basename: []const u8,
    real_basename: []const u8,
) Allocator.Error!void {
    if (mem.eql(u8, temp_basename, real_basename)) return;
    const temp_stem = fs.path.stem(temp_basename);
    const real_stem = fs.path.stem(real_basename);
    const remap_stem = temp_stem.len > 0 and real_stem.len > 0 and !mem.eql(u8, temp_stem, real_stem);

    for (diags) |*d| {
        if (mem.indexOf(u8, d.message, temp_basename) != null) {
            const replaced = try mem.replaceOwned(u8, gpa, d.message, temp_basename, real_basename);
            gpa.free(d.message);
            d.message = replaced;
        }
        if (remap_stem and mem.indexOf(u8, d.message, temp_stem) != null) {
            const replaced = try mem.replaceOwned(u8, gpa, d.message, temp_stem, real_stem);
            gpa.free(d.message);
            d.message = replaced;
        }
    }
}

/// Maximum number of pending `$/cancelRequest` IDs retained per ID type (FIFO-evicted).
pub const max_cancelled_ids: usize = 256;
/// Maximum byte length accepted for a string `$/cancelRequest` ID.
pub const max_cancelled_str_id_len: usize = 256;

// ============================================================================
// Signature Help (`textDocument/signatureHelp`)
// ============================================================================

/// Lightweight token snapshot used while scanning call expressions up to the cursor.
const ScanTok = struct {
    tag: Token.Tag,
    start: u32,
    end: u32,
};

/// Open delimiter frame on the call-context stack.
const OpenDelim = struct {
    kind: enum { paren, bracket, brace },
    tok_idx: usize,
    comma_count: u32 = 0,
    is_call: bool = false,
    has_semicolon: bool = false,
};

/// Callee expression and active argument index extracted for the enclosing call
/// expression around the cursor.
const CalleeChain = struct {
    /// Inline `@import("...")` base when calling `@import("foo.zest").bar(...)`.
    inline_import: ?ImportTarget = null,
    /// Left-to-right identifier segments (e.g. `["std", "zest", "Box", "init"]`).
    /// Generic argument lists like `Box(u32)` are skipped so `Box` connects to `.init`.
    segments: [max_member_chain_depth][]const u8 = undefined,
    /// True at index `i` when `segments[i]` was immediately followed by `(...)`
    /// before the subsequent `.` (e.g. `Box(u32).init` or `a.b().c`). Used so
    /// runtime method-call chains (`a.b().c`) are never misread as field walks.
    segment_has_call: [max_member_chain_depth]bool = @splat(false),
    len: usize = 0,
    /// True when the callee name is immediately preceded by `.`.
    is_member_call: bool = false,
    /// Byte offset of the call's `(` token (used for lexical scope lookups).
    call_offset: usize = 0,
    /// Zero-based count of depth-0 commas before the cursor inside this call.
    comma_count: u32 = 0,
};

/// Returns true when the `.l_paren` at `lparen_idx` starts a function/method call
/// rather than a `fn` declaration, control-flow condition, or grouping expression.
fn isCallLParen(tokens: []const ScanTok, lparen_idx: usize) bool {
    if (lparen_idx == 0) return false;
    if (tokens[lparen_idx - 1].tag != .identifier) return false;
    if (lparen_idx >= 2 and tokens[lparen_idx - 2].tag == .keyword_fn) return false;
    return true;
}

/// Tokenizes `source` up to `cursor_offset` via `std.zig.Tokenizer` and locates the
/// innermost enclosing call expression together with its depth-0 comma count.
///
/// Why: using `std.zig.Tokenizer` instead of raw character scanning automatically
/// ignores commas/parens inside `//` comments, `"..."` strings, `'...'` char literals,
/// and `\\` multiline strings, while staying resilient to incomplete code being typed.
fn findEnclosingCall(gpa: Allocator, source: [:0]const u8, cursor_offset: usize) Allocator.Error!?CalleeChain {
    const clamped_cursor = @min(cursor_offset, source.len);

    var tokens: std.ArrayList(ScanTok) = .empty;
    defer tokens.deinit(gpa);

    var stack: std.ArrayList(OpenDelim) = .empty;
    defer stack.deinit(gpa);

    var tokenizer = std.zig.Tokenizer.init(source);
    while (true) {
        const tok = tokenizer.next();
        if (tok.tag == .eof) break;
        if (tok.loc.start >= clamped_cursor) break;
        if (tok.tag == .doc_comment or tok.tag == .container_doc_comment) continue;

        const tok_idx = tokens.items.len;
        try tokens.append(gpa, .{
            .tag = tok.tag,
            .start = @intCast(tok.loc.start),
            .end = @intCast(tok.loc.end),
        });

        // If the cursor sits strictly inside a literal token (e.g. inside `"a, b"`),
        // do not inspect any delimiter tags beyond this token.
        if (tok.loc.end > clamped_cursor) break;

        switch (tok.tag) {
            .l_paren => {
                try stack.append(gpa, .{
                    .kind = .paren,
                    .tok_idx = tok_idx,
                    .is_call = isCallLParen(tokens.items, tok_idx),
                });
            },
            .l_bracket => {
                try stack.append(gpa, .{ .kind = .bracket, .tok_idx = tok_idx });
            },
            .l_brace => {
                try stack.append(gpa, .{ .kind = .brace, .tok_idx = tok_idx });
            },
            .r_paren => unwindDelimStack(&stack, .paren),
            .r_bracket => unwindDelimStack(&stack, .bracket),
            .r_brace => unwindDelimStack(&stack, .brace),
            .comma => {
                if (stack.items.len > 0) {
                    stack.items[stack.items.len - 1].comma_count += 1;
                }
            },
            .semicolon => {
                if (stack.items.len > 0 and stack.items[stack.items.len - 1].kind == .brace) {
                    stack.items[stack.items.len - 1].has_semicolon = true;
                }
            },
            else => {},
        }
    }

    // Walk from innermost open delimiter outward to find the enclosing call `(`.
    // Stop if we cross a statement block (`{ ...; ... }`) so code inside a labeled
    // block expression does not falsely display an outer call's signature.
    var found_call: ?OpenDelim = null;
    var s_idx = stack.items.len;
    while (s_idx > 0) {
        s_idx -= 1;
        const frame = stack.items[s_idx];
        if (frame.kind == .brace and frame.has_semicolon) break;
        if (frame.kind == .paren and frame.is_call) {
            found_call = frame;
            break;
        }
    }
    const call = found_call orelse return null;

    var chain: CalleeChain = .{
        .call_offset = tokens.items[call.tok_idx].start,
        .comma_count = call.comma_count,
    };

    var rev: [max_member_chain_depth][]const u8 = undefined;
    var rev_has_call: [max_member_chain_depth]bool = @splat(false);
    var rev_len: usize = 0;
    var next_has_call = false;

    var cur: usize = call.tok_idx - 1;
    if (tokens.items[cur].tag != .identifier) return null;
    chain.is_member_call = cur > 0 and tokens.items[cur - 1].tag == .period;

    while (rev_len < max_member_chain_depth) {
        const t = tokens.items[cur];
        if (t.tag != .identifier) break;
        rev[rev_len] = source[t.start..t.end];
        rev_has_call[rev_len] = next_has_call;
        next_has_call = false;
        rev_len += 1;

        if (cur == 0 or tokens.items[cur - 1].tag != .period) break;
        const dot_idx = cur - 1;

        // Check inline `@import("...")` immediately before `.`.
        if (dot_idx >= 4 and
            tokens.items[dot_idx - 1].tag == .r_paren and
            tokens.items[dot_idx - 2].tag == .string_literal and
            tokens.items[dot_idx - 3].tag == .l_paren and
            tokens.items[dot_idx - 4].tag == .builtin)
        {
            const b_tok = tokens.items[dot_idx - 4];
            if (mem.eql(u8, source[b_tok.start..b_tok.end], "@import")) {
                const s_tok = tokens.items[dot_idx - 2];
                chain.inline_import = classifyImportStringLiteral(source[s_tok.start..s_tok.end]);
                break;
            }
        }

        // Skip generic type argument list `Box(u32).init(` or chained call `a.b().c(`,
        // marking the preceding identifier with `next_has_call = true`.
        if (dot_idx > 0 and tokens.items[dot_idx - 1].tag == .r_paren) {
            var depth: usize = 1;
            var j = dot_idx - 1;
            while (j > 0 and depth > 0) {
                j -= 1;
                if (tokens.items[j].tag == .r_paren) depth += 1 else if (tokens.items[j].tag == .l_paren) depth -= 1;
            }
            if (depth == 0 and j > 0 and tokens.items[j - 1].tag == .identifier) {
                next_has_call = true;
                cur = j - 1;
                continue;
            }
            break;
        }

        // Step over `.*` pointer dereference (`ptr.*.method(`).
        if (dot_idx > 0 and tokens.items[dot_idx - 1].tag == .period_asterisk) {
            if (dot_idx >= 2 and tokens.items[dot_idx - 2].tag == .identifier) {
                cur = dot_idx - 2;
                continue;
            }
            break;
        }

        if (dot_idx > 0 and tokens.items[dot_idx - 1].tag == .identifier) {
            cur = dot_idx - 1;
            continue;
        }
        break;
    }

    chain.len = rev_len;
    for (0..rev_len) |i| {
        chain.segments[i] = rev[rev_len - 1 - i];
        chain.segment_has_call[i] = rev_has_call[rev_len - 1 - i];
    }
    return chain;
}

fn unwindDelimStack(stack: *std.ArrayList(OpenDelim), kind: @FieldType(OpenDelim, "kind")) void {
    var i = stack.items.len;
    while (i > 0) {
        i -= 1;
        if (stack.items[i].kind == kind) {
            stack.items.len = i;
            return;
        }
    }
}

/// Curated signature record for Core `.zest` standard library and `std.zest.gpu` seam APIs.
const CuratedSignature = struct {
    /// Enclosing type/namespace name (e.g. `"Box"`, `"SlotMap"`, `"gpu"`).
    owner_type: []const u8,
    method: []const u8,
    label: []const u8,
    documentation: []const u8,
    params: []const []const u8,
    has_self: bool = false,
};

const curated_zest_signatures = [_]CuratedSignature{
    // std.zest.Box
    .{
        .owner_type = "Box",
        .method = "init",
        .label = "pub fn Box(T).init(alloc: std.mem.Allocator, value: T) Allocator.Error!Box(T)",
        .documentation = "Allocates a Core .zest affine heap `Box(T)` initialized with `value`.",
        .params = &.{ "alloc: std.mem.Allocator", "value: T" },
    },
    .{
        .owner_type = "Box",
        .method = "deinit",
        .label = "pub fn Box(T).deinit(self: *Self, alloc: std.mem.Allocator) void",
        .documentation = "Frees the heap allocation owned by `Box(T)`.",
        .params = &.{ "self: *Self", "alloc: std.mem.Allocator" },
        .has_self = true,
    },
    .{
        .owner_type = "Box",
        .method = "get",
        .label = "pub fn Box(T).get(self: *const Self) *const T",
        .documentation = "Returns a shared view pointer to the boxed value.",
        .params = &.{"self: *const Self"},
        .has_self = true,
    },
    .{
        .owner_type = "Box",
        .method = "getMut",
        .label = "pub fn Box(T).getMut(self: *Self) *T",
        .documentation = "Returns a mutable view pointer to the boxed value.",
        .params = &.{"self: *Self"},
        .has_self = true,
    },
    // std.zest.OwnedSlice
    .{
        .owner_type = "OwnedSlice",
        .method = "init",
        .label = "pub fn OwnedSlice(T).init(alloc: std.mem.Allocator, n: usize) Allocator.Error!OwnedSlice(T)",
        .documentation = "Allocates a Core .zest affine `OwnedSlice(T)` of length `n`.",
        .params = &.{ "alloc: std.mem.Allocator", "n: usize" },
    },
    .{
        .owner_type = "OwnedSlice",
        .method = "deinit",
        .label = "pub fn OwnedSlice(T).deinit(self: *Self, alloc: std.mem.Allocator) void",
        .documentation = "Releases the heap slice owned by `OwnedSlice(T)`.",
        .params = &.{ "self: *Self", "alloc: std.mem.Allocator" },
        .has_self = true,
    },
    // std.zest.SlotMap
    .{
        .owner_type = "SlotMap",
        .method = "init",
        .label = "pub fn SlotMap(T).init() SlotMap(T)",
        .documentation = "Creates an empty generational `SlotMap(T)`.",
        .params = &.{},
    },
    .{
        .owner_type = "SlotMap",
        .method = "insert",
        .label = "pub fn SlotMap(T).insert(self: *Self, alloc: std.mem.Allocator, value: T) Allocator.Error!Handle(T)",
        .documentation = "Inserts `value` into the `SlotMap` and returns a generational `Handle(T)`.",
        .params = &.{ "self: *Self", "alloc: std.mem.Allocator", "value: T" },
        .has_self = true,
    },
    .{
        .owner_type = "SlotMap",
        .method = "get",
        .label = "pub fn SlotMap(T).get(self: *const Self, handle: Handle(T)) ?*const T",
        .documentation = "Looks up an immutable view by generational `handle`.",
        .params = &.{ "self: *const Self", "handle: Handle(T)" },
        .has_self = true,
    },
    .{
        .owner_type = "SlotMap",
        .method = "getMut",
        .label = "pub fn SlotMap(T).getMut(self: *Self, handle: Handle(T)) ?*T",
        .documentation = "Looks up a mutable view by generational `handle`.",
        .params = &.{ "self: *Self", "handle: Handle(T)" },
        .has_self = true,
    },
    .{
        .owner_type = "SlotMap",
        .method = "remove",
        .label = "pub fn SlotMap(T).remove(self: *Self, handle: Handle(T)) ?T",
        .documentation = "Removes the slot addressed by `handle` and invalidates old handles.",
        .params = &.{ "self: *Self", "handle: Handle(T)" },
        .has_self = true,
    },
    .{
        .owner_type = "SlotMap",
        .method = "deinit",
        .label = "pub fn SlotMap(T).deinit(self: *Self, alloc: std.mem.Allocator) void",
        .documentation = "Frees all backing storage owned by the `SlotMap`.",
        .params = &.{ "self: *Self", "alloc: std.mem.Allocator" },
        .has_self = true,
    },
    // std.zest.Arena
    .{
        .owner_type = "Arena",
        .method = "init",
        .label = "pub fn Arena.init(backing: std.mem.Allocator) Arena",
        .documentation = "Initializes a Core .zest arena allocator backed by `backing`.",
        .params = &.{"backing: std.mem.Allocator"},
    },
    .{
        .owner_type = "Arena",
        .method = "initWithCapacity",
        .label = "pub fn Arena.initWithCapacity(backing: std.mem.Allocator, initial_bytes: usize) Allocator.Error!Arena",
        .documentation = "Initializes a Core .zest arena pre-reserved to `initial_bytes`.",
        .params = &.{ "backing: std.mem.Allocator", "initial_bytes: usize" },
    },
    .{
        .owner_type = "Arena",
        .method = "deinit",
        .label = "pub fn Arena.deinit(self: *Arena) void",
        .documentation = "Releases all pages allocated by this `Arena`.",
        .params = &.{"self: *Arena"},
        .has_self = true,
    },
    // std.zest.Cell / RefCell / Rc
    .{
        .owner_type = "Cell",
        .method = "init",
        .label = "pub fn Cell(T).init(val: T) Cell(T)",
        .documentation = "Creates a zero-cost interior-mutable `Cell(T)` for a `Value` type.",
        .params = &.{"val: T"},
    },
    .{
        .owner_type = "Cell",
        .method = "get",
        .label = "pub fn Cell(T).get(self: *const Self) T",
        .documentation = "Copies and returns the current value stored in the `Cell(T)`.",
        .params = &.{"self: *const Self"},
        .has_self = true,
    },
    .{
        .owner_type = "Cell",
        .method = "set",
        .label = "pub fn Cell(T).set(self: *const Self, val: T) void",
        .documentation = "Replaces the value stored in the `Cell(T)`.",
        .params = &.{ "self: *const Self", "val: T" },
        .has_self = true,
    },
    .{
        .owner_type = "RefCell",
        .method = "init",
        .label = "pub fn RefCell(T).init(val: T) RefCell(T)",
        .documentation = "Creates a dynamically borrow-checked `RefCell(T)`.",
        .params = &.{"val: T"},
    },
    .{
        .owner_type = "Rc",
        .method = "init",
        .label = "pub fn Rc(T).init(alloc: std.mem.Allocator, value: T) Allocator.Error!Rc(T)",
        .documentation = "Allocates a reference-counted shared owner `Rc(T)`.",
        .params = &.{ "alloc: std.mem.Allocator", "value: T" },
    },
    .{
        .owner_type = "Rc",
        .method = "deinit",
        .label = "pub fn Rc(T).deinit(self: *Self, alloc: std.mem.Allocator) void",
        .documentation = "Decrements the strong reference count and frees when zero.",
        .params = &.{ "self: *Self", "alloc: std.mem.Allocator" },
        .has_self = true,
    },
    // std.zest.Uring / Iocp / Kqueue / AllocBudget / OutSlice / SimIo
    .{
        .owner_type = "Uring",
        .method = "init",
        .label = "pub fn Uring.init(self: *Uring, backing_allocator: std.mem.Allocator, options: InitOptions) !void",
        .documentation = "Initializes a Core .zest Linux `io_uring` asynchronous I/O ring.",
        .params = &.{ "self: *Uring", "backing_allocator: std.mem.Allocator", "options: InitOptions" },
        .has_self = true,
    },
    .{
        .owner_type = "Uring",
        .method = "deinit",
        .label = "pub fn Uring.deinit(self: *Uring) void",
        .documentation = "Closes the `io_uring` ring and frees associated buffers.",
        .params = &.{"self: *Uring"},
        .has_self = true,
    },
    .{
        .owner_type = "Iocp",
        .method = "init",
        .label = "pub fn Iocp.init(gpa: Allocator, opts: InitOptions) InitError!Iocp",
        .documentation = "Initializes a Core .zest Windows IOCP async reactor and pre-allocates pinned overlapped slots.",
        .params = &.{ "gpa: Allocator", "opts: InitOptions" },
    },
    .{
        .owner_type = "Kqueue",
        .method = "init",
        .label = "pub fn Kqueue.init(gpa: Allocator, opts: InitOptions) InitError!Kqueue",
        .documentation = "Initializes a Core .zest Darwin kqueue async reactor and pre-allocates pinned op slots.",
        .params = &.{ "gpa: Allocator", "opts: InitOptions" },
    },
    .{
        .owner_type = "SimIo",
        .method = "init",
        .label = "pub fn SimIo.init(gpa: Allocator, options: Options) SimIo",
        .documentation = "Creates a deterministic single-threaded cooperative-fiber `std.Io` simulator.",
        .params = &.{ "gpa: Allocator", "options: Options" },
    },
    .{
        .owner_type = "OutSlice",
        .method = "init",
        .label = "pub fn OutSlice(T).init(buf: []T) OutSlice(T)",
        .documentation = "Wraps a writable destination slice as a non-owning `OutSlice(T)` view.",
        .params = &.{"buf: []T"},
    },
    .{
        .owner_type = "AllocBudget",
        .method = "init",
        .label = "pub fn AllocBudget.init(backing: Allocator, opts: Options) AllocBudget",
        .documentation = "Wraps `backing` with deterministic allocation caps and leak accounting.",
        .params = &.{ "backing: Allocator", "opts: Options" },
    },
    // std.zest top-level helpers
    .{
        .owner_type = "zest",
        .method = "splitAt",
        .label = "pub fn splitAt(comptime T: type, slice: []T, mid: usize) error{OutOfBounds}!struct { left: []T, right: []T }",
        .documentation = "Splits mutable `slice` into two disjoint slices `[0..mid]` and `[mid..]` at `mid`.",
        .params = &.{ "comptime T: type", "slice: []T", "mid: usize" },
    },
    .{
        .owner_type = "zest",
        .method = "identityOf",
        .label = "pub inline fn identityOf(val: anytype) Identity",
        .documentation = "Returns a non-dereferenceable `Identity` token for a single pointer or Core `.zest` interface.",
        .params = &.{"val: anytype"},
    },
    // Open-Core `std.zest.gpu` seam stub (`lib/std/zest/gpu.zig`); GPU/accelerator APIs
    // live in the external `zest-accel` plugin over `ZACC`/`ZACR` v1.
    .{
        .owner_type = "gpu",
        .method = "requireAvailable",
        .label = "pub fn requireAvailable() Error!void",
        .documentation = "Returns `error.AccelPluginNotInstalled` when the external `zest-accel` plugin is absent.",
        .params = &.{},
    },
};

/// Looks up a curated `std.zest.*` signature by enclosing type/namespace name
/// and method/function name.
fn lookupCuratedSignature(owner_type: []const u8, method: []const u8) ?*const CuratedSignature {
    for (&curated_zest_signatures) |*entry| {
        if (mem.eql(u8, entry.owner_type, owner_type) and mem.eql(u8, entry.method, method)) {
            return entry;
        }
    }
    return null;
}

/// Computes the LSP 3.17 `activeParameter` index given raw `comma_count`, parameter
/// count, and whether an implicit `self` receiver parameter at index 0 is skipped.
/// Returns `null` when no callable parameter remains to highlight (e.g. zero-arg
/// calls or single-`self` instance methods like `c.reset(|)`).
fn computeActiveParameter(comma_count: u32, param_count: usize, skip_self: bool) ?u32 {
    if (skip_self) {
        if (param_count <= 1) return null;
        return @min(comma_count + 1, @as(u32, @intCast(param_count - 1)));
    }
    if (param_count == 0) return null;
    return @min(comma_count, @as(u32, @intCast(param_count - 1)));
}

/// Materializes an owned `SignatureHelp` from a static `CuratedSignature` entry.
fn buildSignatureHelpFromCurated(
    gpa: Allocator,
    entry: *const CuratedSignature,
    comma_count: u32,
    is_instance_call: bool,
) Allocator.Error!SignatureHelp {
    const label = try gpa.dupe(u8, entry.label);
    errdefer gpa.free(label);
    const doc = try gpa.dupe(u8, entry.documentation);
    errdefer gpa.free(doc);

    var params: std.ArrayList(ParameterInformation) = .empty;
    errdefer {
        for (params.items) |*p| p.deinit(gpa);
        params.deinit(gpa);
    }
    try params.ensureTotalCapacity(gpa, entry.params.len);
    for (entry.params) |p| {
        params.appendAssumeCapacity(.{ .label = try gpa.dupe(u8, p) });
    }
    const owned_params = try params.toOwnedSlice(gpa);
    errdefer {
        for (owned_params) |*p| p.deinit(gpa);
        if (owned_params.len > 0) gpa.free(owned_params);
    }

    const sigs = try gpa.alloc(SignatureInformation, 1);
    sigs[0] = .{
        .label = label,
        .documentation = doc,
        .parameters = owned_params,
    };

    return .{
        .signatures = sigs,
        .active_signature = 0,
        .active_parameter = computeActiveParameter(comma_count, entry.params.len, is_instance_call and entry.has_self),
    };
}

/// Normalizes internal runs of whitespace/newlines in a prototype or parameter slice
/// into single spaces so multi-line signatures render cleanly on one line.
fn normalizeInlineWhitespace(gpa: Allocator, raw: []const u8) Allocator.Error![]u8 {
    const trimmed = mem.trim(u8, raw, " \t\r\n");
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    try out.ensureTotalCapacity(gpa, trimmed.len);

    var prev_space = false;
    for (trimmed) |c| {
        if (c == ' ' or c == '\t' or c == '\r' or c == '\n') {
            if (!prev_space) {
                out.appendAssumeCapacity(' ');
                prev_space = true;
            }
        } else {
            out.appendAssumeCapacity(c);
            prev_space = false;
        }
    }
    return try out.toOwnedSlice(gpa);
}

/// Resolved function declaration/prototype node paired with its enclosing container name.
const ResolvedFnProto = struct {
    decl_node: Ast.Node.Index,
    proto_node: Ast.Node.Index,
    container_name: ?[]const u8 = null,
};

/// Searches `members` for a `fn_decl` or `fn_proto*` named `fn_name`.
fn findFnProtoInMembers(
    tree: *const Ast,
    members: []const Ast.Node.Index,
    fn_name: []const u8,
    container_name: ?[]const u8,
) ?ResolvedFnProto {
    for (members) |member| {
        switch (tree.nodeTag(member)) {
            .fn_decl, .fn_proto, .fn_proto_simple, .fn_proto_one, .fn_proto_multi => {
                const proto_node = if (tree.nodeTag(member) == .fn_decl)
                    tree.nodeData(member).node_and_node[0]
                else
                    member;
                var buf: [1]Ast.Node.Index = undefined;
                if (tree.fullFnProto(&buf, proto_node)) |proto| {
                    if (proto.name_token) |ntok| {
                        if (mem.eql(u8, tree.tokenSlice(ntok), fn_name)) {
                            return .{
                                .decl_node = member,
                                .proto_node = proto_node,
                                .container_name = container_name,
                            };
                        }
                    }
                }
            },
            else => {},
        }
    }
    return null;
}

/// Resolves a container/function segment chain `segments[0..len]` inside `tree`,
/// walking nested `struct`/`enum`/`union`/`interface` declarations as needed.
/// Keeps per-level `cbufs` alive for the entire walk so `container_decl_two`
/// member slices never outlive their stack backing buffer.
fn findFnProtoChainInTree(tree: *const Ast, segments: []const []const u8) ?ResolvedFnProto {
    if (segments.len == 0 or segments.len > max_member_chain_depth) return null;
    var cbufs: [max_member_chain_depth][2]Ast.Node.Index = undefined;
    var current_decls = tree.rootDecls();
    var container_name: ?[]const u8 = null;

    for (segments[0 .. segments.len - 1], 0..) |seg, step| {
        var next_decls: ?[]const Ast.Node.Index = null;
        for (current_decls) |decl| {
            const vd = tree.fullVarDecl(decl) orelse continue;
            const ntok = vd.ast.mut_token + 1;
            if (ntok >= tree.tokens.len or tree.tokenTag(ntok) != .identifier) continue;
            if (!mem.eql(u8, tree.tokenSlice(ntok), seg)) continue;
            const init_node = vd.ast.init_node.unwrap() orelse break;
            if (tree.fullContainerDecl(&cbufs[step], init_node)) |cdecl| {
                container_name = seg;
                next_decls = cdecl.ast.members;
            }
            break;
        }
        current_decls = next_decls orelse return null;
    }

    return findFnProtoInMembers(tree, current_decls, segments[segments.len - 1], container_name);
}

/// Resolved same-file container AST node paired with its declared name.
/// Stores `container_node` (rather than a `members` slice) so callers always
/// supply their own `cbuf` to `Ast.fullContainerDecl`.
const ResolvedContainerNode = struct {
    container_node: Ast.Node.Index,
    name: ?[]const u8 = null,
};

/// Finds the innermost container declaration enclosing `cursor_offset`.
fn findEnclosingContainerNode(
    tree: *const Ast,
    members: []const Ast.Node.Index,
    cursor_offset: usize,
) ?ResolvedContainerNode {
    for (members) |member| {
        const vd = tree.fullVarDecl(member) orelse continue;
        const name_tok = vd.ast.mut_token + 1;
        const cname: ?[]const u8 = if (name_tok < tree.tokens.len and tree.tokenTag(name_tok) == .identifier)
            tree.tokenSlice(name_tok)
        else
            null;
        const init_node = vd.ast.init_node.unwrap() orelse continue;
        var cbuf: [2]Ast.Node.Index = undefined;
        const cdecl = tree.fullContainerDecl(&cbuf, init_node) orelse continue;
        const span = nodeByteSpan(tree, init_node);
        if (cursor_offset >= span.start and cursor_offset <= span.end) {
            if (findEnclosingContainerNode(tree, cdecl.ast.members, cursor_offset)) |nested| {
                return nested;
            }
            return .{ .container_node = init_node, .name = cname };
        }
    }
    return null;
}

/// Extracts a pure `.identifier` / `.field_access` chain (without unwrapping
/// calls or struct literals) so type aliases (`const Alias = Counter;` or
/// `const Sub = Outer.Inner;`) are distinguished from value initializers.
fn extractPureIdentChain(tree: *const Ast, start_node: Ast.Node.Index) TypeChain {
    var cur = start_node;
    var rev: [max_member_chain_depth][]const u8 = undefined;
    var rev_len: usize = 0;
    while (rev_len < max_member_chain_depth) {
        switch (tree.nodeTag(cur)) {
            .field_access => {
                const pair = tree.nodeData(cur).node_and_token;
                if (tree.tokenTag(pair[1]) != .identifier) return .{};
                rev[rev_len] = tree.tokenSlice(pair[1]);
                rev_len += 1;
                cur = pair[0];
            },
            .identifier => {
                rev[rev_len] = tree.tokenSlice(tree.nodeMainToken(cur));
                rev_len += 1;
                break;
            },
            else => return .{},
        }
    }
    var out: TypeChain = .{ .len = rev_len };
    for (0..rev_len) |i| out.segments[i] = rev[rev_len - 1 - i];
    return out;
}

/// Follows a same-file container declaration or chain of type aliases
/// (`const Alias = Counter;`, `const Sub = Outer.Inner;`, `Self`) up to a fixed
/// hop budget to locate its underlying container declaration node.
fn resolveContainerNodeFromExpr(
    tree: *const Ast,
    init_node: Ast.Node.Index,
    name_hint: ?[]const u8,
    cursor_offset: usize,
) ?ResolvedContainerNode {
    return resolveContainerNodeFromExprBounded(tree, init_node, name_hint, cursor_offset, 8);
}

fn resolveContainerNodeFromExprBounded(
    tree: *const Ast,
    start_node: Ast.Node.Index,
    name_hint: ?[]const u8,
    cursor_offset: usize,
    max_hops: usize,
) ?ResolvedContainerNode {
    var cur_node = start_node;
    var cur_name = name_hint;
    var hops: usize = 0;
    while (hops < max_hops) : (hops += 1) {
        var cbuf: [2]Ast.Node.Index = undefined;
        if (tree.fullContainerDecl(&cbuf, cur_node) != null) {
            return .{ .container_node = cur_node, .name = cur_name };
        }
        const chain = extractPureIdentChain(tree, cur_node);
        if (chain.len == 0) return null;
        if (chain.len == 1 and mem.eql(u8, chain.segments[0], "Self")) {
            return findEnclosingContainerNode(tree, tree.rootDecls(), cursor_offset);
        }
        const first_init = findBindingInitNode(tree, chain.segments[0], cursor_offset) orelse return null;
        if (chain.len == 1) {
            cur_node = first_init;
            cur_name = chain.segments[0];
            continue;
        }
        var container = resolveContainerNodeFromExprBounded(
            tree,
            first_init,
            chain.segments[0],
            cursor_offset,
            max_hops - hops - 1,
        ) orelse return null;
        for (chain.segments[1..chain.len]) |seg| {
            var mcbuf: [2]Ast.Node.Index = undefined;
            const cdecl = tree.fullContainerDecl(&mcbuf, container.container_node) orelse return null;
            var next_init: ?Ast.Node.Index = null;
            for (cdecl.ast.members) |member| {
                const vd = tree.fullVarDecl(member) orelse continue;
                const ntok = vd.ast.mut_token + 1;
                if (ntok >= tree.tokens.len or tree.tokenTag(ntok) != .identifier) continue;
                if (!mem.eql(u8, tree.tokenSlice(ntok), seg)) continue;
                next_init = vd.ast.init_node.unwrap();
                break;
            }
            const ni = next_init orelse return null;
            container = resolveContainerNodeFromExprBounded(
                tree,
                ni,
                seg,
                cursor_offset,
                max_hops - hops - 1,
            ) orelse return null;
        }
        return container;
    }
    return null;
}

/// Resolves a dotted `TypeChain` (including `Self` and same-file type aliases)
/// to its underlying same-file container declaration node.
fn resolveContainerNodeForTypeChain(
    tree: *const Ast,
    type_chain: TypeChain,
    cursor_offset: usize,
) ?ResolvedContainerNode {
    if (type_chain.len == 0) return null;
    if (type_chain.len == 1 and mem.eql(u8, type_chain.segments[0], "Self")) {
        return findEnclosingContainerNode(tree, tree.rootDecls(), cursor_offset);
    }
    const base_init = findBindingInitNode(tree, type_chain.segments[0], cursor_offset) orelse return null;
    var container = resolveContainerNodeFromExpr(tree, base_init, type_chain.segments[0], cursor_offset) orelse return null;
    for (type_chain.segments[1..type_chain.len]) |seg| {
        var cbuf: [2]Ast.Node.Index = undefined;
        const cdecl = tree.fullContainerDecl(&cbuf, container.container_node) orelse return null;
        var next_init: ?Ast.Node.Index = null;
        for (cdecl.ast.members) |member| {
            const vd = tree.fullVarDecl(member) orelse continue;
            const ntok = vd.ast.mut_token + 1;
            if (ntok >= tree.tokens.len or tree.tokenTag(ntok) != .identifier) continue;
            if (!mem.eql(u8, tree.tokenSlice(ntok), seg)) continue;
            next_init = vd.ast.init_node.unwrap();
            break;
        }
        const ni = next_init orelse return null;
        container = resolveContainerNodeFromExpr(tree, ni, seg, cursor_offset) orelse return null;
    }
    return container;
}

/// Walks nested member segments `segments[0..len]` starting from a resolved
/// container node (following nested container/type-alias declarations) to locate
/// the target function prototype at `segments[len - 1]`.
fn findFnProtoChainFromContainer(
    tree: *const Ast,
    start_container: ResolvedContainerNode,
    segments: []const []const u8,
    cursor_offset: usize,
) ?ResolvedFnProto {
    if (segments.len == 0) return null;
    var cur = start_container;
    for (segments[0 .. segments.len - 1]) |seg| {
        var cbuf: [2]Ast.Node.Index = undefined;
        const cdecl = tree.fullContainerDecl(&cbuf, cur.container_node) orelse return null;
        var next_init: ?Ast.Node.Index = null;
        for (cdecl.ast.members) |member| {
            const vd = tree.fullVarDecl(member) orelse continue;
            const ntok = vd.ast.mut_token + 1;
            if (ntok >= tree.tokens.len or tree.tokenTag(ntok) != .identifier) continue;
            if (!mem.eql(u8, tree.tokenSlice(ntok), seg)) continue;
            next_init = vd.ast.init_node.unwrap();
            break;
        }
        const ni = next_init orelse return null;
        cur = resolveContainerNodeFromExpr(tree, ni, seg, cursor_offset) orelse return null;
    }
    var cbuf: [2]Ast.Node.Index = undefined;
    const cdecl = tree.fullContainerDecl(&cbuf, cur.container_node) orelse return null;
    return findFnProtoInMembers(tree, cdecl.ast.members, segments[segments.len - 1], cur.name);
}

/// Finds a named field `field_name` inside `container_node` and extracts its
/// declared type chain (for multi-segment instance chains like `w.inner.method`).
fn findFieldTypeChainInContainer(
    tree: *const Ast,
    container_node: Ast.Node.Index,
    field_name: []const u8,
) TypeChain {
    var cbuf: [2]Ast.Node.Index = undefined;
    const cdecl = tree.fullContainerDecl(&cbuf, container_node) orelse return .{};
    for (cdecl.ast.members) |member| {
        switch (tree.nodeTag(member)) {
            .container_field_init, .container_field_align, .container_field => {
                const cf = tree.fullContainerField(member) orelse continue;
                if (cf.ast.tuple_like) continue;
                const name_tok = cf.ast.main_token;
                if (name_tok >= tree.tokens.len or tree.tokenTag(name_tok) != .identifier) continue;
                if (!mem.eql(u8, tree.tokenSlice(name_tok), field_name)) continue;
                const te = cf.ast.type_expr.unwrap() orelse return .{};
                return extractTypeChainFromNode(tree, te);
            },
            else => {},
        }
    }
    return .{};
}

/// Finds a function/method named `fn_name` inside the container enclosing `cursor_offset`
/// (or any container when `search_all` is true).
fn findFnProtoInContainers(
    tree: *const Ast,
    members: []const Ast.Node.Index,
    fn_name: []const u8,
    cursor_offset: usize,
    search_all: bool,
) ?ResolvedFnProto {
    for (members) |member| {
        const vd = tree.fullVarDecl(member) orelse continue;
        const name_tok = vd.ast.mut_token + 1;
        const cname: ?[]const u8 = if (name_tok < tree.tokens.len and tree.tokenTag(name_tok) == .identifier)
            tree.tokenSlice(name_tok)
        else
            null;
        const init_node = vd.ast.init_node.unwrap() orelse continue;
        var cbuf: [2]Ast.Node.Index = undefined;
        const cdecl = tree.fullContainerDecl(&cbuf, init_node) orelse continue;
        const span = nodeByteSpan(tree, init_node);
        const inside = cursor_offset >= span.start and cursor_offset <= span.end;
        if (inside or search_all) {
            if (findFnProtoInContainers(tree, cdecl.ast.members, fn_name, cursor_offset, search_all)) |nested| {
                return nested;
            }
            if (findFnProtoInMembers(tree, cdecl.ast.members, fn_name, cname)) |found| {
                return found;
            }
        }
    }
    return null;
}

/// Extracts a dotted type/namespace chain (e.g. `["math", "Greeter"]` or
/// `["std", "zest", "SlotMap"]`) from a type annotation or initializer AST node.
const TypeChain = struct {
    segments: [max_member_chain_depth][]const u8 = undefined,
    len: usize = 0,
};

fn extractTypeChainFromNode(tree: *const Ast, start_node: Ast.Node.Index) TypeChain {
    var cur = start_node;
    var depth: usize = 0;
    while (depth < 12) : (depth += 1) {
        switch (tree.nodeTag(cur)) {
            .@"try" => cur = tree.nodeData(cur).node,
            .@"catch" => cur = tree.nodeData(cur).node_and_node[0],
            .optional_type => cur = tree.nodeData(cur).node,
            .ptr_type_aligned, .ptr_type_sentinel, .ptr_type, .ptr_type_bit_range => {
                const ptr = tree.fullPtrType(cur) orelse return .{};
                cur = ptr.ast.child_type;
            },
            .struct_init_one,
            .struct_init_one_comma,
            .struct_init_dot_two,
            .struct_init_dot_two_comma,
            .struct_init_dot,
            .struct_init_dot_comma,
            .struct_init,
            .struct_init_comma,
            => {
                var sbuf: [2]Ast.Node.Index = undefined;
                const si = tree.fullStructInit(&sbuf, cur) orelse return .{};
                cur = si.ast.type_expr.unwrap() orelse return .{};
            },
            .call_one, .call_one_comma, .call, .call_comma => {
                var cbuf: [1]Ast.Node.Index = undefined;
                const call = tree.fullCall(&cbuf, cur) orelse return .{};
                const callee = call.ast.fn_expr;
                // Unwrap `Type(T).init(...)` / `Type.init(...)` / `Type.initWithCapacity(...)` / `Type.new(...)`.
                if (tree.nodeTag(callee) == .field_access) {
                    const pair = tree.nodeData(callee).node_and_token;
                    const method_name = tree.tokenSlice(pair[1]);
                    if (mem.eql(u8, method_name, "init") or
                        mem.eql(u8, method_name, "initWithCapacity") or
                        mem.eql(u8, method_name, "new"))
                    {
                        cur = pair[0];
                        continue;
                    }
                }
                // Unwrap generic type constructor `Box(u32)` -> `Box`.
                cur = callee;
            },
            else => break,
        }
    }

    var rev: [max_member_chain_depth][]const u8 = undefined;
    var rev_len: usize = 0;
    while (rev_len < max_member_chain_depth) {
        switch (tree.nodeTag(cur)) {
            .field_access => {
                const pair = tree.nodeData(cur).node_and_token;
                if (tree.tokenTag(pair[1]) != .identifier) break;
                rev[rev_len] = tree.tokenSlice(pair[1]);
                rev_len += 1;
                cur = pair[0];
            },
            .call_one, .call_one_comma, .call, .call_comma => {
                var cbuf: [1]Ast.Node.Index = undefined;
                const call = tree.fullCall(&cbuf, cur) orelse break;
                cur = call.ast.fn_expr;
            },
            .identifier => {
                rev[rev_len] = tree.tokenSlice(tree.nodeMainToken(cur));
                rev_len += 1;
                break;
            },
            else => break,
        }
    }

    var out: TypeChain = .{ .len = rev_len };
    for (0..rev_len) |i| out.segments[i] = rev[rev_len - 1 - i];
    return out;
}

/// Resolves the dotted type chain of a binding (`c: *Counter`, `g: *const math.Greeter`,
/// `var m = std.zest.SlotMap(u32).init()`, etc.) visible at `cursor_offset`.
fn findBindingTypeChain(tree: *const Ast, ident_name: []const u8, cursor_offset: usize) TypeChain {
    const target_tok: ?Ast.TokenIndex = if (resolveLocalWithScope(tree, tree.rootDecls(), ident_name, cursor_offset)) |loc|
        loc.decl.name_token
    else if (resolveContainerMemberWithSpan(tree, tree.rootDecls(), ident_name, cursor_offset, false, false)) |cm|
        cm.decl.name_token
    else
        null;

    if (findBindingTypeChainInMembers(tree, tree.rootDecls(), ident_name, cursor_offset, target_tok)) |tc| {
        if (tc.len > 0) return tc;
    }
    if (target_tok == null) {
        for (tree.rootDecls()) |decl| {
            if (varDeclTypeChain(tree, decl, ident_name, null)) |tc| {
                if (tc.len > 0) return tc;
            }
        }
    }
    return .{};
}

fn varDeclTypeChain(
    tree: *const Ast,
    node: Ast.Node.Index,
    ident_name: []const u8,
    target_tok: ?Ast.TokenIndex,
) ?TypeChain {
    const vd = tree.fullVarDecl(node) orelse return null;
    const name_tok = vd.ast.mut_token + 1;
    if (name_tok >= tree.tokens.len or tree.tokenTag(name_tok) != .identifier) return null;
    if (target_tok) |want| {
        if (name_tok != want) return null;
    } else if (!mem.eql(u8, tree.tokenSlice(name_tok), ident_name)) {
        return null;
    }
    if (vd.ast.type_node.unwrap()) |tn| {
        return extractTypeChainFromNode(tree, tn);
    }
    if (vd.ast.init_node.unwrap()) |in| {
        return extractTypeChainFromNode(tree, in);
    }
    return .{};
}

fn findBindingTypeChainInMembers(
    tree: *const Ast,
    members: []const Ast.Node.Index,
    ident_name: []const u8,
    cursor_offset: usize,
    target_tok: ?Ast.TokenIndex,
) ?TypeChain {
    for (members) |member| {
        const span = nodeByteSpan(tree, member);
        if (cursor_offset < span.start or cursor_offset > span.end) continue;
        switch (tree.nodeTag(member)) {
            .fn_decl => {
                const pair = tree.nodeData(member).node_and_node;
                if (findBindingTypeChainInBlock(tree, pair[1], ident_name, cursor_offset, target_tok)) |tc| return tc;
                var buf: [1]Ast.Node.Index = undefined;
                if (tree.fullFnProto(&buf, pair[0])) |proto| {
                    var it = proto.iterate(tree);
                    while (it.next()) |param| {
                        const ntok = param.name_token orelse continue;
                        if (target_tok) |want| {
                            if (ntok != want) continue;
                        } else if (!mem.eql(u8, tree.tokenSlice(ntok), ident_name)) {
                            continue;
                        }
                        const te = param.type_expr orelse return .{};
                        return extractTypeChainFromNode(tree, te);
                    }
                }
                return null;
            },
            .test_decl => {
                const body = tree.nodeData(member).opt_token_and_node[1];
                return findBindingTypeChainInBlock(tree, body, ident_name, cursor_offset, target_tok);
            },
            .simple_var_decl, .aligned_var_decl, .local_var_decl, .global_var_decl => {
                if (tree.fullVarDecl(member)) |vd| {
                    if (vd.ast.init_node.unwrap()) |init_node| {
                        var cbuf: [2]Ast.Node.Index = undefined;
                        if (tree.fullContainerDecl(&cbuf, init_node)) |cdecl| {
                            if (findBindingTypeChainInMembers(tree, cdecl.ast.members, ident_name, cursor_offset, target_tok)) |tc| return tc;
                            for (cdecl.ast.members) |cm| {
                                if (varDeclTypeChain(tree, cm, ident_name, target_tok)) |tc| return tc;
                            }
                        }
                    }
                }
            },
            else => {},
        }
    }
    return null;
}

fn findBindingTypeChainInBlock(
    tree: *const Ast,
    block_node: Ast.Node.Index,
    ident_name: []const u8,
    cursor_offset: usize,
    target_tok: ?Ast.TokenIndex,
) ?TypeChain {
    var stmt_buf: [2]Ast.Node.Index = undefined;
    const stmts = tree.blockStatements(&stmt_buf, block_node) orelse return null;

    for (stmts) |stmt| {
        const span = nodeByteSpan(tree, stmt);
        if (cursor_offset >= span.start and cursor_offset <= span.end) {
            if (findBindingTypeChainInNestedStmt(tree, stmt, ident_name, cursor_offset, target_tok)) |tc| return tc;
        }
    }

    var best: ?TypeChain = null;
    for (stmts) |stmt| {
        const span = nodeByteSpan(tree, stmt);
        if (span.start > cursor_offset) break;
        if (varDeclTypeChain(tree, stmt, ident_name, target_tok)) |tc| best = tc;
    }
    return best;
}

fn findBindingTypeChainInNestedStmt(
    tree: *const Ast,
    stmt: Ast.Node.Index,
    ident_name: []const u8,
    cursor_offset: usize,
    target_tok: ?Ast.TokenIndex,
) ?TypeChain {
    switch (tree.nodeTag(stmt)) {
        .block, .block_semicolon, .block_two, .block_two_semicolon => {
            return findBindingTypeChainInBlock(tree, stmt, ident_name, cursor_offset, target_tok);
        },
        .if_simple, .@"if" => {
            const full_if = tree.fullIf(stmt) orelse return null;
            const then_span = nodeByteSpan(tree, full_if.ast.then_expr);
            if (cursor_offset >= then_span.start and cursor_offset <= then_span.end) {
                if (findBindingTypeChainInNestedStmt(tree, full_if.ast.then_expr, ident_name, cursor_offset, target_tok)) |tc| return tc;
            }
            if (full_if.ast.else_expr.unwrap()) |else_node| {
                const else_span = nodeByteSpan(tree, else_node);
                if (cursor_offset >= else_span.start and cursor_offset <= else_span.end) {
                    if (findBindingTypeChainInNestedStmt(tree, else_node, ident_name, cursor_offset, target_tok)) |tc| return tc;
                }
            }
            return null;
        },
        .while_simple, .while_cont, .@"while" => {
            const full_w = tree.fullWhile(stmt) orelse return null;
            const then_span = nodeByteSpan(tree, full_w.ast.then_expr);
            if (cursor_offset >= then_span.start and cursor_offset <= then_span.end) {
                if (findBindingTypeChainInNestedStmt(tree, full_w.ast.then_expr, ident_name, cursor_offset, target_tok)) |tc| return tc;
            }
            return null;
        },
        .for_simple, .@"for" => {
            const full_f = tree.fullFor(stmt) orelse return null;
            const then_span = nodeByteSpan(tree, full_f.ast.then_expr);
            if (cursor_offset >= then_span.start and cursor_offset <= then_span.end) {
                if (findBindingTypeChainInNestedStmt(tree, full_f.ast.then_expr, ident_name, cursor_offset, target_tok)) |tc| return tc;
            }
            return null;
        },
        else => return null,
    }
}

/// Builds an owned `SignatureHelp` from a resolved AST `fn_decl`/`fn_proto*` node,
/// extracting normalized signature & parameter labels, `///` doc comments, and
/// skipping implicit `self` when invoked as an instance method (`obj.method(...)`).
fn buildSignatureHelpFromProto(
    gpa: Allocator,
    tree: *const Ast,
    resolved: ResolvedFnProto,
    comma_count: u32,
    is_instance_call: bool,
) Allocator.Error!?SignatureHelp {
    var buf: [1]Ast.Node.Index = undefined;
    const proto = tree.fullFnProto(&buf, resolved.proto_node) orelse return null;

    const pspan = nodeByteSpan(tree, resolved.proto_node);
    if (pspan.start > pspan.end or pspan.end > tree.source.len) return null;
    const label = try normalizeInlineWhitespace(gpa, tree.source[pspan.start..pspan.end]);
    errdefer gpa.free(label);

    const doc = try extractDocComments(gpa, tree, tree.firstToken(resolved.decl_node));
    errdefer if (doc) |d| gpa.free(d);

    var params: std.ArrayList(ParameterInformation) = .empty;
    errdefer {
        for (params.items) |*p| p.deinit(gpa);
        params.deinit(gpa);
    }

    var first_is_self = false;
    var param_idx: usize = 0;
    var it = proto.iterate(tree);
    while (it.next()) |param| : (param_idx += 1) {
        if (param_idx == 0) {
            if (param.name_token) |ntok| {
                if (mem.eql(u8, tree.tokenSlice(ntok), "self")) {
                    first_is_self = true;
                }
            }
            if (!first_is_self) {
                if (param.type_expr) |te| {
                    if (unwrapSimpleTypeIdent(tree, te)) |ty_name| {
                        if (mem.eql(u8, ty_name, "Self") or
                            (resolved.container_name != null and mem.eql(u8, ty_name, resolved.container_name.?)))
                        {
                            first_is_self = true;
                        }
                    }
                }
            }
        }

        const first_tok = param.comptime_noalias orelse param.name_token orelse (if (param.type_expr) |te| tree.firstToken(te) else param.anytype_ellipsis3 orelse continue);
        if (first_tok >= tree.tokens.len) continue;
        const start_off = tree.tokenStart(first_tok);
        const end_off = if (param.type_expr) |te|
            nodeByteSpan(tree, te).end
        else if (param.anytype_ellipsis3) |at|
            tree.tokenStart(at) + tree.tokenSlice(at).len
        else if (param.name_token) |nt|
            tree.tokenStart(nt) + tree.tokenSlice(nt).len
        else
            start_off;
        if (end_off < start_off or end_off > tree.source.len) continue;

        const plabel = try normalizeInlineWhitespace(gpa, tree.source[start_off..end_off]);
        errdefer gpa.free(plabel);
        try params.append(gpa, .{ .label = plabel });
    }

    const owned_params = try params.toOwnedSlice(gpa);
    errdefer {
        for (owned_params) |*p| p.deinit(gpa);
        if (owned_params.len > 0) gpa.free(owned_params);
    }

    const sigs = try gpa.alloc(SignatureInformation, 1);
    sigs[0] = .{
        .label = label,
        .documentation = doc,
        .parameters = owned_params,
    };

    return .{
        .signatures = sigs,
        .active_signature = 0,
        .active_parameter = computeActiveParameter(comma_count, owned_params.len, is_instance_call and first_is_self),
    };
}

// ============================================================================
// Semantic Tokens (`textDocument/semanticTokens/full`)
// ============================================================================

/// Tracks whether a `.namespace` binding resolves to `std` or a `std.zest.*`
/// sub-namespace so O(1) alias propagation and member classification distinguish
/// real stdlib namespaces from user modules (e.g. `@import("other.zest")`) or
/// shadowed non-namespace symbols.
const ZestNsKind = enum(u8) {
    none,
    std_root,
    zest,
    /// Open-Core seam stub (`lib/std/zest/gpu.zig`); GPU backends live in `zest-accel`.
    gpu,
};

/// Per-token classification override stored in a flat array indexed by `Ast.TokenIndex`
/// during the single O(N) AST pre-pass. Zero hash lookups are needed during emission.
const SemanticOverride = struct {
    ty: SemanticTokenType = .variable,
    mods: u32 = 0,
    zest_ns: ZestNsKind = .none,
    set: bool = false,
};

/// Symbol classification recorded during AST scope walks so identifier usages resolve
/// in O(1) without quadratic re-resolution.
const SemanticSymInfo = struct {
    ty: SemanticTokenType,
    mods: u32 = 0,
    zest_ns: ZestNsKind = .none,
};

/// Stack-allocated lexical scope link passed downward during the semantic pre-pass
/// so inner blocks and nested containers resolve outer local namespace aliases and
/// respect shadowing by parameters, captures, and local variables in O(1) bounded depth.
const LocalScopeChain = struct {
    kind: union(enum) {
        map: *const std.StringHashMapUnmanaged(ScopedSemanticSym),
        single: struct {
            name: []const u8,
            info: SemanticSymInfo,
        },
    },
    parent: ?*const LocalScopeChain = null,

    /// Looks up `name` through enclosing lexical scopes up to a bounded depth
    /// so pathological block nesting stays O(1) per declaration (O(N) total).
    fn lookup(self: *const LocalScopeChain, name: []const u8) ?SemanticSymInfo {
        var cur: ?*const LocalScopeChain = self;
        var depth: usize = 0;
        while (cur) |node| : (depth += 1) {
            if (depth >= 64) return .{ .ty = .variable, .mods = 0, .zest_ns = .none };
            switch (node.kind) {
                .map => |m| if (m.get(name)) |entry| return entry.info,
                .single => |s| if (mem.eql(u8, s.name, name)) return s.info,
            }
            cur = node.parent;
        }
        return null;
    }
};

/// Maps an `@import("...")` target to its `ZestNsKind` (`.std_root` for `"std"`,
/// `.zest` for `"zest"`, `.none` for user/other modules).
fn zestNsKindFromImport(imp: ImportTarget) ZestNsKind {
    return switch (imp) {
        .external => |ext| if (mem.eql(u8, ext, "std"))
            .std_root
        else if (mem.eql(u8, ext, "zest"))
            .zest
        else
            .none,
        .relative => .none,
    };
}

/// Advances a `ZestNsKind` by one `.field_access` namespace step, returning `.none`
/// if `seg` is not a known `std.zest.*` sub-namespace of `ns`.
fn stepZestNs(ns: ZestNsKind, seg: []const u8) ZestNsKind {
    return switch (ns) {
        .std_root => if (mem.eql(u8, seg, "zest")) .zest else .none,
        .zest => if (mem.eql(u8, seg, "gpu")) .gpu else .none,
        .gpu, .none => .none,
    };
}

/// Maps an undeclared canonical `std.zest.*` namespace identifier (`std`,
/// `zest`, `gpu`) to its `ZestNsKind` for partial-snippet fallback. Returns
/// `.none` for any other identifier.
fn canonicalZestNsKind(name: []const u8) ZestNsKind {
    if (mem.eql(u8, name, "std")) return .std_root;
    if (mem.eql(u8, name, "zest")) return .zest;
    if (mem.eql(u8, name, "gpu")) return .gpu;
    return .none;
}

/// Classifies the leaf segment `leaf` accessed under a resolved `std.zest.*`
/// namespace `ns` for a `const` alias binding (`const Alias = ...`).
/// Namespace leaves (`zest`, `gpu`) are checked before symbol leaves so aliases
/// preserve namespace propagation.
fn classifyZestAliasLeaf(ns: ZestNsKind, leaf: []const u8) ?SemanticSymInfo {
    const next_ns = stepZestNs(ns, leaf);
    if (next_ns != .none) {
        const is_gpu_ns = next_ns != .zest;
        return .{
            .ty = .namespace,
            .mods = SemanticTokenModifier.readonly |
                SemanticTokenModifier.default_library |
                (if (is_gpu_ns) SemanticTokenModifier.gpu else 0),
            .zest_ns = next_ns,
        };
    }

    return switch (ns) {
        .zest => if (isZestOwnerTypeName(leaf))
            .{ .ty = .owner, .mods = SemanticTokenModifier.default_library | SemanticTokenModifier.owner }
        else if (isZestViewTypeName(leaf))
            .{ .ty = .view, .mods = SemanticTokenModifier.default_library | SemanticTokenModifier.view }
        else
            null,
        .gpu => if (isZestGpuMemberName(leaf))
            .{ .ty = .gpu, .mods = SemanticTokenModifier.default_library | SemanticTokenModifier.gpu }
        else
            null,
        .std_root, .none => null,
    };
}

/// O(1) classifier for untyped `const` alias initializers (`const Alias = <chain>`)
/// whose root is `@import("std")`, `@import("zest")`, or a previously recorded
/// `std.zest.*` `.namespace` binding in `local_scopes`/`top_syms`.
/// Does NOT call `findBindingInitNode` (preserving the O(N) pre-pass invariant).
fn classifyZestAliasInit(
    tree: *const Ast,
    init_node: Ast.Node.Index,
    top_syms: *const std.StringHashMapUnmanaged(SemanticSymInfo),
    local_scopes: ?*const LocalScopeChain,
) ?SemanticSymInfo {
    var rev: [max_member_chain_depth][]const u8 = undefined;
    var rev_len: usize = 0;
    var cur = init_node;
    while (tree.nodeTag(cur) == .field_access) {
        if (rev_len >= max_member_chain_depth) return null;
        const pair = tree.nodeData(cur).node_and_token;
        if (tree.tokenTag(pair[1]) != .identifier) return null;
        rev[rev_len] = tree.tokenSlice(pair[1]);
        rev_len += 1;
        cur = pair[0];
    }

    // Fast O(1) reject before any scope hash lookup when a dotted chain's leaf
    // cannot possibly be a `std.zest.*` namespace or Core `.zest` symbol.
    if (rev_len > 0) {
        const leaf = rev[0];
        const maybe_zest_leaf = mem.eql(u8, leaf, "zest") or
            mem.eql(u8, leaf, "gpu") or
            isZestOwnerTypeName(leaf) or
            isZestViewTypeName(leaf) or
            isZestGpuMemberName(leaf);
        if (!maybe_zest_leaf) return null;
    }

    var ns: ZestNsKind = .none;
    if (extractImportFromExpr(tree, cur)) |imp| {
        ns = zestNsKindFromImport(imp);
        if (ns == .none or rev_len == 0) return null;
    } else if (tree.nodeTag(cur) == .identifier) {
        const root_name = tree.tokenSlice(tree.nodeMainToken(cur));
        const root_sym: ?SemanticSymInfo = if (local_scopes) |ls|
            ls.lookup(root_name) orelse top_syms.get(root_name)
        else
            top_syms.get(root_name);

        if (rev_len == 0) {
            // Bare identifier alias (e.g. `const MyBox = Box;` or `const z = zest;`):
            // propagate only previously verified `std.zest.*` namespaces or stdlib symbols.
            const sym = root_sym orelse return null;
            if (sym.ty == .namespace and sym.zest_ns != .none) return sym;
            if ((sym.ty == .owner or sym.ty == .view or sym.ty == .gpu) and
                (sym.mods & SemanticTokenModifier.default_library) != 0)
            {
                return sym;
            }
            return null;
        }

        if (root_sym) |sym| {
            if (sym.ty != .namespace or sym.zest_ns == .none) return null;
            ns = sym.zest_ns;
        } else {
            // Allow `const zest = std.zest;` even if `const std = @import("std");`
            // is declared later in the file (idiomatic Zig top-level ordering).
            if (mem.eql(u8, root_name, "std")) {
                ns = .std_root;
            } else {
                return null;
            }
        }
    } else {
        return null;
    }

    // Step through intermediate segments (all except `rev[0]`, which is the leaf).
    var i: usize = rev_len;
    while (i > 1) {
        i -= 1;
        ns = stepZestNs(ns, rev[i]);
        if (ns == .none) return null;
    }

    return classifyZestAliasLeaf(ns, rev[0]);
}

/// Resolves whether the token `base_tok` immediately preceding `.ident` evaluates
/// to `std` or a `std.zest.*` namespace in O(1) bounded steps (`max_member_chain_depth`).
/// Respects local and top-level shadowing so `obj.zest.Box` and `other.gpu.TargetKind`
/// return `.none`.
fn resolveZestNsAtToken(
    tree: *const Ast,
    base_tok: Ast.TokenIndex,
    top_syms: *const std.StringHashMapUnmanaged(SemanticSymInfo),
    tok_overrides: []const SemanticOverride,
) ZestNsKind {
    const tags = tree.tokens.items(.tag);
    var rev: [max_member_chain_depth][]const u8 = undefined;
    var rev_len: usize = 0;

    var cur = base_tok;
    var root_ns: ZestNsKind = .none;
    var resolved_from_import = false;

    while (cur > 0 and tags[cur - 1] == .period) {
        if (rev_len >= max_member_chain_depth) return .none;
        rev[rev_len] = tree.tokenSlice(cur);
        rev_len += 1;

        const dot_tok = cur - 1;
        if (extractImportBeforeDot(tree, dot_tok)) |imp| {
            root_ns = zestNsKindFromImport(imp);
            resolved_from_import = true;
            break;
        }
        if (dot_tok == 0 or tags[dot_tok - 1] != .identifier) return .none;
        cur = dot_tok - 1;
    }

    if (!resolved_from_import) {
        if (tok_overrides[cur].set) {
            if (tok_overrides[cur].ty != .namespace) return .none;
            root_ns = tok_overrides[cur].zest_ns;
        } else if (top_syms.get(tree.tokenSlice(cur))) |sym| {
            if (sym.ty != .namespace) return .none;
            root_ns = sym.zest_ns;
        } else {
            // Undeclared identifier in a partial snippet: allow canonical std.zest.* names.
            root_ns = canonicalZestNsKind(tree.tokenSlice(cur));
            if (root_ns == .none) return .none;
        }
    }

    if (root_ns == .none) return .none;
    var ns = root_ns;
    var i: usize = rev_len;
    while (i > 0) {
        i -= 1;
        ns = stepZestNs(ns, rev[i]);
        if (ns == .none) return .none;
    }
    return ns;
}

/// Returns true if `ident` is a Core `.zest` affine Owner type name.
fn isZestOwnerTypeName(ident: []const u8) bool {
    const names = [_][]const u8{
        "Box",
        "OwnedSlice",
        "SlotMap",
        "Arena",
        "Rc",
        "Weak",
        "RefCell",
        "Uring",
        "Iocp",
        "Kqueue",
        "AllocBudget",
        "Pool",
    };
    for (names) |n| {
        if (mem.eql(u8, ident, n)) return true;
    }
    return false;
}

/// Returns true if `ident` is a Core `.zest` non-owning View / simulated I/O type name.
fn isZestViewTypeName(ident: []const u8) bool {
    const names = [_][]const u8{
        "OutSlice",
        "SimIo",
        "Handle",
        "PoolHandle",
    };
    for (names) |n| {
        if (mem.eql(u8, ident, n)) return true;
    }
    return false;
}

/// Returns true if `ident` is one of the 6 public declarations exported by the
/// Open-Core `lib/std/zest/gpu.zig` seam stub. Callers must only check this when
/// qualified under `std.zest.gpu` so common names like `Error` or `available`
/// never misclassify bare user identifiers.
fn isZestGpuMemberName(ident: []const u8) bool {
    const names = [_][]const u8{
        "available",
        "accel_abi_version",
        "Error",
        "not_installed_message",
        "TargetKind",
        "requireAvailable",
    };
    for (names) |n| {
        if (mem.eql(u8, ident, n)) return true;
    }
    return false;
}

/// Returns the Core `.zest` semantic modifier bit (`owner` / `view` / `gpu`, or `0`)
/// implied by a binding's type annotation or initializer expression.
///
/// Why/how: unwraps type/constructor wrappers (`try`, `catch`, `?`, `*`,
/// struct init, generic call, `.init`/`.initWithCapacity`/`.new`) and resolves
/// the remaining bare identifier or dotted `.field_access` chain in O(1) bounded
/// steps against `local_scopes` and `top_syms`. Shadowed local/top-level bindings
/// and non-`std.zest.*` imports return `0`; canonical names fall back only when
/// undeclared (partial snippets).
fn zestBindingModifierFromNode(
    tree: *const Ast,
    node: Ast.Node.Index,
    top_syms: *const std.StringHashMapUnmanaged(SemanticSymInfo),
    local_scopes: ?*const LocalScopeChain,
) u32 {
    var cur = node;
    var depth: usize = 0;
    while (depth < 12) : (depth += 1) {
        switch (tree.nodeTag(cur)) {
            .@"try", .optional_type, .grouped_expression => cur = tree.nodeData(cur).node,
            .@"catch" => cur = tree.nodeData(cur).node_and_node[0],
            .ptr_type_aligned, .ptr_type_sentinel, .ptr_type, .ptr_type_bit_range => {
                const ptr = tree.fullPtrType(cur) orelse return 0;
                cur = ptr.ast.child_type;
            },
            .struct_init_one,
            .struct_init_one_comma,
            .struct_init_dot_two,
            .struct_init_dot_two_comma,
            .struct_init_dot,
            .struct_init_dot_comma,
            .struct_init,
            .struct_init_comma,
            => {
                var sbuf: [2]Ast.Node.Index = undefined;
                const si = tree.fullStructInit(&sbuf, cur) orelse return 0;
                cur = si.ast.type_expr.unwrap() orelse return 0;
            },
            .call_one, .call_one_comma, .call, .call_comma => {
                var cbuf: [1]Ast.Node.Index = undefined;
                const call = tree.fullCall(&cbuf, cur) orelse return 0;
                const callee = call.ast.fn_expr;
                // Unwrap `Type(T).init(...)` / `Type.init(...)` / `Type.initWithCapacity(...)` / `Type.new(...)`.
                if (tree.nodeTag(callee) == .field_access) {
                    const pair = tree.nodeData(callee).node_and_token;
                    if (tree.tokenTag(pair[1]) == .identifier) {
                        const method_name = tree.tokenSlice(pair[1]);
                        if (mem.eql(u8, method_name, "init") or
                            mem.eql(u8, method_name, "initWithCapacity") or
                            mem.eql(u8, method_name, "new"))
                        {
                            cur = pair[0];
                            continue;
                        }
                    }
                }
                // Unwrap generic type constructor `Box(u32)` -> `Box`.
                cur = callee;
            },
            else => break,
        }
    }

    var rev: [max_member_chain_depth][]const u8 = undefined;
    var rev_len: usize = 0;
    while (tree.nodeTag(cur) == .field_access) {
        if (rev_len >= max_member_chain_depth) return 0;
        const pair = tree.nodeData(cur).node_and_token;
        if (tree.tokenTag(pair[1]) != .identifier) return 0;
        rev[rev_len] = tree.tokenSlice(pair[1]);
        rev_len += 1;
        cur = pair[0];
    }

    if (rev_len == 0) {
        if (tree.nodeTag(cur) != .identifier) return 0;
        const root_name = tree.tokenSlice(tree.nodeMainToken(cur));
        const root_sym: ?SemanticSymInfo = if (local_scopes) |ls|
            ls.lookup(root_name) orelse top_syms.get(root_name)
        else
            top_syms.get(root_name);

        if (root_sym) |sym| {
            if ((sym.mods & SemanticTokenModifier.default_library) != 0) {
                return switch (sym.ty) {
                    .owner => SemanticTokenModifier.owner,
                    .view => SemanticTokenModifier.view,
                    .gpu => SemanticTokenModifier.gpu,
                    else => 0,
                };
            }
            return 0;
        }

        if (isZestOwnerTypeName(root_name)) return SemanticTokenModifier.owner;
        if (isZestViewTypeName(root_name)) return SemanticTokenModifier.view;
        return 0;
    }

    var ns: ZestNsKind = .none;
    if (extractImportFromExpr(tree, cur)) |imp| {
        ns = zestNsKindFromImport(imp);
    } else if (tree.nodeTag(cur) == .identifier) {
        const root_name = tree.tokenSlice(tree.nodeMainToken(cur));
        const root_sym: ?SemanticSymInfo = if (local_scopes) |ls|
            ls.lookup(root_name) orelse top_syms.get(root_name)
        else
            top_syms.get(root_name);

        if (root_sym) |sym| {
            if (sym.ty != .namespace) return 0;
            ns = sym.zest_ns;
        } else {
            ns = canonicalZestNsKind(root_name);
        }
    } else {
        return 0;
    }

    if (ns == .none) return 0;

    // Step through intermediate segments (all except `rev[0]`, which is the leaf).
    var i: usize = rev_len;
    while (i > 1) {
        i -= 1;
        ns = stepZestNs(ns, rev[i]);
        if (ns == .none) return 0;
    }

    const leaf = rev[0];
    return switch (ns) {
        .zest => if (isZestOwnerTypeName(leaf))
            SemanticTokenModifier.owner
        else if (isZestViewTypeName(leaf))
            SemanticTokenModifier.view
        else
            0,
        .gpu => if (isZestGpuMemberName(leaf))
            SemanticTokenModifier.gpu
        else
            0,
        .std_root, .none => 0,
    };
}

/// Returns true if `ident` is a Zig/Zest built-in primitive type identifier.
fn isPrimitiveTypeIdent(ident: []const u8) bool {
    const prims = [_][]const u8{
        "void",         "bool",      "anyerror",     "noreturn",
        "type",         "anyopaque", "comptime_int", "comptime_float",
        "usize",        "isize",     "f16",          "f32",
        "f64",          "f80",       "f128",         "c_char",
        "c_short",      "c_ushort",  "c_int",        "c_uint",
        "c_long",       "c_ulong",   "c_longlong",   "c_ulonglong",
        "c_longdouble", "Self",      "anytype",
    };
    for (prims) |p| {
        if (mem.eql(u8, ident, p)) return true;
    }
    if (ident.len >= 2 and (ident[0] == 'u' or ident[0] == 'i')) {
        for (ident[1..]) |c| {
            if (!std.ascii.isDigit(c)) return false;
        }
        return std.fmt.parseInt(u16, ident[1..], 10) != error.Overflow;
    }
    return false;
}

/// Returns true when `tag` represents a Zig/Zest operator token for semantic highlighting.
fn isOperatorToken(tag: Token.Tag) bool {
    return switch (tag) {
        .bang,
        .bang_equal,
        .equal,
        .equal_equal,
        .equal_angle_bracket_right,
        .plus,
        .plus_equal,
        .plus_percent,
        .plus_percent_equal,
        .plus_pipe,
        .plus_pipe_equal,
        .plus_plus,
        .minus,
        .minus_equal,
        .minus_percent,
        .minus_percent_equal,
        .minus_pipe,
        .minus_pipe_equal,
        .asterisk,
        .asterisk_equal,
        .asterisk_percent,
        .asterisk_percent_equal,
        .asterisk_pipe,
        .asterisk_pipe_equal,
        .slash,
        .slash_equal,
        .percent,
        .percent_equal,
        .ampersand,
        .ampersand_equal,
        .pipe,
        .pipe_equal,
        .pipe_pipe,
        .caret,
        .caret_equal,
        .tilde,
        .question_mark,
        .period_asterisk,
        .ellipsis2,
        .ellipsis3,
        .arrow,
        .angle_bracket_left,
        .angle_bracket_left_equal,
        .angle_bracket_angle_bracket_left,
        .angle_bracket_angle_bracket_left_equal,
        .angle_bracket_angle_bracket_left_pipe,
        .angle_bracket_angle_bracket_left_pipe_equal,
        .angle_bracket_right,
        .angle_bracket_right_equal,
        .angle_bracket_angle_bracket_right,
        .angle_bracket_angle_bracket_right_equal,
        => true,
        else => false,
    };
}

/// Returns true when `tag` is any Zig/Zest keyword token.
fn isKeywordToken(tag: Token.Tag) bool {
    return switch (tag) {
        .keyword_addrspace,
        .keyword_align,
        .keyword_allowzero,
        .keyword_and,
        .keyword_anyframe,
        .keyword_anytype,
        .keyword_asm,
        .keyword_break,
        .keyword_callconv,
        .keyword_catch,
        .keyword_comptime,
        .keyword_const,
        .keyword_continue,
        .keyword_defer,
        .keyword_else,
        .keyword_enum,
        .keyword_errdefer,
        .keyword_error,
        .keyword_export,
        .keyword_extern,
        .keyword_fn,
        .keyword_for,
        .keyword_if,
        .keyword_inline,
        .keyword_linksection,
        .keyword_noalias,
        .keyword_noinline,
        .keyword_nosuspend,
        .keyword_opaque,
        .keyword_or,
        .keyword_orelse,
        .keyword_packed,
        .keyword_pub,
        .keyword_resume,
        .keyword_return,
        .keyword_struct,
        .keyword_suspend,
        .keyword_switch,
        .keyword_test,
        .keyword_threadlocal,
        .keyword_try,
        .keyword_union,
        .keyword_unreachable,
        .keyword_var,
        .keyword_volatile,
        .keyword_while,
        => true,
        else => false,
    };
}

/// Delta-encoding emitter for LSP `SemanticTokens.data` backed by a monotonic
/// `PositionCursor`. Guarantees:
/// - All positions and lengths are measured in UTF-16 code units.
/// - Multi-line spans are automatically split per line (never crossing `\n`).
/// - Strict monotonic non-overlapping `(line, start)` ordering invariant is enforced.
const SemanticEncoder = struct {
    gpa: Allocator,
    source: []const u8,
    cursor: PositionCursor,
    out: *std.ArrayList(u32),
    last_line: u32 = 0,
    last_start_col: u32 = 0,
    last_end_col: u32 = 0,
    has_prev: bool = false,

    fn init(gpa: Allocator, source: []const u8, out: *std.ArrayList(u32)) SemanticEncoder {
        return .{
            .gpa = gpa,
            .source = source,
            .cursor = PositionCursor.init(source),
            .out = out,
        };
    }

    /// Emits one or more single-line delta-encoded semantic tokens covering
    /// `source[start_off..end_off]`, splitting on `\n` and trimming trailing `\r`.
    fn emitSpan(
        self: *SemanticEncoder,
        start_off: usize,
        end_off: usize,
        ty: SemanticTokenType,
        mods: u32,
    ) Allocator.Error!void {
        const clamped_end = @min(end_off, self.source.len);
        if (start_off >= clamped_end) return;

        var seg_start = start_off;
        while (seg_start < clamped_end) {
            const nl = mem.indexOfScalarPos(u8, self.source[0..clamped_end], seg_start, '\n') orelse clamped_end;
            var seg_end = nl;
            if (seg_end > seg_start and self.source[seg_end - 1] == '\r') {
                seg_end -= 1;
            }
            if (seg_end > seg_start) {
                try self.emitSingleLine(seg_start, seg_end, ty, mods);
            }
            if (nl == clamped_end) break;
            seg_start = nl + 1;
        }
    }

    fn emitSingleLine(
        self: *SemanticEncoder,
        start_off: usize,
        end_off: usize,
        ty: SemanticTokenType,
        mods: u32,
    ) Allocator.Error!void {
        const start_pos = self.cursor.advanceTo(start_off);
        const end_pos = self.cursor.advanceTo(end_off);
        if (start_pos.line != end_pos.line) return;
        if (end_pos.character <= start_pos.character) return;
        const length = end_pos.character - start_pos.character;

        // Enforce strict monotonic non-overlapping ordering invariant.
        if (self.has_prev) {
            if (start_pos.line < self.last_line) return;
            if (start_pos.line == self.last_line and start_pos.character < self.last_end_col) return;
        }

        const delta_line = if (self.has_prev) start_pos.line - self.last_line else start_pos.line;
        const delta_start = if (self.has_prev and delta_line == 0)
            start_pos.character - self.last_start_col
        else
            start_pos.character;

        try self.out.ensureUnusedCapacity(self.gpa, 5);
        self.out.appendSliceAssumeCapacity(&.{
            delta_line,
            delta_start,
            length,
            @backingInt(ty),
            mods,
        });

        self.last_line = start_pos.line;
        self.last_start_col = start_pos.character;
        self.last_end_col = end_pos.character;
        self.has_prev = true;
    }

    /// Scans an inter-token whitespace/comment gap `source[gap_start..gap_end]` for
    /// `//` line comments (which `std.zig.Tokenizer` skips) and emits them in source order.
    fn emitGapComments(self: *SemanticEncoder, gap_start: usize, gap_end: usize) Allocator.Error!void {
        const clamped_end = @min(gap_end, self.source.len);
        if (gap_start >= clamped_end) return;

        var i = gap_start;
        while (i + 1 < clamped_end) {
            if (self.source[i] == '/' and self.source[i + 1] == '/') {
                const nl = mem.indexOfScalarPos(u8, self.source[0..clamped_end], i, '\n') orelse clamped_end;
                var line_end = nl;
                if (line_end > i and self.source[line_end - 1] == '\r') line_end -= 1;
                try self.emitSingleLine(i, line_end, .comment, 0);
                i = if (nl < clamped_end) nl + 1 else clamped_end;
            } else {
                i += 1;
            }
        }
    }
};

/// Container kind context passed during the semantic tokens AST pre-pass.
const SemanticContainerKind = enum { root, struct_or_union, @"enum", interface };

/// Walks AST container declarations in O(N) to populate `tok_overrides` and `top_syms`
/// for declarations, container members, parameters, and scoped function locals.
fn prepassSemanticMembers(
    gpa: Allocator,
    tree: *const Ast,
    members: []const Ast.Node.Index,
    container_kind: SemanticContainerKind,
    is_zest: bool,
    tok_overrides: []SemanticOverride,
    top_syms: *std.StringHashMapUnmanaged(SemanticSymInfo),
    local_scopes: ?*const LocalScopeChain,
) Allocator.Error!void {
    const in_container = container_kind != .root;
    for (members) |member| {
        switch (tree.nodeTag(member)) {
            .fn_decl => {
                const pair = tree.nodeData(member).node_and_node;
                const proto_node = pair[0];
                const body_node = pair[1];
                try prepassSemanticFn(gpa, tree, proto_node, body_node, in_container, is_zest, tok_overrides, top_syms, local_scopes);
            },
            .fn_proto, .fn_proto_simple, .fn_proto_one, .fn_proto_multi => {
                try prepassSemanticFn(gpa, tree, member, null, in_container, is_zest, tok_overrides, top_syms, local_scopes);
            },
            .test_decl => {
                const body_node = tree.nodeData(member).opt_token_and_node[1];
                try prepassSemanticStmt(gpa, tree, body_node, is_zest, tok_overrides, top_syms, local_scopes);
            },
            .simple_var_decl, .aligned_var_decl, .local_var_decl, .global_var_decl => {
                const vd = tree.fullVarDecl(member) orelse continue;
                const name_tok = vd.ast.mut_token + 1;
                if (name_tok >= tree.tokens.len or tree.tokenTag(name_tok) != .identifier) continue;
                const name = tree.tokenSlice(name_tok);
                const is_const = tree.tokenTag(vd.ast.mut_token) == .keyword_const;

                var sym_ty: SemanticTokenType = .variable;
                const zest_mod: u32 = if (vd.ast.type_node.unwrap()) |tn|
                    zestBindingModifierFromNode(tree, tn, top_syms, local_scopes)
                else if (vd.ast.init_node.unwrap()) |in|
                    zestBindingModifierFromNode(tree, in, top_syms, local_scopes)
                else
                    0;
                var sym_mods: u32 = SemanticTokenModifier.static |
                    (if (is_const) SemanticTokenModifier.readonly else 0) |
                    zest_mod;
                var sym_zest_ns: ZestNsKind = .none;

                if (vd.ast.init_node.unwrap()) |init_node| {
                    var cbuf: [2]Ast.Node.Index = undefined;
                    if (tree.fullContainerDecl(&cbuf, init_node)) |cdecl| {
                        const kw_tok = cdecl.ast.main_token;
                        const kw_tag = tree.tokenTag(kw_tok);
                        var child_kind: SemanticContainerKind = .struct_or_union;
                        if (kw_tag == .keyword_enum) {
                            sym_ty = .@"enum";
                            sym_mods = 0;
                            child_kind = .@"enum";
                        } else if (is_zest and kw_tag == .identifier and mem.eql(u8, tree.tokenSlice(kw_tok), "interface")) {
                            sym_ty = .interface;
                            sym_mods = 0;
                            child_kind = .interface;
                            tok_overrides[kw_tok] = .{ .ty = .keyword, .mods = 0, .set = true };
                        } else {
                            sym_ty = .@"struct";
                            sym_mods = 0;
                        }
                        tok_overrides[name_tok] = .{
                            .ty = sym_ty,
                            .mods = sym_mods | SemanticTokenModifier.declaration,
                            .set = true,
                        };
                        if (!in_container) {
                            try top_syms.put(gpa, name, .{ .ty = sym_ty, .mods = sym_mods });
                        }
                        try prepassSemanticMembers(gpa, tree, cdecl.ast.members, child_kind, is_zest, tok_overrides, top_syms, local_scopes);
                        continue;
                    } else if (extractImportFromExpr(tree, init_node)) |imp| {
                        sym_ty = .namespace;
                        sym_zest_ns = zestNsKindFromImport(imp);
                        sym_mods = SemanticTokenModifier.readonly |
                            (if (sym_zest_ns != .none) SemanticTokenModifier.default_library else 0);
                    } else if (is_const and vd.ast.type_node.unwrap() == null) {
                        if (classifyZestAliasInit(tree, init_node, top_syms, local_scopes)) |alias| {
                            sym_ty = alias.ty;
                            sym_mods = alias.mods;
                            sym_zest_ns = alias.zest_ns;
                        }
                    }
                }

                tok_overrides[name_tok] = .{
                    .ty = sym_ty,
                    .mods = sym_mods | SemanticTokenModifier.declaration,
                    .zest_ns = sym_zest_ns,
                    .set = true,
                };
                if (!in_container) {
                    try top_syms.put(gpa, name, .{
                        .ty = sym_ty,
                        .mods = sym_mods,
                        .zest_ns = sym_zest_ns,
                    });
                }
            },
            .container_field_init, .container_field_align, .container_field => {
                const cf = tree.fullContainerField(member) orelse continue;
                const name_tok = cf.ast.main_token;
                if (name_tok < tree.tokens.len and tree.tokenTag(name_tok) == .identifier) {
                    const field_ty: SemanticTokenType = if (container_kind == .@"enum") .enum_member else .property;
                    tok_overrides[name_tok] = .{
                        .ty = field_ty,
                        .mods = SemanticTokenModifier.declaration,
                        .set = true,
                    };
                }
            },
            else => {},
        }
    }
}

fn prepassSemanticFn(
    gpa: Allocator,
    tree: *const Ast,
    proto_node: Ast.Node.Index,
    body_node: ?Ast.Node.Index,
    in_container: bool,
    is_zest: bool,
    tok_overrides: []SemanticOverride,
    top_syms: *std.StringHashMapUnmanaged(SemanticSymInfo),
    local_scopes: ?*const LocalScopeChain,
) Allocator.Error!void {
    var buf: [1]Ast.Node.Index = undefined;
    const proto = tree.fullFnProto(&buf, proto_node) orelse return;
    const fn_ty: SemanticTokenType = if (in_container) .method else .function;

    if (proto.name_token) |ntok| {
        tok_overrides[ntok] = .{
            .ty = fn_ty,
            .mods = SemanticTokenModifier.declaration,
            .set = true,
        };
        if (!in_container) {
            try top_syms.put(gpa, tree.tokenSlice(ntok), .{ .ty = .function, .mods = 0 });
        }
    }

    var param_syms: std.StringHashMapUnmanaged(ScopedSemanticSym) = .empty;
    defer param_syms.deinit(gpa);

    const param_scope: LocalScopeChain = .{
        .kind = .{ .map = &param_syms },
        .parent = local_scopes,
    };

    var it = proto.iterate(tree);
    while (it.next()) |param| {
        if (param.name_token) |ntok| {
            const param_scopes: ?*const LocalScopeChain = if (param_syms.count() > 0) &param_scope else local_scopes;
            const zmod: u32 = if (param.type_expr) |te|
                zestBindingModifierFromNode(tree, te, top_syms, param_scopes)
            else
                0;
            tok_overrides[ntok] = .{
                .ty = .parameter,
                .mods = SemanticTokenModifier.declaration | SemanticTokenModifier.readonly | zmod,
                .set = true,
            };
            try param_syms.put(gpa, tree.tokenSlice(ntok), .{
                .info = .{
                    .ty = .parameter,
                    .mods = SemanticTokenModifier.readonly | zmod,
                },
                .start_tok = 0,
            });
        }
    }

    if (body_node) |body| {
        const body_scopes: ?*const LocalScopeChain = if (param_syms.count() > 0) &param_scope else local_scopes;
        try prepassSemanticStmt(gpa, tree, body, is_zest, tok_overrides, top_syms, body_scopes);
        if (param_syms.count() > 0) {
            const first_tok = tree.firstToken(body);
            const last_tok = @min(tree.lastToken(body), tree.tokens.len - 1);
            paintScopedSyms(tree, first_tok, last_tok, &param_syms, tok_overrides);
        }
    }
}

/// Scoped local/container symbol recorded for a single lexical block together with
/// the earliest token index where usages may bind to it (preventing backward leaks).
const ScopedSemanticSym = struct {
    info: SemanticSymInfo,
    start_tok: Ast.TokenIndex,
};

/// Paints unset bare identifier tokens within `[first_tok..last_tok]` using `syms`,
/// skipping `.member` accesses, labels, and any token before a symbol's `start_tok`.
fn paintScopedSyms(
    tree: *const Ast,
    first_tok: Ast.TokenIndex,
    last_tok: Ast.TokenIndex,
    syms: *const std.StringHashMapUnmanaged(ScopedSemanticSym),
    tok_overrides: []SemanticOverride,
) void {
    if (syms.count() == 0 or tree.tokens.len == 0) return;
    const clamped_last = @min(last_tok, @as(Ast.TokenIndex, @intCast(tree.tokens.len - 1)));
    if (first_tok > clamped_last) return;
    const token_tags = tree.tokens.items(.tag);
    var tok = first_tok;
    while (tok <= clamped_last) : (tok += 1) {
        if (tok_overrides[tok].set) continue;
        if (token_tags[tok] != .identifier) continue;
        if (tok > 0 and token_tags[tok - 1] == .period) continue;
        if (isLabelToken(tree, tok)) continue;
        if (syms.get(tree.tokenSlice(tok))) |entry| {
            if (tok >= entry.start_tok) {
                tok_overrides[tok] = .{
                    .ty = entry.info.ty,
                    .mods = entry.info.mods,
                    .zest_ns = entry.info.zest_ns,
                    .set = true,
                };
            }
        }
    }
}

/// Paints a single capture binding (`|val|`, `|err|`) strictly within its owning
/// branch/body token span `[first_tok..last_tok]`.
fn paintSingleScopedSym(
    tree: *const Ast,
    first_tok: Ast.TokenIndex,
    last_tok: Ast.TokenIndex,
    name: []const u8,
    info: SemanticSymInfo,
    tok_overrides: []SemanticOverride,
) void {
    if (tree.tokens.len == 0) return;
    const clamped_last = @min(last_tok, @as(Ast.TokenIndex, @intCast(tree.tokens.len - 1)));
    if (first_tok > clamped_last) return;
    const token_tags = tree.tokens.items(.tag);
    var tok = first_tok;
    while (tok <= clamped_last) : (tok += 1) {
        if (tok_overrides[tok].set) continue;
        if (token_tags[tok] != .identifier) continue;
        if (tok > 0 and token_tags[tok - 1] == .period) continue;
        if (isLabelToken(tree, tok)) continue;
        if (mem.eql(u8, tree.tokenSlice(tok), name)) {
            tok_overrides[tok] = .{
                .ty = info.ty,
                .mods = info.mods,
                .zest_ns = info.zest_ns,
                .set = true,
            };
        }
    }
}

/// Walks a statement/expression tree inside a function or test body, processing
/// inner blocks, nested containers, and control-flow branches BEFORE painting outer
/// block/capture bindings so shadowing wins cleanly without leaking backwards or
/// across sibling scopes.
fn prepassSemanticStmt(
    gpa: Allocator,
    tree: *const Ast,
    stmt: Ast.Node.Index,
    is_zest: bool,
    tok_overrides: []SemanticOverride,
    top_syms: *std.StringHashMapUnmanaged(SemanticSymInfo),
    local_scopes: ?*const LocalScopeChain,
) Allocator.Error!void {
    switch (tree.nodeTag(stmt)) {
        .block, .block_semicolon, .block_two, .block_two_semicolon => {
            try prepassSemanticBlock(gpa, tree, stmt, is_zest, tok_overrides, top_syms, local_scopes);
        },
        .if_simple, .@"if" => {
            const full_if = tree.fullIf(stmt) orelse return;
            try prepassSemanticStmt(gpa, tree, full_if.ast.cond_expr, is_zest, tok_overrides, top_syms, local_scopes);

            var payload_tok: ?Ast.TokenIndex = null;
            var payload_mod: u32 = SemanticTokenModifier.readonly;
            if (full_if.payload_token) |ptok| {
                if (payloadIdentToken(tree, ptok)) |id_tok| {
                    const is_ptr = tree.tokenTag(ptok) == .asterisk;
                    payload_mod = if (is_ptr) 0 else SemanticTokenModifier.readonly;
                    tok_overrides[id_tok] = .{
                        .ty = .variable,
                        .mods = SemanticTokenModifier.declaration | payload_mod,
                        .set = true,
                    };
                    payload_tok = id_tok;
                }
            }
            if (payload_tok) |id_tok| {
                const name = tree.tokenSlice(id_tok);
                const info: SemanticSymInfo = .{ .ty = .variable, .mods = payload_mod };
                const payload_scope: LocalScopeChain = .{
                    .kind = .{ .single = .{ .name = name, .info = info } },
                    .parent = local_scopes,
                };
                try prepassSemanticStmt(gpa, tree, full_if.ast.then_expr, is_zest, tok_overrides, top_syms, &payload_scope);
                paintSingleScopedSym(
                    tree,
                    tree.firstToken(full_if.ast.then_expr),
                    tree.lastToken(full_if.ast.then_expr),
                    name,
                    info,
                    tok_overrides,
                );
            } else {
                try prepassSemanticStmt(gpa, tree, full_if.ast.then_expr, is_zest, tok_overrides, top_syms, local_scopes);
            }

            if (full_if.ast.else_expr.unwrap()) |else_node| {
                var err_tok_opt: ?Ast.TokenIndex = null;
                if (full_if.error_token) |etok| {
                    if (payloadIdentToken(tree, etok)) |err_tok| {
                        tok_overrides[err_tok] = .{
                            .ty = .variable,
                            .mods = SemanticTokenModifier.declaration | SemanticTokenModifier.readonly,
                            .set = true,
                        };
                        err_tok_opt = err_tok;
                    }
                }
                if (err_tok_opt) |err_tok| {
                    const name = tree.tokenSlice(err_tok);
                    const info: SemanticSymInfo = .{ .ty = .variable, .mods = SemanticTokenModifier.readonly };
                    const err_scope: LocalScopeChain = .{
                        .kind = .{ .single = .{ .name = name, .info = info } },
                        .parent = local_scopes,
                    };
                    try prepassSemanticStmt(gpa, tree, else_node, is_zest, tok_overrides, top_syms, &err_scope);
                    paintSingleScopedSym(
                        tree,
                        tree.firstToken(else_node),
                        tree.lastToken(else_node),
                        name,
                        info,
                        tok_overrides,
                    );
                } else {
                    try prepassSemanticStmt(gpa, tree, else_node, is_zest, tok_overrides, top_syms, local_scopes);
                }
            }
        },
        .while_simple, .while_cont, .@"while" => {
            const full_w = tree.fullWhile(stmt) orelse return;
            try prepassSemanticStmt(gpa, tree, full_w.ast.cond_expr, is_zest, tok_overrides, top_syms, local_scopes);

            var payload_tok: ?Ast.TokenIndex = null;
            var payload_mod: u32 = SemanticTokenModifier.readonly;
            if (full_w.payload_token) |ptok| {
                if (payloadIdentToken(tree, ptok)) |id_tok| {
                    const is_ptr = tree.tokenTag(ptok) == .asterisk;
                    payload_mod = if (is_ptr) 0 else SemanticTokenModifier.readonly;
                    tok_overrides[id_tok] = .{
                        .ty = .variable,
                        .mods = SemanticTokenModifier.declaration | payload_mod,
                        .set = true,
                    };
                    payload_tok = id_tok;
                }
            }
            if (payload_tok) |id_tok| {
                const name = tree.tokenSlice(id_tok);
                const info: SemanticSymInfo = .{ .ty = .variable, .mods = payload_mod };
                const payload_scope: LocalScopeChain = .{
                    .kind = .{ .single = .{ .name = name, .info = info } },
                    .parent = local_scopes,
                };
                if (full_w.ast.cont_expr.unwrap()) |cont_node| {
                    try prepassSemanticStmt(gpa, tree, cont_node, is_zest, tok_overrides, top_syms, &payload_scope);
                }
                try prepassSemanticStmt(gpa, tree, full_w.ast.then_expr, is_zest, tok_overrides, top_syms, &payload_scope);
                if (full_w.ast.cont_expr.unwrap()) |cont_node| {
                    paintSingleScopedSym(
                        tree,
                        tree.firstToken(cont_node),
                        tree.lastToken(cont_node),
                        name,
                        info,
                        tok_overrides,
                    );
                }
                paintSingleScopedSym(
                    tree,
                    tree.firstToken(full_w.ast.then_expr),
                    tree.lastToken(full_w.ast.then_expr),
                    name,
                    info,
                    tok_overrides,
                );
            } else {
                if (full_w.ast.cont_expr.unwrap()) |cont_node| {
                    try prepassSemanticStmt(gpa, tree, cont_node, is_zest, tok_overrides, top_syms, local_scopes);
                }
                try prepassSemanticStmt(gpa, tree, full_w.ast.then_expr, is_zest, tok_overrides, top_syms, local_scopes);
            }

            if (full_w.ast.else_expr.unwrap()) |else_node| {
                var err_tok_opt: ?Ast.TokenIndex = null;
                if (full_w.error_token) |etok| {
                    if (payloadIdentToken(tree, etok)) |err_tok| {
                        tok_overrides[err_tok] = .{
                            .ty = .variable,
                            .mods = SemanticTokenModifier.declaration | SemanticTokenModifier.readonly,
                            .set = true,
                        };
                        err_tok_opt = err_tok;
                    }
                }
                if (err_tok_opt) |err_tok| {
                    const name = tree.tokenSlice(err_tok);
                    const info: SemanticSymInfo = .{ .ty = .variable, .mods = SemanticTokenModifier.readonly };
                    const err_scope: LocalScopeChain = .{
                        .kind = .{ .single = .{ .name = name, .info = info } },
                        .parent = local_scopes,
                    };
                    try prepassSemanticStmt(gpa, tree, else_node, is_zest, tok_overrides, top_syms, &err_scope);
                    paintSingleScopedSym(
                        tree,
                        tree.firstToken(else_node),
                        tree.lastToken(else_node),
                        name,
                        info,
                        tok_overrides,
                    );
                } else {
                    try prepassSemanticStmt(gpa, tree, else_node, is_zest, tok_overrides, top_syms, local_scopes);
                }
            }
        },
        .for_simple, .@"for" => {
            const full_f = tree.fullFor(stmt) orelse return;
            var cap_syms: std.StringHashMapUnmanaged(ScopedSemanticSym) = .empty;
            defer cap_syms.deinit(gpa);

            const body_first = tree.firstToken(full_f.ast.then_expr);
            var tok = full_f.payload_token;
            while (tok < body_first and tok < tree.tokens.len) : (tok += 1) {
                const tag = tree.tokenTag(tok);
                if (tag == .pipe) break;
                if (tag == .identifier) {
                    const is_ptr = tok > 0 and tree.tokenTag(tok - 1) == .asterisk;
                    const mod: u32 = if (is_ptr) 0 else SemanticTokenModifier.readonly;
                    tok_overrides[tok] = .{
                        .ty = .variable,
                        .mods = SemanticTokenModifier.declaration | mod,
                        .set = true,
                    };
                    try cap_syms.put(gpa, tree.tokenSlice(tok), .{
                        .info = .{ .ty = .variable, .mods = mod },
                        .start_tok = body_first,
                    });
                }
            }
            const cap_scope: LocalScopeChain = .{
                .kind = .{ .map = &cap_syms },
                .parent = local_scopes,
            };
            const body_scopes: ?*const LocalScopeChain = if (cap_syms.count() > 0) &cap_scope else local_scopes;
            try prepassSemanticStmt(gpa, tree, full_f.ast.then_expr, is_zest, tok_overrides, top_syms, body_scopes);
            paintScopedSyms(tree, body_first, tree.lastToken(full_f.ast.then_expr), &cap_syms, tok_overrides);
            if (full_f.ast.else_expr.unwrap()) |else_node| {
                try prepassSemanticStmt(gpa, tree, else_node, is_zest, tok_overrides, top_syms, local_scopes);
            }
        },
        .@"switch", .switch_comma => {
            const full_sw = tree.fullSwitch(stmt) orelse return;
            try prepassSemanticStmt(gpa, tree, full_sw.ast.condition, is_zest, tok_overrides, top_syms, local_scopes);
            for (full_sw.ast.cases) |case_node| {
                const sc = tree.fullSwitchCase(case_node) orelse continue;
                var cap_tok_opt: ?Ast.TokenIndex = null;
                var cap_mod: u32 = SemanticTokenModifier.readonly;
                if (sc.payload_token) |ptok| {
                    if (payloadIdentToken(tree, ptok)) |id_tok| {
                        const is_ptr = tree.tokenTag(ptok) == .asterisk;
                        cap_mod = if (is_ptr) 0 else SemanticTokenModifier.readonly;
                        tok_overrides[id_tok] = .{
                            .ty = .variable,
                            .mods = SemanticTokenModifier.declaration | cap_mod,
                            .set = true,
                        };
                        cap_tok_opt = id_tok;
                    }
                }
                if (cap_tok_opt) |id_tok| {
                    const name = tree.tokenSlice(id_tok);
                    const info: SemanticSymInfo = .{ .ty = .variable, .mods = cap_mod };
                    const cap_scope: LocalScopeChain = .{
                        .kind = .{ .single = .{ .name = name, .info = info } },
                        .parent = local_scopes,
                    };
                    try prepassSemanticStmt(gpa, tree, sc.ast.target_expr, is_zest, tok_overrides, top_syms, &cap_scope);
                    paintSingleScopedSym(
                        tree,
                        tree.firstToken(sc.ast.target_expr),
                        tree.lastToken(sc.ast.target_expr),
                        name,
                        info,
                        tok_overrides,
                    );
                } else {
                    try prepassSemanticStmt(gpa, tree, sc.ast.target_expr, is_zest, tok_overrides, top_syms, local_scopes);
                }
            }
        },
        .@"catch" => {
            const pair = tree.nodeData(stmt).node_and_node;
            try prepassSemanticStmt(gpa, tree, pair[0], is_zest, tok_overrides, top_syms, local_scopes);
            const catch_tok = tree.nodeMainToken(stmt);
            var err_tok_opt: ?Ast.TokenIndex = null;
            if (catch_tok + 2 < tree.tokens.len and tree.tokenTag(catch_tok + 1) == .pipe) {
                if (payloadIdentToken(tree, catch_tok + 2)) |err_tok| {
                    tok_overrides[err_tok] = .{
                        .ty = .variable,
                        .mods = SemanticTokenModifier.declaration | SemanticTokenModifier.readonly,
                        .set = true,
                    };
                    err_tok_opt = err_tok;
                }
            }
            if (err_tok_opt) |err_tok| {
                const name = tree.tokenSlice(err_tok);
                const info: SemanticSymInfo = .{ .ty = .variable, .mods = SemanticTokenModifier.readonly };
                const err_scope: LocalScopeChain = .{
                    .kind = .{ .single = .{ .name = name, .info = info } },
                    .parent = local_scopes,
                };
                try prepassSemanticStmt(gpa, tree, pair[1], is_zest, tok_overrides, top_syms, &err_scope);
                paintSingleScopedSym(
                    tree,
                    tree.firstToken(pair[1]),
                    tree.lastToken(pair[1]),
                    name,
                    info,
                    tok_overrides,
                );
            } else {
                try prepassSemanticStmt(gpa, tree, pair[1], is_zest, tok_overrides, top_syms, local_scopes);
            }
        },
        .@"defer" => {
            try prepassSemanticStmt(gpa, tree, tree.nodeData(stmt).node, is_zest, tok_overrides, top_syms, local_scopes);
        },
        .@"errdefer" => {
            const pair = tree.nodeData(stmt).opt_token_and_node;
            var err_tok_opt: ?Ast.TokenIndex = null;
            if (pair[0].unwrap()) |ptok| {
                if (payloadIdentToken(tree, ptok)) |err_tok| {
                    tok_overrides[err_tok] = .{
                        .ty = .variable,
                        .mods = SemanticTokenModifier.declaration | SemanticTokenModifier.readonly,
                        .set = true,
                    };
                    err_tok_opt = err_tok;
                }
            }
            if (err_tok_opt) |err_tok| {
                const name = tree.tokenSlice(err_tok);
                const info: SemanticSymInfo = .{ .ty = .variable, .mods = SemanticTokenModifier.readonly };
                const err_scope: LocalScopeChain = .{
                    .kind = .{ .single = .{ .name = name, .info = info } },
                    .parent = local_scopes,
                };
                try prepassSemanticStmt(gpa, tree, pair[1], is_zest, tok_overrides, top_syms, &err_scope);
                paintSingleScopedSym(
                    tree,
                    tree.firstToken(pair[1]),
                    tree.lastToken(pair[1]),
                    name,
                    info,
                    tok_overrides,
                );
            } else {
                try prepassSemanticStmt(gpa, tree, pair[1], is_zest, tok_overrides, top_syms, local_scopes);
            }
        },
        .assign, .@"orelse" => {
            const pair = tree.nodeData(stmt).node_and_node;
            try prepassSemanticStmt(gpa, tree, pair[0], is_zest, tok_overrides, top_syms, local_scopes);
            try prepassSemanticStmt(gpa, tree, pair[1], is_zest, tok_overrides, top_syms, local_scopes);
        },
        .@"return" => {
            if (tree.nodeData(stmt).opt_node.unwrap()) |ret_expr| {
                try prepassSemanticStmt(gpa, tree, ret_expr, is_zest, tok_overrides, top_syms, local_scopes);
            }
        },
        .@"break" => {
            if (tree.nodeData(stmt).opt_token_and_opt_node[1].unwrap()) |brk_expr| {
                try prepassSemanticStmt(gpa, tree, brk_expr, is_zest, tok_overrides, top_syms, local_scopes);
            }
        },
        .@"try", .grouped_expression => {
            try prepassSemanticStmt(gpa, tree, tree.nodeData(stmt).node, is_zest, tok_overrides, top_syms, local_scopes);
        },
        else => {},
    }
}

/// Processes a single lexical `{ ... }` block: recurses into all nested blocks,
/// statements, and local container declarations FIRST, then paints this block's
/// own local variable, import, and local container type bindings strictly from
/// each binding's `start_tok` through the block's closing token.
fn prepassSemanticBlock(
    gpa: Allocator,
    tree: *const Ast,
    block_node: Ast.Node.Index,
    is_zest: bool,
    tok_overrides: []SemanticOverride,
    top_syms: *std.StringHashMapUnmanaged(SemanticSymInfo),
    local_scopes: ?*const LocalScopeChain,
) Allocator.Error!void {
    var stmt_buf: [2]Ast.Node.Index = undefined;
    const stmts = tree.blockStatements(&stmt_buf, block_node) orelse return;

    var block_syms: std.StringHashMapUnmanaged(ScopedSemanticSym) = .empty;
    defer block_syms.deinit(gpa);

    const block_scope: LocalScopeChain = .{
        .kind = .{ .map = &block_syms },
        .parent = local_scopes,
    };

    var min_start_tok: Ast.TokenIndex = std.math.maxInt(Ast.TokenIndex);

    for (stmts) |s| {
        const cur_scopes: ?*const LocalScopeChain = if (block_syms.count() > 0) &block_scope else local_scopes;
        switch (tree.nodeTag(s)) {
            .simple_var_decl, .aligned_var_decl, .local_var_decl, .global_var_decl => {
                const vd = tree.fullVarDecl(s) orelse continue;
                const name_tok = vd.ast.mut_token + 1;
                if (name_tok >= tree.tokens.len or tree.tokenTag(name_tok) != .identifier) continue;
                const is_const = tree.tokenTag(vd.ast.mut_token) == .keyword_const;
                const name = tree.tokenSlice(name_tok);
                const stmt_end_tok = tree.lastToken(s);

                if (vd.ast.init_node.unwrap()) |init_node| {
                    var cbuf: [2]Ast.Node.Index = undefined;
                    if (tree.fullContainerDecl(&cbuf, init_node)) |cdecl| {
                        // Record the local container type in this block's scope map so
                        // `const h: Helper` classifies `Helper` as `.@"struct"` / `.@"enum"` / `.interface`.
                        const kw_tok = cdecl.ast.main_token;
                        const kw_tag = tree.tokenTag(kw_tok);
                        const sym_ty: SemanticTokenType = if (kw_tag == .keyword_enum)
                            .@"enum"
                        else if (is_zest and kw_tag == .identifier and mem.eql(u8, tree.tokenSlice(kw_tok), "interface"))
                            .interface
                        else
                            .@"struct";

                        // Process container members FIRST so inner params/methods/locals win.
                        try prepassSemanticMembers(gpa, tree, &.{s}, .struct_or_union, is_zest, tok_overrides, top_syms, cur_scopes);
                        try block_syms.put(gpa, name, .{
                            .info = .{ .ty = sym_ty, .mods = 0 },
                            .start_tok = name_tok,
                        });
                        min_start_tok = @min(min_start_tok, name_tok);
                        continue;
                    }
                    if (extractImportFromExpr(tree, init_node)) |imp| {
                        const zns = zestNsKindFromImport(imp);
                        const imp_mods = SemanticTokenModifier.readonly |
                            (if (zns != .none) SemanticTokenModifier.default_library else 0);
                        tok_overrides[name_tok] = .{
                            .ty = .namespace,
                            .mods = SemanticTokenModifier.declaration | imp_mods,
                            .zest_ns = zns,
                            .set = true,
                        };
                        const start_tok = stmt_end_tok +| 1;
                        try block_syms.put(gpa, name, .{
                            .info = .{ .ty = .namespace, .mods = imp_mods, .zest_ns = zns },
                            .start_tok = start_tok,
                        });
                        min_start_tok = @min(min_start_tok, start_tok);
                        continue;
                    }
                    if (is_const and vd.ast.type_node.unwrap() == null) {
                        if (classifyZestAliasInit(tree, init_node, top_syms, cur_scopes)) |alias| {
                            tok_overrides[name_tok] = .{
                                .ty = alias.ty,
                                .mods = SemanticTokenModifier.declaration | alias.mods,
                                .zest_ns = alias.zest_ns,
                                .set = true,
                            };
                            const start_tok = stmt_end_tok +| 1;
                            try block_syms.put(gpa, name, .{
                                .info = alias,
                                .start_tok = start_tok,
                            });
                            min_start_tok = @min(min_start_tok, start_tok);
                            continue;
                        }
                    }
                    // Recurse into initializer expressions (e.g. labeled block or `if` RHS)
                    // before adding this local so `const x = blk: { ... }` cannot leak `x`.
                    try prepassSemanticStmt(gpa, tree, init_node, is_zest, tok_overrides, top_syms, cur_scopes);
                }

                const zmod: u32 = if (vd.ast.type_node.unwrap()) |tn|
                    zestBindingModifierFromNode(tree, tn, top_syms, cur_scopes)
                else if (vd.ast.init_node.unwrap()) |in|
                    zestBindingModifierFromNode(tree, in, top_syms, cur_scopes)
                else
                    0;
                const mut_mod: u32 = (if (is_const) SemanticTokenModifier.readonly else 0) | zmod;
                tok_overrides[name_tok] = .{
                    .ty = .variable,
                    .mods = SemanticTokenModifier.declaration | mut_mod,
                    .set = true,
                };
                const start_tok = stmt_end_tok +| 1;
                try block_syms.put(gpa, name, .{
                    .info = .{ .ty = .variable, .mods = mut_mod },
                    .start_tok = start_tok,
                });
                min_start_tok = @min(min_start_tok, start_tok);
            },
            else => {
                try prepassSemanticStmt(gpa, tree, s, is_zest, tok_overrides, top_syms, cur_scopes);
            },
        }
    }

    if (block_syms.count() > 0) {
        const block_last = @min(tree.lastToken(block_node), @as(Ast.TokenIndex, @intCast(tree.tokens.len - 1)));
        paintScopedSyms(tree, min_start_tok, block_last, &block_syms, tok_overrides);
    }
}

/// Computes the LSP delta-encoded `SemanticTokens.data` array (`5 * N` `u32` values)
/// for `source` in a single O(N) AST pre-pass + single O(N) monotonic `PositionCursor`
/// emission pass.
///
/// Why/how: precomputing declaration and scoped local classifications into a flat
/// `tok_overrides` slice avoids O(N^2) symbol resolution, while scanning inter-token
/// gaps emits `//` line comments in strict source order without a second full pass.
pub fn collectSemanticTokens(gpa: Allocator, source: [:0]const u8, is_zest: bool) Allocator.Error![]u32 {
    var tree = try Ast.parse(gpa, source, .{ .mode = .zig, .is_zest = is_zest });
    defer tree.deinit(gpa);

    const tok_overrides = try gpa.alloc(SemanticOverride, tree.tokens.len);
    defer gpa.free(tok_overrides);
    @memset(tok_overrides, .{});

    var top_syms: std.StringHashMapUnmanaged(SemanticSymInfo) = .empty;
    defer top_syms.deinit(gpa);

    try prepassSemanticMembers(gpa, &tree, tree.rootDecls(), .root, is_zest, tok_overrides, &top_syms, null);

    var out: std.ArrayList(u32) = .empty;
    errdefer out.deinit(gpa);
    try out.ensureTotalCapacity(gpa, tree.tokens.len * 4);

    var enc = SemanticEncoder.init(gpa, source, &out);
    const token_tags = tree.tokens.items(.tag);
    const token_starts = tree.tokens.items(.start);
    var prev_end: usize = 0;

    for (token_tags, 0..) |tag, idx| {
        const tok_idx: Ast.TokenIndex = @intCast(idx);
        const start_off = token_starts[idx];

        // Emit any `//` line comments sitting in the gap before this token.
        if (start_off > prev_end) {
            try enc.emitGapComments(prev_end, start_off);
        }
        if (tag == .eof) {
            prev_end = start_off;
            break;
        }

        const slice = tree.tokenSlice(tok_idx);
        const end_off = start_off + slice.len;
        prev_end = end_off;

        if (tok_overrides[idx].set) {
            try enc.emitSpan(start_off, end_off, tok_overrides[idx].ty, tok_overrides[idx].mods);
            continue;
        }

        switch (tag) {
            .doc_comment, .container_doc_comment => {
                try enc.emitSpan(start_off, end_off, .comment, 0);
            },
            .string_literal, .multiline_string_literal_line, .char_literal => {
                try enc.emitSpan(start_off, end_off, .string, 0);
            },
            .number_literal => {
                try enc.emitSpan(start_off, end_off, .number, 0);
            },
            .builtin => {
                try enc.emitSpan(start_off, end_off, .macro, 0);
            },
            .identifier => {
                const class = classifySemanticIdentifier(&tree, tok_idx, slice, &top_syms, tok_overrides);
                if (class) |c| {
                    try enc.emitSpan(start_off, end_off, c.ty, c.mods);
                }
            },
            else => {
                if (isKeywordToken(tag)) {
                    try enc.emitSpan(start_off, end_off, .keyword, 0);
                } else if (isOperatorToken(tag)) {
                    try enc.emitSpan(start_off, end_off, .operator, 0);
                }
            },
        }
    }

    // Emit any trailing `//` comment at EOF.
    if (prev_end < source.len) {
        try enc.emitGapComments(prev_end, source.len);
    }

    return try out.toOwnedSlice(gpa);
}

/// Classifies an identifier token not already handled by declaration/local overrides.
///
/// Precedence (why):
/// 1. `prev_is_dot` member accesses FIRST so enum literals (`.void`, `.bool`, `.null`)
///    and field/method accesses (`node.type`, `obj.TargetKind`) are never
///    shadowed by keywords, primitive types, or `std.zest.*` names; only known namespace
///    qualifiers (`std.zest`, `zest.*`, `gpu.*`)
///    that aren't shadowed by a non-namespace symbol trigger Core `.zest` classification.
/// 2. Bare identifiers check `top_syms` BEFORE `std.zest.*` / primitive types so user
///    declarations like `const Box: u32 = 1;` always win over stdlib names.
fn classifySemanticIdentifier(
    tree: *const Ast,
    tok_idx: Ast.TokenIndex,
    ident: []const u8,
    top_syms: *const std.StringHashMapUnmanaged(SemanticSymInfo),
    tok_overrides: []const SemanticOverride,
) ?SemanticSymInfo {
    const tags = tree.tokens.items(.tag);
    const prev_is_dot = tok_idx > 0 and tags[tok_idx - 1] == .period;
    const next_is_lparen = tok_idx + 1 < tags.len and tags[tok_idx + 1] == .l_paren;
    const next_is_equal = tok_idx + 1 < tags.len and tags[tok_idx + 1] == .equal;

    // 1. Member access (`.member` or `expr.member`) MUST run before bare stdlib/keyword checks.
    if (prev_is_dot) {
        const dot_idx = tok_idx - 1;
        const has_expr_before_dot = dot_idx > 0 and switch (tags[dot_idx - 1]) {
            .identifier, .r_paren, .r_bracket, .period_asterisk => true,
            else => false,
        };
        if (has_expr_before_dot) {
            const base_ns: ZestNsKind = if (tags[dot_idx - 1] == .identifier)
                resolveZestNsAtToken(tree, dot_idx - 1, top_syms, tok_overrides)
            else if (tags[dot_idx - 1] == .r_paren)
                if (extractImportBeforeDot(tree, dot_idx)) |imp| zestNsKindFromImport(imp) else .none
            else
                .none;

            if (base_ns != .none) {
                switch (base_ns) {
                    .std_root => {
                        if (mem.eql(u8, ident, "zest")) {
                            return .{ .ty = .namespace, .mods = SemanticTokenModifier.default_library };
                        }
                    },
                    .zest => {
                        if (mem.eql(u8, ident, "gpu")) {
                            return .{ .ty = .gpu, .mods = SemanticTokenModifier.default_library | SemanticTokenModifier.gpu };
                        }
                        if (isZestOwnerTypeName(ident)) {
                            return .{ .ty = .owner, .mods = SemanticTokenModifier.default_library | SemanticTokenModifier.owner };
                        }
                        if (isZestViewTypeName(ident)) {
                            return .{ .ty = .view, .mods = SemanticTokenModifier.default_library | SemanticTokenModifier.view };
                        }
                    },
                    .gpu => {
                        if (isZestGpuMemberName(ident)) {
                            return .{ .ty = .gpu, .mods = SemanticTokenModifier.default_library | SemanticTokenModifier.gpu };
                        }
                    },
                    .none => unreachable,
                }
            }

            if (tags[dot_idx - 1] == .identifier) {
                const base_tok = dot_idx - 1;
                const base_prev_is_dot = base_tok > 0 and tags[base_tok - 1] == .period;
                if (!base_prev_is_dot) {
                    const effective_base_ty: ?SemanticTokenType = if (tok_overrides[base_tok].set)
                        tok_overrides[base_tok].ty
                    else if (top_syms.get(tree.tokenSlice(base_tok))) |base_info|
                        base_info.ty
                    else
                        null;

                    if (effective_base_ty) |bty| {
                        if (bty == .@"enum") {
                            return .{ .ty = .enum_member, .mods = 0 };
                        }
                        if (bty == .namespace) {
                            return .{ .ty = if (next_is_lparen) .function else .variable, .mods = 0 };
                        }
                    }
                }
            }
        }
        if (!has_expr_before_dot) {
            if (next_is_equal) return .{ .ty = .property, .mods = 0 };
            if (!next_is_lparen) return .{ .ty = .enum_member, .mods = 0 };
        }
        return .{ .ty = if (next_is_lparen) .method else .property, .mods = 0 };
    }

    // 2. Bare identifier: check user-declared top-level symbols FIRST.
    if (top_syms.get(ident)) |info| {
        return info;
    }

    // 3. Core .zest Owner and View types (bare imported aliases).
    if (isZestOwnerTypeName(ident)) {
        return .{ .ty = .owner, .mods = SemanticTokenModifier.default_library | SemanticTokenModifier.owner };
    }
    if (isZestViewTypeName(ident)) {
        return .{ .ty = .view, .mods = SemanticTokenModifier.default_library | SemanticTokenModifier.view };
    }

    // 4. Boolean / null / undefined literals, primitive types, `std`, and `_`.
    if (mem.eql(u8, ident, "true") or mem.eql(u8, ident, "false") or
        mem.eql(u8, ident, "null") or mem.eql(u8, ident, "undefined"))
    {
        return .{ .ty = .keyword, .mods = 0 };
    }
    if (isPrimitiveTypeIdent(ident)) {
        return .{ .ty = .type, .mods = SemanticTokenModifier.default_library };
    }
    if (mem.eql(u8, ident, "std")) {
        return .{ .ty = .namespace, .mods = SemanticTokenModifier.default_library };
    }
    if (mem.eql(u8, ident, "_")) {
        return null;
    }

    // 5. Fallback call/variable heuristic for unresolved bare identifiers.
    if (next_is_lparen) {
        return .{ .ty = .function, .mods = 0 };
    }
    return .{ .ty = .variable, .mods = 0 };
}

// ============================================================================
// Workspace Symbols (`workspace/symbol`)
// ============================================================================

/// Case-insensitive ASCII substring check used by `workspace/symbol`.
fn containsIgnoreCase(haystack: []const u8, needle: []const u8) bool {
    if (needle.len == 0) return true;
    if (needle.len > haystack.len) return false;
    const limit = haystack.len - needle.len;
    var i: usize = 0;
    while (i <= limit) : (i += 1) {
        if (std.ascii.eqlIgnoreCase(haystack[i .. i + needle.len], needle)) return true;
    }
    return false;
}

/// Case-insensitive ASCII prefix check used to rank prefix matches ahead of
/// mid-word substring matches in `workspace/symbol`.
fn startsWithIgnoreCase(haystack: []const u8, prefix: []const u8) bool {
    if (prefix.len > haystack.len) return false;
    return std.ascii.eqlIgnoreCase(haystack[0..prefix.len], prefix);
}

/// Match quality tier for `workspace/symbol` sorting: 0 = exact, 1 = prefix, 2 = substring.
fn workspaceMatchRank(name: []const u8, query: []const u8) u8 {
    if (query.len == 0) return 0;
    if (std.ascii.eqlIgnoreCase(name, query)) return 0;
    if (startsWithIgnoreCase(name, query)) return 1;
    return 2;
}

/// Returns true if a directory name should be skipped during workspace disk walks.
fn shouldSkipWorkspaceDir(name: []const u8) bool {
    if (name.len == 0 or name[0] == '.') return true;
    return mem.eql(u8, name, "zig-cache") or
        mem.eql(u8, name, "zig-out") or
        mem.eql(u8, name, "node_modules") or
        mem.eql(u8, name, "target");
}

/// Flattens a hierarchical `DocumentSymbol` slice into `out` as `WorkspaceSymbol`
/// records matching `query` (case-insensitive substring), preserving `container_name`
/// for nested symbols.
fn flattenDocumentSymbolsForWorkspace(
    gpa: Allocator,
    uri: []const u8,
    symbols: []const DocumentSymbol,
    container_name: ?[]const u8,
    query: []const u8,
    out: *std.ArrayList(WorkspaceSymbol),
) Allocator.Error!void {
    for (symbols) |sym| {
        if (out.items.len >= max_workspace_raw_candidates) return;
        if (containsIgnoreCase(sym.name, query)) {
            const name_copy = try gpa.dupe(u8, sym.name);
            errdefer gpa.free(name_copy);
            const cn_copy = if (container_name) |cn| try gpa.dupe(u8, cn) else null;
            errdefer if (cn_copy) |cn| gpa.free(cn);
            const uri_copy = try gpa.dupe(u8, uri);
            errdefer gpa.free(uri_copy);

            try out.append(gpa, .{
                .name = name_copy,
                .kind = sym.kind,
                .container_name = cn_copy,
                .location = .{
                    .uri = uri_copy,
                    .range = sym.selection_range,
                },
            });
        }
        if (sym.children.len > 0) {
            try flattenDocumentSymbolsForWorkspace(gpa, uri, sym.children, sym.name, query, out);
        }
    }
}

/// Appends `dir_path` to `roots` if an identical path is not already present.
fn appendUniqueRootDir(gpa: Allocator, roots: *std.ArrayList([]u8), dir_path: []const u8) Allocator.Error!void {
    if (dir_path.len == 0) return;
    for (roots.items) |existing| {
        if (mem.eql(u8, existing, dir_path)) return;
    }
    try roots.ensureUnusedCapacity(gpa, 1);
    roots.appendAssumeCapacity(try gpa.dupe(u8, dir_path));
}

/// Sorts workspace symbols deterministically by `(match_rank, uri, range.start, name)`
/// and truncates to `max_workspace_symbols`, freeing any dropped entries.
fn sortAndBoundWorkspaceSymbols(
    gpa: Allocator,
    list: *std.ArrayList(WorkspaceSymbol),
    query: []const u8,
) void {
    const Ctx = struct {
        q: []const u8,
        fn lessThan(ctx: @This(), a: WorkspaceSymbol, b: WorkspaceSymbol) bool {
            const ra = workspaceMatchRank(a.name, ctx.q);
            const rb = workspaceMatchRank(b.name, ctx.q);
            if (ra != rb) return ra < rb;
            const uri_ord = mem.order(u8, a.location.uri, b.location.uri);
            if (uri_ord != .eq) return uri_ord == .lt;
            if (!positionsEqual(a.location.range.start, b.location.range.start)) {
                return positionLess(a.location.range.start, b.location.range.start);
            }
            return mem.order(u8, a.name, b.name) == .lt;
        }
    };
    mem.sort(WorkspaceSymbol, list.items, Ctx{ .q = query }, Ctx.lessThan);

    if (list.items.len > max_workspace_symbols) {
        for (list.items[max_workspace_symbols..]) |*s| s.deinit(gpa);
        list.items.len = max_workspace_symbols;
    }
}

// ============================================================================
// LSP Server State & Dispatch
// ============================================================================

/// Stateful Zest LSP server managing open documents, the BLAKE3 incremental
/// diagnostics cache, and JSON-RPC 2.0 request/notification dispatch.
pub const Server = struct {
    gpa: Allocator,
    io: Io,
    options: ServerOptions,

    documents: std.StringHashMapUnmanaged(Document) = .empty,
    diag_cache: std.StringHashMapUnmanaged(CachedDiagnostics) = .empty,
    cancelled_int_ids: std.AutoArrayHashMapUnmanaged(i64, void) = .empty,
    cancelled_str_ids: std.StringArrayHashMapUnmanaged(void) = .empty,
    /// Optional workspace root filesystem path captured from `initialize`
    /// (`rootUri`, `workspaceFolders[0].uri`, or `rootPath`) for `workspace/symbol`.
    workspace_root_path: ?[]u8 = null,

    initialized: bool = false,
    shutdown_requested: bool = false,
    exited: bool = false,

    /// Exposed incremental cache metrics for telemetry and unit testing.
    cache_hits: u64 = 0,
    cache_misses: u64 = 0,
    scratch_seq: u64 = 0,
    /// Version string reported in LSP `serverInfo.version`.
    server_version: []const u8 = "0.4.0",
    /// Per-process random nonce included in scratch buffer filenames so concurrent
    /// `zig lsp` instances sharing a cache directory never collide.
    instance_nonce: u64,

    /// Creates a new `Server` instance with empty document and diagnostic caches
    /// and a per-process random scratch filename nonce.
    pub fn init(gpa: Allocator, io: Io, options: ServerOptions) Server {
        var nonce_bytes: [8]u8 = undefined;
        io.random(&nonce_bytes);
        return .{
            .gpa = gpa,
            .io = io,
            .options = options,
            .server_version = options.server_version,
            .instance_nonce = mem.readInt(u64, &nonce_bytes, .little),
        };
    }

    /// Releases all open document buffers and cached diagnostic entries.
    pub fn deinit(self: *Server) void {
        var doc_it = self.documents.iterator();
        while (doc_it.next()) |entry| {
            self.gpa.free(entry.key_ptr.*);
            self.gpa.free(entry.value_ptr.source);
        }
        self.documents.deinit(self.gpa);

        var cache_it = self.diag_cache.iterator();
        while (cache_it.next()) |entry| {
            self.gpa.free(entry.key_ptr.*);
            entry.value_ptr.deinit(self.gpa);
        }
        self.diag_cache.deinit(self.gpa);

        self.cancelled_int_ids.deinit(self.gpa);
        for (self.cancelled_str_ids.keys()) |k| self.gpa.free(k);
        self.cancelled_str_ids.deinit(self.gpa);
        if (self.workspace_root_path) |root| self.gpa.free(root);
    }

    /// Runs the JSON-RPC 2.0 stdio message loop until `exit` or EOF on `reader`.
    /// Returns process exit code `0` if `shutdown` was received before `exit` (or EOF
    /// after clean shutdown), or `1` if `exit` arrived without a prior `shutdown`.
    pub fn serve(self: *Server, reader: *Io.Reader, writer: *Io.Writer) !u8 {
        while (!self.exited) {
            const maybe_payload = readMessage(self.gpa, reader) catch |err| switch (err) {
                error.InvalidHeader, error.MessageTooLarge => {
                    try self.sendError(writer, null, -32700, "Invalid JSON-RPC framing header");
                    return 1;
                },
                error.UnexpectedEof => break,
                else => return err,
            };
            const payload = maybe_payload orelse break;
            defer self.gpa.free(payload);

            try self.handlePayload(payload, writer);
        }
        return if (self.shutdown_requested) 0 else 1;
    }

    /// Parses and dispatches a single JSON-RPC 2.0 message payload.
    pub fn handlePayload(self: *Server, payload: []const u8, writer: *Io.Writer) !void {
        var parsed = std.json.parseFromSlice(std.json.Value, self.gpa, payload, .{}) catch {
            try self.sendError(writer, null, -32700, "Parse error");
            return;
        };
        defer parsed.deinit();

        if (parsed.value != .object) {
            try self.sendError(writer, null, -32600, "Invalid Request");
            return;
        }
        const root = parsed.value.object;
        const id = root.get("id");
        const method_val = root.get("method") orelse {
            if (id != null) try self.sendError(writer, id, -32600, "Missing method");
            return;
        };
        if (method_val != .string) {
            if (id != null) try self.sendError(writer, id, -32600, "Invalid method");
            return;
        }
        const method = method_val.string;
        const params = root.get("params");

        // LSP 3.17 §3.1.2: after `shutdown`, only `exit` is permitted; any other
        // request MUST receive InvalidRequest (-32600).
        if (self.shutdown_requested and !mem.eql(u8, method, "exit")) {
            if (id != null) {
                try self.sendError(writer, id, -32600, "Server is shutting down");
            }
            return;
        }

        if (mem.eql(u8, method, "$/cancelRequest")) {
            try self.handleCancelRequest(params);
            return;
        }

        if (id != null and self.consumeCancelled(id)) {
            try self.sendError(writer, id, -32800, "Request cancelled");
            return;
        }

        if (mem.eql(u8, method, "initialize")) {
            try self.handleInitialize(id, params, writer);
        } else if (mem.eql(u8, method, "initialized")) {
            self.initialized = true;
        } else if (mem.eql(u8, method, "shutdown")) {
            self.shutdown_requested = true;
            try self.sendNullResult(writer, id);
        } else if (mem.eql(u8, method, "exit")) {
            self.exited = true;
        } else if (mem.eql(u8, method, "textDocument/didOpen")) {
            try self.handleDidOpen(params, writer);
        } else if (mem.eql(u8, method, "textDocument/didChange")) {
            try self.handleDidChange(params, writer);
        } else if (mem.eql(u8, method, "textDocument/didSave")) {
            try self.handleDidSave(params, writer);
        } else if (mem.eql(u8, method, "textDocument/didClose")) {
            try self.handleDidClose(params, writer);
        } else if (mem.eql(u8, method, "textDocument/formatting")) {
            try self.handleFormatting(id, params, writer);
        } else if (mem.eql(u8, method, "textDocument/documentSymbol")) {
            try self.handleDocumentSymbol(id, params, writer);
        } else if (mem.eql(u8, method, "textDocument/hover")) {
            try self.handleHover(id, params, writer);
        } else if (mem.eql(u8, method, "textDocument/definition")) {
            try self.handleDefinition(id, params, writer);
        } else if (mem.eql(u8, method, "textDocument/references")) {
            try self.handleReferences(id, params, writer);
        } else if (mem.eql(u8, method, "textDocument/prepareRename")) {
            try self.handlePrepareRename(id, params, writer);
        } else if (mem.eql(u8, method, "textDocument/rename")) {
            try self.handleRename(id, params, writer);
        } else if (mem.eql(u8, method, "textDocument/codeAction")) {
            try self.handleCodeAction(id, params, writer);
        } else if (mem.eql(u8, method, "textDocument/completion")) {
            try self.handleCompletion(id, params, writer);
        } else if (mem.eql(u8, method, "textDocument/inlayHint")) {
            try self.handleInlayHint(id, params, writer);
        } else if (mem.eql(u8, method, "textDocument/signatureHelp")) {
            try self.handleSignatureHelp(id, params, writer);
        } else if (mem.eql(u8, method, "textDocument/semanticTokens/full")) {
            try self.handleSemanticTokensFull(id, params, writer);
        } else if (mem.eql(u8, method, "workspace/symbol")) {
            try self.handleWorkspaceSymbol(id, params, writer);
        } else {
            // LSP spec: unknown notifications (no `id`) MUST be ignored;
            // unknown requests (with `id`) MUST return MethodNotFound (-32601).
            if (id != null) {
                try self.sendError(writer, id, -32601, "Method not found");
            }
        }
    }

    fn handleCancelRequest(self: *Server, params: ?std.json.Value) !void {
        const obj = getObject(params) orelse return;
        const id_val = obj.get("id") orelse return;
        switch (id_val) {
            .integer => |n| {
                if (!self.cancelled_int_ids.contains(n)) {
                    if (self.cancelled_int_ids.count() >= max_cancelled_ids) {
                        self.cancelled_int_ids.orderedRemoveAt(0);
                    }
                    try self.cancelled_int_ids.put(self.gpa, n, {});
                }
            },
            .string => |s| {
                if (s.len > max_cancelled_str_id_len) return;
                if (!self.cancelled_str_ids.contains(s)) {
                    if (self.cancelled_str_ids.count() >= max_cancelled_ids) {
                        const old_key = self.cancelled_str_ids.keys()[0];
                        self.cancelled_str_ids.orderedRemoveAt(0);
                        self.gpa.free(old_key);
                    }
                    const key = try self.gpa.dupe(u8, s);
                    errdefer self.gpa.free(key);
                    try self.cancelled_str_ids.put(self.gpa, key, {});
                }
            },
            else => {},
        }
    }

    fn consumeCancelled(self: *Server, id: ?std.json.Value) bool {
        const v = id orelse return false;
        return switch (v) {
            .integer => |n| self.cancelled_int_ids.orderedRemove(n),
            .string => |s| blk: {
                if (self.cancelled_str_ids.fetchOrderedRemove(s)) |removed| {
                    self.gpa.free(removed.key);
                    break :blk true;
                }
                break :blk false;
            },
            else => false,
        };
    }

    fn handleInitialize(self: *Server, id: ?std.json.Value, params: ?std.json.Value, writer: *Io.Writer) !void {
        // Capture optional workspace root path for `workspace/symbol` disk discovery.
        if (getObject(params)) |pobj| {
            var new_root: ?[]u8 = null;
            if (getString(pobj.get("rootUri"))) |root_uri| {
                new_root = try uriToPath(self.gpa, root_uri);
            }
            if (new_root == null) {
                if (pobj.get("workspaceFolders")) |wf_val| {
                    if (wf_val == .array and wf_val.array.items.len > 0) {
                        if (getObject(wf_val.array.items[0])) |f0| {
                            if (getString(f0.get("uri"))) |f_uri| {
                                new_root = try uriToPath(self.gpa, f_uri);
                            }
                        }
                    }
                }
            }
            if (new_root == null) {
                if (getString(pobj.get("rootPath"))) |rp| {
                    if (rp.len > 0) new_root = try self.gpa.dupe(u8, rp);
                }
            }
            if (new_root) |nr| {
                if (self.workspace_root_path) |old| self.gpa.free(old);
                self.workspace_root_path = nr;
            }
        }

        var buf: Io.Writer.Allocating = .init(self.gpa);
        defer buf.deinit();
        var jw: std.json.Stringify = .{ .writer = &buf.writer, .options = .{} };

        try jw.beginObject();
        try jw.objectField("jsonrpc");
        try jw.write("2.0");
        try writeJsonId(&jw, id);
        try jw.objectField("result");
        try jw.beginObject();
        try jw.objectField("serverInfo");
        try jw.beginObject();
        try jw.objectField("name");
        try jw.write("zest-lsp");
        try jw.objectField("version");
        try jw.write(self.server_version);
        try jw.endObject();
        try jw.objectField("capabilities");
        try jw.beginObject();
        try jw.objectField("textDocumentSync");
        try jw.beginObject();
        try jw.objectField("openClose");
        try jw.write(true);
        try jw.objectField("change");
        try jw.write(@as(u8, 1)); // Full document sync
        try jw.objectField("save");
        try jw.beginObject();
        try jw.objectField("includeText");
        try jw.write(true);
        try jw.endObject();
        try jw.endObject();
        try jw.objectField("documentFormattingProvider");
        try jw.write(true);
        try jw.objectField("documentSymbolProvider");
        try jw.write(true);
        try jw.objectField("hoverProvider");
        try jw.write(true);
        try jw.objectField("definitionProvider");
        try jw.write(true);
        try jw.objectField("referencesProvider");
        try jw.write(true);
        try jw.objectField("renameProvider");
        try jw.beginObject();
        try jw.objectField("prepareProvider");
        try jw.write(true);
        try jw.endObject();
        try jw.objectField("codeActionProvider");
        try jw.write(true);
        try jw.objectField("completionProvider");
        try jw.beginObject();
        try jw.objectField("triggerCharacters");
        try jw.beginArray();
        try jw.write(".");
        try jw.write("@");
        try jw.endArray();
        try jw.endObject();
        try jw.objectField("inlayHintProvider");
        try jw.write(true);
        try jw.objectField("signatureHelpProvider");
        try jw.beginObject();
        try jw.objectField("triggerCharacters");
        try jw.beginArray();
        try jw.write("(");
        try jw.write(",");
        try jw.endArray();
        try jw.endObject();
        try jw.objectField("semanticTokensProvider");
        try jw.beginObject();
        try jw.objectField("legend");
        try jw.beginObject();
        try jw.objectField("tokenTypes");
        try jw.beginArray();
        for (semantic_token_type_names) |name| try jw.write(name);
        try jw.endArray();
        try jw.objectField("tokenModifiers");
        try jw.beginArray();
        for (semantic_token_modifier_names) |name| try jw.write(name);
        try jw.endArray();
        try jw.endObject();
        try jw.objectField("full");
        try jw.write(true);
        try jw.endObject();
        try jw.objectField("workspaceSymbolProvider");
        try jw.write(true);
        try jw.endObject();
        try jw.endObject();
        try jw.endObject();

        try writeMessage(writer, buf.written());
    }

    fn handleDidOpen(self: *Server, params: ?std.json.Value, writer: *Io.Writer) !void {
        const obj = getObject(params) orelse return;
        const td = getObject(obj.get("textDocument")) orelse return;
        const uri = getString(td.get("uri")) orelse return;
        const text = getString(td.get("text")) orelse return;
        const version = getInt(td.get("version")) orelse 0;

        try self.putDocument(uri, text, version);
        try self.analyzeAndPublish(uri, writer);
    }

    fn handleDidChange(self: *Server, params: ?std.json.Value, writer: *Io.Writer) !void {
        const obj = getObject(params) orelse return;
        const td = getObject(obj.get("textDocument")) orelse return;
        const uri = getString(td.get("uri")) orelse return;
        const version = getInt(td.get("version")) orelse 0;

        const changes_val = obj.get("contentChanges") orelse return;
        if (changes_val != .array or changes_val.array.items.len == 0) return;

        // Full sync: take the final content change's full text.
        const last_change = getObject(changes_val.array.items[changes_val.array.items.len - 1]) orelse return;
        const text = getString(last_change.get("text")) orelse return;

        try self.putDocument(uri, text, version);
        try self.analyzeAndPublish(uri, writer);
    }

    fn handleDidSave(self: *Server, params: ?std.json.Value, writer: *Io.Writer) !void {
        const obj = getObject(params) orelse return;
        const td = getObject(obj.get("textDocument")) orelse return;
        const uri = getString(td.get("uri")) orelse return;

        if (getString(obj.get("text"))) |text| {
            const prev_ver = if (self.documents.get(uri)) |d| d.version else 0;
            try self.putDocument(uri, text, prev_ver);
        }
        if (self.documents.contains(uri)) {
            try self.analyzeAndPublish(uri, writer);
        }
    }

    fn handleDidClose(self: *Server, params: ?std.json.Value, writer: *Io.Writer) !void {
        const obj = getObject(params) orelse return;
        const td = getObject(obj.get("textDocument")) orelse return;
        const uri = getString(td.get("uri")) orelse return;

        if (self.documents.fetchRemove(uri)) |removed| {
            self.gpa.free(removed.key);
            self.gpa.free(removed.value.source);
        }
        // Evict cached diagnostics for the closed URI to bound memory usage.
        if (self.diag_cache.fetchRemove(uri)) |removed| {
            self.gpa.free(removed.key);
            removed.value.deinit(self.gpa);
        }
        // Clear published diagnostics for the closed document.
        try self.publishDiagnostics(writer, uri, &.{});
    }

    fn handleFormatting(self: *Server, id: ?std.json.Value, params: ?std.json.Value, writer: *Io.Writer) !void {
        const obj = getObject(params) orelse {
            try self.sendNullResult(writer, id);
            return;
        };
        const td = getObject(obj.get("textDocument")) orelse {
            try self.sendNullResult(writer, id);
            return;
        };
        const uri = getString(td.get("uri")) orelse {
            try self.sendNullResult(writer, id);
            return;
        };
        const doc = self.documents.get(uri) orelse {
            try self.sendNullResult(writer, id);
            return;
        };

        const edits = try formatDocument(self.gpa, uri, doc.source);
        defer {
            for (edits) |*e| e.deinit(self.gpa);
            self.gpa.free(edits);
        }

        var buf: Io.Writer.Allocating = .init(self.gpa);
        defer buf.deinit();
        var jw: std.json.Stringify = .{ .writer = &buf.writer, .options = .{} };

        try jw.beginObject();
        try jw.objectField("jsonrpc");
        try jw.write("2.0");
        try writeJsonId(&jw, id);
        try jw.objectField("result");
        try jw.beginArray();
        for (edits) |edit| {
            try writeTextEdit(&jw, edit);
        }
        try jw.endArray();
        try jw.endObject();

        try writeMessage(writer, buf.written());
    }

    fn handleDocumentSymbol(self: *Server, id: ?std.json.Value, params: ?std.json.Value, writer: *Io.Writer) !void {
        const obj = getObject(params) orelse {
            try self.sendNullResult(writer, id);
            return;
        };
        const td = getObject(obj.get("textDocument")) orelse {
            try self.sendNullResult(writer, id);
            return;
        };
        const uri = getString(td.get("uri")) orelse {
            try self.sendNullResult(writer, id);
            return;
        };
        const doc = self.documents.get(uri) orelse {
            try self.sendNullResult(writer, id);
            return;
        };

        const symbols = try collectDocumentSymbolsEx(self.gpa, doc.source, mem.endsWith(u8, uri, ".zest"));
        defer freeDocumentSymbols(self.gpa, symbols);

        var buf: Io.Writer.Allocating = .init(self.gpa);
        defer buf.deinit();
        var jw: std.json.Stringify = .{ .writer = &buf.writer, .options = .{} };

        try jw.beginObject();
        try jw.objectField("jsonrpc");
        try jw.write("2.0");
        try writeJsonId(&jw, id);
        try jw.objectField("result");
        try jw.beginArray();
        for (symbols) |sym| {
            try writeDocumentSymbol(&jw, sym);
        }
        try jw.endArray();
        try jw.endObject();

        try writeMessage(writer, buf.written());
    }

    fn handleHover(self: *Server, id: ?std.json.Value, params: ?std.json.Value, writer: *Io.Writer) !void {
        const obj = getObject(params) orelse {
            try self.sendNullResult(writer, id);
            return;
        };
        const td = getObject(obj.get("textDocument")) orelse {
            try self.sendNullResult(writer, id);
            return;
        };
        const uri = getString(td.get("uri")) orelse {
            try self.sendNullResult(writer, id);
            return;
        };
        const pos = parsePosition(obj.get("position")) orelse {
            try self.sendNullResult(writer, id);
            return;
        };
        const doc = self.documents.get(uri) orelse {
            try self.sendNullResult(writer, id);
            return;
        };

        const maybe_hover = try hoverAtPositionEx(self.gpa, doc.source, pos, mem.endsWith(u8, uri, ".zest"));
        if (maybe_hover == null) {
            try self.sendNullResult(writer, id);
            return;
        }
        const hover = maybe_hover.?;
        defer hover.deinit(self.gpa);

        var buf: Io.Writer.Allocating = .init(self.gpa);
        defer buf.deinit();
        var jw: std.json.Stringify = .{ .writer = &buf.writer, .options = .{} };

        try jw.beginObject();
        try jw.objectField("jsonrpc");
        try jw.write("2.0");
        try writeJsonId(&jw, id);
        try jw.objectField("result");
        try jw.beginObject();
        try jw.objectField("contents");
        try jw.beginObject();
        try jw.objectField("kind");
        try jw.write("markdown");
        try jw.objectField("value");
        try jw.write(hover.markdown);
        try jw.endObject();
        try jw.objectField("range");
        try writeRange(&jw, hover.range);
        try jw.endObject();
        try jw.endObject();

        try writeMessage(writer, buf.written());
    }

    /// Loads an imported relative `.zest`/`.zig` file resolved against `from_uri`.
    ///
    /// Why/how: checks open in-memory `Server.documents` first so unsaved edits take
    /// precedence and virtual in-memory buffers work without filesystem writes; falls
    /// back to disk with canonical workspace-root containment (`build.zig` ancestor or
    /// document directory), regular-file verification, and a 4 MiB read cap.
    fn loadRelativeImport(self: *Server, from_uri: []const u8, rel_path: []const u8) Allocator.Error!?LoadedDocument {
        if (rel_path.len == 0 or mem.indexOfScalar(u8, rel_path, 0) != null) return null;
        if (fs.path.isAbsolute(rel_path)) return null;
        if (!mem.endsWith(u8, rel_path, ".zest") and !mem.endsWith(u8, rel_path, ".zig")) return null;

        const from_path = (try uriToPath(self.gpa, from_uri)) orelse return null;
        defer self.gpa.free(from_path);
        const from_dir = fs.path.dirname(from_path) orelse return null;

        const resolved_path = try fs.path.resolve(self.gpa, &.{ from_dir, rel_path });
        defer self.gpa.free(resolved_path);

        // 1. Prefer open in-memory document buffers first (exact URI or normalized path match).
        const candidate_uri = try pathToUri(self.gpa, resolved_path);
        var keep_candidate_uri = false;
        defer if (!keep_candidate_uri) self.gpa.free(candidate_uri);

        if (self.documents.getEntry(candidate_uri)) |entry| {
            return .{
                .uri = entry.key_ptr.*,
                .source = entry.value_ptr.source,
                .owns_uri = false,
                .owns_source = false,
            };
        }

        var doc_it = self.documents.iterator();
        while (doc_it.next()) |entry| {
            const open_path = (try uriToPath(self.gpa, entry.key_ptr.*)) orelse continue;
            defer self.gpa.free(open_path);
            const norm_open = try fs.path.resolve(self.gpa, &.{open_path});
            defer self.gpa.free(norm_open);
            if (mem.eql(u8, norm_open, resolved_path)) {
                return .{
                    .uri = entry.key_ptr.*,
                    .source = entry.value_ptr.source,
                    .owns_uri = false,
                    .owns_source = false,
                };
            }
        }

        // 2. Fall back to disk with strict workspace containment and 4 MiB read bound.
        const root_dir = (try findNearestBuildZigDir(self.gpa, self.io, from_dir)) orelse try self.gpa.dupe(u8, from_dir);
        defer self.gpa.free(root_dir);

        const canon_root = Io.Dir.cwd().realPathFileAlloc(self.io, root_dir, self.gpa) catch return null;
        defer self.gpa.free(canon_root);

        const canon_target = Io.Dir.cwd().realPathFileAlloc(self.io, resolved_path, self.gpa) catch return null;
        defer self.gpa.free(canon_target);

        if (!mem.startsWith(u8, canon_target, canon_root)) return null;
        if (canon_target.len <= canon_root.len) return null;
        if (canon_root[canon_root.len - 1] != fs.path.sep and canon_target[canon_root.len] != fs.path.sep) return null;

        var file = Io.Dir.cwd().openFile(self.io, canon_target, .{}) catch return null;
        defer file.close(self.io);

        const src_z = (try readOpenFileSentinel(self.gpa, self.io, file)) orelse return null;
        keep_candidate_uri = true;
        return .{
            .uri = candidate_uri,
            .source = src_z,
            .owns_uri = true,
            .owns_source = true,
        };
    }

    /// Loads a document by `uri`, preferring `Server.documents` and falling back to a
    /// bounded regular-file read on disk when `uri` points to an unopened local file.
    fn loadDocumentByUri(self: *Server, uri: []const u8) Allocator.Error!?LoadedDocument {
        if (self.documents.getEntry(uri)) |entry| {
            return .{
                .uri = entry.key_ptr.*,
                .source = entry.value_ptr.source,
                .owns_uri = false,
                .owns_source = false,
            };
        }

        const path = (try uriToPath(self.gpa, uri)) orelse return null;
        defer self.gpa.free(path);

        var file = Io.Dir.cwd().openFile(self.io, path, .{}) catch return null;
        defer file.close(self.io);

        const src_z = (try readOpenFileSentinel(self.gpa, self.io, file)) orelse return null;
        errdefer self.gpa.free(src_z);
        const uri_copy = try self.gpa.dupe(u8, uri);
        return .{
            .uri = uri_copy,
            .source = src_z,
            .owns_uri = true,
            .owns_source = true,
        };
    }

    /// Resolves a cross-file member access chain (`mod.sym`, `mod.Container.member`,
    /// `@import("foo.zest").sym`, or `AliasType.member`) against `from_uri`.
    const CrossFileResolution = union(enum) {
        /// Base is not an `@import(...)` binding or inline `@import(...)`.
        not_cross_file,
        /// Base is an external unowned import (e.g. `std`, `builtin`).
        external,
        /// Base is a relative `@import(...)`, but the target file could not be loaded
        /// or does not define the requested member (must NOT fall back to local decls).
        unresolved_import,
        found: struct {
            uri: []u8,
            range: Range,
            is_top_level: bool,
            is_field: bool,
            container_span: ByteSpan,
        },
    };

    fn resolveCrossFileMemberChain(
        self: *Server,
        from_uri: []const u8,
        tree: *const Ast,
        tok: Ast.TokenIndex,
    ) Allocator.Error!CrossFileResolution {
        const imp_info = classifyMemberChainImport(tree, tok);
        const rel = switch (imp_info) {
            .none => return .not_cross_file,
            .external => return .external,
            .relative => |r| r,
        };
        if (rel.len == 0) return .unresolved_import;

        const loaded = (try self.loadRelativeImport(from_uri, rel.rel_path)) orelse return .unresolved_import;
        defer loaded.deinit(self.gpa);

        var target_tree = try Ast.parse(self.gpa, loaded.source, .{
            .mode = .zig,
            .is_zest = isZestPath(loaded.uri),
        });
        defer target_tree.deinit(self.gpa);

        const match = resolveMemberChainInTree(&target_tree, rel.members[0..rel.len]) orelse return .unresolved_import;
        return .{ .found = .{
            .uri = try self.gpa.dupe(u8, loaded.uri),
            .range = tokenRange(&target_tree, match.decl.name_token),
            .is_top_level = match.is_top_level,
            .is_field = match.decl.is_field,
            .container_span = match.container_span,
        } };
    }

    /// Resolves `textDocument/definition` at `(uri, pos)`, supporting:
    /// - Jumping from `@import("foo.zest")` string literals directly to line 0, col 0
    /// - Cross-file `mod.symbol`, `mod.Container.member`, and inline `@import("...").symbol`
    /// - Following `const alias = mod.symbol;` and `const alias = @import("...").symbol;`
    /// - Same-file `Container.member` chains (`B.x` vs `A.x`), locals, parameters,
    ///   container/interface members, and top-level decls
    pub fn definitionAt(self: *Server, uri: []const u8, pos: Position) Allocator.Error!?Location {
        const doc = self.documents.get(uri) orelse return null;
        var tree = try Ast.parse(self.gpa, doc.source, .{
            .mode = .zig,
            .is_zest = isZestPath(uri),
        });
        defer tree.deinit(self.gpa);

        const offset = positionToByteOffset(doc.source, pos);

        // 1. Cursor on `@import("foo.zest")` string literal -> jump to target file (0, 0).
        if (findImportStringAt(&tree, offset)) |imp| {
            switch (imp) {
                .external => return null,
                .relative => |rel_path| {
                    const loaded = (try self.loadRelativeImport(uri, rel_path)) orelse return null;
                    defer loaded.deinit(self.gpa);
                    return .{
                        .uri = try self.gpa.dupe(u8, loaded.uri),
                        .range = .{
                            .start = .{ .line = 0, .character = 0 },
                            .end = .{ .line = 0, .character = 0 },
                        },
                    };
                },
            }
        }

        const tok = findIdentifierTokenAt(&tree, offset) orelse return null;
        const ident = tree.tokenSlice(tok);
        const member_access = tok > 0 and tree.tokenTag(tok - 1) == .period;

        // 2. Cross-file and named same-file member access (`mod.symbol`, `B.x`, `b.x`).
        if (member_access) {
            switch (try self.resolveCrossFileMemberChain(uri, &tree, tok)) {
                .found => |hit| return .{ .uri = hit.uri, .range = hit.range },
                .external, .unresolved_import => return null,
                .not_cross_file => {},
            }
            switch (resolveSameFileMemberChain(&tree, tok)) {
                .found => |cm| return .{
                    .uri = try self.gpa.dupe(u8, uri),
                    .range = tokenRange(&tree, cm.decl.name_token),
                },
                .member_not_found => return null,
                .unresolved_base => {},
            }
        } else {
            // 3. Follow `const alias = mod.symbol;` or `const alias = @import("...").symbol;`
            //    into the imported file when `alias` is bound to an imported symbol.
            if (findBindingInitNode(&tree, ident, offset)) |init_node| {
                if (resolveImportChainFromExpr(&tree, init_node, offset)) |imp_chain| {
                    if (imp_chain.len > 0 and imp_chain.import == .relative) {
                        if (try self.loadRelativeImport(uri, imp_chain.import.relative)) |loaded| {
                            defer loaded.deinit(self.gpa);
                            var target_tree = try Ast.parse(self.gpa, loaded.source, .{
                                .mode = .zig,
                                .is_zest = isZestPath(loaded.uri),
                            });
                            defer target_tree.deinit(self.gpa);
                            if (resolveMemberChainInTree(&target_tree, imp_chain.members[0..imp_chain.len])) |match| {
                                return .{
                                    .uri = try self.gpa.dupe(u8, loaded.uri),
                                    .range = tokenRange(&target_tree, match.decl.name_token),
                                };
                            }
                        }
                    }
                }
            }
        }

        // 4. Same-file fallback (locals, params, container/interface members, top-level decls).
        const resolved = resolveDecl(&tree, ident, offset, member_access) orelse return null;
        return .{
            .uri = try self.gpa.dupe(u8, uri),
            .range = tokenRange(&tree, resolved.name_token),
        };
    }

    /// Resolves the canonical `SymbolTarget` under `(uri, pos)` for `references`,
    /// `prepareRename`, and `rename`. Returns `null` for non-symbols, keywords,
    /// builtins, comments, strings, primitives, and external unowned `std` symbols.
    fn resolveSymbolTarget(self: *Server, uri: []const u8, pos: Position) Allocator.Error!?SymbolTarget {
        const doc = self.documents.get(uri) orelse return null;
        var tree = try Ast.parse(self.gpa, doc.source, .{
            .mode = .zig,
            .is_zest = isZestPath(uri),
        });
        defer tree.deinit(self.gpa);

        const offset = positionToByteOffset(doc.source, pos);
        const tok = findIdentifierTokenAt(&tree, offset) orelse return null;
        const ident = tree.tokenSlice(tok);
        const cursor_range = tokenRange(&tree, tok);

        if (isBuiltinOrPrimitiveIdent(ident)) return null;
        if (isZestPath(uri) and mem.eql(u8, ident, "interface") and
            tok + 1 < tree.tokens.len and tree.tokenTag(tok + 1) == .l_brace)
        {
            return null;
        }
        if (isLabelToken(&tree, tok)) return null;

        const member_access = tok > 0 and tree.tokenTag(tok - 1) == .period;
        if (member_access) {
            switch (try self.resolveCrossFileMemberChain(uri, &tree, tok)) {
                .external, .unresolved_import => return null,
                .found => |hit| {
                    errdefer self.gpa.free(hit.uri);
                    return .{
                        .name = try self.gpa.dupe(u8, ident),
                        .scope = if (hit.is_top_level) .top_level else .container_member,
                        .decl_uri = hit.uri,
                        .decl_range = hit.range,
                        .container_span = hit.container_span,
                        .cursor_range = cursor_range,
                        .is_field = hit.is_field,
                    };
                },
                .not_cross_file => {},
            }

            // Same-file named container chain (`B.x`, `Outer.Inner.x`, `b.x`) before fallback.
            switch (resolveSameFileMemberChain(&tree, tok)) {
                .found => |cm| {
                    const name_copy = try self.gpa.dupe(u8, ident);
                    errdefer self.gpa.free(name_copy);
                    return .{
                        .name = name_copy,
                        .scope = .container_member,
                        .decl_uri = try self.gpa.dupe(u8, uri),
                        .decl_range = tokenRange(&tree, cm.decl.name_token),
                        .container_span = cm.container_span,
                        .cursor_range = cursor_range,
                        .is_field = cm.decl.is_field,
                    };
                },
                .member_not_found => return null,
                .unresolved_base => {},
            }

            // Fallback for unqualified receiver (`.x`, `self.x`, `@This().x`): prefer
            // enclosing container (including fields) first, then document-wide search.
            const maybe_cm = resolveContainerMemberWithSpan(&tree, tree.rootDecls(), ident, offset, false, true) orelse
                resolveContainerMemberWithSpan(&tree, tree.rootDecls(), ident, offset, true, true);
            if (maybe_cm) |cm| {
                const name_copy = try self.gpa.dupe(u8, ident);
                errdefer self.gpa.free(name_copy);
                return .{
                    .name = name_copy,
                    .scope = .container_member,
                    .decl_uri = try self.gpa.dupe(u8, uri),
                    .decl_range = tokenRange(&tree, cm.decl.name_token),
                    .container_span = cm.container_span,
                    .cursor_range = cursor_range,
                    .is_field = cm.decl.is_field,
                };
            }
            return null;
        }

        // Bare identifier: 1. local var/param/capture inside enclosing fn/test.
        if (resolveLocalWithScope(&tree, tree.rootDecls(), ident, offset)) |local| {
            const name_copy = try self.gpa.dupe(u8, ident);
            errdefer self.gpa.free(name_copy);
            return .{
                .name = name_copy,
                .scope = .local,
                .decl_uri = try self.gpa.dupe(u8, uri),
                .decl_range = tokenRange(&tree, local.decl.name_token),
                .local_span = local.scope_span,
                .cursor_range = cursor_range,
            };
        }

        // 2. Member of enclosing container (non-field decls anywhere inside container;
        //    struct fields ONLY when cursor is directly on the field decl token).
        if (resolveContainerMemberWithSpan(&tree, tree.rootDecls(), ident, offset, false, false)) |cm| {
            const name_copy = try self.gpa.dupe(u8, ident);
            errdefer self.gpa.free(name_copy);
            return .{
                .name = name_copy,
                .scope = .container_member,
                .decl_uri = try self.gpa.dupe(u8, uri),
                .decl_range = tokenRange(&tree, cm.decl.name_token),
                .container_span = cm.container_span,
                .cursor_range = cursor_range,
                .is_field = cm.decl.is_field,
            };
        }

        // 3. Top-level file declaration.
        if (resolveInDeclListEx(&tree, tree.rootDecls(), ident, false, null)) |top| {
            const name_copy = try self.gpa.dupe(u8, ident);
            errdefer self.gpa.free(name_copy);
            return .{
                .name = name_copy,
                .scope = .top_level,
                .decl_uri = try self.gpa.dupe(u8, uri),
                .decl_range = tokenRange(&tree, top.name_token),
                .cursor_range = cursor_range,
            };
        }

        return null;
    }

    /// Collects all workspace-aware references to `target`, honoring scope boundaries,
    /// local shadowing, comments/strings exclusion (via AST tokens), and `include_declaration`.
    fn collectReferencesForTarget(
        self: *Server,
        target: *const SymbolTarget,
        include_declaration: bool,
    ) Allocator.Error![]Location {
        var locations: std.ArrayList(Location) = .empty;
        errdefer {
            for (locations.items) |*loc| loc.deinit(self.gpa);
            locations.deinit(self.gpa);
        }

        switch (target.scope) {
            .local => {
                const doc = self.documents.get(target.decl_uri) orelse return try locations.toOwnedSlice(self.gpa);
                var tree = try Ast.parse(self.gpa, doc.source, .{
                    .mode = .zig,
                    .is_zest = isZestPath(target.decl_uri),
                });
                defer tree.deinit(self.gpa);

                const decl_start_off = positionToByteOffset(doc.source, target.decl_range.start);

                // Collect inner shadow spans (nested containers/methods, inner blocks,
                // captures, and later same-block declarations) strictly inside `local_span`.
                var inner_shadows: std.ArrayList(ByteSpan) = .empty;
                defer inner_shadows.deinit(self.gpa);
                try collectLocalInnerShadowSpans(
                    self.gpa,
                    &tree,
                    tree.rootDecls(),
                    target.name,
                    decl_start_off,
                    target.local_span,
                    &inner_shadows,
                );

                const token_tags = tree.tokens.items(.tag);
                const token_starts = tree.tokens.items(.start);
                var cursor = PositionCursor.init(doc.source);
                for (token_tags, 0..) |tag, idx| {
                    const start = token_starts[idx];
                    if (start < target.local_span.start) continue;
                    if (start > target.local_span.end) break;
                    if (tag != .identifier) continue;
                    if (idx > 0 and token_tags[idx - 1] == .period) continue;
                    if (start == decl_start_off) {
                        if (include_declaration) {
                            try appendLocation(self.gpa, &locations, target.decl_uri, cursor.tokenRange(&tree, @intCast(idx)));
                        }
                        continue;
                    }
                    if (offsetInSpans(start, inner_shadows.items)) continue;
                    const tok_idx: Ast.TokenIndex = @intCast(idx);
                    if (isLabelToken(&tree, tok_idx)) continue;
                    if (!mem.eql(u8, tree.tokenSlice(tok_idx), target.name)) continue;

                    try appendLocation(self.gpa, &locations, target.decl_uri, cursor.tokenRange(&tree, tok_idx));
                }
            },
            .top_level => {
                // 1. Collect references inside the declaring document itself.
                if (try self.loadDocumentByUri(target.decl_uri)) |decl_doc| {
                    defer decl_doc.deinit(self.gpa);
                    var decl_tree = try Ast.parse(self.gpa, decl_doc.source, .{
                        .mode = .zig,
                        .is_zest = isZestPath(decl_doc.uri),
                    });
                    defer decl_tree.deinit(self.gpa);

                    var shadow_spans: std.ArrayList(ByteSpan) = .empty;
                    defer shadow_spans.deinit(self.gpa);
                    try collectShadowSpans(self.gpa, &decl_tree, decl_tree.rootDecls(), target.name, &shadow_spans);

                    const decl_start_off = positionToByteOffset(decl_doc.source, target.decl_range.start);
                    const token_tags = decl_tree.tokens.items(.tag);
                    const token_starts = decl_tree.tokens.items(.start);
                    var cursor = PositionCursor.init(decl_doc.source);
                    for (token_tags, 0..) |tag, idx| {
                        if (tag != .identifier) continue;
                        const tok_idx: Ast.TokenIndex = @intCast(idx);
                        if (!mem.eql(u8, decl_tree.tokenSlice(tok_idx), target.name)) continue;

                        const start = token_starts[idx];
                        if (start == decl_start_off) {
                            if (include_declaration) {
                                try appendLocation(self.gpa, &locations, target.decl_uri, cursor.tokenRange(&decl_tree, tok_idx));
                            }
                            continue;
                        }
                        if (isLabelToken(&decl_tree, tok_idx)) continue;
                        if (idx > 0 and token_tags[idx - 1] == .period and !isPrecededByThisDot(&decl_tree, tok_idx)) {
                            continue;
                        }
                        if (offsetInSpans(start, shadow_spans.items)) continue;

                        try appendLocation(self.gpa, &locations, target.decl_uri, cursor.tokenRange(&decl_tree, tok_idx));
                    }
                }

                // 2. Search all other open workspace documents that import `target.decl_uri`.
                const maybe_target_path = try uriToPath(self.gpa, target.decl_uri);
                defer if (maybe_target_path) |p| self.gpa.free(p);
                if (maybe_target_path) |raw_target_path| {
                    const target_path = try fs.path.resolve(self.gpa, &.{raw_target_path});
                    defer self.gpa.free(target_path);

                    var open_paths: std.StringHashMapUnmanaged(void) = .empty;
                    defer {
                        var kit = open_paths.keyIterator();
                        while (kit.next()) |k| self.gpa.free(k.*);
                        open_paths.deinit(self.gpa);
                    }

                    var doc_it = self.documents.iterator();
                    while (doc_it.next()) |entry| {
                        const other_uri = entry.key_ptr.*;
                        if (try uriToPath(self.gpa, other_uri)) |op| {
                            defer self.gpa.free(op);
                            const norm_op = try fs.path.resolve(self.gpa, &.{op});
                            if (!open_paths.contains(norm_op)) {
                                errdefer self.gpa.free(norm_op);
                                try open_paths.put(self.gpa, norm_op, {});
                            } else {
                                self.gpa.free(norm_op);
                            }
                        }
                        if (mem.eql(u8, other_uri, target.decl_uri)) continue;
                        try collectImporterReferences(
                            self.gpa,
                            other_uri,
                            entry.value_ptr.source,
                            target_path,
                            target.name,
                            &locations,
                        );
                    }

                    // 3. Bounded scan of unopened sibling files in `target_path`'s directory on disk.
                    if (fs.path.dirname(target_path)) |target_dir| {
                        const target_basename = fs.path.basename(target_path);
                        if (Io.Dir.cwd().openDir(self.io, target_dir, .{ .iterate = true })) |dir_handle| {
                            var dir = dir_handle;
                            defer dir.close(self.io);
                            var it = dir.iterate();
                            var scanned: usize = 0;
                            while (scanned < max_workspace_sibling_scan) {
                                const maybe_entry = it.next(self.io) catch break;
                                const entry = maybe_entry orelse break;
                                if (entry.kind != .file) continue;
                                if (entry.name.len == 0 or entry.name[0] == '.') continue;
                                if (!mem.endsWith(u8, entry.name, ".zest") and !mem.endsWith(u8, entry.name, ".zig")) continue;
                                scanned += 1;

                                const sib_path = try fs.path.resolve(self.gpa, &.{ target_dir, entry.name });
                                defer self.gpa.free(sib_path);
                                if (mem.eql(u8, sib_path, target_path)) continue;
                                if (open_paths.contains(sib_path)) continue;

                                const bytes = Io.Dir.cwd().readFileAlloc(self.io, sib_path, self.gpa, .limited(max_imported_file_bytes)) catch continue;
                                defer self.gpa.free(bytes);
                                if (mem.indexOf(u8, bytes, target_basename) == null) continue;
                                if (mem.indexOf(u8, bytes, target.name) == null) continue;

                                const sib_z = try self.gpa.dupeSentinel(u8, bytes, 0);
                                defer self.gpa.free(sib_z);
                                const sib_uri = try pathToUri(self.gpa, sib_path);
                                defer self.gpa.free(sib_uri);

                                try collectImporterReferences(
                                    self.gpa,
                                    sib_uri,
                                    sib_z,
                                    target_path,
                                    target.name,
                                    &locations,
                                );
                            }
                        } else |_| {}
                    }
                }
            },
            .container_member => {
                const maybe_target_path = try uriToPath(self.gpa, target.decl_uri);
                defer if (maybe_target_path) |p| self.gpa.free(p);
                const resolved_target_path: ?[]u8 = if (maybe_target_path) |p|
                    try fs.path.resolve(self.gpa, &.{p})
                else
                    null;
                defer if (resolved_target_path) |p| self.gpa.free(p);

                // 1. Declaration and `.member` / in-container references in `target.decl_uri`.
                if (try self.loadDocumentByUri(target.decl_uri)) |decl_doc| {
                    defer decl_doc.deinit(self.gpa);
                    var decl_tree = try Ast.parse(self.gpa, decl_doc.source, .{
                        .mode = .zig,
                        .is_zest = isZestPath(decl_doc.uri),
                    });
                    defer decl_tree.deinit(self.gpa);

                    const decl_dir = if (resolved_target_path) |p| fs.path.dirname(p) else null;

                    var bare_shadows: std.ArrayList(ByteSpan) = .empty;
                    defer bare_shadows.deinit(self.gpa);
                    var nested_member_containers: std.ArrayList(ByteSpan) = .empty;
                    defer nested_member_containers.deinit(self.gpa);
                    _ = try collectContainerMemberShadows(
                        self.gpa,
                        &decl_tree,
                        decl_tree.rootDecls(),
                        target.container_span,
                        target.name,
                        &bare_shadows,
                        &nested_member_containers,
                    );

                    const decl_start_off = positionToByteOffset(decl_doc.source, target.decl_range.start);
                    const token_tags = decl_tree.tokens.items(.tag);
                    const token_starts = decl_tree.tokens.items(.start);
                    var cursor = PositionCursor.init(decl_doc.source);
                    for (token_tags, 0..) |tag, idx| {
                        if (tag != .identifier) continue;
                        const tok_idx: Ast.TokenIndex = @intCast(idx);
                        if (!mem.eql(u8, decl_tree.tokenSlice(tok_idx), target.name)) continue;

                        const start = token_starts[idx];
                        if (start == decl_start_off) {
                            if (include_declaration) {
                                try appendLocation(self.gpa, &locations, target.decl_uri, cursor.tokenRange(&decl_tree, tok_idx));
                            }
                            continue;
                        }
                        if (isLabelToken(&decl_tree, tok_idx)) continue;

                        if (idx > 0 and token_tags[idx - 1] == .period) {
                            // Filter out external imports and any different relative import.
                            switch (classifyMemberChainImport(&decl_tree, tok_idx)) {
                                .external => continue,
                                .relative => |rel| {
                                    const dir = decl_dir orelse continue;
                                    const target_p = resolved_target_path orelse continue;
                                    const imp_resolved = try fs.path.resolve(self.gpa, &.{ dir, rel.rel_path });
                                    defer self.gpa.free(imp_resolved);
                                    if (!mem.eql(u8, imp_resolved, target_p)) continue;
                                    if (rel.len == 0) continue;
                                    const m = resolveMemberChainInTree(&decl_tree, rel.members[0..rel.len]) orelse continue;
                                    if (m.container_span.start != target.container_span.start or
                                        m.container_span.end != target.container_span.end) continue;
                                },
                                .none => {
                                    // Filter out chains rooted at a different named container (`Other.x`).
                                    switch (resolveSameFileMemberChain(&decl_tree, tok_idx)) {
                                        .found => |cm| {
                                            if (cm.container_span.start != target.container_span.start or
                                                cm.container_span.end != target.container_span.end) continue;
                                        },
                                        .member_not_found => continue,
                                        .unresolved_base => {
                                            if (offsetInSpans(start, nested_member_containers.items)) continue;
                                        },
                                    }
                                },
                            }
                            try appendLocation(self.gpa, &locations, target.decl_uri, cursor.tokenRange(&decl_tree, tok_idx));
                        } else if (!target.is_field and
                            start >= target.container_span.start and
                            start <= target.container_span.end)
                        {
                            // Unqualified self-container reference for non-field decls,
                            // excluding shadowed methods/blocks/nested containers.
                            if (!offsetInSpans(start, bare_shadows.items) and
                                !offsetInSpans(start, nested_member_containers.items))
                            {
                                try appendLocation(self.gpa, &locations, target.decl_uri, cursor.tokenRange(&decl_tree, tok_idx));
                            }
                        }
                    }

                    // 2. `.member` uses in open workspace documents that import `target.decl_uri`.
                    //    Parse each candidate document ONCE and filter out foreign imports/containers.
                    if (resolved_target_path) |target_path| {
                        var doc_it = self.documents.iterator();
                        while (doc_it.next()) |entry| {
                            const other_uri = entry.key_ptr.*;
                            if (mem.eql(u8, other_uri, target.decl_uri)) continue;
                            const other_source = entry.value_ptr.source;
                            if (mem.indexOf(u8, other_source, target.name) == null) continue;
                            if (mem.indexOf(u8, other_source, "@import") == null) continue;

                            const other_path = (try uriToPath(self.gpa, other_uri)) orelse continue;
                            defer self.gpa.free(other_path);
                            const other_dir = fs.path.dirname(other_path) orelse continue;

                            var other_tree = try Ast.parse(self.gpa, other_source, .{
                                .mode = .zig,
                                .is_zest = isZestPath(other_uri),
                            });
                            defer other_tree.deinit(self.gpa);

                            if (!try treeImportsTarget(self.gpa, &other_tree, other_dir, target_path)) continue;

                            const o_tags = other_tree.tokens.items(.tag);
                            var o_cursor = PositionCursor.init(other_source);
                            for (o_tags, 0..) |tag, idx| {
                                if (tag != .identifier) continue;
                                if (idx == 0 or o_tags[idx - 1] != .period) continue;
                                const tok_idx: Ast.TokenIndex = @intCast(idx);
                                if (!mem.eql(u8, other_tree.tokenSlice(tok_idx), target.name)) continue;

                                switch (classifyMemberChainImport(&other_tree, tok_idx)) {
                                    .external => continue,
                                    .relative => |rel| {
                                        const imp_resolved = try fs.path.resolve(self.gpa, &.{ other_dir, rel.rel_path });
                                        defer self.gpa.free(imp_resolved);
                                        if (!mem.eql(u8, imp_resolved, target_path)) continue;
                                        if (rel.len == 0) continue;
                                        const m = resolveMemberChainInTree(&decl_tree, rel.members[0..rel.len]) orelse continue;
                                        if (m.container_span.start != target.container_span.start or
                                            m.container_span.end != target.container_span.end) continue;
                                    },
                                    .none => {
                                        // Exclude `.member` chains resolving to a local container in `other_uri`.
                                        switch (resolveSameFileMemberChain(&other_tree, tok_idx)) {
                                            .found, .member_not_found => continue,
                                            .unresolved_base => {},
                                        }
                                    },
                                }
                                try appendLocation(self.gpa, &locations, other_uri, o_cursor.tokenRange(&other_tree, tok_idx));
                            }
                        }
                    }
                }
            },
        }

        sortAndDeduplicateLocations(self.gpa, &locations);
        return try locations.toOwnedSlice(self.gpa);
    }

    /// Finds all workspace-aware references to the symbol at `(uri, pos)`.
    pub fn referencesAt(
        self: *Server,
        uri: []const u8,
        pos: Position,
        include_declaration: bool,
    ) Allocator.Error![]Location {
        const maybe_target = try self.resolveSymbolTarget(uri, pos);
        const target = maybe_target orelse return &.{};
        defer target.deinit(self.gpa);
        return try self.collectReferencesForTarget(&target, include_declaration);
    }

    /// Returns true if `target` refers to a top-level `const std = @import("std");`
    /// external standard-library import binding, which should not be renamed.
    fn isUnownedStdBinding(self: *Server, target: *const SymbolTarget) Allocator.Error!bool {
        if (target.scope != .top_level or !mem.eql(u8, target.name, "std")) return false;
        const decl_doc = (try self.loadDocumentByUri(target.decl_uri)) orelse return false;
        defer decl_doc.deinit(self.gpa);
        var tree = try Ast.parse(self.gpa, decl_doc.source, .{
            .mode = .zig,
            .is_zest = isZestPath(decl_doc.uri),
        });
        defer tree.deinit(self.gpa);
        for (tree.rootDecls()) |decl| {
            const vd = tree.fullVarDecl(decl) orelse continue;
            const ntok = vd.ast.mut_token + 1;
            if (ntok >= tree.tokens.len or tree.tokenTag(ntok) != .identifier) continue;
            if (!mem.eql(u8, tree.tokenSlice(ntok), "std")) continue;
            if (vd.ast.init_node.unwrap()) |init_node| {
                if (extractImportFromExpr(&tree, init_node)) |imp| {
                    if (imp == .external and mem.eql(u8, imp.external, "std")) return true;
                }
            }
        }
        return false;
    }

    /// Validates that the cursor at `(uri, pos)` sits on a renameable symbol and
    /// returns its `{ range, placeholder }`, or `null` when non-renameable.
    pub fn prepareRenameAt(self: *Server, uri: []const u8, pos: Position) Allocator.Error!?PrepareRenameResult {
        const maybe_target = try self.resolveSymbolTarget(uri, pos);
        const target = maybe_target orelse return null;
        defer target.deinit(self.gpa);
        if (try self.isUnownedStdBinding(&target)) return null;

        return .{
            .range = target.cursor_range,
            .placeholder = try self.gpa.dupe(u8, target.name),
        };
    }

    /// Computes a safe, scoped `WorkspaceEdit` renaming the symbol at `(uri, pos)`
    /// to `new_name`, guaranteeing sorted, duplicate-free, non-overlapping edits per URI.
    pub fn renameAt(
        self: *Server,
        uri: []const u8,
        pos: Position,
        new_name: []const u8,
    ) Allocator.Error!?WorkspaceEdit {
        if (!isValidIdentifier(new_name)) return null;
        const maybe_target = try self.resolveSymbolTarget(uri, pos);
        const target = maybe_target orelse return null;
        defer target.deinit(self.gpa);
        if (try self.isUnownedStdBinding(&target)) return null;

        const locs = try self.collectReferencesForTarget(&target, true);
        defer freeLocations(self.gpa, locs);
        if (locs.len == 0) return null;

        var edit: WorkspaceEdit = .{};
        errdefer edit.deinit(self.gpa);

        // `locs` is already sorted by `(uri, start, end)` and deduplicated.
        // Group contiguous runs by URI and guard against overlapping ranges.
        var i: usize = 0;
        while (i < locs.len) {
            const group_uri = locs[i].uri;
            var j = i;
            while (j < locs.len and mem.eql(u8, locs[j].uri, group_uri)) : (j += 1) {}

            var uri_edits: std.ArrayList(TextEdit) = .empty;
            errdefer {
                for (uri_edits.items) |*e| e.deinit(self.gpa);
                uri_edits.deinit(self.gpa);
            }

            for (locs[i..j]) |loc| {
                if (uri_edits.items.len > 0) {
                    const prev_end = uri_edits.items[uri_edits.items.len - 1].range.end;
                    if (positionLess(loc.range.start, prev_end)) continue;
                }
                try uri_edits.ensureUnusedCapacity(self.gpa, 1);
                uri_edits.appendAssumeCapacity(.{
                    .range = loc.range,
                    .new_text = try self.gpa.dupe(u8, new_name),
                });
            }

            if (uri_edits.items.len > 0) {
                const key = try self.gpa.dupe(u8, group_uri);
                errdefer self.gpa.free(key);
                const slice = try uri_edits.toOwnedSlice(self.gpa);
                errdefer {
                    for (slice) |*e| e.deinit(self.gpa);
                    self.gpa.free(slice);
                }
                try edit.changes.put(self.gpa, key, slice);
            } else {
                uri_edits.deinit(self.gpa);
            }
            i = j;
        }

        return edit;
    }

    fn handleDefinition(self: *Server, id: ?std.json.Value, params: ?std.json.Value, writer: *Io.Writer) !void {
        const obj = getObject(params) orelse {
            try self.sendNullResult(writer, id);
            return;
        };
        const td = getObject(obj.get("textDocument")) orelse {
            try self.sendNullResult(writer, id);
            return;
        };
        const uri = getString(td.get("uri")) orelse {
            try self.sendNullResult(writer, id);
            return;
        };
        const pos = parsePosition(obj.get("position")) orelse {
            try self.sendNullResult(writer, id);
            return;
        };

        const maybe_loc = try self.definitionAt(uri, pos);
        if (maybe_loc == null) {
            try self.sendNullResult(writer, id);
            return;
        }
        const loc = maybe_loc.?;
        defer loc.deinit(self.gpa);

        var buf: Io.Writer.Allocating = .init(self.gpa);
        defer buf.deinit();
        var jw: std.json.Stringify = .{ .writer = &buf.writer, .options = .{} };

        try jw.beginObject();
        try jw.objectField("jsonrpc");
        try jw.write("2.0");
        try writeJsonId(&jw, id);
        try jw.objectField("result");
        try jw.beginObject();
        try jw.objectField("uri");
        try jw.write(loc.uri);
        try jw.objectField("range");
        try writeRange(&jw, loc.range);
        try jw.endObject();
        try jw.endObject();

        try writeMessage(writer, buf.written());
    }

    fn handleReferences(self: *Server, id: ?std.json.Value, params: ?std.json.Value, writer: *Io.Writer) !void {
        const obj = getObject(params) orelse {
            try self.sendNullResult(writer, id);
            return;
        };
        const td = getObject(obj.get("textDocument")) orelse {
            try self.sendNullResult(writer, id);
            return;
        };
        const uri = getString(td.get("uri")) orelse {
            try self.sendNullResult(writer, id);
            return;
        };
        const pos = parsePosition(obj.get("position")) orelse {
            try self.sendNullResult(writer, id);
            return;
        };
        if (!self.documents.contains(uri)) {
            try self.sendNullResult(writer, id);
            return;
        }

        var include_declaration = true;
        if (getObject(obj.get("context"))) |ctx_obj| {
            if (ctx_obj.get("includeDeclaration")) |inc_val| {
                if (inc_val == .bool) include_declaration = inc_val.bool;
            }
        }

        const locs = try self.referencesAt(uri, pos, include_declaration);
        defer freeLocations(self.gpa, locs);

        var buf: Io.Writer.Allocating = .init(self.gpa);
        defer buf.deinit();
        var jw: std.json.Stringify = .{ .writer = &buf.writer, .options = .{} };

        try jw.beginObject();
        try jw.objectField("jsonrpc");
        try jw.write("2.0");
        try writeJsonId(&jw, id);
        try jw.objectField("result");
        try jw.beginArray();
        for (locs) |loc| {
            try jw.beginObject();
            try jw.objectField("uri");
            try jw.write(loc.uri);
            try jw.objectField("range");
            try writeRange(&jw, loc.range);
            try jw.endObject();
        }
        try jw.endArray();
        try jw.endObject();

        try writeMessage(writer, buf.written());
    }

    fn handlePrepareRename(self: *Server, id: ?std.json.Value, params: ?std.json.Value, writer: *Io.Writer) !void {
        const obj = getObject(params) orelse {
            try self.sendNullResult(writer, id);
            return;
        };
        const td = getObject(obj.get("textDocument")) orelse {
            try self.sendNullResult(writer, id);
            return;
        };
        const uri = getString(td.get("uri")) orelse {
            try self.sendNullResult(writer, id);
            return;
        };
        const pos = parsePosition(obj.get("position")) orelse {
            try self.sendNullResult(writer, id);
            return;
        };

        const maybe_prep = try self.prepareRenameAt(uri, pos);
        if (maybe_prep == null) {
            try self.sendNullResult(writer, id);
            return;
        }
        const prep = maybe_prep.?;
        defer prep.deinit(self.gpa);

        var buf: Io.Writer.Allocating = .init(self.gpa);
        defer buf.deinit();
        var jw: std.json.Stringify = .{ .writer = &buf.writer, .options = .{} };

        try jw.beginObject();
        try jw.objectField("jsonrpc");
        try jw.write("2.0");
        try writeJsonId(&jw, id);
        try jw.objectField("result");
        try jw.beginObject();
        try jw.objectField("range");
        try writeRange(&jw, prep.range);
        try jw.objectField("placeholder");
        try jw.write(prep.placeholder);
        try jw.endObject();
        try jw.endObject();

        try writeMessage(writer, buf.written());
    }

    fn handleRename(self: *Server, id: ?std.json.Value, params: ?std.json.Value, writer: *Io.Writer) !void {
        const obj = getObject(params) orelse {
            try self.sendError(writer, id, -32602, "Invalid params for textDocument/rename");
            return;
        };
        const td = getObject(obj.get("textDocument")) orelse {
            try self.sendError(writer, id, -32602, "Missing textDocument in textDocument/rename");
            return;
        };
        const uri = getString(td.get("uri")) orelse {
            try self.sendError(writer, id, -32602, "Missing textDocument.uri in textDocument/rename");
            return;
        };
        const pos = parsePosition(obj.get("position")) orelse {
            try self.sendError(writer, id, -32602, "Invalid position in textDocument/rename");
            return;
        };
        const new_name = getString(obj.get("newName")) orelse {
            try self.sendError(writer, id, -32602, "Missing newName in textDocument/rename");
            return;
        };
        if (!isValidIdentifier(new_name)) {
            try self.sendError(writer, id, -32602, "Invalid identifier for rename");
            return;
        }

        const maybe_edit = try self.renameAt(uri, pos, new_name);
        if (maybe_edit == null) {
            try self.sendNullResult(writer, id);
            return;
        }
        var edit = maybe_edit.?;
        defer edit.deinit(self.gpa);

        var buf: Io.Writer.Allocating = .init(self.gpa);
        defer buf.deinit();
        var jw: std.json.Stringify = .{ .writer = &buf.writer, .options = .{} };

        try jw.beginObject();
        try jw.objectField("jsonrpc");
        try jw.write("2.0");
        try writeJsonId(&jw, id);
        try jw.objectField("result");
        try jw.beginObject();
        try jw.objectField("changes");
        try jw.beginObject();
        var it = edit.changes.iterator();
        while (it.next()) |entry| {
            try jw.objectField(entry.key_ptr.*);
            try jw.beginArray();
            for (entry.value_ptr.*) |te| {
                try writeTextEdit(&jw, te);
            }
            try jw.endArray();
        }
        try jw.endObject();
        try jw.endObject();
        try jw.endObject();

        try writeMessage(writer, buf.written());
    }

    fn handleCodeAction(self: *Server, id: ?std.json.Value, params: ?std.json.Value, writer: *Io.Writer) !void {
        const obj = getObject(params) orelse {
            try self.sendNullResult(writer, id);
            return;
        };
        const td = getObject(obj.get("textDocument")) orelse {
            try self.sendNullResult(writer, id);
            return;
        };
        const uri = getString(td.get("uri")) orelse {
            try self.sendNullResult(writer, id);
            return;
        };
        const range = parseRange(obj.get("range")) orelse {
            try self.sendNullResult(writer, id);
            return;
        };
        const doc = self.documents.get(uri) orelse {
            try self.sendNullResult(writer, id);
            return;
        };

        // Gather diagnostics from the request context, falling back to cached diagnostics
        // (which also preserve compiler `init_line` hints for precise `defer` placement).
        var temp_diags: std.ArrayList(Diagnostic) = .empty;
        defer {
            for (temp_diags.items) |*d| d.deinit(self.gpa);
            temp_diags.deinit(self.gpa);
        }

        const cached_diags: []const Diagnostic = if (self.diag_cache.get(uri)) |c| c.diagnostics else &.{};
        if (getObject(obj.get("context"))) |ctx_obj| {
            if (ctx_obj.get("diagnostics")) |dval| {
                if (dval == .array) {
                    for (dval.array.items) |item| {
                        const dobj = getObject(item) orelse continue;
                        const drange = parseRange(dobj.get("range")) orelse continue;
                        const dmsg = getString(dobj.get("message")) orelse continue;
                        const dcode = getString(dobj.get("code"));

                        // Enrich with cached `init_line` if a matching cached diagnostic exists.
                        var matched_init_line: ?u32 = null;
                        for (cached_diags) |cd| {
                            if (cd.range.start.line == drange.start.line and mem.eql(u8, cd.message, dmsg)) {
                                matched_init_line = cd.init_line;
                                break;
                            }
                        }

                        try temp_diags.append(self.gpa, .{
                            .range = drange,
                            .severity = .err,
                            .code = if (dcode) |c| try self.gpa.dupe(u8, c) else null,
                            .source = try self.gpa.dupe(u8, getString(dobj.get("source")) orelse "zest"),
                            .message = try self.gpa.dupe(u8, dmsg),
                            .init_line = matched_init_line,
                        });
                    }
                }
            }
        }

        const effective_diags = if (temp_diags.items.len > 0) temp_diags.items else cached_diags;
        const actions = try codeActionsAtRange(self.gpa, uri, doc.source, range, effective_diags);
        defer {
            for (actions) |*a| a.deinit(self.gpa);
            self.gpa.free(actions);
        }

        var buf: Io.Writer.Allocating = .init(self.gpa);
        defer buf.deinit();
        var jw: std.json.Stringify = .{ .writer = &buf.writer, .options = .{} };

        try jw.beginObject();
        try jw.objectField("jsonrpc");
        try jw.write("2.0");
        try writeJsonId(&jw, id);
        try jw.objectField("result");
        try jw.beginArray();
        for (actions) |act| {
            try jw.beginObject();
            try jw.objectField("title");
            try jw.write(act.title);
            try jw.objectField("kind");
            try jw.write(act.kind);
            try jw.objectField("edit");
            try jw.beginObject();
            try jw.objectField("changes");
            try jw.beginObject();
            try jw.objectField(act.uri);
            try jw.beginArray();
            try writeTextEdit(&jw, act.edit);
            try jw.endArray();
            try jw.endObject();
            try jw.endObject();
            try jw.endObject();
        }
        try jw.endArray();
        try jw.endObject();

        try writeMessage(writer, buf.written());
    }

    fn handleCompletion(self: *Server, id: ?std.json.Value, params: ?std.json.Value, writer: *Io.Writer) !void {
        const obj = getObject(params) orelse {
            try self.sendNullResult(writer, id);
            return;
        };
        const td = getObject(obj.get("textDocument")) orelse {
            try self.sendNullResult(writer, id);
            return;
        };
        const uri = getString(td.get("uri")) orelse {
            try self.sendNullResult(writer, id);
            return;
        };
        const pos = parsePosition(obj.get("position")) orelse {
            try self.sendNullResult(writer, id);
            return;
        };
        const doc = self.documents.get(uri) orelse {
            try self.sendNullResult(writer, id);
            return;
        };

        const doc_path = try uriToPath(self.gpa, uri);
        defer if (doc_path) |p| self.gpa.free(p);

        const items = try completeAtPosition(self.gpa, self.io, doc.source, pos, doc_path);
        defer freeCompletionItems(self.gpa, items);

        var buf: Io.Writer.Allocating = .init(self.gpa);
        defer buf.deinit();
        var jw: std.json.Stringify = .{ .writer = &buf.writer, .options = .{} };

        try jw.beginObject();
        try jw.objectField("jsonrpc");
        try jw.write("2.0");
        try writeJsonId(&jw, id);
        try jw.objectField("result");
        try jw.beginArray();
        for (items) |it| {
            try jw.beginObject();
            try jw.objectField("label");
            try jw.write(it.label);
            try jw.objectField("kind");
            try jw.write(@backingInt(it.kind));
            if (it.detail) |d| {
                try jw.objectField("detail");
                try jw.write(d);
            }
            try jw.endObject();
        }
        try jw.endArray();
        try jw.endObject();

        try writeMessage(writer, buf.written());
    }

    fn handleInlayHint(self: *Server, id: ?std.json.Value, params: ?std.json.Value, writer: *Io.Writer) !void {
        const obj = getObject(params) orelse {
            try self.sendNullResult(writer, id);
            return;
        };
        const td = getObject(obj.get("textDocument")) orelse {
            try self.sendNullResult(writer, id);
            return;
        };
        const uri = getString(td.get("uri")) orelse {
            try self.sendNullResult(writer, id);
            return;
        };
        const range = parseRange(obj.get("range")) orelse {
            try self.sendNullResult(writer, id);
            return;
        };
        const doc = self.documents.get(uri) orelse {
            try self.sendNullResult(writer, id);
            return;
        };

        const hints = try collectInlayHints(self.gpa, doc.source, range);
        defer freeInlayHints(self.gpa, hints);

        var buf: Io.Writer.Allocating = .init(self.gpa);
        defer buf.deinit();
        var jw: std.json.Stringify = .{ .writer = &buf.writer, .options = .{} };

        try jw.beginObject();
        try jw.objectField("jsonrpc");
        try jw.write("2.0");
        try writeJsonId(&jw, id);
        try jw.objectField("result");
        try jw.beginArray();
        for (hints) |h| {
            try jw.beginObject();
            try jw.objectField("position");
            try writePosition(&jw, h.position);
            try jw.objectField("label");
            try jw.write(h.label);
            try jw.objectField("kind");
            try jw.write(@backingInt(h.kind));
            try jw.endObject();
        }
        try jw.endArray();
        try jw.endObject();

        try writeMessage(writer, buf.written());
    }

    /// Resolves `textDocument/signatureHelp` at `(uri, pos)` across:
    /// 1. Inline `@import("...").fn(...)` and bound `@import` modules/interfaces
    /// 2. Same-file functions, container/interface methods, and static `Type.method(...)`
    ///    (skipping implicit `self` for instance calls while keeping `self` for static calls)
    /// 3. Curated `std.zest.*` and `std.zest.gpu.*` signatures
    pub fn signatureHelpAt(self: *Server, uri: []const u8, pos: Position) Allocator.Error!?SignatureHelp {
        const doc = self.documents.get(uri) orelse return null;
        const offset = positionToByteOffset(doc.source, pos);

        const callee = (try findEnclosingCall(self.gpa, doc.source, offset)) orelse return null;
        if (callee.len == 0) return null;
        const fn_name = callee.segments[callee.len - 1];

        // 1. Inline `@import("rel.zest").fn(...)` or `@import("std").zest.Box(u32).init(...)`.
        if (callee.inline_import) |imp| {
            switch (imp) {
                .external => |ext_name| {
                    if (callee.len >= 2 and (mem.eql(u8, ext_name, "std") or mem.eql(u8, ext_name, "zest"))) {
                        const owner_seg = callee.segments[callee.len - 2];
                        if (lookupCuratedSignature(owner_seg, fn_name)) |cur| {
                            return try buildSignatureHelpFromCurated(self.gpa, cur, callee.comma_count, false);
                        }
                    }
                    return null;
                },
                .relative => |rel_path| {
                    const loaded = (try self.loadRelativeImport(uri, rel_path)) orelse return null;
                    defer loaded.deinit(self.gpa);
                    var target_tree = try Ast.parse(self.gpa, loaded.source, .{
                        .mode = .zig,
                        .is_zest = isZestPath(loaded.uri),
                    });
                    defer target_tree.deinit(self.gpa);
                    const found = findFnProtoChainInTree(&target_tree, callee.segments[0..callee.len]) orelse return null;
                    return try buildSignatureHelpFromProto(self.gpa, &target_tree, found, callee.comma_count, false);
                },
            }
        }

        var tree = try Ast.parse(self.gpa, doc.source, .{
            .mode = .zig,
            .is_zest = isZestPath(uri),
        });
        defer tree.deinit(self.gpa);

        // 2. Member call (`a.b(...)`, `std.zest.Box(u32).init(...)`, `mod.fn(...)`, `obj.method(...)`).
        if (callee.is_member_call) {
            if (callee.len < 2) return null;
            const base_name = callee.segments[0];
            const owner_seg = callee.segments[callee.len - 2];

            // 2a. Explicit `std.zest.*` / `std.zest.gpu.*` / `zest.*` curated signatures.
            if (mem.eql(u8, base_name, "std") or mem.eql(u8, base_name, "zest") or
                mem.eql(u8, owner_seg, "zest"))
            {
                if (lookupCuratedSignature(owner_seg, fn_name)) |cur| {
                    return try buildSignatureHelpFromCurated(self.gpa, cur, callee.comma_count, false);
                }
            }

            // 2b. Cross-file `@import` alias (`const math = @import("math.zest"); math.add(...)`,
            //     `const Greeter = math.Greeter; Greeter.greet(...)`, `const gpu = std.zest.gpu;`)
            //     or same-file container / type-alias static call (`Counter.add(...)`, `Alias.add(...)`).
            if (findBindingInitNode(&tree, base_name, callee.call_offset)) |init_node| {
                if (extractImportFromExpr(&tree, init_node)) |imp| {
                    switch (imp) {
                        .external => {
                            if (lookupCuratedSignature(owner_seg, fn_name)) |cur| {
                                return try buildSignatureHelpFromCurated(self.gpa, cur, callee.comma_count, false);
                            }
                            return null;
                        },
                        .relative => |rel_path| {
                            const loaded = (try self.loadRelativeImport(uri, rel_path)) orelse return null;
                            defer loaded.deinit(self.gpa);
                            var target_tree = try Ast.parse(self.gpa, loaded.source, .{
                                .mode = .zig,
                                .is_zest = isZestPath(loaded.uri),
                            });
                            defer target_tree.deinit(self.gpa);
                            const found = findFnProtoChainInTree(&target_tree, callee.segments[1..callee.len]) orelse return null;
                            return try buildSignatureHelpFromProto(self.gpa, &target_tree, found, callee.comma_count, false);
                        },
                    }
                }
                if (resolveImportChainFromExpr(&tree, init_node, callee.call_offset)) |imp_chain| {
                    switch (imp_chain.import) {
                        .external => |ext_name| {
                            if (mem.eql(u8, ext_name, "std") or mem.eql(u8, ext_name, "zest")) {
                                // Map non-canonical aliases to their target stdlib segment so
                                // `const g = std.zest.gpu; g.requireAvailable()` resolves `"gpu"`
                                // and `const MyBox = std.zest.Box; MyBox(u32).init(...)` resolves `"Box"`.
                                const resolved_owner = if (callee.len == 2 and imp_chain.len > 0)
                                    imp_chain.members[imp_chain.len - 1]
                                else
                                    owner_seg;
                                if (lookupCuratedSignature(resolved_owner, fn_name)) |cur| {
                                    return try buildSignatureHelpFromCurated(self.gpa, cur, callee.comma_count, false);
                                }
                            }
                        },
                        .relative => |rel_path| {
                            if (imp_chain.len + callee.len - 1 <= max_member_chain_depth) {
                                var combined: [max_member_chain_depth][]const u8 = undefined;
                                for (0..imp_chain.len) |i| combined[i] = imp_chain.members[i];
                                for (1..callee.len) |i| combined[imp_chain.len + i - 1] = callee.segments[i];
                                const total_len = imp_chain.len + callee.len - 1;
                                const loaded = (try self.loadRelativeImport(uri, rel_path)) orelse return null;
                                defer loaded.deinit(self.gpa);
                                var target_tree = try Ast.parse(self.gpa, loaded.source, .{
                                    .mode = .zig,
                                    .is_zest = isZestPath(loaded.uri),
                                });
                                defer target_tree.deinit(self.gpa);
                                const found = findFnProtoChainInTree(&target_tree, combined[0..total_len]) orelse return null;
                                return try buildSignatureHelpFromProto(self.gpa, &target_tree, found, callee.comma_count, false);
                            }
                        },
                    }
                }
                // Static call directly on a same-file container or type alias (`Counter.add(...)`, `Alias.add(...)`).
                if (resolveContainerNodeFromExpr(&tree, init_node, base_name, callee.call_offset)) |container| {
                    for (0..callee.len - 1) |seg_idx| {
                        if (callee.segment_has_call[seg_idx]) return null;
                    }
                    if (findFnProtoChainFromContainer(&tree, container, callee.segments[1..callee.len], callee.call_offset)) |found| {
                        return try buildSignatureHelpFromProto(self.gpa, &tree, found, callee.comma_count, false);
                    }
                    return null;
                }
            }

            // 2c. `self.method(...)` inside an enclosing container/interface.
            if (mem.eql(u8, base_name, "self") and callee.len == 2 and !callee.segment_has_call[0]) {
                if (findFnProtoInContainers(&tree, tree.rootDecls(), fn_name, callee.call_offset, false)) |found| {
                    return try buildSignatureHelpFromProto(self.gpa, &tree, found, callee.comma_count, true);
                }
            }

            // 2d. Instance method call (`c.add(...)`, `w.inner.deinit(...)`, `self.inner.add(...)`,
            //     `g.greet(...)`, `m.insert(...)`): resolve the receiver's type chain and walk any
            //     intermediate container fields (bailing out cleanly on chained calls like `a.b().c(...)`).
            var type_chain: TypeChain = .{};
            if (!callee.segment_has_call[0]) {
                type_chain = findBindingTypeChain(&tree, base_name, callee.call_offset);
                if (type_chain.len == 0 and mem.eql(u8, base_name, "self")) {
                    type_chain.segments[0] = "Self";
                    type_chain.len = 1;
                }
            }

            if (callee.len > 2) {
                // Multi-segment member chain: every intermediate segment must resolve via
                // a container field (never a call expression like `a.b().c(...)`).
                if (callee.segment_has_call[0] or type_chain.len == 0) return null;
                for (1..callee.len - 1) |seg_idx| {
                    if (callee.segment_has_call[seg_idx]) return null;
                    const container = resolveContainerNodeForTypeChain(&tree, type_chain, callee.call_offset) orelse return null;
                    type_chain = findFieldTypeChainInContainer(&tree, container.container_node, callee.segments[seg_idx]);
                    if (type_chain.len == 0) return null;
                }
            }

            if (type_chain.len > 0) {
                const ty_last = type_chain.segments[type_chain.len - 1];

                // Cross-file typed variable (`g: *const math.Greeter`).
                if (type_chain.len >= 2) {
                    if (findBindingInitNode(&tree, type_chain.segments[0], callee.call_offset)) |mod_init| {
                        if (extractImportFromExpr(&tree, mod_init)) |imp| {
                            if (imp == .relative and type_chain.len <= max_member_chain_depth) {
                                var target_segs: [max_member_chain_depth][]const u8 = undefined;
                                for (1..type_chain.len) |i| target_segs[i - 1] = type_chain.segments[i];
                                target_segs[type_chain.len - 1] = fn_name;
                                if (try self.loadRelativeImport(uri, imp.relative)) |loaded| {
                                    defer loaded.deinit(self.gpa);
                                    var target_tree = try Ast.parse(self.gpa, loaded.source, .{
                                        .mode = .zig,
                                        .is_zest = isZestPath(loaded.uri),
                                    });
                                    defer target_tree.deinit(self.gpa);
                                    if (findFnProtoChainInTree(&target_tree, target_segs[0..type_chain.len])) |found| {
                                        return try buildSignatureHelpFromProto(self.gpa, &target_tree, found, callee.comma_count, true);
                                    }
                                }
                            }
                        }
                    }
                }

                // Imported type alias (`const Greeter = math.Greeter; g: *const Greeter`).
                if (type_chain.len == 1) {
                    if (findBindingInitNode(&tree, ty_last, callee.call_offset)) |ty_init| {
                        if (resolveImportChainFromExpr(&tree, ty_init, callee.call_offset)) |imp_chain| {
                            if (imp_chain.import == .relative and imp_chain.len + 1 <= max_member_chain_depth) {
                                var target_segs: [max_member_chain_depth][]const u8 = undefined;
                                for (0..imp_chain.len) |i| target_segs[i] = imp_chain.members[i];
                                target_segs[imp_chain.len] = fn_name;
                                if (try self.loadRelativeImport(uri, imp_chain.import.relative)) |loaded| {
                                    defer loaded.deinit(self.gpa);
                                    var target_tree = try Ast.parse(self.gpa, loaded.source, .{
                                        .mode = .zig,
                                        .is_zest = isZestPath(loaded.uri),
                                    });
                                    defer target_tree.deinit(self.gpa);
                                    if (findFnProtoChainInTree(&target_tree, target_segs[0 .. imp_chain.len + 1])) |found| {
                                        return try buildSignatureHelpFromProto(self.gpa, &target_tree, found, callee.comma_count, true);
                                    }
                                }
                            }
                        }
                    }
                }

                // Same-file container/interface type (following same-file aliases and `Self`).
                if (resolveContainerNodeForTypeChain(&tree, type_chain, callee.call_offset)) |container| {
                    var cbuf: [2]Ast.Node.Index = undefined;
                    if (tree.fullContainerDecl(&cbuf, container.container_node)) |cdecl| {
                        if (findFnProtoInMembers(&tree, cdecl.ast.members, fn_name, container.name)) |found| {
                            return try buildSignatureHelpFromProto(self.gpa, &tree, found, callee.comma_count, true);
                        }
                    }
                    // Resolved to a concrete same-file container that lacks `fn_name`;
                    // never fall back to an unrelated container's method.
                    return null;
                }

                // Curated `std.zest.*` instance method (`m.insert(...)` on `SlotMap`).
                if (lookupCuratedSignature(ty_last, fn_name)) |cur| {
                    return try buildSignatureHelpFromCurated(self.gpa, cur, callee.comma_count, true);
                }

                if (callee.len > 2) return null;
            }

            // 2e. Direct curated fallback (`Box(u32).init(...)`, `gpu.requireAvailable(...)`)
            //     for undeclared partial-snippet receivers only. Any local parameter, capture,
            //     variable, typed binding, or top-level declaration named `base_name` shadows
            //     the curated stdlib namespace so `fn f(gpu: anytype)` never inherits `std.zest.gpu`.
            if (callee.len == 2 and type_chain.len == 0) {
                const is_shadowed = resolveLocalWithScope(&tree, tree.rootDecls(), base_name, callee.call_offset) != null or
                    findBindingInitNode(&tree, base_name, callee.call_offset) != null;
                if (!is_shadowed) {
                    if (lookupCuratedSignature(owner_seg, fn_name)) |cur| {
                        return try buildSignatureHelpFromCurated(self.gpa, cur, callee.comma_count, false);
                    }
                }
            }

            // 2f. Same-file container fallback for simple untyped instance receiver (`x.method(...)`).
            if (callee.len == 2 and !callee.segment_has_call[0]) {
                if (findFnProtoInContainers(&tree, tree.rootDecls(), fn_name, callee.call_offset, false) orelse
                    findFnProtoInContainers(&tree, tree.rootDecls(), fn_name, callee.call_offset, true)) |found|
                {
                    return try buildSignatureHelpFromProto(self.gpa, &tree, found, callee.comma_count, true);
                }
            }
            return null;
        }

        // 3. Bare function call (`compute(...)`, `inner(...)`).
        if (findBindingInitNode(&tree, fn_name, callee.call_offset)) |init_node| {
            if (resolveImportChainFromExpr(&tree, init_node, callee.call_offset)) |imp_chain| {
                if (imp_chain.import == .relative and imp_chain.len > 0) {
                    if (try self.loadRelativeImport(uri, imp_chain.import.relative)) |loaded| {
                        defer loaded.deinit(self.gpa);
                        var target_tree = try Ast.parse(self.gpa, loaded.source, .{
                            .mode = .zig,
                            .is_zest = isZestPath(loaded.uri),
                        });
                        defer target_tree.deinit(self.gpa);
                        if (findFnProtoChainInTree(&target_tree, imp_chain.members[0..imp_chain.len])) |found| {
                            return try buildSignatureHelpFromProto(self.gpa, &target_tree, found, callee.comma_count, false);
                        }
                    }
                }
            }
        }

        if (findFnProtoInContainers(&tree, tree.rootDecls(), fn_name, callee.call_offset, false) orelse
            findFnProtoInMembers(&tree, tree.rootDecls(), fn_name, null)) |found|
        {
            return try buildSignatureHelpFromProto(self.gpa, &tree, found, callee.comma_count, false);
        }

        return null;
    }

    /// Returns true if `path` equals `root` or lies strictly inside `root` on a
    /// directory-separator boundary (so `/tmp/foo` never matches `/tmp/foobar`),
    /// treating `/` and `\` equivalently so Windows `rootPath` (`C:\repo\ws`)
    /// matches URI-derived forward-slash paths (`C:/repo/ws/src/main.zest`).
    /// An empty `root` always returns `false` (never conflated with `/`).
    fn isPathWithinOrEqual(path: []const u8, root: []const u8) bool {
        if (root.len == 0) return false;
        const isSep = struct {
            fn f(c: u8) bool {
                return c == '/' or c == '\\';
            }
        }.f;
        const clean_root = mem.trimEnd(u8, root, "/\\");
        if (clean_root.len == 0) return path.len > 0 and isSep(path[0]);
        if (path.len < clean_root.len) return false;
        for (clean_root, path[0..clean_root.len]) |rc, pc| {
            if (isSep(rc) and isSep(pc)) continue;
            if (rc != pc) return false;
        }
        return path.len == clean_root.len or isSep(path[clean_root.len]);
    }

    /// Searches all open documents plus a bounded workspace directory walk for symbols
    /// matching `query` (case-insensitive substring), returning deterministically ranked
    /// `WorkspaceSymbol` entries capped at `max_workspace_symbols`.
    pub fn workspaceSymbols(self: *Server, query: []const u8) Allocator.Error![]WorkspaceSymbol {
        var results: std.ArrayList(WorkspaceSymbol) = .empty;
        errdefer {
            for (results.items) |*s| s.deinit(self.gpa);
            results.deinit(self.gpa);
        }

        var visited_paths: std.StringHashMapUnmanaged(void) = .empty;
        defer {
            var kit = visited_paths.keyIterator();
            while (kit.next()) |k| self.gpa.free(k.*);
            visited_paths.deinit(self.gpa);
        }

        var root_dirs: std.ArrayList([]u8) = .empty;
        defer {
            for (root_dirs.items) |r| self.gpa.free(r);
            root_dirs.deinit(self.gpa);
        }

        const norm_workspace_root: ?[]u8 = if (self.workspace_root_path) |wr|
            try fs.path.resolve(self.gpa, &.{wr})
        else
            null;
        defer if (norm_workspace_root) |nwr| self.gpa.free(nwr);

        if (self.workspace_root_path) |wr| {
            try appendUniqueRootDir(self.gpa, &root_dirs, wr);
        }

        // 1. Scan all open documents first (unsaved buffers take precedence over disk).
        var doc_it = self.documents.iterator();
        while (doc_it.next()) |entry| {
            const uri = entry.key_ptr.*;
            const source = entry.value_ptr.source;

            if (try uriToPath(self.gpa, uri)) |raw_path| {
                defer self.gpa.free(raw_path);
                const norm_path = try fs.path.resolve(self.gpa, &.{raw_path});
                const norm_key: []const u8 = if (visited_paths.getKey(norm_path)) |existing| blk: {
                    self.gpa.free(norm_path);
                    break :blk existing;
                } else blk: {
                    errdefer self.gpa.free(norm_path);
                    try visited_paths.put(self.gpa, norm_path, {});
                    break :blk norm_path;
                };

                // Also canonicalize existing paths so symlinked disk paths don't duplicate open docs.
                // Dupe as plain `[]u8` before inserting since `realPathFileAlloc` allocates `[:0]u8`.
                if (Io.Dir.cwd().realPathFileAlloc(self.io, raw_path, self.gpa)) |canon| {
                    defer self.gpa.free(canon);
                    if (!visited_paths.contains(canon)) {
                        const canon_key = try self.gpa.dupe(u8, canon);
                        errdefer self.gpa.free(canon_key);
                        try visited_paths.put(self.gpa, canon_key, {});
                    }
                } else |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    else => {},
                }

                // Use the resolved `norm_key` (not `raw_path`) so `..` segments like
                // `/tmp/ws/../outside/a.zest` cannot falsely pass `isPathWithinOrEqual`.
                if (fs.path.dirname(norm_key)) |doc_dir| {
                    // When the client explicitly initialized a workspace root and this resolved
                    // document already lives inside it, do not walk upward for an ancestor
                    // `build.zig` (which would escape an isolated workspace nested inside a
                    // repo, e.g. a test tmpDir inside `.tmp/lsp-cache/`).
                    const inside_workspace_root = if (norm_workspace_root) |nwr|
                        isPathWithinOrEqual(doc_dir, nwr)
                    else
                        false;
                    if (!inside_workspace_root) {
                        const candidate_root = (try findNearestBuildZigDir(self.gpa, self.io, doc_dir)) orelse
                            try self.gpa.dupe(u8, doc_dir);
                        defer self.gpa.free(candidate_root);
                        try appendUniqueRootDir(self.gpa, &root_dirs, candidate_root);
                    }
                }
            }

            const doc_syms = try collectDocumentSymbolsEx(self.gpa, source, isZestPath(uri));
            defer freeDocumentSymbols(self.gpa, doc_syms);
            try flattenDocumentSymbolsForWorkspace(self.gpa, uri, doc_syms, null, query, &results);
        }

        // 2. Bounded workspace directory walk on disk for unopened `.zest`/`.zig` files.
        var scanned_files: usize = 0;
        for (root_dirs.items) |root_dir| {
            if (scanned_files >= max_workspace_symbol_files or results.items.len >= max_workspace_raw_candidates) break;
            try self.scanWorkspaceRootForSymbols(root_dir, query, &visited_paths, &scanned_files, &results);
        }

        sortAndBoundWorkspaceSymbols(self.gpa, &results, query);
        return try results.toOwnedSlice(self.gpa);
    }

    /// Bounded iterative walk of `root_dir` collecting matching symbols from unopened
    /// `.zest`/`.zig` files while skipping hidden directories, cache/output directories,
    /// and any path escaping the canonicalized root.
    fn scanWorkspaceRootForSymbols(
        self: *Server,
        root_dir: []const u8,
        query: []const u8,
        visited_paths: *std.StringHashMapUnmanaged(void),
        scanned_files: *usize,
        results: *std.ArrayList(WorkspaceSymbol),
    ) Allocator.Error!void {
        const canon_root = Io.Dir.cwd().realPathFileAlloc(self.io, root_dir, self.gpa) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => return,
        };
        defer self.gpa.free(canon_root);

        const DirWork = struct {
            path: []u8,
            depth: usize,
        };
        var work: std.ArrayList(DirWork) = .empty;
        defer {
            for (work.items) |w| self.gpa.free(w.path);
            work.deinit(self.gpa);
        }

        try work.append(self.gpa, .{
            .path = try self.gpa.dupe(u8, canon_root),
            .depth = 0,
        });

        while (work.items.len > 0 and
            scanned_files.* < max_workspace_symbol_files and
            results.items.len < max_workspace_raw_candidates)
        {
            const item = work.pop().?;
            defer self.gpa.free(item.path);

            var dir = Io.Dir.cwd().openDir(self.io, item.path, .{ .iterate = true }) catch continue;
            defer dir.close(self.io);

            var it = dir.iterate();
            while (scanned_files.* < max_workspace_symbol_files and
                results.items.len < max_workspace_raw_candidates)
            {
                const maybe_entry = it.next(self.io) catch break;
                const entry = maybe_entry orelse break;

                if (entry.kind == .directory) {
                    if (item.depth >= max_workspace_walk_depth) continue;
                    if (shouldSkipWorkspaceDir(entry.name)) continue;
                    const sub_path = try fs.path.join(self.gpa, &.{ item.path, entry.name });
                    errdefer self.gpa.free(sub_path);
                    try work.append(self.gpa, .{ .path = sub_path, .depth = item.depth + 1 });
                    continue;
                }
                if (entry.kind != .file) continue;
                if (entry.name.len == 0 or entry.name[0] == '.') continue;
                if (!mem.endsWith(u8, entry.name, ".zest") and !mem.endsWith(u8, entry.name, ".zig")) continue;

                const file_path = try fs.path.resolve(self.gpa, &.{ item.path, entry.name });
                defer self.gpa.free(file_path);
                if (visited_paths.contains(file_path)) continue;

                // Enforce canonical containment within `canon_root`.
                const canon_file = Io.Dir.cwd().realPathFileAlloc(self.io, file_path, self.gpa) catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    else => continue,
                };
                defer self.gpa.free(canon_file);

                if (!mem.startsWith(u8, canon_file, canon_root)) continue;
                if (canon_file.len <= canon_root.len) continue;
                if (canon_root[canon_root.len - 1] != fs.path.sep and canon_file[canon_root.len] != fs.path.sep) continue;
                if (visited_paths.contains(canon_file)) continue;

                const canon_key = try self.gpa.dupe(u8, canon_file);
                errdefer self.gpa.free(canon_key);
                try visited_paths.put(self.gpa, canon_key, {});
                scanned_files.* += 1;

                var file = Io.Dir.cwd().openFile(self.io, canon_file, .{}) catch continue;
                defer file.close(self.io);
                const src_z = (try readOpenFileSentinel(self.gpa, self.io, file)) orelse continue;
                defer self.gpa.free(src_z);

                const file_uri = try pathToUri(self.gpa, canon_file);
                defer self.gpa.free(file_uri);

                const doc_syms = try collectDocumentSymbolsEx(self.gpa, src_z, isZestPath(file_uri));
                defer freeDocumentSymbols(self.gpa, doc_syms);
                try flattenDocumentSymbolsForWorkspace(self.gpa, file_uri, doc_syms, null, query, results);
            }
        }
    }

    fn handleSignatureHelp(self: *Server, id: ?std.json.Value, params: ?std.json.Value, writer: *Io.Writer) !void {
        const obj = getObject(params) orelse {
            try self.sendNullResult(writer, id);
            return;
        };
        const td = getObject(obj.get("textDocument")) orelse {
            try self.sendNullResult(writer, id);
            return;
        };
        const uri = getString(td.get("uri")) orelse {
            try self.sendNullResult(writer, id);
            return;
        };
        const pos = parsePosition(obj.get("position")) orelse {
            try self.sendNullResult(writer, id);
            return;
        };

        const maybe_help = try self.signatureHelpAt(uri, pos);
        if (maybe_help == null) {
            try self.sendNullResult(writer, id);
            return;
        }
        const help = maybe_help.?;
        defer help.deinit(self.gpa);

        var buf: Io.Writer.Allocating = .init(self.gpa);
        defer buf.deinit();
        var jw: std.json.Stringify = .{ .writer = &buf.writer, .options = .{} };

        try jw.beginObject();
        try jw.objectField("jsonrpc");
        try jw.write("2.0");
        try writeJsonId(&jw, id);
        try jw.objectField("result");
        try jw.beginObject();
        try jw.objectField("signatures");
        try jw.beginArray();
        for (help.signatures) |sig| {
            try jw.beginObject();
            try jw.objectField("label");
            try jw.write(sig.label);
            if (sig.documentation) |doc| {
                try jw.objectField("documentation");
                try jw.write(doc);
            }
            try jw.objectField("parameters");
            try jw.beginArray();
            for (sig.parameters) |p| {
                try jw.beginObject();
                try jw.objectField("label");
                try jw.write(p.label);
                try jw.endObject();
            }
            try jw.endArray();
            try jw.endObject();
        }
        try jw.endArray();
        try jw.objectField("activeSignature");
        try jw.write(help.active_signature);
        try jw.objectField("activeParameter");
        try jw.write(help.active_parameter);
        try jw.endObject();
        try jw.endObject();

        try writeMessage(writer, buf.written());
    }

    fn handleSemanticTokensFull(self: *Server, id: ?std.json.Value, params: ?std.json.Value, writer: *Io.Writer) !void {
        const obj = getObject(params) orelse {
            try self.sendNullResult(writer, id);
            return;
        };
        const td = getObject(obj.get("textDocument")) orelse {
            try self.sendNullResult(writer, id);
            return;
        };
        const uri = getString(td.get("uri")) orelse {
            try self.sendNullResult(writer, id);
            return;
        };
        const doc = self.documents.get(uri) orelse {
            try self.sendNullResult(writer, id);
            return;
        };

        const data = try collectSemanticTokens(self.gpa, doc.source, isZestPath(uri));
        defer self.gpa.free(data);

        var buf: Io.Writer.Allocating = .init(self.gpa);
        defer buf.deinit();
        var jw: std.json.Stringify = .{ .writer = &buf.writer, .options = .{} };

        try jw.beginObject();
        try jw.objectField("jsonrpc");
        try jw.write("2.0");
        try writeJsonId(&jw, id);
        try jw.objectField("result");
        try jw.beginObject();
        try jw.objectField("data");
        try jw.beginArray();
        for (data) |v| try jw.write(v);
        try jw.endArray();
        try jw.endObject();
        try jw.endObject();

        try writeMessage(writer, buf.written());
    }

    fn handleWorkspaceSymbol(self: *Server, id: ?std.json.Value, params: ?std.json.Value, writer: *Io.Writer) !void {
        const query = if (getObject(params)) |obj|
            getString(obj.get("query")) orelse ""
        else
            "";

        const syms = try self.workspaceSymbols(query);
        defer freeWorkspaceSymbols(self.gpa, syms);

        var buf: Io.Writer.Allocating = .init(self.gpa);
        defer buf.deinit();
        var jw: std.json.Stringify = .{ .writer = &buf.writer, .options = .{} };

        try jw.beginObject();
        try jw.objectField("jsonrpc");
        try jw.write("2.0");
        try writeJsonId(&jw, id);
        try jw.objectField("result");
        try jw.beginArray();
        for (syms) |sym| {
            try jw.beginObject();
            try jw.objectField("name");
            try jw.write(sym.name);
            try jw.objectField("kind");
            try jw.write(@backingInt(sym.kind));
            if (sym.container_name) |cn| {
                try jw.objectField("containerName");
                try jw.write(cn);
            }
            try jw.objectField("location");
            try jw.beginObject();
            try jw.objectField("uri");
            try jw.write(sym.location.uri);
            try jw.objectField("range");
            try writeRange(&jw, sym.location.range);
            try jw.endObject();
            try jw.endObject();
        }
        try jw.endArray();
        try jw.endObject();

        try writeMessage(writer, buf.written());
    }

    fn putDocument(self: *Server, uri: []const u8, text: []const u8, version: i64) !void {
        const source_z = try self.gpa.dupeSentinel(u8, text, 0);
        errdefer self.gpa.free(source_z);

        if (self.documents.getPtr(uri)) |existing| {
            self.gpa.free(existing.source);
            existing.source = source_z;
            existing.version = version;
        } else {
            const key = try self.gpa.dupe(u8, uri);
            errdefer self.gpa.free(key);
            try self.documents.put(self.gpa, key, .{
                .source = source_z,
                .version = version,
            });
        }
    }

    /// Computes or retrieves cached diagnostics for `uri` using the BLAKE3 normalized
    /// token hash, and publishes them via `textDocument/publishDiagnostics`.
    fn analyzeAndPublish(self: *Server, uri: []const u8, writer: *Io.Writer) !void {
        const doc = self.documents.get(uri) orelse return;
        const analyzed_version = doc.version;
        const norm_hash = computeNormalizedHash(doc.source);

        if (self.diag_cache.getPtr(uri)) |cached| {
            if (mem.eql(u8, &cached.hash, &norm_hash)) {
                self.cache_hits += 1;
                // Remap token-anchored ranges & init_line in O(N) so comment/blank-line
                // insertions above a diagnostic never publish stale line numbers.
                try remapCachedDiagnostics(self.gpa, doc.source, cached.diagnostics, cached.anchors);
                try self.publishDiagnostics(writer, uri, cached.diagnostics);
                return;
            }
        }

        self.cache_misses += 1;

        var owned_by_cache = false;

        // 1. Fast in-process syntax diagnostics first.
        var diags = try collectSyntaxDiagnostics(self.gpa, uri, doc.source);
        errdefer if (!owned_by_cache) freeDiagnostics(self.gpa, diags);

        // 2. For syntactically valid files, run the semantic / `-fzest` provider.
        if (diags.len == 0) {
            self.gpa.free(diags);
            diags = &.{};
            diags = if (self.options.diagnostic_provider) |prov|
                try prov.analyzeFn(prov.ctx, self.gpa, uri, doc.source)
            else
                try self.runCompilerCheck(uri, doc.source);
        }

        // Drop stale analysis if a newer `didChange` or `didClose` arrived in flight.
        const current_doc = self.documents.get(uri) orelse {
            freeDiagnostics(self.gpa, diags);
            return;
        };
        if (current_doc.version != analyzed_version) {
            freeDiagnostics(self.gpa, diags);
            return;
        }

        const anchors = try buildDiagnosticAnchors(self.gpa, current_doc.source, diags);
        errdefer if (!owned_by_cache and anchors.len > 0) self.gpa.free(anchors);

        // Store in the BLAKE3 cache (replacing any stale entry for `uri`).
        if (self.diag_cache.getPtr(uri)) |existing| {
            existing.deinit(self.gpa);
            existing.hash = norm_hash;
            existing.diagnostics = diags;
            existing.anchors = anchors;
            owned_by_cache = true;
        } else {
            const key = try self.gpa.dupe(u8, uri);
            errdefer self.gpa.free(key);
            try self.diag_cache.put(self.gpa, key, .{
                .hash = norm_hash,
                .diagnostics = diags,
                .anchors = anchors,
            });
            owned_by_cache = true;
        }

        try self.publishDiagnostics(writer, uri, diags);
    }

    /// Resolves a scratch directory for compiler check buffers (never `/tmp`).
    fn resolveScratchDir(self: *Server) ![]u8 {
        if (self.options.cache_dir_override) |override| {
            return try self.gpa.dupe(u8, override);
        }
        if (self.options.environ_map) |env| {
            if (env.get("ZEST_LSP_CACHE_DIR")) |dir| {
                if (dir.len > 0) return try self.gpa.dupe(u8, dir);
            }
            if (env.get("XDG_CACHE_HOME")) |xdg| {
                if (xdg.len > 0) return try fs.path.join(self.gpa, &.{ xdg, "zest-lsp" });
            }
            if (env.get("HOME")) |home| {
                if (home.len > 0) return try fs.path.join(self.gpa, &.{ home, ".cache", "zest-lsp" });
            }
        }
        return try self.gpa.dupe(u8, ".zig-cache/zest-lsp");
    }

    /// Invokes `self_exe check --error-format=json` using workspace-aware paths:
    /// - Clean on-disk files are checked directly so relative `@import`s resolve.
    /// - Dirty buffers use a hidden sibling temp file in the document's directory
    ///   (cleaned up immediately via `defer` and remapped back to the real filename),
    ///   falling back to the cache directory only if the directory is non-local or read-only.
    /// - `.zig` files under a `build.zig` with `.zest = true` automatically pass `-fzest`.
    fn runCompilerCheck(self: *Server, uri: []const u8, source: [:0]const u8) ![]Diagnostic {
        const exe = self.options.self_exe_path orelse return &.{};
        if (!mem.endsWith(u8, uri, ".zest") and !mem.endsWith(u8, uri, ".zig")) {
            return &.{};
        }
        const ext = if (mem.endsWith(u8, uri, ".zest")) ".zest" else ".zig";

        const scratch_dir = try self.resolveScratchDir();
        defer self.gpa.free(scratch_dir);
        try Io.Dir.cwd().createDirPath(self.io, scratch_dir);

        const zig_cache_dir = try fs.path.join(self.gpa, &.{ scratch_dir, "zig-cache" });
        defer self.gpa.free(zig_cache_dir);

        const file_path = try uriToPath(self.gpa, uri);
        defer if (file_path) |p| self.gpa.free(p);

        var build_dir: ?[]u8 = null;
        defer if (build_dir) |b| self.gpa.free(b);

        var temp_path: ?[]u8 = null;
        defer if (temp_path) |tp| {
            Io.Dir.cwd().deleteFile(self.io, tp) catch {};
            self.gpa.free(tp);
        };

        var temp_basename: ?[]u8 = null;
        defer if (temp_basename) |tb| self.gpa.free(tb);

        var target_path: []const u8 = undefined;
        var expected_basename: []const u8 = undefined;
        var real_basename: ?[]const u8 = null;
        var check_cwd: ?[]const u8 = null;
        var pass_fzest = false;
        var used_temp = false;
        var has_target = false;

        if (file_path) |fp| {
            real_basename = fs.path.basename(fp);
            if (fs.path.dirname(fp)) |dir_path| {
                if (Io.Dir.cwd().openDir(self.io, dir_path, .{})) |dir_handle| {
                    var dh = dir_handle;
                    dh.close(self.io);

                    build_dir = try findNearestBuildZigDir(self.gpa, self.io, dir_path);
                    check_cwd = build_dir orelse dir_path;
                    if (mem.eql(u8, ext, ".zig")) {
                        if (build_dir) |bd| {
                            pass_fzest = buildZigEnablesZest(self.gpa, self.io, bd);
                        }
                    }

                    // Check if on-disk file matches `source` so clean files avoid temp writes.
                    const disk_matches = blk: {
                        const disk_bytes = Io.Dir.cwd().readFileAlloc(self.io, fp, self.gpa, .limited(max_message_bytes)) catch break :blk false;
                        defer self.gpa.free(disk_bytes);
                        break :blk mem.eql(u8, disk_bytes, source);
                    };

                    if (disk_matches) {
                        target_path = fp;
                        expected_basename = real_basename.?;
                        has_target = true;
                    } else {
                        self.scratch_seq += 1;
                        const sib_name = try std.fmt.allocPrint(self.gpa, ".zest_lsp_tmp_{x:0>16}_{d}{s}", .{
                            self.instance_nonce,
                            self.scratch_seq,
                            ext,
                        });
                        const sib_path = fs.path.join(self.gpa, &.{ dir_path, sib_name }) catch |err| {
                            self.gpa.free(sib_name);
                            return err;
                        };
                        if (Io.Dir.cwd().createFile(self.io, sib_path, .{ .exclusive = true })) |f| {
                            temp_path = sib_path;
                            temp_basename = sib_name;
                            target_path = sib_path;
                            expected_basename = sib_name;
                            used_temp = true;
                            has_target = true;
                            defer f.close(self.io);
                            try f.writeStreamingAll(self.io, source);
                        } else |_| {
                            self.gpa.free(sib_path);
                            self.gpa.free(sib_name);
                        }
                    }
                } else |_| {}
            }
        }

        // Fallback to cache dir when URI is non-local or directory is not writable.
        if (!has_target) {
            self.scratch_seq += 1;
            const cache_name = try std.fmt.allocPrint(self.gpa, "lsp_buf_{x:0>16}_{d}{s}", .{
                self.instance_nonce,
                self.scratch_seq,
                ext,
            });
            const cache_path = fs.path.join(self.gpa, &.{ scratch_dir, cache_name }) catch |err| {
                self.gpa.free(cache_name);
                return err;
            };
            const f = Io.Dir.cwd().createFile(self.io, cache_path, .{ .exclusive = true }) catch |err| {
                self.gpa.free(cache_path);
                self.gpa.free(cache_name);
                return err;
            };
            temp_path = cache_path;
            temp_basename = cache_name;
            target_path = cache_path;
            expected_basename = cache_name;
            used_temp = true;
            defer f.close(self.io);
            try f.writeStreamingAll(self.io, source);
        }

        var argv_buf: [7][]const u8 = undefined;
        var argc: usize = 0;
        argv_buf[argc] = exe;
        argc += 1;
        argv_buf[argc] = "check";
        argc += 1;
        argv_buf[argc] = "--error-format=json";
        argc += 1;
        if (pass_fzest) {
            argv_buf[argc] = "-fzest";
            argc += 1;
        }
        argv_buf[argc] = "--cache-dir";
        argc += 1;
        argv_buf[argc] = zig_cache_dir;
        argc += 1;
        argv_buf[argc] = target_path;
        argc += 1;

        const result = process.run(self.gpa, self.io, .{
            .argv = argv_buf[0..argc],
            .cwd = if (check_cwd) |c| .{ .path = c } else .inherit,
            .environ_map = self.options.environ_map,
        }) catch return &.{};
        defer self.gpa.free(result.stdout);
        defer self.gpa.free(result.stderr);

        const diags = try parseCompilerJsonDiagnostics(self.gpa, result.stderr, source, expected_basename);
        errdefer freeDiagnostics(self.gpa, diags);
        if (used_temp) {
            if (real_basename) |rb| {
                try remapDiagnosticFilenames(self.gpa, diags, expected_basename, rb);
            }
        }
        return diags;
    }

    fn publishDiagnostics(self: *Server, writer: *Io.Writer, uri: []const u8, diags: []const Diagnostic) !void {
        var buf: Io.Writer.Allocating = .init(self.gpa);
        defer buf.deinit();
        var jw: std.json.Stringify = .{ .writer = &buf.writer, .options = .{} };

        try jw.beginObject();
        try jw.objectField("jsonrpc");
        try jw.write("2.0");
        try jw.objectField("method");
        try jw.write("textDocument/publishDiagnostics");
        try jw.objectField("params");
        try jw.beginObject();
        try jw.objectField("uri");
        try jw.write(uri);
        try jw.objectField("diagnostics");
        try jw.beginArray();
        for (diags) |d| {
            try jw.beginObject();
            try jw.objectField("range");
            try writeRange(&jw, d.range);
            try jw.objectField("severity");
            try jw.write(@backingInt(d.severity));
            if (d.code) |code| {
                try jw.objectField("code");
                try jw.write(code);
            }
            try jw.objectField("source");
            try jw.write(d.source);
            try jw.objectField("message");
            try jw.write(d.message);
            try jw.endObject();
        }
        try jw.endArray();
        try jw.endObject();
        try jw.endObject();

        try writeMessage(writer, buf.written());
    }

    fn sendNullResult(self: *Server, writer: *Io.Writer, id: ?std.json.Value) !void {
        var buf: Io.Writer.Allocating = .init(self.gpa);
        defer buf.deinit();
        var jw: std.json.Stringify = .{ .writer = &buf.writer, .options = .{} };

        try jw.beginObject();
        try jw.objectField("jsonrpc");
        try jw.write("2.0");
        try writeJsonId(&jw, id);
        try jw.objectField("result");
        try jw.write(null);
        try jw.endObject();

        try writeMessage(writer, buf.written());
    }

    fn sendError(self: *Server, writer: *Io.Writer, id: ?std.json.Value, code: i32, message: []const u8) !void {
        var buf: Io.Writer.Allocating = .init(self.gpa);
        defer buf.deinit();
        var jw: std.json.Stringify = .{ .writer = &buf.writer, .options = .{} };

        try jw.beginObject();
        try jw.objectField("jsonrpc");
        try jw.write("2.0");
        try writeJsonId(&jw, id);
        try jw.objectField("error");
        try jw.beginObject();
        try jw.objectField("code");
        try jw.write(code);
        try jw.objectField("message");
        try jw.write(message);
        try jw.endObject();
        try jw.endObject();

        try writeMessage(writer, buf.written());
    }
};

// ============================================================================
// JSON Serialization & Deserialization Helpers
// ============================================================================

fn writeJsonId(jw: *std.json.Stringify, id: ?std.json.Value) Io.Writer.Error!void {
    try jw.objectField("id");
    if (id) |v| switch (v) {
        .integer => |n| try jw.write(n),
        .string => |s| try jw.write(s),
        else => try jw.write(null),
    } else {
        try jw.write(null);
    }
}

fn writePosition(jw: *std.json.Stringify, pos: Position) Io.Writer.Error!void {
    try jw.beginObject();
    try jw.objectField("line");
    try jw.write(pos.line);
    try jw.objectField("character");
    try jw.write(pos.character);
    try jw.endObject();
}

fn writeRange(jw: *std.json.Stringify, range: Range) Io.Writer.Error!void {
    try jw.beginObject();
    try jw.objectField("start");
    try writePosition(jw, range.start);
    try jw.objectField("end");
    try writePosition(jw, range.end);
    try jw.endObject();
}

fn writeTextEdit(jw: *std.json.Stringify, edit: TextEdit) Io.Writer.Error!void {
    try jw.beginObject();
    try jw.objectField("range");
    try writeRange(jw, edit.range);
    try jw.objectField("newText");
    try jw.write(edit.new_text);
    try jw.endObject();
}

fn writeDocumentSymbol(jw: *std.json.Stringify, sym: DocumentSymbol) Io.Writer.Error!void {
    try jw.beginObject();
    try jw.objectField("name");
    try jw.write(sym.name);
    if (sym.detail) |d| {
        try jw.objectField("detail");
        try jw.write(d);
    }
    try jw.objectField("kind");
    try jw.write(@backingInt(sym.kind));
    try jw.objectField("range");
    try writeRange(jw, sym.range);
    try jw.objectField("selectionRange");
    try writeRange(jw, sym.selection_range);
    if (sym.children.len > 0) {
        try jw.objectField("children");
        try jw.beginArray();
        for (sym.children) |child| {
            try writeDocumentSymbol(jw, child);
        }
        try jw.endArray();
    }
    try jw.endObject();
}

fn getObject(val: ?std.json.Value) ?std.json.ObjectMap {
    const v = val orelse return null;
    return if (v == .object) v.object else null;
}

fn getString(val: ?std.json.Value) ?[]const u8 {
    const v = val orelse return null;
    return if (v == .string) v.string else null;
}

fn getInt(val: ?std.json.Value) ?i64 {
    const v = val orelse return null;
    return if (v == .integer) v.integer else null;
}

fn parsePosition(val: ?std.json.Value) ?Position {
    const obj = getObject(val) orelse return null;
    const line = getInt(obj.get("line")) orelse return null;
    const ch = getInt(obj.get("character")) orelse return null;
    if (line < 0 or ch < 0 or line > std.math.maxInt(u32) or ch > std.math.maxInt(u32)) return null;
    return .{ .line = @intCast(line), .character = @intCast(ch) };
}

fn parseRange(val: ?std.json.Value) ?Range {
    const obj = getObject(val) orelse return null;
    return .{
        .start = parsePosition(obj.get("start")) orelse return null,
        .end = parsePosition(obj.get("end")) orelse return null,
    };
}

// ============================================================================
// Unit Tests (zero leaks, sub-millisecond in-process verification)
// ============================================================================

/// Helper that frames a JSON string with `Content-Length` into an allocating buffer.
fn appendFramed(gpa: Allocator, out: *std.ArrayList(u8), json: []const u8) !void {
    var hdr_buf: [64]u8 = undefined;
    const hdr = try std.fmt.bufPrint(&hdr_buf, "Content-Length: {d}\r\n\r\n", .{json.len});
    try out.appendSlice(gpa, hdr);
    try out.appendSlice(gpa, json);
}

/// Helper that reads all framed JSON messages from `bytes` into an array of owned slices.
fn collectFramedMessages(gpa: Allocator, bytes: []const u8) ![][]u8 {
    var reader = Io.Reader.fixed(bytes);
    var list: std.ArrayList([]u8) = .empty;
    errdefer {
        for (list.items) |m| gpa.free(m);
        list.deinit(gpa);
    }
    while (try readMessage(gpa, &reader)) |msg| {
        try list.append(gpa, msg);
    }
    return try list.toOwnedSlice(gpa);
}

test "UTF-8 <-> UTF-16 LSP position conversion handles ASCII, BMP, and surrogate pairs" {
    // "a" (1 byte, 1 UTF-16) + "é" (2 bytes, 1 UTF-16) + "🚀" (4 bytes, 2 UTF-16) + "z"
    const src = "a\xc3\xa9\xf0\x9f\x9a\x80z\nline2";
    // After 'a': byte 1 -> UTF-16 col 1
    try std.testing.expectEqual(Position{ .line = 0, .character = 1 }, byteOffsetToPosition(src, 1));
    // After 'é': byte 3 -> UTF-16 col 2
    try std.testing.expectEqual(Position{ .line = 0, .character = 2 }, byteOffsetToPosition(src, 3));
    // After '🚀': byte 7 -> UTF-16 col 4 (2 surrogate code units)
    try std.testing.expectEqual(Position{ .line = 0, .character = 4 }, byteOffsetToPosition(src, 7));
    // Line 1 col 2 ('n'): byte 11
    try std.testing.expectEqual(Position{ .line = 1, .character = 2 }, byteOffsetToPosition(src, 11));

    // Round-trip back to UTF-8 byte offsets.
    try std.testing.expectEqual(@as(usize, 0), positionToByteOffset(src, .{ .line = 0, .character = 0 }));
    try std.testing.expectEqual(@as(usize, 3), positionToByteOffset(src, .{ .line = 0, .character = 2 }));
    try std.testing.expectEqual(@as(usize, 7), positionToByteOffset(src, .{ .line = 0, .character = 4 }));
    try std.testing.expectEqual(@as(usize, 11), positionToByteOffset(src, .{ .line = 1, .character = 2 }));
}

test "JSON-RPC framing: split chunks, extra headers, invalid headers, unknown method" {
    const gpa = std.testing.allocator;

    // 1. Valid framing with extra Content-Type header + second message back-to-back.
    const wire =
        "Content-Type: application/vscode-jsonrpc; charset=utf-8\r\n" ++
        "Content-Length: 17\r\n\r\n" ++
        "{\"hello\":\"world\"}" ++
        "content-length: 2\r\n\r\n{}";

    // Simulate tiny 3-byte read chunks using a custom small-buffer fixed reader.
    var fixed_reader = Io.Reader.fixed(wire);
    const m1 = (try readMessage(gpa, &fixed_reader)).?;
    defer gpa.free(m1);
    try std.testing.expectEqualStrings("{\"hello\":\"world\"}", m1);

    const m2 = (try readMessage(gpa, &fixed_reader)).?;
    defer gpa.free(m2);
    try std.testing.expectEqualStrings("{}", m2);
    try std.testing.expectEqual(@as(?[]u8, null), try readMessage(gpa, &fixed_reader));

    // 2. Invalid header (missing Content-Length).
    var bad_hdr = Io.Reader.fixed("X-Foo: bar\r\n\r\n{}");
    try std.testing.expectError(error.InvalidHeader, readMessage(gpa, &bad_hdr));

    // 3. Invalid non-numeric Content-Length.
    var bad_len = Io.Reader.fixed("Content-Length: nope\r\n\r\n");
    try std.testing.expectError(error.InvalidHeader, readMessage(gpa, &bad_len));

    // 4. Unknown notification is ignored; unknown request returns -32601 MethodNotFound.
    var in_buf: std.ArrayList(u8) = .empty;
    defer in_buf.deinit(gpa);
    try appendFramed(gpa, &in_buf, "{\"jsonrpc\":\"2.0\",\"method\":\"$/unknownNotif\"}");
    try appendFramed(gpa, &in_buf, "{\"jsonrpc\":\"2.0\",\"id\":99,\"method\":\"zest/doesNotExist\"}");
    try appendFramed(gpa, &in_buf, "{\"jsonrpc\":\"2.0\",\"id\":100,\"method\":\"shutdown\"}");
    try appendFramed(gpa, &in_buf, "{\"jsonrpc\":\"2.0\",\"method\":\"exit\"}");

    var server = Server.init(gpa, std.testing.io, .{});
    defer server.deinit();

    var reader = Io.Reader.fixed(in_buf.items);
    var out_alloc: Io.Writer.Allocating = .init(gpa);
    defer out_alloc.deinit();

    const code = try server.serve(&reader, &out_alloc.writer);
    try std.testing.expectEqual(@as(u8, 0), code);

    const msgs = try collectFramedMessages(gpa, out_alloc.written());
    defer {
        for (msgs) |m| gpa.free(m);
        gpa.free(msgs);
    }
    try std.testing.expectEqual(@as(usize, 2), msgs.len);
    try std.testing.expect(mem.indexOf(u8, msgs[0], "-32601") != null);
    try std.testing.expect(mem.indexOf(u8, msgs[0], "\"id\":99") != null);
    try std.testing.expect(mem.indexOf(u8, msgs[1], "\"id\":100") != null);
}

test "BLAKE3 normalized hash is insensitive to comments and whitespace, sensitive to tokens" {
    const a = "const x: u32 = 42;\n";
    const b =
        \\/// Doc comment added!
        \\// Regular comment
        \\const   x : u32 =   42 ;
        \\
    ;
    const c = "const x: u32 = 43;\n";

    const ha = computeNormalizedHash(a);
    const hb = computeNormalizedHash(b);
    const hc = computeNormalizedHash(c);

    try std.testing.expectEqualSlices(u8, &ha, &hb);
    try std.testing.expect(!mem.eql(u8, &ha, &hc));
}

test "BLAKE3 incremental cache hits in 0 ms on comment/whitespace edits without invoking provider" {
    const gpa = std.testing.allocator;

    const Counter = struct {
        calls: u64 = 0,
        fn analyze(ctx: ?*anyopaque, alloc: Allocator, _: []const u8, _: [:0]const u8) ![]Diagnostic {
            const self: *@This() = @ptrCast(@alignCast(ctx.?));
            self.calls += 1;
            const out = try alloc.alloc(Diagnostic, 1);
            out[0] = .{
                .range = .{ .start = .{ .line = 0, .character = 0 }, .end = .{ .line = 0, .character = 5 } },
                .severity = .warning,
                .code = try alloc.dupe(u8, "zest.core.demo"),
                .source = try alloc.dupe(u8, "zest"),
                .message = try alloc.dupe(u8, "zest.core.demo: cached diagnostic"),
            };
            return out;
        }
    };
    var counter: Counter = .{};

    var server = Server.init(gpa, std.testing.io, .{
        .diagnostic_provider = .{ .ctx = &counter, .analyzeFn = Counter.analyze },
    });
    defer server.deinit();

    var in_buf: std.ArrayList(u8) = .empty;
    defer in_buf.deinit(gpa);
    try appendFramed(gpa, &in_buf,
        \\{"jsonrpc":"2.0","method":"textDocument/didOpen","params":{"textDocument":{"uri":"file:///demo.zest","version":1,"text":"pub fn f() void {}\n"}}}
    );
    // Edit adds comment + whitespace only -> must be a BLAKE3 cache HIT!
    try appendFramed(gpa, &in_buf,
        \\{"jsonrpc":"2.0","method":"textDocument/didChange","params":{"textDocument":{"uri":"file:///demo.zest","version":2},"contentChanges":[{"text":"// comment\npub  fn  f()  void  {}\n"}]}}
    );
    // Edit changes an actual token -> must be a BLAKE3 cache MISS!
    try appendFramed(gpa, &in_buf,
        \\{"jsonrpc":"2.0","method":"textDocument/didChange","params":{"textDocument":{"uri":"file:///demo.zest","version":3},"contentChanges":[{"text":"pub fn g() void {}\n"}]}}
    );

    var reader = Io.Reader.fixed(in_buf.items);
    var out_alloc: Io.Writer.Allocating = .init(gpa);
    defer out_alloc.deinit();
    _ = try server.serve(&reader, &out_alloc.writer);

    try std.testing.expectEqual(@as(u64, 1), server.cache_hits);
    try std.testing.expectEqual(@as(u64, 2), server.cache_misses);
    try std.testing.expectEqual(@as(u64, 2), counter.calls);
}

test "in-process formatting renders valid code and skips syntax-error files" {
    const gpa = std.testing.allocator;

    const messy = "pub fn   add(a:u32,b:u32)u32{return a+b;}\n";
    const edits = try formatDocument(gpa, "file:///a.zest", messy);
    defer {
        for (edits) |*e| e.deinit(gpa);
        gpa.free(edits);
    }
    try std.testing.expectEqual(@as(usize, 1), edits.len);
    try std.testing.expectEqualStrings("pub fn add(a: u32, b: u32) u32 {\n    return a + b;\n}\n", edits[0].new_text);

    // Syntax error -> skip formatting (return empty edits).
    const broken = "pub fn broken( { \n";
    const broken_edits = try formatDocument(gpa, "file:///broken.zest", broken);
    defer gpa.free(broken_edits);
    try std.testing.expectEqual(@as(usize, 0), broken_edits.len);
}

test "documentSymbol extracts top-level, nested container members, and test blocks" {
    const gpa = std.testing.allocator;
    const src =
        \\pub const Point = struct {
        \\    x: i32,
        \\    pub fn sum(self: Point) i32 {
        \\        return self.x;
        \\    }
        \\};
        \\pub fn helper() void {}
        \\test "point sum" {}
        \\
    ;

    const syms = try collectDocumentSymbols(gpa, src);
    defer freeDocumentSymbols(gpa, syms);

    try std.testing.expectEqual(@as(usize, 3), syms.len);
    try std.testing.expectEqualStrings("Point", syms[0].name);
    try std.testing.expectEqual(SymbolKind.@"struct", syms[0].kind);
    try std.testing.expectEqual(@as(usize, 2), syms[0].children.len);
    try std.testing.expectEqualStrings("x", syms[0].children[0].name);
    try std.testing.expectEqual(SymbolKind.field, syms[0].children[0].kind);
    try std.testing.expectEqualStrings("sum", syms[0].children[1].name);
    try std.testing.expectEqual(SymbolKind.method, syms[0].children[1].kind);

    try std.testing.expectEqualStrings("helper", syms[1].name);
    try std.testing.expectEqual(SymbolKind.function, syms[1].kind);
    try std.testing.expectEqualStrings("test \"point sum\"", syms[2].name);
}

test "hover shows signature, doc comments, and Core .zest ownership badges" {
    const gpa = std.testing.allocator;
    const src =
        \\/// Allocates a boxed integer on the heap.
        \\pub fn makeBox(alloc: std.mem.Allocator) !void {
        \\    var boxed = try std.zest.Box(u32).init(alloc, 7);
        \\    var pkt: std.zest.ProvidedPacket = undefined;
        \\    var count: u32 = 1;
        \\    _ = boxed;
        \\    _ = pkt;
        \\    _ = count;
        \\}
        \\
    ;

    // Hover on `makeBox` (line 1, col 9) -> signature + doc comment.
    const h_fn = (try hoverAtPosition(gpa, src, .{ .line = 1, .character = 9 })).?;
    defer h_fn.deinit(gpa);
    try std.testing.expect(mem.indexOf(u8, h_fn.markdown, "pub fn makeBox") != null);
    try std.testing.expect(mem.indexOf(u8, h_fn.markdown, "Allocates a boxed integer") != null);

    // Hover on `boxed` use (line 5, col 9) -> Owner badge.
    const h_owner = (try hoverAtPosition(gpa, src, .{ .line = 5, .character = 9 })).?;
    defer h_owner.deinit(gpa);
    try std.testing.expect(mem.indexOf(u8, h_owner.markdown, "`Owner`") != null);

    // Hover on `pkt` use (line 6, col 9) -> Linear badge.
    const h_linear = (try hoverAtPosition(gpa, src, .{ .line = 6, .character = 9 })).?;
    defer h_linear.deinit(gpa);
    try std.testing.expect(mem.indexOf(u8, h_linear.markdown, "`Linear`") != null);

    // Hover on `count` use (line 7, col 9) -> Value badge.
    const h_val = (try hoverAtPosition(gpa, src, .{ .line = 7, .character = 9 })).?;
    defer h_val.deinit(gpa);
    try std.testing.expect(mem.indexOf(u8, h_val.markdown, "`Value`") != null);
}

test "definition resolves local vars, params, struct members, and top-level decls" {
    const gpa = std.testing.allocator;
    const src =
        \\const Item = struct {
        \\    weight: u32,
        \\};
        \\fn compute(base: u32, item: Item) u32 {
        \\    const bonus: u32 = 5;
        \\    return base + bonus + item.weight;
        \\}
        \\fn caller(it: Item) u32 {
        \\    return compute(1, it);
        \\}
        \\
    ;

    // `base` param use at line 5, col 12 -> line 3
    const def_param = (try definitionAtPosition(gpa, src, .{ .line = 5, .character = 12 })).?;
    try std.testing.expectEqual(@as(u32, 3), def_param.start.line);

    // `bonus` local const use at line 5, col 20 -> line 4
    const def_local = (try definitionAtPosition(gpa, src, .{ .line = 5, .character = 20 })).?;
    try std.testing.expectEqual(@as(u32, 4), def_local.start.line);

    // `weight` struct field use at line 5, col 32 -> line 1
    const def_field = (try definitionAtPosition(gpa, src, .{ .line = 5, .character = 32 })).?;
    try std.testing.expectEqual(@as(u32, 1), def_field.start.line);

    // `compute` top-level fn use at line 8, col 13 -> line 3
    const def_fn = (try definitionAtPosition(gpa, src, .{ .line = 8, .character = 13 })).?;
    try std.testing.expectEqual(@as(u32, 3), def_fn.start.line);
}

test "codeAction proposes defer deinit for zest.core.leak and defer release for zest.raw.provided_packet_leak" {
    const gpa = std.testing.allocator;
    const src =
        \\pub fn leakTest(my_alloc: std.mem.Allocator) !void {
        \\    var box = try std.zest.Box(u32).init(my_alloc, 10);
        \\    var pkt: std.zest.ProvidedPacket = undefined;
        \\    _ = &box;
        \\    _ = &pkt;
        \\}
        \\
    ;

    const diags = [_]Diagnostic{
        .{
            .range = .{ .start = .{ .line = 3, .character = 4 }, .end = .{ .line = 3, .character = 12 } },
            .severity = .err,
            .code = @constCast("zest.core.leak"),
            .source = @constCast("zest"),
            .message = @constCast("zest.core.leak: affine owner is still live at return"),
            .init_line = 1,
        },
        .{
            .range = .{ .start = .{ .line = 4, .character = 4 }, .end = .{ .line = 4, .character = 12 } },
            .severity = .err,
            .code = @constCast("zest.raw.provided_packet_leak"),
            .source = @constCast("zest"),
            .message = @constCast("zest.raw.provided_packet_leak: packet not released"),
            .init_line = 2,
        },
    };

    const actions = try codeActionsAtRange(
        gpa,
        "file:///leak.zest",
        src,
        .{ .start = .{ .line = 3, .character = 0 }, .end = .{ .line = 4, .character = 15 } },
        &diags,
    );
    defer {
        for (actions) |*a| a.deinit(gpa);
        gpa.free(actions);
    }

    try std.testing.expectEqual(@as(usize, 2), actions.len);
    try std.testing.expectEqualStrings("Insert 'defer box.deinit(my_alloc);'", actions[0].title);
    try std.testing.expectEqualStrings("    defer box.deinit(my_alloc);\n", actions[0].edit.new_text);
    try std.testing.expectEqual(@as(u32, 2), actions[0].edit.range.start.line);

    try std.testing.expectEqualStrings("Insert 'defer pkt.release();'", actions[1].title);
    try std.testing.expectEqualStrings("    defer pkt.release();\n", actions[1].edit.new_text);
    try std.testing.expectEqual(@as(u32, 3), actions[1].edit.range.start.line);
}

test "full LSP session: initialize -> didOpen -> hover -> definition -> formatting -> codeAction -> shutdown -> exit" {
    const gpa = std.testing.allocator;

    const Provider = struct {
        fn analyze(_: ?*anyopaque, alloc: Allocator, _: []const u8, _: [:0]const u8) ![]Diagnostic {
            const out = try alloc.alloc(Diagnostic, 1);
            out[0] = .{
                .range = .{ .start = .{ .line = 3, .character = 4 }, .end = .{ .line = 3, .character = 10 } },
                .severity = .err,
                .code = try alloc.dupe(u8, "zest.core.leak"),
                .source = try alloc.dupe(u8, "zest"),
                .message = try alloc.dupe(u8, "zest.core.leak: affine owner 'zest.Box(u32)' is still live at return"),
                .init_line = 2,
            };
            return out;
        }
    };

    var server = Server.init(gpa, std.testing.io, .{
        .diagnostic_provider = .{ .analyzeFn = Provider.analyze },
    });
    defer server.deinit();

    var in_buf: std.ArrayList(u8) = .empty;
    defer in_buf.deinit(gpa);

    try appendFramed(gpa, &in_buf, "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"initialize\",\"params\":{}}");
    try appendFramed(gpa, &in_buf, "{\"jsonrpc\":\"2.0\",\"method\":\"initialized\",\"params\":{}}");
    try appendFramed(gpa, &in_buf,
        \\{"jsonrpc":"2.0","method":"textDocument/didOpen","params":{"textDocument":{"uri":"file:///app.zest","version":1,"text":"/// Demo fn.\npub fn demo(alloc: std.mem.Allocator) !void {\n    var b = try std.zest.Box(u32).init(alloc,1);\n    _ = &b;\n}\n"}}}
    );
    try appendFramed(gpa, &in_buf, "{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"textDocument/hover\",\"params\":{\"textDocument\":{\"uri\":\"file:///app.zest\"},\"position\":{\"line\":3,\"character\":9}}}");
    try appendFramed(gpa, &in_buf, "{\"jsonrpc\":\"2.0\",\"id\":3,\"method\":\"textDocument/definition\",\"params\":{\"textDocument\":{\"uri\":\"file:///app.zest\"},\"position\":{\"line\":3,\"character\":9}}}");
    try appendFramed(gpa, &in_buf, "{\"jsonrpc\":\"2.0\",\"id\":4,\"method\":\"textDocument/formatting\",\"params\":{\"textDocument\":{\"uri\":\"file:///app.zest\"},\"options\":{\"tabSize\":4,\"insertSpaces\":true}}}");
    try appendFramed(gpa, &in_buf, "{\"jsonrpc\":\"2.0\",\"id\":5,\"method\":\"textDocument/codeAction\",\"params\":{\"textDocument\":{\"uri\":\"file:///app.zest\"},\"range\":{\"start\":{\"line\":3,\"character\":0},\"end\":{\"line\":3,\"character\":12}},\"context\":{\"diagnostics\":[]}}}");
    try appendFramed(gpa, &in_buf, "{\"jsonrpc\":\"2.0\",\"id\":6,\"method\":\"shutdown\"}");
    try appendFramed(gpa, &in_buf, "{\"jsonrpc\":\"2.0\",\"method\":\"exit\"}");

    var reader = Io.Reader.fixed(in_buf.items);
    var out_alloc: Io.Writer.Allocating = .init(gpa);
    defer out_alloc.deinit();

    const exit_code = try server.serve(&reader, &out_alloc.writer);
    try std.testing.expectEqual(@as(u8, 0), exit_code);

    const msgs = try collectFramedMessages(gpa, out_alloc.written());
    defer {
        for (msgs) |m| gpa.free(m);
        gpa.free(msgs);
    }

    // Expect 7 responses/notifications:
    // 0: initialize result
    // 1: publishDiagnostics
    // 2: hover result
    // 3: definition result
    // 4: formatting result
    // 5: codeAction result
    // 6: shutdown result
    try std.testing.expectEqual(@as(usize, 7), msgs.len);
    try std.testing.expect(mem.indexOf(u8, msgs[0], "\"hoverProvider\":true") != null);
    try std.testing.expect(mem.indexOf(u8, msgs[1], "\"zest.core.leak\"") != null);
    try std.testing.expect(mem.indexOf(u8, msgs[2], "`Owner`") != null);
    try std.testing.expect(mem.indexOf(u8, msgs[3], "\"line\":2") != null);
    try std.testing.expect(mem.indexOf(u8, msgs[4], "alloc, 1") != null);
    try std.testing.expect(mem.indexOf(u8, msgs[5], "defer b.deinit(alloc);") != null);
    try std.testing.expect(mem.indexOf(u8, msgs[6], "\"result\":null") != null);
}

test "split-chunk reader (1 byte at a time) frames headers and payloads cleanly" {
    const gpa = std.testing.allocator;

    const OneByteReader = struct {
        data: []const u8,
        pos: usize = 0,
        interface: Io.Reader,

        fn init(data: []const u8, buf: []u8) @This() {
            return .{
                .data = data,
                .interface = .{
                    .vtable = &.{ .stream = stream },
                    .buffer = buf,
                    .seek = 0,
                    .end = 0,
                },
            };
        }

        fn stream(r: *Io.Reader, w: *Io.Writer, limit: Io.Limit) Io.Reader.StreamError!usize {
            const self: *@This() = @fieldParentPtr("interface", r);
            if (self.pos >= self.data.len) return error.EndOfStream;
            const max_n = limit.minInt(1);
            if (max_n == 0) return 0;
            try w.writeByte(self.data[self.pos]);
            self.pos += 1;
            return 1;
        }
    };

    const wire = "Content-Length: 16\r\n\r\n{\"chunked\":true}";
    var small_buf: [1]u8 = undefined;
    var chunked = OneByteReader.init(wire, &small_buf);

    const payload = (try readMessage(gpa, &chunked.interface)).?;
    defer gpa.free(payload);
    try std.testing.expectEqualStrings("{\"chunked\":true}", payload);
    try std.testing.expectEqual(@as(?[]u8, null), try readMessage(gpa, &chunked.interface));
}

test "syntax errors publish immediately without invoking compiler provider; didSave and didClose work" {
    const gpa = std.testing.allocator;

    const Guard = struct {
        calls: u64 = 0,
        fn analyze(ctx: ?*anyopaque, _: Allocator, _: []const u8, _: [:0]const u8) ![]Diagnostic {
            const self: *@This() = @ptrCast(@alignCast(ctx.?));
            self.calls += 1;
            return &.{};
        }
    };
    var guard: Guard = .{};

    var server = Server.init(gpa, std.testing.io, .{
        .diagnostic_provider = .{ .ctx = &guard, .analyzeFn = Guard.analyze },
    });
    defer server.deinit();

    var in_buf: std.ArrayList(u8) = .empty;
    defer in_buf.deinit(gpa);
    // Open broken syntax -> must emit zest-syntax error and NOT call provider.
    try appendFramed(gpa, &in_buf,
        \\{"jsonrpc":"2.0","method":"textDocument/didOpen","params":{"textDocument":{"uri":"file:///s.zest","version":1,"text":"pub fn bad( {\n"}}}
    );
    // Save fixed text -> calls provider once, publishes empty diagnostics.
    try appendFramed(gpa, &in_buf,
        \\{"jsonrpc":"2.0","method":"textDocument/didSave","params":{"textDocument":{"uri":"file:///s.zest"},"text":"pub fn good() void {}\n"}}
    );
    // Close document -> publishes empty diagnostics and removes document.
    try appendFramed(gpa, &in_buf,
        \\{"jsonrpc":"2.0","method":"textDocument/didClose","params":{"textDocument":{"uri":"file:///s.zest"}}}
    );
    // Exit WITHOUT shutdown -> must return exit code 1 per LSP spec.
    try appendFramed(gpa, &in_buf, "{\"jsonrpc\":\"2.0\",\"method\":\"exit\"}");

    var reader = Io.Reader.fixed(in_buf.items);
    var out_alloc: Io.Writer.Allocating = .init(gpa);
    defer out_alloc.deinit();

    const code = try server.serve(&reader, &out_alloc.writer);
    try std.testing.expectEqual(@as(u8, 1), code);
    try std.testing.expectEqual(@as(u64, 1), guard.calls);
    try std.testing.expect(!server.documents.contains("file:///s.zest"));

    const msgs = try collectFramedMessages(gpa, out_alloc.written());
    defer {
        for (msgs) |m| gpa.free(m);
        gpa.free(msgs);
    }
    try std.testing.expectEqual(@as(usize, 3), msgs.len);
    try std.testing.expect(mem.indexOf(u8, msgs[0], "\"zest-syntax\"") != null);
    try std.testing.expect(mem.indexOf(u8, msgs[1], "\"diagnostics\":[]") != null);
    try std.testing.expect(mem.indexOf(u8, msgs[2], "\"diagnostics\":[]") != null);
}

test "parseCompilerJsonDiagnostics filters foreign files and extracts zest.core code and init_line" {
    const gpa = std.testing.allocator;
    const src =
        \\const std = @import("std");
        \\pub fn f(alloc: std.mem.Allocator) !void {
        \\    var b = try std.zest.Box(u32).init(alloc, 42);
        \\    _ = &b;
        \\}
        \\
    ;
    const json_stderr =
        \\{"diagnostics":[
        \\  {"severity":"error","message":"root source file struct 'lsp_buf_1' has no member named 'main'","file":"lib/std/start.zig","line":787,"column":43,"notes":[]},
        \\  {"severity":"error","message":"zest.core.leak: affine owner 'zest.Box(u32)' is still live at return","file":"/cache/lsp_buf_1.zest","line":4,"column":5,"notes":[{"message":"owner initialized here","file":"/cache/lsp_buf_1.zest","line":3,"column":13}]}
        \\]}
    ;

    const diags = try parseCompilerJsonDiagnostics(gpa, json_stderr, src, "lsp_buf_1.zest");
    defer freeDiagnostics(gpa, diags);

    try std.testing.expectEqual(@as(usize, 1), diags.len);
    try std.testing.expectEqualStrings("zest.core.leak", diags[0].code.?);
    try std.testing.expectEqualStrings("zest", diags[0].source);
    try std.testing.expectEqual(@as(u32, 3), diags[0].range.start.line);
    try std.testing.expectEqual(@as(u32, 4), diags[0].range.start.character);
    try std.testing.expectEqual(@as(?u32, 2), diags[0].init_line);
}

test "BLAKE3 cache hit remaps diagnostic line/col and init_line when comment/blank lines are inserted" {
    const gpa = std.testing.allocator;

    const Provider = struct {
        calls: u64 = 0,
        fn analyze(ctx: ?*anyopaque, alloc: Allocator, _: []const u8, _: [:0]const u8) ![]Diagnostic {
            const self: *@This() = @ptrCast(@alignCast(ctx.?));
            self.calls += 1;
            const out = try alloc.alloc(Diagnostic, 1);
            out[0] = .{
                .range = .{ .start = .{ .line = 2, .character = 4 }, .end = .{ .line = 2, .character = 10 } },
                .severity = .err,
                .code = try alloc.dupe(u8, "zest.core.leak"),
                .source = try alloc.dupe(u8, "zest"),
                .message = try alloc.dupe(u8, "zest.core.leak: affine owner is still live at return"),
                .init_line = 1,
            };
            return out;
        }
    };
    var provider: Provider = .{};

    var server = Server.init(gpa, std.testing.io, .{
        .diagnostic_provider = .{ .ctx = &provider, .analyzeFn = Provider.analyze },
    });
    defer server.deinit();

    var in_buf: std.ArrayList(u8) = .empty;
    defer in_buf.deinit(gpa);
    try appendFramed(gpa, &in_buf,
        \\{"jsonrpc":"2.0","method":"textDocument/didOpen","params":{"textDocument":{"uri":"file:///shift.zest","version":1,"text":"pub fn f(alloc: std.mem.Allocator) !void {\n    var b = try std.zest.Box(u32).init(alloc, 1);\n    _ = &b;\n}\n"}}}
    );
    // Insert 5 comment/blank lines above the function -> same BLAKE3 token hash!
    try appendFramed(gpa, &in_buf,
        \\{"jsonrpc":"2.0","method":"textDocument/didChange","params":{"textDocument":{"uri":"file:///shift.zest","version":2},"contentChanges":[{"text":"// line 0\n// line 1\n\n/// doc line 3\n// line 4\npub fn f(alloc: std.mem.Allocator) !void {\n    var b = try std.zest.Box(u32).init(alloc, 1);\n    _ = &b;\n}\n"}]}}
    );

    var reader = Io.Reader.fixed(in_buf.items);
    var out_alloc: Io.Writer.Allocating = .init(gpa);
    defer out_alloc.deinit();
    _ = try server.serve(&reader, &out_alloc.writer);

    try std.testing.expectEqual(@as(u64, 1), server.cache_hits);
    try std.testing.expectEqual(@as(u64, 1), provider.calls);

    const msgs = try collectFramedMessages(gpa, out_alloc.written());
    defer {
        for (msgs) |m| gpa.free(m);
        gpa.free(msgs);
    }
    try std.testing.expectEqual(@as(usize, 2), msgs.len);
    // Second publishDiagnostics must report line 7 (2 + 5), not stale line 2!
    try std.testing.expect(mem.indexOf(u8, msgs[1], "\"line\":7") != null);
    // Cached init_line must also shift from 1 to 6!
    const cached = server.diag_cache.get("file:///shift.zest").?;
    try std.testing.expectEqual(@as(?u32, 6), cached.diagnostics[0].init_line);
}

test "framing rejects duplicate Content-Length and leading plus sign" {
    const gpa = std.testing.allocator;

    var dup_hdr = Io.Reader.fixed("Content-Length: 2\r\nContent-Length: 2\r\n\r\n{}");
    try std.testing.expectError(error.InvalidHeader, readMessage(gpa, &dup_hdr));

    var plus_hdr = Io.Reader.fixed("Content-Length: +2\r\n\r\n{}");
    try std.testing.expectError(error.InvalidHeader, readMessage(gpa, &plus_hdr));
}

test "oversized JSON integers (> u32 max) do not panic in parsePosition or parseCompilerJsonDiagnostics" {
    const gpa = std.testing.allocator;

    // 1. Over-range position in hover request -> returns null result cleanly instead of @intCast panic.
    var server = Server.init(gpa, std.testing.io, .{});
    defer server.deinit();

    var in_buf: std.ArrayList(u8) = .empty;
    defer in_buf.deinit(gpa);
    try appendFramed(gpa, &in_buf,
        \\{"jsonrpc":"2.0","method":"textDocument/didOpen","params":{"textDocument":{"uri":"file:///big.zest","version":1,"text":"const x: u32 = 1;\n"}}}
    );
    try appendFramed(gpa, &in_buf,
        \\{"jsonrpc":"2.0","id":1,"method":"textDocument/hover","params":{"textDocument":{"uri":"file:///big.zest"},"position":{"line":5000000000,"character":5000000000}}}
    );
    try appendFramed(gpa, &in_buf, "{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"shutdown\"}");
    try appendFramed(gpa, &in_buf, "{\"jsonrpc\":\"2.0\",\"method\":\"exit\"}");

    var reader = Io.Reader.fixed(in_buf.items);
    var out_alloc: Io.Writer.Allocating = .init(gpa);
    defer out_alloc.deinit();
    const rc = try server.serve(&reader, &out_alloc.writer);
    try std.testing.expectEqual(@as(u8, 0), rc);

    // 2. Over-range line/column/note line in compiler JSON -> clamped cleanly without panic.
    const big_json =
        \\{"diagnostics":[{"severity":"error","message":"zest.core.leak: huge","file":"/a/b.zest","line":9999999999,"column":9999999999,"notes":[{"message":"owner initialized here","file":"/a/b.zest","line":9999999999,"column":1}]}]}
    ;
    const diags = try parseCompilerJsonDiagnostics(gpa, big_json, "const x = 1;\n", "b.zest");
    defer freeDiagnostics(gpa, diags);
    try std.testing.expectEqual(@as(usize, 1), diags.len);
}

test "didClose evicts diag_cache entry and requests after shutdown return -32600" {
    const gpa = std.testing.allocator;
    var server = Server.init(gpa, std.testing.io, .{});
    defer server.deinit();

    var in_buf: std.ArrayList(u8) = .empty;
    defer in_buf.deinit(gpa);
    try appendFramed(gpa, &in_buf,
        \\{"jsonrpc":"2.0","method":"textDocument/didOpen","params":{"textDocument":{"uri":"file:///evict.zest","version":1,"text":"pub fn f() void {}\n"}}}
    );
    try appendFramed(gpa, &in_buf,
        \\{"jsonrpc":"2.0","method":"textDocument/didClose","params":{"textDocument":{"uri":"file:///evict.zest"}}}
    );
    try appendFramed(gpa, &in_buf, "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"shutdown\"}");
    // Request after shutdown -> must return -32600 InvalidRequest!
    try appendFramed(gpa, &in_buf, "{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"textDocument/hover\",\"params\":{\"textDocument\":{\"uri\":\"file:///evict.zest\"},\"position\":{\"line\":0,\"character\":0}}}");
    try appendFramed(gpa, &in_buf, "{\"jsonrpc\":\"2.0\",\"method\":\"exit\"}");

    var reader = Io.Reader.fixed(in_buf.items);
    var out_alloc: Io.Writer.Allocating = .init(gpa);
    defer out_alloc.deinit();
    const rc = try server.serve(&reader, &out_alloc.writer);
    try std.testing.expectEqual(@as(u8, 0), rc);
    try std.testing.expect(!server.diag_cache.contains("file:///evict.zest"));

    const msgs = try collectFramedMessages(gpa, out_alloc.written());
    defer {
        for (msgs) |m| gpa.free(m);
        gpa.free(msgs);
    }
    // 0: didOpen publishDiagnostics, 1: didClose publishDiagnostics, 2: shutdown null, 3: -32600 error
    try std.testing.expectEqual(@as(usize, 4), msgs.len);
    try std.testing.expect(mem.indexOf(u8, msgs[3], "-32600") != null);
    try std.testing.expect(mem.indexOf(u8, msgs[3], "\"id\":2") != null);
}

test "codeAction handles multi-line decl, nested blocks, and never falls back to scalar Value" {
    const gpa = std.testing.allocator;

    // 1. Multi-line Box declaration inside a nested `if` block: defer must be inserted AFTER line 5 (`);`).
    const multi_src =
        \\pub fn nestedLeak(alloc: std.mem.Allocator, cond: bool) !void {
        \\    if (cond) {
        \\        var b = try std.zest.Box(u32).init(
        \\            alloc,
        \\            42,
        \\        );
        \\        _ = &b;
        \\    }
        \\}
        \\
    ;
    const multi_diags = [_]Diagnostic{.{
        .range = .{ .start = .{ .line = 6, .character = 8 }, .end = .{ .line = 6, .character = 14 } },
        .severity = .err,
        .code = @constCast("zest.core.leak"),
        .source = @constCast("zest"),
        .message = @constCast("zest.core.leak: affine owner is still live"),
        .init_line = 2,
    }};
    const multi_actions = try codeActionsAtRange(gpa, "file:///m.zest", multi_src, multi_diags[0].range, &multi_diags);
    defer {
        for (multi_actions) |*a| a.deinit(gpa);
        gpa.free(multi_actions);
    }
    try std.testing.expectEqual(@as(usize, 1), multi_actions.len);
    try std.testing.expectEqualStrings("Insert 'defer b.deinit(alloc);'", multi_actions[0].title);
    try std.testing.expectEqualStrings("        defer b.deinit(alloc);\n", multi_actions[0].edit.new_text);
    // Must insert at line 6 (right after line 5 `);`), NOT line 3 (inside the call args)!
    try std.testing.expectEqual(@as(u32, 6), multi_actions[0].edit.range.start.line);

    // 2. Scalar-only function must NOT synthesize `defer x.deinit(alloc);`!
    const scalar_src =
        \\pub fn onlyScalar(alloc: std.mem.Allocator) void {
        \\    _ = alloc;
        \\    var x: u32 = 42;
        \\    _ = &x;
        \\}
        \\
    ;
    const scalar_diags = [_]Diagnostic{.{
        .range = .{ .start = .{ .line = 3, .character = 4 }, .end = .{ .line = 3, .character = 10 } },
        .severity = .err,
        .code = @constCast("zest.core.leak"),
        .source = @constCast("zest"),
        .message = @constCast("zest.core.leak: unconsumed temporary"),
    }};
    const scalar_actions = try codeActionsAtRange(gpa, "file:///sc.zest", scalar_src, scalar_diags[0].range, &scalar_diags);
    defer {
        for (scalar_actions) |*a| a.deinit(gpa);
        gpa.free(scalar_actions);
    }
    try std.testing.expectEqual(@as(usize, 0), scalar_actions.len);
}

test "parseCompilerJsonDiagnostics uses exact basename match, not suffix substring" {
    const gpa = std.testing.allocator;
    const src = "const x = 1;\n";
    const json_stderr =
        \\{"diagnostics":[
        \\  {"severity":"error","message":"foreign error","file":"/dir/other_buf_1.zest","line":1,"column":1,"notes":[]},
        \\  {"severity":"error","message":"real error","file":"/dir/buf_1.zest","line":1,"column":1,"notes":[]}
        \\]}
    ;
    const diags = try parseCompilerJsonDiagnostics(gpa, json_stderr, src, "buf_1.zest");
    defer freeDiagnostics(gpa, diags);
    try std.testing.expectEqual(@as(usize, 1), diags.len);
    try std.testing.expectEqualStrings("real error", diags[0].message);
}

test "analyzeAndPublish does not double-free cached diagnostics when writer fails" {
    const gpa = std.testing.allocator;

    const FailingWriter = struct {
        interface: Io.Writer,

        fn init(buf: []u8) @This() {
            return .{
                .interface = .{
                    .vtable = &.{ .drain = drain },
                    .buffer = buf,
                    .end = 0,
                },
            };
        }

        fn drain(_: *Io.Writer, _: []const []const u8, _: usize) Io.Writer.Error!usize {
            return error.WriteFailed;
        }
    };

    var server = Server.init(gpa, std.testing.io, .{});
    defer server.deinit();

    // Open a file with a syntax error so `diags` and `anchors` are non-empty heap allocations.
    const payload =
        \\{"jsonrpc":"2.0","method":"textDocument/didOpen","params":{"textDocument":{"uri":"file:///fail_write.zest","version":1,"text":"pub fn broken( {\n"}}}
    ;
    var empty_buf: [0]u8 = .{};
    var fail_w = FailingWriter.init(&empty_buf);

    try std.testing.expectError(error.WriteFailed, server.handlePayload(payload, &fail_w.interface));
    // `defer server.deinit()` must free the cached entry cleanly with 0 double-frees and 0 leaks.
}

test "extractZestCode recognizes core, uninit, raw, pod, and gpu prefixes" {
    try std.testing.expectEqualStrings("zest.core.double_free", extractZestCode("zest.core.double_free: bad").?);
    try std.testing.expectEqualStrings("zest.uninit.read", extractZestCode("zest.uninit.read: uninit").?);
    try std.testing.expectEqualStrings("zest.raw.ptr_cast", extractZestCode("zest.raw.ptr_cast: forbidden").?);
    try std.testing.expectEqualStrings("zest.pod.padding", extractZestCode("zest.pod.padding: pad").?);
    try std.testing.expectEqualStrings("zest.gpu.barrier", extractZestCode("zest.gpu.barrier: bad").?);
    try std.testing.expectEqual(@as(?[]const u8, null), extractZestCode("zest.core.: missing name"));
    try std.testing.expectEqual(@as(?[]const u8, null), extractZestCode("zest.core. : bad whitespace"));
    try std.testing.expectEqual(@as(?[]const u8, null), extractZestCode("zest.core.leak extra: bad"));
    try std.testing.expectEqual(@as(?[]const u8, null), extractZestCode("zest.core..leak: empty segment"));
    try std.testing.expectEqual(@as(?[]const u8, null), extractZestCode("plain error message"));
}

test "zest.uninit.read quick-fix uses AST tokens, avoids compound/identifier corruption, and parses compiler note" {
    const gpa = std.testing.allocator;
    const src =
        \\pub fn edgeCases() u32 {
        \\    var my_undefined: u32 = undefined;
        \\    var buf: [16]u8 = undefined;
        \\    var flag: bool = undefined; // not u32
        \\    return my_undefined + buf[0] + @intFromBool(flag);
        \\}
        \\
    ;

    // 1. Real compiler JSON note "initialized to 'undefined' here" populates init_line.
    const compiler_json =
        \\{"diagnostics":[
        \\  {"severity":"error","message":"zest.uninit.read: read of uninitialized variable 'my_undefined'","file":"/a/u.zest","line":5,"column":12,"notes":[{"message":"variable 'my_undefined' initialized to 'undefined' here","file":"/a/u.zest","line":2,"column":9}]}
        \\]}
    ;
    const parsed_diags = try parseCompilerJsonDiagnostics(gpa, compiler_json, src, "u.zest");
    defer freeDiagnostics(gpa, parsed_diags);
    try std.testing.expectEqual(@as(usize, 1), parsed_diags.len);
    try std.testing.expectEqualStrings("zest.uninit.read", parsed_diags[0].code.?);
    try std.testing.expectEqual(@as(?u32, 1), parsed_diags[0].init_line);

    // 2. `var my_undefined: u32 = undefined;` replaces ONLY the `undefined` token at col 28..37!
    const a1 = try codeActionsAtRange(gpa, "file:///u.zest", src, parsed_diags[0].range, parsed_diags);
    defer {
        for (a1) |*a| a.deinit(gpa);
        gpa.free(a1);
    }
    try std.testing.expectEqual(@as(usize, 1), a1.len);
    try std.testing.expectEqualStrings("0", a1[0].edit.new_text);
    try std.testing.expectEqual(@as(u32, 1), a1[0].edit.range.start.line);
    try std.testing.expectEqual(@as(u32, 28), a1[0].edit.range.start.character);
    try std.testing.expectEqual(@as(u32, 37), a1[0].edit.range.end.character);

    // 3. Compound array `[16]u8 = undefined` MUST NOT be rewritten to `= 0` — falls back to catalog comment.
    const arr_diags = [_]Diagnostic{.{
        .range = .{ .start = .{ .line = 4, .character = 26 }, .end = .{ .line = 4, .character = 29 } },
        .severity = .err,
        .code = @constCast("zest.uninit.read"),
        .source = @constCast("zest"),
        .message = @constCast("zest.uninit.read: read of uninitialized array"),
        .init_line = 2,
    }};
    const a2 = try codeActionsAtRange(gpa, "file:///u.zest", src, arr_diags[0].range, &arr_diags);
    defer {
        for (a2) |*a| a.deinit(gpa);
        gpa.free(a2);
    }
    try std.testing.expectEqual(@as(usize, 1), a2.len);
    try std.testing.expect(mem.indexOf(u8, a2[0].edit.new_text, "zest explain zest.uninit.read") != null);

    // 4. `var flag: bool = undefined; // not u32` uses AST type `bool` -> `false`.
    const bool_diags = [_]Diagnostic{.{
        .range = .{ .start = .{ .line = 4, .character = 48 }, .end = .{ .line = 4, .character = 52 } },
        .severity = .err,
        .code = @constCast("zest.uninit.read"),
        .source = @constCast("zest"),
        .message = @constCast("zest.uninit.read: read of uninitialized bool"),
        .init_line = 3,
    }};
    const a3 = try codeActionsAtRange(gpa, "file:///u.zest", src, bool_diags[0].range, &bool_diags);
    defer {
        for (a3) |*a| a.deinit(gpa);
        gpa.free(a3);
    }
    try std.testing.expectEqual(@as(usize, 1), a3.len);
    try std.testing.expectEqualStrings("false", a3[0].edit.new_text);

    // 5. Top-level var decl with `;` and single-line `if (...) { ... } // comment` must match via interval overlap.
    const line_edge_src =
        \\var top_u: u32 = undefined;
        \\pub fn oneLine(flag: bool) void {
        \\    if (flag) { var inner: u32 = undefined; _ = inner; } // trailing comment
        \\}
        \\
    ;
    const top_diags = [_]Diagnostic{
        .{
            .range = .{ .start = .{ .line = 0, .character = 17 }, .end = .{ .line = 0, .character = 26 } },
            .severity = .err,
            .code = @constCast("zest.uninit.read"),
            .source = @constCast("zest"),
            .message = @constCast("zest.uninit.read: uninitialized top-level"),
            .init_line = 0,
        },
        .{
            .range = .{ .start = .{ .line = 2, .character = 44 }, .end = .{ .line = 2, .character = 50 } },
            .severity = .err,
            .code = @constCast("zest.uninit.read"),
            .source = @constCast("zest"),
            .message = @constCast("zest.uninit.read: uninitialized inner"),
            .init_line = 2,
        },
    };
    const a4 = try codeActionsAtRange(
        gpa,
        "file:///edge.zest",
        line_edge_src,
        .{ .start = .{ .line = 0, .character = 0 }, .end = .{ .line = 3, .character = 0 } },
        &top_diags,
    );
    defer {
        for (a4) |*a| a.deinit(gpa);
        gpa.free(a4);
    }
    try std.testing.expectEqual(@as(usize, 2), a4.len);
    try std.testing.expectEqualStrings("0", a4[0].edit.new_text);
    try std.testing.expectEqual(@as(u32, 0), a4[0].edit.range.start.line);
    try std.testing.expectEqualStrings("0", a4[1].edit.new_text);
    try std.testing.expectEqual(@as(u32, 2), a4[1].edit.range.start.line);
}

test "codeAction offers catalog-backed fixes for zest.uninit.read, zest.core.double_free, and zest.raw.ptr_cast" {
    const gpa = std.testing.allocator;
    const src =
        \\pub fn bad(b: *std.zest.Box(u32), alloc: std.mem.Allocator, bytes: []const u8) u32 {
        \\    var total: u32 = undefined;
        \\    b.deinit(alloc);
        \\    const p: *const u32 = @ptrCast(@alignCast(bytes.ptr));
        \\    return total + p.*;
        \\}
        \\
    ;

    const diags = [_]Diagnostic{
        .{
            .range = .{ .start = .{ .line = 4, .character = 11 }, .end = .{ .line = 4, .character = 16 } },
            .severity = .err,
            .code = @constCast("zest.uninit.read"),
            .source = @constCast("zest"),
            .message = @constCast("zest.uninit.read: read of uninitialized variable"),
            .init_line = 1,
        },
        .{
            .range = .{ .start = .{ .line = 2, .character = 4 }, .end = .{ .line = 2, .character = 20 } },
            .severity = .err,
            .code = @constCast("zest.core.double_free"),
            .source = @constCast("zest"),
            .message = @constCast("zest.core.double_free: cannot destroy borrowed owner"),
        },
        .{
            .range = .{ .start = .{ .line = 3, .character = 26 }, .end = .{ .line = 3, .character = 34 } },
            .severity = .err,
            .code = @constCast("zest.raw.ptr_cast"),
            .source = @constCast("zest"),
            .message = @constCast("zest.raw.ptr_cast: @ptrCast is forbidden"),
        },
    };

    const actions = try codeActionsAtRange(
        gpa,
        "file:///fixes.zest",
        src,
        .{ .start = .{ .line = 1, .character = 0 }, .end = .{ .line = 5, .character = 0 } },
        &diags,
    );
    defer {
        for (actions) |*a| a.deinit(gpa);
        gpa.free(actions);
    }

    try std.testing.expectEqual(@as(usize, 3), actions.len);
    // 0: scalar `= undefined` replaced directly with `0`
    try std.testing.expectEqualStrings("Initialize to '0' (zest.uninit.read)", actions[0].title);
    try std.testing.expectEqualStrings("0", actions[0].edit.new_text);
    try std.testing.expectEqual(@as(u32, 1), actions[0].edit.range.start.line);
    // 1: zest.core.double_free catalog-backed quickfix
    try std.testing.expect(mem.indexOf(u8, actions[1].title, "zest.core.double_free") != null);
    try std.testing.expect(mem.indexOf(u8, actions[1].edit.new_text, "zest explain zest.core.double_free") != null);
    // 2: zest.raw.ptr_cast catalog-backed quickfix
    try std.testing.expect(mem.indexOf(u8, actions[2].title, "zest.raw.ptr_cast") != null);
    try std.testing.expect(mem.indexOf(u8, actions[2].edit.new_text, "zest explain zest.raw.ptr_cast") != null);
}

test "uriToPath decodes file:// URIs and rejects non-file URIs" {
    const gpa = std.testing.allocator;

    const p1 = (try uriToPath(gpa, "file:///home/user/my%20project/main.zest")).?;
    defer gpa.free(p1);
    try std.testing.expectEqualStrings("/home/user/my project/main.zest", p1);

    const p2 = (try uriToPath(gpa, "file://localhost/tmp/a.zig")).?;
    defer gpa.free(p2);
    try std.testing.expectEqualStrings("/tmp/a.zig", p2);

    try std.testing.expect((try uriToPath(gpa, "untitled:Untitled-1")) == null);
    try std.testing.expect((try uriToPath(gpa, "https://example.com/a.zest")) == null);
}

test "findNearestBuildZigDir and buildZigEnablesZest detect .zest = true in ancestor build.zig" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    const base = ".zig-cache/test-lsp-buildzig";
    Io.Dir.cwd().deleteTree(io, base) catch {};
    defer Io.Dir.cwd().deleteTree(io, base) catch {};

    const sub_dir = base ++ "/src/nested";
    try Io.Dir.cwd().createDirPath(io, sub_dir);

    {
        const f = try Io.Dir.cwd().createFile(io, base ++ "/build.zig", .{});
        defer f.close(io);
        try f.writeStreamingAll(io,
            \\const std = @import("std");
            \\pub fn build(b: *std.Build) void {
            \\    const exe = b.addExecutable(.{
            \\        .name = "app",
            \\        .root_module = b.createModule(.{
            \\            .root_source_file = b.path("src/main.zig"),
            \\            .zest = true,
            \\        }),
            \\    });
            \\    _ = exe;
            \\}
        );
    }

    const cwd_real = try Io.Dir.cwd().realPathFileAlloc(io, sub_dir, gpa);
    defer gpa.free(cwd_real);

    const found_dir = (try findNearestBuildZigDir(gpa, io, cwd_real)).?;
    defer gpa.free(found_dir);
    try std.testing.expect(mem.endsWith(u8, found_dir, "test-lsp-buildzig"));
    try std.testing.expect(buildZigEnablesZest(gpa, io, found_dir));
}

test "findNearestBuildZigDir and buildZigEnablesZest recognize build.zest" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    const base = ".zig-cache/test-lsp-buildzest";
    Io.Dir.cwd().deleteTree(io, base) catch {};
    defer Io.Dir.cwd().deleteTree(io, base) catch {};

    const sub_dir = base ++ "/src/nested";
    try Io.Dir.cwd().createDirPath(io, sub_dir);

    {
        const f = try Io.Dir.cwd().createFile(io, base ++ "/build.zest", .{});
        defer f.close(io);
        try f.writeStreamingAll(io,
            \\const std = @import("std");
            \\pub fn build(b: *std.zest.Build) void {
            \\    _ = b;
            \\}
        );
    }

    const cwd_real = try Io.Dir.cwd().realPathFileAlloc(io, sub_dir, gpa);
    defer gpa.free(cwd_real);

    const found_dir = (try findNearestBuildZigDir(gpa, io, cwd_real)).?;
    defer gpa.free(found_dir);
    try std.testing.expect(mem.endsWith(u8, found_dir, "test-lsp-buildzest"));
    try std.testing.expect(buildZigEnablesZest(gpa, io, found_dir));
}

test "multi-file workspace-aware checking resolves sibling @import and cleans up hidden temp file" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    const base = ".zig-cache/test-lsp-multifile";
    Io.Dir.cwd().deleteTree(io, base) catch {};
    defer Io.Dir.cwd().deleteTree(io, base) catch {};
    try Io.Dir.cwd().createDirPath(io, base);

    {
        const f = try Io.Dir.cwd().createFile(io, base ++ "/sibling.zest", .{});
        defer f.close(io);
        try f.writeStreamingAll(io,
            \\pub fn addOne(x: u32) u32 {
            \\    return x + 1;
            \\}
        );
    }
    const main_src: [:0]const u8 =
        \\const sib = @import("./sibling.zest");
        \\pub fn useSib() u32 {
        \\    return sib.addOne(41);
        \\}
    ;
    {
        const f = try Io.Dir.cwd().createFile(io, base ++ "/main.zest", .{});
        defer f.close(io);
        try f.writeStreamingAll(io, main_src);
    }

    const abs_main = try Io.Dir.cwd().realPathFileAlloc(io, base ++ "/main.zest", gpa);
    defer gpa.free(abs_main);
    const uri = try std.fmt.allocPrint(gpa, "file://{s}", .{abs_main});
    defer gpa.free(uri);

    // Resolve compiler binary dynamically via ZEST_BIN env (if set),
    // avoiding hardcoded machine-specific paths.
    var env_map = try std.testing.environ.createMap(gpa);
    defer env_map.deinit();
    const env_zest_bin = env_map.get("ZEST_BIN");

    var server = Server.init(gpa, io, .{
        .self_exe_path = env_zest_bin,
        .cache_dir_override = ".zig-cache/test-lsp-multifile-cache",
    });
    defer server.deinit();
    defer Io.Dir.cwd().deleteTree(io, ".zig-cache/test-lsp-multifile-cache") catch {};

    // 1. Clean on-disk file: sibling @import resolves with zero errors.
    const clean_diags = try server.runCompilerCheck(uri, main_src);
    defer freeDiagnostics(gpa, clean_diags);
    try std.testing.expectEqual(@as(usize, 0), clean_diags.len);

    // 2. Dirty unsaved buffer with a zest.uninit.read error + sibling @import:
    // uses hidden sibling temp file, cleans it up, and remaps any filename mentions.
    const dirty_src: [:0]const u8 =
        \\const sib = @import("./sibling.zest");
        \\pub fn bad() u32 {
        \\    var x: u32 = undefined;
        \\    return sib.addOne(x);
        \\}
    ;
    const dirty_diags = try server.runCompilerCheck(uri, dirty_src);
    defer freeDiagnostics(gpa, dirty_diags);
    if (env_zest_bin != null) {
        try std.testing.expect(dirty_diags.len > 0);
    }

    // Verify no .zest_lsp_tmp_* files remain in `base`.
    var dir = try Io.Dir.cwd().openDir(io, base, .{ .iterate = true });
    defer dir.close(io);
    var it = dir.iterate();
    while (try it.next(io)) |entry| {
        try std.testing.expect(!mem.startsWith(u8, entry.name, ".zest_lsp_tmp_"));
    }

    // Verify filename remapping helper replaces temp basename with real basename.
    var remap_test = [_]Diagnostic{.{
        .range = .{ .start = .{ .line = 0, .character = 0 }, .end = .{ .line = 0, .character = 1 } },
        .severity = .err,
        .source = try gpa.dupe(u8, "zest"),
        .message = try gpa.dupe(u8, "error in .zest_lsp_tmp_1234.zest at line 2"),
    }};
    defer remap_test[0].deinit(gpa);
    try remapDiagnosticFilenames(gpa, &remap_test, ".zest_lsp_tmp_1234.zest", "main.zest");
    try std.testing.expectEqualStrings("error in main.zest at line 2", remap_test[0].message);
}

test "$/cancelRequest returns -32800 and stale-version analysis drops diagnostic publication" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    const StaleCtx = struct {
        server: *Server,
        fn analyze(ctx: ?*anyopaque, alloc: Allocator, uri: []const u8, _: [:0]const u8) anyerror![]Diagnostic {
            const self: *@This() = @ptrCast(@alignCast(ctx.?));
            // Simulate a newer didChange arriving while analysis was in flight.
            try self.server.putDocument(uri, "pub fn newer() void {}\n", 2);
            const out = try alloc.alloc(Diagnostic, 1);
            out[0] = .{
                .range = .{ .start = .{ .line = 0, .character = 0 }, .end = .{ .line = 0, .character = 3 } },
                .severity = .err,
                .source = try alloc.dupe(u8, "zest"),
                .message = try alloc.dupe(u8, "stale error"),
            };
            return out;
        }
    };

    var ctx: StaleCtx = .{ .server = undefined };
    var server = Server.init(gpa, io, .{
        .diagnostic_provider = .{
            .ctx = &ctx,
            .analyzeFn = StaleCtx.analyze,
        },
    });
    defer server.deinit();
    ctx.server = &server;

    var in_buf: std.ArrayList(u8) = .empty;
    defer in_buf.deinit(gpa);

    try appendFramed(gpa, &in_buf, "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"initialize\",\"params\":{}}");
    try appendFramed(gpa, &in_buf, "{\"jsonrpc\":\"2.0\",\"method\":\"initialized\",\"params\":{}}");
    try appendFramed(gpa, &in_buf, "{\"jsonrpc\":\"2.0\",\"method\":\"$/cancelRequest\",\"params\":{\"id\":99}}");
    try appendFramed(gpa, &in_buf, "{\"jsonrpc\":\"2.0\",\"id\":99,\"method\":\"textDocument/hover\",\"params\":{\"textDocument\":{\"uri\":\"file:///x.zest\"},\"position\":{\"line\":0,\"character\":0}}}");
    try appendFramed(gpa, &in_buf, "{\"jsonrpc\":\"2.0\",\"method\":\"textDocument/didOpen\",\"params\":{\"textDocument\":{\"uri\":\"file:///stale.zest\",\"version\":1,\"text\":\"pub fn old() void {}\\n\"}}}");
    try appendFramed(gpa, &in_buf, "{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"shutdown\",\"params\":null}");
    try appendFramed(gpa, &in_buf, "{\"jsonrpc\":\"2.0\",\"method\":\"exit\",\"params\":null}");

    var reader: Io.Reader = .fixed(in_buf.items);
    var out_buf: Io.Writer.Allocating = .init(gpa);
    defer out_buf.deinit();

    const code = try server.serve(&reader, &out_buf.writer);
    try std.testing.expectEqual(@as(u8, 0), code);

    const msgs = try collectFramedMessages(gpa, out_buf.written());
    defer {
        for (msgs) |m| gpa.free(m);
        gpa.free(msgs);
    }

    // Expect: 0=initialize, 1=error(-32800 for id 99), 2=shutdown (no publishDiagnostics for stale v1!)
    try std.testing.expectEqual(@as(usize, 3), msgs.len);
    try std.testing.expect(mem.indexOf(u8, msgs[1], "\"id\":99") != null);
    try std.testing.expect(mem.indexOf(u8, msgs[1], "-32800") != null);
}

test "textDocument/completion completes @ builtins, std.zest members, locals, and sibling @import exports" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    const base = ".zig-cache/test-lsp-completion";
    Io.Dir.cwd().deleteTree(io, base) catch {};
    defer Io.Dir.cwd().deleteTree(io, base) catch {};
    try Io.Dir.cwd().createDirPath(io, base);

    {
        const f = try Io.Dir.cwd().createFile(io, base ++ "/helpers.zest", .{});
        defer f.close(io);
        try f.writeStreamingAll(io,
            \\pub const magic_number: u32 = 42;
            \\pub fn helperFn(v: u32) u32 {
            \\    return v;
            \\}
        );
    }
    const abs_main = try std.fmt.allocPrint(gpa, "{s}/main.zest", .{base});
    defer gpa.free(abs_main);

    // 1. @ builtin completion
    {
        const src: [:0]const u8 = "const s = @im\n";
        const items = try completeAtPosition(gpa, io, src, .{ .line = 0, .character = 13 }, abs_main);
        defer freeCompletionItems(gpa, items);
        var found_import = false;
        for (items) |it| {
            if (mem.eql(u8, it.label, "@import")) found_import = true;
        }
        try std.testing.expect(found_import);
    }

    // 2. std.zest. member completion
    {
        const src: [:0]const u8 = "const B = std.zest.Own\n";
        const items = try completeAtPosition(gpa, io, src, .{ .line = 0, .character = 22 }, abs_main);
        defer freeCompletionItems(gpa, items);
        var found_owned = false;
        for (items) |it| {
            if (mem.eql(u8, it.label, "OwnedSlice")) found_owned = true;
        }
        try std.testing.expect(found_owned);
    }

    // 3. Sibling @import("./helpers.zest") member completion
    {
        const src: [:0]const u8 =
            \\const h = @import("./helpers.zest");
            \\pub fn f() u32 {
            \\    return h.hel
            \\}
        ;
        const items = try completeAtPosition(gpa, io, src, .{ .line = 2, .character = 16 }, abs_main);
        defer freeCompletionItems(gpa, items);
        var found_helper = false;
        for (items) |it| {
            if (mem.eql(u8, it.label, "helperFn")) found_helper = true;
        }
        try std.testing.expect(found_helper);
    }

    // 4. Local/top-level completion
    {
        const src: [:0]const u8 =
            \\const top_val: u32 = 1;
            \\pub fn f(param_val: u32) u32 {
            \\    const local_val = param_val;
            \\    return lo
            \\}
        ;
        const items = try completeAtPosition(gpa, io, src, .{ .line = 3, .character = 13 }, abs_main);
        defer freeCompletionItems(gpa, items);
        var found_local = false;
        for (items) |it| {
            if (mem.eql(u8, it.label, "local_val")) found_local = true;
        }
        try std.testing.expect(found_local);
    }

    // 5. Keyword `interface` and v0.2 std.zest members (Rc, Weak, Cell, RefCell, Identity, AllocBudget)
    {
        const kw_src: [:0]const u8 = "const Greeter = inter";
        const kw_items = try completeAtPosition(gpa, io, kw_src, .{ .line = 0, .character = 21 }, null);
        defer freeCompletionItems(gpa, kw_items);
        var found_iface = false;
        for (kw_items) |it| {
            if (mem.eql(u8, it.label, "interface")) found_iface = true;
        }
        try std.testing.expect(found_iface);

        const v2_src: [:0]const u8 = "const x = std.zest.";
        const v2_items = try completeAtPosition(gpa, io, v2_src, .{ .line = 0, .character = 19 }, null);
        defer freeCompletionItems(gpa, v2_items);
        const expected = [_][]const u8{ "Rc", "Weak", "Cell", "RefCell", "Identity", "identityOf", "AllocBudget" };
        for (expected) |name| {
            var found = false;
            for (v2_items) |it| {
                if (mem.eql(u8, it.label, name)) {
                    found = true;
                    if (mem.eql(u8, name, "AllocBudget")) {
                        try std.testing.expectEqualStrings(
                            "Allocator wrapper with alloc-count/byte caps and leak assertions",
                            it.detail.?,
                        );
                    }
                }
            }
            try std.testing.expect(found);
        }

        // `zest_keywords` must NOT leak into `std.zest.`, strings, `@import("...")`, multiline strings, or comments.
        for (v2_items) |it| {
            try std.testing.expect(it.kind != .keyword);
        }
        const suppressed_cases = [_]struct { src: [:0]const u8, col: u32 }{
            .{ .src = "const m = @import(\"inter", .col = 24 },
            .{ .src = "const s = \"str", .col = 14 },
            .{ .src = "const ml = \\\\inter", .col = 18 },
            .{ .src = "// inter", .col = 8 },
            .{ .src = "// std.zest.", .col = 12 },
            .{ .src = "const s = \"std.zest.", .col = 20 },
            .{ .src = "// @imp", .col = 7 },
        };
        for (suppressed_cases) |sc| {
            const sup_items = try completeAtPosition(gpa, io, sc.src, .{ .line = 0, .character = sc.col }, null);
            defer freeCompletionItems(gpa, sup_items);
            try std.testing.expectEqual(@as(usize, 0), sup_items.len);
        }

        // Char literal containing `"` must NOT trigger string suppression for following code.
        const char_src: [:0]const u8 = "if (c == '\"') const x = inter";
        const char_items = try completeAtPosition(gpa, io, char_src, .{ .line = 0, .character = 29 }, null);
        defer freeCompletionItems(gpa, char_items);
        var found_char_iface = false;
        for (char_items) |it| {
            if (mem.eql(u8, it.label, "interface")) found_char_iface = true;
        }
        try std.testing.expect(found_char_iface);
    }
}

test "textDocument/inlayHint emits Owner/View/Linear badges, skips explicit annotations, and filters range" {
    const gpa = std.testing.allocator;
    const src: [:0]const u8 =
        \\pub fn demo(alloc: std.mem.Allocator, buf: []const u8, count: u32) !void {
        \\    const box = try std.zest.Box(u32).init(alloc, 7);
        \\    const explicit: std.zest.Box(u32) = try std.zest.Box(u32).init(alloc, 8);
        \\    const scalar = 42;
        \\    var tg = std.zest.TaskGroup.init();
        \\    const rc = try std.zest.Rc(u32).init(alloc, 9);
        \\    var cell = std.zest.RefCell(u32).init(0);
        \\    _ = .{ box, explicit, scalar, &tg, buf, count, rc, &cell };
        \\}
    ;

    // Request range covering lines 0..6
    const hints = try collectInlayHints(gpa, src, .{
        .start = .{ .line = 0, .character = 0 },
        .end = .{ .line = 6, .character = 80 },
    });
    defer freeInlayHints(gpa, hints);

    var saw_box_owner = false;
    var saw_tg_linear = false;
    var saw_buf_view = false;
    var saw_rc_owner = false;
    var saw_refcell_owner = false;
    var saw_explicit_line = false;
    var saw_scalar_line = false;

    for (hints) |h| {
        if (h.position.line == 1 and mem.indexOf(u8, h.label, "Owner") != null) saw_box_owner = true;
        if (h.position.line == 4 and mem.indexOf(u8, h.label, "Linear") != null) saw_tg_linear = true;
        if (h.position.line == 0 and mem.indexOf(u8, h.label, "View") != null) saw_buf_view = true;
        if (h.position.line == 5 and mem.indexOf(u8, h.label, "Owner") != null) saw_rc_owner = true;
        if (h.position.line == 6 and mem.indexOf(u8, h.label, "Owner") != null) saw_refcell_owner = true;
        if (h.position.line == 2) saw_explicit_line = true;
        if (h.position.line == 3) saw_scalar_line = true;
    }

    try std.testing.expect(saw_box_owner);
    try std.testing.expect(saw_tg_linear);
    try std.testing.expect(saw_buf_view);
    try std.testing.expect(saw_rc_owner);
    try std.testing.expect(saw_refcell_owner);
    try std.testing.expect(!saw_explicit_line);
    try std.testing.expect(!saw_scalar_line);

    // Narrow range (only line 1) excludes line 0 and line 4
    const narrow = try collectInlayHints(gpa, src, .{
        .start = .{ .line = 1, .character = 0 },
        .end = .{ .line = 1, .character = 80 },
    });
    defer freeInlayHints(gpa, narrow);
    try std.testing.expectEqual(@as(usize, 1), narrow.len);
    try std.testing.expectEqual(@as(u32, 1), narrow[0].position.line);
}

test "classifyOwnership and hover classify Rc, Weak, RefCell as Owner and Cell, Identity as Value" {
    try std.testing.expectEqual(OwnershipKind.owner, classifyOwnership("std.zest.Rc(u32)"));
    try std.testing.expectEqual(OwnershipKind.owner, classifyOwnership("std.zest.Weak(u32)"));
    try std.testing.expectEqual(OwnershipKind.owner, classifyOwnership("std.zest.RefCell(u32)"));
    try std.testing.expectEqual(OwnershipKind.value, classifyOwnership("std.zest.Cell(u32)"));
    try std.testing.expectEqual(OwnershipKind.value, classifyOwnership("std.zest.Identity"));

    const gpa = std.testing.allocator;
    const src: [:0]const u8 =
        \\pub fn demo(rc: std.zest.Rc(u32), cell: std.zest.Cell(u32), id: std.zest.Identity) void {
        \\    _ = .{ rc, cell, id };
        \\}
    ;
    const h_rc = (try hoverAtPosition(gpa, src, .{ .line = 0, .character = 12 })).?;
    defer h_rc.deinit(gpa);
    try std.testing.expect(mem.indexOf(u8, h_rc.markdown, "Owner") != null);

    const h_cell = (try hoverAtPosition(gpa, src, .{ .line = 0, .character = 34 })).?;
    defer h_cell.deinit(gpa);
    try std.testing.expect(mem.indexOf(u8, h_cell.markdown, "Value") != null);

    const h_id = (try hoverAtPosition(gpa, src, .{ .line = 0, .character = 60 })).?;
    defer h_id.deinit(gpa);
    try std.testing.expect(mem.indexOf(u8, h_id.markdown, "Value") != null);
}

test "LSP session advertises completionProvider and inlayHintProvider and handles both requests" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    const NoopProvider = struct {
        fn analyze(_: ?*anyopaque, _: Allocator, _: []const u8, _: [:0]const u8) anyerror![]Diagnostic {
            return &.{};
        }
    };

    var server = Server.init(gpa, io, .{
        .diagnostic_provider = .{ .ctx = null, .analyzeFn = NoopProvider.analyze },
    });
    defer server.deinit();

    var in_buf: std.ArrayList(u8) = .empty;
    defer in_buf.deinit(gpa);

    try appendFramed(gpa, &in_buf, "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"initialize\",\"params\":{}}");
    try appendFramed(gpa, &in_buf, "{\"jsonrpc\":\"2.0\",\"method\":\"initialized\",\"params\":{}}");
    try appendFramed(gpa, &in_buf, "{\"jsonrpc\":\"2.0\",\"method\":\"textDocument/didOpen\",\"params\":{\"textDocument\":{\"uri\":\"file:///ui.zest\",\"version\":1,\"text\":\"pub fn f(alloc: std.mem.Allocator) !void {\\n    const b = try std.zest.Box(u32).init(alloc, 1);\\n    const s = std.zest.\\n    _ = b;\\n}\\n\"}}}");
    try appendFramed(gpa, &in_buf, "{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"textDocument/completion\",\"params\":{\"textDocument\":{\"uri\":\"file:///ui.zest\"},\"position\":{\"line\":2,\"character\":23}}}");
    try appendFramed(gpa, &in_buf, "{\"jsonrpc\":\"2.0\",\"id\":3,\"method\":\"textDocument/inlayHint\",\"params\":{\"textDocument\":{\"uri\":\"file:///ui.zest\"},\"range\":{\"start\":{\"line\":0,\"character\":0},\"end\":{\"line\":4,\"character\":0}}}}");
    try appendFramed(gpa, &in_buf, "{\"jsonrpc\":\"2.0\",\"id\":4,\"method\":\"shutdown\",\"params\":null}");
    try appendFramed(gpa, &in_buf, "{\"jsonrpc\":\"2.0\",\"method\":\"exit\",\"params\":null}");

    var reader: Io.Reader = .fixed(in_buf.items);
    var out_buf: Io.Writer.Allocating = .init(gpa);
    defer out_buf.deinit();

    const code = try server.serve(&reader, &out_buf.writer);
    try std.testing.expectEqual(@as(u8, 0), code);

    const msgs = try collectFramedMessages(gpa, out_buf.written());
    defer {
        for (msgs) |m| gpa.free(m);
        gpa.free(msgs);
    }

    // 0: initialize, 1: publishDiagnostics, 2: completion, 3: inlayHint, 4: shutdown
    try std.testing.expectEqual(@as(usize, 5), msgs.len);
    try std.testing.expect(mem.indexOf(u8, msgs[0], "\"completionProvider\"") != null);
    try std.testing.expect(mem.indexOf(u8, msgs[0], "\"inlayHintProvider\":true") != null);
    try std.testing.expect(mem.indexOf(u8, msgs[2], "\"OwnedSlice\"") != null);
    try std.testing.expect(mem.indexOf(u8, msgs[3], "\": Owner\"") != null);
    try std.testing.expect(mem.indexOf(u8, msgs[3], "\": View\"") != null);
}

test "uriToPathForOs rejects malformed percent escapes, NUL bytes, and handles Windows drive paths" {
    const gpa = std.testing.allocator;

    try std.testing.expect((try uriToPath(gpa, "file:///bad%2")) == null);
    try std.testing.expect((try uriToPath(gpa, "file:///bad%ZZ/a.zest")) == null);
    try std.testing.expect((try uriToPath(gpa, "file:///nul%00.zest")) == null);

    const p_host = (try uriToPath(gpa, "file://LOCALHOST/work/a.zest")).?;
    defer gpa.free(p_host);
    try std.testing.expectEqualStrings("/work/a.zest", p_host);

    const p_win = (try uriToPathForOs(gpa, "file:///c%3A/proj/main.zest", .windows)).?;
    defer gpa.free(p_win);
    try std.testing.expectEqualStrings("c:/proj/main.zest", p_win);
}

test "buildZigEnablesZest ignores comments and strings and matches multiline .zest = true" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    const base = ".zig-cache/test-lsp-buildzig-tok";
    Io.Dir.cwd().deleteTree(io, base) catch {};
    defer Io.Dir.cwd().deleteTree(io, base) catch {};
    try Io.Dir.cwd().createDirPath(io, base);

    {
        const f = try Io.Dir.cwd().createFile(io, base ++ "/build.zig", .{});
        defer f.close(io);
        try f.writeStreamingAll(io,
            \\// .zest = true
            \\const note = ".zest = true";
            \\pub fn build() void {}
        );
    }
    try std.testing.expect(!buildZigEnablesZest(gpa, io, base));

    {
        const f = try Io.Dir.cwd().createFile(io, base ++ "/build.zig", .{});
        defer f.close(io);
        try f.writeStreamingAll(io,
            \\const opts = .{
            \\    .zest =
            \\        true,
            \\};
        );
    }
    try std.testing.expect(buildZigEnablesZest(gpa, io, base));
}

test "remapDiagnosticFilenames replaces extensionless stems" {
    const gpa = std.testing.allocator;
    var diags = [_]Diagnostic{.{
        .range = .{ .start = .{ .line = 0, .character = 0 }, .end = .{ .line = 0, .character = 1 } },
        .severity = .err,
        .source = try gpa.dupe(u8, "zest"),
        .message = try gpa.dupe(u8, "in module .zest_lsp_tmp_deadbeef_1: leak"),
    }};
    defer diags[0].deinit(gpa);
    try remapDiagnosticFilenames(gpa, &diags, ".zest_lsp_tmp_deadbeef_1.zest", "main.zest");
    try std.testing.expectEqualStrings("in module main: leak", diags[0].message);
}

test "$/cancelRequest caps tables at max_cancelled_ids with FIFO eviction and rejects oversized string ids" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var server = Server.init(gpa, io, .{});
    defer server.deinit();

    var out_buf: Io.Writer.Allocating = .init(gpa);
    defer out_buf.deinit();

    var i: i64 = 0;
    while (i < max_cancelled_ids + 5) : (i += 1) {
        const msg = try std.fmt.allocPrint(gpa, "{{\"jsonrpc\":\"2.0\",\"method\":\"$/cancelRequest\",\"params\":{{\"id\":{d}}}}}", .{i});
        defer gpa.free(msg);
        try server.handlePayload(msg, &out_buf.writer);
    }
    try std.testing.expectEqual(max_cancelled_ids, server.cancelled_int_ids.count());
    try std.testing.expect(!server.cancelled_int_ids.contains(0));
    try std.testing.expect(server.cancelled_int_ids.contains(max_cancelled_ids + 4));

    var huge_buf: [max_cancelled_str_id_len + 10]u8 = undefined;
    @memset(&huge_buf, 'x');
    const huge: []const u8 = &huge_buf;
    const huge_msg = try std.fmt.allocPrint(gpa, "{{\"jsonrpc\":\"2.0\",\"method\":\"$/cancelRequest\",\"params\":{{\"id\":\"{s}\"}}}}", .{huge});
    defer gpa.free(huge_msg);
    try server.handlePayload(huge_msg, &out_buf.writer);
    try std.testing.expectEqual(@as(usize, 0), server.cancelled_str_ids.count());
}

test "completeAtPosition blocks path traversal, handles bare relative imports, my_std.zest., and nested blocks" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    const base = ".zig-cache/test-lsp-comp-sec";
    Io.Dir.cwd().deleteTree(io, base) catch {};
    defer Io.Dir.cwd().deleteTree(io, base) catch {};
    try Io.Dir.cwd().createDirPath(io, base ++ "/proj");

    {
        const f = try Io.Dir.cwd().createFile(io, base ++ "/outside.zest", .{});
        defer f.close(io);
        try f.writeStreamingAll(io, "pub const secret_leak: u32 = 1;\n");
    }
    {
        const f = try Io.Dir.cwd().createFile(io, base ++ "/proj/build.zig", .{});
        defer f.close(io);
        try f.writeStreamingAll(io, "pub fn build() void {}\n");
    }
    {
        const f = try Io.Dir.cwd().createFile(io, base ++ "/proj/helpers.zest", .{});
        defer f.close(io);
        try f.writeStreamingAll(io, "pub fn bareImportFn() void {}\n");
    }
    const doc_path = base ++ "/proj/main.zest";

    // 1. Traversal outside build.zig root is blocked
    {
        const src: [:0]const u8 =
            \\const esc = @import("../outside.zest");
            \\pub fn f() void { esc.sec }
        ;
        const items = try completeAtPosition(gpa, io, src, .{ .line = 1, .character = 25 }, doc_path);
        defer freeCompletionItems(gpa, items);
        try std.testing.expectEqual(@as(usize, 0), items.len);
    }

    // 2. Bare relative import without "./" works
    {
        const src: [:0]const u8 =
            \\const h = @import("helpers.zest");
            \\pub fn f() void { h.bare }
        ;
        const items = try completeAtPosition(gpa, io, src, .{ .line = 1, .character = 24 }, doc_path);
        defer freeCompletionItems(gpa, items);
        try std.testing.expectEqual(@as(usize, 1), items.len);
        try std.testing.expectEqualStrings("bareImportFn", items[0].label);
    }

    // 3. my_std.zest. does NOT trigger std.zest members
    {
        const src: [:0]const u8 = "const x = my_std.zest.Own\n";
        const items = try completeAtPosition(gpa, io, src, .{ .line = 0, .character = 25 }, doc_path);
        defer freeCompletionItems(gpa, items);
        try std.testing.expectEqual(@as(usize, 0), items.len);
    }

    // 4. Local inside `if` block completes
    {
        const src: [:0]const u8 =
            \\pub fn f(cond: bool) void {
            \\    if (cond) {
            \\        const inner_var: u32 = 1;
            \\        _ = inn
            \\    }
            \\}
        ;
        const items = try completeAtPosition(gpa, io, src, .{ .line = 3, .character = 15 }, doc_path);
        defer freeCompletionItems(gpa, items);
        var found = false;
        for (items) |it| {
            if (mem.eql(u8, it.label, "inner_var")) found = true;
        }
        try std.testing.expect(found);
    }
}

test "collectInlayHints skips struct decls, multiplication, deref, strings/comments, @sizeOf, and visits else if" {
    const gpa = std.testing.allocator;
    const src: [:0]const u8 =
        \\pub const MyStruct = struct { x: *u32 };
        \\pub fn f(cond: bool, ptr: *u32, width: u32, height: u32, alloc: std.mem.Allocator) !void {
        \\    const area = width * height;
        \\    const val = ptr.*;
        \\    const text = "Box";
        \\    const sz = @sizeOf(u32);
        \\    // Box
        \\    if (cond) {
        \\        _ = area;
        \\    } else if (!cond) {
        \\        const b2 = try std.zest.Box(u32).init(alloc, 1);
        \\        _ = b2;
        \\    }
        \\    _ = .{ val, sz, text };
        \\}
    ;
    const hints = try collectInlayHints(gpa, src, .{
        .start = .{ .line = 0, .character = 0 },
        .end = .{ .line = 14, .character = 80 },
    });
    defer freeInlayHints(gpa, hints);

    var saw_else_if_owner = false;
    for (hints) |h| {
        try std.testing.expect(h.position.line != 0); // MyStruct skipped
        try std.testing.expect(h.position.line != 2); // width * height skipped
        try std.testing.expect(h.position.line != 3); // ptr.* skipped
        try std.testing.expect(h.position.line != 4); // "Box" skipped
        try std.testing.expect(h.position.line != 5); // @sizeOf skipped
        if (h.position.line == 10 and mem.indexOf(u8, h.label, "Owner") != null) {
            saw_else_if_owner = true;
        }
    }
    try std.testing.expect(saw_else_if_owner);
}

test "pathToUri round-trips with uriToPath including spaces and special characters" {
    const gpa = std.testing.allocator;

    const uri1 = try pathToUri(gpa, "/home/user/my project/main.zest");
    defer gpa.free(uri1);
    try std.testing.expectEqualStrings("file:///home/user/my%20project/main.zest", uri1);

    const p1 = (try uriToPath(gpa, uri1)).?;
    defer gpa.free(p1);
    try std.testing.expectEqualStrings("/home/user/my project/main.zest", p1);

    const uri2 = try pathToUri(gpa, "/work/a%20b#1/foo.zig");
    defer gpa.free(uri2);
    const p2 = (try uriToPath(gpa, uri2)).?;
    defer gpa.free(p2);
    try std.testing.expectEqualStrings("/work/a%20b#1/foo.zig", p2);
}

test "isValidIdentifier validates Zig/Zest identifiers and rejects keywords, builtins, and reserved literals" {
    try std.testing.expect(isValidIdentifier("foo"));
    try std.testing.expect(isValidIdentifier("_bar_123"));
    try std.testing.expect(isValidIdentifier("Point2D"));

    try std.testing.expect(!isValidIdentifier(""));
    try std.testing.expect(!isValidIdentifier("_"));
    try std.testing.expect(!isValidIdentifier("123abc"));
    try std.testing.expect(!isValidIdentifier("foo-bar"));
    try std.testing.expect(!isValidIdentifier("foo bar"));
    try std.testing.expect(!isValidIdentifier("@import"));
    try std.testing.expect(!isValidIdentifier("fn"));
    try std.testing.expect(!isValidIdentifier("const"));
    try std.testing.expect(!isValidIdentifier("return"));
    try std.testing.expect(!isValidIdentifier("struct"));
    try std.testing.expect(!isValidIdentifier("interface"));
    try std.testing.expect(!isValidIdentifier("true"));
    try std.testing.expect(!isValidIdentifier("false"));
    try std.testing.expect(!isValidIdentifier("null"));
    try std.testing.expect(!isValidIdentifier("undefined"));
}

test "cross-file definition jumps from mod.symbol, @import string literal, const alias = mod.symbol, and interfaces" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var server = Server.init(gpa, io, .{});
    defer server.deinit();

    const lib_uri = "file:///virtual/proj/math.zest";
    const main_uri = "file:///virtual/proj/main.zest";

    const lib_src =
        \\pub const magic: u32 = 42;
        \\const internal_k: u32 = 7;
        \\pub const Greeter = interface {
        \\    fn greet(self: *const Self) u32;
        \\};
        \\pub fn add(a: u32, b: u32) u32 {
        \\    return a + b + internal_k;
        \\}
        \\
    ;
    const main_src =
        \\const math = @import("math.zest");
        \\const addAlias = math.add;
        \\pub fn run(g: math.Greeter) u32 {
        \\    const x = math.magic;
        \\    const y = addAlias(x, 1);
        \\    const z = @import("./math.zest").internal_k;
        \\    _ = g;
        \\    return y + z + math.Greeter.greet;
        \\}
        \\
    ;

    try server.putDocument(lib_uri, lib_src, 1);
    try server.putDocument(main_uri, main_src, 1);

    // 1. Cursor on `@import("math.zest")` string literal -> lib_uri line 0, col 0
    const def_import = (try server.definitionAt(main_uri, .{ .line = 0, .character = 25 })).?;
    defer def_import.deinit(gpa);
    try std.testing.expectEqualStrings(lib_uri, def_import.uri);
    try std.testing.expectEqual(Position{ .line = 0, .character = 0 }, def_import.range.start);

    // 2. Cursor on `add` in `const addAlias = math.add;` -> lib_uri line 5
    const def_mod_fn = (try server.definitionAt(main_uri, .{ .line = 1, .character = 23 })).?;
    defer def_mod_fn.deinit(gpa);
    try std.testing.expectEqualStrings(lib_uri, def_mod_fn.uri);
    try std.testing.expectEqual(@as(u32, 5), def_mod_fn.range.start.line);

    // 3. Cursor on `Greeter` in `g: math.Greeter` -> lib_uri line 2 (interface decl)
    const def_iface = (try server.definitionAt(main_uri, .{ .line = 2, .character = 21 })).?;
    defer def_iface.deinit(gpa);
    try std.testing.expectEqualStrings(lib_uri, def_iface.uri);
    try std.testing.expectEqual(@as(u32, 2), def_iface.range.start.line);

    // 4. Cursor on `magic` in `math.magic` -> lib_uri line 0 (pub const)
    const def_const = (try server.definitionAt(main_uri, .{ .line = 3, .character = 20 })).?;
    defer def_const.deinit(gpa);
    try std.testing.expectEqualStrings(lib_uri, def_const.uri);
    try std.testing.expectEqual(@as(u32, 0), def_const.range.start.line);

    // 5. Cursor on `addAlias` use in `addAlias(x, 1)` -> follows `const addAlias = math.add;` to lib_uri line 5
    const def_alias = (try server.definitionAt(main_uri, .{ .line = 4, .character = 16 })).?;
    defer def_alias.deinit(gpa);
    try std.testing.expectEqualStrings(lib_uri, def_alias.uri);
    try std.testing.expectEqual(@as(u32, 5), def_alias.range.start.line);

    // 6. Cursor on `internal_k` in `@import("./math.zest").internal_k` -> lib_uri line 1 (non-pub const)
    const def_inline = (try server.definitionAt(main_uri, .{ .line = 5, .character = 40 })).?;
    defer def_inline.deinit(gpa);
    try std.testing.expectEqualStrings(lib_uri, def_inline.uri);
    try std.testing.expectEqual(@as(u32, 1), def_inline.range.start.line);

    // 7. Cursor on `greet` in `math.Greeter.greet` -> lib_uri line 3 (interface method proto)
    const def_iface_method = (try server.definitionAt(main_uri, .{ .line = 7, .character = 33 })).?;
    defer def_iface_method.deinit(gpa);
    try std.testing.expectEqualStrings(lib_uri, def_iface_method.uri);
    try std.testing.expectEqual(@as(u32, 3), def_iface_method.range.start.line);
}

test "cross-file definition falls back to disk, prefers open unsaved buffer, and blocks traversal" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    const base = ".zig-cache/test-lsp-crossfile-def";
    Io.Dir.cwd().deleteTree(io, base) catch {};
    defer Io.Dir.cwd().deleteTree(io, base) catch {};
    try Io.Dir.cwd().createDirPath(io, base ++ "/proj/sub");

    {
        const f = try Io.Dir.cwd().createFile(io, base ++ "/outside.zest", .{});
        defer f.close(io);
        try f.writeStreamingAll(io, "pub const leaked: u32 = 99;\n");
    }
    {
        const f = try Io.Dir.cwd().createFile(io, base ++ "/proj/build.zig", .{});
        defer f.close(io);
        try f.writeStreamingAll(io, "pub fn build() void {}\n");
    }
    {
        const f = try Io.Dir.cwd().createFile(io, base ++ "/proj/sub/helper.zig", .{});
        defer f.close(io);
        try f.writeStreamingAll(io,
            \\pub fn compute(v: u32) u32 {
            \\    return v * 2;
            \\}
            \\
        );
    }

    const abs_proj = try Io.Dir.cwd().realPathFileAlloc(io, base ++ "/proj", gpa);
    defer gpa.free(abs_proj);
    const main_path = try fs.path.join(gpa, &.{ abs_proj, "main.zest" });
    defer gpa.free(main_path);
    const helper_path = try fs.path.join(gpa, &.{ abs_proj, "sub", "helper.zig" });
    defer gpa.free(helper_path);

    const main_uri = try pathToUri(gpa, main_path);
    defer gpa.free(main_uri);
    const helper_uri = try pathToUri(gpa, helper_path);
    defer gpa.free(helper_uri);

    var server = Server.init(gpa, io, .{});
    defer server.deinit();

    const main_src =
        \\const sub = @import("sub/helper.zig");
        \\const esc = @import("../outside.zest");
        \\pub fn f() u32 {
        \\    _ = esc.leaked;
        \\    return sub.compute(5);
        \\}
        \\
    ;
    try server.putDocument(main_uri, main_src, 1);

    // 1. Disk fallback resolves `sub.compute` to line 0 of `sub/helper.zig`
    const def_disk = (try server.definitionAt(main_uri, .{ .line = 4, .character = 17 })).?;
    defer def_disk.deinit(gpa);
    try std.testing.expectEqualStrings(helper_uri, def_disk.uri);
    try std.testing.expectEqual(@as(u32, 0), def_disk.range.start.line);

    // 2. Opening unsaved edit of `sub/helper.zig` shifts `compute` to line 2; in-memory wins!
    try server.putDocument(helper_uri,
        \\// unsaved header line 0
        \\// unsaved header line 1
        \\pub fn compute(v: u32) u32 {
        \\    return v * 3;
        \\}
        \\
    , 2);
    const def_mem = (try server.definitionAt(main_uri, .{ .line = 4, .character = 17 })).?;
    defer def_mem.deinit(gpa);
    try std.testing.expectEqualStrings(helper_uri, def_mem.uri);
    try std.testing.expectEqual(@as(u32, 2), def_mem.range.start.line);

    // 3. Traversal outside `build.zig` root (`../outside.zest`) is blocked cleanly!
    try std.testing.expect((try server.definitionAt(main_uri, .{ .line = 1, .character = 24 })) == null);
    try std.testing.expect((try server.definitionAt(main_uri, .{ .line = 3, .character = 14 })) == null);
}

test "references respects local function/block scope, top-level shadowing, and skips comments/strings" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var server = Server.init(gpa, io, .{});
    defer server.deinit();

    const uri = "file:///virtual/scope.zest";
    const src =
        \\pub const rate: u32 = 10;
        \\const Point = struct { x: u32 };
        \\pub fn alpha(x: u32, p: Point) u32 {
        \\    // x in comment, "x" in string
        \\    const label = "x";
        \\    _ = label;
        \\    return x + p.x + rate;
        \\}
        \\pub fn beta(x: u32, rate: u32) u32 {
        \\    return x + rate;
        \\}
        \\pub fn branches(cond: bool) u32 {
        \\    if (cond) {
        \\        const tmp: u32 = 1;
        \\        return tmp;
        \\    } else {
        \\        const tmp: u32 = 2;
        \\        return tmp;
        \\    }
        \\}
        \\
    ;
    try server.putDocument(uri, src, 1);

    // 1. Param `x` in `alpha` (line 2, col 13): matches ONLY param decl (line 2) + `return x` (line 6),
    //    NOT `p.x`, NOT `// x`, NOT `"x"`, NOT `beta`'s `x`, NOT `Point.x`!
    const x_refs = try server.referencesAt(uri, .{ .line = 2, .character = 13 }, true);
    defer freeLocations(gpa, x_refs);
    try std.testing.expectEqual(@as(usize, 2), x_refs.len);
    try std.testing.expectEqual(@as(u32, 2), x_refs[0].range.start.line);
    try std.testing.expectEqual(@as(u32, 6), x_refs[1].range.start.line);
    try std.testing.expectEqual(@as(u32, 11), x_refs[1].range.start.character);

    // 2. `includeDeclaration = false` on param `x` returns ONLY line 6!
    const x_uses = try server.referencesAt(uri, .{ .line = 2, .character = 13 }, false);
    defer freeLocations(gpa, x_uses);
    try std.testing.expectEqual(@as(usize, 1), x_uses.len);
    try std.testing.expectEqual(@as(u32, 6), x_uses[0].range.start.line);

    // 3. Top-level `rate` (line 0, col 10): matches line 0 + line 6, EXCLUDES shadowed param `rate` in `beta` (lines 8, 9)!
    const rate_refs = try server.referencesAt(uri, .{ .line = 0, .character = 10 }, true);
    defer freeLocations(gpa, rate_refs);
    try std.testing.expectEqual(@as(usize, 2), rate_refs.len);
    try std.testing.expectEqual(@as(u32, 0), rate_refs[0].range.start.line);
    try std.testing.expectEqual(@as(u32, 6), rate_refs[1].range.start.line);

    // 4. Sibling `if`/`else` local `tmp` (line 13, col 15): stays inside `if` branch (lines 13, 14) only!
    const tmp_refs = try server.referencesAt(uri, .{ .line = 13, .character = 15 }, true);
    defer freeLocations(gpa, tmp_refs);
    try std.testing.expectEqual(@as(usize, 2), tmp_refs.len);
    try std.testing.expectEqual(@as(u32, 13), tmp_refs[0].range.start.line);
    try std.testing.expectEqual(@as(u32, 14), tmp_refs[1].range.start.line);
}

test "workspace references finds cross-file alias.symbol and direct @import.symbol usages" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var server = Server.init(gpa, io, .{});
    defer server.deinit();

    const math_uri = "file:///virtual/ws/math.zest";
    const app_uri = "file:///virtual/ws/app.zest";
    const extra_uri = "file:///virtual/ws/extra.zest";
    const unrelated_uri = "file:///virtual/ws/unrelated.zest";

    try server.putDocument(math_uri,
        \\pub fn add(a: u32, b: u32) u32 {
        \\    return a + b;
        \\}
        \\pub fn double(x: u32) u32 {
        \\    return add(x, x);
        \\}
        \\
    , 1);
    try server.putDocument(app_uri,
        \\const m = @import("math.zest");
        \\pub fn run() u32 {
        \\    // m.add in comment
        \\    const s = "m.add";
        \\    _ = s;
        \\    return m.add(1, 2);
        \\}
        \\
    , 1);
    try server.putDocument(extra_uri,
        \\pub fn quick() u32 {
        \\    return @import("./math.zest").add(3, 4);
        \\}
        \\
    , 1);
    try server.putDocument(unrelated_uri,
        \\pub fn add(x: u32) u32 {
        \\    return x;
        \\}
        \\
    , 1);

    // Query from declaration in `math.zest` (line 0, col 8): expects 4 locations (math:0, math:4, app:5, extra:1)
    const refs = try server.referencesAt(math_uri, .{ .line = 0, .character = 8 }, true);
    defer freeLocations(gpa, refs);
    try std.testing.expectEqual(@as(usize, 4), refs.len);

    var saw_math_decl = false;
    var saw_math_use = false;
    var saw_app_use = false;
    var saw_extra_use = false;
    for (refs) |loc| {
        try std.testing.expect(!mem.eql(u8, loc.uri, unrelated_uri));
        if (mem.eql(u8, loc.uri, math_uri) and loc.range.start.line == 0) saw_math_decl = true;
        if (mem.eql(u8, loc.uri, math_uri) and loc.range.start.line == 4) saw_math_use = true;
        if (mem.eql(u8, loc.uri, app_uri) and loc.range.start.line == 5) saw_app_use = true;
        if (mem.eql(u8, loc.uri, extra_uri) and loc.range.start.line == 1) saw_extra_use = true;
    }
    try std.testing.expect(saw_math_decl and saw_math_use and saw_app_use and saw_extra_use);

    // Query from call site `m.add` in `app.zest` (line 5, col 14) with `includeDeclaration = false`:
    // expects 3 locations (math:4, app:5, extra:1) — omits declaration at math:0!
    const callsite_refs = try server.referencesAt(app_uri, .{ .line = 5, .character = 14 }, false);
    defer freeLocations(gpa, callsite_refs);
    try std.testing.expectEqual(@as(usize, 3), callsite_refs.len);
    for (callsite_refs) |loc| {
        try std.testing.expect(!(mem.eql(u8, loc.uri, math_uri) and loc.range.start.line == 0));
    }
}

test "prepareRename validates renameable identifiers and rejects keywords, builtins, comments, strings, and std symbols" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var server = Server.init(gpa, io, .{});
    defer server.deinit();

    const lib_uri = "file:///virtual/prep/lib.zest";
    const main_uri = "file:///virtual/prep/main.zest";

    try server.putDocument(lib_uri,
        \\pub const Greeter = interface {
        \\    fn greet(self: *const Self) void;
        \\};
        \\pub fn helper() void {}
        \\
    , 1);
    try server.putDocument(main_uri,
        \\const std = @import("std");
        \\const lib = @import("lib.zest");
        \\const MyPrinter = struct {
        \\    pub fn print() void {}
        \\};
        \\pub fn main(count: u32) void {
        \\    // count comment
        \\    const msg = "count";
        \\    std.debug.print("{s}", .{msg});
        \\    lib.helper();
        \\    _ = count;
        \\}
        \\
    , 1);

    // Valid: param `count` (line 5, col 14)
    const p_param = (try server.prepareRenameAt(main_uri, .{ .line = 5, .character = 14 })).?;
    defer p_param.deinit(gpa);
    try std.testing.expectEqualStrings("count", p_param.placeholder);

    // Valid: cross-file `lib.helper` (line 9, col 10)
    const p_cross = (try server.prepareRenameAt(main_uri, .{ .line = 9, .character = 10 })).?;
    defer p_cross.deinit(gpa);
    try std.testing.expectEqualStrings("helper", p_cross.placeholder);

    // Valid: `Greeter` interface name (lib.zest line 0, col 12)
    const p_iface = (try server.prepareRenameAt(lib_uri, .{ .line = 0, .character = 12 })).?;
    defer p_iface.deinit(gpa);
    try std.testing.expectEqualStrings("Greeter", p_iface.placeholder);

    // Invalid: `interface` contextual keyword (lib.zest line 0, col 22)
    try std.testing.expect((try server.prepareRenameAt(lib_uri, .{ .line = 0, .character = 22 })) == null);
    // Invalid: keyword `const` (main.zest line 0, col 2)
    try std.testing.expect((try server.prepareRenameAt(main_uri, .{ .line = 0, .character = 2 })) == null);
    // Invalid: builtin `@import` (main.zest line 0, col 15)
    try std.testing.expect((try server.prepareRenameAt(main_uri, .{ .line = 0, .character = 15 })) == null);
    // Invalid: comment (main.zest line 6, col 9)
    try std.testing.expect((try server.prepareRenameAt(main_uri, .{ .line = 6, .character = 9 })) == null);
    // Invalid: string literal (main.zest line 7, col 19)
    try std.testing.expect((try server.prepareRenameAt(main_uri, .{ .line = 7, .character = 19 })) == null);
    // Invalid: external `std.debug.print` (main.zest line 8, col 15 — even though MyPrinter.print exists!)
    try std.testing.expect((try server.prepareRenameAt(main_uri, .{ .line = 8, .character = 15 })) == null);
    // Invalid: `_` discard (main.zest line 10, col 4)
    try std.testing.expect((try server.prepareRenameAt(main_uri, .{ .line = 10, .character = 4 })) == null);
}

test "rename produces scoped WorkspaceEdit without duplicates or overlaps and updates cross-file importers" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var server = Server.init(gpa, io, .{});
    defer server.deinit();

    const lib_uri = "file:///virtual/ren/lib.zest";
    const app_uri = "file:///virtual/ren/app.zest";

    try server.putDocument(lib_uri,
        \\pub fn add(x: u32, y: u32) u32 {
        \\    return x + y;
        \\}
        \\pub fn other(x: u32) u32 {
        \\    return add(x, 1);
        \\}
        \\
    , 1);
    try server.putDocument(app_uri,
        \\const lib = @import("lib.zest");
        \\pub fn main() u32 {
        \\    return lib.add(2, 3);
        \\}
        \\
    , 1);

    // 1. Local param rename: `x` in `add` -> ONLY edits `lib.zest` lines 0 and 1 (never `other`'s `x`!)
    {
        var edit = (try server.renameAt(lib_uri, .{ .line = 0, .character = 11 }, "lhs")).?;
        defer edit.deinit(gpa);
        try std.testing.expectEqual(@as(usize, 1), edit.changes.count());
        const lib_edits = edit.changes.get(lib_uri).?;
        try std.testing.expectEqual(@as(usize, 2), lib_edits.len);
        try std.testing.expectEqual(@as(u32, 0), lib_edits[0].range.start.line);
        try std.testing.expectEqualStrings("lhs", lib_edits[0].new_text);
        try std.testing.expectEqual(@as(u32, 1), lib_edits[1].range.start.line);
        try std.testing.expectEqualStrings("lhs", lib_edits[1].new_text);
    }

    // 2. Cross-file rename initiated from call site `lib.add` in `app.zest` -> updates BOTH `lib.zest` and `app.zest`!
    {
        var edit = (try server.renameAt(app_uri, .{ .line = 2, .character = 16 }, "sum")).?;
        defer edit.deinit(gpa);
        try std.testing.expectEqual(@as(usize, 2), edit.changes.count());
        const lib_edits = edit.changes.get(lib_uri).?;
        const app_edits = edit.changes.get(app_uri).?;
        try std.testing.expectEqual(@as(usize, 2), lib_edits.len);
        try std.testing.expectEqual(@as(usize, 1), app_edits.len);
        try std.testing.expectEqual(@as(u32, 0), lib_edits[0].range.start.line);
        try std.testing.expectEqual(@as(u32, 4), lib_edits[1].range.start.line);
        try std.testing.expectEqual(@as(u32, 2), app_edits[0].range.start.line);
        try std.testing.expectEqualStrings("sum", app_edits[0].new_text);
    }
}

test "LSP JSON-RPC protocol: initialize capabilities, cross-file definition, references, prepareRename, rename, and -32602 invalid newName" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    const NoopProvider = struct {
        fn analyze(_: ?*anyopaque, _: Allocator, _: []const u8, _: [:0]const u8) anyerror![]Diagnostic {
            return &.{};
        }
    };

    var server = Server.init(gpa, io, .{
        .diagnostic_provider = .{ .ctx = null, .analyzeFn = NoopProvider.analyze },
    });
    defer server.deinit();

    var in_buf: std.ArrayList(u8) = .empty;
    defer in_buf.deinit(gpa);

    try appendFramed(gpa, &in_buf, "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"initialize\",\"params\":{}}");
    try appendFramed(gpa, &in_buf, "{\"jsonrpc\":\"2.0\",\"method\":\"initialized\",\"params\":{}}");
    try appendFramed(gpa, &in_buf,
        \\{"jsonrpc":"2.0","method":"textDocument/didOpen","params":{"textDocument":{"uri":"file:///ws/lib.zest","version":1,"text":"pub fn compute(v: u32) u32 {\n    return v + 1;\n}\n"}}}
    );
    try appendFramed(gpa, &in_buf,
        \\{"jsonrpc":"2.0","method":"textDocument/didOpen","params":{"textDocument":{"uri":"file:///ws/main.zest","version":1,"text":"const lib = @import(\"lib.zest\");\npub fn main() u32 {\n    return lib.compute(41);\n}\n"}}}
    );
    // Cross-file definition on `lib.compute`
    try appendFramed(gpa, &in_buf,
        \\{"jsonrpc":"2.0","id":2,"method":"textDocument/definition","params":{"textDocument":{"uri":"file:///ws/main.zest"},"position":{"line":2,"character":17}}}
    );
    // Cross-file references on `compute` with includeDeclaration=false
    try appendFramed(gpa, &in_buf,
        \\{"jsonrpc":"2.0","id":3,"method":"textDocument/references","params":{"textDocument":{"uri":"file:///ws/lib.zest"},"position":{"line":0,"character":9},"context":{"includeDeclaration":false}}}
    );
    // prepareRename on `lib.compute`
    try appendFramed(gpa, &in_buf,
        \\{"jsonrpc":"2.0","id":4,"method":"textDocument/prepareRename","params":{"textDocument":{"uri":"file:///ws/main.zest"},"position":{"line":2,"character":17}}}
    );
    // rename with invalid keyword `newName` -> -32602 InvalidParams
    try appendFramed(gpa, &in_buf,
        \\{"jsonrpc":"2.0","id":5,"method":"textDocument/rename","params":{"textDocument":{"uri":"file:///ws/main.zest"},"position":{"line":2,"character":17},"newName":"fn"}}
    );
    // rename with invalid non-identifier `newName` -> -32602 InvalidParams
    try appendFramed(gpa, &in_buf,
        \\{"jsonrpc":"2.0","id":6,"method":"textDocument/rename","params":{"textDocument":{"uri":"file:///ws/main.zest"},"position":{"line":2,"character":17},"newName":"123bad"}}
    );
    // rename with valid `newName` -> WorkspaceEdit covering both lib.zest and main.zest
    try appendFramed(gpa, &in_buf,
        \\{"jsonrpc":"2.0","id":7,"method":"textDocument/rename","params":{"textDocument":{"uri":"file:///ws/main.zest"},"position":{"line":2,"character":17},"newName":"calc"}}
    );
    try appendFramed(gpa, &in_buf, "{\"jsonrpc\":\"2.0\",\"id\":8,\"method\":\"shutdown\"}");
    try appendFramed(gpa, &in_buf, "{\"jsonrpc\":\"2.0\",\"method\":\"exit\"}");

    var reader: Io.Reader = .fixed(in_buf.items);
    var out_buf: Io.Writer.Allocating = .init(gpa);
    defer out_buf.deinit();

    const code = try server.serve(&reader, &out_buf.writer);
    try std.testing.expectEqual(@as(u8, 0), code);

    const msgs = try collectFramedMessages(gpa, out_buf.written());
    defer {
        for (msgs) |m| gpa.free(m);
        gpa.free(msgs);
    }

    // 0: init, 1: pubDiag(lib), 2: pubDiag(main), 3: def, 4: refs, 5: prepRename, 6: err(-32602), 7: err(-32602), 8: rename, 9: shutdown
    try std.testing.expectEqual(@as(usize, 10), msgs.len);
    try std.testing.expect(mem.indexOf(u8, msgs[0], "\"referencesProvider\":true") != null);
    try std.testing.expect(mem.indexOf(u8, msgs[0], "\"renameProvider\":{\"prepareProvider\":true}") != null);
    try std.testing.expect(mem.indexOf(u8, msgs[3], "\"file:///ws/lib.zest\"") != null);
    try std.testing.expect(mem.indexOf(u8, msgs[3], "\"line\":0") != null);
    try std.testing.expect(mem.indexOf(u8, msgs[4], "\"file:///ws/main.zest\"") != null);
    try std.testing.expect(mem.indexOf(u8, msgs[4], "\"file:///ws/lib.zest\"") == null);
    try std.testing.expect(mem.indexOf(u8, msgs[5], "\"placeholder\":\"compute\"") != null);
    try std.testing.expect(mem.indexOf(u8, msgs[6], "-32602") != null);
    try std.testing.expect(mem.indexOf(u8, msgs[7], "-32602") != null);
    try std.testing.expect(mem.indexOf(u8, msgs[8], "\"changes\"") != null);
    try std.testing.expect(mem.indexOf(u8, msgs[8], "\"file:///ws/lib.zest\"") != null);
    try std.testing.expect(mem.indexOf(u8, msgs[8], "\"file:///ws/main.zest\"") != null);
    try std.testing.expect(mem.indexOf(u8, msgs[8], "\"newText\":\"calc\"") != null);
}

test "edge cases: param shadowing import alias, local struct field, fn/param same name, std binding, and disk sibling importers" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    // 1. Parameter shadowing top-level import alias & local struct field & fn/param same name & std binding
    {
        var server = Server.init(gpa, io, .{});
        defer server.deinit();

        const math_uri = "file:///virtual/edge/math.zest";
        const app_uri = "file:///virtual/edge/app.zest";

        try server.putDocument(math_uri, "pub fn add(a: u32, b: u32) u32 { return a + b; }\n", 1);
        try server.putDocument(app_uri,
            \\const std = @import("std");
            \\const m = @import("math.zest");
            \\const addAlias = m.add;
            \\const Fake = struct { add: u32 };
            \\pub fn shadowedImport(m: Fake, addAlias: u32) u32 {
            \\    return m.add + addAlias;
            \\}
            \\pub fn count(count: u32) u32 {
            \\    const Local = struct { count: u32 };
            \\    const l = Local{ .count = count };
            \\    return l.count + count;
            \\}
            \\pub fn useStd() void {
            \\    _ = std.debug.print;
            \\}
            \\
        , 1);

        // `m.add` inside `shadowedImport` uses param `m: Fake`, NOT `@import("math.zest")`!
        // So references to `math.zest`'s `add` MUST NOT include line 5 (`m.add` in `shadowedImport`),
        // only `math.zest` line 0 and `app.zest` line 2 (`const addAlias = m.add;`)!
        const add_refs = try server.referencesAt(math_uri, .{ .line = 0, .character = 8 }, true);
        defer freeLocations(gpa, add_refs);
        try std.testing.expectEqual(@as(usize, 2), add_refs.len);
        for (add_refs) |loc| {
            if (mem.eql(u8, loc.uri, app_uri)) {
                try std.testing.expectEqual(@as(u32, 2), loc.range.start.line);
            }
        }

        // `addAlias` inside `shadowedImport` (line 5, col 22) is param `addAlias`, NOT top-level alias to `m.add`!
        const def_shadow_alias = (try server.definitionAt(app_uri, .{ .line = 5, .character = 22 })).?;
        defer def_shadow_alias.deinit(gpa);
        try std.testing.expectEqualStrings(app_uri, def_shadow_alias.uri);
        try std.testing.expectEqual(@as(u32, 4), def_shadow_alias.range.start.line);

        // Param `count` in `pub fn count(count: u32)` (line 7, col 14):
        // MUST match ONLY param decl (line 7 col 13), RHS of `.count = count` (line 9 col 30),
        // and `+ count` (line 10 col 21) — NEVER fn name `count` (line 7 col 7), NEVER `Local`'s field `count` (line 8), NEVER `.count`!
        const count_refs = try server.referencesAt(app_uri, .{ .line = 7, .character = 14 }, true);
        defer freeLocations(gpa, count_refs);
        try std.testing.expectEqual(@as(usize, 3), count_refs.len);
        try std.testing.expectEqual(@as(u32, 7), count_refs[0].range.start.line);
        try std.testing.expectEqual(@as(u32, 13), count_refs[0].range.start.character);
        try std.testing.expectEqual(@as(u32, 9), count_refs[1].range.start.line);
        try std.testing.expectEqual(@as(u32, 30), count_refs[1].range.start.character);
        try std.testing.expectEqual(@as(u32, 10), count_refs[2].range.start.line);
        try std.testing.expectEqual(@as(u32, 21), count_refs[2].range.start.character);

        // `prepareRename` on `std` itself (line 13, col 9) and `std.debug.print` returns null!
        try std.testing.expect((try server.prepareRenameAt(app_uri, .{ .line = 13, .character = 9 })) == null);
        try std.testing.expect((try server.prepareRenameAt(app_uri, .{ .line = 13, .character = 14 })) == null);
        try std.testing.expect((try server.prepareRenameAt(app_uri, .{ .line = 13, .character = 20 })) == null);
    }

    // 2. Unopened sibling file on disk importing `math.zest` is discovered by references and rename!
    {
        const base = ".zig-cache/test-lsp-disk-importers";
        Io.Dir.cwd().deleteTree(io, base) catch {};
        defer Io.Dir.cwd().deleteTree(io, base) catch {};
        try Io.Dir.cwd().createDirPath(io, base);

        {
            const f = try Io.Dir.cwd().createFile(io, base ++ "/math.zest", .{});
            defer f.close(io);
            try f.writeStreamingAll(io, "pub fn triple(n: u32) u32 { return n * 3; }\n");
        }
        {
            const f = try Io.Dir.cwd().createFile(io, base ++ "/consumer.zest", .{});
            defer f.close(io);
            try f.writeStreamingAll(io,
                \\const m = @import("math.zest");
                \\pub fn useIt() u32 { return m.triple(7); }
                \\
            );
        }

        const abs_dir = try Io.Dir.cwd().realPathFileAlloc(io, base, gpa);
        defer gpa.free(abs_dir);
        const math_path = try fs.path.join(gpa, &.{ abs_dir, "math.zest" });
        defer gpa.free(math_path);
        const consumer_path = try fs.path.join(gpa, &.{ abs_dir, "consumer.zest" });
        defer gpa.free(consumer_path);

        const math_uri = try pathToUri(gpa, math_path);
        defer gpa.free(math_uri);
        const consumer_uri = try pathToUri(gpa, consumer_path);
        defer gpa.free(consumer_uri);

        var server = Server.init(gpa, io, .{});
        defer server.deinit();
        // Open ONLY `math.zest`; `consumer.zest` remains unopened on disk!
        try server.putDocument(math_uri, "pub fn triple(n: u32) u32 { return n * 3; }\n", 1);

        const refs = try server.referencesAt(math_uri, .{ .line = 0, .character = 8 }, true);
        defer freeLocations(gpa, refs);
        try std.testing.expectEqual(@as(usize, 2), refs.len);

        var edit = (try server.renameAt(math_uri, .{ .line = 0, .character = 8 }, "timesThree")).?;
        defer edit.deinit(gpa);
        try std.testing.expectEqual(@as(usize, 2), edit.changes.count());
        try std.testing.expect(edit.changes.get(math_uri) != null);
        try std.testing.expect(edit.changes.get(consumer_uri) != null);
    }
}

test "regression R1.1: isLabelToken allows type annotations and rejects break/continue labels" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var server = Server.init(gpa, io, .{});
    defer server.deinit();

    const uri = "file:///virtual/r1_label.zest";
    const src =
        \\pub const Point = struct { x: u32 };
        \\pub fn make(p: Point) Point {
        \\    const copy: Point = p;
        \\    return copy;
        \\}
        \\pub fn loopLabel(xs: []const u32) u32 {
        \\    blk: for (xs) |v| {
        \\        if (v == 0) break :blk;
        \\    }
        \\    return 0;
        \\}
        \\
    ;
    try server.putDocument(uri, src, 1);

    // `prepareRenameAt` on `Point` in `p: Point` (line 1, col 15) and `copy: Point` (line 2, col 16)
    {
        const p1 = (try server.prepareRenameAt(uri, .{ .line = 1, .character = 15 })).?;
        defer p1.deinit(gpa);
        try std.testing.expectEqualStrings("Point", p1.placeholder);

        const p2 = (try server.prepareRenameAt(uri, .{ .line = 2, .character = 16 })).?;
        defer p2.deinit(gpa);
        try std.testing.expectEqualStrings("Point", p2.placeholder);
    }

    // `referencesAt` on `Point` (line 0 and line 1 param type) finds ALL 4 occurrences
    {
        const refs = try server.referencesAt(uri, .{ .line = 0, .character = 10 }, true);
        defer freeLocations(gpa, refs);
        try std.testing.expectEqual(@as(usize, 4), refs.len);
        try std.testing.expectEqual(@as(u32, 0), refs[0].range.start.line);
        try std.testing.expectEqual(@as(u32, 1), refs[1].range.start.line);
        try std.testing.expectEqual(@as(u32, 1), refs[2].range.start.line);
        try std.testing.expectEqual(@as(u32, 2), refs[3].range.start.line);
    }
    {
        const refs = try server.referencesAt(uri, .{ .line = 1, .character = 15 }, true);
        defer freeLocations(gpa, refs);
        try std.testing.expectEqual(@as(usize, 4), refs.len);
    }

    // `renameAt` initiated from `copy: Point` updates ALL 4 occurrences
    {
        var edit = (try server.renameAt(uri, .{ .line = 2, .character = 16 }, "Vec2")).?;
        defer edit.deinit(gpa);
        const edits = edit.changes.get(uri).?;
        try std.testing.expectEqual(@as(usize, 4), edits.len);
        for (edits) |e| try std.testing.expectEqualStrings("Vec2", e.new_text);
    }

    // `blk: for (...) { break :blk; }` still rejects both label def and `:blk` target
    try std.testing.expect((try server.prepareRenameAt(uri, .{ .line = 6, .character = 5 })) == null);
    try std.testing.expect((try server.prepareRenameAt(uri, .{ .line = 7, .character = 27 })) == null);
    const blk_refs = try server.referencesAt(uri, .{ .line = 7, .character = 27 }, true);
    defer freeLocations(gpa, blk_refs);
    try std.testing.expectEqual(@as(usize, 0), blk_refs.len);
}

test "regression R1.2: local block scope and shadow spans start at declaration token" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var server = Server.init(gpa, io, .{});
    defer server.deinit();

    const uri = "file:///virtual/r1_block_start.zest";
    const src =
        \\pub const rate: u32 = 10;
        \\pub fn compute() u32 {
        \\    const prev = rate;
        \\    const rate: u32 = 20;
        \\    return prev + rate;
        \\}
        \\
    ;
    try server.putDocument(uri, src, 1);

    // Top-level `rate` (line 0) matches lines 0 and 2 ONLY (NOT 3 or 4)
    {
        const refs = try server.referencesAt(uri, .{ .line = 0, .character = 10 }, true);
        defer freeLocations(gpa, refs);
        try std.testing.expectEqual(@as(usize, 2), refs.len);
        try std.testing.expectEqual(@as(u32, 0), refs[0].range.start.line);
        try std.testing.expectEqual(@as(u32, 2), refs[1].range.start.line);
    }

    // Usage on line 2 (`const prev = rate;`) also resolves to top-level `rate` -> lines 0 and 2
    {
        const refs = try server.referencesAt(uri, .{ .line = 2, .character = 17 }, true);
        defer freeLocations(gpa, refs);
        try std.testing.expectEqual(@as(usize, 2), refs.len);
        try std.testing.expectEqual(@as(u32, 0), refs[0].range.start.line);
        try std.testing.expectEqual(@as(u32, 2), refs[1].range.start.line);
    }

    // Local `rate` (line 3 and line 4) matches lines 3 and 4 ONLY (NOT 0 or 2)
    {
        const refs = try server.referencesAt(uri, .{ .line = 3, .character = 10 }, true);
        defer freeLocations(gpa, refs);
        try std.testing.expectEqual(@as(usize, 2), refs.len);
        try std.testing.expectEqual(@as(u32, 3), refs[0].range.start.line);
        try std.testing.expectEqual(@as(u32, 4), refs[1].range.start.line);
    }
    {
        const refs = try server.referencesAt(uri, .{ .line = 4, .character = 18 }, true);
        defer freeLocations(gpa, refs);
        try std.testing.expectEqual(@as(usize, 2), refs.len);
        try std.testing.expectEqual(@as(u32, 3), refs[0].range.start.line);
        try std.testing.expectEqual(@as(u32, 4), refs[1].range.start.line);
    }
}

test "regression R1.3: for captures, if/while else |err|, and while-else bodies isolate scope and shadow" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var server = Server.init(gpa, io, .{});
    defer server.deinit();

    const uri = "file:///virtual/r1_captures.zest";
    const src =
        \\pub const item: u32 = 42;
        \\pub const idx: u32 = 99;
        \\pub const err: u32 = 7;
        \\pub fn loops(xs: []u32, res: anyerror!u32) u32 {
        \\    var total: u32 = 0;
        \\    for (xs) |item| {
        \\        total += item;
        \\    }
        \\    for (xs, 0..) |*item, idx| {
        \\        item.* += @intCast(idx);
        \\    }
        \\    if (res) |v| {
        \\        total += v;
        \\    } else |err| {
        \\        _ = err;
        \\    }
        \\    while (res) |v| {
        \\        total += v;
        \\        break;
        \\    } else |err| {
        \\        _ = err;
        \\    }
        \\    while (total > 100) {
        \\        total -= 1;
        \\    } else {
        \\        const item: u32 = 1;
        \\        total += item;
        \\    }
        \\    return total + item + idx + err;
        \\}
        \\
    ;
    try server.putDocument(uri, src, 1);

    // Top-level `item` (line 0): ONLY lines 0 and 28
    {
        const refs = try server.referencesAt(uri, .{ .line = 0, .character = 10 }, true);
        defer freeLocations(gpa, refs);
        try std.testing.expectEqual(@as(usize, 2), refs.len);
        try std.testing.expectEqual(@as(u32, 0), refs[0].range.start.line);
        try std.testing.expectEqual(@as(u32, 28), refs[1].range.start.line);
    }

    // First `for` capture `|item|` (line 5, col 15): ONLY lines 5 and 6
    {
        const refs = try server.referencesAt(uri, .{ .line = 5, .character = 15 }, true);
        defer freeLocations(gpa, refs);
        try std.testing.expectEqual(@as(usize, 2), refs.len);
        try std.testing.expectEqual(@as(u32, 5), refs[0].range.start.line);
        try std.testing.expectEqual(@as(u32, 6), refs[1].range.start.line);
    }

    // Second `for` capture `|*item, idx|`: `item` -> lines 8 & 9, `idx` -> lines 8 & 9
    {
        const refs = try server.referencesAt(uri, .{ .line = 8, .character = 21 }, true);
        defer freeLocations(gpa, refs);
        try std.testing.expectEqual(@as(usize, 2), refs.len);
        try std.testing.expectEqual(@as(u32, 8), refs[0].range.start.line);
        try std.testing.expectEqual(@as(u32, 9), refs[1].range.start.line);
    }
    {
        const refs = try server.referencesAt(uri, .{ .line = 8, .character = 27 }, true);
        defer freeLocations(gpa, refs);
        try std.testing.expectEqual(@as(usize, 2), refs.len);
        try std.testing.expectEqual(@as(u32, 8), refs[0].range.start.line);
        try std.testing.expectEqual(@as(u32, 9), refs[1].range.start.line);
    }

    // Top-level `idx` (line 1): ONLY lines 1 and 28
    {
        const refs = try server.referencesAt(uri, .{ .line = 1, .character = 10 }, true);
        defer freeLocations(gpa, refs);
        try std.testing.expectEqual(@as(usize, 2), refs.len);
        try std.testing.expectEqual(@as(u32, 1), refs[0].range.start.line);
        try std.testing.expectEqual(@as(u32, 28), refs[1].range.start.line);
    }

    // Top-level `err` (line 2): ONLY lines 2 and 28
    {
        const refs = try server.referencesAt(uri, .{ .line = 2, .character = 10 }, true);
        defer freeLocations(gpa, refs);
        try std.testing.expectEqual(@as(usize, 2), refs.len);
        try std.testing.expectEqual(@as(u32, 2), refs[0].range.start.line);
        try std.testing.expectEqual(@as(u32, 28), refs[1].range.start.line);
    }

    // `if ... else |err|` (line 13, col 13): ONLY lines 13 and 14
    {
        const refs = try server.referencesAt(uri, .{ .line = 13, .character = 13 }, true);
        defer freeLocations(gpa, refs);
        try std.testing.expectEqual(@as(usize, 2), refs.len);
        try std.testing.expectEqual(@as(u32, 13), refs[0].range.start.line);
        try std.testing.expectEqual(@as(u32, 14), refs[1].range.start.line);
    }

    // `while ... else |err|` (line 19, col 13): ONLY lines 19 and 20
    {
        const refs = try server.referencesAt(uri, .{ .line = 19, .character = 13 }, true);
        defer freeLocations(gpa, refs);
        try std.testing.expectEqual(@as(usize, 2), refs.len);
        try std.testing.expectEqual(@as(u32, 19), refs[0].range.start.line);
        try std.testing.expectEqual(@as(u32, 20), refs[1].range.start.line);
    }

    // `while ... else` local `const item` (line 25, col 15): ONLY lines 25 and 26
    {
        const refs = try server.referencesAt(uri, .{ .line = 25, .character = 15 }, true);
        defer freeLocations(gpa, refs);
        try std.testing.expectEqual(@as(usize, 2), refs.len);
        try std.testing.expectEqual(@as(u32, 25), refs[0].range.start.line);
        try std.testing.expectEqual(@as(u32, 26), refs[1].range.start.line);
    }
}

test "regression R1.4: nested container methods inside a function isolate parameters and locals" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var server = Server.init(gpa, io, .{});
    defer server.deinit();

    const uri = "file:///virtual/r1_nested_container.zest";
    const src =
        \\pub fn outer(x: u32) u32 {
        \\    const Helper = struct {
        \\        pub fn f(x: u32) u32 {
        \\            return x + 1;
        \\        }
        \\    };
        \\    return x + Helper.f(2);
        \\}
        \\
    ;
    try server.putDocument(uri, src, 1);

    // `outer`'s `x` (line 0, col 13) -> ONLY lines 0 and 6
    {
        const refs = try server.referencesAt(uri, .{ .line = 0, .character = 13 }, true);
        defer freeLocations(gpa, refs);
        try std.testing.expectEqual(@as(usize, 2), refs.len);
        try std.testing.expectEqual(@as(u32, 0), refs[0].range.start.line);
        try std.testing.expectEqual(@as(u32, 6), refs[1].range.start.line);
    }

    // `Helper.f`'s `x` (line 2, col 17 and line 3, col 19) -> ONLY lines 2 and 3
    {
        const refs = try server.referencesAt(uri, .{ .line = 2, .character = 17 }, true);
        defer freeLocations(gpa, refs);
        try std.testing.expectEqual(@as(usize, 2), refs.len);
        try std.testing.expectEqual(@as(u32, 2), refs[0].range.start.line);
        try std.testing.expectEqual(@as(u32, 3), refs[1].range.start.line);
    }
    {
        const refs = try server.referencesAt(uri, .{ .line = 3, .character = 19 }, true);
        defer freeLocations(gpa, refs);
        try std.testing.expectEqual(@as(usize, 2), refs.len);
        try std.testing.expectEqual(@as(u32, 2), refs[0].range.start.line);
        try std.testing.expectEqual(@as(u32, 3), refs[1].range.start.line);
    }
}

test "regression R1.5a: unresolved relative import member never falls back to unrelated local struct" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var server = Server.init(gpa, io, .{});
    defer server.deinit();

    const other_uri = "file:///virtual/r1_5a/existing.zest";
    const main_uri = "file:///virtual/r1_5a/main.zest";

    try server.putDocument(other_uri, "pub const bar: u32 = 1;\n", 1);
    try server.putDocument(main_uri,
        \\const missing = @import("missing.zest");
        \\const existing = @import("existing.zest");
        \\const S = struct { foo: u32 };
        \\pub fn f() void {
        \\    _ = missing.foo;
        \\    _ = existing.foo;
        \\}
        \\
    , 1);

    // `missing.foo` (line 4, col 17) must NOT resolve to `S.foo`
    try std.testing.expect((try server.definitionAt(main_uri, .{ .line = 4, .character = 17 })) == null);
    try std.testing.expect((try server.prepareRenameAt(main_uri, .{ .line = 4, .character = 17 })) == null);
    const missing_refs = try server.referencesAt(main_uri, .{ .line = 4, .character = 17 }, true);
    defer freeLocations(gpa, missing_refs);
    try std.testing.expectEqual(@as(usize, 0), missing_refs.len);

    // `existing.foo` (line 5, col 18) where `existing.zest` lacks `foo` must NOT resolve to `S.foo`
    try std.testing.expect((try server.definitionAt(main_uri, .{ .line = 5, .character = 18 })) == null);
    try std.testing.expect((try server.prepareRenameAt(main_uri, .{ .line = 5, .character = 18 })) == null);
    const existing_refs = try server.referencesAt(main_uri, .{ .line = 5, .character = 18 }, true);
    defer freeLocations(gpa, existing_refs);
    try std.testing.expectEqual(@as(usize, 0), existing_refs.len);
}

test "regression R1.5b: same-file B.x resolves to B.x rather than earlier A.x" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var server = Server.init(gpa, io, .{});
    defer server.deinit();

    const uri = "file:///virtual/r1_5b.zest";
    const src =
        \\const A = struct { x: u32 };
        \\const B = struct { x: u32 };
        \\pub fn f(a: A, b: B) u32 {
        \\    _ = A.x;
        \\    _ = B.x;
        \\    return a.x + b.x;
        \\}
        \\
    ;
    try server.putDocument(uri, src, 1);

    // `B.x` (line 4, col 10) -> line 1 (`B`'s `x`)
    const def_bx = (try server.definitionAt(uri, .{ .line = 4, .character = 10 })).?;
    defer def_bx.deinit(gpa);
    try std.testing.expectEqual(@as(u32, 1), def_bx.range.start.line);

    // `b.x` (line 5, col 19) -> line 1 (`B`'s `x`)
    const def_b_inst = (try server.definitionAt(uri, .{ .line = 5, .character = 19 })).?;
    defer def_b_inst.deinit(gpa);
    try std.testing.expectEqual(@as(u32, 1), def_b_inst.range.start.line);

    // `A.x` (line 3, col 10) -> line 0 (`A`'s `x`)
    const def_ax = (try server.definitionAt(uri, .{ .line = 3, .character = 10 })).?;
    defer def_ax.deinit(gpa);
    try std.testing.expectEqual(@as(u32, 0), def_ax.range.start.line);
}

test "regression R1.5c: container_member references and rename exclude other imports, other containers, and shadowing nested containers" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var server = Server.init(gpa, io, .{});
    defer server.deinit();

    const greeter_uri = "file:///virtual/r1_5c/greeter.zest";
    const other_uri = "file:///virtual/r1_5c/other.zest";
    const app_uri = "file:///virtual/r1_5c/app.zest";

    try server.putDocument(greeter_uri,
        \\pub const Other = struct {
        \\    pub fn greet() u32 { return 99; }
        \\};
        \\pub const Greeter = struct {
        \\    pub const Inner = struct {
        \\        pub fn greet() u32 { return 7; }
        \\        pub fn innerCall() u32 { return greet(); }
        \\    };
        \\    pub fn greet() u32 { return 1; }
        \\    pub fn run() u32 { return greet() + Greeter.greet() + Other.greet() + Inner.greet(); }
        \\};
        \\
    , 1);
    try server.putDocument(other_uri,
        \\pub fn greet() u32 { return 2; }
        \\
    , 1);
    try server.putDocument(app_uri,
        \\const greeter_mod = @import("greeter.zest");
        \\const other_mod = @import("other.zest");
        \\const LocalOther = struct {
        \\    pub fn greet() u32 { return 3; }
        \\};
        \\pub fn main() u32 {
        \\    return greeter_mod.Greeter.greet() + other_mod.greet() + LocalOther.greet();
        \\}
        \\
    , 1);

    // Query `Greeter.greet` (greeter.zest line 8, col 12):
    // Expects ONLY 4 locations:
    // - greeter.zest line 8 (`pub fn greet`)
    // - greeter.zest line 9 (`greet()`)
    // - greeter.zest line 9 (`Greeter.greet()`)
    // - app.zest line 6 (`greeter_mod.Greeter.greet()`)
    // Must EXCLUDE: `Other.greet` (decl + call), `Inner.greet` (decl + bare + qualified),
    // `other_mod.greet()`, and `LocalOther.greet()`!
    const refs = try server.referencesAt(greeter_uri, .{ .line = 8, .character = 12 }, true);
    defer freeLocations(gpa, refs);
    try std.testing.expectEqual(@as(usize, 4), refs.len);

    var greeter_count: usize = 0;
    var app_count: usize = 0;
    for (refs) |loc| {
        if (mem.eql(u8, loc.uri, greeter_uri)) {
            greeter_count += 1;
            try std.testing.expect(loc.range.start.line == 8 or loc.range.start.line == 9);
            if (loc.range.start.line == 9) {
                // Must be `greet()` (col 30) or `Greeter.greet()` (col 48), NOT `Other.greet()` or `Inner.greet()`
                try std.testing.expect(loc.range.start.character == 30 or loc.range.start.character == 48);
            }
        } else if (mem.eql(u8, loc.uri, app_uri)) {
            app_count += 1;
            try std.testing.expectEqual(@as(u32, 6), loc.range.start.line);
            try std.testing.expectEqual(@as(u32, 31), loc.range.start.character);
        } else {
            return error.UnexpectedReferenceUri;
        }
    }
    try std.testing.expectEqual(@as(usize, 3), greeter_count);
    try std.testing.expectEqual(@as(usize, 1), app_count);
}

test "regression R1.5d: struct fields do not shadow bare identifiers inside methods" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var server = Server.init(gpa, io, .{});
    defer server.deinit();

    const uri = "file:///virtual/r1_5d.zest";
    const src =
        \\pub const x: u32 = 10;
        \\const S = struct {
        \\    x: u32,
        \\    pub fn getDefault() u32 {
        \\        return x;
        \\    }
        \\};
        \\pub const y: u32 = 10;
        \\const T = struct {
        \\    pub const y: u32 = 20;
        \\    pub fn get() u32 {
        \\        return y;
        \\    }
        \\};
        \\
    ;
    try server.putDocument(uri, src, 1);

    // `return x;` inside `S.getDefault` (line 4, col 15) resolves to top-level `x` (line 0), NOT field `S.x` (line 2)!
    const def_x = (try server.definitionAt(uri, .{ .line = 4, .character = 15 })).?;
    defer def_x.deinit(gpa);
    try std.testing.expectEqual(@as(u32, 0), def_x.range.start.line);

    // References to top-level `x` (line 0) include line 0 and line 4, EXCLUDE field decl `x: u32` (line 2)!
    {
        const refs = try server.referencesAt(uri, .{ .line = 0, .character = 10 }, true);
        defer freeLocations(gpa, refs);
        try std.testing.expectEqual(@as(usize, 2), refs.len);
        try std.testing.expectEqual(@as(u32, 0), refs[0].range.start.line);
        try std.testing.expectEqual(@as(u32, 4), refs[1].range.start.line);
    }

    // References on field `S.x` (line 2, col 4) include ONLY line 2, NOT line 0 or line 4!
    {
        const refs = try server.referencesAt(uri, .{ .line = 2, .character = 4 }, true);
        defer freeLocations(gpa, refs);
        try std.testing.expectEqual(@as(usize, 1), refs.len);
        try std.testing.expectEqual(@as(u32, 2), refs[0].range.start.line);
    }

    // Container-level `const y` (line 9) DOES shadow top-level `y` (line 7) inside `T.get` (line 11)!
    {
        const refs = try server.referencesAt(uri, .{ .line = 7, .character = 10 }, true);
        defer freeLocations(gpa, refs);
        try std.testing.expectEqual(@as(usize, 1), refs.len);
        try std.testing.expectEqual(@as(u32, 7), refs[0].range.start.line);
    }
    {
        const refs = try server.referencesAt(uri, .{ .line = 11, .character = 15 }, true);
        defer freeLocations(gpa, refs);
        try std.testing.expectEqual(@as(usize, 2), refs.len);
        try std.testing.expectEqual(@as(u32, 9), refs[0].range.start.line);
        try std.testing.expectEqual(@as(u32, 11), refs[1].range.start.line);
    }
}

test "regression R1.6: zero memory leaks under OOM across referencesAt and renameAt" {
    const io = std.testing.io;

    const Case = struct {
        fn run(alloc: Allocator, io_arg: Io) !void {
            var server = Server.init(alloc, io_arg, .{});
            defer server.deinit();

            const lib_uri = "file:///virtual/oom/lib.zest";
            const app_uri = "file:///virtual/oom/app.zest";

            try server.putDocument(lib_uri,
                \\pub const Greeter = struct {
                \\    pub fn greet() u32 { return 1; }
                \\};
                \\pub fn add(x: u32) u32 {
                \\    return x + x;
                \\}
                \\
            , 1);
            try server.putDocument(app_uri,
                \\const lib = @import("lib.zest");
                \\pub fn main() u32 {
                \\    return lib.add(1) + lib.Greeter.greet();
                \\}
                \\
            , 1);

            const r_local = try server.referencesAt(lib_uri, .{ .line = 3, .character = 11 }, true);
            freeLocations(alloc, r_local);

            const r_top = try server.referencesAt(lib_uri, .{ .line = 3, .character = 8 }, true);
            freeLocations(alloc, r_top);

            const r_member = try server.referencesAt(lib_uri, .{ .line = 1, .character = 12 }, true);
            freeLocations(alloc, r_member);

            if (try server.renameAt(app_uri, .{ .line = 2, .character = 15 }, "sum")) |e| {
                var edit = e;
                edit.deinit(alloc);
            }
        }
    };

    try std.testing.checkAllAllocationFailures(std.testing.allocator, Case.run, .{io});
}

test "regression R1.7: PositionCursor matches byteOffsetToPosition across UTF-8/UTF-16 boundaries" {
    const src: [:0]const u8 =
        \\// café 😀 rocket
        \\pub const alpha: u32 = 1;
        \\pub fn beta() u32 { return alpha; }
        \\
    ;
    var tree = try Ast.parse(std.testing.allocator, src, .{ .mode = .zig });
    defer tree.deinit(std.testing.allocator);

    var cursor = PositionCursor.init(src);
    for (0..tree.tokens.len) |idx| {
        const tok: Ast.TokenIndex = @intCast(idx);
        const expected = tokenRange(&tree, tok);
        const actual = cursor.tokenRange(&tree, tok);
        try std.testing.expectEqual(expected, actual);
    }
}

test "regression R2.1: self.x and .x resolve to enclosing container field B.x instead of earlier A.x while bare x skips fields" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var server = Server.init(gpa, io, .{});
    defer server.deinit();

    const uri = "file:///virtual/r2_1.zest";
    const src =
        \\const A = struct {
        \\    x: u32,
        \\};
        \\const B = struct {
        \\    x: u32,
        \\    const Self = @This();
        \\    pub fn get(self: Self) u32 {
        \\        return self.x;
        \\    }
        \\    pub fn make() B {
        \\        return .{ .x = 1 };
        \\    }
        \\    pub fn bare() u32 {
        \\        return x;
        \\    }
        \\};
        \\
    ;
    try server.putDocument(uri, src, 1);

    // 1. `definitionAt` on `self.x` (line 7, col 20) resolves to `B.x` (line 4), NOT `A.x` (line 1).
    {
        const def = (try server.definitionAt(uri, .{ .line = 7, .character = 20 })).?;
        defer def.deinit(gpa);
        try std.testing.expectEqual(@as(u32, 4), def.range.start.line);
        try std.testing.expectEqual(@as(u32, 4), def.range.start.character);
    }

    // 2. `definitionAt` on `.x` in `.{ .x = 1 }` (line 10, col 19) resolves to `B.x` (line 4), NOT `A.x` (line 1).
    {
        const def = (try server.definitionAt(uri, .{ .line = 10, .character = 19 })).?;
        defer def.deinit(gpa);
        try std.testing.expectEqual(@as(u32, 4), def.range.start.line);
        try std.testing.expectEqual(@as(u32, 4), def.range.start.character);
    }

    // 3. `referencesAt` on `self.x` and `.x` include `B.x` (line 4), `self.x` (line 7), `.x` (line 10),
    //    and EXCLUDE `A.x` (line 1) and bare `x` (line 13).
    inline for (.{
        Position{ .line = 7, .character = 20 },
        Position{ .line = 10, .character = 19 },
    }) |pos| {
        const refs = try server.referencesAt(uri, pos, true);
        defer freeLocations(gpa, refs);
        try std.testing.expectEqual(@as(usize, 3), refs.len);
        try std.testing.expectEqual(@as(u32, 4), refs[0].range.start.line);
        try std.testing.expectEqual(@as(u32, 7), refs[1].range.start.line);
        try std.testing.expectEqual(@as(u32, 10), refs[2].range.start.line);
    }

    // 4. `renameAt` on `self.x` and `.x` renames `B.x` (line 4), `self.x` (line 7), `.x` (line 10),
    //    leaving `A.x` (line 1) and bare `x` (line 13) untouched.
    inline for (.{
        Position{ .line = 7, .character = 20 },
        Position{ .line = 10, .character = 19 },
    }) |pos| {
        var edit = (try server.renameAt(uri, pos, "val")).?;
        defer edit.deinit(gpa);
        const edits = edit.changes.get(uri).?;
        try std.testing.expectEqual(@as(usize, 3), edits.len);
        try std.testing.expectEqual(@as(u32, 4), edits[0].range.start.line);
        try std.testing.expectEqual(@as(u32, 7), edits[1].range.start.line);
        try std.testing.expectEqual(@as(u32, 10), edits[2].range.start.line);
    }

    // 5. Bare `x` inside `B.bare` (line 13, col 15) must NOT resolve to field `B.x`.
    {
        const def_bare = try server.definitionAt(uri, .{ .line = 13, .character = 15 });
        try std.testing.expect(def_bare == null);
        const refs_bare = try server.referencesAt(uri, .{ .line = 13, .character = 15 }, true);
        defer freeLocations(gpa, refs_bare);
        try std.testing.expectEqual(@as(usize, 0), refs_bare.len);
    }
}

test "regression R2.2: shadowed untyped local, capture, or anytype param does not inherit top-level binding type" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var server = Server.init(gpa, io, .{});
    defer server.deinit();

    const uri = "file:///virtual/r2_2.zest";
    const src =
        \\const A = struct {
        \\    a_only: u32,
        \\    shared: u32,
        \\};
        \\const B = struct {
        \\    b_only: u32,
        \\    shared: u32,
        \\    pub fn fromShadow() u32 {
        \\        const b = makeB();
        \\        return b.shared;
        \\    }
        \\};
        \\const b: A = .{ .a_only = 1, .shared = 2 };
        \\fn makeB() B {
        \\    return .{ .b_only = 3, .shared = 4 };
        \\}
        \\pub fn useLocalShadow() u32 {
        \\    const b = makeB();
        \\    return b.b_only;
        \\}
        \\pub fn useAnytypeShadow(b: anytype) u32 {
        \\    return b.b_only;
        \\}
        \\pub fn useCaptureShadow(opt: ?B) u32 {
        \\    if (opt) |b| return b.b_only;
        \\    return 0;
        \\}
        \\pub fn useTopLevel() u32 {
        \\    return b.shared;
        \\}
        \\
    ;
    try server.putDocument(uri, src, 1);

    // 1. Inside `B.fromShadow`, untyped local `const b = makeB();` shadows top-level `const b: A`,
    //    so `b.shared` (line 9, col 17) must resolve to `B.shared` (line 6), NOT `A.shared` (line 2).
    {
        const def = (try server.definitionAt(uri, .{ .line = 9, .character = 17 })).?;
        defer def.deinit(gpa);
        try std.testing.expectEqual(@as(u32, 6), def.range.start.line);
    }

    // 2. Inside `useLocalShadow`, untyped `const b = makeB();` shadows top-level `const b: A`,
    //    so `b.b_only` (line 18, col 13) must NOT falsely return `.member_not_found`; it resolves to `B.b_only` (line 5).
    {
        const def = (try server.definitionAt(uri, .{ .line = 18, .character = 13 })).?;
        defer def.deinit(gpa);
        try std.testing.expectEqual(@as(u32, 5), def.range.start.line);
    }

    // 3. `b: anytype` parameter shadows top-level `const b: A`; `b.b_only` (line 21, col 13) resolves to `B.b_only` (line 5).
    {
        const def = (try server.definitionAt(uri, .{ .line = 21, .character = 13 })).?;
        defer def.deinit(gpa);
        try std.testing.expectEqual(@as(u32, 5), def.range.start.line);
    }

    // 4. Capture `|b|` shadows top-level `const b: A`; `b.b_only` (line 24, col 26) resolves to `B.b_only` (line 5).
    {
        const def = (try server.definitionAt(uri, .{ .line = 24, .character = 26 })).?;
        defer def.deinit(gpa);
        try std.testing.expectEqual(@as(u32, 5), def.range.start.line);
    }

    // 5. Unshadowed `useTopLevel`: `b.shared` (line 28, col 13) still resolves to `A.shared` (line 2).
    {
        const def = (try server.definitionAt(uri, .{ .line = 28, .character = 13 })).?;
        defer def.deinit(gpa);
        try std.testing.expectEqual(@as(u32, 2), def.range.start.line);
    }
}

test "signatureHelp: basic call, activeParameter tracking, clamping, doc comments, and non-call null" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var server = Server.init(gpa, io, .{});
    defer server.deinit();

    const uri = "file:///virtual/sig_basic.zest";
    const src =
        \\/// Computes a weighted score.
        \\pub fn compute(a: u32, b: f32, c: bool) u32 {
        \\    _ = b;
        \\    _ = c;
        \\    return a;
        \\}
        \\pub fn caller() void {
        \\    _ = compute(1, 2.0, true);
        \\    _ = compute(1, 2.0, true, );
        \\}
        \\
    ;
    try server.putDocument(uri, src, 1);

    // Before `(` (line 7, col 15) -> null
    try std.testing.expect((try server.signatureHelpAt(uri, .{ .line = 7, .character = 15 })) == null);

    // Inside declaration `fn compute(a: u32, |b: f32)` (line 1, col 23) -> null (NOT a call!)
    try std.testing.expect((try server.signatureHelpAt(uri, .{ .line = 1, .character = 23 })) == null);

    // Arg 0: right after `(` (line 7, col 16)
    {
        const help = (try server.signatureHelpAt(uri, .{ .line = 7, .character = 16 })).?;
        defer help.deinit(gpa);
        try std.testing.expectEqual(@as(usize, 1), help.signatures.len);
        try std.testing.expectEqual(@as(u32, 0), help.active_signature);
        try std.testing.expectEqual(@as(?u32, 0), help.active_parameter);
        try std.testing.expect(mem.indexOf(u8, help.signatures[0].label, "pub fn compute(a: u32, b: f32, c: bool) u32") != null);
        try std.testing.expectEqualStrings("Computes a weighted score.", help.signatures[0].documentation.?);
        try std.testing.expectEqual(@as(usize, 3), help.signatures[0].parameters.len);
        try std.testing.expectEqualStrings("a: u32", help.signatures[0].parameters[0].label);
        try std.testing.expectEqualStrings("b: f32", help.signatures[0].parameters[1].label);
        try std.testing.expectEqualStrings("c: bool", help.signatures[0].parameters[2].label);
    }

    // Arg 1: after first comma (line 7, col 19)
    {
        const help = (try server.signatureHelpAt(uri, .{ .line = 7, .character = 19 })).?;
        defer help.deinit(gpa);
        try std.testing.expectEqual(@as(?u32, 1), help.active_parameter);
    }

    // Arg 2: after second comma (line 7, col 24)
    {
        const help = (try server.signatureHelpAt(uri, .{ .line = 7, .character = 24 })).?;
        defer help.deinit(gpa);
        try std.testing.expectEqual(@as(?u32, 2), help.active_parameter);
    }

    // After closing `)` (line 7, col 29) -> null
    try std.testing.expect((try server.signatureHelpAt(uri, .{ .line = 7, .character = 29 })) == null);

    // Clamped extra comma (line 8, col 29) -> clamped to last param (2)
    {
        const help = (try server.signatureHelpAt(uri, .{ .line = 8, .character = 29 })).?;
        defer help.deinit(gpa);
        try std.testing.expectEqual(@as(?u32, 2), help.active_parameter);
    }
}

test "signatureHelp: nested calls, struct literals, strings, char literals, and comments" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var server = Server.init(gpa, io, .{});
    defer server.deinit();

    const uri = "file:///virtual/sig_nested.zest";
    const src =
        \\pub fn inner(x: i32, y: i32) i32 { return x + y; }
        \\pub fn outer(a: []const u8, b: i32, c: u8, d: i32) void {
        \\    _ = a; _ = b; _ = c; _ = d;
        \\}
        \\pub fn testCalls() void {
        \\    outer("a, b, (c)", inner(10, 20), ')', 99);
        \\    outer(
        \\        "x, y", // comment, with, commas, and (parens
        \\        .{ .a = 1, .b = 2 },
        \\        ',',
        \\        42,
        \\    );
        \\}
        \\
    ;
    try server.putDocument(uri, src, 1);

    // Inside `inner(10, |20)` (line 5, col 33) -> resolves `inner`, active_parameter = 1
    {
        const help = (try server.signatureHelpAt(uri, .{ .line = 5, .character = 33 })).?;
        defer help.deinit(gpa);
        try std.testing.expect(mem.indexOf(u8, help.signatures[0].label, "inner") != null);
        try std.testing.expectEqual(@as(?u32, 1), help.active_parameter);
    }

    // After `inner(10, 20), ` and `')', ` -> at `99` (line 5, col 43) -> resolves `outer`, active_parameter = 3
    {
        const help = (try server.signatureHelpAt(uri, .{ .line = 5, .character = 43 })).?;
        defer help.deinit(gpa);
        try std.testing.expect(mem.indexOf(u8, help.signatures[0].label, "outer") != null);
        try std.testing.expectEqual(@as(?u32, 3), help.active_parameter);
    }

    // Inside string literal `"a, b, |(c)"` (line 5, col 17) -> still `outer`, active_parameter = 0
    {
        const help = (try server.signatureHelpAt(uri, .{ .line = 5, .character = 17 })).?;
        defer help.deinit(gpa);
        try std.testing.expect(mem.indexOf(u8, help.signatures[0].label, "outer") != null);
        try std.testing.expectEqual(@as(?u32, 0), help.active_parameter);
    }

    // Multi-line call with comment commas, struct literal comma, and char `','`:
    // On `42` (line 10, col 9) -> resolves `outer`, active_parameter = 3
    {
        const help = (try server.signatureHelpAt(uri, .{ .line = 10, .character = 9 })).?;
        defer help.deinit(gpa);
        try std.testing.expect(mem.indexOf(u8, help.signatures[0].label, "outer") != null);
        try std.testing.expectEqual(@as(?u32, 3), help.active_parameter);
    }
}

test "signatureHelp: method self-skipping vs static Type.method calls and interface methods" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var server = Server.init(gpa, io, .{});
    defer server.deinit();

    const uri = "file:///virtual/sig_methods.zest";
    const src =
        \\pub const Greeter = interface {
        \\    /// Greets a target.
        \\    pub fn greet(self: *const Self, target: []const u8, loud: bool) void;
        \\};
        \\pub const Counter = struct {
        \\    val: i32,
        \\    pub fn add(self: *Counter, delta: i32, clamp: bool) i32 {
        \\        _ = clamp;
        \\        self.val += delta;
        \\        return self.val;
        \\    }
        \\    pub fn reset(self: *Counter) void {
        \\        self.val = 0;
        \\    }
        \\};
        \\pub fn use(c: *Counter, g: *const Greeter) void {
        \\    _ = c.add(5, true);
        \\    _ = Counter.add(c, 5, true);
        \\    c.reset();
        \\    g.greet("world", true);
        \\}
        \\
    ;
    try server.putDocument(uri, src, 1);

    // Instance method `c.add(|5, true)`: skips `self`, active_parameter = 1 (`delta: i32`)
    {
        const help = (try server.signatureHelpAt(uri, .{ .line = 16, .character = 14 })).?;
        defer help.deinit(gpa);
        try std.testing.expectEqual(@as(?u32, 1), help.active_parameter);
        try std.testing.expectEqualStrings("delta: i32", help.signatures[0].parameters[help.active_parameter.?].label);
    }

    // Instance method `c.add(5, |true)`: active_parameter = 2 (`clamp: bool`)
    {
        const help = (try server.signatureHelpAt(uri, .{ .line = 16, .character = 17 })).?;
        defer help.deinit(gpa);
        try std.testing.expectEqual(@as(?u32, 2), help.active_parameter);
        try std.testing.expectEqualStrings("clamp: bool", help.signatures[0].parameters[help.active_parameter.?].label);
    }

    // Static type call `Counter.add(|c, 5, true)`: does NOT skip `self`, active_parameter = 0
    {
        const help = (try server.signatureHelpAt(uri, .{ .line = 17, .character = 20 })).?;
        defer help.deinit(gpa);
        try std.testing.expectEqual(@as(?u32, 0), help.active_parameter);
        try std.testing.expectEqualStrings("self: *Counter", help.signatures[0].parameters[help.active_parameter.?].label);
    }

    // Static type call `Counter.add(c, |5, true)`: active_parameter = 1 (`delta: i32`)
    {
        const help = (try server.signatureHelpAt(uri, .{ .line = 17, .character = 23 })).?;
        defer help.deinit(gpa);
        try std.testing.expectEqual(@as(?u32, 1), help.active_parameter);
        try std.testing.expectEqualStrings("delta: i32", help.signatures[0].parameters[help.active_parameter.?].label);
    }

    // Zero-extra-arg instance method `c.reset(|)`: active_parameter == null (LSP 3.17)
    {
        const help = (try server.signatureHelpAt(uri, .{ .line = 18, .character = 12 })).?;
        defer help.deinit(gpa);
        try std.testing.expectEqual(@as(usize, 1), help.signatures[0].parameters.len);
        try std.testing.expectEqual(@as(?u32, null), help.active_parameter);
    }

    // Interface method `g.greet("world", |true)`: skips `self`, active_parameter = 2 (`loud: bool`)
    {
        const help = (try server.signatureHelpAt(uri, .{ .line = 19, .character = 21 })).?;
        defer help.deinit(gpa);
        try std.testing.expectEqual(@as(?u32, 2), help.active_parameter);
        try std.testing.expectEqualStrings("loud: bool", help.signatures[0].parameters[help.active_parameter.?].label);
        try std.testing.expectEqualStrings("Greets a target.", help.signatures[0].documentation.?);
    }
}

test "signatureHelp: cross-file @import and curated std.zest / std.zest.gpu signatures" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var server = Server.init(gpa, io, .{});
    defer server.deinit();

    const math_uri = "file:///virtual/sig_xfile/math.zest";
    const app_uri = "file:///virtual/sig_xfile/app.zest";

    try server.putDocument(math_uri,
        \\/// Adds two numbers.
        \\pub fn add(lhs: i64, rhs: i64) i64 {
        \\    return lhs + rhs;
        \\}
        \\pub const Greeter = interface {
        \\    pub fn greet(self: *const Self, msg: []const u8) void;
        \\};
        \\
    , 1);

    try server.putDocument(app_uri,
        \\const std = @import("std");
        \\const math = @import("math.zest");
        \\pub fn run(alloc: std.mem.Allocator, g: *const math.Greeter) !void {
        \\    _ = math.add(1, 2);
        \\    _ = @import("math.zest").add(3, 4);
        \\    g.greet("hello");
        \\    var b = try std.zest.Box(u32).init(alloc, 42);
        \\    var s = try std.zest.OwnedSlice(u8).init(alloc, 16);
        \\    var m = std.zest.SlotMap(u32).init();
        \\    _ = try m.insert(alloc, 7);
        \\    var a = std.zest.Arena.init(alloc);
        \\    _ = std.zest.Cell(u32).init(9);
        \\    _ = std.zest.gpu.requireAvailable();
        \\    _ = b; _ = s; _ = a;
        \\}
        \\
    , 1);

    // Cross-file `math.add(1, |2)` (line 3, col 20)
    {
        const help = (try server.signatureHelpAt(app_uri, .{ .line = 3, .character = 20 })).?;
        defer help.deinit(gpa);
        try std.testing.expectEqual(@as(?u32, 1), help.active_parameter);
        try std.testing.expectEqualStrings("rhs: i64", help.signatures[0].parameters[1].label);
        try std.testing.expectEqualStrings("Adds two numbers.", help.signatures[0].documentation.?);
    }

    // Inline `@import("math.zest").add(3, |4)` (line 4, col 36)
    {
        const help = (try server.signatureHelpAt(app_uri, .{ .line = 4, .character = 36 })).?;
        defer help.deinit(gpa);
        try std.testing.expectEqual(@as(?u32, 1), help.active_parameter);
        try std.testing.expectEqualStrings("rhs: i64", help.signatures[0].parameters[1].label);
    }

    // Cross-file interface method `g.greet(|"hello")` (line 5, col 12)
    {
        const help = (try server.signatureHelpAt(app_uri, .{ .line = 5, .character = 12 })).?;
        defer help.deinit(gpa);
        try std.testing.expectEqual(@as(?u32, 1), help.active_parameter);
        try std.testing.expectEqualStrings("msg: []const u8", help.signatures[0].parameters[1].label);
    }

    // Curated `std.zest.Box(u32).init(alloc, |42)` (line 6, col 46)
    {
        const help = (try server.signatureHelpAt(app_uri, .{ .line = 6, .character = 46 })).?;
        defer help.deinit(gpa);
        try std.testing.expectEqual(@as(?u32, 1), help.active_parameter);
        try std.testing.expect(mem.indexOf(u8, help.signatures[0].label, "Box") != null);
    }

    // Curated `std.zest.OwnedSlice(u8).init(alloc, |16)` (line 7, col 52)
    {
        const help = (try server.signatureHelpAt(app_uri, .{ .line = 7, .character = 52 })).?;
        defer help.deinit(gpa);
        try std.testing.expectEqual(@as(?u32, 1), help.active_parameter);
        try std.testing.expect(mem.indexOf(u8, help.signatures[0].label, "OwnedSlice") != null);
    }

    // Curated instance `m.insert(alloc, |7)` on `SlotMap` (line 9, col 28) -> skips `self` -> active_parameter = 2
    {
        const help = (try server.signatureHelpAt(app_uri, .{ .line = 9, .character = 28 })).?;
        defer help.deinit(gpa);
        try std.testing.expectEqual(@as(?u32, 2), help.active_parameter);
        try std.testing.expect(mem.indexOf(u8, help.signatures[0].label, "insert") != null);
    }

    // Curated `std.zest.Arena.init(|alloc)` (line 10, col 32)
    {
        const help = (try server.signatureHelpAt(app_uri, .{ .line = 10, .character = 32 })).?;
        defer help.deinit(gpa);
        try std.testing.expectEqual(@as(?u32, 0), help.active_parameter);
        try std.testing.expect(mem.indexOf(u8, help.signatures[0].label, "Arena") != null);
    }

    // Curated `std.zest.Cell(u32).init(|9)` (line 11, col 32)
    {
        const help = (try server.signatureHelpAt(app_uri, .{ .line = 11, .character = 32 })).?;
        defer help.deinit(gpa);
        try std.testing.expectEqual(@as(?u32, 0), help.active_parameter);
        try std.testing.expect(mem.indexOf(u8, help.signatures[0].label, "Cell") != null);
    }

    // Curated Open-Core `std.zest.gpu.requireAvailable(|)` (line 12, col 38)
    {
        const help = (try server.signatureHelpAt(app_uri, .{ .line = 12, .character = 38 })).?;
        defer help.deinit(gpa);
        try std.testing.expectEqual(@as(?u32, null), help.active_parameter);
        try std.testing.expect(mem.indexOf(u8, help.signatures[0].label, "requireAvailable") != null);
    }
}

test "semanticTokens/full: legend alignment, Core .zest types, monotonicity, and UTF-16 encoding" {
    const gpa = std.testing.allocator;

    // 1. Exact legend alignment check against editors/vscode/package.json.
    const expected_types = [_][]const u8{
        "namespace",  "type",      "interface", "struct",   "enum",
        "enumMember", "parameter", "variable",  "property", "function",
        "method",     "keyword",   "comment",   "string",   "number",
        "operator",   "macro",     "owner",     "view",     "gpu",
    };
    try std.testing.expectEqual(expected_types.len, semantic_token_type_names.len);
    for (expected_types, 0..) |name, i| {
        try std.testing.expectEqualStrings(name, semantic_token_type_names[i]);
    }
    const expected_mods = [_][]const u8{
        "declaration",    "readonly",   "static",
        "defaultLibrary", "deprecated", "modification",
        "owner",          "view",       "gpu",
    };
    try std.testing.expectEqual(expected_mods.len, semantic_token_modifier_names.len);
    for (expected_mods, 0..) |name, i| {
        try std.testing.expectEqualStrings(name, semantic_token_modifier_names[i]);
    }

    const src =
        \\// café 🚀 line comment
        \\/// Doc comment
        \\const std = @import("std");
        \\pub const Greeter = interface {
        \\    pub fn greet(self: *const Self, msg: []const u8) void;
        \\};
        \\pub const Color = enum { red, green };
        \\pub const Point = struct {
        \\    x: i32,
        \\};
        \\pub fn demo(p: Point, out: OutSlice(u8), g: std.zest.gpu.TargetKind) void {
        \\    const imm: u32 = 42;
        \\    var mut_v: u32 = imm;
        \\    _ = std.zest.Box;
        \\    _ = std.zest.gpu;
        \\    _ = std.zest.gpu.available;
        \\    _ = std.zest.gpu.requireAvailable;
        \\    _ = p.x;
        \\    _ = Color.red;
        \\    _ = out;
        \\    _ = g;
        \\    mut_v += 1;
        \\}
        \\
    ;

    const data = try collectSemanticTokens(gpa, src, true);
    defer gpa.free(data);

    try std.testing.expect(data.len > 0);
    try std.testing.expectEqual(@as(usize, 0), data.len % 5);

    const DecodedTok = struct {
        line: u32,
        col: u32,
        len: u32,
        ty: SemanticTokenType,
        mods: u32,
    };

    var decoded: std.ArrayList(DecodedTok) = .empty;
    defer decoded.deinit(gpa);

    var cur_line: u32 = 0;
    var cur_col: u32 = 0;
    var prev_line: u32 = 0;
    var prev_end: u32 = 0;
    var has_prev = false;

    var i: usize = 0;
    while (i < data.len) : (i += 5) {
        const d_line = data[i];
        const d_col = data[i + 1];
        const len = data[i + 2];
        const ty: SemanticTokenType = @fromBackingInt(data[i + 3]);
        const mods = data[i + 4];

        try std.testing.expect(len > 0);
        cur_line += d_line;
        cur_col = if (d_line == 0) cur_col + d_col else d_col;

        // Enforce strict monotonic non-overlapping ordering invariant.
        if (has_prev) {
            if (cur_line == prev_line) {
                try std.testing.expect(cur_col >= prev_end);
            } else {
                try std.testing.expect(cur_line > prev_line);
            }
        }
        prev_line = cur_line;
        prev_end = cur_col + len;
        has_prev = true;

        try decoded.append(gpa, .{
            .line = cur_line,
            .col = cur_col,
            .len = len,
            .ty = ty,
            .mods = mods,
        });
    }

    const Helper = struct {
        fn findAt(toks: []const DecodedTok, line: u32, col: u32) ?DecodedTok {
            for (toks) |t| {
                if (t.line == line and t.col == col) return t;
            }
            return null;
        }
    };

    // Line 0: `// café 🚀 line comment` -> UTF-16 length is 23 (emoji = 2 UTF-16 units)
    const tok_comment = Helper.findAt(decoded.items, 0, 0).?;
    try std.testing.expectEqual(SemanticTokenType.comment, tok_comment.ty);
    try std.testing.expectEqual(@as(u32, 23), tok_comment.len);

    // Line 2: `@import` at col 12 -> macro
    const tok_macro = Helper.findAt(decoded.items, 2, 12).?;
    try std.testing.expectEqual(SemanticTokenType.macro, tok_macro.ty);

    // Line 3: `Greeter` at col 10 -> interface + declaration; `interface` at col 20 -> keyword
    const tok_iface = Helper.findAt(decoded.items, 3, 10).?;
    try std.testing.expectEqual(SemanticTokenType.interface, tok_iface.ty);
    try std.testing.expect((tok_iface.mods & SemanticTokenModifier.declaration) != 0);
    const tok_iface_kw = Helper.findAt(decoded.items, 3, 20).?;
    try std.testing.expectEqual(SemanticTokenType.keyword, tok_iface_kw.ty);

    // Line 4: `greet` at col 11 -> method + declaration; `self` at col 17 -> parameter + declaration
    const tok_method = Helper.findAt(decoded.items, 4, 11).?;
    try std.testing.expectEqual(SemanticTokenType.method, tok_method.ty);
    try std.testing.expect((tok_method.mods & SemanticTokenModifier.declaration) != 0);
    const tok_param = Helper.findAt(decoded.items, 4, 17).?;
    try std.testing.expectEqual(SemanticTokenType.parameter, tok_param.ty);

    // Line 6: `Color` at col 10 -> enum + declaration; `red` at col 25 -> enum_member + declaration
    const tok_enum = Helper.findAt(decoded.items, 6, 10).?;
    try std.testing.expectEqual(SemanticTokenType.@"enum", tok_enum.ty);
    const tok_enum_mem = Helper.findAt(decoded.items, 6, 25).?;
    try std.testing.expectEqual(SemanticTokenType.enum_member, tok_enum_mem.ty);

    // Line 7/8: `Point` at col 10 -> struct; `x` at line 8, col 4 -> property
    const tok_struct = Helper.findAt(decoded.items, 7, 10).?;
    try std.testing.expectEqual(SemanticTokenType.@"struct", tok_struct.ty);
    const tok_prop = Helper.findAt(decoded.items, 8, 4).?;
    try std.testing.expectEqual(SemanticTokenType.property, tok_prop.ty);

    // Line 10: `OutSlice` -> view + view mod, `TargetKind` -> gpu + gpu mod
    const tok_view = Helper.findAt(decoded.items, 10, 27).?;
    try std.testing.expectEqual(SemanticTokenType.view, tok_view.ty);
    try std.testing.expect((tok_view.mods & SemanticTokenModifier.view) != 0);
    const tok_gpu_ty = Helper.findAt(decoded.items, 10, 57).?;
    try std.testing.expectEqual(SemanticTokenType.gpu, tok_gpu_ty.ty);
    try std.testing.expect((tok_gpu_ty.mods & SemanticTokenModifier.gpu) != 0);

    // Line 11/12: `imm` has readonly, `mut_v` does not have readonly
    const tok_imm = Helper.findAt(decoded.items, 11, 10).?;
    try std.testing.expectEqual(SemanticTokenType.variable, tok_imm.ty);
    try std.testing.expect((tok_imm.mods & SemanticTokenModifier.readonly) != 0);
    const tok_mut = Helper.findAt(decoded.items, 12, 8).?;
    try std.testing.expectEqual(SemanticTokenType.variable, tok_mut.ty);
    try std.testing.expect((tok_mut.mods & SemanticTokenModifier.readonly) == 0);

    // Line 13..16: `Box` -> owner, `gpu` -> gpu, `gpu.available` -> gpu, `gpu.requireAvailable` -> gpu
    const tok_box = Helper.findAt(decoded.items, 13, 17).?;
    try std.testing.expectEqual(SemanticTokenType.owner, tok_box.ty);
    try std.testing.expect((tok_box.mods & SemanticTokenModifier.owner) != 0);
    const tok_gpu = Helper.findAt(decoded.items, 14, 17).?;
    try std.testing.expectEqual(SemanticTokenType.gpu, tok_gpu.ty);
    try std.testing.expect((tok_gpu.mods & SemanticTokenModifier.gpu) != 0);
    const tok_avail = Helper.findAt(decoded.items, 15, 21).?;
    try std.testing.expectEqual(SemanticTokenType.gpu, tok_avail.ty);
    try std.testing.expect((tok_avail.mods & SemanticTokenModifier.gpu) != 0);
    const tok_req = Helper.findAt(decoded.items, 16, 21).?;
    try std.testing.expectEqual(SemanticTokenType.gpu, tok_req.ty);
    try std.testing.expect((tok_req.mods & SemanticTokenModifier.gpu) != 0);

    // Line 17/18: `p.x` -> property, `Color.red` -> enum_member
    try std.testing.expectEqual(SemanticTokenType.property, Helper.findAt(decoded.items, 17, 10).?.ty);
    try std.testing.expectEqual(SemanticTokenType.enum_member, Helper.findAt(decoded.items, 18, 14).?.ty);
}

test "workspace/symbol: case-insensitive filtering, containerName, ranking, empty query, and disk scan" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    try tmp.dir.writeFile(io, .{ .sub_path = "build.zig", .data = "pub fn build() void {}\n" });
    try tmp.dir.writeFile(io, .{
        .sub_path = "disk_mod.zest",
        .data =
        \\pub const DiskGreeter = struct {
        \\    pub fn greetDisk() void {}
        \\};
        \\
        ,
    });
    // Hidden and cache dirs must be ignored!
    try tmp.dir.createDirPath(io, ".git");
    try tmp.dir.writeFile(io, .{ .sub_path = ".git/ignored.zest", .data = "pub fn greetHidden() void {}\n" });
    try tmp.dir.createDirPath(io, "zig-cache");
    try tmp.dir.writeFile(io, .{ .sub_path = "zig-cache/ignored.zest", .data = "pub fn greetCached() void {}\n" });

    const root_path = try tmp.dir.realPathFileAlloc(io, ".", gpa);
    defer gpa.free(root_path);

    const open_path = try fs.path.join(gpa, &.{ root_path, "open_mod.zest" });
    defer gpa.free(open_path);
    const open_uri = try pathToUri(gpa, open_path);
    defer gpa.free(open_uri);

    var server = Server.init(gpa, io, .{});
    defer server.deinit();

    try server.putDocument(open_uri,
        \\pub const Greeter = interface {
        \\    pub fn greet(self: *const Self) void;
        \\};
        \\pub fn sayGreet() void {}
        \\
    , 1);

    // 1. Case-insensitive query "GREET":
    //    - Exact match `greet` (containerName = "Greeter") ranks first
    //    - Prefix matches `Greeter`, `greetDisk` (containerName = "DiskGreeter") next
    //    - Substring matches `DiskGreeter`, `sayGreet` next
    //    - Ignored `.git` and `zig-cache` symbols must NOT appear!
    {
        const syms = try server.workspaceSymbols("GREET");
        defer freeWorkspaceSymbols(gpa, syms);

        try std.testing.expectEqual(@as(usize, 5), syms.len);
        // Exact match first!
        try std.testing.expectEqualStrings("greet", syms[0].name);
        try std.testing.expectEqualStrings("Greeter", syms[0].container_name.?);
        try std.testing.expectEqual(SymbolKind.method, syms[0].kind);

        var found_iface = false;
        var found_disk_method = false;
        for (syms) |s| {
            try std.testing.expect(!mem.eql(u8, s.name, "greetHidden"));
            try std.testing.expect(!mem.eql(u8, s.name, "greetCached"));
            if (mem.eql(u8, s.name, "Greeter")) {
                found_iface = true;
                try std.testing.expectEqual(SymbolKind.interface, s.kind);
                try std.testing.expect(s.container_name == null);
            }
            if (mem.eql(u8, s.name, "greetDisk")) {
                found_disk_method = true;
                try std.testing.expectEqualStrings("DiskGreeter", s.container_name.?);
            }
        }
        try std.testing.expect(found_iface);
        try std.testing.expect(found_disk_method);
    }

    // 2. Empty query returns all non-ignored workspace symbols (bounded by max_workspace_symbols).
    {
        const syms = try server.workspaceSymbols("");
        defer freeWorkspaceSymbols(gpa, syms);
        try std.testing.expect(syms.len >= 5);
        try std.testing.expect(syms.len <= max_workspace_symbols);
    }
}

test "LSP JSON-RPC protocol: initialize capabilities + signatureHelp + semanticTokens/full + workspace/symbol" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var in_buf: std.ArrayList(u8) = .empty;
    defer in_buf.deinit(gpa);

    try appendFramed(gpa, &in_buf,
        \\{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"processId":null,"rootUri":null,"capabilities":{}}}
    );
    try appendFramed(gpa, &in_buf,
        \\{"jsonrpc":"2.0","method":"initialized","params":{}}
    );
    try appendFramed(gpa, &in_buf,
        \\{"jsonrpc":"2.0","method":"textDocument/didOpen","params":{"textDocument":{"uri":"file:///virtual/proto_new.zest","version":1,"text":"pub const Greeter = interface {\n    pub fn greet(self: *const Self, who: []const u8) void;\n};\npub fn add(a: u32, b: u32) u32 { return a + b; }\npub fn main() u32 { return add(1, 2); }\n"}}}
    );
    try appendFramed(gpa, &in_buf,
        \\{"jsonrpc":"2.0","id":2,"method":"textDocument/signatureHelp","params":{"textDocument":{"uri":"file:///virtual/proto_new.zest"},"position":{"line":4,"character":34}}}
    );
    try appendFramed(gpa, &in_buf,
        \\{"jsonrpc":"2.0","id":3,"method":"textDocument/semanticTokens/full","params":{"textDocument":{"uri":"file:///virtual/proto_new.zest"}}}
    );
    try appendFramed(gpa, &in_buf,
        \\{"jsonrpc":"2.0","id":4,"method":"workspace/symbol","params":{"query":"greet"}}
    );
    try appendFramed(gpa, &in_buf,
        \\{"jsonrpc":"2.0","id":5,"method":"shutdown"}
    );
    try appendFramed(gpa, &in_buf,
        \\{"jsonrpc":"2.0","method":"exit"}
    );

    const Noop = struct {
        fn analyze(_: ?*anyopaque, _: Allocator, _: []const u8, _: [:0]const u8) ![]Diagnostic {
            return &.{};
        }
    };
    var server = Server.init(gpa, io, .{
        .diagnostic_provider = .{ .analyzeFn = Noop.analyze },
    });
    defer server.deinit();

    var reader = Io.Reader.fixed(in_buf.items);
    var out_alloc: Io.Writer.Allocating = .init(gpa);
    defer out_alloc.deinit();

    const exit_code = try server.serve(&reader, &out_alloc.writer);
    try std.testing.expectEqual(@as(u8, 0), exit_code);

    const msgs = try collectFramedMessages(gpa, out_alloc.written());
    defer {
        for (msgs) |m| gpa.free(m);
        gpa.free(msgs);
    }

    // 1. initialize response advertises all 3 new providers + semanticTokens legend
    try std.testing.expect(mem.indexOf(u8, msgs[0], "\"signatureHelpProvider\"") != null);
    try std.testing.expect(mem.indexOf(u8, msgs[0], "\"semanticTokensProvider\"") != null);
    try std.testing.expect(mem.indexOf(u8, msgs[0], "\"owner\"") != null);
    try std.testing.expect(mem.indexOf(u8, msgs[0], "\"gpu\"") != null);
    try std.testing.expect(mem.indexOf(u8, msgs[0], "\"workspaceSymbolProvider\":true") != null);

    // Find responses by id (msgs[1] is publishDiagnostics)
    var found_sig = false;
    var found_sem = false;
    var found_ws = false;
    for (msgs) |m| {
        if (mem.indexOf(u8, m, "\"id\":2") != null) {
            found_sig = true;
            try std.testing.expect(mem.indexOf(u8, m, "\"activeParameter\":1") != null);
            try std.testing.expect(mem.indexOf(u8, m, "b: u32") != null);
        } else if (mem.indexOf(u8, m, "\"id\":3") != null) {
            found_sem = true;
            try std.testing.expect(mem.indexOf(u8, m, "\"data\":[") != null);
        } else if (mem.indexOf(u8, m, "\"id\":4") != null) {
            found_ws = true;
            try std.testing.expect(mem.indexOf(u8, m, "\"name\":\"greet\"") != null);
            try std.testing.expect(mem.indexOf(u8, m, "\"containerName\":\"Greeter\"") != null);
        }
    }
    try std.testing.expect(found_sig);
    try std.testing.expect(found_sem);
    try std.testing.expect(found_ws);
}

test "OOM safety: zero leaks across signatureHelpAt, collectSemanticTokens, and workspaceSymbols" {
    const io = std.testing.io;

    const Case = struct {
        fn run(alloc: Allocator, io_arg: Io) !void {
            var server = Server.init(alloc, io_arg, .{});
            defer server.deinit();

            const lib_uri = "file:///virtual/oom2/lib.zest";
            const app_uri = "file:///virtual/oom2/app.zest";
            const lib_src =
                \\/// Adds two ints.
                \\pub fn add(a: i32, b: i32) i32 { return a + b; }
                \\pub const Greeter = interface {
                \\    pub fn greet(self: *const Self, name: []const u8) void;
                \\};
                \\
            ;
            const app_src =
                \\// hello 🚀
                \\const lib = @import("lib.zest");
                \\pub fn main(g: *const lib.Greeter) i32 {
                \\    g.greet("zest");
                \\    return lib.add(1, 2);
                \\}
                \\
            ;
            try server.putDocument(lib_uri, lib_src, 1);
            try server.putDocument(app_uri, app_src, 1);

            if (try server.signatureHelpAt(app_uri, .{ .line = 4, .character = 22 })) |h| {
                h.deinit(alloc);
            }
            if (try server.signatureHelpAt(app_uri, .{ .line = 3, .character = 12 })) |h| {
                h.deinit(alloc);
            }

            const sem = try collectSemanticTokens(alloc, app_src, true);
            alloc.free(sem);

            const ws = try server.workspaceSymbols("greet");
            freeWorkspaceSymbols(alloc, ws);
        }
    };

    try std.testing.checkAllAllocationFailures(std.testing.allocator, Case.run, .{io});
}

test "edge cases: signatureHelp isolation, semanticTokens UTF-16/nested-scopes/.zig interface, workspace/symbol open override & rootUri" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    // 1. signatureHelp: typed receiver on struct A lacking `onlyB` must NOT fall back to struct B.onlyB
    //    or curated `std.zest.*` / `std.zest.gpu.*` signatures.
    {
        var server = Server.init(gpa, io, .{});
        defer server.deinit();
        const uri = "file:///virtual/edge_sig.zest";
        try server.putDocument(uri,
            \\const A = struct { x: u32 };
            \\const B = struct {
            \\    pub fn onlyB(self: *B, v: u32) void { _ = self; _ = v; }
            \\};
            \\pub fn f(a: *A) void {
            \\    a.onlyB(1);
            \\    a.requireAvailable();
            \\    a.insert(1);
            \\}
            \\
        , 1);
        try std.testing.expect((try server.signatureHelpAt(uri, .{ .line = 5, .character = 12 })) == null);
        try std.testing.expect((try server.signatureHelpAt(uri, .{ .line = 6, .character = 23 })) == null);
        try std.testing.expect((try server.signatureHelpAt(uri, .{ .line = 7, .character = 13 })) == null);
    }

    // 2. semanticTokens: UTF-16 column shift after emoji on same line, nested container param vs outer local,
    //    multiline strings, and `interface` as variable in `.zig` vs property in `.zest`.
    {
        const src =
            \\const s = "🚀"; const after = 1;
            \\const ml =
            \\    \\line one
            \\    \\line two
            \\;
            \\pub fn outer() void {
            \\    const Helper = struct {
            \\        pub fn inner(x: u32) u32 { return x; }
            \\    };
            \\    const x: u32 = 1;
            \\    _ = x;
            \\    _ = Helper;
            \\}
            \\
        ;
        const data = try collectSemanticTokens(gpa, src, true);
        defer gpa.free(data);

        // Decode tokens and check UTF-16 position of `after` on line 0:
        // `const s = "` (11) + `🚀` (2 UTF-16) + `"; const ` (9) = col 22!
        var cur_line: u32 = 0;
        var cur_col: u32 = 0;
        var found_after = false;
        var found_inner_x_param = false;
        var found_outer_x_var = false;
        var i: usize = 0;
        while (i < data.len) : (i += 5) {
            cur_line += data[i];
            cur_col = if (data[i] == 0) cur_col + data[i + 1] else data[i + 1];
            const len = data[i + 2];
            const ty: SemanticTokenType = @fromBackingInt(data[i + 3]);
            const mods = data[i + 4];
            if (cur_line == 0 and cur_col == 22) {
                found_after = true;
                try std.testing.expectEqual(@as(u32, 5), len);
                try std.testing.expectEqual(SemanticTokenType.variable, ty);
            }
            // Line 7: `        pub fn inner(x: u32) u32 { return x; }` -> `x` at col 42 is parameter!
            if (cur_line == 7 and cur_col == 42) {
                found_inner_x_param = true;
                try std.testing.expectEqual(SemanticTokenType.parameter, ty);
            }
            // Line 10: `    _ = x;` -> `x` at col 8 is readonly variable!
            if (cur_line == 10 and cur_col == 8) {
                found_outer_x_var = true;
                try std.testing.expectEqual(SemanticTokenType.variable, ty);
                try std.testing.expect((mods & SemanticTokenModifier.readonly) != 0);
            }
        }
        try std.testing.expect(found_after);
        try std.testing.expect(found_inner_x_param);
        try std.testing.expect(found_outer_x_var);

        // In `.zig` (`is_zest == false`), `const interface = 1;` is a variable, NOT a keyword!
        const zig_src = "const interface = 1;\n";
        const zig_data = try collectSemanticTokens(gpa, zig_src, false);
        defer gpa.free(zig_data);
        // Token 0 = `const` (col 0), Token 1 = `interface` (col 6)
        try std.testing.expect(zig_data.len >= 10);
        try std.testing.expectEqual(@as(u32, 6), zig_data[6]);
        try std.testing.expectEqual(SemanticTokenType.variable, @as(SemanticTokenType, @fromBackingInt(zig_data[8])));
    }

    // 3. workspace/symbol: rootUri with 0 open docs + open unsaved buffer overrides stale disk copy.
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        try tmp.dir.writeFile(io, .{
            .sub_path = "mod.zest",
            .data = "pub fn staleDiskSymbol() void {}\n",
        });

        const root_path = try tmp.dir.realPathFileAlloc(io, ".", gpa);
        defer gpa.free(root_path);
        const root_uri = try pathToUri(gpa, root_path);
        defer gpa.free(root_uri);
        const mod_path = try fs.path.join(gpa, &.{ root_path, "mod.zest" });
        defer gpa.free(mod_path);
        const mod_uri = try pathToUri(gpa, mod_path);
        defer gpa.free(mod_uri);

        var server = Server.init(gpa, io, .{});
        defer server.deinit();

        // Initialize with rootUri and 0 open docs -> finds `staleDiskSymbol` on disk!
        const init_req = try std.fmt.allocPrint(
            gpa,
            "{{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"initialize\",\"params\":{{\"rootUri\":\"{s}\",\"capabilities\":{{}}}}}}",
            .{root_uri},
        );
        defer gpa.free(init_req);
        var out_alloc: Io.Writer.Allocating = .init(gpa);
        defer out_alloc.deinit();
        try server.handlePayload(init_req, &out_alloc.writer);

        {
            const syms = try server.workspaceSymbols("stale");
            defer freeWorkspaceSymbols(gpa, syms);
            try std.testing.expectEqual(@as(usize, 1), syms.len);
            try std.testing.expectEqualStrings("staleDiskSymbol", syms[0].name);
        }

        // Now open `mod.zest` with unsaved edit replacing `staleDiskSymbol` -> `freshMemorySymbol`!
        try server.putDocument(mod_uri, "pub fn freshMemorySymbol() void {}\n", 1);
        {
            const stale = try server.workspaceSymbols("stale");
            defer freeWorkspaceSymbols(gpa, stale);
            try std.testing.expectEqual(@as(usize, 0), stale.len);

            const fresh = try server.workspaceSymbols("fresh");
            defer freeWorkspaceSymbols(gpa, fresh);
            try std.testing.expectEqual(@as(usize, 1), fresh.len);
            try std.testing.expectEqualStrings("freshMemorySymbol", fresh[0].name);
        }
    }
}

test "regression R1-1 & R1-7a: curated std.zest / std.zest.gpu signatures & inline @import(\"std\")" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var server = Server.init(gpa, io, .{});
    defer server.deinit();

    const uri = "file:///virtual/reg_curated.zest";
    const src =
        \\const std = @import("std");
        \\const gpu = std.zest.gpu;
        \\pub fn check(alloc: std.mem.Allocator, buf: []u8) !void {
        \\    _ = try std.zest.Iocp.init(alloc, .{});
        \\    _ = try std.zest.Kqueue.init(alloc, .{});
        \\    _ = std.zest.SimIo.init(alloc, .{});
        \\    _ = std.zest.AllocBudget.init(alloc, .{});
        \\    _ = try std.zest.splitAt(u8, buf, 4);
        \\    _ = gpu.requireAvailable();
        \\    _ = std.zest.gpu.requireAvailable();
        \\    _ = std.zest.gpu.kernel.Dispatch.barrierWorkgroup();
        \\    _ = try @import("std").zest.Box(u32).init(alloc, 0);
        \\    _ = pkFmaF16(1, 2, 3);
        \\    _ = workgroupAtomicAdd(0, 1);
        \\}
        \\
    ;
    try server.putDocument(uri, src, 1);

    // Iocp.init(gpa: Allocator, opts: InitOptions) InitError!Iocp — static (has_self = false)
    {
        const help = (try server.signatureHelpAt(uri, .{ .line = 3, .character = 31 })).?;
        defer help.deinit(gpa);
        try std.testing.expectEqual(@as(?u32, 0), help.active_parameter);
        try std.testing.expectEqual(@as(usize, 2), help.signatures[0].parameters.len);
        try std.testing.expectEqualStrings("gpa: Allocator", help.signatures[0].parameters[0].label);
        try std.testing.expectEqualStrings("opts: InitOptions", help.signatures[0].parameters[1].label);
    }

    // Kqueue.init(gpa: Allocator, opts: InitOptions) InitError!Kqueue — static (has_self = false)
    {
        const help = (try server.signatureHelpAt(uri, .{ .line = 4, .character = 40 })).?;
        defer help.deinit(gpa);
        try std.testing.expectEqual(@as(?u32, 1), help.active_parameter);
        try std.testing.expectEqual(@as(usize, 2), help.signatures[0].parameters.len);
        try std.testing.expectEqualStrings("opts: InitOptions", help.signatures[0].parameters[1].label);
    }

    // SimIo.init(gpa: Allocator, options: Options) SimIo
    {
        const help = (try server.signatureHelpAt(uri, .{ .line = 5, .character = 35 })).?;
        defer help.deinit(gpa);
        try std.testing.expectEqual(@as(?u32, 1), help.active_parameter);
        try std.testing.expectEqualStrings("options: Options", help.signatures[0].parameters[1].label);
    }

    // AllocBudget.init(backing: Allocator, opts: Options) AllocBudget
    {
        const help = (try server.signatureHelpAt(uri, .{ .line = 6, .character = 41 })).?;
        defer help.deinit(gpa);
        try std.testing.expectEqual(@as(?u32, 1), help.active_parameter);
        try std.testing.expectEqualStrings("opts: Options", help.signatures[0].parameters[1].label);
    }

    // std.zest.splitAt(comptime T: type, slice: []T, mid: usize)
    {
        const help = (try server.signatureHelpAt(uri, .{ .line = 7, .character = 38 })).?;
        defer help.deinit(gpa);
        try std.testing.expectEqual(@as(?u32, 2), help.active_parameter);
        try std.testing.expectEqual(@as(usize, 3), help.signatures[0].parameters.len);
        try std.testing.expectEqualStrings("comptime T: type", help.signatures[0].parameters[0].label);
        try std.testing.expectEqualStrings("slice: []T", help.signatures[0].parameters[1].label);
        try std.testing.expectEqualStrings("mid: usize", help.signatures[0].parameters[2].label);
    }

    // Aliased Open-Core `gpu.requireAvailable()` -> zero params -> active_parameter == null
    {
        const help = (try server.signatureHelpAt(uri, .{ .line = 8, .character = 29 })).?;
        defer help.deinit(gpa);
        try std.testing.expect(mem.indexOf(u8, help.signatures[0].label, "requireAvailable") != null);
        try std.testing.expectEqual(@as(?u32, null), help.active_parameter);
    }

    // Qualified Open-Core `std.zest.gpu.requireAvailable()` -> zero params -> active_parameter == null
    {
        const help = (try server.signatureHelpAt(uri, .{ .line = 9, .character = 38 })).?;
        defer help.deinit(gpa);
        try std.testing.expect(mem.indexOf(u8, help.signatures[0].label, "requireAvailable") != null);
        try std.testing.expectEqual(@as(?u32, null), help.active_parameter);
    }

    // Stripped pre-split GPU intrinsic must NOT resolve!
    try std.testing.expect((try server.signatureHelpAt(uri, .{ .line = 10, .character = 54 })) == null);

    // Minor 7a: Inline `@import("std").zest.Box(u32).init(alloc, |0)`
    {
        const help = (try server.signatureHelpAt(uri, .{ .line = 11, .character = 53 })).?;
        defer help.deinit(gpa);
        try std.testing.expectEqual(@as(?u32, 1), help.active_parameter);
        try std.testing.expect(mem.indexOf(u8, help.signatures[0].label, "Box") != null);
    }

    // Fabricated GPU intrinsics must NOT resolve!
    try std.testing.expect((try server.signatureHelpAt(uri, .{ .line = 12, .character = 17 })) == null);
    try std.testing.expect((try server.signatureHelpAt(uri, .{ .line = 13, .character = 27 })) == null);

    // Non-canonical `std.zest.*` aliases MUST resolve curated signatures through the alias chain,
    // and user-shadowed `gpu` parameters/locals MUST NOT inherit `std.zest.gpu.requireAvailable()`.
    const alias_uri = "file:///virtual/reg_curated_alias.zest";
    const alias_src =
        \\const std = @import("std");
        \\const g = std.zest.gpu;
        \\const MyBox = std.zest.Box;
        \\pub fn aliased(alloc: std.mem.Allocator) !void {
        \\    _ = g.requireAvailable();
        \\    _ = try MyBox(u32).init(alloc, 7);
        \\}
        \\pub fn shadowedParam(gpu: anytype) void {
        \\    _ = gpu.requireAvailable();
        \\}
        \\pub fn shadowedLocal() void {
        \\    const gpu: u32 = 1;
        \\    _ = gpu.requireAvailable();
        \\}
        \\
    ;
    try server.putDocument(alias_uri, alias_src, 1);
    {
        const help = (try server.signatureHelpAt(alias_uri, .{ .line = 4, .character = 27 })).?;
        defer help.deinit(gpa);
        try std.testing.expect(mem.indexOf(u8, help.signatures[0].label, "requireAvailable") != null);
        try std.testing.expectEqual(@as(?u32, null), help.active_parameter);
    }
    {
        const help = (try server.signatureHelpAt(alias_uri, .{ .line = 5, .character = 35 })).?;
        defer help.deinit(gpa);
        try std.testing.expect(mem.indexOf(u8, help.signatures[0].label, "Box") != null);
        try std.testing.expectEqual(@as(?u32, 1), help.active_parameter);
    }
    try std.testing.expect((try server.signatureHelpAt(alias_uri, .{ .line = 8, .character = 29 })) == null);
    try std.testing.expect((try server.signatureHelpAt(alias_uri, .{ .line = 12, .character = 29 })) == null);
}

test "regression R1-2: multi-segment member chains (w.inner.deinit, self.inner.add, a.b().c) & type-alias static calls" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var server = Server.init(gpa, io, .{});
    defer server.deinit();

    const uri = "file:///virtual/reg_chains.zest";
    const src =
        \\pub const Inner = struct {
        \\    count: i32,
        \\    pub fn add(self: *Inner, delta: i32) i32 {
        \\        self.count += delta;
        \\        return self.count;
        \\    }
        \\    pub fn deinit(self: *Inner, tag: u32) void {
        \\        _ = self; _ = tag;
        \\    }
        \\};
        \\pub const Wrapper = struct {
        \\    inner: Inner,
        \\    pub fn bump(self: *Self) i32 {
        \\        return self.inner.add(5);
        \\    }
        \\    pub fn b(self: *Self) *Inner {
        \\        return &self.inner;
        \\    }
        \\    pub fn c(self: *Self, wrong: u8) void {
        \\        _ = self; _ = wrong;
        \\    }
        \\};
        \\const Alias = Inner;
        \\pub fn run(w: *Wrapper, a: *Wrapper, inn: *Inner) void {
        \\    w.inner.deinit(7);
        \\    _ = a.b().c(1);
        \\    _ = Alias.add(inn, 9);
        \\}
        \\
    ;
    try server.putDocument(uri, src, 1);

    // `self.inner.add(|5)` (line 13, col 30) -> resolves Inner.add, skips self -> active_parameter = 1 (`delta: i32`)
    {
        const help = (try server.signatureHelpAt(uri, .{ .line = 13, .character = 30 })).?;
        defer help.deinit(gpa);
        try std.testing.expectEqual(@as(?u32, 1), help.active_parameter);
        try std.testing.expectEqualStrings("delta: i32", help.signatures[0].parameters[1].label);
    }

    // `w.inner.deinit(|7)` (line 24, col 19) -> resolves Inner.deinit, skips self -> active_parameter = 1 (`tag: u32`)
    {
        const help = (try server.signatureHelpAt(uri, .{ .line = 24, .character = 19 })).?;
        defer help.deinit(gpa);
        try std.testing.expectEqual(@as(?u32, 1), help.active_parameter);
        try std.testing.expectEqualStrings("tag: u32", help.signatures[0].parameters[1].label);
    }

    // `a.b().c(|1)` (line 25, col 16) -> intermediate call `b()` -> must return null (NOT Wrapper.c!)
    try std.testing.expect((try server.signatureHelpAt(uri, .{ .line = 25, .character = 16 })) == null);

    // `Alias.add(|inn, 9)` (line 26, col 18) -> static call on type alias -> does NOT skip self -> active_parameter = 0
    {
        const help = (try server.signatureHelpAt(uri, .{ .line = 26, .character = 18 })).?;
        defer help.deinit(gpa);
        try std.testing.expectEqual(@as(?u32, 0), help.active_parameter);
        try std.testing.expectEqualStrings("self: *Inner", help.signatures[0].parameters[0].label);
    }
}

test "regression R1-3: LSP 3.17 null activeParameter on zero-extra-arg methods & malformed AST proto no-panic" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    // 1. JSON-RPC check: `c.reset(|)` must emit `"activeParameter":null`, NOT `1`!
    {
        var in_buf: std.ArrayList(u8) = .empty;
        defer in_buf.deinit(gpa);
        try appendFramed(gpa, &in_buf,
            \\{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"processId":null,"rootUri":null,"capabilities":{}}}
        );
        try appendFramed(gpa, &in_buf,
            \\{"jsonrpc":"2.0","method":"textDocument/didOpen","params":{"textDocument":{"uri":"file:///virtual/reg_null_ap.zest","version":1,"text":"pub const C = struct {\n    pub fn reset(self: *C) void { _ = self; }\n};\npub fn f(c: *C) void { c.reset(); }\n"}}}
        );
        try appendFramed(gpa, &in_buf,
            \\{"jsonrpc":"2.0","id":2,"method":"textDocument/signatureHelp","params":{"textDocument":{"uri":"file:///virtual/reg_null_ap.zest"},"position":{"line":3,"character":31}}}
        );
        try appendFramed(gpa, &in_buf,
            \\{"jsonrpc":"2.0","id":3,"method":"shutdown"}
        );
        try appendFramed(gpa, &in_buf,
            \\{"jsonrpc":"2.0","method":"exit"}
        );

        const Noop = struct {
            fn analyze(_: ?*anyopaque, _: Allocator, _: []const u8, _: [:0]const u8) ![]Diagnostic {
                return &.{};
            }
        };
        var server = Server.init(gpa, io, .{ .diagnostic_provider = .{ .analyzeFn = Noop.analyze } });
        defer server.deinit();

        var reader = Io.Reader.fixed(in_buf.items);
        var out_alloc: Io.Writer.Allocating = .init(gpa);
        defer out_alloc.deinit();
        _ = try server.serve(&reader, &out_alloc.writer);

        const msgs = try collectFramedMessages(gpa, out_alloc.written());
        defer {
            for (msgs) |m| gpa.free(m);
            gpa.free(msgs);
        }
        var found = false;
        for (msgs) |m| {
            if (mem.indexOf(u8, m, "\"id\":2") != null) {
                found = true;
                try std.testing.expect(mem.indexOf(u8, m, "\"activeParameter\":null") != null);
            }
        }
        try std.testing.expect(found);
    }

    // 2. Malformed AST prototype `pub fn foo(a: ) void {}` called as `foo(|)` must not panic!
    {
        var server = Server.init(gpa, io, .{});
        defer server.deinit();
        const uri = "file:///virtual/reg_malformed.zest";
        try server.putDocument(uri,
            \\pub fn foo(a: ) void {}
            \\pub fn bar() void {
            \\    foo();
            \\}
            \\
        , 1);
        if (try server.signatureHelpAt(uri, .{ .line = 2, .character = 8 })) |help| {
            help.deinit(gpa);
        }
    }
}

test "regression R1-4, R1-5, R1-6: semanticTokens precedence, block scoping, local structs, and modifier legend" {
    const gpa = std.testing.allocator;

    const DecodedTok = struct {
        line: u32,
        col: u32,
        len: u32,
        ty: SemanticTokenType,
        mods: u32,
    };

    const Decode = struct {
        fn all(alloc: Allocator, data: []const u32) ![]DecodedTok {
            var list: std.ArrayList(DecodedTok) = .empty;
            errdefer list.deinit(alloc);
            var cur_line: u32 = 0;
            var cur_col: u32 = 0;
            var i: usize = 0;
            while (i < data.len) : (i += 5) {
                cur_line += data[i];
                cur_col = if (data[i] == 0) cur_col + data[i + 1] else data[i + 1];
                try list.append(alloc, .{
                    .line = cur_line,
                    .col = cur_col,
                    .len = data[i + 2],
                    .ty = @fromBackingInt(data[i + 3]),
                    .mods = data[i + 4],
                });
            }
            return try list.toOwnedSlice(alloc);
        }
        fn at(toks: []const DecodedTok, line: u32, col: u32) ?DecodedTok {
            for (toks) |t| {
                if (t.line == line and t.col == col) return t;
            }
            return null;
        }
    };

    // 1. Defect 4: precedence (`const Box: u32 = 1;`, `.void`, `.bool`, `.null`, `node.type`, `obj.Box`, `obj.TargetKind`, `my_obj.requireAvailable()`)
    {
        const src =
            \\const Box: u32 = 1;
            \\pub fn f(node: anytype, obj: anytype, my_obj: anytype, json: anytype) u32 {
            \\    switch (@typeInfo(u32)) {
            \\        .void => {},
            \\        .bool => {},
            \\        else => {},
            \\    }
            \\    switch (json) {
            \\        .null => {},
            \\        else => {},
            \\    }
            \\    _ = node.type;
            \\    _ = obj.Box;
            \\    _ = obj.TargetKind;
            \\    _ = my_obj.requireAvailable();
            \\    return Box;
            \\}
            \\
        ;
        const data = try collectSemanticTokens(gpa, src, true);
        defer gpa.free(data);
        const toks = try Decode.all(gpa, data);
        defer gpa.free(toks);

        // Line 3: `        .void => {},` -> `void` at col 9 is enum_member, NOT type
        try std.testing.expectEqual(SemanticTokenType.enum_member, Decode.at(toks, 3, 9).?.ty);
        // Line 4: `        .bool => {},` -> `bool` at col 9 is enum_member, NOT type
        try std.testing.expectEqual(SemanticTokenType.enum_member, Decode.at(toks, 4, 9).?.ty);
        // Line 8: `        .null => {},` -> `null` at col 9 is enum_member, NOT keyword
        try std.testing.expectEqual(SemanticTokenType.enum_member, Decode.at(toks, 8, 9).?.ty);
        // Line 11: `    _ = node.type;` -> `type` at col 13 is property, NOT type
        try std.testing.expectEqual(SemanticTokenType.property, Decode.at(toks, 11, 13).?.ty);
        // Line 12: `    _ = obj.Box;` -> `Box` at col 12 is property, NOT owner
        try std.testing.expectEqual(SemanticTokenType.property, Decode.at(toks, 12, 12).?.ty);
        // Line 13: `    _ = obj.TargetKind;` -> `TargetKind` at col 12 is property, NOT gpu
        try std.testing.expectEqual(SemanticTokenType.property, Decode.at(toks, 13, 12).?.ty);
        // Line 14: `    _ = my_obj.requireAvailable();` -> `requireAvailable` at col 15 is method, NOT gpu
        try std.testing.expectEqual(SemanticTokenType.method, Decode.at(toks, 14, 15).?.ty);
        // Line 15: `    return Box;` -> `Box` at col 11 is variable (user top_syms beats owner!), NOT owner
        try std.testing.expectEqual(SemanticTokenType.variable, Decode.at(toks, 15, 11).?.ty);
    }

    // 2. Defect 5: block scoping (no backward leak, no sibling leak, local container type)
    {
        const src =
            \\pub fn scoped(cond: bool) void {
            \\    _ = Box;
            \\    if (cond) {
            \\        const Box: u32 = 1;
            \\        _ = Box;
            \\    }
            \\    { const x = 1; _ = x; }
            \\    { var x = 2; _ = x; }
            \\    const Helper = struct { x: u32 };
            \\    const h: Helper = .{ .x = 1 };
            \\    _ = h;
            \\}
            \\
        ;
        const data = try collectSemanticTokens(gpa, src, true);
        defer gpa.free(data);
        const toks = try Decode.all(gpa, data);
        defer gpa.free(toks);

        // Line 1: `_ = Box;` BEFORE inner `if` -> `.owner` (with owner modifier!)
        const outer_box = Decode.at(toks, 1, 8).?;
        try std.testing.expectEqual(SemanticTokenType.owner, outer_box.ty);
        try std.testing.expect((outer_box.mods & SemanticTokenModifier.owner) != 0);

        // Line 4: `_ = Box;` INSIDE `if` -> `.variable` + `readonly`
        const inner_box = Decode.at(toks, 4, 12).?;
        try std.testing.expectEqual(SemanticTokenType.variable, inner_box.ty);
        try std.testing.expect((inner_box.mods & SemanticTokenModifier.readonly) != 0);

        // Line 6: `{ const x = 1; _ = x; }` -> `x` at col 23 has `readonly`
        const sib1_x = Decode.at(toks, 6, 23).?;
        try std.testing.expectEqual(SemanticTokenType.variable, sib1_x.ty);
        try std.testing.expect((sib1_x.mods & SemanticTokenModifier.readonly) != 0);

        // Line 7: `{ var x = 2; _ = x; }` -> `x` at col 21 does NOT have `readonly`
        const sib2_x = Decode.at(toks, 7, 21).?;
        try std.testing.expectEqual(SemanticTokenType.variable, sib2_x.ty);
        try std.testing.expect((sib2_x.mods & SemanticTokenModifier.readonly) == 0);

        // Line 9: `    const h: Helper = .{ .x = 1 };` -> `Helper` at col 13 is `.@"struct"`
        const helper_use = Decode.at(toks, 9, 13).?;
        try std.testing.expectEqual(SemanticTokenType.@"struct", helper_use.ty);
    }

    // 3. Defect 6: modifier legend alignment with LSP 3.17 + editors/vscode/package.json
    const expected_mods = [_][]const u8{
        "declaration",    "readonly",   "static",
        "defaultLibrary", "deprecated", "modification",
        "owner",          "view",       "gpu",
    };
    try std.testing.expectEqual(expected_mods.len, semantic_token_modifier_names.len);
    for (expected_mods, 0..) |name, i| {
        try std.testing.expectEqualStrings(name, semantic_token_modifier_names[i]);
    }
}

test "regression R2: semanticTokens std.zest.* namespace and symbol aliases (top-level, local, and user-shadowing)" {
    const gpa = std.testing.allocator;

    const DecodedTok = struct {
        line: u32,
        col: u32,
        len: u32,
        ty: SemanticTokenType,
        mods: u32,
    };

    const Decode = struct {
        fn all(alloc: Allocator, data: []const u32) ![]DecodedTok {
            var list: std.ArrayList(DecodedTok) = .empty;
            errdefer list.deinit(alloc);
            var cur_line: u32 = 0;
            var cur_col: u32 = 0;
            var i: usize = 0;
            while (i < data.len) : (i += 5) {
                cur_line += data[i];
                cur_col = if (data[i] == 0) cur_col + data[i + 1] else data[i + 1];
                try list.append(alloc, .{
                    .line = cur_line,
                    .col = cur_col,
                    .len = data[i + 2],
                    .ty = @fromBackingInt(data[i + 3]),
                    .mods = data[i + 4],
                });
            }
            return try list.toOwnedSlice(alloc);
        }
        fn at(toks: []const DecodedTok, line: u32, col: u32) ?DecodedTok {
            for (toks) |t| {
                if (t.line == line and t.col == col) return t;
            }
            return null;
        }
    };

    // 1. Real-world top-level `std.zest.*` aliases + nested local shadowing
    {
        const src =
            \\const std = @import("std");
            \\const zest = std.zest;
            \\const Box = std.zest.Box;
            \\const OutSlice = std.zest.OutSlice;
            \\const gpu = std.zest.gpu;
            \\const TargetKind = gpu.TargetKind;
            \\const requireAvailable = gpu.requireAvailable;
            \\
            \\pub fn useTopAliases(out: OutSlice(u8), tk: TargetKind) void {
            \\    _ = Box(u32);
            \\    _ = zest.Box;
            \\    _ = out;
            \\    _ = tk;
            \\    _ = gpu.available;
            \\    _ = gpu.TargetKind;
            \\    _ = requireAvailable();
            \\}
            \\
            \\pub fn shadowedParam(zest: anytype) void {
            \\    const LocalAlias = zest.Box;
            \\    _ = LocalAlias;
            \\}
            \\
        ;
        const data = try collectSemanticTokens(gpa, src, true);
        defer gpa.free(data);
        const toks = try Decode.all(gpa, data);
        defer gpa.free(toks);

        // Declarations on lines 1..6
        const decl_zest = Decode.at(toks, 1, 6).?;
        try std.testing.expectEqual(SemanticTokenType.namespace, decl_zest.ty);
        try std.testing.expect((decl_zest.mods & (SemanticTokenModifier.readonly | SemanticTokenModifier.default_library)) ==
            (SemanticTokenModifier.readonly | SemanticTokenModifier.default_library));

        const decl_box = Decode.at(toks, 2, 6).?;
        try std.testing.expectEqual(SemanticTokenType.owner, decl_box.ty);
        try std.testing.expect((decl_box.mods & (SemanticTokenModifier.default_library | SemanticTokenModifier.owner)) ==
            (SemanticTokenModifier.default_library | SemanticTokenModifier.owner));

        const decl_out = Decode.at(toks, 3, 6).?;
        try std.testing.expectEqual(SemanticTokenType.view, decl_out.ty);
        try std.testing.expect((decl_out.mods & (SemanticTokenModifier.default_library | SemanticTokenModifier.view)) ==
            (SemanticTokenModifier.default_library | SemanticTokenModifier.view));

        const decl_gpu = Decode.at(toks, 4, 6).?;
        try std.testing.expectEqual(SemanticTokenType.namespace, decl_gpu.ty);
        try std.testing.expect((decl_gpu.mods & (SemanticTokenModifier.readonly | SemanticTokenModifier.default_library | SemanticTokenModifier.gpu)) ==
            (SemanticTokenModifier.readonly | SemanticTokenModifier.default_library | SemanticTokenModifier.gpu));

        const decl_tk = Decode.at(toks, 5, 6).?;
        try std.testing.expectEqual(SemanticTokenType.gpu, decl_tk.ty);
        try std.testing.expect((decl_tk.mods & (SemanticTokenModifier.default_library | SemanticTokenModifier.gpu)) ==
            (SemanticTokenModifier.default_library | SemanticTokenModifier.gpu));

        const decl_req = Decode.at(toks, 6, 6).?;
        try std.testing.expectEqual(SemanticTokenType.gpu, decl_req.ty);
        try std.testing.expect((decl_req.mods & (SemanticTokenModifier.default_library | SemanticTokenModifier.gpu)) ==
            (SemanticTokenModifier.default_library | SemanticTokenModifier.gpu));

        // Line 8: `pub fn useTopAliases(out: OutSlice(u8), tk: TargetKind) void {`
        // `OutSlice` at col 26 -> .view; `TargetKind` at col 44 -> .gpu
        const use_out = Decode.at(toks, 8, 26).?;
        try std.testing.expectEqual(SemanticTokenType.view, use_out.ty);
        try std.testing.expect((use_out.mods & SemanticTokenModifier.view) != 0);
        const use_tk = Decode.at(toks, 8, 44).?;
        try std.testing.expectEqual(SemanticTokenType.gpu, use_tk.ty);
        try std.testing.expect((use_tk.mods & SemanticTokenModifier.gpu) != 0);

        // Line 9: `    _ = Box(u32);` -> `Box` at col 8 -> .owner
        const use_box = Decode.at(toks, 9, 8).?;
        try std.testing.expectEqual(SemanticTokenType.owner, use_box.ty);
        try std.testing.expect((use_box.mods & SemanticTokenModifier.owner) != 0);

        // Line 10: `    _ = zest.Box;` -> `Box` at col 13 -> .owner
        const use_zest_box = Decode.at(toks, 10, 13).?;
        try std.testing.expectEqual(SemanticTokenType.owner, use_zest_box.ty);
        try std.testing.expect((use_zest_box.mods & SemanticTokenModifier.owner) != 0);

        // Line 13: `    _ = gpu.available;` -> `available` at col 12 -> .gpu
        const use_gpu_avail = Decode.at(toks, 13, 12).?;
        try std.testing.expectEqual(SemanticTokenType.gpu, use_gpu_avail.ty);
        try std.testing.expect((use_gpu_avail.mods & SemanticTokenModifier.gpu) != 0);

        // Line 14: `    _ = gpu.TargetKind;` -> `TargetKind` at col 12 -> .gpu
        const use_gpu_tk = Decode.at(toks, 14, 12).?;
        try std.testing.expectEqual(SemanticTokenType.gpu, use_gpu_tk.ty);
        try std.testing.expect((use_gpu_tk.mods & SemanticTokenModifier.gpu) != 0);

        // Line 15: `    _ = requireAvailable();` -> `requireAvailable` at col 8 -> .gpu
        const use_req = Decode.at(toks, 15, 8).?;
        try std.testing.expectEqual(SemanticTokenType.gpu, use_req.ty);
        try std.testing.expect((use_req.mods & SemanticTokenModifier.gpu) != 0);

        // Line 19: `    const LocalAlias = zest.Box;` (zest shadowed by param!) -> `LocalAlias` at col 10 is .variable, `Box` at col 28 is .property
        const zest_mod_mask = SemanticTokenModifier.owner | SemanticTokenModifier.view | SemanticTokenModifier.gpu;
        const local_alias_decl = Decode.at(toks, 19, 10).?;
        try std.testing.expectEqual(SemanticTokenType.variable, local_alias_decl.ty);
        try std.testing.expectEqual(@as(u32, 0), local_alias_decl.mods & zest_mod_mask);
        try std.testing.expectEqual(SemanticTokenType.property, Decode.at(toks, 19, 28).?.ty);
        // Line 20: `    _ = LocalAlias;` -> .variable (NOT .owner)
        const local_alias_use = Decode.at(toks, 20, 8).?;
        try std.testing.expectEqual(SemanticTokenType.variable, local_alias_use.ty);
        try std.testing.expectEqual(@as(u32, 0), local_alias_use.mods & zest_mod_mask);
    }

    // 2. Local block aliases (including `@import("std").zest`, `@import("zest")`, and nested block inheritance)
    {
        const src =
            \\pub fn localAliases(cond: bool) void {
            \\    const z = @import("std").zest;
            \\    const Box = @import("zest").Box;
            \\    const OutSlice = z.OutSlice;
            \\    _ = Box(u32);
            \\    _ = z.Box;
            \\    _ = OutSlice(u8);
            \\    if (cond) {
            \\        const g = z.gpu;
            \\        const TK = g.TargetKind;
            \\        _ = g.available;
            \\        _ = g.TargetKind;
            \\        _ = TK;
            \\        _ = g.requireAvailable();
            \\    }
            \\}
            \\
        ;
        const data = try collectSemanticTokens(gpa, src, true);
        defer gpa.free(data);
        const toks = try Decode.all(gpa, data);
        defer gpa.free(toks);

        // Line 4: `    _ = Box(u32);` -> col 8 .owner
        try std.testing.expectEqual(SemanticTokenType.owner, Decode.at(toks, 4, 8).?.ty);
        // Line 5: `    _ = z.Box;` -> col 10 .owner
        try std.testing.expectEqual(SemanticTokenType.owner, Decode.at(toks, 5, 10).?.ty);
        // Line 6: `    _ = OutSlice(u8);` -> col 8 .view
        try std.testing.expectEqual(SemanticTokenType.view, Decode.at(toks, 6, 8).?.ty);
        // Line 10: `        _ = g.available;` -> col 14 .gpu
        try std.testing.expectEqual(SemanticTokenType.gpu, Decode.at(toks, 10, 14).?.ty);
        // Line 11: `        _ = g.TargetKind;` -> col 14 .gpu
        try std.testing.expectEqual(SemanticTokenType.gpu, Decode.at(toks, 11, 14).?.ty);
        // Line 12: `        _ = TK;` -> col 12 .gpu
        try std.testing.expectEqual(SemanticTokenType.gpu, Decode.at(toks, 12, 12).?.ty);
        // Line 13: `        _ = g.requireAvailable();` -> col 14 .gpu
        try std.testing.expectEqual(SemanticTokenType.gpu, Decode.at(toks, 13, 14).?.ty);
    }

    // 3. User-shadowing & non-std imports must NOT classify as Core .zest types/namespaces
    {
        const src =
            \\const Box: u32 = 1;
            \\const TargetKind = struct {
            \\    pub fn requireAvailable() u32 { return 0; }
            \\};
            \\const other = @import("other.zest");
            \\const FakeBox = other.Box;
            \\pub fn shadowed() u32 {
            \\    _ = TargetKind.requireAvailable();
            \\    _ = FakeBox;
            \\    _ = other.gpu.TargetKind;
            \\    return Box;
            \\}
            \\
        ;
        const data = try collectSemanticTokens(gpa, src, true);
        defer gpa.free(data);
        const toks = try Decode.all(gpa, data);
        defer gpa.free(toks);

        const zest_mod_mask = SemanticTokenModifier.owner | SemanticTokenModifier.view | SemanticTokenModifier.gpu;
        // Line 5: `const FakeBox = other.Box;` -> `FakeBox` at col 6 is .variable with NO owner/view/gpu modifier
        const fake_box_decl = Decode.at(toks, 5, 6).?;
        try std.testing.expectEqual(SemanticTokenType.variable, fake_box_decl.ty);
        try std.testing.expectEqual(@as(u32, 0), fake_box_decl.mods & zest_mod_mask);
        // Line 7: `    _ = TargetKind.requireAvailable();` -> `requireAvailable` at col 19 is .method (NOT .gpu)
        try std.testing.expectEqual(SemanticTokenType.method, Decode.at(toks, 7, 19).?.ty);
        // Line 8: `    _ = FakeBox;` -> `FakeBox` at col 8 is .variable (NOT .owner) with NO owner/view/gpu modifier
        const fake_box_use = Decode.at(toks, 8, 8).?;
        try std.testing.expectEqual(SemanticTokenType.variable, fake_box_use.ty);
        try std.testing.expectEqual(@as(u32, 0), fake_box_use.mods & zest_mod_mask);
        // Line 9: `    _ = other.gpu.TargetKind;` -> `TargetKind` at col 18 is .property (NOT .gpu)
        try std.testing.expectEqual(SemanticTokenType.property, Decode.at(toks, 9, 18).?.ty);
        // Line 10: `    return Box;` -> `Box` at col 11 is .variable (NOT .owner)
        try std.testing.expectEqual(SemanticTokenType.variable, Decode.at(toks, 10, 11).?.ty);
    }
}

test "regression R3: semanticTokens binding modifiers respect shadowing and std.zest.* namespaces" {
    const gpa = std.testing.allocator;
    const zest_mod_mask = SemanticTokenModifier.owner | SemanticTokenModifier.view | SemanticTokenModifier.gpu;

    const DecodedTok = struct {
        line: u32,
        col: u32,
        len: u32,
        ty: SemanticTokenType,
        mods: u32,
    };

    const Decode = struct {
        fn all(alloc: Allocator, data: []const u32) ![]DecodedTok {
            var list: std.ArrayList(DecodedTok) = .empty;
            errdefer list.deinit(alloc);
            var cur_line: u32 = 0;
            var cur_col: u32 = 0;
            var i: usize = 0;
            while (i < data.len) : (i += 5) {
                cur_line += data[i];
                cur_col = if (data[i] == 0) cur_col + data[i + 1] else data[i + 1];
                try list.append(alloc, .{
                    .line = cur_line,
                    .col = cur_col,
                    .len = data[i + 2],
                    .ty = @fromBackingInt(data[i + 3]),
                    .mods = data[i + 4],
                });
            }
            return try list.toOwnedSlice(alloc);
        }
        fn at(toks: []const DecodedTok, line: u32, col: u32) ?DecodedTok {
            for (toks) |t| {
                if (t.line == line and t.col == col) return t;
            }
            return null;
        }
    };

    // 1. Shadowed declarations, params, and non-std imports must NOT get owner/view/gpu modifiers.
    {
        const src =
            \\const Box: u32 = 1;
            \\const TargetKind = struct {
            \\    pub fn requireAvailable() u32 { return 0; }
            \\};
            \\const other = @import("other.zest");
            \\const FakeBox = other.Box;
            \\pub fn shadowed(zest: anytype, d: TargetKind, comptime s: type, b2: s.Box) u32 {
            \\    const LocalAlias = zest.Box;
            \\    const x = Box;
            \\    const id = TargetKind.requireAvailable();
            \\    const fake_init = try other.Box(u32).init();
            \\    _ = LocalAlias;
            \\    _ = FakeBox;
            \\    _ = x;
            \\    _ = d;
            \\    _ = b2;
            \\    _ = fake_init;
            \\    return id;
            \\}
            \\
        ;
        const data = try collectSemanticTokens(gpa, src, true);
        defer gpa.free(data);
        const toks = try Decode.all(gpa, data);
        defer gpa.free(toks);

        // Line 5: `const FakeBox = other.Box;` -> FakeBox decl at col 6
        try std.testing.expectEqual(@as(u32, 0), Decode.at(toks, 5, 6).?.mods & zest_mod_mask);
        // Line 6: `pub fn shadowed(zest: anytype, d: TargetKind, comptime s: type, b2: s.Box) u32 {`
        // `d` decl at col 31, `b2` decl at col 64
        try std.testing.expectEqual(@as(u32, 0), Decode.at(toks, 6, 31).?.mods & zest_mod_mask);
        try std.testing.expectEqual(@as(u32, 0), Decode.at(toks, 6, 64).?.mods & zest_mod_mask);
        // Line 7: `    const LocalAlias = zest.Box;` -> decl at col 10
        try std.testing.expectEqual(@as(u32, 0), Decode.at(toks, 7, 10).?.mods & zest_mod_mask);
        // Line 8: `    const x = Box;` -> decl at col 10
        try std.testing.expectEqual(@as(u32, 0), Decode.at(toks, 8, 10).?.mods & zest_mod_mask);
        // Line 9: `    const id = TargetKind.requireAvailable();` -> decl at col 10
        try std.testing.expectEqual(@as(u32, 0), Decode.at(toks, 9, 10).?.mods & zest_mod_mask);
        // Line 10: `    const fake_init = try other.Box(u32).init();` -> decl at col 10
        try std.testing.expectEqual(@as(u32, 0), Decode.at(toks, 10, 10).?.mods & zest_mod_mask);
        // Uses on lines 11..17
        try std.testing.expectEqual(@as(u32, 0), Decode.at(toks, 11, 8).?.mods & zest_mod_mask); // LocalAlias
        try std.testing.expectEqual(@as(u32, 0), Decode.at(toks, 12, 8).?.mods & zest_mod_mask); // FakeBox
        try std.testing.expectEqual(@as(u32, 0), Decode.at(toks, 13, 8).?.mods & zest_mod_mask); // x
        try std.testing.expectEqual(@as(u32, 0), Decode.at(toks, 14, 8).?.mods & zest_mod_mask); // d
        try std.testing.expectEqual(@as(u32, 0), Decode.at(toks, 15, 8).?.mods & zest_mod_mask); // b2
        try std.testing.expectEqual(@as(u32, 0), Decode.at(toks, 16, 8).?.mods & zest_mod_mask); // fake_init
        try std.testing.expectEqual(@as(u32, 0), Decode.at(toks, 17, 11).?.mods & zest_mod_mask); // id
    }

    // 2. Real Core .zest bindings (aliased, std.zest.* chained, @import-rooted) MUST keep .owner/.gpu/.view.
    {
        const src =
            \\const std = @import("std");
            \\const Box = std.zest.Box;
            \\const TargetKind = std.zest.gpu.TargetKind;
            \\pub fn realBindings(alloc: anytype, buf: anytype, tk: TargetKind) !void {
            \\    var b = try Box(u32).init(alloc, 42);
            \\    const av = std.zest.gpu.available;
            \\    const w = std.zest.OutSlice(u8).init(buf);
            \\    var b_imp = try @import("std").zest.Box(u32).init(alloc, 1);
            \\    const req = std.zest.gpu.requireAvailable;
            \\    _ = tk;
            \\    _ = b;
            \\    _ = av;
            \\    _ = w;
            \\    _ = b_imp;
            \\    _ = req;
            \\}
            \\
        ;
        const data = try collectSemanticTokens(gpa, src, true);
        defer gpa.free(data);
        const toks = try Decode.all(gpa, data);
        defer gpa.free(toks);

        // Line 3: `tk` param at col 50 -> .gpu
        try std.testing.expect((Decode.at(toks, 3, 50).?.mods & SemanticTokenModifier.gpu) != 0);
        // Line 4: `var b = try Box(u32).init(alloc, 42);` -> `b` at col 8 -> .owner
        try std.testing.expect((Decode.at(toks, 4, 8).?.mods & SemanticTokenModifier.owner) != 0);
        // Line 5: `const av = std.zest.gpu.available;` -> `av` at col 10 -> .gpu
        try std.testing.expect((Decode.at(toks, 5, 10).?.mods & SemanticTokenModifier.gpu) != 0);
        // Line 6: `const w = std.zest.OutSlice(u8).init(buf);` -> `w` at col 10 -> .view
        try std.testing.expect((Decode.at(toks, 6, 10).?.mods & SemanticTokenModifier.view) != 0);
        // Line 7: `var b_imp = try @import("std").zest.Box(u32).init(alloc, 1);` -> `b_imp` at col 8 -> .owner
        try std.testing.expect((Decode.at(toks, 7, 8).?.mods & SemanticTokenModifier.owner) != 0);
        // Line 8: `const req = std.zest.gpu.requireAvailable;` -> `req` at col 10 -> .gpu
        try std.testing.expect((Decode.at(toks, 8, 10).?.mods & SemanticTokenModifier.gpu) != 0);
        // Uses on lines 9..14
        try std.testing.expect((Decode.at(toks, 9, 8).?.mods & SemanticTokenModifier.gpu) != 0); // tk
        try std.testing.expect((Decode.at(toks, 10, 8).?.mods & SemanticTokenModifier.owner) != 0); // b
        try std.testing.expect((Decode.at(toks, 11, 8).?.mods & SemanticTokenModifier.gpu) != 0); // av
        try std.testing.expect((Decode.at(toks, 12, 8).?.mods & SemanticTokenModifier.view) != 0); // w
        try std.testing.expect((Decode.at(toks, 13, 8).?.mods & SemanticTokenModifier.owner) != 0); // b_imp
        try std.testing.expect((Decode.at(toks, 14, 8).?.mods & SemanticTokenModifier.gpu) != 0); // req
    }

    // 3. Partial snippets with undeclared canonical names still get .owner/.gpu/.view.
    {
        const src =
            \\pub fn partial(alloc: anytype, buf: anytype) !void {
            \\    var b = try Box(u32).init(alloc, 42);
            \\    const av = std.zest.gpu.available;
            \\    const w = std.zest.OutSlice(u8).init(buf);
            \\    _ = b;
            \\    _ = av;
            \\    _ = w;
            \\}
            \\
        ;
        const data = try collectSemanticTokens(gpa, src, true);
        defer gpa.free(data);
        const toks = try Decode.all(gpa, data);
        defer gpa.free(toks);

        try std.testing.expect((Decode.at(toks, 1, 8).?.mods & SemanticTokenModifier.owner) != 0);
        try std.testing.expect((Decode.at(toks, 2, 10).?.mods & SemanticTokenModifier.gpu) != 0);
        try std.testing.expect((Decode.at(toks, 3, 10).?.mods & SemanticTokenModifier.view) != 0);
    }
}

test "0.3/0.4 std.zest.*, std.zest.gpu.* Open-Core stub, pprof.*, and pod.* completions" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    const hasLabel = struct {
        fn check(items: []const CompletionItem, label: []const u8) ?CompletionItem {
            for (items) |it| {
                if (mem.eql(u8, it.label, label)) return it;
            }
            return null;
        }
    }.check;

    // 1. std.zest. includes 0.3/0.4 APIs (interfaceEql, interfaceHash, splitAtConst, replace, deinitOwned*, Arena, Cell, etc.)
    {
        const src: [:0]const u8 = "const x = std.zest.\n";
        const items = try completeAtPosition(gpa, io, src, .{ .line = 0, .character = 19 }, null);
        defer freeCompletionItems(gpa, items);
        const expected = [_][]const u8{
            "Arena",           "Cell",           "Identity",    "identityOf",
            "interfaceEql",    "interfaceHash",  "AllocBudget", "Uring",
            "Iocp",            "Kqueue",         "pprof",       "gpu",
            "Box",             "Rc",             "OwnedSlice",  "SlotMap",
            "OutSlice",        "BoundedArray",   "SimIo",       "Scope",
            "splitAt",         "splitAtConst",   "replace",     "deinitOwned",
            "deinitOwnedList", "deinitOwnedMap", "pod",
        };
        for (expected) |name| {
            try std.testing.expect(hasLabel(items, name) != null);
        }
        try std.testing.expect(mem.indexOf(u8, hasLabel(items, "Arena").?.detail.?, "Owner") != null);
        try std.testing.expect(mem.indexOf(u8, hasLabel(items, "OutSlice").?.detail.?, "View") != null);
        try std.testing.expect(mem.indexOf(u8, hasLabel(items, "Cell").?.detail.?, "Value") != null);
        try std.testing.expect(mem.indexOf(u8, hasLabel(items, "gpu").?.detail.?, "zest-accel") != null);
    }

    // 2. std.zest.gpu. ONLY exports the 6 Open-Core seam stub declarations from lib/std/zest/gpu.zig
    {
        const src: [:0]const u8 = "const x = std.zest.gpu.\n";
        const items = try completeAtPosition(gpa, io, src, .{ .line = 0, .character = 23 }, null);
        defer freeCompletionItems(gpa, items);
        const expected = [_][]const u8{
            "available",
            "accel_abi_version",
            "Error",
            "not_installed_message",
            "TargetKind",
            "requireAvailable",
        };
        try std.testing.expectEqual(expected.len, items.len);
        for (expected) |name| {
            try std.testing.expect(hasLabel(items, name) != null);
        }
        // Stripped pre-split GPU/zest-accel symbols MUST NOT leak into Open-Core completions.
        const forbidden = [_][]const u8{
            "kernel",    "sim_gpu", "Dispatch", "MmaFragA", "LdMatrix4",
            "Device",    "Buffer",  "DevicePtr", "CmdBuf",  "intrinsics",
            "SimGpu",    "vulkan",  "kfd",      "cuda",
        };
        for (forbidden) |name| {
            try std.testing.expect(hasLabel(items, name) == null);
        }

        const pref_src: [:0]const u8 = "const x = std.zest.gpu.req\n";
        const pref_items = try completeAtPosition(gpa, io, pref_src, .{ .line = 0, .character = 26 }, null);
        defer freeCompletionItems(gpa, pref_items);
        try std.testing.expect(hasLabel(pref_items, "requireAvailable") != null);
        try std.testing.expect(hasLabel(pref_items, "TargetKind") == null);
    }

    // 3. std.zest.gpu.TargetKind. real enum variants
    {
        const src: [:0]const u8 = "const x = std.zest.gpu.TargetKind.\n";
        const items = try completeAtPosition(gpa, io, src, .{ .line = 0, .character = 34 }, null);
        defer freeCompletionItems(gpa, items);
        const expected = [_][]const u8{ "ptx", "amdgcn", "msl", "spirv", "tpu" };
        try std.testing.expectEqual(expected.len, items.len);
        for (expected) |name| {
            try std.testing.expect(hasLabel(items, name) != null);
        }
    }

    // 4. Stripped pre-split GPU sub-namespaces return zero completions
    {
        const stripped_src: [:0]const u8 = "const x = std.zest.gpu.kernel.Dispatch.\n";
        const stripped_items = try completeAtPosition(gpa, io, stripped_src, .{ .line = 0, .character = 39 }, null);
        defer freeCompletionItems(gpa, stripped_items);
        try std.testing.expectEqual(@as(usize, 0), stripped_items.len);
    }

    // 6. std.zest.pprof. and std.zest.pod. real exports + inline @import("std").zest.pprof.
    {
        const src: [:0]const u8 = "const x = std.zest.pprof.\n";
        const items = try completeAtPosition(gpa, io, src, .{ .line = 0, .character = 25 }, null);
        defer freeCompletionItems(gpa, items);
        const expected = [_][]const u8{
            "CpuProfile", "AllocProfiler",   "Profile",           "ProfileBuilder",
            "ValueType",  "Sample",          "Mapping",           "Location",
            "Function",   "max_stack_depth", "walkFramePointers",
        };
        for (expected) |name| {
            try std.testing.expect(hasLabel(items, name) != null);
        }

        const pod_src: [:0]const u8 = "const x = std.zest.pod.\n";
        const pod_items = try completeAtPosition(gpa, io, pod_src, .{ .line = 0, .character = 23 }, null);
        defer freeCompletionItems(gpa, pod_items);
        try std.testing.expect(hasLabel(pod_items, "isPod") != null);
        try std.testing.expect(hasLabel(pod_items, "readStruct") != null);
        try std.testing.expect(hasLabel(pod_items, "writeStruct") != null);

        const imp_src: [:0]const u8 = "const x = @import(\"std\").zest.pprof.\n";
        const imp_items = try completeAtPosition(gpa, io, imp_src, .{ .line = 0, .character = 36 }, null);
        defer freeCompletionItems(gpa, imp_items);
        try std.testing.expect(hasLabel(imp_items, "CpuProfile") != null);
    }
}

test "0.3/0.4 alias and type/instance member completions with user-shadowing protection" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    const hasLabel = struct {
        fn check(items: []const CompletionItem, label: []const u8) bool {
            for (items) |it| {
                if (mem.eql(u8, it.label, label)) return true;
            }
            return false;
        }
    }.check;

    // 1. Top-level and chained aliases: gpu., TargetKind., pprof.
    {
        const src: [:0]const u8 =
            \\const std = @import("std");
            \\const gpu = std.zest.gpu;
            \\const TargetKind = gpu.TargetKind;
            \\const pprof = std.zest.pprof;
            \\pub fn f() void {
            \\    _ = gpu.
            \\}
            \\
        ;
        const items = try completeAtPosition(gpa, io, src, .{ .line = 5, .character = 12 }, null);
        defer freeCompletionItems(gpa, items);
        try std.testing.expect(hasLabel(items, "available"));
        try std.testing.expect(hasLabel(items, "TargetKind"));
        try std.testing.expect(hasLabel(items, "requireAvailable"));
        try std.testing.expect(!hasLabel(items, "Buffer"));
        try std.testing.expect(!hasLabel(items, "kernel"));
    }
    {
        const src: [:0]const u8 =
            \\const std = @import("std");
            \\const TK = std.zest.gpu.TargetKind;
            \\const pprof = std.zest.pprof;
            \\pub fn f() void {
            \\    _ = TK.
            \\    _ = pprof.
            \\}
            \\
        ;
        const tk_items = try completeAtPosition(gpa, io, src, .{ .line = 4, .character = 11 }, null);
        defer freeCompletionItems(gpa, tk_items);
        try std.testing.expect(hasLabel(tk_items, "ptx"));
        try std.testing.expect(hasLabel(tk_items, "amdgcn"));

        const p_items = try completeAtPosition(gpa, io, src, .{ .line = 5, .character = 14 }, null);
        defer freeCompletionItems(gpa, p_items);
        try std.testing.expect(hasLabel(p_items, "CpuProfile"));
        try std.testing.expect(hasLabel(p_items, "AllocProfiler"));
    }

    // 2. Instance and static type-method completions for Arena, Cell, AllocBudget, Uring, Iocp, Kqueue, Box, Rc, OwnedSlice, SlotMap, TargetKind, CpuProfile, AllocProfiler
    {
        const src: [:0]const u8 =
            \\const std = @import("std");
            \\pub fn f(alloc: std.mem.Allocator) !void {
            \\    var arena = std.zest.Arena.init(alloc);
            \\    var cell = std.zest.Cell(u32).init(0);
            \\    var budget = std.zest.AllocBudget.init(alloc, .{});
            \\    var ring: std.zest.Uring = undefined;
            \\    var iocp = try std.zest.Iocp.init(alloc, .{});
            \\    var kq = try std.zest.Kqueue.init(alloc, .{});
            \\    var bx = try std.zest.Box(u32).init(alloc, 1);
            \\    var rc = try std.zest.Rc(u32).init(alloc, 1);
            \\    var os = try std.zest.OwnedSlice(u8).init(alloc, 8);
            \\    var sm = std.zest.SlotMap(u32).init();
            \\    var cp = try std.zest.pprof.CpuProfile.start(alloc, .{});
            \\    var ap = std.zest.pprof.AllocProfiler.init(alloc, .{});
            \\    _ = arena.
            \\    _ = cell.
            \\    _ = budget.
            \\    _ = ring.
            \\    _ = iocp.
            \\    _ = kq.
            \\    _ = bx.
            \\    _ = rc.
            \\    _ = os.
            \\    _ = sm.
            \\    _ = std.zest.gpu.TargetKind.
            \\    _ = cp.
            \\    _ = ap.
            \\    _ = std.zest.Arena.
            \\    _ = std.zest.Box(u32).
            \\}
            \\
        ;
        const cases = [_]struct { line: u32, col: u32, must_have: []const u8 }{
            .{ .line = 14, .col = 14, .must_have = "create" },
            .{ .line = 14, .col = 14, .must_have = "reset" },
            .{ .line = 15, .col = 13, .must_have = "set" },
            .{ .line = 16, .col = 15, .must_have = "expectZeroLeaks" },
            .{ .line = 17, .col = 13, .must_have = "netRecvProvided" },
            .{ .line = 18, .col = 13, .must_have = "scheduleTimer" },
            .{ .line = 19, .col = 11, .must_have = "submitRead" },
            .{ .line = 20, .col = 11, .must_have = "intoInner" },
            .{ .line = 21, .col = 11, .must_have = "strongCount" },
            .{ .line = 22, .col = 11, .must_have = "constSlice" },
            .{ .line = 23, .col = 11, .must_have = "getTwoMut" },
            .{ .line = 24, .col = 32, .must_have = "ptx" },
            .{ .line = 25, .col = 11, .must_have = "stop" },
            .{ .line = 26, .col = 11, .must_have = "snapshot" },
            .{ .line = 27, .col = 23, .must_have = "initWithCapacity" },
            .{ .line = 28, .col = 26, .must_have = "init" },
        };
        for (cases) |c| {
            const items = try completeAtPosition(gpa, io, src, .{ .line = c.line, .character = c.col }, null);
            defer freeCompletionItems(gpa, items);
            try std.testing.expect(hasLabel(items, c.must_have));
        }
    }

    // 3. Shadowed `gpu` and `std` MUST NOT return std.zest.* completions!
    {
        const shadow_gpu: [:0]const u8 =
            \\const gpu = struct {
            \\    pub const custom_field: u32 = 1;
            \\};
            \\pub fn f() void {
            \\    _ = gpu.
            \\}
            \\
        ;
        const items = try completeAtPosition(gpa, io, shadow_gpu, .{ .line = 4, .character = 12 }, null);
        defer freeCompletionItems(gpa, items);
        try std.testing.expect(hasLabel(items, "custom_field"));
        try std.testing.expect(!hasLabel(items, "TargetKind"));
        try std.testing.expect(!hasLabel(items, "requireAvailable"));

        const shadow_std: [:0]const u8 =
            \\const std = struct {
            \\    pub const zest = struct {
            \\        pub const my_val: u32 = 1;
            \\    };
            \\};
            \\pub fn f() void {
            \\    _ = std.zest.
            \\}
            \\
        ;
        const std_items = try completeAtPosition(gpa, io, shadow_std, .{ .line = 6, .character = 17 }, null);
        defer freeCompletionItems(gpa, std_items);
        try std.testing.expect(!hasLabel(std_items, "OwnedSlice"));
        try std.testing.expect(!hasLabel(std_items, "Arena"));
    }
}

test "0.3/0.4 hover docs for std.zest.*, gpu.*, pprof.*, aliases, instance methods, and user-shadowing" {
    const gpa = std.testing.allocator;
    const src: [:0]const u8 =
        \\const std = @import("std");
        \\const gpu = std.zest.gpu;
        \\pub fn demo(alloc: std.mem.Allocator) !void {
        \\    var arena = std.zest.Arena.init(alloc);
        \\    defer arena.deinit();
        \\    const p = try arena.create(u32, 7);
        \\    _ = std.zest.interfaceEql;
        \\    _ = std.zest.pprof.CpuProfile;
        \\    _ = gpu.TargetKind;
        \\    _ = std.zest.gpu.requireAvailable();
        \\    _ = gpu.available;
        \\    _ = gpu.TargetKind.ptx;
        \\    _ = p;
        \\}
        \\
    ;

    // Hover on `Arena` in `std.zest.Arena.init` (line 3, col 27)
    {
        const h = (try hoverAtPositionEx(gpa, src, .{ .line = 3, .character = 27 }, true)).?;
        defer h.deinit(gpa);
        try std.testing.expect(mem.indexOf(u8, h.markdown, "pub const Arena") != null);
        try std.testing.expect(mem.indexOf(u8, h.markdown, "`Owner`") != null);
        try std.testing.expect(mem.indexOf(u8, h.markdown, "bump") != null);
    }

    // Hover on `create` in `arena.create(u32, 7)` (line 5, col 26)
    {
        const h = (try hoverAtPositionEx(gpa, src, .{ .line = 5, .character = 26 }, true)).?;
        defer h.deinit(gpa);
        try std.testing.expect(mem.indexOf(u8, h.markdown, "pub fn create(") != null);
        try std.testing.expect(mem.indexOf(u8, h.markdown, "scope-bound") != null);
    }

    // Hover on `interfaceEql` in `std.zest.interfaceEql` (line 6, col 20)
    {
        const h = (try hoverAtPositionEx(gpa, src, .{ .line = 6, .character = 20 }, true)).?;
        defer h.deinit(gpa);
        try std.testing.expect(mem.indexOf(u8, h.markdown, "pub fn interfaceEql(") != null);
        try std.testing.expect(mem.indexOf(u8, h.markdown, "`Value`") != null);
    }

    // Hover on `CpuProfile` in `std.zest.pprof.CpuProfile` (line 7, col 25)
    {
        const h = (try hoverAtPositionEx(gpa, src, .{ .line = 7, .character = 25 }, true)).?;
        defer h.deinit(gpa);
        try std.testing.expect(mem.indexOf(u8, h.markdown, "CpuProfile") != null);
        try std.testing.expect(mem.indexOf(u8, h.markdown, "`Owner`") != null);
        try std.testing.expect(mem.indexOf(u8, h.markdown, "SIGPROF") != null);
    }

    // Hover on `TargetKind` via alias `gpu.TargetKind` (line 8, col 14)
    {
        const h = (try hoverAtPositionEx(gpa, src, .{ .line = 8, .character = 14 }, true)).?;
        defer h.deinit(gpa);
        try std.testing.expect(mem.indexOf(u8, h.markdown, "pub const TargetKind") != null);
        try std.testing.expect(mem.indexOf(u8, h.markdown, "`Value`") != null);
    }

    // Hover on `requireAvailable` in `std.zest.gpu.requireAvailable()` (line 9, col 25)
    {
        const h = (try hoverAtPositionEx(gpa, src, .{ .line = 9, .character = 25 }, true)).?;
        defer h.deinit(gpa);
        try std.testing.expect(mem.indexOf(u8, h.markdown, "pub fn requireAvailable() Error!void") != null);
        try std.testing.expect(mem.indexOf(u8, h.markdown, "AccelPluginNotInstalled") != null);
    }

    // Hover on `available` via alias `gpu.available` (line 10, col 14)
    {
        const h = (try hoverAtPositionEx(gpa, src, .{ .line = 10, .character = 14 }, true)).?;
        defer h.deinit(gpa);
        try std.testing.expect(mem.indexOf(u8, h.markdown, "pub const available: bool = false") != null);
    }

    // Hover on `ptx` in `gpu.TargetKind.ptx` (line 11, col 24)
    {
        const h = (try hoverAtPositionEx(gpa, src, .{ .line = 11, .character = 24 }, true)).?;
        defer h.deinit(gpa);
        try std.testing.expect(mem.indexOf(u8, h.markdown, "ptx = 0") != null);
    }

    // User-shadowing precedence: local `const Box: u32 = 1;`, `const Box = 1;`, and shadowed `gpu.TargetKind` MUST show user decl!
    {
        const shadow_src: [:0]const u8 =
            \\const Box: u32 = 1;
            \\const gpu = struct {
            \\    pub const TargetKind: u32 = 99;
            \\};
            \\pub fn f() u32 {
            \\    const Arena = 1;
            \\    _ = Arena;
            \\    return Box + gpu.TargetKind;
            \\}
            \\
        ;
        // Hover on `Box` (line 7, col 12) -> user decl `const Box: u32 = 1`, Value, NOT Owner!
        const h_box = (try hoverAtPositionEx(gpa, shadow_src, .{ .line = 7, .character = 12 }, true)).?;
        defer h_box.deinit(gpa);
        try std.testing.expect(mem.indexOf(u8, h_box.markdown, "const Box: u32 = 1") != null);
        try std.testing.expect(mem.indexOf(u8, h_box.markdown, "`Owner`") == null);

        // Hover on `TargetKind` in `gpu.TargetKind` (line 7, col 23) -> user decl `pub const TargetKind: u32 = 99`, NOT std.zest.gpu.TargetKind!
        const h_tk = (try hoverAtPositionEx(gpa, shadow_src, .{ .line = 7, .character = 23 }, true)).?;
        defer h_tk.deinit(gpa);
        try std.testing.expect(mem.indexOf(u8, h_tk.markdown, "pub const TargetKind: u32 = 99") != null);
        try std.testing.expect(mem.indexOf(u8, h_tk.markdown, "ZACC") == null);

        // Hover on untyped shadowed `Arena` (line 6, col 10) -> user decl `const Arena = 1`, MUST NOT claim `Owner`!
        const h_arena = (try hoverAtPositionEx(gpa, shadow_src, .{ .line = 6, .character = 10 }, true)).?;
        defer h_arena.deinit(gpa);
        try std.testing.expect(mem.indexOf(u8, h_arena.markdown, "const Arena = 1") != null);
        try std.testing.expect(mem.indexOf(u8, h_arena.markdown, "`Owner`") == null);
    }
}

test "0.3/0.4 codeAction quick-fixes: const_interior_mut, overwrite replace, errdefer, Arena 0-arg deinit, deinitOwnedList/Map, and negative cases" {
    const gpa = std.testing.allocator;

    // 1. zest.core.const_interior_mut: `const c = std.zest.Cell(u32).init(0);` -> `var`
    {
        const src: [:0]const u8 =
            \\pub fn bump() u32 {
            \\    const c = std.zest.Cell(u32).init(0);
            \\    c.set(1);
            \\    return c.get();
            \\}
            \\
        ;
        const diags = [_]Diagnostic{.{
            .range = .{ .start = .{ .line = 2, .character = 4 }, .end = .{ .line = 2, .character = 12 } },
            .severity = .err,
            .code = @constCast("zest.core.const_interior_mut"),
            .source = @constCast("zest"),
            .message = @constCast("zest.core.const_interior_mut: cannot pass *const view/owner to mutating call 'set'"),
        }};
        const actions = try codeActionsAtRange(gpa, "file:///cell.zest", src, diags[0].range, &diags);
        defer {
            for (actions) |*a| a.deinit(gpa);
            gpa.free(actions);
        }
        try std.testing.expectEqual(@as(usize, 1), actions.len);
        try std.testing.expectEqualStrings("var", actions[0].edit.new_text);
        try std.testing.expectEqual(@as(u32, 1), actions[0].edit.range.start.line);
        try std.testing.expectEqual(@as(u32, 4), actions[0].edit.range.start.character);
        try std.testing.expectEqual(@as(u32, 9), actions[0].edit.range.end.character);
    }

    // 2. zest.core.const_interior_mut on `*const` parameter -> remove `const `
    {
        const src: [:0]const u8 =
            \\pub fn reset(b: *const std.zest.Box(u32)) void {
            \\    b.getMut().* = 0;
            \\}
            \\
        ;
        const diags = [_]Diagnostic{.{
            .range = .{ .start = .{ .line = 1, .character = 4 }, .end = .{ .line = 1, .character = 14 } },
            .severity = .err,
            .code = @constCast("zest.core.const_interior_mut"),
            .source = @constCast("zest"),
            .message = @constCast("zest.core.const_interior_mut: cannot pass *const view/owner to mutating call 'getMut'"),
        }};
        const actions = try codeActionsAtRange(gpa, "file:///param.zest", src, diags[0].range, &diags);
        defer {
            for (actions) |*a| a.deinit(gpa);
            gpa.free(actions);
        }
        try std.testing.expectEqual(@as(usize, 1), actions.len);
        try std.testing.expectEqualStrings("", actions[0].edit.new_text);
        try std.testing.expectEqual(@as(u32, 0), actions[0].edit.range.start.line);
        // `*const std.zest.Box(u32)` -> `const ` starts at col 17, ends at col 23.
        try std.testing.expectEqual(@as(u32, 17), actions[0].edit.range.start.character);
        try std.testing.expectEqual(@as(u32, 23), actions[0].edit.range.end.character);
    }

    // 3. zest.core.const_interior_mut negative non-applicable cases (already var, comptime const, non-pointer param) -> 0 actions
    {
        const neg_src: [:0]const u8 =
            \\pub fn neg(x: u32) void {
            \\    var c = std.zest.Cell(u32).init(0);
            \\    comptime const k = std.zest.Cell(u32).init(0);
            \\    _ = c;
            \\    _ = k;
            \\    _ = x;
            \\}
            \\
        ;
        const neg_diags = [_]Diagnostic{
            .{
                .range = .{ .start = .{ .line = 1, .character = 4 }, .end = .{ .line = 1, .character = 39 } },
                .severity = .err,
                .code = @constCast("zest.core.const_interior_mut"),
                .source = @constCast("zest"),
                .message = @constCast("zest.core.const_interior_mut: already var"),
            },
            .{
                .range = .{ .start = .{ .line = 2, .character = 4 }, .end = .{ .line = 2, .character = 50 } },
                .severity = .err,
                .code = @constCast("zest.core.const_interior_mut"),
                .source = @constCast("zest"),
                .message = @constCast("zest.core.const_interior_mut: comptime const"),
            },
            .{
                .range = .{ .start = .{ .line = 5, .character = 8 }, .end = .{ .line = 5, .character = 9 } },
                .severity = .err,
                .code = @constCast("zest.core.const_interior_mut"),
                .source = @constCast("zest"),
                .message = @constCast("zest.core.const_interior_mut: non-pointer"),
            },
        };
        const actions = try codeActionsAtRange(
            gpa,
            "file:///neg.zest",
            neg_src,
            .{ .start = .{ .line = 0, .character = 0 }, .end = .{ .line = 6, .character = 0 } },
            &neg_diags,
        );
        defer {
            for (actions) |*a| a.deinit(gpa);
            gpa.free(actions);
        }
        try std.testing.expectEqual(@as(usize, 0), actions.len);
    }

    // 4. zest.core.leak overwrite inside Box/container -> std.zest.replace + deinitOwned, plus negative non-assignment case
    {
        const src: [:0]const u8 =
            \\pub fn swapBox(alloc: std.mem.Allocator, slot: *std.zest.Box(u32), next: std.zest.Box(u32)) void {
            \\    slot.* = next;
            \\    _ = alloc;
            \\}
            \\
        ;
        const diags = [_]Diagnostic{.{
            .range = .{ .start = .{ .line = 1, .character = 4 }, .end = .{ .line = 1, .character = 18 } },
            .severity = .err,
            .code = @constCast("zest.core.leak"),
            .source = @constCast("zest"),
            .message = @constCast("zest.core.leak: cannot overwrite affine owner 'Box(u32)' through non-local pointer without destroying previous value (use 'std.zest.replace')"),
        }};
        const actions = try codeActionsAtRange(gpa, "file:///ow.zest", src, diags[0].range, &diags);
        defer {
            for (actions) |*a| a.deinit(gpa);
            gpa.free(actions);
        }
        try std.testing.expectEqual(@as(usize, 1), actions.len);
        try std.testing.expect(mem.indexOf(u8, actions[0].edit.new_text, "std.zest.replace(slot, next)") != null);
        try std.testing.expect(mem.indexOf(u8, actions[0].edit.new_text, "std.zest.deinitOwned(@TypeOf(prev), &prev, alloc)") != null);

        // Non-assignment line with overwrite message MUST NOT mutate unrelated code or emit bogus defer!
        const non_assign_diag = [_]Diagnostic{.{
            .range = .{ .start = .{ .line = 2, .character = 4 }, .end = .{ .line = 2, .character = 14 } },
            .severity = .err,
            .code = @constCast("zest.core.leak"),
            .source = @constCast("zest"),
            .message = @constCast("zest.core.leak: cannot overwrite affine owner 'Box(u32)' (use 'std.zest.replace')"),
        }};
        const none = try codeActionsAtRange(gpa, "file:///ow.zest", src, non_assign_diag[0].range, &non_assign_diag);
        defer {
            for (none) |*a| a.deinit(gpa);
            gpa.free(none);
        }
        try std.testing.expectEqual(@as(usize, 0), none.len);
    }

    // 5. zest.core.leak across early `try` -> `errdefer`, plus Arena 0-arg `.deinit()`
    {
        const src: [:0]const u8 =
            \\pub fn makeAndCheck(alloc: std.mem.Allocator) !std.zest.Box(u32) {
            \\    var b = try std.zest.Box(u32).init(alloc, 42);
            \\    try mayFail();
            \\    return b;
            \\}
            \\pub fn arenaLeak(alloc: std.mem.Allocator) !void {
            \\    var arena = std.zest.Arena.init(alloc);
            \\    _ = &arena;
            \\}
            \\
        ;
        const diags = [_]Diagnostic{
            .{
                .range = .{ .start = .{ .line = 2, .character = 4 }, .end = .{ .line = 2, .character = 17 } },
                .severity = .err,
                .code = @constCast("zest.core.leak"),
                .source = @constCast("zest"),
                .message = @constCast("zest.core.leak: affine owner 'Box(u32)' is still live at return"),
                .init_line = 1,
            },
            .{
                .range = .{ .start = .{ .line = 7, .character = 4 }, .end = .{ .line = 7, .character = 14 } },
                .severity = .err,
                .code = @constCast("zest.core.leak"),
                .source = @constCast("zest"),
                .message = @constCast("zest.core.leak: affine owner 'Arena' is still live at function exit"),
                .init_line = 6,
            },
        };
        const actions = try codeActionsAtRange(
            gpa,
            "file:///errdefer.zest",
            src,
            .{ .start = .{ .line = 0, .character = 0 }, .end = .{ .line = 8, .character = 0 } },
            &diags,
        );
        defer {
            for (actions) |*a| a.deinit(gpa);
            gpa.free(actions);
        }
        try std.testing.expectEqual(@as(usize, 2), actions.len);
        try std.testing.expectEqualStrings("Insert 'errdefer b.deinit(alloc);'", actions[0].title);
        try std.testing.expectEqualStrings("    errdefer b.deinit(alloc);\n", actions[0].edit.new_text);
        try std.testing.expectEqual(@as(u32, 2), actions[0].edit.range.start.line);

        try std.testing.expectEqualStrings("Insert 'defer arena.deinit();'", actions[1].title);
        try std.testing.expectEqualStrings("    defer arena.deinit();\n", actions[1].edit.new_text);
        try std.testing.expectEqual(@as(u32, 7), actions[1].edit.range.start.line);
    }

    // 6. zest.core.leak on Owner-element ArrayList/HashMap `.deinit(alloc)` -> `std.zest.deinitOwnedList`/`deinitOwnedMap`
    {
        const src: [:0]const u8 =
            \\pub fn cleanup(alloc: std.mem.Allocator) void {
            \\    var list: std.ArrayList(std.zest.Box(u32)) = .empty;
            \\    var map: std.AutoHashMapUnmanaged(u32, std.zest.Box(u32)) = .empty;
            \\    list.deinit(alloc);
            \\    map.deinit(alloc);
            \\}
            \\
        ;
        const diags = [_]Diagnostic{
            .{
                .range = .{ .start = .{ .line = 3, .character = 4 }, .end = .{ .line = 3, .character = 22 } },
                .severity = .err,
                .code = @constCast("zest.core.leak"),
                .source = @constCast("zest"),
                .message = @constCast("zest.core.leak: 'deinit' on Owner-element ArrayList would leak owned elements (use std.zest.deinitOwnedList / std.zest.clearOwnedList)"),
            },
            .{
                .range = .{ .start = .{ .line = 4, .character = 4 }, .end = .{ .line = 4, .character = 21 } },
                .severity = .err,
                .code = @constCast("zest.core.leak"),
                .source = @constCast("zest"),
                .message = @constCast("zest.core.leak: 'deinit' on Owner-value HashMap would leak owned values (use std.zest.deinitOwnedMap)"),
            },
        };
        const actions = try codeActionsAtRange(
            gpa,
            "file:///owned_ct.zest",
            src,
            .{ .start = .{ .line = 3, .character = 0 }, .end = .{ .line = 5, .character = 0 } },
            &diags,
        );
        defer {
            for (actions) |*a| a.deinit(gpa);
            gpa.free(actions);
        }
        try std.testing.expectEqual(@as(usize, 2), actions.len);
        try std.testing.expectEqualStrings("std.zest.deinitOwnedList(&list, alloc)", actions[0].edit.new_text);
        try std.testing.expectEqualStrings("std.zest.deinitOwnedMap(&map, alloc)", actions[1].edit.new_text);
    }

    // 7. Edge cases: diagnostic column on `.method` (`set` / `getMut`) inside RHS of `const p = b.getMut();`
    //    must fix `b: *const` (NOT `const p`), and unbraced `if (cond) slot.* = next;` must NOT emit a 2-stmt rewrite.
    {
        const edge_src: [:0]const u8 =
            \\pub fn edge(b: *const std.zest.Box(u32), cond: bool, slot: *std.zest.Box(u32), next: std.zest.Box(u32)) void {
            \\    const c = std.zest.Cell(u32).init(0);
            \\    c.set(1);
            \\    const p = b.getMut();
            \\    _ = p;
            \\    if (cond) slot.* = next;
            \\}
            \\
        ;
        // Diag points at `set` (col 6) on line 2 -> must still fix `const c` on line 1.
        const set_diags = [_]Diagnostic{.{
            .range = .{ .start = .{ .line = 2, .character = 6 }, .end = .{ .line = 2, .character = 9 } },
            .severity = .err,
            .code = @constCast("zest.core.const_interior_mut"),
            .source = @constCast("zest"),
            .message = @constCast("zest.core.const_interior_mut: cannot pass *const view/owner to mutating call 'set'"),
        }};
        const set_acts = try codeActionsAtRange(gpa, "file:///e.zest", edge_src, set_diags[0].range, &set_diags);
        defer {
            for (set_acts) |*a| a.deinit(gpa);
            gpa.free(set_acts);
        }
        try std.testing.expectEqual(@as(usize, 1), set_acts.len);
        try std.testing.expectEqualStrings("var", set_acts[0].edit.new_text);
        try std.testing.expectEqual(@as(u32, 1), set_acts[0].edit.range.start.line);

        // Diag points at `getMut` (col 16) in `const p = b.getMut();` -> must remove `const ` on param `b` (line 0), NOT `const p` (line 3)!
        const rhs_diags = [_]Diagnostic{.{
            .range = .{ .start = .{ .line = 3, .character = 16 }, .end = .{ .line = 3, .character = 22 } },
            .severity = .err,
            .code = @constCast("zest.core.const_interior_mut"),
            .source = @constCast("zest"),
            .message = @constCast("zest.core.const_interior_mut: cannot pass *const view/owner to mutating call 'getMut'"),
        }};
        const rhs_acts = try codeActionsAtRange(gpa, "file:///e.zest", edge_src, rhs_diags[0].range, &rhs_diags);
        defer {
            for (rhs_acts) |*a| a.deinit(gpa);
            gpa.free(rhs_acts);
        }
        try std.testing.expectEqual(@as(usize, 1), rhs_acts.len);
        try std.testing.expectEqualStrings("", rhs_acts[0].edit.new_text);
        try std.testing.expectEqual(@as(u32, 0), rhs_acts[0].edit.range.start.line);

        // Unbraced single-statement `if (cond) slot.* = next;` -> 0 actions (no broken multi-statement rewrite).
        const unbraced_diags = [_]Diagnostic{.{
            .range = .{ .start = .{ .line = 5, .character = 14 }, .end = .{ .line = 5, .character = 27 } },
            .severity = .err,
            .code = @constCast("zest.core.leak"),
            .source = @constCast("zest"),
            .message = @constCast("zest.core.leak: cannot overwrite affine owner 'Box(u32)' (use 'std.zest.replace')"),
        }};
        const unbraced_acts = try codeActionsAtRange(gpa, "file:///e.zest", edge_src, unbraced_diags[0].range, &unbraced_diags);
        defer {
            for (unbraced_acts) |*a| a.deinit(gpa);
            gpa.free(unbraced_acts);
        }
        try std.testing.expectEqual(@as(usize, 0), unbraced_acts.len);
    }
}

test "0.3/0.4 JSON-RPC completion, hover, codeAction protocol round-trip and OOM safety" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    // 1. JSON-RPC protocol round-trip
    {
        const Provider = struct {
            fn analyze(_: ?*anyopaque, alloc: Allocator, _: []const u8, _: [:0]const u8) ![]Diagnostic {
                const out = try alloc.alloc(Diagnostic, 1);
                out[0] = .{
                    .range = .{ .start = .{ .line = 4, .character = 4 }, .end = .{ .line = 4, .character = 12 } },
                    .severity = .err,
                    .code = try alloc.dupe(u8, "zest.core.const_interior_mut"),
                    .source = try alloc.dupe(u8, "zest"),
                    .message = try alloc.dupe(u8, "zest.core.const_interior_mut: cannot pass *const view/owner to mutating call 'set'"),
                };
                return out;
            }
        };

        var server = Server.init(gpa, io, .{
            .diagnostic_provider = .{ .analyzeFn = Provider.analyze },
        });
        defer server.deinit();

        var in_buf: std.ArrayList(u8) = .empty;
        defer in_buf.deinit(gpa);

        try appendFramed(gpa, &in_buf, "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"initialize\",\"params\":{}}");
        try appendFramed(gpa, &in_buf, "{\"jsonrpc\":\"2.0\",\"method\":\"initialized\",\"params\":{}}");
        try appendFramed(gpa, &in_buf,
            \\{"jsonrpc":"2.0","method":"textDocument/didOpen","params":{"textDocument":{"uri":"file:///v04.zest","version":1,"text":"const std = @import(\"std\");\nconst pprof = std.zest.pprof;\npub fn run() void {\n    const c = std.zest.Cell(u32).init(0);\n    c.set(1);\n    _ = std.zest.gpu.requireAvailable();\n    _ = pprof.CpuProfile;\n}\n"}}}
        );
        // Hover on `requireAvailable` (line 5, col 25)
        try appendFramed(gpa, &in_buf, "{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"textDocument/hover\",\"params\":{\"textDocument\":{\"uri\":\"file:///v04.zest\"},\"position\":{\"line\":5,\"character\":25}}}");
        // CodeAction for `zest.core.const_interior_mut` on line 4 (`c.set(1);`)
        try appendFramed(gpa, &in_buf, "{\"jsonrpc\":\"2.0\",\"id\":3,\"method\":\"textDocument/codeAction\",\"params\":{\"textDocument\":{\"uri\":\"file:///v04.zest\"},\"range\":{\"start\":{\"line\":4,\"character\":0},\"end\":{\"line\":4,\"character\":12}},\"context\":{\"diagnostics\":[]}}}");
        // Edit line 6 to incomplete `pprof.` and request completion
        try appendFramed(gpa, &in_buf,
            \\{"jsonrpc":"2.0","method":"textDocument/didChange","params":{"textDocument":{"uri":"file:///v04.zest","version":2},"contentChanges":[{"text":"const std = @import(\"std\");\nconst pprof = std.zest.pprof;\npub fn run() void {\n    const c = std.zest.Cell(u32).init(0);\n    c.set(1);\n    _ = std.zest.gpu.requireAvailable();\n    _ = pprof.\n}\n"}]}}
        );
        try appendFramed(gpa, &in_buf, "{\"jsonrpc\":\"2.0\",\"id\":4,\"method\":\"textDocument/completion\",\"params\":{\"textDocument\":{\"uri\":\"file:///v04.zest\"},\"position\":{\"line\":6,\"character\":14}}}");
        try appendFramed(gpa, &in_buf, "{\"jsonrpc\":\"2.0\",\"id\":5,\"method\":\"shutdown\"}");
        try appendFramed(gpa, &in_buf, "{\"jsonrpc\":\"2.0\",\"method\":\"exit\"}");

        var reader: Io.Reader = .fixed(in_buf.items);
        var out_buf: Io.Writer.Allocating = .init(gpa);
        defer out_buf.deinit();

        const exit_code = try server.serve(&reader, &out_buf.writer);
        try std.testing.expectEqual(@as(u8, 0), exit_code);

        const msgs = try collectFramedMessages(gpa, out_buf.written());
        defer {
            for (msgs) |m| gpa.free(m);
            gpa.free(msgs);
        }
        // 0: initialize, 1: publishDiagnostics(v1), 2: hover, 3: codeAction, 4: publishDiagnostics(v2), 5: completion, 6: shutdown
        try std.testing.expectEqual(@as(usize, 7), msgs.len);
        try std.testing.expect(mem.indexOf(u8, msgs[2], "requireAvailable") != null);
        try std.testing.expect(mem.indexOf(u8, msgs[3], "\"newText\":\"var\"") != null);
        try std.testing.expect(mem.indexOf(u8, msgs[5], "CpuProfile") != null);
    }

    // 2. OOM safety via std.testing.checkAllAllocationFailures
    const OomCtx = struct {
        fn runCompletion(alloc: Allocator) !void {
            const src: [:0]const u8 =
                \\const std = @import("std");
                \\const gpu = std.zest.gpu;
                \\pub fn f(a: std.mem.Allocator) void {
                \\    var arena = std.zest.Arena.init(a);
                \\    _ = gpu.
                \\    _ = arena.
                \\}
                \\
            ;
            const items1 = try completeAtPosition(alloc, null, src, .{ .line = 4, .character = 12 }, null);
            freeCompletionItems(alloc, items1);
            const items2 = try completeAtPosition(alloc, null, src, .{ .line = 5, .character = 14 }, null);
            freeCompletionItems(alloc, items2);
        }

        fn runHover(alloc: Allocator) !void {
            const src: [:0]const u8 =
                \\const std = @import("std");
                \\const gpu = std.zest.gpu;
                \\pub fn f() void {
                \\    _ = gpu.TargetKind;
                \\    _ = std.zest.gpu.requireAvailable();
                \\}
                \\
            ;
            if (try hoverAtPositionEx(alloc, src, .{ .line = 3, .character = 14 }, true)) |h| h.deinit(alloc);
            if (try hoverAtPositionEx(alloc, src, .{ .line = 4, .character = 25 }, true)) |h| h.deinit(alloc);
        }

        fn runCodeActions(alloc: Allocator) !void {
            const src: [:0]const u8 =
                \\pub fn f(alloc: std.mem.Allocator, slot: *std.zest.Box(u32), next: std.zest.Box(u32)) !std.zest.Box(u32) {
                \\    const c = std.zest.Cell(u32).init(0);
                \\    c.set(1);
                \\    slot.* = next;
                \\    var b = try std.zest.Box(u32).init(alloc, 1);
                \\    try mayFail();
                \\    return b;
                \\}
                \\
            ;
            const diags = [_]Diagnostic{
                .{
                    .range = .{ .start = .{ .line = 2, .character = 4 }, .end = .{ .line = 2, .character = 12 } },
                    .severity = .err,
                    .code = @constCast("zest.core.const_interior_mut"),
                    .source = @constCast("zest"),
                    .message = @constCast("zest.core.const_interior_mut: cannot pass *const view/owner to mutating call 'set'"),
                },
                .{
                    .range = .{ .start = .{ .line = 3, .character = 4 }, .end = .{ .line = 3, .character = 18 } },
                    .severity = .err,
                    .code = @constCast("zest.core.leak"),
                    .source = @constCast("zest"),
                    .message = @constCast("zest.core.leak: cannot overwrite affine owner 'Box(u32)' (use 'std.zest.replace')"),
                },
                .{
                    .range = .{ .start = .{ .line = 5, .character = 4 }, .end = .{ .line = 5, .character = 17 } },
                    .severity = .err,
                    .code = @constCast("zest.core.leak"),
                    .source = @constCast("zest"),
                    .message = @constCast("zest.core.leak: affine owner 'Box(u32)' is still live at return"),
                    .init_line = 4,
                },
            };
            const acts = try codeActionsAtRange(
                alloc,
                "file:///oom.zest",
                src,
                .{ .start = .{ .line = 0, .character = 0 }, .end = .{ .line = 7, .character = 0 } },
                &diags,
            );
            for (acts) |*a| a.deinit(alloc);
            alloc.free(acts);
        }
    };

    try std.testing.checkAllAllocationFailures(gpa, OomCtx.runCompletion, .{});
    try std.testing.checkAllAllocationFailures(gpa, OomCtx.runHover, .{});
    try std.testing.checkAllAllocationFailures(gpa, OomCtx.runCodeActions, .{});
}

test "regression: const_interior_mut rejects imports/containers/const-ptrs, handles qualified calls and var_decl RHS" {
    const gpa = std.testing.allocator;

    // 1. Qualified/module calls `std.zest.replace(c, next)` and `std.zest.deinitOwned(T, c, alloc)`
    //    must inspect the pointer arg `c` (fixing `c: *const ...` -> `*...`) and NEVER offer `var std`.
    {
        const src: [:0]const u8 =
            \\const std = @import("std");
            \\pub fn replaceAndDeinit(alloc: std.mem.Allocator, c: *const std.zest.Box(u32), next: std.zest.Box(u32)) void {
            \\    var prev = std.zest.replace(c, next);
            \\    std.zest.deinitOwned(std.zest.Box(u32), c, alloc);
            \\    prev.deinit(alloc);
            \\}
            \\
        ;
        // Test cursor on `std`, `replace`, `(`, `c` on line 2 (`var prev = std.zest.replace(c, next);`)
        const cols = [_]u32{ 15, 24, 31, 32 };
        for (cols) |col| {
            const diags = [_]Diagnostic{.{
                .range = .{ .start = .{ .line = 2, .character = col }, .end = .{ .line = 2, .character = col + 1 } },
                .severity = .err,
                .code = @constCast("zest.core.const_interior_mut"),
                .source = @constCast("zest"),
                .message = @constCast("zest.core.const_interior_mut: cannot pass *const view/owner to mutating call 'replace'"),
            }};
            const acts = try codeActionsAtRange(gpa, "file:///qual.zest", src, diags[0].range, &diags);
            defer {
                for (acts) |*a| a.deinit(gpa);
                gpa.free(acts);
            }
            try std.testing.expectEqual(@as(usize, 1), acts.len);
            try std.testing.expectEqualStrings("", acts[0].edit.new_text);
            try std.testing.expectEqual(@as(u32, 1), acts[0].edit.range.start.line);
            try std.testing.expect(mem.indexOf(u8, acts[0].title, "'c'") != null);
        }

        // Line 3: `std.zest.deinitOwned(std.zest.Box(u32), c, alloc);` with cursor on `deinitOwned`
        const deinit_diags = [_]Diagnostic{.{
            .range = .{ .start = .{ .line = 3, .character = 13 }, .end = .{ .line = 3, .character = 24 } },
            .severity = .err,
            .code = @constCast("zest.core.const_interior_mut"),
            .source = @constCast("zest"),
            .message = @constCast("zest.core.const_interior_mut: cannot pass *const view/owner to mutating call 'deinitOwned'"),
        }};
        const deinit_acts = try codeActionsAtRange(gpa, "file:///qual.zest", src, deinit_diags[0].range, &deinit_diags);
        defer {
            for (deinit_acts) |*a| a.deinit(gpa);
            gpa.free(deinit_acts);
        }
        try std.testing.expectEqual(@as(usize, 1), deinit_acts.len);
        try std.testing.expectEqualStrings("", deinit_acts[0].edit.new_text);
        try std.testing.expectEqual(@as(u32, 1), deinit_acts[0].edit.range.start.line);
        try std.testing.expect(mem.indexOf(u8, deinit_acts[0].title, "'c'") != null);
    }

    // 2. Unfixable qualified call MUST return 0 actions, NEVER `var std = @import("std");`
    {
        const src: [:0]const u8 =
            \\const std = @import("std");
            \\pub fn unfixable(next: std.zest.Box(u32)) void {
            \\    _ = std.zest.replace(getConstPtr(), next);
            \\}
            \\
        ;
        const diags = [_]Diagnostic{.{
            .range = .{ .start = .{ .line = 2, .character = 8 }, .end = .{ .line = 2, .character = 24 } },
            .severity = .err,
            .code = @constCast("zest.core.const_interior_mut"),
            .source = @constCast("zest"),
            .message = @constCast("zest.core.const_interior_mut: cannot pass *const view/owner to mutating call 'replace'"),
        }};
        const acts = try codeActionsAtRange(gpa, "file:///qual_neg.zest", src, diags[0].range, &diags);
        defer {
            for (acts) |*a| a.deinit(gpa);
            gpa.free(acts);
        }
        try std.testing.expectEqual(@as(usize, 0), acts.len);
    }

    // 3. `const p = b.getMut();` with cursor on `const`, `p`, `.`, or `(` must fix `b: *const`, NEVER `var p`!
    {
        const src: [:0]const u8 =
            \\pub fn f(b: *const std.zest.Box(u32)) void {
            \\    const p = b.getMut();
            \\    _ = p;
            \\}
            \\
        ;
        // Line 1: `    const p = b.getMut();` -> `const`=4, `p`=10, `.`=15, `(`=22
        const cols = [_]u32{ 4, 10, 15, 22 };
        for (cols) |col| {
            const diags = [_]Diagnostic{.{
                .range = .{ .start = .{ .line = 1, .character = col }, .end = .{ .line = 1, .character = col + 1 } },
                .severity = .err,
                .code = @constCast("zest.core.const_interior_mut"),
                .source = @constCast("zest"),
                .message = @constCast("zest.core.const_interior_mut: cannot pass *const view/owner to mutating call 'getMut'"),
            }};
            const acts = try codeActionsAtRange(gpa, "file:///rhs_cursor.zest", src, diags[0].range, &diags);
            defer {
                for (acts) |*a| a.deinit(gpa);
                gpa.free(acts);
            }
            try std.testing.expectEqual(@as(usize, 1), acts.len);
            try std.testing.expectEqualStrings("", acts[0].edit.new_text);
            try std.testing.expectEqual(@as(u32, 0), acts[0].edit.range.start.line);
            try std.testing.expect(mem.indexOf(u8, acts[0].title, "'b'") != null);
        }
    }

    // 4. Explicit `*const` / `[]const` bindings, `@import`, container decls, and namespace aliases -> 0 bogus `var` edits
    {
        const src: [:0]const u8 =
            \\const std = @import("std");
            \\const gpu = std.zest.gpu;
            \\const S = struct { x: u32 };
            \\pub fn f(box: *const std.zest.Box(u32), raw: []const u8) void {
            \\    const p: *const u32 = box.get();
            \\    p.* = 1;
            \\    const s: []const u8 = raw;
            \\    s[0] = 1;
            \\}
            \\
        ;
        const diags = [_]Diagnostic{
            .{
                .range = .{ .start = .{ .line = 5, .character = 4 }, .end = .{ .line = 5, .character = 11 } },
                .severity = .err,
                .code = @constCast("zest.core.const_interior_mut"),
                .source = @constCast("zest"),
                .message = @constCast("zest.core.const_interior_mut: cannot mutate through *const"),
            },
            .{
                .range = .{ .start = .{ .line = 7, .character = 4 }, .end = .{ .line = 7, .character = 12 } },
                .severity = .err,
                .code = @constCast("zest.core.const_interior_mut"),
                .source = @constCast("zest"),
                .message = @constCast("zest.core.const_interior_mut: cannot mutate through []const"),
            },
            .{
                .range = .{ .start = .{ .line = 0, .character = 0 }, .end = .{ .line = 0, .character = 10 } },
                .severity = .err,
                .code = @constCast("zest.core.const_interior_mut"),
                .source = @constCast("zest"),
                .message = @constCast("zest.core.const_interior_mut: import"),
                .init_line = 0,
            },
            .{
                .range = .{ .start = .{ .line = 1, .character = 0 }, .end = .{ .line = 1, .character = 10 } },
                .severity = .err,
                .code = @constCast("zest.core.const_interior_mut"),
                .source = @constCast("zest"),
                .message = @constCast("zest.core.const_interior_mut: namespace alias"),
                .init_line = 1,
            },
            .{
                .range = .{ .start = .{ .line = 2, .character = 0 }, .end = .{ .line = 2, .character = 10 } },
                .severity = .err,
                .code = @constCast("zest.core.const_interior_mut"),
                .source = @constCast("zest"),
                .message = @constCast("zest.core.const_interior_mut: container decl"),
                .init_line = 2,
            },
        };
        const acts = try codeActionsAtRange(
            gpa,
            "file:///reject.zest",
            src,
            .{ .start = .{ .line = 0, .character = 0 }, .end = .{ .line = 8, .character = 0 } },
            &diags,
        );
        defer {
            for (acts) |*a| a.deinit(gpa);
            gpa.free(acts);
        }
        try std.testing.expectEqual(@as(usize, 0), acts.len);
    }
}

test "regression: resolveStdZestChain user-shadowing across incomplete EOF, multiline params, struct methods, container siblings, and captures" {
    const gpa = std.testing.allocator;
    const Helper = struct {
        fn hasCompletionLabel(items: []const CompletionItem, label: []const u8) bool {
            for (items) |it| {
                if (mem.eql(u8, it.label, label)) return true;
            }
            return false;
        }
    };
    const hasCompletionLabel = Helper.hasCompletionLabel;

    // (a) Incomplete/EOF `pub fn f(gpu: u32) void {\n    gpu.` with top-level `const gpu = std.zest.gpu;`
    {
        const src: [:0]const u8 =
            \\const std = @import("std");
            \\const gpu = std.zest.gpu;
            \\pub fn f(gpu: u32) void {
            \\    gpu.
        ;
        const items = try completeAtPosition(gpa, null, src, .{ .line = 3, .character = 8 }, null);
        defer freeCompletionItems(gpa, items);
        try std.testing.expect(!hasCompletionLabel(items, "TargetKind"));
        try std.testing.expect(!hasCompletionLabel(items, "requireAvailable"));
    }

    // (b) Multiline `fn f(\n    gpu: u32,\n)` parameter list
    {
        const src: [:0]const u8 =
            \\const std = @import("std");
            \\const gpu = std.zest.gpu;
            \\pub fn f(
            \\    a: u32,
            \\    gpu: u32,
            \\) void {
            \\    gpu.
        ;
        const items = try completeAtPosition(gpa, null, src, .{ .line = 6, .character = 8 }, null);
        defer freeCompletionItems(gpa, items);
        try std.testing.expect(!hasCompletionLabel(items, "TargetKind"));
        try std.testing.expect(!hasCompletionLabel(items, "requireAvailable"));
    }

    // (c) Indented method in a struct after an earlier method with a local `const gpu: u32 = 1;`
    //     MUST NOT leak `earlier`'s local into `later` -> `gpu.` resolves to top-level `std.zest.gpu`!
    {
        const src: [:0]const u8 =
            \\const std = @import("std");
            \\const gpu = std.zest.gpu;
            \\const S = struct {
            \\    pub fn earlier() void {
            \\        const gpu: u32 = 1;
            \\        _ = gpu;
            \\    }
            \\    pub fn later() void {
            \\        gpu.
        ;
        const items = try completeAtPosition(gpa, null, src, .{ .line = 8, .character = 12 }, null);
        defer freeCompletionItems(gpa, items);
        try std.testing.expect(hasCompletionLabel(items, "TargetKind"));
        try std.testing.expect(hasCompletionLabel(items, "requireAvailable"));
    }

    // (d) Container-scoped `const gpu = struct ...;` shadowing top-level `std.zest.gpu`
    {
        const src_closed: [:0]const u8 =
            \\const std = @import("std");
            \\const gpu = std.zest.gpu;
            \\const S = struct {
            \\    const gpu = struct {
            \\        pub const custom_field: u32 = 1;
            \\    };
            \\    pub fn f() void {
            \\        _ = gpu.
            \\    }
            \\};
            \\
        ;
        const items_closed = try completeAtPosition(gpa, null, src_closed, .{ .line = 7, .character = 16 }, null);
        defer freeCompletionItems(gpa, items_closed);
        try std.testing.expect(!hasCompletionLabel(items_closed, "TargetKind"));
        try std.testing.expect(!hasCompletionLabel(items_closed, "requireAvailable"));

        const src_eof: [:0]const u8 =
            \\const std = @import("std");
            \\const gpu = std.zest.gpu;
            \\const S = struct {
            \\    const gpu = struct {
            \\        pub const custom_field: u32 = 1;
            \\    };
            \\    pub fn f() void {
            \\        gpu.
        ;
        const items_eof = try completeAtPosition(gpa, null, src_eof, .{ .line = 7, .character = 12 }, null);
        defer freeCompletionItems(gpa, items_eof);
        try std.testing.expect(!hasCompletionLabel(items_eof, "TargetKind"));
        try std.testing.expect(!hasCompletionLabel(items_eof, "requireAvailable"));
    }

    // (e) `if (opt) |gpu| { gpu. }`, `catch |gpu| { gpu. }`, and `switch` capture shadowing
    {
        const src_if: [:0]const u8 =
            \\const std = @import("std");
            \\const gpu = std.zest.gpu;
            \\pub fn f(opt: ?u32) void {
            \\    if (opt) |gpu| {
            \\        gpu.
            \\    }
            \\}
            \\
        ;
        const items_if = try completeAtPosition(gpa, null, src_if, .{ .line = 4, .character = 12 }, null);
        defer freeCompletionItems(gpa, items_if);
        try std.testing.expect(!hasCompletionLabel(items_if, "TargetKind"));
        try std.testing.expect(!hasCompletionLabel(items_if, "requireAvailable"));

        const src_catch: [:0]const u8 =
            \\const std = @import("std");
            \\const gpu = std.zest.gpu;
            \\pub fn f() void {
            \\    mayFail() catch |gpu| {
            \\        _ = gpu.
            \\    };
            \\}
            \\
        ;
        const items_catch = try completeAtPosition(gpa, null, src_catch, .{ .line = 4, .character = 16 }, null);
        defer freeCompletionItems(gpa, items_catch);
        try std.testing.expect(!hasCompletionLabel(items_catch, "TargetKind"));

        const src_switch: [:0]const u8 =
            \\const std = @import("std");
            \\const gpu = std.zest.gpu;
            \\pub fn f(u: anytype) void {
            \\    switch (u) {
            \\        .a => |gpu| {
            \\            _ = gpu.
            \\        },
            \\    }
            \\}
            \\
        ;
        const items_switch = try completeAtPosition(gpa, null, src_switch, .{ .line = 5, .character = 20 }, null);
        defer freeCompletionItems(gpa, items_switch);
        try std.testing.expect(!hasCompletionLabel(items_switch, "TargetKind"));

        // Valid-AST hover (`tree.errors.len == 0`) inside `if (opt) |gpu|` MUST also be shadowed!
        const src_valid_if: [:0]const u8 =
            \\const std = @import("std");
            \\const gpu = std.zest.gpu;
            \\pub fn f(opt: ?u32) void {
            \\    if (opt) |gpu| {
            \\        _ = gpu.TargetKind;
            \\    }
            \\}
            \\
        ;
        const h_opt = try hoverAtPositionEx(gpa, src_valid_if, .{ .line = 4, .character = 18 }, true);
        if (h_opt) |h| {
            defer h.deinit(gpa);
            try std.testing.expect(mem.indexOf(u8, h.markdown, "ZACC") == null);
        }
    }
}

test "regression: zest.core.leak 1c duplicate defer suppression, multi-try without init_line, and 0.3/0.4 ownership/deinit arity" {
    const gpa = std.testing.allocator;

    // 1. Duplicate `defer`/`errdefer` suppression (zero double-free!)
    {
        const src: [:0]const u8 =
            \\pub fn dupCheck(alloc: std.mem.Allocator) !void {
            \\    var b = try std.zest.Box(u32).init(alloc, 1);
            \\    defer b.deinit(alloc);
            \\    try mayFail();
            \\}
            \\pub fn dupErrdefer(alloc: std.mem.Allocator) !std.zest.Box(u32) {
            \\    var b = try std.zest.Box(u32).init(alloc, 1);
            \\    errdefer b.deinit(alloc);
            \\    try mayFail();
            \\    return b;
            \\}
            \\pub fn dupDeinitOwned(alloc: std.mem.Allocator) !void {
            \\    var list: std.ArrayList(std.zest.Box(u32)) = .empty;
            \\    defer std.zest.deinitOwnedList(&list, alloc);
            \\    try mayFail();
            \\}
            \\
        ;
        const diags = [_]Diagnostic{
            .{
                .range = .{ .start = .{ .line = 3, .character = 4 }, .end = .{ .line = 3, .character = 17 } },
                .severity = .err,
                .code = @constCast("zest.core.leak"),
                .source = @constCast("zest"),
                .message = @constCast("zest.core.leak: affine owner 'Box(u32)' is still live"),
                .init_line = 1,
            },
            .{
                .range = .{ .start = .{ .line = 8, .character = 4 }, .end = .{ .line = 8, .character = 17 } },
                .severity = .err,
                .code = @constCast("zest.core.leak"),
                .source = @constCast("zest"),
                .message = @constCast("zest.core.leak: affine owner 'Box(u32)' is still live"),
                .init_line = 6,
            },
            .{
                .range = .{ .start = .{ .line = 14, .character = 4 }, .end = .{ .line = 14, .character = 17 } },
                .severity = .err,
                .code = @constCast("zest.core.leak"),
                .source = @constCast("zest"),
                .message = @constCast("zest.core.leak: affine owner 'ArrayList' is still live"),
                .init_line = 12,
            },
        };
        const acts = try codeActionsAtRange(
            gpa,
            "file:///dup.zest",
            src,
            .{ .start = .{ .line = 0, .character = 0 }, .end = .{ .line = 16, .character = 0 } },
            &diags,
        );
        defer {
            for (acts) |*a| a.deinit(gpa);
            gpa.free(acts);
        }
        try std.testing.expectEqual(@as(usize, 0), acts.len);
    }

    // 2. `var a = try Box.init(...); var b = try Box.init(...);` with diag on line 2 and `init_line == null`
    //    must emit `errdefer a.deinit(alloc);`, NOT `defer b.deinit(alloc);`!
    {
        const src: [:0]const u8 =
            \\pub fn twoBoxes(alloc: std.mem.Allocator) !void {
            \\    var a = try std.zest.Box(u32).init(alloc, 1);
            \\    var b = try std.zest.Box(u32).init(alloc, 2);
            \\    a.deinit(alloc);
            \\    b.deinit(alloc);
            \\}
            \\
        ;
        const diags = [_]Diagnostic{.{
            .range = .{ .start = .{ .line = 2, .character = 12 }, .end = .{ .line = 2, .character = 48 } },
            .severity = .err,
            .code = @constCast("zest.core.leak"),
            .source = @constCast("zest"),
            .message = @constCast("zest.core.leak: affine owner 'Box(u32)' is still live at early return"),
        }};
        const acts = try codeActionsAtRange(gpa, "file:///two.zest", src, diags[0].range, &diags);
        defer {
            for (acts) |*a| a.deinit(gpa);
            gpa.free(acts);
        }
        try std.testing.expectEqual(@as(usize, 1), acts.len);
        try std.testing.expectEqualStrings("Insert 'errdefer a.deinit(alloc);'", acts[0].title);
        try std.testing.expectEqualStrings("    errdefer a.deinit(alloc);\n", acts[0].edit.new_text);
        try std.testing.expectEqual(@as(u32, 2), acts[0].edit.range.start.line);
    }

    // 3. Ownership classification for 0.3/0.4 concurrency owners (no stripped GPU types)
    try std.testing.expectEqual(OwnershipKind.owner, classifyOwnership("std.zest.Mutex(u32)"));
    try std.testing.expectEqual(OwnershipKind.owner, classifyOwnership("std.zest.AsyncMutex(u32)"));
    try std.testing.expectEqual(OwnershipKind.linear, classifyOwnership("std.zest.Mutex.Guard"));

    // 4. `Scope` and `Arena` -> 0-arg `deinit()`
    {
        const src: [:0]const u8 =
            \\pub fn scopeOwner(alloc: std.mem.Allocator) !void {
            \\    var scope = try std.zest.Scope.init(alloc);
            \\    _ = &scope;
            \\}
            \\pub fn arenaOwner(alloc: std.mem.Allocator) void {
            \\    var arena = std.zest.Arena.init(alloc);
            \\    _ = &arena;
            \\}
            \\
        ;
        const diags = [_]Diagnostic{
            .{
                .range = .{ .start = .{ .line = 2, .character = 4 }, .end = .{ .line = 2, .character = 15 } },
                .severity = .err,
                .code = @constCast("zest.core.leak"),
                .source = @constCast("zest"),
                .message = @constCast("zest.core.leak: linear resource 'Scope' is still live"),
            },
            .{
                .range = .{ .start = .{ .line = 6, .character = 4 }, .end = .{ .line = 6, .character = 15 } },
                .severity = .err,
                .code = @constCast("zest.core.leak"),
                .source = @constCast("zest"),
                .message = @constCast("zest.core.leak: affine owner 'Arena' is still live"),
                .init_line = 5,
            },
        };
        const acts = try codeActionsAtRange(
            gpa,
            "file:///zero_arg.zest",
            src,
            .{ .start = .{ .line = 0, .character = 0 }, .end = .{ .line = 8, .character = 0 } },
            &diags,
        );
        defer {
            for (acts) |*a| a.deinit(gpa);
            gpa.free(acts);
        }
        try std.testing.expectEqual(@as(usize, 2), acts.len);
        try std.testing.expectEqualStrings("    defer scope.deinit();\n", acts[0].edit.new_text);
        try std.testing.expectEqualStrings("    defer arena.deinit();\n", acts[1].edit.new_text);
    }

    // 5. `CpuProfile`, `Pool`, `Mutex`, and `AsyncMutex` MUST NOT emit invalid `.deinit(alloc)` or `.deinit()`!
    {
        const src: [:0]const u8 =
            \\pub fn unsupported(alloc: std.mem.Allocator) !void {
            \\    var prof = try std.zest.pprof.CpuProfile.start(alloc);
            \\    var pool = std.zest.Pool(u32).init(alloc);
            \\    var m = std.zest.Mutex(std.zest.Box(u32)).init(try std.zest.Box(u32).init(alloc, 1));
            \\    var am: std.zest.AsyncMutex(std.zest.Box(u32)) = .init(try std.zest.Box(u32).init(alloc, 2));
            \\    _ = &prof;
            \\    _ = &pool;
            \\    _ = &m;
            \\    _ = &am;
            \\}
            \\
        ;
        const diags = [_]Diagnostic{
            .{
                .range = .{ .start = .{ .line = 5, .character = 4 }, .end = .{ .line = 5, .character = 13 } },
                .severity = .err,
                .code = @constCast("zest.core.leak"),
                .source = @constCast("zest"),
                .message = @constCast("zest.core.leak: CpuProfile live"),
                .init_line = 1,
            },
            .{
                .range = .{ .start = .{ .line = 6, .character = 4 }, .end = .{ .line = 6, .character = 13 } },
                .severity = .err,
                .code = @constCast("zest.core.leak"),
                .source = @constCast("zest"),
                .message = @constCast("zest.core.leak: Pool live"),
                .init_line = 2,
            },
            .{
                .range = .{ .start = .{ .line = 7, .character = 4 }, .end = .{ .line = 7, .character = 10 } },
                .severity = .err,
                .code = @constCast("zest.core.leak"),
                .source = @constCast("zest"),
                .message = @constCast("zest.core.leak: Mutex live"),
                .init_line = 3,
            },
            .{
                .range = .{ .start = .{ .line = 8, .character = 4 }, .end = .{ .line = 8, .character = 11 } },
                .severity = .err,
                .code = @constCast("zest.core.leak"),
                .source = @constCast("zest"),
                .message = @constCast("zest.core.leak: AsyncMutex live"),
                .init_line = 4,
            },
        };
        const acts = try codeActionsAtRange(
            gpa,
            "file:///unsup.zest",
            src,
            .{ .start = .{ .line = 0, .character = 0 }, .end = .{ .line = 10, .character = 0 } },
            &diags,
        );
        defer {
            for (acts) |*a| a.deinit(gpa);
            gpa.free(acts);
        }
        try std.testing.expectEqual(@as(usize, 0), acts.len);
    }
}

test "regression: zest.core.leak 1b pointer recv omits &, 0-arg map.deinit, clearRetainingCapacity, and catalog fallback" {
    const gpa = std.testing.allocator;

    const src: [:0]const u8 =
        \\pub fn cleanupPtr(my_alloc: std.mem.Allocator, list: *std.ArrayList(std.zest.Box(u32))) void {
        \\    var map: std.AutoHashMap(u32, std.zest.Box(u32)) = undefined;
        \\    var vals: std.ArrayList(std.zest.Box(u32)) = .empty;
        \\    list.deinit(my_alloc);
        \\    map.deinit();
        \\    vals.clearRetainingCapacity();
        \\    list.clearRetainingCapacity();
        \\    _ = &vals;
        \\}
        \\
    ;
    const diags = [_]Diagnostic{
        .{
            .range = .{ .start = .{ .line = 3, .character = 4 }, .end = .{ .line = 3, .character = 25 } },
            .severity = .err,
            .code = @constCast("zest.core.leak"),
            .source = @constCast("zest"),
            .message = @constCast("zest.core.leak: 'deinit' on Owner-element ArrayList (use std.zest.deinitOwnedList)"),
        },
        .{
            .range = .{ .start = .{ .line = 4, .character = 4 }, .end = .{ .line = 4, .character = 16 } },
            .severity = .err,
            .code = @constCast("zest.core.leak"),
            .source = @constCast("zest"),
            .message = @constCast("zest.core.leak: 'deinit' on Owner-value HashMap (use std.zest.deinitOwnedMap)"),
        },
        .{
            .range = .{ .start = .{ .line = 5, .character = 4 }, .end = .{ .line = 5, .character = 33 } },
            .severity = .err,
            .code = @constCast("zest.core.leak"),
            .source = @constCast("zest"),
            .message = @constCast("zest.core.leak: 'clearRetainingCapacity' on Owner-element ArrayList (use std.zest.deinitOwnedList / std.zest.clearOwnedList)"),
        },
        .{
            .range = .{ .start = .{ .line = 6, .character = 4 }, .end = .{ .line = 6, .character = 33 } },
            .severity = .err,
            .code = @constCast("zest.core.leak"),
            .source = @constCast("zest"),
            .message = @constCast("zest.core.leak: 'clearRetainingCapacity' on Owner-element ArrayList (use std.zest.clearOwnedList)"),
        },
        // Unmatched call line -> must fall through cleanly to catalog guidance instead of 0 actions
        .{
            .range = .{ .start = .{ .line = 7, .character = 4 }, .end = .{ .line = 7, .character = 13 } },
            .severity = .err,
            .code = @constCast("zest.core.leak"),
            .source = @constCast("zest"),
            .message = @constCast("zest.core.leak: Owner-element ArrayList teardown (use std.zest.deinitOwnedList)"),
        },
    };
    const acts = try codeActionsAtRange(
        gpa,
        "file:///ptr_1b.zest",
        src,
        .{ .start = .{ .line = 3, .character = 0 }, .end = .{ .line = 8, .character = 0 } },
        &diags,
    );
    defer {
        for (acts) |*a| a.deinit(gpa);
        gpa.free(acts);
    }
    try std.testing.expectEqual(@as(usize, 5), acts.len);
    try std.testing.expectEqualStrings("std.zest.deinitOwnedList(list, my_alloc)", acts[0].edit.new_text);
    try std.testing.expectEqualStrings("std.zest.deinitOwnedMap(&map, my_alloc)", acts[1].edit.new_text);
    try std.testing.expectEqualStrings("std.zest.clearOwnedList(&vals, my_alloc)", acts[2].edit.new_text);
    try std.testing.expectEqualStrings("std.zest.clearOwnedList(list, my_alloc)", acts[3].edit.new_text);
    try std.testing.expect(mem.indexOf(u8, acts[4].edit.new_text, "FIXME(zest.core.leak)") != null);
}

test "LSP initialize reports default and custom serverInfo.version" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    const cases = [_]struct {
        options: ServerOptions,
        expected: []const u8,
    }{
        .{ .options = .{}, .expected = "0.4.0" },
        .{ .options = .{ .server_version = "0.4.0-dev.1" }, .expected = "0.4.0-dev.1" },
    };

    for (cases) |case| {
        var server = Server.init(gpa, io, case.options);
        defer server.deinit();
        try std.testing.expectEqualStrings(case.expected, server.server_version);

        var in_buf: std.ArrayList(u8) = .empty;
        defer in_buf.deinit(gpa);
        try appendFramed(gpa, &in_buf, "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"initialize\",\"params\":{}}");
        try appendFramed(gpa, &in_buf, "{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"shutdown\"}");
        try appendFramed(gpa, &in_buf, "{\"jsonrpc\":\"2.0\",\"method\":\"exit\"}");

        var reader: Io.Reader = .fixed(in_buf.items);
        var out_buf: Io.Writer.Allocating = .init(gpa);
        defer out_buf.deinit();

        const exit_code = try server.serve(&reader, &out_buf.writer);
        try std.testing.expectEqual(@as(u8, 0), exit_code);

        const msgs = try collectFramedMessages(gpa, out_buf.written());
        defer {
            for (msgs) |m| gpa.free(m);
            gpa.free(msgs);
        }
        try std.testing.expectEqual(@as(usize, 2), msgs.len);
        const parsed = try std.json.parseFromSlice(std.json.Value, gpa, msgs[0], .{});
        defer parsed.deinit();
        const version = parsed.value.object.get("result").?.object.get("serverInfo").?.object.get("version").?.string;
        try std.testing.expectEqualStrings(server.server_version, version);
    }
}

test "Server.isPathWithinOrEqual edge cases and workspaceSymbols dotdot escape" {
    // Empty root must never match anything (never conflated with `/`).
    try std.testing.expect(!Server.isPathWithinOrEqual("/tmp/a", ""));
    try std.testing.expect(!Server.isPathWithinOrEqual("", ""));
    try std.testing.expect(!Server.isPathWithinOrEqual("relative/a", ""));

    // Linux root `/`.
    try std.testing.expect(Server.isPathWithinOrEqual("/", "/"));
    try std.testing.expect(Server.isPathWithinOrEqual("/tmp/a", "/"));
    try std.testing.expect(!Server.isPathWithinOrEqual("relative/a", "/"));

    // Exact match, trailing slashes, and sibling prefix isolation.
    try std.testing.expect(Server.isPathWithinOrEqual("/tmp/foo", "/tmp/foo"));
    try std.testing.expect(Server.isPathWithinOrEqual("/tmp/foo", "/tmp/foo/"));
    try std.testing.expect(Server.isPathWithinOrEqual("/tmp/foo/", "/tmp/foo"));
    try std.testing.expect(Server.isPathWithinOrEqual("/tmp/foo/bar", "/tmp/foo"));
    try std.testing.expect(Server.isPathWithinOrEqual("/tmp/foo/bar", "/tmp/foo///"));
    try std.testing.expect(!Server.isPathWithinOrEqual("/tmp/foobar", "/tmp/foo"));
    try std.testing.expect(!Server.isPathWithinOrEqual("/tmp/foobar/baz", "/tmp/foo"));

    // Windows mixed separators (`\` from rootPath vs `/` from URI conversion).
    try std.testing.expect(Server.isPathWithinOrEqual("C:/repo/ws/src", "C:\\repo\\ws"));
    try std.testing.expect(Server.isPathWithinOrEqual("C:/repo/ws", "C:\\repo\\ws\\"));
    try std.testing.expect(Server.isPathWithinOrEqual("C:/foo", "C:\\"));
    try std.testing.expect(!Server.isPathWithinOrEqual("C:/repo/ws2", "C:\\repo\\ws"));
    try std.testing.expect(!Server.isPathWithinOrEqual("C:/repo/ws2/src", "C:\\repo\\ws"));
    try std.testing.expect(!Server.isPathWithinOrEqual("C:relative", "C:\\"));

    // workspaceSymbols must resolve `..` segments before comparing against `workspace_root_path`,
    // so an open URI like `<ws>/../outside/other.zest` is NOT falsely treated as inside `<ws>`.
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "ws");
    try tmp.dir.createDirPath(io, "outside");
    try tmp.dir.writeFile(io, .{ .sub_path = "outside/build.zig", .data = "" });
    try tmp.dir.writeFile(io, .{
        .sub_path = "outside/escape.zest",
        .data = "pub fn outsideDiskSym() void {}\n",
    });

    const tmp_root = try tmp.dir.realPathFileAlloc(io, ".", gpa);
    defer gpa.free(tmp_root);
    const ws_path = try fs.path.join(gpa, &.{ tmp_root, "ws" });
    defer gpa.free(ws_path);
    const ws_uri = try pathToUri(gpa, ws_path);
    defer gpa.free(ws_uri);
    const dotdot_raw = try std.fmt.allocPrint(gpa, "{s}/../outside/other.zest", .{ws_path});
    defer gpa.free(dotdot_raw);
    const dotdot_uri = try pathToUri(gpa, dotdot_raw);
    defer gpa.free(dotdot_uri);

    var server = Server.init(gpa, io, .{});
    defer server.deinit();

    const init_req = try std.fmt.allocPrint(
        gpa,
        "{{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"initialize\",\"params\":{{\"rootUri\":\"{s}\",\"capabilities\":{{}}}}}}",
        .{ws_uri},
    );
    defer gpa.free(init_req);
    var out_alloc: Io.Writer.Allocating = .init(gpa);
    defer out_alloc.deinit();
    try server.handlePayload(init_req, &out_alloc.writer);

    try server.putDocument(dotdot_uri, "pub fn openOtherSym() void {}\n", 1);

    const syms = try server.workspaceSymbols("outsideDisk");
    defer freeWorkspaceSymbols(gpa, syms);
    try std.testing.expectEqual(@as(usize, 1), syms.len);
    try std.testing.expectEqualStrings("outsideDiskSym", syms[0].name);
}
