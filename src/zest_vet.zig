//! `zest vet` — AST-based static analyzer for catching subtle bugs and hazards
//! that compile cleanly, following Go's golden rule of near-zero false positives.
//!
//! Why: Core Zest enforces ownership, borrowing, and uninitialized-memory safety,
//! while `zest vet` targets orthogonal logic, concurrency, GPU, and resource bugs
//! (such as copying mutexes/arenas by value, dead `errdefer`, divergent GPU
//! barriers, self-operations, identical branches, and loop-scoped `defer` bugs).
//!
//! How: Every analyzer operates directly on `std.zig.Ast` (with `.is_zest = true`
//! for `.zest` files) via a structured lexical-scope AST walk—zero regex hacks.

const std = @import("std");
const Io = std.Io;
const Ast = std.zig.Ast;
const Token = std.zig.Token;
const fs = std.fs;
const mem = std.mem;
const process = std.process;
const Allocator = mem.Allocator;

const usage_vet =
    \\Usage: zest vet [options] [paths...]
    \\
    \\  Run static analysis on Zest (.zest) and Zig (.zig) files to catch subtle
    \\  bugs and hazards that compile cleanly. Defaults to analyzing `.` recursively
    \\  while skipping VCS, cache, build output, and hidden directories.
    \\
    \\Options:
    \\  -h, --help             Print this help and exit
    \\  --list                 List all available analyzers and exit
    \\  --json                 Emit findings as a JSON array to stdout
    \\  --perf                 Enable opt-in performance analyzers
    \\  --strict               Enable opt-in TigerStyle strict analyzers
    \\  --enable=<name>        Enable a specific analyzer by name
    \\  --disable=<name>       Disable a specific analyzer by name
    \\
;

/// Analyzer activation tier.
pub const Tier = enum {
    /// Always enabled unless explicitly disabled via `--disable=<name>`.
    default,
    /// Enabled via `--perf` or `--enable=<name>`.
    perf,
    /// Enabled via `--strict` or `--enable=<name>`.
    strict,
};

/// Diagnostic severity emitted by `zest vet`.
pub const Severity = enum {
    warning,
    info,

    pub fn label(self: Severity) []const u8 {
        return switch (self) {
            .warning => "warning",
            .info => "info",
        };
    }
};

/// Stable identifier for every built-in `zest vet` analyzer.
pub const AnalyzerId = enum {
    copy_lock,
    dead_errdefer,
    self_op,
    identical_branches,
    gpu_divergent_barrier,
    empty_catch,
    suspicious_defer,
    promote_to_zest,
    loop_alloc,
    large_value_param,
    unbounded_loop,

    pub fn info(self: AnalyzerId) AnalyzerInfo {
        return analyzer_table[@backingInt(self)];
    }

    pub fn fromName(name: []const u8) ?AnalyzerId {
        for (analyzer_table) |meta| {
            if (mem.eql(u8, name, meta.name) or mem.eql(u8, name, meta.code)) {
                return meta.id;
            }
        }
        return null;
    }
};

/// Comptime metadata for a single analyzer.
pub const AnalyzerInfo = struct {
    id: AnalyzerId,
    name: []const u8,
    code: []const u8,
    tier: Tier,
    severity: Severity,
    summary: []const u8,
};

/// Flat comptime descriptor table indexed by `@intFromEnum(AnalyzerId)`.
pub const analyzer_table = [_]AnalyzerInfo{
    .{
        .id = .copy_lock,
        .name = "copy_lock",
        .code = "zest.vet.copy_lock",
        .tier = .default,
        .severity = .warning,
        .summary = "Passing or copying Mutex, AsyncMutex, atomic.Value, ArenaAllocator, or Condition by value",
    },
    .{
        .id = .dead_errdefer,
        .name = "dead_errdefer",
        .code = "zest.vet.dead_errdefer",
        .tier = .default,
        .severity = .warning,
        .summary = "errdefer in a block with no subsequent try or fallible return",
    },
    .{
        .id = .self_op,
        .name = "self_op",
        .code = "zest.vet.self_op",
        .tier = .default,
        .severity = .warning,
        .summary = "Suspicious operation with identical left and right pure expressions",
    },
    .{
        .id = .identical_branches,
        .name = "identical_branches",
        .code = "zest.vet.identical_branches",
        .tier = .default,
        .severity = .warning,
        .summary = "if/else statement with identical non-empty then and else branches",
    },
    .{
        .id = .gpu_divergent_barrier,
        .name = "gpu_divergent_barrier",
        .code = "zest.vet.gpu_divergent_barrier",
        .tier = .default,
        .severity = .warning,
        .summary = "GPU barrier inside thread-divergent control flow or SharedBuf exceeding 48 KiB",
    },
    .{
        .id = .empty_catch,
        .name = "empty_catch",
        .code = "zest.vet.empty_catch",
        .tier = .default,
        .severity = .warning,
        .summary = "Empty catch block discarding an error without an explanatory comment",
    },
    .{
        .id = .suspicious_defer,
        .name = "suspicious_defer",
        .code = "zest.vet.suspicious_defer",
        .tier = .default,
        .severity = .warning,
        .summary = "Loop-scoped defer/errdefer releasing or mutating a resource declared outside the loop",
    },
    .{
        .id = .promote_to_zest,
        .name = "promote_to_zest",
        .code = "zest.vet.promote_to_zest",
        .tier = .default,
        .severity = .info,
        .summary = "Safe .zig file using zero unsafe constructs that can be promoted to .zest",
    },
    .{
        .id = .loop_alloc,
        .name = "loop_alloc",
        .code = "zest.vet.loop_alloc",
        .tier = .perf,
        .severity = .warning,
        .summary = "Heap allocation inside a for/while loop body (--perf)",
    },
    .{
        .id = .large_value_param,
        .name = "large_value_param",
        .code = "zest.vet.large_value_param",
        .tier = .perf,
        .severity = .warning,
        .summary = "Fixed array parameter larger than 128 bytes passed by value (--perf)",
    },
    .{
        .id = .unbounded_loop,
        .name = "unbounded_loop",
        .code = "zest.vet.unbounded_loop",
        .tier = .strict,
        .severity = .warning,
        .summary = "while (true) loop without a visible iteration counter or upper-bound check (--strict)",
    },
};

comptime {
    for (analyzer_table, 0..) |entry, idx| {
        if (@backingInt(entry.id) != idx) {
            @compileError("analyzer_table order mismatch for " ++ entry.name);
        }
    }
}

/// Active analyzer selection bitmap.
pub const Config = struct {
    enabled: std.EnumSet(AnalyzerId),

    pub fn initDefault() Config {
        var set: std.EnumSet(AnalyzerId) = .empty;
        for (analyzer_table) |entry| {
            if (entry.tier == .default) set.insert(entry.id);
        }
        return .{ .enabled = set };
    }

    pub fn enableTier(self: *Config, tier: Tier) void {
        for (analyzer_table) |entry| {
            if (entry.tier == tier) self.enabled.insert(entry.id);
        }
    }

    pub fn isEnabled(self: Config, id: AnalyzerId) bool {
        return self.enabled.contains(id);
    }
};

/// Single static-analysis finding emitted by `zest vet`.
pub const Finding = struct {
    path: []const u8,
    line: u32,
    col: u32,
    severity: Severity,
    analyzer: AnalyzerId,
    message: []const u8,
    hint: []const u8,
};

/// Arena-backed collection of findings for O(1) teardown and zero per-finding leak risk.
pub const FindingList = struct {
    arena: std.heap.ArenaAllocator,
    items: std.ArrayList(Finding) = .empty,

    pub fn init(gpa: Allocator) FindingList {
        return .{ .arena = std.heap.ArenaAllocator.init(gpa) };
    }

    pub fn deinit(self: *FindingList) void {
        self.items.deinit(self.arena.child_allocator);
        self.arena.deinit();
    }

    pub fn append(
        self: *FindingList,
        path: []const u8,
        line: u32,
        col: u32,
        analyzer: AnalyzerId,
        message: []const u8,
        hint: []const u8,
    ) Allocator.Error!void {
        const a = self.arena.allocator();
        const meta = analyzer.info();
        try self.items.append(self.arena.child_allocator, .{
            .path = try a.dupe(u8, path),
            .line = line,
            .col = col,
            .severity = meta.severity,
            .analyzer = analyzer,
            .message = try a.dupe(u8, message),
            .hint = try a.dupe(u8, hint),
        });
    }
};

/// Parsed CLI options for `zest vet`.
pub const CliOptions = struct {
    config: Config = Config.initDefault(),
    json: bool = false,
    list: bool = false,
    help: bool = false,
    paths: std.ArrayList([]const u8) = .empty,

    pub fn deinit(self: *CliOptions, gpa: Allocator) void {
        self.paths.deinit(gpa);
    }
};

pub const CliParseResult = union(enum) {
    ok: CliOptions,
    unknown_flag: []const u8,
    unknown_analyzer: []const u8,
};

/// Parses `zest vet` CLI arguments without side effects or I/O.
///
/// How: flags are applied left-to-right so `--perf --disable=loop_alloc` works
/// naturally. A bare `--` ends flag parsing so paths starting with `-` can be
/// passed safely. When no positional paths are provided (and neither `--help`
/// nor `--list` is requested), defaults to analyzing `"."`.
pub fn parseArgs(gpa: Allocator, args: []const []const u8) Allocator.Error!CliParseResult {
    var opts: CliOptions = .{};
    errdefer opts.deinit(gpa);

    var end_of_flags = false;
    for (args) |arg| {
        if (end_of_flags) {
            try opts.paths.append(gpa, arg);
            continue;
        }
        if (mem.eql(u8, arg, "--")) {
            end_of_flags = true;
        } else if (mem.eql(u8, arg, "-h") or mem.eql(u8, arg, "--help")) {
            opts.help = true;
        } else if (mem.eql(u8, arg, "--list")) {
            opts.list = true;
        } else if (mem.eql(u8, arg, "--json")) {
            opts.json = true;
        } else if (mem.eql(u8, arg, "--perf")) {
            opts.config.enableTier(.perf);
        } else if (mem.eql(u8, arg, "--strict")) {
            opts.config.enableTier(.strict);
        } else if (mem.startsWith(u8, arg, "--enable=")) {
            const names = arg["--enable=".len..];
            if (names.len == 0) {
                opts.deinit(gpa);
                return .{ .unknown_analyzer = "" };
            }
            var it = mem.splitScalar(u8, names, ',');
            while (it.next()) |name| {
                const id = AnalyzerId.fromName(name) orelse {
                    opts.deinit(gpa);
                    return .{ .unknown_analyzer = name };
                };
                opts.config.enabled.insert(id);
            }
        } else if (mem.startsWith(u8, arg, "--disable=")) {
            const names = arg["--disable=".len..];
            if (names.len == 0) {
                opts.deinit(gpa);
                return .{ .unknown_analyzer = "" };
            }
            var it = mem.splitScalar(u8, names, ',');
            while (it.next()) |name| {
                const id = AnalyzerId.fromName(name) orelse {
                    opts.deinit(gpa);
                    return .{ .unknown_analyzer = name };
                };
                opts.config.enabled.remove(id);
            }
        } else if (mem.startsWith(u8, arg, "-")) {
            opts.deinit(gpa);
            return .{ .unknown_flag = arg };
        } else {
            try opts.paths.append(gpa, arg);
        }
    }

    if (opts.paths.items.len == 0 and !opts.help and !opts.list) {
        try opts.paths.append(gpa, ".");
    }

    return .{ .ok = opts };
}

/// Returns true for directory/file names skipped during recursive `zest vet` walks.
///
/// Why: Default `zest vet` walks `.`; VCS metadata, build caches, build outputs,
/// JS/Rust vendor trees, and hidden directories should not be scanned unless
/// explicitly passed on the command line.
pub fn shouldSkipDirEntry(name: []const u8) bool {
    return mem.startsWith(u8, name, ".") or
        mem.eql(u8, name, "zig-cache") or
        mem.eql(u8, name, "zig-out") or
        mem.eql(u8, name, "node_modules") or
        mem.eql(u8, name, "target");
}

/// Formats findings in standard human-readable compiler diagnostic style:
/// `<path>:<line>:<col>: <severity>[zest.vet.<code>]: <message>\n  hint: <hint>\n`.
pub fn writeFindingsText(writer: *Io.Writer, findings: []const Finding) Io.Writer.Error!void {
    for (findings) |f| {
        const meta = f.analyzer.info();
        try writer.print("{s}:{d}:{d}: {s}[{s}]: {s}\n  hint: {s}\n", .{
            f.path,
            f.line,
            f.col,
            f.severity.label(),
            meta.code,
            f.message,
            f.hint,
        });
    }
}

/// Formats findings as a clean JSON array for editor and CI integration (`--json`).
pub fn writeFindingsJson(writer: *Io.Writer, findings: []const Finding) Io.Writer.Error!void {
    var jw: std.json.Stringify = .{
        .writer = writer,
        .options = .{ .whitespace = .indent_2 },
    };
    try jw.beginArray();
    for (findings) |f| {
        const meta = f.analyzer.info();
        try jw.beginObject();
        try jw.objectField("path");
        try jw.write(f.path);
        try jw.objectField("line");
        try jw.write(f.line);
        try jw.objectField("col");
        try jw.write(f.col);
        try jw.objectField("severity");
        try jw.write(f.severity.label());
        try jw.objectField("code");
        try jw.write(meta.code);
        try jw.objectField("analyzer");
        try jw.write(meta.name);
        try jw.objectField("message");
        try jw.write(f.message);
        try jw.objectField("hint");
        try jw.write(f.hint);
        try jw.endObject();
    }
    try jw.endArray();
    try writer.writeByte('\n');
}

/// Formats the complete table of built-in analyzers for `zest vet --list`.
pub fn writeAnalyzerList(writer: *Io.Writer) Io.Writer.Error!void {
    try writer.print("Available zest vet analyzers ({d}):\n\n", .{analyzer_table.len});
    const tiers = [_]struct { tier: Tier, heading: []const u8 }{
        .{ .tier = .default, .heading = "Default analyzers (enabled automatically):" },
        .{ .tier = .perf, .heading = "Performance analyzers (enable with --perf):" },
        .{ .tier = .strict, .heading = "Strict TigerStyle analyzers (enable with --strict):" },
    };
    for (tiers) |t| {
        try writer.print("{s}\n", .{t.heading});
        for (analyzer_table) |entry| {
            if (entry.tier != t.tier) continue;
            try writer.print("  {s:<24} [{s:<30}]  {s}\n", .{ entry.name, entry.code, entry.summary });
        }
        try writer.writeByte('\n');
    }
}

// ============================================================================
// AST Static Analysis Engine
// ============================================================================

/// Lexical binding tracked during AST walk to keep false positives near zero
/// across `copy_lock`, `self_op`, `gpu_divergent_barrier`, `suspicious_defer`,
/// `dead_errdefer`, and `loop_alloc`.
const VarBinding = struct {
    name: []const u8,
    loop_depth: u32,
    is_fn_local: bool = false,
    is_lock: bool = false,
    is_lock_ptr: bool = false,
    is_float: bool = false,
    is_allocator: bool = false,
    is_thread_id: bool = false,
    is_non_fallible_value: bool = false,
};

/// Scoped compile-time `const` binding tracked during container traversal so
/// type aliases (`const Mutex = std.Thread.Mutex`) and constant lengths
/// (`const N = 256`) resolve without leaking across sibling containers.
const ConstBinding = struct {
    name: []const u8,
    init_node: Ast.Node.Index,
    int_val: ?u64,
};

/// Active loop frame tracking mutexes locked inside the current loop body so
/// paired `mu.lock(); defer mu.unlock();` per iteration is never flagged.
const LoopFrame = struct {
    lock_start: usize,
};

/// Per-file AST analyzer state.
const AnalyzerCtx = struct {
    gpa: Allocator,
    tree: *const Ast,
    path: []const u8,
    config: Config,
    findings: *FindingList,

    consts: std.ArrayList(ConstBinding) = .empty,
    vars: std.ArrayList(VarBinding) = .empty,
    loop_locked_names: std.ArrayList([]const u8) = .empty,
    loop_frames: std.ArrayList(LoopFrame) = .empty,
    block_labels: std.ArrayList([]const u8) = .empty,
    block_labels_base: usize = 0,

    file_uses_gpu: bool = false,
    fn_name: ?[]const u8 = null,
    in_fn_body: bool = false,
    in_gpu_fn: bool = false,
    loop_depth: u32 = 0,
    divergent_depth: u32 = 0,

    fn deinit(self: *AnalyzerCtx) void {
        self.consts.deinit(self.gpa);
        self.vars.deinit(self.gpa);
        self.loop_locked_names.deinit(self.gpa);
        self.loop_frames.deinit(self.gpa);
        self.block_labels.deinit(self.gpa);
    }

    fn isActiveBlockLabel(self: *const AnalyzerCtx, name: []const u8) bool {
        for (self.block_labels.items[self.block_labels_base..]) |lbl| {
            if (mem.eql(u8, lbl, name)) return true;
        }
        return false;
    }

    fn lookupConstAlias(self: *const AnalyzerCtx, name: []const u8) ?Ast.Node.Index {
        var i = self.consts.items.len;
        while (i > 0) {
            i -= 1;
            if (mem.eql(u8, self.consts.items[i].name, name)) return self.consts.items[i].init_node;
        }
        return null;
    }

    fn lookupConstInt(self: *const AnalyzerCtx, name: []const u8) ?u64 {
        var i = self.consts.items.len;
        while (i > 0) {
            i -= 1;
            if (mem.eql(u8, self.consts.items[i].name, name)) return self.consts.items[i].int_val;
        }
        return null;
    }

    fn emitAtToken(
        self: *AnalyzerCtx,
        tok: Ast.TokenIndex,
        analyzer: AnalyzerId,
        message: []const u8,
        hint: []const u8,
    ) Allocator.Error!void {
        if (!self.config.isEnabled(analyzer)) return;
        const loc = self.tree.tokenLocation(0, tok);
        try self.findings.append(
            self.path,
            @intCast(loc.line + 1),
            @intCast(loc.column + 1),
            analyzer,
            message,
            hint,
        );
    }

    fn emitAtNode(
        self: *AnalyzerCtx,
        node: Ast.Node.Index,
        analyzer: AnalyzerId,
        message: []const u8,
        hint: []const u8,
    ) Allocator.Error!void {
        try self.emitAtToken(self.tree.firstToken(node), analyzer, message, hint);
    }

    fn lookupVar(self: *const AnalyzerCtx, name: []const u8) ?VarBinding {
        var i = self.vars.items.len;
        while (i > 0) {
            i -= 1;
            if (mem.eql(u8, self.vars.items[i].name, name)) return self.vars.items[i];
        }
        return null;
    }

    fn isLockedInCurrentLoop(self: *const AnalyzerCtx, name: []const u8) bool {
        if (self.loop_frames.items.len == 0) return false;
        const start = self.loop_frames.items[self.loop_frames.items.len - 1].lock_start;
        for (self.loop_locked_names.items[start..]) |locked| {
            if (mem.eql(u8, locked, name)) return true;
        }
        return false;
    }

    /// Pre-collects container-level `const` aliases, integer constants, and
    /// container-level `var` bindings so order-independent type aliases
    /// (`const Mutex = std.Thread.Mutex`), array lengths (`const N = 256`), and
    /// module/struct globals (`var g_mu: std.Thread.Mutex = .{};`) resolve
    /// accurately regardless of declaration order.
    fn collectContainerConsts(self: *AnalyzerCtx, members: []const Ast.Node.Index) Allocator.Error!void {
        // Pass 1: collect `const` aliases and integer constants first so Pass 2
        // resolves type aliases on container-level `var` declarations.
        for (members) |member| {
            const vd = self.tree.fullVarDecl(member) orelse continue;
            if (self.tree.tokenTag(vd.ast.mut_token) != .keyword_const) continue;
            const name_tok = vd.ast.mut_token + 1;
            if (self.tree.tokenTag(name_tok) != .identifier) continue;
            const name = self.tree.tokenSlice(name_tok);
            const init_node = vd.ast.init_node.unwrap() orelse continue;

            try self.consts.append(self.gpa, .{
                .name = name,
                .init_node = init_node,
                .int_val = self.evalConstU64(init_node, 0),
            });
            if (self.nodeMentionsGpu(init_node)) {
                self.file_uses_gpu = true;
            }
        }

        // Pass 2: pre-register container-level `var` bindings (`is_fn_local = false`)
        // so functions declared before a global lock still recognize it on `return`.
        for (members) |member| {
            const vd = self.tree.fullVarDecl(member) orelse continue;
            if (self.tree.tokenTag(vd.ast.mut_token) != .keyword_var) continue;
            const name_tok = vd.ast.mut_token + 1;
            if (self.tree.tokenTag(name_tok) != .identifier) continue;
            const name = self.tree.tokenSlice(name_tok);

            var is_lock = false;
            var is_lock_ptr = false;
            var is_float = false;
            var is_alloc = false;
            if (vd.ast.type_node.unwrap()) |ty| {
                is_lock = self.isNonCopyableLockType(ty, 0);
                is_lock_ptr = self.isPointerToLockType(ty);
                is_float = self.isFloatType(ty);
                is_alloc = self.isAllocatorType(ty);
            }
            if (vd.ast.init_node.unwrap()) |init_n| {
                if (self.isLockInitializerExpr(init_n)) is_lock = true;
                if (self.isFloatExpr(init_n)) is_float = true;
            }
            try self.vars.append(self.gpa, .{
                .name = name,
                .loop_depth = 0,
                .is_fn_local = false,
                .is_lock = is_lock,
                .is_lock_ptr = is_lock_ptr,
                .is_float = is_float,
                .is_allocator = is_alloc,
            });
        }
    }

    // ------------------------------------------------------------------------
    // Type & Expression Classification Helpers
    // ------------------------------------------------------------------------

    fn unwrapGroup(self: *const AnalyzerCtx, node: Ast.Node.Index) Ast.Node.Index {
        var cur = node;
        while (self.tree.nodeTag(cur) == .grouped_expression) {
            cur = self.tree.nodeData(cur).node_and_token[0];
        }
        return cur;
    }

    /// Extracts a dotted path suffix from `a.b.c` into `buf` (up to 4 segments),
    /// returning the slice in left-to-right order, or null if not a dotted identifier chain.
    fn dottedChain(self: *const AnalyzerCtx, raw_node: Ast.Node.Index, buf: *[4][]const u8) ?[]const []const u8 {
        var rev: [4][]const u8 = undefined;
        var count: usize = 0;
        var cur = self.unwrapGroup(raw_node);

        while (true) {
            if (count >= buf.len) return null;
            switch (self.tree.nodeTag(cur)) {
                .identifier => {
                    rev[count] = self.tree.tokenSlice(self.tree.nodeMainToken(cur));
                    count += 1;
                    break;
                },
                .field_access => {
                    const fa = self.tree.nodeData(cur).node_and_token;
                    rev[count] = self.tree.tokenSlice(fa[1]);
                    count += 1;
                    cur = self.unwrapGroup(fa[0]);
                },
                else => return null,
            }
        }

        for (0..count) |i| {
            buf[i] = rev[count - 1 - i];
        }
        return buf[0..count];
    }

    fn chainEndsWith(chain: []const []const u8, suffix: []const []const u8) bool {
        if (chain.len < suffix.len) return false;
        const start = chain.len - suffix.len;
        for (suffix, 0..) |s, i| {
            if (!mem.eql(u8, chain[start + i], s)) return false;
        }
        return true;
    }

    /// Returns true when `type_node` names one of the non-copyable synchronization
    /// or arena types (`Mutex`, `AsyncMutex`, `atomic.Value(...)`, `ArenaAllocator`,
    /// `Io.Mutex`, `Condition`), resolving container-level type aliases safely.
    fn isNonCopyableLockType(self: *const AnalyzerCtx, raw_node: Ast.Node.Index, depth: u8) bool {
        if (depth > 4) return false;
        const node = self.unwrapGroup(raw_node);

        // Pointer/slice types (`*Mutex`, `*const Mutex`, `[]Mutex`) are NOT copies.
        if (self.tree.fullPtrType(node) != null) return false;

        // Optional value `?Mutex` still passes/copies the lock by value, whereas `?*Mutex` does not.
        if (self.tree.nodeTag(node) == .optional_type) {
            return self.isNonCopyableLockType(self.tree.nodeData(node).node, depth + 1);
        }

        // Generic instantiation like `std.atomic.Value(u32)` or `atomic.Value(usize)`.
        var call_buf: [1]Ast.Node.Index = undefined;
        if (self.tree.fullCall(&call_buf, node)) |call| {
            var segs: [4][]const u8 = undefined;
            if (self.dottedChain(call.ast.fn_expr, &segs)) |chain| {
                if (chainEndsWith(chain, &.{ "atomic", "Value" })) return true;
                if (chain.len == 1) {
                    if (self.lookupConstAlias(chain[0])) |aliased| {
                        return self.isNonCopyableLockType(aliased, depth + 1);
                    }
                }
            }
            return false;
        }

        var segs: [4][]const u8 = undefined;
        const chain = self.dottedChain(node, &segs) orelse return false;

        if (chainEndsWith(chain, &.{ "Thread", "Mutex" })) return true;
        if (chainEndsWith(chain, &.{ "Io", "Mutex" })) return true;
        if (chainEndsWith(chain, &.{ "zest", "AsyncMutex" })) return true;
        if (chainEndsWith(chain, &.{ "heap", "ArenaAllocator" })) return true;
        if (chainEndsWith(chain, &.{ "Thread", "Condition" })) return true;
        if (chain.len == 1 and (mem.eql(u8, chain[0], "AsyncMutex") or mem.eql(u8, chain[0], "ArenaAllocator"))) {
            return true;
        }

        // Follow simple in-file `const MyMutex = std.Thread.Mutex;` aliases.
        if (chain.len == 1) {
            if (self.lookupConstAlias(chain[0])) |aliased| {
                return self.isNonCopyableLockType(aliased, depth + 1);
            }
        }

        return false;
    }

    fn isPointerToLockType(self: *const AnalyzerCtx, raw_node: Ast.Node.Index) bool {
        const node = self.unwrapGroup(raw_node);
        const ptr = self.tree.fullPtrType(node) orelse return false;
        return ptr.size == .one and self.isNonCopyableLockType(ptr.ast.child_type, 0);
    }

    /// Returns true if `init_node` constructs a fresh non-copyable lock/arena value
    /// (e.g., `std.Thread.Mutex{}`, `std.heap.ArenaAllocator.init(gpa)`,
    /// `std.atomic.Value(u32).init(0)`, `std.Io.Mutex.init`).
    fn isLockInitializerExpr(self: *const AnalyzerCtx, raw_node: Ast.Node.Index) bool {
        const node = self.unwrapGroup(raw_node);
        var sbuf: [2]Ast.Node.Index = undefined;
        if (self.tree.fullStructInit(&sbuf, node)) |si| {
            if (si.ast.type_expr.unwrap()) |ty| {
                return self.isNonCopyableLockType(ty, 0);
            }
        }
        var cbuf: [1]Ast.Node.Index = undefined;
        if (self.tree.fullCall(&cbuf, node)) |call| {
            if (self.tree.nodeTag(call.ast.fn_expr) == .field_access) {
                const fa = self.tree.nodeData(call.ast.fn_expr).node_and_token;
                const method = self.tree.tokenSlice(fa[1]);
                if (mem.startsWith(u8, method, "init") and self.isNonCopyableLockType(fa[0], 0)) {
                    return true;
                }
            }
        }
        if (self.tree.nodeTag(node) == .field_access) {
            const fa = self.tree.nodeData(node).node_and_token;
            const field = self.tree.tokenSlice(fa[1]);
            if (mem.eql(u8, field, "init") and self.isNonCopyableLockType(fa[0], 0)) {
                return true;
            }
        }
        return false;
    }

    fn isFloatType(self: *const AnalyzerCtx, raw_node: Ast.Node.Index) bool {
        const node = self.unwrapGroup(raw_node);
        if (self.tree.nodeTag(node) == .identifier) {
            const name = self.tree.tokenSlice(self.tree.nodeMainToken(node));
            return mem.eql(u8, name, "f16") or
                mem.eql(u8, name, "f32") or
                mem.eql(u8, name, "f64") or
                mem.eql(u8, name, "f80") or
                mem.eql(u8, name, "f128") or
                mem.eql(u8, name, "comptime_float") or
                mem.eql(u8, name, "c_longdouble");
        }
        return false;
    }

    fn isFloatExpr(self: *const AnalyzerCtx, raw_node: Ast.Node.Index) bool {
        const node = self.unwrapGroup(raw_node);
        switch (self.tree.nodeTag(node)) {
            .identifier => {
                const name = self.tree.tokenSlice(self.tree.nodeMainToken(node));
                if (self.lookupVar(name)) |v| return v.is_float;
                return false;
            },
            .number_literal => {
                const slice = self.tree.tokenSlice(self.tree.nodeMainToken(node));
                return mem.indexOfScalar(u8, slice, '.') != null;
            },
            .builtin_call_two, .builtin_call_two_comma, .builtin_call, .builtin_call_comma => {
                const bname = self.tree.tokenSlice(self.tree.nodeMainToken(node));
                if (mem.eql(u8, bname, "@as") or mem.eql(u8, bname, "@floatFromInt") or mem.eql(u8, bname, "@floatCast")) {
                    var bbuf: [2]Ast.Node.Index = undefined;
                    if (self.tree.builtinCallParams(&bbuf, node)) |params| {
                        if (params.len >= 1 and self.isFloatType(params[0])) return true;
                    }
                    return !mem.eql(u8, bname, "@as");
                }
                return false;
            },
            else => return false,
        }
    }

    fn isAllocatorType(self: *const AnalyzerCtx, raw_node: Ast.Node.Index) bool {
        var segs: [4][]const u8 = undefined;
        const chain = self.dottedChain(raw_node, &segs) orelse return false;
        return mem.eql(u8, chain[chain.len - 1], "Allocator");
    }

    fn isAllocatorArg(self: *const AnalyzerCtx, raw_node: Ast.Node.Index) bool {
        const node = self.unwrapGroup(raw_node);
        switch (self.tree.nodeTag(node)) {
            .identifier => {
                const name = self.tree.tokenSlice(self.tree.nodeMainToken(node));
                if (self.lookupVar(name)) |v| {
                    if (v.is_allocator) return true;
                }
                return containsAsciiIgnoreCase(name, "alloc") or
                    mem.eql(u8, name, "gpa") or
                    mem.eql(u8, name, "arena");
            },
            .field_access => {
                const fa = self.tree.nodeData(node).node_and_token;
                const field = self.tree.tokenSlice(fa[1]);
                return containsAsciiIgnoreCase(field, "alloc") or
                    mem.eql(u8, field, "gpa") or
                    mem.eql(u8, field, "arena");
            },
            .call, .call_comma, .call_one, .call_one_comma => {
                var cbuf: [1]Ast.Node.Index = undefined;
                if (self.tree.fullCall(&cbuf, node)) |call| {
                    if (self.tree.nodeTag(call.ast.fn_expr) == .field_access) {
                        const fa = self.tree.nodeData(call.ast.fn_expr).node_and_token;
                        if (mem.eql(u8, self.tree.tokenSlice(fa[1]), "allocator")) return true;
                    }
                }
                return false;
            },
            else => return false,
        }
    }

    /// Evaluates simple compile-time integer expressions (`16384`, `16_384`, `0x4000`,
    /// `256 * 64`, `1 << 14`, and file-level `const N = 256;`) with overflow protection.
    fn evalConstU64(self: *const AnalyzerCtx, raw_node: Ast.Node.Index, depth: u8) ?u64 {
        if (depth > 8) return null;
        const node = self.unwrapGroup(raw_node);
        switch (self.tree.nodeTag(node)) {
            .number_literal => {
                const raw = self.tree.tokenSlice(self.tree.nodeMainToken(node));
                return parseZigIntU64(raw);
            },
            .identifier => {
                const name = self.tree.tokenSlice(self.tree.nodeMainToken(node));
                return self.lookupConstInt(name);
            },
            .add => {
                const pair = self.tree.nodeData(node).node_and_node;
                const a = self.evalConstU64(pair[0], depth + 1) orelse return null;
                const b = self.evalConstU64(pair[1], depth + 1) orelse return null;
                return std.math.add(u64, a, b) catch null;
            },
            .sub => {
                const pair = self.tree.nodeData(node).node_and_node;
                const a = self.evalConstU64(pair[0], depth + 1) orelse return null;
                const b = self.evalConstU64(pair[1], depth + 1) orelse return null;
                return std.math.sub(u64, a, b) catch null;
            },
            .mul => {
                const pair = self.tree.nodeData(node).node_and_node;
                const a = self.evalConstU64(pair[0], depth + 1) orelse return null;
                const b = self.evalConstU64(pair[1], depth + 1) orelse return null;
                return std.math.mul(u64, a, b) catch null;
            },
            .shl => {
                const pair = self.tree.nodeData(node).node_and_node;
                const a = self.evalConstU64(pair[0], depth + 1) orelse return null;
                const b = self.evalConstU64(pair[1], depth + 1) orelse return null;
                if (b >= 64) return null;
                return std.math.shlExact(u64, a, @intCast(b)) catch null;
            },
            else => return null,
        }
    }

    /// Computes the static byte size of common scalar, fixed-array, and `@Vector` types.
    fn staticTypeSizeBytes(self: *const AnalyzerCtx, raw_node: Ast.Node.Index, depth: u8) ?u64 {
        if (depth > 8) return null;
        const node = self.unwrapGroup(raw_node);

        if (self.tree.fullArrayType(node)) |arr| {
            const count = self.evalConstU64(arr.ast.elem_count, 0) orelse return null;
            const elem_size = self.staticTypeSizeBytes(arr.ast.elem_type, depth + 1) orelse return null;
            return std.math.mul(u64, count, elem_size) catch std.math.maxInt(u64);
        }

        switch (self.tree.nodeTag(node)) {
            .identifier => {
                const name = self.tree.tokenSlice(self.tree.nodeMainToken(node));
                if (scalarByteSize(name)) |sz| return sz;
                if (self.lookupConstAlias(name)) |aliased| {
                    return self.staticTypeSizeBytes(aliased, depth + 1);
                }
                return null;
            },
            .builtin_call_two, .builtin_call_two_comma, .builtin_call, .builtin_call_comma => {
                const bname = self.tree.tokenSlice(self.tree.nodeMainToken(node));
                if (mem.eql(u8, bname, "@Vector")) {
                    var bbuf: [2]Ast.Node.Index = undefined;
                    if (self.tree.builtinCallParams(&bbuf, node)) |params| {
                        if (params.len == 2) {
                            const count = self.evalConstU64(params[0], 0) orelse return null;
                            const elem_size = self.staticTypeSizeBytes(params[1], depth + 1) orelse return null;
                            return std.math.mul(u64, count, elem_size) catch std.math.maxInt(u64);
                        }
                    }
                }
                return null;
            },
            else => return null,
        }
    }

    /// Returns true if two AST subtrees have identical normalized token streams
    /// (ignoring outer grouping parens, comments, and whitespace).
    fn nodesTokenEquivalent(self: *const AnalyzerCtx, a_raw: Ast.Node.Index, b_raw: Ast.Node.Index) bool {
        const a = self.unwrapGroup(a_raw);
        const b = self.unwrapGroup(b_raw);
        const a_start = self.tree.firstToken(a);
        const a_end = self.tree.lastToken(a);
        const b_start = self.tree.firstToken(b);
        const b_end = self.tree.lastToken(b);

        var ai = a_start;
        var bi = b_start;
        while (true) {
            while (ai <= a_end and isIgnoredEquivToken(self.tree.tokenTag(ai))) : (ai += 1) {}
            while (bi <= b_end and isIgnoredEquivToken(self.tree.tokenTag(bi))) : (bi += 1) {}

            const a_done = ai > a_end;
            const b_done = bi > b_end;
            if (a_done and b_done) return true;
            if (a_done != b_done) return false;

            if (self.tree.tokenTag(ai) != self.tree.tokenTag(bi)) return false;
            if (!mem.eql(u8, self.tree.tokenSlice(ai), self.tree.tokenSlice(bi))) return false;
            ai += 1;
            bi += 1;
        }
    }

    /// Returns true if `node` is a pure, side-effect-free expression containing
    /// at least one identifier (so `next() == next()` and `1 == 1` are skipped).
    fn isPureNonLiteralSelfOpExpr(self: *const AnalyzerCtx, raw_node: Ast.Node.Index) bool {
        var has_ident = false;
        return self.checkPureExpr(raw_node, &has_ident) and has_ident;
    }

    fn checkPureExpr(self: *const AnalyzerCtx, raw_node: Ast.Node.Index, has_ident: *bool) bool {
        const node = self.unwrapGroup(raw_node);
        return switch (self.tree.nodeTag(node)) {
            .identifier => blk: {
                has_ident.* = true;
                break :blk true;
            },
            .number_literal, .char_literal, .enum_literal, .string_literal => true,
            .field_access => self.checkPureExpr(self.tree.nodeData(node).node_and_token[0], has_ident),
            .deref => self.checkPureExpr(self.tree.nodeData(node).node, has_ident),
            .unwrap_optional => self.checkPureExpr(self.tree.nodeData(node).node_and_token[0], has_ident),
            .array_access => blk: {
                const pair = self.tree.nodeData(node).node_and_node;
                break :blk self.checkPureExpr(pair[0], has_ident) and self.checkPureExpr(pair[1], has_ident);
            },
            .bool_not, .negation, .bit_not, .negation_wrap, .address_of => self.checkPureExpr(self.tree.nodeData(node).node, has_ident),
            .add, .sub, .mul, .div, .mod, .add_wrap, .sub_wrap, .mul_wrap, .add_sat, .sub_sat, .mul_sat, .bit_and, .bit_or, .bit_xor, .shl, .shr => blk: {
                const pair = self.tree.nodeData(node).node_and_node;
                break :blk self.checkPureExpr(pair[0], has_ident) and self.checkPureExpr(pair[1], has_ident);
            },
            else => false,
        };
    }

    /// Returns true if a node or its tokens mention GPU kernel markers.
    fn nodeMentionsGpu(self: *const AnalyzerCtx, node: Ast.Node.Index) bool {
        const start = self.tree.firstToken(node);
        const end = self.tree.lastToken(node);
        var tok = start;
        while (tok <= end) : (tok += 1) {
            if (self.tree.tokenTag(tok) != .identifier) continue;
            const s = self.tree.tokenSlice(tok);
            if (mem.eql(u8, s, "Dispatch") or
                mem.eql(u8, s, "GlobalSlice") or
                mem.eql(u8, s, "SharedBuf") or
                mem.eql(u8, s, "barrierWorkgroup") or
                mem.eql(u8, s, "barrierSubgroup"))
            {
                return true;
            }
            if (mem.eql(u8, s, "gpu") and tok >= 2 and
                self.tree.tokenTag(tok - 1) == .period and
                self.tree.tokenTag(tok - 2) == .identifier and
                mem.eql(u8, self.tree.tokenSlice(tok - 2), "zest"))
            {
                return true;
            }
        }
        return false;
    }

    /// Returns true if `expr` references a thread/lane/invocation ID directly or
    /// through a tracked local variable initialized from one.
    fn exprDependsOnThreadId(self: *const AnalyzerCtx, node: Ast.Node.Index) bool {
        const start = self.tree.firstToken(node);
        const end = self.tree.lastToken(node);
        var tok = start;
        while (tok <= end) : (tok += 1) {
            if (self.tree.tokenTag(tok) != .identifier) continue;
            const s = self.tree.tokenSlice(tok);
            if (isThreadIdIdent(s)) return true;
            // Only consult local variable taint when not a field access name (preceded by `.`).
            const is_field_name = tok > start and self.tree.tokenTag(tok - 1) == .period;
            if (!is_field_name) {
                if (self.lookupVar(s)) |v| {
                    if (v.is_thread_id) return true;
                }
            }
        }
        return false;
    }

    fn rootIdentName(self: *const AnalyzerCtx, raw_node: Ast.Node.Index) ?[]const u8 {
        var cur = self.unwrapGroup(raw_node);
        while (true) {
            switch (self.tree.nodeTag(cur)) {
                .identifier => return self.tree.tokenSlice(self.tree.nodeMainToken(cur)),
                .field_access => cur = self.unwrapGroup(self.tree.nodeData(cur).node_and_token[0]),
                .deref, .address_of => cur = self.unwrapGroup(self.tree.nodeData(cur).node),
                .unwrap_optional => cur = self.unwrapGroup(self.tree.nodeData(cur).node_and_token[0]),
                else => return null,
            }
        }
    }

    // ------------------------------------------------------------------------
    // Analyzer: `promote_to_zest`
    // ------------------------------------------------------------------------

    fn checkPromoteToZest(self: *AnalyzerCtx) Allocator.Error!void {
        if (!self.config.isEnabled(.promote_to_zest)) return;
        if (!mem.endsWith(u8, self.path, ".zig")) return;
        if (mem.eql(u8, fs.path.basename(self.path), "build.zig")) return;
        if (self.tree.rootDecls().len == 0) return;

        // Scan tokens and AST nodes for any raw/unsafe primitive or FFI/ABI construct
        // that prevents direct promotion to Core Zest (.zest).
        const tags = self.tree.tokens.items(.tag);
        for (tags, 0..) |tag, ti_usize| {
            const ti: Ast.TokenIndex = @intCast(ti_usize);
            switch (tag) {
                .builtin => {
                    const name = self.tree.tokenSlice(ti);
                    if (mem.eql(u8, name, "@ptrFromInt") or
                        mem.eql(u8, name, "@ptrCast") or
                        mem.eql(u8, name, "@alignCast") or
                        mem.eql(u8, name, "@intFromPtr") or
                        mem.eql(u8, name, "@constCast") or
                        mem.eql(u8, name, "@volatileCast") or
                        mem.eql(u8, name, "@addrSpaceCast") or
                        mem.eql(u8, name, "@fieldParentPtr") or
                        mem.eql(u8, name, "@setRuntimeSafety") or
                        mem.eql(u8, name, "@export") or
                        mem.eql(u8, name, "@extern") or
                        mem.eql(u8, name, "@cImport"))
                    {
                        return;
                    }
                },
                .keyword_asm,
                .keyword_allowzero,
                .keyword_addrspace,
                .keyword_extern,
                .keyword_export,
                .keyword_linksection,
                .keyword_volatile,
                => return,
                .identifier => {
                    const name = self.tree.tokenSlice(ti);
                    if (mem.eql(u8, name, "c_allocator") or mem.eql(u8, name, "anyopaque")) {
                        return;
                    }
                    if (mem.eql(u8, name, "raw") and
                        ti >= 2 and
                        tags[ti - 1] == .period and
                        tags[ti - 2] == .identifier and
                        mem.eql(u8, self.tree.tokenSlice(ti - 2), "zest"))
                    {
                        return;
                    }
                },
                else => {},
            }
        }

        // Check AST pointer nodes for `[*]` (many-pointer) or `[*c]` (C-pointer).
        for (0..self.tree.nodes.len) |ni| {
            const node: Ast.Node.Index = @fromBackingInt(@intCast(@as(u32, @intCast(ni))));
            if (self.tree.fullPtrType(node)) |ptr| {
                if (ptr.size == .many or ptr.size == .c) return;
            }
        }

        try self.findings.append(
            self.path,
            1,
            1,
            .promote_to_zest,
            "file uses zero unsafe or raw constructs and can be promoted to Core Zest (.zest)",
            "rename this file to .zest to enable compile-time borrow, leak, and uninitialized-memory verification",
        );
    }

    // ------------------------------------------------------------------------
    // Analyzer: `dead_errdefer`
    // ------------------------------------------------------------------------

    /// Returns true when `unwrapped_ty` is statically known not to be an error
    /// union (primitive scalars, pointers, arrays, optionals). Unknown type names
    /// or aliases return false so `var res: MyResult = 0;` is never assumed
    /// non-fallible.
    fn isKnownNonErrorUnionType(self: *const AnalyzerCtx, unwrapped_ty: Ast.Node.Index) bool {
        if (self.tree.fullPtrType(unwrapped_ty) != null) return true;
        if (self.tree.fullArrayType(unwrapped_ty) != null) return true;
        return switch (self.tree.nodeTag(unwrapped_ty)) {
            .optional_type => true,
            .identifier => blk: {
                const name = self.tree.tokenSlice(self.tree.nodeMainToken(unwrapped_ty));
                break :blk scalarByteSize(name) != null or
                    mem.eql(u8, name, "void") or
                    mem.eql(u8, name, "f80") or
                    mem.eql(u8, name, "comptime_int") or
                    mem.eql(u8, name, "comptime_float");
            },
            else => false,
        };
    }

    fn blockSliceCanFail(self: *const AnalyzerCtx, stmts: []const Ast.Node.Index) bool {
        for (stmts) |stmt| {
            if (self.nodeCanFail(stmt)) return true;
        }
        return false;
    }

    fn isPotentiallyFallibleValue(self: *const AnalyzerCtx, raw_node: Ast.Node.Index) bool {
        const node = self.unwrapGroup(raw_node);
        return switch (self.tree.nodeTag(node)) {
            .number_literal,
            .char_literal,
            .string_literal,
            .multiline_string_literal,
            .enum_literal,
            .unreachable_literal,
            => false,
            .identifier => blk: {
                const name = self.tree.tokenSlice(self.tree.nodeMainToken(node));
                if (mem.eql(u8, name, "true") or mem.eql(u8, name, "false") or mem.eql(u8, name, "null") or mem.eql(u8, name, "undefined")) {
                    break :blk false;
                }
                if (self.lookupVar(name)) |v| {
                    if (v.is_non_fallible_value) break :blk false;
                }
                break :blk true;
            },
            .struct_init, .struct_init_comma, .struct_init_dot, .struct_init_dot_comma, .struct_init_dot_two, .struct_init_dot_two_comma, .struct_init_one, .struct_init_one_comma => blk: {
                var sbuf: [2]Ast.Node.Index = undefined;
                if (self.tree.fullStructInit(&sbuf, node)) |si| {
                    for (si.ast.fields) |f| {
                        if (self.nodeCanFail(f)) break :blk true;
                    }
                }
                break :blk false;
            },
            .array_init, .array_init_comma, .array_init_dot, .array_init_dot_comma, .array_init_dot_two, .array_init_dot_two_comma, .array_init_one, .array_init_one_comma => blk: {
                var abuf: [2]Ast.Node.Index = undefined;
                if (self.tree.fullArrayInit(&abuf, node)) |ai| {
                    for (ai.ast.elements) |el| {
                        if (self.nodeCanFail(el)) break :blk true;
                    }
                }
                break :blk false;
            },
            .add, .sub, .mul, .div, .mod, .add_wrap, .sub_wrap, .mul_wrap, .add_sat, .sub_sat, .mul_sat, .bit_and, .bit_or, .bit_xor, .shl, .shr, .equal_equal, .bang_equal, .less_than, .greater_than, .less_or_equal, .greater_or_equal, .bool_and, .bool_or => blk: {
                const pair = self.tree.nodeData(node).node_and_node;
                break :blk self.nodeCanFail(pair[0]) or self.nodeCanFail(pair[1]);
            },
            .bool_not, .negation, .bit_not, .negation_wrap, .address_of => self.nodeCanFail(self.tree.nodeData(node).node),
            else => true,
        };
    }

    fn nodeCanFail(self: *const AnalyzerCtx, node: Ast.Node.Index) bool {
        switch (self.tree.nodeTag(node)) {
            // Do not cross into nested function or container declarations.
            .fn_decl,
            .container_decl,
            .container_decl_trailing,
            .container_decl_two,
            .container_decl_two_trailing,
            .container_decl_arg,
            .container_decl_arg_trailing,
            .tagged_union,
            .tagged_union_trailing,
            .tagged_union_two,
            .tagged_union_two_trailing,
            .tagged_union_enum_tag,
            .tagged_union_enum_tag_trailing,
            .@"defer",
            .@"errdefer",
            => return false,

            .@"try" => return true,

            .@"return" => {
                const ret_val = self.tree.nodeData(node).opt_node.unwrap() orelse return false;
                return self.isPotentiallyFallibleValue(ret_val);
            },

            .@"break" => {
                const brk = self.tree.nodeData(node).opt_token_and_opt_node;
                if (brk[0].unwrap()) |tok| {
                    if (self.isActiveBlockLabel(self.tree.tokenSlice(tok))) {
                        if (brk[1].unwrap()) |val| {
                            return self.isPotentiallyFallibleValue(val);
                        }
                    }
                }
                if (brk[1].unwrap()) |val| {
                    return self.nodeCanFail(val);
                }
                return false;
            },

            else => {
                // Recurse over child AST nodes.
                var found = false;
                self.visitChildren(node, &found, struct {
                    fn cb(ctx: *const AnalyzerCtx, child: Ast.Node.Index, state: *bool) void {
                        if (!state.* and ctx.nodeCanFail(child)) {
                            state.* = true;
                        }
                    }
                }.cb);
                return found;
            },
        }
    }

    // ------------------------------------------------------------------------
    // Analyzer: `suspicious_defer`
    // ------------------------------------------------------------------------

    fn checkSuspiciousDeferInLoop(self: *AnalyzerCtx, defer_node: Ast.Node.Index, is_errdefer: bool) Allocator.Error!void {
        if (!self.config.isEnabled(.suspicious_defer)) return;
        if (self.loop_depth == 0) return;

        const expr = self.tree.nodeData(defer_node).node;

        // Check calls inside the deferred expression for resource cleanup methods
        // (`.deinit()`, `.free()`, `.destroy()`, `.unlock()`, `.unlockShared()`,
        // `.close()`, `.release()`).
        var saw_cleanup_call = false;
        var flagged = false;
        try self.scanDeferCalls(defer_node, expr, is_errdefer, &saw_cleanup_call, &flagged);
        if (flagged) return;

        // For `errdefer` inside a loop without a cleanup call, flag only direct
        // mutations of outer variables (`outer = ...`, `outer.field = ...`) rather
        // than flagging outer context arguments such as `logger.warn(..., .{item})`.
        if (is_errdefer and !saw_cleanup_call) {
            if (self.findOuterMutationInExpr(expr)) |outer_name| {
                var msg_buf: [192]u8 = undefined;
                const msg = std.fmt.bufPrint(
                    &msg_buf,
                    "errdefer inside loop mutates outer variable '{s}' declared outside the loop",
                    .{outer_name},
                ) catch "errdefer inside loop mutates variable declared outside the loop";
                try self.emitAtNode(
                    defer_node,
                    .suspicious_defer,
                    msg,
                    "move errdefer outside the loop right after acquiring the outer resource, or manage loop-local state only",
                );
            }
        }
    }

    fn scanDeferCalls(
        self: *AnalyzerCtx,
        defer_node: Ast.Node.Index,
        raw_node: Ast.Node.Index,
        is_errdefer: bool,
        saw_cleanup_call: *bool,
        flagged: *bool,
    ) Allocator.Error!void {
        if (flagged.*) return;
        const node = self.unwrapGroup(raw_node);

        var cbuf: [1]Ast.Node.Index = undefined;
        if (self.tree.fullCall(&cbuf, node)) |call| {
            if (self.tree.nodeTag(call.ast.fn_expr) == .field_access) {
                const fa = self.tree.nodeData(call.ast.fn_expr).node_and_token;
                const method = self.tree.tokenSlice(fa[1]);

                const is_unlock = mem.eql(u8, method, "unlock") or mem.eql(u8, method, "unlockShared");
                if (mem.eql(u8, method, "deinit") or is_unlock or
                    mem.eql(u8, method, "free") or mem.eql(u8, method, "destroy") or
                    mem.eql(u8, method, "close") or mem.eql(u8, method, "release"))
                {
                    saw_cleanup_call.* = true;

                    // Determine the resource variable being released:
                    // - `alloc.free(buf)` / `alloc.destroy(ptr)` -> target is arg 0
                    // - `obj.deinit(...)` / `mu.unlock(...)` / `file.close(...)` / `obj.release()` -> target is receiver
                    const target_node = if ((mem.eql(u8, method, "free") or mem.eql(u8, method, "destroy")) and call.ast.params.len >= 1)
                        call.ast.params[0]
                    else
                        fa[0];

                    if (self.rootIdentName(target_node)) |target_name| {
                        if (self.lookupVar(target_name)) |v| {
                            if (v.loop_depth < self.loop_depth) {
                                // Paired `mu.lock(...); defer mu.unlock(...);` inside the same loop body is valid.
                                if (is_unlock and self.isLockedInCurrentLoop(target_name)) {
                                    return;
                                }
                                var msg_buf: [192]u8 = undefined;
                                const kw = if (is_errdefer) "errdefer" else "defer";
                                const msg = std.fmt.bufPrint(
                                    &msg_buf,
                                    "{s} inside loop calls '.{s}()' on '{s}' declared outside the loop",
                                    .{ kw, method, target_name },
                                ) catch "defer inside loop releases resource declared outside the loop";
                                try self.emitAtNode(
                                    defer_node,
                                    .suspicious_defer,
                                    msg,
                                    "move cleanup outside the loop so the outer resource is not released on the first iteration",
                                );
                                flagged.* = true;
                                return;
                            }
                        }
                    }
                }
            }
        }

        // Recurse into block statements or sub-expressions inside defer body.
        var bbuf: [2]Ast.Node.Index = undefined;
        if (self.tree.blockStatements(&bbuf, node)) |stmts| {
            for (stmts) |s| {
                try self.scanDeferCalls(defer_node, s, is_errdefer, saw_cleanup_call, flagged);
                if (flagged.*) return;
            }
            return;
        }
        if (self.tree.fullIf(node)) |if_n| {
            try self.scanDeferCalls(defer_node, if_n.ast.then_expr, is_errdefer, saw_cleanup_call, flagged);
            if (if_n.ast.else_expr.unwrap()) |e| {
                try self.scanDeferCalls(defer_node, e, is_errdefer, saw_cleanup_call, flagged);
            }
        }
    }

    /// Walks a deferred expression looking for direct mutations (`outer = ...`,
    /// `outer.field = ...`, `outer[i] = ...`, `outer += ...`) of a non-allocator
    /// variable declared outside the enclosing loop.
    fn findOuterMutationInExpr(self: *const AnalyzerCtx, node: Ast.Node.Index) ?[]const u8 {
        switch (self.tree.nodeTag(node)) {
            .fn_decl,
            .container_decl,
            .container_decl_trailing,
            .container_decl_two,
            .container_decl_two_trailing,
            .container_decl_arg,
            .container_decl_arg_trailing,
            .tagged_union,
            .tagged_union_trailing,
            .tagged_union_two,
            .tagged_union_two_trailing,
            .tagged_union_enum_tag,
            .tagged_union_enum_tag_trailing,
            => return null,

            .assign,
            .assign_mul,
            .assign_div,
            .assign_mod,
            .assign_add,
            .assign_sub,
            .assign_shl,
            .assign_shl_sat,
            .assign_shr,
            .assign_bit_and,
            .assign_bit_xor,
            .assign_bit_or,
            .assign_mul_wrap,
            .assign_add_wrap,
            .assign_sub_wrap,
            .assign_mul_sat,
            .assign_add_sat,
            .assign_sub_sat,
            => {
                const pair = self.tree.nodeData(node).node_and_node;
                if (self.outerNonAllocMutationTarget(pair[0])) |name| return name;
                return self.findOuterMutationInExpr(pair[1]);
            },

            .assign_destructure => {
                const ad = self.tree.assignDestructure(node);
                for (ad.ast.variables) |v| {
                    if (self.outerNonAllocMutationTarget(v)) |name| return name;
                }
                return self.findOuterMutationInExpr(ad.ast.value_expr);
            },

            else => {
                var found: ?[]const u8 = null;
                self.visitChildren(node, &found, struct {
                    fn cb(ctx: *const AnalyzerCtx, child: Ast.Node.Index, out: *?[]const u8) void {
                        if (out.* == null) {
                            out.* = ctx.findOuterMutationInExpr(child);
                        }
                    }
                }.cb);
                return found;
            },
        }
    }

    fn outerNonAllocMutationTarget(self: *const AnalyzerCtx, lhs: Ast.Node.Index) ?[]const u8 {
        var cur = self.unwrapGroup(lhs);
        while (true) {
            switch (self.tree.nodeTag(cur)) {
                .identifier => {
                    const name = self.tree.tokenSlice(self.tree.nodeMainToken(cur));
                    if (mem.eql(u8, name, "_")) return null;
                    if (self.lookupVar(name)) |v| {
                        if (v.loop_depth < self.loop_depth and !v.is_allocator) {
                            return name;
                        }
                    }
                    return null;
                },
                .field_access => cur = self.unwrapGroup(self.tree.nodeData(cur).node_and_token[0]),
                .deref => cur = self.unwrapGroup(self.tree.nodeData(cur).node),
                .unwrap_optional => cur = self.unwrapGroup(self.tree.nodeData(cur).node_and_token[0]),
                .array_access => cur = self.unwrapGroup(self.tree.nodeData(cur).node_and_node[0]),
                else => return null,
            }
        }
    }

    // ------------------------------------------------------------------------
    // Analyzer: `unbounded_loop` (--strict)
    // ------------------------------------------------------------------------

    fn checkUnboundedWhile(self: *AnalyzerCtx, while_node: Ast.Node.Index, w: Ast.full.While) Allocator.Error!void {
        if (!self.config.isEnabled(.unbounded_loop)) return;
        const cond = self.unwrapGroup(w.ast.cond_expr);
        if (self.tree.nodeTag(cond) != .identifier) return;
        if (!mem.eql(u8, self.tree.tokenSlice(self.tree.nodeMainToken(cond)), "true")) return;

        // Collect all identifiers modified by counter-like updates (`+=`, `-=`, etc.).
        var updated_buf: [16][]const u8 = undefined;
        var updated_len: usize = 0;
        if (w.ast.cont_expr.unwrap()) |cont| {
            self.collectUpdatedCounters(cont, &updated_buf, &updated_len);
        }
        self.collectUpdatedCounters(w.ast.then_expr, &updated_buf, &updated_len);

        if (updated_len > 0) {
            const updated = updated_buf[0..updated_len];
            if (self.bodyHasBoundCheckFor(w.ast.then_expr, updated)) {
                return;
            }
        }

        try self.emitAtNode(
            while_node,
            .unbounded_loop,
            "while (true) loop has no visible iteration counter or upper-bound check",
            "add an explicit iteration counter and upper bound (e.g. `var iter: usize = 0; while (iter < max_iters) : (iter += 1)`)",
        );
    }

    fn collectUpdatedCounters(self: *const AnalyzerCtx, node: Ast.Node.Index, buf: *[16][]const u8, len: *usize) void {
        if (len.* >= buf.len) return;
        switch (self.tree.nodeTag(node)) {
            .fn_decl,
            .container_decl,
            .container_decl_trailing,
            .container_decl_two,
            .container_decl_two_trailing,
            => return,
            .assign_add, .assign_sub, .assign_add_wrap, .assign_sub_wrap, .assign_add_sat, .assign_sub_sat => {
                const pair = self.tree.nodeData(node).node_and_node;
                if (self.rootIdentName(pair[0])) |name| {
                    appendUniqueSlice(buf, len, name);
                }
            },
            .assign => {
                const pair = self.tree.nodeData(node).node_and_node;
                if (self.rootIdentName(pair[0])) |name| {
                    const rhs = self.unwrapGroup(pair[1]);
                    switch (self.tree.nodeTag(rhs)) {
                        .add, .sub, .add_wrap, .sub_wrap, .add_sat, .sub_sat => {
                            if (self.nodeContainsIdent(rhs, name)) {
                                appendUniqueSlice(buf, len, name);
                            }
                        },
                        else => {},
                    }
                }
            },
            else => {
                const State = struct { buf: *[16][]const u8, len: *usize };
                var st: State = .{ .buf = buf, .len = len };
                self.visitChildren(node, &st, struct {
                    fn cb(ctx: *const AnalyzerCtx, child: Ast.Node.Index, s: *State) void {
                        ctx.collectUpdatedCounters(child, s.buf, s.len);
                    }
                }.cb);
            },
        }
    }

    fn bodyHasBoundCheckFor(self: *const AnalyzerCtx, node: Ast.Node.Index, counters: []const []const u8) bool {
        switch (self.tree.nodeTag(node)) {
            .fn_decl,
            .container_decl,
            .container_decl_trailing,
            .container_decl_two,
            .container_decl_two_trailing,
            => return false,
            .if_simple, .@"if" => {
                if (self.tree.fullIf(node)) |if_n| {
                    const cond_checks_counter = self.exprComparesAny(if_n.ast.cond_expr, counters);
                    if (cond_checks_counter and (self.nodeHasExit(if_n.ast.then_expr) or
                        (if_n.ast.else_expr.unwrap() != null and self.nodeHasExit(if_n.ast.else_expr.unwrap().?))))
                    {
                        return true;
                    }
                    if (self.bodyHasBoundCheckFor(if_n.ast.then_expr, counters)) return true;
                    if (if_n.ast.else_expr.unwrap()) |e| {
                        if (self.bodyHasBoundCheckFor(e, counters)) return true;
                    }
                }
                return false;
            },
            .call, .call_comma, .call_one, .call_one_comma => {
                var cbuf: [1]Ast.Node.Index = undefined;
                if (self.tree.fullCall(&cbuf, node)) |call| {
                    var segs: [4][]const u8 = undefined;
                    if (self.dottedChain(call.ast.fn_expr, &segs)) |chain| {
                        if (mem.eql(u8, chain[chain.len - 1], "assert") and call.ast.params.len >= 1) {
                            if (self.exprComparesAny(call.ast.params[0], counters)) return true;
                        }
                    }
                }
                return false;
            },
            else => {
                const State = struct { counters: []const []const u8, found: bool };
                var st: State = .{ .counters = counters, .found = false };
                self.visitChildren(node, &st, struct {
                    fn cb(ctx: *const AnalyzerCtx, child: Ast.Node.Index, s: *State) void {
                        if (!s.found and ctx.bodyHasBoundCheckFor(child, s.counters)) {
                            s.found = true;
                        }
                    }
                }.cb);
                return st.found;
            },
        }
    }

    fn exprComparesAny(self: *const AnalyzerCtx, raw_node: Ast.Node.Index, counters: []const []const u8) bool {
        const node = self.unwrapGroup(raw_node);
        switch (self.tree.nodeTag(node)) {
            .less_than, .less_or_equal, .greater_than, .greater_or_equal, .equal_equal, .bang_equal => {
                for (counters) |c| {
                    if (self.nodeContainsIdent(node, c)) return true;
                }
                return false;
            },
            .bool_and, .bool_or => {
                const pair = self.tree.nodeData(node).node_and_node;
                return self.exprComparesAny(pair[0], counters) or self.exprComparesAny(pair[1], counters);
            },
            .bool_not => return self.exprComparesAny(self.tree.nodeData(node).node, counters),
            else => return false,
        }
    }

    fn nodeHasExit(self: *const AnalyzerCtx, node: Ast.Node.Index) bool {
        switch (self.tree.nodeTag(node)) {
            .@"break", .@"return" => return true,
            .fn_decl, .while_simple, .while_cont, .@"while", .for_simple, .@"for" => return false,
            else => {
                var found = false;
                self.visitChildren(node, &found, struct {
                    fn cb(ctx: *const AnalyzerCtx, child: Ast.Node.Index, s: *bool) void {
                        if (!s.* and ctx.nodeHasExit(child)) s.* = true;
                    }
                }.cb);
                return found;
            },
        }
    }

    fn nodeContainsIdent(self: *const AnalyzerCtx, node: Ast.Node.Index, ident: []const u8) bool {
        const start = self.tree.firstToken(node);
        const end = self.tree.lastToken(node);
        var tok = start;
        while (tok <= end) : (tok += 1) {
            if (self.tree.tokenTag(tok) != .identifier) continue;
            if (tok > start and self.tree.tokenTag(tok - 1) == .period) continue;
            if (mem.eql(u8, self.tree.tokenSlice(tok), ident)) return true;
        }
        return false;
    }

    // ------------------------------------------------------------------------
    // Core AST Traversal
    // ------------------------------------------------------------------------

    fn analyzeRoot(self: *AnalyzerCtx) Allocator.Error!void {
        try self.checkPromoteToZest();
        const root_decls = self.tree.rootDecls();
        try self.collectContainerConsts(root_decls);
        for (root_decls) |decl| {
            try self.analyzeNode(decl);
        }
    }

    fn analyzeFnProto(self: *AnalyzerCtx, proto_node: Ast.Node.Index, bind_params: bool) Allocator.Error!void {
        var pbuf: [1]Ast.Node.Index = undefined;
        const proto = self.tree.fullFnProto(&pbuf, proto_node) orelse return;

        var it = proto.iterate(self.tree);
        while (it.next()) |param| {
            const type_expr = param.type_expr orelse continue;
            const is_comptime = if (param.comptime_noalias) |tok|
                self.tree.tokenTag(tok) == .keyword_comptime
            else
                false;

            // Analyzer: copy_lock (by-value lock/sync/arena parameter)
            if (!is_comptime and self.isNonCopyableLockType(type_expr, 0)) {
                const ty_src = self.tree.getNodeSource(type_expr);
                var msg_buf: [192]u8 = undefined;
                const msg = std.fmt.bufPrint(
                    &msg_buf,
                    "parameter passes '{s}' by value, copying internal synchronization or arena state",
                    .{ty_src},
                ) catch "parameter passes non-copyable synchronization/arena type by value";
                var hint_buf: [192]u8 = undefined;
                const hint = std.fmt.bufPrint(
                    &hint_buf,
                    "pass '*{s}' or '*const {s}' by pointer instead",
                    .{ ty_src, ty_src },
                ) catch "pass by pointer (*T or *const T) instead";
                try self.emitAtNode(type_expr, .copy_lock, msg, hint);
            }

            // Analyzer: large_value_param (--perf)
            if (!is_comptime and self.config.isEnabled(.large_value_param)) {
                const ty_unwrapped = self.unwrapGroup(type_expr);
                if (self.tree.fullArrayType(ty_unwrapped) != null) {
                    if (self.staticTypeSizeBytes(ty_unwrapped, 0)) |bytes| {
                        if (bytes > 128) {
                            const ty_src = self.tree.getNodeSource(ty_unwrapped);
                            var msg_buf: [192]u8 = undefined;
                            const msg = std.fmt.bufPrint(
                                &msg_buf,
                                "fixed array parameter '{s}' ({d} bytes) passed by value exceeds 128-byte threshold",
                                .{ ty_src, bytes },
                            ) catch "large fixed array parameter passed by value (>128 bytes)";
                            var hint_buf: [192]u8 = undefined;
                            const hint = std.fmt.bufPrint(
                                &hint_buf,
                                "pass '*const {s}' or a slice instead to avoid copying {d} bytes per call",
                                .{ ty_src, bytes },
                            ) catch "pass '*const [N]T' or '[]const T' instead";
                            try self.emitAtNode(ty_unwrapped, .large_value_param, msg, hint);
                        }
                    }
                }
            }

            if (bind_params) {
                if (param.name_token) |name_tok| {
                    const pname = self.tree.tokenSlice(name_tok);
                    try self.vars.append(self.gpa, .{
                        .name = pname,
                        .loop_depth = 0,
                        .is_lock = self.isNonCopyableLockType(type_expr, 0),
                        .is_lock_ptr = self.isPointerToLockType(type_expr),
                        .is_float = self.isFloatType(type_expr),
                        .is_allocator = self.isAllocatorType(type_expr),
                        .is_thread_id = isThreadIdIdent(pname),
                    });
                }
            }
        }
    }

    fn analyzeBlock(self: *AnalyzerCtx, block_node: Ast.Node.Index, stmts: []const Ast.Node.Index) Allocator.Error!void {
        const saved_vars = self.vars.items.len;
        defer self.vars.shrinkRetainingCapacity(saved_vars);

        const block_label = self.blockLabel(block_node);
        if (block_label) |lbl| {
            try self.block_labels.append(self.gpa, lbl);
        }
        defer if (block_label != null) {
            _ = self.block_labels.pop();
        };

        for (stmts, 0..) |stmt, idx| {
            const tag = self.tree.nodeTag(stmt);

            // Track `mu.lock()` / `try mu.lock(io)` / `mu.lockUncancelable(io)` calls
            // inside the active loop body so paired `defer mu.unlock(...)` per
            // iteration is never flagged.
            if (self.loop_depth > 0) {
                try self.recordLoopLockCall(stmt);
            }

            if (tag == .@"errdefer") {
                if (self.config.isEnabled(.dead_errdefer)) {
                    const remaining = stmts[idx + 1 ..];
                    if (!self.blockSliceCanFail(remaining)) {
                        try self.emitAtNode(
                            stmt,
                            .dead_errdefer,
                            "errdefer can never execute: no try or fallible return follows it in this block",
                            "remove the dead errdefer, or move it before the fallible operations it guards",
                        );
                    }
                }
                try self.checkSuspiciousDeferInLoop(stmt, true);
            } else if (tag == .@"defer") {
                try self.checkSuspiciousDeferInLoop(stmt, false);
            }

            try self.analyzeNode(stmt);
        }
    }

    fn blockLabel(self: *const AnalyzerCtx, block_node: Ast.Node.Index) ?[]const u8 {
        const lbrace = self.tree.nodeMainToken(block_node);
        if (lbrace >= 2 and self.tree.tokenTag(lbrace - 1) == .colon and self.tree.tokenTag(lbrace - 2) == .identifier) {
            return self.tree.tokenSlice(lbrace - 2);
        }
        return null;
    }

    /// Records a lock acquisition inside the active loop frame, unwrapping
    /// `try` and grouping parentheses so Zig 0.17 `try mu.lock(io)` and
    /// `mu.lockUncancelable(io)` pair cleanly with `defer mu.unlock(io)`.
    fn recordLoopLockCall(self: *AnalyzerCtx, stmt: Ast.Node.Index) Allocator.Error!void {
        var cur = stmt;
        while (true) {
            switch (self.tree.nodeTag(cur)) {
                .grouped_expression => cur = self.tree.nodeData(cur).node_and_token[0],
                .@"try" => cur = self.tree.nodeData(cur).node,
                else => break,
            }
        }
        var cbuf: [1]Ast.Node.Index = undefined;
        const call = self.tree.fullCall(&cbuf, cur) orelse return;
        if (self.tree.nodeTag(call.ast.fn_expr) != .field_access) return;
        const fa = self.tree.nodeData(call.ast.fn_expr).node_and_token;
        const method = self.tree.tokenSlice(fa[1]);
        if (mem.eql(u8, method, "lock") or
            mem.eql(u8, method, "lockShared") or
            mem.eql(u8, method, "tryLock") or
            mem.eql(u8, method, "lockUncancelable") or
            mem.eql(u8, method, "lockSharedUncancelable"))
        {
            if (self.rootIdentName(fa[0])) |name| {
                try self.loop_locked_names.append(self.gpa, name);
            }
        }
    }

    fn checkLockCopyExpr(self: *AnalyzerCtx, expr_node: Ast.Node.Index, is_return: bool) Allocator.Error!void {
        if (!self.config.isEnabled(.copy_lock)) return;
        const node = self.unwrapGroup(expr_node);

        // Copying via dereferencing a `*Mutex` / `*ArenaAllocator` is always a copy bug,
        // even in a `return ptr.*;` statement.
        if (self.tree.nodeTag(node) == .deref) {
            const inner = self.unwrapGroup(self.tree.nodeData(node).node);
            if (self.tree.nodeTag(inner) == .identifier) {
                const name = self.tree.tokenSlice(self.tree.nodeMainToken(inner));
                if (self.lookupVar(name)) |v| {
                    if (v.is_lock_ptr) {
                        var msg_buf: [192]u8 = undefined;
                        const msg = std.fmt.bufPrint(
                            &msg_buf,
                            "dereferencing '{s}.*' copies a non-copyable synchronization or arena value",
                            .{name},
                        ) catch "dereferencing pointer copies a non-copyable synchronization/arena value";
                        try self.emitAtNode(node, .copy_lock, msg, "keep using the pointer directly instead of copying by value");
                        return;
                    }
                }
            }
            return;
        }

        if (self.tree.nodeTag(node) == .identifier) {
            const name = self.tree.tokenSlice(self.tree.nodeMainToken(node));
            if (self.lookupVar(name)) |v| {
                if (v.is_lock) {
                    // Returning a function-local lock/arena moves it into the caller's
                    // result location (RLS) in any constructor/factory function, whereas
                    // returning a container-level global or parameter copies live state.
                    if (is_return and v.is_fn_local) return;
                    var msg_buf: [192]u8 = undefined;
                    const msg = std.fmt.bufPrint(
                        &msg_buf,
                        "copying '{s}' by value duplicates internal lock or arena state",
                        .{name},
                    ) catch "copying synchronization or arena variable by value";
                    var hint_buf: [192]u8 = undefined;
                    const hint = std.fmt.bufPrint(
                        &hint_buf,
                        "pass or borrow '&{s}' by pointer instead of copying by value",
                        .{name},
                    ) catch "pass '&x' by pointer instead";
                    try self.emitAtNode(node, .copy_lock, msg, hint);
                }
            }
        }
    }

    fn checkSharedBufCall(self: *AnalyzerCtx, call_node: Ast.Node.Index, call: Ast.full.Call) Allocator.Error!void {
        if (!self.config.isEnabled(.gpu_divergent_barrier)) return;
        if (call.ast.params.len != 2) return;

        var segs: [4][]const u8 = undefined;
        const chain = self.dottedChain(call.ast.fn_expr, &segs) orelse return;
        if (!mem.eql(u8, chain[chain.len - 1], "SharedBuf")) return;

        const elem_size = self.staticTypeSizeBytes(call.ast.params[0], 0) orelse return;
        const count = self.evalConstU64(call.ast.params[1], 0) orelse return;
        const total = std.math.mul(u64, elem_size, count) catch std.math.maxInt(u64);
        if (total > 49152) {
            var msg_buf: [192]u8 = undefined;
            const msg = std.fmt.bufPrint(
                &msg_buf,
                "SharedBuf allocation ({d} bytes) exceeds 48 KiB (49152 bytes) GPU workgroup shared-memory budget",
                .{total},
            ) catch "SharedBuf allocation exceeds 48 KiB GPU shared-memory budget";
            try self.emitAtNode(
                call_node,
                .gpu_divergent_barrier,
                msg,
                "reduce SharedBuf element count or tile size to fit within 48 KiB per workgroup",
            );
        }
    }

    fn checkCallAnalyzers(self: *AnalyzerCtx, call_node: Ast.Node.Index, call: Ast.full.Call) Allocator.Error!void {
        // 1. Check SharedBuf(T, N) > 48 KiB.
        try self.checkSharedBufCall(call_node, call);

        // 2. Check divergent GPU barriers (`barrierWorkgroup` / `barrierSubgroup`).
        if (self.in_gpu_fn and self.divergent_depth > 0 and self.config.isEnabled(.gpu_divergent_barrier)) {
            var segs: [4][]const u8 = undefined;
            if (self.dottedChain(call.ast.fn_expr, &segs)) |chain| {
                const last = chain[chain.len - 1];
                if (mem.eql(u8, last, "barrierWorkgroup") or mem.eql(u8, last, "barrierSubgroup")) {
                    var msg_buf: [192]u8 = undefined;
                    const msg = std.fmt.bufPrint(
                        &msg_buf,
                        "'{s}()' called inside thread-divergent control flow can deadlock the GPU workgroup",
                        .{last},
                    ) catch "GPU barrier called inside thread-divergent control flow";
                    try self.emitAtNode(
                        call_node,
                        .gpu_divergent_barrier,
                        msg,
                        "move the barrier outside thread-dependent branches so every lane reaches it uniformly",
                    );
                }
            }
        }

        // 3. Check passing lock/arena variables by value as call arguments.
        for (call.ast.params) |arg| {
            try self.checkLockCopyExpr(arg, false);
        }

        // 4. Analyzer: `loop_alloc` (--perf)
        if (self.loop_depth > 0 and self.config.isEnabled(.loop_alloc)) {
            if (self.tree.nodeTag(call.ast.fn_expr) == .field_access) {
                const fa = self.tree.nodeData(call.ast.fn_expr).node_and_token;
                const method = self.tree.tokenSlice(fa[1]);
                const is_alloc_receiver_method = (mem.eql(u8, method, "alloc") or
                    mem.eql(u8, method, "create") or
                    mem.eql(u8, method, "dupe")) and
                    self.isAllocatorArg(fa[0]);
                const is_alloc_first_param_method = (mem.eql(u8, method, "allocPrint") or
                    mem.eql(u8, method, "init")) and
                    call.ast.params.len >= 1 and
                    self.isAllocatorArg(call.ast.params[0]);

                if (is_alloc_receiver_method or is_alloc_first_param_method) {
                    var msg_buf: [192]u8 = undefined;
                    const msg = std.fmt.bufPrint(
                        &msg_buf,
                        "heap allocation via '.{s}(...)' inside a loop body",
                        .{method},
                    ) catch "heap allocation inside loop body";
                    try self.emitAtNode(
                        call_node,
                        .loop_alloc,
                        msg,
                        "hoist allocation outside the loop and reuse a buffer/arena (e.g. clearRetainingCapacity or FixedBufferAllocator)",
                    );
                }
            }
        }
    }

    fn checkSelfOp(self: *AnalyzerCtx, node: Ast.Node.Index, op_label: []const u8, lhs: Ast.Node.Index, rhs: Ast.Node.Index, is_eq_or_ne: bool) Allocator.Error!void {
        if (!self.config.isEnabled(.self_op)) return;
        if (!self.isPureNonLiteralSelfOpExpr(lhs)) return;
        if (!self.nodesTokenEquivalent(lhs, rhs)) return;

        // Avoid false positives on IEEE-754 float NaN checks (`x != x` / `x == x`).
        if (is_eq_or_ne) {
            if (self.isFloatExpr(lhs)) return;
            if (self.fn_name) |fname| {
                if (containsAsciiIgnoreCase(fname, "nan")) return;
            }
        }

        const expr_src = self.tree.getNodeSource(lhs);
        var msg_buf: [192]u8 = undefined;
        const msg = std.fmt.bufPrint(
            &msg_buf,
            "suspicious self-operation '{s} {s} {s}' with identical operands",
            .{ expr_src, op_label, expr_src },
        ) catch "suspicious self-operation with identical operands";
        const hint = if (is_eq_or_ne)
            "did you mean to compare against a different variable? (for float NaN checks, prefer std.math.isNan)"
        else
            "check whether the right-hand operand was meant to be a different variable";
        try self.emitAtNode(node, .self_op, msg, hint);
    }

    fn checkIdenticalBranches(self: *AnalyzerCtx, if_node: Ast.Node.Index, if_n: Ast.full.If) Allocator.Error!void {
        if (!self.config.isEnabled(.identical_branches)) return;
        const else_expr = if_n.ast.else_expr.unwrap() orelse return;

        // Skip empty blocks (`if (c) {} else {}`).
        var bbuf: [2]Ast.Node.Index = undefined;
        if (self.tree.blockStatements(&bbuf, if_n.ast.then_expr)) |stmts| {
            if (stmts.len == 0) return;
        }

        // Skip error-union captures (`if (res) |v| handle(v) else |v| handle(v)`) where
        // the same identifier name binds two distinct types (value vs error).
        if (if_n.payload_token != null and if_n.error_token != null) return;

        // Skip when then-branch captures a payload identifier that shadows an outer
        // variable of the same name referenced in the else-branch.
        if (if_n.payload_token) |ptok| {
            const actual_tok = if (self.tree.tokenTag(ptok) == .asterisk) ptok + 1 else ptok;
            if (self.tree.tokenTag(actual_tok) == .identifier) {
                const pname = self.tree.tokenSlice(actual_tok);
                if (!mem.eql(u8, pname, "_") and self.nodeContainsIdent(if_n.ast.then_expr, pname)) {
                    return;
                }
            }
        }

        if (self.nodesTokenEquivalent(if_n.ast.then_expr, else_expr)) {
            try self.emitAtNode(
                if_node,
                .identical_branches,
                "both branches of 'if / else' are identical",
                "fix the copy-paste mistake in one branch or simplify the redundant condition",
            );
        }
    }

    fn checkEmptyCatch(self: *AnalyzerCtx, catch_node: Ast.Node.Index, rhs: Ast.Node.Index) Allocator.Error!void {
        if (!self.config.isEnabled(.empty_catch)) return;
        var bbuf: [2]Ast.Node.Index = undefined;
        const stmts = self.tree.blockStatements(&bbuf, rhs) orelse return;
        if (stmts.len != 0) return;

        // Allow intentional empty catches with an inline comment inside `{ // ... }`
        // or a trailing same-line comment `catch {}; // ...`.
        const lbrace = self.tree.firstToken(rhs);
        const rbrace = self.tree.lastToken(rhs);
        const lbrace_start = self.tree.tokenStart(lbrace);
        const rbrace_start = self.tree.tokenStart(rbrace);
        if (rbrace_start > lbrace_start and mem.indexOf(u8, self.tree.source[lbrace_start..rbrace_start], "//") != null) {
            return;
        }
        const after_rbrace = rbrace_start + 1;
        if (after_rbrace < self.tree.source.len) {
            const line_end = mem.indexOfScalarPos(u8, self.tree.source, after_rbrace, '\n') orelse self.tree.source.len;
            if (mem.indexOf(u8, self.tree.source[after_rbrace..line_end], "//") != null) {
                return;
            }
        }

        try self.emitAtNode(
            catch_node,
            .empty_catch,
            "empty catch block silently discards an error without explanation",
            "handle or propagate the error with 'try', or add a comment inside '{ // reason }' explaining why ignoring it is safe",
        );
    }

    fn analyzeNode(self: *AnalyzerCtx, node: Ast.Node.Index) Allocator.Error!void {
        const tag = self.tree.nodeTag(node);

        // 1. Blocks
        var bbuf: [2]Ast.Node.Index = undefined;
        if (self.tree.blockStatements(&bbuf, node)) |stmts| {
            try self.analyzeBlock(node, stmts);
            return;
        }

        // 2. Containers (struct / union / enum / interface)
        var cdbuf: [2]Ast.Node.Index = undefined;
        if (tag != .root) {
            if (self.tree.fullContainerDecl(&cdbuf, node)) |cd| {
                const saved_consts = self.consts.items.len;
                const saved_vars = self.vars.items.len;
                const prev_in_fn_body = self.in_fn_body;
                defer {
                    self.consts.shrinkRetainingCapacity(saved_consts);
                    self.vars.shrinkRetainingCapacity(saved_vars);
                    self.in_fn_body = prev_in_fn_body;
                }
                self.in_fn_body = false;
                try self.collectContainerConsts(cd.ast.members);
                for (cd.ast.members) |m| try self.analyzeNode(m);
                return;
            }
        }

        // 3. Function declarations
        if (tag == .fn_decl) {
            const pair = self.tree.nodeData(node).node_and_node;
            const proto_node = pair[0];
            const body_node = pair[1];

            const prev_vars = self.vars.items.len;
            const prev_fn_name = self.fn_name;
            const prev_in_fn_body = self.in_fn_body;
            const prev_gpu = self.in_gpu_fn;
            const prev_loop_depth = self.loop_depth;
            const prev_div_depth = self.divergent_depth;
            const prev_labels_base = self.block_labels_base;
            defer {
                self.vars.shrinkRetainingCapacity(prev_vars);
                self.fn_name = prev_fn_name;
                self.in_fn_body = prev_in_fn_body;
                self.in_gpu_fn = prev_gpu;
                self.loop_depth = prev_loop_depth;
                self.divergent_depth = prev_div_depth;
                self.block_labels_base = prev_labels_base;
            }

            var pbuf: [1]Ast.Node.Index = undefined;
            if (self.tree.fullFnProto(&pbuf, proto_node)) |proto| {
                self.fn_name = if (proto.name_token) |nt| self.tree.tokenSlice(nt) else null;
            } else {
                self.fn_name = null;
            }
            self.in_gpu_fn = self.nodeMentionsGpu(proto_node) or self.nodeMentionsGpu(body_node);
            self.loop_depth = 0;
            self.divergent_depth = 0;
            self.block_labels_base = self.block_labels.items.len;

            try self.analyzeFnProto(proto_node, true);
            self.in_fn_body = true;
            try self.analyzeNode(body_node);
            return;
        }

        // 4. Standalone fn_proto (extern / interface method signature)
        switch (tag) {
            .fn_proto, .fn_proto_one, .fn_proto_simple, .fn_proto_multi => {
                try self.analyzeFnProto(node, false);
                return;
            },
            else => {},
        }

        // 5. Test declarations
        if (tag == .test_decl) {
            const td = self.tree.nodeData(node).opt_token_and_node;
            const prev_vars = self.vars.items.len;
            const prev_in_fn_body = self.in_fn_body;
            const prev_gpu = self.in_gpu_fn;
            const prev_loop = self.loop_depth;
            const prev_div = self.divergent_depth;
            const prev_labels_base = self.block_labels_base;
            defer {
                self.vars.shrinkRetainingCapacity(prev_vars);
                self.in_fn_body = prev_in_fn_body;
                self.in_gpu_fn = prev_gpu;
                self.loop_depth = prev_loop;
                self.divergent_depth = prev_div;
                self.block_labels_base = prev_labels_base;
            }
            self.in_fn_body = true;
            self.in_gpu_fn = self.nodeMentionsGpu(td[1]);
            self.loop_depth = 0;
            self.divergent_depth = 0;
            self.block_labels_base = self.block_labels.items.len;
            try self.analyzeNode(td[1]);
            return;
        }

        // 6. Variable declarations
        if (self.tree.fullVarDecl(node)) |vd| {
            const name_tok = vd.ast.mut_token + 1;
            const vname = if (self.tree.tokenTag(name_tok) == .identifier) self.tree.tokenSlice(name_tok) else null;
            const is_const = self.tree.tokenTag(vd.ast.mut_token) == .keyword_const;

            var is_lock = false;
            var is_lock_ptr = false;
            var is_float = false;
            var is_alloc = false;
            var is_tid = if (vname) |n| isThreadIdIdent(n) else false;
            var is_non_fallible_val = false;
            var has_error_union_type = false;

            if (vd.ast.type_node.unwrap()) |ty| {
                is_lock = self.isNonCopyableLockType(ty, 0);
                is_lock_ptr = self.isPointerToLockType(ty);
                is_float = self.isFloatType(ty);
                is_alloc = self.isAllocatorType(ty);
                const unwrapped_ty = self.unwrapGroup(ty);
                if (self.tree.nodeTag(unwrapped_ty) == .error_union) {
                    has_error_union_type = true;
                } else if (self.isKnownNonErrorUnionType(unwrapped_ty)) {
                    is_non_fallible_val = true;
                }
                try self.analyzeNode(ty);
            }

            if (vd.ast.init_node.unwrap()) |init_n| {
                if (self.isLockInitializerExpr(init_n)) {
                    is_lock = true;
                }
                if (self.isFloatExpr(init_n)) {
                    is_float = true;
                }
                if (self.in_gpu_fn and self.exprDependsOnThreadId(init_n)) {
                    is_tid = true;
                }
                // For `var`, only a known non-error-union type annotation guarantees
                // non-fallibility (a literal initializer like `var r: anyerror!u32 = 0`
                // or `var r: Result = 0` can later be assigned an error). For `const`,
                // still guard against an explicit `.error_union` type annotation.
                if (is_const and !has_error_union_type and !self.isPotentiallyFallibleValue(init_n)) {
                    is_non_fallible_val = true;
                }
                // Check copying an existing lock local (`const m2 = m;`).
                try self.checkLockCopyExpr(init_n, false);
                try self.analyzeNode(init_n);
            }

            if (vname) |n| {
                try self.vars.append(self.gpa, .{
                    .name = n,
                    .loop_depth = self.loop_depth,
                    .is_fn_local = self.in_fn_body,
                    .is_lock = is_lock,
                    .is_lock_ptr = is_lock_ptr,
                    .is_float = is_float,
                    .is_allocator = is_alloc,
                    .is_thread_id = is_tid,
                    .is_non_fallible_value = is_non_fallible_val,
                });
            }
            return;
        }

        // 7. If expressions
        if (self.tree.fullIf(node)) |if_n| {
            try self.checkIdenticalBranches(node, if_n);
            try self.analyzeNode(if_n.ast.cond_expr);

            const is_div = self.in_gpu_fn and self.exprDependsOnThreadId(if_n.ast.cond_expr);
            if (is_div) self.divergent_depth += 1;
            defer if (is_div) {
                self.divergent_depth -= 1;
            };

            const saved_vars = self.vars.items.len;
            const saved_locks = self.loop_locked_names.items.len;
            defer {
                self.vars.shrinkRetainingCapacity(saved_vars);
                self.loop_locked_names.shrinkRetainingCapacity(saved_locks);
            }
            if (self.loop_depth > 0) {
                try self.recordLoopLockCall(if_n.ast.cond_expr);
            }
            if (if_n.payload_token) |ptok| {
                try self.bindPayloadToken(ptok, self.loop_depth);
            }
            try self.analyzeNode(if_n.ast.then_expr);
            self.loop_locked_names.shrinkRetainingCapacity(saved_locks);

            if (if_n.ast.else_expr.unwrap()) |else_n| {
                const saved_else = self.vars.items.len;
                defer self.vars.shrinkRetainingCapacity(saved_else);
                if (if_n.error_token) |etok| {
                    try self.bindPayloadToken(etok, self.loop_depth);
                }
                try self.analyzeNode(else_n);
            }
            return;
        }

        // 8. While loops
        if (self.tree.fullWhile(node)) |w| {
            try self.checkUnboundedWhile(node, w);
            try self.analyzeNode(w.ast.cond_expr);

            const is_div = self.in_gpu_fn and self.exprDependsOnThreadId(w.ast.cond_expr);
            if (is_div) self.divergent_depth += 1;
            defer if (is_div) {
                self.divergent_depth -= 1;
            };

            // Scope `loop_depth`, `loop_frames`, and payload bindings strictly
            // around `cont_expr` and `then_expr`; `else_expr` executes at most
            // once after loop termination at the enclosing `loop_depth`.
            {
                const lock_start = self.loop_locked_names.items.len;
                try self.loop_frames.append(self.gpa, .{ .lock_start = lock_start });
                self.loop_depth += 1;
                const saved_vars = self.vars.items.len;
                defer {
                    self.vars.shrinkRetainingCapacity(saved_vars);
                    self.loop_depth -= 1;
                    _ = self.loop_frames.pop();
                    self.loop_locked_names.shrinkRetainingCapacity(lock_start);
                }

                if (w.payload_token) |ptok| {
                    try self.bindPayloadToken(ptok, self.loop_depth);
                }
                if (w.ast.cont_expr.unwrap()) |cont| {
                    try self.analyzeNode(cont);
                }
                try self.analyzeNode(w.ast.then_expr);
            }

            if (w.ast.else_expr.unwrap()) |else_n| {
                const saved_else = self.vars.items.len;
                defer self.vars.shrinkRetainingCapacity(saved_else);
                if (w.error_token) |etok| {
                    try self.bindPayloadToken(etok, self.loop_depth);
                }
                try self.analyzeNode(else_n);
            }
            return;
        }

        // 9. For loops
        if (self.tree.fullFor(node)) |f| {
            var is_div = false;
            for (f.ast.inputs) |inp| {
                try self.analyzeNode(inp);
                if (self.in_gpu_fn and self.exprDependsOnThreadId(inp)) {
                    is_div = true;
                }
            }
            if (is_div) self.divergent_depth += 1;
            defer if (is_div) {
                self.divergent_depth -= 1;
            };

            {
                const lock_start = self.loop_locked_names.items.len;
                try self.loop_frames.append(self.gpa, .{ .lock_start = lock_start });
                self.loop_depth += 1;
                const saved_vars = self.vars.items.len;
                defer {
                    self.vars.shrinkRetainingCapacity(saved_vars);
                    self.loop_depth -= 1;
                    _ = self.loop_frames.pop();
                    self.loop_locked_names.shrinkRetainingCapacity(lock_start);
                }

                try self.bindForPayloads(f.payload_token, self.loop_depth);
                try self.analyzeNode(f.ast.then_expr);
            }

            if (f.ast.else_expr.unwrap()) |else_n| {
                try self.analyzeNode(else_n);
            }
            return;
        }

        // 10. Switch expressions
        if (self.tree.fullSwitch(node)) |sw| {
            try self.analyzeNode(sw.ast.condition);
            const is_div = self.in_gpu_fn and self.exprDependsOnThreadId(sw.ast.condition);
            if (is_div) self.divergent_depth += 1;
            defer if (is_div) {
                self.divergent_depth -= 1;
            };

            for (sw.ast.cases) |case_node| {
                if (self.tree.fullSwitchCase(case_node)) |sc| {
                    for (sc.ast.values) |v| try self.analyzeNode(v);
                    const saved_vars = self.vars.items.len;
                    defer self.vars.shrinkRetainingCapacity(saved_vars);
                    if (sc.payload_token) |ptok| {
                        try self.bindPayloadToken(ptok, self.loop_depth);
                    }
                    try self.analyzeNode(sc.ast.target_expr);
                }
            }
            return;
        }

        // 11. Calls
        var call_buf: [1]Ast.Node.Index = undefined;
        if (self.tree.fullCall(&call_buf, node)) |call| {
            try self.checkCallAnalyzers(node, call);
            try self.analyzeNode(call.ast.fn_expr);
            for (call.ast.params) |arg| try self.analyzeNode(arg);
            return;
        }

        // 12. Specific expression/statement nodes
        switch (tag) {
            .@"catch" => {
                const pair = self.tree.nodeData(node).node_and_node;
                try self.checkEmptyCatch(node, pair[1]);
                try self.analyzeNode(pair[0]);
                try self.analyzeNode(pair[1]);
            },
            .assign => {
                const pair = self.tree.nodeData(node).node_and_node;
                try self.checkSelfOp(node, "=", pair[0], pair[1], false);
                // Ignore `_ = m;` discard idiom when checking lock copy.
                const is_discard = self.tree.nodeTag(pair[0]) == .identifier and
                    mem.eql(u8, self.tree.tokenSlice(self.tree.nodeMainToken(pair[0])), "_");
                if (!is_discard) {
                    try self.checkLockCopyExpr(pair[1], false);
                }
                try self.analyzeNode(pair[0]);
                try self.analyzeNode(pair[1]);
            },
            .equal_equal => {
                const pair = self.tree.nodeData(node).node_and_node;
                try self.checkSelfOp(node, "==", pair[0], pair[1], true);
                try self.analyzeNode(pair[0]);
                try self.analyzeNode(pair[1]);
            },
            .bang_equal => {
                const pair = self.tree.nodeData(node).node_and_node;
                try self.checkSelfOp(node, "!=", pair[0], pair[1], true);
                try self.analyzeNode(pair[0]);
                try self.analyzeNode(pair[1]);
            },
            .sub => {
                const pair = self.tree.nodeData(node).node_and_node;
                try self.checkSelfOp(node, "-", pair[0], pair[1], false);
                try self.analyzeNode(pair[0]);
                try self.analyzeNode(pair[1]);
            },
            .bit_xor => {
                const pair = self.tree.nodeData(node).node_and_node;
                try self.checkSelfOp(node, "^", pair[0], pair[1], false);
                try self.analyzeNode(pair[0]);
                try self.analyzeNode(pair[1]);
            },
            .div => {
                const pair = self.tree.nodeData(node).node_and_node;
                try self.checkSelfOp(node, "/", pair[0], pair[1], false);
                try self.analyzeNode(pair[0]);
                try self.analyzeNode(pair[1]);
            },
            .bool_and => {
                const pair = self.tree.nodeData(node).node_and_node;
                try self.checkSelfOp(node, "and", pair[0], pair[1], false);
                try self.analyzeNode(pair[0]);
                try self.analyzeNode(pair[1]);
            },
            .bool_or => {
                const pair = self.tree.nodeData(node).node_and_node;
                try self.checkSelfOp(node, "or", pair[0], pair[1], false);
                try self.analyzeNode(pair[0]);
                try self.analyzeNode(pair[1]);
            },
            .@"return" => {
                if (self.tree.nodeData(node).opt_node.unwrap()) |ret_val| {
                    try self.checkLockCopyExpr(ret_val, true);
                    try self.analyzeNode(ret_val);
                }
            },
            else => {
                // Walk any remaining child nodes generically.
                var children: [8]Ast.Node.Index = undefined;
                var child_count: usize = 0;
                self.collectImmediateChildren(node, &children, &child_count);
                if (child_count > 0) {
                    for (children[0..child_count]) |ch| {
                        try self.analyzeNode(ch);
                    }
                } else {
                    // Handle variable-length child lists (struct_init, array_init, builtin_call, assign_destructure).
                    var sbuf: [2]Ast.Node.Index = undefined;
                    if (self.tree.fullStructInit(&sbuf, node)) |si| {
                        if (si.ast.type_expr.unwrap()) |t| try self.analyzeNode(t);
                        for (si.ast.fields) |f| try self.analyzeNode(f);
                        return;
                    }
                    var abuf: [2]Ast.Node.Index = undefined;
                    if (self.tree.fullArrayInit(&abuf, node)) |ai| {
                        if (ai.ast.type_expr.unwrap()) |t| try self.analyzeNode(t);
                        for (ai.ast.elements) |el| try self.analyzeNode(el);
                        return;
                    }
                    var bcbuf: [2]Ast.Node.Index = undefined;
                    if (self.tree.builtinCallParams(&bcbuf, node)) |params| {
                        for (params) |p| try self.analyzeNode(p);
                        return;
                    }
                    if (tag == .assign_destructure) {
                        const ad = self.tree.assignDestructure(node);
                        for (ad.ast.variables) |v| try self.analyzeNode(v);
                        try self.analyzeNode(ad.ast.value_expr);
                        return;
                    }
                }
            },
        }
    }

    fn bindPayloadToken(self: *AnalyzerCtx, ptok: Ast.TokenIndex, depth: u32) Allocator.Error!void {
        const actual = if (self.tree.tokenTag(ptok) == .asterisk) ptok + 1 else ptok;
        if (self.tree.tokenTag(actual) != .identifier) return;
        const name = self.tree.tokenSlice(actual);
        if (mem.eql(u8, name, "_")) return;
        try self.vars.append(self.gpa, .{ .name = name, .loop_depth = depth });
    }

    fn bindForPayloads(self: *AnalyzerCtx, first_tok: Ast.TokenIndex, depth: u32) Allocator.Error!void {
        var tok = first_tok;
        while (tok < self.tree.tokens.len) : (tok += 1) {
            switch (self.tree.tokenTag(tok)) {
                .pipe => break,
                .comma, .asterisk => continue,
                .identifier => {
                    const name = self.tree.tokenSlice(tok);
                    if (!mem.eql(u8, name, "_")) {
                        try self.vars.append(self.gpa, .{ .name = name, .loop_depth = depth });
                    }
                },
                else => break,
            }
        }
    }

    /// Collects fixed-arity child nodes for generic AST traversal.
    fn collectImmediateChildren(self: *const AnalyzerCtx, node: Ast.Node.Index, out: *[8]Ast.Node.Index, count: *usize) void {
        const tag = self.tree.nodeTag(node);
        const add = struct {
            fn push(buf: *[8]Ast.Node.Index, n: *usize, child: Ast.Node.Index) void {
                if (n.* < buf.len) {
                    buf[n.*] = child;
                    n.* += 1;
                }
            }
        }.push;

        switch (tag) {
            .@"try",
            .@"defer",
            .@"errdefer",
            .@"comptime",
            .@"nosuspend",
            .@"suspend",
            .@"resume",
            .bool_not,
            .negation,
            .bit_not,
            .negation_wrap,
            .address_of,
            .deref,
            .optional_type,
            => add(out, count, self.tree.nodeData(node).node),

            .grouped_expression,
            .field_access,
            .unwrap_optional,
            => add(out, count, self.tree.nodeData(node).node_and_token[0]),

            .add,
            .sub,
            .mul,
            .div,
            .mod,
            .add_wrap,
            .sub_wrap,
            .mul_wrap,
            .add_sat,
            .sub_sat,
            .mul_sat,
            .shl,
            .shl_sat,
            .shr,
            .bit_and,
            .bit_or,
            .bit_xor,
            .array_cat,
            .merge_error_sets,
            .error_union,
            .@"orelse",
            .bool_and,
            .bool_or,
            .equal_equal,
            .bang_equal,
            .less_than,
            .greater_than,
            .less_or_equal,
            .greater_or_equal,
            .assign,
            .assign_mul,
            .assign_div,
            .assign_mod,
            .assign_add,
            .assign_sub,
            .assign_shl,
            .assign_shl_sat,
            .assign_shr,
            .assign_bit_and,
            .assign_bit_xor,
            .assign_bit_or,
            .assign_mul_wrap,
            .assign_add_wrap,
            .assign_sub_wrap,
            .assign_mul_sat,
            .assign_add_sat,
            .assign_sub_sat,
            .array_access,
            .array_type,
            .switch_range,
            .@"catch",
            => {
                const pair = self.tree.nodeData(node).node_and_node;
                add(out, count, pair[0]);
                add(out, count, pair[1]);
            },

            .for_range => {
                const pair = self.tree.nodeData(node).node_and_opt_node;
                add(out, count, pair[0]);
                if (pair[1].unwrap()) |end| add(out, count, end);
            },

            .slice_open, .slice, .slice_sentinel => {
                if (self.tree.fullSlice(node)) |sl| {
                    add(out, count, sl.ast.sliced);
                    add(out, count, sl.ast.start);
                    if (sl.ast.end.unwrap()) |e| add(out, count, e);
                    if (sl.ast.sentinel.unwrap()) |s| add(out, count, s);
                }
            },

            .@"break", .@"continue" => {
                if (self.tree.nodeData(node).opt_token_and_opt_node[1].unwrap()) |v| {
                    add(out, count, v);
                }
            },

            .@"return" => {
                if (self.tree.nodeData(node).opt_node.unwrap()) |v| {
                    add(out, count, v);
                }
            },

            .container_field, .container_field_init, .container_field_align => {
                if (self.tree.fullContainerField(node)) |cf| {
                    if (cf.ast.type_expr.unwrap()) |t| add(out, count, t);
                    if (cf.ast.value_expr.unwrap()) |v| add(out, count, v);
                }
            },

            .ptr_type, .ptr_type_aligned, .ptr_type_sentinel, .ptr_type_bit_range => {
                if (self.tree.fullPtrType(node)) |pt| {
                    add(out, count, pt.ast.child_type);
                }
            },

            .array_type_sentinel => {
                if (self.tree.fullArrayType(node)) |at| {
                    add(out, count, at.ast.elem_count);
                    add(out, count, at.ast.elem_type);
                }
            },

            else => {},
        }
    }

    /// Visits all direct children of `node` without allocating, passing `state`
    /// to `callback`. Used by read-only AST queries (`nodeCanFail`, `collectUpdatedCounters`, etc.).
    fn visitChildren(
        self: *const AnalyzerCtx,
        node: Ast.Node.Index,
        state: anytype,
        comptime callback: fn (*const AnalyzerCtx, Ast.Node.Index, @TypeOf(state)) void,
    ) void {
        var bbuf: [2]Ast.Node.Index = undefined;
        if (self.tree.blockStatements(&bbuf, node)) |stmts| {
            for (stmts) |s| callback(self, s, state);
            return;
        }
        if (self.tree.fullVarDecl(node)) |vd| {
            if (vd.ast.type_node.unwrap()) |t| callback(self, t, state);
            if (vd.ast.init_node.unwrap()) |i| callback(self, i, state);
            return;
        }
        if (self.tree.fullIf(node)) |if_n| {
            callback(self, if_n.ast.cond_expr, state);
            callback(self, if_n.ast.then_expr, state);
            if (if_n.ast.else_expr.unwrap()) |e| callback(self, e, state);
            return;
        }
        if (self.tree.fullWhile(node)) |w| {
            callback(self, w.ast.cond_expr, state);
            if (w.ast.cont_expr.unwrap()) |c| callback(self, c, state);
            callback(self, w.ast.then_expr, state);
            if (w.ast.else_expr.unwrap()) |e| callback(self, e, state);
            return;
        }
        if (self.tree.fullFor(node)) |f| {
            for (f.ast.inputs) |inp| callback(self, inp, state);
            callback(self, f.ast.then_expr, state);
            if (f.ast.else_expr.unwrap()) |e| callback(self, e, state);
            return;
        }
        if (self.tree.fullSwitch(node)) |sw| {
            callback(self, sw.ast.condition, state);
            for (sw.ast.cases) |c| {
                if (self.tree.fullSwitchCase(c)) |sc| {
                    for (sc.ast.values) |v| callback(self, v, state);
                    callback(self, sc.ast.target_expr, state);
                }
            }
            return;
        }
        var cbuf: [1]Ast.Node.Index = undefined;
        if (self.tree.fullCall(&cbuf, node)) |call| {
            callback(self, call.ast.fn_expr, state);
            for (call.ast.params) |p| callback(self, p, state);
            return;
        }
        var sbuf: [2]Ast.Node.Index = undefined;
        if (self.tree.fullStructInit(&sbuf, node)) |si| {
            if (si.ast.type_expr.unwrap()) |t| callback(self, t, state);
            for (si.ast.fields) |f| callback(self, f, state);
            return;
        }
        var abuf: [2]Ast.Node.Index = undefined;
        if (self.tree.fullArrayInit(&abuf, node)) |ai| {
            if (ai.ast.type_expr.unwrap()) |t| callback(self, t, state);
            for (ai.ast.elements) |el| callback(self, el, state);
            return;
        }
        var bcbuf: [2]Ast.Node.Index = undefined;
        if (self.tree.builtinCallParams(&bcbuf, node)) |params| {
            for (params) |p| callback(self, p, state);
            return;
        }
        if (self.tree.nodeTag(node) == .assign_destructure) {
            const ad = self.tree.assignDestructure(node);
            for (ad.ast.variables) |v| callback(self, v, state);
            callback(self, ad.ast.value_expr, state);
            return;
        }

        var children: [8]Ast.Node.Index = undefined;
        var count: usize = 0;
        self.collectImmediateChildren(node, &children, &count);
        for (children[0..count]) |ch| {
            callback(self, ch, state);
        }
    }
};

fn isIgnoredEquivToken(tag: Token.Tag) bool {
    return tag == .doc_comment or tag == .container_doc_comment;
}

fn isThreadIdIdent(name: []const u8) bool {
    return mem.eql(u8, name, "tid") or
        mem.eql(u8, name, "local_id") or
        mem.eql(u8, name, "global_id") or
        mem.eql(u8, name, "lane_id") or
        mem.eql(u8, name, "thread_id") or
        mem.eql(u8, name, "laneId") or
        mem.eql(u8, name, "localId") or
        mem.eql(u8, name, "globalId") or
        mem.eql(u8, name, "invocationId") or
        mem.eql(u8, name, "localInvocationId") or
        mem.eql(u8, name, "globalInvocationId") or
        mem.eql(u8, name, "subgroupInvocationId");
}

fn scalarByteSize(name: []const u8) ?u64 {
    if (mem.eql(u8, name, "u8") or mem.eql(u8, name, "i8") or mem.eql(u8, name, "bool")) return 1;
    if (mem.eql(u8, name, "u16") or mem.eql(u8, name, "i16") or mem.eql(u8, name, "f16")) return 2;
    if (mem.eql(u8, name, "u32") or mem.eql(u8, name, "i32") or mem.eql(u8, name, "f32")) return 4;
    if (mem.eql(u8, name, "u64") or mem.eql(u8, name, "i64") or mem.eql(u8, name, "f64") or
        mem.eql(u8, name, "usize") or mem.eql(u8, name, "isize")) return 8;
    if (mem.eql(u8, name, "u128") or mem.eql(u8, name, "i128") or mem.eql(u8, name, "f128")) return 16;
    return null;
}

fn parseZigIntU64(raw: []const u8) ?u64 {
    if (raw.len == 0 or mem.indexOfScalar(u8, raw, '.') != null) return null;
    var clean_buf: [64]u8 = undefined;
    var n: usize = 0;
    for (raw) |c| {
        if (c == '_') continue;
        if (n >= clean_buf.len) return null;
        clean_buf[n] = c;
        n += 1;
    }
    if (n == 0) return null;
    return std.fmt.parseInt(u64, clean_buf[0..n], 0) catch null;
}

fn containsAsciiIgnoreCase(haystack: []const u8, needle: []const u8) bool {
    if (needle.len == 0 or needle.len > haystack.len) return false;
    var i: usize = 0;
    while (i + needle.len <= haystack.len) : (i += 1) {
        if (std.ascii.eqlIgnoreCase(haystack[i .. i + needle.len], needle)) return true;
    }
    return false;
}

fn appendUniqueSlice(buf: *[16][]const u8, len: *usize, val: []const u8) void {
    for (buf[0..len.*]) |existing| {
        if (mem.eql(u8, existing, val)) return;
    }
    if (len.* < buf.len) {
        buf[len.*] = val;
        len.* += 1;
    }
}

/// Parses and vets a single source buffer in memory, appending findings to `findings`.
///
/// Why: Keeping the core analysis engine decoupled from filesystem I/O enables
/// fast millisecond-scale unit tests and direct reuse from `zest lsp`.
pub fn vetSource(
    gpa: Allocator,
    path: []const u8,
    source: [:0]const u8,
    config: Config,
    findings: *FindingList,
) (Allocator.Error || error{ParseError})!void {
    var tree = try Ast.parse(gpa, source, .{
        .mode = .zig,
        .is_zest = mem.endsWith(u8, path, ".zest"),
    });
    defer tree.deinit(gpa);

    if (tree.errors.len != 0) return error.ParseError;

    var ctx: AnalyzerCtx = .{
        .gpa = gpa,
        .tree = &tree,
        .path = path,
        .config = config,
        .findings = findings,
    };
    defer ctx.deinit();

    try ctx.analyzeRoot();
}

// ============================================================================
// Filesystem Walker & CLI Entry Point
// ============================================================================

const VetWalker = struct {
    gpa: Allocator,
    io: Io,
    config: Config,
    findings: *FindingList,
    seen: std.AutoHashMap(Io.File.INode, void),
    any_io_or_parse_error: bool = false,
    log_errors: bool = true,

    fn deinit(self: *VetWalker) void {
        self.seen.deinit();
    }

    fn recordIoErr(self: *VetWalker, comptime fmt: []const u8, args: anytype) void {
        if (self.log_errors) {
            std.log.err(fmt, args);
        }
        self.any_io_or_parse_error = true;
    }

    fn vetPath(self: *VetWalker, display_path: []const u8, dir: Io.Dir, sub_path: []const u8) Allocator.Error!void {
        self.vetPathFile(display_path, dir, sub_path) catch |err| switch (err) {
            error.IsDir => return self.vetPathDir(display_path, dir, sub_path),
            error.AccessDenied => {
                // On some platforms opening a directory as a file returns AccessDenied;
                // retry as a directory, preserving AccessDenied if the path is a file.
                var opened = dir.openDir(self.io, sub_path, .{ .iterate = true }) catch |dir_err| {
                    const report_err = if (dir_err == error.NotDir) error.AccessDenied else dir_err;
                    self.recordIoErr("vetting '{s}': {t}", .{ display_path, report_err });
                    return;
                };
                defer opened.close(self.io);
                return self.vetOpenedDir(display_path, opened);
            },
            error.OutOfMemory => return error.OutOfMemory,
            else => self.recordIoErr("vetting '{s}': {t}", .{ display_path, err }),
        };
    }

    fn vetPathDir(self: *VetWalker, display_path: []const u8, parent_dir: Io.Dir, parent_sub_path: []const u8) Allocator.Error!void {
        var dir = parent_dir.openDir(self.io, parent_sub_path, .{ .iterate = true }) catch |err| {
            self.recordIoErr("vetting '{s}': {t}", .{ display_path, err });
            return;
        };
        defer dir.close(self.io);
        return self.vetOpenedDir(display_path, dir);
    }

    fn vetOpenedDir(self: *VetWalker, display_path: []const u8, dir: Io.Dir) Allocator.Error!void {
        const stat = dir.stat(self.io) catch |err| {
            self.recordIoErr("vetting '{s}': {t}", .{ display_path, err });
            return;
        };
        if (try self.seen.fetchPut(stat.inode, {})) |_| return;

        var it = dir.iterate();
        while (it.next(self.io) catch |err| {
            self.recordIoErr("vetting '{s}': {t}", .{ display_path, err });
            return;
        }) |entry| {
            if (shouldSkipDirEntry(entry.name)) continue;

            const is_dir = entry.kind == .directory;
            const is_src = entry.kind == .file and
                (mem.endsWith(u8, entry.name, ".zest") or mem.endsWith(u8, entry.name, ".zig"));
            if (!is_dir and !is_src) continue;

            const child_display = if (mem.eql(u8, display_path, "."))
                try self.gpa.dupe(u8, entry.name)
            else
                try fs.path.join(self.gpa, &.{ display_path, entry.name });
            defer self.gpa.free(child_display);

            if (is_dir) {
                try self.vetPathDir(child_display, dir, entry.name);
            } else {
                self.vetPathFile(child_display, dir, entry.name) catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    else => self.recordIoErr("vetting '{s}': {t}", .{ child_display, err }),
                };
            }
        }
    }

    fn vetPathFile(self: *VetWalker, display_path: []const u8, dir: Io.Dir, sub_path: []const u8) !void {
        const file = try dir.openFile(self.io, sub_path, .{});
        var closed = false;
        errdefer if (!closed) file.close(self.io);

        const stat = try file.stat(self.io);
        if (stat.kind == .directory) return error.IsDir;

        var read_buf: [1024]u8 = undefined;
        var reader = file.reader(self.io, &read_buf);
        reader.size = stat.size;

        const source = std.zig.readSourceFileToEndAlloc(self.gpa, &reader) catch |err| switch (err) {
            error.ReadFailed => return reader.err.?,
            else => |e| return e,
        };
        defer self.gpa.free(source);

        file.close(self.io);
        closed = true;

        if (try self.seen.fetchPut(stat.inode, {})) |_| return;

        vetSource(self.gpa, display_path, source, self.config, self.findings) catch |err| switch (err) {
            error.ParseError => self.recordIoErr("parse error while vetting '{s}'", .{display_path}),
            else => |e| return e,
        };
    }
};

/// Computes the process exit code for `zest vet`.
///
/// Why: Informational advisories (such as `promote_to_zest`) should surface to
/// developers without failing CI pipelines. Only non-info findings (warnings or
/// higher) and I/O or parse errors return exit status `1`.
pub fn exitCode(findings: []const Finding, any_io_or_parse_error: bool) u8 {
    if (any_io_or_parse_error) return 1;
    for (findings) |f| {
        if (f.severity != .info) return 1;
    }
    return 0;
}

/// CLI entry point for `zest vet [options] [paths...]`.
pub fn run(gpa: Allocator, arena: Allocator, io: Io, args: []const []const u8) !void {
    _ = arena;

    var opts = switch (try parseArgs(gpa, args)) {
        .ok => |o| o,
        .unknown_flag => |flag| {
            var err_buf: Io.Writer.Allocating = .init(gpa);
            defer err_buf.deinit();
            try err_buf.writer.print("error: unrecognized option for 'zest vet': '{s}'\n\n{s}", .{ flag, usage_vet });
            try Io.File.stderr().writeStreamingAll(io, err_buf.written());
            process.exit(2);
        },
        .unknown_analyzer => |name| {
            var err_buf: Io.Writer.Allocating = .init(gpa);
            defer err_buf.deinit();
            try err_buf.writer.print("error: unknown analyzer '{s}'\nRun 'zest vet --list' to see available analyzers.\n", .{name});
            try Io.File.stderr().writeStreamingAll(io, err_buf.written());
            process.exit(2);
        },
    };
    defer opts.deinit(gpa);

    if (opts.help) {
        try Io.File.stdout().writeStreamingAll(io, usage_vet);
        return process.cleanExit(io);
    }

    if (opts.list) {
        var out_buf: Io.Writer.Allocating = .init(gpa);
        defer out_buf.deinit();
        try writeAnalyzerList(&out_buf.writer);
        try Io.File.stdout().writeStreamingAll(io, out_buf.written());
        return process.cleanExit(io);
    }

    var findings = FindingList.init(gpa);
    defer findings.deinit();

    var walker: VetWalker = .{
        .gpa = gpa,
        .io = io,
        .config = opts.config,
        .findings = &findings,
        .seen = .init(gpa),
    };
    defer walker.deinit();

    for (opts.paths.items) |p| {
        try walker.vetPath(p, Io.Dir.cwd(), p);
    }

    var out_buf: Io.Writer.Allocating = .init(gpa);
    defer out_buf.deinit();
    if (opts.json) {
        try writeFindingsJson(&out_buf.writer, findings.items.items);
    } else {
        try writeFindingsText(&out_buf.writer, findings.items.items);
    }
    if (out_buf.written().len > 0) {
        try Io.File.stdout().writeStreamingAll(io, out_buf.written());
    }

    const code = exitCode(findings.items.items, walker.any_io_or_parse_error);
    if (code != 0) {
        process.exit(code);
    }
}

/// Provided for debugging/testing purposes; unused by the compiler.
pub fn main(init: process.Init) !void {
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    return run(init.gpa, init.arena.allocator(), init.io, args[1..]);
}

// ============================================================================
// Unit Tests (TDD)
// ============================================================================

fn expectSingleFinding(
    source: [:0]const u8,
    path: []const u8,
    config: Config,
    expected: AnalyzerId,
) !void {
    const gpa = std.testing.allocator;
    var findings = FindingList.init(gpa);
    defer findings.deinit();
    try vetSource(gpa, path, source, config, &findings);
    var count: usize = 0;
    for (findings.items.items) |f| {
        if (f.analyzer == expected) count += 1;
    }
    if (count == 0) {
        std.debug.print("Expected finding {s} in {s}, got {d} findings\n", .{ expected.info().code, path, findings.items.items.len });
        return error.TestExpectedFinding;
    }
}

fn expectNoFinding(
    source: [:0]const u8,
    path: []const u8,
    config: Config,
    unexpected: AnalyzerId,
) !void {
    const gpa = std.testing.allocator;
    var findings = FindingList.init(gpa);
    defer findings.deinit();
    try vetSource(gpa, path, source, config, &findings);
    for (findings.items.items) |f| {
        if (f.analyzer == unexpected) {
            std.debug.print("Unexpected finding {s} at {s}:{d}:{d}: {s}\n", .{
                f.analyzer.info().code,
                f.path,
                f.line,
                f.col,
                f.message,
            });
            return error.TestUnexpectedFinding;
        }
    }
}

test "parseArgs handles defaults, tiers, enable/disable, json, list, help, and errors" {
    const gpa = std.testing.allocator;

    // 0 args defaults to `.` with default tier enabled and opt-in tiers off.
    switch (try parseArgs(gpa, &.{})) {
        .ok => |*opts_val| {
            var opts = opts_val.*;
            defer opts.deinit(gpa);
            try std.testing.expectEqual(@as(usize, 1), opts.paths.items.len);
            try std.testing.expectEqualStrings(".", opts.paths.items[0]);
            try std.testing.expect(opts.config.isEnabled(.copy_lock));
            try std.testing.expect(!opts.config.isEnabled(.loop_alloc));
            try std.testing.expect(!opts.config.isEnabled(.unbounded_loop));
        },
        else => return error.TestUnexpectedResult,
    }

    // --perf --strict --disable=copy_lock --json src/
    switch (try parseArgs(gpa, &.{ "--perf", "--strict", "--disable=copy_lock", "--json", "src" })) {
        .ok => |*opts_val| {
            var opts = opts_val.*;
            defer opts.deinit(gpa);
            try std.testing.expect(opts.json);
            try std.testing.expect(!opts.config.isEnabled(.copy_lock));
            try std.testing.expect(opts.config.isEnabled(.loop_alloc));
            try std.testing.expect(opts.config.isEnabled(.large_value_param));
            try std.testing.expect(opts.config.isEnabled(.unbounded_loop));
            try std.testing.expectEqual(@as(usize, 1), opts.paths.items.len);
            try std.testing.expectEqualStrings("src", opts.paths.items[0]);
        },
        else => return error.TestUnexpectedResult,
    }

    // Unknown analyzer rejected.
    switch (try parseArgs(gpa, &.{"--enable=does_not_exist"})) {
        .unknown_analyzer => |name| try std.testing.expectEqualStrings("does_not_exist", name),
        else => return error.TestUnexpectedResult,
    }

    // Unknown flag rejected.
    switch (try parseArgs(gpa, &.{"--bogus"})) {
        .unknown_flag => |flag| try std.testing.expectEqualStrings("--bogus", flag),
        else => return error.TestUnexpectedResult,
    }
}

test "shouldSkipDirEntry skips vcs, caches, build outputs, node_modules, target, and hidden dirs" {
    try std.testing.expect(shouldSkipDirEntry(".git"));
    try std.testing.expect(shouldSkipDirEntry(".zig-cache"));
    try std.testing.expect(shouldSkipDirEntry("zig-cache"));
    try std.testing.expect(shouldSkipDirEntry("zig-out"));
    try std.testing.expect(shouldSkipDirEntry("node_modules"));
    try std.testing.expect(shouldSkipDirEntry("target"));
    try std.testing.expect(shouldSkipDirEntry(".hidden"));
    try std.testing.expect(!shouldSkipDirEntry("src"));
    try std.testing.expect(!shouldSkipDirEntry("lib"));
}

test "writeFindingsText and writeFindingsJson render exact diagnostic format" {
    const gpa = std.testing.allocator;
    var list = FindingList.init(gpa);
    defer list.deinit();
    try list.append("src/foo.zest", 12, 5, .copy_lock, "passing mutex by value copies lock state", "pass '*std.Thread.Mutex' instead");

    var buf: Io.Writer.Allocating = .init(gpa);
    defer buf.deinit();

    try writeFindingsText(&buf.writer, list.items.items);
    try std.testing.expectEqualStrings(
        "src/foo.zest:12:5: warning[zest.vet.copy_lock]: passing mutex by value copies lock state\n  hint: pass '*std.Thread.Mutex' instead\n",
        buf.written(),
    );

    buf.clearRetainingCapacity();
    try writeFindingsJson(&buf.writer, list.items.items);
    const parsed = try std.json.parseFromSlice(std.json.Value, gpa, buf.written(), .{});
    defer parsed.deinit();
    try std.testing.expectEqual(@as(usize, 1), parsed.value.array.items.len);
    const obj = parsed.value.array.items[0].object;
    try std.testing.expectEqualStrings("src/foo.zest", obj.get("path").?.string);
    try std.testing.expectEqual(@as(i64, 12), obj.get("line").?.integer);
    try std.testing.expectEqual(@as(i64, 5), obj.get("col").?.integer);
    try std.testing.expectEqualStrings("warning", obj.get("severity").?.string);
    try std.testing.expectEqualStrings("zest.vet.copy_lock", obj.get("code").?.string);
}

test "analyzer copy_lock detects by-value params and local copies without flagging pointers or init returns" {
    const cfg = Config.initDefault();

    // Positives: by-value params for all sync/arena types.
    try expectSingleFinding(
        "fn f(m: std.Thread.Mutex) void { _ = m; }\n",
        "a.zest",
        cfg,
        .copy_lock,
    );
    try expectSingleFinding(
        "fn f(m: std.zest.AsyncMutex) void { _ = m; }\n",
        "a.zest",
        cfg,
        .copy_lock,
    );
    try expectSingleFinding(
        "fn f(v: std.atomic.Value(u32)) void { _ = v; }\n",
        "a.zest",
        cfg,
        .copy_lock,
    );
    try expectSingleFinding(
        "fn f(a: std.heap.ArenaAllocator) void { _ = a; }\n",
        "a.zest",
        cfg,
        .copy_lock,
    );
    try expectSingleFinding(
        "fn f(m: std.Io.Mutex) void { _ = m; }\n",
        "a.zest",
        cfg,
        .copy_lock,
    );
    try expectSingleFinding(
        "fn f(c: std.Thread.Condition) void { _ = c; }\n",
        "a.zest",
        cfg,
        .copy_lock,
    );
    // Positive: copying a local lock variable or passing it by value.
    try expectSingleFinding(
        \\fn f() void {
        \\    var m: std.Thread.Mutex = .{};
        \\    const m2 = m;
        \\    _ = m2;
        \\}
        \\
    , "a.zest", cfg, .copy_lock);
    try expectSingleFinding(
        \\fn f(gpa: std.mem.Allocator) void {
        \\    var arena = std.heap.ArenaAllocator.init(gpa);
        \\    helper(arena);
        \\}
        \\
    , "a.zest", cfg, .copy_lock);

    // Negatives: pointers, method calls, address-of, and init() return.
    try expectNoFinding(
        \\fn f(m: *std.Thread.Mutex, v: *const std.atomic.Value(u32)) void {
        \\    m.lock();
        \\    defer m.unlock();
        \\    _ = v.load(.acquire);
        \\}
        \\
    , "a.zest", cfg, .copy_lock);
    try expectNoFinding(
        \\fn init(gpa: std.mem.Allocator) std.heap.ArenaAllocator {
        \\    return std.heap.ArenaAllocator.init(gpa);
        \\}
        \\fn initLocal(gpa: std.mem.Allocator) std.heap.ArenaAllocator {
        \\    var arena = std.heap.ArenaAllocator.init(gpa);
        \\    return arena;
        \\}
        \\fn passPtr() void {
        \\    var m: std.Thread.Mutex = .{};
        \\    takePtr(&m);
        \\}
        \\
    , "a.zest", cfg, .copy_lock);
}

test "analyzer dead_errdefer detects unreachable errdefer and allows valid fallible paths" {
    const cfg = Config.initDefault();

    // Positives.
    try expectSingleFinding(
        \\fn f(x: *Foo) !u32 {
        \\    errdefer x.deinit();
        \\    return 42;
        \\}
        \\
    , "a.zest", cfg, .dead_errdefer);
    try expectSingleFinding(
        \\fn f(x: *Foo) !void {
        \\    x.setup();
        \\    errdefer x.deinit();
        \\}
        \\
    , "a.zest", cfg, .dead_errdefer);
    try expectSingleFinding(
        \\fn f(x: *Foo) !Bar {
        \\    errdefer x.deinit();
        \\    return .{ .ptr = x };
        \\}
        \\
    , "a.zest", cfg, .dead_errdefer);

    // Negatives.
    try expectNoFinding(
        \\fn f(x: *Foo) !u32 {
        \\    errdefer x.deinit();
        \\    try step2();
        \\    return 42;
        \\}
        \\
    , "a.zest", cfg, .dead_errdefer);
    try expectNoFinding(
        \\fn f(x: *Foo, bad: bool) !void {
        \\    errdefer x.deinit();
        \\    if (bad) return error.Invalid;
        \\}
        \\
    , "a.zest", cfg, .dead_errdefer);
    try expectNoFinding(
        \\fn f(x: *Foo) !u32 {
        \\    errdefer x.deinit();
        \\    return fallibleCall();
        \\}
        \\
    , "a.zest", cfg, .dead_errdefer);
}

test "analyzer self_op detects identical pure operands while skipping float NaN checks and calls" {
    const cfg = Config.initDefault();

    // Positives.
    try expectSingleFinding("fn f(x: *u32) void { x.* = x.*; }\n", "a.zest", cfg, .self_op);
    try expectSingleFinding("fn f(a: u32) bool { return a == a; }\n", "a.zest", cfg, .self_op);
    try expectSingleFinding("fn f(a: u32) bool { return a != a; }\n", "a.zest", cfg, .self_op);
    try expectSingleFinding("fn f(a: i32) i32 { return a - a; }\n", "a.zest", cfg, .self_op);
    try expectSingleFinding("fn f(a: u32) u32 { return a ^ a; }\n", "a.zest", cfg, .self_op);
    try expectSingleFinding("fn f(a: u32) u32 { return a / a; }\n", "a.zest", cfg, .self_op);
    try expectSingleFinding("fn f(a: bool) bool { return a and a; }\n", "a.zest", cfg, .self_op);
    try expectSingleFinding("fn f(a: bool) bool { return a or a; }\n", "a.zest", cfg, .self_op);

    // Negatives: float NaN check, calls with side effects, distinct operands, literals.
    try expectNoFinding("fn isNanVal(x: f64) bool { return x != x; }\n", "a.zest", cfg, .self_op);
    try expectNoFinding("fn check(x: f32) bool { return x != x; }\n", "a.zest", cfg, .self_op);
    try expectNoFinding("fn isNan(x: anytype) bool { return x != x; }\n", "a.zest", cfg, .self_op);
    try expectNoFinding("fn f() bool { return next() == next(); }\n", "a.zest", cfg, .self_op);
    try expectNoFinding("fn f(a: u32, b: u32) bool { return a == b; }\n", "a.zest", cfg, .self_op);
}

test "analyzer identical_branches flags duplicate if/else bodies and ignores empty or distinct branches" {
    const cfg = Config.initDefault();

    try expectSingleFinding(
        \\fn f(cond: bool, x: *u32) void {
        \\    if (cond) {
        \\        x.* = 1;
        \\    } else {
        \\        x.* = 1;
        \\    }
        \\}
        \\
    , "a.zest", cfg, .identical_branches);
    try expectSingleFinding(
        "fn f(cond: bool) u32 { return if (cond) 42 else 42; }\n",
        "a.zest",
        cfg,
        .identical_branches,
    );

    // Negatives: empty blocks, different bodies, error-union captures.
    try expectNoFinding(
        "fn f(cond: bool) void { if (cond) {} else {} }\n",
        "a.zest",
        cfg,
        .identical_branches,
    );
    try expectNoFinding(
        "fn f(cond: bool) u32 { return if (cond) 1 else 2; }\n",
        "a.zest",
        cfg,
        .identical_branches,
    );
    try expectNoFinding(
        \\fn f(res: anyerror!u32) void {
        \\    if (res) |v| { handle(v); } else |v| { handle(v); }
        \\}
        \\
    , "a.zest", cfg, .identical_branches);
}

test "analyzer gpu_divergent_barrier catches divergent barriers and oversized SharedBuf" {
    const cfg = Config.initDefault();

    // Positive: barrier inside thread-divergent if (direct and via tainted local).
    try expectSingleFinding(
        \\fn kernel(d: Dispatch, buf: GlobalSlice(f32)) void {
        \\    _ = buf;
        \\    if (d.localId().x < 16) {
        \\        d.barrierWorkgroup();
        \\    }
        \\}
        \\
    , "k.zest", cfg, .gpu_divergent_barrier);
    try expectSingleFinding(
        \\fn kernel(d: Dispatch, n: u32) void {
        \\    const tid = d.globalId().x;
        \\    if (tid < n) {
        \\        d.barrierSubgroup();
        \\    }
        \\}
        \\
    , "k.zest", cfg, .gpu_divergent_barrier);
    // Positive: SharedBuf exceeding 48 KiB (49152 bytes).
    try expectSingleFinding(
        \\fn kernel(d: Dispatch) void {
        \\    _ = d;
        \\    var sh = SharedBuf(f32, 16384).init();
        \\    _ = sh;
        \\}
        \\
    , "k.zest", cfg, .gpu_divergent_barrier);

    // Negatives: uniform control flow, barrier after divergent branch, SharedBuf <= 48 KiB.
    try expectNoFinding(
        \\fn kernel(d: Dispatch, tiles: u32) void {
        \\    for (0..tiles) |_| {
        \\        if (d.localId().x < 16) {
        \\            work();
        \\        }
        \\        d.barrierWorkgroup();
        \\    }
        \\}
        \\
    , "k.zest", cfg, .gpu_divergent_barrier);
    try expectNoFinding(
        \\fn kernel(d: Dispatch) void {
        \\    _ = d;
        \\    var sh = SharedBuf(f32, 12288).init();
        \\    _ = sh;
        \\}
        \\
    , "k.zest", cfg, .gpu_divergent_barrier);
}

test "analyzer empty_catch flags silent error discards and allows commented ignores" {
    const cfg = Config.initDefault();

    try expectSingleFinding("fn f() void { work() catch {}; }\n", "a.zest", cfg, .empty_catch);
    try expectSingleFinding("fn f() void { work() catch |_| {}; }\n", "a.zest", cfg, .empty_catch);

    try expectNoFinding(
        \\fn f() void {
        \\    work() catch {
        \\        // intentionally ignored: best-effort cleanup
        \\    };
        \\}
        \\
    , "a.zest", cfg, .empty_catch);
    try expectNoFinding(
        "fn f() void { work() catch {}; // best-effort cleanup\n}\n",
        "a.zest",
        cfg,
        .empty_catch,
    );
    try expectNoFinding("fn f() void { work() catch |e| log(e); }\n", "a.zest", cfg, .empty_catch);
}

test "analyzer suspicious_defer catches outer resource cleanup inside loops while allowing inner cleanup" {
    const cfg = Config.initDefault();

    // Positives.
    try expectSingleFinding(
        \\fn f(alloc: std.mem.Allocator, items: []const u32) !void {
        \\    var outer = try Box.init(alloc);
        \\    for (items) |_| {
        \\        errdefer outer.deinit(alloc);
        \\        try step();
        \\    }
        \\}
        \\
    , "a.zest", cfg, .suspicious_defer);
    try expectSingleFinding(
        \\fn f(alloc: std.mem.Allocator, items: []const u32) !void {
        \\    var outer = try Box.init(alloc);
        \\    for (items) |_| {
        \\        defer outer.deinit(alloc);
        \\        try step();
        \\    }
        \\}
        \\
    , "a.zest", cfg, .suspicious_defer);
    try expectSingleFinding(
        \\fn f(mu: *std.Thread.Mutex, items: []const u32) void {
        \\    mu.lock();
        \\    for (items) |_| {
        \\        defer mu.unlock();
        \\        work();
        \\    }
        \\}
        \\
    , "a.zest", cfg, .suspicious_defer);

    // Negatives: loop-local resource, paired lock/unlock inside loop, defer outside loop.
    try expectNoFinding(
        \\fn f(alloc: std.mem.Allocator, items: []const u32) !void {
        \\    for (items) |_| {
        \\        var inner = try Box.init(alloc);
        \\        errdefer inner.deinit(alloc);
        \\        try step();
        \\        inner.deinit(alloc);
        \\    }
        \\}
        \\
    , "a.zest", cfg, .suspicious_defer);
    try expectNoFinding(
        \\fn f(mu: *std.Thread.Mutex, items: []const u32) void {
        \\    for (items) |_| {
        \\        mu.lock();
        \\        defer mu.unlock();
        \\        work();
        \\    }
        \\}
        \\
    , "a.zest", cfg, .suspicious_defer);
}

test "analyzer promote_to_zest suggests promotion for safe .zig files only" {
    const cfg = Config.initDefault();

    // Positive: pure safe .zig file.
    try expectSingleFinding("pub fn add(a: u32, b: u32) u32 { return a + b; }\n", "src/math.zig", cfg, .promote_to_zest);

    // Negatives: .zest file, build.zig, unsafe constructs.
    try expectNoFinding("pub fn add(a: u32, b: u32) u32 { return a + b; }\n", "src/math.zest", cfg, .promote_to_zest);
    try expectNoFinding("pub fn build(b: *std.Build) void { _ = b; }\n", "build.zig", cfg, .promote_to_zest);
    try expectNoFinding("pub fn f(p: *anyopaque) *u32 { return @ptrCast(@alignCast(p)); }\n", "src/raw.zig", cfg, .promote_to_zest);
    try expectNoFinding("pub fn f(p: [*]u8) u8 { return p[0]; }\n", "src/raw.zig", cfg, .promote_to_zest);
    try expectNoFinding("extern fn puts(s: [*:0]const u8) c_int;\n", "src/ffi.zig", cfg, .promote_to_zest);
    try expectNoFinding("pub fn nop() void { asm volatile (\"nop\"); }\n", "src/asm.zig", cfg, .promote_to_zest);
    try expectNoFinding("pub fn f(p: *allowzero u8) *u8 { return p; }\n", "src/az.zig", cfg, .promote_to_zest);
    try expectNoFinding("const raw = std.zest.raw;\npub fn f() void { _ = raw; }\n", "src/zr.zig", cfg, .promote_to_zest);
}

test "opt-in perf analyzers loop_alloc and large_value_param respect --perf tier" {
    const default_cfg = Config.initDefault();
    var perf_cfg = Config.initDefault();
    perf_cfg.enableTier(.perf);

    const loop_alloc_src: [:0]const u8 =
        \\fn f(alloc: std.mem.Allocator, n: usize) !void {
        \\    for (0..n) |_| {
        \\        const buf = try alloc.alloc(u8, 64);
        \\        alloc.free(buf);
        \\    }
        \\}
        \\
    ;
    try expectNoFinding(loop_alloc_src, "a.zest", default_cfg, .loop_alloc);
    try expectSingleFinding(loop_alloc_src, "a.zest", perf_cfg, .loop_alloc);
    try expectSingleFinding(
        \\fn f(alloc: std.mem.Allocator, n: usize) !void {
        \\    var i: usize = 0;
        \\    while (i < n) : (i += 1) {
        \\        var b = try Box.init(alloc, 1);
        \\        b.deinit(alloc);
        \\    }
        \\}
        \\
    , "a.zest", perf_cfg, .loop_alloc);
    // Negative: non-allocator init inside loop.
    try expectNoFinding(
        \\fn f(n: usize) void {
        \\    for (0..n) |i| {
        \\        const p = Point.init(i, 0);
        \\        _ = p;
        \\    }
        \\}
        \\
    , "a.zest", perf_cfg, .loop_alloc);

    const large_param_src: [:0]const u8 = "fn f(buf: [256]u8) u8 { return buf[0]; }\n";
    try expectNoFinding(large_param_src, "a.zest", default_cfg, .large_value_param);
    try expectSingleFinding(large_param_src, "a.zest", perf_cfg, .large_value_param);
    try expectNoFinding("fn f(buf: [128]u8) u8 { return buf[0]; }\n", "a.zest", perf_cfg, .large_value_param);
    try expectNoFinding("fn f(buf: *const [256]u8) u8 { return buf[0]; }\n", "a.zest", perf_cfg, .large_value_param);
    try expectNoFinding("fn f(comptime buf: [256]u8) u8 { return buf[0]; }\n", "a.zest", perf_cfg, .large_value_param);
}

test "opt-in strict analyzer unbounded_loop flags unbounded while(true) and allows bounded loops" {
    const default_cfg = Config.initDefault();
    var strict_cfg = Config.initDefault();
    strict_cfg.enableTier(.strict);

    const unbounded_src: [:0]const u8 =
        \\fn f() void {
        \\    while (true) {
        \\        if (ready()) break;
        \\    }
        \\}
        \\
    ;
    try expectNoFinding(unbounded_src, "a.zest", default_cfg, .unbounded_loop);
    try expectSingleFinding(unbounded_src, "a.zest", strict_cfg, .unbounded_loop);

    // Negative: bounded with counter + break check.
    try expectNoFinding(
        \\fn f(max_iters: usize) void {
        \\    var iter: usize = 0;
        \\    while (true) : (iter += 1) {
        \\        if (iter >= max_iters) break;
        \\        if (ready()) break;
        \\    }
        \\}
        \\
    , "a.zest", strict_cfg, .unbounded_loop);
    try expectNoFinding(
        \\fn f() !void {
        \\    var rem: u32 = 100;
        \\    while (true) {
        \\        if (rem == 0) return error.Timeout;
        \\        rem -= 1;
        \\        if (ready()) break;
        \\    }
        \\}
        \\
    , "a.zest", strict_cfg, .unbounded_loop);
}

test "extra edge cases: aliases, deref copy_lock, tryLock in loop, SharedBuf expr, and Core Zest interfaces" {
    const cfg = Config.initDefault();

    // Type alias for std.Thread.Mutex and deref copy `*Mutex` -> `m.*`.
    try expectSingleFinding(
        \\const MyMutex = std.Thread.Mutex;
        \\fn f(m: MyMutex) void { _ = m; }
        \\
    , "a.zest", cfg, .copy_lock);
    try expectSingleFinding(
        \\fn f(m: *std.Thread.Mutex) void {
        \\    const copy = m.*;
        \\    _ = copy;
        \\}
        \\
    , "a.zest", cfg, .copy_lock);

    // Paired `if (mu.tryLock()) { defer mu.unlock(); }` inside loop must NOT false-positive.
    try expectNoFinding(
        \\fn f(mu: *std.Thread.Mutex, items: []const u32) void {
        \\    for (items) |_| {
        \\        if (mu.tryLock()) {
        \\            defer mu.unlock();
        \\            work();
        \\        }
        \\    }
        \\}
        \\
    , "a.zest", cfg, .suspicious_defer);

    // `defer alloc.free(outer_buf)` inside loop IS flagged, while inner_buf is NOT.
    try expectSingleFinding(
        \\fn f(alloc: std.mem.Allocator, items: []const u32) !void {
        \\    const outer_buf = try alloc.alloc(u8, 16);
        \\    for (items) |_| {
        \\        defer alloc.free(outer_buf);
        \\        work();
        \\    }
        \\}
        \\
    , "a.zest", cfg, .suspicious_defer);
    try expectNoFinding(
        \\fn f(alloc: std.mem.Allocator, items: []const u32) !void {
        \\    for (items) |_| {
        \\        const inner_buf = try alloc.alloc(u8, 16);
        \\        defer alloc.free(inner_buf);
        \\        work();
        \\    }
        \\}
        \\
    , "a.zest", cfg, .suspicious_defer);

    // SharedBuf with constant expression size > 48 KiB and switch divergent barrier.
    try expectSingleFinding(
        \\const TILE = 256;
        \\fn kernel(d: Dispatch) void {
        \\    _ = d;
        \\    var sh = SharedBuf(f32, TILE * 64).init();
        \\    _ = sh;
        \\}
        \\
    , "k.zest", cfg, .gpu_divergent_barrier);
    try expectSingleFinding(
        \\fn kernel(d: Dispatch) void {
        \\    switch (d.laneId()) {
        \\        0 => d.barrierSubgroup(),
        \\        else => {},
        \\    }
        \\}
        \\
    , "k.zest", cfg, .gpu_divergent_barrier);

    // Core Zest `interface { ... }` parses cleanly in .zest files.
    try expectNoFinding(
        \\pub const Reader = interface {
        \\    fn read(self: *Self, buf: []u8) !usize;
        \\};
        \\
    , "iface.zest", cfg, .copy_lock);
}

test "writeAnalyzerList lists all analyzers and VetWalker skips ignored dirs on disk" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var list_buf: Io.Writer.Allocating = .init(gpa);
    defer list_buf.deinit();
    try writeAnalyzerList(&list_buf.writer);
    for (analyzer_table) |meta| {
        try std.testing.expect(mem.indexOf(u8, list_buf.written(), meta.name) != null);
        try std.testing.expect(mem.indexOf(u8, list_buf.written(), meta.code) != null);
    }

    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();

    try tmp.dir.writeFile(io, .{
        .sub_path = "bug.zest",
        .data = "fn f(a: u32) bool { return a == a; }\n",
    });
    try tmp.dir.createDirPath(io, "node_modules");
    try tmp.dir.writeFile(io, .{
        .sub_path = "node_modules/skip.zest",
        .data = "fn f(a: u32) bool { return a == a; }\n",
    });
    try tmp.dir.createDirPath(io, "target");
    try tmp.dir.writeFile(io, .{
        .sub_path = "target/skip.zest",
        .data = "fn f(a: u32) bool { return a == a; }\n",
    });

    var findings = FindingList.init(gpa);
    defer findings.deinit();
    var walker: VetWalker = .{
        .gpa = gpa,
        .io = io,
        .config = Config.initDefault(),
        .findings = &findings,
        .seen = .init(gpa),
    };
    defer walker.deinit();

    try walker.vetPath(".", tmp.dir, ".");
    try std.testing.expect(!walker.any_io_or_parse_error);
    try std.testing.expectEqual(@as(usize, 1), findings.items.items.len);
    try std.testing.expectEqualStrings("bug.zest", findings.items.items[0].path);
    try std.testing.expectEqual(AnalyzerId.self_op, findings.items.items[0].analyzer);
}

test "regression #1: exitCode returns 0 for info-only findings and 1 for warnings or io/parse errors" {
    const gpa = std.testing.allocator;
    var empty = FindingList.init(gpa);
    defer empty.deinit();
    try std.testing.expectEqual(@as(u8, 0), exitCode(empty.items.items, false));
    try std.testing.expectEqual(@as(u8, 1), exitCode(empty.items.items, true));

    var info_only = FindingList.init(gpa);
    defer info_only.deinit();
    try info_only.append("src/pure.zig", 1, 1, .promote_to_zest, "can promote", "rename to .zest");
    try std.testing.expectEqual(@as(u8, 0), exitCode(info_only.items.items, false));
    try std.testing.expectEqual(@as(u8, 1), exitCode(info_only.items.items, true));

    var with_warn = FindingList.init(gpa);
    defer with_warn.deinit();
    try with_warn.append("src/pure.zig", 1, 1, .promote_to_zest, "can promote", "rename to .zest");
    try with_warn.append("src/bug.zest", 2, 3, .self_op, "self op", "fix");
    try std.testing.expectEqual(@as(u8, 1), exitCode(with_warn.items.items, false));
}

test "regression #2: promote_to_zest skips unsafe builtins, keywords, c_allocator, and anyopaque" {
    const cfg = Config.initDefault();

    try expectNoFinding("pub fn f(p: *u32) *u32 { return @addrSpaceCast(p); }\n", "a.zig", cfg, .promote_to_zest);
    try expectNoFinding("const S = struct { x: u32 };\npub fn f(p: *u32) *S { return @fieldParentPtr(\"x\", p); }\n", "a.zig", cfg, .promote_to_zest);
    try expectNoFinding("pub fn f() void { @setRuntimeSafety(false); }\n", "a.zig", cfg, .promote_to_zest);
    try expectNoFinding("pub fn f() void { @export(&g, .{ .name = \"g\" }); }\nfn g() callconv(.c) void {}\n", "a.zig", cfg, .promote_to_zest);
    try expectNoFinding("export fn foo() void {}\n", "a.zig", cfg, .promote_to_zest);
    try expectNoFinding("pub fn foo() linksection(\".text\") void {}\n", "a.zig", cfg, .promote_to_zest);
    try expectNoFinding("pub fn f(p: *volatile u32) u32 { return p.*; }\n", "a.zig", cfg, .promote_to_zest);
    try expectNoFinding("const std = @import(\"std\");\npub fn f() std.mem.Allocator { return std.heap.c_allocator; }\n", "a.zig", cfg, .promote_to_zest);
    try expectNoFinding("pub fn f(p: *anyopaque) *anyopaque { return p; }\n", "a.zig", cfg, .promote_to_zest);
}

test "regression #3: suspicious_defer handles try lock, lockUncancelable, close/release, and outer mutations" {
    const cfg = Config.initDefault();

    // Negatives: Zig 0.17 fallible and uncancelable lock idioms inside loops.
    try expectNoFinding(
        \\fn f(mu: *std.Io.Mutex, io: std.Io, items: []const u32) !void {
        \\    for (items) |_| {
        \\        try mu.lock(io);
        \\        defer mu.unlock(io);
        \\        work();
        \\    }
        \\}
        \\
    , "a.zest", cfg, .suspicious_defer);
    try expectNoFinding(
        \\fn f(mu: *std.Io.Mutex, io: std.Io, items: []const u32) void {
        \\    for (items) |_| {
        \\        mu.lockUncancelable(io);
        \\        defer mu.unlock(io);
        \\        work();
        \\    }
        \\}
        \\
    , "a.zest", cfg, .suspicious_defer);
    try expectNoFinding(
        \\fn f(rw: *std.Io.RwLock, io: std.Io, items: []const u32) void {
        \\    for (items) |_| {
        \\        rw.lockSharedUncancelable(io);
        \\        defer rw.unlockShared(io);
        \\        work();
        \\    }
        \\}
        \\
    , "a.zest", cfg, .suspicious_defer);

    // Negatives: loop-local file.close(io) and context-arg logging in errdefer.
    try expectNoFinding(
        \\fn f(dir: std.Io.Dir, io: std.Io, paths: []const []const u8) !void {
        \\    for (paths) |p| {
        \\        const file = try dir.openFile(io, p, .{});
        \\        errdefer file.close(io);
        \\        try step(file);
        \\        file.close(io);
        \\    }
        \\}
        \\
    , "a.zest", cfg, .suspicious_defer);
    try expectNoFinding(
        \\fn f(logger: *Logger, items: []const u32) !void {
        \\    for (items) |item| {
        \\        errdefer logger.warn("failed {}", .{item});
        \\        try step(item);
        \\    }
        \\}
        \\
    , "a.zest", cfg, .suspicious_defer);

    // Positives: outer close/release and direct outer variable mutation still fire.
    try expectSingleFinding(
        \\fn f(dir: std.Io.Dir, io: std.Io, items: []const u32) !void {
        \\    const file = try dir.openFile(io, "x", .{});
        \\    for (items) |_| {
        \\        defer file.close(io);
        \\        work();
        \\    }
        \\}
        \\
    , "a.zest", cfg, .suspicious_defer);
    try expectSingleFinding(
        \\fn f(items: []const u32) void {
        \\    var handle = Handle.acquire();
        \\    for (items) |_| {
        \\        defer handle.release();
        \\        work();
        \\    }
        \\}
        \\
    , "a.zest", cfg, .suspicious_defer);
    try expectSingleFinding(
        \\fn f(items: []const u32) !void {
        \\    var outer_flag = false;
        \\    for (items) |_| {
        \\        errdefer outer_flag = true;
        \\        try step();
        \\    }
        \\}
        \\
    , "a.zest", cfg, .suspicious_defer);
    try expectSingleFinding(
        \\fn f(outer: *State, items: []const u32) !void {
        \\    for (items) |_| {
        \\        errdefer outer.failed = true;
        \\        try step();
        \\    }
        \\}
        \\
    , "a.zest", cfg, .suspicious_defer);
}

test "regression #4: dead_errdefer handles var error unions, aliases, and enclosing labeled block breaks" {
    const cfg = Config.initDefault();

    // Negative: var annotated with explicit error union initialized to literal.
    try expectNoFinding(
        \\fn f(x: *Foo, bad: bool) anyerror!u32 {
        \\    var res: anyerror!u32 = 0;
        \\    errdefer x.deinit();
        \\    if (bad) res = error.Fail;
        \\    return res;
        \\}
        \\
    , "a.zest", cfg, .dead_errdefer);

    // Negative: var annotated with unknown type alias (could be an error union).
    try expectNoFinding(
        \\const Result = anyerror!u32;
        \\fn f(x: *Foo, bad: bool) Result {
        \\    var res: Result = 0;
        \\    errdefer x.deinit();
        \\    if (bad) res = error.Fail;
        \\    return res;
        \\}
        \\
    , "a.zest", cfg, .dead_errdefer);

    // Negative: const annotated with explicit error union type.
    try expectNoFinding(
        \\fn f(x: *Foo) anyerror!u32 {
        \\    const res: anyerror!u32 = 0;
        \\    errdefer x.deinit();
        \\    return res;
        \\}
        \\
    , "a.zest", cfg, .dead_errdefer);

    // Negative: break to an enclosing labeled block with error value.
    try expectNoFinding(
        \\fn f(x: *Foo, cond: bool, bad: bool) !u32 {
        \\    return blk: {
        \\        if (cond) {
        \\            errdefer x.deinit();
        \\            if (bad) break :blk error.Fail;
        \\        }
        \\        break :blk 1;
        \\    };
        \\}
        \\
    , "a.zest", cfg, .dead_errdefer);

    // Positive: var with known non-error-union scalar type still flags dead errdefer.
    try expectSingleFinding(
        \\fn f(x: *Foo) !u32 {
        \\    var res: u32 = 0;
        \\    errdefer x.deinit();
        \\    res += 1;
        \\    return res;
        \\}
        \\
    , "a.zest", cfg, .dead_errdefer);
}

test "regression #5: copy_lock allows returning function-local locks in any fn while flagging globals and derefs" {
    const cfg = Config.initDefault();

    // Negatives: returning function-local lock/arena in non-init* functions (RLS move).
    try expectNoFinding(
        \\fn makeArena(gpa: std.mem.Allocator) std.heap.ArenaAllocator {
        \\    var a = std.heap.ArenaAllocator.init(gpa);
        \\    return a;
        \\}
        \\fn createMutex() std.Thread.Mutex {
        \\    var m: std.Thread.Mutex = .{};
        \\    return m;
        \\}
        \\
    , "a.zest", cfg, .copy_lock);

    // Positives: returning a container-level global lock (even forward-declared) or dereferencing a lock pointer.
    try expectSingleFinding(
        \\var g_mu: std.Thread.Mutex = .{};
        \\fn getGlobal() std.Thread.Mutex {
        \\    return g_mu;
        \\}
        \\
    , "a.zest", cfg, .copy_lock);
    try expectSingleFinding(
        \\fn getForwardGlobal() std.Thread.Mutex {
        \\    return g_mu;
        \\}
        \\var g_mu: std.Thread.Mutex = .{};
        \\
    , "a.zest", cfg, .copy_lock);
    try expectSingleFinding(
        \\fn copyFromPtr(ptr: *std.Thread.Mutex) std.Thread.Mutex {
        \\    return ptr.*;
        \\}
        \\
    , "a.zest", cfg, .copy_lock);
}

test "regression #6: while and for else clauses are analyzed at enclosing loop depth" {
    var perf_cfg = Config.initDefault();
    perf_cfg.enableTier(.perf);

    try expectNoFinding(
        \\fn f(alloc: std.mem.Allocator) !void {
        \\    while (find()) |x| {
        \\        _ = x;
        \\    } else {
        \\        const buf = try alloc.alloc(u8, 16);
        \\        defer alloc.free(buf);
        \\    }
        \\}
        \\
    , "a.zest", perf_cfg, .loop_alloc);
    try expectNoFinding(
        \\fn f(alloc: std.mem.Allocator) !void {
        \\    var outer = try Box.init(alloc);
        \\    while (find()) |x| {
        \\        _ = x;
        \\    } else {
        \\        defer outer.deinit(alloc);
        \\    }
        \\}
        \\
    , "a.zest", perf_cfg, .suspicious_defer);
    try expectNoFinding(
        \\fn f(alloc: std.mem.Allocator, items: []const u32) !void {
        \\    for (items) |x| {
        \\        if (x == 0) break;
        \\    } else {
        \\        const buf = try alloc.alloc(u8, 16);
        \\        defer alloc.free(buf);
        \\    }
        \\}
        \\
    , "a.zest", perf_cfg, .loop_alloc);
}

test "regression #7: parseArgs handles -- separator and VetWalker handles unreadable paths gracefully" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    switch (try parseArgs(gpa, &.{ "--perf", "--", "--weird.zest", "-dash.zig" })) {
        .ok => |*opts_val| {
            var opts = opts_val.*;
            defer opts.deinit(gpa);
            try std.testing.expect(opts.config.isEnabled(.loop_alloc));
            try std.testing.expectEqual(@as(usize, 2), opts.paths.items.len);
            try std.testing.expectEqualStrings("--weird.zest", opts.paths.items[0]);
            try std.testing.expectEqualStrings("-dash.zig", opts.paths.items[1]);
        },
        else => return error.TestUnexpectedResult,
    }

    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();

    try tmp.dir.writeFile(io, .{
        .sub_path = "good.zest",
        .data = "fn f(a: u32) bool { return a == a; }\n",
    });
    try tmp.dir.writeFile(io, .{
        .sub_path = "locked.zest",
        .data = "fn g() void {}\n",
    });
    try tmp.dir.createDirPath(io, "locked_dir");

    if (@import("builtin").os.tag == .linux and std.os.linux.geteuid() != 0) {
        try tmp.dir.setFilePermissions(io, "locked.zest", .fromMode(0o000), .{});
        defer tmp.dir.setFilePermissions(io, "locked.zest", .fromMode(0o600), .{}) catch {};
        try tmp.dir.setFilePermissions(io, "locked_dir", .fromMode(0o000), .{});
        defer tmp.dir.setFilePermissions(io, "locked_dir", .fromMode(0o700), .{}) catch {};

        var findings = FindingList.init(gpa);
        defer findings.deinit();
        var walker: VetWalker = .{
            .gpa = gpa,
            .io = io,
            .config = Config.initDefault(),
            .findings = &findings,
            .seen = .init(gpa),
            .log_errors = false,
        };
        defer walker.deinit();

        // Direct unreadable file path AND recursive walk with unreadable subdir must not crash.
        try walker.vetPath("locked.zest", tmp.dir, "locked.zest");
        try std.testing.expect(walker.any_io_or_parse_error);

        walker.any_io_or_parse_error = false;
        try walker.vetPath(".", tmp.dir, ".");
        try std.testing.expect(walker.any_io_or_parse_error);
        try std.testing.expectEqual(@as(usize, 1), findings.items.items.len);
        try std.testing.expectEqualStrings("good.zest", findings.items.items[0].path);
    }
}

test "regression #8: loop_alloc requires allocator receiver/arg and writeFindingsJson escapes special chars" {
    var perf_cfg = Config.initDefault();
    perf_cfg.enableTier(.perf);

    // Negatives: non-allocator `.create` / `.allocPrint`.
    try expectNoFinding(
        \\fn f(n: usize) void {
        \\    for (0..n) |_| {
        \\        const c = Color.create(1, 2, 3);
        \\        _ = c;
        \\    }
        \\}
        \\
    , "a.zest", perf_cfg, .loop_alloc);
    try expectNoFinding(
        \\fn f(n: usize) void {
        \\    for (0..n) |_| {
        \\        const s = Formatter.allocPrint("hi", .{});
        \\        _ = s;
        \\    }
        \\}
        \\
    , "a.zest", perf_cfg, .loop_alloc);

    // Positives: real allocator `.create` and `std.fmt.allocPrint(alloc, ...)`.
    try expectSingleFinding(
        \\fn f(alloc: std.mem.Allocator, n: usize) !void {
        \\    for (0..n) |_| {
        \\        const p = try alloc.create(u32);
        \\        alloc.destroy(p);
        \\    }
        \\}
        \\
    , "a.zest", perf_cfg, .loop_alloc);
    try expectSingleFinding(
        \\fn f(alloc: std.mem.Allocator, n: usize) !void {
        \\    for (0..n) |i| {
        \\        const s = try std.fmt.allocPrint(alloc, "{d}", .{i});
        \\        alloc.free(s);
        \\    }
        \\}
        \\
    , "a.zest", perf_cfg, .loop_alloc);

    // JSON escaping round-trip with quotes, backslashes, newlines, tabs, and control chars.
    const gpa = std.testing.allocator;
    var list = FindingList.init(gpa);
    defer list.deinit();
    const tricky_path = "dir\\sub\"quote\nline.zest";
    const tricky_msg = "bad \"expr\" with \\slash\nand\ttab\x01\x1f";
    const tricky_hint = "use `\"ok\"` \\\\ avoid \r\n ctrl\x08";
    try list.append(tricky_path, 7, 9, .self_op, tricky_msg, tricky_hint);

    var buf: Io.Writer.Allocating = .init(gpa);
    defer buf.deinit();
    try writeFindingsJson(&buf.writer, list.items.items);

    const parsed = try std.json.parseFromSlice(std.json.Value, gpa, buf.written(), .{});
    defer parsed.deinit();
    try std.testing.expectEqual(@as(usize, 1), parsed.value.array.items.len);
    const obj = parsed.value.array.items[0].object;
    try std.testing.expectEqualStrings(tricky_path, obj.get("path").?.string);
    try std.testing.expectEqualStrings(tricky_msg, obj.get("message").?.string);
    try std.testing.expectEqualStrings(tricky_hint, obj.get("hint").?.string);
}
