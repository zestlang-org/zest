const std = @import("std");
const Io = std.Io;
const mem = std.mem;
const fs = std.fs;
const process = std.process;
const Allocator = std.mem.Allocator;
const Color = std.zig.Color;
const fatal = std.process.fatal;

const usage_fmt =
    \\Usage: zest fmt [options] [file]...
    \\
    \\   Formats the input files and modifies them in-place.
    \\   Arguments can be files or directories, which are searched recursively.
    \\   When no file or directory arguments are given (and --stdin is not set),
    \\   formats the current directory (.) recursively while skipping VCS, cache,
    \\   build output, and hidden directories.
    \\
    \\Options:
    \\  -h, --help             Print this help and exit
    \\  --color [auto|off|on]  Enable or disable colored error messages
    \\  --stdin                Format code from stdin; output to stdout
    \\                         (defaults to Core Zest syntax unless --zig or --zon)
    \\  --check                List non-conforming files and exit with an error
    \\                         if the list is non-empty
    \\  --diff                 Print unified diff of formatting changes without
    \\                         modifying files; exit non-zero if any file differs
    \\  --ast-check            Run zest ast-check on every file
    \\  --exclude [file]       Exclude file or directory from formatting
    \\  --zest                 Treat all input files as Core Zest (.zest)
    \\  --zig                  Treat all input files as Zig (.zig)
    \\  --zon                  Treat all input files as ZON, regardless of extension
    \\  --complexity           Print a complexity report for each file as well as total
    \\
    \\
;

/// Explicit syntax mode override requested via CLI flags (`--zest`, `--zig`, `--zon`).
/// `.auto` infers syntax from the file extension (or defaults to `.zest` on `--stdin`).
pub const SyntaxMode = enum {
    auto,
    zest,
    zig,
    zon,
};

/// Input descriptor used to resolve `std.zig.Ast.ParseOptions` consistently across
/// `--stdin` and file formatting paths.
pub const FormatOptions = struct {
    syntax_mode: SyntaxMode = .auto,
    is_stdin: bool = false,
    file_path: []const u8 = "<stdin>",
};

const Fmt = struct {
    seen: SeenMap,
    any_error: bool,
    check_ast: bool,
    diff_mode: bool,
    syntax_mode: SyntaxMode,
    color: Color,
    gpa: Allocator,
    arena: Allocator,
    io: Io,
    out_buffer: std.Io.Writer.Allocating,
    stdout_writer: *Io.Writer,

    complexity: bool,
    total_tokens: u64,
    total_nodes: u64,

    const SeenMap = std.AutoHashMap(Io.File.INode, void);
};

/// Resolves `Ast.ParseOptions` for either `--stdin` or a filesystem path.
///
/// Why: Editors (Helix/Zed) pipe `.zest` buffers over `zest fmt --stdin` without a
/// filename. Defaulting `--stdin` to `.is_zest = true` (unless `--zig` or `--zon`
/// is explicitly passed) preserves contextual `interface { ... }` formatting.
pub fn resolveParseOptions(options: FormatOptions) std.zig.Ast.ParseOptions {
    return switch (options.syntax_mode) {
        .zon => .{ .mode = .zon, .is_zest = false },
        .zest => .{ .mode = .zig, .is_zest = true },
        .zig => .{ .mode = .zig, .is_zest = false },
        .auto => if (options.is_stdin)
            .{ .mode = .zig, .is_zest = true }
        else if (mem.endsWith(u8, options.file_path, ".zon"))
            .{ .mode = .zon, .is_zest = false }
        else
            .{ .mode = .zig, .is_zest = mem.endsWith(u8, options.file_path, ".zest") },
    };
}

/// Returns true for directory/file entries skipped during recursive traversal.
///
/// Why: 0-arg `zest fmt` walks `.`, so VCS metadata (`.git`), caches (`.zig-cache`,
/// `zig-cache`), build outputs (`zig-out`), and hidden directories must be skipped
/// unless explicitly passed on the command line.
pub fn shouldSkipDirEntry(name: []const u8) bool {
    return mem.startsWith(u8, name, ".") or
        mem.eql(u8, name, "zig-cache") or
        mem.eql(u8, name, "zig-out");
}

/// Parses and formats a single source buffer in memory using resolved syntax options.
/// Caller owns the returned slice allocated from `gpa`.
pub fn formatSourceAlloc(
    gpa: Allocator,
    source_code: [:0]const u8,
    options: FormatOptions,
) (Allocator.Error || error{ParseError})![]u8 {
    var tree = try std.zig.Ast.parse(gpa, source_code, resolveParseOptions(options));
    defer tree.deinit(gpa);
    if (tree.errors.len != 0) return error.ParseError;
    return tree.renderAlloc(gpa);
}

pub fn run(gpa: Allocator, arena: Allocator, io: Io, args: []const []const u8) !void {
    var color: Color = .auto;
    var stdin_flag = false;
    var check_flag = false;
    var diff_flag = false;
    var check_ast_flag = false;
    var syntax_mode: SyntaxMode = .auto;
    var complexity = false;

    var input_files = std.array_list.Managed([]const u8).init(gpa);
    defer input_files.deinit();

    var excluded_files = std.array_list.Managed([]const u8).init(gpa);
    defer excluded_files.deinit();

    {
        var i: usize = 0;
        while (i < args.len) : (i += 1) {
            const arg = args[i];
            if (mem.startsWith(u8, arg, "-")) {
                if (mem.eql(u8, arg, "-h") or mem.eql(u8, arg, "--help")) {
                    try Io.File.stdout().writeStreamingAll(io, usage_fmt);
                    return process.cleanExit(io);
                } else if (mem.eql(u8, arg, "--color")) {
                    if (i + 1 >= args.len) {
                        fatal("expected [auto|on|off] after --color", .{});
                    }
                    i += 1;
                    const next_arg = args[i];
                    color = std.meta.stringToEnum(Color, next_arg) orelse {
                        fatal("expected [auto|on|off] after --color, found {q}", .{next_arg});
                    };
                } else if (mem.eql(u8, arg, "--stdin")) {
                    stdin_flag = true;
                } else if (mem.eql(u8, arg, "--check")) {
                    check_flag = true;
                } else if (mem.eql(u8, arg, "--diff")) {
                    diff_flag = true;
                } else if (mem.eql(u8, arg, "--ast-check")) {
                    check_ast_flag = true;
                } else if (mem.eql(u8, arg, "--complexity")) {
                    complexity = true;
                } else if (mem.eql(u8, arg, "--exclude")) {
                    if (i + 1 >= args.len) {
                        fatal("expected parameter after --exclude", .{});
                    }
                    i += 1;
                    const next_arg = args[i];
                    try excluded_files.append(next_arg);
                } else if (mem.eql(u8, arg, "--zest")) {
                    if (syntax_mode != .auto and syntax_mode != .zest) {
                        fatal("cannot combine --zest with --{s}", .{@tagName(syntax_mode)});
                    }
                    syntax_mode = .zest;
                } else if (mem.eql(u8, arg, "--zig")) {
                    if (syntax_mode != .auto and syntax_mode != .zig) {
                        fatal("cannot combine --zig with --{s}", .{@tagName(syntax_mode)});
                    }
                    syntax_mode = .zig;
                } else if (mem.eql(u8, arg, "--zon")) {
                    if (syntax_mode != .auto and syntax_mode != .zon) {
                        fatal("cannot combine --zon with --{s}", .{@tagName(syntax_mode)});
                    }
                    syntax_mode = .zon;
                } else {
                    fatal("unrecognized parameter: {q}", .{arg});
                }
            } else {
                try input_files.append(arg);
            }
        }
    }

    if (stdin_flag) {
        if (input_files.items.len != 0) {
            fatal("cannot use --stdin with positional arguments", .{});
        }

        const stdin: Io.File = .stdin();
        var stdio_buffer: [1024]u8 = undefined;
        var file_reader: Io.File.Reader = stdin.reader(io, &stdio_buffer);
        const source_code = std.zig.readSourceFileToEndAlloc(gpa, &file_reader) catch |err| {
            fatal("unable to read stdin: {}", .{err});
        };
        defer gpa.free(source_code);

        const parse_opts = resolveParseOptions(.{
            .syntax_mode = syntax_mode,
            .is_stdin = true,
        });
        var tree = std.zig.Ast.parse(gpa, source_code, parse_opts) catch |err| {
            fatal("error parsing stdin: {}", .{err});
        };
        defer tree.deinit(gpa);

        if (check_ast_flag) {
            if (parse_opts.mode != .zon) {
                var zir = try std.zig.AstGen.generate(gpa, tree);
                defer zir.deinit(gpa);

                if (zir.hasCompileErrors()) {
                    var wip_errors: std.zig.ErrorBundle.Wip = try .init(gpa);
                    defer wip_errors.deinit();
                    try wip_errors.addZirErrorMessages(zir, tree, source_code, "<stdin>");
                    var error_bundle = try wip_errors.toOwnedBundle("");
                    defer error_bundle.deinit(gpa);
                    error_bundle.renderToStderr(io, .{}, color) catch {};
                    process.exit(2);
                }
            } else {
                const zoir = try std.zig.ZonGen.generate(gpa, tree, .{});
                defer zoir.deinit(gpa);

                if (zoir.hasCompileErrors()) {
                    var wip_errors: std.zig.ErrorBundle.Wip = try .init(gpa);
                    defer wip_errors.deinit();
                    try wip_errors.addZoirErrorMessages(zoir, tree, source_code, "<stdin>");
                    var error_bundle = try wip_errors.toOwnedBundle("");
                    defer error_bundle.deinit(gpa);
                    error_bundle.renderToStderr(io, .{}, color) catch {};
                    process.exit(2);
                }
            }
        } else if (tree.errors.len != 0) {
            std.zig.printAstErrorsToStderr(gpa, io, tree, "<stdin>", color) catch {};
            process.exit(2);
        }
        const formatted = try tree.renderAlloc(gpa);
        defer gpa.free(formatted);

        if (diff_flag) {
            var diff_buf: Io.Writer.Allocating = .init(gpa);
            defer diff_buf.deinit();
            const changed = try writeUnifiedDiff(gpa, &diff_buf.writer, "<stdin>", source_code, formatted);
            if (changed) {
                try Io.File.stdout().writeStreamingAll(io, diff_buf.written());
                process.exit(1);
            }
            return;
        }

        if (check_flag) {
            const code: u8 = @intFromBool(!mem.eql(u8, formatted, source_code));
            process.exit(code);
        }

        return Io.File.stdout().writeStreamingAll(io, formatted);
    }

    if (input_files.items.len == 0) {
        try input_files.append(".");
    }

    var stdout_buffer: [4096]u8 = undefined;
    var stdout_writer = Io.File.stdout().writer(io, &stdout_buffer);

    var fmt: Fmt = .{
        .gpa = gpa,
        .arena = arena,
        .io = io,
        .seen = .init(gpa),
        .any_error = false,
        .check_ast = check_ast_flag,
        .diff_mode = diff_flag,
        .syntax_mode = syntax_mode,
        .color = color,
        .out_buffer = .init(gpa),
        .stdout_writer = &stdout_writer.interface,
        .complexity = complexity,
        .total_tokens = 0,
        .total_nodes = 0,
    };
    defer fmt.seen.deinit();
    defer fmt.out_buffer.deinit();

    // Mark any excluded files/directories as already seen,
    // so that they are skipped later during actual processing
    for (excluded_files.items) |file_path| {
        const stat = Io.Dir.cwd().statFile(io, file_path, .{}) catch |err| switch (err) {
            error.FileNotFound => continue,
            // On Windows, statFile does not work for directories
            error.IsDir => dir: {
                var dir = try Io.Dir.cwd().openDir(io, file_path, .{});
                defer dir.close(io);
                break :dir try dir.stat(io);
            },
            else => |e| return e,
        };
        try fmt.seen.put(stat.inode, {});
    }

    for (input_files.items) |file_path| {
        try fmtPath(&fmt, file_path, check_flag, Io.Dir.cwd(), file_path);
    }

    if (complexity) {
        std.log.info("total: tokens={d} nodes={d}", .{ fmt.total_tokens, fmt.total_nodes });
    }

    try stdout_writer.flush();
    if (fmt.any_error) {
        process.exit(1);
    }
}

fn fmtPath(fmt: *Fmt, file_path: []const u8, check_mode: bool, dir: Io.Dir, sub_path: []const u8) !void {
    fmtPathFile(fmt, file_path, check_mode, dir, sub_path) catch |err| switch (err) {
        error.IsDir, error.AccessDenied => return fmtPathDir(fmt, file_path, check_mode, dir, sub_path),
        else => {
            std.log.err("formatting {q}: {t}", .{ file_path, err });
            fmt.any_error = true;
            return;
        },
    };
}

fn fmtPathDir(
    fmt: *Fmt,
    file_path: []const u8,
    check_mode: bool,
    parent_dir: Io.Dir,
    parent_sub_path: []const u8,
) !void {
    const io = fmt.io;

    var dir = try parent_dir.openDir(io, parent_sub_path, .{ .iterate = true });
    defer dir.close(io);

    const stat = try dir.stat(io);
    if (try fmt.seen.fetchPut(stat.inode, {})) |_| return;

    var dir_it = dir.iterate();
    while (try dir_it.next(io)) |entry| {
        const is_dir = entry.kind == .directory;

        if (shouldSkipDirEntry(entry.name)) continue;

        if (is_dir or entry.kind == .file and (mem.endsWith(u8, entry.name, ".zig") or mem.endsWith(u8, entry.name, ".zest") or mem.endsWith(u8, entry.name, ".zon"))) {
            const full_path = if (mem.eql(u8, file_path, "."))
                try fmt.gpa.dupe(u8, entry.name)
            else
                try fs.path.join(fmt.gpa, &[_][]const u8{ file_path, entry.name });
            defer fmt.gpa.free(full_path);

            if (is_dir) {
                try fmtPathDir(fmt, full_path, check_mode, dir, entry.name);
            } else {
                fmtPathFile(fmt, full_path, check_mode, dir, entry.name) catch |err| {
                    std.log.err("unable to format {q}: {t}", .{ full_path, err });
                    fmt.any_error = true;
                    return;
                };
            }
        }
    }
}

fn fmtPathFile(
    fmt: *Fmt,
    file_path: []const u8,
    check_mode: bool,
    dir: Io.Dir,
    sub_path: []const u8,
) !void {
    const io = fmt.io;

    const source_file = try dir.openFile(io, sub_path, .{});
    var file_closed = false;
    errdefer if (!file_closed) source_file.close(io);

    const stat = try source_file.stat(io);

    if (stat.kind == .directory)
        return error.IsDir;

    var read_buffer: [1024]u8 = undefined;
    var file_reader: Io.File.Reader = source_file.reader(io, &read_buffer);
    file_reader.size = stat.size;

    const gpa = fmt.gpa;
    const source_code = std.zig.readSourceFileToEndAlloc(gpa, &file_reader) catch |err| switch (err) {
        error.ReadFailed => return file_reader.err.?,
        else => |e| return e,
    };
    defer gpa.free(source_code);

    source_file.close(io);
    file_closed = true;

    // Add to set after no longer possible to get error.IsDir.
    if (try fmt.seen.fetchPut(stat.inode, {})) |_| return;

    const parse_opts = resolveParseOptions(.{
        .syntax_mode = fmt.syntax_mode,
        .is_stdin = false,
        .file_path = sub_path,
    });

    var tree = try std.zig.Ast.parse(gpa, source_code, parse_opts);
    defer tree.deinit(gpa);

    if (tree.errors.len != 0) {
        try std.zig.printAstErrorsToStderr(gpa, io, tree, file_path, fmt.color);
        fmt.any_error = true;
        return;
    }

    if (fmt.check_ast) {
        if (stat.size > std.zig.max_src_size)
            return error.FileTooBig;

        switch (parse_opts.mode) {
            .zig => {
                var zir = try std.zig.AstGen.generate(gpa, tree);
                defer zir.deinit(gpa);

                if (zir.hasCompileErrors()) {
                    var wip_errors: std.zig.ErrorBundle.Wip = try .init(gpa);
                    defer wip_errors.deinit();
                    try wip_errors.addZirErrorMessages(zir, tree, source_code, file_path);
                    var error_bundle = try wip_errors.toOwnedBundle("");
                    defer error_bundle.deinit(gpa);
                    try error_bundle.renderToStderr(io, .{}, fmt.color);
                    fmt.any_error = true;
                }
            },
            .zon => {
                var zoir = try std.zig.ZonGen.generate(gpa, tree, .{});
                defer zoir.deinit(gpa);

                if (zoir.hasCompileErrors()) {
                    var wip_errors: std.zig.ErrorBundle.Wip = try .init(gpa);
                    defer wip_errors.deinit();
                    try wip_errors.addZoirErrorMessages(zoir, tree, source_code, file_path);
                    var error_bundle = try wip_errors.toOwnedBundle("");
                    defer error_bundle.deinit(gpa);
                    try error_bundle.renderToStderr(io, .{}, fmt.color);
                    fmt.any_error = true;
                }
            },
        }
    }

    if (fmt.complexity) {
        std.log.info("{s}: tokens={d} nodes={d}", .{ file_path, tree.tokens.len, tree.nodes.len });
        fmt.total_tokens += tree.tokens.len;
        fmt.total_nodes += tree.nodes.len;
    }

    // As a heuristic, we make enough capacity for the same as the input source.
    fmt.out_buffer.clearRetainingCapacity();
    try fmt.out_buffer.ensureTotalCapacity(source_code.len);

    tree.render(gpa, &fmt.out_buffer.writer, .{}) catch |err| switch (err) {
        error.WriteFailed, error.OutOfMemory => return error.OutOfMemory,
    };
    if (mem.eql(u8, fmt.out_buffer.written(), source_code))
        return;

    if (fmt.diff_mode) {
        _ = try writeUnifiedDiff(gpa, fmt.stdout_writer, file_path, source_code, fmt.out_buffer.written());
        fmt.any_error = true;
    } else if (check_mode) {
        try fmt.stdout_writer.print("{s}\n", .{file_path});
        fmt.any_error = true;
    } else {
        var af = try dir.createFileAtomic(io, sub_path, .{ .permissions = stat.permissions, .replace = true });
        defer af.deinit(io);

        try af.file.writeStreamingAll(io, fmt.out_buffer.written());
        try af.replace(io);
        try fmt.stdout_writer.print("{s}\n", .{file_path});
    }
}

/// Edit operation produced by the line diff engine.
const DiffOp = enum(u8) {
    equal,
    delete,
    insert,
};

/// One line in the diff script referencing either `original` (`.equal` / `.delete`)
/// or `formatted` (`.insert`), retaining its trailing `\n` when present so EOF
/// newline differences compare unequal automatically.
const DiffEdit = struct {
    op: DiffOp,
    old_idx: u32,
    new_idx: u32,
};

/// Splits `text` into contiguous line slices that retain their trailing `\n` byte.
/// Retaining `\n` makes missing-EOF-newline changes show up naturally as a modified
/// final line with standard `\ No newline at end of file` annotations.
fn splitLinesKeepNewline(gpa: Allocator, text: []const u8) Allocator.Error![][]const u8 {
    var lines: std.ArrayList([]const u8) = .empty;
    errdefer lines.deinit(gpa);

    var start: usize = 0;
    while (start < text.len) {
        if (mem.indexOfScalarPos(u8, text, start, '\n')) |nl| {
            try lines.append(gpa, text[start .. nl + 1]);
            start = nl + 1;
        } else {
            try lines.append(gpa, text[start..]);
            break;
        }
    }
    return lines.toOwnedSlice(gpa);
}

/// Computes a shortest edit script between `a` and `b` using Myers' O(ND) algorithm
/// capped at `max_d` edit steps to guarantee bounded time and memory on huge files.
/// Falls back to a delete-then-insert block over the remaining slice if `max_d` is exceeded.
fn computeMyersEdits(
    gpa: Allocator,
    a: []const []const u8,
    b: []const []const u8,
    base_a: u32,
    base_b: u32,
    out: *std.ArrayList(DiffEdit),
) Allocator.Error!void {
    const n: usize = a.len;
    const m: usize = b.len;

    if (n == 0 and m == 0) return;
    if (n == 0) {
        for (0..m) |j| {
            try out.append(gpa, .{ .op = .insert, .old_idx = base_a, .new_idx = base_b + @as(u32, @intCast(j)) });
        }
        return;
    }
    if (m == 0) {
        for (0..n) |i| {
            try out.append(gpa, .{ .op = .delete, .old_idx = base_a + @as(u32, @intCast(i)), .new_idx = base_b });
        }
        return;
    }

    const max_d: usize = @min(n + m, 1024);
    const v_len = 2 * max_d + 1;
    const offset: isize = @intCast(max_d);

    const v = try gpa.alloc(i32, v_len);
    defer gpa.free(v);
    @memset(v, 0);

    // Compact flat trace: step `d` stores `2*d + 1` entries (`k = -d .. +d`) starting
    // at `d * d`, avoiding per-step heap allocations.
    var trace: std.ArrayList(i32) = .empty;
    defer trace.deinit(gpa);

    var found_d: ?usize = null;

    outer: for (0..max_d + 1) |d| {
        const d_i: isize = @intCast(d);
        var k: isize = -d_i;
        while (k <= d_i) : (k += 2) {
            const idx: usize = @intCast(offset + k);
            var x: usize = if (d == 0)
                0
            else if (k == -d_i or (k != d_i and v[idx - 1] < v[idx + 1]))
                @intCast(v[idx + 1])
            else
                @intCast(v[idx - 1] + 1);
            var y: usize = @intCast(@as(isize, @intCast(x)) - k);

            while (x < n and y < m and mem.eql(u8, a[x], b[y])) {
                x += 1;
                y += 1;
            }
            v[idx] = @intCast(x);

            if (x >= n and y >= m) {
                found_d = d;
                break :outer;
            }
        }
        const lo: usize = @intCast(offset - d_i);
        const hi: usize = @intCast(offset + d_i + 1);
        try trace.appendSlice(gpa, v[lo..hi]);
    }

    const final_d = found_d orelse {
        // Fallback for giant edit distances (> 1024 lines): still emits a valid diff.
        for (0..n) |i| {
            try out.append(gpa, .{ .op = .delete, .old_idx = base_a + @as(u32, @intCast(i)), .new_idx = base_b });
        }
        for (0..m) |j| {
            try out.append(gpa, .{ .op = .insert, .old_idx = base_a + @as(u32, @intCast(n)), .new_idx = base_b + @as(u32, @intCast(j)) });
        }
        return;
    };

    var rev: std.ArrayList(DiffEdit) = .empty;
    defer rev.deinit(gpa);

    var x: usize = n;
    var y: usize = m;
    var d: usize = final_d;
    while (d > 0) : (d -= 1) {
        const prev_d: usize = d - 1;
        const prev_d_i: isize = @intCast(prev_d);
        const prev_start: usize = prev_d * prev_d;
        const prev_v = trace.items[prev_start .. prev_start + 2 * prev_d + 1];

        const k: isize = @as(isize, @intCast(x)) - @as(isize, @intCast(y));
        const d_i: isize = @intCast(d);

        const prev_k: isize = if (k == -d_i)
            k + 1
        else if (k == d_i)
            k - 1
        else blk: {
            const left = prev_v[@intCast(prev_d_i + k - 1)];
            const right = prev_v[@intCast(prev_d_i + k + 1)];
            break :blk if (left < right) k + 1 else k - 1;
        };

        const prev_x: usize = @intCast(prev_v[@intCast(prev_d_i + prev_k)]);
        const prev_y: usize = @intCast(@as(isize, @intCast(prev_x)) - prev_k);

        while (x > prev_x and y > prev_y) {
            x -= 1;
            y -= 1;
            try rev.append(gpa, .{
                .op = .equal,
                .old_idx = base_a + @as(u32, @intCast(x)),
                .new_idx = base_b + @as(u32, @intCast(y)),
            });
        }

        if (x == prev_x) {
            y -= 1;
            try rev.append(gpa, .{
                .op = .insert,
                .old_idx = base_a + @as(u32, @intCast(x)),
                .new_idx = base_b + @as(u32, @intCast(y)),
            });
        } else {
            x -= 1;
            try rev.append(gpa, .{
                .op = .delete,
                .old_idx = base_a + @as(u32, @intCast(x)),
                .new_idx = base_b + @as(u32, @intCast(y)),
            });
        }
    }

    while (x > 0 and y > 0) {
        x -= 1;
        y -= 1;
        try rev.append(gpa, .{
            .op = .equal,
            .old_idx = base_a + @as(u32, @intCast(x)),
            .new_idx = base_b + @as(u32, @intCast(y)),
        });
    }

    var idx = rev.items.len;
    while (idx > 0) {
        idx -= 1;
        try out.append(gpa, rev.items[idx]);
    }
}

fn writeDiffLine(writer: *Io.Writer, prefix: u8, raw_line: []const u8) Io.Writer.Error!void {
    const has_nl = raw_line.len > 0 and raw_line[raw_line.len - 1] == '\n';
    const body = if (has_nl) raw_line[0 .. raw_line.len - 1] else raw_line;
    try writer.writeByte(prefix);
    try writer.writeAll(body);
    try writer.writeByte('\n');
    if (!has_nl) {
        try writer.writeAll("\\ No newline at end of file\n");
    }
}

/// Writes a standard unified diff (`--- a/<path>`, `+++ b/<path>`, `@@ -L,N +L,M @@`
/// with 3 lines of context) to `writer` when `original` and `formatted` differ.
///
/// Returns `true` if a diff was emitted, or `false` if inputs are byte-identical.
///
/// How: trims common prefix/suffix lines in O(N) first so typical formatting changes
/// only run Myers O(ND) over the minimal changed interior, then groups edits into
/// unified hunks merging adjacent change spans separated by `<= 6` equal lines.
pub fn writeUnifiedDiff(
    gpa: Allocator,
    writer: *Io.Writer,
    file_path: []const u8,
    original: []const u8,
    formatted: []const u8,
) (Allocator.Error || Io.Writer.Error)!bool {
    if (mem.eql(u8, original, formatted)) return false;

    const old_lines = try splitLinesKeepNewline(gpa, original);
    defer gpa.free(old_lines);
    const new_lines = try splitLinesKeepNewline(gpa, formatted);
    defer gpa.free(new_lines);

    var prefix: usize = 0;
    while (prefix < old_lines.len and prefix < new_lines.len and mem.eql(u8, old_lines[prefix], new_lines[prefix])) {
        prefix += 1;
    }

    var old_end: usize = old_lines.len;
    var new_end: usize = new_lines.len;
    while (old_end > prefix and new_end > prefix and mem.eql(u8, old_lines[old_end - 1], new_lines[new_end - 1])) {
        old_end -= 1;
        new_end -= 1;
    }

    var edits: std.ArrayList(DiffEdit) = .empty;
    defer edits.deinit(gpa);
    try edits.ensureTotalCapacity(gpa, old_lines.len + new_lines.len - prefix);

    for (0..prefix) |i| {
        const idx: u32 = @intCast(i);
        try edits.append(gpa, .{ .op = .equal, .old_idx = idx, .new_idx = idx });
    }

    try computeMyersEdits(
        gpa,
        old_lines[prefix..old_end],
        new_lines[prefix..new_end],
        @intCast(prefix),
        @intCast(prefix),
        &edits,
    );

    var suf_old = old_end;
    var suf_new = new_end;
    while (suf_old < old_lines.len and suf_new < new_lines.len) : ({
        suf_old += 1;
        suf_new += 1;
    }) {
        try edits.append(gpa, .{
            .op = .equal,
            .old_idx = @intCast(suf_old),
            .new_idx = @intCast(suf_new),
        });
    }

    try writer.print("--- a/{s}\n+++ b/{s}\n", .{ file_path, file_path });

    const context_lines: usize = 3;
    const items = edits.items;
    var pos: usize = 0;

    while (pos < items.len) {
        // Advance to next non-equal edit.
        while (pos < items.len and items[pos].op == .equal) : (pos += 1) {}
        if (pos >= items.len) break;

        const hunk_start = pos - @min(pos, context_lines);
        var hunk_end = pos;

        // Extend hunk across edits separated by <= 2 * context_lines unchanged lines.
        while (hunk_end < items.len) {
            while (hunk_end < items.len and items[hunk_end].op != .equal) : (hunk_end += 1) {}
            const eq_start = hunk_end;
            while (hunk_end < items.len and items[hunk_end].op == .equal) : (hunk_end += 1) {}
            const eq_count = hunk_end - eq_start;

            if (hunk_end >= items.len or eq_count > 2 * context_lines) {
                hunk_end = eq_start + @min(eq_count, context_lines);
                break;
            }
        }

        var old_count: usize = 0;
        var new_count: usize = 0;
        for (items[hunk_start..hunk_end]) |e| {
            switch (e.op) {
                .equal => {
                    old_count += 1;
                    new_count += 1;
                },
                .delete => old_count += 1,
                .insert => new_count += 1,
            }
        }

        const first = items[hunk_start];
        const old_start: usize = if (old_count == 0) first.old_idx else first.old_idx + 1;
        const new_start: usize = if (new_count == 0) first.new_idx else first.new_idx + 1;

        try writer.print("@@ -{d},{d} +{d},{d} @@\n", .{ old_start, old_count, new_start, new_count });

        for (items[hunk_start..hunk_end]) |e| {
            switch (e.op) {
                .equal => try writeDiffLine(writer, ' ', old_lines[e.old_idx]),
                .delete => try writeDiffLine(writer, '-', old_lines[e.old_idx]),
                .insert => try writeDiffLine(writer, '+', new_lines[e.new_idx]),
            }
        }

        pos = hunk_end;
    }

    return true;
}

/// Provided for debugging/testing purposes; unused by the compiler.
pub fn main(init: process.Init) !void {
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    return run(init.gpa, init.arena.allocator(), init.io, args[1..]);
}

test "resolveParseOptions defaults --stdin to is_zest unless --zig or --zon is passed" {
    const stdin_default = resolveParseOptions(.{ .is_stdin = true, .syntax_mode = .auto });
    try std.testing.expectEqual(std.zig.Ast.Mode.zig, stdin_default.mode);
    try std.testing.expect(stdin_default.is_zest);

    const stdin_zest = resolveParseOptions(.{ .is_stdin = true, .syntax_mode = .zest });
    try std.testing.expectEqual(std.zig.Ast.Mode.zig, stdin_zest.mode);
    try std.testing.expect(stdin_zest.is_zest);

    const stdin_zig = resolveParseOptions(.{ .is_stdin = true, .syntax_mode = .zig });
    try std.testing.expectEqual(std.zig.Ast.Mode.zig, stdin_zig.mode);
    try std.testing.expect(!stdin_zig.is_zest);

    const stdin_zon = resolveParseOptions(.{ .is_stdin = true, .syntax_mode = .zon });
    try std.testing.expectEqual(std.zig.Ast.Mode.zon, stdin_zon.mode);
    try std.testing.expect(!stdin_zon.is_zest);

    const file_zest = resolveParseOptions(.{ .is_stdin = false, .file_path = "src/foo.zest" });
    try std.testing.expectEqual(std.zig.Ast.Mode.zig, file_zest.mode);
    try std.testing.expect(file_zest.is_zest);

    const file_zig = resolveParseOptions(.{ .is_stdin = false, .file_path = "src/foo.zig" });
    try std.testing.expectEqual(std.zig.Ast.Mode.zig, file_zig.mode);
    try std.testing.expect(!file_zig.is_zest);

    const file_zon = resolveParseOptions(.{ .is_stdin = false, .file_path = "build.zig.zon" });
    try std.testing.expectEqual(std.zig.Ast.Mode.zon, file_zon.mode);
    try std.testing.expect(!file_zon.is_zest);

    const file_forced_zest = resolveParseOptions(.{ .is_stdin = false, .file_path = "src/foo.zig", .syntax_mode = .zest });
    try std.testing.expect(file_forced_zest.is_zest);
}

test "formatSourceAlloc formats Core Zest interface syntax via --stdin default" {
    const gpa = std.testing.allocator;
    const raw: [:0]const u8 =
        \\pub const Reader = interface {
        \\fn read(self: *Self, buf: []u8) !usize;
        \\};
        \\
    ;
    const formatted = try formatSourceAlloc(gpa, raw, .{ .is_stdin = true });
    defer gpa.free(formatted);

    const expected =
        \\pub const Reader = interface {
        \\    fn read(self: *Self, buf: []u8) !usize;
        \\};
        \\
    ;
    try std.testing.expectEqualStrings(expected, formatted);

    // Explicit --zig mode treats `interface` as a regular identifier, not a Zest keyword block.
    try std.testing.expectError(error.ParseError, formatSourceAlloc(gpa, raw, .{
        .is_stdin = true,
        .syntax_mode = .zig,
    }));
}

test "shouldSkipDirEntry skips vcs, cache, build output, and hidden directories" {
    try std.testing.expect(shouldSkipDirEntry(".git"));
    try std.testing.expect(shouldSkipDirEntry(".zig-cache"));
    try std.testing.expect(shouldSkipDirEntry(".hidden"));
    try std.testing.expect(shouldSkipDirEntry("zig-cache"));
    try std.testing.expect(shouldSkipDirEntry("zig-out"));

    try std.testing.expect(!shouldSkipDirEntry("src"));
    try std.testing.expect(!shouldSkipDirEntry("lib"));
    try std.testing.expect(!shouldSkipDirEntry("zig-custom"));
}

test "writeUnifiedDiff emits nothing for clean input and standard unified diff for changes" {
    const gpa = std.testing.allocator;
    var buf: Io.Writer.Allocating = .init(gpa);
    defer buf.deinit();

    // Clean input produces zero bytes and returns false.
    const clean = "const x = 1;\n";
    const changed_clean = try writeUnifiedDiff(gpa, &buf.writer, "src/a.zest", clean, clean);
    try std.testing.expect(!changed_clean);
    try std.testing.expectEqual(@as(usize, 0), buf.written().len);

    // Dirty single-hunk input with 3 lines of context.
    buf.clearRetainingCapacity();
    const orig =
        \\const l1 = 1;
        \\const l2 = 2;
        \\const l3 = 3;
        \\const l4 = 4;
        \\const l5=5;
        \\const l6 = 6;
        \\const l7 = 7;
        \\const l8 = 8;
        \\const l9 = 9;
        \\
    ;
    const fmt_out =
        \\const l1 = 1;
        \\const l2 = 2;
        \\const l3 = 3;
        \\const l4 = 4;
        \\const l5 = 5;
        \\const l6 = 6;
        \\const l7 = 7;
        \\const l8 = 8;
        \\const l9 = 9;
        \\
    ;
    const changed_dirty = try writeUnifiedDiff(gpa, &buf.writer, "src/a.zest", orig, fmt_out);
    try std.testing.expect(changed_dirty);
    const expected_single =
        \\--- a/src/a.zest
        \\+++ b/src/a.zest
        \\@@ -2,7 +2,7 @@
        \\ const l2 = 2;
        \\ const l3 = 3;
        \\ const l4 = 4;
        \\-const l5=5;
        \\+const l5 = 5;
        \\ const l6 = 6;
        \\ const l7 = 7;
        \\ const l8 = 8;
        \\
    ;
    try std.testing.expectEqualStrings(expected_single, buf.written());
}

test "writeUnifiedDiff emits multiple hunks and handles EOF newline differences" {
    const gpa = std.testing.allocator;
    var buf: Io.Writer.Allocating = .init(gpa);
    defer buf.deinit();

    // Multi-hunk (> 6 unchanged lines between edits).
    const orig_multi =
        \\const a=1;
        \\const k1 = 1;
        \\const k2 = 2;
        \\const k3 = 3;
        \\const k4 = 4;
        \\const k5 = 5;
        \\const k6 = 6;
        \\const k7 = 7;
        \\const k8 = 8;
        \\const b=2;
        \\
    ;
    const fmt_multi =
        \\const a = 1;
        \\const k1 = 1;
        \\const k2 = 2;
        \\const k3 = 3;
        \\const k4 = 4;
        \\const k5 = 5;
        \\const k6 = 6;
        \\const k7 = 7;
        \\const k8 = 8;
        \\const b = 2;
        \\
    ;
    try std.testing.expect(try writeUnifiedDiff(gpa, &buf.writer, "m.zest", orig_multi, fmt_multi));
    const expected_multi =
        \\--- a/m.zest
        \\+++ b/m.zest
        \\@@ -1,4 +1,4 @@
        \\-const a=1;
        \\+const a = 1;
        \\ const k1 = 1;
        \\ const k2 = 2;
        \\ const k3 = 3;
        \\@@ -7,4 +7,4 @@
        \\ const k6 = 6;
        \\ const k7 = 7;
        \\ const k8 = 8;
        \\-const b=2;
        \\+const b = 2;
        \\
    ;
    try std.testing.expectEqualStrings(expected_multi, buf.written());

    // Missing EOF newline added by formatter.
    buf.clearRetainingCapacity();
    const no_nl = "const a = 1;\nconst b = 2;";
    const with_nl = "const a = 1;\nconst b = 2;\n";
    try std.testing.expect(try writeUnifiedDiff(gpa, &buf.writer, "eof.zest", no_nl, with_nl));
    const expected_eof =
        \\--- a/eof.zest
        \\+++ b/eof.zest
        \\@@ -1,2 +1,2 @@
        \\ const a = 1;
        \\-const b = 2;
        \\\ No newline at end of file
        \\+const b = 2;
        \\
    ;
    try std.testing.expectEqualStrings(expected_eof, buf.written());
}

test "writeUnifiedDiff handles insertions, deletions, empty files, and adjacent hunk merging" {
    const gpa = std.testing.allocator;
    var buf: Io.Writer.Allocating = .init(gpa);
    defer buf.deinit();

    // Empty to non-empty.
    try std.testing.expect(try writeUnifiedDiff(gpa, &buf.writer, "new.zest", "", "const x = 1;\n"));
    try std.testing.expectEqualStrings(
        "--- a/new.zest\n+++ b/new.zest\n@@ -0,0 +1,1 @@\n+const x = 1;\n",
        buf.written(),
    );

    // Non-empty to empty.
    buf.clearRetainingCapacity();
    try std.testing.expect(try writeUnifiedDiff(gpa, &buf.writer, "del.zest", "const x = 1;\n", ""));
    try std.testing.expectEqualStrings(
        "--- a/del.zest\n+++ b/del.zest\n@@ -1,1 +0,0 @@\n-const x = 1;\n",
        buf.written(),
    );

    // Two changes separated by 4 unchanged lines (<= 6) merge into a single hunk.
    buf.clearRetainingCapacity();
    const orig_merge = "a\nk1\nk2\nk3\nk4\nb\n";
    const fmt_merge = "A\nk1\nk2\nk3\nk4\nB\n";
    try std.testing.expect(try writeUnifiedDiff(gpa, &buf.writer, "merge.zest", orig_merge, fmt_merge));
    try std.testing.expectEqualStrings(
        "--- a/merge.zest\n+++ b/merge.zest\n@@ -1,6 +1,6 @@\n-a\n+A\n k1\n k2\n k3\n k4\n-b\n+B\n",
        buf.written(),
    );
}

test "fmtPath skips default ignored dirs on walk, formats explicit hidden dirs, and leaves disk intact under --diff" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();

    const dirty_src = "pub fn main() void {\nconst x=1;\n_ = x;\n}\n";
    try tmp.dir.writeFile(io, .{ .sub_path = "ok.zest", .data = dirty_src });
    try tmp.dir.createDirPath(io, ".git");
    try tmp.dir.writeFile(io, .{ .sub_path = ".git/ignored.zest", .data = dirty_src });
    try tmp.dir.createDirPath(io, "zig-cache");
    try tmp.dir.writeFile(io, .{ .sub_path = "zig-cache/ignored.zest", .data = dirty_src });
    try tmp.dir.createDirPath(io, "zig-out");
    try tmp.dir.writeFile(io, .{ .sub_path = "zig-out/ignored.zest", .data = dirty_src });
    try tmp.dir.createDirPath(io, ".hidden");
    try tmp.dir.writeFile(io, .{ .sub_path = ".hidden/explicit.zest", .data = dirty_src });

    var out: Io.Writer.Allocating = .init(gpa);
    defer out.deinit();

    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();

    var fmt: Fmt = .{
        .gpa = gpa,
        .arena = arena_state.allocator(),
        .io = io,
        .seen = .init(gpa),
        .any_error = false,
        .check_ast = false,
        .diff_mode = true,
        .syntax_mode = .auto,
        .color = .off,
        .out_buffer = .init(gpa),
        .stdout_writer = &out.writer,
        .complexity = false,
        .total_tokens = 0,
        .total_nodes = 0,
    };
    defer fmt.seen.deinit();
    defer fmt.out_buffer.deinit();

    // 1. Recursive walk of `.` sees ok.zest only, skips .git/zig-cache/zig-out/.hidden, and does NOT modify disk.
    try fmtPath(&fmt, ".", false, tmp.dir, ".");
    try std.testing.expect(fmt.any_error);
    try std.testing.expect(mem.indexOf(u8, out.written(), "--- a/ok.zest\n") != null);
    try std.testing.expect(mem.indexOf(u8, out.written(), "ignored.zest") == null);
    try std.testing.expect(mem.indexOf(u8, out.written(), "explicit.zest") == null);

    const disk_after_diff = try tmp.dir.readFileAlloc(io, "ok.zest", gpa, .limited(4096));
    defer gpa.free(disk_after_diff);
    try std.testing.expectEqualStrings(dirty_src, disk_after_diff);

    // 2. Explicitly passing `.hidden` formats its contents even though it starts with `.`.
    out.clearRetainingCapacity();
    fmt.any_error = false;
    try fmtPath(&fmt, ".hidden", false, tmp.dir, ".hidden");
    try std.testing.expect(fmt.any_error);
    try std.testing.expect(mem.indexOf(u8, out.written(), "--- a/.hidden/explicit.zest\n") != null);
}
