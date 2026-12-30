//! `zest tool` — Extensible dispatcher for built-in Zest developer tools.
//!
//! Why: Provides Go-style `zest tool <name> [args...]` ergonomics for zero-dependency
//! inspection and profiling tools (`nm`, `objdump`, `pprof`) without requiring external
//! binutils, Go, Python, or Perl toolchains.
//!
//! How: Parses the subcommand via a pure `parseArgs` function against a static `tools`
//! registry table so CLI routing and help output are 100% unit-testable without I/O.

const std = @import("std");
const Io = std.Io;
const mem = std.mem;
const process = std.process;
const Allocator = mem.Allocator;

pub const pprof = @import("zest_pprof_tool.zig");
pub const bin = @import("zest_bin_tool.zig");

/// Descriptor for a registered `zest tool` subcommand.
pub const ToolSpec = struct {
    name: []const u8,
    summary: []const u8,
};

/// Registry of built-in developer tools available under `zest tool <name>`.
pub const tools = [_]ToolSpec{
    .{
        .name = "nm",
        .summary = "List symbols and sizes from ELF64, Mach-O 64, and PE/COFF binaries",
    },
    .{
        .name = "objdump",
        .summary = "Disassemble x86_64 and AArch64 functions from binaries",
    },
    .{
        .name = "pprof",
        .summary = "Inspect, diff, and visualize .pb / .pb.gz CPU and heap profiles",
    },
};

/// Parsed dispatch action for `zest tool`.
pub const ToolAction = union(enum) {
    list,
    help,
    nm: []const []const u8,
    objdump: []const []const u8,
    pprof: []const []const u8,
    unknown: []const u8,
};

/// Parses `zest tool` CLI arguments without side effects.
pub fn parseArgs(args: []const []const u8) ToolAction {
    if (args.len == 0) return .list;
    const sub = args[0];
    if (mem.eql(u8, sub, "-h") or mem.eql(u8, sub, "--help") or mem.eql(u8, sub, "help")) {
        return .help;
    }
    if (mem.eql(u8, sub, "nm")) {
        return .{ .nm = args[1..] };
    }
    if (mem.eql(u8, sub, "objdump")) {
        return .{ .objdump = args[1..] };
    }
    if (mem.eql(u8, sub, "pprof")) {
        return .{ .pprof = args[1..] };
    }
    return .{ .unknown = sub };
}

/// Writes the `zest tool` usage and registered tool catalog to `w`.
pub fn writeUsage(w: *Io.Writer) Io.Writer.Error!void {
    try w.writeAll(
        \\Usage: zest tool <name> [args...]
        \\
        \\Available tools:
        \\
    );
    for (tools) |t| {
        try w.print("  {s:<14} {s}\n", .{ t.name, t.summary });
    }
    try w.writeAll(
        \\
        \\Run 'zest tool <name> --help' for tool-specific options.
        \\
    );
}

/// Entrypoint invoked by `src/main.zig` for `zest tool [subcommand] [args...]`.
pub fn run(
    gpa: Allocator,
    arena: Allocator,
    io: Io,
    args: []const [:0]const u8,
    environ_map: *process.Environ.Map,
) !void {
    _ = environ_map;

    const plain_args = try arena.alloc([]const u8, args.len);
    for (args, 0..) |a, i| plain_args[i] = a;

    switch (parseArgs(plain_args)) {
        .list, .help => {
            var buf: [2048]u8 = undefined;
            var stdout = Io.File.stdout().writer(io, &buf);
            try writeUsage(&stdout.interface);
            try stdout.interface.flush();
        },
        .nm => |sub_args| {
            return bin.runNm(gpa, arena, io, sub_args);
        },
        .objdump => |sub_args| {
            return bin.runObjdump(gpa, arena, io, sub_args);
        },
        .pprof => |sub_args| {
            return pprof.run(gpa, arena, io, sub_args);
        },
        .unknown => |name| {
            std.process.fatal(
                "unknown tool '{s}'\nRun 'zest tool --help' to list available tools.",
                .{name},
            );
        },
    }
}

// ============================================================================
// Unit Tests
// ============================================================================

const testing = std.testing;

test "zest tool parseArgs routes list, help, nm, objdump, pprof, and unknown" {
    try testing.expectEqual(ToolAction.list, parseArgs(&.{}));
    try testing.expectEqual(ToolAction.help, parseArgs(&.{"-h"}));
    try testing.expectEqual(ToolAction.help, parseArgs(&.{"--help"}));
    try testing.expectEqual(ToolAction.help, parseArgs(&.{"help"}));

    const nm_action = parseArgs(&.{ "nm", "-sort=size", "app" });
    switch (nm_action) {
        .nm => |sub| {
            try testing.expectEqual(@as(usize, 2), sub.len);
            try testing.expectEqualStrings("-sort=size", sub[0]);
            try testing.expectEqualStrings("app", sub[1]);
        },
        else => return error.TestUnexpectedResult,
    }

    const objdump_action = parseArgs(&.{ "objdump", "-s=main", "app" });
    switch (objdump_action) {
        .objdump => |sub| {
            try testing.expectEqual(@as(usize, 2), sub.len);
            try testing.expectEqualStrings("-s=main", sub[0]);
            try testing.expectEqualStrings("app", sub[1]);
        },
        else => return error.TestUnexpectedResult,
    }

    const pprof_action = parseArgs(&.{ "pprof", "-top", "cpu.pb.gz" });
    switch (pprof_action) {
        .pprof => |sub| {
            try testing.expectEqual(@as(usize, 2), sub.len);
            try testing.expectEqualStrings("-top", sub[0]);
            try testing.expectEqualStrings("cpu.pb.gz", sub[1]);
        },
        else => return error.TestUnexpectedResult,
    }

    const unknown_action = parseArgs(&.{"nonexistent"});
    switch (unknown_action) {
        .unknown => |name| try testing.expectEqualStrings("nonexistent", name),
        else => return error.TestUnexpectedResult,
    }
}

test "zest tool writeUsage lists registered tools including nm, objdump, and pprof" {
    var aw: Io.Writer.Allocating = .init(testing.allocator);
    defer aw.deinit();

    try writeUsage(&aw.writer);
    const text = aw.written();
    try testing.expect(mem.indexOf(u8, text, "Usage: zest tool") != null);
    try testing.expect(mem.indexOf(u8, text, "nm") != null);
    try testing.expect(mem.indexOf(u8, text, "objdump") != null);
    try testing.expect(mem.indexOf(u8, text, "pprof") != null);
}
