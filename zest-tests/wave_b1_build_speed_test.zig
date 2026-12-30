//! Wave B1 regression tests for Target 1 (lazy `std/` AstGen & on-demand import loading):
//! 1. Non-`std` modules under `--zig-lib-dir` (`aro` / `translate-c` / `resinator` style)
//!    remain eagerly crawled so transitive sub-files can import named module dependencies.
//! 2. An out-of-module-root `@import("../...")` evaluated lazily inside `std/` reports
//!    `import of file outside module path` cleanly without corrupting `zcu.import_table`.
//! 3. Both `-fincremental --listen=-` and non-incremental `--listen=-` (`--watch` style)
//!    multi-update sessions preserve previously-loaded lazy `std/` files across updates.

const std = @import("std");
const Io = std.Io;
const fs = std.fs;
const testing = std.testing;

fn getZestBin(allocator: std.mem.Allocator) ![]u8 {
    // Allow callers to override via ZEST_TEST_BIN; otherwise default to the wave-b1 binary.
    if (std.c.getenv("ZEST_TEST_BIN")) |ptr| {
        return allocator.dupe(u8, std.mem.span(ptr));
    }
    return allocator.dupe(u8, "/home/phil/scratch/zest-bin/zest-wave-b1/bin/zest");
}

fn findRealStdDir(allocator: std.mem.Allocator, io: Io, zest_bin: []const u8) ![]u8 {
    const bin_dir = fs.path.dirname(zest_bin) orelse return error.MissingStdDir;
    const prefix = fs.path.dirname(bin_dir) orelse return error.MissingStdDir;
    const candidate = try fs.path.join(allocator, &.{ prefix, "lib", "zig", "std" });
    Io.Dir.cwd().access(io, candidate, .{}) catch {
        allocator.free(candidate);
        return error.MissingStdDir;
    };
    return candidate;
}

test "Target 1: non-std zig_lib module (aro-style) eagerly discovers subfile named-module imports" {
    const gpa = testing.allocator;
    const io = testing.io;

    const zest_bin = try getZestBin(gpa);
    defer gpa.free(zest_bin);
    const real_std = try findRealStdDir(gpa, io, zest_bin);
    defer gpa.free(real_std);

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const base = try tmp.dir.realPathFileAlloc(io, ".", gpa);
    defer gpa.free(base);

    // Construct a fake zig_lib dir with `std` symlinked to real std and a non-std
    // compiler tool under `zig_lib/compiler/mini_aro/` whose subfile imports a named dep.
    try tmp.dir.createDirPath(io, "zig_lib/compiler/mini_aro");
    try tmp.dir.createDirPath(io, "dep_pkg");
    try tmp.dir.createDirPath(io, "cache");
    try tmp.dir.symLink(io, real_std, "zig_lib/std", .{ .is_directory = true });

    try tmp.dir.writeFile(io, .{
        .sub_path = "dep_pkg/dep.zig",
        .data = "pub const magic: i32 = 4242;\n",
    });
    try tmp.dir.writeFile(io, .{
        .sub_path = "zig_lib/compiler/mini_aro/sub.zig",
        .data =
        \\const dep = @import("dep_mod");
        \\const builtin = @import("builtin");
        \\pub fn value() i32 {
        \\    _ = builtin.target;
        \\    return dep.magic;
        \\}
        \\
        ,
    });
    try tmp.dir.writeFile(io, .{
        .sub_path = "zig_lib/compiler/mini_aro/main.zig",
        .data =
        \\const sub = @import("sub.zig");
        \\export fn mini_aro_entry() i32 {
        \\    return sub.value();
        \\}
        \\
        ,
    });

    const zig_lib_path = try fs.path.join(gpa, &.{ base, "zig_lib" });
    defer gpa.free(zig_lib_path);
    const main_path = try fs.path.join(gpa, &.{ base, "zig_lib/compiler/mini_aro/main.zig" });
    defer gpa.free(main_path);
    const dep_path = try fs.path.join(gpa, &.{ base, "dep_pkg/dep.zig" });
    defer gpa.free(dep_path);
    const cache_path = try fs.path.join(gpa, &.{ base, "cache" });
    defer gpa.free(cache_path);
    const out_obj = try fs.path.join(gpa, &.{ base, "mini_aro.o" });
    defer gpa.free(out_obj);

    const m_root = try std.fmt.allocPrint(gpa, "-Mroot={s}", .{main_path});
    defer gpa.free(m_root);
    const m_dep = try std.fmt.allocPrint(gpa, "-Mdep_mod={s}", .{dep_path});
    defer gpa.free(m_dep);
    const emit_bin = try std.fmt.allocPrint(gpa, "-femit-bin={s}", .{out_obj});
    defer gpa.free(emit_bin);

    const res = try std.process.run(gpa, io, .{
        .argv = &.{
            zest_bin,       "build-obj",
            "-fno-llvm",    "-OReleaseFast",
            "--zig-lib-dir", zig_lib_path,
            "--cache-dir",  cache_path,
            "--dep",        "dep_mod",
            m_root,         m_dep,
            emit_bin,
        },
    });
    defer gpa.free(res.stdout);
    defer gpa.free(res.stderr);

    if (res.term != .exited or res.term.exited != 0) {
        std.debug.print("mini_aro build failed:\n{s}\n", .{res.stderr});
        return error.TestUnexpectedResult;
    }
    try tmp.dir.access(io, "mini_aro.o", .{});
}

test "Target 1: lazy std FileOutsideModuleRoot fails cleanly without corrupting import_table" {
    const gpa = testing.allocator;
    const io = testing.io;

    const zest_bin = try getZestBin(gpa);
    defer gpa.free(zest_bin);
    const real_std = try findRealStdDir(gpa, io, zest_bin);
    defer gpa.free(real_std);

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const base = try tmp.dir.realPathFileAlloc(io, ".", gpa);
    defer gpa.free(base);

    // Build a minimal overlay `zig_lib/std/` that symlinks real `std` files and injects
    // a synthetic lazy file `bad_escape.zig` attempting `@import("../outside.zig")`.
    try tmp.dir.createDirPath(io, "zig_lib/std");
    try tmp.dir.createDirPath(io, "cache");
    try tmp.dir.writeFile(io, .{
        .sub_path = "zig_lib/outside.zig",
        .data = "pub const x: i32 = 1;\n",
    });

    var real_std_dir = try Io.Dir.cwd().openDir(io, real_std, .{ .iterate = true });
    defer real_std_dir.close(io);
    var it = real_std_dir.iterate();
    while (try it.next(io)) |entry| {
        if (std.mem.eql(u8, entry.name, "std.zig")) continue;
        const target_path = try fs.path.join(gpa, &.{ real_std, entry.name });
        defer gpa.free(target_path);
        const link_path = try fs.path.join(gpa, &.{ "zig_lib/std", entry.name });
        defer gpa.free(link_path);
        try tmp.dir.symLink(io, target_path, link_path, .{ .is_directory = entry.kind == .directory });
    }

    const real_std_zig_path = try fs.path.join(gpa, &.{ real_std, "std.zig" });
    defer gpa.free(real_std_zig_path);
    const orig_std_zig = try Io.Dir.cwd().readFileAlloc(io, real_std_zig_path, gpa, .limited(2 * 1024 * 1024));
    defer gpa.free(orig_std_zig);
    const patched_std_zig = try std.fmt.allocPrint(gpa, "{s}\npub const bad_escape = @import(\"bad_escape.zig\");\n", .{orig_std_zig});
    defer gpa.free(patched_std_zig);
    try tmp.dir.writeFile(io, .{ .sub_path = "zig_lib/std/std.zig", .data = patched_std_zig });

    try tmp.dir.writeFile(io, .{
        .sub_path = "zig_lib/std/bad_escape.zig",
        .data =
        \\pub const escaped = @import("../outside.zig");
        \\pub const escaped2 = @import("../outside.zig");
        \\
        ,
    });
    try tmp.dir.writeFile(io, .{
        .sub_path = "trigger.zig",
        .data =
        \\const std = @import("std");
        \\export fn f() i32 {
        \\    return std.bad_escape.escaped.x + std.bad_escape.escaped2.x;
        \\}
        \\
        ,
    });

    const zig_lib_path = try fs.path.join(gpa, &.{ base, "zig_lib" });
    defer gpa.free(zig_lib_path);
    const cache_path = try fs.path.join(gpa, &.{ base, "cache" });
    defer gpa.free(cache_path);
    const trigger_path = try fs.path.join(gpa, &.{ base, "trigger.zig" });
    defer gpa.free(trigger_path);
    const out_obj = try fs.path.join(gpa, &.{ base, "trigger.o" });
    defer gpa.free(out_obj);
    const emit_bin = try std.fmt.allocPrint(gpa, "-femit-bin={s}", .{out_obj});
    defer gpa.free(emit_bin);

    const res = try std.process.run(gpa, io, .{
        .argv = &.{
            zest_bin,        "build-obj",
            "-fno-llvm",     "--zig-lib-dir",
            zig_lib_path,    "--cache-dir",
            cache_path,      emit_bin,
            trigger_path,
        },
    });
    defer gpa.free(res.stdout);
    defer gpa.free(res.stderr);

    // Must fail cleanly with exit code 1 (no signal/crash) and the expected diagnostic.
    try testing.expect(res.term == .exited);
    try testing.expectEqual(@as(u8, 1), res.term.exited);
    try testing.expect(std.mem.indexOf(u8, res.stderr, "import of file outside module path") != null);
}

fn runTwoUpdateListenSession(incremental: bool) !void {
    const gpa = testing.allocator;
    const io = testing.io;

    const zest_bin = try getZestBin(gpa);
    defer gpa.free(zest_bin);

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const base = try tmp.dir.realPathFileAlloc(io, ".", gpa);
    defer gpa.free(base);

    try tmp.dir.createDirPath(io, "cache");
    const src_v1 =
        \\const std = @import("std");
        \\export fn compute(a: u32) u32 {
        \\    return std.mem.bigToNative(u32, a);
        \\}
        \\
    ;
    try tmp.dir.writeFile(io, .{ .sub_path = "watch_mod.zig", .data = src_v1 });

    const src_path = try fs.path.join(gpa, &.{ base, "watch_mod.zig" });
    defer gpa.free(src_path);
    const cache_path = try fs.path.join(gpa, &.{ base, "cache" });
    defer gpa.free(cache_path);

    var argv: std.ArrayList([]const u8) = .empty;
    defer argv.deinit(gpa);
    try argv.appendSlice(gpa, &.{
        zest_bin,     "build-obj",
        "-fno-llvm",  "--cache-dir",
        cache_path,   "--listen=-",
    });
    if (incremental)
        try argv.append(gpa, "-fincremental")
    else
        try argv.append(gpa, "-fno-emit-bin");
    try argv.append(gpa, src_path);

    var child = try std.process.spawn(io, .{
        .argv = argv.items,
        .stdin = .pipe,
        .stdout = .pipe,
        .stderr = .pipe,
    });
    defer _ = child.kill(io);

    var stdin_buf: [64]u8 = undefined;
    var stdin_w = child.stdin.?.writer(io, &stdin_buf);
    var stdout_buf: [4096]u8 = undefined;
    var stdout_r = child.stdout.?.readerStreaming(io, &stdout_buf);

    // Update 1: send Client.Message.Tag.update (1, bytes_len=0) and wait for update completion.
    try stdin_w.interface.writeInt(u32, 1, .little);
    try stdin_w.interface.writeInt(u32, 0, .little);
    try stdin_w.interface.flush();

    try expectUpdateSuccess(&stdout_r.interface);

    // Modify source file to reference additional lazy `std/` modules (`std.math`) + bump mtime/size.
    const src_v2 =
        \\const std = @import("std");
        \\export fn compute(a: u32) u32 {
        \\    const b = std.mem.bigToNative(u32, a);
        \\    return std.math.rotl(u32, b, 3);
        \\}
        \\
    ;
    try tmp.dir.writeFile(io, .{ .sub_path = "watch_mod.zig", .data = src_v2 });

    // Update 2: send update again and verify emit_digest + empty error_bundle succeed
    // without dropping previously-loaded lazy `std/` files.
    try stdin_w.interface.writeInt(u32, 1, .little);
    try stdin_w.interface.writeInt(u32, 0, .little);
    try stdin_w.interface.flush();

    try expectUpdateSuccess(&stdout_r.interface);

    // Clean shutdown: send Client.Message.Tag.exit (0, bytes_len=0).
    try stdin_w.interface.writeInt(u32, 0, .little);
    try stdin_w.interface.writeInt(u32, 0, .little);
    try stdin_w.interface.flush();

    const term = try child.wait(io);
    try testing.expect(term == .exited and term.exited == 0);
}

/// Reads `std.zig.Server` frames for a single `.update` request until the trailing
/// `.error_bundle` terminator arrives, verifying that `.emit_digest` was emitted
/// and the error bundle is empty (`bytes_len == 8`, i.e. 0 error messages).
fn expectUpdateSuccess(reader: *Io.Reader) !void {
    var saw_emit_digest = false;
    while (true) {
        const tag = try reader.takeInt(u32, .little);
        const bytes_len = try reader.takeInt(u32, .little);
        try reader.discardAll(bytes_len);
        // Server.Message.Tag: zig_version=0, error_bundle=1, emit_digest=2
        if (tag == 2) {
            saw_emit_digest = true;
        } else if (tag == 1) {
            if (bytes_len != 8) return error.UnexpectedCompileError;
            if (!saw_emit_digest) return error.MissingEmitDigest;
            return;
        }
    }
}

test "Target 1: lazy std incremental (-fincremental --listen=-) 2-update session" {
    try runTwoUpdateListenSession(true);
}

test "Target 1: lazy std non-incremental --watch (--listen=-) 2-update session" {
    try runTwoUpdateListenSession(false);
}
