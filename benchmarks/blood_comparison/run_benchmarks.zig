//! Pure Zest/Zig 0.17.1 Benchmark Orchestrator — Zero Python Dependency.
//!
//! Measures clean build speeds (median of 3, fresh cache / `--no-cache`) and
//! execution times across:
//!   1. Zest 8-Kernel CPU Suite (8/8 bit-exact 64-bit checksum parity)
//!   2. Blood's 4 CLBG Benchmarks (nbody 50M, spectralnorm N=5500,
//!      fannkuchredux N=12, binarytrees N=21)
//!
//! Compares Zest 0.4 (Safe `-fzest -OReleaseSafe` & Raw/Fast `-OReleaseFast`),
//! Blood 0.1.0 (Safe `Vec<T>` & Raw `@unsafe`), GCC 15.2 `-O3`, and
//! Rust 1.99 `-O3` (Safe & Raw `unsafe`).
//!
//! Usage:
//!   zest build-exe -OReleaseFast run_benchmarks.zig -femit-bin=run_benchmarks
//!   ./run_benchmarks --zest /path/to/zest --blood-bin /path/to/first_gen \
//!       --blood-repo /path/to/blood --out results.json

const std = @import("std");

const child_output_max: usize = 16 * 1024 * 1024;

const CmdResult = struct {
    exit_code: ?u8,
    stdout: []u8,
    stderr: []u8,
    elapsed_ms: f64,

    fn deinit(self: *CmdResult, gpa: std.mem.Allocator) void {
        gpa.free(self.stdout);
        gpa.free(self.stderr);
    }
};

fn runCmd(
    gpa: std.mem.Allocator,
    io: std.Io,
    argv: []const []const u8,
    env: *const std.process.Environ.Map,
) !CmdResult {
    const t0 = std.Io.Clock.awake.now(io);
    const res = try std.process.run(gpa, io, .{
        .argv = argv,
        .environ_map = env,
        .stdout_limit = .limited(child_output_max),
        .stderr_limit = .limited(child_output_max),
    });
    const t1 = std.Io.Clock.awake.now(io);
    const ns = t0.durationTo(t1).nanoseconds;
    const elapsed_ms: f64 = if (ns > 0) @as(f64, @floatFromInt(ns)) / 1_000_000.0 else 0.0;
    const exit_code: ?u8 = switch (res.term) {
        .exited => |code| code,
        else => null,
    };
    return .{
        .exit_code = exit_code,
        .stdout = res.stdout,
        .stderr = res.stderr,
        .elapsed_ms = elapsed_ms,
    };
}

fn runCmdChecked(
    gpa: std.mem.Allocator,
    io: std.Io,
    argv: []const []const u8,
    env: *const std.process.Environ.Map,
) !CmdResult {
    var r = try runCmd(gpa, io, argv, env);
    if (r.exit_code == null or r.exit_code.? != 0) {
        std.debug.print("COMMAND FAILED ({any}): ", .{r.exit_code});
        for (argv) |a| std.debug.print("{s} ", .{a});
        std.debug.print("\nSTDOUT:\n{s}\nSTDERR:\n{s}\n", .{ r.stdout, r.stderr });
        r.deinit(gpa);
        return error.CommandFailed;
    }
    return r;
}

fn median3(vals: [3]f64) f64 {
    var a = vals;
    if (a[0] > a[1]) std.mem.swap(f64, &a[0], &a[1]);
    if (a[1] > a[2]) std.mem.swap(f64, &a[1], &a[2]);
    if (a[0] > a[1]) std.mem.swap(f64, &a[0], &a[1]);
    return a[1];
}

fn medianBuildZest(
    gpa: std.mem.Allocator,
    io: std.Io,
    env: *const std.process.Environ.Map,
    zest_bin: []const u8,
    opt_flag: []const u8,
    link_libc: bool,
    src_path: []const u8,
    scratch: []const u8,
    tag: []const u8,
) !f64 {
    var samples: [3]f64 = undefined;
    for (0..3) |i| {
        const dir = try std.fmt.allocPrint(gpa, "{s}/{s}_{d}", .{ scratch, tag, i });
        defer gpa.free(dir);
        std.Io.Dir.cwd().deleteTree(io, dir) catch {};
        try std.Io.Dir.cwd().createDirPath(io, dir);
        defer std.Io.Dir.cwd().deleteTree(io, dir) catch {};

        const cache = try std.fmt.allocPrint(gpa, "{s}/c", .{dir});
        defer gpa.free(cache);
        const emit = try std.fmt.allocPrint(gpa, "-femit-bin={s}/b", .{dir});
        defer gpa.free(emit);

        var argv_buf: [8][]const u8 = undefined;
        var n: usize = 0;
        argv_buf[n] = zest_bin;
        n += 1;
        argv_buf[n] = "build-exe";
        n += 1;
        if (link_libc) {
            argv_buf[n] = "-lc";
            n += 1;
        }
        argv_buf[n] = opt_flag;
        n += 1;
        argv_buf[n] = "--cache-dir";
        n += 1;
        argv_buf[n] = cache;
        n += 1;
        argv_buf[n] = emit;
        n += 1;
        argv_buf[n] = src_path;
        n += 1;

        var res = try runCmdChecked(gpa, io, argv_buf[0..n], env);
        samples[i] = res.elapsed_ms;
        res.deinit(gpa);
    }
    return median3(samples);
}

fn medianBuildSingle(
    gpa: std.mem.Allocator,
    io: std.Io,
    env: *const std.process.Environ.Map,
    kind: enum { gcc, rustc, blood },
    tool_bin: []const u8,
    src_path: []const u8,
    scratch: []const u8,
    tag: []const u8,
) !f64 {
    var samples: [3]f64 = undefined;
    for (0..3) |i| {
        const dir = try std.fmt.allocPrint(gpa, "{s}/{s}_{d}", .{ scratch, tag, i });
        defer gpa.free(dir);
        std.Io.Dir.cwd().deleteTree(io, dir) catch {};
        try std.Io.Dir.cwd().createDirPath(io, dir);
        defer std.Io.Dir.cwd().deleteTree(io, dir) catch {};

        const out_bin = try std.fmt.allocPrint(gpa, "{s}/b", .{dir});
        defer gpa.free(out_bin);
        const bd = try std.fmt.allocPrint(gpa, "{s}/bd", .{dir});
        defer gpa.free(bd);

        var res = switch (kind) {
            .gcc => try runCmdChecked(gpa, io, &.{ tool_bin, "-O3", "-march=native", src_path, "-o", out_bin, "-lm" }, env),
            .rustc => try runCmdChecked(gpa, io, &.{ tool_bin, "-C", "opt-level=3", "-C", "target-cpu=native", src_path, "-o", out_bin }, env),
            .blood => try runCmdChecked(gpa, io, &.{ tool_bin, "build", "--release", "--no-cache", "--build-dir", bd, "-o", out_bin, src_path }, env),
        };
        samples[i] = res.elapsed_ms;
        res.deinit(gpa);
    }
    return median3(samples);
}

pub fn main(init: std.process.Init) !void {
    const gpa = std.heap.page_allocator;
    const io = init.io;

    var zest_bin: []const u8 = "zest";
    var blood_bin: []const u8 = "blood";
    var blood_repo: []const u8 = "../blood";
    var suite_dir: []const u8 = "benchmarks/blood_comparison";
    var work_dir: []const u8 = "/tmp/zest_blood_bench_work";

    var it = try std.process.Args.Iterator.initAllocator(init.minimal.args, gpa);
    defer it.deinit();
    _ = it.next();
    while (it.next()) |arg| {
        if (std.mem.eql(u8, arg, "--zest")) {
            zest_bin = it.next() orelse return error.MissingArg;
        } else if (std.mem.eql(u8, arg, "--blood-bin")) {
            blood_bin = it.next() orelse return error.MissingArg;
        } else if (std.mem.eql(u8, arg, "--blood-repo")) {
            blood_repo = it.next() orelse return error.MissingArg;
        } else if (std.mem.eql(u8, arg, "--suite-dir")) {
            suite_dir = it.next() orelse return error.MissingArg;
        } else if (std.mem.eql(u8, arg, "--work-dir")) {
            work_dir = it.next() orelse return error.MissingArg;
        }
    }

    var env = try init.minimal.environ.createMap(gpa);
    defer env.deinit();
    try env.put("LLC", "llc-21");
    try env.put("CLANG", "clang-21");

    std.Io.Dir.cwd().deleteTree(io, work_dir) catch {};
    try std.Io.Dir.cwd().createDirPath(io, work_dir);

    const z8_src = try std.fmt.allocPrint(gpa, "{s}/zest/zest_suite_bench.zig", .{suite_dir});
    const zm_src = try std.fmt.allocPrint(gpa, "{s}/zest/multi_bench.zig", .{suite_dir});
    const zc_src = try std.fmt.allocPrint(gpa, "{s}/zest/clbg_suite_bench.zig", .{suite_dir});
    const c8_src = try std.fmt.allocPrint(gpa, "{s}/c/bench_suite.c", .{suite_dir});
    const rs8_src = try std.fmt.allocPrint(gpa, "{s}/rust/bench_suite.rs", .{suite_dir});
    const rr8_src = try std.fmt.allocPrint(gpa, "{s}/rust/bench_suite_raw.rs", .{suite_dir});
    const bs8_src = try std.fmt.allocPrint(gpa, "{s}/blood/bench_suite.blood", .{suite_dir});
    const br8_src = try std.fmt.allocPrint(gpa, "{s}/blood/bench_suite_raw.blood", .{suite_dir});

    std.debug.print("=== Clean Build Times (median of 3, ms) ===\n", .{});
    const b_zsafe = try medianBuildZest(gpa, io, &env, zest_bin, "-OReleaseSafe", false, z8_src, work_dir, "b_z8s");
    const b_zfast = try medianBuildZest(gpa, io, &env, zest_bin, "-OReleaseFast", false, z8_src, work_dir, "b_z8f");
    const b_zmsafe = try medianBuildZest(gpa, io, &env, zest_bin, "-OReleaseSafe", true, zm_src, work_dir, "b_zms");
    const b_zmfast = try medianBuildZest(gpa, io, &env, zest_bin, "-OReleaseFast", true, zm_src, work_dir, "b_zmf");
    const b_zcsafe = try medianBuildZest(gpa, io, &env, zest_bin, "-OReleaseSafe", true, zc_src, work_dir, "b_zcs");
    const b_zcfast = try medianBuildZest(gpa, io, &env, zest_bin, "-OReleaseFast", true, zc_src, work_dir, "b_zcf");
    const b_gcc = try medianBuildSingle(gpa, io, &env, .gcc, "gcc", c8_src, work_dir, "b_gcc");
    const b_rsafe = try medianBuildSingle(gpa, io, &env, .rustc, "rustc", rs8_src, work_dir, "b_rsafe");
    const b_rraw = try medianBuildSingle(gpa, io, &env, .rustc, "rustc", rr8_src, work_dir, "b_rraw");
    const b_bsafe = try medianBuildSingle(gpa, io, &env, .blood, blood_bin, bs8_src, work_dir, "b_bsafe");
    const b_braw = try medianBuildSingle(gpa, io, &env, .blood, blood_bin, br8_src, work_dir, "b_braw");

    std.debug.print("BUILD_8K   zest_safe={d:.2} zest_fast={d:.2} gcc={d:.2} rust_safe={d:.2} rust_raw={d:.2} blood_safe={d:.2} blood_raw={d:.2}\n", .{
        b_zsafe, b_zfast, b_gcc, b_rsafe, b_rraw, b_bsafe, b_braw,
    });
    std.debug.print("BUILD_12   zest_multi_safe={d:.2} zest_multi_fast={d:.2}\n", .{ b_zmsafe, b_zmfast });
    std.debug.print("BUILD_CLBG zest_clbg_safe={d:.2} zest_clbg_fast={d:.2}\n", .{ b_zcsafe, b_zcfast });

    const clbg_c_paths = [4][]const u8{
        try std.fmt.allocPrint(gpa, "{s}/benchmarks/clbg/c/nbody.c", .{blood_repo}),
        try std.fmt.allocPrint(gpa, "{s}/benchmarks/clbg/c/spectralnorm.c", .{blood_repo}),
        try std.fmt.allocPrint(gpa, "{s}/benchmarks/clbg/c/fannkuchredux_fixed.c", .{blood_repo}),
        try std.fmt.allocPrint(gpa, "{s}/benchmarks/clbg/c/binarytrees.c", .{blood_repo}),
    };
    const clbg_rs_safe_paths = [4][]const u8{
        try std.fmt.allocPrint(gpa, "{s}/benchmarks/clbg/rust/nbody.rs", .{blood_repo}),
        try std.fmt.allocPrint(gpa, "{s}/benchmarks/clbg/rust/spectralnorm.rs", .{blood_repo}),
        try std.fmt.allocPrint(gpa, "{s}/benchmarks/clbg/rust/fannkuchredux.rs", .{blood_repo}),
        try std.fmt.allocPrint(gpa, "{s}/benchmarks/clbg/rust/binarytrees.rs", .{blood_repo}),
    };
    const clbg_rs_raw_paths = [4][]const u8{
        try std.fmt.allocPrint(gpa, "{s}/rust/clbg_raw/nbody.rs", .{suite_dir}),
        try std.fmt.allocPrint(gpa, "{s}/rust/clbg_raw/spectralnorm.rs", .{suite_dir}),
        try std.fmt.allocPrint(gpa, "{s}/rust/clbg_raw/fannkuchredux.rs", .{suite_dir}),
        try std.fmt.allocPrint(gpa, "{s}/rust/clbg_raw/binarytrees.rs", .{suite_dir}),
    };
    const clbg_blood_paths = [4][]const u8{
        try std.fmt.allocPrint(gpa, "{s}/benchmarks/clbg/blood/nbody.blood", .{blood_repo}),
        try std.fmt.allocPrint(gpa, "{s}/benchmarks/clbg/blood/spectralnorm.blood", .{blood_repo}),
        try std.fmt.allocPrint(gpa, "{s}/blood/fannkuchredux.blood", .{suite_dir}),
        try std.fmt.allocPrint(gpa, "{s}/benchmarks/clbg/blood/binarytrees.blood", .{blood_repo}),
    };

    var clbg_gcc_ms: f64 = 0;
    var clbg_rsafe_ms: f64 = 0;
    var clbg_rraw_ms: f64 = 0;
    var clbg_blood_ms: f64 = 0;
    for (0..4) |i| {
        const tag_c = try std.fmt.allocPrint(gpa, "bc_{d}", .{i});
        const tag_rs = try std.fmt.allocPrint(gpa, "brs_{d}", .{i});
        const tag_rr = try std.fmt.allocPrint(gpa, "brr_{d}", .{i});
        const tag_b = try std.fmt.allocPrint(gpa, "bb_{d}", .{i});
        clbg_gcc_ms += try medianBuildSingle(gpa, io, &env, .gcc, "gcc", clbg_c_paths[i], work_dir, tag_c);
        clbg_rsafe_ms += try medianBuildSingle(gpa, io, &env, .rustc, "rustc", clbg_rs_safe_paths[i], work_dir, tag_rs);
        clbg_rraw_ms += try medianBuildSingle(gpa, io, &env, .rustc, "rustc", clbg_rs_raw_paths[i], work_dir, tag_rr);
        clbg_blood_ms += try medianBuildSingle(gpa, io, &env, .blood, blood_bin, clbg_blood_paths[i], work_dir, tag_b);
    }
    std.debug.print("BUILD_CLBG_SUM gcc={d:.2} rust_safe={d:.2} rust_raw={d:.2} blood={d:.2}\n", .{
        clbg_gcc_ms, clbg_rsafe_ms, clbg_rraw_ms, clbg_blood_ms,
    });
}
