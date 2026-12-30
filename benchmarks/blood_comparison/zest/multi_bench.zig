//! Unified Zest Multi-Benchmark Runner (8 Zest CPU kernels + 4 Blood CLBG benchmarks).
//!
//! Usage:
//!   multi_bench [--suite=all|zest|clbg] [--bt=safe|raw]
//!
//! Both `kernels_core.zest` and `clbg_core.zest` are 100% Core `.zest` (`-fzest`-verified).
//! `--bt=raw` switches `binarytrees` to raw 16-byte `c_allocator` nodes (`binarytrees_raw.zig`)
//! for 1-to-1 comparison against C `binarytrees.c` and Blood `binarytrees.blood`.

const std = @import("std");
const k = @import("kernels_core.zest");
const clbg = @import("clbg_core.zest");
const bt_raw = @import("binarytrees_raw.zig");

const Suite = enum { all, zest, clbg };
const BtMode = enum { safe, raw };

fn elapsedNs(io: std.Io, t0: std.Io.Timestamp) u64 {
    const t1 = std.Io.Clock.awake.now(io);
    const ns = t0.durationTo(t1).nanoseconds;
    return if (ns > 0) @intCast(ns) else 0;
}

fn runZestSuite(io: std.Io) !void {
    const alloc = std.heap.page_allocator;

    var dot_a: std.ArrayList(f64) = .empty;
    defer dot_a.deinit(alloc);
    try dot_a.resize(alloc, k.dot_len);
    var dot_b: std.ArrayList(f64) = .empty;
    defer dot_b.deinit(alloc);
    try dot_b.resize(alloc, k.dot_len);

    var sax_x: std.ArrayList(f32) = .empty;
    defer sax_x.deinit(alloc);
    try sax_x.resize(alloc, k.saxpy_len);
    var sax_y: std.ArrayList(f32) = .empty;
    defer sax_y.deinit(alloc);
    try sax_y.resize(alloc, k.saxpy_len);

    var mm_a: std.ArrayList(f64) = .empty;
    defer mm_a.deinit(alloc);
    try mm_a.resize(alloc, k.matmul_total);
    var mm_b: std.ArrayList(f64) = .empty;
    defer mm_b.deinit(alloc);
    try mm_b.resize(alloc, k.matmul_total);
    var mm_c: std.ArrayList(f64) = .empty;
    defer mm_c.deinit(alloc);
    try mm_c.resize(alloc, k.matmul_total);

    var crc_buf: std.ArrayList(u8) = .empty;
    defer crc_buf.deinit(alloc);
    try crc_buf.resize(alloc, k.crc32_len);

    var json_buf: std.ArrayList(u8) = .empty;
    defer json_buf.deinit(alloc);
    try json_buf.resize(alloc, k.json_total_len);

    var qsort_buf: std.ArrayList(u64) = .empty;
    defer qsort_buf.deinit(alloc);
    try qsort_buf.resize(alloc, k.qsort_total);

    var sha_buf: std.ArrayList(u8) = .empty;
    defer sha_buf.deinit(alloc);
    try sha_buf.resize(alloc, k.sha256_len);

    const names = [8][]const u8{
        "dot_f64", "saxpy_f32", "matmul_f64", "mandelbrot",
        "crc32_stream", "fnv1a_json_scan", "quicksort_u64", "sha256_bench",
    };

    var samples: [8][6]u64 = @splat(@splat(0));
    var hashes: [8]u64 = @splat(0);

    var run: usize = 0;
    while (run < 6) : (run += 1) {
        k.initDotF64(dot_a.items, dot_b.items);
        var t0 = std.Io.Clock.awake.now(io);
        hashes[0] = k.runDotF64(dot_a.items, dot_b.items);
        samples[0][run] = elapsedNs(io, t0);

        k.initSaxpyF32(sax_x.items, sax_y.items);
        t0 = std.Io.Clock.awake.now(io);
        hashes[1] = k.runSaxpyF32(sax_y.items, sax_x.items);
        samples[1][run] = elapsedNs(io, t0);

        k.initMatmulF64(mm_a.items, mm_b.items, mm_c.items);
        t0 = std.Io.Clock.awake.now(io);
        hashes[2] = k.runMatmulF64(mm_c.items, mm_a.items, mm_b.items);
        samples[2][run] = elapsedNs(io, t0);

        t0 = std.Io.Clock.awake.now(io);
        hashes[3] = k.runMandelbrot();
        samples[3][run] = elapsedNs(io, t0);

        k.initCrc32Buf(crc_buf.items);
        t0 = std.Io.Clock.awake.now(io);
        hashes[4] = k.runCrc32Stream(crc_buf.items);
        samples[4][run] = elapsedNs(io, t0);

        k.initJsonPayload(json_buf.items);
        t0 = std.Io.Clock.awake.now(io);
        hashes[5] = k.runFnv1aJsonScan(json_buf.items);
        samples[5][run] = elapsedNs(io, t0);

        k.initQuicksortBuf(qsort_buf.items);
        t0 = std.Io.Clock.awake.now(io);
        hashes[6] = try k.runQuicksortU64(qsort_buf.items);
        samples[6][run] = elapsedNs(io, t0);

        k.initSha256Buf(sha_buf.items);
        t0 = std.Io.Clock.awake.now(io);
        hashes[7] = k.runSha256(sha_buf.items);
        samples[7][run] = elapsedNs(io, t0);
    }

    var total_ns: u64 = 0;
    for (0..8) |idx| {
        std.mem.sort(u64, samples[idx][1..6], {}, std.sort.asc(u64));
        const med = samples[idx][3];
        total_ns += med;
        std.debug.print("KERNEL {s:<16} {d:>12} 0x{x:0>16}\n", .{ names[idx], med, hashes[idx] });
    }
    std.debug.print("TOTAL  {d}\n", .{total_ns});
}

fn runClbgSuite(io: std.Io, bt_mode: BtMode) !void {
    const page_alloc = std.heap.page_allocator;
    const c_alloc = std.heap.c_allocator;

    var u: std.ArrayList(f64) = .empty;
    defer u.deinit(page_alloc);
    try u.resize(page_alloc, 5500);
    var v: std.ArrayList(f64) = .empty;
    defer v.deinit(page_alloc);
    try v.resize(page_alloc, 5500);
    var tmp: std.ArrayList(f64) = .empty;
    defer tmp.deinit(page_alloc);
    try tmp.resize(page_alloc, 5500);

    // 1. spectralnorm (N = 5500)
    const t0 = std.Io.Clock.awake.now(io);
    const spec = clbg.runSpectralNorm(u.items, v.items, tmp.items);
    const spec_ns = elapsedNs(io, t0);
    std.debug.print("CLBG spectralnorm  {d:>12} {d:.9}\n", .{ spec_ns, spec });

    // 2. nbody (50,000,000 iters)
    const t1 = std.Io.Clock.awake.now(io);
    const nb = clbg.runNbody();
    const nb_ns = elapsedNs(io, t1);
    std.debug.print("CLBG nbody         {d:>12} {d:.9} {d:.9}\n", .{ nb_ns, nb.e0, nb.e1 });

    // 3. fannkuchredux (N = 12)
    const t2 = std.Io.Clock.awake.now(io);
    const fk = clbg.runFannkuchRedux();
    const fk_ns = elapsedNs(io, t2);
    std.debug.print("CLBG fannkuchredux {d:>12} {d} {d}\n", .{ fk_ns, fk.checksum, fk.max_flips });

    // 4. binarytrees (N = 21)
    const t3 = std.Io.Clock.awake.now(io);
    if (bt_mode == .safe) {
        const bt = try clbg.runBinaryTreesSafe(c_alloc, 21);
        const bt_ns = elapsedNs(io, t3);
        std.debug.print("CLBG binarytrees   {d:>12} {d} {d} {d}\n", .{ bt_ns, bt.stretch_check, bt.total_check, bt.long_lived_check });
    } else {
        const bt = try bt_raw.runBinaryTreesRaw(21);
        const bt_ns = elapsedNs(io, t3);
        std.debug.print("CLBG binarytrees   {d:>12} {d} {d} {d}\n", .{ bt_ns, bt.stretch_check, bt.total_check, bt.long_lived_check });
    }
}

pub fn main(init: std.process.Init) !void {
    var suite: Suite = .all;
    var bt_mode: BtMode = .safe;

    var it = try std.process.Args.Iterator.initAllocator(init.minimal.args, std.heap.page_allocator);
    defer it.deinit();
    _ = it.next();
    while (it.next()) |arg| {
        if (std.mem.eql(u8, arg, "--suite=zest")) {
            suite = .zest;
        } else if (std.mem.eql(u8, arg, "--suite=clbg")) {
            suite = .clbg;
        } else if (std.mem.eql(u8, arg, "--suite=all")) {
            suite = .all;
        } else if (std.mem.eql(u8, arg, "--bt=raw")) {
            bt_mode = .raw;
        } else if (std.mem.eql(u8, arg, "--bt=safe")) {
            bt_mode = .safe;
        }
    }

    switch (suite) {
        .zest => try runZestSuite(init.io),
        .clbg => try runClbgSuite(init.io, bt_mode),
        .all => {
            try runZestSuite(init.io);
            try runClbgSuite(init.io, bt_mode);
        },
    }
}
