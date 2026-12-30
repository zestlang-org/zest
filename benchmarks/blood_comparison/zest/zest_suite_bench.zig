//! Standalone 8-kernel Zest CPU suite driver (apples-to-apples clean build time vs C/Rust/Blood).

const std = @import("std");
const k = @import("kernels_core.zest");

fn elapsedNs(io: std.Io, t0: std.Io.Timestamp) u64 {
    const t1 = std.Io.Clock.awake.now(io);
    const ns = t0.durationTo(t1).nanoseconds;
    return if (ns > 0) @intCast(ns) else 0;
}

pub fn main(init: std.process.Init) !void {
    const io = init.io;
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
