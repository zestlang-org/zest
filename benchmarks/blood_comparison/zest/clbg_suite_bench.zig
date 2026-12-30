//! Standalone 4-CLBG Zest driver (apples-to-apples build-time check vs 4 CLBG programs).

const std = @import("std");
const clbg = @import("clbg_core.zest");
const bt_raw = @import("binarytrees_raw.zig");

fn elapsedNs(io: std.Io, t0: std.Io.Timestamp) u64 {
    const t1 = std.Io.Clock.awake.now(io);
    const ns = t0.durationTo(t1).nanoseconds;
    return if (ns > 0) @intCast(ns) else 0;
}

pub fn main(init: std.process.Init) !void {
    const io = init.io;
    const page_alloc = std.heap.page_allocator;
    const c_alloc = std.heap.c_allocator;

    var raw_bt = false;
    var it = try std.process.Args.Iterator.initAllocator(init.minimal.args, page_alloc);
    defer it.deinit();
    _ = it.next();
    while (it.next()) |arg| {
        if (std.mem.eql(u8, arg, "--bt=raw")) raw_bt = true;
    }

    var u: std.ArrayList(f64) = .empty;
    defer u.deinit(page_alloc);
    try u.resize(page_alloc, 5500);
    var v: std.ArrayList(f64) = .empty;
    defer v.deinit(page_alloc);
    try v.resize(page_alloc, 5500);
    var tmp: std.ArrayList(f64) = .empty;
    defer tmp.deinit(page_alloc);
    try tmp.resize(page_alloc, 5500);

    const t0 = std.Io.Clock.awake.now(io);
    const spec = clbg.runSpectralNorm(u.items, v.items, tmp.items);
    std.debug.print("CLBG spectralnorm  {d:>12} {d:.9}\n", .{ elapsedNs(io, t0), spec });

    const t1 = std.Io.Clock.awake.now(io);
    const nb = clbg.runNbody();
    std.debug.print("CLBG nbody         {d:>12} {d:.9} {d:.9}\n", .{ elapsedNs(io, t1), nb.e0, nb.e1 });

    const t2 = std.Io.Clock.awake.now(io);
    const fk = clbg.runFannkuchRedux();
    std.debug.print("CLBG fannkuchredux {d:>12} {d} {d}\n", .{ elapsedNs(io, t2), fk.checksum, fk.max_flips });

    const t3 = std.Io.Clock.awake.now(io);
    if (raw_bt) {
        const bt = try bt_raw.runBinaryTreesRaw(21);
        std.debug.print("CLBG binarytrees   {d:>12} {d} {d} {d}\n", .{ elapsedNs(io, t3), bt.stretch_check, bt.total_check, bt.long_lived_check });
    } else {
        const bt = try clbg.runBinaryTreesSafe(c_alloc, 21);
        std.debug.print("CLBG binarytrees   {d:>12} {d} {d} {d}\n", .{ elapsedNs(io, t3), bt.stretch_check, bt.total_check, bt.long_lived_check });
    }
}
