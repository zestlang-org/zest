const std = @import("std");
const builtin = @import("builtin");
const testing = std.testing;
const pprof = @import("pprof.zig");

/// Minimal independent protobuf wire-format decoder used solely by tests to
/// verify that `pprof.Profile.writePb` emits spec-compliant `perftools.profiles.Profile`.
const WireReader = struct {
    buf: []const u8,
    pos: usize = 0,

    fn eof(self: *const WireReader) bool {
        return self.pos >= self.buf.len;
    }

    fn readVarint(self: *WireReader) !u64 {
        var result: u64 = 0;
        var shift: u6 = 0;
        var i: usize = 0;
        while (i < 10) : (i += 1) {
            if (self.pos >= self.buf.len) return error.UnexpectedEof;
            const b = self.buf[self.pos];
            self.pos += 1;
            result |= @as(u64, b & 0x7f) << shift;
            if ((b & 0x80) == 0) return result;
            if (shift == 63) return error.VarintOverflow;
            shift +|= 7;
        }
        return error.VarintOverflow;
    }

    fn readTag(self: *WireReader) !struct { field: u32, wire_type: u3 } {
        const tag = try self.readVarint();
        return .{
            .field = @intCast(tag >> 3),
            .wire_type = @intCast(tag & 0x7),
        };
    }

    fn readBytes(self: *WireReader) ![]const u8 {
        const len: usize = @intCast(try self.readVarint());
        if (len > self.buf.len - self.pos) return error.UnexpectedEof;
        const out = self.buf[self.pos..][0..len];
        self.pos += len;
        return out;
    }

    fn skipField(self: *WireReader, wire_type: u3) !void {
        switch (wire_type) {
            0 => _ = try self.readVarint(),
            1 => {
                if (8 > self.buf.len - self.pos) return error.UnexpectedEof;
                self.pos += 8;
            },
            2 => _ = try self.readBytes(),
            5 => {
                if (4 > self.buf.len - self.pos) return error.UnexpectedEof;
                self.pos += 4;
            },
            else => return error.UnsupportedWireType,
        }
    }
};

const DecodedProfileSummary = struct {
    sample_type_count: usize = 0,
    sample_count: usize = 0,
    mapping_count: usize = 0,
    location_count: usize = 0,
    function_count: usize = 0,
    string_count: usize = 0,
    first_string_empty: bool = false,
    time_nanos: i64 = 0,
    duration_nanos: i64 = 0,
    period: i64 = 0,
    has_period_type: bool = false,
    first_sample_loc_count: usize = 0,
    first_sample_val_sum: i64 = 0,
};

fn decodeProfileSummary(bytes: []const u8) !DecodedProfileSummary {
    var r: WireReader = .{ .buf = bytes };
    var summary: DecodedProfileSummary = .{};

    while (!r.eof()) {
        const tag = try r.readTag();
        switch (tag.field) {
            1 => {
                try testing.expectEqual(@as(u3, 2), tag.wire_type);
                _ = try r.readBytes();
                summary.sample_type_count += 1;
            },
            2 => {
                try testing.expectEqual(@as(u3, 2), tag.wire_type);
                const sample_bytes = try r.readBytes();
                if (summary.sample_count == 0) {
                    var sr: WireReader = .{ .buf = sample_bytes };
                    while (!sr.eof()) {
                        const stag = try sr.readTag();
                        switch (stag.field) {
                            1 => {
                                if (stag.wire_type == 2) {
                                    var pr: WireReader = .{ .buf = try sr.readBytes() };
                                    while (!pr.eof()) {
                                        _ = try pr.readVarint();
                                        summary.first_sample_loc_count += 1;
                                    }
                                } else {
                                    _ = try sr.readVarint();
                                    summary.first_sample_loc_count += 1;
                                }
                            },
                            2 => {
                                if (stag.wire_type == 2) {
                                    var pr: WireReader = .{ .buf = try sr.readBytes() };
                                    while (!pr.eof()) {
                                        const v: i64 = @bitCast(try pr.readVarint());
                                        summary.first_sample_val_sum += v;
                                    }
                                } else {
                                    const v: i64 = @bitCast(try sr.readVarint());
                                    summary.first_sample_val_sum += v;
                                }
                            },
                            else => try sr.skipField(stag.wire_type),
                        }
                    }
                }
                summary.sample_count += 1;
            },
            3 => {
                try testing.expectEqual(@as(u3, 2), tag.wire_type);
                _ = try r.readBytes();
                summary.mapping_count += 1;
            },
            4 => {
                try testing.expectEqual(@as(u3, 2), tag.wire_type);
                _ = try r.readBytes();
                summary.location_count += 1;
            },
            5 => {
                try testing.expectEqual(@as(u3, 2), tag.wire_type);
                _ = try r.readBytes();
                summary.function_count += 1;
            },
            6 => {
                try testing.expectEqual(@as(u3, 2), tag.wire_type);
                const s = try r.readBytes();
                if (summary.string_count == 0) {
                    summary.first_string_empty = (s.len == 0);
                }
                summary.string_count += 1;
            },
            9 => {
                try testing.expectEqual(@as(u3, 0), tag.wire_type);
                summary.time_nanos = @bitCast(try r.readVarint());
            },
            10 => {
                try testing.expectEqual(@as(u3, 0), tag.wire_type);
                summary.duration_nanos = @bitCast(try r.readVarint());
            },
            11 => {
                try testing.expectEqual(@as(u3, 2), tag.wire_type);
                _ = try r.readBytes();
                summary.has_period_type = true;
            },
            12 => {
                try testing.expectEqual(@as(u3, 0), tag.wire_type);
                summary.period = @bitCast(try r.readVarint());
            },
            else => try r.skipField(tag.wire_type),
        }
    }
    return summary;
}

fn inflateGzip(allocator: std.mem.Allocator, gz_bytes: []const u8) ![]u8 {
    var input_reader = std.Io.Reader.fixed(gz_bytes);
    const window = try allocator.alloc(u8, std.compress.flate.max_window_len);
    defer allocator.free(window);

    var decomp = std.compress.flate.Decompress.init(&input_reader, .gzip, window);
    var out: std.Io.Writer.Allocating = .init(allocator);
    errdefer out.deinit();

    _ = try decomp.reader.streamRemaining(&out.writer);
    return out.toOwnedSlice();
}

test "pprof protobuf wire-format and gzip round-trip" {
    const gpa = testing.allocator;

    var builder = try pprof.ProfileBuilder.init(gpa);
    defer builder.deinit();

    try builder.addSampleType("samples", "count");
    try builder.addSampleType("cpu", "nanoseconds");
    try builder.setPeriod("cpu", "nanoseconds", 4_000_000);
    builder.setTimeNanos(1_700_000_000_000_000_000);
    builder.setDurationNanos(100_000_000);

    const map_id = try builder.addMapping(0x400000, 0x500000, 0, "/usr/bin/zest_test");
    const fn_main = try builder.addFunction("main", "main", "src/main.zig", 10);
    const fn_hot = try builder.addFunction("hotLoop", "hotLoop", "src/hot.zig", 42);
    const loc_main = try builder.addLocation(map_id, 0x401000, fn_main, 12);
    const loc_hot = try builder.addLocation(map_id, 0x402000, fn_hot, 55);

    // Leaf-first stack: hotLoop called by main.
    try builder.addSample(&.{ loc_hot, loc_main }, &.{ 10, 40_000_000 });
    try builder.addSample(&.{loc_main}, &.{ 2, 8_000_000 });

    var profile = try builder.finish();
    defer profile.deinit();

    try testing.expectEqualStrings("", profile.string(0));

    // Uncompressed protobuf encoding.
    var pb_out: std.Io.Writer.Allocating = .init(gpa);
    defer pb_out.deinit();
    try profile.writePb(&pb_out.writer);
    const pb_bytes = pb_out.written();
    try testing.expect(pb_bytes.len > 0);

    const summary = try decodeProfileSummary(pb_bytes);
    try testing.expect(summary.first_string_empty);
    try testing.expectEqual(@as(usize, 2), summary.sample_type_count);
    try testing.expectEqual(@as(usize, 2), summary.sample_count);
    try testing.expectEqual(@as(usize, 1), summary.mapping_count);
    try testing.expectEqual(@as(usize, 2), summary.location_count);
    try testing.expectEqual(@as(usize, 2), summary.function_count);
    try testing.expectEqual(@as(i64, 1_700_000_000_000_000_000), summary.time_nanos);
    try testing.expectEqual(@as(i64, 100_000_000), summary.duration_nanos);
    try testing.expectEqual(@as(i64, 4_000_000), summary.period);
    try testing.expect(summary.has_period_type);
    try testing.expectEqual(@as(usize, 2), summary.first_sample_loc_count);
    try testing.expectEqual(@as(i64, 40_000_010), summary.first_sample_val_sum);

    // Gzip `.pb.gz` encoding and inflate round-trip back to identical protobuf bytes.
    var gz_out: std.Io.Writer.Allocating = .init(gpa);
    defer gz_out.deinit();
    try profile.writePbGz(&gz_out.writer);
    const gz_bytes = gz_out.written();
    try testing.expect(gz_bytes.len >= 18);
    try testing.expectEqual(@as(u8, 0x1f), gz_bytes[0]);
    try testing.expectEqual(@as(u8, 0x8b), gz_bytes[1]);
    try testing.expectEqual(@as(u8, 0x08), gz_bytes[2]);

    const inflated = try inflateGzip(gpa, gz_bytes);
    defer gpa.free(inflated);
    try testing.expectEqualSlices(u8, pb_bytes, inflated);

    // Text top summary formatting.
    var top_out: std.Io.Writer.Allocating = .init(gpa);
    defer top_out.deinit();
    try profile.formatTop(&top_out.writer, 10);
    const top_text = top_out.written();
    try testing.expect(std.mem.indexOf(u8, top_text, "hotLoop") != null);
    try testing.expect(std.mem.indexOf(u8, top_text, "main") != null);
    // hotLoop has higher flat count (10) than main (2), so hotLoop appears first.
    const hot_pos = std.mem.indexOf(u8, top_text, "hotLoop").?;
    const main_pos = std.mem.indexOf(u8, top_text, "main").?;
    try testing.expect(hot_pos < main_pos);
}

noinline fn cpuBurnWork(iters: usize) u64 {
    var acc: u64 = 0x1234_5678_9abc_def0;
    var i: usize = 0;
    while (i < iters) : (i += 1) {
        acc = (acc *% 6364136223846793005) +% (i ^ 0x9e3779b97f4a7c15);
        acc ^= acc >> 29;
    }
    return acc;
}

fn burnForMs(target_ms: i64) u64 {
    const start = std.Io.Clock.awake.now(testing.io);
    const target_ns: i96 = @as(i96, target_ms) * 1_000_000;
    var sink: u64 = 0;
    while (true) {
        sink ^= cpuBurnWork(50_000);
        const elapsed = start.durationTo(std.Io.Clock.awake.now(testing.io)).nanoseconds;
        if (elapsed >= target_ns) break;
    }
    return sink;
}

test "CpuProfile live sampling, validation, restartability, and pb.gz output" {
    if (!pprof.CpuProfile.isSupported()) return error.SkipZigTest;

    const gpa = testing.allocator;

    // Frequency bounds validation.
    try testing.expectError(error.InvalidFrequency, pprof.CpuProfile.start(gpa, .{ .hz = 0 }));
    try testing.expectError(error.InvalidFrequency, pprof.CpuProfile.start(gpa, .{ .hz = 5000 }));

    // Start profiler at 500 Hz.
    var cpu = try pprof.CpuProfile.start(gpa, .{ .hz = 500 });
    errdefer {
        if (cpu.stop()) |ignored| {
            var p = ignored;
            p.deinit();
        } else |_| {}
    }

    // Concurrent start must be rejected cleanly.
    try testing.expectError(error.AlreadyRunning, pprof.CpuProfile.start(gpa, .{ .hz = 250 }));

    // Burn ~60ms of real CPU time so ITIMER_PROF delivers dozens of SIGPROF ticks
    // regardless of Debug vs ReleaseFast optimization mode.
    const sink = burnForMs(60);
    std.mem.doNotOptimizeAway(sink);

    var profile = try cpu.stop();
    defer profile.deinit();

    try testing.expect(profile.total_samples > 0);
    try testing.expectEqual(@as(u64, 0), profile.dropped_samples);
    try testing.expect(profile.duration_nanos > 0);
    try testing.expectEqualStrings("", profile.string(0));

    // Verify `.pb.gz` round-trip on live CPU profile.
    var gz_out: std.Io.Writer.Allocating = .init(gpa);
    defer gz_out.deinit();
    try profile.writePbGz(&gz_out.writer);
    try testing.expectEqual(@as(u8, 0x1f), gz_out.written()[0]);
    try testing.expectEqual(@as(u8, 0x8b), gz_out.written()[1]);

    const pb_bytes = try inflateGzip(gpa, gz_out.written());
    defer gpa.free(pb_bytes);
    const summary = try decodeProfileSummary(pb_bytes);
    try testing.expect(summary.first_string_empty);
    try testing.expectEqual(@as(usize, 2), summary.sample_type_count);
    try testing.expect(summary.sample_count > 0);
    try testing.expect(summary.location_count > 0);
    try testing.expect(summary.function_count > 0);

    // Verify text summary works on live CPU profile.
    var top_out: std.Io.Writer.Allocating = .init(gpa);
    defer top_out.deinit();
    try profile.formatTop(&top_out.writer, 5);
    try testing.expect(top_out.written().len > 0);

    // Verify profiler is cleanly restartable after stop().
    var cpu2 = try pprof.CpuProfile.start(gpa, .{ .hz = 250 });
    const sink2 = burnForMs(25);
    std.mem.doNotOptimizeAway(sink2);
    var profile2 = try cpu2.stop();
    defer profile2.deinit();
    try testing.expect(profile2.duration_nanos > 0);
}

test "AllocProfiler exact mode tracks alloc, resize, remap, free with zero leaks" {
    const gpa = testing.allocator;

    var prof = pprof.AllocProfiler.init(gpa, .{ .sample_rate = 0 });
    defer prof.deinit();
    const alloc = prof.allocator();

    // 1. Allocate two buffers.
    var a = try alloc.alloc(u8, 128);
    errdefer alloc.free(a);
    var b = try alloc.alloc(u8, 256);
    errdefer alloc.free(b);

    const s1 = prof.stats();
    try testing.expectEqual(@as(i64, 2), s1.alloc_objects);
    try testing.expectEqual(@as(i64, 384), s1.alloc_space);
    try testing.expectEqual(@as(i64, 2), s1.inuse_objects);
    try testing.expectEqual(@as(i64, 384), s1.inuse_space);

    // 2. Shrink via resize (in-place shrink within the 256B bucket).
    const shrunk = alloc.resize(b, 192);
    if (shrunk) {
        b = b[0..192];
        const s2 = prof.stats();
        try testing.expectEqual(@as(i64, 2), s2.alloc_objects);
        try testing.expectEqual(@as(i64, 384), s2.alloc_space);
        try testing.expectEqual(@as(i64, 2), s2.inuse_objects);
        try testing.expectEqual(@as(i64, 320), s2.inuse_space);
    }

    // 3. Realloc / remap to grow `a` to 512 bytes.
    a = try alloc.realloc(a, 512);
    const expected_inuse: i64 = @intCast(a.len + b.len);
    const s3 = prof.stats();
    try testing.expectEqual(@as(i64, 2), s3.inuse_objects);
    try testing.expectEqual(expected_inuse, s3.inuse_space);
    try testing.expect(s3.alloc_space >= expected_inuse);

    // 4. Snapshot while live allocations exist and verify 4 heap sample types in pb.gz.
    {
        var snap = try prof.snapshot(gpa);
        defer snap.deinit();

        var gz_out: std.Io.Writer.Allocating = .init(gpa);
        defer gz_out.deinit();
        try snap.writePbGz(&gz_out.writer);

        const pb_bytes = try inflateGzip(gpa, gz_out.written());
        defer gpa.free(pb_bytes);
        const summary = try decodeProfileSummary(pb_bytes);
        try testing.expect(summary.first_string_empty);
        try testing.expectEqual(@as(usize, 4), summary.sample_type_count);
        try testing.expect(summary.sample_count > 0);
    }

    // 5. Free both allocations and confirm inuse drops to 0 while cumulative alloc remains.
    alloc.free(a);
    alloc.free(b);

    const s4 = prof.stats();
    try testing.expectEqual(@as(i64, 0), s4.inuse_objects);
    try testing.expectEqual(@as(i64, 0), s4.inuse_space);
    try testing.expect(s4.alloc_objects >= 2);
    try testing.expect(s4.alloc_space >= expected_inuse);
}

test "AllocProfiler sampled mode records Poisson-sampled allocations with zero leaks" {
    const gpa = testing.allocator;

    var prof = pprof.AllocProfiler.init(gpa, .{
        .sample_rate = 4096,
        .seed = 0xdead_beef_cafe_babe,
    });
    defer prof.deinit();
    const alloc = prof.allocator();

    var kept: std.ArrayList([]u8) = .empty;
    defer {
        for (kept.items) |buf| alloc.free(buf);
        kept.deinit(gpa);
    }

    // Allocate 256 x 1024 = 256 KiB total; keep half, free half.
    var i: usize = 0;
    while (i < 256) : (i += 1) {
        const buf = try alloc.alloc(u8, 1024);
        if ((i & 1) == 0) {
            try kept.append(gpa, buf);
        } else {
            alloc.free(buf);
        }
    }

    const st = prof.stats();
    try testing.expect(st.alloc_objects > 0);
    try testing.expect(st.alloc_space > 0);
    try testing.expect(st.inuse_objects > 0);
    try testing.expect(st.inuse_space > 0);
    try testing.expect(st.inuse_space <= st.alloc_space);

    var snap = try prof.snapshot(gpa);
    defer snap.deinit();

    var top_out: std.Io.Writer.Allocating = .init(gpa);
    defer top_out.deinit();
    try snap.formatTop(&top_out.writer, 10);
    try testing.expect(top_out.written().len > 0);
}

test "AllocProfiler max_stack_depth = 0 does not read undefined and snapshots cleanly" {
    const gpa = testing.allocator;

    var prof = pprof.AllocProfiler.init(gpa, .{
        .sample_rate = 0,
        .max_stack_depth = 0,
        .symbolize = false,
    });
    defer prof.deinit();
    const alloc = prof.allocator();

    const buf = try alloc.alloc(u8, 64);
    defer alloc.free(buf);

    const st = prof.stats();
    try testing.expectEqual(@as(i64, 1), st.alloc_objects);
    try testing.expectEqual(@as(i64, 64), st.alloc_space);
    try testing.expectEqual(@as(i64, 1), st.inuse_objects);
    try testing.expectEqual(@as(i64, 64), st.inuse_space);

    var snap = try prof.snapshot(gpa);
    defer snap.deinit();

    // Location must have a valid non-garbage PC (the caller's return address, not 0xaa..aa undefined fill).
    try testing.expectEqual(@as(usize, 1), snap.locations.len);
    const addr = snap.locations[0].address;
    try testing.expect(addr != 0);
    const undef_pattern: u64 = if (@sizeOf(usize) == 8) 0xaaaa_aaaa_aaaa_aaaa else 0xaaaa_aaaa;
    try testing.expect(addr != undef_pattern);
}

test "AllocProfiler multithreaded alloc/realloc/free stress has zero ABA drift and zero leaks" {
    const gpa = testing.allocator;

    var prof = pprof.AllocProfiler.init(gpa, .{
        .sample_rate = 0,
        .symbolize = false,
    });
    defer prof.deinit();

    const WorkerCtx = struct {
        alloc: std.mem.Allocator,
        tid: usize,
    };

    const workerFn = struct {
        fn run(ctx: WorkerCtx) void {
            var slots: [16]?[]u8 = @splat(null);
            defer {
                for (slots) |maybe_buf| {
                    if (maybe_buf) |b| ctx.alloc.free(b);
                }
            }

            var rng: u64 = 0x9e37_79b9_7f4a_7c15 ^ (@as(u64, ctx.tid + 1) *% 0xbf58_476d_1ce4_e5b9);
            var iter: usize = 0;
            while (iter < 1500) : (iter += 1) {
                rng ^= rng >> 12;
                rng ^= rng << 25;
                rng ^= rng >> 27;
                const r = rng *% 2685821657736338717;
                const slot_idx: usize = @intCast(r & 15);
                const size: usize = @intCast(16 + ((r >> 4) & 511));

                if (slots[slot_idx]) |existing| {
                    if (((r >> 16) & 1) == 0) {
                        // Exercise realloc / remap path heavily across threads.
                        if (ctx.alloc.realloc(existing, size)) |grown| {
                            slots[slot_idx] = grown;
                        } else |_| {}
                    } else {
                        ctx.alloc.free(existing);
                        slots[slot_idx] = null;
                    }
                } else {
                    if (ctx.alloc.alloc(u8, size)) |fresh| {
                        slots[slot_idx] = fresh;
                    } else |_| {}
                }
            }
        }
    }.run;

    var threads: [4]std.Thread = undefined;
    for (&threads, 0..) |*t, i| {
        t.* = try std.Thread.spawn(.{}, workerFn, .{WorkerCtx{
            .alloc = prof.allocator(),
            .tid = i,
        }});
    }
    for (threads) |t| t.join();

    const st = prof.stats();
    try testing.expectEqual(@as(i64, 0), st.inuse_objects);
    try testing.expectEqual(@as(i64, 0), st.inuse_space);
    try testing.expect(st.alloc_objects > 0);
    try testing.expect(st.alloc_space > 0);
}

test "AllocProfiler sampled mode resize/remap avoids overflow and O(len/rate) spin" {
    const gpa = testing.allocator;

    var prof = pprof.AllocProfiler.init(gpa, .{
        .sample_rate = 64,
        .seed = 1,
        .symbolize = false,
    });
    defer prof.deinit();
    const alloc = prof.allocator();

    // Allocate many small 8B blocks so at least one is sampled with weight ~8, then grow it to 64 KiB.
    var bufs: [32][]u8 = undefined;
    var count: usize = 0;
    defer {
        for (bufs[0..count]) |b| alloc.free(b);
    }
    while (count < bufs.len) : (count += 1) {
        bufs[count] = try alloc.alloc(u8, 8);
    }
    for (&bufs) |*b| {
        b.* = try alloc.realloc(b.*, 64 * 1024);
    }

    // Also perform a 1 MiB allocation with sample_rate = 64 to verify O(1) interval reset
    // (previously spun ~16,384 iterations under mutex).
    const big = try alloc.alloc(u8, 1024 * 1024);
    defer alloc.free(big);

    const st = prof.stats();
    try testing.expect(st.inuse_space > 0);
    // Total actual live memory is 32 * 64 KiB + 1 MiB = 3 MiB.
    // Without weight-amplification fix, sampled 8B->64KiB would attribute 8x (up to ~16 MiB+).
    try testing.expect(st.inuse_space < 8 * 1024 * 1024);
}

test "walkFramePointers rejects adversarial frame pointers safely" {
    var pcs: [8]usize = @splat(0);
    const dummy_pc: usize = 0x0000_0000_0040_1234;
    const dummy_sp: usize = 0x0000_7fff_0000_1000;

    // 1. Null / low-page FP.
    try testing.expectEqual(@as(usize, 1), pprof.walkFramePointers(dummy_pc, 0, dummy_sp, &pcs));
    try testing.expectEqual(dummy_pc, pcs[0]);

    // 2. Wraparound near maxInt(usize).
    try testing.expectEqual(@as(usize, 1), pprof.walkFramePointers(dummy_pc, std.math.maxInt(usize) - 7, dummy_sp, &pcs));

    // 3. Non-canonical / kernel-space address on 64-bit.
    if (@sizeOf(usize) == 8) {
        try testing.expectEqual(@as(usize, 1), pprof.walkFramePointers(dummy_pc, 0x0000_8000_0000_0000, dummy_sp, &pcs));
        try testing.expectEqual(@as(usize, 1), pprof.walkFramePointers(dummy_pc, 0xffff_8000_0000_0000, dummy_sp, &pcs));
    }

    // 4. FP below SP.
    try testing.expectEqual(@as(usize, 1), pprof.walkFramePointers(dummy_pc, dummy_sp - 64, dummy_sp, &pcs));

    // 5. FP too far above SP (>= 4 MiB).
    try testing.expectEqual(@as(usize, 1), pprof.walkFramePointers(dummy_pc, dummy_sp + 4 * 1024 * 1024, dummy_sp, &pcs));

    // 6. Misaligned FP.
    try testing.expectEqual(@as(usize, 1), pprof.walkFramePointers(dummy_pc, dummy_sp + 3, dummy_sp, &pcs));
}

test "PIE load bias and checked ELF bounds helpers reject overflow and foreign mappings" {
    const gpa = testing.allocator;

    // Overflow-safe ELF table bounds checks.
    try testing.expect(pprof.checkedElfTableRange(std.math.maxInt(u64) - 8, 2, 16, 4096) == null);
    try testing.expect(pprof.checkedElfTableRange(64, std.math.maxInt(u64), 64, 4096) == null);
    try testing.expect(pprof.checkedElfTableRange(4000, 2, 64, 4096) == null);
    const valid_range = pprof.checkedElfTableRange(64, 4, 56, 4096).?;
    try testing.expectEqual(@as(usize, 64), valid_range.start);
    try testing.expectEqual(@as(usize, 288), valid_range.end);

    // PIE load_bias must match only the exe mapping whose file range covers ph.offset,
    // ignoring earlier shared-library mappings and handling non-zero ph.offset / ph.vaddr.
    var builder = try pprof.ProfileBuilder.init(gpa);
    defer builder.deinit();

    _ = try builder.addMapping(0x7f00_0000_1000, 0x7f00_0001_0000, 0x1000, "/usr/lib/libc.so.6");
    _ = try builder.addMapping(0x5555_5555_6000, 0x5555_5556_6000, 0x1000, "/app/my_pie_bin");

    // PT_LOAD (X) with ph.offset = 0x1234, ph.vaddr = 0x2234 -> base = (0x5555_5555_6000 - 0x1000) - (0x2234 - 0x1234) = 0x5555_5555_4000.
    const bias = pprof.computePieLoadBias(&builder, "/app/my_pie_bin", 0x2234, 0x1234);
    try testing.expectEqual(@as(?u64, 0x5555_5555_4000), bias);

    // Non-matching exe path must return null.
    try testing.expectEqual(@as(?u64, null), pprof.computePieLoadBias(&builder, "/app/other_bin", 0x2234, 0x1234));
}

test "CpuProfile.isSupported reports native support across all 7 OS targets" {
    const supported = [_]std.Target.Os.Tag{
        .linux,
        .macos,
        .windows,
        .freebsd,
        .netbsd,
        .openbsd,
        .dragonfly,
    };
    for (supported) |tag| {
        try testing.expect(pprof.CpuProfile.isOsSupported(tag));
    }

    const unsupported = [_]std.Target.Os.Tag{
        .wasi,
        .freestanding,
        .haiku,
    };
    for (unsupported) |tag| {
        try testing.expect(!pprof.CpuProfile.isOsSupported(tag));
    }

    try testing.expectEqual(pprof.CpuProfile.isOsSupported(builtin.os.tag), pprof.CpuProfile.isSupported());
}

test "WinThreadTracker evicts dead threads, avoids mod-256 livelock, handles recycled TIDs and >256 live threads" {
    var tracker: pprof.WinThreadTracker = .{};

    // 1. Basic seeding, idle skipping, and active sampling.
    try testing.expect(!tracker.shouldSample(4, 1000, 1)); // seed on tick 1
    try testing.expect(!tracker.shouldSample(4, 1000, 2)); // idle on tick 2
    try testing.expect(tracker.shouldSample(4, 2500, 3)); // active on tick 3

    // 2. Recycled TID with smaller CPU work counter must skip on first sight, then sample once advancing.
    try testing.expect(!tracker.shouldSample(4, 120, 4)); // recycled (120 < 2500): reset baseline, skip
    try testing.expect(!tracker.shouldSample(4, 120, 5)); // still idle at new baseline
    try testing.expect(tracker.shouldSample(4, 400, 6)); // advanced (400 > 120): sample!

    // 3. Dead-thread eviction + multiples-of-4 mod-256 collision (no livelock!).
    // Fill all 256 slots with short-lived threads on tick 10 (all multiples of 4).
    var t_dead: pprof.WinThreadTracker = .{};
    var i: u32 = 0;
    while (i < 256) : (i += 1) {
        const dead_tid: u32 = 1000 + i * 4;
        try testing.expect(!t_dead.shouldSample(dead_tid, 500, 10));
    }
    try testing.expectEqual(@as(usize, 256), t_dead.len);

    // On tick 11, all 256 old threads have exited. Two new threads whose TIDs collide mod 256
    // (100 % 256 == 100 and 356 % 256 == 100, both multiples of 4) must BOTH evict stale
    // entries and be sampled on tick 12 with zero livelock.
    try testing.expect(!t_dead.shouldSample(100, 1000, 11)); // evicts stale slot, seeds
    try testing.expect(!t_dead.shouldSample(356, 2000, 11)); // evicts another stale slot, seeds
    try testing.expect(t_dead.shouldSample(100, 1500, 12)); // sampled!
    try testing.expect(t_dead.shouldSample(356, 2800, 12)); // sampled too — zero collision livelock!

    // 4. >256 simultaneously active threads on the SAME tick must NOT thrash-evict live slots.
    var t_crowd: pprof.WinThreadTracker = .{};
    i = 0;
    while (i < 256) : (i += 1) {
        try testing.expect(!t_crowd.shouldSample(4 + i * 4, 100, 20)); // seed 256 live threads on tick 20
    }
    // 257th and 258th threads on the same tick 20:
    try testing.expect(t_crowd.shouldSample(4 + 256 * 4, 500, 20)); // cur_work > 0 -> sample without evicting
    try testing.expect(!t_crowd.shouldSample(4 + 257 * 4, 0, 20)); // cur_work == 0 -> skip without evicting

    // Verify all 256 originally tracked threads remain intact on tick 21 (sampled immediately on progress).
    i = 0;
    while (i < 256) : (i += 1) {
        try testing.expect(t_crowd.shouldSample(4 + i * 4, 250, 21));
    }
}

test "walkFramePointersBounded enforces explicit stack bounds on synthetic stack" {
    // Build a synthetic 3-frame stack chain:
    //   frame 0 @ idx 0: prev_fp = &stack[4], ret_addr = 0x402001
    //   frame 1 @ idx 4: prev_fp = &stack[8], ret_addr = 0x403001
    //   frame 2 @ idx 8: prev_fp = 0 (end),   ret_addr = 0x404001
    var stack: [12]usize = @splat(0);
    const base_addr = @intFromPtr(&stack[0]);
    const end_addr = base_addr + @sizeOf(@TypeOf(stack));
    const fp0 = @intFromPtr(&stack[0]);
    const fp1 = @intFromPtr(&stack[4]);
    const fp2 = @intFromPtr(&stack[8]);

    stack[0] = fp1;
    stack[1] = 0x402001;
    stack[4] = fp2;
    stack[5] = 0x403001;
    stack[8] = 0;
    stack[9] = 0x404001;

    var pcs: [8]usize = @splat(0);
    const depth = pprof.walkFramePointersBounded(0x401000, fp0, fp0, base_addr, end_addr, &pcs);
    if (!builtin.omit_frame_pointer and (builtin.cpu.arch == .x86_64 or builtin.cpu.arch == .x86 or builtin.cpu.arch == .aarch64)) {
        try testing.expectEqual(@as(usize, 4), depth);
        try testing.expectEqual(@as(usize, 0x401000), pcs[0]);
        try testing.expectEqual(@as(usize, 0x402000), pcs[1]);
        try testing.expectEqual(@as(usize, 0x403000), pcs[2]);
        try testing.expectEqual(@as(usize, 0x404000), pcs[3]);
    } else {
        try testing.expectEqual(@as(usize, 1), depth);
        try testing.expectEqual(@as(usize, 0x401000), pcs[0]);
    }

    // Tight stack_hi that excludes frame 2 (only frames 0 and 1 fit inside [base_addr, fp2)).
    const tight_depth = pprof.walkFramePointersBounded(0x401000, fp0, fp0, base_addr, fp2, &pcs);
    if (!builtin.omit_frame_pointer and (builtin.cpu.arch == .x86_64 or builtin.cpu.arch == .x86 or builtin.cpu.arch == .aarch64)) {
        try testing.expectEqual(@as(usize, 3), tight_depth);
        try testing.expectEqual(@as(usize, 0x401000), pcs[0]);
        try testing.expectEqual(@as(usize, 0x402000), pcs[1]);
        try testing.expectEqual(@as(usize, 0x403000), pcs[2]);
    }

    // Inverted bounds (stack_hi <= stack_lo) must refuse dereference and return first_pc only.
    const inv_depth = pprof.walkFramePointersBounded(0x401000, fp0, fp0, end_addr, base_addr, &pcs);
    try testing.expectEqual(@as(usize, 1), inv_depth);
    try testing.expectEqual(@as(usize, 0x401000), pcs[0]);

    // FP outside [stack_lo, stack_hi) must refuse dereference and return first_pc only.
    const oob_depth = pprof.walkFramePointersBounded(0x401000, fp0, fp0, fp1, end_addr, &pcs);
    try testing.expectEqual(@as(usize, 1), oob_depth);
    try testing.expectEqual(@as(usize, 0x401000), pcs[0]);
}

test "parseElf64Symbols resolves functions with load_bias and rejects truncated ELF" {
    const gpa = testing.allocator;

    // Build a minimal valid ELF64 with 3 sections: null (0), .strtab (1), .symtab (2).
    const strtab = "\x00alphaFunc\x00betaFunc\x00notAFunc\x00";
    const ehdr_size = @sizeOf(std.elf.Elf64.Ehdr);
    const shdr_size = @sizeOf(std.elf.Elf64.Shdr);
    const sym_size = @sizeOf(std.elf.Elf64.Sym);

    const strtab_off: usize = ehdr_size;
    const symtab_off: usize = std.mem.alignForward(usize, strtab_off + strtab.len, 8);
    const num_syms: usize = 4;
    const shdr_off: usize = symtab_off + num_syms * sym_size;
    const total_len: usize = shdr_off + 3 * shdr_size;

    const buf = try gpa.alloc(u8, total_len);
    defer gpa.free(buf);
    @memset(buf, 0);

    var ehdr: std.elf.Elf64.Ehdr = std.mem.zeroes(std.elf.Elf64.Ehdr);
    ehdr.ident.magic = std.elf.MAGIC.*;
    ehdr.ident.class = .@"64";
    ehdr.ident.data = .@"2LSB";
    ehdr.ident.version = 1;
    ehdr.type = .DYN;
    ehdr.shoff = shdr_off;
    ehdr.shentsize = shdr_size;
    ehdr.shnum = 3;
    @memcpy(buf[0..ehdr_size], std.mem.asBytes(&ehdr));

    @memcpy(buf[strtab_off..][0..strtab.len], strtab);

    // Sym 1: alphaFunc [0x1000, 0x1080) STT_FUNC
    // Sym 2: betaFunc  [0x2000, 0x2100) STT_FUNC
    // Sym 3: notAFunc  [0x3000, 0x3040) STT_OBJECT (must be ignored)
    var syms_raw: [num_syms]std.elf.Elf64.Sym = @splat(std.mem.zeroes(std.elf.Elf64.Sym));
    syms_raw[1].name = 1;
    syms_raw[1].info = .{ .type = .FUNC, .bind = .GLOBAL };
    syms_raw[1].value = 0x1000;
    syms_raw[1].size = 0x80;

    syms_raw[2].name = 11;
    syms_raw[2].info = .{ .type = .FUNC, .bind = .GLOBAL };
    syms_raw[2].value = 0x2000;
    syms_raw[2].size = 0x100;

    syms_raw[3].name = 20;
    syms_raw[3].info = .{ .type = .OBJECT, .bind = .GLOBAL };
    syms_raw[3].value = 0x3000;
    syms_raw[3].size = 0x40;
    @memcpy(buf[symtab_off..][0 .. num_syms * sym_size], std.mem.sliceAsBytes(&syms_raw));

    var shdrs: [3]std.elf.Elf64.Shdr = @splat(std.mem.zeroes(std.elf.Elf64.Shdr));
    shdrs[1].type = .STRTAB;
    shdrs[1].offset = strtab_off;
    shdrs[1].size = strtab.len;

    shdrs[2].type = .SYMTAB;
    shdrs[2].offset = symtab_off;
    shdrs[2].size = num_syms * sym_size;
    shdrs[2].entsize = sym_size;
    shdrs[2].link = 1;
    @memcpy(buf[shdr_off..][0 .. 3 * shdr_size], std.mem.sliceAsBytes(&shdrs));

    var parsed: std.ArrayList(pprof.SymbolEntry) = .empty;
    defer parsed.deinit(gpa);

    const load_bias: u64 = 0x5555_0000_0000;
    try pprof.parseElf64Symbols(gpa, buf, load_bias, &parsed);
    try testing.expectEqual(@as(usize, 2), parsed.items.len);
    try testing.expectEqualStrings("alphaFunc", pprof.lookupSymbol(parsed.items, load_bias + 0x1020).?);
    try testing.expectEqualStrings("betaFunc", pprof.lookupSymbol(parsed.items, load_bias + 0x20ff).?);
    try testing.expectEqual(@as(?[]const u8, null), pprof.lookupSymbol(parsed.items, load_bias + 0x1080));
    try testing.expectEqual(@as(?[]const u8, null), pprof.lookupSymbol(parsed.items, load_bias + 0x3010));

    // Truncated ELF must cleanly return zero symbols without panicking.
    var bad: std.ArrayList(pprof.SymbolEntry) = .empty;
    defer bad.deinit(gpa);
    try pprof.parseElf64Symbols(gpa, buf[0..16], 0, &bad);
    try testing.expectEqual(@as(usize, 0), bad.items.len);
}

test "parseMachO64Symbols resolves slid symbols, strips underscore, filters stabs, rejects corrupt" {
    const gpa = testing.allocator;

    const hdr_size = @sizeOf(std.macho.mach_header_64);
    const seg_size = @sizeOf(std.macho.segment_command_64);
    const symcmd_size = @sizeOf(std.macho.symtab_command);
    const nlist_size = @sizeOf(std.macho.nlist_64);

    // String table: NUL, "_hotKernel", "_coldHelper", "_aliasKernel", "debug.c"
    const strtab = "\x00_hotKernel\x00_coldHelper\x00_aliasKernel\x00debug.c\x00";
    const nsyms: usize = 5;
    const symoff: usize = hdr_size + seg_size + symcmd_size;
    const stroff: usize = symoff + nsyms * nlist_size;
    const total_len: usize = stroff + strtab.len;

    const buf = try gpa.alloc(u8, total_len);
    defer gpa.free(buf);
    @memset(buf, 0);

    var hdr: std.macho.mach_header_64 = std.mem.zeroes(std.macho.mach_header_64);
    hdr.magic = std.macho.MH_MAGIC_64;
    hdr.cputype = std.macho.CPU_TYPE_ARM64;
    hdr.filetype = std.macho.MH_EXECUTE;
    hdr.ncmds = 2;
    hdr.sizeofcmds = seg_size + symcmd_size;
    @memcpy(buf[0..hdr_size], std.mem.asBytes(&hdr));

    var seg: std.macho.segment_command_64 = std.mem.zeroes(std.macho.segment_command_64);
    seg.cmd = .SEGMENT_64;
    seg.cmdsize = seg_size;
    @memcpy(seg.segname[0..6], "__TEXT");
    seg.vmaddr = 0x1_0000_0000;
    seg.vmsize = 0x1_0000;
    seg.initprot = .{ .READ = true, .EXEC = true };
    @memcpy(buf[hdr_size..][0..seg_size], std.mem.asBytes(&seg));

    var symcmd: std.macho.symtab_command = .{
        .cmd = .SYMTAB,
        .cmdsize = symcmd_size,
        .symoff = @intCast(symoff),
        .nsyms = @intCast(nsyms),
        .stroff = @intCast(stroff),
        .strsize = @intCast(strtab.len),
    };
    @memcpy(buf[hdr_size + seg_size ..][0..symcmd_size], std.mem.asBytes(&symcmd));

    var nlists: [nsyms]std.macho.nlist_64 = @splat(std.mem.zeroes(std.macho.nlist_64));
    // 0: _coldHelper at 0x1_0000_4000 (N_SECT | N_EXT)
    nlists[0].n_strx = 12;
    nlists[0].n_type = @bitCast(@as(u8, std.macho.N_SECT | std.macho.N_EXT));
    nlists[0].n_sect = 1;
    nlists[0].n_value = 0x1_0000_4000;

    // 1: _hotKernel at 0x1_0000_1000 (out-of-order to verify sorting)
    nlists[1].n_strx = 1;
    nlists[1].n_type = @bitCast(@as(u8, std.macho.N_SECT | std.macho.N_EXT));
    nlists[1].n_sect = 1;
    nlists[1].n_value = 0x1_0000_1000;

    // 2: N_STAB debug entry at 0x1_0000_1004 (MUST be ignored!)
    nlists[2].n_strx = 37;
    nlists[2].n_type = @bitCast(@as(u8, 0x64)); // N_SO stab
    nlists[2].n_sect = 1;
    nlists[2].n_value = 0x1_0000_1004;

    // 3: undefined external (N_UNDF, MUST be ignored!)
    nlists[3].n_strx = 1;
    nlists[3].n_type = @bitCast(@as(u8, std.macho.N_UNDF | std.macho.N_EXT));
    nlists[3].n_value = 0x1_0000_2000;

    // 4: alias sharing address with _hotKernel (0x1_0000_1000)
    nlists[4].n_strx = 24;
    nlists[4].n_type = @bitCast(@as(u8, std.macho.N_SECT));
    nlists[4].n_sect = 1;
    nlists[4].n_value = 0x1_0000_1000;

    @memcpy(buf[symoff..][0 .. nsyms * nlist_size], std.mem.sliceAsBytes(&nlists));
    @memcpy(buf[stroff..][0..strtab.len], strtab);

    var syms: std.ArrayList(pprof.SymbolEntry) = .empty;
    defer syms.deinit(gpa);

    const slide: i64 = 0x0002_0000;
    try pprof.parseMachO64Symbols(gpa, buf, slide, &syms);
    try testing.expectEqual(@as(usize, 3), syms.items.len);

    // Address inside _hotKernel (with ASLR slide applied, leading '_' stripped).
    const resolved_hot = pprof.lookupSymbol(syms.items, 0x1_0002_1040).?;
    try testing.expect(std.mem.eql(u8, resolved_hot, "hotKernel") or std.mem.eql(u8, resolved_hot, "aliasKernel"));
    try testing.expectEqualStrings("coldHelper", pprof.lookupSymbol(syms.items, 0x1_0002_5000).?);
    // Past __TEXT end (0x1_0003_0000) must NOT falsely match coldHelper.
    try testing.expectEqual(@as(?[]const u8, null), pprof.lookupSymbol(syms.items, 0x1_0003_1000));

    // Verify integration with ProfileBuilder + formatTop.
    var builder = try pprof.ProfileBuilder.init(gpa);
    defer builder.deinit();
    try builder.addSampleType("samples", "count");
    const map_id = try builder.addMapping(0x1_0002_0000, 0x1_0003_0000, 0, "/usr/local/bin/demo_macho");
    const fn_id = try builder.addFunction(resolved_hot, resolved_hot, "", 0);
    const loc_id = try builder.addLocation(map_id, 0x1_0002_1040, fn_id, 0);
    try builder.addSample(&.{loc_id}, &.{42});
    var prof = try builder.finish();
    defer prof.deinit();
    var top_out: std.Io.Writer.Allocating = .init(gpa);
    defer top_out.deinit();
    try prof.formatTop(&top_out.writer, 5);
    try testing.expect(std.mem.indexOf(u8, top_out.written(), resolved_hot) != null);

    // Truncated / zero-cmdsize corrupt Mach-O must cleanly yield zero symbols.
    var bad: std.ArrayList(pprof.SymbolEntry) = .empty;
    defer bad.deinit(gpa);
    try pprof.parseMachO64Symbols(gpa, buf[0..20], 0, &bad);
    try testing.expectEqual(@as(usize, 0), bad.items.len);
}

test "parsePeCoffSymbols resolves COFF symtab (short + long names) and PE Export Directory fallback" {
    const gpa = testing.allocator;

    // --- Case 1: PE32+ with COFF symbol table (inline short name + long string-table name) ---
    {
        const pe_off: usize = 0x80;
        const coff_off: usize = pe_off + 4;
        const opt_off: usize = coff_off + 20;
        const opt_size: usize = 240; // standard PE32+ optional header with 16 data directories
        const sec_off: usize = opt_off + opt_size;
        const sym_off: usize = sec_off + 40; // 1 section header (.text)
        const num_syms: usize = 4; // .text (with 1 aux) + shortFn + longFunctionNameWin
        const strtab_off: usize = sym_off + num_syms * 18;
        const long_name = "longFunctionNameWin";
        const strtab_len: usize = 4 + long_name.len + 1;
        const total_len: usize = strtab_off + strtab_len;

        const buf = try gpa.alloc(u8, total_len);
        defer gpa.free(buf);
        @memset(buf, 0);

        // DOS header + e_lfanew
        buf[0] = 'M';
        buf[1] = 'Z';
        std.mem.writeInt(u32, buf[0x3c..0x40], @intCast(pe_off), .little);
        @memcpy(buf[pe_off..][0..4], "PE\x00\x00");

        // COFF Header
        std.mem.writeInt(u16, buf[coff_off + 0 ..][0..2], 0x8664, .little); // AMD64
        std.mem.writeInt(u16, buf[coff_off + 2 ..][0..2], 1, .little); // NumberOfSections
        std.mem.writeInt(u32, buf[coff_off + 8 ..][0..4], @intCast(sym_off), .little);
        std.mem.writeInt(u32, buf[coff_off + 12 ..][0..4], @intCast(num_syms), .little);
        std.mem.writeInt(u16, buf[coff_off + 16 ..][0..2], @intCast(opt_size), .little);

        // Optional Header (PE32+)
        std.mem.writeInt(u16, buf[opt_off + 0 ..][0..2], 0x20b, .little);
        std.mem.writeInt(u64, buf[opt_off + 24 ..][0..8], 0x1_4000_0000, .little); // ImageBase
        std.mem.writeInt(u32, buf[opt_off + 56 ..][0..4], 0x1_0000, .little); // SizeOfImage
        std.mem.writeInt(u32, buf[opt_off + 108 ..][0..4], 16, .little); // NumberOfRvaAndSizes

        // Section 1: .text (RVA 0x1000, VSize 0x4000, EXEC)
        @memcpy(buf[sec_off..][0..5], ".text");
        std.mem.writeInt(u32, buf[sec_off + 8 ..][0..4], 0x4000, .little); // VirtualSize
        std.mem.writeInt(u32, buf[sec_off + 12 ..][0..4], 0x1000, .little); // VirtualAddress
        std.mem.writeInt(u32, buf[sec_off + 36 ..][0..4], 0x6000_0020, .little); // CODE|EXEC|READ

        // Sym 0: ".text" section symbol with 1 aux record (MUST be skipped!)
        @memcpy(buf[sym_off + 0 ..][0..5], ".text");
        std.mem.writeInt(u32, buf[sym_off + 8 ..][0..4], 0, .little);
        std.mem.writeInt(i16, buf[sym_off + 12 ..][0..2], 1, .little);
        buf[sym_off + 16] = 3; // STATIC
        buf[sym_off + 17] = 1; // 1 aux symbol (Sym 1)

        // Sym 2: "shortFn" inline short name at offset 0x100 in .text (RVA 0x1100)
        const s2 = sym_off + 2 * 18;
        @memcpy(buf[s2..][0..7], "shortFn");
        std.mem.writeInt(u32, buf[s2 + 8 ..][0..4], 0x100, .little);
        std.mem.writeInt(i16, buf[s2 + 12 ..][0..2], 1, .little);
        std.mem.writeInt(u16, buf[s2 + 14 ..][0..2], 0x20, .little); // DT_FUNCTION
        buf[s2 + 16] = 2; // EXTERNAL

        // Sym 3: long name in string table at offset 0x400 in .text (RVA 0x1400)
        const s3 = sym_off + 3 * 18;
        std.mem.writeInt(u32, buf[s3 + 4 ..][0..4], 4, .little); // offset 4 in string table
        std.mem.writeInt(u32, buf[s3 + 8 ..][0..4], 0x400, .little);
        std.mem.writeInt(i16, buf[s3 + 12 ..][0..2], 1, .little);
        std.mem.writeInt(u16, buf[s3 + 14 ..][0..2], 0x20, .little);
        buf[s3 + 16] = 2;

        // COFF string table
        std.mem.writeInt(u32, buf[strtab_off..][0..4], @intCast(strtab_len), .little);
        @memcpy(buf[strtab_off + 4 ..][0..long_name.len], long_name);

        var syms: std.ArrayList(pprof.SymbolEntry) = .empty;
        defer syms.deinit(gpa);

        // Pass relocated runtime_image_base (ASLR!) different from preferred ImageBase.
        const runtime_base: u64 = 0x7ff7_1000_0000;
        try pprof.parsePeCoffSymbols(gpa, buf, runtime_base, &syms);
        try testing.expectEqual(@as(usize, 2), syms.items.len);
        try testing.expectEqualStrings("shortFn", pprof.lookupSymbol(syms.items, runtime_base + 0x1150).?);
        try testing.expectEqualStrings("longFunctionNameWin", pprof.lookupSymbol(syms.items, runtime_base + 0x1420).?);
        try testing.expectEqual(@as(?[]const u8, null), pprof.lookupSymbol(syms.items, runtime_base + 0x2_0000));
    }

    // --- Case 2: Stripped PE32+ with Export Directory fallback ---
    {
        const pe_off: usize = 0x80;
        const coff_off: usize = pe_off + 4;
        const opt_off: usize = coff_off + 20;
        const opt_size: usize = 240;
        const sec_off: usize = opt_off + opt_size;
        const rdata_file_off: usize = 0x400;
        const rdata_rva: u32 = 0x2000;
        const total_len: usize = 0x600;

        const buf = try gpa.alloc(u8, total_len);
        defer gpa.free(buf);
        @memset(buf, 0);

        buf[0] = 'M';
        buf[1] = 'Z';
        std.mem.writeInt(u32, buf[0x3c..0x40], @intCast(pe_off), .little);
        @memcpy(buf[pe_off..][0..4], "PE\x00\x00");

        std.mem.writeInt(u16, buf[coff_off + 0 ..][0..2], 0x8664, .little);
        std.mem.writeInt(u16, buf[coff_off + 2 ..][0..2], 1, .little);
        std.mem.writeInt(u16, buf[coff_off + 16 ..][0..2], @intCast(opt_size), .little);

        std.mem.writeInt(u16, buf[opt_off + 0 ..][0..2], 0x20b, .little);
        std.mem.writeInt(u64, buf[opt_off + 24 ..][0..8], 0x1_8000_0000, .little);
        std.mem.writeInt(u32, buf[opt_off + 56 ..][0..4], 0x1_0000, .little);
        std.mem.writeInt(u32, buf[opt_off + 108 ..][0..4], 16, .little);
        // Export Directory RVA = 0x2000, Size = 0x100
        std.mem.writeInt(u32, buf[opt_off + 112 ..][0..4], rdata_rva, .little);
        std.mem.writeInt(u32, buf[opt_off + 116 ..][0..4], 0x100, .little);

        // Section 1: .rdata mapped at RVA 0x2000, file offset 0x400, size 0x200
        @memcpy(buf[sec_off..][0..6], ".rdata");
        std.mem.writeInt(u32, buf[sec_off + 8 ..][0..4], 0x200, .little);
        std.mem.writeInt(u32, buf[sec_off + 12 ..][0..4], rdata_rva, .little);
        std.mem.writeInt(u32, buf[sec_off + 16 ..][0..4], 0x200, .little); // SizeOfRawData
        std.mem.writeInt(u32, buf[sec_off + 20 ..][0..4], @intCast(rdata_file_off), .little);

        // ExportDirectoryTable (40 bytes) at rdata_file_off (RVA 0x2000):
        //   2 entries: ordinal 0 -> RVA 0x1200 ("exportedCompute"), ordinal 1 -> RVA 0x2090 (forwarded, MUST skip)
        const edt = rdata_file_off;
        std.mem.writeInt(u32, buf[edt + 16 ..][0..4], 1, .little); // ordinal_base
        std.mem.writeInt(u32, buf[edt + 20 ..][0..4], 2, .little); // number_of_entries
        std.mem.writeInt(u32, buf[edt + 24 ..][0..4], 2, .little); // number_of_names
        std.mem.writeInt(u32, buf[edt + 28 ..][0..4], rdata_rva + 0x40, .little); // EAT RVA
        std.mem.writeInt(u32, buf[edt + 32 ..][0..4], rdata_rva + 0x50, .little); // NamePtrs RVA
        std.mem.writeInt(u32, buf[edt + 36 ..][0..4], rdata_rva + 0x60, .little); // Ordinals RVA

        // EAT at +0x40: [0x1200, 0x2090 (forwarded inside export dir)]
        std.mem.writeInt(u32, buf[edt + 0x40 ..][0..4], 0x1200, .little);
        std.mem.writeInt(u32, buf[edt + 0x44 ..][0..4], rdata_rva + 0x90, .little);

        // NamePtrs at +0x50
        std.mem.writeInt(u32, buf[edt + 0x50 ..][0..4], rdata_rva + 0x70, .little);
        std.mem.writeInt(u32, buf[edt + 0x54 ..][0..4], rdata_rva + 0x84, .little);

        // Ordinals at +0x60
        std.mem.writeInt(u16, buf[edt + 0x60 ..][0..2], 0, .little);
        std.mem.writeInt(u16, buf[edt + 0x62 ..][0..2], 1, .little);

        // Names at +0x70 and +0x84
        @memcpy(buf[edt + 0x70 ..][0..15], "exportedCompute");
        @memcpy(buf[edt + 0x84 ..][0..9], "fwdExport");
        @memcpy(buf[edt + 0x90 ..][0..12], "KERNEL32.Foo");

        var syms: std.ArrayList(pprof.SymbolEntry) = .empty;
        defer syms.deinit(gpa);

        // runtime_image_base == 0 falls back to preferred ImageBase (0x1_8000_0000).
        try pprof.parsePeCoffSymbols(gpa, buf, 0, &syms);
        try testing.expectEqual(@as(usize, 1), syms.items.len);
        try testing.expectEqualStrings("exportedCompute", pprof.lookupSymbol(syms.items, 0x1_8000_1280).?);

        // Corrupt / truncated PE must cleanly yield zero symbols.
        var bad: std.ArrayList(pprof.SymbolEntry) = .empty;
        defer bad.deinit(gpa);
        try pprof.parsePeCoffSymbols(gpa, buf[0..12], 0, &bad);
        try testing.expectEqual(@as(usize, 0), bad.items.len);
    }
}

test "parseElf64Symbols rejects adversarial entsize > maxInt(u32) and out-of-range sh.link" {
    const gpa = testing.allocator;

    const ehdr_size = @sizeOf(std.elf.Elf64.Ehdr);
    const shdr_size = @sizeOf(std.elf.Elf64.Shdr);
    const sym_size = @sizeOf(std.elf.Elf64.Sym);
    const strtab = "\x00badSym\x00";
    const strtab_off: usize = ehdr_size;
    const symtab_off: usize = std.mem.alignForward(usize, strtab_off + strtab.len, 8);
    const shdr_off: usize = symtab_off + 2 * sym_size;
    const total_len: usize = shdr_off + 3 * shdr_size;

    const buf = try gpa.alloc(u8, total_len);
    defer gpa.free(buf);
    @memset(buf, 0);

    var ehdr: std.elf.Elf64.Ehdr = std.mem.zeroes(std.elf.Elf64.Ehdr);
    ehdr.ident.magic = std.elf.MAGIC.*;
    ehdr.ident.class = .@"64";
    ehdr.ident.data = .@"2LSB";
    ehdr.ident.version = 1;
    ehdr.type = .DYN;
    ehdr.shoff = shdr_off;
    ehdr.shentsize = shdr_size;
    ehdr.shnum = 3;
    @memcpy(buf[0..ehdr_size], std.mem.asBytes(&ehdr));
    @memcpy(buf[strtab_off..][0..strtab.len], strtab);

    // Case 1: sh.entsize exceeds maxInt(u32) (would panic @intCast on 32-bit targets).
    var shdrs: [3]std.elf.Elf64.Shdr = @splat(std.mem.zeroes(std.elf.Elf64.Shdr));
    shdrs[1].type = .STRTAB;
    shdrs[1].offset = strtab_off;
    shdrs[1].size = strtab.len;

    shdrs[2].type = .SYMTAB;
    shdrs[2].offset = symtab_off;
    shdrs[2].size = 2 * sym_size;
    shdrs[2].entsize = @as(u64, std.math.maxInt(u32)) + 64;
    shdrs[2].link = 1;
    @memcpy(buf[shdr_off..][0 .. 3 * shdr_size], std.mem.sliceAsBytes(&shdrs));

    var syms: std.ArrayList(pprof.SymbolEntry) = .empty;
    defer syms.deinit(gpa);
    try pprof.parseElf64Symbols(gpa, buf, 0, &syms);
    try testing.expectEqual(@as(usize, 0), syms.items.len);

    // Case 2: sh.link >= ehdr.shnum must be skipped safely.
    shdrs[2].entsize = sym_size;
    shdrs[2].link = 99;
    @memcpy(buf[shdr_off..][0 .. 3 * shdr_size], std.mem.sliceAsBytes(&shdrs));
    try pprof.parseElf64Symbols(gpa, buf, 0, &syms);
    try testing.expectEqual(@as(usize, 0), syms.items.len);
}

test "parseMachO64Symbols handles fat universal binary, __DATA exclusion, negative slide, zero cmdsize, and multi-module append" {
    const gpa = testing.allocator;

    const hdr_size = @sizeOf(std.macho.mach_header_64);
    const seg_size = @sizeOf(std.macho.segment_command_64);
    const symcmd_size = @sizeOf(std.macho.symtab_command);
    const nlist_size = @sizeOf(std.macho.nlist_64);

    // Build a thin Mach-O with __TEXT [0x1_0000_0000, 0x1_0001_0000) and __DATA [0x1_0001_0000, 0x1_0002_0000)
    // containing one __TEXT function (_textFn) and one __DATA global (_dataGlobal, MUST be excluded!).
    const strtab = "\x00_textFn\x00_dataGlobal\x00";
    const nsyms: usize = 2;
    const symoff: usize = hdr_size + 2 * seg_size + symcmd_size;
    const stroff: usize = symoff + nsyms * nlist_size;
    const thin_len: usize = stroff + strtab.len;

    const thin = try gpa.alloc(u8, thin_len);
    defer gpa.free(thin);
    @memset(thin, 0);

    var hdr: std.macho.mach_header_64 = std.mem.zeroes(std.macho.mach_header_64);
    hdr.magic = std.macho.MH_MAGIC_64;
    hdr.cputype = std.macho.CPU_TYPE_X86_64;
    hdr.filetype = std.macho.MH_EXECUTE;
    hdr.ncmds = 3;
    hdr.sizeofcmds = 2 * seg_size + symcmd_size;
    @memcpy(thin[0..hdr_size], std.mem.asBytes(&hdr));

    var text_seg: std.macho.segment_command_64 = std.mem.zeroes(std.macho.segment_command_64);
    text_seg.cmd = .SEGMENT_64;
    text_seg.cmdsize = seg_size;
    @memcpy(text_seg.segname[0..6], "__TEXT");
    text_seg.vmaddr = 0x1_0000_0000;
    text_seg.vmsize = 0x1_0000;
    text_seg.initprot = .{ .READ = true, .EXEC = true };
    @memcpy(thin[hdr_size..][0..seg_size], std.mem.asBytes(&text_seg));

    var data_seg: std.macho.segment_command_64 = std.mem.zeroes(std.macho.segment_command_64);
    data_seg.cmd = .SEGMENT_64;
    data_seg.cmdsize = seg_size;
    @memcpy(data_seg.segname[0..6], "__DATA");
    data_seg.vmaddr = 0x1_0001_0000;
    data_seg.vmsize = 0x1_0000;
    data_seg.initprot = .{ .READ = true, .WRITE = true };
    @memcpy(thin[hdr_size + seg_size ..][0..seg_size], std.mem.asBytes(&data_seg));

    var symcmd: std.macho.symtab_command = .{
        .cmd = .SYMTAB,
        .cmdsize = symcmd_size,
        .symoff = @intCast(symoff),
        .nsyms = @intCast(nsyms),
        .stroff = @intCast(stroff),
        .strsize = @intCast(strtab.len),
    };
    @memcpy(thin[hdr_size + 2 * seg_size ..][0..symcmd_size], std.mem.asBytes(&symcmd));

    var nlists: [nsyms]std.macho.nlist_64 = @splat(std.mem.zeroes(std.macho.nlist_64));
    nlists[0].n_strx = 1; // _textFn inside __TEXT
    nlists[0].n_type = @bitCast(@as(u8, std.macho.N_SECT | std.macho.N_EXT));
    nlists[0].n_sect = 1;
    nlists[0].n_value = 0x1_0000_1000;

    nlists[1].n_strx = 9; // _dataGlobal inside __DATA (must be excluded!)
    nlists[1].n_type = @bitCast(@as(u8, std.macho.N_SECT | std.macho.N_EXT));
    nlists[1].n_sect = 2;
    nlists[1].n_value = 0x1_0001_0040;

    @memcpy(thin[symoff..][0 .. nsyms * nlist_size], std.mem.sliceAsBytes(&nlists));
    @memcpy(thin[stroff..][0..strtab.len], strtab);

    // 1. __DATA exclusion + negative vmaddr_slide + multi-module append preserving prior module's `end`.
    {
        var syms: std.ArrayList(pprof.SymbolEntry) = .empty;
        defer syms.deinit(gpa);

        // Pre-populate a prior module's symbol whose end is 0x5100.
        try syms.append(gpa, .{
            .start = 0x5000,
            .end = 0x5100,
            .name = "priorModFn",
        });

        const neg_slide: i64 = -0x2_0000;
        try pprof.parseMachO64Symbols(gpa, thin, neg_slide, &syms);

        // Only priorModFn + textFn should exist (_dataGlobal must be excluded!).
        try testing.expectEqual(@as(usize, 2), syms.items.len);
        try testing.expectEqualStrings("priorModFn", pprof.lookupSymbol(syms.items, 0x5050).?);
        // Prior module's end (0x5100) must NOT have been clobbered to stretch up to textFn!
        try testing.expectEqual(@as(?[]const u8, null), pprof.lookupSymbol(syms.items, 0x5200));
        // Negative slide: 0x1_0000_1000 - 0x2_0000 = 0x0_fffe_1000, end = 0x0_ffff_0000.
        try testing.expectEqualStrings("textFn", pprof.lookupSymbol(syms.items, 0x0_fffe_1080).?);
        try testing.expectEqual(@as(?[]const u8, null), pprof.lookupSymbol(syms.items, 0x0_ffff_0040));
    }

    // 2. Universal (FAT_MAGIC) binary unwrapping.
    {
        const fat_hdr_size = @sizeOf(std.macho.fat_header);
        const fat_arch_size = @sizeOf(std.macho.fat_arch);
        const slice_off: usize = fat_hdr_size + fat_arch_size;
        const fat = try gpa.alloc(u8, slice_off + thin.len);
        defer gpa.free(fat);
        @memset(fat, 0);

        std.mem.writeInt(u32, fat[0..4], std.macho.FAT_MAGIC, .big);
        std.mem.writeInt(u32, fat[4..8], 1, .big); // nfat_arch = 1
        std.mem.writeInt(i32, fat[fat_hdr_size..][0..4], std.macho.CPU_TYPE_X86_64, .big);
        std.mem.writeInt(u32, fat[fat_hdr_size + 8 ..][0..4], @intCast(slice_off), .big);
        std.mem.writeInt(u32, fat[fat_hdr_size + 12 ..][0..4], @intCast(thin.len), .big);
        @memcpy(fat[slice_off..][0..thin.len], thin);

        var syms: std.ArrayList(pprof.SymbolEntry) = .empty;
        defer syms.deinit(gpa);
        try pprof.parseMachO64Symbols(gpa, fat, 0, &syms);
        try testing.expectEqual(@as(usize, 1), syms.items.len);
        try testing.expectEqualStrings("textFn", pprof.lookupSymbol(syms.items, 0x1_0000_1010).?);
    }

    // 3. Adversarial zero-cmdsize load command must terminate cleanly without hanging.
    {
        const zero_lc = try gpa.dupe(u8, thin);
        defer gpa.free(zero_lc);
        // Zero out cmdsize of the first load command.
        std.mem.writeInt(u32, zero_lc[hdr_size + 4 ..][0..4], 0, .little);

        var syms: std.ArrayList(pprof.SymbolEntry) = .empty;
        defer syms.deinit(gpa);
        try pprof.parseMachO64Symbols(gpa, zero_lc, 0, &syms);
        try testing.expectEqual(@as(usize, 0), syms.items.len);
    }
}

test "parsePeCoffSymbols handles PE32 (0x10b), multi-module Export fallback, and adversarial PE headers" {
    const gpa = testing.allocator;

    // 1. PE32 (32-bit, magic 0x10b) with COFF symbol table + preferred ImageBase.
    {
        const pe_off: usize = 0x80;
        const coff_off: usize = pe_off + 4;
        const opt_off: usize = coff_off + 20;
        const opt_size: usize = 224; // standard PE32 optional header
        const sec_off: usize = opt_off + opt_size;
        const sym_off: usize = sec_off + 40;
        const num_syms: usize = 1;
        const total_len: usize = sym_off + num_syms * 18 + 4;

        const buf = try gpa.alloc(u8, total_len);
        defer gpa.free(buf);
        @memset(buf, 0);

        buf[0] = 'M';
        buf[1] = 'Z';
        std.mem.writeInt(u32, buf[0x3c..0x40], @intCast(pe_off), .little);
        @memcpy(buf[pe_off..][0..4], "PE\x00\x00");

        std.mem.writeInt(u16, buf[coff_off + 0 ..][0..2], 0x014c, .little); // i386
        std.mem.writeInt(u16, buf[coff_off + 2 ..][0..2], 1, .little);
        std.mem.writeInt(u32, buf[coff_off + 8 ..][0..4], @intCast(sym_off), .little);
        std.mem.writeInt(u32, buf[coff_off + 12 ..][0..4], @intCast(num_syms), .little);
        std.mem.writeInt(u16, buf[coff_off + 16 ..][0..2], @intCast(opt_size), .little);

        std.mem.writeInt(u16, buf[opt_off + 0 ..][0..2], 0x10b, .little); // PE32
        std.mem.writeInt(u32, buf[opt_off + 28 ..][0..4], 0x0040_0000, .little); // ImageBase
        std.mem.writeInt(u32, buf[opt_off + 56 ..][0..4], 0x1_0000, .little); // SizeOfImage
        std.mem.writeInt(u32, buf[opt_off + 92 ..][0..4], 16, .little); // NumberOfRvaAndSizes

        @memcpy(buf[sec_off..][0..5], ".text");
        std.mem.writeInt(u32, buf[sec_off + 8 ..][0..4], 0x2000, .little);
        std.mem.writeInt(u32, buf[sec_off + 12 ..][0..4], 0x1000, .little);
        std.mem.writeInt(u32, buf[sec_off + 36 ..][0..4], 0x6000_0020, .little);

        @memcpy(buf[sym_off..][0..7], "pe32Fun");
        std.mem.writeInt(u32, buf[sym_off + 8 ..][0..4], 0x200, .little);
        std.mem.writeInt(i16, buf[sym_off + 12 ..][0..2], 1, .little);
        std.mem.writeInt(u16, buf[sym_off + 14 ..][0..2], 0x20, .little);
        buf[sym_off + 16] = 2;

        var syms: std.ArrayList(pprof.SymbolEntry) = .empty;
        defer syms.deinit(gpa);
        try pprof.parsePeCoffSymbols(gpa, buf, 0, &syms);
        try testing.expectEqual(@as(usize, 1), syms.items.len);
        try testing.expectEqualStrings("pe32Fun", pprof.lookupSymbol(syms.items, 0x0040_1240).?);
        try testing.expectEqual(@as(?[]const u8, null), pprof.lookupSymbol(syms.items, 0x0041_0000));
    }

    // 2. Multi-module append with stripped PE Export Directory fallback + checked image_base + size_of_image overflow.
    {
        const pe_off: usize = 0x80;
        const coff_off: usize = pe_off + 4;
        const opt_off: usize = coff_off + 20;
        const opt_size: usize = 240;
        const sec_off: usize = opt_off + opt_size;
        const rdata_file_off: usize = 0x400;
        const rdata_rva: u32 = 0x2000;
        const total_len: usize = 0x600;

        const buf = try gpa.alloc(u8, total_len);
        defer gpa.free(buf);
        @memset(buf, 0);

        buf[0] = 'M';
        buf[1] = 'Z';
        std.mem.writeInt(u32, buf[0x3c..0x40], @intCast(pe_off), .little);
        @memcpy(buf[pe_off..][0..4], "PE\x00\x00");

        std.mem.writeInt(u16, buf[coff_off + 0 ..][0..2], 0x8664, .little);
        std.mem.writeInt(u16, buf[coff_off + 2 ..][0..2], 1, .little);
        std.mem.writeInt(u16, buf[coff_off + 16 ..][0..2], @intCast(opt_size), .little);

        std.mem.writeInt(u16, buf[opt_off + 0 ..][0..2], 0x20b, .little);
        std.mem.writeInt(u64, buf[opt_off + 24 ..][0..8], 0x1_8000_0000, .little);
        std.mem.writeInt(u32, buf[opt_off + 56 ..][0..4], 0x1_0000, .little);
        std.mem.writeInt(u32, buf[opt_off + 108 ..][0..4], 16, .little);
        std.mem.writeInt(u32, buf[opt_off + 112 ..][0..4], rdata_rva, .little);
        std.mem.writeInt(u32, buf[opt_off + 116 ..][0..4], 0x100, .little);

        @memcpy(buf[sec_off..][0..6], ".rdata");
        std.mem.writeInt(u32, buf[sec_off + 8 ..][0..4], 0x200, .little);
        std.mem.writeInt(u32, buf[sec_off + 12 ..][0..4], rdata_rva, .little);
        std.mem.writeInt(u32, buf[sec_off + 16 ..][0..4], 0x200, .little);
        std.mem.writeInt(u32, buf[sec_off + 20 ..][0..4], @intCast(rdata_file_off), .little);

        const edt = rdata_file_off;
        std.mem.writeInt(u32, buf[edt + 16 ..][0..4], 1, .little);
        std.mem.writeInt(u32, buf[edt + 20 ..][0..4], 1, .little);
        std.mem.writeInt(u32, buf[edt + 24 ..][0..4], 1, .little);
        std.mem.writeInt(u32, buf[edt + 28 ..][0..4], rdata_rva + 0x40, .little);
        std.mem.writeInt(u32, buf[edt + 32 ..][0..4], rdata_rva + 0x50, .little);
        std.mem.writeInt(u32, buf[edt + 36 ..][0..4], rdata_rva + 0x60, .little);
        std.mem.writeInt(u32, buf[edt + 0x40 ..][0..4], 0x1200, .little);
        std.mem.writeInt(u32, buf[edt + 0x50 ..][0..4], rdata_rva + 0x70, .little);
        std.mem.writeInt(u16, buf[edt + 0x60 ..][0..2], 0, .little);
        @memcpy(buf[edt + 0x70 ..][0..11], "secondDllFn");

        var syms: std.ArrayList(pprof.SymbolEntry) = .empty;
        defer syms.deinit(gpa);
        try syms.append(gpa, .{
            .start = 0x2000,
            .end = 0x2100,
            .name = "firstExeFn",
        });

        try pprof.parsePeCoffSymbols(gpa, buf, 0, &syms);
        // Export Directory fallback MUST have fired despite non-empty `syms`!
        try testing.expectEqual(@as(usize, 2), syms.items.len);
        try testing.expectEqualStrings("firstExeFn", pprof.lookupSymbol(syms.items, 0x2080).?);
        // Prior module's end (0x2100) must NOT be clobbered!
        try testing.expectEqual(@as(?[]const u8, null), pprof.lookupSymbol(syms.items, 0x2200));
        try testing.expectEqualStrings("secondDllFn", pprof.lookupSymbol(syms.items, 0x1_8000_1250).?);

        // Adversarial Export Directory OOB ordinal & OOB EAT RVA must not crash.
        std.mem.writeInt(u16, buf[edt + 0x60 ..][0..2], 999, .little); // ord >= number_of_entries
        var bad_exp: std.ArrayList(pprof.SymbolEntry) = .empty;
        defer bad_exp.deinit(gpa);
        try pprof.parsePeCoffSymbols(gpa, buf, 0, &bad_exp);
        try testing.expectEqual(@as(usize, 0), bad_exp.items.len);

        std.mem.writeInt(u32, buf[edt + 28 ..][0..4], 0xffff_ff00, .little); // OOB EAT RVA
        try pprof.parsePeCoffSymbols(gpa, buf, 0, &bad_exp);
        try testing.expectEqual(@as(usize, 0), bad_exp.items.len);
    }

    // 3. Adversarial PE: OOB e_lfanew and COFF num_aux > number_of_symbols.
    {
        var bad_lfanew: [128]u8 = @splat(0);
        bad_lfanew[0] = 'M';
        bad_lfanew[1] = 'Z';
        std.mem.writeInt(u32, bad_lfanew[0x3c..0x40], 0xffff_ff00, .little);
        var syms: std.ArrayList(pprof.SymbolEntry) = .empty;
        defer syms.deinit(gpa);
        try pprof.parsePeCoffSymbols(gpa, &bad_lfanew, 0, &syms);
        try testing.expectEqual(@as(usize, 0), syms.items.len);

        // COFF symbol with num_aux = 255 exceeding number_of_symbols = 1.
        const pe_off: usize = 0x80;
        const coff_off: usize = pe_off + 4;
        const opt_off: usize = coff_off + 20;
        const opt_size: usize = 240;
        const sec_off: usize = opt_off + opt_size;
        const sym_off: usize = sec_off + 40;
        const buf = try gpa.alloc(u8, sym_off + 18);
        defer gpa.free(buf);
        @memset(buf, 0);
        buf[0] = 'M';
        buf[1] = 'Z';
        std.mem.writeInt(u32, buf[0x3c..0x40], @intCast(pe_off), .little);
        @memcpy(buf[pe_off..][0..4], "PE\x00\x00");
        std.mem.writeInt(u16, buf[coff_off + 2 ..][0..2], 1, .little);
        std.mem.writeInt(u32, buf[coff_off + 8 ..][0..4], @intCast(sym_off), .little);
        std.mem.writeInt(u32, buf[coff_off + 12 ..][0..4], 1, .little);
        std.mem.writeInt(u16, buf[coff_off + 16 ..][0..2], @intCast(opt_size), .little);
        std.mem.writeInt(u16, buf[opt_off..][0..2], 0x20b, .little);
        buf[sym_off + 16] = 3;
        buf[sym_off + 17] = 255; // num_aux > number_of_symbols

        try pprof.parsePeCoffSymbols(gpa, buf, 0, &syms);
        try testing.expectEqual(@as(usize, 0), syms.items.len);
    }
}
