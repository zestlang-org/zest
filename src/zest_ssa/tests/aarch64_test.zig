//! AArch64 target descriptor, AAPCS64 frame layout, ISel, NEON, and AArch64 func_cache tests.

const std = @import("std");
const testing = std.testing;

const cfg_mod = @import("../cfg.zig");
const ir = @import("../ir.zig");
const verify_mod = @import("../verify.zig");
const mach = @import("../mach.zig");
const regalloc = @import("../regalloc.zig");
const func_cache = @import("../func_cache.zig");
const vec_loop = @import("../vec_loop.zig");
const gvn_mod = @import("../gvn.zig");
const eval_mod = @import("../eval.zig");
const frame_layout = @import("../arch/x86_64/frame_layout.zig");
const a64_target = @import("../arch/aarch64/target.zig");
const a64_frame_layout = @import("../arch/aarch64/frame_layout.zig");
const a64_isel = @import("../arch/aarch64/isel.zig");
const helpers = @import("helpers.zig");

const Func = ir.Func;
const Cfg = cfg_mod.Cfg;
const TargetConfig = ir.TargetConfig;
const MemFlags = ir.MemFlags;
const EvalResult = helpers.EvalResult;
const evalSsaFunc = helpers.evalSsaFunc;
const defaultTestCacheConfig = helpers.defaultTestCacheConfig;
const defaultA64TestCacheConfig = helpers.defaultA64TestCacheConfig;
const buildA64CacheTestFunc = helpers.buildA64CacheTestFunc;

test "func_cache: AArch64 blob serialize -> deserialize round-trip with Nav/UAV/Lazy/Global remapping" {
    const gpa = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    const cfg = defaultA64TestCacheConfig();

    // Compilation 1: Navs=(100, 200), UAV=(500, 600), Lazy=(kind=1, ty=700), Extern="__addtf3".
    var f1 = try buildA64CacheTestFunc(gpa, 100, 200, true, 500, 600, 1, 700);
    defer f1.deinit(gpa);
    var k1 = try func_cache.computeKey(gpa, &f1, cfg);
    defer k1.deinit(gpa);

    // Compilation 2: Completely shifted InternPool IDs for Nav, UAV, and LazySym.ty ->
    // MUST produce the EXACT same BLAKE3 cache key!
    var f2 = try buildA64CacheTestFunc(gpa, 9100, 9200, true, 7500, 7600, 1, 8888);
    defer f2.deinit(gpa);
    var k2 = try func_cache.computeKey(gpa, &f2, cfg);
    defer k2.deinit(gpa);
    try testing.expectEqualSlices(u8, &k1.digest, &k2.digest);
    try testing.expectEqualSlices(u32, &.{ 100, 200 }, k1.nav_table.raw_navs.items);
    try testing.expectEqualSlices(u32, &.{ 9100, 9200 }, k2.nav_table.raw_navs.items);

    // Cold probe must miss.
    try testing.expect((try func_cache.loadA64FromDir(gpa, io, tmp.dir, &k1.digest, 2, 1, 1, 1)) == null);

    // Build synthetic AArch64 MIR blob with body(5) + prologue(2) + epilogue(1), literals,
    // literal_relocs, nav_relocs, uav_relocs, lazy_relocs, and global_relocs.
    var words = [_]u32{
        0x90000000, 0x91000000, 0x90000001, 0xf9400021, 0x94000000, // body (5 words)
        0xa9bf7bfd, 0x910003fd, // prologue (2 words)
        0xd65f03c0, // epilogue (1 word)
    };
    var literals = [_]u32{ 0x12345678, 0x9abcdef0 };
    var lit_relocs = [_]u32{2};
    var nav_relocs = [_]func_cache.A64Reloc{
        .{ .label = 0, .sym_index = 0, .addend = 0 },
        .{ .label = 1, .sym_index = 1, .addend = 16 },
    };
    var uav_relocs = [_]func_cache.A64Reloc{
        .{ .label = 2, .sym_index = 0, .addend = 8 },
    };
    var lazy_relocs = [_]func_cache.A64Reloc{
        .{ .label = 3, .sym_index = 0, .addend = 0 },
    };
    var global_relocs = [_]func_cache.A64Reloc{
        .{ .label = 4, .sym_index = 0, .addend = 0 },
    };
    const orig_blob: func_cache.CachedA64MirBlob = .{
        .total_stack_bytes = 64,
        .body_len = 5,
        .pro_len = 2,
        .epi_len = 1,
        .words = &words,
        .literals = &literals,
        .literal_relocs = &lit_relocs,
        .nav_relocs = &nav_relocs,
        .uav_relocs = &uav_relocs,
        .lazy_relocs = &lazy_relocs,
        .global_relocs = &global_relocs,
    };

    // Verify wire magic is distinct `"ZESTSA64"` and round-trips through disk.
    const wire = try func_cache.serializeA64(gpa, &orig_blob);
    defer gpa.free(wire);
    try testing.expectEqualStrings("ZESTSA64", wire[0..8]);

    try func_cache.saveA64ToDir(gpa, io, tmp.dir, &k1.digest, &orig_blob);
    var hit = (try func_cache.loadA64FromDir(
        gpa,
        io,
        tmp.dir,
        &k2.digest,
        k2.nav_table.raw_navs.items.len,
        f2.uavs.items.len,
        f2.lazy_syms.items.len,
        f2.extern_syms.items.len,
    )) orelse return error.TestExpectedCacheHit;
    defer hit.deinit(gpa);

    try testing.expectEqual(@as(u32, 64), hit.total_stack_bytes);
    try testing.expectEqual(@as(u32, 5), hit.body_len);
    try testing.expectEqual(@as(u32, 2), hit.pro_len);
    try testing.expectEqual(@as(u32, 1), hit.epi_len);
    try testing.expectEqualSlices(u32, &words, hit.words);
    try testing.expectEqualSlices(u32, &literals, hit.literals);
    try testing.expectEqualSlices(u32, &lit_relocs, hit.literal_relocs);
    try testing.expectEqual(@as(usize, 2), hit.nav_relocs.len);
    try testing.expectEqual(@as(usize, 1), hit.uav_relocs.len);
    try testing.expectEqual(@as(usize, 1), hit.lazy_relocs.len);
    try testing.expectEqual(@as(usize, 1), hit.global_relocs.len);

    // Remap dense indices into Compilation 2's shifted symbol tables!
    try testing.expectEqual(@as(u32, 9100), k2.nav_table.raw_navs.items[hit.nav_relocs[0].sym_index]);
    try testing.expectEqual(@as(u32, 9200), k2.nav_table.raw_navs.items[hit.nav_relocs[1].sym_index]);
    try testing.expectEqual(@as(u64, 16), hit.nav_relocs[1].addend);
    try testing.expectEqual(@as(u32, 7500), f2.uavs.items[hit.uav_relocs[0].sym_index].val);
    try testing.expectEqual(@as(u32, 7600), f2.uavs.items[hit.uav_relocs[0].sym_index].orig_ty);
    try testing.expectEqual(@as(u64, 8), hit.uav_relocs[0].addend);
    try testing.expectEqual(@as(u8, 1), f2.lazy_syms.items[hit.lazy_relocs[0].sym_index].kind);
    try testing.expectEqual(@as(u32, 8888), f2.lazy_syms.items[hit.lazy_relocs[0].sym_index].ty);
    try testing.expectEqualStrings("__addtf3", f2.extern_syms.items[hit.global_relocs[0].sym_index]);
}

test "func_cache: AArch64 key sensitivity (is_extern, optimize_mode, CPU features, lazy_sym kind) & ISel propagation" {
    const gpa = testing.allocator;
    const base_cfg = defaultA64TestCacheConfig();

    var f_base = try buildA64CacheTestFunc(gpa, 10, 20, false, 500, 600, 1, 700);
    defer f_base.deinit(gpa);
    var k_base = try func_cache.computeKey(gpa, &f_base, base_cfg);
    defer k_base.deinit(gpa);

    // 1. Toggling `is_extern` on a `.nav` sym_addr MUST produce a different cache key!
    var f_ext = try buildA64CacheTestFunc(gpa, 10, 20, true, 500, 600, 1, 700);
    defer f_ext.deinit(gpa);
    var k_ext = try func_cache.computeKey(gpa, &f_ext, base_cfg);
    defer k_ext.deinit(gpa);
    try testing.expect(!std.mem.eql(u8, &k_base.digest, &k_ext.digest));

    // Verify `a64_isel.select` preserves `is_extern` on `isel_res.syms`.
    {
        var ssa_cfg = try Cfg.compute(gpa, &f_ext);
        defer ssa_cfg.deinit(gpa);
        var isel_res = try a64_isel.select(gpa, &f_ext, &ssa_cfg, .{});
        defer isel_res.deinit(gpa);
        var saw_local = false;
        var saw_ext = false;
        for (isel_res.syms.items) |sym| {
            if (sym.kind == .nav and sym.id == 10) {
                try testing.expect(!sym.is_extern);
                saw_local = true;
            }
            if (sym.kind == .nav and sym.id == 20) {
                try testing.expect(sym.is_extern);
                saw_ext = true;
            }
        }
        try testing.expect(saw_local and saw_ext);
    }

    // 2. Changing `optimize_mode` (`.debug` vs `.fast` vs `.safe` vs `.small`) MUST produce different keys!
    inline for (.{ std.builtin.OptimizeMode.debug, std.builtin.OptimizeMode.safe, std.builtin.OptimizeMode.small }) |mode| {
        var cfg_m = base_cfg;
        cfg_m.optimize_mode = mode;
        var km = try func_cache.computeKey(gpa, &f_base, cfg_m);
        defer km.deinit(gpa);
        try testing.expect(!std.mem.eql(u8, &k_base.digest, &km.digest));
    }

    // 3. Changing AArch64 CPU features (`aes`, `sha2`, `lse`) MUST produce different keys!
    inline for (.{
        std.Target.aarch64.Feature.aes,
        std.Target.aarch64.Feature.sha2,
        std.Target.aarch64.Feature.lse,
    }) |feat| {
        var cfg_feat = base_cfg;
        cfg_feat.cpu_features.addFeature(@backingInt(feat));
        var kf = try func_cache.computeKey(gpa, &f_base, cfg_feat);
        defer kf.deinit(gpa);
        try testing.expect(!std.mem.eql(u8, &k_base.digest, &kf.digest));
    }

    // 4. Changing `lazy_syms[0].kind` (0 vs 1) MUST produce a different key, while
    //    changing `lazy_syms[0].ty` MUST keep the exact same key!
    var f_lazy_kind = try buildA64CacheTestFunc(gpa, 10, 20, false, 500, 600, 0, 700);
    defer f_lazy_kind.deinit(gpa);
    var k_lazy_kind = try func_cache.computeKey(gpa, &f_lazy_kind, base_cfg);
    defer k_lazy_kind.deinit(gpa);
    try testing.expect(!std.mem.eql(u8, &k_base.digest, &k_lazy_kind.digest));
}

test "func_cache: AArch64 corrupt, truncated, OOB, and wrong-magic (ZESTSSA1) blobs cleanly return null" {
    const gpa = testing.allocator;

    // 1. Feeding a valid x86_64 ("ZESTSSA1") blob to AArch64 decoder MUST return null, and vice versa.
    var x86_tags = [_]u8{1};
    var x86_ops = [_]u8{2};
    var x86_data = [_][func_cache.INST_DATA_WIRE_SIZE]u8{.{ 0, 0, 0, 0, 0, 0, 0, 0 }};
    const x86_blob: func_cache.CachedMirBlob = .{
        .total_stack_bytes = 0,
        .tags = &x86_tags,
        .ops = &x86_ops,
        .data = &x86_data,
        .extra = &.{},
        .table = &.{},
        .patches = &.{},
    };
    const x86_wire = try func_cache.serialize(gpa, &x86_blob);
    defer gpa.free(x86_wire);
    try testing.expect((try func_cache.deserializeA64(gpa, x86_wire, 4, 4, 4, 4)) == null);

    var a64_words = [_]u32{ 0xd503201f, 0xd65f03c0 };
    var nav_relocs = [_]func_cache.A64Reloc{.{ .label = 0, .sym_index = 0, .addend = 0 }};
    var uav_relocs = [_]func_cache.A64Reloc{.{ .label = 0, .sym_index = 0, .addend = 0 }};
    var lazy_relocs = [_]func_cache.A64Reloc{.{ .label = 0, .sym_index = 0, .addend = 0 }};
    var global_relocs = [_]func_cache.A64Reloc{.{ .label = 0, .sym_index = 0, .addend = 0 }};
    var lit_relocs = [_]u32{0};
    const a64_blob: func_cache.CachedA64MirBlob = .{
        .total_stack_bytes = 16,
        .body_len = 1,
        .pro_len = 0,
        .epi_len = 1,
        .words = &a64_words,
        .literals = &.{},
        .literal_relocs = &lit_relocs,
        .nav_relocs = &nav_relocs,
        .uav_relocs = &uav_relocs,
        .lazy_relocs = &lazy_relocs,
        .global_relocs = &global_relocs,
    };
    const a64_wire = try func_cache.serializeA64(gpa, &a64_blob);
    defer gpa.free(a64_wire);

    // Feeding "ZESTSA64" to x86_64 decoder MUST return null.
    try testing.expect((try func_cache.deserialize(gpa, a64_wire, 4, 4)) == null);

    // 2. Truncated header / truncated payload -> null.
    try testing.expect((try func_cache.deserializeA64(gpa, a64_wire[0 .. func_cache.A64_HEADER_SIZE - 1], 4, 4, 4, 4)) == null);
    try testing.expect((try func_cache.deserializeA64(gpa, a64_wire[0 .. a64_wire.len - 1], 4, 4, 4, 4)) == null);

    // 3. Flipped payload bit -> BLAKE3 mismatch -> null.
    const flipped = try gpa.dupe(u8, a64_wire);
    defer gpa.free(flipped);
    flipped[func_cache.A64_HEADER_SIZE] ^= 0x01;
    try testing.expect((try func_cache.deserializeA64(gpa, flipped, 4, 4, 4, 4)) == null);

    // 4. Bad format version -> null.
    const bad_ver = try gpa.dupe(u8, a64_wire);
    defer gpa.free(bad_ver);
    std.mem.writeInt(u32, bad_ver[8..12], func_cache.CACHE_FORMAT_VERSION + 1, .little);
    try testing.expect((try func_cache.deserializeA64(gpa, bad_ver, 4, 4, 4, 4)) == null);

    // 5. Tight symbol bounds reject OOB sym_index cleanly with 0 leaks.
    try testing.expect((try func_cache.deserializeA64(gpa, a64_wire, 0, 1, 1, 1)) == null);
    try testing.expect((try func_cache.deserializeA64(gpa, a64_wire, 1, 0, 1, 1)) == null);
    try testing.expect((try func_cache.deserializeA64(gpa, a64_wire, 1, 1, 0, 1)) == null);
    try testing.expect((try func_cache.deserializeA64(gpa, a64_wire, 1, 1, 1, 0)) == null);

    // 6. OOB label >= body_len -> null with 0 leaks.
    var bad_label_nav = [_]func_cache.A64Reloc{.{ .label = 1, .sym_index = 0, .addend = 0 }};
    var bad_label_blob = a64_blob;
    bad_label_blob.nav_relocs = &bad_label_nav;
    const bad_label_wire = try func_cache.serializeA64(gpa, &bad_label_blob);
    defer gpa.free(bad_label_wire);
    try testing.expect((try func_cache.deserializeA64(gpa, bad_label_wire, 1, 1, 1, 1)) == null);
}

test "AArch64 Wave A1: TargetDesc excludes x18/x16/x17/fp/lr and validates AAPCS64 banks" {
    const td = a64_target.aapcs64_target_desc;
    try td.validate();
    // x18 (Darwin platform register) MUST NEVER be allocatable or clobbered.
    try testing.expectEqual(@as(u64, 0), td.gp_allocatable & a64_target.gp.x18.mask());
    try testing.expectEqual(@as(u64, 0), a64_target.call_clobbers_gp & a64_target.gp.x18.mask());
    // x16 (RA scratch), x17 (emitter scratch), x29 (fp), x30 (lr) excluded from allocatable GP.
    try testing.expectEqual(@as(u64, 0), td.gp_allocatable & a64_target.gp.x16.mask());
    try testing.expectEqual(@as(u64, 0), td.gp_allocatable & a64_target.gp.x17.mask());
    try testing.expectEqual(@as(u64, 0), td.gp_allocatable & (@as(u64, 1) << 29));
    try testing.expectEqual(@as(u64, 0), td.gp_allocatable & (@as(u64, 1) << 30));
    // 26 allocatable GP (16 caller-saved x0..x15 + 10 callee-saved x19..x28).
    try testing.expectEqual(@as(u7, 26), @popCount(td.gp_allocatable));
    try testing.expectEqual(@as(u7, 16), @popCount(td.gp_caller_saved));
    try testing.expectEqual(@as(u7, 10), @popCount(td.gp_callee_saved));
    // 30 allocatable FP (22 caller-saved v0..v7, v16..v29 + 8 callee-saved v8..v15).
    try testing.expectEqual(@as(u7, 30), @popCount(td.fp_allocatable));
    try testing.expectEqual(@as(u7, 22), @popCount(td.fp_caller_saved));
    try testing.expectEqual(@as(u7, 8), @popCount(td.fp_callee_saved));
    try testing.expectEqual(@as(u64, 0), td.fp_allocatable & a64_target.fp.v30.mask());
    try testing.expectEqual(@as(u64, 0), td.fp_allocatable & a64_target.fp.v31.mask());
}

test "AArch64 Wave A1: frame_layout enforces 16-byte alignment and non-overlapping positive offsets" {
    const gpa = testing.allocator;

    // 1. Frameless leaf: 0 bytes total frame.
    {
        var f = Func.init("a64_leaf", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        var layout = try a64_frame_layout.compute(gpa, &f, .{});
        defer layout.deinit(gpa);
        try testing.expect(!layout.has_frame);
        try testing.expectEqual(@as(u32, 0), layout.total_frame_bytes);
        try testing.expectEqual(@as(u32, 0), layout.totalStackBytes());
        try testing.expectEqual(@as(u32, 16), try layout.incomingArgOffset(16));
    }

    // 2. Full frame with outgoing call stack, locals, spills, callee-saved GP & FP.
    {
        var f = Func.init("a64_full_frame", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        f.call_stack_bytes = 24; // rounds up to 32B
        _ = try f.addSlot(gpa, .{ .size = 12, .alignment = 4 });
        _ = try f.addSlot(gpa, .{ .size = 16, .alignment = 16 });
        const spills = [_]regalloc.SpillSlotInfo{
            .{ .size = 8, .alignment = 8 },
            .{ .size = 4, .alignment = 4 },
        };
        const used_gp = a64_target.gp.x19.mask() | a64_target.gp.x20.mask() | a64_target.gp.x21.mask();
        const used_fp = a64_target.fp.v8.mask() | a64_target.fp.v9.mask();
        var layout = try a64_frame_layout.compute(gpa, &f, .{
            .used_callee_saved_gp = used_gp,
            .used_callee_saved_fp = used_fp,
            .spill_slots = &spills,
            .has_calls = true,
        });
        defer layout.deinit(gpa);
        try testing.expect(layout.has_frame);
        try testing.expectEqual(@as(u32, 0), layout.total_frame_bytes % 16);
        try testing.expectEqual(@as(u32, 0), layout.fp_record_offset % 16);
        try testing.expectEqual(@as(u32, 32), layout.call_stack_aligned);
        try testing.expect(layout.slot_offsets[0] >= 32);
        try testing.expectEqual(@as(u32, 0), layout.slot_offsets[1] % 16);
        try testing.expect(layout.slot_offsets[1] >= layout.slot_offsets[0] + 12);
        try testing.expect(layout.spill_offsets[0] >= layout.slot_offsets[1] + 16);
        try testing.expect(layout.fp_save_offset >= layout.spill_offsets[1] + 4);
        try testing.expect(layout.gp_save_offset >= layout.fp_save_offset + 16);
        try testing.expect(layout.fp_record_offset >= layout.gp_save_offset + 24);
        try testing.expectEqual(layout.fp_record_offset + 16, layout.total_frame_bytes);
        try testing.expectEqual(layout.total_frame_bytes + 8, try layout.incomingArgOffset(8));
    }

    // 3. Over-aligned (>16B) stack slot triggers dynamic realignment; >32 KiB or non-power-of-two returns error.Unsupported.
    {
        var f = Func.init("a64_overalign", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        _ = try f.addSlot(gpa, .{ .size = 32, .alignment = 32 });
        var layout = try a64_frame_layout.compute(gpa, &f, .{});
        defer layout.deinit(gpa);
        try testing.expect(layout.has_frame);
        try testing.expect(layout.isRealigned());
        try testing.expectEqual(@as(u32, 32), layout.stack_align);
        try testing.expectEqual(@as(u32, 0), layout.slot_offsets[0] % 32);
        try testing.expectEqual(@as(u32, 0), layout.total_frame_bytes % 16);
        try testing.expectEqual(@as(u32, 16 + 8), try layout.incomingArgFpOffset(8));
        try testing.expectEqual(layout.total_frame_bytes + 32, layout.totalStackBytes());
    }
    {
        var f = Func.init("a64_overalign_nonpow2", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.slots.append(gpa, .{ .size = 48, .alignment = 48 });
        try testing.expectError(error.Unsupported, a64_frame_layout.compute(gpa, &f, .{}));
    }
}

test "AArch64 NEON: isel edge-case guards and tied-operand constraints" {
    const gpa = testing.allocator;

    // 1. `vbin.mul` on `.i64` must be rejected cleanly (no `MUL v.2d` on NEON).
    {
        var f = Func.init("a64_reject_v64_mul", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const v = try f.appendInst(gpa, bb0, .load, .v128, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(16) } });
        const m = try f.appendInst(gpa, bb0, .vbin, .v128, .{ .vbin = .{ .op = .mul, .elem = .i64, .a = v, .b = v } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p, .val = m, .off = 0, .flags = ir.MemFlags.fromAlign(16) } });
        _ = try f.addRet(gpa, bb0, &.{});
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        try testing.expectError(error.Unsupported, a64_isel.select(gpa, &f, &cfg, .{}));
    }

    // 2. Scalar `select` on `.v128` must be rejected cleanly (`fcsel` cannot select `q` regs).
    {
        var f = Func.init("a64_reject_scalar_v128_sel", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const c = try f.addBlockParam(gpa, bb0, .i1);
        const v = try f.appendInst(gpa, bb0, .load, .v128, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(16) } });
        const z = try f.appendInst(gpa, bb0, .vzero, .v128, .{ .none = {} });
        const s = try f.appendInst(gpa, bb0, .select, .v128, .{ .select = .{ .cond = c, .t = v, .f = z } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p, .val = s, .off = 0, .flags = ir.MemFlags.fromAlign(16) } });
        _ = try f.addRet(gpa, bb0, &.{});
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        try testing.expectError(error.Unsupported, a64_isel.select(gpa, &f, &cfg, .{}));
    }

    // 3. Mixed `v128 <-> f64` bitcast rejected; identity `v128 <-> v128` bitcast accepted.
    {
        var f = Func.init("a64_reject_mixed_bitcast", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const v = try f.appendInst(gpa, bb0, .load, .v128, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(16) } });
        const b = try f.appendInst(gpa, bb0, .bitcast, .f64, .{ .un = .{ .a = v } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p, .val = b, .off = 0, .flags = ir.MemFlags.fromAlign(8) } });
        _ = try f.addRet(gpa, bb0, &.{});
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        try testing.expectError(error.Unsupported, a64_isel.select(gpa, &f, &cfg, .{}));
    }

    // 4. `.v128` entry block_param live across a call sets `clobbers_fp == 0xffff_ffff` and spills 16B/16-align.
    {
        var f = Func.init("a64_v128_param_call", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const vp = try f.addBlockParam(gpa, bb0, .v128);
        _ = try f.addCall(gpa, bb0, .void, .nav, 77, 0, &.{p});
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p, .val = vp, .off = 0, .flags = ir.MemFlags.fromAlign(16) } });
        _ = try f.addRet(gpa, bb0, &.{});
        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);

        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var checked_call = false;
        for (isel_res.vfunc.insts.items) |vi| {
            if (vi.flags.is_call) {
                try testing.expectEqual(a64_target.call_clobbers_fp, vi.clobbers_fp);
                checked_call = true;
            }
        }
        try testing.expect(checked_call);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var has_16b_spill = false;
        for (alloc.spill_slots) |ss| {
            if (ss.size == 16 and ss.alignment == 16) has_16b_spill = true;
        }
        try testing.expect(has_16b_spill);
        // No bogus `d8..d15` prologue/epilogue saves when only a `v128` crosses the call.
        try testing.expectEqual(@as(u64, 0), alloc.used_callee_saved_fp);
    }

    // 4b. Scalar `f64` live across a call alongside a `v128` live across the call:
    //     `v128` spills to a 16B/16-align slot while `f64` stays in `d8..d15` with zero 8B FP spills.
    {
        var f = Func.init("a64_v128_and_f64_across_call", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .f64);
        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const vp = try f.addBlockParam(gpa, bb0, .v128);
        const fs = try f.addBlockParam(gpa, bb0, .f64);
        _ = try f.addCall(gpa, bb0, .void, .nav, 78, 0, &.{p});
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p, .val = vp, .off = 0, .flags = ir.MemFlags.fromAlign(16) } });
        _ = try f.addRet(gpa, bb0, &.{fs});
        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);

        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var has_16b_spill = false;
        var has_8b_spill = false;
        for (alloc.spill_slots) |ss| {
            if (ss.size == 16 and ss.alignment == 16) has_16b_spill = true;
            if (ss.size == 8) has_8b_spill = true;
        }
        try testing.expect(has_16b_spill);
        try testing.expect(!has_8b_spill);
        try testing.expect(alloc.used_callee_saved_fp != 0);
    }

    // 4c. Float `vbin` with integer-only op (`smax`) must be rejected cleanly by ISel.
    {
        var f = Func.init("a64_reject_fp_smax", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const v = try f.appendInst(gpa, bb0, .load, .v128, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(16) } });
        const bad = try f.appendInst(gpa, bb0, .vbin, .v128, .{ .vbin = .{ .op = .smax, .elem = .f32, .a = v, .b = v } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p, .val = bad, .off = 0, .flags = ir.MemFlags.fromAlign(16) } });
        _ = try f.addRet(gpa, bb0, &.{});
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        try testing.expectError(error.Unsupported, a64_isel.select(gpa, &f, &cfg, .{}));
    }

    // 5. Verify exact `.tied` constraints on `vfma` (c=3), `vinsert` (vec=1), `vselect` (mask=1).
    {
        var f = Func.init("a64_neon_tied_check", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const s = try f.addBlockParam(gpa, bb0, .f32);
        const va = try f.appendInst(gpa, bb0, .load, .v128, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(16) } });
        const vb = try f.appendInst(gpa, bb0, .load, .v128, .{ .load = .{ .ptr = p, .off = 16, .flags = ir.MemFlags.fromAlign(16) } });
        const vc = try f.appendInst(gpa, bb0, .load, .v128, .{ .load = .{ .ptr = p, .off = 32, .flags = ir.MemFlags.fromAlign(16) } });
        const fm = try f.appendInst(gpa, bb0, .vfma, .v128, .{ .vfma = .{ .elem = .f32, .a = va, .b = vb, .c = vc } });
        const ins = try f.appendInst(gpa, bb0, .vinsert, .v128, .{ .vinsert = .{ .elem = .f32, .lane = 1, .vec = fm, .val = s } });
        const msk = try f.appendInst(gpa, bb0, .vcmp, .v128, .{ .vcmp = .{ .elem = .f32, .is_float = true, .cond = @backingInt(ir.FCmpCond.one), .a = ins, .b = va } });
        const sel = try f.appendInst(gpa, bb0, .vselect, .v128, .{ .vselect = .{ .elem = .f32, .mask = msk, .t = ins, .f = vb } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p, .val = sel, .off = 48, .flags = ir.MemFlags.fromAlign(16) } });
        _ = try f.addRet(gpa, bb0, &.{});
        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);

        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        const vf = &isel_res.vfunc;
        for (vf.insts.items) |vi| {
            const ops = vf.operands.items[vi.operands.start .. vi.operands.start + vi.operands.len];
            switch (@as(a64_isel.A64Op, @fromBackingInt(vi.arch_op))) {
                .vfma => try testing.expectEqual(mach.RegConstraint{ .tied = 3 }, ops[0].constraint),
                .vinsert => try testing.expectEqual(mach.RegConstraint{ .tied = 1 }, ops[0].constraint),
                .vselect => try testing.expectEqual(mach.RegConstraint{ .tied = 1 }, ops[0].constraint),
                else => {},
            }
        }
    }
}

test "AArch64 Phase 1: x8 indirect sret entry/call and x0:x1 double_integer return" {
    const gpa = testing.allocator;

    // 1. Function with `a64_sret = true`: entry param 0 is fixed to `x8`, param 1 starts at `x0`
    // (NOT `x1`), and `x8` survives across an inner call without ever touching `x18`.
    {
        var f = Func.init("a64_sret_entry", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        f.a64_sret = true;
        const bb0 = try f.addBlock(gpa);
        const sret_p = try f.addBlockParam(gpa, bb0, .ptr);
        const arg0 = try f.addBlockParam(gpa, bb0, .i64);
        const inner = try f.addCall(gpa, bb0, .i64, .nav, 77, 0, &.{arg0});
        _ = try f.appendInst(gpa, bb0, .store, .void, .{
            .store = .{ .ptr = sret_p, .val = inner, .off = 0, .flags = ir.MemFlags.fromAlign(8) },
        });
        _ = try f.addRet(gpa, bb0, &.{});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);

        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);

        // Verify `entry_args` maps param 0 -> x8 and param 1 -> x0.
        const entry_blk = &isel_res.vfunc.blocks.items[0];
        const entry_inst = isel_res.vfunc.insts.items[entry_blk.insts.items[0].index()];
        try testing.expectEqual(@backingInt(a64_isel.A64Op.entry_args), entry_inst.arch_op);
        const ops = isel_res.vfunc.operands.items[entry_inst.operands.start .. entry_inst.operands.start + entry_inst.operands.len];
        try testing.expectEqual(@as(usize, 2), ops.len);
        try testing.expectEqual(a64_target.gp.x8, ops[0].constraint.fixed);
        try testing.expectEqual(a64_target.gp.x0, ops[1].constraint.fixed);

        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        // `sret_p` must be saved in a callee-saved GP reg (or spilled) across the call, never in x18.
        try testing.expect(alloc.used_callee_saved_gp != 0);
        try testing.expectEqual(@as(u64, 0), alloc.used_callee_saved_gp & a64_target.gp.x18.mask());
    }

    // 2. Outgoing `call` with `is_a64_sret = true`: arg 0 (`sret_slot_ptr`) is fixed to `x8`
    // and arg 1 starts at `x0` (NOT `x1`).
    {
        var f = Func.init("a64_sret_call", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const slot = try f.addSlot(gpa, .{ .size = 32, .alignment = 8 });
        const arg0 = try f.addBlockParam(gpa, bb0, .i64);
        const sret_slot_ptr = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = slot, .off = 0 } });
        const cid = try f.addCall(gpa, bb0, .void, .nav, 88, 0, &.{ sret_slot_ptr, arg0 });
        f.instPtr(cid).data.call.flags.is_a64_sret = true;
        _ = try f.addRet(gpa, bb0, &.{});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);

        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);

        var found_call = false;
        for (isel_res.vfunc.insts.items) |vi| {
            if (vi.arch_op == @backingInt(a64_isel.A64Op.call_direct)) {
                found_call = true;
                const ops = isel_res.vfunc.operands.items[vi.operands.start .. vi.operands.start + vi.operands.len];
                try testing.expectEqual(@as(usize, 2), ops.len);
                try testing.expectEqual(a64_target.gp.x8, ops[0].constraint.fixed);
                try testing.expectEqual(a64_target.gp.x0, ops[1].constraint.fixed);
            }
        }
        try testing.expect(found_call);
    }

    // 3. `call` + `call_ret2` returning `double_integer` / `gp_pair` in `x0:x1`, returned in `x0:x1`.
    {
        var f = Func.init("a64_pair_ret", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const a = try f.addBlockParam(gpa, bb0, .i64);
        const b = try f.addBlockParam(gpa, bb0, .i64);
        const lo = try f.addCall(gpa, bb0, .i64, .nav, 99, 0, &.{ a, b });
        const hi = try f.appendInst(gpa, bb0, .call_ret2, .i64, .{ .un = .{ .a = lo } });
        _ = try f.addRet(gpa, bb0, &.{ lo, hi });

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);

        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var found_pair_call = false;
        for (isel_res.vfunc.insts.items) |vi| {
            if (vi.arch_op == @backingInt(a64_isel.A64Op.call_direct)) {
                found_pair_call = true;
                const ops = isel_res.vfunc.operands.items[vi.operands.start .. vi.operands.start + vi.operands.len];
                try testing.expectEqual(@as(usize, 4), ops.len);
                try testing.expectEqual(a64_target.gp.x0, ops[0].constraint.fixed);
                try testing.expectEqual(a64_target.gp.x1, ops[1].constraint.fixed);
                try testing.expectEqual(mach.OperandKind.def, ops[2].kind);
                try testing.expectEqual(a64_target.gp.x0, ops[2].constraint.fixed);
                try testing.expectEqual(mach.OperandKind.def, ops[3].kind);
                try testing.expectEqual(a64_target.gp.x1, ops[3].constraint.fixed);
            }
        }
        try testing.expect(found_pair_call);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
    }

    // 4. Indirect call with `is_a64_sret = true`: `callee` is unconstrained (does not overlap
    //    `x8` or `x0` after regalloc), `sret_slot_ptr` is fixed to `x8`, `arg0` is fixed to `x0`.
    {
        var f = Func.init("a64_sret_call_indirect", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const slot = try f.addSlot(gpa, .{ .size = 32, .alignment = 8 });
        const callee = try f.addBlockParam(gpa, bb0, .ptr);
        const arg0 = try f.addBlockParam(gpa, bb0, .i64);
        const sret_slot_ptr = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = slot, .off = 0 } });
        const args = try f.addInstList(gpa, &.{ callee, sret_slot_ptr, arg0 });
        const cid = try f.appendInst(gpa, bb0, .call_indirect, .void, .{
            .call = .{ .sym_kind = .nav, .sym_id = 0, .args = args, .cc = 0, .flags = .{ .is_a64_sret = true } },
        });
        _ = cid;
        _ = try f.addRet(gpa, bb0, &.{});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);

        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);

        var found_indirect = false;
        for (isel_res.vfunc.insts.items) |vi| {
            if (vi.arch_op == @backingInt(a64_isel.A64Op.call_indirect)) {
                found_indirect = true;
                const ops = isel_res.vfunc.operands.items[vi.operands.start .. vi.operands.start + vi.operands.len];
                const pregs = alloc.operand_regs[vi.operands.start .. vi.operands.start + vi.operands.len];
                try testing.expectEqual(@as(usize, 3), ops.len);
                try testing.expectEqual(a64_target.gp.x8, ops[1].constraint.fixed);
                try testing.expectEqual(a64_target.gp.x0, ops[2].constraint.fixed);
                try testing.expect(pregs[0] != a64_target.gp.x8);
                try testing.expect(pregs[0] != a64_target.gp.x0);
                try testing.expect(pregs[0] != a64_target.gp.x18);
            }
        }
        try testing.expect(found_indirect);
    }

    // 5. `func_cache` key divergence for `a64_sret`, `.call` `is_a64_sret`, and `.call_indirect` `is_a64_sret`.
    {
        const cfg_base = defaultTestCacheConfig();

        // 5a. `func.a64_sret`
        var f_entry = Func.init("a64_cache_entry", .{ .ptr_bits = 64, .endian = .little });
        defer f_entry.deinit(gpa);
        const ebb = try f_entry.addBlock(gpa);
        _ = try f_entry.addBlockParam(gpa, ebb, .ptr);
        _ = try f_entry.addRet(gpa, ebb, &.{});
        var k_e0 = try func_cache.computeKey(gpa, &f_entry, cfg_base);
        defer k_e0.deinit(gpa);
        f_entry.a64_sret = true;
        var k_e1 = try func_cache.computeKey(gpa, &f_entry, cfg_base);
        defer k_e1.deinit(gpa);
        try testing.expect(!std.mem.eql(u8, &k_e0.digest, &k_e1.digest));

        // 5b. `.call` `is_a64_sret`
        var f_call = Func.init("a64_cache_call", .{ .ptr_bits = 64, .endian = .little });
        defer f_call.deinit(gpa);
        const cbb = try f_call.addBlock(gpa);
        const cp = try f_call.addBlockParam(gpa, cbb, .ptr);
        const cid = try f_call.addCall(gpa, cbb, .void, .nav, 42, 0, &.{cp});
        _ = try f_call.addRet(gpa, cbb, &.{});
        var k_c0 = try func_cache.computeKey(gpa, &f_call, cfg_base);
        defer k_c0.deinit(gpa);
        f_call.instPtr(cid).data.call.flags.is_a64_sret = true;
        var k_c1 = try func_cache.computeKey(gpa, &f_call, cfg_base);
        defer k_c1.deinit(gpa);
        try testing.expect(!std.mem.eql(u8, &k_c0.digest, &k_c1.digest));

        // 5c. `.call_indirect` `is_a64_sret`
        var f_ind = Func.init("a64_cache_call_ind", .{ .ptr_bits = 64, .endian = .little });
        defer f_ind.deinit(gpa);
        const ibb = try f_ind.addBlock(gpa);
        const ic = try f_ind.addBlockParam(gpa, ibb, .ptr);
        const ip = try f_ind.addBlockParam(gpa, ibb, .ptr);
        const iargs = try f_ind.addInstList(gpa, &.{ ic, ip });
        const icid = try f_ind.appendInst(gpa, ibb, .call_indirect, .void, .{
            .call = .{ .sym_kind = .nav, .sym_id = 0, .args = iargs, .cc = 0 },
        });
        _ = try f_ind.addRet(gpa, ibb, &.{});
        var k_i0 = try func_cache.computeKey(gpa, &f_ind, cfg_base);
        defer k_i0.deinit(gpa);
        f_ind.instPtr(icid).data.call.flags.is_a64_sret = true;
        var k_i1 = try func_cache.computeKey(gpa, &f_ind, cfg_base);
        defer k_i1.deinit(gpa);
        try testing.expect(!std.mem.eql(u8, &k_i0.digest, &k_i1.digest));
    }
}

test "AArch64 Phase 2: HFA merge/classification parity with Select.zig" {
    const foldFields = struct {
        fn run(fields: []const ?a64_target.HfaBase) ?a64_target.HfaBase {
            var common: ?a64_target.HfaBase = null;
            for (fields) |fdt| {
                if (!a64_target.mergeHfaField(&common, fdt)) return null;
            }
            return common;
        }
    }.run;

    // Non-HFA mixed-float structs where the float comes first: e.g. `Frexp(f64)` / `Frexp(f32)`.
    try testing.expectEqual(@as(?a64_target.HfaBase, null), foldFields(&.{ .double, null }));
    try testing.expect(!a64_target.isHfaFromBase(16, foldFields(&.{ .double, null })));
    try testing.expectEqual(@as(?a64_target.HfaBase, null), foldFields(&.{ .single, null }));
    try testing.expect(!a64_target.isHfaFromBase(8, foldFields(&.{ .single, null })));

    // Leading non-float before float: matches `Select.zig:12413-12424` verbatim so ZestSSA
    // defers `{ i32, f64 }` / `{ i32, f32 }` to `Select.zig` instead of disagreeing on regs.
    try testing.expectEqual(@as(?a64_target.HfaBase, .double), foldFields(&.{ null, .double }));
    try testing.expect(a64_target.isHfaFromBase(16, foldFields(&.{ null, .double })));
    try testing.expectEqual(@as(?a64_target.HfaBase, .single), foldFields(&.{ null, .single }));
    try testing.expect(a64_target.isHfaFromBase(8, foldFields(&.{ null, .single })));

    // Leading non-float followed by mismatched floats still yields non-HFA.
    try testing.expectEqual(@as(?a64_target.HfaBase, null), foldFields(&.{ null, .single, .double }));
    try testing.expect(!a64_target.isHfaFromBase(16, foldFields(&.{ null, .single, .double })));

    // True HFAs (<= 4 elements, <= 64 bytes) vs >4 elements.
    try testing.expectEqual(@as(?a64_target.HfaBase, .single), foldFields(&.{ .single, .single }));
    try testing.expect(a64_target.isHfaFromBase(8, foldFields(&.{ .single, .single })));
    try testing.expect(a64_target.isHfaFromBase(16, foldFields(&.{ .single, .single, .single, .single })));
    try testing.expect(!a64_target.isHfaFromBase(20, foldFields(&.{ .single, .single, .single, .single, .single })));
    try testing.expect(a64_target.isHfaFromBase(64, .vector128));
    try testing.expect(!a64_target.isHfaFromBase(80, .vector128));

    // All-zero-bit / zero-size / non-multiple-size edge cases.
    try testing.expectEqual(@as(?a64_target.HfaBase, null), foldFields(&.{}));
    try testing.expect(!a64_target.isHfaFromBase(0, .single));
    try testing.expect(!a64_target.isHfaFromBase(0, null));
    try testing.expect(a64_target.isHfaFromBase(10, .single)); // Conservative defer on odd size.
}

test "AArch64 Phase 2: odd-width unsigned clz/ctz/popcnt IR semantics" {
    const gpa = testing.allocator;
    const Case = struct {
        ob: u6,
        src_sty: ir.ScalarType,
        dst_sty: ir.ScalarType,
    };
    const cases = [_]Case{
        .{ .ob = 7, .src_sty = .i8, .dst_sty = .i8 },
        .{ .ob = 15, .src_sty = .i16, .dst_sty = .i8 }, // trunc dst
        .{ .ob = 24, .src_sty = .i32, .dst_sty = .i64 }, // zext dst
        .{ .ob = 52, .src_sty = .i64, .dst_sty = .i32 }, // frexp(f64) mantissa shape
        .{ .ob = 63, .src_sty = .i64, .dst_sty = .i64 },
    };

    const t64: TargetConfig = .{ .ptr_bits = 64, .endian = .little };
    for (cases) |c| {
        const mask: u64 = (@as(u64, 1) << c.ob) - 1;
        const container_bits = c.src_sty.bitSize(t64);
        const pad: u64 = container_bits - c.ob;
        const sentinel: u64 = @as(u64, 1) << c.ob;
        // Include high garbage bits above `ob` to verify masking protects clz/ctz/popcnt.
        const inputs = [_]u64{
            0,
            ~mask & (if (container_bits == 64) std.math.maxInt(u64) else (@as(u64, 1) << @intCast(container_bits)) - 1),
            1,
            (@as(u64, 1) << (c.ob - 1)),
            0b1010 & mask,
            mask,
        };

        for ([_]ir.Opcode{ .clz, .ctz, .popcnt }) |op| {
            var f = Func.init("odd_bitcnt", t64);
            defer f.deinit(gpa);
            try f.addRetType(gpa, c.dst_sty);
            const bb = try f.addBlock(gpa);
            const p = try f.addBlockParam(gpa, bb, c.src_sty);
            const m_c = try f.addIconst(gpa, bb, c.src_sty, mask);
            const a = try f.appendInst(gpa, bb, .bit_and, c.src_sty, .{ .bin = .{ .a = p, .b = m_c } });
            const raw = switch (op) {
                .clz => blk: {
                    const lead = try f.appendInst(gpa, bb, .clz, c.src_sty, .{ .un = .{ .a = a } });
                    const pad_c = try f.addIconst(gpa, bb, c.src_sty, pad);
                    break :blk try f.appendInst(gpa, bb, .sub, c.src_sty, .{ .bin = .{ .a = lead, .b = pad_c } });
                },
                .ctz => blk: {
                    const sent_c = try f.addIconst(gpa, bb, c.src_sty, sentinel);
                    const ws = try f.appendInst(gpa, bb, .bit_or, c.src_sty, .{ .bin = .{ .a = a, .b = sent_c } });
                    break :blk try f.appendInst(gpa, bb, .ctz, c.src_sty, .{ .un = .{ .a = ws } });
                },
                .popcnt => try f.appendInst(gpa, bb, .popcnt, c.src_sty, .{ .un = .{ .a = a } }),
                else => unreachable,
            };
            const res = if (c.dst_sty == c.src_sty)
                raw
            else if (c.dst_sty.bitSize(t64) < container_bits)
                try f.appendInst(gpa, bb, .trunc, c.dst_sty, .{ .un = .{ .a = raw } })
            else
                try f.appendInst(gpa, bb, .zext, c.dst_sty, .{ .un = .{ .a = raw } });
            _ = try f.addRet(gpa, bb, &.{res});
            try verify_mod.verify(gpa, &f);

            for (inputs) |inp| {
                const masked = inp & mask;
                const expected: u64 = switch (op) {
                    .clz => @clz(masked) - (64 - @as(u64, c.ob)),
                    .ctz => if (masked == 0) c.ob else @ctz(masked),
                    .popcnt => @popCount(masked),
                    else => unreachable,
                };
                const got = eval_mod.evalSsaFunc(&f, &.{inp});
                try testing.expect(eval_mod.EvalResult.eql(.{ .ok = expected }, got));
            }
        }
    }
}

test "AArch64 isel: legalized 2x v128 bitwise xor selects cleanly while raw v256 stays unsupported" {
    const gpa = testing.allocator;
    const t64: ir.TargetConfig = .{ .ptr_bits = 64, .endian = .little };

    // 1. Legalized 32-byte vector bitwise XOR lowered as two 16-byte NEON `.v128` chunks.
    {
        var f = Func.init("a64_xor32_v128_pair", t64);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const dst = try f.addBlockParam(gpa, bb0, .ptr);
        const lhs = try f.addBlockParam(gpa, bb0, .ptr);
        const rhs = try f.addBlockParam(gpa, bb0, .ptr);

        inline for ([2]i32{ 0, 16 }) |off| {
            const a = try f.appendInst(gpa, bb0, .load, .v128, .{
                .load = .{ .ptr = lhs, .off = off, .flags = MemFlags.fromAlign(1) },
            });
            const b = try f.appendInst(gpa, bb0, .load, .v128, .{
                .load = .{ .ptr = rhs, .off = off, .flags = MemFlags.fromAlign(1) },
            });
            const x = try f.appendInst(gpa, bb0, .vbin, .v128, .{
                .vbin = .{ .op = .bit_xor, .elem = .i8, .a = a, .b = b },
            });
            _ = try f.appendInst(gpa, bb0, .store, .void, .{
                .store = .{ .ptr = dst, .val = x, .off = off, .flags = MemFlags.fromAlign(1) },
            });
        }
        _ = try f.addRet(gpa, bb0, &.{});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
    }

    // 2. Raw `.v256` must still fail closed in `a64_isel` (AArch64 NEON registers are 128-bit).
    {
        var f = Func.init("a64_raw_v256_rejected", t64);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const dst = try f.addBlockParam(gpa, bb0, .ptr);
        const lhs = try f.addBlockParam(gpa, bb0, .ptr);
        const rhs = try f.addBlockParam(gpa, bb0, .ptr);
        const a = try f.appendInst(gpa, bb0, .load, .v256, .{
            .load = .{ .ptr = lhs, .off = 0, .flags = MemFlags.fromAlign(1) },
        });
        const b = try f.appendInst(gpa, bb0, .load, .v256, .{
            .load = .{ .ptr = rhs, .off = 0, .flags = MemFlags.fromAlign(1) },
        });
        const x = try f.appendInst(gpa, bb0, .vbin, .v256, .{
            .vbin = .{ .op = .bit_xor, .elem = .i8, .a = a, .b = b },
        });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{
            .store = .{ .ptr = dst, .val = x, .off = 0, .flags = MemFlags.fromAlign(1) },
        });
        _ = try f.addRet(gpa, bb0, &.{});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        try testing.expectError(error.Unsupported, a64_isel.select(gpa, &f, &cfg, .{}));
    }
}

test "AArch64 Wave A1: func_cache A64IselFlags isolation and version bump" {
    const gpa = testing.allocator;
    try testing.expect(func_cache.CACHE_FORMAT_VERSION >= 63);

    var f = try buildA64CacheTestFunc(gpa, 10, 20, false, 500, 600, 1, 700);
    defer f.deinit(gpa);

    const base_cfg = defaultA64TestCacheConfig();
    var k_base = try func_cache.computeKey(gpa, &f, base_cfg);
    defer k_base.deinit(gpa);

    // Every single AArch64 feature flag in `A64IselFlags` MUST alter the cache key
    // so cached objects compiled with `+lse`/`+rcpc`/`-neon`/etc. can never collide.
    inline for (.{
        "any_error_tracing",
        "has_neon",
        "has_lse",
        "has_rcpc",
        "has_rcpc_immo",
        "has_crc",
        "has_dotprod",
        "has_cssc",
        "has_mops",
    }) |field_name| {
        var cfg_mod_f = base_cfg;
        @field(cfg_mod_f.a64_isel_opts, field_name) = !@field(cfg_mod_f.a64_isel_opts, field_name);
        var kf = try func_cache.computeKey(gpa, &f, cfg_mod_f);
        defer kf.deinit(gpa);
        try testing.expect(!std.mem.eql(u8, &k_base.digest, &kf.digest));
    }
}

test "AArch64 Wave A1: ISel LSE atomic constraints, crypto tied-defs, and bulk-mem lowering" {
    const gpa = testing.allocator;
    const t64: TargetConfig = .{ .ptr_bits = 64, .endian = .little };

    // 1. LSE drops fixed x0..x3 constraints on `atomic_rmw` (except `.bit_nand`) and ties `atomic_cmpxchg` def to `expected` (ops[2]).
    {
        var f = Func.init("a64_w1_lse_isel", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const ptr = try f.addBlockParam(gpa, bb0, .ptr);
        const val = try f.addBlockParam(gpa, bb0, .i64);
        const exp = try f.addBlockParam(gpa, bb0, .i64);
        var flags = MemFlags.fromAlign(8);
        flags.is_atomic = true;
        flags.ordering = .acq_rel;
        const r_add = try f.appendInst(gpa, bb0, .atomic_rmw, .i64, .{
            .atomic_rmw = .{ .op = .add, .flags = flags, .ptr = ptr, .val = val },
        });
        const r_nand = try f.appendInst(gpa, bb0, .atomic_rmw, .i64, .{
            .atomic_rmw = .{ .op = .bit_nand, .flags = flags, .ptr = ptr, .val = r_add },
        });
        const r_cas = try f.appendInst(gpa, bb0, .atomic_cmpxchg, .i64, .{
            .atomic_cmpxchg = .{ .is_weak = false, .flags = flags, .ptr = ptr, .expected = exp, .new_val = r_nand },
        });
        _ = try f.addRet(gpa, bb0, &.{r_cas});
        try verify_mod.verify(gpa, &f);

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);

        // With `+lse`:
        var isel_lse = try a64_isel.select(gpa, &f, &cfg, .{ .has_lse = true });
        defer isel_lse.deinit(gpa);
        var rmw_seen: usize = 0;
        var cas_seen: usize = 0;
        for (isel_lse.vfunc.insts.items) |vi| {
            const ops = isel_lse.vfunc.operands.items[vi.operands.start .. vi.operands.start + vi.operands.len];
            switch (@as(a64_isel.A64Op, @fromBackingInt(vi.arch_op))) {
                .atomic_rmw => {
                    const ap = isel_lse.atomic_rmw_ops.items[vi.payload];
                    if (ap.op == .add) {
                        try testing.expectEqual(mach.RegConstraint.any, ops[0].constraint);
                        try testing.expectEqual(mach.RegConstraint.any, ops[1].constraint);
                        try testing.expectEqual(mach.RegConstraint.any, ops[2].constraint);
                    } else {
                        try testing.expectEqual(ir.AtomicRmwOp.bit_nand, ap.op);
                        try testing.expectEqual(mach.RegConstraint{ .fixed = a64_target.gp.x0 }, ops[0].constraint);
                        try testing.expectEqual(mach.RegConstraint{ .fixed = a64_target.gp.x1 }, ops[1].constraint);
                        try testing.expectEqual(mach.RegConstraint{ .fixed = a64_target.gp.x2 }, ops[2].constraint);
                    }
                    rmw_seen += 1;
                },
                .atomic_cmpxchg => {
                    try testing.expectEqual(mach.RegConstraint{ .tied = 2 }, ops[0].constraint);
                    try testing.expectEqual(mach.RegConstraint.any, ops[1].constraint);
                    try testing.expectEqual(mach.RegConstraint.any, ops[2].constraint);
                    try testing.expectEqual(mach.RegConstraint.any, ops[3].constraint);
                    cas_seen += 1;
                },
                else => {},
            }
        }
        try testing.expectEqual(@as(usize, 2), rmw_seen);
        try testing.expectEqual(@as(usize, 1), cas_seen);
        _ = try mach.splitCriticalEdges(gpa, &isel_lse.vfunc);
        var alloc_lse = try regalloc.allocate(gpa, &isel_lse.vfunc);
        defer alloc_lse.deinit(gpa);
    }

    // 2. Crypto RMW ops (`a64_sha256su0/su1/h/h2`, `a64_aese`, `a64_aesd`) tie `def` to `use[0]` (`ops[1]`).
    {
        var f = Func.init("a64_w1_crypto_tied", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .v128);
        const bb0 = try f.addBlock(gpa);
        const a = try f.addBlockParam(gpa, bb0, .v128);
        const b = try f.addBlockParam(gpa, bb0, .v128);
        const c = try f.addBlockParam(gpa, bb0, .v128);
        const s0 = try f.appendInst(gpa, bb0, .a64_sha256su0, .v128, .{ .bin = .{ .a = a, .b = b } });
        const s1 = try f.appendInst(gpa, bb0, .a64_sha256su1, .v128, .{ .fma = .{ .a = s0, .b = b, .c = c } });
        const h1 = try f.appendInst(gpa, bb0, .a64_sha256h, .v128, .{ .fma = .{ .a = s1, .b = b, .c = c } });
        const h2 = try f.appendInst(gpa, bb0, .a64_sha256h2, .v128, .{ .fma = .{ .a = h1, .b = b, .c = c } });
        const e0 = try f.appendInst(gpa, bb0, .a64_aese, .v128, .{ .bin = .{ .a = h2, .b = b } });
        const d0 = try f.appendInst(gpa, bb0, .a64_aesd, .v128, .{ .bin = .{ .a = e0, .b = c } });
        const p0 = try f.appendInst(gpa, bb0, .a64_pmull, .v128, .{ .bin = .{ .a = d0, .b = b } });
        _ = try f.addRet(gpa, bb0, &.{p0});
        try verify_mod.verify(gpa, &f);

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var tied_cnt: usize = 0;
        for (isel_res.vfunc.insts.items) |vi| {
            const ops = isel_res.vfunc.operands.items[vi.operands.start .. vi.operands.start + vi.operands.len];
            switch (@as(a64_isel.A64Op, @fromBackingInt(vi.arch_op))) {
                .a64_sha256su0, .a64_sha256su1, .a64_sha256h, .a64_sha256h2, .a64_aese, .a64_aesd => {
                    try testing.expectEqual(mach.RegConstraint{ .tied = 1 }, ops[0].constraint);
                    tied_cnt += 1;
                },
                .a64_pmull => try testing.expectEqual(mach.RegConstraint.any, ops[0].constraint),
                else => {},
            }
        }
        try testing.expectEqual(@as(usize, 6), tied_cnt);
    }

    // 3. Zero-length `memcpy`/`memmove`/`memset` elides the VInst; 48B `memmove` reserves `v16|v17` with NEON and falls back to dynamic loop without NEON.
    {
        var f = Func.init("a64_w1_bulk_zero", t64);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const dst = try f.addBlockParam(gpa, bb0, .ptr);
        const src = try f.addBlockParam(gpa, bb0, .ptr);
        const zero_len = try f.addIconst(gpa, bb0, .i64, 0);
        const zero_b = try f.addIconst(gpa, bb0, .i8, 0);
        _ = try f.appendInst(gpa, bb0, .memcpy, .void, .{ .mem_op = .{ .dst = dst, .src_or_byte = src, .len = zero_len, .flags = MemFlags.fromAlign(1) } });
        _ = try f.appendInst(gpa, bb0, .memmove, .void, .{ .mem_op = .{ .dst = dst, .src_or_byte = src, .len = zero_len, .flags = MemFlags.fromAlign(1) } });
        _ = try f.appendInst(gpa, bb0, .memset, .void, .{ .mem_op = .{ .dst = dst, .src_or_byte = zero_b, .len = zero_len, .flags = MemFlags.fromAlign(1) } });
        _ = try f.addRet(gpa, bb0, &.{});
        try verify_mod.verify(gpa, &f);

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        try testing.expectEqual(@as(usize, 0), isel_res.bulk_mem_ops.items.len);
    }
    {
        var f = Func.init("a64_w1_memmove_48", t64);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const dst = try f.addBlockParam(gpa, bb0, .ptr);
        const src = try f.addBlockParam(gpa, bb0, .ptr);
        const len48 = try f.addIconst(gpa, bb0, .i64, 48);
        _ = try f.appendInst(gpa, bb0, .memmove, .void, .{ .mem_op = .{ .dst = dst, .src_or_byte = src, .len = len48, .flags = MemFlags.fromAlign(1) } });
        _ = try f.addRet(gpa, bb0, &.{});
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);

        var isel_neon = try a64_isel.select(gpa, &f, &cfg, .{ .has_neon = true });
        defer isel_neon.deinit(gpa);
        for (isel_neon.vfunc.insts.items) |vi| {
            if (@as(a64_isel.A64Op, @fromBackingInt(vi.arch_op)) == .memmove) {
                try testing.expectEqual(@as(?u32, 48), isel_neon.bulk_mem_ops.items[vi.payload].const_len);
                try testing.expectEqual(a64_target.fp.v16.mask() | a64_target.fp.v17.mask(), vi.clobbers_fp);
                try testing.expectEqual(@as(u64, 0), vi.clobbers_gp);
            }
        }

        var isel_noneon = try a64_isel.select(gpa, &f, &cfg, .{ .has_neon = false });
        defer isel_noneon.deinit(gpa);
        for (isel_noneon.vfunc.insts.items) |vi| {
            if (@as(a64_isel.A64Op, @fromBackingInt(vi.arch_op)) == .memmove) {
                try testing.expectEqual(@as(?u32, null), isel_noneon.bulk_mem_ops.items[vi.payload].const_len);
                try testing.expectEqual(@as(u64, 0), vi.clobbers_fp);
                try testing.expectEqual(a64_target.gp.x9.mask() | a64_target.gp.x10.mask() | a64_target.gp.x11.mask(), vi.clobbers_gp);
            }
        }
    }
}

test "AArch64 Wave A2: encodeBitmaskImm, encodeFmovImm8, encodeAddSubImm & func_cache v64" {
    try testing.expect(func_cache.CACHE_FORMAT_VERSION >= 64);

    // 1. `encodeBitmaskImm`: exact (N, immr, imms) against `llvm-mc -triple=aarch64` oracle + edge cases.
    // All-zeros & all-ones are NEVER encodable.
    try testing.expectEqual(@as(?a64_isel.BitmaskImm, null), a64_isel.encodeBitmaskImm(0, true));
    try testing.expectEqual(@as(?a64_isel.BitmaskImm, null), a64_isel.encodeBitmaskImm(0, false));
    try testing.expectEqual(@as(?a64_isel.BitmaskImm, null), a64_isel.encodeBitmaskImm(std.math.maxInt(u64), true));
    try testing.expectEqual(@as(?a64_isel.BitmaskImm, null), a64_isel.encodeBitmaskImm(0xffff_ffff, false));
    try testing.expectEqual(@as(?a64_isel.BitmaskImm, null), a64_isel.encodeBitmaskImm(0x1_0000_0000, false));
    // Non-contiguous / non-repeating patterns MUST return null.
    try testing.expectEqual(@as(?a64_isel.BitmaskImm, null), a64_isel.encodeBitmaskImm(0b10101, true));
    try testing.expectEqual(@as(?a64_isel.BitmaskImm, null), a64_isel.encodeBitmaskImm(0x1234_5678, false));
    try testing.expectEqual(@as(?a64_isel.BitmaskImm, null), a64_isel.encodeBitmaskImm(0x0102_0408_1020_4080, true));

    // Exact positive encodings verified against llvm-mc:
    // `and x0, x1, #0xff` -> N=1, immr=0, imms=7
    try testing.expectEqual(a64_isel.BitmaskImm{ .is_64_n = true, .immr = 0, .imms = 7 }, a64_isel.encodeBitmaskImm(0xff, true).?);
    // `orr x0, xzr, #0x0101010101010101` -> N=0, immr=0, imms=0x30 (size=8, ones=1)
    try testing.expectEqual(a64_isel.BitmaskImm{ .is_64_n = false, .immr = 0, .imms = 0x30 }, a64_isel.encodeBitmaskImm(0x0101_0101_0101_0101, true).?);
    // `eor w0, w1, #0x80` -> N=0, immr=25 (0x19), imms=0
    try testing.expectEqual(a64_isel.BitmaskImm{ .is_64_n = false, .immr = 25, .imms = 0 }, a64_isel.encodeBitmaskImm(0x80, false).?);
    // `0x5555_5555_5555_5555` (size=2, ones=1, immr=0, imms=0b111100=60)
    try testing.expectEqual(a64_isel.BitmaskImm{ .is_64_n = false, .immr = 0, .imms = 0b111100 }, a64_isel.encodeBitmaskImm(0x5555_5555_5555_5555, true).?);
    // `0xaaaa_aaaa_aaaa_aaaa` (size=2, ones=1, immr=1, imms=0b111100=60)
    try testing.expectEqual(a64_isel.BitmaskImm{ .is_64_n = false, .immr = 1, .imms = 0b111100 }, a64_isel.encodeBitmaskImm(0xaaaa_aaaa_aaaa_aaaa, true).?);
    // `0xffff_0000_ffff_0000` (size=32, ones=16, immr=16, imms=15)
    try testing.expectEqual(a64_isel.BitmaskImm{ .is_64_n = false, .immr = 16, .imms = 15 }, a64_isel.encodeBitmaskImm(0xffff_0000_ffff_0000, true).?);
    // Wraparound 64-bit bitmask `0xf000_0000_0000_000f` (size=64, ones=8, immr=4, imms=7)
    try testing.expectEqual(a64_isel.BitmaskImm{ .is_64_n = true, .immr = 4, .imms = 7 }, a64_isel.encodeBitmaskImm(0xf000_0000_0000_000f, true).?);
    // Pack/unpack round-trip
    const bm = a64_isel.encodeBitmaskImm(0xf000_0000_0000_000f, true).?;
    try testing.expectEqual(bm, a64_isel.BitmaskImm.unpack(bm.pack()));

    // 2. `encodeFmovImm8`: exact imm8 values against `llvm-mc -triple=aarch64` + rejections.
    // +1.0 -> 0x70, +2.0 -> 0x00, +0.5 -> 0x60, +0.125 -> 0x40, +31.0 -> 0x3f, -1.0 -> 0xf0, -0.25 -> 0xd0
    try testing.expectEqual(@as(?u8, 0x70), a64_isel.encodeFmovImm8(@as(u32, @bitCast(@as(f32, 1.0))), false));
    try testing.expectEqual(@as(?u8, 0x00), a64_isel.encodeFmovImm8(@as(u32, @bitCast(@as(f32, 2.0))), false));
    try testing.expectEqual(@as(?u8, 0x60), a64_isel.encodeFmovImm8(@as(u32, @bitCast(@as(f32, 0.5))), false));
    try testing.expectEqual(@as(?u8, 0x40), a64_isel.encodeFmovImm8(@as(u32, @bitCast(@as(f32, 0.125))), false));
    try testing.expectEqual(@as(?u8, 0x3f), a64_isel.encodeFmovImm8(@as(u32, @bitCast(@as(f32, 31.0))), false));
    try testing.expectEqual(@as(?u8, 0xd0), a64_isel.encodeFmovImm8(@as(u32, @bitCast(@as(f32, -0.25))), false));
    try testing.expectEqual(@as(?u8, 0xf0), a64_isel.encodeFmovImm8(@as(u64, @bitCast(@as(f64, -1.0))), true));
    try testing.expectEqual(@as(?u8, 0x50), a64_isel.encodeFmovImm8(@as(u64, @bitCast(@as(f64, 0.25))), true));
    // Rejections: ±0.0, out-of-range exponents (0.0625, 32.0), extra mantissa bits (1.03125), Inf, NaN.
    try testing.expectEqual(@as(?u8, null), a64_isel.encodeFmovImm8(@as(u32, @bitCast(@as(f32, 0.0))), false));
    try testing.expectEqual(@as(?u8, null), a64_isel.encodeFmovImm8(@as(u32, @bitCast(@as(f32, -0.0))), false));
    try testing.expectEqual(@as(?u8, null), a64_isel.encodeFmovImm8(@as(u32, @bitCast(@as(f32, 0.0625))), false));
    try testing.expectEqual(@as(?u8, null), a64_isel.encodeFmovImm8(@as(u32, @bitCast(@as(f32, 32.0))), false));
    try testing.expectEqual(@as(?u8, null), a64_isel.encodeFmovImm8(@as(u64, @bitCast(@as(f64, 1.03125))), true));
    try testing.expectEqual(@as(?u8, null), a64_isel.encodeFmovImm8(@as(u64, @bitCast(std.math.inf(f64))), true));
    try testing.expectEqual(@as(?u8, null), a64_isel.encodeFmovImm8(@as(u64, @bitCast(std.math.nan(f64))), true));

    // 3. `encodeAddSubImm`: u12, LSL #12, negated u12, negated LSL #12, and out-of-range.
    const t64: TargetConfig = .{ .ptr_bits = 64, .endian = .little };
    try testing.expectEqual(a64_isel.AddSubImm{ .imm12 = 1, .shift12 = true, .negated = false }, a64_isel.encodeAddSubImm(4096, .i64, t64, true, true).?);
    try testing.expectEqual(a64_isel.AddSubImm{ .imm12 = 5, .shift12 = false, .negated = true }, a64_isel.encodeAddSubImm(@bitCast(@as(i64, -5)), .i64, t64, true, true).?);
    try testing.expectEqual(a64_isel.AddSubImm{ .imm12 = 1, .shift12 = true, .negated = true }, a64_isel.encodeAddSubImm(@bitCast(@as(i64, -4096)), .i64, t64, true, true).?);
    try testing.expectEqual(@as(?a64_isel.AddSubImm, null), a64_isel.encodeAddSubImm(4097, .i64, t64, true, true));
}

test "AArch64 Wave A2: ISel fusion soundness (sext-load store barrier, extern GOT preservation, add128 intervening-use guard)" {
    const gpa = testing.allocator;
    const t64: TargetConfig = .{ .ptr_bits = 64, .endian = .little };

    // 1. Intervening `store` between `load i8` and `sext` MUST prevent sinking `load` into `sext`!
    {
        var f = Func.init("w2_sext_load_barrier", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const v = try f.addBlockParam(gpa, bb0, .i8);
        const ld = try f.appendInst(gpa, bb0, .load, .i8, .{ .load = .{ .ptr = p, .off = 0, .flags = MemFlags.fromAlign(1) } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p, .val = v, .off = 0, .flags = MemFlags.fromAlign(1) } });
        const sx = try f.appendInst(gpa, bb0, .sext, .i64, .{ .un = .{ .a = ld } });
        _ = try f.addRet(gpa, bb0, &.{sx});
        try verify_mod.verify(gpa, &f);

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);

        // Must emit separate `load` (sign_ext = false), `store`, `sext` in order!
        var saw_load = false;
        var saw_sext = false;
        for (isel_res.vfunc.insts.items) |vi| {
            const op: a64_isel.A64Op = @fromBackingInt(vi.arch_op);
            if (op == .load) {
                try testing.expect(!isel_res.mem_ops.items[vi.payload].sign_ext);
                saw_load = true;
            }
            if (op == .sext) saw_sext = true;
        }
        try testing.expect(saw_load and saw_sext);
    }

    // 2. Extern `.nav` `sym_addr` + `load` MUST NOT fuse into `load_sym` (GOT indirection preserved).
    {
        var f = Func.init("w2_extern_got_preserve", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const ext_sym = try f.appendInst(gpa, bb0, .sym_addr, .ptr, .{ .sym = .{ .kind = .nav, .id = 42, .is_extern = true } });
        const ld = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = ext_sym, .off = 0, .flags = MemFlags.fromAlign(8) } });
        _ = try f.addRet(gpa, bb0, &.{ld});
        try verify_mod.verify(gpa, &f);

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        try testing.expectEqual(@as(usize, 0), isel_res.mem_sym_ops.items.len);
        try testing.expectEqual(@as(usize, 1), isel_res.syms.items.len);
    }

    // 3. `add128` intervening use of `lo` (before `hi`) MUST refuse fusion so `lo` is not used before def!
    {
        var f = Func.init("w2_add128_intervening_use", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const a_lo = try f.addBlockParam(gpa, bb0, .i64);
        const a_hi = try f.addBlockParam(gpa, bb0, .i64);
        const b_lo = try f.addBlockParam(gpa, bb0, .i64);
        const b_hi = try f.addBlockParam(gpa, bb0, .i64);
        const lo = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = a_lo, .b = b_lo } });
        // Intervening store reads `lo` BEFORE `hi`!
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p, .val = lo, .off = 0, .flags = MemFlags.fromAlign(8) } });
        const c1 = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = lo, .b = a_lo } });
        const carry = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = c1 } });
        const hi0 = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = a_hi, .b = b_hi } });
        const hi = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = hi0, .b = carry } });
        _ = try f.addRet(gpa, bb0, &.{hi});
        try verify_mod.verify(gpa, &f);

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        for (isel_res.vfunc.insts.items) |vi| {
            try testing.expect(@as(a64_isel.A64Op, @fromBackingInt(vi.arch_op)) != .add128);
        }
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
    }
}

test "AArch64 Wave A3: func_cache BLAKE3 sensitivity for all Wave A3 flags & interpreter parity (vdot, a64_crc32, float_to_f16, FP vreduce)" {
    const gpa = testing.allocator;
    const t64: TargetConfig = .{ .ptr_bits = 64, .endian = .little };
    try testing.expect(func_cache.CACHE_FORMAT_VERSION >= 65);

    // 1. Every Wave A3 flag MUST alter the `func_cache.computeKey` BLAKE3 digest!
    {
        var f = Func.init("w3_cache_key", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, .i64);
        const pc = try f.appendInst(gpa, bb0, .popcnt, .i64, .{ .un = .{ .a = x } });
        _ = try f.addRet(gpa, bb0, &.{pc});
        try verify_mod.verify(gpa, &f);

        const base_cfg: func_cache.CacheConfig = .{
            .compiler_version = "0.17.1-zest",
            .mir_schema_hash = @splat(0x5a),
            .optimize_mode = .ReleaseFast,
            .pic = true,
            .strip = false,
            .any_error_tracing = false,
            .allow_jump_table = true,
            .needs_stack_probe = false,
            .arch = .aarch64,
            .os_tag = .linux,
            .abi = .gnu,
            .ofmt = .elf,
            .cpu_features = .empty,
            .vec_cfg = .{},
            .isel_opts = .{
                .any_error_tracing = false,
                .has_lzcnt = false,
                .has_bmi = false,
                .has_bmi2 = false,
                .has_popcnt = false,
                .has_ssse3 = false,
                .has_sse4_1 = false,
                .has_avx = false,
                .has_avx2 = false,
                .has_fma = false,
                .needs_stack_probe = false,
            },
            .a64_isel_opts = .{},
        };
        var k_base = try func_cache.computeKey(gpa, &f, base_cfg);
        defer k_base.deinit(gpa);

        const variants = [_]func_cache.CacheConfig{
            blk: {
                var c = base_cfg;
                c.a64_isel_opts.has_crc = true;
                break :blk c;
            },
            blk: {
                var c = base_cfg;
                c.a64_isel_opts.has_dotprod = true;
                break :blk c;
            },
            blk: {
                var c = base_cfg;
                c.a64_isel_opts.has_cssc = true;
                break :blk c;
            },
            blk: {
                var c = base_cfg;
                c.a64_isel_opts.has_mops = true;
                break :blk c;
            },
            blk: {
                var c = base_cfg;
                c.a64_isel_opts.has_sha3 = true;
                break :blk c;
            },
            blk: {
                var c = base_cfg;
                c.a64_isel_opts.has_fp16 = true;
                break :blk c;
            },
            blk: {
                var c = base_cfg;
                c.vec_cfg.has_dotprod = true;
                break :blk c;
            },
        };
        for (variants) |cfg_v| {
            var kv = try func_cache.computeKey(gpa, &f, cfg_v);
            defer kv.deinit(gpa);
            try testing.expect(!std.mem.eql(u8, &k_base.digest, &kv.digest));
        }
    }

    // 2. `a64_crc32`: verify & interpret IEEE CRC-32 ("123456789" -> 0xCBF43926) and Castagnoli CRC-32C (-> 0xE3069283).
    {
        for ([_]struct { castagnoli: bool, expected: u32 }{
            .{ .castagnoli = false, .expected = 0xCBF4_3926 },
            .{ .castagnoli = true, .expected = 0xE306_9283 },
        }) |tc| {
            var f = Func.init("w3_crc32_check", t64);
            defer f.deinit(gpa);
            try f.addRetType(gpa, .i32);
            const bb0 = try f.addBlock(gpa);
            const init_c = try f.addIconst(gpa, bb0, .i32, 0xffff_ffff);
            // Feed "12345678" as 8-byte `i64` (little-endian), then '9' as `i8`.
            const w8_val = std.mem.readInt(u64, "12345678", .little);
            const w8 = try f.addIconst(gpa, bb0, .i64, w8_val);
            const b9 = try f.addIconst(gpa, bb0, .i8, '9');
            const c1 = try f.appendInst(gpa, bb0, .a64_crc32, .i32, .{ .crc32 = .{ .castagnoli = tc.castagnoli, .a = init_c, .b = w8 } });
            const c2 = try f.appendInst(gpa, bb0, .a64_crc32, .i32, .{ .crc32 = .{ .castagnoli = tc.castagnoli, .a = c1, .b = b9 } });
            const fin = try f.appendInst(gpa, bb0, .bit_not, .i32, .{ .un = .{ .a = c2 } });
            _ = try f.addRet(gpa, bb0, &.{fin});
            try verify_mod.verify(gpa, &f);

            var mem: [64]u8 = @splat(0);
            const res = helpers.evalVecSsa(&f, &mem, &.{});
            try testing.expectEqual(@as(u64, tc.expected), res & 0xffff_ffff);
        }
    }

    // 3. `vec_loop` `vdot` (signed `i8` & unsigned `u8`) bit-exact interpreter parity across
    //    scalar, 1x vector, 4x unrolled, and mixed tail trip counts (`0, 1, 15, 16, 63, 64, 79`).
    for ([_]bool{ true, false }) |signed| {
        var f = Func.init(if (signed) "w3_sdot_parity" else "w3_udot_parity", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);
        const bb0 = try f.addBlock(gpa);
        const pa = try f.addBlockParam(gpa, bb0, .ptr);
        const pb = try f.addBlockParam(gpa, bb0, .ptr);
        const n = try f.addBlockParam(gpa, bb0, .i64);
        const c0_64 = try f.addIconst(gpa, bb0, .i64, 0);
        const c0_32 = try f.addIconst(gpa, bb0, .i32, 0);

        const hdr = try f.addBlock(gpa);
        const body = try f.addBlock(gpa);
        const exit = try f.addBlock(gpa);
        const iv = try f.addBlockParam(gpa, hdr, .i64);
        const acc = try f.addBlockParam(gpa, hdr, .i32);
        _ = try f.addJmp(gpa, bb0, hdr, &.{ c0_64, c0_32 });
        const cmp = try f.appendInst(gpa, hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = iv, .b = n } });
        _ = try f.addBrIf(gpa, hdr, cmp, body, &.{}, exit, &.{});

        const ptr_a = try f.appendInst(gpa, body, .ptr_add, .ptr, .{ .bin = .{ .a = pa, .b = iv } });
        const ptr_b = try f.appendInst(gpa, body, .ptr_add, .ptr, .{ .bin = .{ .a = pb, .b = iv } });
        const la = try f.appendInst(gpa, body, .load, .i8, .{ .load = .{ .ptr = ptr_a, .off = 0, .flags = MemFlags.fromAlign(1) } });
        const lb = try f.appendInst(gpa, body, .load, .i8, .{ .load = .{ .ptr = ptr_b, .off = 0, .flags = MemFlags.fromAlign(1) } });
        const ext_op: ir.Opcode = if (signed) .sext else .zext;
        const ea = try f.appendInst(gpa, body, ext_op, .i32, .{ .un = .{ .a = la } });
        const eb = try f.appendInst(gpa, body, ext_op, .i32, .{ .un = .{ .a = lb } });
        const prod = try f.appendInst(gpa, body, .mul, .i32, .{ .bin = .{ .a = ea, .b = eb } });
        const acc_next = try f.appendInst(gpa, body, .add, .i32, .{ .bin = .{ .a = acc, .b = prod } });
        const c1 = try f.addIconst(gpa, body, .i64, 1);
        const iv_next = try f.appendInst(gpa, body, .add, .i64, .{ .bin = .{ .a = iv, .b = c1 } });
        _ = try f.addJmp(gpa, body, hdr, &.{ iv_next, acc_next });
        _ = try f.addRet(gpa, exit, &.{acc});
        try verify_mod.verify(gpa, &f);

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const vstats = try vec_loop.run(gpa, &f, &cfg, .{
            .vec_bytes = 16,
            .unroll_factor = 4,
            .has_int_mul_i16 = true,
            .has_int_mul_i32 = true,
            .has_load_ext = true,
            .has_dotprod = true,
        });
        try testing.expect(vstats.reductions_vectorized >= 1);
        try verify_mod.verify(gpa, &f);

        var mem: [256]u8 = undefined;
        for (0..128) |i| {
            mem[i] = @truncate(i *% 73 +% 19);
            mem[128 + i] = @truncate(i *% 137 +% 211);
        }
        for ([_]usize{ 0, 1, 15, 16, 17, 63, 64, 79 }) |len| {
            var expected: u32 = 0;
            for (0..len) |i| {
                if (signed) {
                    const a_s: i32 = @as(i8, @bitCast(mem[i]));
                    const b_s: i32 = @as(i8, @bitCast(mem[128 + i]));
                    expected +%= @bitCast(a_s *% b_s);
                } else {
                    expected +%= @as(u32, mem[i]) *% @as(u32, mem[128 + i]);
                }
            }
            const got = helpers.evalVecSsa(&f, &mem, &.{ 0, 128, len });
            try testing.expectEqual(@as(u64, expected), got & 0xffff_ffff);
        }
    }

    // 4. Regression (R1 #1): loop-invariant preheader `load.i8` + `sext`/`zext` multiplied by
    //    an in-loop `sext`/`zext(load.i8(a + iv))` with `has_dotprod = true, vec_bytes = 16`
    //    MUST NOT panic in `matchDotProdReduction` and MUST produce bit-exact interpreter parity
    //    via the normal `vload_ext` + `vsplat` reduction fallback (both operand orders).
    for ([_]bool{ true, false }) |signed| {
        for ([_]bool{ false, true }) |swap_operands| {
            var f = Func.init("w3_dotprod_preheader_load_fallback", t64);
            defer f.deinit(gpa);
            try f.addRetType(gpa, .i32);
            const bb0 = try f.addBlock(gpa);
            const pa = try f.addBlockParam(gpa, bb0, .ptr);
            const pscale = try f.addBlockParam(gpa, bb0, .ptr);
            const n = try f.addBlockParam(gpa, bb0, .i64);
            const c0_64 = try f.addIconst(gpa, bb0, .i64, 0);
            const c0_32 = try f.addIconst(gpa, bb0, .i32, 0);
            const ext_op: ir.Opcode = if (signed) .sext else .zext;

            // Loop-invariant scale loaded and widened in the preheader (NOT in `m.visited_loads`).
            const ld_scale = try f.appendInst(gpa, bb0, .load, .i8, .{
                .load = .{ .ptr = pscale, .off = 0, .flags = MemFlags.fromAlign(1) },
            });
            const scale_i32 = try f.appendInst(gpa, bb0, ext_op, .i32, .{ .un = .{ .a = ld_scale } });

            const hdr = try f.addBlock(gpa);
            const body = try f.addBlock(gpa);
            const exit = try f.addBlock(gpa);
            const iv = try f.addBlockParam(gpa, hdr, .i64);
            const acc = try f.addBlockParam(gpa, hdr, .i32);
            _ = try f.addJmp(gpa, bb0, hdr, &.{ c0_64, c0_32 });
            const cmp = try f.appendInst(gpa, hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = iv, .b = n } });
            _ = try f.addBrIf(gpa, hdr, cmp, body, &.{}, exit, &.{});

            const ptr_a = try f.appendInst(gpa, body, .ptr_add, .ptr, .{ .bin = .{ .a = pa, .b = iv } });
            const la = try f.appendInst(gpa, body, .load, .i8, .{ .load = .{ .ptr = ptr_a, .off = 0, .flags = MemFlags.fromAlign(1) } });
            const ea = try f.appendInst(gpa, body, ext_op, .i32, .{ .un = .{ .a = la } });
            const prod = try f.appendInst(gpa, body, .mul, .i32, .{
                .bin = if (swap_operands) .{ .a = scale_i32, .b = ea } else .{ .a = ea, .b = scale_i32 },
            });
            const acc_next = try f.appendInst(gpa, body, .add, .i32, .{ .bin = .{ .a = acc, .b = prod } });
            const c1 = try f.addIconst(gpa, body, .i64, 1);
            const iv_next = try f.appendInst(gpa, body, .add, .i64, .{ .bin = .{ .a = iv, .b = c1 } });
            _ = try f.addJmp(gpa, body, hdr, &.{ iv_next, acc_next });
            _ = try f.addRet(gpa, exit, &.{acc});
            try verify_mod.verify(gpa, &f);

            var cfg = try Cfg.compute(gpa, &f);
            defer cfg.deinit(gpa);
            const vstats = try vec_loop.run(gpa, &f, &cfg, .{
                .vec_bytes = 16,
                .unroll_factor = 4,
                .has_int_mul_i16 = true,
                .has_int_mul_i32 = true,
                .has_load_ext = true,
                .has_dotprod = true,
            });
            try testing.expect(vstats.reductions_vectorized >= 1);
            try verify_mod.verify(gpa, &f);

            // Must fall back to `vload_ext` + `vsplat` (zero `.vdot` instructions emitted).
            for (f.insts.items) |inst| {
                try testing.expect(inst.op != .vdot);
            }

            var mem: [256]u8 = undefined;
            for (0..128) |i| {
                mem[i] = @truncate(i *% 53 +% 11);
            }
            mem[128] = 0xeb; // -21 as i8, 235 as u8
            for ([_]usize{ 0, 1, 3, 4, 15, 16, 33 }) |len| {
                var expected: u32 = 0;
                for (0..len) |i| {
                    if (signed) {
                        const a_s: i32 = @as(i8, @bitCast(mem[i]));
                        const s_s: i32 = @as(i8, @bitCast(mem[128]));
                        expected +%= @bitCast(a_s *% s_s);
                    } else {
                        expected +%= @as(u32, mem[i]) *% @as(u32, mem[128]);
                    }
                }
                const got = helpers.evalVecSsa(&f, &mem, &.{ 0, 128, len });
                try testing.expectEqual(@as(u64, expected), got & 0xffff_ffff);
            }
        }
    }
}

test "AArch64 Wave A4: gvn wrapping algebraic cancellation (scalar + 128-bit pair)" {
    const gpa = testing.allocator;
    const t64: ir.TargetConfig = .{ .ptr_bits = 64, .endian = .little };

    // 1. Scalar wrapping cancellation:
    //    `((acc +% a) -% b) +% (a +% b)` -> `(acc +% a) +% a` (eliminates `b` completely!)
    //    `(x -% b) +% b` -> `x`
    {
        var f = Func.init("w4_gvn_scalar_cancel", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const acc = try f.addBlockParam(gpa, bb0, .i64);
        const a = try f.addBlockParam(gpa, bb0, .i64);
        const b = try f.addBlockParam(gpa, bb0, .i64);
        const t1 = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = acc, .b = a } });
        const t2 = try f.appendInst(gpa, bb0, .sub, .i64, .{ .bin = .{ .a = t1, .b = b } });
        const t3 = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = a, .b = b } });
        const t4 = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = t2, .b = t3 } });
        // Also test `(t4 -% b) +% b -> t4`.
        const t5 = try f.appendInst(gpa, bb0, .sub, .i64, .{ .bin = .{ .a = t4, .b = b } });
        const t6 = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = t5, .b = b } });
        _ = try f.addRet(gpa, bb0, &.{t6});
        try verify_mod.verify(gpa, &f);

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        _ = try gvn_mod.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);

        // Zero `.sub` instructions should remain!
        var sub_cnt: usize = 0;
        for (f.blockConst(bb0).insts.items) |iid| {
            if (f.instConst(iid).op == .sub) sub_cnt += 1;
        }
        try testing.expectEqual(@as(usize, 0), sub_cnt);
    }

    // 2. 128-bit 2-limb wrapping cancellation + loop-carried reassociation (`k_u128_addsub`):
    //    `acc = ((acc +% a) -% b) +% (a +% b)` -> `acc +% (a +% a)` (eliminates all `b` loads & subs!)
    {
        var f = Func.init("w4_gvn_u128_cancel", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const pa_lo = try f.addBlockParam(gpa, bb0, .ptr);
        const pa_hi = try f.addBlockParam(gpa, bb0, .ptr);
        const pb_lo = try f.addBlockParam(gpa, bb0, .ptr);
        const pb_hi = try f.addBlockParam(gpa, bb0, .ptr);
        const n = try f.addBlockParam(gpa, bb0, .i64);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        const c3 = try f.addIconst(gpa, bb0, .i64, 3);
        const init_lo = try f.addIconst(gpa, bb0, .i64, 0xfedc_ba98_7654_3210);
        const init_hi = try f.addIconst(gpa, bb0, .i64, 0x1234_5678_9abc_def0);

        const hdr = try f.addBlock(gpa);
        const exit = try f.addBlock(gpa);
        const iv = try f.addBlockParam(gpa, hdr, .i64);
        const acc_lo = try f.addBlockParam(gpa, hdr, .i64);
        const acc_hi = try f.addBlockParam(gpa, hdr, .i64);
        const has_any = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ugt, .a = n, .b = c0 } });
        _ = try f.addBrIf(gpa, bb0, has_any, hdr, &.{ c0, init_lo, init_hi }, exit, &.{ init_lo, init_hi });

        const boff = try f.appendInst(gpa, hdr, .shl, .i64, .{ .bin = .{ .a = iv, .b = c3 } });
        const a_lo = try f.appendInst(gpa, hdr, .load, .i64, .{ .load = .{
            .ptr = try f.appendInst(gpa, hdr, .ptr_add, .ptr, .{ .bin = .{ .a = pa_lo, .b = boff } }),
            .off = 0,
            .flags = MemFlags.fromAlign(8),
        } });
        const a_hi = try f.appendInst(gpa, hdr, .load, .i64, .{ .load = .{
            .ptr = try f.appendInst(gpa, hdr, .ptr_add, .ptr, .{ .bin = .{ .a = pa_hi, .b = boff } }),
            .off = 0,
            .flags = MemFlags.fromAlign(8),
        } });
        const b_lo = try f.appendInst(gpa, hdr, .load, .i64, .{ .load = .{
            .ptr = try f.appendInst(gpa, hdr, .ptr_add, .ptr, .{ .bin = .{ .a = pb_lo, .b = boff } }),
            .off = 0,
            .flags = MemFlags.fromAlign(8),
        } });
        const b_hi = try f.appendInst(gpa, hdr, .load, .i64, .{ .load = .{
            .ptr = try f.appendInst(gpa, hdr, .ptr_add, .ptr, .{ .bin = .{ .a = pb_hi, .b = boff } }),
            .off = 0,
            .flags = MemFlags.fromAlign(8),
        } });

        // acc1 = acc +% a
        const lo1 = try f.appendInst(gpa, hdr, .add, .i64, .{ .bin = .{ .a = acc_lo, .b = a_lo } });
        const c1_b = try f.appendInst(gpa, hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = lo1, .b = acc_lo } });
        const c1_z = try f.appendInst(gpa, hdr, .zext, .i64, .{ .un = .{ .a = c1_b } });
        const hi1_0 = try f.appendInst(gpa, hdr, .add, .i64, .{ .bin = .{ .a = acc_hi, .b = a_hi } });
        const hi1 = try f.appendInst(gpa, hdr, .add, .i64, .{ .bin = .{ .a = hi1_0, .b = c1_z } });

        // acc2 = acc1 -% b
        const b2_b = try f.appendInst(gpa, hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = lo1, .b = b_lo } });
        const b2_z = try f.appendInst(gpa, hdr, .zext, .i64, .{ .un = .{ .a = b2_b } });
        const lo2 = try f.appendInst(gpa, hdr, .sub, .i64, .{ .bin = .{ .a = lo1, .b = b_lo } });
        const hi2_0 = try f.appendInst(gpa, hdr, .sub, .i64, .{ .bin = .{ .a = hi1, .b = b_hi } });
        const hi2 = try f.appendInst(gpa, hdr, .sub, .i64, .{ .bin = .{ .a = hi2_0, .b = b2_z } });

        // t = a +% b
        const t_lo = try f.appendInst(gpa, hdr, .add, .i64, .{ .bin = .{ .a = a_lo, .b = b_lo } });
        const tc_b = try f.appendInst(gpa, hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = t_lo, .b = a_lo } });
        const tc_z = try f.appendInst(gpa, hdr, .zext, .i64, .{ .un = .{ .a = tc_b } });
        const t_hi0 = try f.appendInst(gpa, hdr, .add, .i64, .{ .bin = .{ .a = a_hi, .b = b_hi } });
        const t_hi = try f.appendInst(gpa, hdr, .add, .i64, .{ .bin = .{ .a = t_hi0, .b = tc_z } });

        // acc3 = acc2 +% t
        const lo3 = try f.appendInst(gpa, hdr, .add, .i64, .{ .bin = .{ .a = lo2, .b = t_lo } });
        const c3_b = try f.appendInst(gpa, hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = lo3, .b = lo2 } });
        const c3_z = try f.appendInst(gpa, hdr, .zext, .i64, .{ .un = .{ .a = c3_b } });
        const hi3_0 = try f.appendInst(gpa, hdr, .add, .i64, .{ .bin = .{ .a = hi2, .b = t_hi } });
        const hi3 = try f.appendInst(gpa, hdr, .add, .i64, .{ .bin = .{ .a = hi3_0, .b = c3_z } });

        const iv_next = try f.appendInst(gpa, hdr, .add, .i64, .{ .bin = .{ .a = iv, .b = c1 } });
        const cont = try f.appendInst(gpa, hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = iv_next, .b = n } });
        _ = try f.addBrIf(gpa, hdr, cont, hdr, &.{ iv_next, lo3, hi3 }, exit, &.{ lo3, hi3 });

        const out_lo = try f.addBlockParam(gpa, exit, .i64);
        const out_hi = try f.addBlockParam(gpa, exit, .i64);
        const res = try f.appendInst(gpa, exit, .bit_xor, .i64, .{ .bin = .{ .a = out_lo, .b = out_hi } });
        _ = try f.addRet(gpa, exit, &.{res});
        try verify_mod.verify(gpa, &f);

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        _ = try gvn_mod.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);

        // After 128-bit cancellation, `b_lo`/`b_hi` loads and all `.sub`s must be eliminated!
        var load_cnt: usize = 0;
        var sub_cnt: usize = 0;
        for (f.blockConst(hdr).insts.items) |iid| {
            const op = f.instConst(iid).op;
            if (op == .load) load_cnt += 1;
            if (op == .sub) sub_cnt += 1;
        }
        try testing.expectEqual(@as(usize, 2), load_cnt);
        try testing.expectEqual(@as(usize, 0), sub_cnt);

        // Verify bit-exact execution across carry/borrow corner cases (`0`, `1`, `maxInt(u64)`).
        var mem: [256]u8 = @splat(0);
        const a_los = [_]u64{ 0xffff_ffff_ffff_ffff, 0x8000_0000_0000_0001, 0, 0xdead_beef_cafe_babe };
        const a_his = [_]u64{ 0xffff_ffff_ffff_ffff, 0x7fff_ffff_ffff_ffff, 1, 0x0123_4567_89ab_cdef };
        const b_los = [_]u64{ 1, 0xffff_ffff_ffff_ffff, 0x5555_5555_5555_5555, 0xffff_ffff_ffff_fffe };
        const b_his = [_]u64{ 0, 0xffff_ffff_ffff_ffff, 0xaaaa_aaaa_aaaa_aaaa, 0x8000_0000_0000_0000 };
        for (0..4) |i| {
            std.mem.writeInt(u64, mem[i * 8 ..][0..8], a_los[i], .little);
            std.mem.writeInt(u64, mem[64 + i * 8 ..][0..8], a_his[i], .little);
            std.mem.writeInt(u64, mem[128 + i * 8 ..][0..8], b_los[i], .little);
            std.mem.writeInt(u64, mem[192 + i * 8 ..][0..8], b_his[i], .little);
        }
        var exp_acc: u128 = 0x1234_5678_9abc_def0_fedc_ba98_7654_3210;
        for (0..4) |i| {
            const av: u128 = (@as(u128, a_his[i]) << 64) | a_los[i];
            const bv: u128 = (@as(u128, b_his[i]) << 64) | b_los[i];
            exp_acc +%= av;
            exp_acc -%= bv;
            exp_acc +%= (av +% bv);
        }
        const expected: u64 = @truncate(exp_acc ^ (exp_acc >> 64));
        const got = helpers.evalVecSsa(&f, &mem, &.{ 0, 64, 128, 192, 4 });
        try testing.expectEqual(expected, got);
    }
}

test "AArch64 Wave A4: vec_loop i16 sadd_sat/ssub_sat narrowing clamp parity + u16 rejection" {
    const gpa = testing.allocator;
    const t64: ir.TargetConfig = .{ .ptr_bits = 64, .endian = .little };

    // 1. Positive: `dst[i] = clamp(zext(u8 src[i]) +/- sext(i16 res[i]), 0, 255)` narrows from
    //    `v4i32` (4 lanes) to `v8i16` (8 lanes) using `.sadd_sat` / `.ssub_sat` + `vstore_trunc(.i16 -> .i8)`,
    //    with 100% bit-exact parity across overflow extremes (`255 + 32767`, `0 + (-32768)`, `0 - 32767`).
    for ([_]bool{ false, true }) |is_sub| {
        var f = Func.init("w4_sat_narrow_clamp_u8_i16", t64);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const psrc = try f.addBlockParam(gpa, bb0, .ptr);
        const pres = try f.addBlockParam(gpa, bb0, .ptr);
        const pdst = try f.addBlockParam(gpa, bb0, .ptr);
        const n = try f.addBlockParam(gpa, bb0, .i64);
        const c0_64 = try f.addIconst(gpa, bb0, .i64, 0);
        const c1_64 = try f.addIconst(gpa, bb0, .i64, 1);
        const c0_32 = try f.addIconst(gpa, bb0, .i32, 0);
        const c255_32 = try f.addIconst(gpa, bb0, .i32, 255);

        const hdr = try f.addBlock(gpa);
        const body = try f.addBlock(gpa);
        const exit = try f.addBlock(gpa);
        const iv = try f.addBlockParam(gpa, hdr, .i64);
        _ = try f.addJmp(gpa, bb0, hdr, &.{c0_64});
        const cmp = try f.appendInst(gpa, hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = iv, .b = n } });
        _ = try f.addBrIf(gpa, hdr, cmp, body, &.{}, exit, &.{});

        const sp = try f.appendInst(gpa, body, .ptr_add, .ptr, .{ .bin = .{ .a = psrc, .b = iv } });
        const roff = try f.appendInst(gpa, body, .shl, .i64, .{ .bin = .{ .a = iv, .b = c1_64 } });
        const rp = try f.appendInst(gpa, body, .ptr_add, .ptr, .{ .bin = .{ .a = pres, .b = roff } });
        const dp = try f.appendInst(gpa, body, .ptr_add, .ptr, .{ .bin = .{ .a = pdst, .b = iv } });
        const s8 = try f.appendInst(gpa, body, .load, .i8, .{ .load = .{ .ptr = sp, .off = 0, .flags = MemFlags.fromAlign(1) } });
        const r16 = try f.appendInst(gpa, body, .load, .i16, .{ .load = .{ .ptr = rp, .off = 0, .flags = MemFlags.fromAlign(2) } });
        const s32 = try f.appendInst(gpa, body, .zext, .i32, .{ .un = .{ .a = s8 } });
        const r32 = try f.appendInst(gpa, body, .sext, .i32, .{ .un = .{ .a = r16 } });
        const v32 = try f.appendInst(gpa, body, if (is_sub) .sub else .add, .i32, .{ .bin = .{ .a = s32, .b = r32 } });
        // `if (v < 0) 0 else if (v > 255) 255 else v`
        const gt255 = try f.appendInst(gpa, body, .icmp, .i1, .{ .icmp = .{ .cond = .sgt, .a = v32, .b = c255_32 } });
        const hi_cl = try f.appendInst(gpa, body, .select, .i32, .{ .select = .{ .cond = gt255, .t = c255_32, .f = v32 } });
        const lt0 = try f.appendInst(gpa, body, .icmp, .i1, .{ .icmp = .{ .cond = .slt, .a = v32, .b = c0_32 } });
        const cl = try f.appendInst(gpa, body, .select, .i32, .{ .select = .{ .cond = lt0, .t = c0_32, .f = hi_cl } });
        const out8 = try f.appendInst(gpa, body, .trunc, .i8, .{ .un = .{ .a = cl } });
        _ = try f.appendInst(gpa, body, .store, .void, .{ .store = .{ .ptr = dp, .val = out8, .off = 0, .flags = MemFlags.fromAlign(1) } });
        const iv_next = try f.appendInst(gpa, body, .add, .i64, .{ .bin = .{ .a = iv, .b = c1_64 } });
        _ = try f.addJmp(gpa, body, hdr, &.{iv_next});
        _ = try f.addRet(gpa, exit, &.{});
        try verify_mod.verify(gpa, &f);

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const vstats = try vec_loop.run(gpa, &f, &cfg, .{
            .vec_bytes = 16,
            .unroll_factor = 4,
            .store_map_max_unroll = 4,
            .has_int_mul_i16 = true,
            .has_int_mul_i32 = true,
            .has_int_minmax = true,
            .has_load_ext = true,
            .has_vselect = true,
            .has_store_trunc = true,
            .has_sat_arith = true,
        });
        try testing.expect(vstats.maps_vectorized >= 1);
        try verify_mod.verify(gpa, &f);

        var sat_cnt: usize = 0;
        var vstore_i16_cnt: usize = 0;
        const exp_op: ir.VecBinOp = if (is_sub) .ssub_sat else .sadd_sat;
        for (f.insts.items) |inst| {
            if (inst.op == .vbin and inst.data.vbin.op == exp_op and inst.data.vbin.elem == .i16) sat_cnt += 1;
            if (inst.op == .vstore_trunc and inst.data.vstore_trunc.src_elem == .i16 and inst.data.vstore_trunc.dst_elem == .i8) vstore_i16_cnt += 1;
        }
        try testing.expect(sat_cnt >= 4);
        try testing.expect(vstore_i16_cnt >= 4);

        // Bit-exact interpreter check across extreme i16 overflow/underflow cases!
        var mem: [512]u8 = @splat(0);
        const src_off: usize = 0;
        const res_off: usize = 128;
        const dst_off: usize = 384;
        const test_src = [_]u8{ 255, 0, 128, 255, 0, 1, 200, 100, 50, 255, 0, 127 };
        const test_res = [_]i16{ 32767, -32768, -128, -32768, 32767, 254, 56, -101, 205, 1, -1, 128 };
        for (0..64) |i| {
            mem[src_off + i] = test_src[i % test_src.len];
            const rv: i16 = test_res[i % test_res.len];
            std.mem.writeInt(i16, mem[res_off + i * 2 ..][0..2], rv, .little);
        }
        for ([_]usize{ 0, 1, 7, 8, 15, 16, 31, 32, 41 }) |len| {
            @memset(mem[dst_off .. dst_off + 64], 0xaa);
            _ = helpers.evalVecSsa(&f, &mem, &.{ src_off, res_off, dst_off, len });
            for (0..len) |i| {
                const a_v: i32 = mem[src_off + i];
                const b_v: i32 = std.mem.readInt(i16, mem[res_off + i * 2 ..][0..2], .little);
                const sum: i32 = if (is_sub) a_v - b_v else a_v + b_v;
                const exp: u8 = @intCast(@min(@max(sum, 0), 255));
                try testing.expectEqual(exp, mem[dst_off + i]);
            }
        }
    }

    // 2. Negative soundness test: `zext(u16 res[i])` can reach `65535` (does NOT fit in signed `i16`),
    //    so `vec_loop` MUST NOT narrow to `v8i16` `.sadd_sat` (must keep `.i32` compute width)!
    {
        var f = Func.init("w4_reject_zext_u16_sat_narrow", t64);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const psrc = try f.addBlockParam(gpa, bb0, .ptr);
        const pres = try f.addBlockParam(gpa, bb0, .ptr);
        const pdst = try f.addBlockParam(gpa, bb0, .ptr);
        const n = try f.addBlockParam(gpa, bb0, .i64);
        const c0_64 = try f.addIconst(gpa, bb0, .i64, 0);
        const c1_64 = try f.addIconst(gpa, bb0, .i64, 1);
        const c0_32 = try f.addIconst(gpa, bb0, .i32, 0);
        const c255_32 = try f.addIconst(gpa, bb0, .i32, 255);

        const hdr = try f.addBlock(gpa);
        const body = try f.addBlock(gpa);
        const exit = try f.addBlock(gpa);
        const iv = try f.addBlockParam(gpa, hdr, .i64);
        _ = try f.addJmp(gpa, bb0, hdr, &.{c0_64});
        const cmp = try f.appendInst(gpa, hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = iv, .b = n } });
        _ = try f.addBrIf(gpa, hdr, cmp, body, &.{}, exit, &.{});

        const sp = try f.appendInst(gpa, body, .ptr_add, .ptr, .{ .bin = .{ .a = psrc, .b = iv } });
        const roff = try f.appendInst(gpa, body, .shl, .i64, .{ .bin = .{ .a = iv, .b = c1_64 } });
        const rp = try f.appendInst(gpa, body, .ptr_add, .ptr, .{ .bin = .{ .a = pres, .b = roff } });
        const dp = try f.appendInst(gpa, body, .ptr_add, .ptr, .{ .bin = .{ .a = pdst, .b = iv } });
        const s8 = try f.appendInst(gpa, body, .load, .i8, .{ .load = .{ .ptr = sp, .off = 0, .flags = MemFlags.fromAlign(1) } });
        const r16 = try f.appendInst(gpa, body, .load, .i16, .{ .load = .{ .ptr = rp, .off = 0, .flags = MemFlags.fromAlign(2) } });
        const s32 = try f.appendInst(gpa, body, .zext, .i32, .{ .un = .{ .a = s8 } });
        const r32 = try f.appendInst(gpa, body, .zext, .i32, .{ .un = .{ .a = r16 } }); // UNSIGNED u16!
        const v32 = try f.appendInst(gpa, body, .add, .i32, .{ .bin = .{ .a = s32, .b = r32 } });
        const gt255 = try f.appendInst(gpa, body, .icmp, .i1, .{ .icmp = .{ .cond = .sgt, .a = v32, .b = c255_32 } });
        const hi_cl = try f.appendInst(gpa, body, .select, .i32, .{ .select = .{ .cond = gt255, .t = c255_32, .f = v32 } });
        const lt0 = try f.appendInst(gpa, body, .icmp, .i1, .{ .icmp = .{ .cond = .slt, .a = v32, .b = c0_32 } });
        const cl = try f.appendInst(gpa, body, .select, .i32, .{ .select = .{ .cond = lt0, .t = c0_32, .f = hi_cl } });
        const out8 = try f.appendInst(gpa, body, .trunc, .i8, .{ .un = .{ .a = cl } });
        _ = try f.appendInst(gpa, body, .store, .void, .{ .store = .{ .ptr = dp, .val = out8, .off = 0, .flags = MemFlags.fromAlign(1) } });
        const iv_next = try f.appendInst(gpa, body, .add, .i64, .{ .bin = .{ .a = iv, .b = c1_64 } });
        _ = try f.addJmp(gpa, body, hdr, &.{iv_next});
        _ = try f.addRet(gpa, exit, &.{});
        try verify_mod.verify(gpa, &f);

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        _ = try vec_loop.run(gpa, &f, &cfg, .{
            .vec_bytes = 16,
            .unroll_factor = 4,
            .store_map_max_unroll = 4,
            .has_int_mul_i16 = true,
            .has_int_mul_i32 = true,
            .has_int_minmax = true,
            .has_load_ext = true,
            .has_vselect = true,
            .has_store_trunc = true,
            .has_sat_arith = true,
        });
        try verify_mod.verify(gpa, &f);

        for (f.insts.items) |inst| {
            try testing.expect(!(inst.op == .vbin and (inst.data.vbin.op == .sadd_sat or inst.data.vbin.op == .ssub_sat)));
        }

        // Verify `u16 = 65535` (which would be `-1` if wrongly treated as `i16`!) yields `255`!
        var mem: [256]u8 = @splat(0);
        for (0..16) |i| {
            mem[i] = 10;
            std.mem.writeInt(u16, mem[64 + i * 2 ..][0..2], 65535, .little);
        }
        _ = helpers.evalVecSsa(&f, &mem, &.{ 0, 64, 128, 16 });
        for (0..16) |i| {
            try testing.expectEqual(@as(u8, 255), mem[128 + i]);
        }
    }
}

test "AArch64 Wave A4 R1 #1: SatNarrowOperand zext/sext of same loop-invariant i8 does not collide" {
    const gpa = testing.allocator;
    const t64: ir.TargetConfig = .{ .ptr_bits = 64, .endian = .little };

    // Two stores sharing the SAME loop-invariant `k: i8 = -10` (0xF6):
    //   dst0[i] = clamp(zext(src[i]) + zext(k), 0, 255)   (k = +246)
    //   dst1[i] = clamp(zext(src[i]) + sext(k), 0, 255)   (k = -10)
    // If `splat_cache` keys on `k` instead of `ext_id`, `dst1` wrongly uses `+246`!
    var f = Func.init("w4_r1_sat_narrow_splat_key", t64);
    defer f.deinit(gpa);
    const bb0 = try f.addBlock(gpa);
    const psrc = try f.addBlockParam(gpa, bb0, .ptr);
    const pdst0 = try f.addBlockParam(gpa, bb0, .ptr);
    const pdst1 = try f.addBlockParam(gpa, bb0, .ptr);
    const n = try f.addBlockParam(gpa, bb0, .i64);
    const k = try f.addBlockParam(gpa, bb0, .i8);
    const c0_64 = try f.addIconst(gpa, bb0, .i64, 0);
    const c1_64 = try f.addIconst(gpa, bb0, .i64, 1);
    const c0_32 = try f.addIconst(gpa, bb0, .i32, 0);
    const c255_32 = try f.addIconst(gpa, bb0, .i32, 255);
    const k_zext = try f.appendInst(gpa, bb0, .zext, .i32, .{ .un = .{ .a = k } });
    const k_sext = try f.appendInst(gpa, bb0, .sext, .i32, .{ .un = .{ .a = k } });

    const hdr = try f.addBlock(gpa);
    const body = try f.addBlock(gpa);
    const exit = try f.addBlock(gpa);
    const iv = try f.addBlockParam(gpa, hdr, .i64);
    _ = try f.addJmp(gpa, bb0, hdr, &.{c0_64});
    const cmp = try f.appendInst(gpa, hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = iv, .b = n } });
    _ = try f.addBrIf(gpa, hdr, cmp, body, &.{}, exit, &.{});

    const sp = try f.appendInst(gpa, body, .ptr_add, .ptr, .{ .bin = .{ .a = psrc, .b = iv } });
    const dp0 = try f.appendInst(gpa, body, .ptr_add, .ptr, .{ .bin = .{ .a = pdst0, .b = iv } });
    const dp1 = try f.appendInst(gpa, body, .ptr_add, .ptr, .{ .bin = .{ .a = pdst1, .b = iv } });
    const s8 = try f.appendInst(gpa, body, .load, .i8, .{ .load = .{ .ptr = sp, .off = 0, .flags = MemFlags.fromAlign(1) } });
    const s32 = try f.appendInst(gpa, body, .zext, .i32, .{ .un = .{ .a = s8 } });

    // Store 0: clamp(s32 + zext(k), 0, 255)
    const sum0 = try f.appendInst(gpa, body, .add, .i32, .{ .bin = .{ .a = s32, .b = k_zext } });
    const gt0 = try f.appendInst(gpa, body, .icmp, .i1, .{ .icmp = .{ .cond = .sgt, .a = sum0, .b = c255_32 } });
    const hi0 = try f.appendInst(gpa, body, .select, .i32, .{ .select = .{ .cond = gt0, .t = c255_32, .f = sum0 } });
    const lt0 = try f.appendInst(gpa, body, .icmp, .i1, .{ .icmp = .{ .cond = .slt, .a = sum0, .b = c0_32 } });
    const cl0 = try f.appendInst(gpa, body, .select, .i32, .{ .select = .{ .cond = lt0, .t = c0_32, .f = hi0 } });
    const out0 = try f.appendInst(gpa, body, .trunc, .i8, .{ .un = .{ .a = cl0 } });
    _ = try f.appendInst(gpa, body, .store, .void, .{ .store = .{ .ptr = dp0, .val = out0, .off = 0, .flags = MemFlags.fromAlign(1) } });

    // Store 1: clamp(s32 + sext(k), 0, 255)
    const sum1 = try f.appendInst(gpa, body, .add, .i32, .{ .bin = .{ .a = s32, .b = k_sext } });
    const gt1 = try f.appendInst(gpa, body, .icmp, .i1, .{ .icmp = .{ .cond = .sgt, .a = sum1, .b = c255_32 } });
    const hi1 = try f.appendInst(gpa, body, .select, .i32, .{ .select = .{ .cond = gt1, .t = c255_32, .f = sum1 } });
    const lt1 = try f.appendInst(gpa, body, .icmp, .i1, .{ .icmp = .{ .cond = .slt, .a = sum1, .b = c0_32 } });
    const cl1 = try f.appendInst(gpa, body, .select, .i32, .{ .select = .{ .cond = lt1, .t = c0_32, .f = hi1 } });
    const out1 = try f.appendInst(gpa, body, .trunc, .i8, .{ .un = .{ .a = cl1 } });
    _ = try f.appendInst(gpa, body, .store, .void, .{ .store = .{ .ptr = dp1, .val = out1, .off = 0, .flags = MemFlags.fromAlign(1) } });

    const iv_next = try f.appendInst(gpa, body, .add, .i64, .{ .bin = .{ .a = iv, .b = c1_64 } });
    _ = try f.addJmp(gpa, body, hdr, &.{iv_next});
    _ = try f.addRet(gpa, exit, &.{});
    try verify_mod.verify(gpa, &f);

    var cfg = try Cfg.compute(gpa, &f);
    defer cfg.deinit(gpa);
    const vstats = try vec_loop.run(gpa, &f, &cfg, .{
        .vec_bytes = 16,
        .unroll_factor = 4,
        .store_map_max_unroll = 4,
        .has_int_mul_i16 = true,
        .has_int_mul_i32 = true,
        .has_int_minmax = true,
        .has_load_ext = true,
        .has_vselect = true,
        .has_store_trunc = true,
        .has_sat_arith = true,
    });
    try testing.expect(vstats.maps_vectorized >= 1);
    try verify_mod.verify(gpa, &f);

    var mem: [256]u8 = @splat(0);
    for (0..24) |i| mem[i] = @truncate(i * 5);
    const k_u8: u8 = @bitCast(@as(i8, -10)); // 246 unsigned, -10 signed
    _ = helpers.evalVecSsa(&f, &mem, &.{ 0, 64, 128, 24, k_u8 });
    for (0..24) |i| {
        const s: i32 = mem[i];
        const exp0: u8 = @intCast(@min(@max(s + 246, 0), 255));
        const exp1: u8 = @intCast(@min(@max(s - 10, 0), 255));
        try testing.expectEqual(exp0, mem[64 + i]);
        try testing.expectEqual(exp1, mem[128 + i]);
    }
}

test "AArch64 Wave A4 R1 #2: simplifyPair128Arith simplifies multiple pairs in one block without spinning" {
    const gpa = testing.allocator;
    const t64: ir.TargetConfig = .{ .ptr_bits = 64, .endian = .little };

    // Two independent simplifiable 128-bit pairs in the same block:
    //   P1 = Add128(Sub128(X, B), B)  -> X
    //   P2 = Sub128(Add128(Y, C), C)  -> Y
    // Both must simplify cleanly with ZERO remaining `.add`/`.sub` instructions!
    var f = Func.init("w4_r1_multi_pair128", t64);
    defer f.deinit(gpa);
    try f.addRetType(gpa, .i64);
    const bb0 = try f.addBlock(gpa);
    const x_lo = try f.addBlockParam(gpa, bb0, .i64);
    const x_hi = try f.addBlockParam(gpa, bb0, .i64);
    const b_lo = try f.addBlockParam(gpa, bb0, .i64);
    const b_hi = try f.addBlockParam(gpa, bb0, .i64);
    const y_lo = try f.addBlockParam(gpa, bb0, .i64);
    const y_hi = try f.addBlockParam(gpa, bb0, .i64);
    const c_lo = try f.addBlockParam(gpa, bb0, .i64);
    const c_hi = try f.addBlockParam(gpa, bb0, .i64);

    // P1: Sub128(X, B) then Add128(..., B)
    const sb_b = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = x_lo, .b = b_lo } });
    const sb_z = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = sb_b } });
    const s_lo = try f.appendInst(gpa, bb0, .sub, .i64, .{ .bin = .{ .a = x_lo, .b = b_lo } });
    const s_hi0 = try f.appendInst(gpa, bb0, .sub, .i64, .{ .bin = .{ .a = x_hi, .b = b_hi } });
    const s_hi = try f.appendInst(gpa, bb0, .sub, .i64, .{ .bin = .{ .a = s_hi0, .b = sb_z } });

    const p1_lo = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = s_lo, .b = b_lo } });
    const p1_cb = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = p1_lo, .b = s_lo } });
    const p1_cz = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = p1_cb } });
    const p1_hi0 = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = s_hi, .b = b_hi } });
    const p1_hi = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = p1_hi0, .b = p1_cz } });

    // P2: Add128(Y, C) then Sub128(..., C)
    const a_lo = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = y_lo, .b = c_lo } });
    const a_cb = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = a_lo, .b = y_lo } });
    const a_cz = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = a_cb } });
    const a_hi0 = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = y_hi, .b = c_hi } });
    const a_hi = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = a_hi0, .b = a_cz } });

    const p2_bb = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = a_lo, .b = c_lo } });
    const p2_bz = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = p2_bb } });
    const p2_lo = try f.appendInst(gpa, bb0, .sub, .i64, .{ .bin = .{ .a = a_lo, .b = c_lo } });
    const p2_hi0 = try f.appendInst(gpa, bb0, .sub, .i64, .{ .bin = .{ .a = a_hi, .b = c_hi } });
    const p2_hi = try f.appendInst(gpa, bb0, .sub, .i64, .{ .bin = .{ .a = p2_hi0, .b = p2_bz } });

    const x1 = try f.appendInst(gpa, bb0, .bit_xor, .i64, .{ .bin = .{ .a = p1_lo, .b = p1_hi } });
    const x2 = try f.appendInst(gpa, bb0, .bit_xor, .i64, .{ .bin = .{ .a = p2_lo, .b = p2_hi } });
    const res = try f.appendInst(gpa, bb0, .bit_xor, .i64, .{ .bin = .{ .a = x1, .b = x2 } });
    _ = try f.addRet(gpa, bb0, &.{res});
    try verify_mod.verify(gpa, &f);

    var cfg = try Cfg.compute(gpa, &f);
    defer cfg.deinit(gpa);
    _ = try gvn_mod.run(gpa, &f, &cfg);
    try verify_mod.verify(gpa, &f);

    // Both P1 and P2 must simplify completely -> zero `.add`/`.sub` left in `bb0`!
    var arith_cnt: usize = 0;
    for (f.blockConst(bb0).insts.items) |iid| {
        const op = f.instConst(iid).op;
        if (op == .add or op == .sub) arith_cnt += 1;
    }
    try testing.expectEqual(@as(usize, 0), arith_cnt);

    var mem: [8]u8 = @splat(0);
    const got = helpers.evalVecSsa(&f, &mem, &.{
        0x1111_2222_3333_4444, 0x5555_6666_7777_8888,
        0xffff_ffff_ffff_ffff, 0x1,
        0xaaaa_bbbb_cccc_dddd, 0x1234_5678_9abc_def0,
        0x8000_0000_0000_0001, 0x7fff_ffff_ffff_ffff,
    });
    const exp: u64 = (0x1111_2222_3333_4444 ^ 0x5555_6666_7777_8888) ^ (0xaaaa_bbbb_cccc_dddd ^ 0x1234_5678_9abc_def0);
    try testing.expectEqual(exp, got);
}

test "AArch64 Wave A4 R2: vectorizeSlpLoop remaps st.sat_narrow operands on subsequent loop" {
    const gpa = testing.allocator;
    const t64: ir.TargetConfig = .{ .ptr_bits = 64, .endian = .little };

    // Loop 1: 8-lane `.i16` SLP reduction over `a[0..n1]` producing header accumulators `s0..s7`
    //         used directly in unique-pred `exit1` (`s0` feeds Loop 2 as loop-invariant operand!).
    // Loop 2: `sat_narrow` loop `dst[i] = clamp(zext(src[i]) + sext(s0), 0, 255)` over `0..n2`.
    // `vectorizeSlpLoop` replaces Loop 1's dead `orig_hdr_params` with `unpacked` in `unpack_bb`
    // and MUST remap `st.sat_narrow.{a,b}.id` on `remaining_cands` so SSA verification passes!
    var f = Func.init("w4_r2_slp_to_sat_narrow", t64);
    defer f.deinit(gpa);
    const bb0 = try f.addBlock(gpa);
    const pa = try f.addBlockParam(gpa, bb0, .ptr); // i16 input for Loop 1
    const psrc = try f.addBlockParam(gpa, bb0, .ptr); // u8 input for Loop 2
    const pdst = try f.addBlockParam(gpa, bb0, .ptr); // u8 output for Loop 2
    const n1 = try f.addBlockParam(gpa, bb0, .i64);
    const n2 = try f.addBlockParam(gpa, bb0, .i64);
    const c0_64 = try f.addIconst(gpa, bb0, .i64, 0);
    const c1_64 = try f.addIconst(gpa, bb0, .i64, 1);
    const c8_64 = try f.addIconst(gpa, bb0, .i64, 8);
    const c0_16 = try f.addIconst(gpa, bb0, .i16, 0);
    const c0_32 = try f.addIconst(gpa, bb0, .i32, 0);
    const c255_32 = try f.addIconst(gpa, bb0, .i32, 255);

    // Loop 1 (8-lane i16 SLP)
    const hdr1 = try f.addBlock(gpa);
    const body1 = try f.addBlock(gpa);
    const exit1 = try f.addBlock(gpa);
    var init1: [9]ir.InstId = undefined;
    init1[0] = c0_64;
    for (1..9) |k| init1[k] = c0_16;
    _ = try f.addJmp(gpa, bb0, hdr1, &init1);

    const iv1 = try f.addBlockParam(gpa, hdr1, .i64);
    var s_params: [8]ir.InstId = undefined;
    for (0..8) |k| s_params[k] = try f.addBlockParam(gpa, hdr1, .i16);
    const cond1 = try f.appendInst(gpa, hdr1, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = iv1, .b = n1 } });
    _ = try f.addBrIf(gpa, hdr1, cond1, body1, &.{}, exit1, &.{});

    var next1: [9]ir.InstId = undefined;
    for (0..8) |k| {
        const idx_k = if (k == 0) iv1 else try f.appendInst(gpa, body1, .add, .i64, .{
            .bin = .{ .a = iv1, .b = try f.addIconst(gpa, body1, .i64, k) },
        });
        const boff = try f.appendInst(gpa, body1, .shl, .i64, .{ .bin = .{ .a = idx_k, .b = c1_64 } });
        const pk = try f.appendInst(gpa, body1, .ptr_add, .ptr, .{ .bin = .{ .a = pa, .b = boff } });
        const lk = try f.appendInst(gpa, body1, .load, .i16, .{ .load = .{ .ptr = pk, .off = 0, .flags = MemFlags.fromAlign(2) } });
        next1[1 + k] = try f.appendInst(gpa, body1, .add, .i16, .{ .bin = .{ .a = s_params[k], .b = lk } });
    }
    next1[0] = try f.appendInst(gpa, body1, .add, .i64, .{ .bin = .{ .a = iv1, .b = c8_64 } });
    _ = try f.addJmp(gpa, body1, hdr1, &next1);

    // Loop 2 (`sat_narrow` consuming Loop 1's `s_params[0]` directly via `sext(i16 -> i32)`!)
    const hdr2 = try f.addBlock(gpa);
    const body2 = try f.addBlock(gpa);
    const exit2 = try f.addBlock(gpa);
    const s0_i32 = try f.appendInst(gpa, exit1, .sext, .i32, .{ .un = .{ .a = s_params[0] } });
    _ = try f.addJmp(gpa, exit1, hdr2, &.{c0_64});

    const iv2 = try f.addBlockParam(gpa, hdr2, .i64);
    const cond2 = try f.appendInst(gpa, hdr2, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = iv2, .b = n2 } });
    _ = try f.addBrIf(gpa, hdr2, cond2, body2, &.{}, exit2, &.{});

    const sp = try f.appendInst(gpa, body2, .ptr_add, .ptr, .{ .bin = .{ .a = psrc, .b = iv2 } });
    const dp = try f.appendInst(gpa, body2, .ptr_add, .ptr, .{ .bin = .{ .a = pdst, .b = iv2 } });
    const b8 = try f.appendInst(gpa, body2, .load, .i8, .{ .load = .{ .ptr = sp, .off = 0, .flags = MemFlags.fromAlign(1) } });
    const b32 = try f.appendInst(gpa, body2, .zext, .i32, .{ .un = .{ .a = b8 } });
    const sum = try f.appendInst(gpa, body2, .add, .i32, .{ .bin = .{ .a = b32, .b = s0_i32 } });
    const gt = try f.appendInst(gpa, body2, .icmp, .i1, .{ .icmp = .{ .cond = .sgt, .a = sum, .b = c255_32 } });
    const hi = try f.appendInst(gpa, body2, .select, .i32, .{ .select = .{ .cond = gt, .t = c255_32, .f = sum } });
    const lt = try f.appendInst(gpa, body2, .icmp, .i1, .{ .icmp = .{ .cond = .slt, .a = sum, .b = c0_32 } });
    const cl = try f.appendInst(gpa, body2, .select, .i32, .{ .select = .{ .cond = lt, .t = c0_32, .f = hi } });
    const out8 = try f.appendInst(gpa, body2, .trunc, .i8, .{ .un = .{ .a = cl } });
    _ = try f.appendInst(gpa, body2, .store, .void, .{ .store = .{ .ptr = dp, .val = out8, .off = 0, .flags = MemFlags.fromAlign(1) } });
    const iv2_next = try f.appendInst(gpa, body2, .add, .i64, .{ .bin = .{ .a = iv2, .b = c1_64 } });
    _ = try f.addJmp(gpa, body2, hdr2, &.{iv2_next});
    _ = try f.addRet(gpa, exit2, &.{});
    try verify_mod.verify(gpa, &f);

    var cfg = try Cfg.compute(gpa, &f);
    defer cfg.deinit(gpa);
    const vstats = try vec_loop.run(gpa, &f, &cfg, .{
        .vec_bytes = 16,
        .unroll_factor = 4,
        .store_map_max_unroll = 4,
        .has_int_mul_i16 = true,
        .has_int_mul_i32 = true,
        .has_int_minmax = true,
        .has_load_ext = true,
        .has_vselect = true,
        .has_store_trunc = true,
        .has_sat_arith = true,
    });
    try testing.expectEqual(@as(u32, 1), vstats.slp_vectorized);
    try testing.expectEqual(@as(u32, 1), vstats.maps_vectorized);
    try verify_mod.verify(gpa, &f);

    // Verify exact runtime parity!
    var mem: [256]u8 = @splat(0);
    // Loop 1: 16 i16 values (2 iterations of 8 lanes); lane 0 values at indices 0 and 8 -> 10 + (-30) = -20.
    for (0..16) |k| {
        const val: i16 = if (k == 0) 10 else if (k == 8) -30 else @intCast(k);
        std.mem.writeInt(i16, mem[k * 2 ..][0..2], val, .little);
    }
    for (0..32) |i| mem[64 + i] = @truncate(i * 10);
    _ = helpers.evalVecSsa(&f, &mem, &.{ 0, 64, 128, 16, 32 });
    for (0..32) |i| {
        const s: i32 = mem[64 + i];
        const exp: u8 = @intCast(@min(@max(s - 20, 0), 255));
        try testing.expectEqual(exp, mem[128 + i]);
    }
}
