//! Waves A through I13 SSA optimization, frame_layout, func_cache, and regression tests.

const std = @import("std");
const testing = std.testing;

const ir = @import("../ir.zig");
const cfg_mod = @import("../cfg.zig");
const verify_mod = @import("../verify.zig");
const print_mod = @import("../print.zig");
const mem2reg = @import("../mem2reg.zig");
const simplify_cfg = @import("../simplify_cfg.zig");
const gvn = @import("../gvn.zig");
const range = @import("../range.zig");
const licm = @import("../licm.zig");
const vec_loop = @import("../vec_loop.zig");
const mach = @import("../mach.zig");
const mach_licm = @import("../mach_licm.zig");
const regalloc = @import("../regalloc.zig");
const func_cache = @import("../func_cache.zig");
const eval_mod = @import("../eval.zig");
const frame_layout = @import("../arch/x86_64/frame_layout.zig");
const a64_isel = @import("../arch/aarch64/isel.zig");
const helpers = @import("helpers.zig");

const Func = ir.Func;
const Cfg = cfg_mod.Cfg;
const TargetConfig = ir.TargetConfig;
const MemFlags = ir.MemFlags;
const EvalResult = helpers.EvalResult;
const evalSsaFunc = helpers.evalSsaFunc;
const defaultTestCacheConfig = helpers.defaultTestCacheConfig;

test "Wave A Rank 1: SysV varargs IR, verify, print, func_cache, and aarch64 rejection" {
    const gpa = testing.allocator;
    const t64: TargetConfig = .{ .ptr_bits = 64, .endian = .little };
    const sysv_cc: u8 = @intCast(@backingInt(std.builtin.CallingConvention.Tag.x86_64_sysv));

    // 1. Version bump check.
    try testing.expect(func_cache.CACHE_FORMAT_VERSION >= 24);

    // 2. Valid counts 0, 2, 8 pass verify; print emits `sysv_varargs_fp=N`; count 9 fails verify.
    {
        var f = Func.init("sysv_va_verify", t64);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const p0 = try f.addBlockParam(gpa, bb0, .ptr);
        const d0 = try f.addBlockParam(gpa, bb0, .f64);
        const d1 = try f.addBlockParam(gpa, bb0, .f64);

        const c0 = try f.addCall(gpa, bb0, .void, .nav, 10, sysv_cc, &.{p0});
        f.instPtr(c0).data.call.sysv_varargs_fp_count = ir.SysVVarArgsFpCount.fromCount(0);

        const c2 = try f.addCall(gpa, bb0, .void, .nav, 11, sysv_cc, &.{ p0, d0, d1 });
        f.instPtr(c2).data.call.sysv_varargs_fp_count = ir.SysVVarArgsFpCount.fromCount(2);

        const ind_args = try f.addInstList(gpa, &.{ p0, d0, d1 });
        const ci = try f.appendInst(gpa, bb0, .call_indirect, .void, .{
            .call = .{
                .sym_kind = .nav,
                .sym_id = 0,
                .args = ind_args,
                .cc = sysv_cc,
                .sysv_varargs_fp_count = ir.SysVVarArgsFpCount.fromCount(8),
            },
        });
        _ = try f.addRet(gpa, bb0, &.{});

        try verify_mod.verify(gpa, &f);

        var out: std.Io.Writer.Allocating = .init(gpa);
        defer out.deinit();
        try print_mod.writeFunc(&out.writer, &f, null);
        try testing.expect(std.mem.indexOf(u8, out.written(), "sysv_varargs_fp=0") != null);
        try testing.expect(std.mem.indexOf(u8, out.written(), "sysv_varargs_fp=2") != null);
        try testing.expect(std.mem.indexOf(u8, out.written(), "sysv_varargs_fp=8") != null);

        // Invalid count 9 (> 8) MUST be rejected by verify for both `.call` and `.call_indirect`.
        f.instPtr(c2).data.call.sysv_varargs_fp_count = @fromBackingInt(9);
        try testing.expectError(error.InvalidImmediate, verify_mod.verify(gpa, &f));
        f.instPtr(c2).data.call.sysv_varargs_fp_count = ir.SysVVarArgsFpCount.fromCount(2);

        f.instPtr(ci).data.call.sysv_varargs_fp_count = @fromBackingInt(9);
        try testing.expectError(error.InvalidImmediate, verify_mod.verify(gpa, &f));
        f.instPtr(ci).data.call.sysv_varargs_fp_count = ir.SysVVarArgsFpCount.fromCount(8);

        // Under-counted `fp_count < fp_reg_args` (2 FP args with fp_count = 1) MUST fail verify!
        f.instPtr(c2).data.call.sysv_varargs_fp_count = ir.SysVVarArgsFpCount.fromCount(1);
        try testing.expectError(error.InvalidImmediate, verify_mod.verify(gpa, &f));
        f.instPtr(c2).data.call.sysv_varargs_fp_count = ir.SysVVarArgsFpCount.fromCount(2);

        f.instPtr(ci).data.call.sysv_varargs_fp_count = ir.SysVVarArgsFpCount.fromCount(0);
        try testing.expectError(error.InvalidImmediate, verify_mod.verify(gpa, &f));
        f.instPtr(ci).data.call.sysv_varargs_fp_count = ir.SysVVarArgsFpCount.fromCount(2);

        // Non-SysV cc (`cc == 0` / `.auto`) with `sysv_varargs_fp_count != .none` MUST fail verify!
        f.instPtr(c0).data.call.cc = 0;
        try testing.expectError(error.InvalidImmediate, verify_mod.verify(gpa, &f));
        f.instPtr(c0).data.call.cc = sysv_cc;

        f.instPtr(ci).data.call.cc = 0;
        try testing.expectError(error.InvalidImmediate, verify_mod.verify(gpa, &f));
    }

    // 3. func_cache key sensitivity for direct & indirect SysV varargs fp_count + blob round-trip.
    {
        const cache_cfg = defaultTestCacheConfig();
        var f = Func.init("sysv_va_cache", t64);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const p0 = try f.addBlockParam(gpa, bb0, .ptr);
        const c = try f.addCall(gpa, bb0, .void, .nav, 1, sysv_cc, &.{p0});
        _ = try f.addRet(gpa, bb0, &.{});

        var k_none = try func_cache.computeKey(gpa, &f, cache_cfg);
        defer k_none.deinit(gpa);

        f.instPtr(c).data.call.sysv_varargs_fp_count = ir.SysVVarArgsFpCount.fromCount(0);
        var k_zero = try func_cache.computeKey(gpa, &f, cache_cfg);
        defer k_zero.deinit(gpa);

        f.instPtr(c).data.call.sysv_varargs_fp_count = ir.SysVVarArgsFpCount.fromCount(2);
        var k_two = try func_cache.computeKey(gpa, &f, cache_cfg);
        defer k_two.deinit(gpa);

        try testing.expect(!std.mem.eql(u8, &k_none.digest, &k_zero.digest));
        try testing.expect(!std.mem.eql(u8, &k_zero.digest, &k_two.digest));
        try testing.expect(!std.mem.eql(u8, &k_none.digest, &k_two.digest));

        // Indirect call key sensitivity.
        var fi = Func.init("sysv_va_cache_ind", t64);
        defer fi.deinit(gpa);
        const ibb = try fi.addBlock(gpa);
        const fn_p = try fi.addBlockParam(gpa, ibb, .ptr);
        const iargs = try fi.addInstList(gpa, &.{fn_p});
        const ic = try fi.appendInst(gpa, ibb, .call_indirect, .void, .{
            .call = .{ .sym_kind = .nav, .sym_id = 0, .args = iargs, .cc = sysv_cc },
        });
        _ = try fi.addRet(gpa, ibb, &.{});

        var ki_none = try func_cache.computeKey(gpa, &fi, cache_cfg);
        defer ki_none.deinit(gpa);
        fi.instPtr(ic).data.call.sysv_varargs_fp_count = ir.SysVVarArgsFpCount.fromCount(0);
        var ki_zero = try func_cache.computeKey(gpa, &fi, cache_cfg);
        defer ki_zero.deinit(gpa);
        try testing.expect(!std.mem.eql(u8, &ki_none.digest, &ki_zero.digest));

        // Serialize / deserialize round-trip at version 24.
        var tags = [_]u8{1};
        var ops = [_]u8{2};
        var data = [_][func_cache.INST_DATA_WIRE_SIZE]u8{.{ 0, 1, 2, 3, 4, 5, 6, 7 }};
        const blob: func_cache.CachedMirBlob = .{
            .total_stack_bytes = 16,
            .tags = &tags,
            .ops = &ops,
            .data = &data,
            .extra = &.{},
            .table = &.{},
            .patches = &.{},
        };
        const bytes = try func_cache.serialize(gpa, &blob);
        defer gpa.free(bytes);
        var decoded = (try func_cache.deserialize(gpa, bytes, 0, 0)) orelse return error.TestUnexpectedResult;
        defer decoded.deinit(gpa);
        try testing.expectEqual(@as(u32, 16), decoded.total_stack_bytes);
        try testing.expectEqualSlices(u8, &tags, decoded.tags);
    }

    // 4. AArch64 ISel cleanly rejects SysV varargs metadata.
    {
        var fa = Func.init("a64_reject_sysv_va", t64);
        defer fa.deinit(gpa);
        const bb0 = try fa.addBlock(gpa);
        const p0 = try fa.addBlockParam(gpa, bb0, .ptr);
        const c = try fa.addCall(gpa, bb0, .void, .nav, 1, sysv_cc, &.{p0});
        fa.instPtr(c).data.call.sysv_varargs_fp_count = ir.SysVVarArgsFpCount.fromCount(0);
        _ = try fa.addRet(gpa, bb0, &.{});

        var cfg = try Cfg.compute(gpa, &fa);
        defer cfg.deinit(gpa);
        try testing.expectError(error.Unsupported, a64_isel.select(gpa, &fa, &cfg, .{}));
    }
}

test "Wave A Rank 3 (GVN): boolean zext & select icmp folding and clz/ctz/popcnt knownPossibleOneBits" {
    const gpa = testing.allocator;
    const t64: TargetConfig = .{ .ptr_bits = 64, .endian = .little };

    // 1. Boolean zext chains: `icmp(ne, zext(x: i1), 0) -> x`, `eq 1 -> x`, `eq 0 -> !x`,
    //    transitive `zext(zext(x: i1))`, constant-on-LHS, and unsigned/signed comparisons.
    {
        var f = Func.init("gvn_bool_zext_icmp", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i1);
        const bb0 = try f.addBlock(gpa);
        const a = try f.addBlockParam(gpa, bb0, .i64);
        const b = try f.addBlockParam(gpa, bb0, .i64);
        const z0_32 = try f.addIconst(gpa, bb0, .i32, 0);
        const z1_32 = try f.addIconst(gpa, bb0, .i32, 1);
        const z2_32 = try f.addIconst(gpa, bb0, .i32, 2);

        const cmp = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = a, .b = b } });
        const zx1 = try f.appendInst(gpa, bb0, .zext, .i8, .{ .un = .{ .a = cmp } });
        const zx2 = try f.appendInst(gpa, bb0, .zext, .i32, .{ .un = .{ .a = zx1 } });

        // `0 != zext(zext(cmp))` -> `cmp`
        const r_ne0 = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = z0_32, .b = zx2 } });
        // `zext(zext(cmp)) == 1` -> `cmp`
        const r_eq1 = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = zx2, .b = z1_32 } });
        // `zext(zext(cmp)) >s 0` -> `cmp`
        const r_sgt0 = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .sgt, .a = zx2, .b = z0_32 } });
        // `zext(zext(cmp)) <u 2` -> `1`
        const r_ult2 = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = zx2, .b = z2_32 } });
        // `zext(zext(cmp)) == 0` -> `!cmp` -> `icmp(uge, a, b)`
        const r_eq0 = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = zx2, .b = z0_32 } });
        // `zext(zext(cmp)) <=u 0` -> `!cmp` -> `icmp(uge, a, b)`
        const r_ule0 = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ule, .a = zx2, .b = z0_32 } });

        // Combine: `(r_ne0 & r_eq1 & r_sgt0 & r_ult2) ^ (r_eq0 & r_ule0)` -> `cmp ^ !cmp`
        const t1 = try f.appendInst(gpa, bb0, .bit_and, .i1, .{ .bin = .{ .a = r_ne0, .b = r_eq1 } });
        const t2 = try f.appendInst(gpa, bb0, .bit_and, .i1, .{ .bin = .{ .a = t1, .b = r_sgt0 } });
        const t3 = try f.appendInst(gpa, bb0, .bit_and, .i1, .{ .bin = .{ .a = t2, .b = r_ult2 } });
        const t4 = try f.appendInst(gpa, bb0, .bit_and, .i1, .{ .bin = .{ .a = r_eq0, .b = r_ule0 } });
        const out = try f.appendInst(gpa, bb0, .bit_or, .i1, .{ .bin = .{ .a = t3, .b = t4 } });
        _ = try f.addRet(gpa, bb0, &.{out});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        _ = try gvn.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);

        // Zero `.zext` instructions should survive after GVN + pure DCE!
        for (f.blockConst(bb0).insts.items) |iid| {
            try testing.expect(f.instConst(iid).op != .zext);
        }
        // Evaluate across (a < b), (a == b), (a > b): `cmp | !cmp` must always be 1!
        for ([_][2]u64{ .{ 3, 7 }, .{ 5, 5 }, .{ 9, 2 } }) |pair| {
            const rv = eval_mod.evalSsaFunc(&f, &.{ pair[0], pair[1] });
            try testing.expect(eval_mod.EvalResult.eql(.{ .ok = 1 }, rv));
        }
    }

    // 2. `icmp(cond, select(c, C1, C2), K)` for `eq`, `ne`, `ult`, `sgt`.
    {
        var f = Func.init("gvn_select_const_icmp", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i1);
        const bb0 = try f.addBlock(gpa);
        const c = try f.addBlockParam(gpa, bb0, .i1);
        const c3 = try f.addIconst(gpa, bb0, .i32, 3);
        const c5 = try f.addIconst(gpa, bb0, .i32, 5);
        const c10 = try f.addIconst(gpa, bb0, .i32, 10);
        const neg1 = try f.addIconst(gpa, bb0, .i32, @as(u32, @bitCast(@as(i32, -1))));
        const z0 = try f.addIconst(gpa, bb0, .i32, 0);

        const s_3_10 = try f.appendInst(gpa, bb0, .select, .i32, .{ .select = .{ .cond = c, .t = c3, .f = c10 } });
        const s_n1_5 = try f.appendInst(gpa, bb0, .select, .i32, .{ .select = .{ .cond = c, .t = neg1, .f = c5 } });

        // `select(c, 3, 10) == 3` -> `c`
        const k1 = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = s_3_10, .b = c3 } });
        // `select(c, 3, 10) != 10` -> `c`
        const k2 = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = s_3_10, .b = c10 } });
        // `select(c, 3, 10) <u 5` -> `c`
        const k3 = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = s_3_10, .b = c5 } });
        // `select(c, -1, 5) >s 0` -> `!c`
        const k4 = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .sgt, .a = s_n1_5, .b = z0 } });
        // `select(c, 3, 10) == 5` -> `0`
        const k5 = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = s_3_10, .b = c5 } });

        const a1 = try f.appendInst(gpa, bb0, .bit_and, .i1, .{ .bin = .{ .a = k1, .b = k2 } });
        const a2 = try f.appendInst(gpa, bb0, .bit_and, .i1, .{ .bin = .{ .a = a1, .b = k3 } });
        const not_k4 = try f.appendInst(gpa, bb0, .bit_not, .i1, .{ .un = .{ .a = k4 } });
        const a3 = try f.appendInst(gpa, bb0, .bit_and, .i1, .{ .bin = .{ .a = a2, .b = not_k4 } });
        const res = try f.appendInst(gpa, bb0, .bit_or, .i1, .{ .bin = .{ .a = a3, .b = k5 } });
        _ = try f.addRet(gpa, bb0, &.{res});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        _ = try gvn.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);

        // Every `select` and `icmp` must fold away, leaving `ret(c)` directly!
        for (f.blockConst(bb0).insts.items) |iid| {
            const op = f.instConst(iid).op;
            try testing.expect(op != .select and op != .icmp);
        }
        const term = f.instConst(f.blockConst(bb0).terminator().?);
        try testing.expectEqual(c, f.extraInsts(term.data.ret.vals)[0]);
    }

    // 3. `clz`/`ctz`/`popcnt` `knownPossibleOneBits`:
    //    - `clz32(x) & 0x3f -> clz32(x)`, `ctz32(x) & 0x3f -> ctz32(x)`, `popcnt32(x) & 0x3f -> popcnt32(x)`
    //    - `clz64(x) & 0x7f -> clz64(x)`
    //    - `clz64(x) & 0x3f` MUST NOT fold (`clz64(0) == 64` has bit 6 set!)
    //    - `clz32(x) & 0x1f` MUST NOT fold (`clz32(0) == 32` has bit 5 set!)
    {
        var f = Func.init("gvn_bitcount_mask_fold", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);
        const bb0 = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, .i32);
        const m3f = try f.addIconst(gpa, bb0, .i32, 0x3f);

        const c1 = try f.appendInst(gpa, bb0, .clz, .i32, .{ .un = .{ .a = x } });
        const a1 = try f.appendInst(gpa, bb0, .bit_and, .i32, .{ .bin = .{ .a = c1, .b = m3f } });
        const c2 = try f.appendInst(gpa, bb0, .ctz, .i32, .{ .un = .{ .a = x } });
        const a2 = try f.appendInst(gpa, bb0, .bit_and, .i32, .{ .bin = .{ .a = c2, .b = m3f } });
        const c3 = try f.appendInst(gpa, bb0, .popcnt, .i32, .{ .un = .{ .a = x } });
        const a3 = try f.appendInst(gpa, bb0, .bit_and, .i32, .{ .bin = .{ .a = c3, .b = m3f } });
        const s1 = try f.appendInst(gpa, bb0, .add, .i32, .{ .bin = .{ .a = a1, .b = a2 } });
        const s2 = try f.appendInst(gpa, bb0, .add, .i32, .{ .bin = .{ .a = s1, .b = a3 } });
        _ = try f.addRet(gpa, bb0, &.{s2});

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        _ = try gvn.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);

        for (f.blockConst(bb0).insts.items) |iid| {
            try testing.expect(f.instConst(iid).op != .bit_and);
        }
    }
    {
        // Negative safety check: `clz64(0) == 64 = 0x40`, so `& 0x3f` MUST NOT be folded!
        var f = Func.init("gvn_clz64_mask_3f_keep", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, .i64);
        const m3f = try f.addIconst(gpa, bb0, .i64, 0x3f);
        const m7f = try f.addIconst(gpa, bb0, .i64, 0x7f);
        const c64 = try f.appendInst(gpa, bb0, .clz, .i64, .{ .un = .{ .a = x } });
        const kept = try f.appendInst(gpa, bb0, .bit_and, .i64, .{ .bin = .{ .a = c64, .b = m3f } });
        const folded = try f.appendInst(gpa, bb0, .bit_and, .i64, .{ .bin = .{ .a = c64, .b = m7f } });
        const sum = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = kept, .b = folded } });
        _ = try f.addRet(gpa, bb0, &.{sum});

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        _ = try gvn.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);

        var and_count: usize = 0;
        for (f.blockConst(bb0).insts.items) |iid| {
            if (f.instConst(iid).op == .bit_and) and_count += 1;
        }
        try testing.expectEqual(@as(usize, 1), and_count);
        // At x = 0: `(64 & 0x3f) + (64 & 0x7f) == 0 + 64 == 64`.
        const rv = eval_mod.evalSsaFunc(&f, &.{0});
        try testing.expect(eval_mod.EvalResult.eql(.{ .ok = 64 }, rv));
    }
}

test "Wave A Rank 3 (simplify_cfg): constant icmp and zext-wrapped icmp on br_if" {
    const gpa = testing.allocator;
    const t64: TargetConfig = .{ .ptr_bits = 64, .endian = .little };

    // 1. `br_if(icmp(eq, iconst(1), iconst(1)))` folds directly without GVN.
    {
        var f = Func.init("cfg_br_if_const_icmp", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const bb_t = try f.addBlock(gpa);
        const bb_e = try f.addBlock(gpa);

        const c1a = try f.addIconst(gpa, bb0, .i8, 1);
        const c1b = try f.addIconst(gpa, bb0, .i8, 1);
        const cmp = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = c1a, .b = c1b } });
        _ = try f.addBrIf(gpa, bb0, cmp, bb_t, &.{}, bb_e, &.{});

        const r1 = try f.addIconst(gpa, bb_t, .i64, 42);
        _ = try f.addRet(gpa, bb_t, &.{r1});
        const r2 = try f.addIconst(gpa, bb_e, .i64, 99);
        _ = try f.addRet(gpa, bb_e, &.{r2});

        try verify_mod.verify(gpa, &f);
        const stats = try simplify_cfg.run(gpa, &f);
        try verify_mod.verify(gpa, &f);
        try testing.expect(stats.branches_folded >= 1);
        try testing.expectEqual(@as(usize, 1), f.blocks.items.len);
        const rv = eval_mod.evalSsaFunc(&f, &.{});
        try testing.expect(eval_mod.EvalResult.eql(.{ .ok = 42 }, rv));
    }

    // 2. `br_if(icmp(ne, zext(x: i1), 0))` and `br_if(icmp(eq, zext(x: i1), 0))` strip to `br_if(x)`.
    {
        var f = Func.init("cfg_br_if_zext_bool", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const bb_t = try f.addBlock(gpa);
        const bb_e = try f.addBlock(gpa);

        const flag = try f.addBlockParam(gpa, bb0, .i1);
        const zx = try f.appendInst(gpa, bb0, .zext, .i32, .{ .un = .{ .a = flag } });
        const z0 = try f.addIconst(gpa, bb0, .i32, 0);
        const cmp = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = zx, .b = z0 } });
        _ = try f.addBrIf(gpa, bb0, cmp, bb_t, &.{}, bb_e, &.{});

        const r1 = try f.addIconst(gpa, bb_t, .i64, 10);
        _ = try f.addRet(gpa, bb_t, &.{r1});
        const r2 = try f.addIconst(gpa, bb_e, .i64, 20);
        _ = try f.addRet(gpa, bb_e, &.{r2});

        try verify_mod.verify(gpa, &f);
        _ = try simplify_cfg.run(gpa, &f);
        try verify_mod.verify(gpa, &f);

        const term = f.instConst(f.blockConst(bb0).terminator().?);
        try testing.expectEqual(ir.Opcode.br_if, term.op);
        try testing.expectEqual(flag, term.data.br_if.cond);

        // `flag == 0` -> `cmp == true` -> 10; `flag == 1` -> `cmp == false` -> 20.
        try testing.expect(eval_mod.EvalResult.eql(.{ .ok = 10 }, eval_mod.evalSsaFunc(&f, &.{0})));
        try testing.expect(eval_mod.EvalResult.eql(.{ .ok = 20 }, eval_mod.evalSsaFunc(&f, &.{1})));
    }
}

test "Wave B Rank 2A & 4A: pure-SysV 16B frame_layout, low-use remat over fresh callee-saved regs, and cache v25" {
    const gpa = testing.allocator;
    const t64: TargetConfig = .{ .ptr_bits = 64, .endian = .little };

    // 1. Cache format version bumped for Wave B MIR changes.
    try testing.expect(func_cache.CACHE_FORMAT_VERSION >= 25);

    // 2. Pure-SysV caller with `has_avx = true` needs ONLY 16B stack alignment (no dynamic `and $-32`),
    //    whereas Zig `.auto` caller with `has_avx = true` still gets 32B dynamic alignment.
    {
        var f = Func.init("sysv_16b_align", t64);
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        const bb0 = try f.addBlock(gpa);
        _ = try f.addRet(gpa, bb0, &.{});

        var c_layout = try frame_layout.compute(gpa, &f, .{
            .outgoing_calls = .c_abi_only,
            .has_avx = true,
        });
        defer c_layout.deinit(gpa);
        try testing.expect(c_layout.has_frame);
        try testing.expectEqual(@as(u32, 16), c_layout.stack_align);
        try testing.expect(!c_layout.needs_dynamic_align);
        try testing.expectEqual(@as(u32, 0), c_layout.dynamic_align_pad_bytes);

        var auto_layout = try frame_layout.compute(gpa, &f, .{
            .outgoing_calls = .includes_auto,
            .has_avx = true,
        });
        defer auto_layout.deinit(gpa);
        try testing.expectEqual(@as(u32, 16), auto_layout.stack_align);
        try testing.expect(!auto_layout.needs_dynamic_align);
        try testing.expectEqual(@as(u32, 0), auto_layout.dynamic_align_pad_bytes);

        // Legacy `.has_calls = true` with default `.outgoing_calls = .none` also stays 16B unless `call_stack_align > 16`.
        var legacy_layout = try frame_layout.compute(gpa, &f, .{
            .has_calls = true,
            .has_avx = true,
        });
        defer legacy_layout.deinit(gpa);
        try testing.expectEqual(@as(u32, 16), legacy_layout.stack_align);
        try testing.expect(!legacy_layout.needs_dynamic_align);

        // Tail-call-only leaf (`.outgoing_calls = .none`, `.has_calls = false`, 0 locals, 0 saved regs) is frameless!
        var tail_layout = try frame_layout.compute(gpa, &f, .{
            .outgoing_calls = .none,
            .has_avx = true,
        });
        defer tail_layout.deinit(gpa);
        try testing.expect(!tail_layout.has_frame);
        try testing.expectEqual(@as(u32, 8), tail_layout.totalStackBytes(0));

        // Pure-SysV caller AND leaf with 32B-aligned `.v256` spill slots (emitted via unaligned
        // `vmovdqu`) MUST stay 16B aligned with zero dynamic `and $-32, %rsp`!
        const ymm_spills = [_]regalloc.SpillSlotInfo{
            .{ .size = 8, .alignment = 8 },
            .{ .size = 32, .alignment = 32 },
        };
        var c_ymm_layout = try frame_layout.compute(gpa, &f, .{
            .outgoing_calls = .c_abi_only,
            .spill_slots = &ymm_spills,
            .has_avx = true,
        });
        defer c_ymm_layout.deinit(gpa);
        try testing.expectEqual(@as(u32, 16), c_ymm_layout.stack_align);
        try testing.expect(!c_ymm_layout.needs_dynamic_align);

        var leaf_ymm_layout = try frame_layout.compute(gpa, &f, .{
            .outgoing_calls = .none,
            .spill_slots = &ymm_spills,
            .has_avx = true,
        });
        defer leaf_ymm_layout.deinit(gpa);
        try testing.expectEqual(@as(u32, 16), leaf_ymm_layout.stack_align);
        try testing.expect(!leaf_ymm_layout.needs_dynamic_align);
    }

    // 3. Regalloc Rank 4A: `lappend`-shaped function with 3 low-use `is_remat` constants live
    //    across a call MUST NOT dirty fresh callee-saved GP registers (uses `.remat` instead),
    //    while a hot loop constant (loop_depth >= 1) STILL gets a callee-saved register!
    {
        const td: mach.TargetDesc = .{
            .gp_allocatable = 0b1111_0111, // caller: 0,1,2; callee-saved: 4,5,6,7; scratch: 3
            .fp_allocatable = 0b0000_0011,
            .gp_caller_saved = 0b0000_0111,
            .gp_callee_saved = 0b1111_0000,
            .fp_caller_saved = 0b0000_0011,
            .fp_callee_saved = 0,
            .scratch_gp = mach.PhysReg.fromIndex(3),
            .scratch_fp = mach.PhysReg.fromIndex(7),
        };
        var vf = mach.VFunc.init("lappend_remat_cold", td);
        defer vf.deinit(gpa);
        const mb0 = try vf.addBlock(gpa);
        const p_live = try vf.addVReg(gpa, .gp, 8);
        const c0 = try vf.addVReg(gpa, .gp, 8);
        const c1 = try vf.addVReg(gpa, .gp, 8);
        const c5 = try vf.addVReg(gpa, .gp, 8);
        const sum1 = try vf.addVReg(gpa, .gp, 8);
        const sum2 = try vf.addVReg(gpa, .gp, 8);
        const sum3 = try vf.addVReg(gpa, .gp, 8);

        _ = try vf.appendInst(gpa, mb0, 1, &.{.{ .vreg = p_live, .kind = .def, .constraint = .{ .fixed = mach.PhysReg.fromIndex(0) } }}, .{});
        _ = try vf.appendInst(gpa, mb0, 2, &.{.{ .vreg = c0, .kind = .def }}, .{ .flags = .{ .is_remat = true } });
        _ = try vf.appendInst(gpa, mb0, 2, &.{.{ .vreg = c1, .kind = .def }}, .{ .flags = .{ .is_remat = true } });
        _ = try vf.appendInst(gpa, mb0, 2, &.{.{ .vreg = c5, .kind = .def }}, .{ .flags = .{ .is_remat = true } });
        // Call clobbers all caller-saved GP regs.
        _ = try vf.appendInst(gpa, mb0, 3, &.{}, .{ .flags = .{ .is_call = true }, .clobbers_gp = td.gp_caller_saved });
        _ = try vf.appendInst(gpa, mb0, 4, &.{
            .{ .vreg = sum1, .kind = .def },
            .{ .vreg = p_live, .kind = .use },
            .{ .vreg = c0, .kind = .use },
        }, .{});
        _ = try vf.appendInst(gpa, mb0, 4, &.{
            .{ .vreg = sum2, .kind = .def },
            .{ .vreg = sum1, .kind = .use },
            .{ .vreg = c1, .kind = .use },
        }, .{});
        _ = try vf.appendInst(gpa, mb0, 4, &.{
            .{ .vreg = sum3, .kind = .def },
            .{ .vreg = sum2, .kind = .use },
            .{ .vreg = c5, .kind = .use },
        }, .{});
        _ = try vf.appendInst(gpa, mb0, 5, &.{.{ .vreg = sum3, .kind = .use, .constraint = .{ .fixed = mach.PhysReg.fromIndex(0) } }}, .{ .flags = .{ .is_terminator = true, .is_ret = true } });

        var alloc = try regalloc.allocate(gpa, &vf);
        defer alloc.deinit(gpa);

        // Only `p_live` should consume 1 callee-saved reg; the 3 cold constants MUST NOT push 3 more!
        try testing.expectEqual(@as(usize, 1), @popCount(alloc.used_callee_saved_gp));
        try testing.expect(alloc.vreg_homes[c0.index()] == .remat);
        try testing.expect(alloc.vreg_homes[c1.index()] == .remat);
        try testing.expect(alloc.vreg_homes[c5.index()] == .remat);

        // Contrast: a `is_remat` constant used inside a loop (depth 1) across a call STILL gets a callee-saved reg!
        var vf_loop = mach.VFunc.init("loop_remat_hot", td);
        defer vf_loop.deinit(gpa);
        const lb0 = try vf_loop.addBlock(gpa);
        const lb1 = try vf_loop.addBlock(gpa);
        vf_loop.blocks.items[lb1.index()].loop_depth = 1;
        const lb2 = try vf_loop.addBlock(gpa);
        const hc = try vf_loop.addVReg(gpa, .gp, 8);
        const acc_in = try vf_loop.addBlockParam(gpa, lb1, .gp, 8);
        const acc_next = try vf_loop.addVReg(gpa, .gp, 8);
        const init_v = try vf_loop.addVReg(gpa, .gp, 8);
        _ = try vf_loop.appendInst(gpa, lb0, 1, &.{.{ .vreg = init_v, .kind = .def, .constraint = .{ .fixed = mach.PhysReg.fromIndex(0) } }}, .{});
        _ = try vf_loop.appendInst(gpa, lb0, 2, &.{.{ .vreg = hc, .kind = .def }}, .{ .flags = .{ .is_remat = true } });
        _ = try vf_loop.appendInst(gpa, lb0, 6, &.{}, .{ .flags = .{ .is_terminator = true } });
        try vf_loop.addEdge(gpa, lb0, lb1, &.{init_v});

        _ = try vf_loop.appendInst(gpa, lb1, 3, &.{}, .{ .flags = .{ .is_call = true }, .clobbers_gp = td.gp_caller_saved });
        _ = try vf_loop.appendInst(gpa, lb1, 4, &.{
            .{ .vreg = acc_next, .kind = .def },
            .{ .vreg = acc_in, .kind = .use },
            .{ .vreg = hc, .kind = .use },
        }, .{});
        _ = try vf_loop.appendInst(gpa, lb1, 7, &.{.{ .vreg = acc_next, .kind = .use }}, .{ .flags = .{ .is_terminator = true } });
        try vf_loop.addEdge(gpa, lb1, lb1, &.{acc_next});
        try vf_loop.addEdge(gpa, lb1, lb2, &.{});

        _ = try vf_loop.appendInst(gpa, lb2, 5, &.{.{ .vreg = acc_next, .kind = .use, .constraint = .{ .fixed = mach.PhysReg.fromIndex(0) } }}, .{ .flags = .{ .is_terminator = true, .is_ret = true } });

        _ = try mach.splitCriticalEdges(gpa, &vf_loop);
        var alloc_loop = try regalloc.allocate(gpa, &vf_loop);
        defer alloc_loop.deinit(gpa);
        try testing.expect(alloc_loop.vreg_homes[hc.index()] == .reg);
    }
}

test "Wave C Rank 5: 64-bit & 128-bit split bitmask folding for char branch chains and 2-target br_table" {
    const gpa = testing.allocator;

    const buildCharChainFunc = struct {
        const RangeSpec = struct { lo: u8, hi: u8 };

        fn buildChain(alloc: std.mem.Allocator, name: []const u8, specs: []const RangeSpec) !Func {
            var f = Func.init(name, .{ .ptr_bits = 64, .endian = .little });
            errdefer f.deinit(alloc);
            try f.addRetType(alloc, .i64);

            var test_bbs = try alloc.alloc(ir.BlockId, specs.len);
            defer alloc.free(test_bbs);
            for (0..specs.len) |i| test_bbs[i] = try f.addBlock(alloc);
            const bb_hit = try f.addBlock(alloc);
            const bb_miss = try f.addBlock(alloc);

            const c_param = try f.addBlockParam(alloc, test_bbs[0], .i8);
            for (specs, 0..) |sp, i| {
                const cur = test_bbs[i];
                const next_bb = if (i + 1 < specs.len) test_bbs[i + 1] else bb_miss;
                const cond = if (sp.lo == sp.hi) blk_eq: {
                    const ck = try f.addIconst(alloc, cur, .i8, sp.lo);
                    break :blk_eq try f.appendInst(alloc, cur, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = c_param, .b = ck } });
                } else blk_rg: {
                    const clo = try f.addIconst(alloc, cur, .i8, sp.lo);
                    const diff = try f.appendInst(alloc, cur, .sub, .i8, .{ .bin = .{ .a = c_param, .b = clo } });
                    const cspan = try f.addIconst(alloc, cur, .i8, sp.hi - sp.lo);
                    break :blk_rg try f.appendInst(alloc, cur, .icmp, .i1, .{ .icmp = .{ .cond = .ule, .a = diff, .b = cspan } });
                };
                _ = try f.addBrIf(alloc, cur, cond, bb_hit, &.{}, next_bb, &.{});
            }

            const k1 = try f.addIconst(alloc, bb_hit, .i64, 1);
            _ = try f.addRet(alloc, bb_hit, &.{k1});
            const k0 = try f.addIconst(alloc, bb_miss, .i64, 0);
            _ = try f.addRet(alloc, bb_miss, &.{k0});
            try verify_mod.verify(alloc, &f);
            return f;
        }
    };

    // 1. 4-case 128-bit chain (`1..9`, `0xb..0xc`, `0xe..0x1f`, `0x7f`) stays below `min_for_128 = 6`
    //    (avoiding 10-byte `movabs` bloat on tiny 4-range ASCII switches like `Tokenizer` identifiers),
    //    while 6-case 128-bit chains collapse into a 128-bit split bitmask.
    {
        const specs4 = [_]buildCharChainFunc.RangeSpec{
            .{ .lo = 0x01, .hi = 0x09 },
            .{ .lo = 0x0b, .hi = 0x0c },
            .{ .lo = 0x0e, .hi = 0x1f },
            .{ .lo = 0x7f, .hi = 0x7f },
        };
        var orig4 = try buildCharChainFunc.buildChain(gpa, "ctrl_chars4_orig", &specs4);
        defer orig4.deinit(gpa);
        var opt4 = try buildCharChainFunc.buildChain(gpa, "ctrl_chars4_opt", &specs4);
        defer opt4.deinit(gpa);

        _ = try simplify_cfg.run(gpa, &opt4);
        try verify_mod.verify(gpa, &opt4);

        var has_select4 = false;
        for (opt4.blocks.items) |blk| {
            for (blk.insts.items) |iid| {
                if (opt4.instConst(iid).op == .select) has_select4 = true;
            }
        }
        try testing.expect(!has_select4);

        const specs6 = [_]buildCharChainFunc.RangeSpec{
            .{ .lo = 0x01, .hi = 0x09 },
            .{ .lo = 0x0b, .hi = 0x0c },
            .{ .lo = 0x0e, .hi = 0x1f },
            .{ .lo = 0x41, .hi = 0x46 },
            .{ .lo = 0x61, .hi = 0x66 },
            .{ .lo = 0x7f, .hi = 0x7f },
        };
        var orig = try buildCharChainFunc.buildChain(gpa, "ctrl_chars_orig", &specs6);
        defer orig.deinit(gpa);
        var opt = try buildCharChainFunc.buildChain(gpa, "ctrl_chars_opt", &specs6);
        defer opt.deinit(gpa);

        _ = try simplify_cfg.run(gpa, &opt);
        try verify_mod.verify(gpa, &opt);

        var br_count: usize = 0;
        var has_select = false;
        for (opt.blocks.items) |blk| {
            for (blk.insts.items) |iid| {
                const op = opt.instConst(iid).op;
                if (op == .br_if) br_count += 1;
                if (op == .select) has_select = true;
            }
        }
        try testing.expect(br_count <= 1);
        try testing.expect(has_select);

        for (0..256) |b| {
            const r_orig = eval_mod.evalSsaFunc(&orig, &.{b});
            const r_opt = eval_mod.evalSsaFunc(&opt, &.{b});
            try testing.expect(eval_mod.EvalResult.eql(r_orig, r_opt));
        }
    }

    // 2. Full 18-case HTTP/1.1 `isTchar` branch chain (`0..9`, `A..Z`, `a..z`, `!#$%&'*+-.^_`|~`) -> 128-bit split bitmask.
    {
        const specs = [_]buildCharChainFunc.RangeSpec{
            .{ .lo = '0', .hi = '9' },
            .{ .lo = 'A', .hi = 'Z' },
            .{ .lo = 'a', .hi = 'z' },
            .{ .lo = '!', .hi = '!' },
            .{ .lo = '#', .hi = '#' },
            .{ .lo = '$', .hi = '$' },
            .{ .lo = '%', .hi = '%' },
            .{ .lo = '&', .hi = '&' },
            .{ .lo = '\'', .hi = '\'' },
            .{ .lo = '*', .hi = '*' },
            .{ .lo = '+', .hi = '+' },
            .{ .lo = '-', .hi = '-' },
            .{ .lo = '.', .hi = '.' },
            .{ .lo = '^', .hi = '^' },
            .{ .lo = '_', .hi = '_' },
            .{ .lo = '`', .hi = '`' },
            .{ .lo = '|', .hi = '|' },
            .{ .lo = '~', .hi = '~' },
        };
        var orig = try buildCharChainFunc.buildChain(gpa, "http_istchar_orig", &specs);
        defer orig.deinit(gpa);
        var opt = try buildCharChainFunc.buildChain(gpa, "http_istchar_opt", &specs);
        defer opt.deinit(gpa);

        _ = try simplify_cfg.run(gpa, &opt);
        try verify_mod.verify(gpa, &opt);

        var br_count: usize = 0;
        var has_select = false;
        for (opt.blocks.items) |blk| {
            for (blk.insts.items) |iid| {
                const op = opt.instConst(iid).op;
                if (op == .br_if) br_count += 1;
                if (op == .select) has_select = true;
            }
        }
        try testing.expect(br_count <= 1);
        try testing.expect(has_select);

        for (0..256) |b| {
            const r_orig = eval_mod.evalSsaFunc(&orig, &.{b});
            const r_opt = eval_mod.evalSsaFunc(&opt, &.{b});
            try testing.expect(eval_mod.EvalResult.eql(r_orig, r_opt));
        }
    }

    // 3. Small 64-bit span chain (`'a'..'z'`, `'_'`, `'^'`) collapses to single 64-bit bitmask (no split select).
    {
        const specs = [_]buildCharChainFunc.RangeSpec{
            .{ .lo = 'a', .hi = 'z' },
            .{ .lo = '_', .hi = '_' },
            .{ .lo = '^', .hi = '^' },
        };
        var orig = try buildCharChainFunc.buildChain(gpa, "ident_64_orig", &specs);
        defer orig.deinit(gpa);
        var opt = try buildCharChainFunc.buildChain(gpa, "ident_64_opt", &specs);
        defer opt.deinit(gpa);

        _ = try simplify_cfg.run(gpa, &opt);
        try verify_mod.verify(gpa, &opt);

        var br_count: usize = 0;
        var has_shr = false;
        for (opt.blocks.items) |blk| {
            for (blk.insts.items) |iid| {
                const op = opt.instConst(iid).op;
                if (op == .br_if) br_count += 1;
                if (op == .shr_u) has_shr = true;
            }
        }
        try testing.expect(br_count <= 1);
        try testing.expect(has_shr);

        for (0..256) |b| {
            const r_orig = eval_mod.evalSsaFunc(&orig, &.{b});
            const r_opt = eval_mod.evalSsaFunc(&opt, &.{b});
            try testing.expect(eval_mod.EvalResult.eql(r_orig, r_opt));
        }
    }

    // 4. 2-target `br_table` (`switch`) for HTTP/1.1 `isTchar` collapses to 128-bit split bitmask.
    {
        const buildTcharSwitch = struct {
            fn build(alloc: std.mem.Allocator) !Func {
                var f = Func.init("http_istchar_br_table", .{ .ptr_bits = 64, .endian = .little });
                errdefer f.deinit(alloc);
                try f.addRetType(alloc, .i64);
                const bb0 = try f.addBlock(alloc);
                const bb_hit = try f.addBlock(alloc);
                const bb_miss = try f.addBlock(alloc);
                const c = try f.addBlockParam(alloc, bb0, .i8);
                const cases = [_]Func.SwitchCaseInput{
                    .{ .lo = '0', .hi = '9', .target = bb_hit, .args = &.{} },
                    .{ .lo = 'A', .hi = 'Z', .target = bb_hit, .args = &.{} },
                    .{ .lo = 'a', .hi = 'z', .target = bb_hit, .args = &.{} },
                    .{ .lo = '!', .hi = '!', .target = bb_hit, .args = &.{} },
                    .{ .lo = '#', .hi = '\'', .target = bb_hit, .args = &.{} },
                    .{ .lo = '*', .hi = '+', .target = bb_hit, .args = &.{} },
                    .{ .lo = '-', .hi = '.', .target = bb_hit, .args = &.{} },
                    .{ .lo = '^', .hi = '`', .target = bb_hit, .args = &.{} },
                    .{ .lo = '|', .hi = '|', .target = bb_hit, .args = &.{} },
                    .{ .lo = '~', .hi = '~', .target = bb_hit, .args = &.{} },
                };
                _ = try f.addBrTable(alloc, bb0, c, bb_miss, &.{}, &cases);
                const k1 = try f.addIconst(alloc, bb_hit, .i64, 1);
                _ = try f.addRet(alloc, bb_hit, &.{k1});
                const k0 = try f.addIconst(alloc, bb_miss, .i64, 0);
                _ = try f.addRet(alloc, bb_miss, &.{k0});
                try verify_mod.verify(alloc, &f);
                return f;
            }
        }.build;

        var orig = try buildTcharSwitch(gpa);
        defer orig.deinit(gpa);
        var opt = try buildTcharSwitch(gpa);
        defer opt.deinit(gpa);

        _ = try simplify_cfg.run(gpa, &opt);
        try verify_mod.verify(gpa, &opt);

        var has_br_table = false;
        var has_shr = false;
        for (opt.blocks.items) |blk| {
            for (blk.insts.items) |iid| {
                const op = opt.instConst(iid).op;
                if (op == .br_table) has_br_table = true;
                if (op == .shr_u) has_shr = true;
            }
        }
        try testing.expect(!has_br_table);
        try testing.expect(has_shr);

        for (0..256) |b| {
            const r_orig = eval_mod.evalSsaFunc(&orig, &.{b});
            const r_opt = eval_mod.evalSsaFunc(&opt, &.{b});
            try testing.expect(eval_mod.EvalResult.eql(r_orig, r_opt));
        }
    }

    // 5. Negative guards: side effect in intermediate block, mismatched `hit_bb` args,
    //    and values >= 128 with span >= 64 MUST NOT transform.
    {
        // 5a. Side effect (`store`) in intermediate block.
        var f_se = Func.init("chain_side_effect_guard", .{ .ptr_bits = 64, .endian = .little });
        defer f_se.deinit(gpa);
        try f_se.addRetType(gpa, .i64);
        const b0 = try f_se.addBlock(gpa);
        const b1 = try f_se.addBlock(gpa);
        const b2 = try f_se.addBlock(gpa);
        const b3 = try f_se.addBlock(gpa);
        const bh = try f_se.addBlock(gpa);
        const bm = try f_se.addBlock(gpa);
        const c = try f_se.addBlockParam(gpa, b0, .i8);
        const p = try f_se.addBlockParam(gpa, b0, .ptr);
        const k10 = try f_se.addIconst(gpa, b0, .i8, 10);
        const cmp0 = try f_se.appendInst(gpa, b0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = c, .b = k10 } });
        _ = try f_se.addBrIf(gpa, b0, cmp0, bh, &.{}, b1, &.{});
        const k20 = try f_se.addIconst(gpa, b1, .i8, 20);
        _ = try f_se.appendInst(gpa, b1, .store, .void, .{ .store = .{ .ptr = p, .val = k20, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        const cmp1 = try f_se.appendInst(gpa, b1, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = c, .b = k20 } });
        _ = try f_se.addBrIf(gpa, b1, cmp1, bh, &.{}, b2, &.{});
        const k30 = try f_se.addIconst(gpa, b2, .i8, 30);
        const cmp2 = try f_se.appendInst(gpa, b2, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = c, .b = k30 } });
        _ = try f_se.addBrIf(gpa, b2, cmp2, bh, &.{}, b3, &.{});
        const k120 = try f_se.addIconst(gpa, b3, .i8, 120);
        const cmp3 = try f_se.appendInst(gpa, b3, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = c, .b = k120 } });
        _ = try f_se.addBrIf(gpa, b3, cmp3, bh, &.{}, bm, &.{});
        const r1 = try f_se.addIconst(gpa, bh, .i64, 1);
        _ = try f_se.addRet(gpa, bh, &.{r1});
        const r0 = try f_se.addIconst(gpa, bm, .i64, 0);
        _ = try f_se.addRet(gpa, bm, &.{r0});
        try verify_mod.verify(gpa, &f_se);

        _ = try simplify_cfg.run(gpa, &f_se);
        try verify_mod.verify(gpa, &f_se);
        var has_store = false;
        var has_shr = false;
        for (f_se.blocks.items) |blk| {
            for (blk.insts.items) |iid| {
                if (f_se.instConst(iid).op == .store) has_store = true;
                if (f_se.instConst(iid).op == .shr_u) has_shr = true;
            }
        }
        try testing.expect(has_store);
        try testing.expect(!has_shr);

        // 5b. Values >= 128 with span >= 64 (`0x10, 0x20, 0x30, 0x90`) MUST NOT fold to bitmask.
        const hi_specs = [_]buildCharChainFunc.RangeSpec{
            .{ .lo = 0x10, .hi = 0x10 },
            .{ .lo = 0x20, .hi = 0x20 },
            .{ .lo = 0x30, .hi = 0x30 },
            .{ .lo = 0x90, .hi = 0x90 },
        };
        var f_hi = try buildCharChainFunc.buildChain(gpa, "chain_ge128_guard", &hi_specs);
        defer f_hi.deinit(gpa);
        _ = try simplify_cfg.run(gpa, &f_hi);
        try verify_mod.verify(gpa, &f_hi);
        var hi_br: usize = 0;
        for (f_hi.blocks.items) |blk| {
            for (blk.insts.items) |iid| {
                if (f_hi.instConst(iid).op == .br_if) hi_br += 1;
            }
        }
        try testing.expect(hi_br >= 2);

        // 5c. Mismatched `hit_bb` args MUST NOT collapse chain across the mismatch.
        var f_ma = Func.init("chain_mismatch_args_guard", .{ .ptr_bits = 64, .endian = .little });
        defer f_ma.deinit(gpa);
        try f_ma.addRetType(gpa, .i64);
        const m0 = try f_ma.addBlock(gpa);
        const m1 = try f_ma.addBlock(gpa);
        const m2 = try f_ma.addBlock(gpa);
        const m3 = try f_ma.addBlock(gpa);
        const mh = try f_ma.addBlock(gpa);
        const mm = try f_ma.addBlock(gpa);
        const mc = try f_ma.addBlockParam(gpa, m0, .i8);
        const a1 = try f_ma.addIconst(gpa, m0, .i64, 1);
        const a2 = try f_ma.addIconst(gpa, m0, .i64, 2);
        const mh_p = try f_ma.addBlockParam(gpa, mh, .i64);
        const mc0 = try f_ma.appendInst(gpa, m0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = mc, .b = try f_ma.addIconst(gpa, m0, .i8, 10) } });
        _ = try f_ma.addBrIf(gpa, m0, mc0, mh, &.{a1}, m1, &.{});
        const mc1 = try f_ma.appendInst(gpa, m1, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = mc, .b = try f_ma.addIconst(gpa, m1, .i8, 20) } });
        _ = try f_ma.addBrIf(gpa, m1, mc1, mh, &.{a2}, m2, &.{});
        const mc2 = try f_ma.appendInst(gpa, m2, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = mc, .b = try f_ma.addIconst(gpa, m2, .i8, 30) } });
        _ = try f_ma.addBrIf(gpa, m2, mc2, mh, &.{a1}, m3, &.{});
        const mc3 = try f_ma.appendInst(gpa, m3, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = mc, .b = try f_ma.addIconst(gpa, m3, .i8, 120) } });
        _ = try f_ma.addBrIf(gpa, m3, mc3, mh, &.{a1}, mm, &.{});
        _ = try f_ma.addRet(gpa, mh, &.{mh_p});
        _ = try f_ma.addRet(gpa, mm, &.{try f_ma.addIconst(gpa, mm, .i64, 0)});
        try verify_mod.verify(gpa, &f_ma);

        _ = try simplify_cfg.run(gpa, &f_ma);
        try verify_mod.verify(gpa, &f_ma);
        try testing.expect(eval_mod.EvalResult.eql(.{ .ok = 1 }, eval_mod.evalSsaFunc(&f_ma, &.{10})));
        try testing.expect(eval_mod.EvalResult.eql(.{ .ok = 2 }, eval_mod.evalSsaFunc(&f_ma, &.{20})));
        try testing.expect(eval_mod.EvalResult.eql(.{ .ok = 1 }, eval_mod.evalSsaFunc(&f_ma, &.{120})));
        try testing.expect(eval_mod.EvalResult.eql(.{ .ok = 0 }, eval_mod.evalSsaFunc(&f_ma, &.{99})));
    }
}

test "Wave C Rank 6B: multi-exit counted loop rotation with early-exit landing pad & multi-pred preheader" {
    const gpa = testing.allocator;

    // 1. `mandelbrot`-shaped loop with an intermediate early-exit landing pad `bb_break`
    //    (dominated by `bb_body`, NOT in `in_loop` because it never reaches the latch)
    //    merging into `bb_exit`, where `bb_exit` directly uses header param `it`!
    {
        const buildMandelLandingPad = struct {
            fn build(alloc: std.mem.Allocator) !Func {
                var f = Func.init("rotate_mandel_landing_pad", .{ .ptr_bits = 64, .endian = .little });
                errdefer f.deinit(alloc);
                try f.addRetType(alloc, .i64);

                const bb_entry = try f.addBlock(alloc);
                const bb_hdr = try f.addBlock(alloc);
                const bb_body = try f.addBlock(alloc);
                const bb_break = try f.addBlock(alloc);
                const bb_latch = try f.addBlock(alloc);
                const bb_exit = try f.addBlock(alloc);

                const max_it = try f.addBlockParam(alloc, bb_entry, .i64);
                const thresh = try f.addBlockParam(alloc, bb_entry, .i64);
                const c0 = try f.addIconst(alloc, bb_entry, .i64, 0);
                const c1 = try f.addIconst(alloc, bb_entry, .i64, 1);
                const c100 = try f.addIconst(alloc, bb_entry, .i64, 100);
                _ = try f.addJmp(alloc, bb_entry, bb_hdr, &.{ c0, c0 });

                const it = try f.addBlockParam(alloc, bb_hdr, .i64);
                const acc = try f.addBlockParam(alloc, bb_hdr, .i64);
                const lt = try f.appendInst(alloc, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = it, .b = max_it } });
                _ = try f.addBrIf(alloc, bb_hdr, lt, bb_body, &.{}, bb_exit, &.{c0});

                const esc = try f.appendInst(alloc, bb_body, .icmp, .i1, .{ .icmp = .{ .cond = .ugt, .a = acc, .b = thresh } });
                _ = try f.addBrIf(alloc, bb_body, esc, bb_break, &.{}, bb_latch, &.{});

                // Intermediate landing pad outside `in_loop` computing an early-exit bonus.
                const bonus = try f.appendInst(alloc, bb_break, .add, .i64, .{ .bin = .{ .a = acc, .b = c100 } });
                _ = try f.addJmp(alloc, bb_break, bb_exit, &.{bonus});

                const acc_n = try f.appendInst(alloc, bb_latch, .add, .i64, .{ .bin = .{ .a = acc, .b = it } });
                const it_n = try f.appendInst(alloc, bb_latch, .add, .i64, .{ .bin = .{ .a = it, .b = c1 } });
                _ = try f.addJmp(alloc, bb_latch, bb_hdr, &.{ it_n, acc_n });

                const exit_tag = try f.addBlockParam(alloc, bb_exit, .i64);
                const res = try f.appendInst(alloc, bb_exit, .add, .i64, .{ .bin = .{ .a = it, .b = exit_tag } });
                _ = try f.addRet(alloc, bb_exit, &.{res});
                try verify_mod.verify(alloc, &f);
                return f;
            }
        }.build;

        var orig = try buildMandelLandingPad(gpa);
        defer orig.deinit(gpa);
        var opt = try buildMandelLandingPad(gpa);
        defer opt.deinit(gpa);

        var cfg = try Cfg.compute(gpa, &opt);
        defer cfg.deinit(gpa);
        const rotated = try licm.rotateLoops(gpa, &opt, &cfg);
        try testing.expectEqual(@as(u32, 1), rotated);
        _ = try simplify_cfg.run(gpa, &opt);
        try verify_mod.verify(gpa, &opt);

        cfg.deinit(gpa);
        cfg = try Cfg.compute(gpa, &opt);
        try testing.expectEqual(@as(usize, 1), cfg.loops.len);
        for (cfg.loopLatches(cfg_mod.LoopId.fromIndex(0))) |lbb| {
            try testing.expectEqual(ir.Opcode.br_if, opt.instConst(opt.blockConst(lbb).terminator().?).op);
        }

        for ([_]struct { u64, u64 }{ .{ 0, 10 }, .{ 1, 10 }, .{ 10, 0 }, .{ 10, 5 }, .{ 256, 40 }, .{ 256, 100000 } }) |pair| {
            const r_orig = eval_mod.evalSsaFunc(&orig, &.{ pair[0], pair[1] });
            const r_opt = eval_mod.evalSsaFunc(&opt, &.{ pair[0], pair[1] });
            try testing.expect(eval_mod.EvalResult.eql(r_orig, r_opt));
        }
    }

    // 2. Multi-exit counted loop entered from an `if/else` diamond (2 outside predecessors to `bb_hdr`).
    {
        const buildDiamondPreLoop = struct {
            fn build(alloc: std.mem.Allocator) !Func {
                var f = Func.init("rotate_multi_pred_preheader", .{ .ptr_bits = 64, .endian = .little });
                errdefer f.deinit(alloc);
                try f.addRetType(alloc, .i64);

                const bb_entry = try f.addBlock(alloc);
                const bb_left = try f.addBlock(alloc);
                const bb_right = try f.addBlock(alloc);
                const bb_hdr = try f.addBlock(alloc);
                const bb_body = try f.addBlock(alloc);
                const bb_latch = try f.addBlock(alloc);
                const bb_exit = try f.addBlock(alloc);

                const sel = try f.addBlockParam(alloc, bb_entry, .i64);
                const max_it = try f.addBlockParam(alloc, bb_entry, .i64);
                const thresh = try f.addBlockParam(alloc, bb_entry, .i64);
                const c0 = try f.addIconst(alloc, bb_entry, .i64, 0);
                const c1 = try f.addIconst(alloc, bb_entry, .i64, 1);
                const c3 = try f.addIconst(alloc, bb_entry, .i64, 3);
                const is_zero = try f.appendInst(alloc, bb_entry, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = sel, .b = c0 } });
                _ = try f.addBrIf(alloc, bb_entry, is_zero, bb_left, &.{}, bb_right, &.{});

                _ = try f.addJmp(alloc, bb_left, bb_hdr, &.{ c0, c0 });
                _ = try f.addJmp(alloc, bb_right, bb_hdr, &.{ c1, c3 });

                const it = try f.addBlockParam(alloc, bb_hdr, .i64);
                const acc = try f.addBlockParam(alloc, bb_hdr, .i64);
                const lt = try f.appendInst(alloc, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = it, .b = max_it } });
                _ = try f.addBrIf(alloc, bb_hdr, lt, bb_body, &.{}, bb_exit, &.{});

                const esc = try f.appendInst(alloc, bb_body, .icmp, .i1, .{ .icmp = .{ .cond = .ugt, .a = acc, .b = thresh } });
                _ = try f.addBrIf(alloc, bb_body, esc, bb_exit, &.{}, bb_latch, &.{});

                const acc_n = try f.appendInst(alloc, bb_latch, .add, .i64, .{ .bin = .{ .a = acc, .b = it } });
                const it_n = try f.appendInst(alloc, bb_latch, .add, .i64, .{ .bin = .{ .a = it, .b = c1 } });
                _ = try f.addJmp(alloc, bb_latch, bb_hdr, &.{ it_n, acc_n });

                const out = try f.appendInst(alloc, bb_exit, .add, .i64, .{ .bin = .{ .a = it, .b = acc } });
                _ = try f.addRet(alloc, bb_exit, &.{out});
                try verify_mod.verify(alloc, &f);
                return f;
            }
        }.build;

        var orig = try buildDiamondPreLoop(gpa);
        defer orig.deinit(gpa);
        var opt = try buildDiamondPreLoop(gpa);
        defer opt.deinit(gpa);

        var cfg = try Cfg.compute(gpa, &opt);
        defer cfg.deinit(gpa);
        const rotated = try licm.rotateLoops(gpa, &opt, &cfg);
        try testing.expectEqual(@as(u32, 1), rotated);
        _ = try simplify_cfg.run(gpa, &opt);
        try verify_mod.verify(gpa, &opt);

        cfg.deinit(gpa);
        cfg = try Cfg.compute(gpa, &opt);
        try testing.expectEqual(@as(usize, 1), cfg.loops.len);
        for (cfg.loopLatches(cfg_mod.LoopId.fromIndex(0))) |lbb| {
            try testing.expectEqual(ir.Opcode.br_if, opt.instConst(opt.blockConst(lbb).terminator().?).op);
        }

        for ([_]struct { u64, u64, u64 }{
            .{ 0, 0, 10 },
            .{ 1, 0, 10 },
            .{ 0, 10, 5 },
            .{ 1, 10, 5 },
            .{ 0, 20, 100 },
            .{ 1, 20, 100 },
        }) |t| {
            const r_orig = eval_mod.evalSsaFunc(&orig, &.{ t[0], t[1], t[2] });
            const r_opt = eval_mod.evalSsaFunc(&opt, &.{ t[0], t[1], t[2] });
            try testing.expect(eval_mod.EvalResult.eql(r_orig, r_opt));
        }
    }

    // 3. Cache format version bumped for Wave C+ (>= 26).
    try testing.expect(func_cache.CACHE_FORMAT_VERSION >= 26);
}

test "Wave D1: min_for_128=6 threshold and masked br_table state-machine jump-threading" {
    const gpa = testing.allocator;

    // 1. 4-range ASCII identifier `br_table` (`'0'..'9'`, `'A'..'Z'`, `'_'`, `'a'..'z'`)
    //    must NOT fire 128-bit split bitmask (`min_for_128 == 6`), while 6-range `br_table` DOES.
    {
        var f4 = Func.init("ident_4_ranges", .{ .ptr_bits = 64, .endian = .little });
        defer f4.deinit(gpa);
        try f4.addRetType(gpa, .i64);
        const bb0 = try f4.addBlock(gpa);
        const bb_hit = try f4.addBlock(gpa);
        const bb_miss = try f4.addBlock(gpa);
        const c = try f4.addBlockParam(gpa, bb0, .i8);
        const cases4 = [_]Func.SwitchCaseInput{
            .{ .lo = '0', .hi = '9', .target = bb_hit, .args = &.{} },
            .{ .lo = 'A', .hi = 'Z', .target = bb_hit, .args = &.{} },
            .{ .lo = '_', .hi = '_', .target = bb_hit, .args = &.{} },
            .{ .lo = 'a', .hi = 'z', .target = bb_hit, .args = &.{} },
        };
        _ = try f4.addBrTable(gpa, bb0, c, bb_miss, &.{}, &cases4);
        const k1 = try f4.addIconst(gpa, bb_hit, .i64, 1);
        _ = try f4.addRet(gpa, bb_hit, &.{k1});
        const k0 = try f4.addIconst(gpa, bb_miss, .i64, 0);
        _ = try f4.addRet(gpa, bb_miss, &.{k0});
        try verify_mod.verify(gpa, &f4);

        _ = try simplify_cfg.run(gpa, &f4);
        try verify_mod.verify(gpa, &f4);
        // Must still be a `br_table` (not expanded to 128-bit `select` bitmask).
        var saw_select = false;
        var saw_br_table = false;
        for (f4.blocks.items) |blk| {
            for (blk.insts.items) |iid| {
                if (f4.instConst(iid).op == .select) saw_select = true;
                if (f4.instConst(iid).op == .br_table) saw_br_table = true;
            }
        }
        try testing.expect(!saw_select);
        try testing.expect(saw_br_table);
    }

    // 2. Tokenizer-style state-machine dispatch with `bit_and(state, 0x3f)` (u6 enum masking)
    //    AND escaping loop-carried params (`tag`, `acc`): `localizeBrTableEscapingParams` +
    //    `threadConstantBlockParams` must thread ALL constant state transitions directly,
    //    eliminating the outer `br_table` dispatch loop completely!
    {
        const buildMaskedStateMachine = struct {
            fn build(alloc: std.mem.Allocator) !Func {
                var f = Func.init("tok_masked_state_machine", .{ .ptr_bits = 64, .endian = .little });
                errdefer f.deinit(alloc);
                try f.addRetType(alloc, .i64);

                const bb_entry = try f.addBlock(alloc);
                const bb_hdr = try f.addBlock(alloc);
                const bb_start = try f.addBlock(alloc);
                const bb_ident = try f.addBlock(alloc);
                const bb_num = try f.addBlock(alloc);
                const bb_exit = try f.addBlock(alloc);

                const n_in = try f.addBlockParam(alloc, bb_entry, .i64);
                const kind_in = try f.addBlockParam(alloc, bb_entry, .i64);
                const c0_8 = try f.addIconst(alloc, bb_entry, .i8, 0);
                const c1_8 = try f.addIconst(alloc, bb_entry, .i8, 1);
                const c2_8 = try f.addIconst(alloc, bb_entry, .i8, 2);
                const c0_64 = try f.addIconst(alloc, bb_entry, .i64, 0);
                const c1_64 = try f.addIconst(alloc, bb_entry, .i64, 1);
                const c10_64 = try f.addIconst(alloc, bb_entry, .i64, 10);
                const c100_64 = try f.addIconst(alloc, bb_entry, .i64, 100);
                // Jump into state 0 (`.start`), tag = 0, rem = n_in
                _ = try f.addJmp(alloc, bb_entry, bb_hdr, &.{ c0_8, c0_64, n_in });

                // Dispatch header: `masked = bit_and(state, 0x3f); br_table(masked, ...)`
                const st_p = try f.addBlockParam(alloc, bb_hdr, .i8);
                const tag_p = try f.addBlockParam(alloc, bb_hdr, .i64);
                const rem_p = try f.addBlockParam(alloc, bb_hdr, .i64);
                const mask6 = try f.addIconst(alloc, bb_hdr, .i8, 0x3f);
                const st_masked = try f.appendInst(alloc, bb_hdr, .bit_and, .i8, .{ .bin = .{ .a = st_p, .b = mask6 } });
                const cases = [_]Func.SwitchCaseInput{
                    .{ .lo = 0, .hi = 0, .target = bb_start, .args = &.{} },
                    .{ .lo = 1, .hi = 1, .target = bb_ident, .args = &.{} },
                    .{ .lo = 2, .hi = 2, .target = bb_num, .args = &.{} },
                };
                _ = try f.addBrTable(alloc, bb_hdr, st_masked, bb_exit, &.{}, &cases);

                // `.start`: if kind_in == 0 goto `.ident` (tag=10), else goto `.num` (tag=100)
                const is_ident = try f.appendInst(alloc, bb_start, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = kind_in, .b = c0_64 } });
                _ = try f.addBrIf(alloc, bb_start, is_ident, bb_hdr, &.{ c1_8, c10_64, rem_p }, bb_hdr, &.{ c2_8, c100_64, rem_p });

                // `.ident`: loop decrementing `rem_p` while `rem_p > 0`, adding 1 to `tag_p`
                const id_more = try f.appendInst(alloc, bb_ident, .icmp, .i1, .{ .icmp = .{ .cond = .ugt, .a = rem_p, .b = c0_64 } });
                const id_rem_n = try f.appendInst(alloc, bb_ident, .sub, .i64, .{ .bin = .{ .a = rem_p, .b = c1_64 } });
                const id_tag_n = try f.appendInst(alloc, bb_ident, .add, .i64, .{ .bin = .{ .a = tag_p, .b = c1_64 } });
                _ = try f.addBrIf(alloc, bb_ident, id_more, bb_hdr, &.{ c1_8, id_tag_n, id_rem_n }, bb_exit, &.{});

                // `.num`: loop decrementing `rem_p` while `rem_p > 0`, adding 10 to `tag_p`
                const num_more = try f.appendInst(alloc, bb_num, .icmp, .i1, .{ .icmp = .{ .cond = .ugt, .a = rem_p, .b = c0_64 } });
                const num_rem_n = try f.appendInst(alloc, bb_num, .sub, .i64, .{ .bin = .{ .a = rem_p, .b = c1_64 } });
                const num_tag_n = try f.appendInst(alloc, bb_num, .add, .i64, .{ .bin = .{ .a = tag_p, .b = c10_64 } });
                _ = try f.addBrIf(alloc, bb_num, num_more, bb_hdr, &.{ c2_8, num_tag_n, num_rem_n }, bb_exit, &.{});

                // Exit reads escaping `tag_p` directly!
                _ = try f.addRet(alloc, bb_exit, &.{tag_p});
                try verify_mod.verify(alloc, &f);
                return f;
            }
        }.build;

        var orig = try buildMaskedStateMachine(gpa);
        defer orig.deinit(gpa);
        var opt = try buildMaskedStateMachine(gpa);
        defer opt.deinit(gpa);

        _ = try simplify_cfg.run(gpa, &opt);
        try verify_mod.verify(gpa, &opt);

        // Outer `br_table` header must be 100% threaded away!
        var br_table_count: usize = 0;
        for (opt.blocks.items) |blk| {
            for (blk.insts.items) |iid| {
                if (opt.instConst(iid).op == .br_table) br_table_count += 1;
            }
        }
        try testing.expectEqual(@as(usize, 0), br_table_count);

        for ([_]struct { u64, u64 }{ .{ 0, 0 }, .{ 5, 0 }, .{ 0, 1 }, .{ 7, 1 }, .{ 12, 0 } }) |pair| {
            const r_orig = eval_mod.evalSsaFunc(&orig, &.{ pair[0], pair[1] });
            const r_opt = eval_mod.evalSsaFunc(&opt, &.{ pair[0], pair[1] });
            try testing.expect(eval_mod.EvalResult.eql(r_orig, r_opt));
        }
    }

    // 3. Negative guard: if `st_masked = bit_and(state, mask)` has >1 use (escapes header),
    //    `matchBrTableParam` MUST NOT bypass `bb_hdr`!
    {
        var f = Func.init("tok_masked_multi_use_neg", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i8);
        const bb_entry = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_a = try f.addBlock(gpa);
        const bb_b = try f.addBlock(gpa);
        const st_in = try f.addBlockParam(gpa, bb_entry, .i8);
        const c0 = try f.addIconst(gpa, bb_entry, .i8, 0);
        const c1 = try f.addIconst(gpa, bb_entry, .i8, 1);
        const flag = try f.addBlockParam(gpa, bb_entry, .i1);
        _ = try f.addBrIf(gpa, bb_entry, flag, bb_hdr, &.{c0}, bb_hdr, &.{st_in});

        const st_p = try f.addBlockParam(gpa, bb_hdr, .i8);
        const mask6 = try f.addIconst(gpa, bb_hdr, .i8, 0x3f);
        const st_masked = try f.appendInst(gpa, bb_hdr, .bit_and, .i8, .{ .bin = .{ .a = st_p, .b = mask6 } });
        const cases = [_]Func.SwitchCaseInput{
            .{ .lo = 0, .hi = 0, .target = bb_a, .args = &.{} },
        };
        _ = try f.addBrTable(gpa, bb_hdr, st_masked, bb_b, &.{}, &cases);
        // `bb_a` uses `st_masked` directly!
        const res_a = try f.appendInst(gpa, bb_a, .add, .i8, .{ .bin = .{ .a = st_masked, .b = c1 } });
        _ = try f.addRet(gpa, bb_a, &.{res_a});
        _ = try f.addRet(gpa, bb_b, &.{st_masked});
        try verify_mod.verify(gpa, &f);

        _ = try simplify_cfg.run(gpa, &f);
        try verify_mod.verify(gpa, &f);
        try testing.expectEqual(@as(u64, 1), eval_mod.evalSsaFunc(&f, &.{ 0, 1 }).ok);
        try testing.expectEqual(@as(u64, 5), eval_mod.evalSsaFunc(&f, &.{ 0x45, 0 }).ok);
    }

    // 4. Cache format version bumped for Wave D (and subsequent waves).
    try testing.expect(func_cache.CACHE_FORMAT_VERSION >= 27);
}

test "Wave D5.1: GVN signed power-of-2 division strength reduction (div_s)" {
    const gpa = testing.allocator;

    const buildDivS = struct {
        fn build(alloc: std.mem.Allocator, ty: ir.ScalarType, divisor: u64) !Func {
            var f = Func.init("div_s_test", .{ .ptr_bits = 64, .endian = .little });
            errdefer f.deinit(alloc);
            try f.addRetType(alloc, ty);
            const bb0 = try f.addBlock(alloc);
            const x = try f.addBlockParam(alloc, bb0, ty);
            const c = try f.addIconst(alloc, bb0, ty, divisor);
            const q = try f.appendInst(alloc, bb0, .div_s, ty, .{ .bin = .{ .a = x, .b = c } });
            _ = try f.addRet(alloc, bb0, &.{q});
            try verify_mod.verify(alloc, &f);
            return f;
        }
    }.build;

    // 1. Exhaustive verification on ALL 256 `i8` inputs (`-128..127`) for every power-of-2 divisor `2^k` (`k = 1..6`).
    for ([_]u64{ 2, 4, 8, 16, 32, 64 }) |d| {
        var orig = try buildDivS(gpa, .i8, d);
        defer orig.deinit(gpa);
        var opt = try buildDivS(gpa, .i8, d);
        defer opt.deinit(gpa);
        var cfg = try Cfg.compute(gpa, &opt);
        defer cfg.deinit(gpa);

        _ = try gvn.run(gpa, &opt, &cfg);
        try verify_mod.verify(gpa, &opt);

        for (opt.blocks.items) |blk| {
            for (blk.insts.items) |iid| {
                try testing.expect(opt.instConst(iid).op != .div_s);
            }
        }
        for (0..256) |u| {
            const r_orig = eval_mod.evalSsaFunc(&orig, &.{u});
            const r_opt = eval_mod.evalSsaFunc(&opt, &.{u});
            try testing.expect(eval_mod.EvalResult.eql(r_orig, r_opt));
        }
    }

    // 2. `i32` and `i64` boundary values (`minInt`, `-9`, `-8`, `-7`, `-1`, `0`, `1`, `7`, `8`, `maxInt`).
    for ([_]u64{ 2, 4, 8, 128, 1 << 30 }) |d| {
        var orig = try buildDivS(gpa, .i32, d);
        defer orig.deinit(gpa);
        var opt = try buildDivS(gpa, .i32, d);
        defer opt.deinit(gpa);
        var cfg = try Cfg.compute(gpa, &opt);
        defer cfg.deinit(gpa);

        _ = try gvn.run(gpa, &opt, &cfg);
        try verify_mod.verify(gpa, &opt);
        for (opt.blocks.items) |blk| {
            for (blk.insts.items) |iid| {
                try testing.expect(opt.instConst(iid).op != .div_s);
            }
        }
        const i32_edges = [_]i32{ std.math.minInt(i32), -9, -8, -7, -2, -1, 0, 1, 2, 7, 8, 9, std.math.maxInt(i32) };
        for (i32_edges) |v| {
            const u: u64 = @as(u32, @bitCast(v));
            const r_orig = eval_mod.evalSsaFunc(&orig, &.{u});
            const r_opt = eval_mod.evalSsaFunc(&opt, &.{u});
            try testing.expect(eval_mod.EvalResult.eql(r_orig, r_opt));
        }
    }

    for ([_]u64{ 2, 4, 8, 1 << 31, 1 << 62 }) |d| {
        var orig = try buildDivS(gpa, .i64, d);
        defer orig.deinit(gpa);
        var opt = try buildDivS(gpa, .i64, d);
        defer opt.deinit(gpa);
        var cfg = try Cfg.compute(gpa, &opt);
        defer cfg.deinit(gpa);

        _ = try gvn.run(gpa, &opt, &cfg);
        try verify_mod.verify(gpa, &opt);
        for (opt.blocks.items) |blk| {
            for (blk.insts.items) |iid| {
                try testing.expect(opt.instConst(iid).op != .div_s);
            }
        }
        const i64_edges = [_]i64{ std.math.minInt(i64), -9, -8, -7, -2, -1, 0, 1, 2, 7, 8, 9, std.math.maxInt(i64) };
        for (i64_edges) |v| {
            const u: u64 = @bitCast(v);
            const r_orig = eval_mod.evalSsaFunc(&orig, &.{u});
            const r_opt = eval_mod.evalSsaFunc(&opt, &.{u});
            try testing.expect(eval_mod.EvalResult.eql(r_orig, r_opt));
        }
    }

    // 3. Negative guard: non-power-of-2 (`3`) and negative power-of-2 (`-2`, `-4`) MUST keep `.div_s`.
    for ([_]u64{ 3, @bitCast(@as(i64, -2)), @bitCast(@as(i64, -4)) }) |d| {
        var f = try buildDivS(gpa, .i64, d);
        defer f.deinit(gpa);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        _ = try gvn.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);
        var saw_div = false;
        for (f.blocks.items) |blk| {
            for (blk.insts.items) |iid| {
                if (f.instConst(iid).op == .div_s) saw_div = true;
            }
        }
        try testing.expect(saw_div);
    }
}

test "Wave E1: large constant array memset and counted-loop struct splat IR shape & semantics" {
    const gpa = testing.allocator;

    // 1. Verify counted-loop splat shape emitted by `lowerArraySplatInto` for a 6-byte struct
    //    array (`[291]S` = 1746 bytes): verify SSA, optimize through GVN+LICM+unroll, and confirm
    //    `unrollCountedLoops` does NOT explode the 291-iteration loop back into 873 unrolled stores.
    {
        var f = Func.init("splat_struct_291", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const elem_size: u64 = 6;
        const arr_len: u64 = 291;
        const data_bytes: u64 = arr_len * elem_size;
        const slot = try f.addSlot(gpa, .{ .size = @intCast(data_bytes), .alignment = 2 });

        const bb0 = try f.addBlock(gpa);
        const loop_bb = try f.addBlock(gpa);
        const done_bb = try f.addBlock(gpa);

        const v_a = try f.addBlockParam(gpa, bb0, .i16);
        const v_b = try f.addBlockParam(gpa, bb0, .i16);
        const v_c = try f.addBlockParam(gpa, bb0, .i16);
        const dst_ptr = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = slot, .off = 0 } });
        const zero = try f.addIconst(gpa, bb0, .i64, 0);
        const end_off = try f.addIconst(gpa, bb0, .i64, data_bytes);
        const step = try f.addIconst(gpa, bb0, .i64, elem_size);
        _ = try f.addJmp(gpa, bb0, loop_bb, &.{zero});

        const cur_off = try f.addBlockParam(gpa, loop_bb, .i64);
        const elem_ptr = try f.appendInst(gpa, loop_bb, .ptr_add, .ptr, .{ .bin = .{ .a = dst_ptr, .b = cur_off } });
        const flags: ir.MemFlags = .{ .align_log2 = 1 };
        _ = try f.appendInst(gpa, loop_bb, .store, .void, .{ .store = .{ .ptr = elem_ptr, .val = v_a, .off = 0, .flags = flags } });
        _ = try f.appendInst(gpa, loop_bb, .store, .void, .{ .store = .{ .ptr = elem_ptr, .val = v_b, .off = 2, .flags = flags } });
        _ = try f.appendInst(gpa, loop_bb, .store, .void, .{ .store = .{ .ptr = elem_ptr, .val = v_c, .off = 4, .flags = flags } });
        const next_off = try f.appendInst(gpa, loop_bb, .add, .i64, .{ .bin = .{ .a = cur_off, .b = step } });
        const more = try f.appendInst(gpa, loop_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = next_off, .b = end_off } });
        _ = try f.addBrIf(gpa, loop_bb, more, loop_bb, &.{next_off}, done_bb, &.{});

        // Read back first (`+0..+4`) and last (`+1740..+1744`) element fields to confirm full fill.
        const f0 = try f.appendInst(gpa, done_bb, .load, .i16, .{ .load = .{ .ptr = dst_ptr, .off = 0, .flags = flags } });
        const f2 = try f.appendInst(gpa, done_bb, .load, .i16, .{ .load = .{ .ptr = dst_ptr, .off = 1744, .flags = flags } });
        const z0 = try f.appendInst(gpa, done_bb, .zext, .i64, .{ .un = .{ .a = f0 } });
        const z2 = try f.appendInst(gpa, done_bb, .zext, .i64, .{ .un = .{ .a = f2 } });
        const sum = try f.appendInst(gpa, done_bb, .add, .i64, .{ .bin = .{ .a = z0, .b = z2 } });
        _ = try f.addRet(gpa, done_bb, &.{sum});
        try verify_mod.verify(gpa, &f);

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        _ = try gvn.run(gpa, &f, &cfg);
        _ = try licm.run(gpa, &f, &cfg);
        _ = try licm.unrollCountedLoops(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);

        // Must remain compact (NOT unrolled into 291*3 = 873 stores!).
        var store_count: usize = 0;
        for (f.blocks.items) |blk| {
            for (blk.insts.items) |iid| {
                if (f.instConst(iid).op == .store) store_count += 1;
            }
        }
        try testing.expect(store_count <= 6);
    }

    // 2. Verify counted-loop struct splat exact byte semantics on a 60B (`[10]S`) slot
    //    (within `eval.zig`'s 64B stack buffer) after GVN+LICM!
    {
        var f = Func.init("splat_struct_10_eval", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const elem_size: u64 = 6;
        const arr_len: u64 = 10;
        const data_bytes: u64 = arr_len * elem_size;
        const slot = try f.addSlot(gpa, .{ .size = @intCast(data_bytes), .alignment = 2 });

        const bb0 = try f.addBlock(gpa);
        const loop_bb = try f.addBlock(gpa);
        const done_bb = try f.addBlock(gpa);

        const v_a = try f.addBlockParam(gpa, bb0, .i16);
        const v_b = try f.addBlockParam(gpa, bb0, .i16);
        const v_c = try f.addBlockParam(gpa, bb0, .i16);
        const dst_ptr = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = slot, .off = 0 } });
        const zero = try f.addIconst(gpa, bb0, .i64, 0);
        const end_off = try f.addIconst(gpa, bb0, .i64, data_bytes);
        const step = try f.addIconst(gpa, bb0, .i64, elem_size);
        _ = try f.addJmp(gpa, bb0, loop_bb, &.{zero});

        const cur_off = try f.addBlockParam(gpa, loop_bb, .i64);
        const elem_ptr = try f.appendInst(gpa, loop_bb, .ptr_add, .ptr, .{ .bin = .{ .a = dst_ptr, .b = cur_off } });
        const flags: ir.MemFlags = .{ .align_log2 = 1 };
        _ = try f.appendInst(gpa, loop_bb, .store, .void, .{ .store = .{ .ptr = elem_ptr, .val = v_a, .off = 0, .flags = flags } });
        _ = try f.appendInst(gpa, loop_bb, .store, .void, .{ .store = .{ .ptr = elem_ptr, .val = v_b, .off = 2, .flags = flags } });
        _ = try f.appendInst(gpa, loop_bb, .store, .void, .{ .store = .{ .ptr = elem_ptr, .val = v_c, .off = 4, .flags = flags } });
        const next_off = try f.appendInst(gpa, loop_bb, .add, .i64, .{ .bin = .{ .a = cur_off, .b = step } });
        const more = try f.appendInst(gpa, loop_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = next_off, .b = end_off } });
        _ = try f.addBrIf(gpa, loop_bb, more, loop_bb, &.{next_off}, done_bb, &.{});

        const f0 = try f.appendInst(gpa, done_bb, .load, .i16, .{ .load = .{ .ptr = dst_ptr, .off = 0, .flags = flags } });
        const f_mid = try f.appendInst(gpa, done_bb, .load, .i16, .{ .load = .{ .ptr = dst_ptr, .off = 26, .flags = flags } });
        const f_last = try f.appendInst(gpa, done_bb, .load, .i16, .{ .load = .{ .ptr = dst_ptr, .off = 58, .flags = flags } });
        const z0 = try f.appendInst(gpa, done_bb, .zext, .i64, .{ .un = .{ .a = f0 } });
        const z1 = try f.appendInst(gpa, done_bb, .zext, .i64, .{ .un = .{ .a = f_mid } });
        const z2 = try f.appendInst(gpa, done_bb, .zext, .i64, .{ .un = .{ .a = f_last } });
        const s0 = try f.appendInst(gpa, done_bb, .add, .i64, .{ .bin = .{ .a = z0, .b = z1 } });
        const s1 = try f.appendInst(gpa, done_bb, .add, .i64, .{ .bin = .{ .a = s0, .b = z2 } });
        _ = try f.addRet(gpa, done_bb, &.{s1});
        try verify_mod.verify(gpa, &f);

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        _ = try gvn.run(gpa, &f, &cfg);
        _ = try licm.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);

        try testing.expectEqual(@as(u64, 0x1111 + 0x2222 + 0x3333), eval_mod.evalSsaFunc(&f, &.{ 0x1111, 0x2222, 0x3333 }).ok);
    }

    // 3. Round 1 Finding 1 regression: small uniform scalar arrays (`[4]f32{ 0, 0, 0, 0 }` and
    //    `[1]u8{ c }`) MUST use element-typed stores so `mem2reg`/SROA promotes the entire slot
    //    to SSA registers (zero remaining stack slots, zero `.memset`) on both CPU and GPU!
    {
        var f = Func.init("small_f32_splat_sroa", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .f32);

        const slot = try f.addSlot(gpa, .{ .size = 16, .alignment = 4 });
        const bb0 = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, .f32);
        const dst = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = slot, .off = 0 } });
        const z0 = try f.addFconst(gpa, bb0, .f32, 0);
        const f4: ir.MemFlags = .{ .align_log2 = 2 };
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = dst, .val = z0, .off = 0, .flags = f4 } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = dst, .val = z0, .off = 4, .flags = f4 } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = dst, .val = z0, .off = 8, .flags = f4 } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = dst, .val = z0, .off = 12, .flags = f4 } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = dst, .val = x, .off = 8, .flags = f4 } });
        const l0 = try f.appendInst(gpa, bb0, .load, .f32, .{ .load = .{ .ptr = dst, .off = 0, .flags = f4 } });
        const l2 = try f.appendInst(gpa, bb0, .load, .f32, .{ .load = .{ .ptr = dst, .off = 8, .flags = f4 } });
        const sum = try f.appendInst(gpa, bb0, .fadd, .f32, .{ .bin = .{ .a = l0, .b = l2 } });
        _ = try f.addRet(gpa, bb0, &.{sum});
        try verify_mod.verify(gpa, &f);

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const m2r = try mem2reg.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);
        try testing.expectEqual(@as(u32, 1), m2r.slots_promoted);
        try testing.expectEqual(@as(u32, 0), f.slots.items[0].size);
        for (f.blocks.items) |blk| {
            for (blk.insts.items) |iid| {
                const op = f.instConst(iid).op;
                try testing.expect(op != .store and op != .load and op != .memset);
            }
        }
        const f32_bits: u64 = @as(u32, @bitCast(@as(f32, 3.5)));
        try testing.expectEqual(f32_bits, eval_mod.evalSsaFunc(&f, &.{f32_bits}).ok);
    }
}

test "Wave F4.1: GVN constant reassociation for add/sub with sub(C1, x) (AllocSetFreeIndex)" {
    const gpa = testing.allocator;

    // 1. `sub(sub(31, clz(x)), 2)` -> `sub(29, clz(x))` (`AllocSetFreeIndex` shape).
    {
        var f = Func.init("allocset_free_index_fold", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);
        const bb0 = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, .i32);
        const lz = try f.appendInst(gpa, bb0, .clz, .i32, .{ .un = .{ .a = x } });
        const c31 = try f.addIconst(gpa, bb0, .i32, 31);
        const c2 = try f.addIconst(gpa, bb0, .i32, 2);
        const s1 = try f.appendInst(gpa, bb0, .sub, .i32, .{ .bin = .{ .a = c31, .b = lz } });
        const s2 = try f.appendInst(gpa, bb0, .sub, .i32, .{ .bin = .{ .a = s1, .b = c2 } });
        _ = try f.addRet(gpa, bb0, &.{s2});
        try verify_mod.verify(gpa, &f);

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        _ = try gvn.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);

        var sub_count: usize = 0;
        var saw_29 = false;
        for (f.blockConst(bb0).insts.items) |iid| {
            const inst = f.instConst(iid);
            if (inst.op == .sub) {
                sub_count += 1;
                const lhs = f.instConst(inst.data.bin.a);
                if (lhs.op == .iconst and lhs.data.imm64 == 29) saw_29 = true;
            }
        }
        try testing.expectEqual(@as(usize, 1), sub_count);
        try testing.expect(saw_29);

        for ([_]u32{ 1, 7, 8, 15, 16, 1024, 0x8000_0000, 0xffff_ffff }) |v| {
            const expected: u32 = (31 -% @as(u32, @clz(v))) -% 2;
            try testing.expectEqual(@as(u64, expected), eval_mod.evalSsaFunc(&f, &.{v}).ok);
        }
    }

    // 2. `add(sub(10, x), 5)` -> `sub(15, x)` and `add(sub(10, x), -10)` -> `neg(x)`.
    {
        var f = Func.init("add_sub_c1_fold", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);
        const bb0 = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, .i32);
        const c10 = try f.addIconst(gpa, bb0, .i32, 10);
        const c5 = try f.addIconst(gpa, bb0, .i32, 5);
        const s1 = try f.appendInst(gpa, bb0, .sub, .i32, .{ .bin = .{ .a = c10, .b = x } });
        const a1 = try f.appendInst(gpa, bb0, .add, .i32, .{ .bin = .{ .a = s1, .b = c5 } });
        _ = try f.addRet(gpa, bb0, &.{a1});
        try verify_mod.verify(gpa, &f);

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        _ = try gvn.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);

        var add_count: usize = 0;
        var sub_count: usize = 0;
        for (f.blockConst(bb0).insts.items) |iid| {
            const op = f.instConst(iid).op;
            if (op == .add) add_count += 1;
            if (op == .sub) sub_count += 1;
        }
        try testing.expectEqual(@as(usize, 0), add_count);
        try testing.expectEqual(@as(usize, 1), sub_count);
        for ([_]u32{ 0, 1, 15, 100, 0xffff_ffff }) |v| {
            try testing.expectEqual(@as(u64, (10 -% v) +% 5), eval_mod.evalSsaFunc(&f, &.{v}).ok);
        }
    }

    // 3. `sub(sub(5, x), 5)` -> `neg(x)` (zero-constant cancel).
    {
        var f = Func.init("sub_sub_zero_neg", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);
        const bb0 = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, .i32);
        const c5 = try f.addIconst(gpa, bb0, .i32, 5);
        const s1 = try f.appendInst(gpa, bb0, .sub, .i32, .{ .bin = .{ .a = c5, .b = x } });
        const s2 = try f.appendInst(gpa, bb0, .sub, .i32, .{ .bin = .{ .a = s1, .b = c5 } });
        _ = try f.addRet(gpa, bb0, &.{s2});
        try verify_mod.verify(gpa, &f);

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        _ = try gvn.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);

        var neg_count: usize = 0;
        var sub_count: usize = 0;
        for (f.blockConst(bb0).insts.items) |iid| {
            const op = f.instConst(iid).op;
            if (op == .neg) neg_count += 1;
            if (op == .sub) sub_count += 1;
        }
        try testing.expectEqual(@as(usize, 1), neg_count);
        try testing.expectEqual(@as(usize, 0), sub_count);
        for ([_]u32{ 0, 1, 5, 0x8000_0000, 0xffff_ffff }) |v| {
            try testing.expectEqual(@as(u64, 0 -% v), eval_mod.evalSsaFunc(&f, &.{v}).ok);
        }
    }

    // 4. `sub(sub(x, 3), 4)` -> `sub(x, 7)` and wrapping cancellation `sub(sub(x, 0xffff_fffe), 2)` -> `x`.
    {
        var f = Func.init("sub_sub_rhs_fold", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);
        const bb0 = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, .i32);
        const c3 = try f.addIconst(gpa, bb0, .i32, 3);
        const c4 = try f.addIconst(gpa, bb0, .i32, 4);
        const s1 = try f.appendInst(gpa, bb0, .sub, .i32, .{ .bin = .{ .a = x, .b = c3 } });
        const s2 = try f.appendInst(gpa, bb0, .sub, .i32, .{ .bin = .{ .a = s1, .b = c4 } });
        _ = try f.addRet(gpa, bb0, &.{s2});
        try verify_mod.verify(gpa, &f);

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        _ = try gvn.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);

        var sub_count: usize = 0;
        for (f.blockConst(bb0).insts.items) |iid| {
            if (f.instConst(iid).op == .sub) sub_count += 1;
        }
        try testing.expectEqual(@as(usize, 1), sub_count);
        for ([_]u32{ 0, 7, 42, 0xffff_ffff }) |v| {
            try testing.expectEqual(@as(u64, v -% 7), eval_mod.evalSsaFunc(&f, &.{v}).ok);
        }
    }

    // 5. `sub(10, sub(3, x))` -> `add(x, 7)` and `sub(10, add(x, 3))` -> `sub(7, x)`.
    {
        var f = Func.init("sub_const_nested_fold", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);
        const bb0 = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, .i32);
        const c10 = try f.addIconst(gpa, bb0, .i32, 10);
        const c3 = try f.addIconst(gpa, bb0, .i32, 3);
        const s1 = try f.appendInst(gpa, bb0, .sub, .i32, .{ .bin = .{ .a = c3, .b = x } });
        const s2 = try f.appendInst(gpa, bb0, .sub, .i32, .{ .bin = .{ .a = c10, .b = s1 } });
        _ = try f.addRet(gpa, bb0, &.{s2});
        try verify_mod.verify(gpa, &f);

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        _ = try gvn.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);

        var sub_count: usize = 0;
        var add_count: usize = 0;
        for (f.blockConst(bb0).insts.items) |iid| {
            const op = f.instConst(iid).op;
            if (op == .sub) sub_count += 1;
            if (op == .add) add_count += 1;
        }
        try testing.expectEqual(@as(usize, 0), sub_count);
        try testing.expectEqual(@as(usize, 1), add_count);
        for ([_]u32{ 0, 3, 10, 0xffff_ffff }) |v| {
            try testing.expectEqual(@as(u64, v +% 7), eval_mod.evalSsaFunc(&f, &.{v}).ok);
        }
    }
}

test "Wave F1: x86_64 frame_layout true omit_frame_pointer & func_cache key/version" {
    const gpa = testing.allocator;

    // 1. 1-callee-saved SysV caller (`palloc0`/`MemoryContextReset` shape):
    //    `ret_addr (8) + push rbx (8) = 16` -> `!has_frame`, `sub_rsp_bytes == 0`!
    {
        var f = Func.init("ofp_1saved_caller", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        var layout = try frame_layout.compute(gpa, &f, .{
            .used_callee_saved_gp = @as(u64, 1) << 2, // rbx
            .outgoing_calls = .c_abi_only,
            .omit_frame_pointer = true,
        });
        defer layout.deinit(gpa);
        try testing.expect(!layout.has_frame);
        try testing.expect(!layout.needs_dynamic_align);
        try testing.expectEqual(@as(u8, 1), layout.saved_gp_count);
        try testing.expectEqual(@as(u32, 8), layout.saved_bytes);
        try testing.expectEqual(@as(u32, 0), layout.sub_rsp_bytes);
        try testing.expectEqual(@as(u32, 0), layout.call_stack_aligned);
        try testing.expectEqual(@as(i32, 16), layout.arg_addr_base_disp);
        try testing.expectEqual(@as(u32, 16), layout.totalStackBytes(0));
    }

    // 2. 2-callee-saved SysV caller + 8B local slot + unused 0B slot + incoming stack param:
    //    `[rsp+0..8)` local slot, `sub_rsp = 8`, `saved = 16`, `ret_addr = 8` -> `arg_addr_base = 32`!
    {
        var f = Func.init("ofp_2saved_slot_arg", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        _ = try f.addSlot(gpa, .{ .size = 8, .alignment = 8 });
        _ = try f.addSlot(gpa, .{ .size = 0, .alignment = 1 });
        var layout = try frame_layout.compute(gpa, &f, .{
            .used_callee_saved_gp = (@as(u64, 1) << 2) | (@as(u64, 1) << 10), // 2 regs
            .outgoing_calls = .c_abi_only,
            .has_arg_addr = true,
            .omit_frame_pointer = true,
        });
        defer layout.deinit(gpa);
        try testing.expect(!layout.has_frame);
        try testing.expectEqual(@as(i32, 0), layout.slot_disps[0]);
        try testing.expectEqual(@as(i32, -1), layout.slot_disps[1]);
        try testing.expectEqual(@as(u32, 8), layout.sub_rsp_bytes);
        try testing.expectEqual(@as(i32, 32), layout.arg_addr_base_disp);
        try testing.expectEqual(@as(u32, 32), layout.totalStackBytes(0));
    }

    // 3. 2-callee-saved SysV caller + 8B local slot + 16B outgoing call stack + spill slot:
    //    `[rsp+0..16)` call stack, `[rsp+16..24)` local slot, `[rsp+24..32)` spill slot!
    //    `pushed = 24`, `local_cursor = 16`, `alignForward(40, 16) - 24 = 24` -> `arg_addr_base = 16 + 24 + 24 = 64`!
    {
        var f = Func.init("ofp_2saved_callstack_spill", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        f.call_stack_bytes = 16;
        _ = try f.addSlot(gpa, .{ .size = 8, .alignment = 8 });
        const spills = [_]regalloc.SpillSlotInfo{.{ .size = 8, .alignment = 8 }};
        var layout = try frame_layout.compute(gpa, &f, .{
            .used_callee_saved_gp = (@as(u64, 1) << 2) | (@as(u64, 1) << 10),
            .spill_slots = &spills,
            .outgoing_calls = .c_abi_only,
            .has_arg_addr = true,
            .omit_frame_pointer = true,
        });
        defer layout.deinit(gpa);
        try testing.expect(!layout.has_frame);
        try testing.expectEqual(@as(u32, 16), layout.call_stack_aligned);
        try testing.expectEqual(@as(i32, 16), layout.slot_disps[0]);
        try testing.expectEqual(@as(i32, 24), layout.spill_disps[0]);
        try testing.expectEqual(@as(u32, 24), layout.sub_rsp_bytes);
        try testing.expectEqual(@as(i32, 64), layout.arg_addr_base_disp);
        try testing.expectEqual(@as(u32, 64), layout.totalStackBytes(0));
    }

    // 4. Fail-safe guards: dynamic alignment, stack probes, transient pushes, and
    //    `omit_frame_pointer = false` ALL keep `has_frame == true` with `arg_addr_base_disp == 16`!
    {
        var f = Func.init("ofp_failsafes", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        _ = try f.addSlot(gpa, .{ .size = 8, .alignment = 8 });

        f.call_stack_align = 32;
        var l_dyn = try frame_layout.compute(gpa, &f, .{
            .used_callee_saved_gp = @as(u64, 1) << 2,
            .outgoing_calls = .includes_auto,
            .has_avx = true,
            .omit_frame_pointer = true,
        });
        defer l_dyn.deinit(gpa);
        try testing.expect(l_dyn.has_frame);
        try testing.expect(l_dyn.needs_dynamic_align);
        try testing.expect(l_dyn.slot_disps[0] < 0);
        try testing.expectEqual(@as(i32, 16), l_dyn.arg_addr_base_disp);
        f.call_stack_align = 16;

        var l_probe = try frame_layout.compute(gpa, &f, .{
            .used_callee_saved_gp = @as(u64, 1) << 2,
            .outgoing_calls = .c_abi_only,
            .needs_stack_probe = true,
            .omit_frame_pointer = true,
        });
        defer l_probe.deinit(gpa);
        try testing.expect(l_probe.has_frame);

        var l_trans = try frame_layout.compute(gpa, &f, .{
            .used_callee_saved_gp = @as(u64, 1) << 2,
            .outgoing_calls = .c_abi_only,
            .has_transient_push = true,
            .omit_frame_pointer = true,
        });
        defer l_trans.deinit(gpa);
        try testing.expect(l_trans.has_frame);

        var l_off = try frame_layout.compute(gpa, &f, .{
            .used_callee_saved_gp = @as(u64, 1) << 2,
            .outgoing_calls = .c_abi_only,
            .omit_frame_pointer = false,
        });
        defer l_off.deinit(gpa);
        try testing.expect(l_off.has_frame);
        try testing.expect(l_off.slot_disps[0] < 0);
    }

    // 5. `func_cache` hashes `omit_frame_pointer` distinctly and bumped `CACHE_FORMAT_VERSION` >= 28.
    {
        try testing.expect(func_cache.CACHE_FORMAT_VERSION >= 28);
        var f = Func.init("ofp_cache_key", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        _ = try f.addRet(gpa, bb0, &.{});

        const base_cfg: func_cache.CacheConfig = .{
            .compiler_version = "test",
            .mir_schema_hash = @splat(0),
            .optimize_mode = .fast,
            .pic = false,
            .strip = false,
            .omit_frame_pointer = false,
            .any_error_tracing = false,
            .allow_jump_table = true,
            .needs_stack_probe = false,
            .arch = .x86_64,
            .os_tag = .linux,
            .abi = .gnu,
            .ofmt = .elf,
            .cpu_features = std.Target.Cpu.Feature.Set.empty,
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
        };
        var cfg_ofp = base_cfg;
        cfg_ofp.omit_frame_pointer = true;

        var k_false = try func_cache.computeKey(gpa, &f, base_cfg);
        defer k_false.deinit(gpa);
        var k_true = try func_cache.computeKey(gpa, &f, cfg_ofp);
        defer k_true.deinit(gpa);
        try testing.expect(!std.mem.eql(u8, &k_false.digest, &k_true.digest));
    }
}

test "Wave G1: CopyLeaf overlap/padding checks, provably-no-alias detection, and alias-safe emitCopyLeaves" {
    const gpa = testing.allocator;

    // 1. Nested struct leaves (Token-like: tag: i8 @ 0, loc.start: i64 @ 8, loc.end: i64 @ 16).
    const token_leaves = [_]ir.CopyLeaf{
        .{ .off = 0, .size = 1, .sty = .i8 },
        .{ .off = 8, .size = 8, .sty = .i64 },
        .{ .off = 16, .size = 8, .sty = .i64 },
    };
    try testing.expect(!ir.leavesHaveOverlap(&token_leaves));
    try testing.expect(ir.leavesHavePadding(&token_leaves, 24));

    // Tightly packed extern-safe leaves (no padding).
    const packed_ext = [_]ir.CopyLeaf{
        .{ .off = 8, .size = 8, .sty = .i64 },
        .{ .off = 0, .size = 8, .sty = .ptr },
    };
    try testing.expect(!ir.leavesHaveOverlap(&packed_ext));
    try testing.expect(!ir.leavesHavePadding(&packed_ext, 16));

    // Overlapping leaves MUST be detected and rejected.
    const overlapping = [_]ir.CopyLeaf{
        .{ .off = 0, .size = 4, .sty = .i32 },
        .{ .off = 2, .size = 4, .sty = .i32 },
    };
    try testing.expect(ir.leavesHaveOverlap(&overlapping));

    // 2. Non-aliasing (`sret` param vs distinct local `stack_addr` slot) interleaves load/store.
    {
        var f = Func.init("g1_noalias_sret", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const sret_p = try f.addBlockParam(gpa, bb0, .ptr);
        const slot = try f.addSlot(gpa, .{ .size = 24, .alignment = 8 });
        const src_p = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = slot, .off = 0 } });
        try testing.expect(ir.isProvablyNoAlias(&f, sret_p, src_p, sret_p));
        try testing.expect(!ir.isProvablyNoAlias(&f, sret_p, sret_p, sret_p));

        try ir.emitCopyLeaves(&f, gpa, bb0, sret_p, src_p, &token_leaves, ir.MemFlags.fromAlign(8), ir.MemFlags.fromAlign(8), sret_p);
        _ = try f.addRet(gpa, bb0, &.{});
        try verify_mod.verify(gpa, &f);

        // Interleaved: load, store, load, store, load, store (peak live regs = 1).
        const insts = f.blockConst(bb0).insts.items;
        var saw_store_before_last_load = false;
        var loads: usize = 0;
        var stores: usize = 0;
        for (insts) |iid| {
            switch (f.instConst(iid).op) {
                .load => {
                    loads += 1;
                    if (stores > 0) saw_store_before_last_load = true;
                },
                .store => stores += 1,
                else => {},
            }
        }
        try testing.expectEqual(@as(usize, 3), loads);
        try testing.expectEqual(@as(usize, 3), stores);
        try testing.expect(saw_store_before_last_load);
    }

    // 3. Potentially aliasing arbitrary pointers MUST emit ALL loads before ANY store!
    {
        var f = Func.init("g1_may_alias", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const dst_p = try f.addBlockParam(gpa, bb0, .ptr);
        const src_p = try f.addBlockParam(gpa, bb0, .ptr);
        try testing.expect(!ir.isProvablyNoAlias(&f, dst_p, src_p, .none));

        try ir.emitCopyLeaves(&f, gpa, bb0, dst_p, src_p, &token_leaves, ir.MemFlags.fromAlign(8), ir.MemFlags.fromAlign(8), .none);
        _ = try f.addRet(gpa, bb0, &.{});
        try verify_mod.verify(gpa, &f);

        var saw_store = false;
        var loads: usize = 0;
        var stores: usize = 0;
        for (f.blockConst(bb0).insts.items) |iid| {
            switch (f.instConst(iid).op) {
                .load => {
                    try testing.expect(!saw_store);
                    loads += 1;
                },
                .store => {
                    saw_store = true;
                    stores += 1;
                },
                else => {},
            }
        }
        try testing.expectEqual(@as(usize, 3), loads);
        try testing.expectEqual(@as(usize, 3), stores);
    }

    // 4. Self-copy (`dst == src`, non-volatile) emits 0 loads/stores.
    {
        var f = Func.init("g1_self_copy", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        try ir.emitCopyLeaves(&f, gpa, bb0, p, p, &token_leaves, ir.MemFlags.fromAlign(8), ir.MemFlags.fromAlign(8), .none);
        _ = try f.addRet(gpa, bb0, &.{});
        try testing.expectEqual(@as(usize, 1), f.blockConst(bb0).insts.items.len);
    }
}

test "Wave G3A: identical-target br_table and dead-inst cmp-je chains collapse to jmp" {
    const gpa = testing.allocator;

    // 1. `br_table` where all cases and default target the same block + identical args.
    {
        var f = Func.init("g3a_br_table_same_tgt", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);
        const bb0 = try f.addBlock(gpa);
        const bb_t = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, .i32);
        const c1 = try f.addIconst(gpa, bb0, .i32, 42);
        _ = try f.addBlockParam(gpa, bb_t, .i32);
        const cases = [_]ir.Func.SwitchCaseInput{
            .{ .lo = 0, .hi = 0, .target = bb_t, .args = &.{c1} },
            .{ .lo = 1, .hi = 3, .target = bb_t, .args = &.{c1} },
        };
        _ = try f.addBrTable(gpa, bb0, x, bb_t, &.{c1}, &cases);
        _ = try f.addRet(gpa, bb_t, &.{f.blockConst(bb_t).params.items[0]});

        const stats = try simplify_cfg.run(gpa, &f);
        try verify_mod.verify(gpa, &f);
        try testing.expect(stats.branches_folded > 0);
        try testing.expectEqual(@as(usize, 1), f.blocks.items.len);
        const term = f.instConst(f.blockConst(ir.BlockId.fromIndex(0)).terminator().?);
        try testing.expectEqual(ir.Opcode.ret, term.op);
    }

    // 2. 5-step `cmp; je T` chain (`StartTransactionCommand`-like) where intermediate blocks
    //    have dead `iconst`/`icmp` instructions before `br_if` -> collapses to single `ret`.
    {
        var f = Func.init("g3a_cmp_chain_same_tgt", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);
        const bb0 = try f.addBlock(gpa);
        const bbs = [_]ir.BlockId{
            bb0,
            try f.addBlock(gpa),
            try f.addBlock(gpa),
            try f.addBlock(gpa),
            try f.addBlock(gpa),
        };
        const bb_t = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, .i32);
        for (bbs, 0..) |bb, idx| {
            const k = try f.addIconst(gpa, bb, .i32, @intCast(idx + 1));
            const eq = try f.appendInst(gpa, bb, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = x, .b = k } });
            const next_bb = if (idx + 1 < bbs.len) bbs[idx + 1] else bb_t;
            _ = try f.addBrIf(gpa, bb, eq, bb_t, &.{}, next_bb, &.{});
        }
        const rv = try f.addIconst(gpa, bb_t, .i32, 7);
        _ = try f.addRet(gpa, bb_t, &.{rv});

        _ = try simplify_cfg.run(gpa, &f);
        try verify_mod.verify(gpa, &f);
        var br_count: usize = 0;
        for (f.blocks.items) |blk| {
            const tid = blk.terminator() orelse continue;
            if (f.instConst(tid).op == .br_if) br_count += 1;
        }
        try testing.expectEqual(@as(usize, 0), br_count);
    }
}

test "Wave G3B: dominated equality propagation & range br_table folding (with multi-pred guards)" {
    const gpa = testing.allocator;

    // 1. Positive: `br_if(x == 2, then_bb, else_bb)` where `then_bb` (sole pred) does
    //    `br_table(x)` -> `x` replaced with `2` and `br_table` folds completely!
    //    `else_bb` MUST still test `x`!
    {
        var f = Func.init("g3b_dom_eq_br_table", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);
        const bb0 = try f.addBlock(gpa);
        const bb_eq = try f.addBlock(gpa);
        const bb_else = try f.addBlock(gpa);
        const bb_c0 = try f.addBlock(gpa);
        const bb_c2 = try f.addBlock(gpa);
        const bb_def = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, .i8);
        const k2 = try f.addIconst(gpa, bb0, .i8, 2);
        const is2 = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = x, .b = k2 } });
        _ = try f.addBrIf(gpa, bb0, is2, bb_eq, &.{}, bb_else, &.{});

        const cases = [_]ir.Func.SwitchCaseInput{
            .{ .lo = 0, .hi = 0, .target = bb_c0, .args = &.{} },
            .{ .lo = 2, .hi = 2, .target = bb_c2, .args = &.{} },
        };
        _ = try f.addBrTable(gpa, bb_eq, x, bb_def, &.{}, &cases);

        const r0 = try f.addIconst(gpa, bb_c0, .i32, 10);
        _ = try f.addRet(gpa, bb_c0, &.{r0});
        const r2 = try f.addIconst(gpa, bb_c2, .i32, 20);
        _ = try f.addRet(gpa, bb_c2, &.{r2});
        const rd = try f.addIconst(gpa, bb_def, .i32, 30);
        _ = try f.addRet(gpa, bb_def, &.{rd});
        const xe = try f.appendInst(gpa, bb_else, .zext, .i32, .{ .un = .{ .a = x } });
        _ = try f.addRet(gpa, bb_else, &.{xe});

        _ = try simplify_cfg.run(gpa, &f);
        try verify_mod.verify(gpa, &f);

        var saw_br_table = false;
        var saw_ret_20 = false;
        for (f.blocks.items) |blk| {
            const tid = blk.terminator() orelse continue;
            const term = f.instConst(tid);
            if (term.op == .br_table) saw_br_table = true;
            if (term.op == .ret) {
                const args = f.extraInsts(term.data.ret.vals);
                if (args.len == 1) {
                    const rv = f.instConst(args[0]);
                    if (rv.op == .iconst and rv.data.imm64 == 20) saw_ret_20 = true;
                }
            }
        }
        try testing.expect(!saw_br_table);
        try testing.expect(saw_ret_20);
    }

    // 2. Negative: if `bb_join` is reachable from BOTH `then_bb` and `else_bb`, `x` is
    //    NOT substituted inside `bb_join`!
    {
        var f = Func.init("g3b_join_neg", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i8);
        const bb0 = try f.addBlock(gpa);
        const bb_t = try f.addBlock(gpa);
        const bb_f = try f.addBlock(gpa);
        const bb_join = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, .i8);
        const k2 = try f.addIconst(gpa, bb0, .i8, 2);
        const is2 = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = x, .b = k2 } });
        _ = try f.addBrIf(gpa, bb0, is2, bb_t, &.{}, bb_f, &.{});
        _ = try f.addJmp(gpa, bb_t, bb_join, &.{});
        _ = try f.addJmp(gpa, bb_f, bb_join, &.{});
        _ = try f.addRet(gpa, bb_join, &.{x});

        _ = try simplify_cfg.run(gpa, &f);
        try verify_mod.verify(gpa, &f);

        const ret_arg = blk: {
            for (f.blocks.items) |blk_item| {
                const tid = blk_item.terminator() orelse continue;
                const t = f.instConst(tid);
                if (t.op == .ret) break :blk f.extraInsts(t.data.ret.vals)[0];
            }
            unreachable;
        };
        try testing.expect(f.instConst(ret_arg).op != .iconst);
    }

    // 3. `range.zig`: folds `br_table(x)` when `x` is proven equal to constant `1` via `br_if`.
    {
        var f = Func.init("g3b_range_br_table", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);
        const bb0 = try f.addBlock(gpa);
        const bb_eq = try f.addBlock(gpa);
        const bb_else = try f.addBlock(gpa);
        const bb_c0 = try f.addBlock(gpa);
        const bb_c1 = try f.addBlock(gpa);
        const bb_def = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, .i32);
        const k1 = try f.addIconst(gpa, bb0, .i32, 1);
        const is1 = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = x, .b = k1 } });
        _ = try f.addBrIf(gpa, bb0, is1, bb_eq, &.{}, bb_else, &.{});
        const cases = [_]ir.Func.SwitchCaseInput{
            .{ .lo = 0, .hi = 0, .target = bb_c0, .args = &.{} },
            .{ .lo = 1, .hi = 1, .target = bb_c1, .args = &.{} },
        };
        _ = try f.addBrTable(gpa, bb_eq, x, bb_def, &.{}, &cases);
        const r0 = try f.addIconst(gpa, bb_c0, .i32, 100);
        _ = try f.addRet(gpa, bb_c0, &.{r0});
        const r1 = try f.addIconst(gpa, bb_c1, .i32, 200);
        _ = try f.addRet(gpa, bb_c1, &.{r1});
        const rd = try f.addIconst(gpa, bb_def, .i32, 300);
        _ = try f.addRet(gpa, bb_def, &.{rd});
        _ = try f.addRet(gpa, bb_else, &.{x});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const rstats = try range.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);
        try testing.expect(rstats.branches_folded > 0);
        try testing.expectEqual(ir.Opcode.jmp, f.instConst(f.blockConst(bb_eq).terminator().?).op);
        try testing.expectEqual(bb_c1, f.instConst(f.blockConst(bb_eq).terminator().?).data.jmp.target);
    }
}

test "Wave G3C: disjoint-range / redundant-guard subsumption (with soundness guards)" {
    const gpa = testing.allocator;

    // 1. Positive (`stepHeaderNameByte` shape):
    //    `if ('0' <= x && x <= '9') goto ERR; if (x == 'A') goto ERR; if (x != ':') goto ERR; goto OK;`
    //    Since `':'` (58) is NOT in `'0'..'9'` (48..57) and `!= 'A'` (65), collapses to 1 branch!
    {
        var f = Func.init("g3c_disjoint_guard_collapse", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);
        const bb0 = try f.addBlock(gpa);
        const bb1 = try f.addBlock(gpa);
        const bb2 = try f.addBlock(gpa);
        const bb_err = try f.addBlock(gpa);
        const bb_ok = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, .i8);

        // Guard 1: (x - '0') <=u ('9' - '0') -> bb_err else bb1
        const c48 = try f.addIconst(gpa, bb0, .i8, '0');
        const diff = try f.appendInst(gpa, bb0, .sub, .i8, .{ .bin = .{ .a = x, .b = c48 } });
        const c9 = try f.addIconst(gpa, bb0, .i8, '9' - '0');
        const in_dig = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ule, .a = diff, .b = c9 } });
        _ = try f.addBrIf(gpa, bb0, in_dig, bb_err, &.{}, bb1, &.{});

        // Guard 2: x == 'A' -> bb_err else bb2
        const c65 = try f.addIconst(gpa, bb1, .i8, 'A');
        const is_a = try f.appendInst(gpa, bb1, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = x, .b = c65 } });
        _ = try f.addBrIf(gpa, bb1, is_a, bb_err, &.{}, bb2, &.{});

        // Final check: x != ':' -> bb_err else bb_ok
        const c58 = try f.addIconst(gpa, bb2, .i8, ':');
        const ne_colon = try f.appendInst(gpa, bb2, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = x, .b = c58 } });
        _ = try f.addBrIf(gpa, bb2, ne_colon, bb_err, &.{}, bb_ok, &.{});

        const re = try f.addIconst(gpa, bb_err, .i32, @as(u32, @bitCast(@as(i32, -1))));
        _ = try f.addRet(gpa, bb_err, &.{re});
        const ro = try f.addIconst(gpa, bb_ok, .i32, 1);
        _ = try f.addRet(gpa, bb_ok, &.{ro});

        _ = try simplify_cfg.run(gpa, &f);
        try verify_mod.verify(gpa, &f);

        var br_count: usize = 0;
        for (f.blocks.items) |blk| {
            const tid = blk.terminator() orelse continue;
            if (f.instConst(tid).op == .br_if) br_count += 1;
        }
        try testing.expectEqual(@as(usize, 1), br_count);
    }

    // 2. Negative: if `cond1` evaluates to TRUE at `C` (e.g. `x == ':'` -> ERR, then `x != ':'` -> ERR),
    //    we MUST NOT drop `cond1` (otherwise `x == ':'` would incorrectly go to `ok_bb`)!
    {
        var f = Func.init("g3c_overlapping_guard_neg", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);
        const bb0 = try f.addBlock(gpa);
        const bb1 = try f.addBlock(gpa);
        const bb_err = try f.addBlock(gpa);
        const bb_ok = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, .i8);
        const c58 = try f.addIconst(gpa, bb0, .i8, ':');
        const eq_c = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = x, .b = c58 } });
        _ = try f.addBrIf(gpa, bb0, eq_c, bb_err, &.{}, bb1, &.{});
        const c58b = try f.addIconst(gpa, bb1, .i8, ':');
        const ne_c = try f.appendInst(gpa, bb1, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = x, .b = c58b } });
        _ = try f.addBrIf(gpa, bb1, ne_c, bb_err, &.{}, bb_ok, &.{});
        const re = try f.addIconst(gpa, bb_err, .i32, @as(u32, @bitCast(@as(i32, -1))));
        _ = try f.addRet(gpa, bb_err, &.{re});
        const ro = try f.addIconst(gpa, bb_ok, .i32, 1);
        _ = try f.addRet(gpa, bb_ok, &.{ro});

        _ = try simplify_cfg.run(gpa, &f);
        try verify_mod.verify(gpa, &f);

        // Should NOT bypass `bb0` into `bb1` (in fact `bb0` must keep guarding `x == ':'` -> ERR).
        const got_match = evalSsaFunc(&f, &.{':'});
        try testing.expectEqual(@as(u64, @as(u32, @bitCast(@as(i32, -1)))), got_match.ok);
    }

    // 3. Negative: `bb1` has a side effect (`store`) -> MUST NOT bypass `bb0`!
    {
        var f = Func.init("g3c_side_effect_neg", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);
        const bb0 = try f.addBlock(gpa);
        const bb1 = try f.addBlock(gpa);
        const bb_err = try f.addBlock(gpa);
        const bb_ok = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, .i8);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const c65 = try f.addIconst(gpa, bb0, .i8, 'A');
        const is_a = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = x, .b = c65 } });
        _ = try f.addBrIf(gpa, bb0, is_a, bb_err, &.{}, bb1, &.{});
        _ = try f.appendInst(gpa, bb1, .store, .void, .{ .store = .{ .ptr = p, .val = x, .off = 0, .flags = .{} } });
        const c58 = try f.addIconst(gpa, bb1, .i8, ':');
        const ne_c = try f.appendInst(gpa, bb1, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = x, .b = c58 } });
        _ = try f.addBrIf(gpa, bb1, ne_c, bb_err, &.{}, bb_ok, &.{});
        const re = try f.addIconst(gpa, bb_err, .i32, @as(u32, @bitCast(@as(i32, -1))));
        _ = try f.addRet(gpa, bb_err, &.{re});
        const ro = try f.addIconst(gpa, bb_ok, .i32, 1);
        _ = try f.addRet(gpa, bb_ok, &.{ro});

        _ = try simplify_cfg.run(gpa, &f);
        try verify_mod.verify(gpa, &f);

        var br_count: usize = 0;
        for (f.blocks.items) |blk| {
            const tid = blk.terminator() orelse continue;
            if (f.instConst(tid).op == .br_if) br_count += 1;
        }
        try testing.expectEqual(@as(usize, 2), br_count);
    }
}

test "Wave G6A: regalloc eliminates redundant load_spill->store_spill on edge_edits and narrow widths" {
    const gpa = testing.allocator;

    const target: mach.TargetDesc = .{
        .gp_allocatable = 0b1111_1011_1100_1111, // exclude rsp(4), rbp(5), r10(10)
        .fp_allocatable = 0x7fff,
        .gp_caller_saved = 0b0000_1111_1100_1111,
        .gp_callee_saved = 0b1111_0000_0000_0000,
        .fp_caller_saved = 0x7fff,
        .fp_callee_saved = 0x0000,
        .scratch_gp = mach.PhysReg.fromIndex(10),
        .scratch_fp = mach.PhysReg.fromIndex(15),
    };

    var vf = mach.VFunc.init("g6a_edge_spill", target);
    defer vf.deinit(gpa);
    const b0 = try vf.addBlock(gpa);
    const b1 = try vf.addBlock(gpa);
    const b2 = try vf.addBlock(gpa);
    const v0 = try vf.addVReg(gpa, .gp, 8);
    const v1 = try vf.addVReg(gpa, .gp, 1);
    const term0 = try vf.appendInst(gpa, b0, 1, &.{.{ .vreg = v0, .kind = .use }}, .{ .flags = .{ .is_terminator = true } });
    const term1 = try vf.appendInst(gpa, b1, 1, &.{}, .{ .flags = .{ .is_terminator = true } });
    const term2 = try vf.appendInst(gpa, b2, 1, &.{}, .{ .flags = .{ .is_terminator = true } });
    try vf.addEdge(gpa, b0, b1, &.{});
    try vf.addEdge(gpa, b0, b2, &.{});

    const num_insts = vf.insts.items.len;
    const before_inst = try gpa.alloc(mach.ExtraRange, num_insts);
    defer gpa.free(before_inst);
    @memset(before_inst, .{});
    const after_inst = try gpa.alloc(mach.ExtraRange, num_insts);
    defer gpa.free(after_inst);
    @memset(after_inst, .{});
    const edge_edits = try gpa.alloc(mach.ExtraRange, 2);
    defer gpa.free(edge_edits);
    @memset(edge_edits, .{});
    const block_edge_base = [_]u32{ 0, 2, 2 };
    const rpo_blocks = [_]mach.MBlockId{ b0, b1, b2 };
    const operand_regs = [_]mach.PhysReg{mach.PhysReg.fromIndex(0)};
    _ = term1;
    _ = term2;
    _ = v1;

    var edits: std.ArrayListUnmanaged(regalloc.Edit) = .empty;
    defer edits.deinit(gpa);

    // b0 before terminator: load_spill(rax, s0, 8, foldable=true)
    try edits.append(gpa, .{ .load_spill = .{ .class = .gp, .dst = mach.PhysReg.fromIndex(0), .slot = mach.SpillSlot.fromIndex(0), .byte_size = 8, .foldable = true } });
    before_inst[term0.index()] = .{ .start = 0, .len = 1 };

    // Edge 0 (b0 -> b1): redundant store_spill(s0, rax, 8) + narrow load_spill(r10, s1, 1) -> store_spill(s1, r10, 1)
    try edits.append(gpa, .{ .store_spill = .{ .class = .gp, .slot = mach.SpillSlot.fromIndex(0), .src = mach.PhysReg.fromIndex(0), .byte_size = 8 } });
    try edits.append(gpa, .{ .load_spill = .{ .class = .gp, .dst = mach.PhysReg.fromIndex(10), .slot = mach.SpillSlot.fromIndex(1), .byte_size = 1 } });
    try edits.append(gpa, .{ .store_spill = .{ .class = .gp, .slot = mach.SpillSlot.fromIndex(1), .src = mach.PhysReg.fromIndex(10), .byte_size = 1 } });
    edge_edits[0] = .{ .start = 1, .len = 3 };

    // Edge 1 (b0 -> b2): store_spill(s0, rax, 8) MUST also be dropped (edge 0 didn't corrupt cache)
    // AND store_spill(s2, rax, 8) (different slot!) MUST be kept!
    try edits.append(gpa, .{ .store_spill = .{ .class = .gp, .slot = mach.SpillSlot.fromIndex(0), .src = mach.PhysReg.fromIndex(0), .byte_size = 8 } });
    try edits.append(gpa, .{ .store_spill = .{ .class = .gp, .slot = mach.SpillSlot.fromIndex(2), .src = mach.PhysReg.fromIndex(0), .byte_size = 8 } });
    edge_edits[1] = .{ .start = 4, .len = 2 };

    try regalloc.runForwardSpillCachePassForTest(
        gpa,
        &vf,
        &rpo_blocks,
        &operand_regs,
        before_inst,
        after_inst,
        edge_edits,
        &block_edge_base,
        &edits,
    );

    // Originating load_spill MUST be pinned non-foldable!
    const b0_ed = edits.items[before_inst[term0.index()].start .. before_inst[term0.index()].start + before_inst[term0.index()].len];
    try testing.expectEqual(@as(usize, 1), b0_ed.len);
    try testing.expect(!b0_ed[0].load_spill.foldable);

    // Edge 0: both redundant stores dropped, leaving only narrow load_spill(r10, s1, 1).
    const e0_ed = edits.items[edge_edits[0].start .. edge_edits[0].start + edge_edits[0].len];
    try testing.expectEqual(@as(usize, 1), e0_ed.len);
    try testing.expect(e0_ed[0] == .load_spill);

    // Edge 1: redundant store to s0 dropped, store to s2 preserved!
    const e1_ed = edits.items[edge_edits[1].start .. edge_edits[1].start + edge_edits[1].len];
    try testing.expectEqual(@as(usize, 1), e1_ed.len);
    try testing.expect(e1_ed[0] == .store_spill);
    try testing.expectEqual(mach.SpillSlot.fromIndex(2), e1_ed[0].store_spill.slot);
}

test "Wave G R1: runForwardSpillCachePass must not cache scratch_gp after remat+store_spill" {
    const gpa = testing.allocator;
    const target: mach.TargetDesc = .{
        .gp_allocatable = 0b1111_1011_1100_1111,
        .fp_allocatable = 0x7fff,
        .gp_caller_saved = 0b0000_1111_1100_1111,
        .gp_callee_saved = 0b1111_0000_0000_0000,
        .fp_caller_saved = 0x7fff,
        .fp_callee_saved = 0x0000,
        .scratch_gp = mach.PhysReg.fromIndex(10),
        .scratch_fp = mach.PhysReg.fromIndex(15),
    };

    var vf = mach.VFunc.init("g_r1_remat_cache_bug", target);
    defer vf.deinit(gpa);
    const b0 = try vf.addBlock(gpa);
    const v_remat = try vf.addVReg(gpa, .gp, 8);
    const v_dst = try vf.addVReg(gpa, .gp, 8);
    const i_remat = try vf.appendInst(gpa, b0, 1, &.{.{ .vreg = v_remat, .kind = .def }}, .{ .flags = .{ .is_remat = true } });
    const i_mid = try vf.appendInst(gpa, b0, 2, &.{.{ .vreg = v_dst, .kind = .def }}, .{ .flags = .{ .allow_scratch_gp_temp = true } });
    _ = try vf.appendInst(gpa, b0, 3, &.{}, .{ .flags = .{ .is_terminator = true } });

    const num_insts = vf.insts.items.len;
    const before_inst = try gpa.alloc(mach.ExtraRange, num_insts);
    defer gpa.free(before_inst);
    @memset(before_inst, .{});
    const after_inst = try gpa.alloc(mach.ExtraRange, num_insts);
    defer gpa.free(after_inst);
    @memset(after_inst, .{});
    const edge_edits = try gpa.alloc(mach.ExtraRange, 0);
    defer gpa.free(edge_edits);
    const block_edge_base = [_]u32{0};
    const rpo_blocks = [_]mach.MBlockId{b0};
    const operand_regs = [_]mach.PhysReg{ mach.PhysReg.fromIndex(0), mach.PhysReg.fromIndex(1) };

    var edits: std.ArrayListUnmanaged(regalloc.Edit) = .empty;
    defer edits.deinit(gpa);
    // before_inst[i_mid]: remat(r10, i_remat, 8) + store_spill(s0, r10, 8)
    try edits.append(gpa, .{ .remat = .{ .class = .gp, .dst = mach.PhysReg.fromIndex(10), .inst = i_remat, .byte_size = 8 } });
    try edits.append(gpa, .{ .store_spill = .{ .class = .gp, .slot = mach.SpillSlot.fromIndex(0), .src = mach.PhysReg.fromIndex(10), .byte_size = 8 } });
    before_inst[i_mid.index()] = .{ .start = 0, .len = 2 };
    // after_inst[i_mid]: load_spill(rcx, s0, 8) — MUST remain `load_spill`, NOT `move_reg(rcx, r10)`!
    try edits.append(gpa, .{ .load_spill = .{ .class = .gp, .dst = mach.PhysReg.fromIndex(1), .slot = mach.SpillSlot.fromIndex(0), .byte_size = 8 } });
    after_inst[i_mid.index()] = .{ .start = 2, .len = 1 };

    try regalloc.runForwardSpillCachePassForTest(
        gpa,
        &vf,
        &rpo_blocks,
        &operand_regs,
        before_inst,
        after_inst,
        edge_edits,
        &block_edge_base,
        &edits,
    );

    const a_ed = edits.items[after_inst[i_mid.index()].start .. after_inst[i_mid.index()].start + after_inst[i_mid.index()].len];
    try testing.expectEqual(@as(usize, 1), a_ed.len);
    try testing.expect(a_ed[0] == .load_spill);
}

test "Wave G R1: evalPureDagWithBinding bounds diamond DAG traversal" {
    const gpa = testing.allocator;
    var f = Func.init("g_r1_diamond_dag", .{ .ptr_bits = 64, .endian = .little });
    defer f.deinit(gpa);
    try f.addRetType(gpa, .i32);
    const bb0 = try f.addBlock(gpa);
    const bb1 = try f.addBlock(gpa);
    const bb_err = try f.addBlock(gpa);
    const bb_ok = try f.addBlock(gpa);
    const x = try f.addBlockParam(gpa, bb0, .i8);
    var cur = try f.appendInst(gpa, bb0, .zext, .i32, .{ .un = .{ .a = x } });
    for (0..10) |_| {
        cur = try f.appendInst(gpa, bb0, .add, .i32, .{ .bin = .{ .a = cur, .b = cur } });
    }
    const z = try f.addIconst(gpa, bb0, .i32, 0);
    const eq = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = cur, .b = z } });
    _ = try f.addBrIf(gpa, bb0, eq, bb_err, &.{}, bb1, &.{});
    const c1 = try f.addIconst(gpa, bb1, .i8, 1);
    const ne = try f.appendInst(gpa, bb1, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = x, .b = c1 } });
    _ = try f.addBrIf(gpa, bb1, ne, bb_err, &.{}, bb_ok, &.{});
    const re = try f.addIconst(gpa, bb_err, .i32, @as(u32, @bitCast(@as(i32, -1))));
    _ = try f.addRet(gpa, bb_err, &.{re});
    const ro = try f.addIconst(gpa, bb_ok, .i32, 1);
    _ = try f.addRet(gpa, bb_ok, &.{ro});

    _ = try simplify_cfg.run(gpa, &f);
    try verify_mod.verify(gpa, &f);
    // At depth 10 diamond DAG (depth 12 < 16), unbounded traversal visits 2^10 = 1024 nodes
    // and collapses `bb0`; with the 64-step budget it bails out cleanly preserving `bb0`'s branch.
    var br_count: usize = 0;
    for (f.blocks.items) |blk| {
        const tid = blk.terminator() orelse continue;
        if (f.instConst(tid).op == .br_if) br_count += 1;
    }
    try testing.expectEqual(@as(usize, 2), br_count);
}

test "Wave G2/G5-A: cache v30, 2-block early-exit loop unrolling (rotated & pre-test) + const UAV folding" {
    const gpa = testing.allocator;

    // 0. Cache format bumped to >= 30 for Wave G2/G5.
    try testing.expect(func_cache.CACHE_FORMAT_VERSION >= 30);

    // 1. Post-rotated 2-block early-exit counted loop (`eqIgnoreCaseLower` on "chunked"):
    //    bb0 -> hdr(0): lower_lut[input[i]] != lit[i] ? early_exit : latch
    //    latch: i_next = i + 1; i_next < 7 ? hdr(i_next) : normal_exit
    {
        var f = Func.init("eq_ignore_case_rotated_chunked", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i1);
        _ = try f.addUav(gpa, 100, 1); // uav#0: lower_lut
        _ = try f.addUav(gpa, 101, 2); // uav#1: "chunked"

        const bb0 = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_latch = try f.addBlock(gpa);
        const bb_false = try f.addBlock(gpa);
        const bb_true = try f.addBlock(gpa);

        const input_ptr = try f.addBlockParam(gpa, bb0, .ptr);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const c7 = try f.addIconst(gpa, bb0, .i64, 7);
        const lut_ptr = try f.appendInst(gpa, bb0, .sym_addr, .ptr, .{ .sym = .{ .kind = .uav, .id = 0 } });
        const lit_ptr = try f.appendInst(gpa, bb0, .sym_addr, .ptr, .{ .sym = .{ .kind = .uav, .id = 1 } });
        _ = try f.addJmp(gpa, bb0, bb_hdr, &.{c0});

        const iv = try f.addBlockParam(gpa, bb_hdr, .i64);
        const inp_p = try f.appendInst(gpa, bb_hdr, .ptr_add, .ptr, .{ .bin = .{ .a = input_ptr, .b = iv } });
        const lit_p = try f.appendInst(gpa, bb_hdr, .ptr_add, .ptr, .{ .bin = .{ .a = lit_ptr, .b = iv } });
        const lit_b = try f.appendInst(gpa, bb_hdr, .load, .i8, .{ .load = .{ .ptr = lit_p, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        const inp_b = try f.appendInst(gpa, bb_hdr, .load, .i8, .{ .load = .{ .ptr = inp_p, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        const inp_z = try f.appendInst(gpa, bb_hdr, .zext, .i64, .{ .un = .{ .a = inp_b } });
        const lut_p = try f.appendInst(gpa, bb_hdr, .ptr_add, .ptr, .{ .bin = .{ .a = lut_ptr, .b = inp_z } });
        const low_b = try f.appendInst(gpa, bb_hdr, .load, .i8, .{ .load = .{ .ptr = lut_p, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        const neq = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = low_b, .b = lit_b } });
        _ = try f.addBrIf(gpa, bb_hdr, neq, bb_false, &.{}, bb_latch, &.{});

        const c1 = try f.addIconst(gpa, bb_latch, .i64, 1);
        const iv_next = try f.appendInst(gpa, bb_latch, .add, .i64, .{ .bin = .{ .a = iv, .b = c1 } });
        const more = try f.appendInst(gpa, bb_latch, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = iv_next, .b = c7 } });
        _ = try f.addBrIf(gpa, bb_latch, more, bb_hdr, &.{iv_next}, bb_true, &.{});

        const rf = try f.addIconst(gpa, bb_false, .i1, 0);
        _ = try f.addRet(gpa, bb_false, &.{rf});
        const rt = try f.addIconst(gpa, bb_true, .i1, 1);
        _ = try f.addRet(gpa, bb_true, &.{rt});

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const unrolled = try licm.unrollCountedLoops(gpa, &f, &cfg);
        try testing.expect(unrolled >= 1);
        try verify_mod.verify(gpa, &f);

        // Zero loops remain after full unroll!
        cfg.deinit(gpa);
        cfg = try Cfg.compute(gpa, &f);
        try testing.expectEqual(@as(usize, 0), cfg.loops.len);

        // GVN + constant UAV byte folding turns all 7 `lit[0..6]` loads into immediate iconsts!
        _ = try gvn.run(gpa, &f, &cfg);
        const uav_bytes = [_]?[]const u8{ null, "chunked" };
        const folded = gvn.foldConstUavLoads(&f, &cfg, &uav_bytes);
        try testing.expectEqual(@as(u32, 7), folded);
        _ = try gvn.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);

        // Verify all 7 literal bytes appear as immediate RHS/LHS operands on `icmp ne`.
        var seen: [7]bool = @splat(false);
        const expected = "chunked";
        for (cfg.rpo) |bid| {
            for (f.blockConst(bid).insts.items) |iid| {
                const inst = f.instConst(iid);
                if (inst.op != .icmp or inst.data.icmp.cond != .ne) continue;
                const b = f.instConst(inst.data.icmp.b);
                if (b.op != .iconst) continue;
                for (expected, 0..) |ch, idx| {
                    if (b.data.imm64 == ch) seen[idx] = true;
                }
            }
        }
        for (seen) |ok| try testing.expect(ok);
    }

    // 2. Pre-test 2-block early-exit counted loop (`hdr`: `i < 4` -> `body` / `normal_exit(i)`).
    {
        var f = Func.init("eq_ignore_case_pretest_gzip", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        _ = try f.addUav(gpa, 200, 1); // uav#0: "gzip"

        const bb0 = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_body = try f.addBlock(gpa);
        const bb_early = try f.addBlock(gpa);
        const bb_done = try f.addBlock(gpa);

        const inp = try f.addBlockParam(gpa, bb0, .ptr);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const c4 = try f.addIconst(gpa, bb0, .i64, 4);
        const lit = try f.appendInst(gpa, bb0, .sym_addr, .ptr, .{ .sym = .{ .kind = .uav, .id = 0 } });
        _ = try f.addJmp(gpa, bb0, bb_hdr, &.{c0});

        const iv = try f.addBlockParam(gpa, bb_hdr, .i64);
        const cond = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = iv, .b = c4 } });
        _ = try f.addBrIf(gpa, bb_hdr, cond, bb_body, &.{}, bb_done, &.{iv});

        const p1 = try f.appendInst(gpa, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = inp, .b = iv } });
        const p2 = try f.appendInst(gpa, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = lit, .b = iv } });
        const b1 = try f.appendInst(gpa, bb_body, .load, .i8, .{ .load = .{ .ptr = p1, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        const b2 = try f.appendInst(gpa, bb_body, .load, .i8, .{ .load = .{ .ptr = p2, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        const neq = try f.appendInst(gpa, bb_body, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = b1, .b = b2 } });
        const c1 = try f.addIconst(gpa, bb_body, .i64, 1);
        const iv_next = try f.appendInst(gpa, bb_body, .add, .i64, .{ .bin = .{ .a = iv, .b = c1 } });
        _ = try f.addBrIf(gpa, bb_body, neq, bb_early, &.{iv}, bb_hdr, &.{iv_next});

        const ep = try f.addBlockParam(gpa, bb_early, .i64);
        _ = try f.addRet(gpa, bb_early, &.{ep});
        const dp = try f.addBlockParam(gpa, bb_done, .i64);
        _ = try f.addRet(gpa, bb_done, &.{dp});

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const unrolled = try licm.unrollCountedLoops(gpa, &f, &cfg);
        try testing.expect(unrolled >= 1);
        try verify_mod.verify(gpa, &f);
        cfg.deinit(gpa);
        cfg = try Cfg.compute(gpa, &f);
        try testing.expectEqual(@as(usize, 0), cfg.loops.len);
        _ = try gvn.run(gpa, &f, &cfg);
        const uav_bytes = [_]?[]const u8{"gzip"};
        const folded = gvn.foldConstUavLoads(&f, &cfg, &uav_bytes);
        try testing.expectEqual(@as(u32, 4), folded);
    }

    // 3. Soundness guard: 2-block early-exit loop whose body value is used directly
    //    (non-edge-arg) in `early_exit` MUST NOT be unrolled!
    {
        var f = Func.init("early_exit_direct_use_guard", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_latch = try f.addBlock(gpa);
        const bb_false = try f.addBlock(gpa);
        const bb_true = try f.addBlock(gpa);

        const inp = try f.addBlockParam(gpa, bb0, .ptr);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const c4 = try f.addIconst(gpa, bb0, .i64, 4);
        _ = try f.addJmp(gpa, bb0, bb_hdr, &.{c0});

        const iv = try f.addBlockParam(gpa, bb_hdr, .i64);
        const p = try f.appendInst(gpa, bb_hdr, .ptr_add, .ptr, .{ .bin = .{ .a = inp, .b = iv } });
        const b = try f.appendInst(gpa, bb_hdr, .load, .i8, .{ .load = .{ .ptr = p, .off = 0, .flags = .{} } });
        const z = try f.addIconst(gpa, bb_hdr, .i8, 0);
        const neq = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = b, .b = z } });
        _ = try f.addBrIf(gpa, bb_hdr, neq, bb_false, &.{}, bb_latch, &.{});

        const c1 = try f.addIconst(gpa, bb_latch, .i64, 1);
        const iv_next = try f.appendInst(gpa, bb_latch, .add, .i64, .{ .bin = .{ .a = iv, .b = c1 } });
        const more = try f.appendInst(gpa, bb_latch, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = iv_next, .b = c4 } });
        _ = try f.addBrIf(gpa, bb_latch, more, bb_hdr, &.{iv_next}, bb_true, &.{});

        // Direct non-edge-arg use of `iv` in `bb_false`!
        _ = try f.addRet(gpa, bb_false, &.{iv});
        _ = try f.addRet(gpa, bb_true, &.{c4});

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const unrolled = try licm.unrollCountedLoops(gpa, &f, &cfg);
        try testing.expectEqual(@as(u32, 0), unrolled);
    }
}

test "Wave G5-B: AliasCtx base+nonneg-index disjointness & cross-block all-preds load forwarding" {
    const gpa = testing.allocator;

    // 1. Alias disjointness: `base + 0x23` (1B) vs `base + 0x28 + zext(u8/u32) * 16` (16B).
    {
        var f = Func.init("resowner_alias_disjoint", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i8);
        const bb0 = try f.addBlock(gpa);
        const base = try f.addBlockParam(gpa, bb0, .ptr);
        const idx8 = try f.addBlockParam(gpa, bb0, .i8);
        const idx32 = try f.addBlockParam(gpa, bb0, .i32);
        const val = try f.addBlockParam(gpa, bb0, .i64);

        const c_28 = try f.addIconst(gpa, bb0, .i64, 0x28);
        const c_20 = try f.addIconst(gpa, bb0, .i64, 0x20);
        const c_16 = try f.addIconst(gpa, bb0, .i64, 16);
        const c_huge = try f.addIconst(gpa, bb0, .i64, 0xFFFF_FFFF);

        const idx8_z = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = idx8 } });
        const off8 = try f.appendInst(gpa, bb0, .mul, .i64, .{ .bin = .{ .a = idx8_z, .b = c_16 } });
        const arr8 = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = base, .b = c_28 } });
        const st_ptr8 = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = arr8, .b = off8 } });

        const idx32_z = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = idx32 } });
        const off32 = try f.appendInst(gpa, bb0, .mul, .i64, .{ .bin = .{ .a = idx32_z, .b = c_16 } });
        const st_ptr32 = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = arr8, .b = off32 } });

        // Overlapping base `0x20` vs load at `0x23`: MUST alias!
        const arr_ov = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = base, .b = c_20 } });
        const st_ptr_ov = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = arr_ov, .b = off8 } });

        // Huge multiplier that could wrap 64-bit address space: MUST alias!
        const off_wrap = try f.appendInst(gpa, bb0, .mul, .i64, .{ .bin = .{ .a = idx32_z, .b = c_huge } });
        const st_ptr_wrap = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = arr8, .b = off_wrap } });

        const n1 = try f.appendInst(gpa, bb0, .load, .i8, .{ .load = .{ .ptr = base, .off = 0x23, .flags = .{} } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = st_ptr8, .val = val, .off = 0, .flags = .{} } });
        const n2 = try f.appendInst(gpa, bb0, .load, .i8, .{ .load = .{ .ptr = base, .off = 0x23, .flags = .{} } });
        const sum = try f.appendInst(gpa, bb0, .add, .i8, .{ .bin = .{ .a = n1, .b = n2 } });
        _ = try f.addRet(gpa, bb0, &.{sum});

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var aa = try licm.AliasCtx.compute(gpa, &f, &cfg);
        defer aa.deinit(gpa);

        try testing.expect(!aa.mayAlias(base, 0x23, 1, st_ptr8, 0, 16));
        try testing.expect(!aa.mayAlias(base, 0x23, 1, st_ptr32, 0, 16));
        try testing.expect(aa.mayAlias(base, 0x23, 1, st_ptr_ov, 0, 16));
        try testing.expect(aa.mayAlias(base, 0x23, 1, st_ptr_wrap, 0, 8));

        // End-to-end `licm.run`: redundant reload `n2` must be eliminated!
        const stats = try licm.run(gpa, &f, &cfg);
        try testing.expect(stats.loads_forwarded >= 1);
        try verify_mod.verify(gpa, &f);
    }

    const countLiveOp = struct {
        fn call(f: *const Func, op: ir.Opcode) usize {
            var n: usize = 0;
            for (f.blocks.items) |blk| {
                for (blk.insts.items) |iid| {
                    if (f.instConst(iid).op == op) n += 1;
                }
            }
            return n;
        }
    }.call;

    // 2. Cross-block all-preds load forwarding (same value across both preds).
    {
        var f = Func.init("all_preds_same_val_fwd", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const bb_a = try f.addBlock(gpa);
        const bb_b = try f.addBlock(gpa);
        const bb_m = try f.addBlock(gpa);

        const cond = try f.addBlockParam(gpa, bb0, .i1);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const x = try f.addBlockParam(gpa, bb0, .i64);
        _ = try f.addBrIf(gpa, bb0, cond, bb_a, &.{}, bb_b, &.{});

        _ = try f.appendInst(gpa, bb_a, .store, .void, .{ .store = .{ .ptr = p, .val = x, .off = 0, .flags = .{} } });
        _ = try f.addJmp(gpa, bb_a, bb_m, &.{});
        _ = try f.appendInst(gpa, bb_b, .store, .void, .{ .store = .{ .ptr = p, .val = x, .off = 0, .flags = .{} } });
        _ = try f.addJmp(gpa, bb_b, bb_m, &.{});

        const ld = try f.appendInst(gpa, bb_m, .load, .i64, .{ .load = .{ .ptr = p, .off = 0, .flags = .{} } });
        _ = try f.addRet(gpa, bb_m, &.{ld});

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const stats = try licm.run(gpa, &f, &cfg);
        try testing.expect(stats.loads_forwarded >= 1);
        try verify_mod.verify(gpa, &f);
        try testing.expectEqual(@as(usize, 0), countLiveOp(&f, .load));
    }

    // 3. Cross-block all-preds load forwarding (differing values in 2 preds -> block param!).
    {
        var f = Func.init("all_preds_diff_val_fwd", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const bb_a = try f.addBlock(gpa);
        const bb_b = try f.addBlock(gpa);
        const bb_m = try f.addBlock(gpa);

        const cond = try f.addBlockParam(gpa, bb0, .i1);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const va = try f.addBlockParam(gpa, bb0, .i64);
        const vb = try f.addBlockParam(gpa, bb0, .i64);
        _ = try f.addBrIf(gpa, bb0, cond, bb_a, &.{}, bb_b, &.{});

        _ = try f.appendInst(gpa, bb_a, .store, .void, .{ .store = .{ .ptr = p, .val = va, .off = 0, .flags = .{} } });
        _ = try f.addJmp(gpa, bb_a, bb_m, &.{});
        _ = try f.appendInst(gpa, bb_b, .store, .void, .{ .store = .{ .ptr = p, .val = vb, .off = 0, .flags = .{} } });
        _ = try f.addJmp(gpa, bb_b, bb_m, &.{});

        const ld = try f.appendInst(gpa, bb_m, .load, .i64, .{ .load = .{ .ptr = p, .off = 0, .flags = .{} } });
        _ = try f.addRet(gpa, bb_m, &.{ld});

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const stats = try licm.run(gpa, &f, &cfg);
        try testing.expect(stats.loads_forwarded >= 1);
        try verify_mod.verify(gpa, &f);
        try testing.expectEqual(@as(usize, 0), countLiveOp(&f, .load));
        try testing.expectEqual(@as(usize, 1), f.blockConst(bb_m).params.items.len);
    }
}

test "Wave G2/G5 R1: cache v31 UAV bytes key, adjacent early-exit loops, unreachable preds, and select zero identity" {
    const gpa = testing.allocator;

    // 0. Cache format bumped to >= 31 for Round 1 fixes.
    try testing.expect(func_cache.CACHE_FORMAT_VERSION >= 31);

    // 1. Defect 1: `func_cache.computeKey` MUST distinguish identical IR with different UAV bytes!
    {
        var f = Func.init("uav_bytes_key_test", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i8);
        _ = try f.addUav(gpa, 10, 1);
        const bb0 = try f.addBlock(gpa);
        const p = try f.appendInst(gpa, bb0, .sym_addr, .ptr, .{ .sym = .{ .kind = .uav, .id = 0 } });
        const b = try f.appendInst(gpa, bb0, .load, .i8, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        _ = try f.addRet(gpa, bb0, &.{b});

        var cfg1 = defaultTestCacheConfig();
        const bytes1 = [_]?[]const u8{"chunked"};
        cfg1.uav_bytes = &bytes1;
        var cfg2 = defaultTestCacheConfig();
        const bytes2 = [_]?[]const u8{"xxxxxxx"};
        cfg2.uav_bytes = &bytes2;

        var k1 = try func_cache.computeKey(gpa, &f, cfg1);
        defer k1.deinit(gpa);
        var k2 = try func_cache.computeKey(gpa, &f, cfg2);
        defer k2.deinit(gpa);
        try testing.expect(!std.mem.eql(u8, &k1.digest, &k2.digest));
    }

    // 2. Defect 4: Adjacent 2-block early-exit loops where `L1.early_bb == L2.header`
    //    MUST both unroll cleanly with fresh `cfg.preds` and pass `verify.verify`!
    {
        var f = Func.init("adjacent_early_exit_loops", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i8);
        const bb0 = try f.addBlock(gpa);
        const bb_h1 = try f.addBlock(gpa);
        const bb_l1 = try f.addBlock(gpa);
        const bb_h2 = try f.addBlock(gpa);
        const bb_l2 = try f.addBlock(gpa);
        const bb_m1 = try f.addBlock(gpa);
        const bb_m2 = try f.addBlock(gpa);
        const bb_fail = try f.addBlock(gpa);

        const inp = try f.addBlockParam(gpa, bb0, .ptr);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const c3 = try f.addIconst(gpa, bb0, .i64, 3);
        const k_a = try f.addIconst(gpa, bb0, .i8, 'a');
        const k_b = try f.addIconst(gpa, bb0, .i8, 'b');
        _ = try f.addJmp(gpa, bb0, bb_h1, &.{c0});

        // L1: matches 3x 'a'; early exit jumps directly into L2.header(c0)!
        const iv1 = try f.addBlockParam(gpa, bb_h1, .i64);
        const p1 = try f.appendInst(gpa, bb_h1, .ptr_add, .ptr, .{ .bin = .{ .a = inp, .b = iv1 } });
        const b1 = try f.appendInst(gpa, bb_h1, .load, .i8, .{ .load = .{ .ptr = p1, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        const ne1 = try f.appendInst(gpa, bb_h1, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = b1, .b = k_a } });
        _ = try f.addBrIf(gpa, bb_h1, ne1, bb_h2, &.{c0}, bb_l1, &.{});
        const one1 = try f.addIconst(gpa, bb_l1, .i64, 1);
        const iv1_n = try f.appendInst(gpa, bb_l1, .add, .i64, .{ .bin = .{ .a = iv1, .b = one1 } });
        const more1 = try f.appendInst(gpa, bb_l1, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = iv1_n, .b = c3 } });
        _ = try f.addBrIf(gpa, bb_l1, more1, bb_h1, &.{iv1_n}, bb_m1, &.{});

        // L2: matches 3x 'b'
        const iv2 = try f.addBlockParam(gpa, bb_h2, .i64);
        const p2 = try f.appendInst(gpa, bb_h2, .ptr_add, .ptr, .{ .bin = .{ .a = inp, .b = iv2 } });
        const b2 = try f.appendInst(gpa, bb_h2, .load, .i8, .{ .load = .{ .ptr = p2, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        const ne2 = try f.appendInst(gpa, bb_h2, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = b2, .b = k_b } });
        _ = try f.addBrIf(gpa, bb_h2, ne2, bb_fail, &.{}, bb_l2, &.{});
        const one2 = try f.addIconst(gpa, bb_l2, .i64, 1);
        const iv2_n = try f.appendInst(gpa, bb_l2, .add, .i64, .{ .bin = .{ .a = iv2, .b = one2 } });
        const more2 = try f.appendInst(gpa, bb_l2, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = iv2_n, .b = c3 } });
        _ = try f.addBrIf(gpa, bb_l2, more2, bb_h2, &.{iv2_n}, bb_m2, &.{});

        const r1 = try f.addIconst(gpa, bb_m1, .i8, 1);
        _ = try f.addRet(gpa, bb_m1, &.{r1});
        const r2 = try f.addIconst(gpa, bb_m2, .i8, 2);
        _ = try f.addRet(gpa, bb_m2, &.{r2});
        const r0 = try f.addIconst(gpa, bb_fail, .i8, 0);
        _ = try f.addRet(gpa, bb_fail, &.{r0});

        // After `L1` unrolls, `L2.header` now has 3 external predecessors (one per unrolled
        // mismatch edge from `L1`). With fresh CFG recomputation, `L2` safely skips unrolling
        // instead of reading stale `cfg.preds` (`ext_preds == 1`) and crashing `verify` with
        // `error.BlockArgCountMismatch`!
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const unrolled = try licm.unrollCountedLoops(gpa, &f, &cfg);
        try testing.expectEqual(@as(u32, 1), unrolled);
        try verify_mod.verify(gpa, &f);
        cfg.deinit(gpa);
        cfg = try Cfg.compute(gpa, &f);
        try testing.expectEqual(@as(usize, 1), cfg.loops.len);
    }

    // 3. Defect 5: Unreachable predecessor targeting merge block in `runLocalMemOpt` or
    //    `header` in `tryUnrollEarlyExit2BlockLoop` MUST NOT corrupt block param arity!
    {
        var f = Func.init("unreach_pred_phi_fwd_guard", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const bb_a = try f.addBlock(gpa);
        const bb_b = try f.addBlock(gpa);
        const bb_m = try f.addBlock(gpa);
        const bb_dead = try f.addBlock(gpa);

        const cond = try f.addBlockParam(gpa, bb0, .i1);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const va = try f.addBlockParam(gpa, bb0, .i64);
        const vb = try f.addBlockParam(gpa, bb0, .i64);
        _ = try f.addBrIf(gpa, bb0, cond, bb_a, &.{}, bb_b, &.{});
        _ = try f.appendInst(gpa, bb_a, .store, .void, .{ .store = .{ .ptr = p, .val = va, .off = 0, .flags = .{} } });
        _ = try f.addJmp(gpa, bb_a, bb_m, &.{});
        _ = try f.appendInst(gpa, bb_b, .store, .void, .{ .store = .{ .ptr = p, .val = vb, .off = 0, .flags = .{} } });
        _ = try f.addJmp(gpa, bb_b, bb_m, &.{});
        // Unreachable block jumping to `bb_m` with 0 args!
        _ = try f.addJmp(gpa, bb_dead, bb_m, &.{});

        const ld = try f.appendInst(gpa, bb_m, .load, .i64, .{ .load = .{ .ptr = p, .off = 0, .flags = .{} } });
        _ = try f.addRet(gpa, bb_m, &.{ld});

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        _ = try licm.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);
        try testing.expectEqual(@as(usize, 0), f.blockConst(bb_m).params.items.len);
    }
    {
        var f = Func.init("unreach_pred_unroll_guard", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i8);
        const bb0 = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_latch = try f.addBlock(gpa);
        const bb_false = try f.addBlock(gpa);
        const bb_true = try f.addBlock(gpa);
        const bb_dead = try f.addBlock(gpa);

        const inp = try f.addBlockParam(gpa, bb0, .ptr);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const c3 = try f.addIconst(gpa, bb0, .i64, 3);
        const kz = try f.addIconst(gpa, bb0, .i8, 0);
        _ = try f.addJmp(gpa, bb0, bb_hdr, &.{c0});

        const iv = try f.addBlockParam(gpa, bb_hdr, .i64);
        const p = try f.appendInst(gpa, bb_hdr, .ptr_add, .ptr, .{ .bin = .{ .a = inp, .b = iv } });
        const b = try f.appendInst(gpa, bb_hdr, .load, .i8, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        const ne = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = b, .b = kz } });
        _ = try f.addBrIf(gpa, bb_hdr, ne, bb_false, &.{}, bb_latch, &.{});
        const one = try f.addIconst(gpa, bb_latch, .i64, 1);
        const iv_n = try f.appendInst(gpa, bb_latch, .add, .i64, .{ .bin = .{ .a = iv, .b = one } });
        const more = try f.appendInst(gpa, bb_latch, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = iv_n, .b = c3 } });
        _ = try f.addBrIf(gpa, bb_latch, more, bb_hdr, &.{iv_n}, bb_true, &.{});
        // Unreachable block passing 1 arg to `bb_hdr`!
        _ = try f.addJmp(gpa, bb_dead, bb_hdr, &.{c0});

        const rf = try f.addIconst(gpa, bb_false, .i8, 0);
        _ = try f.addRet(gpa, bb_false, &.{rf});
        const rt = try f.addIconst(gpa, bb_true, .i8, 1);
        _ = try f.addRet(gpa, bb_true, &.{rt});

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const unrolled = try licm.unrollCountedLoops(gpa, &f, &cfg);
        try testing.expectEqual(@as(u32, 0), unrolled);
        try verify_mod.verify(gpa, &f);
    }

    // 4. Bonus GVN fold: `select(icmp_ne(x, 0), x, 0) -> x` and `select(icmp_eq(x, 0), 0, x) -> x`.
    {
        var f = Func.init("gvn_select_zero_identity", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, .i64);
        const z = try f.addIconst(gpa, bb0, .i64, 0);
        const ne = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = x, .b = z } });
        const s1 = try f.appendInst(gpa, bb0, .select, .i64, .{ .select = .{ .cond = ne, .t = x, .f = z } });
        const eq = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = z, .b = s1 } });
        const s2 = try f.appendInst(gpa, bb0, .select, .i64, .{ .select = .{ .cond = eq, .t = z, .f = s1 } });
        _ = try f.addRet(gpa, bb0, &.{s2});

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        _ = try gvn.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);

        const ret_id = f.blockConst(bb0).terminator().?;
        const ret_val = f.extraInsts(f.instConst(ret_id).data.ret.vals)[0];
        try testing.expectEqual(x, ret_val);
    }
}

test "Wave H1: eliminateDeadSameLocLoads, sinkColdLoads, and strengthReduceMulIvs" {
    const gpa = testing.allocator;

    // 1a. Dead load post-dominated by same-address store in same block (with pure op in between) -> deleted.
    {
        var f = Func.init("h1_dead_load_postdom_store", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const dead_ld = try f.appendInst(gpa, bb0, .load, .i8, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        const c1 = try f.addIconst(gpa, bb0, .i8, 1);
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p, .val = c1, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        _ = try f.addRet(gpa, bb0, &.{});

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const removed = try licm.eliminateDeadSameLocLoads(gpa, &f, &cfg);
        try testing.expectEqual(@as(u32, 1), removed);
        try testing.expectEqual(ir.BlockId.none, f.instConst(dead_ld).block);
        try verify_mod.verify(gpa, &f);
    }

    // 1b. Dead load dominated by earlier non-volatile load of exact same loc (no intervening call) -> deleted.
    {
        var f = Func.init("h1_dead_load_dom", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i8);
        const bb0 = try f.addBlock(gpa);
        const bb1 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const ld0 = try f.appendInst(gpa, bb0, .load, .i8, .{ .load = .{ .ptr = p, .off = 4, .flags = ir.MemFlags.fromAlign(1) } });
        _ = try f.addJmp(gpa, bb0, bb1, &.{});
        const dead_ld = try f.appendInst(gpa, bb1, .load, .i8, .{ .load = .{ .ptr = p, .off = 4, .flags = ir.MemFlags.fromAlign(1) } });
        _ = try f.addRet(gpa, bb1, &.{ld0});

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const removed = try licm.eliminateDeadSameLocLoads(gpa, &f, &cfg);
        try testing.expectEqual(@as(u32, 1), removed);
        try testing.expectEqual(ir.BlockId.none, f.instConst(dead_ld).block);
        try verify_mod.verify(gpa, &f);
    }

    // 1c. Negative: volatile load, atomic load, narrower store, and call-between MUST NOT be deleted.
    {
        var f = Func.init("h1_dead_load_neg", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const q = try f.addBlockParam(gpa, bb0, .ptr);
        const r = try f.addBlockParam(gpa, bb0, .ptr);
        const s = try f.addBlockParam(gpa, bb0, .ptr);
        // Volatile load before same-loc store.
        _ = try f.appendInst(gpa, bb0, .load, .i8, .{ .load = .{ .ptr = p, .off = 0, .flags = .{ .is_volatile = true } } });
        const c1 = try f.addIconst(gpa, bb0, .i8, 1);
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p, .val = c1, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        // Atomic load before same-loc store.
        _ = try f.appendInst(gpa, bb0, .load, .i8, .{ .load = .{ .ptr = q, .off = 0, .flags = .{ .is_atomic = true } } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = q, .val = c1, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        // Wider dead load before narrower store (must NOT delete!).
        _ = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = r, .off = 0, .flags = ir.MemFlags.fromAlign(8) } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = r, .val = c1, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        // Dead load with intervening call before same-loc store (could observe/munmap).
        _ = try f.appendInst(gpa, bb0, .load, .i8, .{ .load = .{ .ptr = s, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        _ = try f.addCall(gpa, bb0, .void, .nav, 42, 0, &.{s});
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = s, .val = c1, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        _ = try f.addRet(gpa, bb0, &.{});

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const removed = try licm.eliminateDeadSameLocLoads(gpa, &f, &cfg);
        try testing.expectEqual(@as(u32, 0), removed);
        try verify_mod.verify(gpa, &f);
    }

    // 1d. Negative: dominating load across a call (could munmap) MUST NOT delete dead load in child block.
    {
        var f = Func.init("h1_dead_load_dom_call_neg", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const bb1 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        _ = try f.appendInst(gpa, bb0, .load, .i8, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        _ = try f.addCall(gpa, bb0, .void, .nav, 99, 0, &.{p});
        _ = try f.addJmp(gpa, bb0, bb1, &.{});
        _ = try f.appendInst(gpa, bb1, .load, .i8, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        _ = try f.addRet(gpa, bb1, &.{});

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const removed = try licm.eliminateDeadSameLocLoads(gpa, &f, &cfg);
        try testing.expectEqual(@as(u32, 0), removed);
        try verify_mod.verify(gpa, &f);
    }

    // 2a. sinkColdLoads: sinks non-volatile loads used only inside a single-pred cold successor.
    {
        var f = Func.init("h1_sink_cold_loads", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const bb_cold = try f.addBlock(gpa);
        const bb_cold2 = try f.addBlock(gpa);
        const bb_hot = try f.addBlock(gpa);
        const map = try f.addBlockParam(gpa, bb0, .ptr);
        const c16 = try f.addIconst(gpa, bb0, .i64, 16);
        const alloc_p = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = map, .b = c16 } });
        const ld_ptr = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = alloc_p, .off = 0, .flags = ir.MemFlags.fromAlign(8) } });
        const ld_ctx = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = alloc_p, .off = 8, .flags = ir.MemFlags.fromAlign(8) } });
        const avail = try f.appendInst(gpa, bb0, .load, .i32, .{ .load = .{ .ptr = map, .off = 12, .flags = ir.MemFlags.fromAlign(4) } });
        const one32 = try f.addIconst(gpa, bb0, .i32, 1);
        const need_grow = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = avail, .b = one32 } });
        _ = try f.addBrIf(gpa, bb0, need_grow, bb_cold, &.{}, bb_hot, &.{});

        _ = try f.addJmp(gpa, bb_cold, bb_cold2, &.{});
        const sum = try f.appendInst(gpa, bb_cold2, .add, .i64, .{ .bin = .{ .a = ld_ptr, .b = ld_ctx } });
        _ = try f.addRet(gpa, bb_cold2, &.{sum});

        const z = try f.addIconst(gpa, bb_hot, .i64, 0);
        _ = try f.addRet(gpa, bb_hot, &.{z});

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const sunk = try licm.sinkColdLoads(gpa, &f, &cfg);
        try testing.expect(sunk >= 2);
        try testing.expectEqual(bb_cold, f.instConst(ld_ptr).block);
        try testing.expectEqual(bb_cold, f.instConst(ld_ctx).block);
        try testing.expectEqual(bb0, f.instConst(avail).block);
        try verify_mod.verify(gpa, &f);
    }

    // 2b. Negative: volatile load, load before store/call, and multi-pred successor MUST NOT be sunk.
    {
        var f = Func.init("h1_sink_cold_loads_neg", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const bb_s = try f.addBlock(gpa);
        const bb_h = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const c = try f.addBlockParam(gpa, bb0, .i1);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const ld_vol = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = p, .off = 0, .flags = .{ .is_volatile = true } } });
        const ld_before_st = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = p, .off = 8, .flags = ir.MemFlags.fromAlign(8) } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p, .val = c0, .off = 8, .flags = ir.MemFlags.fromAlign(8) } });
        _ = try f.addBrIf(gpa, bb0, c, bb_s, &.{}, bb_h, &.{});
        const sum_s = try f.appendInst(gpa, bb_s, .add, .i64, .{ .bin = .{ .a = ld_vol, .b = ld_before_st } });
        _ = try f.addRet(gpa, bb_s, &.{sum_s});
        _ = try f.addRet(gpa, bb_h, &.{c0});

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const sunk = try licm.sinkColdLoads(gpa, &f, &cfg);
        try testing.expectEqual(@as(u32, 0), sunk);
        try testing.expectEqual(bb0, f.instConst(ld_vol).block);
        try testing.expectEqual(bb0, f.instConst(ld_before_st).block);
        try verify_mod.verify(gpa, &f);
    }

    // 2c. Negative: multi-predecessor successor MUST NOT receive sunk loads; and deeper loop MUST NOT receive sunk loads.
    {
        var f = Func.init("h1_sink_cold_loads_multipred_neg", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const bb1 = try f.addBlock(gpa);
        const bb_join = try f.addBlock(gpa);
        const bb_h = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const c1 = try f.addBlockParam(gpa, bb0, .i1);
        const c2 = try f.addBlockParam(gpa, bb0, .i1);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const ld = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(8) } });
        _ = try f.addBrIf(gpa, bb0, c1, bb1, &.{}, bb_join, &.{});
        _ = try f.addBrIf(gpa, bb1, c2, bb_join, &.{}, bb_h, &.{});
        _ = try f.addRet(gpa, bb_join, &.{ld});
        _ = try f.addRet(gpa, bb_h, &.{c0});

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const sunk = try licm.sinkColdLoads(gpa, &f, &cfg);
        try testing.expectEqual(@as(u32, 0), sunk);
        try testing.expectEqual(bb0, f.instConst(ld).block);
        try verify_mod.verify(gpa, &f);
    }

    // 3a. strengthReduceMulIvs: replaces mul(iv, const) on multi-use iv (wrapping arithmetic, including inside outer loop with inner loop).
    {
        var f = Func.init("h1_ivsr_mul_wrap", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_inner = try f.addBlock(gpa);
        const bb_latch = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);
        const n = try f.addBlockParam(gpa, bb0, .i64);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        const c_hash = try f.addIconst(gpa, bb0, .i64, 2654435761);
        const c_13 = try f.addIconst(gpa, bb0, .i64, 13);
        _ = try f.addJmp(gpa, bb0, bb_hdr, &.{ c0, c0 });

        const iv = try f.addBlockParam(gpa, bb_hdr, .i64);
        const acc = try f.addBlockParam(gpa, bb_hdr, .i64);
        const m1 = try f.appendInst(gpa, bb_hdr, .mul, .i64, .{ .bin = .{ .a = iv, .b = c_hash } });
        _ = try f.addJmp(gpa, bb_hdr, bb_inner, &.{c0});

        const j = try f.addBlockParam(gpa, bb_inner, .i64);
        const j1 = try f.appendInst(gpa, bb_inner, .add, .i64, .{ .bin = .{ .a = j, .b = c1 } });
        const jcmp = try f.appendInst(gpa, bb_inner, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = j1, .b = c_13 } });
        _ = try f.addBrIf(gpa, bb_inner, jcmp, bb_inner, &.{j1}, bb_latch, &.{});

        const m2 = try f.appendInst(gpa, bb_latch, .mul, .i64, .{ .bin = .{ .a = iv, .b = c_13 } });
        const mix = try f.appendInst(gpa, bb_latch, .add, .i64, .{ .bin = .{ .a = m1, .b = m2 } });
        const acc_n = try f.appendInst(gpa, bb_latch, .add, .i64, .{ .bin = .{ .a = acc, .b = mix } });
        const iv_n = try f.appendInst(gpa, bb_latch, .add, .i64, .{ .bin = .{ .a = iv, .b = c1 } });
        const more = try f.appendInst(gpa, bb_latch, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = iv_n, .b = n } });
        _ = try f.addBrIf(gpa, bb_latch, more, bb_hdr, &.{ iv_n, acc_n }, bb_exit, &.{});

        _ = try f.addRet(gpa, bb_exit, &.{acc_n});

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const reduced = try licm.strengthReduceMulIvs(gpa, &f, &cfg);
        try testing.expectEqual(@as(u32, 2), reduced);
        try verify_mod.verify(gpa, &f);

        // Verify zero `mul` ops remain in the loop!
        for (f.blocks.items) |*blk| {
            for (blk.insts.items) |iid| {
                try testing.expect(f.instConst(iid).op != .mul);
            }
        }
        // Verify exact wrapping equivalence for large N (including step=2 check in eval)!
        const out = eval_mod.evalSsaFunc(&f, &.{7});
        var expected: u64 = 0;
        for (0..7) |i| {
            expected +%= (i *% 2654435761) +% (i *% 13);
        }
        try testing.expectEqual(eval_mod.EvalResult{ .ok = expected }, out);
    }

    // 3b. Negative: loop with 2 backedges with conflicting iv_next MUST NOT be strength-reduced.
    {
        var f = Func.init("h1_ivsr_multi_backedge_neg", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_l1 = try f.addBlock(gpa);
        const bb_l2 = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        const c2 = try f.addIconst(gpa, bb0, .i64, 2);
        const c13 = try f.addIconst(gpa, bb0, .i64, 13);
        const cond = try f.addBlockParam(gpa, bb0, .i1);
        _ = try f.addJmp(gpa, bb0, bb_hdr, &.{c0});

        const iv = try f.addBlockParam(gpa, bb_hdr, .i64);
        const m = try f.appendInst(gpa, bb_hdr, .mul, .i64, .{ .bin = .{ .a = iv, .b = c13 } });
        _ = try f.addBrIf(gpa, bb_hdr, cond, bb_l1, &.{}, bb_l2, &.{});
        const iv1 = try f.appendInst(gpa, bb_l1, .add, .i64, .{ .bin = .{ .a = iv, .b = c1 } });
        _ = try f.addBrIf(gpa, bb_l1, cond, bb_hdr, &.{iv1}, bb_exit, &.{});
        const iv2 = try f.appendInst(gpa, bb_l2, .add, .i64, .{ .bin = .{ .a = iv, .b = c2 } });
        _ = try f.addBrIf(gpa, bb_l2, cond, bb_hdr, &.{iv2}, bb_exit, &.{});
        _ = try f.addRet(gpa, bb_exit, &.{m});

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const reduced = try licm.strengthReduceMulIvs(gpa, &f, &cfg);
        try testing.expectEqual(@as(u32, 0), reduced);
        try verify_mod.verify(gpa, &f);
    }

    // 3c. Negative: loop containing a call MUST NOT get extra IVSR params (avoids spilling loop counter).
    {
        var f = Func.init("h1_ivsr_call_neg", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);
        const n = try f.addBlockParam(gpa, bb0, .i64);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        const c13 = try f.addIconst(gpa, bb0, .i64, 13);
        _ = try f.addJmp(gpa, bb0, bb_hdr, &.{ c0, c0 });

        const iv = try f.addBlockParam(gpa, bb_hdr, .i64);
        const acc = try f.addBlockParam(gpa, bb_hdr, .i64);
        const m = try f.appendInst(gpa, bb_hdr, .mul, .i64, .{ .bin = .{ .a = iv, .b = c13 } });
        const r = try f.addCall(gpa, bb_hdr, .i64, .nav, 77, 0, &.{m});
        const acc_n = try f.appendInst(gpa, bb_hdr, .add, .i64, .{ .bin = .{ .a = acc, .b = r } });
        const iv_n = try f.appendInst(gpa, bb_hdr, .add, .i64, .{ .bin = .{ .a = iv, .b = c1 } });
        const more = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = iv_n, .b = n } });
        _ = try f.addBrIf(gpa, bb_hdr, more, bb_hdr, &.{ iv_n, acc_n }, bb_exit, &.{});
        _ = try f.addRet(gpa, bb_exit, &.{acc_n});

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const reduced = try licm.strengthReduceMulIvs(gpa, &f, &cfg);
        try testing.expectEqual(@as(u32, 0), reduced);
        try verify_mod.verify(gpa, &f);
    }

    // 4. Neon R1 #2 (CRITICAL): Pass B domtree DFS MUST NOT leak post-barrier accesses from a
    //    child block (`bb1`: call + load [q]) into its sibling (`bb2`: dead load [q] + dead load [a]).
    {
        var f = Func.init("h1_neon_r1_passb_sibling_leak", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i8);
        const bb0 = try f.addBlock(gpa);
        const bb1 = try f.addBlock(gpa);
        const bb2 = try f.addBlock(gpa);
        const a = try f.addBlockParam(gpa, bb0, .ptr);
        const q = try f.addBlockParam(gpa, bb0, .ptr);
        const c = try f.addBlockParam(gpa, bb0, .i1);
        const ld_a0 = try f.appendInst(gpa, bb0, .load, .i8, .{ .load = .{ .ptr = a, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        _ = try f.addBrIf(gpa, bb0, c, bb2, &.{}, bb1, &.{});

        _ = try f.addCall(gpa, bb1, .void, .nav, 55, 0, &.{q});
        _ = try f.appendInst(gpa, bb1, .load, .i8, .{ .load = .{ .ptr = q, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        _ = try f.addRet(gpa, bb1, &.{ld_a0});

        const dead_q = try f.appendInst(gpa, bb2, .load, .i8, .{ .load = .{ .ptr = q, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        const dead_a = try f.appendInst(gpa, bb2, .load, .i8, .{ .load = .{ .ptr = a, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        _ = try f.addRet(gpa, bb2, &.{ld_a0});

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        try testing.expectEqual(bb1, cfg.domChildren(bb0)[0]);
        const removed = try licm.eliminateDeadSameLocLoads(gpa, &f, &cfg);
        try testing.expectEqual(@as(u32, 1), removed);
        try testing.expectEqual(bb2, f.instConst(dead_q).block);
        try testing.expectEqual(ir.BlockId.none, f.instConst(dead_a).block);
        try verify_mod.verify(gpa, &f);
    }

    // 5. Neon R1 #4 (MEDIUM): Pass A intervening store to a different address breaks trap-before-store
    //    ordering: `dead_load [p]; store [q], 42; store [p], 1` MUST preserve `dead_load [p]`.
    {
        var f = Func.init("h1_neon_r1_passa_diff_store", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const q = try f.addBlockParam(gpa, bb0, .ptr);
        const dead_p = try f.appendInst(gpa, bb0, .load, .i8, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        const c42 = try f.addIconst(gpa, bb0, .i8, 42);
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = q, .val = c42, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        const c1 = try f.addIconst(gpa, bb0, .i8, 1);
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p, .val = c1, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        _ = try f.addRet(gpa, bb0, &.{});

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const removed = try licm.eliminateDeadSameLocLoads(gpa, &f, &cfg);
        try testing.expectEqual(@as(u32, 0), removed);
        try testing.expectEqual(bb0, f.instConst(dead_p).block);
        try verify_mod.verify(gpa, &f);
    }

    // 6. Neon R1 #5 (MEDIUM) & #7 (LOW): `strengthReduceMulIvs` places `c_step_sr` in preheader
    //    (not latch) AND rewrites ALL duplicate `mul(iv, cand.mul_c)` in sibling blocks of the loop.
    {
        var f = Func.init("h1_neon_r1_ivsr_preheader_and_dups", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_a = try f.addBlock(gpa);
        const bb_b = try f.addBlock(gpa);
        const bb_latch = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);
        const n = try f.addBlockParam(gpa, bb0, .i64);
        const cond = try f.addBlockParam(gpa, bb0, .i1);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        const c_hash = try f.addIconst(gpa, bb0, .i64, 2654435761);
        _ = try f.addJmp(gpa, bb0, bb_hdr, &.{ c0, c0 });

        const iv = try f.addBlockParam(gpa, bb_hdr, .i64);
        const acc = try f.addBlockParam(gpa, bb_hdr, .i64);
        _ = try f.addBrIf(gpa, bb_hdr, cond, bb_a, &.{}, bb_b, &.{});

        const m_a = try f.appendInst(gpa, bb_a, .mul, .i64, .{ .bin = .{ .a = iv, .b = c_hash } });
        _ = try f.addJmp(gpa, bb_a, bb_latch, &.{m_a});

        const m_b = try f.appendInst(gpa, bb_b, .mul, .i64, .{ .bin = .{ .a = iv, .b = c_hash } });
        _ = try f.addJmp(gpa, bb_b, bb_latch, &.{m_b});

        const val = try f.addBlockParam(gpa, bb_latch, .i64);
        const acc_n = try f.appendInst(gpa, bb_latch, .add, .i64, .{ .bin = .{ .a = acc, .b = val } });
        const iv_n = try f.appendInst(gpa, bb_latch, .add, .i64, .{ .bin = .{ .a = iv, .b = c1 } });
        const more = try f.appendInst(gpa, bb_latch, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = iv_n, .b = n } });
        _ = try f.addBrIf(gpa, bb_latch, more, bb_hdr, &.{ iv_n, acc_n }, bb_exit, &.{});
        _ = try f.addRet(gpa, bb_exit, &.{acc_n});

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const reduced = try licm.strengthReduceMulIvs(gpa, &f, &cfg);
        try testing.expectEqual(@as(u32, 1), reduced);
        try verify_mod.verify(gpa, &f);

        // Both duplicate `mul(iv, 2654435761)` ops in sibling blocks MUST be eliminated!
        for (f.blocks.items) |*blk| {
            for (blk.insts.items) |iid| {
                try testing.expect(f.instConst(iid).op != .mul);
            }
        }
        // `c_step_sr` (iconst 2654435761) must reside in `bb0` (preheader), NOT `bb_latch`!
        for (f.blockConst(bb_latch).insts.items) |iid| {
            const inst = f.instConst(iid);
            if (inst.op == .add and inst.data.bin.a != iv and inst.data.bin.b != iv and inst.data.bin.a != acc and inst.data.bin.b != acc) {
                const step_c_id = if (f.instConst(inst.data.bin.b).op == .iconst) inst.data.bin.b else inst.data.bin.a;
                try testing.expectEqual(bb0, f.instConst(step_c_id).block);
                try testing.expectEqual(@as(u64, 2654435761), f.instConst(step_c_id).data.imm64);
            }
        }
        // Verify exact result via eval!
        const out = eval_mod.evalSsaFunc(&f, &.{ 5, 1 });
        var expected: u64 = 0;
        for (0..5) |i| expected +%= i *% 2654435761;
        try testing.expectEqual(eval_mod.EvalResult{ .ok = expected }, out);
    }
}

test "Wave H1 Neon R2: Pass B snapshots only parent_mark before barrier in child" {
    const gpa = testing.allocator;

    // 1. `parent_mark > 0`: `bb0` loads `[a]`, `bb1` does `load [q]; call();`, `bb2` has
    //    dead `load [q]` + dead `load [a]`. Only `bb2`'s `load [a]` may be deleted!
    {
        var f = Func.init("h1_neon_r2_parent_mark_pos", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i8);
        const bb0 = try f.addBlock(gpa);
        const bb1 = try f.addBlock(gpa);
        const bb2 = try f.addBlock(gpa);
        const a = try f.addBlockParam(gpa, bb0, .ptr);
        const q = try f.addBlockParam(gpa, bb0, .ptr);
        const c = try f.addBlockParam(gpa, bb0, .i1);
        const ld_a0 = try f.appendInst(gpa, bb0, .load, .i8, .{ .load = .{ .ptr = a, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        _ = try f.addBrIf(gpa, bb0, c, bb2, &.{}, bb1, &.{});

        _ = try f.appendInst(gpa, bb1, .load, .i8, .{ .load = .{ .ptr = q, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        _ = try f.addCall(gpa, bb1, .void, .nav, 66, 0, &.{q});
        _ = try f.addRet(gpa, bb1, &.{ld_a0});

        const dead_q = try f.appendInst(gpa, bb2, .load, .i8, .{ .load = .{ .ptr = q, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        const dead_a = try f.appendInst(gpa, bb2, .load, .i8, .{ .load = .{ .ptr = a, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        _ = try f.addRet(gpa, bb2, &.{ld_a0});

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        try testing.expectEqual(bb1, cfg.domChildren(bb0)[0]);
        const removed = try licm.eliminateDeadSameLocLoads(gpa, &f, &cfg);
        try testing.expectEqual(@as(u32, 1), removed);
        try testing.expectEqual(bb2, f.instConst(dead_q).block);
        try testing.expectEqual(ir.BlockId.none, f.instConst(dead_a).block);
        try verify_mod.verify(gpa, &f);
    }

    // 2. `parent_mark == 0`: `bb0` has no loads, `bb1` does `load [q]; call();`, `bb2` has
    //    dead `load [q]`. `bb2`'s `load [q]` MUST survive!
    {
        var f = Func.init("h1_neon_r2_parent_mark_zero", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const bb1 = try f.addBlock(gpa);
        const bb2 = try f.addBlock(gpa);
        const q = try f.addBlockParam(gpa, bb0, .ptr);
        const c = try f.addBlockParam(gpa, bb0, .i1);
        _ = try f.addBrIf(gpa, bb0, c, bb2, &.{}, bb1, &.{});

        _ = try f.appendInst(gpa, bb1, .load, .i8, .{ .load = .{ .ptr = q, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        _ = try f.addCall(gpa, bb1, .void, .nav, 67, 0, &.{q});
        _ = try f.addRet(gpa, bb1, &.{});

        const dead_q = try f.appendInst(gpa, bb2, .load, .i8, .{ .load = .{ .ptr = q, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        _ = try f.addRet(gpa, bb2, &.{});

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        try testing.expectEqual(bb1, cfg.domChildren(bb0)[0]);
        const removed = try licm.eliminateDeadSameLocLoads(gpa, &f, &cfg);
        try testing.expectEqual(@as(u32, 0), removed);
        try testing.expectEqual(bb2, f.instConst(dead_q).block);
        try verify_mod.verify(gpa, &f);
    }
}

test "Wave H2-1: algebraic select folding on ptr, non-zero constants, and chained conds" {
    const gpa = testing.allocator;
    const t64: ir.TargetConfig = .{ .ptr_bits = 64, .endian = .little };

    // 1. `select(icmp_ne(p, null), p, null) -> p` on `.ptr`!
    {
        var f = Func.init("h2_select_ptr_ne_null", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .ptr);
        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const null_p = try f.appendInst(gpa, bb0, .int_to_ptr, .ptr, .{ .un = .{ .a = c0 } });
        const cond = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = p, .b = null_p } });
        const sel = try f.appendInst(gpa, bb0, .select, .ptr, .{ .select = .{ .cond = cond, .t = p, .f = null_p } });
        _ = try f.addRet(gpa, bb0, &.{sel});

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        _ = try gvn.run(gpa, &f, &cfg);
        const ret_inst = f.instConst(f.blockConst(bb0).insts.items[f.blockConst(bb0).insts.items.len - 1]);
        try testing.expectEqual(p, f.extraInsts(ret_inst.data.ret.vals)[0]);
        try verify_mod.verify(gpa, &f);
    }

    // 2. `select(icmp_eq(p, null), null, p) -> p` on `.ptr` (symmetric operand order)!
    {
        var f = Func.init("h2_select_ptr_eq_null", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .ptr);
        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const null_p = try f.appendInst(gpa, bb0, .int_to_ptr, .ptr, .{ .un = .{ .a = c0 } });
        const cond = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = null_p, .b = p } });
        const sel = try f.appendInst(gpa, bb0, .select, .ptr, .{ .select = .{ .cond = cond, .t = null_p, .f = p } });
        _ = try f.addRet(gpa, bb0, &.{sel});

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        _ = try gvn.run(gpa, &f, &cfg);
        const ret_inst = f.instConst(f.blockConst(bb0).insts.items[f.blockConst(bb0).insts.items.len - 1]);
        try testing.expectEqual(p, f.extraInsts(ret_inst.data.ret.vals)[0]);
        try verify_mod.verify(gpa, &f);
    }

    // 3. `select(icmp_ne(x, 7), x, 7) -> x` and `select(icmp_eq(x, 7), 7, x) -> x` for non-zero constant!
    {
        var f = Func.init("h2_select_nonzero_const", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, .i64);
        const c7 = try f.addIconst(gpa, bb0, .i64, 7);
        const cond = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = x, .b = c7 } });
        const sel = try f.appendInst(gpa, bb0, .select, .i64, .{ .select = .{ .cond = cond, .t = x, .f = c7 } });
        _ = try f.addRet(gpa, bb0, &.{sel});

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        _ = try gvn.run(gpa, &f, &cfg);
        const ret_inst = f.instConst(f.blockConst(bb0).insts.items[f.blockConst(bb0).insts.items.len - 1]);
        try testing.expectEqual(x, f.extraInsts(ret_inst.data.ret.vals)[0]);
        try verify_mod.verify(gpa, &f);
    }

    // 4. `select(icmp_ne(ptr_to_int(p), 0), p, int_to_ptr(0)) -> p` (optional pointer unwrap via ptr_to_int)!
    {
        var f = Func.init("h2_select_ptr_to_int_ne_zero", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .ptr);
        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const pi = try f.appendInst(gpa, bb0, .ptr_to_int, .i64, .{ .un = .{ .a = p } });
        const null_p = try f.appendInst(gpa, bb0, .int_to_ptr, .ptr, .{ .un = .{ .a = c0 } });
        const cond = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = pi, .b = c0 } });
        const sel = try f.appendInst(gpa, bb0, .select, .ptr, .{ .select = .{ .cond = cond, .t = p, .f = null_p } });
        _ = try f.addRet(gpa, bb0, &.{sel});

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        _ = try gvn.run(gpa, &f, &cfg);
        const ret_inst = f.instConst(f.blockConst(bb0).insts.items[f.blockConst(bb0).insts.items.len - 1]);
        try testing.expectEqual(p, f.extraInsts(ret_inst.data.ret.vals)[0]);
        try verify_mod.verify(gpa, &f);
    }

    // 5. Chained `select(c, select(c, a, b), d) -> select(c, a, d)`!
    {
        var f = Func.init("h2_select_chain", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const c = try f.addBlockParam(gpa, bb0, .i1);
        const a = try f.addBlockParam(gpa, bb0, .i64);
        const b = try f.addBlockParam(gpa, bb0, .i64);
        const d = try f.addBlockParam(gpa, bb0, .i64);
        const inner = try f.appendInst(gpa, bb0, .select, .i64, .{ .select = .{ .cond = c, .t = a, .f = b } });
        const outer = try f.appendInst(gpa, bb0, .select, .i64, .{ .select = .{ .cond = c, .t = inner, .f = d } });
        _ = try f.addRet(gpa, bb0, &.{outer});

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        _ = try gvn.run(gpa, &f, &cfg);
        try testing.expectEqual(a, f.instConst(outer).data.select.t);
        try testing.expectEqual(d, f.instConst(outer).data.select.f);
        try verify_mod.verify(gpa, &f);
    }

    // 6. NEGATIVE soundness tests: `select(icmp_ne(x, 7), y, 7)` (y != x) and
    //    `select(icmp_ne(x, 7), x, 8)` (c1 != c2) MUST NOT fold!
    {
        var f = Func.init("h2_select_neg_soundness", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, .i64);
        const y = try f.addBlockParam(gpa, bb0, .i64);
        const c7 = try f.addIconst(gpa, bb0, .i64, 7);
        const c8 = try f.addIconst(gpa, bb0, .i64, 8);
        const cond = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = x, .b = c7 } });
        const s1 = try f.appendInst(gpa, bb0, .select, .i64, .{ .select = .{ .cond = cond, .t = y, .f = c7 } });
        const s2 = try f.appendInst(gpa, bb0, .select, .i64, .{ .select = .{ .cond = cond, .t = x, .f = c8 } });
        _ = try f.addRet(gpa, bb0, &.{ s1, s2 });

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        _ = try gvn.run(gpa, &f, &cfg);
        const ret_inst = f.instConst(f.blockConst(bb0).insts.items[f.blockConst(bb0).insts.items.len - 1]);
        const rvs = f.extraInsts(ret_inst.data.ret.vals);
        try testing.expectEqual(s1, rvs[0]);
        try testing.expectEqual(s2, rvs[1]);
        try verify_mod.verify(gpa, &f);
    }
}

test "Wave H2-3: frame_layout uses 16B stack alignment for .auto under AVX unless call_stack_align > 16" {
    const gpa = testing.allocator;
    var f = Func.init("h2_auto_16b", .{ .ptr_bits = 64, .endian = .little });
    defer f.deinit(gpa);

    var l_auto = try frame_layout.compute(gpa, &f, .{
        .outgoing_calls = .includes_auto,
        .has_avx = true,
        .omit_frame_pointer = true,
    });
    defer l_auto.deinit(gpa);
    try testing.expectEqual(@as(u32, 16), l_auto.stack_align);
    try testing.expect(!l_auto.needs_dynamic_align);
    try testing.expect(!l_auto.has_frame);

    // Explicit >16B outgoing call stack arg alignment MUST still trigger dynamic 32B alignment!
    f.call_stack_align = 32;
    var l_32 = try frame_layout.compute(gpa, &f, .{
        .outgoing_calls = .includes_auto,
        .has_avx = true,
        .omit_frame_pointer = true,
    });
    defer l_32.deinit(gpa);
    try testing.expectEqual(@as(u32, 32), l_32.stack_align);
    try testing.expect(l_32.needs_dynamic_align);
    try testing.expect(l_32.has_frame);
}

test "Wave H3a-1: frame_layout.canOmitFramePointer gates rbp allocation soundly" {
    const gpa = testing.allocator;
    const t64: TargetConfig = .{ .ptr_bits = 64, .endian = .little };

    // Normal function: allowed only when omit_frame_pointer == true and !needs_stack_probe.
    {
        var f = Func.init("h3a_can_omit_ok", t64);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        _ = try f.addRet(gpa, bb0, &.{});
        try testing.expect(frame_layout.canOmitFramePointer(&f, true, false));
        try testing.expect(!frame_layout.canOmitFramePointer(&f, false, false));
        try testing.expect(!frame_layout.canOmitFramePointer(&f, true, true));

        // Dynamic stack alignment (`call_stack_align > 16`) MUST forbid omitting FP.
        f.call_stack_align = 32;
        try testing.expect(!frame_layout.canOmitFramePointer(&f, true, false));
    }

    // Function containing `br_table`: MUST forbid pre-RA rbp allocation (transient push risk).
    {
        var f = Func.init("h3a_can_omit_br_table", t64);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const bb1 = try f.addBlock(gpa);
        const bb2 = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, .i32);
        const tbl = try f.addBrTable(gpa, bb0, x, bb1, &.{}, &.{.{ .lo = 0, .hi = 0, .target = bb2, .args = &.{} }});
        _ = tbl;
        _ = try f.addRet(gpa, bb1, &.{});
        _ = try f.addRet(gpa, bb2, &.{});
        try testing.expect(!frame_layout.canOmitFramePointer(&f, true, false));
    }

    // Function containing `ret_addr`: MUST forbid pre-RA rbp allocation.
    {
        var f = Func.init("h3a_can_omit_ret_addr", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .ptr);
        const bb0 = try f.addBlock(gpa);
        const ra = try f.appendInst(gpa, bb0, .ret_addr, .ptr, .{ .none = {} });
        _ = try f.addRet(gpa, bb0, &.{ra});
        try testing.expect(!frame_layout.canOmitFramePointer(&f, true, false));
    }
}

test "Wave H3a-2: regalloc multi-hint forwarding and neighbor-hint avoidance eliminate palloc-style domino shuffle" {
    const gpa = testing.allocator;
    // Synthetic SysV-like x86_64 target descriptor (indices matching `arch/x86_64/target.zig`):
    //   rax=0, rdx=1, rbx=2, rcx=3, rsi=4, rdi=5, r8=6, r9=7, r10=8(scratch), r11=9, r14=10, r15=11, r12=12, r13=13
    const rax = mach.PhysReg.fromIndex(0);
    const rdx = mach.PhysReg.fromIndex(1);
    const rsi = mach.PhysReg.fromIndex(4);
    const rdi = mach.PhysReg.fromIndex(5);
    const desc: mach.TargetDesc = .{
        .gp_allocatable = 0b11_1110_1111_1111,
        .fp_allocatable = 0b0111_1111_1111_1111,
        .gp_caller_saved = 0b00_0010_1111_1011,
        .gp_callee_saved = 0b11_1100_0000_0100,
        .fp_caller_saved = 0b0111_1111_1111_1111,
        .fp_callee_saved = 0,
        .scratch_gp = mach.PhysReg.fromIndex(8),
        .scratch_fp = mach.PhysReg.fromIndex(15),
    };
    var vf = mach.VFunc.init("h3a_palloc_forward", desc);
    defer vf.deinit(gpa);

    const bb0 = try vf.addBlock(gpa);
    const v_size = try vf.addVReg(gpa, .gp, 8); // entry arg in rdi, forwarded to tail call arg1 in rsi
    const v_ctx = try vf.addVReg(gpa, .gp, 8); // loaded global ctx, tail call arg0 in rdi
    const v_fn = try vf.addVReg(gpa, .gp, 8); // loaded fn_ptr, tail call target in rax
    const v_zero = try vf.addVReg(gpa, .gp, 8); // iconst 0, tail call arg2 in rdx

    // entry_args: v_size fixed def in rdi
    _ = try vf.appendInst(gpa, bb0, 0, &.{.{ .vreg = v_size, .kind = .def, .constraint = .{ .fixed = rdi } }}, .{});
    // load_rip ctx
    _ = try vf.appendInst(gpa, bb0, 1, &.{.{ .vreg = v_ctx, .kind = .def, .constraint = .any }}, .{});
    // load fn_ptr = [ctx + off]
    _ = try vf.appendInst(gpa, bb0, 2, &.{
        .{ .vreg = v_fn, .kind = .def, .constraint = .any },
        .{ .vreg = v_ctx, .kind = .use, .constraint = .any },
    }, .{});
    // iconst 0
    _ = try vf.appendInst(gpa, bb0, 3, &.{.{ .vreg = v_zero, .kind = .def, .constraint = .any }}, .{});
    // tail_call_indirect v_fn(v_ctx, v_size, v_zero)
    const tc_iid = try vf.appendInst(gpa, bb0, 4, &.{
        .{ .vreg = v_fn, .kind = .use, .constraint = .{ .fixed = rax } },
        .{ .vreg = v_ctx, .kind = .use, .constraint = .{ .fixed = rdi } },
        .{ .vreg = v_size, .kind = .use, .constraint = .{ .fixed = rsi } },
        .{ .vreg = v_zero, .kind = .use, .constraint = .{ .fixed = rdx } },
    }, .{ .flags = .{ .is_terminator = true } });

    var alloc = try regalloc.allocate(gpa, &vf);
    defer alloc.deinit(gpa);

    // Zero spills, zero callee-saved pushes, AND every tail-call operand already sits in
    // its exact ABI target register (no domino shuffle before `jmp *%rax`!).
    try testing.expectEqual(@as(usize, 0), alloc.spill_slots.len);
    try testing.expectEqual(@as(u64, 0), alloc.used_callee_saved_gp);
    const tc_ops = vf.insts.items[tc_iid.index()].operands;
    try testing.expectEqual(rax, alloc.operand_regs[tc_ops.start + 0]);
    try testing.expectEqual(rdi, alloc.operand_regs[tc_ops.start + 1]);
    try testing.expectEqual(rsi, alloc.operand_regs[tc_ops.start + 2]);
    try testing.expectEqual(rdx, alloc.operand_regs[tc_ops.start + 3]);
    try testing.expectEqual(@as(usize, 0), alloc.beforeInstEdits(tc_iid).len);
}

test "Wave H3a R1: search_order keeps non_entry_cs ahead of entry_cs when ret hints rax, and use_hint_occ ignores forb-blocked hints" {
    const gpa = testing.allocator;
    // SysV-like x86_64 descriptor (`r10=8` scratch).
    const rax = mach.PhysReg.fromIndex(0);
    const rdx = mach.PhysReg.fromIndex(1);
    const rdi = mach.PhysReg.fromIndex(5);
    const desc: mach.TargetDesc = .{
        .gp_allocatable = 0b11_1110_1111_1111,
        .fp_allocatable = 0b0111_1111_1111_1111,
        .gp_caller_saved = 0b00_0010_1111_1011,
        .gp_callee_saved = 0b11_1100_0000_0100,
        .fp_caller_saved = 0b0111_1111_1111_1111,
        .fp_callee_saved = 0,
        .scratch_gp = mach.PhysReg.fromIndex(8),
        .scratch_fp = mach.PhysReg.fromIndex(15),
    };

    // 1. Entry arg `p` (`rdi`) crosses a call (`entry_arg_gp_mask` includes `rdi`).
    //    Temp `tmp` is short-lived before the call and overlaps `rv` which hints `rax`
    //    (from `ret`). `tmp` MUST pick `rax` (non-entry caller-saved, even though hinted)
    //    before stealing `rdi` (entry-arg caller-saved)!
    {
        var vf = mach.VFunc.init("h3a_r1_non_entry_before_entry", desc);
        defer vf.deinit(gpa);
        const bb0 = try vf.addBlock(gpa);
        const bb_cold = try vf.addBlock(gpa);
        const bb_fast = try vf.addBlock(gpa);
        try vf.addEdge(gpa, bb0, bb_cold, &.{});
        try vf.addEdge(gpa, bb0, bb_fast, &.{});

        const p = try vf.addVReg(gpa, .gp, 8);
        const tmp = try vf.addVReg(gpa, .gp, 8);
        const rv = try vf.addVReg(gpa, .gp, 8);
        // Pin all non-entry caller-saved regs except `rax` (`rdx, rcx, rsi, r8, r9, r11`) so
        // the choice for `tmp` is strictly between `rax` (`hinted_non_entry_cs`) and `rdi`
        // (`clean_entry_cs`)!
        const block_other_non_entry: u64 = (desc.gp_caller_saved & ~(rax.mask() | rdi.mask()));

        _ = try vf.appendInst(gpa, bb0, 0, &.{.{ .vreg = p, .kind = .def, .constraint = .{ .fixed = rdi } }}, .{});
        _ = try vf.appendInst(gpa, bb0, 2, &.{.{ .vreg = rv, .kind = .def, .constraint = .any }}, .{});
        const tmp_def = try vf.appendInst(gpa, bb0, 1, &.{.{ .vreg = tmp, .kind = .def, .constraint = .any }}, .{});
        // Clobber all other non-entry caller-saved regs inside `tmp`'s live range so `tmp`
        // MUST choose strictly between `rax` (`hinted_non_entry_cs`) and `rdi` (`clean_entry_cs`)!
        _ = try vf.appendInst(gpa, bb0, 9, &.{}, .{ .clobbers_gp = block_other_non_entry });
        // Use `tmp` at branch (so `tmp` is live alongside `rv` and `p`, and dies before call).
        _ = try vf.appendInst(gpa, bb0, 3, &.{
            .{ .vreg = tmp, .kind = .use, .constraint = .any },
        }, .{ .flags = .{ .is_terminator = true } });

        // Cold block calls clobbering all caller-saved regs, keeping `p` live across the call.
        _ = try vf.appendInst(gpa, bb_cold, 4, &.{}, .{
            .flags = .{ .is_call = true },
            .clobbers_gp = desc.gp_caller_saved | desc.scratch_gp.mask(),
        });
        _ = try vf.appendInst(gpa, bb_cold, 5, &.{.{ .vreg = p, .kind = .use, .constraint = .any }}, .{ .flags = .{ .is_terminator = true } });

        // Fast block returns `rv` in fixed `rax`.
        _ = try vf.appendInst(gpa, bb_fast, 6, &.{
            .{ .vreg = rv, .kind = .use, .constraint = .{ .fixed = rax } },
        }, .{ .flags = .{ .is_terminator = true } });

        var alloc = try regalloc.allocate(gpa, &vf);
        defer alloc.deinit(gpa);
        const tmp_reg = alloc.operand_regs[vf.insts.items[tmp_def.index()].operands.start];
        // `tmp` MUST pick `rax` (`hinted_non_entry_cs`), NOT `rdi` (`clean_entry_cs` in `entry_arg_gp_mask`)!
        try testing.expectEqual(rax, tmp_reg);
    }

    // 2. `use_hint_occ` must ignore a span whose `forb` already blocks its `use_hint`
    //    (e.g. a call-crossing VReg with a fixed `.use` hint on caller-saved `rdx` cannot
    //    stay in `rdx` across the call, so it must NOT block a neighbor from picking `rdx`).
    {
        var vf = mach.VFunc.init("h3a_r1_forb_blocked_hint", desc);
        defer vf.deinit(gpa);
        const bb0 = try vf.addBlock(gpa);
        const v_cross = try vf.addVReg(gpa, .gp, 8);
        const v_short = try vf.addVReg(gpa, .gp, 8);
        const call_clob = desc.gp_caller_saved | desc.scratch_gp.mask();

        // Keep `v_cross` live across a call, then use in `rdx` (so `v_cross`'s span has `rdx` in `forb`).
        _ = try vf.appendInst(gpa, bb0, 0, &.{.{ .vreg = v_cross, .kind = .def, .constraint = .any }}, .{});
        const short_def = try vf.appendInst(gpa, bb0, 1, &.{.{ .vreg = v_short, .kind = .def, .constraint = .any }}, .{});
        _ = try vf.appendInst(gpa, bb0, 2, &.{.{ .vreg = v_short, .kind = .use, .constraint = .any }}, .{});
        _ = try vf.appendInst(gpa, bb0, 3, &.{}, .{
            .flags = .{ .is_call = true },
            .clobbers_gp = call_clob,
        });
        _ = try vf.appendInst(gpa, bb0, 4, &.{
            .{ .vreg = v_cross, .kind = .use, .constraint = .{ .fixed = rdx } },
        }, .{ .flags = .{ .is_terminator = true } });

        var alloc = try regalloc.allocate(gpa, &vf);
        defer alloc.deinit(gpa);
        // Zero spills, valid allocation (and verify `v_short` gets a caller-saved register cleanly).
        try testing.expectEqual(@as(usize, 0), alloc.spill_slots.len);
        const short_reg = alloc.operand_regs[vf.insts.items[short_def.index()].operands.start];
        try testing.expect((desc.gp_caller_saved & short_reg.mask()) != 0);
    }
}

test "Wave H3a-3a: post-rotation licm hoists invariant pointer load out of while-loop body" {
    const gpa = testing.allocator;
    const t64: TargetConfig = .{ .ptr_bits = 64, .endian = .little };
    var f = Func.init("h3a_post_rot_licm", t64);
    defer f.deinit(gpa);
    try f.addRetType(gpa, .i64);

    // `while (i < n) { sum += owner.arr[i]; i += 1; }`
    // Before loop rotation, `owner.arr` is in `bb_body` (guarded by `i < n`), so initial
    // LICM cannot hoist it into `bb0` (would fault on `n == 0`). After `rotateLoops`, the
    // entry guard sits in `bb0` and the rotated body executes unconditionally inside the
    // loop — so a post-rotation `licm.run` MUST hoist the invariant `owner.arr` load into
    // the rotated preheader!
    const bb0 = try f.addBlock(gpa);
    const bb_hdr = try f.addBlock(gpa);
    const bb_body = try f.addBlock(gpa);
    const bb_exit = try f.addBlock(gpa);

    const owner = try f.addBlockParam(gpa, bb0, .ptr);
    const n = try f.addBlockParam(gpa, bb0, .i64);
    const c0 = try f.addIconst(gpa, bb0, .i64, 0);
    const c1 = try f.addIconst(gpa, bb0, .i64, 1);
    const c3 = try f.addIconst(gpa, bb0, .i64, 3);
    _ = try f.addJmp(gpa, bb0, bb_hdr, &.{ c0, c0 });

    const i_p = try f.addBlockParam(gpa, bb_hdr, .i64);
    const sum_p = try f.addBlockParam(gpa, bb_hdr, .i64);
    const cond = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = i_p, .b = n } });
    _ = try f.addBrIf(gpa, bb_hdr, cond, bb_body, &.{}, bb_exit, &.{});

    const arr_ld = try f.appendInst(gpa, bb_body, .load, .ptr, .{ .load = .{
        .ptr = owner,
        .off = 16,
        .flags = MemFlags.fromAlign(8),
    } });
    const byte_off = try f.appendInst(gpa, bb_body, .shl, .i64, .{ .bin = .{ .a = i_p, .b = c3 } });
    const elem_ptr = try f.appendInst(gpa, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = arr_ld, .b = byte_off } });
    const elem = try f.appendInst(gpa, bb_body, .load, .i64, .{ .load = .{
        .ptr = elem_ptr,
        .off = 0,
        .flags = MemFlags.fromAlign(8),
    } });
    const sum_next = try f.appendInst(gpa, bb_body, .add, .i64, .{ .bin = .{ .a = sum_p, .b = elem } });
    const i_next = try f.appendInst(gpa, bb_body, .add, .i64, .{ .bin = .{ .a = i_p, .b = c1 } });
    _ = try f.addJmp(gpa, bb_body, bb_hdr, &.{ i_next, sum_next });

    _ = try f.addRet(gpa, bb_exit, &.{sum_p});

    var cfg = try Cfg.compute(gpa, &f);
    defer cfg.deinit(gpa);
    // Initial LICM must NOT hoist `arr_ld` (not executed on 0-trip entry).
    _ = try licm.run(gpa, &f, &cfg);
    try testing.expectEqual(bb_body, f.instConst(arr_ld).block);

    // Rotate loop, then re-run LICM!
    const rotated = try licm.rotateLoops(gpa, &f, &cfg);
    try testing.expect(rotated > 0);
    _ = try gvn.run(gpa, &f, &cfg);
    _ = try simplify_cfg.run(gpa, &f);
    {
        const new_cfg = try Cfg.compute(gpa, &f);
        cfg.deinit(gpa);
        cfg = new_cfg;
    }
    const post_rot = try licm.run(gpa, &f, &cfg);
    try testing.expect(post_rot.loads_hoisted > 0 or post_rot.insts_hoisted > 0);
    // Verify the rotated loop body no longer contains any load of `[owner + 16]` (loop depth 0).
    for (f.blocks.items, 0..) |blk, bi| {
        if (cfg.loop_depth[bi] == 0) continue;
        for (blk.insts.items) |iid| {
            const inst = f.instConst(iid);
            if (inst.op == .load and inst.ty == .ptr and inst.data.load.off == 16) {
                try testing.expect(false);
            }
        }
    }
    try verify_mod.verify(gpa, &f);
}

test "Wave H3a-3b: gvn non-negative zext/masked offset range proves disjoint from base field offset" {
    const gpa = testing.allocator;
    const t64: TargetConfig = .{ .ptr_bits = 64, .endian = .little };
    const t32: TargetConfig = .{ .ptr_bits = 32, .endian = .little };

    // 1. Positive (64-bit): `store [base + 16 + zext(idx_u32)*8]` MUST NOT kill `load [base + 0]`.
    {
        var f = Func.init("h3a_gvn_disjoint_zext", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const base = try f.addBlockParam(gpa, bb0, .ptr);
        const idx32 = try f.addBlockParam(gpa, bb0, .i32);
        const val = try f.addBlockParam(gpa, bb0, .i64);

        const ld1 = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{
            .ptr = base,
            .off = 0,
            .flags = MemFlags.fromAlign(8),
        } });
        const c16 = try f.addIconst(gpa, bb0, .i64, 16);
        const c3 = try f.addIconst(gpa, bb0, .i64, 3);
        const idx64 = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = idx32 } });
        const scaled = try f.appendInst(gpa, bb0, .shl, .i64, .{ .bin = .{ .a = idx64, .b = c3 } });
        const arr_base = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = base, .b = c16 } });
        const elem_ptr = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = arr_base, .b = scaled } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{
            .ptr = elem_ptr,
            .val = val,
            .off = 0,
            .flags = MemFlags.fromAlign(8),
        } });
        const ld2 = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{
            .ptr = base,
            .off = 0,
            .flags = MemFlags.fromAlign(8),
        } });
        const sum = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = ld1, .b = ld2 } });
        _ = try f.addRet(gpa, bb0, &.{sum});

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const stats = try gvn.run(gpa, &f, &cfg);
        try testing.expect(stats.gvn_hits >= 1);
        try testing.expectEqual(ld1, f.instConst(sum).data.bin.a);
        try testing.expectEqual(ld1, f.instConst(sum).data.bin.b);
        try verify_mod.verify(gpa, &f);
    }

    // 2. Negative soundness (64-bit `sext` may be negative): MUST NOT forward `ld1`!
    {
        var f = Func.init("h3a_gvn_neg_sext", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const base = try f.addBlockParam(gpa, bb0, .ptr);
        const idx32 = try f.addBlockParam(gpa, bb0, .i32);
        const val = try f.addBlockParam(gpa, bb0, .i64);

        const ld1 = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{
            .ptr = base,
            .off = 0,
            .flags = MemFlags.fromAlign(8),
        } });
        const c16 = try f.addIconst(gpa, bb0, .i64, 16);
        const c3 = try f.addIconst(gpa, bb0, .i64, 3);
        const idx64 = try f.appendInst(gpa, bb0, .sext, .i64, .{ .un = .{ .a = idx32 } });
        const scaled = try f.appendInst(gpa, bb0, .shl, .i64, .{ .bin = .{ .a = idx64, .b = c3 } });
        const arr_base = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = base, .b = c16 } });
        const elem_ptr = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = arr_base, .b = scaled } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{
            .ptr = elem_ptr,
            .val = val,
            .off = 0,
            .flags = MemFlags.fromAlign(8),
        } });
        const ld2 = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{
            .ptr = base,
            .off = 0,
            .flags = MemFlags.fromAlign(8),
        } });
        const sum = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = ld1, .b = ld2 } });
        _ = try f.addRet(gpa, bb0, &.{sum});

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        _ = try gvn.run(gpa, &f, &cfg);
        try testing.expectEqual(ld2, f.instConst(sum).data.bin.b);
        try verify_mod.verify(gpa, &f);
    }

    // 3. Negative soundness (32-bit `zext(u32)*8` can wrap 32-bit address space): MUST NOT forward!
    {
        var f = Func.init("h3a_gvn_neg_ptr32_wrap", t32);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const base = try f.addBlockParam(gpa, bb0, .ptr);
        const idx16 = try f.addBlockParam(gpa, bb0, .i16);
        const val = try f.addBlockParam(gpa, bb0, .i64);

        const ld1 = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{
            .ptr = base,
            .off = 0,
            .flags = MemFlags.fromAlign(8),
        } });
        const c16 = try f.addIconst(gpa, bb0, .i32, 16);
        const c17 = try f.addIconst(gpa, bb0, .i32, 17);
        const idx32 = try f.appendInst(gpa, bb0, .zext, .i32, .{ .un = .{ .a = idx16 } });
        const scaled = try f.appendInst(gpa, bb0, .shl, .i32, .{ .bin = .{ .a = idx32, .b = c17 } });
        const arr_base = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = base, .b = c16 } });
        const elem_ptr = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = arr_base, .b = scaled } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{
            .ptr = elem_ptr,
            .val = val,
            .off = 0,
            .flags = MemFlags.fromAlign(8),
        } });
        const ld2 = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{
            .ptr = base,
            .off = 0,
            .flags = MemFlags.fromAlign(8),
        } });
        const sum = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = ld1, .b = ld2 } });
        _ = try f.addRet(gpa, bb0, &.{sum});

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        _ = try gvn.run(gpa, &f, &cfg);
        try testing.expectEqual(ld2, f.instConst(sum).data.bin.b);
        try verify_mod.verify(gpa, &f);
    }
}

test "Wave H3b-B1: gvn folds null-guarded select into direct load/store base (addr_space=generic, non-volatile)" {
    const gpa = testing.allocator;
    const t64: TargetConfig = .{ .ptr_bits = 64, .endian = .little };

    // 1. Positive: `load(select(icmp_ne(p, 0), ptr_add(p, -8), 0))` -> `load(ptr_add(p, -8))` (`pfree` shape)
    {
        var f = Func.init("h3b_null_sel_load", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const null_p = try f.appendInst(gpa, bb0, .int_to_ptr, .ptr, .{ .un = .{ .a = c0 } });
        const neg8 = try f.addIconst(gpa, bb0, .i64, @bitCast(@as(i64, -8)));
        const cond = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = p, .b = null_p } });
        const pm8 = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = p, .b = neg8 } });
        const sel = try f.appendInst(gpa, bb0, .select, .ptr, .{ .select = .{ .cond = cond, .t = pm8, .f = null_p } });
        const ld = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = sel, .off = 0, .flags = MemFlags.fromAlign(8) } });
        _ = try f.addRet(gpa, bb0, &.{ld});

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const st = try gvn.run(gpa, &f, &cfg);
        try testing.expect(st.insts_simplified >= 1);
        try testing.expectEqual(pm8, f.instConst(ld).data.load.ptr);
        try verify_mod.verify(gpa, &f);
    }

    // 2. Positive symmetric: `store(select(cond, 0, p), val)` -> `store(p, val)`
    {
        var f = Func.init("h3b_null_sel_store", t64);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const cond = try f.addBlockParam(gpa, bb0, .i1);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const val = try f.addBlockParam(gpa, bb0, .i64);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const null_p = try f.appendInst(gpa, bb0, .int_to_ptr, .ptr, .{ .un = .{ .a = c0 } });
        const sel = try f.appendInst(gpa, bb0, .select, .ptr, .{ .select = .{ .cond = cond, .t = null_p, .f = p } });
        const store_i = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = sel, .val = val, .off = 0, .flags = MemFlags.fromAlign(8) } });
        _ = try f.addRet(gpa, bb0, &.{});

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const st = try gvn.run(gpa, &f, &cfg);
        try testing.expect(st.insts_simplified >= 1);
        try testing.expectEqual(p, f.instConst(store_i).data.store.ptr);
        try verify_mod.verify(gpa, &f);
    }

    // 3. Negative guard: volatile load MUST keep select unchanged!
    {
        var f = Func.init("h3b_null_sel_volatile_neg", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const cond = try f.addBlockParam(gpa, bb0, .i1);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const null_p = try f.appendInst(gpa, bb0, .int_to_ptr, .ptr, .{ .un = .{ .a = c0 } });
        const sel = try f.appendInst(gpa, bb0, .select, .ptr, .{ .select = .{ .cond = cond, .t = p, .f = null_p } });
        const ld = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{
            .ptr = sel,
            .off = 0,
            .flags = .{ .align_log2 = 3, .is_volatile = true },
        } });
        _ = try f.addRet(gpa, bb0, &.{ld});

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        _ = try gvn.run(gpa, &f, &cfg);
        try testing.expectEqual(sel, f.instConst(ld).data.load.ptr);
        try verify_mod.verify(gpa, &f);
    }
}

test "Wave H3b-B2: simplify_cfg folds identity null-check return diamond to direct ret" {
    const gpa = testing.allocator;
    const t64: TargetConfig = .{ .ptr_bits = 64, .endian = .little };

    // 1. Positive: `br_if(icmp_eq(res, null), bb_ret_null, bb_ret_res)` -> `ret res` (`repalloc_extended` shape)
    {
        var f = Func.init("h3b_id_ret_eq", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .ptr);
        const bb0 = try f.addBlock(gpa);
        const bb_null = try f.addBlock(gpa);
        const bb_ok = try f.addBlock(gpa);
        const res = try f.addBlockParam(gpa, bb0, .ptr);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const null_p = try f.appendInst(gpa, bb0, .int_to_ptr, .ptr, .{ .un = .{ .a = c0 } });
        const is_null = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = res, .b = null_p } });
        _ = try f.addBrIf(gpa, bb0, is_null, bb_null, &.{}, bb_ok, &.{});
        _ = try f.addRet(gpa, bb_null, &.{null_p});
        _ = try f.addRet(gpa, bb_ok, &.{res});

        _ = try simplify_cfg.run(gpa, &f);
        try verify_mod.verify(gpa, &f);
        const term = f.instConst(f.blockConst(bb0).terminator().?);
        try testing.expectEqual(ir.Opcode.ret, term.op);
        try testing.expectEqual(res, f.extraInsts(term.data.ret.vals)[0]);
    }

    // 2. Positive: swapped `icmp_ne` + block-param return
    {
        var f = Func.init("h3b_id_ret_ne_param", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const bb_ok = try f.addBlock(gpa);
        const bb_zero = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, .i64);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const ne0 = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = c0, .b = x } });
        _ = try f.addBrIf(gpa, bb0, ne0, bb_ok, &.{}, bb_zero, &.{c0});
        _ = try f.addRet(gpa, bb_ok, &.{x});
        const zp = try f.addBlockParam(gpa, bb_zero, .i64);
        _ = try f.addRet(gpa, bb_zero, &.{zp});

        _ = try simplify_cfg.run(gpa, &f);
        try verify_mod.verify(gpa, &f);
        const term = f.instConst(f.blockConst(bb0).terminator().?);
        try testing.expectEqual(ir.Opcode.ret, term.op);
        try testing.expectEqual(x, f.extraInsts(term.data.ret.vals)[0]);
    }

    // 3. Negative guard: mismatched constant (if x == 0 return 1 else return x) MUST NOT fold!
    {
        var f = Func.init("h3b_id_ret_mismatch_neg", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const bb_one = try f.addBlock(gpa);
        const bb_ok = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, .i64);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        const eq0 = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = x, .b = c0 } });
        _ = try f.addBrIf(gpa, bb0, eq0, bb_one, &.{}, bb_ok, &.{});
        _ = try f.addRet(gpa, bb_one, &.{c1});
        _ = try f.addRet(gpa, bb_ok, &.{x});

        _ = try simplify_cfg.run(gpa, &f);
        try verify_mod.verify(gpa, &f);
        const term = f.instConst(f.blockConst(bb0).terminator().?);
        try testing.expectEqual(ir.Opcode.br_if, term.op);
    }
}

test "Wave H3b-B4: gvn combines add(mul/shl(x, c1), mul/shl(x, c2)) and splits {3,5,9}*2^k" {
    const gpa = testing.allocator;
    const t64: TargetConfig = .{ .ptr_bits = 64, .endian = .little };

    // 1. `shl(x, 3) + mul(x, 112)` -> `mul(x, 120)` (`CreateTemplateTupleDesc` shape)
    {
        var f = Func.init("h3b_mul_combine", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, .i64);
        const c3 = try f.addIconst(gpa, bb0, .i64, 3);
        const c112 = try f.addIconst(gpa, bb0, .i64, 112);
        const a = try f.appendInst(gpa, bb0, .shl, .i64, .{ .bin = .{ .a = x, .b = c3 } });
        const b = try f.appendInst(gpa, bb0, .mul, .i64, .{ .bin = .{ .a = x, .b = c112 } });
        const sum = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = a, .b = b } });
        _ = try f.addRet(gpa, bb0, &.{sum});

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const st = try gvn.run(gpa, &f, &cfg);
        try testing.expect(st.insts_simplified >= 1);
        const si = f.instConst(sum);
        try testing.expectEqual(ir.Opcode.mul, si.op);
        try testing.expectEqual(@as(u64, 120), f.instConst(si.data.bin.b).data.imm64);
        try verify_mod.verify(gpa, &f);
    }

    // 2. `mul(x, 72)` -> `shl(mul(x, 9), 3)` so SIB scale=8 matches everywhere (`pfree` shape)
    {
        var f = Func.init("h3b_mul_split_72", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, .i64);
        const c72 = try f.addIconst(gpa, bb0, .i64, 72);
        const m = try f.appendInst(gpa, bb0, .mul, .i64, .{ .bin = .{ .a = x, .b = c72 } });
        _ = try f.addRet(gpa, bb0, &.{m});

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        _ = try gvn.run(gpa, &f, &cfg);
        const mi = f.instConst(m);
        try testing.expectEqual(ir.Opcode.shl, mi.op);
        try testing.expectEqual(@as(u64, 3), f.instConst(mi.data.bin.b).data.imm64);
        const inner = f.instConst(mi.data.bin.a);
        try testing.expectEqual(ir.Opcode.mul, inner.op);
        try testing.expectEqual(@as(u64, 9), f.instConst(inner.data.bin.b).data.imm64);
        try verify_mod.verify(gpa, &f);
    }
}

test "Wave H3b-C4: gvn cold-merge load-PRE hoists reload into cold predecessor" {
    const gpa = testing.allocator;
    const t64: TargetConfig = .{ .ptr_bits = 64, .endian = .little };

    // `GetCurrentTransactionId` shape:
    //   bb0: x = load(p); if (x != 0) goto bb_ret else goto bb_cold
    //   bb_cold: call helper(p); jmp bb_ret
    //   bb_ret: x2 = load(p); ret x2
    var f = Func.init("h3b_cold_merge_pre", t64);
    defer f.deinit(gpa);
    try f.addRetType(gpa, .i32);
    const bb0 = try f.addBlock(gpa);
    const bb_cold = try f.addBlock(gpa);
    const bb_ret = try f.addBlock(gpa);
    const p = try f.addBlockParam(gpa, bb0, .ptr);
    const c0 = try f.addIconst(gpa, bb0, .i32, 0);
    const x1 = try f.appendInst(gpa, bb0, .load, .i32, .{ .load = .{ .ptr = p, .off = 0, .flags = MemFlags.fromAlign(4) } });
    const ne0 = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = x1, .b = c0 } });
    _ = try f.addBrIf(gpa, bb0, ne0, bb_ret, &.{}, bb_cold, &.{});
    _ = try f.addCall(gpa, bb_cold, .void, .nav, 1, 0, &.{p});
    _ = try f.addJmp(gpa, bb_cold, bb_ret, &.{});
    const x2 = try f.appendInst(gpa, bb_ret, .load, .i32, .{ .load = .{ .ptr = p, .off = 0, .flags = MemFlags.fromAlign(4) } });
    _ = try f.addRet(gpa, bb_ret, &.{x2});

    var cfg = try Cfg.compute(gpa, &f);
    defer cfg.deinit(gpa);
    const st = try gvn.run(gpa, &f, &cfg);
    try verify_mod.verify(gpa, &f);
    try testing.expect(st.gvn_hits >= 1);
    // `bb_ret` must now have a block parameter replacing `x2`, and `bb_ret` must contain NO load!
    try testing.expectEqual(@as(usize, 1), f.blockConst(bb_ret).params.items.len);
    for (f.blockConst(bb_ret).insts.items) |iid| {
        try testing.expect(f.instConst(iid).op != .load);
    }
    var saw_cold_load = false;
    for (f.blockConst(bb_cold).insts.items) |iid| {
        if (f.instConst(iid).op == .load) saw_cold_load = true;
    }
    try testing.expect(saw_cold_load);
}

test "Wave H3b Neon R1 #4 & #6: cold-merge Load-PRE barrier/trap/non-hoisted-load/RPO-latch guards" {
    const gpa = testing.allocator;
    const t64: TargetConfig = .{ .ptr_bits = 64, .endian = .little };

    // #4a: `.call_ret2` in `p_hot` MUST block Load-PRE (may alias/modify memory).
    {
        var f = Func.init("h3b_r1_pre_call_ret2_barrier", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);
        const bb0 = try f.addBlock(gpa);
        const bb_cold = try f.addBlock(gpa);
        const bb_ret = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const c0 = try f.addIconst(gpa, bb0, .i32, 0);
        const x1 = try f.appendInst(gpa, bb0, .load, .i32, .{ .load = .{ .ptr = p, .off = 0, .flags = MemFlags.fromAlign(4) } });
        const c_id = try f.addCall(gpa, bb0, .i32, .nav, 1, 0, &.{p});
        _ = try f.appendInst(gpa, bb0, .call_ret2, .i32, .{ .un = .{ .a = c_id } });
        const ne0 = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = x1, .b = c0 } });
        _ = try f.addBrIf(gpa, bb0, ne0, bb_ret, &.{}, bb_cold, &.{});
        _ = try f.addCall(gpa, bb_cold, .void, .nav, 2, 0, &.{p});
        _ = try f.addJmp(gpa, bb_cold, bb_ret, &.{});
        const x2 = try f.appendInst(gpa, bb_ret, .load, .i32, .{ .load = .{ .ptr = p, .off = 0, .flags = MemFlags.fromAlign(4) } });
        _ = try f.addRet(gpa, bb_ret, &.{x2});

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        _ = try gvn.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);
        try testing.expectEqual(@as(usize, 0), f.blockConst(bb_ret).params.items.len);
    }

    // #4b: `.div_s` before load in merge block `M` MUST block speculative hoisting into `p_cold`.
    {
        var f = Func.init("h3b_r1_pre_div_trap_barrier", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);
        const bb0 = try f.addBlock(gpa);
        const bb_cold = try f.addBlock(gpa);
        const bb_ret = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const a = try f.addBlockParam(gpa, bb0, .i32);
        const b = try f.addBlockParam(gpa, bb0, .i32);
        const c0 = try f.addIconst(gpa, bb0, .i32, 0);
        const x1 = try f.appendInst(gpa, bb0, .load, .i32, .{ .load = .{ .ptr = p, .off = 0, .flags = MemFlags.fromAlign(4) } });
        const ne0 = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = x1, .b = c0 } });
        _ = try f.addBrIf(gpa, bb0, ne0, bb_ret, &.{}, bb_cold, &.{});
        _ = try f.addCall(gpa, bb_cold, .void, .nav, 1, 0, &.{p});
        _ = try f.addJmp(gpa, bb_cold, bb_ret, &.{});
        const q = try f.appendInst(gpa, bb_ret, .div_s, .i32, .{ .bin = .{ .a = a, .b = b } });
        const x2 = try f.appendInst(gpa, bb_ret, .load, .i32, .{ .load = .{ .ptr = p, .off = 0, .flags = MemFlags.fromAlign(4) } });
        const sum = try f.appendInst(gpa, bb_ret, .add, .i32, .{ .bin = .{ .a = q, .b = x2 } });
        _ = try f.addRet(gpa, bb_ret, &.{sum});

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        _ = try gvn.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);
        try testing.expectEqual(@as(usize, 0), f.blockConst(bb_ret).params.items.len);
    }

    // #4c: Earlier non-hoisted `.load(q)` in `M` MUST block hoisting later `.load(p)`.
    {
        var f = Func.init("h3b_r1_pre_earlier_load_guard", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);
        const bb0 = try f.addBlock(gpa);
        const bb_cold = try f.addBlock(gpa);
        const bb_ret = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const q = try f.addBlockParam(gpa, bb0, .ptr);
        const c0 = try f.addIconst(gpa, bb0, .i32, 0);
        const x1 = try f.appendInst(gpa, bb0, .load, .i32, .{ .load = .{ .ptr = p, .off = 0, .flags = MemFlags.fromAlign(4) } });
        const ne0 = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = x1, .b = c0 } });
        _ = try f.addBrIf(gpa, bb0, ne0, bb_ret, &.{}, bb_cold, &.{});
        _ = try f.addCall(gpa, bb_cold, .void, .nav, 1, 0, &.{p});
        _ = try f.addJmp(gpa, bb_cold, bb_ret, &.{});
        const y = try f.appendInst(gpa, bb_ret, .load, .i32, .{ .load = .{ .ptr = q, .off = 0, .flags = MemFlags.fromAlign(4) } });
        const x2 = try f.appendInst(gpa, bb_ret, .load, .i32, .{ .load = .{ .ptr = p, .off = 0, .flags = MemFlags.fromAlign(4) } });
        const sum = try f.appendInst(gpa, bb_ret, .add, .i32, .{ .bin = .{ .a = y, .b = x2 } });
        _ = try f.addRet(gpa, bb_ret, &.{sum});

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        _ = try gvn.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);
        try testing.expectEqual(@as(usize, 0), f.blockConst(bb_ret).params.items.len);
    }

    // #6: Loop header `bb_hdr` preceding its latch `bb_latch` in RPO: hoisting `v_cold` into
    //     `bb_latch` MUST NOT cause `bb_latch` to re-hoist the newly appended `v_cold` when
    //     `bb_latch` itself is later processed in RPO!
    {
        var f = Func.init("h3b_r1_pre_loop_latch_rpo", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);
        const bb0 = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_latch = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const c0 = try f.addIconst(gpa, bb0, .i32, 0);
        const x0 = try f.appendInst(gpa, bb0, .load, .i32, .{ .load = .{ .ptr = p, .off = 0, .flags = MemFlags.fromAlign(4) } });
        _ = try f.addJmp(gpa, bb0, bb_hdr, &.{});

        const xh = try f.appendInst(gpa, bb_hdr, .load, .i32, .{ .load = .{ .ptr = p, .off = 0, .flags = MemFlags.fromAlign(4) } });
        const ne = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = xh, .b = c0 } });
        _ = try f.addBrIf(gpa, bb_hdr, ne, bb_latch, &.{}, bb_exit, &.{x0});

        _ = try f.addCall(gpa, bb_latch, .void, .nav, 1, 0, &.{p});
        _ = try f.addJmp(gpa, bb_latch, bb_hdr, &.{});

        const out = try f.addBlockParam(gpa, bb_exit, .i32);
        _ = try f.addRet(gpa, bb_exit, &.{out});

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        _ = try gvn.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);
        // `bb_hdr` has 2 preds (`bb0` and `bb_latch`): at most 1 param added, zero orphans.
        try testing.expect(f.blockConst(bb_hdr).params.items.len <= 1);
    }
}

test "Wave H3b-D1: gvn eliminates double negation across shl and mul" {
    const gpa = testing.allocator;
    const t64: TargetConfig = .{ .ptr_bits = 64, .endian = .little };

    // 1. `sub(0, shl(sub(0, x), 3))` -> `shl(x, 3)`
    {
        var f = Func.init("h3b_neg_shl_neg", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, .i64);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const c3 = try f.addIconst(gpa, bb0, .i64, 3);
        const nx = try f.appendInst(gpa, bb0, .sub, .i64, .{ .bin = .{ .a = c0, .b = x } });
        const sh = try f.appendInst(gpa, bb0, .shl, .i64, .{ .bin = .{ .a = nx, .b = c3 } });
        const res = try f.appendInst(gpa, bb0, .sub, .i64, .{ .bin = .{ .a = c0, .b = sh } });
        _ = try f.addRet(gpa, bb0, &.{res});

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const st = try gvn.run(gpa, &f, &cfg);
        try testing.expect(st.insts_simplified >= 1);
        const ri = f.instConst(res);
        try testing.expectEqual(ir.Opcode.shl, ri.op);
        try testing.expectEqual(x, ri.data.bin.a);
        try verify_mod.verify(gpa, &f);
    }

    // 2. `neg(mul(neg(x), 12))` -> `mul(x, 12)`
    {
        var f = Func.init("h3b_neg_mul_neg", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, .i64);
        const c12 = try f.addIconst(gpa, bb0, .i64, 12);
        const nx = try f.appendInst(gpa, bb0, .neg, .i64, .{ .un = .{ .a = x } });
        const m = try f.appendInst(gpa, bb0, .mul, .i64, .{ .bin = .{ .a = nx, .b = c12 } });
        const res = try f.appendInst(gpa, bb0, .neg, .i64, .{ .un = .{ .a = m } });
        _ = try f.addRet(gpa, bb0, &.{res});

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const st = try gvn.run(gpa, &f, &cfg);
        try testing.expect(st.insts_simplified >= 1);
        const ri = f.instConst(res);
        try testing.expect(ri.op == .mul or ri.op == .shl);
        try verify_mod.verify(gpa, &f);
        // Check that `res` is NOT a `neg` anymore.
        try testing.expect(ri.op != .neg and ri.op != .sub);
    }
}

test "Wave H3b-D2: range folds div_s and sign-extract shifts when dividend is proven non-negative" {
    const gpa = testing.allocator;
    const t64: TargetConfig = .{ .ptr_bits = 64, .endian = .little };

    // 1. Direct `div_s(x, 8)` when `x >= 0` -> `shr_u(x, 3)`
    {
        var f = Func.init("h3b_range_sdiv_pow2", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);
        const bb0 = try f.addBlock(gpa);
        const bb_pos = try f.addBlock(gpa);
        const bb_neg = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, .i32);
        const c0 = try f.addIconst(gpa, bb0, .i32, 0);
        const c8 = try f.addIconst(gpa, bb0, .i32, 8);
        const ge0 = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .sge, .a = x, .b = c0 } });
        _ = try f.addBrIf(gpa, bb0, ge0, bb_pos, &.{}, bb_neg, &.{});
        const d = try f.appendInst(gpa, bb_pos, .div_s, .i32, .{ .bin = .{ .a = x, .b = c8 } });
        _ = try f.addRet(gpa, bb_pos, &.{d});
        _ = try f.addRet(gpa, bb_neg, &.{c0});

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        _ = try range.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);
        try testing.expectEqual(ir.Opcode.shr_u, f.instConst(d).op);
        try testing.expectEqual(@as(u64, 3), f.instConst(f.instConst(d).data.bin.b).data.imm64);
    }

    // 2. Post-GVN lowered `shr_s(x, 31)` / `shr_u(x, 31)` when `x >= 0` -> `iconst 0`
    {
        var f = Func.init("h3b_range_sign_bias_zero", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);
        const bb0 = try f.addBlock(gpa);
        const bb_pos = try f.addBlock(gpa);
        const bb_neg = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, .i32);
        const c0 = try f.addIconst(gpa, bb0, .i32, 0);
        const c31 = try f.addIconst(gpa, bb0, .i32, 31);
        const ge0 = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .sge, .a = x, .b = c0 } });
        _ = try f.addBrIf(gpa, bb0, ge0, bb_pos, &.{}, bb_neg, &.{});
        const s_s = try f.appendInst(gpa, bb_pos, .shr_s, .i32, .{ .bin = .{ .a = x, .b = c31 } });
        const s_u = try f.appendInst(gpa, bb_pos, .shr_u, .i32, .{ .bin = .{ .a = x, .b = c31 } });
        const sum = try f.appendInst(gpa, bb_pos, .add, .i32, .{ .bin = .{ .a = s_s, .b = s_u } });
        _ = try f.addRet(gpa, bb_pos, &.{sum});
        _ = try f.addRet(gpa, bb_neg, &.{c0});

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        _ = try range.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);
        try testing.expectEqual(ir.Opcode.iconst, f.instConst(s_s).op);
        try testing.expectEqual(@as(u64, 0), f.instConst(s_s).data.imm64);
        try testing.expectEqual(ir.Opcode.iconst, f.instConst(s_u).op);
        try testing.expectEqual(@as(u64, 0), f.instConst(s_u).data.imm64);
    }
}

test "Wave H3c R2: runColdMergeLoadPre survives func.insts reallocation with zero UAF" {
    const gpa = testing.allocator;
    const t64: ir.TargetConfig = .{ .ptr_bits = 64, .endian = .little };

    // Build a diamond CFG where `p_hot` loads `[p + 0]` and jumps to `bb_merge`, `p_cold`
    // calls a helper and jumps to `bb_merge`, and `bb_merge` loads `[p + 0]`. Pad `f.insts`
    // to EXACT capacity (`f.insts.items.len == f.insts.capacity`) so hoisting `v_cold` inside
    // `runColdMergeLoadPre` forces `func.insts` to reallocate immediately before inspecting
    // `hot_term_op`!
    var f = Func.init("h3c_loadpre_realloc_uaf", t64);
    defer f.deinit(gpa);
    try f.addRetType(gpa, .i64);
    const bb0 = try f.addBlock(gpa);
    const bb_hot = try f.addBlock(gpa);
    const bb_cold = try f.addBlock(gpa);
    const bb_merge = try f.addBlock(gpa);
    const p = try f.addBlockParam(gpa, bb0, .ptr);
    const flag = try f.addBlockParam(gpa, bb0, .i1);
    _ = try f.addBrIf(gpa, bb0, flag, bb_hot, &.{}, bb_cold, &.{});
    const ld_hot = try f.appendInst(gpa, bb_hot, .load, .i64, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(8) } });
    _ = ld_hot;
    _ = try f.addJmp(gpa, bb_hot, bb_merge, &.{});
    _ = try f.addCall(gpa, bb_cold, .void, .nav, 1, 0, &.{p});
    _ = try f.addJmp(gpa, bb_cold, bb_merge, &.{});
    const ld_merge = try f.appendInst(gpa, bb_merge, .load, .i64, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(8) } });
    _ = try f.addRet(gpa, bb_merge, &.{ld_merge});

    // Shrink-to-fit / exact-capacity trigger: pad dead iconsts in `bb_cold`? No, append unused
    // block then pad until `len == capacity` so `append(v_cold)` MUST realloc and free old buffer!
    const bb_pad = try f.addBlock(gpa);
    _ = try f.addIconst(gpa, bb_pad, .i64, 1);
    while (f.insts.items.len + 1 < f.insts.capacity) {
        _ = try f.addIconst(gpa, bb_pad, .i64, 1);
    }
    _ = try f.addRet(gpa, bb_pad, &.{f.blockConst(bb_pad).insts.items[0]});
    // Now `f.insts` is literally at `len == capacity` with a valid terminator!
    try testing.expectEqual(f.insts.capacity, f.insts.items.len);

    var cfg = try Cfg.compute(gpa, &f);
    defer cfg.deinit(gpa);
    _ = try gvn.run(gpa, &f, &cfg);
    try verify_mod.verify(gpa, &f);
}

test "Wave H3c R2: func_cache hashes compiler_rt memcpy/memset self-recursion guard bits" {
    const gpa = testing.allocator;
    const t64: ir.TargetConfig = .{ .ptr_bits = 64, .endian = .little };
    const names = [_][]const u8{
        "copy_bytes",
        "memcpy",
        "compiler_rt.memcpyFast__anon_12",
        "memset",
        "compiler_rt.fastMemset__anon_99",
        "compiler_rt.smallMemset",
        "compiler_rt.shortMemset",
        "compiler_rt.memsetSmallPowerOf2__anon_7",
    };
    const expect_cpy = [_]bool{ false, true, true, false, false, false, false, false };
    const expect_set = [_]bool{ false, false, false, true, true, true, true, true };
    for (names, expect_cpy, expect_set) |n, ec, es| {
        try testing.expectEqual(ec, func_cache.isMemcpySelfName(n));
        try testing.expectEqual(es, func_cache.isMemsetSelfName(n));
    }

    const base_cfg: func_cache.CacheConfig = .{
        .compiler_version = "test",
        .mir_schema_hash = @splat(0),
        .optimize_mode = .ReleaseFast,
        .pic = false,
        .strip = true,
        .any_error_tracing = false,
        .allow_jump_table = true,
        .needs_stack_probe = false,
        .arch = .x86_64,
        .os_tag = .linux,
        .abi = .gnu,
        .ofmt = .elf,
        .cpu_features = std.Target.Cpu.Feature.Set.empty,
        .vec_cfg = .{
            .vec_bytes = 16,
            .unroll_factor = 1,
            .has_int_mul_i16 = false,
            .has_int_mul_i32 = false,
            .has_float_vec = false,
            .has_int_minmax = false,
            .has_load_ext = false,
            .has_fma = false,
            .has_vselect = false,
        },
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
    };
    const makeKey = struct {
        fn run(alloc: std.mem.Allocator, name: []const u8, cfg: func_cache.CacheConfig) ![32]u8 {
            var f = Func.init(name, t64);
            defer f.deinit(alloc);
            const bb0 = try f.addBlock(alloc);
            const p = try f.addBlockParam(alloc, bb0, .ptr);
            _ = try f.addRet(alloc, bb0, &.{p});
            var k = try func_cache.computeKey(alloc, &f, cfg);
            defer k.deinit(alloc);
            return k.digest;
        }
    }.run;
    const k_user = try makeKey(gpa, "copy_bytes", base_cfg);
    const k_other_user = try makeKey(gpa, "copy_other", base_cfg);
    const k_cpy = try makeKey(gpa, "memcpy", base_cfg);
    const k_set = try makeKey(gpa, "compiler_rt.fastMemset__anon_42", base_cfg);
    try testing.expectEqualSlices(u8, &k_user, &k_other_user);
    try testing.expect(!std.mem.eql(u8, &k_user, &k_cpy));
    try testing.expect(!std.mem.eql(u8, &k_user, &k_set));
    try testing.expect(!std.mem.eql(u8, &k_cpy, &k_set));
}

test "Wave I2: frame_layout align(32)/align(64) slots force has_frame + locals_use_rsp and keep arg_addr at [rbp+16]" {
    const gpa = testing.allocator;
    const t64: TargetConfig = .{ .ptr_bits = 64, .endian = .little };

    var f = Func.init("i2_align32_slot_layout", t64);
    defer f.deinit(gpa);
    f.abi_cc = .sysv;
    const bb0 = try f.addBlock(gpa);
    const s32 = try f.addSlot(gpa, .{ .size = 32, .alignment = 32 });
    const s8 = try f.addSlot(gpa, .{ .size = 8, .alignment = 8 });
    _ = s32;
    _ = s8;
    _ = try f.addRet(gpa, bb0, &.{});

    // Live >16B-aligned slot MUST forbid pre-RA rbp omission so rbp restores rsp and addresses [rbp+16+off].
    try testing.expect(!frame_layout.canOmitFramePointer(&f, true, false));

    var layout = try frame_layout.compute(gpa, &f, .{
        .used_callee_saved_gp = 0b100, // 1 callee-saved GP (rbx) -> odd push count
        .has_arg_addr = true,
        .omit_frame_pointer = true,
    });
    defer layout.deinit(gpa);

    try testing.expect(layout.has_frame);
    try testing.expect(layout.needs_dynamic_align);
    try testing.expect(layout.locals_use_rsp);
    try testing.expectEqual(@as(u32, 32), layout.stack_align);
    // Incoming stack args MUST stay anchored at [rbp + 16] (invariant across `and rsp, -32`).
    try testing.expectEqual(@as(i32, 16), layout.arg_addr_base_disp);
    // Local slots sit at non-negative [rsp + disp] offsets aligned to their natural alignment.
    try testing.expect(layout.slot_disps[0] >= 0);
    try testing.expectEqual(@as(i32, 0), @rem(layout.slot_disps[0], 32));
    try testing.expect(layout.slot_disps[1] >= 32);
    try testing.expectEqual(@as(i32, 0), @rem(layout.slot_disps[1], 8));
    // Subtracted stack size must be a multiple of 32 so rsp stays 32B-aligned.
    try testing.expectEqual(@as(u32, 0), (layout.sub_rsp_bytes + layout.call_stack_aligned) % 32);
    // Odd saved_gp_count means `and rsp, -32` can subtract up to 32 - 8 = 24 bytes.
    try testing.expectEqual(@as(u32, 24), layout.dynamic_align_pad_bytes);

    // Neon R1 Finding 1: zero-size align(32) slot with a live `stack_addr` MUST forbid
    // pre-RA `rbp` omission (matching `compute`'s `slot_used` check), while a dead zero-size
    // align(32) slot (e.g. promoted by `mem2reg`) still allows omitting FP.
    {
        var f_dead = Func.init("i2_r1_dead_zero_align32", t64);
        defer f_dead.deinit(gpa);
        const bb_d = try f_dead.addBlock(gpa);
        _ = try f_dead.addSlot(gpa, .{ .size = 0, .alignment = 32 });
        _ = try f_dead.addRet(gpa, bb_d, &.{});
        try testing.expect(frame_layout.canOmitFramePointer(&f_dead, true, false));

        var f_live = Func.init("i2_r1_live_zero_align32", t64);
        defer f_live.deinit(gpa);
        try f_live.addRetType(gpa, .ptr);
        const bb_l = try f_live.addBlock(gpa);
        const zslot = try f_live.addSlot(gpa, .{ .size = 0, .alignment = 32 });
        const zp = try f_live.appendInst(gpa, bb_l, .stack_addr, .ptr, .{ .slot_off = .{ .slot = zslot, .off = 0 } });
        _ = try f_live.addRet(gpa, bb_l, &.{zp});
        try testing.expect(!frame_layout.canOmitFramePointer(&f_live, true, false));
    }
}

test "Wave I4: trunc(load) narrowing (LE safe, BE/volatile/atomic/i1/multi-use guarded)" {
    const gpa = testing.allocator;
    const t64_le: ir.TargetConfig = .{ .ptr_bits = 64, .endian = .little };
    const t64_be: ir.TargetConfig = .{ .ptr_bits = 64, .endian = .big };

    // 1. Positive (int4eq pattern): single-use `trunc.i32(load.i64 align=8)` narrows to `load.i32 align=4`.
    {
        var f = Func.init("i4_trunc_load_le", t64_le);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);
        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const ld = try f.appendInst(gpa, bb0, .load, .i64, .{
            .load = .{ .ptr = p, .off = 32, .flags = ir.MemFlags.fromAlign(8) },
        });
        const tr = try f.appendInst(gpa, bb0, .trunc, .i32, .{ .un = .{ .a = ld } });
        _ = try f.addRet(gpa, bb0, &.{tr});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        _ = try gvn.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);

        var saw_load_i32 = false;
        var saw_trunc = false;
        for (f.blockConst(bb0).insts.items) |iid| {
            const inst = f.instConst(iid);
            if (inst.op == .load) {
                try testing.expectEqual(ir.ScalarType.i32, inst.ty);
                try testing.expectEqual(@as(u32, 4), inst.data.load.flags.alignment());
                saw_load_i32 = true;
            }
            if (inst.op == .trunc) saw_trunc = true;
        }
        try testing.expect(saw_load_i32);
        try testing.expect(!saw_trunc);
    }

    // 2. Positive: multi-use `load.i64` with ONLY `trunc.i16` + `trunc.i8` narrows to `load.i16`!
    {
        var f = Func.init("i4_trunc_load_multi_narrow", t64_le);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i16);
        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const ld = try f.appendInst(gpa, bb0, .load, .i64, .{
            .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(8) },
        });
        const t16 = try f.appendInst(gpa, bb0, .trunc, .i16, .{ .un = .{ .a = ld } });
        const t8 = try f.appendInst(gpa, bb0, .trunc, .i8, .{ .un = .{ .a = ld } });
        const z16 = try f.appendInst(gpa, bb0, .zext, .i16, .{ .un = .{ .a = t8 } });
        const sum = try f.appendInst(gpa, bb0, .add, .i16, .{ .bin = .{ .a = t16, .b = z16 } });
        _ = try f.addRet(gpa, bb0, &.{sum});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        _ = try gvn.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);

        var load_ty: ir.ScalarType = .void;
        var trunc_count: usize = 0;
        for (f.blockConst(bb0).insts.items) |iid| {
            const inst = f.instConst(iid);
            if (inst.op == .load) load_ty = inst.ty;
            if (inst.op == .trunc) trunc_count += 1;
        }
        try testing.expectEqual(ir.ScalarType.i16, load_ty);
        try testing.expectEqual(@as(usize, 1), trunc_count);
    }

    // 3. Negative guards: big-endian, volatile, atomic, trunc-to-i1, and extra non-trunc use MUST NOT narrow.
    const NegCase = enum { big_endian, is_volatile, is_atomic, to_i1, non_trunc_use };
    for ([_]NegCase{ .big_endian, .is_volatile, .is_atomic, .to_i1, .non_trunc_use }) |nc| {
        var f = Func.init("i4_trunc_load_neg", if (nc == .big_endian) t64_be else t64_le);
        defer f.deinit(gpa);
        const ret_ty: ir.ScalarType = switch (nc) {
            .to_i1 => .i1,
            .non_trunc_use => .i64,
            else => .i32,
        };
        try f.addRetType(gpa, ret_ty);
        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const ld_ty: ir.ScalarType = if (nc == .to_i1) .i8 else .i64;
        const ld = try f.appendInst(gpa, bb0, .load, ld_ty, .{
            .load = .{
                .ptr = p,
                .off = 0,
                .flags = .{
                    .align_log2 = if (nc == .to_i1) 0 else 3,
                    .is_volatile = nc == .is_volatile,
                    .is_atomic = nc == .is_atomic,
                },
            },
        });
        const tr = try f.appendInst(gpa, bb0, .trunc, if (nc == .to_i1) .i1 else .i32, .{ .un = .{ .a = ld } });
        if (nc == .non_trunc_use) {
            const z = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = tr } });
            const sum = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = ld, .b = z } });
            _ = try f.addRet(gpa, bb0, &.{sum});
        } else {
            _ = try f.addRet(gpa, bb0, &.{tr});
        }

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        _ = try gvn.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);

        var saw_orig_ty = false;
        for (f.blockConst(bb0).insts.items) |iid| {
            const inst = f.instConst(iid);
            if (inst.op == .load) {
                try testing.expectEqual(ld_ty, inst.ty);
                saw_orig_ty = true;
            }
        }
        try testing.expect(saw_orig_ty);
    }
}

test "Wave I4: select(cmp, 1, 0)/(0, 1) -> zext + sext(non-neg) -> zext + clz range" {
    const gpa = testing.allocator;
    const t64: ir.TargetConfig = .{ .ptr_bits = 64, .endian = .little };

    // 1. `int4eq` full pattern: `select(icmp eq, 1, 0)` + `sext.i64` -> single `zext(icmp)`!
    {
        var f = Func.init("i4_select_1_0_sext", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const a = try f.addBlockParam(gpa, bb0, .i32);
        const b = try f.addBlockParam(gpa, bb0, .i32);
        const cmp = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = a, .b = b } });
        const c1 = try f.addIconst(gpa, bb0, .i32, 1);
        const c0 = try f.addIconst(gpa, bb0, .i32, 0);
        const sel = try f.appendInst(gpa, bb0, .select, .i32, .{ .select = .{ .cond = cmp, .t = c1, .f = c0 } });
        const sx = try f.appendInst(gpa, bb0, .sext, .i64, .{ .un = .{ .a = sel } });
        _ = try f.addRet(gpa, bb0, &.{sx});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        _ = try gvn.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);

        var saw_select = false;
        var saw_sext = false;
        var saw_zext_cmp = false;
        for (f.blockConst(bb0).insts.items) |iid| {
            const inst = f.instConst(iid);
            if (inst.op == .select) saw_select = true;
            if (inst.op == .sext) saw_sext = true;
            if (inst.op == .zext and inst.ty == .i64 and inst.data.un.a == cmp) saw_zext_cmp = true;
        }
        try testing.expect(!saw_select);
        try testing.expect(!saw_sext);
        try testing.expect(saw_zext_cmp);
    }

    // 2. Inverted `select(icmp slt, 0, 1)` -> `zext(icmp sge)` (no select!).
    {
        var f = Func.init("i4_select_0_1_icmp", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);
        const bb0 = try f.addBlock(gpa);
        const a = try f.addBlockParam(gpa, bb0, .i32);
        const b = try f.addBlockParam(gpa, bb0, .i32);
        const cmp = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .slt, .a = a, .b = b } });
        const c0 = try f.addIconst(gpa, bb0, .i32, 0);
        const c1 = try f.addIconst(gpa, bb0, .i32, 1);
        const sel = try f.appendInst(gpa, bb0, .select, .i32, .{ .select = .{ .cond = cmp, .t = c0, .f = c1 } });
        _ = try f.addRet(gpa, bb0, &.{sel});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        _ = try gvn.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);

        var saw_select = false;
        var saw_sge = false;
        for (f.blockConst(bb0).insts.items) |iid| {
            const inst = f.instConst(iid);
            if (inst.op == .select) saw_select = true;
            if (inst.op == .icmp and inst.data.icmp.cond == .sge) saw_sge = true;
        }
        try testing.expect(!saw_select);
        try testing.expect(saw_sge);
    }

    // 3. `fcmp` NaN safety: `select(fcmp oeq a, b, 0, 1)` MUST evaluate to `1` when `a` is NaN!
    {
        var f = Func.init("i4_select_0_1_fcmp_nan", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);
        const bb0 = try f.addBlock(gpa);
        const a = try f.addBlockParam(gpa, bb0, .f64);
        const b = try f.addBlockParam(gpa, bb0, .f64);
        const cmp = try f.appendInst(gpa, bb0, .fcmp, .i1, .{ .fcmp = .{ .cond = .oeq, .a = a, .b = b } });
        const c0 = try f.addIconst(gpa, bb0, .i32, 0);
        const c1 = try f.addIconst(gpa, bb0, .i32, 1);
        const sel = try f.appendInst(gpa, bb0, .select, .i32, .{ .select = .{ .cond = cmp, .t = c0, .f = c1 } });
        _ = try f.addRet(gpa, bb0, &.{sel});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        _ = try gvn.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);

        // `fcmp oeq` MUST NOT be inverted to `fcmp one` (which returns false for NaN, whereas
        // `select(oeq(NaN, NaN), 0, 1) == 1`). Verify it stays `zext(bit_not(fcmp oeq))`!
        var saw_fcmp_oeq = false;
        var saw_bit_not_fcmp = false;
        var saw_zext = false;
        var saw_select = false;
        for (f.blockConst(bb0).insts.items) |iid| {
            const inst = f.instConst(iid);
            if (inst.op == .select) saw_select = true;
            if (inst.op == .fcmp) {
                try testing.expectEqual(ir.FCmpCond.oeq, inst.data.fcmp.cond);
                saw_fcmp_oeq = true;
            }
            if (inst.op == .bit_not and inst.data.un.a == cmp) saw_bit_not_fcmp = true;
            if (inst.op == .zext and f.instConst(inst.data.un.a).op == .bit_not) saw_zext = true;
        }
        try testing.expect(!saw_select);
        try testing.expect(saw_fcmp_oeq);
        try testing.expect(saw_bit_not_fcmp);
        try testing.expect(saw_zext);
    }

    // 4. Negative guard: `sext` of arbitrary `i32` param MUST remain `.sext`!
    {
        var f = Func.init("i4_sext_neg_guard", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, .i32);
        const sx = try f.appendInst(gpa, bb0, .sext, .i64, .{ .un = .{ .a = x } });
        _ = try f.addRet(gpa, bb0, &.{sx});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        _ = try gvn.run(gpa, &f, &cfg);
        _ = try range.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);

        try testing.expectEqual(ir.Opcode.sext, f.instConst(sx).op);
    }

    // 5. Range `sext -> zext` + `clz` tightening (`AllocSetFreeIndex` pattern: `x in [8, u32::max]` -> `29 - clz(x) in [1, 29]`!).
    {
        var f = Func.init("i4_range_clz_sext", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const bb_gt = try f.addBlock(gpa);
        const bb_le = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, .i32);
        const c8 = try f.addIconst(gpa, bb0, .i32, 8);
        const c29 = try f.addIconst(gpa, bb0, .i32, 29);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const gt = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .uge, .a = x, .b = c8 } });
        _ = try f.addBrIf(gpa, bb0, gt, bb_gt, &.{}, bb_le, &.{});
        const lz = try f.appendInst(gpa, bb_gt, .clz, .i32, .{ .un = .{ .a = x } });
        const fidx = try f.appendInst(gpa, bb_gt, .sub, .i32, .{ .bin = .{ .a = c29, .b = lz } });
        const sx = try f.appendInst(gpa, bb_gt, .sext, .i64, .{ .un = .{ .a = fidx } });
        _ = try f.addRet(gpa, bb_gt, &.{sx});
        _ = try f.addRet(gpa, bb_le, &.{c0});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const rstats = try range.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);
        try testing.expect(rstats.changedAny());
        try testing.expectEqual(ir.Opcode.zext, f.instConst(sx).op);
    }
}

test "Wave I4: join-block store-to-load forwarding (lappend phi-ptr + dominating-ptr + negative guards)" {
    const gpa = testing.allocator;
    const t64: ir.TargetConfig = .{ .ptr_bits = 64, .endian = .little };

    // 1. Positive (`lappend` pattern): `bb_join(phi_ptr)` loads `[phi_ptr + 4]` after both
    //    `bb_fast` (`store [p0 + 4], new_len`) and `bb_new` (`store [p1 + 4], 1; store [p1 + 8], 5`).
    {
        var f = Func.init("i4_lappend_join_s2l", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);
        const bb0 = try f.addBlock(gpa);
        const bb_fast = try f.addBlock(gpa);
        const bb_new = try f.addBlock(gpa);
        const bb_join = try f.addBlock(gpa);

        const p0 = try f.addBlockParam(gpa, bb0, .ptr);
        const p1 = try f.addBlockParam(gpa, bb0, .ptr);
        const cond = try f.addBlockParam(gpa, bb0, .i1);
        const new_len = try f.addBlockParam(gpa, bb0, .i32);
        const c1 = try f.addIconst(gpa, bb0, .i32, 1);
        const c4 = try f.addIconst(gpa, bb0, .i64, 4);
        const c5 = try f.addIconst(gpa, bb0, .i32, 5);
        const c8 = try f.addIconst(gpa, bb0, .i64, 8);
        _ = try f.addBrIf(gpa, bb0, cond, bb_fast, &.{}, bb_new, &.{});

        // bb_fast: store [p0 + 4], new_len; jmp bb_join(p0)
        const p0_len = try f.appendInst(gpa, bb_fast, .ptr_add, .ptr, .{ .bin = .{ .a = p0, .b = c4 } });
        _ = try f.appendInst(gpa, bb_fast, .store, .void, .{ .store = .{ .ptr = p0_len, .off = 0, .val = new_len, .flags = ir.MemFlags.fromAlign(4) } });
        _ = try f.addJmp(gpa, bb_fast, bb_join, &.{p0});

        // bb_new: store [p1 + 4], 1; store [p1 + 8], 5; jmp bb_join(p1)
        const p1_len = try f.appendInst(gpa, bb_new, .ptr_add, .ptr, .{ .bin = .{ .a = p1, .b = c4 } });
        _ = try f.appendInst(gpa, bb_new, .store, .void, .{ .store = .{ .ptr = p1_len, .off = 0, .val = c1, .flags = ir.MemFlags.fromAlign(4) } });
        const p1_max = try f.appendInst(gpa, bb_new, .ptr_add, .ptr, .{ .bin = .{ .a = p1, .b = c8 } });
        _ = try f.appendInst(gpa, bb_new, .store, .void, .{ .store = .{ .ptr = p1_max, .off = 0, .val = c5, .flags = ir.MemFlags.fromAlign(4) } });
        _ = try f.addJmp(gpa, bb_new, bb_join, &.{p1});

        // bb_join(phi_p): load [phi_p + 4]; ret
        const phi_p = try f.addBlockParam(gpa, bb_join, .ptr);
        const join_len_ptr = try f.appendInst(gpa, bb_join, .ptr_add, .ptr, .{ .bin = .{ .a = phi_p, .b = c4 } });
        const loaded_len = try f.appendInst(gpa, bb_join, .load, .i32, .{ .load = .{ .ptr = join_len_ptr, .off = 0, .flags = ir.MemFlags.fromAlign(4) } });
        _ = try f.addRet(gpa, bb_join, &.{loaded_len});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        _ = try gvn.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);

        // Load in `bb_join` MUST be eliminated and replaced by a second block param!
        var join_loads: usize = 0;
        for (f.blockConst(bb_join).insts.items) |iid| {
            if (f.instConst(iid).op == .load) join_loads += 1;
        }
        try testing.expectEqual(@as(usize, 0), join_loads);
        try testing.expectEqual(@as(usize, 2), f.blockConst(bb_join).params.items.len);
    }

    // 2. Negative: aliasing store to unknown pointer `q` after `store [p1 + 4], 1` MUST block forwarding!
    {
        var f = Func.init("i4_lappend_join_s2l_alias_neg", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);
        const bb0 = try f.addBlock(gpa);
        const bb_fast = try f.addBlock(gpa);
        const bb_new = try f.addBlock(gpa);
        const bb_join = try f.addBlock(gpa);

        const p0 = try f.addBlockParam(gpa, bb0, .ptr);
        const p1 = try f.addBlockParam(gpa, bb0, .ptr);
        const q = try f.addBlockParam(gpa, bb0, .ptr);
        const cond = try f.addBlockParam(gpa, bb0, .i1);
        const new_len = try f.addBlockParam(gpa, bb0, .i32);
        const c1 = try f.addIconst(gpa, bb0, .i32, 1);
        const c4 = try f.addIconst(gpa, bb0, .i64, 4);
        _ = try f.addBrIf(gpa, bb0, cond, bb_fast, &.{}, bb_new, &.{});

        const p0_len = try f.appendInst(gpa, bb_fast, .ptr_add, .ptr, .{ .bin = .{ .a = p0, .b = c4 } });
        _ = try f.appendInst(gpa, bb_fast, .store, .void, .{ .store = .{ .ptr = p0_len, .off = 0, .val = new_len, .flags = ir.MemFlags.fromAlign(4) } });
        _ = try f.addJmp(gpa, bb_fast, bb_join, &.{p0});

        const p1_len = try f.appendInst(gpa, bb_new, .ptr_add, .ptr, .{ .bin = .{ .a = p1, .b = c4 } });
        _ = try f.appendInst(gpa, bb_new, .store, .void, .{ .store = .{ .ptr = p1_len, .off = 0, .val = c1, .flags = ir.MemFlags.fromAlign(4) } });
        // Potential aliasing store to unrelated `q`!
        _ = try f.appendInst(gpa, bb_new, .store, .void, .{ .store = .{ .ptr = q, .off = 0, .val = new_len, .flags = ir.MemFlags.fromAlign(4) } });
        _ = try f.addJmp(gpa, bb_new, bb_join, &.{p1});

        const phi_p = try f.addBlockParam(gpa, bb_join, .ptr);
        const join_len_ptr = try f.appendInst(gpa, bb_join, .ptr_add, .ptr, .{ .bin = .{ .a = phi_p, .b = c4 } });
        const loaded_len = try f.appendInst(gpa, bb_join, .load, .i32, .{ .load = .{ .ptr = join_len_ptr, .off = 0, .flags = ir.MemFlags.fromAlign(4) } });
        _ = try f.addRet(gpa, bb_join, &.{loaded_len});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        _ = try gvn.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);

        // `bb_new` MUST NOT forward stale `c1` across the aliasing store to `q`!
        // Wave I11's block-param `runColdMergeLoadPre` may soundly hoist the reload to the
        // end of `bb_new` (strictly AFTER `store [q]`), so verify `c1` is never passed on
        // `bb_new -> bb_join` and a reload still exists after `store [q]`.
        var reload_after_alias: usize = 0;
        var saw_alias_store = false;
        for (f.blockConst(bb_new).insts.items) |iid| {
            const op = f.instConst(iid).op;
            if (op == .store) saw_alias_store = true;
            if (op == .load and saw_alias_store) reload_after_alias += 1;
        }
        for (f.blockConst(bb_join).insts.items) |iid| {
            if (f.instConst(iid).op == .load) reload_after_alias += 1;
        }
        try testing.expectEqual(@as(usize, 1), reload_after_alias);
        const new_term = f.instConst(f.blockConst(bb_new).terminator().?);
        for (f.extraInsts(new_term.data.jmp.args)) |arg| {
            try testing.expect(arg != c1);
        }
    }

    // 3. Neon R1 Finding 3: unreachable predecessor jumping to `bb_join` MUST NOT cause
    //    `BlockArgCountMismatch` in `verify.verify`!
    {
        var f = Func.init("i4_r1_join_s2l_unreach_pred", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);
        const bb0 = try f.addBlock(gpa);
        const bb_fast = try f.addBlock(gpa);
        const bb_new = try f.addBlock(gpa);
        const bb_dead = try f.addBlock(gpa);
        const bb_join = try f.addBlock(gpa);

        const p0 = try f.addBlockParam(gpa, bb0, .ptr);
        const p1 = try f.addBlockParam(gpa, bb0, .ptr);
        const cond = try f.addBlockParam(gpa, bb0, .i1);
        const new_len = try f.addBlockParam(gpa, bb0, .i32);
        const c1 = try f.addIconst(gpa, bb0, .i32, 1);
        const c4 = try f.addIconst(gpa, bb0, .i64, 4);
        _ = try f.addBrIf(gpa, bb0, cond, bb_fast, &.{}, bb_new, &.{});

        const p0_len = try f.appendInst(gpa, bb_fast, .ptr_add, .ptr, .{ .bin = .{ .a = p0, .b = c4 } });
        _ = try f.appendInst(gpa, bb_fast, .store, .void, .{ .store = .{ .ptr = p0_len, .off = 0, .val = new_len, .flags = ir.MemFlags.fromAlign(4) } });
        _ = try f.addJmp(gpa, bb_fast, bb_join, &.{p0});

        const p1_len = try f.appendInst(gpa, bb_new, .ptr_add, .ptr, .{ .bin = .{ .a = p1, .b = c4 } });
        _ = try f.appendInst(gpa, bb_new, .store, .void, .{ .store = .{ .ptr = p1_len, .off = 0, .val = c1, .flags = ir.MemFlags.fromAlign(4) } });
        _ = try f.addJmp(gpa, bb_new, bb_join, &.{p1});

        // Unreachable predecessor targeting `bb_join` with 1 arg!
        _ = try f.addJmp(gpa, bb_dead, bb_join, &.{p0});

        const phi_p = try f.addBlockParam(gpa, bb_join, .ptr);
        const join_len_ptr = try f.appendInst(gpa, bb_join, .ptr_add, .ptr, .{ .bin = .{ .a = phi_p, .b = c4 } });
        const loaded_len = try f.appendInst(gpa, bb_join, .load, .i32, .{ .load = .{ .ptr = join_len_ptr, .off = 0, .flags = ir.MemFlags.fromAlign(4) } });
        _ = try f.addRet(gpa, bb_join, &.{loaded_len});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        _ = try gvn.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);
    }

    // 4. Neon R1 Finding 4: volatile `.vload_ext` in a predecessor MUST block store-to-load forwarding!
    {
        var f = Func.init("i4_r1_join_s2l_volatile_vload_ext", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);
        const bb0 = try f.addBlock(gpa);
        const bb_fast = try f.addBlock(gpa);
        const bb_new = try f.addBlock(gpa);
        const bb_join = try f.addBlock(gpa);

        const p0 = try f.addBlockParam(gpa, bb0, .ptr);
        const p1 = try f.addBlockParam(gpa, bb0, .ptr);
        const cond = try f.addBlockParam(gpa, bb0, .i1);
        const new_len = try f.addBlockParam(gpa, bb0, .i32);
        const c1 = try f.addIconst(gpa, bb0, .i32, 1);
        const c4 = try f.addIconst(gpa, bb0, .i64, 4);
        _ = try f.addBrIf(gpa, bb0, cond, bb_fast, &.{}, bb_new, &.{});

        const p0_len = try f.appendInst(gpa, bb_fast, .ptr_add, .ptr, .{ .bin = .{ .a = p0, .b = c4 } });
        _ = try f.appendInst(gpa, bb_fast, .store, .void, .{ .store = .{ .ptr = p0_len, .off = 0, .val = new_len, .flags = ir.MemFlags.fromAlign(4) } });
        _ = try f.addJmp(gpa, bb_fast, bb_join, &.{p0});

        const p1_len = try f.appendInst(gpa, bb_new, .ptr_add, .ptr, .{ .bin = .{ .a = p1, .b = c4 } });
        _ = try f.appendInst(gpa, bb_new, .store, .void, .{ .store = .{ .ptr = p1_len, .off = 0, .val = c1, .flags = ir.MemFlags.fromAlign(4) } });
        // Volatile `vload_ext` barrier between store and jump to `bb_join`!
        _ = try f.appendInst(gpa, bb_new, .vload_ext, .v128, .{ .vload_ext = .{
            .ptr = p1,
            .off = 0,
            .src_elem = .i8,
            .dst_elem = .i32,
            .signed = false,
            .flags = .{ .is_volatile = true },
        } });
        _ = try f.addJmp(gpa, bb_new, bb_join, &.{p1});

        const phi_p = try f.addBlockParam(gpa, bb_join, .ptr);
        const join_len_ptr = try f.appendInst(gpa, bb_join, .ptr_add, .ptr, .{ .bin = .{ .a = phi_p, .b = c4 } });
        const loaded_len = try f.appendInst(gpa, bb_join, .load, .i32, .{ .load = .{ .ptr = join_len_ptr, .off = 0, .flags = ir.MemFlags.fromAlign(4) } });
        _ = try f.addRet(gpa, bb_join, &.{loaded_len});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        _ = try gvn.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);

        // `bb_new` MUST NOT forward stale `c1` across the volatile `vload_ext` barrier!
        // Wave I11's block-param `runColdMergeLoadPre` may soundly hoist the reload to the
        // end of `bb_new` (strictly AFTER `vload_ext`), so verify `c1` is never passed on
        // `bb_new -> bb_join` and a reload still exists after the volatile `vload_ext`.
        var reload_after_barrier: usize = 0;
        var saw_vload = false;
        for (f.blockConst(bb_new).insts.items) |iid| {
            const op = f.instConst(iid).op;
            if (op == .vload_ext) saw_vload = true;
            if (op == .load and saw_vload) reload_after_barrier += 1;
        }
        for (f.blockConst(bb_join).insts.items) |iid| {
            if (f.instConst(iid).op == .load) reload_after_barrier += 1;
        }
        try testing.expectEqual(@as(usize, 1), reload_after_barrier);
        const new_term = f.instConst(f.blockConst(bb_new).terminator().?);
        for (f.extraInsts(new_term.data.jmp.args)) |arg| {
            try testing.expect(arg != c1);
        }
    }
}

test "Wave I4: constant br_table jump-threading on i1 block param (socket_putmessage pattern)" {
    const gpa = testing.allocator;
    const t64: ir.TargetConfig = .{ .ptr_bits = 64, .endian = .little };

    var f = Func.init("i4_socket_putmessage_i1_br_table", t64);
    defer f.deinit(gpa);
    try f.addRetType(gpa, .i32);

    const bb0 = try f.addBlock(gpa);
    const bb_disp = try f.addBlock(gpa);
    const bb_unreach = try f.addBlock(gpa);
    const bb_s0 = try f.addBlock(gpa);
    const bb_s1 = try f.addBlock(gpa);
    const bb_ok = try f.addBlock(gpa);

    const fail_cond = try f.addBlockParam(gpa, bb0, .i1);
    const c0_i1 = try f.addIconst(gpa, bb0, .i1, 0);
    const c1_i1 = try f.addIconst(gpa, bb0, .i1, 1);
    const c0_i32 = try f.addIconst(gpa, bb0, .i32, 0);
    const cm1_i32 = try f.addIconst(gpa, bb0, .i32, 0xffff_ffff);
    _ = try f.addJmp(gpa, bb0, bb_disp, &.{c0_i1});

    const state_p = try f.addBlockParam(gpa, bb_disp, .i1);
    _ = try f.addBrTable(gpa, bb_disp, state_p, bb_unreach, &.{}, &.{
        .{ .lo = 0, .hi = 0, .target = bb_s0, .args = &.{} },
        .{ .lo = 1, .hi = 1, .target = bb_s1, .args = &.{} },
    });
    _ = try f.appendInst(gpa, bb_unreach, .unreach, .void, .{ .none = {} });
    _ = try f.addBrIf(gpa, bb_s0, fail_cond, bb_disp, &.{c1_i1}, bb_ok, &.{});
    _ = try f.addRet(gpa, bb_ok, &.{c0_i32});
    _ = try f.addRet(gpa, bb_s1, &.{cm1_i32});

    const stats = try simplify_cfg.run(gpa, &f);
    try verify_mod.verify(gpa, &f);
    try testing.expect(stats.jumps_threaded >= 2);
    // `br_table` and `unreach` MUST be completely gone!
    for (f.blocks.items) |*blk| {
        for (blk.insts.items) |iid| {
            const op = f.instConst(iid).op;
            try testing.expect(op != .br_table);
            try testing.expect(op != .unreach);
        }
    }

    try testing.expectEqual(eval_mod.EvalResult{ .ok = 0 }, eval_mod.evalSsaFunc(&f, &.{0}));
    try testing.expectEqual(eval_mod.EvalResult{ .ok = 0xffff_ffff }, eval_mod.evalSsaFunc(&f, &.{1}));
}

test "Wave I4: mach_licm eliminates dead 0-use is_remat defs after localization & on loop-free VFunc" {
    const gpa = testing.allocator;
    const target_desc: mach.TargetDesc = .{
        .gp_allocatable = 0b1111_1111,
        .fp_allocatable = 0b1111,
        .gp_caller_saved = 0b0000_1111,
        .gp_callee_saved = 0b1111_0000,
        .fp_caller_saved = 0b1111,
        .fp_callee_saved = 0,
        .scratch_gp = mach.PhysReg.fromIndex(8),
        .scratch_fp = mach.PhysReg.fromIndex(4),
    };

    // 1. ResourceOwnerEnlarge pattern: function has a call in `bb_cold`, 64-bit constant
    //    `v_const` defined in `bb0`, localized by `mach_licm` Step 6 into loop preheader `bb_pre`.
    //    After localization, the original dead `v_const` def in `bb0` MUST be deleted!
    {
        var vf = mach.VFunc.init("i4_dead_remat_after_loc", target_desc);
        defer vf.deinit(gpa);

        const bb0 = try vf.addBlock(gpa);
        const bb_cold = try vf.addBlock(gpa);
        const bb_pre = try vf.addBlock(gpa);
        const bb_loop = try vf.addBlock(gpa);
        const bb_exit = try vf.addBlock(gpa);

        const v_arg = try vf.addVReg(gpa, .gp, 8);
        const v_const = try vf.addVReg(gpa, .gp, 8);
        const v_res = try vf.addVReg(gpa, .gp, 8);

        _ = try vf.appendInst(gpa, bb0, 1, &.{.{ .vreg = v_arg, .kind = .def }}, .{});
        const orig_const_iid = try vf.appendInst(gpa, bb0, 2, &.{.{ .vreg = v_const, .kind = .def }}, .{
            .flags = .{ .is_remat = true, .is_hoistable = true },
            .payload = 42,
        });
        _ = try vf.appendInst(gpa, bb0, 9, &.{.{ .vreg = v_arg, .kind = .use }}, .{ .flags = .{ .is_terminator = true } });
        try vf.addEdge(gpa, bb0, bb_cold, &.{});
        try vf.addEdge(gpa, bb0, bb_pre, &.{});

        _ = try vf.appendInst(gpa, bb_cold, 10, &.{}, .{ .flags = .{ .is_call = true } });
        _ = try vf.appendInst(gpa, bb_cold, 11, &.{}, .{ .flags = .{ .is_terminator = true } });
        try vf.addEdge(gpa, bb_cold, bb_exit, &.{});

        _ = try vf.appendInst(gpa, bb_pre, 11, &.{}, .{ .flags = .{ .is_terminator = true } });
        try vf.addEdge(gpa, bb_pre, bb_loop, &.{});

        _ = try vf.appendInst(gpa, bb_loop, 3, &.{
            .{ .vreg = v_res, .kind = .def },
            .{ .vreg = v_arg, .kind = .use },
            .{ .vreg = v_const, .kind = .use },
        }, .{});
        _ = try vf.appendInst(gpa, bb_loop, 9, &.{.{ .vreg = v_res, .kind = .use }}, .{ .flags = .{ .is_terminator = true } });
        try vf.addEdge(gpa, bb_loop, bb_loop, &.{});
        try vf.addEdge(gpa, bb_loop, bb_exit, &.{});

        _ = try vf.appendInst(gpa, bb_exit, 12, &.{}, .{ .flags = .{ .is_ret = true, .is_terminator = true } });

        _ = try mach_licm.run(gpa, &vf);

        // `orig_const_iid` MUST be deleted from `bb0`, while `bb_pre` holds the localized clone!
        for (vf.blockConst(bb0).insts.items) |iid| {
            try testing.expect(iid != orig_const_iid);
        }
        var pre_const_count: usize = 0;
        for (vf.blockConst(bb_pre).insts.items) |iid| {
            if (vf.insts.items[iid.index()].arch_op == 2) pre_const_count += 1;
        }
        try testing.expectEqual(@as(usize, 1), pre_const_count);
    }

    // 2. Loop-free `VFunc` with dead 0-use `is_remat` def + live 1-use `is_remat` def:
    //    dead def MUST be removed, live def MUST stay!
    {
        var vf = mach.VFunc.init("i4_dead_remat_loop_free", target_desc);
        defer vf.deinit(gpa);
        const bb0 = try vf.addBlock(gpa);
        const v_dead = try vf.addVReg(gpa, .gp, 8);
        const v_live = try vf.addVReg(gpa, .gp, 8);
        const dead_iid = try vf.appendInst(gpa, bb0, 2, &.{.{ .vreg = v_dead, .kind = .def }}, .{
            .flags = .{ .is_remat = true },
        });
        const live_iid = try vf.appendInst(gpa, bb0, 2, &.{.{ .vreg = v_live, .kind = .def }}, .{
            .flags = .{ .is_remat = true },
        });
        _ = try vf.appendInst(gpa, bb0, 12, &.{.{ .vreg = v_live, .kind = .use }}, .{ .flags = .{ .is_ret = true, .is_terminator = true } });

        _ = try mach_licm.run(gpa, &vf);

        var saw_dead = false;
        var saw_live = false;
        for (vf.blockConst(bb0).insts.items) |iid| {
            if (iid == dead_iid) saw_dead = true;
            if (iid == live_iid) saw_live = true;
        }
        try testing.expect(!saw_dead);
        try testing.expect(saw_live);
    }
}

test "Wave I5: tailMergeIdenticalBlocks collapses switch arms, multi-block chains, and respects safety guards" {
    const gpa = testing.allocator;
    const t64: ir.TargetConfig = .{ .ptr_bits = 64, .endian = .little };
    const sysv_cc: u8 = @backingInt(std.builtin.CallingConvention.Tag.x86_64_sysv);

    // 1. Switch (`br_table`) with 6 identical arms doing `load(node+0x18) -> call_indirect(walker, v, ctx) -> ret`
    //    and 1 distinct arm (`0x20`) -> MUST collapse the 6 identical arms into 1 canonical block!
    {
        var f = ir.Func.init("i5_switch_arm_merge", t64);
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        try f.addRetType(gpa, .i8);

        const bb0 = try f.addBlock(gpa);
        const bb_def = try f.addBlock(gpa);
        const tag = try f.addBlockParam(gpa, bb0, .i32);
        const node = try f.addBlockParam(gpa, bb0, .ptr);
        const walker = try f.addBlockParam(gpa, bb0, .ptr);
        const ctx = try f.addBlockParam(gpa, bb0, .ptr);
        const c0_8 = try f.addIconst(gpa, bb0, .i8, 0);

        var arms: [7]ir.BlockId = undefined;
        var cases: [7]ir.Func.SwitchCaseInput = undefined;
        for (0..7) |i| {
            const ab = try f.addBlock(gpa);
            arms[i] = ab;
            const off_val: u64 = if (i < 6) 0x18 else 0x20;
            const c_off = try f.addIconst(gpa, ab, .i64, off_val);
            const fld_p = try f.appendInst(gpa, ab, .ptr_add, .ptr, .{ .bin = .{ .a = node, .b = c_off } });
            const child = try f.appendInst(gpa, ab, .load, .ptr, .{ .load = .{ .ptr = fld_p, .off = 0, .flags = ir.MemFlags.fromAlign(8) } });
            const r = try f.appendInst(gpa, ab, .call_indirect, .i8, .{ .call = .{
                .args = try f.addInstList(gpa, &.{ walker, child, ctx }),
                .sym_kind = .nav,
                .sym_id = 0,
                .cc = sysv_cc,
            } });
            _ = try f.addRet(gpa, ab, &.{r});
            cases[i] = .{ .lo = i, .hi = i, .target = ab, .args = &.{} };
        }
        _ = try f.addBrTable(gpa, bb0, tag, bb_def, &.{}, &cases);
        _ = try f.addRet(gpa, bb_def, &.{c0_8});

        try verify_mod.verify(gpa, &f);
        try testing.expectEqual(@as(usize, 9), f.blocks.items.len);

        const st = try simplify_cfg.run(gpa, &f);
        try verify_mod.verify(gpa, &f);
        try testing.expect(st.changedAny());
        // `bb0`, `bb_def`, 1 canonical `0x18` arm, 1 distinct `0x20` arm => 4 blocks (was 9)!
        try testing.expectEqual(@as(usize, 4), f.blocks.items.len);
    }

    // 2. Multi-block identical tail chains (`br_table` with 3 arms, each:
    //    `step1: load(+0x20) -> call -> br_if(r, ret1, step2)` -> `step2: load(+0x28) -> call -> ret`)
    //    MUST collapse bottom-up in fixpoint: 3 `step2` -> 1 AND 3 `step1` -> 1!
    {
        var f = ir.Func.init("i5_multiblock_chain_merge", t64);
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        try f.addRetType(gpa, .i8);

        const bb0 = try f.addBlock(gpa);
        const bb_def = try f.addBlock(gpa);
        const bb_ret1 = try f.addBlock(gpa);
        const tag = try f.addBlockParam(gpa, bb0, .i32);
        const node = try f.addBlockParam(gpa, bb0, .ptr);
        const walker = try f.addBlockParam(gpa, bb0, .ptr);
        const ctx = try f.addBlockParam(gpa, bb0, .ptr);
        const c0_8 = try f.addIconst(gpa, bb0, .i8, 0);
        const c1_8 = try f.addIconst(gpa, bb0, .i8, 1);

        var cases: [3]ir.Func.SwitchCaseInput = undefined;
        for (0..3) |i| {
            const s1 = try f.addBlock(gpa);
            const s2 = try f.addBlock(gpa);
            const child1 = try f.appendInst(gpa, s1, .load, .ptr, .{ .load = .{ .ptr = node, .off = 0x20, .flags = ir.MemFlags.fromAlign(8) } });
            const r1 = try f.appendInst(gpa, s1, .call_indirect, .i8, .{ .call = .{
                .args = try f.addInstList(gpa, &.{ walker, child1, ctx }),
                .sym_kind = .nav,
                .sym_id = 0,
                .cc = sysv_cc,
            } });
            const nz = try f.appendInst(gpa, s1, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = r1, .b = c0_8 } });
            _ = try f.addBrIf(gpa, s1, nz, bb_ret1, &.{}, s2, &.{});

            const child2 = try f.appendInst(gpa, s2, .load, .ptr, .{ .load = .{ .ptr = node, .off = 0x28, .flags = ir.MemFlags.fromAlign(8) } });
            const r2 = try f.appendInst(gpa, s2, .call_indirect, .i8, .{ .call = .{
                .args = try f.addInstList(gpa, &.{ walker, child2, ctx }),
                .sym_kind = .nav,
                .sym_id = 0,
                .cc = sysv_cc,
            } });
            _ = try f.addRet(gpa, s2, &.{r2});

            cases[i] = .{ .lo = i, .hi = i, .target = s1, .args = &.{} };
        }
        _ = try f.addBrTable(gpa, bb0, tag, bb_def, &.{}, &cases);
        _ = try f.addRet(gpa, bb_def, &.{c0_8});
        _ = try f.addRet(gpa, bb_ret1, &.{c1_8});

        try verify_mod.verify(gpa, &f);
        try testing.expectEqual(@as(usize, 9), f.blocks.items.len);

        _ = try simplify_cfg.run(gpa, &f);
        try verify_mod.verify(gpa, &f);
        // `bb0`, `bb_def`, `bb_ret1`, 1 canonical `s1`, 1 canonical `s2` => 5 blocks (was 9)!
        try testing.expectEqual(@as(usize, 5), f.blocks.items.len);
    }

    // 3. Negative guard: escaping SSA def in block A used by dominated successor MUST NOT merge!
    {
        var f = ir.Func.init("i5_escaping_def_no_merge", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const bb_a = try f.addBlock(gpa);
        const bb_b = try f.addBlock(gpa);
        const bb_a2 = try f.addBlock(gpa);
        const bb_b2 = try f.addBlock(gpa);
        const cond = try f.addBlockParam(gpa, bb0, .i1);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);

        _ = try f.addBrIf(gpa, bb0, cond, bb_a, &.{}, bb_b, &.{});

        const la = try f.appendInst(gpa, bb_a, .load, .i64, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(8) } });
        _ = try f.addJmp(gpa, bb_a, bb_a2, &.{});
        const xa = try f.appendInst(gpa, bb_a2, .add, .i64, .{ .bin = .{ .a = la, .b = c1 } });
        _ = try f.addRet(gpa, bb_a2, &.{xa});

        const lb = try f.appendInst(gpa, bb_b, .load, .i64, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(8) } });
        _ = lb;
        _ = try f.addJmp(gpa, bb_b, bb_b2, &.{});
        _ = try f.addRet(gpa, bb_b2, &.{c1});

        try verify_mod.verify(gpa, &f);
        _ = try simplify_cfg.run(gpa, &f);
        try verify_mod.verify(gpa, &f);
    }

    // 4. Negative guard: volatile vs non-volatile load MUST NOT merge!
    {
        var f = ir.Func.init("i5_volatile_no_merge", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const bb_a = try f.addBlock(gpa);
        const bb_b = try f.addBlock(gpa);
        const cond = try f.addBlockParam(gpa, bb0, .i1);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        _ = try f.addBrIf(gpa, bb0, cond, bb_a, &.{}, bb_b, &.{});

        var vf = ir.MemFlags.fromAlign(8);
        vf.is_volatile = true;
        const la = try f.appendInst(gpa, bb_a, .load, .i64, .{ .load = .{ .ptr = p, .off = 0, .flags = vf } });
        _ = try f.addRet(gpa, bb_a, &.{la});

        const lb = try f.appendInst(gpa, bb_b, .load, .i64, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(8) } });
        _ = try f.addRet(gpa, bb_b, &.{lb});

        try verify_mod.verify(gpa, &f);
        _ = try simplify_cfg.run(gpa, &f);
        try verify_mod.verify(gpa, &f);
        try testing.expectEqual(@as(usize, 3), f.blocks.items.len);
    }

    // 5. Negative guard: GPU barrier blocks MUST NOT merge!
    {
        var f = ir.Func.init("i5_gpu_barrier_no_merge", t64);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const bb_a = try f.addBlock(gpa);
        const bb_b = try f.addBlock(gpa);
        const cond = try f.addBlockParam(gpa, bb0, .i1);
        _ = try f.addBrIf(gpa, bb0, cond, bb_a, &.{}, bb_b, &.{});
        _ = try f.appendInst(gpa, bb_a, .gpu_barrier, .void, .{ .gpu_barrier = .workgroup });
        _ = try f.addRet(gpa, bb_a, &.{});
        _ = try f.appendInst(gpa, bb_b, .gpu_barrier, .void, .{ .gpu_barrier = .workgroup });
        _ = try f.addRet(gpa, bb_b, &.{});

        try verify_mod.verify(gpa, &f);
        _ = try simplify_cfg.run(gpa, &f);
        try verify_mod.verify(gpa, &f);
        try testing.expectEqual(@as(usize, 3), f.blocks.items.len);
    }
}

test "Wave I5: recognizeZeroFillLoops lowers aligned/unaligned/guarded/unguarded loops soundly and rejects unsafe loops" {
    const gpa = testing.allocator;
    const t64: ir.TargetConfig = .{ .ptr_bits = 64, .endian = .little };

    // Helper building a rotated `while (p < end) { *p = 0; p += stride; }` function:
    //   `fn(start: ptr, end: ptr) -> void`
    const buildGuardedZeroLoop = struct {
        fn build(
            alloc: std.mem.Allocator,
            stride: u64,
            store_ty: ir.ScalarType,
            store_val: u64,
            is_volatile: bool,
            include_preheader_guard: bool,
            include_interior_load: bool,
        ) !ir.Func {
            var f = ir.Func.init("i5_zero_loop", t64);
            errdefer f.deinit(alloc);
            const bb0 = try f.addBlock(alloc);
            const bb_loop = try f.addBlock(alloc);
            const bb_exit = try f.addBlock(alloc);

            const start_p = try f.addBlockParam(alloc, bb0, .ptr);
            const end_p = try f.addBlockParam(alloc, bb0, .ptr);
            const c_stride = try f.addIconst(alloc, bb0, .i64, stride);
            const c_val = try f.addIconst(alloc, bb0, store_ty, store_val);
            const end_i = try f.appendInst(alloc, bb0, .ptr_to_int, .i64, .{ .un = .{ .a = end_p } });
            if (include_preheader_guard) {
                const start_i = try f.appendInst(alloc, bb0, .ptr_to_int, .i64, .{ .un = .{ .a = start_p } });
                const pre_lt = try f.appendInst(alloc, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = start_i, .b = end_i } });
                _ = try f.addBrIf(alloc, bb0, pre_lt, bb_loop, &.{start_p}, bb_exit, &.{});
            } else {
                _ = try f.addJmp(alloc, bb0, bb_loop, &.{start_p});
            }

            const p = try f.addBlockParam(alloc, bb_loop, .ptr);
            if (include_interior_load) {
                _ = try f.appendInst(alloc, bb_loop, .load, .i64, .{ .load = .{ .ptr = end_p, .off = 0, .flags = ir.MemFlags.fromAlign(8) } });
            }
            var flags = ir.MemFlags.fromAlign(@intCast(stride));
            flags.is_volatile = is_volatile;
            _ = try f.appendInst(alloc, bb_loop, .store, .void, .{ .store = .{ .ptr = p, .val = c_val, .off = 0, .flags = flags } });
            const p_next = try f.appendInst(alloc, bb_loop, .ptr_add, .ptr, .{ .bin = .{ .a = p, .b = c_stride } });
            const p_next_i = try f.appendInst(alloc, bb_loop, .ptr_to_int, .i64, .{ .un = .{ .a = p_next } });
            const loop_lt = try f.appendInst(alloc, bb_loop, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = p_next_i, .b = end_i } });
            _ = try f.addBrIf(alloc, bb_loop, loop_lt, bb_loop, &.{p_next}, bb_exit, &.{});

            _ = try f.addRet(alloc, bb_exit, &.{});
            try verify_mod.verify(alloc, &f);
            return f;
        }
    }.build;

    // 1. Guarded `while (p < end)` stride=8: aligned 64B, unaligned 13B -> 16B, and start >= end -> 0B!
    {
        var f = try buildGuardedZeroLoop(gpa, 8, .i64, 0, false, true, false);
        defer f.deinit(gpa);
        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);

        const folded = try licm.recognizeZeroFillLoops(gpa, &f, &cfg);
        try testing.expectEqual(@as(u32, 1), folded);
        try verify_mod.verify(gpa, &f);
        _ = try simplify_cfg.run(gpa, &f);
        try verify_mod.verify(gpa, &f);

        var saw_memset = false;
        for (f.blocks.items) |*blk| {
            for (blk.insts.items) |iid| {
                const op = f.instConst(iid).op;
                try testing.expect(op != .store);
                if (op == .memset) saw_memset = true;
            }
        }
        try testing.expect(saw_memset);

        // Runtime semantics via `eval_mod`:
        // 1a. Aligned 64 bytes: buf[0..64] == 0, buf[64..72] == 0xAA.
        var buf: [80]u8 align(8) = @splat(0xAA);
        _ = eval_mod.evalSsaFunc(&f, &.{ @intFromPtr(&buf[0]), @intFromPtr(&buf[64]) });
        for (buf[0..64]) |b| try testing.expectEqual(@as(u8, 0), b);
        for (buf[64..80]) |b| try testing.expectEqual(@as(u8, 0xAA), b);

        // 1b. Unaligned `end - start = 13` with `stride = 8`: MUST write 16 bytes (NOT 13)!
        @memset(&buf, 0xBB);
        _ = eval_mod.evalSsaFunc(&f, &.{ @intFromPtr(&buf[0]), @intFromPtr(&buf[13]) });
        for (buf[0..16]) |b| try testing.expectEqual(@as(u8, 0), b);
        for (buf[16..32]) |b| try testing.expectEqual(@as(u8, 0xBB), b);

        // 1c. `start == end` and `start > end`: MUST write 0 bytes!
        @memset(&buf, 0xCC);
        _ = eval_mod.evalSsaFunc(&f, &.{ @intFromPtr(&buf[16]), @intFromPtr(&buf[16]) });
        for (buf[0..32]) |b| try testing.expectEqual(@as(u8, 0xCC), b);
        _ = eval_mod.evalSsaFunc(&f, &.{ @intFromPtr(&buf[24]), @intFromPtr(&buf[16]) });
        for (buf[0..32]) |b| try testing.expectEqual(@as(u8, 0xCC), b);
    }

    // 2. Unguarded `do { *p = 0; p += 8; } while (p < end)`:
    //    `start >= end` MUST write exactly 8 bytes (`stride`), NEVER underflow `end - start`!
    {
        var f = try buildGuardedZeroLoop(gpa, 8, .i64, 0, false, false, false);
        defer f.deinit(gpa);
        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);

        const folded = try licm.recognizeZeroFillLoops(gpa, &f, &cfg);
        try testing.expectEqual(@as(u32, 1), folded);
        try verify_mod.verify(gpa, &f);

        var buf: [32]u8 align(8) = @splat(0xDD);
        _ = eval_mod.evalSsaFunc(&f, &.{ @intFromPtr(&buf[8]), @intFromPtr(&buf[8]) });
        for (buf[0..8]) |b| try testing.expectEqual(@as(u8, 0xDD), b);
        for (buf[8..16]) |b| try testing.expectEqual(@as(u8, 0), b);
        for (buf[16..32]) |b| try testing.expectEqual(@as(u8, 0xDD), b);

        @memset(&buf, 0xEE);
        _ = eval_mod.evalSsaFunc(&f, &.{ @intFromPtr(&buf[16]), @intFromPtr(&buf[8]) });
        for (buf[0..16]) |b| try testing.expectEqual(@as(u8, 0xEE), b);
        for (buf[16..24]) |b| try testing.expectEqual(@as(u8, 0), b);
        for (buf[24..32]) |b| try testing.expectEqual(@as(u8, 0xEE), b);
    }

    // 3. Negative guards: volatile store, stride != store_bytes, non-zero value, interior load -> MUST NOT fold!
    {
        var f_vol = try buildGuardedZeroLoop(gpa, 8, .i64, 0, true, true, false);
        defer f_vol.deinit(gpa);
        var cfg_vol = try cfg_mod.Cfg.compute(gpa, &f_vol);
        defer cfg_vol.deinit(gpa);
        try testing.expectEqual(@as(u32, 0), try licm.recognizeZeroFillLoops(gpa, &f_vol, &cfg_vol));

        var f_mis = try buildGuardedZeroLoop(gpa, 8, .i32, 0, false, true, false);
        defer f_mis.deinit(gpa);
        var cfg_mis = try cfg_mod.Cfg.compute(gpa, &f_mis);
        defer cfg_mis.deinit(gpa);
        try testing.expectEqual(@as(u32, 0), try licm.recognizeZeroFillLoops(gpa, &f_mis, &cfg_mis));

        var f_nz = try buildGuardedZeroLoop(gpa, 8, .i64, 1, false, true, false);
        defer f_nz.deinit(gpa);
        var cfg_nz = try cfg_mod.Cfg.compute(gpa, &f_nz);
        defer cfg_nz.deinit(gpa);
        try testing.expectEqual(@as(u32, 0), try licm.recognizeZeroFillLoops(gpa, &f_nz, &cfg_nz));

        var f_ld = try buildGuardedZeroLoop(gpa, 8, .i64, 0, false, true, true);
        defer f_ld.deinit(gpa);
        var cfg_ld = try cfg_mod.Cfg.compute(gpa, &f_ld);
        defer cfg_ld.deinit(gpa);
        try testing.expectEqual(@as(u32, 0), try licm.recognizeZeroFillLoops(gpa, &f_ld, &cfg_ld));
    }

    // 4. Neon R1 Finding 2: trapping `float_to_int_s` and Darwin `tls_addr` inside zero-fill
    //    loop MUST NOT be silently deleted!
    {
        for ([_]ir.Opcode{ .float_to_int_s, .tls_addr }) |trapping_op| {
            var f = ir.Func.init("i5_zero_loop_trapping_guard", t64);
            defer f.deinit(gpa);
            const bb0 = try f.addBlock(gpa);
            const bb_loop = try f.addBlock(gpa);
            const bb_exit = try f.addBlock(gpa);

            const start_p = try f.addBlockParam(gpa, bb0, .ptr);
            const end_p = try f.addBlockParam(gpa, bb0, .ptr);
            const fval = try f.addBlockParam(gpa, bb0, .f64);
            const c8 = try f.addIconst(gpa, bb0, .i64, 8);
            const c0 = try f.addIconst(gpa, bb0, .i64, 0);
            const end_i = try f.appendInst(gpa, bb0, .ptr_to_int, .i64, .{ .un = .{ .a = end_p } });
            _ = try f.addJmp(gpa, bb0, bb_loop, &.{start_p});

            const p = try f.addBlockParam(gpa, bb_loop, .ptr);
            if (trapping_op == .float_to_int_s) {
                _ = try f.appendInst(gpa, bb_loop, .float_to_int_s, .i64, .{ .un = .{ .a = fval } });
            } else {
                _ = try f.appendInst(gpa, bb_loop, .tls_addr, .ptr, .{ .sym = .{ .kind = .nav, .id = 1 } });
            }
            _ = try f.appendInst(gpa, bb_loop, .store, .void, .{ .store = .{ .ptr = p, .val = c0, .off = 0, .flags = ir.MemFlags.fromAlign(8) } });
            const p_next = try f.appendInst(gpa, bb_loop, .ptr_add, .ptr, .{ .bin = .{ .a = p, .b = c8 } });
            const p_next_i = try f.appendInst(gpa, bb_loop, .ptr_to_int, .i64, .{ .un = .{ .a = p_next } });
            const loop_lt = try f.appendInst(gpa, bb_loop, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = p_next_i, .b = end_i } });
            _ = try f.addBrIf(gpa, bb_loop, loop_lt, bb_loop, &.{p_next}, bb_exit, &.{});
            _ = try f.addRet(gpa, bb_exit, &.{});
            try verify_mod.verify(gpa, &f);

            var cfg = try cfg_mod.Cfg.compute(gpa, &f);
            defer cfg.deinit(gpa);
            try testing.expectEqual(@as(u32, 0), try licm.recognizeZeroFillLoops(gpa, &f, &cfg));
        }
    }

    // 5. Neon R1 Finding 3: `eval.zig` narrow `ptr_to_int` (`.ptr -> .i8` and `.ptr -> .i32`) masks to dest width!
    {
        var f = ir.Func.init("i5_narrow_ptr_to_int_eval", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i8);
        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const low8 = try f.appendInst(gpa, bb0, .ptr_to_int, .i8, .{ .un = .{ .a = p } });
        _ = try f.addRet(gpa, bb0, &.{low8});
        try verify_mod.verify(gpa, &f);
        const r = eval_mod.evalSsaFunc(&f, &.{0x1234_5678_9abc_de42});
        try testing.expectEqual(eval_mod.EvalResult{ .ok = 0x42 }, r);
    }

    // 6. `mach_licm.sinkRematConstants`: sinks a `mov_imm` defined before loop1 whose only use
    //    is an edge arg in loop2's preheader into loop2's preheader (and NEVER into a loop body!).
    {
        const target_desc: mach.TargetDesc = .{
            .gp_allocatable = 0b0000_0000_0011_1111,
            .fp_allocatable = 0b0000_0000_0000_1111,
            .gp_caller_saved = 0b0000_0000_0000_0111,
            .gp_callee_saved = 0b0000_0000_0011_1000,
            .fp_caller_saved = 0b0000_0000_0000_1111,
            .fp_callee_saved = 0,
            .scratch_gp = mach.PhysReg.fromIndex(6),
            .scratch_fp = mach.PhysReg.fromIndex(4),
        };
        var vf = mach.VFunc.init("i5_sink_remat_const", target_desc);
        defer vf.deinit(gpa);
        const bb0 = try vf.addBlock(gpa);
        const bb_loop1 = try vf.addBlock(gpa);
        const bb_pre2 = try vf.addBlock(gpa);
        const bb_loop2 = try vf.addBlock(gpa);
        const bb_exit = try vf.addBlock(gpa);

        const v_zero = try vf.addVReg(gpa, .gp, 8);
        const v_loop_c = try vf.addVReg(gpa, .gp, 8);
        const v_p2 = try vf.addBlockParam(gpa, bb_loop2, .gp, 8);
        const v_out = try vf.addVReg(gpa, .gp, 8);

        // Mirror real x86_64 `mov_imm(0)`: `is_remat = true, is_hoistable = false`!
        const zero_iid = try vf.appendInst(gpa, bb0, 2, &.{.{ .vreg = v_zero, .kind = .def }}, .{
            .flags = .{ .is_remat = true, .is_hoistable = false },
        });
        const loopc_iid = try vf.appendInst(gpa, bb0, 2, &.{.{ .vreg = v_loop_c, .kind = .def }}, .{
            .flags = .{ .is_remat = true, .is_hoistable = false },
        });
        _ = try vf.appendInst(gpa, bb0, 11, &.{}, .{ .flags = .{ .is_terminator = true } });
        try vf.addEdge(gpa, bb0, bb_loop1, &.{});

        _ = try vf.appendInst(gpa, bb_loop1, 3, &.{
            .{ .vreg = v_out, .kind = .def },
            .{ .vreg = v_loop_c, .kind = .use },
        }, .{});
        _ = try vf.appendInst(gpa, bb_loop1, 9, &.{.{ .vreg = v_out, .kind = .use }}, .{ .flags = .{ .is_terminator = true } });
        try vf.addEdge(gpa, bb_loop1, bb_loop1, &.{});
        try vf.addEdge(gpa, bb_loop1, bb_pre2, &.{});

        _ = try vf.appendInst(gpa, bb_pre2, 11, &.{}, .{ .flags = .{ .is_terminator = true } });
        try vf.addEdge(gpa, bb_pre2, bb_loop2, &.{v_zero});

        _ = try vf.appendInst(gpa, bb_loop2, 9, &.{.{ .vreg = v_p2, .kind = .use }}, .{ .flags = .{ .is_terminator = true } });
        try vf.addEdge(gpa, bb_loop2, bb_loop2, &.{v_p2});
        try vf.addEdge(gpa, bb_loop2, bb_exit, &.{});

        _ = try vf.appendInst(gpa, bb_exit, 12, &.{}, .{ .flags = .{ .is_ret = true, .is_terminator = true } });

        _ = try mach_licm.run(gpa, &vf);

        // `zero_iid` MUST have sunk out of `bb0` into `bb_pre2` (index 0)!
        for (vf.blockConst(bb0).insts.items) |iid| {
            try testing.expect(iid != zero_iid);
        }
        try testing.expectEqual(zero_iid, vf.blockConst(bb_pre2).insts.items[0]);
        // `loopc_iid` is used INSIDE `bb_loop1` -> MUST NOT sink into `bb_loop1`!
        for (vf.blockConst(bb_loop1).insts.items) |iid| {
            try testing.expect(iid != loopc_iid);
        }
    }
}

test "Wave I6: func_cache cold_split_idx round-trip, corruption guards, and block is_cold keying" {
    const gpa = testing.allocator;

    // 1. Format version bumped to >= 47 for cold_split_idx wire field and is_cold keying.
    try testing.expect(func_cache.CACHE_FORMAT_VERSION >= 47);

    // 2. Round-trip with non-null `cold_split_idx` and with `null`.
    const tags = [_]u8{ 1, 2, 3, 4, 5, 6, 7, 8 };
    const ops = [_]u8{ 0, 0, 0, 0, 0, 0, 0, 0 };
    const data: [8][func_cache.INST_DATA_WIRE_SIZE]u8 = @splat(@splat(0));
    const blob_split: func_cache.CachedMirBlob = .{
        .total_stack_bytes = 32,
        .cold_split_idx = 3,
        .tags = @constCast(&tags),
        .ops = @constCast(&ops),
        .data = @constCast(&data),
        .extra = &.{},
        .table = &.{},
        .patches = &.{},
    };
    const wire_split = try func_cache.serialize(gpa, &blob_split);
    defer gpa.free(wire_split);
    var rt_split = (try func_cache.deserialize(gpa, wire_split, 0, 0)) orelse return error.TestUnexpectedResult;
    defer rt_split.deinit(gpa);
    try testing.expectEqual(@as(?u32, 3), rt_split.cold_split_idx);
    try testing.expectEqual(@as(u32, 32), rt_split.total_stack_bytes);

    const blob_none: func_cache.CachedMirBlob = .{
        .total_stack_bytes = 16,
        .cold_split_idx = null,
        .tags = @constCast(&tags),
        .ops = @constCast(&ops),
        .data = @constCast(&data),
        .extra = &.{},
        .table = &.{},
        .patches = &.{},
    };
    const wire_none = try func_cache.serialize(gpa, &blob_none);
    defer gpa.free(wire_none);
    var rt_none = (try func_cache.deserialize(gpa, wire_none, 0, 0)) orelse return error.TestUnexpectedResult;
    defer rt_none.deinit(gpa);
    try testing.expectEqual(@as(?u32, null), rt_none.cold_split_idx);

    // 3. Corruption guards: `cold_split_idx == 0` or `>= inst_count` must be rejected (with valid hash).
    for ([_]u32{ 0, 8, 99 }) |bad_split| {
        const bad_blob: func_cache.CachedMirBlob = .{
            .total_stack_bytes = 16,
            .cold_split_idx = bad_split,
            .tags = @constCast(&tags),
            .ops = @constCast(&ops),
            .data = @constCast(&data),
            .extra = &.{},
            .table = &.{},
            .patches = &.{},
        };
        const bad_wire = try func_cache.serialize(gpa, &bad_blob);
        defer gpa.free(bad_wire);
        try testing.expectEqual(@as(?func_cache.CachedMirBlob, null), try func_cache.deserialize(gpa, bad_wire, 0, 0));
    }

    // 4. `ir.Block.is_cold` must distinguish cache keys in `computeKey`.
    const t64: ir.TargetConfig = .{ .ptr_bits = 64, .endian = .little };
    var f_hot = Func.init("i6_key", t64);
    defer f_hot.deinit(gpa);
    const hb0 = try f_hot.addBlock(gpa);
    _ = try f_hot.addRet(gpa, hb0, &.{});

    var f_cold = Func.init("i6_key", t64);
    defer f_cold.deinit(gpa);
    const cb0 = try f_cold.addBlock(gpa);
    f_cold.blockPtr(cb0).is_cold = true;
    _ = try f_cold.addRet(gpa, cb0, &.{});

    const cfg: func_cache.CacheConfig = .{
        .compiler_version = "test",
        .mir_schema_hash = @splat(0),
        .optimize_mode = .fast,
        .pic = false,
        .strip = true,
        .any_error_tracing = false,
        .allow_jump_table = true,
        .needs_stack_probe = false,
        .arch = .x86_64,
        .os_tag = .linux,
        .abi = .gnu,
        .ofmt = .elf,
        .cpu_features = std.Target.Cpu.Feature.Set.empty,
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
    };
    var k1 = try func_cache.computeKey(gpa, &f_hot, cfg);
    defer k1.deinit(gpa);
    var k2 = try func_cache.computeKey(gpa, &f_cold, cfg);
    defer k2.deinit(gpa);
    try testing.expect(!std.mem.eql(u8, &k1.digest, &k2.digest));

    // 5. Neon R1 #4: `simplify_cfg` tail-merging a hot block into an earlier `is_cold` block
    //    MUST clear `is_cold = false` on the canonical merged block so hot paths aren't split.
    {
        var f = Func.init("i6_r1_tail_merge_clears_cold", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const bb_cold_ret = try f.addBlock(gpa);
        const bb_mid = try f.addBlock(gpa);
        const bb_hot_ret = try f.addBlock(gpa);
        const bb_other = try f.addBlock(gpa);
        f.blockPtr(bb_cold_ret).is_cold = true;

        const c1 = try f.addBlockParam(gpa, bb0, .i1);
        const c2 = try f.addBlockParam(gpa, bb0, .i1);
        const x = try f.addBlockParam(gpa, bb0, .i64);
        _ = try f.addBrIf(gpa, bb0, c1, bb_cold_ret, &.{}, bb_mid, &.{});
        _ = try f.addBrIf(gpa, bb_mid, c2, bb_hot_ret, &.{}, bb_other, &.{});

        const z1 = try f.addIconst(gpa, bb_cold_ret, .i64, 0);
        _ = try f.addRet(gpa, bb_cold_ret, &.{z1});
        const z2 = try f.addIconst(gpa, bb_hot_ret, .i64, 0);
        _ = try f.addRet(gpa, bb_hot_ret, &.{z2});
        _ = try f.addRet(gpa, bb_other, &.{x});

        const stats = try simplify_cfg.run(gpa, &f);
        try testing.expect(stats.returns_merged > 0 or stats.blocks_tail_merged > 0);
        for (f.blocks.items) |blk| {
            try testing.expect(!blk.is_cold);
        }
    }
    {
        var f = Func.init("i6_r1_general_tail_merge_clears_cold", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const bb_cold_arm = try f.addBlock(gpa);
        const bb_mid = try f.addBlock(gpa);
        const bb_hot_arm = try f.addBlock(gpa);
        const bb_other = try f.addBlock(gpa);
        f.blockPtr(bb_cold_arm).is_cold = true;

        const c1 = try f.addBlockParam(gpa, bb0, .i1);
        const c2 = try f.addBlockParam(gpa, bb0, .i1);
        const x = try f.addBlockParam(gpa, bb0, .i64);
        _ = try f.addBrIf(gpa, bb0, c1, bb_cold_arm, &.{}, bb_mid, &.{});
        _ = try f.addBrIf(gpa, bb_mid, c2, bb_hot_arm, &.{}, bb_other, &.{});

        const r1 = try f.addCall(gpa, bb_cold_arm, .i64, .nav, 10, 0, &.{x});
        _ = try f.addRet(gpa, bb_cold_arm, &.{r1});
        const r2 = try f.addCall(gpa, bb_hot_arm, .i64, .nav, 10, 0, &.{x});
        _ = try f.addRet(gpa, bb_hot_arm, &.{r2});
        _ = try f.addRet(gpa, bb_other, &.{x});

        const stats = try simplify_cfg.run(gpa, &f);
        try testing.expect(stats.blocks_tail_merged > 0);
        for (f.blocks.items) |blk| {
            try testing.expect(!blk.is_cold);
        }
    }
}

test "Wave I7: dead non-volatile load DCE, IVSR mul+inv/cold-call, remat movabs CSE, br_table default pruning & cache v48" {
    const gpa = testing.allocator;
    const t64: ir.TargetConfig = .{ .ptr_bits = 64, .endian = .little };

    // 0. Cache format version bumped to >= 48.
    try testing.expect(func_cache.CACHE_FORMAT_VERSION >= 48);

    // 1a. Dead non-volatile, non-atomic `.load` (from arbitrary pointer param) & `.vload_ext` are DCE'd by `gvn.run`,
    //     while `Opcode.hasSideEffects()` stays conservatively `true`.
    {
        try testing.expect(ir.Opcode.load.hasSideEffects());
        try testing.expect(ir.Opcode.vload_ext.hasSideEffects());

        var f = Func.init("i7_dead_nv_load_dce", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const c_m16 = try f.addIconst(gpa, bb0, .i64, @bitCast(@as(i64, -16)));
        const keys_ptr = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = p, .b = c_m16 } });
        const dead_ld = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = keys_ptr, .off = 0, .flags = ir.MemFlags.fromAlign(8) } });
        const dead_vld = try f.appendInst(gpa, bb0, .vload_ext, .v128, .{ .vload_ext = .{
            .src_elem = .i8,
            .dst_elem = .i32,
            .signed = false,
            .flags = ir.MemFlags.fromAlign(1),
            .ptr = p,
            .off = 0,
        } });
        const live_ld = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = p, .off = 8, .flags = ir.MemFlags.fromAlign(8) } });
        try testing.expect(f.instConst(dead_ld).isDeadRemovable());
        try testing.expect(f.instConst(dead_vld).isDeadRemovable());
        try testing.expect(!f.instConst(p).isDeadRemovable());
        _ = try f.addRet(gpa, bb0, &.{live_ld});

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        _ = try gvn.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);

        try testing.expectEqual(ir.BlockId.none, f.instConst(dead_ld).block);
        try testing.expectEqual(ir.BlockId.none, f.instConst(keys_ptr).block);
        try testing.expectEqual(ir.BlockId.none, f.instConst(dead_vld).block);
        try testing.expectEqual(bb0, f.instConst(live_ld).block);
    }

    // 1b. Negative: volatile and atomic `.load` / `.vload_ext` MUST NOT be DCE'd even with 0 uses.
    //     Indirectly used `.load` (via jmp edge arg -> block_param -> ret) MUST NOT be DCE'd.
    {
        var f = Func.init("i7_vol_atomic_and_param_load_preserved", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const bb1 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const vol_ld = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = p, .off = 0, .flags = .{ .is_volatile = true } } });
        const atom_ld = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = p, .off = 8, .flags = .{ .is_atomic = true, .align_log2 = 3 } } });
        const vol_vld = try f.appendInst(gpa, bb0, .vload_ext, .v128, .{ .vload_ext = .{
            .src_elem = .i8,
            .dst_elem = .i32,
            .signed = false,
            .flags = .{ .is_volatile = true },
            .ptr = p,
            .off = 16,
        } });
        const indirect_ld = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = p, .off = 24, .flags = ir.MemFlags.fromAlign(8) } });
        _ = try f.addJmp(gpa, bb0, bb1, &.{indirect_ld});
        const bp = try f.addBlockParam(gpa, bb1, .i64);
        _ = try f.addRet(gpa, bb1, &.{bp});

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        _ = try gvn.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);

        try testing.expectEqual(bb0, f.instConst(vol_ld).block);
        try testing.expectEqual(bb0, f.instConst(atom_ld).block);
        try testing.expectEqual(bb0, f.instConst(vol_vld).block);
        try testing.expectEqual(bb0, f.instConst(indirect_ld).block);
    }

    // 2a. `strengthReduceMulIvs`: loop with COLD call (non-latch-dominating, like `AutoHashMap.grow`)
    //     strength-reduces BOTH `mul(iv, 0x9e3779b1)` and `add(mul(iv, 13), round)` (folding `round` into preheader init).
    {
        var f = Func.init("i7_ivsr_cold_call_and_inv_add", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_cold = try f.addBlock(gpa);
        const bb_latch = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);

        const n = try f.addBlockParam(gpa, bb0, .i64);
        const round = try f.addBlockParam(gpa, bb0, .i64);
        const trigger = try f.addBlockParam(gpa, bb0, .i1);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        const c_hash = try f.addIconst(gpa, bb0, .i64, 0x9e3779b1);
        const c_13 = try f.addIconst(gpa, bb0, .i64, 13);
        _ = try f.addJmp(gpa, bb0, bb_hdr, &.{ c0, c0 });

        const iv = try f.addBlockParam(gpa, bb_hdr, .i64);
        const acc = try f.addBlockParam(gpa, bb_hdr, .i64);
        const m1 = try f.appendInst(gpa, bb_hdr, .mul, .i64, .{ .bin = .{ .a = iv, .b = c_hash } });
        _ = try f.addBrIf(gpa, bb_hdr, trigger, bb_cold, &.{}, bb_latch, &.{});

        _ = try f.addCall(gpa, bb_cold, .void, .nav, 42, 0, &.{m1});
        _ = try f.addJmp(gpa, bb_cold, bb_latch, &.{});

        const m2 = try f.appendInst(gpa, bb_latch, .mul, .i64, .{ .bin = .{ .a = iv, .b = c_13 } });
        const val = try f.appendInst(gpa, bb_latch, .add, .i64, .{ .bin = .{ .a = m2, .b = round } });
        const mix = try f.appendInst(gpa, bb_latch, .bit_xor, .i64, .{ .bin = .{ .a = m1, .b = val } });
        const acc_n = try f.appendInst(gpa, bb_latch, .add, .i64, .{ .bin = .{ .a = acc, .b = mix } });
        const iv_n = try f.appendInst(gpa, bb_latch, .add, .i64, .{ .bin = .{ .a = iv, .b = c1 } });
        const more = try f.appendInst(gpa, bb_latch, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = iv_n, .b = n } });
        _ = try f.addBrIf(gpa, bb_latch, more, bb_hdr, &.{ iv_n, acc_n }, bb_exit, &.{});
        _ = try f.addRet(gpa, bb_exit, &.{acc_n});

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const reduced = try licm.strengthReduceMulIvs(gpa, &f, &cfg);
        try testing.expectEqual(@as(u32, 2), reduced);
        try verify_mod.verify(gpa, &f);

        for (f.blocks.items) |*blk| {
            for (blk.insts.items) |iid| {
                try testing.expect(f.instConst(iid).op != .mul);
            }
        }
        // `round` must be folded into preheader init (zero uses of `round` inside `bb_latch`)!
        for (f.blockConst(bb_latch).insts.items) |iid| {
            const inst = f.instConst(iid);
            if (inst.op == .add) {
                try testing.expect(inst.data.bin.a != round and inst.data.bin.b != round);
            }
        }
        const out = eval_mod.evalSsaFunc(&f, &.{ 11, 777, 0 });
        var expected: u64 = 0;
        for (0..11) |i| {
            expected +%= (i *% 0x9e3779b1) ^ (i *% 13 +% 777);
        }
        try testing.expectEqual(eval_mod.EvalResult{ .ok = expected }, out);
    }

    // 2b. `strengthReduceMulIvs`: runtime non-constant `init` & i32 wrapping overflow & negative step (`sub`).
    {
        var f = Func.init("i7_ivsr_runtime_init_i32_neg_step", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);
        const bb0 = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);
        const start = try f.addBlockParam(gpa, bb0, .i32);
        const count = try f.addBlockParam(gpa, bb0, .i32);
        const c0 = try f.addIconst(gpa, bb0, .i32, 0);
        const c1 = try f.addIconst(gpa, bb0, .i32, 1);
        const c3 = try f.addIconst(gpa, bb0, .i32, 3);
        const c_k = try f.addIconst(gpa, bb0, .i32, 0x9e3779b1);
        _ = try f.addJmp(gpa, bb0, bb_hdr, &.{ start, c0, count });

        const iv = try f.addBlockParam(gpa, bb_hdr, .i32);
        const acc = try f.addBlockParam(gpa, bb_hdr, .i32);
        const rem = try f.addBlockParam(gpa, bb_hdr, .i32);
        const m = try f.appendInst(gpa, bb_hdr, .mul, .i32, .{ .bin = .{ .a = iv, .b = c_k } });
        const acc_n = try f.appendInst(gpa, bb_hdr, .add, .i32, .{ .bin = .{ .a = acc, .b = m } });
        const iv_n = try f.appendInst(gpa, bb_hdr, .sub, .i32, .{ .bin = .{ .a = iv, .b = c3 } });
        const rem_n = try f.appendInst(gpa, bb_hdr, .sub, .i32, .{ .bin = .{ .a = rem, .b = c1 } });
        const more = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = rem_n, .b = c0 } });
        _ = try f.addBrIf(gpa, bb_hdr, more, bb_hdr, &.{ iv_n, acc_n, rem_n }, bb_exit, &.{});
        _ = try f.addRet(gpa, bb_exit, &.{acc_n});

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const reduced = try licm.strengthReduceMulIvs(gpa, &f, &cfg);
        try testing.expectEqual(@as(u32, 1), reduced);
        try verify_mod.verify(gpa, &f);
        // Zero `mul` inside `bb_hdr` (only the preheader `start *% K` in `bb0`)!
        for (f.blockConst(bb_hdr).insts.items) |iid| {
            try testing.expect(f.instConst(iid).op != .mul);
        }
        const out = eval_mod.evalSsaFunc(&f, &.{ 5, 9 });
        var cur: u32 = 5;
        var expected: u32 = 0;
        for (0..9) |_| {
            expected +%= cur *% 0x9e3779b1;
            cur -%= 3;
        }
        try testing.expectEqual(eval_mod.EvalResult{ .ok = expected }, out);
    }

    // 2c. `strengthReduceMulIvs` negative: trivial `lea`/`shl` multipliers {2, 3, 4, 5, 8, 9} MUST NOT be reduced.
    {
        for ([_]u64{ 2, 3, 4, 5, 8, 9 }) |k_val| {
            var f = Func.init("i7_ivsr_skip_lea_k", t64);
            defer f.deinit(gpa);
            try f.addRetType(gpa, .i64);
            const bb0 = try f.addBlock(gpa);
            const bb_hdr = try f.addBlock(gpa);
            const bb_exit = try f.addBlock(gpa);
            const n = try f.addBlockParam(gpa, bb0, .i64);
            const c0 = try f.addIconst(gpa, bb0, .i64, 0);
            const c1 = try f.addIconst(gpa, bb0, .i64, 1);
            const ck = try f.addIconst(gpa, bb0, .i64, k_val);
            _ = try f.addJmp(gpa, bb0, bb_hdr, &.{ c0, c0 });
            const iv = try f.addBlockParam(gpa, bb_hdr, .i64);
            const acc = try f.addBlockParam(gpa, bb_hdr, .i64);
            const m = try f.appendInst(gpa, bb_hdr, .mul, .i64, .{ .bin = .{ .a = iv, .b = ck } });
            const acc_n = try f.appendInst(gpa, bb_hdr, .add, .i64, .{ .bin = .{ .a = acc, .b = m } });
            const iv_n = try f.appendInst(gpa, bb_hdr, .add, .i64, .{ .bin = .{ .a = iv, .b = c1 } });
            const more = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = iv_n, .b = n } });
            _ = try f.addBrIf(gpa, bb_hdr, more, bb_hdr, &.{ iv_n, acc_n }, bb_exit, &.{});
            _ = try f.addRet(gpa, bb_exit, &.{acc_n});

            var cfg = try Cfg.compute(gpa, &f);
            defer cfg.deinit(gpa);
            const reduced = try licm.strengthReduceMulIvs(gpa, &f, &cfg);
            try testing.expectEqual(@as(u32, 0), reduced);
        }
    }

    // 3a. Intra-block duplicate `movabs` (`is_hoistable & is_remat`) CSE in `mach_licm` + `regalloc`:
    //     Two uses of a 64-bit constant across a call-free Wyhash-style diamond in a function with calls
    //     elsewhere localize into a single local VReg / emit at most ONE `movabs` across `bb6 -> {bb13,bb14} -> bb12`!
    {
        const tiny_desc: mach.TargetDesc = .{
            .gp_allocatable = 0b0011_1111, // r0..r5 (6 GP regs)
            .fp_allocatable = 0b0001,
            .gp_caller_saved = 0b0000_1111, // r0..r3
            .gp_callee_saved = 0b0011_0000, // r4..r5
            .fp_caller_saved = 0b0001,
            .fp_callee_saved = 0,
            .scratch_gp = mach.PhysReg.fromIndex(6),
            .scratch_fp = mach.PhysReg.fromIndex(1),
        };
        var vf = mach.VFunc.init("i7_movabs_diamond_cse", tiny_desc);
        defer vf.deinit(gpa);

        const bb0 = try vf.addBlock(gpa);
        const bb_call = try vf.addBlock(gpa);
        const bb_use1 = try vf.addBlock(gpa);
        const bb_left = try vf.addBlock(gpa);
        const bb_right = try vf.addBlock(gpa);
        const bb_use2 = try vf.addBlock(gpa);

        const v_arg = try vf.addVReg(gpa, .gp, 8);
        const v_flag = try vf.addVReg(gpa, .gp, 8);
        const v_k64 = try vf.addVReg(gpa, .gp, 8);
        const v_t1 = try vf.addVReg(gpa, .gp, 8);
        const v_t2 = try vf.addVReg(gpa, .gp, 8);
        const v_c = try vf.addVReg(gpa, .gp, 8);
        const v_phi = try vf.addBlockParam(gpa, bb_use2, .gp, 8);

        // bb0: define `v_k64` (is_remat + is_hoistable, e.g. movabs), branch to cold call or bb_use1.
        _ = try vf.appendInst(gpa, bb0, 1, &.{
            .{ .vreg = v_arg, .kind = .def },
            .{ .vreg = v_flag, .kind = .def },
        }, .{});
        const k64_iid = try vf.appendInst(gpa, bb0, 2, &.{
            .{ .vreg = v_k64, .kind = .def },
        }, .{ .flags = .{ .is_remat = true, .is_hoistable = true }, .payload = 99 });
        _ = k64_iid;
        _ = try vf.appendInst(gpa, bb0, 10, &.{.{ .vreg = v_flag, .kind = .use }}, .{ .flags = .{ .is_terminator = true } });
        try vf.addEdge(gpa, bb0, bb_call, &.{});
        try vf.addEdge(gpa, bb0, bb_use1, &.{});

        // bb_call: cold call clobbering all caller-saved regs, joins bb_use1.
        _ = try vf.appendInst(gpa, bb_call, 20, &.{.{ .vreg = v_arg, .kind = .use }}, .{
            .flags = .{ .is_call = true },
            .clobbers_gp = tiny_desc.gp_caller_saved,
        });
        _ = try vf.appendInst(gpa, bb_call, 11, &.{}, .{ .flags = .{ .is_terminator = true } });
        try vf.addEdge(gpa, bb_call, bb_use1, &.{});

        // bb_use1: first use of `v_k64`, then tiny diamond `bb_left`/`bb_right` -> `bb_use2`.
        _ = try vf.appendInst(gpa, bb_use1, 3, &.{
            .{ .vreg = v_t1, .kind = .def },
            .{ .vreg = v_arg, .kind = .use },
            .{ .vreg = v_k64, .kind = .use },
        }, .{});
        _ = try vf.appendInst(gpa, bb_use1, 10, &.{.{ .vreg = v_flag, .kind = .use }}, .{ .flags = .{ .is_terminator = true } });
        try vf.addEdge(gpa, bb_use1, bb_left, &.{});
        try vf.addEdge(gpa, bb_use1, bb_right, &.{});

        const v_l = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb_left, 4, &.{ .{ .vreg = v_l, .kind = .def }, .{ .vreg = v_t1, .kind = .use } }, .{});
        _ = try vf.appendInst(gpa, bb_left, 11, &.{}, .{ .flags = .{ .is_terminator = true } });
        try vf.addEdge(gpa, bb_left, bb_use2, &.{v_l});

        const v_r = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb_right, 4, &.{ .{ .vreg = v_r, .kind = .def }, .{ .vreg = v_arg, .kind = .use } }, .{});
        _ = try vf.appendInst(gpa, bb_right, 11, &.{}, .{ .flags = .{ .is_terminator = true } });
        try vf.addEdge(gpa, bb_right, bb_use2, &.{v_r});

        // bb_use2: second use of `v_k64` (only 1 tiny block away from `bb_use1`, ZERO calls!).
        _ = try vf.appendInst(gpa, bb_use2, 3, &.{
            .{ .vreg = v_t2, .kind = .def },
            .{ .vreg = v_phi, .kind = .use },
            .{ .vreg = v_k64, .kind = .use },
        }, .{});
        _ = try vf.appendInst(gpa, bb_use2, 3, &.{
            .{ .vreg = v_c, .kind = .def },
            .{ .vreg = v_t2, .kind = .use },
            .{ .vreg = v_t1, .kind = .use },
        }, .{});
        _ = try vf.appendInst(gpa, bb_use2, 12, &.{.{ .vreg = v_c, .kind = .use }}, .{ .flags = .{ .is_terminator = true, .is_ret = true } });

        _ = try mach_licm.run(gpa, &vf);
        var alloc = try regalloc.allocate(gpa, &vf);
        defer alloc.deinit(gpa);

        // Count total non-skipped defs + `.remat` edits of `arch_op == 2` (`movabs`): MUST be == 1!
        var movabs_count: usize = 0;
        for (alloc.rpo_blocks) |bid| {
            for (vf.blockConst(bid).insts.items) |iid| {
                for (alloc.beforeInstEdits(iid)) |ed| {
                    if (ed == .remat and vf.insts.items[ed.remat.inst.index()].arch_op == 2) movabs_count += 1;
                }
                if (!alloc.isInstRematSkipped(&vf, iid) and vf.insts.items[iid.index()].arch_op == 2) {
                    movabs_count += 1;
                }
            }
        }
        try testing.expectEqual(@as(usize, 1), movabs_count);
    }

    // 4a. `simplify_cfg.run`: `br_table` default-arm pruning (StartTransactionCommand pattern:
    //     cases {3, 4, 12, 7, 15} share exact `(default_bb, default_args)`, only case 0 is distinct!).
    {
        var f = Func.init("i7_br_table_prune_default_arms", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const bb_zero = try f.addBlock(gpa);
        const bb_def = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, .i32);
        const c10 = try f.addIconst(gpa, bb0, .i64, 10);
        const c99 = try f.addIconst(gpa, bb0, .i64, 99);
        _ = try f.addBrTable(gpa, bb0, x, bb_def, &.{c10}, &.{
            .{ .lo = 0, .hi = 0, .target = bb_zero, .args = &.{} },
            .{ .lo = 3, .hi = 3, .target = bb_def, .args = &.{c10} },
            .{ .lo = 4, .hi = 4, .target = bb_def, .args = &.{c10} },
            .{ .lo = 7, .hi = 7, .target = bb_def, .args = &.{c10} },
            .{ .lo = 12, .hi = 12, .target = bb_def, .args = &.{c10} },
            .{ .lo = 15, .hi = 15, .target = bb_def, .args = &.{c10} },
        });
        _ = try f.addRet(gpa, bb_zero, &.{c99});
        const def_p = try f.addBlockParam(gpa, bb_def, .i64);
        _ = try f.addRet(gpa, bb_def, &.{def_p});

        _ = try simplify_cfg.run(gpa, &f);
        try verify_mod.verify(gpa, &f);

        // The 5 redundant default arms MUST be gone (and single-value case 0 lowered to `br_if` or 1-case `br_table`!).
        const term = f.instConst(f.blockConst(bb0).terminator().?);
        if (term.op == .br_table) {
            try testing.expectEqual(@as(u32, 1), f.getBrTable(term.data.br_table.payload).case_count);
        } else {
            try testing.expectEqual(ir.Opcode.br_if, term.op);
        }
        try testing.expectEqual(eval_mod.EvalResult{ .ok = 99 }, eval_mod.evalSsaFunc(&f, &.{0}));
        for ([_]u64{ 1, 3, 4, 7, 12, 15, 20 }) |v| {
            try testing.expectEqual(eval_mod.EvalResult{ .ok = 10 }, eval_mod.evalSsaFunc(&f, &.{v}));
        }
    }

    // 4b. Negative: `br_table` arm targeting `default_bb` with DIFFERENT block args MUST NOT be pruned!
    {
        var f = Func.init("i7_br_table_diff_args_neg", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const bb_zero = try f.addBlock(gpa);
        const bb_def = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, .i32);
        const c10 = try f.addIconst(gpa, bb0, .i64, 10);
        const c20 = try f.addIconst(gpa, bb0, .i64, 20);
        const c99 = try f.addIconst(gpa, bb0, .i64, 99);
        _ = try f.addBrTable(gpa, bb0, x, bb_def, &.{c10}, &.{
            .{ .lo = 0, .hi = 0, .target = bb_zero, .args = &.{} },
            .{ .lo = 3, .hi = 3, .target = bb_def, .args = &.{c20} }, // DIFFERENT arg -> KEEP!
            .{ .lo = 4, .hi = 4, .target = bb_def, .args = &.{c10} }, // SAME arg -> PRUNE!
        });
        _ = try f.addRet(gpa, bb_zero, &.{c99});
        const def_p = try f.addBlockParam(gpa, bb_def, .i64);
        _ = try f.addRet(gpa, bb_def, &.{def_p});

        _ = try simplify_cfg.run(gpa, &f);
        try verify_mod.verify(gpa, &f);

        const term = f.instConst(f.blockConst(bb0).terminator().?);
        try testing.expectEqual(ir.Opcode.br_table, term.op);
        try testing.expectEqual(@as(u32, 2), f.getBrTable(term.data.br_table.payload).case_count);
        try testing.expectEqual(eval_mod.EvalResult{ .ok = 99 }, eval_mod.evalSsaFunc(&f, &.{0}));
        try testing.expectEqual(eval_mod.EvalResult{ .ok = 20 }, eval_mod.evalSsaFunc(&f, &.{3}));
        try testing.expectEqual(eval_mod.EvalResult{ .ok = 10 }, eval_mod.evalSsaFunc(&f, &.{4}));
        try testing.expectEqual(eval_mod.EvalResult{ .ok = 10 }, eval_mod.evalSsaFunc(&f, &.{9}));
    }

    // 5. Neon R1 #1 (CRITICAL): Coexisting bare `mul(iv, K)` and fused `add(mul(iv, K), inv)` in the
    //    same loop MUST NOT crash with OOB `blockPtr(.none)` and must produce exact wrapping results!
    {
        var f = Func.init("i7_r1_bare_and_fused_mul_coexist", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);
        const n = try f.addBlockParam(gpa, bb0, .i64);
        const inv = try f.addBlockParam(gpa, bb0, .i64);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        const c13 = try f.addIconst(gpa, bb0, .i64, 13);
        _ = try f.addJmp(gpa, bb0, bb_hdr, &.{ c0, c0 });

        const iv = try f.addBlockParam(gpa, bb_hdr, .i64);
        const acc = try f.addBlockParam(gpa, bb_hdr, .i64);
        // Bare multi-use `m1 = mul(iv, 13)` AND separate single-use `m2 = mul(iv, 13)` in `add(m2, inv)`:
        const m1 = try f.appendInst(gpa, bb_hdr, .mul, .i64, .{ .bin = .{ .a = iv, .b = c13 } });
        const m1_xor = try f.appendInst(gpa, bb_hdr, .bit_xor, .i64, .{ .bin = .{ .a = m1, .b = m1 } });
        const m2 = try f.appendInst(gpa, bb_hdr, .mul, .i64, .{ .bin = .{ .a = iv, .b = c13 } });
        const a2 = try f.appendInst(gpa, bb_hdr, .add, .i64, .{ .bin = .{ .a = m2, .b = inv } });
        const mix = try f.appendInst(gpa, bb_hdr, .add, .i64, .{ .bin = .{ .a = m1_xor, .b = a2 } });
        const acc_n = try f.appendInst(gpa, bb_hdr, .add, .i64, .{ .bin = .{ .a = acc, .b = mix } });
        const iv_n = try f.appendInst(gpa, bb_hdr, .add, .i64, .{ .bin = .{ .a = iv, .b = c1 } });
        const more = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = iv_n, .b = n } });
        _ = try f.addBrIf(gpa, bb_hdr, more, bb_hdr, &.{ iv_n, acc_n }, bb_exit, &.{});
        _ = try f.addRet(gpa, bb_exit, &.{acc_n});

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const reduced = try licm.strengthReduceMulIvs(gpa, &f, &cfg);
        try testing.expectEqual(@as(u32, 1), reduced);
        try verify_mod.verify(gpa, &f);
        for (f.blockConst(bb_hdr).insts.items) |iid| {
            try testing.expect(f.instConst(iid).op != .mul);
        }
        const out = eval_mod.evalSsaFunc(&f, &.{ 6, 100 });
        var exp: u64 = 0;
        for (0..6) |i| exp +%= (i *% 13 +% 100);
        try testing.expectEqual(eval_mod.EvalResult{ .ok = exp }, out);
    }

    // 6. Neon R1 #4 (MEDIUM): `localizeShortRematClusters` MUST NOT stretch `v_loc` past `MAX_CLUSTER_INSTS` (16)
    //    when a large call-free block has uses at pos 0, pos 4, and pos 25!
    {
        const desc: mach.TargetDesc = .{
            .gp_allocatable = 0b0011_1111,
            .fp_allocatable = 0b0001,
            .gp_caller_saved = 0b0000_1111,
            .gp_callee_saved = 0b0011_0000,
            .fp_caller_saved = 0b0001,
            .fp_callee_saved = 0,
            .scratch_gp = mach.PhysReg.fromIndex(6),
            .scratch_fp = mach.PhysReg.fromIndex(1),
        };
        var vf = mach.VFunc.init("i7_r1_cluster_span_cap", desc);
        defer vf.deinit(gpa);
        const bb0 = try vf.addBlock(gpa);
        const bb_call = try vf.addBlock(gpa);
        const bb_big = try vf.addBlock(gpa);
        const v_arg = try vf.addVReg(gpa, .gp, 8);
        const v_k64 = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb0, 1, &.{.{ .vreg = v_arg, .kind = .def }}, .{});
        _ = try vf.appendInst(gpa, bb0, 2, &.{.{ .vreg = v_k64, .kind = .def }}, .{
            .flags = .{ .is_remat = true, .is_hoistable = true },
            .payload = 77,
        });
        _ = try vf.appendInst(gpa, bb0, 10, &.{.{ .vreg = v_arg, .kind = .use }}, .{ .flags = .{ .is_terminator = true } });
        try vf.addEdge(gpa, bb0, bb_call, &.{});
        try vf.addEdge(gpa, bb0, bb_big, &.{});

        _ = try vf.appendInst(gpa, bb_call, 20, &.{.{ .vreg = v_arg, .kind = .use }}, .{
            .flags = .{ .is_call = true },
            .clobbers_gp = desc.gp_caller_saved,
        });
        _ = try vf.appendInst(gpa, bb_call, 11, &.{}, .{ .flags = .{ .is_terminator = true } });
        try vf.addEdge(gpa, bb_call, bb_big, &.{});

        var cur = v_arg;
        // pos 0: use 1 of v_k64
        {
            const nxt = try vf.addVReg(gpa, .gp, 8);
            _ = try vf.appendInst(gpa, bb_big, 3, &.{ .{ .vreg = nxt, .kind = .def }, .{ .vreg = cur, .kind = .use }, .{ .vreg = v_k64, .kind = .use } }, .{});
            cur = nxt;
        }
        // pos 1..3: filler
        for (0..3) |_| {
            const nxt = try vf.addVReg(gpa, .gp, 8);
            _ = try vf.appendInst(gpa, bb_big, 4, &.{ .{ .vreg = nxt, .kind = .def }, .{ .vreg = cur, .kind = .use } }, .{});
            cur = nxt;
        }
        // pos 4: use 2 of v_k64 (within 16 insts!)
        {
            const nxt = try vf.addVReg(gpa, .gp, 8);
            _ = try vf.appendInst(gpa, bb_big, 3, &.{ .{ .vreg = nxt, .kind = .def }, .{ .vreg = cur, .kind = .use }, .{ .vreg = v_k64, .kind = .use } }, .{});
            cur = nxt;
        }
        // pos 5..24: 20 filler insts (exceeding MAX_CLUSTER_INSTS = 16)
        for (0..20) |_| {
            const nxt = try vf.addVReg(gpa, .gp, 8);
            _ = try vf.appendInst(gpa, bb_big, 4, &.{ .{ .vreg = nxt, .kind = .def }, .{ .vreg = cur, .kind = .use } }, .{});
            cur = nxt;
        }
        // pos 25: distant use 3 of v_k64 -> MUST stay `v_k64` (NOT rewritten to `v_loc`)!
        const far_iid = blk_f: {
            const nxt = try vf.addVReg(gpa, .gp, 8);
            const id = try vf.appendInst(gpa, bb_big, 3, &.{ .{ .vreg = nxt, .kind = .def }, .{ .vreg = cur, .kind = .use }, .{ .vreg = v_k64, .kind = .use } }, .{});
            cur = nxt;
            break :blk_f id;
        };
        _ = try vf.appendInst(gpa, bb_big, 12, &.{.{ .vreg = cur, .kind = .use }}, .{ .flags = .{ .is_terminator = true, .is_ret = true } });

        _ = try mach_licm.run(gpa, &vf);
        // `far_iid` MUST still reference `v_k64` (not localized across 25 insts!).
        const far_ops = vf.instOperands(far_iid);
        try testing.expectEqual(v_k64, far_ops[2].vreg);
    }

    // 7. Neon R1 #5 (MEDIUM): `cseIntraBlockRematConsts` MUST NOT drag `v1`'s live range across a later call!
    {
        const desc: mach.TargetDesc = .{
            .gp_allocatable = 0b0011_1111,
            .fp_allocatable = 0b0001,
            .gp_caller_saved = 0b0000_1111,
            .gp_callee_saved = 0b0011_0000,
            .fp_caller_saved = 0b0001,
            .fp_callee_saved = 0,
            .scratch_gp = mach.PhysReg.fromIndex(6),
            .scratch_fp = mach.PhysReg.fromIndex(1),
        };
        var vf = mach.VFunc.init("i7_r1_cse_no_call_cross", desc);
        defer vf.deinit(gpa);
        const bb0 = try vf.addBlock(gpa);
        const v_arg = try vf.addVReg(gpa, .gp, 8);
        const v1 = try vf.addVReg(gpa, .gp, 8);
        const v2 = try vf.addVReg(gpa, .gp, 8);
        const v_u1 = try vf.addVReg(gpa, .gp, 8);
        const v_u2 = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb0, 1, &.{.{ .vreg = v_arg, .kind = .def }}, .{});
        _ = try vf.appendInst(gpa, bb0, 2, &.{.{ .vreg = v1, .kind = .def }}, .{
            .flags = .{ .is_remat = true, .is_hoistable = true },
            .payload = 55,
        });
        _ = try vf.appendInst(gpa, bb0, 3, &.{ .{ .vreg = v_u1, .kind = .def }, .{ .vreg = v_arg, .kind = .use }, .{ .vreg = v1, .kind = .use } }, .{});
        _ = try vf.appendInst(gpa, bb0, 2, &.{.{ .vreg = v2, .kind = .def }}, .{
            .flags = .{ .is_remat = true, .is_hoistable = true },
            .payload = 55,
        });
        _ = try vf.appendInst(gpa, bb0, 20, &.{.{ .vreg = v_u1, .kind = .use }}, .{
            .flags = .{ .is_call = true },
            .clobbers_gp = desc.gp_caller_saved,
        });
        // `v2` is used AFTER the call -> CSE must NOT rewrite this post-call use to `v1`!
        const post_call_iid = try vf.appendInst(gpa, bb0, 3, &.{ .{ .vreg = v_u2, .kind = .def }, .{ .vreg = v_u1, .kind = .use }, .{ .vreg = v2, .kind = .use } }, .{});
        _ = try vf.appendInst(gpa, bb0, 12, &.{.{ .vreg = v_u2, .kind = .use }}, .{ .flags = .{ .is_terminator = true, .is_ret = true } });

        _ = try mach_licm.run(gpa, &vf);
        const post_ops = vf.instOperands(post_call_iid);
        try testing.expectEqual(v2, post_ops[2].vreg);
    }

    // 8. Neon R1 #3 (MEDIUM): `runForwardSpillCachePass` drops duplicate `.remat` on `scratch_gp`
    //    even when the second inst has `allow_scratch_gp_temp == false`, emitting ZERO self-moves!
    {
        const tiny: mach.TargetDesc = .{
            .gp_allocatable = 0b0011, // only r0, r1 (forces v_k64 to .remat when r0, r1 live!)
            .fp_allocatable = 0b0001,
            .gp_caller_saved = 0b0011,
            .gp_callee_saved = 0,
            .fp_caller_saved = 0b0001,
            .fp_callee_saved = 0,
            .scratch_gp = mach.PhysReg.fromIndex(2), // r2 = scratch
            .scratch_fp = mach.PhysReg.fromIndex(1),
        };
        var vf = mach.VFunc.init("i7_r1_remat_scratch_no_self_move", tiny);
        defer vf.deinit(gpa);
        const bb0 = try vf.addBlock(gpa);
        const v_a = try vf.addVReg(gpa, .gp, 8);
        const v_b = try vf.addVReg(gpa, .gp, 8);
        const v_k = try vf.addVReg(gpa, .gp, 8);
        const v_c = try vf.addVReg(gpa, .gp, 8);
        const v_d = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb0, 1, &.{ .{ .vreg = v_a, .kind = .def }, .{ .vreg = v_b, .kind = .def } }, .{});
        _ = try vf.appendInst(gpa, bb0, 2, &.{.{ .vreg = v_k, .kind = .def }}, .{
            .flags = .{ .is_remat = true, .is_hoistable = true },
            .payload = 88,
        });
        // I1: `allow_scratch_gp_temp = true` -> caches remat(r2, v_k)
        _ = try vf.appendInst(gpa, bb0, 3, &.{
            .{ .vreg = v_c, .kind = .def },
            .{ .vreg = v_a, .kind = .use },
            .{ .vreg = v_k, .kind = .use },
        }, .{ .flags = .{ .allow_scratch_gp_temp = true } });
        // I2: `allow_scratch_gp_temp = false` -> hits cached remat(r2, v_k); MUST NOT emit `move_reg(r2, r2)`!
        _ = try vf.appendInst(gpa, bb0, 4, &.{
            .{ .vreg = v_d, .kind = .def },
            .{ .vreg = v_b, .kind = .use },
            .{ .vreg = v_k, .kind = .use },
        }, .{});
        const v_out = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb0, 3, &.{
            .{ .vreg = v_out, .kind = .def },
            .{ .vreg = v_c, .kind = .use },
            .{ .vreg = v_d, .kind = .use },
        }, .{});
        _ = try vf.appendInst(gpa, bb0, 12, &.{.{ .vreg = v_out, .kind = .use }}, .{ .flags = .{ .is_terminator = true, .is_ret = true } });

        var alloc = try regalloc.allocate(gpa, &vf);
        defer alloc.deinit(gpa);
        var remat_cnt: usize = 0;
        for (vf.blockConst(bb0).insts.items) |iid| {
            for (alloc.beforeInstEdits(iid)) |ed| {
                if (ed == .move_reg) {
                    try testing.expect(ed.move_reg.dst != ed.move_reg.src);
                }
                if (ed == .remat) remat_cnt += 1;
            }
        }
        try testing.expect(remat_cnt <= 1);
    }
}

test "Wave I9: GVN combined bitmask zero-tests (or/and/De Morgan xor^1/select/zext-peel) & cache v50" {
    const gpa = testing.allocator;
    const t64: ir.TargetConfig = .{ .ptr_bits = 64, .endian = .little };
    try testing.expect(func_cache.CACHE_FORMAT_VERSION >= 50);

    // 1. Disjunction: `((x & 0x800) != 0) | ((x & 0x80) != 0)` -> `(x & 0x880) != 0`
    {
        var f = ir.Func.init("i9_gvn_mask_or", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i1);
        const bb0 = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, .i32);
        const c800 = try f.addIconst(gpa, bb0, .i32, 0x800);
        const c80 = try f.addIconst(gpa, bb0, .i32, 0x80);
        const c0 = try f.addIconst(gpa, bb0, .i32, 0);
        const a1 = try f.appendInst(gpa, bb0, .bit_and, .i32, .{ .bin = .{ .a = x, .b = c800 } });
        const t1 = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = a1, .b = c0 } });
        const a2 = try f.appendInst(gpa, bb0, .bit_and, .i32, .{ .bin = .{ .a = x, .b = c80 } });
        const t2 = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = a2, .b = c0 } });
        const comb = try f.appendInst(gpa, bb0, .bit_or, .i1, .{ .bin = .{ .a = t1, .b = t2 } });
        _ = try f.addRet(gpa, bb0, &.{comb});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        _ = try gvn.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);

        const ret_val = f.instConst(comb);
        try testing.expect(ret_val.op == .icmp);
        try testing.expectEqual(ir.ICmpCond.ne, ret_val.data.icmp.cond);
        const combined_and = f.instConst(ret_val.data.icmp.a);
        try testing.expect(combined_and.op == .bit_and);
        try testing.expectEqual(@as(u64, 0x880), f.instConst(combined_and.data.bin.b).data.imm64);
    }

    // 2. De Morgan `HeapTupleSatisfiesMVCC` pattern:
    //    `(((x & 0x800) != 0) ^ 1) & (((x & 0x80) != 0) ^ 1)` -> `(x & 0x880) == 0`
    {
        var f = ir.Func.init("i9_gvn_mvcc_demorgan", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i1);
        const bb0 = try f.addBlock(gpa);
        const x16 = try f.addBlockParam(gpa, bb0, .i16);
        const x32 = try f.appendInst(gpa, bb0, .zext, .i32, .{ .un = .{ .a = x16 } });
        const c800 = try f.addIconst(gpa, bb0, .i32, 0x800);
        const c80 = try f.addIconst(gpa, bb0, .i32, 0x80);
        const c0 = try f.addIconst(gpa, bb0, .i32, 0);
        const c1 = try f.addIconst(gpa, bb0, .i1, 1);
        const a1 = try f.appendInst(gpa, bb0, .bit_and, .i32, .{ .bin = .{ .a = x32, .b = c800 } });
        const t1 = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = a1, .b = c0 } });
        const n1 = try f.appendInst(gpa, bb0, .bit_xor, .i1, .{ .bin = .{ .a = t1, .b = c1 } });
        const a2 = try f.appendInst(gpa, bb0, .bit_and, .i32, .{ .bin = .{ .a = x32, .b = c80 } });
        const t2 = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = a2, .b = c0 } });
        const n2 = try f.appendInst(gpa, bb0, .bit_xor, .i1, .{ .bin = .{ .a = t2, .b = c1 } });
        const comb = try f.appendInst(gpa, bb0, .bit_and, .i1, .{ .bin = .{ .a = n1, .b = n2 } });
        _ = try f.addRet(gpa, bb0, &.{comb});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        _ = try gvn.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);

        const ret_val = f.instConst(comb);
        try testing.expect(ret_val.op == .icmp);
        try testing.expectEqual(ir.ICmpCond.eq, ret_val.data.icmp.cond);
        const combined_and = f.instConst(ret_val.data.icmp.a);
        try testing.expect(combined_and.op == .bit_and);
        try testing.expectEqual(@as(u64, 0x880), f.instConst(combined_and.data.bin.b).data.imm64);
    }

    // 3. `select(c1, true, c2)` on `.i1` with cross-width `zext` and overlapping masks:
    //    `select((x16 & 0x0f) != 0, true, (zext(x16) & 0xf8) != 0)` -> `(x16 & 0xff) != 0`
    {
        var f = ir.Func.init("i9_gvn_select_or_zext_overlap", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i1);
        const bb0 = try f.addBlock(gpa);
        const x16 = try f.addBlockParam(gpa, bb0, .i16);
        const x32 = try f.appendInst(gpa, bb0, .zext, .i32, .{ .un = .{ .a = x16 } });
        const m1 = try f.addIconst(gpa, bb0, .i16, 0x0f);
        const m2 = try f.addIconst(gpa, bb0, .i32, 0xf8);
        const z16 = try f.addIconst(gpa, bb0, .i16, 0);
        const z32 = try f.addIconst(gpa, bb0, .i32, 0);
        const t_const = try f.addIconst(gpa, bb0, .i1, 1);
        const a1 = try f.appendInst(gpa, bb0, .bit_and, .i16, .{ .bin = .{ .a = x16, .b = m1 } });
        const c1 = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = a1, .b = z16 } });
        const a2 = try f.appendInst(gpa, bb0, .bit_and, .i32, .{ .bin = .{ .a = x32, .b = m2 } });
        const c2 = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = a2, .b = z32 } });
        const sel = try f.appendInst(gpa, bb0, .select, .i1, .{ .select = .{ .cond = c1, .t = t_const, .f = c2 } });
        _ = try f.addRet(gpa, bb0, &.{sel});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        _ = try gvn.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);

        const ret_val = f.instConst(sel);
        try testing.expect(ret_val.op == .icmp);
        try testing.expectEqual(ir.ICmpCond.ne, ret_val.data.icmp.cond);
        const combined_and = f.instConst(ret_val.data.icmp.a);
        try testing.expect(combined_and.op == .bit_and);
        try testing.expectEqual(ir.ScalarType.i16, combined_and.ty);
        try testing.expectEqual(@as(u64, 0xff), f.instConst(combined_and.data.bin.b).data.imm64);
    }
}

test "Wave I10: boolean identity cond-return folding & self-tail-recursion elimination (TRE)" {
    const gpa = testing.allocator;
    const t64: TargetConfig = .{ .ptr_bits = 64, .endian = .little };
    const sysv_cc: u8 = @backingInt(std.builtin.CallingConvention.Tag.x86_64_sysv);
    try testing.expect(func_cache.CACHE_FORMAT_VERSION >= 51);

    // 1. Recursive walker pattern (`if (node == null) return false; if (self(node->next, w, ctx)) return true; return false;`):
    //    `foldIdentityCondReturns` folds `br_if(call, ret_true, ret_false)` -> `ret(call)`,
    //    `eliminateSelfTailRecursion` converts the self-tail call into a loop backedge, and
    //    `simplify_cfg` eliminates invariant loop parameters (`w`, `ctx`)!
    {
        var f = ir.Func.init("i10_tre_walker", t64);
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        try f.addRetType(gpa, .i1);

        const bb0 = try f.addBlock(gpa);
        const bb_walk = try f.addBlock(gpa);
        const bb_ret_true = try f.addBlock(gpa);
        const bb_ret_false = try f.addBlock(gpa);

        const node = try f.addBlockParam(gpa, bb0, .ptr);
        const walker = try f.addBlockParam(gpa, bb0, .ptr);
        const ctx = try f.addBlockParam(gpa, bb0, .ptr);
        const z64 = try f.addIconst(gpa, bb0, .i64, 0);
        const null_p = try f.appendInst(gpa, bb0, .int_to_ptr, .ptr, .{ .un = .{ .a = z64 } });
        const is_null = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = node, .b = null_p } });
        _ = try f.addBrIf(gpa, bb0, is_null, bb_ret_false, &.{}, bb_walk, &.{});

        const next_node = try f.appendInst(gpa, bb_walk, .load, .ptr, .{ .load = .{
            .ptr = node,
            .off = 8,
            .flags = MemFlags.fromAlign(8),
        } });
        const rec = try f.addCall(gpa, bb_walk, .i1, .nav, 777, sysv_cc, &.{ next_node, walker, ctx });
        f.instPtr(rec).data.call.flags.is_self_call = true;
        _ = try f.addBrIf(gpa, bb_walk, rec, bb_ret_true, &.{}, bb_ret_false, &.{});

        const c1 = try f.addIconst(gpa, bb_ret_true, .i1, 1);
        _ = try f.addRet(gpa, bb_ret_true, &.{c1});
        const c0 = try f.addIconst(gpa, bb_ret_false, .i1, 0);
        _ = try f.addRet(gpa, bb_ret_false, &.{c0});

        try verify_mod.verify(gpa, &f);
        _ = try simplify_cfg.run(gpa, &f);
        const n_tre = try simplify_cfg.eliminateSelfTailRecursion(gpa, &f);
        try testing.expectEqual(@as(u32, 1), n_tre);
        _ = try simplify_cfg.run(gpa, &f);
        try verify_mod.verify(gpa, &f);

        var call_count: usize = 0;
        var loop_hdr_params: usize = 0;
        for (f.blocks.items, 0..) |*blk, bi| {
            if (bi > 0 and blk.params.items.len > 0) loop_hdr_params = blk.params.items.len;
            for (blk.insts.items) |iid| {
                if (f.instConst(iid).op == .call) call_count += 1;
            }
        }
        try testing.expectEqual(@as(usize, 0), call_count);
        try testing.expectEqual(@as(usize, 1), loop_hdr_params);
    }

    // 2. Negative guard: escaping `stack_addr` passed into self-tail call MUST NOT apply TRE!
    {
        var f = ir.Func.init("i10_tre_escape_guard", t64);
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        try f.addRetType(gpa, .i64);
        const s0 = try f.addSlot(gpa, .{ .size = 16, .alignment = 8 });

        const bb0 = try f.addBlock(gpa);
        const bb_rec = try f.addBlock(gpa);
        const bb_done = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const n = try f.addBlockParam(gpa, bb0, .i64);
        const z = try f.addIconst(gpa, bb0, .i64, 0);
        const cond = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = n, .b = z } });
        _ = try f.addBrIf(gpa, bb0, cond, bb_done, &.{}, bb_rec, &.{});

        const local_p = try f.appendInst(gpa, bb_rec, .stack_addr, .ptr, .{ .slot_off = .{ .slot = s0, .off = 0 } });
        _ = try f.appendInst(gpa, bb_rec, .store, .void, .{ .store = .{ .ptr = local_p, .val = p, .off = 0, .flags = MemFlags.fromAlign(8) } });
        const one = try f.addIconst(gpa, bb_rec, .i64, 1);
        const nm1 = try f.appendInst(gpa, bb_rec, .sub, .i64, .{ .bin = .{ .a = n, .b = one } });
        const rec = try f.addCall(gpa, bb_rec, .i64, .nav, 888, sysv_cc, &.{ local_p, nm1 });
        f.instPtr(rec).data.call.flags.is_self_call = true;
        _ = try f.addRet(gpa, bb_rec, &.{rec});

        const v = try f.appendInst(gpa, bb_done, .load, .i64, .{ .load = .{ .ptr = p, .off = 0, .flags = MemFlags.fromAlign(8) } });
        _ = try f.addRet(gpa, bb_done, &.{v});

        try verify_mod.verify(gpa, &f);
        try testing.expectEqual(@as(u32, 0), try simplify_cfg.eliminateSelfTailRecursion(gpa, &f));
    }

    // 3. Cache key MUST distinguish `is_self_call = false` vs `is_self_call = true`!
    {
        var f = ir.Func.init("i10_tre_cache_key", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, .i64);
        const cid = try f.addCall(gpa, bb0, .i64, .nav, 999, sysv_cc, &.{x});
        _ = try f.addRet(gpa, bb0, &.{cid});

        const cfg = defaultTestCacheConfig();
        var k0 = try func_cache.computeKey(gpa, &f, cfg);
        defer k0.deinit(gpa);
        f.instPtr(cid).data.call.flags.is_self_call = true;
        var k1 = try func_cache.computeKey(gpa, &f, cfg);
        defer k1.deinit(gpa);
        try testing.expect(!std.mem.eql(u8, &k0.digest, &k1.digest));
    }

    // 4. Neon R1 #2: `br_if(icmp_ne(self_call: i1, 0), ret_1, ret_0)` MUST peel `icmp_ne`
    //    directly to `ret(self_call)` in `simplify_cfg.run()` alone (without needing GVN first)
    //    so `eliminateSelfTailRecursion` fires immediately!
    {
        var f = ir.Func.init("i10_tre_icmp_ne_bool_peel", t64);
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        try f.addRetType(gpa, .i1);

        const bb0 = try f.addBlock(gpa);
        const bb_rec = try f.addBlock(gpa);
        const bb_ret_1 = try f.addBlock(gpa);
        const bb_ret_0 = try f.addBlock(gpa);

        const node = try f.addBlockParam(gpa, bb0, .ptr);
        const z64 = try f.addIconst(gpa, bb0, .i64, 0);
        const null_p = try f.appendInst(gpa, bb0, .int_to_ptr, .ptr, .{ .un = .{ .a = z64 } });
        const is_null = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = node, .b = null_p } });
        _ = try f.addBrIf(gpa, bb0, is_null, bb_ret_0, &.{}, bb_rec, &.{});

        const next_node = try f.appendInst(gpa, bb_rec, .load, .ptr, .{ .load = .{
            .ptr = node,
            .off = 8,
            .flags = MemFlags.fromAlign(8),
        } });
        const rec = try f.addCall(gpa, bb_rec, .i1, .nav, 779, sysv_cc, &.{next_node});
        f.instPtr(rec).data.call.flags.is_self_call = true;
        const z1 = try f.addIconst(gpa, bb_rec, .i1, 0);
        const cmp_ne = try f.appendInst(gpa, bb_rec, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = rec, .b = z1 } });
        _ = try f.addBrIf(gpa, bb_rec, cmp_ne, bb_ret_1, &.{}, bb_ret_0, &.{});

        const c1 = try f.addIconst(gpa, bb_ret_1, .i1, 1);
        _ = try f.addRet(gpa, bb_ret_1, &.{c1});
        const c0 = try f.addIconst(gpa, bb_ret_0, .i1, 0);
        _ = try f.addRet(gpa, bb_ret_0, &.{c0});

        try verify_mod.verify(gpa, &f);
        _ = try simplify_cfg.run(gpa, &f);
        const n_tre = try simplify_cfg.eliminateSelfTailRecursion(gpa, &f);
        try testing.expectEqual(@as(u32, 1), n_tre);
        _ = try simplify_cfg.run(gpa, &f);
        try verify_mod.verify(gpa, &f);

        var call_count: usize = 0;
        for (f.blocks.items) |*blk| {
            for (blk.insts.items) |iid| {
                if (f.instConst(iid).op == .call) call_count += 1;
            }
        }
        try testing.expectEqual(@as(usize, 0), call_count);
    }

    // 5. Neon R1 #1: `calls_returns_twice == true` MUST block TRE AND change `func_cache` digest!
    {
        var f = ir.Func.init("i10_tre_returns_twice_guard", t64);
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, .i64);
        const cid = try f.addCall(gpa, bb0, .i64, .nav, 780, sysv_cc, &.{x});
        f.instPtr(cid).data.call.flags.is_self_call = true;
        _ = try f.addRet(gpa, bb0, &.{cid});

        const cfg = defaultTestCacheConfig();
        var k_normal = try func_cache.computeKey(gpa, &f, cfg);
        defer k_normal.deinit(gpa);
        f.calls_returns_twice = true;
        var k_rt = try func_cache.computeKey(gpa, &f, cfg);
        defer k_rt.deinit(gpa);
        try testing.expect(!std.mem.eql(u8, &k_normal.digest, &k_rt.digest));
        try testing.expectEqual(@as(u32, 0), try simplify_cfg.eliminateSelfTailRecursion(gpa, &f));
    }
}

test "Wave I11: modular ptr-diff constant folding & block-param cold-merge Load-PRE" {
    const gpa = testing.allocator;
    const t64: TargetConfig = .{ .ptr_bits = 64, .endian = .little };
    try testing.expect(func_cache.CACHE_FORMAT_VERSION >= 52);

    // 1. Unconditional modular pointer-difference folding:
    //    `ptr_to_int(ptr_add(base, 0xb0)) - ptr_to_int(ptr_add(base, 0x58))` -> `iconst(88)`,
    //    and wrapping/negative `(base + 0x10) - (base + 0x30)` -> `iconst(-32 mod 2^64)`.
    {
        var f = ir.Func.init("i11_ptr_diff_const_fold", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const base = try f.addBlockParam(gpa, bb0, .ptr);
        const c58 = try f.addIconst(gpa, bb0, .i64, 0x58);
        const cb0 = try f.addIconst(gpa, bb0, .i64, 0xb0);
        const p_start = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = base, .b = c58 } });
        const p_end = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = base, .b = cb0 } });
        const i_start = try f.appendInst(gpa, bb0, .ptr_to_int, .i64, .{ .un = .{ .a = p_start } });
        const i_end = try f.appendInst(gpa, bb0, .ptr_to_int, .i64, .{ .un = .{ .a = p_end } });
        const diff = try f.appendInst(gpa, bb0, .sub, .i64, .{ .bin = .{ .a = i_end, .b = i_start } });
        _ = try f.addRet(gpa, bb0, &.{diff});

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        _ = try gvn.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);

        const ret_id = f.blockConst(bb0).terminator().?;
        const rv = f.instConst(f.extraInsts(f.instConst(ret_id).data.ret.vals)[0]);
        try testing.expectEqual(ir.Opcode.iconst, rv.op);
        try testing.expectEqual(@as(u64, 88), rv.data.imm64);
    }

    // 2. End-to-end `AllocSetReset` zero-fill loop over `[base+0x58 .. base+0xb0)`:
    //    `recognizeZeroFillLoops` -> `simplify_cfg` -> `gvn` collapses dynamic byte-count
    //    arithmetic to compile-time constant `memset(ptr_add(base, 0x58), 0, 88)`!
    {
        var f = ir.Func.init("i11_allocset_reset_zero_loop", t64);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const bb_loop = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);

        const base = try f.addBlockParam(gpa, bb0, .ptr);
        const c58 = try f.addIconst(gpa, bb0, .i64, 0x58);
        const cb0 = try f.addIconst(gpa, bb0, .i64, 0xb0);
        const p_start = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = base, .b = c58 } });
        const p_end = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = base, .b = cb0 } });
        const cmp0 = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = p_start, .b = p_end } });
        _ = try f.addBrIf(gpa, bb0, cmp0, bb_loop, &.{p_start}, bb_exit, &.{});

        const p = try f.addBlockParam(gpa, bb_loop, .ptr);
        const z64 = try f.addIconst(gpa, bb_loop, .i64, 0);
        _ = try f.appendInst(gpa, bb_loop, .store, .void, .{ .store = .{ .ptr = p, .val = z64, .off = 0, .flags = MemFlags.fromAlign(8) } });
        const c8 = try f.addIconst(gpa, bb_loop, .i64, 8);
        const p_next = try f.appendInst(gpa, bb_loop, .ptr_add, .ptr, .{ .bin = .{ .a = p, .b = c8 } });
        const cmp1 = try f.appendInst(gpa, bb_loop, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = p_next, .b = p_end } });
        _ = try f.addBrIf(gpa, bb_loop, cmp1, bb_loop, &.{p_next}, bb_exit, &.{});
        _ = try f.addRet(gpa, bb_exit, &.{});

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const folded = try licm.recognizeZeroFillLoops(gpa, &f, &cfg);
        try testing.expectEqual(@as(u32, 1), folded);
        _ = try simplify_cfg.run(gpa, &f);
        cfg.deinit(gpa);
        cfg = try Cfg.compute(gpa, &f);
        _ = try gvn.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);

        var saw_const_88_memset = false;
        for (f.blocks.items) |*blk| {
            for (blk.insts.items) |iid| {
                const inst = f.instConst(iid);
                if (inst.op == .memset) {
                    const len_i = f.instConst(inst.data.mem_op.len);
                    try testing.expectEqual(ir.Opcode.iconst, len_i.op);
                    try testing.expectEqual(@as(u64, 88), len_i.data.imm64);
                    saw_const_88_memset = true;
                }
            }
        }
        try testing.expect(saw_const_88_memset);
    }

    // 3. Block-param cold-merge Load-PRE (`lappend` `list->elements` forwarding):
    //    `C1` stores `new_list->elements = &new_list->initial_elements[0]`, `F_mid` jumps to
    //    `F_post(phi_list)` without loading `elements`, and `F_post` loads `phi_list->elements`.
    //    `runColdMergeLoadPre` hoists the reload into `F_mid`, forwards the stored pointer from
    //    `C1`, and removes the load from `F_post` (zero store-to-load forwarding stall on C1!).
    {
        var f = ir.Func.init("i11_lappend_elements_pre", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .ptr);
        const sysv_cc: u8 = @backingInt(std.builtin.CallingConvention.Tag.x86_64_sysv);

        const bb0 = try f.addBlock(gpa);
        const bb_fmid = try f.addBlock(gpa);
        const bb_c1 = try f.addBlock(gpa);
        const bb_fpost = try f.addBlock(gpa);

        const list_arg = try f.addBlockParam(gpa, bb0, .ptr);
        const item = try f.addBlockParam(gpa, bb0, .i64);
        const z64 = try f.addIconst(gpa, bb0, .i64, 0);
        const null_p = try f.appendInst(gpa, bb0, .int_to_ptr, .ptr, .{ .un = .{ .a = z64 } });
        const is_null = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = list_arg, .b = null_p } });
        _ = try f.addBrIf(gpa, bb0, is_null, bb_c1, &.{}, bb_fmid, &.{});

        // F_mid: updates `list->length`, jumps unconditionally to `F_post(list)`.
        const cur_len = try f.appendInst(gpa, bb_fmid, .load, .i32, .{ .load = .{ .ptr = list_arg, .off = 4, .flags = MemFlags.fromAlign(4) } });
        const one32 = try f.addIconst(gpa, bb_fmid, .i32, 1);
        const next_len = try f.appendInst(gpa, bb_fmid, .add, .i32, .{ .bin = .{ .a = cur_len, .b = one32 } });
        _ = try f.appendInst(gpa, bb_fmid, .store, .void, .{ .store = .{ .ptr = list_arg, .off = 4, .val = next_len, .flags = MemFlags.fromAlign(4) } });
        _ = try f.addJmp(gpa, bb_fmid, bb_fpost, &.{list_arg});

        // C1: allocates `new_list`, stores `new_list->elements = ptr_add(new_list, 24)`, jumps to `F_post(new_list)`.
        const c64 = try f.addIconst(gpa, bb_c1, .i64, 64);
        const new_list = try f.addCall(gpa, bb_c1, .ptr, .nav, 901, sysv_cc, &.{c64});
        const c24 = try f.addIconst(gpa, bb_c1, .i64, 24);
        const init_elems = try f.appendInst(gpa, bb_c1, .ptr_add, .ptr, .{ .bin = .{ .a = new_list, .b = c24 } });
        _ = try f.appendInst(gpa, bb_c1, .store, .void, .{ .store = .{ .ptr = new_list, .off = 16, .val = init_elems, .flags = MemFlags.fromAlign(8) } });
        _ = try f.addJmp(gpa, bb_c1, bb_fpost, &.{new_list});

        // F_post: loads `phi_list->elements`, stores `item` into `elements[0]`, returns `phi_list`.
        const phi_list = try f.addBlockParam(gpa, bb_fpost, .ptr);
        const elems = try f.appendInst(gpa, bb_fpost, .load, .ptr, .{ .load = .{ .ptr = phi_list, .off = 16, .flags = MemFlags.fromAlign(8) } });
        _ = try f.appendInst(gpa, bb_fpost, .store, .void, .{ .store = .{ .ptr = elems, .off = 0, .val = item, .flags = MemFlags.fromAlign(8) } });
        _ = try f.addRet(gpa, bb_fpost, &.{phi_list});

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        _ = try gvn.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);

        // `F_post` must now have ZERO `.load` instructions and 2 block params (`phi_list`, `phi_elems`).
        try testing.expectEqual(@as(usize, 2), f.blockConst(bb_fpost).params.items.len);
        for (f.blockConst(bb_fpost).insts.items) |iid| {
            try testing.expect(f.instConst(iid).op != .load);
        }
        // `C1` must forward `init_elems` directly on its edge to `F_post` (zero reload in `C1`).
        const c1_term = f.instConst(f.blockConst(bb_c1).terminator().?);
        const c1_args = f.extraInsts(c1_term.data.jmp.args);
        try testing.expectEqual(@as(usize, 2), c1_args.len);
        try testing.expectEqual(init_elems, c1_args[1]);
    }
}

test "Wave I12: dominated branch predicate folding & leaf 2-address affinity coalescing" {
    const gpa = testing.allocator;
    const t64: TargetConfig = .{ .ptr_bits = 64, .endian = .little };
    try testing.expect(func_cache.CACHE_FORMAT_VERSION >= 53);

    // 1. Dominated redundant branch predicate folding (`simplify_cfg`):
    //    `bb0` tests `p != null` and branches to single-pred `bb_then`; `bb_then` re-tests
    //    `p != null` (with a fresh `int_to_ptr(0)` null constant and fresh `icmp`) before
    //    entering `bb_work`. `simplify_cfg.run` MUST fold `bb_then`'s redundant branch away!
    {
        var f = ir.Func.init("i12_dominated_redundant_null_branch", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const bb_then = try f.addBlock(gpa);
        const bb_work = try f.addBlock(gpa);
        const bb_after = try f.addBlock(gpa);

        const ctx = try f.addBlockParam(gpa, bb0, .ptr);
        const p = try f.appendInst(gpa, bb0, .load, .ptr, .{ .load = .{ .ptr = ctx, .off = 0x20, .flags = MemFlags.fromAlign(8) } });
        const z0 = try f.addIconst(gpa, bb0, .i64, 0);
        const null0 = try f.appendInst(gpa, bb0, .int_to_ptr, .ptr, .{ .un = .{ .a = z0 } });
        const c0 = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = p, .b = null0 } });
        _ = try f.addBrIf(gpa, bb0, c0, bb_then, &.{}, bb_after, &.{});

        const z1 = try f.addIconst(gpa, bb_then, .i64, 0);
        const null1 = try f.appendInst(gpa, bb_then, .int_to_ptr, .ptr, .{ .un = .{ .a = z1 } });
        const c1 = try f.appendInst(gpa, bb_then, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = p, .b = null1 } });
        _ = try f.addBrIf(gpa, bb_then, c1, bb_work, &.{}, bb_after, &.{});

        const v_work = try f.appendInst(gpa, bb_work, .load, .i64, .{ .load = .{ .ptr = p, .off = 0, .flags = MemFlags.fromAlign(8) } });
        _ = try f.addRet(gpa, bb_work, &.{v_work});

        const ret0 = try f.addIconst(gpa, bb_after, .i64, 0);
        _ = try f.addRet(gpa, bb_after, &.{ret0});

        try verify_mod.verify(gpa, &f);
        _ = try simplify_cfg.run(gpa, &f);
        try verify_mod.verify(gpa, &f);

        var br_if_count: usize = 0;
        for (f.blocks.items) |*blk| {
            if (blk.terminator()) |tid| {
                if (f.instConst(tid).op == .br_if) br_if_count += 1;
            }
        }
        try testing.expectEqual(@as(usize, 1), br_if_count);
    }

    // 2. Dominated inverted branch condition (`eq` false arm implies `ne` true):
    //    `bb0: br_if(x == 0, bb_zero, bb_nz)`; `bb_nz: br_if(x != 0, bb_ok, bb_dead)` -> folds to `bb_ok`!
    {
        var f = ir.Func.init("i12_dominated_inverted_branch", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const bb_zero = try f.addBlock(gpa);
        const bb_nz = try f.addBlock(gpa);
        const bb_ok = try f.addBlock(gpa);
        const bb_dead = try f.addBlock(gpa);

        const x = try f.addBlockParam(gpa, bb0, .i64);
        const z0 = try f.addIconst(gpa, bb0, .i64, 0);
        const is_zero = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = x, .b = z0 } });
        _ = try f.addBrIf(gpa, bb0, is_zero, bb_zero, &.{}, bb_nz, &.{});

        const c10 = try f.addIconst(gpa, bb_zero, .i64, 10);
        _ = try f.addRet(gpa, bb_zero, &.{c10});

        const z1 = try f.addIconst(gpa, bb_nz, .i64, 0);
        const is_nz = try f.appendInst(gpa, bb_nz, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = x, .b = z1 } });
        _ = try f.addBrIf(gpa, bb_nz, is_nz, bb_ok, &.{}, bb_dead, &.{});

        const c20 = try f.addIconst(gpa, bb_ok, .i64, 20);
        _ = try f.addRet(gpa, bb_ok, &.{c20});

        const c99 = try f.addIconst(gpa, bb_dead, .i64, 99);
        _ = try f.addRet(gpa, bb_dead, &.{c99});

        try verify_mod.verify(gpa, &f);
        _ = try simplify_cfg.run(gpa, &f);
        try verify_mod.verify(gpa, &f);

        var br_if_count: usize = 0;
        for (f.blocks.items) |*blk| {
            if (blk.terminator()) |tid| {
                if (f.instConst(tid).op == .br_if) br_if_count += 1;
            }
        }
        try testing.expectEqual(@as(usize, 1), br_if_count);
    }

    // 3. Negative: multi-predecessor merge block MUST NOT fold `br_if(c0)` even though one
    //    incoming path dominates a `c0 == true` edge.
    {
        var f = ir.Func.init("i12_multi_pred_no_fold", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const bb_a = try f.addBlock(gpa);
        const bb_b = try f.addBlock(gpa);
        const bb_merge = try f.addBlock(gpa);
        const bb_t = try f.addBlock(gpa);
        const bb_f = try f.addBlock(gpa);

        const x = try f.addBlockParam(gpa, bb0, .i64);
        const flag = try f.addBlockParam(gpa, bb0, .i1);
        const z = try f.addIconst(gpa, bb0, .i64, 0);
        const c0 = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = x, .b = z } });
        _ = try f.addBrIf(gpa, bb0, flag, bb_a, &.{}, bb_b, &.{});

        // `bb_a` tests `c0` -> `bb_merge` on true, `bb_f` on false.
        _ = try f.addBrIf(gpa, bb_a, c0, bb_merge, &.{}, bb_f, &.{});
        // `bb_b` does NOT test `c0`, jumps directly to `bb_merge` (so `c0` is unknown in `bb_merge`!).
        _ = try f.addJmp(gpa, bb_b, bb_merge, &.{});

        _ = try f.addBrIf(gpa, bb_merge, c0, bb_t, &.{}, bb_f, &.{});
        const c1 = try f.addIconst(gpa, bb_t, .i64, 1);
        _ = try f.addRet(gpa, bb_t, &.{c1});
        const c2 = try f.addIconst(gpa, bb_f, .i64, 2);
        _ = try f.addRet(gpa, bb_f, &.{c2});

        try verify_mod.verify(gpa, &f);
        _ = try simplify_cfg.run(gpa, &f);
        try verify_mod.verify(gpa, &f);

        var br_if_count: usize = 0;
        for (f.blocks.items) |*blk| {
            if (blk.terminator()) |tid| {
                if (f.instConst(tid).op == .br_if) br_if_count += 1;
            }
        }
        try testing.expect(br_if_count >= 3);
    }

    // 4. Leaf-function 3-accumulator mix loop (`hash_bytes` shape) in `regalloc`:
    //    Single `initval` feeds all 3 loop-carried block params `(a_phi, b_phi, c_phi)`,
    //    each with a tied 2-address chain inside the loop and a 6-register live set (0 calls).
    //    `regalloc.allocate` MUST:
    //    (a) Keep `used_callee_saved_gp == 0` (ZERO callee-saved pushes in a 6-reg leaf function!)
    //    (b) Keep `(a_phi, a0, a1, a2)` and `(b_phi, b0, b1, b2)` coalesced in separate
    //        pairwise-disjoint affinity groups so `a0->a1->a2` and `b0->b1->b2` emit ZERO
    //        spurious `move_reg` copies!
    {
        // SysV x86_64-like target: 8 caller-saved GP regs (r0..r7), 6 callee-saved GP regs (r8..r13), r14 scratch.
        const sysv_like_target: mach.TargetDesc = .{
            .gp_allocatable = 0b0011_1111_1111_1111,
            .fp_allocatable = 0b0000_1111,
            .gp_caller_saved = 0b0000_0000_1111_1111,
            .gp_callee_saved = 0b0011_1111_0000_0000,
            .fp_caller_saved = 0b0000_0011,
            .fp_callee_saved = 0b0000_1100,
            .scratch_gp = mach.PhysReg.fromIndex(14),
            .scratch_fp = mach.PhysReg.fromIndex(4),
        };
        const r_rax = mach.PhysReg.fromIndex(0);
        const r_rdi = mach.PhysReg.fromIndex(4);
        const r_rsi = mach.PhysReg.fromIndex(3);
        var vf = mach.VFunc.init("i12_leaf_mix", sysv_like_target);
        defer vf.deinit(gpa);

        const b_entry = try vf.addBlock(gpa);
        const b_loop = try vf.addBlock(gpa);
        vf.block(b_loop).loop_depth = 1;
        const b_exit = try vf.addBlock(gpa);

        const v_ptr = try vf.addVReg(gpa, .gp, 8);
        const v_len = try vf.addVReg(gpa, .gp, 4);
        const v_init = try vf.addVReg(gpa, .gp, 4);

        // Entry: fixed SysV args `rdi=ptr`, `rsi=len`, `init = lea(len, const)`.
        _ = try vf.appendInst(gpa, b_entry, 1, &.{
            .{ .vreg = v_ptr, .kind = .def, .constraint = .{ .fixed = r_rdi } },
            .{ .vreg = v_len, .kind = .def, .constraint = .{ .fixed = r_rsi } },
        }, .{});
        _ = try vf.appendInst(gpa, b_entry, 2, &.{
            .{ .vreg = v_init, .kind = .def },
            .{ .vreg = v_len, .kind = .use },
        }, .{});
        _ = try vf.appendInst(gpa, b_entry, 19, &.{}, .{ .flags = .{ .is_terminator = true } });

        // Loop params: `(ptr_p, len_p, a_phi, b_phi, c_phi)` — ALL 3 accumulators seeded from `v_init`!
        const p_ptr = try vf.addBlockParam(gpa, b_loop, .gp, 8);
        const p_len = try vf.addBlockParam(gpa, b_loop, .gp, 4);
        const a_phi = try vf.addBlockParam(gpa, b_loop, .gp, 4);
        const b_phi = try vf.addBlockParam(gpa, b_loop, .gp, 4);
        const c_phi = try vf.addBlockParam(gpa, b_loop, .gp, 4);

        try vf.addEdge(gpa, b_entry, b_loop, &.{ v_ptr, v_len, v_init, v_init, v_init });

        // Loop body (Jenkins 3-word mix round):
        //   a0 = tied(a_phi) + [ptr]
        //   b0 = tied(b_phi) + [ptr+4]
        //   c0 = tied(c_phi) + [ptr+8]
        //   a1 = tied(a0) - c0;  t0 = rot(c0);  a2 = tied(a1) ^ t0;  c1 = lea(c0, b0)
        //   b1 = tied(b0) - a2;  t1 = rot(a2);  b2 = tied(b1) ^ t1;  a3 = lea(a2, c1)
        //   c2 = tied(c1) - b2;  t2 = rot(b2);  c3 = tied(c2) ^ t2;  b3 = lea(b2, a3)
        const a0 = try vf.addVReg(gpa, .gp, 4);
        const b0 = try vf.addVReg(gpa, .gp, 4);
        const c0 = try vf.addVReg(gpa, .gp, 4);
        const a1 = try vf.addVReg(gpa, .gp, 4);
        const t0 = try vf.addVReg(gpa, .gp, 4);
        const a2 = try vf.addVReg(gpa, .gp, 4);
        const c1 = try vf.addVReg(gpa, .gp, 4);
        const b1 = try vf.addVReg(gpa, .gp, 4);
        const t1 = try vf.addVReg(gpa, .gp, 4);
        const b2 = try vf.addVReg(gpa, .gp, 4);
        const a3 = try vf.addVReg(gpa, .gp, 4);
        const c2 = try vf.addVReg(gpa, .gp, 4);
        const t2 = try vf.addVReg(gpa, .gp, 4);
        const c3 = try vf.addVReg(gpa, .gp, 4);
        const b3 = try vf.addVReg(gpa, .gp, 4);
        const ptr_next = try vf.addVReg(gpa, .gp, 8);
        const len_next = try vf.addVReg(gpa, .gp, 4);

        const i_a0 = try vf.appendInst(gpa, b_loop, 10, &.{ .{ .vreg = a0, .kind = .def, .constraint = .{ .tied = 1 } }, .{ .vreg = a_phi, .kind = .use }, .{ .vreg = p_ptr, .kind = .use } }, .{});
        const i_b0 = try vf.appendInst(gpa, b_loop, 10, &.{ .{ .vreg = b0, .kind = .def, .constraint = .{ .tied = 1 } }, .{ .vreg = b_phi, .kind = .use }, .{ .vreg = p_ptr, .kind = .use } }, .{});
        const i_c0 = try vf.appendInst(gpa, b_loop, 10, &.{ .{ .vreg = c0, .kind = .def, .constraint = .{ .tied = 1 } }, .{ .vreg = c_phi, .kind = .use }, .{ .vreg = p_ptr, .kind = .use } }, .{});

        const i_a1 = try vf.appendInst(gpa, b_loop, 11, &.{ .{ .vreg = a1, .kind = .def, .constraint = .{ .tied = 1 } }, .{ .vreg = a0, .kind = .use }, .{ .vreg = c0, .kind = .use } }, .{});
        _ = try vf.appendInst(gpa, b_loop, 12, &.{ .{ .vreg = t0, .kind = .def }, .{ .vreg = c0, .kind = .use } }, .{});
        const i_a2 = try vf.appendInst(gpa, b_loop, 13, &.{ .{ .vreg = a2, .kind = .def, .constraint = .{ .tied = 1 } }, .{ .vreg = a1, .kind = .use }, .{ .vreg = t0, .kind = .use } }, .{});
        _ = try vf.appendInst(gpa, b_loop, 14, &.{ .{ .vreg = c1, .kind = .def }, .{ .vreg = c0, .kind = .use }, .{ .vreg = b0, .kind = .use } }, .{});

        const i_b1 = try vf.appendInst(gpa, b_loop, 11, &.{ .{ .vreg = b1, .kind = .def, .constraint = .{ .tied = 1 } }, .{ .vreg = b0, .kind = .use }, .{ .vreg = a2, .kind = .use } }, .{});
        _ = try vf.appendInst(gpa, b_loop, 12, &.{ .{ .vreg = t1, .kind = .def }, .{ .vreg = a2, .kind = .use } }, .{});
        const i_b2 = try vf.appendInst(gpa, b_loop, 13, &.{ .{ .vreg = b2, .kind = .def, .constraint = .{ .tied = 1 } }, .{ .vreg = b1, .kind = .use }, .{ .vreg = t1, .kind = .use } }, .{});
        _ = try vf.appendInst(gpa, b_loop, 14, &.{ .{ .vreg = a3, .kind = .def }, .{ .vreg = a2, .kind = .use }, .{ .vreg = c1, .kind = .use } }, .{});

        const i_c2 = try vf.appendInst(gpa, b_loop, 11, &.{ .{ .vreg = c2, .kind = .def, .constraint = .{ .tied = 1 } }, .{ .vreg = c1, .kind = .use }, .{ .vreg = b2, .kind = .use } }, .{});
        _ = try vf.appendInst(gpa, b_loop, 12, &.{ .{ .vreg = t2, .kind = .def }, .{ .vreg = b2, .kind = .use } }, .{});
        const i_c3 = try vf.appendInst(gpa, b_loop, 13, &.{ .{ .vreg = c3, .kind = .def, .constraint = .{ .tied = 1 } }, .{ .vreg = c2, .kind = .use }, .{ .vreg = t2, .kind = .use } }, .{});
        _ = try vf.appendInst(gpa, b_loop, 14, &.{ .{ .vreg = b3, .kind = .def }, .{ .vreg = b2, .kind = .use }, .{ .vreg = a3, .kind = .use } }, .{});

        _ = try vf.appendInst(gpa, b_loop, 15, &.{ .{ .vreg = ptr_next, .kind = .def, .constraint = .{ .tied = 1 } }, .{ .vreg = p_ptr, .kind = .use } }, .{});
        _ = try vf.appendInst(gpa, b_loop, 15, &.{ .{ .vreg = len_next, .kind = .def, .constraint = .{ .tied = 1 } }, .{ .vreg = p_len, .kind = .use } }, .{});
        _ = try vf.appendInst(gpa, b_loop, 20, &.{.{ .vreg = len_next, .kind = .use }}, .{ .flags = .{ .is_terminator = true } });

        const ex_c = try vf.addBlockParam(gpa, b_exit, .gp, 4);
        try vf.addEdge(gpa, b_loop, b_loop, &.{ ptr_next, len_next, a3, b3, c3 });
        try vf.addEdge(gpa, b_loop, b_exit, &.{c3});
        _ = try vf.appendInst(gpa, b_exit, 30, &.{
            .{ .vreg = ex_c, .kind = .use, .constraint = .{ .fixed = r_rax } },
        }, .{ .flags = .{ .is_terminator = true, .is_ret = true } });

        var alloc = try regalloc.allocate(gpa, &vf);
        defer alloc.deinit(gpa);

        // (a) ZERO callee-saved GP registers in this 6-reg leaf function!
        try testing.expectEqual(@as(u64, 0), alloc.used_callee_saved_gp);
        // (b) Every tied 2-address step in the disjoint chains coalesces with ZERO pre-move copies!
        const tied_insts = [_]mach.VInstId{ i_a0, i_b0, i_c0, i_a1, i_a2, i_b1, i_b2, i_c2, i_c3 };
        var tied_moves: usize = 0;
        for (tied_insts) |iid| {
            for (alloc.beforeInstEdits(iid)) |ed| {
                if (ed == .move_reg) tied_moves += 1;
            }
        }
        try testing.expectEqual(@as(usize, 0), tied_moves);
    }
}

test "Wave I13 review regression: canonicalCmpOperand rejects lossy ptr_to_int/int_to_ptr and masks iconst" {
    const gpa = testing.allocator;
    const t64: TargetConfig = .{ .ptr_bits = 64, .endian = .little };

    // 1. Negative: `p != null` dominating `p2 = int_to_ptr(.ptr, ptr_to_int(.i32, p))`
    //    MUST NOT fold `p2 != null` (truncating upper 32 bits can turn a non-null pointer into 0!).
    {
        var f = Func.init("i13_neg_lossy_ptr_to_int", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const bb1 = try f.addBlock(gpa);
        const bb2 = try f.addBlock(gpa);
        const bb3 = try f.addBlock(gpa);

        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const z0 = try f.addIconst(gpa, bb0, .i64, 0);
        const null0 = try f.appendInst(gpa, bb0, .int_to_ptr, .ptr, .{ .un = .{ .a = z0 } });
        const cmp0 = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = p, .b = null0 } });
        _ = try f.addBrIf(gpa, bb0, cmp0, bb1, &.{}, bb3, &.{});

        const trunc_i32 = try f.appendInst(gpa, bb1, .ptr_to_int, .i32, .{ .un = .{ .a = p } });
        const p2 = try f.appendInst(gpa, bb1, .int_to_ptr, .ptr, .{ .un = .{ .a = trunc_i32 } });
        const z1 = try f.addIconst(gpa, bb1, .i64, 0);
        const null1 = try f.appendInst(gpa, bb1, .int_to_ptr, .ptr, .{ .un = .{ .a = z1 } });
        const cmp1 = try f.appendInst(gpa, bb1, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = p2, .b = null1 } });
        _ = try f.addBrIf(gpa, bb1, cmp1, bb2, &.{}, bb3, &.{});

        const c1 = try f.addIconst(gpa, bb2, .i64, 1);
        _ = try f.addRet(gpa, bb2, &.{c1});

        const c0 = try f.addIconst(gpa, bb3, .i64, 0);
        _ = try f.addRet(gpa, bb3, &.{c0});

        try verify_mod.verify(gpa, &f);
        _ = try simplify_cfg.run(gpa, &f);
        try verify_mod.verify(gpa, &f);

        // Both branches must survive: bb1's `p2 != null` MUST NOT have been folded away!
        var br_if_count: usize = 0;
        for (f.blocks.items) |*blk| {
            if (blk.terminator()) |tid| {
                if (f.instConst(tid).op == .br_if) br_if_count += 1;
            }
        }
        try testing.expectEqual(@as(usize, 2), br_if_count);
    }

    // 2. Negative: narrow `int_to_ptr(.ptr, x_i32)` MUST NOT peel to `x_i32`.
    {
        var f = Func.init("i13_neg_lossy_int_to_ptr", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const bb1 = try f.addBlock(gpa);
        const bb2 = try f.addBlock(gpa);
        const bb3 = try f.addBlock(gpa);

        const x64 = try f.addBlockParam(gpa, bb0, .i64);
        const p0 = try f.appendInst(gpa, bb0, .int_to_ptr, .ptr, .{ .un = .{ .a = x64 } });
        const z0 = try f.addIconst(gpa, bb0, .i64, 0);
        const null0 = try f.appendInst(gpa, bb0, .int_to_ptr, .ptr, .{ .un = .{ .a = z0 } });
        const cmp0 = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = p0, .b = null0 } });
        _ = try f.addBrIf(gpa, bb0, cmp0, bb1, &.{}, bb3, &.{});

        // `x32 = ptr_to_int(.i32, p0)` truncates; `p_narrow = int_to_ptr(.ptr, x32)` zero-extends.
        const x32 = try f.appendInst(gpa, bb1, .ptr_to_int, .i32, .{ .un = .{ .a = p0 } });
        const p_narrow = try f.appendInst(gpa, bb1, .int_to_ptr, .ptr, .{ .un = .{ .a = x32 } });
        const z1 = try f.addIconst(gpa, bb1, .i64, 0);
        const null1 = try f.appendInst(gpa, bb1, .int_to_ptr, .ptr, .{ .un = .{ .a = z1 } });
        const cmp1 = try f.appendInst(gpa, bb1, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = p_narrow, .b = null1 } });
        _ = try f.addBrIf(gpa, bb1, cmp1, bb2, &.{}, bb3, &.{});

        const c1 = try f.addIconst(gpa, bb2, .i64, 1);
        _ = try f.addRet(gpa, bb2, &.{c1});

        const c0 = try f.addIconst(gpa, bb3, .i64, 0);
        _ = try f.addRet(gpa, bb3, &.{c0});

        try verify_mod.verify(gpa, &f);
        _ = try simplify_cfg.run(gpa, &f);
        try verify_mod.verify(gpa, &f);

        var br_if_count: usize = 0;
        for (f.blocks.items) |*blk| {
            if (blk.terminator()) |tid| {
                if (f.instConst(tid).op == .br_if) br_if_count += 1;
            }
        }
        try testing.expectEqual(@as(usize, 2), br_if_count);
    }

    // 3. Positive: lossless 64-bit `int_to_ptr(.ptr, ptr_to_int(.i64, p))` STILL folds cleanly.
    {
        var f = Func.init("i13_pos_lossless_ptr_roundtrip", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const bb1 = try f.addBlock(gpa);
        const bb2 = try f.addBlock(gpa);
        const bb3 = try f.addBlock(gpa);

        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const z0 = try f.addIconst(gpa, bb0, .i64, 0);
        const null0 = try f.appendInst(gpa, bb0, .int_to_ptr, .ptr, .{ .un = .{ .a = z0 } });
        const cmp0 = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = p, .b = null0 } });
        _ = try f.addBrIf(gpa, bb0, cmp0, bb1, &.{}, bb3, &.{});

        const p_i64 = try f.appendInst(gpa, bb1, .ptr_to_int, .i64, .{ .un = .{ .a = p } });
        const p2 = try f.appendInst(gpa, bb1, .int_to_ptr, .ptr, .{ .un = .{ .a = p_i64 } });
        const z1 = try f.addIconst(gpa, bb1, .i64, 0);
        const null1 = try f.appendInst(gpa, bb1, .int_to_ptr, .ptr, .{ .un = .{ .a = z1 } });
        const cmp1 = try f.appendInst(gpa, bb1, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = p2, .b = null1 } });
        _ = try f.addBrIf(gpa, bb1, cmp1, bb2, &.{}, bb3, &.{});

        const c1 = try f.addIconst(gpa, bb2, .i64, 1);
        _ = try f.addRet(gpa, bb2, &.{c1});

        const c0 = try f.addIconst(gpa, bb3, .i64, 0);
        _ = try f.addRet(gpa, bb3, &.{c0});

        try verify_mod.verify(gpa, &f);
        _ = try simplify_cfg.run(gpa, &f);
        try verify_mod.verify(gpa, &f);

        var br_if_count: usize = 0;
        for (f.blocks.items) |*blk| {
            if (blk.terminator()) |tid| {
                if (f.instConst(tid).op == .br_if) br_if_count += 1;
            }
        }
        try testing.expectEqual(@as(usize, 1), br_if_count);
    }

    // 4. Defensive: unmasked narrow `.i8` `iconst(0x100)` masks to `0` and matches `iconst(0)`.
    {
        var f = Func.init("i13_pos_masked_iconst", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const bb1 = try f.addBlock(gpa);
        const bb2 = try f.addBlock(gpa);
        const bb3 = try f.addBlock(gpa);

        const x8 = try f.addBlockParam(gpa, bb0, .i8);
        const k_unmasked = try f.addIconst(gpa, bb0, .i8, 0x100);
        const cmp0 = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = x8, .b = k_unmasked } });
        _ = try f.addBrIf(gpa, bb0, cmp0, bb1, &.{}, bb3, &.{});

        const k_zero = try f.addIconst(gpa, bb1, .i8, 0);
        const cmp1 = try f.appendInst(gpa, bb1, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = x8, .b = k_zero } });
        _ = try f.addBrIf(gpa, bb1, cmp1, bb2, &.{}, bb3, &.{});

        const c1 = try f.addIconst(gpa, bb2, .i64, 1);
        _ = try f.addRet(gpa, bb2, &.{c1});

        const c0 = try f.addIconst(gpa, bb3, .i64, 0);
        _ = try f.addRet(gpa, bb3, &.{c0});

        _ = try simplify_cfg.run(gpa, &f);

        var br_if_count: usize = 0;
        for (f.blocks.items) |*blk| {
            if (blk.terminator()) |tid| {
                if (f.instConst(tid).op == .br_if) br_if_count += 1;
            }
        }
        try testing.expectEqual(@as(usize, 1), br_if_count);
    }
}

test "Wave I13: portable compiler_barrier blocks GVN/LICM/DSE/DCE and emits zero AArch64 VInsts" {
    const gpa = testing.allocator;
    const t64: TargetConfig = .{ .ptr_bits = 64, .endian = .little };

    // 1. Seqlock pattern: `v1 = load p; compiler_barrier; v2 = load p; ret add(v1, v2)`.
    //    GVN and LICM MUST NOT fold `v2` to `v1`, and DCE MUST NOT delete `compiler_barrier`.
    {
        var f = Func.init("i13_seqlock_compiler_barrier", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const v1 = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = p, .off = 0, .flags = MemFlags.fromAlign(8) } });
        _ = try f.appendInst(gpa, bb0, .compiler_barrier, .void, .{ .none = {} });
        const v2 = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = p, .off = 0, .flags = MemFlags.fromAlign(8) } });
        const sum = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = v1, .b = v2 } });
        _ = try f.addRet(gpa, bb0, &.{sum});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        _ = try gvn.run(gpa, &f, &cfg);
        _ = try licm.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);

        var loads: usize = 0;
        var barriers: usize = 0;
        for (f.blockConst(bb0).insts.items) |iid| {
            const op = f.instConst(iid).op;
            if (op == .load) loads += 1;
            if (op == .compiler_barrier) barriers += 1;
        }
        try testing.expectEqual(@as(usize, 2), loads);
        try testing.expectEqual(@as(usize, 1), barriers);

        // AArch64 ISel emits zero VInsts for `compiler_barrier` (only entry_args, load, load, add, ret).
        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var a64_loads: usize = 0;
        for (isel_res.vfunc.insts.items) |vi| {
            const aop: a64_isel.A64Op = @fromBackingInt(vi.arch_op);
            if (aop == .load) a64_loads += 1;
            try testing.expect(aop != .asm_barrier and aop != .a64_isb);
        }
        try testing.expectEqual(@as(usize, 2), a64_loads);
    }

    // 2. DSE & store-to-load forwarding barrier: `store p, v1; compiler_barrier; x = load p; store p, v2; ret x`.
    //    Neither store may be eliminated and `load p` must NOT forward `v1`.
    {
        var f = Func.init("i13_compiler_barrier_dse", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const v1 = try f.addBlockParam(gpa, bb0, .i64);
        const v2 = try f.addBlockParam(gpa, bb0, .i64);
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p, .val = v1, .off = 0, .flags = MemFlags.fromAlign(8) } });
        _ = try f.appendInst(gpa, bb0, .compiler_barrier, .void, .{ .none = {} });
        const reloaded = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = p, .off = 0, .flags = MemFlags.fromAlign(8) } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p, .val = v2, .off = 0, .flags = MemFlags.fromAlign(8) } });
        _ = try f.addRet(gpa, bb0, &.{reloaded});

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        _ = try gvn.run(gpa, &f, &cfg);
        _ = try licm.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);

        var stores: usize = 0;
        var loads: usize = 0;
        var barriers: usize = 0;
        for (f.blockConst(bb0).insts.items) |iid| {
            const op = f.instConst(iid).op;
            if (op == .store) stores += 1;
            if (op == .load) loads += 1;
            if (op == .compiler_barrier) barriers += 1;
        }
        try testing.expectEqual(@as(usize, 2), stores);
        try testing.expectEqual(@as(usize, 1), loads);
        try testing.expectEqual(@as(usize, 1), barriers);
    }

    // 3. Verifier rejects non-void `compiler_barrier`.
    {
        var bad = Func.init("i13_bad_compiler_barrier_ty", t64);
        defer bad.deinit(gpa);
        const b0 = try bad.addBlock(gpa);
        _ = try bad.appendInst(gpa, b0, .compiler_barrier, .i64, .{ .none = {} });
        _ = try bad.addRet(gpa, b0, &.{});
        try testing.expectError(error.TypeMismatch, verify_mod.verify(gpa, &bad));
    }
}

test "Wave F2: AtomicOrdering in MemFlags, verify, print, func_cache, and atomic_rmw / seq_cst barrier invariants" {
    const gpa = testing.allocator;
    const t64: TargetConfig = .{ .ptr_bits = 64, .endian = .little };

    // 1. `atomic_rmw` and `store` with `is_atomic + ordering=.seq_cst` have `.barrier` memEffect,
    //    `isDeadRemovable() == false`, survive GVN+LICM even at 0 uses, and block load forwarding.
    {
        var f = Func.init("f2_atomic_barrier_and_dce", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);

        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const q = try f.addBlockParam(gpa, bb0, .ptr);
        const v = try f.addBlockParam(gpa, bb0, .i32);

        var sc_flags = MemFlags.fromAlign(4);
        sc_flags.is_atomic = true;
        sc_flags.ordering = .seq_cst;

        const ld1 = try f.appendInst(gpa, bb0, .load, .i32, .{ .load = .{ .ptr = q, .off = 0, .flags = MemFlags.fromAlign(4) } });
        const st_sc = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p, .val = v, .off = 0, .flags = sc_flags } });
        // 0-use `atomic_rmw`: MUST NOT be DCE'd by GVN/LICM!
        const rmw_dead = try f.appendInst(gpa, bb0, .atomic_rmw, .i32, .{ .atomic_rmw = .{ .op = .add, .flags = sc_flags, .ptr = p, .val = v } });
        const ld2 = try f.appendInst(gpa, bb0, .load, .i32, .{ .load = .{ .ptr = q, .off = 0, .flags = MemFlags.fromAlign(4) } });
        const sum = try f.appendInst(gpa, bb0, .add, .i32, .{ .bin = .{ .a = ld1, .b = ld2 } });
        _ = try f.addRet(gpa, bb0, &.{sum});

        try testing.expectEqual(ir.MemEffect.barrier, f.instConst(st_sc).memEffect());
        try testing.expect(!f.instConst(st_sc).isDeadRemovable());
        try testing.expectEqual(ir.MemEffect.barrier, ir.Opcode.atomic_rmw.traits().mem_effect);
        try testing.expectEqual(ir.MemEffect.barrier, f.instConst(rmw_dead).memEffect());
        try testing.expect(!f.instConst(rmw_dead).isDeadRemovable());

        try verify_mod.verify(gpa, &f);

        // Print must include `seq_cst` for sequentially-consistent atomic store.
        var aw: std.Io.Writer.Allocating = .init(gpa);
        defer aw.deinit();
        try print_mod.writeFunc(&aw.writer, &f, null);
        try testing.expect(std.mem.indexOf(u8, aw.written(), "atomic seq_cst") != null);

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        _ = try gvn.run(gpa, &f, &cfg);
        _ = try licm.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);

        var n_loads: usize = 0;
        var n_stores: usize = 0;
        var n_rmws: usize = 0;
        for (f.blockConst(bb0).insts.items) |iid| {
            switch (f.instConst(iid).op) {
                .load => n_loads += 1,
                .store => n_stores += 1,
                .atomic_rmw => n_rmws += 1,
                else => {},
            }
        }
        try testing.expectEqual(@as(usize, 2), n_loads);
        try testing.expectEqual(@as(usize, 1), n_stores);
        try testing.expectEqual(@as(usize, 1), n_rmws);
    }

    // 2. Verifier rejects invalid `MemFlags.ordering` combinations.
    {
        // Non-atomic store with ordering != .unordered -> TypeMismatch.
        var bad1 = Func.init("f2_bad_non_atomic_ordering", t64);
        defer bad1.deinit(gpa);
        const b0 = try bad1.addBlock(gpa);
        const p = try bad1.addBlockParam(gpa, b0, .ptr);
        const v = try bad1.addBlockParam(gpa, b0, .i32);
        var fl = MemFlags.fromAlign(4);
        fl.ordering = .seq_cst;
        _ = try bad1.appendInst(gpa, b0, .store, .void, .{ .store = .{ .ptr = p, .val = v, .off = 0, .flags = fl } });
        _ = try bad1.addRet(gpa, b0, &.{});
        try testing.expectError(error.TypeMismatch, verify_mod.verify(gpa, &bad1));
    }
    {
        // Atomic store with `.acquire` -> TypeMismatch.
        var bad2 = Func.init("f2_bad_atomic_store_acquire", t64);
        defer bad2.deinit(gpa);
        const b0 = try bad2.addBlock(gpa);
        const p = try bad2.addBlockParam(gpa, b0, .ptr);
        const v = try bad2.addBlockParam(gpa, b0, .i32);
        var fl = MemFlags.fromAlign(4);
        fl.is_atomic = true;
        fl.ordering = .acquire;
        _ = try bad2.appendInst(gpa, b0, .store, .void, .{ .store = .{ .ptr = p, .val = v, .off = 0, .flags = fl } });
        _ = try bad2.addRet(gpa, b0, &.{});
        try testing.expectError(error.TypeMismatch, verify_mod.verify(gpa, &bad2));
    }
    {
        // Atomic load with `.release` -> TypeMismatch.
        var bad3 = Func.init("f2_bad_atomic_load_release", t64);
        defer bad3.deinit(gpa);
        try bad3.addRetType(gpa, .i32);
        const b0 = try bad3.addBlock(gpa);
        const p = try bad3.addBlockParam(gpa, b0, .ptr);
        var fl = MemFlags.fromAlign(4);
        fl.is_atomic = true;
        fl.ordering = .release;
        const ld = try bad3.appendInst(gpa, b0, .load, .i32, .{ .load = .{ .ptr = p, .off = 0, .flags = fl } });
        _ = try bad3.addRet(gpa, b0, &.{ld});
        try testing.expectError(error.TypeMismatch, verify_mod.verify(gpa, &bad3));
    }

    // 3. `func_cache.computeKey` MUST distinguish `.release` vs `.seq_cst` atomic stores.
    {
        var f_rel = Func.init("f2_cache_rel", t64);
        defer f_rel.deinit(gpa);
        var f_sc = Func.init("f2_cache_rel", t64);
        defer f_sc.deinit(gpa);

        const b_rel = try f_rel.addBlock(gpa);
        const p_rel = try f_rel.addBlockParam(gpa, b_rel, .ptr);
        const v_rel = try f_rel.addBlockParam(gpa, b_rel, .i32);
        var fl_rel = MemFlags.fromAlign(4);
        fl_rel.is_atomic = true;
        fl_rel.ordering = .release;
        _ = try f_rel.appendInst(gpa, b_rel, .store, .void, .{ .store = .{ .ptr = p_rel, .val = v_rel, .off = 0, .flags = fl_rel } });
        _ = try f_rel.addRet(gpa, b_rel, &.{});

        const b_sc = try f_sc.addBlock(gpa);
        const p_sc = try f_sc.addBlockParam(gpa, b_sc, .ptr);
        const v_sc = try f_sc.addBlockParam(gpa, b_sc, .i32);
        var fl_sc = MemFlags.fromAlign(4);
        fl_sc.is_atomic = true;
        fl_sc.ordering = .seq_cst;
        _ = try f_sc.appendInst(gpa, b_sc, .store, .void, .{ .store = .{ .ptr = p_sc, .val = v_sc, .off = 0, .flags = fl_sc } });
        _ = try f_sc.addRet(gpa, b_sc, &.{});

        const cfg_cache = defaultTestCacheConfig();
        var kr_rel = try func_cache.computeKey(gpa, &f_rel, cfg_cache);
        defer kr_rel.deinit(gpa);
        var kr_sc = try func_cache.computeKey(gpa, &f_sc, cfg_cache);
        defer kr_sc.deinit(gpa);
        try testing.expect(!std.mem.eql(u8, &kr_rel.digest, &kr_sc.digest));
    }
}

test "Wave F3: eval fmin/fmax IEEE-754 minNum/maxNum semantics, 2-reg FP/mixed ret verify, and cache v60" {
    const gpa = testing.allocator;
    const t64: TargetConfig = .{ .ptr_bits = 64, .endian = .little };

    try testing.expect(func_cache.CACHE_FORMAT_VERSION >= 60);

    // 1. `eval` f32 & f64 `.fmin`/`.fmax` exact IEEE-754 minimumNumber/maximumNumber semantics:
    //    - (NaN, x) -> x, (x, NaN) -> x, (NaN, NaN) -> NaN
    //    - (-0.0, +0.0) and (+0.0, -0.0): fmin -> -0.0, fmax -> +0.0 (commutative!)
    //    - ±Inf, subnormals, negatives
    {
        const pos_zero_32: u32 = 0x0000_0000;
        const neg_zero_32: u32 = 0x8000_0000;
        const one_32: u32 = @bitCast(@as(f32, 1.0));
        const neg_two_32: u32 = @bitCast(@as(f32, -2.5));
        const sub_32: u32 = 0x0000_0001;
        const neg_sub_32: u32 = 0x8000_0001;
        const inf_32: u32 = @bitCast(std.math.inf(f32));
        const ninf_32: u32 = @bitCast(-std.math.inf(f32));
        const qnan_32: u32 = @bitCast(std.math.nan(f32));

        const Case32 = struct { op: ir.Opcode, a: u32, b: u32, want: u32, check_nan: bool = false };
        const cases32 = [_]Case32{
            .{ .op = .fmin, .a = one_32, .b = neg_two_32, .want = neg_two_32 },
            .{ .op = .fmax, .a = one_32, .b = neg_two_32, .want = one_32 },
            .{ .op = .fmin, .a = neg_zero_32, .b = pos_zero_32, .want = neg_zero_32 },
            .{ .op = .fmin, .a = pos_zero_32, .b = neg_zero_32, .want = neg_zero_32 },
            .{ .op = .fmax, .a = neg_zero_32, .b = pos_zero_32, .want = pos_zero_32 },
            .{ .op = .fmax, .a = pos_zero_32, .b = neg_zero_32, .want = pos_zero_32 },
            .{ .op = .fmin, .a = qnan_32, .b = one_32, .want = one_32 },
            .{ .op = .fmin, .a = one_32, .b = qnan_32, .want = one_32 },
            .{ .op = .fmax, .a = qnan_32, .b = neg_zero_32, .want = neg_zero_32 },
            .{ .op = .fmax, .a = neg_zero_32, .b = qnan_32, .want = neg_zero_32 },
            .{ .op = .fmin, .a = qnan_32, .b = qnan_32, .want = 0, .check_nan = true },
            .{ .op = .fmax, .a = qnan_32, .b = qnan_32, .want = 0, .check_nan = true },
            .{ .op = .fmin, .a = inf_32, .b = ninf_32, .want = ninf_32 },
            .{ .op = .fmax, .a = inf_32, .b = ninf_32, .want = inf_32 },
            .{ .op = .fmin, .a = sub_32, .b = neg_sub_32, .want = neg_sub_32 },
            .{ .op = .fmax, .a = sub_32, .b = neg_sub_32, .want = sub_32 },
        };
        for (cases32) |c| {
            var f = Func.init("f3_eval_f32", t64);
            defer f.deinit(gpa);
            try f.addRetType(gpa, .f32);
            const bb0 = try f.addBlock(gpa);
            const a = try f.addBlockParam(gpa, bb0, .f32);
            const b = try f.addBlockParam(gpa, bb0, .f32);
            const r = try f.appendInst(gpa, bb0, c.op, .f32, .{ .bin = .{ .a = a, .b = b } });
            _ = try f.addRet(gpa, bb0, &.{r});
            try verify_mod.verify(gpa, &f);
            const res = evalSsaFunc(&f, &.{ c.a, c.b });
            switch (res) {
                .ok => |v| {
                    const got: u32 = @truncate(v);
                    if (c.check_nan) {
                        try testing.expect(std.math.isNan(@as(f32, @bitCast(got))));
                    } else {
                        try testing.expectEqual(c.want, got);
                    }
                },
                else => return error.TestUnexpectedResult,
            }
        }
    }
    {
        const pos_zero_64: u64 = 0x0000_0000_0000_0000;
        const neg_zero_64: u64 = 0x8000_0000_0000_0000;
        const pi_64: u64 = @bitCast(@as(f64, 3.141592653589793));
        const qnan_64: u64 = @bitCast(std.math.nan(f64));
        const Case64 = struct { op: ir.Opcode, a: u64, b: u64, want: u64, check_nan: bool = false };
        const cases64 = [_]Case64{
            .{ .op = .fmin, .a = neg_zero_64, .b = pos_zero_64, .want = neg_zero_64 },
            .{ .op = .fmin, .a = pos_zero_64, .b = neg_zero_64, .want = neg_zero_64 },
            .{ .op = .fmax, .a = neg_zero_64, .b = pos_zero_64, .want = pos_zero_64 },
            .{ .op = .fmax, .a = pos_zero_64, .b = neg_zero_64, .want = pos_zero_64 },
            .{ .op = .fmin, .a = qnan_64, .b = pi_64, .want = pi_64 },
            .{ .op = .fmin, .a = pi_64, .b = qnan_64, .want = pi_64 },
            .{ .op = .fmax, .a = qnan_64, .b = qnan_64, .want = 0, .check_nan = true },
        };
        for (cases64) |c| {
            var f = Func.init("f3_eval_f64", t64);
            defer f.deinit(gpa);
            try f.addRetType(gpa, .f64);
            const bb0 = try f.addBlock(gpa);
            const a = try f.addBlockParam(gpa, bb0, .f64);
            const b = try f.addBlockParam(gpa, bb0, .f64);
            const r = try f.appendInst(gpa, bb0, c.op, .f64, .{ .bin = .{ .a = a, .b = b } });
            _ = try f.addRet(gpa, bb0, &.{r});
            try verify_mod.verify(gpa, &f);
            const res = evalSsaFunc(&f, &.{ c.a, c.b });
            switch (res) {
                .ok => |v| {
                    if (c.check_nan) {
                        try testing.expect(std.math.isNan(@as(f64, @bitCast(v))));
                    } else {
                        try testing.expectEqual(c.want, v);
                    }
                },
                else => return error.TestUnexpectedResult,
            }
        }
    }

    // 2. Verifier accepts SysV 2-register SSE and mixed GP+SSE returns and `call` + `call_ret2`.
    const sysv_cc: u8 = @intCast(@backingInt(std.builtin.CallingConvention.Tag.x86_64_sysv));
    const pairs = [_][2]ir.ScalarType{
        .{ .f64, .f32 }, // 12B { f32, f32, f32 }
        .{ .f64, .f64 }, // 16B { f64, f64 } / { f32, f32, f32, f32 }
        .{ .i64, .f64 }, // 16B { i64, f64 }
        .{ .f64, .i64 }, // 16B { f64, i64 }
    };
    for (pairs) |pair| {
        var f = Func.init("f3_sysv_ret_pair_verify", t64);
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        try f.addRetType(gpa, pair[0]);
        try f.addRetType(gpa, pair[1]);
        const bb0 = try f.addBlock(gpa);
        const c0 = try f.addCall(gpa, bb0, pair[0], .nav, 77, sysv_cc, &.{});
        const c1 = try f.appendInst(gpa, bb0, .call_ret2, pair[1], .{ .un = .{ .a = c0 } });
        _ = try f.addRet(gpa, bb0, &.{ c0, c1 });
        try verify_mod.verify(gpa, &f);
    }
}

test "Wave F4: vstore_trunc & vrev verify, print, func_cache v61, and AArch64 unsupported rejection" {
    const gpa = testing.allocator;
    const t64 = ir.TargetConfig{ .ptr_bits = 64, .endian = .little };
    try testing.expect(func_cache.CACHE_FORMAT_VERSION >= 61);

    // 1. Valid `.vstore_trunc` (all 4 pairs) and `.vrev` (all 6 elem types) verify, print,
    //    produce distinct cache keys per operand/elem/flag, and are cleanly rejected on AArch64.
    const pairs = [_][2]ir.VecElem{
        .{ .i32, .i8 },
        .{ .i32, .i16 },
        .{ .i16, .i8 },
        .{ .i64, .i32 },
    };
    var prev_digest: ?[32]u8 = null;
    for (pairs) |pair| {
        var f = Func.init("f4_vstore_trunc_ok", t64);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const v = try f.addBlockParam(gpa, bb0, .v256);
        _ = try f.appendInst(gpa, bb0, .vstore_trunc, .void, .{ .vstore_trunc = .{
            .src_elem = pair[0],
            .dst_elem = pair[1],
            .flags = ir.MemFlags.fromAlign(1),
            .ptr = p,
            .val = v,
            .off = 4,
        } });
        _ = try f.addRet(gpa, bb0, &.{});
        try verify_mod.verify(gpa, &f);

        var aw: std.Io.Writer.Allocating = .init(gpa);
        defer aw.deinit();
        try print_mod.writeFunc(&aw.writer, &f, null);
        try testing.expect(std.mem.indexOf(u8, aw.written(), "vstore_trunc") != null);

        var key = try func_cache.computeKey(gpa, &f, defaultTestCacheConfig());
        defer key.deinit(gpa);
        if (prev_digest) |pd| {
            try testing.expect(!std.mem.eql(u8, &pd, &key.digest));
        }
        prev_digest = key.digest;

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        try testing.expectError(error.Unsupported, a64_isel.select(gpa, &f, &cfg, .{}));
    }

    // 2. Verifier rejects invalid `.vstore_trunc` type pairs and non-void return type.
    {
        var bad = Func.init("f4_vstore_trunc_bad_pair", t64);
        defer bad.deinit(gpa);
        const bb0 = try bad.addBlock(gpa);
        const p = try bad.addBlockParam(gpa, bb0, .ptr);
        const v = try bad.addBlockParam(gpa, bb0, .v128);
        _ = try bad.appendInst(gpa, bb0, .vstore_trunc, .void, .{ .vstore_trunc = .{
            .src_elem = .f32,
            .dst_elem = .i16,
            .flags = ir.MemFlags.fromAlign(1),
            .ptr = p,
            .val = v,
            .off = 0,
        } });
        _ = try bad.addRet(gpa, bb0, &.{});
        try testing.expectError(error.TypeMismatch, verify_mod.verify(gpa, &bad));
    }

    // 3. `.vrev` verifies, prints, distinguishes cache keys across elems, and rejects AArch64.
    var prev_rev: ?[32]u8 = null;
    for ([_]ir.VecElem{ .i8, .i16, .i32, .i64, .f32, .f64 }) |elem| {
        var f = Func.init("f4_vrev_ok", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .v256);
        const bb0 = try f.addBlock(gpa);
        const v = try f.addBlockParam(gpa, bb0, .v256);
        const r = try f.appendInst(gpa, bb0, .vrev, .v256, .{ .vrev = .{ .elem = elem, .a = v } });
        _ = try f.addRet(gpa, bb0, &.{r});
        try verify_mod.verify(gpa, &f);

        var aw: std.Io.Writer.Allocating = .init(gpa);
        defer aw.deinit();
        try print_mod.writeFunc(&aw.writer, &f, null);
        try testing.expect(std.mem.indexOf(u8, aw.written(), "vrev") != null);

        var key = try func_cache.computeKey(gpa, &f, defaultTestCacheConfig());
        defer key.deinit(gpa);
        if (prev_rev) |pd| {
            try testing.expect(!std.mem.eql(u8, &pd, &key.digest));
        }
        prev_rev = key.digest;

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        try testing.expectError(error.Unsupported, a64_isel.select(gpa, &f, &cfg, .{}));
    }

    // 4. `VecConfig` cache key distinguishes `has_store_trunc` and `has_vrev`.
    {
        var f = Func.init("f4_vec_cfg_key", t64);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        _ = try f.addRet(gpa, bb0, &.{});
        const c0 = defaultTestCacheConfig();
        var c1 = c0;
        c1.vec_cfg.has_store_trunc = true;
        var c2 = c0;
        c2.vec_cfg.has_vrev = true;
        var k0 = try func_cache.computeKey(gpa, &f, c0);
        defer k0.deinit(gpa);
        var k1 = try func_cache.computeKey(gpa, &f, c1);
        defer k1.deinit(gpa);
        var k2 = try func_cache.computeKey(gpa, &f, c2);
        defer k2.deinit(gpa);
        try testing.expect(!std.mem.eql(u8, &k0.digest, &k1.digest));
        try testing.expect(!std.mem.eql(u8, &k0.digest, &k2.digest));
        try testing.expect(!std.mem.eql(u8, &k1.digest, &k2.digest));
    }
}

test "Wave F5: vinterleave_lo & vinterleave_hi verify, print, evalVecSsa, func_cache v62, and AArch64 rejection" {
    const gpa = testing.allocator;
    const t64 = ir.TargetConfig{ .ptr_bits = 64, .endian = .little };
    try testing.expect(func_cache.CACHE_FORMAT_VERSION >= 62);

    // 1. All 6 `VecElem`s x both `v128`/`v256` x both `vinterleave_lo`/`vinterleave_hi`:
    //    verify, print, hash distinctly in `func_cache`, evaluate bit-exactly in `evalVecSsa`,
    //    and reject cleanly on AArch64.
    var prev_digest: ?[32]u8 = null;
    for ([_]ir.ScalarType{ .v128, .v256 }) |vty| {
        const total_bytes: usize = if (vty == .v256) 32 else 16;
        for ([_]ir.VecElem{ .i8, .i16, .i32, .i64, .f32, .f64 }) |elem| {
            const eb: usize = elem.byteSize();
            const lanes = total_bytes / eb;
            const half_lanes = lanes / 2;
            for ([_]ir.Opcode{ .vinterleave_lo, .vinterleave_hi }) |op| {
                var f = Func.init("f5_vinterleave_ok", t64);
                defer f.deinit(gpa);
                const bb0 = try f.addBlock(gpa);
                const pa = try f.addBlockParam(gpa, bb0, .ptr);
                const pb = try f.addBlockParam(gpa, bb0, .ptr);
                const pd = try f.addBlockParam(gpa, bb0, .ptr);
                const va = try f.appendInst(gpa, bb0, .load, vty, .{ .load = .{ .ptr = pa, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
                const vb = try f.appendInst(gpa, bb0, .load, vty, .{ .load = .{ .ptr = pb, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
                const vi = try f.appendInst(gpa, bb0, op, vty, .{ .vinterleave = .{ .elem = elem, .a = va, .b = vb } });
                _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = pd, .val = vi, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
                _ = try f.addRet(gpa, bb0, &.{});
                try verify_mod.verify(gpa, &f);

                var aw: std.Io.Writer.Allocating = .init(gpa);
                defer aw.deinit();
                try print_mod.writeFunc(&aw.writer, &f, null);
                try testing.expect(std.mem.indexOf(u8, aw.written(), @tagName(op)) != null);

                var key = try func_cache.computeKey(gpa, &f, defaultTestCacheConfig());
                defer key.deinit(gpa);
                if (prev_digest) |pd_hash| {
                    try testing.expect(!std.mem.eql(u8, &pd_hash, &key.digest));
                }
                prev_digest = key.digest;

                var cfg = try Cfg.compute(gpa, &f);
                defer cfg.deinit(gpa);
                if (vty == .v128) {
                    var a64_res = try a64_isel.select(gpa, &f, &cfg, .{});
                    defer a64_res.deinit(gpa);
                    const want_op: a64_isel.A64Op = if (op == .vinterleave_lo) .vinterleave_lo else .vinterleave_hi;
                    var saw_op = false;
                    for (a64_res.vfunc.insts.items) |vinst| {
                        if (@as(a64_isel.A64Op, @fromBackingInt(vinst.arch_op)) == want_op) saw_op = true;
                    }
                    try testing.expect(saw_op);
                } else {
                    try testing.expectError(error.Unsupported, a64_isel.select(gpa, &f, &cfg, .{}));
                }

                // Runtime lane check via `evalVecSsa`.
                var mem: [128]u8 = @splat(0);
                for (0..total_bytes) |bi| {
                    mem[bi] = @intCast(0x10 + bi);
                    mem[32 + bi] = @intCast(0x80 + bi);
                }
                _ = helpers.evalVecSsa(&f, &mem, &.{ 0, 32, 64 });
                const base_lane: usize = if (op == .vinterleave_lo) 0 else half_lanes;
                for (0..half_lanes) |k| {
                    const exp_a = mem[(base_lane + k) * eb ..][0..eb];
                    const exp_b = mem[32 + (base_lane + k) * eb ..][0..eb];
                    try testing.expectEqualSlices(u8, exp_a, mem[64 + (2 * k) * eb ..][0..eb]);
                    try testing.expectEqualSlices(u8, exp_b, mem[64 + (2 * k + 1) * eb ..][0..eb]);
                }
            }
        }
    }

    // 2. Verifier rejects mismatched vector widths and non-vector types.
    {
        var bad = Func.init("f5_vinterleave_bad_ty", t64);
        defer bad.deinit(gpa);
        const bb0 = try bad.addBlock(gpa);
        const a = try bad.addBlockParam(gpa, bb0, .v128);
        const b = try bad.addBlockParam(gpa, bb0, .v256);
        _ = try bad.appendInst(gpa, bb0, .vinterleave_lo, .v128, .{ .vinterleave = .{ .elem = .i32, .a = a, .b = b } });
        _ = try bad.addRet(gpa, bb0, &.{});
        try testing.expectError(error.TypeMismatch, verify_mod.verify(gpa, &bad));
    }

    // 3. `VecConfig` cache key distinguishes `has_vinterleave`.
    {
        var f = Func.init("f5_vec_cfg_key", t64);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        _ = try f.addRet(gpa, bb0, &.{});
        const c0 = defaultTestCacheConfig();
        var c1 = c0;
        c1.vec_cfg.has_vinterleave = true;
        var k0 = try func_cache.computeKey(gpa, &f, c0);
        defer k0.deinit(gpa);
        var k1 = try func_cache.computeKey(gpa, &f, c1);
        defer k1.deinit(gpa);
        try testing.expect(!std.mem.eql(u8, &k0.digest, &k1.digest));
    }
}

test "Wave X2: func_cache differentiates has_fast_shld_imm and bumps CACHE_FORMAT_VERSION >= 64" {
    const gpa = testing.allocator;
    const t64 = ir.TargetConfig{ .ptr_bits = 64, .endian = .little };
    try testing.expect(func_cache.CACHE_FORMAT_VERSION >= 64);

    var f = Func.init("x2_cache_fast_shld_imm", t64);
    defer f.deinit(gpa);
    try f.addRetType(gpa, .i64);
    const bb0 = try f.addBlock(gpa);
    const hi = try f.addBlockParam(gpa, bb0, .i64);
    const lo = try f.addBlockParam(gpa, bb0, .i64);
    const c7 = try f.addIconst(gpa, bb0, .i64, 7);
    const c57 = try f.addIconst(gpa, bb0, .i64, 57);
    const s1 = try f.appendInst(gpa, bb0, .shl, .i64, .{ .bin = .{ .a = hi, .b = c7 } });
    const s2 = try f.appendInst(gpa, bb0, .shr_u, .i64, .{ .bin = .{ .a = lo, .b = c57 } });
    const out = try f.appendInst(gpa, bb0, .bit_or, .i64, .{ .bin = .{ .a = s1, .b = s2 } });
    _ = try f.addRet(gpa, bb0, &.{out});

    var cfg_off = defaultTestCacheConfig();
    cfg_off.isel_opts.has_fast_shld_imm = false;
    var cfg_on = defaultTestCacheConfig();
    cfg_on.isel_opts.has_fast_shld_imm = true;

    var k_off = try func_cache.computeKey(gpa, &f, cfg_off);
    defer k_off.deinit(gpa);
    var k_on = try func_cache.computeKey(gpa, &f, cfg_on);
    defer k_on.deinit(gpa);

    try testing.expect(!std.mem.eql(u8, &k_off.digest, &k_on.digest));
}

test "Wave X3: func_cache version >= 65, all 8 IselFlags + 2 VecConfig flags, and new IR op verify/print/eval/vec_loop" {
    const gpa = testing.allocator;
    const t64 = ir.TargetConfig{ .ptr_bits = 64, .endian = .little };
    try testing.expect(func_cache.CACHE_FORMAT_VERSION >= 65);

    // 1. Verify `func_cache.computeKey` distinguishes every Wave X3 `IselFlags` & `VecConfig` bit.
    {
        var f = Func.init("x3_cache_flags", t64);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        _ = try f.addRet(gpa, bb0, &.{});

        const base = defaultTestCacheConfig();
        var k_base = try func_cache.computeKey(gpa, &f, base);
        defer k_base.deinit(gpa);

        const isel_fields = .{
            "has_sse4_2",
            "has_crc32",
            "has_f16c",
            "has_pclmul",
            "has_aes",
            "has_vaes",
            "has_sha",
            "has_prfchw",
        };
        inline for (isel_fields) |fname| {
            var alt = base;
            @field(alt.isel_opts, fname) = !@field(alt.isel_opts, fname);
            var k_alt = try func_cache.computeKey(gpa, &f, alt);
            defer k_alt.deinit(gpa);
            try testing.expect(!std.mem.eql(u8, &k_base.digest, &k_alt.digest));
        }

        const vec_fields = .{
            "has_float_div_sqrt",
            "has_vec_dsp",
        };
        inline for (vec_fields) |fname| {
            var alt = base;
            @field(alt.vec_cfg, fname) = !@field(alt.vec_cfg, fname);
            var k_alt = try func_cache.computeKey(gpa, &f, alt);
            defer k_alt.deinit(gpa);
            try testing.expect(!std.mem.eql(u8, &k_base.digest, &k_alt.digest));
        }
    }

    // 2. Verify, print, hash, and check AArch64 handling for all new Wave X3 IR opcodes.
    {
        var f = Func.init("x3_ir_ops", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const x_f32 = try f.addBlockParam(gpa, bb0, .f32);
        const acc = try f.addBlockParam(gpa, bb0, .i64);
        const byte_v = try f.addBlockParam(gpa, bb0, .i8);
        const va = try f.appendInst(gpa, bb0, .load, .v128, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        const vb = try f.appendInst(gpa, bb0, .load, .v128, .{ .load = .{ .ptr = p, .off = 16, .flags = ir.MemFlags.fromAlign(1) } });

        _ = try f.appendInst(gpa, bb0, .prefetch, .void, .{ .prefetch = .{ .ptr = p, .rw = 1, .locality = 3, .cache = 0 } });
        const h16 = try f.appendInst(gpa, bb0, .f32_to_f16, .i16, .{ .un = .{ .a = x_f32 } });
        const f32_rt = try f.appendInst(gpa, bb0, .f16_to_f32, .f32, .{ .un = .{ .a = h16 } });
        const f32_bits = try f.appendInst(gpa, bb0, .bitcast, .i32, .{ .un = .{ .a = f32_rt } });
        const f32_z = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = f32_bits } });

        const v_div = try f.appendInst(gpa, bb0, .vbin, .v128, .{ .vbin = .{ .op = .div, .elem = .f32, .a = va, .b = vb } });
        const v_uavg = try f.appendInst(gpa, bb0, .vbin, .v128, .{ .vbin = .{ .op = .uavg, .elem = .i8, .a = va, .b = vb } });
        const v_madd = try f.appendInst(gpa, bb0, .vbin, .v128, .{ .vbin = .{ .op = .maddwd, .elem = .i16, .a = va, .b = vb } });
        const v_abs = try f.appendInst(gpa, bb0, .vun, .v128, .{ .vun = .{ .op = .abs, .elem = .i32, .a = v_madd } });
        const v_sq = try f.appendInst(gpa, bb0, .vun, .v128, .{ .vun = .{ .op = .fsqrt, .elem = .f32, .a = v_div } });
        const v_al = try f.appendInst(gpa, bb0, .valignr, .v128, .{ .valignr = .{ .imm = 4, .a = v_uavg, .b = v_abs } });
        const v_vs = try f.appendInst(gpa, bb0, .vshift, .v128, .{ .vshift = .{ .op = .shl, .elem = .i32, .per_lane = true, .a = v_al, .cnt = vb } });
        const v_cl = try f.appendInst(gpa, bb0, .x86_pclmulqdq, .v128, .{ .valignr = .{ .imm = 0x10, .a = v_vs, .b = v_sq } });
        const v_ae = try f.appendInst(gpa, bb0, .x86_aes, .v128, .{ .x86_aes = .{ .op = .enc, .imm = 0, .a = v_cl, .b = vb } });
        const v_sh = try f.appendInst(gpa, bb0, .x86_sha256, .v128, .{ .x86_sha256 = .{ .op = .rnds2, .a = v_ae, .b = va, .c = vb } });
        const v_lo = try f.appendInst(gpa, bb0, .vextract, .i64, .{ .vextract = .{ .elem = .i64, .lane = 0, .a = v_sh } });
        const crc = try f.appendInst(gpa, bb0, .x86_crc32, .i64, .{ .bin = .{ .a = acc, .b = byte_v } });
        const x1 = try f.appendInst(gpa, bb0, .bit_xor, .i64, .{ .bin = .{ .a = crc, .b = f32_z } });
        const out = try f.appendInst(gpa, bb0, .bit_xor, .i64, .{ .bin = .{ .a = x1, .b = v_lo } });
        _ = try f.addRet(gpa, bb0, &.{out});

        try verify_mod.verify(gpa, &f);

        var aw: std.Io.Writer.Allocating = .init(gpa);
        defer aw.deinit();
        try print_mod.writeFunc(&aw.writer, &f, null);
        const printed = aw.written();
        for ([_][]const u8{
            "prefetch",
            "f32_to_f16",
            "vbin div",
            "vbin uavg",
            "vbin maddwd",
            "vun abs",
            "vun fsqrt",
            "valignr",
            "per_lane",
            "x86_crc32",
            "x86_pclmulqdq",
            "x86_aes",
            "x86_sha256",
        }) |needle| {
            try testing.expect(std.mem.indexOf(u8, printed, needle) != null);
        }

        // GVN must preserve non-commutativity of `.vbin .div` and keep IR valid.
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        _ = try gvn.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);

        // AArch64 must cleanly reject x86-specific ops.
        try testing.expectError(error.Unsupported, a64_isel.select(gpa, &f, &cfg, .{}));
    }

    // 3. `vec_loop` auto-vectorization for Wave X3 DSP ops:
    //    (a) `uavg` (`(zext(a[i]) + zext(b[i]) + 1) >> 1` -> `.vbin .uavg`)
    //    (b) `abs` (`select(x < 0, -x, x)` -> `.vun .abs`)
    //    (c) `maddwd` (`acc += sext(a[i]: i16) * sext(b[i]: i16)` -> `.vbin .maddwd`)
    //    (d) `fdiv` + `fsqrt` -> `.vbin .div` + `.vun .fsqrt`
    const x3_vcfg: vec_loop.VecConfig = .{
        .vec_bytes = 32,
        .unroll_factor = 2,
        .has_int_mul_i16 = true,
        .has_int_mul_i32 = true,
        .has_float_vec = true,
        .has_int_minmax = true,
        .has_load_ext = true,
        .has_fma = true,
        .has_vselect = true,
        .has_vshift = true,
        .has_store_trunc = true,
        .has_vrev = true,
        .has_vinterleave = true,
        .has_float_div_sqrt = true,
        .has_vec_dsp = true,
    };

    // 3a. `uavg` (`vpavgb`)
    {
        var f = Func.init("x3_vec_uavg_u8", t64);
        defer f.deinit(gpa);
        const bb_ent = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_body = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);
        const pa = try f.addBlockParam(gpa, bb_ent, .ptr);
        const pb = try f.addBlockParam(gpa, bb_ent, .ptr);
        const pd = try f.addBlockParam(gpa, bb_ent, .ptr);
        const n = try f.addBlockParam(gpa, bb_ent, .i64);
        const c0 = try f.addIconst(gpa, bb_ent, .i64, 0);
        const c1_64 = try f.addIconst(gpa, bb_ent, .i64, 1);
        const c1_32 = try f.addIconst(gpa, bb_ent, .i32, 1);
        _ = try f.addJmp(gpa, bb_ent, bb_hdr, &.{c0});
        const iv = try f.addBlockParam(gpa, bb_hdr, .i64);
        const cond = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = iv, .b = n } });
        _ = try f.addBrIf(gpa, bb_hdr, cond, bb_body, &.{}, bb_exit, &.{});
        const ptr_a = try f.appendInst(gpa, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = pa, .b = iv } });
        const ptr_b = try f.appendInst(gpa, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = pb, .b = iv } });
        const ptr_d = try f.appendInst(gpa, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = pd, .b = iv } });
        const la = try f.appendInst(gpa, bb_body, .load, .i8, .{ .load = .{ .ptr = ptr_a, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        const lb = try f.appendInst(gpa, bb_body, .load, .i8, .{ .load = .{ .ptr = ptr_b, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        const za = try f.appendInst(gpa, bb_body, .zext, .i32, .{ .un = .{ .a = la } });
        const zb = try f.appendInst(gpa, bb_body, .zext, .i32, .{ .un = .{ .a = lb } });
        const s1 = try f.appendInst(gpa, bb_body, .add, .i32, .{ .bin = .{ .a = za, .b = zb } });
        const s2 = try f.appendInst(gpa, bb_body, .add, .i32, .{ .bin = .{ .a = s1, .b = c1_32 } });
        const avg32 = try f.appendInst(gpa, bb_body, .shr_u, .i32, .{ .bin = .{ .a = s2, .b = c1_32 } });
        const avg8 = try f.appendInst(gpa, bb_body, .trunc, .i8, .{ .un = .{ .a = avg32 } });
        _ = try f.appendInst(gpa, bb_body, .store, .void, .{ .store = .{ .ptr = ptr_d, .val = avg8, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        const iv_next = try f.appendInst(gpa, bb_body, .add, .i64, .{ .bin = .{ .a = iv, .b = c1_64 } });
        _ = try f.addJmp(gpa, bb_body, bb_hdr, &.{iv_next});
        _ = try f.addRet(gpa, bb_exit, &.{});

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const st = try vec_loop.run(gpa, &f, &cfg, x3_vcfg);
        try verify_mod.verify(gpa, &f);
        try testing.expect(st.maps_vectorized >= 1);
        var saw_uavg = false;
        for (f.insts.items) |inst| {
            if (inst.op == .vbin and inst.data.vbin.op == .uavg and inst.data.vbin.elem == .i8) saw_uavg = true;
        }
        try testing.expect(saw_uavg);
    }

    // 3b. `maddwd` (`vpmaddwd`) on `i16 * i16 -> i32` dot product
    {
        var f = Func.init("x3_vec_maddwd_dot", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);
        const bb_ent = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_body = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);
        const pa = try f.addBlockParam(gpa, bb_ent, .ptr);
        const pb = try f.addBlockParam(gpa, bb_ent, .ptr);
        const n = try f.addBlockParam(gpa, bb_ent, .i64);
        const c0_64 = try f.addIconst(gpa, bb_ent, .i64, 0);
        const c1_64 = try f.addIconst(gpa, bb_ent, .i64, 1);
        const c0_32 = try f.addIconst(gpa, bb_ent, .i32, 0);
        _ = try f.addJmp(gpa, bb_ent, bb_hdr, &.{ c0_64, c0_32 });
        const iv = try f.addBlockParam(gpa, bb_hdr, .i64);
        const acc = try f.addBlockParam(gpa, bb_hdr, .i32);
        const cond = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = iv, .b = n } });
        _ = try f.addBrIf(gpa, bb_hdr, cond, bb_body, &.{}, bb_exit, &.{acc});
        const off = try f.appendInst(gpa, bb_body, .shl, .i64, .{ .bin = .{ .a = iv, .b = c1_64 } });
        const ptr_a = try f.appendInst(gpa, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = pa, .b = off } });
        const ptr_b = try f.appendInst(gpa, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = pb, .b = off } });
        const la = try f.appendInst(gpa, bb_body, .load, .i16, .{ .load = .{ .ptr = ptr_a, .off = 0, .flags = ir.MemFlags.fromAlign(2) } });
        const lb = try f.appendInst(gpa, bb_body, .load, .i16, .{ .load = .{ .ptr = ptr_b, .off = 0, .flags = ir.MemFlags.fromAlign(2) } });
        const sa = try f.appendInst(gpa, bb_body, .sext, .i32, .{ .un = .{ .a = la } });
        const sb = try f.appendInst(gpa, bb_body, .sext, .i32, .{ .un = .{ .a = lb } });
        const prod = try f.appendInst(gpa, bb_body, .mul, .i32, .{ .bin = .{ .a = sa, .b = sb } });
        const acc_next = try f.appendInst(gpa, bb_body, .add, .i32, .{ .bin = .{ .a = acc, .b = prod } });
        const iv_next = try f.appendInst(gpa, bb_body, .add, .i64, .{ .bin = .{ .a = iv, .b = c1_64 } });
        _ = try f.addJmp(gpa, bb_body, bb_hdr, &.{ iv_next, acc_next });
        const ret_acc = try f.addBlockParam(gpa, bb_exit, .i32);
        _ = try f.addRet(gpa, bb_exit, &.{ret_acc});

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const st = try vec_loop.run(gpa, &f, &cfg, x3_vcfg);
        try verify_mod.verify(gpa, &f);
        try testing.expect(st.reductions_vectorized >= 1);
        var saw_maddwd = false;
        for (f.insts.items) |inst| {
            if (inst.op == .vbin and inst.data.vbin.op == .maddwd and inst.data.vbin.elem == .i16) saw_maddwd = true;
        }
        try testing.expect(saw_maddwd);
    }

    // 3c. `abs` (`vpabsd`) and `fdiv`/`fsqrt` (`vdivps`/`vsqrtps`)
    {
        var f = Func.init("x3_vec_abs_i32", t64);
        defer f.deinit(gpa);
        const bb_ent = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_body = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);
        const pa = try f.addBlockParam(gpa, bb_ent, .ptr);
        const pd = try f.addBlockParam(gpa, bb_ent, .ptr);
        const n = try f.addBlockParam(gpa, bb_ent, .i64);
        const c0_64 = try f.addIconst(gpa, bb_ent, .i64, 0);
        const c1_64 = try f.addIconst(gpa, bb_ent, .i64, 1);
        const c2_64 = try f.addIconst(gpa, bb_ent, .i64, 2);
        const c0_32 = try f.addIconst(gpa, bb_ent, .i32, 0);
        _ = try f.addJmp(gpa, bb_ent, bb_hdr, &.{c0_64});
        const iv = try f.addBlockParam(gpa, bb_hdr, .i64);
        const cond = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = iv, .b = n } });
        _ = try f.addBrIf(gpa, bb_hdr, cond, bb_body, &.{}, bb_exit, &.{});
        const off = try f.appendInst(gpa, bb_body, .shl, .i64, .{ .bin = .{ .a = iv, .b = c2_64 } });
        const ptr_a = try f.appendInst(gpa, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = pa, .b = off } });
        const ptr_d = try f.appendInst(gpa, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = pd, .b = off } });
        const x = try f.appendInst(gpa, bb_body, .load, .i32, .{ .load = .{ .ptr = ptr_a, .off = 0, .flags = ir.MemFlags.fromAlign(4) } });
        const nx = try f.appendInst(gpa, bb_body, .neg, .i32, .{ .un = .{ .a = x } });
        const is_neg = try f.appendInst(gpa, bb_body, .icmp, .i1, .{ .icmp = .{ .cond = .slt, .a = x, .b = c0_32 } });
        const ax = try f.appendInst(gpa, bb_body, .select, .i32, .{ .select = .{ .cond = is_neg, .t = nx, .f = x } });
        _ = try f.appendInst(gpa, bb_body, .store, .void, .{ .store = .{ .ptr = ptr_d, .val = ax, .off = 0, .flags = ir.MemFlags.fromAlign(4) } });
        const iv_next = try f.appendInst(gpa, bb_body, .add, .i64, .{ .bin = .{ .a = iv, .b = c1_64 } });
        _ = try f.addJmp(gpa, bb_body, bb_hdr, &.{iv_next});
        _ = try f.addRet(gpa, bb_exit, &.{});

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const st = try vec_loop.run(gpa, &f, &cfg, x3_vcfg);
        try verify_mod.verify(gpa, &f);
        try testing.expect(st.maps_vectorized >= 1);
        var saw_abs = false;
        for (f.insts.items) |inst| {
            if (inst.op == .vun and inst.data.vun.op == .abs and inst.data.vun.elem == .i32) saw_abs = true;
        }
        try testing.expect(saw_abs);
    }
    {
        var f = Func.init("x3_vec_fdiv_fsqrt", t64);
        defer f.deinit(gpa);
        const bb_ent = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_body = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);
        const pa = try f.addBlockParam(gpa, bb_ent, .ptr);
        const pb = try f.addBlockParam(gpa, bb_ent, .ptr);
        const pd = try f.addBlockParam(gpa, bb_ent, .ptr);
        const n = try f.addBlockParam(gpa, bb_ent, .i64);
        const c0_64 = try f.addIconst(gpa, bb_ent, .i64, 0);
        const c1_64 = try f.addIconst(gpa, bb_ent, .i64, 1);
        const c2_64 = try f.addIconst(gpa, bb_ent, .i64, 2);
        _ = try f.addJmp(gpa, bb_ent, bb_hdr, &.{c0_64});
        const iv = try f.addBlockParam(gpa, bb_hdr, .i64);
        const cond = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = iv, .b = n } });
        _ = try f.addBrIf(gpa, bb_hdr, cond, bb_body, &.{}, bb_exit, &.{});
        const off = try f.appendInst(gpa, bb_body, .shl, .i64, .{ .bin = .{ .a = iv, .b = c2_64 } });
        const ptr_a = try f.appendInst(gpa, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = pa, .b = off } });
        const ptr_b = try f.appendInst(gpa, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = pb, .b = off } });
        const ptr_d = try f.appendInst(gpa, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = pd, .b = off } });
        const a = try f.appendInst(gpa, bb_body, .load, .f32, .{ .load = .{ .ptr = ptr_a, .off = 0, .flags = ir.MemFlags.fromAlign(4) } });
        const b = try f.appendInst(gpa, bb_body, .load, .f32, .{ .load = .{ .ptr = ptr_b, .off = 0, .flags = ir.MemFlags.fromAlign(4) } });
        const q = try f.appendInst(gpa, bb_body, .fdiv, .f32, .{ .bin = .{ .a = a, .b = b } });
        const sq = try f.appendInst(gpa, bb_body, .fsqrt, .f32, .{ .un = .{ .a = q } });
        _ = try f.appendInst(gpa, bb_body, .store, .void, .{ .store = .{ .ptr = ptr_d, .val = sq, .off = 0, .flags = ir.MemFlags.fromAlign(4) } });
        const iv_next = try f.appendInst(gpa, bb_body, .add, .i64, .{ .bin = .{ .a = iv, .b = c1_64 } });
        _ = try f.addJmp(gpa, bb_body, bb_hdr, &.{iv_next});
        _ = try f.addRet(gpa, bb_exit, &.{});

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const st = try vec_loop.run(gpa, &f, &cfg, x3_vcfg);
        try verify_mod.verify(gpa, &f);
        try testing.expect(st.maps_vectorized >= 1);
        var saw_div = false;
        var saw_sqrt = false;
        for (f.insts.items) |inst| {
            if (inst.op == .vbin and inst.data.vbin.op == .div and inst.data.vbin.elem == .f32) saw_div = true;
            if (inst.op == .vun and inst.data.vun.op == .fsqrt and inst.data.vun.elem == .f32) saw_sqrt = true;
        }
        try testing.expect(saw_div);
        try testing.expect(saw_sqrt);
    }
}

test "Wave X3 R1: vec_loop matchMaddwdDot skips loop-invariant sext(load .i16) without panic and preserves parity" {
    const gpa = testing.allocator;
    const t64: TargetConfig = .{ .ptr_bits = 64, .endian = .little };
    const x3_vcfg: vec_loop.VecConfig = .{
        .vec_bytes = 32,
        .unroll_factor = 2,
        .has_int_mul_i16 = true,
        .has_int_mul_i32 = true,
        .has_float_vec = true,
        .has_int_minmax = true,
        .has_load_ext = true,
        .has_fma = true,
        .has_vselect = true,
        .has_vshift = true,
        .has_store_trunc = true,
        .has_vrev = true,
        .has_vinterleave = true,
        .has_float_div_sqrt = true,
        .has_vec_dsp = true,
    };

    const buildDotInvariantScale = struct {
        fn build(alloc: std.mem.Allocator, swap_operands: bool) !Func {
            var f = Func.init("x3_dot_invariant_scale", t64);
            errdefer f.deinit(alloc);
            try f.addRetType(alloc, .i32);
            const bb_ent = try f.addBlock(alloc);
            const bb_hdr = try f.addBlock(alloc);
            const bb_body = try f.addBlock(alloc);
            const bb_exit = try f.addBlock(alloc);

            const pa = try f.addBlockParam(alloc, bb_ent, .ptr);
            const pscale = try f.addBlockParam(alloc, bb_ent, .ptr);
            const n = try f.addBlockParam(alloc, bb_ent, .i64);
            const c0_64 = try f.addIconst(alloc, bb_ent, .i64, 0);
            const c1_64 = try f.addIconst(alloc, bb_ent, .i64, 1);
            const c0_32 = try f.addIconst(alloc, bb_ent, .i32, 0);
            // Loop-invariant `sext(load .i16 [scale_ptr])` in entry block (not in `m.visited_loads`).
            const s16 = try f.appendInst(alloc, bb_ent, .load, .i16, .{
                .load = .{ .ptr = pscale, .off = 0, .flags = MemFlags.fromAlign(2) },
            });
            const s32 = try f.appendInst(alloc, bb_ent, .sext, .i32, .{ .un = .{ .a = s16 } });
            _ = try f.addJmp(alloc, bb_ent, bb_hdr, &.{ c0_64, c0_32 });

            const iv = try f.addBlockParam(alloc, bb_hdr, .i64);
            const acc = try f.addBlockParam(alloc, bb_hdr, .i32);
            const cond = try f.appendInst(alloc, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = iv, .b = n } });
            _ = try f.addBrIf(alloc, bb_hdr, cond, bb_body, &.{}, bb_exit, &.{acc});

            const off = try f.appendInst(alloc, bb_body, .shl, .i64, .{ .bin = .{ .a = iv, .b = c1_64 } });
            const ptr_a = try f.appendInst(alloc, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = pa, .b = off } });
            const la = try f.appendInst(alloc, bb_body, .load, .i16, .{
                .load = .{ .ptr = ptr_a, .off = 0, .flags = MemFlags.fromAlign(2) },
            });
            const sa = try f.appendInst(alloc, bb_body, .sext, .i32, .{ .un = .{ .a = la } });
            const prod = try f.appendInst(alloc, bb_body, .mul, .i32, .{
                .bin = if (swap_operands) .{ .a = s32, .b = sa } else .{ .a = sa, .b = s32 },
            });
            const acc_next = try f.appendInst(alloc, bb_body, .add, .i32, .{ .bin = .{ .a = acc, .b = prod } });
            const iv_next = try f.appendInst(alloc, bb_body, .add, .i64, .{ .bin = .{ .a = iv, .b = c1_64 } });
            _ = try f.addJmp(alloc, bb_body, bb_hdr, &.{ iv_next, acc_next });

            const ret_acc = try f.addBlockParam(alloc, bb_exit, .i32);
            _ = try f.addRet(alloc, bb_exit, &.{ret_acc});
            try verify_mod.verify(alloc, &f);
            return f;
        }
    };

    for ([_]bool{ false, true }) |swap_ops| {
        var orig = try buildDotInvariantScale.build(gpa, swap_ops);
        defer orig.deinit(gpa);
        var opt = try buildDotInvariantScale.build(gpa, swap_ops);
        defer opt.deinit(gpa);

        var cfg = try Cfg.compute(gpa, &opt);
        defer cfg.deinit(gpa);
        _ = try vec_loop.run(gpa, &opt, &cfg, x3_vcfg);
        try verify_mod.verify(gpa, &opt);

        // Must NOT emit `maddwd` since one operand is loop-invariant rather than a unit-stride load.
        for (opt.insts.items) |inst| {
            try testing.expect(!(inst.op == .vbin and inst.data.vbin.op == .maddwd));
        }

        // Verify exact interpreter parity across edge/vector/tail lengths (including negative i16 values).
        var mem: [256]u8 = @splat(0);
        const a_base: u64 = 0;
        const scale_base: u64 = 128;
        helpers.writeScalarMem(&mem, scale_base, .i16, @as(u16, @bitCast(@as(i16, -37))));
        for (0..40) |i| {
            const v: i16 = @intCast(@as(i32, @intCast(i)) * 731 - 15000);
            helpers.writeScalarMem(&mem, a_base + i * 2, .i16, @as(u16, @bitCast(v)));
        }
        for ([_]u64{ 0, 1, 7, 8, 15, 16, 23, 35 }) |len| {
            const want = helpers.evalVecSsa(&orig, &mem, &.{ a_base, scale_base, len });
            const got = helpers.evalVecSsa(&opt, &mem, &.{ a_base, scale_base, len });
            try testing.expectEqual(want, got);
        }
    }
}

test "Wave X4: func_cache key differentiates every AVX-512 IselFlags and VecConfig field" {
    const gpa = testing.allocator;

    var f = Func.init("x4_cache_key", .{ .ptr_bits = 64, .endian = .little });
    defer f.deinit(gpa);
    try f.ret_types.append(gpa, .i64);
    const bb0 = try f.addBlock(gpa);
    const p = try f.addBlockParam(gpa, bb0, .i64);
    _ = try f.addRet(gpa, bb0, &.{p});
    try verify_mod.verify(gpa, &f);

    var base_cfg = defaultTestCacheConfig();
    base_cfg.isel_opts.has_avx = true;
    base_cfg.isel_opts.has_avx2 = true;
    base_cfg.vec_cfg = .{ .vec_bytes = 32, .has_int_mul_i32 = true };
    var base_key = try func_cache.computeKey(gpa, &f, base_cfg);
    defer base_key.deinit(gpa);

    // Every single one of the 9 AVX-512 IselFlags MUST perturb the BLAKE3 key.
    inline for (.{
        "has_avx512f",
        "has_avx512vl",
        "has_avx512bw",
        "has_avx512dq",
        "has_avx512vbmi",
        "has_avx512vbmi2",
        "has_avx512vnni",
        "has_avx512vpopcntdq",
        "has_avx512bitalg",
    }) |field_name| {
        var cfg = base_cfg;
        @field(cfg.isel_opts, field_name) = true;
        var k = try func_cache.computeKey(gpa, &f, cfg);
        defer k.deinit(gpa);
        try testing.expect(!std.mem.eql(u8, &base_key.digest, &k.digest));
    }

    // Every single one of the 6 new AVX-512 VecConfig flags + vec_bytes=64 MUST perturb the key.
    inline for (.{
        "has_int_mul_i64",
        "has_int_minmax_i64",
        "has_vshift_sra_i64",
        "has_vec_popcnt_dq",
        "has_vec_popcnt_bw",
        "has_avx512vnni",
    }) |field_name| {
        var cfg = base_cfg;
        @field(cfg.vec_cfg, field_name) = true;
        var k = try func_cache.computeKey(gpa, &f, cfg);
        defer k.deinit(gpa);
        try testing.expect(!std.mem.eql(u8, &base_key.digest, &k.digest));
    }
    var cfg_512 = base_cfg;
    cfg_512.vec_cfg.vec_bytes = 64;
    var k_512 = try func_cache.computeKey(gpa, &f, cfg_512);
    defer k_512.deinit(gpa);
    try testing.expect(!std.mem.eql(u8, &base_key.digest, &k_512.digest));
}

test "Wave X4: vec_loop auto-vectorization for vpmullq, vpsraq, vpopcntd, vpdpwssd, vpdpbusd, and 512-bit ZMM" {
    const gpa = testing.allocator;

    const x4_vcfg_64: vec_loop.VecConfig = .{
        .vec_bytes = 64,
        .has_fma = true,
        .has_int_mul_i32 = true,
        .has_int_mul_i64 = true,
        .has_int_minmax_i64 = true,
        .has_vshift = true,
        .has_vshift_sra_i64 = true,
        .has_vec_popcnt_dq = true,
        .has_vec_popcnt_bw = true,
        .has_avx512vnni = true,
        .has_vec_dsp = true,
        .has_load_ext = true,
    };

    // 1. 64-bit integer array multiply + arithmetic right shift -> `.v512` `vbin(.mul, .i64)` + `vshift_imm(.shr_s, .i64)`.
    {
        var f = Func.init("x4_i64_mul_sra", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_body = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);

        const a_ptr = try f.addBlockParam(gpa, bb0, .ptr);
        const b_ptr = try f.addBlockParam(gpa, bb0, .ptr);
        const out_ptr = try f.addBlockParam(gpa, bb0, .ptr);
        const n = try f.addBlockParam(gpa, bb0, .i64);
        const c0 = try f.appendInst(gpa, bb0, .iconst, .i64, .{ .imm64 = 0 });
        const c1 = try f.appendInst(gpa, bb0, .iconst, .i64, .{ .imm64 = 1 });
        const c3 = try f.appendInst(gpa, bb0, .iconst, .i64, .{ .imm64 = 3 });
        const c8 = try f.appendInst(gpa, bb0, .iconst, .i64, .{ .imm64 = 8 });
        _ = try f.addJmp(gpa, bb0, bb_hdr, &.{c0});

        const iv = try f.addBlockParam(gpa, bb_hdr, .i64);
        const cond = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = iv, .b = n } });
        _ = try f.addBrIf(gpa, bb_hdr, cond, bb_body, &.{}, bb_exit, &.{});

        const off = try f.appendInst(gpa, bb_body, .mul, .i64, .{ .bin = .{ .a = iv, .b = c8 } });
        const pa = try f.appendInst(gpa, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = a_ptr, .b = off } });
        const pb = try f.appendInst(gpa, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = b_ptr, .b = off } });
        const po = try f.appendInst(gpa, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = out_ptr, .b = off } });
        const va = try f.appendInst(gpa, bb_body, .load, .i64, .{ .load = .{ .ptr = pa, .off = 0, .flags = MemFlags.fromAlign(8) } });
        const vb = try f.appendInst(gpa, bb_body, .load, .i64, .{ .load = .{ .ptr = pb, .off = 0, .flags = MemFlags.fromAlign(8) } });
        const prod = try f.appendInst(gpa, bb_body, .mul, .i64, .{ .bin = .{ .a = va, .b = vb } });
        const shifted = try f.appendInst(gpa, bb_body, .shr_s, .i64, .{ .bin = .{ .a = prod, .b = c3 } });
        _ = try f.appendInst(gpa, bb_body, .store, .void, .{ .store = .{ .ptr = po, .val = shifted, .off = 0, .flags = MemFlags.fromAlign(8) } });
        const iv_next = try f.appendInst(gpa, bb_body, .add, .i64, .{ .bin = .{ .a = iv, .b = c1 } });
        _ = try f.addJmp(gpa, bb_body, bb_hdr, &.{iv_next});
        _ = try f.addRet(gpa, bb_exit, &.{});
        try verify_mod.verify(gpa, &f);

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const stats = try vec_loop.run(gpa, &f, &cfg, x4_vcfg_64);
        try testing.expect(stats.loops_vectorized > 0);
        try verify_mod.verify(gpa, &f);

        var saw_v512_mul64 = false;
        var saw_v512_sra64 = false;
        for (f.insts.items) |inst| {
            if (inst.ty == .v512 and inst.op == .vbin and inst.data.vbin.op == .mul and inst.data.vbin.elem == .i64) saw_v512_mul64 = true;
            if (inst.ty == .v512 and inst.op == .vshift_imm and inst.data.vshift_imm.op == .shr_s and inst.data.vshift_imm.elem == .i64) saw_v512_sra64 = true;
        }
        try testing.expect(saw_v512_mul64);
        try testing.expect(saw_v512_sra64);
    }

    // 2. Popcount reduction loop (`sum += @popCount(a[i])`) -> `.v512` `vun(.popcnt, .i32)`.
    {
        var f = Func.init("x4_popcnt_u32", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_body = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);

        const a_ptr = try f.addBlockParam(gpa, bb0, .ptr);
        const out_ptr = try f.addBlockParam(gpa, bb0, .ptr);
        const n = try f.addBlockParam(gpa, bb0, .i64);
        const c0 = try f.appendInst(gpa, bb0, .iconst, .i64, .{ .imm64 = 0 });
        const c1 = try f.appendInst(gpa, bb0, .iconst, .i64, .{ .imm64 = 1 });
        const c4 = try f.appendInst(gpa, bb0, .iconst, .i64, .{ .imm64 = 4 });
        _ = try f.addJmp(gpa, bb0, bb_hdr, &.{c0});

        const iv = try f.addBlockParam(gpa, bb_hdr, .i64);
        const cond = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = iv, .b = n } });
        _ = try f.addBrIf(gpa, bb_hdr, cond, bb_body, &.{}, bb_exit, &.{});

        const off = try f.appendInst(gpa, bb_body, .mul, .i64, .{ .bin = .{ .a = iv, .b = c4 } });
        const pa = try f.appendInst(gpa, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = a_ptr, .b = off } });
        const po = try f.appendInst(gpa, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = out_ptr, .b = off } });
        const va = try f.appendInst(gpa, bb_body, .load, .i32, .{ .load = .{ .ptr = pa, .off = 0, .flags = MemFlags.fromAlign(4) } });
        const pc = try f.appendInst(gpa, bb_body, .popcnt, .i32, .{ .un = .{ .a = va } });
        _ = try f.appendInst(gpa, bb_body, .store, .void, .{ .store = .{ .ptr = po, .val = pc, .off = 0, .flags = MemFlags.fromAlign(4) } });
        const iv_next = try f.appendInst(gpa, bb_body, .add, .i64, .{ .bin = .{ .a = iv, .b = c1 } });
        _ = try f.addJmp(gpa, bb_body, bb_hdr, &.{iv_next});
        _ = try f.addRet(gpa, bb_exit, &.{});
        try verify_mod.verify(gpa, &f);

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const stats = try vec_loop.run(gpa, &f, &cfg, x4_vcfg_64);
        try testing.expect(stats.loops_vectorized > 0);
        try verify_mod.verify(gpa, &f);

        var saw_vpopcnt = false;
        for (f.insts.items) |inst| {
            if (inst.ty == .v512 and inst.op == .vun and inst.data.vun.op == .popcnt and inst.data.vun.elem == .i32) saw_vpopcnt = true;
        }
        try testing.expect(saw_vpopcnt);
    }

    // 3. VNNI `u8 * i8 -> i32` dot product -> `.v512` `.vdp(.i8)` (`vpdpbusd`).
    {
        var f = Func.init("x4_vnni_u8i8_dot", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.ret_types.append(gpa, .i32);
        const bb0 = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_body = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);

        const a_ptr = try f.addBlockParam(gpa, bb0, .ptr);
        const b_ptr = try f.addBlockParam(gpa, bb0, .ptr);
        const n = try f.addBlockParam(gpa, bb0, .i64);
        const c0_64 = try f.appendInst(gpa, bb0, .iconst, .i64, .{ .imm64 = 0 });
        const c1_64 = try f.appendInst(gpa, bb0, .iconst, .i64, .{ .imm64 = 1 });
        const c0_32 = try f.appendInst(gpa, bb0, .iconst, .i32, .{ .imm64 = 0 });
        _ = try f.addJmp(gpa, bb0, bb_hdr, &.{ c0_64, c0_32 });

        const iv = try f.addBlockParam(gpa, bb_hdr, .i64);
        const acc = try f.addBlockParam(gpa, bb_hdr, .i32);
        const cond = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = iv, .b = n } });
        _ = try f.addBrIf(gpa, bb_hdr, cond, bb_body, &.{}, bb_exit, &.{acc});

        const pa = try f.appendInst(gpa, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = a_ptr, .b = iv } });
        const pb = try f.appendInst(gpa, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = b_ptr, .b = iv } });
        const la = try f.appendInst(gpa, bb_body, .load, .i8, .{ .load = .{ .ptr = pa, .off = 0, .flags = MemFlags.fromAlign(1) } });
        const lb = try f.appendInst(gpa, bb_body, .load, .i8, .{ .load = .{ .ptr = pb, .off = 0, .flags = MemFlags.fromAlign(1) } });
        const za = try f.appendInst(gpa, bb_body, .zext, .i32, .{ .un = .{ .a = la } });
        const sb = try f.appendInst(gpa, bb_body, .sext, .i32, .{ .un = .{ .a = lb } });
        const prod = try f.appendInst(gpa, bb_body, .mul, .i32, .{ .bin = .{ .a = za, .b = sb } });
        const acc_next = try f.appendInst(gpa, bb_body, .add, .i32, .{ .bin = .{ .a = acc, .b = prod } });
        const iv_next = try f.appendInst(gpa, bb_body, .add, .i64, .{ .bin = .{ .a = iv, .b = c1_64 } });
        _ = try f.addJmp(gpa, bb_body, bb_hdr, &.{ iv_next, acc_next });

        const ret_acc = try f.addBlockParam(gpa, bb_exit, .i32);
        _ = try f.addRet(gpa, bb_exit, &.{ret_acc});
        try verify_mod.verify(gpa, &f);

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const stats = try vec_loop.run(gpa, &f, &cfg, x4_vcfg_64);
        try testing.expect(stats.loops_vectorized > 0);
        try verify_mod.verify(gpa, &f);

        var saw_vdp_i8 = false;
        for (f.insts.items) |inst| {
            if (inst.ty == .v512 and inst.op == .vdp and inst.data.vfma.elem == .i8) saw_vdp_i8 = true;
        }
        try testing.expect(saw_vdp_i8);
    }

    // 4. VNNI `i16 * i16 -> i32` dot product -> `.v512` `.vdp(.i16)` (`vpdpwssd`).
    {
        var f = Func.init("x4_vnni_i16_dot", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.ret_types.append(gpa, .i32);
        const bb0 = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_body = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);

        const a_ptr = try f.addBlockParam(gpa, bb0, .ptr);
        const b_ptr = try f.addBlockParam(gpa, bb0, .ptr);
        const n = try f.addBlockParam(gpa, bb0, .i64);
        const c0_64 = try f.appendInst(gpa, bb0, .iconst, .i64, .{ .imm64 = 0 });
        const c1_64 = try f.appendInst(gpa, bb0, .iconst, .i64, .{ .imm64 = 1 });
        const c2_64 = try f.appendInst(gpa, bb0, .iconst, .i64, .{ .imm64 = 2 });
        const c0_32 = try f.appendInst(gpa, bb0, .iconst, .i32, .{ .imm64 = 0 });
        _ = try f.addJmp(gpa, bb0, bb_hdr, &.{ c0_64, c0_32 });

        const iv = try f.addBlockParam(gpa, bb_hdr, .i64);
        const acc = try f.addBlockParam(gpa, bb_hdr, .i32);
        const cond = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = iv, .b = n } });
        _ = try f.addBrIf(gpa, bb_hdr, cond, bb_body, &.{}, bb_exit, &.{acc});

        const off = try f.appendInst(gpa, bb_body, .mul, .i64, .{ .bin = .{ .a = iv, .b = c2_64 } });
        const pa = try f.appendInst(gpa, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = a_ptr, .b = off } });
        const pb = try f.appendInst(gpa, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = b_ptr, .b = off } });
        const la = try f.appendInst(gpa, bb_body, .load, .i16, .{ .load = .{ .ptr = pa, .off = 0, .flags = MemFlags.fromAlign(2) } });
        const lb = try f.appendInst(gpa, bb_body, .load, .i16, .{ .load = .{ .ptr = pb, .off = 0, .flags = MemFlags.fromAlign(2) } });
        const sa = try f.appendInst(gpa, bb_body, .sext, .i32, .{ .un = .{ .a = la } });
        const sb = try f.appendInst(gpa, bb_body, .sext, .i32, .{ .un = .{ .a = lb } });
        const prod = try f.appendInst(gpa, bb_body, .mul, .i32, .{ .bin = .{ .a = sa, .b = sb } });
        const acc_next = try f.appendInst(gpa, bb_body, .add, .i32, .{ .bin = .{ .a = acc, .b = prod } });
        const iv_next = try f.appendInst(gpa, bb_body, .add, .i64, .{ .bin = .{ .a = iv, .b = c1_64 } });
        _ = try f.addJmp(gpa, bb_body, bb_hdr, &.{ iv_next, acc_next });

        const ret_acc = try f.addBlockParam(gpa, bb_exit, .i32);
        _ = try f.addRet(gpa, bb_exit, &.{ret_acc});
        try verify_mod.verify(gpa, &f);

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const stats = try vec_loop.run(gpa, &f, &cfg, x4_vcfg_64);
        try testing.expect(stats.loops_vectorized > 0);
        try verify_mod.verify(gpa, &f);

        var saw_vdp_i16 = false;
        for (f.insts.items) |inst| {
            if (inst.ty == .v512 and inst.op == .vdp and inst.data.vfma.elem == .i16) saw_vdp_i16 = true;
        }
        try testing.expect(saw_vdp_i16);
    }
}
