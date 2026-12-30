//! Range analysis, zero_bits alignment, RelMap transitivity, and exhaustive 8-bit soundness tests.

const std = @import("std");
const testing = std.testing;

const cfg_mod = @import("../cfg.zig");
const ir = @import("../ir.zig");
const verify_mod = @import("../verify.zig");
const simplify_cfg = @import("../simplify_cfg.zig");
const range = @import("../range.zig");
const schedule = @import("../schedule.zig");
const mach = @import("../mach.zig");
const regalloc = @import("../regalloc.zig");
const helpers = @import("helpers.zig");

const Func = ir.Func;
const Cfg = cfg_mod.Cfg;
const MemFlags = ir.MemFlags;
const MockOp = helpers.MockOp;
const mock_x86_target = helpers.mock_x86_target;
const mock_arm64_target = helpers.mock_arm64_target;
const verifyAndRunAllocated = helpers.verifyAndRunAllocated;
const expectExhaustiveU8PairEquiv = helpers.expectExhaustiveU8PairEquiv;
const expectExhaustiveU8SingleEquiv = helpers.expectExhaustiveU8SingleEquiv;

test "ReleaseSafe range: redundant bounds check and unsigned add/sub overflow check elimination (positive + negative)" {
    const gpa = testing.allocator;

    // 1. Positive: `for (0..n) |i| { if (i >= n) trap; i = i + 1 (ovf check) }`
    //    Both redundant bounds check AND `i + 1` overflow check must be eliminated!
    {
        var f = Func.init("range_loop_bounds_ovf", .{});
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_chk = try f.addBlock(gpa);
        const bb_body = try f.addBlock(gpa);
        const bb_oob = try f.addBlock(gpa);
        const bb_ovf = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);

        const n = try f.addBlockParam(gpa, bb0, .i64);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        _ = try f.addJmp(gpa, bb0, bb_hdr, &.{ c0, c0 });

        const i = try f.addBlockParam(gpa, bb_hdr, .i64);
        const acc = try f.addBlockParam(gpa, bb_hdr, .i64);
        const cond = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = i, .b = n } });
        _ = try f.addBrIf(gpa, bb_hdr, cond, bb_chk, &.{}, bb_exit, &.{acc});

        // Duplicate bounds check reusing `cond` (exact ReleaseSafe slice indexing shape!)
        _ = try f.addBrIf(gpa, bb_chk, cond, bb_body, &.{}, bb_oob, &.{});

        // Body with `i + 1` overflow check (`ult(i + 1, i)`):
        const next_acc = try f.appendInst(gpa, bb_body, .add, .i64, .{ .bin = .{ .a = acc, .b = i } });
        const next_i = try f.appendInst(gpa, bb_body, .add, .i64, .{ .bin = .{ .a = i, .b = c1 } });
        const ovf = try f.appendInst(gpa, bb_body, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = next_i, .b = i } });
        _ = try f.addBrIf(gpa, bb_body, ovf, bb_ovf, &.{}, bb_hdr, &.{ next_i, next_acc });

        _ = try f.appendInst(gpa, bb_oob, .trap, .void, .{ .none = {} });
        _ = try f.appendInst(gpa, bb_ovf, .trap, .void, .{ .none = {} });
        const res = try f.addBlockParam(gpa, bb_exit, .i64);
        _ = try f.addRet(gpa, bb_exit, &.{res});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);

        const st = try range.run(gpa, &f, &cfg);
        _ = try simplify_cfg.run(gpa, &f);
        try verify_mod.verify(gpa, &f);
        try testing.expect(st.branches_folded >= 1);
        try testing.expect(st.overflows_eliminated >= 1);

        // Both trap blocks should be completely gone!
        for (f.blocks.items) |*b| {
            for (b.insts.items) |iid| {
                try testing.expect(f.instConst(iid).op != .trap);
            }
        }
    }

    // 2. Negative: unguarded `x + 1` overflow check MUST NOT be eliminated (x could be maxInt(u64))!
    {
        var f = Func.init("range_unguarded_ovf_kept", .{});
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const bb_ovf = try f.addBlock(gpa);
        const bb_ok = try f.addBlock(gpa);

        const x = try f.addBlockParam(gpa, bb0, .i64);
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        const s = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = x, .b = c1 } });
        const ovf = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = s, .b = x } });
        _ = try f.addBrIf(gpa, bb0, ovf, bb_ovf, &.{}, bb_ok, &.{});
        _ = try f.appendInst(gpa, bb_ovf, .trap, .void, .{ .none = {} });
        _ = try f.addRet(gpa, bb_ok, &.{s});

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const st = try range.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);
        try testing.expect(!st.changedAny());
    }

    // 3. Signed add/sub overflow checks: guarded `0 <= x < 100` eliminates both `x + 1` and `x - 1` signed ovf!
    {
        var f = Func.init("range_signed_ovf", .{});
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);

        const bb0 = try f.addBlock(gpa);
        const bb1 = try f.addBlock(gpa);
        const bb2 = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);

        const x = try f.addBlockParam(gpa, bb0, .i32);
        const c0 = try f.addIconst(gpa, bb0, .i32, 0);
        const c1 = try f.addIconst(gpa, bb0, .i32, 1);
        const c100 = try f.addIconst(gpa, bb0, .i32, 100);
        const ge0 = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .sge, .a = x, .b = c0 } });
        _ = try f.addBrIf(gpa, bb0, ge0, bb1, &.{}, bb_exit, &.{c0});

        const lt100 = try f.appendInst(gpa, bb1, .icmp, .i1, .{ .icmp = .{ .cond = .slt, .a = x, .b = c100 } });
        _ = try f.addBrIf(gpa, bb1, lt100, bb2, &.{}, bb_exit, &.{c0});

        // Signed add overflow pattern: `((s ^ x) & (s ^ 1)) <s 0`
        const s = try f.appendInst(gpa, bb2, .add, .i32, .{ .bin = .{ .a = x, .b = c1 } });
        const xa = try f.appendInst(gpa, bb2, .bit_xor, .i32, .{ .bin = .{ .a = s, .b = x } });
        const xb = try f.appendInst(gpa, bb2, .bit_xor, .i32, .{ .bin = .{ .a = s, .b = c1 } });
        const both = try f.appendInst(gpa, bb2, .bit_and, .i32, .{ .bin = .{ .a = xa, .b = xb } });
        const s_ovf = try f.appendInst(gpa, bb2, .icmp, .i1, .{ .icmp = .{ .cond = .slt, .a = both, .b = c0 } });
        const out_v = try f.appendInst(gpa, bb2, .select, .i32, .{ .select = .{ .cond = s_ovf, .t = c0, .f = s } });
        _ = try f.addJmp(gpa, bb2, bb_exit, &.{out_v});

        const res = try f.addBlockParam(gpa, bb_exit, .i32);
        _ = try f.addRet(gpa, bb_exit, &.{res});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const st = try range.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);
        try testing.expectEqual(@as(u32, 1), st.overflows_eliminated);
        try testing.expectEqual(ir.Opcode.iconst, f.instConst(s_ovf).op);
        try testing.expectEqual(@as(u64, 0), f.instConst(s_ovf).data.imm64);
    }

    // 4. Unsigned sub underflow (`n != 0 => n - 1` cannot underflow) + offset-1 (`i <u n => i + 1 <=u n`)
    {
        var f = Func.init("range_sub_and_offset1", .{});
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i1);

        const bb0 = try f.addBlock(gpa);
        const bb1 = try f.addBlock(gpa);
        const bb2 = try f.addBlock(gpa);

        const i = try f.addBlockParam(gpa, bb0, .i64);
        const n = try f.addBlockParam(gpa, bb0, .i64);
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        const c0_1 = try f.addIconst(gpa, bb0, .i1, 0);
        const cond = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = i, .b = n } });
        _ = try f.addBrIf(gpa, bb0, cond, bb1, &.{}, bb2, &.{c0_1});

        // Since `i <u n`, `n >= 1` (so `n < 1` underflow check is FALSE!) and `i + 1 <=u n` is TRUE!
        const sub_ovf = try f.appendInst(gpa, bb1, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = n, .b = c1 } });
        const ip1 = try f.appendInst(gpa, bb1, .add, .i64, .{ .bin = .{ .a = i, .b = c1 } });
        const le_n = try f.appendInst(gpa, bb1, .icmp, .i1, .{ .icmp = .{ .cond = .ule, .a = ip1, .b = n } });
        const res_b = try f.appendInst(gpa, bb1, .bit_or, .i1, .{ .bin = .{ .a = sub_ovf, .b = le_n } });
        _ = try f.addJmp(gpa, bb1, bb2, &.{res_b});

        const out = try f.addBlockParam(gpa, bb2, .i1);
        _ = try f.addRet(gpa, bb2, &.{out});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const st = try range.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);
        try testing.expect(st.icmps_folded >= 2);
        try testing.expectEqual(@as(u64, 0), f.instConst(sub_ovf).data.imm64);
        try testing.expectEqual(@as(u64, 1), f.instConst(le_n).data.imm64);
    }
}

test "range exhaustive 8-bit: unsigned add/sub, signed add/sub, modular shift, clz, div_u, mul, offset-1, DomTree isolation" {
    const gpa = testing.allocator;

    // 1. Exhaustive 65,536 pairs: `a <u b => a + 1` (MUST fold) vs `a <=u b => a + 1` (MUST NOT fold!)
    inline for (.{
        .{ .guard = ir.ICmpCond.ult, .min_f = @as(u32, 1), .max_f = @as(u32, 4) },
        .{ .guard = ir.ICmpCond.ule, .min_f = @as(u32, 0), .max_f = @as(u32, 0) },
    }) |tc| {
        const buildFn = struct {
            fn build(alloc: std.mem.Allocator) !Func {
                var f = Func.init("exh_uadd", .{ .ptr_bits = 64, .endian = .little });
                try f.ret_types.append(alloc, .i8);
                const bb0 = try f.addBlock(alloc);
                const bb_ok = try f.addBlock(alloc);
                const bb_trap = try f.addBlock(alloc);
                const bb_done = try f.addBlock(alloc);
                const a = try f.addBlockParam(alloc, bb0, .i8);
                const b = try f.addBlockParam(alloc, bb0, .i8);
                const g = try f.appendInst(alloc, bb0, .icmp, .i1, .{ .icmp = .{ .cond = tc.guard, .a = a, .b = b } });
                _ = try f.addBrIf(alloc, bb0, g, bb_ok, &.{}, bb_done, &.{a});
                const one = try f.addIconst(alloc, bb_ok, .i8, 1);
                const sum = try f.appendInst(alloc, bb_ok, .add, .i8, .{ .bin = .{ .a = a, .b = one } });
                const ovf = try f.appendInst(alloc, bb_ok, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = sum, .b = a } });
                _ = try f.addBrIf(alloc, bb_ok, ovf, bb_trap, &.{}, bb_done, &.{sum});
                _ = try f.appendInst(alloc, bb_trap, .trap, .void, .{ .none = {} });
                const r = try f.addBlockParam(alloc, bb_done, .i8);
                _ = try f.addRet(alloc, bb_done, &.{r});
                return f;
            }
        };
        var orig = try buildFn.build(gpa);
        defer orig.deinit(gpa);
        var opt = try buildFn.build(gpa);
        defer opt.deinit(gpa);
        try expectExhaustiveU8PairEquiv(gpa, &orig, &opt, tc.min_f, tc.max_f);
    }

    // 2. Exhaustive 65,536 pairs: signed `a <s b => a + 1` (MUST fold) vs `a <=s b => a + 1` (MUST NOT fold!)
    //    and signed `a >s b => a - 1` (MUST fold) vs `a >=s b => a - 1` (MUST NOT fold!)
    inline for (.{
        .{ .guard = ir.ICmpCond.slt, .is_sub = false, .min_f = @as(u32, 1), .max_f = @as(u32, 4) },
        .{ .guard = ir.ICmpCond.sle, .is_sub = false, .min_f = @as(u32, 0), .max_f = @as(u32, 0) },
        .{ .guard = ir.ICmpCond.sgt, .is_sub = true, .min_f = @as(u32, 1), .max_f = @as(u32, 4) },
        .{ .guard = ir.ICmpCond.sge, .is_sub = true, .min_f = @as(u32, 0), .max_f = @as(u32, 0) },
    }) |tc| {
        const buildFn = struct {
            fn build(alloc: std.mem.Allocator) !Func {
                var f = Func.init("exh_sadd_sub", .{ .ptr_bits = 64, .endian = .little });
                try f.ret_types.append(alloc, .i8);
                const bb0 = try f.addBlock(alloc);
                const bb_ok = try f.addBlock(alloc);
                const bb_trap = try f.addBlock(alloc);
                const bb_done = try f.addBlock(alloc);
                const a = try f.addBlockParam(alloc, bb0, .i8);
                const b = try f.addBlockParam(alloc, bb0, .i8);
                const g = try f.appendInst(alloc, bb0, .icmp, .i1, .{ .icmp = .{ .cond = tc.guard, .a = a, .b = b } });
                _ = try f.addBrIf(alloc, bb0, g, bb_ok, &.{}, bb_done, &.{a});
                const one = try f.addIconst(alloc, bb_ok, .i8, 1);
                const zero = try f.addIconst(alloc, bb_ok, .i8, 0);
                const res = try f.appendInst(alloc, bb_ok, if (tc.is_sub) .sub else .add, .i8, .{ .bin = .{ .a = a, .b = one } });
                const x1 = try f.appendInst(alloc, bb_ok, .bit_xor, .i8, .{ .bin = if (tc.is_sub) .{ .a = a, .b = one } else .{ .a = res, .b = a } });
                const x2 = try f.appendInst(alloc, bb_ok, .bit_xor, .i8, .{ .bin = if (tc.is_sub) .{ .a = a, .b = res } else .{ .a = res, .b = one } });
                const xand = try f.appendInst(alloc, bb_ok, .bit_and, .i8, .{ .bin = .{ .a = x1, .b = x2 } });
                const ovf = try f.appendInst(alloc, bb_ok, .icmp, .i1, .{ .icmp = .{ .cond = .slt, .a = xand, .b = zero } });
                _ = try f.addBrIf(alloc, bb_ok, ovf, bb_trap, &.{}, bb_done, &.{res});
                _ = try f.appendInst(alloc, bb_trap, .trap, .void, .{ .none = {} });
                const r = try f.addBlockParam(alloc, bb_done, .i8);
                _ = try f.addRet(alloc, bb_done, &.{r});
                return f;
            }
        };
        var orig = try buildFn.build(gpa);
        defer orig.deinit(gpa);
        var opt = try buildFn.build(gpa);
        defer opt.deinit(gpa);
        try expectExhaustiveU8PairEquiv(gpa, &orig, &opt, tc.min_f, tc.max_f);
    }

    // 3. Exhaustive 256 values: Modular range-shift `(a -% C) <=u K => a >=u C` (and wrapping negative!)
    //    - C=48, K=9  (48+9=57 <= 255): MUST fold `a <u 48` -> false
    //    - C=246, K=9 (246+9=255 == 255): MUST fold `a <u 246` -> false
    //    - C=246, K=10 (246+10=256 > 255): MUST NOT fold! (`a=0` wraps to `10 <= 10` yet `0 < 246`!)
    //    - C=250, K=10 (250+10=260 > 255): MUST NOT fold! (`a=2` wraps to `8 <= 10` yet `2 < 250`!)
    inline for (.{
        .{ .c = @as(u64, 48), .k = @as(u64, 9), .min_f = @as(u32, 1), .max_f = @as(u32, 4) },
        .{ .c = @as(u64, 246), .k = @as(u64, 9), .min_f = @as(u32, 1), .max_f = @as(u32, 4) },
        .{ .c = @as(u64, 246), .k = @as(u64, 10), .min_f = @as(u32, 0), .max_f = @as(u32, 0) },
        .{ .c = @as(u64, 250), .k = @as(u64, 10), .min_f = @as(u32, 0), .max_f = @as(u32, 0) },
    }) |tc| {
        const buildFn = struct {
            fn build(alloc: std.mem.Allocator) !Func {
                var f = Func.init("exh_mod_shift", .{ .ptr_bits = 64, .endian = .little });
                try f.ret_types.append(alloc, .i8);
                const bb0 = try f.addBlock(alloc);
                const bb_ok = try f.addBlock(alloc);
                const bb_trap = try f.addBlock(alloc);
                const bb_done = try f.addBlock(alloc);
                const a = try f.addBlockParam(alloc, bb0, .i8);
                const cc = try f.addIconst(alloc, bb0, .i8, tc.c);
                const kk = try f.addIconst(alloc, bb0, .i8, tc.k);
                const diff = try f.appendInst(alloc, bb0, .sub, .i8, .{ .bin = .{ .a = a, .b = cc } });
                const g = try f.appendInst(alloc, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ule, .a = diff, .b = kk } });
                _ = try f.addBrIf(alloc, bb0, g, bb_ok, &.{}, bb_done, &.{a});
                const underflow = try f.appendInst(alloc, bb_ok, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = a, .b = cc } });
                _ = try f.addBrIf(alloc, bb_ok, underflow, bb_trap, &.{}, bb_done, &.{diff});
                _ = try f.appendInst(alloc, bb_trap, .trap, .void, .{ .none = {} });
                const r = try f.addBlockParam(alloc, bb_done, .i8);
                _ = try f.addRet(alloc, bb_done, &.{r});
                return f;
            }
        };
        var orig = try buildFn.build(gpa);
        defer orig.deinit(gpa);
        var opt = try buildFn.build(gpa);
        defer opt.deinit(gpa);
        try expectExhaustiveU8SingleEquiv(gpa, &orig, &opt, tc.min_f, tc.max_f);
    }

    // 4. Exhaustive 256 values: `clz(a) <= 8`, `div_u(a, 10) + 230` safe vs `+ 231` MUST trap!
    inline for (.{
        .{ .add_k = @as(u64, 230), .min_f = @as(u32, 2), .max_f = @as(u32, 6) },
        .{ .add_k = @as(u64, 231), .min_f = @as(u32, 1), .max_f = @as(u32, 3) }, // clz folds, div+231 MUST NOT fold!
    }) |tc| {
        const buildFn = struct {
            fn build(alloc: std.mem.Allocator) !Func {
                var f = Func.init("exh_clz_div", .{ .ptr_bits = 64, .endian = .little });
                try f.ret_types.append(alloc, .i8);
                const bb0 = try f.addBlock(alloc);
                const bb1 = try f.addBlock(alloc);
                const bb_trap = try f.addBlock(alloc);
                const bb_done = try f.addBlock(alloc);
                const a = try f.addBlockParam(alloc, bb0, .i8);
                const lz = try f.appendInst(alloc, bb0, .clz, .i8, .{ .un = .{ .a = a } });
                const eight = try f.addIconst(alloc, bb0, .i8, 8);
                const lz_oob = try f.appendInst(alloc, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ugt, .a = lz, .b = eight } });
                _ = try f.addBrIf(alloc, bb0, lz_oob, bb_trap, &.{}, bb1, &.{});
                const ten = try f.addIconst(alloc, bb1, .i8, 10);
                const q = try f.appendInst(alloc, bb1, .div_u, .i8, .{ .bin = .{ .a = a, .b = ten } });
                const k = try f.addIconst(alloc, bb1, .i8, tc.add_k);
                const sum = try f.appendInst(alloc, bb1, .add, .i8, .{ .bin = .{ .a = q, .b = k } });
                const ovf = try f.appendInst(alloc, bb1, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = sum, .b = q } });
                _ = try f.addBrIf(alloc, bb1, ovf, bb_trap, &.{}, bb_done, &.{sum});
                _ = try f.appendInst(alloc, bb_trap, .trap, .void, .{ .none = {} });
                const r = try f.addBlockParam(alloc, bb_done, .i8);
                _ = try f.addRet(alloc, bb_done, &.{r});
                return f;
            }
        };
        var orig = try buildFn.build(gpa);
        defer orig.deinit(gpa);
        var opt = try buildFn.build(gpa);
        defer opt.deinit(gpa);
        try expectExhaustiveU8SingleEquiv(gpa, &orig, &opt, tc.min_f, tc.max_f);
    }

    // 5. Exhaustive 65,536 pairs: `mul(a & 15, b & 15) + 30` (max 225+30=255, safe) vs `+ 31` (256, MUST trap!)
    inline for (.{
        .{ .add_k = @as(u64, 30), .min_f = @as(u32, 1), .max_f = @as(u32, 4) },
        .{ .add_k = @as(u64, 31), .min_f = @as(u32, 0), .max_f = @as(u32, 0) },
    }) |tc| {
        const buildFn = struct {
            fn build(alloc: std.mem.Allocator) !Func {
                var f = Func.init("exh_mul_range", .{ .ptr_bits = 64, .endian = .little });
                try f.ret_types.append(alloc, .i8);
                const bb0 = try f.addBlock(alloc);
                const bb_trap = try f.addBlock(alloc);
                const bb_done = try f.addBlock(alloc);
                const a = try f.addBlockParam(alloc, bb0, .i8);
                const b = try f.addBlockParam(alloc, bb0, .i8);
                const m15 = try f.addIconst(alloc, bb0, .i8, 15);
                const am = try f.appendInst(alloc, bb0, .bit_and, .i8, .{ .bin = .{ .a = a, .b = m15 } });
                const bm = try f.appendInst(alloc, bb0, .bit_and, .i8, .{ .bin = .{ .a = b, .b = m15 } });
                const prod = try f.appendInst(alloc, bb0, .mul, .i8, .{ .bin = .{ .a = am, .b = bm } });
                const k = try f.addIconst(alloc, bb0, .i8, tc.add_k);
                const sum = try f.appendInst(alloc, bb0, .add, .i8, .{ .bin = .{ .a = prod, .b = k } });
                const ovf = try f.appendInst(alloc, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = sum, .b = prod } });
                _ = try f.addBrIf(alloc, bb0, ovf, bb_trap, &.{}, bb_done, &.{sum});
                _ = try f.appendInst(alloc, bb_trap, .trap, .void, .{ .none = {} });
                const r = try f.addBlockParam(alloc, bb_done, .i8);
                _ = try f.addRet(alloc, bb_done, &.{r});
                return f;
            }
        };
        var orig = try buildFn.build(gpa);
        defer orig.deinit(gpa);
        var opt = try buildFn.build(gpa);
        defer opt.deinit(gpa);
        try expectExhaustiveU8PairEquiv(gpa, &orig, &opt, tc.min_f, tc.max_f);
    }

    // 6. Exhaustive 65,536 pairs: Offset-1 relational checks (`a <u b => a+1 <=u b`, `a <s b => a+1 <=s b`)
    //    AND negative `a <=u b => a+1 <=u b` MUST NOT fold!
    inline for (.{
        .{ .guard = ir.ICmpCond.ult, .chk = ir.ICmpCond.ule, .min_f = @as(u32, 1), .max_f = @as(u32, 4) },
        .{ .guard = ir.ICmpCond.slt, .chk = ir.ICmpCond.sle, .min_f = @as(u32, 1), .max_f = @as(u32, 4) },
        .{ .guard = ir.ICmpCond.ule, .chk = ir.ICmpCond.ule, .min_f = @as(u32, 0), .max_f = @as(u32, 0) },
    }) |tc| {
        const buildFn = struct {
            fn build(alloc: std.mem.Allocator) !Func {
                var f = Func.init("exh_off1", .{ .ptr_bits = 64, .endian = .little });
                try f.ret_types.append(alloc, .i8);
                const bb0 = try f.addBlock(alloc);
                const bb_ok = try f.addBlock(alloc);
                const bb_trap = try f.addBlock(alloc);
                const bb_done = try f.addBlock(alloc);
                const a = try f.addBlockParam(alloc, bb0, .i8);
                const b = try f.addBlockParam(alloc, bb0, .i8);
                const g = try f.appendInst(alloc, bb0, .icmp, .i1, .{ .icmp = .{ .cond = tc.guard, .a = a, .b = b } });
                _ = try f.addBrIf(alloc, bb0, g, bb_ok, &.{}, bb_done, &.{a});
                const one = try f.addIconst(alloc, bb_ok, .i8, 1);
                const next = try f.appendInst(alloc, bb_ok, .add, .i8, .{ .bin = .{ .a = a, .b = one } });
                const chk = try f.appendInst(alloc, bb_ok, .icmp, .i1, .{ .icmp = .{ .cond = tc.chk, .a = next, .b = b } });
                _ = try f.addBrIf(alloc, bb_ok, chk, bb_done, &.{next}, bb_trap, &.{});
                _ = try f.appendInst(alloc, bb_trap, .trap, .void, .{ .none = {} });
                const r = try f.addBlockParam(alloc, bb_done, .i8);
                _ = try f.addRet(alloc, bb_done, &.{r});
                return f;
            }
        };
        var orig = try buildFn.build(gpa);
        defer orig.deinit(gpa);
        var opt = try buildFn.build(gpa);
        defer opt.deinit(gpa);
        try expectExhaustiveU8PairEquiv(gpa, &orig, &opt, tc.min_f, tc.max_f);
    }

    // 7. DomTree scope isolation: fact learned on `then_bb` (`a < 10`) MUST NOT leak into `join_bb`!
    {
        const buildFn = struct {
            fn build(alloc: std.mem.Allocator) !Func {
                var f = Func.init("exh_dom_isolation", .{ .ptr_bits = 64, .endian = .little });
                try f.ret_types.append(alloc, .i8);
                const bb0 = try f.addBlock(alloc);
                const bb_then = try f.addBlock(alloc);
                const bb_else = try f.addBlock(alloc);
                const bb_join = try f.addBlock(alloc);
                const bb_trap = try f.addBlock(alloc);
                const bb_done = try f.addBlock(alloc);
                const a = try f.addBlockParam(alloc, bb0, .i8);
                const ten = try f.addIconst(alloc, bb0, .i8, 10);
                const g = try f.appendInst(alloc, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = a, .b = ten } });
                _ = try f.addBrIf(alloc, bb0, g, bb_then, &.{}, bb_else, &.{});
                _ = try f.addJmp(alloc, bb_then, bb_join, &.{a});
                _ = try f.addJmp(alloc, bb_else, bb_join, &.{a});
                const p = try f.addBlockParam(alloc, bb_join, .i8);
                // At join, `a` can be 255 (from else_bb), so `a + 1` MUST NOT fold!
                const one = try f.addIconst(alloc, bb_join, .i8, 1);
                const sum = try f.appendInst(alloc, bb_join, .add, .i8, .{ .bin = .{ .a = a, .b = one } });
                const ovf = try f.appendInst(alloc, bb_join, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = sum, .b = a } });
                const out = try f.appendInst(alloc, bb_join, .bit_xor, .i8, .{ .bin = .{ .a = sum, .b = p } });
                _ = try f.addBrIf(alloc, bb_join, ovf, bb_trap, &.{}, bb_done, &.{out});
                _ = try f.appendInst(alloc, bb_trap, .trap, .void, .{ .none = {} });
                const r = try f.addBlockParam(alloc, bb_done, .i8);
                _ = try f.addRet(alloc, bb_done, &.{r});
                return f;
            }
        };
        var orig = try buildFn.build(gpa);
        defer orig.deinit(gpa);
        var opt = try buildFn.build(gpa);
        defer opt.deinit(gpa);
        try expectExhaustiveU8SingleEquiv(gpa, &orig, &opt, 0, 0);
    }
}

test "range: zero_bits pointer alignment propagation, aligned ptr_add, and DomTree isolation" {
    const gpa = testing.allocator;

    // 1. Positive: stack_addr align=8 + aligned ptr_add(p, 16) proves (ptr & 7) == 0,
    //    while unaligned ptr_add(p, 4) MUST NOT fold (ptr & 7) == 0!
    {
        var f = Func.init("range_align_stack", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.ret_types.append(gpa, .i1);

        const ss = try f.addSlot(gpa, .{ .size = 32, .alignment = 8 });
        const bb0 = try f.addBlock(gpa);
        const p = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = ss, .off = 0 } });
        const c16 = try f.addIconst(gpa, bb0, .i64, 16);
        const c4 = try f.addIconst(gpa, bb0, .i64, 4);
        const m7 = try f.addIconst(gpa, bb0, .i64, 7);
        const z0 = try f.addIconst(gpa, bb0, .i64, 0);

        const p16 = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = p, .b = c16 } });
        const i16_v = try f.appendInst(gpa, bb0, .ptr_to_int, .i64, .{ .un = .{ .a = p16 } });
        const a16 = try f.appendInst(gpa, bb0, .bit_and, .i64, .{ .bin = .{ .a = i16_v, .b = m7 } });
        const ok16 = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = a16, .b = z0 } });

        const p4 = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = p, .b = c4 } });
        const i4_v = try f.appendInst(gpa, bb0, .ptr_to_int, .i64, .{ .un = .{ .a = p4 } });
        const a4 = try f.appendInst(gpa, bb0, .bit_and, .i64, .{ .bin = .{ .a = i4_v, .b = m7 } });
        const ok4 = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = a4, .b = z0 } });

        const out = try f.appendInst(gpa, bb0, .bit_and, .i1, .{ .bin = .{ .a = ok16, .b = ok4 } });
        _ = try f.addRet(gpa, bb0, &.{out});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const st = try range.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);
        try testing.expect(st.icmps_folded >= 1);
        try testing.expectEqual(ir.Opcode.iconst, f.instConst(ok16).op);
        try testing.expectEqual(@as(u64, 1), f.instConst(ok16).data.imm64);
        // `p + 4` is NOT 8-byte aligned (actually proven false or unfolded, MUST NOT fold to 1!)
        if (f.instConst(ok4).op == .iconst) {
            try testing.expectEqual(@as(u64, 0), f.instConst(ok4).data.imm64);
        }
    }

    // 2. Dominating `(ptr_to_int(p) & 7) == 0` proves `(ptr_to_int(ptr_add(p, -8)) & 7) == 0`
    //    in `then_bb`, and MUST NOT leak into `else_bb`!
    {
        var f = Func.init("range_align_dom", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.ret_types.append(gpa, .i1);

        const bb0 = try f.addBlock(gpa);
        const bb_then = try f.addBlock(gpa);
        const bb_else = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const m7 = try f.addIconst(gpa, bb0, .i64, 7);
        const z0 = try f.addIconst(gpa, bb0, .i64, 0);
        const pi = try f.appendInst(gpa, bb0, .ptr_to_int, .i64, .{ .un = .{ .a = p } });
        const masked = try f.appendInst(gpa, bb0, .bit_and, .i64, .{ .bin = .{ .a = pi, .b = m7 } });
        const aligned = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = masked, .b = z0 } });
        _ = try f.addBrIf(gpa, bb0, aligned, bb_then, &.{}, bb_else, &.{});

        const neg8 = try f.addIconst(gpa, bb_then, .i64, @bitCast(@as(i64, -8)));
        const p_prev = try f.appendInst(gpa, bb_then, .ptr_add, .ptr, .{ .bin = .{ .a = p, .b = neg8 } });
        const pi2 = try f.appendInst(gpa, bb_then, .ptr_to_int, .i64, .{ .un = .{ .a = p_prev } });
        const m2 = try f.appendInst(gpa, bb_then, .bit_and, .i64, .{ .bin = .{ .a = pi2, .b = m7 } });
        const aligned2 = try f.appendInst(gpa, bb_then, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = m2, .b = z0 } });
        _ = try f.addRet(gpa, bb_then, &.{aligned2});

        const m3 = try f.appendInst(gpa, bb_else, .bit_and, .i64, .{ .bin = .{ .a = pi, .b = m7 } });
        const aligned3 = try f.appendInst(gpa, bb_else, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = m3, .b = z0 } });
        _ = try f.addRet(gpa, bb_else, &.{aligned3});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        _ = try range.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);
        try testing.expectEqual(ir.Opcode.iconst, f.instConst(aligned2).op);
        try testing.expectEqual(@as(u64, 1), f.instConst(aligned2).data.imm64);
        // In `else_bb`, `aligned` was FALSE, so `aligned3` MUST NOT fold to 1!
        if (f.instConst(aligned3).op == .iconst) {
            try testing.expectEqual(@as(u64, 0), f.instConst(aligned3).data.imm64);
        }
    }
}

test "range: 1-hop transitive RelMap (a <u b && b <=u c => a <u c, negative a <=u b && b <=u c)" {
    const gpa = testing.allocator;

    // Positive: `a <u b` and `b <=u c` => `a <u c` folds to 1!
    // Negative: `a <=u b` and `b <=u c` => `a <u c` MUST NOT fold!
    inline for (.{
        .{ .c1 = ir.ICmpCond.ult, .c2 = ir.ICmpCond.ule, .expect_fold = true },
        .{ .c1 = ir.ICmpCond.ule, .c2 = ir.ICmpCond.ult, .expect_fold = true },
        .{ .c1 = ir.ICmpCond.ule, .c2 = ir.ICmpCond.ule, .expect_fold = false },
        .{ .c1 = ir.ICmpCond.slt, .c2 = ir.ICmpCond.sle, .expect_fold = true },
        .{ .c1 = ir.ICmpCond.sle, .c2 = ir.ICmpCond.sle, .expect_fold = false },
    }) |tc| {
        var f = Func.init("range_trans_rel", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.ret_types.append(gpa, .i1);

        const bb0 = try f.addBlock(gpa);
        const bb1 = try f.addBlock(gpa);
        const bb2 = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);
        const a = try f.addBlockParam(gpa, bb0, .i64);
        const b = try f.addBlockParam(gpa, bb0, .i64);
        const c = try f.addBlockParam(gpa, bb0, .i64);
        const f0 = try f.addIconst(gpa, bb0, .i1, 0);
        const g1 = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = tc.c1, .a = a, .b = b } });
        _ = try f.addBrIf(gpa, bb0, g1, bb1, &.{}, bb_exit, &.{f0});

        const g2 = try f.appendInst(gpa, bb1, .icmp, .i1, .{ .icmp = .{ .cond = tc.c2, .a = b, .b = c } });
        _ = try f.addBrIf(gpa, bb1, g2, bb2, &.{}, bb_exit, &.{f0});

        const chk_cond: ir.ICmpCond = if (tc.c1 == .slt or tc.c1 == .sle) .slt else .ult;
        const chk = try f.appendInst(gpa, bb2, .icmp, .i1, .{ .icmp = .{ .cond = chk_cond, .a = a, .b = c } });
        _ = try f.addJmp(gpa, bb2, bb_exit, &.{chk});

        const r = try f.addBlockParam(gpa, bb_exit, .i1);
        _ = try f.addRet(gpa, bb_exit, &.{r});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        _ = try range.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);
        if (tc.expect_fold) {
            try testing.expectEqual(ir.Opcode.iconst, f.instConst(chk).op);
            try testing.expectEqual(@as(u64, 1), f.instConst(chk).data.imm64);
        } else {
            try testing.expectEqual(ir.Opcode.icmp, f.instConst(chk).op);
        }
    }
}

test "range exhaustive 8-bit: zero_bits alignment & 1-hop transitive RelMap soundness" {
    const gpa = testing.allocator;

    // 1. Exhaustive 256 values: `((a & 248) + 16) & 7 == 0` MUST fold to true,
    //    `((a & 248) + 4) & 7 == 0` MUST NOT fold to true (always false -> traps)!
    inline for (.{
        .{ .delta = @as(u64, 16), .min_f = @as(u32, 1), .max_f = @as(u32, 4) },
        .{ .delta = @as(u64, 4), .min_f = @as(u32, 0), .max_f = @as(u32, 0) },
    }) |tc| {
        const buildFn = struct {
            fn build(alloc: std.mem.Allocator) !Func {
                var f = Func.init("exh_zero_bits", .{ .ptr_bits = 64, .endian = .little });
                try f.ret_types.append(alloc, .i8);
                const bb0 = try f.addBlock(alloc);
                const bb_ok = try f.addBlock(alloc);
                const bb_trap = try f.addBlock(alloc);
                const a = try f.addBlockParam(alloc, bb0, .i8);
                const m248 = try f.addIconst(alloc, bb0, .i8, 248);
                const d = try f.addIconst(alloc, bb0, .i8, tc.delta);
                const m7 = try f.addIconst(alloc, bb0, .i8, 7);
                const z0 = try f.addIconst(alloc, bb0, .i8, 0);
                const aligned = try f.appendInst(alloc, bb0, .bit_and, .i8, .{ .bin = .{ .a = a, .b = m248 } });
                const shifted = try f.appendInst(alloc, bb0, .add, .i8, .{ .bin = .{ .a = aligned, .b = d } });
                const rem = try f.appendInst(alloc, bb0, .bit_and, .i8, .{ .bin = .{ .a = shifted, .b = m7 } });
                const chk = try f.appendInst(alloc, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = rem, .b = z0 } });
                _ = try f.addBrIf(alloc, bb0, chk, bb_ok, &.{}, bb_trap, &.{});
                _ = try f.addRet(alloc, bb_ok, &.{shifted});
                _ = try f.appendInst(alloc, bb_trap, .trap, .void, .{ .none = {} });
                return f;
            }
        };
        var orig = try buildFn.build(gpa);
        defer orig.deinit(gpa);
        var opt = try buildFn.build(gpa);
        defer opt.deinit(gpa);
        try expectExhaustiveU8SingleEquiv(gpa, &orig, &opt, tc.min_f, tc.max_f);
    }

    // 2. Exhaustive 65,536 pairs: `a <u b && b <=u 200 => a <u 200` (MUST fold)
    //    vs `a <=u b && b <=u 200 => a <u 200` (MUST NOT fold; a=200, b=200 traps!).
    inline for (.{
        .{ .c1 = ir.ICmpCond.ult, .min_f = @as(u32, 1), .max_f = @as(u32, 4) },
        .{ .c1 = ir.ICmpCond.ule, .min_f = @as(u32, 0), .max_f = @as(u32, 0) },
    }) |tc| {
        const buildFn = struct {
            fn build(alloc: std.mem.Allocator) !Func {
                var f = Func.init("exh_trans_rel", .{ .ptr_bits = 64, .endian = .little });
                try f.ret_types.append(alloc, .i8);
                const bb0 = try f.addBlock(alloc);
                const bb1 = try f.addBlock(alloc);
                const bb2 = try f.addBlock(alloc);
                const bb_trap = try f.addBlock(alloc);
                const bb_done = try f.addBlock(alloc);
                const a = try f.addBlockParam(alloc, bb0, .i8);
                const b = try f.addBlockParam(alloc, bb0, .i8);
                const c200 = try f.addIconst(alloc, bb0, .i8, 200);
                const g1 = try f.appendInst(alloc, bb0, .icmp, .i1, .{ .icmp = .{ .cond = tc.c1, .a = a, .b = b } });
                _ = try f.addBrIf(alloc, bb0, g1, bb1, &.{}, bb_done, &.{a});
                const g2 = try f.appendInst(alloc, bb1, .icmp, .i1, .{ .icmp = .{ .cond = .ule, .a = b, .b = c200 } });
                _ = try f.addBrIf(alloc, bb1, g2, bb2, &.{}, bb_done, &.{b});
                const chk = try f.appendInst(alloc, bb2, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = a, .b = c200 } });
                _ = try f.addBrIf(alloc, bb2, chk, bb_done, &.{a}, bb_trap, &.{});
                _ = try f.appendInst(alloc, bb_trap, .trap, .void, .{ .none = {} });
                const r = try f.addBlockParam(alloc, bb_done, .i8);
                _ = try f.addRet(alloc, bb_done, &.{r});
                return f;
            }
        };
        var orig = try buildFn.build(gpa);
        defer orig.deinit(gpa);
        var opt = try buildFn.build(gpa);
        defer opt.deinit(gpa);
        try expectExhaustiveU8PairEquiv(gpa, &orig, &opt, tc.min_f, tc.max_f);
    }
}

test "zest-2m3.3: range exhaustive 8-bit: unsigned add no-overflow (a +% C >=u a) implies sum >=u C" {
    const gpa = testing.allocator;

    // Positive: `s = a +% 48; if (s <u a) trap; if (s <u 48) trap;` -> second check MUST fold to false!
    // Negative: `s = a +% 48; if (s <u a) trap; if (s <u 49) trap;` -> second check MUST NOT fold (a=0 => s=48 < 49 traps)!
    inline for (.{
        .{ .lim = @as(u64, 48), .min_f = @as(u32, 1), .max_f = @as(u32, 4) },
        .{ .lim = @as(u64, 49), .min_f = @as(u32, 0), .max_f = @as(u32, 0) },
    }) |tc| {
        const buildFn = struct {
            fn build(alloc: std.mem.Allocator) !Func {
                var f = Func.init("exh_uadd_noovf", .{ .ptr_bits = 64, .endian = .little });
                try f.ret_types.append(alloc, .i8);
                const bb0 = try f.addBlock(alloc);
                const bb_ok = try f.addBlock(alloc);
                const bb_trap = try f.addBlock(alloc);
                const bb_done = try f.addBlock(alloc);
                const a = try f.addBlockParam(alloc, bb0, .i8);
                const c48 = try f.addIconst(alloc, bb0, .i8, 48);
                const clim = try f.addIconst(alloc, bb0, .i8, tc.lim);
                const s = try f.appendInst(alloc, bb0, .add, .i8, .{ .bin = .{ .a = a, .b = c48 } });
                const ovf = try f.appendInst(alloc, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = s, .b = a } });
                _ = try f.addBrIf(alloc, bb0, ovf, bb_trap, &.{}, bb_ok, &.{});
                const dead_chk = try f.appendInst(alloc, bb_ok, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = s, .b = clim } });
                _ = try f.addBrIf(alloc, bb_ok, dead_chk, bb_trap, &.{}, bb_done, &.{});
                _ = try f.addRet(alloc, bb_done, &.{s});
                _ = try f.appendInst(alloc, bb_trap, .trap, .void, .{ .none = {} });
                return f;
            }
        };
        var orig = try buildFn.build(gpa);
        defer orig.deinit(gpa);
        var opt = try buildFn.build(gpa);
        defer opt.deinit(gpa);
        try expectExhaustiveU8SingleEquiv(gpa, &orig, &opt, tc.min_f, tc.max_f);
    }
}

test "zest-2m3.4 Neon regressions: F1 (1-succ terminator with use), F2 (scratch not cached), F3 (OOM safety), and empty-range OOB" {
    const gpa = testing.allocator;
    const r0 = mach.PhysReg.fromIndex(0);
    const r1 = mach.PhysReg.fromIndex(1);

    // 1. Neon F1: 1-succ block whose terminator has a `.use` operand (`br_if` with 1 succ,
    //    like x86_64 0-case `br_table` / indirect branch). `edgePlacement` MUST return
    //    `.at_target_entry` so split-reconciliation edits on `bb0 -> tramp` run AFTER the
    //    terminator rather than clobbering its `.use` register.
    {
        var vf = mach.VFunc.init("neon_f1_1succ_term_use", mock_x86_target);
        defer vf.deinit(gpa);

        const bb0 = try vf.addBlock(gpa);
        const bb1 = try vf.addBlock(gpa);
        const a = try vf.addVReg(gpa, .gp, 8);
        const b = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.entry_args), &.{
            .{ .vreg = a, .kind = .def, .constraint = .{ .fixed = r0 } },
            .{ .vreg = b, .kind = .def, .constraint = .{ .fixed = r1 } },
        }, .{});
        // 1-succ terminator with `.use` operand `a`!
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.br_if), &.{.{ .vreg = a, .kind = .use }}, .{
            .flags = .{ .is_terminator = true },
        });
        try vf.addEdge(gpa, bb0, bb1, &.{});
        _ = try vf.appendInst(gpa, bb1, @backingInt(MockOp.ret_gp), &.{
            .{ .vreg = b, .kind = .use, .constraint = .{ .fixed = r0 } },
        }, .{ .flags = .{ .is_terminator = true, .is_ret = true } });

        var alloc = try regalloc.allocate(gpa, &vf);
        defer alloc.deinit(gpa);
        try testing.expectEqual(regalloc.EdgePlacement.at_target_entry, regalloc.AllocResult.edgePlacement(&vf, bb0));
        try testing.expectEqual(@as(u64, 42), try verifyAndRunAllocated(gpa, &vf, &alloc, &.{ 1, 42 }, &.{}));
    }

    // 2. Stage2 ReleaseSafe OOB regression: when `optimizeBlockSpillReloads` deletes a
    //    redundant `load_spill`, all empty `before_inst` / `after_inst` / `edge_edits`
    //    ranges must have `start <= edits.len` (never panicking on `beforeInstEdits`).
    {
        var vf = mach.VFunc.init("neon_empty_range_oob", mock_x86_target);
        defer vf.deinit(gpa);

        const bb0 = try vf.addBlock(gpa);
        const k1 = try vf.addVReg(gpa, .gp, 8);
        const k2 = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.entry_args), &.{
            .{ .vreg = k1, .kind = .def, .constraint = .{ .fixed = r0 } },
            .{ .vreg = k2, .kind = .def, .constraint = .{ .fixed = r1 } },
        }, .{});
        const sp = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.mov_imm), &.{.{ .vreg = sp, .kind = .def }}, .{ .payload = 9 });
        const cres = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.call_fn), &.{
            .{ .vreg = cres, .kind = .def, .constraint = .{ .fixed = r0 } },
            .{ .vreg = k1, .kind = .use, .constraint = .{ .fixed = r0 } },
            .{ .vreg = k2, .kind = .use, .constraint = .{ .fixed = r1 } },
        }, .{
            .flags = .{ .is_call = true },
            .clobbers_gp = mock_x86_target.gp_caller_saved,
            .clobbers_fp = mock_x86_target.fp_caller_saved,
        });
        const v1 = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.add2), &.{ .{ .vreg = v1, .kind = .def, .constraint = .{ .tied = 1 } }, .{ .vreg = cres, .kind = .use }, .{ .vreg = sp, .kind = .use } }, .{});
        const v2 = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.add2), &.{ .{ .vreg = v2, .kind = .def, .constraint = .{ .tied = 1 } }, .{ .vreg = v1, .kind = .use }, .{ .vreg = sp, .kind = .use } }, .{});
        const t1 = try vf.addVReg(gpa, .gp, 8);
        const t2 = try vf.addVReg(gpa, .gp, 8);
        const t3 = try vf.addVReg(gpa, .gp, 8);
        const t4 = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.add2), &.{ .{ .vreg = t1, .kind = .def, .constraint = .{ .tied = 1 } }, .{ .vreg = v2, .kind = .use }, .{ .vreg = k1, .kind = .use } }, .{});
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.add2), &.{ .{ .vreg = t2, .kind = .def, .constraint = .{ .tied = 1 } }, .{ .vreg = t1, .kind = .use }, .{ .vreg = k1, .kind = .use } }, .{});
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.add2), &.{ .{ .vreg = t3, .kind = .def, .constraint = .{ .tied = 1 } }, .{ .vreg = t2, .kind = .use }, .{ .vreg = k2, .kind = .use } }, .{});
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.add2), &.{ .{ .vreg = t4, .kind = .def, .constraint = .{ .tied = 1 } }, .{ .vreg = t3, .kind = .use }, .{ .vreg = k2, .kind = .use } }, .{});
        // Last instruction has 0 before/after edits at old_edits.len -> must not panic!
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.ret_gp), &.{.{ .vreg = t4, .kind = .use, .constraint = .{ .fixed = r0 } }}, .{ .flags = .{ .is_terminator = true, .is_ret = true } });

        var alloc = try regalloc.allocate(gpa, &vf);
        defer alloc.deinit(gpa);
        for (0..vf.insts.items.len) |i| {
            const iid = mach.VInstId.fromIndex(@intCast(i));
            _ = alloc.beforeInstEdits(iid);
            _ = alloc.afterInstEdits(iid);
            try testing.expect(alloc.before_inst[i].start <= alloc.edits.len);
            try testing.expect(alloc.after_inst[i].start <= alloc.edits.len);
        }
    }

    // 3. Neon F3: Exhaustive OOM injection across splitting + spilling allocation must have
    //    zero leaks and zero double-frees!
    const oomRunner = struct {
        fn run(alloc_mem: std.mem.Allocator) !void {
            var vf = mach.VFunc.init("neon_f3_oom", mock_arm64_target);
            defer vf.deinit(alloc_mem);

            const bb_entry = try vf.addBlock(alloc_mem);
            const bb_loop = try vf.addBlock(alloc_mem);
            const bb_exit = try vf.addBlock(alloc_mem);
            vf.block(bb_loop).loop_depth = 1;

            const a = try vf.addVReg(alloc_mem, .gp, 8);
            const b = try vf.addVReg(alloc_mem, .gp, 8);
            _ = try vf.appendInst(alloc_mem, bb_entry, @backingInt(MockOp.entry_args), &.{
                .{ .vreg = a, .kind = .def, .constraint = .{ .fixed = r0 } },
                .{ .vreg = b, .kind = .def, .constraint = .{ .fixed = r1 } },
            }, .{});
            const c = try vf.addVReg(alloc_mem, .gp, 8);
            const d = try vf.addVReg(alloc_mem, .gp, 8);
            const z = try vf.addVReg(alloc_mem, .gp, 8);
            _ = try vf.appendInst(alloc_mem, bb_entry, @backingInt(MockOp.mov_imm), &.{.{ .vreg = c, .kind = .def }}, .{ .payload = 7 });
            _ = try vf.appendInst(alloc_mem, bb_entry, @backingInt(MockOp.mov_imm), &.{.{ .vreg = d, .kind = .def }}, .{ .payload = 50 });
            _ = try vf.appendInst(alloc_mem, bb_entry, @backingInt(MockOp.mov_imm), &.{.{ .vreg = z, .kind = .def }}, .{ .payload = 0 });
            _ = try vf.appendInst(alloc_mem, bb_entry, @backingInt(MockOp.jmp), &.{}, .{ .flags = .{ .is_terminator = true } });
            try vf.addEdge(alloc_mem, bb_entry, bb_loop, &.{z});

            const acc = try vf.addBlockParam(alloc_mem, bb_loop, .gp, 8);
            const t1 = try vf.addVReg(alloc_mem, .gp, 8);
            const t2 = try vf.addVReg(alloc_mem, .gp, 8);
            const next_acc = try vf.addVReg(alloc_mem, .gp, 8);
            const cond = try vf.addVReg(alloc_mem, .gp, 8);
            _ = try vf.appendInst(alloc_mem, bb_loop, @backingInt(MockOp.add3), &.{ .{ .vreg = t1, .kind = .def }, .{ .vreg = acc, .kind = .use }, .{ .vreg = a, .kind = .use } }, .{});
            _ = try vf.appendInst(alloc_mem, bb_loop, @backingInt(MockOp.add3), &.{ .{ .vreg = t2, .kind = .def }, .{ .vreg = t1, .kind = .use }, .{ .vreg = b, .kind = .use } }, .{});
            _ = try vf.appendInst(alloc_mem, bb_loop, @backingInt(MockOp.add3), &.{ .{ .vreg = next_acc, .kind = .def }, .{ .vreg = t2, .kind = .use }, .{ .vreg = c, .kind = .use } }, .{});
            _ = try vf.appendInst(alloc_mem, bb_loop, @backingInt(MockOp.cmp_lt), &.{ .{ .vreg = cond, .kind = .def }, .{ .vreg = next_acc, .kind = .use }, .{ .vreg = d, .kind = .use } }, .{});
            _ = try vf.appendInst(alloc_mem, bb_loop, @backingInt(MockOp.br_if), &.{.{ .vreg = cond, .kind = .use }}, .{ .flags = .{ .is_terminator = true } });
            try vf.addEdge(alloc_mem, bb_loop, bb_loop, &.{next_acc});
            try vf.addEdge(alloc_mem, bb_loop, bb_exit, &.{next_acc});

            const out_acc = try vf.addBlockParam(alloc_mem, bb_exit, .gp, 8);
            const cres = try vf.addVReg(alloc_mem, .gp, 8);
            _ = try vf.appendInst(alloc_mem, bb_exit, @backingInt(MockOp.call_fn), &.{
                .{ .vreg = cres, .kind = .def, .constraint = .{ .fixed = r0 } },
                .{ .vreg = out_acc, .kind = .use, .constraint = .{ .fixed = r0 } },
                .{ .vreg = a, .kind = .use, .constraint = .{ .fixed = r1 } },
            }, .{
                .flags = .{ .is_call = true },
                .clobbers_gp = mock_arm64_target.gp_caller_saved,
                .clobbers_fp = mock_arm64_target.fp_caller_saved,
            });
            const s1 = try vf.addVReg(alloc_mem, .gp, 8);
            const s2 = try vf.addVReg(alloc_mem, .gp, 8);
            const s3 = try vf.addVReg(alloc_mem, .gp, 8);
            const s4 = try vf.addVReg(alloc_mem, .gp, 8);
            _ = try vf.appendInst(alloc_mem, bb_exit, @backingInt(MockOp.add3), &.{ .{ .vreg = s1, .kind = .def }, .{ .vreg = cres, .kind = .use }, .{ .vreg = a, .kind = .use } }, .{});
            _ = try vf.appendInst(alloc_mem, bb_exit, @backingInt(MockOp.add3), &.{ .{ .vreg = s2, .kind = .def }, .{ .vreg = s1, .kind = .use }, .{ .vreg = b, .kind = .use } }, .{});
            _ = try vf.appendInst(alloc_mem, bb_exit, @backingInt(MockOp.add3), &.{ .{ .vreg = s3, .kind = .def }, .{ .vreg = s2, .kind = .use }, .{ .vreg = c, .kind = .use } }, .{});
            _ = try vf.appendInst(alloc_mem, bb_exit, @backingInt(MockOp.add3), &.{ .{ .vreg = s4, .kind = .def }, .{ .vreg = s3, .kind = .use }, .{ .vreg = d, .kind = .use } }, .{});
            _ = try vf.appendInst(alloc_mem, bb_exit, @backingInt(MockOp.ret_gp), &.{.{ .vreg = s4, .kind = .use, .constraint = .{ .fixed = r0 } }}, .{ .flags = .{ .is_terminator = true, .is_ret = true } });

            var alloc = try regalloc.allocate(alloc_mem, &vf);
            alloc.deinit(alloc_mem);
        }
    };
    try testing.checkAllAllocationFailures(gpa, oomRunner.run, .{});
}

test "zest-2m3.5: range narrows non-negative int_to_float_u to int_to_float_s (positive and negative)" {
    const gpa = testing.allocator;

    // Positive: `x & 15` has proven range [0, 15] <= maxInt(i64) -> int_to_float_u becomes int_to_float_s!
    {
        var f = Func.init("u2f_narrow_pos", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.ret_types.append(gpa, .f64);

        const bb0 = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, .i64);
        const c15 = try f.addIconst(gpa, bb0, .i64, 15);
        const m = try f.appendInst(gpa, bb0, .bit_and, .i64, .{ .bin = .{ .a = x, .b = c15 } });
        const flt = try f.appendInst(gpa, bb0, .int_to_float_u, .f64, .{ .un = .{ .a = m } });
        _ = try f.addRet(gpa, bb0, &.{flt});

        var c = try Cfg.compute(gpa, &f);
        defer c.deinit(gpa);
        _ = try range.run(gpa, &f, &c);
        try verify_mod.verify(gpa, &f);
        try testing.expectEqual(ir.Opcode.int_to_float_s, f.instConst(flt).op);
    }

    // Negative: unconstrained `x: i64` may have bit 63 set -> MUST remain int_to_float_u!
    {
        var f = Func.init("u2f_narrow_neg", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.ret_types.append(gpa, .f64);

        const bb0 = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, .i64);
        const flt = try f.appendInst(gpa, bb0, .int_to_float_u, .f64, .{ .un = .{ .a = x } });
        _ = try f.addRet(gpa, bb0, &.{flt});

        var c = try Cfg.compute(gpa, &f);
        defer c.deinit(gpa);
        _ = try range.run(gpa, &f, &c);
        try verify_mod.verify(gpa, &f);
        try testing.expectEqual(ir.Opcode.int_to_float_u, f.instConst(flt).op);
    }
}

test "Neon zest-2m3.5 regressions: schedule call_ret2/volatile/atomic/zext-load & range u2f_narrowed stats" {
    const gpa = testing.allocator;

    // F1: `schedule.run` MUST preserve strict `call` -> `call_ret2` adjacency even when a pure chain
    //     depending on `call` has higher critical-path height than `call_ret2`!
    {
        var f = Func.init("neon_sched_call_ret2", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const bb1 = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, .f64);
        const y = try f.addBlockParam(gpa, bb0, .f64);
        const k1 = try f.addIconst(gpa, bb0, .i64, 1);
        const call_args = try f.addInstList(gpa, &.{});
        const c = try f.appendInst(gpa, bb0, .call, .ptr, .{ .call = .{
            .sym_kind = .nav,
            .sym_id = 1,
            .args = call_args,
            .cc = 0,
        } });
        const c2 = try f.appendInst(gpa, bb0, .call_ret2, .i64, .{ .un = .{ .a = c } });
        // Long pure chain depending on `c` (height > height[c2] = 1).
        const p = try f.appendInst(gpa, bb0, .ptr_to_int, .i64, .{ .un = .{ .a = c } });
        const q = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = p, .b = k1 } });
        const r = try f.appendInst(gpa, bb0, .mul, .i64, .{ .bin = .{ .a = q, .b = k1 } });
        // Trigger scheduler with a high-latency fdiv.
        const d = try f.appendInst(gpa, bb0, .fdiv, .f64, .{ .bin = .{ .a = x, .b = y } });
        const di = try f.appendInst(gpa, bb0, .float_to_int_s, .i64, .{ .un = .{ .a = d } });
        const sum = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = r, .b = di } });
        _ = try f.addJmp(gpa, bb0, bb1, &.{ c2, sum });

        const p_len = try f.addBlockParam(gpa, bb1, .i64);
        const p_sum = try f.addBlockParam(gpa, bb1, .i64);
        const out = try f.appendInst(gpa, bb1, .add, .i64, .{ .bin = .{ .a = p_len, .b = p_sum } });
        _ = try f.addRet(gpa, bb1, &.{out});

        try verify_mod.verify(gpa, &f);
        _ = try schedule.run(gpa, &f);
        // Verifier checks strict `call` -> `call_ret2` adjacency!
        try verify_mod.verify(gpa, &f);

        const insts = f.blockConst(bb0).insts.items;
        var call_pos: usize = std.math.maxInt(usize);
        var ret2_pos: usize = std.math.maxInt(usize);
        for (insts, 0..) |iid, idx| {
            if (iid == c) call_pos = idx;
            if (iid == c2) ret2_pos = idx;
        }
        try testing.expectEqual(call_pos + 1, ret2_pos);
    }

    // F2a: `schedule.run` MUST NOT reorder volatile loads relative to each other.
    {
        var f = Func.init("neon_sched_volatile_load", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .f64);

        const bb0 = try f.addBlock(gpa);
        const ptr = try f.addBlockParam(gpa, bb0, .ptr);
        const scale = try f.addBlockParam(gpa, bb0, .f64);
        var vflags = MemFlags.fromAlign(8);
        vflags.is_volatile = true;
        const ld0 = try f.appendInst(gpa, bb0, .load, .f64, .{ .load = .{ .ptr = ptr, .off = 0, .flags = vflags } });
        const ld1 = try f.appendInst(gpa, bb0, .load, .f64, .{ .load = .{ .ptr = ptr, .off = 8, .flags = vflags } });
        const div1 = try f.appendInst(gpa, bb0, .fdiv, .f64, .{ .bin = .{ .a = ld1, .b = scale } });
        const res = try f.appendInst(gpa, bb0, .fadd, .f64, .{ .bin = .{ .a = ld0, .b = div1 } });
        _ = try f.addRet(gpa, bb0, &.{res});

        try verify_mod.verify(gpa, &f);
        _ = try schedule.run(gpa, &f);
        try verify_mod.verify(gpa, &f);

        const insts = f.blockConst(bb0).insts.items;
        var p0: usize = 0;
        var p1: usize = 0;
        for (insts, 0..) |iid, idx| {
            if (iid == ld0) p0 = idx;
            if (iid == ld1) p1 = idx;
        }
        try testing.expect(p0 < p1);
    }

    // F2b: `schedule.run` MUST NOT hoist a normal load above an atomic load.
    {
        var f = Func.init("neon_sched_atomic_load", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .f64);

        const bb0 = try f.addBlock(gpa);
        const flag_ptr = try f.addBlockParam(gpa, bb0, .ptr);
        const data_ptr = try f.addBlockParam(gpa, bb0, .ptr);
        const denom = try f.addBlockParam(gpa, bb0, .f64);
        var aflags = MemFlags.fromAlign(8);
        aflags.is_atomic = true;
        const flag = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = flag_ptr, .off = 0, .flags = aflags } });
        const val = try f.appendInst(gpa, bb0, .load, .f64, .{ .load = .{ .ptr = data_ptr, .off = 0, .flags = MemFlags.fromAlign(8) } });
        const q = try f.appendInst(gpa, bb0, .fdiv, .f64, .{ .bin = .{ .a = val, .b = denom } });
        const ff = try f.appendInst(gpa, bb0, .int_to_float_s, .f64, .{ .un = .{ .a = flag } });
        const sum = try f.appendInst(gpa, bb0, .fadd, .f64, .{ .bin = .{ .a = q, .b = ff } });
        _ = try f.addRet(gpa, bb0, &.{sum});

        try verify_mod.verify(gpa, &f);
        _ = try schedule.run(gpa, &f);
        try verify_mod.verify(gpa, &f);

        const insts = f.blockConst(bb0).insts.items;
        var pf: usize = 0;
        var pv: usize = 0;
        for (insts, 0..) |iid, idx| {
            if (iid == flag) pf = idx;
            if (iid == val) pv = idx;
        }
        try testing.expect(pf < pv);
    }

    // F3: `range.run` narrowing `int_to_float_u -> int_to_float_s` MUST report `changedAny() == true`.
    {
        var f = Func.init("neon_range_u2f_stats", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .f64);

        const bb0 = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, .i64);
        const m15 = try f.addIconst(gpa, bb0, .i64, 15);
        const masked = try f.appendInst(gpa, bb0, .bit_and, .i64, .{ .bin = .{ .a = x, .b = m15 } });
        const flt = try f.appendInst(gpa, bb0, .int_to_float_u, .f64, .{ .un = .{ .a = masked } });
        _ = try f.addRet(gpa, bb0, &.{flt});

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const st = try range.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);
        try testing.expect(st.changedAny());
        try testing.expectEqual(@as(u32, 1), st.u2f_narrowed);
        try testing.expectEqual(ir.Opcode.int_to_float_s, f.instConst(flt).op);
    }

    // F4: `schedule.run` preserves `load(i8/i16/i32)` -> `zext` adjacency for `isel` `fused_zext_load`.
    {
        var f = Func.init("neon_sched_zext_load", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .f64);

        const bb0 = try f.addBlock(gpa);
        const ptr = try f.addBlockParam(gpa, bb0, .ptr);
        const x = try f.addBlockParam(gpa, bb0, .f64);
        const y = try f.addBlockParam(gpa, bb0, .f64);
        const ld = try f.appendInst(gpa, bb0, .load, .i8, .{ .load = .{ .ptr = ptr, .off = 0, .flags = MemFlags.fromAlign(1) } });
        const zx = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = ld } });
        const d = try f.appendInst(gpa, bb0, .fdiv, .f64, .{ .bin = .{ .a = x, .b = y } });
        const zf = try f.appendInst(gpa, bb0, .int_to_float_s, .f64, .{ .un = .{ .a = zx } });
        const out = try f.appendInst(gpa, bb0, .fadd, .f64, .{ .bin = .{ .a = d, .b = zf } });
        _ = try f.addRet(gpa, bb0, &.{out});

        try verify_mod.verify(gpa, &f);
        _ = try schedule.run(gpa, &f);
        try verify_mod.verify(gpa, &f);

        const insts = f.blockConst(bb0).insts.items;
        var p_ld: usize = 0;
        var p_zx: usize = 0;
        for (insts, 0..) |iid, idx| {
            if (iid == ld) p_ld = idx;
            if (iid == zx) p_zx = idx;
        }
        try testing.expectEqual(p_ld + 1, p_zx);
    }
}

test "Regalloc v2: intra-block call-boundary live-range splitting (x86 2-addr & ARM64 3-addr)" {
    const gpa = testing.allocator;
    const r0 = mach.PhysReg.fromIndex(0);
    const r1 = mach.PhysReg.fromIndex(1);
    const r2 = mach.PhysReg.fromIndex(2);

    // 1. x86 2-addr mock target (4 GPRs: r0,r1 caller-saved; r2,r3 callee-saved):
    //    `k0` and `k1` occupy both callee-saved regs across the in-block call (higher use weight),
    //    while `v_hot` is used 4x BEFORE the call and 4x AFTER the call in the SAME single block!
    //    Without intra-block call splitting, `v_hot` spills for the entire block (>= 4+ reloads).
    //    With intra-block call splitting, `v_hot` gets a caller-saved reg before AND after the call
    //    (at most 1 store before call + 1 load after call!).
    {
        var vf = mach.VFunc.init("ra_v2_intrablock_call_split_x86", mock_x86_target);
        defer vf.deinit(gpa);

        const bb0 = try vf.addBlock(gpa);
        const k0 = try vf.addVReg(gpa, .gp, 8);
        const k1 = try vf.addVReg(gpa, .gp, 8);
        const v_hot = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.entry_args), &.{
            .{ .vreg = k0, .kind = .def, .constraint = .{ .fixed = r0 } },
            .{ .vreg = k1, .kind = .def, .constraint = .{ .fixed = r1 } },
            .{ .vreg = v_hot, .kind = .def, .constraint = .{ .fixed = r2 } },
        }, .{});

        // Give `k0` and `k1` heavier total use weight than `v_hot` so `k0` & `k1` win r2 & r3!
        var acc = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.mov_imm), &.{.{ .vreg = acc, .kind = .def }}, .{ .payload = 1 });

        for (0..6) |_| {
            const n1 = try vf.addVReg(gpa, .gp, 8);
            _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.add2), &.{
                .{ .vreg = n1, .kind = .def, .constraint = .{ .tied = 1 } },
                .{ .vreg = acc, .kind = .use },
                .{ .vreg = k0, .kind = .use },
            }, .{});
            const n2 = try vf.addVReg(gpa, .gp, 8);
            _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.add2), &.{
                .{ .vreg = n2, .kind = .def, .constraint = .{ .tied = 1 } },
                .{ .vreg = n1, .kind = .use },
                .{ .vreg = k1, .kind = .use },
            }, .{});
            acc = n2;
        }

        // Pre-call hot uses of `v_hot` (4 uses, interleaved with other ops so reload-cache alone can't hide all!).
        var pre_insts: [4]mach.VInstId = undefined;
        for (0..4) |i| {
            const n1 = try vf.addVReg(gpa, .gp, 8);
            pre_insts[i] = try vf.appendInst(gpa, bb0, @backingInt(MockOp.add2), &.{
                .{ .vreg = n1, .kind = .def, .constraint = .{ .tied = 1 } },
                .{ .vreg = acc, .kind = .use },
                .{ .vreg = v_hot, .kind = .use },
            }, .{});
            acc = n1;
        }

        // In-block call: uses `v_hot` as a fixed call arg AND `acc` as the other arg, clobbering caller-saved r0|r1!
        const call_res = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.call_fn), &.{
            .{ .vreg = call_res, .kind = .def, .constraint = .{ .fixed = r0 } },
            .{ .vreg = acc, .kind = .use, .constraint = .{ .fixed = r0 } },
            .{ .vreg = v_hot, .kind = .use, .constraint = .{ .fixed = r1 } },
        }, .{
            .flags = .{ .is_call = true },
            .clobbers_gp = mock_x86_target.gp_caller_saved,
            .clobbers_fp = mock_x86_target.fp_caller_saved,
        });

        acc = call_res;
        // Post-call hot uses of `v_hot` (4 uses) + `k0` and `k1` (keeping k0, k1 live across call!).
        for (0..4) |_| {
            const n1 = try vf.addVReg(gpa, .gp, 8);
            _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.add2), &.{
                .{ .vreg = n1, .kind = .def, .constraint = .{ .tied = 1 } },
                .{ .vreg = acc, .kind = .use },
                .{ .vreg = v_hot, .kind = .use },
            }, .{});
            acc = n1;
        }
        for (0..4) |_| {
            const n1 = try vf.addVReg(gpa, .gp, 8);
            _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.add2), &.{
                .{ .vreg = n1, .kind = .def, .constraint = .{ .tied = 1 } },
                .{ .vreg = acc, .kind = .use },
                .{ .vreg = k0, .kind = .use },
            }, .{});
            const n2 = try vf.addVReg(gpa, .gp, 8);
            _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.add2), &.{
                .{ .vreg = n2, .kind = .def, .constraint = .{ .tied = 1 } },
                .{ .vreg = n1, .kind = .use },
                .{ .vreg = k1, .kind = .use },
            }, .{});
            acc = n2;
        }

        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.ret_gp), &.{
            .{ .vreg = acc, .kind = .use, .constraint = .{ .fixed = r0 } },
        }, .{ .flags = .{ .is_terminator = true, .is_ret = true } });

        var alloc = try regalloc.allocate(gpa, &vf);
        defer alloc.deinit(gpa);

        // Count `load_spill` edits across the whole function: with intra-block call splitting,
        // `v_hot` is kept in a caller-saved reg pre-call and post-call -> at most 1 reload after the call!
        var total_loads: usize = 0;
        for (alloc.edits) |ed| {
            if (ed == .load_spill) total_loads += 1;
        }
        try testing.expect(total_loads <= 1);

        // Verify exact VM execution with aggressive call-clobber poisoning!
        // k0=3, k1=5, v_hot=7:
        // pre: acc = 1 + 6*(3+5) + 4*7 = 1 + 48 + 28 = 77
        // call(77, 7) = 77*10 + 7 = 777
        // post: 777 + 4*7 + 4*(3+5) = 777 + 28 + 32 = 837
        const got = try verifyAndRunAllocated(gpa, &vf, &alloc, &.{ 3, 5, 7 }, &.{});
        try testing.expectEqual(@as(u64, 837), got);
    }

    // 2. ARM64 3-addr mock target (6 GPRs: r0..r2 caller-saved, r3..r5 callee-saved):
    //    3 callee-saved values `k0, k1, k2` + 2 calls in the SAME block + `v_hot` used before,
    //    between, and after BOTH calls AND live out to a second block!
    {
        var vf = mach.VFunc.init("ra_v2_intrablock_multi_call_arm64", mock_arm64_target);
        defer vf.deinit(gpa);

        const bb0 = try vf.addBlock(gpa);
        const bb1 = try vf.addBlock(gpa);
        const k0 = try vf.addVReg(gpa, .gp, 8);
        const k1 = try vf.addVReg(gpa, .gp, 8);
        const k2 = try vf.addVReg(gpa, .gp, 8);
        const v_hot = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.entry_args), &.{
            .{ .vreg = k0, .kind = .def, .constraint = .{ .fixed = r0 } },
            .{ .vreg = k1, .kind = .def, .constraint = .{ .fixed = r1 } },
            .{ .vreg = k2, .kind = .def, .constraint = .{ .fixed = r2 } },
        }, .{});
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.add3), &.{
            .{ .vreg = v_hot, .kind = .def },
            .{ .vreg = k0, .kind = .use },
            .{ .vreg = k1, .kind = .use },
        }, .{});

        var acc = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.mov_imm), &.{.{ .vreg = acc, .kind = .def }}, .{ .payload = 0 });

        // Heavy uses of k0, k1, k2 so they take all 3 callee-saved regs (r3, r4, r5).
        for (0..6) |_| {
            const t1 = try vf.addVReg(gpa, .gp, 8);
            const t2 = try vf.addVReg(gpa, .gp, 8);
            const t3 = try vf.addVReg(gpa, .gp, 8);
            _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.add3), &.{ .{ .vreg = t1, .kind = .def }, .{ .vreg = acc, .kind = .use }, .{ .vreg = k0, .kind = .use } }, .{});
            _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.add3), &.{ .{ .vreg = t2, .kind = .def }, .{ .vreg = t1, .kind = .use }, .{ .vreg = k1, .kind = .use } }, .{});
            _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.add3), &.{ .{ .vreg = t3, .kind = .def }, .{ .vreg = t2, .kind = .use }, .{ .vreg = k2, .kind = .use } }, .{});
            acc = t3;
        }
        // Pre-call1 uses of v_hot (3 uses).
        for (0..3) |_| {
            const t = try vf.addVReg(gpa, .gp, 8);
            _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.add3), &.{ .{ .vreg = t, .kind = .def }, .{ .vreg = acc, .kind = .use }, .{ .vreg = v_hot, .kind = .use } }, .{});
            acc = t;
        }

        // Call 1
        const c1 = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.call_fn), &.{
            .{ .vreg = c1, .kind = .def, .constraint = .{ .fixed = r0 } },
            .{ .vreg = acc, .kind = .use, .constraint = .{ .fixed = r0 } },
            .{ .vreg = k0, .kind = .use, .constraint = .{ .fixed = r1 } },
        }, .{
            .flags = .{ .is_call = true },
            .clobbers_gp = mock_arm64_target.gp_caller_saved,
            .clobbers_fp = mock_arm64_target.fp_caller_saved,
        });
        acc = c1;

        // Mid-block uses of v_hot between Call 1 and Call 2 (3 uses).
        for (0..3) |_| {
            const t = try vf.addVReg(gpa, .gp, 8);
            _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.add3), &.{ .{ .vreg = t, .kind = .def }, .{ .vreg = acc, .kind = .use }, .{ .vreg = v_hot, .kind = .use } }, .{});
            acc = t;
        }

        // Call 2
        const c2 = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.call_fn), &.{
            .{ .vreg = c2, .kind = .def, .constraint = .{ .fixed = r0 } },
            .{ .vreg = acc, .kind = .use, .constraint = .{ .fixed = r0 } },
            .{ .vreg = k1, .kind = .use, .constraint = .{ .fixed = r1 } },
        }, .{
            .flags = .{ .is_call = true },
            .clobbers_gp = mock_arm64_target.gp_caller_saved,
            .clobbers_fp = mock_arm64_target.fp_caller_saved,
        });
        acc = c2;

        // Post-call2 uses of v_hot (3 uses) + k0, k1, k2.
        for (0..3) |_| {
            const t = try vf.addVReg(gpa, .gp, 8);
            _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.add3), &.{ .{ .vreg = t, .kind = .def }, .{ .vreg = acc, .kind = .use }, .{ .vreg = v_hot, .kind = .use } }, .{});
            acc = t;
        }
        const t_k = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.madd3), &.{
            .{ .vreg = t_k, .kind = .def },
            .{ .vreg = k0, .kind = .use },
            .{ .vreg = k1, .kind = .use },
            .{ .vreg = k2, .kind = .use },
        }, .{});
        const t_end = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.add3), &.{ .{ .vreg = t_end, .kind = .def }, .{ .vreg = acc, .kind = .use }, .{ .vreg = t_k, .kind = .use } }, .{});

        // Pass `t_end` to bb1 while `v_hot` is ALSO live-through across edge `bb0 -> bb1`!
        const p_sum = try vf.addBlockParam(gpa, bb1, .gp, 8);
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.jmp), &.{}, .{ .flags = .{ .is_terminator = true } });
        try vf.addEdge(gpa, bb0, bb1, &.{t_end});

        const final_res = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb1, @backingInt(MockOp.add3), &.{
            .{ .vreg = final_res, .kind = .def },
            .{ .vreg = p_sum, .kind = .use },
            .{ .vreg = v_hot, .kind = .use },
        }, .{});
        _ = try vf.appendInst(gpa, bb1, @backingInt(MockOp.ret_gp), &.{
            .{ .vreg = final_res, .kind = .use, .constraint = .{ .fixed = r0 } },
        }, .{ .flags = .{ .is_terminator = true, .is_ret = true } });

        var alloc = try regalloc.allocate(gpa, &vf);
        defer alloc.deinit(gpa);

        // With intra-block splitting across both calls, `v_hot` reloads at most once per call (<= 2 reloads)!
        var total_loads: usize = 0;
        for (alloc.edits) |ed| {
            if (ed == .load_spill) total_loads += 1;
        }
        try testing.expect(total_loads <= 2);

        // k0=2, k1=3, k2=4 -> v_hot = 5.
        // 6*(2+3+4) = 54; + 3*5 = 69.
        // c1 = 69*10 + 2 = 692; + 3*5 = 707.
        // c2 = 707*10 + 3 = 7073; + 3*5 = 7088.
        // t_k = 2*3 + 4 = 10 -> t_end = 7098 -> final_res = 7098 + 5 = 7103!
        const got = try verifyAndRunAllocated(gpa, &vf, &alloc, &.{ 2, 3, 4 }, &.{});
        try testing.expectEqual(@as(u64, 7103), got);
    }
}

test "Regalloc v2: bounded eviction rescues hot loop range from outer live-throughs & terminates cleanly" {
    const gpa = testing.allocator;
    const r0 = mach.PhysReg.fromIndex(0);
    const r1 = mach.PhysReg.fromIndex(1);

    // 1. 4 outer values `c0..c3` are heavily used in `bb_loop1` (depth 1, 8 uses each -> weight > 1000)
    //    and `bb_loop3` (depth 1, 8 uses each -> weight > 1000), and merely LIVE-THROUGH `bb_loop2`
    //    (0 uses in `bb_loop2`!). Inside `bb_loop2` (depth 1), a single-block hot loop value `r_hot`
    //    is used 4 times (weight = 512, much higher spill density than `c0..c3`).
    //    With bounded eviction, `r_hot` evicts one of `c0..c3` in `bb_loop2`, giving ZERO spills
    //    inside `bb_loop2`!
    {
        var vf = mach.VFunc.init("ra_v2_eviction_hot_loop", mock_x86_target);
        defer vf.deinit(gpa);

        const bb0 = try vf.addBlock(gpa);
        const bb_loop1 = try vf.addBlock(gpa);
        const bb_mid = try vf.addBlock(gpa);
        const bb_loop2 = try vf.addBlock(gpa);
        const bb_mid2 = try vf.addBlock(gpa);
        const bb_loop3 = try vf.addBlock(gpa);
        const bb_exit = try vf.addBlock(gpa);
        vf.block(bb_loop1).loop_depth = 1;
        vf.block(bb_loop2).loop_depth = 1;
        vf.block(bb_loop3).loop_depth = 1;

        const n = try vf.addVReg(gpa, .gp, 8);
        const seed = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.entry_args), &.{
            .{ .vreg = n, .kind = .def, .constraint = .{ .fixed = r0 } },
            .{ .vreg = seed, .kind = .def, .constraint = .{ .fixed = r1 } },
        }, .{});

        // 4 outer values (matching all 4 allocatable GPRs of mock_x86_target!).
        var cs: [4]mach.VReg = undefined;
        for (0..4) |i| {
            cs[i] = try vf.addVReg(gpa, .gp, 8);
            const k = try vf.addVReg(gpa, .gp, 8);
            _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.mov_imm), &.{.{ .vreg = k, .kind = .def }}, .{ .payload = @intCast(i + 1) });
            _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.add2), &.{
                .{ .vreg = cs[i], .kind = .def, .constraint = .{ .tied = 1 } },
                .{ .vreg = k, .kind = .use },
                .{ .vreg = seed, .kind = .use },
            }, .{});
        }
        const zero = try vf.addVReg(gpa, .gp, 8);
        const one = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.mov_imm), &.{.{ .vreg = zero, .kind = .def }}, .{ .payload = 0 });
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.mov_imm), &.{.{ .vreg = one, .kind = .def }}, .{ .payload = 1 });
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.jmp), &.{}, .{ .flags = .{ .is_terminator = true } });
        try vf.addEdge(gpa, bb0, bb_loop1, &.{ zero, zero });

        // Loop 1: heavily uses all 4 outer values `cs[0..4]` (5 uses each!).
        const idx1 = try vf.addBlockParam(gpa, bb_loop1, .gp, 8);
        const a1 = try vf.addBlockParam(gpa, bb_loop1, .gp, 8);
        var cur1 = a1;
        for (0..5) |_| {
            for (cs) |cv| {
                const nxt = try vf.addVReg(gpa, .gp, 8);
                _ = try vf.appendInst(gpa, bb_loop1, @backingInt(MockOp.add2), &.{
                    .{ .vreg = nxt, .kind = .def, .constraint = .{ .tied = 1 } },
                    .{ .vreg = cur1, .kind = .use },
                    .{ .vreg = cv, .kind = .use },
                }, .{});
                cur1 = nxt;
            }
        }
        const i1_next = try vf.addVReg(gpa, .gp, 8);
        const cnd1 = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb_loop1, @backingInt(MockOp.add2), &.{ .{ .vreg = i1_next, .kind = .def, .constraint = .{ .tied = 1 } }, .{ .vreg = idx1, .kind = .use }, .{ .vreg = one, .kind = .use } }, .{});
        _ = try vf.appendInst(gpa, bb_loop1, @backingInt(MockOp.cmp_lt), &.{ .{ .vreg = cnd1, .kind = .def }, .{ .vreg = i1_next, .kind = .use }, .{ .vreg = n, .kind = .use } }, .{});
        _ = try vf.appendInst(gpa, bb_loop1, @backingInt(MockOp.br_if), &.{.{ .vreg = cnd1, .kind = .use }}, .{ .flags = .{ .is_terminator = true } });
        try vf.addEdge(gpa, bb_loop1, bb_loop1, &.{ i1_next, cur1 });
        try vf.addEdge(gpa, bb_loop1, bb_mid, &.{cur1});

        // Mid block bridging loop1 -> loop2.
        const mid_acc = try vf.addBlockParam(gpa, bb_mid, .gp, 8);
        _ = try vf.appendInst(gpa, bb_mid, @backingInt(MockOp.jmp), &.{}, .{ .flags = .{ .is_terminator = true } });
        try vf.addEdge(gpa, bb_mid, bb_loop2, &.{ zero, mid_acc });

        // Loop 2: DOES NOT USE `cs[0..4]` AT ALL (all 4 are 0-weight live-throughs here!).
        // Uses `idx2`, `a2`, `r_hot` (4 uses), `one`, `n`!
        const idx2 = try vf.addBlockParam(gpa, bb_loop2, .gp, 8);
        const a2 = try vf.addBlockParam(gpa, bb_loop2, .gp, 8);
        const r_hot = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb_loop2, @backingInt(MockOp.add2), &.{
            .{ .vreg = r_hot, .kind = .def, .constraint = .{ .tied = 1 } },
            .{ .vreg = idx2, .kind = .use },
            .{ .vreg = one, .kind = .use },
        }, .{});
        var cur2 = a2;
        for (0..4) |_| {
            const nxt = try vf.addVReg(gpa, .gp, 8);
            _ = try vf.appendInst(gpa, bb_loop2, @backingInt(MockOp.add2), &.{
                .{ .vreg = nxt, .kind = .def, .constraint = .{ .tied = 1 } },
                .{ .vreg = cur2, .kind = .use },
                .{ .vreg = r_hot, .kind = .use },
            }, .{});
            cur2 = nxt;
        }
        const cnd2 = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb_loop2, @backingInt(MockOp.cmp_lt), &.{ .{ .vreg = cnd2, .kind = .def }, .{ .vreg = r_hot, .kind = .use }, .{ .vreg = n, .kind = .use } }, .{});
        _ = try vf.appendInst(gpa, bb_loop2, @backingInt(MockOp.br_if), &.{.{ .vreg = cnd2, .kind = .use }}, .{ .flags = .{ .is_terminator = true } });
        try vf.addEdge(gpa, bb_loop2, bb_loop2, &.{ r_hot, cur2 });
        try vf.addEdge(gpa, bb_loop2, bb_mid2, &.{cur2});

        // Mid2 block bridging loop2 -> loop3.
        const mid2_acc = try vf.addBlockParam(gpa, bb_mid2, .gp, 8);
        _ = try vf.appendInst(gpa, bb_mid2, @backingInt(MockOp.jmp), &.{}, .{ .flags = .{ .is_terminator = true } });
        try vf.addEdge(gpa, bb_mid2, bb_loop3, &.{ zero, mid2_acc });

        // Loop 3: heavily uses all 4 outer values `cs[0..4]` again (5 uses each!).
        const idx3 = try vf.addBlockParam(gpa, bb_loop3, .gp, 8);
        const a3 = try vf.addBlockParam(gpa, bb_loop3, .gp, 8);
        var cur3 = a3;
        for (0..5) |_| {
            for (cs) |cv| {
                const nxt = try vf.addVReg(gpa, .gp, 8);
                _ = try vf.appendInst(gpa, bb_loop3, @backingInt(MockOp.add2), &.{
                    .{ .vreg = nxt, .kind = .def, .constraint = .{ .tied = 1 } },
                    .{ .vreg = cur3, .kind = .use },
                    .{ .vreg = cv, .kind = .use },
                }, .{});
                cur3 = nxt;
            }
        }
        const i3_next = try vf.addVReg(gpa, .gp, 8);
        const cnd3 = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb_loop3, @backingInt(MockOp.add2), &.{ .{ .vreg = i3_next, .kind = .def, .constraint = .{ .tied = 1 } }, .{ .vreg = idx3, .kind = .use }, .{ .vreg = one, .kind = .use } }, .{});
        _ = try vf.appendInst(gpa, bb_loop3, @backingInt(MockOp.cmp_lt), &.{ .{ .vreg = cnd3, .kind = .def }, .{ .vreg = i3_next, .kind = .use }, .{ .vreg = n, .kind = .use } }, .{});
        _ = try vf.appendInst(gpa, bb_loop3, @backingInt(MockOp.br_if), &.{.{ .vreg = cnd3, .kind = .use }}, .{ .flags = .{ .is_terminator = true } });
        try vf.addEdge(gpa, bb_loop3, bb_loop3, &.{ i3_next, cur3 });
        try vf.addEdge(gpa, bb_loop3, bb_exit, &.{cur3});

        const out = try vf.addBlockParam(gpa, bb_exit, .gp, 8);
        _ = try vf.appendInst(gpa, bb_exit, @backingInt(MockOp.ret_gp), &.{
            .{ .vreg = out, .kind = .use, .constraint = .{ .fixed = r0 } },
        }, .{ .flags = .{ .is_terminator = true, .is_ret = true } });

        var alloc = try regalloc.allocate(gpa, &vf);
        defer alloc.deinit(gpa);

        // Count `load_spill`/`store_spill` edits inside `bb_loop2`!
        // With bounded eviction, `r_hot`, `a2`, `cur2`, `i2` evict the 0-weight outer live-throughs
        // `cs[0..4]` out of `bb_loop2`, so `bb_loop2` has at most 2 spill ops (vs 6+ without eviction!).
        var loop2_spills: usize = 0;
        for (vf.blockConst(bb_loop2).insts.items) |iid| {
            for (alloc.beforeInstEdits(iid)) |ed| {
                if (ed == .load_spill or ed == .store_spill) loop2_spills += 1;
            }
            for (alloc.afterInstEdits(iid)) |ed| {
                if (ed == .load_spill or ed == .store_spill) loop2_spills += 1;
            }
        }
        try testing.expect(loop2_spills <= 2);

        // n=3, seed=10 -> cs = {11, 12, 13, 14}, sum(cs)=50.
        // Loop1: 3 * 5 * 50 = 750.
        // Loop2: i=0->r_hot=1 (+4), i=1->r_hot=2 (+8), i=2->r_hot=3 (+12) -> +24 -> 774.
        // Loop3: 3 * 5 * 50 = 750 -> total = 1524!
        const got = try verifyAndRunAllocated(gpa, &vf, &alloc, &.{ 3, 10 }, &.{});
        try testing.expectEqual(@as(u64, 1524), got);
    }

    // 2. Adversarial eviction-cycle / tight-pressure test: 10 heavily overlapping ranges across
    //    nested loops and calls on 4-GPR mock_x86_target -> must terminate cleanly and compute exact result!
    {
        var vf = mach.VFunc.init("ra_v2_adversarial_eviction_stress", mock_x86_target);
        defer vf.deinit(gpa);

        const bb0 = try vf.addBlock(gpa);
        const bb_outer = try vf.addBlock(gpa);
        const bb_inner = try vf.addBlock(gpa);
        const bb_latch = try vf.addBlock(gpa);
        const bb_exit = try vf.addBlock(gpa);
        vf.block(bb_outer).loop_depth = 1;
        vf.block(bb_inner).loop_depth = 2;
        vf.block(bb_latch).loop_depth = 1;

        const n = try vf.addVReg(gpa, .gp, 8);
        const base = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.entry_args), &.{
            .{ .vreg = n, .kind = .def, .constraint = .{ .fixed = r0 } },
            .{ .vreg = base, .kind = .def, .constraint = .{ .fixed = r1 } },
        }, .{});
        const zero = try vf.addVReg(gpa, .gp, 8);
        const one = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.mov_imm), &.{.{ .vreg = zero, .kind = .def }}, .{ .payload = 0 });
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.mov_imm), &.{.{ .vreg = one, .kind = .def }}, .{ .payload = 1 });

        var vals: [6]mach.VReg = undefined;
        for (0..6) |i| {
            vals[i] = try vf.addVReg(gpa, .gp, 8);
            _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.mov_imm), &.{.{ .vreg = vals[i], .kind = .def }}, .{ .payload = @intCast(i + 1) });
        }
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.jmp), &.{}, .{ .flags = .{ .is_terminator = true } });
        try vf.addEdge(gpa, bb0, bb_outer, &.{ zero, base });

        const oi = try vf.addBlockParam(gpa, bb_outer, .gp, 8);
        const oacc = try vf.addBlockParam(gpa, bb_outer, .gp, 8);
        // Outer loop uses vals[0..3]
        var oa = oacc;
        for (0..3) |i| {
            const t = try vf.addVReg(gpa, .gp, 8);
            _ = try vf.appendInst(gpa, bb_outer, @backingInt(MockOp.add2), &.{ .{ .vreg = t, .kind = .def, .constraint = .{ .tied = 1 } }, .{ .vreg = oa, .kind = .use }, .{ .vreg = vals[i], .kind = .use } }, .{});
            oa = t;
        }
        _ = try vf.appendInst(gpa, bb_outer, @backingInt(MockOp.jmp), &.{}, .{ .flags = .{ .is_terminator = true } });
        try vf.addEdge(gpa, bb_outer, bb_inner, &.{ zero, oa });

        // Inner loop (depth 2): uses vals[3..6] + tied chain!
        const ii = try vf.addBlockParam(gpa, bb_inner, .gp, 8);
        const iacc = try vf.addBlockParam(gpa, bb_inner, .gp, 8);
        var ia = iacc;
        for (3..6) |i| {
            const t = try vf.addVReg(gpa, .gp, 8);
            _ = try vf.appendInst(gpa, bb_inner, @backingInt(MockOp.add2), &.{ .{ .vreg = t, .kind = .def, .constraint = .{ .tied = 1 } }, .{ .vreg = ia, .kind = .use }, .{ .vreg = vals[i], .kind = .use } }, .{});
            ia = t;
        }
        const ii_next = try vf.addVReg(gpa, .gp, 8);
        const icnd = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb_inner, @backingInt(MockOp.add2), &.{ .{ .vreg = ii_next, .kind = .def, .constraint = .{ .tied = 1 } }, .{ .vreg = ii, .kind = .use }, .{ .vreg = one, .kind = .use } }, .{});
        _ = try vf.appendInst(gpa, bb_inner, @backingInt(MockOp.cmp_lt), &.{ .{ .vreg = icnd, .kind = .def }, .{ .vreg = ii_next, .kind = .use }, .{ .vreg = n, .kind = .use } }, .{});
        _ = try vf.appendInst(gpa, bb_inner, @backingInt(MockOp.br_if), &.{.{ .vreg = icnd, .kind = .use }}, .{ .flags = .{ .is_terminator = true } });
        try vf.addEdge(gpa, bb_inner, bb_inner, &.{ ii_next, ia });
        try vf.addEdge(gpa, bb_inner, bb_latch, &.{ia});

        const lacc = try vf.addBlockParam(gpa, bb_latch, .gp, 8);
        const oi_next = try vf.addVReg(gpa, .gp, 8);
        const ocnd = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb_latch, @backingInt(MockOp.add2), &.{ .{ .vreg = oi_next, .kind = .def, .constraint = .{ .tied = 1 } }, .{ .vreg = oi, .kind = .use }, .{ .vreg = one, .kind = .use } }, .{});
        _ = try vf.appendInst(gpa, bb_latch, @backingInt(MockOp.cmp_lt), &.{ .{ .vreg = ocnd, .kind = .def }, .{ .vreg = oi_next, .kind = .use }, .{ .vreg = n, .kind = .use } }, .{});
        _ = try vf.appendInst(gpa, bb_latch, @backingInt(MockOp.br_if), &.{.{ .vreg = ocnd, .kind = .use }}, .{ .flags = .{ .is_terminator = true } });
        try vf.addEdge(gpa, bb_latch, bb_outer, &.{ oi_next, lacc });
        try vf.addEdge(gpa, bb_latch, bb_exit, &.{lacc});

        const out = try vf.addBlockParam(gpa, bb_exit, .gp, 8);
        _ = try vf.appendInst(gpa, bb_exit, @backingInt(MockOp.ret_gp), &.{
            .{ .vreg = out, .kind = .use, .constraint = .{ .fixed = r0 } },
        }, .{ .flags = .{ .is_terminator = true, .is_ret = true } });

        var alloc = try regalloc.allocate(gpa, &vf);
        defer alloc.deinit(gpa);

        // n=4, base=100: each outer iter adds (1+2+3)=6 + 4*(4+5+6)=60 = 66 -> 100 + 4*66 = 364!
        const got = try verifyAndRunAllocated(gpa, &vf, &alloc, &.{ 4, 100 }, &.{});
        try testing.expectEqual(@as(u64, 364), got);
    }
}
