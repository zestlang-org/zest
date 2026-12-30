//! Wide-integer (i96/i128/i256), odd-width, soft-float, packed-struct, and Phase 10-68 lowering/IR tests.

const std = @import("std");
const testing = std.testing;

const cfg_mod = @import("../cfg.zig");
const ir = @import("../ir.zig");
const verify_mod = @import("../verify.zig");
const simplify_cfg = @import("../simplify_cfg.zig");
const gvn = @import("../gvn.zig");
const licm = @import("../licm.zig");
const mach = @import("../mach.zig");
const regalloc = @import("../regalloc.zig");
const func_cache = @import("../func_cache.zig");
const eval_mod = @import("../eval.zig");
const a64_target = @import("../arch/aarch64/target.zig");
const a64_isel = @import("../arch/aarch64/isel.zig");
const helpers = @import("helpers.zig");

const Func = ir.Func;
const Cfg = cfg_mod.Cfg;
const TargetConfig = ir.TargetConfig;
const MemFlags = ir.MemFlags;
const EvalResult = helpers.EvalResult;
const evalSsaFunc = helpers.evalSsaFunc;
const defaultTestCacheConfig = helpers.defaultTestCacheConfig;

test "aarch64: f16/f128 v128 bit-unpack and repack via vextract/vsplat/vinsert" {
    const gpa = testing.allocator;
    const t64: TargetConfig = .{ .ptr_bits = 64 };

    // f16: v128 -> vextract(.i16, 0) -> bit_xor sign bit -> vsplat(.i16) -> v128
    {
        var f = Func.init("a64_f16_neg_bits", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .v128);
        const bb = try f.addBlock(gpa);
        const vp = try f.addBlockParam(gpa, bb, .v128);
        const bits = try f.appendInst(gpa, bb, .vextract, .i16, .{
            .vextract = .{ .a = vp, .elem = .i16, .lane = 0 },
        });
        const sign_mask = try f.addIconst(gpa, bb, .i16, 0x8000);
        const flipped = try f.appendInst(gpa, bb, .bit_xor, .i16, .{
            .bin = .{ .a = bits, .b = sign_mask },
        });
        const packed_v = try f.appendInst(gpa, bb, .vsplat, .v128, .{
            .vsplat = .{ .a = flipped, .elem = .i16 },
        });
        _ = try f.addRet(gpa, bb, &.{packed_v});
        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var ir_mir = try a64_isel.select(gpa, &f, &cfg, .{});
        defer ir_mir.deinit(gpa);
        try testing.expect(ir_mir.vfunc.insts.items.len > 0);
        var alloc = try regalloc.allocate(gpa, &ir_mir.vfunc);
        defer alloc.deinit(gpa);
        try testing.expectEqual(@as(usize, 0), alloc.spill_slots.len);
    }

    // f128: v128 -> vextract(.i64, 0/1) -> bit_xor sign bit in hi -> vsplat(.i64) + vinsert(.i64, 1) -> v128
    {
        var f = Func.init("a64_f128_neg_bits", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .v128);
        const bb = try f.addBlock(gpa);
        const vp = try f.addBlockParam(gpa, bb, .v128);
        const lo = try f.appendInst(gpa, bb, .vextract, .i64, .{
            .vextract = .{ .a = vp, .elem = .i64, .lane = 0 },
        });
        const hi = try f.appendInst(gpa, bb, .vextract, .i64, .{
            .vextract = .{ .a = vp, .elem = .i64, .lane = 1 },
        });
        const sign_mask = try f.addIconst(gpa, bb, .i64, 0x8000_0000_0000_0000);
        const hi_flip = try f.appendInst(gpa, bb, .bit_xor, .i64, .{
            .bin = .{ .a = hi, .b = sign_mask },
        });
        const v0 = try f.appendInst(gpa, bb, .vsplat, .v128, .{
            .vsplat = .{ .a = lo, .elem = .i64 },
        });
        const packed_v = try f.appendInst(gpa, bb, .vinsert, .v128, .{
            .vinsert = .{ .vec = v0, .val = hi_flip, .elem = .i64, .lane = 1 },
        });
        _ = try f.addRet(gpa, bb, &.{packed_v});
        try verify_mod.verify(gpa, &f);

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var ir_mir = try a64_isel.select(gpa, &f, &cfg, .{});
        defer ir_mir.deinit(gpa);
        try testing.expect(ir_mir.vfunc.insts.items.len > 0);
        var alloc = try regalloc.allocate(gpa, &ir_mir.vfunc);
        defer alloc.deinit(gpa);
        try testing.expectEqual(@as(usize, 0), alloc.spill_slots.len);
    }

    // f80: 10-byte store (u64 lo + trunc u16 hi) + load (u64 lo + zext u16 hi) preserves low 80 bits.
    {
        var f = Func.init("a64_f80_roundtrip_hi", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb = try f.addBlock(gpa);
        const lo = try f.addBlockParam(gpa, bb, .i64);
        const hi = try f.addBlockParam(gpa, bb, .i64);
        const slot = try f.addSlot(gpa, .{ .size = 16, .alignment = 16 });
        const ptr = try f.appendInst(gpa, bb, .stack_addr, .ptr, .{ .slot_off = .{ .slot = slot, .off = 0 } });
        _ = try f.appendInst(gpa, bb, .store, .void, .{
            .store = .{ .ptr = ptr, .val = lo, .off = 0, .flags = .{ .align_log2 = 4 } },
        });
        const hi16 = try f.appendInst(gpa, bb, .trunc, .i16, .{ .un = .{ .a = hi } });
        _ = try f.appendInst(gpa, bb, .store, .void, .{
            .store = .{ .ptr = ptr, .val = hi16, .off = 8, .flags = .{ .align_log2 = 3 } },
        });
        const ld_hi16 = try f.appendInst(gpa, bb, .load, .i16, .{
            .load = .{ .ptr = ptr, .off = 8, .flags = .{ .align_log2 = 3 } },
        });
        const ld_hi = try f.appendInst(gpa, bb, .zext, .i64, .{ .un = .{ .a = ld_hi16 } });
        _ = try f.addRet(gpa, bb, &.{ld_hi});
        try verify_mod.verify(gpa, &f);

        const got = eval_mod.evalSsaFunc(&f, &.{ 0x1122_3344_5566_7788, 0xDEAD_BEEF_CAFE_3FFF });
        try testing.expect(eval_mod.EvalResult.eql(.{ .ok = 0x3FFF }, got));
    }
}

test "aarch64: f16/f128 v128 call return unpacking and ret packing" {
    const gpa = testing.allocator;
    const t64: TargetConfig = .{ .ptr_bits = 64 };

    // Call returning f16 in v0 (.v128) -> vextract(.i16, 0) -> vsplat(.i16) -> ret v0 (.v128)
    {
        var f = Func.init("a64_f16_call_ret", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .v128);
        const bb = try f.addBlock(gpa);
        const vp = try f.addBlockParam(gpa, bb, .v128);
        const call_id = try f.addCall(gpa, bb, .v128, .nav, 42, 0, &.{vp});
        const h0 = try f.appendInst(gpa, bb, .vextract, .i16, .{
            .vextract = .{ .a = call_id, .elem = .i16, .lane = 0 },
        });
        const packed_v = try f.appendInst(gpa, bb, .vsplat, .v128, .{
            .vsplat = .{ .a = h0, .elem = .i16 },
        });
        _ = try f.addRet(gpa, bb, &.{packed_v});
        try verify_mod.verify(gpa, &f);

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var ir_mir = try a64_isel.select(gpa, &f, &cfg, .{});
        defer ir_mir.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &ir_mir.vfunc);
        defer alloc.deinit(gpa);
        try testing.expectEqual(@as(usize, 0), alloc.spill_slots.len);
    }

    // Call returning f128 in v0 (.v128) -> vextract(.i64, 0/1) -> vsplat(.i64) + vinsert(.i64, 1) -> ret v0 (.v128)
    {
        var f = Func.init("a64_f128_call_ret", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .v128);
        const bb = try f.addBlock(gpa);
        const vp = try f.addBlockParam(gpa, bb, .v128);
        const call_id = try f.addCall(gpa, bb, .v128, .nav, 43, 0, &.{vp});
        const lo = try f.appendInst(gpa, bb, .vextract, .i64, .{
            .vextract = .{ .a = call_id, .elem = .i64, .lane = 0 },
        });
        const hi = try f.appendInst(gpa, bb, .vextract, .i64, .{
            .vextract = .{ .a = call_id, .elem = .i64, .lane = 1 },
        });
        const v0 = try f.appendInst(gpa, bb, .vsplat, .v128, .{
            .vsplat = .{ .a = lo, .elem = .i64 },
        });
        const packed_v = try f.appendInst(gpa, bb, .vinsert, .v128, .{
            .vinsert = .{ .vec = v0, .val = hi, .elem = .i64, .lane = 1 },
        });
        _ = try f.addRet(gpa, bb, &.{packed_v});
        try verify_mod.verify(gpa, &f);

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var ir_mir = try a64_isel.select(gpa, &f, &cfg, .{});
        defer ir_mir.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &ir_mir.vfunc);
        defer alloc.deinit(gpa);
        try testing.expectEqual(@as(usize, 0), alloc.spill_slots.len);
    }

    // f80 return in x0:x1 (.gp_pair): lo + hi masked to low 16 bits so upper 48 bits cannot leak.
    {
        var f = Func.init("a64_f80_call_ret", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        try f.addRetType(gpa, .i64);
        const bb = try f.addBlock(gpa);
        const lo = try f.addBlockParam(gpa, bb, .i64);
        const hi = try f.addBlockParam(gpa, bb, .i64);
        const call_id = try f.addCall(gpa, bb, .i64, .nav, 44, 0, &.{ lo, hi });
        const raw_hi_ret = try f.appendInst(gpa, bb, .call_ret2, .i64, .{ .un = .{ .a = call_id } });
        const mask = try f.addIconst(gpa, bb, .i64, 0xFFFF);
        const hi_ret = try f.appendInst(gpa, bb, .bit_and, .i64, .{ .bin = .{ .a = raw_hi_ret, .b = mask } });
        _ = try f.addRet(gpa, bb, &.{ call_id, hi_ret });
        try verify_mod.verify(gpa, &f);

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var ir_mir = try a64_isel.select(gpa, &f, &cfg, .{});
        defer ir_mir.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &ir_mir.vfunc);
        defer alloc.deinit(gpa);
        try testing.expectEqual(@as(usize, 0), alloc.spill_slots.len);
    }

    // Verify masking semantics directly: upper 48 bits of f80 return exponent word are zeroed.
    {
        var f = Func.init("a64_f80_ret_hi_mask", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb = try f.addBlock(gpa);
        const hi = try f.addBlockParam(gpa, bb, .i64);
        const mask = try f.addIconst(gpa, bb, .i64, 0xFFFF);
        const hi_masked = try f.appendInst(gpa, bb, .bit_and, .i64, .{ .bin = .{ .a = hi, .b = mask } });
        _ = try f.addRet(gpa, bb, &.{hi_masked});
        try verify_mod.verify(gpa, &f);

        const got = eval_mod.evalSsaFunc(&f, &.{0xDEAD_BEEF_CAFE_BFFF});
        try testing.expect(eval_mod.EvalResult.eql(.{ .ok = 0xBFFF }, got));
    }
}

test "aarch64 i96/u96 canonicalization and safe add/sub overflow" {
    const gpa = testing.allocator;
    const t64: TargetConfig = .{ .ptr_bits = 64 };

    // Signed i96 hi canonicalization (trunc i32 + sext i64) matches 32-bit sign extension.
    {
        var f = Func.init("a64_i96_canon_hi", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb = try f.addBlock(gpa);
        const hi = try f.addBlockParam(gpa, bb, .i64);
        const h32 = try f.appendInst(gpa, bb, .trunc, .i32, .{ .un = .{ .a = hi } });
        const canon = try f.appendInst(gpa, bb, .sext, .i64, .{ .un = .{ .a = h32 } });
        _ = try f.addRet(gpa, bb, &.{canon});
        try verify_mod.verify(gpa, &f);

        try testing.expect(eval_mod.EvalResult.eql(.{ .ok = @bitCast(@as(i64, -1)) }, eval_mod.evalSsaFunc(&f, &.{0x0000_0000_FFFF_FFFF})));
        try testing.expect(eval_mod.EvalResult.eql(.{ .ok = 0x7FFF_FFFF }, eval_mod.evalSsaFunc(&f, &.{0xDEAD_BEEF_7FFF_FFFF})));

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var ir_mir = try a64_isel.select(gpa, &f, &cfg, .{});
        defer ir_mir.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &ir_mir.vfunc);
        defer alloc.deinit(gpa);
        try testing.expectEqual(@as(usize, 0), alloc.spill_slots.len);
    }

    // Unsigned u96 hi canonicalization (trunc i32 + zext i64) zeroes upper 32 bits.
    {
        var f = Func.init("a64_u96_canon_hi", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb = try f.addBlock(gpa);
        const hi = try f.addBlockParam(gpa, bb, .i64);
        const h32 = try f.appendInst(gpa, bb, .trunc, .i32, .{ .un = .{ .a = hi } });
        const canon = try f.appendInst(gpa, bb, .zext, .i64, .{ .un = .{ .a = h32 } });
        _ = try f.addRet(gpa, bb, &.{canon});
        try verify_mod.verify(gpa, &f);

        try testing.expect(eval_mod.EvalResult.eql(.{ .ok = 0xFFFF_FFFF }, eval_mod.evalSsaFunc(&f, &.{0xFFFF_FFFF_FFFF_FFFF})));
        try testing.expect(eval_mod.EvalResult.eql(.{ .ok = 0x1234_5678 }, eval_mod.evalSsaFunc(&f, &.{0xABCD_EF01_1234_5678})));
    }

    // Signed i96 add_safe overflow check: raw_hi != sext32(raw_hi) traps on overflow.
    {
        var f = Func.init("a64_i96_add_safe", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        try f.addRetType(gpa, .i64);
        const bb = try f.addBlock(gpa);
        const a_lo = try f.addBlockParam(gpa, bb, .i64);
        const a_hi = try f.addBlockParam(gpa, bb, .i64);
        const b_lo = try f.addBlockParam(gpa, bb, .i64);
        const b_hi = try f.addBlockParam(gpa, bb, .i64);
        const lo = try f.appendInst(gpa, bb, .add, .i64, .{ .bin = .{ .a = a_lo, .b = b_lo } });
        const c1 = try f.appendInst(gpa, bb, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = lo, .b = a_lo } });
        const carry = try f.appendInst(gpa, bb, .zext, .i64, .{ .un = .{ .a = c1 } });
        const hi0 = try f.appendInst(gpa, bb, .add, .i64, .{ .bin = .{ .a = a_hi, .b = b_hi } });
        const raw_hi = try f.appendInst(gpa, bb, .add, .i64, .{ .bin = .{ .a = hi0, .b = carry } });
        const h32 = try f.appendInst(gpa, bb, .trunc, .i32, .{ .un = .{ .a = raw_hi } });
        const canon_hi = try f.appendInst(gpa, bb, .sext, .i64, .{ .un = .{ .a = h32 } });
        const ovf = try f.appendInst(gpa, bb, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = raw_hi, .b = canon_hi } });
        const trap_bb = try f.addBlock(gpa);
        const ok_bb = try f.addBlock(gpa);
        _ = try f.addBrIf(gpa, bb, ovf, trap_bb, &.{}, ok_bb, &.{});
        _ = try f.appendInst(gpa, trap_bb, .trap, .void, .{ .none = {} });
        _ = try f.addRet(gpa, ok_bb, &.{ lo, canon_hi });
        try verify_mod.verify(gpa, &f);

        // No overflow: (MAX_U64, 0) + (1, 0) = (0, 1)
        const ok_res = eval_mod.evalSsaFunc(&f, &.{ 0xFFFF_FFFF_FFFF_FFFF, 0, 1, 0 });
        try testing.expect(eval_mod.EvalResult.eql(.{ .ok = 0 }, ok_res));
        // Overflow: (0, 0x7FFF_FFFF) + (0, 1) traps!
        const ovf_res = eval_mod.evalSsaFunc(&f, &.{ 0, 0x7FFF_FFFF, 0, 1 });
        try testing.expect(ovf_res == .trapped);

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var ir_mir = try a64_isel.select(gpa, &f, &cfg, .{});
        defer ir_mir.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &ir_mir.vfunc);
        defer alloc.deinit(gpa);
        try testing.expectEqual(@as(usize, 0), alloc.spill_slots.len);
    }

    // Signed i96 sub_safe overflow check: raw_hi != sext32(raw_hi) traps on underflow.
    {
        var f = Func.init("a64_i96_sub_safe", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        try f.addRetType(gpa, .i64);
        const bb = try f.addBlock(gpa);
        const a_lo = try f.addBlockParam(gpa, bb, .i64);
        const a_hi = try f.addBlockParam(gpa, bb, .i64);
        const b_lo = try f.addBlockParam(gpa, bb, .i64);
        const b_hi = try f.addBlockParam(gpa, bb, .i64);
        const b1 = try f.appendInst(gpa, bb, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = a_lo, .b = b_lo } });
        const borrow = try f.appendInst(gpa, bb, .zext, .i64, .{ .un = .{ .a = b1 } });
        const lo = try f.appendInst(gpa, bb, .sub, .i64, .{ .bin = .{ .a = a_lo, .b = b_lo } });
        const hi0 = try f.appendInst(gpa, bb, .sub, .i64, .{ .bin = .{ .a = a_hi, .b = b_hi } });
        const raw_hi = try f.appendInst(gpa, bb, .sub, .i64, .{ .bin = .{ .a = hi0, .b = borrow } });
        const h32 = try f.appendInst(gpa, bb, .trunc, .i32, .{ .un = .{ .a = raw_hi } });
        const canon_hi = try f.appendInst(gpa, bb, .sext, .i64, .{ .un = .{ .a = h32 } });
        const ovf = try f.appendInst(gpa, bb, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = raw_hi, .b = canon_hi } });
        const trap_bb = try f.addBlock(gpa);
        const ok_bb = try f.addBlock(gpa);
        _ = try f.addBrIf(gpa, bb, ovf, trap_bb, &.{}, ok_bb, &.{});
        _ = try f.appendInst(gpa, trap_bb, .trap, .void, .{ .none = {} });
        _ = try f.addRet(gpa, ok_bb, &.{ lo, canon_hi });
        try verify_mod.verify(gpa, &f);

        // No underflow: (0, 0) - (1, 0) = (MAX_U64, -1)
        const ok_res = eval_mod.evalSsaFunc(&f, &.{ 0, 0, 1, 0 });
        try testing.expect(eval_mod.EvalResult.eql(.{ .ok = 0xFFFF_FFFF_FFFF_FFFF }, ok_res));
        // Underflow: (0, -0x8000_0000) - (1, 0) traps!
        const min_hi: u64 = @bitCast(@as(i64, -0x8000_0000));
        const ovf_res = eval_mod.evalSsaFunc(&f, &.{ 0, min_hi, 1, 0 });
        try testing.expect(ovf_res == .trapped);
    }

    // u96 `.not` canonicalization: ~0 keeps hi == 0xFFFF_FFFF so subsequent add_safe + 0 does not trap.
    {
        var f = Func.init("a64_u96_not_add_safe", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb = try f.addBlock(gpa);
        const a_hi = try f.addBlockParam(gpa, bb, .i64);
        const raw_not = try f.appendInst(gpa, bb, .bit_not, .i64, .{ .un = .{ .a = a_hi } });
        const h32 = try f.appendInst(gpa, bb, .trunc, .i32, .{ .un = .{ .a = raw_not } });
        const canon_hi = try f.appendInst(gpa, bb, .zext, .i64, .{ .un = .{ .a = h32 } });
        const zero = try f.addIconst(gpa, bb, .i64, 0);
        const sum_hi = try f.appendInst(gpa, bb, .add, .i64, .{ .bin = .{ .a = canon_hi, .b = zero } });
        const sum_h32 = try f.appendInst(gpa, bb, .trunc, .i32, .{ .un = .{ .a = sum_hi } });
        const sum_canon = try f.appendInst(gpa, bb, .zext, .i64, .{ .un = .{ .a = sum_h32 } });
        const ovf = try f.appendInst(gpa, bb, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = sum_hi, .b = sum_canon } });
        const trap_bb = try f.addBlock(gpa);
        const ok_bb = try f.addBlock(gpa);
        _ = try f.addBrIf(gpa, bb, ovf, trap_bb, &.{}, ok_bb, &.{});
        _ = try f.appendInst(gpa, trap_bb, .trap, .void, .{ .none = {} });
        _ = try f.addRet(gpa, ok_bb, &.{sum_canon});
        try verify_mod.verify(gpa, &f);

        try testing.expect(eval_mod.EvalResult.eql(.{ .ok = 0xFFFF_FFFF }, eval_mod.evalSsaFunc(&f, &.{0})));
    }

    // Unsigned u96 add_safe overflow and sub_safe underflow.
    {
        var f = Func.init("a64_u96_add_safe", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb = try f.addBlock(gpa);
        const a_lo = try f.addBlockParam(gpa, bb, .i64);
        const a_hi = try f.addBlockParam(gpa, bb, .i64);
        const b_lo = try f.addBlockParam(gpa, bb, .i64);
        const b_hi = try f.addBlockParam(gpa, bb, .i64);
        const lo = try f.appendInst(gpa, bb, .add, .i64, .{ .bin = .{ .a = a_lo, .b = b_lo } });
        const c1 = try f.appendInst(gpa, bb, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = lo, .b = a_lo } });
        const carry = try f.appendInst(gpa, bb, .zext, .i64, .{ .un = .{ .a = c1 } });
        const hi0 = try f.appendInst(gpa, bb, .add, .i64, .{ .bin = .{ .a = a_hi, .b = b_hi } });
        const raw_hi = try f.appendInst(gpa, bb, .add, .i64, .{ .bin = .{ .a = hi0, .b = carry } });
        const h32 = try f.appendInst(gpa, bb, .trunc, .i32, .{ .un = .{ .a = raw_hi } });
        const canon_hi = try f.appendInst(gpa, bb, .zext, .i64, .{ .un = .{ .a = h32 } });
        const ovf = try f.appendInst(gpa, bb, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = raw_hi, .b = canon_hi } });
        const trap_bb = try f.addBlock(gpa);
        const ok_bb = try f.addBlock(gpa);
        _ = try f.addBrIf(gpa, bb, ovf, trap_bb, &.{}, ok_bb, &.{});
        _ = try f.appendInst(gpa, trap_bb, .trap, .void, .{ .none = {} });
        _ = try f.addRet(gpa, ok_bb, &.{canon_hi});
        try verify_mod.verify(gpa, &f);

        try testing.expect(eval_mod.EvalResult.eql(.{ .ok = 0xFFFF_FFFF }, eval_mod.evalSsaFunc(&f, &.{ 0xFFFF_FFFF_FFFF_FFFE, 0xFFFF_FFFF, 1, 0 })));
        try testing.expect(eval_mod.evalSsaFunc(&f, &.{ 0xFFFF_FFFF_FFFF_FFFF, 0xFFFF_FFFF, 1, 0 }) == .trapped);
        try testing.expect(eval_mod.evalSsaFunc(&f, &.{ 0, 0xFFFF_FFFF, 0, 1 }) == .trapped);
    }
    {
        var f = Func.init("a64_u96_sub_safe", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb = try f.addBlock(gpa);
        const a_lo = try f.addBlockParam(gpa, bb, .i64);
        const a_hi = try f.addBlockParam(gpa, bb, .i64);
        const b_lo = try f.addBlockParam(gpa, bb, .i64);
        const b_hi = try f.addBlockParam(gpa, bb, .i64);
        const b1 = try f.appendInst(gpa, bb, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = a_lo, .b = b_lo } });
        const borrow = try f.appendInst(gpa, bb, .zext, .i64, .{ .un = .{ .a = b1 } });
        const hi0 = try f.appendInst(gpa, bb, .sub, .i64, .{ .bin = .{ .a = a_hi, .b = b_hi } });
        const raw_hi = try f.appendInst(gpa, bb, .sub, .i64, .{ .bin = .{ .a = hi0, .b = borrow } });
        const h32 = try f.appendInst(gpa, bb, .trunc, .i32, .{ .un = .{ .a = raw_hi } });
        const canon_hi = try f.appendInst(gpa, bb, .zext, .i64, .{ .un = .{ .a = h32 } });
        const ovf = try f.appendInst(gpa, bb, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = raw_hi, .b = canon_hi } });
        const trap_bb = try f.addBlock(gpa);
        const ok_bb = try f.addBlock(gpa);
        _ = try f.addBrIf(gpa, bb, ovf, trap_bb, &.{}, ok_bb, &.{});
        _ = try f.appendInst(gpa, trap_bb, .trap, .void, .{ .none = {} });
        _ = try f.addRet(gpa, ok_bb, &.{canon_hi});
        try verify_mod.verify(gpa, &f);

        try testing.expect(eval_mod.EvalResult.eql(.{ .ok = 0 }, eval_mod.evalSsaFunc(&f, &.{ 0, 1, 1, 0 })));
        try testing.expect(eval_mod.evalSsaFunc(&f, &.{ 0, 0, 1, 0 }) == .trapped);
        try testing.expect(eval_mod.evalSsaFunc(&f, &.{ 5, 0, 6, 0 }) == .trapped);
    }

    // Signed i128 and unsigned u128 add_safe/sub_safe with carry/borrow into hi.
    {
        var f = Func.init("a64_i128_add_safe", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb = try f.addBlock(gpa);
        const a_lo = try f.addBlockParam(gpa, bb, .i64);
        const a_hi = try f.addBlockParam(gpa, bb, .i64);
        const b_lo = try f.addBlockParam(gpa, bb, .i64);
        const b_hi = try f.addBlockParam(gpa, bb, .i64);
        const lo = try f.appendInst(gpa, bb, .add, .i64, .{ .bin = .{ .a = a_lo, .b = b_lo } });
        const c1 = try f.appendInst(gpa, bb, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = lo, .b = a_lo } });
        const carry = try f.appendInst(gpa, bb, .zext, .i64, .{ .un = .{ .a = c1 } });
        const hi0 = try f.appendInst(gpa, bb, .add, .i64, .{ .bin = .{ .a = a_hi, .b = b_hi } });
        const raw_hi = try f.appendInst(gpa, bb, .add, .i64, .{ .bin = .{ .a = hi0, .b = carry } });
        const zero = try f.addIconst(gpa, bb, .i64, 0);
        const x1 = try f.appendInst(gpa, bb, .bit_xor, .i64, .{ .bin = .{ .a = raw_hi, .b = a_hi } });
        const x2 = try f.appendInst(gpa, bb, .bit_xor, .i64, .{ .bin = .{ .a = raw_hi, .b = b_hi } });
        const both = try f.appendInst(gpa, bb, .bit_and, .i64, .{ .bin = .{ .a = x1, .b = x2 } });
        const ovf = try f.appendInst(gpa, bb, .icmp, .i1, .{ .icmp = .{ .cond = .slt, .a = both, .b = zero } });
        const trap_bb = try f.addBlock(gpa);
        const ok_bb = try f.addBlock(gpa);
        _ = try f.addBrIf(gpa, bb, ovf, trap_bb, &.{}, ok_bb, &.{});
        _ = try f.appendInst(gpa, trap_bb, .trap, .void, .{ .none = {} });
        _ = try f.addRet(gpa, ok_bb, &.{raw_hi});
        try verify_mod.verify(gpa, &f);

        const max_i64: u64 = 0x7FFF_FFFF_FFFF_FFFF;
        const max_u64: u64 = 0xFFFF_FFFF_FFFF_FFFF;
        // a.hi = max_i64, b.hi = 0, carry = 1 -> signed i128 overflow!
        try testing.expect(eval_mod.evalSsaFunc(&f, &.{ max_u64, max_i64, 1, 0 }) == .trapped);
        // a.hi = max_i64, b.hi = 0, carry = 0 -> OK.
        try testing.expect(eval_mod.EvalResult.eql(.{ .ok = max_i64 }, eval_mod.evalSsaFunc(&f, &.{ max_u64 - 1, max_i64, 1, 0 })));
        // a.hi = max_i64, b.hi = -1, carry = 1 -> raw_hi = max_i64, no overflow!
        try testing.expect(eval_mod.EvalResult.eql(.{ .ok = max_i64 }, eval_mod.evalSsaFunc(&f, &.{ max_u64, max_i64, 1, max_u64 })));
    }
    {
        var f = Func.init("a64_u128_add_safe", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb = try f.addBlock(gpa);
        const a_lo = try f.addBlockParam(gpa, bb, .i64);
        const a_hi = try f.addBlockParam(gpa, bb, .i64);
        const b_lo = try f.addBlockParam(gpa, bb, .i64);
        const b_hi = try f.addBlockParam(gpa, bb, .i64);
        const lo = try f.appendInst(gpa, bb, .add, .i64, .{ .bin = .{ .a = a_lo, .b = b_lo } });
        const c1 = try f.appendInst(gpa, bb, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = lo, .b = a_lo } });
        const carry = try f.appendInst(gpa, bb, .zext, .i64, .{ .un = .{ .a = c1 } });
        const hi0 = try f.appendInst(gpa, bb, .add, .i64, .{ .bin = .{ .a = a_hi, .b = b_hi } });
        const raw_hi = try f.appendInst(gpa, bb, .add, .i64, .{ .bin = .{ .a = hi0, .b = carry } });
        const hi_lt = try f.appendInst(gpa, bb, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = raw_hi, .b = a_hi } });
        const hi_eq = try f.appendInst(gpa, bb, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = raw_hi, .b = a_hi } });
        const lo_lt = try f.appendInst(gpa, bb, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = lo, .b = a_lo } });
        const eq_and_lo = try f.appendInst(gpa, bb, .bit_and, .i1, .{ .bin = .{ .a = hi_eq, .b = lo_lt } });
        const ovf = try f.appendInst(gpa, bb, .bit_or, .i1, .{ .bin = .{ .a = hi_lt, .b = eq_and_lo } });
        const trap_bb = try f.addBlock(gpa);
        const ok_bb = try f.addBlock(gpa);
        _ = try f.addBrIf(gpa, bb, ovf, trap_bb, &.{}, ok_bb, &.{});
        _ = try f.appendInst(gpa, trap_bb, .trap, .void, .{ .none = {} });
        _ = try f.addRet(gpa, ok_bb, &.{raw_hi});
        try verify_mod.verify(gpa, &f);

        const max_u64: u64 = 0xFFFF_FFFF_FFFF_FFFF;
        try testing.expect(eval_mod.evalSsaFunc(&f, &.{ max_u64, max_u64, 1, 0 }) == .trapped);
        // hi_eq && lo_lt edge case: b.hi = max_u64, carry = 1 -> raw_hi == a.hi with wrap!
        try testing.expect(eval_mod.evalSsaFunc(&f, &.{ max_u64, 0, 1, max_u64 }) == .trapped);
        try testing.expect(eval_mod.EvalResult.eql(.{ .ok = 1 }, eval_mod.evalSsaFunc(&f, &.{ max_u64, 0, 1, 0 })));
    }
    {
        var f = Func.init("a64_u128_sub_safe", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb = try f.addBlock(gpa);
        const a_lo = try f.addBlockParam(gpa, bb, .i64);
        const a_hi = try f.addBlockParam(gpa, bb, .i64);
        const b_lo = try f.addBlockParam(gpa, bb, .i64);
        const b_hi = try f.addBlockParam(gpa, bb, .i64);
        const b1 = try f.appendInst(gpa, bb, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = a_lo, .b = b_lo } });
        const borrow = try f.appendInst(gpa, bb, .zext, .i64, .{ .un = .{ .a = b1 } });
        const hi0 = try f.appendInst(gpa, bb, .sub, .i64, .{ .bin = .{ .a = a_hi, .b = b_hi } });
        const raw_hi = try f.appendInst(gpa, bb, .sub, .i64, .{ .bin = .{ .a = hi0, .b = borrow } });
        const hi_lt = try f.appendInst(gpa, bb, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = a_hi, .b = b_hi } });
        const hi_eq = try f.appendInst(gpa, bb, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = a_hi, .b = b_hi } });
        const lo_lt = try f.appendInst(gpa, bb, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = a_lo, .b = b_lo } });
        const eq_and_lo = try f.appendInst(gpa, bb, .bit_and, .i1, .{ .bin = .{ .a = hi_eq, .b = lo_lt } });
        const ovf = try f.appendInst(gpa, bb, .bit_or, .i1, .{ .bin = .{ .a = hi_lt, .b = eq_and_lo } });
        const trap_bb = try f.addBlock(gpa);
        const ok_bb = try f.addBlock(gpa);
        _ = try f.addBrIf(gpa, bb, ovf, trap_bb, &.{}, ok_bb, &.{});
        _ = try f.appendInst(gpa, trap_bb, .trap, .void, .{ .none = {} });
        _ = try f.addRet(gpa, ok_bb, &.{raw_hi});
        try verify_mod.verify(gpa, &f);

        try testing.expect(eval_mod.evalSsaFunc(&f, &.{ 0, 5, 1, 5 }) == .trapped);
        try testing.expect(eval_mod.EvalResult.eql(.{ .ok = 0 }, eval_mod.evalSsaFunc(&f, &.{ 0, 5, 1, 4 })));
    }
    {
        var f = Func.init("a64_i128_sub_safe", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb = try f.addBlock(gpa);
        const a_lo = try f.addBlockParam(gpa, bb, .i64);
        const a_hi = try f.addBlockParam(gpa, bb, .i64);
        const b_lo = try f.addBlockParam(gpa, bb, .i64);
        const b_hi = try f.addBlockParam(gpa, bb, .i64);
        const b1 = try f.appendInst(gpa, bb, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = a_lo, .b = b_lo } });
        const borrow = try f.appendInst(gpa, bb, .zext, .i64, .{ .un = .{ .a = b1 } });
        const hi0 = try f.appendInst(gpa, bb, .sub, .i64, .{ .bin = .{ .a = a_hi, .b = b_hi } });
        const raw_hi = try f.appendInst(gpa, bb, .sub, .i64, .{ .bin = .{ .a = hi0, .b = borrow } });
        const zero = try f.addIconst(gpa, bb, .i64, 0);
        const x1 = try f.appendInst(gpa, bb, .bit_xor, .i64, .{ .bin = .{ .a = a_hi, .b = b_hi } });
        const x2 = try f.appendInst(gpa, bb, .bit_xor, .i64, .{ .bin = .{ .a = a_hi, .b = raw_hi } });
        const both = try f.appendInst(gpa, bb, .bit_and, .i64, .{ .bin = .{ .a = x1, .b = x2 } });
        const ovf = try f.appendInst(gpa, bb, .icmp, .i1, .{ .icmp = .{ .cond = .slt, .a = both, .b = zero } });
        const trap_bb = try f.addBlock(gpa);
        const ok_bb = try f.addBlock(gpa);
        _ = try f.addBrIf(gpa, bb, ovf, trap_bb, &.{}, ok_bb, &.{});
        _ = try f.appendInst(gpa, trap_bb, .trap, .void, .{ .none = {} });
        _ = try f.addRet(gpa, ok_bb, &.{raw_hi});
        try verify_mod.verify(gpa, &f);

        const min_i64: u64 = 0x8000_0000_0000_0000;
        try testing.expect(eval_mod.evalSsaFunc(&f, &.{ 0, min_i64, 1, 0 }) == .trapped);
        try testing.expect(eval_mod.EvalResult.eql(.{ .ok = min_i64 }, eval_mod.evalSsaFunc(&f, &.{ 1, min_i64, 1, 0 })));
    }

    // Scalar signed/unsigned add_safe/sub_safe across i8/i16/i32/i64 and u8/u16/u32/u64.
    inline for ([_]ir.ScalarType{ .i8, .i16, .i32, .i64 }) |sty| {
        const bits = sty.bitSize(t64);
        const max_signed: u64 = (@as(u64, 1) << @intCast(bits - 1)) - 1;
        const min_signed: u64 = @as(u64, 1) << @intCast(bits - 1);
        const max_unsigned: u64 = if (bits == 64) 0xFFFF_FFFF_FFFF_FFFF else (@as(u64, 1) << @intCast(bits)) - 1;

        // signed add_safe
        {
            var f = Func.init("a64_scalar_sadd_safe", t64);
            defer f.deinit(gpa);
            try f.addRetType(gpa, sty);
            const bb = try f.addBlock(gpa);
            const a = try f.addBlockParam(gpa, bb, sty);
            const b = try f.addBlockParam(gpa, bb, sty);
            const s = try f.appendInst(gpa, bb, .add, sty, .{ .bin = .{ .a = a, .b = b } });
            const xa = try f.appendInst(gpa, bb, .bit_xor, sty, .{ .bin = .{ .a = s, .b = a } });
            const xb = try f.appendInst(gpa, bb, .bit_xor, sty, .{ .bin = .{ .a = s, .b = b } });
            const both = try f.appendInst(gpa, bb, .bit_and, sty, .{ .bin = .{ .a = xa, .b = xb } });
            const zero = try f.addIconst(gpa, bb, sty, 0);
            const ovf = try f.appendInst(gpa, bb, .icmp, .i1, .{ .icmp = .{ .cond = .slt, .a = both, .b = zero } });
            const trap_bb = try f.addBlock(gpa);
            const ok_bb = try f.addBlock(gpa);
            _ = try f.addBrIf(gpa, bb, ovf, trap_bb, &.{}, ok_bb, &.{});
            _ = try f.appendInst(gpa, trap_bb, .trap, .void, .{ .none = {} });
            _ = try f.addRet(gpa, ok_bb, &.{s});
            try verify_mod.verify(gpa, &f);

            try testing.expect(eval_mod.EvalResult.eql(.{ .ok = max_signed }, eval_mod.evalSsaFunc(&f, &.{ max_signed - 1, 1 })));
            try testing.expect(eval_mod.evalSsaFunc(&f, &.{ max_signed, 1 }) == .trapped);
        }
        // signed sub_safe
        {
            var f = Func.init("a64_scalar_ssub_safe", t64);
            defer f.deinit(gpa);
            try f.addRetType(gpa, sty);
            const bb = try f.addBlock(gpa);
            const a = try f.addBlockParam(gpa, bb, sty);
            const b = try f.addBlockParam(gpa, bb, sty);
            const s = try f.appendInst(gpa, bb, .sub, sty, .{ .bin = .{ .a = a, .b = b } });
            const xab = try f.appendInst(gpa, bb, .bit_xor, sty, .{ .bin = .{ .a = a, .b = b } });
            const xas = try f.appendInst(gpa, bb, .bit_xor, sty, .{ .bin = .{ .a = a, .b = s } });
            const both = try f.appendInst(gpa, bb, .bit_and, sty, .{ .bin = .{ .a = xab, .b = xas } });
            const zero = try f.addIconst(gpa, bb, sty, 0);
            const ovf = try f.appendInst(gpa, bb, .icmp, .i1, .{ .icmp = .{ .cond = .slt, .a = both, .b = zero } });
            const trap_bb = try f.addBlock(gpa);
            const ok_bb = try f.addBlock(gpa);
            _ = try f.addBrIf(gpa, bb, ovf, trap_bb, &.{}, ok_bb, &.{});
            _ = try f.appendInst(gpa, trap_bb, .trap, .void, .{ .none = {} });
            _ = try f.addRet(gpa, ok_bb, &.{s});
            try verify_mod.verify(gpa, &f);

            try testing.expect(eval_mod.EvalResult.eql(.{ .ok = min_signed }, eval_mod.evalSsaFunc(&f, &.{ min_signed + 1, 1 })));
            try testing.expect(eval_mod.evalSsaFunc(&f, &.{ min_signed, 1 }) == .trapped);
        }
        // unsigned add_safe
        {
            var f = Func.init("a64_scalar_uadd_safe", t64);
            defer f.deinit(gpa);
            try f.addRetType(gpa, sty);
            const bb = try f.addBlock(gpa);
            const a = try f.addBlockParam(gpa, bb, sty);
            const b = try f.addBlockParam(gpa, bb, sty);
            const s = try f.appendInst(gpa, bb, .add, sty, .{ .bin = .{ .a = a, .b = b } });
            const ovf = try f.appendInst(gpa, bb, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = s, .b = a } });
            const trap_bb = try f.addBlock(gpa);
            const ok_bb = try f.addBlock(gpa);
            _ = try f.addBrIf(gpa, bb, ovf, trap_bb, &.{}, ok_bb, &.{});
            _ = try f.appendInst(gpa, trap_bb, .trap, .void, .{ .none = {} });
            _ = try f.addRet(gpa, ok_bb, &.{s});
            try verify_mod.verify(gpa, &f);

            try testing.expect(eval_mod.EvalResult.eql(.{ .ok = max_unsigned }, eval_mod.evalSsaFunc(&f, &.{ max_unsigned - 1, 1 })));
            try testing.expect(eval_mod.evalSsaFunc(&f, &.{ max_unsigned, 1 }) == .trapped);
        }
        // unsigned sub_safe
        {
            var f = Func.init("a64_scalar_usub_safe", t64);
            defer f.deinit(gpa);
            try f.addRetType(gpa, sty);
            const bb = try f.addBlock(gpa);
            const a = try f.addBlockParam(gpa, bb, sty);
            const b = try f.addBlockParam(gpa, bb, sty);
            const s = try f.appendInst(gpa, bb, .sub, sty, .{ .bin = .{ .a = a, .b = b } });
            const ovf = try f.appendInst(gpa, bb, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = a, .b = b } });
            const trap_bb = try f.addBlock(gpa);
            const ok_bb = try f.addBlock(gpa);
            _ = try f.addBrIf(gpa, bb, ovf, trap_bb, &.{}, ok_bb, &.{});
            _ = try f.appendInst(gpa, trap_bb, .trap, .void, .{ .none = {} });
            _ = try f.addRet(gpa, ok_bb, &.{s});
            try verify_mod.verify(gpa, &f);

            try testing.expect(eval_mod.EvalResult.eql(.{ .ok = 0 }, eval_mod.evalSsaFunc(&f, &.{ 1, 1 })));
            try testing.expect(eval_mod.evalSsaFunc(&f, &.{ 0, 1 }) == .trapped);
        }
    }
}

test "aarch64 atomic_rmw IR verify and scalar mul_safe overflow" {
    const gpa = testing.allocator;
    const t64: TargetConfig = .{ .ptr_bits = 64 };

    // Verify `atomic_rmw` across all sizes (1/2/4/8 bytes) and ops, plus AArch64 isel.
    const sizes = [_]ir.ScalarType{ .i8, .i16, .i32, .i64 };
    const ops = [_]ir.AtomicRmwOp{ .xchg, .add, .sub, .bit_and, .bit_nand, .bit_or, .bit_xor, .max_s, .min_s, .max_u, .min_u };
    for (sizes) |sty| {
        for (ops) |op| {
            var f = Func.init("a64_atomic_rmw_op", t64);
            defer f.deinit(gpa);
            try f.addRetType(gpa, sty);
            const bb = try f.addBlock(gpa);
            const ptr = try f.addBlockParam(gpa, bb, .ptr);
            const val = try f.addBlockParam(gpa, bb, sty);
            var flags = ir.MemFlags.fromAlign(sty.byteSize(t64));
            flags.is_atomic = true;
            const old = try f.appendInst(gpa, bb, .atomic_rmw, sty, .{
                .atomic_rmw = .{ .op = op, .flags = flags, .ptr = ptr, .val = val },
            });
            _ = try f.addRet(gpa, bb, &.{old});
            try verify_mod.verify(gpa, &f);

            var cfg = try Cfg.compute(gpa, &f);
            defer cfg.deinit(gpa);
            var ir_mir = try a64_isel.select(gpa, &f, &cfg, .{});
            defer ir_mir.deinit(gpa);
            var alloc = try regalloc.allocate(gpa, &ir_mir.vfunc);
            defer alloc.deinit(gpa);
        }
    }

    // Scalar `mul_safe` overflow check (both signed and unsigned, 32-bit and 64-bit).
    {
        var f = Func.init("a64_umul64_safe", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb = try f.addBlock(gpa);
        const a = try f.addBlockParam(gpa, bb, .i64);
        const b = try f.addBlockParam(gpa, bb, .i64);
        const p = try f.appendInst(gpa, bb, .mul, .i64, .{ .bin = .{ .a = a, .b = b } });
        const hi = try f.appendInst(gpa, bb, .mul_hi_u, .i64, .{ .bin = .{ .a = a, .b = b } });
        const z = try f.addIconst(gpa, bb, .i64, 0);
        const ovf = try f.appendInst(gpa, bb, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = hi, .b = z } });
        const trap_bb = try f.addBlock(gpa);
        const ok_bb = try f.addBlock(gpa);
        _ = try f.addBrIf(gpa, bb, ovf, trap_bb, &.{}, ok_bb, &.{});
        _ = try f.appendInst(gpa, trap_bb, .trap, .void, .{ .none = {} });
        _ = try f.addRet(gpa, ok_bb, &.{p});
        try verify_mod.verify(gpa, &f);

        try testing.expect(eval_mod.EvalResult.eql(.{ .ok = 42 }, eval_mod.evalSsaFunc(&f, &.{ 6, 7 })));
        try testing.expect(eval_mod.evalSsaFunc(&f, &.{ std.math.maxInt(u64), 2 }) == .trapped);
    }
    {
        var f = Func.init("a64_smul64_safe", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb = try f.addBlock(gpa);
        const a = try f.addBlockParam(gpa, bb, .i64);
        const b = try f.addBlockParam(gpa, bb, .i64);
        const p = try f.appendInst(gpa, bb, .mul, .i64, .{ .bin = .{ .a = a, .b = b } });
        const hi = try f.appendInst(gpa, bb, .mul_hi_s, .i64, .{ .bin = .{ .a = a, .b = b } });
        const c63 = try f.addIconst(gpa, bb, .i64, 63);
        const exp = try f.appendInst(gpa, bb, .shr_s, .i64, .{ .bin = .{ .a = p, .b = c63 } });
        const ovf = try f.appendInst(gpa, bb, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = hi, .b = exp } });
        const trap_bb = try f.addBlock(gpa);
        const ok_bb = try f.addBlock(gpa);
        _ = try f.addBrIf(gpa, bb, ovf, trap_bb, &.{}, ok_bb, &.{});
        _ = try f.appendInst(gpa, trap_bb, .trap, .void, .{ .none = {} });
        _ = try f.addRet(gpa, ok_bb, &.{p});
        try verify_mod.verify(gpa, &f);

        try testing.expect(eval_mod.EvalResult.eql(.{ .ok = @bitCast(@as(i64, -42)) }, eval_mod.evalSsaFunc(&f, &.{ @bitCast(@as(i64, -6)), 7 })));
        try testing.expect(eval_mod.evalSsaFunc(&f, &.{ std.math.maxInt(i64), 2 }) == .trapped);
    }
}

test "aarch64 atomic_cmpxchg IR verify and isel" {
    const gpa = testing.allocator;
    const t64: TargetConfig = .{ .ptr_bits = 64 };

    const sizes = [_]ir.ScalarType{ .i8, .i16, .i32, .i64 };
    const weak_flags = [_]bool{ false, true };
    for (sizes) |sty| {
        for (weak_flags) |is_weak| {
            var f = Func.init("a64_atomic_cmpxchg_op", t64);
            defer f.deinit(gpa);
            try f.addRetType(gpa, sty);
            const bb = try f.addBlock(gpa);
            const ptr = try f.addBlockParam(gpa, bb, .ptr);
            const expected = try f.addBlockParam(gpa, bb, sty);
            const new_val = try f.addBlockParam(gpa, bb, sty);
            var flags = ir.MemFlags.fromAlign(sty.byteSize(t64));
            flags.is_atomic = true;
            const old = try f.appendInst(gpa, bb, .atomic_cmpxchg, sty, .{
                .atomic_cmpxchg = .{
                    .is_weak = is_weak,
                    .flags = flags,
                    .ptr = ptr,
                    .expected = expected,
                    .new_val = new_val,
                },
            });
            _ = try f.addRet(gpa, bb, &.{old});
            try verify_mod.verify(gpa, &f);

            var cfg = try Cfg.compute(gpa, &f);
            defer cfg.deinit(gpa);
            var ir_mir = try a64_isel.select(gpa, &f, &cfg, .{});
            defer ir_mir.deinit(gpa);
            var alloc = try regalloc.allocate(gpa, &ir_mir.vfunc);
            defer alloc.deinit(gpa);
        }
    }

    // Reject under-aligned atomic_cmpxchg in verify.
    {
        var f = Func.init("a64_atomic_cmpxchg_unaligned", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);
        const bb = try f.addBlock(gpa);
        const ptr = try f.addBlockParam(gpa, bb, .ptr);
        const expected = try f.addBlockParam(gpa, bb, .i32);
        const new_val = try f.addBlockParam(gpa, bb, .i32);
        var flags = ir.MemFlags.fromAlign(2);
        flags.is_atomic = true;
        const old = try f.appendInst(gpa, bb, .atomic_cmpxchg, .i32, .{
            .atomic_cmpxchg = .{
                .is_weak = false,
                .flags = flags,
                .ptr = ptr,
                .expected = expected,
                .new_val = new_val,
            },
        });
        _ = try f.addRet(gpa, bb, &.{old});
        try testing.expectError(error.TypeMismatch, verify_mod.verify(gpa, &f));
    }

    // Reject non-atomic flag on atomic_cmpxchg in verify.
    {
        var f = Func.init("a64_atomic_cmpxchg_nonatomic", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);
        const bb = try f.addBlock(gpa);
        const ptr = try f.addBlockParam(gpa, bb, .ptr);
        const expected = try f.addBlockParam(gpa, bb, .i32);
        const new_val = try f.addBlockParam(gpa, bb, .i32);
        const flags = ir.MemFlags.fromAlign(4);
        const old = try f.appendInst(gpa, bb, .atomic_cmpxchg, .i32, .{
            .atomic_cmpxchg = .{
                .is_weak = true,
                .flags = flags,
                .ptr = ptr,
                .expected = expected,
                .new_val = new_val,
            },
        });
        _ = try f.addRet(gpa, bb, &.{old});
        try testing.expectError(error.TypeMismatch, verify_mod.verify(gpa, &f));
    }

    // Verify func_cache key distinguishes `is_weak` and operands cleanly.
    {
        var f1 = Func.init("a64_cmpxchg_key", t64);
        defer f1.deinit(gpa);
        try f1.addRetType(gpa, .i32);
        const bb1 = try f1.addBlock(gpa);
        const p1 = try f1.addBlockParam(gpa, bb1, .ptr);
        const e1 = try f1.addBlockParam(gpa, bb1, .i32);
        const n1 = try f1.addBlockParam(gpa, bb1, .i32);
        var fl = ir.MemFlags.fromAlign(4);
        fl.is_atomic = true;
        const o1 = try f1.appendInst(gpa, bb1, .atomic_cmpxchg, .i32, .{
            .atomic_cmpxchg = .{ .is_weak = false, .flags = fl, .ptr = p1, .expected = e1, .new_val = n1 },
        });
        _ = try f1.addRet(gpa, bb1, &.{o1});

        var f2 = Func.init("a64_cmpxchg_key", t64);
        defer f2.deinit(gpa);
        try f2.addRetType(gpa, .i32);
        const bb2 = try f2.addBlock(gpa);
        const p2 = try f2.addBlockParam(gpa, bb2, .ptr);
        const e2 = try f2.addBlockParam(gpa, bb2, .i32);
        const n2 = try f2.addBlockParam(gpa, bb2, .i32);
        const o2 = try f2.appendInst(gpa, bb2, .atomic_cmpxchg, .i32, .{
            .atomic_cmpxchg = .{ .is_weak = true, .flags = fl, .ptr = p2, .expected = e2, .new_val = n2 },
        });
        _ = try f2.addRet(gpa, bb2, &.{o2});

        const cfg = defaultTestCacheConfig();
        var k1 = try func_cache.computeKey(gpa, &f1, cfg);
        defer k1.deinit(gpa);
        var k2 = try func_cache.computeKey(gpa, &f2, cfg);
        defer k2.deinit(gpa);
        try testing.expect(!std.mem.eql(u8, &k1.digest, &k2.digest));
    }
}

test "div_floor, div_ceil, mod scalar and i96/i128 const-u32 lowering semantics" {
    const gpa = testing.allocator;
    const t64: TargetConfig = .{ .ptr_bits = 64 };

    // Scalar i64: div_floor, div_ceil, mod across signs, exact multiples, MIN_INT / -1, and / 0.
    const ScalarCase = struct { a: i64, b: i64 };
    const cases_i64 = [_]ScalarCase{
        .{ .a = 0, .b = 3 },
        .{ .a = 0, .b = -3 },
        .{ .a = 7, .b = 3 },
        .{ .a = 6, .b = 3 },
        .{ .a = -7, .b = 3 },
        .{ .a = -6, .b = 3 },
        .{ .a = 7, .b = -3 },
        .{ .a = 6, .b = -3 },
        .{ .a = -7, .b = -3 },
        .{ .a = -6, .b = -3 },
        .{ .a = std.math.minInt(i64), .b = 2 },
        .{ .a = std.math.minInt(i64), .b = 3 },
        .{ .a = std.math.minInt(i64), .b = -2 },
        .{ .a = std.math.minInt(i64), .b = -3 },
        .{ .a = std.math.maxInt(i64), .b = 2 },
        .{ .a = std.math.maxInt(i64), .b = -2 },
        .{ .a = std.math.minInt(i64), .b = 1 },
        .{ .a = std.math.maxInt(i64), .b = -1 },
    };
    const signed_kinds = [_]ir.DivModKind{ .floor, .ceil, .mod };
    for (signed_kinds) |kind| {
        var f = Func.init("scalar_sdiv_mod", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb = try f.addBlock(gpa);
        const a = try f.addBlockParam(gpa, bb, .i64);
        const b = try f.addBlockParam(gpa, bb, .i64);
        const res = try f.emitScalarDivMod(gpa, bb, .i64, true, kind, a, b);
        _ = try f.addRet(gpa, bb, &.{res});
        try verify_mod.verify(gpa, &f);

        for (cases_i64) |c| {
            const expected: i64 = switch (kind) {
                .floor => @divFloor(c.a, c.b),
                .ceil => @divCeil(c.a, c.b),
                .mod => @mod(c.a, c.b),
                else => unreachable,
            };
            const got = eval_mod.evalSsaFunc(&f, &.{ @bitCast(c.a), @bitCast(c.b) });
            try testing.expect(eval_mod.EvalResult.eql(.{ .ok = @bitCast(expected) }, got));
        }
        // Traps on / 0 and MIN_INT / -1.
        try testing.expect(eval_mod.evalSsaFunc(&f, &.{ 7, 0 }) == .trapped);
        try testing.expect(eval_mod.evalSsaFunc(&f, &.{ @bitCast(@as(i64, std.math.minInt(i64))), @bitCast(@as(i64, -1)) }) == .trapped);

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var ir_mir = try a64_isel.select(gpa, &f, &cfg, .{});
        defer ir_mir.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &ir_mir.vfunc);
        defer alloc.deinit(gpa);
    }

    // Scalar i8/u8 edge cases (including MIN_I8 / -1 and unsigned ceil of odd values).
    {
        var f = Func.init("scalar_i8_div_floor", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i8);
        const bb = try f.addBlock(gpa);
        const a = try f.addBlockParam(gpa, bb, .i8);
        const b = try f.addBlockParam(gpa, bb, .i8);
        const res = try f.emitScalarDivMod(gpa, bb, .i8, true, .floor, a, b);
        _ = try f.addRet(gpa, bb, &.{res});
        try verify_mod.verify(gpa, &f);

        const got_neg = eval_mod.evalSsaFunc(&f, &.{ @as(u8, @bitCast(@as(i8, -127))), 3 });
        try testing.expect(eval_mod.EvalResult.eql(.{ .ok = @as(u8, @bitCast(@as(i8, -43))) }, got_neg));
        const got_min = eval_mod.evalSsaFunc(&f, &.{ @as(u8, @bitCast(@as(i8, -128))), 3 });
        try testing.expect(eval_mod.EvalResult.eql(.{ .ok = @as(u8, @bitCast(@as(i8, -43))) }, got_min));
        try testing.expect(eval_mod.evalSsaFunc(&f, &.{ @as(u8, @bitCast(@as(i8, -128))), @as(u8, @bitCast(@as(i8, -1))) }) == .trapped);
        try testing.expect(eval_mod.evalSsaFunc(&f, &.{ 5, 0 }) == .trapped);
    }
    {
        var f = Func.init("scalar_u8_div_ceil", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i8);
        const bb = try f.addBlock(gpa);
        const a = try f.addBlockParam(gpa, bb, .i8);
        const b = try f.addBlockParam(gpa, bb, .i8);
        const res = try f.emitScalarDivMod(gpa, bb, .i8, false, .ceil, a, b);
        _ = try f.addRet(gpa, bb, &.{res});
        try verify_mod.verify(gpa, &f);

        try testing.expect(eval_mod.EvalResult.eql(.{ .ok = 0 }, eval_mod.evalSsaFunc(&f, &.{ 0, 5 })));
        try testing.expect(eval_mod.EvalResult.eql(.{ .ok = 128 }, eval_mod.evalSsaFunc(&f, &.{ 255, 2 })));
        try testing.expect(eval_mod.EvalResult.eql(.{ .ok = 51 }, eval_mod.evalSsaFunc(&f, &.{ 255, 5 })));
        try testing.expect(eval_mod.evalSsaFunc(&f, &.{ 5, 0 }) == .trapped);
    }

    // i96 & i128 div_floor / mod / div_ceil / div_trunc / rem by positive u32 constant (1_000_000_000).
    const ns_per_s: u32 = 1_000_000_000;
    const cases_i96 = [_]i96{
        0,
        1,
        ns_per_s - 1,
        ns_per_s,
        ns_per_s + 1,
        -1,
        -(@as(i96, ns_per_s) - 1),
        -@as(i96, ns_per_s),
        -(@as(i96, ns_per_s) + 1),
        (@as(i96, 1) << 64),
        -(@as(i96, 1) << 64),
        (@as(i96, 1) << 64) + 1,
        -(@as(i96, 1) << 64) - 1,
        std.math.minInt(i96),
        std.math.maxInt(i96),
    };
    const all_kinds = [_]ir.DivModKind{ .trunc, .floor, .ceil, .rem, .mod };
    for (all_kinds) |kind| {
        var f = Func.init("i96_divmod_ns", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb = try f.addBlock(gpa);
        const a_lo = try f.addBlockParam(gpa, bb, .i64);
        const a_hi = try f.addBlockParam(gpa, bb, .i64);
        const want_hi = try f.addBlockParam(gpa, bb, .i1);
        const out = try f.emitPairDivModConstU32(gpa, bb, a_lo, a_hi, 96, true, kind, ns_per_s);
        const sel = try f.appendInst(gpa, bb, .select, .i64, .{ .select = .{ .cond = want_hi, .t = out.hi, .f = out.lo } });
        _ = try f.addRet(gpa, bb, &.{sel});
        try verify_mod.verify(gpa, &f);

        for (cases_i96) |v| {
            const exp: i96 = switch (kind) {
                .trunc => @divTrunc(v, ns_per_s),
                .floor => @divFloor(v, ns_per_s),
                .ceil => @divCeil(v, ns_per_s),
                .rem => @rem(v, ns_per_s),
                .mod => @mod(v, ns_per_s),
            };
            const v128: u128 = @bitCast(@as(i128, v));
            const exp128: u128 = @bitCast(@as(i128, exp));
            const v_lo: u64 = @truncate(v128);
            const v_hi: u64 = @truncate(v128 >> 64);
            const e_lo: u64 = @truncate(exp128);
            const e_hi: u64 = @truncate(exp128 >> 64);
            try testing.expect(eval_mod.EvalResult.eql(.{ .ok = e_lo }, eval_mod.evalSsaFunc(&f, &.{ v_lo, v_hi, 0 })));
            try testing.expect(eval_mod.EvalResult.eql(.{ .ok = e_hi }, eval_mod.evalSsaFunc(&f, &.{ v_lo, v_hi, 1 })));
        }

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var ir_mir = try a64_isel.select(gpa, &f, &cfg, .{});
        defer ir_mir.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &ir_mir.vfunc);
        defer alloc.deinit(gpa);
    }

    // i128 MIN/MAX with d = 1_000_000_000 and d = 1.
    const cases_i128 = [_]i128{
        0,
        -1,
        -(@as(i128, ns_per_s) + 1),
        std.math.minInt(i128),
        std.math.maxInt(i128),
    };
    for ([_]u32{ 1, ns_per_s }) |d| {
        for ([_]ir.DivModKind{ .floor, .mod, .ceil }) |kind| {
            var f = Func.init("i128_divmod_const", t64);
            defer f.deinit(gpa);
            try f.addRetType(gpa, .i64);
            const bb = try f.addBlock(gpa);
            const a_lo = try f.addBlockParam(gpa, bb, .i64);
            const a_hi = try f.addBlockParam(gpa, bb, .i64);
            const want_hi = try f.addBlockParam(gpa, bb, .i1);
            const out = try f.emitPairDivModConstU32(gpa, bb, a_lo, a_hi, 128, true, kind, d);
            const sel = try f.appendInst(gpa, bb, .select, .i64, .{ .select = .{ .cond = want_hi, .t = out.hi, .f = out.lo } });
            _ = try f.addRet(gpa, bb, &.{sel});
            try verify_mod.verify(gpa, &f);

            for (cases_i128) |v| {
                const exp: i128 = switch (kind) {
                    .floor => @divFloor(v, d),
                    .mod => @mod(v, d),
                    .ceil => @divCeil(v, d),
                    else => unreachable,
                };
                const v128: u128 = @bitCast(v);
                const exp128: u128 = @bitCast(exp);
                try testing.expect(eval_mod.EvalResult.eql(.{ .ok = @truncate(exp128) }, eval_mod.evalSsaFunc(&f, &.{ @truncate(v128), @truncate(v128 >> 64), 0 })));
                try testing.expect(eval_mod.EvalResult.eql(.{ .ok = @truncate(exp128 >> 64) }, eval_mod.evalSsaFunc(&f, &.{ @truncate(v128), @truncate(v128 >> 64), 1 })));
            }
        }
    }

    // u128 MAX div_ceil / floor / mod by 1_000_000_000.
    for ([_]ir.DivModKind{ .floor, .ceil, .mod }) |kind| {
        var f = Func.init("u128_divmod_const", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb = try f.addBlock(gpa);
        const a_lo = try f.addBlockParam(gpa, bb, .i64);
        const a_hi = try f.addBlockParam(gpa, bb, .i64);
        const want_hi = try f.addBlockParam(gpa, bb, .i1);
        const out = try f.emitPairDivModConstU32(gpa, bb, a_lo, a_hi, 128, false, kind, ns_per_s);
        const sel = try f.appendInst(gpa, bb, .select, .i64, .{ .select = .{ .cond = want_hi, .t = out.hi, .f = out.lo } });
        _ = try f.addRet(gpa, bb, &.{sel});
        try verify_mod.verify(gpa, &f);

        const u_max: u128 = std.math.maxInt(u128);
        const exp: u128 = switch (kind) {
            .floor => u_max / ns_per_s,
            .ceil => std.math.divCeil(u128, u_max, ns_per_s) catch unreachable,
            .mod => u_max % ns_per_s,
            else => unreachable,
        };
        try testing.expect(eval_mod.EvalResult.eql(.{ .ok = @truncate(exp) }, eval_mod.evalSsaFunc(&f, &.{ @truncate(u_max), @truncate(u_max >> 64), 0 })));
        try testing.expect(eval_mod.EvalResult.eql(.{ .ok = @truncate(exp >> 64) }, eval_mod.evalSsaFunc(&f, &.{ @truncate(u_max), @truncate(u_max >> 64), 1 })));
    }
}

test "aarch64 emitPairSafeMul for u96, i96, u128, i128" {
    const gpa = testing.allocator;
    const t64: TargetConfig = .{ .ptr_bits = 64, .endian = .little };

    // Helper: builds a function taking (a_lo, a_hi, b_lo, b_hi, sel) where
    // sel == 0 -> res.lo, sel == 1 -> res.hi, sel == 2 -> zext(ovf).
    const buildFn = struct {
        fn build(alloc: std.mem.Allocator, target: TargetConfig, bits: u16, signed: bool) !Func {
            var f = Func.init("pair_safe_mul", target);
            errdefer f.deinit(alloc);
            try f.addRetType(alloc, .i64);
            const bb = try f.addBlock(alloc);
            const a_lo = try f.addBlockParam(alloc, bb, .i64);
            const a_hi = try f.addBlockParam(alloc, bb, .i64);
            const b_lo = try f.addBlockParam(alloc, bb, .i64);
            const b_hi = try f.addBlockParam(alloc, bb, .i64);
            const sel = try f.addBlockParam(alloc, bb, .i64);
            const res = try f.emitPairSafeMul(alloc, bb, a_lo, a_hi, b_lo, b_hi, bits, signed);
            const ovf64 = try f.appendInst(alloc, bb, .zext, .i64, .{ .un = .{ .a = res.ovf } });
            const c0 = try f.addIconst(alloc, bb, .i64, 0);
            const c1 = try f.addIconst(alloc, bb, .i64, 1);
            const is0 = try f.appendInst(alloc, bb, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = sel, .b = c0 } });
            const is1 = try f.appendInst(alloc, bb, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = sel, .b = c1 } });
            const hi_or_ovf = try f.appendInst(alloc, bb, .select, .i64, .{ .select = .{ .cond = is1, .t = res.hi, .f = ovf64 } });
            const out = try f.appendInst(alloc, bb, .select, .i64, .{ .select = .{ .cond = is0, .t = res.lo, .f = hi_or_ovf } });
            _ = try f.addRet(alloc, bb, &.{out});
            try verify_mod.verify(alloc, &f);
            return f;
        }
    }.build;

    // Unsigned u96 and u128 cases.
    inline for (.{ u96, u128 }) |T| {
        const bits: u16 = @bitSizeOf(T);
        var f = try buildFn(gpa, t64, bits, false);
        defer f.deinit(gpa);

        const max_v: T = std.math.maxInt(T);
        const half_lo: T = @as(T, 1) << (bits / 2);
        const cases = [_][2]T{
            .{ 0, 0 },
            .{ 0, max_v },
            .{ max_v, 0 },
            .{ 1, max_v },
            .{ max_v, 1 },
            .{ max_v, 2 }, // overflow
            .{ max_v, max_v }, // overflow
            .{ half_lo, half_lo - 1 }, // exact max? 2^half * (2^half - 1) = 2^bits - 2^half (fits!)
            .{ half_lo, half_lo }, // 2^bits (overflow by 1!)
            .{ (@as(T, 1) << 64) - 1, (@as(T, 1) << 31) }, // cross-term boundary
            .{ (@as(T, 1) << 64), (@as(T, 1) << (bits - 64)) - 1 }, // exact fit with a_hi != 0, b_hi != 0
            .{ (@as(T, 1) << 64), (@as(T, 1) << (bits - 64)) }, // overflow with a_hi != 0, b_hi != 0
            .{ 1_000_000_000, 123_456_789_012_345 },
        };
        for (cases) |pair| {
            const a = pair[0];
            const b = pair[1];
            const a128: u128 = a;
            const b128: u128 = b;
            const a_lo: u64 = @truncate(a128);
            const a_hi: u64 = @truncate(a128 >> 64);
            const b_lo: u64 = @truncate(b128);
            const b_hi: u64 = @truncate(b128 >> 64);
            const ovf_res = @mulWithOverflow(a, b);
            const exp_ovf: u64 = ovf_res[1];
            try testing.expect(eval_mod.EvalResult.eql(.{ .ok = exp_ovf }, eval_mod.evalSsaFunc(&f, &.{ a_lo, a_hi, b_lo, b_hi, 2 })));
            if (exp_ovf == 0) {
                const exp128: u128 = ovf_res[0];
                try testing.expect(eval_mod.EvalResult.eql(.{ .ok = @truncate(exp128) }, eval_mod.evalSsaFunc(&f, &.{ a_lo, a_hi, b_lo, b_hi, 0 })));
                try testing.expect(eval_mod.EvalResult.eql(.{ .ok = @truncate(exp128 >> 64) }, eval_mod.evalSsaFunc(&f, &.{ a_lo, a_hi, b_lo, b_hi, 1 })));
            }
        }

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var ir_mir = try a64_isel.select(gpa, &f, &cfg, .{});
        defer ir_mir.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &ir_mir.vfunc);
        defer alloc.deinit(gpa);
    }

    // Signed i96 and i128 cases.
    inline for (.{ i96, i128 }) |T| {
        const bits: u16 = @bitSizeOf(T);
        var f = try buildFn(gpa, t64, bits, true);
        defer f.deinit(gpa);

        const min_v: T = std.math.minInt(T);
        const max_v: T = std.math.maxInt(T);
        const neg_one_shift: T = -(@as(T, 1) << (bits - 2));
        const cases = [_][2]T{
            .{ 0, 0 },
            .{ 0, min_v },
            .{ min_v, 0 },
            .{ 0, max_v },
            .{ 1, min_v },
            .{ min_v, 1 },
            .{ -1, min_v }, // overflow: -MIN_INT
            .{ min_v, -1 }, // overflow: -MIN_INT
            .{ 1, max_v },
            .{ -1, max_v }, // -MAX_INT (fits!)
            .{ max_v, 2 }, // overflow
            .{ max_v, -2 }, // overflow (-2^bits + 2)
            .{ min_v, 2 }, // overflow
            .{ min_v, -2 }, // overflow
            .{ min_v, min_v }, // overflow
            .{ max_v, max_v }, // overflow
            .{ neg_one_shift, 4 }, // exactly MIN_INT (fits!)
            .{ neg_one_shift, -4 }, // exactly -MIN_INT (overflow!)
            .{ (@as(T, 1) << (bits - 2)) - 1, 2 }, // 2^(bits-1) - 2 (fits!)
            .{ (@as(T, 1) << 64), -1 },
            .{ -(@as(T, 1) << 64), -(@as(T, 1) << (bits - 66)) }, // negative * negative fits
            .{ -(@as(T, 1) << 64), (@as(T, 1) << (bits - 65)) }, // exact MIN_INT!
            .{ -(@as(T, 1) << 64) - 1, (@as(T, 1) << (bits - 65)) }, // overflow just past MIN_INT
            .{ -1_000_000_000, 123_456_789_012_345 },
            .{ -1_000_000_000, -123_456_789_012_345 },
        };
        for (cases) |pair| {
            const a = pair[0];
            const b = pair[1];
            const a128: u128 = @bitCast(@as(i128, a));
            const b128: u128 = @bitCast(@as(i128, b));
            const a_lo: u64 = @truncate(a128);
            const a_hi: u64 = @truncate(a128 >> 64);
            const b_lo: u64 = @truncate(b128);
            const b_hi: u64 = @truncate(b128 >> 64);
            const ovf_res = @mulWithOverflow(a, b);
            const exp_ovf: u64 = ovf_res[1];
            try testing.expect(eval_mod.EvalResult.eql(.{ .ok = exp_ovf }, eval_mod.evalSsaFunc(&f, &.{ a_lo, a_hi, b_lo, b_hi, 2 })));
            if (exp_ovf == 0) {
                const exp128: u128 = @bitCast(@as(i128, ovf_res[0]));
                try testing.expect(eval_mod.EvalResult.eql(.{ .ok = @truncate(exp128) }, eval_mod.evalSsaFunc(&f, &.{ a_lo, a_hi, b_lo, b_hi, 0 })));
                try testing.expect(eval_mod.EvalResult.eql(.{ .ok = @truncate(exp128 >> 64) }, eval_mod.evalSsaFunc(&f, &.{ a_lo, a_hi, b_lo, b_hi, 1 })));
            }
        }

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var ir_mir = try a64_isel.select(gpa, &f, &cfg, .{});
        defer ir_mir.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &ir_mir.vfunc);
        defer alloc.deinit(gpa);
    }
}

test "Phase 10: ret_addr verifies, passes optimizer passes, and selects on AArch64" {
    const gpa = testing.allocator;

    var f = Func.init("p10_ret_addr", .{});
    defer f.deinit(gpa);
    try f.addRetType(gpa, .ptr);

    const bb0 = try f.addBlock(gpa);
    const ra = try f.appendInst(gpa, bb0, .ret_addr, .ptr, .{ .none = {} });
    _ = try f.addRet(gpa, bb0, &.{ra});

    try verify_mod.verify(gpa, &f);

    var cfg = try Cfg.compute(gpa, &f);
    defer cfg.deinit(gpa);
    _ = try gvn.run(gpa, &f, &cfg);
    try verify_mod.verify(gpa, &f);

    var ir_mir = try a64_isel.select(gpa, &f, &cfg, .{});
    defer ir_mir.deinit(gpa);
    var alloc = try regalloc.allocate(gpa, &ir_mir.vfunc);
    defer alloc.deinit(gpa);
    try testing.expect(!ir_mir.has_calls);

    // Rejects wrong result type.
    var bad = Func.init("p10_ret_addr_bad_ty", .{});
    defer bad.deinit(gpa);
    try bad.addRetType(gpa, .i64);
    const b0 = try bad.addBlock(gpa);
    const bad_ra = try bad.appendInst(gpa, b0, .ret_addr, .i64, .{ .none = {} });
    _ = try bad.addRet(gpa, b0, &.{bad_ra});
    try testing.expectError(error.TypeMismatch, verify_mod.verify(gpa, &bad));
}

test "phase 11: aarch64 ptr atomic_rmw, atomic_cmpxchg, and atomic load/store" {
    const gpa = testing.allocator;
    const t64: TargetConfig = .{ .ptr_bits = 64, .endian = .little };

    // 1. `.ptr` `atomic_rmw` with `.xchg` verifies and selects cleanly.
    {
        var f = Func.init("p11_atomic_rmw_ptr_xchg", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .ptr);
        const bb = try f.addBlock(gpa);
        const ptr = try f.addBlockParam(gpa, bb, .ptr);
        const val = try f.addBlockParam(gpa, bb, .ptr);
        var flags = ir.MemFlags.fromAlign(8);
        flags.is_atomic = true;
        const old = try f.appendInst(gpa, bb, .atomic_rmw, .ptr, .{
            .atomic_rmw = .{ .op = .xchg, .flags = flags, .ptr = ptr, .val = val },
        });
        _ = try f.addRet(gpa, bb, &.{old});
        try verify_mod.verify(gpa, &f);

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var ir_mir = try a64_isel.select(gpa, &f, &cfg, .{});
        defer ir_mir.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &ir_mir.vfunc);
        defer alloc.deinit(gpa);
    }

    // 2. Non-`.xchg` `atomic_rmw` ops on `.ptr` must be rejected by both `verify` and `a64_isel`.
    const non_xchg_ops = [_]ir.AtomicRmwOp{
        .add, .sub, .bit_and, .bit_nand, .bit_or, .bit_xor, .max_s, .min_s, .max_u, .min_u,
    };
    for (non_xchg_ops) |op| {
        var f = Func.init("p11_atomic_rmw_ptr_bad_op", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .ptr);
        const bb = try f.addBlock(gpa);
        const ptr = try f.addBlockParam(gpa, bb, .ptr);
        const val = try f.addBlockParam(gpa, bb, .ptr);
        var flags = ir.MemFlags.fromAlign(8);
        flags.is_atomic = true;
        const old = try f.appendInst(gpa, bb, .atomic_rmw, .ptr, .{
            .atomic_rmw = .{ .op = op, .flags = flags, .ptr = ptr, .val = val },
        });
        _ = try f.addRet(gpa, bb, &.{old});
        try testing.expectError(error.TypeMismatch, verify_mod.verify(gpa, &f));

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        try testing.expectError(error.Unsupported, a64_isel.select(gpa, &f, &cfg, .{}));
    }

    // 3. `.ptr` `atomic_cmpxchg` (strong and weak) verifies and selects cleanly.
    for ([_]bool{ false, true }) |is_weak| {
        var f = Func.init("p11_atomic_cmpxchg_ptr", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .ptr);
        const bb = try f.addBlock(gpa);
        const ptr = try f.addBlockParam(gpa, bb, .ptr);
        const exp = try f.addBlockParam(gpa, bb, .ptr);
        const new_val = try f.addBlockParam(gpa, bb, .ptr);
        var flags = ir.MemFlags.fromAlign(8);
        flags.is_atomic = true;
        const old = try f.appendInst(gpa, bb, .atomic_cmpxchg, .ptr, .{
            .atomic_cmpxchg = .{
                .is_weak = is_weak,
                .flags = flags,
                .ptr = ptr,
                .expected = exp,
                .new_val = new_val,
            },
        });
        _ = try f.addRet(gpa, bb, &.{old});
        try verify_mod.verify(gpa, &f);

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var ir_mir = try a64_isel.select(gpa, &f, &cfg, .{});
        defer ir_mir.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &ir_mir.vfunc);
        defer alloc.deinit(gpa);
    }

    // 4. `.ptr` atomic `load` and `store` (8B-aligned) verify and select cleanly; under-aligned fails isel.
    {
        var f = Func.init("p11_atomic_ldst_ptr", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .ptr);
        const bb = try f.addBlock(gpa);
        const ptr = try f.addBlockParam(gpa, bb, .ptr);
        const val = try f.addBlockParam(gpa, bb, .ptr);
        var flags = ir.MemFlags.fromAlign(8);
        flags.is_atomic = true;
        _ = try f.appendInst(gpa, bb, .store, .void, .{
            .store = .{ .ptr = ptr, .val = val, .off = 0, .flags = flags },
        });
        const loaded = try f.appendInst(gpa, bb, .load, .ptr, .{
            .load = .{ .ptr = ptr, .off = 0, .flags = flags },
        });
        _ = try f.addRet(gpa, bb, &.{loaded});
        try verify_mod.verify(gpa, &f);

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var ir_mir = try a64_isel.select(gpa, &f, &cfg, .{});
        defer ir_mir.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &ir_mir.vfunc);
        defer alloc.deinit(gpa);
    }
    {
        var f = Func.init("p11_atomic_load_ptr_unaligned", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .ptr);
        const bb = try f.addBlock(gpa);
        const ptr = try f.addBlockParam(gpa, bb, .ptr);
        var flags = ir.MemFlags.fromAlign(4);
        flags.is_atomic = true;
        const loaded = try f.appendInst(gpa, bb, .load, .ptr, .{
            .load = .{ .ptr = ptr, .off = 0, .flags = flags },
        });
        _ = try f.addRet(gpa, bb, &.{loaded});
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        try testing.expectError(error.Unsupported, a64_isel.select(gpa, &f, &cfg, .{}));
    }
    {
        var f = Func.init("p11_atomic_store_ptr_unaligned", t64);
        defer f.deinit(gpa);
        const bb = try f.addBlock(gpa);
        const ptr = try f.addBlockParam(gpa, bb, .ptr);
        const val = try f.addBlockParam(gpa, bb, .ptr);
        var flags = ir.MemFlags.fromAlign(4);
        flags.is_atomic = true;
        _ = try f.appendInst(gpa, bb, .store, .void, .{
            .store = .{ .ptr = ptr, .val = val, .off = 0, .flags = flags },
        });
        _ = try f.addRet(gpa, bb, &.{});
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        try testing.expectError(error.Unsupported, a64_isel.select(gpa, &f, &cfg, .{}));
    }
}

test "Phase 12 AArch64: atomic i1 load via i8+trunc, sym_addr nav, and Darwin vararg stack slot" {
    const gpa = testing.allocator;
    const t64: ir.TargetConfig = .{ .ptr_bits = 64, .endian = .little };

    // 1. Atomic `i1` load lowers as atomic `.i8` load followed by `.trunc` to `.i1`.
    {
        var f = Func.init("p12_atomic_load_i1", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i1);
        const bb = try f.addBlock(gpa);
        const ptr = try f.addBlockParam(gpa, bb, .ptr);
        var flags = ir.MemFlags.fromAlign(1);
        flags.is_atomic = true;
        const ld = try f.appendInst(gpa, bb, .load, .i8, .{
            .load = .{ .ptr = ptr, .off = 0, .flags = flags },
        });
        const tr = try f.appendInst(gpa, bb, .trunc, .i1, .{
            .un = .{ .a = ld },
        });
        _ = try f.addRet(gpa, bb, &.{tr});
        try verify_mod.verify(gpa, &f);

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var ir_mir = try a64_isel.select(gpa, &f, &cfg, .{});
        defer ir_mir.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &ir_mir.vfunc);
        defer alloc.deinit(gpa);
    }

    // 2. `.sym_addr` with `.kind = .nav` (used by `.runtime_nav_ptr`).
    {
        var f = Func.init("p12_runtime_nav_ptr", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .ptr);
        const bb = try f.addBlock(gpa);
        const addr = try f.appendInst(gpa, bb, .sym_addr, .ptr, .{
            .sym = .{ .kind = .nav, .id = 7 },
        });
        _ = try f.addRet(gpa, bb, &.{addr});
        try verify_mod.verify(gpa, &f);

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var ir_mir = try a64_isel.select(gpa, &f, &cfg, .{});
        defer ir_mir.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &ir_mir.vfunc);
        defer alloc.deinit(gpa);
    }

    // 3. Darwin AArch64 vararg call places variadic args in 8-byte aligned 8-byte stack slots,
    //    extending 32-bit `i32`/`u32` and odd-width `u24` (masked) to full `.i64` before storing.
    {
        var f = Func.init("p12_darwin_vararg_call", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);
        const bb = try f.addBlock(gpa);
        const fd = try f.addBlockParam(gpa, bb, .i32);
        const cmd = try f.addBlockParam(gpa, bb, .i32);
        const arg_s32 = try f.addBlockParam(gpa, bb, .i32);
        const arg_u32 = try f.addBlockParam(gpa, bb, .i32);
        const arg_u24 = try f.addBlockParam(gpa, bb, .i32);
        const arg_u64 = try f.addBlockParam(gpa, bb, .i64);

        const slot0 = try f.appendInst(gpa, bb, .call_arg_addr, .ptr, .{ .param_index = 0 });
        const ext_s32 = try f.appendInst(gpa, bb, .sext, .i64, .{ .un = .{ .a = arg_s32 } });
        _ = try f.appendInst(gpa, bb, .store, .void, .{
            .store = .{ .ptr = slot0, .val = ext_s32, .off = 0, .flags = ir.MemFlags.fromAlign(8) },
        });

        const slot1 = try f.appendInst(gpa, bb, .call_arg_addr, .ptr, .{ .param_index = 8 });
        const ext_u32 = try f.appendInst(gpa, bb, .zext, .i64, .{ .un = .{ .a = arg_u32 } });
        _ = try f.appendInst(gpa, bb, .store, .void, .{
            .store = .{ .ptr = slot1, .val = ext_u32, .off = 0, .flags = ir.MemFlags.fromAlign(8) },
        });

        const slot2 = try f.appendInst(gpa, bb, .call_arg_addr, .ptr, .{ .param_index = 16 });
        const mask24 = try f.addIconst(gpa, bb, .i32, 0x00ff_ffff);
        const masked_u24 = try f.appendInst(gpa, bb, .bit_and, .i32, .{ .bin = .{ .a = arg_u24, .b = mask24 } });
        const ext_u24 = try f.appendInst(gpa, bb, .zext, .i64, .{ .un = .{ .a = masked_u24 } });
        _ = try f.appendInst(gpa, bb, .store, .void, .{
            .store = .{ .ptr = slot2, .val = ext_u24, .off = 0, .flags = ir.MemFlags.fromAlign(8) },
        });

        const slot3 = try f.appendInst(gpa, bb, .call_arg_addr, .ptr, .{ .param_index = 24 });
        _ = try f.appendInst(gpa, bb, .store, .void, .{
            .store = .{ .ptr = slot3, .val = arg_u64, .off = 0, .flags = ir.MemFlags.fromAlign(8) },
        });

        const call = try f.addCall(gpa, bb, .i32, .nav, 9, 0, &.{ fd, cmd });
        f.call_stack_bytes = 32;
        f.call_stack_align = 8;
        _ = try f.addRet(gpa, bb, &.{call});
        try verify_mod.verify(gpa, &f);

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var ir_mir = try a64_isel.select(gpa, &f, &cfg, .{});
        defer ir_mir.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &ir_mir.vfunc);
        defer alloc.deinit(gpa);
    }
}

test "Phase 13 AArch64: atomic i1 store via zext+stlrb and odd-width unsigned saturating ops" {
    const gpa = testing.allocator;
    const t64: ir.TargetConfig = .{ .ptr_bits = 64, .endian = .little };

    // 1. Atomic `i1` store lowers as `.zext` to `.i8` followed by atomic `.i8` `.store`.
    {
        var f = Func.init("p13_atomic_store_i1", t64);
        defer f.deinit(gpa);
        const bb = try f.addBlock(gpa);
        const ptr = try f.addBlockParam(gpa, bb, .ptr);
        const val = try f.addBlockParam(gpa, bb, .i1);
        var flags = ir.MemFlags.fromAlign(1);
        flags.is_atomic = true;
        const ext = try f.appendInst(gpa, bb, .zext, .i8, .{
            .un = .{ .a = val },
        });
        _ = try f.appendInst(gpa, bb, .store, .void, .{
            .store = .{ .ptr = ptr, .val = ext, .off = 0, .flags = flags },
        });
        _ = try f.addRet(gpa, bb, &.{});
        try verify_mod.verify(gpa, &f);

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var ir_mir = try a64_isel.select(gpa, &f, &cfg, .{});
        defer ir_mir.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &ir_mir.vfunc);
        defer alloc.deinit(gpa);
    }

    // 2. Odd-width unsigned `sub_sat` / `add_sat` on `u13` (held in `.i16`).
    {
        var f = Func.init("p13_sat_odd_u13", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i16);
        const bb = try f.addBlock(gpa);
        const raw_a = try f.addBlockParam(gpa, bb, .i16);
        const raw_b = try f.addBlockParam(gpa, bb, .i16);
        const mask13 = try f.addIconst(gpa, bb, .i16, 0x1fff);
        const a = try f.appendInst(gpa, bb, .bit_and, .i16, .{ .bin = .{ .a = raw_a, .b = mask13 } });
        const b = try f.appendInst(gpa, bb, .bit_and, .i16, .{ .bin = .{ .a = raw_b, .b = mask13 } });
        const d = try f.appendInst(gpa, bb, .sub, .i16, .{ .bin = .{ .a = a, .b = b } });
        const under = try f.appendInst(gpa, bb, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = a, .b = b } });
        const zero = try f.addIconst(gpa, bb, .i16, 0);
        const sub_sat = try f.appendInst(gpa, bb, .select, .i16, .{ .select = .{ .cond = under, .t = zero, .f = d } });
        const s = try f.appendInst(gpa, bb, .add, .i16, .{ .bin = .{ .a = sub_sat, .b = b } });
        const over = try f.appendInst(gpa, bb, .icmp, .i1, .{ .icmp = .{ .cond = .ugt, .a = s, .b = mask13 } });
        const add_sat = try f.appendInst(gpa, bb, .select, .i16, .{ .select = .{ .cond = over, .t = mask13, .f = s } });
        _ = try f.addRet(gpa, bb, &.{add_sat});
        try verify_mod.verify(gpa, &f);

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var ir_mir = try a64_isel.select(gpa, &f, &cfg, .{});
        defer ir_mir.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &ir_mir.vfunc);
        defer alloc.deinit(gpa);
    }

    // 3. Odd-width unsigned `mul_sat` on `u45` (held in `.i64`).
    {
        var f = Func.init("p13_mul_sat_odd_u45", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb = try f.addBlock(gpa);
        const raw_a = try f.addBlockParam(gpa, bb, .i64);
        const raw_b = try f.addBlockParam(gpa, bb, .i64);
        const mask45: u64 = (@as(u64, 1) << 45) - 1;
        const max_c = try f.addIconst(gpa, bb, .i64, mask45);
        const a = try f.appendInst(gpa, bb, .bit_and, .i64, .{ .bin = .{ .a = raw_a, .b = max_c } });
        const b = try f.appendInst(gpa, bb, .bit_and, .i64, .{ .bin = .{ .a = raw_b, .b = max_c } });
        const p = try f.appendInst(gpa, bb, .mul, .i64, .{ .bin = .{ .a = a, .b = b } });
        const hi = try f.appendInst(gpa, bb, .mul_hi_u, .i64, .{ .bin = .{ .a = a, .b = b } });
        const zero = try f.addIconst(gpa, bb, .i64, 0);
        const hi_ovf = try f.appendInst(gpa, bb, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = hi, .b = zero } });
        const lo_ovf = try f.appendInst(gpa, bb, .icmp, .i1, .{ .icmp = .{ .cond = .ugt, .a = p, .b = max_c } });
        const ovf = try f.appendInst(gpa, bb, .bit_or, .i1, .{ .bin = .{ .a = hi_ovf, .b = lo_ovf } });
        const mul_sat = try f.appendInst(gpa, bb, .select, .i64, .{ .select = .{ .cond = ovf, .t = max_c, .f = p } });
        _ = try f.addRet(gpa, bb, &.{mul_sat});
        try verify_mod.verify(gpa, &f);

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var ir_mir = try a64_isel.select(gpa, &f, &cfg, .{});
        defer ir_mir.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &ir_mir.vfunc);
        defer alloc.deinit(gpa);
    }
}

test "Phase 14 AArch64: odd-width unsigned add_safe and sub_safe (u7, u13, u45)" {
    const gpa = testing.allocator;
    const t64: ir.TargetConfig = .{ .ptr_bits = 64, .endian = .little };

    const Case = struct {
        name: []const u8,
        sty: ir.ScalarType,
        bits: u6,
        dirty_mask: u64,
    };
    const cases = [_]Case{
        .{ .name = "u7", .sty = .i8, .bits = 7, .dirty_mask = 0x80 },
        .{ .name = "u13", .sty = .i16, .bits = 13, .dirty_mask = 0xE000 },
        .{ .name = "u45", .sty = .i64, .bits = 45, .dirty_mask = 0xFFFF_E000_0000_0000 },
    };

    for (cases) |c| {
        const all_ones: u64 = (@as(u64, 1) << c.bits) - 1;

        // add_safe: mask a and b, s = a + b, ovf = s >u all_ones, br_if ovf, trap_bb, ok_bb
        {
            var f = Func.init("p14_add_safe_odd", t64);
            defer f.deinit(gpa);
            try f.addRetType(gpa, c.sty);
            const bb = try f.addBlock(gpa);
            const raw_a = try f.addBlockParam(gpa, bb, c.sty);
            const raw_b = try f.addBlockParam(gpa, bb, c.sty);
            const mask_c = try f.addIconst(gpa, bb, c.sty, all_ones);
            const a = try f.appendInst(gpa, bb, .bit_and, c.sty, .{ .bin = .{ .a = raw_a, .b = mask_c } });
            const b = try f.appendInst(gpa, bb, .bit_and, c.sty, .{ .bin = .{ .a = raw_b, .b = mask_c } });
            const s = try f.appendInst(gpa, bb, .add, c.sty, .{ .bin = .{ .a = a, .b = b } });
            const ovf = try f.appendInst(gpa, bb, .icmp, .i1, .{ .icmp = .{ .cond = .ugt, .a = s, .b = mask_c } });
            const trap_bb = try f.addBlock(gpa);
            const ok_bb = try f.addBlock(gpa);
            _ = try f.addBrIf(gpa, bb, ovf, trap_bb, &.{}, ok_bb, &.{});
            _ = try f.appendInst(gpa, trap_bb, .trap, .void, .{ .none = {} });
            _ = try f.addRet(gpa, ok_bb, &.{s});
            try verify_mod.verify(gpa, &f);

            // Exact boundary fit (clean operands)
            try testing.expect(eval_mod.EvalResult.eql(.{ .ok = all_ones }, eval_mod.evalSsaFunc(&f, &.{ all_ones - 1, 1 })));
            try testing.expect(eval_mod.EvalResult.eql(.{ .ok = all_ones }, eval_mod.evalSsaFunc(&f, &.{ all_ones, 0 })));
            // Dirty upper bits ignored
            try testing.expect(eval_mod.EvalResult.eql(.{ .ok = 5 }, eval_mod.evalSsaFunc(&f, &.{ 2 | c.dirty_mask, 3 | c.dirty_mask })));
            try testing.expect(eval_mod.EvalResult.eql(.{ .ok = all_ones }, eval_mod.evalSsaFunc(&f, &.{ (all_ones - 1) | c.dirty_mask, 1 | c.dirty_mask })));
            // Overflow traps (both clean and dirty operands)
            try testing.expect(eval_mod.evalSsaFunc(&f, &.{ all_ones, 1 }) == .trapped);
            try testing.expect(eval_mod.evalSsaFunc(&f, &.{ all_ones, all_ones }) == .trapped);
            try testing.expect(eval_mod.evalSsaFunc(&f, &.{ all_ones | c.dirty_mask, 1 | c.dirty_mask }) == .trapped);

            var cfg = try Cfg.compute(gpa, &f);
            defer cfg.deinit(gpa);
            var ir_mir = try a64_isel.select(gpa, &f, &cfg, .{});
            defer ir_mir.deinit(gpa);
            var alloc = try regalloc.allocate(gpa, &ir_mir.vfunc);
            defer alloc.deinit(gpa);
        }

        // sub_safe: mask a and b, s = a - b, ovf = a <u b, br_if ovf, trap_bb, ok_bb
        {
            var f = Func.init("p14_sub_safe_odd", t64);
            defer f.deinit(gpa);
            try f.addRetType(gpa, c.sty);
            const bb = try f.addBlock(gpa);
            const raw_a = try f.addBlockParam(gpa, bb, c.sty);
            const raw_b = try f.addBlockParam(gpa, bb, c.sty);
            const mask_c = try f.addIconst(gpa, bb, c.sty, all_ones);
            const a = try f.appendInst(gpa, bb, .bit_and, c.sty, .{ .bin = .{ .a = raw_a, .b = mask_c } });
            const b = try f.appendInst(gpa, bb, .bit_and, c.sty, .{ .bin = .{ .a = raw_b, .b = mask_c } });
            const s = try f.appendInst(gpa, bb, .sub, c.sty, .{ .bin = .{ .a = a, .b = b } });
            const ovf = try f.appendInst(gpa, bb, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = a, .b = b } });
            const trap_bb = try f.addBlock(gpa);
            const ok_bb = try f.addBlock(gpa);
            _ = try f.addBrIf(gpa, bb, ovf, trap_bb, &.{}, ok_bb, &.{});
            _ = try f.appendInst(gpa, trap_bb, .trap, .void, .{ .none = {} });
            _ = try f.addRet(gpa, ok_bb, &.{s});
            try verify_mod.verify(gpa, &f);

            // Exact boundary fit (clean operands)
            try testing.expect(eval_mod.EvalResult.eql(.{ .ok = 0 }, eval_mod.evalSsaFunc(&f, &.{ 0, 0 })));
            try testing.expect(eval_mod.EvalResult.eql(.{ .ok = 0 }, eval_mod.evalSsaFunc(&f, &.{ all_ones, all_ones })));
            try testing.expect(eval_mod.EvalResult.eql(.{ .ok = all_ones }, eval_mod.evalSsaFunc(&f, &.{ all_ones, 0 })));
            // Dirty upper bits ignored
            try testing.expect(eval_mod.EvalResult.eql(.{ .ok = 4 }, eval_mod.evalSsaFunc(&f, &.{ 7 | c.dirty_mask, 3 | c.dirty_mask })));
            try testing.expect(eval_mod.EvalResult.eql(.{ .ok = 0 }, eval_mod.evalSsaFunc(&f, &.{ 5 | c.dirty_mask, 5 })));
            // Underflow traps (both clean and dirty operands)
            try testing.expect(eval_mod.evalSsaFunc(&f, &.{ 0, 1 }) == .trapped);
            try testing.expect(eval_mod.evalSsaFunc(&f, &.{ all_ones - 1, all_ones }) == .trapped);
            try testing.expect(eval_mod.evalSsaFunc(&f, &.{ 2 | c.dirty_mask, 3 }) == .trapped);

            var cfg = try Cfg.compute(gpa, &f);
            defer cfg.deinit(gpa);
            var ir_mir = try a64_isel.select(gpa, &f, &cfg, .{});
            defer ir_mir.deinit(gpa);
            var alloc = try regalloc.allocate(gpa, &ir_mir.vfunc);
            defer alloc.deinit(gpa);
        }
    }
}

test "Phase 15 AArch64: auto pair split across x7 and stack" {
    const gpa = testing.allocator;
    const t64: ir.TargetConfig = .{ .ptr_bits = 64, .endian = .little };
    const A64Op = a64_isel.A64Op;

    const emitChunkedCopy = struct {
        fn run(
            f: *Func,
            alloc_gpa: std.mem.Allocator,
            bb: ir.BlockId,
            dst_ptr: ir.InstId,
            src_ptr: ir.InstId,
            size: u64,
            dst_align: u8,
            src_align: u8,
        ) !struct { bytes: u64, last_val: ir.InstId } {
            var off: u64 = 0;
            var last_val: ir.InstId = undefined;
            while (off < size) {
                const rem = size - off;
                const chunk: u64, const sty: ir.ScalarType = if (rem >= 8)
                    .{ 8, .i64 }
                else if (rem >= 4)
                    .{ 4, .i32 }
                else if (rem >= 2)
                    .{ 2, .i16 }
                else
                    .{ 1, .i8 };
                const off_i32: i32 = @intCast(off);
                const v = try f.appendInst(alloc_gpa, bb, .load, sty, .{
                    .load = .{ .ptr = src_ptr, .off = off_i32, .flags = ir.MemFlags.fromAlign(src_align) },
                });
                _ = try f.appendInst(alloc_gpa, bb, .store, .void, .{
                    .store = .{ .ptr = dst_ptr, .val = v, .off = off_i32, .flags = ir.MemFlags.fromAlign(dst_align) },
                });
                last_val = v;
                off += chunk;
            }
            return .{ .bytes = off, .last_val = last_val };
        }
    }.run;

    // Cover every split aggregate size 9..16 (hi_size = 1..8), including odd byte counts.
    var abi_size: u64 = 9;
    while (abi_size <= 16) : (abi_size += 1) {
        const hi_size: u64 = abi_size - 8;

        // Callee shape: x0..x6 (7 GP params), x7 (part 0, 8B),
        // arg_addr(0) (part 1, `hi_size` bytes copied strictly within `abi_size`).
        var callee = Func.init("p15_pair_split_callee", t64);
        defer callee.deinit(gpa);
        callee.abi_cc = .auto;
        try callee.addRetType(gpa, .i64);
        const bb = try callee.addBlock(gpa);
        var i: usize = 0;
        while (i < 7) : (i += 1) {
            _ = try callee.addBlockParam(gpa, bb, .i64);
        }
        const lo = try callee.addBlockParam(gpa, bb, .i64);
        const hi_ptr = try callee.appendInst(gpa, bb, .arg_addr, .ptr, .{ .param_index = 0 });
        const slot = try callee.addSlot(gpa, .{ .size = @intCast(abi_size), .alignment = 8 });
        const slot_ptr = try callee.appendInst(gpa, bb, .stack_addr, .ptr, .{ .slot_off = .{ .slot = slot, .off = 0 } });
        _ = try callee.appendInst(gpa, bb, .store, .void, .{
            .store = .{ .ptr = slot_ptr, .val = lo, .off = 0, .flags = ir.MemFlags.fromAlign(8) },
        });
        const eight = try callee.addIconst(gpa, bb, .i64, 8);
        const hi_dst = try callee.appendInst(gpa, bb, .ptr_add, .ptr, .{
            .bin = .{ .a = slot_ptr, .b = eight },
        });
        const callee_copy = try emitChunkedCopy(&callee, gpa, bb, hi_dst, hi_ptr, hi_size, 1, 1);
        try testing.expectEqual(hi_size, callee_copy.bytes);

        const ret_lo = try callee.appendInst(gpa, bb, .load, .i64, .{
            .load = .{ .ptr = slot_ptr, .off = 0, .flags = ir.MemFlags.fromAlign(8) },
        });
        const tail_sty = callee.instPtr(callee_copy.last_val).ty;
        const ret_hi = try callee.appendInst(gpa, bb, .load, tail_sty, .{
            .load = .{ .ptr = hi_dst, .off = @intCast(hi_size - (switch (tail_sty) {
                .i64 => @as(u64, 8),
                .i32 => 4,
                .i16 => 2,
                .i8 => 1,
                else => unreachable,
            })), .flags = ir.MemFlags.fromAlign(1) },
        });
        const ret_hi64 = if (tail_sty == .i64)
            ret_hi
        else
            try callee.appendInst(gpa, bb, .zext, .i64, .{ .un = .{ .a = ret_hi } });
        const sum = try callee.appendInst(gpa, bb, .add, .i64, .{ .bin = .{ .a = ret_lo, .b = ret_hi64 } });
        _ = try callee.addRet(gpa, bb, &.{sum});
        try verify_mod.verify(gpa, &callee);

        var callee_cfg = try Cfg.compute(gpa, &callee);
        defer callee_cfg.deinit(gpa);
        var callee_mir = try a64_isel.select(gpa, &callee, &callee_cfg, .{});
        defer callee_mir.deinit(gpa);
        var callee_alloc = try regalloc.allocate(gpa, &callee_mir.vfunc);
        defer callee_alloc.deinit(gpa);

        // Assert ISel + regalloc actually bind param 7 (`lo`) to x7 and incoming part 1 to offset 0.
        var saw_entry_args = false;
        var saw_arg_addr = false;
        for (callee_mir.vfunc.insts.items) |mi| {
            const op: A64Op = @fromBackingInt(@intCast(mi.arch_op));
            if (op == .entry_args) {
                saw_entry_args = true;
                try testing.expectEqual(@as(usize, 8), mi.operands.len);
                const op7 = callee_mir.vfunc.operands.items[mi.operands.start + 7];
                try testing.expect(op7.constraint == .fixed and op7.constraint.fixed == a64_target.gp.x7);
                try testing.expectEqual(a64_target.gp.x7, callee_alloc.operand_regs[mi.operands.start + 7]);
            } else if (op == .arg_addr) {
                saw_arg_addr = true;
                try testing.expectEqual(@as(u32, 0), mi.payload);
            }
        }
        try testing.expect(saw_entry_args);
        try testing.expect(saw_arg_addr);

        // Caller shape: passes x0..x6 + split part 0 in x7 + part 1 (`hi_size` bytes)
        // at `call_arg_addr(0)`.
        var caller = Func.init("p15_pair_split_caller", t64);
        defer caller.deinit(gpa);
        caller.abi_cc = .auto;
        try caller.addRetType(gpa, .i64);
        const cbb = try caller.addBlock(gpa);
        const src_slot = try caller.addSlot(gpa, .{ .size = @intCast(abi_size), .alignment = 8 });
        const src_ptr = try caller.appendInst(gpa, cbb, .stack_addr, .ptr, .{ .slot_off = .{ .slot = src_slot, .off = 0 } });
        const lo_val = try caller.appendInst(gpa, cbb, .load, .i64, .{
            .load = .{ .ptr = src_ptr, .off = 0, .flags = ir.MemFlags.fromAlign(8) },
        });
        const hi_dst_arg = try caller.appendInst(gpa, cbb, .call_arg_addr, .ptr, .{ .param_index = 0 });
        const c_eight = try caller.addIconst(gpa, cbb, .i64, 8);
        const hi_src = try caller.appendInst(gpa, cbb, .ptr_add, .ptr, .{
            .bin = .{ .a = src_ptr, .b = c_eight },
        });
        const caller_copy = try emitChunkedCopy(&caller, gpa, cbb, hi_dst_arg, hi_src, hi_size, 1, 1);
        try testing.expectEqual(hi_size, caller_copy.bytes);

        var call_args: [8]ir.InstId = undefined;
        for (0..7) |k| call_args[k] = try caller.addIconst(gpa, cbb, .i64, k);
        call_args[7] = lo_val;
        const res = try caller.addCall(gpa, cbb, .i64, .nav, 1, 0, &call_args);
        caller.call_stack_bytes = @intCast(hi_size);
        caller.call_stack_align = 8;
        _ = try caller.addRet(gpa, cbb, &.{res});
        try verify_mod.verify(gpa, &caller);

        var caller_cfg = try Cfg.compute(gpa, &caller);
        defer caller_cfg.deinit(gpa);
        var caller_mir = try a64_isel.select(gpa, &caller, &caller_cfg, .{});
        defer caller_mir.deinit(gpa);
        var caller_alloc = try regalloc.allocate(gpa, &caller_mir.vfunc);
        defer caller_alloc.deinit(gpa);

        // Assert ISel + regalloc actually pass arg 7 (`lo`) in x7 and outgoing part 1 at offset 0.
        var saw_call_arg_addr = false;
        var saw_call = false;
        for (caller_mir.vfunc.insts.items) |mi| {
            const op: A64Op = @fromBackingInt(@intCast(mi.arch_op));
            if (op == .call_arg_addr) {
                saw_call_arg_addr = true;
                try testing.expectEqual(@as(u32, 0), mi.payload);
            } else if (op == .call_direct) {
                saw_call = true;
                var fixed_x7_uses: usize = 0;
                for (0..mi.operands.len) |oi| {
                    const oper = caller_mir.vfunc.operands.items[mi.operands.start + oi];
                    if (oper.kind == .use and oper.constraint == .fixed and oper.constraint.fixed == a64_target.gp.x7) {
                        try testing.expectEqual(a64_target.gp.x7, caller_alloc.operand_regs[mi.operands.start + oi]);
                        fixed_x7_uses += 1;
                    }
                }
                try testing.expectEqual(@as(usize, 1), fixed_x7_uses);
            }
        }
        try testing.expect(saw_call_arg_addr);
        try testing.expect(saw_call);
    }
}

test "Phase 16 AArch64: memmove and slice_ty" {
    const gpa = testing.allocator;
    const t64: ir.TargetConfig = .{ .ptr_bits = 64, .endian = .little };
    const A64Op = a64_isel.A64Op;

    // 1. Variable-length `.memmove` verifies cleanly, lowers through AArch64 ISel + regalloc,
    //    and reserves x9/x10/x11 as emitter-owned loop temps.
    {
        var f = Func.init("p16_memmove_var", t64);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const dst = try f.addBlockParam(gpa, bb0, .ptr);
        const src = try f.addBlockParam(gpa, bb0, .ptr);
        const len = try f.addBlockParam(gpa, bb0, .i64);
        _ = try f.appendInst(gpa, bb0, .memmove, .void, .{ .mem_op = .{
            .dst = dst,
            .src_or_byte = src,
            .len = len,
            .flags = ir.MemFlags.fromAlign(1),
        } });
        _ = try f.addRet(gpa, bb0, &.{});
        try verify_mod.verify(gpa, &f);

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);

        const want_clobber = a64_target.gp.x9.mask() | a64_target.gp.x10.mask() | a64_target.gp.x11.mask();
        var saw_memmove = false;
        for (isel_res.vfunc.insts.items) |mi| {
            const op: A64Op = @fromBackingInt(@intCast(mi.arch_op));
            if (op == .memmove) {
                saw_memmove = true;
                try testing.expectEqual(want_clobber, mi.clobbers_gp);
                try testing.expectEqual(@as(usize, 3), mi.operands.len);
                // Operands must never be allocated to clobbered loop temps.
                for (0..mi.operands.len) |oi| {
                    const pr = alloc.operand_regs[mi.operands.start + oi];
                    try testing.expect((want_clobber & pr.mask()) == 0);
                }
            }
        }
        try testing.expect(saw_memmove);
    }

    // 1b. Constant-length `.memmove` preserves the exact byte count imm64, reserves
    //     x9/x10/x11 as clobbers, and assigns non-aliasing operand registers.
    {
        var f = Func.init("p16_memmove_const", t64);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const dst = try f.addBlockParam(gpa, bb0, .ptr);
        const src = try f.addBlockParam(gpa, bb0, .ptr);
        const const_len: u64 = 17;
        const len_c = try f.addIconst(gpa, bb0, .i64, const_len);
        _ = try f.appendInst(gpa, bb0, .memmove, .void, .{ .mem_op = .{
            .dst = dst,
            .src_or_byte = src,
            .len = len_c,
            .flags = ir.MemFlags.fromAlign(1),
        } });
        _ = try f.addRet(gpa, bb0, &.{});
        try verify_mod.verify(gpa, &f);

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);

        // Small constant `memmove` (17B <= 64B) unrolls straight-line with 2 operands and 0 GP clobbers.
        var saw_memmove = false;
        for (isel_res.vfunc.insts.items) |mi| {
            const op: A64Op = @fromBackingInt(@intCast(mi.arch_op));
            if (op == .memmove) {
                saw_memmove = true;
                try testing.expectEqual(@as(u64, 0), mi.clobbers_gp);
                try testing.expectEqual(@as(usize, 2), mi.operands.len);
                try testing.expectEqual(@as(?u32, 17), isel_res.bulk_mem_ops.items[mi.payload].const_len);
                const r0 = alloc.operand_regs[mi.operands.start + 0];
                const r1 = alloc.operand_regs[mi.operands.start + 1];
                try testing.expect(r0 != r1);
            }
        }
        try testing.expect(saw_memmove);

        // Large constant `memmove` (128B > 64B) uses dynamic loop with 3 operands and `x9|x10|x11` clobbers.
        var f_lg = Func.init("p16_memmove_lg", t64);
        defer f_lg.deinit(gpa);
        const bb_lg = try f_lg.addBlock(gpa);
        const dst_lg = try f_lg.addBlockParam(gpa, bb_lg, .ptr);
        const src_lg = try f_lg.addBlockParam(gpa, bb_lg, .ptr);
        const len_lg = try f_lg.addIconst(gpa, bb_lg, .i64, 128);
        _ = try f_lg.appendInst(gpa, bb_lg, .memmove, .void, .{ .mem_op = .{
            .dst = dst_lg,
            .src_or_byte = src_lg,
            .len = len_lg,
            .flags = ir.MemFlags.fromAlign(1),
        } });
        _ = try f_lg.addRet(gpa, bb_lg, &.{});
        var cfg_lg = try Cfg.compute(gpa, &f_lg);
        defer cfg_lg.deinit(gpa);
        var isel_lg = try a64_isel.select(gpa, &f_lg, &cfg_lg, .{});
        defer isel_lg.deinit(gpa);
        var alloc_lg = try regalloc.allocate(gpa, &isel_lg.vfunc);
        defer alloc_lg.deinit(gpa);

        const want_clobber = a64_target.gp.x9.mask() | a64_target.gp.x10.mask() | a64_target.gp.x11.mask();
        var saw_lg_memmove = false;
        for (isel_lg.vfunc.insts.items) |mi| {
            const op: A64Op = @fromBackingInt(@intCast(mi.arch_op));
            if (op == .memmove) {
                saw_lg_memmove = true;
                try testing.expectEqual(want_clobber, mi.clobbers_gp);
                try testing.expectEqual(@as(usize, 3), mi.operands.len);
                try testing.expectEqual(@as(?u32, null), isel_lg.bulk_mem_ops.items[mi.payload].const_len);
                const r0 = alloc_lg.operand_regs[mi.operands.start + 0];
                const r1 = alloc_lg.operand_regs[mi.operands.start + 1];
                const r2 = alloc_lg.operand_regs[mi.operands.start + 2];
                for ([_]mach.PhysReg{ r0, r1, r2 }) |pr| {
                    try testing.expect((want_clobber & pr.mask()) == 0);
                }
                try testing.expect(r0 != r1 and r0 != r2 and r1 != r2);
            }
        }
        try testing.expect(saw_lg_memmove);
    }

    // 2. Atomic `.memmove` fails closed on AArch64 ISel.
    {
        var f = Func.init("p16_memmove_atomic_reject", t64);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const dst = try f.addBlockParam(gpa, bb0, .ptr);
        const src = try f.addBlockParam(gpa, bb0, .ptr);
        const len = try f.addBlockParam(gpa, bb0, .i64);
        var flags = ir.MemFlags.fromAlign(8);
        flags.is_atomic = true;
        _ = try f.appendInst(gpa, bb0, .memmove, .void, .{ .mem_op = .{
            .dst = dst,
            .src_or_byte = src,
            .len = len,
            .flags = flags,
        } });
        _ = try f.addRet(gpa, bb0, &.{});
        try testing.expectError(error.TypeMismatch, verify_mod.verify(gpa, &f));

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        try testing.expectError(error.Unsupported, a64_isel.select(gpa, &f, &cfg, .{}));
    }

    // 3. Optional-slice (`?[]T`) return shape: `{ ptr, len }` pair returned in (x0, x1),
    //    matching Sema's `.slice` emission for `@ptrCast` to `?[]T` in `mem.Allocator.remap`.
    {
        var f = Func.init("p16_opt_slice_ret", t64);
        defer f.deinit(gpa);
        f.abi_cc = .auto;
        try f.addRetType(gpa, .ptr);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const ptr_param = try f.addBlockParam(gpa, bb0, .ptr);
        const len_param = try f.addBlockParam(gpa, bb0, .i64);
        _ = try f.addRet(gpa, bb0, &.{ ptr_param, len_param });
        try verify_mod.verify(gpa, &f);

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);

        var saw_ret = false;
        for (isel_res.vfunc.insts.items) |mi| {
            const op: A64Op = @fromBackingInt(@intCast(mi.arch_op));
            if (op == .ret) {
                saw_ret = true;
                try testing.expectEqual(@as(usize, 2), mi.operands.len);
                const op0 = isel_res.vfunc.operands.items[mi.operands.start + 0];
                const op1 = isel_res.vfunc.operands.items[mi.operands.start + 1];
                try testing.expect(op0.kind == .use and op0.constraint == .fixed and op0.constraint.fixed == a64_target.gp.x0);
                try testing.expect(op1.kind == .use and op1.constraint == .fixed and op1.constraint.fixed == a64_target.gp.x1);
                try testing.expectEqual(a64_target.gp.x0, alloc.operand_regs[mi.operands.start + 0]);
                try testing.expectEqual(a64_target.gp.x1, alloc.operand_regs[mi.operands.start + 1]);
            }
        }
        try testing.expect(saw_ret);
    }
}

test "Phase 17 AArch64: dynamic 96/128-bit shifts (shift128_dyn)" {
    const gpa = testing.allocator;
    const t64: ir.TargetConfig = .{ .ptr_bits = 64, .endian = .little };

    // Mirror the exact branchless sequence emitted by `lower_air.zig:lowerShift128`.
    const Helper = struct {
        fn build(
            alloc_gpa: std.mem.Allocator,
            name: []const u8,
            target_cfg: ir.TargetConfig,
            is_left: bool,
            signed: bool,
            is96: bool,
        ) !Func {
            var f = Func.init(name, target_cfg);
            errdefer f.deinit(alloc_gpa);
            try f.addRetType(alloc_gpa, .i64);
            const bb0 = try f.addBlock(alloc_gpa);
            const a_lo = try f.addBlockParam(alloc_gpa, bb0, .i64);
            const a_hi = try f.addBlockParam(alloc_gpa, bb0, .i64);
            const sh = try f.addBlockParam(alloc_gpa, bb0, .i64);
            const want_hi = try f.addBlockParam(alloc_gpa, bb0, .i1);

            const zero = try f.addIconst(alloc_gpa, bb0, .i64, 0);
            const one = try f.addIconst(alloc_gpa, bb0, .i64, 1);
            const c63 = try f.addIconst(alloc_gpa, bb0, .i64, 63);
            const c64 = try f.addIconst(alloc_gpa, bb0, .i64, 64);

            const sh64 = try f.appendInst(alloc_gpa, bb0, .bit_and, .i64, .{ .bin = .{ .a = sh, .b = c63 } });
            const inv = try f.appendInst(alloc_gpa, bb0, .sub, .i64, .{ .bin = .{ .a = c63, .b = sh64 } });
            const is_zero = try f.appendInst(alloc_gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = sh64, .b = zero } });
            const is_big = try f.appendInst(alloc_gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .uge, .a = sh, .b = c64 } });

            const lo, const hi = if (is_left) blk: {
                const lo_small = try f.appendInst(alloc_gpa, bb0, .shl, .i64, .{ .bin = .{ .a = a_lo, .b = sh64 } });
                const lo_shr1 = try f.appendInst(alloc_gpa, bb0, .shr_u, .i64, .{ .bin = .{ .a = a_lo, .b = one } });
                const carry_raw = try f.appendInst(alloc_gpa, bb0, .shr_u, .i64, .{ .bin = .{ .a = lo_shr1, .b = inv } });
                const carry = try f.appendInst(alloc_gpa, bb0, .select, .i64, .{ .select = .{ .cond = is_zero, .t = zero, .f = carry_raw } });
                const hi_shift = try f.appendInst(alloc_gpa, bb0, .shl, .i64, .{ .bin = .{ .a = a_hi, .b = sh64 } });
                const hi_small = try f.appendInst(alloc_gpa, bb0, .bit_or, .i64, .{ .bin = .{ .a = hi_shift, .b = carry } });
                const lo_res = try f.appendInst(alloc_gpa, bb0, .select, .i64, .{ .select = .{ .cond = is_big, .t = zero, .f = lo_small } });
                const raw_hi = try f.appendInst(alloc_gpa, bb0, .select, .i64, .{ .select = .{ .cond = is_big, .t = lo_small, .f = hi_small } });
                const hi_res = if (is96) canon: {
                    const h32 = try f.appendInst(alloc_gpa, bb0, .trunc, .i32, .{ .un = .{ .a = raw_hi } });
                    break :canon try f.appendInst(alloc_gpa, bb0, if (signed) .sext else .zext, .i64, .{ .un = .{ .a = h32 } });
                } else raw_hi;
                break :blk .{ lo_res, hi_res };
            } else blk: {
                const shr_op: ir.Opcode = if (signed) .shr_s else .shr_u;
                const hi_in = if (is96) canon: {
                    const h32 = try f.appendInst(alloc_gpa, bb0, .trunc, .i32, .{ .un = .{ .a = a_hi } });
                    break :canon try f.appendInst(alloc_gpa, bb0, if (signed) .sext else .zext, .i64, .{ .un = .{ .a = h32 } });
                } else a_hi;
                const sign_fill = if (signed)
                    try f.appendInst(alloc_gpa, bb0, .shr_s, .i64, .{ .bin = .{ .a = hi_in, .b = c63 } })
                else
                    zero;
                const hi_small = try f.appendInst(alloc_gpa, bb0, shr_op, .i64, .{ .bin = .{ .a = hi_in, .b = sh64 } });
                const hi_shl1 = try f.appendInst(alloc_gpa, bb0, .shl, .i64, .{ .bin = .{ .a = hi_in, .b = one } });
                const carry_raw = try f.appendInst(alloc_gpa, bb0, .shl, .i64, .{ .bin = .{ .a = hi_shl1, .b = inv } });
                const carry = try f.appendInst(alloc_gpa, bb0, .select, .i64, .{ .select = .{ .cond = is_zero, .t = zero, .f = carry_raw } });
                const lo_shift = try f.appendInst(alloc_gpa, bb0, .shr_u, .i64, .{ .bin = .{ .a = a_lo, .b = sh64 } });
                const lo_small = try f.appendInst(alloc_gpa, bb0, .bit_or, .i64, .{ .bin = .{ .a = lo_shift, .b = carry } });
                const lo_res = try f.appendInst(alloc_gpa, bb0, .select, .i64, .{ .select = .{ .cond = is_big, .t = hi_small, .f = lo_small } });
                const hi_res = try f.appendInst(alloc_gpa, bb0, .select, .i64, .{ .select = .{ .cond = is_big, .t = sign_fill, .f = hi_small } });
                break :blk .{ lo_res, hi_res };
            };

            const out = try f.appendInst(alloc_gpa, bb0, .select, .i64, .{ .select = .{ .cond = want_hi, .t = hi, .f = lo } });
            _ = try f.addRet(alloc_gpa, bb0, &.{out});
            return f;
        }
    };

    const shifts_128 = [_]u7{ 0, 1, 7, 63, 64, 65, 127 };
    const shifts_96 = [_]u7{ 0, 1, 31, 63, 64, 65, 95 };

    // 1. u128 / i128: shl, shr_u, shr_s (including MSB-set and negative inputs).
    const v128_hi_msb: u128 = 0xFEDC_BA98_7654_3210_0123_4567_89AB_CDEF;
    const v128_neg: i128 = @bitCast(v128_hi_msb);
    inline for (.{
        .{ "p17_u128_shl", true, false },
        .{ "p17_i128_shl", true, true },
        .{ "p17_u128_shr", false, false },
        .{ "p17_i128_shr", false, true },
    }) |spec| {
        var f = try Helper.build(gpa, spec[0], t64, spec[1], spec[2], false);
        defer f.deinit(gpa);
        try verify_mod.verify(gpa, &f);

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);

        const in_lo: u64 = @truncate(v128_hi_msb);
        const in_hi: u64 = @truncate(v128_hi_msb >> 64);
        for (shifts_128) |sh| {
            const exp: u128 = if (spec[1])
                v128_hi_msb << sh
            else if (spec[2])
                @bitCast(v128_neg >> sh)
            else
                v128_hi_msb >> sh;
            const exp_lo: u64 = @truncate(exp);
            const exp_hi: u64 = @truncate(exp >> 64);
            try testing.expectEqual(exp_lo, evalSsaFunc(&f, &.{ in_lo, in_hi, sh, 0 }).ok);
            try testing.expectEqual(exp_hi, evalSsaFunc(&f, &.{ in_lo, in_hi, sh, 1 }).ok);
        }
    }

    // 2. u96 / i96: shl, shr_u, shr_s with upper-32-bit canonicalization checks on `hi`.
    //    Feed non-canonical junk bits into upper 32 bits of `a_hi` to verify right shifts canonicalize input too.
    const v96_raw: u96 = 0xDEADBEEF_01234567_89ABCDEF;
    const v96_neg: i96 = @bitCast(v96_raw);
    const raw_lo: u64 = @truncate(v96_raw);
    const raw_hi_junk: u64 = (@as(u64, 0xCAFE_BABE) << 32) | @as(u64, @truncate(v96_raw >> 64));
    inline for (.{
        .{ "p17_u96_shl", true, false },
        .{ "p17_i96_shl", true, true },
        .{ "p17_u96_shr", false, false },
        .{ "p17_i96_shr", false, true },
    }) |spec| {
        var f = try Helper.build(gpa, spec[0], t64, spec[1], spec[2], true);
        defer f.deinit(gpa);
        try verify_mod.verify(gpa, &f);

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);

        for (shifts_96) |sh| {
            const exp_lo: u64, const exp_hi: u64 = if (spec[1]) blk: {
                const r: u96 = v96_raw << sh;
                const h32: u32 = @truncate(r >> 64);
                const h64: u64 = if (spec[2]) @bitCast(@as(i64, @as(i32, @bitCast(h32)))) else h32;
                break :blk .{ @truncate(r), h64 };
            } else if (spec[2]) blk: {
                const r: i96 = v96_neg >> sh;
                const ru: u96 = @bitCast(r);
                const h32: u32 = @truncate(ru >> 64);
                const h64: u64 = @bitCast(@as(i64, @as(i32, @bitCast(h32))));
                break :blk .{ @truncate(ru), h64 };
            } else blk: {
                const r: u96 = v96_raw >> sh;
                break :blk .{ @truncate(r), @truncate(r >> 64) };
            };
            const in_hi = if (spec[1]) (@as(u64, @truncate(v96_raw >> 64))) else raw_hi_junk;
            try testing.expectEqual(exp_lo, evalSsaFunc(&f, &.{ raw_lo, in_hi, sh, 0 }).ok);
            try testing.expectEqual(exp_hi, evalSsaFunc(&f, &.{ raw_lo, in_hi, sh, 1 }).ok);
        }
    }
}

test "Phase 18 AArch64: Darwin Mach-O TLV (tls_addr)" {
    const gpa = testing.allocator;
    const t64: ir.TargetConfig = .{ .ptr_bits = 64, .endian = .little };

    // 1. IR verifier rejects non-`.ptr` result type and non-`.nav` symbol kinds.
    {
        var f = Func.init("p18_tls_bad_ty", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb = try f.addBlock(gpa);
        const addr = try f.appendInst(gpa, bb, .tls_addr, .i64, .{
            .sym = .{ .kind = .nav, .id = 3 },
        });
        _ = try f.addRet(gpa, bb, &.{addr});
        try testing.expectError(error.TypeMismatch, verify_mod.verify(gpa, &f));
    }
    {
        var f = Func.init("p18_tls_bad_kind", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .ptr);
        const bb = try f.addBlock(gpa);
        const addr = try f.appendInst(gpa, bb, .tls_addr, .ptr, .{
            .sym = .{ .kind = .uav, .id = 0 },
        });
        _ = try f.addRet(gpa, bb, &.{addr});
        try testing.expectError(error.InvalidInstRef, verify_mod.verify(gpa, &f));
    }

    // 2. Valid `.tls_addr` passes verify, sets `has_calls = true`, pins def in `x0`,
    //    and clobbers caller-saved GP+FP regs while explicitly excluding `x18`.
    {
        var f = Func.init("p18_tls_addr", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .ptr);
        const bb = try f.addBlock(gpa);
        const addr = try f.appendInst(gpa, bb, .tls_addr, .ptr, .{
            .sym = .{ .kind = .nav, .id = 42 },
        });
        _ = try f.addRet(gpa, bb, &.{addr});
        try verify_mod.verify(gpa, &f);

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);

        try testing.expect(isel_res.has_calls);
        var found_tls = false;
        for (isel_res.vfunc.insts.items) |vi| {
            if (vi.arch_op == @backingInt(a64_isel.A64Op.tls_addr)) {
                found_tls = true;
                try testing.expect(vi.flags.is_call);
                try testing.expect(!vi.flags.is_remat);
                try testing.expect(!vi.flags.is_hoistable);
                try testing.expectEqual(a64_target.call_clobbers_gp, vi.clobbers_gp);
                try testing.expectEqual(a64_target.call_clobbers_fp, vi.clobbers_fp);
                try testing.expectEqual(@as(u64, 0), vi.clobbers_gp & a64_target.gp.x18.mask());
                const ops = isel_res.vfunc.operands.items[vi.operands.start .. vi.operands.start + vi.operands.len];
                try testing.expectEqual(@as(usize, 1), ops.len);
                try testing.expectEqual(mach.OperandKind.def, ops[0].kind);
                try testing.expectEqual(a64_target.gp.x0, ops[0].constraint.fixed);
            }
        }
        try testing.expect(found_tls);

        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
    }
}

test "Phase 19 AArch64: bitcast_ty (zero-padded odd-width, pair96, f80, odd bswap)" {
    const gpa = testing.allocator;
    const t64: ir.TargetConfig = .{ .ptr_bits = 64, .endian = .little };

    // 1. `[3]u8` (3B) -> `u24` (4B): pre-fill slot with garbage 0xDEAD_BEEF, zero-pad via memset,
    //    write 3 bytes [0xAA, 0xBB, 0xCC], load `.i32`, mask 0x00FF_FFFF -> exact 0x00CC_BBAA.
    {
        var f = Func.init("p19_arr3_to_u24", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);

        const bb = try f.addBlock(gpa);
        const b0 = try f.addBlockParam(gpa, bb, .i8);
        const b1 = try f.addBlockParam(gpa, bb, .i8);
        const b2 = try f.addBlockParam(gpa, bb, .i8);

        const ss = try f.addSlot(gpa, .{ .size = 4, .alignment = 4 });
        const ptr = try f.appendInst(gpa, bb, .stack_addr, .ptr, .{ .slot_off = .{ .slot = ss, .off = 0 } });
        const junk = try f.addIconst(gpa, bb, .i32, 0xDEAD_BEEF);
        _ = try f.appendInst(gpa, bb, .store, .void, .{ .store = .{ .ptr = ptr, .val = junk, .off = 0, .flags = .{} } });
        const z = try f.addIconst(gpa, bb, .i8, 0);
        const len4 = try f.addIconst(gpa, bb, .i64, 4);
        _ = try f.appendInst(gpa, bb, .memset, .void, .{ .mem_op = .{ .dst = ptr, .src_or_byte = z, .len = len4, .flags = .{} } });
        _ = try f.appendInst(gpa, bb, .store, .void, .{ .store = .{ .ptr = ptr, .val = b0, .off = 0, .flags = .{} } });
        _ = try f.appendInst(gpa, bb, .store, .void, .{ .store = .{ .ptr = ptr, .val = b1, .off = 1, .flags = .{} } });
        _ = try f.appendInst(gpa, bb, .store, .void, .{ .store = .{ .ptr = ptr, .val = b2, .off = 2, .flags = .{} } });
        const ld = try f.appendInst(gpa, bb, .load, .i32, .{ .load = .{ .ptr = ptr, .off = 0, .flags = .{} } });
        const mask = try f.addIconst(gpa, bb, .i32, 0x00FF_FFFF);
        const out = try f.appendInst(gpa, bb, .bit_and, .i32, .{ .bin = .{ .a = ld, .b = mask } });
        _ = try f.addRet(gpa, bb, &.{out});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);

        try testing.expectEqual(@as(u64, 0x00CC_BBAA), evalSsaFunc(&f, &.{ 0xAA, 0xBB, 0xCC }).ok);
        try testing.expectEqual(@as(u64, 0x00FF_FFFF), evalSsaFunc(&f, &.{ 0xFF, 0xFF, 0xFF }).ok);
    }

    // 2. `[3]u32` (12B) -> `u96` / `i96` (`pair128`): garbage in bytes [12..16] must NEVER leak
    //    into `hi`, and `hi` must be zero-extended for `u96` and sign-extended for `i96`.
    inline for (.{
        .{ "p19_arr3u32_to_u96", false },
        .{ "p19_arr3u32_to_i96", true },
    }) |spec| {
        var f = Func.init(spec[0], t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const bb = try f.addBlock(gpa);
        const w0 = try f.addBlockParam(gpa, bb, .i32);
        const w1 = try f.addBlockParam(gpa, bb, .i32);
        const w2 = try f.addBlockParam(gpa, bb, .i32);
        const want_hi = try f.addBlockParam(gpa, bb, .i1);

        const ss = try f.addSlot(gpa, .{ .size = 16, .alignment = 8 });
        const ptr = try f.appendInst(gpa, bb, .stack_addr, .ptr, .{ .slot_off = .{ .slot = ss, .off = 0 } });
        const junk = try f.addIconst(gpa, bb, .i32, 0xCAFE_BABE);
        _ = try f.appendInst(gpa, bb, .store, .void, .{ .store = .{ .ptr = ptr, .val = junk, .off = 12, .flags = .{} } });
        _ = try f.appendInst(gpa, bb, .store, .void, .{ .store = .{ .ptr = ptr, .val = w0, .off = 0, .flags = .{} } });
        _ = try f.appendInst(gpa, bb, .store, .void, .{ .store = .{ .ptr = ptr, .val = w1, .off = 4, .flags = .{} } });
        _ = try f.appendInst(gpa, bb, .store, .void, .{ .store = .{ .ptr = ptr, .val = w2, .off = 8, .flags = .{} } });
        const lo = try f.appendInst(gpa, bb, .load, .i64, .{ .load = .{ .ptr = ptr, .off = 0, .flags = .{} } });
        const hi32 = try f.appendInst(gpa, bb, .load, .i32, .{ .load = .{ .ptr = ptr, .off = 8, .flags = .{} } });
        const hi = try f.appendInst(gpa, bb, if (spec[1]) .sext else .zext, .i64, .{ .un = .{ .a = hi32 } });
        const out = try f.appendInst(gpa, bb, .select, .i64, .{ .select = .{ .cond = want_hi, .t = hi, .f = lo } });
        _ = try f.addRet(gpa, bb, &.{out});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);

        const exp_hi: u64 = if (spec[1]) 0xFFFF_FFFF_8000_0001 else 0x0000_0000_8000_0001;
        try testing.expectEqual(@as(u64, 0x2222_2222_1111_1111), evalSsaFunc(&f, &.{ 0x1111_1111, 0x2222_2222, 0x8000_0001, 0 }).ok);
        try testing.expectEqual(exp_hi, evalSsaFunc(&f, &.{ 0x1111_1111, 0x2222_2222, 0x8000_0001, 1 }).ok);
    }

    // 3. `[10]u8` (10B) -> `f80` (16B `pair128`): garbage in bytes [10..16] must NEVER leak;
    //    `hi` is zero-extended `i16` (`0x0000..0xFFFF`).
    {
        var f = Func.init("p19_arr10_to_f80", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const bb = try f.addBlock(gpa);
        const lo_in = try f.addBlockParam(gpa, bb, .i64);
        const hi_in = try f.addBlockParam(gpa, bb, .i16);
        const want_hi = try f.addBlockParam(gpa, bb, .i1);

        const ss = try f.addSlot(gpa, .{ .size = 16, .alignment = 8 });
        const ptr = try f.appendInst(gpa, bb, .stack_addr, .ptr, .{ .slot_off = .{ .slot = ss, .off = 0 } });
        const junk = try f.addIconst(gpa, bb, .i64, 0xDEAD_BEEF_CAFE_BABE);
        _ = try f.appendInst(gpa, bb, .store, .void, .{ .store = .{ .ptr = ptr, .val = junk, .off = 8, .flags = .{} } });
        _ = try f.appendInst(gpa, bb, .store, .void, .{ .store = .{ .ptr = ptr, .val = lo_in, .off = 0, .flags = .{} } });
        _ = try f.appendInst(gpa, bb, .store, .void, .{ .store = .{ .ptr = ptr, .val = hi_in, .off = 8, .flags = .{} } });
        const lo = try f.appendInst(gpa, bb, .load, .i64, .{ .load = .{ .ptr = ptr, .off = 0, .flags = .{} } });
        const hi16 = try f.appendInst(gpa, bb, .load, .i16, .{ .load = .{ .ptr = ptr, .off = 8, .flags = .{} } });
        const hi = try f.appendInst(gpa, bb, .zext, .i64, .{ .un = .{ .a = hi16 } });
        const out = try f.appendInst(gpa, bb, .select, .i64, .{ .select = .{ .cond = want_hi, .t = hi, .f = lo } });
        _ = try f.addRet(gpa, bb, &.{out});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);

        try testing.expectEqual(@as(u64, 0x8000_0000_0000_0000), evalSsaFunc(&f, &.{ 0x8000_0000_0000_0000, 0xBFFF, 0 }).ok);
        try testing.expectEqual(@as(u64, 0x0000_0000_0000_BFFF), evalSsaFunc(&f, &.{ 0x8000_0000_0000_0000, 0xBFFF, 1 }).ok);
    }

    // 4. Odd-width byte-swap (`u24` in `.i32`, `u40` in `.i64`, `u48` in `.i64`, `u56` in `.i64`):
    //    `shr_u(bswap(x), container_bits - ob)` swaps bytes and zeroes upper bits even with junk input.
    inline for (.{
        .{ "p19_bswap_u24", ir.ScalarType.i32, @as(u64, 8), @as(u64, 0xFF_112233), @as(u64, 0x00_332211) },
        .{ "p19_bswap_u40", ir.ScalarType.i64, @as(u64, 24), @as(u64, 0xDEADBE_1122334455), @as(u64, 0x000000_5544332211) },
        .{ "p19_bswap_u48", ir.ScalarType.i64, @as(u64, 16), @as(u64, 0xDEAD_112233445566), @as(u64, 0x0000_665544332211) },
        .{ "p19_bswap_u56", ir.ScalarType.i64, @as(u64, 8), @as(u64, 0xFF_11223344556677), @as(u64, 0x00_77665544332211) },
    }) |spec| {
        var f = Func.init(spec[0], t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, spec[1]);

        const bb = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb, spec[1]);
        const sw = try f.appendInst(gpa, bb, .bswap, spec[1], .{ .un = .{ .a = x } });
        const sh = try f.addIconst(gpa, bb, spec[1], spec[2]);
        const out = try f.appendInst(gpa, bb, .shr_u, spec[1], .{ .bin = .{ .a = sw, .b = sh } });
        _ = try f.addRet(gpa, bb, &.{out});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);

        try testing.expectEqual(spec[4], evalSsaFunc(&f, &.{spec[3]}).ok);
    }
}

test "Phase 20 AArch64: shift_ty (u65/i72 pair shifts and canonPairHi)" {
    const gpa = testing.allocator;
    const t64: ir.TargetConfig = .{ .ptr_bits = 64, .endian = .little };

    // 1. Dynamic `u65` left shift mirroring `std.math.ceilPowerOfTwoPromote(u64, v)`:
    //    `hi` is canonicalized with `& 0x1` (`(1 << (65 - 64)) - 1`), so shifting `lo` past
    //    bit 64 sets bit 0 of `hi` while discarding bits 65..127.
    {
        var f = Func.init("p20_u65_shl_dyn", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const bb = try f.addBlock(gpa);
        const a_lo = try f.addBlockParam(gpa, bb, .i64);
        const a_hi = try f.addBlockParam(gpa, bb, .i64);
        const sh_in = try f.addBlockParam(gpa, bb, .i64);
        const want_hi = try f.addBlockParam(gpa, bb, .i1);

        const zero = try f.addIconst(gpa, bb, .i64, 0);
        const one = try f.addIconst(gpa, bb, .i64, 1);
        const c63 = try f.addIconst(gpa, bb, .i64, 63);
        const c64 = try f.addIconst(gpa, bb, .i64, 64);

        const sh64 = try f.appendInst(gpa, bb, .bit_and, .i64, .{ .bin = .{ .a = sh_in, .b = c63 } });
        const inv = try f.appendInst(gpa, bb, .sub, .i64, .{ .bin = .{ .a = c63, .b = sh64 } });
        const is_zero = try f.appendInst(gpa, bb, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = sh64, .b = zero } });
        const is_big = try f.appendInst(gpa, bb, .icmp, .i1, .{ .icmp = .{ .cond = .uge, .a = sh_in, .b = c64 } });

        const lo_small = try f.appendInst(gpa, bb, .shl, .i64, .{ .bin = .{ .a = a_lo, .b = sh64 } });
        const lo_shr1 = try f.appendInst(gpa, bb, .shr_u, .i64, .{ .bin = .{ .a = a_lo, .b = one } });
        const carry_raw = try f.appendInst(gpa, bb, .shr_u, .i64, .{ .bin = .{ .a = lo_shr1, .b = inv } });
        const carry = try f.appendInst(gpa, bb, .select, .i64, .{ .select = .{ .cond = is_zero, .t = zero, .f = carry_raw } });
        const hi_shift = try f.appendInst(gpa, bb, .shl, .i64, .{ .bin = .{ .a = a_hi, .b = sh64 } });
        const hi_small = try f.appendInst(gpa, bb, .bit_or, .i64, .{ .bin = .{ .a = hi_shift, .b = carry } });
        const lo = try f.appendInst(gpa, bb, .select, .i64, .{ .select = .{ .cond = is_big, .t = zero, .f = lo_small } });
        const raw_hi = try f.appendInst(gpa, bb, .select, .i64, .{ .select = .{ .cond = is_big, .t = lo_small, .f = hi_small } });
        const mask1 = try f.addIconst(gpa, bb, .i64, 1);
        const hi = try f.appendInst(gpa, bb, .bit_and, .i64, .{ .bin = .{ .a = raw_hi, .b = mask1 } });
        const out = try f.appendInst(gpa, bb, .select, .i64, .{ .select = .{ .cond = want_hi, .t = hi, .f = lo } });
        _ = try f.addRet(gpa, bb, &.{out});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);

        // `1 << 0` == 1
        try testing.expectEqual(@as(u64, 1), evalSsaFunc(&f, &.{ 1, 0, 0, 0 }).ok);
        try testing.expectEqual(@as(u64, 0), evalSsaFunc(&f, &.{ 1, 0, 0, 1 }).ok);
        // `1 << 63` == 0x8000_0000_0000_0000
        try testing.expectEqual(@as(u64, 0x8000_0000_0000_0000), evalSsaFunc(&f, &.{ 1, 0, 63, 0 }).ok);
        try testing.expectEqual(@as(u64, 0), evalSsaFunc(&f, &.{ 1, 0, 63, 1 }).ok);
        // `1 << 64` == (lo=0, hi=1) — overflow bit detected by `ceilPowerOfTwo`
        try testing.expectEqual(@as(u64, 0), evalSsaFunc(&f, &.{ 1, 0, 64, 0 }).ok);
        try testing.expectEqual(@as(u64, 1), evalSsaFunc(&f, &.{ 1, 0, 64, 1 }).ok);
        // `3 << 64` == (lo=0, hi=1) — bit 65 is masked out by `canonPairHi`
        try testing.expectEqual(@as(u64, 0), evalSsaFunc(&f, &.{ 3, 0, 64, 0 }).ok);
        try testing.expectEqual(@as(u64, 1), evalSsaFunc(&f, &.{ 3, 0, 64, 1 }).ok);
        // `0x8000_0000_0000_0001 << 1` == (lo=2, hi=1)
        try testing.expectEqual(@as(u64, 2), evalSsaFunc(&f, &.{ 0x8000_0000_0000_0001, 0, 1, 0 }).ok);
        try testing.expectEqual(@as(u64, 1), evalSsaFunc(&f, &.{ 0x8000_0000_0000_0001, 0, 1, 1 }).ok);
    }

    // 2. Signed `i72` upper-lane canonicalization (`shl` + `shr_s` by `64 - 8 = 56`)
    //    followed by `shr_u` / `shr_s` dynamic shift.
    {
        var f = Func.init("p20_i72_canon_shr", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const bb = try f.addBlock(gpa);
        const raw_hi = try f.addBlockParam(gpa, bb, .i64);
        const sh = try f.addIconst(gpa, bb, .i64, 56);
        const tmp = try f.appendInst(gpa, bb, .shl, .i64, .{ .bin = .{ .a = raw_hi, .b = sh } });
        const canon = try f.appendInst(gpa, bb, .shr_s, .i64, .{ .bin = .{ .a = tmp, .b = sh } });
        _ = try f.addRet(gpa, bb, &.{canon});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);

        try testing.expectEqual(@as(u64, 0xFFFF_FFFF_FFFF_FF80), evalSsaFunc(&f, &.{0x1280}).ok);
        try testing.expectEqual(@as(u64, 0x0000_0000_0000_007F), evalSsaFunc(&f, &.{0xFF7F}).ok);
        try testing.expectEqual(@as(u64, 0xFFFF_FFFF_FFFF_FFFF), evalSsaFunc(&f, &.{0x00FF}).ok);
    }

    // 3. Dynamic `u65` right shift: uncanonicalized junk in bits 65..127 is masked
    //    before shifting so `hi >> 1` yields `0` and bit 64 shifts into bit 63 of `lo`.
    {
        var f = Func.init("p20_u65_shr_dyn", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const bb = try f.addBlock(gpa);
        const a_lo = try f.addBlockParam(gpa, bb, .i64);
        const a_hi_raw = try f.addBlockParam(gpa, bb, .i64);
        const sh_in = try f.addBlockParam(gpa, bb, .i64);
        const want_hi = try f.addBlockParam(gpa, bb, .i1);

        const zero = try f.addIconst(gpa, bb, .i64, 0);
        const one = try f.addIconst(gpa, bb, .i64, 1);
        const c63 = try f.addIconst(gpa, bb, .i64, 63);
        const c64 = try f.addIconst(gpa, bb, .i64, 64);

        const a_hi = try f.appendInst(gpa, bb, .bit_and, .i64, .{ .bin = .{ .a = a_hi_raw, .b = one } });
        const sh64 = try f.appendInst(gpa, bb, .bit_and, .i64, .{ .bin = .{ .a = sh_in, .b = c63 } });
        const inv = try f.appendInst(gpa, bb, .sub, .i64, .{ .bin = .{ .a = c63, .b = sh64 } });
        const is_zero = try f.appendInst(gpa, bb, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = sh64, .b = zero } });
        const is_big = try f.appendInst(gpa, bb, .icmp, .i1, .{ .icmp = .{ .cond = .uge, .a = sh_in, .b = c64 } });

        const hi_small = try f.appendInst(gpa, bb, .shr_u, .i64, .{ .bin = .{ .a = a_hi, .b = sh64 } });
        const hi_shl1 = try f.appendInst(gpa, bb, .shl, .i64, .{ .bin = .{ .a = a_hi, .b = one } });
        const carry_raw = try f.appendInst(gpa, bb, .shl, .i64, .{ .bin = .{ .a = hi_shl1, .b = inv } });
        const carry = try f.appendInst(gpa, bb, .select, .i64, .{ .select = .{ .cond = is_zero, .t = zero, .f = carry_raw } });
        const lo_shift = try f.appendInst(gpa, bb, .shr_u, .i64, .{ .bin = .{ .a = a_lo, .b = sh64 } });
        const lo_small = try f.appendInst(gpa, bb, .bit_or, .i64, .{ .bin = .{ .a = lo_shift, .b = carry } });
        const lo = try f.appendInst(gpa, bb, .select, .i64, .{ .select = .{ .cond = is_big, .t = hi_small, .f = lo_small } });
        const hi = try f.appendInst(gpa, bb, .select, .i64, .{ .select = .{ .cond = is_big, .t = zero, .f = hi_small } });
        const out = try f.appendInst(gpa, bb, .select, .i64, .{ .select = .{ .cond = want_hi, .t = hi, .f = lo } });
        _ = try f.addRet(gpa, bb, &.{out});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);

        // `(0xDEAD_0001:0x10) >> 1` canonicalizes hi to `1`, yielding `(0x8000_0000_0000_0008, 0)`.
        try testing.expectEqual(@as(u64, 0x8000_0000_0000_0008), evalSsaFunc(&f, &.{ 0x10, 0xDEAD_0001, 1, 0 }).ok);
        try testing.expectEqual(@as(u64, 0), evalSsaFunc(&f, &.{ 0x10, 0xDEAD_0001, 1, 1 }).ok);
        // `(0xDEAD_0001:0x10) >> 64` yields `(1, 0)`.
        try testing.expectEqual(@as(u64, 1), evalSsaFunc(&f, &.{ 0x10, 0xDEAD_0001, 64, 0 }).ok);
        try testing.expectEqual(@as(u64, 0), evalSsaFunc(&f, &.{ 0x10, 0xDEAD_0001, 64, 1 }).ok);
    }
}

test "Phase 21 AArch64: inline asm ops (asm_barrier, a64_isb, a64_xpaclri, a64_capture_context)" {
    const gpa = testing.allocator;
    const t64: ir.TargetConfig = .{ .ptr_bits = 64, .endian = .little };

    // 1. All 4 ops verify, pass optimizer passes, preserve side effects, and select on AArch64.
    {
        var f = Func.init("p21_all_asm_ops", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb = try f.addBlock(gpa);
        const p_val = try f.addBlockParam(gpa, bb, .i64);
        const p_ctx = try f.addBlockParam(gpa, bb, .ptr);

        _ = try f.appendInst(gpa, bb, .asm_barrier, .void, .{ .un = .{ .a = p_val } });
        _ = try f.appendInst(gpa, bb, .a64_isb, .void, .{ .none = {} });
        const stripped = try f.appendInst(gpa, bb, .a64_xpaclri, .i64, .{ .un = .{ .a = p_val } });
        _ = try f.appendInst(gpa, bb, .a64_capture_context, .void, .{ .un = .{ .a = p_ctx } });
        _ = try f.addRet(gpa, bb, &.{stripped});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        try testing.expect(f.instConst(f.blockConst(bb).insts.items[0]).op == .asm_barrier);
        try testing.expect(f.instConst(f.blockConst(bb).insts.items[1]).op == .a64_isb);
        try testing.expect(f.instConst(f.blockConst(bb).insts.items[2]).op == .a64_xpaclri);
        try testing.expect(f.instConst(f.blockConst(bb).insts.items[3]).op == .a64_capture_context);

        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
    }

    // 2. Verifier rejects type mismatches for each op.
    {
        var bad = Func.init("p21_bad_isb", t64);
        defer bad.deinit(gpa);
        const b0 = try bad.addBlock(gpa);
        _ = try bad.appendInst(gpa, b0, .a64_isb, .i64, .{ .none = {} });
        _ = try bad.addRet(gpa, b0, &.{});
        try testing.expectError(error.TypeMismatch, verify_mod.verify(gpa, &bad));
    }
    {
        var bad = Func.init("p21_bad_barrier_ty", t64);
        defer bad.deinit(gpa);
        const b0 = try bad.addBlock(gpa);
        const v = try bad.addBlockParam(gpa, b0, .i64);
        _ = try bad.appendInst(gpa, b0, .asm_barrier, .i64, .{ .un = .{ .a = v } });
        _ = try bad.addRet(gpa, b0, &.{});
        try testing.expectError(error.TypeMismatch, verify_mod.verify(gpa, &bad));
    }
    {
        var bad = Func.init("p21_bad_xpac_ty", t64);
        defer bad.deinit(gpa);
        const b0 = try bad.addBlock(gpa);
        const v = try bad.addBlockParam(gpa, b0, .i32);
        _ = try bad.appendInst(gpa, b0, .a64_xpaclri, .i32, .{ .un = .{ .a = v } });
        _ = try bad.addRet(gpa, b0, &.{});
        try testing.expectError(error.TypeMismatch, verify_mod.verify(gpa, &bad));
    }
    {
        var bad = Func.init("p21_bad_capture_non_ptr", t64);
        defer bad.deinit(gpa);
        const b0 = try bad.addBlock(gpa);
        const v = try bad.addBlockParam(gpa, b0, .i64);
        _ = try bad.appendInst(gpa, b0, .a64_capture_context, .void, .{ .un = .{ .a = v } });
        _ = try bad.addRet(gpa, b0, &.{});
        try testing.expectError(error.TypeMismatch, verify_mod.verify(gpa, &bad));
    }

    // 3. GVN and LICM must treat asm_barrier, a64_isb, and a64_capture_context as full
    //    memory/ordering barriers: never forward loads across them, never DSE stores before
    //    them, and never delete the barrier ops themselves.
    const barrier_ops = [_]ir.Opcode{ .asm_barrier, .a64_isb, .a64_capture_context };
    for (barrier_ops) |bop| {
        var f = Func.init("p21_barrier_ordering", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb, .ptr);
        const v1 = try f.addBlockParam(gpa, bb, .i64);
        const v2 = try f.addBlockParam(gpa, bb, .i64);

        _ = try f.appendInst(gpa, bb, .store, .void, .{ .store = .{ .ptr = p, .val = v1, .off = 0, .flags = .{ .align_log2 = 3 } } });
        switch (bop) {
            .a64_isb => _ = try f.appendInst(gpa, bb, .a64_isb, .void, .{ .none = {} }),
            else => _ = try f.appendInst(gpa, bb, bop, .void, .{ .un = .{ .a = p } }),
        }
        const reloaded = try f.appendInst(gpa, bb, .load, .i64, .{ .load = .{ .ptr = p, .off = 0, .flags = .{ .align_log2 = 3 } } });
        _ = try f.appendInst(gpa, bb, .store, .void, .{ .store = .{ .ptr = p, .val = v2, .off = 0, .flags = .{ .align_log2 = 3 } } });
        _ = try f.addRet(gpa, bb, &.{reloaded});

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        _ = try gvn.run(gpa, &f, &cfg);
        _ = try licm.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);

        var stores: usize = 0;
        var loads: usize = 0;
        var barriers: usize = 0;
        for (f.blockConst(bb).insts.items) |iid| {
            const op = f.instConst(iid).op;
            if (op == .store) stores += 1;
            if (op == .load) loads += 1;
            if (op == bop) barriers += 1;
        }
        try testing.expectEqual(@as(usize, 2), stores);
        try testing.expectEqual(@as(usize, 1), loads);
        try testing.expectEqual(@as(usize, 1), barriers);
    }
}

test "Phase 23 AArch64: odd-width unsigned mul_safe and *_with_overflow (u7, u13, u45)" {
    const gpa = testing.allocator;
    const t64: ir.TargetConfig = .{ .ptr_bits = 64, .endian = .little };
    const Case = struct {
        name: []const u8,
        sty: ir.ScalarType,
        ob: u6,
        dirty_hi: u64,
        fit_a: u64,
        fit_b: u64,
        ovf_a: u64,
        ovf_b: u64,
    };
    const cases = [_]Case{
        // u7: all_ones = 0x7f (127)
        .{ .name = "u7", .sty = .i8, .ob = 7, .dirty_hi = 0x80, .fit_a = 127, .fit_b = 1, .ovf_a = 16, .ovf_b = 8 },
        // u13: all_ones = 0x1fff (8191)
        .{ .name = "u13", .sty = .i16, .ob = 13, .dirty_hi = 0xE000, .fit_a = 8191, .fit_b = 1, .ovf_a = 100, .ovf_b = 100 },
        // u45: all_ones = (1<<45)-1
        .{
            .name = "u45",
            .sty = .i64,
            .ob = 45,
            .dirty_hi = 0xFFFF_E000_0000_0000,
            .fit_a = (@as(u64, 1) << 45) - 1,
            .fit_b = 1,
            .ovf_a = (@as(u64, 1) << 30),
            .ovf_b = (@as(u64, 1) << 20),
        },
    };

    const emitMulOvf = struct {
        fn emit(f: *Func, bb: ir.BlockId, sty: ir.ScalarType, ob: u6, a: ir.InstId, b: ir.InstId) !struct { lo: ir.InstId, ovf: ir.InstId } {
            const all_ones: u64 = (@as(u64, 1) << ob) - 1;
            if (ob <= 31) {
                const a64 = try f.appendInst(gpa, bb, .zext, .i64, .{ .un = .{ .a = a } });
                const b64 = try f.appendInst(gpa, bb, .zext, .i64, .{ .un = .{ .a = b } });
                const p64 = try f.appendInst(gpa, bb, .mul, .i64, .{ .bin = .{ .a = a64, .b = b64 } });
                const max_c64 = try f.addIconst(gpa, bb, .i64, all_ones);
                const ovf = try f.appendInst(gpa, bb, .icmp, .i1, .{ .icmp = .{ .cond = .ugt, .a = p64, .b = max_c64 } });
                const lo = if (sty == .i64) p64 else try f.appendInst(gpa, bb, .trunc, sty, .{ .un = .{ .a = p64 } });
                return .{ .lo = lo, .ovf = ovf };
            }
            const lo = try f.appendInst(gpa, bb, .mul, .i64, .{ .bin = .{ .a = a, .b = b } });
            const hi = try f.appendInst(gpa, bb, .mul_hi_u, .i64, .{ .bin = .{ .a = a, .b = b } });
            const zero = try f.addIconst(gpa, bb, .i64, 0);
            const max_c = try f.addIconst(gpa, bb, .i64, all_ones);
            const hi_nz = try f.appendInst(gpa, bb, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = hi, .b = zero } });
            const lo_gt = try f.appendInst(gpa, bb, .icmp, .i1, .{ .icmp = .{ .cond = .ugt, .a = lo, .b = max_c } });
            const ovf = try f.appendInst(gpa, bb, .bit_or, .i1, .{ .bin = .{ .a = hi_nz, .b = lo_gt } });
            return .{ .lo = lo, .ovf = ovf };
        }
    }.emit;

    for (cases) |c| {
        const all_ones: u64 = (@as(u64, 1) << c.ob) - 1;

        // 1. mul_safe
        {
            var f = Func.init(c.name, t64);
            defer f.deinit(gpa);
            try f.addRetType(gpa, c.sty);
            const bb0 = try f.addBlock(gpa);
            const raw_a = try f.addBlockParam(gpa, bb0, c.sty);
            const raw_b = try f.addBlockParam(gpa, bb0, c.sty);
            const max_c = try f.addIconst(gpa, bb0, c.sty, all_ones);
            const am = try f.appendInst(gpa, bb0, .bit_and, c.sty, .{ .bin = .{ .a = raw_a, .b = max_c } });
            const bm = try f.appendInst(gpa, bb0, .bit_and, c.sty, .{ .bin = .{ .a = raw_b, .b = max_c } });
            const m = try emitMulOvf(&f, bb0, c.sty, c.ob, am, bm);
            const trap_bb = try f.addBlock(gpa);
            const ok_bb = try f.addBlock(gpa);
            _ = try f.addBrIf(gpa, bb0, m.ovf, trap_bb, &.{}, ok_bb, &.{});
            _ = try f.appendInst(gpa, trap_bb, .trap, .void, .{ .none = {} });
            _ = try f.addRet(gpa, ok_bb, &.{m.lo});

            try verify_mod.verify(gpa, &f);
            // Boundary fit: res == all_ones
            try testing.expect(EvalResult.eql(.{ .ok = all_ones }, evalSsaFunc(&f, &.{ c.fit_a, c.fit_b })));
            // Dirty upper bits ignored
            try testing.expect(EvalResult.eql(.{ .ok = all_ones }, evalSsaFunc(&f, &.{ c.fit_a | c.dirty_hi, c.fit_b | c.dirty_hi })));
            // Overflow traps
            try testing.expect(EvalResult.eql(.trapped, evalSsaFunc(&f, &.{ c.ovf_a, c.ovf_b })));
            // Dirty upper bits on 0 * anything still fit
            try testing.expect(EvalResult.eql(.{ .ok = 0 }, evalSsaFunc(&f, &.{ c.dirty_hi, all_ones | c.dirty_hi })));
            // For u45, also test hi_nz-only overflow: (1 << 32) * (1 << 32) = 1 << 64 (hi == 1, lo == 0 <= all_ones)
            if (c.ob == 45) {
                const p32 = (@as(u64, 1) << 32);
                try testing.expect(EvalResult.eql(.trapped, evalSsaFunc(&f, &.{ p32, p32 })));
                const big = (@as(u64, 1) << 40);
                try testing.expect(EvalResult.eql(.trapped, evalSsaFunc(&f, &.{ big, big })));
            }

            var cfg = try Cfg.compute(gpa, &f);
            defer cfg.deinit(gpa);
            var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
            defer isel_res.deinit(gpa);
            var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
            defer alloc.deinit(gpa);
        }

        // 2. add_with_overflow, sub_with_overflow, mul_with_overflow
        const OvfKind = enum { add, sub, mul };
        inline for ([_]OvfKind{ .add, .sub, .mul }) |kind| {
            var f = Func.init(c.name, t64);
            defer f.deinit(gpa);
            // Pack (res << 1) | ovf into i64 return value so evalSsaFunc checks both simultaneously.
            try f.addRetType(gpa, .i64);
            const bb0 = try f.addBlock(gpa);
            const raw_a = try f.addBlockParam(gpa, bb0, c.sty);
            const raw_b = try f.addBlockParam(gpa, bb0, c.sty);
            const max_c = try f.addIconst(gpa, bb0, c.sty, all_ones);
            const am = try f.appendInst(gpa, bb0, .bit_and, c.sty, .{ .bin = .{ .a = raw_a, .b = max_c } });
            const bm = try f.appendInst(gpa, bb0, .bit_and, c.sty, .{ .bin = .{ .a = raw_b, .b = max_c } });
            const res: ir.InstId, const ovf: ir.InstId = switch (kind) {
                .add => blk: {
                    const s = try f.appendInst(gpa, bb0, .add, c.sty, .{ .bin = .{ .a = am, .b = bm } });
                    const o = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ugt, .a = s, .b = max_c } });
                    const r = try f.appendInst(gpa, bb0, .bit_and, c.sty, .{ .bin = .{ .a = s, .b = max_c } });
                    break :blk .{ r, o };
                },
                .sub => blk: {
                    const d = try f.appendInst(gpa, bb0, .sub, c.sty, .{ .bin = .{ .a = am, .b = bm } });
                    const o = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = am, .b = bm } });
                    const r = try f.appendInst(gpa, bb0, .bit_and, c.sty, .{ .bin = .{ .a = d, .b = max_c } });
                    break :blk .{ r, o };
                },
                .mul => blk: {
                    const m = try emitMulOvf(&f, bb0, c.sty, c.ob, am, bm);
                    const r = try f.appendInst(gpa, bb0, .bit_and, c.sty, .{ .bin = .{ .a = m.lo, .b = max_c } });
                    break :blk .{ r, m.ovf };
                },
            };
            const res64 = if (c.sty == .i64) res else try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = res } });
            const ovf64 = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = ovf } });
            const one64 = try f.addIconst(gpa, bb0, .i64, 1);
            const sh = try f.appendInst(gpa, bb0, .shl, .i64, .{ .bin = .{ .a = res64, .b = one64 } });
            const packed_ret = try f.appendInst(gpa, bb0, .bit_or, .i64, .{ .bin = .{ .a = sh, .b = ovf64 } });
            _ = try f.addRet(gpa, bb0, &.{packed_ret});

            try verify_mod.verify(gpa, &f);

            switch (kind) {
                .add => {
                    // Exact fit: all_ones + 0 -> (all_ones, 0)
                    try testing.expect(EvalResult.eql(.{ .ok = (all_ones << 1) | 0 }, evalSsaFunc(&f, &.{ all_ones | c.dirty_hi, 0 | c.dirty_hi })));
                    // Overflow wrap: all_ones + 1 -> (0, 1)
                    try testing.expect(EvalResult.eql(.{ .ok = (0 << 1) | 1 }, evalSsaFunc(&f, &.{ all_ones | c.dirty_hi, 1 | c.dirty_hi })));
                    // Overflow wrap: all_ones + all_ones -> (all_ones - 1, 1)
                    try testing.expect(EvalResult.eql(.{ .ok = ((all_ones - 1) << 1) | 1 }, evalSsaFunc(&f, &.{ all_ones, all_ones })));
                },
                .sub => {
                    // Exact fit: all_ones - all_ones -> (0, 0)
                    try testing.expect(EvalResult.eql(.{ .ok = (0 << 1) | 0 }, evalSsaFunc(&f, &.{ all_ones | c.dirty_hi, all_ones | c.dirty_hi })));
                    // Underflow wrap: 0 - 1 -> (all_ones, 1)
                    try testing.expect(EvalResult.eql(.{ .ok = (all_ones << 1) | 1 }, evalSsaFunc(&f, &.{ 0 | c.dirty_hi, 1 | c.dirty_hi })));
                },
                .mul => {
                    // Exact fit: all_ones * 1 -> (all_ones, 0)
                    try testing.expect(EvalResult.eql(.{ .ok = (all_ones << 1) | 0 }, evalSsaFunc(&f, &.{ c.fit_a | c.dirty_hi, c.fit_b | c.dirty_hi })));
                    // Overflow wrap with masked result in 0..all_ones and ovf == 1
                    const expected_lo = (@as(u128, c.ovf_a) * @as(u128, c.ovf_b)) & all_ones;
                    try testing.expect(EvalResult.eql(.{ .ok = (@as(u64, @intCast(expected_lo)) << 1) | 1 }, evalSsaFunc(&f, &.{ c.ovf_a | c.dirty_hi, c.ovf_b | c.dirty_hi })));
                    // For u45, also test hi_nz-only overflow: (1 << 32) * (1 << 32) = 1 << 64 (hi == 1, lo == 0 <= all_ones)
                    if (c.ob == 45) {
                        const p32 = (@as(u64, 1) << 32);
                        try testing.expect(EvalResult.eql(.{ .ok = (0 << 1) | 1 }, evalSsaFunc(&f, &.{ p32 | c.dirty_hi, p32 | c.dirty_hi })));
                    }
                },
            }

            var cfg = try Cfg.compute(gpa, &f);
            defer cfg.deinit(gpa);
            var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
            defer isel_res.deinit(gpa);
            var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
            defer alloc.deinit(gpa);
        }
    }
}

test "Phase 24 AArch64: 3-byte packed host load/store preserves sentinel byte +3" {
    const gpa = testing.allocator;
    const t64: TargetConfig = .{ .ptr_bits = 64, .endian = .little };
    var f = Func.init("p24_packed3_rmw", t64);
    defer f.deinit(gpa);
    try f.addRetType(gpa, .i64);

    const bb0 = try f.addBlock(gpa);
    const p_in = try f.addBlockParam(gpa, bb0, .i32); // 24-bit initial word (bits 24..31 ignored)
    const p_mid = try f.addBlockParam(gpa, bb0, .i32); // new byte for bits 8..15

    // 4-byte slot where byte +3 holds sentinel 0xDE that must remain untouched.
    const slot = try f.addSlot(gpa, .{ .size = 4, .alignment = 4 });
    const base = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = slot, .off = 0 } });
    const flags = ir.MemFlags.fromAlign(1);
    const flags2 = ir.MemFlags.fromAlign(1);

    // Seed byte +3 with sentinel 0xDE.
    const sent = try f.addIconst(gpa, bb0, .i8, 0xDE);
    _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = base, .val = sent, .off = 3, .flags = flags } });

    // Store initial 3-byte host value (same IR as emitStoreHostInt host_bytes==3).
    const sh16 = try f.addIconst(gpa, bb0, .i32, 16);
    const init_lo = try f.appendInst(gpa, bb0, .trunc, .i16, .{ .un = .{ .a = p_in } });
    _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = base, .val = init_lo, .off = 0, .flags = flags } });
    const init_hi_s = try f.appendInst(gpa, bb0, .shr_u, .i32, .{ .bin = .{ .a = p_in, .b = sh16 } });
    const init_hi = try f.appendInst(gpa, bb0, .trunc, .i8, .{ .un = .{ .a = init_hi_s } });
    _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = base, .val = init_hi, .off = 2, .flags = flags2 } });

    // RMW bits 8..15 via 3-byte load + mask + or + 3-byte store (same IR as lowerPackedStore).
    const old_lo16 = try f.appendInst(gpa, bb0, .load, .i16, .{ .load = .{ .ptr = base, .off = 0, .flags = flags } });
    const old_lo32 = try f.appendInst(gpa, bb0, .zext, .i32, .{ .un = .{ .a = old_lo16 } });
    const old_hi8 = try f.appendInst(gpa, bb0, .load, .i8, .{ .load = .{ .ptr = base, .off = 2, .flags = flags2 } });
    const old_hi32 = try f.appendInst(gpa, bb0, .zext, .i32, .{ .un = .{ .a = old_hi8 } });
    const old_hi_s = try f.appendInst(gpa, bb0, .shl, .i32, .{ .bin = .{ .a = old_hi32, .b = sh16 } });
    const old24 = try f.appendInst(gpa, bb0, .bit_or, .i32, .{ .bin = .{ .a = old_lo32, .b = old_hi_s } });

    const clear_m = try f.addIconst(gpa, bb0, .i32, 0x00FF00FF);
    const cleared = try f.appendInst(gpa, bb0, .bit_and, .i32, .{ .bin = .{ .a = old24, .b = clear_m } });
    const m255 = try f.addIconst(gpa, bb0, .i32, 0xFF);
    const mid_m = try f.appendInst(gpa, bb0, .bit_and, .i32, .{ .bin = .{ .a = p_mid, .b = m255 } });
    const sh8 = try f.addIconst(gpa, bb0, .i32, 8);
    const placed = try f.appendInst(gpa, bb0, .shl, .i32, .{ .bin = .{ .a = mid_m, .b = sh8 } });
    const new24 = try f.appendInst(gpa, bb0, .bit_or, .i32, .{ .bin = .{ .a = cleared, .b = placed } });

    const new_lo = try f.appendInst(gpa, bb0, .trunc, .i16, .{ .un = .{ .a = new24 } });
    _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = base, .val = new_lo, .off = 0, .flags = flags } });
    const new_hi_s = try f.appendInst(gpa, bb0, .shr_u, .i32, .{ .bin = .{ .a = new24, .b = sh16 } });
    const new_hi = try f.appendInst(gpa, bb0, .trunc, .i8, .{ .un = .{ .a = new_hi_s } });
    _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = base, .val = new_hi, .off = 2, .flags = flags2 } });

    // Read full 32-bit word back to verify byte +3 sentinel is still 0xDE.
    const full32 = try f.appendInst(gpa, bb0, .load, .i32, .{ .load = .{ .ptr = base, .off = 0, .flags = ir.MemFlags.fromAlign(4) } });
    const ret64 = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = full32 } });
    _ = try f.addRet(gpa, bb0, &.{ret64});

    try verify_mod.verify(gpa, &f);

    // Initial 0xAA_123456 (upper byte 0xAA must be ignored), replace middle byte with 0xBC => 0xDE_12BC56.
    try testing.expect(EvalResult.eql(.{ .ok = 0xDE12BC56 }, evalSsaFunc(&f, &.{ 0xAA123456, 0x1BC })));
    // Initial 0x00_000001, replace middle byte with 0xFF => 0xDE_00FF01.
    try testing.expect(EvalResult.eql(.{ .ok = 0xDE00FF01 }, evalSsaFunc(&f, &.{ 0x00000001, 0xFF })));

    var cfg = try Cfg.compute(gpa, &f);
    defer cfg.deinit(gpa);
    var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
    defer isel_res.deinit(gpa);
    var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
    defer alloc.deinit(gpa);
}

test "Phase 24 AArch64: optional scalar equality diamond CFG (?u7 masked)" {
    const gpa = testing.allocator;
    const t64: TargetConfig = .{ .ptr_bits = 64, .endian = .little };
    for ([_]bool{ true, false }) |is_eq| {
        var f = Func.init(if (is_eq) "p24_opt_eq" else "p24_opt_ne", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const a_nn = try f.addBlockParam(gpa, bb0, .i1);
        const a_val = try f.addBlockParam(gpa, bb0, .i8);
        const b_nn = try f.addBlockParam(gpa, bb0, .i1);
        const b_val = try f.addBlockParam(gpa, bb0, .i8);

        const sa = try f.addSlot(gpa, .{ .size = 2, .alignment = 1 });
        const sb = try f.addSlot(gpa, .{ .size = 2, .alignment = 1 });
        const pa = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = sa, .off = 0 } });
        const pb = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = sb, .off = 0 } });
        const fl = ir.MemFlags.fromAlign(1);
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = pa, .val = a_val, .off = 0, .flags = fl } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = pb, .val = b_val, .off = 0, .flags = fl } });

        const same_tag = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = a_nn, .b = b_nn } });
        const both_nn = try f.appendInst(gpa, bb0, .bit_and, .i1, .{ .bin = .{ .a = a_nn, .b = b_nn } });
        const bb_pay = try f.addBlock(gpa);
        const bb_tag = try f.addBlock(gpa);
        const bb_merge = try f.addBlock(gpa);
        const res_p = try f.addBlockParam(gpa, bb_merge, .i1);
        _ = try f.addBrIf(gpa, bb0, both_nn, bb_pay, &.{}, bb_tag, &.{});

        // Tag-only path.
        const tag_res = if (is_eq) same_tag else blk: {
            const one = try f.addIconst(gpa, bb_tag, .i1, 1);
            break :blk try f.appendInst(gpa, bb_tag, .bit_xor, .i1, .{ .bin = .{ .a = same_tag, .b = one } });
        };
        _ = try f.addJmp(gpa, bb_tag, bb_merge, &.{tag_res});

        // Payload path: mask to u7 (0x7F) before comparison.
        const a_ld = try f.appendInst(gpa, bb_pay, .load, .i8, .{ .load = .{ .ptr = pa, .off = 0, .flags = fl } });
        const b_ld = try f.appendInst(gpa, bb_pay, .load, .i8, .{ .load = .{ .ptr = pb, .off = 0, .flags = fl } });
        const m7 = try f.addIconst(gpa, bb_pay, .i8, 0x7F);
        const a_m = try f.appendInst(gpa, bb_pay, .bit_and, .i8, .{ .bin = .{ .a = a_ld, .b = m7 } });
        const b_m = try f.appendInst(gpa, bb_pay, .bit_and, .i8, .{ .bin = .{ .a = b_ld, .b = m7 } });
        const pay_res = try f.appendInst(gpa, bb_pay, .icmp, .i1, .{
            .icmp = .{ .cond = if (is_eq) .eq else .ne, .a = a_m, .b = b_m },
        });
        _ = try f.addJmp(gpa, bb_pay, bb_merge, &.{pay_res});

        const out64 = try f.appendInst(gpa, bb_merge, .zext, .i64, .{ .un = .{ .a = res_p } });
        _ = try f.addRet(gpa, bb_merge, &.{out64});

        try verify_mod.verify(gpa, &f);

        const eq_val: u64 = if (is_eq) 1 else 0;
        const ne_val: u64 = if (is_eq) 0 else 1;

        // null vs null (different poison payloads must NOT be compared)
        try testing.expect(EvalResult.eql(.{ .ok = eq_val }, evalSsaFunc(&f, &.{ 0, 0xAA, 0, 0x55 })));
        // null vs Some(42)
        try testing.expect(EvalResult.eql(.{ .ok = ne_val }, evalSsaFunc(&f, &.{ 0, 42, 1, 42 })));
        // Some(42) vs null
        try testing.expect(EvalResult.eql(.{ .ok = ne_val }, evalSsaFunc(&f, &.{ 1, 42, 0, 42 })));
        // Some(0x85) vs Some(0x05) -> both equal 5 as u7
        try testing.expect(EvalResult.eql(.{ .ok = eq_val }, evalSsaFunc(&f, &.{ 1, 0x85, 1, 0x05 })));
        // Some(5) vs Some(6)
        try testing.expect(EvalResult.eql(.{ .ok = ne_val }, evalSsaFunc(&f, &.{ 1, 5, 1, 6 })));

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
    }
}

test "Phase 25 AArch64: error_name lazy_sym table lookup selects cleanly" {
    const gpa = testing.allocator;
    const target: ir.TargetConfig = .{};
    var f = Func.init("error_name_p25", target);
    defer f.deinit(gpa);

    try f.addRetType(gpa, .ptr);
    try f.addRetType(gpa, .i64);
    const bb0 = try f.addBlock(gpa);
    const err_p = try f.addBlockParam(gpa, bb0, .i16);

    const lazy_id = try f.addLazySym(gpa, 1, 42);
    // Deduplication: adding the same (kind, ty) must return the same dense id.
    try testing.expectEqual(lazy_id, try f.addLazySym(gpa, 1, 42));
    // Distinct kind must allocate a distinct id.
    try testing.expect(lazy_id != try f.addLazySym(gpa, 0, 42));

    const err_i64 = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = err_p } });
    const base = try f.appendInst(gpa, bb0, .sym_addr, .ptr, .{ .sym = .{ .kind = .lazy_sym, .id = lazy_id } });
    const sh2 = try f.addIconst(gpa, bb0, .i64, 2);
    const entry_off = try f.appendInst(gpa, bb0, .shl, .i64, .{ .bin = .{ .a = err_i64, .b = sh2 } });
    const entry_ptr = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = base, .b = entry_off } });
    const start_u32 = try f.appendInst(gpa, bb0, .load, .i32, .{ .load = .{ .ptr = entry_ptr, .off = 0, .flags = ir.MemFlags.fromAlign(4) } });
    const end_u32 = try f.appendInst(gpa, bb0, .load, .i32, .{ .load = .{ .ptr = entry_ptr, .off = 4, .flags = ir.MemFlags.fromAlign(4) } });
    const start_i64 = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = start_u32 } });
    const name_ptr = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = base, .b = start_i64 } });
    const one = try f.addIconst(gpa, bb0, .i32, 1);
    const end_m1 = try f.appendInst(gpa, bb0, .sub, .i32, .{ .bin = .{ .a = end_u32, .b = one } });
    const len_u32 = try f.appendInst(gpa, bb0, .sub, .i32, .{ .bin = .{ .a = end_m1, .b = start_u32 } });
    const name_len = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = len_u32 } });
    _ = try f.addRet(gpa, bb0, &.{ name_ptr, name_len });

    try verify_mod.verify(gpa, &f);

    var cfg = try Cfg.compute(gpa, &f);
    defer cfg.deinit(gpa);
    var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
    defer isel_res.deinit(gpa);
    try testing.expectEqual(@as(usize, 1), isel_res.syms.items.len);
    try testing.expectEqual(ir.SymKind.lazy_sym, isel_res.syms.items[0].kind);
    try testing.expectEqual(lazy_id, isel_res.syms.items[0].id);
    var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
    defer alloc.deinit(gpa);
}

test "Phase 25 AArch64: tag_name branchless select chain over uav slices" {
    const gpa = testing.allocator;
    const target: ir.TargetConfig = .{};
    var f = Func.init("tag_name_p25", target);
    defer f.deinit(gpa);

    try f.addRetType(gpa, .ptr);
    try f.addRetType(gpa, .i64);
    const bb0 = try f.addBlock(gpa);
    const tag_p = try f.addBlockParam(gpa, bb0, .i8);

    const uav0 = try f.addUav(gpa, 100, 200);
    const uav1 = try f.addUav(gpa, 101, 201);
    const uav2 = try f.addUav(gpa, 102, 202);
    var acc_ptr = try f.appendInst(gpa, bb0, .sym_addr, .ptr, .{ .sym = .{ .kind = .uav, .id = uav0 } });
    var acc_len = try f.addIconst(gpa, bb0, .i64, 3);

    const cands = [_]struct { tag: u64, uav: u32, len: u64 }{
        .{ .tag = 1, .uav = uav1, .len = 5 },
        .{ .tag = 2, .uav = uav2, .len = 7 },
    };
    for (cands) |cand| {
        const cp = try f.appendInst(gpa, bb0, .sym_addr, .ptr, .{ .sym = .{ .kind = .uav, .id = cand.uav } });
        const cl = try f.addIconst(gpa, bb0, .i64, cand.len);
        const ct = try f.addIconst(gpa, bb0, .i8, cand.tag);
        const is_eq = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = tag_p, .b = ct } });
        acc_ptr = try f.appendInst(gpa, bb0, .select, .ptr, .{ .select = .{ .cond = is_eq, .t = cp, .f = acc_ptr } });
        acc_len = try f.appendInst(gpa, bb0, .select, .i64, .{ .select = .{ .cond = is_eq, .t = cl, .f = acc_len } });
    }
    _ = try f.addRet(gpa, bb0, &.{ acc_ptr, acc_len });

    try verify_mod.verify(gpa, &f);

    var cfg = try Cfg.compute(gpa, &f);
    defer cfg.deinit(gpa);
    var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
    defer isel_res.deinit(gpa);
    try testing.expectEqual(@as(usize, 3), isel_res.syms.items.len);
    var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
    defer alloc.deinit(gpa);
}

test "Phase 25 AArch64: signed i7 canonicalization matches LEB128 sign extension and fits check" {
    const gpa = testing.allocator;
    const target: ir.TargetConfig = .{};
    var f = Func.init("i7_leb128_p25", target);
    defer f.deinit(gpa);

    try f.addRetType(gpa, .i64);
    const bb0 = try f.addBlock(gpa);
    const raw_byte = try f.addBlockParam(gpa, bb0, .i8);
    // Shift amount simulating `bits_overflowed` in `takeLeb128` (in 0..6)
    const ovf_sh = try f.addBlockParam(gpa, bb0, .i8);
    const rem_sh = try f.addBlockParam(gpa, bb0, .i8);

    // Canonicalize raw byte -> i7 via `(x << 1) >>s 1`.
    const c1 = try f.addIconst(gpa, bb0, .i8, 1);
    const c6 = try f.addIconst(gpa, bb0, .i8, 6);
    const shl1 = try f.appendInst(gpa, bb0, .shl, .i8, .{ .bin = .{ .a = raw_byte, .b = c1 } });
    const bits = try f.appendInst(gpa, bb0, .shr_s, .i8, .{ .bin = .{ .a = shl1, .b = c1 } });

    // `shifted_bits: i7 = bits << ovf_sh`, re-canonicalized to i7.
    const sh_raw = try f.appendInst(gpa, bb0, .shl, .i8, .{ .bin = .{ .a = bits, .b = ovf_sh } });
    const sh_l1 = try f.appendInst(gpa, bb0, .shl, .i8, .{ .bin = .{ .a = sh_raw, .b = c1 } });
    const shifted = try f.appendInst(gpa, bb0, .shr_s, .i8, .{ .bin = .{ .a = sh_l1, .b = c1 } });

    const value_sign = try f.appendInst(gpa, bb0, .shr_s, .i8, .{ .bin = .{ .a = shifted, .b = c6 } });
    const bits_sign = try f.appendInst(gpa, bb0, .shr_s, .i8, .{ .bin = .{ .a = bits, .b = rem_sh } });
    const fits = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = bits_sign, .b = value_sign } });

    // Pack `(fits << 8) | (value_sign & 0xff)` for verification.
    const fits64 = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = fits } });
    const sh8 = try f.addIconst(gpa, bb0, .i64, 8);
    const hi = try f.appendInst(gpa, bb0, .shl, .i64, .{ .bin = .{ .a = fits64, .b = sh8 } });
    const lo = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = value_sign } });
    const out = try f.appendInst(gpa, bb0, .bit_or, .i64, .{ .bin = .{ .a = hi, .b = lo } });
    _ = try f.addRet(gpa, bb0, &.{out});

    try verify_mod.verify(gpa, &f);

    // raw=0x7F (i7 = -1), ovf=3 (4 bits remaining): shifted=-8 -> value_sign=-1, bits_sign=-1 -> fits=1
    try testing.expect(EvalResult.eql(.{ .ok = (1 << 8) | 0xFF }, evalSsaFunc(&f, &.{ 0x7F, 3, 4 })));
    // raw=0xFF (dirty MSB, still i7 = -1): must match 0x7F!
    try testing.expect(EvalResult.eql(.{ .ok = (1 << 8) | 0xFF }, evalSsaFunc(&f, &.{ 0xFF, 3, 4 })));
    // raw=0x80 (dirty MSB, i7 = 0): value_sign=0, bits_sign=0 -> fits=1
    try testing.expect(EvalResult.eql(.{ .ok = (1 << 8) | 0x00 }, evalSsaFunc(&f, &.{ 0x80, 3, 4 })));
    // raw=0x3F (i7 = 63), ovf=3 (4 bits remaining): bit3=1 so value_sign=-1, bits_sign=3 -> fits=0
    try testing.expect(EvalResult.eql(.{ .ok = (0 << 8) | 0xFF }, evalSsaFunc(&f, &.{ 0x3F, 3, 4 })));
    // raw=0x07 (i7 = 7), ovf=3: bit3=0 -> value_sign=0, bits_sign=0 -> fits=1
    try testing.expect(EvalResult.eql(.{ .ok = (1 << 8) | 0x00 }, evalSsaFunc(&f, &.{ 0x07, 3, 4 })));

    var cfg = try Cfg.compute(gpa, &f);
    defer cfg.deinit(gpa);
    var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
    defer isel_res.deinit(gpa);
    var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
    defer alloc.deinit(gpa);
}

test "Phase 25 Round 2: verify rejects out-of-bounds lazy_sym and i7 canon equality/abs" {
    const gpa = testing.allocator;
    const target: ir.TargetConfig = .{};

    // Out-of-bounds `.lazy_sym` id must fail verification with `error.InvalidInstRef`.
    {
        var f = Func.init("bad_lazy_sym_p25r2", target);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .ptr);
        const bb0 = try f.addBlock(gpa);
        const p = try f.appendInst(gpa, bb0, .sym_addr, .ptr, .{ .sym = .{ .kind = .lazy_sym, .id = 0 } });
        _ = try f.addRet(gpa, bb0, &.{p});
        try testing.expectError(error.InvalidInstRef, verify_mod.verify(gpa, &f));
    }

    // `i7` canonicalization equality: dirty-MSB `0xFF` (-1) equals clean `0x7F` (-1),
    // and `abs` on canonicalized `i7` returns exact magnitude including `abs(-64) == 64`.
    {
        var f = Func.init("i7_canon_eq_abs_p25r2", target);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const raw_a = try f.addBlockParam(gpa, bb0, .i8);
        const raw_b = try f.addBlockParam(gpa, bb0, .i8);

        const c1 = try f.addIconst(gpa, bb0, .i8, 1);
        const c0 = try f.addIconst(gpa, bb0, .i8, 0);
        const a_shl = try f.appendInst(gpa, bb0, .shl, .i8, .{ .bin = .{ .a = raw_a, .b = c1 } });
        const a_c = try f.appendInst(gpa, bb0, .shr_s, .i8, .{ .bin = .{ .a = a_shl, .b = c1 } });
        const b_shl = try f.appendInst(gpa, bb0, .shl, .i8, .{ .bin = .{ .a = raw_b, .b = c1 } });
        const b_c = try f.appendInst(gpa, bb0, .shr_s, .i8, .{ .bin = .{ .a = b_shl, .b = c1 } });

        const eq = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = a_c, .b = b_c } });
        const is_neg = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .slt, .a = a_c, .b = c0 } });
        const neg_a = try f.appendInst(gpa, bb0, .neg, .i8, .{ .un = .{ .a = a_c } });
        const abs_a = try f.appendInst(gpa, bb0, .select, .i8, .{ .select = .{ .cond = is_neg, .t = neg_a, .f = a_c } });

        const eq64 = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = eq } });
        const sh8 = try f.addIconst(gpa, bb0, .i64, 8);
        const hi = try f.appendInst(gpa, bb0, .shl, .i64, .{ .bin = .{ .a = eq64, .b = sh8 } });
        const lo = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = abs_a } });
        const out = try f.appendInst(gpa, bb0, .bit_or, .i64, .{ .bin = .{ .a = hi, .b = lo } });
        _ = try f.addRet(gpa, bb0, &.{out});

        try verify_mod.verify(gpa, &f);

        // 0x7F (-1) vs 0xFF (-1): equal=1, abs=1
        try testing.expect(EvalResult.eql(.{ .ok = (1 << 8) | 1 }, evalSsaFunc(&f, &.{ 0x7F, 0xFF })));
        // 0xC0 (-64) vs 0x40 (-64): equal=1, abs=64
        try testing.expect(EvalResult.eql(.{ .ok = (1 << 8) | 64 }, evalSsaFunc(&f, &.{ 0xC0, 0x40 })));
        // 0xBF (63) vs 0x7F (-1): equal=0, abs=63
        try testing.expect(EvalResult.eql(.{ .ok = (0 << 8) | 63 }, evalSsaFunc(&f, &.{ 0xBF, 0x7F })));
    }
}

test "Phase 26 AArch64: odd-width pair load/store and byte_swap (u72, u80, u120, u128)" {
    const gpa = testing.allocator;
    const t64: ir.TargetConfig = .{ .ptr_bits = 64, .endian = .little };

    const emitLoadBytesToU64 = struct {
        fn call(
            f: *Func,
            a: std.mem.Allocator,
            bb: ir.BlockId,
            ptr_id: ir.InstId,
            base_off: i32,
            byte_count: u64,
        ) !ir.InstId {
            var off: u64 = 0;
            var acc: ?ir.InstId = null;
            while (off < byte_count) {
                const rem = byte_count - off;
                const chunk: u64, const sty: ir.ScalarType = if (rem >= 8)
                    .{ 8, .i64 }
                else if (rem >= 4)
                    .{ 4, .i32 }
                else if (rem >= 2)
                    .{ 2, .i16 }
                else
                    .{ 1, .i8 };
                const raw = try f.appendInst(a, bb, .load, sty, .{
                    .load = .{ .ptr = ptr_id, .off = base_off + @as(i32, @intCast(off)), .flags = ir.MemFlags.fromAlign(1) },
                });
                const ext = if (sty == .i64)
                    raw
                else
                    try f.appendInst(a, bb, .zext, .i64, .{ .un = .{ .a = raw } });
                const part = if (off == 0) ext else blk: {
                    const sh_c = try f.addIconst(a, bb, .i64, off * 8);
                    break :blk try f.appendInst(a, bb, .shl, .i64, .{ .bin = .{ .a = ext, .b = sh_c } });
                };
                acc = if (acc) |prev|
                    try f.appendInst(a, bb, .bit_or, .i64, .{ .bin = .{ .a = prev, .b = part } })
                else
                    part;
                off += chunk;
            }
            return acc.?;
        }
    }.call;

    const emitStoreU64Bytes = struct {
        fn call(
            f: *Func,
            a: std.mem.Allocator,
            bb: ir.BlockId,
            ptr_id: ir.InstId,
            base_off: i32,
            val: ir.InstId,
            byte_count: u64,
        ) !void {
            var off: u64 = 0;
            while (off < byte_count) {
                const rem = byte_count - off;
                const chunk: u64, const sty: ir.ScalarType = if (rem >= 8)
                    .{ 8, .i64 }
                else if (rem >= 4)
                    .{ 4, .i32 }
                else if (rem >= 2)
                    .{ 2, .i16 }
                else
                    .{ 1, .i8 };
                const shifted = if (off == 0) val else blk: {
                    const sh_c = try f.addIconst(a, bb, .i64, off * 8);
                    break :blk try f.appendInst(a, bb, .shr_u, .i64, .{ .bin = .{ .a = val, .b = sh_c } });
                };
                const part = if (sty == .i64)
                    shifted
                else
                    try f.appendInst(a, bb, .trunc, sty, .{ .un = .{ .a = shifted } });
                _ = try f.appendInst(a, bb, .store, .void, .{
                    .store = .{ .ptr = ptr_id, .val = part, .off = base_off + @as(i32, @intCast(off)), .flags = ir.MemFlags.fromAlign(1) },
                });
                off += chunk;
            }
        }
    }.call;

    const emitCanonHi = struct {
        fn call(f: *Func, a: std.mem.Allocator, bb: ir.BlockId, hi: ir.InstId, bits: u16, signed: bool) !ir.InstId {
            if (bits == 128) return hi;
            const hi_bits: u6 = @intCast(bits - 64);
            if (!signed) {
                const mask: u64 = (@as(u64, 1) << hi_bits) - 1;
                const m_c = try f.addIconst(a, bb, .i64, mask);
                return f.appendInst(a, bb, .bit_and, .i64, .{ .bin = .{ .a = hi, .b = m_c } });
            }
            const sh: u64 = 64 - @as(u64, hi_bits);
            const sh_c = try f.addIconst(a, bb, .i64, sh);
            const tmp = try f.appendInst(a, bb, .shl, .i64, .{ .bin = .{ .a = hi, .b = sh_c } });
            return f.appendInst(a, bb, .shr_s, .i64, .{ .bin = .{ .a = tmp, .b = sh_c } });
        }
    }.call;

    // 1. Odd-width pair store + load with sentinel guard bytes after defined width.
    const rw_specs = [_]struct {
        name: []const u8,
        bits: u16,
        signed: bool,
        in_hi: u64,
        expect_hi: u64,
    }{
        .{ .name = "p26_rw_u72", .bits = 72, .signed = false, .in_hi = 0xDEAD_BEEF_CAFE_00AB, .expect_hi = 0xAB },
        .{ .name = "p26_rw_i80", .bits = 80, .signed = true, .in_hi = 0x0000_0000_0000_8001, .expect_hi = 0xFFFF_FFFF_FFFF_8001 },
        .{ .name = "p26_rw_u88", .bits = 88, .signed = false, .in_hi = 0xFFFF_FFFF_FF_112233, .expect_hi = 0x0000_0000_00_112233 },
        .{ .name = "p26_rw_u104", .bits = 104, .signed = false, .in_hi = 0xFFFFFF_1122334455, .expect_hi = 0x000000_1122334455 },
        .{ .name = "p26_rw_u112", .bits = 112, .signed = false, .in_hi = 0xFFFF_112233445566, .expect_hi = 0x0000_112233445566 },
        .{ .name = "p26_rw_u120", .bits = 120, .signed = false, .in_hi = 0xFF_11223344556677, .expect_hi = 0x00_11223344556677 },
        .{ .name = "p26_rw_i65", .bits = 65, .signed = true, .in_hi = 0x0000_0000_0000_00FE, .expect_hi = 0x0000_0000_0000_0000 },
        .{ .name = "p26_rw_i65_neg", .bits = 65, .signed = true, .in_hi = 0x0000_0000_0000_0001, .expect_hi = 0xFFFF_FFFF_FFFF_FFFF },
    };
    for (rw_specs) |spec| {
        const hi_bytes: u64 = (@as(u64, spec.bits - 64) + 7) / 8;
        var f = Func.init(spec.name, t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb = try f.addBlock(gpa);
        const in_lo = try f.addBlockParam(gpa, bb, .i64);
        const in_hi = try f.addBlockParam(gpa, bb, .i64);

        const ss0 = try f.addSlot(gpa, .{ .size = 16, .alignment = 16 });
        const slot = try f.appendInst(gpa, bb, .stack_addr, .ptr, .{ .slot_off = .{ .slot = ss0, .off = 0 } });
        // Pre-fill upper 8 bytes with sentinel 0xCC so untouched tail bytes are verifiable.
        const sent = try f.addIconst(gpa, bb, .i64, 0xCCCC_CCCC_CCCC_CCCC);
        _ = try f.appendInst(gpa, bb, .store, .void, .{
            .store = .{ .ptr = slot, .val = sent, .off = 8, .flags = ir.MemFlags.fromAlign(8) },
        });
        _ = try f.appendInst(gpa, bb, .store, .void, .{
            .store = .{ .ptr = slot, .val = in_lo, .off = 0, .flags = ir.MemFlags.fromAlign(8) },
        });
        const hi_store_c = try emitCanonHi(&f, gpa, bb, in_hi, spec.bits, spec.signed);
        try emitStoreU64Bytes(&f, gpa, bb, slot, 8, hi_store_c, hi_bytes);

        const raw_hi = try emitLoadBytesToU64(&f, gpa, bb, slot, 8, hi_bytes);
        const loaded_hi = try emitCanonHi(&f, gpa, bb, raw_hi, spec.bits, spec.signed);
        // Check that sentinel bytes at [8 + hi_bytes .. 16] were never overwritten.
        const raw_q = try f.appendInst(gpa, bb, .load, .i64, .{
            .load = .{ .ptr = slot, .off = 8, .flags = ir.MemFlags.fromAlign(8) },
        });
        const keep_mask: u64 = if (hi_bytes == 8) 0 else (@as(u64, 0xFFFF_FFFF_FFFF_FFFF) << @intCast(hi_bytes * 8));
        const km_c = try f.addIconst(gpa, bb, .i64, keep_mask);
        const tail_actual = try f.appendInst(gpa, bb, .bit_and, .i64, .{ .bin = .{ .a = raw_q, .b = km_c } });
        const tail_expect = try f.addIconst(gpa, bb, .i64, 0xCCCC_CCCC_CCCC_CCCC & keep_mask);
        const tail_ok = try f.appendInst(gpa, bb, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = tail_actual, .b = tail_expect } });
        const zero = try f.addIconst(gpa, bb, .i64, 0xBAD);
        const out = try f.appendInst(gpa, bb, .select, .i64, .{ .select = .{ .cond = tail_ok, .t = loaded_hi, .f = zero } });
        _ = try f.addRet(gpa, bb, &.{out});

        try verify_mod.verify(gpa, &f);
        try testing.expect(EvalResult.eql(.{ .ok = spec.expect_hi }, evalSsaFunc(&f, &.{ 0x0123_4567_89AB_CDEF, spec.in_hi })));

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
    }

    // 2. Pair byte_swap for u72, u80, u120, u128 (with junk upper bits in hi for < 128).
    const bswap_specs = [_]struct {
        name: []const u8,
        bits: u16,
        in_lo: u64,
        in_hi: u64,
        exp_lo: u64,
        exp_hi: u64,
    }{
        .{
            .name = "p26_bswap_u72",
            .bits = 72,
            .in_lo = 0x1122_3344_5566_7788,
            .in_hi = 0xDEAD_BEEF_CAFE_BFAA,
            .exp_lo = 0x7766_5544_3322_11AA,
            .exp_hi = 0x0000_0000_0000_0088,
        },
        .{
            .name = "p26_bswap_u80",
            .bits = 80,
            .in_lo = 0x1122_3344_5566_7788,
            .in_hi = 0xDEAD_BEEF_CAFE_99AA,
            .exp_lo = 0x6655_4433_2211_AA99,
            .exp_hi = 0x0000_0000_0000_8877,
        },
        .{
            .name = "p26_bswap_u120",
            .bits = 120,
            .in_lo = 0x1122_3344_5566_7788,
            .in_hi = 0xFF_99AA_BBCC_DDEE00,
            .exp_lo = 0x1100_EEDD_CCBB_AA99,
            .exp_hi = 0x0088_7766_5544_3322,
        },
        .{
            .name = "p26_bswap_u128",
            .bits = 128,
            .in_lo = 0x1122_3344_5566_7788,
            .in_hi = 0x99AA_BBCC_DDEE_FF00,
            .exp_lo = 0x00FF_EEDD_CCBB_AA99,
            .exp_hi = 0x8877_6655_4433_2211,
        },
    };
    for (bswap_specs) |spec| {
        var f = Func.init(spec.name, t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb = try f.addBlock(gpa);
        const in_lo = try f.addBlockParam(gpa, bb, .i64);
        const in_hi = try f.addBlockParam(gpa, bb, .i64);
        const want_hi = try f.addBlockParam(gpa, bb, .i1);

        const new_lo_full = try f.appendInst(gpa, bb, .bswap, .i64, .{ .un = .{ .a = in_hi } });
        const new_hi_full = try f.appendInst(gpa, bb, .bswap, .i64, .{ .un = .{ .a = in_lo } });
        var out_lo = new_lo_full;
        var out_hi = new_hi_full;
        if (spec.bits < 128) {
            const shift: u64 = 128 - @as(u64, spec.bits);
            const inv_shift: u64 = 64 - shift;
            const sh_c = try f.addIconst(gpa, bb, .i64, shift);
            const inv_c = try f.addIconst(gpa, bb, .i64, inv_shift);
            const lo_part = try f.appendInst(gpa, bb, .shr_u, .i64, .{ .bin = .{ .a = new_lo_full, .b = sh_c } });
            const carry = try f.appendInst(gpa, bb, .shl, .i64, .{ .bin = .{ .a = new_hi_full, .b = inv_c } });
            out_lo = try f.appendInst(gpa, bb, .bit_or, .i64, .{ .bin = .{ .a = lo_part, .b = carry } });
            out_hi = try f.appendInst(gpa, bb, .shr_u, .i64, .{ .bin = .{ .a = new_hi_full, .b = sh_c } });
        }
        const out = try f.appendInst(gpa, bb, .select, .i64, .{ .select = .{ .cond = want_hi, .t = out_hi, .f = out_lo } });
        _ = try f.addRet(gpa, bb, &.{out});

        try verify_mod.verify(gpa, &f);
        try testing.expect(EvalResult.eql(.{ .ok = spec.exp_lo }, evalSsaFunc(&f, &.{ spec.in_lo, spec.in_hi, 0 })));
        try testing.expect(EvalResult.eql(.{ .ok = spec.exp_hi }, evalSsaFunc(&f, &.{ spec.in_lo, spec.in_hi, 1 })));

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
    }
}

test "Phase 27 AArch64: C.8 odd-ngrn padding param aligns GP pair to even register pair" {
    const gpa = testing.allocator;
    const t64: TargetConfig = .{ .ptr_bits = 64, .endian = .little };
    const A64Op = a64_isel.A64Op;

    // Case 1: 1 prior GP arg (x0), 1 unused .i64 pad (x1), 16B GP pair (x2, x3).
    {
        var f = Func.init("p27_c8_odd_ngrn_x2_x3", t64);
        defer f.deinit(gpa);
        f.abi_cc = .auto;
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const bb1 = try f.addBlock(gpa);
        const p0 = try f.addBlockParam(gpa, bb0, .i64);
        const pad = try f.addBlockParam(gpa, bb0, .i64);
        const lo = try f.addBlockParam(gpa, bb0, .i64);
        const hi = try f.addBlockParam(gpa, bb0, .i64);
        _ = pad;
        _ = try f.addJmp(gpa, bb0, bb1, &.{});

        const s0 = try f.appendInst(gpa, bb1, .add, .i64, .{ .bin = .{ .a = p0, .b = lo } });
        const s1 = try f.appendInst(gpa, bb1, .add, .i64, .{ .bin = .{ .a = s0, .b = hi } });
        _ = try f.addRet(gpa, bb1, &.{s1});

        // Verify simplify_cfg preserves the unused entry block padding parameter.
        _ = try simplify_cfg.run(gpa, &f);
        try verify_mod.verify(gpa, &f);
        try testing.expectEqual(@as(usize, 4), f.blockConst(ir.BlockId.fromIndex(0)).params.items.len);

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);

        var saw_entry_args = false;
        for (isel_res.vfunc.insts.items) |mi| {
            const op: A64Op = @fromBackingInt(@intCast(mi.arch_op));
            if (op == .entry_args) {
                saw_entry_args = true;
                try testing.expectEqual(@as(usize, 4), mi.operands.len);
                const expected = [_]mach.PhysReg{
                    a64_target.gp.x0,
                    a64_target.gp.x1,
                    a64_target.gp.x2,
                    a64_target.gp.x3,
                };
                for (expected, 0..) |exp_reg, idx| {
                    const vop = isel_res.vfunc.operands.items[mi.operands.start + idx];
                    try testing.expect(vop.constraint == .fixed and vop.constraint.fixed == exp_reg);
                    try testing.expectEqual(exp_reg, alloc.operand_regs[mi.operands.start + idx]);
                }
            }
        }
        try testing.expect(saw_entry_args);
    }

    // Case 2: 7 prior GP args (x0..x6), 1 unused .i64 pad (x7) -> ngrn == 8, pair spills to stack.
    {
        var f = Func.init("p27_c8_odd_ngrn_spill", t64);
        defer f.deinit(gpa);
        f.abi_cc = .auto;
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        var p0: ir.InstId = .none;
        for (0..7) |i| {
            const p = try f.addBlockParam(gpa, bb0, .i64);
            if (i == 0) p0 = p;
        }
        // Padding param consumes x7 so the 16B pair spills to incoming stack offset 0.
        const pad = try f.addBlockParam(gpa, bb0, .i64);
        _ = pad;

        const arg_p = try f.appendInst(gpa, bb0, .arg_addr, .ptr, .{ .param_index = 0 });
        const lo = try f.appendInst(gpa, bb0, .load, .i64, .{
            .load = .{ .ptr = arg_p, .off = 0, .flags = ir.MemFlags.fromAlign(16) },
        });
        const hi = try f.appendInst(gpa, bb0, .load, .i64, .{
            .load = .{ .ptr = arg_p, .off = 8, .flags = ir.MemFlags.fromAlign(8) },
        });
        const s0 = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = p0, .b = lo } });
        const s1 = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = s0, .b = hi } });
        _ = try f.addRet(gpa, bb0, &.{s1});

        _ = try simplify_cfg.run(gpa, &f);
        try verify_mod.verify(gpa, &f);
        try testing.expectEqual(@as(usize, 8), f.blockConst(ir.BlockId.fromIndex(0)).params.items.len);

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);

        var saw_entry_args = false;
        var saw_arg_addr = false;
        for (isel_res.vfunc.insts.items) |mi| {
            const op: A64Op = @fromBackingInt(@intCast(mi.arch_op));
            if (op == .entry_args) {
                saw_entry_args = true;
                try testing.expectEqual(@as(usize, 8), mi.operands.len);
                const op7 = isel_res.vfunc.operands.items[mi.operands.start + 7];
                try testing.expect(op7.constraint == .fixed and op7.constraint.fixed == a64_target.gp.x7);
                try testing.expectEqual(a64_target.gp.x7, alloc.operand_regs[mi.operands.start + 7]);
            } else if (op == .arg_addr) {
                saw_arg_addr = true;
                try testing.expectEqual(@as(u32, 0), mi.payload);
            }
        }
        try testing.expect(saw_entry_args);
        try testing.expect(saw_arg_addr);
    }
}

test "Phase 28 AArch64: aapcs64 non-HFA 16B aggregate params (f80.Abi / f128.Abi)" {
    const gpa = testing.allocator;
    const t64: TargetConfig = .{ .ptr_bits = 64, .endian = .little };
    const A64Op = a64_isel.A64Op;

    // Two 16B 8B-aligned non-HFA aapcs64 params (a: f128.Abi, b: f80.Abi) unpacked
    // from (x0, x1) and (x2, x3) into stack slots, then fields loaded and combined.
    {
        var f = Func.init("p28_aapcs64_f128_f80_abi", t64);
        defer f.deinit(gpa);
        f.abi_cc = .aapcs64;
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const a_lo = try f.addBlockParam(gpa, bb0, .i64);
        const a_hi = try f.addBlockParam(gpa, bb0, .i64);
        const b_lo = try f.addBlockParam(gpa, bb0, .i64);
        const b_hi = try f.addBlockParam(gpa, bb0, .i64);

        const flags8 = ir.MemFlags.fromAlign(8);
        const slot_a = try f.addSlot(gpa, .{ .size = 16, .alignment = 8 });
        const ptr_a = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = slot_a, .off = 0 } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = ptr_a, .val = a_lo, .off = 0, .flags = flags8 } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = ptr_a, .val = a_hi, .off = 8, .flags = flags8 } });

        // f80.Abi: extern struct { mantissa: u64, exponent: u16 } (16B, align 8)
        const slot_b = try f.addSlot(gpa, .{ .size = 16, .alignment = 8 });
        const ptr_b = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = slot_b, .off = 0 } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = ptr_b, .val = b_lo, .off = 0, .flags = flags8 } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = ptr_b, .val = b_hi, .off = 8, .flags = flags8 } });

        const a0 = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = ptr_a, .off = 0, .flags = flags8 } });
        const a1 = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = ptr_a, .off = 8, .flags = flags8 } });
        const b0 = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = ptr_b, .off = 0, .flags = flags8 } });
        const b_exp16 = try f.appendInst(gpa, bb0, .load, .i16, .{ .load = .{ .ptr = ptr_b, .off = 8, .flags = ir.MemFlags.fromAlign(2) } });
        const b_exp = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = b_exp16 } });

        const s0 = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = a0, .b = a1 } });
        const s1 = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = b0, .b = b_exp } });
        const s2 = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = s0, .b = s1 } });
        _ = try f.addRet(gpa, bb0, &.{s2});

        try verify_mod.verify(gpa, &f);

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);

        var saw_entry_args = false;
        for (isel_res.vfunc.insts.items) |mi| {
            const op: A64Op = @fromBackingInt(@intCast(mi.arch_op));
            if (op == .entry_args) {
                saw_entry_args = true;
                try testing.expectEqual(@as(usize, 4), mi.operands.len);
                const expected = [_]mach.PhysReg{
                    a64_target.gp.x0,
                    a64_target.gp.x1,
                    a64_target.gp.x2,
                    a64_target.gp.x3,
                };
                for (expected, 0..) |exp_reg, idx| {
                    const vop = isel_res.vfunc.operands.items[mi.operands.start + idx];
                    try testing.expect(vop.constraint == .fixed and vop.constraint.fixed == exp_reg);
                    try testing.expectEqual(exp_reg, alloc.operand_regs[mi.operands.start + idx]);
                }
            }
        }
        try testing.expect(saw_entry_args);
    }

    // >16B non-HFA aapcs64 composite passed by indirect pointer in x0 (AAPCS64 B.4).
    {
        var f = Func.init("p28_aapcs64_indirect_agg", t64);
        defer f.deinit(gpa);
        f.abi_cc = .aapcs64;
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const v0 = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(8) } });
        const v2 = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = p, .off = 16, .flags = ir.MemFlags.fromAlign(8) } });
        const s = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = v0, .b = v2 } });
        _ = try f.addRet(gpa, bb0, &.{s});

        try verify_mod.verify(gpa, &f);

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);

        var saw_entry_args = false;
        for (isel_res.vfunc.insts.items) |mi| {
            const op: A64Op = @fromBackingInt(@intCast(mi.arch_op));
            if (op == .entry_args) {
                saw_entry_args = true;
                try testing.expectEqual(@as(usize, 1), mi.operands.len);
                const vop = isel_res.vfunc.operands.items[mi.operands.start];
                try testing.expect(vop.constraint == .fixed and vop.constraint.fixed == a64_target.gp.x0);
                try testing.expectEqual(a64_target.gp.x0, alloc.operand_regs[mi.operands.start]);
            }
        }
        try testing.expect(saw_entry_args);
    }
}

test "Phase 29 AArch64: sfp_ptr_ty (host_size 10 and 16 packed windows, guard bytes)" {
    const gpa = testing.allocator;
    const t64: TargetConfig = .{ .ptr_bits = 64, .endian = .little };

    // 1. f80.Repr layout (host_size == 10): mantissa u64 at +0, exponent u16 at +8.
    //    Sentinel guard bytes before [0..8) and after [18..24) in a 24-byte stack slot.
    {
        var f = Func.init("p29_f80_packed_rw", t64);
        defer f.deinit(gpa);
        f.abi_cc = .aapcs64;
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const mant = try f.addBlockParam(gpa, bb0, .i64);
        const exp = try f.addBlockParam(gpa, bb0, .i16);

        const slot = try f.addSlot(gpa, .{ .size = 24, .alignment = 8 });
        const slot_base = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = slot, .off = 0 } });
        // Fill all 24 bytes with 0xA5 guard pattern.
        const guard64 = try f.addIconst(gpa, bb0, .i64, 0xa5a5_a5a5_a5a5_a5a5);
        const flags8 = ir.MemFlags.fromAlign(8);
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = slot_base, .val = guard64, .off = 0, .flags = flags8 } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = slot_base, .val = guard64, .off = 8, .flags = flags8 } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = slot_base, .val = guard64, .off = 16, .flags = flags8 } });

        // Base pointer to 10-byte host at slot_base + 8 (align 8; exponent at +8 has subFlags align 8).
        const off8 = try f.addIconst(gpa, bb0, .i64, 8);
        const p = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = slot_base, .b = off8 } });
        const p_exp = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = p, .b = off8 } });

        // Exact IR emitted by lowerPackedStore for byte-aligned scalar fields (clear_mask == 0).
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p, .val = mant, .off = 0, .flags = flags8 } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p_exp, .val = exp, .off = 0, .flags = flags8 } });

        // Exact IR emitted by lowerPackedLoad for mantissa + exponent.
        const ld_mant = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = p, .off = 0, .flags = flags8 } });
        const ld_exp16 = try f.appendInst(gpa, bb0, .load, .i16, .{ .load = .{ .ptr = p_exp, .off = 0, .flags = flags8 } });
        const ld_exp64 = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = ld_exp16 } });

        // Check guard bytes before [0..8), [18..20), and [20..24) remain 0xA5.
        const pre_guard = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = slot_base, .off = 0, .flags = flags8 } });
        const post_g16 = try f.appendInst(gpa, bb0, .load, .i16, .{ .load = .{ .ptr = slot_base, .off = 18, .flags = ir.MemFlags.fromAlign(2) } });
        const post_g32 = try f.appendInst(gpa, bb0, .load, .i32, .{ .load = .{ .ptr = slot_base, .off = 20, .flags = ir.MemFlags.fromAlign(4) } });
        const exp_post16 = try f.addIconst(gpa, bb0, .i16, 0xa5a5);
        const exp_post32 = try f.addIconst(gpa, bb0, .i32, 0xa5a5_a5a5);
        const pre_ok = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = pre_guard, .b = guard64 } });
        const post16_ok = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = post_g16, .b = exp_post16 } });
        const post32_ok = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = post_g32, .b = exp_post32 } });
        const post_ok = try f.appendInst(gpa, bb0, .bit_and, .i1, .{ .bin = .{ .a = post16_ok, .b = post32_ok } });
        const guards_ok = try f.appendInst(gpa, bb0, .bit_and, .i1, .{ .bin = .{ .a = pre_ok, .b = post_ok } });
        const payload = try f.appendInst(gpa, bb0, .bit_xor, .i64, .{ .bin = .{ .a = ld_mant, .b = ld_exp64 } });
        const sentinel = try f.addIconst(gpa, bb0, .i64, 0xdead);
        const out = try f.appendInst(gpa, bb0, .select, .i64, .{ .select = .{ .cond = guards_ok, .t = payload, .f = sentinel } });
        _ = try f.addRet(gpa, bb0, &.{out});

        try verify_mod.verify(gpa, &f);

        const test_mant: u64 = 0x8000_1234_5678_9abc;
        const test_exp: u16 = 0xc001;
        try testing.expect(EvalResult.eql(.{ .ok = test_mant ^ @as(u64, test_exp) }, evalSsaFunc(&f, &.{ test_mant, test_exp })));

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
    }

    // 2. f128.Repr layout (host_size == 16): lo u64 at +0, hi u64 at +8.
    //    Sentinel guard bytes before [0..8) and after [24..32) in a 32-byte stack slot.
    {
        var f = Func.init("p29_f128_packed_rw", t64);
        defer f.deinit(gpa);
        f.abi_cc = .aapcs64;
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const lo = try f.addBlockParam(gpa, bb0, .i64);
        const hi = try f.addBlockParam(gpa, bb0, .i64);

        const slot = try f.addSlot(gpa, .{ .size = 32, .alignment = 16 });
        const slot_base = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = slot, .off = 0 } });
        const guard64 = try f.addIconst(gpa, bb0, .i64, 0x5a5a_5a5a_5a5a_5a5a);
        const flags8 = ir.MemFlags.fromAlign(8);
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = slot_base, .val = guard64, .off = 0, .flags = flags8 } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = slot_base, .val = guard64, .off = 8, .flags = flags8 } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = slot_base, .val = guard64, .off = 16, .flags = flags8 } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = slot_base, .val = guard64, .off = 24, .flags = flags8 } });

        const off8 = try f.addIconst(gpa, bb0, .i64, 8);
        const p = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = slot_base, .b = off8 } });
        const p_hi = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = p, .b = off8 } });

        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p, .val = lo, .off = 0, .flags = flags8 } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p_hi, .val = hi, .off = 0, .flags = flags8 } });
        const ld_lo = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = p, .off = 0, .flags = flags8 } });
        const ld_hi = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = p_hi, .off = 0, .flags = flags8 } });

        const pre_g = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = slot_base, .off = 0, .flags = flags8 } });
        const post_g = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = slot_base, .off = 24, .flags = flags8 } });
        const pre_ok = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = pre_g, .b = guard64 } });
        const post_ok = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = post_g, .b = guard64 } });
        const guards_ok = try f.appendInst(gpa, bb0, .bit_and, .i1, .{ .bin = .{ .a = pre_ok, .b = post_ok } });
        const payload = try f.appendInst(gpa, bb0, .bit_xor, .i64, .{ .bin = .{ .a = ld_lo, .b = ld_hi } });
        const sentinel = try f.addIconst(gpa, bb0, .i64, 0xbeef);
        const out = try f.appendInst(gpa, bb0, .select, .i64, .{ .select = .{ .cond = guards_ok, .t = payload, .f = sentinel } });
        _ = try f.addRet(gpa, bb0, &.{out});

        try verify_mod.verify(gpa, &f);

        const test_lo: u64 = 0x1122_3344_5566_7788;
        const test_hi: u64 = 0x99aa_bbcc_ddee_ff00;
        try testing.expect(EvalResult.eql(.{ .ok = test_lo ^ test_hi }, evalSsaFunc(&f, &.{ test_lo, test_hi })));

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
    }

    // 3. Non-byte-aligned fields inside host_size == 10:
    //    - signed i15 at bit_offset 64 (window byte_off=8, win_bytes=2, local_bit_off=0)
    //    - unsigned u1 sign bit at bit_offset 79 (window byte_off=9, win_bytes=1, local_bit_off=7)
    //    Verifies RMW preserves neighboring bits, sign-extension works, and bytes outside [0..10) stay untouched.
    {
        var f = Func.init("p29_f80_subword_rmw", t64);
        defer f.deinit(gpa);
        f.abi_cc = .aapcs64;
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const new_exp = try f.addBlockParam(gpa, bb0, .i16); // low 15 bits = signed i15

        const slot = try f.addSlot(gpa, .{ .size = 16, .alignment = 8 });
        const slot_base = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = slot, .off = 0 } });
        const guard64 = try f.addIconst(gpa, bb0, .i64, 0xcccc_cccc_cccc_cccc);
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = slot_base, .val = guard64, .off = 0, .flags = ir.MemFlags.fromAlign(8) } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = slot_base, .val = guard64, .off = 8, .flags = ir.MemFlags.fromAlign(8) } });

        // 10-byte host lives at slot_base + 2 (bytes [2..12)).
        const off2 = try f.addIconst(gpa, bb0, .i64, 2);
        const p = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = slot_base, .b = off2 } });
        const off8 = try f.addIconst(gpa, bb0, .i64, 8);
        const off9 = try f.addIconst(gpa, bb0, .i64, 9);
        const p8 = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = p, .b = off8 } });
        const p9 = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = p, .b = off9 } });

        const flags2 = ir.MemFlags.fromAlign(2);
        const flags1 = ir.MemFlags.fromAlign(1);

        // Seed host exponent field at +8 (bytes [10..12)) with sign bit 79 = 1 (0x8000).
        const seed = try f.addIconst(gpa, bb0, .i16, 0x8000);
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p8, .val = seed, .off = 0, .flags = flags2 } });

        // RMW bits 64..79 (i15) in 2-byte window at +8, preserving bit 79.
        const fmask = try f.addIconst(gpa, bb0, .i16, 0x7fff);
        const masked = try f.appendInst(gpa, bb0, .bit_and, .i16, .{ .bin = .{ .a = new_exp, .b = fmask } });
        const old = try f.appendInst(gpa, bb0, .load, .i16, .{ .load = .{ .ptr = p8, .off = 0, .flags = flags2 } });
        const cmask = try f.addIconst(gpa, bb0, .i16, 0x8000);
        const cleared = try f.appendInst(gpa, bb0, .bit_and, .i16, .{ .bin = .{ .a = old, .b = cmask } });
        const merged = try f.appendInst(gpa, bb0, .bit_or, .i16, .{ .bin = .{ .a = cleared, .b = masked } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p8, .val = merged, .off = 0, .flags = flags2 } });

        // Load i15 back and sign-extend from bit 14 to i16.
        const ld16 = try f.appendInst(gpa, bb0, .load, .i16, .{ .load = .{ .ptr = p8, .off = 0, .flags = flags2 } });
        const sh1 = try f.addIconst(gpa, bb0, .i16, 1);
        const up = try f.appendInst(gpa, bb0, .shl, .i16, .{ .bin = .{ .a = ld16, .b = sh1 } });
        const sexp = try f.appendInst(gpa, bb0, .shr_s, .i16, .{ .bin = .{ .a = up, .b = sh1 } });
        const sexp64 = try f.appendInst(gpa, bb0, .sext, .i64, .{ .un = .{ .a = sexp } });

        // Load sign bit (bit 79) via 1-byte window at +9, local_bit_off=7.
        const ld8 = try f.appendInst(gpa, bb0, .load, .i8, .{ .load = .{ .ptr = p9, .off = 0, .flags = flags1 } });
        const sh7 = try f.addIconst(gpa, bb0, .i8, 7);
        const sbit = try f.appendInst(gpa, bb0, .shr_u, .i8, .{ .bin = .{ .a = ld8, .b = sh7 } });
        const sbit64 = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = sbit } });

        // Verify mantissa bytes [2..10) and trailing guard bytes [12..16) are untouched (all 0xCC).
        const pre_g = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = slot_base, .off = 0, .flags = ir.MemFlags.fromAlign(8) } });
        const post_g = try f.appendInst(gpa, bb0, .load, .i32, .{ .load = .{ .ptr = slot_base, .off = 12, .flags = ir.MemFlags.fromAlign(4) } });
        const exp_post = try f.addIconst(gpa, bb0, .i32, 0xcccc_cccc);
        const pre_ok = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = pre_g, .b = guard64 } });
        const post_ok = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = post_g, .b = exp_post } });
        const guards_ok = try f.appendInst(gpa, bb0, .bit_and, .i1, .{ .bin = .{ .a = pre_ok, .b = post_ok } });

        const sh32 = try f.addIconst(gpa, bb0, .i64, 32);
        const sbit_hi = try f.appendInst(gpa, bb0, .shl, .i64, .{ .bin = .{ .a = sbit64, .b = sh32 } });
        const low32 = try f.addIconst(gpa, bb0, .i64, 0xffff_ffff);
        const sexp_lo = try f.appendInst(gpa, bb0, .bit_and, .i64, .{ .bin = .{ .a = sexp64, .b = low32 } });
        const payload = try f.appendInst(gpa, bb0, .bit_or, .i64, .{ .bin = .{ .a = sbit_hi, .b = sexp_lo } });
        const sentinel = try f.addIconst(gpa, bb0, .i64, 0xcafe);
        const out = try f.appendInst(gpa, bb0, .select, .i64, .{ .select = .{ .cond = guards_ok, .t = payload, .f = sentinel } });
        _ = try f.addRet(gpa, bb0, &.{out});

        try verify_mod.verify(gpa, &f);

        // Store i15 = -1 (0x7fff); expect sign bit preserved (1) and sign-extended i15 == -1 (0xffffffff).
        try testing.expect(EvalResult.eql(.{ .ok = (@as(u64, 1) << 32) | 0xffff_ffff }, evalSsaFunc(&f, &.{0x7fff})));
        // Store i15 = +42 (0x002a); expect sign bit preserved (1) and i15 == +42.
        try testing.expect(EvalResult.eql(.{ .ok = (@as(u64, 1) << 32) | 42 }, evalSsaFunc(&f, &.{42})));

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
    }
}

test "Phase 30 AArch64: packed struct pair128 (f80.Repr / f128.Repr) load, store, field, init" {
    const gpa = testing.allocator;
    const t64: TargetConfig = .{ .ptr_bits = 64, .endian = .little };

    // 1. 10-byte f80.Repr (packed struct { mantissa: u64, exponent: u16 }, backing int u80):
    //    Store lo (i64) + trunc hi to i16 at +8, reload lo (i64) + zext i16 at +8 -> i64,
    //    and verify sentinel guard bytes before [0..8) and after [18..20), [20..24) stay untouched.
    {
        var f = Func.init("p30_f80_repr_pair_rw", t64);
        defer f.deinit(gpa);
        f.abi_cc = .aapcs64;
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const mant = try f.addBlockParam(gpa, bb0, .i64);
        const exp_raw = try f.addBlockParam(gpa, bb0, .i64);

        const slot = try f.addSlot(gpa, .{ .size = 24, .alignment = 8 });
        const slot_base = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = slot, .off = 0 } });
        const guard64 = try f.addIconst(gpa, bb0, .i64, 0xa5a5_a5a5_a5a5_a5a5);
        const flags8 = ir.MemFlags.fromAlign(8);
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = slot_base, .val = guard64, .off = 0, .flags = flags8 } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = slot_base, .val = guard64, .off = 8, .flags = flags8 } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = slot_base, .val = guard64, .off = 16, .flags = flags8 } });

        // Exact IR emitted by emitStoreVal / emitLoadVal for pairIntBits == 80 (unsigned):
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = slot_base, .val = mant, .off = 8, .flags = flags8 } });
        const hi16_st = try f.appendInst(gpa, bb0, .trunc, .i16, .{ .un = .{ .a = exp_raw } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = slot_base, .val = hi16_st, .off = 16, .flags = flags8 } });

        const ld_lo = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = slot_base, .off = 8, .flags = flags8 } });
        const ld_hi16 = try f.appendInst(gpa, bb0, .load, .i16, .{ .load = .{ .ptr = slot_base, .off = 16, .flags = flags8 } });
        const ld_hi = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = ld_hi16 } });

        // Verify hi is canonically zero-extended to 16 bits even when caller passed garbage upper 48 bits.
        const sign_flip = try f.addIconst(gpa, bb0, .i64, 0x8000);
        const flipped_hi = try f.appendInst(gpa, bb0, .bit_xor, .i64, .{ .bin = .{ .a = ld_hi, .b = sign_flip } });

        const pre_g = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = slot_base, .off = 0, .flags = flags8 } });
        const post_g16 = try f.appendInst(gpa, bb0, .load, .i16, .{ .load = .{ .ptr = slot_base, .off = 18, .flags = ir.MemFlags.fromAlign(2) } });
        const post_g32 = try f.appendInst(gpa, bb0, .load, .i32, .{ .load = .{ .ptr = slot_base, .off = 20, .flags = ir.MemFlags.fromAlign(4) } });
        const exp_post16 = try f.addIconst(gpa, bb0, .i16, 0xa5a5);
        const exp_post32 = try f.addIconst(gpa, bb0, .i32, 0xa5a5_a5a5);
        const pre_ok = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = pre_g, .b = guard64 } });
        const post16_ok = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = post_g16, .b = exp_post16 } });
        const post32_ok = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = post_g32, .b = exp_post32 } });
        const post_ok = try f.appendInst(gpa, bb0, .bit_and, .i1, .{ .bin = .{ .a = post16_ok, .b = post32_ok } });
        const guards_ok = try f.appendInst(gpa, bb0, .bit_and, .i1, .{ .bin = .{ .a = pre_ok, .b = post_ok } });

        const payload = try f.appendInst(gpa, bb0, .bit_xor, .i64, .{ .bin = .{ .a = ld_lo, .b = flipped_hi } });
        const sentinel = try f.addIconst(gpa, bb0, .i64, 0xdead);
        const out = try f.appendInst(gpa, bb0, .select, .i64, .{ .select = .{ .cond = guards_ok, .t = payload, .f = sentinel } });
        _ = try f.addRet(gpa, bb0, &.{out});

        try verify_mod.verify(gpa, &f);

        const mant_val: u64 = 0x8000_0000_0000_0001;
        // Upper 48 bits 0xdead_beef_cafe must be masked out by trunc.i16 + zext.i64.
        const exp_garbage: u64 = 0xdead_beef_cafe_3fff;
        try testing.expect(EvalResult.eql(.{ .ok = mant_val ^ 0xbfff }, evalSsaFunc(&f, &.{ mant_val, exp_garbage })));

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
    }

    // 2. 16-byte f128.Repr (packed struct { lo: u64, hi: u64 }, backing int u128):
    //    Store/load 16B surrounded by sentinel guard qwords, flip sign bit (bit 127).
    {
        var f = Func.init("p30_f128_repr_pair_rw", t64);
        defer f.deinit(gpa);
        f.abi_cc = .aapcs64;
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const lo = try f.addBlockParam(gpa, bb0, .i64);
        const hi = try f.addBlockParam(gpa, bb0, .i64);

        const slot = try f.addSlot(gpa, .{ .size = 32, .alignment = 16 });
        const slot_base = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = slot, .off = 0 } });
        const guard64 = try f.addIconst(gpa, bb0, .i64, 0x5a5a_5a5a_5a5a_5a5a);
        const flags8 = ir.MemFlags.fromAlign(8);
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = slot_base, .val = guard64, .off = 0, .flags = flags8 } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = slot_base, .val = guard64, .off = 24, .flags = flags8 } });

        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = slot_base, .val = lo, .off = 8, .flags = flags8 } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = slot_base, .val = hi, .off = 16, .flags = flags8 } });
        const ld_lo = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = slot_base, .off = 8, .flags = flags8 } });
        const ld_hi = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = slot_base, .off = 16, .flags = flags8 } });

        const sign_mask = try f.addIconst(gpa, bb0, .i64, 0x8000_0000_0000_0000);
        const neg_hi = try f.appendInst(gpa, bb0, .bit_xor, .i64, .{ .bin = .{ .a = ld_hi, .b = sign_mask } });

        const pre_g = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = slot_base, .off = 0, .flags = flags8 } });
        const post_g = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = slot_base, .off = 24, .flags = flags8 } });
        const pre_ok = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = pre_g, .b = guard64 } });
        const post_ok = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = post_g, .b = guard64 } });
        const guards_ok = try f.appendInst(gpa, bb0, .bit_and, .i1, .{ .bin = .{ .a = pre_ok, .b = post_ok } });
        const payload = try f.appendInst(gpa, bb0, .bit_xor, .i64, .{ .bin = .{ .a = ld_lo, .b = neg_hi } });
        const sentinel = try f.addIconst(gpa, bb0, .i64, 0xbeef);
        const out = try f.appendInst(gpa, bb0, .select, .i64, .{ .select = .{ .cond = guards_ok, .t = payload, .f = sentinel } });
        _ = try f.addRet(gpa, bb0, &.{out});

        try verify_mod.verify(gpa, &f);

        const lo_val: u64 = 0x0123_4567_89ab_cdef;
        const hi_val: u64 = 0x3fff_0000_0000_0000;
        try testing.expect(EvalResult.eql(.{ .ok = lo_val ^ 0xbfff_0000_0000_0000 }, evalSsaFunc(&f, &.{ lo_val, hi_val })));

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
    }

    // 3. Cross-boundary packed field extract (bit_off = 60, width = 8) + signed i80 canonPairHi:
    //    Matches lowerAggFieldVal / lowerAggregateInit IR sequence for fields spanning bit 64.
    {
        var f = Func.init("p30_packed_pair_cross64_and_i80_sext", t64);
        defer f.deinit(gpa);
        f.abi_cc = .aapcs64;
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const lo = try f.addBlockParam(gpa, bb0, .i64);
        const hi = try f.addBlockParam(gpa, bb0, .i64);

        // Extract u8 at bit_off = 60: (lo >> 60) | (hi << 4), trunc.i8, zext.i64.
        const c60 = try f.addIconst(gpa, bb0, .i64, 60);
        const c4 = try f.addIconst(gpa, bb0, .i64, 4);
        const lo_part = try f.appendInst(gpa, bb0, .shr_u, .i64, .{ .bin = .{ .a = lo, .b = c60 } });
        const hi_part = try f.appendInst(gpa, bb0, .shl, .i64, .{ .bin = .{ .a = hi, .b = c4 } });
        const combined = try f.appendInst(gpa, bb0, .bit_or, .i64, .{ .bin = .{ .a = lo_part, .b = hi_part } });
        const field8 = try f.appendInst(gpa, bb0, .trunc, .i8, .{ .un = .{ .a = combined } });
        const field64 = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = field8 } });

        // Signed i80 canonPairHi: trunc.i16 + sext.i64.
        const h16 = try f.appendInst(gpa, bb0, .trunc, .i16, .{ .un = .{ .a = hi } });
        const hi_sext = try f.appendInst(gpa, bb0, .sext, .i64, .{ .un = .{ .a = h16 } });
        const out = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = field64, .b = hi_sext } });
        _ = try f.addRet(gpa, bb0, &.{out});

        try verify_mod.verify(gpa, &f);

        // lo[60..64] = 0xa, hi[0..4] = 0xb => cross-boundary u8 = 0xba;
        // hi[0..16] = 0x800b => sext.i64 = -32757; 0xba + (-32757) = -32571.
        const lo_val: u64 = 0xa000_0000_0000_0000;
        const hi_val: u64 = 0x1234_5678_0000_800b;
        const expected: i64 = @as(i64, 0xba) + @as(i64, @as(i16, @bitCast(@as(u16, 0x800b))));
        try testing.expect(EvalResult.eql(.{ .ok = @bitCast(expected) }, evalSsaFunc(&f, &.{ lo_val, hi_val })));

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
    }
}

test "Phase 31 AArch64: soft-float f128/f80 IEEE-754 comparisons" {
    const gpa = testing.allocator;
    const t64: TargetConfig = .{ .ptr_bits = 64, .endian = .little };

    const Rel = enum { eq, neq, lt, lte, gt, gte };

    const emitSoftFloatCmp = struct {
        fn run(
            gpa_: std.mem.Allocator,
            f: *Func,
            bb: ir.BlockId,
            rel: Rel,
            a_nan: ir.InstId,
            b_nan: ir.InstId,
            a_zero: ir.InstId,
            b_zero: ir.InstId,
            a_sign: ir.InstId,
            b_sign: ir.InstId,
            mag_eq: ir.InstId,
            mag_lt: ir.InstId,
            mag_gt: ir.InstId,
        ) !ir.InstId {
            const one = try f.addIconst(gpa_, bb, .i1, 1);
            const either_nan = try f.appendInst(gpa_, bb, .bit_or, .i1, .{ .bin = .{ .a = a_nan, .b = b_nan } });
            const no_nan = try f.appendInst(gpa_, bb, .bit_xor, .i1, .{ .bin = .{ .a = either_nan, .b = one } });
            const both_zero = try f.appendInst(gpa_, bb, .bit_and, .i1, .{ .bin = .{ .a = a_zero, .b = b_zero } });
            const same_sign = try f.appendInst(gpa_, bb, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = a_sign, .b = b_sign } });
            const diff_sign = try f.appendInst(gpa_, bb, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = a_sign, .b = b_sign } });

            const emitEq = struct {
                fn go(g: std.mem.Allocator, f_: *Func, bb_: ir.BlockId, no_nan_: ir.InstId, both_zero_: ir.InstId, same_sign_: ir.InstId, mag_eq_: ir.InstId) !ir.InstId {
                    const same_bits = try f_.appendInst(g, bb_, .bit_and, .i1, .{ .bin = .{ .a = mag_eq_, .b = same_sign_ } });
                    const raw_eq = try f_.appendInst(g, bb_, .bit_or, .i1, .{ .bin = .{ .a = both_zero_, .b = same_bits } });
                    return f_.appendInst(g, bb_, .bit_and, .i1, .{ .bin = .{ .a = no_nan_, .b = raw_eq } });
                }
            }.go;

            const emitOrd = struct {
                fn go(
                    g: std.mem.Allocator,
                    f_: *Func,
                    bb_: ir.BlockId,
                    no_nan_: ir.InstId,
                    both_zero_: ir.InstId,
                    diff_sign_: ir.InstId,
                    one_: ir.InstId,
                    first_sign: ir.InstId,
                    first_mag_lt: ir.InstId,
                    first_mag_gt: ir.InstId,
                ) !ir.InstId {
                    const not_both_zero = try f_.appendInst(g, bb_, .bit_xor, .i1, .{ .bin = .{ .a = both_zero_, .b = one_ } });
                    const ordered = try f_.appendInst(g, bb_, .bit_and, .i1, .{ .bin = .{ .a = no_nan_, .b = not_both_zero } });
                    const same_sign_lt = try f_.appendInst(g, bb_, .select, .i1, .{
                        .select = .{ .cond = first_sign, .t = first_mag_gt, .f = first_mag_lt },
                    });
                    const raw_lt = try f_.appendInst(g, bb_, .select, .i1, .{
                        .select = .{ .cond = diff_sign_, .t = first_sign, .f = same_sign_lt },
                    });
                    return f_.appendInst(g, bb_, .bit_and, .i1, .{ .bin = .{ .a = ordered, .b = raw_lt } });
                }
            }.go;

            return switch (rel) {
                .eq => emitEq(gpa_, f, bb, no_nan, both_zero, same_sign, mag_eq),
                .neq => blk: {
                    const eq = try emitEq(gpa_, f, bb, no_nan, both_zero, same_sign, mag_eq);
                    break :blk f.appendInst(gpa_, bb, .bit_xor, .i1, .{ .bin = .{ .a = eq, .b = one } });
                },
                .lt => emitOrd(gpa_, f, bb, no_nan, both_zero, diff_sign, one, a_sign, mag_lt, mag_gt),
                .lte => blk: {
                    const lt = try emitOrd(gpa_, f, bb, no_nan, both_zero, diff_sign, one, a_sign, mag_lt, mag_gt);
                    const eq = try emitEq(gpa_, f, bb, no_nan, both_zero, same_sign, mag_eq);
                    break :blk f.appendInst(gpa_, bb, .bit_or, .i1, .{ .bin = .{ .a = lt, .b = eq } });
                },
                .gt => emitOrd(gpa_, f, bb, no_nan, both_zero, diff_sign, one, b_sign, mag_gt, mag_lt),
                .gte => blk: {
                    const gt = try emitOrd(gpa_, f, bb, no_nan, both_zero, diff_sign, one, b_sign, mag_gt, mag_lt);
                    const eq = try emitEq(gpa_, f, bb, no_nan, both_zero, same_sign, mag_eq);
                    break :blk f.appendInst(gpa_, bb, .bit_or, .i1, .{ .bin = .{ .a = gt, .b = eq } });
                },
            };
        }
    }.run;

    const emitPairMag = struct {
        fn run(gpa_: std.mem.Allocator, f: *Func, bb: ir.BlockId, a_hi: ir.InstId, a_lo: ir.InstId, b_hi: ir.InstId, b_lo: ir.InstId) !struct { eq: ir.InstId, lt: ir.InstId, gt: ir.InstId } {
            const hi_eq = try f.appendInst(gpa_, bb, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = a_hi, .b = b_hi } });
            const lo_eq = try f.appendInst(gpa_, bb, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = a_lo, .b = b_lo } });
            const mag_eq = try f.appendInst(gpa_, bb, .bit_and, .i1, .{ .bin = .{ .a = hi_eq, .b = lo_eq } });
            const hi_lt = try f.appendInst(gpa_, bb, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = a_hi, .b = b_hi } });
            const lo_lt = try f.appendInst(gpa_, bb, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = a_lo, .b = b_lo } });
            const mag_lt = try f.appendInst(gpa_, bb, .select, .i1, .{ .select = .{ .cond = hi_eq, .t = lo_lt, .f = hi_lt } });
            const hi_gt = try f.appendInst(gpa_, bb, .icmp, .i1, .{ .icmp = .{ .cond = .ugt, .a = a_hi, .b = b_hi } });
            const lo_gt = try f.appendInst(gpa_, bb, .icmp, .i1, .{ .icmp = .{ .cond = .ugt, .a = a_lo, .b = b_lo } });
            const mag_gt = try f.appendInst(gpa_, bb, .select, .i1, .{ .select = .{ .cond = hi_eq, .t = lo_gt, .f = hi_gt } });
            return .{ .eq = mag_eq, .lt = mag_lt, .gt = mag_gt };
        }
    }.run;

    const Case = struct {
        a_lo: u64,
        a_hi: u64,
        b_lo: u64,
        b_hi: u64,
        exp: [6]u64, // eq, neq, lt, lte, gt, gte
    };

    const all_rels = [_]Rel{ .eq, .neq, .lt, .lte, .gt, .gte };

    // 1. Binary128 (f128):
    {
        const pzero_hi: u64 = 0x0000_0000_0000_0000;
        const nzero_hi: u64 = 0x8000_0000_0000_0000;
        const pone_hi: u64 = 0x3fff_0000_0000_0000;
        const ptwo_hi: u64 = 0x4000_0000_0000_0000;
        const none_hi: u64 = 0xbfff_0000_0000_0000;
        const ntwo_hi: u64 = 0xc000_0000_0000_0000;
        const pinf_hi: u64 = 0x7fff_0000_0000_0000;
        const ninf_hi: u64 = 0xffff_0000_0000_0000;
        const qnan_hi: u64 = 0x7fff_8000_0000_0000;

        const cases = [_]Case{
            .{ .a_lo = 0, .a_hi = pzero_hi, .b_lo = 0, .b_hi = nzero_hi, .exp = .{ 1, 0, 0, 1, 0, 1 } },
            .{ .a_lo = 0, .a_hi = ntwo_hi, .b_lo = 0, .b_hi = none_hi, .exp = .{ 0, 1, 1, 1, 0, 0 } },
            .{ .a_lo = 0, .a_hi = none_hi, .b_lo = 0, .b_hi = pone_hi, .exp = .{ 0, 1, 1, 1, 0, 0 } },
            .{ .a_lo = 0, .a_hi = pone_hi, .b_lo = 0, .b_hi = ptwo_hi, .exp = .{ 0, 1, 1, 1, 0, 0 } },
            .{ .a_lo = 0, .a_hi = pinf_hi, .b_lo = 0, .b_hi = ninf_hi, .exp = .{ 0, 1, 0, 0, 1, 1 } },
            .{ .a_lo = 0, .a_hi = pinf_hi, .b_lo = 0, .b_hi = pinf_hi, .exp = .{ 1, 0, 0, 1, 0, 1 } },
            .{ .a_lo = 0, .a_hi = qnan_hi, .b_lo = 0, .b_hi = pone_hi, .exp = .{ 0, 1, 0, 0, 0, 0 } },
            .{ .a_lo = 0, .a_hi = qnan_hi, .b_lo = 0, .b_hi = qnan_hi, .exp = .{ 0, 1, 0, 0, 0, 0 } },
        };

        for (all_rels, 0..) |rel, ri| {
            var f = Func.init("p31_f128_cmp", t64);
            defer f.deinit(gpa);
            f.abi_cc = .aapcs64;
            try f.addRetType(gpa, .i64);

            const bb0 = try f.addBlock(gpa);
            const a_lo = try f.addBlockParam(gpa, bb0, .i64);
            const a_hi = try f.addBlockParam(gpa, bb0, .i64);
            const b_lo = try f.addBlockParam(gpa, bb0, .i64);
            const b_hi = try f.addBlockParam(gpa, bb0, .i64);

            const zero = try f.addIconst(gpa, bb0, .i64, 0);
            const abs_mask = try f.addIconst(gpa, bb0, .i64, 0x7FFF_FFFF_FFFF_FFFF);
            const mant_mask = try f.addIconst(gpa, bb0, .i64, 0x0000_FFFF_FFFF_FFFF);
            const exp_inf = try f.addIconst(gpa, bb0, .i64, 0x7FFF);
            const sh_sign = try f.addIconst(gpa, bb0, .i64, 63);
            const sh_exp = try f.addIconst(gpa, bb0, .i64, 48);

            const a_sign = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = try f.appendInst(gpa, bb0, .shr_u, .i64, .{ .bin = .{ .a = a_hi, .b = sh_sign } }), .b = zero } });
            const b_sign = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = try f.appendInst(gpa, bb0, .shr_u, .i64, .{ .bin = .{ .a = b_hi, .b = sh_sign } }), .b = zero } });
            const a_abs_hi = try f.appendInst(gpa, bb0, .bit_and, .i64, .{ .bin = .{ .a = a_hi, .b = abs_mask } });
            const b_abs_hi = try f.appendInst(gpa, bb0, .bit_and, .i64, .{ .bin = .{ .a = b_hi, .b = abs_mask } });
            const a_exp = try f.appendInst(gpa, bb0, .shr_u, .i64, .{ .bin = .{ .a = a_abs_hi, .b = sh_exp } });
            const b_exp = try f.appendInst(gpa, bb0, .shr_u, .i64, .{ .bin = .{ .a = b_abs_hi, .b = sh_exp } });
            const a_mant = try f.appendInst(gpa, bb0, .bit_or, .i64, .{ .bin = .{ .a = try f.appendInst(gpa, bb0, .bit_and, .i64, .{ .bin = .{ .a = a_abs_hi, .b = mant_mask } }), .b = a_lo } });
            const b_mant = try f.appendInst(gpa, bb0, .bit_or, .i64, .{ .bin = .{ .a = try f.appendInst(gpa, bb0, .bit_and, .i64, .{ .bin = .{ .a = b_abs_hi, .b = mant_mask } }), .b = b_lo } });
            const a_nan = try f.appendInst(gpa, bb0, .bit_and, .i1, .{
                .bin = .{
                    .a = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = a_exp, .b = exp_inf } }),
                    .b = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = a_mant, .b = zero } }),
                },
            });
            const b_nan = try f.appendInst(gpa, bb0, .bit_and, .i1, .{
                .bin = .{
                    .a = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = b_exp, .b = exp_inf } }),
                    .b = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = b_mant, .b = zero } }),
                },
            });
            const a_zero = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = try f.appendInst(gpa, bb0, .bit_or, .i64, .{ .bin = .{ .a = a_abs_hi, .b = a_lo } }), .b = zero } });
            const b_zero = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = try f.appendInst(gpa, bb0, .bit_or, .i64, .{ .bin = .{ .a = b_abs_hi, .b = b_lo } }), .b = zero } });
            const mag = try emitPairMag(gpa, &f, bb0, a_abs_hi, a_lo, b_abs_hi, b_lo);
            const res = try emitSoftFloatCmp(gpa, &f, bb0, rel, a_nan, b_nan, a_zero, b_zero, a_sign, b_sign, mag.eq, mag.lt, mag.gt);
            const out = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = res } });
            _ = try f.addRet(gpa, bb0, &.{out});

            try verify_mod.verify(gpa, &f);
            for (cases) |c| {
                try testing.expect(EvalResult.eql(.{ .ok = c.exp[ri] }, evalSsaFunc(&f, &.{ c.a_lo, c.a_hi, c.b_lo, c.b_hi })));
            }

            var cfg = try Cfg.compute(gpa, &f);
            defer cfg.deinit(gpa);
            var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
            defer isel_res.deinit(gpa);
            var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
            defer alloc.deinit(gpa);
        }
    }

    // 2. Extended80 (f80) with junk upper 48 bits in `hi` (must be masked by 0xFFFF):
    {
        const junk_a: u64 = 0xdead_beef_cafe_0000;
        const junk_b: u64 = 0x1234_5678_9abc_0000;
        const int_bit: u64 = 0x8000_0000_0000_0000;

        const cases = [_]Case{
            .{ .a_lo = 0, .a_hi = junk_a | 0x0000, .b_lo = 0, .b_hi = junk_b | 0x8000, .exp = .{ 1, 0, 0, 1, 0, 1 } },
            .{ .a_lo = int_bit, .a_hi = junk_a | 0xc000, .b_lo = int_bit, .b_hi = junk_b | 0xbfff, .exp = .{ 0, 1, 1, 1, 0, 0 } },
            .{ .a_lo = int_bit, .a_hi = junk_a | 0xbfff, .b_lo = int_bit, .b_hi = junk_b | 0x3fff, .exp = .{ 0, 1, 1, 1, 0, 0 } },
            .{ .a_lo = int_bit, .a_hi = junk_a | 0x3fff, .b_lo = int_bit, .b_hi = junk_b | 0x4000, .exp = .{ 0, 1, 1, 1, 0, 0 } },
            .{ .a_lo = int_bit, .a_hi = junk_a | 0x7fff, .b_lo = int_bit, .b_hi = junk_b | 0xffff, .exp = .{ 0, 1, 0, 0, 1, 1 } },
            .{ .a_lo = int_bit, .a_hi = junk_a | 0x7fff, .b_lo = int_bit, .b_hi = junk_b | 0x7fff, .exp = .{ 1, 0, 0, 1, 0, 1 } },
            .{ .a_lo = 0xc000_0000_0000_0000, .a_hi = junk_a | 0x7fff, .b_lo = int_bit, .b_hi = junk_b | 0x3fff, .exp = .{ 0, 1, 0, 0, 0, 0 } },
            .{ .a_lo = 0xc000_0000_0000_0000, .a_hi = junk_a | 0x7fff, .b_lo = 0xc000_0000_0000_0000, .b_hi = junk_b | 0x7fff, .exp = .{ 0, 1, 0, 0, 0, 0 } },
        };

        for (all_rels, 0..) |rel, ri| {
            var f = Func.init("p31_f80_cmp", t64);
            defer f.deinit(gpa);
            f.abi_cc = .aapcs64;
            try f.addRetType(gpa, .i64);

            const bb0 = try f.addBlock(gpa);
            const a_lo = try f.addBlockParam(gpa, bb0, .i64);
            const a_hi = try f.addBlockParam(gpa, bb0, .i64);
            const b_lo = try f.addBlockParam(gpa, bb0, .i64);
            const b_hi = try f.addBlockParam(gpa, bb0, .i64);

            const zero = try f.addIconst(gpa, bb0, .i64, 0);
            const es_mask = try f.addIconst(gpa, bb0, .i64, 0xFFFF);
            const exp_mask = try f.addIconst(gpa, bb0, .i64, 0x7FFF);
            const frac_mask = try f.addIconst(gpa, bb0, .i64, 0x7FFF_FFFF_FFFF_FFFF);
            const sh_sign = try f.addIconst(gpa, bb0, .i64, 15);

            const a_es = try f.appendInst(gpa, bb0, .bit_and, .i64, .{ .bin = .{ .a = a_hi, .b = es_mask } });
            const b_es = try f.appendInst(gpa, bb0, .bit_and, .i64, .{ .bin = .{ .a = b_hi, .b = es_mask } });
            const a_sign = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = try f.appendInst(gpa, bb0, .shr_u, .i64, .{ .bin = .{ .a = a_es, .b = sh_sign } }), .b = zero } });
            const b_sign = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = try f.appendInst(gpa, bb0, .shr_u, .i64, .{ .bin = .{ .a = b_es, .b = sh_sign } }), .b = zero } });
            const a_exp = try f.appendInst(gpa, bb0, .bit_and, .i64, .{ .bin = .{ .a = a_es, .b = exp_mask } });
            const b_exp = try f.appendInst(gpa, bb0, .bit_and, .i64, .{ .bin = .{ .a = b_es, .b = exp_mask } });
            const a_frac = try f.appendInst(gpa, bb0, .bit_and, .i64, .{ .bin = .{ .a = a_lo, .b = frac_mask } });
            const b_frac = try f.appendInst(gpa, bb0, .bit_and, .i64, .{ .bin = .{ .a = b_lo, .b = frac_mask } });
            const a_nan = try f.appendInst(gpa, bb0, .bit_and, .i1, .{
                .bin = .{
                    .a = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = a_exp, .b = exp_mask } }),
                    .b = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = a_frac, .b = zero } }),
                },
            });
            const b_nan = try f.appendInst(gpa, bb0, .bit_and, .i1, .{
                .bin = .{
                    .a = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = b_exp, .b = exp_mask } }),
                    .b = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = b_frac, .b = zero } }),
                },
            });
            const a_zero = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = try f.appendInst(gpa, bb0, .bit_or, .i64, .{ .bin = .{ .a = a_exp, .b = a_lo } }), .b = zero } });
            const b_zero = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = try f.appendInst(gpa, bb0, .bit_or, .i64, .{ .bin = .{ .a = b_exp, .b = b_lo } }), .b = zero } });
            const mag = try emitPairMag(gpa, &f, bb0, a_exp, a_lo, b_exp, b_lo);
            const res = try emitSoftFloatCmp(gpa, &f, bb0, rel, a_nan, b_nan, a_zero, b_zero, a_sign, b_sign, mag.eq, mag.lt, mag.gt);
            const out = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = res } });
            _ = try f.addRet(gpa, bb0, &.{out});

            try verify_mod.verify(gpa, &f);
            for (cases) |c| {
                try testing.expect(EvalResult.eql(.{ .ok = c.exp[ri] }, evalSsaFunc(&f, &.{ c.a_lo, c.a_hi, c.b_lo, c.b_hi })));
            }

            var cfg = try Cfg.compute(gpa, &f);
            defer cfg.deinit(gpa);
            var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
            defer isel_res.deinit(gpa);
            var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
            defer alloc.deinit(gpa);
        }
    }

    // 3. Binary16 (f16):
    {
        const F16Case = struct { a: u16, b: u16, exp: [6]u64 };
        const cases = [_]F16Case{
            .{ .a = 0x0000, .b = 0x8000, .exp = .{ 1, 0, 0, 1, 0, 1 } },
            .{ .a = 0xc000, .b = 0xbc00, .exp = .{ 0, 1, 1, 1, 0, 0 } },
            .{ .a = 0xbc00, .b = 0x3c00, .exp = .{ 0, 1, 1, 1, 0, 0 } },
            .{ .a = 0x3c00, .b = 0x4000, .exp = .{ 0, 1, 1, 1, 0, 0 } },
            .{ .a = 0x7c00, .b = 0xfc00, .exp = .{ 0, 1, 0, 0, 1, 1 } },
            .{ .a = 0x7c00, .b = 0x7c00, .exp = .{ 1, 0, 0, 1, 0, 1 } },
            .{ .a = 0x7e00, .b = 0x3c00, .exp = .{ 0, 1, 0, 0, 0, 0 } },
            .{ .a = 0x7e00, .b = 0x7e00, .exp = .{ 0, 1, 0, 0, 0, 0 } },
        };

        for (all_rels, 0..) |rel, ri| {
            var f = Func.init("p31_f16_cmp", t64);
            defer f.deinit(gpa);
            f.abi_cc = .aapcs64;
            try f.addRetType(gpa, .i64);

            const bb0 = try f.addBlock(gpa);
            const a = try f.addBlockParam(gpa, bb0, .i16);
            const b = try f.addBlockParam(gpa, bb0, .i16);

            const zero = try f.addIconst(gpa, bb0, .i16, 0);
            const abs_mask = try f.addIconst(gpa, bb0, .i16, 0x7FFF);
            const inf_bits = try f.addIconst(gpa, bb0, .i16, 0x7C00);
            const sh_sign = try f.addIconst(gpa, bb0, .i16, 15);

            const a_sign = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = try f.appendInst(gpa, bb0, .shr_u, .i16, .{ .bin = .{ .a = a, .b = sh_sign } }), .b = zero } });
            const b_sign = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = try f.appendInst(gpa, bb0, .shr_u, .i16, .{ .bin = .{ .a = b, .b = sh_sign } }), .b = zero } });
            const a_abs = try f.appendInst(gpa, bb0, .bit_and, .i16, .{ .bin = .{ .a = a, .b = abs_mask } });
            const b_abs = try f.appendInst(gpa, bb0, .bit_and, .i16, .{ .bin = .{ .a = b, .b = abs_mask } });
            const a_nan = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ugt, .a = a_abs, .b = inf_bits } });
            const b_nan = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ugt, .a = b_abs, .b = inf_bits } });
            const a_zero = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = a_abs, .b = zero } });
            const b_zero = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = b_abs, .b = zero } });
            const mag_eq = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = a_abs, .b = b_abs } });
            const mag_lt = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = a_abs, .b = b_abs } });
            const mag_gt = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ugt, .a = a_abs, .b = b_abs } });
            const res = try emitSoftFloatCmp(gpa, &f, bb0, rel, a_nan, b_nan, a_zero, b_zero, a_sign, b_sign, mag_eq, mag_lt, mag_gt);
            const out = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = res } });
            _ = try f.addRet(gpa, bb0, &.{out});

            try verify_mod.verify(gpa, &f);
            for (cases) |c| {
                try testing.expect(EvalResult.eql(.{ .ok = c.exp[ri] }, evalSsaFunc(&f, &.{ c.a, c.b })));
            }

            var cfg = try Cfg.compute(gpa, &f);
            defer cfg.deinit(gpa);
            var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
            defer isel_res.deinit(gpa);
            var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
            defer alloc.deinit(gpa);
        }
    }
}

test "Phase 32 AArch64: pair clz/ctz/popcount (u80, u96, u128) and soft-float abs/neg (f16, f80, f128)" {
    const gpa = testing.allocator;
    const t64: TargetConfig = .{ .ptr_bits = 64, .endian = .little };

    // 1. Pair clz / ctz / popcount for u80, u96, u128.
    const BitCase = struct { lo: u64, hi: u64, clz: u64, ctz: u64, pop: u64 };
    const WidthSpec = struct { bits: u16, hi_mask: u64, junk_hi: u64, cases: []const BitCase };

    const u80_cases = [_]BitCase{
        .{ .lo = 0, .hi = 0, .clz = 80, .ctz = 80, .pop = 0 },
        .{ .lo = 1, .hi = 0, .clz = 79, .ctz = 0, .pop = 1 },
        .{ .lo = @as(u64, 1) << 63, .hi = 0, .clz = 16, .ctz = 63, .pop = 1 },
        .{ .lo = 0, .hi = 1, .clz = 15, .ctz = 64, .pop = 1 },
        .{ .lo = 0, .hi = @as(u64, 1) << 15, .clz = 0, .ctz = 79, .pop = 1 },
        .{ .lo = 0xA5A5_0000_0000_F0F0, .hi = 0x55AA, .clz = 1, .ctz = 4, .pop = 24 },
        .{ .lo = ~@as(u64, 0), .hi = 0xFFFF, .clz = 0, .ctz = 0, .pop = 80 },
    };
    const u96_cases = [_]BitCase{
        .{ .lo = 0, .hi = 0, .clz = 96, .ctz = 96, .pop = 0 },
        .{ .lo = 1, .hi = 0, .clz = 95, .ctz = 0, .pop = 1 },
        .{ .lo = @as(u64, 1) << 63, .hi = 0, .clz = 32, .ctz = 63, .pop = 1 },
        .{ .lo = 0, .hi = 1, .clz = 31, .ctz = 64, .pop = 1 },
        .{ .lo = 0, .hi = @as(u64, 1) << 31, .clz = 0, .ctz = 95, .pop = 1 },
        .{ .lo = 0x0F0F_0F0F_0000_0000, .hi = 0x00FF_1234, .clz = 8, .ctz = 32, .pop = 29 },
        .{ .lo = ~@as(u64, 0), .hi = 0xFFFF_FFFF, .clz = 0, .ctz = 0, .pop = 96 },
    };
    const u128_cases = [_]BitCase{
        .{ .lo = 0, .hi = 0, .clz = 128, .ctz = 128, .pop = 0 },
        .{ .lo = 1, .hi = 0, .clz = 127, .ctz = 0, .pop = 1 },
        .{ .lo = @as(u64, 1) << 63, .hi = 0, .clz = 64, .ctz = 63, .pop = 1 },
        .{ .lo = 0, .hi = 1, .clz = 63, .ctz = 64, .pop = 1 },
        .{ .lo = 0, .hi = @as(u64, 1) << 63, .clz = 0, .ctz = 127, .pop = 1 },
        .{ .lo = 0x00FF_00FF_0000_0008, .hi = 0x0001_0000_0000_0001, .clz = 15, .ctz = 3, .pop = 19 },
        .{ .lo = ~@as(u64, 0), .hi = ~@as(u64, 0), .clz = 0, .ctz = 0, .pop = 128 },
    };

    const specs = [_]WidthSpec{
        .{ .bits = 80, .hi_mask = 0xFFFF, .junk_hi = 0xDEAD_BEEF_CAFE_0000, .cases = &u80_cases },
        .{ .bits = 96, .hi_mask = 0xFFFF_FFFF, .junk_hi = 0xFEED_FACE_0000_0000, .cases = &u96_cases },
        .{ .bits = 128, .hi_mask = ~@as(u64, 0), .junk_hi = 0, .cases = &u128_cases },
    };

    for (specs) |spec| {
        for ([_]ir.Opcode{ .clz, .ctz, .popcnt }) |op| {
            var f = Func.init("p32_pair_bitcnt", t64);
            defer f.deinit(gpa);
            f.abi_cc = .aapcs64;
            try f.addRetType(gpa, .i8);

            const bb0 = try f.addBlock(gpa);
            const lo = try f.addBlockParam(gpa, bb0, .i64);
            const raw_hi = try f.addBlockParam(gpa, bb0, .i64);

            // Mirror `lower_air.zig` unsigned canonicalization + pair bit-count sequence.
            const hi = if (spec.bits == 128) raw_hi else blk: {
                const mask_c = try f.addIconst(gpa, bb0, .i64, spec.hi_mask);
                break :blk try f.appendInst(gpa, bb0, .bit_and, .i64, .{ .bin = .{ .a = raw_hi, .b = mask_c } });
            };

            const raw: ir.InstId = switch (op) {
                .clz => blk: {
                    const zero = try f.addIconst(gpa, bb0, .i64, 0);
                    const c64 = try f.addIconst(gpa, bb0, .i64, 64);
                    const hi_clz = try f.appendInst(gpa, bb0, .clz, .i64, .{ .un = .{ .a = hi } });
                    const lo_clz = try f.appendInst(gpa, bb0, .clz, .i64, .{ .un = .{ .a = lo } });
                    const lo_plus_64 = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = lo_clz, .b = c64 } });
                    const hi_zero = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = hi, .b = zero } });
                    const clz128 = try f.appendInst(gpa, bb0, .select, .i64, .{ .select = .{ .cond = hi_zero, .t = lo_plus_64, .f = hi_clz } });
                    if (spec.bits == 128) break :blk clz128;
                    const pad_c = try f.addIconst(gpa, bb0, .i64, 128 - @as(u64, spec.bits));
                    break :blk try f.appendInst(gpa, bb0, .sub, .i64, .{ .bin = .{ .a = clz128, .b = pad_c } });
                },
                .ctz => blk: {
                    const zero = try f.addIconst(gpa, bb0, .i64, 0);
                    const c64 = try f.addIconst(gpa, bb0, .i64, 64);
                    const lo_ctz = try f.appendInst(gpa, bb0, .ctz, .i64, .{ .un = .{ .a = lo } });
                    const hi_ctz = try f.appendInst(gpa, bb0, .ctz, .i64, .{ .un = .{ .a = hi } });
                    const hi_plus_64 = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = hi_ctz, .b = c64 } });
                    const lo_zero = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = lo, .b = zero } });
                    const ctz128 = try f.appendInst(gpa, bb0, .select, .i64, .{ .select = .{ .cond = lo_zero, .t = hi_plus_64, .f = lo_ctz } });
                    if (spec.bits == 128) break :blk ctz128;
                    const hi_zero = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = hi, .b = zero } });
                    const both_zero = try f.appendInst(gpa, bb0, .bit_and, .i1, .{ .bin = .{ .a = lo_zero, .b = hi_zero } });
                    const bits_c = try f.addIconst(gpa, bb0, .i64, @as(u64, spec.bits));
                    break :blk try f.appendInst(gpa, bb0, .select, .i64, .{ .select = .{ .cond = both_zero, .t = bits_c, .f = ctz128 } });
                },
                .popcnt => blk: {
                    const lo_pop = try f.appendInst(gpa, bb0, .popcnt, .i64, .{ .un = .{ .a = lo } });
                    const hi_pop = try f.appendInst(gpa, bb0, .popcnt, .i64, .{ .un = .{ .a = hi } });
                    break :blk try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = lo_pop, .b = hi_pop } });
                },
                else => unreachable,
            };

            const out = try f.appendInst(gpa, bb0, .trunc, .i8, .{ .un = .{ .a = raw } });
            _ = try f.addRet(gpa, bb0, &.{out});

            try verify_mod.verify(gpa, &f);
            for (spec.cases) |c| {
                const expected: u64 = switch (op) {
                    .clz => c.clz,
                    .ctz => c.ctz,
                    .popcnt => c.pop,
                    else => unreachable,
                };
                try testing.expect(EvalResult.eql(.{ .ok = expected }, evalSsaFunc(&f, &.{ c.lo, c.hi | spec.junk_hi })));
            }

            var cfg = try Cfg.compute(gpa, &f);
            defer cfg.deinit(gpa);
            var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
            defer isel_res.deinit(gpa);
            var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
            defer alloc.deinit(gpa);
        }
    }

    // 2. Soft-float abs/neg on f16.
    {
        const F16Case = struct { in: u16, abs_exp: u16, neg_exp: u16 };
        const cases = [_]F16Case{
            .{ .in = 0x3C00, .abs_exp = 0x3C00, .neg_exp = 0xBC00 }, // +1.0
            .{ .in = 0xBC00, .abs_exp = 0x3C00, .neg_exp = 0x3C00 }, // -1.0
            .{ .in = 0x0000, .abs_exp = 0x0000, .neg_exp = 0x8000 }, // +0.0
            .{ .in = 0x8000, .abs_exp = 0x0000, .neg_exp = 0x0000 }, // -0.0
            .{ .in = 0x7C00, .abs_exp = 0x7C00, .neg_exp = 0xFC00 }, // +inf
            .{ .in = 0xFC00, .abs_exp = 0x7C00, .neg_exp = 0x7C00 }, // -inf
            .{ .in = 0xFEAB, .abs_exp = 0x7EAB, .neg_exp = 0x7EAB }, // -qNaN (payload 0x2AB preserved)
        };
        for ([_]bool{ true, false }) |is_abs| {
            var f = Func.init(if (is_abs) "p32_f16_abs" else "p32_f16_neg", t64);
            defer f.deinit(gpa);
            f.abi_cc = .aapcs64;
            try f.addRetType(gpa, .i16);
            const bb0 = try f.addBlock(gpa);
            const a = try f.addBlockParam(gpa, bb0, .i16);
            const mask = try f.addIconst(gpa, bb0, .i16, if (is_abs) 0x7FFF else 0x8000);
            const op: ir.Opcode = if (is_abs) .bit_and else .bit_xor;
            const out = try f.appendInst(gpa, bb0, op, .i16, .{ .bin = .{ .a = a, .b = mask } });
            _ = try f.addRet(gpa, bb0, &.{out});
            try verify_mod.verify(gpa, &f);
            for (cases) |c| {
                const exp: u64 = if (is_abs) c.abs_exp else c.neg_exp;
                try testing.expect(EvalResult.eql(.{ .ok = exp }, evalSsaFunc(&f, &.{c.in})));
            }
            var cfg = try Cfg.compute(gpa, &f);
            defer cfg.deinit(gpa);
            var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
            defer isel_res.deinit(gpa);
            var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
            defer alloc.deinit(gpa);
        }
    }

    // 3. Soft-float abs/neg on f80 (with junk upper 48 bits in hi).
    {
        const junk: u64 = 0xDEAD_BEEF_CAFE_0000;
        const F80Case = struct { lo: u64, hi: u64, abs_hi: u64, neg_hi: u64 };
        const cases = [_]F80Case{
            .{ .lo = 0x8000_0000_0000_0000, .hi = junk | 0x3FFF, .abs_hi = 0x3FFF, .neg_hi = 0xBFFF }, // +1.0
            .{ .lo = 0x8000_0000_0000_0000, .hi = junk | 0xBFFF, .abs_hi = 0x3FFF, .neg_hi = 0x3FFF }, // -1.0
            .{ .lo = 0, .hi = junk | 0x0000, .abs_hi = 0x0000, .neg_hi = 0x8000 }, // +0.0
            .{ .lo = 0, .hi = junk | 0x8000, .abs_hi = 0x0000, .neg_hi = 0x0000 }, // -0.0
            .{ .lo = 0x8000_0000_0000_0000, .hi = junk | 0x7FFF, .abs_hi = 0x7FFF, .neg_hi = 0xFFFF }, // +inf
            .{ .lo = 0xC000_1234_5678_9ABC, .hi = junk | 0xFFFF, .abs_hi = 0x7FFF, .neg_hi = 0x7FFF }, // -qNaN (payload preserved)
        };
        for ([_]bool{ true, false }) |is_abs| {
            var f = Func.init(if (is_abs) "p32_f80_abs" else "p32_f80_neg", t64);
            defer f.deinit(gpa);
            f.abi_cc = .aapcs64;
            try f.addRetType(gpa, .i64);
            const bb0 = try f.addBlock(gpa);
            const lo = try f.addBlockParam(gpa, bb0, .i64);
            const hi = try f.addBlockParam(gpa, bb0, .i64);
            const out_hi = if (is_abs) blk: {
                const m = try f.addIconst(gpa, bb0, .i64, 0x7FFF);
                break :blk try f.appendInst(gpa, bb0, .bit_and, .i64, .{ .bin = .{ .a = hi, .b = m } });
            } else blk: {
                const hi_m = try f.addIconst(gpa, bb0, .i64, 0xFFFF);
                const hi16 = try f.appendInst(gpa, bb0, .bit_and, .i64, .{ .bin = .{ .a = hi, .b = hi_m } });
                const s_m = try f.addIconst(gpa, bb0, .i64, 0x8000);
                break :blk try f.appendInst(gpa, bb0, .bit_xor, .i64, .{ .bin = .{ .a = hi16, .b = s_m } });
            };
            // Return hi directly in evaluator test while keeping lo live for pair ISel coverage.
            const zero = try f.addIconst(gpa, bb0, .i64, 0);
            const lo_keep = try f.appendInst(gpa, bb0, .bit_and, .i64, .{ .bin = .{ .a = lo, .b = zero } });
            const out = try f.appendInst(gpa, bb0, .bit_or, .i64, .{ .bin = .{ .a = out_hi, .b = lo_keep } });
            _ = try f.addRet(gpa, bb0, &.{out});
            try verify_mod.verify(gpa, &f);
            for (cases) |c| {
                const exp = if (is_abs) c.abs_hi else c.neg_hi;
                try testing.expect(EvalResult.eql(.{ .ok = exp }, evalSsaFunc(&f, &.{ c.lo, c.hi })));
            }
            var cfg = try Cfg.compute(gpa, &f);
            defer cfg.deinit(gpa);
            var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
            defer isel_res.deinit(gpa);
            var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
            defer alloc.deinit(gpa);
        }
    }

    // 4. Soft-float abs/neg on f128.
    {
        const F128Case = struct { lo: u64, hi: u64, abs_hi: u64, neg_hi: u64 };
        const cases = [_]F128Case{
            .{ .lo = 0, .hi = 0x3FFF_0000_0000_0000, .abs_hi = 0x3FFF_0000_0000_0000, .neg_hi = 0xBFFF_0000_0000_0000 }, // +1.0
            .{ .lo = 0, .hi = 0xBFFF_0000_0000_0000, .abs_hi = 0x3FFF_0000_0000_0000, .neg_hi = 0x3FFF_0000_0000_0000 }, // -1.0
            .{ .lo = 0, .hi = 0x0000_0000_0000_0000, .abs_hi = 0x0000_0000_0000_0000, .neg_hi = 0x8000_0000_0000_0000 }, // +0.0
            .{ .lo = 0, .hi = 0x8000_0000_0000_0000, .abs_hi = 0x0000_0000_0000_0000, .neg_hi = 0x0000_0000_0000_0000 }, // -0.0
            .{ .lo = 0, .hi = 0x7FFF_0000_0000_0000, .abs_hi = 0x7FFF_0000_0000_0000, .neg_hi = 0xFFFF_0000_0000_0000 }, // +inf
            .{ .lo = 0x1234_5678_9ABC_DEF0, .hi = 0xFFFF_8000_0000_0001, .abs_hi = 0x7FFF_8000_0000_0001, .neg_hi = 0x7FFF_8000_0000_0001 }, // -qNaN
        };
        for ([_]bool{ true, false }) |is_abs| {
            var f = Func.init(if (is_abs) "p32_f128_abs" else "p32_f128_neg", t64);
            defer f.deinit(gpa);
            f.abi_cc = .aapcs64;
            try f.addRetType(gpa, .i64);
            const bb0 = try f.addBlock(gpa);
            const lo = try f.addBlockParam(gpa, bb0, .i64);
            const hi = try f.addBlockParam(gpa, bb0, .i64);
            const mask = try f.addIconst(gpa, bb0, .i64, if (is_abs) 0x7FFF_FFFF_FFFF_FFFF else 0x8000_0000_0000_0000);
            const op: ir.Opcode = if (is_abs) .bit_and else .bit_xor;
            const out_hi = try f.appendInst(gpa, bb0, op, .i64, .{ .bin = .{ .a = hi, .b = mask } });
            const zero = try f.addIconst(gpa, bb0, .i64, 0);
            const lo_keep = try f.appendInst(gpa, bb0, .bit_and, .i64, .{ .bin = .{ .a = lo, .b = zero } });
            const out = try f.appendInst(gpa, bb0, .bit_or, .i64, .{ .bin = .{ .a = out_hi, .b = lo_keep } });
            _ = try f.addRet(gpa, bb0, &.{out});
            try verify_mod.verify(gpa, &f);
            for (cases) |c| {
                const exp = if (is_abs) c.abs_hi else c.neg_hi;
                try testing.expect(EvalResult.eql(.{ .ok = exp }, evalSsaFunc(&f, &.{ c.lo, c.hi })));
            }
            var cfg = try Cfg.compute(gpa, &f);
            defer cfg.deinit(gpa);
            var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
            defer isel_res.deinit(gpa);
            var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
            defer alloc.deinit(gpa);
        }
    }
}

test "Phase 33 AArch64: pair i128/i80 abs and f32/f64 rounding" {
    const gpa = testing.allocator;
    const t64: ir.TargetConfig = .{};

    // 1. Branchless two's-complement pair abs for i128 -> u128.
    {
        const PairCase = struct { lo: u64, hi: u64, exp_lo: u64, exp_hi: u64 };
        const cases = [_]PairCase{
            .{ .lo = 0, .hi = 0, .exp_lo = 0, .exp_hi = 0 }, // 0
            .{ .lo = 1, .hi = 0, .exp_lo = 1, .exp_hi = 0 }, // 1
            .{ .lo = 0xFFFF_FFFF_FFFF_FFFF, .hi = 0xFFFF_FFFF_FFFF_FFFF, .exp_lo = 1, .exp_hi = 0 }, // -1
            .{ .lo = 0, .hi = 0xFFFF_FFFF_FFFF_FFFF, .exp_lo = 0, .exp_hi = 1 }, // -(1<<64)
            .{ .lo = 0, .hi = 0x8000_0000_0000_0000, .exp_lo = 0, .exp_hi = 0x8000_0000_0000_0000 }, // i128_min
        };
        for ([_]bool{ false, true }) |ret_hi| {
            var f = Func.init(if (ret_hi) "p33_i128_abs_hi" else "p33_i128_abs_lo", t64);
            defer f.deinit(gpa);
            f.abi_cc = .aapcs64;
            try f.addRetType(gpa, .i64);
            const bb0 = try f.addBlock(gpa);
            const lo = try f.addBlockParam(gpa, bb0, .i64);
            const hi = try f.addBlockParam(gpa, bb0, .i64);
            const sh63 = try f.addIconst(gpa, bb0, .i64, 63);
            const sign = try f.appendInst(gpa, bb0, .shr_s, .i64, .{ .bin = .{ .a = hi, .b = sh63 } });
            const inv_lo = try f.appendInst(gpa, bb0, .bit_xor, .i64, .{ .bin = .{ .a = lo, .b = sign } });
            const inv_hi = try f.appendInst(gpa, bb0, .bit_xor, .i64, .{ .bin = .{ .a = hi, .b = sign } });
            const one = try f.addIconst(gpa, bb0, .i64, 1);
            const carry_in = try f.appendInst(gpa, bb0, .bit_and, .i64, .{ .bin = .{ .a = sign, .b = one } });
            const res_lo = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = inv_lo, .b = carry_in } });
            const carry_out = try f.appendInst(gpa, bb0, .icmp, .i1, .{
                .icmp = .{ .cond = .ult, .a = res_lo, .b = inv_lo },
            });
            const carry_i64 = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = carry_out } });
            const res_hi = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = inv_hi, .b = carry_i64 } });
            _ = try f.addRet(gpa, bb0, &.{if (ret_hi) res_hi else res_lo});
            try verify_mod.verify(gpa, &f);
            for (cases) |c| {
                const exp = if (ret_hi) c.exp_hi else c.exp_lo;
                try testing.expect(EvalResult.eql(.{ .ok = exp }, evalSsaFunc(&f, &.{ c.lo, c.hi })));
            }
            var cfg = try Cfg.compute(gpa, &f);
            defer cfg.deinit(gpa);
            var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
            defer isel_res.deinit(gpa);
            var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
            defer alloc.deinit(gpa);
        }
    }

    // 2. Pair abs for i80_min with junk upper bits in hi lane.
    {
        for ([_]bool{ false, true }) |ret_hi| {
            var f = Func.init(if (ret_hi) "p33_i80_abs_hi" else "p33_i80_abs_lo", t64);
            defer f.deinit(gpa);
            f.abi_cc = .aapcs64;
            try f.addRetType(gpa, .i64);
            const bb0 = try f.addBlock(gpa);
            const lo = try f.addBlockParam(gpa, bb0, .i64);
            const raw_hi = try f.addBlockParam(gpa, bb0, .i64);
            const hi16 = try f.appendInst(gpa, bb0, .trunc, .i16, .{ .un = .{ .a = raw_hi } });
            const hi = try f.appendInst(gpa, bb0, .sext, .i64, .{ .un = .{ .a = hi16 } });
            const sh63 = try f.addIconst(gpa, bb0, .i64, 63);
            const sign = try f.appendInst(gpa, bb0, .shr_s, .i64, .{ .bin = .{ .a = hi, .b = sh63 } });
            const inv_lo = try f.appendInst(gpa, bb0, .bit_xor, .i64, .{ .bin = .{ .a = lo, .b = sign } });
            const inv_hi = try f.appendInst(gpa, bb0, .bit_xor, .i64, .{ .bin = .{ .a = hi, .b = sign } });
            const one = try f.addIconst(gpa, bb0, .i64, 1);
            const carry_in = try f.appendInst(gpa, bb0, .bit_and, .i64, .{ .bin = .{ .a = sign, .b = one } });
            const res_lo = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = inv_lo, .b = carry_in } });
            const carry_out = try f.appendInst(gpa, bb0, .icmp, .i1, .{
                .icmp = .{ .cond = .ult, .a = res_lo, .b = inv_lo },
            });
            const carry_i64 = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = carry_out } });
            const raw_res_hi = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = inv_hi, .b = carry_i64 } });
            const res_hi16 = try f.appendInst(gpa, bb0, .trunc, .i16, .{ .un = .{ .a = raw_res_hi } });
            const res_hi = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = res_hi16 } });
            _ = try f.addRet(gpa, bb0, &.{if (ret_hi) res_hi else res_lo});
            try verify_mod.verify(gpa, &f);
            // i80_min with junk upper bits: 0xDEAD_BEEF_CAFE_8000 -> |i80_min| = (0, 0x8000).
            const exp: u64 = if (ret_hi) 0x8000 else 0;
            try testing.expect(EvalResult.eql(.{ .ok = exp }, evalSsaFunc(&f, &.{ 0, 0xDEAD_BEEF_CAFE_8000 })));
            var cfg = try Cfg.compute(gpa, &f);
            defer cfg.deinit(gpa);
            var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
            defer isel_res.deinit(gpa);
            var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
            defer alloc.deinit(gpa);
        }
    }

    // 3. AArch64 ISel + regalloc for f32/f64 rounding opcodes -> frintm/p/z/a/n.
    {
        const ops = [_]struct { ir_op: ir.Opcode, a64_op: a64_isel.A64Op }{
            .{ .ir_op = .ffloor, .a64_op = .frintm },
            .{ .ir_op = .fceil, .a64_op = .frintp },
            .{ .ir_op = .ftrunc, .a64_op = .frintz },
            .{ .ir_op = .fround, .a64_op = .frinta },
            .{ .ir_op = .fround_even, .a64_op = .frintn },
        };
        for (ops) |entry| {
            for ([_]ir.ScalarType{ .f32, .f64 }) |fty| {
                var f = Func.init("p33_round", t64);
                defer f.deinit(gpa);
                f.abi_cc = .aapcs64;
                try f.addRetType(gpa, fty);
                const bb0 = try f.addBlock(gpa);
                const x = try f.addBlockParam(gpa, bb0, fty);
                const r = try f.appendInst(gpa, bb0, entry.ir_op, fty, .{ .un = .{ .a = x } });
                _ = try f.addRet(gpa, bb0, &.{r});
                try verify_mod.verify(gpa, &f);

                var cfg = try Cfg.compute(gpa, &f);
                defer cfg.deinit(gpa);
                var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
                defer isel_res.deinit(gpa);
                var saw_op = false;
                for (isel_res.vfunc.insts.items) |mi| {
                    if (mi.arch_op == @backingInt(entry.a64_op)) {
                        saw_op = true;
                        break;
                    }
                }
                try testing.expect(saw_op);
                var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
                defer alloc.deinit(gpa);
            }
        }
    }
}

test "Phase 34 AArch64: branchless IEEE-754 f16 <-> f32/f64 and f16 arith" {
    const gpa = testing.allocator;
    const t64: ir.TargetConfig = .{ .ptr_bits = 64 };

    const Helper = struct {
        fn buildF16ToF32(f: *Func, alloc: std.mem.Allocator, bb: ir.BlockId, h: ir.InstId) !ir.InstId {
            const w = try f.appendInst(alloc, bb, .zext, .i32, .{ .un = .{ .a = h } });
            const c0 = try f.addIconst(alloc, bb, .i32, 0);
            const c10 = try f.addIconst(alloc, bb, .i32, 10);
            const c13 = try f.addIconst(alloc, bb, .i32, 13);
            const c16 = try f.addIconst(alloc, bb, .i32, 16);
            const c21 = try f.addIconst(alloc, bb, .i32, 21);
            const c23 = try f.addIconst(alloc, bb, .i32, 23);
            const c112 = try f.addIconst(alloc, bb, .i32, 112);
            const c113 = try f.addIconst(alloc, bb, .i32, 113);
            const m_sign = try f.addIconst(alloc, bb, .i32, 0x8000);
            const m_exp = try f.addIconst(alloc, bb, .i32, 0x1F);
            const m_mant = try f.addIconst(alloc, bb, .i32, 0x03FF);
            const c_inf = try f.addIconst(alloc, bb, .i32, 0x7F80_0000);
            const c_qnan = try f.addIconst(alloc, bb, .i32, 0x7FC0_0000);

            const sign_lo = try f.appendInst(alloc, bb, .bit_and, .i32, .{ .bin = .{ .a = w, .b = m_sign } });
            const sign = try f.appendInst(alloc, bb, .shl, .i32, .{ .bin = .{ .a = sign_lo, .b = c16 } });
            const exp_sh = try f.appendInst(alloc, bb, .shr_u, .i32, .{ .bin = .{ .a = w, .b = c10 } });
            const exp = try f.appendInst(alloc, bb, .bit_and, .i32, .{ .bin = .{ .a = exp_sh, .b = m_exp } });
            const mant = try f.appendInst(alloc, bb, .bit_and, .i32, .{ .bin = .{ .a = w, .b = m_mant } });
            const mant_sh13 = try f.appendInst(alloc, bb, .shl, .i32, .{ .bin = .{ .a = mant, .b = c13 } });

            const norm_exp_val = try f.appendInst(alloc, bb, .add, .i32, .{ .bin = .{ .a = exp, .b = c112 } });
            const norm_exp = try f.appendInst(alloc, bb, .shl, .i32, .{ .bin = .{ .a = norm_exp_val, .b = c23 } });
            const norm = try f.appendInst(alloc, bb, .bit_or, .i32, .{ .bin = .{ .a = norm_exp, .b = mant_sh13 } });

            const lz = try f.appendInst(alloc, bb, .clz, .i32, .{ .un = .{ .a = mant } });
            const shift = try f.appendInst(alloc, bb, .sub, .i32, .{ .bin = .{ .a = lz, .b = c21 } });
            const sub_sh = try f.appendInst(alloc, bb, .shl, .i32, .{ .bin = .{ .a = mant, .b = shift } });
            const sub_masked = try f.appendInst(alloc, bb, .bit_and, .i32, .{ .bin = .{ .a = sub_sh, .b = m_mant } });
            const sub_mant = try f.appendInst(alloc, bb, .shl, .i32, .{ .bin = .{ .a = sub_masked, .b = c13 } });
            const sub_exp_val = try f.appendInst(alloc, bb, .sub, .i32, .{ .bin = .{ .a = c113, .b = shift } });
            const sub_exp = try f.appendInst(alloc, bb, .shl, .i32, .{ .bin = .{ .a = sub_exp_val, .b = c23 } });
            const sub = try f.appendInst(alloc, bb, .bit_or, .i32, .{ .bin = .{ .a = sub_exp, .b = sub_mant } });

            const mant_is_zero = try f.appendInst(alloc, bb, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = mant, .b = c0 } });
            const exp_is_zero = try f.appendInst(alloc, bb, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = exp, .b = c0 } });
            const exp_is_max = try f.appendInst(alloc, bb, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = exp, .b = m_exp } });
            const nan_bits = try f.appendInst(alloc, bb, .bit_or, .i32, .{ .bin = .{ .a = c_qnan, .b = mant_sh13 } });
            const inf_or_nan = try f.appendInst(alloc, bb, .select, .i32, .{ .select = .{ .cond = mant_is_zero, .t = c_inf, .f = nan_bits } });
            const zero_or_sub = try f.appendInst(alloc, bb, .select, .i32, .{ .select = .{ .cond = mant_is_zero, .t = c0, .f = sub } });
            const finite = try f.appendInst(alloc, bb, .select, .i32, .{ .select = .{ .cond = exp_is_zero, .t = zero_or_sub, .f = norm } });
            const mag = try f.appendInst(alloc, bb, .select, .i32, .{ .select = .{ .cond = exp_is_max, .t = inf_or_nan, .f = finite } });
            const bits = try f.appendInst(alloc, bb, .bit_or, .i32, .{ .bin = .{ .a = sign, .b = mag } });
            return f.appendInst(alloc, bb, .bitcast, .f32, .{ .un = .{ .a = bits } });
        }

        fn buildFloatToF16(f: *Func, alloc: std.mem.Allocator, bb: ir.BlockId, val: ir.InstId, src_sty: ir.ScalarType) !ir.InstId {
            const is_f64 = src_sty == .f64;
            const inty: ir.ScalarType = if (is_f64) .i64 else .i32;
            const exp_shift: u64 = if (is_f64) 52 else 23;
            const exp_mask: u64 = if (is_f64) 0x7FF else 0xFF;
            const exp_bias: u64 = exp_mask >> 1;
            const sign_shift: u64 = if (is_f64) 48 else 16;
            const mant_mask: u64 = (@as(u64, 1) << @intCast(exp_shift)) - 1;
            const implicit_bit: u64 = @as(u64, 1) << @intCast(exp_shift);
            const bias_diff: u64 = exp_bias - 15;
            const min_norm_exp: u64 = exp_bias - 14;
            const max_norm_exp: u64 = exp_bias + 15;
            const min_sub_exp: u64 = exp_bias - 25;
            const mant_drop: u64 = exp_shift - 10;
            const drop_mask: u64 = (@as(u64, 1) << @intCast(mant_drop)) - 1;
            const drop_half: u64 = @as(u64, 1) << @intCast(mant_drop - 1);
            const sub_rsh_base: u64 = min_norm_exp + mant_drop;
            const rsh_lo: u64 = mant_drop + 1;
            const rsh_hi: u64 = exp_shift + 1;

            const bits = try f.appendInst(alloc, bb, .bitcast, inty, .{ .un = .{ .a = val } });
            const c0 = try f.addIconst(alloc, bb, inty, 0);
            const c1 = try f.addIconst(alloc, bb, inty, 1);
            const c10 = try f.addIconst(alloc, bb, inty, 10);
            const c_sign_sh = try f.addIconst(alloc, bb, inty, sign_shift);
            const c_sign_mask = try f.addIconst(alloc, bb, inty, 0x8000);
            const c_exp_sh = try f.addIconst(alloc, bb, inty, exp_shift);
            const c_exp_mask = try f.addIconst(alloc, bb, inty, exp_mask);
            const c_mant_mask = try f.addIconst(alloc, bb, inty, mant_mask);
            const c_implicit = try f.addIconst(alloc, bb, inty, implicit_bit);
            const c_bias_diff = try f.addIconst(alloc, bb, inty, bias_diff);
            const c_min_norm = try f.addIconst(alloc, bb, inty, min_norm_exp);
            const c_max_norm = try f.addIconst(alloc, bb, inty, max_norm_exp);
            const c_min_sub = try f.addIconst(alloc, bb, inty, min_sub_exp);
            const c_mant_drop = try f.addIconst(alloc, bb, inty, mant_drop);
            const c_drop_mask = try f.addIconst(alloc, bb, inty, drop_mask);
            const c_drop_half = try f.addIconst(alloc, bb, inty, drop_half);
            const c_rsh_base = try f.addIconst(alloc, bb, inty, sub_rsh_base);
            const c_rsh_lo = try f.addIconst(alloc, bb, inty, rsh_lo);
            const c_rsh_hi = try f.addIconst(alloc, bb, inty, rsh_hi);
            const c_h_mant_mask = try f.addIconst(alloc, bb, inty, 0x03FF);
            const c_h_inf = try f.addIconst(alloc, bb, inty, 0x7C00);
            const c_h_qnan = try f.addIconst(alloc, bb, inty, 0x7E00);

            const sign_sh = try f.appendInst(alloc, bb, .shr_u, inty, .{ .bin = .{ .a = bits, .b = c_sign_sh } });
            const sign = try f.appendInst(alloc, bb, .bit_and, inty, .{ .bin = .{ .a = sign_sh, .b = c_sign_mask } });
            const exp_sh_v = try f.appendInst(alloc, bb, .shr_u, inty, .{ .bin = .{ .a = bits, .b = c_exp_sh } });
            const exp = try f.appendInst(alloc, bb, .bit_and, inty, .{ .bin = .{ .a = exp_sh_v, .b = c_exp_mask } });
            const mant = try f.appendInst(alloc, bb, .bit_and, inty, .{ .bin = .{ .a = bits, .b = c_mant_mask } });
            const mant_kept = try f.appendInst(alloc, bb, .shr_u, inty, .{ .bin = .{ .a = mant, .b = c_mant_drop } });

            const h_exp_val = try f.appendInst(alloc, bb, .sub, inty, .{ .bin = .{ .a = exp, .b = c_bias_diff } });
            const h_exp = try f.appendInst(alloc, bb, .shl, inty, .{ .bin = .{ .a = h_exp_val, .b = c10 } });
            const n_rem = try f.appendInst(alloc, bb, .bit_and, inty, .{ .bin = .{ .a = mant, .b = c_drop_mask } });
            const n_gt = try f.appendInst(alloc, bb, .icmp, .i1, .{ .icmp = .{ .cond = .ugt, .a = n_rem, .b = c_drop_half } });
            const n_eq = try f.appendInst(alloc, bb, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = n_rem, .b = c_drop_half } });
            const n_lsb = try f.appendInst(alloc, bb, .bit_and, inty, .{ .bin = .{ .a = mant_kept, .b = c1 } });
            const n_odd = try f.appendInst(alloc, bb, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = n_lsb, .b = c0 } });
            const n_tie = try f.appendInst(alloc, bb, .bit_and, .i1, .{ .bin = .{ .a = n_eq, .b = n_odd } });
            const n_rnd = try f.appendInst(alloc, bb, .bit_or, .i1, .{ .bin = .{ .a = n_gt, .b = n_tie } });
            const n_rnd_i = try f.appendInst(alloc, bb, .zext, inty, .{ .un = .{ .a = n_rnd } });
            const norm_base = try f.appendInst(alloc, bb, .bit_or, inty, .{ .bin = .{ .a = h_exp, .b = mant_kept } });
            const norm = try f.appendInst(alloc, bb, .add, inty, .{ .bin = .{ .a = norm_base, .b = n_rnd_i } });

            const full_mant = try f.appendInst(alloc, bb, .bit_or, inty, .{ .bin = .{ .a = mant, .b = c_implicit } });
            const rsh_raw = try f.appendInst(alloc, bb, .sub, inty, .{ .bin = .{ .a = c_rsh_base, .b = exp } });
            const is_below_sub = try f.appendInst(alloc, bb, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = exp, .b = c_min_sub } });
            const is_ge_norm = try f.appendInst(alloc, bb, .icmp, .i1, .{ .icmp = .{ .cond = .uge, .a = exp, .b = c_min_norm } });
            const rsh_c1 = try f.appendInst(alloc, bb, .select, inty, .{ .select = .{ .cond = is_below_sub, .t = c_rsh_hi, .f = rsh_raw } });
            const rsh = try f.appendInst(alloc, bb, .select, inty, .{ .select = .{ .cond = is_ge_norm, .t = c_rsh_lo, .f = rsh_c1 } });
            const s_kept = try f.appendInst(alloc, bb, .shr_u, inty, .{ .bin = .{ .a = full_mant, .b = rsh } });
            const s_pow = try f.appendInst(alloc, bb, .shl, inty, .{ .bin = .{ .a = c1, .b = rsh } });
            const s_mask = try f.appendInst(alloc, bb, .sub, inty, .{ .bin = .{ .a = s_pow, .b = c1 } });
            const rsh_m1 = try f.appendInst(alloc, bb, .sub, inty, .{ .bin = .{ .a = rsh, .b = c1 } });
            const s_half = try f.appendInst(alloc, bb, .shl, inty, .{ .bin = .{ .a = c1, .b = rsh_m1 } });
            const s_rem = try f.appendInst(alloc, bb, .bit_and, inty, .{ .bin = .{ .a = full_mant, .b = s_mask } });
            const s_gt = try f.appendInst(alloc, bb, .icmp, .i1, .{ .icmp = .{ .cond = .ugt, .a = s_rem, .b = s_half } });
            const s_eq = try f.appendInst(alloc, bb, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = s_rem, .b = s_half } });
            const s_lsb = try f.appendInst(alloc, bb, .bit_and, inty, .{ .bin = .{ .a = s_kept, .b = c1 } });
            const s_odd = try f.appendInst(alloc, bb, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = s_lsb, .b = c0 } });
            const s_tie = try f.appendInst(alloc, bb, .bit_and, .i1, .{ .bin = .{ .a = s_eq, .b = s_odd } });
            const s_rnd = try f.appendInst(alloc, bb, .bit_or, .i1, .{ .bin = .{ .a = s_gt, .b = s_tie } });
            const s_rnd_i = try f.appendInst(alloc, bb, .zext, inty, .{ .un = .{ .a = s_rnd } });
            const sub = try f.appendInst(alloc, bb, .add, inty, .{ .bin = .{ .a = s_kept, .b = s_rnd_i } });

            const mant_is_zero = try f.appendInst(alloc, bb, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = mant, .b = c0 } });
            const is_inf_nan = try f.appendInst(alloc, bb, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = exp, .b = c_exp_mask } });
            const is_ovf = try f.appendInst(alloc, bb, .icmp, .i1, .{ .icmp = .{ .cond = .ugt, .a = exp, .b = c_max_norm } });
            const nan_payload = try f.appendInst(alloc, bb, .bit_and, inty, .{ .bin = .{ .a = mant_kept, .b = c_h_mant_mask } });
            const nan_bits = try f.appendInst(alloc, bb, .bit_or, inty, .{ .bin = .{ .a = c_h_qnan, .b = nan_payload } });
            const inf_or_nan = try f.appendInst(alloc, bb, .select, inty, .{ .select = .{ .cond = mant_is_zero, .t = c_h_inf, .f = nan_bits } });
            const sub_or_zero = try f.appendInst(alloc, bb, .select, inty, .{ .select = .{ .cond = is_below_sub, .t = c0, .f = sub } });
            const fin_low = try f.appendInst(alloc, bb, .select, inty, .{ .select = .{ .cond = is_ge_norm, .t = norm, .f = sub_or_zero } });
            const finite = try f.appendInst(alloc, bb, .select, inty, .{ .select = .{ .cond = is_ovf, .t = c_h_inf, .f = fin_low } });
            const mag = try f.appendInst(alloc, bb, .select, inty, .{ .select = .{ .cond = is_inf_nan, .t = inf_or_nan, .f = finite } });
            const res = try f.appendInst(alloc, bb, .bit_or, inty, .{ .bin = .{ .a = sign, .b = mag } });
            return f.appendInst(alloc, bb, .trunc, .i16, .{ .un = .{ .a = res } });
        }

        fn evalSingleBlock(func: *const Func, args: []const u64) u64 {
            var vals: [512]u64 = @splat(0);
            const bb = func.blockConst(ir.BlockId.fromIndex(0));
            for (bb.params.items, 0..) |p, idx| vals[p.index()] = args[idx];
            for (bb.insts.items) |iid| {
                const inst = func.instConst(iid);
                const bits: u7 = if (inst.ty.isInt()) @intCast(inst.ty.bitSize(func.target)) else 64;
                const mask: u64 = if (bits == 64) ~@as(u64, 0) else (@as(u64, 1) << @intCast(bits)) - 1;
                switch (inst.op) {
                    .iconst => vals[iid.index()] = inst.data.imm64 & mask,
                    .add => vals[iid.index()] = (vals[inst.data.bin.a.index()] +% vals[inst.data.bin.b.index()]) & mask,
                    .sub => vals[iid.index()] = (vals[inst.data.bin.a.index()] -% vals[inst.data.bin.b.index()]) & mask,
                    .bit_and => vals[iid.index()] = (vals[inst.data.bin.a.index()] & vals[inst.data.bin.b.index()]) & mask,
                    .bit_or => vals[iid.index()] = (vals[inst.data.bin.a.index()] | vals[inst.data.bin.b.index()]) & mask,
                    .shl => {
                        const sh: u6 = if (bits == 64) @intCast(vals[inst.data.bin.b.index()] & 63) else @intCast(vals[inst.data.bin.b.index()] & 31);
                        vals[iid.index()] = (vals[inst.data.bin.a.index()] << sh) & mask;
                    },
                    .shr_u => {
                        const sh: u6 = if (bits == 64) @intCast(vals[inst.data.bin.b.index()] & 63) else @intCast(vals[inst.data.bin.b.index()] & 31);
                        vals[iid.index()] = ((vals[inst.data.bin.a.index()] & mask) >> sh) & mask;
                    },
                    .clz => vals[iid.index()] = @clz(@as(u32, @truncate(vals[inst.data.un.a.index()]))),
                    .zext => vals[iid.index()] = vals[inst.data.un.a.index()] & mask,
                    .trunc => vals[iid.index()] = vals[inst.data.un.a.index()] & mask,
                    .bitcast => vals[iid.index()] = vals[inst.data.un.a.index()],
                    .icmp => {
                        const ic = inst.data.icmp;
                        const a = vals[ic.a.index()];
                        const b = vals[ic.b.index()];
                        const r: bool = switch (ic.cond) {
                            .eq => a == b,
                            .ne => a != b,
                            .ult => a < b,
                            .uge => a >= b,
                            .ugt => a > b,
                            else => unreachable,
                        };
                        vals[iid.index()] = @intFromBool(r);
                    },
                    .select => {
                        const s = inst.data.select;
                        vals[iid.index()] = if ((vals[s.cond.index()] & 1) != 0) vals[s.t.index()] else vals[s.f.index()];
                    },
                    .fadd, .fsub, .fmul, .fdiv => {
                        const a: f32 = @bitCast(@as(u32, @truncate(vals[inst.data.bin.a.index()])));
                        const b: f32 = @bitCast(@as(u32, @truncate(vals[inst.data.bin.b.index()])));
                        const r: f32 = switch (inst.op) {
                            .fadd => a + b,
                            .fsub => a - b,
                            .fmul => a * b,
                            .fdiv => a / b,
                            else => unreachable,
                        };
                        vals[iid.index()] = @as(u32, @bitCast(r));
                    },
                    .fsqrt => {
                        const a: f32 = @bitCast(@as(u32, @truncate(vals[inst.data.un.a.index()])));
                        vals[iid.index()] = @as(u32, @bitCast(@sqrt(a)));
                    },
                    .ret => {
                        const rargs = func.extraInsts(inst.data.ret.vals);
                        return vals[rargs[0].index()];
                    },
                    else => unreachable,
                }
            }
            unreachable;
        }
    };

    // 1. Exhaustive f16 -> f32 and f16 -> f32 -> f16 round-trip across all 65,536 bit patterns,
    //    plus AArch64 ISel + regalloc verification.
    var f_h2f = Func.init("p34_f16_to_f32", t64);
    defer f_h2f.deinit(gpa);
    f_h2f.abi_cc = .aapcs64;
    try f_h2f.addRetType(gpa, .f32);
    const bb_h2f = try f_h2f.addBlock(gpa);
    const p_h = try f_h2f.addBlockParam(gpa, bb_h2f, .i16);
    const h2f = try Helper.buildF16ToF32(&f_h2f, gpa, bb_h2f, p_h);
    _ = try f_h2f.addRet(gpa, bb_h2f, &.{h2f});
    try verify_mod.verify(gpa, &f_h2f);

    var f_f2h = Func.init("p34_f32_to_f16", t64);
    defer f_f2h.deinit(gpa);
    f_f2h.abi_cc = .aapcs64;
    try f_f2h.addRetType(gpa, .i16);
    const bb_f2h = try f_f2h.addBlock(gpa);
    const p_f = try f_f2h.addBlockParam(gpa, bb_f2h, .f32);
    const f2h = try Helper.buildFloatToF16(&f_f2h, gpa, bb_f2h, p_f, .f32);
    _ = try f_f2h.addRet(gpa, bb_f2h, &.{f2h});
    try verify_mod.verify(gpa, &f_f2h);

    var f_d2h = Func.init("p34_f64_to_f16", t64);
    defer f_d2h.deinit(gpa);
    f_d2h.abi_cc = .aapcs64;
    try f_d2h.addRetType(gpa, .i16);
    const bb_d2h = try f_d2h.addBlock(gpa);
    const p_d = try f_d2h.addBlockParam(gpa, bb_d2h, .f64);
    const d2h = try Helper.buildFloatToF16(&f_d2h, gpa, bb_d2h, p_d, .f64);
    _ = try f_d2h.addRet(gpa, bb_d2h, &.{d2h});
    try verify_mod.verify(gpa, &f_d2h);

    for (0..65536) |raw| {
        const hbits: u16 = @intCast(raw);
        const hval: f16 = @bitCast(hbits);
        const got_f32_bits: u32 = @truncate(Helper.evalSingleBlock(&f_h2f, &.{hbits}));
        const exp_f32: f32 = @floatCast(hval);
        if (std.math.isNan(hval)) {
            const got_f32: f32 = @bitCast(got_f32_bits);
            try testing.expect(std.math.isNan(got_f32));
            try testing.expect((got_f32_bits & 0x0040_0000) != 0); // quieted
            const rt: u16 = @truncate(Helper.evalSingleBlock(&f_f2h, &.{got_f32_bits}));
            try testing.expect(std.math.isNan(@as(f16, @bitCast(rt))));
            try testing.expect((rt & 0x0200) != 0); // quiet NaN
        } else {
            try testing.expectEqual(@as(u32, @bitCast(exp_f32)), got_f32_bits);
            const rt: u16 = @truncate(Helper.evalSingleBlock(&f_f2h, &.{got_f32_bits}));
            try testing.expectEqual(hbits, rt);
            const d_bits: u64 = @bitCast(@as(f64, @floatCast(hval)));
            const rt_d: u16 = @truncate(Helper.evalSingleBlock(&f_d2h, &.{d_bits}));
            try testing.expectEqual(hbits, rt_d);
        }
    }

    // 2. Round-to-nearest-even ties, subnormal rounding boundaries, overflow, and f64 double-rounding avoidance.
    const f32_cases = [_]struct { in: u32, out: u16 }{
        .{ .in = 0x0000_0000, .out = 0x0000 }, // +0
        .{ .in = 0x8000_0000, .out = 0x8000 }, // -0
        .{ .in = 0x3300_0000, .out = 0x0000 }, // exp=102, mant=0 -> tie to even (0)
        .{ .in = 0x3300_0001, .out = 0x0001 }, // exp=102, mant=1 -> round up to smallest subnormal
        .{ .in = 0x387F_F000, .out = 0x0400 }, // exp=112, mant=0x7FF000 -> rounds up to smallest normal
        .{ .in = 0x3F80_1000, .out = 0x3C00 }, // 1.0 + half-ULP -> tie to even (0x3C00)
        .{ .in = 0x3F80_3000, .out = 0x3C02 }, // 1.0 + 1.5 ULP -> tie to even (0x3C02)
        .{ .in = 0x477F_E000, .out = 0x7BFF }, // 65504.0 (max finite f16)
        .{ .in = 0x477F_F000, .out = 0x7C00 }, // 65520.0 (midpoint) -> tie to even -> +inf
        .{ .in = 0xC77F_F000, .out = 0xFC00 }, // -65520.0 -> -inf
        .{ .in = 0x7F80_0000, .out = 0x7C00 }, // +inf
        .{ .in = 0xFF80_0000, .out = 0xFC00 }, // -inf
    };
    for (f32_cases) |tc| {
        const got: u16 = @truncate(Helper.evalSingleBlock(&f_f2h, &.{tc.in}));
        try testing.expectEqual(tc.out, got);
    }

    // f64 value slightly above midpoint between 1.0 (0x3C00) and next f16 (0x3C01):
    // rounding f64 -> f32 first ties down to 0x3C00, whereas direct f64 -> f16 rounds up to 0x3C01.
    const f64_no_dbl_round: u64 = 0x3FF0_0200_0000_0001;
    try testing.expectEqual(@as(u16, 0x3C01), @as(u16, @truncate(Helper.evalSingleBlock(&f_d2h, &.{f64_no_dbl_round}))));
    try testing.expectEqual(@as(u16, 0x3C00), @as(u16, @truncate(Helper.evalSingleBlock(&f_d2h, &.{0x3FF0_0200_0000_0000}))));

    // 3. f16 arithmetic via f32 (+, -, *, /, sqrt) edge cases + AArch64 ISel/regalloc.
    const arith_ops = [_]ir.Opcode{ .fadd, .fsub, .fmul, .fdiv };
    for (arith_ops) |op| {
        var f_ar = Func.init("p34_f16_arith", t64);
        defer f_ar.deinit(gpa);
        f_ar.abi_cc = .aapcs64;
        try f_ar.addRetType(gpa, .i16);
        const bb = try f_ar.addBlock(gpa);
        const pa = try f_ar.addBlockParam(gpa, bb, .i16);
        const pb = try f_ar.addBlockParam(gpa, bb, .i16);
        const fa = try Helper.buildF16ToF32(&f_ar, gpa, bb, pa);
        const fb = try Helper.buildF16ToF32(&f_ar, gpa, bb, pb);
        const fr = try f_ar.appendInst(gpa, bb, op, .f32, .{ .bin = .{ .a = fa, .b = fb } });
        const hr = try Helper.buildFloatToF16(&f_ar, gpa, bb, fr, .f32);
        _ = try f_ar.addRet(gpa, bb, &.{hr});
        try verify_mod.verify(gpa, &f_ar);

        const a_h: f16 = 1.5;
        const b_h: f16 = 2.0;
        const got: u16 = @truncate(Helper.evalSingleBlock(&f_ar, &.{ @as(u16, @bitCast(a_h)), @as(u16, @bitCast(b_h)) }));
        const exp_h: f16 = switch (op) {
            .fadd => a_h + b_h,
            .fsub => a_h - b_h,
            .fmul => a_h * b_h,
            .fdiv => a_h / b_h,
            else => unreachable,
        };
        try testing.expectEqual(@as(u16, @bitCast(exp_h)), got);

        var cfg = try Cfg.compute(gpa, &f_ar);
        defer cfg.deinit(gpa);
        var isel_res = try a64_isel.select(gpa, &f_ar, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
    }

    // Verify ISel + regalloc for conversion functions themselves.
    inline for (.{ &f_h2f, &f_f2h, &f_d2h }) |fp| {
        var cfg = try Cfg.compute(gpa, fp);
        defer cfg.deinit(gpa);
        var isel_res = try a64_isel.select(gpa, fp, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
    }
}

test "Phase 35 AArch64: extern_sym libcalls for f80/f128 arith and fpext/fptrunc" {
    const gpa = testing.allocator;
    const t64: ir.TargetConfig = .{};

    // 1. Soft-ABI binary ops for f128 and f80 (`x0:x1`, `x2:x3` -> `x0:x1`).
    const bin_syms = [_][:0]const u8{
        "__addtf3", "__subtf3", "__multf3", "__divtf3",
        "__addxf3", "__subxf3", "__mulxf3", "__divxf3",
    };
    for (bin_syms) |sym_name| {
        var f = Func.init("p35_bin_libcall", t64);
        defer f.deinit(gpa);
        f.abi_cc = .aapcs64;
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const a0 = try f.addBlockParam(gpa, bb0, .i64);
        const a1 = try f.addBlockParam(gpa, bb0, .i64);
        const b0 = try f.addBlockParam(gpa, bb0, .i64);
        const b1 = try f.addBlockParam(gpa, bb0, .i64);
        const sym_id = try f.addExternSym(gpa, sym_name);
        const r0 = try f.addCall(gpa, bb0, .i64, .extern_sym, sym_id, 0, &.{ a0, a1, b0, b1 });
        const r1 = try f.appendInst(gpa, bb0, .call_ret2, .i64, .{ .un = .{ .a = r0 } });
        const out = try f.appendInst(gpa, bb0, .bit_xor, .i64, .{ .bin = .{ .a = r0, .b = r1 } });
        _ = try f.addRet(gpa, bb0, &.{out});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);

        try testing.expectEqual(@as(usize, 1), isel_res.calls.items.len);
        const cp = isel_res.calls.items[0];
        try testing.expectEqual(ir.SymKind.extern_sym, cp.sym_kind);
        try testing.expectEqualStrings(sym_name, f.extern_syms.items[cp.sym_id]);
        try testing.expectEqual(@as(u8, 2), cp.ret_count);
    }

    // 2. Conversion libcalls covering all 14 f80/f128 <-> f16/f32/f64/f80/f128 shapes.
    const CastCase = struct {
        name: [:0]const u8,
        src_ty: ir.ScalarType,
        src_is_pair: bool,
        dst_ty: ir.ScalarType,
        dst_is_pair: bool,
    };
    const cast_cases = [_]CastCase{
        .{ .name = "__extendhfxf2", .src_ty = .v128, .src_is_pair = false, .dst_ty = .i64, .dst_is_pair = true },
        .{ .name = "__extendhftf2", .src_ty = .v128, .src_is_pair = false, .dst_ty = .i64, .dst_is_pair = true },
        .{ .name = "__extendsfxf2", .src_ty = .f32, .src_is_pair = false, .dst_ty = .i64, .dst_is_pair = true },
        .{ .name = "__extendsftf2", .src_ty = .f32, .src_is_pair = false, .dst_ty = .i64, .dst_is_pair = true },
        .{ .name = "__extenddfxf2", .src_ty = .f64, .src_is_pair = false, .dst_ty = .i64, .dst_is_pair = true },
        .{ .name = "__extenddftf2", .src_ty = .f64, .src_is_pair = false, .dst_ty = .i64, .dst_is_pair = true },
        .{ .name = "__extendxftf2", .src_ty = .i64, .src_is_pair = true, .dst_ty = .i64, .dst_is_pair = true },
        .{ .name = "__truncxfhf2", .src_ty = .i64, .src_is_pair = true, .dst_ty = .v128, .dst_is_pair = false },
        .{ .name = "__trunctfhf2", .src_ty = .i64, .src_is_pair = true, .dst_ty = .v128, .dst_is_pair = false },
        .{ .name = "__truncxfsf2", .src_ty = .i64, .src_is_pair = true, .dst_ty = .f32, .dst_is_pair = false },
        .{ .name = "__trunctfsf2", .src_ty = .i64, .src_is_pair = true, .dst_ty = .f32, .dst_is_pair = false },
        .{ .name = "__truncxfdf2", .src_ty = .i64, .src_is_pair = true, .dst_ty = .f64, .dst_is_pair = false },
        .{ .name = "__trunctfdf2", .src_ty = .i64, .src_is_pair = true, .dst_ty = .f64, .dst_is_pair = false },
        .{ .name = "__trunctfxf2", .src_ty = .i64, .src_is_pair = true, .dst_ty = .i64, .dst_is_pair = true },
    };
    for (cast_cases) |cc| {
        var f = Func.init("p35_cast_libcall", t64);
        defer f.deinit(gpa);
        f.abi_cc = .aapcs64;
        try f.addRetType(gpa, cc.dst_ty);
        const bb0 = try f.addBlock(gpa);
        const p0 = try f.addBlockParam(gpa, bb0, cc.src_ty);
        const sym_id = try f.addExternSym(gpa, cc.name);
        const r0 = if (cc.src_is_pair) blk: {
            const p1 = try f.addBlockParam(gpa, bb0, cc.src_ty);
            break :blk try f.addCall(gpa, bb0, cc.dst_ty, .extern_sym, sym_id, 0, &.{ p0, p1 });
        } else try f.addCall(gpa, bb0, cc.dst_ty, .extern_sym, sym_id, 0, &.{p0});
        const out = if (cc.dst_is_pair) blk: {
            const r1 = try f.appendInst(gpa, bb0, .call_ret2, .i64, .{ .un = .{ .a = r0 } });
            break :blk try f.appendInst(gpa, bb0, .bit_xor, .i64, .{ .bin = .{ .a = r0, .b = r1 } });
        } else r0;
        _ = try f.addRet(gpa, bb0, &.{out});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);

        try testing.expectEqual(@as(usize, 1), isel_res.calls.items.len);
        try testing.expectEqual(ir.SymKind.extern_sym, isel_res.calls.items[0].sym_kind);
        try testing.expectEqualStrings(cc.name, f.extern_syms.items[isel_res.calls.items[0].sym_id]);
        try testing.expectEqual(@as(u8, if (cc.dst_is_pair) 2 else 1), isel_res.calls.items[0].ret_count);
    }
}

test "Phase 36 AArch64: soft-float round, f2i_dst, and i2f_dst libcalls" {
    const gpa = testing.allocator;
    const t64: ir.TargetConfig = .{};

    // 1. Soft-ABI unary rounding libcalls for f80 and f128 (`x0:x1` -> `x0:x1`).
    const round_syms = [_][:0]const u8{
        "__floorx", "floorf128",
        "__ceilx",  "ceilf128",
        "__truncx", "truncf128",
        "__roundx", "roundf128",
    };
    for (round_syms) |sym_name| {
        var f = Func.init("p36_round_libcall", t64);
        defer f.deinit(gpa);
        f.abi_cc = .aapcs64;
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const a0 = try f.addBlockParam(gpa, bb0, .i64);
        const a1 = try f.addBlockParam(gpa, bb0, .i64);
        const sym_id = try f.addExternSym(gpa, sym_name);
        const r0 = try f.addCall(gpa, bb0, .i64, .extern_sym, sym_id, 0, &.{ a0, a1 });
        const r1 = try f.appendInst(gpa, bb0, .call_ret2, .i64, .{ .un = .{ .a = r0 } });
        const out = try f.appendInst(gpa, bb0, .bit_xor, .i64, .{ .bin = .{ .a = r0, .b = r1 } });
        _ = try f.addRet(gpa, bb0, &.{out});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);

        try testing.expectEqual(@as(usize, 1), isel_res.calls.items.len);
        const cp = isel_res.calls.items[0];
        try testing.expectEqual(ir.SymKind.extern_sym, cp.sym_kind);
        try testing.expectEqualStrings(sym_name, f.extern_syms.items[cp.sym_id]);
        try testing.expectEqual(@as(u8, 2), cp.ret_count);
    }

    // 2. f16 floor/ceil/trunc/round via f32 frint* (verify ISel emits frintm/p/z/a).
    const f16_ops = [_]struct {
        op: ir.Opcode,
        a64_op: a64_isel.A64Op,
    }{
        .{ .op = .ffloor, .a64_op = .frintm },
        .{ .op = .fceil, .a64_op = .frintp },
        .{ .op = .ftrunc, .a64_op = .frintz },
        .{ .op = .fround, .a64_op = .frinta },
    };
    for (f16_ops) |tc| {
        var f = Func.init("p36_f16_round", t64);
        defer f.deinit(gpa);
        f.abi_cc = .aapcs64;
        try f.addRetType(gpa, .f32);
        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .f32);
        const r = try f.appendInst(gpa, bb0, tc.op, .f32, .{ .un = .{ .a = p } });
        _ = try f.addRet(gpa, bb0, &.{r});
        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var saw_op = false;
        for (isel_res.vfunc.insts.items) |mi| {
            if (mi.arch_op == @backingInt(tc.a64_op)) {
                saw_op = true;
                break;
            }
        }
        try testing.expect(saw_op);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
    }

    // 3. float_from_int and int_from_float compiler_rt libcall shapes.
    const ConvCase = struct {
        name: [:0]const u8,
        src_ty: ir.ScalarType,
        src_is_pair: bool,
        dst_ty: ir.ScalarType,
        dst_is_pair: bool,
    };
    const conv_cases = [_]ConvCase{
        // float_from_int
        .{ .name = "__floatdihf", .src_ty = .i64, .src_is_pair = false, .dst_ty = .v128, .dst_is_pair = false },
        .{ .name = "__floatundihf", .src_ty = .i64, .src_is_pair = false, .dst_ty = .v128, .dst_is_pair = false },
        .{ .name = "__floattihf", .src_ty = .i64, .src_is_pair = true, .dst_ty = .v128, .dst_is_pair = false },
        .{ .name = "__floatuntihf", .src_ty = .i64, .src_is_pair = true, .dst_ty = .v128, .dst_is_pair = false },
        .{ .name = "__floatsixf", .src_ty = .i32, .src_is_pair = false, .dst_ty = .i64, .dst_is_pair = true },
        .{ .name = "__floatunsixf", .src_ty = .i32, .src_is_pair = false, .dst_ty = .i64, .dst_is_pair = true },
        .{ .name = "__floatdixf", .src_ty = .i64, .src_is_pair = false, .dst_ty = .i64, .dst_is_pair = true },
        .{ .name = "__floatundixf", .src_ty = .i64, .src_is_pair = false, .dst_ty = .i64, .dst_is_pair = true },
        .{ .name = "__floattixf", .src_ty = .i64, .src_is_pair = true, .dst_ty = .i64, .dst_is_pair = true },
        .{ .name = "__floatuntixf", .src_ty = .i64, .src_is_pair = true, .dst_ty = .i64, .dst_is_pair = true },
        .{ .name = "__floatsitf", .src_ty = .i32, .src_is_pair = false, .dst_ty = .i64, .dst_is_pair = true },
        .{ .name = "__floatunsitf", .src_ty = .i32, .src_is_pair = false, .dst_ty = .i64, .dst_is_pair = true },
        .{ .name = "__floatditf", .src_ty = .i64, .src_is_pair = false, .dst_ty = .i64, .dst_is_pair = true },
        .{ .name = "__floatunditf", .src_ty = .i64, .src_is_pair = false, .dst_ty = .i64, .dst_is_pair = true },
        .{ .name = "__floattitf", .src_ty = .i64, .src_is_pair = true, .dst_ty = .i64, .dst_is_pair = true },
        .{ .name = "__floatuntitf", .src_ty = .i64, .src_is_pair = true, .dst_ty = .i64, .dst_is_pair = true },
        .{ .name = "__floattisf", .src_ty = .i64, .src_is_pair = true, .dst_ty = .f32, .dst_is_pair = false },
        .{ .name = "__floatuntisf", .src_ty = .i64, .src_is_pair = true, .dst_ty = .f32, .dst_is_pair = false },
        .{ .name = "__floattidf", .src_ty = .i64, .src_is_pair = true, .dst_ty = .f64, .dst_is_pair = false },
        .{ .name = "__floatuntidf", .src_ty = .i64, .src_is_pair = true, .dst_ty = .f64, .dst_is_pair = false },
        // int_from_float
        .{ .name = "__fixhfti", .src_ty = .v128, .src_is_pair = false, .dst_ty = .i64, .dst_is_pair = true },
        .{ .name = "__fixunshfti", .src_ty = .v128, .src_is_pair = false, .dst_ty = .i64, .dst_is_pair = true },
        .{ .name = "__fixsfti", .src_ty = .f32, .src_is_pair = false, .dst_ty = .i64, .dst_is_pair = true },
        .{ .name = "__fixunssfti", .src_ty = .f32, .src_is_pair = false, .dst_ty = .i64, .dst_is_pair = true },
        .{ .name = "__fixdfti", .src_ty = .f64, .src_is_pair = false, .dst_ty = .i64, .dst_is_pair = true },
        .{ .name = "__fixunsdfti", .src_ty = .f64, .src_is_pair = false, .dst_ty = .i64, .dst_is_pair = true },
        .{ .name = "__fixxfsi", .src_ty = .i64, .src_is_pair = true, .dst_ty = .i32, .dst_is_pair = false },
        .{ .name = "__fixunsxfsi", .src_ty = .i64, .src_is_pair = true, .dst_ty = .i32, .dst_is_pair = false },
        .{ .name = "__fixxfdi", .src_ty = .i64, .src_is_pair = true, .dst_ty = .i64, .dst_is_pair = false },
        .{ .name = "__fixunsxfdi", .src_ty = .i64, .src_is_pair = true, .dst_ty = .i64, .dst_is_pair = false },
        .{ .name = "__fixxfti", .src_ty = .i64, .src_is_pair = true, .dst_ty = .i64, .dst_is_pair = true },
        .{ .name = "__fixunsxfti", .src_ty = .i64, .src_is_pair = true, .dst_ty = .i64, .dst_is_pair = true },
        .{ .name = "__fixtfsi", .src_ty = .i64, .src_is_pair = true, .dst_ty = .i32, .dst_is_pair = false },
        .{ .name = "__fixunstfsi", .src_ty = .i64, .src_is_pair = true, .dst_ty = .i32, .dst_is_pair = false },
        .{ .name = "__fixtfdi", .src_ty = .i64, .src_is_pair = true, .dst_ty = .i64, .dst_is_pair = false },
        .{ .name = "__fixunstfdi", .src_ty = .i64, .src_is_pair = true, .dst_ty = .i64, .dst_is_pair = false },
        .{ .name = "__fixtfti", .src_ty = .i64, .src_is_pair = true, .dst_ty = .i64, .dst_is_pair = true },
        .{ .name = "__fixunstfti", .src_ty = .i64, .src_is_pair = true, .dst_ty = .i64, .dst_is_pair = true },
    };
    for (conv_cases) |cc| {
        var f = Func.init("p36_conv_libcall", t64);
        defer f.deinit(gpa);
        f.abi_cc = .aapcs64;
        try f.addRetType(gpa, cc.dst_ty);
        const bb0 = try f.addBlock(gpa);
        const p0 = try f.addBlockParam(gpa, bb0, cc.src_ty);
        const sym_id = try f.addExternSym(gpa, cc.name);
        const r0 = if (cc.src_is_pair) blk: {
            const p1 = try f.addBlockParam(gpa, bb0, cc.src_ty);
            break :blk try f.addCall(gpa, bb0, cc.dst_ty, .extern_sym, sym_id, 0, &.{ p0, p1 });
        } else try f.addCall(gpa, bb0, cc.dst_ty, .extern_sym, sym_id, 0, &.{p0});
        const out = if (cc.dst_is_pair) blk: {
            const r1 = try f.appendInst(gpa, bb0, .call_ret2, .i64, .{ .un = .{ .a = r0 } });
            break :blk try f.appendInst(gpa, bb0, .bit_xor, .i64, .{ .bin = .{ .a = r0, .b = r1 } });
        } else r0;
        _ = try f.addRet(gpa, bb0, &.{out});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);

        try testing.expectEqual(@as(usize, 1), isel_res.calls.items.len);
        const cp = isel_res.calls.items[0];
        try testing.expectEqual(ir.SymKind.extern_sym, cp.sym_kind);
        try testing.expectEqualStrings(cc.name, f.extern_syms.items[cp.sym_id]);
        try testing.expectEqual(@as(u8, if (cc.dst_is_pair) 2 else 1), cp.ret_count);
    }
}

test "Phase 37 AArch64: odd_signed_f2i and call_ret_abi" {
    const gpa = testing.allocator;
    const t64: ir.TargetConfig = .{ .ptr_bits = 64, .endian = .little };

    // 1. `odd_signed_f2i`: sign-extend odd-width signed integer (`i7 = -1` stored with dirty
    //    upper bit `0x7F` in `.i8`) via `(x << 1) >>s 1`, then convert with `.int_to_float_s`
    //    to `-1.0` (exact!).
    {
        var f = Func.init("p37_odd_signed_f2i_i7", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .f64);
        const bb0 = try f.addBlock(gpa);
        const raw = try f.addBlockParam(gpa, bb0, .i8);
        const sh = try f.addIconst(gpa, bb0, .i8, 1);
        const shl_v = try f.appendInst(gpa, bb0, .shl, .i8, .{ .bin = .{ .a = raw, .b = sh } });
        const sext_v = try f.appendInst(gpa, bb0, .shr_s, .i8, .{ .bin = .{ .a = shl_v, .b = sh } });
        const fv = try f.appendInst(gpa, bb0, .int_to_float_s, .f64, .{ .un = .{ .a = sext_v } });
        _ = try f.addRet(gpa, bb0, &.{fv});

        try verify_mod.verify(gpa, &f);
        const res = evalSsaFunc(&f, &.{0x7F});
        try testing.expect(res == .ok);
        const got_f64: f64 = @bitCast(res.ok);
        try testing.expectEqual(@as(f64, -1.0), got_f64);

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
    }

    // 2. `call_ret_abi` (AArch64 `.fp_pair` = 2-element `f128` HFA such as `Complex(f128)`):
    //    call returns two `.v128` values in `v0` and `v1`, stored into a 32-byte sret slot
    //    passed in `x8` (modeled via `is_a64_sret`). Verify ISel and regalloc assign `v0` / `v1`.
    {
        var f = Func.init("p37_call_ret_fp_pair", t64);
        defer f.deinit(gpa);
        f.abi_cc = .aapcs64;
        f.a64_sret = true;
        const bb0 = try f.addBlock(gpa);
        const sret = try f.addBlockParam(gpa, bb0, .ptr);
        const a0 = try f.addBlockParam(gpa, bb0, .v128);
        const a1 = try f.addBlockParam(gpa, bb0, .v128);
        const b0 = try f.addBlockParam(gpa, bb0, .v128);
        const b1 = try f.addBlockParam(gpa, bb0, .v128);
        const sym_id = try f.addExternSym(gpa, "div_cf128");
        const r0 = try f.addCall(gpa, bb0, .v128, .extern_sym, sym_id, 0, &.{ a0, a1, b0, b1 });
        const r1 = try f.appendInst(gpa, bb0, .call_ret2, .v128, .{ .un = .{ .a = r0 } });
        const flags = ir.MemFlags.fromAlign(16);
        _ = try f.appendInst(gpa, bb0, .store, .void, .{
            .store = .{ .ptr = sret, .val = r0, .off = 0, .flags = flags },
        });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{
            .store = .{ .ptr = sret, .val = r1, .off = 16, .flags = flags },
        });
        _ = try f.addRet(gpa, bb0, &.{});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);

        try testing.expectEqual(@as(usize, 1), isel_res.calls.items.len);
        try testing.expectEqual(@as(u8, 2), isel_res.calls.items[0].ret_count);
    }
}

test "Phase 38 AArch64: pair sat_ty (i96/u96/i128/u128)" {
    const gpa = testing.allocator;
    const t64: ir.TargetConfig = .{ .ptr_bits = 64, .endian = .little };

    const Helper = struct {
        fn canonHi(f: *Func, alloc: std.mem.Allocator, bb: ir.BlockId, hi: ir.InstId, bits: u16, signed: bool) !ir.InstId {
            if (bits == 128) return hi;
            if (bits == 96) {
                const h32 = try f.appendInst(alloc, bb, .trunc, .i32, .{ .un = .{ .a = hi } });
                return f.appendInst(alloc, bb, if (signed) .sext else .zext, .i64, .{ .un = .{ .a = h32 } });
            }
            unreachable;
        }

        fn buildAndCheck(
            alloc: std.mem.Allocator,
            target: ir.TargetConfig,
            bits: u16,
            signed: bool,
            is_add: bool,
            a_lo: u64,
            a_hi: u64,
            b_lo: u64,
            b_hi: u64,
            exp_lo: u64,
            exp_hi: u64,
        ) !void {
            var f = Func.init("p38_pair_sat", target);
            defer f.deinit(alloc);
            try f.addRetType(alloc, .i64);
            try f.addRetType(alloc, .i64);
            const bb0 = try f.addBlock(alloc);
            const p_a_lo = try f.addBlockParam(alloc, bb0, .i64);
            const p_a_hi = try f.addBlockParam(alloc, bb0, .i64);
            const p_b_lo = try f.addBlockParam(alloc, bb0, .i64);
            const p_b_hi = try f.addBlockParam(alloc, bb0, .i64);

            const ca_hi = try canonHi(&f, alloc, bb0, p_a_hi, bits, signed);
            const cb_hi = try canonHi(&f, alloc, bb0, p_b_hi, bits, signed);
            const hi_bits: u16 = bits - 64;

            const lo: ir.InstId, const raw_hi: ir.InstId, const ovf_full: ir.InstId = if (is_add) blk: {
                const sum_lo = try f.appendInst(alloc, bb0, .add, .i64, .{ .bin = .{ .a = p_a_lo, .b = p_b_lo } });
                const carry1 = try f.appendInst(alloc, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = sum_lo, .b = p_a_lo } });
                const carry_i64 = try f.appendInst(alloc, bb0, .zext, .i64, .{ .un = .{ .a = carry1 } });
                const hi0 = try f.appendInst(alloc, bb0, .add, .i64, .{ .bin = .{ .a = ca_hi, .b = cb_hi } });
                const r_hi = try f.appendInst(alloc, bb0, .add, .i64, .{ .bin = .{ .a = hi0, .b = carry_i64 } });
                const ovf_i: ir.InstId = if (!signed) o: {
                    const c0 = try f.appendInst(alloc, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = hi0, .b = ca_hi } });
                    const c1 = try f.appendInst(alloc, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = r_hi, .b = hi0 } });
                    break :o try f.appendInst(alloc, bb0, .bit_or, .i1, .{ .bin = .{ .a = c0, .b = c1 } });
                } else o: {
                    const xa = try f.appendInst(alloc, bb0, .bit_xor, .i64, .{ .bin = .{ .a = r_hi, .b = ca_hi } });
                    const xb = try f.appendInst(alloc, bb0, .bit_xor, .i64, .{ .bin = .{ .a = r_hi, .b = cb_hi } });
                    const both = try f.appendInst(alloc, bb0, .bit_and, .i64, .{ .bin = .{ .a = xa, .b = xb } });
                    const zero = try f.addIconst(alloc, bb0, .i64, 0);
                    break :o try f.appendInst(alloc, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .slt, .a = both, .b = zero } });
                };
                break :blk .{ sum_lo, r_hi, ovf_i };
            } else blk: {
                const borrow1 = try f.appendInst(alloc, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = p_a_lo, .b = p_b_lo } });
                const borrow_i64 = try f.appendInst(alloc, bb0, .zext, .i64, .{ .un = .{ .a = borrow1 } });
                const diff_lo = try f.appendInst(alloc, bb0, .sub, .i64, .{ .bin = .{ .a = p_a_lo, .b = p_b_lo } });
                const hi0 = try f.appendInst(alloc, bb0, .sub, .i64, .{ .bin = .{ .a = ca_hi, .b = cb_hi } });
                const r_hi = try f.appendInst(alloc, bb0, .sub, .i64, .{ .bin = .{ .a = hi0, .b = borrow_i64 } });
                const ovf_i: ir.InstId = if (!signed) o: {
                    const b0 = try f.appendInst(alloc, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = ca_hi, .b = cb_hi } });
                    const b1 = try f.appendInst(alloc, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = hi0, .b = borrow_i64 } });
                    break :o try f.appendInst(alloc, bb0, .bit_or, .i1, .{ .bin = .{ .a = b0, .b = b1 } });
                } else o: {
                    const xab = try f.appendInst(alloc, bb0, .bit_xor, .i64, .{ .bin = .{ .a = ca_hi, .b = cb_hi } });
                    const xad = try f.appendInst(alloc, bb0, .bit_xor, .i64, .{ .bin = .{ .a = ca_hi, .b = r_hi } });
                    const both = try f.appendInst(alloc, bb0, .bit_and, .i64, .{ .bin = .{ .a = xab, .b = xad } });
                    const zero = try f.addIconst(alloc, bb0, .i64, 0);
                    break :o try f.appendInst(alloc, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .slt, .a = both, .b = zero } });
                };
                break :blk .{ diff_lo, r_hi, ovf_i };
            };

            const canon_hi = try canonHi(&f, alloc, bb0, raw_hi, bits, signed);
            const ovf: ir.InstId = if (bits == 128 or (!signed and !is_add))
                ovf_full
            else
                try f.appendInst(alloc, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = raw_hi, .b = canon_hi } });

            const res_lo: ir.InstId, const res_hi: ir.InstId = if (!signed) blk: {
                const sat_lo_val: u64 = if (is_add) std.math.maxInt(u64) else 0;
                const sat_hi_val: u64 = if (is_add)
                    (if (hi_bits == 64) std.math.maxInt(u64) else (@as(u64, 1) << @intCast(hi_bits)) - 1)
                else
                    0;
                const c_sat_lo = try f.addIconst(alloc, bb0, .i64, sat_lo_val);
                const c_sat_hi = try f.addIconst(alloc, bb0, .i64, sat_hi_val);
                break :blk .{
                    try f.appendInst(alloc, bb0, .select, .i64, .{ .select = .{ .cond = ovf, .t = c_sat_lo, .f = lo } }),
                    try f.appendInst(alloc, bb0, .select, .i64, .{ .select = .{ .cond = ovf, .t = c_sat_hi, .f = canon_hi } }),
                };
            } else blk: {
                const smax_hi: u64 = (@as(u64, 1) << @intCast(hi_bits - 1)) - 1;
                const smin_hi: u64 = 0 -% (@as(u64, 1) << @intCast(hi_bits - 1));
                const zero = try f.addIconst(alloc, bb0, .i64, 0);
                const a_neg = try f.appendInst(alloc, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .slt, .a = ca_hi, .b = zero } });
                const c_max_lo = try f.addIconst(alloc, bb0, .i64, std.math.maxInt(u64));
                const c_min_hi = try f.addIconst(alloc, bb0, .i64, smin_hi);
                const c_max_hi = try f.addIconst(alloc, bb0, .i64, smax_hi);
                const sat_lo = try f.appendInst(alloc, bb0, .select, .i64, .{ .select = .{ .cond = a_neg, .t = zero, .f = c_max_lo } });
                const sat_hi = try f.appendInst(alloc, bb0, .select, .i64, .{ .select = .{ .cond = a_neg, .t = c_min_hi, .f = c_max_hi } });
                break :blk .{
                    try f.appendInst(alloc, bb0, .select, .i64, .{ .select = .{ .cond = ovf, .t = sat_lo, .f = lo } }),
                    try f.appendInst(alloc, bb0, .select, .i64, .{ .select = .{ .cond = ovf, .t = sat_hi, .f = canon_hi } }),
                };
            };
            _ = try f.addRet(alloc, bb0, &.{ res_lo, res_hi });

            try verify_mod.verify(alloc, &f);
            // Verify AArch64 ISel + regalloc lower the pair select cleanly.
            var cfg = try Cfg.compute(alloc, &f);
            defer cfg.deinit(alloc);
            var isel_res = try a64_isel.select(alloc, &f, &cfg, .{});
            defer isel_res.deinit(alloc);
            var valloc = try regalloc.allocate(alloc, &isel_res.vfunc);
            defer valloc.deinit(alloc);

            // Evaluate directly by checking `res_lo` and `res_hi` with a selector param.
            var f_chk = Func.init("p38_chk", target);
            defer f_chk.deinit(alloc);
            try f_chk.addRetType(alloc, .i64);
            const bb = try f_chk.addBlock(alloc);
            const q_a_lo = try f_chk.addBlockParam(alloc, bb, .i64);
            const q_a_hi = try f_chk.addBlockParam(alloc, bb, .i64);
            const q_b_lo = try f_chk.addBlockParam(alloc, bb, .i64);
            const q_b_hi = try f_chk.addBlockParam(alloc, bb, .i64);
            const q_pick = try f_chk.addBlockParam(alloc, bb, .i1);

            const qca_hi = try canonHi(&f_chk, alloc, bb, q_a_hi, bits, signed);
            const qcb_hi = try canonHi(&f_chk, alloc, bb, q_b_hi, bits, signed);
            const qlo: ir.InstId, const qraw_hi: ir.InstId, const qovf_full: ir.InstId = if (is_add) blk: {
                const sum_lo = try f_chk.appendInst(alloc, bb, .add, .i64, .{ .bin = .{ .a = q_a_lo, .b = q_b_lo } });
                const carry1 = try f_chk.appendInst(alloc, bb, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = sum_lo, .b = q_a_lo } });
                const carry_i64 = try f_chk.appendInst(alloc, bb, .zext, .i64, .{ .un = .{ .a = carry1 } });
                const hi0 = try f_chk.appendInst(alloc, bb, .add, .i64, .{ .bin = .{ .a = qca_hi, .b = qcb_hi } });
                const r_hi = try f_chk.appendInst(alloc, bb, .add, .i64, .{ .bin = .{ .a = hi0, .b = carry_i64 } });
                const ovf_i: ir.InstId = if (!signed) o: {
                    const c0 = try f_chk.appendInst(alloc, bb, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = hi0, .b = qca_hi } });
                    const c1 = try f_chk.appendInst(alloc, bb, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = r_hi, .b = hi0 } });
                    break :o try f_chk.appendInst(alloc, bb, .bit_or, .i1, .{ .bin = .{ .a = c0, .b = c1 } });
                } else o: {
                    const xa = try f_chk.appendInst(alloc, bb, .bit_xor, .i64, .{ .bin = .{ .a = r_hi, .b = qca_hi } });
                    const xb = try f_chk.appendInst(alloc, bb, .bit_xor, .i64, .{ .bin = .{ .a = r_hi, .b = qcb_hi } });
                    const both = try f_chk.appendInst(alloc, bb, .bit_and, .i64, .{ .bin = .{ .a = xa, .b = xb } });
                    const zero = try f_chk.addIconst(alloc, bb, .i64, 0);
                    break :o try f_chk.appendInst(alloc, bb, .icmp, .i1, .{ .icmp = .{ .cond = .slt, .a = both, .b = zero } });
                };
                break :blk .{ sum_lo, r_hi, ovf_i };
            } else blk: {
                const borrow1 = try f_chk.appendInst(alloc, bb, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = q_a_lo, .b = q_b_lo } });
                const borrow_i64 = try f_chk.appendInst(alloc, bb, .zext, .i64, .{ .un = .{ .a = borrow1 } });
                const diff_lo = try f_chk.appendInst(alloc, bb, .sub, .i64, .{ .bin = .{ .a = q_a_lo, .b = q_b_lo } });
                const hi0 = try f_chk.appendInst(alloc, bb, .sub, .i64, .{ .bin = .{ .a = qca_hi, .b = qcb_hi } });
                const r_hi = try f_chk.appendInst(alloc, bb, .sub, .i64, .{ .bin = .{ .a = hi0, .b = borrow_i64 } });
                const ovf_i: ir.InstId = if (!signed) o: {
                    const b0 = try f_chk.appendInst(alloc, bb, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = qca_hi, .b = qcb_hi } });
                    const b1 = try f_chk.appendInst(alloc, bb, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = hi0, .b = borrow_i64 } });
                    break :o try f_chk.appendInst(alloc, bb, .bit_or, .i1, .{ .bin = .{ .a = b0, .b = b1 } });
                } else o: {
                    const xab = try f_chk.appendInst(alloc, bb, .bit_xor, .i64, .{ .bin = .{ .a = qca_hi, .b = qcb_hi } });
                    const xad = try f_chk.appendInst(alloc, bb, .bit_xor, .i64, .{ .bin = .{ .a = qca_hi, .b = r_hi } });
                    const both = try f_chk.appendInst(alloc, bb, .bit_and, .i64, .{ .bin = .{ .a = xab, .b = xad } });
                    const zero = try f_chk.addIconst(alloc, bb, .i64, 0);
                    break :o try f_chk.appendInst(alloc, bb, .icmp, .i1, .{ .icmp = .{ .cond = .slt, .a = both, .b = zero } });
                };
                break :blk .{ diff_lo, r_hi, ovf_i };
            };
            const qcanon_hi = try canonHi(&f_chk, alloc, bb, qraw_hi, bits, signed);
            const qovf: ir.InstId = if (bits == 128 or (!signed and !is_add))
                qovf_full
            else
                try f_chk.appendInst(alloc, bb, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = qraw_hi, .b = qcanon_hi } });
            const qres_lo: ir.InstId, const qres_hi: ir.InstId = if (!signed) blk: {
                const sat_lo_val: u64 = if (is_add) std.math.maxInt(u64) else 0;
                const sat_hi_val: u64 = if (is_add)
                    (if (hi_bits == 64) std.math.maxInt(u64) else (@as(u64, 1) << @intCast(hi_bits)) - 1)
                else
                    0;
                const c_sat_lo = try f_chk.addIconst(alloc, bb, .i64, sat_lo_val);
                const c_sat_hi = try f_chk.addIconst(alloc, bb, .i64, sat_hi_val);
                break :blk .{
                    try f_chk.appendInst(alloc, bb, .select, .i64, .{ .select = .{ .cond = qovf, .t = c_sat_lo, .f = qlo } }),
                    try f_chk.appendInst(alloc, bb, .select, .i64, .{ .select = .{ .cond = qovf, .t = c_sat_hi, .f = qcanon_hi } }),
                };
            } else blk: {
                const smax_hi: u64 = (@as(u64, 1) << @intCast(hi_bits - 1)) - 1;
                const smin_hi: u64 = 0 -% (@as(u64, 1) << @intCast(hi_bits - 1));
                const zero = try f_chk.addIconst(alloc, bb, .i64, 0);
                const a_neg = try f_chk.appendInst(alloc, bb, .icmp, .i1, .{ .icmp = .{ .cond = .slt, .a = qca_hi, .b = zero } });
                const c_max_lo = try f_chk.addIconst(alloc, bb, .i64, std.math.maxInt(u64));
                const c_min_hi = try f_chk.addIconst(alloc, bb, .i64, smin_hi);
                const c_max_hi = try f_chk.addIconst(alloc, bb, .i64, smax_hi);
                const sat_lo = try f_chk.appendInst(alloc, bb, .select, .i64, .{ .select = .{ .cond = a_neg, .t = zero, .f = c_max_lo } });
                const sat_hi = try f_chk.appendInst(alloc, bb, .select, .i64, .{ .select = .{ .cond = a_neg, .t = c_min_hi, .f = c_max_hi } });
                break :blk .{
                    try f_chk.appendInst(alloc, bb, .select, .i64, .{ .select = .{ .cond = qovf, .t = sat_lo, .f = qlo } }),
                    try f_chk.appendInst(alloc, bb, .select, .i64, .{ .select = .{ .cond = qovf, .t = sat_hi, .f = qcanon_hi } }),
                };
            };
            const picked = try f_chk.appendInst(alloc, bb, .select, .i64, .{ .select = .{ .cond = q_pick, .t = qres_hi, .f = qres_lo } });
            _ = try f_chk.addRet(alloc, bb, &.{picked});

            try verify_mod.verify(alloc, &f_chk);
            const got_lo = evalSsaFunc(&f_chk, &.{ a_lo, a_hi, b_lo, b_hi, 0 });
            try testing.expect(got_lo == .ok);
            try testing.expectEqual(exp_lo, got_lo.ok);
            const got_hi = evalSsaFunc(&f_chk, &.{ a_lo, a_hi, b_lo, b_hi, 1 });
            try testing.expect(got_hi == .ok);
            try testing.expectEqual(exp_hi, got_hi.ok);
        }
    };

    const max64 = std.math.maxInt(u64);

    // i96 add_sat / sub_sat: normal, positive saturate, negative saturate (with dirty upper hi bits)
    try Helper.buildAndCheck(gpa, t64, 96, true, true, max64, 0, 1, 0, 0, 1);
    try Helper.buildAndCheck(gpa, t64, 96, true, true, max64, 0x0000_0000_7FFF_FFFF, 1, 0, max64, 0x0000_0000_7FFF_FFFF);
    try Helper.buildAndCheck(gpa, t64, 96, true, true, 0, 0x0000_0000_8000_0000, max64, 0x0000_0000_FFFF_FFFF, 0, 0xFFFF_FFFF_8000_0000);
    try Helper.buildAndCheck(gpa, t64, 96, true, false, 0, 0x0000_0000_8000_0000, 1, 0, 0, 0xFFFF_FFFF_8000_0000);
    try Helper.buildAndCheck(gpa, t64, 96, true, false, max64, 0x0000_0000_7FFF_FFFF, max64, 0xFFFF_FFFF_FFFF_FFFF, max64, 0x0000_0000_7FFF_FFFF);

    // u96 add_sat / sub_sat: normal, saturate max, underflow to 0 (with dirty upper hi bits)
    try Helper.buildAndCheck(gpa, t64, 96, false, true, max64, 0, 1, 0, 0, 1);
    try Helper.buildAndCheck(gpa, t64, 96, false, true, max64, 0xAAAA_BBBB_FFFF_FFFF, 1, 0, max64, 0x0000_0000_FFFF_FFFF);
    try Helper.buildAndCheck(gpa, t64, 96, false, false, 0, 1, 1, 0, max64, 0);
    try Helper.buildAndCheck(gpa, t64, 96, false, false, 0, 1, 1, 1, 0, 0);

    // i128 add_sat / sub_sat: normal, positive saturate, negative saturate
    try Helper.buildAndCheck(gpa, t64, 128, true, true, max64, 0, 1, 0, 0, 1);
    try Helper.buildAndCheck(gpa, t64, 128, true, true, max64, 0x7FFF_FFFF_FFFF_FFFF, 1, 0, max64, 0x7FFF_FFFF_FFFF_FFFF);
    try Helper.buildAndCheck(gpa, t64, 128, true, true, 0, 0x8000_0000_0000_0000, max64, max64, 0, 0x8000_0000_0000_0000);
    try Helper.buildAndCheck(gpa, t64, 128, true, false, 0, 0x8000_0000_0000_0000, 1, 0, 0, 0x8000_0000_0000_0000);
    try Helper.buildAndCheck(gpa, t64, 128, true, false, 0, 0, 0, 0x8000_0000_0000_0000, max64, 0x7FFF_FFFF_FFFF_FFFF);

    // u128 add_sat / sub_sat: normal, saturate max, underflow to 0
    try Helper.buildAndCheck(gpa, t64, 128, false, true, max64, 0, 1, 0, 0, 1);
    try Helper.buildAndCheck(gpa, t64, 128, false, true, max64, max64, 1, 0, max64, max64);
    try Helper.buildAndCheck(gpa, t64, 128, false, false, 0, 1, 1, 0, max64, 0);
    try Helper.buildAndCheck(gpa, t64, 128, false, false, 5, 0, 6, 0, 0, 0);
}

test "Phase 39 AArch64: non-HFA union sret and gp_pair ABI" {
    const gpa = testing.allocator;
    const t64: ir.TargetConfig = .{ .ptr_bits = 64, .endian = .little };

    // 1. A >16B tagged union containing a float field (like `std.json.Value`) is NOT an HFA
    //    under AAPCS64 / `Select.zig:CallAbiIterator.homogeneousAggregateBaseType` and returns
    //    indirectly via `x8` (`a64_sret`). Verify `vfunc` and `alloc.operand_regs`:
    //    - `sret` arrives in `x8` and does NOT consume `x0`, so `float_bits` arrives in `x0`.
    //    - `store` instructions write through the `sret` pointer (`x8`).
    //    - `A64Op.ret` has 0 return operands (no `v0..v3` FP return registers).
    {
        var f = Func.init("p39_union_sret_ret", t64);
        defer f.deinit(gpa);
        f.abi_cc = .aapcs64;
        f.a64_sret = true;
        const bb0 = try f.addBlock(gpa);
        const sret = try f.addBlockParam(gpa, bb0, .ptr);
        const float_bits = try f.addBlockParam(gpa, bb0, .i64);
        const tag = try f.addIconst(gpa, bb0, .i64, 3);
        const flags = ir.MemFlags.fromAlign(8);
        _ = try f.appendInst(gpa, bb0, .store, .void, .{
            .store = .{ .ptr = sret, .val = float_bits, .off = 0, .flags = flags },
        });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{
            .store = .{ .ptr = sret, .val = tag, .off = 40, .flags = flags },
        });
        _ = try f.addRet(gpa, bb0, &.{});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);

        var saw_entry_args = false;
        var sret_vreg: ?mach.VReg = null;
        var saw_ret = false;
        var store_count: usize = 0;
        const vf = &isel_res.vfunc;
        for (vf.insts.items) |mi| {
            const op: a64_isel.A64Op = @fromBackingInt(mi.arch_op);
            const r = mi.operands;
            const op_slice = vf.operands.items[r.start .. r.start + r.len];
            const regs = alloc.operand_regs[r.start .. r.start + r.len];
            if (op == .entry_args) {
                saw_entry_args = true;
                try testing.expectEqual(@as(usize, 2), op_slice.len);
                try testing.expectEqual(mach.RegClass.gp, vf.vregs.items[op_slice[0].vreg.index()].class);
                try testing.expectEqual(mach.RegClass.gp, vf.vregs.items[op_slice[1].vreg.index()].class);
                try testing.expectEqual(a64_target.gp.x8, regs[0]);
                try testing.expectEqual(a64_target.gp.x0, regs[1]);
                sret_vreg = op_slice[0].vreg;
            } else if (op == .store) {
                store_count += 1;
                try testing.expect(sret_vreg != null);
                try testing.expectEqual(sret_vreg.?, op_slice[0].vreg);
            } else if (op == .ret) {
                saw_ret = true;
                try testing.expectEqual(@as(usize, 0), op_slice.len);
            }
        }
        try testing.expect(saw_entry_args);
        try testing.expectEqual(@as(usize, 2), store_count);
        try testing.expect(saw_ret);
    }

    // 2. A 9..16B union containing a float field is also NOT an HFA and returns in the GP pair
    //    `x0, x1` (`.i64, .i64`), not `v0..v3`. Verify `A64Op.ret` assigns GP regs `x0` and `x1`.
    {
        var f = Func.init("p39_union_gp_pair_ret", t64);
        defer f.deinit(gpa);
        f.abi_cc = .aapcs64;
        try f.addRetType(gpa, .i64);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const fval = try f.addBlockParam(gpa, bb0, .f64);
        const tag = try f.addBlockParam(gpa, bb0, .i64);
        const lo = try f.appendInst(gpa, bb0, .bitcast, .i64, .{ .un = .{ .a = fval } });
        _ = try f.addRet(gpa, bb0, &.{ lo, tag });

        try verify_mod.verify(gpa, &f);

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);

        var saw_ret = false;
        const vf = &isel_res.vfunc;
        for (vf.insts.items) |mi| {
            const op: a64_isel.A64Op = @fromBackingInt(mi.arch_op);
            if (op == .ret) {
                saw_ret = true;
                const r = mi.operands;
                const op_slice = vf.operands.items[r.start .. r.start + r.len];
                const regs = alloc.operand_regs[r.start .. r.start + r.len];
                try testing.expectEqual(@as(usize, 2), op_slice.len);
                try testing.expectEqual(mach.RegClass.gp, vf.vregs.items[op_slice[0].vreg.index()].class);
                try testing.expectEqual(mach.RegClass.gp, vf.vregs.items[op_slice[1].vreg.index()].class);
                try testing.expectEqual(a64_target.gp.x0, regs[0]);
                try testing.expectEqual(a64_target.gp.x1, regs[1]);
            }
        }
        try testing.expect(saw_ret);
    }
}

test "Phase 40 AArch64: u1 add_safe and sub_safe" {
    const gpa = testing.allocator;
    const t64: ir.TargetConfig = .{ .ptr_bits = 64, .endian = .little };

    // Verify exact truth table for unsigned 1-bit (`u1`) checked add/sub lowered as pure `.i1`
    // bitwise ops (the lowering emitted by `lowerSafeAddSub` for `sty == .i1`, e.g.
    // `EnumIndexer.indexOf` on 2-variant enums like `link.File.LazySymbol.Kind`):
    // - add_safe: res = a ^ b, ovf = a & b (traps only on 1 + 1)
    // - sub_safe: res = a ^ b, ovf = (a ^ 1) & b (traps only on 0 - 1)
    for ([_]bool{ true, false }) |is_add| {
        var f = Func.init(if (is_add) "p40_u1_add_safe" else "p40_u1_sub_safe", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i1);
        const bb0 = try f.addBlock(gpa);
        const a = try f.addBlockParam(gpa, bb0, .i1);
        const b = try f.addBlockParam(gpa, bb0, .i1);
        const res = try f.appendInst(gpa, bb0, .bit_xor, .i1, .{ .bin = .{ .a = a, .b = b } });
        const ovf = if (is_add)
            try f.appendInst(gpa, bb0, .bit_and, .i1, .{ .bin = .{ .a = a, .b = b } })
        else blk: {
            const one = try f.addIconst(gpa, bb0, .i1, 1);
            const not_a = try f.appendInst(gpa, bb0, .bit_xor, .i1, .{ .bin = .{ .a = a, .b = one } });
            break :blk try f.appendInst(gpa, bb0, .bit_and, .i1, .{ .bin = .{ .a = not_a, .b = b } });
        };
        const trap_bb = try f.addBlock(gpa);
        const ok_bb = try f.addBlock(gpa);
        _ = try f.addBrIf(gpa, bb0, ovf, trap_bb, &.{}, ok_bb, &.{});
        _ = try f.appendInst(gpa, trap_bb, .trap, .void, .{ .none = {} });
        _ = try f.addRet(gpa, ok_bb, &.{res});

        try verify_mod.verify(gpa, &f);

        const Case = struct { a: u64, b: u64, trap: bool, expected: u64 };
        const cases: [4]Case = if (is_add) .{
            .{ .a = 0, .b = 0, .trap = false, .expected = 0 },
            .{ .a = 0, .b = 1, .trap = false, .expected = 1 },
            .{ .a = 1, .b = 0, .trap = false, .expected = 1 },
            .{ .a = 1, .b = 1, .trap = true, .expected = 0 },
        } else .{
            .{ .a = 0, .b = 0, .trap = false, .expected = 0 },
            .{ .a = 0, .b = 1, .trap = true, .expected = 0 },
            .{ .a = 1, .b = 0, .trap = false, .expected = 1 },
            .{ .a = 1, .b = 1, .trap = false, .expected = 0 },
        };
        for (cases) |c| {
            const got = evalSsaFunc(&f, &.{ c.a, c.b });
            if (c.trap) {
                try testing.expect(got == .trapped);
            } else {
                try testing.expect(got == .ok);
                try testing.expectEqual(c.expected, got.ok);
            }
        }

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
    }
}

test "Phase 41 AArch64: packed struct pair128 field init and hi canonicalization" {
    const gpa = testing.allocator;
    const t64: ir.TargetConfig = .{ .ptr_bits = 64, .endian = .little };

    // Case 1: FloatRepr(f128)-like layout: mantissa: u112 @ bit 0, exponent: u15 @ bit 112, sign: u1 @ bit 127.
    // Feed dirty bits in mantissa.hi (bits 48..63 = 0xFFFF) to verify zero upper-bit leakage into exponent/sign.
    {
        var f = Func.init("p41_packed_f128_repr_hi", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const m_hi_dirty = try f.addBlockParam(gpa, bb0, .i64);
        const exp = try f.addBlockParam(gpa, bb0, .i16);
        const sign = try f.addBlockParam(gpa, bb0, .i1);

        var acc_hi = try f.addIconst(gpa, bb0, .i64, 0);

        // Field 0: mantissa (u112) @ bit_off = 0 -> canonPairHi(m_hi_dirty, 112, false) masks to low 48 bits.
        const m_hi_mask = try f.addIconst(gpa, bb0, .i64, (@as(u64, 1) << 48) - 1);
        const m_hi = try f.appendInst(gpa, bb0, .bit_and, .i64, .{ .bin = .{ .a = m_hi_dirty, .b = m_hi_mask } });
        acc_hi = try f.appendInst(gpa, bb0, .bit_or, .i64, .{ .bin = .{ .a = acc_hi, .b = m_hi } });

        // Field 1: exponent (u15) @ bit_off = 112.
        const exp64 = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = exp } });
        const exp_mask = try f.addIconst(gpa, bb0, .i64, (@as(u64, 1) << 15) - 1);
        const exp_masked = try f.appendInst(gpa, bb0, .bit_and, .i64, .{ .bin = .{ .a = exp64, .b = exp_mask } });
        const exp_sh = try f.addIconst(gpa, bb0, .i64, 112 - 64);
        const exp_part = try f.appendInst(gpa, bb0, .shl, .i64, .{ .bin = .{ .a = exp_masked, .b = exp_sh } });
        acc_hi = try f.appendInst(gpa, bb0, .bit_or, .i64, .{ .bin = .{ .a = acc_hi, .b = exp_part } });

        // Field 2: sign (u1) @ bit_off = 127.
        const sign64 = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = sign } });
        const sign_sh = try f.addIconst(gpa, bb0, .i64, 127 - 64);
        const sign_part = try f.appendInst(gpa, bb0, .shl, .i64, .{ .bin = .{ .a = sign64, .b = sign_sh } });
        acc_hi = try f.appendInst(gpa, bb0, .bit_or, .i64, .{ .bin = .{ .a = acc_hi, .b = sign_part } });

        _ = try f.addRet(gpa, bb0, &.{acc_hi});
        try verify_mod.verify(gpa, &f);

        const mant_hi_clean: u64 = 0x0000_fedc_ba98_7654;
        const mant_hi_dirty: u64 = 0xffff_0000_0000_0000 | mant_hi_clean;
        const got_pos = evalSsaFunc(&f, &.{ mant_hi_dirty, 0x3fff, 0 });
        try testing.expect(got_pos == .ok);
        try testing.expectEqual(mant_hi_clean | (@as(u64, 0x3fff) << 48), got_pos.ok);

        const got_neg = evalSsaFunc(&f, &.{ mant_hi_dirty, 0x3fff, 1 });
        try testing.expect(got_neg == .ok);
        try testing.expectEqual(mant_hi_clean | (@as(u64, 0x3fff) << 48) | (@as(u64, 1) << 63), got_neg.ok);

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
    }

    // Case 2: Unaligned wide field (fbits = 72) at bit_off = 12 inside a 96-bit packed struct.
    {
        var f = Func.init("p41_packed_pair_unaligned_hi", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const v_lo = try f.addBlockParam(gpa, bb0, .i64);
        const v_hi_dirty = try f.addBlockParam(gpa, bb0, .i64);

        const v_hi_mask = try f.addIconst(gpa, bb0, .i64, (@as(u64, 1) << (72 - 64)) - 1);
        const v_hi = try f.appendInst(gpa, bb0, .bit_and, .i64, .{ .bin = .{ .a = v_hi_dirty, .b = v_hi_mask } });

        const lsh = try f.addIconst(gpa, bb0, .i64, 12);
        const rsh = try f.addIconst(gpa, bb0, .i64, 64 - 12);
        const carry = try f.appendInst(gpa, bb0, .shr_u, .i64, .{ .bin = .{ .a = v_lo, .b = rsh } });
        const hi_shifted = try f.appendInst(gpa, bb0, .shl, .i64, .{ .bin = .{ .a = v_hi, .b = lsh } });
        const hi_part = try f.appendInst(gpa, bb0, .bit_or, .i64, .{ .bin = .{ .a = hi_shifted, .b = carry } });
        // Canonicalize 96-bit backing int hi (trunc.i32 + zext.i64).
        const h32 = try f.appendInst(gpa, bb0, .trunc, .i32, .{ .un = .{ .a = hi_part } });
        const acc_hi = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = h32 } });

        _ = try f.addRet(gpa, bb0, &.{acc_hi});
        try verify_mod.verify(gpa, &f);

        const v_lo_in: u64 = 0xabc0_0000_0000_0001;
        const v_hi_dirty_in: u64 = 0xffff_ffff_ffff_ff5a; // valid low 8 bits = 0x5a
        const expected_hi: u64 = (@as(u64, 0x5a) << 12) | (v_lo_in >> 52);
        const got = evalSsaFunc(&f, &.{ v_lo_in, v_hi_dirty_in });
        try testing.expect(got == .ok);
        try testing.expectEqual(expected_hi, got.ok);

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
    }
}

test "Phase 42 AArch64: signed odd-width add_safe/sub_safe (i6, i13, i45)" {
    const gpa = testing.allocator;
    const t64: ir.TargetConfig = .{ .ptr_bits = 64, .endian = .little };

    const Case = struct {
        sty: ir.ScalarType,
        bits: u6,
        sty_bits: u16,
        dirty_pos: u64,
        dirty_neg: u64,
    };
    const cases = [_]Case{
        .{ .sty = .i8, .bits = 6, .sty_bits = 8, .dirty_pos = 0xC0, .dirty_neg = 0x40 },
        .{ .sty = .i16, .bits = 13, .sty_bits = 16, .dirty_pos = 0xE000, .dirty_neg = 0x4000 },
        .{ .sty = .i64, .bits = 45, .sty_bits = 64, .dirty_pos = 0xFFFF_E000_0000_0000, .dirty_neg = 0x2AA0_0000_0000_0000 },
    };

    for (cases) |c| {
        const container_mask: u64 = if (c.sty_bits == 64) ~@as(u64, 0) else (@as(u64, 1) << @intCast(c.sty_bits)) - 1;
        const odd_mask: u64 = (@as(u64, 1) << c.bits) - 1;
        const max_val: i64 = @intCast((@as(u64, 1) << (c.bits - 1)) - 1);
        const min_val: i64 = -max_val - 1;
        const max_u: u64 = @as(u64, @bitCast(max_val)) & container_mask;
        const min_u: u64 = @as(u64, @bitCast(min_val)) & container_mask;
        const neg1_u: u64 = @as(u64, @bitCast(@as(i64, -1))) & container_mask;
        const shift_amt: u64 = c.sty_bits - c.bits;

        for ([_]bool{ true, false }) |is_add| {
            var f = Func.init(if (is_add) "p42_add_safe_odd_s" else "p42_sub_safe_odd_s", t64);
            defer f.deinit(gpa);
            try f.addRetType(gpa, c.sty);
            const bb = try f.addBlock(gpa);
            const raw_a = try f.addBlockParam(gpa, bb, c.sty);
            const raw_b = try f.addBlockParam(gpa, bb, c.sty);
            const sh = try f.addIconst(gpa, bb, c.sty, shift_amt);
            const a_shl = try f.appendInst(gpa, bb, .shl, c.sty, .{ .bin = .{ .a = raw_a, .b = sh } });
            const a = try f.appendInst(gpa, bb, .shr_s, c.sty, .{ .bin = .{ .a = a_shl, .b = sh } });
            const b_shl = try f.appendInst(gpa, bb, .shl, c.sty, .{ .bin = .{ .a = raw_b, .b = sh } });
            const b = try f.appendInst(gpa, bb, .shr_s, c.sty, .{ .bin = .{ .a = b_shl, .b = sh } });
            const op: ir.Opcode = if (is_add) .add else .sub;
            const res = try f.appendInst(gpa, bb, op, c.sty, .{ .bin = .{ .a = a, .b = b } });
            const c_shl = try f.appendInst(gpa, bb, .shl, c.sty, .{ .bin = .{ .a = res, .b = sh } });
            const canon = try f.appendInst(gpa, bb, .shr_s, c.sty, .{ .bin = .{ .a = c_shl, .b = sh } });
            const ovf = try f.appendInst(gpa, bb, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = res, .b = canon } });
            const trap_bb = try f.addBlock(gpa);
            const ok_bb = try f.addBlock(gpa);
            _ = try f.addBrIf(gpa, bb, ovf, trap_bb, &.{}, ok_bb, &.{});
            _ = try f.appendInst(gpa, trap_bb, .trap, .void, .{ .none = {} });
            _ = try f.addRet(gpa, ok_bb, &.{res});
            try verify_mod.verify(gpa, &f);

            const pos5_dirty = (5 & odd_mask) | c.dirty_pos;
            const neg3_raw = @as(u64, @bitCast(@as(i64, -3))) & odd_mask;
            const neg3_dirty = neg3_raw | c.dirty_neg;
            const neg3_u = @as(u64, @bitCast(@as(i64, -3))) & container_mask;

            if (is_add) {
                // Boundary fit
                try testing.expect(eval_mod.EvalResult.eql(.{ .ok = max_u }, eval_mod.evalSsaFunc(&f, &.{ max_u, 0 })));
                try testing.expect(eval_mod.EvalResult.eql(.{ .ok = max_u }, eval_mod.evalSsaFunc(&f, &.{ max_u - 1, 1 })));
                try testing.expect(eval_mod.EvalResult.eql(.{ .ok = min_u }, eval_mod.evalSsaFunc(&f, &.{ min_u, 0 })));
                try testing.expect(eval_mod.EvalResult.eql(.{ .ok = min_u }, eval_mod.evalSsaFunc(&f, &.{ min_u + 1, neg1_u })));
                try testing.expect(eval_mod.EvalResult.eql(.{ .ok = 0 }, eval_mod.evalSsaFunc(&f, &.{ 0, 0 })));
                try testing.expect(eval_mod.EvalResult.eql(.{ .ok = neg1_u }, eval_mod.evalSsaFunc(&f, &.{ 0, neg1_u })));
                try testing.expect(eval_mod.EvalResult.eql(.{ .ok = neg1_u }, eval_mod.evalSsaFunc(&f, &.{ max_u, min_u })));
                // Dirty upper bits ignored (both positive and negative values)
                try testing.expect(eval_mod.EvalResult.eql(.{ .ok = 2 }, eval_mod.evalSsaFunc(&f, &.{ pos5_dirty, neg3_dirty })));
                try testing.expect(eval_mod.EvalResult.eql(.{ .ok = max_u }, eval_mod.evalSsaFunc(&f, &.{ (max_u & odd_mask) | c.dirty_pos, 0 | c.dirty_pos })));
                try testing.expect(eval_mod.EvalResult.eql(.{ .ok = min_u }, eval_mod.evalSsaFunc(&f, &.{ (min_u & odd_mask) | c.dirty_neg, 0 | c.dirty_pos })));
                // Positive overflow trap: MAX_INT + 1
                try testing.expect(eval_mod.evalSsaFunc(&f, &.{ max_u, 1 }) == .trapped);
                try testing.expect(eval_mod.evalSsaFunc(&f, &.{ (max_u & odd_mask) | c.dirty_pos, 1 | c.dirty_pos }) == .trapped);
                // Negative underflow trap: MIN_INT + (-1)
                try testing.expect(eval_mod.evalSsaFunc(&f, &.{ min_u, neg1_u }) == .trapped);
                try testing.expect(eval_mod.evalSsaFunc(&f, &.{ (min_u & odd_mask) | c.dirty_neg, (neg1_u & odd_mask) | c.dirty_neg }) == .trapped);
            } else {
                // Boundary fit
                try testing.expect(eval_mod.EvalResult.eql(.{ .ok = max_u }, eval_mod.evalSsaFunc(&f, &.{ max_u, 0 })));
                try testing.expect(eval_mod.EvalResult.eql(.{ .ok = max_u }, eval_mod.evalSsaFunc(&f, &.{ max_u - 1, neg1_u })));
                try testing.expect(eval_mod.EvalResult.eql(.{ .ok = min_u }, eval_mod.evalSsaFunc(&f, &.{ min_u, 0 })));
                try testing.expect(eval_mod.EvalResult.eql(.{ .ok = min_u }, eval_mod.evalSsaFunc(&f, &.{ min_u + 1, 1 })));
                try testing.expect(eval_mod.EvalResult.eql(.{ .ok = 0 }, eval_mod.evalSsaFunc(&f, &.{ 0, 0 })));
                try testing.expect(eval_mod.EvalResult.eql(.{ .ok = neg1_u }, eval_mod.evalSsaFunc(&f, &.{ neg1_u, 0 })));
                try testing.expect(eval_mod.EvalResult.eql(.{ .ok = neg1_u }, eval_mod.evalSsaFunc(&f, &.{ 0, 1 })));
                // Dirty upper bits ignored (both positive and negative values)
                try testing.expect(eval_mod.EvalResult.eql(.{ .ok = 8 }, eval_mod.evalSsaFunc(&f, &.{ pos5_dirty, neg3_dirty })));
                try testing.expect(eval_mod.EvalResult.eql(.{ .ok = neg3_u }, eval_mod.evalSsaFunc(&f, &.{ neg3_dirty, 0 | c.dirty_pos })));
                try testing.expect(eval_mod.EvalResult.eql(.{ .ok = max_u }, eval_mod.evalSsaFunc(&f, &.{ ((max_u - 1) & odd_mask) | c.dirty_pos, (neg1_u & odd_mask) | c.dirty_neg })));
                // Positive overflow trap: MAX_INT - (-1)
                try testing.expect(eval_mod.evalSsaFunc(&f, &.{ max_u, neg1_u }) == .trapped);
                try testing.expect(eval_mod.evalSsaFunc(&f, &.{ (max_u & odd_mask) | c.dirty_pos, (neg1_u & odd_mask) | c.dirty_neg }) == .trapped);
                // Negative underflow trap: MIN_INT - 1
                try testing.expect(eval_mod.evalSsaFunc(&f, &.{ min_u, 1 }) == .trapped);
                try testing.expect(eval_mod.evalSsaFunc(&f, &.{ (min_u & odd_mask) | c.dirty_neg, 1 | c.dirty_pos }) == .trapped);
            }

            var cfg = try Cfg.compute(gpa, &f);
            defer cfg.deinit(gpa);
            var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
            defer isel_res.deinit(gpa);
            var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
            defer alloc.deinit(gpa);
        }
    }
}

test "Phase 43 AArch64: HFA f64/f32 params" {
    const gpa = testing.allocator;
    const t64: ir.TargetConfig = .{ .ptr_bits = 64, .endian = .little };

    const Case = struct {
        name: []const u8,
        sty: ir.ScalarType,
        elem_bytes: u64,
        count: usize,
        expected_regs: []const mach.PhysReg,
        expected_offs: []const i32,
    };
    const cases = [_]Case{
        .{
            .name = "p43_hfa_2xf64",
            .sty = .f64,
            .elem_bytes = 8,
            .count = 2,
            .expected_regs = &.{ a64_target.fp.v0, a64_target.fp.v1 },
            .expected_offs = &.{ 0, 8 },
        },
        .{
            .name = "p43_hfa_3xf32",
            .sty = .f32,
            .elem_bytes = 4,
            .count = 3,
            .expected_regs = &.{ a64_target.fp.v0, a64_target.fp.v1, a64_target.fp.v2 },
            .expected_offs = &.{ 0, 4, 8 },
        },
    };

    for (cases) |c| {
        var f = Func.init(c.name, t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, c.sty);
        const bb0 = try f.addBlock(gpa);
        const slot_id = try f.addSlot(gpa, .{ .size = @intCast(c.elem_bytes * c.count), .alignment = @intCast(c.elem_bytes) });
        const slot = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = slot_id, .off = 0 } });
        const flags = ir.MemFlags.fromAlign(@intCast(c.elem_bytes));

        for (0..c.count) |i| {
            const p = try f.addBlockParam(gpa, bb0, c.sty);
            const off: i32 = @intCast(i * c.elem_bytes);
            _ = try f.appendInst(gpa, bb0, .store, .void, .{
                .store = .{ .ptr = slot, .val = p, .off = off, .flags = flags },
            });
        }
        const last_off: i32 = @intCast((c.count - 1) * c.elem_bytes);
        const out_v = try f.appendInst(gpa, bb0, .load, c.sty, .{
            .load = .{ .ptr = slot, .off = last_off, .flags = flags },
        });
        _ = try f.addRet(gpa, bb0, &.{out_v});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);

        // Verify entry_args assigns v0..v{count-1} (RegClass.fp, exact byte_size) and
        // stores each parameter to its exact HFA element offset.
        var saw_entry = false;
        var store_count: usize = 0;
        const entry_mb = isel_res.vfunc.blocks.items[0];
        for (entry_mb.insts.items) |vid| {
            const vi = isel_res.vfunc.insts.items[vid.index()];
            const op: a64_isel.A64Op = @fromBackingInt(@intCast(vi.arch_op));
            switch (op) {
                .entry_args => {
                    saw_entry = true;
                    const ops = isel_res.vfunc.instOperands(vid);
                    try testing.expectEqual(c.count, ops.len);
                    for (ops, 0..) |o, i| {
                        const vr = isel_res.vfunc.vregs.items[o.vreg.index()];
                        try testing.expectEqual(mach.RegClass.fp, vr.class);
                        try testing.expectEqual(@as(u8, @intCast(c.elem_bytes)), vr.byte_size);
                        try testing.expectEqual(mach.RegConstraint{ .fixed = c.expected_regs[i] }, o.constraint);
                        try testing.expectEqual(c.expected_regs[i], alloc.operand_regs[vi.operands.start + i]);
                    }
                },
                .store => {
                    try testing.expect(store_count < c.expected_offs.len);
                    const mo = isel_res.mem_ops.items[vi.payload];
                    try testing.expectEqual(c.sty, mo.ty);
                    try testing.expectEqual(c.expected_offs[store_count], mo.off);
                    store_count += 1;
                },
                else => {},
            }
        }
        try testing.expect(saw_entry);
        try testing.expectEqual(c.count, store_count);
    }
}

test "Phase 47 AArch64: AAPCS64 C.8 odd-ngrn GP-pair call site padding" {
    const gpa = testing.allocator;
    const t64: ir.TargetConfig = .{ .ptr_bits = 64, .endian = .little };
    const gp = a64_target.gp;

    // 1. `(u64, u128)`: ngrn=1 (`gp_left=7`) -> dummy zero `.i64` in `x1`, pair in `x2:x3`.
    {
        var f = Func.init("p47_call_odd_ngrn1", t64);
        defer f.deinit(gpa);
        f.abi_cc = .aapcs64;
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const a0 = try f.addBlockParam(gpa, bb0, .i64);
        const lo = try f.addBlockParam(gpa, bb0, .i64);
        const hi = try f.addBlockParam(gpa, bb0, .i64);
        const pad = try f.addIconst(gpa, bb0, .i64, 0);
        const sym_id = try f.addExternSym(gpa, "callee_u64_u128");
        const r = try f.addCall(gpa, bb0, .i64, .extern_sym, sym_id, 0, &.{ a0, pad, lo, hi });
        _ = try f.addRet(gpa, bb0, &.{r});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);

        const expected = [_]mach.PhysReg{ gp.x0, gp.x1, gp.x2, gp.x3 };
        var saw_call = false;
        for (isel_res.vfunc.blocks.items[0].insts.items) |vid| {
            const vi = isel_res.vfunc.insts.items[vid.index()];
            const op: a64_isel.A64Op = @fromBackingInt(@intCast(vi.arch_op));
            if (op == .call_direct) {
                saw_call = true;
                const ops = isel_res.vfunc.instOperands(vid);
                // 4 arg uses + 1 return def (x0).
                try testing.expectEqual(@as(usize, 5), ops.len);
                for (expected, 0..) |reg, i| {
                    try testing.expectEqual(mach.RegConstraint{ .fixed = reg }, ops[i].constraint);
                    try testing.expectEqual(reg, alloc.operand_regs[vi.operands.start + i]);
                }
                try testing.expectEqual(mach.RegConstraint{ .fixed = gp.x0 }, ops[4].constraint);
            }
        }
        try testing.expect(saw_call);
    }

    // 2. `(u64, u64, u64, u128)`: ngrn=3 (`gp_left=5`) -> dummy zero `.i64` in `x3`, pair in `x4:x5`.
    {
        var f = Func.init("p47_call_odd_ngrn3", t64);
        defer f.deinit(gpa);
        f.abi_cc = .aapcs64;
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const a0 = try f.addBlockParam(gpa, bb0, .i64);
        const a1 = try f.addBlockParam(gpa, bb0, .i64);
        const a2 = try f.addBlockParam(gpa, bb0, .i64);
        const lo = try f.addBlockParam(gpa, bb0, .i64);
        const hi = try f.addBlockParam(gpa, bb0, .i64);
        const pad = try f.addIconst(gpa, bb0, .i64, 0);
        const sym_id = try f.addExternSym(gpa, "callee_3u64_u128");
        const r = try f.addCall(gpa, bb0, .i64, .extern_sym, sym_id, 0, &.{ a0, a1, a2, pad, lo, hi });
        _ = try f.addRet(gpa, bb0, &.{r});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);

        const expected = [_]mach.PhysReg{ gp.x0, gp.x1, gp.x2, gp.x3, gp.x4, gp.x5 };
        var saw_call = false;
        for (isel_res.vfunc.blocks.items[0].insts.items) |vid| {
            const vi = isel_res.vfunc.insts.items[vid.index()];
            const op: a64_isel.A64Op = @fromBackingInt(@intCast(vi.arch_op));
            if (op == .call_direct) {
                saw_call = true;
                const ops = isel_res.vfunc.instOperands(vid);
                try testing.expectEqual(@as(usize, 7), ops.len);
                for (expected, 0..) |reg, i| {
                    try testing.expectEqual(mach.RegConstraint{ .fixed = reg }, ops[i].constraint);
                    try testing.expectEqual(reg, alloc.operand_regs[vi.operands.start + i]);
                }
            }
        }
        try testing.expect(saw_call);
    }

    // 3. 7 GP args + `u128`: ngrn=7 (`gp_left=1` -> rounded to `0`) -> `x0..x6` only,
    //    entire 16B pair stored at `call_arg_addr(0)` on stack (NO `x7` split!).
    {
        var f = Func.init("p47_call_odd_ngrn7_stack", t64);
        defer f.deinit(gpa);
        f.abi_cc = .aapcs64;
        f.call_stack_bytes = 16;
        f.call_stack_align = 16;
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        var gp_args: [7]ir.InstId = undefined;
        for (&gp_args) |*slot| {
            slot.* = try f.addBlockParam(gpa, bb0, .i64);
        }
        const lo = try f.addIconst(gpa, bb0, .i64, 0x1122_3344_5566_7788);
        const hi = try f.addIconst(gpa, bb0, .i64, 0x99aa_bbcc_ddee_ff00);
        const stack_dst = try f.appendInst(gpa, bb0, .call_arg_addr, .ptr, .{ .param_index = 0 });
        const flags = ir.MemFlags.fromAlign(16);
        _ = try f.appendInst(gpa, bb0, .store, .void, .{
            .store = .{ .ptr = stack_dst, .val = lo, .off = 0, .flags = flags },
        });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{
            .store = .{ .ptr = stack_dst, .val = hi, .off = 8, .flags = ir.MemFlags.fromAlign(8) },
        });
        const sym_id = try f.addExternSym(gpa, "callee_7u64_u128");
        const r = try f.addCall(gpa, bb0, .i64, .extern_sym, sym_id, 0, &gp_args);
        _ = try f.addRet(gpa, bb0, &.{r});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);

        const expected = [_]mach.PhysReg{ gp.x0, gp.x1, gp.x2, gp.x3, gp.x4, gp.x5, gp.x6 };
        var saw_call = false;
        for (isel_res.vfunc.blocks.items[0].insts.items) |vid| {
            const vi = isel_res.vfunc.insts.items[vid.index()];
            const op: a64_isel.A64Op = @fromBackingInt(@intCast(vi.arch_op));
            if (op == .call_direct) {
                saw_call = true;
                const ops = isel_res.vfunc.instOperands(vid);
                // 7 GP arg uses (x0..x6) + 1 return def (x0); x7 must NOT be used.
                try testing.expectEqual(@as(usize, 8), ops.len);
                for (expected, 0..) |reg, i| {
                    try testing.expectEqual(mach.RegConstraint{ .fixed = reg }, ops[i].constraint);
                    try testing.expectEqual(reg, alloc.operand_regs[vi.operands.start + i]);
                }
            }
        }
        try testing.expect(saw_call);
    }

    // 4. `(u64, PairStruct16B)`: 16B-aligned struct packed from memory at odd ngrn=1
    //    must pad `x1` with dummy zero `.i64` so its halves land in `x2:x3` (not `x1:x2`).
    {
        var f = Func.init("p47_call_pair_struct_odd_ngrn1", t64);
        defer f.deinit(gpa);
        f.abi_cc = .aapcs64;
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const a0 = try f.addBlockParam(gpa, bb0, .i64);
        const struct_ptr = try f.addBlockParam(gpa, bb0, .ptr);
        const flags16 = ir.MemFlags.fromAlign(16);
        const flags8 = ir.MemFlags.fromAlign(8);
        const p_lo = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = struct_ptr, .off = 0, .flags = flags16 } });
        const p_hi = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = struct_ptr, .off = 8, .flags = flags8 } });
        const pad = try f.addIconst(gpa, bb0, .i64, 0);
        const sym_id = try f.addExternSym(gpa, "callee_u64_pair16");
        const r = try f.addCall(gpa, bb0, .i64, .extern_sym, sym_id, 0, &.{ a0, pad, p_lo, p_hi });
        _ = try f.addRet(gpa, bb0, &.{r});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);

        const expected = [_]mach.PhysReg{ gp.x0, gp.x1, gp.x2, gp.x3 };
        var saw_call = false;
        for (isel_res.vfunc.blocks.items[0].insts.items) |vid| {
            const vi = isel_res.vfunc.insts.items[vid.index()];
            const op: a64_isel.A64Op = @fromBackingInt(@intCast(vi.arch_op));
            if (op == .call_direct) {
                saw_call = true;
                const ops = isel_res.vfunc.instOperands(vid);
                try testing.expectEqual(@as(usize, 5), ops.len);
                for (expected, 0..) |reg, i| {
                    try testing.expectEqual(mach.RegConstraint{ .fixed = reg }, ops[i].constraint);
                    try testing.expectEqual(reg, alloc.operand_regs[vi.operands.start + i]);
                }
            }
        }
        try testing.expect(saw_call);
    }
}

test "p48: signed i1 canonicalization/widening and non-exhaustive tag_name safety trap" {
    const gpa = testing.allocator;
    const t64: ir.TargetConfig = .{ .ptr_bits = 64, .endian = .little };

    // 1. Signed `i1` lives sign-extended (0x00 / 0xff) in `.i8`; `canonOddIfNeeded` emits
    //    `(x << 7) >>s 7`, and widening to `.i64` emits `sext .i8 -> .i64`.
    {
        var f = Func.init("p48_signed_i1_sext", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const raw = try f.addBlockParam(gpa, bb0, .i8);
        const sh = try f.addIconst(gpa, bb0, .i8, 7);
        const shl_v = try f.appendInst(gpa, bb0, .shl, .i8, .{ .bin = .{ .a = raw, .b = sh } });
        const canon = try f.appendInst(gpa, bb0, .shr_s, .i8, .{ .bin = .{ .a = shl_v, .b = sh } });
        const wide = try f.appendInst(gpa, bb0, .sext, .i64, .{ .un = .{ .a = canon } });
        _ = try f.addRet(gpa, bb0, &.{wide});

        try verify_mod.verify(gpa, &f);

        // Even LSB -> 0; odd LSB (including dirty upper bits) -> -1 (0xffffffffffffffff).
        try testing.expectEqual(@as(u64, 0), evalSsaFunc(&f, &.{0x00}).ok);
        try testing.expectEqual(@as(u64, 0), evalSsaFunc(&f, &.{0xfe}).ok);
        try testing.expectEqual(@as(u64, 0), evalSsaFunc(&f, &.{0xaa}).ok);
        try testing.expectEqual(@as(u64, std.math.maxInt(u64)), evalSsaFunc(&f, &.{0x01}).ok);
        try testing.expectEqual(@as(u64, std.math.maxInt(u64)), evalSsaFunc(&f, &.{0xff}).ok);
        try testing.expectEqual(@as(u64, std.math.maxInt(u64)), evalSsaFunc(&f, &.{0x55}).ok);

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
    }

    // 2. Non-exhaustive `@tagName` in safe mode checks every named tag value (including
    //    `names[0]`) and branches to `.trap` when none match; matches return the selected name len.
    {
        var f = Func.init("p48_tag_name_nonexhaustive_safe", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const tag = try f.addBlockParam(gpa, bb0, .i8);

        // Mirror `lower_air.zig` `.tag_name` for `enum(u8) { alpha = 2, beta = 7, _ }` in safe mode.
        const len_alpha = try f.addIconst(gpa, bb0, .i64, 5);
        const len_beta = try f.addIconst(gpa, bb0, .i64, 4);
        const c2 = try f.addIconst(gpa, bb0, .i8, 2);
        const c7 = try f.addIconst(gpa, bb0, .i8, 7);

        const eq0 = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = tag, .b = c2 } });
        const eq1 = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = tag, .b = c7 } });
        const acc_len = try f.appendInst(gpa, bb0, .select, .i64, .{
            .select = .{ .cond = eq1, .t = len_beta, .f = len_alpha },
        });
        const matched = try f.appendInst(gpa, bb0, .bit_or, .i1, .{ .bin = .{ .a = eq0, .b = eq1 } });

        const ok_bb = try f.addBlock(gpa);
        const trap_bb = try f.addBlock(gpa);
        _ = try f.addBrIf(gpa, bb0, matched, ok_bb, &.{}, trap_bb, &.{});
        _ = try f.appendInst(gpa, trap_bb, .trap, .void, .{ .none = {} });
        _ = try f.addRet(gpa, ok_bb, &.{acc_len});

        try verify_mod.verify(gpa, &f);

        try testing.expectEqual(@as(u64, 5), evalSsaFunc(&f, &.{2}).ok);
        try testing.expectEqual(@as(u64, 4), evalSsaFunc(&f, &.{7}).ok);
        try testing.expect(evalSsaFunc(&f, &.{0}) == .trapped);
        try testing.expect(evalSsaFunc(&f, &.{3}) == .trapped);
        try testing.expect(evalSsaFunc(&f, &.{255}) == .trapped);

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
    }

    // 3. `@bitCast` between signed `i1` (`.i8`) and `u1`/`bool` (`.i1`):
    //    - `i1 -> u1/bool`: `.trunc .i1` masks bit 0 (`0xff` -> `0x01`, `0xfe` -> `0x00`).
    //    - `u1/bool -> i1`: `.zext .i8` + `(x << 7) >>s 7` (`0x01` -> `0xff`, `0x00` -> `0x00`).
    {
        var f = Func.init("p48_bitcast_i1_to_u1", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i1);
        const bb0 = try f.addBlock(gpa);
        const raw = try f.addBlockParam(gpa, bb0, .i8);
        const res = try f.appendInst(gpa, bb0, .trunc, .i1, .{ .un = .{ .a = raw } });
        _ = try f.addRet(gpa, bb0, &.{res});

        try verify_mod.verify(gpa, &f);
        try testing.expectEqual(@as(u64, 0), evalSsaFunc(&f, &.{0x00}).ok);
        try testing.expectEqual(@as(u64, 0), evalSsaFunc(&f, &.{0xfe}).ok);
        try testing.expectEqual(@as(u64, 1), evalSsaFunc(&f, &.{0x01}).ok);
        try testing.expectEqual(@as(u64, 1), evalSsaFunc(&f, &.{0xff}).ok);

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
    }
    {
        var f = Func.init("p48_bitcast_u1_to_i1", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i8);
        const bb0 = try f.addBlock(gpa);
        const raw = try f.addBlockParam(gpa, bb0, .i1);
        const ext = try f.appendInst(gpa, bb0, .zext, .i8, .{ .un = .{ .a = raw } });
        const sh = try f.addIconst(gpa, bb0, .i8, 7);
        const shl_v = try f.appendInst(gpa, bb0, .shl, .i8, .{ .bin = .{ .a = ext, .b = sh } });
        const res = try f.appendInst(gpa, bb0, .shr_s, .i8, .{ .bin = .{ .a = shl_v, .b = sh } });
        _ = try f.addRet(gpa, bb0, &.{res});

        try verify_mod.verify(gpa, &f);
        try testing.expectEqual(@as(u64, 0x00), evalSsaFunc(&f, &.{0}).ok);
        try testing.expectEqual(@as(u64, 0xff), evalSsaFunc(&f, &.{1}).ok);

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
    }

    // 4. Signed `i1` `.min` / `.max` canonicalize dirty upper bits before `.icmp` + `.select`,
    //    so raw `0x01` (representing `-1`) vs `0x00` yields `@min(-1, 0) == -1 (0xff)` and
    //    `@max(-1, 0) == 0 (0x00)`.
    inline for (.{ ir.ICmpCond.slt, ir.ICmpCond.sgt }) |cond| {
        const name = if (cond == .slt) "p48_i1_min" else "p48_i1_max";
        var f = Func.init(name, t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i8);
        const bb0 = try f.addBlock(gpa);
        const a = try f.addBlockParam(gpa, bb0, .i8);
        const b = try f.addBlockParam(gpa, bb0, .i8);
        const sh = try f.addIconst(gpa, bb0, .i8, 7);
        const a_shl = try f.appendInst(gpa, bb0, .shl, .i8, .{ .bin = .{ .a = a, .b = sh } });
        const ca = try f.appendInst(gpa, bb0, .shr_s, .i8, .{ .bin = .{ .a = a_shl, .b = sh } });
        const b_shl = try f.appendInst(gpa, bb0, .shl, .i8, .{ .bin = .{ .a = b, .b = sh } });
        const cb = try f.appendInst(gpa, bb0, .shr_s, .i8, .{ .bin = .{ .a = b_shl, .b = sh } });
        const cmp = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = cond, .a = ca, .b = cb } });
        const sel = try f.appendInst(gpa, bb0, .select, .i8, .{ .select = .{ .cond = cmp, .t = ca, .f = cb } });
        _ = try f.addRet(gpa, bb0, &.{sel});

        try verify_mod.verify(gpa, &f);
        if (cond == .slt) {
            try testing.expectEqual(@as(u64, 0xff), evalSsaFunc(&f, &.{ 0x01, 0x00 }).ok);
            try testing.expectEqual(@as(u64, 0xff), evalSsaFunc(&f, &.{ 0x00, 0x55 }).ok);
            try testing.expectEqual(@as(u64, 0x00), evalSsaFunc(&f, &.{ 0xfe, 0x00 }).ok);
        } else {
            try testing.expectEqual(@as(u64, 0x00), evalSsaFunc(&f, &.{ 0x01, 0x00 }).ok);
            try testing.expectEqual(@as(u64, 0x00), evalSsaFunc(&f, &.{ 0x00, 0x55 }).ok);
            try testing.expectEqual(@as(u64, 0xff), evalSsaFunc(&f, &.{ 0x01, 0xff }).ok);
        }
    }
}

test "Phase 49 AArch64: bit_reverse (i1/i8/i16/i32/i64 and odd widths)" {
    const gpa = testing.allocator;
    const t64: ir.TargetConfig = .{ .ptr_bits = 64, .endian = .little };

    // 1. Exact bit-reversal across all native integer scalar types in SSA eval + AArch64 isel/regalloc.
    const Case = struct {
        sty: ir.ScalarType,
        input: u64,
        expected: u64,
    };
    const cases = [_]Case{
        .{ .sty = .i1, .input = 0, .expected = 0 },
        .{ .sty = .i1, .input = 1, .expected = 1 },
        .{ .sty = .i8, .input = 0b1011_0001, .expected = 0b1000_1101 },
        .{ .sty = .i16, .input = 0x1234, .expected = @bitReverse(@as(u16, 0x1234)) },
        .{ .sty = .i32, .input = 0xdead_beef, .expected = @bitReverse(@as(u32, 0xdead_beef)) },
        .{ .sty = .i64, .input = 0x0123_4567_89ab_cdef, .expected = @bitReverse(@as(u64, 0x0123_4567_89ab_cdef)) },
    };
    for (cases) |c| {
        var f = Func.init("p49_bit_reverse", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, c.sty);
        const bb0 = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, c.sty);
        const r = try f.appendInst(gpa, bb0, .bit_reverse, c.sty, .{ .un = .{ .a = x } });
        _ = try f.addRet(gpa, bb0, &.{r});

        try verify_mod.verify(gpa, &f);
        try testing.expectEqual(c.expected, evalSsaFunc(&f, &.{c.input}).ok);

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
    }

    // 2. Odd unsigned width (`u12` in `.i16`): `bit_reverse(.i16, x) >>u 4`.
    {
        var f = Func.init("p49_bit_reverse_u12", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i16);
        const bb0 = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, .i16);
        const rev = try f.appendInst(gpa, bb0, .bit_reverse, .i16, .{ .un = .{ .a = x } });
        const sh = try f.addIconst(gpa, bb0, .i16, 4);
        const res = try f.appendInst(gpa, bb0, .shr_u, .i16, .{ .bin = .{ .a = rev, .b = sh } });
        _ = try f.addRet(gpa, bb0, &.{res});

        try verify_mod.verify(gpa, &f);
        try testing.expectEqual(@as(u64, @bitReverse(@as(u12, 0xabc))), evalSsaFunc(&f, &.{0xabc}).ok);
        try testing.expectEqual(@as(u64, @bitReverse(@as(u12, 0x001))), evalSsaFunc(&f, &.{0x001}).ok);
    }

    // 3. Odd signed width (`i12` in `.i16`): `bit_reverse(.i16, x) >>s 4` sign-extends new bit 11.
    {
        var f = Func.init("p49_bit_reverse_i12", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i16);
        const bb0 = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, .i16);
        const rev = try f.appendInst(gpa, bb0, .bit_reverse, .i16, .{ .un = .{ .a = x } });
        const sh = try f.addIconst(gpa, bb0, .i16, 4);
        const res = try f.appendInst(gpa, bb0, .shr_s, .i16, .{ .bin = .{ .a = rev, .b = sh } });
        _ = try f.addRet(gpa, bb0, &.{res});

        try verify_mod.verify(gpa, &f);
        // Input 0x001 (bit 0 = 1) reverses to bit 11 = 1 -> negative (-2048 = 0xf800 in i16).
        try testing.expectEqual(@as(u64, 0xf800), evalSsaFunc(&f, &.{0x001}).ok);
        // Input 0x002 (bit 1 = 1, bit 0 = 0) reverses to bit 10 = 1 -> positive (+1024 = 0x0400).
        try testing.expectEqual(@as(u64, 0x0400), evalSsaFunc(&f, &.{0x002}).ok);
    }
}

test "Phase 49 AArch64: f16 and f128 HFA params and bool atomic_rmw lowering" {
    const gpa = testing.allocator;
    const t64: ir.TargetConfig = .{ .ptr_bits = 64, .endian = .little };

    // 1. 1-element `f16` HFA param (`struct { f16 }`) arrives in `v0` as `.v128`,
    //    unpacks via `vextract(.i16, 0)` into a 2-byte stack slot, and forwards via `vsplat(.i16)`.
    {
        var f = Func.init("p49_hfa_1xf16", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i16);
        const bb0 = try f.addBlock(gpa);
        const vp = try f.addBlockParam(gpa, bb0, .v128);
        const bits = try f.appendInst(gpa, bb0, .vextract, .i16, .{ .vextract = .{ .a = vp, .elem = .i16, .lane = 0 } });
        const slot_id = try f.addSlot(gpa, .{ .size = 2, .alignment = 2 });
        const slot = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = slot_id, .off = 0 } });
        const flags = ir.MemFlags.fromAlign(2);
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = slot, .val = bits, .off = 0, .flags = flags } });
        const reloaded = try f.appendInst(gpa, bb0, .load, .i16, .{ .load = .{ .ptr = slot, .off = 0, .flags = flags } });
        const packed_v = try f.appendInst(gpa, bb0, .vsplat, .v128, .{ .vsplat = .{ .a = reloaded, .elem = .i16 } });
        const call_res = try f.addCall(gpa, bb0, .i16, .nav, 1, 0, &.{packed_v});
        _ = try f.addRet(gpa, bb0, &.{call_res});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
    }

    // 2. 1-element `f128` HFA param (`struct { f128 }`) arrives in `v0` as `.v128`,
    //    stores 16B to a stack slot, reloads `.v128`, and forwards to a callee in `v0`.
    {
        var f = Func.init("p49_hfa_1xf128", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .v128);
        const bb0 = try f.addBlock(gpa);
        const vp = try f.addBlockParam(gpa, bb0, .v128);
        const slot_id = try f.addSlot(gpa, .{ .size = 16, .alignment = 16 });
        const slot = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = slot_id, .off = 0 } });
        const flags = ir.MemFlags.fromAlign(16);
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = slot, .val = vp, .off = 0, .flags = flags } });
        const reloaded = try f.appendInst(gpa, bb0, .load, .v128, .{ .load = .{ .ptr = slot, .off = 0, .flags = flags } });
        const call_res = try f.addCall(gpa, bb0, .v128, .nav, 2, 0, &.{reloaded});
        _ = try f.addRet(gpa, bb0, &.{call_res});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
    }

    // 3. `bool` (`.i1`) atomic_rmw lowered via `zext(.i8)` -> `atomic_rmw(.i8)` -> `trunc(.i1)`.
    inline for (.{ ir.AtomicRmwOp.xchg, ir.AtomicRmwOp.bit_and, ir.AtomicRmwOp.bit_or, ir.AtomicRmwOp.bit_xor }) |op| {
        var f = Func.init("p49_bool_atomic_rmw", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i1);
        const bb0 = try f.addBlock(gpa);
        const ptr = try f.addBlockParam(gpa, bb0, .ptr);
        const bval = try f.addBlockParam(gpa, bb0, .i1);
        const val8 = try f.appendInst(gpa, bb0, .zext, .i8, .{ .un = .{ .a = bval } });
        var flags = ir.MemFlags.fromAlign(1);
        flags.is_atomic = true;
        const old8 = try f.appendInst(gpa, bb0, .atomic_rmw, .i8, .{
            .atomic_rmw = .{ .op = op, .flags = flags, .ptr = ptr, .val = val8 },
        });
        const old1 = try f.appendInst(gpa, bb0, .trunc, .i1, .{ .un = .{ .a = old8 } });
        _ = try f.addRet(gpa, bb0, &.{old1});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
    }
}

test "Phase 50: aarch64 slice split, 128-bit div/mod libcalls, f64/f32 fp_pair return, and int_from_float_safe bounds check" {
    const gpa = testing.allocator;
    const t64: ir.TargetConfig = .{ .ptr_bits = 64, .endian = .little };

    // 1. AArch64 slice split across `x7` (ptr) + stack `[sp + 0]` (len) on callee & caller.
    {
        var f = Func.init("p50_slice_split", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        var gps: [8]ir.InstId = undefined;
        for (0..8) |i| {
            gps[i] = try f.addBlockParam(gpa, bb0, if (i == 7) .ptr else .i64);
        }
        const len_addr = try f.appendInst(gpa, bb0, .arg_addr, .ptr, .{ .param_index = 0 });
        const len_val = try f.appendInst(gpa, bb0, .load, .i64, .{
            .load = .{ .ptr = len_addr, .off = 0, .flags = ir.MemFlags.fromAlign(8) },
        });
        const out_len_addr = try f.appendInst(gpa, bb0, .call_arg_addr, .ptr, .{ .param_index = 0 });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{
            .store = .{ .ptr = out_len_addr, .val = len_val, .off = 0, .flags = ir.MemFlags.fromAlign(8) },
        });
        const cres = try f.addCall(gpa, bb0, .i64, .nav, 1, 0, &gps);
        _ = try f.addRet(gpa, bb0, &.{cres});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
    }

    // 2. Non-constant 128-bit div/rem libcalls (`__divti3`, `__udivti3`, `__modti3`, `__umodti3`).
    inline for (.{ "__divti3", "__udivti3", "__modti3", "__umodti3" }) |sym_name| {
        var f = Func.init("p50_i128_divmod", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const a_lo = try f.addBlockParam(gpa, bb0, .i64);
        const a_hi = try f.addBlockParam(gpa, bb0, .i64);
        const b_lo = try f.addBlockParam(gpa, bb0, .i64);
        const b_hi = try f.addBlockParam(gpa, bb0, .i64);
        const sym_id = try f.addExternSym(gpa, sym_name);
        const r0 = try f.addCall(gpa, bb0, .i64, .extern_sym, sym_id, 0, &.{ a_lo, a_hi, b_lo, b_hi });
        const r1 = try f.appendInst(gpa, bb0, .call_ret2, .i64, .{ .un = .{ .a = r0 } });
        _ = try f.addRet(gpa, bb0, &.{ r0, r1 });

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
    }

    // 3. 2-element `f32`/`f64` HFA pair return (`Modf(f32)`, `Modf(f64)`) in `v0, v1`.
    inline for (.{ ir.ScalarType.f32, ir.ScalarType.f64 }) |fty| {
        var f = Func.init("p50_fp_pair_ret", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, fty);
        try f.addRetType(gpa, fty);
        const bb0 = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, fty);
        const r0 = try f.addCall(gpa, bb0, fty, .nav, 2, 0, &.{x});
        const r1 = try f.appendInst(gpa, bb0, .call_ret2, fty, .{ .un = .{ .a = r0 } });
        _ = try f.addRet(gpa, bb0, &.{ r0, r1 });

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
    }

    // 4. `int_from_float_safe` exact range check (`x >= -2^63 && x < 2^63`) + trap branch.
    {
        var f = Func.init("p50_i2f_safe", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const ok_bb = try f.addBlock(gpa);
        const trap_bb = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, .f64);
        const lo_c = try f.addFconst(gpa, bb0, .f64, @bitCast(@as(f64, -9223372036854775808.0)));
        const hi_c = try f.addFconst(gpa, bb0, .f64, @bitCast(@as(f64, 9223372036854775808.0)));
        const lo_ok = try f.appendInst(gpa, bb0, .fcmp, .i1, .{ .fcmp = .{ .cond = .oge, .a = x, .b = lo_c } });
        const hi_ok = try f.appendInst(gpa, bb0, .fcmp, .i1, .{ .fcmp = .{ .cond = .olt, .a = x, .b = hi_c } });
        const ok = try f.appendInst(gpa, bb0, .bit_and, .i1, .{ .bin = .{ .a = lo_ok, .b = hi_ok } });
        _ = try f.addBrIf(gpa, bb0, ok, ok_bb, &.{}, trap_bb, &.{});
        _ = try f.appendInst(gpa, trap_bb, .trap, .void, .{ .none = {} });
        const iv = try f.appendInst(gpa, ok_bb, .float_to_int_s, .i64, .{ .un = .{ .a = x } });
        _ = try f.addRet(gpa, ok_bb, &.{iv});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
    }

    // 5. Sub-128-bit pair (`i96`/`u96` sext/zext and `i127`/`u127` shl+shr_s / bit_and)
    //    canonicalizes `a.hi`/`b.hi` via `canonPairHi` semantics before `__*divti3`/`__*modti3`.
    inline for (.{
        .{ .sym = "__divti3", .bits = @as(u16, 96), .signed = true },
        .{ .sym = "__udivti3", .bits = @as(u16, 96), .signed = false },
        .{ .sym = "__modti3", .bits = @as(u16, 127), .signed = true },
        .{ .sym = "__umodti3", .bits = @as(u16, 127), .signed = false },
    }) |tc| {
        var f = Func.init("p50_sub128_canon_divmod", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const a_lo = try f.addBlockParam(gpa, bb0, .i64);
        const raw_a_hi = try f.addBlockParam(gpa, bb0, .i64);
        const b_lo = try f.addBlockParam(gpa, bb0, .i64);
        const raw_b_hi = try f.addBlockParam(gpa, bb0, .i64);

        const a_hi = if (tc.bits == 96) blk: {
            const h32 = try f.appendInst(gpa, bb0, .trunc, .i32, .{ .un = .{ .a = raw_a_hi } });
            break :blk try f.appendInst(gpa, bb0, if (tc.signed) .sext else .zext, .i64, .{ .un = .{ .a = h32 } });
        } else if (!tc.signed) blk: {
            const mask_c = try f.addIconst(gpa, bb0, .i64, (@as(u64, 1) << (tc.bits - 64)) - 1);
            break :blk try f.appendInst(gpa, bb0, .bit_and, .i64, .{ .bin = .{ .a = raw_a_hi, .b = mask_c } });
        } else blk: {
            const sh_c = try f.addIconst(gpa, bb0, .i64, 128 - tc.bits);
            const shl_v = try f.appendInst(gpa, bb0, .shl, .i64, .{ .bin = .{ .a = raw_a_hi, .b = sh_c } });
            break :blk try f.appendInst(gpa, bb0, .shr_s, .i64, .{ .bin = .{ .a = shl_v, .b = sh_c } });
        };
        const b_hi = if (tc.bits == 96) blk: {
            const h32 = try f.appendInst(gpa, bb0, .trunc, .i32, .{ .un = .{ .a = raw_b_hi } });
            break :blk try f.appendInst(gpa, bb0, if (tc.signed) .sext else .zext, .i64, .{ .un = .{ .a = h32 } });
        } else if (!tc.signed) blk: {
            const mask_c = try f.addIconst(gpa, bb0, .i64, (@as(u64, 1) << (tc.bits - 64)) - 1);
            break :blk try f.appendInst(gpa, bb0, .bit_and, .i64, .{ .bin = .{ .a = raw_b_hi, .b = mask_c } });
        } else blk: {
            const sh_c = try f.addIconst(gpa, bb0, .i64, 128 - tc.bits);
            const shl_v = try f.appendInst(gpa, bb0, .shl, .i64, .{ .bin = .{ .a = raw_b_hi, .b = sh_c } });
            break :blk try f.appendInst(gpa, bb0, .shr_s, .i64, .{ .bin = .{ .a = shl_v, .b = sh_c } });
        };
        const sym_id = try f.addExternSym(gpa, tc.sym);
        const r0 = try f.addCall(gpa, bb0, .i64, .extern_sym, sym_id, 0, &.{ a_lo, a_hi, b_lo, b_hi });
        const r1 = try f.appendInst(gpa, bb0, .call_ret2, .i64, .{ .un = .{ .a = r0 } });
        _ = try f.addRet(gpa, bb0, &.{ r0, r1 });

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
    }
}

test "Phase 51: aarch64 clz/ctz on i1 and odd-unsigned div_ceil/div_floor/mod" {
    const gpa = testing.allocator;
    const t64: ir.TargetConfig = .{ .ptr_bits = 64, .endian = .little };

    // Verify clz and ctz on .i1 pass verify/eval/isel/regalloc for both 0 and 1.
    inline for (.{ ir.Opcode.clz, ir.Opcode.ctz }) |op| {
        var f = Func.init("i1_bitcnt", t64);
        defer f.deinit(gpa);
        try f.ret_types.append(gpa, .i1);
        const bb0 = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, .i1);
        const r = try f.appendInst(gpa, bb0, op, .i1, .{ .un = .{ .a = x } });
        _ = try f.addRet(gpa, bb0, &.{r});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);

        try testing.expectEqual(@as(u64, 1), eval_mod.evalSsaFunc(&f, &.{0}).ok);
        try testing.expectEqual(@as(u64, 0), eval_mod.evalSsaFunc(&f, &.{1}).ok);
    }

    // Verify odd-unsigned (20-bit masked inside i32) div_ceil / div_floor / mod.
    {
        var f = Func.init("u20_div_ceil", t64);
        defer f.deinit(gpa);
        try f.ret_types.append(gpa, .i32);
        const bb0 = try f.addBlock(gpa);
        const raw_a = try f.addBlockParam(gpa, bb0, .i32);
        const raw_b = try f.addBlockParam(gpa, bb0, .i32);
        const mask = try f.addIconst(gpa, bb0, .i32, (@as(u64, 1) << 20) - 1);
        const a = try f.appendInst(gpa, bb0, .bit_and, .i32, .{ .bin = .{ .a = raw_a, .b = mask } });
        const b = try f.appendInst(gpa, bb0, .bit_and, .i32, .{ .bin = .{ .a = raw_b, .b = mask } });
        const q = try f.emitScalarDivMod(gpa, bb0, .i32, false, .ceil, a, b);
        _ = try f.addRet(gpa, bb0, &.{q});
        try verify_mod.verify(gpa, &f);
        // High garbage bits above bit 19 must not affect result: 17 / 8 ceil = 3, 0 / 8 ceil = 0.
        try testing.expectEqual(@as(u64, 3), eval_mod.evalSsaFunc(&f, &.{ 0xfff0_0011, 0xfff0_0008 }).ok);
        try testing.expectEqual(@as(u64, 0), eval_mod.evalSsaFunc(&f, &.{ 0xfff0_0000, 0xfff0_0008 }).ok);
        try testing.expectEqual(@as(u64, 1), eval_mod.evalSsaFunc(&f, &.{ 0xfff0_0008, 0xfff0_0008 }).ok);
    }

    // Verify tag_name_large safety bounds check width: 64-bit tag on 32-bit ptr target
    // must trap on `base + (1 << 32)` instead of truncating to 0 and passing `0 < names.len`.
    {
        const t32: ir.TargetConfig = .{ .ptr_bits = 32, .endian = .little };
        var f = Func.init("tag_name_u64_on_ptr32", t32);
        defer f.deinit(gpa);
        try f.ret_types.append(gpa, .i32);
        const bb0 = try f.addBlock(gpa);
        const ok_bb = try f.addBlock(gpa);
        const trap_bb = try f.addBlock(gpa);
        const val = try f.addBlockParam(gpa, bb0, .i64);
        const count_c = try f.addIconst(gpa, bb0, .i64, 100);
        const in_range = try f.appendInst(gpa, bb0, .icmp, .i1, .{
            .icmp = .{ .cond = .ult, .a = val, .b = count_c },
        });
        _ = try f.addBrIf(gpa, bb0, in_range, ok_bb, &.{}, trap_bb, &.{});
        _ = try f.appendInst(gpa, trap_bb, .trap, .void, .{ .none = {} });
        const idx = try f.appendInst(gpa, ok_bb, .trunc, .i32, .{ .un = .{ .a = val } });
        _ = try f.addRet(gpa, ok_bb, &.{idx});
        try verify_mod.verify(gpa, &f);
        try testing.expectEqual(@as(u64, 5), eval_mod.evalSsaFunc(&f, &.{5}).ok);
        try testing.expect(eval_mod.evalSsaFunc(&f, &.{@as(u64, 1) << 32}).eql(.trapped));
    }
}

test "Phase 52: aarch64 f16/f80/f128 float mod and 65..128-bit int/float conversions" {
    const gpa = testing.allocator;
    const t64: ir.TargetConfig = .{ .ptr_bits = 64, .endian = .little };

    // 1. f32 mod (used by f16/f32 mod lowering): fmodf + ordered sign fixup.
    {
        var f = Func.init("p52_f32_mod", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .f32);
        const bb0 = try f.addBlock(gpa);
        const a_f32 = try f.addBlockParam(gpa, bb0, .f32);
        const b_f32 = try f.addBlockParam(gpa, bb0, .f32);
        const sym_id = try f.addExternSym(gpa, "fmodf");
        const rem = try f.addCall(gpa, bb0, .f32, .extern_sym, sym_id, 0, &.{ a_f32, b_f32 });
        const zero = try f.addFconst(gpa, bb0, .f32, 0);
        const rem_lt = try f.appendInst(gpa, bb0, .fcmp, .i1, .{ .fcmp = .{ .cond = .olt, .a = rem, .b = zero } });
        const rem_gt = try f.appendInst(gpa, bb0, .fcmp, .i1, .{ .fcmp = .{ .cond = .ogt, .a = rem, .b = zero } });
        const b_lt = try f.appendInst(gpa, bb0, .fcmp, .i1, .{ .fcmp = .{ .cond = .olt, .a = b_f32, .b = zero } });
        const b_gt = try f.appendInst(gpa, bb0, .fcmp, .i1, .{ .fcmp = .{ .cond = .ogt, .a = b_f32, .b = zero } });
        const adj1 = try f.appendInst(gpa, bb0, .bit_and, .i1, .{ .bin = .{ .a = rem_lt, .b = b_gt } });
        const adj2 = try f.appendInst(gpa, bb0, .bit_and, .i1, .{ .bin = .{ .a = rem_gt, .b = b_lt } });
        const adj = try f.appendInst(gpa, bb0, .bit_or, .i1, .{ .bin = .{ .a = adj1, .b = adj2 } });
        const rem_plus_b = try f.appendInst(gpa, bb0, .fadd, .f32, .{ .bin = .{ .a = rem, .b = b_f32 } });
        const res_f32 = try f.appendInst(gpa, bb0, .select, .f32, .{ .select = .{ .cond = adj, .t = rem_plus_b, .f = rem } });
        _ = try f.addRet(gpa, bb0, &.{res_f32});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
    }

    // 2. f80 / f128 mod sign-fixup predicate: exact truth table on zero, NaN, signs,
    //    and unmasked upper garbage bits in f80 hi limb.
    inline for (.{ true, false }) |is_f80| {
        var f = Func.init(if (is_f80) "p52_f80_mod_adj" else "p52_f128_mod_adj", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i1);
        const bb0 = try f.addBlock(gpa);
        const r_lo = try f.addBlockParam(gpa, bb0, .i64);
        const r_hi = try f.addBlockParam(gpa, bb0, .i64);
        const b_lo = try f.addBlockParam(gpa, bb0, .i64);
        const b_hi = try f.addBlockParam(gpa, bb0, .i64);

        const zero = try f.addIconst(gpa, bb0, .i64, 0);
        const exp_inf = try f.addIconst(gpa, bb0, .i64, 0x7FFF);
        const one = try f.addIconst(gpa, bb0, .i1, 1);

        const helper = struct {
            fn classify(
                func: *Func,
                a: std.mem.Allocator,
                bb: ir.BlockId,
                is_f80_arg: bool,
                lo: ir.InstId,
                hi: ir.InstId,
                zero_: ir.InstId,
                exp_inf_: ir.InstId,
            ) !struct { active: ir.InstId, sign: ir.InstId } {
                if (is_f80_arg) {
                    const es_mask = try func.addIconst(a, bb, .i64, 0xFFFF);
                    const frac_mask = try func.addIconst(a, bb, .i64, 0x7FFF_FFFF_FFFF_FFFF);
                    const sh_sign = try func.addIconst(a, bb, .i64, 15);
                    const es = try func.appendInst(a, bb, .bit_and, .i64, .{ .bin = .{ .a = hi, .b = es_mask } });
                    const exp = try func.appendInst(a, bb, .bit_and, .i64, .{ .bin = .{ .a = es, .b = exp_inf_ } });
                    const frac = try func.appendInst(a, bb, .bit_and, .i64, .{ .bin = .{ .a = lo, .b = frac_mask } });
                    const sbit = try func.appendInst(a, bb, .shr_u, .i64, .{ .bin = .{ .a = es, .b = sh_sign } });
                    const sign = try func.appendInst(a, bb, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = sbit, .b = zero_ } });
                    const is_exp_inf = try func.appendInst(a, bb, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = exp, .b = exp_inf_ } });
                    const has_frac = try func.appendInst(a, bb, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = frac, .b = zero_ } });
                    const is_nan = try func.appendInst(a, bb, .bit_and, .i1, .{ .bin = .{ .a = is_exp_inf, .b = has_frac } });
                    const exp_or_mant = try func.appendInst(a, bb, .bit_or, .i64, .{ .bin = .{ .a = exp, .b = lo } });
                    const is_zero = try func.appendInst(a, bb, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = exp_or_mant, .b = zero_ } });
                    const inactive = try func.appendInst(a, bb, .bit_or, .i1, .{ .bin = .{ .a = is_nan, .b = is_zero } });
                    const active = try func.appendInst(a, bb, .bit_xor, .i1, .{ .bin = .{ .a = inactive, .b = try func.addIconst(a, bb, .i1, 1) } });
                    return .{ .active = active, .sign = sign };
                }
                const abs_mask = try func.addIconst(a, bb, .i64, 0x7FFF_FFFF_FFFF_FFFF);
                const mant_mask = try func.addIconst(a, bb, .i64, 0x0000_FFFF_FFFF_FFFF);
                const sh_sign = try func.addIconst(a, bb, .i64, 63);
                const sh_exp = try func.addIconst(a, bb, .i64, 48);
                const abs_hi = try func.appendInst(a, bb, .bit_and, .i64, .{ .bin = .{ .a = hi, .b = abs_mask } });
                const exp = try func.appendInst(a, bb, .shr_u, .i64, .{ .bin = .{ .a = abs_hi, .b = sh_exp } });
                const mant_hi = try func.appendInst(a, bb, .bit_and, .i64, .{ .bin = .{ .a = hi, .b = mant_mask } });
                const mant_or = try func.appendInst(a, bb, .bit_or, .i64, .{ .bin = .{ .a = mant_hi, .b = lo } });
                const sbit = try func.appendInst(a, bb, .shr_u, .i64, .{ .bin = .{ .a = hi, .b = sh_sign } });
                const sign = try func.appendInst(a, bb, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = sbit, .b = zero_ } });
                const is_exp_inf = try func.appendInst(a, bb, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = exp, .b = exp_inf_ } });
                const has_mant = try func.appendInst(a, bb, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = mant_or, .b = zero_ } });
                const is_nan = try func.appendInst(a, bb, .bit_and, .i1, .{ .bin = .{ .a = is_exp_inf, .b = has_mant } });
                const abs_or = try func.appendInst(a, bb, .bit_or, .i64, .{ .bin = .{ .a = abs_hi, .b = lo } });
                const is_zero = try func.appendInst(a, bb, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = abs_or, .b = zero_ } });
                const inactive = try func.appendInst(a, bb, .bit_or, .i1, .{ .bin = .{ .a = is_nan, .b = is_zero } });
                const active = try func.appendInst(a, bb, .bit_xor, .i1, .{ .bin = .{ .a = inactive, .b = try func.addIconst(a, bb, .i1, 1) } });
                return .{ .active = active, .sign = sign };
            }
        }.classify;

        const dr = try helper(&f, gpa, bb0, is_f80, r_lo, r_hi, zero, exp_inf);
        const db = try helper(&f, gpa, bb0, is_f80, b_lo, b_hi, zero, exp_inf);
        const both_active = try f.appendInst(gpa, bb0, .bit_and, .i1, .{ .bin = .{ .a = dr.active, .b = db.active } });
        const opp_sign = try f.appendInst(gpa, bb0, .bit_xor, .i1, .{ .bin = .{ .a = dr.sign, .b = db.sign } });
        const adj = try f.appendInst(gpa, bb0, .bit_and, .i1, .{ .bin = .{ .a = both_active, .b = opp_sign } });
        _ = one;
        _ = try f.addRet(gpa, bb0, &.{adj});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);

        const pos_one: [2]u64 = if (is_f80) .{ 0x8000_0000_0000_0000, 0x3FFF } else .{ 0, 0x3FFF_0000_0000_0000 };
        const neg_one: [2]u64 = if (is_f80) .{ 0x8000_0000_0000_0000, 0xBFFF } else .{ 0, 0xBFFF_0000_0000_0000 };
        const pos_zero: [2]u64 = .{ 0, 0 };
        const neg_zero: [2]u64 = if (is_f80) .{ 0, 0x8000 } else .{ 0, 0x8000_0000_0000_0000 };
        const qnan: [2]u64 = if (is_f80) .{ 0xC000_0000_0000_0000, 0x7FFF } else .{ 0, 0x7FFF_8000_0000_0000 };
        const pos_one_dirty: [2]u64 = if (is_f80) .{ pos_one[0], 0xDEAD_BEEF_0000_3FFF } else pos_one;

        // Same signs -> 0; opposite signs -> 1; zero or NaN -> 0.
        try testing.expectEqual(@as(u64, 0), eval_mod.evalSsaFunc(&f, &.{ pos_one[0], pos_one[1], pos_one[0], pos_one[1] }).ok);
        try testing.expectEqual(@as(u64, 0), eval_mod.evalSsaFunc(&f, &.{ neg_one[0], neg_one[1], neg_one[0], neg_one[1] }).ok);
        try testing.expectEqual(@as(u64, 1), eval_mod.evalSsaFunc(&f, &.{ pos_one[0], pos_one[1], neg_one[0], neg_one[1] }).ok);
        try testing.expectEqual(@as(u64, 1), eval_mod.evalSsaFunc(&f, &.{ neg_one[0], neg_one[1], pos_one[0], pos_one[1] }).ok);
        try testing.expectEqual(@as(u64, 0), eval_mod.evalSsaFunc(&f, &.{ pos_zero[0], pos_zero[1], neg_one[0], neg_one[1] }).ok);
        try testing.expectEqual(@as(u64, 0), eval_mod.evalSsaFunc(&f, &.{ neg_zero[0], neg_zero[1], pos_one[0], pos_one[1] }).ok);
        try testing.expectEqual(@as(u64, 0), eval_mod.evalSsaFunc(&f, &.{ neg_one[0], neg_one[1], pos_zero[0], pos_zero[1] }).ok);
        try testing.expectEqual(@as(u64, 0), eval_mod.evalSsaFunc(&f, &.{ qnan[0], qnan[1], neg_one[0], neg_one[1] }).ok);
        try testing.expectEqual(@as(u64, 0), eval_mod.evalSsaFunc(&f, &.{ neg_one[0], neg_one[1], qnan[0], qnan[1] }).ok);
        // Dirty upper bits on f80 hi limb must not flip sign or trigger NaN.
        try testing.expectEqual(@as(u64, 1), eval_mod.evalSsaFunc(&f, &.{ pos_one_dirty[0], pos_one_dirty[1], neg_one[0], neg_one[1] }).ok);
    }

    // 3. 65..128-bit float_from_int and int_from_float libcall shapes with canonPairHi on i96/u96.
    inline for (.{
        .{ .sym = "__floattihf", .ret_v128 = true, .signed = true },
        .{ .sym = "__floatuntihf", .ret_v128 = true, .signed = false },
        .{ .sym = "__floattitf", .ret_v128 = false, .signed = true },
        .{ .sym = "__floatuntixf", .ret_v128 = false, .signed = false },
    }) |tc| {
        var f = Func.init("p52_f2i_sub128", t64);
        defer f.deinit(gpa);
        if (tc.ret_v128) {
            try f.addRetType(gpa, .i16);
        } else {
            try f.addRetType(gpa, .i64);
            try f.addRetType(gpa, .i64);
        }
        const bb0 = try f.addBlock(gpa);
        const lo = try f.addBlockParam(gpa, bb0, .i64);
        const raw_hi = try f.addBlockParam(gpa, bb0, .i64);
        const h32 = try f.appendInst(gpa, bb0, .trunc, .i32, .{ .un = .{ .a = raw_hi } });
        const hi = try f.appendInst(gpa, bb0, if (tc.signed) .sext else .zext, .i64, .{ .un = .{ .a = h32 } });
        const sym_id = try f.addExternSym(gpa, tc.sym);
        if (tc.ret_v128) {
            const vr = try f.addCall(gpa, bb0, .v128, .extern_sym, sym_id, 0, &.{ lo, hi });
            const h = try f.appendInst(gpa, bb0, .vextract, .i16, .{ .vextract = .{ .a = vr, .elem = .i16, .lane = 0 } });
            _ = try f.addRet(gpa, bb0, &.{h});
        } else {
            const r0 = try f.addCall(gpa, bb0, .i64, .extern_sym, sym_id, 0, &.{ lo, hi });
            const r1 = try f.appendInst(gpa, bb0, .call_ret2, .i64, .{ .un = .{ .a = r0 } });
            _ = try f.addRet(gpa, bb0, &.{ r0, r1 });
        }

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
    }

    inline for (.{
        .{ .sym = "__fixsfti", .arg_ty = ir.ScalarType.f32, .signed = true },
        .{ .sym = "__fixunssfti", .arg_ty = ir.ScalarType.f32, .signed = false },
        .{ .sym = "__fixdfti", .arg_ty = ir.ScalarType.f64, .signed = true },
        .{ .sym = "__fixunsdfti", .arg_ty = ir.ScalarType.f64, .signed = false },
    }) |tc| {
        var f = Func.init("p52_i2f_sub128", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, tc.arg_ty);
        const sym_id = try f.addExternSym(gpa, tc.sym);
        const r0 = try f.addCall(gpa, bb0, .i64, .extern_sym, sym_id, 0, &.{x});
        const r1 = try f.appendInst(gpa, bb0, .call_ret2, .i64, .{ .un = .{ .a = r0 } });
        const h32 = try f.appendInst(gpa, bb0, .trunc, .i32, .{ .un = .{ .a = r1 } });
        const hi = try f.appendInst(gpa, bb0, if (tc.signed) .sext else .zext, .i64, .{ .un = .{ .a = h32 } });
        _ = try f.addRet(gpa, bb0, &.{ r0, hi });

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
    }
}

test "Phase 53: aarch64 f16 fp_pair return, odd-width int_from_float, and i128 AAPCS64 call_cc" {
    const gpa = testing.allocator;
    const t64: ir.TargetConfig = .{ .ptr_bits = 64, .endian = .little };

    // 1. 2-element `f16` HFA pair return (`Complex(f16)` / `Modf(f16)`) in `v0, v1`
    //    packed as `.v128` via `vsplat(.i16)` and unpacked via `vextract(.i16, 0)`.
    {
        var f = Func.init("p53_f16_fp_pair_ret", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .v128);
        try f.addRetType(gpa, .v128);
        const bb0 = try f.addBlock(gpa);
        const h0 = try f.addBlockParam(gpa, bb0, .i16);
        const h1 = try f.addBlockParam(gpa, bb0, .i16);
        const v0 = try f.appendInst(gpa, bb0, .vsplat, .v128, .{ .vsplat = .{ .a = h0, .elem = .i16 } });
        const v1 = try f.appendInst(gpa, bb0, .vsplat, .v128, .{ .vsplat = .{ .a = h1, .elem = .i16 } });
        const r0 = try f.addCall(gpa, bb0, .v128, .nav, 1, 0, &.{ v0, v1 });
        const r1 = try f.appendInst(gpa, bb0, .call_ret2, .v128, .{ .un = .{ .a = r0 } });
        const o0 = try f.appendInst(gpa, bb0, .vextract, .i16, .{ .vextract = .{ .a = r0, .elem = .i16, .lane = 0 } });
        const o1 = try f.appendInst(gpa, bb0, .vextract, .i16, .{ .vextract = .{ .a = r1, .elem = .i16, .lane = 0 } });
        const p0 = try f.appendInst(gpa, bb0, .vsplat, .v128, .{ .vsplat = .{ .a = o0, .elem = .i16 } });
        const p1 = try f.appendInst(gpa, bb0, .vsplat, .v128, .{ .vsplat = .{ .a = o1, .elem = .i16 } });
        _ = try f.addRet(gpa, bb0, &.{ p0, p1 });

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
    }

    // 2. Odd-width `float_to_int_{s,u}` (e.g. `u11`/`i12`/`u24`/`i25`/`u53`/`i54`) canonicalized
    //    via shift/mask into container `.i16`/`.i32`/`.i64`.
    inline for (.{
        .{ .src = ir.ScalarType.f32, .dst = ir.ScalarType.i16, .signed = false, .bits = @as(u64, 11) },
        .{ .src = ir.ScalarType.f32, .dst = ir.ScalarType.i16, .signed = true, .bits = @as(u64, 12) },
        .{ .src = ir.ScalarType.f32, .dst = ir.ScalarType.i32, .signed = false, .bits = @as(u64, 24) },
        .{ .src = ir.ScalarType.f32, .dst = ir.ScalarType.i32, .signed = true, .bits = @as(u64, 25) },
        .{ .src = ir.ScalarType.f64, .dst = ir.ScalarType.i64, .signed = false, .bits = @as(u64, 53) },
        .{ .src = ir.ScalarType.f64, .dst = ir.ScalarType.i64, .signed = true, .bits = @as(u64, 54) },
    }) |tc| {
        var f = Func.init("p53_i2f_odd", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, tc.dst);
        const bb0 = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, tc.src);
        const raw = try f.appendInst(gpa, bb0, if (tc.signed) .float_to_int_s else .float_to_int_u, tc.dst, .{ .un = .{ .a = x } });
        const out = if (tc.signed) blk: {
            const sh: u64 = tc.dst.bitSize(t64) - tc.bits;
            const shc = try f.addIconst(gpa, bb0, tc.dst, sh);
            const l = try f.appendInst(gpa, bb0, .shl, tc.dst, .{ .bin = .{ .a = raw, .b = shc } });
            break :blk try f.appendInst(gpa, bb0, .shr_s, tc.dst, .{ .bin = .{ .a = l, .b = shc } });
        } else blk: {
            const mask: u64 = (@as(u64, 1) << @intCast(tc.bits)) - 1;
            const mc = try f.addIconst(gpa, bb0, tc.dst, mask);
            break :blk try f.appendInst(gpa, bb0, .bit_and, tc.dst, .{ .bin = .{ .a = raw, .b = mc } });
        };
        _ = try f.addRet(gpa, bb0, &.{out});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
    }

    // 3. `compiler_rt.int.__divmodti4` style AAPCS64 C call passing/returning `i128` pairs.
    {
        var f = Func.init("p53_divmodti4", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const a_lo = try f.addBlockParam(gpa, bb0, .i64);
        const a_hi = try f.addBlockParam(gpa, bb0, .i64);
        const b_lo = try f.addBlockParam(gpa, bb0, .i64);
        const b_hi = try f.addBlockParam(gpa, bb0, .i64);
        const r0 = try f.addCall(gpa, bb0, .i64, .nav, 2, 0, &.{ a_lo, a_hi, b_lo, b_hi });
        const r1 = try f.appendInst(gpa, bb0, .call_ret2, .i64, .{ .un = .{ .a = r0 } });
        _ = try f.addRet(gpa, bb0, &.{ r0, r1 });

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
    }
}

test "Phase 54: aarch64 odd_signed_arith, soft-float f80/f128 min/max, wide vec elem, and log libcalls" {
    const gpa = testing.allocator;
    const t64: ir.TargetConfig = .{ .ptr_bits = 64, .endian = .little };

    // 1. Odd-width signed wrapping add/sub/mul canonicalized via `(x << sh) >>s sh`.
    inline for (.{
        .{ .sty = ir.ScalarType.i8, .bits = @as(u64, 3), .op = ir.Opcode.add, .a = @as(u64, 3), .b = @as(u64, 1), .want = @as(u64, @as(u8, @bitCast(@as(i8, -4)))) },
        .{ .sty = ir.ScalarType.i8, .bits = @as(u64, 3), .op = ir.Opcode.sub, .a = @as(u64, @as(u8, @bitCast(@as(i8, -4)))), .b = @as(u64, 1), .want = @as(u64, 3) },
        .{ .sty = ir.ScalarType.i8, .bits = @as(u64, 3), .op = ir.Opcode.mul, .a = @as(u64, @as(u8, @bitCast(@as(i8, -3)))), .b = @as(u64, 2), .want = @as(u64, 2) },
        .{ .sty = ir.ScalarType.i8, .bits = @as(u64, 7), .op = ir.Opcode.add, .a = @as(u64, 63), .b = @as(u64, 1), .want = @as(u64, @as(u8, @bitCast(@as(i8, -64)))) },
        .{ .sty = ir.ScalarType.i8, .bits = @as(u64, 7), .op = ir.Opcode.sub, .a = @as(u64, @as(u8, @bitCast(@as(i8, -64)))), .b = @as(u64, 1), .want = @as(u64, 63) },
        .{ .sty = ir.ScalarType.i16, .bits = @as(u64, 12), .op = ir.Opcode.add, .a = @as(u64, 2047), .b = @as(u64, 1), .want = @as(u64, @as(u16, @bitCast(@as(i16, -2048)))) },
        .{ .sty = ir.ScalarType.i32, .bits = @as(u64, 25), .op = ir.Opcode.add, .a = @as(u64, 0x00FF_FFFF), .b = @as(u64, 1), .want = @as(u64, @as(u32, @bitCast(@as(i32, -16_777_216)))) },
        .{ .sty = ir.ScalarType.i64, .bits = @as(u64, 54), .op = ir.Opcode.add, .a = (@as(u64, 1) << 53) - 1, .b = @as(u64, 1), .want = @as(u64, @bitCast(-(@as(i64, 1) << 53))) },
    }) |tc| {
        var f = Func.init("p54_odd_signed_arith", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, tc.sty);
        const bb0 = try f.addBlock(gpa);
        const a = try f.addBlockParam(gpa, bb0, tc.sty);
        const b = try f.addBlockParam(gpa, bb0, tc.sty);
        const raw = try f.appendInst(gpa, bb0, tc.op, tc.sty, .{ .bin = .{ .a = a, .b = b } });
        const sh: u64 = tc.sty.bitSize(t64) - tc.bits;
        const shc = try f.addIconst(gpa, bb0, tc.sty, sh);
        const l = try f.appendInst(gpa, bb0, .shl, tc.sty, .{ .bin = .{ .a = raw, .b = shc } });
        const canon = try f.appendInst(gpa, bb0, .shr_s, tc.sty, .{ .bin = .{ .a = l, .b = shc } });
        _ = try f.addRet(gpa, bb0, &.{canon});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);

        const got = eval_mod.evalSsaFunc(&f, &.{ tc.a, tc.b }).ok;
        try testing.expectEqual(tc.want, got);
    }

    // 2. Soft-float `f80`/`f128` `@min`/`@max` predicate truth table (NaN, ±0.0, dirty f80 hi).
    inline for (.{ true, false }) |is_f80| {
        inline for (.{ true, false }) |is_min| {
            var f = Func.init("p54_soft_minmax_pick", t64);
            defer f.deinit(gpa);
            try f.addRetType(gpa, .i1);
            const bb0 = try f.addBlock(gpa);
            const a_lo = try f.addBlockParam(gpa, bb0, .i64);
            const a_hi = try f.addBlockParam(gpa, bb0, .i64);
            const b_lo = try f.addBlockParam(gpa, bb0, .i64);
            const b_hi = try f.addBlockParam(gpa, bb0, .i64);

            const zero = try f.addIconst(gpa, bb0, .i64, 0);
            const exp_inf = try f.addIconst(gpa, bb0, .i64, 0x7FFF);
            const one = try f.addIconst(gpa, bb0, .i1, 1);

            const helper = struct {
                fn decomp(
                    func: *Func,
                    al: std.mem.Allocator,
                    bb: ir.BlockId,
                    is_f80_arg: bool,
                    lo: ir.InstId,
                    hi: ir.InstId,
                    zero_: ir.InstId,
                    exp_inf_: ir.InstId,
                ) !struct { mag_hi: ir.InstId, sign: ir.InstId, is_nan: ir.InstId, is_zero: ir.InstId } {
                    if (is_f80_arg) {
                        const es_mask = try func.addIconst(al, bb, .i64, 0xFFFF);
                        const frac_mask = try func.addIconst(al, bb, .i64, 0x7FFF_FFFF_FFFF_FFFF);
                        const sh_sign = try func.addIconst(al, bb, .i64, 15);
                        const es = try func.appendInst(al, bb, .bit_and, .i64, .{ .bin = .{ .a = hi, .b = es_mask } });
                        const sbit = try func.appendInst(al, bb, .shr_u, .i64, .{ .bin = .{ .a = es, .b = sh_sign } });
                        const sign = try func.appendInst(al, bb, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = sbit, .b = zero_ } });
                        const exp = try func.appendInst(al, bb, .bit_and, .i64, .{ .bin = .{ .a = es, .b = exp_inf_ } });
                        const frac = try func.appendInst(al, bb, .bit_and, .i64, .{ .bin = .{ .a = lo, .b = frac_mask } });
                        const is_exp_inf = try func.appendInst(al, bb, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = exp, .b = exp_inf_ } });
                        const has_frac = try func.appendInst(al, bb, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = frac, .b = zero_ } });
                        const is_nan = try func.appendInst(al, bb, .bit_and, .i1, .{ .bin = .{ .a = is_exp_inf, .b = has_frac } });
                        const exp_or_mant = try func.appendInst(al, bb, .bit_or, .i64, .{ .bin = .{ .a = exp, .b = lo } });
                        const is_zero = try func.appendInst(al, bb, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = exp_or_mant, .b = zero_ } });
                        return .{ .mag_hi = exp, .sign = sign, .is_nan = is_nan, .is_zero = is_zero };
                    }
                    const abs_mask = try func.addIconst(al, bb, .i64, 0x7FFF_FFFF_FFFF_FFFF);
                    const mant_mask = try func.addIconst(al, bb, .i64, 0x0000_FFFF_FFFF_FFFF);
                    const sh_sign = try func.addIconst(al, bb, .i64, 63);
                    const sh_exp = try func.addIconst(al, bb, .i64, 48);
                    const sbit = try func.appendInst(al, bb, .shr_u, .i64, .{ .bin = .{ .a = hi, .b = sh_sign } });
                    const sign = try func.appendInst(al, bb, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = sbit, .b = zero_ } });
                    const abs_hi = try func.appendInst(al, bb, .bit_and, .i64, .{ .bin = .{ .a = hi, .b = abs_mask } });
                    const exp = try func.appendInst(al, bb, .shr_u, .i64, .{ .bin = .{ .a = abs_hi, .b = sh_exp } });
                    const mant_hi = try func.appendInst(al, bb, .bit_and, .i64, .{ .bin = .{ .a = abs_hi, .b = mant_mask } });
                    const mant_any = try func.appendInst(al, bb, .bit_or, .i64, .{ .bin = .{ .a = mant_hi, .b = lo } });
                    const is_exp_inf = try func.appendInst(al, bb, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = exp, .b = exp_inf_ } });
                    const has_mant = try func.appendInst(al, bb, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = mant_any, .b = zero_ } });
                    const is_nan = try func.appendInst(al, bb, .bit_and, .i1, .{ .bin = .{ .a = is_exp_inf, .b = has_mant } });
                    const abs_or = try func.appendInst(al, bb, .bit_or, .i64, .{ .bin = .{ .a = abs_hi, .b = lo } });
                    const is_zero = try func.appendInst(al, bb, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = abs_or, .b = zero_ } });
                    return .{ .mag_hi = abs_hi, .sign = sign, .is_nan = is_nan, .is_zero = is_zero };
                }
            }.decomp;

            const da = try helper(&f, gpa, bb0, is_f80, a_lo, a_hi, zero, exp_inf);
            const db = try helper(&f, gpa, bb0, is_f80, b_lo, b_hi, zero, exp_inf);
            const hi_eq = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = da.mag_hi, .b = db.mag_hi } });
            const hi_lt = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = da.mag_hi, .b = db.mag_hi } });
            const lo_lt = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = a_lo, .b = b_lo } });
            const mag_lt = try f.appendInst(gpa, bb0, .select, .i1, .{ .select = .{ .cond = hi_eq, .t = lo_lt, .f = hi_lt } });
            const hi_gt = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ugt, .a = da.mag_hi, .b = db.mag_hi } });
            const lo_gt = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ugt, .a = a_lo, .b = b_lo } });
            const mag_gt = try f.appendInst(gpa, bb0, .select, .i1, .{ .select = .{ .cond = hi_eq, .t = lo_gt, .f = hi_gt } });

            const either_nan = try f.appendInst(gpa, bb0, .bit_or, .i1, .{ .bin = .{ .a = da.is_nan, .b = db.is_nan } });
            const no_nan = try f.appendInst(gpa, bb0, .bit_xor, .i1, .{ .bin = .{ .a = either_nan, .b = one } });
            const both_zero = try f.appendInst(gpa, bb0, .bit_and, .i1, .{ .bin = .{ .a = da.is_zero, .b = db.is_zero } });
            const diff_sign = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = da.sign, .b = db.sign } });
            const not_both_zero = try f.appendInst(gpa, bb0, .bit_xor, .i1, .{ .bin = .{ .a = both_zero, .b = one } });
            const ordered = try f.appendInst(gpa, bb0, .bit_and, .i1, .{ .bin = .{ .a = no_nan, .b = not_both_zero } });
            const first_sign = if (is_min) da.sign else db.sign;
            const first_lt = if (is_min) mag_lt else mag_gt;
            const first_gt = if (is_min) mag_gt else mag_lt;
            const same_sign_lt = try f.appendInst(gpa, bb0, .select, .i1, .{ .select = .{ .cond = first_sign, .t = first_gt, .f = first_lt } });
            const raw_ord = try f.appendInst(gpa, bb0, .select, .i1, .{ .select = .{ .cond = diff_sign, .t = first_sign, .f = same_sign_lt } });
            const ord_pick = try f.appendInst(gpa, bb0, .bit_and, .i1, .{ .bin = .{ .a = ordered, .b = raw_ord } });
            const zero_pick_a = if (is_min) da.sign else db.sign;
            const ord_or_zero = try f.appendInst(gpa, bb0, .select, .i1, .{ .select = .{ .cond = both_zero, .t = zero_pick_a, .f = ord_pick } });
            const a_not_nan = try f.appendInst(gpa, bb0, .bit_xor, .i1, .{ .bin = .{ .a = da.is_nan, .b = one } });
            const b_nan_or_ord = try f.appendInst(gpa, bb0, .bit_or, .i1, .{ .bin = .{ .a = db.is_nan, .b = ord_or_zero } });
            const pick_a = try f.appendInst(gpa, bb0, .bit_and, .i1, .{ .bin = .{ .a = a_not_nan, .b = b_nan_or_ord } });
            _ = try f.addRet(gpa, bb0, &.{pick_a});

            try verify_mod.verify(gpa, &f);
            var cfg = try Cfg.compute(gpa, &f);
            defer cfg.deinit(gpa);
            var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
            defer isel_res.deinit(gpa);
            var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
            defer alloc.deinit(gpa);

            const pos_one: [2]u64 = if (is_f80) .{ 0x8000_0000_0000_0000, 0x3FFF } else .{ 0, 0x3FFF_0000_0000_0000 };
            const neg_one: [2]u64 = if (is_f80) .{ 0x8000_0000_0000_0000, 0xBFFF } else .{ 0, 0xBFFF_0000_0000_0000 };
            const pos_zero: [2]u64 = .{ 0, 0 };
            const neg_zero: [2]u64 = if (is_f80) .{ 0, 0x8000 } else .{ 0, 0x8000_0000_0000_0000 };
            const qnan: [2]u64 = if (is_f80) .{ 0xC000_0000_0000_0000, 0x7FFF } else .{ 0, 0x7FFF_8000_0000_0000 };
            const neg_one_dirty: [2]u64 = if (is_f80) .{ neg_one[0], 0xDEAD_BEEF_0000_BFFF } else neg_one;

            // Ordered comparison
            try testing.expectEqual(@as(u64, if (is_min) 1 else 0), eval_mod.evalSsaFunc(&f, &.{ neg_one[0], neg_one[1], pos_one[0], pos_one[1] }).ok);
            try testing.expectEqual(@as(u64, if (is_min) 0 else 1), eval_mod.evalSsaFunc(&f, &.{ pos_one[0], pos_one[1], neg_one[0], neg_one[1] }).ok);
            // NaN returns the non-NaN operand
            try testing.expectEqual(@as(u64, 0), eval_mod.evalSsaFunc(&f, &.{ qnan[0], qnan[1], pos_one[0], pos_one[1] }).ok);
            try testing.expectEqual(@as(u64, 1), eval_mod.evalSsaFunc(&f, &.{ pos_one[0], pos_one[1], qnan[0], qnan[1] }).ok);
            try testing.expectEqual(@as(u64, 0), eval_mod.evalSsaFunc(&f, &.{ qnan[0], qnan[1], qnan[0], qnan[1] }).ok);
            // Signed zeros: @min picks -0.0, @max picks +0.0
            try testing.expectEqual(@as(u64, if (is_min) 1 else 0), eval_mod.evalSsaFunc(&f, &.{ neg_zero[0], neg_zero[1], pos_zero[0], pos_zero[1] }).ok);
            try testing.expectEqual(@as(u64, if (is_min) 0 else 1), eval_mod.evalSsaFunc(&f, &.{ pos_zero[0], pos_zero[1], neg_zero[0], neg_zero[1] }).ok);
            // Dirty upper bits on f80 hi limb must not flip sign or trigger NaN
            try testing.expectEqual(@as(u64, if (is_min) 1 else 0), eval_mod.evalSsaFunc(&f, &.{ neg_one_dirty[0], neg_one_dirty[1], pos_one[0], pos_one[1] }).ok);
        }
    }

    // 3. Wide integer vector element load (`@Vector(6, u64)` stack slot + scaled index + load).
    {
        var f = Func.init("p54_wide_vec_elem_load", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const idx = try f.addBlockParam(gpa, bb0, .i64);
        const slot = try f.addSlot(gpa, .{ .size = 48, .alignment = 8 });
        const base_ptr = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = slot, .off = 0 } });
        inline for (0..6) |i| {
            const v = try f.addIconst(gpa, bb0, .i64, (@as(u64, i) + 1) * 0x101);
            _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = base_ptr, .val = v, .off = @intCast(i * 8), .flags = .{ .align_log2 = 3 } } });
        }
        const scale = try f.addIconst(gpa, bb0, .i64, 8);
        const scaled = try f.appendInst(gpa, bb0, .mul, .i64, .{ .bin = .{ .a = idx, .b = scale } });
        const elem_ptr = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = base_ptr, .b = scaled } });
        const loaded = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = elem_ptr, .off = 0, .flags = .{ .align_log2 = 3 } } });
        _ = try f.addRet(gpa, bb0, &.{loaded});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);

        for (0..6) |i| {
            try testing.expectEqual((@as(u64, i) + 1) * 0x101, eval_mod.evalSsaFunc(&f, &.{@as(u64, i)}).ok);
        }
    }

    // 4. AArch64 `logf` / `log` extern libcalls.
    inline for (.{
        .{ .sty = ir.ScalarType.f32, .sym = "logf" },
        .{ .sty = ir.ScalarType.f64, .sym = "log" },
    }) |tc| {
        var f = Func.init("p54_log_libcall", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, tc.sty);
        const bb0 = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, tc.sty);
        const sym_id = try f.addExternSym(gpa, tc.sym);
        const res = try f.addCall(gpa, bb0, tc.sty, .extern_sym, sym_id, 0, &.{x});
        _ = try f.addRet(gpa, bb0, &.{res});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
    }
}

test "phase 55: odd signed ovf, sqrt f16/f80/f128, log2/exp libcalls, v128 abi" {
    const gpa = testing.allocator;
    const t64: ir.TargetConfig = .{ .ptr_bits = 64, .endian = .little };

    // 1. Odd-width signed add/sub with overflow (`i7` in `.i8`).
    {
        var f = Func.init("p55_odd_signed_add_ovf_i7", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const raw_a = try f.addBlockParam(gpa, bb0, .i8);
        const raw_b = try f.addBlockParam(gpa, bb0, .i8);
        const sh = try f.addIconst(gpa, bb0, .i8, 1);
        const am = try f.appendInst(gpa, bb0, .shr_s, .i8, .{ .bin = .{ .a = try f.appendInst(gpa, bb0, .shl, .i8, .{ .bin = .{ .a = raw_a, .b = sh } }), .b = sh } });
        const bm = try f.appendInst(gpa, bb0, .shr_s, .i8, .{ .bin = .{ .a = try f.appendInst(gpa, bb0, .shl, .i8, .{ .bin = .{ .a = raw_b, .b = sh } }), .b = sh } });
        const s = try f.appendInst(gpa, bb0, .add, .i8, .{ .bin = .{ .a = am, .b = bm } });
        const r = try f.appendInst(gpa, bb0, .shr_s, .i8, .{ .bin = .{ .a = try f.appendInst(gpa, bb0, .shl, .i8, .{ .bin = .{ .a = s, .b = sh } }), .b = sh } });
        const ovf = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = s, .b = r } });
        const r64 = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = r } });
        const ovf64 = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = ovf } });
        const sh8 = try f.addIconst(gpa, bb0, .i64, 8);
        const packed_res = try f.appendInst(gpa, bb0, .bit_or, .i64, .{ .bin = .{ .a = r64, .b = try f.appendInst(gpa, bb0, .shl, .i64, .{ .bin = .{ .a = ovf64, .b = sh8 } }) } });
        _ = try f.addRet(gpa, bb0, &.{packed_res});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);

        const cases = [_]struct { a: i8, b: i8, res: i8, ovf: u64 }{
            .{ .a = 63, .b = 0, .res = 63, .ovf = 0 },
            .{ .a = 63, .b = 1, .res = -64, .ovf = 1 },
            .{ .a = -64, .b = -1, .res = 63, .ovf = 1 },
            .{ .a = -64, .b = -64, .res = 0, .ovf = 1 },
            .{ .a = -10, .b = 15, .res = 5, .ovf = 0 },
            .{ .a = @bitCast(@as(u8, 0x80 | 63)), .b = 1, .res = -64, .ovf = 1 },
        };
        for (cases) |tc| {
            const got = eval_mod.evalSsaFunc(&f, &.{ @as(u8, @bitCast(tc.a)), @as(u8, @bitCast(tc.b)) }).ok;
            const exp = @as(u64, @as(u8, @bitCast(tc.res))) | (tc.ovf << 8);
            try testing.expectEqual(exp, got);
        }
    }

    // 2. Odd-width signed mul with overflow (`i40` in `.i64` using `mul_hi_s`).
    {
        var f = Func.init("p55_odd_signed_mul_ovf_i40", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const raw_a = try f.addBlockParam(gpa, bb0, .i64);
        const raw_b = try f.addBlockParam(gpa, bb0, .i64);
        const sh = try f.addIconst(gpa, bb0, .i64, 24);
        const am = try f.appendInst(gpa, bb0, .shr_s, .i64, .{ .bin = .{ .a = try f.appendInst(gpa, bb0, .shl, .i64, .{ .bin = .{ .a = raw_a, .b = sh } }), .b = sh } });
        const bm = try f.appendInst(gpa, bb0, .shr_s, .i64, .{ .bin = .{ .a = try f.appendInst(gpa, bb0, .shl, .i64, .{ .bin = .{ .a = raw_b, .b = sh } }), .b = sh } });
        const lo = try f.appendInst(gpa, bb0, .mul, .i64, .{ .bin = .{ .a = am, .b = bm } });
        const hi = try f.appendInst(gpa, bb0, .mul_hi_s, .i64, .{ .bin = .{ .a = am, .b = bm } });
        const r = try f.appendInst(gpa, bb0, .shr_s, .i64, .{ .bin = .{ .a = try f.appendInst(gpa, bb0, .shl, .i64, .{ .bin = .{ .a = lo, .b = sh } }), .b = sh } });
        const c63 = try f.addIconst(gpa, bb0, .i64, 63);
        const exp_hi = try f.appendInst(gpa, bb0, .shr_s, .i64, .{ .bin = .{ .a = r, .b = c63 } });
        const hi_bad = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = hi, .b = exp_hi } });
        const lo_bad = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = lo, .b = r } });
        const ovf = try f.appendInst(gpa, bb0, .bit_or, .i1, .{ .bin = .{ .a = hi_bad, .b = lo_bad } });
        const ovf64 = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = ovf } });
        _ = try f.addRet(gpa, bb0, &.{ovf64});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);

        const max_i40: i64 = (@as(i64, 1) << 39) - 1;
        const min_i40: i64 = -(@as(i64, 1) << 39);
        try testing.expectEqual(@as(u64, 0), eval_mod.evalSsaFunc(&f, &.{ @bitCast(max_i40), 1 }).ok);
        try testing.expectEqual(@as(u64, 1), eval_mod.evalSsaFunc(&f, &.{ @bitCast(max_i40), 2 }).ok);
        try testing.expectEqual(@as(u64, 1), eval_mod.evalSsaFunc(&f, &.{ @bitCast(min_i40), @bitCast(@as(i64, -1)) }).ok);
        try testing.expectEqual(@as(u64, 1), eval_mod.evalSsaFunc(&f, &.{ @bitCast(max_i40), @bitCast(max_i40) }).ok);
        try testing.expectEqual(@as(u64, 0), eval_mod.evalSsaFunc(&f, &.{ @bitCast(min_i40), 1 }).ok);
    }

    // 3. AArch64 `log2f`/`log2`, `expf`/`exp`, `sqrtf128` extern libcalls.
    inline for (.{
        .{ .sty = ir.ScalarType.f32, .sym = "log2f" },
        .{ .sty = ir.ScalarType.f64, .sym = "log2" },
        .{ .sty = ir.ScalarType.f32, .sym = "expf" },
        .{ .sty = ir.ScalarType.f64, .sym = "exp" },
        .{ .sty = ir.ScalarType.v128, .sym = "sqrtf128" },
    }) |tc| {
        var f = Func.init("p55_math_libcall", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, tc.sty);
        const bb0 = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, tc.sty);
        const sym_id = try f.addExternSym(gpa, tc.sym);
        const res = try f.addCall(gpa, bb0, tc.sty, .extern_sym, sym_id, 0, &.{x});
        _ = try f.addRet(gpa, bb0, &.{res});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
    }

    // 4. AArch64 `v128` vector parameter + return ABI (`nativeToLittle(@Vector(8, u16))`).
    {
        var f = Func.init("p55_v128_abi", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .v128);
        const bb0 = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, .v128);
        _ = try f.addRet(gpa, bb0, &.{x});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
    }
}

test "phase 56: v128 uav constant load and sparse tag_name binary search" {
    const gpa = testing.allocator;
    const t64: ir.TargetConfig = .{ .ptr_bits = 64, .endian = .little };

    // 1. AArch64 `v128` constant load from `.rodata` UAV (`.sym_addr` + `.load .v128`).
    {
        var f = Func.init("p56_v128_uav_const", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .v128);
        const bb0 = try f.addBlock(gpa);
        const uav_id = try f.addUav(gpa, 1, 2);
        const ptr = try f.appendInst(gpa, bb0, .sym_addr, .ptr, .{ .sym = .{ .kind = .uav, .id = uav_id } });
        const vec = try f.appendInst(gpa, bb0, .load, .v128, .{ .load = .{ .ptr = ptr, .off = 0, .flags = ir.MemFlags.fromAlign(16) } });
        _ = try f.addRet(gpa, bb0, &.{vec});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
    }

    // 2. Non-contiguous `tag_name_large` binary search with 64-bit tags
    //    (verifies unsigned sorted order, negative signed tags, trap on miss, and no upper-32-bit truncation).
    {
        const raw_tags = [_]i64{ 0, 1, 40, 183, -5, -100 };
        var sorted_tags: [raw_tags.len]u64 = undefined;
        for (raw_tags, 0..) |v, i| sorted_tags[i] = @bitCast(v);
        std.mem.sort(u64, &sorted_tags, {}, std.sort.asc(u64));

        var f = Func.init("p56_sparse_tag_bsearch", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const entry_bb = try f.addBlock(gpa);
        const val_u = try f.addBlockParam(gpa, entry_bb, .i64);
        const base_ptr = try f.addBlockParam(gpa, entry_bb, .ptr);

        const zero_p = try f.addIconst(gpa, entry_bb, .i64, 0);
        const len_p = try f.addIconst(gpa, entry_bb, .i64, sorted_tags.len);
        const one_p = try f.addIconst(gpa, entry_bb, .i64, 1);
        const tag_sh = try f.addIconst(gpa, entry_bb, .i64, 3);

        const hdr_bb = try f.addBlock(gpa);
        const lo_p = try f.addBlockParam(gpa, hdr_bb, .i64);
        const hi_p = try f.addBlockParam(gpa, hdr_bb, .i64);
        const body_bb = try f.addBlock(gpa);
        const step_bb = try f.addBlock(gpa);
        const found_bb = try f.addBlock(gpa);
        const idx_found = try f.addBlockParam(gpa, found_bb, .i64);
        const trap_bb = try f.addBlock(gpa);

        _ = try f.addJmp(gpa, entry_bb, hdr_bb, &.{ zero_p, len_p });

        const has_more = try f.appendInst(gpa, hdr_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = lo_p, .b = hi_p } });
        _ = try f.addBrIf(gpa, hdr_bb, has_more, body_bb, &.{}, trap_bb, &.{});
        _ = try f.appendInst(gpa, trap_bb, .trap, .void, .{ .none = {} });

        const span = try f.appendInst(gpa, body_bb, .sub, .i64, .{ .bin = .{ .a = hi_p, .b = lo_p } });
        const half = try f.appendInst(gpa, body_bb, .shr_u, .i64, .{ .bin = .{ .a = span, .b = one_p } });
        const mid = try f.appendInst(gpa, body_bb, .add, .i64, .{ .bin = .{ .a = lo_p, .b = half } });
        const byte_off = try f.appendInst(gpa, body_bb, .shl, .i64, .{ .bin = .{ .a = mid, .b = tag_sh } });
        const cur_ptr = try f.appendInst(gpa, body_bb, .ptr_add, .ptr, .{ .bin = .{ .a = base_ptr, .b = byte_off } });
        const cur_val = try f.appendInst(gpa, body_bb, .load, .i64, .{ .load = .{ .ptr = cur_ptr, .off = 0, .flags = ir.MemFlags.fromAlign(8) } });
        const is_eq = try f.appendInst(gpa, body_bb, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = cur_val, .b = val_u } });
        _ = try f.addBrIf(gpa, body_bb, is_eq, found_bb, &.{mid}, step_bb, &.{});

        const is_lt = try f.appendInst(gpa, step_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = cur_val, .b = val_u } });
        const mid_p1 = try f.appendInst(gpa, step_bb, .add, .i64, .{ .bin = .{ .a = mid, .b = one_p } });
        const new_lo = try f.appendInst(gpa, step_bb, .select, .i64, .{ .select = .{ .cond = is_lt, .t = mid_p1, .f = lo_p } });
        const new_hi = try f.appendInst(gpa, step_bb, .select, .i64, .{ .select = .{ .cond = is_lt, .t = hi_p, .f = mid } });
        _ = try f.addJmp(gpa, step_bb, hdr_bb, &.{ new_lo, new_hi });

        _ = try f.addRet(gpa, found_bb, &.{idx_found});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);

        const table_ptr: u64 = @intFromPtr(&sorted_tags[0]);
        for (sorted_tags, 0..) |tag, exp_idx| {
            const got = eval_mod.evalSsaFunc(&f, &.{ tag, table_ptr });
            try testing.expectEqual(@as(u64, exp_idx), got.ok);
        }
        // Gap, out-of-range, and upper-32-bit alias `(1 << 32) | 40` must all trap.
        try testing.expect(eval_mod.evalSsaFunc(&f, &.{ 42, table_ptr }) == .trapped);
        try testing.expect(eval_mod.evalSsaFunc(&f, &.{ (@as(u64, 1) << 32) | 40, table_ptr }) == .trapped);
        try testing.expect(eval_mod.evalSsaFunc(&f, &.{ @bitCast(@as(i64, -6)), table_ptr }) == .trapped);
    }
}

test "phase 57: sin/cos libcalls and AArch64 vmovemask selection" {
    const gpa = testing.allocator;
    const t64: ir.TargetConfig = .{ .ptr_bits = 64, .endian = .little };

    // 1. AArch64 `sin`/`cos` extern libcalls (`f32`/`f64`/`f80`/`f128`).
    inline for (.{
        .{ .sty = ir.ScalarType.f32, .sym = "sinf" },
        .{ .sty = ir.ScalarType.f64, .sym = "sin" },
        .{ .sty = ir.ScalarType.v128, .sym = "sinf128" },
        .{ .sty = ir.ScalarType.f32, .sym = "cosf" },
        .{ .sty = ir.ScalarType.f64, .sym = "cos" },
        .{ .sty = ir.ScalarType.v128, .sym = "cosf128" },
    }) |tc| {
        var f = Func.init("p57_trig_libcall", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, tc.sty);
        const bb0 = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, tc.sty);
        const sym_id = try f.addExternSym(gpa, tc.sym);
        const res = try f.addCall(gpa, bb0, tc.sty, .extern_sym, sym_id, 0, &.{x});
        _ = try f.addRet(gpa, bb0, &.{res});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
    }

    // 2. AArch64 `vmovemask` on `v128 -> i32` selects cleanly and `v256` stays unsupported.
    {
        var f = Func.init("p57_vmovemask_v128", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);
        const bb0 = try f.addBlock(gpa);
        const v = try f.addBlockParam(gpa, bb0, .v128);
        const mm = try f.appendInst(gpa, bb0, .vmovemask, .i32, .{ .un = .{ .a = v } });
        _ = try f.addRet(gpa, bb0, &.{mm});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
    }
    {
        var f = Func.init("p57_vmovemask_v256", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);
        const bb0 = try f.addBlock(gpa);
        const v = try f.addBlockParam(gpa, bb0, .v256);
        const mm = try f.appendInst(gpa, bb0, .vmovemask, .i32, .{ .un = .{ .a = v } });
        _ = try f.addRet(gpa, bb0, &.{mm});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        try testing.expectError(error.Unsupported, a64_isel.select(gpa, &f, &cfg, .{}));
    }
}

test "phase 58: tan libcalls" {
    const gpa = testing.allocator;
    const t64: ir.TargetConfig = .{ .ptr_bits = 64, .endian = .little };

    // AArch64 `tan` extern libcalls (`f32`/`f64`/`f128`).
    inline for (.{
        .{ .sty = ir.ScalarType.f32, .sym = "tanf" },
        .{ .sty = ir.ScalarType.f64, .sym = "tan" },
        .{ .sty = ir.ScalarType.v128, .sym = "tanf128" },
    }) |tc| {
        var f = Func.init("p58_tan_libcall", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, tc.sty);
        const bb0 = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, tc.sty);
        const sym_id = try f.addExternSym(gpa, tc.sym);
        const res = try f.addCall(gpa, bb0, tc.sty, .extern_sym, sym_id, 0, &.{x});
        _ = try f.addRet(gpa, bb0, &.{res});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
    }
}

test "phase 59: f16 min/max and exp/exp2 libcalls" {
    const gpa = testing.allocator;
    const t64: ir.TargetConfig = .{ .ptr_bits = 64, .endian = .little };

    // 1. AArch64 `f16` min/max via `f32` promote -> `.fmin`/`.fmax` -> truncate back to `.i16`.
    inline for (.{ ir.Opcode.fmin, ir.Opcode.fmax }) |op| {
        var f = Func.init("p59_f16_minmax", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i16);
        const bb0 = try f.addBlock(gpa);
        const a_h = try f.addBlockParam(gpa, bb0, .i16);
        const b_h = try f.addBlockParam(gpa, bb0, .i16);
        const a_w = try f.appendInst(gpa, bb0, .zext, .i32, .{ .un = .{ .a = a_h } });
        const b_w = try f.appendInst(gpa, bb0, .zext, .i32, .{ .un = .{ .a = b_h } });
        const a_f = try f.appendInst(gpa, bb0, .bitcast, .f32, .{ .un = .{ .a = a_w } });
        const b_f = try f.appendInst(gpa, bb0, .bitcast, .f32, .{ .un = .{ .a = b_w } });
        const r_f = try f.appendInst(gpa, bb0, op, .f32, .{ .bin = .{ .a = a_f, .b = b_f } });
        const r_w = try f.appendInst(gpa, bb0, .bitcast, .i32, .{ .un = .{ .a = r_f } });
        const r_h = try f.appendInst(gpa, bb0, .trunc, .i16, .{ .un = .{ .a = r_w } });
        _ = try f.addRet(gpa, bb0, &.{r_h});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
    }

    // 2. AArch64 `exp`/`exp2` extern libcalls (`f32`/`f64`/`f128`).
    inline for (.{
        .{ .sty = ir.ScalarType.f32, .sym = "expf" },
        .{ .sty = ir.ScalarType.f64, .sym = "exp" },
        .{ .sty = ir.ScalarType.v128, .sym = "expf128" },
        .{ .sty = ir.ScalarType.f32, .sym = "exp2f" },
        .{ .sty = ir.ScalarType.f64, .sym = "exp2" },
        .{ .sty = ir.ScalarType.v128, .sym = "exp2f128" },
    }) |tc| {
        var f = Func.init("p59_exp_libcall", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, tc.sty);
        const bb0 = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, tc.sty);
        const sym_id = try f.addExternSym(gpa, tc.sym);
        const res = try f.addCall(gpa, bb0, tc.sty, .extern_sym, sym_id, 0, &.{x});
        _ = try f.addRet(gpa, bb0, &.{res});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
    }
}

test "phase 60: log/log2/log10 and fma all float widths" {
    const gpa = testing.allocator;
    const t64: ir.TargetConfig = .{ .ptr_bits = 64, .endian = .little };

    // 1. AArch64 `log`/`log2`/`log10` extern libcalls (`f32`/`f64`/`f128` hard ABI).
    inline for (.{
        .{ .sty = ir.ScalarType.f32, .sym = "logf" },
        .{ .sty = ir.ScalarType.f64, .sym = "log" },
        .{ .sty = ir.ScalarType.v128, .sym = "logf128" },
        .{ .sty = ir.ScalarType.f32, .sym = "log2f" },
        .{ .sty = ir.ScalarType.f64, .sym = "log2" },
        .{ .sty = ir.ScalarType.v128, .sym = "log2f128" },
        .{ .sty = ir.ScalarType.f32, .sym = "log10f" },
        .{ .sty = ir.ScalarType.f64, .sym = "log10" },
        .{ .sty = ir.ScalarType.v128, .sym = "log10f128" },
    }) |tc| {
        var f = Func.init("p60_log_libcall", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, tc.sty);
        const bb0 = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, tc.sty);
        const sym_id = try f.addExternSym(gpa, tc.sym);
        const res = try f.addCall(gpa, bb0, tc.sty, .extern_sym, sym_id, 0, &.{x});
        _ = try f.addRet(gpa, bb0, &.{res});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
    }

    // 2. AArch64 soft-float ternary `fma` (`__fmax`/`fmaf128` via `x0:x1`, `x2:x3`, `x4:x5`).
    inline for (.{ "__fmax", "fmaf128" }) |sym| {
        var f = Func.init("p60_fma_soft", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const a0 = try f.addBlockParam(gpa, bb0, .i64);
        const a1 = try f.addBlockParam(gpa, bb0, .i64);
        const b0 = try f.addBlockParam(gpa, bb0, .i64);
        const b1 = try f.addBlockParam(gpa, bb0, .i64);
        const c0 = try f.addBlockParam(gpa, bb0, .i64);
        const c1 = try f.addBlockParam(gpa, bb0, .i64);
        const sym_id = try f.addExternSym(gpa, sym);
        const r0 = try f.addCall(gpa, bb0, .i64, .extern_sym, sym_id, 0, &.{ a0, a1, b0, b1, c0, c1 });
        const r1 = try f.appendInst(gpa, bb0, .call_ret2, .i64, .{ .un = .{ .a = r0 } });
        const mix = try f.appendInst(gpa, bb0, .bit_xor, .i64, .{ .bin = .{ .a = r0, .b = r1 } });
        _ = try f.addRet(gpa, bb0, &.{mix});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
    }

    // 3. AArch64 hard-ABI `fmaf128` (`q0`, `q1`, `q2` -> `q0`).
    {
        var f = Func.init("p60_fma_hard", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .v128);
        const bb0 = try f.addBlock(gpa);
        const a = try f.addBlockParam(gpa, bb0, .v128);
        const b = try f.addBlockParam(gpa, bb0, .v128);
        const c = try f.addBlockParam(gpa, bb0, .v128);
        const sym_id = try f.addExternSym(gpa, "fmaf128");
        const res = try f.addCall(gpa, bb0, .v128, .extern_sym, sym_id, 0, &.{ a, b, c });
        _ = try f.addRet(gpa, bb0, &.{res});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
    }
}

test "phase 61: AArch64 .auto mixed leading-non-float HFA/HVA callee and caller lowering" {
    const gpa = testing.allocator;
    const t64: ir.TargetConfig = .{ .ptr_bits = 64, .endian = .little };

    // 1. Verify `Select.zig` leading-non-float HFA fold parity for `struct { Type.Formatter, f128 }`
    // (32B -> 2x `.quad` in `v0, v1`) and `{ non_float, vector64/vector128 }` HVAs.
    {
        var common: ?a64_target.HfaBase = null;
        try testing.expect(a64_target.mergeHfaField(&common, null));
        try testing.expect(a64_target.mergeHfaField(&common, .quad));
        try testing.expectEqual(@as(?a64_target.HfaBase, .quad), common);
        try testing.expect(a64_target.isHfaFromBase(32, common));
        try testing.expectEqual(@as(u64, 16), @as(u64, 1) << common.?.log2Size());

        var common_v64: ?a64_target.HfaBase = null;
        try testing.expect(a64_target.mergeHfaField(&common_v64, null));
        try testing.expect(a64_target.mergeHfaField(&common_v64, .vector64));
        try testing.expect(a64_target.isHfaFromBase(16, common_v64));
    }

    // 2. Callee side (`Sema.LowerZon.fail`): receives `x0: ptr, x1: i32, v0: v128, v1: v128`,
    // stores `v0`/`v1` to a 32-byte stack slot, and reloads the non-float leading fields
    // (`i32` at +0, `ptr` at +8) and `f128` halves (`i64` at +16, +24).
    {
        var f = Func.init("p61_a64_auto_hfa_callee", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        _ = try f.addBlockParam(gpa, bb0, .ptr);
        _ = try f.addBlockParam(gpa, bb0, .i32);
        const v0 = try f.addBlockParam(gpa, bb0, .v128);
        const v1 = try f.addBlockParam(gpa, bb0, .v128);
        const slot = try f.addSlot(gpa, .{ .size = 32, .alignment = 16 });
        const slot_addr = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = slot, .off = 0 } });
        const flags16 = MemFlags.fromAlign(16);
        _ = try f.appendInst(gpa, bb0, .store, .void, .{
            .store = .{ .ptr = slot_addr, .val = v0, .off = 0, .flags = flags16 },
        });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{
            .store = .{ .ptr = slot_addr, .val = v1, .off = 16, .flags = flags16 },
        });
        const lead_i32 = try f.appendInst(gpa, bb0, .load, .i32, .{
            .load = .{ .ptr = slot_addr, .off = 0, .flags = MemFlags.fromAlign(4) },
        });
        const lead_ext = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = lead_i32 } });
        const f128_lo = try f.appendInst(gpa, bb0, .load, .i64, .{
            .load = .{ .ptr = slot_addr, .off = 16, .flags = MemFlags.fromAlign(8) },
        });
        const mix = try f.appendInst(gpa, bb0, .bit_xor, .i64, .{ .bin = .{ .a = lead_ext, .b = f128_lo } });
        _ = try f.addRet(gpa, bb0, &.{mix});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
    }

    // 3. Caller side (`Sema.LowerZon.lowerInt`): packs `struct { Type.Formatter, f128 }`
    // into a 32-byte slot, loads two `.v128` chunks at +0/+16, and passes them in `v0, v1`.
    {
        var f = Func.init("p61_a64_auto_hfa_caller", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const self_p = try f.addBlockParam(gpa, bb0, .ptr);
        const node_i = try f.addBlockParam(gpa, bb0, .i32);
        const f_lo = try f.addBlockParam(gpa, bb0, .i64);
        const f_hi = try f.addBlockParam(gpa, bb0, .i64);
        const slot = try f.addSlot(gpa, .{ .size = 32, .alignment = 16 });
        const slot_addr = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = slot, .off = 0 } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{
            .store = .{ .ptr = slot_addr, .val = node_i, .off = 0, .flags = MemFlags.fromAlign(4) },
        });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{
            .store = .{ .ptr = slot_addr, .val = self_p, .off = 8, .flags = MemFlags.fromAlign(8) },
        });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{
            .store = .{ .ptr = slot_addr, .val = f_lo, .off = 16, .flags = MemFlags.fromAlign(8) },
        });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{
            .store = .{ .ptr = slot_addr, .val = f_hi, .off = 24, .flags = MemFlags.fromAlign(8) },
        });
        const flags16 = MemFlags.fromAlign(16);
        const q0 = try f.appendInst(gpa, bb0, .load, .v128, .{
            .load = .{ .ptr = slot_addr, .off = 0, .flags = flags16 },
        });
        const q1 = try f.appendInst(gpa, bb0, .load, .v128, .{
            .load = .{ .ptr = slot_addr, .off = 16, .flags = flags16 },
        });
        const sym_id = try f.addExternSym(gpa, "p61_a64_auto_hfa_callee");
        const res = try f.addCall(gpa, bb0, .i64, .extern_sym, sym_id, 0, &.{ self_p, node_i, q0, q1 });
        _ = try f.addRet(gpa, bb0, &.{res});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
    }
}

test "phase 62: aarch64 float rem (fmod) for f16/f32/f64/f80/f128" {
    const gpa = testing.allocator;
    const t64: ir.TargetConfig = .{ .ptr_bits = 64, .endian = .little };

    // 1. f32 / f64 `@rem`: direct extern libcall to `fmodf` / `fmod`, plus
    //    `fdiv` + `ftrunc`/`ffloor`/`fceil` for float `div_trunc`/`div_floor`/`div_ceil`.
    inline for (.{
        .{ .sty = ir.ScalarType.f32, .sym = "fmodf", .name = "p62_f32_rem" },
        .{ .sty = ir.ScalarType.f64, .sym = "fmod", .name = "p62_f64_rem" },
    }) |case| {
        var f = Func.init(case.name, t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, case.sty);
        const bb0 = try f.addBlock(gpa);
        const a = try f.addBlockParam(gpa, bb0, case.sty);
        const b = try f.addBlockParam(gpa, bb0, case.sty);
        const sym_id = try f.addExternSym(gpa, case.sym);
        const rem = try f.addCall(gpa, bb0, case.sty, .extern_sym, sym_id, 0, &.{ a, b });
        const q = try f.appendInst(gpa, bb0, .fdiv, case.sty, .{ .bin = .{ .a = a, .b = b } });
        const qt = try f.appendInst(gpa, bb0, .ftrunc, case.sty, .{ .un = .{ .a = q } });
        const qf = try f.appendInst(gpa, bb0, .ffloor, case.sty, .{ .un = .{ .a = q } });
        const qc = try f.appendInst(gpa, bb0, .fceil, case.sty, .{ .un = .{ .a = q } });
        const s1 = try f.appendInst(gpa, bb0, .fadd, case.sty, .{ .bin = .{ .a = rem, .b = qt } });
        const s2 = try f.appendInst(gpa, bb0, .fadd, case.sty, .{ .bin = .{ .a = qf, .b = qc } });
        const out = try f.appendInst(gpa, bb0, .fadd, case.sty, .{ .bin = .{ .a = s1, .b = s2 } });
        _ = try f.addRet(gpa, bb0, &.{out});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
    }

    // 2. f16 `@rem`: widen f16 (`vextract` lane 0 -> `f32` via `__gnu_h2f_ieee` / `fmodf` / `__gnu_f2h_ieee`).
    {
        var f = Func.init("p62_f16_rem", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .v128);
        const bb0 = try f.addBlock(gpa);
        const va = try f.addBlockParam(gpa, bb0, .v128);
        const vb = try f.addBlockParam(gpa, bb0, .v128);
        const ha = try f.appendInst(gpa, bb0, .vextract, .i16, .{ .vextract = .{ .a = va, .elem = .i16, .lane = 0 } });
        const hb = try f.appendInst(gpa, bb0, .vextract, .i16, .{ .vextract = .{ .a = vb, .elem = .i16, .lane = 0 } });
        const ha_u32 = try f.appendInst(gpa, bb0, .zext, .i32, .{ .un = .{ .a = ha } });
        const hb_u32 = try f.appendInst(gpa, bb0, .zext, .i32, .{ .un = .{ .a = hb } });
        const h2f_sym = try f.addExternSym(gpa, "__gnu_h2f_ieee");
        const fmodf_sym = try f.addExternSym(gpa, "fmodf");
        const f2h_sym = try f.addExternSym(gpa, "__gnu_f2h_ieee");
        const fa = try f.addCall(gpa, bb0, .f32, .extern_sym, h2f_sym, 0, &.{ha_u32});
        const fb = try f.addCall(gpa, bb0, .f32, .extern_sym, h2f_sym, 0, &.{hb_u32});
        const rem_f32 = try f.addCall(gpa, bb0, .f32, .extern_sym, fmodf_sym, 0, &.{ fa, fb });
        const res_h32 = try f.addCall(gpa, bb0, .i32, .extern_sym, f2h_sym, 0, &.{rem_f32});
        const res_h16 = try f.appendInst(gpa, bb0, .trunc, .i16, .{ .un = .{ .a = res_h32 } });
        const z = try f.addIconst(gpa, bb0, .i64, 0);
        const vz = try f.appendInst(gpa, bb0, .vsplat, .v128, .{ .vsplat = .{ .a = z, .elem = .i64 } });
        const vret = try f.appendInst(gpa, bb0, .vinsert, .v128, .{ .vinsert = .{ .vec = vz, .val = res_h16, .elem = .i16, .lane = 0 } });
        _ = try f.addRet(gpa, bb0, &.{vret});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
    }

    // 3. f80 soft-ABI `@rem` (`__fmodx`: `x0:x1`, `x2:x3` -> `x0:x1`, masking upper 48 bits of hi).
    {
        var f = Func.init("p62_f80_rem", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const a_lo = try f.addBlockParam(gpa, bb0, .i64);
        const a_hi_raw = try f.addBlockParam(gpa, bb0, .i64);
        const b_lo = try f.addBlockParam(gpa, bb0, .i64);
        const b_hi_raw = try f.addBlockParam(gpa, bb0, .i64);
        const mask16 = try f.addIconst(gpa, bb0, .i64, 0xFFFF);
        const a_hi = try f.appendInst(gpa, bb0, .bit_and, .i64, .{ .bin = .{ .a = a_hi_raw, .b = mask16 } });
        const b_hi = try f.appendInst(gpa, bb0, .bit_and, .i64, .{ .bin = .{ .a = b_hi_raw, .b = mask16 } });
        const sym_id = try f.addExternSym(gpa, "__fmodx");
        const r0 = try f.addCall(gpa, bb0, .i64, .extern_sym, sym_id, 0, &.{ a_lo, a_hi, b_lo, b_hi });
        const r1_raw = try f.appendInst(gpa, bb0, .call_ret2, .i64, .{ .un = .{ .a = r0 } });
        const r1 = try f.appendInst(gpa, bb0, .bit_and, .i64, .{ .bin = .{ .a = r1_raw, .b = mask16 } });
        _ = try f.addRet(gpa, bb0, &.{ r0, r1 });

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
    }

    // 4. f128 hard-ABI `@rem` (`fmodf128`: `q0`, `q1` -> `q0`) + soft-float `div_trunc` (`__divtf3` + `truncf128`).
    {
        var f = Func.init("p62_f128_rem_and_div_trunc", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .v128);
        const bb0 = try f.addBlock(gpa);
        const va = try f.addBlockParam(gpa, bb0, .v128);
        const vb = try f.addBlockParam(gpa, bb0, .v128);
        const fmod_sym = try f.addExternSym(gpa, "fmodf128");
        const div_sym = try f.addExternSym(gpa, "__divtf3");
        const trunc_sym = try f.addExternSym(gpa, "truncf128");
        const rem_v = try f.addCall(gpa, bb0, .v128, .extern_sym, fmod_sym, 0, &.{ va, vb });
        const q_v = try f.addCall(gpa, bb0, .v128, .extern_sym, div_sym, 0, &.{ rem_v, vb });
        const out_v = try f.addCall(gpa, bb0, .v128, .extern_sym, trunc_sym, 0, &.{q_v});
        _ = try f.addRet(gpa, bb0, &.{out_v});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
    }
}

test "phase 63: bool cmpxchg, seq_cst atomic store, pair128 ovf/minmax/mod" {
    const gpa = testing.allocator;
    const t64: ir.TargetConfig = .{ .ptr_bits = 64, .endian = .little };

    // 1. bool (`.i1`) cmpxchg lowered via 1-byte `.i8` `atomic_cmpxchg`, comparing raw `.i8`
    //    against zero-extended `expected` so non-canonical bytes still report failure.
    {
        var f = Func.init("p63_bool_cmpxchg", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i1);
        const bb0 = try f.addBlock(gpa);
        const ptr = try f.addBlockParam(gpa, bb0, .ptr);
        const exp_b = try f.addBlockParam(gpa, bb0, .i1);
        const new_b = try f.addBlockParam(gpa, bb0, .i1);
        var flags: ir.MemFlags = .{};
        flags.is_atomic = true;
        flags.align_log2 = 0;
        const exp_i8 = try f.appendInst(gpa, bb0, .zext, .i8, .{ .un = .{ .a = exp_b } });
        const new_i8 = try f.appendInst(gpa, bb0, .zext, .i8, .{ .un = .{ .a = new_b } });
        const old_i8 = try f.appendInst(gpa, bb0, .atomic_cmpxchg, .i8, .{
            .atomic_cmpxchg = .{ .is_weak = false, .flags = flags, .ptr = ptr, .expected = exp_i8, .new_val = new_i8 },
        });
        const old_b = try f.appendInst(gpa, bb0, .trunc, .i1, .{ .un = .{ .a = old_i8 } });
        const failed = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = old_i8, .b = exp_i8 } });
        const res = try f.appendInst(gpa, bb0, .bit_or, .i1, .{ .bin = .{ .a = old_b, .b = failed } });
        _ = try f.addRet(gpa, bb0, &.{res});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
    }

    // 2. `.seq_cst` atomic store on AArch64 (`stlr` via `flags.is_atomic = true`).
    {
        var f = Func.init("p63_atomic_store_seq_cst", t64);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const ptr = try f.addBlockParam(gpa, bb0, .ptr);
        const val = try f.addBlockParam(gpa, bb0, .i64);
        var flags: ir.MemFlags = .{};
        flags.is_atomic = true;
        flags.align_log2 = 3;
        _ = try f.appendInst(gpa, bb0, .store, .void, .{
            .store = .{ .ptr = ptr, .val = val, .off = 0, .flags = flags },
        });
        _ = try f.addRet(gpa, bb0, &.{});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
    }

    // 3. 128-bit unsigned `mul_with_overflow` + `min` (matches `zest_ssa.range`).
    //    Stores `{ res, ovf }` into a stack slot, matching `lowerPairWithOverflow`.
    {
        var f = Func.init("p63_u128_mul_ovf_and_min", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const a_lo = try f.addBlockParam(gpa, bb0, .i64);
        const a_hi = try f.addBlockParam(gpa, bb0, .i64);
        const b_lo = try f.addBlockParam(gpa, bb0, .i64);
        const b_hi = try f.addBlockParam(gpa, bb0, .i64);
        const zero = try f.addIconst(gpa, bb0, .i64, 0);
        const p_lo = try f.appendInst(gpa, bb0, .mul, .i64, .{ .bin = .{ .a = a_lo, .b = b_lo } });
        const p00_hi = try f.appendInst(gpa, bb0, .mul_hi_u, .i64, .{ .bin = .{ .a = a_lo, .b = b_lo } });
        const p01_lo = try f.appendInst(gpa, bb0, .mul, .i64, .{ .bin = .{ .a = a_lo, .b = b_hi } });
        const p01_hi = try f.appendInst(gpa, bb0, .mul_hi_u, .i64, .{ .bin = .{ .a = a_lo, .b = b_hi } });
        const p10_lo = try f.appendInst(gpa, bb0, .mul, .i64, .{ .bin = .{ .a = a_hi, .b = b_lo } });
        const p10_hi = try f.appendInst(gpa, bb0, .mul_hi_u, .i64, .{ .bin = .{ .a = a_hi, .b = b_lo } });
        const t1 = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = p00_hi, .b = p01_lo } });
        const c1 = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = t1, .b = p00_hi } });
        const p_hi = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = t1, .b = p10_lo } });
        const c2 = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = p_hi, .b = t1 } });
        const a_hi_nz = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = a_hi, .b = zero } });
        const b_hi_nz = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = b_hi, .b = zero } });
        const both_hi = try f.appendInst(gpa, bb0, .bit_and, .i1, .{ .bin = .{ .a = a_hi_nz, .b = b_hi_nz } });
        const p01_ovf = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = p01_hi, .b = zero } });
        const p10_ovf = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = p10_hi, .b = zero } });
        var ovf = try f.appendInst(gpa, bb0, .bit_or, .i1, .{ .bin = .{ .a = both_hi, .b = c1 } });
        ovf = try f.appendInst(gpa, bb0, .bit_or, .i1, .{ .bin = .{ .a = ovf, .b = c2 } });
        ovf = try f.appendInst(gpa, bb0, .bit_or, .i1, .{ .bin = .{ .a = ovf, .b = p01_ovf } });
        ovf = try f.appendInst(gpa, bb0, .bit_or, .i1, .{ .bin = .{ .a = ovf, .b = p10_ovf } });
        // min(p, a)
        const hi_eq = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = p_hi, .b = a_hi } });
        const hi_lt = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = p_hi, .b = a_hi } });
        const lo_lt = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = p_lo, .b = a_lo } });
        const take_p = try f.appendInst(gpa, bb0, .select, .i1, .{ .select = .{ .cond = hi_eq, .t = lo_lt, .f = hi_lt } });
        const m_lo = try f.appendInst(gpa, bb0, .select, .i64, .{ .select = .{ .cond = take_p, .t = p_lo, .f = a_lo } });
        const m_hi = try f.appendInst(gpa, bb0, .select, .i64, .{ .select = .{ .cond = take_p, .t = p_hi, .f = a_hi } });
        const slot = try f.addSlot(gpa, .{ .size = 24, .alignment = 8 });
        const slot_ptr = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = slot, .off = 0 } });
        var st_flags: ir.MemFlags = .{};
        st_flags.align_log2 = 3;
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = slot_ptr, .val = m_lo, .off = 0, .flags = st_flags } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = slot_ptr, .val = m_hi, .off = 8, .flags = st_flags } });
        st_flags.align_log2 = 0;
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = slot_ptr, .val = ovf, .off = 16, .flags = st_flags } });
        _ = try f.addRet(gpa, bb0, &.{ m_lo, m_hi });

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
    }

    // 4. 128-bit signed `@mod` via `__modti3` + floored-mod adjustment (matches `zest_ssa.licm`).
    {
        var f = Func.init("p63_i128_mod", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const a_lo = try f.addBlockParam(gpa, bb0, .i64);
        const a_hi = try f.addBlockParam(gpa, bb0, .i64);
        const b_lo = try f.addBlockParam(gpa, bb0, .i64);
        const b_hi = try f.addBlockParam(gpa, bb0, .i64);
        const sym_id = try f.addExternSym(gpa, "__modti3");
        const r0 = try f.addCall(gpa, bb0, .i64, .extern_sym, sym_id, 0, &.{ a_lo, a_hi, b_lo, b_hi });
        const r1 = try f.appendInst(gpa, bb0, .call_ret2, .i64, .{ .un = .{ .a = r0 } });
        const zero = try f.addIconst(gpa, bb0, .i64, 0);
        const r_any = try f.appendInst(gpa, bb0, .bit_or, .i64, .{ .bin = .{ .a = r0, .b = r1 } });
        const r_nz = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = r_any, .b = zero } });
        const sign_diff = try f.appendInst(gpa, bb0, .bit_xor, .i64, .{ .bin = .{ .a = r1, .b = b_hi } });
        const opp_sign = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .slt, .a = sign_diff, .b = zero } });
        const need_adj = try f.appendInst(gpa, bb0, .bit_and, .i1, .{ .bin = .{ .a = r_nz, .b = opp_sign } });
        const adj_lo = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = r0, .b = b_lo } });
        const carry = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = adj_lo, .b = r0 } });
        const carry_i64 = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = carry } });
        const adj_hi0 = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = r1, .b = b_hi } });
        const adj_hi = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = adj_hi0, .b = carry_i64 } });
        const out_lo = try f.appendInst(gpa, bb0, .select, .i64, .{ .select = .{ .cond = need_adj, .t = adj_lo, .f = r0 } });
        const out_hi = try f.appendInst(gpa, bb0, .select, .i64, .{ .select = .{ .cond = need_adj, .t = adj_hi, .f = r1 } });
        _ = try f.addRet(gpa, bb0, &.{ out_lo, out_hi });

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
    }
}

test "phase 64: packed 5/6/7-byte LE RMW, odd signed div, v128 poison/shift, odd u-shl overflow" {
    const gpa = testing.allocator;
    const t64: ir.TargetConfig = .{ .ptr_bits = 64, .endian = .little };

    // 1. Packed 5-byte LE load/store RMW (matches `bit_set.Integer(37)`, `host_size = 5`).
    {
        var f = Func.init("p64_packed_5byte_rmw", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const ptr = try f.addBlockParam(gpa, bb0, .ptr);
        const val = try f.addBlockParam(gpa, bb0, .i64);
        var flags: ir.MemFlags = .{};
        flags.align_log2 = 0;

        // Strict 4+1 byte load into i64 (never reads byte +5).
        const lo32 = try f.appendInst(gpa, bb0, .load, .i32, .{ .load = .{ .ptr = ptr, .off = 0, .flags = flags } });
        const lo64 = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = lo32 } });
        const hi8 = try f.appendInst(gpa, bb0, .load, .i8, .{ .load = .{ .ptr = ptr, .off = 4, .flags = flags } });
        const hi64 = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = hi8 } });
        const sh32 = try f.addIconst(gpa, bb0, .i64, 32);
        const hi_sh = try f.appendInst(gpa, bb0, .shl, .i64, .{ .bin = .{ .a = hi64, .b = sh32 } });
        const old = try f.appendInst(gpa, bb0, .bit_or, .i64, .{ .bin = .{ .a = lo64, .b = hi_sh } });

        // Mask & preserve bits 37..39 of byte 4 (clear_mask = 0xe0_0000_0000).
        const fmask = try f.addIconst(gpa, bb0, .i64, 0x1f_ffff_ffff);
        const cmask = try f.addIconst(gpa, bb0, .i64, 0xe0_0000_0000);
        const kept = try f.appendInst(gpa, bb0, .bit_and, .i64, .{ .bin = .{ .a = old, .b = cmask } });
        const masked = try f.appendInst(gpa, bb0, .bit_and, .i64, .{ .bin = .{ .a = val, .b = fmask } });
        const new_host = try f.appendInst(gpa, bb0, .bit_or, .i64, .{ .bin = .{ .a = kept, .b = masked } });

        // Strict 4+1 byte store (never writes byte +5).
        const out_lo = try f.appendInst(gpa, bb0, .trunc, .i32, .{ .un = .{ .a = new_host } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = ptr, .val = out_lo, .off = 0, .flags = flags } });
        const out_hi_sh = try f.appendInst(gpa, bb0, .shr_u, .i64, .{ .bin = .{ .a = new_host, .b = sh32 } });
        const out_hi = try f.appendInst(gpa, bb0, .trunc, .i8, .{ .un = .{ .a = out_hi_sh } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = ptr, .val = out_hi, .off = 4, .flags = flags } });
        _ = try f.addRet(gpa, bb0, &.{new_host});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
    }

    // 2. Odd-width signed division (i11 inside i16: sext -> sdiv -> re-sext).
    {
        var f = Func.init("p64_odd_signed_div_i11", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i16);
        const bb0 = try f.addBlock(gpa);
        const a_raw = try f.addBlockParam(gpa, bb0, .i16);
        const b_raw = try f.addBlockParam(gpa, bb0, .i16);
        const sh = try f.addIconst(gpa, bb0, .i16, 5);
        const a_up = try f.appendInst(gpa, bb0, .shl, .i16, .{ .bin = .{ .a = a_raw, .b = sh } });
        const a = try f.appendInst(gpa, bb0, .shr_s, .i16, .{ .bin = .{ .a = a_up, .b = sh } });
        const b_up = try f.appendInst(gpa, bb0, .shl, .i16, .{ .bin = .{ .a = b_raw, .b = sh } });
        const b = try f.appendInst(gpa, bb0, .shr_s, .i16, .{ .bin = .{ .a = b_up, .b = sh } });
        const q_raw = try f.emitScalarDivMod(gpa, bb0, .i16, true, .trunc, a, b);
        const q_up = try f.appendInst(gpa, bb0, .shl, .i16, .{ .bin = .{ .a = q_raw, .b = sh } });
        const q = try f.appendInst(gpa, bb0, .shr_s, .i16, .{ .bin = .{ .a = q_up, .b = sh } });
        _ = try f.addRet(gpa, bb0, &.{q});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
    }

    // 3. v128 safety poison (`iconst .i64 0xaaaa...` + `vsplat .v128 .i64`).
    {
        var f = Func.init("p64_v128_safety_poison", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .v128);
        const bb0 = try f.addBlock(gpa);
        const c = try f.addIconst(gpa, bb0, .i64, 0xaaaa_aaaa_aaaa_aaaa);
        const v = try f.appendInst(gpa, bb0, .vsplat, .v128, .{ .vsplat = .{ .elem = .i64, .a = c } });
        _ = try f.addRet(gpa, bb0, &.{v});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
    }

    // 4. v128 lane-by-lane shift (matches `math.rotr(@Vector(4, u32), x, 16)` in `crypto.blake3`).
    {
        var f = Func.init("p64_v128_shift_lanes", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .v128);
        const bb0 = try f.addBlock(gpa);
        const a_vec = try f.addBlockParam(gpa, bb0, .v128);
        const sh16 = try f.addIconst(gpa, bb0, .i32, 16);
        var res = a_vec;
        for (0..4) |idx| {
            const a_i = try f.appendInst(gpa, bb0, .vextract, .i32, .{
                .vextract = .{ .elem = .i32, .lane = @intCast(idx), .a = a_vec },
            });
            const r_i = try f.appendInst(gpa, bb0, .shr_u, .i32, .{ .bin = .{ .a = a_i, .b = sh16 } });
            res = try f.appendInst(gpa, bb0, .vinsert, .v128, .{
                .vinsert = .{ .elem = .i32, .lane = @intCast(idx), .vec = res, .val = r_i },
            });
        }
        _ = try f.addRet(gpa, bb0, &.{res});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
    }

    // 5. Odd-width unsigned `shl_with_overflow` (u5 inside i8: mask -> shl -> mask -> shr_u -> ne).
    {
        var f = Func.init("p64_odd_u_shl_ovf", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i8);
        try f.addRetType(gpa, .i1);
        const bb0 = try f.addBlock(gpa);
        const a = try f.addBlockParam(gpa, bb0, .i8);
        const sh = try f.addBlockParam(gpa, bb0, .i8);
        const max_c = try f.addIconst(gpa, bb0, .i8, 0x1f);
        const am = try f.appendInst(gpa, bb0, .bit_and, .i8, .{ .bin = .{ .a = a, .b = max_c } });
        const raw_r = try f.appendInst(gpa, bb0, .shl, .i8, .{ .bin = .{ .a = am, .b = sh } });
        const r = try f.appendInst(gpa, bb0, .bit_and, .i8, .{ .bin = .{ .a = raw_r, .b = max_c } });
        const back = try f.appendInst(gpa, bb0, .shr_u, .i8, .{ .bin = .{ .a = r, .b = sh } });
        const ovf = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = back, .b = am } });
        _ = try f.addRet(gpa, bb0, &.{ r, ovf });

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
    }
}

test "Phase 65 AArch64: sha256 crypto IR ops verify, select, and allocate" {
    const gpa = testing.allocator;
    const t64: ir.TargetConfig = .{ .ptr_bits = 64, .endian = .little };

    var f = Func.init("p65_sha256_round", t64);
    defer f.deinit(gpa);
    try f.addRetType(gpa, .v128);
    try f.addRetType(gpa, .v128);
    const bb0 = try f.addBlock(gpa);
    const w0_3 = try f.addBlockParam(gpa, bb0, .v128);
    const w4_7 = try f.addBlockParam(gpa, bb0, .v128);
    const w8_11 = try f.addBlockParam(gpa, bb0, .v128);
    const w12_15 = try f.addBlockParam(gpa, bb0, .v128);
    const x = try f.addBlockParam(gpa, bb0, .v128);
    const y = try f.addBlockParam(gpa, bb0, .v128);
    const su0 = try f.appendInst(gpa, bb0, .a64_sha256su0, .v128, .{ .bin = .{ .a = w0_3, .b = w4_7 } });
    const w = try f.appendInst(gpa, bb0, .a64_sha256su1, .v128, .{ .fma = .{ .a = su0, .b = w8_11, .c = w12_15 } });
    const nx = try f.appendInst(gpa, bb0, .a64_sha256h, .v128, .{ .fma = .{ .a = x, .b = y, .c = w } });
    const ny = try f.appendInst(gpa, bb0, .a64_sha256h2, .v128, .{ .fma = .{ .a = y, .b = x, .c = w } });
    _ = try f.addRet(gpa, bb0, &.{ nx, ny });

    try verify_mod.verify(gpa, &f);
    var cfg = try Cfg.compute(gpa, &f);
    defer cfg.deinit(gpa);
    var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
    defer isel_res.deinit(gpa);
    var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
    defer alloc.deinit(gpa);

    // Negative verify case: non-v128 result must fail verification.
    var bad = Func.init("p65_sha256_bad", t64);
    defer bad.deinit(gpa);
    const b0 = try bad.addBlock(gpa);
    const a = try bad.addBlockParam(gpa, b0, .i64);
    const b = try bad.addBlockParam(gpa, b0, .i64);
    _ = try bad.appendInst(gpa, b0, .a64_sha256su0, .i64, .{ .bin = .{ .a = a, .b = b } });
    _ = try bad.addRet(gpa, b0, &.{});
    try testing.expectError(error.TypeMismatch, verify_mod.verify(gpa, &bad));
}

test "Phase 67 AArch64: AES/PMULL/TBL/EXT12 IR ops and v128 HVA return ABI" {
    const gpa = testing.allocator;
    const t64: ir.TargetConfig = .{ .ptr_bits = 64, .endian = .little };

    // 1. All 8 ARMv8 +aes/+pmull ops verify, select, and register-allocate cleanly.
    {
        var f = Func.init("p67_aes_pmull_round", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .v128);
        try f.addRetType(gpa, .v128);
        const bb0 = try f.addBlock(gpa);
        const v0 = try f.addBlockParam(gpa, bb0, .v128);
        const v1 = try f.addBlockParam(gpa, bb0, .v128);
        const v2 = try f.addBlockParam(gpa, bb0, .v128);

        const r0 = try f.appendInst(gpa, bb0, .a64_aese, .v128, .{ .bin = .{ .a = v0, .b = v1 } });
        const r1 = try f.appendInst(gpa, bb0, .a64_aesmc, .v128, .{ .un = .{ .a = r0 } });
        const r2 = try f.appendInst(gpa, bb0, .a64_aesd, .v128, .{ .bin = .{ .a = r1, .b = v2 } });
        const r3 = try f.appendInst(gpa, bb0, .a64_aesimc, .v128, .{ .un = .{ .a = r2 } });
        const p0 = try f.appendInst(gpa, bb0, .a64_pmull, .v128, .{ .bin = .{ .a = r3, .b = v1 } });
        const p1 = try f.appendInst(gpa, bb0, .a64_pmull2, .v128, .{ .bin = .{ .a = p0, .b = v2 } });
        const t0 = try f.appendInst(gpa, bb0, .a64_tbl, .v128, .{ .bin = .{ .a = p1, .b = v0 } });
        const x0 = try f.appendInst(gpa, bb0, .a64_ext12, .v128, .{ .bin = .{ .a = v1, .b = t0 } });
        _ = try f.addRet(gpa, bb0, &.{ r3, x0 });

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
    }

    // 2. Negative verify cases: non-v128 result or operand must fail verification.
    {
        var bad = Func.init("p67_aes_bad_unary", t64);
        defer bad.deinit(gpa);
        const b0 = try bad.addBlock(gpa);
        const a = try bad.addBlockParam(gpa, b0, .i64);
        _ = try bad.appendInst(gpa, b0, .a64_aesmc, .v128, .{ .un = .{ .a = a } });
        _ = try bad.addRet(gpa, b0, &.{});
        try testing.expectError(error.TypeMismatch, verify_mod.verify(gpa, &bad));
    }
    {
        var bad = Func.init("p67_pmull_bad_bin", t64);
        defer bad.deinit(gpa);
        const b0 = try bad.addBlock(gpa);
        const a = try bad.addBlockParam(gpa, b0, .v128);
        const b = try bad.addBlockParam(gpa, b0, .i64);
        _ = try bad.appendInst(gpa, b0, .a64_pmull, .v128, .{ .bin = .{ .a = a, .b = b } });
        _ = try bad.addRet(gpa, b0, &.{});
        try testing.expectError(error.TypeMismatch, verify_mod.verify(gpa, &bad));
    }

    // 3. Single-element v128 HVA return (`.fp_single` in `v0`, e.g. `Block` / `BlockVec(1)`):
    //    caller calls callee returning `.v128` and stores into a 16-byte stack slot.
    {
        var f = Func.init("p67_hva_single_caller", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .v128);
        const bb0 = try f.addBlock(gpa);
        const arg0 = try f.addBlockParam(gpa, bb0, .v128);
        const sym_id = try f.addExternSym(gpa, "p67_block_encrypt");
        const call_v = try f.addCall(gpa, bb0, .v128, .extern_sym, sym_id, 0, &.{arg0});
        const slot = try f.addSlot(gpa, .{ .size = 16, .alignment = 16 });
        const sp = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = slot, .off = 0 } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{
            .store = .{ .ptr = sp, .val = call_v, .off = 0, .flags = ir.MemFlags.fromAlign(16) },
        });
        const loaded = try f.appendInst(gpa, bb0, .load, .v128, .{
            .load = .{ .ptr = sp, .off = 0, .flags = ir.MemFlags.fromAlign(16) },
        });
        _ = try f.addRet(gpa, bb0, &.{loaded});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
    }
}

test "pair128 store ABI: i96/u96/i80/i72 canonical 16-byte stores and i96 sub borrow" {
    const H = struct {
        noinline fn storePair(comptime T: type, dst: *align(16) T, val: T) void {
            dst.* = val;
        }

        noinline fn producePair(comptime T: type, val: T) T {
            return val;
        }

        noinline fn poisonBuf(buf: *[16]u8) void {
            @memset(buf, 0xaa);
            std.mem.doNotOptimizeAway(buf);
        }

        noinline fn dirtyStack() void {
            var junk: [256]u8 = @splat(0xaa);
            std.mem.doNotOptimizeAway(&junk);
        }

        fn expectCanonicalStore(comptime T: type, val: T) !void {
            comptime std.debug.assert(@sizeOf(T) == 16);
            const expected_u128: u128 = if (@typeInfo(T).int.signedness == .signed)
                @bitCast(@as(i128, val))
            else
                @as(u128, val);
            var expected_bytes: [16]u8 = undefined;
            std.mem.writeInt(u128, &expected_bytes, expected_u128, .little);

            // 1. Direct pointer store into a 0xaa-poisoned 16-byte buffer.
            var buf: [16]u8 align(16) = undefined;
            poisonBuf(&buf);
            storePair(T, @ptrCast(&buf), val);
            std.mem.doNotOptimizeAway(&buf);
            try testing.expectEqualSlices(u8, &expected_bytes, &buf);

            // 2. sret return into a 0xaa-poisoned 16-byte buffer.
            poisonBuf(&buf);
            const dst: *align(16) T = @ptrCast(&buf);
            dst.* = producePair(T, val);
            std.mem.doNotOptimizeAway(&buf);
            try testing.expectEqualSlices(u8, &expected_bytes, &buf);
        }

        noinline fn subTimestamps(from_raw: i96, to_raw: i96) i96 {
            dirtyStack();
            const from = producePair(i96, from_raw);
            dirtyStack();
            const to = producePair(i96, to_raw);
            return to - from;
        }
    };

    // i96: positive, -1, and negative spanning >64 bits (upper bytes [12..16] must be 0x00 / 0xff).
    try H.expectCanonicalStore(i96, (@as(i96, 0x1234_5678) << 64) | 0x0123_4567_89ab_cdef);
    try H.expectCanonicalStore(i96, -1);
    try H.expectCanonicalStore(i96, -((@as(i96, 1) << 64) + 5));

    // u96: high bit of 96-bit value set (upper bytes [12..16] must be 0x00, never 0xff or 0xaa).
    try H.expectCanonicalStore(u96, (@as(u96, 0x89ab_cdef) << 64) | 0xfedc_ba98_7654_3210);
    try H.expectCanonicalStore(u96, 0);

    // i80: positive and negative (upper bytes [10..16] must be 0x00 / 0xff).
    try H.expectCanonicalStore(i80, (@as(i80, 0x1234) << 64) | 0x1122_3344_5566_7788);
    try H.expectCanonicalStore(i80, -1);
    try H.expectCanonicalStore(i80, -(@as(i80, 0x1234) << 64));

    // i72: positive and negative (upper bytes [9..16] must be 0x00 / 0xff).
    try H.expectCanonicalStore(i72, (@as(i72, 0x5a) << 64) | 0x1234_5678_9abc_def0);
    try H.expectCanonicalStore(i72, -1);
    try H.expectCanonicalStore(i72, -((@as(i72, 0x5a) << 64) + 1));

    // i96 subtraction across low-64-bit borrow boundaries via noinline sret producers.
    const t0: i96 = (@as(i96, 1) << 64) + 0xffff_ffff_ffff_fff0;
    const t1: i96 = (@as(i96, 2) << 64) + 0x0000_0000_0000_0010;
    try testing.expectEqual(@as(i96, 0x20), H.subTimestamps(t0, t1));
    try testing.expectEqual(@as(i96, -0x20), H.subTimestamps(t1, t0));
    try testing.expectEqual(@as(i96, (@as(i96, 1) << 64) + 10), H.subTimestamps(-((@as(i96, 1) << 64) + 5), 5));
}

test "wide 32-byte vector ops: @Vector(32, u8) xor/and/or/not/splat/bitcast/elem" {
    const H = struct {
        noinline fn xor32(a_in: *const [32]u8, b_in: *const [32]u8, out: *[32]u8) void {
            const va: @Vector(32, u8) = a_in.*;
            const vb: @Vector(32, u8) = b_in.*;
            const vx = va ^ vb;
            inline for (0..32) |i| {
                out[i] = vx[i];
            }
        }

        noinline fn andOrNotSplat32(a_in: *const [32]u8, mask_byte: u8, out: *[32]u8) void {
            const va: @Vector(32, u8) = @bitCast(a_in.*);
            const vm: @Vector(32, u8) = @splat(mask_byte);
            const vr = (~va & vm) | (va & ~vm);
            out.* = @bitCast(vr);
        }

        noinline fn xorConst32(a_in: *const [32]u8, out: *[32]u8) void {
            const k: @Vector(32, u8) = @splat(0x5c);
            const va: @Vector(32, u8) = a_in.*;
            out.* = @bitCast(va ^ k);
        }
    };

    var a: [32]u8 = undefined;
    var b: [32]u8 = undefined;
    for (0..32) |i| {
        a[i] = @truncate(i * 7 + 3);
        b[i] = @truncate(i * 13 + 0xa5);
    }

    var out: [32]u8 = undefined;
    H.xor32(&a, &b, &out);
    for (0..32) |i| {
        try testing.expectEqual(a[i] ^ b[i], out[i]);
    }

    H.andOrNotSplat32(&a, 0x0f, &out);
    for (0..32) |i| {
        try testing.expectEqual((~a[i] & 0x0f) | (a[i] & 0xf0), out[i]);
    }

    H.xorConst32(&a, &out);
    for (0..32) |i| {
        try testing.expectEqual(a[i] ^ 0x5c, out[i]);
    }
}

test "bit-packed vector const in struct preserves adjacent canary fields" {
    const BoolVecBox = struct {
        before: u64,
        v: @Vector(32, bool),
        after: u64,
    };
    const U4VecBox = struct {
        before: u64,
        v: @Vector(8, u4),
        after: u64,
    };
    const H = struct {
        noinline fn makeBoolBox(before: u64, after: u64) BoolVecBox {
            var b: BoolVecBox = .{
                .before = 0x1122_3344_5566_7788,
                .v = .{
                    true,  false, true,  false, true,  false, true,  false,
                    false, true,  false, true,  false, true,  false, true,
                    true,  true,  false, false, true,  true,  false, false,
                    false, false, true,  true,  false, false, true,  true,
                },
                .after = 0x8877_6655_4433_2211,
            };
            std.mem.doNotOptimizeAway(&b);
            b.before ^= before;
            b.after ^= after;
            return b;
        }

        noinline fn makeU4Box(before: u64, after: u64) U4VecBox {
            var b: U4VecBox = .{
                .before = 0xa5a5_5a5a_f0f0_0f0f,
                .v = .{ 1, 2, 3, 4, 5, 6, 7, 8 },
                .after = 0xdead_beef_cafe_babe,
            };
            std.mem.doNotOptimizeAway(&b);
            b.before ^= before;
            b.after ^= after;
            return b;
        }
    };

    const bb = H.makeBoolBox(0, 0);
    try testing.expectEqual(@as(u64, 0x1122_3344_5566_7788), bb.before);
    try testing.expectEqual(@as(u64, 0x8877_6655_4433_2211), bb.after);
    try testing.expectEqual(true, bb.v[0]);
    try testing.expectEqual(false, bb.v[1]);
    try testing.expectEqual(true, bb.v[31]);

    const ub = H.makeU4Box(0, 0);
    try testing.expectEqual(@as(u64, 0xa5a5_5a5a_f0f0_0f0f), ub.before);
    try testing.expectEqual(@as(u64, 0xdead_beef_cafe_babe), ub.after);
    try testing.expectEqual(@as(u4, 1), ub.v[0]);
    try testing.expectEqual(@as(u4, 8), ub.v[7]);
}

test "Phase 68: shl_sat unsigned, signed, odd-width, and wide shift amounts" {
    const H = struct {
        noinline fn shlSatU8(a: u8, b: u64) u8 {
            return a <<| b;
        }
        noinline fn shlSatU32(a: u32, b: u6) u32 {
            return a <<| b;
        }
        noinline fn shlSatU64(a: u64, b: u8) u64 {
            return a <<| b;
        }
        noinline fn shlSatU10(a: u10, b: u8) u10 {
            return a <<| b;
        }
        noinline fn shlSatI8(a: i8, b: u64) i8 {
            return a <<| b;
        }
        noinline fn shlSatI32(a: i32, b: u8) i32 {
            return a <<| b;
        }
        noinline fn shlSatI64(a: i64, b: u8) i64 {
            return a <<| b;
        }
    };

    // Unsigned u8 with wide u64 shift amount (including 256 which truncates to 0 in u8!).
    try testing.expectEqual(@as(u8, 0x15), H.shlSatU8(0x15, 0));
    try testing.expectEqual(@as(u8, 0x54), H.shlSatU8(0x15, 2));
    try testing.expectEqual(@as(u8, 0xff), H.shlSatU8(0x15, 4));
    try testing.expectEqual(@as(u8, 0), H.shlSatU8(0, 8));
    try testing.expectEqual(@as(u8, 0), H.shlSatU8(0, 256));
    try testing.expectEqual(@as(u8, 0xff), H.shlSatU8(1, 8));
    try testing.expectEqual(@as(u8, 0xff), H.shlSatU8(1, 256));

    // Unsigned u32 & u64.
    try testing.expectEqual(@as(u32, 0x8000_0000), H.shlSatU32(1, 31));
    try testing.expectEqual(@as(u32, std.math.maxInt(u32)), H.shlSatU32(1, 32));
    try testing.expectEqual(@as(u32, 0), H.shlSatU32(0, 63));
    try testing.expectEqual(@as(u64, 0x8000_0000_0000_0000), H.shlSatU64(1, 63));
    try testing.expectEqual(@as(u64, std.math.maxInt(u64)), H.shlSatU64(1, 64));
    try testing.expectEqual(@as(u64, std.math.maxInt(u64)), H.shlSatU64(3, 63));
    try testing.expectEqual(@as(u64, 0), H.shlSatU64(0, 200));

    // Odd-width unsigned u10.
    try testing.expectEqual(@as(u10, 512), H.shlSatU10(1, 9));
    try testing.expectEqual(@as(u10, 1023), H.shlSatU10(1, 10));
    try testing.expectEqual(@as(u10, 1023), H.shlSatU10(3, 9));
    try testing.expectEqual(@as(u10, 0), H.shlSatU10(0, 50));

    // Signed i8: exact min (-1 << 7 == -128), positive overflow (+127), negative overflow (-128), wide shift 256.
    try testing.expectEqual(@as(i8, -128), H.shlSatI8(-128, 0));
    try testing.expectEqual(@as(i8, -128), H.shlSatI8(-1, 7));
    try testing.expectEqual(@as(i8, 127), H.shlSatI8(1, 7));
    try testing.expectEqual(@as(i8, -128), H.shlSatI8(-2, 7));
    try testing.expectEqual(@as(i8, -128), H.shlSatI8(-1, 8));
    try testing.expectEqual(@as(i8, -128), H.shlSatI8(-1, 256));
    try testing.expectEqual(@as(i8, 127), H.shlSatI8(1, 256));
    try testing.expectEqual(@as(i8, 0), H.shlSatI8(0, 256));
    try testing.expectEqual(@as(i8, -40), H.shlSatI8(-5, 3));

    // Signed i32 & i64.
    try testing.expectEqual(@as(i32, std.math.minInt(i32)), H.shlSatI32(-1, 31));
    try testing.expectEqual(@as(i32, std.math.maxInt(i32)), H.shlSatI32(1, 31));
    try testing.expectEqual(@as(i32, std.math.minInt(i32)), H.shlSatI32(-1, 32));
    try testing.expectEqual(@as(i64, std.math.minInt(i64)), H.shlSatI64(-1, 63));
    try testing.expectEqual(@as(i64, std.math.maxInt(i64)), H.shlSatI64(1, 63));
    try testing.expectEqual(@as(i64, 0), H.shlSatI64(0, 100));
}

test "Phase 68: small/wide/bit-packed vector ops (parseInt3, HeadParser, Certificate, flate)" {
    const H = struct {
        noinline fn parseInt3(text: *const [3]u8) u10 {
            const nnn: @Vector(3, u8) = text.*;
            const zero: @Vector(3, u8) = .{ '0', '0', '0' };
            const mmm: @Vector(3, u10) = .{ 100, 10, 1 };
            return @reduce(.Add, (nnn -% zero) *% mmm);
        }

        noinline fn countCrLf16(chunk: *const [16]u8) u8 {
            const v: @Vector(16, u8) = chunk.*;
            const matches_r: @Vector(16, u1) = @bitCast(v == @as(@Vector(16, u8), @splat('\r')));
            const matches_n: @Vector(16, u1) = @bitCast(v == @as(@Vector(16, u8), @splat('\n')));
            const matches_or: @Vector(16, u8) = matches_r | matches_n;
            return @reduce(.Add, matches_or);
        }

        noinline fn parseTimeDigits(text: *const [2]u8) ?u8 {
            const V = @Vector(2, u16);
            const bytes: V = text.*;
            const zero: V = @splat('0');
            const mm: V = .{ 10, 1 };
            const d = bytes -% zero;
            if (@reduce(.Or, d > @as(V, @splat(9)))) return null;
            return @intCast(@reduce(.Add, d *% mm));
        }

        noinline fn parseYear4(text: *const [4]u8) ?u16 {
            const V = @Vector(4, u32);
            const bytes: V = text.*;
            const zero: V = @splat('0');
            const mmmm: V = .{ 1000, 100, 10, 1 };
            const d = bytes -% zero;
            if (@reduce(.Or, d > @as(V, @splat(9)))) return null;
            return @intCast(@reduce(.Add, d *% mmmm));
        }

        noinline fn maxWeighted16(freqs: *const [16]u16) u16 {
            const V = @Vector(16, u16);
            const weights: V = .{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16 };
            const encoded = freqs.* != @as(V, @splat(0));
            return @reduce(.Max, @as(V, @intFromBool(encoded)) * weights);
        }

        noinline fn dotIota16(freq_sums: [16]u16) u32 {
            return @reduce(.Add, @as(@Vector(16, u32), freq_sums) * std.simd.iota(u32, 16));
        }
    };

    try testing.expectEqual(@as(u10, 0), H.parseInt3("000"));
    try testing.expectEqual(@as(u10, 418), H.parseInt3("418"));
    try testing.expectEqual(@as(u10, 999), H.parseInt3("999"));

    try testing.expectEqual(@as(u8, 4), H.countCrLf16("GET / HTTP\r\n\r\nab"));
    try testing.expectEqual(@as(u8, 0), H.countCrLf16("0123456789abcdef"));

    try testing.expectEqual(@as(?u8, 42), H.parseTimeDigits("42"));
    try testing.expectEqual(@as(?u8, null), H.parseTimeDigits("0:"));
    try testing.expectEqual(@as(?u8, null), H.parseTimeDigits("Di"));

    try testing.expectEqual(@as(?u16, 1988), H.parseYear4("1988"));
    try testing.expectEqual(@as(?u16, 9999), H.parseYear4("9999"));
    try testing.expectEqual(@as(?u16, null), H.parseYear4("999b"));

    var freqs: [16]u16 = @splat(0);
    try testing.expectEqual(@as(u16, 0), H.maxWeighted16(&freqs));
    freqs[5] = 3;
    try testing.expectEqual(@as(u16, 6), H.maxWeighted16(&freqs));
    freqs[14] = 1;
    try testing.expectEqual(@as(u16, 15), H.maxWeighted16(&freqs));

    var sums: [16]u16 = @splat(0);
    sums[3] = 10; // 10 * 3 = 30
    sums[15] = 2; // 2 * 15 = 30
    try testing.expectEqual(@as(u32, 60), H.dotIota16(sums));
}

test "Phase 68: wide u256/u384/i256 integers (sret, load/store, bitcast, cmp)" {
    const H = struct {
        noinline fn readU256(bytes: *const [32]u8) u256 {
            return std.mem.readInt(u256, bytes, .little);
        }
        noinline fn readU384(bytes: *const [48]u8) u384 {
            return std.mem.readInt(u384, bytes, .little);
        }
        noinline fn writeU256(val: u256, out: *[32]u8) void {
            out.* = @bitCast(val);
        }
        noinline fn cmpLtU256(a: *const u256, b: *const u256) bool {
            return a.* < b.*;
        }
        noinline fn cmpLeU384(a: *const u384, b: *const u384) bool {
            return a.* <= b.*;
        }
        noinline fn cmpEqU384(a: *const u384, b: *const u384) bool {
            return a.* == b.*;
        }
        noinline fn cmpLtI256(a: *const i256, b: *const i256) bool {
            return a.* < b.*;
        }
        noinline fn ltConstU256(bytes: *const [32]u8) bool {
            const limit: u256 = (@as(u256, 1) << 200) + 0x1234;
            return readU256(bytes) < limit;
        }
    };

    var b32: [32]u8 = @splat(0);
    b32[0] = 0x33;
    b32[1] = 0x12;
    b32[25] = 0x01; // bit 200
    const v256 = H.readU256(&b32);
    var out32: [32]u8 = undefined;
    H.writeU256(v256, &out32);
    try testing.expectEqualSlices(u8, &b32, &out32);
    try testing.expect(H.ltConstU256(&b32));
    b32[0] = 0x34;
    try testing.expect(!H.ltConstU256(&b32));

    const a256: u256 = (@as(u256, 5) << 192) | 10;
    const c256: u256 = (@as(u256, 5) << 192) | 11;
    const d256: u256 = (@as(u256, 6) << 192) | 0;
    try testing.expect(H.cmpLtU256(&a256, &c256));
    try testing.expect(!H.cmpLtU256(&c256, &a256));
    try testing.expect(!H.cmpLtU256(&a256, &a256));
    try testing.expect(H.cmpLtU256(&c256, &d256));

    var b48: [48]u8 = @splat(0);
    b48[0] = 0xef;
    b48[47] = 0x80;
    const v384 = H.readU384(&b48);
    var b48_hi = b48;
    b48_hi[0] = 0xf0;
    const v384_hi = H.readU384(&b48_hi);
    try testing.expect(H.cmpEqU384(&v384, &v384));
    try testing.expect(!H.cmpEqU384(&v384, &v384_hi));
    try testing.expect(H.cmpLeU384(&v384, &v384));
    try testing.expect(H.cmpLeU384(&v384, &v384_hi));
    try testing.expect(!H.cmpLeU384(&v384_hi, &v384));

    const neg256: i256 = -1;
    const pos256: i256 = 1;
    const neg_big: i256 = -(@as(i256, 1) << 200);
    try testing.expect(H.cmpLtI256(&neg256, &pos256));
    try testing.expect(!H.cmpLtI256(&pos256, &neg256));
    try testing.expect(H.cmpLtI256(&neg_big, &neg256));
}

test "Phase 68: bit-packed vector intCast preserves lane values" {
    const H = struct {
        noinline fn u1ToU10(a: @Vector(2, u16), b: @Vector(2, u16)) [2]u10 {
            const cmp_u1: @Vector(2, u1) = @intFromBool(a > b);
            const widened: @Vector(2, u10) = cmp_u1;
            return .{ widened[0], widened[1] };
        }
        noinline fn u5ToU10(x: u5, y: u5) [2]u10 {
            const src: @Vector(2, u5) = .{ x, y };
            const dst: @Vector(2, u10) = src;
            return .{ dst[0], dst[1] };
        }
        noinline fn u10ToU16(x: u10, y: u10) [2]u16 {
            const src: @Vector(2, u10) = .{ x, y };
            const dst: @Vector(2, u16) = src;
            return .{ dst[0], dst[1] };
        }
    };

    try testing.expectEqual([2]u10{ 0, 1 }, H.u1ToU10(.{ 3, 9 }, .{ 5, 2 }));
    try testing.expectEqual([2]u10{ 1, 0 }, H.u1ToU10(.{ 9, 1 }, .{ 5, 2 }));
    try testing.expectEqual([2]u10{ 19, 27 }, H.u5ToU10(19, 27));
    try testing.expectEqual([2]u16{ 701, 1021 }, H.u10ToU16(701, 1021));
}
