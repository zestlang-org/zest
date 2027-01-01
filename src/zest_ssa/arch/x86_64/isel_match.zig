//! Pure SSA IR pattern matchers and cross-block liveness analysis for ZestSSA x86_64 ISel.
//!
//! Recognizes addressing modes (`matchMemAddr`, `matchLeaSib`, `matchStaticSymSib`),
//! direct RIP-relative symbol accesses (`matchDirectSym*`), bitmask/bit-test branches
//! (`matchBitmaskBranch*`, `matchBitTest*`, `matchBtImmBranch`), BMI1/BMI2 idioms
//! (`matchBzhi`, `matchBextr`, `matchBmi1Bls`, `matchAndn`), FP min/max selects,
//! small/wide memcpy & memset patterns, and cross-block effective-operand liveness.

const std = @import("std");
const Allocator = std.mem.Allocator;

const ir = @import("../../ir.zig");
const cfg_mod = @import("../../cfg.zig");
const mach = @import("../../mach.zig");
const func_cache = @import("../../func_cache.zig");
const isel_ops = @import("isel_ops.zig");

const Func = ir.Func;
const InstId = ir.InstId;
const BlockId = ir.BlockId;
const ScalarType = ir.ScalarType;
const ICmpCond = ir.ICmpCond;
const FCmpCond = ir.FCmpCond;
const VReg = mach.VReg;
const X86Op = isel_ops.X86Op;
const BitModKind = isel_ops.BitModKind;
const IselOptions = isel_ops.IselOptions;
const scalarRegClass = isel_ops.scalarRegClass;
const scalarByteSize = isel_ops.scalarByteSize;
const fitsI32 = isel_ops.fitsI32;

pub const AsciiMovemaskMatch = struct {
    vec_id: InstId,
    /// `.eq` tests `[v]pmovmskb(vec) == 0` (all bytes `< 128`); `.ne` tests `!= 0` (any byte `>= 128`).
    cond: ICmpCond,
};

/// Matches an unsigned byte-range `icmp` comparing `vreduce .umax .i8 v` against the ASCII
/// sign-bit boundary (`< 128`, `<= 127`, `>= 128`, `> 127`, or commuted forms), lowering to
/// a single `[v]pmovmskb` + zero test instead of a horizontal max reduction.
pub fn matchAsciiVreduceCmp(func: *const Func, ci: *const ir.Inst, opts: IselOptions) ?AsciiMovemaskMatch {
    if (ci.op != .icmp) return null;
    const a = ci.data.icmp.a;
    const b = ci.data.icmp.b;
    const a_inst = func.instConst(a);
    const b_inst = func.instConst(b);

    var eff_cond = ci.data.icmp.cond;
    const vred_inst: *const ir.Inst = if (a_inst.op == .vreduce)
        a_inst
    else if (b_inst.op == .vreduce) blk: {
        eff_cond = eff_cond.swap();
        break :blk b_inst;
    } else return null;
    const c_id: InstId = if (a_inst.op == .vreduce) b else a;
    const c_inst = func.instConst(c_id);
    if (c_inst.op != .iconst or c_inst.ty != .i8) return null;

    const vr = vred_inst.data.vred;
    if (vr.op != .umax or vr.elem != .i8) return null;
    const vec_ty = func.instConst(vr.a).ty;
    if (vec_ty == .v256 and !opts.has_avx2) return null;
    if (vec_ty != .v128 and vec_ty != .v256) return null;

    const imm = c_inst.data.imm64;
    const out_cond: ICmpCond = switch (eff_cond) {
        .ult => if (imm == 128) .eq else return null,
        .ule => if (imm == 127) .eq else return null,
        .uge => if (imm == 128) .ne else return null,
        .ugt => if (imm == 127) .ne else return null,
        else => return null,
    };
    return .{ .vec_id = vr.a, .cond = out_cond };
}

pub const SmallZeroMemsetMatch = struct {
    len: u32,
    addr: MemAddrMatch,
};

pub const SmallConstMemcpyMatch = struct {
    len: u32,
    dst_addr: MemAddrMatch,
    src_addr: MemAddrMatch,
};

pub fn memAddrDispFits(addr: MemAddrMatch, len: u32) bool {
    if (len == 0) return true;
    const base_disp: i32 = switch (addr) {
        .stack => |st| st.disp,
        .stack_sib => |s| s.disp,
        .sib => |s| s.disp,
        .reg_disp => |rd| rd.disp,
        .reg => 0,
    };
    const end_disp = std.math.add(i32, base_disp, @intCast(len)) catch return false;
    if (addr == .stack_sib and (end_disp < -(1 << 24) or end_disp > (1 << 24))) return false;
    return true;
}

/// Returns `{ .len, .dst_addr, .src_addr }` when `inst` is a non-volatile, non-atomic
/// `.memcpy` with constant length `0 <= len <= 256` and valid `i32` displacement ranges
/// on both source and destination — eligible for fast inline unaligned chunked copy
/// (`32B` AVX2 / `16B` SSE2 / `8/4/2/1B` GP) instead of `rep movsb`.
pub fn matchSmallConstMemcpy(func: *const Func, inst: *const ir.Inst, use_counts: []const u32) ?SmallConstMemcpyMatch {
    if (inst.op != .memcpy) return null;
    if (inst.data.mem_op.flags.is_volatile or inst.data.mem_op.flags.is_atomic) return null;
    const len_i = func.instConst(inst.data.mem_op.len);
    if (len_i.op != .iconst or len_i.data.imm64 > 256) return null;
    const len: u32 = @intCast(len_i.data.imm64);
    const dst_addr = matchMemAddr(func, inst.data.mem_op.dst, 0, use_counts);
    const src_addr = matchMemAddr(func, inst.data.mem_op.src_or_byte, 0, use_counts);
    if (!memAddrDispFits(dst_addr, len) or !memAddrDispFits(src_addr, len)) return null;
    return .{ .len = len, .dst_addr = dst_addr, .src_addr = src_addr };
}

/// Returns `{ .len, .dst_addr, .src_addr }` when `inst` is a non-volatile, non-atomic
/// `.memmove` with constant length `0 <= len <= 32` and valid `i32` displacement ranges
/// on both source and destination — eligible for overlap-safe inline lowering that loads
/// ALL source chunks into registers before issuing ANY destination store.
pub fn matchSmallConstMemmove(func: *const Func, inst: *const ir.Inst, use_counts: []const u32) ?SmallConstMemcpyMatch {
    if (inst.op != .memmove) return null;
    if (inst.data.mem_op.flags.is_volatile or inst.data.mem_op.flags.is_atomic) return null;
    const len_i = func.instConst(inst.data.mem_op.len);
    if (len_i.op != .iconst or len_i.data.imm64 > 32) return null;
    const len: u32 = @intCast(len_i.data.imm64);
    const dst_addr = matchMemAddr(func, inst.data.mem_op.dst, 0, use_counts);
    const src_addr = matchMemAddr(func, inst.data.mem_op.src_or_byte, 0, use_counts);
    if (!memAddrDispFits(dst_addr, len) or !memAddrDispFits(src_addr, len)) return null;
    return .{ .len = len, .dst_addr = dst_addr, .src_addr = src_addr };
}

/// Returns `{ .len, .addr }` when `inst` is a non-volatile, non-atomic `.memset` with
/// constant byte `0`, constant length `0 <= len <= 256`, and displacement range that fits
/// in signed `i32` — eligible for fast inline unaligned zero-store lowering instead of
/// `rep stosb`. Shared by both `DemandHelper` and `lowerInst` so demand marking and
/// lowering can never diverge.
pub fn matchSmallZeroMemset(func: *const Func, inst: *const ir.Inst, use_counts: []const u32) ?SmallZeroMemsetMatch {
    if (inst.op != .memset) return null;
    if (inst.data.mem_op.flags.is_volatile or inst.data.mem_op.flags.is_atomic) return null;
    const byte_i = func.instConst(inst.data.mem_op.src_or_byte);
    const len_i = func.instConst(inst.data.mem_op.len);
    if (byte_i.op != .iconst or (byte_i.data.imm64 & 0xff) != 0) return null;
    if (len_i.op != .iconst or len_i.data.imm64 > 256) return null;
    const len: u32 = @intCast(len_i.data.imm64);
    const addr = matchMemAddr(func, inst.data.mem_op.dst, 0, use_counts);
    if (len > 0) {
        const base_disp: i32 = switch (addr) {
            .stack => |st| st.disp,
            .stack_sib => |s| s.disp,
            .sib => |s| s.disp,
            .reg_disp => |rd| rd.disp,
            .reg => 0,
        };
        const end_disp = std.math.add(i32, base_disp, @intCast(len)) catch return null;
        if (addr == .stack_sib and (end_disp < -(1 << 24) or end_disp > (1 << 24))) return null;
    }
    return .{ .len = len, .addr = addr };
}

/// Matches a non-volatile, non-atomic variable-length `.memcpy` (lowered to GP-only
/// `rep_movsq_fast`: 0..64B overlapping scalar loads/stores + `> 64B` overlapping-tail
/// `rep movsq`, zero `rep movsb` microcode stalls and zero caller-saved call clobbers).
pub fn matchVarMemcpy(func: *const Func, inst: *const ir.Inst) bool {
    if (inst.op != .memcpy) return false;
    if (inst.data.mem_op.flags.is_volatile or inst.data.mem_op.flags.is_atomic) return false;
    const len_i = func.instConst(inst.data.mem_op.len);
    return len_i.op != .iconst;
}

/// Returns true when lowering a `.memcpy` via a 5-byte C ABI `call memcpy` is legal and
/// profitable: hosted SSE2+ target, function already has calls, no error-return tracing,
/// non-volatile/non-atomic, and not inside `compiler_rt`'s own `memcpy`.
///
/// Dynamic-length copies in non-leaf functions stay on the inline GP-only `rep_movsq_fast`
/// fast path only when `dyn_memcpy_count <= 1` (single hot site like `internal_putbytes` /
/// `pstrdup`) or when the site is inside a loop and `dyn_memcpy_count <= 2`; multi-site
/// non-leaf functions (`>= 2` non-loop sites or `>= 3` sites total) and non-FSRM `> 256B`
/// constant copies keep compact 5B `call memcpy` to keep hot `.text` compact for L1i.
pub fn canEmitCallMemcpy(
    func: *const Func,
    inst: *const ir.Inst,
    opts: IselOptions,
    func_has_calls: bool,
    dyn_memcpy_count: u32,
    in_loop: bool,
) bool {
    if (!func_has_calls or !opts.has_sse2 or opts.any_error_tracing) return false;
    if (inst.data.mem_op.flags.is_volatile or inst.data.mem_op.flags.is_atomic) return false;
    if (func_cache.isMemcpySelfName(func.name)) return false;
    if (matchVarMemcpy(func, inst)) {
        if (dyn_memcpy_count <= 1) return false;
        if (in_loop and dyn_memcpy_count <= 2) return false;
        return true;
    }
    if (opts.has_fsrm and func.instConst(inst.data.mem_op.len).op == .iconst) return false;
    return true;
}

/// Recognizes the rounded-up aligned-stride byte count emitted by `licm.recognizeZeroFillLoops`
/// (`((diff - 1) & ~(stride - 1)) + stride`, optionally wrapped in a `select` for unguarded
/// loops) so multi-site zero-fill functions prefer keeping the hot aligned loop-idiom site on
/// inline `rep_stosq_zero` while lowering secondary fallback sites to compact `call_memset`.
pub fn isAlignedZeroFillLen(func: *const Func, len_id: InstId) bool {
    var cur = func.instConst(len_id);
    if (cur.op == .select) {
        const t = func.instConst(cur.data.select.t);
        if (t.op == .add) {
            cur = t;
        } else {
            cur = func.instConst(cur.data.select.f);
        }
    }
    if (cur.op != .add) return false;
    const rhs = func.instConst(cur.data.bin.b);
    if (rhs.op != .iconst) return false;
    const stride = rhs.data.imm64;
    if (stride != 2 and stride != 4 and stride != 8) return false;
    const lhs = func.instConst(cur.data.bin.a);
    if (lhs.op != .bit_and) return false;
    const mask_i = func.instConst(lhs.data.bin.b);
    return mask_i.op == .iconst and (mask_i.data.imm64 & (stride - 1)) == 0;
}

/// Returns true when lowering a `.memset` via a 5-byte C ABI `call memset` (or sibling
/// `tail_call_memset`) is legal and profitable: hosted SSE2+ target, non-leaf function,
/// no error-return tracing, non-volatile/non-atomic, and not `compiler_rt`'s own `memset`.
///
/// The single chosen hot non-cold variable-length zero fill (`hot_var_zero_memset`) stays on
/// inline GP-only `rep_stosq_zero`, while cold blocks and secondary fallback sites (such as
/// unaligned/`> 1024B` fallbacks in `palloc0` and `MemoryContextAllocZero`) use compact 5B
/// `call_memset` / `tail_call_memset` to halve `.text` size without hurting the hot path.
pub fn canEmitCallMemset(
    func: *const Func,
    iid: InstId,
    inst: *const ir.Inst,
    opts: IselOptions,
    func_has_calls: bool,
    hot_var_zero_memset: InstId,
) bool {
    if (!func_has_calls or !opts.has_sse2 or opts.any_error_tracing) return false;
    if (inst.data.mem_op.flags.is_volatile or inst.data.mem_op.flags.is_atomic) return false;
    if (func_cache.isMemsetSelfName(func.name)) return false;
    if (matchVarZeroMemset(func, inst)) {
        const blk_is_cold = inst.block != .none and func.blockConst(inst.block).is_cold;
        if (!blk_is_cold and iid == hot_var_zero_memset) return false;
        return true;
    }
    const len_i = func.instConst(inst.data.mem_op.len);
    if (len_i.op == .iconst and len_i.data.imm64 <= 256) return false;
    return true;
}

/// Matches a non-volatile, non-atomic `.memset` with constant byte `0` and constant
/// length `len > 256` (lowered to `rep_stosq` + `stosd/w/b` tail, 8x fewer iterations
/// than `rep_stosb` and 100% GP-only).
pub fn matchWideConstZeroMemset(func: *const Func, inst: *const ir.Inst) ?u64 {
    if (inst.op != .memset) return null;
    if (inst.data.mem_op.flags.is_volatile or inst.data.mem_op.flags.is_atomic) return null;
    const byte_i = func.instConst(inst.data.mem_op.src_or_byte);
    const len_i = func.instConst(inst.data.mem_op.len);
    if (byte_i.op != .iconst or (byte_i.data.imm64 & 0xff) != 0) return null;
    if (len_i.op != .iconst or len_i.data.imm64 <= 256) return null;
    return len_i.data.imm64;
}

/// Matches a non-volatile, non-atomic variable-length `.memset` with constant byte `0`
/// (lowered to fast 0..64B overlapping GP stores + `> 64B` overlapping-tail `rep stosq`
/// with zero `rep stosb` microcode stalls, 100% GP-only).
pub fn matchVarZeroMemset(func: *const Func, inst: *const ir.Inst) bool {
    if (inst.op != .memset) return false;
    if (inst.data.mem_op.flags.is_volatile or inst.data.mem_op.flags.is_atomic) return false;
    const byte_i = func.instConst(inst.data.mem_op.src_or_byte);
    if (byte_i.op != .iconst or (byte_i.data.imm64 & 0xff) != 0) return false;
    const len_i = func.instConst(inst.data.mem_op.len);
    return len_i.op != .iconst;
}

/// Matches a non-volatile, non-atomic variable-length `.memset` with an arbitrary
/// (runtime or non-zero constant) fill byte when `canEmitCallMemset` is unavailable
/// (leaf functions, `-sse2`, error-traced, or `compiler_rt.memset`). Lowers to
/// `rep_stosq_var`, which broadcasts `al` across all 8 lanes of `rax` and shares the
/// fast overlapping GP-store + zero-`rep stosb` `rep stosq` body.
pub fn matchVarNonZeroMemset(func: *const Func, inst: *const ir.Inst) bool {
    if (inst.op != .memset) return false;
    if (inst.data.mem_op.flags.is_volatile or inst.data.mem_op.flags.is_atomic) return false;
    const len_i = func.instConst(inst.data.mem_op.len);
    return len_i.op != .iconst;
}

pub const BitmaskBranchMatch = struct {
    diff: InstId,
    mask: InstId,
    span: i32,
    byte_size: u8,
};

/// Matches a 64-bit bitmask membership test feeding `br_if`:
///   `and(icmp_ule(d, span), icmp_ne(and(shr_u(mask, d [or d & 63]), 1), 0))`
/// (with `span <= 63`, `d` of type `.i64`/`.i32`, `mask` of type `.i64`, and either operand order).
/// Lowers directly to `cmp d, span; ja else_bb; bt mask, d; jc then_bb; jmp else_bb`.
pub fn matchBitmaskBranch(func: *const Func, cond_id: InstId) ?BitmaskBranchMatch {
    const cond = func.instConst(cond_id);
    if (cond.op != .bit_and or cond.ty != .i1) return null;
    return matchBitmaskBranchOrdered(func, cond.data.bin.a, cond.data.bin.b) orelse
        matchBitmaskBranchOrdered(func, cond.data.bin.b, cond.data.bin.a);
}

pub fn matchBitmaskBranchOrdered(func: *const Func, range_id: InstId, bit_id: InstId) ?BitmaskBranchMatch {
    // 1. Match `in_range = icmp .ule (d, span)` or `icmp .ult (d, span + 1)` with `span <= 63`.
    const ri = func.instConst(range_id);
    if (ri.op != .icmp) return null;
    var rcond = ri.data.icmp.cond;
    var diff_id = ri.data.icmp.a;
    var lim_id = ri.data.icmp.b;
    if (func.instConst(diff_id).op == .iconst and func.instConst(lim_id).op != .iconst) {
        std.mem.swap(InstId, &diff_id, &lim_id);
        rcond = rcond.swap();
    }
    const lim_i = func.instConst(lim_id);
    if (lim_i.op != .iconst) return null;
    const span_u: u64 = switch (rcond) {
        .ule => lim_i.data.imm64,
        .ult => if (lim_i.data.imm64 > 0) lim_i.data.imm64 - 1 else return null,
        else => return null,
    };
    if (span_u > 127) return null;

    const diff_ty = func.instConst(diff_id).ty;
    const bs: u8 = switch (diff_ty) {
        .i64 => 8,
        .i32 => 4,
        else => return null,
    };

    // 2. Match `bit_set = ((shr_u(mask, sh_amt) & 1) != 0)` (or `== 1`, or `trunc(.i1, shr_u)`).
    const bi = func.instConst(bit_id);
    const shifted_id: InstId = switch (bi.op) {
        .trunc => if (bi.ty == .i1) bi.data.un.a else return null,
        .icmp => blk: {
            var bc = bi.data.icmp.cond;
            var lhs = bi.data.icmp.a;
            var rhs = bi.data.icmp.b;
            if (func.instConst(lhs).op == .iconst and func.instConst(rhs).op != .iconst) {
                std.mem.swap(InstId, &lhs, &rhs);
                bc = bc.swap();
            }
            const rhs_i = func.instConst(rhs);
            if (rhs_i.op != .iconst) return null;
            const is_bit_nonzero = (bc == .ne and rhs_i.data.imm64 == 0) or (bc == .eq and rhs_i.data.imm64 == 1);
            if (!is_bit_nonzero) return null;
            const lhs_i = func.instConst(lhs);
            if (lhs_i.op != .bit_and) return null;
            const ba_a = func.instConst(lhs_i.data.bin.a);
            const ba_b = func.instConst(lhs_i.data.bin.b);
            if (ba_b.op == .iconst and ba_b.data.imm64 == 1) break :blk lhs_i.data.bin.a;
            if (ba_a.op == .iconst and ba_a.data.imm64 == 1) break :blk lhs_i.data.bin.b;
            return null;
        },
        else => return null,
    };

    const sh_i = func.instConst(shifted_id);
    if (sh_i.op != .shr_u or sh_i.ty != .i64) return null;
    const mask_id = sh_i.data.bin.a;
    if (func.instConst(mask_id).ty != .i64) return null;

    // 3. Verify `sh_amt` is `diff_id`, `diff_id & 63`, or `zext(.i64, diff_id) [& 63]`.
    // When `sh_amt` is explicitly masked with `& 63`, register-register `bt r64, r64`
    // (which takes bit index mod 64) matches IR semantics for spans up to 127 (enabling
    // 128-bit split bitmasks where `mask_id = select(x < 64, lo_mask, hi_mask)`).
    var amt_id = sh_i.data.bin.b;
    var had_mod64_mask = false;
    const amt_i = func.instConst(amt_id);
    if (amt_i.op == .bit_and) {
        const aa = func.instConst(amt_i.data.bin.a);
        const ab = func.instConst(amt_i.data.bin.b);
        if (ab.op == .iconst and ab.data.imm64 == 63) {
            amt_id = amt_i.data.bin.a;
            had_mod64_mask = true;
        } else if (aa.op == .iconst and aa.data.imm64 == 63) {
            amt_id = amt_i.data.bin.b;
            had_mod64_mask = true;
        }
    }
    if (span_u > 63 and !had_mod64_mask) return null;
    const amt_unwrapped = func.instConst(amt_id);
    if (amt_id != diff_id) {
        if (!(amt_unwrapped.op == .zext and amt_unwrapped.data.un.a == diff_id)) return null;
    }

    return .{
        .diff = diff_id,
        .mask = mask_id,
        .span = @intCast(span_u),
        .byte_size = bs,
    };
}

/// Compact cross-block SSA liveness (`live_out` per block) for commutative 2-address
/// `swap_tied` operand selection.
///
/// Why: Global `use_counts[a] > 1` misclassifies loop-carried accumulators used in sibling
/// branches (e.g. `hash` in `scanJsonFnv1a` used in `bb_quote`/`bb_bs` yet completely dead
/// after `hash ^ ch` in `bb_norm`), tying `dst` to `ch` and emitting 2 redundant `mov`s per
/// iteration. Tracking only cross-block SSA values keeps the bitset tiny (typically 1-2 `u64`
/// words per block) and resolves `live_out` cleanly in reverse-RPO fixed-point passes.
pub const CrossBlockLiveness = struct {
    /// Maps `InstId.index()` -> compact bit index in `[0, num_cross)`, or `NONE` if block-local.
    inst_to_bit: []u32 = &.{},
    /// Flat `num_blocks * words_per_block` bitset storing `live_out[bid]`.
    live_out: []u64 = &.{},
    words_per_block: usize = 0,
    /// False only if a pathological mega-CFG exceeded `MAX_WORDS` and fell back.
    valid: bool = false,

    const NONE: u32 = std.math.maxInt(u32);
    const MAX_WORDS: usize = 262_144;

    pub fn deinit(self: *CrossBlockLiveness, gpa: Allocator) void {
        if (self.inst_to_bit.len > 0) gpa.free(self.inst_to_bit);
        if (self.live_out.len > 0) gpa.free(self.live_out);
    }

    pub inline fn isLiveOut(self: *const CrossBlockLiveness, bid: BlockId, id: InstId) bool {
        if (!self.valid or self.words_per_block == 0) return false;
        const bit = self.inst_to_bit[id.index()];
        if (bit == NONE) return false;
        const w = bid.index() * self.words_per_block + (bit >> 6);
        return (self.live_out[w] & (@as(u64, 1) << @intCast(bit & 63))) != 0;
    }
};

pub const RmwStoreInfo = struct {
    ld: InstId = .none,
    alu: InstId = .none,
    rhs: InstId = .none,
};

/// Matched memory-immediate compare-branch (`cmp $imm, [mem]; jcc`) recorded per fused
/// `icmp` instruction so `DemandHelper`, `forEachEffectiveOperand`, VReg allocation, and
/// `lowerInst` share a single source of truth.
///
/// Invariants:
/// - When `ld != .none`, `ld` is a single-use, non-volatile, non-atomic `.load` in the same
///   block as the terminating `br_if`, with zero intervening barriers.
/// - When `ext != .none`, `ext` is a single-use `.zext`/`.sext` of `ld`, `byte_size` is `ld`'s
///   narrow width, `cond` is already converted to unsigned for `.zext`, and `imm32` is proven
///   in-range without truncation.
pub const BrIfMemImm = struct {
    ld: InstId = .none,
    ext: InstId = .none,
    bit_and: InstId = .none,
    is_bit_test: bool = false,
    cond: ICmpCond = .eq,
    byte_size: u8 = 0,
    imm32: i32 = 0,
};

/// Returns the signed 32-bit immediate if `val_id` can be stored directly via x86_64
/// `movb/movw/movl/movq $imm32, [mem]` (handles integer `.iconst` and `int_to_ptr(.iconst)`
/// such as `null`). Returns `null` for float/vector values or 64-bit immediates outside `i32`.
pub fn storeImm32(func: *const Func, val_id: InstId) ?i32 {
    const vi = func.instConst(val_id);
    if (vi.op == .iconst) {
        const bs = scalarByteSize(vi.ty) orelse return null;
        return fitsI32(vi.data.imm64, bs);
    }
    if (vi.op == .int_to_ptr) {
        const inner = func.instConst(vi.data.un.a);
        if (inner.op == .iconst) return fitsI32(inner.data.imm64, 8);
    }
    return null;
}

pub const DirectSymLoad = struct {
    sym_kind: ir.SymKind,
    sym_id: u32,
    disp: i32,
};

/// Matches a direct GP load from a static global symbol (`load(sym_addr)` or
/// `load(ptr_add(sym_addr, disp32))`) for single-instruction `mov sym(%rip), dst` (`load_rip`).
///
/// Soundness against `src/codegen/x86_64/Emit.zig`:
/// - For non-extern `.nav` and `.uav`: safe for all GP scalar widths `bs in {1,2,4,8}` and
///   signed displacements within `[-16 MiB, +16 MiB]`.
/// - For `is_extern` `.nav`:
///   - When `allow_extern_narrow` is true (non-PIC ELF `!mod.pic`), `Emit.zig` lowers
///     non-indexed symbol loads (including `is_extern`) directly via `R_X86_64_PC32`,
///     so narrow `<8B` accesses and displacements within `[-16 MiB, +16 MiB]` are valid.
///   - Otherwise (ELF PIC, Mach-O, COFF DLL-import), `Emit.zig` expands `mov dst, [nav]` to
///     `mov dst, [rip+nav@GOTPCREL]; mov dst, [dst]`, which requires `bs == 8` and `disp == 0`.
pub fn matchDirectSymLoad(func: *const Func, ptr_id: InstId, base_off: i32, bs: u8, allow_extern_narrow: bool) ?DirectSymLoad {
    if (bs != 1 and bs != 2 and bs != 4 and bs != 8) return null;
    const max_disp: i32 = 1 << 24;
    var cur = func.instConst(ptr_id);
    var total_disp: i32 = base_off;
    if (cur.op == .ptr_add) {
        const off_i = func.instConst(cur.data.bin.b);
        if (off_i.op != .iconst) return null;
        const d = fitsI32(off_i.data.imm64, 8) orelse return null;
        total_disp = std.math.add(i32, total_disp, d) catch return null;
        cur = func.instConst(cur.data.bin.a);
    }
    if (cur.op != .sym_addr) return null;
    if (total_disp < -max_disp or total_disp > max_disp) return null;
    switch (cur.data.sym.kind) {
        .uav => return .{ .sym_kind = .uav, .sym_id = cur.data.sym.id, .disp = total_disp },
        .nav => {
            if (cur.data.sym.is_extern and !allow_extern_narrow) {
                if (bs != 8 or total_disp != 0) return null;
            }
            return .{ .sym_kind = .nav, .sym_id = cur.data.sym.id, .disp = total_disp };
        },
        else => return null,
    }
}

/// Matches a direct GP store to a `.nav` global (`store(sym_addr, v)` or
/// `store(ptr_add(sym_addr, disp32), v)`). Rejects `.uav` (immutable).
/// Allows `is_extern` only when `allow_extern` is true (non-PIC ELF `!mod.pic`), where
/// `Emit.zig` emits direct `R_X86_64_PC32` RIP-relative stores; under PIC,
/// `mov ..., sym@GOTPCREL(%rip)` would overwrite the GOT slot!
pub fn matchDirectSymStore(func: *const Func, ptr_id: InstId, base_off: i32, bs: u8, allow_extern: bool) ?DirectSymLoad {
    if (bs != 1 and bs != 2 and bs != 4 and bs != 8) return null;
    const max_disp: i32 = 1 << 24;
    var cur = func.instConst(ptr_id);
    var total_disp: i32 = base_off;
    if (cur.op == .ptr_add) {
        const off_i = func.instConst(cur.data.bin.b);
        if (off_i.op != .iconst) return null;
        const d = fitsI32(off_i.data.imm64, 8) orelse return null;
        total_disp = std.math.add(i32, total_disp, d) catch return null;
        cur = func.instConst(cur.data.bin.a);
    }
    if (cur.op != .sym_addr) return null;
    if (total_disp < -max_disp or total_disp > max_disp) return null;
    if (cur.data.sym.kind != .nav) return null;
    if (cur.data.sym.is_extern and !allow_extern) return null;
    return .{ .sym_kind = .nav, .sym_id = cur.data.sym.id, .disp = total_disp };
}

/// Matches a direct `cmp $imm, sym(%rip)` target (`.nav` or `.uav`).
/// Allows `is_extern` only when `allow_extern` is true (non-PIC ELF `!mod.pic`), where
/// `Emit.zig` emits direct `R_X86_64_PC32` RIP-relative compares; under PIC, `Emit.zig`
/// only expands `.mov` through the GOT, not `.cmp`.
pub fn matchDirectSymCmpImm(func: *const Func, ptr_id: InstId, base_off: i32, bs: u8, allow_extern: bool) ?DirectSymLoad {
    if (bs != 1 and bs != 2 and bs != 4 and bs != 8) return null;
    const max_disp: i32 = 1 << 24;
    var cur = func.instConst(ptr_id);
    var total_disp: i32 = base_off;
    if (cur.op == .ptr_add) {
        const off_i = func.instConst(cur.data.bin.b);
        if (off_i.op != .iconst) return null;
        const d = fitsI32(off_i.data.imm64, 8) orelse return null;
        total_disp = std.math.add(i32, total_disp, d) catch return null;
        cur = func.instConst(cur.data.bin.a);
    }
    if (cur.op != .sym_addr) return null;
    if (total_disp < -max_disp or total_disp > max_disp) return null;
    return switch (cur.data.sym.kind) {
        .uav => .{ .sym_kind = .uav, .sym_id = cur.data.sym.id, .disp = total_disp },
        .nav => if (!cur.data.sym.is_extern or allow_extern)
            .{ .sym_kind = .nav, .sym_id = cur.data.sym.id, .disp = total_disp }
        else
            null,
        else => null,
    };
}

/// Returns `true` iff `ld` will lower via `load_rip` as an unextended `movb`/`movw`
/// (PIC/Mach-O/COFF narrow symbol load where `Emit.zig` only permits `.mov`, not `.movzx`),
/// meaning subsequent `zext(ld)` MUST NOT elide its zero-extension!
pub fn isUnextLoadRip(func: *const Func, ld: *const ir.Inst, opts: IselOptions) bool {
    if (ld.op != .load) return false;
    const bs = scalarByteSize(ld.ty) orelse return false;
    const allow_direct = opts.allowDirectSymPc32();
    if (bs >= 4 or allow_direct) return false;
    return matchDirectSymLoad(func, ld.data.load.ptr, ld.data.load.off, bs, allow_direct) != null;
}

/// Matches `icmp(.eq/.ne, bit_and(load [mem] | zext(load [mem]), iconst mask), 0)`
/// (in either operand order, single-use `bit_and`, `load`, and optional `zext`) for fused
/// `testb/testw/testl/testq $imm, [mem]; jz/jnz` (`br_if_test_mem_imm` / `br_if_test_sib_imm`).
pub fn matchBrIfTestMemImmCandidate(
    func: *const Func,
    ci: *const ir.Inst,
    bid: BlockId,
    use_counts: []const u32,
) ?BrIfMemImm {
    if (ci.op != .icmp) return null;
    if (ci.data.icmp.cond != .eq and ci.data.icmp.cond != .ne) return null;
    const a_id = ci.data.icmp.a;
    const b_id = ci.data.icmp.b;
    const and_id = blk_z: {
        const bi = func.instConst(b_id);
        if (bi.op == .iconst and bi.data.imm64 == 0) break :blk_z a_id;
        const ai = func.instConst(a_id);
        if (ai.op == .iconst and ai.data.imm64 == 0) break :blk_z b_id;
        return null;
    };
    const and_inst = func.instConst(and_id);
    if (and_inst.op != .bit_and or and_inst.block != bid or use_counts[and_id.index()] != 1) return null;
    if (and_inst.ty == .i1 or scalarRegClass(and_inst.ty) != .gp) return null;

    const src_id, const mask_raw = blk_m: {
        const mb = func.instConst(and_inst.data.bin.b);
        if (mb.op == .iconst) break :blk_m .{ and_inst.data.bin.a, mb.data.imm64 };
        const ma = func.instConst(and_inst.data.bin.a);
        if (ma.op == .iconst) break :blk_m .{ and_inst.data.bin.b, ma.data.imm64 };
        return null;
    };
    const src_inst = func.instConst(src_id);
    if (src_inst.block != bid or use_counts[src_id.index()] != 1) return null;

    const ld_id: InstId, const ext_id: InstId = if (src_inst.op == .load)
        .{ src_id, .none }
    else if (src_inst.op == .zext) blk_ext: {
        const inner_id = src_inst.data.un.a;
        const inner = func.instConst(inner_id);
        if (inner.op != .load or inner.block != bid or use_counts[inner_id.index()] != 1) return null;
        break :blk_ext .{ inner_id, src_id };
    } else return null;

    const ld = func.instConst(ld_id);
    if (ld.ty == .i1 or scalarRegClass(ld.ty) != .gp) return null;
    if (ld.data.load.flags.is_volatile or ld.data.load.flags.is_atomic) return null;
    const ld_bs = scalarByteSize(ld.ty) orelse return null;
    const ld_bits: u7 = @as(u7, @intCast(ld_bs)) * 8;
    const ld_mask: u64 = if (ld_bits == 64) std.math.maxInt(u64) else (@as(u64, 1) << @intCast(ld_bits)) - 1;
    // Since optional `ext` is strictly `.zext`, high bits above `ld_bits` are guaranteed 0.
    const eff_mask = mask_raw & ld_mask;
    if (eff_mask == 0) return null;

    if (ld_bs <= 4) {
        return .{
            .ld = ld_id,
            .ext = ext_id,
            .bit_and = and_id,
            .is_bit_test = true,
            .cond = ci.data.icmp.cond,
            .byte_size = ld_bs,
            .imm32 = @bitCast(@as(u32, @truncate(eff_mask))),
        };
    }
    // 64-bit load on little-endian x86_64: if upper 32 mask bits are 0, test low 32 bits (`testl`).
    if ((eff_mask >> 32) == 0) {
        return .{
            .ld = ld_id,
            .ext = ext_id,
            .bit_and = and_id,
            .is_bit_test = true,
            .cond = ci.data.icmp.cond,
            .byte_size = 4,
            .imm32 = @bitCast(@as(u32, @truncate(eff_mask))),
        };
    }
    const imm32 = fitsI32(eff_mask, 8) orelse return null;
    return .{
        .ld = ld_id,
        .ext = ext_id,
        .bit_and = and_id,
        .is_bit_test = true,
        .cond = ci.data.icmp.cond,
        .byte_size = 8,
        .imm32 = imm32,
    };
}

/// Returns `true` iff `blk_insts` contains zero memory-writing, synchronizing, volatile,
/// atomic, TLS-call, or potentially trapping instructions strictly between `cand_id` and `end_idx`.
pub fn isBarrierFreeBetween(func: *const Func, blk_insts: []const InstId, cand_id: InstId, end_idx: usize) bool {
    var cand_pos: ?usize = null;
    for (blk_insts[0..end_idx], 0..) |bi_id, bi_idx| {
        if (bi_id == cand_id) {
            cand_pos = bi_idx;
            break;
        }
    }
    const pos = cand_pos orelse return false;
    for (blk_insts[pos + 1 .. end_idx]) |mid_id| {
        const mid = func.instConst(mid_id);
        const t = mid.op.traits();
        if (t.may_trap or t.is_terminator) return false;
        switch (mid.memEffect()) {
            .none, .read => {},
            .write, .barrier => return false,
        }
    }
    return true;
}

/// Extracts raw `iconst` immediate (unwrapping `int_to_ptr(iconst)`), if any.
pub fn rawConstU64(func: *const Func, id: InstId) ?u64 {
    var inst = func.instConst(id);
    if (inst.op == .int_to_ptr) inst = func.instConst(inst.data.un.a);
    if (inst.op != .iconst) return null;
    return inst.data.imm64;
}

/// Matches `icmp(load [mem] | zext/sext(load [mem]), iconst)` (in either operand order)
/// for fused x86 `cmp $imm, [mem]; jcc` lowering (`br_if_icmp_mem_imm` / `br_if_icmp_sib_imm`).
///
/// Soundness:
/// - For `zext(narrow_load)` compared against `imm`: narrows ONLY when `imm` masked to
///   the wide type fits in `[0, 2^(8*ld_bs) - 1]` (never truncating e.g. `zext(u8) == 300`),
///   and converts signed predicates (`.slt`/`.sle`/`.sgt`/`.sge`) to unsigned equivalents
///   because both `zext(narrow_load)` and `imm` are non-negative in the wide type.
/// - For `sext(narrow_load)` compared against `imm`: narrows ONLY for `.eq`/`.ne`/signed
///   predicates when sign-extended `imm` fits in `[-2^(8*ld_bs-1), 2^(8*ld_bs-1)-1]`.
pub fn matchBrIfMemImmCandidate(
    func: *const Func,
    ci: *const ir.Inst,
    bid: BlockId,
    use_counts: []const u32,
) ?BrIfMemImm {
    if (ci.op != .icmp) return null;
    const a_id = ci.data.icmp.a;
    const b_id = ci.data.icmp.b;
    const val_id, const imm_raw, const eff_cond = blk_side: {
        if (rawConstU64(func, b_id)) |imm| break :blk_side .{ a_id, imm, ci.data.icmp.cond };
        if (rawConstU64(func, a_id)) |imm| break :blk_side .{ b_id, imm, ci.data.icmp.cond.swap() };
        return null;
    };
    const val_inst = func.instConst(val_id);
    if (val_inst.block != bid or use_counts[val_id.index()] != 1) return null;
    const wide_bs = scalarByteSize(val_inst.ty) orelse return null;

    if (val_inst.op == .load) {
        if (val_inst.ty == .i1 or scalarRegClass(val_inst.ty) != .gp) return null;
        if (val_inst.data.load.flags.is_volatile or val_inst.data.load.flags.is_atomic) return null;
        const imm32 = fitsI32(imm_raw, wide_bs) orelse return null;
        return .{ .ld = val_id, .ext = .none, .cond = eff_cond, .byte_size = wide_bs, .imm32 = imm32 };
    }

    if (val_inst.op == .zext or val_inst.op == .sext) {
        const src_id = val_inst.data.un.a;
        const src = func.instConst(src_id);
        if (src.op != .load or src.block != bid or use_counts[src_id.index()] != 1) return null;
        if (src.ty != .i8 and src.ty != .i16 and src.ty != .i32) return null;
        if (src.data.load.flags.is_volatile or src.data.load.flags.is_atomic) return null;
        const ld_bs = scalarByteSize(src.ty) orelse return null;
        if (ld_bs >= wide_bs) return null;
        const wide_bits: u7 = @as(u7, @intCast(wide_bs)) * 8;
        const ld_bits: u7 = @as(u7, @intCast(ld_bs)) * 8;

        if (val_inst.op == .zext) {
            const wide_mask: u64 = if (wide_bits == 64) std.math.maxInt(u64) else (@as(u64, 1) << @intCast(wide_bits)) - 1;
            const wide_u = imm_raw & wide_mask;
            const narrow_max: u64 = (@as(u64, 1) << @intCast(ld_bits)) - 1;
            if (wide_u > narrow_max) return null;
            const imm32 = fitsI32(wide_u, ld_bs) orelse return null;
            const narrow_cond: ICmpCond = switch (eff_cond) {
                .slt => .ult,
                .sle => .ule,
                .sgt => .ugt,
                .sge => .uge,
                else => eff_cond,
            };
            return .{ .ld = src_id, .ext = val_id, .cond = narrow_cond, .byte_size = ld_bs, .imm32 = imm32 };
        } else {
            switch (eff_cond) {
                .eq, .ne, .slt, .sle, .sgt, .sge => {},
                else => return null,
            }
            const sh_w: u6 = @intCast(64 - wide_bits);
            const wide_s: i64 = @as(i64, @bitCast(imm_raw << sh_w)) >> sh_w;
            const narrow_min: i64 = -(@as(i64, 1) << @intCast(ld_bits - 1));
            const narrow_max: i64 = (@as(i64, 1) << @intCast(ld_bits - 1)) - 1;
            if (wide_s < narrow_min or wide_s > narrow_max) return null;
            return .{ .ld = src_id, .ext = val_id, .cond = eff_cond, .byte_size = ld_bs, .imm32 = @intCast(wide_s) };
        }
    }
    return null;
}

/// Returns `true` iff `id` is a finite non-zero `fconst` of scalar float type `ty`.
/// Used by `matchFpMinMaxSelect` to prove that `x == c` implies bit-identical `x` and `c`
/// (rejecting `±0.0`, `NaN`, and `±inf` where equal-valued inputs can differ in sign/payload).
pub fn isFiniteNonZeroFconst(func: *const Func, id: InstId, ty: ScalarType) bool {
    const inst = func.instConst(id);
    if (inst.op != .fconst or inst.ty != ty) return false;
    return switch (ty) {
        .f32 => blk: {
            const v: f32 = @bitCast(@as(u32, @truncate(inst.data.imm64)));
            break :blk std.math.isFinite(v) and v != 0.0;
        },
        .f64 => blk: {
            const v: f64 = @bitCast(inst.data.imm64);
            break :blk std.math.isFinite(v) and v != 0.0;
        },
        else => false,
    };
}

/// Matched IEEE-754 bit-exact scalar float min/max lowering (`X86Op.fp_min` / `X86Op.fp_max`).
///
/// Operand order is non-commutative and strictly significant: x86 `(v)minss/sd` and
/// `(v)maxss/sd` return `src1` iff `src1 < src2` (resp. `src1 > src2`), and ALWAYS return
/// `src2` on `NaN`, equal values, or `±0.0`. Under SSE2, `dst` must tie to `src1`.
pub const FpMinMaxMatch = struct {
    op: X86Op,
    src1: InstId,
    src2: InstId,
};

/// Matches IEEE-754 bit-exact scalar float min/max `select(fcmp(pred, a, b), t, f)` ->
/// x86 `(v)minss`/`(v)maxss`/`(v)minsd`/`(v)maxsd(src1, src2)`.
///
/// Hardware contract (identical for SSE2 and AVX):
/// - `max(src1, src2)` returns `src1` iff `src1 > src2`, else `src2` (so NaN or `±0.0` returns `src2`).
/// - `min(src1, src2)` returns `src1` iff `src1 < src2`, else `src2` (so NaN or `±0.0` returns `src2`).
/// Therefore `.ogt`/`.olt` are 100% bit-exact for ALL inputs, and `.oge`/`.ole` are 100%
/// bit-exact whenever at least one operand is a finite non-zero `fconst` (`a == b` => identical bits).
pub fn matchFpMinMaxSelect(func: *const Func, inst: *const ir.Inst) ?FpMinMaxMatch {
    if (inst.op != .select) return null;
    if (inst.ty != .f32 and inst.ty != .f64) return null;
    const ci = func.instConst(inst.data.select.cond);
    if (ci.op != .fcmp) return null;
    const a = ci.data.fcmp.a;
    const b = ci.data.fcmp.b;
    if (func.instConst(a).ty != inst.ty or func.instConst(b).ty != inst.ty) return null;
    const t = inst.data.select.t;
    const f = inst.data.select.f;
    const direct = (t == a and f == b);
    const swapped = (t == b and f == a);
    if (!direct and !swapped) return null;

    switch (ci.data.fcmp.cond) {
        .ogt => return if (direct)
            .{ .op = .fp_max, .src1 = a, .src2 = b }
        else
            .{ .op = .fp_min, .src1 = b, .src2 = a },
        .olt => return if (direct)
            .{ .op = .fp_min, .src1 = a, .src2 = b }
        else
            .{ .op = .fp_max, .src1 = b, .src2 = a },
        .oge => {
            if (!isFiniteNonZeroFconst(func, a, inst.ty) and !isFiniteNonZeroFconst(func, b, inst.ty)) return null;
            return if (direct)
                .{ .op = .fp_max, .src1 = a, .src2 = b }
            else
                .{ .op = .fp_min, .src1 = b, .src2 = a };
        },
        .ole => {
            if (!isFiniteNonZeroFconst(func, a, inst.ty) and !isFiniteNonZeroFconst(func, b, inst.ty)) return null;
            return if (direct)
                .{ .op = .fp_min, .src1 = a, .src2 = b }
            else
                .{ .op = .fp_max, .src1 = b, .src2 = a };
        },
        else => return null,
    }
}

/// Matched non-destructive bit-test branch (`X86Op.br_if_test_imm`) for `(src & mask) ==/!= 0`.
///
/// Invariants:
/// - When `is_sign_bit == true`, `mask` equals `1 << (byte_size * 8 - 1)` and `emit_mir` emits
///   `test r, r; jns/js` (ignoring `imm32`).
/// - When `is_sign_bit == false`, `byte_size` is the exact x86 `test` width (`1, 2, 4` with
///   unsigned immediate in `imm32`, or `8` with sign-extended `i32` immediate in `imm32`).
pub const BitTestBranchMatch = struct {
    src: InstId,
    cond: ICmpCond,
    byte_size: u8,
    imm32: i32,
    is_sign_bit: bool,
};

/// Matches `icmp(.eq/.ne, bit_and(src, iconst mask), 0)` (in either operand order, single-use
/// `bit_and` not claimed by `gp_alu_fused_mem`) for non-destructive x86 `test` branching:
/// - Sign-bit mask (`0x80`, `0x8000`, `0x8000_0000`, `1<<63`) -> `test r, r; jns/js` (2B!).
/// - General mask -> `testb/testw/testl/testq r, imm; jz/jnz` (eliminates `and` + copy!).
pub fn matchBitTestBranch(
    func: *const Func,
    ci: *const ir.Inst,
    use_counts: []const u32,
    gp_alu_fused_mem: []const InstId,
) ?BitTestBranchMatch {
    if (ci.op != .icmp) return null;
    if (ci.data.icmp.cond != .eq and ci.data.icmp.cond != .ne) return null;
    const a_id = ci.data.icmp.a;
    const b_id = ci.data.icmp.b;
    const and_id = blk_zero: {
        const bi = func.instConst(b_id);
        if (bi.op == .iconst and bi.data.imm64 == 0) break :blk_zero a_id;
        const ai = func.instConst(a_id);
        if (ai.op == .iconst and ai.data.imm64 == 0) break :blk_zero b_id;
        return null;
    };
    if (use_counts[and_id.index()] != 1) return null;
    if (gp_alu_fused_mem[and_id.index()] != .none) return null;
    const and_inst = func.instConst(and_id);
    if (and_inst.op != .bit_and or and_inst.ty == .i1 or scalarRegClass(and_inst.ty) != .gp) return null;
    const bs = scalarByteSize(and_inst.ty) orelse return null;

    const src_id_in, const mask_raw = blk_m: {
        const mb = func.instConst(and_inst.data.bin.b);
        if (mb.op == .iconst) break :blk_m .{ and_inst.data.bin.a, mb.data.imm64 };
        const ma = func.instConst(and_inst.data.bin.a);
        if (ma.op == .iconst) break :blk_m .{ and_inst.data.bin.b, ma.data.imm64 };
        return null;
    };

    const bits: u7 = @as(u7, @intCast(bs)) * 8;
    const width_mask: u64 = if (bits == 64) std.math.maxInt(u64) else (@as(u64, 1) << @intCast(bits)) - 1;
    var mask = mask_raw & width_mask;
    var src_id = src_id_in;
    // Peel single-use logical right-shift `shr_u(orig, s)` inside `and(shr_u(orig, s), mask)`
    // into a direct `test(orig, mask << s)` when no set bits shift out of width (e.g.
    // PostgreSQL `PageAddItemExtended`: 9 insns -> 2 insns).
    const src_inst = func.instConst(src_id);
    if (src_inst.op == .shr_u and src_inst.ty == and_inst.ty and use_counts[src_id.index()] == 1) {
        const sh_i = func.instConst(src_inst.data.bin.b);
        if (sh_i.op == .iconst and sh_i.data.imm64 > 0 and sh_i.data.imm64 < bits) {
            const sh: u6 = @intCast(sh_i.data.imm64);
            const shifted = (mask << sh) & width_mask;
            if ((shifted >> sh) == mask) {
                const fits_shifted = (bs <= 4) or ((shifted >> 32) == 0) or (fitsI32(shifted, 8) != null) or (shifted == (@as(u64, 1) << @intCast(bits - 1)));
                if (fits_shifted) {
                    src_id = src_inst.data.bin.a;
                    mask = shifted;
                }
            }
        }
    }
    const sign_bit: u64 = @as(u64, 1) << @intCast(bits - 1);
    if (mask == sign_bit) {
        return .{
            .src = src_id,
            .cond = ci.data.icmp.cond,
            .byte_size = bs,
            .imm32 = 0,
            .is_sign_bit = true,
        };
    }
    if (bs <= 4) {
        return .{
            .src = src_id,
            .cond = ci.data.icmp.cond,
            .byte_size = bs,
            .imm32 = @bitCast(@as(u32, @truncate(mask))),
            .is_sign_bit = false,
        };
    }
    // 64-bit `test`: masks with zero upper 32 bits lower to 32-bit `testl r32, u32`
    // (exact unsigned 32-bit immediate); sign-extended 32-bit masks use `testq r64, imm32s`.
    if ((mask >> 32) == 0) {
        return .{
            .src = src_id,
            .cond = ci.data.icmp.cond,
            .byte_size = 4,
            .imm32 = @bitCast(@as(u32, @truncate(mask))),
            .is_sign_bit = false,
        };
    }
    if (fitsI32(mask, 8)) |s32| {
        return .{
            .src = src_id,
            .cond = ci.data.icmp.cond,
            .byte_size = 8,
            .imm32 = s32,
            .is_sign_bit = false,
        };
    }
    return null;
}

/// Matches `icmp(.eq/.ne, bit_and(src, iconst (1 << k)), 0)` for `32 <= k <= 62` on 64-bit
/// integers (optionally peeling a single-use `shr_u`). Replaces `movabs; test; jcc` (13B + 1 reg)
/// with `bt $k, r64; jc/jnc` (5B + 0 extra regs). Bit 63 stays on `br_if_test_imm` (`test r, r; js/jns`).
pub fn matchBtImmBranch(
    func: *const Func,
    ci: *const ir.Inst,
    use_counts: []const u32,
    gp_alu_fused_mem: []const InstId,
) ?BitTestBranchMatch {
    if (ci.op != .icmp) return null;
    if (ci.data.icmp.cond != .eq and ci.data.icmp.cond != .ne) return null;
    const and_id = blk_zero: {
        const bi = func.instConst(ci.data.icmp.b);
        if (bi.op == .iconst and bi.data.imm64 == 0) break :blk_zero ci.data.icmp.a;
        const ai = func.instConst(ci.data.icmp.a);
        if (ai.op == .iconst and ai.data.imm64 == 0) break :blk_zero ci.data.icmp.b;
        return null;
    };
    if (use_counts[and_id.index()] != 1) return null;
    if (gp_alu_fused_mem[and_id.index()] != .none) return null;
    const and_inst = func.instConst(and_id);
    if (and_inst.op != .bit_and or and_inst.ty != .i64) return null;
    const src_id_in, var mask = blk_m: {
        const mb = func.instConst(and_inst.data.bin.b);
        if (mb.op == .iconst) break :blk_m .{ and_inst.data.bin.a, mb.data.imm64 };
        const ma = func.instConst(and_inst.data.bin.a);
        if (ma.op == .iconst) break :blk_m .{ and_inst.data.bin.b, ma.data.imm64 };
        return null;
    };
    var src_id = src_id_in;
    const src_inst = func.instConst(src_id);
    if (src_inst.op == .shr_u and src_inst.ty == .i64 and use_counts[src_id.index()] == 1) {
        const sh_i = func.instConst(src_inst.data.bin.b);
        if (sh_i.op == .iconst and sh_i.data.imm64 > 0 and sh_i.data.imm64 < 64) {
            const sh: u6 = @intCast(sh_i.data.imm64);
            const shifted = mask << sh;
            if ((shifted >> sh) == mask) {
                src_id = src_inst.data.bin.a;
                mask = shifted;
            }
        }
    }
    if (@popCount(mask) != 1) return null;
    const bit: u6 = @intCast(@ctz(mask));
    if (bit < 32 or bit >= 63) return null;
    return .{
        .src = src_id,
        .cond = ci.data.icmp.cond,
        .byte_size = 8,
        .imm32 = @intCast(bit),
        .is_sign_bit = false,
    };
}

pub const BitTestRegBranchMatch = struct {
    src: InstId,
    bit_idx: InstId,
    cond: ICmpCond,
    byte_size: u8,
};

/// Matches variable single-bit test branches on 32/64-bit integers:
///   - `icmp(.eq/.ne, and(x, shl(1, k)), 0)` (either operand order)
///   - `icmp(.eq/.ne, and(shr_u(x, k), 1), 0)` (either operand order)
/// Lowers directly to `bt r_x, r_k; jc/jnc`. Both x86 `bt` and SSA shifts mask `k` mod width,
/// so `stripRedundantShiftCount` cleanly removes redundant `& (width-1)` / `zext` / `trunc`.
pub fn matchBitTestRegBranch(
    func: *const Func,
    ci: *const ir.Inst,
    fusion: FusionInfo,
) ?BitTestRegBranchMatch {
    if (ci.op != .icmp) return null;
    if (ci.data.icmp.cond != .eq and ci.data.icmp.cond != .ne) return null;
    const and_id = blk_zero: {
        const bi = func.instConst(ci.data.icmp.b);
        if (bi.op == .iconst and bi.data.imm64 == 0) break :blk_zero ci.data.icmp.a;
        const ai = func.instConst(ci.data.icmp.a);
        if (ai.op == .iconst and ai.data.imm64 == 0) break :blk_zero ci.data.icmp.b;
        return null;
    };
    if (fusion.use_counts[and_id.index()] != 1) return null;
    if (fusion.gp_alu_fused_mem[and_id.index()] != .none) return null;
    const and_inst = func.instConst(and_id);
    if (and_inst.op != .bit_and or (and_inst.ty != .i32 and and_inst.ty != .i64)) return null;
    const bs: u8 = if (and_inst.ty == .i32) 4 else 8;
    const pairs = [2][2]InstId{
        .{ and_inst.data.bin.a, and_inst.data.bin.b },
        .{ and_inst.data.bin.b, and_inst.data.bin.a },
    };
    for (pairs) |pair| {
        const lhs_id = pair[0];
        const rhs_id = pair[1];
        const rhs_i = func.instConst(rhs_id);
        if (rhs_i.op == .iconst and rhs_i.data.imm64 == 1) {
            // Form B: `and(shr_u(x, k), 1)`
            if (fusion.use_counts[lhs_id.index()] != 1) continue;
            const sh = func.instConst(lhs_id);
            if (sh.op != .shr_u or sh.ty != and_inst.ty) continue;
            if (func.instConst(sh.data.bin.b).op == .iconst) continue;
            return .{
                .src = sh.data.bin.a,
                .bit_idx = stripRedundantShiftCount(func, sh, fusion),
                .cond = ci.data.icmp.cond,
                .byte_size = bs,
            };
        }
        // Form A: `and(x, shl(1, k))`
        if (fusion.use_counts[rhs_id.index()] != 1) continue;
        if (rhs_i.op != .shl or rhs_i.ty != and_inst.ty) continue;
        const one_i = func.instConst(rhs_i.data.bin.a);
        if (one_i.op != .iconst or one_i.data.imm64 != 1) continue;
        if (func.instConst(rhs_i.data.bin.b).op == .iconst) continue;
        return .{
            .src = lhs_id,
            .bit_idx = stripRedundantShiftCount(func, rhs_i, fusion),
            .cond = ci.data.icmp.cond,
            .byte_size = bs,
        };
    }
    return null;
}

/// Matched non-destructive register-register bit-test branch (`X86Op.br_if_test_reg`)
/// for `(lhs & rhs) ==/!= 0` where neither operand is folded as a `test` immediate or `bt`.
pub const BitTestRegPairBranchMatch = struct {
    lhs: InstId,
    rhs: InstId,
    cond: ICmpCond,
    byte_size: u8,
};

/// Matches `icmp(.eq/.ne, bit_and(lhs, rhs), 0)` (single-use GP `bit_and` not claimed by
/// `gp_alu_fused_mem`) for a single macro-fused `test rhs, lhs; jz/jnz` branch, avoiding
/// a destructive `and` + copy + `test tmp, tmp` sequence on dynamic masks and 64-bit switch
/// bitmasks that do not fit in `test`'s 32-bit immediate.
pub fn matchBitTestRegPairBranch(
    func: *const Func,
    ci: *const ir.Inst,
    use_counts: []const u32,
    gp_alu_fused_mem: []const InstId,
) ?BitTestRegPairBranchMatch {
    if (ci.op != .icmp) return null;
    if (ci.data.icmp.cond != .eq and ci.data.icmp.cond != .ne) return null;
    const and_id = blk_zero: {
        const bi = func.instConst(ci.data.icmp.b);
        if (bi.op == .iconst and bi.data.imm64 == 0) break :blk_zero ci.data.icmp.a;
        const ai = func.instConst(ci.data.icmp.a);
        if (ai.op == .iconst and ai.data.imm64 == 0) break :blk_zero ci.data.icmp.b;
        return null;
    };
    if (use_counts[and_id.index()] != 1) return null;
    if (gp_alu_fused_mem[and_id.index()] != .none) return null;
    const and_inst = func.instConst(and_id);
    if (and_inst.op != .bit_and or and_inst.ty == .i1 or scalarRegClass(and_inst.ty) != .gp) return null;
    const bs = scalarByteSize(and_inst.ty) orelse return null;
    return .{
        .lhs = and_inst.data.bin.a,
        .rhs = and_inst.data.bin.b,
        .cond = ci.data.icmp.cond,
        .byte_size = bs,
    };
}

pub const BzhiMatch = struct {
    src: InstId,
    n: InstId,
};

/// Full-width bitmask for integer/pointer scalar types (used by `isKnownBelowWidth` when
/// proving full-width `< width_bits` bounds rather than low-byte-only bounds).
inline fn scalarTypeMask(ty: ScalarType) ?u64 {
    return switch (ty) {
        .i1 => 0x1,
        .i8 => 0xff,
        .i16 => 0xffff,
        .i32 => 0xffff_ffff,
        .i64, .ptr => std.math.maxInt(u64),
        else => null,
    };
}

/// Proves with bounded recursion that `id` is strictly below `width_bits` (`16`, `32`, or `64`):
/// - When `byte_only == true` (for BMI2 `bzhi`, which only inspects `n[7:0]`): proves bits
///   `[7:log2(width)]` are zero, so `n[7:0] < width_bits` matches hardware-masked `.shl`.
/// - When `byte_only == false` (for `matchDynamicFunnelShift` and AVX-512 variable vector
///   rotates/funnels): proves ALL bits of `id`'s type above `log2(width) - 1` are zero,
///   preventing shift counts `>= width_bits` from saturating to 0 in IR while hardware masks mod W.
pub fn isKnownBelowWidth(
    func: *const Func,
    id: InstId,
    width_bits: u8,
    depth: u8,
    comptime byte_only: bool,
) bool {
    if (depth == 0) return false;
    const log2_w: u6 = switch (width_bits) {
        16 => 4,
        32 => 5,
        64 => 6,
        else => return false,
    };
    const max_mask: u64 = (@as(u64, 1) << log2_w) - 1;
    const inst = func.instConst(id);
    return switch (inst.op) {
        .iconst => blk: {
            const check_mask: u64 = if (byte_only)
                0xff
            else
                scalarTypeMask(inst.ty) orelse break :blk false;
            break :blk (inst.data.imm64 & check_mask) <= max_mask;
        },
        .bit_and => blk: {
            const check_mask: u64 = if (byte_only)
                0xff
            else
                scalarTypeMask(inst.ty) orelse break :blk false;
            const b = func.instConst(inst.data.bin.b);
            if (b.op == .iconst and (b.data.imm64 & check_mask) <= max_mask) break :blk true;
            const a = func.instConst(inst.data.bin.a);
            if (a.op == .iconst and (a.data.imm64 & check_mask) <= max_mask) break :blk true;
            break :blk isKnownBelowWidth(func, inst.data.bin.a, width_bits, depth - 1, byte_only) or
                isKnownBelowWidth(func, inst.data.bin.b, width_bits, depth - 1, byte_only);
        },
        .zext => blk: {
            const src = func.instConst(inst.data.un.a);
            if (src.ty == .i1) break :blk true;
            break :blk isKnownBelowWidth(func, inst.data.un.a, width_bits, depth - 1, byte_only);
        },
        .trunc => blk: {
            if (inst.ty == .i1) break :blk true;
            break :blk isKnownBelowWidth(func, inst.data.un.a, width_bits, depth - 1, byte_only);
        },
        .shr_u => blk: {
            const src_ty = func.instConst(inst.data.bin.a).ty;
            const bs = scalarByteSize(src_ty) orelse break :blk false;
            const bits: u8 = bs * 8;
            const sh = func.instConst(inst.data.bin.b);
            if (sh.op == .iconst and sh.data.imm64 < bits) {
                break :blk (bits - @as(u8, @intCast(sh.data.imm64))) <= log2_w;
            }
            break :blk false;
        },
        else => false,
    };
}

/// Matches BMI2 3-address `bzhi dst, src, n` for `src & ((1 << n) - 1)` on 32/64-bit
/// integers when `has_bmi2` is enabled, `n` is non-constant, and `isKnownBelowWidth`
/// proves bits `[7:log2(width)]` of `n` are zero.
///
/// Soundness: Unlike x86 shifts, `bzhi` reads `n[7:0]` unsaturated (`>= width` keeps all
/// bits). We pass `shl_inst.data.bin.b` directly WITHOUT `stripRedundantShiftCount` AND
/// require a static `< width` proof so `raw_n >= width` can never miscompile.
pub fn matchBzhi(
    func: *const Func,
    inst: *const ir.Inst,
    opts: IselOptions,
    use_counts: []const u32,
) ?BzhiMatch {
    if (!opts.has_bmi2) return null;
    if (inst.op != .bit_and) return null;
    if (inst.ty != .i32 and inst.ty != .i64) return null;
    const width_bits: u8 = if (inst.ty == .i32) 32 else 64;
    const all_ones: u64 = if (inst.ty == .i32) 0xffff_ffff else std.math.maxInt(u64);
    const pairs = [2][2]InstId{
        .{ inst.data.bin.a, inst.data.bin.b },
        .{ inst.data.bin.b, inst.data.bin.a },
    };
    for (pairs) |pair| {
        const src_id = pair[0];
        const mask_id = pair[1];
        if (use_counts[mask_id.index()] != 1) continue;
        const mi = func.instConst(mask_id);
        if (mi.ty != inst.ty) continue;
        const shl_id: InstId = blk_shl: {
            if (mi.op == .sub) {
                const rhs = func.instConst(mi.data.bin.b);
                if (rhs.op == .iconst and rhs.data.imm64 == 1) break :blk_shl mi.data.bin.a;
            } else if (mi.op == .add) {
                const rhs = func.instConst(mi.data.bin.b);
                if (rhs.op == .iconst and (rhs.data.imm64 & all_ones) == all_ones) break :blk_shl mi.data.bin.a;
                const lhs = func.instConst(mi.data.bin.a);
                if (lhs.op == .iconst and (lhs.data.imm64 & all_ones) == all_ones) break :blk_shl mi.data.bin.b;
            }
            continue;
        };
        if (use_counts[shl_id.index()] != 1) continue;
        const si = func.instConst(shl_id);
        if (si.op != .shl or si.ty != inst.ty) continue;
        const one_i = func.instConst(si.data.bin.a);
        if (one_i.op != .iconst or one_i.data.imm64 != 1) continue;
        const n_id = si.data.bin.b;
        if (func.instConst(n_id).op == .iconst) continue;
        if (!isKnownBelowWidth(func, n_id, width_bits, 3, true)) continue;
        return .{ .src = src_id, .n = n_id };
    }
    return null;
}

/// Matched BMI1 3-address bit-field extract `(src >>u start) & ((1 << len) - 1)` inside a loop.
/// `ctrl` packs x86 `bextr`'s control word `((len & 0xff) << 8) | (start & 0xff)` with
/// `start > 0`, `len >= 1`, and `start + len < bit_width`.
pub const BextrMatch = struct {
    src: InstId,
    ctrl: u16,
};

/// Matches BMI1 3-address bit-field extract `(src >>u start) & ((1 << len) - 1)` inside loops
/// when `opts.has_bmi` is enabled (`start > 0`, `len >= 1`, `start + len < bits`, single-use `shr_u`).
///
/// Why gated on loops (`cfg.block_loop[inst.block] != .none`): `bextr` needs a register control
/// word `(len << 8) | start`. Inside loops, `mach_licm` hoists the deduplicated `is_hoistable`
/// `mov_imm` into the preheader so each extract costs 1 uop / 1 cycle instead of `rorx + movzx`;
/// outside loops, `rorx + movzx` already avoids materializing an extra control register.
pub fn matchBextr(
    func: *const Func,
    cfg: *const cfg_mod.Cfg,
    inst: *const ir.Inst,
    opts: IselOptions,
    use_counts: []const u32,
) ?BextrMatch {
    if (!opts.has_bmi) return null;
    if (inst.op != .bit_and) return null;
    if (inst.ty != .i32 and inst.ty != .i64) return null;
    if (inst.block == .none or cfg.block_loop[inst.block.index()] == .none) return null;

    const sh_id, const mask_raw = blk_m: {
        const bi = func.instConst(inst.data.bin.b);
        if (bi.op == .iconst) break :blk_m .{ inst.data.bin.a, bi.data.imm64 };
        const ai = func.instConst(inst.data.bin.a);
        if (ai.op == .iconst) break :blk_m .{ inst.data.bin.b, ai.data.imm64 };
        return null;
    };
    if (use_counts[sh_id.index()] != 1) return null;
    const sh = func.instConst(sh_id);
    if (sh.op != .shr_u or sh.ty != inst.ty) return null;
    const amt_i = func.instConst(sh.data.bin.b);
    if (amt_i.op != .iconst) return null;

    const bits: u64 = if (inst.ty == .i64) 64 else 32;
    const width_mask: u64 = if (inst.ty == .i64) std.math.maxInt(u64) else std.math.maxInt(u32);
    const start = amt_i.data.imm64;
    const mask = mask_raw & width_mask;
    if (start == 0 or start >= bits) return null;
    if (mask == 0 or mask == width_mask) return null;
    if (((mask + 1) & mask) != 0) return null;
    const len: u64 = @ctz(mask + 1);
    if (start + len >= bits) return null;
    return .{
        .src = sh.data.bin.a,
        .ctrl = @intCast((len << 8) | start),
    };
}

/// Read-only view of all isel fusion decisions, shared by `forEachEffectiveOperand`,
/// `computeCrossBlockLiveness`, and `isUsedLaterInBlock` so liveness mirrors `DemandHelper` 1:1.
pub const FusionInfo = struct {
    cfg: *const cfg_mod.Cfg,
    fused_cmp: []const bool,
    fused_zext_load: []const bool,
    fused_cmp_load: []const bool,
    fused_cmp_ext: []const bool,
    br_if_mem_imm: []const BrIfMemImm,
    fused_vbin_load: []const bool,
    fused_fma_load: []const bool,
    fused_vsplat_load: []const bool,
    fused_gp_alu_load: []const bool,
    fused_rmw_load: []const bool,
    fused_rmw_alu: []const bool,
    fused_bswap_load: []const bool,
    fused_bswap_store: []const bool,
    movbe_store_bswap: []const InstId,
    rmw_store_alu: []const RmwStoreInfo,
    vbin_fused_mem: []const InstId,
    crc32_fused_mem: []const InstId = &.{},
    fma_fused_mem: []const InstId,
    vsplat_fused_mem: []const InstId,
    gp_alu_fused_mem: []const InstId,
    call_mem_ld: []const InstId,
    fused_crc32_load: []const bool = &.{},
    add_sub_carry_idx: []const u32 = &.{},
    add_sub_carry_plans: []const AddSubCarryPlan = &.{},
    fused_carry_skip: []const bool = &.{},
    use_counts: []const u32,
    opts: IselOptions,
    func_has_calls: bool = false,
    hot_var_zero_memset: InstId = .none,

    /// Returns true iff `id` was fused away completely and has NO allocated VReg of its own.
    /// Kept identical between `fusion_pre` (DemandHelper) and `fusion` (lowering) so operand
    /// peeling helpers like `stripRedundantShiftCount` never diverge between demand and emit!
    pub inline fn isSkipped(self: FusionInfo, id: InstId) bool {
        const i = id.index();
        return self.fused_cmp[i] or self.fused_zext_load[i] or self.fused_cmp_load[i] or
            self.fused_cmp_ext[i] or self.fused_vbin_load[i] or self.fused_fma_load[i] or
            self.fused_vsplat_load[i] or self.fused_gp_alu_load[i] or
            self.fused_rmw_load[i] or self.fused_rmw_alu[i] or
            self.fused_bswap_load[i] or self.fused_bswap_store[i] or
            (self.fused_crc32_load.len > i and self.fused_crc32_load[i]);
    }

    /// Returns true iff `id` emits no standalone VInst during block traversal (either fused away
    /// with no VReg, or the non-emit partner of a 2-limb `add_sub_carry` plan whose VReg is
    /// still allocated and defined at `plan.emit_at`). Used strictly by liveness scans.
    pub inline fn isEmitSkipped(self: FusionInfo, id: InstId) bool {
        const i = id.index();
        return self.isSkipped(id) or (self.fused_carry_skip.len > i and self.fused_carry_skip[i]);
    }
};

/// Strips hardware-redundant masking (`bit_and`) and width-conversion (`zext`/`trunc`)
/// chains from a 32-bit or 64-bit variable shift count (`shl`/`shr_u`/`shr_s`).
///
/// Why: x86_64 32-bit shifts (`shl/shr/sar/shlx/shrx/sarx`) mask the shift count by `0x1f`
/// in hardware, and 64-bit shifts mask by `0x3f`. Zig's shift-count types (`u5`/`u6`) routinely
/// leave `and $0x3f` or `movzbl` instructions before every shift even though the CPU already
/// masks the low 5/6 bits of the count register.
///
/// How: Shared by `DemandHelper`, `forEachEffectiveOperand`, and `Ctx.lowerInst` so stripped
/// masks with no other users become dead and are never emitted. Strictly restricted to `.i32`
/// (`req_mask = 0x1f`) and `.i64` (`req_mask = 0x3f`) variable shifts (NEVER `.i8`/`.i16`, where
/// x86_64 masks by `0x1f` instead of `7`/`15`); never strips a mask clearing any required count
/// bit, never strips `trunc` to `.i1`, never strips `sext`, never peels into a load/op skipped
/// by an earlier fusion pass, and never peels down to an `.iconst`.
pub fn stripRedundantShiftCount(func: *const Func, shift_inst: *const ir.Inst, fusion: FusionInfo) InstId {
    const orig_b = shift_inst.data.bin.b;
    switch (shift_inst.op) {
        .shl, .shr_u, .shr_s => {},
        else => return orig_b,
    }
    const req_mask: u64 = switch (shift_inst.ty) {
        .i32 => 0x1f,
        .i64 => 0x3f,
        else => return orig_b,
    };
    var cur = orig_b;
    var steps: usize = 0;
    while (steps < 8) : (steps += 1) {
        const ci = func.instConst(cur);
        if (ci.op == .iconst) return orig_b;
        switch (ci.op) {
            .bit_and => {
                if (fusion.gp_alu_fused_mem[cur.index()] != .none) break;
                const a_id = ci.data.bin.a;
                const b_id = ci.data.bin.b;
                const a_i = func.instConst(a_id);
                const b_i = func.instConst(b_id);
                const next_id: InstId = if (b_i.op == .iconst and (b_i.data.imm64 & req_mask) == req_mask and a_i.op != .iconst)
                    a_id
                else if (a_i.op == .iconst and (a_i.data.imm64 & req_mask) == req_mask and b_i.op != .iconst)
                    b_id
                else
                    break;
                if (fusion.isSkipped(next_id)) break;
                cur = next_id;
            },
            .zext => {
                const next_id = ci.data.un.a;
                if (fusion.isSkipped(next_id)) break;
                const next_i = func.instConst(next_id);
                if (next_i.op == .iconst or !next_i.ty.isInt() or scalarRegClass(next_i.ty) != .gp) break;
                cur = next_id;
                // Stop once we reach `.i1` so we never peel an inner `trunc -> i1`.
                if (next_i.ty == .i1) break;
            },
            .trunc => {
                const dst_bits = ci.ty.bitSize(func.target);
                if (dst_bits < 8) break;
                const next_id = ci.data.un.a;
                if (fusion.isSkipped(next_id)) break;
                const next_i = func.instConst(next_id);
                if (next_i.op == .iconst or !next_i.ty.isInt() or scalarRegClass(next_i.ty) != .gp) break;
                cur = next_id;
            },
            else => break,
        }
    }
    return cur;
}

pub fn visitReadMemAddr(
    func: *const Func,
    ptr_id: InstId,
    base_off: i32,
    use_counts: []const u32,
    allow_sym_sib: bool,
    ctx: anytype,
    comptime visitFn: fn (@TypeOf(ctx), InstId) void,
) void {
    if (allow_sym_sib) {
        if (matchStaticSymSib(func, ptr_id, base_off, use_counts)) |ss| {
            visitFn(ctx, ss.index);
            return;
        }
    }
    visitMemAddr(func, ptr_id, base_off, use_counts, ctx, visitFn);
}

pub fn visitMemAddr(
    func: *const Func,
    ptr_id: InstId,
    base_off: i32,
    use_counts: []const u32,
    ctx: anytype,
    comptime visitFn: fn (@TypeOf(ctx), InstId) void,
) void {
    switch (matchMemAddr(func, ptr_id, base_off, use_counts)) {
        .stack => {},
        .stack_sib => |s| visitFn(ctx, s.index),
        .sib => |s| {
            visitFn(ctx, s.base);
            visitFn(ctx, s.index);
        },
        .reg_disp => |rd| visitFn(ctx, rd.base),
        .reg => |r| visitFn(ctx, r),
    }
}

/// Visits the exact machine-level SSA operands read when `iid` is lowered, mirroring
/// `DemandHelper` across every folded tree (`matchMemAddr` SIB/`reg_disp`, `fused_cmp` with
/// `constI32Func`/`fused_cmp_load`/`matchAsciiVreduceCmp`, `matchBitmaskBranch`,
/// `fused_zext_load`, `gp_alu_fused_mem`, `vbin_fused_mem`, `matchBmi1Bls`, `matchAndn`,
/// `matchSmallZeroMemset`, and immediate-folded ALU/shift/mul ops).
pub fn forEachEffectiveOperand(
    func: *const Func,
    iid: InstId,
    fusion: FusionInfo,
    ctx: anytype,
    comptime visitFn: fn (@TypeOf(ctx), InstId) void,
) void {
    const inst = func.instConst(iid);
    switch (inst.op) {
        .block_param, .iconst, .fconst, .vzero, .undef, .stack_addr, .sym_addr, .tls_addr, .arg_addr, .call_arg_addr, .ret_addr, .compiler_barrier, .a64_isb, .gpu_builtin, .gpu_push_const, .gpu_shared_ptr, .gpu_barrier, .gpu_cp_async_ctl, .trap, .unreach => {},
        .prefetch => {
            const pf = inst.data.prefetch;
            if (pf.cache == 0 and (fusion.opts.has_sse2 or (pf.rw == 1 and fusion.opts.has_prfchw))) {
                visitMemAddr(func, pf.ptr, 0, fusion.use_counts, ctx, visitFn);
            }
        },
        .x86_crc32 => {
            visitFn(ctx, inst.data.bin.a);
            const fused_ld = if (fusion.crc32_fused_mem.len > iid.index()) fusion.crc32_fused_mem[iid.index()] else .none;
            if (fused_ld != .none) {
                const ld = func.instConst(fused_ld);
                visitMemAddr(func, ld.data.load.ptr, ld.data.load.off, fusion.use_counts, ctx, visitFn);
            } else {
                visitFn(ctx, inst.data.bin.b);
            }
        },
        .load => {
            const bs = scalarByteSize(inst.ty) orelse 8;
            if (matchArgAddrLoad(func, inst) != null) {
                // Direct `load_arg` reads no GP base register.
            } else if (!inst.ty.isFloat() and !inst.ty.isVector() and
                matchDirectSymLoad(func, inst.data.load.ptr, inst.data.load.off, bs, fusion.opts.allowDirectSymPc32()) != null)
            {
                // Direct RIP-relative global load reads no GP base register.
            } else {
                const allow_uav = fusion.opts.allow_abs_sym_sib and !inst.ty.isFloat() and !inst.ty.isVector();
                visitReadMemAddr(func, inst.data.load.ptr, inst.data.load.off, fusion.use_counts, allow_uav, ctx, visitFn);
            }
        },
        .vload_ext => visitMemAddr(func, inst.data.vload_ext.ptr, inst.data.vload_ext.off, fusion.use_counts, ctx, visitFn),
        .vstore_trunc => {
            visitMemAddr(func, inst.data.vstore_trunc.ptr, inst.data.vstore_trunc.off, fusion.use_counts, ctx, visitFn);
            visitFn(ctx, inst.data.vstore_trunc.val);
        },
        .store => {
            const rmw = fusion.rmw_store_alu[iid.index()];
            const movbe_bs = fusion.movbe_store_bswap[iid.index()];
            const is_seq_cst_store = inst.data.store.flags.is_atomic and inst.data.store.flags.ordering == .seq_cst;
            const store_val_ty = func.instConst(inst.data.store.val).ty;
            const store_bs = scalarByteSize(store_val_ty) orelse 8;
            const is_direct_rip_store = rmw.alu == .none and movbe_bs == .none and
                !store_val_ty.isFloat() and !store_val_ty.isVector() and
                matchDirectSymStore(func, inst.data.store.ptr, inst.data.store.off, store_bs, fusion.opts.allowDirectSymPc32()) != null;
            if (!is_direct_rip_store) {
                visitMemAddr(func, inst.data.store.ptr, inst.data.store.off, fusion.use_counts, ctx, visitFn);
            }
            if (rmw.alu != .none) {
                if (constI32Func(func, rmw.rhs, store_bs) == null) {
                    visitFn(ctx, rmw.rhs);
                }
            } else if (movbe_bs != .none) {
                visitFn(ctx, func.instConst(movbe_bs).data.un.a);
            } else if (is_seq_cst_store or storeImm32(func, inst.data.store.val) == null) {
                visitFn(ctx, inst.data.store.val);
            }
        },
        .memcpy => {
            if (matchSmallConstMemcpy(func, inst, fusion.use_counts)) |m| {
                if (m.len > 0) {
                    visitMemAddr(func, inst.data.mem_op.dst, 0, fusion.use_counts, ctx, visitFn);
                    visitMemAddr(func, inst.data.mem_op.src_or_byte, 0, fusion.use_counts, ctx, visitFn);
                }
            } else {
                visitFn(ctx, inst.data.mem_op.dst);
                visitFn(ctx, inst.data.mem_op.src_or_byte);
                visitFn(ctx, inst.data.mem_op.len);
            }
        },
        .memmove => {
            if (matchSmallConstMemmove(func, inst, fusion.use_counts)) |m| {
                if (m.len > 0) {
                    visitMemAddr(func, inst.data.mem_op.dst, 0, fusion.use_counts, ctx, visitFn);
                    visitMemAddr(func, inst.data.mem_op.src_or_byte, 0, fusion.use_counts, ctx, visitFn);
                }
            } else {
                visitFn(ctx, inst.data.mem_op.dst);
                visitFn(ctx, inst.data.mem_op.src_or_byte);
                visitFn(ctx, inst.data.mem_op.len);
            }
        },
        .memset => {
            if (matchSmallZeroMemset(func, inst, fusion.use_counts)) |m| {
                if (m.len > 0) visitMemAddr(func, inst.data.mem_op.dst, 0, fusion.use_counts, ctx, visitFn);
            } else if (!canEmitCallMemset(func, iid, inst, fusion.opts, fusion.func_has_calls, fusion.hot_var_zero_memset) and matchWideConstZeroMemset(func, inst) != null) {
                visitFn(ctx, inst.data.mem_op.dst);
            } else if (!canEmitCallMemset(func, iid, inst, fusion.opts, fusion.func_has_calls, fusion.hot_var_zero_memset) and matchVarZeroMemset(func, inst)) {
                visitFn(ctx, inst.data.mem_op.dst);
                visitFn(ctx, inst.data.mem_op.len);
            } else {
                visitFn(ctx, inst.data.mem_op.dst);
                visitFn(ctx, inst.data.mem_op.src_or_byte);
                visitFn(ctx, inst.data.mem_op.len);
            }
        },
        .bswap => {
            const src_id = inst.data.un.a;
            if (fusion.fused_bswap_load[src_id.index()]) {
                const ld = func.instConst(src_id);
                visitMemAddr(func, ld.data.load.ptr, ld.data.load.off, fusion.use_counts, ctx, visitFn);
            } else {
                visitFn(ctx, src_id);
            }
        },
        .zext, .sext => {
            const src_id = inst.data.un.a;
            if (fusion.fused_zext_load[src_id.index()]) {
                const ld = func.instConst(src_id);
                const bs = scalarByteSize(ld.ty) orelse 8;
                const allow_sym = fusion.opts.allowDirectSymPc32() or inst.op == .zext;
                if (matchArgAddrLoad(func, ld) != null) {
                    // Direct `load_arg` reads no GP base register.
                } else if (!allow_sym or matchDirectSymLoad(func, ld.data.load.ptr, ld.data.load.off, bs, fusion.opts.allowDirectSymPc32()) == null) {
                    visitReadMemAddr(func, ld.data.load.ptr, ld.data.load.off, fusion.use_counts, fusion.opts.allow_abs_sym_sib, ctx, visitFn);
                }
            } else {
                visitFn(ctx, src_id);
            }
        },
        .call_indirect => {
            const raw_args = func.extraInsts(inst.data.call.args);
            if (raw_args.len > 0 and fusion.call_mem_ld[iid.index()] == raw_args[0]) {
                const ld = func.instConst(raw_args[0]);
                visitMemAddr(func, ld.data.load.ptr, ld.data.load.off, fusion.use_counts, ctx, visitFn);
                for (raw_args[1..]) |a| visitFn(ctx, a);
            } else {
                for (raw_args) |a| visitFn(ctx, a);
            }
        },
        .add, .ptr_add, .sub, .bit_and, .bit_or, .bit_xor => {
            if (fusion.add_sub_carry_idx.len > iid.index() and
                fusion.add_sub_carry_idx[iid.index()] != NONE_CARRY_PLAN)
            {
                const plan = fusion.add_sub_carry_plans[fusion.add_sub_carry_idx[iid.index()]];
                visitFn(ctx, plan.a_lo);
                if (!plan.lo_has_imm) visitFn(ctx, plan.b_lo);
                visitFn(ctx, plan.a_hi);
                if (!plan.hi_has_imm) visitFn(ctx, plan.b_hi);
                return;
            }
            const fused_ld = fusion.gp_alu_fused_mem[iid.index()];
            if (fused_ld != .none) {
                const other = if (inst.data.bin.a == fused_ld) inst.data.bin.b else inst.data.bin.a;
                visitFn(ctx, other);
                const ld = func.instConst(fused_ld);
                visitReadMemAddr(func, ld.data.load.ptr, ld.data.load.off, fusion.use_counts, fusion.opts.allow_abs_sym_sib, ctx, visitFn);
            } else if (matchBmi1Bls(func, inst, fusion.opts)) |bls| {
                visitFn(ctx, bls.src);
            } else if (matchBzhi(func, inst, fusion.opts, fusion.use_counts)) |bz| {
                visitFn(ctx, bz.src);
                visitFn(ctx, bz.n);
            } else if (matchBitMod(func, inst, fusion)) |bm| {
                visitFn(ctx, bm.src);
                if (!bm.is_imm) visitFn(ctx, bm.bit_idx);
            } else if (matchAndn(func, inst, fusion.opts)) |an| {
                visitFn(ctx, an.not_src);
                visitFn(ctx, an.other);
            } else if (matchBextr(func, fusion.cfg, inst, fusion.opts, fusion.use_counts)) |bx| {
                visitFn(ctx, bx.src);
            } else if (matchFunnelShift(func, inst, fusion)) |fs| {
                visitFn(ctx, fs.hi);
                visitFn(ctx, fs.lo);
                if (fs.cnt != .none) visitFn(ctx, fs.cnt);
            } else if (matchCmpCarryAlu(func, inst, fusion.use_counts)) |cc| {
                visitFn(ctx, cc.base);
                visitFn(ctx, cc.x);
                if (!cc.has_imm) visitFn(ctx, cc.y);
            } else if (matchLeaSib(func, inst, fusion.use_counts, fusion.gp_alu_fused_mem)) |ls| {
                visitFn(ctx, ls.base);
                visitFn(ctx, ls.index);
            } else {
                visitFn(ctx, inst.data.bin.a);
                const bs = scalarByteSize(inst.ty) orelse 8;
                if (constI32Func(func, inst.data.bin.b, bs) == null) {
                    visitFn(ctx, inst.data.bin.b);
                }
            }
        },
        .mul => {
            visitFn(ctx, inst.data.bin.a);
            const bs = scalarByteSize(inst.ty) orelse 8;
            const can_fold_mul = (inst.ty == .i32 or inst.ty == .i64) and constI32Func(func, inst.data.bin.b, bs) != null;
            if (!can_fold_mul) visitFn(ctx, inst.data.bin.b);
        },
        .shl, .shr_u, .shr_s, .rotl, .rotr => {
            visitFn(ctx, inst.data.bin.a);
            if (func.instConst(inst.data.bin.b).op != .iconst) {
                visitFn(ctx, stripRedundantShiftCount(func, inst, fusion));
            }
        },
        .int_to_ptr => {
            if (func.instConst(inst.data.un.a).op != .iconst) {
                visitFn(ctx, inst.data.un.a);
            }
        },
        .icmp => {
            if (matchBitTestBranch(func, inst, fusion.use_counts, fusion.gp_alu_fused_mem)) |btb| {
                visitFn(ctx, btb.src);
            } else if (matchVptestCmp(func, inst, fusion.use_counts, fusion.opts)) |vp| {
                visitFn(ctx, vp.vec_id);
            } else if (matchAsciiVreduceCmp(func, inst, fusion.opts)) |am| {
                visitFn(ctx, am.vec_id);
            } else {
                const bs = scalarByteSize(func.instConst(inst.data.icmp.a).ty) orelse 8;
                if (constI32Func(func, inst.data.icmp.b, bs) != null) {
                    visitFn(ctx, inst.data.icmp.a);
                } else if (constI32Func(func, inst.data.icmp.a, bs) != null) {
                    visitFn(ctx, inst.data.icmp.b);
                } else {
                    visitFn(ctx, inst.data.icmp.a);
                    visitFn(ctx, inst.data.icmp.b);
                }
            }
        },
        .select => {
            const cond_id = inst.data.select.cond;
            if (matchFpMinMaxSelect(func, inst) != null) {
                // Handled directly by `(v)minss/sd`/`(v)maxss/sd` reading only `t` and `f`.
            } else if (matchSbbMaskSelect(func, inst, fusion.fused_cmp)) |sm| {
                // Handled directly by `neg x; sbb dst, dst` or `cmp x, y/imm; sbb dst, dst`
                // without materializing `t` (-1) or `f` (0)!
                visitFn(ctx, sm.x);
                if (sm.kind == .cmp_sbb) visitFn(ctx, sm.y);
                return;
            } else if (scalarRegClass(inst.ty) == .gp and fusion.fused_cmp[cond_id.index()]) {
                const ci = func.instConst(cond_id);
                if (matchBitTestBranch(func, ci, fusion.use_counts, fusion.gp_alu_fused_mem)) |btb| {
                    visitFn(ctx, btb.src);
                } else if (matchAsciiVreduceCmp(func, ci, fusion.opts)) |am| {
                    visitFn(ctx, am.vec_id);
                } else {
                    const bs = scalarByteSize(func.instConst(ci.data.icmp.a).ty) orelse 8;
                    if (constI32Func(func, ci.data.icmp.b, bs) != null) {
                        visitFn(ctx, ci.data.icmp.a);
                    } else if (constI32Func(func, ci.data.icmp.a, bs) != null) {
                        visitFn(ctx, ci.data.icmp.b);
                    } else {
                        visitFn(ctx, ci.data.icmp.a);
                        visitFn(ctx, ci.data.icmp.b);
                    }
                }
            } else {
                visitFn(ctx, cond_id);
            }
            visitFn(ctx, inst.data.select.t);
            visitFn(ctx, inst.data.select.f);
        },
        .br_if => {
            const cond_id = inst.data.br_if.cond;
            if (matchBitmaskBranch(func, cond_id)) |bt| {
                visitFn(ctx, bt.diff);
                visitFn(ctx, bt.mask);
            } else if (fusion.fused_cmp[cond_id.index()]) {
                const bmi = fusion.br_if_mem_imm[cond_id.index()];
                if (bmi.ld != .none) {
                    const ld = func.instConst(bmi.ld);
                    if (bmi.is_bit_test or matchDirectSymCmpImm(func, ld.data.load.ptr, ld.data.load.off, bmi.byte_size, fusion.opts.allowDirectSymPc32()) == null) {
                        visitMemAddr(func, ld.data.load.ptr, ld.data.load.off, fusion.use_counts, ctx, visitFn);
                    }
                } else {
                    const ci = func.instConst(cond_id);
                    if (ci.op == .icmp) {
                        if (matchBitTestRegBranch(func, ci, fusion)) |btr| {
                            visitFn(ctx, btr.src);
                            visitFn(ctx, btr.bit_idx);
                        } else if (matchBitTestBranch(func, ci, fusion.use_counts, fusion.gp_alu_fused_mem)) |btb| {
                            visitFn(ctx, btb.src);
                        } else if (matchBtImmBranch(func, ci, fusion.use_counts, fusion.gp_alu_fused_mem)) |btb| {
                            visitFn(ctx, btb.src);
                        } else if (matchBitTestRegPairBranch(func, ci, fusion.use_counts, fusion.gp_alu_fused_mem)) |btp| {
                            visitFn(ctx, btp.lhs);
                            visitFn(ctx, btp.rhs);
                        } else if (matchVptestCmp(func, ci, fusion.use_counts, fusion.opts)) |vp| {
                            visitFn(ctx, vp.vec_id);
                        } else if (matchAsciiVreduceCmp(func, ci, fusion.opts)) |am| {
                            visitFn(ctx, am.vec_id);
                        } else {
                            const bs = scalarByteSize(func.instConst(ci.data.icmp.a).ty) orelse 8;
                            if (constI32Func(func, ci.data.icmp.b, bs) != null) {
                                visitFn(ctx, ci.data.icmp.a);
                            } else if (constI32Func(func, ci.data.icmp.a, bs) != null) {
                                visitFn(ctx, ci.data.icmp.b);
                            } else if (fusion.fused_cmp_load[ci.data.icmp.b.index()]) {
                                visitFn(ctx, ci.data.icmp.a);
                                const ld = func.instConst(ci.data.icmp.b);
                                if (matchDirectSymCmpImm(func, ld.data.load.ptr, ld.data.load.off, bs, fusion.opts.allowDirectSymPc32()) == null) {
                                    visitMemAddr(func, ld.data.load.ptr, ld.data.load.off, fusion.use_counts, ctx, visitFn);
                                }
                            } else if (fusion.fused_cmp_load[ci.data.icmp.a.index()]) {
                                visitFn(ctx, ci.data.icmp.b);
                                const ld = func.instConst(ci.data.icmp.a);
                                if (matchDirectSymCmpImm(func, ld.data.load.ptr, ld.data.load.off, bs, fusion.opts.allowDirectSymPc32()) == null) {
                                    visitMemAddr(func, ld.data.load.ptr, ld.data.load.off, fusion.use_counts, ctx, visitFn);
                                }
                            } else {
                                visitFn(ctx, ci.data.icmp.a);
                                visitFn(ctx, ci.data.icmp.b);
                            }
                        }
                    } else {
                        visitFn(ctx, ci.data.fcmp.a);
                        visitFn(ctx, ci.data.fcmp.b);
                    }
                }
            } else {
                visitFn(ctx, cond_id);
            }
            const br = func.getBrIf(inst.data.br_if.payload);
            for (func.extraInsts(br.then_args)) |a| visitFn(ctx, a);
            for (func.extraInsts(br.else_args)) |a| visitFn(ctx, a);
        },
        .vbin => {
            const fused_ld = fusion.vbin_fused_mem[iid.index()];
            if (fused_ld != .none) {
                const other = if (inst.data.vbin.a == fused_ld) inst.data.vbin.b else inst.data.vbin.a;
                visitFn(ctx, other);
                const ld = func.instConst(fused_ld);
                visitMemAddr(func, ld.data.load.ptr, ld.data.load.off, fusion.use_counts, ctx, visitFn);
            } else if (matchVpdpWssd(func, inst, fusion.use_counts, fusion.fused_vbin_load, fusion.opts)) |dp| {
                visitFn(ctx, dp.acc);
                visitFn(ctx, dp.a);
                visitFn(ctx, dp.b);
            } else if (matchVrotate(func, inst, fusion.use_counts, fusion.opts)) |rot| {
                visitFn(ctx, rot.src);
                if (rot.cnt != .none) visitFn(ctx, rot.cnt);
            } else if (matchVfunnel(func, inst, fusion.use_counts, fusion.opts)) |fnl| {
                visitFn(ctx, fnl.hi);
                visitFn(ctx, fnl.lo);
                if (fnl.cnt != .none) visitFn(ctx, fnl.cnt);
            } else if (matchVpternlog(func, inst, fusion.use_counts, fusion.fused_vbin_load, fusion.opts)) |tl| {
                visitFn(ctx, tl.a);
                visitFn(ctx, tl.b);
                visitFn(ctx, tl.c);
            } else if (matchVpandn(func, inst, fusion.use_counts, fusion.fused_vbin_load)) |pn| {
                visitFn(ctx, pn.not_src);
                visitFn(ctx, pn.other);
            } else {
                visitFn(ctx, inst.data.vbin.a);
                visitFn(ctx, inst.data.vbin.b);
            }
        },
        .vselect => {
            if (matchVcmpBlend(func, inst, fusion.use_counts, fusion.opts)) |cb| {
                visitFn(ctx, cb.ca);
                visitFn(ctx, cb.cb);
                visitFn(ctx, cb.t);
                visitFn(ctx, cb.f);
            } else {
                visitFn(ctx, inst.data.vselect.mask);
                visitFn(ctx, inst.data.vselect.t);
                visitFn(ctx, inst.data.vselect.f);
            }
        },
        .fma => {
            const fused_ld = fusion.fma_fused_mem[iid.index()];
            if (fused_ld != .none) {
                if (inst.data.fma.a != fused_ld) visitFn(ctx, inst.data.fma.a);
                if (inst.data.fma.b != fused_ld) visitFn(ctx, inst.data.fma.b);
                if (inst.data.fma.c != fused_ld) visitFn(ctx, inst.data.fma.c);
                const ld = func.instConst(fused_ld);
                visitMemAddr(func, ld.data.load.ptr, ld.data.load.off, fusion.use_counts, ctx, visitFn);
            } else {
                visitFn(ctx, inst.data.fma.a);
                visitFn(ctx, inst.data.fma.b);
                visitFn(ctx, inst.data.fma.c);
            }
        },
        .vfma => {
            const fused_ld = fusion.fma_fused_mem[iid.index()];
            if (fused_ld != .none) {
                if (inst.data.vfma.a != fused_ld) visitFn(ctx, inst.data.vfma.a);
                if (inst.data.vfma.b != fused_ld) visitFn(ctx, inst.data.vfma.b);
                if (inst.data.vfma.c != fused_ld) visitFn(ctx, inst.data.vfma.c);
                const ld = func.instConst(fused_ld);
                visitMemAddr(func, ld.data.load.ptr, ld.data.load.off, fusion.use_counts, ctx, visitFn);
            } else {
                visitFn(ctx, inst.data.vfma.a);
                visitFn(ctx, inst.data.vfma.b);
                visitFn(ctx, inst.data.vfma.c);
            }
        },
        .vsplat => {
            const fused_ld = fusion.vsplat_fused_mem[iid.index()];
            if (fused_ld != .none) {
                const ld = func.instConst(fused_ld);
                visitMemAddr(func, ld.data.load.ptr, ld.data.load.off, fusion.use_counts, ctx, visitFn);
            } else {
                visitFn(ctx, inst.data.vsplat.a);
            }
        },
        .vinsert => {
            const vi = inst.data.vinsert;
            if (!(inst.ty == .v128 and vi.lane == 0 and (vi.elem == .i32 or vi.elem == .i64) and func.instConst(vi.vec).op == .vzero)) {
                visitFn(ctx, vi.vec);
            }
            visitFn(ctx, vi.val);
        },
        else => {
            const Wrapper = struct {
                inner: @TypeOf(ctx),
                fn call(w: *@This(), ref: InstId) error{}!void {
                    visitFn(w.inner, ref);
                }
            };
            var w: Wrapper = .{ .inner = ctx };
            func.forEachOperand(inst, &w, error{}, Wrapper.call) catch unreachable;
        },
    }
}

pub fn computeCrossBlockLiveness(
    gpa: Allocator,
    func: *const Func,
    cfg: *const cfg_mod.Cfg,
    needed: []const bool,
    fusion: FusionInfo,
) Allocator.Error!CrossBlockLiveness {
    const num_insts = func.insts.items.len;
    const num_blocks = func.blocks.items.len;

    const inst_to_bit = try gpa.alloc(u32, num_insts);
    errdefer gpa.free(inst_to_bit);
    @memset(inst_to_bit, CrossBlockLiveness.NONE);

    // 1. Identify only cross-block SSA values (used in a block != defining block).
    var num_cross: u32 = 0;
    const Indexer = struct {
        func: *const Func,
        cur_bid: BlockId,
        inst_to_bit: []u32,
        num_cross: *u32,
        fn visit(s: *@This(), ref: InstId) void {
            if (ref == .none) return;
            if (s.func.instConst(ref).block == s.cur_bid) return;
            if (s.inst_to_bit[ref.index()] == CrossBlockLiveness.NONE) {
                s.inst_to_bit[ref.index()] = s.num_cross.*;
                s.num_cross.* += 1;
            }
        }
    };
    for (cfg.rpo) |bid| {
        var idx: Indexer = .{
            .func = func,
            .cur_bid = bid,
            .inst_to_bit = inst_to_bit,
            .num_cross = &num_cross,
        };
        for (func.blockConst(bid).insts.items) |iid| {
            if (!needed[iid.index()] or fusion.isEmitSkipped(iid)) continue;
            forEachEffectiveOperand(func, iid, fusion, &idx, Indexer.visit);
        }
    }

    if (num_cross == 0) {
        gpa.free(inst_to_bit);
        return .{ .valid = true };
    }

    const words: usize = (@as(usize, num_cross) + 63) >> 6;
    const total_words = std.math.mul(usize, num_blocks, words) catch {
        gpa.free(inst_to_bit);
        return .{ .valid = false };
    };
    if (total_words > CrossBlockLiveness.MAX_WORDS) {
        gpa.free(inst_to_bit);
        return .{ .valid = false };
    }

    const live_out = try gpa.alloc(u64, total_words);
    errdefer gpa.free(live_out);
    @memset(live_out, 0);

    const live_in = try gpa.alloc(u64, total_words);
    defer gpa.free(live_in);
    @memset(live_in, 0);

    const use_set = try gpa.alloc(u64, total_words);
    defer gpa.free(use_set);
    @memset(use_set, 0);

    const def_set = try gpa.alloc(u64, total_words);
    defer gpa.free(def_set);
    @memset(def_set, 0);

    // 2. Populate per-block `use_set` (cross-block uses) and `def_set` (block params + insts).
    const UseSetter = struct {
        func: *const Func,
        cur_bid: BlockId,
        inst_to_bit: []const u32,
        row: []u64,
        fn visit(s: *@This(), ref: InstId) void {
            if (ref == .none) return;
            if (s.func.instConst(ref).block == s.cur_bid) return;
            const bit = s.inst_to_bit[ref.index()];
            if (bit != CrossBlockLiveness.NONE) {
                s.row[bit >> 6] |= (@as(u64, 1) << @intCast(bit & 63));
            }
        }
    };
    for (cfg.rpo) |bid| {
        const blk = func.blockConst(bid);
        const base = bid.index() * words;
        const urow = use_set[base .. base + words];
        const drow = def_set[base .. base + words];
        for (blk.params.items) |pid| {
            const bit = inst_to_bit[pid.index()];
            if (bit != CrossBlockLiveness.NONE) {
                drow[bit >> 6] |= (@as(u64, 1) << @intCast(bit & 63));
            }
        }
        var us: UseSetter = .{
            .func = func,
            .cur_bid = bid,
            .inst_to_bit = inst_to_bit,
            .row = urow,
        };
        for (blk.insts.items) |iid| {
            const bit = inst_to_bit[iid.index()];
            if (bit != CrossBlockLiveness.NONE) {
                drow[bit >> 6] |= (@as(u64, 1) << @intCast(bit & 63));
            }
            if (!needed[iid.index()] or fusion.isEmitSkipped(iid)) continue;
            forEachEffectiveOperand(func, iid, fusion, &us, UseSetter.visit);
        }
        // `use_set` only records values defined outside `bid`, so `use_set` and `def_set` are disjoint.
        @memcpy(live_in[base .. base + words], urow);
    }

    // 3. Reverse-RPO backward fixed-point dataflow:
    //      live_out[b] = union_{s in succs(b)} live_in[s]
    //      live_in[b]  = use_set[b] | (live_out[b] & ~def_set[b])
    const SuccUnion = struct {
        live_in: []const u64,
        out_row: []u64,
        words: usize,
        fn add(s: *@This(), target: BlockId, _: ir.ExtraRange) error{}!void {
            const tbase = target.index() * s.words;
            const trow = s.live_in[tbase .. tbase + s.words];
            for (0..s.words) |w| {
                s.out_row[w] |= trow[w];
            }
        }
    };
    var changed = true;
    while (changed) {
        changed = false;
        var ri: usize = cfg.rpo.len;
        while (ri > 0) {
            ri -= 1;
            const bid = cfg.rpo[ri];
            const tid = func.blockConst(bid).terminator() orelse continue;
            const base = bid.index() * words;
            const out_row = live_out[base .. base + words];
            var su: SuccUnion = .{ .live_in = live_in, .out_row = out_row, .words = words };
            func.forEachSuccEdge(func.instConst(tid), &su, error{}, SuccUnion.add) catch unreachable;
            const urow = use_set[base .. base + words];
            const drow = def_set[base .. base + words];
            const in_row = live_in[base .. base + words];
            for (0..words) |w| {
                const new_in = urow[w] | (out_row[w] & ~drow[w]);
                if (new_in != in_row[w]) {
                    in_row[w] = new_in;
                    changed = true;
                }
            }
        }
    }

    return .{
        .inst_to_bit = inst_to_bit,
        .live_out = live_out,
        .words_per_block = words,
        .valid = true,
    };
}

/// Returns true iff `target` is read by any emitted instruction in `blk` strictly after `after_idx`,
/// looking through every folded operand tree (`forEachEffectiveOperand`) and terminator edge args.
pub fn isUsedLaterInBlock(
    func: *const Func,
    blk: *const ir.Block,
    after_idx: usize,
    target: InstId,
    fusion: FusionInfo,
) bool {
    const Finder = struct {
        target: InstId,
        found: bool = false,
        fn visit(s: *@This(), ref: InstId) void {
            if (ref == s.target) s.found = true;
        }
    };
    var finder: Finder = .{ .target = target };
    for (blk.insts.items[after_idx + 1 ..]) |later_id| {
        if (fusion.isEmitSkipped(later_id)) continue;
        forEachEffectiveOperand(func, later_id, fusion, &finder, Finder.visit);
        if (finder.found) return true;
    }
    return false;
}

/// Maximum stack-argument byte offset safe to fold into `arg_addr` / `load_arg` without
/// risking signed `i32` overflow in `emit_mir.argAddrDisp` (`arg_addr_base_disp + param_off`).
/// Under `omit_frame_pointer = true`, `arg_addr_base_disp` can reach `max_stack_frame` (262144)
/// + up to 72 bytes of return address & pushed callee-saved GPs (= 262216), so reserving
/// 262400 bytes of headroom guarantees `argAddrDisp` is always overflow-free.
pub const max_arg_addr_off: i64 = std.math.maxInt(i32) - 262_400;

/// Matches a non-volatile, non-atomic scalar `.load` rooted at `.arg_addr(param_index)`
/// (with optional constant `ptr_add` hops and `load.off`), returning the non-negative total
/// byte offset into the caller's stack-argument area when representable by `X86Op.load_arg`.
///
/// Why: Eliminates 2-insn `lea 0x60(%rsp), %rax; mov (%rax), %rax` sequences (e.g. PG
/// `heap_fill_tuple`'s 7th stack parameter) by folding directly into 1-insn `mov 0x60(%rsp), %rax`.
pub fn matchArgAddrLoad(func: *const Func, inst: *const ir.Inst) ?u32 {
    if (inst.op != .load) return null;
    if (inst.data.load.flags.is_volatile or inst.data.load.flags.is_atomic) return null;
    if (inst.ty.isVector()) return null;
    const bs = scalarByteSize(inst.ty) orelse return null;
    if (inst.ty.isFloat() and bs != 4 and bs != 8) return null;

    var cur = inst.data.load.ptr;
    var total_off: i64 = inst.data.load.off;
    var depth: usize = 0;
    while (depth < 4) : (depth += 1) {
        const p = func.instConst(cur);
        switch (p.op) {
            .arg_addr => {
                total_off = std.math.add(i64, total_off, @as(i64, p.data.param_index)) catch return null;
                if (total_off < 0 or total_off > max_arg_addr_off) return null;
                return @intCast(total_off);
            },
            .ptr_add => {
                const rhs = func.instConst(p.data.bin.b);
                if (rhs.op != .iconst) return null;
                total_off = std.math.add(i64, total_off, @bitCast(rhs.data.imm64)) catch return null;
                cur = p.data.bin.a;
            },
            else => return null,
        }
    }
    return null;
}

pub const MemAddrMatch = union(enum) {
    stack: struct { slot: ir.SlotId, disp: i32 },
    /// Frame-pointer SIB `[rbp + idx*scale + (slot_disp + disp)]` with ZERO base register.
    /// `disp` is bounded to `[-2^24, +2^24]` so `slot_disp + disp` cannot overflow `i32`.
    stack_sib: struct { slot: ir.SlotId, index: InstId, scale: u8, disp: i32 },
    sib: struct { base: InstId, index: InstId, scale: u8, disp: i32 },
    reg_disp: struct { base: InstId, disp: i32 },
    reg: InstId,
};

pub fn constI32Func(func: *const Func, id: InstId, byte_size: u8) ?i32 {
    var inst = func.instConst(id);
    if (inst.op == .int_to_ptr) inst = func.instConst(inst.data.un.a);
    if (inst.op != .iconst) return null;
    return fitsI32(inst.data.imm64, byte_size);
}

/// Matches `x - 1` or `x + (-1)` (wrapping at `ty` width, 32 or 64 bits) and returns `x`.
/// Used by `matchBmi1Bls` for BMI1 `blsr` (`x & (x - 1)`) and `blsmsk` (`x ^ (x - 1)`).
pub fn matchSubOne(func: *const Func, id: InstId, ty: ScalarType) ?InstId {
    const inst = func.instConst(id);
    if (inst.ty != ty) return null;
    const mask: u64 = if (ty == .i64) std.math.maxInt(u64) else std.math.maxInt(u32);
    if (inst.op == .sub) {
        const b = func.instConst(inst.data.bin.b);
        if (b.op == .iconst and (b.data.imm64 & mask) == 1) return inst.data.bin.a;
    } else if (inst.op == .add) {
        const b = func.instConst(inst.data.bin.b);
        if (b.op == .iconst and (b.data.imm64 & mask) == mask) return inst.data.bin.a;
        const a = func.instConst(inst.data.bin.a);
        if (a.op == .iconst and (a.data.imm64 & mask) == mask) return inst.data.bin.b;
    }
    return null;
}

/// Matches `-x` (`neg(x)` or `sub(0, x)`) at `ty` width and returns `x`.
/// Used by `matchBmi1Bls` for BMI1 `blsi` (`x & -x`).
pub fn matchNeg(func: *const Func, id: InstId, ty: ScalarType) ?InstId {
    const inst = func.instConst(id);
    if (inst.ty != ty) return null;
    if (inst.op == .neg) return inst.data.un.a;
    if (inst.op == .sub) {
        const mask: u64 = if (ty == .i64) std.math.maxInt(u64) else std.math.maxInt(u32);
        const a = func.instConst(inst.data.bin.a);
        if (a.op == .iconst and (a.data.imm64 & mask) == 0) return inst.data.bin.b;
    }
    return null;
}

/// Matches BMI1 lowest-set-bit idioms on 32/64-bit `bit_and` / `bit_xor` when BMI1 is enabled:
///   - `blsr`:   `x & (x - 1)` or `(x - 1) & x` (reset lowest set bit)
///   - `blsi`:   `x & (-x)`    or `(-x) & x`    (extract lowest set isolated bit)
///   - `blsmsk`: `x ^ (x - 1)` or `(x - 1) ^ x` (mask up to lowest set bit)
///
/// Why safe across blocks: `src` is already a direct operand of `inst`, so it is guaranteed
/// to dominate `inst`, and `DemandHelper` automatically dead-eliminates single-use `sub`/`neg`.
pub fn matchBmi1Bls(func: *const Func, inst: *const ir.Inst, opts: IselOptions) ?struct { op: X86Op, src: InstId } {
    if (!opts.has_bmi) return null;
    if (inst.ty != .i32 and inst.ty != .i64) return null;
    const a = inst.data.bin.a;
    const b = inst.data.bin.b;
    switch (inst.op) {
        .bit_and => {
            if (matchSubOne(func, b, inst.ty)) |x| {
                if (x == a) return .{ .op = .blsr, .src = a };
            }
            if (matchSubOne(func, a, inst.ty)) |x| {
                if (x == b) return .{ .op = .blsr, .src = b };
            }
            if (matchNeg(func, b, inst.ty)) |x| {
                if (x == a) return .{ .op = .blsi, .src = a };
            }
            if (matchNeg(func, a, inst.ty)) |x| {
                if (x == b) return .{ .op = .blsi, .src = b };
            }
        },
        .bit_xor => {
            if (matchSubOne(func, b, inst.ty)) |x| {
                if (x == a) return .{ .op = .blsmsk, .src = a };
            }
            if (matchSubOne(func, a, inst.ty)) |x| {
                if (x == b) return .{ .op = .blsmsk, .src = b };
            }
        },
        else => {},
    }
    return null;
}

/// Matches BMI1 `andn` (`(~not_src) & other`) on 32/64-bit `bit_and` when BMI1 is enabled.
///
/// Why safe across blocks: if `bit_not(x)` dominates `bit_and`, then `x` also dominates
/// `bit_and`, so replacing `bit_and(bit_not(x), y)` with 3-address `andn(x, y)` preserves
/// SSA dominance and lets DemandHelper dead-eliminate single-use `bit_not` instructions.
pub fn matchAndn(func: *const Func, inst: *const ir.Inst, opts: IselOptions) ?struct { not_src: InstId, other: InstId } {
    if (!opts.has_bmi or inst.op != .bit_and) return null;
    if (inst.ty != .i32 and inst.ty != .i64) return null;
    const a_inst = func.instConst(inst.data.bin.a);
    if (a_inst.op == .bit_not and a_inst.ty == inst.ty) {
        return .{ .not_src = a_inst.data.un.a, .other = inst.data.bin.b };
    }
    const b_inst = func.instConst(inst.data.bin.b);
    if (b_inst.op == .bit_not and b_inst.ty == inst.ty) {
        return .{ .not_src = b_inst.data.un.a, .other = inst.data.bin.a };
    }
    return null;
}

/// Extracts `(index, signed_delta)` from 64-bit `add(idx, c)`, `add(c, idx)`, or `sub(idx, c)`.
pub fn matchIndexDelta(func: *const Func, id: InstId) ?struct { index: InstId, delta: i64 } {
    const inst = func.instConst(id);
    if (inst.ty != .i64) return null;
    if (inst.op == .add) {
        if (constI32Func(func, inst.data.bin.b, 8)) |c| {
            return .{ .index = inst.data.bin.a, .delta = c };
        }
        if (constI32Func(func, inst.data.bin.a, 8)) |c| {
            return .{ .index = inst.data.bin.b, .delta = c };
        }
    } else if (inst.op == .sub) {
        if (constI32Func(func, inst.data.bin.b, 8)) |c| {
            return .{ .index = inst.data.bin.a, .delta = -@as(i64, c) };
        }
    }
    return null;
}

/// Returns true when peeling `delta_id = add/sub(base_idx, c)` into an SIB displacement
/// would extend `base_idx`'s live range past its only use while `delta_id` is already live
/// elsewhere (e.g. rotated pre-increment search loops `i_next = i + 1; load a[i_next]; br_if(..., i_next)`).
/// Leaving `delta_id` unpeeled lets `add/sub` update `base_idx` in-place (`addq $1, %rbx`)
/// and lets the load index `delta_id` at `disp=0` (`movq (%rdx,%rbx,8)`), avoiding `leaq`
/// plus a backedge register copy and unconditional `jmp`.
/// Returns true iff peeling `delta_id = add/sub(base_idx, c)` inside a memory address in
/// `use_block` would extend `base_idx`'s live range without eliminating `delta_id`:
/// - `use_counts[base_idx] == 1`: `base_idx` is otherwise dead immediately after `delta_id`.
/// - `delta_inst.block != use_block`: `delta_id` is already computed in a dominating block
///   with multiple uses, so peeling back to `base_idx` saves zero instructions/latency while
///   enlarging the SIB encoding with `disp` and resurrecting `base_idx` across blocks
///   (breaking in-place `add $1, %idx` coalescing in multi-block scanner loops).
pub inline fn shouldSkipIndexDeltaPeel(
    func: *const Func,
    use_block: ir.BlockId,
    delta_id: InstId,
    base_idx: InstId,
    use_counts: []const u32,
) bool {
    if (use_counts[delta_id.index()] <= 1) return false;
    return use_counts[base_idx.index()] == 1 or func.instConst(delta_id).block != use_block;
}

pub const ScaledShiftMatch = struct { index: InstId, scale: u8, disp: i32 };

/// Matches scaled offset `shl(idx_or_add_sub, k)` (`k in 1..3`) folding any constant index
/// offset `±c` into `disp64 = base_off64 + delta * (1 << k)` if it fits in signed `i32`.
/// Never peels `sh_a` when `gp_alu_fused_mem` claimed `sh_a` (belt-and-suspenders against
/// crashing on a dead fused load vreg).
pub fn matchScaledShiftOpt(
    func: *const Func,
    off_id: InstId,
    base_off64: i64,
    use_counts: []const u32,
    gp_alu_fused_mem: ?[]const InstId,
) ?ScaledShiftMatch {
    const off_inst = func.instConst(off_id);
    if (off_inst.op != .shl or off_inst.ty != .i64) return null;
    const sh_k = func.instConst(off_inst.data.bin.b);
    if (sh_k.op != .iconst or sh_k.data.imm64 < 1 or sh_k.data.imm64 > 3) return null;
    const shift: u3 = @intCast(sh_k.data.imm64);
    const scale: u8 = @as(u8, 1) << shift;
    const sh_a = off_inst.data.bin.a;
    const sh_a_fused = if (gp_alu_fused_mem) |fm| fm[sh_a.index()] != .none else false;
    if (!sh_a_fused) {
        if (matchIndexDelta(func, sh_a)) |id_delta| {
            if (!shouldSkipIndexDeltaPeel(func, off_inst.block, sh_a, id_delta.index, use_counts)) {
                const scaled_c: i64 = id_delta.delta * @as(i64, scale);
                const sum64: i64 = base_off64 + scaled_c;
                if (sum64 >= std.math.minInt(i32) and sum64 <= std.math.maxInt(i32)) {
                    return .{ .index = id_delta.index, .scale = scale, .disp = @intCast(sum64) };
                }
            }
        }
    }
    if (base_off64 >= std.math.minInt(i32) and base_off64 <= std.math.maxInt(i32)) {
        return .{ .index = sh_a, .scale = scale, .disp = @intCast(base_off64) };
    }
    return null;
}

pub fn matchScaledShift(func: *const Func, off_id: InstId, base_off64: i64, use_counts: []const u32) ?ScaledShiftMatch {
    return matchScaledShiftOpt(func, off_id, base_off64, use_counts, null);
}

/// Matches 64-bit / pointer scaled-index address arithmetic `ptr_add(base, shl(idx ± c, k))`
/// (or commutative `add`) with `k in 1..3`, folding both the shift and add into a single
/// x86_64 `lea dst, [base + idx*scale + disp]` (`X86Op.lea_sib`).
pub fn matchLeaSib(
    func: *const Func,
    inst: *const ir.Inst,
    use_counts: []const u32,
    gp_alu_fused_mem: []const InstId,
) ?struct { base: InstId, index: InstId, scale: u8, disp: i32 } {
    if (inst.ty != .ptr and inst.ty != .i64) return null;
    if (inst.op != .ptr_add and inst.op != .add) return null;
    if (matchScaledShiftOpt(func, inst.data.bin.b, 0, use_counts, gp_alu_fused_mem)) |sc| {
        return .{ .base = inst.data.bin.a, .index = sc.index, .scale = sc.scale, .disp = sc.disp };
    }
    if (inst.op == .add) {
        if (matchScaledShiftOpt(func, inst.data.bin.a, 0, use_counts, gp_alu_fused_mem)) |sc| {
            return .{ .base = inst.data.bin.b, .index = sc.index, .scale = sc.scale, .disp = sc.disp };
        }
    }
    return null;
}

/// Unwraps `stack_addr(slot, off0)` or `ptr_add(stack_addr(slot, off0), iconst d)` into
/// `(slot, total_disp)` when `slot_off + d + extra_disp64` lies in `[-2^24, +2^24]`.
///
/// Why: `frame_layout` bounds every local slot displacement to `[-256 KiB, -1]`, so
/// capping the folded offset at `±16 MiB` guarantees `slot_disps[slot] + disp` fits
/// safely inside signed `i32` with >2 GiB headroom (no `r10` fallback needed in `emit_mir`).
/// Larger displacements return `null`, cleanly falling back to `lea` + reg-base `.sib`.
pub fn matchStackBase(func: *const Func, base_id: InstId, extra_disp64: i64) ?struct { slot: ir.SlotId, disp: i32 } {
    const max_stack_sib_disp: i64 = 1 << 24;
    const base_inst = func.instConst(base_id);
    if (base_inst.op == .stack_addr) {
        if (base_inst.data.slot_off.off > std.math.maxInt(i32)) return null;
        const sum64: i64 = @as(i64, @intCast(base_inst.data.slot_off.off)) + extra_disp64;
        if (sum64 >= -max_stack_sib_disp and sum64 <= max_stack_sib_disp) {
            return .{ .slot = base_inst.data.slot_off.slot, .disp = @intCast(sum64) };
        }
        return null;
    }
    if (base_inst.op == .ptr_add) {
        const off_i = func.instConst(base_inst.data.bin.b);
        if (off_i.op == .iconst) {
            if (fitsI32(off_i.data.imm64, 8)) |d| {
                const inner = func.instConst(base_inst.data.bin.a);
                if (inner.op == .stack_addr and inner.data.slot_off.off <= std.math.maxInt(i32)) {
                    const sum64: i64 = @as(i64, @intCast(inner.data.slot_off.off)) + @as(i64, d) + extra_disp64;
                    if (sum64 >= -max_stack_sib_disp and sum64 <= max_stack_sib_disp) {
                        return .{ .slot = inner.data.slot_off.slot, .disp = @intCast(sum64) };
                    }
                }
            }
        }
    }
    return null;
}

pub fn matchSibOrStackSib(
    func: *const Func,
    base: InstId,
    index: InstId,
    scale: u8,
    disp: i32,
) MemAddrMatch {
    if (matchStackBase(func, base, disp)) |sb| {
        return .{ .stack_sib = .{
            .slot = sb.slot,
            .index = index,
            .scale = scale,
            .disp = sb.disp,
        } };
    }
    return .{ .sib = .{
        .base = base,
        .index = index,
        .scale = scale,
        .disp = disp,
    } };
}

pub fn matchMemAddr(func: *const Func, ptr_id: InstId, base_off: i32, use_counts: []const u32) MemAddrMatch {
    return matchMemAddrDepth(func, ptr_id, base_off, use_counts, 0);
}

pub fn matchMemAddrDepth(func: *const Func, ptr_id: InstId, base_off: i32, use_counts: []const u32, depth: u8) MemAddrMatch {
    const ptr_inst = func.instConst(ptr_id);
    if (ptr_inst.op == .stack_addr) {
        if (ptr_inst.data.slot_off.off <= std.math.maxInt(i32)) {
            if (std.math.add(i32, @intCast(ptr_inst.data.slot_off.off), base_off)) |total_disp| {
                if (total_disp >= 0 and total_disp <= (1 << 24)) {
                    return .{ .stack = .{ .slot = ptr_inst.data.slot_off.slot, .disp = total_disp } };
                }
            } else |_| {}
        }
        return .{ .reg = ptr_id };
    }
    if (ptr_inst.op == .ptr_add) {
        var pa_base = ptr_inst.data.bin.a;
        const pa_off = ptr_inst.data.bin.b;
        const off_inst = func.instConst(pa_off);
        var eff_base_off: i32 = base_off;

        // Pattern 1: `ptr_add(base, iconst d)` -> `[base + base_off + d]` (or stack slot / nested SIB!)
        if (off_inst.op == .iconst) {
            if (fitsI32(off_inst.data.imm64, 8)) |d| {
                if (std.math.add(i32, base_off, d)) |total_disp| {
                    const base_inst = func.instConst(pa_base);
                    if (base_inst.op == .stack_addr and base_inst.data.slot_off.off <= std.math.maxInt(i32)) {
                        if (std.math.add(i32, @intCast(base_inst.data.slot_off.off), total_disp)) |slot_disp| {
                            if (slot_disp >= 0 and slot_disp <= (1 << 24)) {
                                return .{ .stack = .{ .slot = base_inst.data.slot_off.slot, .disp = slot_disp } };
                            }
                        } else |_| {}
                    }
                    // Fold `ptr_add(ptr_add(stack_addr_or_base, idx * scale), iconst d)` into
                    // a single `.stack_sib` / `.sib` / `.stack` / `.reg_disp` with combined displacement.
                    if (depth == 0 and base_inst.op == .ptr_add) {
                        const sub = matchMemAddrDepth(func, pa_base, total_disp, use_counts, 1);
                        switch (sub) {
                            .stack, .stack_sib, .sib, .reg_disp => return sub,
                            .reg => {},
                        }
                    }
                    return .{ .reg_disp = .{ .base = pa_base, .disp = total_disp } };
                } else |_| {}
            }
            return .{ .reg = ptr_id };
        }

        // Unwrap inner struct-field constant offset: `ptr_add(ptr_add(base, iconst d), idx*scale)`
        // (e.g. `&owner->arr[i]` -> `0x28(%rdi,%rax,1)` and `&owner->arr[i].kind` at `depth == 1`
        // -> `0x30(%rdi,%rax,1)` with zero `lea`, freeing a GP register across loops such as
        // `ResourceOwnerForget`).
        // Keep `sym_addr` displacements exceeding `±16 MiB` unwrapped to match `matchStaticSymSib`.
        if (depth <= 1) {
            const base_inst = func.instConst(pa_base);
            if (base_inst.op == .ptr_add) {
                const inner_off = func.instConst(base_inst.data.bin.b);
                if (inner_off.op == .iconst) {
                    if (fitsI32(inner_off.data.imm64, 8)) |d| {
                        if (std.math.add(i32, base_off, d)) |combined| {
                            const inner_base = func.instConst(base_inst.data.bin.a);
                            const sym_ok = inner_base.op != .sym_addr or (combined >= -(1 << 24) and combined <= (1 << 24));
                            if (sym_ok) {
                                pa_base = base_inst.data.bin.a;
                                eff_base_off = combined;
                            }
                        } else |_| {}
                    }
                }
            }
        }

        // Pattern 2: `ptr_add(base, shl(idx_or_add_sub, k))` with `k in 1..3`
        // -> `[base + idx*(1<<k) + base_off ± c*(1<<k)]` (or `[rbp + idx*(1<<k) + disp]`)
        if (matchScaledShift(func, pa_off, eff_base_off, use_counts)) |sc| {
            return matchSibOrStackSib(func, pa_base, sc.index, sc.scale, sc.disp);
        }

        // Pattern 3: `ptr_add(base, add/sub(X, c))` -> folds nested `shl(add/sub(idx, d), k)`
        // or flat `[base + X*1 + base_off ± c]` (or `[rbp + X*1 + disp]`).
        if (matchIndexDelta(func, pa_off)) |outer| {
            const outer_disp64: i64 = @as(i64, eff_base_off) + outer.delta;
            if (matchScaledShift(func, outer.index, outer_disp64, use_counts)) |sc| {
                return matchSibOrStackSib(func, pa_base, sc.index, sc.scale, sc.disp);
            }
            if (!shouldSkipIndexDeltaPeel(func, ptr_inst.block, pa_off, outer.index, use_counts) and
                outer_disp64 >= std.math.minInt(i32) and outer_disp64 <= std.math.maxInt(i32))
            {
                return matchSibOrStackSib(func, pa_base, outer.index, 1, @intCast(outer_disp64));
            }
        }

        // Pattern 4: `ptr_add(base, idx)` -> `[base + idx*1 + base_off]` (or `[rbp + idx*1 + disp]`)
        if (off_inst.ty == .i64) {
            return matchSibOrStackSib(func, pa_base, pa_off, 1, eff_base_off);
        }
    }
    return .{ .reg = ptr_id };
}

/// Matches a direct static `.uav` or non-extern `.nav` SIB read address
/// `[sym + idx*scale + disp]` (supporting both `ptr_add(ptr_add(sym, idx*scale), const_off)`
/// and `ptr_add(ptr_add(sym, const_off), idx*scale)` with `disp` bounded to `[-16 MiB, +16 MiB]`).
///
/// Only called for read-only instructions with NO trailing immediate operand (`load`,
/// `zext(load)`, `gp_alu_mem`) on non-PIC small-model ELF targets (`allow_abs_sym_sib`),
/// so `Emit.zig`'s `R_X86_64_32S` relocation at `end_offset - 4` with `r_addend = disp` is exact.
pub fn matchStaticSymSib(
    func: *const Func,
    ptr_id: InstId,
    base_off: i32,
    use_counts: []const u32,
) ?struct { sym_kind: ir.SymKind, sym_id: u32, index: InstId, scale: u8, disp: i32 } {
    const max_sym_sib_disp: i32 = 1 << 24;
    switch (matchMemAddr(func, ptr_id, base_off, use_counts)) {
        .sib => |s| {
            var sym_inst = func.instConst(s.base);
            var total_disp: i32 = s.disp;
            // Also unwrap inner constant offset: `ptr_add(ptr_add(sym_addr, const_off), idx*scale)`.
            if (sym_inst.op == .ptr_add) {
                const off_i = func.instConst(sym_inst.data.bin.b);
                if (off_i.op == .iconst) {
                    if (fitsI32(off_i.data.imm64, 8)) |d| {
                        total_disp = std.math.add(i32, total_disp, d) catch return null;
                        sym_inst = func.instConst(sym_inst.data.bin.a);
                    }
                }
            }
            if (total_disp < -max_sym_sib_disp or total_disp > max_sym_sib_disp) return null;
            if (sym_inst.op == .sym_addr and
                (sym_inst.data.sym.kind == .uav or
                    (sym_inst.data.sym.kind == .nav and !sym_inst.data.sym.is_extern)))
            {
                return .{
                    .sym_kind = sym_inst.data.sym.kind,
                    .sym_id = sym_inst.data.sym.id,
                    .index = s.index,
                    .scale = s.scale,
                    .disp = total_disp,
                };
            }
            return null;
        },
        else => return null,
    }
}

/// Per-block deduplication cache entry mapping a BMI1 `bextr` `(ctrl, bs)` pair to the
/// hoisted/rematerializable GP VReg holding its `mov_imm` control word in the current block,
/// avoiding duplicate preheader constants when multiple extracts share the same slice (e.g. CRC32C).
pub const BextrCtrlEntry = struct {
    ctrl: u16 = 0,
    bs: u8 = 0,
    vreg: VReg = .none,
};

pub const NONE_CARRY_PLAN: u32 = std.math.maxInt(u32);

/// Planned 2-limb carry/borrow fusion (`X86Op.add_sub_carry`) pairing `lo_id` and `hi_id`
/// in the same basic block into one `add/sub; adc/sbb` VInst emitted at `emit_at`.
pub const AddSubCarryPlan = struct {
    lo_id: InstId = .none,
    hi_id: InstId = .none,
    emit_at: InstId = .none,
    a_lo: InstId = .none,
    b_lo: InstId = .none,
    a_hi: InstId = .none,
    b_hi: InstId = .none,
    lo_imm32: i32 = 0,
    hi_imm32: i32 = 0,
    is_sub: bool = false,
    lo_has_imm: bool = false,
    hi_has_imm: bool = false,
};

/// Scans basic block `bid` to pair 2-limb 128-bit (or 64-bit) carry/borrow arithmetic into
/// single-VInst `add; adc` / `sub; sbb` plans (`X86Op.add_sub_carry`):
/// - Add: `lo = add(a_lo, b_lo); c = zext(icmp ult lo, a_lo|b_lo); hi = add(add(a_hi, b_hi), c)`
///   (including symmetric `ugt`, `add(a_hi, add(b_hi, c))`, and `b_hi == 0` -> `adc a_hi, 0`).
/// - Sub: `lo = sub(a_lo, b_lo); b = zext(icmp ult a_lo, b_lo); hi = sub(sub(a_hi, b_hi), b)`
///   (including `ugt`, `lo >u a_lo`, `a_lo == 0` for `b_lo == 1`, `b_lo != 0` for `a_lo == 0`,
///   `sub(a_hi, add(b_hi, b))`, and `b_hi == 0` -> `sbb a_hi, 0`).
///
/// Soundness: verifies exact intra-block SSA dominance for `emit_at` (either `lo_id` when
/// all 4 inputs precede `lo_id`, or `hi_id` when no non-absorbed instruction between `lo_id`
/// and `hi_id` reads `lo_id`).
pub fn matchAddSubCarryInBlock(
    gpa: Allocator,
    func: *const Func,
    bid: BlockId,
    use_counts: []const u32,
    fused_rmw_alu: []const bool,
    inst_pos: []u32,
    plans: *std.ArrayListUnmanaged(AddSubCarryPlan),
    carry_idx: []u32,
    absorbed: []bool,
) Allocator.Error!void {
    const blk = func.blockConst(bid);
    const insts = blk.insts.items;
    if (insts.len < 3) return;

    const NOT_IN_BLK: u32 = std.math.maxInt(u32);
    for (insts, 0..) |iid, pos| {
        inst_pos[iid.index()] = @intCast(pos);
    }
    defer {
        for (insts) |iid| inst_pos[iid.index()] = NOT_IN_BLK;
    }

    const availBefore = struct {
        fn check(f: *const Func, b: BlockId, pos_arr: []const u32, id: InstId, limit: usize) bool {
            if (id == .none) return true;
            const ins = f.instConst(id);
            if (ins.block != b or ins.op == .block_param) return true;
            const p = pos_arr[id.index()];
            return p != std.math.maxInt(u32) and p < limit;
        }
    }.check;

    const matchAddCarryLo = struct {
        fn match(
            f: *const Func,
            b: BlockId,
            ty: ScalarType,
            zext_id: InstId,
            rmw_alu: []const bool,
            c_idx: []const u32,
            abs_arr: []const bool,
        ) ?struct { lo_id: InstId, cmp_id: InstId } {
            const zi = f.instConst(zext_id);
            if (zi.op != .zext or zi.ty != ty or zi.block != b) return null;
            const cmp_id = zi.data.un.a;
            const ci = f.instConst(cmp_id);
            if (ci.op != .icmp or ci.block != b) return null;
            const lo_cand, const limb_cand = switch (ci.data.icmp.cond) {
                .ult => .{ ci.data.icmp.a, ci.data.icmp.b },
                .ugt => .{ ci.data.icmp.b, ci.data.icmp.a },
                else => return null,
            };
            if (lo_cand == .none or limb_cand == .none) return null;
            const li = f.instConst(lo_cand);
            if (li.op != .add or li.ty != ty or li.block != b) return null;
            if (rmw_alu[lo_cand.index()] or c_idx[lo_cand.index()] != NONE_CARRY_PLAN or abs_arr[lo_cand.index()]) return null;
            if (li.data.bin.a != limb_cand and li.data.bin.b != limb_cand) return null;
            return .{ .lo_id = lo_cand, .cmp_id = cmp_id };
        }
    }.match;

    const matchSubBorrowLo = struct {
        fn match(
            f: *const Func,
            b: BlockId,
            blk_insts: []const InstId,
            hi_pos: usize,
            ty: ScalarType,
            zext_id: InstId,
            forbid_id: InstId,
            rmw_alu: []const bool,
            c_idx: []const u32,
            abs_arr: []const bool,
        ) ?struct { lo_id: InstId, cmp_id: InstId } {
            const zi = f.instConst(zext_id);
            if (zi.op != .zext or zi.ty != ty or zi.block != b) return null;
            const cmp_id = zi.data.un.a;
            const ci = f.instConst(cmp_id);
            if (ci.op != .icmp or ci.block != b) return null;
            const cond = ci.data.icmp.cond;
            const ca = ci.data.icmp.a;
            const cb = ci.data.icmp.b;
            if (f.instConst(ca).ty != ty or f.instConst(cb).ty != ty) return null;

            // Direct form: `lo >u a_lo` or `a_lo <u lo` where `lo = sub(a_lo, b_lo)`.
            if (cond == .ugt or cond == .ult) {
                const lo_cand = if (cond == .ugt) ca else cb;
                const a_cand = if (cond == .ugt) cb else ca;
                const li = f.instConst(lo_cand);
                if (li.op == .sub and li.ty == ty and li.block == b and
                    lo_cand != forbid_id and li.data.bin.a == a_cand and
                    !rmw_alu[lo_cand.index()] and c_idx[lo_cand.index()] == NONE_CARRY_PLAN and !abs_arr[lo_cand.index()])
                {
                    return .{ .lo_id = lo_cand, .cmp_id = cmp_id };
                }
            }

            // Standard form (`lowerArith128`): `borrow = (a_lo <u b_lo)` paired with nearby `lo = sub(a_lo, b_lo)`.
            const start_pos: usize = if (hi_pos > 24) hi_pos - 24 else 0;
            var j: usize = hi_pos;
            while (j > start_pos) {
                j -= 1;
                const cand_id = blk_insts[j];
                if (cand_id == forbid_id) continue;
                if (rmw_alu[cand_id.index()] or c_idx[cand_id.index()] != NONE_CARRY_PLAN or abs_arr[cand_id.index()]) continue;
                const li = f.instConst(cand_id);
                if (li.op != .sub or li.ty != ty) continue;
                const a_lo = li.data.bin.a;
                const b_lo = li.data.bin.b;
                const matched = switch (cond) {
                    .ult => ca == a_lo and cb == b_lo,
                    .ugt => cb == a_lo and ca == b_lo,
                    .eq => blk_eq: {
                        const b_c = rawConstU64(f, b_lo) orelse break :blk_eq false;
                        if (b_c != 1) break :blk_eq false;
                        break :blk_eq (ca == a_lo and (rawConstU64(f, cb) orelse 1) == 0) or
                            (cb == a_lo and (rawConstU64(f, ca) orelse 1) == 0);
                    },
                    .ne => blk_ne: {
                        const a_c = rawConstU64(f, a_lo) orelse break :blk_ne false;
                        if (a_c != 0) break :blk_ne false;
                        break :blk_ne (ca == b_lo and (rawConstU64(f, cb) orelse 1) == 0) or
                            (cb == b_lo and (rawConstU64(f, ca) orelse 1) == 0);
                    },
                    else => false,
                };
                if (matched) return .{ .lo_id = cand_id, .cmp_id = cmp_id };
            }
            return null;
        }
    }.match;

    for (insts, 0..) |hi_id, hi_pos| {
        if (fused_rmw_alu[hi_id.index()] or carry_idx[hi_id.index()] != NONE_CARRY_PLAN or absorbed[hi_id.index()]) continue;
        const hi = func.instConst(hi_id);
        if ((hi.op != .add and hi.op != .sub) or (hi.ty != .i32 and hi.ty != .i64)) continue;
        const bs: u8 = if (hi.ty == .i64) 8 else 4;
        const is_sub = hi.op == .sub;

        var lo_id: InstId = .none;
        var cmp_id: InstId = .none;
        var zext_id: InstId = .none;
        var abs_id: InstId = .none;
        var a_hi: InstId = .none;
        var b_hi: InstId = .none;
        var hi_has_imm = false;
        var hi_imm32: i32 = 0;

        if (!is_sub) {
            // Try `add(hi0, carry_zext)` / `add(carry_zext, hi0)` first, then `add(a_hi, add(b_hi, carry_zext))`.
            const pairs = [2][2]InstId{ .{ hi.data.bin.a, hi.data.bin.b }, .{ hi.data.bin.b, hi.data.bin.a } };
            for (pairs) |pair| {
                if (matchAddCarryLo(func, bid, hi.ty, pair[1], fused_rmw_alu, carry_idx, absorbed)) |m| {
                    lo_id = m.lo_id;
                    cmp_id = m.cmp_id;
                    zext_id = pair[1];
                    const hi0_id = pair[0];
                    const hi0 = func.instConst(hi0_id);
                    if (hi0.op == .add and hi0.ty == hi.ty and hi0.block == bid and
                        hi0_id != lo_id and use_counts[hi0_id.index()] == 1 and
                        !fused_rmw_alu[hi0_id.index()] and carry_idx[hi0_id.index()] == NONE_CARRY_PLAN and !absorbed[hi0_id.index()])
                    {
                        abs_id = hi0_id;
                        a_hi = hi0.data.bin.a;
                        b_hi = hi0.data.bin.b;
                    } else {
                        a_hi = hi0_id;
                        hi_has_imm = true;
                        hi_imm32 = 0;
                    }
                    break;
                }
            }
            if (lo_id == .none) {
                for (pairs) |pair| {
                    const inner_id = pair[1];
                    const inner = func.instConst(inner_id);
                    if (inner.op != .add or inner.ty != hi.ty or inner.block != bid) continue;
                    if (use_counts[inner_id.index()] != 1 or fused_rmw_alu[inner_id.index()] or
                        carry_idx[inner_id.index()] != NONE_CARRY_PLAN or absorbed[inner_id.index()]) continue;
                    const ipairs = [2][2]InstId{ .{ inner.data.bin.a, inner.data.bin.b }, .{ inner.data.bin.b, inner.data.bin.a } };
                    for (ipairs) |ip| {
                        if (matchAddCarryLo(func, bid, hi.ty, ip[1], fused_rmw_alu, carry_idx, absorbed)) |m| {
                            if (m.lo_id == inner_id) continue;
                            lo_id = m.lo_id;
                            cmp_id = m.cmp_id;
                            zext_id = ip[1];
                            abs_id = inner_id;
                            a_hi = pair[0];
                            b_hi = ip[0];
                            break;
                        }
                    }
                    if (lo_id != .none) break;
                }
            }
        } else {
            // Try `sub(hi0, borrow_zext)` first, then `sub(a_hi, add(b_hi, borrow_zext))`.
            if (matchSubBorrowLo(func, bid, insts, hi_pos, hi.ty, hi.data.bin.b, hi.data.bin.a, fused_rmw_alu, carry_idx, absorbed)) |m| {
                lo_id = m.lo_id;
                cmp_id = m.cmp_id;
                zext_id = hi.data.bin.b;
                const hi0_id = hi.data.bin.a;
                const hi0 = func.instConst(hi0_id);
                if (hi0.op == .sub and hi0.ty == hi.ty and hi0.block == bid and
                    hi0_id != lo_id and use_counts[hi0_id.index()] == 1 and
                    !fused_rmw_alu[hi0_id.index()] and carry_idx[hi0_id.index()] == NONE_CARRY_PLAN and !absorbed[hi0_id.index()])
                {
                    abs_id = hi0_id;
                    a_hi = hi0.data.bin.a;
                    b_hi = hi0.data.bin.b;
                } else {
                    a_hi = hi0_id;
                    hi_has_imm = true;
                    hi_imm32 = 0;
                }
            } else {
                const inner_id = hi.data.bin.b;
                const inner = func.instConst(inner_id);
                if (inner.op == .add and inner.ty == hi.ty and inner.block == bid and
                    use_counts[inner_id.index()] == 1 and !fused_rmw_alu[inner_id.index()] and
                    carry_idx[inner_id.index()] == NONE_CARRY_PLAN and !absorbed[inner_id.index()])
                {
                    const ipairs = [2][2]InstId{ .{ inner.data.bin.a, inner.data.bin.b }, .{ inner.data.bin.b, inner.data.bin.a } };
                    for (ipairs) |ip| {
                        if (matchSubBorrowLo(func, bid, insts, hi_pos, hi.ty, ip[1], inner_id, fused_rmw_alu, carry_idx, absorbed)) |m| {
                            lo_id = m.lo_id;
                            cmp_id = m.cmp_id;
                            zext_id = ip[1];
                            abs_id = inner_id;
                            a_hi = hi.data.bin.a;
                            b_hi = ip[0];
                            break;
                        }
                    }
                }
            }
        }

        if (lo_id == .none or lo_id == hi_id) continue;
        const lo = func.instConst(lo_id);
        const a_lo = lo.data.bin.a;
        var b_lo = lo.data.bin.b;
        var lo_has_imm = false;
        var lo_imm32: i32 = 0;
        if (constI32Func(func, b_lo, bs)) |imm| {
            lo_has_imm = true;
            lo_imm32 = imm;
            b_lo = .none;
        }

        if (!hi_has_imm) {
            if (constI32Func(func, b_hi, bs)) |imm| {
                hi_has_imm = true;
                hi_imm32 = imm;
                b_hi = .none;
            } else if (!is_sub) {
                if (constI32Func(func, a_hi, bs)) |imm| {
                    hi_has_imm = true;
                    hi_imm32 = imm;
                    a_hi = b_hi;
                    b_hi = .none;
                }
            }
        }

        // Never allow `hi`'s inputs to depend on `lo_id` (self-dependency inside one VInst).
        if (a_hi == lo_id or b_hi == lo_id) continue;

        const lo_pos = inst_pos[lo_id.index()];
        if (lo_pos == NOT_IN_BLK) continue;

        var emit_at: InstId = .none;
        if (lo_pos < hi_pos) {
            if (availBefore(func, bid, inst_pos, a_lo, lo_pos) and
                availBefore(func, bid, inst_pos, b_lo, lo_pos) and
                availBefore(func, bid, inst_pos, a_hi, lo_pos) and
                availBefore(func, bid, inst_pos, b_hi, lo_pos))
            {
                emit_at = lo_id;
            } else if (availBefore(func, bid, inst_pos, a_lo, hi_pos) and
                availBefore(func, bid, inst_pos, b_lo, hi_pos) and
                availBefore(func, bid, inst_pos, a_hi, hi_pos) and
                availBefore(func, bid, inst_pos, b_hi, hi_pos))
            {
                // Verify no non-absorbed instruction strictly between `lo_pos` and `hi_pos` reads `lo_id`.
                const zext_dead = use_counts[zext_id.index()] == 1;
                const cmp_dead = zext_dead and use_counts[cmp_id.index()] == 1;
                var lo_read_between = false;
                const LoFinder = struct {
                    target: InstId,
                    found: bool = false,
                    fn visit(s: *@This(), ref: InstId) error{}!void {
                        if (ref == s.target) s.found = true;
                    }
                };
                for (insts[lo_pos + 1 .. hi_pos]) |mid_id| {
                    if (mid_id == abs_id) continue;
                    if (mid_id == zext_id and zext_dead) continue;
                    if (mid_id == cmp_id and cmp_dead) continue;
                    var lf: LoFinder = .{ .target = lo_id };
                    func.forEachOperand(func.instConst(mid_id), &lf, error{}, LoFinder.visit) catch unreachable;
                    if (lf.found) {
                        lo_read_between = true;
                        break;
                    }
                }
                if (!lo_read_between) emit_at = hi_id;
            }
        } else {
            if (availBefore(func, bid, inst_pos, a_lo, hi_pos) and
                availBefore(func, bid, inst_pos, b_lo, hi_pos) and
                availBefore(func, bid, inst_pos, a_hi, hi_pos) and
                availBefore(func, bid, inst_pos, b_hi, hi_pos))
            {
                emit_at = hi_id;
            }
        }
        if (emit_at == .none) continue;

        const plan_idx: u32 = @intCast(plans.items.len);
        try plans.append(gpa, .{
            .lo_id = lo_id,
            .hi_id = hi_id,
            .emit_at = emit_at,
            .a_lo = a_lo,
            .b_lo = b_lo,
            .a_hi = a_hi,
            .b_hi = b_hi,
            .lo_imm32 = lo_imm32,
            .hi_imm32 = hi_imm32,
            .is_sub = is_sub,
            .lo_has_imm = lo_has_imm,
            .hi_has_imm = hi_has_imm,
        });
        carry_idx[lo_id.index()] = plan_idx;
        carry_idx[hi_id.index()] = plan_idx;
        if (abs_id != .none) absorbed[abs_id.index()] = true;
        // When `emit_at == hi_id`, `lo_id`'s machine definition moves forward from `lo_pos`
        // to `hi_pos`. Updating `inst_pos[lo_id]` ensures subsequent plans in this block see
        // the deferred definition site and cannot hoist a consumer of `lo_id` above `hi_pos`.
        if (emit_at == hi_id) {
            inst_pos[lo_id.index()] = @intCast(hi_pos);
        }
    }
}

/// Matched single-limb carry/borrow idiom (`cmp x, y/imm; adc/sbb base, 0`).
pub const CmpCarryAluMatch = struct {
    base: InstId,
    x: InstId,
    y: InstId,
    cmp_bs: u8,
    imm32: i32,
    has_imm: bool,
    is_sub: bool,
};

/// Matches `base + zext(icmp ult x, y)` (or `ugt y, x` / `eq x, 0`) and
/// `base - zext(icmp ult x, y)` (or `ugt y, x` / `eq x, 0`) on 32/64-bit integers ->
/// 2-instruction `cmp x, y/imm; adc/sbb base, 0` (replacing `cmp + setb + movzx + add/sub`).
pub fn matchCmpCarryAlu(
    func: *const Func,
    inst: *const ir.Inst,
    use_counts: []const u32,
) ?CmpCarryAluMatch {
    if (inst.op != .add and inst.op != .sub) return null;
    if (inst.ty != .i32 and inst.ty != .i64) return null;
    const is_sub = inst.op == .sub;
    const pairs: [2][2]InstId = if (is_sub)
        .{ .{ inst.data.bin.a, inst.data.bin.b }, .{ .none, .none } }
    else
        .{ .{ inst.data.bin.a, inst.data.bin.b }, .{ inst.data.bin.b, inst.data.bin.a } };

    for (pairs) |pair| {
        const base_id = pair[0];
        const ext_id = pair[1];
        if (ext_id == .none) continue;
        if (use_counts[ext_id.index()] != 1) continue;
        const ext = func.instConst(ext_id);
        if (ext.op != .zext or ext.ty != inst.ty) continue;
        const ci = func.instConst(ext.data.un.a);
        if (ci.op != .icmp) continue;
        const cmp_ty = func.instConst(ci.data.icmp.a).ty;
        if (scalarRegClass(cmp_ty) != .gp) continue;
        const cmp_bs = scalarByteSize(cmp_ty) orelse continue;
        if (cmp_bs != 1 and cmp_bs != 2 and cmp_bs != 4 and cmp_bs != 8) continue;

        switch (ci.data.icmp.cond) {
            .ult, .ugt => {
                const x_id = if (ci.data.icmp.cond == .ult) ci.data.icmp.a else ci.data.icmp.b;
                const y_id = if (ci.data.icmp.cond == .ult) ci.data.icmp.b else ci.data.icmp.a;
                if (constI32Func(func, y_id, cmp_bs)) |imm| {
                    return .{ .base = base_id, .x = x_id, .y = .none, .cmp_bs = cmp_bs, .imm32 = imm, .has_imm = true, .is_sub = is_sub };
                }
                return .{ .base = base_id, .x = x_id, .y = y_id, .cmp_bs = cmp_bs, .imm32 = 0, .has_imm = false, .is_sub = is_sub };
            },
            .eq => {
                // `x == 0` iff `x <u 1` -> `cmp x, 1` sets `CF = (x == 0)`!
                if ((rawConstU64(func, ci.data.icmp.b) orelse 1) == 0) {
                    return .{ .base = base_id, .x = ci.data.icmp.a, .y = .none, .cmp_bs = cmp_bs, .imm32 = 1, .has_imm = true, .is_sub = is_sub };
                }
                if ((rawConstU64(func, ci.data.icmp.a) orelse 1) == 0) {
                    return .{ .base = base_id, .x = ci.data.icmp.b, .y = .none, .cmp_bs = cmp_bs, .imm32 = 1, .has_imm = true, .is_sub = is_sub };
                }
            },
            else => {},
        }
    }
    return null;
}

/// Matched branchless all-ones/zero mask generation via `sbb dst, dst`:
/// - `neg_sbb`:     `neg x; sbb dst, dst` (`dst` tied to `x`)
/// - `cmp_sbb`:     `cmp x, y; sbb dst, dst`
/// - `cmp_imm_sbb`: `cmp x, imm32; sbb dst, dst`
pub const SbbMaskMatch = struct {
    kind: enum { neg_sbb, cmp_sbb, cmp_imm_sbb },
    x: InstId,
    y: InstId = .none,
    cmp_bs: u8,
    imm32: i32 = 0,
};

/// Matches `select(cond, -1, 0)` / `select(cond, 0, -1)` on 32/64-bit integers ->
/// 2-instruction branchless `neg x; sbb dst, dst` or `cmp x, y/imm; sbb dst, dst`
/// without materializing either `-1` or `0` constants.
pub fn matchSbbMaskSelect(
    func: *const Func,
    inst: *const ir.Inst,
    fused_cmp: []const bool,
) ?SbbMaskMatch {
    if (inst.op != .select) return null;
    if (inst.ty != .i32 and inst.ty != .i64) return null;
    const all_ones: u64 = if (inst.ty == .i64) std.math.maxInt(u64) else std.math.maxInt(u32);
    const t_val = (rawConstU64(func, inst.data.select.t) orelse return null) & all_ones;
    const f_val = (rawConstU64(func, inst.data.select.f) orelse return null) & all_ones;
    const mask_on_true: bool = if (t_val == all_ones and f_val == 0)
        true
    else if (t_val == 0 and f_val == all_ones)
        false
    else
        return null;

    const cond_id = inst.data.select.cond;
    if (fused_cmp[cond_id.index()]) {
        const ci = func.instConst(cond_id);
        if (ci.op != .icmp) return null;
        const cmp_ty = func.instConst(ci.data.icmp.a).ty;
        if (scalarRegClass(cmp_ty) != .gp) return null;
        const cmp_bs = scalarByteSize(cmp_ty) orelse return null;
        if (cmp_bs != 1 and cmp_bs != 2 and cmp_bs != 4 and cmp_bs != 8) return null;
        const eff_cond = if (mask_on_true) ci.data.icmp.cond else ci.data.icmp.cond.invert();
        switch (eff_cond) {
            .ne => {
                if ((rawConstU64(func, ci.data.icmp.b) orelse 1) == 0) {
                    return .{ .kind = .neg_sbb, .x = ci.data.icmp.a, .cmp_bs = cmp_bs };
                }
                if ((rawConstU64(func, ci.data.icmp.a) orelse 1) == 0) {
                    return .{ .kind = .neg_sbb, .x = ci.data.icmp.b, .cmp_bs = cmp_bs };
                }
                return null;
            },
            .eq => {
                if ((rawConstU64(func, ci.data.icmp.b) orelse 1) == 0) {
                    return .{ .kind = .cmp_imm_sbb, .x = ci.data.icmp.a, .cmp_bs = cmp_bs, .imm32 = 1 };
                }
                if ((rawConstU64(func, ci.data.icmp.a) orelse 1) == 0) {
                    return .{ .kind = .cmp_imm_sbb, .x = ci.data.icmp.b, .cmp_bs = cmp_bs, .imm32 = 1 };
                }
                return null;
            },
            .ult, .ugt => {
                const x_id = if (eff_cond == .ult) ci.data.icmp.a else ci.data.icmp.b;
                const y_id = if (eff_cond == .ult) ci.data.icmp.b else ci.data.icmp.a;
                if (constI32Func(func, y_id, cmp_bs)) |imm| {
                    return .{ .kind = .cmp_imm_sbb, .x = x_id, .cmp_bs = cmp_bs, .imm32 = imm };
                }
                return .{ .kind = .cmp_sbb, .x = x_id, .y = y_id, .cmp_bs = cmp_bs };
            },
            else => return null,
        }
    }

    // Non-fused `.i1` boolean register (0 or 1 in low byte):
    if (mask_on_true) {
        return .{ .kind = .neg_sbb, .x = cond_id, .cmp_bs = 1 };
    }
    return .{ .kind = .cmp_imm_sbb, .x = cond_id, .cmp_bs = 1, .imm32 = 1 };
}

/// Matched baseline register-only single-bit modification (`bts`/`btr`/`btc`).
pub const BitModMatch = struct {
    kind: BitModKind,
    src: InstId,
    bit_idx: InstId,
    is_imm: bool,
    imm_bit: u8,
};

/// Matches baseline register-register `bts`/`btr`/`btc` (32/64-bit, gated on `!has_bmi2`)
/// and 64-bit high-bit register-immediate `bts`/`btr`/`btc r64, imm8` (`31 <= bit <= 63`,
/// avoiding `movabs`, gated to non-loop blocks):
/// - `x | (1 << k)`  -> `bts x, k`
/// - `x & ~(1 << k)` -> `btr x, k`
/// - `x ^ (1 << k)`  -> `btc x, k`
///
/// Why gate register-register `bit_mod_reg` on `!has_bmi2`: on Zen 3/4/5 and modern BMI2
/// CPUs, `bts`/`btr`/`btc r, r` has 2-cycle latency, whereas BMI2 `shlx` (1c, any count reg,
/// zero `%rcx` move) + `or`/`andn`/`xor` (1c) overlaps mask creation with the loop-carried
/// chain for 1c serial throughput. Without BMI2, legacy `shl r, cl` forces a `%rcx` copy plus
/// 2–3 instructions, so 1-instruction `bts`/`btr`/`btc r, r` is a clear win.
///
/// Why gate `bit_mod_imm` (`31..63`) to non-loop blocks (`block_loop == .none`): outside loops,
/// `bts`/`btr`/`btc r64, imm8` eliminates a 10-byte `movabs` + temporary register; inside loops,
/// `mach_licm` already hoists `movabs` into the preheader so 1-cycle 4-port `or`/`and`/`xor`
/// beats Zen 3's narrower-port `bts`/`btr`/`btc r64, imm8` (0.63x regression inside tight loops).
///
/// Soundness: register-register `bts/btr/btc` masks `bit_idx` mod operand width identically
/// to x86 `shl`, so `stripRedundantShiftCount` safely strips redundant `& 31` / `& 63` / casts.
/// Strictly register-only (never folded to memory operands).
pub fn matchBitMod(
    func: *const Func,
    inst: *const ir.Inst,
    fusion: FusionInfo,
) ?BitModMatch {
    if (inst.ty != .i32 and inst.ty != .i64) return null;
    const all_ones: u64 = if (inst.ty == .i64) std.math.maxInt(u64) else std.math.maxInt(u32);
    const in_loop = inst.block != .none and fusion.cfg.block_loop[inst.block.index()] != .none;
    const pairs = [2][2]InstId{
        .{ inst.data.bin.a, inst.data.bin.b },
        .{ inst.data.bin.b, inst.data.bin.a },
    };

    switch (inst.op) {
        .bit_or, .bit_xor => {
            const kind: BitModKind = if (inst.op == .bit_or) .bts else .btc;
            for (pairs) |pair| {
                const x_id = pair[0];
                const m_id = pair[1];
                const mi = func.instConst(m_id);
                if (mi.op == .iconst and inst.ty == .i64) {
                    if (!in_loop) {
                        const v = mi.data.imm64;
                        if (@popCount(v) == 1) {
                            const bit: u8 = @intCast(@ctz(v));
                            if (bit >= 31) {
                                return .{ .kind = kind, .src = x_id, .bit_idx = .none, .is_imm = true, .imm_bit = bit };
                            }
                        }
                    }
                    continue;
                }
                if (fusion.opts.has_bmi2) continue;
                if (fusion.use_counts[m_id.index()] != 1) continue;
                if (mi.op != .shl or mi.ty != inst.ty) continue;
                const one_i = func.instConst(mi.data.bin.a);
                if (one_i.op != .iconst or one_i.data.imm64 != 1) continue;
                if (func.instConst(mi.data.bin.b).op == .iconst) continue;
                return .{
                    .kind = kind,
                    .src = x_id,
                    .bit_idx = stripRedundantShiftCount(func, mi, fusion),
                    .is_imm = false,
                    .imm_bit = 0,
                };
            }
            return null;
        },
        .bit_and => {
            for (pairs) |pair| {
                const x_id = pair[0];
                const m_id = pair[1];
                const mi = func.instConst(m_id);
                if (mi.op == .iconst and inst.ty == .i64) {
                    if (!in_loop) {
                        const inv = ~mi.data.imm64;
                        if (@popCount(inv) == 1) {
                            const bit: u8 = @intCast(@ctz(inv));
                            if (bit >= 31) {
                                return .{ .kind = .btr, .src = x_id, .bit_idx = .none, .is_imm = true, .imm_bit = bit };
                            }
                        }
                    }
                    continue;
                }
                if (fusion.opts.has_bmi2) continue;
                if (fusion.use_counts[m_id.index()] != 1) continue;
                if (mi.ty != inst.ty) continue;
                const shl_id: InstId = blk_shl: {
                    if (mi.op == .bit_not) break :blk_shl mi.data.un.a;
                    if (mi.op == .bit_xor) {
                        const xa = func.instConst(mi.data.bin.a);
                        const xb = func.instConst(mi.data.bin.b);
                        if (xb.op == .iconst and (xb.data.imm64 & all_ones) == all_ones) break :blk_shl mi.data.bin.a;
                        if (xa.op == .iconst and (xa.data.imm64 & all_ones) == all_ones) break :blk_shl mi.data.bin.b;
                    }
                    continue;
                };
                if (fusion.use_counts[shl_id.index()] != 1) continue;
                const si = func.instConst(shl_id);
                if (si.op != .shl or si.ty != inst.ty) continue;
                const one_i = func.instConst(si.data.bin.a);
                if (one_i.op != .iconst or one_i.data.imm64 != 1) continue;
                if (func.instConst(si.data.bin.b).op == .iconst) continue;
                return .{
                    .kind = .btr,
                    .src = x_id,
                    .bit_idx = stripRedundantShiftCount(func, si, fusion),
                    .is_imm = false,
                    .imm_bit = 0,
                };
            }
            return null;
        },
        else => return null,
    }
}

/// Matched baseline double-precision funnel shift (`shld` / `shrd`, immediate or `cl`).
pub const FunnelShiftMatch = struct {
    hi: InstId,
    lo: InstId,
    /// `.none` for constant-count shifts (`k_left`/`k_right`); register count for dynamic shifts.
    cnt: InstId,
    k_left: u8,
    k_right: u8,
    /// For dynamic shifts: `false` -> `shld hi, lo, cl`, `true` -> `shrd lo, hi, cl`.
    is_right: bool,
};

/// Helper for `matchFunnelShift` & `isGuaranteedZeroExt32`: checks whether `inst` matches
/// the dynamic `k == 0`-safe funnel-shift pattern lowered by `lowerShift128` (`shld_cl`/`shrd_cl`).
pub fn matchDynamicFunnelShift(
    func: *const Func,
    inst: *const ir.Inst,
    use_counts: ?[]const u32,
) ?struct { shift_inst: *const ir.Inst, src: InstId, is_right: bool } {
    if (inst.op != .bit_or) return null;
    if (inst.ty != .i32 and inst.ty != .i64) return null;
    const width_bits: u8 = if (inst.ty == .i64) 64 else 32;
    const pairs = [2][2]InstId{
        .{ inst.data.bin.a, inst.data.bin.b },
        .{ inst.data.bin.b, inst.data.bin.a },
    };
    for (pairs) |pair| {
        const shift_id = pair[0];
        const sel_id = pair[1];
        if (use_counts) |uc| {
            if (uc[shift_id.index()] != 1 or uc[sel_id.index()] != 1) continue;
        }
        const si = func.instConst(shift_id);
        if ((si.op != .shl and si.op != .shr_u) or si.ty != inst.ty) continue;
        const sh_id = si.data.bin.b;
        if (func.instConst(sh_id).op == .iconst) continue;
        if (!isKnownBelowWidth(func, sh_id, width_bits, 3, false)) continue;

        const sel = func.instConst(sel_id);
        if (sel.op != .select or sel.ty != inst.ty) continue;
        const ci = func.instConst(sel.data.select.cond);
        if (ci.op != .icmp) continue;
        if (ci.data.icmp.cond != .eq and ci.data.icmp.cond != .ne) continue;
        const cmp_sh_zero = (ci.data.icmp.a == sh_id and (rawConstU64(func, ci.data.icmp.b) orelse 1) == 0) or
            (ci.data.icmp.b == sh_id and (rawConstU64(func, ci.data.icmp.a) orelse 1) == 0);
        if (!cmp_sh_zero) continue;

        const zero_arm, const carry_id = if (ci.data.icmp.cond == .eq)
            .{ sel.data.select.t, sel.data.select.f }
        else
            .{ sel.data.select.f, sel.data.select.t };
        if ((rawConstU64(func, zero_arm) orelse 1) != 0) continue;
        if (use_counts) |uc| {
            if (uc[carry_id.index()] != 1) continue;
        }

        const is_right = si.op == .shr_u;
        const opp_op: ir.Opcode = if (is_right) .shl else .shr_u;
        const carry = func.instConst(carry_id);
        if (carry.op != opp_op or carry.ty != inst.ty) continue;
        const inv = func.instConst(carry.data.bin.b);

        // Pattern A (`lowerShift128`): `(src >>u 1) >>u ((W - 1) - sh)` (or `sh ^ (W - 1)`).
        const is_w_minus_1_inv = (inv.op == .sub and inv.data.bin.b == sh_id and
            (rawConstU64(func, inv.data.bin.a) orelse 0) == width_bits - 1) or
            (inv.op == .bit_xor and
                ((inv.data.bin.a == sh_id and (rawConstU64(func, inv.data.bin.b) orelse 0) == width_bits - 1) or
                    (inv.data.bin.b == sh_id and (rawConstU64(func, inv.data.bin.a) orelse 0) == width_bits - 1)));
        if (is_w_minus_1_inv) {
            const inner_id = carry.data.bin.a;
            if (use_counts) |uc| {
                if (uc[inner_id.index()] != 1) continue;
            }
            const inner = func.instConst(inner_id);
            if (inner.op == opp_op and inner.ty == inst.ty and (rawConstU64(func, inner.data.bin.b) orelse 0) == 1) {
                return .{ .shift_inst = si, .src = inner.data.bin.a, .is_right = is_right };
            }
        }

        // Pattern B: `src >>u (W - sh)` guarded by `select(sh == 0, 0, ...)`.
        if (inv.op == .sub and inv.data.bin.b == sh_id and (rawConstU64(func, inv.data.bin.a) orelse 0) == width_bits) {
            return .{ .shift_inst = si, .src = carry.data.bin.a, .is_right = is_right };
        }
    }
    return null;
}

/// Matches baseline `SHLD` / `SHRD` double-precision funnel shifts on 32/64-bit integers:
/// - Constant shift (`0 < k < W`, gated on `opts.has_fast_shld_imm`):
///   `(hi << k) | (lo >>u (W - k))` (or `^`) -> `shld`/`shrd imm8`
/// - Dynamic `k == 0`-safe shift (unconditional):
///   `(hi << sh) | select(sh == 0, 0, (lo >>u 1) >>u ((W-1)-sh))` -> `shld`/`shrd cl`
pub fn matchFunnelShift(
    func: *const Func,
    inst: *const ir.Inst,
    fusion: FusionInfo,
) ?FunnelShiftMatch {
    if (inst.ty != .i32 and inst.ty != .i64) return null;
    if (inst.op != .bit_or and inst.op != .bit_xor) return null;
    const width_bits: u64 = if (inst.ty == .i64) 64 else 32;

    if (fusion.opts.has_fast_shld_imm) {
        const pairs = [2][2]InstId{
            .{ inst.data.bin.a, inst.data.bin.b },
            .{ inst.data.bin.b, inst.data.bin.a },
        };
        for (pairs) |pair| {
            const l_id = pair[0];
            const r_id = pair[1];
            if (fusion.use_counts[l_id.index()] != 1 or fusion.use_counts[r_id.index()] != 1) continue;
            const li = func.instConst(l_id);
            const ri = func.instConst(r_id);
            if (li.op != .shl or ri.op != .shr_u) continue;
            if (li.ty != inst.ty or ri.ty != inst.ty) continue;
            const kl = rawConstU64(func, li.data.bin.b) orelse continue;
            const kr = rawConstU64(func, ri.data.bin.b) orelse continue;
            if (kl > 0 and kr > 0 and kl + kr == width_bits) {
                return .{
                    .hi = li.data.bin.a,
                    .lo = ri.data.bin.a,
                    .cnt = .none,
                    .k_left = @intCast(kl),
                    .k_right = @intCast(kr),
                    .is_right = false,
                };
            }
        }
    }

    if (matchDynamicFunnelShift(func, inst, fusion.use_counts)) |dyn| {
        return .{
            .hi = if (dyn.is_right) dyn.src else dyn.shift_inst.data.bin.a,
            .lo = if (dyn.is_right) dyn.shift_inst.data.bin.a else dyn.src,
            .cnt = stripRedundantShiftCount(func, dyn.shift_inst, fusion),
            .k_left = 0,
            .k_right = 0,
            .is_right = dyn.is_right,
        };
    }
    return null;
}

/// Returns true iff every byte lane of `vec_id` is guaranteed to be either `0x00` or `0xFF`
/// (produced by `.vcmp` or bitwise combinations of masks), so `vmovemask(vec) == 0` is
/// mathematically equivalent to `vec == 0` (`[v]ptest vec, vec` setting `ZF == 1`).
fn isAllZeroOrAllOneMask(func: *const Func, vec_id: InstId, depth: u8) bool {
    const inst = func.instConst(vec_id);
    return switch (inst.op) {
        .vcmp, .vzero => true,
        .vbin => depth > 0 and switch (inst.data.vbin.op) {
            .bit_and, .bit_or, .bit_xor => isAllZeroOrAllOneMask(func, inst.data.vbin.a, depth - 1) and
                isAllZeroOrAllOneMask(func, inst.data.vbin.b, depth - 1),
            else => false,
        },
        else => false,
    };
}

/// Matched SSE4.1/AVX `[v]ptest vec, vec` zero-vector comparison (`icmp(.eq/.ne, ..., 0)`).
pub const VptestMatch = struct {
    vec_id: InstId,
    cond: ICmpCond,
};

/// Matches `icmp(.eq/.ne, vmovemask(mask_vec), 0)` (when `mask_vec` is a proven all-0s/all-1s
/// lane mask) or `icmp(.eq/.ne, vreduce(.bit_or, vec), 0)` into a single `[v]ptest vec, vec`
/// instruction, eliminating the FP->GP `vpmovmskb` / reduction domain crossing when the
/// intermediate GP value has only this single use.
pub fn matchVptestCmp(
    func: *const Func,
    ci: *const ir.Inst,
    use_counts: []const u32,
    opts: IselOptions,
) ?VptestMatch {
    if (!opts.has_sse4_1 and !opts.has_avx) return null;
    if (ci.op != .icmp) return null;
    if (ci.data.icmp.cond != .eq and ci.data.icmp.cond != .ne) return null;
    const src_id: InstId = if ((rawConstU64(func, ci.data.icmp.b) orelse 1) == 0)
        ci.data.icmp.a
    else if ((rawConstU64(func, ci.data.icmp.a) orelse 1) == 0)
        ci.data.icmp.b
    else
        return null;
    if (use_counts[src_id.index()] != 1) return null;
    const src = func.instConst(src_id);
    if (src.op == .vmovemask) {
        const vec_id = src.data.un.a;
        const vec = func.instConst(vec_id);
        // `[v]ptest` has only 128-bit and 256-bit SSE/VEX encodings (no EVEX 512-bit form).
        if (vec.ty == .v512) return null;
        if (vec.ty == .v256 and !opts.has_avx2) return null;
        if (!isAllZeroOrAllOneMask(func, vec_id, 3)) return null;
        return .{ .vec_id = vec_id, .cond = ci.data.icmp.cond };
    }
    if (src.op == .vreduce and src.data.vred.op == .bit_or) {
        const vec_id = src.data.vred.a;
        const vec = func.instConst(vec_id);
        if (vec.ty == .v512) return null;
        if (vec.ty == .v256 and !opts.has_avx2) return null;
        return .{ .vec_id = vec_id, .cond = ci.data.icmp.cond };
    }
    return null;
}

/// Returns true iff `vec_id` is a proven all-ones bitmask vector (`vsplat(-1)` or `vcmp(.eq, x, x)`).
fn isAllOnesVec(func: *const Func, vec_id: InstId) bool {
    const inst = func.instConst(vec_id);
    switch (inst.op) {
        .vsplat => {
            const c = rawConstU64(func, inst.data.vsplat.a) orelse return false;
            const mask: u64 = switch (inst.data.vsplat.elem) {
                .i8 => 0xff,
                .i16 => 0xffff,
                .i32 => 0xffff_ffff,
                .i64 => 0xffff_ffff_ffff_ffff,
                else => return false,
            };
            return (c & mask) == mask;
        },
        .vcmp => {
            const vc = inst.data.vcmp;
            return !vc.is_float and vc.cond == @backingInt(ICmpCond.eq) and vc.a == vc.b;
        },
        else => return false,
    }
}

/// Matched `[v]pandn` vector bitwise AND-NOT (`(~not_src) & other`).
pub const VpandnMatch = struct {
    xor_id: InstId,
    not_src: InstId,
    other: InstId,
};

/// Matches `vbin(.bit_and, vbin(.bit_xor, a, all_ones), b)` (either operand order) into
/// a single `[v]pandn dst, a, b` instruction when the intermediate `xor` has a single use
/// and neither `not_src` nor `other` was already fused away by `vbin_fused_mem`.
pub fn matchVpandn(
    func: *const Func,
    inst: *const ir.Inst,
    use_counts: []const u32,
    fused_vbin_load: []const bool,
) ?VpandnMatch {
    if (inst.op != .vbin or inst.data.vbin.op != .bit_and) return null;
    if (!inst.ty.isVector()) return null;
    const pairs = [2][2]InstId{
        .{ inst.data.vbin.a, inst.data.vbin.b },
        .{ inst.data.vbin.b, inst.data.vbin.a },
    };
    for (pairs) |p| {
        const cand_id = p[0];
        const other_id = p[1];
        if (use_counts[cand_id.index()] != 1) continue;
        if (fused_vbin_load.len > other_id.index() and fused_vbin_load[other_id.index()]) continue;
        const ci = func.instConst(cand_id);
        if (ci.op != .vbin or ci.data.vbin.op != .bit_xor or ci.ty != inst.ty) continue;
        if (isAllOnesVec(func, ci.data.vbin.b)) {
            const ns = ci.data.vbin.a;
            if (fused_vbin_load.len > ns.index() and fused_vbin_load[ns.index()]) continue;
            return .{ .xor_id = cand_id, .not_src = ns, .other = other_id };
        }
        if (isAllOnesVec(func, ci.data.vbin.a)) {
            const ns = ci.data.vbin.b;
            if (fused_vbin_load.len > ns.index() and fused_vbin_load[ns.index()]) continue;
            return .{ .xor_id = cand_id, .not_src = ns, .other = other_id };
        }
    }
    return null;
}

inline fn hasEvexForVecTy(ty: ScalarType, opts: IselOptions) bool {
    return opts.has_avx512f and (ty == .v512 or (opts.has_avx512vl and (ty == .v128 or ty == .v256)));
}

inline fn evalBitwiseTruthTable(op: ir.VecBinOp, x: u8, y: u8) u8 {
    return switch (op) {
        .bit_and => x & y,
        .bit_or => x | y,
        .bit_xor => x ^ y,
        else => unreachable,
    };
}

inline fn isVecBitwiseOp(op: ir.VecBinOp) bool {
    return op == .bit_and or op == .bit_or or op == .bit_xor;
}

/// Matched AVX-512 `vpternlogd`/`vpternlogq` 3-input bitwise logic tree (`dst = f(a, b, c)`).
pub const VpternlogMatch = struct {
    a: InstId,
    b: InstId,
    c: InstId,
    imm8: u8,
    /// Intermediate `vbin` nodes consumed exclusively by this fusion (for reservation).
    consumed: [3]InstId = .{ .none, .none, .none },
    consumed_len: u8 = 0,
};

/// Recognizes single-use 3-input vector bitwise trees for 1-cycle AVX-512F+VL `vpternlogd/q`:
/// - 4-node bit-blend `(a & b) | (~a & c)` (and all commuted forms) -> `imm8 = 0xCA`
/// - Any 2-node 3-input bitwise tree `op2(op1(a, b), c)` (e.g. `a ^ b ^ c` -> `0x96`,
///   `~(a | b)` -> `0x03`, `~(a & b)` -> `0x3F`, `(a & b) ^ c` -> `0x6A`, `(a | b) & c` -> `0xA8`).
pub fn matchVpternlog(
    func: *const Func,
    inst: *const ir.Inst,
    use_counts: []const u32,
    fused_vbin_load: []const bool,
    opts: IselOptions,
) ?VpternlogMatch {
    if (inst.op != .vbin or !hasEvexForVecTy(inst.ty, opts)) return null;
    const outer_op = inst.data.vbin.op;
    if (!isVecBitwiseOp(outer_op)) return null;

    const lhs_id = inst.data.vbin.a;
    const rhs_id = inst.data.vbin.b;
    if (fused_vbin_load.len > lhs_id.index() and fused_vbin_load[lhs_id.index()]) return null;
    if (fused_vbin_load.len > rhs_id.index() and fused_vbin_load[rhs_id.index()]) return null;

    // 1. Check 4-node bitwise blend: `bit_or(bit_and(sel, t), bit_and(bit_xor(sel, -1), f))`
    //    (all commutative permutations of `or`, `and`, `xor`).
    if (outer_op == .bit_or and use_counts[lhs_id.index()] == 1 and use_counts[rhs_id.index()] == 1) {
        const li = func.instConst(lhs_id);
        const ri = func.instConst(rhs_id);
        if (li.op == .vbin and ri.op == .vbin and
            li.data.vbin.op == .bit_and and ri.data.vbin.op == .bit_and and
            li.ty == inst.ty and ri.ty == inst.ty)
        {
            const arm_pairs = [2][2]InstId{ .{ lhs_id, rhs_id }, .{ rhs_id, lhs_id } };
            for (arm_pairs) |ap| {
                const neg_and = func.instConst(ap[0]);
                const pos_and = func.instConst(ap[1]);
                if (matchVpandn(func, neg_and, use_counts, fused_vbin_load)) |pn| {
                    // `neg_and` = `(~pn.not_src) & pn.other`; check if `pos_and` = `pn.not_src & t`.
                    const t_id: ?InstId = if (pos_and.data.vbin.a == pn.not_src)
                        pos_and.data.vbin.b
                    else if (pos_and.data.vbin.b == pn.not_src)
                        pos_and.data.vbin.a
                    else
                        null;
                    if (t_id) |tv| {
                        if (fused_vbin_load.len > tv.index() and fused_vbin_load[tv.index()]) continue;
                        // `(A & B) | (~A & C)` with A=0xF0, B=0xCC, C=0xAA => 0xCA.
                        return .{
                            .a = pn.not_src,
                            .b = tv,
                            .c = pn.other,
                            .imm8 = 0xCA,
                            .consumed = .{ ap[0], ap[1], pn.xor_id },
                            .consumed_len = 3,
                        };
                    }
                }
            }
        }
    }

    // 2. General 2-node 3-input bitwise tree: `outer_op(inner_op(a, b), c)` or commuted.
    const pairs = [2][2]InstId{ .{ lhs_id, rhs_id }, .{ rhs_id, lhs_id } };
    for (pairs) |p| {
        const inner_id = p[0];
        const c_id = p[1];
        if (use_counts[inner_id.index()] != 1) continue;
        const inner = func.instConst(inner_id);
        if (inner.op != .vbin or inner.ty != inst.ty) continue;
        const inner_op = inner.data.vbin.op;
        if (!isVecBitwiseOp(inner_op)) continue;
        const a_id = inner.data.vbin.a;
        const b_id = inner.data.vbin.b;
        if (fused_vbin_load.len > a_id.index() and fused_vbin_load[a_id.index()]) continue;
        if (fused_vbin_load.len > b_id.index() and fused_vbin_load[b_id.index()]) continue;
        // Let 2-input `(~x) & y` fall through to `vpandn` (shorter 3-byte VEX for low16,
        // same 1 cycle, and doesn't tie destination to an input!).
        if (outer_op == .bit_and and inner_op == .bit_xor and (isAllOnesVec(func, a_id) or isAllOnesVec(func, b_id))) {
            continue;
        }
        // `~(a op b)` = `bit_xor(inner_op(a, b), all_ones)` -> 2-input `vpternlog` (NOR/NAND/XNOR)!
        if (outer_op == .bit_xor and isAllOnesVec(func, c_id)) {
            const imm8 = ~evalBitwiseTruthTable(inner_op, 0xF0, 0xCC);
            return .{
                .a = a_id,
                .b = b_id,
                .c = b_id,
                .imm8 = imm8,
                .consumed = .{ inner_id, .none, .none },
                .consumed_len = 1,
            };
        }
        // Avoid fusing redundant `inner` with an all-ones constant that already collapses.
        if (isAllOnesVec(func, a_id) or isAllOnesVec(func, b_id)) {
            const x_id = if (isAllOnesVec(func, a_id)) b_id else a_id;
            if (inner_op == .bit_xor) {
                // `outer_op(~x, c)` (e.g. `(~x) | c` = `0xAF`, `(~x) ^ c` = `0x5A` -> XNOR!)
                const imm8 = evalBitwiseTruthTable(outer_op, ~@as(u8, 0xF0), 0xCC);
                return .{
                    .a = x_id,
                    .b = c_id,
                    .c = c_id,
                    .imm8 = imm8,
                    .consumed = .{ inner_id, .none, .none },
                    .consumed_len = 1,
                };
            }
            continue;
        }
        const imm8 = evalBitwiseTruthTable(outer_op, evalBitwiseTruthTable(inner_op, 0xF0, 0xCC), 0xAA);
        return .{
            .a = a_id,
            .b = b_id,
            .c = c_id,
            .imm8 = imm8,
            .consumed = .{ inner_id, .none, .none },
            .consumed_len = 1,
        };
    }
    return null;
}

/// Checks if `cnt_sub_id` computes `W - cnt_id` via `vbin(.sub, vsplat(W), cnt_id)` on `elem`.
fn isVecSubFromWidth(func: *const Func, cnt_sub_id: InstId, cnt_id: InstId, elem: ir.VecElem) bool {
    const si = func.instConst(cnt_sub_id);
    if (si.op != .vbin or si.data.vbin.op != .sub or si.data.vbin.elem != elem or si.data.vbin.b != cnt_id) return false;
    const sp = func.instConst(si.data.vbin.a);
    if (sp.op != .vsplat or sp.data.vsplat.elem != elem) return false;
    const w_val = rawConstU64(func, sp.data.vsplat.a) orelse return false;
    return w_val == elem.bitWidth();
}

/// Proves with bounded recursion that every `elem`-width lane of vector `id` is strictly
/// below `elem.bitWidth()` (`0 <= lane < W`).
///
/// Why: AVX-512 `vprolv{d,q}` / `vprorv{d,q}` and AVX-512VBMI2 `vpshldv{w,d,q}` /
/// `vpshrdv{w,d,q}` reduce per-lane shift counts modulo `W`, whereas ZestSSA `vshift`
/// saturates out-of-range counts (`cnt >= W`) to `0`. Proving `cnt < W` guarantees exact
/// equivalence (including `cnt == 0`, where `W - 0 == W` saturates the complementary shift
/// to `0` and leaves the unshifted operand intact).
fn isVecKnownBelowWidth(func: *const Func, id: InstId, elem: ir.VecElem, depth: u8) bool {
    if (depth == 0) return false;
    const w = elem.bitWidth();
    if (w != 16 and w != 32 and w != 64) return false;
    const inst = func.instConst(id);
    return switch (inst.op) {
        .vzero => true,
        .vsplat => inst.data.vsplat.elem == elem and
            isKnownBelowWidth(func, inst.data.vsplat.a, w, 3, false),
        .vbin => inst.data.vbin.op == .bit_and and
            (isVecKnownBelowWidth(func, inst.data.vbin.a, elem, depth - 1) or
                isVecKnownBelowWidth(func, inst.data.vbin.b, elem, depth - 1)),
        else => false,
    };
}

/// Matched AVX-512F+VL vector lane rotate (`vprold/q`, `vprord/q`, `vprolvd/q`, `vprorvd/q`).
pub const VrotateMatch = struct {
    src: InstId,
    /// `.none` for immediate rotate (`amt` valid); non-none for per-lane variable rotate.
    cnt: InstId = .none,
    elem: ir.VecElem,
    is_left: bool,
    amt: u8 = 0,
    consumed: [2]InstId,
};

/// Recognizes vector lane rotates `(x << k) | (x >>u (W - k))` (immediate or per-lane variable)
/// on `.i32`/`.i64` vectors when AVX-512F (+ VL for `v128`/`v256`) is available.
pub fn matchVrotate(
    func: *const Func,
    inst: *const ir.Inst,
    use_counts: []const u32,
    opts: IselOptions,
) ?VrotateMatch {
    if (inst.op != .vbin or inst.data.vbin.op != .bit_or or !hasEvexForVecTy(inst.ty, opts)) return null;
    const a_id = inst.data.vbin.a;
    const b_id = inst.data.vbin.b;
    if (use_counts[a_id.index()] != 1 or use_counts[b_id.index()] != 1) return null;
    const ai = func.instConst(a_id);
    const bi = func.instConst(b_id);

    // 1. Immediate rotate: `vshift_imm(.shl, x, k) | vshift_imm(.shr_u, x, W - k)` with `0 < k < W`.
    if (ai.op == .vshift_imm and bi.op == .vshift_imm) {
        const sa = ai.data.vshift_imm;
        const sb = bi.data.vshift_imm;
        if (sa.a == sb.a and sa.elem == sb.elem and (sa.elem == .i32 or sa.elem == .i64)) {
            const w = sa.elem.bitWidth();
            if (sa.op == .shl and sb.op == .shr_u and sa.amt > 0 and sb.amt > 0 and @as(u16, sa.amt) + sb.amt == w) {
                return .{ .src = sa.a, .elem = sa.elem, .is_left = true, .amt = sa.amt, .consumed = .{ a_id, b_id } };
            }
            if (sb.op == .shl and sa.op == .shr_u and sb.amt > 0 and sa.amt > 0 and @as(u16, sb.amt) + sa.amt == w) {
                return .{ .src = sa.a, .elem = sa.elem, .is_left = true, .amt = sb.amt, .consumed = .{ a_id, b_id } };
            }
        }
    }

    // 2. Per-lane variable rotate: `vshift(.shl, x, cnt) | vshift(.shr_u, x, W - cnt)` where
    //    `cnt` is provably `< W` per lane (x86 `vprolv{d,q}` masks mod `W`, whereas IR `vshift`
    //    saturates to `0` for `cnt >= W`).
    if (ai.op == .vshift and bi.op == .vshift and ai.data.vshift.per_lane and bi.data.vshift.per_lane) {
        const sa = ai.data.vshift;
        const sb = bi.data.vshift;
        if (sa.a == sb.a and sa.elem == sb.elem and (sa.elem == .i32 or sa.elem == .i64)) {
            if (sa.op == .shl and sb.op == .shr_u) {
                if (isVecSubFromWidth(func, sb.cnt, sa.cnt, sa.elem) and isVecKnownBelowWidth(func, sa.cnt, sa.elem, 3)) {
                    return .{ .src = sa.a, .cnt = sa.cnt, .elem = sa.elem, .is_left = true, .consumed = .{ a_id, b_id } };
                }
                if (isVecSubFromWidth(func, sa.cnt, sb.cnt, sa.elem) and isVecKnownBelowWidth(func, sb.cnt, sa.elem, 3)) {
                    return .{ .src = sa.a, .cnt = sb.cnt, .elem = sa.elem, .is_left = false, .consumed = .{ a_id, b_id } };
                }
            } else if (sb.op == .shl and sa.op == .shr_u) {
                if (isVecSubFromWidth(func, sa.cnt, sb.cnt, sa.elem) and isVecKnownBelowWidth(func, sb.cnt, sa.elem, 3)) {
                    return .{ .src = sa.a, .cnt = sb.cnt, .elem = sa.elem, .is_left = true, .consumed = .{ a_id, b_id } };
                }
                if (isVecSubFromWidth(func, sb.cnt, sa.cnt, sa.elem) and isVecKnownBelowWidth(func, sa.cnt, sa.elem, 3)) {
                    return .{ .src = sa.a, .cnt = sa.cnt, .elem = sa.elem, .is_left = false, .consumed = .{ a_id, b_id } };
                }
            }
        }
    }
    return null;
}

/// Matched AVX-512VBMI2+VL vector funnel shift (`vpshld{w,d,q}` / `vpshldv{w,d,q}` / `vpshrdv{w,d,q}`).
pub const VfunnelMatch = struct {
    hi: InstId,
    lo: InstId,
    cnt: InstId = .none,
    elem: ir.VecElem,
    is_left: bool,
    amt: u8 = 0,
    consumed: [2]InstId,
};

/// Recognizes vector funnel shifts `(hi << k) | (lo >>u (W - k))` (`hi != lo`) for
/// 1-instruction AVX-512VBMI2+VL `vpshld{w,d,q}` / `vpshldv{w,d,q}` / `vpshrdv{w,d,q}`.
pub fn matchVfunnel(
    func: *const Func,
    inst: *const ir.Inst,
    use_counts: []const u32,
    opts: IselOptions,
) ?VfunnelMatch {
    if (!opts.has_avx512vbmi2 or !hasEvexForVecTy(inst.ty, opts)) return null;
    if (inst.op != .vbin or inst.data.vbin.op != .bit_or) return null;
    const a_id = inst.data.vbin.a;
    const b_id = inst.data.vbin.b;
    if (use_counts[a_id.index()] != 1 or use_counts[b_id.index()] != 1) return null;
    const ai = func.instConst(a_id);
    const bi = func.instConst(b_id);

    // Immediate funnel shift requires `0 < sa.amt < W` and `0 < sb.amt < W` so `(hi << W) | (lo >>u 0) = lo`
    // is never miscompiled into `vpshld*(hi, lo, W)` (which masks `W & (W-1) == 0` and returns `hi`!).
    if (ai.op == .vshift_imm and bi.op == .vshift_imm) {
        const sa = ai.data.vshift_imm;
        const sb = bi.data.vshift_imm;
        if (sa.a != sb.a and sa.elem == sb.elem and (sa.elem == .i16 or sa.elem == .i32 or sa.elem == .i64)) {
            const w = sa.elem.bitWidth();
            if (sa.op == .shl and sb.op == .shr_u and sa.amt > 0 and sb.amt > 0 and @as(u16, sa.amt) + sb.amt == w) {
                return .{ .hi = sa.a, .lo = sb.a, .elem = sa.elem, .is_left = true, .amt = sa.amt, .consumed = .{ a_id, b_id } };
            }
            if (sb.op == .shl and sa.op == .shr_u and sb.amt > 0 and sa.amt > 0 and @as(u16, sb.amt) + sa.amt == w) {
                return .{ .hi = sb.a, .lo = sa.a, .elem = sa.elem, .is_left = true, .amt = sb.amt, .consumed = .{ a_id, b_id } };
            }
        }
    }

    // Variable funnel shift requires `cnt` provably `< W` per lane (hardware `vpshldv*`/`vpshrdv*`
    // mask count mod `W`, whereas ZestSSA `vshift` saturates to `0` for `cnt >= W`).
    if (ai.op == .vshift and bi.op == .vshift and ai.data.vshift.per_lane and bi.data.vshift.per_lane) {
        const sa = ai.data.vshift;
        const sb = bi.data.vshift;
        if (sa.a != sb.a and sa.elem == sb.elem and (sa.elem == .i16 or sa.elem == .i32 or sa.elem == .i64)) {
            if (sa.op == .shl and sb.op == .shr_u) {
                if (isVecSubFromWidth(func, sb.cnt, sa.cnt, sa.elem) and isVecKnownBelowWidth(func, sa.cnt, sa.elem, 3)) {
                    return .{ .hi = sa.a, .lo = sb.a, .cnt = sa.cnt, .elem = sa.elem, .is_left = true, .consumed = .{ a_id, b_id } };
                }
                if (isVecSubFromWidth(func, sa.cnt, sb.cnt, sa.elem) and isVecKnownBelowWidth(func, sb.cnt, sa.elem, 3)) {
                    return .{ .hi = sb.a, .lo = sa.a, .cnt = sb.cnt, .elem = sa.elem, .is_left = false, .consumed = .{ a_id, b_id } };
                }
            } else if (sb.op == .shl and sa.op == .shr_u) {
                if (isVecSubFromWidth(func, sa.cnt, sb.cnt, sa.elem) and isVecKnownBelowWidth(func, sb.cnt, sa.elem, 3)) {
                    return .{ .hi = sb.a, .lo = sa.a, .cnt = sb.cnt, .elem = sa.elem, .is_left = true, .consumed = .{ a_id, b_id } };
                }
                if (isVecSubFromWidth(func, sb.cnt, sa.cnt, sa.elem) and isVecKnownBelowWidth(func, sa.cnt, sa.elem, 3)) {
                    return .{ .hi = sa.a, .lo = sb.a, .cnt = sa.cnt, .elem = sa.elem, .is_left = false, .consumed = .{ a_id, b_id } };
                }
            }
        }
    }
    return null;
}

/// Matched AVX-512VNNI+VL `vbin(.add, acc, vbin(.maddwd, a, b))` -> 1-insn `vpdpwssd`.
pub const VpdpWssdMatch = struct {
    madd_id: InstId,
    acc: InstId,
    a: InstId,
    b: InstId,
};

pub fn matchVpdpWssd(
    func: *const Func,
    inst: *const ir.Inst,
    use_counts: []const u32,
    fused_vbin_load: []const bool,
    opts: IselOptions,
) ?VpdpWssdMatch {
    if (!opts.has_avx512vnni or !hasEvexForVecTy(inst.ty, opts)) return null;
    if (inst.op != .vbin or inst.data.vbin.op != .add or inst.data.vbin.elem != .i32) return null;
    const pairs = [2][2]InstId{
        .{ inst.data.vbin.b, inst.data.vbin.a },
        .{ inst.data.vbin.a, inst.data.vbin.b },
    };
    for (pairs) |p| {
        const cand = p[0];
        const acc = p[1];
        if (use_counts[cand.index()] != 1) continue;
        if (fused_vbin_load.len > acc.index() and fused_vbin_load[acc.index()]) continue;
        const ci = func.instConst(cand);
        if (ci.op != .vbin or ci.data.vbin.op != .maddwd or ci.data.vbin.elem != .i16 or ci.ty != inst.ty) continue;
        if (fused_vbin_load.len > ci.data.vbin.a.index() and fused_vbin_load[ci.data.vbin.a.index()]) continue;
        if (fused_vbin_load.len > ci.data.vbin.b.index() and fused_vbin_load[ci.data.vbin.b.index()]) continue;
        return .{ .madd_id = cand, .acc = acc, .a = ci.data.vbin.a, .b = ci.data.vbin.b };
    }
    return null;
}

/// Matched AVX-512F+VL opmask compare + blend: `vselect(vcmp(cond, ca, cb), t, f)` ->
/// `vpcmp*/vcmpps/vcmppd k1, ca, cb, imm8; vpblendm*/vblendmp* dst{k1}, f, t`.
pub const VcmpBlendMatch = struct {
    cmp_id: InstId,
    ca: InstId,
    cb: InstId,
    t: InstId,
    f: InstId,
    elem: ir.VecElem,
    is_float: bool,
    cond: u8,
};

pub fn matchVcmpBlend(
    func: *const Func,
    inst: *const ir.Inst,
    use_counts: []const u32,
    opts: IselOptions,
) ?VcmpBlendMatch {
    if (inst.op != .vselect or !hasEvexForVecTy(inst.ty, opts)) return null;
    const vs = inst.data.vselect;
    const cmp_id = vs.mask;
    if (use_counts[cmp_id.index()] != 1) return null;
    const ci = func.instConst(cmp_id);
    if (ci.op != .vcmp or ci.ty != inst.ty) return null;
    const vc = ci.data.vcmp;
    if (vc.elem.byteSize() != vs.elem.byteSize()) return null;
    if ((vc.elem == .i8 or vc.elem == .i16) and !opts.has_avx512bw) return null;
    if (vc.is_float) {
        if (vc.elem != .f32 and vc.elem != .f64) return null;
    } else {
        if (vc.cond > @backingInt(ICmpCond.uge)) return null;
    }
    return .{
        .cmp_id = cmp_id,
        .ca = vc.a,
        .cb = vc.b,
        .t = vs.t,
        .f = vs.f,
        // Preserve `vc.elem` (not `vs.elem`) so `vcmp(.f64)` feeding `vselect(.i64)` keeps exact lane type.
        .elem = vc.elem,
        .is_float = vc.is_float,
        .cond = vc.cond,
    };
}
