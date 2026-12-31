//! Target-independent post-range SSA loop auto-vectorizer.
//!
//! Vectorizes canonical innermost counted loops (after `mem2reg` + `simplify_cfg`
//! + `gvn` + `range` + `licm` have eliminated redundant safety checks and hoisted
//! loop invariants) into target-independent `v128`/`v256` vector loops with clean
//! scalar tails (reusing the original loop) and wrap-free runtime alias guards for
//! store loops.
//!
//! Supported general patterns:
//!   1. Contiguous integer reductions (`add`, `bit_and`, `bit_or`, `bit_xor`, and
//!      `smin`/`smax`/`umin`/`umax` via `select(icmp, ...)`) over `i8`..`i64`
//!      (1..4 reductions per loop, register-pressure-aware up to 4x accumulator
//!      unrolling + 1x vector cleanup + original scalar tail). Single-accumulator
//!      float reductions are intentionally NOT reassociated to preserve strict
//!      IEEE-754 bit-exact semantics.
//!   2. Contiguous elementwise map/store loops (`dst[i] = expr(a[i], b[i], k)`)
//!      over `i8`..`i64`, `f32`, `f64`, supporting arithmetic/bitwise ops,
//!      widened integer loads (`zext`/`sext` of `i8`/`i16` -> `i32`/`i64`),
//!      integer `smin`/`smax`/`umin`/`umax`, packed FMA (`@mulAdd`), branchless
//!      `select` predication (`vcmp` + `vselect`), invariant scalar broadcasts,
//!      and wrap-free runtime no-overlap guards (elided when provably disjoint).
//!   3. SLP lane-parallel multi-accumulator loops (`while (i + K <= n) : (i += K)`
//!      or `while (i < limit) : (i += K)` with `K` independent isomorphic scalar
//!      accumulators `s_0..s_{K-1}` accessing `base[i + 0..K-1]`). Packs the `K`
//!      independent accumulators directly into `K / lanes` vector registers with
//!      the exact same trip count and ZERO reassociation, making it 100% strict
//!      IEEE-754 bit-exact for both `f32`/`f64` AND integer loops!
//!   4. Speculative stride-1 fast-arm loops (e.g. UTF-8 ASCII fast-paths and
//!      delimiter scanners) in both bottom-tested and top-tested forms. Enters
//!      a `W`-byte (`16`/`32`) SIMD check loop only from the pure single-block
//!      fast arm after one matching byte, leaving multi-byte slow paths with
//!      zero SIMD overhead and falling back to the original scalar loop on
//!      mismatch or tail.

const std = @import("std");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;

const ir = @import("ir.zig");
const cfg_mod = @import("cfg.zig");
const eval = @import("eval.zig");
const licm = @import("licm.zig");
const simplify_cfg = @import("simplify_cfg.zig");

const Func = ir.Func;
const InstId = ir.InstId;
const BlockId = ir.BlockId;
const ScalarType = ir.ScalarType;
const Opcode = ir.Opcode;
const ICmpCond = ir.ICmpCond;
const FCmpCond = ir.FCmpCond;
const MemFlags = ir.MemFlags;
const VecElem = ir.VecElem;
const VecBinOp = ir.VecBinOp;
const VecRedOp = ir.VecRedOp;
const Cfg = cfg_mod.Cfg;
const LoopId = cfg_mod.LoopId;

pub const VecConfig = struct {
    /// Preferred vector register width in bytes: 0 = disabled, 16 = v128, 32 = v256, 64 = v512.
    vec_bytes: u8 = 0,
    /// Maximum unroll factor for single-reduction loops (1, 2, or 4).
    unroll_factor: u8 = 1,
    /// Maximum unroll factor for single-store elementwise `store_map` loops (default `2` for
    /// 16-register targets; `4` on 32-register targets like AArch64 NEON).
    store_map_max_unroll: u8 = 2,
    /// Target supports integer lane multiply for i16 (`pmullw`/`vpmullw`).
    has_int_mul_i16: bool = false,
    /// Target supports integer lane multiply for i32 (`pmulld`/`vpmulld`).
    has_int_mul_i32: bool = false,
    /// Target supports integer lane multiply for i64 (`vpmullq`, AVX-512DQ + VL).
    has_int_mul_i64: bool = false,
    /// Target supports packed f32/f64 add/sub/mul.
    has_float_vec: bool = false,
    /// Target supports integer lane `smin`/`smax`/`umin`/`umax` (`i8`/`i16`/`i32`).
    has_int_minmax: bool = false,
    /// Target supports 64-bit integer lane `smin`/`smax`/`umin`/`umax` (`vpminsq`/`vpmaxsq`/`vpminuq`/`vpmaxuq`, AVX-512F + VL).
    has_int_minmax_i64: bool = false,
    /// Target supports widening contiguous integer loads (`vpmovzx*`/`vpmovsx*`).
    has_load_ext: bool = false,
    /// Target supports packed floating-point FMA (`vfmadd132ps/pd`).
    has_fma: bool = false,
    /// Target supports lane-wise vector compare + blend (`vcmp` + `vselect`).
    has_vselect: bool = false,
    /// Target supports uniform lane-wise vector shifts (`vshift_imm` / `vshift` for `i16`/`i32`/`i64`).
    has_vshift: bool = false,
    /// Target supports 64-bit signed arithmetic right vector shift (`vpsraq`, AVX-512F + VL).
    has_vshift_sra_i64: bool = false,
    /// Target supports contiguous narrowing vector stores (`.vstore_trunc`: `i32->{i8,i16}`, `i16->i8`, `i64->i32`).
    has_store_trunc: bool = false,
    /// Target supports full-width lane reversal (`.vrev`) for reverse-stride vector loads and stores.
    has_vrev: bool = false,
    /// Target supports full-width lane interleaving (`.vinterleave_lo` / `.vinterleave_hi`) for stride-2 paired stores.
    has_vinterleave: bool = false,
    /// Target supports packed f32/f64 divide (`.vbin .div`) and square root (`.vun .fsqrt`).
    has_float_div_sqrt: bool = false,
    /// Target supports x86_64 SSE4.1+/AVX2 DSP & rounding vector ops: `.vun` (`.abs`, `.ffloor`,
    /// `.fceil`, `.ftrunc`, `.fround_even`), `.vbin(.uavg)` (`vpavgb/w`), and `.vbin(.maddwd)` (`vpmaddwd`).
    has_vec_dsp: bool = false,
    /// Target supports AVX-512VPOPCNTDQ (`vpopcntd`/`vpopcntq`, 32/64-bit lane popcount).
    has_vec_popcnt_dq: bool = false,
    /// Target supports AVX-512BITALG (`vpopcntb`/`vpopcntw`, 8/16-bit lane popcount).
    has_vec_popcnt_bw: bool = false,
    /// Target supports AVX-512VNNI (`vpdpbusd` u8*i8->i32, `vpdpwssd` i16*i16->i32).
    has_avx512vnni: bool = false,
    /// Target supports 4x4-way 8-bit integer dot-product accumulate (`.vdot`: ARMv8.2+ `SDOT`/`UDOT`).
    has_dotprod: bool = false,
    /// Target supports signed saturating integer lane add/sub (`.sadd_sat` / `.ssub_sat`, e.g. NEON `SQADD`/`SQSUB`).
    has_sat_arith: bool = false,
};

pub const Stats = struct {
    loops_vectorized: u32 = 0,
    reductions_vectorized: u32 = 0,
    maps_vectorized: u32 = 0,
    slp_vectorized: u32 = 0,
    fast_arms_vectorized: u32 = 0,
    sentinel_scans_vectorized: u32 = 0,
    alias_checks_elided: u32 = 0,

    pub fn changedAny(self: Stats) bool {
        return self.loops_vectorized > 0;
    }
};

const MAX_REDUCTIONS = 4;
const MAX_STORES = 4;
const MAX_PTR_IVS = 4;
const MAX_AUX_INT_IVS = 2;
const MAX_HOISTED_PTR_LOADS = 8;
const MAX_REV_SUB_GUARDS = 4;
const MAX_HDR_PARAMS = 1 + MAX_REDUCTIONS + MAX_PTR_IVS + MAX_AUX_INT_IVS;
const MAX_SLP_LANES = 8;
const MAX_LOAD_BASES = 8;
const MAX_VISITED_LOADS = 32;
const MAX_EXPR_DEPTH = 16;

/// Classifies the induction variable and loop bound shape matched by `matchInnerLoop`.
const IvKind = enum {
    /// Unsigned `iv < limit` (`ult`/`ugt` or inverted `uge`/`ule`), `iv_ty` in `{.i32, ptr_int_ty}`, step `+1`.
    unsigned_lt,
    /// Signed `iv < limit` (`slt`/`sgt` or inverted `sge`/`sle`), `iv_ty` in `{.i32, ptr_int_ty}`, step `+1`.
    signed_lt,
    /// Countdown `cnt != 0` (`ne` or inverted `eq`), `iv_ty` in `{.i32, ptr_int_ty}`, step `-1`
    /// (decrement in either `header` or `body`), paired with unit-stride pointer IVs.
    countdown_ne_zero,
};

/// Classifies how a contiguous unit-stride memory address evolves across loop iterations.
const AddrKind = enum(u8) {
    /// Forward indexed addressing `base + iv * elem_bytes + const_off`.
    iv_fwd,
    /// Reverse indexed addressing `base + (rev_base - iv) * elem_bytes + const_off` (`.none` => `-iv`).
    iv_rev,
    /// Header pointer IV `m.ptr_ivs[iv_idx]` stepping by `+elem_bytes` or `-elem_bytes`.
    ptr_iv,
    /// Auxiliary integer IV `base + m.aux_int_ivs[iv_idx] * elem_bytes + const_off` (step `+1` or `-1`).
    aux_int_iv,
};

const UnitStrideAddr = struct {
    /// Invariant base pointer dominating `header`, OR `hoisted_ptr_loads[k].load_id` when
    /// `hoisted_ptr_idx != null`, OR the header `.ptr` block param when `kind == .ptr_iv`.
    base: InstId,
    const_off: i32,
    /// Stride / element byte size in memory (may be narrower than loop `elem_bytes` for
    /// `.vload_ext` or `.vstore_trunc`).
    elem_bytes: u32 = 0,
    /// `+1` for forward contiguous accesses, `-1` for reverse contiguous accesses (`.vrev`).
    stride_dir: i8 = 1,
    /// Element-stride multiplier per loop iteration (`1` = unit-stride, `2` = stride-2 interleaved store pair).
    stride_mult: u8 = 1,
    kind: AddrKind = .iv_fwd,
    /// Index into `m.ptr_ivs` (`.ptr_iv`) or `m.aux_int_ivs` (`.aux_int_iv`).
    iv_idx: u8 = 0,
    /// Optional loop-invariant operand `C` in `sub(C, iv)` for `.iv_rev` (`.none` means `-iv`).
    rev_base: InstId = .none,
    /// Width of the subtraction operand for `.iv_rev` (`.i32` or `ptr_int_ty`).
    rev_sub_ty: ScalarType = .i64,
    /// True iff an `i32` index (`aux_int_iv` or `iv_rev` subtraction) was widened via `zext` instead of `sext`.
    index_is_zext: bool = false,
    /// When non-null, `base` is a loop-body pointer-table load `m.hoisted_ptr_loads[hoisted_ptr_idx.?]`
    /// hoisted into `vec_alias` behind strict store-vs-table-slot disjointness guards.
    hoisted_ptr_idx: ?u8 = null,

    fn strideBytes(self: UnitStrideAddr) u32 {
        return self.elem_bytes * self.stride_mult;
    }

    fn identical(a: UnitStrideAddr, b: UnitStrideAddr) bool {
        return a.base == b.base and a.const_off == b.const_off and
            a.elem_bytes == b.elem_bytes and a.stride_dir == b.stride_dir and
            a.stride_mult == b.stride_mult and
            a.kind == b.kind and a.iv_idx == b.iv_idx and
            a.rev_base == b.rev_base and a.index_is_zext == b.index_is_zext and
            a.hoisted_ptr_idx == b.hoisted_ptr_idx;
    }
};

const SatNarrowOpKind = enum(u8) {
    direct_i16,
    zext_i8,
    sext_i8,
    iconst_i16,
};

const SatNarrowOperand = struct {
    kind: SatNarrowOpKind,
    id: InstId,
    /// Original `.i32` `.zext`/`.sext` instruction ID used as the `splat_cache` key for
    /// `.zext_i8`/`.sext_i8` so `zext(v)` and `sext(v)` of the same loop-invariant `i8`
    /// never collide in `splat_cache`.
    ext_id: InstId = .none,
    imm16: u16 = 0,
};

/// Describes a provably overflow-exact narrowing of `trunc(i32 -> i8)` of
/// `clamp(a +/- b, [0, 255] or [-128, 127])` from `v4i32` (4 lanes) to `v8i16` (8 lanes)
/// via `.sadd_sat` / `.ssub_sat` + `.smin`/`.smax` + `.vstore_trunc(.i16 -> .i8)`.
///
/// Mathematical soundness: for all `a, b in [-32768, 32767]` and any `[lo, hi] subset [-32768, 32767]`,
/// `clamp_i32(a +/- b, lo, hi) == clamp_i16(sat_i16(a +/- b), lo, hi)` bit-for-bit.
const SatNarrowI16 = struct {
    is_sub: bool,
    a: SatNarrowOperand,
    b: SatNarrowOperand,
    lo: i16,
    hi: i16,
};

const StoreInfo = struct {
    store_id: InstId,
    /// Compute-type expression to evaluate in `m.elem_ty` (unwrapped past outer `.trunc`
    /// when `store_elem != m.vec_elem`). For stride-2 interleaved pairs, this is the even lane.
    val_id: InstId,
    /// Optional odd-lane compute expression for stride-2 interleaved 2-store pairs
    /// (`addr.stride_mult == 2`); `.none` for ordinary unit-stride stores.
    odd_val_id: InstId = .none,
    /// Element type actually written to memory (`== m.vec_elem` for normal stores, or
    /// narrower `{.i8, .i16, .i32}` for `.vstore_trunc`).
    store_elem: VecElem,
    addr: UnitStrideAddr,
    /// Non-null when this `i32 -> i8` clamped add/sub store was narrowed to `v8i16` saturating
    /// arithmetic (`SQADD`/`SQSUB` + `SQXTUN`/`SQXTN`).
    sat_narrow: ?SatNarrowI16 = null,
};

const PtrIvInfo = struct {
    param_idx: u32,
    param_id: InstId,
    next_id: InstId,
    /// Constant signed byte stride per iteration (`+/- 1, 2, 4, 8`).
    stride_bytes: i32,
};

const AuxIntIvInfo = struct {
    param_idx: u32,
    param_id: InstId,
    next_id: InstId,
    ty: ScalarType,
    /// Constant signed element step per iteration (`+1` or `-1`).
    step: i8,
    /// Set when an `i32` auxiliary IV is widened via `sext` (guarded against signed 32-bit wrap).
    used_sext: bool = false,
    /// Set when an `i32` auxiliary IV is widened via `zext` (guarded against unsigned 32-bit wrap).
    used_zext: bool = false,
};

/// A loop-invariant pointer-table load `p = load ptr [table_ptr + table_off]` found inside `body`
/// (e.g. `in[0][i]`, `out[0][i]` in planar DSP kernels). Hoisted into `vec_alias` once we prove
/// at runtime that no store in the vectorized trip count overlaps `[table_ptr + table_off, +ptr_bytes)`.
const HoistedPtrLoad = struct {
    load_id: InstId,
    table_ptr: InstId,
    table_off: i32,
    flags: MemFlags,
};

/// Runtime non-wrap guard for an `i32` reverse subtraction `sub(inv_id, iv)` widened to `i64`.
const RevSubGuard = struct {
    inv_id: InstId,
    is_zext: bool,
};

const ReductionInfo = struct {
    param_idx: u32,
    param_id: InstId,
    update_id: InstId,
    /// Optional `icmp` helper instruction belonging to a `select(icmp, ...)` min/max reduction.
    cond_id: InstId = .none,
    rhs_expr: InstId,
    op: Opcode,
    vec_bin_op: VecBinOp,
    vec_red_op: VecRedOp,
};

const SlpLaneInfo = struct {
    param_idx: u32,
    param_id: InstId,
    update_id: InstId,
    rhs_expr: InstId,
};

const LoopKind = enum {
    reduction,
    store_map,
    slp_accum,
};

const SlpBoundMode = enum {
    /// `iv < limit` with `iv_next = iv + K`.
    iv_ult_limit,
    /// `iv + K <= limit` with `iv_next = iv + K`.
    iv_plus_k_ule_limit,
};

const MatchedLoop = struct {
    header: BlockId,
    body: BlockId,
    exit_bb: BlockId = .none,
    exit_unique_pred: bool = false,
    iv_param_idx: u32,
    iv_id: InstId,
    iv_kind: IvKind = .unsigned_lt,
    iv_ty: ScalarType = .i64,
    /// Set when a signed `i32` IV is indexed through `zext(iv -> i64)`: `vec_entry` must
    /// guard `iv_in >= 0` so negative `iv` falls back to scalar instead of jumping by `2^32`.
    needs_nonneg_iv: bool = false,
    /// Set when a signed `i32` IV is negated via `sext(0 - iv)` / `sext(-iv)`: `vec_entry`
    /// must guard `iv_in != INT32_MIN` so `-iv` never wraps in `i32`.
    needs_not_i32_min: bool = false,
    /// Runtime non-wrap guards for `i32` `sub(inv, iv)` reverse indices widened to `i64`.
    rev_sub_guards: [MAX_REV_SUB_GUARDS]RevSubGuard = undefined,
    num_rev_sub_guards: u8 = 0,
    /// Optional countdown step instruction (`sub(cnt, 1)` or `add(cnt, -1)`) located in `header`
    /// (C `while (len-- != 0)` form).
    hdr_iv_step_id: InstId = .none,
    limit_id: InstId,
    limit_in_header_const: ?u64,
    elem_ty: ScalarType,
    vec_elem: VecElem,
    elem_bytes: u32,
    elem_shift: u3,
    kind: LoopKind,
    reductions: [MAX_REDUCTIONS]ReductionInfo = undefined,
    num_reductions: u8 = 0,
    stores: [MAX_STORES]StoreInfo = undefined,
    num_stores: u8 = 0,
    ptr_ivs: [MAX_PTR_IVS]PtrIvInfo = undefined,
    num_ptr_ivs: u8 = 0,
    aux_int_ivs: [MAX_AUX_INT_IVS]AuxIntIvInfo = undefined,
    num_aux_int_ivs: u8 = 0,
    hoisted_ptr_loads: [MAX_HOISTED_PTR_LOADS]HoistedPtrLoad = undefined,
    num_hoisted_ptr_loads: u8 = 0,
    load_bases: [MAX_LOAD_BASES]UnitStrideAddr = undefined,
    num_load_bases: u8 = 0,
    visited_loads: [MAX_VISITED_LOADS]InstId = undefined,
    visited_load_addrs: [MAX_VISITED_LOADS]UnitStrideAddr = undefined,
    num_visited_loads: u8 = 0,
    // SLP lane-parallel multi-accumulator fields (`kind == .slp_accum`).
    slp_lanes: [MAX_SLP_LANES]SlpLaneInfo = undefined,
    slp_count: u8 = 0,
    slp_op: Opcode = .add,
    slp_vec_bin_op: VecBinOp = .add,
    slp_bound_mode: SlpBoundMode = .iv_ult_limit,
    slp_body_on_then: bool = true,
};

pub fn run(gpa: Allocator, func: *Func, cfg: *const Cfg, vec_cfg: VecConfig) Allocator.Error!Stats {
    var stats: Stats = .{};
    if (vec_cfg.vec_bytes != 16 and vec_cfg.vec_bytes != 32 and vec_cfg.vec_bytes != 64) return stats;
    if (cfg.loops.len == 0) return stats;

    // Identify innermost loops (no other loop has this loop as parent).
    const is_innermost = try gpa.alloc(bool, cfg.loops.len);
    defer gpa.free(is_innermost);
    @memset(is_innermost, true);
    for (cfg.loops) |lp| {
        if (lp.parent != .none) {
            is_innermost[lp.parent.index()] = false;
        }
    }

    // Match candidates against the immutable original CFG first (innermost loops are
    // vertex-disjoint, so matching up front avoids stale CFG queries).
    var candidates: std.ArrayListUnmanaged(MatchedLoop) = .empty;
    defer candidates.deinit(gpa);
    var fast_candidates: std.ArrayListUnmanaged(FastArmLoop) = .empty;
    defer fast_candidates.deinit(gpa);
    var sentinel_candidates: std.ArrayListUnmanaged(SentinelScanLoop) = .empty;
    defer sentinel_candidates.deinit(gpa);

    var has_store_map = false;
    for (cfg.loops, 0..) |_, li| {
        if (!is_innermost[li]) continue;
        const lid = LoopId.fromIndex(@intCast(li));
        if (try matchInnerLoop(func, cfg, lid, vec_cfg)) |m| {
            if (m.kind == .store_map) has_store_map = true;
            try candidates.append(gpa, m);
        } else if (try matchFastArmLoop(gpa, func, cfg, lid, vec_cfg)) |fm| {
            try fast_candidates.append(gpa, fm);
        } else if (matchSentinelScanLoop(func, cfg, lid, vec_cfg)) |sm| {
            try sentinel_candidates.append(gpa, sm);
        }
    }

    // Compute alias analysis once on the pre-mutation CFG/IR when store-map loops exist.
    // Even for plain Zig functions, `.uav` read-only constant tables are provably disjoint
    // from mutable destinations, and for `func.zest_verified` functions borrow bitmasks
    // elide runtime overlap guards across disjoint pointer parameters as well.
    var aa_opt: ?licm.AliasCtx = if (has_store_map)
        try licm.AliasCtx.compute(gpa, func, cfg)
    else
        null;
    defer if (aa_opt) |*aa| aa.deinit(gpa);
    const aa_ptr: ?*const licm.AliasCtx = if (aa_opt) |*aa| aa else null;

    for (candidates.items, 0..) |*cand, ci| {
        switch (cand.kind) {
            .slp_accum => {
                try vectorizeSlpLoop(gpa, func, cand, vec_cfg, candidates.items[ci + 1 ..], fast_candidates.items, sentinel_candidates.items);
                stats.loops_vectorized += 1;
                stats.slp_vectorized += 1;
            },
            .reduction => {
                try vectorizeLoop(gpa, func, cand, vec_cfg, aa_ptr, &stats);
                stats.loops_vectorized += 1;
                stats.reductions_vectorized += 1;
            },
            .store_map => {
                try vectorizeLoop(gpa, func, cand, vec_cfg, aa_ptr, &stats);
                stats.loops_vectorized += 1;
                stats.maps_vectorized += 1;
            },
        }
    }

    for (fast_candidates.items) |*fm| {
        try vectorizeFastArmLoop(gpa, func, fm, vec_cfg);
        stats.loops_vectorized += 1;
        stats.fast_arms_vectorized += 1;
    }

    for (sentinel_candidates.items, 0..) |*sm, si| {
        try vectorizeSentinelScanLoop(gpa, func, sm, vec_cfg, sentinel_candidates.items[si + 1 ..]);
        stats.loops_vectorized += 1;
        stats.sentinel_scans_vectorized += 1;
    }

    return stats;
}

fn scalarToVecElem(ty: ScalarType) ?VecElem {
    return switch (ty) {
        .i8 => .i8,
        .i16 => .i16,
        .i32 => .i32,
        .i64 => .i64,
        .f32 => .f32,
        .f64 => .f64,
        else => null,
    };
}

fn elemShift(elem_bytes: u32) u3 {
    return switch (elem_bytes) {
        1 => 0,
        2 => 1,
        4 => 2,
        8 => 3,
        else => unreachable,
    };
}

/// Shift amount `log2(stride_bytes)` for power-of-two per-iteration strides `1..16` bytes
/// (covers unit-stride `1,2,4,8` and stride-2 interleaved `2,4,8,16`).
fn strideShift(stride_bytes: u32) u3 {
    return switch (stride_bytes) {
        1 => 0,
        2 => 1,
        4 => 2,
        8 => 3,
        16 => 4,
        else => unreachable,
    };
}

fn reductionOps(op: Opcode) ?struct { bin: VecBinOp, red: VecRedOp } {
    return switch (op) {
        .add => .{ .bin = .add, .red = .add },
        .bit_and => .{ .bin = .bit_and, .red = .bit_and },
        .bit_or => .{ .bin = .bit_or, .red = .bit_or },
        .bit_xor => .{ .bin = .bit_xor, .red = .bit_xor },
        else => null,
    };
}

fn scalarShiftToVecShift(op: Opcode, elem_ty: ScalarType, vec_cfg: VecConfig) ?ir.VecShiftOp {
    if (!vec_cfg.has_vshift) return null;
    return switch (elem_ty) {
        .i16, .i32 => switch (op) {
            .shl => .shl,
            .shr_u => .shr_u,
            .shr_s => .shr_s,
            else => null,
        },
        // SSE2/AVX2 lack `psraq`/`vpsraq`; AVX-512F+VL enables native 64-bit arithmetic right shift.
        .i64 => switch (op) {
            .shl => .shl,
            .shr_u => .shr_u,
            .shr_s => if (vec_cfg.has_vshift_sra_i64) .shr_s else null,
            else => null,
        },
        else => null,
    };
}

fn scalarBinToVecBin(op: Opcode, elem_ty: ScalarType, vec_cfg: VecConfig) ?VecBinOp {
    if (elem_ty.isFloat()) {
        if (!vec_cfg.has_float_vec) return null;
        return switch (op) {
            .fadd => .add,
            .fsub => .sub,
            .fmul => .mul,
            .fdiv => if (vec_cfg.has_float_div_sqrt) .div else null,
            else => null,
        };
    }
    if (elem_ty.isInt() and elem_ty != .i1 and elem_ty != .i128) {
        return switch (op) {
            .add => .add,
            .sub => .sub,
            .mul => switch (elem_ty) {
                .i16 => if (vec_cfg.has_int_mul_i16) .mul else null,
                .i32 => if (vec_cfg.has_int_mul_i32) .mul else null,
                .i64 => if (vec_cfg.has_int_mul_i64) .mul else null,
                else => null,
            },
            .bit_and => .bit_and,
            .bit_or => .bit_or,
            .bit_xor => .bit_xor,
            else => null,
        };
    }
    return null;
}

/// Maps scalar unary ops to packed `.vun` operations when the target supports the
/// corresponding SIMD instruction (`[v]sqrtps/pd`, `[v]roundps/pd`, `vpopcnt{b,w,d,q}`).
fn scalarUnToVecUn(op: Opcode, elem_ty: ScalarType, vec_cfg: VecConfig) ?ir.VecUnOp {
    if (op == .popcnt) {
        return switch (elem_ty) {
            .i8, .i16 => if (vec_cfg.has_vec_popcnt_bw) .popcnt else null,
            .i32, .i64 => if (vec_cfg.has_vec_popcnt_dq) .popcnt else null,
            else => null,
        };
    }
    if (elem_ty != .f32 and elem_ty != .f64) return null;
    return switch (op) {
        .fsqrt => if (vec_cfg.has_float_div_sqrt) .fsqrt else null,
        .ffloor => if (vec_cfg.has_vec_dsp) .ffloor else null,
        .fceil => if (vec_cfg.has_vec_dsp) .fceil else null,
        .ftrunc => if (vec_cfg.has_vec_dsp) .ftrunc else null,
        .fround_even => if (vec_cfg.has_vec_dsp) .fround_even else null,
        else => null,
    };
}

/// Matches signed integer `abs(x)` expressed as `select(icmp(slt/sle/sgt/sge, x, 0), neg(x), x)`
/// (or `sub(0, x)` and swapped operand/arm forms) on `i8`/`i16`/`i32` for 1-instruction
/// `[v]pabsb`/`[v]pabsw`/`[v]pabsd` (`vun .abs`).
fn matchIntAbs(func: *const Func, sel_id: InstId, vec_cfg: VecConfig) ?InstId {
    if (!vec_cfg.has_vec_dsp) return null;
    const sel = func.instConst(sel_id);
    if (sel.op != .select) return null;
    if (sel.ty != .i8 and sel.ty != .i16 and sel.ty != .i32) return null;
    const ci = func.instConst(sel.data.select.cond);
    if (ci.op != .icmp or ci.block != sel.block) return null;
    const ca = ci.data.icmp.a;
    const cb = ci.data.icmp.b;
    if (func.instConst(ca).ty != sel.ty or func.instConst(cb).ty != sel.ty) return null;
    const x_id: InstId, const cond_x_vs_0: ICmpCond = if (isConstVal(func, cb, 0))
        .{ ca, ci.data.icmp.cond }
    else if (isConstVal(func, ca, 0))
        .{ cb, ci.data.icmp.cond.swap() }
    else
        return null;
    const neg_arm: InstId, const pos_arm: InstId = switch (cond_x_vs_0) {
        .slt, .sle => .{ sel.data.select.t, sel.data.select.f },
        .sgt, .sge => .{ sel.data.select.f, sel.data.select.t },
        else => return null,
    };
    if (pos_arm != x_id) return null;
    const neg_i = func.instConst(neg_arm);
    if (neg_i.op == .neg and neg_i.data.un.a == x_id) return x_id;
    if (neg_i.op == .sub and isConstVal(func, neg_i.data.bin.a, 0) and neg_i.data.bin.b == x_id) return x_id;
    return null;
}

const UavgMatch = struct {
    a: InstId,
    b: InstId,
};

/// Matches unsigned rounding average `((zext(a) + zext(b) + 1) >> 1)` (in any commutative
/// add association, using `shr_u` or `shr_s` by `1`) on widened `u8` or `u16` operands ->
/// single-instruction `[v]pavgb` / `[v]pavgw` (`.vbin .uavg`).
///
/// Soundness: `0 <= a + b + 1 <= 2*(2^W - 1) + 1 = 2^(W+1) - 1`, which is strictly positive
/// in any strictly wider `i16`/`i32`/`i64` type (`wide_bits > narrow_bits`), so both `shr_u`
/// and `shr_s` by `1` produce the exact value `(a + b + 1) >> 1` in `[0, 2^W - 1]`.
fn matchUavgExpr(func: *const Func, wide_id: InstId, elem_ty: ScalarType, vec_cfg: VecConfig) ?UavgMatch {
    if (!vec_cfg.has_vec_dsp) return null;
    if (elem_ty != .i8 and elem_ty != .i16) return null;
    const sh = func.instConst(wide_id);
    if (sh.op != .shr_u and sh.op != .shr_s) return null;
    const wide_bits = sh.ty.bitSize(func.target);
    if (wide_bits <= elem_ty.bitSize(func.target)) return null;
    const amt = getConstInt(func, sh.data.bin.b) orelse return null;
    if ((amt & (wide_bits - 1)) != 1) return null;

    const outer = func.instConst(sh.data.bin.a);
    if (outer.op != .add or outer.ty != sh.ty) return null;

    // Collect the 3 additive terms of `(x + y) + z`: must be `{zext(a), zext(b), iconst(1)}`.
    const pairs = [2][2]InstId{
        .{ outer.data.bin.a, outer.data.bin.b },
        .{ outer.data.bin.b, outer.data.bin.a },
    };
    for (pairs) |p| {
        const inner = func.instConst(p[0]);
        if (inner.op != .add or inner.ty != sh.ty) continue;
        const terms = [3]InstId{ inner.data.bin.a, inner.data.bin.b, p[1] };
        var saw_one = false;
        var zexts: [2]InstId = .{ .none, .none };
        var nz: usize = 0;
        var ok = true;
        for (terms) |tid| {
            if (!saw_one and isConstVal(func, tid, 1)) {
                saw_one = true;
                continue;
            }
            const ti = func.instConst(tid);
            if (ti.op == .zext and func.instConst(ti.data.un.a).ty == elem_ty and nz < 2) {
                zexts[nz] = ti.data.un.a;
                nz += 1;
            } else {
                ok = false;
                break;
            }
        }
        if (ok and saw_one and nz == 2) {
            return .{ .a = zexts[0], .b = zexts[1] };
        }
    }
    return null;
}

const MaddwdDotMatch = struct {
    a_load: InstId,
    b_load: InstId,
    a_addr: UnitStrideAddr,
    b_addr: UnitStrideAddr,
    /// `.i16` for signed `i16*i16 -> i32` (`vpmaddwd`/`vpdpwssd`);
    /// `.i8` for unsigned-byte * signed-byte `u8*i8 -> i32` (`vpdpbusd`, AVX-512VNNI).
    elem: VecElem = .i16,
    use_vnni: bool = false,
};

/// Recognizes single-accumulator widening integer dot-product reductions into `i32`:
/// - `acc += sext(a[i]: i16) * sext(b[i]: i16)` -> `vpdpwssd` (AVX-512VNNI, 1 insn) or `vpmaddwd` + `vpaddd` (AVX2/SSE).
/// - `acc += zext(a[i]: i8) * sext(b[i]: i8)` (or swapped) -> `vpdpbusd` (AVX-512VNNI, 4x lanes/iter!).
///
/// Exactness: ZestSSA `.add` and `.mul` wrap modulo `2^32`, matching `VPMADDWD`/`VPDPWSSD`/`VPDPBUSD`
/// bit-for-bit across all input pairs.
fn matchMaddwdDot(func: *const Func, m: *const MatchedLoop, vec_cfg: VecConfig) ?MaddwdDotMatch {
    if (!vec_cfg.has_vec_dsp and !vec_cfg.has_avx512vnni) return null;
    if (m.kind != .reduction or m.num_reductions != 1 or m.elem_ty != .i32) return null;
    const red = m.reductions[0];
    if (red.vec_bin_op != .add) return null;
    const rhs = func.instConst(red.rhs_expr);
    if (rhs.op != .mul or rhs.ty != .i32 or rhs.block != m.body) return null;
    const ext_a = func.instConst(rhs.data.bin.a);
    const ext_b = func.instConst(rhs.data.bin.b);
    if (ext_a.block != m.body or ext_b.block != m.body) return null;

    // 1. Signed `i16 * i16 -> i32` (`vpdpwssd` / `vpmaddwd`).
    if (ext_a.op == .sext and ext_b.op == .sext) {
        const ld_a_id = ext_a.data.un.a;
        const ld_b_id = ext_b.data.un.a;
        const ld_a = func.instConst(ld_a_id);
        const ld_b = func.instConst(ld_b_id);
        if (ld_a.op == .load and ld_b.op == .load and
            ld_a.block == m.body and ld_b.block == m.body and
            ld_a.ty == .i16 and ld_b.ty == .i16)
        {
            const addr_a = findVisitedLoadAddr(m, ld_a_id) orelse return null;
            const addr_b = findVisitedLoadAddr(m, ld_b_id) orelse return null;
            if (addr_a.stride_dir == 1 and addr_b.stride_dir == 1 and
                addr_a.elem_bytes == 2 and addr_b.elem_bytes == 2)
            {
                return .{
                    .a_load = ld_a_id,
                    .b_load = ld_b_id,
                    .a_addr = addr_a,
                    .b_addr = addr_b,
                    .elem = .i16,
                    .use_vnni = vec_cfg.has_avx512vnni,
                };
            }
        }
    }

    // 2. Unsigned `u8` * signed `i8` -> `i32` (`vpdpbusd`, AVX-512VNNI only).
    if (vec_cfg.has_avx512vnni and ((ext_a.op == .zext and ext_b.op == .sext) or (ext_a.op == .sext and ext_b.op == .zext))) {
        const u_ext = if (ext_a.op == .zext) ext_a else ext_b;
        const s_ext = if (ext_a.op == .sext) ext_a else ext_b;
        const ld_u_id = u_ext.data.un.a;
        const ld_s_id = s_ext.data.un.a;
        const ld_u = func.instConst(ld_u_id);
        const ld_s = func.instConst(ld_s_id);
        if (ld_u.op == .load and ld_s.op == .load and
            ld_u.block == m.body and ld_s.block == m.body and
            ld_u.ty == .i8 and ld_s.ty == .i8)
        {
            const addr_u = findVisitedLoadAddr(m, ld_u_id) orelse return null;
            const addr_s = findVisitedLoadAddr(m, ld_s_id) orelse return null;
            if (addr_u.stride_dir == 1 and addr_s.stride_dir == 1 and
                addr_u.elem_bytes == 1 and addr_s.elem_bytes == 1)
            {
                return .{
                    .a_load = ld_u_id,
                    .b_load = ld_s_id,
                    .a_addr = addr_u,
                    .b_addr = addr_s,
                    .elem = .i8,
                    .use_vnni = true,
                };
            }
        }
    }
    return null;
}

fn isMinMaxSupported(vop: VecBinOp, elem_ty: ScalarType, vec_cfg: VecConfig) bool {
    if (elem_ty == .i64) return vec_cfg.has_int_minmax_i64;
    if (!vec_cfg.has_int_minmax) {
        // Baseline SSE2 supports only `pminub`/`pmaxub` (`i8` unsigned) and `pminsw`/`pmaxsw` (`i16` signed).
        if (vec_cfg.vec_bytes == 16) {
            if (elem_ty == .i8 and (vop == .umin or vop == .umax)) return true;
            if (elem_ty == .i16 and (vop == .smin or vop == .smax)) return true;
        }
        return false;
    }
    return elem_ty == .i8 or elem_ty == .i16 or elem_ty == .i32;
}

const MinMaxMatch = struct {
    bin_op: VecBinOp,
    red_op: VecRedOp,
    cond_id: InstId,
    a: InstId,
    b: InstId,
};

/// Recognizes integer min/max expressed as `select(icmp(cond, a, b), a/b, b/a)`.
fn matchIntMinMax(func: *const Func, sel_id: InstId, vec_cfg: VecConfig) ?MinMaxMatch {
    const sel = func.instConst(sel_id);
    if (sel.op != .select) return null;
    if (sel.ty != .i8 and sel.ty != .i16 and sel.ty != .i32 and !(sel.ty == .i64 and vec_cfg.has_int_minmax_i64)) return null;
    const cond_id = sel.data.select.cond;
    const ci = func.instConst(cond_id);
    if (ci.op != .icmp or ci.block != sel.block) return null;
    const ca = ci.data.icmp.a;
    const cb = ci.data.icmp.b;
    if (func.instConst(ca).ty != sel.ty or func.instConst(cb).ty != sel.ty) return null;

    const t = sel.data.select.t;
    const f = sel.data.select.f;
    const same_order = (t == ca and f == cb);
    const swap_order = (t == cb and f == ca);
    if (!same_order and !swap_order) return null;

    const pair: struct { bin: VecBinOp, red: VecRedOp } = switch (ci.data.icmp.cond) {
        .slt, .sle => if (same_order) .{ .bin = .smin, .red = .smin } else .{ .bin = .smax, .red = .smax },
        .sgt, .sge => if (same_order) .{ .bin = .smax, .red = .smax } else .{ .bin = .smin, .red = .smin },
        .ult, .ule => if (same_order) .{ .bin = .umin, .red = .umin } else .{ .bin = .umax, .red = .umax },
        .ugt, .uge => if (same_order) .{ .bin = .umax, .red = .umax } else .{ .bin = .umin, .red = .umin },
        else => return null,
    };
    if (!isMinMaxSupported(pair.bin, sel.ty, vec_cfg)) return null;
    return .{ .bin_op = pair.bin, .red_op = pair.red, .cond_id = cond_id, .a = ca, .b = cb };
}

/// Classifies an `i32` operand as guaranteed to lie within signed `i16` (`[-32768, 32767]`),
/// unwrapping `zext(i8)`, `sext(i8)`, `sext(i16)`, or an `i32` constant in `[-32768, 32767]`.
/// Strictly rejects `zext(i16)` (whose values reach `65535 > 32767`).
fn matchSatI16Operand(func: *const Func, id: InstId) ?SatNarrowOperand {
    const inst = func.instConst(id);
    if (inst.ty != .i32) return null;
    switch (inst.op) {
        .iconst => {
            const s: i32 = @bitCast(@as(u32, @truncate(inst.data.imm64)));
            if (s < std.math.minInt(i16) or s > std.math.maxInt(i16)) return null;
            return .{ .kind = .iconst_i16, .id = id, .imm16 = @bitCast(@as(i16, @intCast(s))) };
        },
        .zext => {
            const src_id = inst.data.un.a;
            if (func.instConst(src_id).ty == .i8) {
                return .{ .kind = .zext_i8, .id = src_id, .ext_id = id };
            }
            return null;
        },
        .sext => {
            const src_id = inst.data.un.a;
            const src_ty = func.instConst(src_id).ty;
            if (src_ty == .i8) return .{ .kind = .sext_i8, .id = src_id, .ext_id = id };
            if (src_ty == .i16) return .{ .kind = .direct_i16, .id = src_id };
            return null;
        },
        else => return null,
    }
}

/// Recognizes an `i32` clamp to `[0, 255]` or `[-128, 127]` around `add(a, b)` / `sub(a, b)`
/// where both `a` and `b` are provably in signed `i16` (`[-32768, 32767]`), enabling exact
/// `v8i16` `.sadd_sat`/`.ssub_sat` + `.vstore_trunc(.i16 -> .i8)` vectorization (2x lanes).
fn matchI32SatNarrowClamp(func: *const Func, body: BlockId, val_id: InstId, vec_cfg: VecConfig) ?SatNarrowI16 {
    if (!vec_cfg.has_sat_arith or !vec_cfg.has_int_minmax) return null;
    const outer = func.instConst(val_id);
    if (outer.ty != .i32 or outer.block != body) return null;

    var x_id: InstId = .none;
    var lo_v: i32 = 0;
    var hi_v: i32 = 0;

    if (matchBitmaskClamp(func, val_id, 8, vec_cfg)) |cm| {
        if (cm.max_val != 255) return null;
        x_id = cm.x;
        lo_v = 0;
        hi_v = 255;
    } else if (outer.op == .select) blk_sel: {
        // Case A: `smax(smin(x, hi), lo)` or `smin(smax(x, lo), hi)`.
        if (matchIntMinMax(func, val_id, vec_cfg)) |mm_out| {
            if (mm_out.bin_op == .smax or mm_out.bin_op == .smin) {
                const out_is_smax = (mm_out.bin_op == .smax);
                const out_c_opt: ?struct { inner: InstId, c: i32 } = blk_oc: {
                    if (getConstInt(func, mm_out.b)) |cv| break :blk_oc .{ .inner = mm_out.a, .c = @bitCast(@as(u32, @truncate(cv))) };
                    if (getConstInt(func, mm_out.a)) |cv| break :blk_oc .{ .inner = mm_out.b, .c = @bitCast(@as(u32, @truncate(cv))) };
                    break :blk_oc null;
                };
                if (out_c_opt) |oc| {
                    if (matchIntMinMax(func, oc.inner, vec_cfg)) |mm_in| {
                        if ((out_is_smax and mm_in.bin_op == .smin) or (!out_is_smax and mm_in.bin_op == .smax)) {
                            const in_c_opt: ?struct { x: InstId, c: i32 } = blk_ic: {
                                if (getConstInt(func, mm_in.b)) |cv| break :blk_ic .{ .x = mm_in.a, .c = @bitCast(@as(u32, @truncate(cv))) };
                                if (getConstInt(func, mm_in.a)) |cv| break :blk_ic .{ .x = mm_in.b, .c = @bitCast(@as(u32, @truncate(cv))) };
                                break :blk_ic null;
                            };
                            if (in_c_opt) |ic| {
                                x_id = ic.x;
                                lo_v = if (out_is_smax) oc.c else ic.c;
                                hi_v = if (out_is_smax) ic.c else oc.c;
                                break :blk_sel;
                            }
                        }
                    }
                }
            }
        }
        // Case B: nested-if `select(icmp(x < lo), lo, smin(x, hi))` / `select(icmp(x > hi), hi, smax(x, lo))`.
        const ci = func.instConst(outer.data.select.cond);
        if (ci.op != .icmp or ci.block != body) return null;
        if (func.instConst(ci.data.icmp.a).ty != .i32) return null;
        const t_id = outer.data.select.t;
        const f_id = outer.data.select.f;
        const arm: struct { const_on_true: bool, bound_c: i32, inner_id: InstId } = blk_arm: {
            if (getConstInt(func, t_id)) |cv| break :blk_arm .{ .const_on_true = true, .bound_c = @bitCast(@as(u32, @truncate(cv))), .inner_id = f_id };
            if (getConstInt(func, f_id)) |cv| break :blk_arm .{ .const_on_true = false, .bound_c = @bitCast(@as(u32, @truncate(cv))), .inner_id = t_id };
            return null;
        };
        const mm_in = matchIntMinMax(func, arm.inner_id, vec_cfg) orelse return null;
        const inner_is_smin = (mm_in.bin_op == .smin);
        if (!inner_is_smin and mm_in.bin_op != .smax) return null;
        const in_pair: struct { x: InstId, inner_c: i32 } = blk_ip: {
            if (getConstInt(func, mm_in.b)) |cv| break :blk_ip .{ .x = mm_in.a, .inner_c = @bitCast(@as(u32, @truncate(cv))) };
            if (getConstInt(func, mm_in.a)) |cv| break :blk_ip .{ .x = mm_in.b, .inner_c = @bitCast(@as(u32, @truncate(cv))) };
            return null;
        };
        const norm_cond: ICmpCond = blk_nc: {
            if (ci.data.icmp.a == in_pair.x) {
                if (getConstInt(func, ci.data.icmp.b)) |cv| {
                    if (@as(i32, @bitCast(@as(u32, @truncate(cv)))) == arm.bound_c) break :blk_nc ci.data.icmp.cond;
                }
            }
            if (ci.data.icmp.b == in_pair.x) {
                if (getConstInt(func, ci.data.icmp.a)) |cv| {
                    if (@as(i32, @bitCast(@as(u32, @truncate(cv)))) == arm.bound_c) break :blk_nc ci.data.icmp.cond.swap();
                }
            }
            return null;
        };
        const valid_pol = if (inner_is_smin)
            (if (arm.const_on_true) (norm_cond == .slt or norm_cond == .sle) else (norm_cond == .sge or norm_cond == .sgt))
        else
            (if (arm.const_on_true) (norm_cond == .sgt or norm_cond == .sge) else (norm_cond == .sle or norm_cond == .slt));
        if (!valid_pol) return null;
        x_id = in_pair.x;
        lo_v = if (inner_is_smin) arm.bound_c else in_pair.inner_c;
        hi_v = if (inner_is_smin) in_pair.inner_c else arm.bound_c;
    } else return null;

    if (!((lo_v == 0 and hi_v == 255) or (lo_v == -128 and hi_v == 127))) return null;

    const x_inst = func.instConst(x_id);
    if (x_inst.block != body or x_inst.ty != .i32) return null;
    if (x_inst.op != .add and x_inst.op != .sub) return null;
    const op_a = matchSatI16Operand(func, x_inst.data.bin.a) orelse return null;
    const op_b = matchSatI16Operand(func, x_inst.data.bin.b) orelse return null;
    return .{
        .is_sub = (x_inst.op == .sub),
        .a = op_a,
        .b = op_b,
        .lo = @intCast(lo_v),
        .hi = @intCast(hi_v),
    };
}

fn validateSatI16Operand(
    func: *const Func,
    cfg: *const Cfg,
    m: *MatchedLoop,
    op: SatNarrowOperand,
    vec_cfg: VecConfig,
) bool {
    switch (op.kind) {
        .iconst_i16 => return true,
        .direct_i16 => return validateVecExpr(func, cfg, m, op.id, vec_cfg, 0, false),
        .zext_i8, .sext_i8 => {
            const inst = func.instConst(op.id);
            if (isOutsideLoop(func, op.id, m.header, m.body)) {
                return cfg.dominates(inst.block, m.header);
            }
            if (inst.block != m.body or inst.op != .load or inst.ty != .i8) return false;
            if (!vec_cfg.has_load_ext) return false;
            if (inst.data.load.flags.is_volatile or inst.data.load.flags.is_atomic) return false;
            const am = matchStridedAddrEx(
                func,
                cfg,
                m.header,
                m.body,
                m.iv_id,
                m.iv_kind,
                m.iv_ty,
                m.ptr_ivs[0..m.num_ptr_ivs],
                m.aux_int_ivs[0..m.num_aux_int_ivs],
                m,
                1,
                inst.data.load.ptr,
                inst.data.load.off,
                false,
                vec_cfg.has_vrev,
            ) orelse return false;
            if (!applyAddrMatchGuards(m, am)) return false;
            return recordLoad(m, op.id, am.addr);
        },
    }
}

fn collectSatI16OperandSplats(
    gpa: Allocator,
    func: *Func,
    pre_bb: BlockId,
    splat_cache: *SplatCache,
    shift_cnt_cache: *SplatCache,
    const_splats: *ConstSplatCache,
    m: *const MatchedLoop,
    op: SatNarrowOperand,
    vec_ty: ScalarType,
    vec_cfg: VecConfig,
) Allocator.Error!void {
    switch (op.kind) {
        .iconst_i16 => {
            if (!splat_cache.contains(op.id)) {
                const c = try func.addIconst(gpa, pre_bb, .i16, op.imm16);
                const sp = try func.appendInst(gpa, pre_bb, .vsplat, vec_ty, .{ .vsplat = .{ .elem = .i16, .a = c } });
                try splat_cache.put(gpa, op.id, sp);
            }
        },
        .direct_i16 => try collectSplats(gpa, func, pre_bb, splat_cache, shift_cnt_cache, const_splats, m, op.id, vec_ty, vec_cfg),
        .zext_i8, .sext_i8 => {
            if (isOutsideLoop(func, op.id, m.header, m.body) and !splat_cache.contains(op.ext_id)) {
                const ext_op: ir.Opcode = if (op.kind == .sext_i8) .sext else .zext;
                const w16 = try func.appendInst(gpa, pre_bb, ext_op, .i16, .{ .un = .{ .a = op.id } });
                const sp = try func.appendInst(gpa, pre_bb, .vsplat, vec_ty, .{ .vsplat = .{ .elem = .i16, .a = w16 } });
                try splat_cache.put(gpa, op.ext_id, sp);
            }
        },
    }
}

fn emitSatI16Operand(
    gpa: Allocator,
    func: *Func,
    pre_bb: BlockId,
    loop_bb: BlockId,
    m: *const MatchedLoop,
    op: SatNarrowOperand,
    vec_ty: ScalarType,
    lanes: u32,
    vec_cfg: VecConfig,
    splat_cache: *const SplatCache,
    shift_cnt_cache: *const SplatCache,
    const_splats: *const ConstSplatCache,
    addr_cache: *LoopAddrCache,
    expr_cache: *SplatCache,
    unroll_idx: u32,
) Allocator.Error!InstId {
    switch (op.kind) {
        .iconst_i16 => return splat_cache.get(op.id).?,
        .direct_i16 => return emitVecExpr(gpa, func, pre_bb, loop_bb, m, op.id, vec_ty, lanes, vec_cfg, splat_cache, shift_cnt_cache, const_splats, addr_cache, expr_cache, unroll_idx),
        .zext_i8, .sext_i8 => {
            if (isOutsideLoop(func, op.id, m.header, m.body)) {
                return splat_cache.get(op.ext_id).?;
            }
            const addr = lookupVisitedLoadAddr(m, op.id);
            const elem_ptr = try addr_cache.getAddrPtr(gpa, func, pre_bb, loop_bb, m, addr);
            const total_off = chunkByteOff(addr, unroll_idx, lanes);
            const vld = try func.appendInst(gpa, loop_bb, .vload_ext, vec_ty, .{
                .vload_ext = .{
                    .src_elem = .i8,
                    .dst_elem = .i16,
                    .signed = (op.kind == .sext_i8),
                    .flags = MemFlags.fromAlign(1),
                    .ptr = elem_ptr,
                    .off = total_off,
                },
            });
            return if (addr.stride_dir < 0)
                try func.appendInst(gpa, loop_bb, .vrev, vec_ty, .{ .vrev = .{ .elem = .i16, .a = vld } })
            else
                vld;
        },
    }
}

const BitmaskClampMatch = struct {
    x: InstId,
    max_val: u32,
};

/// Recognizes the exact 32-bit bitmask-clamp idiom directly in the vectorizer so scalar
/// loops keep their compact single-`cmov` form while vectorized loops lower directly to
/// 2-op `vpminsd` + `vpmaxsd`:
///   - Explicit (`implicit_trunc_bits == 0`):
///       `select((x & ~M) != 0, ((~x) >>s 31) & M, x)` (or `== 0` with swapped arms)
///     for any contiguous power-of-two-minus-one mask `M = (1 << p) - 1` (`1 <= p <= 31`).
///   - Under an enclosing narrowing store `trunc -> i8/i16` (`implicit_trunc_bits` in `{8, 16}`):
///       `select((x & ~M) != 0, (~x) >>s 31, x)` where `M == (1 << implicit_trunc_bits) - 1`
///     (since `trunc((-1: i32) -> iN) == M` and `trunc(0 -> iN) == 0`).
///
/// Exact for all `2^32` signed `i32` inputs `x` (including `INT32_MIN`/`INT32_MAX`):
///   - `(x & ~M) == 0`: sign bit 31 is 0 and all bits above `M` are 0, so `0 <= x <= M`.
///   - `(x & ~M) != 0` and `x < 0`: `~x >= 0`, so `(~x) >>s 31 == 0`, giving `0`.
///   - `(x & ~M) != 0` and `x >= 0`: `x > M` and `~x < 0`, so `(~x) >>s 31 == -1`, giving `M`.
fn matchBitmaskClamp(
    func: *const Func,
    sel_id: InstId,
    implicit_trunc_bits: u32,
    vec_cfg: VecConfig,
) ?BitmaskClampMatch {
    const sel = func.instConst(sel_id);
    if (sel.op != .select or sel.ty != .i32) return null;
    if (!isMinMaxSupported(.smin, .i32, vec_cfg) or !isMinMaxSupported(.smax, .i32, vec_cfg)) return null;
    const ci = func.instConst(sel.data.select.cond);
    if (ci.op != .icmp) return null;
    const cc = ci.data.icmp.cond;
    if (cc != .ne and cc != .eq) return null;

    const ca = func.instConst(ci.data.icmp.a);
    const cb = func.instConst(ci.data.icmp.b);
    const and_id: InstId = if (cb.op == .iconst and (cb.data.imm64 & 0xffff_ffff) == 0)
        ci.data.icmp.a
    else if (ca.op == .iconst and (ca.data.imm64 & 0xffff_ffff) == 0)
        ci.data.icmp.b
    else
        return null;

    const and_i = func.instConst(and_id);
    if (and_i.op != .bit_and or and_i.ty != .i32) return null;
    const aa = func.instConst(and_i.data.bin.a);
    const ab = func.instConst(and_i.data.bin.b);
    const x_id: InstId, const inv_mask_u32: u32 = if (ab.op == .iconst)
        .{ and_i.data.bin.a, @truncate(ab.data.imm64) }
    else if (aa.op == .iconst)
        .{ and_i.data.bin.b, @truncate(aa.data.imm64) }
    else
        return null;

    const max_val: u32 = ~inv_mask_u32;
    if (max_val == 0 or max_val > 0x7fff_ffff) return null;
    if ((max_val & (max_val +% 1)) != 0) return null;

    const clamp_arm = if (cc == .ne) sel.data.select.t else sel.data.select.f;
    const pass_arm = if (cc == .ne) sel.data.select.f else sel.data.select.t;
    if (pass_arm != x_id) return null;

    const isSignFillOfNotX = struct {
        fn check(f: *const Func, cand_id: InstId, x: InstId) bool {
            const sh = f.instConst(cand_id);
            if (sh.op != .shr_s or sh.ty != .i32) return false;
            const sh_amt = f.instConst(sh.data.bin.b);
            if (sh_amt.op != .iconst or (sh_amt.data.imm64 & 31) != 31) return false;
            const not_i = f.instConst(sh.data.bin.a);
            if (not_i.op == .bit_not and not_i.data.un.a == x) return true;
            if (not_i.op == .bit_xor) {
                const xa = f.instConst(not_i.data.bin.a);
                const xb = f.instConst(not_i.data.bin.b);
                if (not_i.data.bin.a == x and xb.op == .iconst and (xb.data.imm64 & 0xffff_ffff) == 0xffff_ffff) return true;
                if (not_i.data.bin.b == x and xa.op == .iconst and (xa.data.imm64 & 0xffff_ffff) == 0xffff_ffff) return true;
            }
            return false;
        }
    }.check;

    // First try explicit masked clamp `((~x) >>s 31) & M` (valid at any nesting depth).
    const ca_inst = func.instConst(clamp_arm);
    if (ca_inst.op == .bit_and and ca_inst.ty == .i32) {
        const la = func.instConst(ca_inst.data.bin.a);
        const lb = func.instConst(ca_inst.data.bin.b);
        const fill_id: ?InstId = if (lb.op == .iconst and @as(u32, @truncate(lb.data.imm64)) == max_val)
            ca_inst.data.bin.a
        else if (la.op == .iconst and @as(u32, @truncate(la.data.imm64)) == max_val)
            ca_inst.data.bin.b
        else
            null;
        if (fill_id) |fid| {
            if (isSignFillOfNotX(func, fid, x_id)) {
                return .{ .x = x_id, .max_val = max_val };
            }
        }
    }

    // Second, when directly feeding a narrowing store `trunc -> i8/i16`, allow unmasked `(~x) >>s 31`.
    if (implicit_trunc_bits > 0) {
        const want_mask: u32 = (@as(u32, 1) << @intCast(implicit_trunc_bits)) - 1;
        if (max_val == want_mask and isSignFillOfNotX(func, clamp_arm, x_id)) {
            return .{ .x = x_id, .max_val = max_val };
        }
    }
    return null;
}

/// Returns the implicit truncation width in bits (`8` or `16`) when a narrowing store
/// truncates `i32` directly to `i8`/`i16`, or `0` otherwise.
fn storeImplicitTruncBits(m: *const MatchedLoop, st: StoreInfo) u32 {
    if (m.vec_elem != .i32 or st.store_elem == m.vec_elem) return 0;
    return switch (st.store_elem) {
        .i8 => 8,
        .i16 => 16,
        else => 0,
    };
}

const VecSelectMatch = struct {
    is_float: bool,
    cond_u8: u8,
    ca: InstId,
    cb: InstId,
    t: InstId,
    f: InstId,
};

/// Matches branchless `select(icmp/fcmp(ca, cb), t, f)` lowerable to target-independent `vcmp` + `vselect`.
/// Normalizes integer `ne`/`sle`/`sge` by inverting the condition and swapping `(t, f)`.
fn matchVecSelect(func: *const Func, sel_id: InstId, elem_ty: ScalarType, vec_cfg: VecConfig) ?VecSelectMatch {
    if (!vec_cfg.has_vselect) return null;
    const sel = func.instConst(sel_id);
    if (sel.op != .select or sel.ty != elem_ty) return null;
    const ci = func.instConst(sel.data.select.cond);
    if (ci.block != sel.block) return null;
    if (ci.op == .icmp) {
        if (!elem_ty.isInt() or elem_ty == .i1 or elem_ty == .i128) return null;
        if (elem_ty == .i64 and vec_cfg.vec_bytes < 32) return null;
        const ca = ci.data.icmp.a;
        const cb = ci.data.icmp.b;
        if (func.instConst(ca).ty != elem_ty or func.instConst(cb).ty != elem_ty) return null;
        const t = sel.data.select.t;
        const f = sel.data.select.f;
        return switch (ci.data.icmp.cond) {
            .eq, .sgt, .slt => .{ .is_float = false, .cond_u8 = @backingInt(ci.data.icmp.cond), .ca = ca, .cb = cb, .t = t, .f = f },
            .ne => .{ .is_float = false, .cond_u8 = @backingInt(ICmpCond.eq), .ca = ca, .cb = cb, .t = f, .f = t },
            .sle => .{ .is_float = false, .cond_u8 = @backingInt(ICmpCond.sgt), .ca = ca, .cb = cb, .t = f, .f = t },
            .sge => .{ .is_float = false, .cond_u8 = @backingInt(ICmpCond.slt), .ca = ca, .cb = cb, .t = f, .f = t },
            else => null,
        };
    }
    if (ci.op == .fcmp) {
        if (!elem_ty.isFloat() or !vec_cfg.has_float_vec) return null;
        const ca = ci.data.fcmp.a;
        const cb = ci.data.fcmp.b;
        if (func.instConst(ca).ty != elem_ty or func.instConst(cb).ty != elem_ty) return null;
        if (vec_cfg.vec_bytes == 16) {
            switch (ci.data.fcmp.cond) {
                .oeq, .olt, .ole, .ogt, .oge, .uno, .une, .uge, .ugt, .ord => {},
                else => return null,
            }
        }
        return .{
            .is_float = true,
            .cond_u8 = @backingInt(ci.data.fcmp.cond),
            .ca = ca,
            .cb = cb,
            .t = sel.data.select.t,
            .f = sel.data.select.f,
        };
    }
    return null;
}

const WidenedLoadMatch = struct {
    load_id: InstId,
    src_elem: VecElem,
    signed: bool,
    addr: UnitStrideAddr,
};

fn isConstVal(func: *const Func, id: InstId, val: u64) bool {
    const inst = func.instConst(id);
    return inst.op == .iconst and inst.data.imm64 == val;
}

fn getConstInt(func: *const Func, id: InstId) ?u64 {
    const inst = func.instConst(id);
    return if (inst.op == .iconst) inst.data.imm64 else null;
}

fn isOutsideLoop(func: *const Func, id: InstId, header: BlockId, body: BlockId) bool {
    const blk = func.instConst(id).block;
    return blk != header and blk != body;
}

/// Extracts `(iv, const_elem_delta)` from `iv`, `add(iv, k)`, or `add(k, iv)` where `0 <= k <= 64`.
fn matchIvPlusConst(func: *const Func, body: BlockId, iv: InstId, id: InstId) ?i64 {
    if (id == iv) return 0;
    const inst = func.instConst(id);
    if (inst.block != body or inst.op != .add) return null;
    if (inst.data.bin.a == iv) {
        if (getConstInt(func, inst.data.bin.b)) |c| {
            if (c <= 64) return @intCast(c);
        }
    } else if (inst.data.bin.b == iv) {
        if (getConstInt(func, inst.data.bin.a)) |c| {
            if (c <= 64) return @intCast(c);
        }
    }
    return null;
}

const AuxWiden = struct { idx: u8, is_zext: bool };

const StridedAddrMatch = struct {
    addr: UnitStrideAddr,
    /// True iff `zext(iv -> ptr_int_ty)` was unwrapped on a signed `i32` IV (requires `iv_in >= 0`).
    used_zext_on_signed_iv: bool = false,
    /// True iff `sext(0 - iv)` / `sext(-iv)` was unwrapped on a signed `i32` IV (requires `iv_in != INT32_MIN`).
    needs_not_i32_min: bool = false,
    /// Optional non-wrap guard for an `i32` `sub(inv, iv)` widened to `i64`.
    rev_sub_guard: ?RevSubGuard = null,
    /// When non-null, `aux_int_ivs[aux_idx]` was widened via `sext`/`zext`.
    aux_widen: ?AuxWiden = null,
};

fn isValidStoreTruncPair(src: VecElem, dst: VecElem) bool {
    return (src == .i32 and (dst == .i8 or dst == .i16)) or
        (src == .i16 and dst == .i8) or
        (src == .i64 and dst == .i32);
}

/// Checks whether `load_id` is a non-volatile, non-atomic `.ptr` load in `body` from a
/// loop-invariant address dominating `header` (e.g. `in[0]`, `out[0]` in planar DSP kernels).
fn isCandidateHoistedPtrLoad(func: *const Func, cfg: *const Cfg, header: BlockId, body: BlockId, load_id: InstId) bool {
    const inst = func.instConst(load_id);
    if (inst.op != .load or inst.ty != .ptr or inst.block != body) return false;
    if (inst.data.load.flags.is_volatile or inst.data.load.flags.is_atomic) return false;
    const tp = inst.data.load.ptr;
    if (!isOutsideLoop(func, tp, header, body)) return false;
    return cfg.dominates(func.instConst(tp).block, header);
}

/// Registers (or deduplicates) a hoisted pointer-table load on `m`, returning its index.
fn recordHoistedPtrLoad(func: *const Func, m: *MatchedLoop, load_id: InstId) ?u8 {
    for (m.hoisted_ptr_loads[0..m.num_hoisted_ptr_loads], 0..) |hpl, idx| {
        if (hpl.load_id == load_id) return @intCast(idx);
    }
    if (m.num_hoisted_ptr_loads >= MAX_HOISTED_PTR_LOADS) return null;
    const ld = func.instConst(load_id).data.load;
    const idx = m.num_hoisted_ptr_loads;
    m.hoisted_ptr_loads[idx] = .{
        .load_id = load_id,
        .table_ptr = ld.ptr,
        .table_off = ld.off,
        .flags = ld.flags,
    };
    m.num_hoisted_ptr_loads += 1;
    return idx;
}

/// Records all runtime guard requirements from a matched address onto `m`.
fn applyAddrMatchGuards(m: *MatchedLoop, am: StridedAddrMatch) bool {
    if (am.used_zext_on_signed_iv) m.needs_nonneg_iv = true;
    if (am.needs_not_i32_min) m.needs_not_i32_min = true;
    if (am.aux_widen) |aw| {
        if (aw.is_zext) {
            m.aux_int_ivs[aw.idx].used_zext = true;
        } else {
            m.aux_int_ivs[aw.idx].used_sext = true;
        }
    }
    if (am.rev_sub_guard) |rg| {
        for (m.rev_sub_guards[0..m.num_rev_sub_guards]) |prev| {
            if (prev.inv_id == rg.inv_id and prev.is_zext == rg.is_zext) return true;
        }
        if (m.num_rev_sub_guards >= MAX_REV_SUB_GUARDS) return false;
        m.rev_sub_guards[m.num_rev_sub_guards] = rg;
        m.num_rev_sub_guards += 1;
    }
    return true;
}

/// Matches `neg(iv)`, `sub(0, iv)`, or `sub(inv, iv)` in `body` where `inv` is loop-invariant
/// dominating `header`. Returns `inv == .none` for `-iv` / `0 - iv`.
fn matchRevSubOfIv(
    func: *const Func,
    cfg: *const Cfg,
    header: BlockId,
    body: BlockId,
    iv: InstId,
    id: InstId,
) ?InstId {
    const inst = func.instConst(id);
    if (inst.block != body) return null;
    if (inst.op == .neg and inst.data.un.a == iv) return .none;
    if (inst.op == .sub and inst.data.bin.b == iv) {
        const lhs = inst.data.bin.a;
        if (isConstVal(func, lhs, 0)) return .none;
        if (isOutsideLoop(func, lhs, header, body) and cfg.dominates(func.instConst(lhs).block, header)) {
            return lhs;
        }
    }
    return null;
}

const IndexMatch = struct {
    kind: AddrKind = .iv_fwd,
    iv_idx: u8 = 0,
    stride_dir: i8 = 1,
    delta: i64 = 0,
    rev_base: InstId = .none,
    rev_sub_ty: ScalarType = .i64,
    index_is_zext: bool = false,
    used_zext_on_signed_iv: bool = false,
    needs_not_i32_min: bool = false,
    rev_sub_guard: ?RevSubGuard = null,
    aux_widen: ?AuxWiden = null,
};

/// Unwraps an index value of type `ptr_int_ty` referencing either the primary induction variable
/// `iv` (forward `iv` or reverse `-iv` / `inv - iv`) or an auxiliary integer IV `aux_int_ivs[k]`,
/// unwrapping `sext`/`zext` on `i32` IVs and recording exact wrap-free runtime guard requirements.
fn matchIvIndex(
    func: *const Func,
    cfg: *const Cfg,
    header: BlockId,
    body: BlockId,
    iv: InstId,
    iv_kind: IvKind,
    iv_ty: ScalarType,
    aux_int_ivs: []const AuxIntIvInfo,
    id: InstId,
    allow_const_iv_shift: bool,
    allow_rev: bool,
) ?IndexMatch {
    const ptr_int_ty = func.target.ptrIntType();
    if (iv_ty == ptr_int_ty) {
        if (id == iv) return .{ .kind = .iv_fwd, .delta = 0 };
        if (allow_const_iv_shift) {
            if (matchIvPlusConst(func, body, iv, id)) |d| {
                return .{ .kind = .iv_fwd, .delta = d };
            }
        }
        if (allow_rev and !allow_const_iv_shift) {
            if (matchRevSubOfIv(func, cfg, header, body, iv, id)) |rev_inv| {
                return .{
                    .kind = .iv_rev,
                    .stride_dir = -1,
                    .rev_base = rev_inv,
                    .rev_sub_ty = ptr_int_ty,
                };
            }
        }
    } else {
        // Narrow `i32` primary IV extended to 64-bit `ptr_int_ty`.
        assert(iv_ty == .i32 and ptr_int_ty == .i64);
        const inst = func.instConst(id);
        if (inst.block == body and inst.ty == .i64) {
            if (inst.op == .sext and iv_kind == .signed_lt) {
                const src = inst.data.un.a;
                if (src == iv) return .{ .kind = .iv_fwd, .delta = 0 };
                if (allow_const_iv_shift) {
                    if (matchIvPlusConst(func, body, iv, src)) |d| {
                        return .{ .kind = .iv_fwd, .delta = d };
                    }
                }
                if (allow_rev and !allow_const_iv_shift) {
                    if (matchRevSubOfIv(func, cfg, header, body, iv, src)) |rev_inv| {
                        return .{
                            .kind = .iv_rev,
                            .stride_dir = -1,
                            .rev_base = rev_inv,
                            .rev_sub_ty = .i32,
                            .index_is_zext = false,
                            .needs_not_i32_min = rev_inv == .none,
                            .rev_sub_guard = if (rev_inv != .none) .{ .inv_id = rev_inv, .is_zext = false } else null,
                        };
                    }
                }
            } else if (inst.op == .zext) {
                const src = inst.data.un.a;
                const used_zext_signed = iv_kind == .signed_lt;
                if (src == iv) return .{ .kind = .iv_fwd, .delta = 0, .used_zext_on_signed_iv = used_zext_signed };
                if (allow_const_iv_shift) {
                    if (matchIvPlusConst(func, body, iv, src)) |d| {
                        return .{ .kind = .iv_fwd, .delta = d, .used_zext_on_signed_iv = used_zext_signed };
                    }
                }
                if (allow_rev and !allow_const_iv_shift) {
                    if (matchRevSubOfIv(func, cfg, header, body, iv, src)) |rev_inv| {
                        if (rev_inv != .none) {
                            return .{
                                .kind = .iv_rev,
                                .stride_dir = -1,
                                .rev_base = rev_inv,
                                .rev_sub_ty = .i32,
                                .index_is_zext = true,
                                .rev_sub_guard = .{ .inv_id = rev_inv, .is_zext = true },
                            };
                        }
                    }
                }
            }
        }
    }

    // Auxiliary integer IVs (`aux_int_ivs[k]`, stepping `+1` or `-1`).
    if (!allow_const_iv_shift and aux_int_ivs.len > 0) {
        const inst = func.instConst(id);
        for (aux_int_ivs, 0..) |aux, k| {
            if (aux.step < 0 and !allow_rev) continue;
            if (aux.ty == ptr_int_ty) {
                if (id == aux.param_id) {
                    return .{
                        .kind = .aux_int_iv,
                        .iv_idx = @intCast(k),
                        .stride_dir = aux.step,
                    };
                }
            } else if (inst.block == body and inst.ty == .i64 and
                (inst.op == .sext or inst.op == .zext) and inst.data.un.a == aux.param_id)
            {
                const is_zext = inst.op == .zext;
                return .{
                    .kind = .aux_int_iv,
                    .iv_idx = @intCast(k),
                    .stride_dir = aux.step,
                    .index_is_zext = is_zext,
                    .aux_widen = .{ .idx = @intCast(k), .is_zext = is_zext },
                };
            }
        }
    }

    return null;
}

/// Matches a unit-stride memory address either via a unit-stride header pointer IV
/// (`ptr_ivs[k]`, stride == `+/- elem_bytes`) or via indexed addressing
/// `base + idx * elem_bytes + const_off` (forward or reverse primary IV, or auxiliary
/// `+1`/`-1` integer IV, with optional hoisted loop-invariant pointer-table base load).
fn matchStridedAddrEx(
    func: *const Func,
    cfg: *const Cfg,
    header: BlockId,
    body: BlockId,
    iv: InstId,
    iv_kind: IvKind,
    iv_ty: ScalarType,
    ptr_ivs: []const PtrIvInfo,
    aux_int_ivs: []const AuxIntIvInfo,
    m_opt: ?*MatchedLoop,
    elem_bytes: u32,
    ptr_id: InstId,
    load_or_store_off: i32,
    allow_const_iv_shift: bool,
    allow_rev: bool,
) ?StridedAddrMatch {
    const eb_i32: i32 = @intCast(elem_bytes);
    // 1. Direct pointer-IV access (`*p++` or `*p--`).
    for (ptr_ivs, 0..) |piv, k| {
        const dir: i8 = if (piv.stride_bytes == eb_i32)
            1
        else if (allow_rev and piv.stride_bytes == -eb_i32)
            -1
        else
            continue;
        if (ptr_id == piv.param_id) {
            if (load_or_store_off > std.math.maxInt(i32) - 512 or load_or_store_off < std.math.minInt(i32) + 512) {
                return null;
            }
            return .{
                .addr = .{
                    .base = ptr_id,
                    .const_off = load_or_store_off,
                    .elem_bytes = elem_bytes,
                    .stride_dir = dir,
                    .kind = .ptr_iv,
                    .iv_idx = @intCast(k),
                },
            };
        }
    }

    // Countdown loops (`cnt != 0`, step `-1`) only allow unit-stride pointer-IV accesses.
    if (iv_kind == .countdown_ne_zero) return null;

    const ptr_inst = func.instConst(ptr_id);
    if (ptr_inst.op != .ptr_add) return null;
    if (ptr_inst.block != body) return null;

    var base = ptr_inst.data.bin.a;
    var off_id = ptr_inst.data.bin.b;
    var extra_byte_off: i64 = load_or_store_off;

    // Unwrap `ptr_add(ptr_add(base, scaled), const_bytes)` if present.
    if (allow_const_iv_shift) {
        if (getConstInt(func, off_id)) |c_bytes| {
            const c_signed: i64 = @bitCast(c_bytes);
            if (c_signed < -4096 or c_signed > 4096) return null;
            const inner = func.instConst(base);
            if (inner.op != .ptr_add or inner.block != body) return null;
            extra_byte_off += c_signed;
            base = inner.data.bin.a;
            off_id = inner.data.bin.b;
        }
    }

    var hoisted_ptr_idx: ?u8 = null;
    if (isOutsideLoop(func, base, header, body)) {
        if (!cfg.dominates(func.instConst(base).block, header)) return null;
    } else if (!allow_const_iv_shift and m_opt != null and isCandidateHoistedPtrLoad(func, cfg, header, body, base)) {
        // Loop-invariant pointer-table load inside `body` (e.g. `in[0]` / `out[0]`):
        // validate the address index first before recording so failed matches leave `m` clean.
        hoisted_ptr_idx = 0xff; // sentinel resolved below once index matching succeeds
    } else {
        return null;
    }

    // Unwrap `add(scaled_off, const_bytes)` when `allow_const_iv_shift` is enabled.
    if (allow_const_iv_shift) {
        const oi0 = func.instConst(off_id);
        if (oi0.op == .add and oi0.block == body) {
            if (getConstInt(func, oi0.data.bin.b)) |c| {
                const cs: i64 = @bitCast(c);
                if (cs >= -4096 and cs <= 4096 and matchIvPlusConst(func, body, iv, off_id) == null) {
                    extra_byte_off += cs;
                    off_id = oi0.data.bin.a;
                }
            }
        }
    }

    // Also unwrap outer 64-bit negation `neg(scaled)` / `sub(0, scaled)` on a forward index.
    var outer_negated = false;
    if (allow_rev and !allow_const_iv_shift) {
        const oi_neg = func.instConst(off_id);
        if (oi_neg.block == body) {
            if (oi_neg.op == .neg) {
                outer_negated = true;
                off_id = oi_neg.data.un.a;
            } else if (oi_neg.op == .sub and isConstVal(func, oi_neg.data.bin.a, 0)) {
                outer_negated = true;
                off_id = oi_neg.data.bin.b;
            }
        }
    }

    var idx_match = blk: {
        const sub_allow_rev = allow_rev and !outer_negated;
        if (elem_bytes == 1) {
            if (matchIvIndex(func, cfg, header, body, iv, iv_kind, iv_ty, aux_int_ivs, off_id, allow_const_iv_shift, sub_allow_rev)) |im| break :blk im;
            const oi = func.instConst(off_id);
            if (oi.block == body and oi.op == .shl and isConstVal(func, oi.data.bin.b, 0)) {
                break :blk matchIvIndex(func, cfg, header, body, iv, iv_kind, iv_ty, aux_int_ivs, oi.data.bin.a, allow_const_iv_shift, sub_allow_rev);
            }
            if (oi.block == body and oi.op == .mul and isConstVal(func, oi.data.bin.b, 1)) {
                break :blk matchIvIndex(func, cfg, header, body, iv, iv_kind, iv_ty, aux_int_ivs, oi.data.bin.a, allow_const_iv_shift, sub_allow_rev);
            }
            break :blk null;
        }
        const oi = func.instConst(off_id);
        if (oi.block != body) break :blk null;
        const sh = elemShift(elem_bytes);
        if (oi.op == .shl and isConstVal(func, oi.data.bin.b, sh)) {
            break :blk matchIvIndex(func, cfg, header, body, iv, iv_kind, iv_ty, aux_int_ivs, oi.data.bin.a, allow_const_iv_shift, sub_allow_rev);
        }
        if (oi.op == .mul) {
            if (isConstVal(func, oi.data.bin.b, elem_bytes)) {
                break :blk matchIvIndex(func, cfg, header, body, iv, iv_kind, iv_ty, aux_int_ivs, oi.data.bin.a, allow_const_iv_shift, sub_allow_rev);
            }
            if (isConstVal(func, oi.data.bin.a, elem_bytes)) {
                break :blk matchIvIndex(func, cfg, header, body, iv, iv_kind, iv_ty, aux_int_ivs, oi.data.bin.b, allow_const_iv_shift, sub_allow_rev);
            }
        }
        break :blk null;
    } orelse return null;

    if (outer_negated) {
        if (idx_match.kind != .iv_fwd or idx_match.delta != 0) return null;
        idx_match.kind = .iv_rev;
        idx_match.stride_dir = -1;
        idx_match.rev_base = .none;
        idx_match.rev_sub_ty = func.target.ptrIntType();
    }

    const total_off: i64 = extra_byte_off + idx_match.delta * @as(i64, elem_bytes);

    // Ensure adding/subtracting max unroll offset (e.g. +/-256 bytes) cannot overflow i32.
    if (total_off > std.math.maxInt(i32) - 512 or total_off < std.math.minInt(i32) + 512) {
        return null;
    }

    if (hoisted_ptr_idx != null) {
        hoisted_ptr_idx = recordHoistedPtrLoad(func, m_opt.?, base) orelse return null;
    }

    return .{
        .addr = .{
            .base = base,
            .const_off = @intCast(total_off),
            .elem_bytes = elem_bytes,
            .stride_dir = idx_match.stride_dir,
            .kind = idx_match.kind,
            .iv_idx = idx_match.iv_idx,
            .rev_base = idx_match.rev_base,
            .rev_sub_ty = idx_match.rev_sub_ty,
            .index_is_zext = idx_match.index_is_zext,
            .hoisted_ptr_idx = hoisted_ptr_idx,
        },
        .used_zext_on_signed_iv = idx_match.used_zext_on_signed_iv,
        .needs_not_i32_min = idx_match.needs_not_i32_min,
        .rev_sub_guard = idx_match.rev_sub_guard,
        .aux_widen = idx_match.aux_widen,
    };
}

fn matchStridedAddr(
    func: *const Func,
    cfg: *const Cfg,
    header: BlockId,
    body: BlockId,
    iv: InstId,
    elem_bytes: u32,
    ptr_id: InstId,
    load_or_store_off: i32,
    allow_const_iv_shift: bool,
) ?UnitStrideAddr {
    const res = matchStridedAddrEx(
        func,
        cfg,
        header,
        body,
        iv,
        .unsigned_lt,
        func.target.ptrIntType(),
        &.{},
        &.{},
        null,
        elem_bytes,
        ptr_id,
        load_or_store_off,
        allow_const_iv_shift,
        false,
    ) orelse return null;
    return res.addr;
}

/// Matches a forward stride-2 store address with per-iteration byte stride `2 * elem_bytes`,
/// supporting both:
///   1. Pointer IVs stepping by `+2 * elem_bytes` (with optional constant `ptr_add(p, c)` + `off`,
///      e.g. `*samples++ = even; *samples++ = odd;`), and
///   2. Forward indexed accesses `base + (2 * iv) * elem_bytes + const_off` and
///      `base + (2 * iv + 1) * elem_bytes + const_off` (with optional hoisted pointer-table base).
///
/// Returned `addr` carries `stride_mult = 2` and `elem_bytes = elem_bytes`; callers pair two
/// such stores whose `const_off` differs by exact `+elem_bytes` into a single interleaved pair.
fn matchStride2StoreAddr(
    func: *const Func,
    cfg: *const Cfg,
    header: BlockId,
    body: BlockId,
    iv: InstId,
    iv_kind: IvKind,
    iv_ty: ScalarType,
    ptr_ivs: []const PtrIvInfo,
    aux_int_ivs: []const AuxIntIvInfo,
    m_opt: ?*MatchedLoop,
    elem_bytes: u32,
    ptr_id: InstId,
    store_off: i32,
) ?StridedAddrMatch {
    const stride2: u32 = elem_bytes * 2;
    const stride2_i32: i32 = @intCast(stride2);

    // Unwrap an optional outer constant byte displacement `ptr_add(inner_ptr, const_c)`.
    var cur_ptr = ptr_id;
    var extra_byte_off: i64 = store_off;
    {
        const pi = func.instConst(cur_ptr);
        if (pi.op == .ptr_add and pi.block == body) {
            if (getConstInt(func, pi.data.bin.b)) |c_raw| {
                const c_s: i64 = @bitCast(c_raw);
                if (c_s >= -4096 and c_s <= 4096) {
                    extra_byte_off += c_s;
                    cur_ptr = pi.data.bin.a;
                }
            }
        }
    }

    // 1. Direct pointer-IV access with stride `2 * elem_bytes` (`*s++ = even; *s++ = odd;`).
    for (ptr_ivs, 0..) |piv, k| {
        if (piv.stride_bytes != stride2_i32) continue;
        if (cur_ptr == piv.param_id) {
            if (extra_byte_off > std.math.maxInt(i32) - 1024 or extra_byte_off < std.math.minInt(i32) + 1024) {
                return null;
            }
            return .{
                .addr = .{
                    .base = cur_ptr,
                    .const_off = @intCast(extra_byte_off),
                    .elem_bytes = elem_bytes,
                    .stride_dir = 1,
                    .stride_mult = 2,
                    .kind = .ptr_iv,
                    .iv_idx = @intCast(k),
                },
            };
        }
    }

    // Countdown loops only allow pointer-IV addressing.
    if (iv_kind == .countdown_ne_zero) return null;

    // 2. Forward indexed stride-2 access `base + (2 * iv [+ 1]) * elem_bytes + const_off`.
    const ptr_inst = func.instConst(cur_ptr);
    if (ptr_inst.op != .ptr_add or ptr_inst.block != body) return null;
    const base = ptr_inst.data.bin.a;
    var off_id = ptr_inst.data.bin.b;

    var hoisted_ptr_idx: ?u8 = null;
    if (isOutsideLoop(func, base, header, body)) {
        if (!cfg.dominates(func.instConst(base).block, header)) return null;
    } else if (m_opt != null and isCandidateHoistedPtrLoad(func, cfg, header, body, base)) {
        hoisted_ptr_idx = 0xff;
    } else {
        return null;
    }

    // Peel optional `add(scaled_off, const_bytes)` or `bit_or` is handled below on doubled index.
    {
        const oi0 = func.instConst(off_id);
        if (oi0.op == .add and oi0.block == body) {
            if (getConstInt(func, oi0.data.bin.b)) |c| {
                const cs: i64 = @bitCast(c);
                if (cs >= -4096 and cs <= 4096) {
                    extra_byte_off += cs;
                    off_id = oi0.data.bin.a;
                }
            }
        }
    }

    const ptr_int_ty = func.target.ptrIntType();
    const sh1 = elemShift(elem_bytes);
    const sh2 = strideShift(stride2);

    // Helper: matches `2 * idx` or `2 * idx + 1` in `ptr_int_ty` (wrap-free under `rem <= max_trips`).
    const matchDoubled = struct {
        fn match(f: *const Func, body_bb: BlockId, pty: ScalarType, id: InstId) ?struct { base_idx: InstId, odd_lane: bool } {
            const di = f.instConst(id);
            if (di.block != body_bb or di.ty != pty) return null;
            // Odd lane: `(2 * idx) + 1` or `(2 * idx) | 1`.
            if ((di.op == .add or di.op == .bit_or) and isConstVal(f, di.data.bin.b, 1)) {
                const inner = match(f, body_bb, pty, di.data.bin.a) orelse return null;
                if (inner.odd_lane) return null;
                return .{ .base_idx = inner.base_idx, .odd_lane = true };
            }
            if ((di.op == .add or di.op == .bit_or) and isConstVal(f, di.data.bin.a, 1)) {
                const inner = match(f, body_bb, pty, di.data.bin.b) orelse return null;
                if (inner.odd_lane) return null;
                return .{ .base_idx = inner.base_idx, .odd_lane = true };
            }
            // Even lane: `idx << 1`, `idx * 2`, or `idx + idx`.
            if (di.op == .shl and isConstVal(f, di.data.bin.b, 1)) {
                return .{ .base_idx = di.data.bin.a, .odd_lane = false };
            }
            if (di.op == .mul and isConstVal(f, di.data.bin.b, 2)) {
                return .{ .base_idx = di.data.bin.a, .odd_lane = false };
            }
            if (di.op == .mul and isConstVal(f, di.data.bin.a, 2)) {
                return .{ .base_idx = di.data.bin.b, .odd_lane = false };
            }
            if (di.op == .add and di.data.bin.a == di.data.bin.b) {
                return .{ .base_idx = di.data.bin.a, .odd_lane = false };
            }
            return null;
        }
    }.match;

    var idx_match: ?IndexMatch = null;
    const oi = func.instConst(off_id);
    if (oi.block == body) {
        if (oi.op == .shl and isConstVal(func, oi.data.bin.b, sh2)) {
            idx_match = matchIvIndex(func, cfg, header, body, iv, iv_kind, iv_ty, aux_int_ivs, oi.data.bin.a, false, false);
        } else if (oi.op == .mul and isConstVal(func, oi.data.bin.b, stride2)) {
            idx_match = matchIvIndex(func, cfg, header, body, iv, iv_kind, iv_ty, aux_int_ivs, oi.data.bin.a, false, false);
        } else if (oi.op == .mul and isConstVal(func, oi.data.bin.a, stride2)) {
            idx_match = matchIvIndex(func, cfg, header, body, iv, iv_kind, iv_ty, aux_int_ivs, oi.data.bin.b, false, false);
        } else {
            // Try `(doubled_idx) << sh1` or `(doubled_idx) * elem_bytes` (or raw `doubled_idx` for `elem_bytes == 1`).
            const unscaled: ?InstId = if (elem_bytes == 1)
                off_id
            else if (oi.op == .shl and isConstVal(func, oi.data.bin.b, sh1))
                oi.data.bin.a
            else if (oi.op == .mul and isConstVal(func, oi.data.bin.b, elem_bytes))
                oi.data.bin.a
            else if (oi.op == .mul and isConstVal(func, oi.data.bin.a, elem_bytes))
                oi.data.bin.b
            else
                null;
            if (unscaled) |u_id| {
                if (matchDoubled(func, body, ptr_int_ty, u_id)) |dm| {
                    if (matchIvIndex(func, cfg, header, body, iv, iv_kind, iv_ty, aux_int_ivs, dm.base_idx, false, false)) |im| {
                        idx_match = im;
                        if (dm.odd_lane) extra_byte_off += @as(i64, elem_bytes);
                    }
                }
            }
        }
    }

    const im = idx_match orelse return null;
    if (im.stride_dir != 1 or im.delta != 0) return null;
    if (extra_byte_off > std.math.maxInt(i32) - 1024 or extra_byte_off < std.math.minInt(i32) + 1024) {
        return null;
    }

    if (hoisted_ptr_idx != null) {
        hoisted_ptr_idx = recordHoistedPtrLoad(func, m_opt.?, base) orelse return null;
    }

    return .{
        .addr = .{
            .base = base,
            .const_off = @intCast(extra_byte_off),
            .elem_bytes = elem_bytes,
            .stride_dir = 1,
            .stride_mult = 2,
            .kind = im.kind,
            .iv_idx = im.iv_idx,
            .rev_base = .none,
            .rev_sub_ty = im.rev_sub_ty,
            .index_is_zext = im.index_is_zext,
            .hoisted_ptr_idx = hoisted_ptr_idx,
        },
        .used_zext_on_signed_iv = im.used_zext_on_signed_iv,
        .needs_not_i32_min = im.needs_not_i32_min,
        .rev_sub_guard = im.rev_sub_guard,
        .aux_widen = im.aux_widen,
    };
}

fn matchWidenedLoadEx(
    func: *const Func,
    cfg: *const Cfg,
    header: BlockId,
    body: BlockId,
    iv: InstId,
    iv_kind: IvKind,
    iv_ty: ScalarType,
    ptr_ivs: []const PtrIvInfo,
    aux_int_ivs: []const AuxIntIvInfo,
    m_opt: ?*MatchedLoop,
    dst_elem_ty: ScalarType,
    expr_id: InstId,
    vec_cfg: VecConfig,
    allow_const_iv_shift: bool,
) ?struct { wl: WidenedLoadMatch, am: StridedAddrMatch } {
    if (!vec_cfg.has_load_ext) return null;
    const inst = func.instConst(expr_id);
    if ((inst.op != .zext and inst.op != .sext) or inst.ty != dst_elem_ty or inst.block != body) return null;
    if (!dst_elem_ty.isInt() or dst_elem_ty == .i1 or dst_elem_ty == .i128) return null;
    const dst_ve = scalarToVecElem(dst_elem_ty) orelse return null;

    const ld_id = inst.data.un.a;
    const ld = func.instConst(ld_id);
    if (ld.op != .load or ld.block != body) return null;
    if (ld.data.load.flags.is_volatile or ld.data.load.flags.is_atomic) return null;
    if (!ld.ty.isInt() or ld.ty == .i1 or ld.ty == .i128) return null;
    const src_ve = scalarToVecElem(ld.ty) orelse return null;
    if (src_ve.byteSize() >= dst_ve.byteSize()) return null;

    const am = matchStridedAddrEx(
        func,
        cfg,
        header,
        body,
        iv,
        iv_kind,
        iv_ty,
        ptr_ivs,
        aux_int_ivs,
        m_opt,
        src_ve.byteSize(),
        ld.data.load.ptr,
        ld.data.load.off,
        allow_const_iv_shift,
        vec_cfg.has_vrev and !allow_const_iv_shift,
    ) orelse return null;

    return .{
        .wl = .{
            .load_id = ld_id,
            .src_elem = src_ve,
            .signed = inst.op == .sext,
            .addr = am.addr,
        },
        .am = am,
    };
}

fn matchWidenedLoad(
    func: *const Func,
    cfg: *const Cfg,
    header: BlockId,
    body: BlockId,
    iv: InstId,
    dst_elem_ty: ScalarType,
    expr_id: InstId,
    vec_cfg: VecConfig,
    allow_const_iv_shift: bool,
) ?WidenedLoadMatch {
    const res = matchWidenedLoadEx(
        func,
        cfg,
        header,
        body,
        iv,
        .unsigned_lt,
        func.target.ptrIntType(),
        &.{},
        &.{},
        null,
        dst_elem_ty,
        expr_id,
        vec_cfg,
        allow_const_iv_shift,
    ) orelse return null;
    return res.wl;
}

fn recordLoad(m: *MatchedLoop, load_id: InstId, addr: UnitStrideAddr) bool {
    var load_seen = false;
    for (m.visited_loads[0..m.num_visited_loads]) |vid| {
        if (vid == load_id) {
            load_seen = true;
            break;
        }
    }
    if (!load_seen) {
        if (m.num_visited_loads >= MAX_VISITED_LOADS) return false;
        m.visited_loads[m.num_visited_loads] = load_id;
        m.visited_load_addrs[m.num_visited_loads] = addr;
        m.num_visited_loads += 1;
    }
    var found = false;
    for (m.load_bases[0..m.num_load_bases]) |lb| {
        if (UnitStrideAddr.identical(lb, addr)) {
            found = true;
            break;
        }
    }
    if (!found) {
        if (m.num_load_bases >= MAX_LOAD_BASES) return false;
        m.load_bases[m.num_load_bases] = addr;
        m.num_load_bases += 1;
    }
    return true;
}

/// Looks up a previously validated in-loop load address, returning `null` if `load_id` was
/// not recorded in `m.visited_loads` (for example, a loop-invariant preheader load).
fn findVisitedLoadAddr(m: *const MatchedLoop, load_id: InstId) ?UnitStrideAddr {
    for (m.visited_loads[0..m.num_visited_loads], 0..) |vid, idx| {
        if (vid == load_id) return m.visited_load_addrs[idx];
    }
    return null;
}

fn lookupVisitedLoadAddr(m: *const MatchedLoop, load_id: InstId) UnitStrideAddr {
    return findVisitedLoadAddr(m, load_id) orelse unreachable;
}

/// Finds the first contiguous strided load inside `expr_id` (used to anchor SLP lane ordering).
fn findFirstLoadAddr(
    func: *const Func,
    cfg: *const Cfg,
    header: BlockId,
    body: BlockId,
    iv: InstId,
    elem_ty: ScalarType,
    expr_id: InstId,
    vec_cfg: VecConfig,
    depth: u32,
) ?UnitStrideAddr {
    if (depth >= MAX_EXPR_DEPTH) return null;
    const inst = func.instConst(expr_id);
    if (isOutsideLoop(func, expr_id, header, body) or inst.block == header) return null;
    switch (inst.op) {
        .load => {
            if (inst.ty != elem_ty) return null;
            const ve = scalarToVecElem(elem_ty) orelse return null;
            return matchStridedAddr(func, cfg, header, body, iv, ve.byteSize(), inst.data.load.ptr, inst.data.load.off, true);
        },
        .zext, .sext => {
            if (matchWidenedLoad(func, cfg, header, body, iv, elem_ty, expr_id, vec_cfg, true)) |wl| {
                return wl.addr;
            }
            return null;
        },
        .add, .sub, .mul, .bit_and, .bit_or, .bit_xor, .fadd, .fsub, .fmul, .fdiv => {
            return findFirstLoadAddr(func, cfg, header, body, iv, elem_ty, inst.data.bin.a, vec_cfg, depth + 1) orelse
                findFirstLoadAddr(func, cfg, header, body, iv, elem_ty, inst.data.bin.b, vec_cfg, depth + 1);
        },
        .fsqrt, .ffloor, .fceil, .ftrunc, .fround_even => {
            return findFirstLoadAddr(func, cfg, header, body, iv, elem_ty, inst.data.un.a, vec_cfg, depth + 1);
        },
        .fma => {
            return findFirstLoadAddr(func, cfg, header, body, iv, elem_ty, inst.data.fma.a, vec_cfg, depth + 1) orelse
                findFirstLoadAddr(func, cfg, header, body, iv, elem_ty, inst.data.fma.b, vec_cfg, depth + 1) orelse
                findFirstLoadAddr(func, cfg, header, body, iv, elem_ty, inst.data.fma.c, vec_cfg, depth + 1);
        },
        else => return null,
    }
}

/// Checks that `expr_k` is structurally isomorphic to `expr_0` shifted by exactly `+lane_k` elements
/// on every memory load, with identical loop-invariant scalars/constants on every leaf.
fn matchIsomorphicSlpExpr(
    func: *const Func,
    cfg: *const Cfg,
    m: *MatchedLoop,
    expr_0: InstId,
    expr_k: InstId,
    lane_k: u32,
    vec_cfg: VecConfig,
    depth: u32,
) bool {
    if (depth >= MAX_EXPR_DEPTH) return false;
    const inst0 = func.instConst(expr_0);
    const instk = func.instConst(expr_k);
    if (inst0.ty != m.elem_ty or instk.ty != m.elem_ty) return false;

    if (isOutsideLoop(func, expr_0, m.header, m.body)) {
        return expr_0 == expr_k;
    }
    if (inst0.block == m.header or instk.block == m.header) return false;

    if (inst0.op == .iconst or inst0.op == .fconst) {
        return instk.op == inst0.op and instk.data.imm64 == inst0.data.imm64;
    }
    if (inst0.op != instk.op) return false;

    switch (inst0.op) {
        .load => {
            if (instk.data.load.flags.is_volatile or instk.data.load.flags.is_atomic) return false;
            const a0 = matchStridedAddr(func, cfg, m.header, m.body, m.iv_id, m.elem_bytes, inst0.data.load.ptr, inst0.data.load.off, true) orelse return false;
            const ak = matchStridedAddr(func, cfg, m.header, m.body, m.iv_id, m.elem_bytes, instk.data.load.ptr, instk.data.load.off, true) orelse return false;
            if (a0.base != ak.base) return false;
            const want_off: i64 = @as(i64, a0.const_off) + @as(i64, lane_k) * @as(i64, m.elem_bytes);
            if (@as(i64, ak.const_off) != want_off) return false;
            return recordLoad(m, expr_k, a0);
        },
        .zext, .sext => {
            const w0 = matchWidenedLoad(func, cfg, m.header, m.body, m.iv_id, m.elem_ty, expr_0, vec_cfg, true) orelse return false;
            const wk = matchWidenedLoad(func, cfg, m.header, m.body, m.iv_id, m.elem_ty, expr_k, vec_cfg, true) orelse return false;
            if (w0.src_elem != wk.src_elem or w0.signed != wk.signed) return false;
            if (w0.addr.base != wk.addr.base) return false;
            const want_off: i64 = @as(i64, w0.addr.const_off) + @as(i64, lane_k) * @as(i64, w0.src_elem.byteSize());
            if (@as(i64, wk.addr.const_off) != want_off) return false;
            return recordLoad(m, wk.load_id, w0.addr);
        },
        .add, .sub, .mul, .bit_and, .bit_or, .bit_xor, .fadd, .fsub, .fmul, .fdiv => {
            if (scalarBinToVecBin(inst0.op, m.elem_ty, vec_cfg) == null) return false;
            if (matchIsomorphicSlpExpr(func, cfg, m, inst0.data.bin.a, instk.data.bin.a, lane_k, vec_cfg, depth + 1) and
                matchIsomorphicSlpExpr(func, cfg, m, inst0.data.bin.b, instk.data.bin.b, lane_k, vec_cfg, depth + 1))
            {
                return true;
            }
            const is_comm = inst0.op != .sub and inst0.op != .fsub and inst0.op != .fdiv;
            if (is_comm) {
                return matchIsomorphicSlpExpr(func, cfg, m, inst0.data.bin.a, instk.data.bin.b, lane_k, vec_cfg, depth + 1) and
                    matchIsomorphicSlpExpr(func, cfg, m, inst0.data.bin.b, instk.data.bin.a, lane_k, vec_cfg, depth + 1);
            }
            return false;
        },
        .fsqrt, .ffloor, .fceil, .ftrunc, .fround_even => {
            if (scalarUnToVecUn(inst0.op, m.elem_ty, vec_cfg) == null) return false;
            return matchIsomorphicSlpExpr(func, cfg, m, inst0.data.un.a, instk.data.un.a, lane_k, vec_cfg, depth + 1);
        },
        .fma => {
            if (!vec_cfg.has_fma) return false;
            return matchIsomorphicSlpExpr(func, cfg, m, inst0.data.fma.a, instk.data.fma.a, lane_k, vec_cfg, depth + 1) and
                matchIsomorphicSlpExpr(func, cfg, m, inst0.data.fma.b, instk.data.fma.b, lane_k, vec_cfg, depth + 1) and
                matchIsomorphicSlpExpr(func, cfg, m, inst0.data.fma.c, instk.data.fma.c, lane_k, vec_cfg, depth + 1);
        },
        else => return false,
    }
}

/// Attempts to match a K-way unrolled SLP lane-parallel multi-accumulator loop
/// (`while (i + K <= n) : (i += K)` or `while (i < limit) : (i += K)`).
fn matchSlpLoop(
    func: *const Func,
    cfg: *const Cfg,
    header: BlockId,
    body: BlockId,
    exit_bb: BlockId,
    body_on_then: bool,
    hdr_term_id: InstId,
    cond_id: InstId,
    body_load_count: usize,
    vec_cfg: VecConfig,
) ?MatchedLoop {
    const hdr_blk = func.blockConst(header);
    const body_blk = func.blockConst(body);
    const num_params = hdr_blk.params.items.len;
    if (num_params < 3 or num_params > 1 + MAX_SLP_LANES) return null;
    const k_count: u32 = @intCast(num_params - 1);
    if (!std.math.isPowerOfTwo(k_count)) return null;

    const body_term = func.instConst(body_blk.terminator().?);
    const back_args = func.extraInsts(body_term.data.jmp.args);
    const cond_inst = func.instConst(cond_id);
    const ptr_int_ty = func.target.ptrIntType();

    // Parse header bound: either `iv < limit` OR `add(iv, K) <= limit` (in any orientation).
    var bound_lhs: InstId = .none;
    var limit_id: InstId = .none;
    var bound_mode: SlpBoundMode = .iv_ult_limit;
    if (body_on_then) {
        switch (cond_inst.data.icmp.cond) {
            .ult => {
                bound_lhs = cond_inst.data.icmp.a;
                limit_id = cond_inst.data.icmp.b;
                bound_mode = .iv_ult_limit;
            },
            .ugt => {
                bound_lhs = cond_inst.data.icmp.b;
                limit_id = cond_inst.data.icmp.a;
                bound_mode = .iv_ult_limit;
            },
            .ule => {
                bound_lhs = cond_inst.data.icmp.a;
                limit_id = cond_inst.data.icmp.b;
                bound_mode = .iv_plus_k_ule_limit;
            },
            .uge => {
                bound_lhs = cond_inst.data.icmp.b;
                limit_id = cond_inst.data.icmp.a;
                bound_mode = .iv_plus_k_ule_limit;
            },
            else => return null,
        }
    } else {
        switch (cond_inst.data.icmp.cond) {
            .uge => {
                bound_lhs = cond_inst.data.icmp.a;
                limit_id = cond_inst.data.icmp.b;
                bound_mode = .iv_ult_limit;
            },
            .ule => {
                bound_lhs = cond_inst.data.icmp.b;
                limit_id = cond_inst.data.icmp.a;
                bound_mode = .iv_ult_limit;
            },
            .ugt => {
                bound_lhs = cond_inst.data.icmp.a;
                limit_id = cond_inst.data.icmp.b;
                bound_mode = .iv_plus_k_ule_limit;
            },
            .ult => {
                bound_lhs = cond_inst.data.icmp.b;
                limit_id = cond_inst.data.icmp.a;
                bound_mode = .iv_plus_k_ule_limit;
            },
            else => return null,
        }
    }

    var iv_id: InstId = .none;
    var hdr_add_id: InstId = .none;
    var hdr_step_const_id: InstId = .none;
    if (bound_mode == .iv_ult_limit) {
        iv_id = bound_lhs;
    } else {
        const bl = func.instConst(bound_lhs);
        if (bl.block != header or bl.op != .add or bl.ty != ptr_int_ty) return null;
        hdr_add_id = bound_lhs;
        if (isConstVal(func, bl.data.bin.b, k_count)) {
            iv_id = bl.data.bin.a;
            if (func.instConst(bl.data.bin.b).block == header) hdr_step_const_id = bl.data.bin.b;
        } else if (isConstVal(func, bl.data.bin.a, k_count)) {
            iv_id = bl.data.bin.b;
            if (func.instConst(bl.data.bin.a).block == header) hdr_step_const_id = bl.data.bin.a;
        } else {
            return null;
        }
    }
    if (func.instConst(iv_id).ty != ptr_int_ty) return null;

    var iv_param_idx: ?u32 = null;
    for (hdr_blk.params.items, 0..) |pid, pi| {
        if (pid == iv_id) {
            iv_param_idx = @intCast(pi);
            break;
        }
    }
    const iv_pidx = iv_param_idx orelse return null;

    var limit_in_header_const: ?u64 = null;
    const limit_inst = func.instConst(limit_id);
    if (limit_inst.block == body) return null;
    if (limit_inst.block == header) {
        if (limit_inst.op != .iconst) return null;
        limit_in_header_const = limit_inst.data.imm64;
    } else {
        if (!cfg.dominates(limit_inst.block, header)) return null;
    }

    // Header must contain ONLY `cond`, optional `hdr_add_id`, optional header constants, and `hdr_term`.
    for (hdr_blk.insts.items) |hi| {
        if (hi == hdr_term_id or hi == cond_id) continue;
        if (hdr_add_id != .none and hi == hdr_add_id) continue;
        if (hdr_step_const_id != .none and hi == hdr_step_const_id) continue;
        if (limit_in_header_const != null and hi == limit_id) continue;
        return null;
    }

    // Verify `iv_next == iv + K` (either `hdr_add_id` from header or `add(iv, K)` in body).
    const iv_next_id = back_args[iv_pidx];
    if (iv_next_id != hdr_add_id) {
        const iv_next = func.instConst(iv_next_id);
        if (iv_next.block != body or iv_next.op != .add or iv_next.ty != ptr_int_ty) return null;
        const is_inc_k = (iv_next.data.bin.a == iv_id and isConstVal(func, iv_next.data.bin.b, k_count)) or
            (iv_next.data.bin.b == iv_id and isConstVal(func, iv_next.data.bin.a, k_count));
        if (!is_inc_k) return null;
    }

    // `SlpExtChecker` skips operands inside `header` itself, so explicitly verify the exit
    // edge arguments of `br_if`: `vectorizeSlpLoop` remaps header `.block_param`s to `unpacked`,
    // whereas any non-param instruction defined in `header` (or `body`) would reference a dead
    // block once emitted into `unpack_bb`.
    const hdr_br = func.getBrIf(func.instConst(hdr_term_id).data.br_if.payload);
    const hdr_exit_args = func.extraInsts(if (body_on_then) hdr_br.else_args else hdr_br.then_args);
    for (hdr_exit_args) |ea| {
        if (ea == .none) continue;
        const e_inst = func.instConst(ea);
        if (e_inst.block == body or (e_inst.block == header and e_inst.op != .block_param)) {
            return null;
        }
    }

    // Check external uses: no body inst or non-param header inst may be used outside the loop;
    // header params may be used outside the loop ONLY if `exit_bb` has `header` as its sole pred.
    const exit_unique_pred = cfg.preds(exit_bb).len == 1 and cfg.preds(exit_bb)[0] == header;
    {
        const SlpExtChecker = struct {
            func: *const Func,
            header: BlockId,
            body: BlockId,
            allow_hdr_param_ext: bool,
            cur_blk: BlockId = .none,
            bad: bool = false,

            fn check(self: *@This(), used: InstId) error{}!void {
                if (self.bad or used == .none) return;
                const uinst = self.func.instConst(used);
                if (uinst.block == self.body and self.cur_blk != self.body) {
                    self.bad = true;
                }
                if (uinst.block == self.header and self.cur_blk != self.header and self.cur_blk != self.body) {
                    if (uinst.op != .block_param or !self.allow_hdr_param_ext) {
                        self.bad = true;
                    }
                }
            }
        };
        var chk: SlpExtChecker = .{
            .func = func,
            .header = header,
            .body = body,
            .allow_hdr_param_ext = exit_unique_pred,
        };
        for (func.blocks.items, 0..) |*blk, bi| {
            chk.cur_blk = BlockId.fromIndex(@intCast(bi));
            for (blk.insts.items) |iid| {
                func.forEachOperand(func.instConst(iid), &chk, error{}, SlpExtChecker.check) catch unreachable;
                if (chk.bad) return null;
            }
        }
    }

    // Collect the K accumulators and verify they share one vectorizable element type & update op.
    var raw_lanes: [MAX_SLP_LANES]SlpLaneInfo = undefined;
    var raw_anchor_offs: [MAX_SLP_LANES]i32 = undefined;
    var raw_anchor_base: InstId = .none;
    var raw_anchor_eb: u32 = 0;
    var elem_ty: ScalarType = .void;
    var acc_op: Opcode = .undef;
    var raw_count: usize = 0;

    for (hdr_blk.params.items, 0..) |pid, pi| {
        if (pi == iv_pidx) continue;
        const p_ty = func.instConst(pid).ty;
        const ve = scalarToVecElem(p_ty) orelse return null;
        if (elem_ty == .void) {
            elem_ty = p_ty;
        } else if (elem_ty != p_ty) {
            return null;
        }

        const upd_id = back_args[pi];
        const upd = func.instConst(upd_id);
        if (upd.block != body or upd.ty != p_ty) return null;
        if (scalarBinToVecBin(upd.op, p_ty, vec_cfg) == null) return null;
        if (acc_op == .undef) {
            acc_op = upd.op;
        } else if (acc_op != upd.op) {
            return null;
        }

        const is_comm = upd.op != .sub and upd.op != .fsub;
        const rhs_expr: InstId = if (upd.data.bin.a == pid and upd.data.bin.b != pid)
            upd.data.bin.b
        else if (is_comm and upd.data.bin.b == pid and upd.data.bin.a != pid)
            upd.data.bin.a
        else
            return null;

        // `pid` must ONLY be used inside `body` by `upd_id`.
        const PCheck = struct {
            target: InstId,
            allowed: InstId,
            cur: InstId = .none,
            bad: bool = false,
            fn check(self: *@This(), used: InstId) error{}!void {
                if (used == self.target and self.cur != self.allowed) self.bad = true;
            }
        };
        var pc: PCheck = .{ .target = pid, .allowed = upd_id };
        for (body_blk.insts.items) |bi| {
            pc.cur = bi;
            func.forEachOperand(func.instConst(bi), &pc, error{}, PCheck.check) catch unreachable;
            if (pc.bad) return null;
        }

        const anchor = findFirstLoadAddr(func, cfg, header, body, iv_id, p_ty, rhs_expr, vec_cfg, 0) orelse return null;
        if (raw_anchor_base == .none) {
            raw_anchor_base = anchor.base;
            raw_anchor_eb = anchor.elem_bytes;
        } else if (anchor.base != raw_anchor_base or anchor.elem_bytes != raw_anchor_eb) {
            return null;
        }
        _ = ve;
        raw_lanes[raw_count] = .{ .param_idx = @intCast(pi), .param_id = pid, .update_id = upd_id, .rhs_expr = rhs_expr };
        raw_anchor_offs[raw_count] = anchor.const_off;
        raw_count += 1;
    }

    if (raw_count != k_count) return null;
    const vec_elem = scalarToVecElem(elem_ty) orelse return null;
    const eb = vec_elem.byteSize();
    const slp_vec_bytes: u32 = if (vec_cfg.vec_bytes == 64 and k_count >= 64 / eb) 64 else @min(vec_cfg.vec_bytes, 32);
    const lanes: u32 = slp_vec_bytes / eb;
    if (lanes < 2 or k_count < lanes or (k_count % lanes) != 0) return null;
    if (k_count / lanes > 4) return null;
    // On targets without SSE4.1/AVX, `vinsert` is only available for `f64`.
    if (vec_elem != .f64 and vec_cfg.vec_bytes == 16 and !vec_cfg.has_load_ext) return null;

    // Sort the K accumulators into contiguous lane order `0..K-1` based on their anchor offsets.
    var min_off: i32 = raw_anchor_offs[0];
    for (raw_anchor_offs[1..raw_count]) |o| {
        if (o < min_off) min_off = o;
    }
    var matched: MatchedLoop = .{
        .header = header,
        .body = body,
        .exit_bb = exit_bb,
        .exit_unique_pred = exit_unique_pred,
        .iv_param_idx = iv_pidx,
        .iv_id = iv_id,
        .limit_id = limit_id,
        .limit_in_header_const = limit_in_header_const,
        .elem_ty = elem_ty,
        .vec_elem = vec_elem,
        .elem_bytes = eb,
        .elem_shift = elemShift(eb),
        .kind = .slp_accum,
        .slp_count = @intCast(k_count),
        .slp_op = acc_op,
        .slp_vec_bin_op = scalarBinToVecBin(acc_op, elem_ty, vec_cfg).?,
        .slp_bound_mode = bound_mode,
        .slp_body_on_then = body_on_then,
    };

    var filled: [MAX_SLP_LANES]bool = @splat(false);
    for (0..raw_count) |ri| {
        const delta: i64 = @as(i64, raw_anchor_offs[ri]) - @as(i64, min_off);
        if (delta < 0 or @mod(delta, @as(i64, raw_anchor_eb)) != 0) return null;
        const lane_u64: u64 = @intCast(@divExact(delta, @as(i64, raw_anchor_eb)));
        if (lane_u64 >= k_count) return null;
        const lane_idx: usize = @intCast(lane_u64);
        if (filled[lane_idx]) return null;
        filled[lane_idx] = true;
        matched.slp_lanes[lane_idx] = raw_lanes[ri];
    }

    // Validate lane 0 expression (allowing shifted constant offsets) and verify lanes `1..K-1`
    // are exact contiguous isomorphic copies of lane 0!
    if (!validateVecExpr(func, cfg, &matched, matched.slp_lanes[0].rhs_expr, vec_cfg, 0, true)) return null;
    for (1..k_count) |lk| {
        if (!matchIsomorphicSlpExpr(func, cfg, &matched, matched.slp_lanes[0].rhs_expr, matched.slp_lanes[lk].rhs_expr, @intCast(lk), vec_cfg, 0)) {
            return null;
        }
    }
    if (matched.num_load_bases == 0) return null;
    if (matched.num_visited_loads != body_load_count) return null;

    return matched;
}

fn matchInnerLoop(
    func: *const Func,
    cfg: *const Cfg,
    lid: LoopId,
    vec_cfg: VecConfig,
) Allocator.Error!?MatchedLoop {
    const lp = cfg.loops[lid.index()];
    const lblocks = cfg.loopBlocks(lid);
    if (lblocks.len != 2) return null;

    const header = lp.header;
    if (header.index() == 0) return null;
    const body = if (lblocks[0] == header) lblocks[1] else lblocks[0];

    // Header must have >= 1 outside predecessor; body must have ONLY header as pred.
    const hdr_preds = cfg.preds(header);
    var outside_pred_count: usize = 0;
    var saw_backedge = false;
    for (hdr_preds) |p| {
        if (p == body) {
            saw_backedge = true;
        } else {
            outside_pred_count += 1;
        }
    }
    if (!saw_backedge or outside_pred_count == 0) return null;

    const body_preds = cfg.preds(body);
    if (body_preds.len != 1 or body_preds[0] != header) return null;

    const hdr_blk = func.blockConst(header);
    const body_blk = func.blockConst(body);
    if (body_blk.params.items.len != 0) return null;
    if (hdr_blk.params.items.len == 0 or hdr_blk.params.items.len > 1 + MAX_SLP_LANES) return null;

    // Body terminator must be `jmp header(back_args...)`.
    const body_term_id = body_blk.terminator() orelse return null;
    const body_term = func.instConst(body_term_id);
    if (body_term.op != .jmp or body_term.data.jmp.target != header) return null;
    const back_args = func.extraInsts(body_term.data.jmp.args);
    if (back_args.len != hdr_blk.params.items.len) return null;

    // Header terminator must be `br_if cond, body()/exit(...)`.
    const hdr_term_id = hdr_blk.terminator() orelse return null;
    const hdr_term = func.instConst(hdr_term_id);
    if (hdr_term.op != .br_if) return null;
    const br = func.getBrIf(hdr_term.data.br_if.payload);
    const body_on_then: bool = if (br.then_bb == body and br.then_args.len == 0 and br.else_bb != body and br.else_bb != header)
        true
    else if (br.else_bb == body and br.else_args.len == 0 and br.then_bb != body and br.then_bb != header)
        false
    else
        return null;
    const exit_bb = if (body_on_then) br.else_bb else br.then_bb;

    const cond_id = hdr_term.data.br_if.cond;
    const cond_inst = func.instConst(cond_id);
    if (cond_inst.op != .icmp or cond_inst.block != header) return null;

    // Scan `body` for disallowed side-effects, loads, stores.
    var raw_store_ids: [MAX_STORES]InstId = undefined;
    var num_raw_stores: usize = 0;
    var first_store_pos: ?usize = null;
    var last_data_load_pos: ?usize = null;
    var body_load_count: usize = 0;
    for (body_blk.insts.items, 0..) |iid, pos| {
        const inst = func.instConst(iid);
        switch (inst.op) {
            .jmp => {},
            .load => {
                if (inst.data.load.flags.is_volatile or inst.data.load.flags.is_atomic) return null;
                // Loop-invariant `.ptr` table loads (e.g. `out[1]` loaded after `store [out[0]+i]`)
                // are hoisted before the vector loop behind strict store-vs-table disjointness checks,
                // so only non-table data loads must precede `first_store_pos`.
                if (!isCandidateHoistedPtrLoad(func, cfg, header, body, iid)) {
                    last_data_load_pos = pos;
                }
                body_load_count += 1;
            },
            .store => {
                if (inst.data.store.flags.is_volatile or inst.data.store.flags.is_atomic) return null;
                if (num_raw_stores >= MAX_STORES) return null;
                if (first_store_pos == null) first_store_pos = pos;
                raw_store_ids[num_raw_stores] = iid;
                num_raw_stores += 1;
            },
            .call, .call_indirect, .call_ret2, .memcpy, .memmove, .memset, .div_u, .div_s, .rem_u, .rem_s, .trap, .unreach, .br_if, .br_table, .ret => return null,
            else => {
                if (inst.op.hasSideEffects()) return null;
            },
        }
    }

    // Try SLP lane-parallel multi-accumulator matching first when there is no store
    // and >= 2 accumulators (handles K-way unrolled FP & integer dot/sum loops).
    if (num_raw_stores == 0 and hdr_blk.params.items.len >= 3) {
        if (matchSlpLoop(func, cfg, header, body, exit_bb, body_on_then, hdr_term_id, cond_id, body_load_count, vec_cfg)) |slp_m| {
            return slp_m;
        }
    }

    if (hdr_blk.params.items.len > MAX_HDR_PARAMS) return null;

    // Identify `(iv, limit, iv_kind)` from unsigned `<`, signed `<`, or countdown `!= 0`.
    var iv_id: InstId = .none;
    var limit_id: InstId = .none;
    var iv_kind: IvKind = .unsigned_lt;
    if (body_on_then) {
        switch (cond_inst.data.icmp.cond) {
            .ult => {
                iv_id = cond_inst.data.icmp.a;
                limit_id = cond_inst.data.icmp.b;
                iv_kind = .unsigned_lt;
            },
            .ugt => {
                iv_id = cond_inst.data.icmp.b;
                limit_id = cond_inst.data.icmp.a;
                iv_kind = .unsigned_lt;
            },
            .slt => {
                iv_id = cond_inst.data.icmp.a;
                limit_id = cond_inst.data.icmp.b;
                iv_kind = .signed_lt;
            },
            .sgt => {
                iv_id = cond_inst.data.icmp.b;
                limit_id = cond_inst.data.icmp.a;
                iv_kind = .signed_lt;
            },
            .ne => {
                if (isConstVal(func, cond_inst.data.icmp.b, 0)) {
                    iv_id = cond_inst.data.icmp.a;
                    limit_id = cond_inst.data.icmp.b;
                    iv_kind = .countdown_ne_zero;
                } else if (isConstVal(func, cond_inst.data.icmp.a, 0)) {
                    iv_id = cond_inst.data.icmp.b;
                    limit_id = cond_inst.data.icmp.a;
                    iv_kind = .countdown_ne_zero;
                } else return null;
            },
            else => return null,
        }
    } else {
        switch (cond_inst.data.icmp.cond) {
            .uge => {
                iv_id = cond_inst.data.icmp.a;
                limit_id = cond_inst.data.icmp.b;
                iv_kind = .unsigned_lt;
            },
            .ule => {
                iv_id = cond_inst.data.icmp.b;
                limit_id = cond_inst.data.icmp.a;
                iv_kind = .unsigned_lt;
            },
            .sge => {
                iv_id = cond_inst.data.icmp.a;
                limit_id = cond_inst.data.icmp.b;
                iv_kind = .signed_lt;
            },
            .sle => {
                iv_id = cond_inst.data.icmp.b;
                limit_id = cond_inst.data.icmp.a;
                iv_kind = .signed_lt;
            },
            .eq => {
                if (isConstVal(func, cond_inst.data.icmp.b, 0)) {
                    iv_id = cond_inst.data.icmp.a;
                    limit_id = cond_inst.data.icmp.b;
                    iv_kind = .countdown_ne_zero;
                } else if (isConstVal(func, cond_inst.data.icmp.a, 0)) {
                    iv_id = cond_inst.data.icmp.b;
                    limit_id = cond_inst.data.icmp.a;
                    iv_kind = .countdown_ne_zero;
                } else return null;
            },
            else => return null,
        }
    }

    const ptr_int_ty = func.target.ptrIntType();
    const iv_ty = func.instConst(iv_id).ty;
    if (iv_ty != ptr_int_ty and iv_ty != .i32) return null;

    var iv_param_idx: ?u32 = null;
    for (hdr_blk.params.items, 0..) |pid, pi| {
        if (pid == iv_id) {
            iv_param_idx = @intCast(pi);
            break;
        }
    }
    const iv_pidx = iv_param_idx orelse return null;

    // `limit` must either be defined outside `L` (dominating `header`) or be an `iconst` in `header`.
    var limit_in_header_const: ?u64 = null;
    const limit_inst = func.instConst(limit_id);
    if (limit_inst.block == body) return null;
    if (limit_inst.block == header) {
        if (limit_inst.op != .iconst) return null;
        limit_in_header_const = limit_inst.data.imm64;
    } else {
        if (!cfg.dominates(limit_inst.block, header)) return null;
    }

    // Verify `iv_next`:
    //   - `unsigned_lt` / `signed_lt`: `add(iv, 1)` in `body`.
    //   - `countdown_ne_zero`: `sub(iv, 1)` or `add(iv, -1)` in `body` OR `header` (C `while (len-- != 0)`).
    const iv_next_id = back_args[iv_pidx];
    const iv_next_inst = func.instConst(iv_next_id);
    if (iv_next_inst.ty != iv_ty) return null;
    var hdr_iv_step_id: InstId = .none;
    var hdr_step_const_id: InstId = .none;
    if (iv_kind == .countdown_ne_zero) {
        if (iv_next_inst.block != body and iv_next_inst.block != header) return null;
        const all_ones = eval.maskBits(@bitCast(@as(i64, -1)), iv_ty.bitSize(func.target));
        const step_const_id: InstId = if (iv_next_inst.op == .sub and iv_next_inst.data.bin.a == iv_id and isConstVal(func, iv_next_inst.data.bin.b, 1))
            iv_next_inst.data.bin.b
        else if (iv_next_inst.op == .add and iv_next_inst.data.bin.a == iv_id and isConstVal(func, iv_next_inst.data.bin.b, all_ones))
            iv_next_inst.data.bin.b
        else if (iv_next_inst.op == .add and iv_next_inst.data.bin.b == iv_id and isConstVal(func, iv_next_inst.data.bin.a, all_ones))
            iv_next_inst.data.bin.a
        else
            return null;
        if (iv_next_inst.block == header) {
            hdr_iv_step_id = iv_next_id;
            if (func.instConst(step_const_id).block == header) hdr_step_const_id = step_const_id;
        }
    } else {
        if (iv_next_inst.block != body or iv_next_inst.op != .add) return null;
        const is_inc1 = (iv_next_inst.data.bin.a == iv_id and isConstVal(func, iv_next_inst.data.bin.b, 1)) or
            (iv_next_inst.data.bin.b == iv_id and isConstVal(func, iv_next_inst.data.bin.a, 1));
        if (!is_inc1) return null;
    }

    // Header must contain ONLY `cond`, optional `limit` iconst, optional countdown step (+ its const), and `hdr_term`.
    for (hdr_blk.insts.items) |hi| {
        if (hi == hdr_term_id or hi == cond_id) continue;
        if (limit_in_header_const != null and hi == limit_id) continue;
        if (hdr_iv_step_id != .none and hi == hdr_iv_step_id) continue;
        if (hdr_step_const_id != .none and hi == hdr_step_const_id) continue;
        return null;
    }

    // Verify NO instruction in `body` (or non-param instruction in `header`) is used outside `body`/`header`!
    // For C `while (len-- != 0)` where `hdr_iv_step_id` lives in `header`, permit its use ONLY
    // in `body`'s backedge terminator `jmp` (and nowhere else in `body` or outside the loop).
    {
        const ExtUseChecker = struct {
            func: *const Func,
            header: BlockId,
            body: BlockId,
            body_term_id: InstId,
            hdr_iv_step_id: InstId,
            cur_blk: BlockId = .none,
            cur_inst: InstId = .none,
            bad: bool = false,

            fn check(self: *@This(), used: InstId) error{}!void {
                if (self.bad or used == .none) return;
                const uinst = self.func.instConst(used);
                if (uinst.block == self.body and self.cur_blk != self.body) {
                    self.bad = true;
                }
                if (uinst.block == self.header and uinst.op != .block_param and self.cur_blk != self.header) {
                    if (used == self.hdr_iv_step_id and self.cur_blk == self.body and self.cur_inst == self.body_term_id) {
                        return;
                    }
                    self.bad = true;
                }
            }
        };
        var chk: ExtUseChecker = .{
            .func = func,
            .header = header,
            .body = body,
            .body_term_id = body_term_id,
            .hdr_iv_step_id = hdr_iv_step_id,
        };
        for (func.blocks.items, 0..) |*blk, bi| {
            chk.cur_blk = BlockId.fromIndex(@intCast(bi));
            for (blk.insts.items) |iid| {
                chk.cur_inst = iid;
                func.forEachOperand(func.instConst(iid), &chk, error{}, ExtUseChecker.check) catch unreachable;
                if (chk.bad) return null;
            }
        }
    }

    // If there are stores, every data load must strictly precede the first store (load-before-store
    // evaluation order guarantees intra-iteration read-after-write safety across vector lanes).
    if (first_store_pos) |fsp| {
        if (last_data_load_pos) |lp_pos| {
            if (lp_pos > fsp) return null;
        }
    }

    var matched: MatchedLoop = .{
        .header = header,
        .body = body,
        .exit_bb = exit_bb,
        .iv_param_idx = iv_pidx,
        .iv_id = iv_id,
        .iv_kind = iv_kind,
        .iv_ty = iv_ty,
        .hdr_iv_step_id = hdr_iv_step_id,
        .limit_id = limit_id,
        .limit_in_header_const = limit_in_header_const,
        .elem_ty = .void,
        .vec_elem = .i64,
        .elem_bytes = 0,
        .elem_shift = 0,
        .kind = if (num_raw_stores > 0) .store_map else .reduction,
    };

    // Collect any unit-stride pointer IVs (`p_next = ptr_add(p, +/-stride)` where `|stride|` in `{1,2,4,8}`).
    for (hdr_blk.params.items, 0..) |pid, pi| {
        if (pi == iv_pidx) continue;
        if (func.instConst(pid).ty != .ptr) continue;
        if (matched.num_ptr_ivs >= MAX_PTR_IVS) return null;
        const p_next_id = back_args[pi];
        const p_next = func.instConst(p_next_id);
        if (p_next.block != body or p_next.op != .ptr_add or p_next.data.bin.a != pid) return null;
        const stride_raw = getConstInt(func, p_next.data.bin.b) orelse return null;
        const stride_s: i64 = if (ptr_int_ty == .i64)
            @bitCast(stride_raw)
        else
            @as(i32, @bitCast(@as(u32, @truncate(stride_raw))));
        const abs_s: u64 = @abs(stride_s);
        const valid_stride = (abs_s == 1 or abs_s == 2 or abs_s == 4 or abs_s == 8) or
            (stride_s == 16 and vec_cfg.has_vinterleave);
        if (!valid_stride) return null;
        if (stride_s < 0 and !vec_cfg.has_vrev) return null;
        matched.ptr_ivs[matched.num_ptr_ivs] = .{
            .param_idx = @intCast(pi),
            .param_id = pid,
            .next_id = p_next_id,
            .stride_bytes = @intCast(stride_s),
        };
        matched.num_ptr_ivs += 1;
    }

    if (num_raw_stores > 0) {
        // Collect auxiliary `+1`/`-1` integer IVs (e.g. `j--` in `vector_fmul_window_c`).
        for (hdr_blk.params.items, 0..) |pid, pi| {
            if (pi == iv_pidx) continue;
            const p_ty = func.instConst(pid).ty;
            if (p_ty == .ptr) continue;
            if (p_ty != .i32 and p_ty != ptr_int_ty) return null;
            if (matched.num_aux_int_ivs >= MAX_AUX_INT_IVS) return null;
            const a_next_id = back_args[pi];
            const a_next = func.instConst(a_next_id);
            if (a_next.block != body or a_next.ty != p_ty) return null;
            const all_ones = eval.maskBits(@bitCast(@as(i64, -1)), p_ty.bitSize(func.target));
            const step: i8 = if (a_next.op == .add and
                ((a_next.data.bin.a == pid and isConstVal(func, a_next.data.bin.b, 1)) or
                    (a_next.data.bin.b == pid and isConstVal(func, a_next.data.bin.a, 1))))
                1
            else if (vec_cfg.has_vrev and ((a_next.op == .sub and a_next.data.bin.a == pid and isConstVal(func, a_next.data.bin.b, 1)) or
                (a_next.op == .add and ((a_next.data.bin.a == pid and isConstVal(func, a_next.data.bin.b, all_ones)) or
                    (a_next.data.bin.b == pid and isConstVal(func, a_next.data.bin.a, all_ones))))))
                -1
            else
                return null;
            matched.aux_int_ivs[matched.num_aux_int_ivs] = .{
                .param_idx = @intCast(pi),
                .param_id = pid,
                .next_id = a_next_id,
                .ty = p_ty,
                .step = step,
            };
            matched.num_aux_int_ivs += 1;
        }

        // Pure elementwise map/store loop: all header params besides `iv` must be unit-stride
        // pointer IVs or auxiliary `+1`/`-1` integer IVs.
        if (hdr_blk.params.items.len != 1 + matched.num_ptr_ivs + matched.num_aux_int_ivs) return null;

        // Attempt 1: direct store-width vectorization (maximizes SIMD lane count for narrow
        // `i8`/`i16` loops including C integer-promoted wrap-preserving trees).
        // Attempt 2 (when `has_store_trunc && has_sat_arith`): `i32 -> i8` clamped add/sub
        // narrowed to `v8i16` saturating arithmetic (`SQADD`/`SQSUB` + `SQXTUN`/`SQXTN`, 2x lanes).
        // Attempt 3 (when `has_store_trunc`): general widened-compute + narrowing-store (`.vstore_trunc`).
        const AttemptKind = enum { direct, sat_i16, widened };
        const attempt_kinds = [_]AttemptKind{ .direct, .sat_i16, .widened };
        for (attempt_kinds) |akind| {
            if (akind == .sat_i16 and (!vec_cfg.has_store_trunc or !vec_cfg.has_sat_arith)) continue;
            if (akind == .widened and !vec_cfg.has_store_trunc) continue;
            const widened_mode = (akind == .widened);
            const sat_i16_mode = (akind == .sat_i16);
            var cand = matched;
            cand.num_stores = 0;
            cand.num_load_bases = 0;
            cand.num_visited_loads = 0;
            cand.num_hoisted_ptr_loads = 0;
            cand.num_rev_sub_guards = 0;
            cand.needs_nonneg_iv = false;
            cand.needs_not_i32_min = false;
            for (cand.aux_int_ivs[0..cand.num_aux_int_ivs]) |*aux| {
                aux.used_sext = false;
                aux.used_zext = false;
            }

            var elem_ty: ScalarType = .void;
            var vec_elem: VecElem = .i64;
            var eb: u32 = 0;
            var saw_trunc_store = false;
            var stores_ok = true;

            const S2Cand = struct {
                st_id: InstId,
                val_id: InstId,
                store_elem: VecElem,
                addr: UnitStrideAddr,
            };
            var s2_cands: [MAX_STORES]S2Cand = undefined;
            var num_s2: usize = 0;

            for (raw_store_ids[0..num_raw_stores]) |st_id| {
                const st_inst = func.instConst(st_id);
                const raw_val_id = st_inst.data.store.val;
                const st_ty = func.instConst(raw_val_id).ty;
                const st_ve = scalarToVecElem(st_ty) orelse {
                    stores_ok = false;
                    break;
                };
                const st_eb = st_ve.byteSize();

                var compute_val_id = raw_val_id;
                var compute_ty = st_ty;
                var sat_narrow: ?SatNarrowI16 = null;
                if (sat_i16_mode) {
                    const rv = func.instConst(raw_val_id);
                    if (st_ve == .i8 and rv.op == .trunc and rv.block == body) {
                        const inner_id = rv.data.un.a;
                        if (matchI32SatNarrowClamp(func, body, inner_id, vec_cfg)) |sn| {
                            compute_val_id = inner_id;
                            compute_ty = .i16;
                            sat_narrow = sn;
                            saw_trunc_store = true;
                        } else {
                            stores_ok = false;
                            break;
                        }
                    } else {
                        stores_ok = false;
                        break;
                    }
                } else if (widened_mode) {
                    const rv = func.instConst(raw_val_id);
                    if (rv.op == .trunc and rv.block == body) {
                        const inner_id = rv.data.un.a;
                        const inner_ty = func.instConst(inner_id).ty;
                        if (scalarToVecElem(inner_ty)) |inner_ve| {
                            if (isValidStoreTruncPair(inner_ve, st_ve)) {
                                compute_val_id = inner_id;
                                compute_ty = inner_ty;
                                saw_trunc_store = true;
                            }
                        }
                    }
                }

                if (elem_ty == .void) {
                    elem_ty = compute_ty;
                    vec_elem = scalarToVecElem(elem_ty) orelse {
                        stores_ok = false;
                        break;
                    };
                    eb = vec_elem.byteSize();
                    if (vec_cfg.vec_bytes / eb < 2) {
                        stores_ok = false;
                        break;
                    }
                } else if (compute_ty != elem_ty) {
                    stores_ok = false;
                    break;
                }

                if (matchStridedAddrEx(
                    func,
                    cfg,
                    header,
                    body,
                    iv_id,
                    iv_kind,
                    iv_ty,
                    cand.ptr_ivs[0..cand.num_ptr_ivs],
                    cand.aux_int_ivs[0..cand.num_aux_int_ivs],
                    &cand,
                    st_eb,
                    st_inst.data.store.ptr,
                    st_inst.data.store.off,
                    false,
                    vec_cfg.has_vrev,
                )) |dst_match| {
                    if (!applyAddrMatchGuards(&cand, dst_match)) {
                        stores_ok = false;
                        break;
                    }
                    // Reject duplicate stores targeting the exact same static address.
                    for (cand.stores[0..cand.num_stores]) |prev| {
                        if (UnitStrideAddr.identical(prev.addr, dst_match.addr)) {
                            stores_ok = false;
                            break;
                        }
                    }
                    if (!stores_ok) break;
                    cand.stores[cand.num_stores] = .{
                        .store_id = st_id,
                        .val_id = compute_val_id,
                        .store_elem = st_ve,
                        .addr = dst_match.addr,
                        .sat_narrow = sat_narrow,
                    };
                    cand.num_stores += 1;
                } else if (vec_cfg.has_vinterleave and sat_narrow == null) {
                    const s2_match = matchStride2StoreAddr(
                        func,
                        cfg,
                        header,
                        body,
                        iv_id,
                        iv_kind,
                        iv_ty,
                        cand.ptr_ivs[0..cand.num_ptr_ivs],
                        cand.aux_int_ivs[0..cand.num_aux_int_ivs],
                        &cand,
                        st_eb,
                        st_inst.data.store.ptr,
                        st_inst.data.store.off,
                    ) orelse {
                        stores_ok = false;
                        break;
                    };
                    if (!applyAddrMatchGuards(&cand, s2_match)) {
                        stores_ok = false;
                        break;
                    }
                    s2_cands[num_s2] = .{
                        .st_id = st_id,
                        .val_id = compute_val_id,
                        .store_elem = st_ve,
                        .addr = s2_match.addr,
                    };
                    num_s2 += 1;
                } else {
                    stores_ok = false;
                    break;
                }
            }
            // Pair stride-2 store candidates into contiguous `(even, odd)` interleaved store pairs
            // whose byte offsets differ by exact `+store_elem.byteSize()`.
            if (stores_ok and num_s2 > 0) {
                if ((num_s2 & 1) != 0) {
                    stores_ok = false;
                } else {
                    var paired: [MAX_STORES]bool = @splat(false);
                    for (0..num_s2) |i| {
                        if (paired[i]) continue;
                        const ca = s2_cands[i];
                        const eb_i32: i32 = @intCast(ca.addr.elem_bytes);
                        var found_partner: ?usize = null;
                        var a_is_even = true;
                        for (i + 1..num_s2) |j| {
                            if (paired[j]) continue;
                            const cb = s2_cands[j];
                            if (ca.addr.base != cb.addr.base or
                                ca.addr.kind != cb.addr.kind or
                                ca.addr.iv_idx != cb.addr.iv_idx or
                                ca.addr.elem_bytes != cb.addr.elem_bytes or
                                ca.addr.hoisted_ptr_idx != cb.addr.hoisted_ptr_idx or
                                ca.addr.index_is_zext != cb.addr.index_is_zext or
                                ca.store_elem != cb.store_elem)
                                continue;
                            const diff = @as(i64, cb.addr.const_off) - @as(i64, ca.addr.const_off);
                            if (diff == eb_i32 or diff == -eb_i32) {
                                if (found_partner != null) {
                                    stores_ok = false;
                                    break;
                                }
                                found_partner = j;
                                a_is_even = (diff == eb_i32);
                            }
                        }
                        if (!stores_ok) break;
                        const partner_idx = found_partner orelse {
                            stores_ok = false;
                            break;
                        };
                        paired[i] = true;
                        paired[partner_idx] = true;
                        const even_c = if (a_is_even) ca else s2_cands[partner_idx];
                        const odd_c = if (a_is_even) s2_cands[partner_idx] else ca;
                        for (cand.stores[0..cand.num_stores]) |prev| {
                            if (UnitStrideAddr.identical(prev.addr, even_c.addr)) {
                                stores_ok = false;
                                break;
                            }
                        }
                        if (!stores_ok or cand.num_stores >= MAX_STORES) {
                            stores_ok = false;
                            break;
                        }
                        cand.stores[cand.num_stores] = .{
                            .store_id = even_c.st_id,
                            .val_id = even_c.val_id,
                            .odd_val_id = odd_c.val_id,
                            .store_elem = even_c.store_elem,
                            .addr = even_c.addr,
                        };
                        cand.num_stores += 1;
                    }
                }
            }
            if (!stores_ok) continue;
            if ((widened_mode or sat_i16_mode) and !saw_trunc_store) continue;

            cand.elem_ty = elem_ty;
            cand.vec_elem = vec_elem;
            cand.elem_bytes = eb;
            cand.elem_shift = elemShift(eb);

            var exprs_ok = true;
            for (cand.stores[0..cand.num_stores]) |st| {
                if (st.sat_narrow) |sn| {
                    if (!validateSatI16Operand(func, cfg, &cand, sn.a, vec_cfg) or
                        !validateSatI16Operand(func, cfg, &cand, sn.b, vec_cfg))
                    {
                        exprs_ok = false;
                        break;
                    }
                    continue;
                }
                const trunc_bits = storeImplicitTruncBits(&cand, st);
                const val_ids = [2]InstId{ st.val_id, st.odd_val_id };
                for (val_ids) |vid| {
                    if (vid == .none) continue;
                    if (trunc_bits != 0) {
                        if (matchBitmaskClamp(func, vid, trunc_bits, vec_cfg)) |cm| {
                            if (!validateVecExpr(func, cfg, &cand, cm.x, vec_cfg, 1, false)) {
                                exprs_ok = false;
                                break;
                            }
                            continue;
                        }
                    }
                    if (!validateVecExpr(func, cfg, &cand, vid, vec_cfg, 0, false)) {
                        exprs_ok = false;
                        break;
                    }
                }
                if (!exprs_ok) break;
            }
            if (!exprs_ok) continue;
            // Every `.load` in `body` must be consumed either as a strided data load or as a
            // hoisted pointer-table base load (never drop a dead potentially faulting load).
            if (cand.num_visited_loads + cand.num_hoisted_ptr_loads != body_load_count) continue;
            return cand;
        }
        return null;
    }

    // Pure reduction loop: must have 1..MAX_REDUCTIONS integer accumulators (plus optional pointer IVs).
    const num_reds = hdr_blk.params.items.len - 1 - matched.num_ptr_ivs;
    if (num_reds == 0 or num_reds > MAX_REDUCTIONS) return null;

    var elem_ty: ScalarType = .void;
    for (hdr_blk.params.items, 0..) |pid, pi| {
        if (pi == iv_pidx) continue;
        const p_ty = func.instConst(pid).ty;
        if (p_ty == .ptr) continue;
        // STRICT IEEE-754 SAFETY: never reassociate single-accumulator float reductions!
        if (!p_ty.isInt() or p_ty == .i1 or p_ty == .i128) return null;
        if (elem_ty == .void) {
            elem_ty = p_ty;
        } else if (elem_ty != p_ty) {
            return null;
        }

        const upd_id = back_args[pi];
        const upd = func.instConst(upd_id);
        if (upd.block != body or upd.ty != p_ty) return null;

        var red_bin_op: VecBinOp = undefined;
        var red_red_op: VecRedOp = undefined;
        var red_cond_id: InstId = .none;
        var rhs_expr: InstId = .none;

        if (reductionOps(upd.op)) |rops| {
            red_bin_op = rops.bin;
            red_red_op = rops.red;
            rhs_expr = if (upd.data.bin.a == pid and upd.data.bin.b != pid)
                upd.data.bin.b
            else if (upd.data.bin.b == pid and upd.data.bin.a != pid)
                upd.data.bin.a
            else
                return null;
        } else if (matchIntMinMax(func, upd_id, vec_cfg)) |mm| {
            red_bin_op = mm.bin_op;
            red_red_op = mm.red_op;
            red_cond_id = mm.cond_id;
            rhs_expr = if (mm.a == pid and mm.b != pid)
                mm.b
            else if (mm.b == pid and mm.a != pid)
                mm.a
            else
                return null;
        } else {
            return null;
        }

        // `pid` must ONLY be used inside `body` by `upd_id` (and `red_cond_id` for min/max)!
        const ParamUseCheck = struct {
            target: InstId,
            allowed_inst: InstId,
            allowed_cond: InstId,
            cur_inst: InstId = .none,
            bad: bool = false,

            fn check(self: *@This(), used: InstId) error{}!void {
                if (used == self.target and self.cur_inst != self.allowed_inst and self.cur_inst != self.allowed_cond) {
                    self.bad = true;
                }
            }
        };
        var puc: ParamUseCheck = .{ .target = pid, .allowed_inst = upd_id, .allowed_cond = red_cond_id };
        for (body_blk.insts.items) |bi| {
            puc.cur_inst = bi;
            func.forEachOperand(func.instConst(bi), &puc, error{}, ParamUseCheck.check) catch unreachable;
            if (puc.bad) return null;
        }

        matched.reductions[matched.num_reductions] = .{
            .param_idx = @intCast(pi),
            .param_id = pid,
            .update_id = upd_id,
            .cond_id = red_cond_id,
            .rhs_expr = rhs_expr,
            .op = upd.op,
            .vec_bin_op = red_bin_op,
            .vec_red_op = red_red_op,
        };
        matched.num_reductions += 1;
    }

    const vec_elem = scalarToVecElem(elem_ty) orelse return null;
    const eb = vec_elem.byteSize();
    if (vec_cfg.vec_bytes / eb < 2) return null;
    matched.elem_ty = elem_ty;
    matched.vec_elem = vec_elem;
    matched.elem_bytes = eb;
    matched.elem_shift = elemShift(eb);

    for (matched.reductions[0..matched.num_reductions]) |r| {
        if (!validateVecExpr(func, cfg, &matched, r.rhs_expr, vec_cfg, 0, false)) return null;
    }
    // Require at least one contiguous vector load in a reduction, and every `.load` in
    // `body` must be consumed by a reduction RHS (never drop a dead faulting load).
    if (matched.num_load_bases == 0) return null;
    if (matched.num_visited_loads + matched.num_hoisted_ptr_loads != body_load_count) return null;

    return matched;
}

/// Validates a C-integer-promoted expression of type `wide_ty` (`i32`/`i64`) that is
/// immediately truncated to `m.elem_ty` (`i8`/`i16`), confirming every operation produces
/// bit-exact identical low `m.elem_ty` bits when lowered directly at `m.elem_ty` vector width.
fn validateNarrowedExpr(
    func: *const Func,
    cfg: *const Cfg,
    m: *MatchedLoop,
    wide_id: InstId,
    vec_cfg: VecConfig,
    depth: u32,
    allow_const_iv_shift: bool,
) bool {
    if (depth >= MAX_EXPR_DEPTH) return false;
    const inst = func.instConst(wide_id).*;
    if (inst.ty != .i32 and inst.ty != .i64) return false;

    if (isOutsideLoop(func, wide_id, m.header, m.body)) {
        return cfg.dominates(inst.block, m.header);
    }
    if (inst.block == m.header) return false;

    const wide_bits: u64 = inst.ty.bitSize(func.target);
    const narrow_bits: u64 = m.vec_elem.bitWidth();

    switch (inst.op) {
        .iconst => return true,
        .zext, .sext => {
            const src = inst.data.un.a;
            if (func.instConst(src).ty != m.elem_ty) return false;
            return validateVecExpr(func, cfg, m, src, vec_cfg, depth + 1, allow_const_iv_shift);
        },
        .add, .sub, .mul, .bit_and, .bit_or, .bit_xor => {
            if (scalarBinToVecBin(inst.op, m.elem_ty, vec_cfg) == null) return false;
            return validateNarrowedExpr(func, cfg, m, inst.data.bin.a, vec_cfg, depth + 1, allow_const_iv_shift) and
                validateNarrowedExpr(func, cfg, m, inst.data.bin.b, vec_cfg, depth + 1, allow_const_iv_shift);
        },
        .shl => {
            if (scalarShiftToVecShift(.shl, m.elem_ty, vec_cfg) == null) return false;
            const c_raw = getConstInt(func, inst.data.bin.b) orelse return false;
            const amt = c_raw & (wide_bits - 1);
            if (amt >= narrow_bits) return false;
            return validateNarrowedExpr(func, cfg, m, inst.data.bin.a, vec_cfg, depth + 1, allow_const_iv_shift);
        },
        .shr_u, .shr_s => {
            if (matchUavgExpr(func, wide_id, m.elem_ty, vec_cfg)) |uavg| {
                return validateVecExpr(func, cfg, m, uavg.a, vec_cfg, depth + 1, allow_const_iv_shift) and
                    validateVecExpr(func, cfg, m, uavg.b, vec_cfg, depth + 1, allow_const_iv_shift);
            }
            const c_raw = getConstInt(func, inst.data.bin.b) orelse return false;
            const amt = c_raw & (wide_bits - 1);
            if (amt >= narrow_bits) return false;
            const src_ext = func.instConst(inst.data.bin.a);
            if (src_ext.block != m.body) return false;
            // Soundness:
            // - `shr_u(zext(x: i16), c)` and `shr_s(zext(x: i16), c)` both shift in 0s (because
            //   `zext` guarantees all bits >= 16 including the wide sign bit are 0) -> `shr_u(x, c)`.
            // - `shr_s(sext(x: i16), c)` shifts in `x`'s sign bit -> `shr_s(x, c)`.
            if (src_ext.op == .zext) {
                if (scalarShiftToVecShift(.shr_u, m.elem_ty, vec_cfg) == null) return false;
            } else if (src_ext.op == .sext and inst.op == .shr_s) {
                if (scalarShiftToVecShift(.shr_s, m.elem_ty, vec_cfg) == null) return false;
            } else return false;
            const orig = src_ext.data.un.a;
            if (func.instConst(orig).ty != m.elem_ty) return false;
            return validateVecExpr(func, cfg, m, orig, vec_cfg, depth + 1, allow_const_iv_shift);
        },
        else => return false,
    }
}

fn validateVecExpr(
    func: *const Func,
    cfg: *const Cfg,
    m: *MatchedLoop,
    expr_id: InstId,
    vec_cfg: VecConfig,
    depth: u32,
    allow_const_iv_shift: bool,
) bool {
    if (depth >= MAX_EXPR_DEPTH) return false;
    const inst = func.instConst(expr_id).*;
    if (inst.ty != m.elem_ty) return false;

    // Loop-invariant scalar defined outside loop -> splat!
    if (isOutsideLoop(func, expr_id, m.header, m.body)) {
        return cfg.dominates(inst.block, m.header);
    }

    // Never allow header params (IV or reduction accumulators) inside the RHS expression.
    if (inst.block == m.header) return false;

    switch (inst.op) {
        .iconst, .fconst => return true,
        .load => {
            if (inst.data.load.flags.is_volatile or inst.data.load.flags.is_atomic) return false;
            const am = matchStridedAddrEx(
                func,
                cfg,
                m.header,
                m.body,
                m.iv_id,
                m.iv_kind,
                m.iv_ty,
                m.ptr_ivs[0..m.num_ptr_ivs],
                m.aux_int_ivs[0..m.num_aux_int_ivs],
                if (allow_const_iv_shift) null else m,
                m.elem_bytes,
                inst.data.load.ptr,
                inst.data.load.off,
                allow_const_iv_shift,
                vec_cfg.has_vrev and !allow_const_iv_shift,
            ) orelse return false;
            if (!applyAddrMatchGuards(m, am)) return false;
            return recordLoad(m, expr_id, am.addr);
        },
        .zext, .sext => {
            const wres = matchWidenedLoadEx(
                func,
                cfg,
                m.header,
                m.body,
                m.iv_id,
                m.iv_kind,
                m.iv_ty,
                m.ptr_ivs[0..m.num_ptr_ivs],
                m.aux_int_ivs[0..m.num_aux_int_ivs],
                if (allow_const_iv_shift) null else m,
                m.elem_ty,
                expr_id,
                vec_cfg,
                allow_const_iv_shift,
            ) orelse return false;
            if (!applyAddrMatchGuards(m, wres.am)) return false;
            return recordLoad(m, wres.wl.load_id, wres.wl.addr);
        },
        .bit_not => {
            if (!m.elem_ty.isInt() or m.elem_ty == .i1 or m.elem_ty == .i128) return false;
            return validateVecExpr(func, cfg, m, inst.data.un.a, vec_cfg, depth + 1, allow_const_iv_shift);
        },
        .trunc => {
            // Unwrap C integer-promotion trees `trunc(wide_expr: i32/i64 -> i8/i16)`.
            if (m.elem_ty != .i8 and m.elem_ty != .i16) return false;
            return validateNarrowedExpr(func, cfg, m, inst.data.un.a, vec_cfg, depth + 1, allow_const_iv_shift);
        },
        .add, .sub, .mul, .bit_and, .bit_or, .bit_xor, .fadd, .fsub, .fmul, .fdiv => {
            if (scalarBinToVecBin(inst.op, m.elem_ty, vec_cfg) == null) return false;
            return validateVecExpr(func, cfg, m, inst.data.bin.a, vec_cfg, depth + 1, allow_const_iv_shift) and
                validateVecExpr(func, cfg, m, inst.data.bin.b, vec_cfg, depth + 1, allow_const_iv_shift);
        },
        .fsqrt, .ffloor, .fceil, .ftrunc, .fround_even, .popcnt => {
            if (scalarUnToVecUn(inst.op, m.elem_ty, vec_cfg) == null) return false;
            return validateVecExpr(func, cfg, m, inst.data.un.a, vec_cfg, depth + 1, allow_const_iv_shift);
        },
        .shl, .shr_u, .shr_s => {
            if (scalarShiftToVecShift(inst.op, m.elem_ty, vec_cfg) == null) return false;
            const b_id = inst.data.bin.b;
            const b_ok = if (getConstInt(func, b_id)) |c_raw| blk_c: {
                // Match `eval.zig` / x86_64 scalar shift masking (`63` for `i64`, `31` for narrower
                // integer types): reject constant shifts whose masked count `>= bitWidth` (matching
                // `validateNarrowedExpr`) since `vshift_imm` requires `amt < bitWidth`.
                const sh_mask: u64 = if (m.vec_elem == .i64) 63 else 31;
                const amt = c_raw & sh_mask;
                break :blk_c amt < m.vec_elem.bitWidth();
            } else if (isOutsideLoop(func, b_id, m.header, m.body))
                cfg.dominates(func.instConst(b_id).block, m.header)
            else
                false;
            if (!b_ok) return false;
            return validateVecExpr(func, cfg, m, inst.data.bin.a, vec_cfg, depth + 1, allow_const_iv_shift);
        },
        .fma => {
            if (!vec_cfg.has_fma or !m.elem_ty.isFloat()) return false;
            return validateVecExpr(func, cfg, m, inst.data.fma.a, vec_cfg, depth + 1, allow_const_iv_shift) and
                validateVecExpr(func, cfg, m, inst.data.fma.b, vec_cfg, depth + 1, allow_const_iv_shift) and
                validateVecExpr(func, cfg, m, inst.data.fma.c, vec_cfg, depth + 1, allow_const_iv_shift);
        },
        .select => {
            if (matchIntAbs(func, expr_id, vec_cfg)) |x_id| {
                return validateVecExpr(func, cfg, m, x_id, vec_cfg, depth + 1, allow_const_iv_shift);
            }
            if (matchIntMinMax(func, expr_id, vec_cfg)) |mm| {
                return validateVecExpr(func, cfg, m, mm.a, vec_cfg, depth + 1, allow_const_iv_shift) and
                    validateVecExpr(func, cfg, m, mm.b, vec_cfg, depth + 1, allow_const_iv_shift);
            }
            if (matchBitmaskClamp(func, expr_id, 0, vec_cfg)) |cm| {
                return validateVecExpr(func, cfg, m, cm.x, vec_cfg, depth + 1, allow_const_iv_shift);
            }
            if (matchVecSelect(func, expr_id, m.elem_ty, vec_cfg)) |vs| {
                return validateVecExpr(func, cfg, m, vs.ca, vec_cfg, depth + 1, allow_const_iv_shift) and
                    validateVecExpr(func, cfg, m, vs.cb, vec_cfg, depth + 1, allow_const_iv_shift) and
                    validateVecExpr(func, cfg, m, vs.t, vec_cfg, depth + 1, allow_const_iv_shift) and
                    validateVecExpr(func, cfg, m, vs.f, vec_cfg, depth + 1, allow_const_iv_shift);
            }
            return false;
        },
        else => return false,
    }
}

fn redirectOutsidePreds(
    func: *Func,
    header: BlockId,
    body: BlockId,
    new_target: BlockId,
) void {
    for (func.blocks.items, 0..) |*blk, bi| {
        const bid = BlockId.fromIndex(@intCast(bi));
        if (bid == body or bid == new_target) continue;
        const tid = blk.terminator() orelse continue;
        const term = func.instPtr(tid);
        switch (term.op) {
            .jmp => {
                if (term.data.jmp.target == header) {
                    term.data.jmp.target = new_target;
                }
            },
            .br_if => {
                const payload = term.data.br_if.payload;
                var br = func.getBrIf(payload);
                var changed = false;
                if (br.then_bb == header) {
                    br.then_bb = new_target;
                    changed = true;
                }
                if (br.else_bb == header) {
                    br.else_bb = new_target;
                    changed = true;
                }
                if (changed) {
                    func.extra.items[payload + 0] = @backingInt(br.then_bb);
                    func.extra.items[payload + 3] = @backingInt(br.else_bb);
                }
            },
            .br_table => {
                const payload = term.data.br_table.payload;
                const num_cases = func.extra.items[payload + 3];
                if (@as(BlockId, @fromBackingInt(func.extra.items[payload + 0])) == header) {
                    func.extra.items[payload + 0] = @backingInt(new_target);
                }
                var ci: u32 = 0;
                while (ci < num_cases) : (ci += 1) {
                    const base = payload + 4 + ci * 7;
                    if (@as(BlockId, @fromBackingInt(func.extra.items[base + 4])) == header) {
                        func.extra.items[base + 4] = @backingInt(new_target);
                    }
                }
            },
            else => {},
        }
    }
}

const SplatCache = std.AutoHashMapUnmanaged(InstId, InstId);

fn emitSplatInPre(
    gpa: Allocator,
    func: *Func,
    pre_bb: BlockId,
    cache: *SplatCache,
    scalar_id: InstId,
    vec_ty: ScalarType,
    vec_elem: VecElem,
    header: BlockId,
    body: BlockId,
) Allocator.Error!InstId {
    if (cache.get(scalar_id)) |existing| return existing;
    const sinst = func.instConst(scalar_id).*;
    const src_scalar: InstId = if (isOutsideLoop(func, scalar_id, header, body))
        scalar_id
    else switch (sinst.op) {
        .iconst => try func.addIconst(gpa, pre_bb, sinst.ty, sinst.data.imm64),
        .fconst => try func.appendInst(gpa, pre_bb, .fconst, sinst.ty, .{ .imm64 = sinst.data.imm64 }),
        else => unreachable,
    };
    const sp = try func.appendInst(gpa, pre_bb, .vsplat, vec_ty, .{
        .vsplat = .{ .elem = vec_elem, .a = src_scalar },
    });
    try cache.put(gpa, scalar_id, sp);
    return sp;
}

/// Materializes a uniform vector shift count `v128` register once in `pre_bb` with the
/// scalar shift count masked to match ZestSSA scalar shift semantics (`63` for `.i64`,
/// `31` for `.i16`/`.i32`) in its low 64 bits.
///
/// Why `31` (`0x1F`) is mandatory for `.i16` as well as `.i32`: `eval.zig` and x86_64
/// scalar `shl`/`shr`/`sar r16, cl` mask shift counts by `0x1F` (NOT `0x0F`), so counts
/// in `16..31` (including negative `i16` counts like `-16` = `0xFFF0`) shift all 16 bits
/// out (yielding `0` for `shl`/`shr_u` or sign-fill for `shr_s`). Passing the `0..31`
/// masked count to x86 `[v]psllw`/`[v]psrlw`/`[v]psraw` matches this bit-for-bit because
/// x86 vector shifts naturally saturate counts `16..31` to `0` or sign-fill, while masking
/// by `31` prevents counts `>= 32` from saturating instead of wrapping mod-32.
fn emitShiftCntInPre(
    gpa: Allocator,
    func: *Func,
    pre_bb: BlockId,
    shift_cnt_cache: *SplatCache,
    cnt_id: InstId,
    vec_elem: VecElem,
) Allocator.Error!InstId {
    if (shift_cnt_cache.get(cnt_id)) |existing| return existing;
    const cnt_ty = func.instConst(cnt_id).ty;
    const mask_val: u64 = if (vec_elem == .i64) 63 else 31;
    const c_mask = try func.addIconst(gpa, pre_bb, cnt_ty, mask_val);
    const masked = try func.appendInst(gpa, pre_bb, .bit_and, cnt_ty, .{
        .bin = .{ .a = cnt_id, .b = c_mask },
    });
    const cnt_i64: InstId = if (cnt_ty == .i64)
        masked
    else
        try func.appendInst(gpa, pre_bb, .zext, .i64, .{ .un = .{ .a = masked } });
    const vcnt = try func.appendInst(gpa, pre_bb, .vsplat, .v128, .{
        .vsplat = .{ .elem = .i64, .a = cnt_i64 },
    });
    try shift_cnt_cache.put(gpa, cnt_id, vcnt);
    return vcnt;
}

const ConstSplatCache = std.AutoHashMapUnmanaged(u32, InstId);

/// Hoists `vzero` (key `0`) and `vsplat(max_val)` (key `max_val`) into `pre_bb` once so
/// multiple bitmask clamps in the same loop share constant vector registers.
fn hoistClampBoundSplats(
    gpa: Allocator,
    func: *Func,
    pre_bb: BlockId,
    const_splats: *ConstSplatCache,
    max_val: u32,
    vec_ty: ScalarType,
) Allocator.Error!void {
    if (!const_splats.contains(0)) {
        const vz = try func.appendInst(gpa, pre_bb, .vzero, vec_ty, .{ .none = {} });
        try const_splats.put(gpa, 0, vz);
    }
    if (!const_splats.contains(max_val)) {
        const c = try func.addIconst(gpa, pre_bb, .i32, max_val);
        const sp = try func.appendInst(gpa, pre_bb, .vsplat, vec_ty, .{
            .vsplat = .{ .elem = .i32, .a = c },
        });
        try const_splats.put(gpa, max_val, sp);
    }
}

/// Hoists truncated scalar splats for a C-integer-promoted `wide_id` tree into `pre_bb`.
fn collectNarrowedSplats(
    gpa: Allocator,
    func: *Func,
    pre_bb: BlockId,
    cache: *SplatCache,
    shift_cnt_cache: *SplatCache,
    const_splats: *ConstSplatCache,
    m: *const MatchedLoop,
    wide_id: InstId,
    vec_ty: ScalarType,
    vec_cfg: VecConfig,
) Allocator.Error!void {
    const inst = func.instConst(wide_id).*;
    if (isOutsideLoop(func, wide_id, m.header, m.body)) {
        if (!cache.contains(wide_id)) {
            const tr = try func.appendInst(gpa, pre_bb, .trunc, m.elem_ty, .{ .un = .{ .a = wide_id } });
            const sp = try func.appendInst(gpa, pre_bb, .vsplat, vec_ty, .{
                .vsplat = .{ .elem = m.vec_elem, .a = tr },
            });
            try cache.put(gpa, wide_id, sp);
        }
        return;
    }
    if (inst.op == .iconst) {
        if (!cache.contains(wide_id)) {
            const mask = eval.maskBits(inst.data.imm64, m.elem_ty.bitSize(func.target));
            const c = try func.addIconst(gpa, pre_bb, m.elem_ty, mask);
            const sp = try func.appendInst(gpa, pre_bb, .vsplat, vec_ty, .{
                .vsplat = .{ .elem = m.vec_elem, .a = c },
            });
            try cache.put(gpa, wide_id, sp);
        }
        return;
    }
    switch (inst.op) {
        .zext, .sext => {
            try collectSplats(gpa, func, pre_bb, cache, shift_cnt_cache, const_splats, m, inst.data.un.a, vec_ty, vec_cfg);
        },
        .add, .sub, .mul, .bit_and, .bit_or, .bit_xor => {
            try collectNarrowedSplats(gpa, func, pre_bb, cache, shift_cnt_cache, const_splats, m, inst.data.bin.a, vec_ty, vec_cfg);
            try collectNarrowedSplats(gpa, func, pre_bb, cache, shift_cnt_cache, const_splats, m, inst.data.bin.b, vec_ty, vec_cfg);
        },
        .shl => {
            try collectNarrowedSplats(gpa, func, pre_bb, cache, shift_cnt_cache, const_splats, m, inst.data.bin.a, vec_ty, vec_cfg);
        },
        .shr_u, .shr_s => {
            if (matchUavgExpr(func, wide_id, m.elem_ty, vec_cfg)) |uavg| {
                try collectSplats(gpa, func, pre_bb, cache, shift_cnt_cache, const_splats, m, uavg.a, vec_ty, vec_cfg);
                try collectSplats(gpa, func, pre_bb, cache, shift_cnt_cache, const_splats, m, uavg.b, vec_ty, vec_cfg);
                return;
            }
            const src_ext = func.instConst(inst.data.bin.a);
            try collectSplats(gpa, func, pre_bb, cache, shift_cnt_cache, const_splats, m, src_ext.data.un.a, vec_ty, vec_cfg);
        },
        else => unreachable,
    }
}

fn collectSplats(
    gpa: Allocator,
    func: *Func,
    pre_bb: BlockId,
    cache: *SplatCache,
    shift_cnt_cache: *SplatCache,
    const_splats: *ConstSplatCache,
    m: *const MatchedLoop,
    expr_id: InstId,
    vec_ty: ScalarType,
    vec_cfg: VecConfig,
) Allocator.Error!void {
    const inst = func.instConst(expr_id).*;
    if (isOutsideLoop(func, expr_id, m.header, m.body) or inst.op == .iconst or inst.op == .fconst) {
        _ = try emitSplatInPre(gpa, func, pre_bb, cache, expr_id, vec_ty, m.vec_elem, m.header, m.body);
        return;
    }
    switch (inst.op) {
        .load, .zext, .sext => {},
        .bit_not => {
            try collectSplats(gpa, func, pre_bb, cache, shift_cnt_cache, const_splats, m, inst.data.un.a, vec_ty, vec_cfg);
            if (!cache.contains(expr_id)) {
                const all_ones = eval.maskBits(@bitCast(@as(i64, -1)), m.elem_ty.bitSize(func.target));
                const c = try func.addIconst(gpa, pre_bb, m.elem_ty, all_ones);
                const sp = try func.appendInst(gpa, pre_bb, .vsplat, vec_ty, .{
                    .vsplat = .{ .elem = m.vec_elem, .a = c },
                });
                try cache.put(gpa, expr_id, sp);
            }
        },
        .trunc => {
            try collectNarrowedSplats(gpa, func, pre_bb, cache, shift_cnt_cache, const_splats, m, inst.data.un.a, vec_ty, vec_cfg);
        },
        .add, .sub, .mul, .bit_and, .bit_or, .bit_xor, .fadd, .fsub, .fmul, .fdiv => {
            assert(scalarBinToVecBin(inst.op, m.elem_ty, vec_cfg) != null);
            try collectSplats(gpa, func, pre_bb, cache, shift_cnt_cache, const_splats, m, inst.data.bin.a, vec_ty, vec_cfg);
            try collectSplats(gpa, func, pre_bb, cache, shift_cnt_cache, const_splats, m, inst.data.bin.b, vec_ty, vec_cfg);
        },
        .fsqrt, .ffloor, .fceil, .ftrunc, .fround_even, .popcnt => {
            assert(scalarUnToVecUn(inst.op, m.elem_ty, vec_cfg) != null);
            try collectSplats(gpa, func, pre_bb, cache, shift_cnt_cache, const_splats, m, inst.data.un.a, vec_ty, vec_cfg);
        },
        .shl, .shr_u, .shr_s => {
            try collectSplats(gpa, func, pre_bb, cache, shift_cnt_cache, const_splats, m, inst.data.bin.a, vec_ty, vec_cfg);
            if (getConstInt(func, inst.data.bin.b) == null) {
                _ = try emitShiftCntInPre(gpa, func, pre_bb, shift_cnt_cache, inst.data.bin.b, m.vec_elem);
            }
        },
        .fma => {
            try collectSplats(gpa, func, pre_bb, cache, shift_cnt_cache, const_splats, m, inst.data.fma.a, vec_ty, vec_cfg);
            try collectSplats(gpa, func, pre_bb, cache, shift_cnt_cache, const_splats, m, inst.data.fma.b, vec_ty, vec_cfg);
            try collectSplats(gpa, func, pre_bb, cache, shift_cnt_cache, const_splats, m, inst.data.fma.c, vec_ty, vec_cfg);
        },
        .select => {
            if (matchIntAbs(func, expr_id, vec_cfg)) |x_id| {
                try collectSplats(gpa, func, pre_bb, cache, shift_cnt_cache, const_splats, m, x_id, vec_ty, vec_cfg);
            } else if (matchIntMinMax(func, expr_id, vec_cfg)) |mm| {
                try collectSplats(gpa, func, pre_bb, cache, shift_cnt_cache, const_splats, m, mm.a, vec_ty, vec_cfg);
                try collectSplats(gpa, func, pre_bb, cache, shift_cnt_cache, const_splats, m, mm.b, vec_ty, vec_cfg);
            } else if (matchBitmaskClamp(func, expr_id, 0, vec_cfg)) |cm| {
                try collectSplats(gpa, func, pre_bb, cache, shift_cnt_cache, const_splats, m, cm.x, vec_ty, vec_cfg);
                try hoistClampBoundSplats(gpa, func, pre_bb, const_splats, cm.max_val, vec_ty);
            } else {
                const vs = matchVecSelect(func, expr_id, m.elem_ty, vec_cfg).?;
                try collectSplats(gpa, func, pre_bb, cache, shift_cnt_cache, const_splats, m, vs.ca, vec_ty, vec_cfg);
                try collectSplats(gpa, func, pre_bb, cache, shift_cnt_cache, const_splats, m, vs.cb, vec_ty, vec_cfg);
                try collectSplats(gpa, func, pre_bb, cache, shift_cnt_cache, const_splats, m, vs.t, vec_ty, vec_cfg);
                try collectSplats(gpa, func, pre_bb, cache, shift_cnt_cache, const_splats, m, vs.f, vec_ty, vec_cfg);
            }
        },
        else => unreachable,
    }
}

const BasePtrKey = struct {
    base: InstId,
    shift: u3,
    stride_dir: i8 = 1,
    kind: AddrKind = .iv_fwd,
    iv_idx: u8 = 0,
    rev_base: InstId = .none,
    index_is_zext: bool = false,
};
const BasePtrCache = std.AutoHashMapUnmanaged(BasePtrKey, InstId);

/// Resolves the effective base pointer for `addr` (substituting hoisted pointer-table loads
/// when `hoisted_ptr_idx != null`).
fn resolveEffectiveBase(addr: UnitStrideAddr, hoisted_ptrs: []const InstId) InstId {
    if (addr.hoisted_ptr_idx) |hi| return hoisted_ptrs[hi];
    return addr.base;
}

/// Emits the exact `t = 0` element pointer for `addr` in `bb` (before adding `addr.const_off`),
/// shared by `LoopAddrCache` and `emitAddrRangeLoInt` so address computation and runtime alias
/// guards share a single source of truth.
fn emitAddrStartPtr(
    gpa: Allocator,
    func: *Func,
    bb: BlockId,
    m: *const MatchedLoop,
    addr: UnitStrideAddr,
    iv_in_wide: InstId,
    in_hdr_args: []const InstId,
    hoisted_ptrs: []const InstId,
    ptr_int_ty: ScalarType,
) Allocator.Error!InstId {
    if (addr.kind == .ptr_iv) {
        return in_hdr_args[m.ptr_ivs[addr.iv_idx].param_idx];
    }
    const eff_base = resolveEffectiveBase(addr, hoisted_ptrs);
    if (addr.kind == .iv_fwd and iv_in_wide == .none) {
        return eff_base;
    }
    const sh = strideShift(addr.strideBytes());
    const start_idx_wide: InstId = switch (addr.kind) {
        .iv_fwd => iv_in_wide,
        .iv_rev => blk: {
            if (addr.rev_base == .none) {
                const c0 = try func.addIconst(gpa, bb, ptr_int_ty, 0);
                break :blk try func.appendInst(gpa, bb, .sub, ptr_int_ty, .{ .bin = .{ .a = c0, .b = iv_in_wide } });
            }
            if (addr.rev_sub_ty == ptr_int_ty) {
                break :blk try func.appendInst(gpa, bb, .sub, ptr_int_ty, .{ .bin = .{ .a = addr.rev_base, .b = iv_in_wide } });
            }
            // Narrow `i32` reverse subtraction `sub(rev_base, iv)` widened to `i64`.
            if (addr.index_is_zext) {
                const diff32 = try func.appendInst(gpa, bb, .sub, .i32, .{
                    .bin = .{ .a = addr.rev_base, .b = in_hdr_args[m.iv_param_idx] },
                });
                break :blk try func.appendInst(gpa, bb, .zext, ptr_int_ty, .{ .un = .{ .a = diff32 } });
            }
            const rev_wide = try func.appendInst(gpa, bb, .sext, ptr_int_ty, .{ .un = .{ .a = addr.rev_base } });
            break :blk try func.appendInst(gpa, bb, .sub, ptr_int_ty, .{ .bin = .{ .a = rev_wide, .b = iv_in_wide } });
        },
        .aux_int_iv => blk: {
            const aux = m.aux_int_ivs[addr.iv_idx];
            const aux_in = in_hdr_args[aux.param_idx];
            if (aux.ty == ptr_int_ty) break :blk aux_in;
            const ext_op: Opcode = if (addr.index_is_zext) .zext else .sext;
            break :blk try func.appendInst(gpa, bb, ext_op, ptr_int_ty, .{ .un = .{ .a = aux_in } });
        },
        .ptr_iv => unreachable,
    };
    const byte_off: InstId = if (sh == 0) start_idx_wide else blk: {
        const c_sh = try func.addIconst(gpa, bb, ptr_int_ty, sh);
        break :blk try func.appendInst(gpa, bb, .shl, ptr_int_ty, .{ .bin = .{ .a = start_idx_wide, .b = c_sh } });
    };
    return try func.appendInst(gpa, bb, .ptr_add, .ptr, .{ .bin = .{ .a = eff_base, .b = byte_off } });
}

/// Caches `v_iv << shift` (and `-(v_iv << shift)` for reverse-stride accesses) per shift amount
/// (`0..3`) and `ptr_add(base_start, +/-iv_byte_off)` inside a single vectorized loop body so
/// mixed-width loads (`vload_ext`), narrowing stores (`vstore_trunc`), reverse-stride accesses,
/// pointer IVs, and auxiliary integer IVs share address calculations cleanly.
const LoopAddrCache = struct {
    v_iv: InstId,
    ptr_int_ty: ScalarType,
    iv_in_wide: InstId = .none,
    in_hdr_args: []const InstId = &.{},
    hoisted_ptrs: []const InstId = &.{},
    shift_consts: [5]InstId = .{ .none, .none, .none, .none, .none },
    iv_offs: [5]InstId = .{ .none, .none, .none, .none, .none },
    neg_iv_offs: [5]InstId = .{ .none, .none, .none, .none, .none },
    zero_const: InstId = .none,
    base_starts: BasePtrCache = .empty,
    base_ptrs: BasePtrCache = .empty,

    fn deinit(self: *LoopAddrCache, gpa: Allocator) void {
        self.base_starts.deinit(gpa);
        self.base_ptrs.deinit(gpa);
    }

    fn getShiftConst(self: *LoopAddrCache, gpa: Allocator, func: *Func, pre_bb: BlockId, shift: u3) Allocator.Error!InstId {
        if (self.shift_consts[shift] == .none) {
            self.shift_consts[shift] = try func.addIconst(gpa, pre_bb, self.ptr_int_ty, shift);
        }
        return self.shift_consts[shift];
    }

    fn getIvOff(self: *LoopAddrCache, gpa: Allocator, func: *Func, pre_bb: BlockId, loop_bb: BlockId, shift: u3, stride_dir: i8) Allocator.Error!InstId {
        const fwd_off: InstId = if (shift == 0) self.v_iv else blk: {
            if (self.iv_offs[shift] == .none) {
                const c_sh = try self.getShiftConst(gpa, func, pre_bb, shift);
                self.iv_offs[shift] = try func.appendInst(gpa, loop_bb, .shl, self.ptr_int_ty, .{
                    .bin = .{ .a = self.v_iv, .b = c_sh },
                });
            }
            break :blk self.iv_offs[shift];
        };
        if (stride_dir >= 0) return fwd_off;
        if (self.neg_iv_offs[shift] == .none) {
            if (self.zero_const == .none) {
                self.zero_const = try func.addIconst(gpa, pre_bb, self.ptr_int_ty, 0);
            }
            self.neg_iv_offs[shift] = try func.appendInst(gpa, loop_bb, .sub, self.ptr_int_ty, .{
                .bin = .{ .a = self.zero_const, .b = fwd_off },
            });
        }
        return self.neg_iv_offs[shift];
    }

    fn getAddrPtr(
        self: *LoopAddrCache,
        gpa: Allocator,
        func: *Func,
        pre_bb: BlockId,
        loop_bb: BlockId,
        m: *const MatchedLoop,
        addr: UnitStrideAddr,
    ) Allocator.Error!InstId {
        const shift = strideShift(addr.strideBytes());
        const eff_base = if (addr.kind == .ptr_iv)
            self.in_hdr_args[m.ptr_ivs[addr.iv_idx].param_idx]
        else
            resolveEffectiveBase(addr, self.hoisted_ptrs);
        const key: BasePtrKey = .{
            .base = eff_base,
            .shift = shift,
            .stride_dir = addr.stride_dir,
            .kind = addr.kind,
            .iv_idx = addr.iv_idx,
            .rev_base = addr.rev_base,
            .index_is_zext = addr.index_is_zext,
        };
        if (self.base_ptrs.get(key)) |p| return p;
        const start_p = self.base_starts.get(key) orelse blk: {
            const sp = try emitAddrStartPtr(gpa, func, pre_bb, m, addr, self.iv_in_wide, self.in_hdr_args, self.hoisted_ptrs, self.ptr_int_ty);
            try self.base_starts.put(gpa, key, sp);
            break :blk sp;
        };
        const iv_off = try self.getIvOff(gpa, func, pre_bb, loop_bb, shift, addr.stride_dir);
        const p = try func.appendInst(gpa, loop_bb, .ptr_add, .ptr, .{
            .bin = .{ .a = start_p, .b = iv_off },
        });
        try self.base_ptrs.put(gpa, key, p);
        return p;
    }
};

/// Computes the constant memory byte displacement for chunk `unroll_idx` of `lanes` elements:
/// - Forward (`stride_dir == 1`): `const_off + unroll_idx * lanes * elem_bytes`
/// - Reverse (`stride_dir == -1`): `const_off - ((unroll_idx + 1) * lanes - 1) * elem_bytes`
///   (pointing to the lowest-addressed element `[lane_(L-1) .. lane_0]` of this chunk).
fn chunkByteOff(addr: UnitStrideAddr, unroll_idx: u32, lanes: u32) i32 {
    if (addr.stride_dir >= 0) {
        const disp: i32 = @intCast(unroll_idx * lanes * addr.strideBytes());
        return addr.const_off + disp;
    }
    const rev_disp: i32 = @intCast(((unroll_idx + 1) * lanes - 1) * addr.elem_bytes);
    return addr.const_off - rev_disp;
}

/// Lowers a validated C-integer-promoted `wide_id` tree directly at `m.elem_ty` vector width,
/// caching emitted nodes in `expr_cache` so shared DAG operands emit once per unroll lane.
fn emitNarrowedVecExpr(
    gpa: Allocator,
    func: *Func,
    pre_bb: BlockId,
    loop_bb: BlockId,
    m: *const MatchedLoop,
    wide_id: InstId,
    vec_ty: ScalarType,
    lanes: u32,
    vec_cfg: VecConfig,
    splat_cache: *const SplatCache,
    shift_cnt_cache: *const SplatCache,
    const_splats: *const ConstSplatCache,
    addr_cache: *LoopAddrCache,
    expr_cache: *SplatCache,
    unroll_idx: u32,
) Allocator.Error!InstId {
    if (expr_cache.get(wide_id)) |cached| return cached;
    const inst = func.instConst(wide_id).*;
    if (isOutsideLoop(func, wide_id, m.header, m.body) or inst.op == .iconst) {
        return splat_cache.get(wide_id).?;
    }
    const wide_bits: u64 = inst.ty.bitSize(func.target);
    const res: InstId = switch (inst.op) {
        .zext, .sext => try emitVecExpr(gpa, func, pre_bb, loop_bb, m, inst.data.un.a, vec_ty, lanes, vec_cfg, splat_cache, shift_cnt_cache, const_splats, addr_cache, expr_cache, unroll_idx),
        .add, .sub, .mul, .bit_and, .bit_or, .bit_xor => blk: {
            const vop = scalarBinToVecBin(inst.op, m.elem_ty, vec_cfg).?;
            const va = try emitNarrowedVecExpr(gpa, func, pre_bb, loop_bb, m, inst.data.bin.a, vec_ty, lanes, vec_cfg, splat_cache, shift_cnt_cache, const_splats, addr_cache, expr_cache, unroll_idx);
            const vb = try emitNarrowedVecExpr(gpa, func, pre_bb, loop_bb, m, inst.data.bin.b, vec_ty, lanes, vec_cfg, splat_cache, shift_cnt_cache, const_splats, addr_cache, expr_cache, unroll_idx);
            break :blk try func.appendInst(gpa, loop_bb, .vbin, vec_ty, .{
                .vbin = .{ .op = vop, .elem = m.vec_elem, .a = va, .b = vb },
            });
        },
        .shl => blk: {
            const va = try emitNarrowedVecExpr(gpa, func, pre_bb, loop_bb, m, inst.data.bin.a, vec_ty, lanes, vec_cfg, splat_cache, shift_cnt_cache, const_splats, addr_cache, expr_cache, unroll_idx);
            const amt: u8 = @intCast(getConstInt(func, inst.data.bin.b).? & (wide_bits - 1));
            break :blk if (amt == 0) va else try func.appendInst(gpa, loop_bb, .vshift_imm, vec_ty, .{
                .vshift_imm = .{ .op = .shl, .elem = m.vec_elem, .amt = amt, .a = va },
            });
        },
        .shr_u, .shr_s => blk: {
            if (matchUavgExpr(func, wide_id, m.elem_ty, vec_cfg)) |uavg| {
                const va = try emitVecExpr(gpa, func, pre_bb, loop_bb, m, uavg.a, vec_ty, lanes, vec_cfg, splat_cache, shift_cnt_cache, const_splats, addr_cache, expr_cache, unroll_idx);
                const vb = try emitVecExpr(gpa, func, pre_bb, loop_bb, m, uavg.b, vec_ty, lanes, vec_cfg, splat_cache, shift_cnt_cache, const_splats, addr_cache, expr_cache, unroll_idx);
                break :blk try func.appendInst(gpa, loop_bb, .vbin, vec_ty, .{
                    .vbin = .{ .op = .uavg, .elem = m.vec_elem, .a = va, .b = vb },
                });
            }
            const src_ext = func.instConst(inst.data.bin.a);
            const va = try emitVecExpr(gpa, func, pre_bb, loop_bb, m, src_ext.data.un.a, vec_ty, lanes, vec_cfg, splat_cache, shift_cnt_cache, const_splats, addr_cache, expr_cache, unroll_idx);
            const amt: u8 = @intCast(getConstInt(func, inst.data.bin.b).? & (wide_bits - 1));
            const vop: ir.VecShiftOp = if (src_ext.op == .zext) .shr_u else .shr_s;
            break :blk if (amt == 0) va else try func.appendInst(gpa, loop_bb, .vshift_imm, vec_ty, .{
                .vshift_imm = .{ .op = vop, .elem = m.vec_elem, .amt = amt, .a = va },
            });
        },
        else => unreachable,
    };
    try expr_cache.put(gpa, wide_id, res);
    return res;
}

fn emitVecExpr(
    gpa: Allocator,
    func: *Func,
    pre_bb: BlockId,
    loop_bb: BlockId,
    m: *const MatchedLoop,
    expr_id: InstId,
    vec_ty: ScalarType,
    lanes: u32,
    vec_cfg: VecConfig,
    splat_cache: *const SplatCache,
    shift_cnt_cache: *const SplatCache,
    const_splats: *const ConstSplatCache,
    addr_cache: *LoopAddrCache,
    expr_cache: *SplatCache,
    unroll_idx: u32,
) Allocator.Error!InstId {
    if (expr_cache.get(expr_id)) |cached| return cached;
    const inst = func.instConst(expr_id).*;
    if (isOutsideLoop(func, expr_id, m.header, m.body) or inst.op == .iconst or inst.op == .fconst) {
        return splat_cache.get(expr_id).?;
    }
    const res: InstId = switch (inst.op) {
        .load => blk: {
            const addr = if (m.kind == .slp_accum)
                matchStridedAddrExactBaseOff(func, m.header, m.body, m.iv_id, m.elem_bytes, inst.data.load.ptr, inst.data.load.off)
            else
                lookupVisitedLoadAddr(m, expr_id);
            const elem_ptr = try addr_cache.getAddrPtr(gpa, func, pre_bb, loop_bb, m, addr);
            const total_off = chunkByteOff(addr, unroll_idx, lanes);
            const vld = try func.appendInst(gpa, loop_bb, .load, vec_ty, .{
                .load = .{ .ptr = elem_ptr, .off = total_off, .flags = MemFlags.fromAlign(1) },
            });
            break :blk if (addr.stride_dir < 0)
                try func.appendInst(gpa, loop_bb, .vrev, vec_ty, .{ .vrev = .{ .elem = m.vec_elem, .a = vld } })
            else
                vld;
        },
        .zext, .sext => blk: {
            const ld_id = inst.data.un.a;
            const ld = func.instConst(ld_id);
            const src_elem = scalarToVecElem(ld.ty).?;
            const src_eb = src_elem.byteSize();
            const addr = if (m.kind == .slp_accum)
                matchStridedAddrExactBaseOff(func, m.header, m.body, m.iv_id, src_eb, ld.data.load.ptr, ld.data.load.off)
            else
                lookupVisitedLoadAddr(m, ld_id);
            const elem_ptr = try addr_cache.getAddrPtr(gpa, func, pre_bb, loop_bb, m, addr);
            const total_off = chunkByteOff(addr, unroll_idx, lanes);
            const vld = try func.appendInst(gpa, loop_bb, .vload_ext, vec_ty, .{
                .vload_ext = .{
                    .src_elem = src_elem,
                    .dst_elem = m.vec_elem,
                    .signed = inst.op == .sext,
                    .flags = MemFlags.fromAlign(1),
                    .ptr = elem_ptr,
                    .off = total_off,
                },
            });
            break :blk if (addr.stride_dir < 0)
                try func.appendInst(gpa, loop_bb, .vrev, vec_ty, .{ .vrev = .{ .elem = m.vec_elem, .a = vld } })
            else
                vld;
        },
        .bit_not => blk: {
            const va = try emitVecExpr(gpa, func, pre_bb, loop_bb, m, inst.data.un.a, vec_ty, lanes, vec_cfg, splat_cache, shift_cnt_cache, const_splats, addr_cache, expr_cache, unroll_idx);
            const vones = splat_cache.get(expr_id).?;
            break :blk try func.appendInst(gpa, loop_bb, .vbin, vec_ty, .{
                .vbin = .{ .op = .bit_xor, .elem = m.vec_elem, .a = va, .b = vones },
            });
        },
        .trunc => try emitNarrowedVecExpr(gpa, func, pre_bb, loop_bb, m, inst.data.un.a, vec_ty, lanes, vec_cfg, splat_cache, shift_cnt_cache, const_splats, addr_cache, expr_cache, unroll_idx),
        .add, .sub, .mul, .bit_and, .bit_or, .bit_xor, .fadd, .fsub, .fmul, .fdiv => blk: {
            const vop = scalarBinToVecBin(inst.op, m.elem_ty, vec_cfg).?;
            const va = try emitVecExpr(gpa, func, pre_bb, loop_bb, m, inst.data.bin.a, vec_ty, lanes, vec_cfg, splat_cache, shift_cnt_cache, const_splats, addr_cache, expr_cache, unroll_idx);
            const vb = try emitVecExpr(gpa, func, pre_bb, loop_bb, m, inst.data.bin.b, vec_ty, lanes, vec_cfg, splat_cache, shift_cnt_cache, const_splats, addr_cache, expr_cache, unroll_idx);
            break :blk try func.appendInst(gpa, loop_bb, .vbin, vec_ty, .{
                .vbin = .{ .op = vop, .elem = m.vec_elem, .a = va, .b = vb },
            });
        },
        .fsqrt, .ffloor, .fceil, .ftrunc, .fround_even, .popcnt => blk: {
            const vop = scalarUnToVecUn(inst.op, m.elem_ty, vec_cfg).?;
            const va = try emitVecExpr(gpa, func, pre_bb, loop_bb, m, inst.data.un.a, vec_ty, lanes, vec_cfg, splat_cache, shift_cnt_cache, const_splats, addr_cache, expr_cache, unroll_idx);
            break :blk try func.appendInst(gpa, loop_bb, .vun, vec_ty, .{
                .vun = .{ .op = vop, .elem = m.vec_elem, .a = va },
            });
        },
        .shl, .shr_u, .shr_s => blk: {
            const vop = scalarShiftToVecShift(inst.op, m.elem_ty, vec_cfg).?;
            const va = try emitVecExpr(gpa, func, pre_bb, loop_bb, m, inst.data.bin.a, vec_ty, lanes, vec_cfg, splat_cache, shift_cnt_cache, const_splats, addr_cache, expr_cache, unroll_idx);
            if (getConstInt(func, inst.data.bin.b)) |c_raw| {
                const sh_mask: u64 = if (m.vec_elem == .i64) 63 else 31;
                const amt = c_raw & sh_mask;
                assert(amt < m.vec_elem.bitWidth());
                break :blk if (amt == 0) va else try func.appendInst(gpa, loop_bb, .vshift_imm, vec_ty, .{
                    .vshift_imm = .{ .op = vop, .elem = m.vec_elem, .amt = @intCast(amt), .a = va },
                });
            }
            const vcnt = shift_cnt_cache.get(inst.data.bin.b).?;
            break :blk try func.appendInst(gpa, loop_bb, .vshift, vec_ty, .{
                .vshift = .{ .op = vop, .elem = m.vec_elem, .a = va, .cnt = vcnt },
            });
        },
        .fma => blk: {
            const va = try emitVecExpr(gpa, func, pre_bb, loop_bb, m, inst.data.fma.a, vec_ty, lanes, vec_cfg, splat_cache, shift_cnt_cache, const_splats, addr_cache, expr_cache, unroll_idx);
            const vb = try emitVecExpr(gpa, func, pre_bb, loop_bb, m, inst.data.fma.b, vec_ty, lanes, vec_cfg, splat_cache, shift_cnt_cache, const_splats, addr_cache, expr_cache, unroll_idx);
            const vc = try emitVecExpr(gpa, func, pre_bb, loop_bb, m, inst.data.fma.c, vec_ty, lanes, vec_cfg, splat_cache, shift_cnt_cache, const_splats, addr_cache, expr_cache, unroll_idx);
            break :blk try func.appendInst(gpa, loop_bb, .vfma, vec_ty, .{
                .vfma = .{ .elem = m.vec_elem, .a = va, .b = vb, .c = vc },
            });
        },
        .select => blk: {
            if (matchIntAbs(func, expr_id, vec_cfg)) |x_id| {
                const vx = try emitVecExpr(gpa, func, pre_bb, loop_bb, m, x_id, vec_ty, lanes, vec_cfg, splat_cache, shift_cnt_cache, const_splats, addr_cache, expr_cache, unroll_idx);
                break :blk try func.appendInst(gpa, loop_bb, .vun, vec_ty, .{
                    .vun = .{ .op = .abs, .elem = m.vec_elem, .a = vx },
                });
            }
            if (matchIntMinMax(func, expr_id, vec_cfg)) |mm| {
                const va = try emitVecExpr(gpa, func, pre_bb, loop_bb, m, mm.a, vec_ty, lanes, vec_cfg, splat_cache, shift_cnt_cache, const_splats, addr_cache, expr_cache, unroll_idx);
                const vb = try emitVecExpr(gpa, func, pre_bb, loop_bb, m, mm.b, vec_ty, lanes, vec_cfg, splat_cache, shift_cnt_cache, const_splats, addr_cache, expr_cache, unroll_idx);
                break :blk try func.appendInst(gpa, loop_bb, .vbin, vec_ty, .{
                    .vbin = .{ .op = mm.bin_op, .elem = m.vec_elem, .a = va, .b = vb },
                });
            }
            if (matchBitmaskClamp(func, expr_id, 0, vec_cfg)) |cm| {
                const vx = try emitVecExpr(gpa, func, pre_bb, loop_bb, m, cm.x, vec_ty, lanes, vec_cfg, splat_cache, shift_cnt_cache, const_splats, addr_cache, expr_cache, unroll_idx);
                const v_max = const_splats.get(cm.max_val).?;
                const v_zero = const_splats.get(0).?;
                const v_hi = try func.appendInst(gpa, loop_bb, .vbin, vec_ty, .{
                    .vbin = .{ .op = .smin, .elem = .i32, .a = vx, .b = v_max },
                });
                break :blk try func.appendInst(gpa, loop_bb, .vbin, vec_ty, .{
                    .vbin = .{ .op = .smax, .elem = .i32, .a = v_hi, .b = v_zero },
                });
            }
            const vs = matchVecSelect(func, expr_id, m.elem_ty, vec_cfg).?;
            const vca = try emitVecExpr(gpa, func, pre_bb, loop_bb, m, vs.ca, vec_ty, lanes, vec_cfg, splat_cache, shift_cnt_cache, const_splats, addr_cache, expr_cache, unroll_idx);
            const vcb = try emitVecExpr(gpa, func, pre_bb, loop_bb, m, vs.cb, vec_ty, lanes, vec_cfg, splat_cache, shift_cnt_cache, const_splats, addr_cache, expr_cache, unroll_idx);
            const vt = try emitVecExpr(gpa, func, pre_bb, loop_bb, m, vs.t, vec_ty, lanes, vec_cfg, splat_cache, shift_cnt_cache, const_splats, addr_cache, expr_cache, unroll_idx);
            const vf = try emitVecExpr(gpa, func, pre_bb, loop_bb, m, vs.f, vec_ty, lanes, vec_cfg, splat_cache, shift_cnt_cache, const_splats, addr_cache, expr_cache, unroll_idx);
            const mask = try func.appendInst(gpa, loop_bb, .vcmp, vec_ty, .{
                .vcmp = .{ .elem = m.vec_elem, .is_float = vs.is_float, .cond = vs.cond_u8, .a = vca, .b = vcb },
            });
            break :blk try func.appendInst(gpa, loop_bb, .vselect, vec_ty, .{
                .vselect = .{ .elem = m.vec_elem, .mask = mask, .t = vt, .f = vf },
            });
        },
        else => unreachable,
    };
    try expr_cache.put(gpa, expr_id, res);
    return res;
}

/// Re-extracts `(base, const_off)` for a previously validated SLP load (without needing CFG).
fn matchStridedAddrExactBaseOff(
    func: *const Func,
    header: BlockId,
    body: BlockId,
    iv: InstId,
    elem_bytes: u32,
    ptr_id: InstId,
    load_off: i32,
) UnitStrideAddr {
    const ptr_inst = func.instConst(ptr_id);
    var base = ptr_inst.data.bin.a;
    var off_id = ptr_inst.data.bin.b;
    var extra_byte_off: i64 = load_off;
    if (getConstInt(func, off_id)) |c_bytes| {
        const inner = func.instConst(base);
        extra_byte_off += @as(i64, @bitCast(c_bytes));
        base = inner.data.bin.a;
        off_id = inner.data.bin.b;
    }
    const oi0 = func.instConst(off_id);
    if (oi0.op == .add and oi0.block == body) {
        if (getConstInt(func, oi0.data.bin.b)) |c| {
            if (matchIvPlusConst(func, body, iv, off_id) == null) {
                extra_byte_off += @as(i64, @bitCast(c));
                off_id = oi0.data.bin.a;
            }
        }
    }
    _ = header;
    const elem_delta: i64 = blk: {
        if (elem_bytes == 1) {
            if (off_id == iv) break :blk 0;
            if (matchIvPlusConst(func, body, iv, off_id)) |d| break :blk d;
            const oi = func.instConst(off_id);
            break :blk matchIvPlusConst(func, body, iv, oi.data.bin.a).?;
        }
        const oi = func.instConst(off_id);
        if (oi.op == .shl) break :blk matchIvPlusConst(func, body, iv, oi.data.bin.a).?;
        if (isConstVal(func, oi.data.bin.b, elem_bytes)) {
            break :blk matchIvPlusConst(func, body, iv, oi.data.bin.a).?;
        }
        break :blk matchIvPlusConst(func, body, iv, oi.data.bin.b).?;
    };
    return .{
        .base = base,
        .const_off = @intCast(extra_byte_off + elem_delta * @as(i64, elem_bytes)),
        .elem_bytes = elem_bytes,
    };
}

fn emitInitVecAcc(
    gpa: Allocator,
    func: *Func,
    bb: BlockId,
    vec_ty: ScalarType,
    m: *const MatchedLoop,
    red: ReductionInfo,
    in_scalar_acc: InstId,
) Allocator.Error!InstId {
    switch (red.vec_red_op) {
        .smin, .smax, .umin, .umax => {
            // Min/max is idempotent: seeding every lane with the incoming scalar accumulator
            // preserves exact semantics without materializing signed/unsigned sentinel constants.
            return try func.appendInst(gpa, bb, .vsplat, vec_ty, .{
                .vsplat = .{ .elem = m.vec_elem, .a = in_scalar_acc },
            });
        },
        .bit_and => {
            const all_ones: u64 = switch (m.elem_ty) {
                .i8 => 0xff,
                .i16 => 0xffff,
                .i32 => 0xffff_ffff,
                .i64 => 0xffff_ffff_ffff_ffff,
                else => unreachable,
            };
            const c_ones = try func.addIconst(gpa, bb, m.elem_ty, all_ones);
            return try func.appendInst(gpa, bb, .vsplat, vec_ty, .{
                .vsplat = .{ .elem = m.vec_elem, .a = c_ones },
            });
        },
        else => return try func.appendInst(gpa, bb, .vzero, vec_ty, .{ .none = {} }),
    }
}

fn emitCombineScalarRed(
    gpa: Allocator,
    func: *Func,
    exit_bb: BlockId,
    elem_ty: ScalarType,
    red: ReductionInfo,
    a: InstId,
    b: InstId,
) Allocator.Error!InstId {
    switch (red.vec_red_op) {
        .smin, .smax, .umin, .umax => {
            const cond_op: ICmpCond = switch (red.vec_red_op) {
                .smin => .slt,
                .smax => .sgt,
                .umin => .ult,
                .umax => .ugt,
                else => unreachable,
            };
            const cmp = try func.appendInst(gpa, exit_bb, .icmp, .i1, .{
                .icmp = .{ .cond = cond_op, .a = a, .b = b },
            });
            return try func.appendInst(gpa, exit_bb, .select, elem_ty, .{
                .select = .{ .cond = cmp, .t = a, .f = b },
            });
        },
        else => return try func.appendInst(gpa, exit_bb, red.op, elem_ty, .{
            .bin = .{ .a = a, .b = b },
        }),
    }
}

/// Matched 16-byte `i8`/`u8` dot-product reduction (`acc += sext/zext(a[i]) * sext/zext(b[i])`)
/// eligible for 4x4-way `vdot` (`SDOT`/`UDOT` on ARMv8.2+ `FEAT_DotProd`), processing 16 bytes
/// per vector register (4x throughput over `vload_ext` + `mul`).
const DotProdMatch = struct {
    signed: bool,
    addr_a: UnitStrideAddr,
    addr_b: UnitStrideAddr,
};

fn matchDotProdReduction(func: *const Func, m: *const MatchedLoop, vec_cfg: VecConfig, vec_bytes: u32) ?DotProdMatch {
    if (!vec_cfg.has_dotprod or vec_bytes != 16) return null;
    if (m.kind != .reduction or m.num_reductions != 1 or m.vec_elem != .i32) return null;
    const red = m.reductions[0];
    if (red.vec_bin_op != .add) return null;
    const mul_inst = func.instConst(red.rhs_expr);
    if (mul_inst.block != m.body or mul_inst.op != .mul or mul_inst.ty != .i32) return null;
    const ext_a = func.instConst(mul_inst.data.bin.a);
    const ext_b = func.instConst(mul_inst.data.bin.b);
    if (ext_a.block != m.body or ext_b.block != m.body) return null;
    if (ext_a.op != ext_b.op or (ext_a.op != .sext and ext_a.op != .zext)) return null;
    const ld_a_id = ext_a.data.un.a;
    const ld_b_id = ext_b.data.un.a;
    const ld_a = func.instConst(ld_a_id);
    const ld_b = func.instConst(ld_b_id);
    if (ld_a.block != m.body or ld_b.block != m.body) return null;
    if (ld_a.op != .load or ld_b.op != .load or ld_a.ty != .i8 or ld_b.ty != .i8) return null;
    // `validateVecExpr` permits loop-invariant preheader loads as scalar splats without adding
    // them to `m.visited_loads`; reject any non-visited load so it falls back to `vload_ext` + `vsplat`.
    const addr_a = findVisitedLoadAddr(m, ld_a_id) orelse return null;
    const addr_b = findVisitedLoadAddr(m, ld_b_id) orelse return null;
    if (addr_a.stride_dir != 1 or addr_b.stride_dir != 1 or addr_a.elem_bytes != 1 or addr_b.elem_bytes != 1) return null;
    return .{
        .signed = (ext_a.op == .sext),
        .addr_a = addr_a,
        .addr_b = addr_b,
    };
}

fn emitVecLoopStage(
    gpa: Allocator,
    func: *Func,
    m: *const MatchedLoop,
    vec_ty: ScalarType,
    lanes: u32,
    uf: u32,
    vec_cfg: VecConfig,
    dotprod_match: ?DotProdMatch,
    splat_cache: *const SplatCache,
    shift_cnt_cache: *const SplatCache,
    const_splats: *const ConstSplatCache,
    init_bb: BlockId,
    next_target: BlockId,
    iv_in_wide: InstId,
    rem_in: InstId,
    in_hdr_args: []const InstId,
    hoisted_ptrs: []const InstId,
) Allocator.Error!void {
    const ptr_int_ty = func.target.ptrIntType();
    const step: u64 = @as(u64, lanes) * @as(u64, uf);
    assert(std.math.isPowerOfTwo(step));
    const ptr_mask: u64 = if (ptr_int_ty == .i64) std.math.maxInt(u64) else std.math.maxInt(u32);
    const mask_imm: u64 = (~(step - 1)) & ptr_mask;

    const c_mask = try func.addIconst(gpa, init_bb, ptr_int_ty, mask_imm);
    const vec_trips = try func.appendInst(gpa, init_bb, .bit_and, ptr_int_ty, .{ .bin = .{ .a = rem_in, .b = c_mask } });
    const c_zero = try func.addIconst(gpa, init_bb, ptr_int_ty, 0);
    const c_step = try func.addIconst(gpa, init_bb, ptr_int_ty, step);

    const loop_bb = try func.addBlock(gpa);
    const exit_bb = try func.addBlock(gpa);

    // Block params of `loop_bb`: `[v_k (0-based element offset in [0, vec_trips)), v_acc(r, u)...]`.
    // Using a 0-based trip index `v_k` unifies indexed bases (`base_start = base + iv_in_wide * eb`)
    // with pointer IVs (`p_init`), auxiliary integer IVs, and reverse-stride accesses, and keeps
    // loop termination `v_k_next <u vec_trips` 100% wrap-free across all IV edge cases.
    var init_args: std.ArrayListUnmanaged(InstId) = .empty;
    defer init_args.deinit(gpa);
    try init_args.append(gpa, c_zero);

    const v_k = try func.addBlockParam(gpa, loop_bb, ptr_int_ty);
    var v_acc_params: [MAX_REDUCTIONS * 4]InstId = undefined;
    const total_vaccs: usize = @as(usize, m.num_reductions) * @as(usize, uf);
    if (m.kind == .reduction) {
        var idx: usize = 0;
        for (m.reductions[0..m.num_reductions]) |red| {
            const init_vec = try emitInitVecAcc(gpa, func, init_bb, vec_ty, m, red, in_hdr_args[red.param_idx]);
            var u: u32 = 0;
            while (u < uf) : (u += 1) {
                try init_args.append(gpa, init_vec);
                v_acc_params[idx] = try func.addBlockParam(gpa, loop_bb, vec_ty);
                idx += 1;
            }
        }
    }

    // Reserve shift constants & hoisted base start pointers in `init_bb` BEFORE appending
    // `init_bb`'s terminator by populating `LoopAddrCache` while building `loop_bb` first.
    var addr_cache: LoopAddrCache = .{
        .v_iv = v_k,
        .ptr_int_ty = ptr_int_ty,
        .iv_in_wide = iv_in_wide,
        .in_hdr_args = in_hdr_args,
        .hoisted_ptrs = hoisted_ptrs,
    };
    defer addr_cache.deinit(gpa);

    var v_acc_nexts: [MAX_REDUCTIONS * 4]InstId = undefined;
    var expr_cache: SplatCache = .empty;
    defer expr_cache.deinit(gpa);

    const maddwd_dot = matchMaddwdDot(func, m, vec_cfg);

    const emitOneStore = struct {
        fn run(
            g: Allocator,
            f: *Func,
            loop_b: BlockId,
            ml: *const MatchedLoop,
            st: StoreInfo,
            dst_p: InstId,
            val: InstId,
            off: i32,
        ) Allocator.Error!void {
            if (st.store_elem == ml.vec_elem) {
                _ = try f.appendInst(g, loop_b, .store, .void, .{
                    .store = .{ .ptr = dst_p, .val = val, .off = off, .flags = MemFlags.fromAlign(1) },
                });
            } else {
                _ = try f.appendInst(g, loop_b, .vstore_trunc, .void, .{
                    .vstore_trunc = .{
                        .src_elem = ml.vec_elem,
                        .dst_elem = st.store_elem,
                        .flags = MemFlags.fromAlign(1),
                        .ptr = dst_p,
                        .val = val,
                        .off = off,
                    },
                });
            }
        }
    }.run;

    const evalStoreVal = struct {
        fn run(
            g: Allocator,
            f: *Func,
            init_b: BlockId,
            loop_b: BlockId,
            ml: *const MatchedLoop,
            st: StoreInfo,
            vid: InstId,
            tb: u32,
            vty: ScalarType,
            ls: u32,
            vcfg: VecConfig,
            sc: *const SplatCache,
            scc: *const SplatCache,
            cs: *const ConstSplatCache,
            ac: *LoopAddrCache,
            ec: *SplatCache,
            ui: u32,
        ) Allocator.Error!InstId {
            if (st.sat_narrow) |sn| {
                const va = try emitSatI16Operand(g, f, init_b, loop_b, ml, sn.a, vty, ls, vcfg, sc, scc, cs, ac, ec, ui);
                const vb = try emitSatI16Operand(g, f, init_b, loop_b, ml, sn.b, vty, ls, vcfg, sc, scc, cs, ac, ec, ui);
                const v_sat = try f.appendInst(g, loop_b, .vbin, vty, .{
                    .vbin = .{ .op = if (sn.is_sub) .ssub_sat else .sadd_sat, .elem = .i16, .a = va, .b = vb },
                });
                const hi_key: u32 = 0x10000 | @as(u32, @as(u16, @bitCast(sn.hi)));
                const lo_key: u32 = 0x10000 | @as(u32, @as(u16, @bitCast(sn.lo)));
                const v_hi_c = cs.get(hi_key).?;
                const v_lo_c = cs.get(lo_key).?;
                const v_hi = try f.appendInst(g, loop_b, .vbin, vty, .{
                    .vbin = .{ .op = .smin, .elem = .i16, .a = v_sat, .b = v_hi_c },
                });
                return try f.appendInst(g, loop_b, .vbin, vty, .{
                    .vbin = .{ .op = .smax, .elem = .i16, .a = v_hi, .b = v_lo_c },
                });
            }
            if (tb != 0) {
                if (matchBitmaskClamp(f, vid, tb, vcfg)) |cm| {
                    // Do NOT enter `expr_cache` for implicit-trunc clamps: their `i32` lanes
                    // only agree with the original scalar `select` modulo `2^tb`.
                    const vx = try emitVecExpr(g, f, init_b, loop_b, ml, cm.x, vty, ls, vcfg, sc, scc, cs, ac, ec, ui);
                    const v_max = cs.get(cm.max_val).?;
                    const v_zero = cs.get(0).?;
                    const v_hi = try f.appendInst(g, loop_b, .vbin, vty, .{
                        .vbin = .{ .op = .smin, .elem = .i32, .a = vx, .b = v_max },
                    });
                    return try f.appendInst(g, loop_b, .vbin, vty, .{
                        .vbin = .{ .op = .smax, .elem = .i32, .a = v_hi, .b = v_zero },
                    });
                }
            }
            return try emitVecExpr(g, f, init_b, loop_b, ml, vid, vty, ls, vcfg, sc, scc, cs, ac, ec, ui);
        }
    }.run;

    // Pair adjacent narrowing `vstore_trunc` chunks `(u, u+1)` so their two `vstore_trunc`
    // instructions are emitted immediately back-to-back, unlocking AArch64 `vstore_trunc_pair`
    // coalescing (`SQXTUN`+`SQXTUN2`+`STR Q`/`STR D`). Safe even when `dst == src` because
    // both chunks' loads complete strictly before either chunk's disjoint store.
    const pair_vstore_trunc = (m.kind == .store_map and m.num_stores == 1 and
        m.stores[0].store_elem != m.vec_elem and
        m.stores[0].odd_val_id == .none and
        m.stores[0].addr.stride_dir > 0 and
        (uf & 1) == 0);
    var u: u32 = 0;
    while (u < uf) : (u += if (pair_vstore_trunc) 2 else 1) {
        if (pair_vstore_trunc) {
            const st = m.stores[0];
            const trunc_bits = storeImplicitTruncBits(m, st);
            expr_cache.clearRetainingCapacity();
            const val0 = try evalStoreVal(gpa, func, init_bb, loop_bb, m, st, st.val_id, trunc_bits, vec_ty, lanes, vec_cfg, splat_cache, shift_cnt_cache, const_splats, &addr_cache, &expr_cache, u);
            expr_cache.clearRetainingCapacity();
            const val1 = try evalStoreVal(gpa, func, init_bb, loop_bb, m, st, st.val_id, trunc_bits, vec_ty, lanes, vec_cfg, splat_cache, shift_cnt_cache, const_splats, &addr_cache, &expr_cache, u + 1);
            const dst_ptr = try addr_cache.getAddrPtr(gpa, func, init_bb, loop_bb, m, st.addr);
            try emitOneStore(gpa, func, loop_bb, m, st, dst_ptr, val0, chunkByteOff(st.addr, u, lanes));
            try emitOneStore(gpa, func, loop_bb, m, st, dst_ptr, val1, chunkByteOff(st.addr, u + 1, lanes));
            continue;
        }
        expr_cache.clearRetainingCapacity();
        switch (m.kind) {
            .reduction => {
                if (maddwd_dot) |md| {
                    const a_ptr = try addr_cache.getAddrPtr(gpa, func, init_bb, loop_bb, m, md.a_addr);
                    const a_off = chunkByteOff(md.a_addr, u, lanes);
                    const va = try func.appendInst(gpa, loop_bb, .load, vec_ty, .{
                        .load = .{ .ptr = a_ptr, .off = a_off, .flags = MemFlags.fromAlign(1) },
                    });
                    const vb = if (md.a_load == md.b_load) va else blk_b: {
                        const b_ptr = try addr_cache.getAddrPtr(gpa, func, init_bb, loop_bb, m, md.b_addr);
                        const b_off = chunkByteOff(md.b_addr, u, lanes);
                        break :blk_b try func.appendInst(gpa, loop_bb, .load, vec_ty, .{
                            .load = .{ .ptr = b_ptr, .off = b_off, .flags = MemFlags.fromAlign(1) },
                        });
                    };
                    if (md.use_vnni) {
                        v_acc_nexts[u] = try func.appendInst(gpa, loop_bb, .vdp, vec_ty, .{
                            .vfma = .{ .elem = md.elem, .a = va, .b = vb, .c = v_acc_params[u] },
                        });
                    } else {
                        const prod = try func.appendInst(gpa, loop_bb, .vbin, vec_ty, .{
                            .vbin = .{ .op = .maddwd, .elem = .i16, .a = va, .b = vb },
                        });
                        v_acc_nexts[u] = try func.appendInst(gpa, loop_bb, .vbin, vec_ty, .{
                            .vbin = .{ .op = .add, .elem = .i32, .a = v_acc_params[u], .b = prod },
                        });
                    }
                    continue;
                }
                if (dotprod_match) |dp| {
                    const slot = u;
                    const ptr_a = try addr_cache.getAddrPtr(gpa, func, init_bb, loop_bb, m, dp.addr_a);
                    const ptr_b = try addr_cache.getAddrPtr(gpa, func, init_bb, loop_bb, m, dp.addr_b);
                    const va = try func.appendInst(gpa, loop_bb, .load, vec_ty, .{
                        .load = .{ .ptr = ptr_a, .off = chunkByteOff(dp.addr_a, u, lanes), .flags = MemFlags.fromAlign(1) },
                    });
                    const vb = if (UnitStrideAddr.identical(dp.addr_a, dp.addr_b))
                        va
                    else
                        try func.appendInst(gpa, loop_bb, .load, vec_ty, .{
                            .load = .{ .ptr = ptr_b, .off = chunkByteOff(dp.addr_b, u, lanes), .flags = MemFlags.fromAlign(1) },
                        });
                    v_acc_nexts[slot] = try func.appendInst(gpa, loop_bb, .vdot, vec_ty, .{
                        .vdot = .{ .signed = dp.signed, .a = va, .b = vb, .acc = v_acc_params[slot] },
                    });
                } else {
                    for (m.reductions[0..m.num_reductions], 0..) |red, ri| {
                        const slot = ri * @as(usize, uf) + u;
                        const vrhs = try emitVecExpr(gpa, func, init_bb, loop_bb, m, red.rhs_expr, vec_ty, lanes, vec_cfg, splat_cache, shift_cnt_cache, const_splats, &addr_cache, &expr_cache, u);
                        v_acc_nexts[slot] = try func.appendInst(gpa, loop_bb, .vbin, vec_ty, .{
                            .vbin = .{ .op = red.vec_bin_op, .elem = m.vec_elem, .a = v_acc_params[slot], .b = vrhs },
                        });
                    }
                }
            },
            .store_map => {
                // Evaluate ALL store value DAGs (including odd lanes of stride-2 interleaved pairs)
                // before emitting ANY store so shared loads emit once via `expr_cache` and preserve
                // load-before-store intra-iteration ordering.
                var vvals: [MAX_STORES]InstId = undefined;
                var vodd_vals: [MAX_STORES]InstId = @splat(.none);
                for (m.stores[0..m.num_stores], 0..) |st, si| {
                    const trunc_bits = storeImplicitTruncBits(m, st);
                    vvals[si] = try evalStoreVal(gpa, func, init_bb, loop_bb, m, st, st.val_id, trunc_bits, vec_ty, lanes, vec_cfg, splat_cache, shift_cnt_cache, const_splats, &addr_cache, &expr_cache, u);
                    if (st.odd_val_id != .none) {
                        vodd_vals[si] = try evalStoreVal(gpa, func, init_bb, loop_bb, m, st, st.odd_val_id, trunc_bits, vec_ty, lanes, vec_cfg, splat_cache, shift_cnt_cache, const_splats, &addr_cache, &expr_cache, u);
                    }
                }
                for (m.stores[0..m.num_stores], 0..) |st, si| {
                    const dst_ptr = try addr_cache.getAddrPtr(gpa, func, init_bb, loop_bb, m, st.addr);
                    const total_off = chunkByteOff(st.addr, u, lanes);
                    if (st.odd_val_id != .none) {
                        // Stride-2 interleaved 2-store pair: interleave `(even, odd)` at compute
                        // width (commutes bit-exactly with trailing `.vstore_trunc`!) and store
                        // two contiguous halves `[dst + off_lo]` and `[dst + off_lo + lanes * store_eb]`.
                        const v_lo = try func.appendInst(gpa, loop_bb, .vinterleave_lo, vec_ty, .{
                            .vinterleave = .{ .elem = m.vec_elem, .a = vvals[si], .b = vodd_vals[si] },
                        });
                        const v_hi = try func.appendInst(gpa, loop_bb, .vinterleave_hi, vec_ty, .{
                            .vinterleave = .{ .elem = m.vec_elem, .a = vvals[si], .b = vodd_vals[si] },
                        });
                        const half_store_bytes: i32 = @intCast(lanes * st.addr.elem_bytes);
                        try emitOneStore(gpa, func, loop_bb, m, st, dst_ptr, v_lo, total_off);
                        try emitOneStore(gpa, func, loop_bb, m, st, dst_ptr, v_hi, total_off + half_store_bytes);
                    } else {
                        const store_val: InstId = if (st.addr.stride_dir < 0)
                            try func.appendInst(gpa, loop_bb, .vrev, vec_ty, .{ .vrev = .{ .elem = m.vec_elem, .a = vvals[si] } })
                        else
                            vvals[si];
                        try emitOneStore(gpa, func, loop_bb, m, st, dst_ptr, store_val, total_off);
                    }
                }
            },
            .slp_accum => unreachable,
        }
    }

    // Now that all shift constants and base starts have been appended to `init_bb`, emit `init_bb`'s jmp.
    _ = try func.addJmp(gpa, init_bb, loop_bb, init_args.items);

    const v_k_next = try func.appendInst(gpa, loop_bb, .add, ptr_int_ty, .{ .bin = .{ .a = v_k, .b = c_step } });
    const v_cont = try func.appendInst(gpa, loop_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = v_k_next, .b = vec_trips } });

    var back_args: std.ArrayListUnmanaged(InstId) = .empty;
    defer back_args.deinit(gpa);
    try back_args.append(gpa, v_k_next);
    for (v_acc_nexts[0..total_vaccs]) |va| {
        try back_args.append(gpa, va);
    }
    _ = try func.addBrIf(gpa, loop_bb, v_cont, loop_bb, back_args.items, exit_bb, &.{});

    // Inside `exit_bb`: advance primary IV, advance/retreat every pointer IV and auxiliary
    // integer IV by `vec_trips`, horizontally reduce any vector accumulators, and jump to `next_target`.
    var exit_hdr_args: [MAX_HDR_PARAMS]InstId = undefined;
    const num_hdr_params = in_hdr_args.len;
    @memcpy(exit_hdr_args[0..num_hdr_params], in_hdr_args);

    const trips_iv_ty: InstId = if (m.iv_ty == ptr_int_ty)
        vec_trips
    else
        try func.appendInst(gpa, exit_bb, .trunc, m.iv_ty, .{ .un = .{ .a = vec_trips } });
    exit_hdr_args[m.iv_param_idx] = if (m.iv_kind == .countdown_ne_zero)
        try func.appendInst(gpa, exit_bb, .sub, m.iv_ty, .{ .bin = .{ .a = in_hdr_args[m.iv_param_idx], .b = trips_iv_ty } })
    else
        try func.appendInst(gpa, exit_bb, .add, m.iv_ty, .{ .bin = .{ .a = in_hdr_args[m.iv_param_idx], .b = trips_iv_ty } });

    for (m.ptr_ivs[0..m.num_ptr_ivs]) |piv| {
        const abs_stride: u32 = @intCast(@abs(piv.stride_bytes));
        const sh = strideShift(abs_stride);
        const pos_adv: InstId = if (sh == 0) vec_trips else blk: {
            const c_sh = try func.addIconst(gpa, exit_bb, ptr_int_ty, sh);
            break :blk try func.appendInst(gpa, exit_bb, .shl, ptr_int_ty, .{ .bin = .{ .a = vec_trips, .b = c_sh } });
        };
        const byte_adv: InstId = if (piv.stride_bytes >= 0) pos_adv else blk: {
            const c0 = try func.addIconst(gpa, exit_bb, ptr_int_ty, 0);
            break :blk try func.appendInst(gpa, exit_bb, .sub, ptr_int_ty, .{ .bin = .{ .a = c0, .b = pos_adv } });
        };
        exit_hdr_args[piv.param_idx] = try func.appendInst(gpa, exit_bb, .ptr_add, .ptr, .{
            .bin = .{ .a = in_hdr_args[piv.param_idx], .b = byte_adv },
        });
    }

    for (m.aux_int_ivs[0..m.num_aux_int_ivs]) |aux| {
        const trips_aux: InstId = if (aux.ty == ptr_int_ty)
            vec_trips
        else
            try func.appendInst(gpa, exit_bb, .trunc, aux.ty, .{ .un = .{ .a = vec_trips } });
        exit_hdr_args[aux.param_idx] = if (aux.step >= 0)
            try func.appendInst(gpa, exit_bb, .add, aux.ty, .{ .bin = .{ .a = in_hdr_args[aux.param_idx], .b = trips_aux } })
        else
            try func.appendInst(gpa, exit_bb, .sub, aux.ty, .{ .bin = .{ .a = in_hdr_args[aux.param_idx], .b = trips_aux } });
    }

    if (m.kind == .reduction) {
        for (m.reductions[0..m.num_reductions], 0..) |red, ri| {
            const base_slot = ri * @as(usize, uf);
            var combined = v_acc_nexts[base_slot];
            if (uf == 4) {
                const v01 = try func.appendInst(gpa, exit_bb, .vbin, vec_ty, .{
                    .vbin = .{ .op = red.vec_bin_op, .elem = m.vec_elem, .a = v_acc_nexts[base_slot + 0], .b = v_acc_nexts[base_slot + 1] },
                });
                const v23 = try func.appendInst(gpa, exit_bb, .vbin, vec_ty, .{
                    .vbin = .{ .op = red.vec_bin_op, .elem = m.vec_elem, .a = v_acc_nexts[base_slot + 2], .b = v_acc_nexts[base_slot + 3] },
                });
                combined = try func.appendInst(gpa, exit_bb, .vbin, vec_ty, .{
                    .vbin = .{ .op = red.vec_bin_op, .elem = m.vec_elem, .a = v01, .b = v23 },
                });
            } else {
                var k: u32 = 1;
                while (k < uf) : (k += 1) {
                    combined = try func.appendInst(gpa, exit_bb, .vbin, vec_ty, .{
                        .vbin = .{ .op = red.vec_bin_op, .elem = m.vec_elem, .a = combined, .b = v_acc_nexts[base_slot + k] },
                    });
                }
            }
            const hred = try func.appendInst(gpa, exit_bb, .vreduce, m.elem_ty, .{
                .vred = .{ .op = red.vec_red_op, .elem = m.vec_elem, .a = combined },
            });
            exit_hdr_args[red.param_idx] = try emitCombineScalarRed(gpa, func, exit_bb, m.elem_ty, red, in_hdr_args[red.param_idx], hred);
        }
    }

    _ = try func.addJmp(gpa, exit_bb, next_target, exit_hdr_args[0..num_hdr_params]);
}

/// Remaps a cached `InstId` through `replace_map` if present in bounds.
fn remapInstId(replace_map: []const InstId, id: InstId) InstId {
    if (id == .none or id.index() >= replace_map.len) return id;
    return replace_map[id.index()];
}

/// Vectorizes a matched SLP lane-parallel multi-accumulator loop (`kind == .slp_accum`)
/// while preserving the EXACT original trip count and per-lane operation order (100% strict
/// IEEE-754 bit-exact for floating-point accumulators, zero scalar tail required).
fn vectorizeSlpLoop(
    gpa: Allocator,
    func: *Func,
    m: *const MatchedLoop,
    vec_cfg: VecConfig,
    remaining_cands: []MatchedLoop,
    remaining_fast_cands: []FastArmLoop,
    remaining_sentinel_cands: []SentinelScanLoop,
) Allocator.Error!void {
    const ptr_int_ty = func.target.ptrIntType();
    const vec_bytes: u32 = if (vec_cfg.vec_bytes == 64 and m.slp_count >= 64 / m.elem_bytes) 64 else @min(vec_cfg.vec_bytes, 32);
    const vec_ty: ScalarType = if (vec_bytes == 64) .v512 else if (vec_bytes == 32) .v256 else .v128;
    const lanes: u32 = vec_bytes / m.elem_bytes;
    const num_vecs: u32 = @as(u32, m.slp_count) / lanes;
    assert(num_vecs >= 1 and num_vecs <= 4);

    // Snapshot original header params & live exit target/args before creating new blocks.
    // Why we read `live_exit_bb` from `orig_br` instead of `m.exit_bb`: if an earlier loop
    // candidate (`L2`) was processed before this loop (`L1`) and `L1` exited directly into
    // `L2.header`, `L2`'s `redirectOutsidePreds` already retargeted `orig_br` to `L2`'s new
    // entry block (`pack_bb`/`entry_bb`), making cached `m.exit_bb` stale.
    var orig_hdr_params: [1 + MAX_SLP_LANES]InstId = undefined;
    var hdr_param_tys: [1 + MAX_SLP_LANES]ScalarType = undefined;
    const num_hdr_params = func.blockConst(m.header).params.items.len;
    for (func.blockConst(m.header).params.items, 0..) |pid, pi| {
        orig_hdr_params[pi] = pid;
        hdr_param_tys[pi] = func.instConst(pid).ty;
    }

    const orig_term = func.instConst(func.blockConst(m.header).terminator().?);
    const orig_br = func.getBrIf(orig_term.data.br_if.payload);
    const live_exit_bb = if (m.slp_body_on_then) orig_br.else_bb else orig_br.then_bb;
    const orig_exit_range = if (m.slp_body_on_then) orig_br.else_args else orig_br.then_args;
    const orig_exit_args = try gpa.dupe(InstId, func.extraInsts(orig_exit_range));
    defer gpa.free(orig_exit_args);

    // Fast single-IV path for `.iv_plus_k_ule_limit` (`while (i + K <= limit)`):
    // Guard `K <= limit <= M - K` (single unsigned check `(limit -% K) <= M - 2*K`) AND
    // `init_iv <= limit - K` once in `entry_bb`, then run a single-IV bottom-tested
    // `vec_body` comparing `v_iv_next <= limit_adj`!
    //
    // Why this is both faster and 100% wraparound-sound:
    // - Eliminates the 2nd live induction variable `i + K`, the 3-move swap cycle on the
    //   backedge, and the extra unconditional `jmp` (e.g. `dot_f64` shrinks to 6 insns/iter!).
    // - Whenever `limit < K`, `init_iv > limit - K`, or `limit > M - K` (wrapping edge case),
    //   `entry_bb` jumps directly to `m.header` (preserving exact original semantics for all
    //   2^W inputs and avoiding `vzero`/`vzeroupper` when `limit < K`).
    // - On exit from `vec_body`, `v_iv_next` satisfies `limit - K < v_iv_next <= limit <= M - K`,
    //   so `unpack_bb -> m.header(unpacked)` exits `m.header` on the very first check and keeps
    //   `m.header` dominating `live_exit_bb` (zero rewriting of `orig_hdr_params` needed).
    if (m.slp_bound_mode == .iv_plus_k_ule_limit) {
        const entry_bb = try func.addBlock(gpa);
        var entry_params: [1 + MAX_SLP_LANES]InstId = undefined;
        for (0..num_hdr_params) |pi| {
            entry_params[pi] = try func.addBlockParam(gpa, entry_bb, hdr_param_tys[pi]);
        }
        redirectOutsidePreds(func, m.header, m.body, entry_bb);

        const c_step = try func.addIconst(gpa, entry_bb, ptr_int_ty, m.slp_count);
        const limit_val: InstId = if (m.limit_in_header_const) |imm|
            try func.addIconst(gpa, entry_bb, ptr_int_ty, imm)
        else
            m.limit_id;
        const limit_adj = try func.appendInst(gpa, entry_bb, .sub, ptr_int_ty, .{
            .bin = .{ .a = limit_val, .b = c_step },
        });
        const max_u: u64 = if (ptr_int_ty == .i64) std.math.maxInt(u64) else std.math.maxInt(u32);
        const c_max_adj = try func.addIconst(gpa, entry_bb, ptr_int_ty, max_u - 2 * @as(u64, m.slp_count));
        const in_range = try func.appendInst(gpa, entry_bb, .icmp, .i1, .{
            .icmp = .{ .cond = .ule, .a = limit_adj, .b = c_max_adj },
        });
        const init_iv = entry_params[m.iv_param_idx];
        const has_trip = try func.appendInst(gpa, entry_bb, .icmp, .i1, .{
            .icmp = .{ .cond = .ule, .a = init_iv, .b = limit_adj },
        });
        const can_vec = try func.appendInst(gpa, entry_bb, .bit_and, .i1, .{
            .bin = .{ .a = in_range, .b = has_trip },
        });

        const pack_bb = try func.addBlock(gpa);
        const vec_body = try func.addBlock(gpa);
        const unpack_bb = try func.addBlock(gpa);
        _ = try func.addBrIf(gpa, entry_bb, can_vec, pack_bb, &.{}, m.header, entry_params[0..num_hdr_params]);

        var splat_cache: SplatCache = .empty;
        defer splat_cache.deinit(gpa);
        var shift_cnt_cache: SplatCache = .empty;
        defer shift_cnt_cache.deinit(gpa);
        var const_splats: ConstSplatCache = .empty;
        defer const_splats.deinit(gpa);
        try collectSplats(gpa, func, pack_bb, &splat_cache, &shift_cnt_cache, &const_splats, m, m.slp_lanes[0].rhs_expr, vec_ty, vec_cfg);

        var v_inits: [4]InstId = undefined;
        for (0..num_vecs) |g| {
            var acc_v = try func.appendInst(gpa, pack_bb, .vzero, vec_ty, .{ .none = {} });
            for (0..lanes) |l| {
                const lane_info = m.slp_lanes[g * lanes + l];
                const init_scalar = entry_params[lane_info.param_idx];
                acc_v = try func.appendInst(gpa, pack_bb, .vinsert, vec_ty, .{
                    .vinsert = .{ .elem = m.vec_elem, .lane = @intCast(l), .vec = acc_v, .val = init_scalar },
                });
            }
            v_inits[g] = acc_v;
        }

        const v_iv = try func.addBlockParam(gpa, vec_body, ptr_int_ty);
        var v_acc_params: [4]InstId = undefined;
        for (0..num_vecs) |g| {
            v_acc_params[g] = try func.addBlockParam(gpa, vec_body, vec_ty);
        }

        var addr_cache: LoopAddrCache = .{ .v_iv = v_iv, .ptr_int_ty = ptr_int_ty };
        defer addr_cache.deinit(gpa);
        var expr_cache: SplatCache = .empty;
        defer expr_cache.deinit(gpa);

        var v_acc_nexts: [4]InstId = undefined;
        for (0..num_vecs) |g| {
            expr_cache.clearRetainingCapacity();
            const vrhs = try emitVecExpr(gpa, func, pack_bb, vec_body, m, m.slp_lanes[0].rhs_expr, vec_ty, lanes, vec_cfg, &splat_cache, &shift_cnt_cache, &const_splats, &addr_cache, &expr_cache, @intCast(g));
            v_acc_nexts[g] = try func.appendInst(gpa, vec_body, .vbin, vec_ty, .{
                .vbin = .{ .op = m.slp_vec_bin_op, .elem = m.vec_elem, .a = v_acc_params[g], .b = vrhs },
            });
        }
        const v_iv_next = try func.appendInst(gpa, vec_body, .add, ptr_int_ty, .{
            .bin = .{ .a = v_iv, .b = c_step },
        });
        const more = try func.appendInst(gpa, vec_body, .icmp, .i1, .{
            .icmp = .{ .cond = .ule, .a = v_iv_next, .b = limit_adj },
        });

        var next_args: [5]InstId = undefined;
        next_args[0] = v_iv_next;
        for (0..num_vecs) |g| next_args[1 + g] = v_acc_nexts[g];
        _ = try func.addBrIf(gpa, vec_body, more, vec_body, next_args[0 .. 1 + num_vecs], unpack_bb, next_args[0 .. 1 + num_vecs]);

        var pack_args: [5]InstId = undefined;
        pack_args[0] = init_iv;
        for (0..num_vecs) |g| pack_args[1 + g] = v_inits[g];
        _ = try func.addJmp(gpa, pack_bb, vec_body, pack_args[0 .. 1 + num_vecs]);

        const out_iv = try func.addBlockParam(gpa, unpack_bb, ptr_int_ty);
        var out_accs: [4]InstId = undefined;
        for (0..num_vecs) |g| {
            out_accs[g] = try func.addBlockParam(gpa, unpack_bb, vec_ty);
        }
        var unpacked: [1 + MAX_SLP_LANES]InstId = undefined;
        unpacked[m.iv_param_idx] = out_iv;
        for (0..num_vecs) |g| {
            for (0..lanes) |l| {
                const lane_info = m.slp_lanes[g * lanes + l];
                unpacked[lane_info.param_idx] = try func.appendInst(gpa, unpack_bb, .vextract, m.elem_ty, .{
                    .vextract = .{ .elem = m.vec_elem, .lane = @intCast(l), .a = out_accs[g] },
                });
            }
        }
        _ = try func.addJmp(gpa, unpack_bb, m.header, unpacked[0..num_hdr_params]);
        return;
    }

    // 1. `pack_bb`: receive original header params, pack K scalars into `num_vecs` vector accumulators,
    //    and hoist all loop-invariant scalar broadcasts.
    const pack_bb = try func.addBlock(gpa);
    var pack_params: [1 + MAX_SLP_LANES]InstId = undefined;
    for (0..num_hdr_params) |pi| {
        pack_params[pi] = try func.addBlockParam(gpa, pack_bb, hdr_param_tys[pi]);
    }
    redirectOutsidePreds(func, m.header, m.body, pack_bb);

    var splat_cache: SplatCache = .empty;
    defer splat_cache.deinit(gpa);
    var shift_cnt_cache: SplatCache = .empty;
    defer shift_cnt_cache.deinit(gpa);
    var const_splats: ConstSplatCache = .empty;
    defer const_splats.deinit(gpa);
    try collectSplats(gpa, func, pack_bb, &splat_cache, &shift_cnt_cache, &const_splats, m, m.slp_lanes[0].rhs_expr, vec_ty, vec_cfg);

    var v_inits: [4]InstId = undefined;
    for (0..num_vecs) |g| {
        var acc_v = try func.appendInst(gpa, pack_bb, .vzero, vec_ty, .{ .none = {} });
        for (0..lanes) |l| {
            const lane_info = m.slp_lanes[g * lanes + l];
            const init_scalar = pack_params[lane_info.param_idx];
            acc_v = try func.appendInst(gpa, pack_bb, .vinsert, vec_ty, .{
                .vinsert = .{ .elem = m.vec_elem, .lane = @intCast(l), .vec = acc_v, .val = init_scalar },
            });
        }
        v_inits[g] = acc_v;
    }
    const c_step = try func.addIconst(gpa, pack_bb, ptr_int_ty, m.slp_count);
    const limit_val: InstId = if (m.limit_in_header_const) |imm|
        try func.addIconst(gpa, pack_bb, ptr_int_ty, imm)
    else
        m.limit_id;

    // 2. `vec_hdr`, `vec_body`, `unpack_bb`.
    const vec_hdr = try func.addBlock(gpa);
    const vec_body = try func.addBlock(gpa);
    const unpack_bb = try func.addBlock(gpa);

    const v_iv = try func.addBlockParam(gpa, vec_hdr, ptr_int_ty);
    var v_acc_params: [4]InstId = undefined;
    for (0..num_vecs) |g| {
        v_acc_params[g] = try func.addBlockParam(gpa, vec_hdr, vec_ty);
    }

    // Build `vec_hdr` condition for `.iv_ult_limit` (`.iv_plus_k_ule_limit` returned above).
    assert(m.slp_bound_mode == .iv_ult_limit);
    const hdr_cond = try func.appendInst(gpa, vec_hdr, .icmp, .i1, .{
        .icmp = .{ .cond = .ult, .a = v_iv, .b = limit_val },
    });
    _ = try func.addBrIf(gpa, vec_hdr, hdr_cond, vec_body, &.{}, unpack_bb, &.{});

    // 3. `vec_body`: execute lane-parallel vector updates for each vector group `0..num_vecs-1`.
    var addr_cache: LoopAddrCache = .{ .v_iv = v_iv, .ptr_int_ty = ptr_int_ty };
    defer addr_cache.deinit(gpa);
    var expr_cache: SplatCache = .empty;
    defer expr_cache.deinit(gpa);

    var v_acc_nexts: [4]InstId = undefined;
    for (0..num_vecs) |g| {
        expr_cache.clearRetainingCapacity();
        const vrhs = try emitVecExpr(gpa, func, pack_bb, vec_body, m, m.slp_lanes[0].rhs_expr, vec_ty, lanes, vec_cfg, &splat_cache, &shift_cnt_cache, &const_splats, &addr_cache, &expr_cache, @intCast(g));
        v_acc_nexts[g] = try func.appendInst(gpa, vec_body, .vbin, vec_ty, .{
            .vbin = .{ .op = m.slp_vec_bin_op, .elem = m.vec_elem, .a = v_acc_params[g], .b = vrhs },
        });
    }
    const v_iv_next = try func.appendInst(gpa, vec_body, .add, ptr_int_ty, .{ .bin = .{ .a = v_iv, .b = c_step } });

    var back_args: [5]InstId = undefined;
    back_args[0] = v_iv_next;
    for (0..num_vecs) |g| back_args[1 + g] = v_acc_nexts[g];
    _ = try func.addJmp(gpa, vec_body, vec_hdr, back_args[0 .. 1 + num_vecs]);

    // Finish `pack_bb` terminator now that all shift constants are appended to `pack_bb`.
    var pack_args: [5]InstId = undefined;
    pack_args[0] = pack_params[m.iv_param_idx];
    for (0..num_vecs) |g| pack_args[1 + g] = v_inits[g];
    _ = try func.addJmp(gpa, pack_bb, vec_hdr, pack_args[0 .. 1 + num_vecs]);

    // 4. `unpack_bb`: extract every scalar accumulator lane back out and forward to `m.exit_bb`.
    var unpacked: [1 + MAX_SLP_LANES]InstId = undefined;
    unpacked[m.iv_param_idx] = v_iv;
    for (0..num_vecs) |g| {
        for (0..lanes) |l| {
            const lane_info = m.slp_lanes[g * lanes + l];
            unpacked[lane_info.param_idx] = try func.appendInst(gpa, unpack_bb, .vextract, m.elem_ty, .{
                .vextract = .{ .elem = m.vec_elem, .lane = @intCast(l), .a = v_acc_params[g] },
            });
        }
    }

    // Map original `exit_args` (replacing any references to `orig_hdr_params` with `unpacked`).
    const mapped_exit_args = try gpa.alloc(InstId, orig_exit_args.len);
    defer gpa.free(mapped_exit_args);
    for (orig_exit_args, 0..) |ea, idx| {
        var repl = ea;
        for (0..num_hdr_params) |pi| {
            if (ea == orig_hdr_params[pi]) {
                repl = unpacked[pi];
                break;
            }
        }
        mapped_exit_args[idx] = repl;
    }
    _ = try func.addJmp(gpa, unpack_bb, live_exit_bb, mapped_exit_args);

    // If `m.exit_bb` had `m.header` as its sole predecessor, rewrite any direct outside-loop
    // references to `orig_hdr_params` across the function to use `unpacked` instead, and update
    // cached external-value `InstId`s on remaining pre-matched candidates so subsequent loops
    // don't emit references to the now-dead original header block params.
    if (m.exit_unique_pred) {
        const replace_map = try gpa.alloc(InstId, func.insts.items.len);
        defer gpa.free(replace_map);
        for (replace_map, 0..) |*slot, i| slot.* = InstId.fromIndex(@intCast(i));
        for (0..num_hdr_params) |pi| {
            replace_map[orig_hdr_params[pi].index()] = unpacked[pi];
        }
        for (func.blocks.items, 0..) |*blk, bi| {
            const bid = BlockId.fromIndex(@intCast(bi));
            if (bid == m.header or bid == m.body or bid == pack_bb or bid == vec_hdr or bid == vec_body or bid == unpack_bb) {
                continue;
            }
            for (blk.insts.items) |iid| {
                simplify_cfg.rewriteOperands(func, iid, replace_map);
            }
        }
        for (remaining_cands) |*rc| {
            rc.limit_id = remapInstId(replace_map, rc.limit_id);
            for (rc.hoisted_ptr_loads[0..rc.num_hoisted_ptr_loads]) |*hpl| {
                hpl.table_ptr = remapInstId(replace_map, hpl.table_ptr);
            }
            for (rc.rev_sub_guards[0..rc.num_rev_sub_guards]) |*rg| {
                rg.inv_id = remapInstId(replace_map, rg.inv_id);
            }
            for (rc.stores[0..rc.num_stores]) |*st| {
                st.val_id = remapInstId(replace_map, st.val_id);
                if (st.odd_val_id != .none) {
                    st.odd_val_id = remapInstId(replace_map, st.odd_val_id);
                }
                if (st.sat_narrow) |*sn| {
                    sn.a.id = remapInstId(replace_map, sn.a.id);
                    sn.b.id = remapInstId(replace_map, sn.b.id);
                    if (sn.a.ext_id != .none) sn.a.ext_id = remapInstId(replace_map, sn.a.ext_id);
                    if (sn.b.ext_id != .none) sn.b.ext_id = remapInstId(replace_map, sn.b.ext_id);
                }
                if (st.addr.kind != .ptr_iv and st.addr.hoisted_ptr_idx == null) {
                    st.addr.base = remapInstId(replace_map, st.addr.base);
                }
                if (st.addr.rev_base != .none) {
                    st.addr.rev_base = remapInstId(replace_map, st.addr.rev_base);
                }
            }
            for (rc.load_bases[0..rc.num_load_bases]) |*lb| {
                if (lb.kind != .ptr_iv and lb.hoisted_ptr_idx == null) {
                    lb.base = remapInstId(replace_map, lb.base);
                }
                if (lb.rev_base != .none) {
                    lb.rev_base = remapInstId(replace_map, lb.rev_base);
                }
            }
            for (rc.visited_load_addrs[0..rc.num_visited_loads]) |*vla| {
                if (vla.kind != .ptr_iv and vla.hoisted_ptr_idx == null) {
                    vla.base = remapInstId(replace_map, vla.base);
                }
                if (vla.rev_base != .none) {
                    vla.rev_base = remapInstId(replace_map, vla.rev_base);
                }
            }
            for (rc.reductions[0..rc.num_reductions]) |*red| {
                red.rhs_expr = remapInstId(replace_map, red.rhs_expr);
            }
            for (rc.slp_lanes[0..rc.slp_count]) |*sl| {
                sl.rhs_expr = remapInstId(replace_map, sl.rhs_expr);
            }
        }
        for (remaining_fast_cands) |*fm| {
            fm.base_ptr = remapInstId(replace_map, fm.base_ptr);
            fm.limit_id = remapInstId(replace_map, fm.limit_id);
            for (fm.exit_args[0..fm.num_exit_args]) |*ea| {
                switch (ea.*) {
                    .invariant => |inv| ea.* = .{ .invariant = remapInstId(replace_map, inv) },
                    else => {},
                }
            }
        }
        for (remaining_sentinel_cands) |*sm| {
            sm.base_ptr = remapInstId(replace_map, sm.base_ptr);
            sm.sentinel_val = remapInstId(replace_map, sm.sentinel_val);
            for (sm.exit_args[0..sm.num_exit_args]) |*ea| {
                switch (ea.*) {
                    .invariant => |inv| ea.* = .{ .invariant = remapInstId(replace_map, inv) },
                    else => {},
                }
            }
        }
    }
}

/// Returns true iff `store_base` and `load_base` derive from statically disjoint underlying
/// memory objects across ALL loop offsets and trip counts (so no runtime overlap guard is needed).
///
/// Why the explicit `!oa.base.eql(ob.base)` check is mandatory: two accesses sharing the same
/// base object at different constant offsets (e.g. `dst[i] = dst[i + 1] + 1`) are disjoint for a
/// single element but overlap across iterations and MUST keep the runtime overlap guard.
fn isStoreLoadPairDisjoint(aa: *const licm.AliasCtx, store_base: InstId, load_base: InstId) bool {
    if (store_base.index() >= aa.origins.len or load_base.index() >= aa.origins.len) return false;
    const oa = aa.origins[store_base.index()];
    const ob = aa.origins[load_base.index()];
    if (oa.base.eql(ob.base)) return false;
    if (aa.isConstRoPtr(load_base)) return true;
    return !aa.mayAlias(store_base, 0, 1, load_base, 0, 1);
}

/// Returns true iff two mutable store bases derive from statically disjoint underlying
/// memory objects across all loop offsets and trip counts.
fn isStorePairDisjoint(aa: *const licm.AliasCtx, a_base: InstId, b_base: InstId) bool {
    if (a_base.index() >= aa.origins.len or b_base.index() >= aa.origins.len) return false;
    const oa = aa.origins[a_base.index()];
    const ob = aa.origins[b_base.index()];
    if (oa.base.eql(ob.base)) return false;
    return !aa.mayAlias(a_base, 0, 1, b_base, 0, 1);
}

/// Emits the lowest byte address touched by `addr` across `rem` iterations (`t = 0..rem-1`)
/// as an unsigned `ptr_int_ty` integer (for wrap-free runtime alias checking):
///   - Forward (`stride_dir == 1`): `lo = p_start + const_off`, spanning `[lo, lo + rem * eb)`.
///   - Reverse (`stride_dir == -1`): `lo = (p_start + const_off) - (rem - 1) * eb`, spanning
///     `[lo, p_start + const_off + eb)` (exact length `rem * eb`).
fn emitAddrRangeLoInt(
    gpa: Allocator,
    func: *Func,
    bb: BlockId,
    m: *const MatchedLoop,
    addr: UnitStrideAddr,
    iv_in_wide: InstId,
    rem_m1: InstId,
    entry_params: []const InstId,
    hoisted_ptrs: []const InstId,
    ptr_int_ty: ScalarType,
) Allocator.Error!InstId {
    const start_ptr = try emitAddrStartPtr(gpa, func, bb, m, addr, iv_in_wide, entry_params, hoisted_ptrs, ptr_int_ty);
    var lo_int = try func.appendInst(gpa, bb, .ptr_to_int, ptr_int_ty, .{ .un = .{ .a = start_ptr } });
    if (addr.const_off != 0) {
        const off_u: u64 = @bitCast(@as(i64, addr.const_off));
        const mask: u64 = if (ptr_int_ty == .i64) std.math.maxInt(u64) else std.math.maxInt(u32);
        const c_off = try func.addIconst(gpa, bb, ptr_int_ty, off_u & mask);
        lo_int = try func.appendInst(gpa, bb, .add, ptr_int_ty, .{ .bin = .{ .a = lo_int, .b = c_off } });
    }
    if (addr.stride_dir < 0) {
        const sh = elemShift(addr.elem_bytes);
        const back_span: InstId = if (sh == 0) rem_m1 else blk: {
            const c_sh = try func.addIconst(gpa, bb, ptr_int_ty, sh);
            break :blk try func.appendInst(gpa, bb, .shl, ptr_int_ty, .{ .bin = .{ .a = rem_m1, .b = c_sh } });
        };
        lo_int = try func.appendInst(gpa, bb, .sub, ptr_int_ty, .{ .bin = .{ .a = lo_int, .b = back_span } });
    }
    return lo_int;
}

/// Returns true iff `addr` has a statically known, loop-invariant base object eligible for
/// alias-analysis elision (excludes pointer IVs and loop-body hoisted pointer-table loads).
fn isStaticAliasBase(addr: UnitStrideAddr) bool {
    return addr.kind != .ptr_iv and addr.hoisted_ptr_idx == null;
}

/// Emits wrap-free range disjointness check between `[a_start, a_start + a_len)` and
/// `[b_start, b_start + b_len)`:
///   `(b_start -% a_start >= a_len) && (a_start -% b_start >= b_len)`,
/// optionally allowing exact in-place equality `a_start == b_start` when `allow_same` is true.
fn emitWrapFreeNoOverlap(
    gpa: Allocator,
    func: *Func,
    bb: BlockId,
    ptr_int_ty: ScalarType,
    a_start: InstId,
    a_len: InstId,
    b_start: InstId,
    b_len: InstId,
    allow_same: bool,
) Allocator.Error!InstId {
    const d1 = try func.appendInst(gpa, bb, .sub, ptr_int_ty, .{ .bin = .{ .a = b_start, .b = a_start } });
    const d2 = try func.appendInst(gpa, bb, .sub, ptr_int_ty, .{ .bin = .{ .a = a_start, .b = b_start } });
    const ok1 = try func.appendInst(gpa, bb, .icmp, .i1, .{ .icmp = .{ .cond = .uge, .a = d1, .b = a_len } });
    const ok2 = try func.appendInst(gpa, bb, .icmp, .i1, .{ .icmp = .{ .cond = .uge, .a = d2, .b = b_len } });
    const disj = try func.appendInst(gpa, bb, .bit_and, .i1, .{ .bin = .{ .a = ok1, .b = ok2 } });
    if (allow_same) {
        const same = try func.appendInst(gpa, bb, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = a_start, .b = b_start } });
        return try func.appendInst(gpa, bb, .bit_or, .i1, .{ .bin = .{ .a = same, .b = disj } });
    }
    return disj;
}

fn vectorizeLoop(
    gpa: Allocator,
    func: *Func,
    m: *const MatchedLoop,
    vec_cfg: VecConfig,
    aa_opt: ?*const licm.AliasCtx,
    stats: *Stats,
) Allocator.Error!void {
    const ptr_int_ty = func.target.ptrIntType();
    // For constant small-bound loops whose bound fits cleanly in a 128-bit vector
    // (e.g. `4x4` video blocks with `limit == 4` on `i32`), step down from `v256` to `v128`
    // so they vectorize into a single 128-bit SIMD pass instead of missing the 8-lane threshold.
    const maddwd_dot = matchMaddwdDot(func, m, vec_cfg);
    const step_elem_bytes: u32 = if (maddwd_dot) |md| md.elem.byteSize() else m.elem_bytes;
    const known_limit_const: ?u64 = m.limit_in_header_const orelse getConstInt(func, m.limit_id);
    // Cap `.v512` to `.v256` when the loop uses reverse-stride (`.vrev`) or stride-2
    // interleaved stores (`.vinterleave`), which stay 128/256-bit.
    var needs_max_256 = false;
    if (vec_cfg.vec_bytes == 64) {
        for (m.stores[0..m.num_stores]) |st| {
            if (st.addr.stride_dir < 0 or st.addr.stride_mult > 1) needs_max_256 = true;
        }
        for (m.load_bases[0..m.num_load_bases]) |lb| {
            if (lb.stride_dir < 0 or lb.stride_mult > 1) needs_max_256 = true;
        }
    }
    const max_vec_bytes: u32 = if (needs_max_256) 32 else vec_cfg.vec_bytes;
    const vec_bytes: u32 = blk_vb: {
        if (max_vec_bytes >= 32 and m.iv_kind != .countdown_ne_zero) {
            if (known_limit_const) |lc| {
                const lanes_128 = 16 / step_elem_bytes;
                const lanes_256 = 32 / step_elem_bytes;
                const lanes_512 = 64 / step_elem_bytes;
                if (max_vec_bytes == 64 and lc < lanes_512) {
                    if (lanes_256 >= 2 and lc >= lanes_256) break :blk_vb 32;
                    if (lanes_128 >= 2 and lc >= lanes_128) break :blk_vb 16;
                } else if (max_vec_bytes == 32 and lanes_128 >= 2 and lc >= lanes_128 and lc < lanes_256) {
                    break :blk_vb 16;
                }
            }
        }
        break :blk_vb max_vec_bytes;
    };
    const vec_ty: ScalarType = if (vec_bytes == 64) .v512 else if (vec_bytes == 32) .v256 else .v128;
    const dotprod_match = matchDotProdReduction(func, m, vec_cfg, vec_bytes);
    const lanes: u32 = if (dotprod_match != null) 16 else vec_bytes / step_elem_bytes;
    assert(lanes >= 2 and std.math.isPowerOfTwo(lanes));

    // Snapshot original header param types before adding blocks (realloc-safe!).
    var hdr_param_tys: [MAX_HDR_PARAMS]ScalarType = undefined;
    const num_hdr_params = func.blockConst(m.header).params.items.len;
    assert(num_hdr_params <= MAX_HDR_PARAMS);
    for (func.blockConst(m.header).params.items, 0..) |pid, pi| {
        hdr_param_tys[pi] = func.instConst(pid).ty;
    }

    // 1. Create `vec_entry` with the exact same params as `header` and redirect outside preds.
    const vec_entry = try func.addBlock(gpa);
    var entry_params: [MAX_HDR_PARAMS]InstId = undefined;
    for (0..num_hdr_params) |pi| {
        entry_params[pi] = try func.addBlockParam(gpa, vec_entry, hdr_param_tys[pi]);
    }
    redirectOutsidePreds(func, m.header, m.body, vec_entry);

    const iv_in = entry_params[m.iv_param_idx];
    const limit_val: InstId = if (m.limit_in_header_const) |imm|
        try func.addIconst(gpa, vec_entry, m.iv_ty, imm)
    else
        m.limit_id;

    // 2. `vec_entry`: guard positive trip count (plus non-negative IV when signed `i32` uses `zext`,
    //    `iv_in != INT32_MIN` when signed `i32` uses `sext(-iv)`, or `cnt >s 0` for `i32` countdowns).
    const vec_check = try func.addBlock(gpa);
    var has_trips: InstId = switch (m.iv_kind) {
        .unsigned_lt => try func.appendInst(gpa, vec_entry, .icmp, .i1, .{
            .icmp = .{ .cond = .ult, .a = iv_in, .b = limit_val },
        }),
        .signed_lt => try func.appendInst(gpa, vec_entry, .icmp, .i1, .{
            .icmp = .{ .cond = .slt, .a = iv_in, .b = limit_val },
        }),
        .countdown_ne_zero => blk: {
            const c0 = try func.addIconst(gpa, vec_entry, m.iv_ty, 0);
            const cond_op: ICmpCond = if (m.iv_ty != ptr_int_ty) .sgt else .ne;
            break :blk try func.appendInst(gpa, vec_entry, .icmp, .i1, .{
                .icmp = .{ .cond = cond_op, .a = iv_in, .b = c0 },
            });
        },
    };
    if (m.needs_nonneg_iv) {
        assert(m.iv_kind == .signed_lt);
        const c0 = try func.addIconst(gpa, vec_entry, m.iv_ty, 0);
        const nonneg = try func.appendInst(gpa, vec_entry, .icmp, .i1, .{
            .icmp = .{ .cond = .sge, .a = iv_in, .b = c0 },
        });
        has_trips = try func.appendInst(gpa, vec_entry, .bit_and, .i1, .{
            .bin = .{ .a = has_trips, .b = nonneg },
        });
    }
    if (m.needs_not_i32_min) {
        assert(m.iv_kind == .signed_lt and m.iv_ty == .i32);
        const c_i32_min = try func.addIconst(gpa, vec_entry, .i32, 0x8000_0000);
        const not_min = try func.appendInst(gpa, vec_entry, .icmp, .i1, .{
            .icmp = .{ .cond = .ne, .a = iv_in, .b = c_i32_min },
        });
        has_trips = try func.appendInst(gpa, vec_entry, .bit_and, .i1, .{
            .bin = .{ .a = has_trips, .b = not_min },
        });
    }
    _ = try func.addBrIf(gpa, vec_entry, has_trips, vec_check, &.{}, m.header, entry_params[0..num_hdr_params]);

    // 3. `vec_check`: compute exact unsigned trip count `rem` in `ptr_int_ty`, verify `rem >= lanes`
    //    and any `i32` aux-IV / reverse-sub non-wrap guards, then hoist pointer-table loads (if any)
    //    and run deduplicated wrap-free runtime alias guards for all store/load/table pairs.
    const vec_pre = try func.addBlock(gpa);
    var iv_wide: InstId = .none;
    var limit_wide: InstId = .none;
    const rem: InstId = switch (m.iv_kind) {
        .unsigned_lt => blk: {
            iv_wide = if (m.iv_ty == ptr_int_ty) iv_in else try func.appendInst(gpa, vec_check, .zext, ptr_int_ty, .{ .un = .{ .a = iv_in } });
            limit_wide = if (m.iv_ty == ptr_int_ty) limit_val else try func.appendInst(gpa, vec_check, .zext, ptr_int_ty, .{ .un = .{ .a = limit_val } });
            break :blk try func.appendInst(gpa, vec_check, .sub, ptr_int_ty, .{ .bin = .{ .a = limit_wide, .b = iv_wide } });
        },
        .signed_lt => blk: {
            // In two's-complement arithmetic, for ANY signed `iv_s < limit_s`, modular subtraction
            // `limit_s -% iv_s` yields the exact unsigned trip count in `[1, 2^W - 1]` with zero overflow.
            iv_wide = if (m.iv_ty == ptr_int_ty) iv_in else try func.appendInst(gpa, vec_check, .sext, ptr_int_ty, .{ .un = .{ .a = iv_in } });
            limit_wide = if (m.iv_ty == ptr_int_ty) limit_val else try func.appendInst(gpa, vec_check, .sext, ptr_int_ty, .{ .un = .{ .a = limit_val } });
            break :blk try func.appendInst(gpa, vec_check, .sub, ptr_int_ty, .{ .bin = .{ .a = limit_wide, .b = iv_wide } });
        },
        .countdown_ne_zero => blk: {
            // `iv_in >s 0` (for `i32`) or `iv_in != 0` (for `ptr_int_ty`) was proven in `vec_entry`.
            iv_wide = try func.addIconst(gpa, vec_check, ptr_int_ty, 0);
            break :blk if (m.iv_ty == ptr_int_ty) iv_in else try func.appendInst(gpa, vec_check, .zext, ptr_int_ty, .{ .un = .{ .a = iv_in } });
        },
    };
    const c_lanes = try func.addIconst(gpa, vec_check, ptr_int_ty, lanes);
    var go_vec = try func.appendInst(gpa, vec_check, .icmp, .i1, .{ .icmp = .{ .cond = .uge, .a = rem, .b = c_lanes } });

    // Compute `rem_m1 = rem - 1` (guaranteed `rem >= 1` because `vec_entry` checked `has_trips`).
    const c_one = try func.addIconst(gpa, vec_check, ptr_int_ty, 1);
    const rem_m1 = try func.appendInst(gpa, vec_check, .sub, ptr_int_ty, .{ .bin = .{ .a = rem, .b = c_one } });

    // Guard `i32` auxiliary integer IVs against 32-bit signed/unsigned wrap across `0..rem-1`.
    for (m.aux_int_ivs[0..m.num_aux_int_ivs]) |aux| {
        if (aux.ty == ptr_int_ty) continue;
        const aux_in = entry_params[aux.param_idx];
        if (aux.used_sext) {
            const aux_s = try func.appendInst(gpa, vec_check, .sext, ptr_int_ty, .{ .un = .{ .a = aux_in } });
            const headroom: InstId = if (aux.step < 0) blk: {
                // Distance above `INT32_MIN`: `sext(aux_in) - (-2^31) == sext(aux_in) + 0x8000_0000`.
                const c_bias = try func.addIconst(gpa, vec_check, ptr_int_ty, 0x8000_0000);
                break :blk try func.appendInst(gpa, vec_check, .add, ptr_int_ty, .{ .bin = .{ .a = aux_s, .b = c_bias } });
            } else blk: {
                // Distance below `INT32_MAX`: `0x7fff_ffff - sext(aux_in)`.
                const c_max32 = try func.addIconst(gpa, vec_check, ptr_int_ty, 0x7fff_ffff);
                break :blk try func.appendInst(gpa, vec_check, .sub, ptr_int_ty, .{ .bin = .{ .a = c_max32, .b = aux_s } });
            };
            const ok = try func.appendInst(gpa, vec_check, .icmp, .i1, .{ .icmp = .{ .cond = .uge, .a = headroom, .b = rem_m1 } });
            go_vec = try func.appendInst(gpa, vec_check, .bit_and, .i1, .{ .bin = .{ .a = go_vec, .b = ok } });
        }
        if (aux.used_zext) {
            const aux_u = try func.appendInst(gpa, vec_check, .zext, ptr_int_ty, .{ .un = .{ .a = aux_in } });
            const headroom: InstId = if (aux.step < 0) aux_u else blk: {
                const c_u32_max = try func.addIconst(gpa, vec_check, ptr_int_ty, 0xffff_ffff);
                break :blk try func.appendInst(gpa, vec_check, .sub, ptr_int_ty, .{ .bin = .{ .a = c_u32_max, .b = aux_u } });
            };
            const ok = try func.appendInst(gpa, vec_check, .icmp, .i1, .{ .icmp = .{ .cond = .uge, .a = headroom, .b = rem_m1 } });
            go_vec = try func.appendInst(gpa, vec_check, .bit_and, .i1, .{ .bin = .{ .a = go_vec, .b = ok } });
        }
    }

    // Guard `i32` reverse subtractions `sub(inv, iv)` widened via `sext`/`zext` against 32-bit wrap.
    for (m.rev_sub_guards[0..m.num_rev_sub_guards]) |rg| {
        if (rg.is_zext) {
            // `zext(inv -% (iv_in + k)) == zext(inv -% iv_in) - k` for all `k in 0..rem-1`
            // iff `zext(inv -% iv_in) >=u (rem - 1)`.
            const diff32 = try func.appendInst(gpa, vec_check, .sub, .i32, .{ .bin = .{ .a = rg.inv_id, .b = iv_in } });
            const d0 = try func.appendInst(gpa, vec_check, .zext, ptr_int_ty, .{ .un = .{ .a = diff32 } });
            const ok = try func.appendInst(gpa, vec_check, .icmp, .i1, .{ .icmp = .{ .cond = .uge, .a = d0, .b = rem_m1 } });
            go_vec = try func.appendInst(gpa, vec_check, .bit_and, .i1, .{ .bin = .{ .a = go_vec, .b = ok } });
        } else {
            // `sext(inv -% (iv_in + k)) == sext(inv) - sext(iv_in) - k` for all `k in 0..rem-1`
            // iff both endpoints `hi_val = sext(inv) - sext(iv_in)` and `lo_val = hi_val - (rem - 1)`
            // lie inside `[INT32_MIN, INT32_MAX]`.
            const inv_s = try func.appendInst(gpa, vec_check, .sext, ptr_int_ty, .{ .un = .{ .a = rg.inv_id } });
            const hi_val = try func.appendInst(gpa, vec_check, .sub, ptr_int_ty, .{ .bin = .{ .a = inv_s, .b = iv_wide } });
            const lo_val = try func.appendInst(gpa, vec_check, .sub, ptr_int_ty, .{ .bin = .{ .a = hi_val, .b = rem_m1 } });
            const c_bias = try func.addIconst(gpa, vec_check, ptr_int_ty, 0x8000_0000);
            const c_u32_max = try func.addIconst(gpa, vec_check, ptr_int_ty, 0xffff_ffff);
            const hi_sh = try func.appendInst(gpa, vec_check, .add, ptr_int_ty, .{ .bin = .{ .a = hi_val, .b = c_bias } });
            const lo_sh = try func.appendInst(gpa, vec_check, .add, ptr_int_ty, .{ .bin = .{ .a = lo_val, .b = c_bias } });
            const hi_ok = try func.appendInst(gpa, vec_check, .icmp, .i1, .{ .icmp = .{ .cond = .ule, .a = hi_sh, .b = c_u32_max } });
            const lo_ok = try func.appendInst(gpa, vec_check, .icmp, .i1, .{ .icmp = .{ .cond = .ule, .a = lo_sh, .b = c_u32_max } });
            const both_ok = try func.appendInst(gpa, vec_check, .bit_and, .i1, .{ .bin = .{ .a = hi_ok, .b = lo_ok } });
            go_vec = try func.appendInst(gpa, vec_check, .bit_and, .i1, .{ .bin = .{ .a = go_vec, .b = both_ok } });
        }
    }

    // When loop-invariant pointer-table loads must be hoisted, split out `vec_alias` after the
    // `rem >= lanes` check so short loops (`rem < lanes`) skip pointer-table loads completely.
    var alias_bb = vec_check;
    var alias_cond = go_vec;
    var hoisted_ptrs: [MAX_HOISTED_PTR_LOADS]InstId = @splat(.none);
    if (m.num_hoisted_ptr_loads > 0) {
        const vec_alias = try func.addBlock(gpa);
        _ = try func.addBrIf(gpa, vec_check, go_vec, vec_alias, &.{}, m.header, entry_params[0..num_hdr_params]);
        alias_bb = vec_alias;
        alias_cond = try func.addIconst(gpa, vec_alias, .i1, 1);
        for (m.hoisted_ptr_loads[0..m.num_hoisted_ptr_loads], 0..) |hpl, hi| {
            hoisted_ptrs[hi] = try func.appendInst(gpa, vec_alias, .load, .ptr, .{
                .load = .{ .ptr = hpl.table_ptr, .off = hpl.table_off, .flags = hpl.flags },
            });
        }
    }

    if (m.kind == .store_map) {
        // Determine whether any (store_i, store_k), (store_i, load_j), or (store_i, hoisted_table_k)
        // pair requires a runtime overlap guard.
        var need_alias_check = m.num_hoisted_ptr_loads > 0;
        for (0..m.num_stores) |si| {
            const sa = m.stores[si].addr;
            for (si + 1..m.num_stores) |sk| {
                const sb = m.stores[sk].addr;
                if (isStaticAliasBase(sa) and isStaticAliasBase(sb)) {
                    if (aa_opt) |aa| {
                        if (isStorePairDisjoint(aa, sa.base, sb.base)) {
                            stats.alias_checks_elided += 1;
                            continue;
                        }
                    }
                }
                need_alias_check = true;
            }
            for (m.load_bases[0..m.num_load_bases]) |lb| {
                if (UnitStrideAddr.identical(sa, lb)) continue;
                var covered_by_store_pair = false;
                for (0..m.num_stores) |sk| {
                    if (sk != si and UnitStrideAddr.identical(m.stores[sk].addr, lb)) {
                        covered_by_store_pair = true;
                        break;
                    }
                }
                if (covered_by_store_pair) continue;
                if (isStaticAliasBase(sa) and isStaticAliasBase(lb)) {
                    if (aa_opt) |aa| {
                        if (isStoreLoadPairDisjoint(aa, sa.base, lb.base)) {
                            stats.alias_checks_elided += 1;
                            continue;
                        }
                    }
                }
                need_alias_check = true;
            }
        }

        if (need_alias_check) {
            // Bound `rem <= max_safe_trips` so `byte_len = rem * stride_bytes` (up to `rem * 16`)
            // cannot overflow `ptr_int_ty` or exceed half the address space.
            const max_trips: u64 = if (ptr_int_ty == .i64) (@as(u64, 1) << 56) else (@as(u64, 1) << 27);
            const c_max = try func.addIconst(gpa, alias_bb, ptr_int_ty, max_trips);
            const safe_len = try func.appendInst(gpa, alias_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ule, .a = rem, .b = c_max } });
            alias_cond = try func.appendInst(gpa, alias_bb, .bit_and, .i1, .{ .bin = .{ .a = alias_cond, .b = safe_len } });

            // Cache `rem << shift` for each per-iteration byte stride (`1, 2, 4, 8, 16`).
            var rem_lens: [5]InstId = .{ rem, .none, .none, .none, .none };
            const getRemLen = struct {
                fn get(g: Allocator, f: *Func, b: BlockId, r: InstId, pty: ScalarType, cache: *[5]InstId, stride_b: u32) Allocator.Error!InstId {
                    const sh = strideShift(stride_b);
                    if (cache[sh] != .none) return cache[sh];
                    const c_sh = try f.addIconst(g, b, pty, sh);
                    cache[sh] = try f.appendInst(g, b, .shl, pty, .{ .bin = .{ .a = r, .b = c_sh } });
                    return cache[sh];
                }
            }.get;

            // Materialize lowest touched byte address & span (`rem * elem_bytes * stride_mult`) for each store once.
            var store_los: [MAX_STORES]InstId = undefined;
            var store_lens: [MAX_STORES]InstId = undefined;
            for (0..m.num_stores) |si| {
                const sa = m.stores[si].addr;
                store_los[si] = try emitAddrRangeLoInt(gpa, func, alias_bb, m, sa, iv_wide, rem_m1, entry_params[0..num_hdr_params], hoisted_ptrs[0..m.num_hoisted_ptr_loads], ptr_int_ty);
                store_lens[si] = try getRemLen(gpa, func, alias_bb, rem, ptr_int_ty, &rem_lens, sa.strideBytes());
            }

            // 3a. Strict disjointness for every (store_i, store_k) pair (`i < k`).
            for (0..m.num_stores) |si| {
                const sa = m.stores[si].addr;
                for (si + 1..m.num_stores) |sk| {
                    const sb = m.stores[sk].addr;
                    if (isStaticAliasBase(sa) and isStaticAliasBase(sb)) {
                        if (aa_opt) |aa| {
                            if (isStorePairDisjoint(aa, sa.base, sb.base)) continue;
                        }
                    }
                    const pair_ok = try emitWrapFreeNoOverlap(gpa, func, alias_bb, ptr_int_ty, store_los[si], store_lens[si], store_los[sk], store_lens[sk], false);
                    alias_cond = try func.appendInst(gpa, alias_bb, .bit_and, .i1, .{ .bin = .{ .a = alias_cond, .b = pair_ok } });
                }
            }

            // 3b. No-overlap (or exact same-width & same-direction in-place) for every uncovered (store_i, load_j) pair.
            // CRITICAL: mixed forward/reverse directions (`sa.stride_dir != lb.stride_dir`) MUST NOT set `allow_same`
            // because in-place reversal `dst[i] = dst[len - 1 - i]` has loop-carried dependencies past the midpoint!
            var load_los: [MAX_LOAD_BASES]InstId = @splat(.none);
            var load_lens: [MAX_LOAD_BASES]InstId = @splat(.none);
            for (0..m.num_stores) |si| {
                const sa = m.stores[si].addr;
                for (m.load_bases[0..m.num_load_bases], 0..) |lb, li| {
                    if (UnitStrideAddr.identical(sa, lb)) continue;
                    var covered_by_store_pair = false;
                    for (0..m.num_stores) |sk| {
                        if (sk != si and UnitStrideAddr.identical(m.stores[sk].addr, lb)) {
                            covered_by_store_pair = true;
                            break;
                        }
                    }
                    if (covered_by_store_pair) continue;
                    if (isStaticAliasBase(sa) and isStaticAliasBase(lb)) {
                        if (aa_opt) |aa| {
                            if (isStoreLoadPairDisjoint(aa, sa.base, lb.base)) continue;
                        }
                    }
                    // Stride-2 interleaved stores MUST set `allow_same = false` (writing 2 elements
                    // per iteration while reading 1 element would clobber future read positions!).
                    const allow_same = sa.stride_mult == 1 and lb.elem_bytes == sa.elem_bytes and lb.stride_dir == sa.stride_dir;
                    if (load_los[li] == .none) {
                        load_los[li] = try emitAddrRangeLoInt(gpa, func, alias_bb, m, lb, iv_wide, rem_m1, entry_params[0..num_hdr_params], hoisted_ptrs[0..m.num_hoisted_ptr_loads], ptr_int_ty);
                        load_lens[li] = try getRemLen(gpa, func, alias_bb, rem, ptr_int_ty, &rem_lens, lb.elem_bytes);
                    }
                    const pair_ok = try emitWrapFreeNoOverlap(gpa, func, alias_bb, ptr_int_ty, store_los[si], store_lens[si], load_los[li], load_lens[li], allow_same);
                    alias_cond = try func.appendInst(gpa, alias_bb, .bit_and, .i1, .{ .bin = .{ .a = alias_cond, .b = pair_ok } });
                }
            }

            // 3c. Strict disjointness between EVERY store range and EVERY hoisted pointer-table slot
            // `[table_ptr + table_off, table_ptr + table_off + ptr_bytes)` so no store can clobber
            // any hoisted base pointer (`in[0]`, `out[0]`, ...) during the vectorized iterations.
            if (m.num_hoisted_ptr_loads > 0) {
                const ptr_bytes: u64 = func.target.ptr_bits / 8;
                const c_ptr_bytes = try func.addIconst(gpa, alias_bb, ptr_int_ty, ptr_bytes);
                const ptr_mask: u64 = if (ptr_int_ty == .i64) std.math.maxInt(u64) else std.math.maxInt(u32);
                for (m.hoisted_ptr_loads[0..m.num_hoisted_ptr_loads]) |hpl| {
                    var slot_int = try func.appendInst(gpa, alias_bb, .ptr_to_int, ptr_int_ty, .{ .un = .{ .a = hpl.table_ptr } });
                    if (hpl.table_off != 0) {
                        const off_u: u64 = @bitCast(@as(i64, hpl.table_off));
                        const c_off = try func.addIconst(gpa, alias_bb, ptr_int_ty, off_u & ptr_mask);
                        slot_int = try func.appendInst(gpa, alias_bb, .add, ptr_int_ty, .{ .bin = .{ .a = slot_int, .b = c_off } });
                    }
                    for (0..m.num_stores) |si| {
                        const pair_ok = try emitWrapFreeNoOverlap(gpa, func, alias_bb, ptr_int_ty, store_los[si], store_lens[si], slot_int, c_ptr_bytes, false);
                        alias_cond = try func.appendInst(gpa, alias_bb, .bit_and, .i1, .{ .bin = .{ .a = alias_cond, .b = pair_ok } });
                    }
                }
            }
        }
    }
    _ = try func.addBrIf(gpa, alias_bb, alias_cond, vec_pre, &.{}, m.header, entry_params[0..num_hdr_params]);

    // 4. `vec_pre`: hoist all scalar broadcasts (`vsplat`) and uniform shift-count regs once
    //    for both unrolled & cleanup vector loops.
    var splat_cache: SplatCache = .empty;
    defer splat_cache.deinit(gpa);
    var shift_cnt_cache: SplatCache = .empty;
    defer shift_cnt_cache.deinit(gpa);
    var const_splats: ConstSplatCache = .empty;
    defer const_splats.deinit(gpa);
    switch (m.kind) {
        .reduction => {
            if (dotprod_match == null) {
                for (m.reductions[0..m.num_reductions]) |red| {
                    try collectSplats(gpa, func, vec_pre, &splat_cache, &shift_cnt_cache, &const_splats, m, red.rhs_expr, vec_ty, vec_cfg);
                }
            }
        },
        .store_map => {
            for (m.stores[0..m.num_stores]) |st| {
                if (st.sat_narrow) |sn| {
                    try collectSatI16OperandSplats(gpa, func, vec_pre, &splat_cache, &shift_cnt_cache, &const_splats, m, sn.a, vec_ty, vec_cfg);
                    try collectSatI16OperandSplats(gpa, func, vec_pre, &splat_cache, &shift_cnt_cache, &const_splats, m, sn.b, vec_ty, vec_cfg);
                    for ([_]i16{ sn.lo, sn.hi }) |bound| {
                        const b_u16: u16 = @bitCast(bound);
                        const b_key: u32 = 0x10000 | @as(u32, b_u16);
                        if (!const_splats.contains(b_key)) {
                            const sp: InstId = if (bound == 0)
                                try func.appendInst(gpa, vec_pre, .vzero, vec_ty, .{ .none = {} })
                            else blk_sp: {
                                const c = try func.addIconst(gpa, vec_pre, .i16, b_u16);
                                break :blk_sp try func.appendInst(gpa, vec_pre, .vsplat, vec_ty, .{
                                    .vsplat = .{ .elem = .i16, .a = c },
                                });
                            };
                            try const_splats.put(gpa, b_key, sp);
                        }
                    }
                    continue;
                }
                const trunc_bits = storeImplicitTruncBits(m, st);
                const val_ids = [2]InstId{ st.val_id, st.odd_val_id };
                for (val_ids) |vid| {
                    if (vid == .none) continue;
                    if (trunc_bits != 0) {
                        if (matchBitmaskClamp(func, vid, trunc_bits, vec_cfg)) |cm| {
                            try collectSplats(gpa, func, vec_pre, &splat_cache, &shift_cnt_cache, &const_splats, m, cm.x, vec_ty, vec_cfg);
                            try hoistClampBoundSplats(gpa, func, vec_pre, &const_splats, cm.max_val, vec_ty);
                            continue;
                        }
                    }
                    try collectSplats(gpa, func, vec_pre, &splat_cache, &shift_cnt_cache, &const_splats, m, vid, vec_ty, vec_cfg);
                }
            }
        },
        .slp_accum => unreachable,
    }

    // 5. Register-pressure-aware unroll factor selection: reserve 3 vector scratch temps
    //    out of the 15 allocatable SIMD registers (`xmm0..xmm14`) so hoisting splats and
    //    unrolling accumulators never causes vector spills inside the hot loop.
    const cfg_uf: u32 = switch (vec_cfg.unroll_factor) {
        4 => 4,
        2 => 2,
        else => 1,
    };
    const hoisted_vec_regs: u32 = @intCast(splat_cache.count() + shift_cnt_cache.count() + const_splats.count());
    const avail_vec_regs: u32 = if (hoisted_vec_regs < 12) 12 - hoisted_vec_regs else 1;
    const uf: u32 = switch (m.kind) {
        .reduction => blk: {
            const base_uf: u32 = if (m.num_reductions == 1)
                cfg_uf
            else if (m.num_reductions == 2)
                @min(cfg_uf, 2)
            else
                1;
            const max_by_regs: u32 = avail_vec_regs / @as(u32, m.num_reductions);
            if (base_uf >= 4 and max_by_regs >= 4) break :blk 4;
            if (base_uf >= 2 and max_by_regs >= 2) break :blk 2;
            break :blk 1;
        },
        .store_map => blk: {
            const max_map_uf: u32 = @min(cfg_uf, @as(u32, vec_cfg.store_map_max_unroll));
            // Avoid dead unrolled stages when a constant bound is already smaller than `uf * lanes`.
            if (m.num_stores == 1 and m.num_load_bases <= 2 and hoisted_vec_regs <= 4) {
                var target_uf: u32 = max_map_uf;
                if (known_limit_const) |lc| {
                    if (lc > 0) {
                        if (lc < @as(u64, lanes) * 2) break :blk 1;
                        if (target_uf >= 4 and lc < @as(u64, lanes) * 4) target_uf = 2;
                    }
                }
                break :blk target_uf;
            }
            if (m.num_stores == 2 and m.num_load_bases <= 2 and hoisted_vec_regs <= 2) {
                if (known_limit_const) |lc| {
                    if (lc > 0 and lc < @as(u64, lanes) * 2) break :blk 1;
                }
                break :blk @min(cfg_uf, 2);
            }
            break :blk 1;
        },
        .slp_accum => unreachable,
    };

    const hoisted_slice = hoisted_ptrs[0..m.num_hoisted_ptr_loads];
    if (uf > 1) {
        const vec_u_init = try func.addBlock(gpa);
        const vec1_disp = try func.addBlock(gpa);
        var disp_params: [MAX_HDR_PARAMS]InstId = undefined;
        for (0..num_hdr_params) |pi| {
            disp_params[pi] = try func.addBlockParam(gpa, vec1_disp, hdr_param_tys[pi]);
        }

        const c_step_u = try func.addIconst(gpa, vec_pre, ptr_int_ty, @as(u64, lanes) * @as(u64, uf));
        const enough_u = try func.appendInst(gpa, vec_pre, .icmp, .i1, .{ .icmp = .{ .cond = .uge, .a = rem, .b = c_step_u } });
        _ = try func.addBrIf(gpa, vec_pre, enough_u, vec_u_init, &.{}, vec1_disp, entry_params[0..num_hdr_params]);

        try emitVecLoopStage(
            gpa,
            func,
            m,
            vec_ty,
            lanes,
            uf,
            vec_cfg,
            dotprod_match,
            &splat_cache,
            &shift_cnt_cache,
            &const_splats,
            vec_u_init,
            vec1_disp,
            iv_wide,
            rem,
            entry_params[0..num_hdr_params],
            hoisted_slice,
        );

        // 1x vector cleanup dispatch -> 1x vector loop -> original scalar `header`!
        const vec1_init = try func.addBlock(gpa);
        const iv_mid = disp_params[m.iv_param_idx];
        var iv_mid_wide: InstId = .none;
        const rem1: InstId = switch (m.iv_kind) {
            .unsigned_lt => blk: {
                iv_mid_wide = if (m.iv_ty == ptr_int_ty) iv_mid else try func.appendInst(gpa, vec1_disp, .zext, ptr_int_ty, .{ .un = .{ .a = iv_mid } });
                break :blk try func.appendInst(gpa, vec1_disp, .sub, ptr_int_ty, .{ .bin = .{ .a = limit_wide, .b = iv_mid_wide } });
            },
            .signed_lt => blk: {
                iv_mid_wide = if (m.iv_ty == ptr_int_ty) iv_mid else try func.appendInst(gpa, vec1_disp, .sext, ptr_int_ty, .{ .un = .{ .a = iv_mid } });
                break :blk try func.appendInst(gpa, vec1_disp, .sub, ptr_int_ty, .{ .bin = .{ .a = limit_wide, .b = iv_mid_wide } });
            },
            .countdown_ne_zero => blk: {
                iv_mid_wide = try func.addIconst(gpa, vec1_disp, ptr_int_ty, 0);
                break :blk if (m.iv_ty == ptr_int_ty) iv_mid else try func.appendInst(gpa, vec1_disp, .zext, ptr_int_ty, .{ .un = .{ .a = iv_mid } });
            },
        };
        const c_lanes1 = try func.addIconst(gpa, vec1_disp, ptr_int_ty, lanes);
        const enough_1 = try func.appendInst(gpa, vec1_disp, .icmp, .i1, .{ .icmp = .{ .cond = .uge, .a = rem1, .b = c_lanes1 } });
        _ = try func.addBrIf(gpa, vec1_disp, enough_1, vec1_init, &.{}, m.header, disp_params[0..num_hdr_params]);

        try emitVecLoopStage(
            gpa,
            func,
            m,
            vec_ty,
            lanes,
            1,
            vec_cfg,
            dotprod_match,
            &splat_cache,
            &shift_cnt_cache,
            &const_splats,
            vec1_init,
            m.header,
            iv_mid_wide,
            rem1,
            disp_params[0..num_hdr_params],
            hoisted_slice,
        );
    } else {
        try emitVecLoopStage(
            gpa,
            func,
            m,
            vec_ty,
            lanes,
            1,
            vec_cfg,
            dotprod_match,
            &splat_cache,
            &shift_cnt_cache,
            &const_splats,
            vec_pre,
            m.header,
            iv_wide,
            rem,
            entry_params[0..num_hdr_params],
            hoisted_slice,
        );
    }
}

// ---------------------------------------------------------------------------
// Speculative Stride-1 Fast-Arm Vectorization
// ---------------------------------------------------------------------------

const MAX_FAST_ARM_PARAMS = 8;
const MAX_FAST_ARM_EXIT_ARGS = 8;
const MAX_FAST_ARM_PREDS = 3;

/// Normalized unsigned byte predicate driving a stride-1 fast-arm branch.
/// Each variant maps to a branchless horizontal reduction or `vmovemask` check over `v128`/`v256`.
const FastBytePred = enum(u8) {
    /// All bytes satisfy `b < C`.
    ult,
    /// All bytes satisfy `b <= C`.
    ule,
    /// All bytes satisfy `b > C`.
    ugt,
    /// All bytes satisfy `b >= C`.
    uge,
    /// All bytes satisfy `b != T` (constant or loop-invariant `i8`).
    ne,
};

/// One normalized unsigned byte predicate on the loaded byte `b` in a fast-arm guard chain.
const FastBytePredTerm = struct {
    pred: FastBytePred,
    /// Constant `u8` threshold when known at compile time; `null` for a loop-invariant `.i8`
    /// register (supported for `pred == .ne`, e.g. general `memchr(slice, needle)`).
    thresh_const: ?u8,
    /// SSA value of the threshold (constant `iconst` or dominating loop-invariant `.i8`).
    thresh_val: InstId,
};

/// Describes how one `header` block parameter evolves across a single fast-arm iteration.
const FastParamUpdate = struct {
    param_id: InstId = .none,
    back_arg: InstId = .none,
    /// Wrapping increment masked to the parameter's integer width (0 when unchanged).
    step: u64 = 0,
    /// True iff `step != 0`; unchanged parameters stay live from `header` without a `vec_body` phi.
    is_updated: bool = false,
};

/// Recipe for materializing a loop-exit edge argument at `vec_tail_check -> exit_bb`
/// (and at `fast_arm -> exit_bb` for top-tested loops).
const ExitArgKind = union(enum) {
    invariant: InstId,
    const_int: struct { ty: ScalarType, val: u64 },
    /// Value after the last completed fast iteration (`vacc_next[idx]` or `old_back_args[idx]`).
    param_after: u32,
    /// Value before the last completed fast iteration (`vacc_next[idx] -% step`), used only
    /// by bottom-tested exits that pass a header parameter directly instead of its incremented copy.
    param_before: u32,
};

/// Flat descriptor for a matched speculative stride-1 fast-arm byte-scanning loop.
///
/// Supports three fast-arm CFG shapes:
///   - Dedicated 1-pred 0-param `fast_arm` block (`!needs_edge_split`), rewritten in place.
///   - Shared merge `latch` block or direct backedge to `header` (`needs_edge_split`), where
///     only `tail_branch_bb`'s fast edge is split into a fresh `fast_arm_split` block so slow
///     paths remain untouched.
///   - Multi-predicate guard chains (`1..MAX_FAST_ARM_PREDS` predicates on the same loaded
///     byte `b`), including trailing `select`-folded `jmp latch(select(...))` blocks.
const FastArmLoop = struct {
    header: BlockId,
    /// First block in the guard chain containing `b = load i8 [ptr_add(base, iv)]`
    /// (`header` for bottom-tested loops, `body` for top-tested loops).
    branch_bb: BlockId,
    /// Final block of the guard chain whose terminator transitions to `fast_arm`.
    tail_branch_bb: BlockId,
    /// Dedicated fast-arm block (`!needs_edge_split`), or the shared merge latch / `header`
    /// targeted by `tail_branch_bb`'s fast edge (`needs_edge_split`).
    fast_arm: BlockId,
    needs_edge_split: bool,
    tail_is_select_jmp: bool,
    tail_fast_on_then: bool,
    tail_select_cond: InstId = .none,
    is_top_tested: bool,
    /// True when `vec_tail_check` may branch directly to `exit_bb` with remapped args.
    /// Always true for bottom-tested loops; false for top-tested loops that have external
    /// uses of loop-defined values reachable from `exit_bb` (they exit via `vec_step -> header`).
    can_exit_directly: bool,
    fast_back_on_then: bool,
    base_ptr: InstId,
    limit_id: InstId,
    limit_const: ?u64,
    iv_param_idx: u32,
    num_preds: u8,
    preds: [MAX_FAST_ARM_PREDS]FastBytePredTerm = undefined,
    num_params: u8,
    params: [MAX_FAST_ARM_PARAMS]FastParamUpdate = undefined,
    num_exit_args: u8 = 0,
    exit_args: [MAX_FAST_ARM_EXIT_ARGS]ExitArgKind = undefined,
};

/// Extracts a normalized unsigned predicate term testing `byte_val` against an `i8` constant
/// (any unsigned ordering or `ne`) or a dominating loop-invariant `i8` register (`ne` only),
/// inverting the condition when `fast_on_then` is false.
fn normalizeFastBytePred(
    func: *const Func,
    cfg: *const Cfg,
    lid: LoopId,
    header: BlockId,
    cond_inst: *const ir.Inst,
    byte_val: InstId,
    fast_on_then: bool,
) ?FastBytePredTerm {
    if (cond_inst.op != .icmp) return null;
    const a = cond_inst.data.icmp.a;
    const b = cond_inst.data.icmp.b;
    var eff_cond: ICmpCond = cond_inst.data.icmp.cond;
    const thresh_id: InstId = if (a == byte_val)
        b
    else if (b == byte_val) blk: {
        eff_cond = eff_cond.swap();
        break :blk a;
    } else return null;

    const thresh_inst = func.instConst(thresh_id);
    if (thresh_inst.ty != .i8) return null;

    if (!fast_on_then) {
        eff_cond = eff_cond.invert();
    }
    const pred: FastBytePred = switch (eff_cond) {
        .ult => .ult,
        .ule => .ule,
        .ugt => .ugt,
        .uge => .uge,
        .ne => .ne,
        else => return null,
    };

    if (getConstInt(func, thresh_id)) |thresh_u64| {
        if (thresh_u64 > 0xff) return null;
        return .{ .pred = pred, .thresh_const = @intCast(thresh_u64), .thresh_val = thresh_id };
    }
    if (pred == .ne) {
        const tblk = thresh_inst.block;
        if (cfg.block_loop[tblk.index()] != lid and cfg.dominates(tblk, header)) {
            return .{ .pred = .ne, .thresh_const = null, .thresh_val = thresh_id };
        }
    }
    return null;
}

/// Returns true iff `term` can be lowered to a non-degenerate `vmovemask` mismatch vector
/// without `u8` underflow/overflow on `thresh +/- 1`.
fn isValidMultiPredTerm(term: FastBytePredTerm) bool {
    return switch (term.pred) {
        .ne => true,
        .ult, .uge => (term.thresh_const orelse return false) >= 1,
        .ule, .ugt => (term.thresh_const orelse return false) <= 254,
    };
}

/// Substitutes a shared merge latch's block parameter with the value passed along the fast edge.
fn substLatchArg(val_id: InstId, latch_params: []const InstId, fast_edge_args: []const InstId) InstId {
    if (latch_params.len == 0) return val_id;
    assert(latch_params.len == fast_edge_args.len);
    for (latch_params, fast_edge_args) |lp, fa| {
        if (val_id == lp) return fa;
    }
    return val_id;
}

fn isInChain(blk: BlockId, chain_blocks: []const BlockId) bool {
    for (chain_blocks) |cb| {
        if (cb == blk) return true;
    }
    return false;
}

/// Parses an unsigned `lhs < rhs` loop-continuation compare in either operand order or polarity.
fn matchUnsignedLtCond(cond_inst: *const ir.Inst, continue_on_then: bool) ?struct { lhs: InstId, rhs: InstId } {
    if (cond_inst.op != .icmp) return null;
    const a = cond_inst.data.icmp.a;
    const b = cond_inst.data.icmp.b;
    if (continue_on_then) {
        return switch (cond_inst.data.icmp.cond) {
            .ult => .{ .lhs = a, .rhs = b },
            .ugt => .{ .lhs = b, .rhs = a },
            else => null,
        };
    }
    return switch (cond_inst.data.icmp.cond) {
        .uge => .{ .lhs = a, .rhs = b },
        .ule => .{ .lhs = b, .rhs = a },
        else => null,
    };
}

/// Checks whether every instruction in `blk` (aside from its final terminator and an optional
/// single `allowed_load`) is pure (`isPure`), preventing speculative SIMD execution from
/// skipping observable side effects, extra potentially faulting loads, or traps.
fn blockHasOnlyPureInsts(func: *const Func, blk: *const ir.Block, term_id: InstId, allowed_load: InstId) bool {
    for (blk.insts.items) |iid| {
        if (iid == term_id or iid == allowed_load) continue;
        if (!func.instConst(iid).op.isPure()) return false;
    }
    return true;
}

/// Validates that `base + iv` is a non-volatile, non-atomic, zero-offset `i8` load in `branch_bb`
/// whose base pointer dominates `header` from outside loop `lid`.
fn matchFastByteLoad(
    func: *const Func,
    cfg: *const Cfg,
    lid: LoopId,
    header: BlockId,
    branch_bb: BlockId,
    iv_id: InstId,
    load_id: InstId,
) ?InstId {
    const ld = func.instConst(load_id);
    if (ld.op != .load or ld.ty != .i8 or ld.block != branch_bb) return null;
    if (ld.data.load.off != 0) return null;
    if (ld.data.load.flags.is_volatile or ld.data.load.flags.is_atomic) return null;

    const ptr_inst = func.instConst(ld.data.load.ptr);
    if (ptr_inst.op != .ptr_add) return null;
    if (ptr_inst.block != branch_bb and ptr_inst.block != header) return null;
    if (ptr_inst.data.bin.b != iv_id) return null;

    const base = ptr_inst.data.bin.a;
    const base_blk = func.instConst(base).block;
    if (cfg.block_loop[base_blk.index()] == lid) return null;
    if (!cfg.dominates(base_blk, header)) return null;
    return base;
}

/// Checks whether `raw_back_arg` (after substituting any shared-latch block parameter along
/// the fast edge) is a valid constant-increment update `p_id +% step` (or unchanged `p_id`).
fn matchFastParamStep(
    func: *const Func,
    p_id: InstId,
    raw_back_arg: InstId,
    header: BlockId,
    chain_blocks: []const BlockId,
    fast_arm: BlockId,
    latch_params: []const InstId,
    fast_edge_args: []const InstId,
) ?u64 {
    const eff_arg = substLatchArg(raw_back_arg, latch_params, fast_edge_args);
    if (eff_arg == p_id) return 0;
    const upd = func.instConst(eff_arg);
    const p_ty = func.instConst(p_id).ty;
    if (upd.op != .add or upd.ty != p_ty) return null;
    if (!p_ty.isInt() or p_ty == .i1 or p_ty == .i128) return null;
    if (upd.block != fast_arm and upd.block != header and !isInChain(upd.block, chain_blocks)) return null;

    const lhs = substLatchArg(upd.data.bin.a, latch_params, fast_edge_args);
    const rhs = substLatchArg(upd.data.bin.b, latch_params, fast_edge_args);
    const c_id: InstId = if (lhs == p_id)
        rhs
    else if (rhs == p_id)
        lhs
    else
        return null;
    const step_raw = getConstInt(func, c_id) orelse return null;
    return eval.maskBits(step_raw, p_ty.bitSize(func.target));
}

/// Returns true iff `[base_ptr, base_ptr + limit_id)` is proven dereferenceable from a
/// non-optional 1-byte slice entry parameter (`Func.param_slice_len`).
/// Accepts either exact equality `limit_id == slice_len` or an unsigned `@min(slice_len, bound)`
/// `select(icmp, ...)` clamp, preventing speculative `W`-byte reads past a raw pointer's end.
fn isProvenWithinSliceLen(func: *const Func, base_ptr: InstId, limit_id: InstId) bool {
    const base_inst = func.instConst(base_ptr);
    if (base_inst.op != .block_param or base_inst.ty != .ptr or base_inst.block.index() != 0) return false;
    const pidx = base_inst.data.param_index;
    if (pidx >= func.param_slice_len.len) return false;
    const len_pidx = func.param_slice_len[pidx];
    if (len_pidx == 0xff) return false;
    const entry_params = func.blockConst(BlockId.fromIndex(0)).params.items;
    if (len_pidx >= entry_params.len) return false;
    const slice_len_id = entry_params[len_pidx];
    const ptr_int_ty = func.target.ptrIntType();
    if (func.instConst(slice_len_id).ty != ptr_int_ty) return false;
    if (limit_id == slice_len_id) return true;

    const sel = func.instConst(limit_id);
    if (sel.op != .select or sel.ty != ptr_int_ty) return false;
    const ci = func.instConst(sel.data.select.cond);
    if (ci.op != .icmp) return false;
    const ca = ci.data.icmp.a;
    const cb = ci.data.icmp.b;
    if (func.instConst(ca).ty != ptr_int_ty or func.instConst(cb).ty != ptr_int_ty) return false;
    if (ca != slice_len_id and cb != slice_len_id) return false;
    const t = sel.data.select.t;
    const f = sel.data.select.f;
    return switch (ci.data.icmp.cond) {
        .ult, .ule => t == ca and f == cb,
        .ugt, .uge => t == cb and f == ca,
        else => false,
    };
}

/// Classifies one exit edge argument into an `ExitArgKind` so `vec_tail_check` (and top-tested
/// `fast_arm`) can reconstruct exact post-SIMD exit values without touching stale loop state.
fn classifyExitArg(
    func: *const Func,
    cfg: *const Cfg,
    lid: LoopId,
    header: BlockId,
    is_top_tested: bool,
    params: []const FastParamUpdate,
    latch_params: []const InstId,
    fast_edge_args: []const InstId,
    raw_ea: InstId,
) ?ExitArgKind {
    if (raw_ea == .none) return null;
    const ea = substLatchArg(raw_ea, latch_params, fast_edge_args);
    // In a top-tested loop, `header` computes a hoisted `p.back_arg` BEFORE checking `iv < limit`,
    // so an updated param's `back_arg` equals `p_after +% step` rather than `p_after`.
    // Reject it here so the caller falls back to `vec_step -> header`.
    for (params, 0..) |p, pi| {
        if ((raw_ea == p.back_arg or ea == p.back_arg) and (!is_top_tested or !p.is_updated)) {
            return .{ .param_after = @intCast(pi) };
        }
    }
    for (params, 0..) |p, pi| {
        if (ea == p.param_id) {
            return if (is_top_tested)
                .{ .param_after = @intCast(pi) }
            else
                .{ .param_before = @intCast(pi) };
        }
    }
    const inst = func.instConst(ea);
    const blk = inst.block;
    if (cfg.block_loop[blk.index()] != lid and cfg.dominates(blk, header)) {
        return .{ .invariant = ea };
    }
    if (inst.op == .iconst) {
        return .{ .const_int = .{ .ty = inst.ty, .val = inst.data.imm64 } };
    }
    return null;
}

/// Verifies external-use safety for rewriting `fast_arm` (or splitting `tail_branch_bb`)
/// and adding a `vec_tail_check -> exit_bb` edge:
///   - `checked_blk_leaked`: when `checked_blk != .none`, true if any instruction in
///     `checked_blk` is referenced outside `checked_blk`.
///   - `exit_path_leaked`: true if any value defined inside loop `lid` is directly referenced
///     outside `lid` in a block reachable from `exit_bb` without re-entering `header`.
fn checkFastArmUses(
    gpa: Allocator,
    func: *const Func,
    cfg: *const Cfg,
    lid: LoopId,
    header: BlockId,
    checked_blk: BlockId,
    exit_bb: BlockId,
) Allocator.Error!struct { fast_arm_leaked: bool, exit_path_leaked: bool } {
    const n_blocks = func.blocks.items.len;
    const reach_exit = try gpa.alloc(bool, n_blocks);
    defer gpa.free(reach_exit);
    @memset(reach_exit, false);

    // DFS from `exit_bb` stopping at `header` so only blocks that can be entered via the new
    // `vec_tail_check -> exit_bb` edge (without starting a fresh loop iteration) are flagged.
    var stack: std.ArrayListUnmanaged(BlockId) = .empty;
    defer stack.deinit(gpa);
    if (exit_bb != header and cfg.block_loop[exit_bb.index()] != lid) {
        reach_exit[exit_bb.index()] = true;
        try stack.append(gpa, exit_bb);
    }
    const PushCtx = struct {
        gpa: Allocator,
        cfg: *const Cfg,
        lid: LoopId,
        header: BlockId,
        reach_exit: []bool,
        stack: *std.ArrayListUnmanaged(BlockId),

        fn push(self: *@This(), target: BlockId, _: ir.ExtraRange) Allocator.Error!void {
            if (target != self.header and self.cfg.block_loop[target.index()] != self.lid and !self.reach_exit[target.index()]) {
                self.reach_exit[target.index()] = true;
                try self.stack.append(self.gpa, target);
            }
        }
    };
    var push_ctx: PushCtx = .{
        .gpa = gpa,
        .cfg = cfg,
        .lid = lid,
        .header = header,
        .reach_exit = reach_exit,
        .stack = &stack,
    };
    while (stack.items.len > 0) {
        const cur = stack.pop().?;
        const tid = func.blockConst(cur).terminator() orelse continue;
        try func.forEachSuccEdge(func.instConst(tid), &push_ctx, Allocator.Error, PushCtx.push);
    }

    const Checker = struct {
        func: *const Func,
        cfg: *const Cfg,
        lid: LoopId,
        checked_blk: BlockId,
        reach_exit: []const bool,
        cur_blk: BlockId = .none,
        fast_arm_leaked: bool = false,
        exit_path_leaked: bool = false,

        fn check(self: *@This(), used: InstId) error{}!void {
            if (used == .none) return;
            const ublk = self.func.instConst(used).block;
            if (self.checked_blk != .none and ublk == self.checked_blk and self.cur_blk != self.checked_blk) {
                self.fast_arm_leaked = true;
            }
            if (self.reach_exit[self.cur_blk.index()] and self.cfg.block_loop[ublk.index()] == self.lid) {
                self.exit_path_leaked = true;
            }
        }
    };
    var chk: Checker = .{
        .func = func,
        .cfg = cfg,
        .lid = lid,
        .checked_blk = checked_blk,
        .reach_exit = reach_exit,
    };
    for (func.blocks.items, 0..) |*blk, bi| {
        chk.cur_blk = BlockId.fromIndex(@intCast(bi));
        for (blk.insts.items) |iid| {
            func.forEachOperand(func.instConst(iid), &chk, error{}, Checker.check) catch unreachable;
            if (chk.fast_arm_leaked) {
                return .{ .fast_arm_leaked = true, .exit_path_leaked = chk.exit_path_leaked };
            }
        }
    }
    return .{ .fast_arm_leaked = chk.fast_arm_leaked, .exit_path_leaked = chk.exit_path_leaked };
}

/// Validates and records the fast-arm branch candidate starting from `(branch_bb, fast_on_then)`.
/// Supports single-predicate dedicated fast arms, shared merge latches, direct backedges to
/// `header`, loop-invariant `.ne` needles, and multi-predicate guard chains (`<= 3` predicates
/// on the same loaded byte, including trailing `select`-folded `jmp latch(...)` blocks).
fn tryMatchFastArmCandidate(
    gpa: Allocator,
    func: *const Func,
    cfg: *const Cfg,
    lid: LoopId,
    header: BlockId,
    branch_bb: BlockId,
    fast_on_then: bool,
    is_top_tested: bool,
    top_iv_id: InstId,
    top_limit_id: InstId,
    top_exit_bb: BlockId,
    top_exit_args: []const InstId,
    vec_cfg: VecConfig,
) Allocator.Error!?FastArmLoop {
    const hdr_blk = func.blockConst(header);
    const num_params = hdr_blk.params.items.len;
    if (num_params == 0 or num_params > MAX_FAST_ARM_PARAMS) return null;

    const branch_blk = func.blockConst(branch_bb);
    const branch_term_id = branch_blk.terminator() orelse return null;
    const branch_term = func.instConst(branch_term_id);
    if (branch_term.op != .br_if) return null;
    const cond_inst = func.instConst(branch_term.data.br_if.cond);
    if (cond_inst.op != .icmp or cond_inst.block != branch_bb) return null;

    // Identify the candidate byte load from the first fast-arm compare operands.
    const a_inst = func.instConst(cond_inst.data.icmp.a);
    const b_inst = func.instConst(cond_inst.data.icmp.b);
    const byte_load_id: InstId = if (a_inst.op == .load and a_inst.ty == .i8 and a_inst.block == branch_bb)
        cond_inst.data.icmp.a
    else if (b_inst.op == .load and b_inst.ty == .i8 and b_inst.block == branch_bb)
        cond_inst.data.icmp.b
    else
        return null;

    // Branch block must be pure aside from the single byte load and its final `br_if`.
    if (!blockHasOnlyPureInsts(func, branch_blk, branch_term_id, byte_load_id)) return null;

    var preds: [MAX_FAST_ARM_PREDS]FastBytePredTerm = undefined;
    var num_preds: u8 = 0;
    preds[0] = normalizeFastBytePred(func, cfg, lid, header, cond_inst, byte_load_id, fast_on_then) orelse return null;
    num_preds = 1;

    const bbr = func.getBrIf(branch_term.data.br_if.payload);
    var chain_blocks: [MAX_FAST_ARM_PREDS]BlockId = undefined;
    chain_blocks[0] = branch_bb;
    var num_chain_blocks: u8 = 1;

    var cur_bb: BlockId = branch_bb;
    var cur_fast_on_then: bool = fast_on_then;
    var cur_target: BlockId = if (fast_on_then) bbr.then_bb else bbr.else_bb;
    const slow_target: BlockId = if (fast_on_then) bbr.else_bb else bbr.then_bb;
    var cur_edge_args_buf: [MAX_FAST_ARM_PARAMS]InstId = undefined;
    const init_edge_args = func.extraInsts(if (fast_on_then) bbr.then_args else bbr.else_args);
    if (init_edge_args.len > MAX_FAST_ARM_PARAMS) return null;
    @memcpy(cur_edge_args_buf[0..init_edge_args.len], init_edge_args);
    var cur_edge_args_len: usize = init_edge_args.len;

    var tail_is_select_jmp = false;
    var tail_select_cond: InstId = .none;

    // Follow pure single-predecessor guard-chain blocks testing the SAME loaded byte `b`
    // (e.g. `b < 0x20 or b == '"' or b == '\\'`, including trailing `select`-folded `jmp`).
    while (num_preds < MAX_FAST_ARM_PREDS) {
        if (cur_target == header or cur_target == branch_bb or isInChain(cur_target, chain_blocks[0..num_chain_blocks])) break;
        if (cfg.block_loop[cur_target.index()] != lid) break;
        if (cur_edge_args_len != 0) break;
        const next_blk = func.blockConst(cur_target);
        if (next_blk.params.items.len != 0) break;
        const next_preds = cfg.preds(cur_target);
        if (next_preds.len != 1 or next_preds[0] != cur_bb) break;
        const next_tid = next_blk.terminator() orelse break;
        if (!blockHasOnlyPureInsts(func, next_blk, next_tid, .none)) break;

        const next_term = func.instConst(next_tid);
        if (next_term.op == .br_if) {
            const ncond = func.instConst(next_term.data.br_if.cond);
            if (ncond.op != .icmp or ncond.block != cur_target) break;
            if (ncond.data.icmp.a != byte_load_id and ncond.data.icmp.b != byte_load_id) break;
            const nbr = func.getBrIf(next_term.data.br_if.payload);
            if (nbr.then_bb == nbr.else_bb) break;
            const next_fast_on_then: bool = if (nbr.then_bb == slow_target)
                false
            else if (nbr.else_bb == slow_target)
                true
            else
                break;
            const norm_k = normalizeFastBytePred(func, cfg, lid, header, ncond, byte_load_id, next_fast_on_then) orelse break;
            const next_edge_args = func.extraInsts(if (next_fast_on_then) nbr.then_args else nbr.else_args);
            if (next_edge_args.len > MAX_FAST_ARM_PARAMS) break;
            preds[num_preds] = norm_k;
            num_preds += 1;
            chain_blocks[num_chain_blocks] = cur_target;
            num_chain_blocks += 1;
            cur_bb = cur_target;
            cur_fast_on_then = next_fast_on_then;
            cur_target = if (next_fast_on_then) nbr.then_bb else nbr.else_bb;
            @memcpy(cur_edge_args_buf[0..next_edge_args.len], next_edge_args);
            cur_edge_args_len = next_edge_args.len;
        } else if (next_term.op == .jmp) {
            // Match a trailing `select`-folded predicate: `jmp latch(args)` where one or more
            // args are `select(icmp(byte_load_id, ...), slow_val, fast_val)` in `cur_target`.
            const jmp_args = func.extraInsts(next_term.data.jmp.args);
            if (jmp_args.len == 0 or jmp_args.len > MAX_FAST_ARM_PARAMS) break;
            var found_cond: InstId = .none;
            var valid_selects = true;
            for (jmp_args) |ja| {
                const ji = func.instConst(ja);
                if (ji.op == .select and ji.block == cur_target) {
                    const sc = ji.data.select.cond;
                    const sci = func.instConst(sc);
                    if (sci.op != .icmp or sci.block != cur_target or
                        (sci.data.icmp.a != byte_load_id and sci.data.icmp.b != byte_load_id))
                    {
                        valid_selects = false;
                        break;
                    }
                    if (found_cond == .none) {
                        found_cond = sc;
                    } else if (found_cond != sc) {
                        valid_selects = false;
                        break;
                    }
                }
            }
            if (!valid_selects or found_cond == .none) break;

            // Pick the polarity whose fast args match unchanged header params (e.g. `select(b == '\\', cnt+1, cnt)` -> fast is `f = cnt`).
            const sci = func.instConst(found_cond);
            var picked_pol: ?bool = null;
            var picked_norm: FastBytePredTerm = undefined;
            for ([_]bool{ false, true }) |pol| {
                const cand_norm = normalizeFastBytePred(func, cfg, lid, header, sci, byte_load_id, pol) orelse continue;
                var all_fast_clean = true;
                for (jmp_args) |ja| {
                    const ji = func.instConst(ja);
                    if (ji.op == .select and ji.block == cur_target) {
                        const fv = if (pol) ji.data.select.t else ji.data.select.f;
                        // Fast arm should not depend on a non-header local value computed only in `cur_target`.
                        if (func.instConst(fv).block == cur_target) {
                            all_fast_clean = false;
                            break;
                        }
                    }
                }
                if (all_fast_clean) {
                    picked_pol = pol;
                    picked_norm = cand_norm;
                    break;
                }
            }
            const sel_fast_on_then = picked_pol orelse break;
            for (jmp_args, 0..) |ja, ai| {
                const ji = func.instConst(ja);
                if (ji.op == .select and ji.block == cur_target) {
                    cur_edge_args_buf[ai] = if (sel_fast_on_then) ji.data.select.t else ji.data.select.f;
                } else {
                    cur_edge_args_buf[ai] = ja;
                }
            }
            cur_edge_args_len = jmp_args.len;
            preds[num_preds] = picked_norm;
            num_preds += 1;
            chain_blocks[num_chain_blocks] = cur_target;
            num_chain_blocks += 1;
            cur_bb = cur_target;
            cur_fast_on_then = sel_fast_on_then;
            cur_target = next_term.data.jmp.target;
            tail_is_select_jmp = true;
            tail_select_cond = found_cond;
            break;
        } else {
            break;
        }
    }

    if (num_preds == 1) {
        if (preds[0].pred == .ne and !vec_cfg.has_vselect) return null;
    } else {
        if (!vec_cfg.has_vselect) return null;
        for (preds[0..num_preds]) |pt| {
            if (!isValidMultiPredTerm(pt)) return null;
        }
    }

    const fast_arm = cur_target;
    const fast_edge_args = cur_edge_args_buf[0..cur_edge_args_len];
    if (isInChain(fast_arm, chain_blocks[0..num_chain_blocks])) return null;
    if (cfg.block_loop[fast_arm.index()] != lid) return null;

    var needs_edge_split = false;
    var latch_params: []const InstId = &.{};
    var raw_back_args: []const InstId = &.{};
    var exit_bb: BlockId = .none;
    var exit_args: []const InstId = &.{};
    var fast_back_on_then = true;
    var iv_id: InstId = top_iv_id;
    var limit_id: InstId = top_limit_id;

    if (fast_arm == header) {
        // Direct backedge `tail_branch_bb -> header(fast_edge_args)`: valid for top-tested loops.
        if (!is_top_tested) return null;
        if (fast_edge_args.len != num_params) return null;
        needs_edge_split = true;
        raw_back_args = fast_edge_args;
        exit_bb = top_exit_bb;
        exit_args = top_exit_args;
    } else {
        const fast_blk = func.blockConst(fast_arm);
        const fast_preds = cfg.preds(fast_arm);
        const is_dedicated = !tail_is_select_jmp and fast_blk.params.items.len == 0 and
            fast_preds.len == 1 and fast_preds[0] == cur_bb;
        if (!is_dedicated) {
            if (fast_blk.params.items.len != fast_edge_args.len) return null;
            needs_edge_split = true;
            latch_params = fast_blk.params.items;
        }

        // Fast arm / shared merge latch must be pure (no memory ops, calls, div/rem, or traps).
        const fast_term_id = fast_blk.terminator() orelse return null;
        if (!blockHasOnlyPureInsts(func, fast_blk, fast_term_id, .none)) return null;

        const fast_term = func.instConst(fast_term_id);
        if (!is_top_tested) {
            if (fast_term.op != .br_if) return null;
            const fbr = func.getBrIf(fast_term.data.br_if.payload);
            if (fbr.then_bb == header and cfg.block_loop[fbr.else_bb.index()] != lid) {
                fast_back_on_then = true;
                raw_back_args = func.extraInsts(fbr.then_args);
                exit_bb = fbr.else_bb;
                exit_args = func.extraInsts(fbr.else_args);
            } else if (fbr.else_bb == header and cfg.block_loop[fbr.then_bb.index()] != lid) {
                fast_back_on_then = false;
                raw_back_args = func.extraInsts(fbr.else_args);
                exit_bb = fbr.then_bb;
                exit_args = func.extraInsts(fbr.then_args);
            } else {
                return null;
            }
            const fcond_inst = func.instConst(fast_term.data.br_if.cond);
            if (fcond_inst.block != fast_arm and fcond_inst.block != header) return null;
            const lt = matchUnsignedLtCond(fcond_inst, fast_back_on_then) orelse return null;
            if (raw_back_args.len != num_params) return null;

            const eff_lhs = substLatchArg(lt.lhs, latch_params, fast_edge_args);
            var found_iv: InstId = .none;
            for (hdr_blk.params.items, 0..) |pid, pi| {
                const eff_ba = substLatchArg(raw_back_args[pi], latch_params, fast_edge_args);
                if ((raw_back_args[pi] == lt.lhs or eff_ba == eff_lhs) and func.instConst(pid).ty == func.target.ptrIntType()) {
                    found_iv = pid;
                    break;
                }
            }
            if (found_iv == .none) return null;
            iv_id = found_iv;
            limit_id = substLatchArg(lt.rhs, latch_params, fast_edge_args);
        } else {
            if (fast_term.op != .jmp or fast_term.data.jmp.target != header) return null;
            raw_back_args = func.extraInsts(fast_term.data.jmp.args);
            if (raw_back_args.len != num_params) return null;
            exit_bb = top_exit_bb;
            exit_args = top_exit_args;
        }
    }

    const ptr_int_ty = func.target.ptrIntType();
    if (func.instConst(iv_id).ty != ptr_int_ty or func.instConst(limit_id).ty != ptr_int_ty) return null;

    var iv_param_idx: ?u32 = null;
    for (hdr_blk.params.items, 0..) |pid, pi| {
        if (pid == iv_id) {
            iv_param_idx = @intCast(pi);
            break;
        }
    }
    const iv_pidx = iv_param_idx orelse return null;

    // Validate `limit` is loop-invariant (outside `lid` dominating `header`, or a local `iconst`).
    var limit_const: ?u64 = null;
    const limit_inst = func.instConst(limit_id);
    if (cfg.block_loop[limit_inst.block.index()] == lid) {
        if (limit_inst.op != .iconst) return null;
        limit_const = limit_inst.data.imm64;
    } else if (!cfg.dominates(limit_inst.block, header)) {
        return null;
    }

    const base_ptr = matchFastByteLoad(func, cfg, lid, header, branch_bb, iv_id, byte_load_id) orelse return null;
    if (!isProvenWithinSliceLen(func, base_ptr, limit_id)) return null;

    // Validate every header param update along the fast edge (cursor must advance by exactly +1).
    var params: [MAX_FAST_ARM_PARAMS]FastParamUpdate = undefined;
    for (hdr_blk.params.items, 0..) |pid, pi| {
        const step = matchFastParamStep(
            func,
            pid,
            raw_back_args[pi],
            header,
            chain_blocks[0..num_chain_blocks],
            fast_arm,
            latch_params,
            fast_edge_args,
        ) orelse return null;
        params[pi] = .{
            .param_id = pid,
            .back_arg = substLatchArg(raw_back_args[pi], latch_params, fast_edge_args),
            .step = step,
            .is_updated = step != 0,
        };
    }
    if (!params[iv_pidx].is_updated or params[iv_pidx].step != 1) return null;

    // Verify no modified block leaks SSA definitions to external blocks, and check whether
    // `vec_tail_check` can exit directly to `exit_bb`.
    const checked_blk: BlockId = if (!needs_edge_split)
        fast_arm
    else if (tail_is_select_jmp)
        cur_bb
    else
        .none;
    const uses = try checkFastArmUses(gpa, func, cfg, lid, header, checked_blk, exit_bb);
    if (uses.fast_arm_leaked) return null;

    // For bottom-tested loops `vec_tail_check -> exit_bb` is mandatory (cannot enter `header`
    // at `vi_next == limit`), so exit uses must be completely clean and remappable.
    // For top-tested loops, if exit uses leak or args cannot be remapped, fall back to
    // jumping `vec_step -> header`, which preserves `header` as the sole exit dominator.
    var can_exit_directly = !uses.exit_path_leaked and exit_args.len <= MAX_FAST_ARM_EXIT_ARGS;
    var classified_exit: [MAX_FAST_ARM_EXIT_ARGS]ExitArgKind = undefined;
    if (can_exit_directly) {
        for (exit_args, 0..) |ea, ei| {
            if (classifyExitArg(func, cfg, lid, header, is_top_tested, params[0..num_params], latch_params, fast_edge_args, ea)) |ek| {
                classified_exit[ei] = ek;
            } else {
                can_exit_directly = false;
                break;
            }
        }
    }
    if (!is_top_tested and !can_exit_directly) return null;

    return .{
        .header = header,
        .branch_bb = branch_bb,
        .tail_branch_bb = cur_bb,
        .fast_arm = fast_arm,
        .needs_edge_split = needs_edge_split,
        .tail_is_select_jmp = tail_is_select_jmp,
        .tail_fast_on_then = cur_fast_on_then,
        .tail_select_cond = tail_select_cond,
        .is_top_tested = is_top_tested,
        .can_exit_directly = can_exit_directly,
        .fast_back_on_then = fast_back_on_then,
        .base_ptr = base_ptr,
        .limit_id = limit_id,
        .limit_const = limit_const,
        .iv_param_idx = iv_pidx,
        .num_preds = num_preds,
        .preds = preds,
        .num_params = @intCast(num_params),
        .params = params,
        .num_exit_args = if (can_exit_directly) @intCast(exit_args.len) else 0,
        .exit_args = classified_exit,
    };
}

/// Attempts to match an innermost loop as a speculative stride-1 fast-arm byte scanner
/// in either bottom-tested form (`header` loads `b` and branches to `fast_arm`) or
/// top-tested form (`header` checks `iv < limit` -> `body`, `body` loads `b` -> `fast_arm`).
fn matchFastArmLoop(
    gpa: Allocator,
    func: *const Func,
    cfg: *const Cfg,
    lid: LoopId,
    vec_cfg: VecConfig,
) Allocator.Error!?FastArmLoop {
    if (cfg.is_irreducible) return null;
    if (!vec_cfg.has_int_minmax) return null;

    const lp = cfg.loops[lid.index()];
    const header = lp.header;
    if (header.index() == 0) return null;

    // Require at least one outside entry edge into `header`.
    var has_outside_pred = false;
    for (cfg.preds(header)) |p| {
        if (cfg.block_loop[p.index()] != lid) {
            has_outside_pred = true;
            break;
        }
    }
    if (!has_outside_pred) return null;

    const hdr_blk = func.blockConst(header);
    const hdr_term_id = hdr_blk.terminator() orelse return null;
    const hdr_term = func.instConst(hdr_term_id);
    if (hdr_term.op != .br_if) return null;
    const hbr = func.getBrIf(hdr_term.data.br_if.payload);
    if (hbr.then_bb == hbr.else_bb) return null;

    // Form A: Bottom-tested (`header` loads `b` and branches directly toward `fast_arm`).
    inline for (.{ true, false }) |on_then| {
        if (try tryMatchFastArmCandidate(
            gpa,
            func,
            cfg,
            lid,
            header,
            header,
            on_then,
            false,
            .none,
            .none,
            .none,
            &.{},
            vec_cfg,
        )) |fm| {
            return fm;
        }
    }

    // Form B: Top-tested (`header` checks `iv < limit` -> `body`, `exit_bb`; `body` loads `b` -> `fast_arm`).
    const hcond_inst = func.instConst(hdr_term.data.br_if.cond);
    if (hcond_inst.op != .icmp or hcond_inst.block != header) return null;
    if (!blockHasOnlyPureInsts(func, hdr_blk, hdr_term_id, .none)) return null;

    inline for (.{ true, false }) |body_on_then| {
        const body = if (body_on_then) hbr.then_bb else hbr.else_bb;
        const exit_bb = if (body_on_then) hbr.else_bb else hbr.then_bb;
        const body_args_len = if (body_on_then) hbr.then_args.len else hbr.else_args.len;
        if (body != header and
            body_args_len == 0 and
            cfg.block_loop[body.index()] == lid and
            cfg.block_loop[exit_bb.index()] != lid and
            func.blockConst(body).params.items.len == 0)
        {
            const bpreds = cfg.preds(body);
            if (bpreds.len == 1 and bpreds[0] == header) {
                if (matchUnsignedLtCond(hcond_inst, body_on_then)) |lt| {
                    const body_blk = func.blockConst(body);
                    if (body_blk.terminator()) |btid| {
                        const bterm = func.instConst(btid);
                        if (bterm.op == .br_if) {
                            const bbr = func.getBrIf(bterm.data.br_if.payload);
                            if (bbr.then_bb != bbr.else_bb) {
                                const exit_args = func.extraInsts(if (body_on_then) hbr.else_args else hbr.then_args);
                                inline for (.{ true, false }) |fast_on_then| {
                                    if (try tryMatchFastArmCandidate(
                                        gpa,
                                        func,
                                        cfg,
                                        lid,
                                        header,
                                        body,
                                        fast_on_then,
                                        true,
                                        lt.lhs,
                                        lt.rhs,
                                        exit_bb,
                                        exit_args,
                                        vec_cfg,
                                    )) |fm| {
                                        return fm;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    return null;
}

/// Materializes exit-edge arguments into `out_args` using the pre-classified `ExitArgKind` table.
fn materializeExitArgs(
    gpa: Allocator,
    func: *Func,
    bb: BlockId,
    exit_args: []const ExitArgKind,
    params: []const FastParamUpdate,
    hdr_params: []const InstId,
    after_vals: []const InstId,
    out_args: []InstId,
    sub_for_before: bool,
) Allocator.Error!void {
    for (exit_args, 0..) |ek, ei| {
        out_args[ei] = switch (ek) {
            .invariant => |inv| inv,
            .const_int => |ci| try func.addIconst(gpa, bb, ci.ty, ci.val),
            .param_after => |pidx| after_vals[pidx],
            .param_before => |pidx| blk: {
                const after = after_vals[pidx];
                const step = params[pidx].step;
                if (!sub_for_before or step == 0) break :blk after;
                const ty = func.instConst(hdr_params[pidx]).ty;
                const c_step = try func.addIconst(gpa, bb, ty, step);
                break :blk try func.appendInst(gpa, bb, .sub, ty, .{ .bin = .{ .a = after, .b = c_step } });
            },
        };
    }
}

/// Rewrites `m.fast_arm` (or splits `m.tail_branch_bb`'s fast edge into a fresh block) to
/// launch a speculative `W`-byte (`16`/`32`) SIMD check loop after one matching scalar byte,
/// leaving all slow-path backedges completely free of SIMD overhead.
fn vectorizeFastArmLoop(
    gpa: Allocator,
    func: *Func,
    m: *const FastArmLoop,
    vec_cfg: VecConfig,
) Allocator.Error!void {
    const ptr_int_ty = func.target.ptrIntType();
    const vec_bytes: u32 = @min(vec_cfg.vec_bytes, 32);
    const vec_ty: ScalarType = if (vec_bytes == 32) .v256 else .v128;
    const num_params: usize = m.num_params;

    // Snapshot live header params, param types, and terminator data before any
    // allocations can invalidate slices into `func.blocks`/`func.insts`/`func.extra`.
    var hdr_params: [MAX_FAST_ARM_PARAMS]InstId = undefined;
    var hdr_param_tys: [MAX_FAST_ARM_PARAMS]ScalarType = undefined;
    var old_back_args: [MAX_FAST_ARM_PARAMS]InstId = undefined;
    var old_exit_args: [MAX_FAST_ARM_EXIT_ARGS]InstId = undefined;
    var old_exit_args_len: usize = 0;
    var live_exit_bb: BlockId = .none;
    var old_loop_cond: InstId = .none;

    for (func.blockConst(m.header).params.items, 0..) |pid, pi| {
        hdr_params[pi] = pid;
        hdr_param_tys[pi] = func.instConst(pid).ty;
    }

    if (!m.needs_edge_split) {
        const fast_term_id = func.blockConst(m.fast_arm).terminator().?;
        assert(func.blockConst(m.fast_arm).insts.items[func.blockConst(m.fast_arm).insts.items.len - 1] == fast_term_id);
        const old_fast_term = func.instConst(fast_term_id).*;
        if (!m.is_top_tested) {
            const fbr = func.getBrIf(old_fast_term.data.br_if.payload);
            old_loop_cond = old_fast_term.data.br_if.cond;
            const back_slice = func.extraInsts(if (m.fast_back_on_then) fbr.then_args else fbr.else_args);
            const exit_slice = func.extraInsts(if (m.fast_back_on_then) fbr.else_args else fbr.then_args);
            live_exit_bb = if (m.fast_back_on_then) fbr.else_bb else fbr.then_bb;
            @memcpy(old_back_args[0..num_params], back_slice);
            old_exit_args_len = exit_slice.len;
            @memcpy(old_exit_args[0..exit_slice.len], exit_slice);
        } else {
            const back_slice = func.extraInsts(old_fast_term.data.jmp.args);
            @memcpy(old_back_args[0..num_params], back_slice);
            const hdr_term = func.instConst(func.blockConst(m.header).terminator().?);
            const hbr = func.getBrIf(hdr_term.data.br_if.payload);
            live_exit_bb = if (hbr.then_bb == m.branch_bb) hbr.else_bb else hbr.then_bb;
        }
    } else if (m.is_top_tested) {
        // Re-read the header's exit target in case an earlier vectorized loop redirected it.
        const hdr_term = func.instConst(func.blockConst(m.header).terminator().?);
        const hbr = func.getBrIf(hdr_term.data.br_if.payload);
        live_exit_bb = if (hbr.then_bb == m.branch_bb) hbr.else_bb else hbr.then_bb;
    } else {
        const fast_term = func.instConst(func.blockConst(m.fast_arm).terminator().?);
        const fbr = func.getBrIf(fast_term.data.br_if.payload);
        live_exit_bb = if (m.fast_back_on_then) fbr.else_bb else fbr.then_bb;
    }

    // Collect only updated header params as `vec_body` block params; unchanged params stay live
    // from `m.header` (which strictly dominates all emitted blocks).
    var upd_param_idx: [MAX_FAST_ARM_PARAMS]u32 = undefined;
    var param_to_upd: [MAX_FAST_ARM_PARAMS]u8 = @splat(0xff);
    var num_updated: usize = 0;
    for (0..num_params) |pi| {
        if (m.params[pi].is_updated) {
            param_to_upd[pi] = @intCast(num_updated);
            upd_param_idx[num_updated] = @intCast(pi);
            num_updated += 1;
        }
    }
    const iv_upd_slot = param_to_upd[m.iv_param_idx];
    assert(iv_upd_slot != 0xff);

    const is_single_ascii_movemask = m.num_preds == 1 and
        ((m.preds[0].pred == .ult and m.preds[0].thresh_const == 128) or
            (m.preds[0].pred == .ule and m.preds[0].thresh_const == 127));
    const is_single_ne_movemask = m.num_preds == 1 and m.preds[0].pred == .ne;
    const is_multi_pred = m.num_preds > 1;
    // When the byte predicate(s) map 1:1 to a `vmovemask` bitmask (`bit k == 1` iff lane `k`
    // mismatches), a SIMD mismatch can advance `vi` and all fast-arm accumulators by
    // `skip = ctz(mask)` in `[0, W-1]` before returning to the scalar loop — landing directly
    // on the mismatching byte instead of discarding `mask` and re-scanning `skip` matching bytes!
    const use_movemask_skip = is_single_ascii_movemask or is_single_ne_movemask or is_multi_pred;

    const launch_bb: BlockId = if (m.needs_edge_split) try func.addBlock(gpa) else m.fast_arm;
    const vec_guard = try func.addBlock(gpa);
    const vec_body = try func.addBlock(gpa);
    const vec_mismatch: BlockId = if (use_movemask_skip) try func.addBlock(gpa) else .none;
    const vec_step = try func.addBlock(gpa);
    const vec_tail_check: BlockId = if (m.can_exit_directly) try func.addBlock(gpa) else .none;

    var vec_params: [MAX_FAST_ARM_PARAMS]InstId = undefined;
    for (0..num_updated) |ui| {
        vec_params[ui] = try func.addBlockParam(gpa, vec_body, hdr_param_tys[upd_param_idx[ui]]);
    }

    // 1. Wire `launch_bb` (either rewriting dedicated `m.fast_arm` in place, or splitting
    //    `m.tail_branch_bb`'s fast edge into `launch_bb` so slow paths stay untouched).
    if (m.needs_edge_split) {
        if (!m.tail_is_select_jmp) {
            const tail_tid = func.blockConst(m.tail_branch_bb).terminator().?;
            const old_tbr = func.getBrIf(func.instConst(tail_tid).data.br_if.payload);
            const t_cond = func.instConst(tail_tid).data.br_if.cond;
            const slow_bb = if (m.tail_fast_on_then) old_tbr.else_bb else old_tbr.then_bb;
            const slow_slice = func.extraInsts(if (m.tail_fast_on_then) old_tbr.else_args else old_tbr.then_args);
            const slow_copy = try gpa.dupe(InstId, slow_slice);
            defer gpa.free(slow_copy);
            _ = func.blockPtr(m.tail_branch_bb).insts.pop();
            if (m.tail_fast_on_then) {
                _ = try func.addBrIf(gpa, m.tail_branch_bb, t_cond, launch_bb, &.{}, slow_bb, slow_copy);
            } else {
                _ = try func.addBrIf(gpa, m.tail_branch_bb, t_cond, slow_bb, slow_copy, launch_bb, &.{});
            }
        } else {
            // Split `jmp latch(args)` containing `select(tail_select_cond, ...)` into
            // `br_if tail_select_cond -> launch_bb, slow_select_bb`, where `slow_select_bb`
            // forwards the slow arm of every `select` into `m.fast_arm`.
            const tail_tid = func.blockConst(m.tail_branch_bb).terminator().?;
            const old_jmp = func.instConst(tail_tid).data.jmp;
            const latch_bb = old_jmp.target;
            var slow_latch_args: [MAX_FAST_ARM_PARAMS]InstId = undefined;
            const old_jmp_args = func.extraInsts(old_jmp.args);
            assert(old_jmp_args.len <= MAX_FAST_ARM_PARAMS);
            for (old_jmp_args, 0..) |ja, ai| {
                const ji = func.instConst(ja);
                if (ji.op == .select and ji.block == m.tail_branch_bb and ji.data.select.cond == m.tail_select_cond) {
                    slow_latch_args[ai] = if (m.tail_fast_on_then) ji.data.select.f else ji.data.select.t;
                } else {
                    slow_latch_args[ai] = ja;
                }
            }
            const slow_select_bb = try func.addBlock(gpa);
            _ = try func.addJmp(gpa, slow_select_bb, latch_bb, slow_latch_args[0..old_jmp_args.len]);
            _ = func.blockPtr(m.tail_branch_bb).insts.pop();
            if (m.tail_fast_on_then) {
                _ = try func.addBrIf(gpa, m.tail_branch_bb, m.tail_select_cond, launch_bb, &.{}, slow_select_bb, &.{});
            } else {
                _ = try func.addBrIf(gpa, m.tail_branch_bb, m.tail_select_cond, slow_select_bb, &.{}, launch_bb, &.{});
            }
        }

        // Materialize one scalar fast-arm step in `launch_bb` directly from `hdr_params`.
        for (0..num_params) |pi| {
            if (!m.params[pi].is_updated) {
                old_back_args[pi] = hdr_params[pi];
            } else {
                const ty = hdr_param_tys[pi];
                const c_step = try func.addIconst(gpa, launch_bb, ty, m.params[pi].step);
                old_back_args[pi] = try func.appendInst(gpa, launch_bb, .add, ty, .{
                    .bin = .{ .a = hdr_params[pi], .b = c_step },
                });
            }
        }
    } else {
        // Pop the old terminator BEFORE emitting `limit_val` or `has_more` so the new
        // terminator stays last in `launch_bb.insts`.
        _ = func.blockPtr(launch_bb).insts.pop();
    }

    const limit_val: InstId = if (m.limit_const) |imm|
        try func.addIconst(gpa, launch_bb, ptr_int_ty, imm)
    else
        m.limit_id;
    const iv1 = old_back_args[m.iv_param_idx];

    if (!m.is_top_tested and !m.needs_edge_split) {
        if (m.fast_back_on_then) {
            _ = try func.addBrIf(gpa, launch_bb, old_loop_cond, vec_guard, &.{}, live_exit_bb, old_exit_args[0..old_exit_args_len]);
        } else {
            _ = try func.addBrIf(gpa, launch_bb, old_loop_cond, live_exit_bb, old_exit_args[0..old_exit_args_len], vec_guard, &.{});
        }
    } else if (m.can_exit_directly) {
        const has_more = try func.appendInst(gpa, launch_bb, .icmp, .i1, .{
            .icmp = .{ .cond = .ult, .a = iv1, .b = limit_val },
        });
        var fast_exit_args: [MAX_FAST_ARM_EXIT_ARGS]InstId = undefined;
        try materializeExitArgs(
            gpa,
            func,
            launch_bb,
            m.exit_args[0..m.num_exit_args],
            m.params[0..num_params],
            hdr_params[0..num_params],
            old_back_args[0..num_params],
            fast_exit_args[0..m.num_exit_args],
            !m.is_top_tested,
        );
        _ = try func.addBrIf(gpa, launch_bb, has_more, vec_guard, &.{}, live_exit_bb, fast_exit_args[0..m.num_exit_args]);
    } else {
        // Top-tested loop with indirect exit via `m.header`: we already proved `iv < limit_val`
        // (unsigned) upon entering `branch_bb` and `iv1 = iv + 1`, so `iv1 <= limit_val` with
        // zero overflow and `rem = limit_val - iv1` never underflows (`rem == 0 < W` when
        // `iv1 == limit_val`). Jumping directly to `vec_guard` eliminates a redundant
        // `iv1 < limit_val` branch before `vec_guard` and lets `simplify_cfg` merge the blocks!
        _ = try func.addJmp(gpa, launch_bb, vec_guard, &.{});
    }

    // 2. `vec_guard`: verify `limit_val - iv1 >= W` and hoist predicate constants/splats.
    //    Also compute `vec_limit = limit_val - W` (hoistable out of `m.header` by post-vec
    //    LICM): inside `vec_step` we are guaranteed `limit_val >= W` and `vi_next <= limit_val`,
    //    so `vi_next <= vec_limit` is 100% equivalent to `limit_val - vi_next >= W` with 1 cmp!
    const rem = try func.appendInst(gpa, vec_guard, .sub, ptr_int_ty, .{
        .bin = .{ .a = limit_val, .b = iv1 },
    });
    const c_w = try func.addIconst(gpa, vec_guard, ptr_int_ty, vec_bytes);
    const vec_limit = try func.appendInst(gpa, vec_guard, .sub, ptr_int_ty, .{
        .bin = .{ .a = limit_val, .b = c_w },
    });
    const enough = try func.appendInst(gpa, vec_guard, .icmp, .i1, .{
        .icmp = .{ .cond = .uge, .a = rem, .b = c_w },
    });
    const c0_i32: InstId = if (use_movemask_skip)
        try func.addIconst(gpa, vec_guard, .i32, 0)
    else
        .none;

    // Hoist per-predicate splats (for `vmovemask` paths) or scalar threshold (for `vreduce`).
    var c_single_thresh: InstId = .none;
    var pred_splats: [MAX_FAST_ARM_PREDS]InstId = @splat(.none);
    if (!use_movemask_skip) {
        c_single_thresh = try func.addIconst(gpa, vec_guard, .i8, m.preds[0].thresh_const.?);
    } else {
        for (0..m.num_preds) |pi| {
            const pt = m.preds[pi];
            if ((pt.pred == .ult and pt.thresh_const == 128) or (pt.pred == .ule and pt.thresh_const == 127)) {
                continue;
            }
            const splat_scalar: InstId = switch (pt.pred) {
                .ne => if (pt.thresh_const) |c|
                    try func.addIconst(gpa, vec_guard, .i8, c)
                else
                    pt.thresh_val,
                .uge => try func.addIconst(gpa, vec_guard, .i8, pt.thresh_const.? - 1),
                .ugt => try func.addIconst(gpa, vec_guard, .i8, pt.thresh_const.?),
                .ult => try func.addIconst(gpa, vec_guard, .i8, pt.thresh_const.?),
                .ule => try func.addIconst(gpa, vec_guard, .i8, pt.thresh_const.? + 1),
            };
            pred_splats[pi] = try func.appendInst(gpa, vec_guard, .vsplat, vec_ty, .{
                .vsplat = .{ .elem = .i8, .a = splat_scalar },
            });
        }
    }

    var step_deltas: [MAX_FAST_ARM_PARAMS]InstId = undefined;
    for (0..num_updated) |ui| {
        const pidx = upd_param_idx[ui];
        const ty = hdr_param_tys[pidx];
        const delta = eval.maskBits(vec_bytes *% m.params[pidx].step, ty.bitSize(func.target));
        step_deltas[ui] = if (ty == ptr_int_ty and delta == vec_bytes)
            c_w
        else
            try func.addIconst(gpa, vec_guard, ty, delta);
    }

    var init_vec_args: [MAX_FAST_ARM_PARAMS]InstId = undefined;
    for (0..num_updated) |ui| {
        init_vec_args[ui] = old_back_args[upd_param_idx[ui]];
    }
    _ = try func.addBrIf(gpa, vec_guard, enough, vec_body, init_vec_args[0..num_updated], m.header, old_back_args[0..num_params]);

    // 3. `vec_body`: unaligned `W`-byte load (proven in-bounds by `vi + W <= limit_val`) and
    //    horizontal byte-predicate check.
    const vi = vec_params[iv_upd_slot];
    const vptr = try func.appendInst(gpa, vec_body, .ptr_add, .ptr, .{
        .bin = .{ .a = m.base_ptr, .b = vi },
    });
    const v = try func.appendInst(gpa, vec_body, .load, vec_ty, .{
        .load = .{ .ptr = vptr, .off = 0, .flags = MemFlags.fromAlign(1) },
    });
    if (use_movemask_skip) {
        var mask_vec: InstId = .none;
        for (0..m.num_preds) |pi| {
            const pt = m.preds[pi];
            const pm: InstId = if ((pt.pred == .ult and pt.thresh_const == 128) or
                (pt.pred == .ule and pt.thresh_const == 127))
                v
            else switch (pt.pred) {
                .ne => try func.appendInst(gpa, vec_body, .vcmp, vec_ty, .{
                    .vcmp = .{ .elem = .i8, .is_float = false, .cond = @backingInt(ICmpCond.eq), .a = v, .b = pred_splats[pi] },
                }),
                .uge, .ugt => blk_p: {
                    const clamped = try func.appendInst(gpa, vec_body, .vbin, vec_ty, .{
                        .vbin = .{ .op = .umin, .elem = .i8, .a = v, .b = pred_splats[pi] },
                    });
                    break :blk_p try func.appendInst(gpa, vec_body, .vcmp, vec_ty, .{
                        .vcmp = .{ .elem = .i8, .is_float = false, .cond = @backingInt(ICmpCond.eq), .a = v, .b = clamped },
                    });
                },
                .ult, .ule => blk_p: {
                    const clamped = try func.appendInst(gpa, vec_body, .vbin, vec_ty, .{
                        .vbin = .{ .op = .umax, .elem = .i8, .a = v, .b = pred_splats[pi] },
                    });
                    break :blk_p try func.appendInst(gpa, vec_body, .vcmp, vec_ty, .{
                        .vcmp = .{ .elem = .i8, .is_float = false, .cond = @backingInt(ICmpCond.eq), .a = v, .b = clamped },
                    });
                },
            };
            mask_vec = if (mask_vec == .none)
                pm
            else
                try func.appendInst(gpa, vec_body, .vbin, vec_ty, .{
                    .vbin = .{ .op = .bit_or, .elem = .i8, .a = mask_vec, .b = pm },
                });
        }
        const mask = try func.appendInst(gpa, vec_body, .vmovemask, .i32, .{
            .un = .{ .a = mask_vec },
        });
        const all_ok = try func.appendInst(gpa, vec_body, .icmp, .i1, .{
            .icmp = .{ .cond = .eq, .a = mask, .b = c0_i32 },
        });
        _ = try func.addBrIf(gpa, vec_body, all_ok, vec_step, &.{}, vec_mismatch, &.{});

        // 3b. `vec_mismatch`: `mask != 0` is guaranteed here, so `skip = ctz(mask)` is in
        //     `[0, W-1]` and bytes `0..skip-1` all matched the fast-arm predicate(s). Advance
        //     `vi` by `skip` and every updated accumulator by `skip *% step` in its exact width,
        //     landing directly on the mismatching byte `vi + skip < limit_val`!
        const skip32 = try func.appendInst(gpa, vec_mismatch, .ctz, .i32, .{
            .un = .{ .a = mask },
        });
        var skip_i8: InstId = .none;
        var skip_i16: InstId = .none;
        var skip_i64: InstId = .none;
        var partial_resume_args: [MAX_FAST_ARM_PARAMS]InstId = undefined;
        for (0..num_params) |pi| {
            const ui = param_to_upd[pi];
            if (ui == 0xff) {
                partial_resume_args[pi] = hdr_params[pi];
                continue;
            }
            const ty = hdr_param_tys[pi];
            const skip_ty: InstId = switch (ty) {
                .i32 => skip32,
                .i64 => blk: {
                    if (skip_i64 == .none) {
                        skip_i64 = try func.appendInst(gpa, vec_mismatch, .zext, .i64, .{ .un = .{ .a = skip32 } });
                    }
                    break :blk skip_i64;
                },
                .i16 => blk: {
                    if (skip_i16 == .none) {
                        skip_i16 = try func.appendInst(gpa, vec_mismatch, .trunc, .i16, .{ .un = .{ .a = skip32 } });
                    }
                    break :blk skip_i16;
                },
                .i8 => blk: {
                    if (skip_i8 == .none) {
                        skip_i8 = try func.appendInst(gpa, vec_mismatch, .trunc, .i8, .{ .un = .{ .a = skip32 } });
                    }
                    break :blk skip_i8;
                },
                else => unreachable,
            };
            const step = m.params[pi].step;
            const neg1 = eval.maskBits(@bitCast(@as(i64, -1)), ty.bitSize(func.target));
            partial_resume_args[pi] = if (step == 1)
                try func.appendInst(gpa, vec_mismatch, .add, ty, .{ .bin = .{ .a = vec_params[ui], .b = skip_ty } })
            else if (step == neg1)
                try func.appendInst(gpa, vec_mismatch, .sub, ty, .{ .bin = .{ .a = vec_params[ui], .b = skip_ty } })
            else if (step > 1 and (step & (step - 1)) == 0) blk: {
                const c_sh = try func.addIconst(gpa, vec_mismatch, ty, @ctz(step));
                const delta = try func.appendInst(gpa, vec_mismatch, .shl, ty, .{ .bin = .{ .a = skip_ty, .b = c_sh } });
                break :blk try func.appendInst(gpa, vec_mismatch, .add, ty, .{ .bin = .{ .a = vec_params[ui], .b = delta } });
            } else blk: {
                const c_step = try func.addIconst(gpa, vec_mismatch, ty, step);
                const delta = try func.appendInst(gpa, vec_mismatch, .mul, ty, .{ .bin = .{ .a = skip_ty, .b = c_step } });
                break :blk try func.appendInst(gpa, vec_mismatch, .add, ty, .{ .bin = .{ .a = vec_params[ui], .b = delta } });
            };
        }
        _ = try func.addJmp(gpa, vec_mismatch, m.header, partial_resume_args[0..num_params]);
    } else {
        const all_ok: InstId = switch (m.preds[0].pred) {
            .ult, .ule => blk: {
                const max_b = try func.appendInst(gpa, vec_body, .vreduce, .i8, .{
                    .vred = .{ .op = .umax, .elem = .i8, .a = v },
                });
                const cmp_cond: ICmpCond = if (m.preds[0].pred == .ult) .ult else .ule;
                break :blk try func.appendInst(gpa, vec_body, .icmp, .i1, .{
                    .icmp = .{ .cond = cmp_cond, .a = max_b, .b = c_single_thresh },
                });
            },
            .ugt, .uge => blk: {
                const min_b = try func.appendInst(gpa, vec_body, .vreduce, .i8, .{
                    .vred = .{ .op = .umin, .elem = .i8, .a = v },
                });
                const cmp_cond: ICmpCond = if (m.preds[0].pred == .ugt) .ugt else .uge;
                break :blk try func.appendInst(gpa, vec_body, .icmp, .i1, .{
                    .icmp = .{ .cond = cmp_cond, .a = min_b, .b = c_single_thresh },
                });
            },
            .ne => unreachable,
        };
        var scalar_resume_args: [MAX_FAST_ARM_PARAMS]InstId = undefined;
        for (0..num_params) |pi| {
            const ui = param_to_upd[pi];
            scalar_resume_args[pi] = if (ui != 0xff) vec_params[ui] else hdr_params[pi];
        }
        _ = try func.addBrIf(gpa, vec_body, all_ok, vec_step, &.{}, m.header, scalar_resume_args[0..num_params]);
    }

    // 4. `vec_step`: advance cursor and updated accumulators by `W *% step` in their exact widths.
    var vacc_next: [MAX_FAST_ARM_PARAMS]InstId = undefined;
    var after_vals: [MAX_FAST_ARM_PARAMS]InstId = undefined;
    for (0..num_params) |pi| {
        const ui = param_to_upd[pi];
        if (ui != 0xff) {
            const next_val = try func.appendInst(gpa, vec_step, .add, hdr_param_tys[pi], .{
                .bin = .{ .a = vec_params[ui], .b = step_deltas[ui] },
            });
            vacc_next[ui] = next_val;
            after_vals[pi] = next_val;
        } else {
            after_vals[pi] = hdr_params[pi];
        }
    }
    const vi_next = vacc_next[iv_upd_slot];
    const more_vec = try func.appendInst(gpa, vec_step, .icmp, .i1, .{
        .icmp = .{ .cond = .ule, .a = vi_next, .b = vec_limit },
    });

    if (m.can_exit_directly) {
        _ = try func.addBrIf(gpa, vec_step, more_vec, vec_body, vacc_next[0..num_updated], vec_tail_check, &.{});

        // 5. `vec_tail_check`: resume scalar `header` if `vi_next < limit_val`, else exit directly.
        const more_scalar = try func.appendInst(gpa, vec_tail_check, .icmp, .i1, .{
            .icmp = .{ .cond = .ult, .a = vi_next, .b = limit_val },
        });
        var remapped_exit_args: [MAX_FAST_ARM_EXIT_ARGS]InstId = undefined;
        try materializeExitArgs(
            gpa,
            func,
            vec_tail_check,
            m.exit_args[0..m.num_exit_args],
            m.params[0..num_params],
            hdr_params[0..num_params],
            after_vals[0..num_params],
            remapped_exit_args[0..m.num_exit_args],
            !m.is_top_tested,
        );
        _ = try func.addBrIf(gpa, vec_tail_check, more_scalar, m.header, after_vals[0..num_params], live_exit_bb, remapped_exit_args[0..m.num_exit_args]);
    } else {
        _ = try func.addBrIf(gpa, vec_step, more_vec, vec_body, vacc_next[0..num_updated], m.header, after_vals[0..num_params]);
    }
}

// ---------------------------------------------------------------------------
// Page-Safe Unbounded Sentinel-Search Loop Vectorization (`strlen`/`span`/etc.)
// ---------------------------------------------------------------------------

/// Recipe for materializing one exit-edge argument of a vectorized sentinel scan loop.
const SentinelExitArg = union(enum) {
    invariant: InstId,
    const_int: struct { ty: ScalarType, val: u64 },
    /// Index (`i64`) or pointer (`ptr`) of the first matching sentinel byte.
    matched_iv,
    /// `matched_iv - 1`, used when a rotated loop passes its pre-increment IV on exit.
    matched_iv_minus_one,
};

/// Flat descriptor for a matched unbounded byte-sentinel search loop (`while (p[i] != s) i += 1`
/// or `while (p.* != s) p += 1`, in rotated 1-block or unrotated 1/2-block CFG form).
///
/// Why page-safe: because `W` (16 or 32 bytes) divides every hardware page size (`>= 4096`),
/// aligning the initial pointer down to `start_ptr & ~(W - 1)` reads strictly within the exact
/// same mapped page as `start_ptr`. Shifting out lanes below `start_ptr` (`m0 >> misalign`)
/// ensures we never inspect bytes before `start_ptr` and only advance to `aligned_ptr + W`
/// when no sentinel occurred in `[start_ptr, aligned_ptr + W)`, proving every subsequent
/// `W`-byte aligned load also lies inside a mapped page before or containing the sentinel.
const SentinelScanLoop = struct {
    header: BlockId,
    /// Latch block for unrotated 2-block loops; `.none` for 1-block loops.
    body: BlockId,
    exit_bb: BlockId,
    /// True iff `header`'s `br_if` continues the loop on `then_bb` (so the live exit target is
    /// `else_bb`); used to re-read `live_exit_bb` after earlier loop passes redirect headers.
    cont_on_then: bool,
    /// True for pointer-IV loops (`ptr` param stepped by `+1`); false for `i64` index-IV loops.
    is_ptr_iv: bool,
    /// True when the loop increments `iv` before loading (`iv_next = iv + 1; load base[iv_next]`).
    is_rotated: bool,
    /// Dominating base pointer for index-IV loops (`.none` for pointer-IV loops).
    base_ptr: InstId,
    /// Constant byte offset folded into the byte load instruction (typically 0).
    load_off: i32,
    /// Constant sentinel byte if known at compile time, else `null` (use `sentinel_val`).
    sentinel_const: ?u8,
    /// Dominating loop-invariant `.i8` sentinel value when `sentinel_const == null`.
    sentinel_val: InstId,
    /// Original loop IV value (`iv_param` or `iv_next`) corresponding to the loaded sentinel
    /// byte; when `has_ext_use_loaded_iv` is true (single-predecessor `exit_bb` dominated by
    /// `header`, e.g. pre-rotation `std.mem.findSentinel`), external uses of `loaded_iv` are
    /// rewritten to the unified `vec_exit` block parameter.
    loaded_iv: InstId,
    has_ext_use_loaded_iv: bool = false,
    num_exit_args: u8,
    exit_args: [MAX_FAST_ARM_EXIT_ARGS]SentinelExitArg = undefined,
};

/// Recognizes a pure, single-IV unbounded byte sentinel scan loop (`load i8`, `icmp ne/eq`
/// against a constant or loop-invariant byte, step `+1`) with zero external uses of loop-body
/// values outside the exit edge arguments.
fn matchSentinelScanLoop(
    func: *const Func,
    cfg: *const Cfg,
    lid: LoopId,
    vec_cfg: VecConfig,
) ?SentinelScanLoop {
    if (func.target.ptr_bits != 64 or func.target.endian != .little) return null;
    if (vec_cfg.vec_bytes < 16) return null;

    const lp = cfg.loops[lid.index()];
    if (lp.blocks_len != 1 and lp.blocks_len != 2) return null;
    const header = lp.header;
    const hdr_blk = func.blockConst(header);
    if (hdr_blk.params.items.len != 1) return null;

    const iv_param = hdr_blk.params.items[0];
    const iv_ty = func.instConst(iv_param).ty;
    const is_ptr_iv = (iv_ty == .ptr);
    if (!is_ptr_iv and iv_ty != .i64) return null;

    const hdr_term_id = hdr_blk.terminator() orelse return null;
    const hdr_term = func.instConst(hdr_term_id);
    if (hdr_term.op != .br_if) return null;
    const hbr = func.getBrIf(hdr_term.data.br_if.payload);
    if (hbr.then_bb == hbr.else_bb) return null;

    const cond_id = hdr_term.data.br_if.cond;
    const cond_inst = func.instConst(cond_id);
    if (cond_inst.op != .icmp or cond_inst.block != header) return null;

    const then_in_loop = cfg.block_loop[hbr.then_bb.index()] == lid;
    const else_in_loop = cfg.block_loop[hbr.else_bb.index()] == lid;
    if (then_in_loop == else_in_loop) return null;

    const cont_on_then = then_in_loop;
    const cont_bb = if (cont_on_then) hbr.then_bb else hbr.else_bb;
    const exit_bb = if (cont_on_then) hbr.else_bb else hbr.then_bb;
    if (exit_bb == header) return null;

    // Validate 1-block vs 2-block loop CFG and extract the backedge IV argument `iv_next`.
    var body: BlockId = .none;
    var iv_next: InstId = .none;
    if (lp.blocks_len == 1) {
        if (cont_bb != header) return null;
        const back_args = func.extraInsts(if (cont_on_then) hbr.then_args else hbr.else_args);
        if (back_args.len != 1) return null;
        iv_next = back_args[0];
    } else {
        if (cont_bb == header or cont_bb == exit_bb) return null;
        body = cont_bb;
        const to_body_args = func.extraInsts(if (cont_on_then) hbr.then_args else hbr.else_args);
        if (to_body_args.len != 0) return null;
        const body_blk = func.blockConst(body);
        if (body_blk.params.items.len != 0) return null;
        const body_preds = cfg.preds(body);
        if (body_preds.len != 1 or body_preds[0] != header) return null;
        const body_tid = body_blk.terminator() orelse return null;
        const body_term = func.instConst(body_tid);
        if (body_term.op != .jmp or body_term.data.jmp.target != header) return null;
        if (!blockHasOnlyPureInsts(func, body_blk, body_tid, .none)) return null;
        const back_args = func.extraInsts(body_term.data.jmp.args);
        if (back_args.len != 1) return null;
        iv_next = back_args[0];
    }

    // Check `cond` tests `byte_load != sentinel` along the continue edge.
    const want_cond: ICmpCond = if (cont_on_then) .ne else .eq;
    if (cond_inst.data.icmp.cond != want_cond) return null;

    const a_id = cond_inst.data.icmp.a;
    const b_id = cond_inst.data.icmp.b;
    const a_inst = func.instConst(a_id);
    const b_inst = func.instConst(b_id);
    const byte_load_id: InstId, const sentinel_id: InstId =
        if (a_inst.op == .load and a_inst.ty == .i8 and a_inst.block == header)
            .{ a_id, b_id }
        else if (b_inst.op == .load and b_inst.ty == .i8 and b_inst.block == header)
            .{ b_id, a_id }
        else
            return null;

    // Header must be pure aside from the single non-volatile, non-atomic byte load and `br_if`.
    if (!blockHasOnlyPureInsts(func, hdr_blk, hdr_term_id, byte_load_id)) return null;
    const byte_load = func.instConst(byte_load_id);
    if (byte_load.data.load.flags.is_volatile or byte_load.data.load.flags.is_atomic) return null;

    const sentinel_inst = func.instConst(sentinel_id);
    if (sentinel_inst.ty != .i8) return null;
    var sentinel_const: ?u8 = null;
    var sentinel_val: InstId = .none;
    if (getConstInt(func, sentinel_id)) |sc| {
        if (sc > 0xff) return null;
        sentinel_const = @intCast(sc);
    } else {
        if (cfg.block_loop[sentinel_inst.block.index()] == lid or !cfg.dominates(sentinel_inst.block, header)) {
            return null;
        }
        sentinel_val = sentinel_id;
    }

    // Verify `iv_next == iv_param + 1` (either `add` for `i64` or `ptr_add` for `ptr`).
    const iv_next_inst = func.instConst(iv_next);
    if (iv_next_inst.block != header and iv_next_inst.block != body) return null;
    if (is_ptr_iv) {
        if (iv_next_inst.op != .ptr_add) return null;
        if (iv_next_inst.data.bin.a != iv_param) return null;
        if ((getConstInt(func, iv_next_inst.data.bin.b) orelse return null) != 1) return null;
    } else {
        if (iv_next_inst.op != .add) return null;
        const step_ok = (iv_next_inst.data.bin.a == iv_param and (getConstInt(func, iv_next_inst.data.bin.b) orelse 0) == 1) or
            (iv_next_inst.data.bin.b == iv_param and (getConstInt(func, iv_next_inst.data.bin.a) orelse 0) == 1);
        if (!step_ok) return null;
    }

    // Match the load pointer against `base + iv` (unrotated) or `base + iv_next` (rotated).
    var is_rotated = false;
    var base_ptr: InstId = .none;
    const load_ptr = byte_load.data.load.ptr;
    if (is_ptr_iv) {
        if (load_ptr == iv_param) {
            is_rotated = false;
        } else if (load_ptr == iv_next) {
            is_rotated = true;
        } else {
            return null;
        }
    } else {
        const lpi = func.instConst(load_ptr);
        if (lpi.op != .ptr_add or lpi.block != header) return null;
        base_ptr = lpi.data.bin.a;
        const base_blk = func.instConst(base_ptr).block;
        if (cfg.block_loop[base_blk.index()] == lid or !cfg.dominates(base_blk, header)) return null;
        if (lpi.data.bin.b == iv_param) {
            is_rotated = false;
        } else if (lpi.data.bin.b == iv_next) {
            is_rotated = true;
        } else {
            return null;
        }
    }
    const loaded_iv: InstId = if (is_rotated) iv_next else iv_param;

    // Classify every exit-edge argument so it can be materialized after `ctz(mask)`.
    const exit_slice = func.extraInsts(if (cont_on_then) hbr.else_args else hbr.then_args);
    if (exit_slice.len > MAX_FAST_ARM_EXIT_ARGS) return null;
    var exit_args: [MAX_FAST_ARM_EXIT_ARGS]SentinelExitArg = undefined;
    for (exit_slice, 0..) |ea, ei| {
        if (ea == loaded_iv) {
            exit_args[ei] = .matched_iv;
        } else if (is_rotated and ea == iv_param) {
            exit_args[ei] = .matched_iv_minus_one;
        } else if (getConstInt(func, ea)) |cv| {
            exit_args[ei] = .{ .const_int = .{ .ty = func.instConst(ea).ty, .val = cv } };
        } else {
            const eblk = func.instConst(ea).block;
            if (cfg.block_loop[eblk.index()] == lid or !cfg.dominates(eblk, header)) return null;
            exit_args[ei] = .{ .invariant = ea };
        }
    }

    // Soundness guard: no instruction outside the loop may directly reference any value
    // defined in `header` or `body`, EXCEPT that when `exit_bb` has `header` as its unique
    // predecessor (e.g. unrotated `while (p[i] != 0) i += 1; return i;` before loop rotation),
    // external uses of `loaded_iv` are provably dominated by `vec_exit` and rewritten cleanly.
    const exit_unique_pred = blk_up: {
        const ep = cfg.preds(exit_bb);
        break :blk_up ep.len == 1 and ep[0] == header;
    };
    const ExtCheck = struct {
        func: *const Func,
        header: BlockId,
        body: BlockId,
        loaded_iv: InstId,
        allow_loaded_iv: bool,
        saw_loaded_iv: bool = false,
        bad: bool = false,

        fn visit(self: *@This(), op: InstId) error{}!void {
            if (self.bad or op == .none) return;
            const b = self.func.instConst(op).block;
            if (b == self.header or (self.body != .none and b == self.body)) {
                if (self.allow_loaded_iv and op == self.loaded_iv) {
                    self.saw_loaded_iv = true;
                    return;
                }
                self.bad = true;
            }
        }
    };
    var chk: ExtCheck = .{
        .func = func,
        .header = header,
        .body = body,
        .loaded_iv = loaded_iv,
        .allow_loaded_iv = exit_unique_pred,
    };
    for (func.blocks.items, 0..) |*blk, bi| {
        const bid = BlockId.fromIndex(@intCast(bi));
        if (bid == header or (body != .none and bid == body)) continue;
        for (blk.insts.items) |iid| {
            func.forEachOperand(func.instConst(iid), &chk, error{}, ExtCheck.visit) catch unreachable;
            if (chk.bad) return null;
        }
    }

    return .{
        .header = header,
        .body = body,
        .exit_bb = exit_bb,
        .cont_on_then = cont_on_then,
        .is_ptr_iv = is_ptr_iv,
        .is_rotated = is_rotated,
        .base_ptr = base_ptr,
        .load_off = byte_load.data.load.off,
        .sentinel_const = sentinel_const,
        .sentinel_val = sentinel_val,
        .loaded_iv = loaded_iv,
        .has_ext_use_loaded_iv = chk.saw_loaded_iv,
        .num_exit_args = @intCast(exit_slice.len),
        .exit_args = exit_args,
    };
}

/// Materializes remapped exit-edge arguments for a vectorized sentinel scan exit block.
fn materializeSentinelExitArgs(
    gpa: Allocator,
    func: *Func,
    bb: BlockId,
    recipes: []const SentinelExitArg,
    is_ptr_iv: bool,
    matched_iv: InstId,
    out_args: []InstId,
) Allocator.Error!void {
    assert(recipes.len == out_args.len);
    for (recipes, 0..) |rec, ei| {
        out_args[ei] = switch (rec) {
            .invariant => |inv| inv,
            .const_int => |ci| try func.addIconst(gpa, bb, ci.ty, ci.val),
            .matched_iv => matched_iv,
            .matched_iv_minus_one => if (is_ptr_iv) blk: {
                const neg1 = try func.addIconst(gpa, bb, .i64, @bitCast(@as(i64, -1)));
                break :blk try func.appendInst(gpa, bb, .ptr_add, .ptr, .{ .bin = .{ .a = matched_iv, .b = neg1 } });
            } else blk: {
                const c1 = try func.addIconst(gpa, bb, .i64, 1);
                break :blk try func.appendInst(gpa, bb, .sub, .i64, .{ .bin = .{ .a = matched_iv, .b = c1 } });
            },
        };
    }
}

/// Rewrites a matched sentinel scan loop in place into a page-safe aligned `v256`/`v128`
/// `vcmp(.eq, .i8)` + `vmovemask` + `ctz` search loop:
///   - `header` aligns `start_ptr` down to a `W`-byte boundary, loads the initial aligned vector,
///     shifts out lanes below `start_ptr` (`m0 >> misalign`), and branches directly to `vec_found0`
///     on hit or enters the tight 6-instruction aligned `vec_loop` at `aligned_ptr + W`.
///   - `vec_loop` advances `next_ptr = ptr_add(cur_ptr, W)` immediately after the vector load and
///     passes `next_ptr` (not `cur_ptr`) to `vec_found`, so `cur_ptr` dies in-place and coalesces
///     to a single `add $W, reg` with zero loop-body register moves.
fn vectorizeSentinelScanLoop(
    gpa: Allocator,
    func: *Func,
    m: *const SentinelScanLoop,
    vec_cfg: VecConfig,
    remaining_sentinel_cands: []SentinelScanLoop,
) Allocator.Error!void {
    const vec_bytes: u32 = @min(vec_cfg.vec_bytes, 32);
    const vec_ty: ScalarType = if (vec_bytes == 32) .v256 else .v128;
    const align_mask: u64 = vec_bytes - 1;
    const iv_param = func.blockConst(m.header).params.items[0];

    // Snapshot the live exit target from `m.header`'s current `br_if` terminator BEFORE clearing
    // `m.header.insts`: an earlier `vectorizeSlpLoop`/`vectorizeLoop` pass may have retargeted
    // `m.exit_bb` to its new `pack_bb`/`vec_entry` via `redirectOutsidePreds`.
    const live_hdr_term = func.instConst(func.blockConst(m.header).terminator().?);
    const live_hbr = func.getBrIf(live_hdr_term.data.br_if.payload);
    const live_exit_bb = if (m.cont_on_then) live_hbr.else_bb else live_hbr.then_bb;

    const vec_found0 = try func.addBlock(gpa);
    const vec_loop = try func.addBlock(gpa);
    const vec_found = try func.addBlock(gpa);
    const vec_exit = try func.addBlock(gpa);
    const cur_ptr = try func.addBlockParam(gpa, vec_loop, .ptr);
    const found_iv_ty: ScalarType = if (m.is_ptr_iv) .ptr else .i64;
    const merged_found_iv = try func.addBlockParam(gpa, vec_exit, found_iv_ty);

    func.blockPtr(m.header).insts.clearRetainingCapacity();
    if (m.body != .none) {
        func.blockPtr(m.body).insts.clearRetainingCapacity();
        _ = try func.appendInst(gpa, m.body, .unreach, .void, .{ .none = {} });
    }

    // 1. `header`: compute `start_iv`, `start_ptr`, `v_sentinel`, and run the page-safe first check.
    const start_iv: InstId = if (!m.is_rotated) iv_param else if (m.is_ptr_iv) blk: {
        const c1 = try func.addIconst(gpa, m.header, .i64, 1);
        break :blk try func.appendInst(gpa, m.header, .ptr_add, .ptr, .{ .bin = .{ .a = iv_param, .b = c1 } });
    } else blk: {
        const c1 = try func.addIconst(gpa, m.header, .i64, 1);
        break :blk try func.appendInst(gpa, m.header, .add, .i64, .{ .bin = .{ .a = iv_param, .b = c1 } });
    };

    var start_ptr: InstId = if (m.is_ptr_iv)
        start_iv
    else
        try func.appendInst(gpa, m.header, .ptr_add, .ptr, .{ .bin = .{ .a = m.base_ptr, .b = start_iv } });
    if (m.load_off != 0) {
        const off_c = try func.addIconst(gpa, m.header, .i64, @bitCast(@as(i64, m.load_off)));
        start_ptr = try func.appendInst(gpa, m.header, .ptr_add, .ptr, .{ .bin = .{ .a = start_ptr, .b = off_c } });
    }

    const v_sentinel: InstId = if (m.sentinel_const != null and m.sentinel_const.? == 0)
        try func.appendInst(gpa, m.header, .vzero, vec_ty, .{ .none = {} })
    else blk: {
        const s_val = if (m.sentinel_const) |sc|
            try func.addIconst(gpa, m.header, .i8, sc)
        else
            m.sentinel_val;
        break :blk try func.appendInst(gpa, m.header, .vsplat, vec_ty, .{
            .vsplat = .{ .elem = .i8, .a = s_val },
        });
    };

    const start_int = try func.appendInst(gpa, m.header, .ptr_to_int, .i64, .{ .un = .{ .a = start_ptr } });
    const c_amask = try func.addIconst(gpa, m.header, .i64, align_mask);
    const misalign64 = try func.appendInst(gpa, m.header, .bit_and, .i64, .{ .bin = .{ .a = start_int, .b = c_amask } });
    const c_inv_mask = try func.addIconst(gpa, m.header, .i64, ~align_mask);
    const aligned_int = try func.appendInst(gpa, m.header, .bit_and, .i64, .{ .bin = .{ .a = start_int, .b = c_inv_mask } });
    const aligned_ptr = try func.appendInst(gpa, m.header, .int_to_ptr, .ptr, .{ .un = .{ .a = aligned_int } });

    const vec_flags = MemFlags.fromAlign(vec_bytes);
    const v0 = try func.appendInst(gpa, m.header, .load, vec_ty, .{
        .load = .{ .ptr = aligned_ptr, .off = 0, .flags = vec_flags },
    });
    const cmp0 = try func.appendInst(gpa, m.header, .vcmp, vec_ty, .{
        .vcmp = .{ .elem = .i8, .is_float = false, .cond = @backingInt(ICmpCond.eq), .a = v0, .b = v_sentinel },
    });
    const m0 = try func.appendInst(gpa, m.header, .vmovemask, .i32, .{ .un = .{ .a = cmp0 } });
    const misalign32 = try func.appendInst(gpa, m.header, .trunc, .i32, .{ .un = .{ .a = misalign64 } });
    const m0_sh = try func.appendInst(gpa, m.header, .shr_u, .i32, .{ .bin = .{ .a = m0, .b = misalign32 } });
    const c0_32 = try func.addIconst(gpa, m.header, .i32, 0);
    const hit0 = try func.appendInst(gpa, m.header, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = m0_sh, .b = c0_32 } });
    const c_w = try func.addIconst(gpa, m.header, .i64, vec_bytes);
    const first_loop_ptr = try func.appendInst(gpa, m.header, .ptr_add, .ptr, .{ .bin = .{ .a = aligned_ptr, .b = c_w } });
    _ = try func.addBrIf(gpa, m.header, hit0, vec_found0, &.{}, vec_loop, &.{first_loop_ptr});

    // 2. `vec_found0`: sentinel found inside the first aligned block.
    const tz0 = try func.appendInst(gpa, vec_found0, .ctz, .i32, .{ .un = .{ .a = m0_sh } });
    const tz0_64 = try func.appendInst(gpa, vec_found0, .zext, .i64, .{ .un = .{ .a = tz0 } });
    const matched_iv0 = if (m.is_ptr_iv)
        try func.appendInst(gpa, vec_found0, .ptr_add, .ptr, .{ .bin = .{ .a = start_iv, .b = tz0_64 } })
    else
        try func.appendInst(gpa, vec_found0, .add, .i64, .{ .bin = .{ .a = start_iv, .b = tz0_64 } });
    _ = try func.addJmp(gpa, vec_found0, vec_exit, &.{matched_iv0});

    // 3. `vec_loop`: aligned `W`-byte hot loop (`vmovdqu` + `add $W` + `vpcmpeqb` + `vpmovmskb` + `test` + `jz`).
    const v = try func.appendInst(gpa, vec_loop, .load, vec_ty, .{
        .load = .{ .ptr = cur_ptr, .off = 0, .flags = vec_flags },
    });
    const next_ptr = try func.appendInst(gpa, vec_loop, .ptr_add, .ptr, .{ .bin = .{ .a = cur_ptr, .b = c_w } });
    const cmp = try func.appendInst(gpa, vec_loop, .vcmp, vec_ty, .{
        .vcmp = .{ .elem = .i8, .is_float = false, .cond = @backingInt(ICmpCond.eq), .a = v, .b = v_sentinel },
    });
    const mask = try func.appendInst(gpa, vec_loop, .vmovemask, .i32, .{ .un = .{ .a = cmp } });
    const hit = try func.appendInst(gpa, vec_loop, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = mask, .b = c0_32 } });
    _ = try func.addBrIf(gpa, vec_loop, hit, vec_found, &.{}, vec_loop, &.{next_ptr});

    // 4. `vec_found`: sentinel found at `(next_ptr - W) + ctz(mask)`.
    const tz = try func.appendInst(gpa, vec_found, .ctz, .i32, .{ .un = .{ .a = mask } });
    const tz64 = try func.appendInst(gpa, vec_found, .zext, .i64, .{ .un = .{ .a = tz } });
    const next_int = try func.appendInst(gpa, vec_found, .ptr_to_int, .i64, .{ .un = .{ .a = next_ptr } });
    const cur_int = try func.appendInst(gpa, vec_found, .sub, .i64, .{ .bin = .{ .a = next_int, .b = c_w } });
    const delta_base = try func.appendInst(gpa, vec_found, .sub, .i64, .{ .bin = .{ .a = cur_int, .b = start_int } });
    const delta = try func.appendInst(gpa, vec_found, .add, .i64, .{ .bin = .{ .a = delta_base, .b = tz64 } });
    const matched_iv = if (m.is_ptr_iv)
        try func.appendInst(gpa, vec_found, .ptr_add, .ptr, .{ .bin = .{ .a = start_iv, .b = delta } })
    else
        try func.appendInst(gpa, vec_found, .add, .i64, .{ .bin = .{ .a = start_iv, .b = delta } });
    _ = try func.addJmp(gpa, vec_found, vec_exit, &.{matched_iv});

    // 5. `vec_exit`: materialize exit edge args and rewrite any direct external uses of `loaded_iv`
    //    (when `exit_bb` had `header` as its unique predecessor, so `vec_exit` strictly dominates it).
    var exit_args_out: [MAX_FAST_ARM_EXIT_ARGS]InstId = undefined;
    try materializeSentinelExitArgs(
        gpa,
        func,
        vec_exit,
        m.exit_args[0..m.num_exit_args],
        m.is_ptr_iv,
        merged_found_iv,
        exit_args_out[0..m.num_exit_args],
    );
    _ = try func.addJmp(gpa, vec_exit, live_exit_bb, exit_args_out[0..m.num_exit_args]);

    if (m.has_ext_use_loaded_iv) {
        const RemapCtx = struct {
            old: InstId,
            new: InstId,
            fn map(self: @This(), op: InstId) InstId {
                return if (op == self.old) self.new else op;
            }
        };
        const rctx: RemapCtx = .{ .old = m.loaded_iv, .new = merged_found_iv };
        for (func.blocks.items, 0..) |*blk, bi| {
            const bid = BlockId.fromIndex(@intCast(bi));
            if (bid == m.header or bid == vec_found0 or bid == vec_loop or bid == vec_found or bid == vec_exit or
                (m.body != .none and bid == m.body))
            {
                continue;
            }
            for (blk.insts.items) |iid| {
                func.remapOperands(func.instPtr(iid), rctx, RemapCtx.map);
            }
        }
        // Keep cached `InstId`s in subsequent sentinel candidates synchronized so chained
        // sentinel scans (where loop 2 starts from loop 1's matched pointer/index) never
        // read the stale pre-loop `iv_param` or deleted rotated `iv_next`.
        for (remaining_sentinel_cands) |*rem| {
            if (rem.base_ptr == m.loaded_iv) rem.base_ptr = merged_found_iv;
            if (rem.sentinel_val == m.loaded_iv) rem.sentinel_val = merged_found_iv;
            for (rem.exit_args[0..rem.num_exit_args]) |*ea| {
                switch (ea.*) {
                    .invariant => |inv| if (inv == m.loaded_iv) {
                        ea.* = .{ .invariant = merged_found_iv };
                    },
                    else => {},
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Provably Disjoint Contiguous Scalar Copy-Run Vectorization
// ---------------------------------------------------------------------------

const ConstPtrDecomp = struct {
    base: InstId,
    byte_off: i64,
};

fn decomposeConstPtr(func: *const Func, ptr_id: InstId, init_off: i32) ConstPtrDecomp {
    var cur = ptr_id;
    var off: i64 = init_off;
    var depth: u32 = 0;
    while (depth < 4) : (depth += 1) {
        const inst = func.instConst(cur);
        if (inst.op == .ptr_add) {
            if (getConstInt(func, inst.data.bin.b)) |c| {
                const cs: i64 = @bitCast(c);
                const sum = std.math.add(i64, off, cs) catch break;
                off = sum;
                cur = inst.data.bin.a;
                continue;
            }
        }
        break;
    }
    return .{ .base = cur, .byte_off = off };
}

/// Returns true iff `[dst_base + dst_off, +len)` and `[src_base + src_off, +len)` are
/// mathematically guaranteed not to overlap, making widening consecutive scalar loads+stores
/// into `v128`/`v256` copies 100% sound.
fn areCopyRunsProvablyDisjoint(
    func: *const Func,
    dst_base: InstId,
    src_base: InstId,
    dst_off: i64,
    src_off: i64,
    run_bytes: i64,
) bool {
    if (dst_base == src_base) {
        const diff = dst_off - src_off;
        const abs_diff: i64 = if (diff < 0) -diff else diff;
        return abs_diff >= run_bytes;
    }
    const d_inst = func.instConst(dst_base);
    const s_inst = func.instConst(src_base);
    const d_is_slot = d_inst.op == .stack_addr;
    const s_is_slot = s_inst.op == .stack_addr;
    if (d_is_slot and s_is_slot) {
        return d_inst.data.slot_off.slot != s_inst.data.slot_off.slot;
    }
    // A local stack slot of this activation can never alias an incoming entry pointer
    // parameter (allocated before this frame existed) or a read-only `.uav` symbol.
    const d_is_entry_param = d_inst.op == .block_param and d_inst.block.index() == 0;
    const s_is_entry_param = s_inst.op == .block_param and s_inst.block.index() == 0;
    const d_is_uav = d_inst.op == .sym_addr and d_inst.data.sym.kind == .uav;
    const s_is_uav = s_inst.op == .sym_addr and s_inst.data.sym.kind == .uav;
    if (d_is_slot and (s_is_entry_param or s_is_uav)) return true;
    if (s_is_slot and (d_is_entry_param or d_is_uav)) return true;
    return false;
}

/// Coalesces runs of consecutive provably-disjoint scalar `load` + `store` copy pairs
/// (such as `inline for (0..16) |i| m[i] = std.mem.readInt(u32, block[4*i..], .little)` in
/// BLAKE3/SHA/serialization prologues) into wide unaligned `v256`/`v128` `load` + `store`
/// pairs. Leaves any `< 16`-byte tail and any potentially aliasing run untouched.
pub fn coalesceContiguousCopies(gpa: Allocator, func: *Func, vec_bytes: u8) Allocator.Error!u32 {
    if (vec_bytes != 16 and vec_bytes != 32 and vec_bytes != 64) return 0;
    const n_insts = func.insts.items.len;
    if (n_insts < 4) return 0;

    // Count total SSA uses across the function so we only fold single-use scalar loads.
    const use_counts = try gpa.alloc(u32, n_insts);
    defer gpa.free(use_counts);
    @memset(use_counts, 0);
    const CountCtx = struct {
        counts: []u32,
        fn visit(self: *@This(), id: InstId) error{}!void {
            if (id != .none and id.index() < self.counts.len) self.counts[id.index()] += 1;
        }
    };
    var cc: CountCtx = .{ .counts = use_counts };
    for (func.blocks.items) |*blk| {
        for (blk.insts.items) |iid| {
            func.forEachOperand(func.instConst(iid), &cc, error{}, CountCtx.visit) catch unreachable;
        }
    }

    const CopyPair = struct {
        ld_pos: usize,
        st_pos: usize,
        ld_id: InstId,
        st_id: InstId,
    };

    var total_coalesced: u32 = 0;
    var pairs: std.ArrayListUnmanaged(CopyPair) = .empty;
    defer pairs.deinit(gpa);
    var new_insts: std.ArrayListUnmanaged(InstId) = .empty;
    defer new_insts.deinit(gpa);
    var remove_pos: std.ArrayListUnmanaged(bool) = .empty;
    defer remove_pos.deinit(gpa);

    const Replacement = struct {
        insert_at: usize,
        src_base: InstId,
        dst_base: InstId,
        src_off0: i64,
        dst_off0: i64,
        aligned_bytes: u32,
    };
    var replacements: std.ArrayListUnmanaged(Replacement) = .empty;
    defer replacements.deinit(gpa);

    for (0..func.blocks.items.len) |bi| {
        const bid = BlockId.fromIndex(@intCast(bi));
        const insts = func.blockConst(bid).insts.items;
        if (insts.len < 4) continue;

        remove_pos.clearRetainingCapacity();
        try remove_pos.appendNTimes(gpa, false, insts.len);
        replacements.clearRetainingCapacity();

        var pos: usize = 0;
        while (pos < insts.len) {
            const first_id = insts[pos];
            const first = func.instConst(first_id);
            if (first.op != .load or first.data.load.flags.is_volatile or first.data.load.flags.is_atomic or
                first_id.index() >= use_counts.len or use_counts[first_id.index()] != 1)
            {
                pos += 1;
                continue;
            }
            const elem_bytes: u32 = switch (first.ty) {
                .i8 => 1,
                .i16 => 2,
                .i32, .f32 => 4,
                .i64, .f64 => 8,
                else => {
                    pos += 1;
                    continue;
                },
            };

            pairs.clearRetainingCapacity();
            var run_src_base: InstId = .none;
            var run_dst_base: InstId = .none;
            var run_src_off0: i64 = 0;
            var run_dst_off0: i64 = 0;
            var scan: usize = pos;

            while (scan < insts.len) {
                // Skip pure non-memory address arithmetic between pairs (`iconst`, `ptr_add`, ...).
                while (scan < insts.len) {
                    const si = func.instConst(insts[scan]);
                    if (si.op == .load) break;
                    if (!si.op.isPure() or si.op == .store or si.op == .vload_ext) break;
                    scan += 1;
                }
                if (scan >= insts.len) break;
                const ld_pos = scan;
                const ld_id = insts[ld_pos];
                const ld = func.instConst(ld_id);
                if (ld.op != .load or ld.ty != first.ty or ld.data.load.flags.is_volatile or ld.data.load.flags.is_atomic or
                    ld_id.index() >= use_counts.len or use_counts[ld_id.index()] != 1)
                {
                    break;
                }

                // Find the matching `store` after `ld_pos`, allowing only pure non-memory insts in between.
                var st_pos = ld_pos + 1;
                while (st_pos < insts.len) {
                    const si = func.instConst(insts[st_pos]);
                    if (si.op == .store) break;
                    if (!si.op.isPure() or si.op == .load or si.op == .vload_ext) break;
                    st_pos += 1;
                }
                if (st_pos >= insts.len) break;
                const st_id = insts[st_pos];
                const st = func.instConst(st_id);
                if (st.op != .store or st.data.store.val != ld_id or
                    st.data.store.flags.is_volatile or st.data.store.flags.is_atomic)
                {
                    break;
                }

                const src_d = decomposeConstPtr(func, ld.data.load.ptr, ld.data.load.off);
                const dst_d = decomposeConstPtr(func, st.data.store.ptr, st.data.store.off);

                if (pairs.items.len == 0) {
                    // Reject offsets outside `i32` immediately so subsequent `i64` offset
                    // additions can never overflow `i64`.
                    if (src_d.byte_off < std.math.minInt(i32) or src_d.byte_off > std.math.maxInt(i32) or
                        dst_d.byte_off < std.math.minInt(i32) or dst_d.byte_off > std.math.maxInt(i32))
                    {
                        break;
                    }
                    // Require both base pointers to be defined strictly BEFORE this run so the
                    // coalesced vector loads/stores can be placed at the start of the run.
                    if (func.instConst(src_d.base).block == bid) {
                        var defined_before = false;
                        for (insts[0..pos]) |pre_id| {
                            if (pre_id == src_d.base) {
                                defined_before = true;
                                break;
                            }
                        }
                        if (!defined_before and func.instConst(src_d.base).op != .block_param) break;
                    }
                    if (func.instConst(dst_d.base).block == bid) {
                        var defined_before = false;
                        for (insts[0..pos]) |pre_id| {
                            if (pre_id == dst_d.base) {
                                defined_before = true;
                                break;
                            }
                        }
                        if (!defined_before and func.instConst(dst_d.base).op != .block_param) break;
                    }
                    run_src_base = src_d.base;
                    run_dst_base = dst_d.base;
                    run_src_off0 = src_d.byte_off;
                    run_dst_off0 = dst_d.byte_off;
                } else {
                    const want_delta: i64 = @as(i64, @intCast(pairs.items.len)) * @as(i64, elem_bytes);
                    const want_src = std.math.add(i64, run_src_off0, want_delta) catch break;
                    const want_dst = std.math.add(i64, run_dst_off0, want_delta) catch break;
                    if (src_d.base != run_src_base or dst_d.base != run_dst_base or
                        src_d.byte_off != want_src or
                        dst_d.byte_off != want_dst)
                    {
                        break;
                    }
                }

                try pairs.append(gpa, .{ .ld_pos = ld_pos, .st_pos = st_pos, .ld_id = ld_id, .st_id = st_id });
                scan = st_pos + 1;
            }

            const run_bytes: usize = pairs.items.len * elem_bytes;
            const aligned_bytes: usize = run_bytes & ~@as(usize, 15);
            const fits_i32 = blk_fit: {
                if (run_src_off0 < std.math.minInt(i32) or run_dst_off0 < std.math.minInt(i32)) break :blk_fit false;
                const end_src = std.math.add(i64, run_src_off0, @as(i64, @intCast(aligned_bytes))) catch break :blk_fit false;
                const end_dst = std.math.add(i64, run_dst_off0, @as(i64, @intCast(aligned_bytes))) catch break :blk_fit false;
                break :blk_fit end_src <= std.math.maxInt(i32) and end_dst <= std.math.maxInt(i32);
            };

            if (aligned_bytes >= 16 and fits_i32 and
                areCopyRunsProvablyDisjoint(func, run_dst_base, run_src_base, run_dst_off0, run_src_off0, @intCast(aligned_bytes)))
            {
                const replace_pairs = aligned_bytes / elem_bytes;
                for (pairs.items[0..replace_pairs]) |pr| {
                    remove_pos.items[pr.ld_pos] = true;
                    remove_pos.items[pr.st_pos] = true;
                }
                try replacements.append(gpa, .{
                    .insert_at = pairs.items[0].st_pos,
                    .src_base = run_src_base,
                    .dst_base = run_dst_base,
                    .src_off0 = run_src_off0,
                    .dst_off0 = run_dst_off0,
                    .aligned_bytes = @intCast(aligned_bytes),
                });
                total_coalesced += 1;
                pos = pairs.items[replace_pairs - 1].st_pos + 1;
            } else {
                pos += 1;
            }
        }

        if (replacements.items.len == 0) continue;

        // Rebuild `blk.insts` inserting the wide `v256`/`v128` load+store pairs at each run's
        // first store site and omitting the replaced single-use scalar loads/stores.
        new_insts.clearRetainingCapacity();
        var rep_idx: usize = 0;
        const old_len = insts.len;
        // Snapshot old instruction IDs before `func.appendInst` appends new IDs into `blk.insts`.
        const old_snapshot = try gpa.dupe(InstId, insts);
        defer gpa.free(old_snapshot);

        // Append newly created vector instructions to `func.insts` (temporarily appended to `bid`,
        // then placed in exact order via `new_insts`).
        func.blockPtr(bid).insts.clearRetainingCapacity();
        for (0..old_len) |idx| {
            if (rep_idx < replacements.items.len and replacements.items[rep_idx].insert_at == idx) {
                const rep = replacements.items[rep_idx];
                rep_idx += 1;
                var off: u32 = 0;
                while (off < rep.aligned_bytes) {
                    const rem = rep.aligned_bytes - off;
                    const chunk: u32 = if (rem >= 64 and vec_bytes == 64) 64 else if (rem >= 32 and vec_bytes >= 32) 32 else 16;
                    const vty: ScalarType = if (chunk == 64) .v512 else if (chunk == 32) .v256 else .v128;
                    const vld = try func.appendInst(gpa, bid, .load, vty, .{
                        .load = .{
                            .ptr = rep.src_base,
                            .off = @intCast(rep.src_off0 + @as(i64, off)),
                            .flags = MemFlags.fromAlign(1),
                        },
                    });
                    const vst = try func.appendInst(gpa, bid, .store, .void, .{
                        .store = .{
                            .ptr = rep.dst_base,
                            .val = vld,
                            .off = @intCast(rep.dst_off0 + @as(i64, off)),
                            .flags = MemFlags.fromAlign(1),
                        },
                    });
                    try new_insts.append(gpa, vld);
                    try new_insts.append(gpa, vst);
                    off += chunk;
                }
            }
            if (!remove_pos.items[idx]) {
                try new_insts.append(gpa, old_snapshot[idx]);
            }
        }
        func.blockPtr(bid).insts.clearRetainingCapacity();
        try func.blockPtr(bid).insts.appendSlice(gpa, new_insts.items);
    }

    return total_coalesced;
}
