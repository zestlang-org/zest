//! AArch64 instruction selector (`ir.Func` -> `mach.VFunc` + `IselResult`) for ZestSSA.
//!
//! Why: Translates target-independent ZestSSA IR into three-address AArch64 virtual
//! machine instructions (`A64Op`) ready for shared `mach.splitCriticalEdges`,
//! `mach_licm`, and `regalloc.allocate`. Keeping this module decoupled from Zig's
//! `codegen/aarch64/Mir.zig` lets standalone unit tests in `src/zest_ssa/test.zig`
//! exercise full ISel + regalloc in milliseconds.
//!
//! How: Exploits AArch64's orthogonal 3-address register file (zero two-address
//! `tied` constraints on scalar ops; `.tied` only on in-place NEON `vinsert`,
//! `vfma`, and `vselect`), fuses `icmp`/`fcmp` into `br_if` and `select`, folds
//! 12-bit immediate arithmetic and constant shift counts, supports 128-bit NEON
//! (`v128`) vectors, and conservatively returns `error.Unsupported` for unmodeled
//! types (`i128`, `v256`) or ops (atomics, `vmovemask`, `vshufb`) so
//! `ZestSsa.tryGenerateAarch64` falls back safely to Zig's native `Select.zig`.

const std = @import("std");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;

const ir = @import("../../ir.zig");
const cfg_mod = @import("../../cfg.zig");
const eval = @import("../../eval.zig");
const mach = @import("../../mach.zig");
const a64_target = @import("target.zig");

const Func = ir.Func;
const InstId = ir.InstId;
const BlockId = ir.BlockId;
const ScalarType = ir.ScalarType;
const ICmpCond = ir.ICmpCond;
const FCmpCond = ir.FCmpCond;
const MemFlags = ir.MemFlags;
const SymKind = ir.SymKind;

const VFunc = mach.VFunc;
const VReg = mach.VReg;
const MBlockId = mach.MBlockId;
const RegClass = mach.RegClass;
const PhysReg = mach.PhysReg;
const Operand = mach.Operand;

pub const IselError = error{
    Unsupported,
} || Allocator.Error;

/// Feature flags for AArch64 instruction selection and MIR emission.
///
/// Propagated directly onto `IselResult.opts` so `emit_mir.zig` sees the exact
/// same CPU feature set used by ISel (preventing ISel/emitter drift on LSE
/// register constraints, LRCPC/LRCPC2 orderings, or NEON availability).
pub const IselOptions = struct {
    /// True iff error return tracing is enabled (currently unsupported on AArch64).
    any_error_tracing: bool = false,
    /// True iff Advanced SIMD / NEON (`FEAT_AdvSIMD`) is available (default on AArch64).
    has_neon: bool = true,
    /// True iff ARMv8.1-A Large System Extensions (`FEAT_LSE`: `LDADD*`/`SWP*`/`CAS*`) are available.
    has_lse: bool = false,
    /// True iff ARMv8.3-A Load-Acquire RCpc (`FEAT_LRCPC`: `LDAPR*`) is available.
    has_rcpc: bool = false,
    /// True iff ARMv8.4-A Load-Acquire RCpc2 (`FEAT_LRCPC2`: `LDAPUR*`/`STLUR*`) is available.
    has_rcpc_immo: bool = false,
    /// True iff ARMv8.0-A CRC32 (`FEAT_CRC32`) is available.
    has_crc: bool = false,
    /// True iff ARMv8.2-A Dot Product (`FEAT_DotProd`) is available.
    has_dotprod: bool = false,
    /// True iff ARMv8.9-A Common Short Sequence Compression (`FEAT_CSSC`) is available.
    has_cssc: bool = false,
    /// True iff ARMv8.8-A Memory Operations (`FEAT_MOPS`) is available.
    has_mops: bool = false,
    /// True iff ARMv8.2-A SHA-3 (`FEAT_SHA3`: `EOR3`/`BCAX`/`XAR`/`RAX1`) is available.
    has_sha3: bool = false,
    /// True iff ARMv8.2-A Half-Precision Floating-Point (`FEAT_FP16`: `fullfp16`) is available.
    has_fp16: bool = false,
};

/// Returns true iff `atomic_rmw` with `op` lowers to a single ARMv8.1-A LSE instruction.
/// ARMv8.1-A LSE has no `LDNAND` opcode, so `.bit_nand` always falls back to LL/SC.
pub inline fn usesLseAtomicRmw(opts: IselOptions, op: ir.AtomicRmwOp) bool {
    return opts.has_lse and op != .bit_nand;
}

/// AArch64 virtual machine opcodes stored in `VInst.arch_op`.
///
/// Every ALU/FP/compare/select op uses unconstrained 3-address operands (`def, use, use`),
/// letting `regalloc` freely reuse dying inputs without forced two-address moves.
pub const A64Op = enum(u16) {
    /// Pseudo-instruction defining fixed entry ABI argument registers (`x0..x7`, `v0..v7`).
    entry_args,
    /// Register-to-register move (`mov rd, rn` / `fmov sd/dd, sn/dn`).
    mov,
    /// Materialize 64-bit integer immediate (`movz`/`movn`/`movk`), rematerializable.
    mov_imm,
    /// Materialize 32-bit float constant (`payload` = index into `f32_consts`), rematerializable.
    fconst_f32,
    /// Materialize 64-bit float constant (`payload` = index into `f64_consts`), rematerializable.
    fconst_f64,
    /// Compute `sp + slot_offset + off` (`payload` = index into `slot_addrs`), rematerializable.
    stack_addr,
    /// Compute `sp + total_frame + arg_off` (`payload` = `arg_off`), rematerializable.
    arg_addr,
    /// Compute `sp + call_arg_off` (`payload` = `call_arg_off`), rematerializable.
    call_arg_addr,
    /// Load return address (`[x29, #8]` when framed, `x30` when frameless), rematerializable.
    ret_addr,
    /// Compiler value/memory barrier (keeps `use[0]` live, emits 0 instructions).
    asm_barrier,
    /// AArch64 instruction synchronization barrier (`isb sy` = `0xd5033fdf`).
    a64_isb,
    /// AArch64 pointer-authentication strip (`hint #7` / `xpaclri` preserving `lr`).
    a64_xpaclri,
    /// AArch64 CPU context snapshot (`x0..x30`, `sp`, `pc` into `cpu_context.Aarch64`).
    a64_capture_context,
    /// AArch64 SHA-256 schedule update 0 (`sha256su0 vD.4s, vN.4s`).
    a64_sha256su0,
    /// AArch64 SHA-256 schedule update 1 (`sha256su1 vD.4s, vN.4s, vM.4s`).
    a64_sha256su1,
    /// AArch64 SHA-256 hash update part 1 (`sha256h qD, qN, vM.4s`).
    a64_sha256h,
    /// AArch64 SHA-256 hash update part 2 (`sha256h2 qD, qN, vM.4s`).
    a64_sha256h2,
    /// AArch64 AES single-round encryption (`aese vD.16b, vN.16b`, RMW `vD`).
    a64_aese,
    /// AArch64 AES single-round decryption (`aesd vD.16b, vN.16b`, RMW `vD`).
    a64_aesd,
    /// AArch64 AES MixColumns (`aesmc vD.16b, vN.16b`).
    a64_aesmc,
    /// AArch64 AES Inverse MixColumns (`aesimc vD.16b, vN.16b`).
    a64_aesimc,
    /// AArch64 64x64->128 polynomial multiply low (`pmull vD.1q, vN.1d, vM.1d`).
    a64_pmull,
    /// AArch64 64x64->128 polynomial multiply high (`pmull2 vD.1q, vN.2d, vM.2d`).
    a64_pmull2,
    /// AArch64 single-register 16-byte table lookup (`tbl vD.16b, {vN.16b}, vM.16b`).
    a64_tbl,
    /// AArch64 16-byte extract with immediate `#12` (`ext vD.16b, vN.16b, vM.16b, #12`).
    a64_ext12,
    /// AArch64 `FEAT_CRC32` hardware CRC32/CRC32C step (`crc32{,c}{b,h,w,x} wD, wN, wM/xM`).
    /// Payload = `(castagnoli << 8) | @backingInt(data_ty)`.
    a64_crc32,
    /// Materialize symbol address (`adrp` + `add`/`ldr`, `payload` = index into `syms`), rematerializable.
    sym_addr,
    /// Resolve Darwin Mach-O TLV descriptor (`adrp x0`/`ldr x0`/`ldr x16, [x0]`/`blr x16`,
    /// `payload` = index into `syms`). Not rematerializable: calls `_tlv_get_addr`.
    tls_addr,

    // Memory
    /// Load scalar from `[base + off]` (`payload` = index into `mem_ops`).
    load,
    /// Store scalar to `[base + off]` (`payload` = index into `mem_ops`).
    store,
    /// Load scalar from scaled/extended register offset `[base, index, extend #scale]`
    /// (`payload` = index into `mem_idx_ops`, ops = `[def, base, index]`).
    load_idx,
    /// Store scalar to scaled/extended register offset `[base, index, extend #scale]`
    /// (`payload` = index into `mem_idx_ops`, ops = `[base, index, val]`).
    store_idx,
    /// Fused `ADRP` + `LDR*` direct symbol load (`payload` = index into `mem_sym_ops`, ops = `[def]`).
    load_sym,
    /// Fused `ADRP` + `STR*` direct symbol store (`payload` = index into `mem_sym_ops`, ops = `[val]`).
    store_sym,
    /// Inline memory copy (`dst, src, len` -> clobbers `x16`/`x17`, `payload` = const len or `0xffff_ffff`).
    memcpy,
    /// Inline overlapping memory move (`dst, src, len`).
    memmove,
    /// Inline memory fill (`dst, byte, len`).
    memset,
    /// Atomic read-modify-write via ARMv8-A `ldaxr`/`stlxr` loop (`payload` = index into `atomic_rmw_ops`).
    /// Operands are fixed (`dst=x0, ptr=x1, val=x2`) so `dst` never aliases `ptr` or `val` across retries.
    atomic_rmw,
    /// Atomic compare-and-exchange via ARMv8-A strong `ldaxr`/`stlxr`/`clrex` loop
    /// (`payload` = index into `atomic_cmpxchg_ops`).
    /// Operands are fixed (`dst=x0, ptr=x1, expected=x2, new_val=x3`) so retries never clobber inputs.
    atomic_cmpxchg,

    // Integer arithmetic & bitwise (3-address: ops = [def, lhs, rhs] or [def, src])
    /// `ADD Rd, Rn, Rm[, shift #amt]` (`payload` = `packShift(op, amt)`, `0` = unshifted).
    add,
    /// `ADD Rd, Rn, #imm12[, LSL #12]` (`payload` = `(shift12 << 12) | imm12`).
    add_imm,
    /// `SUB Rd, Rn, Rm[, shift #amt]` (`payload` = `packShift(op, amt)`, `0` = unshifted).
    sub,
    /// `SUB Rd, Rn, #imm12[, LSL #12]` (`payload` = `(shift12 << 12) | imm12`).
    sub_imm,
    mul,
    /// `MADD Rd, Rn, Rm, Ra` (`a * b + c`).
    madd,
    /// `MSUB Rd, Rn, Rm, Ra` (`c - a * b`).
    msub,
    /// `MNEG Rd, Rn, Rm` (`-(a * b)`).
    mneg,
    /// `SMADDL Xd, Wn, Wm, Xa` (`payload == 1` => `Xa = XZR` i.e. `SMULL`).
    smaddl,
    /// `SMSUBL Xd, Wn, Wm, Xa` (`payload == 1` => `Xa = XZR` i.e. `SMNEGL`).
    smsubl,
    /// `UMADDL Xd, Wn, Wm, Xa` (`payload == 1` => `Xa = XZR` i.e. `UMULL`).
    umaddl,
    /// `UMSUBL Xd, Wn, Wm, Xa` (`payload == 1` => `Xa = XZR` i.e. `UMNEGL`).
    umsubl,
    /// Native 2-limb 128-bit add (`ADDS lo, a_lo, b_lo; ADC hi, a_hi, b_hi/xzr`).
    /// Ops: `[def(lo), def(hi), use(a_lo), use(b_lo), use(a_hi)[, use(b_hi)]]`.
    /// `lo` is a normal `.def` (not `.early_def`) so regalloc can coalesce `lo` with
    /// `a_lo`/`b_lo`; `emit_mir` stages `lo` via `x17` (`scratchX()`) if `lo` aliases `a_hi`/`b_hi`.
    /// `payload == 1` omits `b_hi` and uses `xzr`.
    add128,
    /// Native 2-limb 128-bit sub (`SUBS lo, a_lo, b_lo; SBC hi, a_hi, b_hi/xzr`).
    /// Ops: `[def(lo), def(hi), use(a_lo), use(b_lo), use(a_hi)[, use(b_hi)]]`.
    /// `lo` is a normal `.def` (not `.early_def`) so regalloc can coalesce `lo` with
    /// `a_lo`/`b_lo`; `emit_mir` stages `lo` via `x17` (`scratchX()`) if `lo` aliases `a_hi`/`b_hi`.
    /// `payload == 1` omits `b_hi` and uses `xzr`.
    sub128,
    mul_hi_u,
    mul_hi_s,
    div_u,
    div_s,
    rem_u,
    rem_s,
    /// `AND Rd, Rn, Rm[, shift #amt]` (`payload` = `packShift(op, amt)`).
    bit_and,
    /// `AND Rd, Rn, #bitmask` (`payload` = packed 13-bit `BitmaskImm`).
    and_imm,
    /// `ORR Rd, Rn, Rm[, shift #amt]` (`payload` = `packShift(op, amt)`).
    bit_or,
    /// `ORR Rd, Rn, #bitmask` (`payload` = packed 13-bit `BitmaskImm`).
    orr_imm,
    /// `EOR Rd, Rn, Rm[, shift #amt]` (`payload` = `packShift(op, amt)`).
    bit_xor,
    /// `EOR Rd, Rn, #bitmask` (`payload` = packed 13-bit `BitmaskImm`).
    eor_imm,
    /// `BIC Rd, Rn, Rm[, shift #amt]` (`a & ~b`, `payload` = `packShift(op, amt)`).
    bic,
    /// `ORN Rd, Rn, Rm[, shift #amt]` (`a | ~b`, `payload` = `packShift(op, amt)`).
    orn,
    /// `EON Rd, Rn, Rm[, shift #amt]` (`a ^ ~b`, `payload` = `packShift(op, amt)`).
    eon,
    shl,
    shl_imm, // payload = shift amount (0..63)
    shr_u,
    shr_u_imm,
    shr_s,
    shr_s_imm,
    rotl,
    rotr,
    rotr_imm, // payload = rotate amount (0..63)
    /// `UBFM Rd, Rn, #immr, #imms` (`UBFX`/`UBFIZ`, `payload` = `(immr << 6) | imms`).
    ubfx,
    /// `SBFM Rd, Rn, #immr, #imms` (`SBFX`/`SBFIZ`, `payload` = `(immr << 6) | imms`).
    sbfx,
    /// `BFM Rd, Rn, #immr, #imms` (`BFI`, def tied to `use[0]=dst_in`, `payload` = `(immr << 6) | imms`).
    bfi,
    /// `EXTR Rd, Rn(hi), Rm(lo), #lsb` (`payload` = `lsb`).
    extr,
    clz,
    ctz,
    popcnt,
    bswap,
    bit_reverse,
    neg,
    bit_not,
    /// ARMv8.9 `FEAT_CSSC` scalar GP absolute value (`ABS Wd/Xd, Wn/Xn`).
    abs_gp,
    /// ARMv8.9 `FEAT_CSSC` scalar GP min/max (`SMAX`/`SMIN`/`UMAX`/`UMIN Rd, Rn, Rm`).
    /// Payload = `@backingInt(CsscMinMaxOp)`.
    minmax_gp,
    /// ARMv8.9 `FEAT_CSSC` scalar GP min/max with 8-bit immediate (`SMAX`/`SMIN`/`UMAX`/`UMIN Rd, Rn, #imm8`).
    /// Payload = `(@backingInt(CsscMinMaxOp) << 8) | imm8`.
    minmax_gp_imm,

    // Floating point (3-address: ops = [def, lhs, rhs] or [def, src])
    fadd,
    fsub,
    fmul,
    fdiv,
    fma, // ops = [def, a, b, c] -> (a * b) + c (`fmadd`)
    /// `FMSUB d, a, b, c` -> `c - (a * b)`.
    fmsub,
    /// `FNMADD d, a, b, c` -> `(-a * b) + (-c)` (exact match for `fma(-a, b, -c)`).
    fnmadd,
    /// `FNMSUB d, a, b, c` -> `(a * b) - c`.
    fnmsub,
    /// `FNMUL d, a, b` -> `-(a * b)`.
    fnmul,
    fneg,
    fabs,
    fsqrt,
    frintm,
    frintp,
    frintz,
    frinta,
    frintn,
    fmin,
    fmax,

    // Comparisons & conditional select
    icmp, // payload = CmpPayload index, ops = [def(i1), lhs, rhs]
    icmp_imm, // payload = CmpImmPayload index, ops = [def(i1), lhs]
    /// Chained `CMP` + `CCMP` + `CSET` (`payload` = `CcmpPayload` index).
    icmp_ccmp,
    fcmp, // payload = FCmpPayload index, ops = [def(i1), lhs[, rhs]]
    select, // ops = [def, cond, t, f] (GP or FP)
    select_cmp, // payload = CmpPayload index, ops = [def, lhs, rhs, t, f]
    select_cmp_imm, // payload = CmpImmPayload index, ops = [def, lhs, t, f]
    /// Generalized conditional select (`CSEL`/`CSINC`/`CSINV`/`CSNEG`/`CSETM` with optional
    /// zero operands and `CMP`/`CMN`/`TST`), `payload` = `SelectExtPayload` index.
    select_ext,
    /// Chained `CMP` + `CCMP` + `CSEL`/`FCSEL` (`payload` = `CcmpPayload` index).
    select_ccmp,

    // Casts & conversions (ops = [def, src], payload = CastPayload index)
    zext,
    sext,
    trunc,
    bitcast,
    int_to_float_s,
    int_to_float_u,
    float_to_int_s,
    float_to_int_u,
    float_cast,
    /// IEEE-754 binary16 -> binary32 (`FCVT Sd, Hn`, optionally preceded by `FMOV Sd/Hd, Wn`).
    /// Payload: `0` = GP input (`Wn`), `1` = FP input (`Hn` fused from `vextract(.i16, 0)`).
    f16_to_f32,
    /// IEEE-754 binary32/binary64 -> binary16 (`FCVT H30, Sn/Dn` + `FMOV Wd, S30/H30`).
    /// Payload: `0` = `.f32` source, `1` = `.f64` source.
    float_to_f16,

    // Calls
    call_direct, // payload = CallPayload index
    call_indirect, // payload = CallPayload index; first `.use` is callee ptr

    // SIMD vectors (NEON `v128`)
    /// Zero 128-bit vector register (`movi vD.16b, #0`), rematerializable.
    vzero,
    /// Broadcast scalar lane into all lanes of `v128` (`dup`). Payload = `VecElem`.
    vsplat,
    /// Element-wise binary NEON op. Payload = `(VecBinOp << 8) | VecElem`.
    vbin,
    /// Horizontal integer reduction to scalar GP reg. Payload = `(VecRedOp << 8) | VecElem`.
    vreduce,
    /// Extract scalar lane from `v128`. Payload = `(lane << 8) | VecElem`.
    vextract,
    /// Insert scalar into `v128` lane (def tied to use[0]=vec). Payload = `(lane << 8) | VecElem`.
    vinsert,
    /// Contiguous widening integer load into `v128`. Payload = index into `vload_ext_ops`.
    vload_ext,
    /// Packed `f32`/`f64` fused multiply-add `(a * b) + c` (def tied to use[2]=c). Payload = `VecElem`.
    vfma,
    /// Lane-wise compare -> all-1s/all-0s mask. Payload = `(cond << 8) | (is_float << 4) | VecElem`.
    vcmp,
    /// Lane-wise blend `mask ? t : f` (`bsl`, def tied to use[0]=mask). Payload = `VecElem`.
    vselect,
    /// Extract MSB of each byte lane of `v128` into low 16 bits of `i32` (8-insn pure-NEON `USHR`+`USRA`+`XTN`).
    vmovemask,
    /// Uniform immediate lane-wise NEON shift (`SHL`/`USHR`/`SSHR`). Payload = `(op << 16) | (elem << 8) | amt`.
    vshift_imm,
    /// Prepares a clamped, signed-byte-broadcast NEON shift-count vector `Vd.16B` from an
    /// unsigned 64-bit shift count in `Vn.D[0]` (`FMOV` + clamp + `[NEG]` + `DUP.16B`).
    /// Separated from `vshift` (`USHL`/`SSHL`) so `mach_licm` hoists loop-invariant shift counts
    /// out of vectorized loops. Payload = `(is_right << 8) | VecElem`.
    vshift_cnt,
    /// Uniform variable lane-wise NEON shift (`USHL`/`SSHL` using a prepared `vshift_cnt` vector).
    /// Payload = `(is_signed << 8) | VecElem`.
    vshift,
    /// Narrowing vector store (`XTN`/`SQXTN`/`UQXTN`/`SQXTUN` + `STR`). Payload = index into `vstore_trunc_ops`.
    vstore_trunc,
    /// Coalesced pair of contiguous narrowing vector stores (`XTN`/`SQXTN`/`UQXTN`/`SQXTUN` +
    /// `...2` high-half narrow + wide `STR D`/`STR Q`). Payload = index into `vstore_trunc_ops`.
    vstore_trunc_pair,
    /// Full-width lane reversal of `v128` (`REV64` + `EXT #8`, or `EXT #8` for 64-bit lanes). Payload = `VecElem`.
    vrev,
    /// Lower half lane-interleaving (`ZIP1`). Payload = `VecElem`.
    vinterleave_lo,
    /// Upper half lane-interleaving (`ZIP2`). Payload = `VecElem`.
    vinterleave_hi,
    /// 16-byte lookup/zero shuffle matching `PSHUFB` (`MOVI #0x8f` + `AND` + `TBL`).
    vshufb,
    /// ARMv8.2 `FEAT_DotProd` 4x4-way 8-bit dot-product accumulate (`SDOT`/`UDOT`, def tied to `acc`).
    /// Payload = `1` (signed `SDOT`) or `0` (unsigned `UDOT`).
    vdot,
    /// ARMv8.2 `FEAT_SHA3` 3-input vector XOR (`EOR3 Vd.16B, Va.16B, Vb.16B, Vc.16B`).
    veor3,
    /// ARMv8.2 `FEAT_SHA3` bit-clear-and-XOR (`BCAX Vd.16B, Vn.16B, Vm.16B, Va.16B`: `Vn ^ (Vm & ~Va)`).
    vbcax,
    /// ARMv8.2 `FEAT_SHA3` 64-bit lane XOR + rotate-right (`XAR Vd.2D, Vn.2D, Vm.2D, #imm6`). Payload = `imm6`.
    vxar,
    /// ARMv8.2 `FEAT_SHA3` 64-bit lane rotate-left-1 + XOR (`RAX1 Vd.2D, Vn.2D, Vm.2D`).
    vrax1,

    // Terminators
    jmp, // payload = target MBlockId
    br_if, // payload = BrIfPayload index; ops = [use(cond)]
    /// Single-instruction bit-test branch (`TBZ`/`TBNZ Xn/Wn, #bit, label`), `payload` = `BrTbzPayload` index.
    br_tbz,
    br_cmp, // payload = BrCmpPayload index; ops = [use(lhs), use(rhs)]
    br_cmp_imm, // payload = BrCmpImmPayload index; ops = [use(lhs)]
    /// Chained `CMP` + `CCMP` + `B.cond` branch (`payload` = `BrCcmpPayload` index).
    br_ccmp,
    br_fcmp, // payload = BrFCmpPayload index; ops = [use(lhs)[, use(rhs)]]
    br_table, // payload = BrTablePayload index; ops = [use(val)]
    ret, // ops = [use(ret0), ...]; fixed to x0/x1 or v0/v1
    trap,
};

/// ARMv8-A 13-bit logical bitmask immediate `(N, immr, imms)` used by
/// `AND`/`ORR`/`EOR`/`ANDS` (`TST`) and single-instruction repeating-constant `MOV`.
pub const BitmaskImm = struct {
    is_64_n: bool,
    immr: u6,
    imms: u6,

    /// Packs `(N, immr, imms)` into 13 bits (`[12]=N, [11:6]=immr, [5:0]=imms`).
    pub inline fn pack(self: BitmaskImm) u13 {
        return (@as(u13, @intFromBool(self.is_64_n)) << 12) | (@as(u13, self.immr) << 6) | self.imms;
    }

    /// Unpacks a 13-bit packed `BitmaskImm`.
    pub inline fn unpack(bits: u13) BitmaskImm {
        return .{
            .is_64_n = (bits >> 12) != 0,
            .immr = @truncate(bits >> 6),
            .imms = @truncate(bits),
        };
    }
};

/// Encodes `val` as an ARMv8-A 13-bit logical bitmask immediate for 64-bit (`is_64 = true`)
/// or 32-bit (`is_64 = false`) registers, returning `null` if `val` is not a valid rotated
/// repeating contiguous run of 1-bits (including `0` and all-1s).
///
/// How: Finds the smallest repeating power-of-two element width `size` in `{2, 4, 8, 16, 32, 64}`,
/// verifies the element contains a single circularly-contiguous run of 1-bits, and computes
/// `(N, immr, imms)` where `imms = (~(2*size - 1) & 0x3f) | (ones - 1)`.
pub fn encodeBitmaskImm(val: u64, is_64: bool) ?BitmaskImm {
    const v0: u64 = if (is_64) val else (val & 0xffff_ffff);
    const all_ones: u64 = if (is_64) std.math.maxInt(u64) else 0xffff_ffff;
    if (v0 == 0 or v0 == all_ones) return null;

    var size: u7 = if (is_64) 64 else 32;
    const v: u64 = if (is_64) v0 else (v0 | (v0 << 32));
    while (size > 2) {
        const half: u6 = @intCast(size >> 1);
        const half_mask: u64 = (@as(u64, 1) << half) - 1;
        const lo = v & half_mask;
        const hi = (v >> half) & half_mask;
        if (lo == hi) {
            size >>= 1;
        } else {
            break;
        }
    }

    const elem_mask: u64 = if (size == 64) std.math.maxInt(u64) else ((@as(u64, 1) << @intCast(size)) - 1);
    const elem: u64 = v & elem_mask;
    const ones: u7 = @intCast(@popCount(elem));
    if (ones == 0 or ones == size) return null;

    var immr: u6 = undefined;
    if ((elem & 1) == 0) {
        const tz: u7 = @intCast(@ctz(elem));
        const rot = elem >> @intCast(tz);
        const want = (@as(u64, 1) << @intCast(ones)) - 1;
        if (rot != want) return null;
        immr = @intCast(size - tz);
    } else {
        const inv = (~elem) & elem_mask;
        const tz_inv: u7 = @intCast(@ctz(inv));
        const inv_rot = inv >> @intCast(tz_inv);
        const zero_cnt: u7 = size - ones;
        const want_zeros = (@as(u64, 1) << @intCast(zero_cnt)) - 1;
        if (inv_rot != want_zeros) return null;
        immr = @intCast(ones - tz_inv);
    }

    const imms_prefix: u6 = @truncate(~((@as(u8, size) << 1) - 1));
    const imms: u6 = imms_prefix | @as(u6, @intCast(ones - 1));
    return .{
        .is_64_n = (size == 64),
        .immr = immr,
        .imms = imms,
    };
}

/// Encodes an IEEE-754 `f32` (`is_f64 = false`, low 32 bits) or `f64` (`is_f64 = true`)
/// bit pattern into an ARMv8-A 8-bit `FMOV Sd/Dd, #imm8` immediate (`a:b:c:d:e:f:g:h`).
///
/// Valid iff the value is a normal finite float with unbiased exponent in `[-3, +4]`
/// and only the top 4 fraction bits potentially non-zero (256 representable values:
/// `±(1 + n/16) * 2^exp`, e.g. `±0.125, ±0.25, ±0.5, ±1.0, ±1.5, ±2.0, ±3.0, ..., ±31.0`).
/// Returns `null` for `±0.0`, subnormals, infinities, NaNs, or out-of-range values.
pub fn encodeFmovImm8(bits: u64, is_f64: bool) ?u8 {
    if (is_f64) {
        const sign: u8 = @intCast((bits >> 63) & 1);
        const raw_exp: u11 = @truncate(bits >> 52);
        const mant: u52 = @truncate(bits);
        if (raw_exp < 1020 or raw_exp > 1027) return null;
        if ((mant & 0x0_ffff_ffff_ffff) != 0) return null;
        const exp_i3: i3 = @intCast(@as(i16, raw_exp) - 1024);
        const exp_u3: u3 = @bitCast(exp_i3);
        const mant4: u4 = @intCast(mant >> 48);
        return (sign << 7) | (@as(u8, exp_u3) << 4) | mant4;
    } else {
        const b32: u32 = @truncate(bits);
        const sign: u8 = @intCast((b32 >> 31) & 1);
        const raw_exp: u8 = @truncate(b32 >> 23);
        const mant: u23 = @truncate(b32);
        if (raw_exp < 124 or raw_exp > 131) return null;
        if ((mant & 0x7_ffff) != 0) return null;
        const exp_i3: i3 = @intCast(@as(i16, raw_exp) - 128);
        const exp_u3: u3 = @bitCast(exp_i3);
        const mant4: u4 = @intCast(mant >> 19);
        return (sign << 7) | (@as(u8, exp_u3) << 4) | mant4;
    }
}

/// Encoded ARMv8-A `ADD`/`SUB`/`CMP`/`CMN` immediate (`u12`, optional `LSL #12`, optional negation).
pub const AddSubImm = struct {
    imm12: u12,
    shift12: bool = false,
    negated: bool = false,
};

/// Encodes `val` at scalar type `ty` as an ARMv8-A `ADD`/`SUB`/`CMP`/`CMN` immediate.
/// When `allow_neg_and_shift` is true (32/64-bit ops and subword `add`/`sub`), matches
/// positive `u12`, `u12 << 12` (32/64-bit only), and their two's-complement negations.
pub fn encodeAddSubImm(val: u64, ty: ScalarType, target: ir.TargetConfig, allow_neg: bool, allow_shift12: bool) ?AddSubImm {
    const bits = ty.bitSize(target);
    const v = eval.maskBits(val, bits);
    if (v <= 4095) return .{ .imm12 = @intCast(v), .shift12 = false, .negated = false };
    if (allow_shift12 and (v & 0xfff) == 0 and (v >> 12) <= 4095) {
        return .{ .imm12 = @intCast(v >> 12), .shift12 = true, .negated = false };
    }
    if (allow_neg) {
        const neg_v = eval.maskBits(0 -% v, bits);
        if (neg_v > 0 and neg_v <= 4095) {
            return .{ .imm12 = @intCast(neg_v), .shift12 = false, .negated = true };
        }
        if (allow_shift12 and neg_v > 0 and (neg_v & 0xfff) == 0 and (neg_v >> 12) <= 4095) {
            return .{ .imm12 = @intCast(neg_v >> 12), .shift12 = true, .negated = true };
        }
    }
    return null;
}

/// Shifted-register ALU shift kind (matches ARMv8-A `Shift.Op` encoding).
pub const ShiftOp = enum(u2) {
    lsl = 0,
    lsr = 1,
    asr = 2,
    ror = 3,
};

/// Packs a shifted-register `(ShiftOp, amount)` into a `VInst.payload`.
pub inline fn packShift(op: ShiftOp, amt: u6) u32 {
    return (@as(u32, @intFromEnum(op)) << 8) | amt;
}

/// Unpacks a shifted-register `(ShiftOp, amount)` from a `VInst.payload`.
pub inline fn unpackShift(payload: u32) struct { op: ShiftOp, amt: u6 } {
    return .{
        .op = @enumFromInt(@as(u2, @truncate(payload >> 8))),
        .amt = @truncate(payload),
    };
}

/// Index register extension mode for AArch64 register-offset loads and stores.
pub const IndexExtend = enum(u2) {
    lsl,
    uxtw,
    sxtw,
};

/// Conditional-select ALU variant for `A64Op.select_ext`.
pub const CselOp = enum(u2) {
    csel = 0,
    csinc = 1,
    csinv = 2,
    csneg = 3,
};

/// Condition source kind for `A64Op.select_ext`.
pub const SelectCondKind = enum(u2) {
    flag_reg,
    cmp_reg,
    cmp_imm,
};

pub const SlotAddrPayload = struct {
    slot: ir.SlotId,
    off: u32,
};

pub const SymPayload = struct {
    kind: SymKind,
    id: u32,
    is_extern: bool = false,
};

pub const MemPayload = struct {
    off: i32,
    ty: ScalarType,
    flags: MemFlags,
    /// When true on `load`, emits sign-extending `LDRSB`/`LDRSH`/`LDRSW`/`LDURSB`/`LDURSH`/`LDURSW`.
    sign_ext: bool = false,
    /// When true on 2-byte `i16` accesses, loads/stores directly into/from FP `H` register
    /// (`LDR Ht` / `STR Ht`) to avoid GP<->FP `FMOV` crossings on `f16` data.
    is_fp_half: bool = false,
    /// When true, a `.compiler_barrier` preceded this memory op in the same basic block
    /// since the previous `MemPayload` access; `emit_mir` clears `last_pairable` before
    /// checking `LDP`/`STP` coalescing so accesses never merge or reorder across the fence.
    barrier_before: bool = false,
};

/// Payload for register-offset `load_idx` / `store_idx` (`[Xn, Xm/Wm, extend #scale]`).
pub const MemIdxPayload = struct {
    ty: ScalarType,
    extend: IndexExtend,
    scaled: bool,
    sign_ext: bool = false,
    is_fp_half: bool = false,
    flags: MemFlags,
};

/// Payload for fused `ADRP` + `LDR`/`STR` direct symbol accesses (`load_sym` / `store_sym`).
pub const MemSymPayload = struct {
    sym: SymPayload,
    ty: ScalarType,
    sign_ext: bool = false,
    is_fp_half: bool = false,
    flags: MemFlags,
};

/// Payload for inline `memcpy`, `memmove`, and `memset` instructions.
///
/// When `const_len` is non-null (`<= 64` for NEON or `<= 16` for GP-only `memmove`),
/// `emit_mir` lowers to a branchless straight-line sequence and the VInst omits the
/// `len` use operand (and `byte` use operand when `const_byte != null` on `memset`).
pub const BulkMemPayload = struct {
    const_len: ?u32 = null,
    const_byte: ?u8 = null,
};

pub const AtomicRmwPayload = struct {
    op: ir.AtomicRmwOp,
    ty: ScalarType,
    flags: MemFlags,
};

pub const AtomicCmpxchgPayload = struct {
    is_weak: bool,
    ty: ScalarType,
    flags: MemFlags,
};

pub const CmpPayload = struct {
    cond: ICmpCond,
    ty: ScalarType,
    shift_op: ShiftOp = .lsl,
    shift_amt: u6 = 0,
    /// When true, emits `TST` (`ANDS XZR/WZR, Rn, Rm[, shift #amt]`) instead of `CMP`.
    is_tst: bool = false,
};

pub const CmpImmPayload = struct {
    cond: ICmpCond,
    ty: ScalarType,
    imm: u12 = 0,
    shift12: bool = false,
    /// When true, emits `CMN` (`ADDS XZR/WZR, Rn, #imm[, LSL #12]`).
    is_cmn: bool = false,
    /// When true, emits `TST` (`ANDS XZR/WZR, Rn, #bitmask`).
    is_tst: bool = false,
    bitmask: u13 = 0,
};

pub const FCmpPayload = struct {
    cond: FCmpCond,
    ty: ScalarType,
    /// When true, compares `lhs` against `#0.0` (`FCMP Sn/Dn, #0.0`) with rhs omitted.
    rhs_zero: bool = false,
};

/// Payload for `A64Op.select_ext` (`CSEL`/`CSINC`/`CSINV`/`CSNEG`/`CSETM`).
pub const SelectExtPayload = struct {
    cond_kind: SelectCondKind,
    csel_op: CselOp,
    cond: ICmpCond = .ne,
    cmp_ty: ScalarType = .i32,
    imm12: u12 = 0,
    shift12: bool = false,
    is_cmn: bool = false,
    is_tst: bool = false,
    bitmask: u13 = 0,
    shift_op: ShiftOp = .lsl,
    shift_amt: u6 = 0,
    /// When true, `Rn` is `XZR`/`WZR` and the true-value operand is omitted.
    t_zero: bool = false,
    /// When true, `Rm` is `XZR`/`WZR` and the false-value operand is omitted.
    f_zero: bool = false,
};

/// Payload for chained `CMP` + `CCMP` (`c1 && c2` or `c1 || c2`) used by
/// `icmp_ccmp`, `select_ccmp`, and `br_ccmp`.
pub const CcmpPayload = struct {
    is_or: bool,
    cond1: ICmpCond,
    ty1: ScalarType,
    c1_is_imm: bool,
    c1_imm12: u12 = 0,
    c1_shift12: bool = false,
    c1_is_cmn: bool = false,
    cond2: ICmpCond,
    ty2: ScalarType,
    c2_is_imm: bool,
    c2_imm5: u5 = 0,
};

pub const BrCcmpPayload = struct {
    ccmp: CcmpPayload,
    then_bb: MBlockId,
    else_bb: MBlockId,
};

/// Payload for single-instruction `TBZ`/`TBNZ` bit-test branches.
pub const BrTbzPayload = struct {
    bit: u6,
    /// True => `TBNZ` jumps to `then_bb`; false => `TBZ` jumps to `then_bb`.
    branch_if_set: bool,
    then_bb: MBlockId,
    else_bb: MBlockId,
};

pub const CastPayload = struct {
    src_ty: ScalarType,
    dst_ty: ScalarType,
};

pub const CallPayload = struct {
    sym_kind: SymKind,
    sym_id: u32,
    ret_count: u8,
};

/// ARMv8.9 `FEAT_CSSC` scalar GP min/max variant.
pub const CsscMinMaxOp = enum(u2) {
    smax = 0,
    umax = 1,
    smin = 2,
    umin = 3,
};

/// Narrowing mode for `A64Op.vstore_trunc` (`XTN` vs saturating `SQXTN`/`UQXTN`/`SQXTUN`).
pub const NarrowMode = enum(u2) {
    trunc = 0,
    sqxtn = 1,
    uqxtn = 2,
    sqxtun = 3,
};

pub const VLoadExtPayload = struct {
    src_elem: ir.VecElem,
    dst_elem: ir.VecElem,
    signed: bool,
    flags: MemFlags,
    off: i32,
};

pub const VStoreTruncPayload = struct {
    src_elem: ir.VecElem,
    dst_elem: ir.VecElem,
    mode: NarrowMode = .trunc,
    flags: MemFlags,
    off: i32,
};

pub const BrIfPayload = struct {
    then_bb: MBlockId,
    else_bb: MBlockId,
};

pub const BrCmpPayload = struct {
    cond: ICmpCond,
    ty: ScalarType,
    shift_op: ShiftOp = .lsl,
    shift_amt: u6 = 0,
    is_tst: bool = false,
    then_bb: MBlockId,
    else_bb: MBlockId,
};

pub const BrCmpImmPayload = struct {
    cond: ICmpCond,
    ty: ScalarType,
    imm: u12 = 0,
    shift12: bool = false,
    is_cmn: bool = false,
    is_tst: bool = false,
    bitmask: u13 = 0,
    then_bb: MBlockId,
    else_bb: MBlockId,
};

pub const BrFCmpPayload = struct {
    cond: FCmpCond,
    ty: ScalarType,
    rhs_zero: bool = false,
    then_bb: MBlockId,
    else_bb: MBlockId,
};

pub const BrTableCase = struct {
    lo: u64,
    hi: u64,
    target: MBlockId,
};

pub const BrTablePayload = struct {
    ty: ScalarType,
    default_bb: MBlockId,
    cases_start: u32,
    cases_len: u32,
};

/// Auxiliary payload tables produced alongside `VFunc` during AArch64 ISel.
pub const IselResult = struct {
    vfunc: VFunc,
    /// Target CPU feature flags captured at ISel time and consumed by `emit_mir.zig`.
    opts: IselOptions = .{},
    imms: std.ArrayListUnmanaged(u64) = .empty,
    f32_consts: std.ArrayListUnmanaged(u32) = .empty,
    f64_consts: std.ArrayListUnmanaged(u64) = .empty,
    slot_addrs: std.ArrayListUnmanaged(SlotAddrPayload) = .empty,
    syms: std.ArrayListUnmanaged(SymPayload) = .empty,
    mem_ops: std.ArrayListUnmanaged(MemPayload) = .empty,
    mem_idx_ops: std.ArrayListUnmanaged(MemIdxPayload) = .empty,
    mem_sym_ops: std.ArrayListUnmanaged(MemSymPayload) = .empty,
    bulk_mem_ops: std.ArrayListUnmanaged(BulkMemPayload) = .empty,
    atomic_rmw_ops: std.ArrayListUnmanaged(AtomicRmwPayload) = .empty,
    atomic_cmpxchg_ops: std.ArrayListUnmanaged(AtomicCmpxchgPayload) = .empty,
    cmps: std.ArrayListUnmanaged(CmpPayload) = .empty,
    cmp_imms: std.ArrayListUnmanaged(CmpImmPayload) = .empty,
    fcmps: std.ArrayListUnmanaged(FCmpPayload) = .empty,
    select_exts: std.ArrayListUnmanaged(SelectExtPayload) = .empty,
    ccmps: std.ArrayListUnmanaged(CcmpPayload) = .empty,
    casts: std.ArrayListUnmanaged(CastPayload) = .empty,
    calls: std.ArrayListUnmanaged(CallPayload) = .empty,
    vload_ext_ops: std.ArrayListUnmanaged(VLoadExtPayload) = .empty,
    vstore_trunc_ops: std.ArrayListUnmanaged(VStoreTruncPayload) = .empty,
    br_ifs: std.ArrayListUnmanaged(BrIfPayload) = .empty,
    br_tbz_ops: std.ArrayListUnmanaged(BrTbzPayload) = .empty,
    br_cmps: std.ArrayListUnmanaged(BrCmpPayload) = .empty,
    br_cmp_imms: std.ArrayListUnmanaged(BrCmpImmPayload) = .empty,
    br_ccmps: std.ArrayListUnmanaged(BrCcmpPayload) = .empty,
    br_fcmps: std.ArrayListUnmanaged(BrFCmpPayload) = .empty,
    br_tables: std.ArrayListUnmanaged(BrTablePayload) = .empty,
    br_table_cases: std.ArrayListUnmanaged(BrTableCase) = .empty,
    /// Per-IR-slot flag: true iff at least one `stack_addr` referenced this slot.
    slot_used: []bool = &.{},
    /// True iff any direct or indirect call was selected in this function.
    has_calls: bool = false,

    pub fn deinit(self: *IselResult, gpa: Allocator) void {
        self.vfunc.deinit(gpa);
        self.imms.deinit(gpa);
        self.f32_consts.deinit(gpa);
        self.f64_consts.deinit(gpa);
        self.slot_addrs.deinit(gpa);
        self.syms.deinit(gpa);
        self.mem_ops.deinit(gpa);
        self.mem_idx_ops.deinit(gpa);
        self.mem_sym_ops.deinit(gpa);
        self.bulk_mem_ops.deinit(gpa);
        self.atomic_rmw_ops.deinit(gpa);
        self.atomic_cmpxchg_ops.deinit(gpa);
        self.cmps.deinit(gpa);
        self.cmp_imms.deinit(gpa);
        self.fcmps.deinit(gpa);
        self.select_exts.deinit(gpa);
        self.ccmps.deinit(gpa);
        self.casts.deinit(gpa);
        self.calls.deinit(gpa);
        self.vload_ext_ops.deinit(gpa);
        self.vstore_trunc_ops.deinit(gpa);
        self.br_ifs.deinit(gpa);
        self.br_tbz_ops.deinit(gpa);
        self.br_cmps.deinit(gpa);
        self.br_cmp_imms.deinit(gpa);
        self.br_ccmps.deinit(gpa);
        self.br_fcmps.deinit(gpa);
        self.br_tables.deinit(gpa);
        self.br_table_cases.deinit(gpa);
        if (self.slot_used.len > 0) gpa.free(self.slot_used);
        self.* = undefined;
    }
};

/// Maps an SSA `ScalarType` to its AArch64 `RegClass`, or `null` if unsupported.
/// `v128` shares the 32-register NEON/FP bank (`.fp`); `v256` stays unsupported on NEON.
pub fn scalarRegClass(ty: ScalarType) ?RegClass {
    return switch (ty) {
        .i1, .i8, .i16, .i32, .i64, .ptr => .gp,
        .f32, .f64, .v128 => .fp,
        .void, .i128, .v256, .v512 => null,
    };
}

/// Maps an SSA `ScalarType` to its register storage byte size, or `null` if unsupported.
pub fn scalarByteSize(ty: ScalarType) ?u8 {
    return switch (ty) {
        .i1, .i8 => 1,
        .i16 => 2,
        .i32, .f32 => 4,
        .i64, .f64, .ptr => 8,
        .v128 => 16,
        .void, .i128, .v256, .v512 => null,
    };
}

/// Selects AArch64 virtual machine instructions for `func`.
pub fn select(
    gpa: Allocator,
    func: *const Func,
    cfg: *const cfg_mod.Cfg,
    opts: IselOptions,
) IselError!IselResult {
    if (opts.any_error_tracing) return error.Unsupported;
    if (func.target.ptr_bits != 64 or func.target.endian != .little) return error.Unsupported;
    if (func.abi_cc != .auto and func.abi_cc != .aapcs64) return error.Unsupported;
    if (func.gpu_shared_slots.items.len > 0) return error.Unsupported;

    var out: IselResult = .{
        .vfunc = VFunc.init(func.name, a64_target.aapcs64_target_desc),
        .opts = opts,
    };
    errdefer out.deinit(gpa);

    const num_blocks = func.blocks.items.len;
    const num_insts = func.insts.items.len;

    out.slot_used = try gpa.alloc(bool, func.slots.items.len);
    @memset(out.slot_used, false);

    // Pre-create 1:1 machine blocks matching IR BlockId indices.
    for (0..num_blocks) |bi| {
        const mb = try out.vfunc.addBlock(gpa);
        assert(mb.index() == bi);
        const mblk = &out.vfunc.blocks.items[mb.index()];
        mblk.loop_depth = @intCast(@min(cfg.loop_depth[bi], std.math.maxInt(u16)));
        const ir_blk = func.blockConst(BlockId.fromIndex(@intCast(bi)));
        if (ir_blk.terminator()) |tid| {
            const top = func.instConst(tid).op;
            if (top == .trap or top == .unreach) mblk.is_cold = true;
        }
    }

    const inst_vreg = try gpa.alloc(VReg, num_insts);
    defer gpa.free(inst_vreg);
    @memset(inst_vreg, .none);

    // Entry block parameters -> fixed AAPCS64 GP (`x0..x7`) / FP (`v0..v7`) registers.
    {
        const entry_blk = func.blockConst(BlockId.fromIndex(0));
        var entry_ops: std.ArrayListUnmanaged(Operand) = .empty;
        defer entry_ops.deinit(gpa);
        var gp_i: usize = 0;
        var fp_i: usize = 0;
        for (entry_blk.params.items, 0..) |pid, pi| {
            const pty = func.instConst(pid).ty;
            const rc = scalarRegClass(pty) orelse return error.Unsupported;
            const bs = scalarByteSize(pty) orelse return error.Unsupported;
            // On AAPCS64, the hidden `sret` pointer arrives in `x8` without consuming `x0..x7`.
            const preg: PhysReg = if (pi == 0 and func.a64_sret) blk: {
                if (rc != .gp) return error.Unsupported;
                break :blk a64_target.gp.x8;
            } else switch (rc) {
                .gp => blk: {
                    if (gp_i >= a64_target.int_param_regs.len) return error.Unsupported;
                    const r = a64_target.int_param_regs[gp_i];
                    gp_i += 1;
                    break :blk r;
                },
                .fp => blk: {
                    if (fp_i >= a64_target.fp_param_regs.len) return error.Unsupported;
                    const r = a64_target.fp_param_regs[fp_i];
                    fp_i += 1;
                    break :blk r;
                },
            };
            const vr = try out.vfunc.addVReg(gpa, rc, bs);
            inst_vreg[pid.index()] = vr;
            try entry_ops.append(gpa, .{
                .vreg = vr,
                .kind = .def,
                .constraint = .{ .fixed = preg },
            });
        }
        if (entry_ops.items.len > 0) {
            _ = try out.vfunc.appendInst(gpa, MBlockId.fromIndex(0), @backingInt(A64Op.entry_args), entry_ops.items, .{});
        }
    }

    // Non-entry block parameters -> MBlock params.
    for (1..num_blocks) |bi| {
        const blk = func.blockConst(BlockId.fromIndex(@intCast(bi)));
        const mb = MBlockId.fromIndex(@intCast(bi));
        for (blk.params.items) |pid| {
            const pty = func.instConst(pid).ty;
            const rc = scalarRegClass(pty) orelse return error.Unsupported;
            const bs = scalarByteSize(pty) orelse return error.Unsupported;
            const vr = try out.vfunc.addBlockParam(gpa, mb, rc, bs);
            inst_vreg[pid.index()] = vr;
        }
    }

    // Count SSA uses so single-use producers and folded constants can be fused cleanly.
    const use_counts = try gpa.alloc(u32, num_insts);
    defer gpa.free(use_counts);
    @memset(use_counts, 0);
    for (cfg.rpo) |bid| {
        const blk = func.blockConst(bid);
        for (blk.insts.items) |iid| {
            countInstUses(func, iid, use_counts);
        }
    }

    const fused_inst = try gpa.alloc(bool, num_insts);
    defer gpa.free(fused_inst);
    @memset(fused_inst, false);

    // Count uses of `iconst`/`fconst` completely folded into immediate-bearing instructions
    // so dead `movz`/`fmov` materializations are skipped when every use is folded.
    const folded_const_uses = try gpa.alloc(u32, num_insts);
    defer gpa.free(folded_const_uses);
    @memset(folded_const_uses, 0);

    const plans = try gpa.alloc(MatchPlan, num_insts);
    defer gpa.free(plans);
    @memset(plans, .none);

    // Marks `.i16` `.load` and `.float_to_f16` instructions whose uses are all FP-domain
    // (`.f16_to_f32` / non-atomic `.store.val`) in the same block so they stay in FP `H` regs
    // (`LDR H` / `FCVT H, S` / `STR H` / `FCVT S, H`) with zero GP<->FP `FMOV` crossings.
    const fp_half_inst = try gpa.alloc(bool, num_insts);
    defer gpa.free(fp_half_inst);
    @memset(fp_half_inst, false);

    var planner: FusionPlanner = .{
        .func = func,
        .opts = opts,
        .use_counts = use_counts,
        .fused_inst = fused_inst,
        .folded_uses = folded_const_uses,
        .fp_half_inst = fp_half_inst,
        .plans = plans,
    };
    for (cfg.rpo) |bid| {
        planner.planBlock(bid);
    }

    var ctx: Ctx = .{
        .gpa = gpa,
        .func = func,
        .out = &out,
        .opts = opts,
        .inst_vreg = inst_vreg,
        .plans = plans,
        .fp_half_inst = fp_half_inst,
    };

    for (cfg.rpo) |bid| {
        ctx.saw_compiler_barrier = false;
        ctx.vshift_cnt_len = 0;
        const blk = func.blockConst(bid);
        const mb = MBlockId.fromIndex(bid.index());
        var ii: usize = 0;
        while (ii < blk.insts.items.len) : (ii += 1) {
            const iid = blk.insts.items[ii];
            const inst = func.instConst(iid);
            if (fused_inst[iid.index()]) continue;
            if ((inst.op == .iconst or inst.op == .fconst or inst.op == .shl) and
                folded_const_uses[iid.index()] > 0 and
                folded_const_uses[iid.index()] == use_counts[iid.index()])
            {
                continue;
            }

            // Pair `call` / `call_indirect` with immediately following `call_ret2`.
            var ret2_id: InstId = .none;
            if ((inst.op == .call or inst.op == .call_indirect) and
                ii + 1 < blk.insts.items.len and
                func.instConst(blk.insts.items[ii + 1]).op == .call_ret2)
            {
                ret2_id = blk.insts.items[ii + 1];
                ii += 1;
            }

            try ctx.selectInst(mb, iid, ret2_id);
        }
    }

    return out;
}

/// Matched instruction-fusion plan attached to a root SSA instruction by the
/// reverse-order `FusionPlanner` pass before forward `VInst` emission.
///
/// Why: Separating pattern matching (reverse order within each block) from VInst
/// emission (forward order) guarantees every multi-level fusion (e.g.
/// `sext(load(ptr_add(base, shl(zext(idx), 2))))` or `br_if(icmp(bit_and(x, 1<<k), 0))`)
/// accounts for every fused producer and folded constant atomically with zero
/// risk of dangling `VReg.none` uses or dead constant materializations.
const MatchPlan = union(enum) {
    none,
    load_idx: struct {
        base: InstId,
        index: InstId,
        extend: IndexExtend,
        scaled: bool,
        load_ty: ScalarType,
        sign_ext: bool,
        flags: MemFlags,
    },
    store_idx: struct {
        base: InstId,
        index: InstId,
        val: InstId,
        extend: IndexExtend,
        scaled: bool,
        val_ty: ScalarType,
        flags: MemFlags,
    },
    load_sym: struct {
        sym: SymPayload,
        load_ty: ScalarType,
        sign_ext: bool,
        flags: MemFlags,
    },
    store_sym: struct {
        sym: SymPayload,
        val: InstId,
        val_ty: ScalarType,
        flags: MemFlags,
    },
    load_sext: struct {
        ptr: InstId,
        off: i32,
        load_ty: ScalarType,
        flags: MemFlags,
    },
    add_sub_imm: struct {
        is_sub: bool,
        lhs: InstId,
        imm12: u12,
        shift12: bool,
    },
    shifted_alu: struct {
        op: A64Op,
        lhs: InstId,
        rhs: InstId,
        shift_op: ShiftOp,
        shift_amt: u6,
    },
    logic_imm: struct {
        op: A64Op,
        lhs: InstId,
        bitmask: u13,
    },
    shift_imm: struct {
        op: A64Op,
        lhs: InstId,
        amt: u6,
    },
    bitfield: struct {
        op: A64Op,
        src: InstId,
        immr: u6,
        imms: u6,
    },
    bfi: struct {
        dst_in: InstId,
        src: InstId,
        immr: u6,
        imms: u6,
    },
    extr: struct {
        hi: InstId,
        lo: InstId,
        lsb: u6,
    },
    mul_acc: struct {
        op: A64Op,
        a: InstId,
        b: InstId,
        c: InstId, // `.none` when accumulator is implicit zero (`mneg`/`smull`/`umull`/`fnmul`)
    },
    icmp_plan: ICmpMatch,
    fcmp_zero: struct {
        lhs: InstId,
        cond: FCmpCond,
        cmp_ty: ScalarType,
    },
    br_tbz: struct {
        val: InstId,
        bit: u6,
        branch_if_set: bool,
    },
    br_cmp_plan: ICmpMatch,
    br_fcmp_plan: struct {
        lhs: InstId,
        rhs: InstId,
        cond: FCmpCond,
        cmp_ty: ScalarType,
        rhs_zero: bool,
    },
    select_ext_plan: struct {
        cond_kind: SelectCondKind,
        csel_op: CselOp,
        cond_a: InstId,
        cond_b: InstId,
        t: InstId,
        f: InstId,
        cond: ICmpCond,
        cmp_ty: ScalarType,
        imm12: u12 = 0,
        shift12: bool = false,
        is_cmn: bool = false,
        is_tst: bool = false,
        bitmask: u13 = 0,
        shift_op: ShiftOp = .lsl,
        shift_amt: u6 = 0,
        t_zero: bool = false,
        f_zero: bool = false,
    },
    ccmp_plan: struct {
        payload: CcmpPayload,
        a1: InstId,
        b1: InstId,
        a2: InstId,
        b2: InstId,
        t: InstId = .none,
        f: InstId = .none,
    },
    add_sub_128: struct {
        is_sub: bool,
        lo_id: InstId,
        a_lo: InstId,
        b_lo: InstId,
        a_hi: InstId,
        b_hi: InstId, // `.none` when high rhs is implicit zero (`ADC`/`SBC hi, a_hi, XZR`)
    },
    /// ARMv8.9 `FEAT_CSSC` scalar GP `ABS Rd, Rn`.
    cssc_abs: struct {
        src: InstId,
    },
    /// ARMv8.9 `FEAT_CSSC` scalar GP `SMAX`/`SMIN`/`UMAX`/`UMIN` (register or 8-bit immediate).
    cssc_minmax: struct {
        op: CsscMinMaxOp,
        lhs: InstId,
        rhs: InstId = .none,
        is_imm: bool = false,
        imm8: u8 = 0,
    },
    /// Saturating narrowing vector store (`SQXTN`/`UQXTN`/`SQXTUN` fused from clamp `vbin`s).
    vstore_trunc_plan: struct {
        val: InstId,
        mode: NarrowMode,
    },
    /// Coalesced pair of adjacent narrowing vector stores (`off` and `off + single_store_bytes`)
    /// into `op` + `op2` + wide `STR D`/`STR Q`.
    vstore_trunc_pair_plan: struct {
        val_lo: InstId,
        val_hi: InstId,
        mode: NarrowMode,
        off: i32,
    },
    /// ARMv8.2 `FEAT_SHA3` 3-input XOR (`EOR3 Vd.16B, Va.16B, Vb.16B, Vc.16B`).
    vsha3_eor3: struct {
        a: InstId,
        b: InstId,
        c: InstId,
    },
    /// ARMv8.2 `FEAT_SHA3` bit-clear-and-XOR (`BCAX Vd.16B, Vn.16B, Vm.16B, Va.16B`).
    vsha3_bcax: struct {
        n: InstId,
        m: InstId,
        a: InstId,
    },
    /// ARMv8.2 `FEAT_SHA3` 64-bit lane XOR + rotate-right (`XAR Vd.2D, Va.2D, Vb.2D, #imm6`).
    vsha3_xar: struct {
        a: InstId,
        b: InstId,
        imm6: u6,
    },
    /// ARMv8.2 `FEAT_SHA3` 64-bit lane rotate-left-1 + XOR (`RAX1 Vd.2D, Va.2D, Vb.2D`).
    vsha3_rax1: struct {
        a: InstId,
        b: InstId,
    },
    /// Direct FP `FCVT Sd, Hn` fused with `vextract(.i16, lane=0, vec)` (zero GP crossing).
    f16_to_f32_fp: struct {
        vec: InstId,
    },
};

const ICmpMatch = struct {
    lhs: InstId,
    rhs: InstId = .none,
    cond: ICmpCond,
    cmp_ty: ScalarType,
    is_imm: bool = false,
    imm12: u12 = 0,
    shift12: bool = false,
    is_cmn: bool = false,
    is_tst: bool = false,
    bitmask: u13 = 0,
    shift_op: ShiftOp = .lsl,
    shift_amt: u6 = 0,
};

/// Reverse-order per-block pattern matcher that populates `plans`, `fused_inst`, and `folded_uses`.
const FusionPlanner = struct {
    func: *const Func,
    opts: IselOptions,
    use_counts: []const u32,
    fused_inst: []bool,
    folded_uses: []u32,
    fp_half_inst: []bool,
    plans: []MatchPlan,

    inline fn isSingleInBlock(self: *const FusionPlanner, id: InstId, bid: BlockId) bool {
        return !self.fused_inst[id.index()] and
            self.func.instConst(id).block == bid and
            self.use_counts[id.index()] == 1;
    }

    inline fn isWordOrDword(ty: ScalarType) bool {
        return ty == .i32 or ty == .i64 or ty == .ptr;
    }

    inline fn bitWidth(self: *const FusionPlanner, ty: ScalarType) u7 {
        return @intCast(ty.bitSize(self.func.target));
    }

    fn constMasked(self: *const FusionPlanner, id: InstId, ty: ScalarType) ?u64 {
        const inst = self.func.instConst(id);
        if (inst.op != .iconst) return null;
        return eval.maskBits(inst.data.imm64, ty.bitSize(self.func.target));
    }

    fn isConstFZero(self: *const FusionPlanner, id: InstId, ty: ScalarType) bool {
        const inst = self.func.instConst(id);
        if (inst.op != .fconst) return false;
        return switch (ty) {
            .f32 => (@as(u32, @truncate(inst.data.imm64)) & 0x7fff_ffff) == 0,
            .f64 => (inst.data.imm64 & 0x7fff_ffff_ffff_ffff) == 0,
            else => false,
        };
    }

    fn constShiftAmt(self: *const FusionPlanner, id: InstId, ty: ScalarType) ?u6 {
        const inst = self.func.instConst(id);
        if (inst.op != .iconst) return null;
        const width: u64 = switch (ty) {
            .i1, .i8 => 8,
            .i16 => 16,
            .i32 => 32,
            .i64, .ptr => 64,
            else => return null,
        };
        const amt = inst.data.imm64;
        if (amt < width) return @intCast(amt);
        return null;
    }

    const ShiftedReg = struct {
        shift_id: InstId,
        const_id: InstId,
        src: InstId,
        op: ShiftOp,
        amt: u6,
    };

    fn peekShiftedReg(self: *const FusionPlanner, id: InstId, bid: BlockId, ty: ScalarType, allow_ror: bool) ?ShiftedReg {
        if (!isWordOrDword(ty) or !self.isSingleInBlock(id, bid)) return null;
        const inst = self.func.instConst(id);
        if (inst.ty != ty) return null;
        const sop: ShiftOp = switch (inst.op) {
            .shl => .lsl,
            .shr_u => .lsr,
            .shr_s => .asr,
            .rotr => if (allow_ror) .ror else return null,
            else => return null,
        };
        const amt = self.constShiftAmt(inst.data.bin.b, ty) orelse return null;
        if (amt == 0) return null;
        return .{
            .shift_id = id,
            .const_id = inst.data.bin.b,
            .src = inst.data.bin.a,
            .op = sop,
            .amt = amt,
        };
    }

    const WideMulMatch = struct {
        op: A64Op,
        a: InstId,
        b: InstId,
        fuse_a: InstId,
        fuse_b: InstId, // may equal `fuse_a` when `mul(ext, ext)` squares a 2-use ext
    };

    fn peekWideMul32(self: *const FusionPlanner, mul_inst: *const ir.Inst, bid: BlockId) ?WideMulMatch {
        if (mul_inst.ty != .i64) return null;
        const aid = mul_inst.data.bin.a;
        const bid_op = mul_inst.data.bin.b;
        const ai = self.func.instConst(aid);
        const bi = self.func.instConst(bid_op);
        if (ai.op != bi.op or (ai.op != .sext and ai.op != .zext)) return null;
        if (self.func.instConst(ai.data.un.a).ty != .i32 or self.func.instConst(bi.data.un.a).ty != .i32) return null;
        if (aid == bid_op) {
            if (self.fused_inst[aid.index()] or ai.block != bid or self.use_counts[aid.index()] != 2) return null;
        } else {
            if (!self.isSingleInBlock(aid, bid) or !self.isSingleInBlock(bid_op, bid)) return null;
        }
        return .{
            .op = if (ai.op == .sext) .smaddl else .umaddl,
            .a = ai.data.un.a,
            .b = bi.data.un.a,
            .fuse_a = aid,
            .fuse_b = bid_op,
        };
    }

    /// Returns true iff any instruction strictly between `earlier_id` and `later_pos`
    /// in `blk` has side effects (writes memory, synchronizes, calls, or may trap).
    fn hasSideEffectBetween(self: *const FusionPlanner, blk: *const ir.Block, earlier_id: InstId, later_pos: usize) bool {
        var i = later_pos;
        while (i > 0) {
            i -= 1;
            const cur_id = blk.insts.items[i];
            if (cur_id == earlier_id) return false;
            const cur = self.func.instConst(cur_id);
            switch (cur.op) {
                .iconst, .fconst, .undef, .stack_addr, .sym_addr, .arg_addr, .call_arg_addr, .ret_addr,
                .add, .sub, .mul, .mul_hi_u, .mul_hi_s, .bit_and, .bit_or, .bit_xor,
                .shl, .shr_u, .shr_s, .rotl, .rotr, .clz, .ctz, .popcnt, .bswap, .bit_reverse,
                .neg, .bit_not, .ptr_add,
                .fadd, .fsub, .fmul, .fdiv, .fma, .fneg, .fabs, .fsqrt,
                .ffloor, .fceil, .ftrunc, .fround, .fround_even, .fmin, .fmax,
                .icmp, .fcmp, .select,
                .zext, .sext, .trunc, .bitcast, .int_to_float_s, .int_to_float_u,
                .float_cast, .f16_to_f32, .float_to_f16, .ptr_to_int, .int_to_ptr,
                .a64_crc32,
                .vzero, .vsplat, .vbin, .vreduce, .vextract, .vinsert, .vfma, .vcmp, .vselect, .vmovemask,
                .vshufb, .vshift_imm, .vshift, .vrev, .vinterleave_lo, .vinterleave_hi, .vdot,
                => {},
                .load => if (cur.data.load.flags.is_atomic or cur.data.load.flags.is_volatile) return true,
                else => return true,
            }
        }
        return true;
    }

    /// Returns true iff any instruction strictly between `lo_id` and `hi_pos` (excluding
    /// `skip0` and `skip1`, which are themselves fused into the 128-bit op) reads `lo_id`.
    fn hasUseOfBetween(self: *const FusionPlanner, blk: *const ir.Block, lo_id: InstId, hi_pos: usize, skip0: InstId, skip1: InstId) bool {
        var i = hi_pos;
        while (i > 0) {
            i -= 1;
            const cur_id = blk.insts.items[i];
            if (cur_id == lo_id) return false;
            if (cur_id == skip0 or cur_id == skip1) continue;
            if (instDirectlyUses(self.func, cur_id, lo_id)) return true;
        }
        return true;
    }

    /// Attempts to fuse a memory address `(ptr_id, off)` into either `ADRP`+`LDR`/`STR`
    /// (for aligned direct local/UAV/lazy `sym_addr`) or scaled/extended register offset
    /// (`ptr_add(base, idx / shl / mul / zext32 / sext32)`). Commits fused producers and
    /// folded shift/scale constants on match.
    fn tryMatchAddr(
        self: *FusionPlanner,
        bid: BlockId,
        ptr_id: InstId,
        off: i32,
        mem_ty: ScalarType,
        flags: MemFlags,
        sign_ext: bool,
        is_store: bool,
        store_val: InstId,
    ) ?MatchPlan {
        if (off != 0 or flags.is_atomic) return null;
        const bs = scalarByteSize(mem_ty) orelse return null;
        if (!self.isSingleInBlock(ptr_id, bid)) return null;
        const ptr_inst = self.func.instConst(ptr_id);

        // 1. Direct `ADRP` + `LDR`/`STR` symbol fusion (preserve GOT indirection for extern navs
        //    and require symbol/access alignment >= access byte size for ELF `LDST*_ABS_LO12_NC`).
        if (ptr_inst.op == .sym_addr and flags.alignment() >= bs) {
            const sym = ptr_inst.data.sym;
            const is_direct = (sym.kind == .nav and !sym.is_extern) or sym.kind == .uav or sym.kind == .lazy_sym;
            if (is_direct) {
                self.fused_inst[ptr_id.index()] = true;
                const sp: SymPayload = .{ .kind = sym.kind, .id = sym.id, .is_extern = sym.is_extern };
                if (is_store) {
                    return .{ .store_sym = .{ .sym = sp, .val = store_val, .val_ty = mem_ty, .flags = flags } };
                } else {
                    return .{ .load_sym = .{ .sym = sp, .load_ty = mem_ty, .sign_ext = sign_ext, .flags = flags } };
                }
            }
        }

        // 2. Scaled/extended register-offset `[Xn, Xm, LSL #scale]` / `[Xn, Wm, UXTW/SXTW #scale]`.
        if (ptr_inst.op == .ptr_add) {
            const base_id = ptr_inst.data.bin.a;
            const off_id = ptr_inst.data.bin.b;
            if (self.func.instConst(base_id).ty != .ptr) return null;
            const off_ty = self.func.instConst(off_id).ty;
            if (off_ty != .i64 and off_ty != .ptr) return null;

            const log2_bs: u6 = @intCast(@ctz(bs));
            var index_id: InstId = off_id;
            var extend: IndexExtend = .lsl;
            var scaled = false;
            var fuse_scale_id: InstId = .none;
            var fold_scale_id: InstId = .none;
            var fold_const_id: InstId = .none;
            var fuse_ext_id: InstId = .none;

            const off_inst = self.func.instConst(off_id);
            if (off_inst.op == .iconst) {
                // Leave `ptr_add(base, const)` to `add_imm` / normal lowering rather than
                // forcing a register index materialization.
                return null;
            } else if (off_inst.block == bid and !self.fused_inst[off_id.index()] and off_inst.op == .shl) {
                if (self.constShiftAmt(off_inst.data.bin.b, off_ty)) |amt| {
                    if (amt == 0 or (bs > 1 and amt == log2_bs)) {
                        const single_use = (self.use_counts[off_id.index()] == 1);
                        if (single_use) {
                            fuse_scale_id = off_id;
                            fold_const_id = off_inst.data.bin.b;
                            index_id = off_inst.data.bin.a;
                            scaled = (amt != 0);
                        } else if (amt != 0) {
                            // Multi-use `shl(idx, log2(bs))` shared across several indexed loads/stores
                            // in the same block folds into free hardware `[Xn, Xm, LSL #scale]`; once
                            // all uses fold, `planBlock` eliminates the `shl` and credits its shift const.
                            fold_scale_id = off_id;
                            index_id = off_inst.data.bin.a;
                            scaled = true;
                        }
                    }
                }
            } else if (self.isSingleInBlock(off_id, bid) and off_inst.op == .mul) {
                if (self.constMasked(off_inst.data.bin.b, off_ty)) |c| {
                    if (c == 1 or (bs > 1 and c == bs)) {
                        fuse_scale_id = off_id;
                        fold_const_id = off_inst.data.bin.b;
                        index_id = off_inst.data.bin.a;
                        scaled = (c == bs and bs > 1);
                    }
                } else if (self.constMasked(off_inst.data.bin.a, off_ty)) |c| {
                    if (c == 1 or (bs > 1 and c == bs)) {
                        fuse_scale_id = off_id;
                        fold_const_id = off_inst.data.bin.a;
                        index_id = off_inst.data.bin.b;
                        scaled = (c == bs and bs > 1);
                    }
                }
            }

            // Fold inner `zext`/`sext` from `i32` into `UXTW`/`SXTW` (only when `off_id` was not
            // left live for another user, so we never fuse an extension still needed by `shl`).
            if (fold_scale_id == .none and self.isSingleInBlock(index_id, bid)) {
                const idx_inst = self.func.instConst(index_id);
                if ((idx_inst.op == .zext or idx_inst.op == .sext) and
                    self.func.instConst(idx_inst.data.un.a).ty == .i32)
                {
                    fuse_ext_id = index_id;
                    extend = if (idx_inst.op == .zext) .uxtw else .sxtw;
                    index_id = idx_inst.data.un.a;
                }
            }

            // Commit matched chain atomically.
            self.fused_inst[ptr_id.index()] = true;
            if (fuse_scale_id != .none) self.fused_inst[fuse_scale_id.index()] = true;
            if (fold_scale_id != .none) self.folded_uses[fold_scale_id.index()] += 1;
            if (fold_const_id != .none) self.folded_uses[fold_const_id.index()] += 1;
            if (fuse_ext_id != .none) self.fused_inst[fuse_ext_id.index()] = true;

            if (is_store) {
                return .{ .store_idx = .{
                    .base = base_id,
                    .index = index_id,
                    .val = store_val,
                    .extend = extend,
                    .scaled = scaled,
                    .val_ty = mem_ty,
                    .flags = flags,
                } };
            } else {
                return .{ .load_idx = .{
                    .base = base_id,
                    .index = index_id,
                    .extend = extend,
                    .scaled = scaled,
                    .load_ty = mem_ty,
                    .sign_ext = sign_ext,
                    .flags = flags,
                } };
            }
        }
        return null;
    }

    /// Matches an `icmp` instruction into `TST`, `CMP`/`CMN` immediate (with `LSL #12`),
    /// shifted-register `CMP`, or plain register `CMP`, committing any fused child
    /// producers and folded constants.
    fn matchICmp(self: *FusionPlanner, bid: BlockId, cinst: *const ir.Inst) ?ICmpMatch {
        const a_id = cinst.data.icmp.a;
        const b_id = cinst.data.icmp.b;
        const cond = cinst.data.icmp.cond;
        const ty = self.func.instConst(a_id).ty;
        if (scalarRegClass(ty) != .gp) return null;
        const is_32_64 = isWordOrDword(ty);
        const is_64 = (ty == .i64 or ty == .ptr);

        // 1. `TST`: `(x & mask_or_y) == 0` / `!= 0`.
        if (cond == .eq or cond == .ne) {
            const pair: ?struct { and_id: InstId, zero_id: InstId } = if (self.constMasked(b_id, ty) == @as(?u64, 0) and
                self.isSingleInBlock(a_id, bid) and self.func.instConst(a_id).op == .bit_and)
                .{ .and_id = a_id, .zero_id = b_id }
            else if (self.constMasked(a_id, ty) == @as(?u64, 0) and
                self.isSingleInBlock(b_id, bid) and self.func.instConst(b_id).op == .bit_and)
                .{ .and_id = b_id, .zero_id = a_id }
            else
                null;

            if (pair) |p| {
                const and_inst = self.func.instConst(p.and_id);
                const x_id = and_inst.data.bin.a;
                const y_id = and_inst.data.bin.b;
                // Bitmask immediate `TST Rn, #bitmask` works even for subword types because
                // `constMasked` zeros upper bits of the mask!
                if (self.constMasked(y_id, ty)) |m| {
                    if (encodeBitmaskImm(m, is_64)) |bm| {
                        self.fused_inst[p.and_id.index()] = true;
                        self.folded_uses[p.zero_id.index()] += 1;
                        self.folded_uses[y_id.index()] += 1;
                        return .{
                            .lhs = x_id,
                            .cond = cond,
                            .cmp_ty = ty,
                            .is_imm = true,
                            .is_tst = true,
                            .bitmask = bm.pack(),
                        };
                    }
                }
                if (self.constMasked(x_id, ty)) |m| {
                    if (encodeBitmaskImm(m, is_64)) |bm| {
                        self.fused_inst[p.and_id.index()] = true;
                        self.folded_uses[p.zero_id.index()] += 1;
                        self.folded_uses[x_id.index()] += 1;
                        return .{
                            .lhs = y_id,
                            .cond = cond,
                            .cmp_ty = ty,
                            .is_imm = true,
                            .is_tst = true,
                            .bitmask = bm.pack(),
                        };
                    }
                }
                if (is_32_64) {
                    self.fused_inst[p.and_id.index()] = true;
                    self.folded_uses[p.zero_id.index()] += 1;
                    if (self.peekShiftedReg(y_id, bid, ty, true)) |sr| {
                        self.fused_inst[sr.shift_id.index()] = true;
                        self.folded_uses[sr.const_id.index()] += 1;
                        return .{ .lhs = x_id, .rhs = sr.src, .cond = cond, .cmp_ty = ty, .is_tst = true, .shift_op = sr.op, .shift_amt = sr.amt };
                    }
                    if (self.peekShiftedReg(x_id, bid, ty, true)) |sr| {
                        self.fused_inst[sr.shift_id.index()] = true;
                        self.folded_uses[sr.const_id.index()] += 1;
                        return .{ .lhs = y_id, .rhs = sr.src, .cond = cond, .cmp_ty = ty, .is_tst = true, .shift_op = sr.op, .shift_amt = sr.amt };
                    }
                    return .{ .lhs = x_id, .rhs = y_id, .cond = cond, .cmp_ty = ty, .is_tst = true };
                }
            }
        }

        // 2. Immediate `CMP` / `CMN` / `LSL #12` (check rhs, then commutative lhs with swapped cond).
        if (self.func.instConst(b_id).op == .iconst) {
            if (encodeAddSubImm(self.func.instConst(b_id).data.imm64, ty, self.func.target, is_32_64, is_32_64)) |ai| {
                self.folded_uses[b_id.index()] += 1;
                return .{
                    .lhs = a_id,
                    .cond = cond,
                    .cmp_ty = ty,
                    .is_imm = true,
                    .imm12 = ai.imm12,
                    .shift12 = ai.shift12,
                    .is_cmn = ai.negated,
                };
            }
        }
        if (self.func.instConst(a_id).op == .iconst) {
            if (encodeAddSubImm(self.func.instConst(a_id).data.imm64, ty, self.func.target, is_32_64, is_32_64)) |ai| {
                self.folded_uses[a_id.index()] += 1;
                return .{
                    .lhs = b_id,
                    .cond = cond.swap(),
                    .cmp_ty = ty,
                    .is_imm = true,
                    .imm12 = ai.imm12,
                    .shift12 = ai.shift12,
                    .is_cmn = ai.negated,
                };
            }
        }

        // 3. Shifted-register `CMP` (`SUBS` supports LSL/LSR/ASR, not ROR).
        if (self.peekShiftedReg(b_id, bid, ty, false)) |sr| {
            self.fused_inst[sr.shift_id.index()] = true;
            self.folded_uses[sr.const_id.index()] += 1;
            return .{ .lhs = a_id, .rhs = sr.src, .cond = cond, .cmp_ty = ty, .shift_op = sr.op, .shift_amt = sr.amt };
        }
        if (self.peekShiftedReg(a_id, bid, ty, false)) |sr| {
            self.fused_inst[sr.shift_id.index()] = true;
            self.folded_uses[sr.const_id.index()] += 1;
            return .{ .lhs = b_id, .rhs = sr.src, .cond = cond.swap(), .cmp_ty = ty, .shift_op = sr.op, .shift_amt = sr.amt };
        }

        return .{ .lhs = a_id, .rhs = b_id, .cond = cond, .cmp_ty = ty };
    }

    /// Matches a single-use `bit_and(icmp1, icmp2)` or `bit_or(icmp1, icmp2)` into a
    /// chained `CMP` + `CCMP` sequence (`c1 && c2` / `c1 || c2`), such as range checks
    /// `(x >= lo) && (x <= hi)`.
    fn tryMatchCcmp(self: *FusionPlanner, bid: BlockId, comb_id: InstId, fuse_comb: bool, t_id: InstId, f_id: InstId) ?MatchPlan {
        const comb = self.func.instConst(comb_id);
        if (comb.ty != .i1 or (comb.op != .bit_and and comb.op != .bit_or)) return null;
        if (fuse_comb and !self.isSingleInBlock(comb_id, bid)) return null;

        var c1_id = comb.data.bin.a;
        var c2_id = comb.data.bin.b;
        if (c1_id == c2_id) return null;
        if (!self.isSingleInBlock(c1_id, bid) or !self.isSingleInBlock(c2_id, bid)) return null;
        var c1 = self.func.instConst(c1_id);
        var c2 = self.func.instConst(c2_id);
        if (c1.op != .icmp or c2.op != .icmp) return null;

        var ty1 = self.func.instConst(c1.data.icmp.a).ty;
        var ty2 = self.func.instConst(c2.data.icmp.a).ty;
        if (scalarRegClass(ty1) != .gp or scalarRegClass(ty2) != .gp) return null;

        // `CCMP` operates on 32/64-bit registers without subword normalization; swap if `c2` is subword.
        if (!isWordOrDword(ty2)) {
            if (!isWordOrDword(ty1)) return null;
            std.mem.swap(InstId, &c1_id, &c2_id);
            std.mem.swap(*const ir.Inst, &c1, &c2);
            std.mem.swap(ScalarType, &ty1, &ty2);
        }

        // First compare (`CMP`/`CMN`).
        var a1 = c1.data.icmp.a;
        var b1 = c1.data.icmp.b;
        var cond1 = c1.data.icmp.cond;
        var c1_is_imm = false;
        var c1_imm12: u12 = 0;
        var c1_shift12 = false;
        var c1_is_cmn = false;
        var fold_c1: InstId = .none;
        const c1_32_64 = isWordOrDword(ty1);
        if (self.func.instConst(b1).op == .iconst) {
            if (encodeAddSubImm(self.func.instConst(b1).data.imm64, ty1, self.func.target, c1_32_64, c1_32_64)) |ai| {
                c1_is_imm = true;
                c1_imm12 = ai.imm12;
                c1_shift12 = ai.shift12;
                c1_is_cmn = ai.negated;
                fold_c1 = b1;
                b1 = .none;
            }
        } else if (self.func.instConst(a1).op == .iconst) {
            if (encodeAddSubImm(self.func.instConst(a1).data.imm64, ty1, self.func.target, c1_32_64, c1_32_64)) |ai| {
                c1_is_imm = true;
                c1_imm12 = ai.imm12;
                c1_shift12 = ai.shift12;
                c1_is_cmn = ai.negated;
                fold_c1 = a1;
                a1 = b1;
                b1 = .none;
                cond1 = cond1.swap();
            }
        }

        // Second compare (`CCMP` with `u5` immediate `0..31` or register).
        var a2 = c2.data.icmp.a;
        var b2 = c2.data.icmp.b;
        var cond2 = c2.data.icmp.cond;
        var c2_is_imm = false;
        var c2_imm5: u5 = 0;
        var fold_c2: InstId = .none;
        if (self.constMasked(b2, ty2)) |v| {
            if (v <= 31) {
                c2_is_imm = true;
                c2_imm5 = @intCast(v);
                fold_c2 = b2;
                b2 = .none;
            }
        } else if (self.constMasked(a2, ty2)) |v| {
            if (v <= 31) {
                c2_is_imm = true;
                c2_imm5 = @intCast(v);
                fold_c2 = a2;
                a2 = b2;
                b2 = .none;
                cond2 = cond2.swap();
            }
        }

        // Commit atomically.
        if (fuse_comb) self.fused_inst[comb_id.index()] = true;
        self.fused_inst[c1_id.index()] = true;
        self.fused_inst[c2_id.index()] = true;
        if (fold_c1 != .none) self.folded_uses[fold_c1.index()] += 1;
        if (fold_c2 != .none) self.folded_uses[fold_c2.index()] += 1;

        return .{ .ccmp_plan = .{
            .payload = .{
                .is_or = (comb.op == .bit_or),
                .cond1 = cond1,
                .ty1 = ty1,
                .c1_is_imm = c1_is_imm,
                .c1_imm12 = c1_imm12,
                .c1_shift12 = c1_shift12,
                .c1_is_cmn = c1_is_cmn,
                .cond2 = cond2,
                .ty2 = ty2,
                .c2_is_imm = c2_is_imm,
                .c2_imm5 = c2_imm5,
            },
            .a1 = a1,
            .b1 = b1,
            .a2 = a2,
            .b2 = b2,
            .t = t_id,
            .f = f_id,
        } };
    }

    /// Attempts to match a single-use `icmp` feeding `br_if` into a single `TBZ`/`TBNZ`
    /// instruction: `(x & (1 << k)) == 0 / != 0`, `(x & (1 << k)) == (1 << k)`, or signed
    /// sign-bit comparisons (`x < 0`, `x >= 0`, `x <= -1`, `x > -1`).
    fn tryMatchBrTbz(self: *FusionPlanner, bid: BlockId, cid: InstId) ?MatchPlan {
        const cinst = self.func.instConst(cid);
        if (cinst.op != .icmp) return null;
        const a_id = cinst.data.icmp.a;
        const b_id = cinst.data.icmp.b;
        const cond = cinst.data.icmp.cond;
        const ty = self.func.instConst(a_id).ty;
        if (scalarRegClass(ty) != .gp) return null;

        // 1. `(x & (1 << k)) == 0 / != 0` or `(x & (1 << k)) == (1 << k) / != (1 << k)`.
        if (cond == .eq or cond == .ne) {
            const pair: ?struct { and_id: InstId, cmp_c_id: InstId, cmp_val: u64 } = blk: {
                if (self.constMasked(b_id, ty)) |cv| {
                    if (self.isSingleInBlock(a_id, bid) and self.func.instConst(a_id).op == .bit_and) {
                        break :blk .{ .and_id = a_id, .cmp_c_id = b_id, .cmp_val = cv };
                    }
                }
                if (self.constMasked(a_id, ty)) |cv| {
                    if (self.isSingleInBlock(b_id, bid) and self.func.instConst(b_id).op == .bit_and) {
                        break :blk .{ .and_id = b_id, .cmp_c_id = a_id, .cmp_val = cv };
                    }
                }
                break :blk null;
            };
            if (pair) |p| {
                const ai = self.func.instConst(p.and_id);
                const x_id = ai.data.bin.a;
                const y_id = ai.data.bin.b;
                const mask_pair: ?struct { val_id: InstId, mask_id: InstId, mask: u64 } = blk: {
                    if (self.constMasked(y_id, ty)) |m| {
                        if (@popCount(m) == 1) break :blk .{ .val_id = x_id, .mask_id = y_id, .mask = m };
                    }
                    if (self.constMasked(x_id, ty)) |m| {
                        if (@popCount(m) == 1) break :blk .{ .val_id = y_id, .mask_id = x_id, .mask = m };
                    }
                    break :blk null;
                };
                if (mask_pair) |mp| {
                    if (p.cmp_val == 0 or p.cmp_val == mp.mask) {
                        const bit: u6 = @intCast(@ctz(mp.mask));
                        const branch_if_set = (p.cmp_val == 0 and cond == .ne) or (p.cmp_val == mp.mask and cond == .eq);
                        self.fused_inst[cid.index()] = true;
                        self.fused_inst[p.and_id.index()] = true;
                        self.folded_uses[p.cmp_c_id.index()] += 1;
                        self.folded_uses[mp.mask_id.index()] += 1;
                        return .{ .br_tbz = .{ .val = mp.val_id, .bit = bit, .branch_if_set = branch_if_set } };
                    }
                }
            }
        }

        // 2. Signed sign-bit test (`x < 0`, `x >= 0`, `x <= -1`, `x > -1`) for `i8`/`i16`/`i32`/`i64`.
        if (ty != .i1) {
            const width = self.bitWidth(ty);
            const sign_bit: u6 = @intCast(width - 1);
            const all_ones = eval.maskBits(std.math.maxInt(u64), width);
            if (self.constMasked(b_id, ty)) |bv| {
                if (bv == 0 and (cond == .slt or cond == .sge)) {
                    self.fused_inst[cid.index()] = true;
                    self.folded_uses[b_id.index()] += 1;
                    return .{ .br_tbz = .{ .val = a_id, .bit = sign_bit, .branch_if_set = (cond == .slt) } };
                }
                if (bv == all_ones and (cond == .sle or cond == .sgt)) {
                    self.fused_inst[cid.index()] = true;
                    self.folded_uses[b_id.index()] += 1;
                    return .{ .br_tbz = .{ .val = a_id, .bit = sign_bit, .branch_if_set = (cond == .sle) } };
                }
            } else if (self.constMasked(a_id, ty)) |av| {
                const sc = cond.swap();
                if (av == 0 and (sc == .slt or sc == .sge)) {
                    self.fused_inst[cid.index()] = true;
                    self.folded_uses[a_id.index()] += 1;
                    return .{ .br_tbz = .{ .val = b_id, .bit = sign_bit, .branch_if_set = (sc == .slt) } };
                }
                if (av == all_ones and (sc == .sle or sc == .sgt)) {
                    self.fused_inst[cid.index()] = true;
                    self.folded_uses[a_id.index()] += 1;
                    return .{ .br_tbz = .{ .val = b_id, .bit = sign_bit, .branch_if_set = (sc == .sle) } };
                }
            }
        }
        return null;
    }

    /// Matches GP `select` operands `(t, f)` into `CSETM`, `CSNEG` (`abs`), `CSINC`,
    /// `CSINV`, or zero-folded `CSEL`. Returns `null` if plain `CSEL` should be used.
    fn tryMatchSelectOps(
        self: *FusionPlanner,
        bid: BlockId,
        ty: ScalarType,
        t_id: InstId,
        f_id: InstId,
        base_cond: ICmpCond,
    ) ?struct { csel_op: CselOp, rn: InstId, rm: InstId, cond: ICmpCond, t_zero: bool, f_zero: bool } {
        if (scalarRegClass(ty) != .gp or ty == .i1) return null;
        const all_ones = eval.maskBits(std.math.maxInt(u64), ty.bitSize(self.func.target));
        const tc = self.constMasked(t_id, ty);
        const fc = self.constMasked(f_id, ty);

        // 1. `CSETM`: `select(c, -1, 0)` / `select(c, 0, -1)` -> `CSINV Rd, ZR, ZR, invert(cc)`.
        if (tc == all_ones and fc == @as(?u64, 0)) {
            self.folded_uses[t_id.index()] += 1;
            self.folded_uses[f_id.index()] += 1;
            return .{ .csel_op = .csinv, .rn = .none, .rm = .none, .cond = base_cond.invert(), .t_zero = true, .f_zero = true };
        }
        if (tc == @as(?u64, 0) and fc == all_ones) {
            self.folded_uses[t_id.index()] += 1;
            self.folded_uses[f_id.index()] += 1;
            return .{ .csel_op = .csinv, .rn = .none, .rm = .none, .cond = base_cond, .t_zero = true, .f_zero = true };
        }

        // 2. `CSNEG`: `select(c, x, neg(y))` / `select(c, neg(y), x)` (covers `abs(x)`!).
        if (self.isSingleInBlock(f_id, bid) and self.func.instConst(f_id).op == .neg) {
            const y = self.func.instConst(f_id).data.un.a;
            self.fused_inst[f_id.index()] = true;
            return .{ .csel_op = .csneg, .rn = t_id, .rm = y, .cond = base_cond, .t_zero = false, .f_zero = false };
        }
        if (self.isSingleInBlock(t_id, bid) and self.func.instConst(t_id).op == .neg) {
            const y = self.func.instConst(t_id).data.un.a;
            self.fused_inst[t_id.index()] = true;
            return .{ .csel_op = .csneg, .rn = f_id, .rm = y, .cond = base_cond.invert(), .t_zero = false, .f_zero = false };
        }

        // 3. `CSINC`: `select(c, x, add(y, 1))` / `select(c, add(y, 1), x)`.
        if (self.isSingleInBlock(f_id, bid) and self.func.instConst(f_id).op == .add) {
            const fi = self.func.instConst(f_id);
            if (self.constMasked(fi.data.bin.b, ty) == @as(?u64, 1)) {
                self.fused_inst[f_id.index()] = true;
                self.folded_uses[fi.data.bin.b.index()] += 1;
                return .{ .csel_op = .csinc, .rn = t_id, .rm = fi.data.bin.a, .cond = base_cond, .t_zero = false, .f_zero = false };
            }
            if (self.constMasked(fi.data.bin.a, ty) == @as(?u64, 1)) {
                self.fused_inst[f_id.index()] = true;
                self.folded_uses[fi.data.bin.a.index()] += 1;
                return .{ .csel_op = .csinc, .rn = t_id, .rm = fi.data.bin.b, .cond = base_cond, .t_zero = false, .f_zero = false };
            }
        }
        if (self.isSingleInBlock(t_id, bid) and self.func.instConst(t_id).op == .add) {
            const ti = self.func.instConst(t_id);
            if (self.constMasked(ti.data.bin.b, ty) == @as(?u64, 1)) {
                self.fused_inst[t_id.index()] = true;
                self.folded_uses[ti.data.bin.b.index()] += 1;
                return .{ .csel_op = .csinc, .rn = f_id, .rm = ti.data.bin.a, .cond = base_cond.invert(), .t_zero = false, .f_zero = false };
            }
            if (self.constMasked(ti.data.bin.a, ty) == @as(?u64, 1)) {
                self.fused_inst[t_id.index()] = true;
                self.folded_uses[ti.data.bin.a.index()] += 1;
                return .{ .csel_op = .csinc, .rn = f_id, .rm = ti.data.bin.b, .cond = base_cond.invert(), .t_zero = false, .f_zero = false };
            }
        }

        // 4. `CSINV`: `select(c, x, bit_not(y))` / `select(c, bit_not(y), x)`.
        if (self.isSingleInBlock(f_id, bid) and self.func.instConst(f_id).op == .bit_not) {
            const y = self.func.instConst(f_id).data.un.a;
            self.fused_inst[f_id.index()] = true;
            return .{ .csel_op = .csinv, .rn = t_id, .rm = y, .cond = base_cond, .t_zero = false, .f_zero = false };
        }
        if (self.isSingleInBlock(t_id, bid) and self.func.instConst(t_id).op == .bit_not) {
            const y = self.func.instConst(t_id).data.un.a;
            self.fused_inst[t_id.index()] = true;
            return .{ .csel_op = .csinv, .rn = f_id, .rm = y, .cond = base_cond.invert(), .t_zero = false, .f_zero = false };
        }

        // 5. Constant `1` / `-1` / `0` folding via `XZR`/`WZR`.
        if (fc == @as(?u64, 1)) {
            self.folded_uses[f_id.index()] += 1;
            return .{ .csel_op = .csinc, .rn = t_id, .rm = .none, .cond = base_cond, .t_zero = false, .f_zero = true };
        }
        if (tc == @as(?u64, 1)) {
            self.folded_uses[t_id.index()] += 1;
            return .{ .csel_op = .csinc, .rn = f_id, .rm = .none, .cond = base_cond.invert(), .t_zero = false, .f_zero = true };
        }
        if (fc == all_ones) {
            self.folded_uses[f_id.index()] += 1;
            return .{ .csel_op = .csinv, .rn = t_id, .rm = .none, .cond = base_cond, .t_zero = false, .f_zero = true };
        }
        if (tc == all_ones) {
            self.folded_uses[t_id.index()] += 1;
            return .{ .csel_op = .csinv, .rn = f_id, .rm = .none, .cond = base_cond.invert(), .t_zero = false, .f_zero = true };
        }
        if (fc == @as(?u64, 0)) {
            self.folded_uses[f_id.index()] += 1;
            return .{ .csel_op = .csel, .rn = t_id, .rm = .none, .cond = base_cond, .t_zero = false, .f_zero = true };
        }
        if (tc == @as(?u64, 0)) {
            self.folded_uses[t_id.index()] += 1;
            return .{ .csel_op = .csel, .rn = f_id, .rm = .none, .cond = base_cond.invert(), .t_zero = false, .f_zero = true };
        }
        return null;
    }

    fn tryMatchBfi(self: *FusionPlanner, bid: BlockId, ty: ScalarType, lhs: InstId, rhs: InstId) ?MatchPlan {
        const w_bits = self.bitWidth(ty);
        const all_ones = eval.maskBits(std.math.maxInt(u64), w_bits);
        // `lhs` must be single-use `bit_and(dst_in, keep_mask)`.
        if (!self.isSingleInBlock(lhs, bid)) return null;
        const and_dst = self.func.instConst(lhs);
        if (and_dst.op != .bit_and) return null;

        const dst_pair: struct { dst_in: InstId, mask_id: InstId, keep_mask: u64 } = blk: {
            if (self.constMasked(and_dst.data.bin.b, ty)) |km| {
                break :blk .{ .dst_in = and_dst.data.bin.a, .mask_id = and_dst.data.bin.b, .keep_mask = km };
            }
            if (self.constMasked(and_dst.data.bin.a, ty)) |km| {
                break :blk .{ .dst_in = and_dst.data.bin.b, .mask_id = and_dst.data.bin.a, .keep_mask = km };
            }
            return null;
        };

        const ins_mask = eval.maskBits(~dst_pair.keep_mask, w_bits);
        if (ins_mask == 0 or ins_mask == all_ones) return null;
        const lsb: u6 = @intCast(@ctz(ins_mask));
        const width: u7 = @intCast(@popCount(ins_mask));
        if (width == 0 or width >= w_bits or @as(u7, lsb) + width > w_bits) return null;
        const low_mask: u64 = (@as(u64, 1) << @intCast(width)) - 1;
        if (ins_mask != (low_mask << lsb)) return null;

        // Now match `rhs` as inserted field matching `ins_mask` at `lsb`.
        if (!self.isSingleInBlock(rhs, bid)) return null;
        const ri = self.func.instConst(rhs);

        const immr: u6 = if (lsb == 0) 0 else @intCast(w_bits - lsb);
        const imms: u6 = @intCast(width - 1);

        // Case 1 (`lsb == 0`): `bit_and(src, ins_mask)`.
        if (lsb == 0 and ri.op == .bit_and) {
            if (self.constMasked(ri.data.bin.b, ty) == ins_mask) {
                self.fused_inst[lhs.index()] = true;
                self.fused_inst[rhs.index()] = true;
                self.folded_uses[dst_pair.mask_id.index()] += 1;
                self.folded_uses[ri.data.bin.b.index()] += 1;
                return .{ .bfi = .{ .dst_in = dst_pair.dst_in, .src = ri.data.bin.a, .immr = immr, .imms = imms } };
            }
            if (self.constMasked(ri.data.bin.a, ty) == ins_mask) {
                self.fused_inst[lhs.index()] = true;
                self.fused_inst[rhs.index()] = true;
                self.folded_uses[dst_pair.mask_id.index()] += 1;
                self.folded_uses[ri.data.bin.a.index()] += 1;
                return .{ .bfi = .{ .dst_in = dst_pair.dst_in, .src = ri.data.bin.b, .immr = immr, .imms = imms } };
            }
        }

        // Case 2 (`lsb > 0`): `bit_and(shl(src, lsb), ins_mask)`.
        if (lsb > 0 and ri.op == .bit_and) {
            const shl_pair: ?struct { shl_id: InstId, ins_m_id: InstId } = blk: {
                if (self.constMasked(ri.data.bin.b, ty) == ins_mask) break :blk .{ .shl_id = ri.data.bin.a, .ins_m_id = ri.data.bin.b };
                if (self.constMasked(ri.data.bin.a, ty) == ins_mask) break :blk .{ .shl_id = ri.data.bin.b, .ins_m_id = ri.data.bin.a };
                break :blk null;
            };
            if (shl_pair) |sp| {
                if (self.isSingleInBlock(sp.shl_id, bid) and self.func.instConst(sp.shl_id).op == .shl) {
                    const si = self.func.instConst(sp.shl_id);
                    if (self.constShiftAmt(si.data.bin.b, ty) == lsb) {
                        self.fused_inst[lhs.index()] = true;
                        self.fused_inst[rhs.index()] = true;
                        self.fused_inst[sp.shl_id.index()] = true;
                        self.folded_uses[dst_pair.mask_id.index()] += 1;
                        self.folded_uses[sp.ins_m_id.index()] += 1;
                        self.folded_uses[si.data.bin.b.index()] += 1;
                        return .{ .bfi = .{ .dst_in = dst_pair.dst_in, .src = si.data.bin.a, .immr = immr, .imms = imms } };
                    }
                }
            }
        }

        // Case 3 (`lsb > 0`): `shl(bit_and(src, low_mask), lsb)` or (top-field) `shl(src, lsb)`.
        if (lsb > 0 and ri.op == .shl and self.constShiftAmt(ri.data.bin.b, ty) == lsb) {
            const shl_src = ri.data.bin.a;
            if (self.isSingleInBlock(shl_src, bid) and self.func.instConst(shl_src).op == .bit_and) {
                const inner = self.func.instConst(shl_src);
                if (self.constMasked(inner.data.bin.b, ty) == low_mask) {
                    self.fused_inst[lhs.index()] = true;
                    self.fused_inst[rhs.index()] = true;
                    self.fused_inst[shl_src.index()] = true;
                    self.folded_uses[dst_pair.mask_id.index()] += 1;
                    self.folded_uses[ri.data.bin.b.index()] += 1;
                    self.folded_uses[inner.data.bin.b.index()] += 1;
                    return .{ .bfi = .{ .dst_in = dst_pair.dst_in, .src = inner.data.bin.a, .immr = immr, .imms = imms } };
                }
                if (self.constMasked(inner.data.bin.a, ty) == low_mask) {
                    self.fused_inst[lhs.index()] = true;
                    self.fused_inst[rhs.index()] = true;
                    self.fused_inst[shl_src.index()] = true;
                    self.folded_uses[dst_pair.mask_id.index()] += 1;
                    self.folded_uses[ri.data.bin.b.index()] += 1;
                    self.folded_uses[inner.data.bin.a.index()] += 1;
                    return .{ .bfi = .{ .dst_in = dst_pair.dst_in, .src = inner.data.bin.b, .immr = immr, .imms = imms } };
                }
            }
            if (@as(u7, lsb) + width == w_bits) {
                self.fused_inst[lhs.index()] = true;
                self.fused_inst[rhs.index()] = true;
                self.folded_uses[dst_pair.mask_id.index()] += 1;
                self.folded_uses[ri.data.bin.b.index()] += 1;
                return .{ .bfi = .{ .dst_in = dst_pair.dst_in, .src = shl_src, .immr = immr, .imms = imms } };
            }
        }
        return null;
    }

    /// Matches the 2-limb 128-bit add carry idiom emitted by `lower_air/arith.zig`:
    /// `lo = add(a_lo, b_lo); c1 = icmp ult lo, a_lo; c = zext(c1); hi0 = add(a_hi, b_hi); hi = add(hi0, c)`.
    fn tryMatchAdd128(self: *FusionPlanner, bid: BlockId, blk: *const ir.Block, pos: usize, inst: *const ir.Inst) ?MatchPlan {
        if (inst.ty != .i64) return null;
        for ([_][2]InstId{
            .{ inst.data.bin.a, inst.data.bin.b },
            .{ inst.data.bin.b, inst.data.bin.a },
        }) |pair| {
            const hi_part_id = pair[0];
            const carry_id = pair[1];
            if (!self.isSingleInBlock(carry_id, bid)) continue;
            const carry = self.func.instConst(carry_id);
            if (carry.op != .zext or carry.ty != .i64) continue;
            const c1_id = carry.data.un.a;
            if (!self.isSingleInBlock(c1_id, bid)) continue;
            const c1 = self.func.instConst(c1_id);
            if (c1.op != .icmp) continue;
            const c1_a = c1.data.icmp.a;
            const c1_b = c1.data.icmp.b;
            if (self.func.instConst(c1_a).ty != .i64) continue;

            // Identify `lo = add(a_lo, b_lo)` from `ult(lo, a_lo)` / `ugt(a_lo, lo)`.
            const lo_id: InstId = switch (c1.data.icmp.cond) {
                .ult => c1_a,
                .ugt => c1_b,
                else => continue,
            };
            const other_limb: InstId = switch (c1.data.icmp.cond) {
                .ult => c1_b,
                .ugt => c1_a,
                else => unreachable,
            };
            if (self.fused_inst[lo_id.index()]) continue;
            const lo_inst = self.func.instConst(lo_id);
            if (lo_inst.block != bid or lo_inst.op != .add or lo_inst.ty != .i64) continue;
            if (lo_inst.data.bin.a != other_limb and lo_inst.data.bin.b != other_limb) continue;

            // Check whether `hi_part_id` is `hi0 = add(a_hi, b_hi)` or single `a_hi` (b_hi == 0).
            var a_hi: InstId = hi_part_id;
            var b_hi: InstId = .none;
            var fuse_hi0: InstId = .none;
            if (self.isSingleInBlock(hi_part_id, bid) and
                self.func.instConst(hi_part_id).op == .add and
                self.func.instConst(hi_part_id).ty == .i64 and
                hi_part_id != lo_id)
            {
                const hi0 = self.func.instConst(hi_part_id);
                a_hi = hi0.data.bin.a;
                b_hi = hi0.data.bin.b;
                fuse_hi0 = hi_part_id;
            }
            // Ensure `lo` is never used strictly between `lo_id` and `pos` (except by `c1_id`),
            // and neither `a_hi` nor `b_hi` is `lo_id` itself.
            if (a_hi == lo_id or b_hi == lo_id) continue;
            if (self.hasUseOfBetween(blk, lo_id, pos, c1_id, fuse_hi0)) continue;

            self.fused_inst[lo_id.index()] = true;
            self.fused_inst[c1_id.index()] = true;
            self.fused_inst[carry_id.index()] = true;
            if (fuse_hi0 != .none) self.fused_inst[fuse_hi0.index()] = true;
            return .{ .add_sub_128 = .{
                .is_sub = false,
                .lo_id = lo_id,
                .a_lo = lo_inst.data.bin.a,
                .b_lo = lo_inst.data.bin.b,
                .a_hi = a_hi,
                .b_hi = b_hi,
            } };
        }
        return null;
    }

    /// Matches the 2-limb 128-bit sub borrow idiom emitted by `lower_air/arith.zig`:
    /// `b1 = icmp ult a_lo, b_lo; b = zext(b1); lo = sub(a_lo, b_lo); hi0 = sub(a_hi, b_hi); hi = sub(hi0, b)`.
    fn tryMatchSub128(self: *FusionPlanner, bid: BlockId, blk: *const ir.Block, pos: usize, inst: *const ir.Inst) ?MatchPlan {
        if (inst.ty != .i64) return null;
        const hi_part_id = inst.data.bin.a;
        const borrow_id = inst.data.bin.b;
        if (!self.isSingleInBlock(borrow_id, bid)) return null;
        const borrow = self.func.instConst(borrow_id);
        if (borrow.op != .zext or borrow.ty != .i64) return null;
        const b1_id = borrow.data.un.a;
        if (!self.isSingleInBlock(b1_id, bid)) return null;
        const b1 = self.func.instConst(b1_id);
        if (b1.op != .icmp) return null;
        if (self.func.instConst(b1.data.icmp.a).ty != .i64) return null;

        const a_lo: InstId, const b_lo: InstId = switch (b1.data.icmp.cond) {
            .ult => .{ b1.data.icmp.a, b1.data.icmp.b },
            .ugt => .{ b1.data.icmp.b, b1.data.icmp.a },
            else => return null,
        };

        // Locate matching `lo = sub i64 a_lo, b_lo` in this block preceding `pos`.
        var lo_id: InstId = .none;
        const search_start = if (pos > 24) pos - 24 else 0;
        var si = pos;
        while (si > search_start) {
            si -= 1;
            const cand_id = blk.insts.items[si];
            if (self.fused_inst[cand_id.index()]) continue;
            const cand = self.func.instConst(cand_id);
            if (cand.op == .sub and cand.ty == .i64 and
                cand.data.bin.a == a_lo and cand.data.bin.b == b_lo)
            {
                lo_id = cand_id;
                break;
            }
        }
        if (lo_id == .none) return null;

        var a_hi: InstId = hi_part_id;
        var b_hi: InstId = .none;
        var fuse_hi0: InstId = .none;
        if (self.isSingleInBlock(hi_part_id, bid) and
            self.func.instConst(hi_part_id).op == .sub and
            self.func.instConst(hi_part_id).ty == .i64 and
            hi_part_id != lo_id)
        {
            const hi0 = self.func.instConst(hi_part_id);
            a_hi = hi0.data.bin.a;
            b_hi = hi0.data.bin.b;
            fuse_hi0 = hi_part_id;
        }
        if (a_hi == lo_id or b_hi == lo_id) return null;
        if (self.hasUseOfBetween(blk, lo_id, pos, b1_id, fuse_hi0)) return null;

        self.fused_inst[lo_id.index()] = true;
        self.fused_inst[b1_id.index()] = true;
        self.fused_inst[borrow_id.index()] = true;
        if (fuse_hi0 != .none) self.fused_inst[fuse_hi0.index()] = true;
        return .{ .add_sub_128 = .{
            .is_sub = true,
            .lo_id = lo_id,
            .a_lo = a_lo,
            .b_lo = b_lo,
            .a_hi = a_hi,
            .b_hi = b_hi,
        } };
    }

    /// Returns the uniform constant integer value of a `.vzero` or `.vsplat(.iconst)` vector
    /// at element width `elem`, or `null` if not a constant splat.
    fn constVecSplat(self: *const FusionPlanner, id: InstId, elem: ir.VecElem) ?u64 {
        const inst = self.func.instConst(id);
        if (inst.op == .vzero) return 0;
        if (inst.op == .vsplat and inst.data.vsplat.elem == elem) {
            return self.constMasked(inst.data.vsplat.a, elem.scalarType());
        }
        return null;
    }

    /// Returns true iff `id` is a `v128` vector of all 1-bits (`vsplat(-1)` of any integer elem).
    fn isVecAllOnes(self: *const FusionPlanner, id: InstId) bool {
        const inst = self.func.instConst(id);
        if (inst.op != .vsplat) return false;
        const elem = inst.data.vsplat.elem;
        if (elem == .f32 or elem == .f64) return false;
        const all_ones = eval.maskBits(std.math.maxInt(u64), elem.bitWidth());
        return self.constMasked(inst.data.vsplat.a, elem.scalarType()) == all_ones;
    }

    /// Attempts to match ARMv8.9 `FEAT_CSSC` scalar GP `ABS` or `SMAX`/`SMIN`/`UMAX`/`UMIN`
    /// (both register and signed/unsigned 8-bit immediate forms) on a `.select` fed by a
    /// single-use in-block `.icmp`.
    fn tryMatchCsscSelect(
        self: *FusionPlanner,
        bid: BlockId,
        ty: ScalarType,
        cid: InstId,
        t_id: InstId,
        f_id: InstId,
    ) ?MatchPlan {
        if (!self.opts.has_cssc or !isWordOrDword(ty)) return null;
        if (!self.isSingleInBlock(cid, bid)) return null;
        const cinst = self.func.instConst(cid);
        if (cinst.op != .icmp) return null;
        const ca = cinst.data.icmp.a;
        const cb = cinst.data.icmp.b;
        const cond = cinst.data.icmp.cond;
        const cmp_ty = self.func.instConst(ca).ty;
        if (cmp_ty != ty) return null;

        // 1. `ABS Wd/Xd, Wn/Xn` on `.i32`/`.i64`: `select(x < 0 / <= 0, -x, x)` or `select(x >= 0 / > 0, x, -x)`.
        // Recognizes both unary `.neg(x)` and lowered `sub(0, x)` (from `-%x`).
        if (ty == .i32 or ty == .i64) {
            const zpair: ?struct { x: InstId, zero: InstId, c: ICmpCond } = blk: {
                if (self.constMasked(cb, ty) == @as(?u64, 0)) break :blk .{ .x = ca, .zero = cb, .c = cond };
                if (self.constMasked(ca, ty) == @as(?u64, 0)) break :blk .{ .x = cb, .zero = ca, .c = cond.swap() };
                break :blk null;
            };
            if (zpair) |zp| {
                const neg_arm: ?InstId = if ((zp.c == .slt or zp.c == .sle) and f_id == zp.x)
                    t_id
                else if ((zp.c == .sge or zp.c == .sgt) and t_id == zp.x)
                    f_id
                else
                    null;
                if (neg_arm) |nid| {
                    if (self.isSingleInBlock(nid, bid)) {
                        const ninst = self.func.instConst(nid);
                        if (ninst.op == .neg and ninst.data.un.a == zp.x) {
                            self.fused_inst[cid.index()] = true;
                            self.fused_inst[nid.index()] = true;
                            self.folded_uses[zp.zero.index()] += 1;
                            return .{ .cssc_abs = .{ .src = zp.x } };
                        }
                        if (ninst.op == .sub and ninst.data.bin.b == zp.x and
                            self.constMasked(ninst.data.bin.a, ty) == @as(?u64, 0))
                        {
                            self.fused_inst[cid.index()] = true;
                            self.fused_inst[nid.index()] = true;
                            self.folded_uses[zp.zero.index()] += 1;
                            self.folded_uses[ninst.data.bin.a.index()] += 1;
                            return .{ .cssc_abs = .{ .src = zp.x } };
                        }
                    }
                }
            }
        }

        // 2. `SMAX`/`SMIN`/`UMAX`/`UMIN`: `select(icmp(ca, cb), ca/cb, cb/ca)`.
        const mm_op: CsscMinMaxOp = if (t_id == ca and f_id == cb) switch (cond) {
            .slt, .sle => .smin,
            .sgt, .sge => .smax,
            .ult, .ule => .umin,
            .ugt, .uge => .umax,
            .eq, .ne => return null,
        } else if (t_id == cb and f_id == ca) switch (cond) {
            .slt, .sle => .smax,
            .sgt, .sge => .smin,
            .ult, .ule => .umax,
            .ugt, .uge => .umin,
            .eq, .ne => return null,
        } else return null;

        // Check if either operand is an 8-bit immediate (`i8` for signed, `u8` for unsigned).
        // Because `c` is read by BOTH `icmp` and `select`, folding it eliminates 2 uses!
        const is_signed = (mm_op == .smax or mm_op == .smin);
        for ([_][2]InstId{ .{ ca, cb }, .{ cb, ca } }) |pair| {
            const x_id = pair[0];
            const c_id = pair[1];
            if (self.constMasked(c_id, ty)) |cv| {
                const imm_opt: ?u8 = if (is_signed) blk_s: {
                    const s: i64 = if (ty == .i32)
                        @as(i32, @bitCast(@as(u32, @truncate(cv))))
                    else
                        @bitCast(cv);
                    if (s >= -128 and s <= 127) break :blk_s @bitCast(@as(i8, @intCast(s)));
                    break :blk_s null;
                } else blk_u: {
                    if (cv <= 255) break :blk_u @intCast(cv);
                    break :blk_u null;
                };
                if (imm_opt) |imm8| {
                    self.fused_inst[cid.index()] = true;
                    self.folded_uses[c_id.index()] += 2;
                    return .{ .cssc_minmax = .{
                        .op = mm_op,
                        .lhs = x_id,
                        .is_imm = true,
                        .imm8 = imm8,
                    } };
                }
            }
        }

        self.fused_inst[cid.index()] = true;
        return .{ .cssc_minmax = .{
            .op = mm_op,
            .lhs = ca,
            .rhs = cb,
        } };
    }

    const SatNarrowMatch = struct {
        val: InstId,
        mode: NarrowMode,
        fuse_ids: [3]InstId = .{ .none, .none, .none },
        num_fuse: u8 = 0,

        fn commit(self: SatNarrowMatch, fused: []bool) void {
            for (self.fuse_ids[0..self.num_fuse]) |fid| {
                if (fid != .none) fused[fid.index()] = true;
            }
        }
    };

    /// Pure peek matcher for clamped `vstore_trunc` values (`smax(smin(x, 255/65535), 0)`,
    /// `umin(x, 255/65535)`, `smax(smin(x, 127/32767), -128/-32768)`, or nested-if
    /// `vselect(vcmp, lo, smin(x, hi))` / `vselect(vcmp, hi, smax(x, lo))`) into native NEON
    /// saturating narrowing ops (`SQXTUN`, `UQXTN`, `SQXTN`). Does NOT mutate `fused_inst`
    /// until the caller invokes `.commit(self.fused_inst)`.
    fn peekSaturatingVStoreTrunc(self: *const FusionPlanner, bid: BlockId, inst: *const ir.Inst) ?SatNarrowMatch {
        const vt = inst.data.vstore_trunc;
        const val_id = vt.val;
        if (!self.isSingleInBlock(val_id, bid)) return null;
        const outer = self.func.instConst(val_id);

        const umax_target: u64, const smax_target: u64, const smin_target: u64 = switch (vt.dst_elem) {
            .i8 => switch (vt.src_elem) {
                .i16 => .{ 255, 127, 0xff80 },
                .i32 => .{ 255, 127, 0xffff_ff80 },
                else => return null,
            },
            .i16 => if (vt.src_elem == .i32) .{ 65535, 32767, 0xffff_8000 } else return null,
            else => return null,
        };

        // 0. Nested-if clamp lowered by `vec_loop` as `vselect(vcmp(x < lo), lo, smin(x, hi))`
        //    (e.g. `if (sum < 0) 0 else if (sum > 255) 255 else sum`) or the symmetric
        //    `vselect(vcmp(x > hi), hi, smax(x, lo))`.
        if (outer.op == .vselect and outer.data.vselect.elem == vt.src_elem) {
            const vcmp_id = outer.data.vselect.mask;
            const t_id = outer.data.vselect.t;
            const f_id = outer.data.vselect.f;
            if (!self.isSingleInBlock(vcmp_id, bid)) return null;
            const vcmp = self.func.instConst(vcmp_id);
            if (vcmp.op != .vcmp or vcmp.data.vcmp.is_float or vcmp.data.vcmp.elem != vt.src_elem) return null;
            const raw_cond: ICmpCond = @enumFromInt(vcmp.data.vcmp.cond);

            // Identify which arm is the constant splat bound and which arm is the inner `smin`/`smax`.
            const arm: struct { const_on_true: bool, bound_c: u64, inner_id: InstId } = blk: {
                if (self.constVecSplat(t_id, vt.src_elem)) |cv| {
                    break :blk .{ .const_on_true = true, .bound_c = cv, .inner_id = f_id };
                }
                if (self.constVecSplat(f_id, vt.src_elem)) |cv| {
                    break :blk .{ .const_on_true = false, .bound_c = cv, .inner_id = t_id };
                }
                return null;
            };
            if (!self.isSingleInBlock(arm.inner_id, bid)) return null;
            const inner = self.func.instConst(arm.inner_id);
            if (inner.op != .vbin or inner.data.vbin.elem != vt.src_elem) return null;
            const inner_is_smin = (inner.data.vbin.op == .smin);
            if (!inner_is_smin and inner.data.vbin.op != .smax) return null;

            const inner_pair: struct { x: InstId, inner_c: u64 } = blk: {
                if (self.constVecSplat(inner.data.vbin.b, vt.src_elem)) |cv| {
                    break :blk .{ .x = inner.data.vbin.a, .inner_c = cv };
                }
                if (self.constVecSplat(inner.data.vbin.a, vt.src_elem)) |cv| {
                    break :blk .{ .x = inner.data.vbin.b, .inner_c = cv };
                }
                return null;
            };

            const lo_c = if (inner_is_smin) arm.bound_c else inner_pair.inner_c;
            const hi_c = if (inner_is_smin) inner_pair.inner_c else arm.bound_c;
            const mode: NarrowMode = if (lo_c == 0 and hi_c == umax_target)
                .sqxtun
            else if (lo_c == smin_target and hi_c == smax_target)
                .sqxtn
            else
                return null;

            // Normalize `vcmp` to `(x, bound_c)` so we can verify exact clamp polarity.
            // Because `lo_c <= hi_c`, `<` and `<=` (resp. `>` and `>=`) agree at the boundary.
            const norm_cond: ICmpCond = blk: {
                if (vcmp.data.vcmp.a == inner_pair.x and
                    self.constVecSplat(vcmp.data.vcmp.b, vt.src_elem) == arm.bound_c)
                {
                    break :blk raw_cond;
                }
                if (vcmp.data.vcmp.b == inner_pair.x and
                    self.constVecSplat(vcmp.data.vcmp.a, vt.src_elem) == arm.bound_c)
                {
                    break :blk raw_cond.swap();
                }
                return null;
            };
            const selects_bound_when_out_of_range = if (inner_is_smin)
                // Need `bound_c` (= lo) when `x < lo`, `smin(x, hi)` when `x > lo`.
                if (arm.const_on_true)
                    (norm_cond == .slt or norm_cond == .sle)
                else
                    (norm_cond == .sge or norm_cond == .sgt)
            else
                // Need `bound_c` (= hi) when `x > hi`, `smax(x, lo)` when `x < hi`.
                if (arm.const_on_true)
                    (norm_cond == .sgt or norm_cond == .sge)
                else
                    (norm_cond == .sle or norm_cond == .slt);
            if (!selects_bound_when_out_of_range) return null;

            return .{
                .val = inner_pair.x,
                .mode = mode,
                .fuse_ids = .{ val_id, vcmp_id, arm.inner_id },
                .num_fuse = 3,
            };
        }

        if (outer.op != .vbin or outer.data.vbin.elem != vt.src_elem) return null;

        // 1. Unsigned saturation from unsigned input: `umin(x, umax)` -> `UQXTN`.
        if (outer.data.vbin.op == .umin) {
            if (self.constVecSplat(outer.data.vbin.b, vt.src_elem) == umax_target) {
                return .{ .val = outer.data.vbin.a, .mode = .uqxtn, .fuse_ids = .{ val_id, .none, .none }, .num_fuse = 1 };
            }
            if (self.constVecSplat(outer.data.vbin.a, vt.src_elem) == umax_target) {
                return .{ .val = outer.data.vbin.b, .mode = .uqxtn, .fuse_ids = .{ val_id, .none, .none }, .num_fuse = 1 };
            }
        }

        // 2. Two-sided signed clamp: `smax(smin(x, hi), lo)` or `smin(smax(x, lo), hi)`.
        if (outer.data.vbin.op != .smax and outer.data.vbin.op != .smin) return null;
        const outer_is_smax = (outer.data.vbin.op == .smax);
        const outer_pair: struct { inner_id: InstId, outer_c: u64 } = blk: {
            if (self.constVecSplat(outer.data.vbin.b, vt.src_elem)) |cv| {
                break :blk .{ .inner_id = outer.data.vbin.a, .outer_c = cv };
            }
            if (self.constVecSplat(outer.data.vbin.a, vt.src_elem)) |cv| {
                break :blk .{ .inner_id = outer.data.vbin.b, .outer_c = cv };
            }
            return null;
        };
        if (!self.isSingleInBlock(outer_pair.inner_id, bid)) return null;
        const inner = self.func.instConst(outer_pair.inner_id);
        if (inner.op != .vbin or inner.data.vbin.elem != vt.src_elem) return null;
        if (outer_is_smax and inner.data.vbin.op != .smin) return null;
        if (!outer_is_smax and inner.data.vbin.op != .smax) return null;

        const inner_pair: struct { x: InstId, inner_c: u64 } = blk: {
            if (self.constVecSplat(inner.data.vbin.b, vt.src_elem)) |cv| {
                break :blk .{ .x = inner.data.vbin.a, .inner_c = cv };
            }
            if (self.constVecSplat(inner.data.vbin.a, vt.src_elem)) |cv| {
                break :blk .{ .x = inner.data.vbin.b, .inner_c = cv };
            }
            return null;
        };
        const lo_c = if (outer_is_smax) outer_pair.outer_c else inner_pair.inner_c;
        const hi_c = if (outer_is_smax) inner_pair.inner_c else outer_pair.outer_c;
        if (lo_c == 0 and hi_c == umax_target) {
            return .{ .val = inner_pair.x, .mode = .sqxtun, .fuse_ids = .{ val_id, outer_pair.inner_id, .none }, .num_fuse = 2 };
        }
        if (lo_c == smin_target and hi_c == smax_target) {
            return .{ .val = inner_pair.x, .mode = .sqxtn, .fuse_ids = .{ val_id, outer_pair.inner_id, .none }, .num_fuse = 2 };
        }
        return null;
    }

    const VecRot64Match = struct {
        x: InstId,
        r: u6,
        sh_lo: InstId,
        sh_hi: InstId,
    };

    /// Peeks a 64-bit lane rotate-right `ror64(x, r)` expressed as
    /// `vbin(.bit_or/.bit_xor, vshift_imm(.shr_u, .i64, r, x), vshift_imm(.shl, .i64, 64 - r, x))`.
    fn peekVecRot64(self: *const FusionPlanner, bid: BlockId, vb_inst: *const ir.Inst) ?VecRot64Match {
        if (vb_inst.op != .vbin) return null;
        if (vb_inst.data.vbin.op != .bit_or and vb_inst.data.vbin.op != .bit_xor) return null;
        const a_id = vb_inst.data.vbin.a;
        const b_id = vb_inst.data.vbin.b;
        if (a_id == b_id) return null;
        if (!self.isSingleInBlock(a_id, bid) or !self.isSingleInBlock(b_id, bid)) return null;
        const ai = self.func.instConst(a_id);
        const bi = self.func.instConst(b_id);
        if (ai.op != .vshift_imm or bi.op != .vshift_imm) return null;
        const va = ai.data.vshift_imm;
        const vb = bi.data.vshift_imm;
        if (va.elem != .i64 or vb.elem != .i64 or va.a != vb.a) return null;
        if (va.op == .shr_u and vb.op == .shl and va.amt >= 1 and va.amt <= 63 and @as(u16, va.amt) + vb.amt == 64) {
            return .{ .x = va.a, .r = @intCast(va.amt), .sh_lo = a_id, .sh_hi = b_id };
        }
        if (vb.op == .shr_u and va.op == .shl and vb.amt >= 1 and vb.amt <= 63 and @as(u16, vb.amt) + va.amt == 64) {
            return .{ .x = va.a, .r = @intCast(vb.amt), .sh_lo = b_id, .sh_hi = a_id };
        }
        return null;
    }

    /// Matches ARMv8.2 `FEAT_SHA3` vector idioms (`XAR`, `RAX1`, `BCAX`, `EOR3`) on `vbin`.
    fn tryMatchSha3VBin(self: *FusionPlanner, bid: BlockId, inst: *const ir.Inst) ?MatchPlan {
        if (!self.opts.has_sha3 or inst.ty != .v128) return null;
        const vb = inst.data.vbin;

        // 1. `XAR Vd.2D, Va.2D, Vb.2D, #r`: `ror64(a ^ b, r)`.
        if (vb.op == .bit_or or vb.op == .bit_xor) {
            if (self.peekVecRot64(bid, inst)) |rm| {
                const xi = self.func.instConst(rm.x);
                if (!self.fused_inst[rm.x.index()] and xi.block == bid and self.use_counts[rm.x.index()] == 2 and
                    xi.op == .vbin and xi.data.vbin.op == .bit_xor)
                {
                    self.fused_inst[rm.sh_lo.index()] = true;
                    self.fused_inst[rm.sh_hi.index()] = true;
                    self.fused_inst[rm.x.index()] = true;
                    return .{ .vsha3_xar = .{ .a = xi.data.vbin.a, .b = xi.data.vbin.b, .imm6 = rm.r } };
                }
            }
        }

        if (vb.op != .bit_xor) return null;

        // 2. `RAX1 Vd.2D, Va.2D, Vb.2D`: `a ^ rotl64(b, 1)` (i.e. `ror64(b, 63)`).
        for ([_][2]InstId{ .{ vb.a, vb.b }, .{ vb.b, vb.a } }) |pair| {
            const other = pair[0];
            const rot_id = pair[1];
            if (self.isSingleInBlock(rot_id, bid)) {
                if (self.peekVecRot64(bid, self.func.instConst(rot_id))) |rm| {
                    if (rm.r == 63) {
                        self.fused_inst[rot_id.index()] = true;
                        self.fused_inst[rm.sh_lo.index()] = true;
                        self.fused_inst[rm.sh_hi.index()] = true;
                        return .{ .vsha3_rax1 = .{ .a = other, .b = rm.x } };
                    }
                }
            }
        }

        // 3. `BCAX Vd.16B, Vn.16B, Vm.16B, Va.16B`: `n ^ (m & ~a)` where `~a = xor(a, all_ones)`.
        for ([_][2]InstId{ .{ vb.a, vb.b }, .{ vb.b, vb.a } }) |pair| {
            const n_id = pair[0];
            const and_id = pair[1];
            if (!self.isSingleInBlock(and_id, bid)) continue;
            const ai = self.func.instConst(and_id);
            if (ai.op != .vbin or ai.data.vbin.op != .bit_and) continue;
            for ([_][2]InstId{ .{ ai.data.vbin.a, ai.data.vbin.b }, .{ ai.data.vbin.b, ai.data.vbin.a } }) |ap| {
                const m_id = ap[0];
                const not_id = ap[1];
                if (!self.isSingleInBlock(not_id, bid)) continue;
                const ni = self.func.instConst(not_id);
                if (ni.op != .vbin or ni.data.vbin.op != .bit_xor) continue;
                const a_id: ?InstId = if (self.isVecAllOnes(ni.data.vbin.b))
                    ni.data.vbin.a
                else if (self.isVecAllOnes(ni.data.vbin.a))
                    ni.data.vbin.b
                else
                    null;
                if (a_id) |va_id| {
                    self.fused_inst[and_id.index()] = true;
                    self.fused_inst[not_id.index()] = true;
                    return .{ .vsha3_bcax = .{ .n = n_id, .m = m_id, .a = va_id } };
                }
            }
        }

        // 4. `EOR3 Vd.16B, Va.16B, Vb.16B, Vc.16B`: `(a ^ b) ^ c` or `a ^ (b ^ c)`.
        for ([_][2]InstId{ .{ vb.a, vb.b }, .{ vb.b, vb.a } }) |pair| {
            const inner_id = pair[0];
            const third_id = pair[1];
            if (self.isSingleInBlock(inner_id, bid)) {
                const ii = self.func.instConst(inner_id);
                if (ii.op == .vbin and ii.data.vbin.op == .bit_xor) {
                    self.fused_inst[inner_id.index()] = true;
                    return .{ .vsha3_eor3 = .{ .a = ii.data.vbin.a, .b = ii.data.vbin.b, .c = third_id } };
                }
            }
        }
        return null;
    }

    /// Pre-scans `blk` to mark `.i16` `.load` and `.float_to_f16` producers whose every use
    /// in the function is an in-block FP-domain `.f16_to_f32` or non-atomic `.store.val`.
    /// Keeping these values in FP `H` registers eliminates GP<->FP `FMOV` roundtrips.
    fn markFpHalfProducers(self: *FusionPlanner, blk: *const ir.Block) void {
        const items = blk.insts.items;
        for (items, 0..) |iid, idx| {
            const inst = self.func.instConst(iid);
            const is_half_load = (inst.op == .load and inst.ty == .i16 and !inst.data.load.flags.is_atomic);
            const is_to_f16 = (inst.op == .float_to_f16 and inst.ty == .i16);
            if (!is_half_load and !is_to_f16) continue;
            const total_uses = self.use_counts[iid.index()];
            if (total_uses == 0) continue;

            var matched_uses: u32 = 0;
            var saw_f16_to_f32 = false;
            for (items[idx + 1 ..]) |uid| {
                const u = self.func.instConst(uid);
                if (u.op == .f16_to_f32 and u.data.un.a == iid) {
                    matched_uses += 1;
                    saw_f16_to_f32 = true;
                } else if (u.op == .store and !u.data.store.flags.is_atomic and u.data.store.val == iid and u.data.store.ptr != iid) {
                    matched_uses += 1;
                }
            }
            // For `.load .i16`, only promote to FP `H` if at least one user actually converts it
            // via `.f16_to_f32` (leave plain `u16` load+store copies in GP `ldrh`/`strh`).
            if (matched_uses == total_uses and (is_to_f16 or saw_f16_to_f32)) {
                self.fp_half_inst[iid.index()] = true;
            }
        }
    }

    fn planBlock(self: *FusionPlanner, bid: BlockId) void {
        const blk = self.func.blockConst(bid);
        self.markFpHalfProducers(blk);
        var pos = blk.insts.items.len;
        while (pos > 0) {
            pos -= 1;
            const iid = blk.insts.items[pos];
            if (self.fused_inst[iid.index()]) continue;
            const inst = self.func.instConst(iid);
            if (inst.op == .shl and self.folded_uses[iid.index()] > 0 and self.folded_uses[iid.index()] == self.use_counts[iid.index()]) {
                // Every use of this `shl` folded into indexed addressing `[base, idx, lsl #scale]`;
                // credit its shift-amount constant once so dead `movz` is skipped too.
                self.folded_uses[inst.data.bin.b.index()] += 1;
                continue;
            }

            switch (inst.op) {
                .br_if => {
                    const cid = inst.data.br_if.cond;
                    if (!self.isSingleInBlock(cid, bid)) continue;
                    const cinst = self.func.instConst(cid);
                    // 1. Chained `CMP` + `CCMP` + `B.cond`.
                    if (self.tryMatchCcmp(bid, cid, true, .none, .none)) |plan| {
                        self.plans[iid.index()] = plan;
                        continue;
                    }
                    // 2. Single-instruction `TBZ`/`TBNZ` bit-test / sign-bit branch.
                    if (self.tryMatchBrTbz(bid, cid)) |plan| {
                        self.plans[iid.index()] = plan;
                        continue;
                    }
                    // 3. Fused `icmp` (`TST`, `CMP`/`CMN`, `LSL #12`, shifted-reg).
                    if (cinst.op == .icmp) {
                        if (self.matchICmp(bid, cinst)) |m| {
                            self.fused_inst[cid.index()] = true;
                            self.plans[iid.index()] = .{ .br_cmp_plan = m };
                        }
                        continue;
                    }
                    // 4. Fused `fcmp` (including `FCMP Sn/Dn, #0.0`).
                    if (cinst.op == .fcmp) {
                        const a_id = cinst.data.fcmp.a;
                        const b_id = cinst.data.fcmp.b;
                        const fty = self.func.instConst(a_id).ty;
                        if (fty != .f32 and fty != .f64) continue;
                        self.fused_inst[cid.index()] = true;
                        if (self.isConstFZero(b_id, fty)) {
                            self.folded_uses[b_id.index()] += 1;
                            self.plans[iid.index()] = .{ .br_fcmp_plan = .{
                                .lhs = a_id,
                                .rhs = .none,
                                .cond = cinst.data.fcmp.cond,
                                .cmp_ty = fty,
                                .rhs_zero = true,
                            } };
                        } else if (self.isConstFZero(a_id, fty)) {
                            self.folded_uses[a_id.index()] += 1;
                            self.plans[iid.index()] = .{ .br_fcmp_plan = .{
                                .lhs = b_id,
                                .rhs = .none,
                                .cond = cinst.data.fcmp.cond.swap(),
                                .cmp_ty = fty,
                                .rhs_zero = true,
                            } };
                        } else {
                            self.plans[iid.index()] = .{ .br_fcmp_plan = .{
                                .lhs = a_id,
                                .rhs = b_id,
                                .cond = cinst.data.fcmp.cond,
                                .cmp_ty = fty,
                                .rhs_zero = false,
                            } };
                        }
                    }
                },

                .select => {
                    if (scalarRegClass(inst.ty) == null or inst.ty == .v128) continue;
                    const cid = inst.data.select.cond;
                    const t_id = inst.data.select.t;
                    const f_id = inst.data.select.f;

                    // 0. ARMv8.9 `FEAT_CSSC` single-instruction `ABS` / `SMAX` / `SMIN` / `UMAX` / `UMIN`.
                    if (self.tryMatchCsscSelect(bid, inst.ty, cid, t_id, f_id)) |plan| {
                        self.plans[iid.index()] = plan;
                        continue;
                    }

                    // 1. Chained `CMP` + `CCMP` + `CSEL`/`FCSEL`.
                    if (self.isSingleInBlock(cid, bid)) {
                        if (self.tryMatchCcmp(bid, cid, true, t_id, f_id)) |plan| {
                            self.plans[iid.index()] = plan;
                            continue;
                        }
                    }

                    // 2. Fused `icmp` + optional `CSNEG`/`CSINC`/`CSINV`/`CSETM`.
                    if (self.isSingleInBlock(cid, bid) and self.func.instConst(cid).op == .icmp) {
                        const cinst = self.func.instConst(cid);
                        if (self.matchICmp(bid, cinst)) |m| {
                            self.fused_inst[cid.index()] = true;
                            if (self.tryMatchSelectOps(bid, inst.ty, t_id, f_id, m.cond)) |so| {
                                self.plans[iid.index()] = .{ .select_ext_plan = .{
                                    .cond_kind = if (m.is_imm) .cmp_imm else .cmp_reg,
                                    .csel_op = so.csel_op,
                                    .cond_a = m.lhs,
                                    .cond_b = m.rhs,
                                    .t = so.rn,
                                    .f = so.rm,
                                    .cond = so.cond,
                                    .cmp_ty = m.cmp_ty,
                                    .imm12 = m.imm12,
                                    .shift12 = m.shift12,
                                    .is_cmn = m.is_cmn,
                                    .is_tst = m.is_tst,
                                    .bitmask = m.bitmask,
                                    .shift_op = m.shift_op,
                                    .shift_amt = m.shift_amt,
                                    .t_zero = so.t_zero,
                                    .f_zero = so.f_zero,
                                } };
                            } else {
                                self.plans[iid.index()] = .{ .select_ext_plan = .{
                                    .cond_kind = if (m.is_imm) .cmp_imm else .cmp_reg,
                                    .csel_op = .csel,
                                    .cond_a = m.lhs,
                                    .cond_b = m.rhs,
                                    .t = t_id,
                                    .f = f_id,
                                    .cond = m.cond,
                                    .cmp_ty = m.cmp_ty,
                                    .imm12 = m.imm12,
                                    .shift12 = m.shift12,
                                    .is_cmn = m.is_cmn,
                                    .is_tst = m.is_tst,
                                    .bitmask = m.bitmask,
                                    .shift_op = m.shift_op,
                                    .shift_amt = m.shift_amt,
                                } };
                            }
                            continue;
                        }
                    }

                    // 3. Plain `select(flag, ...)` with `CSNEG`/`CSINC`/`CSINV`/`CSETM`/zero.
                    if (self.tryMatchSelectOps(bid, inst.ty, t_id, f_id, .ne)) |so| {
                        self.plans[iid.index()] = .{ .select_ext_plan = .{
                            .cond_kind = .flag_reg,
                            .csel_op = so.csel_op,
                            .cond_a = cid,
                            .cond_b = .none,
                            .t = so.rn,
                            .f = so.rm,
                            .cond = so.cond,
                            .cmp_ty = .i1,
                            .t_zero = so.t_zero,
                            .f_zero = so.f_zero,
                        } };
                    }
                },

                .icmp => {
                    if (self.matchICmp(bid, inst)) |m| {
                        self.plans[iid.index()] = .{ .icmp_plan = m };
                    }
                },

                .fcmp => {
                    const a_id = inst.data.fcmp.a;
                    const b_id = inst.data.fcmp.b;
                    const fty = self.func.instConst(a_id).ty;
                    if (fty != .f32 and fty != .f64) continue;
                    if (self.isConstFZero(b_id, fty)) {
                        self.folded_uses[b_id.index()] += 1;
                        self.plans[iid.index()] = .{ .fcmp_zero = .{ .lhs = a_id, .cond = inst.data.fcmp.cond, .cmp_ty = fty } };
                    } else if (self.isConstFZero(a_id, fty)) {
                        self.folded_uses[a_id.index()] += 1;
                        self.plans[iid.index()] = .{ .fcmp_zero = .{ .lhs = b_id, .cond = inst.data.fcmp.cond.swap(), .cmp_ty = fty } };
                    }
                },

                .sext => {
                    if (scalarRegClass(inst.ty) != .gp or inst.ty == .i1) continue;
                    const ld_id = inst.data.un.a;
                    if (!self.isSingleInBlock(ld_id, bid)) continue;
                    const ld = self.func.instConst(ld_id);
                    if (ld.op != .load) continue;
                    if (ld.data.load.flags.is_atomic or ld.data.load.flags.is_volatile) continue;
                    if (ld.ty != .i8 and ld.ty != .i16 and ld.ty != .i32) continue;
                    const ld_bs = scalarByteSize(ld.ty) orelse continue;
                    const dst_bs = scalarByteSize(inst.ty) orelse continue;
                    if (ld_bs >= dst_bs) continue;
                    if (self.hasSideEffectBetween(blk, ld_id, pos)) continue;

                    self.fused_inst[ld_id.index()] = true;
                    if (self.tryMatchAddr(bid, ld.data.load.ptr, ld.data.load.off, ld.ty, ld.data.load.flags, true, false, .none)) |plan| {
                        self.plans[iid.index()] = plan;
                    } else {
                        self.plans[iid.index()] = .{ .load_sext = .{
                            .ptr = ld.data.load.ptr,
                            .off = ld.data.load.off,
                            .load_ty = ld.ty,
                            .flags = ld.data.load.flags,
                        } };
                    }
                },

                .load => {
                    if (scalarRegClass(inst.ty) == null) continue;
                    if (self.tryMatchAddr(bid, inst.data.load.ptr, inst.data.load.off, inst.ty, inst.data.load.flags, false, false, .none)) |plan| {
                        self.plans[iid.index()] = plan;
                    }
                },

                .store => {
                    const val_ty = self.func.instConst(inst.data.store.val).ty;
                    if (scalarRegClass(val_ty) == null) continue;
                    if (self.tryMatchAddr(bid, inst.data.store.ptr, inst.data.store.off, val_ty, inst.data.store.flags, false, true, inst.data.store.val)) |plan| {
                        self.plans[iid.index()] = plan;
                    }
                },

                .memcpy, .memmove, .memset => {
                    if (inst.data.mem_op.flags.is_atomic) continue;
                    const len_id = inst.data.mem_op.len;
                    const len_inst = self.func.instConst(len_id);
                    const small_limit: u64 = if (inst.op == .memmove and !self.opts.has_neon) 16 else 64;
                    if (len_inst.op == .iconst and len_inst.data.imm64 <= small_limit) {
                        self.folded_uses[len_id.index()] += 1;
                    }
                    if (inst.op == .memset) {
                        const byte_id = inst.data.mem_op.src_or_byte;
                        if (self.func.instConst(byte_id).op == .iconst) {
                            self.folded_uses[byte_id.index()] += 1;
                        }
                    }
                },

                .add, .ptr_add => {
                    const a_id = inst.data.bin.a;
                    const b_id = inst.data.bin.b;
                    const is_32_64 = isWordOrDword(inst.ty);

                    // 1. Native `i128` 2-limb add (`ADDS`/`ADC`).
                    if (inst.op == .add and inst.ty == .i64) {
                        if (self.tryMatchAdd128(bid, blk, pos, inst)) |plan| {
                            self.plans[iid.index()] = plan;
                            continue;
                        }
                    }

                    // 2. `MADD` / `SMADDL` / `UMADDL` (`add(mul(a, b), c)`).
                    if (inst.op == .add and is_32_64) {
                        const mpair: ?struct { mul_id: InstId, acc_id: InstId } = if (self.isSingleInBlock(a_id, bid) and self.func.instConst(a_id).op == .mul)
                            .{ .mul_id = a_id, .acc_id = b_id }
                        else if (self.isSingleInBlock(b_id, bid) and self.func.instConst(b_id).op == .mul)
                            .{ .mul_id = b_id, .acc_id = a_id }
                        else
                            null;
                        if (mpair) |mp| {
                            const mi = self.func.instConst(mp.mul_id);
                            self.fused_inst[mp.mul_id.index()] = true;
                            if (self.peekWideMul32(mi, bid)) |wm| {
                                self.fused_inst[wm.fuse_a.index()] = true;
                                self.fused_inst[wm.fuse_b.index()] = true;
                                self.plans[iid.index()] = .{ .mul_acc = .{ .op = wm.op, .a = wm.a, .b = wm.b, .c = mp.acc_id } };
                            } else {
                                self.plans[iid.index()] = .{ .mul_acc = .{ .op = .madd, .a = mi.data.bin.a, .b = mi.data.bin.b, .c = mp.acc_id } };
                            }
                            continue;
                        }
                    }

                    // 3. `x + zext(icmp)` -> `CMP ...; CSINC Rd, x, x, invert(cc)`.
                    if (inst.op == .add and is_32_64) {
                        const zpair: ?struct { zext_id: InstId, x_id: InstId } = blk: {
                            if (self.isSingleInBlock(b_id, bid) and self.func.instConst(b_id).op == .zext and
                                self.func.instConst(self.func.instConst(b_id).data.un.a).ty == .i1)
                                break :blk .{ .zext_id = b_id, .x_id = a_id };
                            if (self.isSingleInBlock(a_id, bid) and self.func.instConst(a_id).op == .zext and
                                self.func.instConst(self.func.instConst(a_id).data.un.a).ty == .i1)
                                break :blk .{ .zext_id = a_id, .x_id = b_id };
                            break :blk null;
                        };
                        if (zpair) |zp| {
                            const cid = self.func.instConst(zp.zext_id).data.un.a;
                            if (self.isSingleInBlock(cid, bid) and self.func.instConst(cid).op == .icmp) {
                                if (self.matchICmp(bid, self.func.instConst(cid))) |m| {
                                    self.fused_inst[zp.zext_id.index()] = true;
                                    self.fused_inst[cid.index()] = true;
                                    self.plans[iid.index()] = .{ .select_ext_plan = .{
                                        .cond_kind = if (m.is_imm) .cmp_imm else .cmp_reg,
                                        .csel_op = .csinc,
                                        .cond_a = m.lhs,
                                        .cond_b = m.rhs,
                                        .t = zp.x_id,
                                        .f = zp.x_id,
                                        .cond = m.cond.invert(),
                                        .cmp_ty = m.cmp_ty,
                                        .imm12 = m.imm12,
                                        .shift12 = m.shift12,
                                        .is_cmn = m.is_cmn,
                                        .is_tst = m.is_tst,
                                        .bitmask = m.bitmask,
                                        .shift_op = m.shift_op,
                                        .shift_amt = m.shift_amt,
                                    } };
                                    continue;
                                }
                            }
                        }
                    }

                    // 4. `ADD`/`SUB` immediate (`u12`, `LSL #12`, negated `u12` -> `SUB`).
                    if (self.func.instConst(b_id).op == .iconst) {
                        if (encodeAddSubImm(self.func.instConst(b_id).data.imm64, inst.ty, self.func.target, true, is_32_64)) |ai| {
                            self.folded_uses[b_id.index()] += 1;
                            self.plans[iid.index()] = .{ .add_sub_imm = .{ .is_sub = ai.negated, .lhs = a_id, .imm12 = ai.imm12, .shift12 = ai.shift12 } };
                            continue;
                        }
                    }
                    if (self.func.instConst(a_id).op == .iconst) {
                        if (encodeAddSubImm(self.func.instConst(a_id).data.imm64, inst.ty, self.func.target, true, is_32_64)) |ai| {
                            self.folded_uses[a_id.index()] += 1;
                            self.plans[iid.index()] = .{ .add_sub_imm = .{ .is_sub = ai.negated, .lhs = b_id, .imm12 = ai.imm12, .shift12 = ai.shift12 } };
                            continue;
                        }
                    }

                    // 5. Shifted-register `ADD` (`x + (y << k)` / `x + (y >> k)`).
                    if (self.peekShiftedReg(b_id, bid, inst.ty, false)) |sr| {
                        self.fused_inst[sr.shift_id.index()] = true;
                        self.folded_uses[sr.const_id.index()] += 1;
                        self.plans[iid.index()] = .{ .shifted_alu = .{ .op = .add, .lhs = a_id, .rhs = sr.src, .shift_op = sr.op, .shift_amt = sr.amt } };
                        continue;
                    }
                    if (self.peekShiftedReg(a_id, bid, inst.ty, false)) |sr| {
                        self.fused_inst[sr.shift_id.index()] = true;
                        self.folded_uses[sr.const_id.index()] += 1;
                        self.plans[iid.index()] = .{ .shifted_alu = .{ .op = .add, .lhs = b_id, .rhs = sr.src, .shift_op = sr.op, .shift_amt = sr.amt } };
                        continue;
                    }
                },

                .sub => {
                    const a_id = inst.data.bin.a;
                    const b_id = inst.data.bin.b;
                    const is_32_64 = isWordOrDword(inst.ty);

                    // 1. Native `i128` 2-limb sub (`SUBS`/`SBC`).
                    if (inst.ty == .i64) {
                        if (self.tryMatchSub128(bid, blk, pos, inst)) |plan| {
                            self.plans[iid.index()] = plan;
                            continue;
                        }
                    }

                    // 2. `MSUB` / `SMSUBL` / `UMSUBL` / `MNEG` (`sub(c, mul(a, b))`).
                    if (is_32_64 and self.isSingleInBlock(b_id, bid) and self.func.instConst(b_id).op == .mul) {
                        const mi = self.func.instConst(b_id);
                        const a_is_zero = (self.constMasked(a_id, inst.ty) == @as(?u64, 0));
                        self.fused_inst[b_id.index()] = true;
                        if (a_is_zero) self.folded_uses[a_id.index()] += 1;
                        if (self.peekWideMul32(mi, bid)) |wm| {
                            self.fused_inst[wm.fuse_a.index()] = true;
                            self.fused_inst[wm.fuse_b.index()] = true;
                            const sub_op: A64Op = if (wm.op == .smaddl) .smsubl else .umsubl;
                            self.plans[iid.index()] = .{ .mul_acc = .{ .op = sub_op, .a = wm.a, .b = wm.b, .c = if (a_is_zero) .none else a_id } };
                        } else if (a_is_zero) {
                            self.plans[iid.index()] = .{ .mul_acc = .{ .op = .mneg, .a = mi.data.bin.a, .b = mi.data.bin.b, .c = .none } };
                        } else {
                            self.plans[iid.index()] = .{ .mul_acc = .{ .op = .msub, .a = mi.data.bin.a, .b = mi.data.bin.b, .c = a_id } };
                        }
                        continue;
                    }

                    // 3. `SUB`/`ADD` immediate (`u12`, `LSL #12`, negated `u12` -> `ADD`).
                    if (self.func.instConst(b_id).op == .iconst) {
                        if (encodeAddSubImm(self.func.instConst(b_id).data.imm64, inst.ty, self.func.target, true, is_32_64)) |ai| {
                            self.folded_uses[b_id.index()] += 1;
                            self.plans[iid.index()] = .{ .add_sub_imm = .{ .is_sub = !ai.negated, .lhs = a_id, .imm12 = ai.imm12, .shift12 = ai.shift12 } };
                            continue;
                        }
                    }

                    // 4. Shifted-register `SUB` (`x - (y << k)`).
                    if (self.peekShiftedReg(b_id, bid, inst.ty, false)) |sr| {
                        self.fused_inst[sr.shift_id.index()] = true;
                        self.folded_uses[sr.const_id.index()] += 1;
                        self.plans[iid.index()] = .{ .shifted_alu = .{ .op = .sub, .lhs = a_id, .rhs = sr.src, .shift_op = sr.op, .shift_amt = sr.amt } };
                        continue;
                    }
                },

                .neg => {
                    if (isWordOrDword(inst.ty)) {
                        const src_id = inst.data.un.a;
                        if (self.isSingleInBlock(src_id, bid) and self.func.instConst(src_id).op == .mul) {
                            const mi = self.func.instConst(src_id);
                            self.fused_inst[src_id.index()] = true;
                            if (self.peekWideMul32(mi, bid)) |wm| {
                                self.fused_inst[wm.fuse_a.index()] = true;
                                self.fused_inst[wm.fuse_b.index()] = true;
                                const sub_op: A64Op = if (wm.op == .smaddl) .smsubl else .umsubl;
                                self.plans[iid.index()] = .{ .mul_acc = .{ .op = sub_op, .a = wm.a, .b = wm.b, .c = .none } };
                            } else {
                                self.plans[iid.index()] = .{ .mul_acc = .{ .op = .mneg, .a = mi.data.bin.a, .b = mi.data.bin.b, .c = .none } };
                            }
                        }
                    }
                },

                .mul => {
                    if (self.peekWideMul32(inst, bid)) |wm| {
                        self.fused_inst[wm.fuse_a.index()] = true;
                        self.fused_inst[wm.fuse_b.index()] = true;
                        self.plans[iid.index()] = .{ .mul_acc = .{ .op = wm.op, .a = wm.a, .b = wm.b, .c = .none } };
                    }
                },

                .bit_and => {
                    const a_id = inst.data.bin.a;
                    const b_id = inst.data.bin.b;
                    const is_64 = (inst.ty == .i64 or inst.ty == .ptr);
                    const is_32_64 = isWordOrDword(inst.ty);

                    // 1. Standalone `CCMP` (`icmp1 && icmp2`).
                    if (inst.ty == .i1) {
                        if (self.tryMatchCcmp(bid, iid, false, .none, .none)) |plan| {
                            self.plans[iid.index()] = plan;
                            continue;
                        }
                    }

                    // 2. `UBFX`: `(x >>u k) & ((1 << w) - 1)`.
                    if (is_32_64) {
                        const w_bits = self.bitWidth(inst.ty);
                        const upair: ?struct { shr_id: InstId, mask_id: InstId, mask: u64 } = blk: {
                            if (self.constMasked(b_id, inst.ty)) |m| {
                                if (self.isSingleInBlock(a_id, bid) and self.func.instConst(a_id).op == .shr_u)
                                    break :blk .{ .shr_id = a_id, .mask_id = b_id, .mask = m };
                            }
                            if (self.constMasked(a_id, inst.ty)) |m| {
                                if (self.isSingleInBlock(b_id, bid) and self.func.instConst(b_id).op == .shr_u)
                                    break :blk .{ .shr_id = b_id, .mask_id = a_id, .mask = m };
                            }
                            break :blk null;
                        };
                        if (upair) |up| {
                            const si = self.func.instConst(up.shr_id);
                            if (self.constShiftAmt(si.data.bin.b, inst.ty)) |k| {
                                if (k > 0 and up.mask != 0 and (up.mask & (up.mask +% 1)) == 0) {
                                    const mw: u7 = @intCast(@popCount(up.mask));
                                    const max_w: u7 = w_bits - k;
                                    const w_eff: u7 = @min(mw, max_w);
                                    if (w_eff >= 1) {
                                        self.fused_inst[up.shr_id.index()] = true;
                                        self.folded_uses[up.mask_id.index()] += 1;
                                        self.folded_uses[si.data.bin.b.index()] += 1;
                                        self.plans[iid.index()] = .{ .bitfield = .{
                                            .op = .ubfx,
                                            .src = si.data.bin.a,
                                            .immr = k,
                                            .imms = @intCast(@as(u7, k) + w_eff - 1),
                                        } };
                                        continue;
                                    }
                                }
                            }
                        }
                    }

                    // 3. `AND Rd, Rn, #bitmask`.
                    if (self.constMasked(b_id, inst.ty)) |m| {
                        if (encodeBitmaskImm(m, is_64)) |bm| {
                            self.folded_uses[b_id.index()] += 1;
                            self.plans[iid.index()] = .{ .logic_imm = .{ .op = .and_imm, .lhs = a_id, .bitmask = bm.pack() } };
                            continue;
                        }
                    }
                    if (self.constMasked(a_id, inst.ty)) |m| {
                        if (encodeBitmaskImm(m, is_64)) |bm| {
                            self.folded_uses[a_id.index()] += 1;
                            self.plans[iid.index()] = .{ .logic_imm = .{ .op = .and_imm, .lhs = b_id, .bitmask = bm.pack() } };
                            continue;
                        }
                    }

                    // 4. `BIC` (`a & ~b`, with optional shifted `b`; skip `.i1` to keep canonical 0/1).
                    if (inst.ty != .i1) {
                        const npair: ?struct { lhs: InstId, not_id: InstId } = if (self.isSingleInBlock(b_id, bid) and self.func.instConst(b_id).op == .bit_not)
                            .{ .lhs = a_id, .not_id = b_id }
                        else if (self.isSingleInBlock(a_id, bid) and self.func.instConst(a_id).op == .bit_not)
                            .{ .lhs = b_id, .not_id = a_id }
                        else
                            null;
                        if (npair) |np| {
                            const inner = self.func.instConst(np.not_id).data.un.a;
                            self.fused_inst[np.not_id.index()] = true;
                            if (self.peekShiftedReg(inner, bid, inst.ty, true)) |sr| {
                                self.fused_inst[sr.shift_id.index()] = true;
                                self.folded_uses[sr.const_id.index()] += 1;
                                self.plans[iid.index()] = .{ .shifted_alu = .{ .op = .bic, .lhs = np.lhs, .rhs = sr.src, .shift_op = sr.op, .shift_amt = sr.amt } };
                            } else {
                                self.plans[iid.index()] = .{ .shifted_alu = .{ .op = .bic, .lhs = np.lhs, .rhs = inner, .shift_op = .lsl, .shift_amt = 0 } };
                            }
                            continue;
                        }
                    }

                    // 5. Shifted-register `AND`.
                    if (self.peekShiftedReg(b_id, bid, inst.ty, true)) |sr| {
                        self.fused_inst[sr.shift_id.index()] = true;
                        self.folded_uses[sr.const_id.index()] += 1;
                        self.plans[iid.index()] = .{ .shifted_alu = .{ .op = .bit_and, .lhs = a_id, .rhs = sr.src, .shift_op = sr.op, .shift_amt = sr.amt } };
                        continue;
                    }
                    if (self.peekShiftedReg(a_id, bid, inst.ty, true)) |sr| {
                        self.fused_inst[sr.shift_id.index()] = true;
                        self.folded_uses[sr.const_id.index()] += 1;
                        self.plans[iid.index()] = .{ .shifted_alu = .{ .op = .bit_and, .lhs = b_id, .rhs = sr.src, .shift_op = sr.op, .shift_amt = sr.amt } };
                        continue;
                    }
                },

                .bit_or => {
                    const a_id = inst.data.bin.a;
                    const b_id = inst.data.bin.b;
                    const is_64 = (inst.ty == .i64 or inst.ty == .ptr);
                    const is_32_64 = isWordOrDword(inst.ty);

                    // 1. Standalone `CCMP` (`icmp1 || icmp2`).
                    if (inst.ty == .i1) {
                        if (self.tryMatchCcmp(bid, iid, false, .none, .none)) |plan| {
                            self.plans[iid.index()] = plan;
                            continue;
                        }
                    }

                    // 2. `BFI`: `(dst & ~mask) | ((src << lsb) & mask)` (commutative).
                    if (is_32_64) {
                        if (self.tryMatchBfi(bid, inst.ty, a_id, b_id) orelse self.tryMatchBfi(bid, inst.ty, b_id, a_id)) |plan| {
                            self.plans[iid.index()] = plan;
                            continue;
                        }
                    }

                    // 3. `EXTR`: `(hi << (W - k)) | (lo >>u k)` (funnel shift).
                    if (is_32_64 and self.isSingleInBlock(a_id, bid) and self.isSingleInBlock(b_id, bid)) {
                        const w_bits = self.bitWidth(inst.ty);
                        const ai = self.func.instConst(a_id);
                        const bi = self.func.instConst(b_id);
                        const epair: ?struct { shl_id: InstId, shr_id: InstId } = if (ai.op == .shl and bi.op == .shr_u)
                            .{ .shl_id = a_id, .shr_id = b_id }
                        else if (bi.op == .shl and ai.op == .shr_u)
                            .{ .shl_id = b_id, .shr_id = a_id }
                        else
                            null;
                        if (epair) |ep| {
                            const lsh = self.func.instConst(ep.shl_id);
                            const rsh = self.func.instConst(ep.shr_id);
                            if (self.constShiftAmt(lsh.data.bin.b, inst.ty)) |la| {
                                if (self.constShiftAmt(rsh.data.bin.b, inst.ty)) |ra| {
                                    if (la > 0 and ra > 0 and @as(u7, la) + @as(u7, ra) == w_bits) {
                                        self.fused_inst[ep.shl_id.index()] = true;
                                        self.fused_inst[ep.shr_id.index()] = true;
                                        self.folded_uses[lsh.data.bin.b.index()] += 1;
                                        self.folded_uses[rsh.data.bin.b.index()] += 1;
                                        self.plans[iid.index()] = .{ .extr = .{ .hi = lsh.data.bin.a, .lo = rsh.data.bin.a, .lsb = ra } };
                                        continue;
                                    }
                                }
                            }
                        }
                    }

                    // 4. `ORR Rd, Rn, #bitmask`.
                    if (self.constMasked(b_id, inst.ty)) |m| {
                        if (encodeBitmaskImm(m, is_64)) |bm| {
                            self.folded_uses[b_id.index()] += 1;
                            self.plans[iid.index()] = .{ .logic_imm = .{ .op = .orr_imm, .lhs = a_id, .bitmask = bm.pack() } };
                            continue;
                        }
                    }
                    if (self.constMasked(a_id, inst.ty)) |m| {
                        if (encodeBitmaskImm(m, is_64)) |bm| {
                            self.folded_uses[a_id.index()] += 1;
                            self.plans[iid.index()] = .{ .logic_imm = .{ .op = .orr_imm, .lhs = b_id, .bitmask = bm.pack() } };
                            continue;
                        }
                    }

                    // 5. `ORN` (`a | ~b`, with optional shifted `b`; skip `.i1`).
                    if (inst.ty != .i1) {
                        const npair: ?struct { lhs: InstId, not_id: InstId } = if (self.isSingleInBlock(b_id, bid) and self.func.instConst(b_id).op == .bit_not)
                            .{ .lhs = a_id, .not_id = b_id }
                        else if (self.isSingleInBlock(a_id, bid) and self.func.instConst(a_id).op == .bit_not)
                            .{ .lhs = b_id, .not_id = a_id }
                        else
                            null;
                        if (npair) |np| {
                            const inner = self.func.instConst(np.not_id).data.un.a;
                            self.fused_inst[np.not_id.index()] = true;
                            if (self.peekShiftedReg(inner, bid, inst.ty, true)) |sr| {
                                self.fused_inst[sr.shift_id.index()] = true;
                                self.folded_uses[sr.const_id.index()] += 1;
                                self.plans[iid.index()] = .{ .shifted_alu = .{ .op = .orn, .lhs = np.lhs, .rhs = sr.src, .shift_op = sr.op, .shift_amt = sr.amt } };
                            } else {
                                self.plans[iid.index()] = .{ .shifted_alu = .{ .op = .orn, .lhs = np.lhs, .rhs = inner, .shift_op = .lsl, .shift_amt = 0 } };
                            }
                            continue;
                        }
                    }

                    // 6. Shifted-register `ORR`.
                    if (self.peekShiftedReg(b_id, bid, inst.ty, true)) |sr| {
                        self.fused_inst[sr.shift_id.index()] = true;
                        self.folded_uses[sr.const_id.index()] += 1;
                        self.plans[iid.index()] = .{ .shifted_alu = .{ .op = .bit_or, .lhs = a_id, .rhs = sr.src, .shift_op = sr.op, .shift_amt = sr.amt } };
                        continue;
                    }
                    if (self.peekShiftedReg(a_id, bid, inst.ty, true)) |sr| {
                        self.fused_inst[sr.shift_id.index()] = true;
                        self.folded_uses[sr.const_id.index()] += 1;
                        self.plans[iid.index()] = .{ .shifted_alu = .{ .op = .bit_or, .lhs = b_id, .rhs = sr.src, .shift_op = sr.op, .shift_amt = sr.amt } };
                        continue;
                    }
                },

                .bit_xor => {
                    const a_id = inst.data.bin.a;
                    const b_id = inst.data.bin.b;
                    const is_64 = (inst.ty == .i64 or inst.ty == .ptr);

                    // 1. `EOR Rd, Rn, #bitmask`.
                    if (self.constMasked(b_id, inst.ty)) |m| {
                        if (encodeBitmaskImm(m, is_64)) |bm| {
                            self.folded_uses[b_id.index()] += 1;
                            self.plans[iid.index()] = .{ .logic_imm = .{ .op = .eor_imm, .lhs = a_id, .bitmask = bm.pack() } };
                            continue;
                        }
                    }
                    if (self.constMasked(a_id, inst.ty)) |m| {
                        if (encodeBitmaskImm(m, is_64)) |bm| {
                            self.folded_uses[a_id.index()] += 1;
                            self.plans[iid.index()] = .{ .logic_imm = .{ .op = .eor_imm, .lhs = b_id, .bitmask = bm.pack() } };
                            continue;
                        }
                    }

                    // 2. `EON` (`a ^ ~b`, with optional shifted `b`; skip `.i1`).
                    if (inst.ty != .i1) {
                        const npair: ?struct { lhs: InstId, not_id: InstId } = if (self.isSingleInBlock(b_id, bid) and self.func.instConst(b_id).op == .bit_not)
                            .{ .lhs = a_id, .not_id = b_id }
                        else if (self.isSingleInBlock(a_id, bid) and self.func.instConst(a_id).op == .bit_not)
                            .{ .lhs = b_id, .not_id = a_id }
                        else
                            null;
                        if (npair) |np| {
                            const inner = self.func.instConst(np.not_id).data.un.a;
                            self.fused_inst[np.not_id.index()] = true;
                            if (self.peekShiftedReg(inner, bid, inst.ty, true)) |sr| {
                                self.fused_inst[sr.shift_id.index()] = true;
                                self.folded_uses[sr.const_id.index()] += 1;
                                self.plans[iid.index()] = .{ .shifted_alu = .{ .op = .eon, .lhs = np.lhs, .rhs = sr.src, .shift_op = sr.op, .shift_amt = sr.amt } };
                            } else {
                                self.plans[iid.index()] = .{ .shifted_alu = .{ .op = .eon, .lhs = np.lhs, .rhs = inner, .shift_op = .lsl, .shift_amt = 0 } };
                            }
                            continue;
                        }
                    }

                    // 3. Shifted-register `EOR`.
                    if (self.peekShiftedReg(b_id, bid, inst.ty, true)) |sr| {
                        self.fused_inst[sr.shift_id.index()] = true;
                        self.folded_uses[sr.const_id.index()] += 1;
                        self.plans[iid.index()] = .{ .shifted_alu = .{ .op = .bit_xor, .lhs = a_id, .rhs = sr.src, .shift_op = sr.op, .shift_amt = sr.amt } };
                        continue;
                    }
                    if (self.peekShiftedReg(a_id, bid, inst.ty, true)) |sr| {
                        self.fused_inst[sr.shift_id.index()] = true;
                        self.folded_uses[sr.const_id.index()] += 1;
                        self.plans[iid.index()] = .{ .shifted_alu = .{ .op = .bit_xor, .lhs = b_id, .rhs = sr.src, .shift_op = sr.op, .shift_amt = sr.amt } };
                        continue;
                    }
                },

                .shr_u, .shr_s => {
                    const a_id = inst.data.bin.a;
                    const b_id = inst.data.bin.b;
                    if (isWordOrDword(inst.ty)) {
                        if (self.constShiftAmt(b_id, inst.ty)) |b_amt| {
                            const w_bits = self.bitWidth(inst.ty);
                            // 1. `SBFX`/`UBFX`: `shr_s/shr_u(shl(x, a), b)` with `b >= a` (and `UBFIZ` for `shr_u` with `b < a`).
                            if (b_amt > 0 and self.isSingleInBlock(a_id, bid) and self.func.instConst(a_id).op == .shl) {
                                const shl_i = self.func.instConst(a_id);
                                if (self.constShiftAmt(shl_i.data.bin.b, inst.ty)) |a_amt| {
                                    if (a_amt > 0 and (b_amt >= a_amt or inst.op == .shr_u)) {
                                        const immr: u6 = if (b_amt >= a_amt) (b_amt - a_amt) else @intCast(w_bits - (a_amt - b_amt));
                                        const imms: u6 = @intCast(w_bits - 1 - a_amt);
                                        self.fused_inst[a_id.index()] = true;
                                        self.folded_uses[shl_i.data.bin.b.index()] += 1;
                                        self.folded_uses[b_id.index()] += 1;
                                        self.plans[iid.index()] = .{ .bitfield = .{
                                            .op = if (inst.op == .shr_s) .sbfx else .ubfx,
                                            .src = shl_i.data.bin.a,
                                            .immr = immr,
                                            .imms = imms,
                                        } };
                                        continue;
                                    }
                                }
                            }
                            // 2. `UBFX`: `shr_u(bit_and(x, mask), k)` where `(mask >> k)` is `(1 << w) - 1`.
                            if (inst.op == .shr_u and b_amt > 0 and self.isSingleInBlock(a_id, bid) and self.func.instConst(a_id).op == .bit_and) {
                                const ai = self.func.instConst(a_id);
                                const mpair: ?struct { x_id: InstId, mask_id: InstId, mask: u64 } = blk: {
                                    if (self.constMasked(ai.data.bin.b, inst.ty)) |m| break :blk .{ .x_id = ai.data.bin.a, .mask_id = ai.data.bin.b, .mask = m };
                                    if (self.constMasked(ai.data.bin.a, inst.ty)) |m| break :blk .{ .x_id = ai.data.bin.b, .mask_id = ai.data.bin.a, .mask = m };
                                    break :blk null;
                                };
                                if (mpair) |mp| {
                                    const sm = mp.mask >> b_amt;
                                    if (sm != 0 and (sm & (sm +% 1)) == 0) {
                                        const mw: u7 = @intCast(@popCount(sm));
                                        if (@as(u7, b_amt) + mw <= w_bits) {
                                            self.fused_inst[a_id.index()] = true;
                                            self.folded_uses[mp.mask_id.index()] += 1;
                                            self.folded_uses[b_id.index()] += 1;
                                            self.plans[iid.index()] = .{ .bitfield = .{
                                                .op = .ubfx,
                                                .src = mp.x_id,
                                                .immr = b_amt,
                                                .imms = @intCast(@as(u7, b_amt) + mw - 1),
                                            } };
                                            continue;
                                        }
                                    }
                                }
                            }
                            // 3. Immediate shift (`shr_u_imm` / `shr_s_imm`), folding shift const.
                            self.folded_uses[b_id.index()] += 1;
                            self.plans[iid.index()] = .{ .shift_imm = .{
                                .op = if (inst.op == .shr_u) .shr_u_imm else .shr_s_imm,
                                .lhs = a_id,
                                .amt = b_amt,
                            } };
                        }
                    }
                },

                .shl => {
                    if (isWordOrDword(inst.ty)) {
                        if (self.constShiftAmt(inst.data.bin.b, inst.ty)) |amt| {
                            self.folded_uses[inst.data.bin.b.index()] += 1;
                            self.plans[iid.index()] = .{ .shift_imm = .{ .op = .shl_imm, .lhs = inst.data.bin.a, .amt = amt } };
                        }
                    }
                },

                .rotl, .rotr => {
                    if (inst.ty == .i32 or inst.ty == .i64) {
                        if (self.constShiftAmt(inst.data.bin.b, inst.ty)) |amt| {
                            const width: u6 = if (inst.ty == .i64) 63 else 31;
                            const eff_rotr: u6 = if (inst.op == .rotr)
                                amt
                            else if (amt == 0)
                                0
                            else
                                @intCast((@as(u7, width) + 1 - amt) & width);
                            self.folded_uses[inst.data.bin.b.index()] += 1;
                            self.plans[iid.index()] = .{ .shift_imm = .{ .op = .rotr_imm, .lhs = inst.data.bin.a, .amt = eff_rotr } };
                        }
                    }
                },

                .fma => {
                    var a_id = inst.data.fma.a;
                    var b_id = inst.data.fma.b;
                    var c_id = inst.data.fma.c;
                    var neg_a = false;
                    var neg_b = false;
                    var neg_c = false;
                    if (self.isSingleInBlock(a_id, bid) and self.func.instConst(a_id).op == .fneg) {
                        neg_a = true;
                        self.fused_inst[a_id.index()] = true;
                        a_id = self.func.instConst(a_id).data.un.a;
                    }
                    if (self.isSingleInBlock(b_id, bid) and self.func.instConst(b_id).op == .fneg) {
                        neg_b = true;
                        self.fused_inst[b_id.index()] = true;
                        b_id = self.func.instConst(b_id).data.un.a;
                    }
                    if (self.isSingleInBlock(c_id, bid) and self.func.instConst(c_id).op == .fneg) {
                        neg_c = true;
                        self.fused_inst[c_id.index()] = true;
                        c_id = self.func.instConst(c_id).data.un.a;
                    }
                    if (neg_a or neg_b or neg_c) {
                        const neg_prod = neg_a != neg_b;
                        const op: A64Op = if (!neg_prod and !neg_c)
                            .fma
                        else if (neg_prod and !neg_c)
                            .fmsub
                        else if (!neg_prod and neg_c)
                            .fnmsub
                        else
                            .fnmadd;
                        self.plans[iid.index()] = .{ .mul_acc = .{ .op = op, .a = a_id, .b = b_id, .c = c_id } };
                    }
                },

                .fneg => {
                    const src_id = inst.data.un.a;
                    if (!self.isSingleInBlock(src_id, bid)) continue;
                    const si = self.func.instConst(src_id);
                    // Only `fneg(fmul(a, b)) -> FNMUL` is IEEE-754 exact. Do NOT fuse
                    // `fneg(fma(a, b, c)) -> FNMADD`: `FNMADD` computes `(-a * b) + (-c)`
                    // with a single rounding, which differs from flipping the sign bit of
                    // `fma(a, b, c)` on signed zero (e.g. a=1, b=1, c=-1: -0.0 vs +0.0)
                    // and under directed rounding modes.
                    if (si.op == .fmul) {
                        self.fused_inst[src_id.index()] = true;
                        self.plans[iid.index()] = .{ .mul_acc = .{ .op = .fnmul, .a = si.data.bin.a, .b = si.data.bin.b, .c = .none } };
                    }
                },

                .vstore_trunc => {
                    const vt = inst.data.vstore_trunc;
                    if (vt.flags.is_atomic) continue;
                    const hi_sat = self.peekSaturatingVStoreTrunc(bid, inst);
                    const hi_mode: NarrowMode = if (hi_sat) |m| m.mode else .trunc;
                    const hi_val: InstId = if (hi_sat) |m| m.val else vt.val;

                    // Coalesce immediately preceding contiguous `vstore_trunc` to the same base
                    // (`off2 == off1 + single_store_bytes`, same elem types & narrow mode) into a
                    // single `vstore_trunc_pair` (`op` + `op2` + wide `STR D`/`STR Q`).
                    if (!vt.flags.is_volatile and pos > 0) {
                        const prev_id = blk.insts.items[pos - 1];
                        if (!self.fused_inst[prev_id.index()]) {
                            const prev_inst = self.func.instConst(prev_id);
                            if (prev_inst.op == .vstore_trunc) {
                                const pvt = prev_inst.data.vstore_trunc;
                                const single_bytes: i64 = @intCast(16 * vt.dst_elem.byteSize() / vt.src_elem.byteSize());
                                if (!pvt.flags.is_atomic and !pvt.flags.is_volatile and
                                    pvt.ptr == vt.ptr and
                                    pvt.src_elem == vt.src_elem and
                                    pvt.dst_elem == vt.dst_elem and
                                    @as(i64, pvt.off) + single_bytes == @as(i64, vt.off))
                                {
                                    const lo_sat = self.peekSaturatingVStoreTrunc(bid, prev_inst);
                                    const lo_mode: NarrowMode = if (lo_sat) |m| m.mode else .trunc;
                                    const lo_val: InstId = if (lo_sat) |m| m.val else pvt.val;
                                    if (lo_mode == hi_mode) {
                                        if (hi_sat) |m| m.commit(self.fused_inst);
                                        if (lo_sat) |m| m.commit(self.fused_inst);
                                        self.fused_inst[prev_id.index()] = true;
                                        self.plans[iid.index()] = .{ .vstore_trunc_pair_plan = .{
                                            .val_lo = lo_val,
                                            .val_hi = hi_val,
                                            .mode = hi_mode,
                                            .off = pvt.off,
                                        } };
                                        continue;
                                    }
                                }
                            }
                        }
                    }

                    if (hi_sat) |m| {
                        m.commit(self.fused_inst);
                        self.plans[iid.index()] = .{ .vstore_trunc_plan = .{ .val = m.val, .mode = m.mode } };
                    }
                },

                .vbin => {
                    if (self.tryMatchSha3VBin(bid, inst)) |plan| {
                        self.plans[iid.index()] = plan;
                    }
                },

                .f16_to_f32 => {
                    const src_id = inst.data.un.a;
                    if (self.fp_half_inst[src_id.index()]) {
                        self.plans[iid.index()] = .{ .f16_to_f32_fp = .{ .vec = src_id } };
                    } else if (self.isSingleInBlock(src_id, bid)) {
                        const si = self.func.instConst(src_id);
                        if (si.op == .vextract and si.data.vextract.elem == .i16 and si.data.vextract.lane == 0 and
                            self.func.instConst(si.data.vextract.a).ty == .v128)
                        {
                            self.fused_inst[src_id.index()] = true;
                            self.plans[iid.index()] = .{ .f16_to_f32_fp = .{ .vec = si.data.vextract.a } };
                        }
                    }
                },

                else => {},
            }
        }
    }
};

/// Returns true iff `iid` directly references `target` among its SSA inputs.
fn instDirectlyUses(func: *const Func, iid: InstId, target: InstId) bool {
    const inst = func.instConst(iid);
    switch (inst.op) {
        .block_param, .iconst, .fconst, .undef, .stack_addr, .sym_addr, .tls_addr, .arg_addr, .call_arg_addr, .ret_addr, .compiler_barrier, .a64_isb, .gpu_builtin, .gpu_push_const, .gpu_shared_ptr, .gpu_barrier, .trap, .unreach, .vzero, .call_ret2, .gpu_cp_async_ctl => return false,
        .load => return inst.data.load.ptr == target,
        .store => return inst.data.store.ptr == target or inst.data.store.val == target,
        .memcpy, .memmove, .memset => return inst.data.mem_op.dst == target or inst.data.mem_op.src_or_byte == target or inst.data.mem_op.len == target,
        .a64_sha256su0, .a64_aese, .a64_aesd, .a64_pmull, .a64_pmull2, .a64_tbl, .a64_ext12, .add, .sub, .mul, .mul_hi_u, .mul_hi_s, .div_u, .div_s, .rem_u, .rem_s, .bit_and, .bit_or, .bit_xor, .shl, .shr_u, .shr_s, .rotl, .rotr, .ptr_add, .fadd, .fsub, .fmul, .fdiv, .fmin, .fmax, .gpu_pack_f16x2, .vshufb => return inst.data.bin.a == target or inst.data.bin.b == target,
        .clz, .ctz, .popcnt, .bswap, .bit_reverse, .neg, .bit_not, .asm_barrier, .a64_xpaclri, .a64_capture_context, .a64_aesmc, .a64_aesimc, .fneg, .fabs, .fsqrt, .ffloor, .fceil, .ftrunc, .fround, .fround_even, .fexp, .f16_to_f32, .f32_to_f16, .float_to_f16, .zext, .sext, .trunc, .bitcast, .int_to_float_s, .int_to_float_u, .float_to_int_s, .float_to_int_u, .float_cast, .ptr_to_int, .int_to_ptr, .vmovemask => return inst.data.un.a == target,
        .prefetch => return inst.data.prefetch.ptr == target,
        .vun => return inst.data.vun.a == target,
        .valignr, .x86_pclmulqdq => return inst.data.valignr.a == target or inst.data.valignr.b == target,
        .x86_aes => return inst.data.x86_aes.a == target or inst.data.x86_aes.b == target,
        .x86_sha256 => return inst.data.x86_sha256.a == target or inst.data.x86_sha256.b == target or inst.data.x86_sha256.c == target,
        .x86_crc32 => return inst.data.bin.a == target or inst.data.bin.b == target,
        .a64_crc32 => return inst.data.crc32.a == target or inst.data.crc32.b == target,
        .vdot => return inst.data.vdot.a == target or inst.data.vdot.b == target or inst.data.vdot.acc == target,
        .vdp => return inst.data.vfma.a == target or inst.data.vfma.b == target or inst.data.vfma.c == target,
        .fma, .gpu_pk_fma_f16, .a64_sha256su1, .a64_sha256h, .a64_sha256h2 => return inst.data.fma.a == target or inst.data.fma.b == target or inst.data.fma.c == target,
        .icmp => return inst.data.icmp.a == target or inst.data.icmp.b == target,
        .fcmp => return inst.data.fcmp.a == target or inst.data.fcmp.b == target,
        .select => return inst.data.select.cond == target or inst.data.select.t == target or inst.data.select.f == target,
        .call, .call_indirect => {
            for (func.extraInsts(inst.data.call.args)) |aid| if (aid == target) return true;
            return false;
        },
        .jmp => {
            for (func.extraInsts(inst.data.jmp.args)) |aid| if (aid == target) return true;
            return false;
        },
        .br_if => {
            if (inst.data.br_if.cond == target) return true;
            const br = func.getBrIf(inst.data.br_if.payload);
            for (func.extraInsts(br.then_args)) |aid| if (aid == target) return true;
            for (func.extraInsts(br.else_args)) |aid| if (aid == target) return true;
            return false;
        },
        .br_table => {
            if (inst.data.br_table.val == target) return true;
            const view = func.getBrTable(inst.data.br_table.payload);
            for (func.extraInsts(view.default_args)) |aid| if (aid == target) return true;
            var ci: u32 = 0;
            while (ci < view.case_count) : (ci += 1) {
                const c = view.caseAt(func, ci);
                for (func.extraInsts(c.args)) |aid| if (aid == target) return true;
            }
            return false;
        },
        .ret => {
            for (func.extraInsts(inst.data.ret.vals)) |aid| if (aid == target) return true;
            return false;
        },
        .vsplat => return inst.data.vsplat.a == target,
        .vbin => return inst.data.vbin.a == target or inst.data.vbin.b == target,
        .vreduce => return inst.data.vred.a == target,
        .vextract => return inst.data.vextract.a == target,
        .vinsert => return inst.data.vinsert.vec == target or inst.data.vinsert.val == target,
        .vload_ext => return inst.data.vload_ext.ptr == target,
        .vfma => return inst.data.vfma.a == target or inst.data.vfma.b == target or inst.data.vfma.c == target,
        .vcmp => return inst.data.vcmp.a == target or inst.data.vcmp.b == target,
        .vselect => return inst.data.vselect.mask == target or inst.data.vselect.t == target or inst.data.vselect.f == target,
        .vshift_imm => return inst.data.vshift_imm.a == target,
        .vshift => return inst.data.vshift.a == target or inst.data.vshift.cnt == target,
        .vstore_trunc => return inst.data.vstore_trunc.ptr == target or inst.data.vstore_trunc.val == target,
        .vrev => return inst.data.vrev.a == target,
        .vinterleave_lo, .vinterleave_hi => return inst.data.vinterleave.a == target or inst.data.vinterleave.b == target,
        .gpu_subgroup => return inst.data.gpu_subgroup.a == target,
        .gpu_mma => {
            for (func.extraInsts(inst.data.gpu_mma.args)) |aid| if (aid == target) return true;
            return false;
        },
        .gpu_mma_extract => return inst.data.gpu_mma_extract.mma == target,
        .gpu_cp_async => return inst.data.gpu_cp_async.dst_shared == target or inst.data.gpu_cp_async.src_global == target,
        .gpu_ldmatrix => return inst.data.gpu_ldmatrix.ptr == target,
        .gpu_ldmatrix_extract => return inst.data.gpu_ldmatrix_extract.tok == target,
        .gpu_atomic => return inst.data.gpu_atomic.ptr == target or inst.data.gpu_atomic.val == target,
        .atomic_rmw => return inst.data.atomic_rmw.ptr == target or inst.data.atomic_rmw.val == target,
        .atomic_cmpxchg => return inst.data.atomic_cmpxchg.ptr == target or inst.data.atomic_cmpxchg.expected == target or inst.data.atomic_cmpxchg.new_val == target,
    }
}

const VShiftCntEntry = struct {
    raw_cnt: InstId,
    is_right: bool,
    elem: ir.VecElem,
    vreg: VReg,
};

const Ctx = struct {
    gpa: Allocator,
    func: *const Func,
    out: *IselResult,
    opts: IselOptions,
    inst_vreg: []VReg,
    plans: []const MatchPlan,
    fp_half_inst: []const bool,
    /// Per-block CSE table for prepared `vshift_cnt` shift-count vectors so unrolled
    /// `vshift` chunks share a single hoistable `vshift_cnt` per `(cnt, direction, elem)`.
    vshift_cnt_cache: [8]VShiftCntEntry = undefined,
    vshift_cnt_len: usize = 0,
    /// Set when a `.compiler_barrier` is encountered in the current basic block and
    /// consumed by the next `MemPayload`-backed `load`/`store` so `emit_mir`'s
    /// `LDP`/`STP` peephole cannot coalesce or reorder accesses across the fence.
    saw_compiler_barrier: bool = false,

    fn takeCompilerBarrier(self: *Ctx) bool {
        const saw = self.saw_compiler_barrier;
        self.saw_compiler_barrier = false;
        return saw;
    }

    fn defVReg(self: *Ctx, iid: InstId) IselError!VReg {
        if (self.inst_vreg[iid.index()] != .none) return self.inst_vreg[iid.index()];
        if (self.fp_half_inst[iid.index()]) {
            // Keep FP-domain `f16` values in 32-bit FP vregs (`Sn`/`Hn`, upper 16 bits zeroed by
            // `LDR H`/`FCVT H, S`) so baseline ARMv8.0 `FMOV S, S` / 4-byte spills work without `+fullfp16`.
            const vr = try self.out.vfunc.addVReg(self.gpa, .fp, 4);
            self.inst_vreg[iid.index()] = vr;
            return vr;
        }
        const ty = self.func.instConst(iid).ty;
        const rc = scalarRegClass(ty) orelse return error.Unsupported;
        const bs = scalarByteSize(ty) orelse return error.Unsupported;
        const vr = try self.out.vfunc.addVReg(self.gpa, rc, bs);
        self.inst_vreg[iid.index()] = vr;
        return vr;
    }

    fn useVReg(self: *Ctx, iid: InstId) IselError!VReg {
        const vr = self.inst_vreg[iid.index()];
        if (vr == .none) return error.Unsupported;
        return vr;
    }

    fn addEdgeFromRange(self: *Ctx, mb: MBlockId, target: BlockId, args_range: ir.ExtraRange) IselError!void {
        const arg_ids = self.func.extraInsts(args_range);
        var vargs: std.ArrayListUnmanaged(VReg) = .empty;
        defer vargs.deinit(self.gpa);
        try vargs.ensureTotalCapacity(self.gpa, arg_ids.len);
        for (arg_ids) |aid| {
            vargs.appendAssumeCapacity(try self.useVReg(aid));
        }
        try self.out.vfunc.addEdge(self.gpa, mb, MBlockId.fromIndex(target.index()), vargs.items);
    }

    fn selectInst(self: *Ctx, mb: MBlockId, iid: InstId, ret2_id: InstId) IselError!void {
        const inst = self.func.instConst(iid);
        const gpa = self.gpa;
        const vf = &self.out.vfunc;

        switch (self.plans[iid.index()]) {
            .none => {},

            .load_idx => |p| {
                const dst = try self.defVReg(iid);
                const base = try self.useVReg(p.base);
                const index = try self.useVReg(p.index);
                const idx: u32 = @intCast(self.out.mem_idx_ops.items.len);
                try self.out.mem_idx_ops.append(gpa, .{
                    .ty = p.load_ty,
                    .extend = p.extend,
                    .scaled = p.scaled,
                    .sign_ext = p.sign_ext,
                    .is_fp_half = self.fp_half_inst[iid.index()],
                    .flags = p.flags,
                });
                const vid = try vf.appendInst(gpa, mb, @backingInt(A64Op.load_idx), &.{
                    .{ .vreg = dst, .kind = .def },
                    .{ .vreg = base, .kind = .use },
                    .{ .vreg = index, .kind = .use },
                }, .{});
                vf.insts.items[vid.index()].payload = idx;
                return;
            },

            .store_idx => |p| {
                const base = try self.useVReg(p.base);
                const index = try self.useVReg(p.index);
                const val = try self.useVReg(p.val);
                const idx: u32 = @intCast(self.out.mem_idx_ops.items.len);
                try self.out.mem_idx_ops.append(gpa, .{
                    .ty = p.val_ty,
                    .extend = p.extend,
                    .scaled = p.scaled,
                    .sign_ext = false,
                    .is_fp_half = self.fp_half_inst[p.val.index()],
                    .flags = p.flags,
                });
                const vid = try vf.appendInst(gpa, mb, @backingInt(A64Op.store_idx), &.{
                    .{ .vreg = base, .kind = .use },
                    .{ .vreg = index, .kind = .use },
                    .{ .vreg = val, .kind = .use },
                }, .{});
                vf.insts.items[vid.index()].payload = idx;
                return;
            },

            .load_sym => |p| {
                const dst = try self.defVReg(iid);
                const idx: u32 = @intCast(self.out.mem_sym_ops.items.len);
                try self.out.mem_sym_ops.append(gpa, .{
                    .sym = p.sym,
                    .ty = p.load_ty,
                    .sign_ext = p.sign_ext,
                    .is_fp_half = self.fp_half_inst[iid.index()],
                    .flags = p.flags,
                });
                const vid = try vf.appendInst(gpa, mb, @backingInt(A64Op.load_sym), &.{
                    .{ .vreg = dst, .kind = .def },
                }, .{});
                vf.insts.items[vid.index()].payload = idx;
                return;
            },

            .store_sym => |p| {
                const val = try self.useVReg(p.val);
                const idx: u32 = @intCast(self.out.mem_sym_ops.items.len);
                try self.out.mem_sym_ops.append(gpa, .{
                    .sym = p.sym,
                    .ty = p.val_ty,
                    .sign_ext = false,
                    .is_fp_half = self.fp_half_inst[p.val.index()],
                    .flags = p.flags,
                });
                const vid = try vf.appendInst(gpa, mb, @backingInt(A64Op.store_sym), &.{
                    .{ .vreg = val, .kind = .use },
                }, .{});
                vf.insts.items[vid.index()].payload = idx;
                return;
            },

            .load_sext => |p| {
                const dst = try self.defVReg(iid);
                const base = try self.useVReg(p.ptr);
                const idx: u32 = @intCast(self.out.mem_ops.items.len);
                try self.out.mem_ops.append(gpa, .{
                    .off = p.off,
                    .ty = p.load_ty,
                    .flags = p.flags,
                    .sign_ext = true,
                    .barrier_before = self.takeCompilerBarrier(),
                });
                const vid = try vf.appendInst(gpa, mb, @backingInt(A64Op.load), &.{
                    .{ .vreg = dst, .kind = .def },
                    .{ .vreg = base, .kind = .use },
                }, .{});
                vf.insts.items[vid.index()].payload = idx;
                return;
            },

            .add_sub_imm => |p| {
                const dst = try self.defVReg(iid);
                const lhs = try self.useVReg(p.lhs);
                const op: A64Op = if (p.is_sub) .sub_imm else .add_imm;
                const vid = try vf.appendInst(gpa, mb, @backingInt(op), &.{
                    .{ .vreg = dst, .kind = .def },
                    .{ .vreg = lhs, .kind = .use },
                }, .{ .flags = .{ .is_hoistable = true } });
                vf.insts.items[vid.index()].payload = (@as(u32, @intFromBool(p.shift12)) << 12) | p.imm12;
                return;
            },

            .shifted_alu => |p| {
                const dst = try self.defVReg(iid);
                const lhs = try self.useVReg(p.lhs);
                const rhs = try self.useVReg(p.rhs);
                const vid = try vf.appendInst(gpa, mb, @backingInt(p.op), &.{
                    .{ .vreg = dst, .kind = .def },
                    .{ .vreg = lhs, .kind = .use },
                    .{ .vreg = rhs, .kind = .use },
                }, .{ .flags = .{ .is_hoistable = true } });
                vf.insts.items[vid.index()].payload = packShift(p.shift_op, p.shift_amt);
                return;
            },

            .logic_imm => |p| {
                const dst = try self.defVReg(iid);
                const lhs = try self.useVReg(p.lhs);
                const vid = try vf.appendInst(gpa, mb, @backingInt(p.op), &.{
                    .{ .vreg = dst, .kind = .def },
                    .{ .vreg = lhs, .kind = .use },
                }, .{ .flags = .{ .is_hoistable = true } });
                vf.insts.items[vid.index()].payload = p.bitmask;
                return;
            },

            .shift_imm => |p| {
                const dst = try self.defVReg(iid);
                const lhs = try self.useVReg(p.lhs);
                const vid = try vf.appendInst(gpa, mb, @backingInt(p.op), &.{
                    .{ .vreg = dst, .kind = .def },
                    .{ .vreg = lhs, .kind = .use },
                }, .{ .flags = .{ .is_hoistable = true } });
                vf.insts.items[vid.index()].payload = p.amt;
                return;
            },

            .bitfield => |p| {
                const dst = try self.defVReg(iid);
                const src = try self.useVReg(p.src);
                const vid = try vf.appendInst(gpa, mb, @backingInt(p.op), &.{
                    .{ .vreg = dst, .kind = .def },
                    .{ .vreg = src, .kind = .use },
                }, .{ .flags = .{ .is_hoistable = true } });
                vf.insts.items[vid.index()].payload = (@as(u32, p.immr) << 6) | p.imms;
                return;
            },

            .bfi => |p| {
                const dst = try self.defVReg(iid);
                const dst_in = try self.useVReg(p.dst_in);
                const src = try self.useVReg(p.src);
                // `BFM Rd, Rn, #immr, #imms` updates `Rd` in place; tie def to `dst_in` (`ops[1]`).
                const vid = try vf.appendInst(gpa, mb, @backingInt(A64Op.bfi), &.{
                    .{ .vreg = dst, .kind = .def, .constraint = .{ .tied = 1 } },
                    .{ .vreg = dst_in, .kind = .use },
                    .{ .vreg = src, .kind = .use },
                }, .{ .flags = .{ .is_hoistable = true } });
                vf.insts.items[vid.index()].payload = (@as(u32, p.immr) << 6) | p.imms;
                return;
            },

            .extr => |p| {
                const dst = try self.defVReg(iid);
                const hi = try self.useVReg(p.hi);
                const lo = try self.useVReg(p.lo);
                const vid = try vf.appendInst(gpa, mb, @backingInt(A64Op.extr), &.{
                    .{ .vreg = dst, .kind = .def },
                    .{ .vreg = hi, .kind = .use },
                    .{ .vreg = lo, .kind = .use },
                }, .{ .flags = .{ .is_hoistable = true } });
                vf.insts.items[vid.index()].payload = p.lsb;
                return;
            },

            .mul_acc => |p| {
                const dst = try self.defVReg(iid);
                const a_vr = try self.useVReg(p.a);
                const b_vr = try self.useVReg(p.b);
                if (p.c == .none) {
                    const vid = try vf.appendInst(gpa, mb, @backingInt(p.op), &.{
                        .{ .vreg = dst, .kind = .def },
                        .{ .vreg = a_vr, .kind = .use },
                        .{ .vreg = b_vr, .kind = .use },
                    }, .{ .flags = .{ .is_hoistable = true } });
                    vf.insts.items[vid.index()].payload = 1; // accumulator = zero register
                } else {
                    const c_vr = try self.useVReg(p.c);
                    const vid = try vf.appendInst(gpa, mb, @backingInt(p.op), &.{
                        .{ .vreg = dst, .kind = .def },
                        .{ .vreg = a_vr, .kind = .use },
                        .{ .vreg = b_vr, .kind = .use },
                        .{ .vreg = c_vr, .kind = .use },
                    }, .{ .flags = .{ .is_hoistable = true } });
                    vf.insts.items[vid.index()].payload = 0;
                }
                return;
            },

            .icmp_plan => |m| {
                const dst = try self.defVReg(iid);
                const lhs = try self.useVReg(m.lhs);
                if (m.is_imm) {
                    const idx: u32 = @intCast(self.out.cmp_imms.items.len);
                    try self.out.cmp_imms.append(gpa, .{
                        .cond = m.cond,
                        .ty = m.cmp_ty,
                        .imm = m.imm12,
                        .shift12 = m.shift12,
                        .is_cmn = m.is_cmn,
                        .is_tst = m.is_tst,
                        .bitmask = m.bitmask,
                    });
                    const vid = try vf.appendInst(gpa, mb, @backingInt(A64Op.icmp_imm), &.{
                        .{ .vreg = dst, .kind = .def },
                        .{ .vreg = lhs, .kind = .use },
                    }, .{ .flags = .{ .is_hoistable = true } });
                    vf.insts.items[vid.index()].payload = idx;
                } else {
                    const rhs = try self.useVReg(m.rhs);
                    const idx: u32 = @intCast(self.out.cmps.items.len);
                    try self.out.cmps.append(gpa, .{
                        .cond = m.cond,
                        .ty = m.cmp_ty,
                        .shift_op = m.shift_op,
                        .shift_amt = m.shift_amt,
                        .is_tst = m.is_tst,
                    });
                    const vid = try vf.appendInst(gpa, mb, @backingInt(A64Op.icmp), &.{
                        .{ .vreg = dst, .kind = .def },
                        .{ .vreg = lhs, .kind = .use },
                        .{ .vreg = rhs, .kind = .use },
                    }, .{ .flags = .{ .is_hoistable = true } });
                    vf.insts.items[vid.index()].payload = idx;
                }
                return;
            },

            .fcmp_zero => |p| {
                const dst = try self.defVReg(iid);
                const lhs = try self.useVReg(p.lhs);
                const idx: u32 = @intCast(self.out.fcmps.items.len);
                try self.out.fcmps.append(gpa, .{
                    .cond = p.cond,
                    .ty = p.cmp_ty,
                    .rhs_zero = true,
                });
                const vid = try vf.appendInst(gpa, mb, @backingInt(A64Op.fcmp), &.{
                    .{ .vreg = dst, .kind = .def },
                    .{ .vreg = lhs, .kind = .use },
                }, .{ .flags = .{ .is_hoistable = true } });
                vf.insts.items[vid.index()].payload = idx;
                return;
            },

            .br_tbz => |p| {
                const br = self.func.getBrIf(inst.data.br_if.payload);
                const then_mb = MBlockId.fromIndex(br.then_bb.index());
                const else_mb = MBlockId.fromIndex(br.else_bb.index());
                const val_vr = try self.useVReg(p.val);
                const idx: u32 = @intCast(self.out.br_tbz_ops.items.len);
                try self.out.br_tbz_ops.append(gpa, .{
                    .bit = p.bit,
                    .branch_if_set = p.branch_if_set,
                    .then_bb = then_mb,
                    .else_bb = else_mb,
                });
                const vid = try vf.appendInst(gpa, mb, @backingInt(A64Op.br_tbz), &.{
                    .{ .vreg = val_vr, .kind = .use },
                }, .{ .flags = .{ .is_terminator = true } });
                vf.insts.items[vid.index()].payload = idx;
                try self.addEdgeFromRange(mb, br.then_bb, br.then_args);
                try self.addEdgeFromRange(mb, br.else_bb, br.else_args);
                return;
            },

            .br_cmp_plan => |m| {
                const br = self.func.getBrIf(inst.data.br_if.payload);
                const then_mb = MBlockId.fromIndex(br.then_bb.index());
                const else_mb = MBlockId.fromIndex(br.else_bb.index());
                const lhs = try self.useVReg(m.lhs);
                if (m.is_imm) {
                    const idx: u32 = @intCast(self.out.br_cmp_imms.items.len);
                    try self.out.br_cmp_imms.append(gpa, .{
                        .cond = m.cond,
                        .ty = m.cmp_ty,
                        .imm = m.imm12,
                        .shift12 = m.shift12,
                        .is_cmn = m.is_cmn,
                        .is_tst = m.is_tst,
                        .bitmask = m.bitmask,
                        .then_bb = then_mb,
                        .else_bb = else_mb,
                    });
                    const vid = try vf.appendInst(gpa, mb, @backingInt(A64Op.br_cmp_imm), &.{
                        .{ .vreg = lhs, .kind = .use },
                    }, .{ .flags = .{ .is_terminator = true } });
                    vf.insts.items[vid.index()].payload = idx;
                } else {
                    const rhs = try self.useVReg(m.rhs);
                    const idx: u32 = @intCast(self.out.br_cmps.items.len);
                    try self.out.br_cmps.append(gpa, .{
                        .cond = m.cond,
                        .ty = m.cmp_ty,
                        .shift_op = m.shift_op,
                        .shift_amt = m.shift_amt,
                        .is_tst = m.is_tst,
                        .then_bb = then_mb,
                        .else_bb = else_mb,
                    });
                    const vid = try vf.appendInst(gpa, mb, @backingInt(A64Op.br_cmp), &.{
                        .{ .vreg = lhs, .kind = .use },
                        .{ .vreg = rhs, .kind = .use },
                    }, .{ .flags = .{ .is_terminator = true } });
                    vf.insts.items[vid.index()].payload = idx;
                }
                try self.addEdgeFromRange(mb, br.then_bb, br.then_args);
                try self.addEdgeFromRange(mb, br.else_bb, br.else_args);
                return;
            },

            .br_fcmp_plan => |p| {
                const br = self.func.getBrIf(inst.data.br_if.payload);
                const then_mb = MBlockId.fromIndex(br.then_bb.index());
                const else_mb = MBlockId.fromIndex(br.else_bb.index());
                const lhs = try self.useVReg(p.lhs);
                const idx: u32 = @intCast(self.out.br_fcmps.items.len);
                try self.out.br_fcmps.append(gpa, .{
                    .cond = p.cond,
                    .ty = p.cmp_ty,
                    .rhs_zero = p.rhs_zero,
                    .then_bb = then_mb,
                    .else_bb = else_mb,
                });
                const vid = if (p.rhs_zero)
                    try vf.appendInst(gpa, mb, @backingInt(A64Op.br_fcmp), &.{
                        .{ .vreg = lhs, .kind = .use },
                    }, .{ .flags = .{ .is_terminator = true } })
                else blk: {
                    const rhs = try self.useVReg(p.rhs);
                    break :blk try vf.appendInst(gpa, mb, @backingInt(A64Op.br_fcmp), &.{
                        .{ .vreg = lhs, .kind = .use },
                        .{ .vreg = rhs, .kind = .use },
                    }, .{ .flags = .{ .is_terminator = true } });
                };
                vf.insts.items[vid.index()].payload = idx;
                try self.addEdgeFromRange(mb, br.then_bb, br.then_args);
                try self.addEdgeFromRange(mb, br.else_bb, br.else_args);
                return;
            },

            .select_ext_plan => |p| {
                const dst = try self.defVReg(iid);
                var ops_buf: [5]Operand = undefined;
                var nops: usize = 0;
                ops_buf[nops] = .{ .vreg = dst, .kind = .def };
                nops += 1;
                ops_buf[nops] = .{ .vreg = try self.useVReg(p.cond_a), .kind = .use };
                nops += 1;
                if (p.cond_kind == .cmp_reg) {
                    ops_buf[nops] = .{ .vreg = try self.useVReg(p.cond_b), .kind = .use };
                    nops += 1;
                }
                if (!p.t_zero) {
                    ops_buf[nops] = .{ .vreg = try self.useVReg(p.t), .kind = .use };
                    nops += 1;
                }
                if (!p.f_zero) {
                    ops_buf[nops] = .{ .vreg = try self.useVReg(p.f), .kind = .use };
                    nops += 1;
                }
                const idx: u32 = @intCast(self.out.select_exts.items.len);
                try self.out.select_exts.append(gpa, .{
                    .cond_kind = p.cond_kind,
                    .csel_op = p.csel_op,
                    .cond = p.cond,
                    .cmp_ty = p.cmp_ty,
                    .imm12 = p.imm12,
                    .shift12 = p.shift12,
                    .is_cmn = p.is_cmn,
                    .is_tst = p.is_tst,
                    .bitmask = p.bitmask,
                    .shift_op = p.shift_op,
                    .shift_amt = p.shift_amt,
                    .t_zero = p.t_zero,
                    .f_zero = p.f_zero,
                });
                const vid = try vf.appendInst(gpa, mb, @backingInt(A64Op.select_ext), ops_buf[0..nops], .{
                    .flags = .{ .is_hoistable = true },
                });
                vf.insts.items[vid.index()].payload = idx;
                return;
            },

            .ccmp_plan => |p| {
                var ops_buf: [7]Operand = undefined;
                var nops: usize = 0;
                const is_br = (inst.op == .br_if);
                const is_sel = (inst.op == .select);
                if (!is_br) {
                    ops_buf[nops] = .{ .vreg = try self.defVReg(iid), .kind = .def };
                    nops += 1;
                }
                ops_buf[nops] = .{ .vreg = try self.useVReg(p.a1), .kind = .use };
                nops += 1;
                if (!p.payload.c1_is_imm) {
                    ops_buf[nops] = .{ .vreg = try self.useVReg(p.b1), .kind = .use };
                    nops += 1;
                }
                ops_buf[nops] = .{ .vreg = try self.useVReg(p.a2), .kind = .use };
                nops += 1;
                if (!p.payload.c2_is_imm) {
                    ops_buf[nops] = .{ .vreg = try self.useVReg(p.b2), .kind = .use };
                    nops += 1;
                }
                if (is_sel) {
                    ops_buf[nops] = .{ .vreg = try self.useVReg(p.t), .kind = .use };
                    nops += 1;
                    ops_buf[nops] = .{ .vreg = try self.useVReg(p.f), .kind = .use };
                    nops += 1;
                }
                if (is_br) {
                    const br = self.func.getBrIf(inst.data.br_if.payload);
                    const then_mb = MBlockId.fromIndex(br.then_bb.index());
                    const else_mb = MBlockId.fromIndex(br.else_bb.index());
                    const idx: u32 = @intCast(self.out.br_ccmps.items.len);
                    try self.out.br_ccmps.append(gpa, .{
                        .ccmp = p.payload,
                        .then_bb = then_mb,
                        .else_bb = else_mb,
                    });
                    const vid = try vf.appendInst(gpa, mb, @backingInt(A64Op.br_ccmp), ops_buf[0..nops], .{
                        .flags = .{ .is_terminator = true },
                    });
                    vf.insts.items[vid.index()].payload = idx;
                    try self.addEdgeFromRange(mb, br.then_bb, br.then_args);
                    try self.addEdgeFromRange(mb, br.else_bb, br.else_args);
                } else {
                    const idx: u32 = @intCast(self.out.ccmps.items.len);
                    try self.out.ccmps.append(gpa, p.payload);
                    const op: A64Op = if (is_sel) .select_ccmp else .icmp_ccmp;
                    const vid = try vf.appendInst(gpa, mb, @backingInt(op), ops_buf[0..nops], .{
                        .flags = .{ .is_hoistable = true },
                    });
                    vf.insts.items[vid.index()].payload = idx;
                }
                return;
            },

            .add_sub_128 => |p| {
                const lo_vr = try self.defVReg(p.lo_id);
                const hi_vr = try self.defVReg(iid);
                const a_lo = try self.useVReg(p.a_lo);
                const b_lo = try self.useVReg(p.b_lo);
                const a_hi = try self.useVReg(p.a_hi);
                const op: A64Op = if (p.is_sub) .sub128 else .add128;
                // Emit both `lo_vr` and `hi_vr` as `.def` so regalloc can coalesce `lo` with `a_lo`
                // and `hi` with `a_hi` (yielding exact 2-insn `ADDS x0, x0, x2; ADC x1, x1, x3`);
                // `emit_mir` stages `lo` via `x17` if regalloc ever aliases `lo` with `a_hi`/`b_hi`.
                if (p.b_hi == .none) {
                    const vid = try vf.appendInst(gpa, mb, @backingInt(op), &.{
                        .{ .vreg = lo_vr, .kind = .def },
                        .{ .vreg = hi_vr, .kind = .def },
                        .{ .vreg = a_lo, .kind = .use },
                        .{ .vreg = b_lo, .kind = .use },
                        .{ .vreg = a_hi, .kind = .use },
                    }, .{ .flags = .{ .is_hoistable = true } });
                    vf.insts.items[vid.index()].payload = 1; // b_hi = xzr
                } else {
                    const b_hi = try self.useVReg(p.b_hi);
                    const vid = try vf.appendInst(gpa, mb, @backingInt(op), &.{
                        .{ .vreg = lo_vr, .kind = .def },
                        .{ .vreg = hi_vr, .kind = .def },
                        .{ .vreg = a_lo, .kind = .use },
                        .{ .vreg = b_lo, .kind = .use },
                        .{ .vreg = a_hi, .kind = .use },
                        .{ .vreg = b_hi, .kind = .use },
                    }, .{ .flags = .{ .is_hoistable = true } });
                    vf.insts.items[vid.index()].payload = 0;
                }
                return;
            },

            .cssc_abs => |p| {
                const dst = try self.defVReg(iid);
                const src = try self.useVReg(p.src);
                _ = try vf.appendInst(gpa, mb, @backingInt(A64Op.abs_gp), &.{
                    .{ .vreg = dst, .kind = .def },
                    .{ .vreg = src, .kind = .use },
                }, .{ .flags = .{ .is_hoistable = true } });
                return;
            },

            .cssc_minmax => |p| {
                const dst = try self.defVReg(iid);
                const lhs = try self.useVReg(p.lhs);
                if (p.is_imm) {
                    const vid = try vf.appendInst(gpa, mb, @backingInt(A64Op.minmax_gp_imm), &.{
                        .{ .vreg = dst, .kind = .def },
                        .{ .vreg = lhs, .kind = .use },
                    }, .{ .flags = .{ .is_hoistable = true } });
                    vf.insts.items[vid.index()].payload = (@as(u32, @backingInt(p.op)) << 8) | p.imm8;
                } else {
                    const rhs = try self.useVReg(p.rhs);
                    const vid = try vf.appendInst(gpa, mb, @backingInt(A64Op.minmax_gp), &.{
                        .{ .vreg = dst, .kind = .def },
                        .{ .vreg = lhs, .kind = .use },
                        .{ .vreg = rhs, .kind = .use },
                    }, .{ .flags = .{ .is_hoistable = true } });
                    vf.insts.items[vid.index()].payload = @backingInt(p.op);
                }
                return;
            },

            .vstore_trunc_plan => |p| {
                const vt = inst.data.vstore_trunc;
                if (self.func.instConst(vt.ptr).ty != .ptr or self.func.instConst(p.val).ty != .v128) return error.Unsupported;
                const base = try self.useVReg(vt.ptr);
                const val = try self.useVReg(p.val);
                const idx: u32 = @intCast(self.out.vstore_trunc_ops.items.len);
                try self.out.vstore_trunc_ops.append(gpa, .{
                    .src_elem = vt.src_elem,
                    .dst_elem = vt.dst_elem,
                    .mode = p.mode,
                    .flags = vt.flags,
                    .off = vt.off,
                });
                const vid = try vf.appendInst(gpa, mb, @backingInt(A64Op.vstore_trunc), &.{
                    .{ .vreg = base, .kind = .use },
                    .{ .vreg = val, .kind = .use },
                }, .{});
                vf.insts.items[vid.index()].payload = idx;
                return;
            },

            .vstore_trunc_pair_plan => |p| {
                const vt = inst.data.vstore_trunc;
                if (self.func.instConst(vt.ptr).ty != .ptr or
                    self.func.instConst(p.val_lo).ty != .v128 or
                    self.func.instConst(p.val_hi).ty != .v128)
                {
                    return error.Unsupported;
                }
                const base = try self.useVReg(vt.ptr);
                const val_lo = try self.useVReg(p.val_lo);
                const val_hi = try self.useVReg(p.val_hi);
                const idx: u32 = @intCast(self.out.vstore_trunc_ops.items.len);
                try self.out.vstore_trunc_ops.append(gpa, .{
                    .src_elem = vt.src_elem,
                    .dst_elem = vt.dst_elem,
                    .mode = p.mode,
                    .flags = vt.flags,
                    .off = p.off,
                });
                const vid = try vf.appendInst(gpa, mb, @backingInt(A64Op.vstore_trunc_pair), &.{
                    .{ .vreg = base, .kind = .use },
                    .{ .vreg = val_lo, .kind = .use },
                    .{ .vreg = val_hi, .kind = .use },
                }, .{});
                vf.insts.items[vid.index()].payload = idx;
                return;
            },

            .vsha3_eor3 => |p| {
                const dst = try self.defVReg(iid);
                const a_v = try self.useVReg(p.a);
                const b_v = try self.useVReg(p.b);
                const c_v = try self.useVReg(p.c);
                _ = try vf.appendInst(gpa, mb, @backingInt(A64Op.veor3), &.{
                    .{ .vreg = dst, .kind = .def },
                    .{ .vreg = a_v, .kind = .use },
                    .{ .vreg = b_v, .kind = .use },
                    .{ .vreg = c_v, .kind = .use },
                }, .{ .flags = .{ .is_hoistable = true } });
                return;
            },

            .vsha3_bcax => |p| {
                const dst = try self.defVReg(iid);
                const n_v = try self.useVReg(p.n);
                const m_v = try self.useVReg(p.m);
                const a_v = try self.useVReg(p.a);
                _ = try vf.appendInst(gpa, mb, @backingInt(A64Op.vbcax), &.{
                    .{ .vreg = dst, .kind = .def },
                    .{ .vreg = n_v, .kind = .use },
                    .{ .vreg = m_v, .kind = .use },
                    .{ .vreg = a_v, .kind = .use },
                }, .{ .flags = .{ .is_hoistable = true } });
                return;
            },

            .vsha3_xar => |p| {
                const dst = try self.defVReg(iid);
                const a_v = try self.useVReg(p.a);
                const b_v = try self.useVReg(p.b);
                const vid = try vf.appendInst(gpa, mb, @backingInt(A64Op.vxar), &.{
                    .{ .vreg = dst, .kind = .def },
                    .{ .vreg = a_v, .kind = .use },
                    .{ .vreg = b_v, .kind = .use },
                }, .{ .flags = .{ .is_hoistable = true } });
                vf.insts.items[vid.index()].payload = p.imm6;
                return;
            },

            .vsha3_rax1 => |p| {
                const dst = try self.defVReg(iid);
                const a_v = try self.useVReg(p.a);
                const b_v = try self.useVReg(p.b);
                _ = try vf.appendInst(gpa, mb, @backingInt(A64Op.vrax1), &.{
                    .{ .vreg = dst, .kind = .def },
                    .{ .vreg = a_v, .kind = .use },
                    .{ .vreg = b_v, .kind = .use },
                }, .{ .flags = .{ .is_hoistable = true } });
                return;
            },

            .f16_to_f32_fp => |p| {
                const dst = try self.defVReg(iid);
                const vec_v = try self.useVReg(p.vec);
                const vid = try vf.appendInst(gpa, mb, @backingInt(A64Op.f16_to_f32), &.{
                    .{ .vreg = dst, .kind = .def },
                    .{ .vreg = vec_v, .kind = .use },
                }, .{ .flags = .{ .is_hoistable = true } });
                vf.insts.items[vid.index()].payload = 1; // FP input (`Hn` direct `FCVT Sd, Hn`)
                return;
            },
        }

        switch (inst.op) {
            .block_param => unreachable,

            .iconst => {
                const dst = try self.defVReg(iid);
                const idx: u32 = @intCast(self.out.imms.items.len);
                try self.out.imms.append(gpa, eval.maskBits(inst.data.imm64, inst.ty.bitSize(self.func.target)));
                const vid = try vf.appendInst(gpa, mb, @backingInt(A64Op.mov_imm), &.{
                    .{ .vreg = dst, .kind = .def },
                }, .{ .flags = .{ .is_hoistable = true, .is_remat = true } });
                vf.insts.items[vid.index()].payload = idx;
            },

            .undef => {
                const dst = try self.defVReg(iid);
                if (inst.ty == .f32) {
                    const idx: u32 = @intCast(self.out.f32_consts.items.len);
                    try self.out.f32_consts.append(gpa, 0);
                    const vid = try vf.appendInst(gpa, mb, @backingInt(A64Op.fconst_f32), &.{
                        .{ .vreg = dst, .kind = .def },
                    }, .{ .flags = .{ .is_hoistable = true, .is_remat = true } });
                    vf.insts.items[vid.index()].payload = idx;
                } else if (inst.ty == .f64) {
                    const idx: u32 = @intCast(self.out.f64_consts.items.len);
                    try self.out.f64_consts.append(gpa, 0);
                    const vid = try vf.appendInst(gpa, mb, @backingInt(A64Op.fconst_f64), &.{
                        .{ .vreg = dst, .kind = .def },
                    }, .{ .flags = .{ .is_hoistable = true, .is_remat = true } });
                    vf.insts.items[vid.index()].payload = idx;
                } else if (inst.ty == .v128) {
                    _ = try vf.appendInst(gpa, mb, @backingInt(A64Op.vzero), &.{
                        .{ .vreg = dst, .kind = .def },
                    }, .{ .flags = .{ .is_hoistable = true, .is_remat = true } });
                } else {
                    const idx: u32 = @intCast(self.out.imms.items.len);
                    try self.out.imms.append(gpa, 0);
                    const vid = try vf.appendInst(gpa, mb, @backingInt(A64Op.mov_imm), &.{
                        .{ .vreg = dst, .kind = .def },
                    }, .{ .flags = .{ .is_hoistable = true, .is_remat = true } });
                    vf.insts.items[vid.index()].payload = idx;
                }
            },

            .fconst => {
                const dst = try self.defVReg(iid);
                if (inst.ty == .f32) {
                    const idx: u32 = @intCast(self.out.f32_consts.items.len);
                    try self.out.f32_consts.append(gpa, @truncate(inst.data.imm64));
                    const vid = try vf.appendInst(gpa, mb, @backingInt(A64Op.fconst_f32), &.{
                        .{ .vreg = dst, .kind = .def },
                    }, .{ .flags = .{ .is_hoistable = true, .is_remat = true } });
                    vf.insts.items[vid.index()].payload = idx;
                } else if (inst.ty == .f64) {
                    const idx: u32 = @intCast(self.out.f64_consts.items.len);
                    try self.out.f64_consts.append(gpa, inst.data.imm64);
                    const vid = try vf.appendInst(gpa, mb, @backingInt(A64Op.fconst_f64), &.{
                        .{ .vreg = dst, .kind = .def },
                    }, .{ .flags = .{ .is_hoistable = true, .is_remat = true } });
                    vf.insts.items[vid.index()].payload = idx;
                } else return error.Unsupported;
            },

            .stack_addr => {
                const slot_idx = inst.data.slot_off.slot.index();
                const slot_align = self.func.slots.items[slot_idx].alignment;
                if (slot_align > 32768 or (slot_align != 0 and !std.math.isPowerOfTwo(slot_align))) return error.Unsupported;
                self.out.slot_used[slot_idx] = true;
                const dst = try self.defVReg(iid);
                const idx: u32 = @intCast(self.out.slot_addrs.items.len);
                try self.out.slot_addrs.append(gpa, .{
                    .slot = inst.data.slot_off.slot,
                    .off = inst.data.slot_off.off,
                });
                const vid = try vf.appendInst(gpa, mb, @backingInt(A64Op.stack_addr), &.{
                    .{ .vreg = dst, .kind = .def },
                }, .{ .flags = .{ .is_hoistable = true, .is_remat = true } });
                vf.insts.items[vid.index()].payload = idx;
            },

            .arg_addr => {
                const dst = try self.defVReg(iid);
                const vid = try vf.appendInst(gpa, mb, @backingInt(A64Op.arg_addr), &.{
                    .{ .vreg = dst, .kind = .def },
                }, .{ .flags = .{ .is_hoistable = true, .is_remat = true } });
                vf.insts.items[vid.index()].payload = inst.data.param_index;
            },

            .call_arg_addr => {
                const dst = try self.defVReg(iid);
                const vid = try vf.appendInst(gpa, mb, @backingInt(A64Op.call_arg_addr), &.{
                    .{ .vreg = dst, .kind = .def },
                }, .{ .flags = .{ .is_hoistable = true, .is_remat = true } });
                vf.insts.items[vid.index()].payload = inst.data.param_index;
            },

            .ret_addr => {
                const dst = try self.defVReg(iid);
                _ = try vf.appendInst(gpa, mb, @backingInt(A64Op.ret_addr), &.{
                    .{ .vreg = dst, .kind = .def },
                }, .{ .flags = .{ .is_hoistable = true, .is_remat = true } });
            },

            .asm_barrier => {
                const src = try self.useVReg(inst.data.un.a);
                _ = try vf.appendInst(gpa, mb, @backingInt(A64Op.asm_barrier), &.{
                    .{ .vreg = src, .kind = .use },
                }, .{});
            },

            .compiler_barrier => {
                // Portable zero-cost bidirectional compiler memory barrier: enforced across
                // all IR optimization passes and emits zero machine instructions, while
                // flagging the next `MemPayload`-backed load/store in this block so
                // `emit_mir` never coalesces or reorders `LDP`/`STP` across the fence.
                self.saw_compiler_barrier = true;
            },

            .a64_isb => {
                _ = try vf.appendInst(gpa, mb, @backingInt(A64Op.a64_isb), &.{}, .{});
            },

            .a64_xpaclri => {
                if (inst.ty != .i64 and inst.ty != .ptr) return error.Unsupported;
                const dst = try self.defVReg(iid);
                const src = try self.useVReg(inst.data.un.a);
                _ = try vf.appendInst(gpa, mb, @backingInt(A64Op.a64_xpaclri), &.{
                    .{ .vreg = dst, .kind = .def },
                    .{ .vreg = src, .kind = .use },
                }, .{ .flags = .{ .is_hoistable = true } });
            },

            .a64_capture_context => {
                if (self.func.instConst(inst.data.un.a).ty != .ptr) return error.Unsupported;
                const base = try self.useVReg(inst.data.un.a);
                _ = try vf.appendInst(gpa, mb, @backingInt(A64Op.a64_capture_context), &.{
                    .{ .vreg = base, .kind = .use },
                }, .{});
            },

            .a64_aesmc, .a64_aesimc => {
                if (inst.ty != .v128) return error.Unsupported;
                const a64_op: A64Op = if (inst.op == .a64_aesmc) .a64_aesmc else .a64_aesimc;
                const dst = try self.defVReg(iid);
                const a = try self.useVReg(inst.data.un.a);
                _ = try vf.appendInst(gpa, mb, @backingInt(a64_op), &.{
                    .{ .vreg = dst, .kind = .def },
                    .{ .vreg = a, .kind = .use },
                }, .{ .flags = .{ .is_hoistable = true } });
            },

            .a64_sha256su0, .a64_aese, .a64_aesd => {
                if (inst.ty != .v128) return error.Unsupported;
                const a64_op: A64Op = switch (inst.op) {
                    .a64_sha256su0 => .a64_sha256su0,
                    .a64_aese => .a64_aese,
                    .a64_aesd => .a64_aesd,
                    else => unreachable,
                };
                const dst = try self.defVReg(iid);
                const a = try self.useVReg(inst.data.bin.a);
                const b = try self.useVReg(inst.data.bin.b);
                // ARMv8 crypto RMW ops overwrite `Vd` in place; tie `def` to `use[0]` (`a`)
                // so regalloc coalesces in-place instead of emitting redundant `orr` moves.
                _ = try vf.appendInst(gpa, mb, @backingInt(a64_op), &.{
                    .{ .vreg = dst, .kind = .def, .constraint = .{ .tied = 1 } },
                    .{ .vreg = a, .kind = .use },
                    .{ .vreg = b, .kind = .use },
                }, .{ .flags = .{ .is_hoistable = true } });
            },

            .a64_pmull, .a64_pmull2, .a64_tbl, .a64_ext12 => {
                if (inst.ty != .v128) return error.Unsupported;
                const a64_op: A64Op = switch (inst.op) {
                    .a64_pmull => .a64_pmull,
                    .a64_pmull2 => .a64_pmull2,
                    .a64_tbl => .a64_tbl,
                    .a64_ext12 => .a64_ext12,
                    else => unreachable,
                };
                const dst = try self.defVReg(iid);
                const a = try self.useVReg(inst.data.bin.a);
                const b = try self.useVReg(inst.data.bin.b);
                _ = try vf.appendInst(gpa, mb, @backingInt(a64_op), &.{
                    .{ .vreg = dst, .kind = .def },
                    .{ .vreg = a, .kind = .use },
                    .{ .vreg = b, .kind = .use },
                }, .{ .flags = .{ .is_hoistable = true } });
            },

            .a64_sha256su1, .a64_sha256h, .a64_sha256h2 => {
                if (inst.ty != .v128) return error.Unsupported;
                const a64_op: A64Op = switch (inst.op) {
                    .a64_sha256su1 => .a64_sha256su1,
                    .a64_sha256h => .a64_sha256h,
                    .a64_sha256h2 => .a64_sha256h2,
                    else => unreachable,
                };
                const dst = try self.defVReg(iid);
                const a = try self.useVReg(inst.data.fma.a);
                const b = try self.useVReg(inst.data.fma.b);
                const c = try self.useVReg(inst.data.fma.c);
                // ARMv8 SHA-256 3-operand ops overwrite `Vd`/`Qd` in place; tie `def` to
                // `use[0]` (`a`) so regalloc eliminates redundant `orr` moves per round.
                _ = try vf.appendInst(gpa, mb, @backingInt(a64_op), &.{
                    .{ .vreg = dst, .kind = .def, .constraint = .{ .tied = 1 } },
                    .{ .vreg = a, .kind = .use },
                    .{ .vreg = b, .kind = .use },
                    .{ .vreg = c, .kind = .use },
                }, .{ .flags = .{ .is_hoistable = true } });
            },

            .sym_addr => {
                if (inst.data.sym.kind != .nav and inst.data.sym.kind != .uav and inst.data.sym.kind != .lazy_sym) return error.Unsupported;
                const dst = try self.defVReg(iid);
                const idx: u32 = @intCast(self.out.syms.items.len);
                try self.out.syms.append(gpa, .{
                    .kind = inst.data.sym.kind,
                    .id = inst.data.sym.id,
                    .is_extern = inst.data.sym.is_extern,
                });
                const vid = try vf.appendInst(gpa, mb, @backingInt(A64Op.sym_addr), &.{
                    .{ .vreg = dst, .kind = .def },
                }, .{ .flags = .{ .is_hoistable = true, .is_remat = true } });
                vf.insts.items[vid.index()].payload = idx;
            },

            .tls_addr => {
                if (inst.data.sym.kind != .nav) return error.Unsupported;
                self.out.has_calls = true;
                const dst = try self.defVReg(iid);
                const idx: u32 = @intCast(self.out.syms.items.len);
                try self.out.syms.append(gpa, .{
                    .kind = inst.data.sym.kind,
                    .id = inst.data.sym.id,
                    .is_extern = inst.data.sym.is_extern,
                });
                const vid = try vf.appendInst(gpa, mb, @backingInt(A64Op.tls_addr), &.{
                    .{ .vreg = dst, .kind = .def, .constraint = .{ .fixed = a64_target.gp.x0 } },
                }, .{ .flags = .{ .is_call = true } });
                const vi = &vf.insts.items[vid.index()];
                vi.payload = idx;
                vi.clobbers_gp = a64_target.call_clobbers_gp;
                vi.clobbers_fp = a64_target.call_clobbers_fp;
            },

            .load => {
                if (inst.data.load.flags.is_atomic) {
                    if ((!inst.ty.isInt() and inst.ty != .ptr) or inst.ty == .i1 or inst.ty == .i128) return error.Unsupported;
                    if (inst.data.load.flags.alignment() < inst.ty.byteSize(self.func.target)) return error.Unsupported;
                }
                if (scalarRegClass(inst.ty) == null) return error.Unsupported;
                const dst = try self.defVReg(iid);
                const base = try self.useVReg(inst.data.load.ptr);
                const idx: u32 = @intCast(self.out.mem_ops.items.len);
                try self.out.mem_ops.append(gpa, .{
                    .off = inst.data.load.off,
                    .ty = inst.ty,
                    .flags = inst.data.load.flags,
                    .is_fp_half = self.fp_half_inst[iid.index()],
                    .barrier_before = self.takeCompilerBarrier(),
                });
                const vid = try vf.appendInst(gpa, mb, @backingInt(A64Op.load), &.{
                    .{ .vreg = dst, .kind = .def },
                    .{ .vreg = base, .kind = .use },
                }, .{});
                vf.insts.items[vid.index()].payload = idx;
            },

            .store => {
                const val_ty = self.func.instConst(inst.data.store.val).ty;
                if (inst.data.store.flags.is_atomic) {
                    if ((!val_ty.isInt() and val_ty != .ptr) or val_ty == .i1 or val_ty == .i128) return error.Unsupported;
                    if (inst.data.store.flags.alignment() < val_ty.byteSize(self.func.target)) return error.Unsupported;
                }
                if (scalarRegClass(val_ty) == null) return error.Unsupported;
                const base = try self.useVReg(inst.data.store.ptr);
                const val = try self.useVReg(inst.data.store.val);
                const idx: u32 = @intCast(self.out.mem_ops.items.len);
                try self.out.mem_ops.append(gpa, .{
                    .off = inst.data.store.off,
                    .ty = val_ty,
                    .flags = inst.data.store.flags,
                    .is_fp_half = self.fp_half_inst[inst.data.store.val.index()],
                    .barrier_before = self.takeCompilerBarrier(),
                });
                const vid = try vf.appendInst(gpa, mb, @backingInt(A64Op.store), &.{
                    .{ .vreg = base, .kind = .use },
                    .{ .vreg = val, .kind = .use },
                }, .{});
                vf.insts.items[vid.index()].payload = idx;
            },

            .memcpy, .memmove, .memset => {
                if (inst.data.mem_op.flags.is_atomic) return error.Unsupported;
                const len_inst = self.func.instConst(inst.data.mem_op.len);
                const const_len_u64: ?u64 = if (len_inst.op == .iconst) len_inst.data.imm64 else null;
                if (const_len_u64) |n| {
                    // Zero-byte copy/move/fill touches zero bytes and emits nothing.
                    if (n == 0) return;
                }
                const dst_vr = try self.useVReg(inst.data.mem_op.dst);
                const op: A64Op = switch (inst.op) {
                    .memcpy => .memcpy,
                    .memmove => .memmove,
                    .memset => .memset,
                    else => unreachable,
                };
                const small_limit: u64 = switch (inst.op) {
                    .memcpy, .memset => 64,
                    // With NEON, 4 Q-regs (`q30, q31, q16, q17`) buffer up to 64B before storing;
                    // without NEON, non-allocatable `x16, x17` buffer up to 16B safely.
                    .memmove => if (self.opts.has_neon) 64 else 16,
                    else => unreachable,
                };
                const small_const_len: ?u32 = if (const_len_u64) |n|
                    if (n <= small_limit) @intCast(n) else null
                else
                    null;

                const idx: u32 = @intCast(self.out.bulk_mem_ops.items.len);
                if (inst.op == .memset) {
                    const byte_inst = self.func.instConst(inst.data.mem_op.src_or_byte);
                    const const_byte: ?u8 = if (byte_inst.op == .iconst) @truncate(byte_inst.data.imm64) else null;
                    try self.out.bulk_mem_ops.append(gpa, .{
                        .const_len = small_const_len,
                        .const_byte = const_byte,
                    });
                    if (small_const_len != null) {
                        const vid = if (const_byte != null)
                            try vf.appendInst(gpa, mb, @backingInt(op), &.{
                                .{ .vreg = dst_vr, .kind = .use },
                            }, .{})
                        else blk: {
                            const byte_vr = try self.useVReg(inst.data.mem_op.src_or_byte);
                            break :blk try vf.appendInst(gpa, mb, @backingInt(op), &.{
                                .{ .vreg = dst_vr, .kind = .use },
                                .{ .vreg = byte_vr, .kind = .use },
                            }, .{});
                        };
                        vf.insts.items[vid.index()].payload = idx;
                    } else {
                        const len_vr = try self.useVReg(inst.data.mem_op.len);
                        const vid = if (const_byte != null)
                            try vf.appendInst(gpa, mb, @backingInt(op), &.{
                                .{ .vreg = dst_vr, .kind = .use },
                                .{ .vreg = len_vr, .kind = .use },
                            }, .{})
                        else blk: {
                            const byte_vr = try self.useVReg(inst.data.mem_op.src_or_byte);
                            break :blk try vf.appendInst(gpa, mb, @backingInt(op), &.{
                                .{ .vreg = dst_vr, .kind = .use },
                                .{ .vreg = byte_vr, .kind = .use },
                                .{ .vreg = len_vr, .kind = .use },
                            }, .{});
                        };
                        const vi = &vf.insts.items[vid.index()];
                        vi.payload = idx;
                        // Clobber `x9, x10, x11` as emitter-owned loop temporaries.
                        vi.clobbers_gp = a64_target.gp.x9.mask() | a64_target.gp.x10.mask() | a64_target.gp.x11.mask();
                    }
                } else {
                    const src_vr = try self.useVReg(inst.data.mem_op.src_or_byte);
                    try self.out.bulk_mem_ops.append(gpa, .{
                        .const_len = small_const_len,
                        .const_byte = null,
                    });
                    if (small_const_len) |n| {
                        const vid = try vf.appendInst(gpa, mb, @backingInt(op), &.{
                            .{ .vreg = dst_vr, .kind = .use },
                            .{ .vreg = src_vr, .kind = .use },
                        }, .{});
                        const vi = &vf.insts.items[vid.index()];
                        vi.payload = idx;
                        // Overlap-safe 33..64B `memmove` buffers chunks 3..4 in caller-saved
                        // `q16, q17` alongside scratch `q30, q31` before emitting any stores.
                        if (inst.op == .memmove and self.opts.has_neon and n > 32) {
                            vi.clobbers_fp = a64_target.fp.v16.mask() | a64_target.fp.v17.mask();
                        }
                    } else {
                        const len_vr = try self.useVReg(inst.data.mem_op.len);
                        const vid = try vf.appendInst(gpa, mb, @backingInt(op), &.{
                            .{ .vreg = dst_vr, .kind = .use },
                            .{ .vreg = src_vr, .kind = .use },
                            .{ .vreg = len_vr, .kind = .use },
                        }, .{});
                        const vi = &vf.insts.items[vid.index()];
                        vi.payload = idx;
                        // Clobber `x9, x10, x11` as emitter-owned loop temporaries.
                        vi.clobbers_gp = a64_target.gp.x9.mask() | a64_target.gp.x10.mask() | a64_target.gp.x11.mask();
                    }
                }
            },

            .atomic_rmw => {
                const at = inst.data.atomic_rmw;
                switch (inst.ty) {
                    .i8, .i16, .i32, .i64 => {},
                    .ptr => if (at.op != .xchg) return error.Unsupported,
                    else => return error.Unsupported,
                }
                if (!at.flags.is_atomic) return error.Unsupported;
                if (at.flags.alignment() < inst.ty.byteSize(self.func.target)) return error.Unsupported;
                const dst = try self.defVReg(iid);
                const ptr_vr = try self.useVReg(at.ptr);
                const val_vr = try self.useVReg(at.val);
                const idx: u32 = @intCast(self.out.atomic_rmw_ops.items.len);
                try self.out.atomic_rmw_ops.append(gpa, .{
                    .op = at.op,
                    .ty = inst.ty,
                    .flags = at.flags,
                });
                const vid = if (usesLseAtomicRmw(self.opts, at.op))
                    // ARMv8.1-A LSE (`LDADD*`/`LDCLR*`/`LDSET*`/`LDEOR*`/`LDSMAX*`/`SWP*`):
                    // single instruction with zero fixed-register shuffle overhead.
                    try vf.appendInst(gpa, mb, @backingInt(A64Op.atomic_rmw), &.{
                        .{ .vreg = dst, .kind = .def },
                        .{ .vreg = ptr_vr, .kind = .use },
                        .{ .vreg = val_vr, .kind = .use },
                    }, .{})
                else
                    // ARMv8.0-A LL/SC fallback (and `.bit_nand`): fix `dst=x0, ptr=x1, val=x2`
                    // so `ld(a)xr` cannot clobber `ptr` or `val` across retries.
                    try vf.appendInst(gpa, mb, @backingInt(A64Op.atomic_rmw), &.{
                        .{ .vreg = dst, .kind = .def, .constraint = .{ .fixed = a64_target.gp.x0 } },
                        .{ .vreg = ptr_vr, .kind = .use, .constraint = .{ .fixed = a64_target.gp.x1 } },
                        .{ .vreg = val_vr, .kind = .use, .constraint = .{ .fixed = a64_target.gp.x2 } },
                    }, .{});
                vf.insts.items[vid.index()].payload = idx;
            },

            .atomic_cmpxchg => {
                const cx = inst.data.atomic_cmpxchg;
                switch (inst.ty) {
                    .i8, .i16, .i32, .i64, .ptr => {},
                    else => return error.Unsupported,
                }
                if (!cx.flags.is_atomic) return error.Unsupported;
                if (cx.flags.alignment() < inst.ty.byteSize(self.func.target)) return error.Unsupported;
                const dst = try self.defVReg(iid);
                const ptr_vr = try self.useVReg(cx.ptr);
                const exp_vr = try self.useVReg(cx.expected);
                const new_vr = try self.useVReg(cx.new_val);
                const idx: u32 = @intCast(self.out.atomic_cmpxchg_ops.items.len);
                try self.out.atomic_cmpxchg_ops.append(gpa, .{
                    .is_weak = cx.is_weak,
                    .ty = inst.ty,
                    .flags = cx.flags,
                });
                const vid = if (self.opts.has_lse)
                    // ARMv8.1-A LSE `CAS{B,H,}{,A,L,AL} Xs, Xt, [Xn]` overwrites `Xs`
                    // (expected) with the previous memory value; tie `dst` to `expected` (`ops[2]`)
                    // so regalloc uses any free GP register with zero fixed `x0..x3` shuffles.
                    try vf.appendInst(gpa, mb, @backingInt(A64Op.atomic_cmpxchg), &.{
                        .{ .vreg = dst, .kind = .def, .constraint = .{ .tied = 2 } },
                        .{ .vreg = ptr_vr, .kind = .use },
                        .{ .vreg = exp_vr, .kind = .use },
                        .{ .vreg = new_vr, .kind = .use },
                    }, .{})
                else
                    // ARMv8.0-A LL/SC fallback: fix `dst=x0, ptr=x1, expected=x2, new_val=x3`
                    // so `ld(a)xr` never clobbers inputs across retries.
                    try vf.appendInst(gpa, mb, @backingInt(A64Op.atomic_cmpxchg), &.{
                        .{ .vreg = dst, .kind = .def, .constraint = .{ .fixed = a64_target.gp.x0 } },
                        .{ .vreg = ptr_vr, .kind = .use, .constraint = .{ .fixed = a64_target.gp.x1 } },
                        .{ .vreg = exp_vr, .kind = .use, .constraint = .{ .fixed = a64_target.gp.x2 } },
                        .{ .vreg = new_vr, .kind = .use, .constraint = .{ .fixed = a64_target.gp.x3 } },
                    }, .{});
                vf.insts.items[vid.index()].payload = idx;
            },

            .add, .ptr_add => {
                const dst = try self.defVReg(iid);
                const lhs = try self.useVReg(inst.data.bin.a);
                const rhs = try self.useVReg(inst.data.bin.b);
                _ = try vf.appendInst(gpa, mb, @backingInt(A64Op.add), &.{
                    .{ .vreg = dst, .kind = .def },
                    .{ .vreg = lhs, .kind = .use },
                    .{ .vreg = rhs, .kind = .use },
                }, .{ .flags = .{ .is_hoistable = true } });
            },

            .sub => {
                const dst = try self.defVReg(iid);
                const lhs = try self.useVReg(inst.data.bin.a);
                const rhs = try self.useVReg(inst.data.bin.b);
                _ = try vf.appendInst(gpa, mb, @backingInt(A64Op.sub), &.{
                    .{ .vreg = dst, .kind = .def },
                    .{ .vreg = lhs, .kind = .use },
                    .{ .vreg = rhs, .kind = .use },
                }, .{ .flags = .{ .is_hoistable = true } });
            },

            .mul, .mul_hi_u, .mul_hi_s, .bit_and, .bit_or, .bit_xor => {
                if ((inst.op == .mul_hi_u or inst.op == .mul_hi_s) and inst.ty != .i64) return error.Unsupported;
                const dst = try self.defVReg(iid);
                const lhs = try self.useVReg(inst.data.bin.a);
                const rhs = try self.useVReg(inst.data.bin.b);
                const op: A64Op = switch (inst.op) {
                    .mul => .mul,
                    .mul_hi_u => .mul_hi_u,
                    .mul_hi_s => .mul_hi_s,
                    .bit_and => .bit_and,
                    .bit_or => .bit_or,
                    .bit_xor => .bit_xor,
                    else => unreachable,
                };
                _ = try vf.appendInst(gpa, mb, @backingInt(op), &.{
                    .{ .vreg = dst, .kind = .def },
                    .{ .vreg = lhs, .kind = .use },
                    .{ .vreg = rhs, .kind = .use },
                }, .{ .flags = .{ .is_hoistable = true } });
            },

            .div_u, .div_s, .rem_u, .rem_s => {
                const dst = try self.defVReg(iid);
                const lhs = try self.useVReg(inst.data.bin.a);
                const rhs = try self.useVReg(inst.data.bin.b);
                const op: A64Op = switch (inst.op) {
                    .div_u => .div_u,
                    .div_s => .div_s,
                    .rem_u => .rem_u,
                    .rem_s => .rem_s,
                    else => unreachable,
                };
                const vid = try vf.appendInst(gpa, mb, @backingInt(op), &.{
                    .{ .vreg = dst, .kind = .def },
                    .{ .vreg = lhs, .kind = .use },
                    .{ .vreg = rhs, .kind = .use },
                }, .{});
                vf.insts.items[vid.index()].payload = @backingInt(inst.ty);
            },

            .shl, .shr_u, .shr_s => {
                const dst = try self.defVReg(iid);
                const lhs = try self.useVReg(inst.data.bin.a);
                const rhs = try self.useVReg(inst.data.bin.b);
                const op: A64Op = switch (inst.op) {
                    .shl => .shl,
                    .shr_u => .shr_u,
                    .shr_s => .shr_s,
                    else => unreachable,
                };
                const vid = try vf.appendInst(gpa, mb, @backingInt(op), &.{
                    .{ .vreg = dst, .kind = .def },
                    .{ .vreg = lhs, .kind = .use },
                    .{ .vreg = rhs, .kind = .use },
                }, .{ .flags = .{ .is_hoistable = true } });
                vf.insts.items[vid.index()].payload = @backingInt(inst.ty);
            },

            .rotl, .rotr => {
                if (inst.ty != .i32 and inst.ty != .i64 and inst.ty != .i8 and inst.ty != .i16) {
                    return error.Unsupported;
                }
                const dst = try self.defVReg(iid);
                const lhs = try self.useVReg(inst.data.bin.a);
                const rhs = try self.useVReg(inst.data.bin.b);
                const op: A64Op = if (inst.op == .rotl) .rotl else .rotr;
                const vid = try vf.appendInst(gpa, mb, @backingInt(op), &.{
                    .{ .vreg = dst, .kind = .def },
                    .{ .vreg = lhs, .kind = .use },
                    .{ .vreg = rhs, .kind = .use },
                }, .{ .flags = .{ .is_hoistable = true } });
                vf.insts.items[vid.index()].payload = @backingInt(inst.ty);
            },

            .clz, .ctz, .popcnt, .bswap, .bit_reverse, .neg, .bit_not => {
                const dst = try self.defVReg(iid);
                const src = try self.useVReg(inst.data.un.a);
                const op: A64Op = switch (inst.op) {
                    .clz => .clz,
                    .ctz => .ctz,
                    .popcnt => .popcnt,
                    .bswap => .bswap,
                    .bit_reverse => .bit_reverse,
                    .neg => .neg,
                    .bit_not => .bit_not,
                    else => unreachable,
                };
                const vid = try vf.appendInst(gpa, mb, @backingInt(op), &.{
                    .{ .vreg = dst, .kind = .def },
                    .{ .vreg = src, .kind = .use },
                }, .{ .flags = .{ .is_hoistable = true } });
                vf.insts.items[vid.index()].payload = @backingInt(inst.ty);
            },

            .fadd, .fsub, .fmul, .fdiv, .fmin, .fmax => {
                const dst = try self.defVReg(iid);
                const lhs = try self.useVReg(inst.data.bin.a);
                const rhs = try self.useVReg(inst.data.bin.b);
                const op: A64Op = switch (inst.op) {
                    .fadd => .fadd,
                    .fsub => .fsub,
                    .fmul => .fmul,
                    .fdiv => .fdiv,
                    .fmin => .fmin,
                    .fmax => .fmax,
                    else => unreachable,
                };
                _ = try vf.appendInst(gpa, mb, @backingInt(op), &.{
                    .{ .vreg = dst, .kind = .def },
                    .{ .vreg = lhs, .kind = .use },
                    .{ .vreg = rhs, .kind = .use },
                }, .{ .flags = .{ .is_hoistable = true } });
            },

            .fma => {
                const dst = try self.defVReg(iid);
                const a = try self.useVReg(inst.data.fma.a);
                const b = try self.useVReg(inst.data.fma.b);
                const c = try self.useVReg(inst.data.fma.c);
                _ = try vf.appendInst(gpa, mb, @backingInt(A64Op.fma), &.{
                    .{ .vreg = dst, .kind = .def },
                    .{ .vreg = a, .kind = .use },
                    .{ .vreg = b, .kind = .use },
                    .{ .vreg = c, .kind = .use },
                }, .{ .flags = .{ .is_hoistable = true } });
            },

            .fneg, .fabs, .fsqrt, .ffloor, .fceil, .ftrunc, .fround, .fround_even => {
                const dst = try self.defVReg(iid);
                const src = try self.useVReg(inst.data.un.a);
                const op: A64Op = switch (inst.op) {
                    .fneg => .fneg,
                    .fabs => .fabs,
                    .fsqrt => .fsqrt,
                    .ffloor => .frintm,
                    .fceil => .frintp,
                    .ftrunc => .frintz,
                    .fround => .frinta,
                    .fround_even => .frintn,
                    else => unreachable,
                };
                _ = try vf.appendInst(gpa, mb, @backingInt(op), &.{
                    .{ .vreg = dst, .kind = .def },
                    .{ .vreg = src, .kind = .use },
                }, .{ .flags = .{ .is_hoistable = true } });
            },

            .icmp => {
                const lhs_ty = self.func.instConst(inst.data.icmp.a).ty;
                if (scalarRegClass(lhs_ty) != .gp) return error.Unsupported;
                const dst = try self.defVReg(iid);
                const lhs = try self.useVReg(inst.data.icmp.a);
                const rhs = try self.useVReg(inst.data.icmp.b);
                const idx: u32 = @intCast(self.out.cmps.items.len);
                try self.out.cmps.append(gpa, .{
                    .cond = inst.data.icmp.cond,
                    .ty = lhs_ty,
                });
                const vid = try vf.appendInst(gpa, mb, @backingInt(A64Op.icmp), &.{
                    .{ .vreg = dst, .kind = .def },
                    .{ .vreg = lhs, .kind = .use },
                    .{ .vreg = rhs, .kind = .use },
                }, .{ .flags = .{ .is_hoistable = true } });
                vf.insts.items[vid.index()].payload = idx;
            },

            .fcmp => {
                const lhs_ty = self.func.instConst(inst.data.fcmp.a).ty;
                if (lhs_ty != .f32 and lhs_ty != .f64) return error.Unsupported;
                const dst = try self.defVReg(iid);
                const lhs = try self.useVReg(inst.data.fcmp.a);
                const rhs = try self.useVReg(inst.data.fcmp.b);
                const idx: u32 = @intCast(self.out.fcmps.items.len);
                try self.out.fcmps.append(gpa, .{
                    .cond = inst.data.fcmp.cond,
                    .ty = lhs_ty,
                });
                const vid = try vf.appendInst(gpa, mb, @backingInt(A64Op.fcmp), &.{
                    .{ .vreg = dst, .kind = .def },
                    .{ .vreg = lhs, .kind = .use },
                    .{ .vreg = rhs, .kind = .use },
                }, .{ .flags = .{ .is_hoistable = true } });
                vf.insts.items[vid.index()].payload = idx;
            },

            .select => {
                if (scalarRegClass(inst.ty) == null or inst.ty == .v128) return error.Unsupported;
                const dst = try self.defVReg(iid);
                const cond_vr = try self.useVReg(inst.data.select.cond);
                const t_vr = try self.useVReg(inst.data.select.t);
                const f_vr = try self.useVReg(inst.data.select.f);
                _ = try vf.appendInst(gpa, mb, @backingInt(A64Op.select), &.{
                    .{ .vreg = dst, .kind = .def },
                    .{ .vreg = cond_vr, .kind = .use },
                    .{ .vreg = t_vr, .kind = .use },
                    .{ .vreg = f_vr, .kind = .use },
                }, .{ .flags = .{ .is_hoistable = true } });
            },

            .zext,
            .sext,
            .trunc,
            .bitcast,
            .int_to_float_s,
            .int_to_float_u,
            .float_to_int_s,
            .float_to_int_u,
            .float_cast,
            .ptr_to_int,
            .int_to_ptr,
            => {
                const src_id = inst.data.un.a;
                const src_ty = self.func.instConst(src_id).ty;
                if (scalarRegClass(src_ty) == null or scalarRegClass(inst.ty) == null) return error.Unsupported;
                // Only identity `v128 <-> v128` bitcasts are supported on NEON.
                if ((src_ty == .v128 or inst.ty == .v128) and (inst.op != .bitcast or src_ty != .v128 or inst.ty != .v128)) {
                    return error.Unsupported;
                }
                const dst = try self.defVReg(iid);
                const src = try self.useVReg(src_id);
                if (inst.op == .ptr_to_int or inst.op == .int_to_ptr) {
                    _ = try vf.appendInst(gpa, mb, @backingInt(A64Op.mov), &.{
                        .{ .vreg = dst, .kind = .def },
                        .{ .vreg = src, .kind = .use },
                    }, .{ .flags = .{ .is_move = true, .is_hoistable = true } });
                    return;
                }
                const idx: u32 = @intCast(self.out.casts.items.len);
                try self.out.casts.append(gpa, .{
                    .src_ty = src_ty,
                    .dst_ty = inst.ty,
                });
                const op: A64Op = switch (inst.op) {
                    .zext => .zext,
                    .sext => .sext,
                    .trunc => .trunc,
                    .bitcast => .bitcast,
                    .int_to_float_s => .int_to_float_s,
                    .int_to_float_u => .int_to_float_u,
                    .float_to_int_s => .float_to_int_s,
                    .float_to_int_u => .float_to_int_u,
                    .float_cast => .float_cast,
                    else => unreachable,
                };
                const vid = try vf.appendInst(gpa, mb, @backingInt(op), &.{
                    .{ .vreg = dst, .kind = .def },
                    .{ .vreg = src, .kind = .use },
                }, .{ .flags = .{ .is_hoistable = (inst.op != .float_to_int_s and inst.op != .float_to_int_u) } });
                vf.insts.items[vid.index()].payload = idx;
            },

            .call, .call_indirect => {
                if (inst.data.call.sysv_varargs_fp_count != .none) return error.Unsupported;
                self.out.has_calls = true;
                const is_indirect = (inst.op == .call_indirect);
                if (!is_indirect and inst.data.call.sym_kind != .nav and inst.data.call.sym_kind != .extern_sym) return error.Unsupported;

                var ops: std.ArrayListUnmanaged(Operand) = .empty;
                defer ops.deinit(gpa);

                const arg_ids = self.func.extraInsts(inst.data.call.args);
                var start_arg: usize = 0;
                if (is_indirect) {
                    if (arg_ids.len == 0) return error.Unsupported;
                    const callee_vr = try self.useVReg(arg_ids[0]);
                    // Callee pointer in any GP reg; regalloc guarantees no overlap with fixed arg regs.
                    try ops.append(gpa, .{ .vreg = callee_vr, .kind = .use, .constraint = .any });
                    start_arg = 1;
                }

                const is_a64_sret = inst.data.call.flags.is_a64_sret;
                var gp_i: usize = 0;
                var fp_i: usize = 0;
                for (arg_ids[start_arg..], 0..) |aid, ai| {
                    const aty = self.func.instConst(aid).ty;
                    const rc = scalarRegClass(aty) orelse return error.Unsupported;
                    const vr = try self.useVReg(aid);
                    // On AAPCS64, the hidden `sret` pointer is passed in `x8` without consuming `x0..x7`.
                    const preg: PhysReg = if (ai == 0 and is_a64_sret) blk: {
                        if (rc != .gp) return error.Unsupported;
                        break :blk a64_target.gp.x8;
                    } else switch (rc) {
                        .gp => blk: {
                            if (gp_i >= a64_target.int_param_regs.len) return error.Unsupported;
                            const r = a64_target.int_param_regs[gp_i];
                            gp_i += 1;
                            break :blk r;
                        },
                        .fp => blk: {
                            if (fp_i >= a64_target.fp_param_regs.len) return error.Unsupported;
                            const r = a64_target.fp_param_regs[fp_i];
                            fp_i += 1;
                            break :blk r;
                        },
                    };
                    try ops.append(gpa, .{ .vreg = vr, .kind = .use, .constraint = .{ .fixed = preg } });
                }

                var ret_count: u8 = 0;
                if (inst.ty != .void) {
                    const ret_rc = scalarRegClass(inst.ty) orelse return error.Unsupported;
                    const ret_vr = try self.defVReg(iid);
                    const ret_preg: PhysReg = switch (ret_rc) {
                        .gp => a64_target.int_return_regs[0],
                        .fp => a64_target.fp_return_regs[0],
                    };
                    try ops.append(gpa, .{ .vreg = ret_vr, .kind = .def, .constraint = .{ .fixed = ret_preg } });
                    ret_count = 1;
                }
                if (ret2_id != .none) {
                    const r2_ty = self.func.instConst(ret2_id).ty;
                    const r2_rc = scalarRegClass(r2_ty) orelse return error.Unsupported;
                    const r2_vr = try self.defVReg(ret2_id);
                    const r2_preg: PhysReg = switch (r2_rc) {
                        .gp => a64_target.int_return_regs[1],
                        .fp => a64_target.fp_return_regs[1],
                    };
                    try ops.append(gpa, .{ .vreg = r2_vr, .kind = .def, .constraint = .{ .fixed = r2_preg } });
                    ret_count = 2;
                }

                const idx: u32 = @intCast(self.out.calls.items.len);
                try self.out.calls.append(gpa, .{
                    .sym_kind = inst.data.call.sym_kind,
                    .sym_id = inst.data.call.sym_id,
                    .ret_count = ret_count,
                });
                const vid = try vf.appendInst(
                    gpa,
                    mb,
                    @backingInt(if (is_indirect) A64Op.call_indirect else A64Op.call_direct),
                    ops.items,
                    .{ .flags = .{ .is_call = true } },
                );
                const vi = &vf.insts.items[vid.index()];
                vi.payload = idx;
                vi.clobbers_gp = a64_target.call_clobbers_gp;
                // Wide `v128` call-clobbering of `v8..v15` is modeled by `TargetDesc.fp_call_clobbers_wide`
                // in `regalloc`, keeping scalar `d8..d15` callee-saved and avoiding spurious saves.
                vi.clobbers_fp = a64_target.call_clobbers_fp;
            },

            .call_ret2 => unreachable,

            .jmp => {
                const target_mb = MBlockId.fromIndex(inst.data.jmp.target.index());
                const vid = try vf.appendInst(gpa, mb, @backingInt(A64Op.jmp), &.{}, .{ .flags = .{ .is_terminator = true } });
                vf.insts.items[vid.index()].payload = target_mb.index();
                try self.addEdgeFromRange(mb, inst.data.jmp.target, inst.data.jmp.args);
            },

            .br_if => {
                const br = self.func.getBrIf(inst.data.br_if.payload);
                const then_mb = MBlockId.fromIndex(br.then_bb.index());
                const else_mb = MBlockId.fromIndex(br.else_bb.index());
                const cond_vr = try self.useVReg(inst.data.br_if.cond);
                const idx: u32 = @intCast(self.out.br_ifs.items.len);
                try self.out.br_ifs.append(gpa, .{
                    .then_bb = then_mb,
                    .else_bb = else_mb,
                });
                const vid = try vf.appendInst(gpa, mb, @backingInt(A64Op.br_if), &.{
                    .{ .vreg = cond_vr, .kind = .use },
                }, .{ .flags = .{ .is_terminator = true } });
                vf.insts.items[vid.index()].payload = idx;
                try self.addEdgeFromRange(mb, br.then_bb, br.then_args);
                try self.addEdgeFromRange(mb, br.else_bb, br.else_args);
            },

            .br_table => {
                const view = self.func.getBrTable(inst.data.br_table.payload);
                const val_ty = self.func.instConst(inst.data.br_table.val).ty;
                if (scalarRegClass(val_ty) != .gp) return error.Unsupported;
                const val_vr = try self.useVReg(inst.data.br_table.val);

                const cases_start: u32 = @intCast(self.out.br_table_cases.items.len);
                const default_mb = MBlockId.fromIndex(view.default_bb.index());
                try self.addEdgeFromRange(mb, view.default_bb, view.default_args);

                var ci: u32 = 0;
                while (ci < view.case_count) : (ci += 1) {
                    const c = view.caseAt(self.func, ci);
                    try self.out.br_table_cases.append(gpa, .{
                        .lo = c.lo,
                        .hi = c.hi,
                        .target = MBlockId.fromIndex(c.target.index()),
                    });
                    try self.addEdgeFromRange(mb, c.target, c.args);
                }

                const idx: u32 = @intCast(self.out.br_tables.items.len);
                try self.out.br_tables.append(gpa, .{
                    .ty = val_ty,
                    .default_bb = default_mb,
                    .cases_start = cases_start,
                    .cases_len = @intCast(view.case_count),
                });
                const vid = try vf.appendInst(gpa, mb, @backingInt(A64Op.br_table), &.{
                    .{ .vreg = val_vr, .kind = .use },
                }, .{ .flags = .{ .is_terminator = true } });
                vf.insts.items[vid.index()].payload = idx;
            },

            .ret => {
                const rvals = self.func.extraInsts(inst.data.ret.vals);
                var ops: [2]Operand = undefined;
                if (rvals.len > 2) return error.Unsupported;
                var gp_i: usize = 0;
                var fp_i: usize = 0;
                for (rvals, 0..) |rv, i| {
                    const rty = self.func.instConst(rv).ty;
                    const rc = scalarRegClass(rty) orelse return error.Unsupported;
                    const vr = try self.useVReg(rv);
                    const preg: PhysReg = switch (rc) {
                        .gp => blk: {
                            if (gp_i >= a64_target.int_return_regs.len) return error.Unsupported;
                            const r = a64_target.int_return_regs[gp_i];
                            gp_i += 1;
                            break :blk r;
                        },
                        .fp => blk: {
                            if (fp_i >= a64_target.fp_return_regs.len) return error.Unsupported;
                            const r = a64_target.fp_return_regs[fp_i];
                            fp_i += 1;
                            break :blk r;
                        },
                    };
                    ops[i] = .{ .vreg = vr, .kind = .use, .constraint = .{ .fixed = preg } };
                }
                _ = try vf.appendInst(gpa, mb, @backingInt(A64Op.ret), ops[0..rvals.len], .{
                    .flags = .{
                        .is_terminator = true,
                        .is_ret = true,
                    },
                });
            },

            .trap, .unreach => {
                _ = try vf.appendInst(gpa, mb, @backingInt(A64Op.trap), &.{}, .{ .flags = .{ .is_terminator = true } });
            },

            // NEON 128-bit vector operations (`v128`).
            .vzero => {
                if (inst.ty != .v128) return error.Unsupported;
                const dst = try self.defVReg(iid);
                _ = try vf.appendInst(gpa, mb, @backingInt(A64Op.vzero), &.{
                    .{ .vreg = dst, .kind = .def },
                }, .{ .flags = .{ .is_hoistable = true, .is_remat = true } });
            },

            .vsplat => {
                const vs = inst.data.vsplat;
                if (inst.ty != .v128 or self.func.instConst(vs.a).ty != vs.elem.scalarType()) return error.Unsupported;
                const dst = try self.defVReg(iid);
                const src = try self.useVReg(vs.a);
                const vid = try vf.appendInst(gpa, mb, @backingInt(A64Op.vsplat), &.{
                    .{ .vreg = dst, .kind = .def },
                    .{ .vreg = src, .kind = .use },
                }, .{ .flags = .{ .is_hoistable = true } });
                vf.insts.items[vid.index()].payload = @backingInt(vs.elem);
            },

            .vbin => {
                const vb = inst.data.vbin;
                if (inst.ty != .v128 or
                    self.func.instConst(vb.a).ty != .v128 or
                    self.func.instConst(vb.b).ty != .v128)
                {
                    return error.Unsupported;
                }
                if (vb.elem == .f32 or vb.elem == .f64) {
                    switch (vb.op) {
                        .add, .sub, .mul => {},
                        else => return error.Unsupported,
                    }
                }
                // ARMv8-A NEON has no 64-bit integer lane multiply (`MUL v.2d`).
                if (vb.op == .mul and vb.elem == .i64) return error.Unsupported;
                if (vb.op == .div or vb.op == .uavg or vb.op == .maddwd) return error.Unsupported;
                const dst = try self.defVReg(iid);
                const a_v = try self.useVReg(vb.a);
                const b_v = try self.useVReg(vb.b);
                const vid = try vf.appendInst(gpa, mb, @backingInt(A64Op.vbin), &.{
                    .{ .vreg = dst, .kind = .def },
                    .{ .vreg = a_v, .kind = .use },
                    .{ .vreg = b_v, .kind = .use },
                }, .{ .flags = .{ .is_hoistable = true } });
                vf.insts.items[vid.index()].payload = (@as(u32, @backingInt(vb.op)) << 8) | @backingInt(vb.elem);
            },

            .vreduce => {
                const vr = inst.data.vred;
                if (self.func.instConst(vr.a).ty != .v128) return error.Unsupported;
                if (inst.ty != vr.elem.scalarType()) return error.Unsupported;
                const is_fp = (vr.elem == .f32 or vr.elem == .f64);
                switch (vr.op) {
                    .add => {},
                    .fmin, .fmax => if (!is_fp) return error.Unsupported,
                    .bit_and, .bit_or, .bit_xor, .smin, .smax, .umin, .umax => if (is_fp) return error.Unsupported,
                }
                const dst = try self.defVReg(iid);
                const src = try self.useVReg(vr.a);
                const vid = try vf.appendInst(gpa, mb, @backingInt(A64Op.vreduce), &.{
                    .{ .vreg = dst, .kind = .def },
                    .{ .vreg = src, .kind = .use },
                }, .{ .flags = .{ .is_hoistable = true } });
                vf.insts.items[vid.index()].payload = (@as(u32, @backingInt(vr.op)) << 8) | @backingInt(vr.elem);
            },

            .vextract => {
                const vx = inst.data.vextract;
                if (self.func.instConst(vx.a).ty != .v128) return error.Unsupported;
                if (inst.ty != vx.elem.scalarType()) return error.Unsupported;
                if (vx.lane >= 16 / vx.elem.byteSize()) return error.Unsupported;
                const dst = try self.defVReg(iid);
                const src = try self.useVReg(vx.a);
                const vid = try vf.appendInst(gpa, mb, @backingInt(A64Op.vextract), &.{
                    .{ .vreg = dst, .kind = .def },
                    .{ .vreg = src, .kind = .use },
                }, .{ .flags = .{ .is_hoistable = true } });
                vf.insts.items[vid.index()].payload = (@as(u32, vx.lane) << 8) | @backingInt(vx.elem);
            },

            .vinsert => {
                const vin = inst.data.vinsert;
                if (inst.ty != .v128 or self.func.instConst(vin.vec).ty != .v128) return error.Unsupported;
                if (self.func.instConst(vin.val).ty != vin.elem.scalarType()) return error.Unsupported;
                if (vin.lane >= 16 / vin.elem.byteSize()) return error.Unsupported;
                const dst = try self.defVReg(iid);
                const vec_v = try self.useVReg(vin.vec);
                const val_v = try self.useVReg(vin.val);
                // `INS Vd.T[lane], Rn` updates `Vd` in place; tie def to `vec` to avoid copies.
                const vid = try vf.appendInst(gpa, mb, @backingInt(A64Op.vinsert), &.{
                    .{ .vreg = dst, .kind = .def, .constraint = .{ .tied = 1 } },
                    .{ .vreg = vec_v, .kind = .use },
                    .{ .vreg = val_v, .kind = .use },
                }, .{ .flags = .{ .is_hoistable = true } });
                vf.insts.items[vid.index()].payload = (@as(u32, vin.lane) << 8) | @backingInt(vin.elem);
            },

            .vload_ext => {
                const vl = inst.data.vload_ext;
                if (inst.ty != .v128 or vl.flags.is_atomic or self.func.instConst(vl.ptr).ty != .ptr) return error.Unsupported;
                if (vl.src_elem == .f32 or vl.src_elem == .f64 or vl.dst_elem == .f32 or vl.dst_elem == .f64) return error.Unsupported;
                if (vl.src_elem.byteSize() >= vl.dst_elem.byteSize()) return error.Unsupported;
                const dst = try self.defVReg(iid);
                const base = try self.useVReg(vl.ptr);
                const idx: u32 = @intCast(self.out.vload_ext_ops.items.len);
                try self.out.vload_ext_ops.append(gpa, .{
                    .src_elem = vl.src_elem,
                    .dst_elem = vl.dst_elem,
                    .signed = vl.signed,
                    .flags = vl.flags,
                    .off = vl.off,
                });
                const vid = try vf.appendInst(gpa, mb, @backingInt(A64Op.vload_ext), &.{
                    .{ .vreg = dst, .kind = .def },
                    .{ .vreg = base, .kind = .use },
                }, .{});
                vf.insts.items[vid.index()].payload = idx;
            },

            .vfma => {
                const vfm = inst.data.vfma;
                if (inst.ty != .v128 or (vfm.elem != .f32 and vfm.elem != .f64) or
                    self.func.instConst(vfm.a).ty != .v128 or
                    self.func.instConst(vfm.b).ty != .v128 or
                    self.func.instConst(vfm.c).ty != .v128)
                {
                    return error.Unsupported;
                }
                const dst = try self.defVReg(iid);
                const a_v = try self.useVReg(vfm.a);
                const b_v = try self.useVReg(vfm.b);
                const c_v = try self.useVReg(vfm.c);
                // `FMLA Vd.T, Vn.T, Vm.T` accumulates `Vd += Vn * Vm`; tie def to `c` (operand 3).
                const vid = try vf.appendInst(gpa, mb, @backingInt(A64Op.vfma), &.{
                    .{ .vreg = dst, .kind = .def, .constraint = .{ .tied = 3 } },
                    .{ .vreg = a_v, .kind = .use },
                    .{ .vreg = b_v, .kind = .use },
                    .{ .vreg = c_v, .kind = .use },
                }, .{ .flags = .{ .is_hoistable = true } });
                vf.insts.items[vid.index()].payload = @backingInt(vfm.elem);
            },

            .vcmp => {
                const vc = inst.data.vcmp;
                if (inst.ty != .v128 or
                    self.func.instConst(vc.a).ty != .v128 or
                    self.func.instConst(vc.b).ty != .v128)
                {
                    return error.Unsupported;
                }
                if (vc.is_float) {
                    if (vc.elem != .f32 and vc.elem != .f64) return error.Unsupported;
                    if (vc.cond >= @typeInfo(FCmpCond).@"enum".field_names.len) return error.Unsupported;
                } else {
                    if (vc.elem == .f32 or vc.elem == .f64) return error.Unsupported;
                    if (vc.cond >= @typeInfo(ICmpCond).@"enum".field_names.len) return error.Unsupported;
                }
                const dst = try self.defVReg(iid);
                const a_v = try self.useVReg(vc.a);
                const b_v = try self.useVReg(vc.b);
                const vid = try vf.appendInst(gpa, mb, @backingInt(A64Op.vcmp), &.{
                    .{ .vreg = dst, .kind = .def },
                    .{ .vreg = a_v, .kind = .use },
                    .{ .vreg = b_v, .kind = .use },
                }, .{ .flags = .{ .is_hoistable = true } });
                vf.insts.items[vid.index()].payload = (@as(u32, vc.cond) << 8) | (@as(u32, @intFromBool(vc.is_float)) << 4) | @backingInt(vc.elem);
            },

            .vselect => {
                const vs = inst.data.vselect;
                if (inst.ty != .v128 or
                    self.func.instConst(vs.mask).ty != .v128 or
                    self.func.instConst(vs.t).ty != .v128 or
                    self.func.instConst(vs.f).ty != .v128)
                {
                    return error.Unsupported;
                }
                const dst = try self.defVReg(iid);
                const mask_v = try self.useVReg(vs.mask);
                const t_v = try self.useVReg(vs.t);
                const f_v = try self.useVReg(vs.f);
                // `BSL Vd.16b, Vn.16b, Vm.16b` overwrites `mask` in place; tie def to `mask` (operand 1).
                const vid = try vf.appendInst(gpa, mb, @backingInt(A64Op.vselect), &.{
                    .{ .vreg = dst, .kind = .def, .constraint = .{ .tied = 1 } },
                    .{ .vreg = mask_v, .kind = .use },
                    .{ .vreg = t_v, .kind = .use },
                    .{ .vreg = f_v, .kind = .use },
                }, .{ .flags = .{ .is_hoistable = true } });
                vf.insts.items[vid.index()].payload = @backingInt(vs.elem);
            },

            .vmovemask => {
                if (inst.ty != .i32 or self.func.instConst(inst.data.un.a).ty != .v128) return error.Unsupported;
                const dst = try self.defVReg(iid);
                const src = try self.useVReg(inst.data.un.a);
                _ = try vf.appendInst(gpa, mb, @backingInt(A64Op.vmovemask), &.{
                    .{ .vreg = dst, .kind = .def },
                    .{ .vreg = src, .kind = .use },
                }, .{ .flags = .{ .is_hoistable = true } });
            },

            .prefetch => {}, // Non-faulting hint; ignored on AArch64.

            .vshift_imm => {
                const vs = inst.data.vshift_imm;
                if (inst.ty != .v128 or self.func.instConst(vs.a).ty != .v128) return error.Unsupported;
                if (vs.elem == .f32 or vs.elem == .f64 or vs.amt >= vs.elem.bitWidth()) return error.Unsupported;
                const dst = try self.defVReg(iid);
                const src = try self.useVReg(vs.a);
                const vid = try vf.appendInst(gpa, mb, @backingInt(A64Op.vshift_imm), &.{
                    .{ .vreg = dst, .kind = .def },
                    .{ .vreg = src, .kind = .use },
                }, .{ .flags = .{ .is_hoistable = true } });
                vf.insts.items[vid.index()].payload = (@as(u32, @backingInt(vs.op)) << 16) | (@as(u32, @backingInt(vs.elem)) << 8) | vs.amt;
            },

            .vshift => {
                const vs = inst.data.vshift;
                if (inst.ty != .v128 or self.func.instConst(vs.a).ty != .v128 or self.func.instConst(vs.cnt).ty != .v128) return error.Unsupported;
                if (vs.elem == .f32 or vs.elem == .f64) return error.Unsupported;
                const dst = try self.defVReg(iid);
                const src = try self.useVReg(vs.a);
                const is_right = (vs.op != .shl);

                // Deduplicate `vshift_cnt` within the block so unrolled `vshift` chunks share
                // one pure `is_hoistable` shift-count vector that `mach_licm` hoists out of loops.
                var cnt_vec: VReg = .none;
                for (self.vshift_cnt_cache[0..self.vshift_cnt_len]) |entry| {
                    if (entry.raw_cnt == vs.cnt and entry.is_right == is_right and entry.elem == vs.elem) {
                        cnt_vec = entry.vreg;
                        break;
                    }
                }
                if (cnt_vec == .none) {
                    const raw_cnt = try self.useVReg(vs.cnt);
                    cnt_vec = try vf.addVReg(gpa, .fp, 16);
                    const cvid = try vf.appendInst(gpa, mb, @backingInt(A64Op.vshift_cnt), &.{
                        .{ .vreg = cnt_vec, .kind = .def },
                        .{ .vreg = raw_cnt, .kind = .use },
                    }, .{ .flags = .{ .is_hoistable = true } });
                    vf.insts.items[cvid.index()].payload = (@as(u32, @intFromBool(is_right)) << 8) | @backingInt(vs.elem);
                    if (self.vshift_cnt_len < self.vshift_cnt_cache.len) {
                        self.vshift_cnt_cache[self.vshift_cnt_len] = .{
                            .raw_cnt = vs.cnt,
                            .is_right = is_right,
                            .elem = vs.elem,
                            .vreg = cnt_vec,
                        };
                        self.vshift_cnt_len += 1;
                    }
                }

                const vid = try vf.appendInst(gpa, mb, @backingInt(A64Op.vshift), &.{
                    .{ .vreg = dst, .kind = .def },
                    .{ .vreg = src, .kind = .use },
                    .{ .vreg = cnt_vec, .kind = .use },
                }, .{ .flags = .{ .is_hoistable = true } });
                vf.insts.items[vid.index()].payload = (@as(u32, @intFromBool(vs.op == .shr_s)) << 8) | @backingInt(vs.elem);
            },

            .vstore_trunc => {
                const vt = inst.data.vstore_trunc;
                if (vt.flags.is_atomic or self.func.instConst(vt.ptr).ty != .ptr or self.func.instConst(vt.val).ty != .v128) return error.Unsupported;
                const base = try self.useVReg(vt.ptr);
                const val = try self.useVReg(vt.val);
                const idx: u32 = @intCast(self.out.vstore_trunc_ops.items.len);
                try self.out.vstore_trunc_ops.append(gpa, .{
                    .src_elem = vt.src_elem,
                    .dst_elem = vt.dst_elem,
                    .mode = .trunc,
                    .flags = vt.flags,
                    .off = vt.off,
                });
                const vid = try vf.appendInst(gpa, mb, @backingInt(A64Op.vstore_trunc), &.{
                    .{ .vreg = base, .kind = .use },
                    .{ .vreg = val, .kind = .use },
                }, .{});
                vf.insts.items[vid.index()].payload = idx;
            },

            .vrev => {
                const vr = inst.data.vrev;
                if (inst.ty != .v128 or self.func.instConst(vr.a).ty != .v128) return error.Unsupported;
                const dst = try self.defVReg(iid);
                const src = try self.useVReg(vr.a);
                const vid = try vf.appendInst(gpa, mb, @backingInt(A64Op.vrev), &.{
                    .{ .vreg = dst, .kind = .def },
                    .{ .vreg = src, .kind = .use },
                }, .{ .flags = .{ .is_hoistable = true } });
                vf.insts.items[vid.index()].payload = @backingInt(vr.elem);
            },

            .vinterleave_lo, .vinterleave_hi => {
                const vin = inst.data.vinterleave;
                if (inst.ty != .v128 or self.func.instConst(vin.a).ty != .v128 or self.func.instConst(vin.b).ty != .v128) return error.Unsupported;
                const dst = try self.defVReg(iid);
                const a_v = try self.useVReg(vin.a);
                const b_v = try self.useVReg(vin.b);
                const op: A64Op = if (inst.op == .vinterleave_lo) .vinterleave_lo else .vinterleave_hi;
                const vid = try vf.appendInst(gpa, mb, @backingInt(op), &.{
                    .{ .vreg = dst, .kind = .def },
                    .{ .vreg = a_v, .kind = .use },
                    .{ .vreg = b_v, .kind = .use },
                }, .{ .flags = .{ .is_hoistable = true } });
                vf.insts.items[vid.index()].payload = @backingInt(vin.elem);
            },

            .vshufb => {
                if (inst.ty != .v128 or self.func.instConst(inst.data.bin.a).ty != .v128 or self.func.instConst(inst.data.bin.b).ty != .v128) return error.Unsupported;
                const dst = try self.defVReg(iid);
                const a_v = try self.useVReg(inst.data.bin.a);
                const b_v = try self.useVReg(inst.data.bin.b);
                _ = try vf.appendInst(gpa, mb, @backingInt(A64Op.vshufb), &.{
                    .{ .vreg = dst, .kind = .def },
                    .{ .vreg = a_v, .kind = .use },
                    .{ .vreg = b_v, .kind = .use },
                }, .{ .flags = .{ .is_hoistable = true } });
            },

            .vdot => {
                if (!self.opts.has_dotprod) return error.Unsupported;
                const vd = inst.data.vdot;
                if (inst.ty != .v128 or self.func.instConst(vd.a).ty != .v128 or self.func.instConst(vd.b).ty != .v128 or self.func.instConst(vd.acc).ty != .v128) {
                    return error.Unsupported;
                }
                const dst = try self.defVReg(iid);
                const a_v = try self.useVReg(vd.a);
                const b_v = try self.useVReg(vd.b);
                const acc_v = try self.useVReg(vd.acc);
                // `SDOT`/`UDOT Vd.4S, Vn.16B, Vm.16B` accumulates in place; tie `def` to `acc` (operand 3).
                const vid = try vf.appendInst(gpa, mb, @backingInt(A64Op.vdot), &.{
                    .{ .vreg = dst, .kind = .def, .constraint = .{ .tied = 3 } },
                    .{ .vreg = a_v, .kind = .use },
                    .{ .vreg = b_v, .kind = .use },
                    .{ .vreg = acc_v, .kind = .use },
                }, .{ .flags = .{ .is_hoistable = true } });
                vf.insts.items[vid.index()].payload = @intFromBool(vd.signed);
            },

            .a64_crc32 => {
                if (!self.opts.has_crc) return error.Unsupported;
                const cp = inst.data.crc32;
                const b_ty = self.func.instConst(cp.b).ty;
                if (inst.ty != .i32 or self.func.instConst(cp.a).ty != .i32) return error.Unsupported;
                if (b_ty != .i8 and b_ty != .i16 and b_ty != .i32 and b_ty != .i64) return error.Unsupported;
                const dst = try self.defVReg(iid);
                const crc_v = try self.useVReg(cp.a);
                const data_v = try self.useVReg(cp.b);
                const vid = try vf.appendInst(gpa, mb, @backingInt(A64Op.a64_crc32), &.{
                    .{ .vreg = dst, .kind = .def },
                    .{ .vreg = crc_v, .kind = .use },
                    .{ .vreg = data_v, .kind = .use },
                }, .{ .flags = .{ .is_hoistable = true } });
                vf.insts.items[vid.index()].payload = (@as(u32, @intFromBool(cp.castagnoli)) << 8) | @backingInt(b_ty);
            },

            .f16_to_f32 => {
                const src_ty = self.func.instConst(inst.data.un.a).ty;
                if (inst.ty != .f32 or (src_ty != .i16 and src_ty != .i32)) return error.Unsupported;
                const dst = try self.defVReg(iid);
                const src = try self.useVReg(inst.data.un.a);
                const vid = try vf.appendInst(gpa, mb, @backingInt(A64Op.f16_to_f32), &.{
                    .{ .vreg = dst, .kind = .def },
                    .{ .vreg = src, .kind = .use },
                }, .{ .flags = .{ .is_hoistable = true } });
                vf.insts.items[vid.index()].payload = 0; // GP input (`Wn`)
            },

            .float_to_f16 => {
                const src_ty = self.func.instConst(inst.data.un.a).ty;
                if (inst.ty != .i16 or (src_ty != .f32 and src_ty != .f64)) return error.Unsupported;
                const dst = try self.defVReg(iid);
                const src = try self.useVReg(inst.data.un.a);
                const vid = try vf.appendInst(gpa, mb, @backingInt(A64Op.float_to_f16), &.{
                    .{ .vreg = dst, .kind = .def },
                    .{ .vreg = src, .kind = .use },
                }, .{ .flags = .{ .is_hoistable = true } });
                vf.insts.items[vid.index()].payload = @as(u32, @intFromBool(src_ty == .f64)) |
                    (@as(u32, @intFromBool(self.fp_half_inst[iid.index()])) << 1);
            },

            // x86-specific SIMD/crypto ops and GPU compute ops are not lowered on AArch64.
            .vun,
            .valignr,
            .x86_crc32,
            .x86_pclmulqdq,
            .x86_aes,
            .x86_sha256,
            .vdp,
            .f32_to_f16,
            .gpu_builtin,
            .gpu_push_const,
            .gpu_shared_ptr,
            .gpu_barrier,
            .gpu_subgroup,
            .gpu_mma,
            .gpu_mma_extract,
            .gpu_cp_async,
            .gpu_cp_async_ctl,
            .gpu_ldmatrix,
            .gpu_ldmatrix_extract,
            .gpu_atomic,
            .fexp,

            .gpu_pack_f16x2,
            .gpu_pk_fma_f16,
            => return error.Unsupported,
        }
    }
};

fn countInstUses(func: *const Func, iid: InstId, counts: []u32) void {
    const inst = func.instConst(iid);
    switch (inst.op) {
        .block_param, .iconst, .fconst, .undef, .stack_addr, .sym_addr, .tls_addr, .arg_addr, .call_arg_addr, .ret_addr, .compiler_barrier, .a64_isb, .gpu_builtin, .gpu_push_const, .gpu_shared_ptr, .gpu_barrier, .trap, .unreach, .vzero => {},
        .load => counts[inst.data.load.ptr.index()] += 1,
        .store => {
            counts[inst.data.store.ptr.index()] += 1;
            counts[inst.data.store.val.index()] += 1;
        },
        .memcpy, .memmove, .memset => {
            counts[inst.data.mem_op.dst.index()] += 1;
            counts[inst.data.mem_op.src_or_byte.index()] += 1;
            counts[inst.data.mem_op.len.index()] += 1;
        },
        .a64_sha256su0, .a64_aese, .a64_aesd, .a64_pmull, .a64_pmull2, .a64_tbl, .a64_ext12, .add, .sub, .mul, .mul_hi_u, .mul_hi_s, .div_u, .div_s, .rem_u, .rem_s, .bit_and, .bit_or, .bit_xor, .shl, .shr_u, .shr_s, .rotl, .rotr, .ptr_add, .fadd, .fsub, .fmul, .fdiv, .fmin, .fmax, .gpu_pack_f16x2, .x86_crc32 => {
            counts[inst.data.bin.a.index()] += 1;
            counts[inst.data.bin.b.index()] += 1;
        },
        .clz, .ctz, .popcnt, .bswap, .bit_reverse, .neg, .bit_not, .asm_barrier, .a64_xpaclri, .a64_capture_context, .a64_aesmc, .a64_aesimc, .fneg, .fabs, .fsqrt, .ffloor, .fceil, .ftrunc, .fround, .fround_even, .fexp, .f16_to_f32, .f32_to_f16, .float_to_f16, .zext, .sext, .trunc, .bitcast, .int_to_float_s, .int_to_float_u, .float_to_int_s, .float_to_int_u, .float_cast, .ptr_to_int, .int_to_ptr => {
            counts[inst.data.un.a.index()] += 1;
        },
        .prefetch => counts[inst.data.prefetch.ptr.index()] += 1,
        .vun => counts[inst.data.vun.a.index()] += 1,
        .valignr, .x86_pclmulqdq => {
            counts[inst.data.valignr.a.index()] += 1;
            counts[inst.data.valignr.b.index()] += 1;
        },
        .x86_aes => {
            counts[inst.data.x86_aes.a.index()] += 1;
            if (inst.data.x86_aes.b != .none) counts[inst.data.x86_aes.b.index()] += 1;
        },
        .x86_sha256 => {
            counts[inst.data.x86_sha256.a.index()] += 1;
            counts[inst.data.x86_sha256.b.index()] += 1;
            if (inst.data.x86_sha256.c != .none) counts[inst.data.x86_sha256.c.index()] += 1;
        },
        .a64_crc32 => {
            counts[inst.data.crc32.a.index()] += 1;
            counts[inst.data.crc32.b.index()] += 1;
        },
        .vdot => {
            counts[inst.data.vdot.a.index()] += 1;
            counts[inst.data.vdot.b.index()] += 1;
            counts[inst.data.vdot.acc.index()] += 1;
        },
        .fma, .gpu_pk_fma_f16, .a64_sha256su1, .a64_sha256h, .a64_sha256h2 => {
            counts[inst.data.fma.a.index()] += 1;
            counts[inst.data.fma.b.index()] += 1;
            counts[inst.data.fma.c.index()] += 1;
        },
        .icmp => {
            counts[inst.data.icmp.a.index()] += 1;
            counts[inst.data.icmp.b.index()] += 1;
        },
        .fcmp => {
            counts[inst.data.fcmp.a.index()] += 1;
            counts[inst.data.fcmp.b.index()] += 1;
        },
        .select => {
            counts[inst.data.select.cond.index()] += 1;
            counts[inst.data.select.t.index()] += 1;
            counts[inst.data.select.f.index()] += 1;
        },
        .call, .call_indirect => {
            for (func.extraInsts(inst.data.call.args)) |aid| counts[aid.index()] += 1;
        },
        .call_ret2 => {},
        .jmp => {
            for (func.extraInsts(inst.data.jmp.args)) |aid| counts[aid.index()] += 1;
        },
        .br_if => {
            counts[inst.data.br_if.cond.index()] += 1;
            const br = func.getBrIf(inst.data.br_if.payload);
            for (func.extraInsts(br.then_args)) |aid| counts[aid.index()] += 1;
            for (func.extraInsts(br.else_args)) |aid| counts[aid.index()] += 1;
        },
        .br_table => {
            counts[inst.data.br_table.val.index()] += 1;
            const view = func.getBrTable(inst.data.br_table.payload);
            for (func.extraInsts(view.default_args)) |aid| counts[aid.index()] += 1;
            var ci: u32 = 0;
            while (ci < view.case_count) : (ci += 1) {
                const c = view.caseAt(func, ci);
                for (func.extraInsts(c.args)) |aid| counts[aid.index()] += 1;
            }
        },
        .ret => {
            for (func.extraInsts(inst.data.ret.vals)) |aid| counts[aid.index()] += 1;
        },
        .vsplat => counts[inst.data.vsplat.a.index()] += 1,
        .vbin => {
            counts[inst.data.vbin.a.index()] += 1;
            counts[inst.data.vbin.b.index()] += 1;
        },
        .vreduce => counts[inst.data.vred.a.index()] += 1,
        .vextract => counts[inst.data.vextract.a.index()] += 1,
        .vinsert => {
            counts[inst.data.vinsert.vec.index()] += 1;
            counts[inst.data.vinsert.val.index()] += 1;
        },
        .vload_ext => counts[inst.data.vload_ext.ptr.index()] += 1,
        .vfma, .vdp => {
            counts[inst.data.vfma.a.index()] += 1;
            counts[inst.data.vfma.b.index()] += 1;
            counts[inst.data.vfma.c.index()] += 1;
        },
        .vcmp => {
            counts[inst.data.vcmp.a.index()] += 1;
            counts[inst.data.vcmp.b.index()] += 1;
        },
        .vselect => {
            counts[inst.data.vselect.mask.index()] += 1;
            counts[inst.data.vselect.t.index()] += 1;
            counts[inst.data.vselect.f.index()] += 1;
        },
        .vmovemask => counts[inst.data.un.a.index()] += 1,
        .vshufb => {
            counts[inst.data.bin.a.index()] += 1;
            counts[inst.data.bin.b.index()] += 1;
        },
        .vshift_imm => counts[inst.data.vshift_imm.a.index()] += 1,
        .vshift => {
            counts[inst.data.vshift.a.index()] += 1;
            counts[inst.data.vshift.cnt.index()] += 1;
        },
        .vstore_trunc => {
            counts[inst.data.vstore_trunc.ptr.index()] += 1;
            counts[inst.data.vstore_trunc.val.index()] += 1;
        },
        .vrev => counts[inst.data.vrev.a.index()] += 1,
        .vinterleave_lo, .vinterleave_hi => {
            counts[inst.data.vinterleave.a.index()] += 1;
            counts[inst.data.vinterleave.b.index()] += 1;
        },
        .gpu_subgroup => counts[inst.data.gpu_subgroup.a.index()] += 1,
        .gpu_mma => {
            for (func.extraInsts(inst.data.gpu_mma.args)) |aid| counts[aid.index()] += 1;
        },
        .gpu_mma_extract => counts[inst.data.gpu_mma_extract.mma.index()] += 1,
        .gpu_cp_async => {
            counts[inst.data.gpu_cp_async.dst_shared.index()] += 1;
            counts[inst.data.gpu_cp_async.src_global.index()] += 1;
        },
        .gpu_cp_async_ctl => {},
        .gpu_ldmatrix => counts[inst.data.gpu_ldmatrix.ptr.index()] += 1,
        .gpu_ldmatrix_extract => counts[inst.data.gpu_ldmatrix_extract.tok.index()] += 1,
        .gpu_atomic => {
            counts[inst.data.gpu_atomic.ptr.index()] += 1;
            counts[inst.data.gpu_atomic.val.index()] += 1;
        },
        .atomic_rmw => {
            counts[inst.data.atomic_rmw.ptr.index()] += 1;
            counts[inst.data.atomic_rmw.val.index()] += 1;
        },
        .atomic_cmpxchg => {
            counts[inst.data.atomic_cmpxchg.ptr.index()] += 1;
            counts[inst.data.atomic_cmpxchg.expected.index()] += 1;
            counts[inst.data.atomic_cmpxchg.new_val.index()] += 1;
        },
    }
}
