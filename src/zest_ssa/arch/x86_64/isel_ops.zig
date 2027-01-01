//! ZestSSA x86_64 instruction-selection opcodes, metadata descriptors, options, and
//! output container (`IselResult`).
//!
//! Pure data definitions and lightweight type/predicate helpers shared across
//! `isel_match.zig`, `isel_select.zig`, `isel.zig`, and `emit_mir.zig`.

const std = @import("std");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;

const ir = @import("../../ir.zig");
const mach = @import("../../mach.zig");
const frame_layout = @import("frame_layout.zig");
const func_cache = @import("../../func_cache.zig");

const ScalarType = ir.ScalarType;
const ICmpCond = ir.ICmpCond;
const FCmpCond = ir.FCmpCond;
const RegClass = mach.RegClass;

pub const IselError = error{
    Unsupported,
} || Allocator.Error;

pub const X86Op = enum(u16) {
    entry_args,
    mov_imm, // def0 = imms64[payload], GP
    fconst_bits, // def0 = imms64[payload], FP (32 or 64 bit)
    stack_addr, // def0 = &slot + disp (mem_ops[payload])
    sym_addr, // def0 = lea [rip + nav] (syms[payload])
    sym_uav, // def0 = lea [rip + uav] (func.uavs[payload])
    arg_addr, // def0 = lea [rbp + 16 + payload] (or [rsp + arg_base + payload] when !has_frame)
    load_arg, // def0 = load incoming stack parameter from [arg_base + mem_ops[payload].disp]
    call_arg_addr, // def0 = lea [rsp + payload]
    load, // def0 = [use0 + disp] (mem_ops[payload], reg base)
    load_slot, // def0 = [rbp - slot + disp] (mem_ops[payload], slot base)
    load_sib, // def0 = [use0 + use1*scale + disp] (mem_ops[payload], SIB)
    load_rip, // def0 = [rip + nav/uav + disp] (mem_ops[payload], direct global load)
    store, // [use0 + disp] = use1 (mem_ops[payload], reg base)
    store_slot, // [rbp - slot + disp] = use0 (mem_ops[payload], slot base)
    store_sib, // [use0 + use1*scale + disp] = use2 (mem_ops[payload], SIB)
    store_rip, // [rip + nav + disp] = use0 (mem_ops[payload], direct non-extern global store)
    store_imm, // [use0 + disp] = imm32 (store_imm_ops[payload], reg base)
    store_slot_imm, // [rbp - slot + disp] = imm32 (store_imm_ops[payload], slot base)
    store_sib_imm, // [use0 + use1*scale + disp] = imm32 (store_imm_ops[payload], SIB)
    store_imm_rip, // [rip + nav + disp] = imm32 (store_imm_ops[payload], direct non-extern global imm store)
    atomic_store_sc, // seq_cst store via `mov r10, use1; xchg [use0 + disp], r10` (mem_ops[payload]; clobbers r10)
    atomic_store_sc_slot, // seq_cst store via `mov r10, use0; xchg [rbp - slot + disp], r10` (mem_ops[payload]; clobbers r10)
    atomic_store_sc_sib, // seq_cst store via `mov r10, val; xchg [sib], r10` (mem_ops[payload]; clobbers r10)
    atomic_store_sc_rip, // seq_cst store via `mov r10, use0; xchg [rip + nav + disp], r10` (mem_ops[payload]; clobbers r10)
    atomic_rmw, // CPU atomic RMW returning previous value in def0 (early_def); payload = encodeAtomicRmwPayload(op, bs)
    /// CPU atomic compare-and-exchange (`lock cmpxchg [ptr], new_val`): `def0` fixed `rax`,
    /// `use1` = `ptr`, `use2` = `expected` fixed `rax`, `use3` = `new_val`; `payload` = byte width `1|2|4|8`.
    atomic_cmpxchg,
    /// Non-faulting cache prefetch hint (`prefetcht0/t1/t2/nta` or `prefetchw`) at `[base + disp]` / `[rbp - slot + disp]`.
    prefetch_mem,
    /// Non-faulting cache prefetch hint at SIB address `[base + idx*scale + disp]`.
    prefetch_sib,
    rep_movsb, // rdi=dst, rsi=src, rcx=len; clobbers rdi|rsi|rcx
    rep_movsq_fast, // rdi=dst, rsi=src, rcx=len; fast 0..64B overlapping GP copy + >64B overlapping-tail rep movsq (zero rep movsb); clobbers rdi|rsi|rcx|rax|r10
    rep_stosb, // rdi=dst, rax=byte, rcx=len; clobbers rdi|rax|rcx
    rep_stosq_const, // rdi=dst; imms64[payload]=len (byte 0); clobbers rdi|rax|rcx
    rep_stosq_zero, // rdi=dst, rcx=len (byte 0); fast 0..64B overlapping GP stores + >64B overlapping-tail rep stosq (zero rep stosb); clobbers rdi|rax|rcx
    rep_stosq_var, // rdi=dst, rax=byte (low 8b), rcx=len; broadcasts al->rax + fast 0..64B overlapping GP stores + >64B rep stosq (zero rep stosb); clobbers rdi|rax|rcx|r10
    call_memcpy, // C ABI call to extern `memcpy(dst, src, len)` (SysV rdi/rsi/rdx, Win64 rcx/rdx/r8)
    call_memmove, // C ABI call to extern `memmove(dst, src, len)` (SysV rdi/rsi/rdx, Win64 rcx/rdx/r8)
    call_memset, // C ABI call to extern `memset(dst, byte, len)` (SysV rdi/esi/rdx, Win64 rcx/edx/r8; payload=is_win64)
    tail_call_memset, // Sibling SysV tail call `jmp memset` (rdi=dst, esi=byte, rdx=len; payload bit 1=skip_zext)
    movbe_load, // Big-endian fused load: def0 = bswap([mem]) (16/32/64-bit, payload -> mem_ops)
    movbe_store, // Big-endian fused store: [mem] = bswap(val) (16/32/64-bit, payload -> mem_ops)

    // 3-address non-destructive GP ALU (zero tied-operand copies!)
    lea_add, // def0 = use0 + use1 (32/64-bit)
    lea_add_imm, // def0 = use0 + imm32 (32/64-bit, payload -> imms64)
    lea_scale, // def0 = use0 + use0*scale (payload = 2/4/8 for *3/*5/*9)
    lea_sib, // def0 = use0 + use1*scale + disp (64-bit/ptr, payload -> mem_ops)
    imul_imm, // def0 = use0 * imm32 (32/64-bit, payload -> imms64)
    rorx_imm, // BMI2 3-addr rotate right: def0 = rotr(use0, payload) (32/64-bit)
    shlx, // BMI2 3-addr flag-free logical shift left: def0 = use0 << use1 (32/64-bit, any count reg)
    shrx, // BMI2 3-addr flag-free logical shift right: def0 = use0 >>u use1 (32/64-bit, any count reg)
    sarx, // BMI2 3-addr flag-free arithmetic shift right: def0 = use0 >>s use1 (32/64-bit, any count reg)
    andn, // BMI1 3-addr bit-clear: def0 = (~use0) & use1 (32/64-bit)
    blsr, // BMI1 2-addr non-destructive reset lowest set bit: def0 = use0 & (use0 - 1) (32/64-bit)
    blsi, // BMI1 2-addr non-destructive extract lowest set bit: def0 = use0 & (-use0) (32/64-bit)
    blsmsk, // BMI1 2-addr non-destructive mask up to lowest set bit: def0 = use0 ^ (use0 - 1) (32/64-bit)
    bextr, // BMI1 3-addr bit-field extract: def0 = bextr(use0=src, use1=ctrl) (32/64-bit)
    bzhi, // BMI2 3-addr zero high bits: def0 = bzhi(use0=src, use1=index) (32/64-bit)
    gp_alu_mem, // def0(tied to use0) = alu(use0, [use1 + disp] or [rbp - slot + disp])
    gp_alu_sib, // def0(tied to use0) = alu(use0, [use1 + use2*scale + disp] or [uav + use1*scale + disp])
    gp_rmw_mem, // [use0 + disp] or [rbp - slot + disp] op= imm32 / reg (gp_rmw_mem_ops[payload])
    gp_rmw_sib, // [use0 + use1*scale + disp] op= imm32 / reg (gp_rmw_mem_ops[payload])

    // 2-address GP ALU (def0 tied to use0)
    add,
    add_imm,
    sub,
    sub_imm,
    /// Fused 2-limb carry/borrow arithmetic: `add/sub lo, b_lo; adc/sbb hi, b_hi`
    /// (`add_sub_carry_ops[payload]`; defines both `lo` and `hi` in one VInst so no
    /// regalloc edit or `lea` rewrite can clobber EFLAGS between the two limbs).
    add_sub_carry,
    /// Single-limb carry/borrow idiom: `cmp x, y; adc/sbb dst, 0` (`cmp_ops[payload]`,
    /// `is_sub` selects `sbb` vs `adc`, `dst` tied to `a`).
    cmp_carry_alu,
    /// Single-limb immediate carry/borrow idiom: `cmp x, imm32; adc/sbb dst, 0`
    /// (`cmp_ops[payload]`, `is_sub` selects `sbb` vs `adc`, `dst` tied to `a`).
    cmp_imm_carry_alu,
    /// Branchless all-ones/zero mask: `neg x; sbb dst, dst` (`dst` tied to `x`,
    /// `payload` = byte width `1|2|4|8` of `x`).
    neg_sbb_mask,
    /// Branchless unsigned-compare mask: `cmp x, y; sbb dst, dst` (`cmp_ops[payload]`,
    /// `dst` not tied).
    cmp_sbb_mask,
    /// Branchless unsigned-compare-imm mask: `cmp x, imm32; sbb dst, dst`
    /// (`cmp_ops[payload]`, `dst` not tied).
    cmp_imm_sbb_mask,
    imul,
    bit_and,
    bit_and_imm,
    bit_or,
    bit_or_imm,
    bit_xor,
    bit_xor_imm,
    /// Baseline register-register single-bit modify (`bts`/`btr`/`btc r32/r64, r32/r64`,
    /// `dst` tied to `x`, `payload` = `@backingInt(BitModKind)`). NEVER memory-operand!
    bit_mod_reg,
    /// Baseline register-immediate single-bit modify (`bts`/`btr`/`btc r64, imm8`,
    /// `dst` tied to `x`, `payload` = `(@backingInt(BitModKind) << 8) | bit_idx`).
    bit_mod_imm,
    shl_cl, // def0 tied to use0, use1 fixed rcx
    shr_cl,
    sar_cl,
    shl_imm,
    shr_imm,
    sar_imm,
    /// Baseline double-precision funnel shift by immediate (`shld`/`shrd dst, src, imm8`,
    /// `dst` tied to `use1`, `payload` = shift count `1..W-1`).
    shld_imm,
    shrd_imm,
    /// Baseline double-precision funnel shift by `cl` (`shld`/`shrd dst, src, cl`,
    /// `dst` tied to `use1`, `use3` fixed `rcx`).
    shld_cl,
    shrd_cl,
    rol_cl,
    ror_cl,
    rol_imm,
    ror_imm,
    neg,
    bit_not,
    bool_not, // xor r8, 1
    bswap,
    clz, // ABM/LZCNT: def0 = lzcnt(use0) (32/64-bit)
    clz_bsr, // Baseline x86_64 fallback: bsr + cmove(63/127) + xor(31/63) (32/64-bit)
    ctz, // BMI1: def0 = tzcnt(use0) (32/64-bit)
    ctz_bsf, // Baseline x86_64 fallback: bsf + cmove(32/64) (32/64-bit)
    popcnt,

    // Fixed-reg division/remainder/wide-mul
    div_u,
    div_s,
    rem_u,
    rem_s,
    mul_hi_u, // def0=rdx, use0=rax, use1=any; clobbers rax|rdx
    mul_hi_s, // def0=rdx, use0=rax, use1=any; clobbers rax|rdx
    mul_wide_u, // def0(lo)=rax, def1(hi)=rdx, use0=rax, use1=any; clobbers rax|rdx
    mulx_u, // BMI2: def0(hi)=any, def1(lo)=any, use0=rdx, use1=any (zero clobbers!)
    /// Standalone BMI2 high-half unsigned multiply: `mulx dst, dst, src` (implicit `rdx`,
    /// zero `rax`/flags clobber, `src` foldable from `[rbp+disp]` spill).
    mulx_hi_u,

    // Casts
    zext,
    sext,
    trunc,
    trunc_i1, // mov + and 1
    bitcast_gp_to_fp,
    bitcast_fp_to_gp,
    int_to_float_s,
    int_to_float_u,
    float_to_int_s,
    float_to_int_u,
    float_cast,
    /// Hardware F16C scalar half-to-single float conversion (`vcvtph2ps`).
    f16_to_f32,
    /// Hardware F16C scalar single-to-half float conversion (`vcvtps2ph imm=0; vpextrw`).
    f32_to_f16,

    // FP ALU (3-address VEX when has_avx, 2-address tied to use0 otherwise)
    fadd,
    fsub,
    fmul,
    fdiv,
    fp_min, // Raw x86 (v)minss/sd: def0 = (src1 < src2) ? src1 : src2 (SSE2 tied to src1)
    fp_max, // Raw x86 (v)maxss/sd: def0 = (src1 > src2) ? src1 : src2 (SSE2 tied to src1)
    fmin_num, // IEEE-754 minimumNumber: def0 (early_def) = minNum(a, b) (NaN-suppressing, -0.0 < +0.0)
    fmax_num, // IEEE-754 maximumNumber: def0 (early_def) = maxNum(a, b) (NaN-suppressing, +0.0 > -0.0)
    fma, // def0(tied to use0) = a * b + c (payload bit 0 = tied_is_addend: 1 -> 231, 0 -> 213/132)
    fma_mem, // def0(tied to use0) = fused memory-operand FMA (scalar f32/f64 or vector v128/v256; fma_mem_ops[payload])
    fma_sib, // def0(tied to use0) = fused SIB memory-operand FMA (scalar f32/f64 or vector v128/v256; fma_mem_ops[payload])
    fneg,
    fabs,
    fsqrt,
    fround, // SSE4.1/AVX scalar rounding: (v)roundss/sd dst, [src,] src, payload (bits.RoundMode imm8)

    // SIMD vectors (v128 SSE2 / v256 AVX2)
    vzero,
    vconst_shuf, // def0(v128/v256) = hoistable/remat shuffle-mask constant (payload = ShufMaskKind)
    vsplat,
    vsplat_mem, // def0(v128/v256) = memory-operand broadcast ([v]broadcastss/sd / vmovddup / vpbroadcast*; vsplat_mem_ops[payload])
    vsplat_sib, // def0(v128/v256) = SIB memory-operand broadcast (vsplat_mem_ops[payload])
    vbin,
    vbin_mem, // def0(v128/v256) = vbin(use0(v128/v256), [use1(base) + disp] or [rbp - slot + disp])
    vbin_sib, // def0(v128/v256) = vbin(use0(v128/v256), [use1(base) + use2(idx)*scale + disp])
    vreduce,
    vextract, // def0(scalar) = lane `payload>>8` of use0(vec)
    vinsert, // def0(tied to use0=vec) = insert use1(scalar) at lane `payload>>8`
    vload_ext_mem, // def0(vec) = zext/sext load from [use0(base) + disp] or [rbp - slot + disp]
    vload_ext_sib, // def0(vec) = zext/sext load from [use0(base) + use1(idx)*scale + disp]
    vfma, // def0(tied to use0) = a * b + c (payload: (tied_is_addend << 8) | elem; 231 / 213 / 132)
    vcmp, // def0(vec mask) = cmp(use0, use1)
    vselect, // def0(vec) = blend(mask=use0, t=use1, f=use2)
    vmovemask, // def0(gp i32) = [v]pmovmskb(use0(vec)) (SSE2/AVX v128, AVX2 v256)
    vshufb, // def0(vec) = [v]pshufb(use0(vec), use1(vec)) (SSSE3/AVX v128, AVX2 v256)
    vshift_imm, // def0(vec) = [v]psll/psrl/psra(use0(vec), imm8) (SSE2/AVX v128, AVX2 v256)
    vshift, // def0(vec) = [v]psll/psrl/psra(use0(vec), use1(v128_cnt)) (SSE2/AVX v128, AVX2 v256)
    /// AVX2 per-lane variable vector shift (`vpsllvd`/`vpsllvq`/`vpsrlvd`/`vpsrlvq`/`vpsravd`).
    vshift_var,
    /// Element-wise unary SIMD op (`[v]pabsb/w/d`, `[v]sqrtps/pd`, `[v]roundps/pd`, `[v]cvtdq2ps`, `[v]cvttps2dq`).
    vun,
    /// Fused bitwise AND-NOT (`def0 = (~use0) & use1` -> `[v]pandn`).
    vpandn,
    /// AVX-512F+VL 3-input bitwise logic (`vpternlogd`/`vpternlogq dst(=a), b, c, imm8`;
    /// `payload` = `(is_64 << 8) | imm8`, `dst` tied to `use1 = a`).
    vpternlog,
    /// AVX-512F+VL immediate vector lane rotate (`vprold`/`vprolq`/`vprord`/`vprorq`;
    /// `payload` = `(is_left << 16) | (@backingInt(elem) << 8) | amt`).
    vrotate_imm,
    /// AVX-512F+VL per-lane variable vector rotate (`vprolvd`/`vprolvq`/`vprorvd`/`vprorvq`;
    /// `payload` = `(is_left << 8) | @backingInt(elem)`).
    vrotate_var,
    /// AVX-512VBMI2+VL immediate vector funnel shift (`vpshld{w,d,q}`/`vpshrd{w,d,q}`;
    /// `payload` = `(is_left << 16) | (@backingInt(elem) << 8) | amt`).
    vfunnel_imm,
    /// AVX-512VBMI2+VL variable vector funnel shift (`vpshldv{w,d,q}`/`vpshrdv{w,d,q}`;
    /// `dst` tied to `use1 = a`, `payload` = `(is_left << 8) | @backingInt(elem)`).
    vfunnel_var,
    /// AVX-512VNNI+VL integer dot-product accumulate (`vpdpbusd` u8*i8->i32 / `vpdpwssd` i16*i16->i32;
    /// `dst` tied to `use1 = acc`, `payload` = `@backingInt(elem)`).
    vpdp,
    /// AVX-512F+VL fused opmask compare + blend (`vpcmp* k1, ca, cb, imm8; vpblendm* dst{k1}, f, t`;
    /// eliminates full-vector mask register and `xmm0` clobber).
    vcmp_blend,
    /// In-lane 16-byte concatenate-and-shift-right (`[v]palignr dst, a, b, imm8`).
    valignr,
    /// Hardware SSE4.1/AVX vector zero-mask test (`[v]ptest v, v` -> `sete`/`setne`).
    vptest_setcc,
    /// Hardware SSE4.1/AVX vector zero-mask branch (`[v]ptest v, v` -> `je`/`jne`).
    br_if_vptest,
    /// Hardware SSE4.2 CRC32C register step (`crc32 dst, src`; payload = src byte width `1|2|4|8`).
    crc32,
    /// Hardware SSE4.2 CRC32C memory-operand step (`crc32 dst, [mem]`; payload -> `mem_ops`).
    crc32_mem,
    /// Hardware SSE4.2 CRC32C SIB memory-operand step (`crc32 dst, [sib]`; payload -> `mem_ops`).
    crc32_sib,
    /// Hardware PCLMULQDQ carry-less multiply (`[v]pclmulqdq dst, a, b, imm8`).
    pclmulqdq,
    /// Hardware AES-NI / VAES op (`[v]aesenc/enclast/dec/declast/imc/keygenassist`).
    aes,
    /// Hardware SHA-NI SHA-256 op (`sha256msg1`/`sha256msg2`/`sha256rnds2` with implicit `xmm0`).
    sha256,
    vstore_trunc_mem, // narrowing store of use0(vec) to [use1(base) + disp] or [rbp - slot + disp]
    vstore_trunc_sib, // narrowing store of use0(vec) to [use1(base) + use2(idx)*scale + disp]
    vrev, // def0(vec) = full-width lane reversal of use0(vec) (SSE2/AVX v128, AVX2 v256)
    vinterleave_lo, // def0(vec) = full-width lower half of lane-interleaving (use0, use1)
    vinterleave_hi, // def0(vec) = full-width upper half of lane-interleaving (use0, use1)

    // Comparisons & select
    icmp, // def0(i1) = cmp(use0, use1)
    icmp_imm, // def0(i1) = cmp(use0, imm32)
    test_imm_setcc, // def0(i1) = test(use0, use0) [sign bit] or test(use0, imm) -> setcc
    fcmp, // def0(i1) = ucomi(use0, use1)
    select_gp, // def0(tied to use2=f) = use0(cond) ? use1(t) : use2(f)
    cmp_select_gp, // def0(tied to op2=f) = cmp(op3, op4) ? op1(t) : op2(f)
    cmp_imm_select_gp, // def0(tied to op2=f) = cmp(op3, imm32) ? op1(t) : op2(f)
    test_imm_select_gp, // def0(tied to op2=f) = test(op3, imm/sign_bit) ? op1(t) : op2(f)
    select_fp, // def0(tied to use1=t) = use0(cond) ? use1(t) : use2(f)

    // Calls & control flow
    call_nav,
    /// Direct call to an external symbol name in `ssa_func.extern_syms[payload]` (e.g. libm `sin`/`cos`/`log`/`exp`).
    call_extern_sym,
    call_indirect,
    /// Indirect call directly through a memory operand (`call *mem`), eliminating a load + temp reg.
    call_indirect_mem,
    /// Sibling direct tail call: emits full epilogue + optional SysV `%al` + `jmp nav`.
    tail_call_nav,
    /// Sibling indirect tail call: emits full epilogue + optional SysV `%al` + `jmp *%reg` / retpoline thunk.
    tail_call_indirect,
    /// Sibling indirect tail call directly through a memory operand (`jmp *mem`, caller-saved base/idx).
    tail_call_indirect_mem,
    jmp,
    br_if, // use0(i1) != 0 -> succ[0] else succ[1]
    br_if_icmp, // cmp(use0, use1) -> succ[0] else succ[1]
    br_if_icmp_imm, // cmp(use0, imm32) -> succ[0] else succ[1]
    br_if_icmp_mem, // cmp(use0, [use1 + disp]) -> succ[0] else succ[1]
    br_if_icmp_sib, // cmp(use0, [use1 + use2*scale + disp]) -> succ[0] else succ[1]
    br_if_icmp_mem_imm, // cmp([use0 + disp] or [rbp - slot + disp], imm32) -> succ[0] else succ[1]
    br_if_icmp_sib_imm, // cmp([use0 + use1*scale + disp] or [rbp - slot + use0*scale + disp], imm32) -> succ[0] else succ[1]
    br_if_cmp_rip_imm, // cmp([rip + nav/uav + disp], imm32) -> succ[0] else succ[1]
    br_if_icmp_rip, // cmp(use0, [rip + nav/uav + disp]) -> succ[0] else succ[1]
    br_if_test_mem_imm, // test([use0 + disp] or [rbp - slot + disp], imm) jz/jnz -> succ[0] else succ[1]
    br_if_test_sib_imm, // test([use0 + use1*scale + disp] or [rbp - slot + use0*scale + disp], imm) jz/jnz -> succ[0] else succ[1]
    br_if_test_imm, // test(use0, use0) jns/js (sign bit) or test(use0, imm) jz/jnz -> succ[0] else succ[1]
    br_if_test_reg, // test(use0, use1) jz/jnz -> succ[0] else succ[1]
    br_if_bt_imm, // bt $imm8, use0 (bit 32..62 of i64); jc/jnc -> succ[0] else succ[1]
    br_if_bt_reg, // bt use0, use1 (variable bit test of i32/i64); jc/jnc -> succ[0] else succ[1]
    br_if_fcmp, // ucomi(use0, use1) -> succ[0] else succ[1]
    /// Fused 64-bit bitmask membership branch:
    /// `cmp use0, imm32; ja succ[1]; bt use1, use0; jc succ[0] else succ[1]`.
    br_if_bt,
    /// Materializes the RIP-relative base address of the function's 4-byte PC-relative
    /// jump table (`lea table(%rip), dst`). Pure and marked `is_hoistable` so `mach_licm`
    /// hoists it out of dispatch loops into the preheader.
    lea_table_base, // def0(gp64) = &mir.table[0]
    br_table, // use0(int)[, use1(gp64 table_base)] -> br_tables[payload]
    ret,
    trap,
    unreach,
};

pub const NONE_UAV: u32 = std.math.maxInt(u32);

pub const MemOp = struct {
    slot: ir.SlotId = .none,
    disp: i32 = 0,
    byte_size: u8 = 8,
    scale: u8 = 1,
    is_fp: bool = false,
    /// When `true` on GP `load`/`load_slot`/`load_sib`/`load_rip`, emit `movsx` instead of `movzx`
    /// to fuse `sext(load.{i8,i16,i32})` into a single load-and-sign-extend instruction.
    is_signed: bool = false,
    /// When `!= NONE_UAV`, `load_sib` / `gp_alu_sib` addresses `ssa_func.uavs[uav_id]`
    /// directly via an absolute 32-bit symbol SIB (`disp32(,%idx,scale)`) with zero base
    /// register (enabled strictly for non-PIC small-model ELF targets).
    uav_id: u32 = NONE_UAV,
    /// When `!= NONE_UAV`, `load_sib` / `gp_alu_sib` addresses non-extern `.nav` symbol
    /// `@fromBackingInt(nav_id)` directly via an absolute 32-bit symbol SIB (`sym+disp(,%idx,scale)`).
    nav_id: u32 = NONE_UAV,
};

pub const CmpOp = struct {
    slot: ir.SlotId = .none,
    is_fp: bool = false,
    is_sign_bit: bool = false,
    /// When `true` on `cmp_carry_alu` / `cmp_imm_carry_alu`, emits `sbb dst, 0` instead of `adc dst, 0`.
    is_sub: bool = false,
    icond: ICmpCond = .eq,
    fcond: FCmpCond = .oeq,
    byte_size: u8 = 8,
    scale: u8 = 1,
    disp: i32 = 0,
    imm32: i32 = 0,
    /// When `!= NONE_UAV`, `br_if_cmp_rip_imm` compares against `ssa_func.uavs[uav_id] + disp`.
    uav_id: u32 = NONE_UAV,
    /// When `!= NONE_UAV`, `br_if_cmp_rip_imm` compares against non-extern `.nav` symbol + disp.
    nav_id: u32 = NONE_UAV,
};

/// Single-bit modification kind for `X86Op.bit_mod_reg` / `X86Op.bit_mod_imm`
/// (baseline register-only `bts`/`btr`/`btc`).
pub const BitModKind = enum(u8) {
    bts = 0,
    btr = 1,
    btc = 2,
};

/// Payload for fused 2-limb carry/borrow arithmetic (`X86Op.add_sub_carry`):
/// `add/sub r_lo, (b_lo | lo_imm32); adc/sbb r_hi, (b_hi | hi_imm32)`.
pub const AddSubCarryOp = struct {
    is_sub: bool,
    byte_size: u8,
    lo_has_imm: bool = false,
    hi_has_imm: bool = false,
    lo_imm32: i32 = 0,
    hi_imm32: i32 = 0,
};

pub const CastOp = struct {
    src_bytes: u8,
    dst_bytes: u8,
    signed: bool = false,
    /// True iff `src` is a 32-bit GP value whose x86_64 producer is proven to write a
    /// 32-bit GP destination (unconditionally zero-extending bits `[63:32]`), and all
    /// regalloc transfers (`movl` 4B `load_spill`, `movq` `move_reg`) preserve zero-extension.
    /// Allows `emit_mir` to elide redundant `movl r32, r32` when `dst == src`.
    src_zero_ext_32: bool = false,
    /// True iff `src` is a 1B or 2B GP value whose x86_64 producer is proven to have already
    /// zero-extended all 64 bits (e.g. `trunc(clz/ctz/popcnt)` whose value lies in `0..64`,
    /// zero-extending loads, or small `iconst`). Preserves true `src_bytes` for spill folding
    /// while letting `emit_mir` elide redundant `movzbl`/`movzwl` when `dst == src`.
    src_zero_ext_narrow: bool = false,
};

pub const BrTableCase = struct {
    lo: u64,
    hi: u64,
    succ_idx: u32,
};

pub const BrTableData = struct {
    byte_size: u8,
    /// True iff the switch value is proven zero-extended to all 64 bits in its physical
    /// GP register (bits `[byte_size*8 .. 63]` are guaranteed zero across blocks,
    /// `move_reg`, and `load_spill`), allowing `emit_mir` to omit redundant
    /// `movzbl`/`movzwl`/`movl` before jump-table range-checking and indexing.
    val_is_zext: bool = false,
    cases_start: u32,
    cases_len: u32,
};

pub const VecMemOp = struct {
    vop: ir.VecBinOp,
    elem: ir.VecElem,
    mem: MemOp,
};

pub const VecLoadExtOp = struct {
    src_elem: ir.VecElem,
    dst_elem: ir.VecElem,
    signed: bool,
    mem: MemOp,
};

pub const VecStoreTruncOp = struct {
    src_elem: ir.VecElem,
    dst_elem: ir.VecElem,
    mem: MemOp,
    /// When `true`, the final operand of `vstore_trunc_mem`/`vstore_trunc_sib` holds a
    /// pre-materialized (and `mach_licm`-hoistable) `[v]pshufb` byte-narrowing mask.
    has_mask: bool = false,
};

/// FMA3 operand-order encoding shared by `fma_mem`/`fma_sib`.
///
/// Why: x86_64 FMA3 allows folding a memory operand into the 3rd (`rm`) slot regardless of
/// whether the accumulator or a multiplicand is tied to `dst`:
/// - `madd132`: `dst(=a) = a * [mem_b] + c` (`reg_src = c`)
/// - `madd213`: `dst(=a) = b * a + [mem_c]` (`reg_src = b`)
/// - `madd231`: `dst(=c) = a * [mem_b] + c` (`reg_src = a`, zero accumulator copies in dot/GEMM loops!)
pub const FmaForm = enum(u2) {
    madd132 = 0,
    madd213 = 1,
    madd231 = 2,
};

/// Payload for fused memory-operand FMA (`fma_mem`, `fma_sib`) covering scalar `f32`/`f64`
/// (`vfmadd*ss`/`vfmadd*sd`) and packed `v128`/`v256` (`vfmadd*ps`/`vfmadd*pd`).
pub const FmaMemOp = struct {
    form: FmaForm,
    elem: ir.VecElem,
    mem: MemOp,
};

/// Payload for memory-operand scalar broadcast (`vsplat_mem`, `vsplat_sib`):
/// lowers to 1-instruction `vbroadcastss`/`vbroadcastsd`/`vmovddup` (AVX) or
/// `vpbroadcastb`/`vpbroadcastw`/`vpbroadcastd`/`vpbroadcastq` (AVX2).
pub const VecSplatMemOp = struct {
    elem: ir.VecElem,
    mem: MemOp,
};

/// Hoistable, PIC-safe register-synthesized `[v]pshufb` mask constants (`X86Op.vconst_shuf`).
///
/// Why: `Mir` carries no arbitrary `.rodata` constant pool; emitting a 0-input
/// `is_hoistable + is_remat` virtual constant lets `mach_licm` hoist the mask once into
/// loop preheaders (and CSE duplicate masks in unrolled blocks), reducing loop-body `vrev`
/// and `vstore_trunc` to 1-3 `[v]pshufb` instructions with zero relocations.
pub const ShufMaskKind = enum(u8) {
    rev16_bytes = 0,
    rev8_words = 1,
    trunc_i32_i8 = 2,
    trunc_i16_i8 = 3,
    trunc_i32_i16 = 4,
};

pub const GpAluMemKind = enum(u8) {
    add,
    sub,
    bit_and,
    bit_or,
    bit_xor,
};

pub const GpAluMemOp = struct {
    kind: GpAluMemKind,
    mem: MemOp,
};

/// Payload for fused memory-destination read-modify-write instructions (`gp_rmw_mem`, `gp_rmw_sib`):
/// `[mem] op= imm32` (when `is_imm == true`) or `[mem] op= reg` (last operand when `is_imm == false`).
pub const GpRmwMemOp = struct {
    kind: GpAluMemKind,
    mem: MemOp,
    is_imm: bool = false,
    imm32: i32 = 0,
};

pub const JumpTableMeta = struct {
    min_lo: u64,
    table_len: usize,
};

/// Shared density heuristic deciding whether a `br_table` lowers to a compact 4-byte
/// PC-relative jump table rather than a branch/bitmask chain.
///
/// Gated on distinct non-default target blocks (not raw range span) so 2-target
/// character-class switches stay compact range checks, while dense multi-arm dispatch
/// switches (e.g. JSON/AST/bytecode lexers) get an O(1) indirect jump table.
pub fn shouldUseJumpTable(
    cases: []const BrTableCase,
    succs: []const mach.MEdge,
    default_bb: mach.MBlockId,
    byte_size: u8,
) ?JumpTableMeta {
    if (cases.len < 5) return null;
    switch (byte_size) {
        1, 2, 4, 8 => {},
        else => return null,
    }
    var min_lo: u64 = std.math.maxInt(u64);
    var max_hi: u64 = 0;
    // Since `span < 512` (`table_len <= 512`), 48 distinct targets already guarantees
    // `48 * 12 = 576 >= table_len`, so a fixed stack buffer is exact with zero heap allocs.
    var seen_targets: [48]mach.MBlockId = undefined;
    var distinct_targets: usize = 0;
    for (cases) |c| {
        if (c.lo > c.hi) return null;
        if (c.lo < min_lo) min_lo = c.lo;
        if (c.hi > max_hi) max_hi = c.hi;
        const tgt = succs[c.succ_idx].target;
        if (tgt != default_bb and distinct_targets < seen_targets.len) {
            var found = false;
            for (seen_targets[0..distinct_targets]) |st| {
                if (st == tgt) {
                    found = true;
                    break;
                }
            }
            if (!found) {
                seen_targets[distinct_targets] = tgt;
                distinct_targets += 1;
            }
        }
    }
    if (distinct_targets < 5) return null;
    if (min_lo > std.math.maxInt(i32)) return null;
    const span: u64 = max_hi - min_lo;
    if (span >= 512) return null;
    const table_len: usize = @intCast(span + 1);
    if (distinct_targets * 20 < table_len) return null;
    return .{ .min_lo = min_lo, .table_len = table_len };
}

pub const IselOptions = struct {
    any_error_tracing: bool = false,
    has_lzcnt: bool = false,
    has_bmi: bool = false,
    has_bmi2: bool = false,
    has_popcnt: bool = false,
    has_ssse3: bool = false,
    has_sse4_1: bool = false,
    has_sse4_2: bool = false,
    has_crc32: bool = false,
    has_avx: bool = false,
    has_avx2: bool = false,
    has_fma: bool = false,
    has_f16c: bool = false,
    has_pclmul: bool = false,
    has_aes: bool = false,
    has_vaes: bool = false,
    has_sha: bool = false,
    has_prfchw: bool = false,
    has_avx512f: bool = false,
    has_avx512vl: bool = false,
    has_avx512bw: bool = false,
    has_avx512dq: bool = false,
    has_avx512vbmi: bool = false,
    has_avx512vbmi2: bool = false,
    has_avx512vnni: bool = false,
    has_avx512vpopcntdq: bool = false,
    has_avx512bitalg: bool = false,
    needs_stack_probe: bool = false,
    /// Enables PIE-safe direct `R_X86_64_PC32` RIP-relative accesses to local and `extern`
    /// globals (including narrow `<8B` `movzx`/`movsx` loads, stores, and `cmp $imm`) on
    /// non-PIC small-model ELF targets without permitting `R_X86_64_32S` indexed SIBs.
    allow_direct_sym_pc32: bool = false,
    /// Enables direct `[uav_sym + idx*scale + disp]` SIB addressing (non-PIC small-model ELF
    /// only, where `Emit.zig` lowers `.uav` SIB operands to `R_X86_64_32S` disp32 relocations).
    /// Also implies `allow_direct_sym_pc32` via `allowDirectSymPc32()`.
    allow_abs_sym_sib: bool = false,
    use_sysv_auto_regs: bool = false,
    /// When `false` (e.g. `-sse2` / `+soft_float` kernel code), `isel` avoids all XMM/YMM/FP
    /// register usage: 16B/32B inline copies/zero-inits lower to GP `movq` chunks, and any
    /// reachable float/vector SSA value rejects cleanly with `error.Unsupported`.
    has_sse2: bool = true,
    /// True iff the target's C calling convention is Microsoft x64 (`.x86_64_win`, used on
    /// both Windows and UEFI), governing synthesized C-ABI helper calls like `call_memmove`.
    c_abi_is_win64: bool = false,
    /// When `true` and `frame_layout.canOmitFramePointer` proves `has_frame == false`,
    /// unlocks `%rbp` as a 6th callee-saved GP register in the selected `TargetDesc`.
    omit_frame_pointer: bool = false,
    /// Enables 1-cycle fused big-endian `movbe` loads/stores (`bswap(load)` / `store(bswap)`).
    has_movbe: bool = false,
    /// True when the CPU supports Fast Short REP MOVSB (`.fsrm`, Zen 3 / Ice Lake+), keeping
    /// large constant-length non-volatile `.memcpy` as compact 5B `rep movsb` while allowing
    /// dynamic-length `.memcpy` in already-non-leaf functions to call `memcpy@plt`.
    has_fsrm: bool = false,
    /// True when the CPU has fast constant-count `shld`/`shrd r, r, imm8` (`.fast_shld_rotate`,
    /// set on `x86_64_v2`/`v3`/`v4` and Intel Haswell+/Skylake+/AlderLake+/SapphireRapids+,
    /// absent on all AMD Zen `znver1`–`znver5` and generic `x86_64`).
    ///
    /// Why: On AMD Zen 3, `shld/shrd imm8` is a multi-uop 3-cycle instruction that regresses
    /// constant 128-bit shifts compared to parallel `shl` + `shr` + `or`. Dynamic `shld/shrd cl`
    /// remains enabled unconditionally because it eliminates the `sh == 0` branch/select +
    /// inverted shift chain (~1.4x speedup even on Zen 3).
    has_fast_shld_imm: bool = false,

    /// Returns true when non-PIC small-model ELF direct `R_X86_64_PC32` symbol accesses
    /// (including `is_extern` globals, narrow `<8B` loads, stores, and `cmp $imm`) are valid.
    pub inline fn allowDirectSymPc32(self: IselOptions) bool {
        return self.allow_direct_sym_pc32 or self.allow_abs_sym_sib;
    }
};

/// Payload for direct `X86Op.call_nav` machine instructions.
///
/// Why: Bundles the target `Nav` ID alongside optional x86_64 SysV C variadic SSE-register
/// count (`%al`) in one flat 8-byte entry with zero extra side-table allocations.
pub const CallNavOp = struct {
    nav_id: u32,
    sysv_varargs_fp_count: ir.SysVVarArgsFpCount = .none,
};

/// Encodes optional SysV C variadic SSE-register count into `VInst.payload` for
/// `X86Op.call_indirect` (`0` = non-varargs so default payload stays non-varargs;
/// `1..9` = varargs with `payload - 1` SSE register arguments in `xmm0..xmm7`).
pub inline fn encodeCallIndirectVarArgs(fp: ir.SysVVarArgsFpCount) u32 {
    return if (fp.count()) |n| @as(u32, n) + 1 else 0;
}

/// Decodes `X86Op.call_indirect`'s `VInst.payload` back into `ir.SysVVarArgsFpCount`.
pub inline fn decodeCallIndirectVarArgs(payload: u32) ir.SysVVarArgsFpCount {
    if (payload == 0) return .none;
    assert(payload <= 9);
    return ir.SysVVarArgsFpCount.fromCount(@intCast(payload - 1));
}

/// Packs `(mem_idx, varargs_fp_count)` into a single 32-bit `VInst.payload` for
/// `X86Op.call_indirect_mem` / `X86Op.tail_call_indirect_mem` (28-bit `mem_ops` index +
/// 4-bit encoded SysV varargs FP count).
pub inline fn encodeCallIndirectMemPayload(mem_idx: u32, fp: ir.SysVVarArgsFpCount) u32 {
    assert(mem_idx < (@as(u32, 1) << 28));
    return (encodeCallIndirectVarArgs(fp) << 28) | mem_idx;
}

pub inline fn decodeCallIndirectMemPayload(payload: u32) struct { mem_idx: u32, varargs: ir.SysVVarArgsFpCount } {
    return .{
        .mem_idx = payload & ((@as(u32, 1) << 28) - 1),
        .varargs = decodeCallIndirectVarArgs(payload >> 28),
    };
}

/// Packs `(op, byte_size)` into `VInst.payload` for `X86Op.atomic_rmw`, avoiding an extra
/// side-table allocation in `IselResult`.
pub inline fn encodeAtomicRmwPayload(op: ir.AtomicRmwOp, byte_size: u8) u32 {
    assert(byte_size == 1 or byte_size == 2 or byte_size == 4 or byte_size == 8);
    return (@as(u32, @backingInt(op)) << 8) | @as(u32, byte_size);
}

/// Decodes `X86Op.atomic_rmw`'s `VInst.payload` back into `(op, byte_size)`.
pub inline fn decodeAtomicRmwPayload(payload: u32) struct { op: ir.AtomicRmwOp, byte_size: u8 } {
    return .{
        .op = @fromBackingInt(@as(u8, @intCast(payload >> 8))),
        .byte_size = @truncate(payload & 0xff),
    };
}

/// Payload for direct immediate-to-memory stores (`store_imm`, `store_slot_imm`, `store_sib_imm`):
/// `movb/movw/movl/movq $imm32, [mem]`.
pub const StoreImmOp = struct {
    mem: MemOp,
    imm32: i32,
};

pub const IselResult = struct {
    vfunc: mach.VFunc,
    imms64: std.ArrayListUnmanaged(u64) = .empty,
    mem_ops: std.ArrayListUnmanaged(MemOp) = .empty,
    store_imm_ops: std.ArrayListUnmanaged(StoreImmOp) = .empty,
    vbin_mem_ops: std.ArrayListUnmanaged(VecMemOp) = .empty,
    fma_mem_ops: std.ArrayListUnmanaged(FmaMemOp) = .empty,
    vsplat_mem_ops: std.ArrayListUnmanaged(VecSplatMemOp) = .empty,
    vload_ext_ops: std.ArrayListUnmanaged(VecLoadExtOp) = .empty,
    vstore_trunc_ops: std.ArrayListUnmanaged(VecStoreTruncOp) = .empty,
    gp_alu_mem_ops: std.ArrayListUnmanaged(GpAluMemOp) = .empty,
    gp_rmw_mem_ops: std.ArrayListUnmanaged(GpRmwMemOp) = .empty,
    add_sub_carry_ops: std.ArrayListUnmanaged(AddSubCarryOp) = .empty,
    prefetch_ops: std.ArrayListUnmanaged(PrefetchOp) = .empty,
    cmp_ops: std.ArrayListUnmanaged(CmpOp) = .empty,
    cast_ops: std.ArrayListUnmanaged(CastOp) = .empty,
    br_tables: std.ArrayListUnmanaged(BrTableData) = .empty,
    br_table_cases: std.ArrayListUnmanaged(BrTableCase) = .empty,
    call_navs: std.ArrayListUnmanaged(CallNavOp) = .empty,
    sym_navs: std.ArrayListUnmanaged(u32) = .empty,
    has_calls: bool = false,
    outgoing_calls: frame_layout.OutgoingCalls = .none,
    min_call_stack_bytes: u32 = 0,
    has_arg_addr: bool = false,

    pub fn deinit(self: *IselResult, gpa: Allocator) void {
        self.vfunc.deinit(gpa);
        self.imms64.deinit(gpa);
        self.mem_ops.deinit(gpa);
        self.store_imm_ops.deinit(gpa);
        self.vbin_mem_ops.deinit(gpa);
        self.fma_mem_ops.deinit(gpa);
        self.vsplat_mem_ops.deinit(gpa);
        self.vload_ext_ops.deinit(gpa);
        self.vstore_trunc_ops.deinit(gpa);
        self.gp_alu_mem_ops.deinit(gpa);
        self.gp_rmw_mem_ops.deinit(gpa);
        self.add_sub_carry_ops.deinit(gpa);
        self.prefetch_ops.deinit(gpa);
        self.cmp_ops.deinit(gpa);
        self.cast_ops.deinit(gpa);
        self.br_tables.deinit(gpa);
        self.br_table_cases.deinit(gpa);
        self.call_navs.deinit(gpa);
        self.sym_navs.deinit(gpa);
    }
};

pub fn scalarRegClass(ty: ScalarType) ?RegClass {
    return switch (ty) {
        .i1, .i8, .i16, .i32, .i64, .ptr => .gp,
        .f32, .f64, .v128, .v256, .v512 => .fp,
        .void, .i128 => null,
    };
}

pub fn scalarByteSize(ty: ScalarType) ?u8 {
    return switch (ty) {
        .i1, .i8 => 1,
        .i16 => 2,
        .i32, .f32 => 4,
        .i64, .ptr, .f64 => 8,
        .v128 => 16,
        .v256 => 32,
        .v512 => 64,
        .void, .i128 => null,
    };
}

pub fn isVbinSupported(op: ir.VecBinOp, elem: ir.VecElem, ty: ScalarType, opts: IselOptions) bool {
    if (ty == .v256 and !opts.has_avx2) return false;
    if (ty == .v512 and !opts.has_avx512f) return false;
    const has_evex_vl = opts.has_avx512f and (ty == .v512 or opts.has_avx512vl);
    const has_evex_dq = has_evex_vl and opts.has_avx512dq;
    const has_evex_bw = has_evex_vl and opts.has_avx512bw;
    return switch (elem) {
        .f32, .f64 => switch (op) {
            .add, .sub, .mul, .div => true,
            else => false,
        },
        .i8 => switch (op) {
            .add, .sub, .umin, .umax, .uavg => ty != .v512 or has_evex_bw,
            .bit_and, .bit_or, .bit_xor => true,
            .smin, .smax => if (ty == .v512) has_evex_bw else (ty == .v256 or opts.has_avx or opts.has_sse4_1),
            .mul, .div, .maddwd, .sadd_sat, .ssub_sat => false,
        },
        .i16 => switch (op) {
            .add, .sub, .mul, .smin, .smax, .uavg, .maddwd => ty != .v512 or has_evex_bw,
            .bit_and, .bit_or, .bit_xor => true,
            .umin, .umax => if (ty == .v512) has_evex_bw else (ty == .v256 or opts.has_avx or opts.has_sse4_1),
            .div, .sadd_sat, .ssub_sat => false,
        },
        .i32 => switch (op) {
            .add, .sub, .bit_and, .bit_or, .bit_xor => true,
            .mul, .smin, .smax, .umin, .umax => ty == .v512 or ty == .v256 or opts.has_avx or opts.has_sse4_1,
            .div, .uavg, .maddwd, .sadd_sat, .ssub_sat => false,
        },
        .i64 => switch (op) {
            .add, .sub, .bit_and, .bit_or, .bit_xor => true,
            .mul => has_evex_dq,
            .smin, .smax, .umin, .umax => has_evex_vl,
            .div, .uavg, .maddwd, .sadd_sat, .ssub_sat => false,
        },
    };
}

/// Payload for hardware cache prefetch hints (`X86Op.prefetch_mem`, `X86Op.prefetch_sib`).
pub const PrefetchOp = struct {
    mem: MemOp,
    rw: u1 = 0,
    locality: u2 = 3,
};


pub fn fitsI32(val: u64, byte_size: u8) ?i32 {
    switch (byte_size) {
        1 => return @as(i8, @bitCast(@as(u8, @truncate(val)))),
        2 => return @as(i16, @bitCast(@as(u16, @truncate(val)))),
        4 => return @as(i32, @bitCast(@as(u32, @truncate(val)))),
        8 => {
            const s: i64 = @bitCast(val);
            if (s >= std.math.minInt(i32) and s <= std.math.maxInt(i32)) {
                return @intCast(s);
            }
            return null;
        },
        else => return null,
    }
}
