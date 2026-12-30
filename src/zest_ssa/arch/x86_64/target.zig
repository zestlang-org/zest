//! x86_64 TargetDesc and `.auto` (zigcc) ABI register mapping for ZestSSA.
//!
//! Register indices mirror `src/codegen/x86_64/abi.zig`'s `gp_regs` and
//! `sse_avx_regs` so ABI compatibility with stock `x86_64/CodeGen.zig` is exact.

const std = @import("std");
const assert = std.debug.assert;

const bits = @import("../../../codegen/x86_64/bits.zig");
const Register = bits.Register;
const mach = @import("../../mach.zig");
const RegClass = mach.RegClass;
const PhysReg = mach.PhysReg;
const TargetDesc = mach.TargetDesc;

/// GP physical register indices (`0..14`).
///
/// Callee-saved ordering places REX-free `rbx` (2) and `rbp` (9, unlocked only under
/// `-fomit-frame-pointer` when `frame_layout.canOmitFramePointer` guarantees `has_frame == false`)
/// ahead of REX-requiring `r11` (10), `r14` (11), `r15` (12), and encoding-penalty `r12` (13,
/// forces SIB on `[r12]`) / `r13` (14, forces disp8=0 on `[r13]`). Because `regalloc` picks the
/// lowest free index via `@ctz`, placing `rbp` immediately before `r11..r13` saves 1 byte of REX
/// prefix on every `push`/`pop`/`mov`/ALU/memory instruction across non-frame functions.
pub const gp = struct {
    pub const rax = PhysReg.fromIndex(0);
    pub const rdx = PhysReg.fromIndex(1);
    pub const rbx = PhysReg.fromIndex(2);
    pub const rcx = PhysReg.fromIndex(3);
    pub const rsi = PhysReg.fromIndex(4);
    pub const rdi = PhysReg.fromIndex(5);
    pub const r8 = PhysReg.fromIndex(6);
    pub const r9 = PhysReg.fromIndex(7);
    /// Reserved RA scratch register under `.auto` (caller-saved, not in `int_param_regs`).
    pub const r10 = PhysReg.fromIndex(8);
    /// 6th callee-saved GP register under `-fomit-frame-pointer` (SysV / Win64 / `.auto`).
    /// Placed ahead of `r11..r15` so REX-free `rbp` is allocated before `r14`/`r15`/`r12`/`r13`.
    pub const rbp = PhysReg.fromIndex(9);
    /// Callee-saved under `.auto`, caller-saved under SysV / Win64 / kernel `.auto`.
    pub const r11 = PhysReg.fromIndex(10);
    pub const r14 = PhysReg.fromIndex(11);
    pub const r15 = PhysReg.fromIndex(12);
    pub const r12 = PhysReg.fromIndex(13);
    pub const r13 = PhysReg.fromIndex(14);
};

/// FP/XMM physical register indices (`0..15`), matching `xmm0..xmm15`.
pub const fp = struct {
    pub const xmm0 = PhysReg.fromIndex(0);
    pub const xmm1 = PhysReg.fromIndex(1);
    pub const xmm2 = PhysReg.fromIndex(2);
    pub const xmm3 = PhysReg.fromIndex(3);
    pub const xmm4 = PhysReg.fromIndex(4);
    pub const xmm5 = PhysReg.fromIndex(5);
    pub const xmm6 = PhysReg.fromIndex(6);
    pub const xmm7 = PhysReg.fromIndex(7);
    pub const xmm8 = PhysReg.fromIndex(8);
    pub const xmm9 = PhysReg.fromIndex(9);
    pub const xmm10 = PhysReg.fromIndex(10);
    pub const xmm11 = PhysReg.fromIndex(11);
    pub const xmm12 = PhysReg.fromIndex(12);
    pub const xmm13 = PhysReg.fromIndex(13);
    pub const xmm14 = PhysReg.fromIndex(14);
    /// Reserved RA FP scratch register (low-16 so it works for both VEX/SSE and EVEX).
    pub const xmm15 = PhysReg.fromIndex(15);
    /// Upper 16 AVX-512 EVEX-only vector registers (`xmm16..xmm31` / `ymm16..ymm31` / `zmm16..zmm31`).
    /// Always caller-saved under both System V AMD64 and Microsoft Win64 ABIs.
    pub const xmm16 = PhysReg.fromIndex(16);
    pub const xmm17 = PhysReg.fromIndex(17);
    pub const xmm18 = PhysReg.fromIndex(18);
    pub const xmm19 = PhysReg.fromIndex(19);
    pub const xmm20 = PhysReg.fromIndex(20);
    pub const xmm21 = PhysReg.fromIndex(21);
    pub const xmm22 = PhysReg.fromIndex(22);
    pub const xmm23 = PhysReg.fromIndex(23);
    pub const xmm24 = PhysReg.fromIndex(24);
    pub const xmm25 = PhysReg.fromIndex(25);
    pub const xmm26 = PhysReg.fromIndex(26);
    pub const xmm27 = PhysReg.fromIndex(27);
    pub const xmm28 = PhysReg.fromIndex(28);
    pub const xmm29 = PhysReg.fromIndex(29);
    pub const xmm30 = PhysReg.fromIndex(30);
    pub const xmm31 = PhysReg.fromIndex(31);
};

pub const gp_to_bits = [15]Register{
    .rax, .rdx, .rbx, .rcx, .rsi, .rdi, .r8,
    .r9,  .r10, .rbp, .r11, .r14, .r15, .r12,
    .r13,
};

/// Maps ZestSSA GP `PhysReg` indices (`0..14`) directly to x86-64 hardware ModRM/SIB/REX
/// register encodings (`rax=0, rcx=1, rdx=2, rbx=3, rsp=4, rbp=5, rsi=6, rdi=7, r8..r15=8..15`).
pub const gp_to_hw_id = [15]u4{
    0,  2,  3,  1,  6,  7,  8,
    9,  10, 5,  11, 14, 15, 12,
    13,
};

pub const fp_to_bits = [32]Register{
    .xmm0,  .xmm1,  .xmm2,  .xmm3,  .xmm4,  .xmm5,  .xmm6,  .xmm7,
    .xmm8,  .xmm9,  .xmm10, .xmm11, .xmm12, .xmm13, .xmm14, .xmm15,
    .xmm16, .xmm17, .xmm18, .xmm19, .xmm20, .xmm21, .xmm22, .xmm23,
    .xmm24, .xmm25, .xmm26, .xmm27, .xmm28, .xmm29, .xmm30, .xmm31,
};

/// Bitmask covering the upper 16 AVX-512 EVEX vector registers (`xmm16..xmm31`).
pub const fp_hi16_mask: u64 = 0xFFFF_0000;

const gp_all_no_rbp: u64 =
    gp.rax.mask() | gp.rdx.mask() | gp.rbx.mask() | gp.rcx.mask() |
    gp.rsi.mask() | gp.rdi.mask() | gp.r8.mask() | gp.r9.mask() |
    gp.r11.mask() | gp.r14.mask() | gp.r15.mask() | gp.r12.mask() | gp.r13.mask();

const gp_r14_r15_r12_r13: u64 =
    gp.r14.mask() | gp.r15.mask() | gp.r12.mask() | gp.r13.mask();

/// Zig `.auto` (`zigcc`) calling convention on x86_64:
/// - Caller-saved GP: rax, rdx, rbx, rcx, rsi, rdi, r8, r9 (plus scratch r10)
/// - Callee-saved GP: r11, r14, r15, r12, r13 (plus rbp first when `-fomit-frame-pointer`)
/// - Caller-saved FP: xmm0..xmm14 (plus scratch xmm15); 0 callee-saved FP
pub const auto_target_desc: TargetDesc = .{
    .gp_allocatable = gp_all_no_rbp,
    .fp_allocatable = 0b0111_1111_1111_1111, // bits 0..14 (excludes scratch bit 15 = xmm15)
    .gp_caller_saved = gp.rax.mask() | gp.rdx.mask() | gp.rbx.mask() | gp.rcx.mask() |
        gp.rsi.mask() | gp.rdi.mask() | gp.r8.mask() | gp.r9.mask(),
    .gp_callee_saved = gp.r11.mask() | gp_r14_r15_r12_r13,
    .fp_caller_saved = 0b0111_1111_1111_1111, // xmm0..xmm14
    .fp_callee_saved = 0,
    .scratch_gp = gp.r10,
    .scratch_fp = fp.xmm15,
};

/// Same as `auto_target_desc` when `any_error_tracing` is enabled: excludes `r9`
/// (`err_ret_trace_reg`) from `gp_allocatable` and `gp_caller_saved` so ZestSSA
/// never clobbers the caller's error return trace pointer.
pub const auto_target_desc_err_trace: TargetDesc = .{
    .gp_allocatable = gp_all_no_rbp & ~gp.r9.mask(),
    .fp_allocatable = 0b0111_1111_1111_1111,
    .gp_caller_saved = auto_target_desc.gp_caller_saved & ~gp.r9.mask(),
    .gp_callee_saved = auto_target_desc.gp_callee_saved,
    .fp_caller_saved = 0b0111_1111_1111_1111,
    .fp_callee_saved = 0,
    .scratch_gp = gp.r10,
    .scratch_fp = fp.xmm15,
};

/// Kernel-safe `.auto` (`zigcc`) calling convention on x86_64:
/// Swaps `rbx` and `r11` so `rbx` is callee-saved and `r11` is caller-saved,
/// matching System V AMD64 callee-saved registers for Linux `objtool` ORC validation.
pub const auto_target_desc_kernel: TargetDesc = .{
    .gp_allocatable = gp_all_no_rbp,
    .fp_allocatable = 0b0111_1111_1111_1111, // bits 0..14 (excludes scratch bit 15 = xmm15)
    .gp_caller_saved = gp.rax.mask() | gp.rdx.mask() | gp.rcx.mask() | gp.rsi.mask() |
        gp.rdi.mask() | gp.r8.mask() | gp.r9.mask() | gp.r11.mask(),
    .gp_callee_saved = gp.rbx.mask() | gp_r14_r15_r12_r13,
    .fp_caller_saved = 0b0111_1111_1111_1111, // xmm0..xmm14
    .fp_callee_saved = 0,
    .scratch_gp = gp.r10,
    .scratch_fp = fp.xmm15,
};

/// Same as `auto_target_desc_kernel` when `any_error_tracing` is enabled (excludes `r9`).
pub const auto_target_desc_kernel_err_trace: TargetDesc = .{
    .gp_allocatable = gp_all_no_rbp & ~gp.r9.mask(),
    .fp_allocatable = 0b0111_1111_1111_1111,
    .gp_caller_saved = auto_target_desc_kernel.gp_caller_saved & ~gp.r9.mask(),
    .gp_callee_saved = auto_target_desc_kernel.gp_callee_saved,
    .fp_caller_saved = 0b0111_1111_1111_1111,
    .fp_callee_saved = 0,
    .scratch_gp = gp.r10,
    .scratch_fp = fp.xmm15,
};

/// System V AMD64 C calling convention (`callconv(.c)` / `.x86_64_sysv`) on x86_64:
/// - Caller-saved GP: rax, rdx, rcx, rsi, rdi, r8, r9, r11 (plus scratch r10)
/// - Callee-saved GP: rbx, (rbp when `-fomit-frame-pointer`), r14, r15, r12, r13
/// - Caller-saved FP: xmm0..xmm14 (plus scratch xmm15); 0 callee-saved FP
pub const sysv_target_desc: TargetDesc = .{
    .gp_allocatable = gp_all_no_rbp,
    .fp_allocatable = 0b0111_1111_1111_1111, // bits 0..14 (excludes scratch bit 15 = xmm15)
    .gp_caller_saved = gp.rax.mask() | gp.rdx.mask() | gp.rcx.mask() | gp.rsi.mask() |
        gp.rdi.mask() | gp.r8.mask() | gp.r9.mask() | gp.r11.mask(),
    .gp_callee_saved = gp.rbx.mask() | gp_r14_r15_r12_r13,
    .fp_caller_saved = 0b0111_1111_1111_1111, // xmm0..xmm14
    .fp_callee_saved = 0,
    .scratch_gp = gp.r10,
    .scratch_fp = fp.xmm15,
};

/// System V AMD64 integer parameter registers (`rdi, rsi, rdx, rcx, r8, r9`).
pub const sysv_int_param_regs = [6]PhysReg{
    gp.rdi, gp.rsi, gp.rdx, gp.rcx, gp.r8, gp.r9,
};

/// Microsoft x64 (Win64) C calling convention (`callconv(.c)` / `.x86_64_win`) on x86_64:
/// - Caller-saved GP: rax, rdx, rcx, r8, r9, r11 (plus scratch r10)
/// - Callee-saved GP: rbx, rsi, rdi, (rbp when `-fomit-frame-pointer`), r14, r15, r12, r13
/// - Caller-saved FP: xmm0..xmm5
/// - Callee-saved FP: xmm6..xmm14 (plus scratch xmm15, saved/restored by `emit_mir` when touched)
pub const win64_target_desc: TargetDesc = .{
    .gp_allocatable = gp_all_no_rbp,
    .fp_allocatable = 0b0111_1111_1111_1111, // bits 0..14 (excludes scratch bit 15 = xmm15)
    .gp_caller_saved = gp.rax.mask() | gp.rdx.mask() | gp.rcx.mask() |
        gp.r8.mask() | gp.r9.mask() | gp.r11.mask(),
    .gp_callee_saved = gp.rbx.mask() | gp.rsi.mask() | gp.rdi.mask() | gp_r14_r15_r12_r13,
    .fp_caller_saved = 0b0000_0000_0011_1111, // xmm0..xmm5
    .fp_callee_saved = 0b0111_1111_1100_0000, // xmm6..xmm14
    .scratch_gp = gp.r10,
    .scratch_fp = fp.xmm15,
};

/// Win64 positional integer parameter registers (slots 0..3 -> `rcx, rdx, r8, r9`).
pub const win64_int_param_regs = [4]PhysReg{
    gp.rcx, gp.rdx, gp.r8, gp.r9,
};

/// Win64 positional FP/SSE parameter registers (slots 0..3 -> `xmm0, xmm1, xmm2, xmm3`).
pub const win64_fp_param_regs = [4]PhysReg{
    fp.xmm0, fp.xmm1, fp.xmm2, fp.xmm3,
};

/// Unlocks `%rbp` (index 9) as an additional callee-saved GP register on any x86_64
/// calling convention when the frame pointer is guaranteed to be omitted.
///
/// Why: Under SysV, Win64, and Zig `.auto`, `rbp` is callee-saved, so exposing it increases
/// the call-crossing GP budget from 5 (`rbx, r12..r15`) to 6 — eliminating register spills
/// in loop-heavy / call-heavy functions to match GCC/Clang.
pub fn withOmitFramePointer(desc: TargetDesc) TargetDesc {
    var out = desc;
    out.gp_allocatable |= gp.rbp.mask();
    out.gp_callee_saved |= gp.rbp.mask();
    return out;
}

/// Unlocks `xmm16..xmm31` / `ymm16..ymm31` / `zmm16..zmm31` as 16 additional caller-saved
/// vector registers on any x86_64 calling convention when AVX-512F + AVX-512VL are present.
///
/// Why: Under both System V AMD64 and Microsoft Win64 ABIs, registers 16..31 are strictly
/// caller-saved (Win64 only preserves `xmm6..xmm15`). Expanding the allocatable FP bank from
/// 15 to 31 eliminates vector register spills in unrolled/complex SIMD loops while keeping
/// `xmm15` as the low-16 scratch register usable by both VEX/SSE and EVEX paths.
pub fn withAvx512Regs(desc: TargetDesc) TargetDesc {
    var out = desc;
    out.fp_allocatable |= fp_hi16_mask;
    out.fp_caller_saved |= fp_hi16_mask;
    return out;
}

pub const auto_target_desc_omit_fp: TargetDesc = withOmitFramePointer(auto_target_desc);
pub const auto_target_desc_err_trace_omit_fp: TargetDesc = withOmitFramePointer(auto_target_desc_err_trace);
pub const auto_target_desc_kernel_omit_fp: TargetDesc = withOmitFramePointer(auto_target_desc_kernel);
pub const auto_target_desc_kernel_err_trace_omit_fp: TargetDesc = withOmitFramePointer(auto_target_desc_kernel_err_trace);
pub const sysv_target_desc_omit_fp: TargetDesc = withOmitFramePointer(sysv_target_desc);
pub const win64_target_desc_omit_fp: TargetDesc = withOmitFramePointer(win64_target_desc);

/// Full clobber mask for a `.auto`, `.x86_64_sysv`, or `.x86_64_win` call (caller-saved + scratch).
pub const auto_call_clobbers_gp: u64 = auto_target_desc.gp_caller_saved | gp.r10.mask();
pub const auto_call_clobbers_gp_err_trace: u64 = auto_target_desc_err_trace.gp_caller_saved | gp.r10.mask();
pub const auto_call_clobbers_gp_kernel: u64 = auto_target_desc_kernel.gp_caller_saved | gp.r10.mask();
pub const auto_call_clobbers_gp_kernel_err_trace: u64 = auto_target_desc_kernel_err_trace.gp_caller_saved | gp.r10.mask();
pub const sysv_call_clobbers_gp: u64 = sysv_target_desc.gp_caller_saved | gp.r10.mask();
pub const win64_call_clobbers_gp: u64 = win64_target_desc.gp_caller_saved | gp.r10.mask();
pub const auto_call_clobbers_fp: u64 = auto_target_desc.fp_caller_saved | fp.xmm15.mask();
/// Call clobber mask including AVX-512 upper 16 caller-saved vector registers (`xmm16..xmm31`).
pub const auto_call_clobbers_fp_avx512: u64 = auto_call_clobbers_fp | fp_hi16_mask;
/// Win64 preserves lower 128 bits of `xmm6..xmm15`, so non-AVX2 callers only lose `xmm0..xmm5`.
/// (AVX2/AVX-512 callers conservatively use `auto_call_clobbers_fp*` because upper YMM/ZMM lanes are volatile.)
pub const win64_call_clobbers_fp: u64 = win64_target_desc.fp_caller_saved;
pub const win64_call_clobbers_fp_avx512: u64 = win64_call_clobbers_fp | fp_hi16_mask;

/// `.auto` integer parameter registers (shrinks by 1 when `any_error_tracing` reserves `r9`).
pub const auto_int_param_regs = [8]PhysReg{
    gp.rax, gp.rdx, gp.rbx, gp.rcx, gp.rsi, gp.rdi, gp.r8, gp.r9,
};

/// Kernel-safe `.auto` integer parameter registers (`r11` replaces `rbx`).
pub const auto_int_param_regs_kernel = [8]PhysReg{
    gp.rax, gp.rdx, gp.r11, gp.rcx, gp.rsi, gp.rdi, gp.r8, gp.r9,
};

/// `.auto` SSE parameter registers.
pub const auto_sse_param_regs = [8]PhysReg{
    fp.xmm0, fp.xmm1, fp.xmm2, fp.xmm3, fp.xmm4, fp.xmm5, fp.xmm6, fp.xmm7,
};

/// `.auto` integer return registers.
pub const auto_int_return_regs = [2]PhysReg{
    gp.rax, gp.rdx,
};

/// `.auto` / SysV SSE return registers (`xmm0`, plus `xmm1` for 2-SSE SysV aggregate returns).
pub const auto_sse_return_regs = [2]PhysReg{
    fp.xmm0, fp.xmm1,
};

/// Primary `.auto` / SysV / Win64 SSE return register.
pub const auto_sse_return_reg = auto_sse_return_regs[0];

pub fn gpReg(pr: PhysReg, byte_size: u8) Register {
    const r64 = gp_to_bits[pr.index()];
    return switch (byte_size) {
        1 => r64.to8(),
        2 => r64.to16(),
        4 => r64.to32(),
        8 => r64,
        else => unreachable,
    };
}

pub fn gpReg64(pr: PhysReg) Register {
    return gp_to_bits[pr.index()];
}

/// Returns the 4-bit x86-64 hardware register encoding (`rax=0..r15=15`) for GP `PhysReg`.
pub inline fn gpRegHwId(pr: PhysReg) u4 {
    return gp_to_hw_id[pr.index()];
}

/// Returns the 5-bit x86-64 hardware vector register index (`0..31`) for FP `PhysReg`.
pub inline fn fpRegHwId(pr: PhysReg) u5 {
    assert(pr.index() < 32);
    return @intCast(pr.index());
}

pub fn fpReg(pr: PhysReg) Register {
    return fp_to_bits[pr.index()];
}

pub fn fpReg256(pr: PhysReg) Register {
    return fp_to_bits[pr.index()].to256();
}

pub fn fpReg512(pr: PhysReg) Register {
    return fp_to_bits[pr.index()].to512();
}

pub fn fpRegWidth(pr: PhysReg, byte_size: u8) Register {
    return switch (byte_size) {
        64 => fp_to_bits[pr.index()].to512(),
        32 => fp_to_bits[pr.index()].to256(),
        else => fp_to_bits[pr.index()],
    };
}

pub fn memSize(byte_size: u8) bits.Memory.Size {
    return switch (byte_size) {
        1 => .byte,
        2 => .word,
        4 => .dword,
        8 => .qword,
        16 => .xword,
        32 => .yword,
        64 => .zword,
        else => unreachable,
    };
}
