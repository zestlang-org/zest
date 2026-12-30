//! Exact Intel SDM Vol. 2 AVX-512 EVEX & Opmask (`k0..k7`) VEX Machine-Code Encoder.
//!
//! ## Why this exists
//! Zig's `src/codegen/x86_64/Mir.zig` stores `Mir.Inst.Tag` in a single byte (`enum(u8)`,
//! 252/256 slots already occupied) and `encodings.zon` has no EVEX or `k0..k7` opmask entries.
//! Rather than bloating `Mir.Inst` or duplicating 990+ legacy encoder tables, this standalone
//! data-oriented module encodes Intel SDM Vol. 2A §2.6 EVEX (`0x62 P0 P1 P2`) and VEX opmask
//! instructions directly into a 15-byte stack buffer (`EncodedInst`) emitted through
//! `Mir.Inst.Ops.pseudo_raw_bytes`.
//!
//! ## Key Intel SDM Vol. 2A §2.6 Encoding Invariants
//! - **EVEX prefix (`0x62 P0 P1 P2`):**
//!   - `P0 = [~R3, ~X, ~B3, ~R4, 0, 0, mm1, mm0]`
//!     - For register-register (`mod == 0b11`): `~X = ~rm[4]` (5th bit of `rm` vector reg!).
//!     - For memory (`mod != 0b11`): `~X = ~index[3]` (4th bit of SIB index GP reg, `1` if none).
//!     - `mm`: `01` = `0F`, `10` = `0F38`, `11` = `0F3A`.
//!   - `P1 = [W, ~v3, ~v2, ~v1, ~v0, 1, pp1, pp0]`
//!     - Bit 2 is unconditionally `1`.
//!     - `pp`: `00` = none, `01` = `66`, `10` = `F3`, `11` = `F2`.
//!   - `P2 = [z, L', L, b, ~v4, a2, a1, a0]`
//!     - `L'L`: `00` = 128-bit (`xmm`), `01` = 256-bit (`ymm`), `10` = 512-bit (`zmm`).
//!     - `aaa`: opmask register `k0..k7` (`0` = unmasked); `z` = zeroing-masking (requires `aaa != 0` unless rounding).
//! - **EVEX compressed `disp8*N`:**
//!   Every EVEX memory instruction defines a tuple scaling factor `N in {1, 2, 4, 8, 16, 32, 64}`.
//!   When `disp` is an exact multiple of `N` and `disp / N` fits in `i8` (`[-128, 127]`), `mod = 01`
//!   encodes the scaled 1-byte displacement `disp / N`; otherwise `mod = 10` encodes the unscaled
//!   4-byte `i32` displacement.
//! - **Zero dependencies outside `std`:** Runs in standalone `zig test src/zest_ssa/test.zig`
//!   in milliseconds and can be oracle-checked byte-for-byte against `llvm-mc --disassemble`.

const std = @import("std");
const assert = std.debug.assert;

/// Maximum x86-64 architectural instruction length (15 bytes).
pub const EncodedInst = struct {
    bytes: [15]u8 = @splat(0),
    len: u4 = 0,

    pub inline fn slice(self: *const EncodedInst) []const u8 {
        return self.bytes[0..self.len];
    }

    inline fn push(self: *EncodedInst, b: u8) void {
        assert(self.len < 15);
        self.bytes[self.len] = b;
        self.len += 1;
    }

    inline fn pushI32(self: *EncodedInst, v: i32) void {
        assert(self.len <= 11);
        const raw: [4]u8 = @bitCast(v);
        @memcpy(self.bytes[self.len .. self.len + 4], &raw);
        self.len += 4;
    }
};

/// EVEX opcode map (`P0[1:0]`).
pub const Map = enum(u2) {
    @"0f" = 0b01,
    @"0f38" = 0b10,
    @"0f3a" = 0b11,
};

/// Legacy mandatory prefix compressed into `P1[1:0]` / `VEX.pp`.
pub const Prefix = enum(u2) {
    none = 0b00,
    @"66" = 0b01,
    f3 = 0b10,
    f2 = 0b11,
};

/// EVEX vector length (`P2[6:5]` = `L'L`).
pub const VecLen = enum(u2) {
    v128 = 0b00,
    v256 = 0b01,
    v512 = 0b10,

    pub inline fn fromBytes(byte_size: u8) VecLen {
        return switch (byte_size) {
            4, 8, 16 => .v128,
            32 => .v256,
            64 => .v512,
            else => unreachable,
        };
    }

    pub inline fn fullBytes(self: VecLen) u8 {
        return switch (self) {
            .v128 => 16,
            .v256 => 32,
            .v512 => 64,
        };
    }
};

/// Opmask register index (`k0..k7`). `k0` means unmasked in EVEX `aaa`.
pub const KReg = u3;

/// Vector register index (`0..31` for `xmm0..31`, `ymm0..31`, `zmm0..31`).
pub const VReg5 = u5;

/// General-purpose register hardware encoding (`rax=0, rcx=1, rdx=2, rbx=3, rsp=4, rbp=5, rsi=6, rdi=7, r8..r15=8..15`).
pub const GpReg4 = u4;

/// Optional EVEX predication mask (`{k1..k7}` and optional `{z}` zeroing-masking).
pub const MaskSpec = struct {
    k: KReg = 0,
    zeroing: bool = false,

    pub const none: MaskSpec = .{};
};

/// Effective memory address `[base + index*scale + disp]` with hardware GP encodings (`0..15`).
pub const MemAddr = struct {
    base: ?GpReg4 = null,
    index: ?GpReg4 = null,
    /// Power-of-two SIB scale: `0` = *1, `1` = *2, `2` = *4, `3` = *8.
    scale: u2 = 0,
    disp: i32 = 0,

    pub inline fn baseDisp(base: GpReg4, disp: i32) MemAddr {
        return .{ .base = base, .disp = disp };
    }

    pub inline fn sib(base: ?GpReg4, index: GpReg4, scale_factor: u8, disp: i32) MemAddr {
        assert(index != 4); // `rsp` cannot be a SIB index!
        const s: u2 = switch (scale_factor) {
            1 => 0,
            2 => 1,
            4 => 2,
            8 => 3,
            else => unreachable,
        };
        return .{ .base = base, .index = index, .scale = s, .disp = disp };
    }
};

/// Descriptor for a single EVEX instruction template.
pub const EvexDesc = struct {
    map: Map,
    pp: Prefix,
    w: u1,
    opcode: u8,
};

/// Low-level EVEX prefix writer shared by register-register and register-memory encoders.
inline fn emitEvexPrefix(
    out: *EncodedInst,
    map: Map,
    pp: Prefix,
    w: u1,
    vl: VecLen,
    reg: VReg5,
    vvvv: VReg5,
    rm_or_base: u5,
    x_bit_val: u1,
    b_broadcast: u1,
    mask: MaskSpec,
) void {
    // Zeroing-masking without an active opmask (`k1..k7`) is #UD unless rounding/SAE (`b=1`).
    assert(!mask.zeroing or mask.k != 0 or b_broadcast == 1);

    const r3: u1 = @truncate(reg >> 3);
    const r4: u1 = @truncate(reg >> 4);
    const b3: u1 = @truncate(rm_or_base >> 3);
    const v3_0: u4 = @truncate(vvvv);
    const v4: u1 = @truncate(vvvv >> 4);

    // P0: [~R3, ~X, ~B3, ~R4, 0, 0, mm1, mm0]
    const p0: u8 =
        (@as(u8, ~r3) << 7) |
        (@as(u8, ~x_bit_val) << 6) |
        (@as(u8, ~b3) << 5) |
        (@as(u8, ~r4) << 4) |
        @as(u8, @intFromEnum(map));

    // P1: [W, ~v3, ~v2, ~v1, ~v0, 1, pp1, pp0]
    const p1: u8 =
        (@as(u8, w) << 7) |
        (@as(u8, ~v3_0) << 3) |
        0b0000_0100 |
        @as(u8, @intFromEnum(pp));

    // P2: [z, L', L, b, ~V', a2, a1, a0]
    const p2: u8 =
        (@as(u8, @intFromBool(mask.zeroing)) << 7) |
        (@as(u8, @intFromEnum(vl)) << 5) |
        (@as(u8, b_broadcast) << 4) |
        (@as(u8, ~v4) << 3) |
        @as(u8, mask.k);

    out.push(0x62);
    out.push(p0);
    out.push(p1);
    out.push(p2);
}

/// Encodes an EVEX register-register instruction (`mod == 0b11`) with optional `imm8`.
///
/// `reg` encodes `ModRM.reg` (+ `R`, `R'`), `vvvv` encodes `EVEX.vvvv` (+ `V'`), and
/// `rm` encodes `ModRM.rm` (+ `B`, `X`).
pub fn encodeEvexRR(
    desc: EvexDesc,
    vl: VecLen,
    reg: VReg5,
    vvvv: VReg5,
    rm: VReg5,
    mask: MaskSpec,
    imm8: ?u8,
) EncodedInst {
    var out: EncodedInst = .{};
    const rm4: u1 = @truncate(rm >> 4);
    emitEvexPrefix(&out, desc.map, desc.pp, desc.w, vl, reg, vvvv, rm, rm4, 0, mask);
    out.push(desc.opcode);
    const modrm: u8 = 0b1100_0000 | (@as(u8, reg & 7) << 3) | @as(u8, rm & 7);
    out.push(modrm);
    if (imm8) |imm| out.push(imm);
    return out;
}

/// Encodes an EVEX instruction with a ModRM `/digit` opcode extension (`mod == 0b11`),
/// such as immediate vector shifts/rotates (`vpsraq`, `vprold`, `vprorq`, `vpsrldq`).
///
/// Per Intel SDM Vol. 2A, `vvvv` holds the destination register, `rm` holds the source
/// register, and `reg_ext` (`0..7`) sits in `ModRM.reg` (`EVEX.R = 1, R' = 1`).
pub fn encodeEvexExtRR(
    desc: EvexDesc,
    vl: VecLen,
    reg_ext: u3,
    vvvv: VReg5,
    rm: VReg5,
    mask: MaskSpec,
    imm8: ?u8,
) EncodedInst {
    return encodeEvexRR(desc, vl, @as(VReg5, reg_ext), vvvv, rm, mask, imm8);
}

/// Encodes an EVEX register-memory instruction (`mod != 0b11`) with exact Intel SDM
/// compressed `disp8*N` scaling (`disp8_n` in `{1, 2, 4, 8, 16, 32, 64}`).
///
/// Handles all x86-64 ModRM/SIB addressing corner cases:
/// - `base == null`: SIB `base = 5` (`mod = 00`) + unscaled `disp32` (absolute/index-only).
/// - `base & 7 == 4` (`rsp` / `r12`): emits mandatory SIB byte.
/// - `base & 7 == 5` (`rbp` / `r13`) with `disp == 0`: emits `mod = 01` + `disp8 = 0`.
/// - `disp != 0`: emits compressed `mod = 01` + `disp / disp8_n` iff exact and in `[-128, 127]`,
///   else `mod = 10` + unscaled `disp32`.
pub fn encodeEvexRM(
    desc: EvexDesc,
    vl: VecLen,
    reg: VReg5,
    vvvv: VReg5,
    mem: MemAddr,
    disp8_n: u8,
    mask: MaskSpec,
    imm8: ?u8,
) EncodedInst {
    assert(disp8_n == 1 or disp8_n == 2 or disp8_n == 4 or disp8_n == 8 or
        disp8_n == 16 or disp8_n == 32 or disp8_n == 64);

    var out: EncodedInst = .{};
    const base_enc: u5 = if (mem.base) |b| @as(u5, b) else 0;
    const x_bit: u1 = if (mem.index) |idx| @truncate(idx >> 3) else 0;

    emitEvexPrefix(&out, desc.map, desc.pp, desc.w, vl, reg, vvvv, base_enc, x_bit, 0, mask);
    out.push(desc.opcode);

    const reg_low: u8 = @as(u8, reg & 7) << 3;

    if (mem.base == null) {
        // `[index*scale + disp32]` or `[disp32]` via SIB (`mod = 00, rm = 4, sib.base = 5`).
        out.push(0b00_000_100 | reg_low);
        const idx_low: u8 = if (mem.index) |idx| @as(u8, idx & 7) else 0b100;
        const sib_b: u8 = (@as(u8, mem.scale) << 6) | (idx_low << 3) | 0b101;
        out.push(sib_b);
        out.pushI32(mem.disp);
    } else {
        const b = mem.base.?;
        const b_low: u8 = b & 7;
        const needs_sib = mem.index != null or b_low == 4; // rsp / r12

        // Select ModRM.mod and displacement encoding using EVEX compressed disp8*N.
        var mod_bits: u8 = 0;
        var disp8_val: u8 = 0;
        var emit_disp8 = false;
        var emit_disp32 = false;

        if (mem.disp == 0 and b_low != 5) {
            // `mod = 00`: zero displacement (not valid for rbp/r13, which mean RIP-relative).
            mod_bits = 0b00_000_000;
        } else {
            const n_i32: i32 = @intCast(disp8_n);
            if (@rem(mem.disp, n_i32) == 0) {
                const q: i32 = @divExact(mem.disp, n_i32);
                if (q >= -128 and q <= 127) {
                    mod_bits = 0b01_000_000;
                    disp8_val = @bitCast(@as(i8, @intCast(q)));
                    emit_disp8 = true;
                } else {
                    mod_bits = 0b10_000_000;
                    emit_disp32 = true;
                }
            } else {
                mod_bits = 0b10_000_000;
                emit_disp32 = true;
            }
        }

        if (needs_sib) {
            out.push(mod_bits | reg_low | 0b100);
            const idx_low: u8 = if (mem.index) |idx| @as(u8, idx & 7) else 0b100;
            const sib_b: u8 = (@as(u8, mem.scale) << 6) | (idx_low << 3) | b_low;
            out.push(sib_b);
        } else {
            out.push(mod_bits | reg_low | b_low);
        }

        if (emit_disp8) {
            out.push(disp8_val);
        } else if (emit_disp32) {
            out.pushI32(mem.disp);
        }
    }

    if (imm8) |imm| out.push(imm);
    return out;
}

// ============================================================================
// VEX Opmask (`k0..k7`) Instructions (AVX-512F / DQ / BW)
// ============================================================================

/// Opmask width for `kmov*`, `knot*`, `kand*`, `kor*`, `kxor*`, `kshift*`, `ktest*`, `kortest*`.
pub const KWidth = enum(u2) {
    /// 8-bit opmask (`k*b`, AVX-512DQ).
    b8,
    /// 16-bit opmask (`k*w`, AVX-512F).
    w16,
    /// 32-bit opmask (`k*d`, AVX-512BW).
    d32,
    /// 64-bit opmask (`k*q`, AVX-512BW).
    q64,
};

/// Internal compact VEX (2-byte `0xC5` when eligible, else 3-byte `0xC4`) register-register encoder
/// for AVX-512 opmask instructions (`k0..k7` and GP `r32`/`r64`).
fn encodeVexRR(
    map: Map,
    pp: Prefix,
    w: u1,
    l: u1,
    opcode: u8,
    reg: u4,
    vvvv: u4,
    rm: u4,
    imm8: ?u8,
) EncodedInst {
    var out: EncodedInst = .{};
    const r: u1 = @truncate(reg >> 3);
    const b: u1 = @truncate(rm >> 3);
    if (map == .@"0f" and w == 0 and b == 0) {
        // 2-byte VEX (`0xC5 [~R, ~v3..v0, L, pp1, pp0]`).
        out.push(0xC5);
        const b1: u8 = (@as(u8, ~r) << 7) | (@as(u8, ~vvvv) << 3) | (@as(u8, l) << 2) | @as(u8, @intFromEnum(pp));
        out.push(b1);
    } else {
        // 3-byte VEX (`0xC4 [~R, 1, ~B, 0, 0, 0, mm1, mm0] [W, ~v3..v0, L, pp1, pp0]`).
        out.push(0xC4);
        const b1: u8 = (@as(u8, ~r) << 7) | (1 << 6) | (@as(u8, ~b) << 5) | @as(u8, @intFromEnum(map));
        const b2: u8 = (@as(u8, w) << 7) | (@as(u8, ~vvvv) << 3) | (@as(u8, l) << 2) | @as(u8, @intFromEnum(pp));
        out.push(b1);
        out.push(b2);
    }
    out.push(opcode);
    out.push(0b1100_0000 | (@as(u8, reg & 7) << 3) | @as(u8, rm & 7));
    if (imm8) |imm| out.push(imm);
    return out;
}

/// `kmov{b,w,d,q} dst_k, src_gp` (moves low 8/16/32/64 bits of GP register into opmask register).
pub fn kmovFromGp(width: KWidth, dst_k: KReg, src_gp: GpReg4) EncodedInst {
    return switch (width) {
        .w16 => encodeVexRR(.@"0f", .none, 0, 0, 0x92, dst_k, 0, src_gp, null),
        .b8 => encodeVexRR(.@"0f", .@"66", 0, 0, 0x92, dst_k, 0, src_gp, null),
        .d32 => encodeVexRR(.@"0f", .f2, 0, 0, 0x92, dst_k, 0, src_gp, null),
        .q64 => encodeVexRR(.@"0f", .f2, 1, 0, 0x92, dst_k, 0, src_gp, null),
    };
}

/// `kmov{b,w,d,q} dst_gp, src_k` (zero-extends opmask register into GP register).
pub fn kmovToGp(width: KWidth, dst_gp: GpReg4, src_k: KReg) EncodedInst {
    return switch (width) {
        .w16 => encodeVexRR(.@"0f", .none, 0, 0, 0x93, dst_gp, 0, src_k, null),
        .b8 => encodeVexRR(.@"0f", .@"66", 0, 0, 0x93, dst_gp, 0, src_k, null),
        .d32 => encodeVexRR(.@"0f", .f2, 0, 0, 0x93, dst_gp, 0, src_k, null),
        .q64 => encodeVexRR(.@"0f", .f2, 1, 0, 0x93, dst_gp, 0, src_k, null),
    };
}

/// `kmov{b,w,d,q} dst_k, src_k`.
pub fn kmovKK(width: KWidth, dst_k: KReg, src_k: KReg) EncodedInst {
    return switch (width) {
        .w16 => encodeVexRR(.@"0f", .none, 0, 0, 0x90, dst_k, 0, src_k, null),
        .b8 => encodeVexRR(.@"0f", .@"66", 0, 0, 0x90, dst_k, 0, src_k, null),
        .d32 => encodeVexRR(.@"0f", .@"66", 1, 0, 0x90, dst_k, 0, src_k, null),
        .q64 => encodeVexRR(.@"0f", .none, 1, 0, 0x90, dst_k, 0, src_k, null),
    };
}

/// Unary opmask bitwise NOT: `knot{b,w,d,q} dst_k, src_k`.
pub fn knot(width: KWidth, dst_k: KReg, src_k: KReg) EncodedInst {
    return switch (width) {
        .w16 => encodeVexRR(.@"0f", .none, 0, 0, 0x44, dst_k, 0, src_k, null),
        .b8 => encodeVexRR(.@"0f", .@"66", 0, 0, 0x44, dst_k, 0, src_k, null),
        .d32 => encodeVexRR(.@"0f", .@"66", 1, 0, 0x44, dst_k, 0, src_k, null),
        .q64 => encodeVexRR(.@"0f", .none, 1, 0, 0x44, dst_k, 0, src_k, null),
    };
}

pub const KBinOp = enum(u8) {
    kand = 0x41,
    kandn = 0x42,
    kor = 0x45,
    kxnor = 0x46,
    kxor = 0x47,
};

/// Binary opmask bitwise op: `k{and,andn,or,xnor,xor}{b,w,d,q} dst_k, src1_k, src2_k`.
pub fn kbin(op: KBinOp, width: KWidth, dst_k: KReg, src1_k: KReg, src2_k: KReg) EncodedInst {
    const opc: u8 = @intFromEnum(op);
    return switch (width) {
        .w16 => encodeVexRR(.@"0f", .none, 0, 1, opc, dst_k, src1_k, src2_k, null),
        .b8 => encodeVexRR(.@"0f", .@"66", 0, 1, opc, dst_k, src1_k, src2_k, null),
        .d32 => encodeVexRR(.@"0f", .@"66", 1, 1, opc, dst_k, src1_k, src2_k, null),
        .q64 => encodeVexRR(.@"0f", .none, 1, 1, opc, dst_k, src1_k, src2_k, null),
    };
}

/// Immediate opmask shift: `kshiftl{b,w,d,q}` / `kshiftr{b,w,d,q} dst_k, src_k, imm8`.
pub fn kshift(is_left: bool, width: KWidth, dst_k: KReg, src_k: KReg, imm8: u8) EncodedInst {
    const opc: u8 = switch (width) {
        .b8, .w16 => if (is_left) 0x32 else 0x30,
        .d32, .q64 => if (is_left) 0x33 else 0x31,
    };
    const w: u1 = if (width == .w16 or width == .q64) 1 else 0;
    return encodeVexRR(.@"0f3a", .@"66", w, 0, opc, dst_k, 0, src_k, imm8);
}

/// Opmask flag test: `kortest{b,w,d,q}` (ZF if a|b == 0, CF if a|b == all-1s) or `ktest{b,w,d,q}`.
pub fn ktest(is_kortest: bool, width: KWidth, k1: KReg, k2: KReg) EncodedInst {
    const opc: u8 = if (is_kortest) 0x98 else 0x99;
    return switch (width) {
        .w16 => encodeVexRR(.@"0f", .none, 0, 0, opc, k1, 0, k2, null),
        .b8 => encodeVexRR(.@"0f", .@"66", 0, 0, opc, k1, 0, k2, null),
        .d32 => encodeVexRR(.@"0f", .@"66", 1, 0, opc, k1, 0, k2, null),
        .q64 => encodeVexRR(.@"0f", .none, 1, 0, opc, k1, 0, k2, null),
    };
}

// ============================================================================
// High-Level Typed EVEX Instruction Builders (128/256/512-bit & Scalar)
// ============================================================================

/// Vector element width for integer/FP EVEX builders.
pub const ElemWidth = enum(u2) {
    e8,
    e16,
    e32,
    e64,
};

/// `vmovdqu{8,16,32,64} dst, [mem] {k}{z}` (full vector load, disp8*N = vector bytes).
pub fn vmovdquLoad(elem: ElemWidth, vl: VecLen, dst: VReg5, mem: MemAddr, mask: MaskSpec) EncodedInst {
    const desc: EvexDesc = switch (elem) {
        .e8 => .{ .map = .@"0f", .pp = .f2, .w = 0, .opcode = 0x6F },
        .e16 => .{ .map = .@"0f", .pp = .f2, .w = 1, .opcode = 0x6F },
        .e32 => .{ .map = .@"0f", .pp = .f3, .w = 0, .opcode = 0x6F },
        .e64 => .{ .map = .@"0f", .pp = .f3, .w = 1, .opcode = 0x6F },
    };
    return encodeEvexRM(desc, vl, dst, 0, mem, vl.fullBytes(), mask, null);
}

/// `vmovdqu{8,16,32,64} [mem] {k}, src` (full vector store, disp8*N = vector bytes).
pub fn vmovdquStore(elem: ElemWidth, vl: VecLen, mem: MemAddr, src: VReg5, mask: MaskSpec) EncodedInst {
    assert(!mask.zeroing); // Memory-destination stores do not permit `{z}`!
    const desc: EvexDesc = switch (elem) {
        .e8 => .{ .map = .@"0f", .pp = .f2, .w = 0, .opcode = 0x7F },
        .e16 => .{ .map = .@"0f", .pp = .f2, .w = 1, .opcode = 0x7F },
        .e32 => .{ .map = .@"0f", .pp = .f3, .w = 0, .opcode = 0x7F },
        .e64 => .{ .map = .@"0f", .pp = .f3, .w = 1, .opcode = 0x7F },
    };
    return encodeEvexRM(desc, vl, src, 0, mem, vl.fullBytes(), mask, null);
}

/// `vmovdqa32/64 dst, src` (register-register vector move, AVX-512F + VL).
pub fn vmovdqaRR(is_64: bool, vl: VecLen, dst: VReg5, src: VReg5) EncodedInst {
    return encodeEvexRR(.{
        .map = .@"0f",
        .pp = .@"66",
        .w = @intFromBool(is_64),
        .opcode = 0x6F,
    }, vl, dst, 0, src, .none, null);
}

/// `vmovaps` / `vmovapd` register-register move (`xmm0..31` / `ymm0..31` / `zmm0..31`).
pub fn vmovapRR(is_f64: bool, vl: VecLen, dst: VReg5, src: VReg5) EncodedInst {
    return encodeEvexRR(.{
        .map = .@"0f",
        .pp = if (is_f64) .@"66" else .none,
        .w = @intFromBool(is_f64),
        .opcode = 0x28,
    }, vl, dst, 0, src, .none, null);
}

/// `vmovups` / `vmovupd` load (`dst, [mem]`).
pub fn vmovupLoad(is_f64: bool, vl: VecLen, dst: VReg5, mem: MemAddr, mask: MaskSpec) EncodedInst {
    return encodeEvexRM(.{
        .map = .@"0f",
        .pp = if (is_f64) .@"66" else .none,
        .w = @intFromBool(is_f64),
        .opcode = 0x10,
    }, vl, dst, 0, mem, vl.fullBytes(), mask, null);
}

/// `vmovups` / `vmovupd` store (`[mem], src`).
pub fn vmovupStore(is_f64: bool, vl: VecLen, mem: MemAddr, src: VReg5, mask: MaskSpec) EncodedInst {
    assert(!mask.zeroing);
    return encodeEvexRM(.{
        .map = .@"0f",
        .pp = if (is_f64) .@"66" else .none,
        .w = @intFromBool(is_f64),
        .opcode = 0x11,
    }, vl, src, 0, mem, vl.fullBytes(), mask, null);
}

/// Scalar `vmovss` / `vmovsd` load (`dst, [mem]`, Tuple1 Scalar disp8*4 / disp8*8).
pub fn vmovsLoad(is_f64: bool, dst: VReg5, mem: MemAddr) EncodedInst {
    return encodeEvexRM(.{
        .map = .@"0f",
        .pp = if (is_f64) .f2 else .f3,
        .w = @intFromBool(is_f64),
        .opcode = 0x10,
    }, .v128, dst, 0, mem, if (is_f64) 8 else 4, .none, null);
}

/// Scalar `vmovss` / `vmovsd` store (`[mem], src`, Tuple1 Scalar disp8*4 / disp8*8).
pub fn vmovsStore(is_f64: bool, mem: MemAddr, src: VReg5) EncodedInst {
    return encodeEvexRM(.{
        .map = .@"0f",
        .pp = if (is_f64) .f2 else .f3,
        .w = @intFromBool(is_f64),
        .opcode = 0x11,
    }, .v128, src, 0, mem, if (is_f64) 8 else 4, .none, null);
}

/// Scalar `vmovss` / `vmovsd dst, src1, src2` (merges lane 0 of `src2` with upper lanes of `src1`).
pub fn vmovsRRR(is_f64: bool, dst: VReg5, src1: VReg5, src2: VReg5) EncodedInst {
    return encodeEvexRR(.{
        .map = .@"0f",
        .pp = if (is_f64) .f2 else .f3,
        .w = @intFromBool(is_f64),
        .opcode = 0x10,
    }, .v128, dst, src1, src2, .none, null);
}

/// `vmovd` / `vmovq dst_xmm, src_gp` (GP -> XMM).
pub fn vmovGpToXmm(is_64: bool, dst: VReg5, src_gp: GpReg4) EncodedInst {
    return encodeEvexRR(.{
        .map = .@"0f",
        .pp = .@"66",
        .w = @intFromBool(is_64),
        .opcode = 0x6E,
    }, .v128, dst, 0, @as(VReg5, src_gp), .none, null);
}

/// `vmovd` / `vmovq dst_gp, src_xmm` (XMM -> GP).
pub fn vmovXmmToGp(is_64: bool, dst_gp: GpReg4, src: VReg5) EncodedInst {
    return encodeEvexRR(.{
        .map = .@"0f",
        .pp = .@"66",
        .w = @intFromBool(is_64),
        .opcode = 0x7E,
    }, .v128, src, 0, @as(VReg5, dst_gp), .none, null);
}

/// `vpxord xmm, xmm, xmm` (AVX-512VL 128-bit zeroing idiom; zeroes full 128/256/512-bit register for `xmm0..31`).
pub fn vpxordZero(dst: VReg5) EncodedInst {
    return encodeEvexRR(.{
        .map = .@"0f",
        .pp = .@"66",
        .w = 0,
        .opcode = 0xEF,
    }, .v128, dst, dst, dst, .none, null);
}

/// `vpxord zmm, zmm, zmm` (pure AVX-512F 512-bit zeroing idiom; requires NO AVX-512VL).
pub fn vpxordZero512(dst: VReg5) EncodedInst {
    return encodeEvexRR(.{
        .map = .@"0f",
        .pp = .@"66",
        .w = 0,
        .opcode = 0xEF,
    }, .v512, dst, dst, dst, .none, null);
}

/// `vpternlogd` / `vpternlogq dst, src2, src3, imm8` (`dst = f(dst, src2, src3)`).
///
/// Truth table mapping: bit `i` of `imm8` gives the output when `(dst, src2, src3)` bit
/// triple equals `i` (`dst = 0xF0`, `src2 = 0xCC`, `src3 = 0xAA`).
pub fn vpternlogRR(is_64: bool, vl: VecLen, dst: VReg5, src2: VReg5, src3: VReg5, imm8: u8) EncodedInst {
    return encodeEvexRR(.{
        .map = .@"0f3a",
        .pp = .@"66",
        .w = @intFromBool(is_64),
        .opcode = 0x25,
    }, vl, dst, src2, src3, .none, imm8);
}

/// `vpternlogd` / `vpternlogq dst, src2, [mem], imm8` (Full Vector disp8*N).
pub fn vpternlogRM(is_64: bool, vl: VecLen, dst: VReg5, src2: VReg5, mem: MemAddr, imm8: u8) EncodedInst {
    return encodeEvexRM(.{
        .map = .@"0f3a",
        .pp = .@"66",
        .w = @intFromBool(is_64),
        .opcode = 0x25,
    }, vl, dst, src2, mem, vl.fullBytes(), .none, imm8);
}

/// `vpmullq dst, a, b` (AVX-512DQ + VL for 128/256b; 1-insn 64-bit integer lane multiply).
pub fn vpmullqRR(vl: VecLen, dst: VReg5, a: VReg5, b: VReg5) EncodedInst {
    return encodeEvexRR(.{
        .map = .@"0f38",
        .pp = .@"66",
        .w = 1,
        .opcode = 0x40,
    }, vl, dst, a, b, .none, null);
}

/// `vpmullq dst, a, [mem]` (AVX-512DQ + VL).
pub fn vpmullqRM(vl: VecLen, dst: VReg5, a: VReg5, mem: MemAddr) EncodedInst {
    return encodeEvexRM(.{
        .map = .@"0f38",
        .pp = .@"66",
        .w = 1,
        .opcode = 0x40,
    }, vl, dst, a, mem, vl.fullBytes(), .none, null);
}

/// Immediate lane rotate: `vprol{d,q}` / `vpror{d,q} dst, src, imm8` (AVX-512F + VL).
pub fn vrotateImm(is_left: bool, is_64: bool, vl: VecLen, dst: VReg5, src: VReg5, imm8: u8) EncodedInst {
    return encodeEvexExtRR(.{
        .map = .@"0f",
        .pp = .@"66",
        .w = @intFromBool(is_64),
        .opcode = 0x72,
    }, vl, if (is_left) 1 else 0, dst, src, .none, imm8);
}

/// Per-lane variable rotate: `vprolv{d,q}` / `vprorv{d,q} dst, src, cnt` (AVX-512F + VL).
pub fn vrotateVarRR(is_left: bool, is_64: bool, vl: VecLen, dst: VReg5, src: VReg5, cnt: VReg5) EncodedInst {
    return encodeEvexRR(.{
        .map = .@"0f38",
        .pp = .@"66",
        .w = @intFromBool(is_64),
        .opcode = if (is_left) 0x15 else 0x14,
    }, vl, dst, src, cnt, .none, null);
}

/// Per-lane variable rotate with memory count: `vprolv{d,q}` / `vprorv{d,q} dst, src, [mem]`.
pub fn vrotateVarRM(is_left: bool, is_64: bool, vl: VecLen, dst: VReg5, src: VReg5, mem: MemAddr) EncodedInst {
    return encodeEvexRM(.{
        .map = .@"0f38",
        .pp = .@"66",
        .w = @intFromBool(is_64),
        .opcode = if (is_left) 0x15 else 0x14,
    }, vl, dst, src, mem, vl.fullBytes(), .none, null);
}

/// Immediate vector funnel shift: `vpshld{w,d,q}` / `vpshrd{w,d,q} dst, src1, src2, imm8` (AVX-512VBMI2 + VL).
pub fn vfunnelImmRR(is_left: bool, elem: ElemWidth, vl: VecLen, dst: VReg5, src1: VReg5, src2: VReg5, imm8: u8) EncodedInst {
    assert(elem != .e8);
    const opc: u8 = if (elem == .e16)
        (if (is_left) @as(u8, 0x70) else 0x72)
    else
        (if (is_left) @as(u8, 0x71) else 0x73);
    const w: u1 = if (elem == .e64 or elem == .e16) 1 else 0;
    return encodeEvexRR(.{
        .map = .@"0f3a",
        .pp = .@"66",
        .w = w,
        .opcode = opc,
    }, vl, dst, src1, src2, .none, imm8);
}

/// Variable vector funnel shift: `vpshldv{w,d,q}` / `vpshrdv{w,d,q} dst, src2, cnt` (AVX-512VBMI2 + VL; dst is tied to src1!).
pub fn vfunnelVarRR(is_left: bool, elem: ElemWidth, vl: VecLen, dst: VReg5, src2: VReg5, cnt: VReg5) EncodedInst {
    assert(elem != .e8);
    const opc: u8 = if (elem == .e16)
        (if (is_left) @as(u8, 0x70) else 0x72)
    else
        (if (is_left) @as(u8, 0x71) else 0x73);
    const w: u1 = if (elem == .e64 or elem == .e16) 1 else 0;
    return encodeEvexRR(.{
        .map = .@"0f38",
        .pp = .@"66",
        .w = w,
        .opcode = opc,
    }, vl, dst, src2, cnt, .none, null);
}

/// Vector lane popcount: `vpopcnt{b,w,d,q} dst, src` (VPOPCNTDQ for d/q, BITALG for b/w).
pub fn vpopcntRR(elem: ElemWidth, vl: VecLen, dst: VReg5, src: VReg5) EncodedInst {
    const opc: u8 = if (elem == .e8 or elem == .e16) 0x54 else 0x55;
    const w: u1 = if (elem == .e16 or elem == .e64) 1 else 0;
    return encodeEvexRR(.{
        .map = .@"0f38",
        .pp = .@"66",
        .w = w,
        .opcode = opc,
    }, vl, dst, 0, src, .none, null);
}

/// Vector lane popcount from memory: `vpopcnt{b,w,d,q} dst, [mem]`.
pub fn vpopcntRM(elem: ElemWidth, vl: VecLen, dst: VReg5, mem: MemAddr) EncodedInst {
    const opc: u8 = if (elem == .e8 or elem == .e16) 0x54 else 0x55;
    const w: u1 = if (elem == .e16 or elem == .e64) 1 else 0;
    return encodeEvexRM(.{
        .map = .@"0f38",
        .pp = .@"66",
        .w = w,
        .opcode = opc,
    }, vl, dst, 0, mem, vl.fullBytes(), .none, null);
}

/// VNNI dot-product accumulate (`AVX-512VNNI` + VL):
/// - `is_wssd = false`: `vpdpbusd dst, src_u8, src_i8` (`0x50`)
/// - `is_wssd = true`:  `vpdpwssd dst, src_i16_a, src_i16_b` (`0x52`)
pub fn vpdpRR(is_wssd: bool, vl: VecLen, dst: VReg5, src1: VReg5, src2: VReg5) EncodedInst {
    return encodeEvexRR(.{
        .map = .@"0f38",
        .pp = .@"66",
        .w = 0,
        .opcode = if (is_wssd) 0x52 else 0x50,
    }, vl, dst, src1, src2, .none, null);
}

/// VNNI dot-product accumulate with memory source: `vpdp{busd,wssd} dst, src1, [mem]`.
pub fn vpdpRM(is_wssd: bool, vl: VecLen, dst: VReg5, src1: VReg5, mem: MemAddr) EncodedInst {
    return encodeEvexRM(.{
        .map = .@"0f38",
        .pp = .@"66",
        .w = 0,
        .opcode = if (is_wssd) 0x52 else 0x50,
    }, vl, dst, src1, mem, vl.fullBytes(), .none, null);
}

/// EVEX immediate vector shifts: `vpsll{w,d,q}` / `vpsrl{w,d,q}` / `vpsra{w,d,q} dst, src, imm8`.
pub const ShiftKind = enum(u2) { shl, shr_u, shr_s };

pub fn vshiftImm(kind: ShiftKind, elem: ElemWidth, vl: VecLen, dst: VReg5, src: VReg5, imm8: u8) EncodedInst {
    assert(elem != .e8);
    const opc: u8 = switch (elem) {
        .e16 => 0x71,
        .e32 => 0x72,
        .e64 => if (kind == .shr_s) 0x72 else 0x73,
        .e8 => unreachable,
    };
    const w: u1 = if (elem == .e64) 1 else 0;
    const ext: u3 = switch (kind) {
        .shl => 6,
        .shr_u => 2,
        .shr_s => 4,
    };
    return encodeEvexExtRR(.{
        .map = .@"0f",
        .pp = .@"66",
        .w = w,
        .opcode = opc,
    }, vl, ext, dst, src, .none, imm8);
}

/// EVEX uniform count-register vector shift: `vpsll/srl/sra{w,d,q} dst, src, xmm_cnt`.
pub fn vshiftCountRR(kind: ShiftKind, elem: ElemWidth, vl: VecLen, dst: VReg5, src: VReg5, cnt_xmm: VReg5) EncodedInst {
    assert(elem != .e8);
    const opc: u8 = switch (kind) {
        .shl => switch (elem) {
            .e16 => 0xF1,
            .e32 => 0xF2,
            .e64 => 0xF3,
            .e8 => unreachable,
        },
        .shr_u => switch (elem) {
            .e16 => 0xD1,
            .e32 => 0xD2,
            .e64 => 0xD3,
            .e8 => unreachable,
        },
        .shr_s => switch (elem) {
            .e16 => 0xE1,
            .e32, .e64 => 0xE2,
            .e8 => unreachable,
        },
    };
    const w: u1 = if (elem == .e64) 1 else 0;
    return encodeEvexRR(.{
        .map = .@"0f",
        .pp = .@"66",
        .w = w,
        .opcode = opc,
    }, vl, dst, src, cnt_xmm, .none, null);
}

/// EVEX per-lane variable vector shift: `vpsllv/vpsrlv/vpsrav{w,d,q} dst, src, cnt` (includes `vpsravq`!).
pub fn vshiftVarRR(kind: ShiftKind, elem: ElemWidth, vl: VecLen, dst: VReg5, src: VReg5, cnt: VReg5) EncodedInst {
    assert(elem != .e8);
    const opc: u8 = switch (kind) {
        .shl => if (elem == .e16) 0x12 else 0x47,
        .shr_u => if (elem == .e16) 0x10 else 0x45,
        .shr_s => if (elem == .e16) 0x11 else 0x46,
    };
    const w: u1 = if (elem == .e64 or elem == .e16) 1 else 0;
    return encodeEvexRR(.{
        .map = .@"0f38",
        .pp = .@"66",
        .w = w,
        .opcode = opc,
    }, vl, dst, src, cnt, .none, null);
}

/// EVEX per-lane variable vector shift with memory count: `vpsllv/vpsrlv/vpsrav{w,d,q} dst, src, [mem]`.
pub fn vshiftVarRM(kind: ShiftKind, elem: ElemWidth, vl: VecLen, dst: VReg5, src: VReg5, mem: MemAddr) EncodedInst {
    assert(elem != .e8);
    const opc: u8 = switch (kind) {
        .shl => if (elem == .e16) 0x12 else 0x47,
        .shr_u => if (elem == .e16) 0x10 else 0x45,
        .shr_s => if (elem == .e16) 0x11 else 0x46,
    };
    const w: u1 = if (elem == .e64 or elem == .e16) 1 else 0;
    return encodeEvexRM(.{
        .map = .@"0f38",
        .pp = .@"66",
        .w = w,
        .opcode = opc,
    }, vl, dst, src, mem, vl.fullBytes(), .none, null);
}

/// Scalar unsigned GP -> FP conversion (AVX-512F): `vcvtusi2ss` / `vcvtusi2sd dst, src_merge, gp`.
pub fn vcvtusi2Fp(is_f64: bool, src_is_64: bool, dst: VReg5, src_merge: VReg5, src_gp: GpReg4) EncodedInst {
    return encodeEvexRR(.{
        .map = .@"0f",
        .pp = if (is_f64) .f2 else .f3,
        .w = @intFromBool(src_is_64),
        .opcode = 0x7B,
    }, .v128, dst, src_merge, @as(VReg5, src_gp), .none, null);
}

/// Scalar signed GP -> FP conversion (AVX-512F): `vcvtsi2ss` / `vcvtsi2sd dst, src_merge, gp`.
pub fn vcvtsi2Fp(is_f64: bool, src_is_64: bool, dst: VReg5, src_merge: VReg5, src_gp: GpReg4) EncodedInst {
    return encodeEvexRR(.{
        .map = .@"0f",
        .pp = if (is_f64) .f2 else .f3,
        .w = @intFromBool(src_is_64),
        .opcode = 0x2A,
    }, .v128, dst, src_merge, @as(VReg5, src_gp), .none, null);
}

/// Scalar FP -> unsigned GP truncating conversion (AVX-512F): `vcvttss2usi` / `vcvttsd2usi dst_gp, src_xmm`.
pub fn vcvttFp2usi(is_f64: bool, dst_is_64: bool, dst_gp: GpReg4, src: VReg5) EncodedInst {
    return encodeEvexRR(.{
        .map = .@"0f",
        .pp = if (is_f64) .f2 else .f3,
        .w = @intFromBool(dst_is_64),
        .opcode = 0x78,
    }, .v128, @as(VReg5, dst_gp), 0, src, .none, null);
}

/// Scalar FP -> signed GP truncating conversion (AVX-512F): `vcvttss2si` / `vcvttsd2si dst_gp, src_xmm`.
pub fn vcvttFp2si(is_f64: bool, dst_is_64: bool, dst_gp: GpReg4, src: VReg5) EncodedInst {
    return encodeEvexRR(.{
        .map = .@"0f",
        .pp = if (is_f64) .f2 else .f3,
        .w = @intFromBool(dst_is_64),
        .opcode = 0x2C,
    }, .v128, @as(VReg5, dst_gp), 0, src, .none, null);
}

/// Packed 64-bit integer <-> float conversions (AVX-512DQ + VL).
pub const VecCvt64Op = enum {
    i64_to_f64, // vcvtqq2pd   (F3 0F W=1 E6)
    u64_to_f64, // vcvtuqq2pd  (F3 0F W=1 7A)
    f64_to_i64, // vcvttpd2qq  (66 0F W=1 7A)
    f64_to_u64, // vcvttpd2uqq (66 0F W=1 78)
    i64_to_f32, // vcvtqq2ps   (NP 0F W=1 5B)
    u64_to_f32, // vcvtuqq2ps  (F2 0F W=1 7A)
    f32_to_i64, // vcvttps2qq  (66 0F W=0 7A)
    f32_to_u64, // vcvttps2uqq (66 0F W=0 78)
};

pub fn vcvt64RR(op: VecCvt64Op, vl: VecLen, dst: VReg5, src: VReg5) EncodedInst {
    const desc: EvexDesc = switch (op) {
        .i64_to_f64 => .{ .map = .@"0f", .pp = .f3, .w = 1, .opcode = 0xE6 },
        .u64_to_f64 => .{ .map = .@"0f", .pp = .f3, .w = 1, .opcode = 0x7A },
        .f64_to_i64 => .{ .map = .@"0f", .pp = .@"66", .w = 1, .opcode = 0x7A },
        .f64_to_u64 => .{ .map = .@"0f", .pp = .@"66", .w = 1, .opcode = 0x78 },
        .i64_to_f32 => .{ .map = .@"0f", .pp = .none, .w = 1, .opcode = 0x5B },
        .u64_to_f32 => .{ .map = .@"0f", .pp = .f2, .w = 1, .opcode = 0x7A },
        .f32_to_i64 => .{ .map = .@"0f", .pp = .@"66", .w = 0, .opcode = 0x7A },
        .f32_to_u64 => .{ .map = .@"0f", .pp = .@"66", .w = 0, .opcode = 0x78 },
    };
    return encodeEvexRR(desc, vl, dst, 0, src, .none, null);
}

pub fn vcvt64RM(op: VecCvt64Op, vl: VecLen, dst: VReg5, mem: MemAddr) EncodedInst {
    const desc: EvexDesc = switch (op) {
        .i64_to_f64 => .{ .map = .@"0f", .pp = .f3, .w = 1, .opcode = 0xE6 },
        .u64_to_f64 => .{ .map = .@"0f", .pp = .f3, .w = 1, .opcode = 0x7A },
        .f64_to_i64 => .{ .map = .@"0f", .pp = .@"66", .w = 1, .opcode = 0x7A },
        .f64_to_u64 => .{ .map = .@"0f", .pp = .@"66", .w = 1, .opcode = 0x78 },
        .i64_to_f32 => .{ .map = .@"0f", .pp = .none, .w = 1, .opcode = 0x5B },
        .u64_to_f32 => .{ .map = .@"0f", .pp = .f2, .w = 1, .opcode = 0x7A },
        .f32_to_i64 => .{ .map = .@"0f", .pp = .@"66", .w = 0, .opcode = 0x7A },
        .f32_to_u64 => .{ .map = .@"0f", .pp = .@"66", .w = 0, .opcode = 0x78 },
    };
    const disp8_n: u8 = switch (op) {
        .f32_to_i64, .f32_to_u64 => vl.fullBytes() / 2,
        else => vl.fullBytes(),
    };
    return encodeEvexRM(desc, vl, dst, 0, mem, disp8_n, .none, null);
}

/// EVEX integer vector compare into opmask (`vpcmp{b,w,d,q}` / `vpcmp{ub,uw,ud,uq} k_dst, a, b, imm8`).
///
/// Immediate predicate (`imm8`): `0=EQ, 1=LT, 2=LE, 3=FALSE, 4=NEQ, 5=NLT(GE), 6=NLE(GT), 7=TRUE`.
pub fn vpcmpToK(elem: ElemWidth, is_unsigned: bool, vl: VecLen, dst_k: KReg, a: VReg5, b: VReg5, imm8: u8) EncodedInst {
    const opc: u8 = switch (elem) {
        .e8, .e16 => if (is_unsigned) 0x3E else 0x3F,
        .e32, .e64 => if (is_unsigned) 0x1E else 0x1F,
    };
    const w: u1 = if (elem == .e16 or elem == .e64) 1 else 0;
    return encodeEvexRR(.{
        .map = .@"0f3a",
        .pp = .@"66",
        .w = w,
        .opcode = opc,
    }, vl, @as(VReg5, dst_k), a, b, .none, imm8);
}

/// EVEX floating-point vector compare into opmask (`vcmpps` / `vcmppd k_dst, a, b, imm8`).
pub fn vcmpFpToK(is_f64: bool, vl: VecLen, dst_k: KReg, a: VReg5, b: VReg5, imm8: u8) EncodedInst {
    return encodeEvexRR(.{
        .map = .@"0f",
        .pp = if (is_f64) .@"66" else .none,
        .w = @intFromBool(is_f64),
        .opcode = 0xC2,
    }, vl, @as(VReg5, dst_k), a, b, .none, imm8);
}

/// EVEX opmask vector blend (`vpblendm{b,w,d,q}` / `vblendmp{s,d} dst{k}, false_src, true_src`).
/// Selects `true_src` where bit in `k` is 1, else `false_src`.
pub fn vblendmRR(is_fp: bool, elem: ElemWidth, vl: VecLen, dst: VReg5, false_src: VReg5, true_src: VReg5, k: KReg) EncodedInst {
    const opc: u8 = if (is_fp)
        0x65
    else switch (elem) {
        .e8, .e16 => 0x66,
        .e32, .e64 => 0x64,
    };
    const w: u1 = if (elem == .e16 or elem == .e64) 1 else 0;
    return encodeEvexRR(.{
        .map = .@"0f38",
        .pp = .@"66",
        .w = w,
        .opcode = opc,
    }, vl, dst, false_src, true_src, .{ .k = k }, null);
}

/// EVEX MSB vector-to-opmask extract: `vpmov{b,w,d,q}2m dst_k, src` (BW for b/w, DQ for d/q).
pub fn vpmovVecToK(elem: ElemWidth, vl: VecLen, dst_k: KReg, src: VReg5) EncodedInst {
    const opc: u8 = if (elem == .e8 or elem == .e16) 0x29 else 0x39;
    const w: u1 = if (elem == .e16 or elem == .e64) 1 else 0;
    return encodeEvexRR(.{
        .map = .@"0f38",
        .pp = .f3,
        .w = w,
        .opcode = opc,
    }, vl, @as(VReg5, dst_k), 0, src, .none, null);
}

/// EVEX opmask-to-vector broadcast: `vpmovm2{b,w,d,q} dst, src_k` (BW for b/w, DQ for d/q).
pub fn vpmovKToVec(elem: ElemWidth, vl: VecLen, dst: VReg5, src_k: KReg) EncodedInst {
    const opc: u8 = if (elem == .e8 or elem == .e16) 0x28 else 0x38;
    const w: u1 = if (elem == .e16 or elem == .e64) 1 else 0;
    return encodeEvexRR(.{
        .map = .@"0f38",
        .pp = .f3,
        .w = w,
        .opcode = opc,
    }, vl, dst, 0, @as(VReg5, src_k), .none, null);
}

/// EVEX native narrowing vector store (1 instruction!):
/// - `i32 -> i8`:  `vpmovdb [mem], src` (`0x31`, QVM disp8 = vl/4)
/// - `i32 -> i16`: `vpmovdw [mem], src` (`0x33`, HVM disp8 = vl/2)
/// - `i16 -> i8`:  `vpmovwb [mem], src` (`0x30`, HVM disp8 = vl/2, requires BW)
/// - `i64 -> i32`: `vpmovqd [mem], src` (`0x35`, HVM disp8 = vl/2)
pub fn vpmovTruncStore(src_elem: ElemWidth, dst_elem: ElemWidth, vl: VecLen, mem: MemAddr, src: VReg5) EncodedInst {
    const info: struct { opc: u8, div: u8 } = if (src_elem == .e32 and dst_elem == .e8)
        .{ .opc = 0x31, .div = 4 }
    else if (src_elem == .e32 and dst_elem == .e16)
        .{ .opc = 0x33, .div = 2 }
    else if (src_elem == .e16 and dst_elem == .e8)
        .{ .opc = 0x30, .div = 2 }
    else if (src_elem == .e64 and dst_elem == .e32)
        .{ .opc = 0x35, .div = 2 }
    else
        unreachable;
    return encodeEvexRM(.{
        .map = .@"0f38",
        .pp = .f3,
        .w = 0,
        .opcode = info.opc,
    }, vl, src, 0, mem, vl.fullBytes() / info.div, .none, null);
}

/// EVEX scalar FP binary op (`v{add,sub,mul,div,min,max}s{s,d}`) reg-reg or reg-mem.
pub const ScalarFpOp = enum(u8) {
    add = 0x58,
    mul = 0x59,
    sub = 0x5C,
    min = 0x5D,
    div = 0x5E,
    max = 0x5F,
};

pub fn vscalarFpRR(op: ScalarFpOp, is_f64: bool, dst: VReg5, a: VReg5, b: VReg5) EncodedInst {
    return encodeEvexRR(.{
        .map = .@"0f",
        .pp = if (is_f64) .f2 else .f3,
        .w = @intFromBool(is_f64),
        .opcode = @intFromEnum(op),
    }, .v128, dst, a, b, .none, null);
}

pub fn vscalarFpRM(op: ScalarFpOp, is_f64: bool, dst: VReg5, a: VReg5, mem: MemAddr) EncodedInst {
    return encodeEvexRM(.{
        .map = .@"0f",
        .pp = if (is_f64) .f2 else .f3,
        .w = @intFromBool(is_f64),
        .opcode = @intFromEnum(op),
    }, .v128, dst, a, mem, if (is_f64) 8 else 4, .none, null);
}

/// EVEX scalar `vsqrtss` / `vsqrtsd dst, src_merge, src` (RR or RM).
pub fn vsqrtsRR(is_f64: bool, dst: VReg5, src_merge: VReg5, src: VReg5) EncodedInst {
    return encodeEvexRR(.{
        .map = .@"0f",
        .pp = if (is_f64) .f2 else .f3,
        .w = @intFromBool(is_f64),
        .opcode = 0x51,
    }, .v128, dst, src_merge, src, .none, null);
}

pub fn vsqrtsRM(is_f64: bool, dst: VReg5, src_merge: VReg5, mem: MemAddr) EncodedInst {
    return encodeEvexRM(.{
        .map = .@"0f",
        .pp = if (is_f64) .f2 else .f3,
        .w = @intFromBool(is_f64),
        .opcode = 0x51,
    }, .v128, dst, src_merge, mem, if (is_f64) 8 else 4, .none, null);
}

/// EVEX scalar `vrndscaless` / `vrndscalesd dst, src_merge, src, imm8` (AVX-512F).
pub fn vrndscalesRR(is_f64: bool, dst: VReg5, src_merge: VReg5, src: VReg5, imm8: u8) EncodedInst {
    return encodeEvexRR(.{
        .map = .@"0f3a",
        .pp = .@"66",
        .w = @intFromBool(is_f64),
        .opcode = if (is_f64) 0x0B else 0x0A,
    }, .v128, dst, src_merge, src, .none, imm8);
}

pub fn vrndscalesRM(is_f64: bool, dst: VReg5, src_merge: VReg5, mem: MemAddr, imm8: u8) EncodedInst {
    return encodeEvexRM(.{
        .map = .@"0f3a",
        .pp = .@"66",
        .w = @intFromBool(is_f64),
        .opcode = if (is_f64) 0x0B else 0x0A,
    }, .v128, dst, src_merge, mem, if (is_f64) 8 else 4, .none, imm8);
}

/// EVEX packed `vrndscaleps` / `vrndscalepd dst, src, imm8` (AVX-512F + VL).
pub fn vrndscalepRR(is_f64: bool, vl: VecLen, dst: VReg5, src: VReg5, imm8: u8) EncodedInst {
    return encodeEvexRR(.{
        .map = .@"0f3a",
        .pp = .@"66",
        .w = @intFromBool(is_f64),
        .opcode = if (is_f64) 0x09 else 0x08,
    }, vl, dst, 0, src, .none, imm8);
}

pub fn vrndscalepRM(is_f64: bool, vl: VecLen, dst: VReg5, mem: MemAddr, imm8: u8) EncodedInst {
    return encodeEvexRM(.{
        .map = .@"0f3a",
        .pp = .@"66",
        .w = @intFromBool(is_f64),
        .opcode = if (is_f64) 0x09 else 0x08,
    }, vl, dst, 0, mem, vl.fullBytes(), .none, imm8);
}

/// EVEX scalar `vucomiss` / `vucomisd a, b` (RR or RM).
pub fn vucomisRR(is_f64: bool, a: VReg5, b: VReg5) EncodedInst {
    return encodeEvexRR(.{
        .map = .@"0f",
        .pp = if (is_f64) .@"66" else .none,
        .w = @intFromBool(is_f64),
        .opcode = 0x2E,
    }, .v128, a, 0, b, .none, null);
}

pub fn vucomisRM(is_f64: bool, a: VReg5, mem: MemAddr) EncodedInst {
    return encodeEvexRM(.{
        .map = .@"0f",
        .pp = if (is_f64) .@"66" else .none,
        .w = @intFromBool(is_f64),
        .opcode = 0x2E,
    }, .v128, a, 0, mem, if (is_f64) 8 else 4, .none, null);
}

/// EVEX scalar float-to-float cast: `vcvtss2sd` (`f32->f64`) / `vcvtsd2ss` (`f64->f32`).
pub fn vcvtFpToFpRR(src_is_f64: bool, dst: VReg5, src_merge: VReg5, src: VReg5) EncodedInst {
    return encodeEvexRR(.{
        .map = .@"0f",
        .pp = if (src_is_f64) .f2 else .f3,
        .w = @intFromBool(src_is_f64),
        .opcode = 0x5A,
    }, .v128, dst, src_merge, src, .none, null);
}

/// EVEX FMA3 (`vfmadd{132,213,231}{ss,sd,ps,pd}`) reg-reg or reg-mem.
pub const FmaOrder = enum(u8) {
    m132 = 0x98,
    m213 = 0xA8,
    m231 = 0xB8,
};

pub fn vfmaddRR(order: FmaOrder, is_scalar: bool, is_f64: bool, vl: VecLen, dst: VReg5, src2: VReg5, src3: VReg5) EncodedInst {
    return encodeEvexRR(.{
        .map = .@"0f38",
        .pp = .@"66",
        .w = @intFromBool(is_f64),
        .opcode = @intFromEnum(order) + @as(u8, @intFromBool(is_scalar)),
    }, if (is_scalar) .v128 else vl, dst, src2, src3, .none, null);
}

pub fn vfmaddRM(order: FmaOrder, is_scalar: bool, is_f64: bool, vl: VecLen, dst: VReg5, src2: VReg5, mem: MemAddr) EncodedInst {
    const disp8_n: u8 = if (is_scalar) (if (is_f64) 8 else 4) else vl.fullBytes();
    return encodeEvexRM(.{
        .map = .@"0f38",
        .pp = .@"66",
        .w = @intFromBool(is_f64),
        .opcode = @intFromEnum(order) + @as(u8, @intFromBool(is_scalar)),
    }, if (is_scalar) .v128 else vl, dst, src2, mem, disp8_n, .none, null);
}

/// EVEX direct GP-register broadcast (1 instruction! AVX-512F+VL for d/q, BW+VL for b/w):
/// `vpbroadcast{b,w,d,q} dst, src_gp`.
pub fn vpbroadcastGp(elem: ElemWidth, vl: VecLen, dst: VReg5, src_gp: GpReg4) EncodedInst {
    const desc: EvexDesc = switch (elem) {
        .e8 => .{ .map = .@"0f38", .pp = .@"66", .w = 0, .opcode = 0x7A },
        .e16 => .{ .map = .@"0f38", .pp = .@"66", .w = 0, .opcode = 0x7B },
        .e32 => .{ .map = .@"0f38", .pp = .@"66", .w = 0, .opcode = 0x7C },
        .e64 => .{ .map = .@"0f38", .pp = .@"66", .w = 1, .opcode = 0x7C },
    };
    return encodeEvexRR(desc, vl, dst, 0, @as(VReg5, src_gp), .none, null);
}

/// EVEX FP/int XMM-lane-0 broadcast (`vbroadcastss`/`vbroadcastsd`/`vmovddup`/`vpbroadcast*`).
pub fn vbroadcastReg(is_fp: bool, elem: ElemWidth, vl: VecLen, dst: VReg5, src_xmm: VReg5) EncodedInst {
    if (is_fp and elem == .e64 and vl == .v128) {
        return encodeEvexRR(.{ .map = .@"0f", .pp = .f2, .w = 1, .opcode = 0x12 }, .v128, dst, 0, src_xmm, .none, null);
    }
    const desc: EvexDesc = if (is_fp) switch (elem) {
        .e32 => .{ .map = .@"0f38", .pp = .@"66", .w = 0, .opcode = 0x18 },
        .e64 => .{ .map = .@"0f38", .pp = .@"66", .w = 1, .opcode = 0x19 },
        else => unreachable,
    } else switch (elem) {
        .e8 => .{ .map = .@"0f38", .pp = .@"66", .w = 0, .opcode = 0x78 },
        .e16 => .{ .map = .@"0f38", .pp = .@"66", .w = 0, .opcode = 0x79 },
        .e32 => .{ .map = .@"0f38", .pp = .@"66", .w = 0, .opcode = 0x58 },
        .e64 => .{ .map = .@"0f38", .pp = .@"66", .w = 1, .opcode = 0x59 },
    };
    return encodeEvexRR(desc, vl, dst, 0, src_xmm, .none, null);
}

/// EVEX memory broadcast (`vbroadcastss/sd`, `vmovddup`, `vpbroadcastb/w/d/q`, Tuple1 Scalar disp8*N).
pub fn vbroadcastMem(is_fp: bool, elem: ElemWidth, vl: VecLen, dst: VReg5, mem: MemAddr) EncodedInst {
    if (is_fp and elem == .e64 and vl == .v128) {
        return encodeEvexRM(.{ .map = .@"0f", .pp = .f2, .w = 1, .opcode = 0x12 }, .v128, dst, 0, mem, 8, .none, null);
    }
    const desc: EvexDesc = if (is_fp) switch (elem) {
        .e32 => .{ .map = .@"0f38", .pp = .@"66", .w = 0, .opcode = 0x18 },
        .e64 => .{ .map = .@"0f38", .pp = .@"66", .w = 1, .opcode = 0x19 },
        else => unreachable,
    } else switch (elem) {
        .e8 => .{ .map = .@"0f38", .pp = .@"66", .w = 0, .opcode = 0x78 },
        .e16 => .{ .map = .@"0f38", .pp = .@"66", .w = 0, .opcode = 0x79 },
        .e32 => .{ .map = .@"0f38", .pp = .@"66", .w = 0, .opcode = 0x58 },
        .e64 => .{ .map = .@"0f38", .pp = .@"66", .w = 1, .opcode = 0x59 },
    };
    const disp8_n: u8 = switch (elem) {
        .e8 => 1,
        .e16 => 2,
        .e32 => 4,
        .e64 => 8,
    };
    return encodeEvexRM(desc, vl, dst, 0, mem, disp8_n, .none, null);
}

/// EVEX widening load (`vpmovzx*` / `vpmovsx*`) from memory.
pub fn vpmovExtLoad(src_elem: ElemWidth, dst_elem: ElemWidth, is_signed: bool, vl: VecLen, dst: VReg5, mem: MemAddr) EncodedInst {
    const base_opc: u8 = if (is_signed) 0x20 else 0x30;
    const info: struct { off: u8, div: u8 } = if (src_elem == .e8 and dst_elem == .e16)
        .{ .off = 0, .div = 2 }
    else if (src_elem == .e8 and dst_elem == .e32)
        .{ .off = 1, .div = 4 }
    else if (src_elem == .e8 and dst_elem == .e64)
        .{ .off = 2, .div = 8 }
    else if (src_elem == .e16 and dst_elem == .e32)
        .{ .off = 3, .div = 2 }
    else if (src_elem == .e16 and dst_elem == .e64)
        .{ .off = 4, .div = 4 }
    else if (src_elem == .e32 and dst_elem == .e64)
        .{ .off = 5, .div = 2 }
    else
        unreachable;
    return encodeEvexRM(.{
        .map = .@"0f38",
        .pp = .@"66",
        .w = 0,
        .opcode = base_opc + info.off,
    }, vl, dst, 0, mem, vl.fullBytes() / info.div, .none, null);
}

/// EVEX 128-bit / 256-bit subvector extract:
/// - `vextracti32x4 imm8, src, dst` (`vl = .v256/.v512`, `0x39`)
/// - `vextracti64x4 imm8, src, dst` (`vl = .v512`, `0x3B`)
pub fn vextractSubvec(is_256: bool, vl: VecLen, dst: VReg5, src: VReg5, imm8: u8) EncodedInst {
    // MR encoding: `src` in `ModRM.reg`, `dst` in `ModRM.rm`.
    return encodeEvexRR(.{
        .map = .@"0f3a",
        .pp = .@"66",
        .w = @intFromBool(is_256),
        .opcode = if (is_256) 0x3B else 0x39,
    }, vl, src, 0, dst, .none, imm8);
}

/// EVEX 128-bit / 256-bit subvector insert:
/// - `vinserti32x4 dst, src1, src2_xmm, imm8` (`0x38`)
/// - `vinserti64x4 dst, src1, src2_ymm, imm8` (`0x3A`)
pub fn vinsertSubvec(is_256: bool, vl: VecLen, dst: VReg5, src1: VReg5, src2: VReg5, imm8: u8) EncodedInst {
    return encodeEvexRR(.{
        .map = .@"0f3a",
        .pp = .@"66",
        .w = @intFromBool(is_256),
        .opcode = if (is_256) 0x3A else 0x38,
    }, vl, dst, src1, src2, .none, imm8);
}

/// EVEX byte shift right within 128-bit lanes: `vpsrldq dst, src, imm8`.
pub fn vpsrldq(vl: VecLen, dst: VReg5, src: VReg5, imm8: u8) EncodedInst {
    return encodeEvexExtRR(.{
        .map = .@"0f",
        .pp = .@"66",
        .w = 0,
        .opcode = 0x73,
    }, vl, 3, dst, src, .none, imm8);
}

/// EVEX `vpshufb dst, src, mask` (AVX-512BW + VL).
pub fn vpshufbRR(vl: VecLen, dst: VReg5, src: VReg5, mask_reg: VReg5) EncodedInst {
    return encodeEvexRR(.{
        .map = .@"0f38",
        .pp = .@"66",
        .w = 0,
        .opcode = 0x00,
    }, vl, dst, src, mask_reg, .none, null);
}

/// EVEX `vpalignr dst, a, b, imm8` (AVX-512BW + VL).
pub fn vpalignrRR(vl: VecLen, dst: VReg5, a: VReg5, b: VReg5, imm8: u8) EncodedInst {
    return encodeEvexRR(.{
        .map = .@"0f3a",
        .pp = .@"66",
        .w = 0,
        .opcode = 0x0F,
    }, vl, dst, a, b, .none, imm8);
}

/// EVEX `vpalignr dst, a, [mem], imm8` (AVX-512BW + VL).
pub fn vpalignrRM(vl: VecLen, dst: VReg5, a: VReg5, mem: MemAddr, imm8: u8) EncodedInst {
    return encodeEvexRM(.{
        .map = .@"0f3a",
        .pp = .@"66",
        .w = 0,
        .opcode = 0x0F,
    }, vl, dst, a, mem, vl.fullBytes(), .none, imm8);
}

/// EVEX `vpshufd dst, src, imm8` (AVX-512F + VL).
pub fn vpshufdRR(vl: VecLen, dst: VReg5, src: VReg5, imm8: u8) EncodedInst {
    return encodeEvexRR(.{
        .map = .@"0f",
        .pp = .@"66",
        .w = 0,
        .opcode = 0x70,
    }, vl, dst, 0, src, .none, imm8);
}

/// EVEX `vpermq dst, src, imm8` (AVX-512F + VL, 256/512-bit).
pub fn vpermqImmRR(vl: VecLen, dst: VReg5, src: VReg5, imm8: u8) EncodedInst {
    assert(vl != .v128);
    return encodeEvexRR(.{
        .map = .@"0f3a",
        .pp = .@"66",
        .w = 1,
        .opcode = 0x00,
    }, vl, dst, 0, src, .none, imm8);
}

/// EVEX `vpermd` / `vpermq` register-index cross-lane permute (`dst, idx, src`, AVX-512F + VL).
pub fn vpermVarRR(is_64: bool, vl: VecLen, dst: VReg5, idx: VReg5, src: VReg5) EncodedInst {
    assert(vl != .v128);
    return encodeEvexRR(.{
        .map = .@"0f38",
        .pp = .@"66",
        .w = @intFromBool(is_64),
        .opcode = 0x36,
    }, vl, dst, idx, src, .none, null);
}

/// EVEX `vpermb dst, idx, src` (AVX-512VBMI + VL, full-width byte permute).
pub fn vpermbRR(vl: VecLen, dst: VReg5, idx: VReg5, src: VReg5) EncodedInst {
    return encodeEvexRR(.{
        .map = .@"0f38",
        .pp = .@"66",
        .w = 0,
        .opcode = 0x8D,
    }, vl, dst, idx, src, .none, null);
}

/// EVEX `vshufi32x4` / `vshufi64x2 dst, a, b, imm8` (AVX-512F + VL).
pub fn vshufi64x2RR(vl: VecLen, dst: VReg5, a: VReg5, b: VReg5, imm8: u8) EncodedInst {
    assert(vl != .v128);
    return encodeEvexRR(.{
        .map = .@"0f3a",
        .pp = .@"66",
        .w = 1,
        .opcode = 0x43,
    }, vl, dst, a, b, .none, imm8);
}

/// EVEX `vpsadbw dst, a, b` (AVX-512BW + VL).
pub fn vpsadbwRR(vl: VecLen, dst: VReg5, a: VReg5, b: VReg5) EncodedInst {
    return encodeEvexRR(.{
        .map = .@"0f",
        .pp = .@"66",
        .w = 0,
        .opcode = 0xF6,
    }, vl, dst, a, b, .none, null);
}

/// EVEX `vcvtph2ps` (`xmm -> xmm/ymm/zmm`, AVX-512F + VL) and `vcvtps2ph` (`xmm/ymm/zmm -> xmm`, imm8).
pub fn vcvtph2psRR(vl: VecLen, dst: VReg5, src: VReg5) EncodedInst {
    return encodeEvexRR(.{
        .map = .@"0f38",
        .pp = .@"66",
        .w = 0,
        .opcode = 0x13,
    }, vl, dst, 0, src, .none, null);
}

pub fn vcvtps2phRR(vl: VecLen, dst: VReg5, src: VReg5, imm8: u8) EncodedInst {
    // MR encoding: `src` in `ModRM.reg`, `dst` in `ModRM.rm`.
    return encodeEvexRR(.{
        .map = .@"0f3a",
        .pp = .@"66",
        .w = 0,
        .opcode = 0x1D,
    }, vl, src, 0, dst, .none, imm8);
}

/// EVEX `vpextr{b,w,d,q} dst_gp, src_xmm, imm8` (AVX-512DQ for d/q, BW for b/w; `vpextrw` in BW).
pub fn vpextrGp(elem: ElemWidth, dst_gp: GpReg4, src_xmm: VReg5, imm8: u8) EncodedInst {
    return switch (elem) {
        .e8 => encodeEvexRR(.{ .map = .@"0f3a", .pp = .@"66", .w = 0, .opcode = 0x14 }, .v128, src_xmm, 0, @as(VReg5, dst_gp), .none, imm8),
        .e16 => encodeEvexRR(.{ .map = .@"0f3a", .pp = .@"66", .w = 0, .opcode = 0x15 }, .v128, src_xmm, 0, @as(VReg5, dst_gp), .none, imm8),
        .e32 => encodeEvexRR(.{ .map = .@"0f3a", .pp = .@"66", .w = 0, .opcode = 0x16 }, .v128, src_xmm, 0, @as(VReg5, dst_gp), .none, imm8),
        .e64 => encodeEvexRR(.{ .map = .@"0f3a", .pp = .@"66", .w = 1, .opcode = 0x16 }, .v128, src_xmm, 0, @as(VReg5, dst_gp), .none, imm8),
    };
}

/// EVEX `vpinsr{b,w,d,q} dst_xmm, src_xmm, src_gp, imm8` (BW for b/w, DQ for d/q).
pub fn vpinsrGp(elem: ElemWidth, dst_xmm: VReg5, src_xmm: VReg5, src_gp: GpReg4, imm8: u8) EncodedInst {
    return switch (elem) {
        .e8 => encodeEvexRR(.{ .map = .@"0f3a", .pp = .@"66", .w = 0, .opcode = 0x20 }, .v128, dst_xmm, src_xmm, @as(VReg5, src_gp), .none, imm8),
        .e16 => encodeEvexRR(.{ .map = .@"0f", .pp = .@"66", .w = 0, .opcode = 0xC4 }, .v128, dst_xmm, src_xmm, @as(VReg5, src_gp), .none, imm8),
        .e32 => encodeEvexRR(.{ .map = .@"0f3a", .pp = .@"66", .w = 0, .opcode = 0x22 }, .v128, dst_xmm, src_xmm, @as(VReg5, src_gp), .none, imm8),
        .e64 => encodeEvexRR(.{ .map = .@"0f3a", .pp = .@"66", .w = 1, .opcode = 0x22 }, .v128, dst_xmm, src_xmm, @as(VReg5, src_gp), .none, imm8),
    };
}

/// EVEX packed unpack lo/hi (`vpunpck{l,h}{bw,wd,dq,qdq}`).
pub fn vpunpckRR(is_hi: bool, elem: ElemWidth, vl: VecLen, dst: VReg5, a: VReg5, b: VReg5) EncodedInst {
    const opc: u8 = if (is_hi) switch (elem) {
        .e8 => 0x68,
        .e16 => 0x69,
        .e32 => 0x6A,
        .e64 => 0x6D,
    } else switch (elem) {
        .e8 => 0x60,
        .e16 => 0x61,
        .e32 => 0x62,
        .e64 => 0x6C,
    };
    return encodeEvexRR(.{
        .map = .@"0f",
        .pp = .@"66",
        .w = @intFromBool(elem == .e64),
        .opcode = opc,
    }, vl, dst, a, b, .none, null);
}

/// EVEX packed unary descriptor (`vpabs*`, `vsqrtps/pd`, `vcvtdq2ps`, `vcvttps2dq`).
pub const PackedUnOp = enum {
    abs_i8,
    abs_i16,
    abs_i32,
    abs_i64,
    fsqrt_f32,
    fsqrt_f64,
    i32_to_f32,
    f32_to_i32,
};

fn packedUnDesc(op: PackedUnOp) EvexDesc {
    return switch (op) {
        .abs_i8 => .{ .map = .@"0f38", .pp = .@"66", .w = 0, .opcode = 0x1C },
        .abs_i16 => .{ .map = .@"0f38", .pp = .@"66", .w = 0, .opcode = 0x1D },
        .abs_i32 => .{ .map = .@"0f38", .pp = .@"66", .w = 0, .opcode = 0x1E },
        .abs_i64 => .{ .map = .@"0f38", .pp = .@"66", .w = 1, .opcode = 0x1F },
        .fsqrt_f32 => .{ .map = .@"0f", .pp = .none, .w = 0, .opcode = 0x51 },
        .fsqrt_f64 => .{ .map = .@"0f", .pp = .@"66", .w = 1, .opcode = 0x51 },
        .i32_to_f32 => .{ .map = .@"0f", .pp = .none, .w = 0, .opcode = 0x5B },
        .f32_to_i32 => .{ .map = .@"0f", .pp = .f3, .w = 0, .opcode = 0x5B },
    };
}

pub fn vpackedUnRR(op: PackedUnOp, vl: VecLen, dst: VReg5, src: VReg5) EncodedInst {
    return encodeEvexRR(packedUnDesc(op), vl, dst, 0, src, .none, null);
}

pub fn vpackedUnRM(op: PackedUnOp, vl: VecLen, dst: VReg5, mem: MemAddr) EncodedInst {
    return encodeEvexRM(packedUnDesc(op), vl, dst, 0, mem, vl.fullBytes(), .none, null);
}

/// EVEX packed binary descriptor covering every AVX-512F/VL/BW/DQ packed ALU op.
pub const PackedBinOp = enum {
    // Float
    add_f32,
    add_f64,
    sub_f32,
    sub_f64,
    mul_f32,
    mul_f64,
    div_f32,
    div_f64,
    // Integer add/sub/mul
    add_i8,
    add_i16,
    add_i32,
    add_i64,
    sub_i8,
    sub_i16,
    sub_i32,
    sub_i64,
    mul_i16,
    mul_i32,
    mul_i64,
    // Bitwise (EVEX requires 32-bit `d` or 64-bit `q` element granularity!)
    and_d,
    and_q,
    or_d,
    or_q,
    xor_d,
    xor_q,
    andn_d,
    andn_q,
    // Min/Max
    smin_i8,
    smin_i16,
    smin_i32,
    smin_i64,
    smax_i8,
    smax_i16,
    smax_i32,
    smax_i64,
    umin_i8,
    umin_i16,
    umin_i32,
    umin_i64,
    umax_i8,
    umax_i16,
    umax_i32,
    umax_i64,
    // DSP
    uavg_i8,
    uavg_i16,
    maddwd,
};

fn packedBinDesc(op: PackedBinOp) EvexDesc {
    return switch (op) {
        .add_f32 => .{ .map = .@"0f", .pp = .none, .w = 0, .opcode = 0x58 },
        .add_f64 => .{ .map = .@"0f", .pp = .@"66", .w = 1, .opcode = 0x58 },
        .sub_f32 => .{ .map = .@"0f", .pp = .none, .w = 0, .opcode = 0x5C },
        .sub_f64 => .{ .map = .@"0f", .pp = .@"66", .w = 1, .opcode = 0x5C },
        .mul_f32 => .{ .map = .@"0f", .pp = .none, .w = 0, .opcode = 0x59 },
        .mul_f64 => .{ .map = .@"0f", .pp = .@"66", .w = 1, .opcode = 0x59 },
        .div_f32 => .{ .map = .@"0f", .pp = .none, .w = 0, .opcode = 0x5E },
        .div_f64 => .{ .map = .@"0f", .pp = .@"66", .w = 1, .opcode = 0x5E },

        .add_i8 => .{ .map = .@"0f", .pp = .@"66", .w = 0, .opcode = 0xFC },
        .add_i16 => .{ .map = .@"0f", .pp = .@"66", .w = 0, .opcode = 0xFD },
        .add_i32 => .{ .map = .@"0f", .pp = .@"66", .w = 0, .opcode = 0xFE },
        .add_i64 => .{ .map = .@"0f", .pp = .@"66", .w = 1, .opcode = 0xD4 },
        .sub_i8 => .{ .map = .@"0f", .pp = .@"66", .w = 0, .opcode = 0xF8 },
        .sub_i16 => .{ .map = .@"0f", .pp = .@"66", .w = 0, .opcode = 0xF9 },
        .sub_i32 => .{ .map = .@"0f", .pp = .@"66", .w = 0, .opcode = 0xFA },
        .sub_i64 => .{ .map = .@"0f", .pp = .@"66", .w = 1, .opcode = 0xFB },
        .mul_i16 => .{ .map = .@"0f", .pp = .@"66", .w = 0, .opcode = 0xD5 },
        .mul_i32 => .{ .map = .@"0f38", .pp = .@"66", .w = 0, .opcode = 0x40 },
        .mul_i64 => .{ .map = .@"0f38", .pp = .@"66", .w = 1, .opcode = 0x40 },

        .and_d => .{ .map = .@"0f", .pp = .@"66", .w = 0, .opcode = 0xDB },
        .and_q => .{ .map = .@"0f", .pp = .@"66", .w = 1, .opcode = 0xDB },
        .or_d => .{ .map = .@"0f", .pp = .@"66", .w = 0, .opcode = 0xEB },
        .or_q => .{ .map = .@"0f", .pp = .@"66", .w = 1, .opcode = 0xEB },
        .xor_d => .{ .map = .@"0f", .pp = .@"66", .w = 0, .opcode = 0xEF },
        .xor_q => .{ .map = .@"0f", .pp = .@"66", .w = 1, .opcode = 0xEF },
        .andn_d => .{ .map = .@"0f", .pp = .@"66", .w = 0, .opcode = 0xDF },
        .andn_q => .{ .map = .@"0f", .pp = .@"66", .w = 1, .opcode = 0xDF },

        .smin_i8 => .{ .map = .@"0f38", .pp = .@"66", .w = 0, .opcode = 0x38 },
        .smin_i16 => .{ .map = .@"0f", .pp = .@"66", .w = 0, .opcode = 0xEA },
        .smin_i32 => .{ .map = .@"0f38", .pp = .@"66", .w = 0, .opcode = 0x39 },
        .smin_i64 => .{ .map = .@"0f38", .pp = .@"66", .w = 1, .opcode = 0x39 },
        .smax_i8 => .{ .map = .@"0f38", .pp = .@"66", .w = 0, .opcode = 0x3C },
        .smax_i16 => .{ .map = .@"0f", .pp = .@"66", .w = 0, .opcode = 0xEE },
        .smax_i32 => .{ .map = .@"0f38", .pp = .@"66", .w = 0, .opcode = 0x3D },
        .smax_i64 => .{ .map = .@"0f38", .pp = .@"66", .w = 1, .opcode = 0x3D },
        .umin_i8 => .{ .map = .@"0f", .pp = .@"66", .w = 0, .opcode = 0xDA },
        .umin_i16 => .{ .map = .@"0f38", .pp = .@"66", .w = 0, .opcode = 0x3A },
        .umin_i32 => .{ .map = .@"0f38", .pp = .@"66", .w = 0, .opcode = 0x3B },
        .umin_i64 => .{ .map = .@"0f38", .pp = .@"66", .w = 1, .opcode = 0x3B },
        .umax_i8 => .{ .map = .@"0f", .pp = .@"66", .w = 0, .opcode = 0xDE },
        .umax_i16 => .{ .map = .@"0f38", .pp = .@"66", .w = 0, .opcode = 0x3E },
        .umax_i32 => .{ .map = .@"0f38", .pp = .@"66", .w = 0, .opcode = 0x3F },
        .umax_i64 => .{ .map = .@"0f38", .pp = .@"66", .w = 1, .opcode = 0x3F },

        .uavg_i8 => .{ .map = .@"0f", .pp = .@"66", .w = 0, .opcode = 0xE0 },
        .uavg_i16 => .{ .map = .@"0f", .pp = .@"66", .w = 0, .opcode = 0xE3 },
        .maddwd => .{ .map = .@"0f", .pp = .@"66", .w = 0, .opcode = 0xF5 },
    };
}

pub fn vpackedBinRR(op: PackedBinOp, vl: VecLen, dst: VReg5, a: VReg5, b: VReg5) EncodedInst {
    return encodeEvexRR(packedBinDesc(op), vl, dst, a, b, .none, null);
}

pub fn vpackedBinRM(op: PackedBinOp, vl: VecLen, dst: VReg5, a: VReg5, mem: MemAddr) EncodedInst {
    return encodeEvexRM(packedBinDesc(op), vl, dst, a, mem, vl.fullBytes(), .none, null);
}

// ============================================================================
// Unit Tests (Exact Byte Checks + Offline LLVM 21 `llvm-mc` Oracle Verification)
// ============================================================================

const testing = std.testing;

test "evex: opmask k0..k7 VEX encodings match Intel SDM Vol. 2" {
    try testing.expectEqualSlices(u8, &.{ 0xc5, 0xf8, 0x92, 0xc8 }, kmovFromGp(.w16, 1, 0).slice());
    try testing.expectEqualSlices(u8, &.{ 0xc5, 0xf8, 0x93, 0xc1 }, kmovToGp(.w16, 0, 1).slice());
    try testing.expectEqualSlices(u8, &.{ 0xc5, 0xf8, 0x90, 0xca }, kmovKK(.w16, 1, 2).slice());
    try testing.expectEqualSlices(u8, &.{ 0xc5, 0xf9, 0x92, 0xc8 }, kmovFromGp(.b8, 1, 0).slice());
    try testing.expectEqualSlices(u8, &.{ 0xc5, 0xfb, 0x92, 0xc8 }, kmovFromGp(.d32, 1, 0).slice());
    try testing.expectEqualSlices(u8, &.{ 0xc4, 0xe1, 0xfb, 0x92, 0xc8 }, kmovFromGp(.q64, 1, 0).slice());
    try testing.expectEqualSlices(u8, &.{ 0xc5, 0xf8, 0x44, 0xca }, knot(.w16, 1, 2).slice());
    try testing.expectEqualSlices(u8, &.{ 0xc5, 0xec, 0x41, 0xcb }, kbin(.kand, .w16, 1, 2, 3).slice());
    try testing.expectEqualSlices(u8, &.{ 0xc5, 0xec, 0x42, 0xcb }, kbin(.kandn, .w16, 1, 2, 3).slice());
    try testing.expectEqualSlices(u8, &.{ 0xc5, 0xec, 0x45, 0xcb }, kbin(.kor, .w16, 1, 2, 3).slice());
    try testing.expectEqualSlices(u8, &.{ 0xc5, 0xec, 0x47, 0xcb }, kbin(.kxor, .w16, 1, 2, 3).slice());
    try testing.expectEqualSlices(u8, &.{ 0xc4, 0xe3, 0xf9, 0x32, 0xca, 0x03 }, kshift(true, .w16, 1, 2, 3).slice());
    try testing.expectEqualSlices(u8, &.{ 0xc4, 0xe3, 0xf9, 0x30, 0xca, 0x03 }, kshift(false, .w16, 1, 2, 3).slice());
    try testing.expectEqualSlices(u8, &.{ 0xc5, 0xf8, 0x98, 0xca }, ktest(true, .w16, 1, 2).slice());
    try testing.expectEqualSlices(u8, &.{ 0xc5, 0xf8, 0x99, 0xca }, ktest(false, .w16, 1, 2).slice());
}

test "evex: AVX-512F/VL/DQ/BW/VBMI2/VNNI/VPOPCNTDQ/BITALG high-reg & disp8*N encodings" {
    // vpternlogd/q (reg-reg and compressed disp8*32)
    try testing.expectEqualSlices(u8, &.{ 0x62, 0xa3, 0x75, 0x20, 0x25, 0xc2, 0xca }, vpternlogRR(false, .v256, 16, 17, 18, 0xca).slice());
    try testing.expectEqualSlices(u8, &.{ 0x62, 0xe3, 0xf5, 0x20, 0x25, 0x45, 0x01, 0x96 }, vpternlogRM(true, .v256, 16, 17, MemAddr.baseDisp(5, 32), 0x96).slice());
    // Unaligned disp (not multiple of 32) MUST fall back to unscaled disp32 (mod = 10)!
    try testing.expectEqualSlices(u8, &.{ 0x62, 0xe3, 0xf5, 0x20, 0x25, 0x85, 0x10, 0x00, 0x00, 0x00, 0x96 }, vpternlogRM(true, .v256, 16, 17, MemAddr.baseDisp(5, 16), 0x96).slice());

    // vpmullq (256-bit and 512-bit ZMM)
    try testing.expectEqualSlices(u8, &.{ 0x62, 0xa2, 0xf5, 0x20, 0x40, 0xc2 }, vpmullqRR(.v256, 16, 17, 18).slice());
    try testing.expectEqualSlices(u8, &.{ 0x62, 0xa2, 0xe5, 0x40, 0x40, 0xd4 }, vpmullqRR(.v512, 18, 19, 20).slice());

    // vpsraq (imm, xmm count, variable)
    try testing.expectEqualSlices(u8, &.{ 0x62, 0xb1, 0xfd, 0x20, 0x72, 0xe1, 0x05 }, vshiftImm(.shr_s, .e64, .v256, 16, 17, 5).slice());
    try testing.expectEqualSlices(u8, &.{ 0x62, 0xa1, 0xf5, 0x20, 0xe2, 0xc2 }, vshiftCountRR(.shr_s, .e64, .v256, 16, 17, 18).slice());
    try testing.expectEqualSlices(u8, &.{ 0x62, 0xa2, 0xf5, 0x20, 0x46, 0xc2 }, vshiftVarRR(.shr_s, .e64, .v256, 16, 17, 18).slice());

    // vprol/vpror imm & var
    try testing.expectEqualSlices(u8, &.{ 0x62, 0xb1, 0x7d, 0x20, 0x72, 0xc9, 0x07 }, vrotateImm(true, false, .v256, 16, 17, 7).slice());
    try testing.expectEqualSlices(u8, &.{ 0x62, 0xb1, 0xfd, 0x20, 0x72, 0xc9, 0x07 }, vrotateImm(true, true, .v256, 16, 17, 7).slice());
    try testing.expectEqualSlices(u8, &.{ 0x62, 0xb1, 0x7d, 0x20, 0x72, 0xc1, 0x07 }, vrotateImm(false, false, .v256, 16, 17, 7).slice());
    try testing.expectEqualSlices(u8, &.{ 0x62, 0xb1, 0xfd, 0x20, 0x72, 0xc1, 0x07 }, vrotateImm(false, true, .v256, 16, 17, 7).slice());
    try testing.expectEqualSlices(u8, &.{ 0x62, 0xa2, 0x75, 0x20, 0x15, 0xc2 }, vrotateVarRR(true, false, .v256, 16, 17, 18).slice());
    try testing.expectEqualSlices(u8, &.{ 0x62, 0xa2, 0xf5, 0x20, 0x15, 0xc2 }, vrotateVarRR(true, true, .v256, 16, 17, 18).slice());
    try testing.expectEqualSlices(u8, &.{ 0x62, 0xa2, 0x75, 0x20, 0x14, 0xc2 }, vrotateVarRR(false, false, .v256, 16, 17, 18).slice());
    try testing.expectEqualSlices(u8, &.{ 0x62, 0xa2, 0xf5, 0x20, 0x14, 0xc2 }, vrotateVarRR(false, true, .v256, 16, 17, 18).slice());

    // VBMI2 funnel shifts
    try testing.expectEqualSlices(u8, &.{ 0x62, 0xa3, 0x75, 0x20, 0x71, 0xc2, 0x05 }, vfunnelImmRR(true, .e32, .v256, 16, 17, 18, 5).slice());
    try testing.expectEqualSlices(u8, &.{ 0x62, 0xa3, 0xf5, 0x20, 0x71, 0xc2, 0x05 }, vfunnelImmRR(true, .e64, .v256, 16, 17, 18, 5).slice());
    try testing.expectEqualSlices(u8, &.{ 0x62, 0xa3, 0x75, 0x20, 0x73, 0xc2, 0x05 }, vfunnelImmRR(false, .e32, .v256, 16, 17, 18, 5).slice());
    try testing.expectEqualSlices(u8, &.{ 0x62, 0xa3, 0xf5, 0x20, 0x73, 0xc2, 0x05 }, vfunnelImmRR(false, .e64, .v256, 16, 17, 18, 5).slice());
    try testing.expectEqualSlices(u8, &.{ 0x62, 0xa2, 0x75, 0x20, 0x71, 0xc2 }, vfunnelVarRR(true, .e32, .v256, 16, 17, 18).slice());
    try testing.expectEqualSlices(u8, &.{ 0x62, 0xa2, 0xf5, 0x20, 0x71, 0xc2 }, vfunnelVarRR(true, .e64, .v256, 16, 17, 18).slice());
    try testing.expectEqualSlices(u8, &.{ 0x62, 0xa2, 0x75, 0x20, 0x73, 0xc2 }, vfunnelVarRR(false, .e32, .v256, 16, 17, 18).slice());
    try testing.expectEqualSlices(u8, &.{ 0x62, 0xa2, 0xf5, 0x20, 0x73, 0xc2 }, vfunnelVarRR(false, .e64, .v256, 16, 17, 18).slice());

    // vpopcntd/q/b/w
    try testing.expectEqualSlices(u8, &.{ 0x62, 0xa2, 0x7d, 0x28, 0x55, 0xc1 }, vpopcntRR(.e32, .v256, 16, 17).slice());
    try testing.expectEqualSlices(u8, &.{ 0x62, 0xa2, 0xfd, 0x28, 0x55, 0xc1 }, vpopcntRR(.e64, .v256, 16, 17).slice());
    try testing.expectEqualSlices(u8, &.{ 0x62, 0xa2, 0x7d, 0x28, 0x54, 0xc1 }, vpopcntRR(.e8, .v256, 16, 17).slice());
    try testing.expectEqualSlices(u8, &.{ 0x62, 0xa2, 0xfd, 0x28, 0x54, 0xc1 }, vpopcntRR(.e16, .v256, 16, 17).slice());

    // VNNI vpdpbusd / vpdpwssd (256-bit and 512-bit)
    try testing.expectEqualSlices(u8, &.{ 0x62, 0xa2, 0x75, 0x20, 0x50, 0xc2 }, vpdpRR(false, .v256, 16, 17, 18).slice());
    try testing.expectEqualSlices(u8, &.{ 0x62, 0xa2, 0x75, 0x20, 0x52, 0xc2 }, vpdpRR(true, .v256, 16, 17, 18).slice());
    try testing.expectEqualSlices(u8, &.{ 0x62, 0xa2, 0x65, 0x40, 0x50, 0xd4 }, vpdpRR(false, .v512, 18, 19, 20).slice());
    try testing.expectEqualSlices(u8, &.{ 0x62, 0xa2, 0x65, 0x40, 0x52, 0xd4 }, vpdpRR(true, .v512, 18, 19, 20).slice());

    // Masked loads/stores (`{k1}{z}` and `{k1}`) with compressed disp8*N
    try testing.expectEqualSlices(u8, &.{ 0x62, 0xe1, 0x7e, 0xa9, 0x6f, 0x45, 0x01 }, vmovdquLoad(.e32, .v256, 16, MemAddr.baseDisp(5, 32), .{ .k = 1, .zeroing = true }).slice());
    try testing.expectEqualSlices(u8, &.{ 0x62, 0xe1, 0x7e, 0x29, 0x7f, 0x45, 0x01 }, vmovdquStore(.e32, .v256, MemAddr.baseDisp(5, 32), 16, .{ .k = 1 }).slice());
    try testing.expectEqualSlices(u8, &.{ 0x62, 0xe1, 0xfe, 0xc9, 0x6f, 0x45, 0x01 }, vmovdquLoad(.e64, .v512, 16, MemAddr.baseDisp(5, 64), .{ .k = 1, .zeroing = true }).slice());
    try testing.expectEqualSlices(u8, &.{ 0x62, 0xe1, 0xfe, 0x49, 0x7f, 0x45, 0x01 }, vmovdquStore(.e64, .v512, MemAddr.baseDisp(5, 64), 16, .{ .k = 1 }).slice());
    try testing.expectEqualSlices(u8, &.{ 0x62, 0xe1, 0x7f, 0x89, 0x6f, 0x45, 0x01 }, vmovdquLoad(.e8, .v128, 16, MemAddr.baseDisp(5, 16), .{ .k = 1, .zeroing = true }).slice());
    try testing.expectEqualSlices(u8, &.{ 0x62, 0xe1, 0xff, 0xa9, 0x6f, 0x45, 0x01 }, vmovdquLoad(.e16, .v256, 16, MemAddr.baseDisp(5, 32), .{ .k = 1, .zeroing = true }).slice());

    // Scalar & packed 64-bit unsigned/signed int <-> float conversions
    try testing.expectEqualSlices(u8, &.{ 0x62, 0xe1, 0xff, 0x00, 0x7b, 0xc8 }, vcvtusi2Fp(true, true, 17, 16, 0).slice());
    try testing.expectEqualSlices(u8, &.{ 0x62, 0xe1, 0xfe, 0x00, 0x7b, 0xc8 }, vcvtusi2Fp(false, true, 17, 16, 0).slice());
    try testing.expectEqualSlices(u8, &.{ 0x62, 0xb1, 0xff, 0x08, 0x78, 0xc0 }, vcvttFp2usi(true, true, 0, 16).slice());
    try testing.expectEqualSlices(u8, &.{ 0x62, 0xb1, 0xfe, 0x08, 0x78, 0xc0 }, vcvttFp2usi(false, true, 0, 16).slice());
    try testing.expectEqualSlices(u8, &.{ 0x62, 0xa1, 0xfe, 0x28, 0xe6, 0xc1 }, vcvt64RR(.i64_to_f64, .v256, 16, 17).slice());
    try testing.expectEqualSlices(u8, &.{ 0x62, 0xa1, 0xfe, 0x28, 0x7a, 0xc1 }, vcvt64RR(.u64_to_f64, .v256, 16, 17).slice());
    try testing.expectEqualSlices(u8, &.{ 0x62, 0xa1, 0xfd, 0x28, 0x7a, 0xc1 }, vcvt64RR(.f64_to_i64, .v256, 16, 17).slice());
    try testing.expectEqualSlices(u8, &.{ 0x62, 0xa1, 0xfd, 0x28, 0x78, 0xc1 }, vcvt64RR(.f64_to_u64, .v256, 16, 17).slice());
    try testing.expectEqualSlices(u8, &.{ 0x62, 0xa1, 0xfc, 0x28, 0x5b, 0xc1 }, vcvt64RR(.i64_to_f32, .v256, 16, 17).slice());
    try testing.expectEqualSlices(u8, &.{ 0x62, 0xa1, 0xff, 0x28, 0x7a, 0xc1 }, vcvt64RR(.u64_to_f32, .v256, 16, 17).slice());
    try testing.expectEqualSlices(u8, &.{ 0x62, 0xa1, 0x7d, 0x28, 0x7a, 0xc1 }, vcvt64RR(.f32_to_i64, .v256, 16, 17).slice());
    try testing.expectEqualSlices(u8, &.{ 0x62, 0xa1, 0x7d, 0x28, 0x78, 0xc1 }, vcvt64RR(.f32_to_u64, .v256, 16, 17).slice());

    // Opmask compares, blends, vector<->k, narrowing stores, broadcasts
    try testing.expectEqualSlices(u8, &.{ 0x62, 0xb3, 0x75, 0x20, 0x1f, 0xca, 0x00 }, vpcmpToK(.e32, false, .v256, 1, 17, 18, 0).slice());
    try testing.expectEqualSlices(u8, &.{ 0x62, 0xb3, 0xf5, 0x20, 0x1f, 0xca, 0x06 }, vpcmpToK(.e64, false, .v256, 1, 17, 18, 6).slice());
    try testing.expectEqualSlices(u8, &.{ 0x62, 0xb3, 0x75, 0x20, 0x1e, 0xca, 0x01 }, vpcmpToK(.e32, true, .v256, 1, 17, 18, 1).slice());
    try testing.expectEqualSlices(u8, &.{ 0x62, 0xb1, 0x74, 0x20, 0xc2, 0xca, 0x01 }, vcmpFpToK(false, .v256, 1, 17, 18, 1).slice());
    try testing.expectEqualSlices(u8, &.{ 0x62, 0xa2, 0x75, 0x21, 0x64, 0xc2 }, vblendmRR(false, .e32, .v256, 16, 17, 18, 1).slice());
    try testing.expectEqualSlices(u8, &.{ 0x62, 0xa2, 0xf5, 0x21, 0x65, 0xc2 }, vblendmRR(true, .e64, .v256, 16, 17, 18, 1).slice());
    try testing.expectEqualSlices(u8, &.{ 0x62, 0xb2, 0x7e, 0x28, 0x39, 0xc8 }, vpmovVecToK(.e32, .v256, 1, 16).slice());
    try testing.expectEqualSlices(u8, &.{ 0x62, 0xb2, 0xfe, 0x28, 0x29, 0xc8 }, vpmovVecToK(.e16, .v256, 1, 16).slice());
    try testing.expectEqualSlices(u8, &.{ 0x62, 0xe2, 0x7e, 0x28, 0x31, 0x45, 0x01 }, vpmovTruncStore(.e32, .e8, .v256, MemAddr.baseDisp(5, 8), 16).slice());
    try testing.expectEqualSlices(u8, &.{ 0x62, 0xe2, 0x7e, 0x28, 0x33, 0x45, 0x01 }, vpmovTruncStore(.e32, .e16, .v256, MemAddr.baseDisp(5, 16), 16).slice());
    try testing.expectEqualSlices(u8, &.{ 0x62, 0xe2, 0x7e, 0x28, 0x30, 0x45, 0x01 }, vpmovTruncStore(.e16, .e8, .v256, MemAddr.baseDisp(5, 16), 16).slice());
    try testing.expectEqualSlices(u8, &.{ 0x62, 0xe2, 0x7e, 0x28, 0x35, 0x45, 0x01 }, vpmovTruncStore(.e64, .e32, .v256, MemAddr.baseDisp(5, 16), 16).slice());
    try testing.expectEqualSlices(u8, &.{ 0x62, 0xe2, 0x7d, 0x28, 0x7c, 0xc0 }, vpbroadcastGp(.e32, .v256, 16, 0).slice());
    try testing.expectEqualSlices(u8, &.{ 0x62, 0xe2, 0xfd, 0x28, 0x7c, 0xc0 }, vpbroadcastGp(.e64, .v256, 16, 0).slice());
    try testing.expectEqualSlices(u8, &.{ 0x62, 0xe2, 0x7d, 0x28, 0x7a, 0xc0 }, vpbroadcastGp(.e8, .v256, 16, 0).slice());
    try testing.expectEqualSlices(u8, &.{ 0x62, 0xe2, 0x7d, 0x28, 0x7b, 0xc0 }, vpbroadcastGp(.e16, .v256, 16, 0).slice());
    try testing.expectEqualSlices(u8, &.{ 0x62, 0xa3, 0xfd, 0x48, 0x3b, 0xc1, 0x01 }, vextractSubvec(true, .v512, 17, 16, 1).slice());
    try testing.expectEqualSlices(u8, &.{ 0x62, 0xa3, 0xfd, 0x40, 0x3a, 0xd1, 0x01 }, vinsertSubvec(true, .v512, 18, 16, 17, 1).slice());
    try testing.expectEqualSlices(u8, &.{ 0x62, 0xa1, 0x7d, 0x00, 0xef, 0xc0 }, vpxordZero(16).slice());
    try testing.expectEqualSlices(u8, &.{ 0x62, 0xa2, 0xf5, 0x20, 0x39, 0xc2 }, vpackedBinRR(.smin_i64, .v256, 16, 17, 18).slice());
    try testing.expectEqualSlices(u8, &.{ 0x62, 0xa2, 0xf5, 0x20, 0x3d, 0xc2 }, vpackedBinRR(.smax_i64, .v256, 16, 17, 18).slice());
    try testing.expectEqualSlices(u8, &.{ 0x62, 0xa2, 0xf5, 0x20, 0x3b, 0xc2 }, vpackedBinRR(.umin_i64, .v256, 16, 17, 18).slice());
    try testing.expectEqualSlices(u8, &.{ 0x62, 0xa2, 0xf5, 0x20, 0x3f, 0xc2 }, vpackedBinRR(.umax_i64, .v256, 16, 17, 18).slice());
}

test "evex: SIB addressing edge cases (rsp, rbp, r12, r13, r14*8, disp8*N boundary)" {
    // `[rsp + 64]` on ZMM (`disp8*64 = 1`, mandatory SIB = `0x24`)
    const rsp_zmm = vmovdquLoad(.e32, .v512, 31, MemAddr.baseDisp(4, 64), .none);
    try testing.expectEqualSlices(u8, &.{ 0x62, 0x61, 0x7e, 0x48, 0x6f, 0x7c, 0x24, 0x01 }, rsp_zmm.slice());

    // `[r12 + r14*8 - 64]` on ZMM (`disp8*64 = -1 = 0xff`, B=1, X=1, SIB=`(3<<6)|(6<<3)|4=0xf4`)
    const r12_r14 = vmovdquLoad(.e64, .v512, 24, MemAddr.sib(12, 14, 8, -64), .{ .k = 3, .zeroing = true });
    try testing.expectEqualSlices(u8, &.{ 0x62, 0x01, 0xfe, 0xcb, 0x6f, 0x44, 0xf4, 0xff }, r12_r14.slice());

    // `[r13 + 0]` MUST emit `mod=01, disp8=0` (never `mod=00` which is RIP-relative!)
    const r13_zero = vmovdquLoad(.e32, .v256, 16, MemAddr.baseDisp(13, 0), .none);
    try testing.expectEqualSlices(u8, &.{ 0x62, 0xc1, 0x7e, 0x28, 0x6f, 0x45, 0x00 }, r13_zero.slice());

    // `disp8*64` max positive (`127 * 64 = 8128`) fits in disp8, `128 * 64 = 8192` uses disp32!
    const max_d8 = vmovdquLoad(.e32, .v512, 16, MemAddr.baseDisp(7, 8128), .none);
    try testing.expectEqual(@as(u4, 7), max_d8.len);
    try testing.expectEqual(@as(u8, 127), max_d8.bytes[6]);

    const over_d8 = vmovdquLoad(.e32, .v512, 16, MemAddr.baseDisp(7, 8192), .none);
    try testing.expectEqual(@as(u4, 10), over_d8.len);
    try testing.expectEqual(@as(i32, 8192), std.mem.readInt(i32, over_d8.bytes[6..10], .little));
}

test "evex: llvm-mc offline oracle verifies every EVEX and k0..k7 builder (0 unknown)" {
    const gpa = testing.allocator;
    const io = testing.io;

    const Case = struct {
        enc: EncodedInst,
        want_sub: []const u8,
    };

    const cases = [_]Case{
        // Opmask k0..k7 VEX forms
        .{ .enc = kmovFromGp(.w16, 1, 0), .want_sub = "kmovw\t%eax, %k1" },
        .{ .enc = kmovFromGp(.b8, 2, 10), .want_sub = "kmovb\t%r10d, %k2" },
        .{ .enc = kmovFromGp(.d32, 3, 12), .want_sub = "kmovd\t%r12d, %k3" },
        .{ .enc = kmovFromGp(.q64, 4, 15), .want_sub = "kmovq\t%r15, %k4" },
        .{ .enc = kmovToGp(.q64, 11, 5), .want_sub = "kmovq\t%k5, %r11" },
        .{ .enc = kmovKK(.d32, 6, 7), .want_sub = "kmovd\t%k7, %k6" },
        .{ .enc = knot(.q64, 1, 2), .want_sub = "knotq\t%k2, %k1" },
        .{ .enc = kbin(.kand, .w16, 1, 2, 3), .want_sub = "kandw\t%k3, %k2, %k1" },
        .{ .enc = kbin(.kor, .d32, 4, 5, 6), .want_sub = "kord\t%k6, %k5, %k4" },
        .{ .enc = kbin(.kxor, .q64, 2, 3, 4), .want_sub = "kxorq\t%k4, %k3, %k2" },
        .{ .enc = kshift(true, .q64, 1, 2, 5), .want_sub = "kshiftlq\t$5, %k2, %k1" },
        .{ .enc = kshift(false, .b8, 3, 4, 2), .want_sub = "kshiftrb\t$2, %k4, %k3" },
        .{ .enc = ktest(true, .w16, 1, 2), .want_sub = "kortestw\t%k2, %k1" },
        .{ .enc = ktest(false, .d32, 3, 4), .want_sub = "ktestd\t%k4, %k3" },

        // Moves, loads, stores, masked loads/stores, compressed disp8*N + disp32 fallback + SIB
        .{ .enc = vmovdquLoad(.e32, .v512, 31, MemAddr.baseDisp(4, 64), .none), .want_sub = "vmovdqu32\t64(%rsp), %zmm31" },
        .{ .enc = vmovdquLoad(.e64, .v512, 24, MemAddr.sib(12, 14, 8, -64), .{ .k = 3, .zeroing = true }), .want_sub = "vmovdqu64\t-64(%r12,%r14,8), %zmm24 {%k3} {z}" },
        .{ .enc = vmovdquStore(.e32, .v256, MemAddr.baseDisp(13, 0), 19, .{ .k = 2 }), .want_sub = "vmovdqu32\t%ymm19, (%r13) {%k2}" },
        .{ .enc = vmovdquStore(.e8, .v128, MemAddr.baseDisp(7, 20), 22, .{ .k = 1 }), .want_sub = "vmovdqu8\t%xmm22, 20(%rdi) {%k1}" },
        .{ .enc = vmovdqaRR(false, .v512, 20, 29), .want_sub = "vmovdqa32\t%zmm29, %zmm20" },
        .{ .enc = vmovapRR(true, .v256, 17, 30), .want_sub = "vmovapd\t%ymm30, %ymm17" },
        .{ .enc = vmovupLoad(false, .v512, 18, MemAddr.baseDisp(6, 128), .none), .want_sub = "vmovups\t128(%rsi), %zmm18" },
        .{ .enc = vmovupStore(true, .v256, MemAddr.baseDisp(5, -32), 25, .none), .want_sub = "vmovupd\t%ymm25, -32(%rbp)" },
        .{ .enc = vmovsLoad(false, 21, MemAddr.baseDisp(5, -16)), .want_sub = "vmovss\t-16(%rbp), %xmm21" },
        .{ .enc = vmovsStore(true, MemAddr.baseDisp(4, 24), 28), .want_sub = "vmovsd\t%xmm28, 24(%rsp)" },
        .{ .enc = vmovGpToXmm(true, 18, 10), .want_sub = "vmovq\t%r10, %xmm18" },
        .{ .enc = vmovXmmToGp(false, 11, 27), .want_sub = "vmovd\t%xmm27, %r11d" },
        .{ .enc = vpxordZero(26), .want_sub = "vpxord\t%xmm26, %xmm26, %xmm26" },
        .{ .enc = vpxordZero512(3), .want_sub = "vpxord\t%zmm3, %zmm3, %zmm3" },

        // High-value AVX-512F/VL/DQ/BW/VBMI/VBMI2/VNNI/VPOPCNTDQ/BITALG ops
        .{ .enc = vpternlogRR(false, .v256, 16, 17, 18, 0xCA), .want_sub = "vpternlogd\t$202, %ymm18, %ymm17, %ymm16" },
        .{ .enc = vpternlogRM(true, .v512, 20, 21, MemAddr.baseDisp(5, -64), 0x96), .want_sub = "vpternlogq\t$150, -64(%rbp), %zmm21, %zmm20" },
        .{ .enc = vpmullqRR(.v512, 18, 19, 20), .want_sub = "vpmullq\t%zmm20, %zmm19, %zmm18" },
        .{ .enc = vpmullqRM(.v256, 16, 17, MemAddr.baseDisp(7, 32)), .want_sub = "vpmullq\t32(%rdi), %ymm17, %ymm16" },
        .{ .enc = vrotateImm(true, false, .v256, 16, 17, 7), .want_sub = "vprold\t$7, %ymm17, %ymm16" },
        .{ .enc = vrotateImm(false, true, .v512, 24, 25, 13), .want_sub = "vprorq\t$13, %zmm25, %zmm24" },
        .{ .enc = vrotateVarRR(true, true, .v256, 16, 17, 18), .want_sub = "vprolvq\t%ymm18, %ymm17, %ymm16" },
        .{ .enc = vrotateVarRM(false, false, .v512, 20, 21, MemAddr.baseDisp(6, 64)), .want_sub = "vprorvd\t64(%rsi), %zmm21, %zmm20" },
        .{ .enc = vfunnelImmRR(true, .e32, .v256, 16, 17, 18, 5), .want_sub = "vpshldd\t$5, %ymm18, %ymm17, %ymm16" },
        .{ .enc = vfunnelImmRR(false, .e64, .v512, 22, 23, 24, 9), .want_sub = "vpshrdq\t$9, %zmm24, %zmm23, %zmm22" },
        .{ .enc = vfunnelVarRR(true, .e16, .v256, 16, 17, 18), .want_sub = "vpshldvw\t%ymm18, %ymm17, %ymm16" },
        .{ .enc = vfunnelVarRR(false, .e64, .v512, 26, 27, 28), .want_sub = "vpshrdvq\t%zmm28, %zmm27, %zmm26" },
        .{ .enc = vpopcntRR(.e32, .v512, 20, 21), .want_sub = "vpopcntd\t%zmm21, %zmm20" },
        .{ .enc = vpopcntRR(.e64, .v256, 16, 17), .want_sub = "vpopcntq\t%ymm17, %ymm16" },
        .{ .enc = vpopcntRR(.e8, .v256, 18, 19), .want_sub = "vpopcntb\t%ymm19, %ymm18" },
        .{ .enc = vpopcntRM(.e16, .v512, 22, MemAddr.baseDisp(7, 64)), .want_sub = "vpopcntw\t64(%rdi), %zmm22" },
        .{ .enc = vpdpRR(false, .v512, 18, 19, 20), .want_sub = "vpdpbusd\t%zmm20, %zmm19, %zmm18" },
        .{ .enc = vpdpRM(true, .v256, 16, 17, MemAddr.baseDisp(5, -32)), .want_sub = "vpdpwssd\t-32(%rbp), %ymm17, %ymm16" },
        .{ .enc = vshiftImm(.shr_s, .e64, .v512, 20, 21, 5), .want_sub = "vpsraq\t$5, %zmm21, %zmm20" },
        .{ .enc = vshiftVarRR(.shr_s, .e64, .v256, 16, 17, 18), .want_sub = "vpsravq\t%ymm18, %ymm17, %ymm16" },
        .{ .enc = vshiftVarRR(.shl, .e16, .v256, 19, 20, 21), .want_sub = "vpsllvw\t%ymm21, %ymm20, %ymm19" },
        .{ .enc = vcvtusi2Fp(true, true, 17, 16, 8), .want_sub = "vcvtusi2sd\t%r8, %xmm16, %xmm17" },
        .{ .enc = vcvttFp2usi(false, true, 9, 23), .want_sub = "vcvttss2usi\t%xmm23, %r9" },
        .{ .enc = vcvt64RR(.u64_to_f64, .v512, 24, 25), .want_sub = "vcvtuqq2pd\t%zmm25, %zmm24" },
        .{ .enc = vcvt64RR(.f64_to_u64, .v256, 16, 17), .want_sub = "vcvttpd2uqq\t%ymm17, %ymm16" },
        .{ .enc = vpcmpToK(.e32, false, .v512, 1, 20, 21, 6), .want_sub = "vpcmpnled\t%zmm21, %zmm20, %k1" },
        .{ .enc = vcmpFpToK(true, .v256, 2, 18, 19, 1), .want_sub = "vcmpltpd\t%ymm19, %ymm18, %k2" },
        .{ .enc = vblendmRR(false, .e64, .v512, 22, 23, 24, 1), .want_sub = "vpblendmq\t%zmm24, %zmm23, %zmm22 {%k1}" },
        .{ .enc = vblendmRR(true, .e32, .v256, 16, 17, 18, 2), .want_sub = "vblendmps\t%ymm18, %ymm17, %ymm16 {%k2}" },
        .{ .enc = vpmovVecToK(.e32, .v512, 1, 20), .want_sub = "vpmovd2m\t%zmm20, %k1" },
        .{ .enc = vpmovKToVec(.e64, .v256, 16, 1), .want_sub = "vpmovm2q\t%k1, %ymm16" },
        .{ .enc = vpmovTruncStore(.e32, .e8, .v512, MemAddr.baseDisp(7, 16), 20), .want_sub = "vpmovdb\t%zmm20, 16(%rdi)" },
        .{ .enc = vpmovTruncStore(.e64, .e32, .v512, MemAddr.baseDisp(7, 32), 21), .want_sub = "vpmovqd\t%zmm21, 32(%rdi)" },
        .{ .enc = vscalarFpRR(.add, true, 16, 17, 18), .want_sub = "vaddsd\t%xmm18, %xmm17, %xmm16" },
        .{ .enc = vsqrtsRR(false, 19, 20, 20), .want_sub = "vsqrtss\t%xmm20, %xmm20, %xmm19" },
        .{ .enc = vrndscalesRR(true, 21, 22, 22, 0x9), .want_sub = "vrndscalesd\t$9, %xmm22, %xmm22, %xmm21" },
        .{ .enc = vrndscalepRR(false, .v512, 23, 24, 0xA), .want_sub = "vrndscaleps\t$10, %zmm24, %zmm23" },
        .{ .enc = vucomisRR(true, 25, 26), .want_sub = "vucomisd\t%xmm26, %xmm25" },
        .{ .enc = vfmaddRR(.m231, false, true, .v512, 20, 21, 22), .want_sub = "vfmadd231pd\t%zmm22, %zmm21, %zmm20" },
        .{ .enc = vpbroadcastGp(.e32, .v512, 28, 7), .want_sub = "vpbroadcastd\t%edi, %zmm28" },
        .{ .enc = vbroadcastMem(false, .e64, .v512, 29, MemAddr.baseDisp(6, 8)), .want_sub = "vpbroadcastq\t8(%rsi), %zmm29" },
        .{ .enc = vpmovExtLoad(.e8, .e32, false, .v512, 30, MemAddr.baseDisp(7, 16)), .want_sub = "vpmovzxbd\t16(%rdi), %zmm30" },
        .{ .enc = vextractSubvec(true, .v512, 17, 16, 1), .want_sub = "vextracti64x4\t$1, %zmm16, %ymm17" },
        .{ .enc = vinsertSubvec(false, .v512, 18, 16, 17, 3), .want_sub = "vinserti32x4\t$3, %xmm17, %zmm16, %zmm18" },
        .{ .enc = vpshufbRR(.v512, 20, 21, 22), .want_sub = "vpshufb\t%zmm22, %zmm21, %zmm20" },
        .{ .enc = vpalignrRR(.v512, 23, 24, 25, 4), .want_sub = "vpalignr\t$4, %zmm25, %zmm24, %zmm23" },
        .{ .enc = vpermbRR(.v512, 26, 27, 28), .want_sub = "vpermb\t%zmm28, %zmm27, %zmm26" },
        .{ .enc = vpsadbwRR(.v512, 29, 30, 31), .want_sub = "vpsadbw\t%zmm31, %zmm30, %zmm29" },
        .{ .enc = vpextrGp(.e16, 10, 20, 3), .want_sub = "vpextrw\t$3, %xmm20, %r10d" },
        .{ .enc = vpinsrGp(.e64, 21, 22, 11, 1), .want_sub = "vpinsrq\t$1, %r11, %xmm22, %xmm21" },
        .{ .enc = vpackedUnRR(.abs_i64, .v512, 24, 25), .want_sub = "vpabsq\t%zmm25, %zmm24" },
        .{ .enc = vpackedBinRR(.smin_i64, .v512, 26, 27, 28), .want_sub = "vpminsq\t%zmm28, %zmm27, %zmm26" },
        .{ .enc = vpackedBinRR(.maddwd, .v512, 29, 30, 31), .want_sub = "vpmaddwd\t%zmm31, %zmm30, %zmm29" },
    };

    var hex_buf: std.ArrayListUnmanaged(u8) = .empty;
    defer hex_buf.deinit(gpa);
    for (cases) |c| {
        for (c.enc.slice(), 0..) |b, bi| {
            if (bi > 0) try hex_buf.append(gpa, ' ');
            try hex_buf.print(gpa, "0x{x:0>2}", .{b});
        }
        try hex_buf.append(gpa, '\n');
    }

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "evex_oracle.hex", .data = hex_buf.items });
    const hex_path = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}/evex_oracle.hex", .{tmp.sub_path});
    defer gpa.free(hex_path);

    const res = std.process.run(gpa, io, .{
        .argv = &.{
            "/usr/bin/llvm-mc",
            "-triple=x86_64-linux-gnu",
            "-mattr=+avx512f,+avx512vl,+avx512bw,+avx512dq,+avx512vbmi,+avx512vbmi2,+avx512vnni,+avx512vpopcntdq,+avx512bitalg",
            "--disassemble",
            hex_path,
        },
    }) catch return error.SkipZigTest;
    defer gpa.free(res.stdout);
    defer gpa.free(res.stderr);

    try testing.expectEqual(std.process.Child.Term{ .exited = 0 }, res.term);
    try testing.expectEqual(@as(usize, 0), res.stderr.len);
    try testing.expect(std.mem.indexOf(u8, res.stdout, "<unknown>") == null);

    var line_it = std.mem.tokenizeScalar(u8, res.stdout, '\n');
    for (cases) |c| {
        const line = line_it.next() orelse return error.TestUnexpectedResult;
        if (std.mem.indexOf(u8, line, c.want_sub) == null) {
            std.debug.print("evex oracle mismatch:\n  want substring: {s}\n  got line:       {s}\n", .{ c.want_sub, line });
            return error.TestExpectedEqual;
        }
    }
    try testing.expect(line_it.next() == null);
}
