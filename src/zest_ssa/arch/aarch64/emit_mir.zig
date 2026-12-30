//! AArch64 MIR emitter (`IselResult` + `regalloc.AllocResult` -> `codegen/aarch64/Mir.zig`).
//!
//! Why: Emits directly into Zig 0.17.1's native `src/codegen/aarch64/Mir.zig` so
//! both ELF (Linux/Android) and Mach-O (macOS) linkers work out of the box without
//! custom object-file glue.
//!
//! How:
//! 1. Computes the exact 16-byte aligned positive-`sp`-relative `FrameLayout`.
//! 2. Emits prologue instructions in forward order into `prologue_fwd`, body
//!    instructions in forward order into `body_fwd` (recording branch fixups and
//!    forward-indexed relocations), and epilogue instructions in forward order into
//!    `epilogue_fwd`.
//! 3. Patches all intra-function branch offsets (`b`, `b.cond`, `cbz`, `cbnz`),
//!    returning `error.Unsupported` if any branch exceeds its ISA immediate range.
//! 4. Packs into `Mir`'s required single-allocation layout `[body(rev) | prologue(fwd) | epilogue(rev)]`
//!    and flips every relocation label `fwd_idx -> body_len - 1 - fwd_idx` so
//!    `Mir.emit` (which writes `prologue` forward, `body` backward, `epilogue` backward)
//!    and `Mir.deinit` work with 100% fidelity.

const std = @import("std");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;

const InternPool = @import("../../../InternPool.zig");
const link = @import("../../../link.zig");
const Mir = @import("../../../codegen/aarch64/Mir.zig");
const encoding = @import("../../../codegen/aarch64/encoding.zig");
const Instruction = encoding.Instruction;
const Register = encoding.Register;
const ConditionCode = encoding.ConditionCode;
const MoveWideHw = Instruction.DataProcessingImmediate.MoveWideImmediate.Hw;

const ir = @import("../../ir.zig");
const mach = @import("../../mach.zig");
const regalloc = @import("../../regalloc.zig");
const a64_target = @import("target.zig");
const a64_isel = @import("isel.zig");
const frame_layout = @import("frame_layout.zig");

const A64Op = a64_isel.A64Op;
const IselResult = a64_isel.IselResult;
const ScalarType = ir.ScalarType;
const ICmpCond = ir.ICmpCond;
const FCmpCond = ir.FCmpCond;
const MBlockId = mach.MBlockId;
const PhysReg = mach.PhysReg;
const RegClass = mach.RegClass;

pub const EmitError = error{
    Unsupported,
} || Allocator.Error;

pub const EmitResult = struct {
    mir: Mir,
    /// Exact stack bytes consumed by this function (`FrameLayout.totalStackBytes()`).
    total_stack_bytes: u32,
};

/// Emits finalized `codegen/aarch64/Mir.zig` for `ssa_func` from `isel_res` and `alloc`.
///
/// Soundness invariant: never touches `Zcu` or `InternPool` (extern vs local nav addressing
/// is carried explicitly on `ir.InstData.sym.is_extern` from `lower_air`) so emitted MIR is
/// a pure function of `(ssa_func, isel_res, alloc)` and safe for `func_cache`.
pub fn emitMir(
    gpa: Allocator,
    ssa_func: *const ir.Func,
    isel_res: *const IselResult,
    alloc: *const regalloc.AllocResult,
) EmitError!EmitResult {
    var layout = try frame_layout.compute(gpa, ssa_func, .{
        .used_callee_saved_gp = alloc.used_callee_saved_gp,
        .used_callee_saved_fp = alloc.used_callee_saved_fp,
        .spill_slots = alloc.spill_slots,
        .slot_used = isel_res.slot_used,
        .has_calls = isel_res.has_calls,
    });
    defer layout.deinit(gpa);

    var em: Emitter = .{
        .gpa = gpa,
        .ssa_func = ssa_func,
        .isel = isel_res,
        .alloc = alloc,
        .layout = &layout,
    };
    defer em.deinit();

    try em.emitPrologue();
    try em.emitBody();
    try em.emitEpilogue();
    try em.patchBranches();

    const mir = try em.finalizeMir();
    return .{
        .mir = mir,
        .total_stack_bytes = layout.totalStackBytes(),
    };
}

const BranchKind = enum {
    b,
    b_cond,
    cbz,
    cbnz,
    tbz,
    tbnz,
};

const BranchTarget = union(enum) {
    block: MBlockId,
    epilogue,
};

const BranchFixup = struct {
    inst_idx: u32,
    kind: BranchKind,
    cond: ConditionCode = .al,
    reg: Register = .xzr,
    bit: u6 = 0,
    target: BranchTarget,
};

/// Records an inline 4-byte PC-relative jump table emitted immediately after `BR x16`
/// for dense `br_table` switches (`>= 4` cases), patched and remapped in `patchBranches`.
const JumpTableFixup = struct {
    table_start_idx: u32,
    entries_start: u32,
    entries_len: u32,
};

/// Tracks the immediately preceding plain non-atomic/non-volatile `LDR`/`STR` (4/8/16B)
/// within the current basic block so an adjacent contiguous access to the same base can
/// be coalesced in place into a single `LDP`/`STP` with zero heap allocations.
const LastPairable = struct {
    inst_idx: u32,
    is_load: bool,
    is_fp: bool,
    byte_size: u8,
    base: Register,
    rt: Register,
    off: i32,
};

const FwdNavReloc = struct {
    fwd_idx: u32,
    nav: InternPool.Nav.Index,
};

const FwdUavReloc = struct {
    fwd_idx: u32,
    uav: InternPool.Key.Ptr.BaseAddr.Uav,
};

const FwdLazyReloc = struct {
    fwd_idx: u32,
    symbol: link.File.LazySymbol,
};

const FwdGlobalReloc = struct {
    fwd_idx: u32,
    name: [*:0]const u8,
};

pub const Emitter = struct {
    gpa: Allocator,
    ssa_func: *const ir.Func,
    isel: *const IselResult,
    alloc: *const regalloc.AllocResult,
    layout: *const frame_layout.FrameLayout,

    prologue_fwd: std.ArrayListUnmanaged(Instruction) = .empty,
    body_fwd: std.ArrayListUnmanaged(Instruction) = .empty,
    epilogue_fwd: std.ArrayListUnmanaged(Instruction) = .empty,
    block_starts: []u32 = &.{},
    bypass_target: []MBlockId = &.{},
    fixups: std.ArrayListUnmanaged(BranchFixup) = .empty,
    jump_tables: std.ArrayListUnmanaged(JumpTableFixup) = .empty,
    jump_table_targets: std.ArrayListUnmanaged(MBlockId) = .empty,
    last_pairable: ?LastPairable = null,
    nav_relocs_fwd: std.ArrayListUnmanaged(FwdNavReloc) = .empty,
    uav_relocs_fwd: std.ArrayListUnmanaged(FwdUavReloc) = .empty,
    lazy_relocs_fwd: std.ArrayListUnmanaged(FwdLazyReloc) = .empty,
    global_relocs_fwd: std.ArrayListUnmanaged(FwdGlobalReloc) = .empty,

    pub fn deinit(self: *Emitter) void {
        self.prologue_fwd.deinit(self.gpa);
        self.body_fwd.deinit(self.gpa);
        self.epilogue_fwd.deinit(self.gpa);
        if (self.block_starts.len > 0) self.gpa.free(self.block_starts);
        if (self.bypass_target.len > 0) self.gpa.free(self.bypass_target);
        self.fixups.deinit(self.gpa);
        self.jump_tables.deinit(self.gpa);
        self.jump_table_targets.deinit(self.gpa);
        self.nav_relocs_fwd.deinit(self.gpa);
        self.uav_relocs_fwd.deinit(self.gpa);
        self.lazy_relocs_fwd.deinit(self.gpa);
        self.global_relocs_fwd.deinit(self.gpa);
    }

    fn emitPro(self: *Emitter, inst: Instruction) Allocator.Error!void {
        try self.prologue_fwd.append(self.gpa, inst);
    }

    pub fn emit(self: *Emitter, inst: Instruction) Allocator.Error!void {
        try self.body_fwd.append(self.gpa, inst);
    }

    fn emitEpi(self: *Emitter, inst: Instruction) Allocator.Error!void {
        try self.epilogue_fwd.append(self.gpa, inst);
    }

    pub fn emitBranch(self: *Emitter, kind: BranchKind, cond: ConditionCode, reg: Register, target: BranchTarget) Allocator.Error!void {
        const idx: u32 = @intCast(self.body_fwd.items.len);
        try self.body_fwd.append(self.gpa, .nop());
        try self.fixups.append(self.gpa, .{
            .inst_idx = idx,
            .kind = kind,
            .cond = cond,
            .reg = reg,
            .target = target,
        });
    }

    pub fn emitTbzBranch(self: *Emitter, is_nz: bool, reg: Register, bit: u6, target: BranchTarget) Allocator.Error!void {
        const idx: u32 = @intCast(self.body_fwd.items.len);
        try self.body_fwd.append(self.gpa, .nop());
        try self.fixups.append(self.gpa, .{
            .inst_idx = idx,
            .kind = if (is_nz) .tbnz else .tbz,
            .reg = reg,
            .bit = bit,
            .target = target,
        });
    }

    /// Emits a plain non-atomic, non-volatile 4/8/16-byte `LDR` or `STR`, coalescing it
    /// in place with the immediately preceding `LDR`/`STR` into a single `LDP`/`STP`
    /// whenever both target contiguous aligned offsets off the same base register within
    /// `LDP`/`STP`'s signed 7-bit scaled range.
    ///
    /// Safety invariants enforced on `LDP`:
    /// 1. Base-clobber guard: refuses coalescing if the first executed load overwrote `base`
    ///    (pointer chasing `ldr x0, [x0]; ldr x1, [x0, #8]` must read through the new `x0`).
    /// 2. Duplicate destination guard: refuses coalescing if `t1 == t2` (`LDP Rt, Rt` is
    ///    architecturally UNPREDICTABLE on ARMv8-A).
    fn emitPairableMem(
        self: *Emitter,
        is_load: bool,
        is_fp: bool,
        byte_size: u8,
        base: Register,
        rt: Register,
        off: i32,
        inst: Instruction,
    ) Allocator.Error!void {
        if (self.last_pairable) |lp| {
            if (lp.inst_idx + 1 == self.body_fwd.items.len and
                lp.is_load == is_load and
                lp.is_fp == is_fp and
                lp.byte_size == byte_size and
                lp.base.alias == base.alias)
            {
                const bs_i32: i32 = @intCast(byte_size);
                const pair_opt: ?struct { t1: Register, t2: Register, min_off: i32 } = if (off == lp.off + bs_i32)
                    .{ .t1 = lp.rt, .t2 = rt, .min_off = lp.off }
                else if (lp.off == off + bs_i32)
                    .{ .t1 = rt, .t2 = lp.rt, .min_off = off }
                else
                    null;

                if (pair_opt) |p| {
                    const max_off: i32 = @min(63 * bs_i32, 504);
                    const min_bound: i32 = @max(-64 * bs_i32, -512);
                    const in_range = (p.min_off >= min_bound and p.min_off <= max_off and @rem(p.min_off, bs_i32) == 0);
                    const base_clobbered = is_load and !is_fp and (lp.rt.alias == base.alias);
                    const dup_dest = is_load and (p.t1.alias == p.t2.alias);
                    if (in_range and !base_clobbered and !dup_dest) {
                        const off_i10: i10 = @intCast(p.min_off);
                        self.body_fwd.items[lp.inst_idx] = if (is_load)
                            .ldp(p.t1, p.t2, .{ .signed_offset = .{ .base = base, .offset = off_i10 } })
                        else
                            .stp(p.t1, p.t2, .{ .signed_offset = .{ .base = base, .offset = off_i10 } });
                        self.last_pairable = null;
                        return;
                    }
                }
            }
        }

        const idx: u32 = @intCast(self.body_fwd.items.len);
        try self.emit(inst);
        self.last_pairable = .{
            .inst_idx = idx,
            .is_load = is_load,
            .is_fp = is_fp,
            .byte_size = byte_size,
            .base = base,
            .rt = rt,
            .off = off,
        };
    }

    inline fn toEncBitmask(bm: a64_isel.BitmaskImm) Instruction.DataProcessingImmediate.Bitmask {
        return .{
            .N = if (bm.is_64_n) .doubleword else .word,
            .immr = bm.immr,
            .imms = bm.imms,
        };
    }

    inline fn toEncShift(op: a64_isel.ShiftOp) Instruction.DataProcessingRegister.Shift.Op {
        return switch (op) {
            .lsl => .lsl,
            .lsr => .lsr,
            .asr => .asr,
            .ror => .ror,
        };
    }

    inline fn toEncIdxOption(ext: a64_isel.IndexExtend) Instruction.LoadStore.RegisterRegisterOffset.Option {
        return switch (ext) {
            .lsl => .lsl,
            .uxtw => .uxtw,
            .sxtw => .sxtw,
        };
    }

    /// Computes a 4-bit NZCV immediate for `CCMP` such that condition `cc` evaluates to
    /// `want_true` whenever the `CCMP` predicate is false.
    fn nzcvForCond(cc: ConditionCode, want_true: bool) Instruction.Nzcv {
        const eff = if (want_true) cc else invertCond(cc);
        return switch (eff) {
            .eq => .{ .n = false, .z = true, .c = false, .v = false }, // Z == 1
            .ne => .{ .n = false, .z = false, .c = false, .v = false }, // Z == 0
            .hs => .{ .n = false, .z = false, .c = true, .v = false }, // C == 1
            .lo => .{ .n = false, .z = false, .c = false, .v = false }, // C == 0
            .mi => .{ .n = true, .z = false, .c = false, .v = false }, // N == 1
            .pl => .{ .n = false, .z = false, .c = false, .v = false }, // N == 0
            .vs => .{ .n = false, .z = false, .c = false, .v = true }, // V == 1
            .vc => .{ .n = false, .z = false, .c = false, .v = false }, // V == 0
            .hi => .{ .n = false, .z = false, .c = true, .v = false }, // C == 1 && Z == 0
            .ls => .{ .n = false, .z = true, .c = false, .v = false }, // C == 0 || Z == 1
            .ge => .{ .n = false, .z = false, .c = false, .v = false }, // N == V
            .lt => .{ .n = true, .z = false, .c = false, .v = false }, // N != V
            .gt => .{ .n = false, .z = false, .c = false, .v = false }, // Z == 0 && N == V
            .le => .{ .n = false, .z = true, .c = false, .v = false }, // Z == 1 || N != V
            .al, .nv => .{ .n = false, .z = false, .c = false, .v = false },
        };
    }

    /// Emits `FCMP Sn/Dn, #0.0` directly with `opc0 = .zero` (avoiding `encoding.zig:12867`
    /// which encodes `opc0 = .register` for `.zero`).
    fn emitFcmpZero(self: *Emitter, n: Register) Allocator.Error!void {
        try self.emit(.{ .data_processing_vector = .{ .float_compare = .{ .fcmp = .{
            .opc0 = .zero,
            .Rn = n.alias.encode(.{ .V = true }),
            .Rm = @fromBackingInt(@as(u5, 0)),
            .ftype = .fromScalarSize(n.format.scalar),
        } } } });
    }

    /// Emits single-instruction `FMOV Sd/Dd, #imm8` using an encoded 8-bit FP immediate.
    fn emitFmovImm8(self: *Emitter, d: Register, imm8: u8) Allocator.Error!void {
        try self.emit(.{ .data_processing_vector = .{ .float_immediate = .{ .fmov = .{
            .Rd = d.alias.encode(.{ .V = true }),
            .imm8 = @bitCast(imm8),
            .ftype = .fromScalarSize(d.format.scalar),
        } } } });
    }

    // ------------------------------------------------------------------------
    // Register helpers
    // ------------------------------------------------------------------------

    inline fn gpAlias(pr: PhysReg) Register.Alias {
        const Tag = @typeInfo(Register.Alias).@"enum".tag_type;
        return @fromBackingInt(@as(Tag, @backingInt(Register.Alias.r0)) + @as(Tag, pr.index()));
    }

    inline fn fpAlias(pr: PhysReg) Register.Alias {
        const Tag = @typeInfo(Register.Alias).@"enum".tag_type;
        return @fromBackingInt(@as(Tag, @backingInt(Register.Alias.v0)) + @as(Tag, pr.index()));
    }

    inline fn gpX(pr: PhysReg) Register {
        return gpAlias(pr).x();
    }

    pub inline fn gpW(pr: PhysReg) Register {
        return gpAlias(pr).w();
    }

    inline fn gpForBytes(pr: PhysReg, byte_size: u8) Register {
        return if (byte_size == 8) gpX(pr) else gpW(pr);
    }

    inline fn gpForType(pr: PhysReg, ty: ScalarType) Register {
        return switch (ty) {
            .i64, .ptr => gpX(pr),
            else => gpW(pr),
        };
    }

    inline fn resolveTarget(self: *const Emitter, mb: MBlockId) MBlockId {
        if (self.bypass_target.len == 0) return mb;
        const tgt = self.bypass_target[mb.index()];
        return if (tgt != .none) tgt else mb;
    }

    inline fn fpH(pr: PhysReg) Register {
        return fpAlias(pr).h();
    }

    inline fn fpS(pr: PhysReg) Register {
        return fpAlias(pr).s();
    }

    inline fn fpD(pr: PhysReg) Register {
        return fpAlias(pr).d();
    }

    inline fn fpQ(pr: PhysReg) Register {
        return fpAlias(pr).q();
    }

    inline fn fpV16B(pr: PhysReg) Register {
        return fpAlias(pr).@"16b"();
    }

    inline fn fpForBytes(pr: PhysReg, byte_size: u8) Register {
        return switch (byte_size) {
            4 => fpS(pr),
            8 => fpD(pr),
            16 => fpQ(pr),
            else => unreachable,
        };
    }

    inline fn vecElemSize(elem: ir.VecElem) u2 {
        return switch (elem) {
            .i8 => 0,
            .i16 => 1,
            .i32, .f32 => 2,
            .i64, .f64 => 3,
        };
    }

    /// Emits a full 128-bit vector move (`orr vD.16b, vS.16b, vS.16b`); skips self-moves.
    fn emitVMov(self: *Emitter, dst: PhysReg, src: PhysReg) Allocator.Error!void {
        if (dst == src) return;
        try self.emit(.orr(fpV16B(dst), fpV16B(src), .{ .register = fpV16B(src) }));
    }

    /// Encodes an Advanced SIMD three-same integer instruction with `Q = 1` (128-bit lanes).
    inline fn neonIntThreeSame(base_q1: u32, size: u2, dst: PhysReg, lhs: PhysReg, rhs: PhysReg) Instruction {
        const word = base_q1 |
            (@as(u32, size) << 22) |
            (@as(u32, rhs.index()) << 16) |
            (@as(u32, lhs.index()) << 5) |
            @as(u32, dst.index());
        return @bitCast(word);
    }

    /// Encodes an Advanced SIMD three-same FP instruction (`Q = 1`, `sz` at bit 22: `0`=`4s`, `1`=`2d`).
    inline fn neonFpThreeSame(base_q1: u32, is_f64: bool, dst: PhysReg, lhs: PhysReg, rhs: PhysReg) Instruction {
        const word = base_q1 |
            (@as(u32, @intFromBool(is_f64)) << 22) |
            (@as(u32, rhs.index()) << 16) |
            (@as(u32, lhs.index()) << 5) |
            @as(u32, dst.index());
        return @bitCast(word);
    }

    /// Encodes an Advanced SIMD across-lanes reduction instruction (`Q = 1`, `size` in `0..2`).
    inline fn neonAcrossLanes(base_q1: u32, size: u2, dst: PhysReg, src: PhysReg) Instruction {
        assert(size <= 2);
        const word = base_q1 |
            (@as(u32, size) << 22) |
            (@as(u32, src.index()) << 5) |
            @as(u32, dst.index());
        return @bitCast(word);
    }

    /// Encodes `SSHLL`/`USHLL` with shift `#0` (aliases `SXTL`/`UXTL`) for `immh` in `{1, 2, 4}`.
    inline fn neonWidenZero(signed: bool, immh: u4, dst: PhysReg, src: PhysReg) Instruction {
        const base: u32 = if (signed) 0x0f00_a400 else 0x2f00_a400;
        const word = base |
            (@as(u32, immh) << 19) |
            (@as(u32, src.index()) << 5) |
            @as(u32, dst.index());
        return @bitCast(word);
    }

    inline fn scratchX() Register {
        return gpX(a64_target.emitter_scratch_gp); // x17
    }

    inline fn scratchW() Register {
        return gpW(a64_target.emitter_scratch_gp); // w17
    }

    inline fn raScratchX() Register {
        return gpX(a64_target.aapcs64_target_desc.scratch_gp); // x16
    }

    pub inline fn raScratchW() Register {
        return gpW(a64_target.aapcs64_target_desc.scratch_gp); // w16
    }

    inline fn scratchQ() Register {
        return fpQ(a64_target.emitter_scratch_fp); // q30
    }

    inline fn raScratchQ() Register {
        return fpQ(a64_target.aapcs64_target_desc.scratch_fp); // q31
    }

    inline fn scratchV16B() Register {
        return fpV16B(a64_target.emitter_scratch_fp); // v30.16b
    }

    inline fn invertCond(c: ConditionCode) ConditionCode {
        return @fromBackingInt(@backingInt(c) ^ 1);
    }

    // ------------------------------------------------------------------------
    // Immediate & address materialization helpers (work on any target list)
    // ------------------------------------------------------------------------

    fn emitMovImmTo(list: *std.ArrayListUnmanaged(Instruction), gpa: Allocator, dst: Register, val: u64) Allocator.Error!void {
        const is_64 = (dst.format.general == .doubleword);
        const eff: u64 = if (is_64) val else (val & 0xffff_ffff);
        const chunks: [4]u16 = .{
            @truncate(eff),
            @truncate(eff >> 16),
            @truncate(eff >> 32),
            @truncate(eff >> 48),
        };
        const num_chunks: usize = if (is_64) 4 else 2;

        // Count zero vs all-ones 16-bit chunks to pick `movz` vs `movn`.
        var zero_cnt: usize = 0;
        var ones_cnt: usize = 0;
        for (chunks[0..num_chunks]) |c| {
            if (c == 0) zero_cnt += 1;
            if (c == 0xffff) ones_cnt += 1;
        }

        // If `movz`/`movn` would require > 1 instruction, check whether `eff` encodes as a
        // single 1-instruction `ORR dst, XZR/WZR, #bitmask` (repeating patterns like
        // `0x0101_0101_0101_0101`, `0xffff_0000_ffff_0000`, `0x5555_5555_5555_5555`).
        const best_move_wide_insts = num_chunks - @max(zero_cnt, ones_cnt);
        if (best_move_wide_insts > 1) {
            if (a64_isel.encodeBitmaskImm(eff, is_64)) |bm| {
                const zr: Register = if (is_64) .xzr else .wzr;
                try list.append(gpa, .orr(dst, zr, .{ .immediate = toEncBitmask(bm) }));
                return;
            }
        }

        const hw_vals = [4]MoveWideHw{ .@"0", .@"16", .@"32", .@"48" };
        if (ones_cnt > zero_cnt) {
            var first = true;
            for (0..num_chunks) |i| {
                if (chunks[i] != 0xffff) {
                    if (first) {
                        try list.append(gpa, .movn(dst, ~chunks[i], .{ .lsl = hw_vals[i] }));
                        first = false;
                    } else {
                        try list.append(gpa, .movk(dst, chunks[i], .{ .lsl = hw_vals[i] }));
                    }
                }
            }
            if (first) {
                try list.append(gpa, .movn(dst, 0, .{ .lsl = .@"0" }));
            }
        } else {
            var first = true;
            for (0..num_chunks) |i| {
                if (chunks[i] != 0) {
                    if (first) {
                        try list.append(gpa, .movz(dst, chunks[i], .{ .lsl = hw_vals[i] }));
                        first = false;
                    } else {
                        try list.append(gpa, .movk(dst, chunks[i], .{ .lsl = hw_vals[i] }));
                    }
                }
            }
            if (first) {
                try list.append(gpa, .movz(dst, 0, .{ .lsl = .@"0" }));
            }
        }
    }

    fn emitSpAdjust(list: *std.ArrayListUnmanaged(Instruction), gpa: Allocator, is_sub: bool, amount: u32) Allocator.Error!void {
        if (amount == 0) return;
        if (amount <= 4095) {
            const imm12: u12 = @intCast(amount);
            try list.append(gpa, if (is_sub)
                .sub(.sp, .sp, .{ .immediate = imm12 })
            else
                .add(.sp, .sp, .{ .immediate = imm12 }));
            return;
        }
        // Handle up to 16 MiB via shifted 12-bit + low 12-bit or scratch register `x17`.
        try emitMovImmTo(list, gpa, scratchX(), amount);
        try list.append(gpa, if (is_sub)
            .sub(.sp, .sp, .{ .extended_register = .{ .register = scratchX(), .extend = .{ .uxtx = 0 } } })
        else
            .add(.sp, .sp, .{ .extended_register = .{ .register = scratchX(), .extend = .{ .uxtx = 0 } } }));
    }

    fn emitAddSpOffsetTo(list: *std.ArrayListUnmanaged(Instruction), gpa: Allocator, dst: Register, offset: u32) Allocator.Error!void {
        if (offset <= 4095) {
            try list.append(gpa, .add(dst, .sp, .{ .immediate = @intCast(offset) }));
            return;
        }
        // `dst` might be `x17` itself, or another GP reg; materialize into `x17` then add to `sp`.
        try emitMovImmTo(list, gpa, scratchX(), offset);
        try list.append(gpa, .add(dst, .sp, .{ .extended_register = .{ .register = scratchX(), .extend = .{ .uxtx = 0 } } }));
    }

    fn emitAddFpOffsetTo(list: *std.ArrayListUnmanaged(Instruction), gpa: Allocator, dst: Register, offset: u32) Allocator.Error!void {
        if (offset <= 4095) {
            try list.append(gpa, .add(dst, .fp, .{ .immediate = @intCast(offset) }));
            return;
        }
        try emitMovImmTo(list, gpa, scratchX(), offset);
        try list.append(gpa, .add(dst, .fp, .{ .register = scratchX() }));
    }

    /// Encodes the 64-bit AArch64 logical immediate bitmask `~(@as(u64, alignment) - 1)`
    /// for any power-of-two `alignment` in `2..2^63` (used to align `sp` down).
    pub fn alignDownBitmask(alignment: u32) Instruction.DataProcessingImmediate.Bitmask {
        assert(alignment >= 2 and std.math.isPowerOfTwo(alignment));
        const k: u6 = @intCast(@ctz(alignment));
        return .{
            .N = .doubleword,
            .imms = 63 - k,
            .immr = @intCast(64 - @as(u7, k)),
        };
    }

    fn emitSavePair(list: *std.ArrayListUnmanaged(Instruction), gpa: Allocator, r1: Register, r2: Register, sp_off: u32) Allocator.Error!void {
        if (sp_off <= 504 and (sp_off % 8 == 0)) {
            try list.append(gpa, .stp(r1, r2, .{ .signed_offset = .{ .base = .sp, .offset = @intCast(sp_off) } }));
        } else {
            try emitAddSpOffsetTo(list, gpa, scratchX(), sp_off);
            try list.append(gpa, .stp(r1, r2, .{ .base = scratchX() }));
        }
    }

    fn emitLoadPair(list: *std.ArrayListUnmanaged(Instruction), gpa: Allocator, r1: Register, r2: Register, sp_off: u32) Allocator.Error!void {
        if (sp_off <= 504 and (sp_off % 8 == 0)) {
            try list.append(gpa, .ldp(r1, r2, .{ .signed_offset = .{ .base = .sp, .offset = @intCast(sp_off) } }));
        } else {
            try emitAddSpOffsetTo(list, gpa, scratchX(), sp_off);
            try list.append(gpa, .ldp(r1, r2, .{ .base = scratchX() }));
        }
    }

    fn emitSaveSingle8(list: *std.ArrayListUnmanaged(Instruction), gpa: Allocator, r: Register, sp_off: u32) Allocator.Error!void {
        if (sp_off <= 32760 and (sp_off % 8 == 0)) {
            try list.append(gpa, .str(r, .{ .unsigned_offset = .{ .base = .sp, .offset = @intCast(sp_off) } }));
        } else {
            try emitAddSpOffsetTo(list, gpa, scratchX(), sp_off);
            try list.append(gpa, .str(r, .{ .base = scratchX() }));
        }
    }

    fn emitLoadSingle8(list: *std.ArrayListUnmanaged(Instruction), gpa: Allocator, r: Register, sp_off: u32) Allocator.Error!void {
        if (sp_off <= 32760 and (sp_off % 8 == 0)) {
            try list.append(gpa, .ldr(r, .{ .unsigned_offset = .{ .base = .sp, .offset = @intCast(sp_off) } }));
        } else {
            try emitAddSpOffsetTo(list, gpa, scratchX(), sp_off);
            try list.append(gpa, .ldr(r, .{ .base = scratchX() }));
        }
    }

    // ------------------------------------------------------------------------
    // Prologue & Epilogue
    // ------------------------------------------------------------------------

    fn collectMaskRegs(mask: u64, buf: *[16]PhysReg) []PhysReg {
        var count: usize = 0;
        var m = mask;
        while (m != 0) {
            const bit: u6 = @intCast(@ctz(m));
            buf[count] = PhysReg.fromIndex(bit);
            count += 1;
            m &= m - 1;
        }
        return buf[0..count];
    }

    fn emitPrologue(self: *Emitter) Allocator.Error!void {
        if (!self.layout.has_frame) return;
        const gpa = self.gpa;

        if (self.layout.isRealigned()) {
            // 1. Save frame record `{x29, x30}` at `[entry_sp - 16]` and anchor `x29` there
            //    so unwinders and `arg_addr` (`[x29 + 16 + off]`) stay invariant across
            //    dynamic `sp` realignment.
            try self.emitPro(.stp(.fp, .lr, .{ .pre_index = .{ .base = .sp, .index = -16 } }));
            try self.emitPro(.add(.fp, .sp, .{ .immediate = 0 }));

            // 2. Reserve `total_frame_bytes` and align `sp` down to `stack_align` (always a
            //    power of two >= 32, so `sp` stays 16-byte aligned and never overlaps `{x29, x30}`).
            if (self.layout.total_frame_bytes <= 4095) {
                try self.emitPro(.sub(scratchX(), .sp, .{ .immediate = @intCast(self.layout.total_frame_bytes) }));
            } else {
                try emitMovImmTo(&self.prologue_fwd, gpa, scratchX(), self.layout.total_frame_bytes);
                try self.emitPro(.sub(scratchX(), .sp, .{ .extended_register = .{ .register = scratchX(), .extend = .{ .uxtx = 0 } } }));
            }
            try self.emitPro(.@"and"(.sp, scratchX(), .{ .immediate = alignDownBitmask(self.layout.stack_align) }));
        } else {
            // 1. Allocate 16-byte aligned stack frame.
            try emitSpAdjust(&self.prologue_fwd, gpa, true, self.layout.total_frame_bytes);

            // 2. Save frame record `{x29, x30}` at `[sp + fp_record_offset]` and point `x29` to it.
            try emitSavePair(&self.prologue_fwd, gpa, .fp, .lr, self.layout.fp_record_offset);
            try emitAddSpOffsetTo(&self.prologue_fwd, gpa, .fp, self.layout.fp_record_offset);
        }

        // 3. Save callee-saved GP registers (`x19..x28`) in pairs.
        var gp_buf: [16]PhysReg = undefined;
        const saved_gps = collectMaskRegs(self.alloc.used_callee_saved_gp, &gp_buf);
        var i: usize = 0;
        while (i + 1 < saved_gps.len) : (i += 2) {
            try emitSavePair(&self.prologue_fwd, gpa, gpX(saved_gps[i]), gpX(saved_gps[i + 1]), self.layout.gp_save_offset + @as(u32, @intCast(i)) * 8);
        }
        if (i < saved_gps.len) {
            try emitSaveSingle8(&self.prologue_fwd, gpa, gpX(saved_gps[i]), self.layout.gp_save_offset + @as(u32, @intCast(i)) * 8);
        }

        // 4. Save callee-saved FP registers (`d8..d15`) in pairs.
        var fp_buf: [16]PhysReg = undefined;
        const saved_fps = collectMaskRegs(self.alloc.used_callee_saved_fp, &fp_buf);
        i = 0;
        while (i + 1 < saved_fps.len) : (i += 2) {
            try emitSavePair(&self.prologue_fwd, gpa, fpD(saved_fps[i]), fpD(saved_fps[i + 1]), self.layout.fp_save_offset + @as(u32, @intCast(i)) * 8);
        }
        if (i < saved_fps.len) {
            try emitSaveSingle8(&self.prologue_fwd, gpa, fpD(saved_fps[i]), self.layout.fp_save_offset + @as(u32, @intCast(i)) * 8);
        }
    }

    fn emitEpilogue(self: *Emitter) Allocator.Error!void {
        const gpa = self.gpa;
        if (self.layout.has_frame) {
            // 1. Restore callee-saved FP registers (`d8..d15`).
            var fp_buf: [16]PhysReg = undefined;
            const saved_fps = collectMaskRegs(self.alloc.used_callee_saved_fp, &fp_buf);
            var i: usize = 0;
            while (i + 1 < saved_fps.len) : (i += 2) {
                try emitLoadPair(&self.epilogue_fwd, gpa, fpD(saved_fps[i]), fpD(saved_fps[i + 1]), self.layout.fp_save_offset + @as(u32, @intCast(i)) * 8);
            }
            if (i < saved_fps.len) {
                try emitLoadSingle8(&self.epilogue_fwd, gpa, fpD(saved_fps[i]), self.layout.fp_save_offset + @as(u32, @intCast(i)) * 8);
            }

            // 2. Restore callee-saved GP registers (`x19..x28`).
            var gp_buf: [16]PhysReg = undefined;
            const saved_gps = collectMaskRegs(self.alloc.used_callee_saved_gp, &gp_buf);
            i = 0;
            while (i + 1 < saved_gps.len) : (i += 2) {
                try emitLoadPair(&self.epilogue_fwd, gpa, gpX(saved_gps[i]), gpX(saved_gps[i + 1]), self.layout.gp_save_offset + @as(u32, @intCast(i)) * 8);
            }
            if (i < saved_gps.len) {
                try emitLoadSingle8(&self.epilogue_fwd, gpa, gpX(saved_gps[i]), self.layout.gp_save_offset + @as(u32, @intCast(i)) * 8);
            }

            // 3. Restore frame record `{x29, x30}` and deallocate frame.
            if (self.layout.isRealigned()) {
                try self.emitEpi(.add(.sp, .fp, .{ .immediate = 0 }));
                try self.emitEpi(.ldp(.fp, .lr, .{ .post_index = .{ .base = .sp, .index = 16 } }));
            } else {
                try emitLoadPair(&self.epilogue_fwd, gpa, .fp, .lr, self.layout.fp_record_offset);
                try emitSpAdjust(&self.epilogue_fwd, gpa, false, self.layout.total_frame_bytes);
            }
        }
        try self.emitEpi(.ret(.lr));
    }

    // ------------------------------------------------------------------------
    // Body & Edit emission
    // ------------------------------------------------------------------------

    fn emitBody(self: *Emitter) EmitError!void {
        const vf = &self.isel.vfunc;
        const num_blocks = vf.blocks.items.len;
        self.block_starts = try self.gpa.alloc(u32, num_blocks);
        @memset(self.block_starts, 0);

        // Precompute `.at_target_entry` edge edits for multi-succ blocks and 1-succ
        // blocks whose terminator has `.use` operands (split into a trampoline).
        const target_entry_edits = try self.gpa.alloc([]const regalloc.Edit, num_blocks);
        defer self.gpa.free(target_entry_edits);
        @memset(target_entry_edits, &.{});
        for (self.alloc.rpo_blocks) |bid| {
            const blk = vf.blockConst(bid);
            if (regalloc.AllocResult.edgePlacement(vf, bid) == .at_target_entry) {
                for (blk.succs.items, 0..) |edge, si| {
                    const eds = self.alloc.edgeEdits(bid, si);
                    if (eds.len > 0) {
                        assert(target_entry_edits[edge.target.index()].len == 0);
                        target_entry_edits[edge.target.index()] = eds;
                    }
                }
            }
        }

        const order = self.alloc.rpo_blocks;

        // Bypass empty no-op trampolines (0 insts, 0 params, 0 target-entry edits, 0 edge edits).
        // `mach.splitCriticalEdges` inserts trampolines on critical edges before regalloc; once
        // coalescing eliminates all edge copies, leaving empty trampolines alive forces double-branch
        // loop latches (`b.hs exit_tramp; b hdr`) instead of a single conditional backedge (`b.lo hdr`).
        self.bypass_target = try self.gpa.alloc(MBlockId, num_blocks);
        @memset(self.bypass_target, .none);
        const skip_block = try self.gpa.alloc(bool, num_blocks);
        defer self.gpa.free(skip_block);
        @memset(skip_block, false);

        if (order.len > 0) {
            const entry_bid = order[0];
            for (order) |bid| {
                if (bid == entry_bid) continue;
                const bi = bid.index();
                const blk = vf.blockConst(bid);
                if (!blk.is_trampoline) continue;
                if (blk.insts.items.len != 0 or blk.params.items.len != 0 or blk.succs.items.len != 1) continue;
                if (target_entry_edits[bi].len != 0 or self.alloc.edgeEdits(bid, 0).len != 0) continue;
                // Chase chains while guarding against degenerate self-cycles.
                var tgt = blk.succs.items[0].target;
                var steps: usize = 0;
                while (self.bypass_target[tgt.index()] != .none and steps < num_blocks) : (steps += 1) {
                    tgt = self.bypass_target[tgt.index()];
                }
                if (tgt == bid) continue;
                self.bypass_target[bi] = tgt;
                skip_block[bi] = true;
            }
            // Flatten multi-hop chains so `resolveTarget` is O(1).
            for (self.bypass_target, 0..) |*slot, bi| {
                if (slot.* == .none) continue;
                var tgt = slot.*;
                var steps: usize = 0;
                while (self.bypass_target[tgt.index()] != .none and steps < num_blocks) : (steps += 1) {
                    tgt = self.bypass_target[tgt.index()];
                }
                if (tgt.index() != bi) slot.* = tgt;
            }
        }

        // Compact emission order excluding skipped empty trampolines so `next_mb` and
        // `is_last_block` reflect exact physical fallthrough layout.
        const emit_order = try self.gpa.alloc(MBlockId, order.len);
        defer self.gpa.free(emit_order);
        var emit_len: usize = 0;
        for (order) |mb| {
            if (!skip_block[mb.index()]) {
                emit_order[emit_len] = mb;
                emit_len += 1;
            }
        }

        for (emit_order[0..emit_len], 0..) |mb, oi| {
            self.block_starts[mb.index()] = @intCast(self.body_fwd.items.len);
            // Never coalesce `LDP`/`STP` across basic block boundaries.
            self.last_pairable = null;
            const next_mb: ?MBlockId = if (oi + 1 < emit_len) emit_order[oi + 1] else null;
            const mblk = vf.blockConst(mb);

            // Emit incoming edge edits placed at target entry.
            for (target_entry_edits[mb.index()]) |ed| {
                try self.emitEdit(ed);
            }

            for (mblk.insts.items) |vid| {
                if (self.alloc.isInstRematSkipped(vf, vid)) continue;
                const inst = vf.insts.items[vid.index()];
                if (inst.flags.is_terminator and mblk.succs.items.len == 1 and
                    regalloc.AllocResult.edgePlacement(vf, mb) == .before_terminator)
                {
                    for (self.alloc.edgeEdits(mb, 0)) |ed| {
                        try self.emitEdit(ed);
                    }
                }
                for (self.alloc.beforeInstEdits(vid)) |ed| {
                    try self.emitEdit(ed);
                }
                try self.emitVInst(mb, vid, next_mb, oi + 1 == emit_len);
                for (self.alloc.afterInstEdits(vid)) |ed| {
                    try self.emitEdit(ed);
                }
            }

            if (mblk.is_trampoline) {
                assert(mblk.succs.items.len == 1);
                for (self.alloc.edgeEdits(mb, 0)) |ed| {
                    try self.emitEdit(ed);
                }
                const target_mb = self.resolveTarget(mblk.succs.items[0].target);
                if (next_mb == null or next_mb.? != target_mb) {
                    try self.emitBranch(.b, .al, .xzr, .{ .block = target_mb });
                }
            }
        }
    }

    pub fn emitEdit(self: *Emitter, op: regalloc.Edit) EmitError!void {
        switch (op) {
            .move_reg => |m| {
                if (m.dst == m.src) return;
                switch (m.class) {
                    .gp => try self.emit(.orr(gpX(m.dst), .xzr, .{ .register = gpX(m.src) })),
                    .fp => if (m.byte_size == 16)
                        try self.emitVMov(m.dst, m.src)
                    else
                        try self.emit(.fmov(fpForBytes(m.dst, m.byte_size), .{ .register = fpForBytes(m.src, m.byte_size) })),
                }
            },
            .load_spill => |ls| {
                const sp_off = self.layout.spill_offsets[ls.slot.index()];
                try self.emitSpLoad(ls.class, ls.dst, ls.byte_size, sp_off);
            },
            .store_spill => |ss| {
                const sp_off = self.layout.spill_offsets[ss.slot.index()];
                try self.emitSpStore(ss.class, ss.src, ss.byte_size, sp_off);
            },
            .remat => |rm| {
                try self.emitRemat(rm.inst, rm.dst);
            },
        }
    }

    pub fn emitSpLoad(self: *Emitter, class: RegClass, dst: PhysReg, byte_size: u8, sp_off: u32) Allocator.Error!void {
        switch (class) {
            .gp => {
                const r = gpForBytes(dst, byte_size);
                switch (byte_size) {
                    1 => if (sp_off <= 4095) {
                        try self.emit(.ldrb(gpW(dst), .{ .unsigned_offset = .{ .base = .sp, .offset = @intCast(sp_off) } }));
                    } else {
                        try emitAddSpOffsetTo(&self.body_fwd, self.gpa, scratchX(), sp_off);
                        try self.emit(.ldrb(gpW(dst), .{ .base = scratchX() }));
                    },
                    2 => if (sp_off <= 8190 and (sp_off % 2 == 0)) {
                        try self.emit(.ldrh(gpW(dst), .{ .unsigned_offset = .{ .base = .sp, .offset = @intCast(sp_off) } }));
                    } else {
                        try emitAddSpOffsetTo(&self.body_fwd, self.gpa, scratchX(), sp_off);
                        try self.emit(.ldrh(gpW(dst), .{ .base = scratchX() }));
                    },
                    4 => if (sp_off <= 16380 and (sp_off % 4 == 0)) {
                        try self.emitPairableMem(true, false, 4, .sp, r, @intCast(sp_off), .ldr(r, .{ .unsigned_offset = .{ .base = .sp, .offset = @intCast(sp_off) } }));
                    } else {
                        try emitAddSpOffsetTo(&self.body_fwd, self.gpa, scratchX(), sp_off);
                        try self.emit(.ldr(r, .{ .base = scratchX() }));
                    },
                    8 => if (sp_off <= 32760 and (sp_off % 8 == 0)) {
                        try self.emitPairableMem(true, false, 8, .sp, r, @intCast(sp_off), .ldr(r, .{ .unsigned_offset = .{ .base = .sp, .offset = @intCast(sp_off) } }));
                    } else {
                        try emitAddSpOffsetTo(&self.body_fwd, self.gpa, scratchX(), sp_off);
                        try self.emit(.ldr(r, .{ .base = scratchX() }));
                    },
                    else => unreachable,
                }
            },
            .fp => {
                const r = fpForBytes(dst, byte_size);
                const max_off: u32 = switch (byte_size) {
                    4 => 16380,
                    8 => 32760,
                    16 => 65520,
                    else => unreachable,
                };
                const al: u32 = byte_size;
                if (sp_off <= max_off and (sp_off % al == 0)) {
                    try self.emitPairableMem(true, true, byte_size, .sp, r, @intCast(sp_off), .ldr(r, .{ .unsigned_offset = .{ .base = .sp, .offset = @intCast(sp_off) } }));
                } else {
                    try emitAddSpOffsetTo(&self.body_fwd, self.gpa, scratchX(), sp_off);
                    try self.emit(.ldr(r, .{ .base = scratchX() }));
                }
            },
        }
    }

    pub fn emitSpStore(self: *Emitter, class: RegClass, src: PhysReg, byte_size: u8, sp_off: u32) Allocator.Error!void {
        switch (class) {
            .gp => {
                const r = gpForBytes(src, byte_size);
                switch (byte_size) {
                    1 => if (sp_off <= 4095) {
                        try self.emit(.strb(gpW(src), .{ .unsigned_offset = .{ .base = .sp, .offset = @intCast(sp_off) } }));
                    } else {
                        try emitAddSpOffsetTo(&self.body_fwd, self.gpa, scratchX(), sp_off);
                        try self.emit(.strb(gpW(src), .{ .base = scratchX() }));
                    },
                    2 => if (sp_off <= 8190 and (sp_off % 2 == 0)) {
                        try self.emit(.strh(gpW(src), .{ .unsigned_offset = .{ .base = .sp, .offset = @intCast(sp_off) } }));
                    } else {
                        try emitAddSpOffsetTo(&self.body_fwd, self.gpa, scratchX(), sp_off);
                        try self.emit(.strh(gpW(src), .{ .base = scratchX() }));
                    },
                    4 => if (sp_off <= 16380 and (sp_off % 4 == 0)) {
                        try self.emitPairableMem(false, false, 4, .sp, r, @intCast(sp_off), .str(r, .{ .unsigned_offset = .{ .base = .sp, .offset = @intCast(sp_off) } }));
                    } else {
                        try emitAddSpOffsetTo(&self.body_fwd, self.gpa, scratchX(), sp_off);
                        try self.emit(.str(r, .{ .base = scratchX() }));
                    },
                    8 => if (sp_off <= 32760 and (sp_off % 8 == 0)) {
                        try self.emitPairableMem(false, false, 8, .sp, r, @intCast(sp_off), .str(r, .{ .unsigned_offset = .{ .base = .sp, .offset = @intCast(sp_off) } }));
                    } else {
                        try emitAddSpOffsetTo(&self.body_fwd, self.gpa, scratchX(), sp_off);
                        try self.emit(.str(r, .{ .base = scratchX() }));
                    },
                    else => unreachable,
                }
            },
            .fp => {
                const r = fpForBytes(src, byte_size);
                const max_off: u32 = switch (byte_size) {
                    4 => 16380,
                    8 => 32760,
                    16 => 65520,
                    else => unreachable,
                };
                const al: u32 = byte_size;
                if (sp_off <= max_off and (sp_off % al == 0)) {
                    try self.emitPairableMem(false, true, byte_size, .sp, r, @intCast(sp_off), .str(r, .{ .unsigned_offset = .{ .base = .sp, .offset = @intCast(sp_off) } }));
                } else {
                    try emitAddSpOffsetTo(&self.body_fwd, self.gpa, scratchX(), sp_off);
                    try self.emit(.str(r, .{ .base = scratchX() }));
                }
            },
        }
    }

    pub fn emitRemat(self: *Emitter, vid: mach.VInstId, dst: PhysReg) EmitError!void {
        const vi = self.isel.vfunc.insts.items[vid.index()];
        const op: A64Op = @fromBackingInt(vi.arch_op);
        switch (op) {
            .mov_imm => {
                const val = self.isel.imms.items[vi.payload];
                try emitMovImmTo(&self.body_fwd, self.gpa, gpX(dst), val);
            },
            .fconst_f32 => {
                const bits = self.isel.f32_consts.items[vi.payload];
                try self.emitFConst32(dst, bits);
            },
            .fconst_f64 => {
                const bits = self.isel.f64_consts.items[vi.payload];
                try self.emitFConst64(dst, bits);
            },
            .stack_addr => {
                const sa = self.isel.slot_addrs.items[vi.payload];
                const off = std.math.add(u32, self.layout.slot_offsets[sa.slot.index()], sa.off) catch return error.Unsupported;
                try emitAddSpOffsetTo(&self.body_fwd, self.gpa, gpX(dst), off);
            },
            .arg_addr => {
                if (self.layout.isRealigned()) {
                    const off = try self.layout.incomingArgFpOffset(vi.payload);
                    try emitAddFpOffsetTo(&self.body_fwd, self.gpa, gpX(dst), off);
                } else {
                    const off = try self.layout.incomingArgOffset(vi.payload);
                    try emitAddSpOffsetTo(&self.body_fwd, self.gpa, gpX(dst), off);
                }
            },
            .call_arg_addr => {
                try emitAddSpOffsetTo(&self.body_fwd, self.gpa, gpX(dst), vi.payload);
            },
            .ret_addr => {
                if (self.layout.has_frame) {
                    try self.emit(.ldr(gpX(dst), .{ .unsigned_offset = .{ .base = .fp, .offset = 8 } }));
                } else {
                    try self.emit(.orr(gpX(dst), .xzr, .{ .register = .lr }));
                }
            },
            .sym_addr => {
                try self.emitSymAddr(dst, self.isel.syms.items[vi.payload]);
            },
            .vzero => {
                try self.emit(.movi(fpV16B(dst), 0, .{ .lsl = 0 }));
            },
            else => return error.Unsupported,
        }
    }

    fn emitFConst32(self: *Emitter, dst: PhysReg, bits: u32) Allocator.Error!void {
        if (bits == 0) {
            try self.emit(.fmov(fpS(dst), .{ .register = .wzr }));
            return;
        }
        if (a64_isel.encodeFmovImm8(bits, false)) |imm8| {
            try self.emitFmovImm8(fpS(dst), imm8);
            return;
        }
        try emitMovImmTo(&self.body_fwd, self.gpa, scratchW(), bits);
        try self.emit(.fmov(fpS(dst), .{ .register = scratchW() }));
    }

    fn emitFConst64(self: *Emitter, dst: PhysReg, bits: u64) Allocator.Error!void {
        if (bits == 0) {
            try self.emit(.fmov(fpD(dst), .{ .register = .xzr }));
            return;
        }
        if (a64_isel.encodeFmovImm8(bits, true)) |imm8| {
            try self.emitFmovImm8(fpD(dst), imm8);
            return;
        }
        try emitMovImmTo(&self.body_fwd, self.gpa, scratchX(), bits);
        try self.emit(.fmov(fpD(dst), .{ .register = scratchX() }));
    }

    /// Appends a forward relocation for `sym` targeting the instruction about to be emitted
    /// at `self.body_fwd.items.len`.
    fn recordSymReloc(self: *Emitter, sym: a64_isel.SymPayload) EmitError!void {
        const fwd_idx: u32 = @intCast(self.body_fwd.items.len);
        switch (sym.kind) {
            .nav => try self.nav_relocs_fwd.append(self.gpa, .{
                .fwd_idx = fwd_idx,
                .nav = @fromBackingInt(sym.id),
            }),
            .uav => {
                const uav_entry = self.ssa_func.uavs.items[sym.id];
                try self.uav_relocs_fwd.append(self.gpa, .{
                    .fwd_idx = fwd_idx,
                    .uav = .{
                        .val = @fromBackingInt(uav_entry.val),
                        .orig_ty = @fromBackingInt(uav_entry.orig_ty),
                    },
                });
            },
            .lazy_sym => {
                const entry = self.ssa_func.lazy_syms.items[sym.id];
                try self.lazy_relocs_fwd.append(self.gpa, .{
                    .fwd_idx = fwd_idx,
                    .symbol = .{
                        .kind = if (entry.kind == 0) .code else .const_data,
                        .ty = @fromBackingInt(entry.ty),
                    },
                });
            },
            else => return error.Unsupported,
        }
    }

    fn emitSymAddr(self: *Emitter, dst: PhysReg, sym: a64_isel.SymPayload) EmitError!void {
        const xd = gpX(dst);
        switch (sym.kind) {
            .nav => {
                const nav: InternPool.Nav.Index = @fromBackingInt(sym.id);
                try self.nav_relocs_fwd.append(self.gpa, .{
                    .fwd_idx = @intCast(self.body_fwd.items.len),
                    .nav = nav,
                });
                try self.emit(.adrp(xd, 0));
                try self.nav_relocs_fwd.append(self.gpa, .{
                    .fwd_idx = @intCast(self.body_fwd.items.len),
                    .nav = nav,
                });
                if (sym.is_extern) {
                    try self.emit(.ldr(xd, .{ .unsigned_offset = .{ .base = xd, .offset = 0 } }));
                } else {
                    try self.emit(.add(xd, xd, .{ .immediate = 0 }));
                }
            },
            .uav => {
                const uav_entry = self.ssa_func.uavs.items[sym.id];
                const uav: InternPool.Key.Ptr.BaseAddr.Uav = .{
                    .val = @fromBackingInt(uav_entry.val),
                    .orig_ty = @fromBackingInt(uav_entry.orig_ty),
                };
                try self.uav_relocs_fwd.append(self.gpa, .{
                    .fwd_idx = @intCast(self.body_fwd.items.len),
                    .uav = uav,
                });
                try self.emit(.adrp(xd, 0));
                try self.uav_relocs_fwd.append(self.gpa, .{
                    .fwd_idx = @intCast(self.body_fwd.items.len),
                    .uav = uav,
                });
                try self.emit(.add(xd, xd, .{ .immediate = 0 }));
            },
            .lazy_sym => {
                const entry = self.ssa_func.lazy_syms.items[sym.id];
                const symbol: link.File.LazySymbol = .{
                    .kind = if (entry.kind == 0) .code else .const_data,
                    .ty = @fromBackingInt(entry.ty),
                };
                try self.lazy_relocs_fwd.append(self.gpa, .{
                    .fwd_idx = @intCast(self.body_fwd.items.len),
                    .symbol = symbol,
                });
                try self.emit(.adrp(xd, 0));
                try self.lazy_relocs_fwd.append(self.gpa, .{
                    .fwd_idx = @intCast(self.body_fwd.items.len),
                    .symbol = symbol,
                });
                try self.emit(.add(xd, xd, .{ .immediate = 0 }));
            },
            else => return error.Unsupported,
        }
    }

    // ------------------------------------------------------------------------
    // Sub-word normalization helpers
    // ------------------------------------------------------------------------

    /// Normalizes a sub-32-bit GP register into `dst` (zero-extended if `!signed`, sign-extended if `signed`).
    fn emitNormSubword(self: *Emitter, dst_w: Register, src_w: Register, ty: ScalarType, signed: bool) Allocator.Error!void {
        switch (ty) {
            .i1 => {
                if (signed) {
                    try self.emit(.sbfm(dst_w, src_w, .{ .immr = 0, .imms = 0, .N = .word }));
                } else {
                    try self.emit(.ubfm(dst_w, src_w, .{ .immr = 0, .imms = 0, .N = .word }));
                }
            },
            .i8 => {
                if (signed) {
                    try self.emit(.sbfm(dst_w, src_w, .{ .immr = 0, .imms = 7, .N = .word }));
                } else {
                    try self.emit(.ubfm(dst_w, src_w, .{ .immr = 0, .imms = 7, .N = .word }));
                }
            },
            .i16 => {
                if (signed) {
                    try self.emit(.sbfm(dst_w, src_w, .{ .immr = 0, .imms = 15, .N = .word }));
                } else {
                    try self.emit(.ubfm(dst_w, src_w, .{ .immr = 0, .imms = 15, .N = .word }));
                }
            },
            else => {
                if (dst_w.alias != src_w.alias) {
                    try self.emit(.orr(dst_w, .wzr, .{ .register = src_w }));
                }
            },
        }
    }

    fn isSubword(ty: ScalarType) bool {
        return ty == .i1 or ty == .i8 or ty == .i16;
    }

    fn isSignedCond(cond: ICmpCond) bool {
        return switch (cond) {
            .slt, .sle, .sgt, .sge => true,
            else => false,
        };
    }

    fn icmpToCond(cond: ICmpCond) ConditionCode {
        return switch (cond) {
            .eq => .eq,
            .ne => .ne,
            .slt => .lt,
            .sle => .le,
            .sgt => .gt,
            .sge => .ge,
            .ult => .lo,
            .ule => .ls,
            .ugt => .hi,
            .uge => .hs,
        };
    }

    fn emitCmpRegsExt(
        self: *Emitter,
        lhs: PhysReg,
        rhs: PhysReg,
        ty: ScalarType,
        signed: bool,
        shift_op: a64_isel.ShiftOp,
        shift_amt: u6,
        is_tst: bool,
    ) Allocator.Error!void {
        if (is_tst) {
            const is_64 = (ty == .i64 or ty == .ptr);
            const zr: Register = if (is_64) .xzr else .wzr;
            const rn = if (is_64) gpX(lhs) else gpW(lhs);
            const rm = if (is_64) gpX(rhs) else gpW(rhs);
            if (shift_amt != 0) {
                try self.emit(.ands(zr, rn, .{ .shifted_register_explicit = .{
                    .register = rm,
                    .shift = toEncShift(shift_op),
                    .amount = shift_amt,
                } }));
            } else {
                try self.emit(.ands(zr, rn, .{ .register = rm }));
            }
            return;
        }
        if (ty == .i64 or ty == .ptr) {
            if (shift_amt != 0) {
                try self.emit(.subs(.xzr, gpX(lhs), .{ .shifted_register_explicit = .{
                    .register = gpX(rhs),
                    .shift = toEncShift(shift_op),
                    .amount = shift_amt,
                } }));
            } else {
                try self.emit(.subs(.xzr, gpX(lhs), .{ .register = gpX(rhs) }));
            }
        } else if (isSubword(ty)) {
            // Normalize `rhs` into non-allocatable `w17` FIRST so if `rhs == x16`
            // (`raScratch`), we capture it before overwriting `w16` with `lhs`.
            try self.emitNormSubword(scratchW(), gpW(rhs), ty, signed);
            try self.emitNormSubword(raScratchW(), gpW(lhs), ty, signed);
            try self.emit(.subs(.wzr, raScratchW(), .{ .register = scratchW() }));
        } else {
            if (shift_amt != 0) {
                try self.emit(.subs(.wzr, gpW(lhs), .{ .shifted_register_explicit = .{
                    .register = gpW(rhs),
                    .shift = toEncShift(shift_op),
                    .amount = shift_amt,
                } }));
            } else {
                try self.emit(.subs(.wzr, gpW(lhs), .{ .register = gpW(rhs) }));
            }
        }
    }

    fn emitCmpImmExt(
        self: *Emitter,
        lhs: PhysReg,
        imm: u12,
        shift12: bool,
        is_cmn: bool,
        is_tst: bool,
        bitmask: u13,
        ty: ScalarType,
        signed: bool,
    ) Allocator.Error!void {
        if (is_tst) {
            const is_64 = (ty == .i64 or ty == .ptr);
            const zr: Register = if (is_64) .xzr else .wzr;
            const rn = if (is_64) gpX(lhs) else gpW(lhs);
            try self.emit(.ands(zr, rn, .{ .immediate = toEncBitmask(a64_isel.BitmaskImm.unpack(bitmask)) }));
            return;
        }
        const sh: Instruction.DataProcessingImmediate.AddSubtractImmediate.Shift = if (shift12) .@"12" else .@"0";
        if (ty == .i64 or ty == .ptr) {
            if (is_cmn) {
                try self.emit(.adds(.xzr, gpX(lhs), .{ .shifted_immediate = .{ .immediate = imm, .lsl = sh } }));
            } else {
                try self.emit(.subs(.xzr, gpX(lhs), .{ .shifted_immediate = .{ .immediate = imm, .lsl = sh } }));
            }
        } else if (isSubword(ty)) {
            try self.emitNormSubword(raScratchW(), gpW(lhs), ty, signed);
            if (signed) {
                // Sign-extend `imm` at the sub-word width too (e.g. `i8` 0xff = -1)!
                try emitMovImmTo(&self.body_fwd, self.gpa, scratchW(), imm);
                try self.emitNormSubword(scratchW(), scratchW(), ty, true);
                try self.emit(.subs(.wzr, raScratchW(), .{ .register = scratchW() }));
            } else {
                try self.emit(.subs(.wzr, raScratchW(), .{ .immediate = imm }));
            }
        } else {
            if (is_cmn) {
                try self.emit(.adds(.wzr, gpW(lhs), .{ .shifted_immediate = .{ .immediate = imm, .lsl = sh } }));
            } else {
                try self.emit(.subs(.wzr, gpW(lhs), .{ .shifted_immediate = .{ .immediate = imm, .lsl = sh } }));
            }
        }
    }

    /// Emits `CMP` + `CCMP` for a chained `c1 && c2` (`!is_or`) or `c1 || c2` (`is_or`),
    /// leaving NZCV flags set so testing `icmpToCond(cp.cond2)` yields the combined result.
    /// Returns the index into `pregs` immediately after the consumed compare operands.
    fn emitCcmpSeq(self: *Emitter, cp: a64_isel.CcmpPayload, pregs: []const PhysReg, start_idx: usize) Allocator.Error!usize {
        var idx = start_idx;
        const a1 = pregs[idx];
        idx += 1;
        if (cp.c1_is_imm) {
            try self.emitCmpImmExt(a1, cp.c1_imm12, cp.c1_shift12, cp.c1_is_cmn, false, 0, cp.ty1, isSignedCond(cp.cond1));
        } else {
            const b1 = pregs[idx];
            idx += 1;
            try self.emitCmpRegsExt(a1, b1, cp.ty1, isSignedCond(cp.cond1), .lsl, 0, false);
        }

        const a2 = pregs[idx];
        idx += 1;
        const cc1 = icmpToCond(cp.cond1);
        const cc2 = icmpToCond(cp.cond2);
        const ccmp_cond = if (cp.is_or) invertCond(cc1) else cc1;
        const nzcv = nzcvForCond(cc2, cp.is_or);
        const a2_r = gpForType(a2, cp.ty2);
        if (cp.c2_is_imm) {
            try self.emit(.ccmp(a2_r, .{ .immediate = cp.c2_imm5 }, nzcv, ccmp_cond));
        } else {
            const b2 = pregs[idx];
            idx += 1;
            try self.emit(.ccmp(a2_r, .{ .register = gpForType(b2, cp.ty2) }, nzcv, ccmp_cond));
        }
        return idx;
    }

    /// Emits a register-offset load (`LDR* [Xn, Xm/Wm, extend #scale]`) for GP, FP, NEON,
    /// and sign-extending `LDRSB`/`LDRSH`/`LDRSW`.
    fn emitLoadIndexed(self: *Emitter, dst: PhysReg, dst_bs: u8, base: PhysReg, index: PhysReg, mp: a64_isel.MemIdxPayload) Allocator.Error!void {
        const bs = a64_isel.scalarByteSize(mp.ty).?;
        const opt = toEncIdxOption(mp.extend);
        const rn_enc = gpX(base).alias.encode(.{ .sp = true });
        const rm_enc = (if (mp.extend == .lsl) gpX(index) else gpW(index)).alias.encode(.{});

        if (mp.is_fp_half or mp.ty == .f32 or mp.ty == .f64 or mp.ty == .v128) {
            const vs: Register.ScalarSize = if (mp.is_fp_half) .half else switch (bs) {
                4 => .single,
                8 => .double,
                16 => .quad,
                else => unreachable,
            };
            const rt_r = if (mp.is_fp_half) fpH(dst) else fpForBytes(dst, bs);
            try self.emit(.{ .load_store = .{ .register_register_offset = .{ .vector = .{ .ldr = .{
                .Rt = rt_r.alias.encode(.{ .V = true }),
                .Rn = rn_enc,
                .S = mp.scaled,
                .option = opt,
                .Rm = rm_enc,
                .opc1 = .encode(vs),
                .size = .encode(vs),
            } } } } });
            return;
        }

        const rt_enc = gpX(dst).alias.encode(.{});
        if (mp.sign_ext) {
            const dst_sf: Register.GeneralSize = if (dst_bs == 8) .doubleword else .word;
            switch (bs) {
                1 => try self.emit(.{ .load_store = .{ .register_register_offset = .{ .integer = .{ .ldrsb = .{
                    .Rt = rt_enc,
                    .Rn = rn_enc,
                    .S = false,
                    .option = opt,
                    .Rm = rm_enc,
                    .opc0 = ~@backingInt(dst_sf),
                } } } } }),
                2 => try self.emit(.{ .load_store = .{ .register_register_offset = .{ .integer = .{ .ldrsh = .{
                    .Rt = rt_enc,
                    .Rn = rn_enc,
                    .S = mp.scaled,
                    .option = opt,
                    .Rm = rm_enc,
                    .opc0 = ~@backingInt(dst_sf),
                } } } } }),
                4 => try self.emit(.{ .load_store = .{ .register_register_offset = .{ .integer = .{ .ldrsw = .{
                    .Rt = rt_enc,
                    .Rn = rn_enc,
                    .S = mp.scaled,
                    .option = opt,
                    .Rm = rm_enc,
                } } } } }),
                else => unreachable,
            }
            return;
        }

        switch (bs) {
            1 => try self.emit(.{ .load_store = .{ .register_register_offset = .{ .integer = .{ .ldrb = .{
                .Rt = rt_enc,
                .Rn = rn_enc,
                .S = false,
                .option = opt,
                .Rm = rm_enc,
            } } } } }),
            2 => try self.emit(.{ .load_store = .{ .register_register_offset = .{ .integer = .{ .ldrh = .{
                .Rt = rt_enc,
                .Rn = rn_enc,
                .S = mp.scaled,
                .option = opt,
                .Rm = rm_enc,
            } } } } }),
            4, 8 => try self.emit(.{ .load_store = .{ .register_register_offset = .{ .integer = .{ .ldr = .{
                .Rt = rt_enc,
                .Rn = rn_enc,
                .S = mp.scaled,
                .option = opt,
                .Rm = rm_enc,
                .sf = if (bs == 8) .doubleword else .word,
            } } } } }),
            else => unreachable,
        }
    }

    /// Emits a register-offset store (`STR* [Xn, Xm/Wm, extend #scale]`) for GP, FP, and NEON.
    fn emitStoreIndexed(self: *Emitter, base: PhysReg, index: PhysReg, val: PhysReg, mp: a64_isel.MemIdxPayload) Allocator.Error!void {
        const bs = a64_isel.scalarByteSize(mp.ty).?;
        const opt = toEncIdxOption(mp.extend);
        const rn_enc = gpX(base).alias.encode(.{ .sp = true });
        const rm_enc = (if (mp.extend == .lsl) gpX(index) else gpW(index)).alias.encode(.{});

        if (mp.is_fp_half or mp.ty == .f32 or mp.ty == .f64 or mp.ty == .v128) {
            const vs: Register.ScalarSize = if (mp.is_fp_half) .half else switch (bs) {
                4 => .single,
                8 => .double,
                16 => .quad,
                else => unreachable,
            };
            const rt_r = if (mp.is_fp_half) fpH(val) else fpForBytes(val, bs);
            try self.emit(.{ .load_store = .{ .register_register_offset = .{ .vector = .{ .str = .{
                .Rt = rt_r.alias.encode(.{ .V = true }),
                .Rn = rn_enc,
                .S = mp.scaled,
                .option = opt,
                .Rm = rm_enc,
                .opc1 = .encode(vs),
                .size = .encode(vs),
            } } } } });
            return;
        }

        const rt_enc = gpX(val).alias.encode(.{});
        switch (bs) {
            1 => try self.emit(.{ .load_store = .{ .register_register_offset = .{ .integer = .{ .strb = .{
                .Rt = rt_enc,
                .Rn = rn_enc,
                .S = false,
                .option = opt,
                .Rm = rm_enc,
            } } } } }),
            2 => try self.emit(.{ .load_store = .{ .register_register_offset = .{ .integer = .{ .strh = .{
                .Rt = rt_enc,
                .Rn = rn_enc,
                .S = mp.scaled,
                .option = opt,
                .Rm = rm_enc,
            } } } } }),
            4, 8 => try self.emit(.{ .load_store = .{ .register_register_offset = .{ .integer = .{ .str = .{
                .Rt = rt_enc,
                .Rn = rn_enc,
                .S = mp.scaled,
                .option = opt,
                .Rm = rm_enc,
                .sf = if (bs == 8) .doubleword else .word,
            } } } } }),
            else => unreachable,
        }
    }

    fn emitMemAddr(self: *Emitter, base: PhysReg, off: i32, byte_size: u8) Allocator.Error!struct { reg: Register, kind: enum { unsigned, unscaled, zero }, u_off: u16, s_off: i9 } {
        const max_u: i64 = switch (byte_size) {
            1 => 4095,
            2 => 8190,
            4 => 16380,
            8 => 32760,
            16 => 65520,
            else => unreachable,
        };
        const al: i64 = byte_size;
        if (off >= 0 and off <= max_u and (@mod(off, @as(i32, @intCast(al))) == 0)) {
            return .{ .reg = gpX(base), .kind = .unsigned, .u_off = @intCast(off), .s_off = 0 };
        }
        if (off >= -256 and off <= 255) {
            return .{ .reg = gpX(base), .kind = .unscaled, .u_off = 0, .s_off = @intCast(off) };
        }
        // Materialize `base + off` into `x17`.
        if (off > 0 and off <= 4095) {
            try self.emit(.add(scratchX(), gpX(base), .{ .immediate = @intCast(off) }));
        } else if (off < 0 and -@as(i64, off) <= 4095) {
            try self.emit(.sub(scratchX(), gpX(base), .{ .immediate = @intCast(-@as(i64, off)) }));
        } else {
            const off_u64: u64 = @bitCast(@as(i64, off));
            try emitMovImmTo(&self.body_fwd, self.gpa, scratchX(), off_u64);
            try self.emit(.add(scratchX(), gpX(base), .{ .register = scratchX() }));
        }
        return .{ .reg = scratchX(), .kind = .zero, .u_off = 0, .s_off = 0 };
    }

    /// Returns a base register holding `base + off` for ARMv8-A acquire/release
    /// instructions (`ldar`/`stlr`) that encode no immediate offset.
    fn emitAtomicBaseReg(self: *Emitter, base: PhysReg, off: i32) Allocator.Error!Register {
        if (off == 0) return gpX(base);
        if (off > 0 and off <= 4095) {
            try self.emit(.add(scratchX(), gpX(base), .{ .immediate = @intCast(off) }));
        } else if (off < 0 and -@as(i64, off) <= 4095) {
            try self.emit(.sub(scratchX(), gpX(base), .{ .immediate = @intCast(-@as(i64, off)) }));
        } else {
            const off_u64: u64 = @bitCast(@as(i64, off));
            try emitMovImmTo(&self.body_fwd, self.gpa, scratchX(), off_u64);
            try self.emit(.add(scratchX(), gpX(base), .{ .register = scratchX() }));
        }
        return scratchX();
    }

    inline fn sizeBitsForBytes(bs: u8) u32 {
        return switch (bs) {
            1 => 0,
            2 => 1,
            4 => 2,
            8 => 3,
            else => unreachable,
        };
    }

    inline fn regEnc(r: Register) u32 {
        return @backingInt(r.alias.encode(.{}));
    }

    /// Emits an acquire/seq_cst atomic load (`LDAR`/`LDAPR`/`LDAPUR`) when `mp.flags.ordering`
    /// requires load ordering. Returns `false` for `.unordered`/`.monotonic` so the caller
    /// falls through to plain `LDR{B,H,W,X}` (which is single-copy atomic on ARMv8-A and
    /// supports full scaled unsigned offsets).
    fn emitAtomicLoad(self: *Emitter, dst: PhysReg, base: PhysReg, bs: u8, mp: a64_isel.MemPayload) Allocator.Error!bool {
        const sz = sizeBitsForBytes(bs);
        const rt = regEnc(gpX(dst));
        switch (mp.flags.ordering) {
            .unordered, .monotonic => return false,
            .acquire => {
                // `FEAT_LRCPC2` (`LDAPUR`) encodes signed 9-bit byte offsets `[-256, 255]`
                // directly, eliminating an `add x17, base, #off` instruction for struct fields.
                if (self.isel.opts.has_rcpc_immo and mp.off >= -256 and mp.off <= 255 and (mp.off != 0 or !self.isel.opts.has_rcpc)) {
                    const imm9_bits: u32 = @as(u9, @bitCast(@as(i9, @intCast(mp.off))));
                    const word: u32 = (sz << 30) | 0x1940_0000 | (imm9_bits << 12) | (regEnc(gpX(base)) << 5) | rt;
                    try self.emit(@bitCast(word));
                    return true;
                }
                const rn = try self.emitAtomicBaseReg(base, mp.off);
                if (self.isel.opts.has_rcpc) {
                    // `FEAT_LRCPC` (`LDAPR{B,H,}`): RCpc load-acquire (no StoreLoad stall against prior `STLR`).
                    const word: u32 = (sz << 30) | 0x38bf_c000 | (regEnc(rn) << 5) | rt;
                    try self.emit(@bitCast(word));
                } else {
                    const word: u32 = (sz << 30) | 0x08df_fc00 | (regEnc(rn) << 5) | rt;
                    try self.emit(@bitCast(word));
                }
                return true;
            },
            .seq_cst, .release, .acq_rel => {
                // Sequential consistency requires RCsc `LDAR{B,H,}`.
                const rn = try self.emitAtomicBaseReg(base, mp.off);
                const word: u32 = (sz << 30) | 0x08df_fc00 | (regEnc(rn) << 5) | rt;
                try self.emit(@bitCast(word));
                return true;
            },
        }
    }

    /// Emits a release/seq_cst atomic store (`STLR`/`STLUR`) when `mp.flags.ordering`
    /// requires store ordering. Returns `false` for `.unordered`/`.monotonic` so the caller
    /// falls through to plain `STR{B,H,W,X}` with full unsigned offset support.
    fn emitAtomicStore(self: *Emitter, base: PhysReg, val: PhysReg, bs: u8, mp: a64_isel.MemPayload) Allocator.Error!bool {
        const sz = sizeBitsForBytes(bs);
        const rt = regEnc(gpX(val));
        switch (mp.flags.ordering) {
            .unordered, .monotonic => return false,
            .release, .seq_cst, .acquire, .acq_rel => {
                // `FEAT_LRCPC2` (`STLUR`) has identical RCsc store-release semantics to `STLR`
                // while folding non-zero offsets in `[-256, 255]` directly into the instruction.
                if (self.isel.opts.has_rcpc_immo and mp.off != 0 and mp.off >= -256 and mp.off <= 255) {
                    const imm9_bits: u32 = @as(u9, @bitCast(@as(i9, @intCast(mp.off))));
                    const word: u32 = (sz << 30) | 0x1900_0000 | (imm9_bits << 12) | (regEnc(gpX(base)) << 5) | rt;
                    try self.emit(@bitCast(word));
                    return true;
                }
                const rn = try self.emitAtomicBaseReg(base, mp.off);
                const word: u32 = (sz << 30) | 0x089f_fc00 | (regEnc(rn) << 5) | rt;
                try self.emit(@bitCast(word));
                return true;
            },
        }
    }

    /// Emits branchless straight-line `memcpy` for constant lengths `1..64` bytes using
    /// overlapping head+tail loads/stores. Uses `q30, q31` when `has_neon` is enabled and
    /// falls back cleanly to GP `x16, x17` `LDP`/`STP` pairs when NEON is disabled.
    fn emitSmallConstMemcpy(self: *Emitter, dst_r: Register, src_r: Register, len: u32) Allocator.Error!void {
        assert(len >= 1 and len <= 64);
        const has_neon = self.isel.opts.has_neon;
        switch (len) {
            1 => {
                try self.emit(.ldrb(raScratchW(), .{ .base = src_r }));
                try self.emit(.strb(raScratchW(), .{ .base = dst_r }));
            },
            2 => {
                try self.emit(.ldrh(raScratchW(), .{ .base = src_r }));
                try self.emit(.strh(raScratchW(), .{ .base = dst_r }));
            },
            3 => {
                try self.emit(.ldrh(raScratchW(), .{ .base = src_r }));
                try self.emit(.ldrb(scratchW(), .{ .unsigned_offset = .{ .base = src_r, .offset = 2 } }));
                try self.emit(.strh(raScratchW(), .{ .base = dst_r }));
                try self.emit(.strb(scratchW(), .{ .unsigned_offset = .{ .base = dst_r, .offset = 2 } }));
            },
            4 => {
                try self.emit(.ldr(raScratchW(), .{ .base = src_r }));
                try self.emit(.str(raScratchW(), .{ .base = dst_r }));
            },
            5...7 => {
                const tail: i9 = @intCast(len - 4);
                try self.emit(.ldr(raScratchW(), .{ .base = src_r }));
                try self.emit(.ldur(scratchW(), src_r, tail));
                try self.emit(.str(raScratchW(), .{ .base = dst_r }));
                try self.emit(.stur(scratchW(), dst_r, tail));
            },
            8 => {
                try self.emit(.ldr(raScratchX(), .{ .base = src_r }));
                try self.emit(.str(raScratchX(), .{ .base = dst_r }));
            },
            9...15 => {
                const tail: i9 = @intCast(len - 8);
                try self.emit(.ldr(raScratchX(), .{ .base = src_r }));
                try self.emit(.ldur(scratchX(), src_r, tail));
                try self.emit(.str(raScratchX(), .{ .base = dst_r }));
                try self.emit(.stur(scratchX(), dst_r, tail));
            },
            16 => {
                if (has_neon) {
                    try self.emit(.ldr(scratchQ(), .{ .base = src_r }));
                    try self.emit(.str(scratchQ(), .{ .base = dst_r }));
                } else {
                    try self.emit(.ldp(raScratchX(), scratchX(), .{ .base = src_r }));
                    try self.emit(.stp(raScratchX(), scratchX(), .{ .base = dst_r }));
                }
            },
            17...31 => {
                if (has_neon) {
                    const tail: i9 = @intCast(len - 16);
                    try self.emit(.ldr(scratchQ(), .{ .base = src_r }));
                    try self.emit(.ldur(raScratchQ(), src_r, tail));
                    try self.emit(.str(scratchQ(), .{ .base = dst_r }));
                    try self.emit(.stur(raScratchQ(), dst_r, tail));
                } else {
                    try self.emit(.ldp(raScratchX(), scratchX(), .{ .base = src_r }));
                    try self.emit(.stp(raScratchX(), scratchX(), .{ .base = dst_r }));
                    if (len == 24) {
                        try self.emit(.ldr(raScratchX(), .{ .unsigned_offset = .{ .base = src_r, .offset = 16 } }));
                        try self.emit(.str(raScratchX(), .{ .unsigned_offset = .{ .base = dst_r, .offset = 16 } }));
                    } else if (len < 24) {
                        const tail: i9 = @intCast(len - 8);
                        try self.emit(.ldur(raScratchX(), src_r, tail));
                        try self.emit(.stur(raScratchX(), dst_r, tail));
                    } else {
                        const tail: i9 = @intCast(len - 16);
                        try self.emit(.ldur(raScratchX(), src_r, tail));
                        try self.emit(.ldur(scratchX(), src_r, tail + 8));
                        try self.emit(.stur(raScratchX(), dst_r, tail));
                        try self.emit(.stur(scratchX(), dst_r, tail + 8));
                    }
                }
            },
            32 => {
                if (has_neon) {
                    try self.emit(.ldp(scratchQ(), raScratchQ(), .{ .base = src_r }));
                    try self.emit(.stp(scratchQ(), raScratchQ(), .{ .base = dst_r }));
                } else {
                    try self.emit(.ldp(raScratchX(), scratchX(), .{ .base = src_r }));
                    try self.emit(.stp(raScratchX(), scratchX(), .{ .base = dst_r }));
                    try self.emit(.ldp(raScratchX(), scratchX(), .{ .signed_offset = .{ .base = src_r, .offset = 16 } }));
                    try self.emit(.stp(raScratchX(), scratchX(), .{ .signed_offset = .{ .base = dst_r, .offset = 16 } }));
                }
            },
            33...64 => {
                if (has_neon) {
                    try self.emit(.ldp(scratchQ(), raScratchQ(), .{ .base = src_r }));
                    try self.emit(.stp(scratchQ(), raScratchQ(), .{ .base = dst_r }));
                    if (len == 48) {
                        try self.emit(.ldr(scratchQ(), .{ .unsigned_offset = .{ .base = src_r, .offset = 32 } }));
                        try self.emit(.str(scratchQ(), .{ .unsigned_offset = .{ .base = dst_r, .offset = 32 } }));
                    } else if (len < 48) {
                        const tail: i9 = @intCast(len - 16);
                        try self.emit(.ldur(scratchQ(), src_r, tail));
                        try self.emit(.stur(scratchQ(), dst_r, tail));
                    } else if (len == 64) {
                        try self.emit(.ldp(scratchQ(), raScratchQ(), .{ .signed_offset = .{ .base = src_r, .offset = 32 } }));
                        try self.emit(.stp(scratchQ(), raScratchQ(), .{ .signed_offset = .{ .base = dst_r, .offset = 32 } }));
                    } else {
                        const tail0: i9 = @intCast(len - 32);
                        const tail1: i9 = @intCast(len - 16);
                        try self.emit(.ldur(scratchQ(), src_r, tail0));
                        try self.emit(.ldur(raScratchQ(), src_r, tail1));
                        try self.emit(.stur(scratchQ(), dst_r, tail0));
                        try self.emit(.stur(raScratchQ(), dst_r, tail1));
                    }
                } else {
                    var off: u32 = 0;
                    while (off + 16 <= len) : (off += 16) {
                        if (off == 0) {
                            try self.emit(.ldp(raScratchX(), scratchX(), .{ .base = src_r }));
                            try self.emit(.stp(raScratchX(), scratchX(), .{ .base = dst_r }));
                        } else {
                            try self.emit(.ldp(raScratchX(), scratchX(), .{ .signed_offset = .{ .base = src_r, .offset = @intCast(off) } }));
                            try self.emit(.stp(raScratchX(), scratchX(), .{ .signed_offset = .{ .base = dst_r, .offset = @intCast(off) } }));
                        }
                    }
                    const rem = len - off;
                    if (rem == 8) {
                        try self.emit(.ldr(raScratchX(), .{ .unsigned_offset = .{ .base = src_r, .offset = @intCast(off) } }));
                        try self.emit(.str(raScratchX(), .{ .unsigned_offset = .{ .base = dst_r, .offset = @intCast(off) } }));
                    } else if (rem > 0 and rem < 8) {
                        const tail: i9 = @intCast(len - 8);
                        try self.emit(.ldur(raScratchX(), src_r, tail));
                        try self.emit(.stur(raScratchX(), dst_r, tail));
                    } else if (rem > 8) {
                        const tail: i9 = @intCast(len - 16);
                        try self.emit(.ldur(raScratchX(), src_r, tail));
                        try self.emit(.ldur(scratchX(), src_r, tail + 8));
                        try self.emit(.stur(raScratchX(), dst_r, tail));
                        try self.emit(.stur(scratchX(), dst_r, tail + 8));
                    }
                }
            },
            else => unreachable,
        }
    }

    /// Emits branchless, 100% overlap-safe `memmove` for constant lengths by loading EVERY
    /// source chunk into registers BEFORE emitting ANY destination store.
    ///
    /// For `len <= 32` (or `<= 16` when `!has_neon`), `emitSmallConstMemcpy` already performs
    /// all loads before all stores. For `33..64` bytes with NEON, ISel reserves caller-saved
    /// `q16, q17` via `clobbers_fp` so all 3 or 4 128-bit chunks reside simultaneously in
    /// `{q30, q31, q16, q17}` before the first store executes.
    fn emitSmallConstMemmove(self: *Emitter, dst_r: Register, src_r: Register, len: u32) Allocator.Error!void {
        const has_neon = self.isel.opts.has_neon;
        if (len <= 16 or (has_neon and len <= 32)) {
            return self.emitSmallConstMemcpy(dst_r, src_r, len);
        }
        assert(has_neon and len >= 33 and len <= 64);
        const q16 = fpQ(a64_target.fp.v16);
        const q17 = fpQ(a64_target.fp.v17);
        if (len == 48) {
            try self.emit(.ldp(scratchQ(), raScratchQ(), .{ .base = src_r }));
            try self.emit(.ldr(q16, .{ .unsigned_offset = .{ .base = src_r, .offset = 32 } }));
            try self.emit(.stp(scratchQ(), raScratchQ(), .{ .base = dst_r }));
            try self.emit(.str(q16, .{ .unsigned_offset = .{ .base = dst_r, .offset = 32 } }));
        } else if (len < 48) {
            const tail: i9 = @intCast(len - 16);
            try self.emit(.ldp(scratchQ(), raScratchQ(), .{ .base = src_r }));
            try self.emit(.ldur(q16, src_r, tail));
            try self.emit(.stp(scratchQ(), raScratchQ(), .{ .base = dst_r }));
            try self.emit(.stur(q16, dst_r, tail));
        } else if (len == 64) {
            try self.emit(.ldp(scratchQ(), raScratchQ(), .{ .base = src_r }));
            try self.emit(.ldp(q16, q17, .{ .signed_offset = .{ .base = src_r, .offset = 32 } }));
            try self.emit(.stp(scratchQ(), raScratchQ(), .{ .base = dst_r }));
            try self.emit(.stp(q16, q17, .{ .signed_offset = .{ .base = dst_r, .offset = 32 } }));
        } else {
            const tail0: i9 = @intCast(len - 32);
            const tail1: i9 = @intCast(len - 16);
            try self.emit(.ldp(scratchQ(), raScratchQ(), .{ .base = src_r }));
            try self.emit(.ldur(q16, src_r, tail0));
            try self.emit(.ldur(q17, src_r, tail1));
            try self.emit(.stp(scratchQ(), raScratchQ(), .{ .base = dst_r }));
            try self.emit(.stur(q16, dst_r, tail0));
            try self.emit(.stur(q17, dst_r, tail1));
        }
    }

    /// Emits a forward chunked copy from `[x17]` (`scratchX`) to `[x16]` (`raScratchX`)
    /// for `x11` bytes. Uses a 4-instruction 32B/iter `LDP`/`STP` `q30, q31` loop when
    /// `has_neon` is true (or 16B/iter `LDP`/`STP` `x9, x10` when disabled), followed by a
    /// `tbz` bit-decomposed 16/8/4/2/1-byte tail that never touches out-of-bounds memory.
    fn emitDynamicCopyFwd(self: *Emitter, has_neon: bool) Allocator.Error!void {
        if (has_neon) {
            try self.emit(.subs(.xzr, .x11, .{ .immediate = 32 }));
            const blo_idx = self.body_fwd.items.len;
            try self.emit(.nop());
            try self.emit(.sub(.x11, .x11, .{ .immediate = 32 }));
            const loop_idx = self.body_fwd.items.len;
            try self.emit(.ldp(scratchQ(), raScratchQ(), .{ .post_index = .{ .base = scratchX(), .index = 32 } }));
            try self.emit(.stp(scratchQ(), raScratchQ(), .{ .post_index = .{ .base = raScratchX(), .index = 32 } }));
            try self.emit(.subs(.x11, .x11, .{ .immediate = 32 }));
            const loop_delta: i21 = @intCast(-@as(i64, @intCast(self.body_fwd.items.len - loop_idx)) * 4);
            try self.emit(.@"b."(.hs, loop_delta));
            try self.emit(.add(.x11, .x11, .{ .immediate = 32 }));
            const tail_idx = self.body_fwd.items.len;
            self.body_fwd.items[blo_idx] = .@"b."(.lo, @intCast((tail_idx - blo_idx) * 4));
        } else {
            try self.emit(.subs(.xzr, .x11, .{ .immediate = 16 }));
            const blo_idx = self.body_fwd.items.len;
            try self.emit(.nop());
            try self.emit(.sub(.x11, .x11, .{ .immediate = 16 }));
            const loop_idx = self.body_fwd.items.len;
            try self.emit(.ldp(.x9, .x10, .{ .post_index = .{ .base = scratchX(), .index = 16 } }));
            try self.emit(.stp(.x9, .x10, .{ .post_index = .{ .base = raScratchX(), .index = 16 } }));
            try self.emit(.subs(.x11, .x11, .{ .immediate = 16 }));
            const loop_delta: i21 = @intCast(-@as(i64, @intCast(self.body_fwd.items.len - loop_idx)) * 4);
            try self.emit(.@"b."(.hs, loop_delta));
            try self.emit(.add(.x11, .x11, .{ .immediate = 16 }));
            const tail_idx = self.body_fwd.items.len;
            self.body_fwd.items[blo_idx] = .@"b."(.lo, @intCast((tail_idx - blo_idx) * 4));
        }

        // Remaining `x11` is in `0..31` (NEON) or `0..15` (GP-only); decompose via `tbz`.
        const cbz_tail_idx = self.body_fwd.items.len;
        try self.emit(.nop());
        if (has_neon) {
            const tbz16_idx = self.body_fwd.items.len;
            try self.emit(.nop());
            try self.emit(.ldr(scratchQ(), .{ .post_index = .{ .base = scratchX(), .index = 16 } }));
            try self.emit(.str(scratchQ(), .{ .post_index = .{ .base = raScratchX(), .index = 16 } }));
            self.body_fwd.items[tbz16_idx] = .tbz(.x11, 4, @intCast((self.body_fwd.items.len - tbz16_idx) * 4));
        }
        const tbz8_idx = self.body_fwd.items.len;
        try self.emit(.nop());
        try self.emit(.ldr(.x9, .{ .post_index = .{ .base = scratchX(), .index = 8 } }));
        try self.emit(.str(.x9, .{ .post_index = .{ .base = raScratchX(), .index = 8 } }));
        self.body_fwd.items[tbz8_idx] = .tbz(.x11, 3, @intCast((self.body_fwd.items.len - tbz8_idx) * 4));

        const tbz4_idx = self.body_fwd.items.len;
        try self.emit(.nop());
        try self.emit(.ldr(.w9, .{ .post_index = .{ .base = scratchX(), .index = 4 } }));
        try self.emit(.str(.w9, .{ .post_index = .{ .base = raScratchX(), .index = 4 } }));
        self.body_fwd.items[tbz4_idx] = .tbz(.x11, 2, @intCast((self.body_fwd.items.len - tbz4_idx) * 4));

        const tbz2_idx = self.body_fwd.items.len;
        try self.emit(.nop());
        try self.emit(.ldrh(.w9, .{ .post_index = .{ .base = scratchX(), .index = 2 } }));
        try self.emit(.strh(.w9, .{ .post_index = .{ .base = raScratchX(), .index = 2 } }));
        self.body_fwd.items[tbz2_idx] = .tbz(.x11, 1, @intCast((self.body_fwd.items.len - tbz2_idx) * 4));

        const tbz1_idx = self.body_fwd.items.len;
        try self.emit(.nop());
        try self.emit(.ldrb(.w9, .{ .base = scratchX() }));
        try self.emit(.strb(.w9, .{ .base = raScratchX() }));
        const done_idx = self.body_fwd.items.len;
        self.body_fwd.items[tbz1_idx] = .tbz(.x11, 0, @intCast((done_idx - tbz1_idx) * 4));
        self.body_fwd.items[cbz_tail_idx] = .cbz(.x11, @intCast((done_idx - cbz_tail_idx) * 4));
    }

    /// Emits a backward chunked copy from `[x17 + x11)` down to `[x17)` into `[x16 + x11)`
    /// down to `[x16)`. Every `LDP`/`LDR` reads a full chunk into registers before the
    /// matching `STP`/`STR` writes to the higher destination address, guaranteeing exact
    /// behavior for any `dst > src` overlap (including 1-byte shift right).
    fn emitDynamicCopyBwd(self: *Emitter, has_neon: bool) Allocator.Error!void {
        try self.emit(.add(raScratchX(), raScratchX(), .{ .register = .x11 }));
        try self.emit(.add(scratchX(), scratchX(), .{ .register = .x11 }));
        if (has_neon) {
            try self.emit(.subs(.xzr, .x11, .{ .immediate = 32 }));
            const blo_idx = self.body_fwd.items.len;
            try self.emit(.nop());
            try self.emit(.sub(.x11, .x11, .{ .immediate = 32 }));
            const loop_idx = self.body_fwd.items.len;
            try self.emit(.ldp(scratchQ(), raScratchQ(), .{ .pre_index = .{ .base = scratchX(), .index = -32 } }));
            try self.emit(.stp(scratchQ(), raScratchQ(), .{ .pre_index = .{ .base = raScratchX(), .index = -32 } }));
            try self.emit(.subs(.x11, .x11, .{ .immediate = 32 }));
            const loop_delta: i21 = @intCast(-@as(i64, @intCast(self.body_fwd.items.len - loop_idx)) * 4);
            try self.emit(.@"b."(.hs, loop_delta));
            try self.emit(.add(.x11, .x11, .{ .immediate = 32 }));
            const tail_idx = self.body_fwd.items.len;
            self.body_fwd.items[blo_idx] = .@"b."(.lo, @intCast((tail_idx - blo_idx) * 4));
        } else {
            try self.emit(.subs(.xzr, .x11, .{ .immediate = 16 }));
            const blo_idx = self.body_fwd.items.len;
            try self.emit(.nop());
            try self.emit(.sub(.x11, .x11, .{ .immediate = 16 }));
            const loop_idx = self.body_fwd.items.len;
            try self.emit(.ldp(.x9, .x10, .{ .pre_index = .{ .base = scratchX(), .index = -16 } }));
            try self.emit(.stp(.x9, .x10, .{ .pre_index = .{ .base = raScratchX(), .index = -16 } }));
            try self.emit(.subs(.x11, .x11, .{ .immediate = 16 }));
            const loop_delta: i21 = @intCast(-@as(i64, @intCast(self.body_fwd.items.len - loop_idx)) * 4);
            try self.emit(.@"b."(.hs, loop_delta));
            try self.emit(.add(.x11, .x11, .{ .immediate = 16 }));
            const tail_idx = self.body_fwd.items.len;
            self.body_fwd.items[blo_idx] = .@"b."(.lo, @intCast((tail_idx - blo_idx) * 4));
        }

        const cbz_tail_idx = self.body_fwd.items.len;
        try self.emit(.nop());
        if (has_neon) {
            const tbz16_idx = self.body_fwd.items.len;
            try self.emit(.nop());
            try self.emit(.ldr(scratchQ(), .{ .pre_index = .{ .base = scratchX(), .index = -16 } }));
            try self.emit(.str(scratchQ(), .{ .pre_index = .{ .base = raScratchX(), .index = -16 } }));
            self.body_fwd.items[tbz16_idx] = .tbz(.x11, 4, @intCast((self.body_fwd.items.len - tbz16_idx) * 4));
        }
        const tbz8_idx = self.body_fwd.items.len;
        try self.emit(.nop());
        try self.emit(.ldr(.x9, .{ .pre_index = .{ .base = scratchX(), .index = -8 } }));
        try self.emit(.str(.x9, .{ .pre_index = .{ .base = raScratchX(), .index = -8 } }));
        self.body_fwd.items[tbz8_idx] = .tbz(.x11, 3, @intCast((self.body_fwd.items.len - tbz8_idx) * 4));

        const tbz4_idx = self.body_fwd.items.len;
        try self.emit(.nop());
        try self.emit(.ldr(.w9, .{ .pre_index = .{ .base = scratchX(), .index = -4 } }));
        try self.emit(.str(.w9, .{ .pre_index = .{ .base = raScratchX(), .index = -4 } }));
        self.body_fwd.items[tbz4_idx] = .tbz(.x11, 2, @intCast((self.body_fwd.items.len - tbz4_idx) * 4));

        const tbz2_idx = self.body_fwd.items.len;
        try self.emit(.nop());
        try self.emit(.ldrh(.w9, .{ .pre_index = .{ .base = scratchX(), .index = -2 } }));
        try self.emit(.strh(.w9, .{ .pre_index = .{ .base = raScratchX(), .index = -2 } }));
        self.body_fwd.items[tbz2_idx] = .tbz(.x11, 1, @intCast((self.body_fwd.items.len - tbz2_idx) * 4));

        const tbz1_idx = self.body_fwd.items.len;
        try self.emit(.nop());
        try self.emit(.ldrb(.w9, .{ .pre_index = .{ .base = scratchX(), .index = -1 } }));
        try self.emit(.strb(.w9, .{ .pre_index = .{ .base = raScratchX(), .index = -1 } }));
        const done_idx = self.body_fwd.items.len;
        self.body_fwd.items[tbz1_idx] = .tbz(.x11, 0, @intCast((done_idx - tbz1_idx) * 4));
        self.body_fwd.items[cbz_tail_idx] = .cbz(.x11, @intCast((done_idx - cbz_tail_idx) * 4));
    }

    /// Replicates a dynamic fill byte `src_w` into all 8 bytes of `dst_x` without NEON
    /// using 4 single-cycle shift/ORR instructions (`ubfm` + 3x `orr lsl`).
    fn emitBroadcastByteGp(self: *Emitter, dst_x: Register, dst_w: Register, src_w: Register) Allocator.Error!void {
        try self.emit(.ubfm(dst_w, src_w, .{ .immr = 0, .imms = 7, .N = .word }));
        try self.emit(.orr(dst_x, dst_x, .{ .shifted_register = .{ .register = dst_x, .shift = .{ .lsl = 8 } } }));
        try self.emit(.orr(dst_x, dst_x, .{ .shifted_register = .{ .register = dst_x, .shift = .{ .lsl = 16 } } }));
        try self.emit(.orr(dst_x, dst_x, .{ .shifted_register = .{ .register = dst_x, .shift = .{ .lsl = 32 } } }));
    }

    /// Emits branchless straight-line `memset` for constant lengths `1..64` bytes.
    /// Zero-fills exploit `xzr`/`wzr` (for `1..16` and `24` bytes) and `movi v30.16b, #0` +
    /// `stp q30, q30` (for `17..64` bytes with NEON); dynamic/non-zero bytes broadcast once
    /// into `v30` (`movi`/`dup`) or `x17` before overlapping head+tail stores.
    fn emitSmallConstMemset(self: *Emitter, dst_r: Register, val_pr_opt: ?PhysReg, const_byte: ?u8, len: u32) Allocator.Error!void {
        assert(len >= 1 and len <= 64);
        const has_neon = self.isel.opts.has_neon;
        const is_zero = (const_byte != null and const_byte.? == 0);

        // Fast NEON 16..64B path (except zero-fill of exact 16B or 24B where `stp xzr, xzr` saves `movi`).
        if (has_neon and len >= 16 and !(is_zero and (len == 16 or len == 24))) {
            if (const_byte) |b| {
                try self.emit(.movi(scratchV16B(), b, .{ .lsl = 0 }));
            } else {
                try self.emit(.dup(scratchV16B(), gpW(val_pr_opt.?)));
            }
            switch (len) {
                16 => try self.emit(.str(scratchQ(), .{ .base = dst_r })),
                17...31 => {
                    try self.emit(.str(scratchQ(), .{ .base = dst_r }));
                    try self.emit(.stur(scratchQ(), dst_r, @intCast(len - 16)));
                },
                32 => try self.emit(.stp(scratchQ(), scratchQ(), .{ .base = dst_r })),
                33...47 => {
                    try self.emit(.stp(scratchQ(), scratchQ(), .{ .base = dst_r }));
                    try self.emit(.stur(scratchQ(), dst_r, @intCast(len - 16)));
                },
                48 => {
                    try self.emit(.stp(scratchQ(), scratchQ(), .{ .base = dst_r }));
                    try self.emit(.str(scratchQ(), .{ .unsigned_offset = .{ .base = dst_r, .offset = 32 } }));
                },
                49...63 => {
                    try self.emit(.stp(scratchQ(), scratchQ(), .{ .base = dst_r }));
                    try self.emit(.stur(scratchQ(), dst_r, @intCast(len - 32)));
                    try self.emit(.stur(scratchQ(), dst_r, @intCast(len - 16)));
                },
                64 => {
                    try self.emit(.stp(scratchQ(), scratchQ(), .{ .base = dst_r }));
                    try self.emit(.stp(scratchQ(), scratchQ(), .{ .signed_offset = .{ .base = dst_r, .offset = 32 } }));
                },
                else => unreachable,
            }
            return;
        }

        // GP path (`len < 16`, `!has_neon`, or zero-fill of 16B/24B).
        var fill_x: Register = .xzr;
        var fill_w: Register = .wzr;
        if (!is_zero) {
            if (const_byte) |b| {
                fill_x = scratchX();
                fill_w = scratchW();
                if (len == 1) {
                    try emitMovImmTo(&self.body_fwd, self.gpa, fill_w, b);
                } else if (len <= 3) {
                    try emitMovImmTo(&self.body_fwd, self.gpa, fill_w, @as(u32, b) * 0x0101);
                } else if (len <= 7) {
                    try emitMovImmTo(&self.body_fwd, self.gpa, fill_w, @as(u32, b) * 0x0101_0101);
                } else if (b == 0xff or !has_neon) {
                    try emitMovImmTo(&self.body_fwd, self.gpa, fill_x, @as(u64, b) * 0x0101_0101_0101_0101);
                } else {
                    try self.emit(.movi(scratchV16B(), b, .{ .lsl = 0 }));
                    try self.emit(.umov(fill_x, .{ .alias = fpAlias(a64_target.emitter_scratch_fp), .format = .{ .element = .{ .size = .double, .index = 0 } } }));
                }
            } else {
                const vw = gpW(val_pr_opt.?);
                if (len == 1) {
                    fill_w = vw;
                } else if (len <= 3) {
                    fill_w = scratchW();
                    try self.emit(.ubfm(fill_w, vw, .{ .immr = 0, .imms = 7, .N = .word }));
                    try self.emit(.orr(fill_w, fill_w, .{ .shifted_register = .{ .register = fill_w, .shift = .{ .lsl = 8 } } }));
                } else if (len <= 7) {
                    fill_w = scratchW();
                    try self.emit(.ubfm(fill_w, vw, .{ .immr = 0, .imms = 7, .N = .word }));
                    try self.emit(.orr(fill_w, fill_w, .{ .shifted_register = .{ .register = fill_w, .shift = .{ .lsl = 8 } } }));
                    try self.emit(.orr(fill_w, fill_w, .{ .shifted_register = .{ .register = fill_w, .shift = .{ .lsl = 16 } } }));
                } else {
                    fill_x = scratchX();
                    fill_w = scratchW();
                    if (has_neon) {
                        try self.emit(.dup(scratchV16B(), vw));
                        try self.emit(.umov(fill_x, .{ .alias = fpAlias(a64_target.emitter_scratch_fp), .format = .{ .element = .{ .size = .double, .index = 0 } } }));
                    } else {
                        try self.emitBroadcastByteGp(fill_x, fill_w, vw);
                    }
                }
            }
        }

        switch (len) {
            1 => try self.emit(.strb(fill_w, .{ .base = dst_r })),
            2 => try self.emit(.strh(fill_w, .{ .base = dst_r })),
            3 => {
                try self.emit(.strh(fill_w, .{ .base = dst_r }));
                try self.emit(.strb(fill_w, .{ .unsigned_offset = .{ .base = dst_r, .offset = 2 } }));
            },
            4 => try self.emit(.str(fill_w, .{ .base = dst_r })),
            5...7 => {
                try self.emit(.str(fill_w, .{ .base = dst_r }));
                try self.emit(.stur(fill_w, dst_r, @intCast(len - 4)));
            },
            8 => try self.emit(.str(fill_x, .{ .base = dst_r })),
            9...15 => {
                try self.emit(.str(fill_x, .{ .base = dst_r }));
                try self.emit(.stur(fill_x, dst_r, @intCast(len - 8)));
            },
            16...64 => {
                var off: u32 = 0;
                while (off + 16 <= len) : (off += 16) {
                    if (off == 0) {
                        try self.emit(.stp(fill_x, fill_x, .{ .base = dst_r }));
                    } else {
                        try self.emit(.stp(fill_x, fill_x, .{ .signed_offset = .{ .base = dst_r, .offset = @intCast(off) } }));
                    }
                }
                const rem = len - off;
                if (rem == 8) {
                    try self.emit(.str(fill_x, .{ .unsigned_offset = .{ .base = dst_r, .offset = @intCast(off) } }));
                } else if (rem > 0 and rem < 8) {
                    try self.emit(.stur(fill_x, dst_r, @intCast(len - 8)));
                } else if (rem > 8) {
                    try self.emit(.stur(fill_x, dst_r, @intCast(len - 16)));
                    try self.emit(.stur(fill_x, dst_r, @intCast(len - 8)));
                }
            },
            else => unreachable,
        }
    }

    /// Emits a dynamic/large `memset` with 32B/iter `STP q30, q30` loop (when `has_neon`) or
    /// 16B/iter `STP x9/xzr, x9/xzr` loop (when `!has_neon`), followed by a `tbz` 16/8/4/2/1 tail.
    ///
    /// Stages `dst -> x16` and dynamic `val -> w17` (both non-allocatable) BEFORE writing `x11`
    /// so an input `len_r` allocated in `x9`/`x10`/`x11` is never clobbered before it is read.
    fn emitDynamicMemset(self: *Emitter, dst_r: Register, val_pr_opt: ?PhysReg, const_byte: ?u8, len_r: Register) Allocator.Error!void {
        const has_neon = self.isel.opts.has_neon;
        const is_zero = (const_byte != null and const_byte.? == 0);

        try self.emit(.orr(raScratchX(), .xzr, .{ .register = dst_r }));
        if (const_byte == null) {
            try self.emit(.orr(scratchW(), .wzr, .{ .register = gpW(val_pr_opt.?) }));
        }
        try self.emit(.orr(.x11, .xzr, .{ .register = len_r }));

        const cbz_entry_idx = self.body_fwd.items.len;
        try self.emit(.nop());

        const fill_x: Register = if (is_zero) .xzr else .x9;
        const fill_w: Register = if (is_zero) .wzr else .w9;

        if (has_neon) {
            if (const_byte) |b| {
                try self.emit(.movi(scratchV16B(), b, .{ .lsl = 0 }));
            } else {
                try self.emit(.dup(scratchV16B(), scratchW()));
            }
            if (!is_zero) {
                try self.emit(.umov(.x9, .{ .alias = fpAlias(a64_target.emitter_scratch_fp), .format = .{ .element = .{ .size = .double, .index = 0 } } }));
            }

            try self.emit(.subs(.xzr, .x11, .{ .immediate = 32 }));
            const blo_idx = self.body_fwd.items.len;
            try self.emit(.nop());
            try self.emit(.sub(.x11, .x11, .{ .immediate = 32 }));
            const loop_idx = self.body_fwd.items.len;
            try self.emit(.stp(scratchQ(), scratchQ(), .{ .post_index = .{ .base = raScratchX(), .index = 32 } }));
            try self.emit(.subs(.x11, .x11, .{ .immediate = 32 }));
            const loop_delta: i21 = @intCast(-@as(i64, @intCast(self.body_fwd.items.len - loop_idx)) * 4);
            try self.emit(.@"b."(.hs, loop_delta));
            try self.emit(.add(.x11, .x11, .{ .immediate = 32 }));
            const tail_idx = self.body_fwd.items.len;
            self.body_fwd.items[blo_idx] = .@"b."(.lo, @intCast((tail_idx - blo_idx) * 4));
        } else {
            if (!is_zero) {
                if (const_byte) |b| {
                    try emitMovImmTo(&self.body_fwd, self.gpa, .x9, @as(u64, b) * 0x0101_0101_0101_0101);
                } else {
                    try self.emitBroadcastByteGp(.x9, .w9, scratchW());
                }
            }

            try self.emit(.subs(.xzr, .x11, .{ .immediate = 16 }));
            const blo_idx = self.body_fwd.items.len;
            try self.emit(.nop());
            try self.emit(.sub(.x11, .x11, .{ .immediate = 16 }));
            const loop_idx = self.body_fwd.items.len;
            try self.emit(.stp(fill_x, fill_x, .{ .post_index = .{ .base = raScratchX(), .index = 16 } }));
            try self.emit(.subs(.x11, .x11, .{ .immediate = 16 }));
            const loop_delta: i21 = @intCast(-@as(i64, @intCast(self.body_fwd.items.len - loop_idx)) * 4);
            try self.emit(.@"b."(.hs, loop_delta));
            try self.emit(.add(.x11, .x11, .{ .immediate = 16 }));
            const tail_idx = self.body_fwd.items.len;
            self.body_fwd.items[blo_idx] = .@"b."(.lo, @intCast((tail_idx - blo_idx) * 4));
        }

        const cbz_tail_idx = self.body_fwd.items.len;
        try self.emit(.nop());
        if (has_neon) {
            const tbz16_idx = self.body_fwd.items.len;
            try self.emit(.nop());
            try self.emit(.str(scratchQ(), .{ .post_index = .{ .base = raScratchX(), .index = 16 } }));
            self.body_fwd.items[tbz16_idx] = .tbz(.x11, 4, @intCast((self.body_fwd.items.len - tbz16_idx) * 4));
        }
        const tbz8_idx = self.body_fwd.items.len;
        try self.emit(.nop());
        try self.emit(.str(fill_x, .{ .post_index = .{ .base = raScratchX(), .index = 8 } }));
        self.body_fwd.items[tbz8_idx] = .tbz(.x11, 3, @intCast((self.body_fwd.items.len - tbz8_idx) * 4));

        const tbz4_idx = self.body_fwd.items.len;
        try self.emit(.nop());
        try self.emit(.str(fill_w, .{ .post_index = .{ .base = raScratchX(), .index = 4 } }));
        self.body_fwd.items[tbz4_idx] = .tbz(.x11, 2, @intCast((self.body_fwd.items.len - tbz4_idx) * 4));

        const tbz2_idx = self.body_fwd.items.len;
        try self.emit(.nop());
        try self.emit(.strh(fill_w, .{ .post_index = .{ .base = raScratchX(), .index = 2 } }));
        self.body_fwd.items[tbz2_idx] = .tbz(.x11, 1, @intCast((self.body_fwd.items.len - tbz2_idx) * 4));

        const tbz1_idx = self.body_fwd.items.len;
        try self.emit(.nop());
        try self.emit(.strb(fill_w, .{ .base = raScratchX() }));
        const done_idx = self.body_fwd.items.len;
        self.body_fwd.items[tbz1_idx] = .tbz(.x11, 0, @intCast((done_idx - tbz1_idx) * 4));
        self.body_fwd.items[cbz_tail_idx] = .cbz(.x11, @intCast((done_idx - cbz_tail_idx) * 4));
        self.body_fwd.items[cbz_entry_idx] = .cbz(.x11, @intCast((done_idx - cbz_entry_idx) * 4));
    }

    // ------------------------------------------------------------------------
    // VInst emission
    // ------------------------------------------------------------------------

    fn emitVInst(self: *Emitter, mb: MBlockId, vid: mach.VInstId, next_mb: ?MBlockId, is_last_block: bool) EmitError!void {
        @setEvalBranchQuota(10_000);
        const vf = &self.isel.vfunc;
        const mblk = vf.blockConst(mb);
        const vi = vf.insts.items[vid.index()];
        const op: A64Op = @fromBackingInt(vi.arch_op);
        const ops_start = vi.operands.start;
        const ops_len = vi.operands.len;
        const pregs = self.alloc.operand_regs[ops_start .. ops_start + ops_len];
        const vops = vf.operands.items[ops_start .. ops_start + ops_len];

        switch (op) {
            .entry_args => {},

            .mov => {
                const dst = pregs[0];
                const src = pregs[1];
                if (dst == src) return;
                const vinfo = vf.vregInfo(vops[0].vreg);
                switch (vinfo.class) {
                    .gp => try self.emit(.orr(gpX(dst), .xzr, .{ .register = gpX(src) })),
                    .fp => if (vinfo.byte_size == 16)
                        try self.emitVMov(dst, src)
                    else
                        try self.emit(.fmov(fpForBytes(dst, vinfo.byte_size), .{ .register = fpForBytes(src, vinfo.byte_size) })),
                }
            },

            .mov_imm, .fconst_f32, .fconst_f64, .stack_addr, .arg_addr, .call_arg_addr, .ret_addr, .sym_addr, .vzero => {
                try self.emitRemat(vid, pregs[0]);
            },

            .load => {
                const mp = self.isel.mem_ops.items[vi.payload];
                if (mp.barrier_before) self.last_pairable = null;
                const dst = pregs[0];
                const base = pregs[1];
                const bs = a64_isel.scalarByteSize(mp.ty).?;
                if (mp.flags.is_atomic) {
                    if (try self.emitAtomicLoad(dst, base, bs, mp)) return;
                }
                const addr = try self.emitMemAddr(base, mp.off, bs);
                if (mp.sign_ext) {
                    const dst_bs = vf.vregInfo(vops[0].vreg).byte_size;
                    const dr = if (dst_bs == 8) gpX(dst) else gpW(dst);
                    switch (bs) {
                        1 => switch (addr.kind) {
                            .unsigned => try self.emit(.ldrsb(dr, .{ .unsigned_offset = .{ .base = addr.reg, .offset = @intCast(addr.u_off) } })),
                            .unscaled => try self.emit(.ldursb(dr, addr.reg, addr.s_off)),
                            .zero => try self.emit(.ldrsb(dr, .{ .base = addr.reg })),
                        },
                        2 => switch (addr.kind) {
                            .unsigned => try self.emit(.ldrsh(dr, .{ .unsigned_offset = .{ .base = addr.reg, .offset = @intCast(addr.u_off) } })),
                            .unscaled => try self.emit(.ldursh(dr, addr.reg, addr.s_off)),
                            .zero => try self.emit(.ldrsh(dr, .{ .base = addr.reg })),
                        },
                        4 => switch (addr.kind) {
                            .unsigned => try self.emit(.ldrsw(gpX(dst), .{ .unsigned_offset = .{ .base = addr.reg, .offset = @intCast(addr.u_off) } })),
                            .unscaled => try self.emit(.ldursw(gpX(dst), addr.reg, addr.s_off)),
                            .zero => try self.emit(.ldrsw(gpX(dst), .{ .base = addr.reg })),
                        },
                        else => unreachable,
                    }
                    return;
                }
                const can_pair = !mp.flags.is_atomic and !mp.flags.is_volatile and (addr.kind == .unsigned or addr.kind == .unscaled);
                if (mp.is_fp_half) {
                    const r = fpH(dst);
                    switch (addr.kind) {
                        .unsigned => try self.emit(.ldr(r, .{ .unsigned_offset = .{ .base = addr.reg, .offset = addr.u_off } })),
                        .unscaled => try self.emit(.ldur(r, addr.reg, addr.s_off)),
                        .zero => try self.emit(.ldr(r, .{ .base = addr.reg })),
                    }
                } else if (mp.ty == .f32 or mp.ty == .f64 or mp.ty == .v128) {
                    const r = fpForBytes(dst, bs);
                    const inst: Instruction = switch (addr.kind) {
                        .unsigned => .ldr(r, .{ .unsigned_offset = .{ .base = addr.reg, .offset = addr.u_off } }),
                        .unscaled => .ldur(r, addr.reg, addr.s_off),
                        .zero => .ldr(r, .{ .base = addr.reg }),
                    };
                    if (can_pair) {
                        try self.emitPairableMem(true, true, bs, addr.reg, r, mp.off, inst);
                    } else {
                        try self.emit(inst);
                    }
                } else {
                    switch (bs) {
                        1 => switch (addr.kind) {
                            .unsigned => try self.emit(.ldrb(gpW(dst), .{ .unsigned_offset = .{ .base = addr.reg, .offset = @intCast(addr.u_off) } })),
                            .unscaled => try self.emit(.ldurb(gpW(dst), addr.reg, addr.s_off)),
                            .zero => try self.emit(.ldrb(gpW(dst), .{ .base = addr.reg })),
                        },
                        2 => switch (addr.kind) {
                            .unsigned => try self.emit(.ldrh(gpW(dst), .{ .unsigned_offset = .{ .base = addr.reg, .offset = @intCast(addr.u_off) } })),
                            .unscaled => try self.emit(.ldurh(gpW(dst), addr.reg, addr.s_off)),
                            .zero => try self.emit(.ldrh(gpW(dst), .{ .base = addr.reg })),
                        },
                        4, 8 => {
                            const r = if (bs == 8) gpX(dst) else gpW(dst);
                            const inst: Instruction = switch (addr.kind) {
                                .unsigned => .ldr(r, .{ .unsigned_offset = .{ .base = addr.reg, .offset = addr.u_off } }),
                                .unscaled => .ldur(r, addr.reg, addr.s_off),
                                .zero => .ldr(r, .{ .base = addr.reg }),
                            };
                            if (can_pair) {
                                try self.emitPairableMem(true, false, bs, addr.reg, r, mp.off, inst);
                            } else {
                                try self.emit(inst);
                            }
                        },
                        else => unreachable,
                    }
                }
            },

            .store => {
                const mp = self.isel.mem_ops.items[vi.payload];
                if (mp.barrier_before) self.last_pairable = null;
                const base = pregs[0];
                const val = pregs[1];
                const bs = a64_isel.scalarByteSize(mp.ty).?;
                if (mp.flags.is_atomic) {
                    if (try self.emitAtomicStore(base, val, bs, mp)) return;
                }
                const addr = try self.emitMemAddr(base, mp.off, bs);
                const can_pair = !mp.flags.is_atomic and !mp.flags.is_volatile and (addr.kind == .unsigned or addr.kind == .unscaled);
                if (mp.is_fp_half) {
                    const r = fpH(val);
                    switch (addr.kind) {
                        .unsigned => try self.emit(.str(r, .{ .unsigned_offset = .{ .base = addr.reg, .offset = addr.u_off } })),
                        .unscaled => try self.emit(.stur(r, addr.reg, addr.s_off)),
                        .zero => try self.emit(.str(r, .{ .base = addr.reg })),
                    }
                } else if (mp.ty == .f32 or mp.ty == .f64 or mp.ty == .v128) {
                    const r = fpForBytes(val, bs);
                    const inst: Instruction = switch (addr.kind) {
                        .unsigned => .str(r, .{ .unsigned_offset = .{ .base = addr.reg, .offset = addr.u_off } }),
                        .unscaled => .stur(r, addr.reg, addr.s_off),
                        .zero => .str(r, .{ .base = addr.reg }),
                    };
                    if (can_pair) {
                        try self.emitPairableMem(false, true, bs, addr.reg, r, mp.off, inst);
                    } else {
                        try self.emit(inst);
                    }
                } else {
                    switch (bs) {
                        1 => switch (addr.kind) {
                            .unsigned => try self.emit(.strb(gpW(val), .{ .unsigned_offset = .{ .base = addr.reg, .offset = @intCast(addr.u_off) } })),
                            .unscaled => try self.emit(.sturb(gpW(val), addr.reg, addr.s_off)),
                            .zero => try self.emit(.strb(gpW(val), .{ .base = addr.reg })),
                        },
                        2 => switch (addr.kind) {
                            .unsigned => try self.emit(.strh(gpW(val), .{ .unsigned_offset = .{ .base = addr.reg, .offset = @intCast(addr.u_off) } })),
                            .unscaled => try self.emit(.sturh(gpW(val), addr.reg, addr.s_off)),
                            .zero => try self.emit(.strh(gpW(val), .{ .base = addr.reg })),
                        },
                        4, 8 => {
                            const r = if (bs == 8) gpX(val) else gpW(val);
                            const inst: Instruction = switch (addr.kind) {
                                .unsigned => .str(r, .{ .unsigned_offset = .{ .base = addr.reg, .offset = addr.u_off } }),
                                .unscaled => .stur(r, addr.reg, addr.s_off),
                                .zero => .str(r, .{ .base = addr.reg }),
                            };
                            if (can_pair) {
                                try self.emitPairableMem(false, false, bs, addr.reg, r, mp.off, inst);
                            } else {
                                try self.emit(inst);
                            }
                        },
                        else => unreachable,
                    }
                }
            },

            .load_idx => {
                const mp = self.isel.mem_idx_ops.items[vi.payload];
                const dst_bs = vf.vregInfo(vops[0].vreg).byte_size;
                try self.emitLoadIndexed(pregs[0], dst_bs, pregs[1], pregs[2], mp);
            },

            .store_idx => {
                const mp = self.isel.mem_idx_ops.items[vi.payload];
                try self.emitStoreIndexed(pregs[0], pregs[1], pregs[2], mp);
            },

            .load_sym => {
                const mp = self.isel.mem_sym_ops.items[vi.payload];
                const dst = pregs[0];
                const bs = a64_isel.scalarByteSize(mp.ty).?;
                const is_fp = (mp.is_fp_half or mp.ty == .f32 or mp.ty == .f64 or mp.ty == .v128);
                const adrp_reg = if (is_fp) scratchX() else gpX(dst);
                try self.recordSymReloc(mp.sym);
                try self.emit(.adrp(adrp_reg, 0));
                try self.recordSymReloc(mp.sym);
                if (is_fp) {
                    const r = if (mp.is_fp_half) fpH(dst) else fpForBytes(dst, bs);
                    try self.emit(.ldr(r, .{ .unsigned_offset = .{ .base = adrp_reg, .offset = 0 } }));
                } else if (mp.sign_ext) {
                    const dst_bs = vf.vregInfo(vops[0].vreg).byte_size;
                    const dr = if (dst_bs == 8) gpX(dst) else gpW(dst);
                    switch (bs) {
                        1 => try self.emit(.ldrsb(dr, .{ .unsigned_offset = .{ .base = adrp_reg, .offset = 0 } })),
                        2 => try self.emit(.ldrsh(dr, .{ .unsigned_offset = .{ .base = adrp_reg, .offset = 0 } })),
                        4 => try self.emit(.ldrsw(gpX(dst), .{ .unsigned_offset = .{ .base = adrp_reg, .offset = 0 } })),
                        else => unreachable,
                    }
                } else {
                    switch (bs) {
                        1 => try self.emit(.ldrb(gpW(dst), .{ .unsigned_offset = .{ .base = adrp_reg, .offset = 0 } })),
                        2 => try self.emit(.ldrh(gpW(dst), .{ .unsigned_offset = .{ .base = adrp_reg, .offset = 0 } })),
                        4 => try self.emit(.ldr(gpW(dst), .{ .unsigned_offset = .{ .base = adrp_reg, .offset = 0 } })),
                        8 => try self.emit(.ldr(gpX(dst), .{ .unsigned_offset = .{ .base = adrp_reg, .offset = 0 } })),
                        else => unreachable,
                    }
                }
            },

            .store_sym => {
                const mp = self.isel.mem_sym_ops.items[vi.payload];
                const val = pregs[0];
                const bs = a64_isel.scalarByteSize(mp.ty).?;
                const is_fp = (mp.is_fp_half or mp.ty == .f32 or mp.ty == .f64 or mp.ty == .v128);
                try self.recordSymReloc(mp.sym);
                try self.emit(.adrp(scratchX(), 0));
                try self.recordSymReloc(mp.sym);
                if (is_fp) {
                    const r = if (mp.is_fp_half) fpH(val) else fpForBytes(val, bs);
                    try self.emit(.str(r, .{ .unsigned_offset = .{ .base = scratchX(), .offset = 0 } }));
                } else {
                    switch (bs) {
                        1 => try self.emit(.strb(gpW(val), .{ .unsigned_offset = .{ .base = scratchX(), .offset = 0 } })),
                        2 => try self.emit(.strh(gpW(val), .{ .unsigned_offset = .{ .base = scratchX(), .offset = 0 } })),
                        4 => try self.emit(.str(gpW(val), .{ .unsigned_offset = .{ .base = scratchX(), .offset = 0 } })),
                        8 => try self.emit(.str(gpX(val), .{ .unsigned_offset = .{ .base = scratchX(), .offset = 0 } })),
                        else => unreachable,
                    }
                }
            },

            .memcpy => {
                const bp = self.isel.bulk_mem_ops.items[vi.payload];
                const dst_r = gpX(pregs[0]);
                const src_r = gpX(pregs[1]);
                if (bp.const_len) |n| {
                    try self.emitSmallConstMemcpy(dst_r, src_r, n);
                    return;
                }
                // Stage inputs into non-allocatable `x16`/`x17` before writing `x11` so
                // aliasing with `x9`/`x10`/`x11` never clobbers an unread operand.
                const len_r = gpX(pregs[2]);
                try self.emit(.orr(raScratchX(), .xzr, .{ .register = dst_r }));
                try self.emit(.orr(scratchX(), .xzr, .{ .register = src_r }));
                try self.emit(.orr(.x11, .xzr, .{ .register = len_r }));
                if (self.isel.opts.has_mops) {
                    // ARMv8.8-A `FEAT_MOPS` forward-only memory copy (`memcpy` semantics:
                    // `CPYFP`/`CPYFM`/`CPYFE [x16]!, [x17]!, x11!`, 3 distinct GP regs,
                    // modifies `x16`, `x17`, `x11` and NZCV flags).
                    try self.emit(@bitCast(@as(u32, 0x1911_0570))); // cpyfp [x16]!, [x17]!, x11!
                    try self.emit(@bitCast(@as(u32, 0x1951_0570))); // cpyfm [x16]!, [x17]!, x11!
                    try self.emit(@bitCast(@as(u32, 0x1991_0570))); // cpyfe [x16]!, [x17]!, x11!
                    return;
                }
                try self.emitDynamicCopyFwd(self.isel.opts.has_neon);
            },

            .memmove => {
                const bp = self.isel.bulk_mem_ops.items[vi.payload];
                const dst_r = gpX(pregs[0]);
                const src_r = gpX(pregs[1]);
                if (bp.const_len) |n| {
                    try self.emitSmallConstMemmove(dst_r, src_r, n);
                    return;
                }
                const len_r = gpX(pregs[2]);
                try self.emit(.orr(raScratchX(), .xzr, .{ .register = dst_r }));
                try self.emit(.orr(scratchX(), .xzr, .{ .register = src_r }));
                try self.emit(.orr(.x11, .xzr, .{ .register = len_r }));
                if (self.isel.opts.has_mops) {
                    // ARMv8.8-A `FEAT_MOPS` overlap-safe memory move (`memmove` semantics:
                    // `CPYP`/`CPYM`/`CPYE [x16]!, [x17]!, x11!` selects copy direction in
                    // hardware for any overlap, unlike forward-only `CPYF*`).
                    try self.emit(@bitCast(@as(u32, 0x1d11_0570))); // cpyp [x16]!, [x17]!, x11!
                    try self.emit(@bitCast(@as(u32, 0x1d51_0570))); // cpym [x16]!, [x17]!, x11!
                    try self.emit(@bitCast(@as(u32, 0x1d91_0570))); // cpye [x16]!, [x17]!, x11!
                    return;
                }
                const cbz_len_idx = self.body_fwd.items.len;
                try self.emit(.nop());
                // Overlap hazard iff `dst != src` and unsigned `(dst - src) < len`.
                try self.emit(.sub(.x9, raScratchX(), .{ .register = scratchX() }));
                const cbz_eq_idx = self.body_fwd.items.len;
                try self.emit(.nop());
                try self.emit(.subs(.xzr, .x9, .{ .register = .x11 }));
                const blo_bwd_idx = self.body_fwd.items.len;
                try self.emit(.nop());
                // Forward path (`dst < src` or disjoint `dst >= src + len`).
                try self.emitDynamicCopyFwd(self.isel.opts.has_neon);
                const b_done_idx = self.body_fwd.items.len;
                try self.emit(.nop());
                // Backward path (`dst > src` and `dst - src < len`).
                const bwd_start_idx = self.body_fwd.items.len;
                try self.emitDynamicCopyBwd(self.isel.opts.has_neon);
                const done_idx = self.body_fwd.items.len;
                self.body_fwd.items[cbz_len_idx] = .cbz(.x11, @intCast((done_idx - cbz_len_idx) * 4));
                self.body_fwd.items[cbz_eq_idx] = .cbz(.x9, @intCast((done_idx - cbz_eq_idx) * 4));
                self.body_fwd.items[blo_bwd_idx] = .@"b."(.lo, @intCast((bwd_start_idx - blo_bwd_idx) * 4));
                self.body_fwd.items[b_done_idx] = .b(@intCast((done_idx - b_done_idx) * 4));
            },

            .memset => {
                const bp = self.isel.bulk_mem_ops.items[vi.payload];
                const dst_r = gpX(pregs[0]);
                if (bp.const_len) |n| {
                    const val_pr: ?PhysReg = if (bp.const_byte == null) pregs[1] else null;
                    try self.emitSmallConstMemset(dst_r, val_pr, bp.const_byte, n);
                    return;
                }
                if (self.isel.opts.has_mops) {
                    // ARMv8.8-A `FEAT_MOPS` memory set (`SETP`/`SETM`/`SETE [x16]!, x11!, Xs`).
                    // Stage `dst -> x16` and dynamic/non-zero fill byte -> `w17` BEFORE writing
                    // `len -> x11` so an input allocated in `x9..x11` is never clobbered early.
                    // Zero-fills pass `xzr` (encoding 31) directly as `Xs`, saving a `movz`.
                    try self.emit(.orr(raScratchX(), .xzr, .{ .register = dst_r }));
                    const xs_enc: u32 = if (bp.const_byte) |b| blk: {
                        if (b == 0) break :blk 31; // xzr
                        try self.emit(.movz(scratchW(), b, .{ .lsl = .@"0" }));
                        break :blk 17; // x17
                    } else blk: {
                        try self.emit(.orr(scratchW(), .wzr, .{ .register = gpW(pregs[1]) }));
                        break :blk 17; // x17
                    };
                    const len_r = gpX(if (bp.const_byte != null) pregs[1] else pregs[2]);
                    try self.emit(.orr(.x11, .xzr, .{ .register = len_r }));
                    try self.emit(@bitCast(@as(u32, 0x19c0_0570) | (xs_enc << 16))); // setp [x16]!, x11!, Xs
                    try self.emit(@bitCast(@as(u32, 0x19c0_4570) | (xs_enc << 16))); // setm [x16]!, x11!, Xs
                    try self.emit(@bitCast(@as(u32, 0x19c0_8570) | (xs_enc << 16))); // sete [x16]!, x11!, Xs
                    return;
                }
                if (bp.const_byte != null) {
                    try self.emitDynamicMemset(dst_r, null, bp.const_byte, gpX(pregs[1]));
                } else {
                    try self.emitDynamicMemset(dst_r, pregs[1], null, gpX(pregs[2]));
                }
            },

            .atomic_rmw => {
                const ap = self.isel.atomic_rmw_ops.items[vi.payload];
                const dst_pr = pregs[0];
                const ptr_pr = pregs[1];
                const val_pr = pregs[2];
                const bs = a64_isel.scalarByteSize(ap.ty).?;
                const sz = sizeBitsForBytes(bs);
                const dst_enc: u32 = regEnc(gpX(dst_pr));
                const ptr_enc: u32 = regEnc(gpX(ptr_pr));
                const val_enc: u32 = regEnc(gpX(val_pr));
                const old_r = gpForBytes(dst_pr, bs);
                const val_r = gpForBytes(val_pr, bs);
                const new_r = if (bs == 8) scratchX() else scratchW();
                const zr: Register = if (bs == 8) .xzr else .wzr;
                const ord = ap.flags.ordering;
                const has_acq = (ord == .acquire or ord == .acq_rel or ord == .seq_cst);
                const has_rel = (ord == .release or ord == .acq_rel or ord == .seq_cst);

                if (a64_isel.usesLseAtomicRmw(self.isel.opts, ap.op)) {
                    // ARMv8.1-A LSE single-instruction atomic RMW (`LDADD`/`LDCLR`/`LDEOR`/
                    // `LDSET`/`LDSMAX`/`LDSMIN`/`LDUMAX`/`LDUMIN`/`SWP`), verified byte-for-byte
                    // against `llvm-mc -triple=aarch64 -mattr=+lse`.
                    const rs_enc: u32 = switch (ap.op) {
                        .sub => blk: {
                            try self.emit(.sub(new_r, zr, .{ .register = val_r }));
                            break :blk regEnc(scratchX());
                        },
                        .bit_and => blk: {
                            try self.emit(.orn(new_r, zr, .{ .register = val_r }));
                            break :blk regEnc(scratchX());
                        },
                        else => val_enc,
                    };
                    const lse_opc: u32 = switch (ap.op) {
                        .add, .sub => 0,
                        .bit_and => 1,
                        .bit_xor => 2,
                        .bit_or => 3,
                        .max_s => 4,
                        .min_s => 5,
                        .max_u => 6,
                        .min_u => 7,
                        .xchg => 8,
                        .bit_nand => unreachable,
                    };
                    const a_bit: u32 = if (has_acq) (@as(u32, 1) << 23) else 0;
                    const r_bit: u32 = if (has_rel) (@as(u32, 1) << 22) else 0;
                    const word: u32 = (sz << 30) | 0x3820_0000 | a_bit | r_bit | (rs_enc << 16) | (lse_opc << 12) | (ptr_enc << 5) | dst_enc;
                    try self.emit(@bitCast(word));
                    return;
                }

                // ARMv8.0-A LL/SC fallback (and `.bit_nand`): ISel fixes `dst=x0, ptr=x1, val=x2`
                // so retries can never clobber `ptr` or `val`.
                assert(dst_pr != ptr_pr and dst_pr != val_pr);
                const ldxr_o0: u32 = if (has_acq) (@as(u32, 1) << 15) else 0;
                const stxr_o0: u32 = if (has_rel) (@as(u32, 1) << 15) else 0;

                const loop_idx = self.body_fwd.items.len;
                const ldxr_word: u32 = (sz << 30) | 0x085f_7c00 | ldxr_o0 | (ptr_enc << 5) | dst_enc;
                try self.emit(@bitCast(ldxr_word));

                const store_enc: u32 = switch (ap.op) {
                    .xchg => val_enc,
                    .add => blk: {
                        try self.emit(.add(new_r, old_r, .{ .register = val_r }));
                        break :blk regEnc(scratchX());
                    },
                    .sub => blk: {
                        try self.emit(.sub(new_r, old_r, .{ .register = val_r }));
                        break :blk regEnc(scratchX());
                    },
                    .bit_and => blk: {
                        try self.emit(.@"and"(new_r, old_r, .{ .register = val_r }));
                        break :blk regEnc(scratchX());
                    },
                    .bit_nand => blk: {
                        try self.emit(.@"and"(new_r, old_r, .{ .register = val_r }));
                        try self.emit(.orn(new_r, zr, .{ .register = new_r }));
                        break :blk regEnc(scratchX());
                    },
                    .bit_or => blk: {
                        try self.emit(.orr(new_r, old_r, .{ .register = val_r }));
                        break :blk regEnc(scratchX());
                    },
                    .bit_xor => blk: {
                        try self.emit(.eor(new_r, old_r, .{ .register = val_r }));
                        break :blk regEnc(scratchX());
                    },
                    .max_s, .min_s, .max_u, .min_u => blk: {
                        const cc: ConditionCode = switch (ap.op) {
                            .max_s => .gt,
                            .min_s => .lt,
                            .max_u => .hi,
                            .min_u => .lo,
                            else => unreachable,
                        };
                        if (bs == 1 or bs == 2) {
                            const imms: u6 = if (bs == 1) 7 else 15;
                            const is_signed = (ap.op == .max_s or ap.op == .min_s);
                            if (is_signed) {
                                try self.emit(.sbfm(scratchW(), gpW(dst_pr), .{ .immr = 0, .imms = imms, .N = .word }));
                                try self.emit(.sbfm(.w16, gpW(val_pr), .{ .immr = 0, .imms = imms, .N = .word }));
                            } else {
                                try self.emit(.ubfm(scratchW(), gpW(dst_pr), .{ .immr = 0, .imms = imms, .N = .word }));
                                try self.emit(.ubfm(.w16, gpW(val_pr), .{ .immr = 0, .imms = imms, .N = .word }));
                            }
                            try self.emit(.subs(.wzr, scratchW(), .{ .register = .w16 }));
                            try self.emit(.csel(scratchW(), scratchW(), .w16, cc));
                        } else {
                            try self.emit(.subs(zr, old_r, .{ .register = val_r }));
                            try self.emit(.csel(new_r, old_r, val_r, cc));
                        }
                        break :blk regEnc(scratchX());
                    },
                };

                // `st(l)xr{b/h/w/x} w16, store_reg, [ptr]` (w16 receives 0 on success).
                const stxr_word: u32 = (sz << 30) | 0x0800_7c00 | stxr_o0 | (@as(u32, 16) << 16) | (ptr_enc << 5) | store_enc;
                try self.emit(@bitCast(stxr_word));
                const loop_delta: i21 = @intCast(-@as(i64, @intCast(self.body_fwd.items.len - loop_idx)) * 4);
                try self.emit(.cbnz(.w16, loop_delta));
            },

            .atomic_cmpxchg => {
                const cx = self.isel.atomic_cmpxchg_ops.items[vi.payload];
                const dst_pr = pregs[0];
                const ptr_pr = pregs[1];
                const exp_pr = pregs[2];
                const new_pr = pregs[3];
                const bs = a64_isel.scalarByteSize(cx.ty).?;
                const sz = sizeBitsForBytes(bs);
                const dst_enc: u32 = regEnc(gpX(dst_pr));
                const ptr_enc: u32 = regEnc(gpX(ptr_pr));
                const new_enc: u32 = regEnc(gpX(new_pr));
                const old_r = gpForBytes(dst_pr, bs);
                const zr: Register = if (bs == 8) .xzr else .wzr;
                const ord = cx.flags.ordering;
                const has_acq = (ord == .acquire or ord == .acq_rel or ord == .seq_cst);
                const has_rel = (ord == .release or ord == .acq_rel or ord == .seq_cst);

                if (self.isel.opts.has_lse) {
                    // ARMv8.1-A LSE `CAS{B,H,}{,A,L,AL} Xs, Xt, [Xn]`: compares `Xs` (low 8/16/32/64
                    // bits) against memory, writes `Xt` on match, and returns zero-extended old memory
                    // value in `Xs`. Hardware masks subword comparisons internally.
                    const l_bit: u32 = if (has_acq) (@as(u32, 1) << 22) else 0;
                    const o0_bit: u32 = if (has_rel) (@as(u32, 1) << 15) else 0;
                    if (dst_pr == exp_pr) {
                        const word: u32 = (sz << 30) | 0x08a0_7c00 | l_bit | o0_bit | (dst_enc << 16) | (ptr_enc << 5) | new_enc;
                        try self.emit(@bitCast(word));
                    } else {
                        // Defensive fallback if an external caller bypassed `.tied = 2`.
                        const tmp_r = if (bs == 8) scratchX() else scratchW();
                        const tmp_enc = regEnc(scratchX());
                        try self.emit(.orr(tmp_r, zr, .{ .register = gpForBytes(exp_pr, bs) }));
                        const word: u32 = (sz << 30) | 0x08a0_7c00 | l_bit | o0_bit | (tmp_enc << 16) | (ptr_enc << 5) | new_enc;
                        try self.emit(@bitCast(word));
                        try self.emit(.orr(old_r, zr, .{ .register = tmp_r }));
                    }
                    return;
                }

                // ARMv8.0-A LL/SC fallback: ISel fixes `dst=x0, ptr=x1, expected=x2, new_val=x3`
                // so retries never clobber live inputs and `st(l)xr` status `w16` never aliases `Rt`/`Rn`.
                assert(dst_pr != ptr_pr and dst_pr != exp_pr and dst_pr != new_pr);
                assert(ptr_pr != exp_pr and ptr_pr != new_pr and exp_pr != new_pr);
                const ldxr_o0: u32 = if (has_acq) (@as(u32, 1) << 15) else 0;
                const stxr_o0: u32 = if (has_rel) (@as(u32, 1) << 15) else 0;

                // `ld(a)xrb`/`ld(a)xrh` zero-extend into `w0`; zero-extend `expected` once outside the loop
                // so dirty upper bits on subword values can never trigger a spurious mismatch.
                const exp_cmp_r: Register = if (bs == 1 or bs == 2) blk: {
                    const imms: u6 = if (bs == 1) 7 else 15;
                    try self.emit(.ubfm(scratchW(), gpW(exp_pr), .{ .immr = 0, .imms = imms, .N = .word }));
                    break :blk scratchW();
                } else gpForBytes(exp_pr, bs);

                // Emit a strong LL/SC loop for both `cmpxchg_strong` and `cmpxchg_weak`:
                // guarantees `old == expected` iff the exchange succeeded with zero spurious-failure edge cases.
                const loop_idx = self.body_fwd.items.len;
                const ldxr_word: u32 = (sz << 30) | 0x085f_7c00 | ldxr_o0 | (ptr_enc << 5) | dst_enc;
                try self.emit(@bitCast(ldxr_word));
                try self.emit(.subs(zr, old_r, .{ .register = exp_cmp_r }));
                const b_ne_idx = self.body_fwd.items.len;
                try self.emit(.@"b."(.ne, 0));
                const stxr_word: u32 = (sz << 30) | 0x0800_7c00 | stxr_o0 | (@as(u32, 16) << 16) | (ptr_enc << 5) | new_enc;
                try self.emit(@bitCast(stxr_word));
                const loop_delta: i21 = @intCast(-@as(i64, @intCast(self.body_fwd.items.len - loop_idx)) * 4);
                try self.emit(.cbnz(.w16, loop_delta));
                const b_done_idx = self.body_fwd.items.len;
                try self.emit(.b(0));
                const fail_idx = self.body_fwd.items.len;
                try self.emit(.clrex(0b1111));
                const done_idx = self.body_fwd.items.len;

                self.body_fwd.items[b_ne_idx] = .@"b."(.ne, @intCast((fail_idx - b_ne_idx) * 4));
                self.body_fwd.items[b_done_idx] = .b(@intCast((done_idx - b_done_idx) * 4));
            },

            .add => {
                const bs = vf.vregInfo(vops[0].vreg).byte_size;
                const sh = a64_isel.unpackShift(vi.payload);
                const d = gpForBytes(pregs[0], bs);
                const n = gpForBytes(pregs[1], bs);
                const m = gpForBytes(pregs[2], bs);
                if (sh.amt != 0) {
                    try self.emit(.add(d, n, .{ .shifted_register_explicit = .{ .register = m, .shift = toEncShift(sh.op), .amount = sh.amt } }));
                } else {
                    try self.emit(.add(d, n, .{ .register = m }));
                }
            },

            .add_imm => {
                const bs = vf.vregInfo(vops[0].vreg).byte_size;
                const imm12: u12 = @truncate(vi.payload);
                const sh: Instruction.DataProcessingImmediate.AddSubtractImmediate.Shift = if ((vi.payload >> 12) != 0) .@"12" else .@"0";
                try self.emit(.add(gpForBytes(pregs[0], bs), gpForBytes(pregs[1], bs), .{ .shifted_immediate = .{ .immediate = imm12, .lsl = sh } }));
            },

            .sub => {
                const bs = vf.vregInfo(vops[0].vreg).byte_size;
                const sh = a64_isel.unpackShift(vi.payload);
                const d = gpForBytes(pregs[0], bs);
                const n = gpForBytes(pregs[1], bs);
                const m = gpForBytes(pregs[2], bs);
                if (sh.amt != 0) {
                    try self.emit(.sub(d, n, .{ .shifted_register_explicit = .{ .register = m, .shift = toEncShift(sh.op), .amount = sh.amt } }));
                } else {
                    try self.emit(.sub(d, n, .{ .register = m }));
                }
            },

            .sub_imm => {
                const bs = vf.vregInfo(vops[0].vreg).byte_size;
                const imm12: u12 = @truncate(vi.payload);
                const sh: Instruction.DataProcessingImmediate.AddSubtractImmediate.Shift = if ((vi.payload >> 12) != 0) .@"12" else .@"0";
                try self.emit(.sub(gpForBytes(pregs[0], bs), gpForBytes(pregs[1], bs), .{ .shifted_immediate = .{ .immediate = imm12, .lsl = sh } }));
            },

            .mul => {
                const bs = vf.vregInfo(vops[0].vreg).byte_size;
                const zr: Register = if (bs == 8) .xzr else .wzr;
                try self.emit(.madd(gpForBytes(pregs[0], bs), gpForBytes(pregs[1], bs), gpForBytes(pregs[2], bs), zr));
            },

            .madd => {
                const bs = vf.vregInfo(vops[0].vreg).byte_size;
                try self.emit(.madd(gpForBytes(pregs[0], bs), gpForBytes(pregs[1], bs), gpForBytes(pregs[2], bs), gpForBytes(pregs[3], bs)));
            },

            .msub => {
                const bs = vf.vregInfo(vops[0].vreg).byte_size;
                try self.emit(.msub(gpForBytes(pregs[0], bs), gpForBytes(pregs[1], bs), gpForBytes(pregs[2], bs), gpForBytes(pregs[3], bs)));
            },

            .mneg => {
                const bs = vf.vregInfo(vops[0].vreg).byte_size;
                const zr: Register = if (bs == 8) .xzr else .wzr;
                try self.emit(.msub(gpForBytes(pregs[0], bs), gpForBytes(pregs[1], bs), gpForBytes(pregs[2], bs), zr));
            },

            .smaddl, .smsubl, .umaddl, .umsubl => {
                const xd = gpX(pregs[0]);
                const wn = gpW(pregs[1]);
                const wm = gpW(pregs[2]);
                const xa: Register = if (vi.payload == 1) .xzr else gpX(pregs[3]);
                try self.emit(switch (op) {
                    .smaddl => .smaddl(xd, wn, wm, xa),
                    .smsubl => .smsubl(xd, wn, wm, xa),
                    .umaddl => .umaddl(xd, wn, wm, xa),
                    .umsubl => .umsubl(xd, wn, wm, xa),
                    else => unreachable,
                });
            },

            .add128, .sub128 => {
                const is_sub = (op == .sub128);
                const lo = gpX(pregs[0]);
                const hi = gpX(pregs[1]);
                const a_lo = gpX(pregs[2]);
                const b_lo = gpX(pregs[3]);
                const a_hi = gpX(pregs[4]);
                const b_hi: Register = if (vi.payload == 1) .xzr else gpX(pregs[5]);
                // ISel emits `lo` as a normal `.def` (not `.early_def`) so regalloc can
                // coalesce `lo` with `a_lo`/`b_lo` for a 2-instruction `ADDS; ADC` / `SUBS; SBC`.
                // Whenever `lo` aliases `a_hi` (or `b_hi` when `payload == 0`), stage `lo` via
                // emitter-private scratch `x17` (`scratchX()`) so the low-limb write cannot
                // clobber an unread high-limb input.
                if (lo.alias == a_hi.alias or (vi.payload == 0 and lo.alias == b_hi.alias)) {
                    try self.emit(if (is_sub)
                        .subs(scratchX(), a_lo, .{ .register = b_lo })
                    else
                        .adds(scratchX(), a_lo, .{ .register = b_lo }));
                    try self.emit(if (is_sub) .sbc(hi, a_hi, b_hi) else .adc(hi, a_hi, b_hi));
                    try self.emit(.orr(lo, .xzr, .{ .register = scratchX() }));
                } else {
                    try self.emit(if (is_sub)
                        .subs(lo, a_lo, .{ .register = b_lo })
                    else
                        .adds(lo, a_lo, .{ .register = b_lo }));
                    try self.emit(if (is_sub) .sbc(hi, a_hi, b_hi) else .adc(hi, a_hi, b_hi));
                }
            },

            .mul_hi_u => {
                try self.emit(.umulh(gpX(pregs[0]), gpX(pregs[1]), gpX(pregs[2])));
            },

            .mul_hi_s => {
                try self.emit(.smulh(gpX(pregs[0]), gpX(pregs[1]), gpX(pregs[2])));
            },

            .div_u, .div_s, .rem_u, .rem_s => {
                const ty: ScalarType = @fromBackingInt(@as(u8, @intCast(vi.payload)));
                const signed = (op == .div_s or op == .rem_s);
                const is_rem = (op == .rem_u or op == .rem_s);
                if (ty == .i64 or ty == .ptr) {
                    const xd = gpX(pregs[0]);
                    const xn = gpX(pregs[1]);
                    const xm = gpX(pregs[2]);
                    if (is_rem) {
                        try self.emit(if (signed) .sdiv(scratchX(), xn, xm) else .udiv(scratchX(), xn, xm));
                        try self.emit(.msub(xd, scratchX(), xm, xn));
                    } else {
                        try self.emit(if (signed) .sdiv(xd, xn, xm) else .udiv(xd, xn, xm));
                    }
                } else {
                    const wd = gpW(pregs[0]);
                    var wn = gpW(pregs[1]);
                    var wm = gpW(pregs[2]);
                    if (isSubword(ty)) {
                        try self.emitNormSubword(raScratchW(), wn, ty, signed);
                        try self.emitNormSubword(scratchW(), wm, ty, signed);
                        wn = raScratchW();
                        wm = scratchW();
                    }
                    if (is_rem) {
                        // Compute quotient in `wd`, then `msub wd, wd, wm, wn` (safe even if `wd == wn` or `wd == wm` when subword normalized;
                        // for 32-bit, use `scratchW()` for quotient so `wd == wn` or `wd == wm` never clobbers!).
                        if (isSubword(ty)) {
                            try self.emit(if (signed) .sdiv(wd, wn, wm) else .udiv(wd, wn, wm));
                            try self.emit(.msub(wd, wd, wm, wn));
                        } else {
                            try self.emit(if (signed) .sdiv(scratchW(), wn, wm) else .udiv(scratchW(), wn, wm));
                            try self.emit(.msub(wd, scratchW(), wm, wn));
                        }
                    } else {
                        try self.emit(if (signed) .sdiv(wd, wn, wm) else .udiv(wd, wn, wm));
                    }
                }
            },

            .bit_and, .bit_or, .bit_xor, .bic, .orn, .eon => {
                const bs = vf.vregInfo(vops[0].vreg).byte_size;
                const sh = a64_isel.unpackShift(vi.payload);
                const d = gpForBytes(pregs[0], bs);
                const n = gpForBytes(pregs[1], bs);
                const m = gpForBytes(pregs[2], bs);
                if (sh.amt != 0) {
                    const enc_sh = toEncShift(sh.op);
                    try self.emit(switch (op) {
                        .bit_and => .@"and"(d, n, .{ .shifted_register_explicit = .{ .register = m, .shift = enc_sh, .amount = sh.amt } }),
                        .bit_or => .orr(d, n, .{ .shifted_register_explicit = .{ .register = m, .shift = enc_sh, .amount = sh.amt } }),
                        .bit_xor => .eor(d, n, .{ .shifted_register_explicit = .{ .register = m, .shift = enc_sh, .amount = sh.amt } }),
                        .bic => .bic(d, n, .{ .shifted_register_explicit = .{ .register = m, .shift = enc_sh, .amount = sh.amt } }),
                        .orn => .orn(d, n, .{ .shifted_register_explicit = .{ .register = m, .shift = enc_sh, .amount = sh.amt } }),
                        .eon => .eon(d, n, .{ .shifted_register_explicit = .{ .register = m, .shift = enc_sh, .amount = sh.amt } }),
                        else => unreachable,
                    });
                } else {
                    try self.emit(switch (op) {
                        .bit_and => .@"and"(d, n, .{ .register = m }),
                        .bit_or => .orr(d, n, .{ .register = m }),
                        .bit_xor => .eor(d, n, .{ .register = m }),
                        .bic => .bic(d, n, .{ .register = m }),
                        .orn => .orn(d, n, .{ .register = m }),
                        .eon => .eon(d, n, .{ .register = m }),
                        else => unreachable,
                    });
                }
            },

            .and_imm, .orr_imm, .eor_imm => {
                const bs = vf.vregInfo(vops[0].vreg).byte_size;
                const d = gpForBytes(pregs[0], bs);
                const n = gpForBytes(pregs[1], bs);
                const bm = toEncBitmask(a64_isel.BitmaskImm.unpack(@truncate(vi.payload)));
                try self.emit(switch (op) {
                    .and_imm => .@"and"(d, n, .{ .immediate = bm }),
                    .orr_imm => .orr(d, n, .{ .immediate = bm }),
                    .eor_imm => .eor(d, n, .{ .immediate = bm }),
                    else => unreachable,
                });
            },

            .ubfx, .sbfx => {
                const bs = vf.vregInfo(vops[0].vreg).byte_size;
                const d = gpForBytes(pregs[0], bs);
                const n = gpForBytes(pregs[1], bs);
                const bm: Instruction.DataProcessingImmediate.Bitmask = .{
                    .immr = @truncate(vi.payload >> 6),
                    .imms = @truncate(vi.payload),
                    .N = if (bs == 8) .doubleword else .word,
                };
                try self.emit(if (op == .ubfx) .ubfm(d, n, bm) else .sbfm(d, n, bm));
            },

            .bfi => {
                const bs = vf.vregInfo(vops[0].vreg).byte_size;
                const d = gpForBytes(pregs[0], bs);
                const dst_in = gpForBytes(pregs[1], bs);
                const src = gpForBytes(pregs[2], bs);
                const zr: Register = if (bs == 8) .xzr else .wzr;
                const bm: Instruction.DataProcessingImmediate.Bitmask = .{
                    .immr = @truncate(vi.payload >> 6),
                    .imms = @truncate(vi.payload),
                    .N = if (bs == 8) .doubleword else .word,
                };
                if (d.alias == dst_in.alias) {
                    try self.emit(.bfm(d, src, bm));
                } else if (d.alias == src.alias) {
                    const tmp = if (bs == 8) scratchX() else scratchW();
                    try self.emit(.orr(tmp, zr, .{ .register = dst_in }));
                    try self.emit(.bfm(tmp, src, bm));
                    try self.emit(.orr(d, zr, .{ .register = tmp }));
                } else {
                    try self.emit(.orr(d, zr, .{ .register = dst_in }));
                    try self.emit(.bfm(d, src, bm));
                }
            },

            .extr => {
                const bs = vf.vregInfo(vops[0].vreg).byte_size;
                try self.emit(.extr(gpForBytes(pregs[0], bs), gpForBytes(pregs[1], bs), gpForBytes(pregs[2], bs), @intCast(vi.payload)));
            },

            .shl_imm => {
                const bs = vf.vregInfo(vops[0].vreg).byte_size;
                const amt: u6 = @intCast(vi.payload);
                const d = gpForBytes(pregs[0], bs);
                const n = gpForBytes(pregs[1], bs);
                if (amt == 0) {
                    if (d.alias != n.alias) {
                        try self.emit(.orr(d, if (bs == 8) .xzr else .wzr, .{ .register = n }));
                    }
                } else if (bs == 8) {
                    try self.emit(.ubfm(d, n, .{ .immr = @intCast((@as(u7, 64) - amt) & 63), .imms = 63 - amt, .N = .doubleword }));
                } else {
                    try self.emit(.ubfm(d, n, .{ .immr = @intCast((@as(u6, 32) - amt) & 31), .imms = 31 - amt, .N = .word }));
                }
            },

            .shr_u_imm => {
                const bs = vf.vregInfo(vops[0].vreg).byte_size;
                const amt: u6 = @intCast(vi.payload);
                const d = gpForBytes(pregs[0], bs);
                const n = gpForBytes(pregs[1], bs);
                if (amt == 0) {
                    if (d.alias != n.alias) {
                        try self.emit(.orr(d, if (bs == 8) .xzr else .wzr, .{ .register = n }));
                    }
                } else if (bs == 8) {
                    try self.emit(.ubfm(d, n, .{ .immr = amt, .imms = 63, .N = .doubleword }));
                } else {
                    try self.emit(.ubfm(d, n, .{ .immr = amt, .imms = 31, .N = .word }));
                }
            },

            .shr_s_imm => {
                const bs = vf.vregInfo(vops[0].vreg).byte_size;
                const amt: u6 = @intCast(vi.payload);
                const d = gpForBytes(pregs[0], bs);
                const n = gpForBytes(pregs[1], bs);
                if (amt == 0) {
                    if (d.alias != n.alias) {
                        try self.emit(.orr(d, if (bs == 8) .xzr else .wzr, .{ .register = n }));
                    }
                } else if (bs == 8) {
                    try self.emit(.sbfm(d, n, .{ .immr = amt, .imms = 63, .N = .doubleword }));
                } else {
                    try self.emit(.sbfm(d, n, .{ .immr = amt, .imms = 31, .N = .word }));
                }
            },

            .rotr_imm => {
                const bs = vf.vregInfo(vops[0].vreg).byte_size;
                const amt: u6 = @intCast(vi.payload);
                const d = gpForBytes(pregs[0], bs);
                const n = gpForBytes(pregs[1], bs);
                if (amt == 0) {
                    if (d.alias != n.alias) {
                        try self.emit(.orr(d, if (bs == 8) .xzr else .wzr, .{ .register = n }));
                    }
                } else {
                    try self.emit(.extr(d, n, n, amt));
                }
            },

            .shl, .shr_u, .shr_s => {
                const ty: ScalarType = @fromBackingInt(@as(u8, @intCast(vi.payload)));
                if (ty == .i64 or ty == .ptr) {
                    const xd = gpX(pregs[0]);
                    const xn = gpX(pregs[1]);
                    const xm = gpX(pregs[2]);
                    try self.emit(switch (op) {
                        .shl => .lslv(xd, xn, xm),
                        .shr_u => .lsrv(xd, xn, xm),
                        .shr_s => .asrv(xd, xn, xm),
                        else => unreachable,
                    });
                } else if (isSubword(ty)) {
                    const wd = gpW(pregs[0]);
                    const wn = gpW(pregs[1]);
                    const wm = gpW(pregs[2]);
                    if (op == .shl) {
                        try self.emit(.lslv(wd, wn, wm));
                    } else if (op == .shr_u) {
                        try self.emitNormSubword(raScratchW(), wn, ty, false);
                        try self.emit(.lsrv(wd, raScratchW(), wm));
                    } else {
                        try self.emitNormSubword(raScratchW(), wn, ty, true);
                        try self.emit(.asrv(wd, raScratchW(), wm));
                    }
                } else {
                    const wd = gpW(pregs[0]);
                    const wn = gpW(pregs[1]);
                    const wm = gpW(pregs[2]);
                    try self.emit(switch (op) {
                        .shl => .lslv(wd, wn, wm),
                        .shr_u => .lsrv(wd, wn, wm),
                        .shr_s => .asrv(wd, wn, wm),
                        else => unreachable,
                    });
                }
            },

            .rotl, .rotr => {
                const ty: ScalarType = @fromBackingInt(@as(u8, @intCast(vi.payload)));
                if (ty == .i64) {
                    const xd = gpX(pregs[0]);
                    const xn = gpX(pregs[1]);
                    const xm = gpX(pregs[2]);
                    if (op == .rotr) {
                        try self.emit(.rorv(xd, xn, xm));
                    } else {
                        try self.emit(.sub(scratchX(), .xzr, .{ .register = xm }));
                        try self.emit(.rorv(xd, xn, scratchX()));
                    }
                } else if (ty == .i32) {
                    const wd = gpW(pregs[0]);
                    const wn = gpW(pregs[1]);
                    const wm = gpW(pregs[2]);
                    if (op == .rotr) {
                        try self.emit(.rorv(wd, wn, wm));
                    } else {
                        try self.emit(.sub(scratchW(), .wzr, .{ .register = wm }));
                        try self.emit(.rorv(wd, wn, scratchW()));
                    }
                } else if (ty == .i8 or ty == .i16) {
                    // Duplicate `v` into `v | (v << width)` inside `w16` so both `rotr` and
                    // `rotl` reduce to a single right shift + mask without re-reading `wn`
                    // (100% safe even when `wd == wn` or `wd == wm`!).
                    const bits: u5 = if (ty == .i8) 8 else 16;
                    const mask_imms: u6 = if (ty == .i8) 2 else 3; // amt & 7 or amt & 15
                    const wd = gpW(pregs[0]);
                    const wn = gpW(pregs[1]);
                    const wm = gpW(pregs[2]);
                    try self.emitNormSubword(raScratchW(), wn, ty, false);
                    try self.emit(.orr(raScratchW(), raScratchW(), .{ .shifted_register = .{
                        .register = raScratchW(),
                        .shift = .{ .lsl = bits },
                    } }));
                    try self.emit(.ubfm(scratchW(), wm, .{ .immr = 0, .imms = mask_imms, .N = .word }));
                    if (op == .rotl) {
                        // rotl(v, amt) == ((v | (v << bits)) >> (bits - (amt & (bits - 1)))) & mask
                        try self.emit(.sub(scratchW(), .wzr, .{ .register = scratchW() }));
                        try self.emit(.add(scratchW(), scratchW(), .{ .immediate = bits }));
                    }
                    try self.emit(.lsrv(wd, raScratchW(), scratchW()));
                    try self.emitNormSubword(wd, wd, ty, false);
                } else return error.Unsupported;
            },

            .clz => {
                const ty: ScalarType = @fromBackingInt(@as(u8, @intCast(vi.payload)));
                if (ty == .i64 or ty == .ptr) {
                    try self.emit(.clz(gpX(pregs[0]), gpX(pregs[1])));
                } else if (ty == .i32) {
                    try self.emit(.clz(gpW(pregs[0]), gpW(pregs[1])));
                } else if (ty == .i16) {
                    try self.emitNormSubword(scratchW(), gpW(pregs[1]), .i16, false);
                    try self.emit(.clz(gpW(pregs[0]), scratchW()));
                    try self.emit(.sub(gpW(pregs[0]), gpW(pregs[0]), .{ .immediate = 16 }));
                } else if (ty == .i8) {
                    try self.emitNormSubword(scratchW(), gpW(pregs[1]), .i8, false);
                    try self.emit(.clz(gpW(pregs[0]), scratchW()));
                    try self.emit(.sub(gpW(pregs[0]), gpW(pregs[0]), .{ .immediate = 24 }));
                } else if (ty == .i1) {
                    // clz(u1 x) == 1 - (x & 1); use scratchW so dst == src is safe.
                    try self.emit(.ubfm(scratchW(), gpW(pregs[1]), .{ .immr = 0, .imms = 0, .N = .word }));
                    try self.emit(.movz(gpW(pregs[0]), 1, .{ .lsl = .@"0" }));
                    try self.emit(.sub(gpW(pregs[0]), gpW(pregs[0]), .{ .register = scratchW() }));
                } else return error.Unsupported;
            },

            .ctz => {
                const ty: ScalarType = @fromBackingInt(@as(u8, @intCast(vi.payload)));
                const rd: u32 = pregs[0].index();
                const rn: u32 = pregs[1].index();
                if (self.isel.opts.has_cssc) {
                    // ARMv8.9 `FEAT_CSSC` single-instruction scalar `CTZ` (replaces `RBIT` + `CLZ`).
                    if (ty == .i64 or ty == .ptr) {
                        try self.emit(@bitCast(@as(u32, 0xdac0_1800) | (rn << 5) | rd));
                        return;
                    } else if (ty == .i32) {
                        try self.emit(@bitCast(@as(u32, 0x5ac0_1800) | (rn << 5) | rd));
                        return;
                    } else if (ty == .i16 or ty == .i8) {
                        try self.emitNormSubword(scratchW(), gpW(pregs[1]), ty, false);
                        try self.emit(.movz(raScratchW(), if (ty == .i8) 0x100 else 1, .{ .lsl = if (ty == .i8) .@"0" else .@"16" }));
                        try self.emit(.orr(scratchW(), scratchW(), .{ .register = raScratchW() }));
                        try self.emit(@bitCast(@as(u32, 0x5ac0_1800) | (@as(u32, 17) << 5) | rd));
                        return;
                    }
                }
                if (ty == .i64 or ty == .ptr) {
                    try self.emit(.rbit(gpX(pregs[0]), gpX(pregs[1])));
                    try self.emit(.clz(gpX(pregs[0]), gpX(pregs[0])));
                } else if (ty == .i32) {
                    try self.emit(.rbit(gpW(pregs[0]), gpW(pregs[1])));
                    try self.emit(.clz(gpW(pregs[0]), gpW(pregs[0])));
                } else if (ty == .i16 or ty == .i8) {
                    // Set sentinel bit at bit 8 or 16 so ctz(0) == 8 or 16!
                    try self.emitNormSubword(scratchW(), gpW(pregs[1]), ty, false);
                    try self.emit(.movz(raScratchW(), if (ty == .i8) 0x100 else 1, .{ .lsl = if (ty == .i8) .@"0" else .@"16" }));
                    try self.emit(.orr(scratchW(), scratchW(), .{ .register = raScratchW() }));
                    try self.emit(.rbit(gpW(pregs[0]), scratchW()));
                    try self.emit(.clz(gpW(pregs[0]), gpW(pregs[0])));
                } else if (ty == .i1) {
                    // ctz(u1 x) == 1 - (x & 1); use scratchW so dst == src is safe.
                    try self.emit(.ubfm(scratchW(), gpW(pregs[1]), .{ .immr = 0, .imms = 0, .N = .word }));
                    try self.emit(.movz(gpW(pregs[0]), 1, .{ .lsl = .@"0" }));
                    try self.emit(.sub(gpW(pregs[0]), gpW(pregs[0]), .{ .register = scratchW() }));
                } else return error.Unsupported;
            },

            .popcnt => {
                const ty: ScalarType = @fromBackingInt(@as(u8, @intCast(vi.payload)));
                if (self.isel.opts.has_cssc) {
                    // ARMv8.9 `FEAT_CSSC` scalar GP `CNT` eliminates GP->NEON->GP cross-domain
                    // stalls (`FMOV` + `CNT.8B` + `ADDV` + `UMOV` -> 1 GP instruction).
                    const rd: u32 = pregs[0].index();
                    const rn: u32 = pregs[1].index();
                    switch (ty) {
                        .i64, .ptr => try self.emit(@bitCast(@as(u32, 0xdac0_1c00) | (rn << 5) | rd)),
                        .i32 => try self.emit(@bitCast(@as(u32, 0x5ac0_1c00) | (rn << 5) | rd)),
                        .i16, .i8, .i1 => {
                            try self.emitNormSubword(scratchW(), gpW(pregs[1]), ty, false);
                            try self.emit(@bitCast(@as(u32, 0x5ac0_1c00) | (@as(u32, 17) << 5) | rd));
                        },
                        else => return error.Unsupported,
                    }
                    return;
                }
                const vtmp = fpAlias(a64_target.emitter_scratch_fp); // v30
                switch (ty) {
                    .i64, .ptr => try self.emit(.fmov(vtmp.d(), .{ .register = gpX(pregs[1]) })),
                    .i32 => {
                        try self.emit(.orr(scratchW(), .wzr, .{ .register = gpW(pregs[1]) }));
                        try self.emit(.fmov(vtmp.d(), .{ .register = scratchX() }));
                    },
                    .i16, .i8, .i1 => {
                        try self.emitNormSubword(scratchW(), gpW(pregs[1]), ty, false);
                        try self.emit(.fmov(vtmp.d(), .{ .register = scratchX() }));
                    },
                    else => return error.Unsupported,
                }
                try self.emit(.cnt(vtmp.@"8b"(), vtmp.@"8b"()));
                try self.emit(.addv(vtmp.b(), vtmp.@"8b"()));
                try self.emit(.umov(gpW(pregs[0]), .{ .alias = vtmp, .format = .{ .element = .{ .size = .byte, .index = 0 } } }));
            },

            .bswap => {
                const ty: ScalarType = @fromBackingInt(@as(u8, @intCast(vi.payload)));
                switch (ty) {
                    .i64, .ptr => try self.emit(.rev(gpX(pregs[0]), gpX(pregs[1]))),
                    .i32 => try self.emit(.rev(gpW(pregs[0]), gpW(pregs[1]))),
                    .i16 => try self.emit(.rev16(gpW(pregs[0]), gpW(pregs[1]))),
                    .i8, .i1 => {
                        if (pregs[0] != pregs[1]) {
                            try self.emit(.orr(gpW(pregs[0]), .wzr, .{ .register = gpW(pregs[1]) }));
                        }
                    },
                    else => return error.Unsupported,
                }
            },

            .bit_reverse => {
                const ty: ScalarType = @fromBackingInt(@as(u8, @intCast(vi.payload)));
                switch (ty) {
                    .i64, .ptr => try self.emit(.rbit(gpX(pregs[0]), gpX(pregs[1]))),
                    .i32 => try self.emit(.rbit(gpW(pregs[0]), gpW(pregs[1]))),
                    .i16 => {
                        try self.emit(.rbit(gpW(pregs[0]), gpW(pregs[1])));
                        try self.emit(.ubfm(gpW(pregs[0]), gpW(pregs[0]), .{ .immr = 16, .imms = 31, .N = .word }));
                    },
                    .i8 => {
                        try self.emit(.rbit(gpW(pregs[0]), gpW(pregs[1])));
                        try self.emit(.ubfm(gpW(pregs[0]), gpW(pregs[0]), .{ .immr = 24, .imms = 31, .N = .word }));
                    },
                    .i1 => try self.emit(.ubfm(gpW(pregs[0]), gpW(pregs[1]), .{ .immr = 0, .imms = 0, .N = .word })),
                    else => return error.Unsupported,
                }
            },

            .neg => {
                const ty: ScalarType = @fromBackingInt(@as(u8, @intCast(vi.payload)));
                const bs = vf.vregInfo(vops[0].vreg).byte_size;
                if (bs == 8) {
                    try self.emit(.sub(gpX(pregs[0]), .xzr, .{ .register = gpX(pregs[1]) }));
                } else {
                    try self.emit(.sub(gpW(pregs[0]), .wzr, .{ .register = gpW(pregs[1]) }));
                    if (ty == .i1) {
                        try self.emit(.ubfm(gpW(pregs[0]), gpW(pregs[0]), .{ .immr = 0, .imms = 0, .N = .word }));
                    }
                }
            },

            .bit_not => {
                const ty: ScalarType = @fromBackingInt(@as(u8, @intCast(vi.payload)));
                const bs = vf.vregInfo(vops[0].vreg).byte_size;
                if (bs == 8) {
                    try self.emit(.orn(gpX(pregs[0]), .xzr, .{ .register = gpX(pregs[1]) }));
                } else {
                    try self.emit(.orn(gpW(pregs[0]), .wzr, .{ .register = gpW(pregs[1]) }));
                    if (ty == .i1) {
                        // Keep `.i1` (`bool`) strictly canonical `0`/`1` so stores and returns never leak `0xfe`.
                        try self.emit(.ubfm(gpW(pregs[0]), gpW(pregs[0]), .{ .immr = 0, .imms = 0, .N = .word }));
                    }
                }
            },

            .abs_gp => {
                // ARMv8.9 `FEAT_CSSC` scalar `ABS Wd/Xd, Wn/Xn` (flag-free single instruction).
                const sf: u32 = if (vf.vregInfo(vops[0].vreg).byte_size == 8) (@as(u32, 1) << 31) else 0;
                const word: u32 = sf | 0x5ac0_2000 | (@as(u32, pregs[1].index()) << 5) | pregs[0].index();
                try self.emit(@bitCast(word));
            },

            .minmax_gp => {
                // ARMv8.9 `FEAT_CSSC` scalar `SMAX`/`UMAX`/`SMIN`/`UMIN Rd, Rn, Rm`.
                const mm: a64_isel.CsscMinMaxOp = @fromBackingInt(@as(u2, @intCast(vi.payload)));
                const sf: u32 = if (vf.vregInfo(vops[0].vreg).byte_size == 8) (@as(u32, 1) << 31) else 0;
                const opc: u32 = switch (mm) {
                    .smax => 0x1ac0_6000,
                    .umax => 0x1ac0_6400,
                    .smin => 0x1ac0_6800,
                    .umin => 0x1ac0_6c00,
                };
                const word: u32 = sf | opc | (@as(u32, pregs[2].index()) << 16) | (@as(u32, pregs[1].index()) << 5) | pregs[0].index();
                try self.emit(@bitCast(word));
            },

            .minmax_gp_imm => {
                // ARMv8.9 `FEAT_CSSC` scalar `SMAX`/`UMAX`/`SMIN`/`UMIN Rd, Rn, #imm8`.
                const mm: a64_isel.CsscMinMaxOp = @fromBackingInt(@as(u2, @intCast(vi.payload >> 8)));
                const imm8: u32 = vi.payload & 0xff;
                const sf: u32 = if (vf.vregInfo(vops[0].vreg).byte_size == 8) (@as(u32, 1) << 31) else 0;
                const opc: u32 = switch (mm) {
                    .smax => 0x11c0_0000,
                    .umax => 0x11c4_0000,
                    .smin => 0x11c8_0000,
                    .umin => 0x11cc_0000,
                };
                const word: u32 = sf | opc | (imm8 << 10) | (@as(u32, pregs[1].index()) << 5) | pregs[0].index();
                try self.emit(@bitCast(word));
            },

            .a64_crc32 => {
                // ARMv8.0-A `FEAT_CRC32` hardware CRC32/CRC32C (`crc32{,c}{b,h,w,x}`).
                const castagnoli = (vi.payload >> 8) != 0;
                const data_ty: ScalarType = @fromBackingInt(@as(u8, @truncate(vi.payload)));
                const rd: u32 = pregs[0].index();
                const rn: u32 = pregs[1].index();
                const rm: u32 = pregs[2].index();
                const base: u32 = switch (data_ty) {
                    .i8 => if (castagnoli) 0x1ac0_5000 else 0x1ac0_4000,
                    .i16 => if (castagnoli) 0x1ac0_5400 else 0x1ac0_4400,
                    .i32 => if (castagnoli) 0x1ac0_5800 else 0x1ac0_4800,
                    .i64 => if (castagnoli) 0x9ac0_5c00 else 0x9ac0_4c00,
                    else => return error.Unsupported,
                };
                try self.emit(@bitCast(base | (rm << 16) | (rn << 5) | rd));
            },

            // Floating point
            .fadd, .fsub, .fmul, .fdiv, .fmin, .fmax => {
                const bs = vf.vregInfo(vops[0].vreg).byte_size;
                const fd = fpForBytes(pregs[0], bs);
                const fn_r = fpForBytes(pregs[1], bs);
                const fm = fpForBytes(pregs[2], bs);
                try self.emit(switch (op) {
                    .fadd => .fadd(fd, fn_r, fm),
                    .fsub => .fsub(fd, fn_r, fm),
                    .fmul => .fmul(fd, fn_r, fm),
                    .fdiv => .fdiv(fd, fn_r, fm),
                    .fmin => .fminnm(fd, fn_r, fm),
                    .fmax => .fmaxnm(fd, fn_r, fm),
                    else => unreachable,
                });
            },

            .fma, .fmsub, .fnmadd, .fnmsub => {
                const bs = vf.vregInfo(vops[0].vreg).byte_size;
                const d = fpForBytes(pregs[0], bs);
                const a = fpForBytes(pregs[1], bs);
                const b = fpForBytes(pregs[2], bs);
                const c = fpForBytes(pregs[3], bs);
                try self.emit(switch (op) {
                    .fma => .fmadd(d, a, b, c),
                    .fmsub => .fmsub(d, a, b, c),
                    .fnmadd => .fnmadd(d, a, b, c),
                    .fnmsub => .fnmsub(d, a, b, c),
                    else => unreachable,
                });
            },

            .fnmul => {
                const bs = vf.vregInfo(vops[0].vreg).byte_size;
                try self.emit(.fnmul(fpForBytes(pregs[0], bs), fpForBytes(pregs[1], bs), fpForBytes(pregs[2], bs)));
            },

            .fneg, .fabs, .fsqrt, .frintm, .frintp, .frintz, .frinta, .frintn => {
                const bs = vf.vregInfo(vops[0].vreg).byte_size;
                const fd = fpForBytes(pregs[0], bs);
                const fn_r = fpForBytes(pregs[1], bs);
                try self.emit(switch (op) {
                    .fneg => .fneg(fd, fn_r),
                    .fabs => .fabs(fd, fn_r),
                    .fsqrt => .fsqrt(fd, fn_r),
                    .frintm => .frintm(fd, fn_r),
                    .frintp => .frintp(fd, fn_r),
                    .frintz => .frintz(fd, fn_r),
                    .frinta => .frinta(fd, fn_r),
                    .frintn => .frintn(fd, fn_r),
                    else => unreachable,
                });
            },

            .icmp => {
                const cp = self.isel.cmps.items[vi.payload];
                try self.emitCmpRegsExt(pregs[1], pregs[2], cp.ty, isSignedCond(cp.cond), cp.shift_op, cp.shift_amt, cp.is_tst);
                try self.emit(.csinc(gpW(pregs[0]), .wzr, .wzr, invertCond(icmpToCond(cp.cond))));
            },

            .icmp_imm => {
                const cp = self.isel.cmp_imms.items[vi.payload];
                try self.emitCmpImmExt(pregs[1], cp.imm, cp.shift12, cp.is_cmn, cp.is_tst, cp.bitmask, cp.ty, isSignedCond(cp.cond));
                try self.emit(.csinc(gpW(pregs[0]), .wzr, .wzr, invertCond(icmpToCond(cp.cond))));
            },

            .icmp_ccmp => {
                const cp = self.isel.ccmps.items[vi.payload];
                _ = try self.emitCcmpSeq(cp, pregs, 1);
                try self.emit(.csinc(gpW(pregs[0]), .wzr, .wzr, invertCond(icmpToCond(cp.cond2))));
            },

            .fcmp => {
                const fp_cmp = self.isel.fcmps.items[vi.payload];
                const bs: u8 = if (fp_cmp.ty == .f32) 4 else 8;
                if (fp_cmp.rhs_zero) {
                    try self.emitFcmpZero(fpForBytes(pregs[1], bs));
                } else {
                    try self.emit(.fcmp(fpForBytes(pregs[1], bs), .{ .register = fpForBytes(pregs[2], bs) }));
                }
                const wd = gpW(pregs[0]);
                switch (fp_cmp.cond) {
                    .oeq => try self.emit(.csinc(wd, .wzr, .wzr, invertCond(.eq))),
                    .one => {
                        try self.emit(.csinc(wd, .wzr, .wzr, invertCond(.mi)));
                        try self.emit(.csinc(wd, wd, .wzr, .le));
                    },
                    .olt => try self.emit(.csinc(wd, .wzr, .wzr, invertCond(.mi))),
                    .ole => try self.emit(.csinc(wd, .wzr, .wzr, invertCond(.ls))),
                    .ogt => try self.emit(.csinc(wd, .wzr, .wzr, invertCond(.gt))),
                    .oge => try self.emit(.csinc(wd, .wzr, .wzr, invertCond(.ge))),
                    .ord => try self.emit(.csinc(wd, .wzr, .wzr, invertCond(.vc))),
                    .ueq => {
                        try self.emit(.csinc(wd, .wzr, .wzr, invertCond(.eq)));
                        try self.emit(.csinc(wd, wd, .wzr, .vc));
                    },
                    .une => try self.emit(.csinc(wd, .wzr, .wzr, invertCond(.ne))),
                    .ult => try self.emit(.csinc(wd, .wzr, .wzr, invertCond(.lt))),
                    .ule => try self.emit(.csinc(wd, .wzr, .wzr, invertCond(.le))),
                    .ugt => try self.emit(.csinc(wd, .wzr, .wzr, invertCond(.hi))),
                    .uge => try self.emit(.csinc(wd, .wzr, .wzr, invertCond(.pl))),
                    .uno => try self.emit(.csinc(wd, .wzr, .wzr, invertCond(.vs))),
                }
            },

            .select => {
                const vinfo = vf.vregInfo(vops[0].vreg);
                try self.emit(.ands(.wzr, gpW(pregs[1]), .{ .immediate = .{ .immr = 0, .imms = 0, .N = .word } }));
                switch (vinfo.class) {
                    .gp => try self.emit(.csel(
                        gpForBytes(pregs[0], vinfo.byte_size),
                        gpForBytes(pregs[2], vinfo.byte_size),
                        gpForBytes(pregs[3], vinfo.byte_size),
                        .ne,
                    )),
                    .fp => try self.emit(.fcsel(
                        fpForBytes(pregs[0], vinfo.byte_size),
                        fpForBytes(pregs[2], vinfo.byte_size),
                        fpForBytes(pregs[3], vinfo.byte_size),
                        .ne,
                    )),
                }
            },

            .select_cmp => {
                const cp = self.isel.cmps.items[vi.payload];
                const vinfo = vf.vregInfo(vops[0].vreg);
                try self.emitCmpRegsExt(pregs[1], pregs[2], cp.ty, isSignedCond(cp.cond), cp.shift_op, cp.shift_amt, cp.is_tst);
                const cc = icmpToCond(cp.cond);
                switch (vinfo.class) {
                    .gp => try self.emit(.csel(
                        gpForBytes(pregs[0], vinfo.byte_size),
                        gpForBytes(pregs[3], vinfo.byte_size),
                        gpForBytes(pregs[4], vinfo.byte_size),
                        cc,
                    )),
                    .fp => try self.emit(.fcsel(
                        fpForBytes(pregs[0], vinfo.byte_size),
                        fpForBytes(pregs[3], vinfo.byte_size),
                        fpForBytes(pregs[4], vinfo.byte_size),
                        cc,
                    )),
                }
            },

            .select_cmp_imm => {
                const cp = self.isel.cmp_imms.items[vi.payload];
                const vinfo = vf.vregInfo(vops[0].vreg);
                try self.emitCmpImmExt(pregs[1], cp.imm, cp.shift12, cp.is_cmn, cp.is_tst, cp.bitmask, cp.ty, isSignedCond(cp.cond));
                const cc = icmpToCond(cp.cond);
                switch (vinfo.class) {
                    .gp => try self.emit(.csel(
                        gpForBytes(pregs[0], vinfo.byte_size),
                        gpForBytes(pregs[2], vinfo.byte_size),
                        gpForBytes(pregs[3], vinfo.byte_size),
                        cc,
                    )),
                    .fp => try self.emit(.fcsel(
                        fpForBytes(pregs[0], vinfo.byte_size),
                        fpForBytes(pregs[2], vinfo.byte_size),
                        fpForBytes(pregs[3], vinfo.byte_size),
                        cc,
                    )),
                }
            },

            .select_ext => {
                const sp = self.isel.select_exts.items[vi.payload];
                const vinfo = vf.vregInfo(vops[0].vreg);
                var op_i: usize = 1;
                switch (sp.cond_kind) {
                    .flag_reg => {
                        try self.emit(.ands(.wzr, gpW(pregs[op_i]), .{ .immediate = .{ .immr = 0, .imms = 0, .N = .word } }));
                        op_i += 1;
                    },
                    .cmp_reg => {
                        try self.emitCmpRegsExt(pregs[op_i], pregs[op_i + 1], sp.cmp_ty, isSignedCond(sp.cond), sp.shift_op, sp.shift_amt, sp.is_tst);
                        op_i += 2;
                    },
                    .cmp_imm => {
                        try self.emitCmpImmExt(pregs[op_i], sp.imm12, sp.shift12, sp.is_cmn, sp.is_tst, sp.bitmask, sp.cmp_ty, isSignedCond(sp.cond));
                        op_i += 1;
                    },
                }
                const cc = icmpToCond(sp.cond);
                switch (vinfo.class) {
                    .gp => {
                        const bs = vinfo.byte_size;
                        const zr: Register = if (bs == 8) .xzr else .wzr;
                        const rd = gpForBytes(pregs[0], bs);
                        const rn = if (sp.t_zero) zr else blk: {
                            const r = gpForBytes(pregs[op_i], bs);
                            op_i += 1;
                            break :blk r;
                        };
                        const rm = if (sp.f_zero) zr else blk: {
                            const r = gpForBytes(pregs[op_i], bs);
                            op_i += 1;
                            break :blk r;
                        };
                        try self.emit(switch (sp.csel_op) {
                            .csel => .csel(rd, rn, rm, cc),
                            .csinc => .csinc(rd, rn, rm, cc),
                            .csinv => .csinv(rd, rn, rm, cc),
                            .csneg => .csneg(rd, rn, rm, cc),
                        });
                    },
                    .fp => try self.emit(.fcsel(
                        fpForBytes(pregs[0], vinfo.byte_size),
                        fpForBytes(pregs[op_i], vinfo.byte_size),
                        fpForBytes(pregs[op_i + 1], vinfo.byte_size),
                        cc,
                    )),
                }
            },

            .select_ccmp => {
                const cp = self.isel.ccmps.items[vi.payload];
                const vinfo = vf.vregInfo(vops[0].vreg);
                const val_idx = try self.emitCcmpSeq(cp, pregs, 1);
                const cc = icmpToCond(cp.cond2);
                switch (vinfo.class) {
                    .gp => try self.emit(.csel(
                        gpForBytes(pregs[0], vinfo.byte_size),
                        gpForBytes(pregs[val_idx], vinfo.byte_size),
                        gpForBytes(pregs[val_idx + 1], vinfo.byte_size),
                        cc,
                    )),
                    .fp => try self.emit(.fcsel(
                        fpForBytes(pregs[0], vinfo.byte_size),
                        fpForBytes(pregs[val_idx], vinfo.byte_size),
                        fpForBytes(pregs[val_idx + 1], vinfo.byte_size),
                        cc,
                    )),
                }
            },

            .zext => {
                const cp = self.isel.casts.items[vi.payload];
                const dst = pregs[0];
                const src = pregs[1];
                switch (cp.src_ty) {
                    .i1 => try self.emit(.ubfm(gpW(dst), gpW(src), .{ .immr = 0, .imms = 0, .N = .word })),
                    .i8 => try self.emit(.ubfm(gpW(dst), gpW(src), .{ .immr = 0, .imms = 7, .N = .word })),
                    .i16 => try self.emit(.ubfm(gpW(dst), gpW(src), .{ .immr = 0, .imms = 15, .N = .word })),
                    .i32 => try self.emit(.orr(gpW(dst), .wzr, .{ .register = gpW(src) })), // 32-bit write zero-extends to 64-bit!
                    else => return error.Unsupported,
                }
            },

            .sext => {
                const cp = self.isel.casts.items[vi.payload];
                const dst = pregs[0];
                const src = pregs[1];
                const dst_64 = (cp.dst_ty == .i64 or cp.dst_ty == .ptr);
                const d = if (dst_64) gpX(dst) else gpW(dst);
                const s = if (dst_64) gpX(src) else gpW(src);
                const n_sz: Register.GeneralSize = if (dst_64) .doubleword else .word;
                switch (cp.src_ty) {
                    .i1 => try self.emit(.sbfm(d, s, .{ .immr = 0, .imms = 0, .N = n_sz })),
                    .i8 => try self.emit(.sbfm(d, s, .{ .immr = 0, .imms = 7, .N = n_sz })),
                    .i16 => try self.emit(.sbfm(d, s, .{ .immr = 0, .imms = 15, .N = n_sz })),
                    .i32 => try self.emit(.sbfm(gpX(dst), gpX(src), .{ .immr = 0, .imms = 31, .N = .doubleword })),
                    else => return error.Unsupported,
                }
            },

            .trunc => {
                const cp = self.isel.casts.items[vi.payload];
                const dst = pregs[0];
                const src = pregs[1];
                if (cp.dst_ty == .i1) {
                    try self.emit(.ubfm(gpW(dst), gpW(src), .{ .immr = 0, .imms = 0, .N = .word }));
                } else if (dst != src) {
                    try self.emit(.orr(gpW(dst), .wzr, .{ .register = gpW(src) }));
                }
            },

            .bitcast => {
                const cp = self.isel.casts.items[vi.payload];
                const dst = pregs[0];
                const src = pregs[1];
                if (cp.src_ty == .f32 and cp.dst_ty == .i32) {
                    try self.emit(.fmov(gpW(dst), .{ .register = fpS(src) }));
                } else if (cp.src_ty == .i32 and cp.dst_ty == .f32) {
                    try self.emit(.fmov(fpS(dst), .{ .register = gpW(src) }));
                } else if (cp.src_ty == .f64 and (cp.dst_ty == .i64 or cp.dst_ty == .ptr)) {
                    try self.emit(.fmov(gpX(dst), .{ .register = fpD(src) }));
                } else if ((cp.src_ty == .i64 or cp.src_ty == .ptr) and cp.dst_ty == .f64) {
                    try self.emit(.fmov(fpD(dst), .{ .register = gpX(src) }));
                } else if (a64_isel.scalarRegClass(cp.src_ty) == .gp and a64_isel.scalarRegClass(cp.dst_ty) == .gp) {
                    if (dst != src) {
                        try self.emit(.orr(gpX(dst), .xzr, .{ .register = gpX(src) }));
                    }
                } else if (cp.src_ty == .v128 and cp.dst_ty == .v128) {
                    try self.emitVMov(dst, src);
                } else if (a64_isel.scalarRegClass(cp.src_ty) == .fp and a64_isel.scalarRegClass(cp.dst_ty) == .fp and cp.src_ty != .v128 and cp.dst_ty != .v128) {
                    if (dst != src) {
                        const bs = a64_isel.scalarByteSize(cp.dst_ty).?;
                        try self.emit(.fmov(fpForBytes(dst, bs), .{ .register = fpForBytes(src, bs) }));
                    }
                } else return error.Unsupported;
            },

            .int_to_float_s, .int_to_float_u => {
                const cp = self.isel.casts.items[vi.payload];
                const signed = (op == .int_to_float_s);
                const fd = if (cp.dst_ty == .f32) fpS(pregs[0]) else fpD(pregs[0]);
                const src_reg: Register = if (cp.src_ty == .i64 or cp.src_ty == .ptr)
                    gpX(pregs[1])
                else if (isSubword(cp.src_ty)) blk: {
                    try self.emitNormSubword(scratchW(), gpW(pregs[1]), cp.src_ty, signed);
                    break :blk scratchW();
                } else gpW(pregs[1]);
                try self.emit(if (signed) .scvtf(fd, src_reg) else .ucvtf(fd, src_reg));
            },

            .float_to_int_s, .float_to_int_u => {
                const cp = self.isel.casts.items[vi.payload];
                const signed = (op == .float_to_int_s);
                const fn_r = if (cp.src_ty == .f32) fpS(pregs[1]) else fpD(pregs[1]);
                const dst_r = if (cp.dst_ty == .i64 or cp.dst_ty == .ptr) gpX(pregs[0]) else gpW(pregs[0]);
                try self.emit(if (signed) .fcvtzs(dst_r, fn_r) else .fcvtzu(dst_r, fn_r));
            },

            .float_cast => {
                const cp = self.isel.casts.items[vi.payload];
                if (cp.src_ty == .f32 and cp.dst_ty == .f64) {
                    try self.emit(.fcvt(fpD(pregs[0]), fpS(pregs[1])));
                } else if (cp.src_ty == .f64 and cp.dst_ty == .f32) {
                    try self.emit(.fcvt(fpS(pregs[0]), fpD(pregs[1])));
                } else if (cp.src_ty == cp.dst_ty) {
                    if (pregs[0] != pregs[1]) {
                        const bs = a64_isel.scalarByteSize(cp.dst_ty).?;
                        try self.emit(.fmov(fpForBytes(pregs[0], bs), .{ .register = fpForBytes(pregs[1], bs) }));
                    }
                } else return error.Unsupported;
            },

            .f16_to_f32 => {
                // Hardware IEEE-754 binary16 -> binary32 via baseline `FCVT Sd, Hn`.
                // When `payload == 1` (fused `vextract(.i16, 0)`), `pregs[1]` already holds
                // the `f16` bits in `Hn` -> single `FCVT Sd, Hn` with zero GP crossing.
                // Otherwise move `Wn` into `Sd` (`FMOV Sd, Wn`, baseline) or `Hd` (`+fullfp16`).
                const rd: u32 = pregs[0].index();
                const rn: u32 = pregs[1].index();
                if (vi.payload == 1) {
                    try self.emit(@bitCast(@as(u32, 0x1ee2_4000) | (rn << 5) | rd)); // fcvt sD, hN
                } else {
                    const fmov_base: u32 = if (self.isel.opts.has_fp16) 0x1ee7_0000 else 0x1e27_0000;
                    try self.emit(@bitCast(fmov_base | (rn << 5) | rd)); // fmov hD/sD, wN
                    try self.emit(@bitCast(@as(u32, 0x1ee2_4000) | (rd << 5) | rd)); // fcvt sD, hD
                }
            },

            .float_to_f16 => {
                // Hardware single-rounding IEEE-754 `f32`/`f64` -> binary16 via `FCVT`.
                // When bit 1 of payload is set, the result stays in an FP `H` register (`FCVT Hd, Sn/Dn`,
                // zeroing `Vd[127:16]`) with zero GP crossing; otherwise move to GP via `FMOV Wd, H30/S30`.
                const rd: u32 = pregs[0].index();
                const rn: u32 = pregs[1].index();
                const is_f64 = (vi.payload & 1) != 0;
                const is_fp_dst = (vi.payload & 2) != 0;
                const fcvt_base: u32 = if (is_f64) 0x1e63_c000 else 0x1e23_c000; // fcvt hD, dN / sN
                if (is_fp_dst) {
                    try self.emit(@bitCast(fcvt_base | (rn << 5) | rd));
                } else {
                    const vtmp: u32 = a64_target.emitter_scratch_fp.index(); // 30
                    const fmov_base: u32 = if (self.isel.opts.has_fp16) 0x1ee6_0000 else 0x1e26_0000; // fmov wD, h30 / s30
                    try self.emit(@bitCast(fcvt_base | (rn << 5) | vtmp));
                    try self.emit(@bitCast(fmov_base | (vtmp << 5) | rd));
                }
            },

            .call_direct => {
                const cp = self.isel.calls.items[vi.payload];
                switch (cp.sym_kind) {
                    .nav => {
                        try self.nav_relocs_fwd.append(self.gpa, .{
                            .fwd_idx = @intCast(self.body_fwd.items.len),
                            .nav = @fromBackingInt(cp.sym_id),
                        });
                    },
                    .extern_sym => {
                        if (cp.sym_id >= self.ssa_func.extern_syms.items.len) return error.Unsupported;
                        try self.global_relocs_fwd.append(self.gpa, .{
                            .fwd_idx = @intCast(self.body_fwd.items.len),
                            .name = self.ssa_func.extern_syms.items[cp.sym_id].ptr,
                        });
                    },
                    else => return error.Unsupported,
                }
                try self.emit(.bl(0));
            },

            .tls_addr => {
                // Darwin Mach-O ARM64 TLV descriptor resolution sequence:
                //   adrp x0, sym@TLVPPAGE
                //   ldr  x0, [x0, sym@TLVPPAGEOFF]
                //   ldr  x16, [x0]
                //   blr  x16
                // `Mir.emit` emits `ARM64_RELOC_TLVP_LOAD_PAGE21`/`PAGEOFF12` for threadlocal
                // navs on multi-threaded Mach-O. `Atom.zig` rewrites the `ldr` to `add` for
                // local descriptors or keeps `ldr` for extern `__thread_ptrs` entries.
                assert(pregs[0].index() == 0);
                const sym = self.isel.syms.items[vi.payload];
                if (sym.kind != .nav) return error.Unsupported;
                const nav: InternPool.Nav.Index = @fromBackingInt(sym.id);
                try self.nav_relocs_fwd.append(self.gpa, .{
                    .fwd_idx = @intCast(self.body_fwd.items.len),
                    .nav = nav,
                });
                try self.emit(.adrp(.x0, 0));
                try self.nav_relocs_fwd.append(self.gpa, .{
                    .fwd_idx = @intCast(self.body_fwd.items.len),
                    .nav = nav,
                });
                try self.emit(.ldr(.x0, .{ .unsigned_offset = .{ .base = .x0, .offset = 0 } }));
                try self.emit(.ldr(.x16, .{ .unsigned_offset = .{ .base = .x0, .offset = 0 } }));
                try self.emit(.blr(.x16));
            },

            .call_indirect => {
                try self.emit(.blr(gpX(pregs[0])));
            },

            .jmp => {
                const target_mb = self.resolveTarget(mblk.succs.items[0].target);
                if (next_mb == null or next_mb.? != target_mb) {
                    try self.emitBranch(.b, .al, .xzr, .{ .block = target_mb });
                }
            },

            .br_if => {
                const then_bb = self.resolveTarget(mblk.succs.items[0].target);
                const else_bb = self.resolveTarget(mblk.succs.items[1].target);
                // Single-instruction `TBZ`/`TBNZ wCond, #0, label` tests bit 0 directly
                // (ignoring upper bits, with ±32 KiB `i16` relaxation in `patchBranches`).
                const cond_w = gpW(pregs[0]);
                if (next_mb != null and next_mb.? == then_bb) {
                    try self.emitTbzBranch(false, cond_w, 0, .{ .block = else_bb });
                } else if (next_mb != null and next_mb.? == else_bb) {
                    try self.emitTbzBranch(true, cond_w, 0, .{ .block = then_bb });
                } else {
                    try self.emitTbzBranch(true, cond_w, 0, .{ .block = then_bb });
                    try self.emitBranch(.b, .al, .xzr, .{ .block = else_bb });
                }
            },

            .br_tbz => {
                const bp = self.isel.br_tbz_ops.items[vi.payload];
                const then_bb = self.resolveTarget(mblk.succs.items[0].target);
                const else_bb = self.resolveTarget(mblk.succs.items[1].target);
                const reg = if (bp.bit >= 32) gpX(pregs[0]) else gpW(pregs[0]);
                if (next_mb != null and next_mb.? == then_bb) {
                    try self.emitTbzBranch(!bp.branch_if_set, reg, bp.bit, .{ .block = else_bb });
                } else if (next_mb != null and next_mb.? == else_bb) {
                    try self.emitTbzBranch(bp.branch_if_set, reg, bp.bit, .{ .block = then_bb });
                } else {
                    try self.emitTbzBranch(bp.branch_if_set, reg, bp.bit, .{ .block = then_bb });
                    try self.emitBranch(.b, .al, .xzr, .{ .block = else_bb });
                }
            },

            .br_cmp => {
                const bp = self.isel.br_cmps.items[vi.payload];
                const then_bb = self.resolveTarget(mblk.succs.items[0].target);
                const else_bb = self.resolveTarget(mblk.succs.items[1].target);
                try self.emitCmpRegsExt(pregs[0], pregs[1], bp.ty, isSignedCond(bp.cond), bp.shift_op, bp.shift_amt, bp.is_tst);
                const cc = icmpToCond(bp.cond);
                if (next_mb != null and next_mb.? == then_bb) {
                    try self.emitBranch(.b_cond, invertCond(cc), .xzr, .{ .block = else_bb });
                } else if (next_mb != null and next_mb.? == else_bb) {
                    try self.emitBranch(.b_cond, cc, .xzr, .{ .block = then_bb });
                } else {
                    try self.emitBranch(.b_cond, cc, .xzr, .{ .block = then_bb });
                    try self.emitBranch(.b, .al, .xzr, .{ .block = else_bb });
                }
            },

            .br_cmp_imm => {
                const bp = self.isel.br_cmp_imms.items[vi.payload];
                const then_bb = self.resolveTarget(mblk.succs.items[0].target);
                const else_bb = self.resolveTarget(mblk.succs.items[1].target);
                // Fast `cbz`/`cbnz` when comparing 32/64-bit value against 0 for `eq`/`ne`!
                if (!bp.is_tst and !bp.is_cmn and !bp.shift12 and bp.imm == 0 and (bp.cond == .eq or bp.cond == .ne) and !isSubword(bp.ty)) {
                    const reg = gpForType(pregs[0], bp.ty);
                    const is_eq = (bp.cond == .eq);
                    if (next_mb != null and next_mb.? == then_bb) {
                        try self.emitBranch(if (is_eq) .cbnz else .cbz, .al, reg, .{ .block = else_bb });
                    } else if (next_mb != null and next_mb.? == else_bb) {
                        try self.emitBranch(if (is_eq) .cbz else .cbnz, .al, reg, .{ .block = then_bb });
                    } else {
                        try self.emitBranch(if (is_eq) .cbz else .cbnz, .al, reg, .{ .block = then_bb });
                        try self.emitBranch(.b, .al, .xzr, .{ .block = else_bb });
                    }
                    return;
                }
                try self.emitCmpImmExt(pregs[0], bp.imm, bp.shift12, bp.is_cmn, bp.is_tst, bp.bitmask, bp.ty, isSignedCond(bp.cond));
                const cc = icmpToCond(bp.cond);
                if (next_mb != null and next_mb.? == then_bb) {
                    try self.emitBranch(.b_cond, invertCond(cc), .xzr, .{ .block = else_bb });
                } else if (next_mb != null and next_mb.? == else_bb) {
                    try self.emitBranch(.b_cond, cc, .xzr, .{ .block = then_bb });
                } else {
                    try self.emitBranch(.b_cond, cc, .xzr, .{ .block = then_bb });
                    try self.emitBranch(.b, .al, .xzr, .{ .block = else_bb });
                }
            },

            .br_ccmp => {
                const bp = self.isel.br_ccmps.items[vi.payload];
                const then_bb = self.resolveTarget(mblk.succs.items[0].target);
                const else_bb = self.resolveTarget(mblk.succs.items[1].target);
                _ = try self.emitCcmpSeq(bp.ccmp, pregs, 0);
                const cc = icmpToCond(bp.ccmp.cond2);
                if (next_mb != null and next_mb.? == then_bb) {
                    try self.emitBranch(.b_cond, invertCond(cc), .xzr, .{ .block = else_bb });
                } else if (next_mb != null and next_mb.? == else_bb) {
                    try self.emitBranch(.b_cond, cc, .xzr, .{ .block = then_bb });
                } else {
                    try self.emitBranch(.b_cond, cc, .xzr, .{ .block = then_bb });
                    try self.emitBranch(.b, .al, .xzr, .{ .block = else_bb });
                }
            },

            .br_fcmp => {
                const bp = self.isel.br_fcmps.items[vi.payload];
                const then_bb = self.resolveTarget(mblk.succs.items[0].target);
                const else_bb = self.resolveTarget(mblk.succs.items[1].target);
                const bs: u8 = if (bp.ty == .f32) 4 else 8;
                if (bp.rhs_zero) {
                    try self.emitFcmpZero(fpForBytes(pregs[0], bs));
                } else {
                    try self.emit(.fcmp(fpForBytes(pregs[0], bs), .{ .register = fpForBytes(pregs[1], bs) }));
                }
                switch (bp.cond) {
                    .one => {
                        try self.emitBranch(.b_cond, .mi, .xzr, .{ .block = then_bb });
                        try self.emitBranch(.b_cond, .gt, .xzr, .{ .block = then_bb });
                        if (next_mb == null or next_mb.? != else_bb) {
                            try self.emitBranch(.b, .al, .xzr, .{ .block = else_bb });
                        }
                    },
                    .ueq => {
                        try self.emitBranch(.b_cond, .eq, .xzr, .{ .block = then_bb });
                        try self.emitBranch(.b_cond, .vs, .xzr, .{ .block = then_bb });
                        if (next_mb == null or next_mb.? != else_bb) {
                            try self.emitBranch(.b, .al, .xzr, .{ .block = else_bb });
                        }
                    },
                    else => {
                        const cc: ConditionCode = switch (bp.cond) {
                            .oeq => .eq,
                            .olt => .mi,
                            .ole => .ls,
                            .ogt => .gt,
                            .oge => .ge,
                            .ord => .vc,
                            .une => .ne,
                            .ult => .lt,
                            .ule => .le,
                            .ugt => .hi,
                            .uge => .pl,
                            .uno => .vs,
                            .one, .ueq => unreachable,
                        };
                        if (next_mb != null and next_mb.? == then_bb) {
                            try self.emitBranch(.b_cond, invertCond(cc), .xzr, .{ .block = else_bb });
                        } else if (next_mb != null and next_mb.? == else_bb) {
                            try self.emitBranch(.b_cond, cc, .xzr, .{ .block = then_bb });
                        } else {
                            try self.emitBranch(.b_cond, cc, .xzr, .{ .block = then_bb });
                            try self.emitBranch(.b, .al, .xzr, .{ .block = else_bb });
                        }
                    },
                }
            },

            .br_table => {
                const bt = self.isel.br_tables.items[vi.payload];
                const cases = self.isel.br_table_cases.items[bt.cases_start .. bt.cases_start + bt.cases_len];
                const default_bb = self.resolveTarget(mblk.succs.items[0].target);
                const is_64 = (bt.ty == .i64 or bt.ty == .ptr);

                // Emit an O(1) PC-relative jump table when `cases.len >= 4` and the value
                // range is dense (`table_len <= 1024` and density >= 50% or `table_len <= 16`).
                if (cases.len >= 4) blk_jt: {
                    var min_v: u64 = std.math.maxInt(u64);
                    var max_v: u64 = 0;
                    var covered: u64 = 0;
                    for (cases) |c| {
                        if (c.lo < min_v) min_v = c.lo;
                        if (c.hi > max_v) max_v = c.hi;
                        covered +|= (c.hi - c.lo) +| 1;
                    }
                    const span = max_v - min_v;
                    if (span >= 1024) break :blk_jt;
                    const table_len: u32 = @intCast(span + 1);
                    if (table_len > 1024 or (table_len > 16 and table_len > covered * 2)) break :blk_jt;

                    // Stage normalized, zero-extended index into `x17`/`w17` (leaves `x16` free for `ADR`).
                    const idx_r: Register = if (is_64) blk: {
                        try self.emit(.orr(scratchX(), .xzr, .{ .register = gpX(pregs[0]) }));
                        break :blk scratchX();
                    } else blk: {
                        try self.emitNormSubword(scratchW(), gpW(pregs[0]), bt.ty, false);
                        break :blk scratchW();
                    };
                    if (min_v != 0) {
                        if (min_v <= 4095) {
                            try self.emit(.sub(idx_r, idx_r, .{ .immediate = @intCast(min_v) }));
                        } else {
                            const tmp_min = if (is_64) raScratchX() else raScratchW();
                            try emitMovImmTo(&self.body_fwd, self.gpa, tmp_min, min_v);
                            try self.emit(.sub(idx_r, idx_r, .{ .register = tmp_min }));
                        }
                    }
                    const zr: Register = if (is_64) .xzr else .wzr;
                    try self.emit(.subs(zr, idx_r, .{ .immediate = @intCast(table_len) }));
                    try self.emitBranch(.b_cond, .hs, .xzr, .{ .block = default_bb });
                    // `ADR` (+0), `LDRSW` (+4), `ADD` (+8), `BR` (+12), `table[0]` (+16).
                    try self.emit(.adr(raScratchX(), 16));
                    try self.emit(.{ .load_store = .{ .register_register_offset = .{ .integer = .{ .ldrsw = .{
                        .Rt = scratchX().alias.encode(.{}),
                        .Rn = raScratchX().alias.encode(.{ .sp = true }),
                        .S = true,
                        .option = .lsl,
                        .Rm = scratchX().alias.encode(.{}),
                    } } } } });
                    try self.emit(.add(raScratchX(), raScratchX(), .{ .register = scratchX() }));
                    try self.emit(.br(raScratchX()));

                    const table_start_idx: u32 = @intCast(self.body_fwd.items.len);
                    const entries_start: u32 = @intCast(self.jump_table_targets.items.len);
                    try self.jump_table_targets.appendNTimes(self.gpa, default_bb, table_len);
                    try self.body_fwd.appendNTimes(self.gpa, .nop(), table_len);
                    for (cases, 0..) |c, ci| {
                        const target_mb = self.resolveTarget(mblk.succs.items[1 + ci].target);
                        var v: u64 = c.lo;
                        while (true) : (v += 1) {
                            const slot: usize = @intCast(v - min_v);
                            self.jump_table_targets.items[entries_start + slot] = target_mb;
                            if (v == c.hi) break;
                        }
                    }
                    try self.jump_tables.append(self.gpa, .{
                        .table_start_idx = table_start_idx,
                        .entries_start = entries_start,
                        .entries_len = table_len,
                    });
                    return;
                }

                // Compact linear `SUBS`+`B.EQ` cascade for `< 4` cases or sparse tables.
                // Normalize value into `raScratch` (`x16`/`w16`) so sub-word upper bits are clean.
                const val_reg: Register = if (is_64) blk: {
                    try self.emit(.orr(raScratchX(), .xzr, .{ .register = gpX(pregs[0]) }));
                    break :blk raScratchX();
                } else blk: {
                    try self.emitNormSubword(raScratchW(), gpW(pregs[0]), bt.ty, false);
                    break :blk raScratchW();
                };
                const zr: Register = if (is_64) .xzr else .wzr;
                const tmp: Register = if (is_64) scratchX() else scratchW();

                for (cases, 0..) |c, ci| {
                    const target_mb = self.resolveTarget(mblk.succs.items[1 + ci].target);
                    if (c.lo == c.hi) {
                        if (c.lo <= 4095) {
                            try self.emit(.subs(zr, val_reg, .{ .immediate = @intCast(c.lo) }));
                        } else {
                            try emitMovImmTo(&self.body_fwd, self.gpa, tmp, c.lo);
                            try self.emit(.subs(zr, val_reg, .{ .register = tmp }));
                        }
                        try self.emitBranch(.b_cond, .eq, .xzr, .{ .block = target_mb });
                    } else {
                        const span = c.hi - c.lo;
                        if (c.lo <= 4095) {
                            try self.emit(.sub(tmp, val_reg, .{ .immediate = @intCast(c.lo) }));
                        } else {
                            try emitMovImmTo(&self.body_fwd, self.gpa, tmp, c.lo);
                            try self.emit(.sub(tmp, val_reg, .{ .register = tmp }));
                        }
                        if (span <= 4095) {
                            try self.emit(.subs(zr, tmp, .{ .immediate = @intCast(span) }));
                            try self.emitBranch(.b_cond, .ls, .xzr, .{ .block = target_mb });
                        } else {
                            try emitMovImmTo(&self.body_fwd, self.gpa, tmp, c.lo);
                            try self.emit(.subs(zr, val_reg, .{ .register = tmp }));
                            const skip_idx = self.body_fwd.items.len;
                            try self.emit(.nop());
                            try emitMovImmTo(&self.body_fwd, self.gpa, tmp, c.hi);
                            try self.emit(.subs(zr, val_reg, .{ .register = tmp }));
                            try self.emitBranch(.b_cond, .ls, .xzr, .{ .block = target_mb });
                            const skip_delta: i21 = @intCast((self.body_fwd.items.len - skip_idx) * 4);
                            self.body_fwd.items[skip_idx] = .@"b."(.lo, skip_delta);
                        }
                    }
                }
                if (next_mb == null or next_mb.? != default_bb) {
                    try self.emitBranch(.b, .al, .xzr, .{ .block = default_bb });
                }
            },

            .ret => {
                // Return values are already in fixed ABI regs (`x0`/`x1` or `v0`/`v1`).
                // If this is the last block, fall straight through into `epilogue`; otherwise branch to it.
                if (!is_last_block) {
                    try self.emitBranch(.b, .al, .xzr, .epilogue);
                }
            },

            .trap => {
                try self.emit(.brk(0x1));
            },

            .asm_barrier => {
                // Pure compiler value/memory barrier (`mem.doNotOptimizeAway`): regalloc
                // keeps the operand live in a register; zero machine instructions needed,
                // but `last_pairable` must be invalidated so adjacent loads/stores are
                // never coalesced or reordered across the barrier.
                self.last_pairable = null;
            },

            .a64_isb => {
                // `isb sy` (ARMv8-A C6.2.111: 0xd5033fdf) from `std.atomic.spinLoopHint()`.
                try self.emit(@bitCast(@as(u32, 0xd5033fdf)));
            },

            .a64_xpaclri => {
                // `hint #7` (`xpaclri`, 0xd50320ff) operates exclusively on `lr` (`x30`).
                // Save/restore `x30` via emitter-private scratch `x17` (`ip1`) so live `lr`
                // and all allocatable registers remain untouched.
                const dst = gpX(pregs[0]);
                const src = gpX(pregs[1]);
                const scratch = gpX(a64_target.emitter_scratch_gp);
                try self.emit(.orr(scratch, .xzr, .{ .register = .lr }));
                try self.emit(.orr(.lr, .xzr, .{ .register = src }));
                try self.emit(@bitCast(@as(u32, 0xd50320ff))); // hint #7 (xpaclri)
                try self.emit(.orr(dst, .xzr, .{ .register = .lr }));
                try self.emit(.orr(.lr, .xzr, .{ .register = scratch }));
            },

            .a64_capture_context => {
                // Snapshot `x0..x30`, `sp`, and `pc` into `std.debug.cpu_context.Aarch64`.
                // `base` is an allocatable GP register (never `x17`), so using `x17` as
                // the temporary for `sp`/`pc` after storing `x16, x17` preserves all state.
                const base = gpX(pregs[0]);
                const scratch = gpX(a64_target.emitter_scratch_gp);
                var reg_idx: u6 = 0;
                while (reg_idx < 30) : (reg_idx += 2) {
                    try self.emit(.stp(
                        gpX(PhysReg.fromIndex(reg_idx)),
                        gpX(PhysReg.fromIndex(reg_idx + 1)),
                        .{ .signed_offset = .{ .base = base, .offset = @intCast(@as(u32, reg_idx) * 8) } },
                    ));
                }
                try self.emit(.str(.lr, .{ .unsigned_offset = .{ .base = base, .offset = 0x0f0 } }));
                try self.emit(@bitCast(@as(u32, 0x910003f1))); // add x17, sp, #0 (mov x17, sp)
                try self.emit(.str(scratch, .{ .unsigned_offset = .{ .base = base, .offset = 0x0f8 } }));
                try self.emit(@bitCast(@as(u32, 0x10000011))); // adr x17, #0
                try self.emit(.str(scratch, .{ .unsigned_offset = .{ .base = base, .offset = 0x100 } }));
            },

            .a64_sha256su0, .a64_aese, .a64_aesd => {
                // ARMv8-A 2-operand read-modify-write crypto encodings (verified via llvm-mc -mattr=+sha2,+aes):
                // - sha256su0 vD.4s, vN.4s:  0x5e282800 | (rn << 5) | rd
                // - aese      vD.16b, vN.16b: 0x4e284800 | (rn << 5) | rd
                // - aesd      vD.16b, vN.16b: 0x4e285800 | (rn << 5) | rd
                // Use emitter scratch FP `v30` when `dst == src_b` so writing `a` cannot clobber `b`.
                const base_word: u32 = switch (op) {
                    .a64_sha256su0 => 0x5e282800,
                    .a64_aese => 0x4e284800,
                    .a64_aesd => 0x4e285800,
                    else => unreachable,
                };
                const dst = pregs[0];
                const src_a = pregs[1];
                const src_b = pregs[2];
                const dst_a = fpAlias(dst);
                const va = fpAlias(src_a);
                if (dst.index() == src_b.index()) {
                    const tmp = a64_target.emitter_scratch_fp;
                    const tmp_a = fpAlias(tmp);
                    try self.emit(.orr(tmp_a.@"16b"(), va.@"16b"(), .{ .register = va.@"16b"() }));
                    const word: u32 = base_word | (@as(u32, src_b.index()) << 5) | tmp.index();
                    try self.emit(@bitCast(word));
                    try self.emit(.orr(dst_a.@"16b"(), tmp_a.@"16b"(), .{ .register = tmp_a.@"16b"() }));
                } else {
                    if (dst.index() != src_a.index()) {
                        try self.emit(.orr(dst_a.@"16b"(), va.@"16b"(), .{ .register = va.@"16b"() }));
                    }
                    const word: u32 = base_word | (@as(u32, src_b.index()) << 5) | dst.index();
                    try self.emit(@bitCast(word));
                }
            },

            .a64_aesmc, .a64_aesimc => {
                // Pure unary ARMv8-A AES MixColumns encodings (verified via llvm-mc -mattr=+aes):
                // - aesmc  vD.16b, vN.16b: 0x4e286800 | (rn << 5) | rd
                // - aesimc vD.16b, vN.16b: 0x4e287800 | (rn << 5) | rd
                const base_word: u32 = if (op == .a64_aesmc) 0x4e286800 else 0x4e287800;
                const dst = pregs[0];
                const src = pregs[1];
                const word: u32 = base_word | (@as(u32, src.index()) << 5) | dst.index();
                try self.emit(@bitCast(word));
            },

            .a64_pmull, .a64_pmull2, .a64_tbl, .a64_ext12 => {
                // Pure 3-register ARMv8-A NEON/crypto encodings (verified via llvm-mc -mattr=+aes):
                // - pmull  vD.1q, vN.1d, vM.1d:       0x0ee0e000 | (rm << 16) | (rn << 5) | rd
                // - pmull2 vD.1q, vN.2d, vM.2d:       0x4ee0e000 | (rm << 16) | (rn << 5) | rd
                // - tbl    vD.16b, {vN.16b}, vM.16b:  0x4e000000 | (rm << 16) | (rn << 5) | rd
                // - ext    vD.16b, vN.16b, vM.16b, #12: 0x6e006000 | (rm << 16) | (rn << 5) | rd
                const base_word: u32 = switch (op) {
                    .a64_pmull => 0x0ee0e000,
                    .a64_pmull2 => 0x4ee0e000,
                    .a64_tbl => 0x4e000000,
                    .a64_ext12 => 0x6e006000,
                    else => unreachable,
                };
                const dst = pregs[0];
                const src_a = pregs[1];
                const src_b = pregs[2];
                const word: u32 = base_word | (@as(u32, src_b.index()) << 16) | (@as(u32, src_a.index()) << 5) | dst.index();
                try self.emit(@bitCast(word));
            },

            .a64_sha256su1, .a64_sha256h, .a64_sha256h2 => {
                // ARMv8-A SHA-256 3-operand crypto encodings (verified via llvm-mc -mattr=+sha2):
                // - sha256su1 vD.4s, vN.4s, vM.4s: 0x5e006000 | (rm << 16) | (rn << 5) | rd
                // - sha256h   qD, qN, vM.4s:       0x5e004000 | (rm << 16) | (rn << 5) | rd
                // - sha256h2  qD, qN, vM.4s:       0x5e005000 | (rm << 16) | (rn << 5) | rd
                const base_word: u32 = switch (op) {
                    .a64_sha256su1 => 0x5e006000,
                    .a64_sha256h => 0x5e004000,
                    .a64_sha256h2 => 0x5e005000,
                    else => unreachable,
                };
                const dst = pregs[0];
                const src_a = pregs[1];
                const src_b = pregs[2];
                const src_c = pregs[3];
                const dst_a = fpAlias(dst);
                const va = fpAlias(src_a);
                if (dst.index() == src_b.index() or dst.index() == src_c.index()) {
                    const tmp = a64_target.emitter_scratch_fp;
                    const tmp_a = fpAlias(tmp);
                    try self.emit(.orr(tmp_a.@"16b"(), va.@"16b"(), .{ .register = va.@"16b"() }));
                    const word: u32 = base_word | (@as(u32, src_c.index()) << 16) | (@as(u32, src_b.index()) << 5) | tmp.index();
                    try self.emit(@bitCast(word));
                    try self.emit(.orr(dst_a.@"16b"(), tmp_a.@"16b"(), .{ .register = tmp_a.@"16b"() }));
                } else {
                    if (dst.index() != src_a.index()) {
                        try self.emit(.orr(dst_a.@"16b"(), va.@"16b"(), .{ .register = va.@"16b"() }));
                    }
                    const word: u32 = base_word | (@as(u32, src_c.index()) << 16) | (@as(u32, src_b.index()) << 5) | dst.index();
                    try self.emit(@bitCast(word));
                }
            },

            // ----------------------------------------------------------------
            // NEON 128-bit vector operations (`v128`)
            // ----------------------------------------------------------------

            .vsplat => {
                const elem: ir.VecElem = @fromBackingInt(@as(u8, @intCast(vi.payload)));
                const dst = fpAlias(pregs[0]);
                const src = pregs[1];
                switch (elem) {
                    .i8 => try self.emit(.dup(dst.@"16b"(), gpW(src))),
                    .i16 => try self.emit(.dup(dst.@"8h"(), gpW(src))),
                    .i32 => try self.emit(.dup(dst.@"4s"(), gpW(src))),
                    .i64 => try self.emit(.dup(dst.@"2d"(), gpX(src))),
                    .f32 => try self.emit(.dup(dst.@"4s"(), .{ .alias = fpAlias(src), .format = .{ .element = .{ .size = .single, .index = 0 } } })),
                    .f64 => try self.emit(.dup(dst.@"2d"(), .{ .alias = fpAlias(src), .format = .{ .element = .{ .size = .double, .index = 0 } } })),
                }
            },

            .vbin => {
                const vop: ir.VecBinOp = @fromBackingInt(@as(u8, @intCast(vi.payload >> 8)));
                const elem: ir.VecElem = @fromBackingInt(@as(u8, @intCast(vi.payload & 0xff)));
                const dst = pregs[0];
                const lhs = pregs[1];
                const rhs = pregs[2];
                const sz = vecElemSize(elem);
                const is_fp = (elem == .f32 or elem == .f64);
                const is_f64 = (elem == .f64);
                switch (vop) {
                    .add => try self.emit(if (is_fp)
                        neonFpThreeSame(0x4e20_d400, is_f64, dst, lhs, rhs)
                    else
                        neonIntThreeSame(0x4e20_8400, sz, dst, lhs, rhs)),
                    .sub => try self.emit(if (is_fp)
                        neonFpThreeSame(0x4ea0_d400, is_f64, dst, lhs, rhs)
                    else
                        neonIntThreeSame(0x6e20_8400, sz, dst, lhs, rhs)),
                    .mul => {
                        if (is_fp) {
                            try self.emit(neonFpThreeSame(0x6e20_dc00, is_f64, dst, lhs, rhs));
                        } else if (elem != .i64) {
                            try self.emit(neonIntThreeSame(0x4e20_9c00, sz, dst, lhs, rhs));
                        } else return error.Unsupported;
                    },
                    .bit_and => try self.emit(.@"and"(fpV16B(dst), fpV16B(lhs), .{ .register = fpV16B(rhs) })),
                    .bit_or => try self.emit(.orr(fpV16B(dst), fpV16B(lhs), .{ .register = fpV16B(rhs) })),
                    .bit_xor => try self.emit(.eor(fpV16B(dst), fpV16B(lhs), .{ .register = fpV16B(rhs) })),
                    .sadd_sat => {
                        if (is_fp) return error.Unsupported;
                        try self.emit(neonIntThreeSame(0x4e20_0c00, sz, dst, lhs, rhs)); // sqadd
                    },
                    .ssub_sat => {
                        if (is_fp) return error.Unsupported;
                        try self.emit(neonIntThreeSame(0x4e20_2c00, sz, dst, lhs, rhs)); // sqsub
                    },
                    .smin, .smax, .umin, .umax => {
                        if (is_fp) return error.Unsupported;
                        if (elem != .i64) {
                            const base: u32 = switch (vop) {
                                .smax => 0x4e20_6400,
                                .smin => 0x4e20_6c00,
                                .umax => 0x6e20_6400,
                                .umin => 0x6e20_6c00,
                                else => unreachable,
                            };
                            try self.emit(neonIntThreeSame(base, sz, dst, lhs, rhs));
                        } else {
                            // NEON lacks `SMIN`/`SMAX`/`UMIN`/`UMAX v.2d`; write directly into
                            // `dst` when disjoint from `lhs`/`rhs` (saving an `orr`), else stage in `v30`.
                            const cmp_dst = if (dst != lhs and dst != rhs) dst else a64_target.emitter_scratch_fp;
                            const cmp_inst = switch (vop) {
                                .smin => neonIntThreeSame(0x4e20_3400, 3, cmp_dst, rhs, lhs), // cmgt rhs, lhs
                                .smax => neonIntThreeSame(0x4e20_3400, 3, cmp_dst, lhs, rhs), // cmgt lhs, rhs
                                .umin => neonIntThreeSame(0x6e20_3400, 3, cmp_dst, rhs, lhs), // cmhi rhs, lhs
                                .umax => neonIntThreeSame(0x6e20_3400, 3, cmp_dst, lhs, rhs), // cmhi lhs, rhs
                                else => unreachable,
                            };
                            try self.emit(cmp_inst);
                            try self.emit(.bsl(fpV16B(cmp_dst), fpV16B(lhs), fpV16B(rhs)));
                            try self.emitVMov(dst, cmp_dst);
                        }
                    },
                    .div, .uavg, .maddwd => return error.Unsupported,
                }
            },

            .vreduce => {
                const rop: ir.VecRedOp = @fromBackingInt(@as(u8, @intCast(vi.payload >> 8)));
                const elem: ir.VecElem = @fromBackingInt(@as(u8, @intCast(vi.payload & 0xff)));
                const dst = pregs[0];
                const src = pregs[1];
                const vtmp = a64_target.emitter_scratch_fp; // v30
                const va_tmp = fpAlias(vtmp);
                const va_src = fpAlias(src);

                switch (rop) {
                    .add => switch (elem) {
                        .i8 => {
                            try self.emit(.addv(va_tmp.b(), va_src.@"16b"()));
                            try self.emit(.umov(gpW(dst), .{ .alias = va_tmp, .format = .{ .element = .{ .size = .byte, .index = 0 } } }));
                        },
                        .i16 => {
                            try self.emit(.addv(va_tmp.h(), va_src.@"8h"()));
                            try self.emit(.umov(gpW(dst), .{ .alias = va_tmp, .format = .{ .element = .{ .size = .half, .index = 0 } } }));
                        },
                        .i32 => {
                            try self.emit(.addv(va_tmp.s(), va_src.@"4s"()));
                            try self.emit(.umov(gpW(dst), .{ .alias = va_tmp, .format = .{ .element = .{ .size = .single, .index = 0 } } }));
                        },
                        .i64 => {
                            try self.emit(.addp(va_tmp.d(), va_src.@"2d"(), .scalar));
                            try self.emit(.fmov(gpX(dst), .{ .register = va_tmp.d() }));
                        },
                        .f32 => {
                            // Pairwise tree sum: `FADDP v30.4S, Vn.4S, Vn.4S; FADDP Sd, v30.2S`.
                            try self.emit(@bitCast(@as(u32, 0x6e20_d400) | (@as(u32, src.index()) << 16) | (@as(u32, src.index()) << 5) | vtmp.index()));
                            try self.emit(@bitCast(@as(u32, 0x7e30_d800) | (@as(u32, vtmp.index()) << 5) | dst.index()));
                        },
                        .f64 => {
                            // Scalar pairwise sum: `FADDP Dd, Vn.2D`.
                            try self.emit(@bitCast(@as(u32, 0x7e70_d800) | (@as(u32, src.index()) << 5) | dst.index()));
                        },
                    },
                    .fmin, .fmax => switch (elem) {
                        .f32 => {
                            // IEEE-754-2008 minNum/maxNum across 4S lanes (`FMINNMV`/`FMAXNMV Sd, Vn.4S`).
                            const base: u32 = if (rop == .fmax) 0x6e30_c800 else 0x6eb0_c800;
                            try self.emit(@bitCast(base | (@as(u32, src.index()) << 5) | dst.index()));
                        },
                        .f64 => {
                            // IEEE-754-2008 minNum/maxNum across 2D lanes (`FMINNMP`/`FMAXNMP Dd, Vn.2D`).
                            const base: u32 = if (rop == .fmax) 0x7e70_c800 else 0x7ef0_c800;
                            try self.emit(@bitCast(base | (@as(u32, src.index()) << 5) | dst.index()));
                        },
                        else => return error.Unsupported,
                    },
                    .smin, .smax, .umin, .umax => {
                        if (elem == .f32 or elem == .f64) return error.Unsupported;
                        if (elem == .i64) {
                            const cc: ConditionCode = switch (rop) {
                                .smin => .lt,
                                .smax => .gt,
                                .umin => .lo,
                                .umax => .hi,
                                else => unreachable,
                            };
                            try self.emit(.umov(gpX(dst), .{ .alias = va_src, .format = .{ .element = .{ .size = .double, .index = 0 } } }));
                            try self.emit(.umov(scratchX(), .{ .alias = va_src, .format = .{ .element = .{ .size = .double, .index = 1 } } }));
                            try self.emit(.subs(.xzr, gpX(dst), .{ .register = scratchX() }));
                            try self.emit(.csel(gpX(dst), gpX(dst), scratchX(), cc));
                        } else {
                            const sz = vecElemSize(elem);
                            const base: u32 = switch (rop) {
                                .smax => 0x4e30_a800,
                                .smin => 0x4e31_a800,
                                .umax => 0x6e30_a800,
                                .umin => 0x6e31_a800,
                                else => unreachable,
                            };
                            try self.emit(neonAcrossLanes(base, sz, vtmp, src));
                            const elem_sz: Register.ScalarSize = switch (elem) {
                                .i8 => .byte,
                                .i16 => .half,
                                .i32 => .single,
                                else => unreachable,
                            };
                            try self.emit(.umov(gpW(dst), .{ .alias = va_tmp, .format = .{ .element = .{ .size = elem_sz, .index = 0 } } }));
                        }
                    },
                    .bit_and, .bit_or, .bit_xor => {
                        if (elem == .f32 or elem == .f64) return error.Unsupported;
                        const xd = gpX(dst);
                        const wd = gpW(dst);
                        try self.emit(.umov(xd, .{ .alias = va_src, .format = .{ .element = .{ .size = .double, .index = 0 } } }));
                        try self.emit(.umov(scratchX(), .{ .alias = va_src, .format = .{ .element = .{ .size = .double, .index = 1 } } }));
                        try self.emit(switch (rop) {
                            .bit_and => .@"and"(xd, xd, .{ .register = scratchX() }),
                            .bit_or => .orr(xd, xd, .{ .register = scratchX() }),
                            .bit_xor => .eor(xd, xd, .{ .register = scratchX() }),
                            else => unreachable,
                        });
                        if (elem != .i64) {
                            try self.emit(.ubfm(scratchX(), xd, .{ .immr = 32, .imms = 63, .N = .doubleword }));
                            try self.emit(switch (rop) {
                                .bit_and => .@"and"(wd, wd, .{ .register = scratchW() }),
                                .bit_or => .orr(wd, wd, .{ .register = scratchW() }),
                                .bit_xor => .eor(wd, wd, .{ .register = scratchW() }),
                                else => unreachable,
                            });
                        }
                        if (elem == .i16 or elem == .i8) {
                            try self.emit(.ubfm(scratchW(), wd, .{ .immr = 16, .imms = 31, .N = .word }));
                            try self.emit(switch (rop) {
                                .bit_and => .@"and"(wd, wd, .{ .register = scratchW() }),
                                .bit_or => .orr(wd, wd, .{ .register = scratchW() }),
                                .bit_xor => .eor(wd, wd, .{ .register = scratchW() }),
                                else => unreachable,
                            });
                        }
                        if (elem == .i8) {
                            try self.emit(.ubfm(scratchW(), wd, .{ .immr = 8, .imms = 31, .N = .word }));
                            try self.emit(switch (rop) {
                                .bit_and => .@"and"(wd, wd, .{ .register = scratchW() }),
                                .bit_or => .orr(wd, wd, .{ .register = scratchW() }),
                                .bit_xor => .eor(wd, wd, .{ .register = scratchW() }),
                                else => unreachable,
                            });
                            try self.emit(.ubfm(wd, wd, .{ .immr = 0, .imms = 7, .N = .word }));
                        } else if (elem == .i16) {
                            try self.emit(.ubfm(wd, wd, .{ .immr = 0, .imms = 15, .N = .word }));
                        }
                    },
                }
            },

            .vextract => {
                const lane: u4 = @intCast(vi.payload >> 8);
                const elem: ir.VecElem = @fromBackingInt(@as(u8, @intCast(vi.payload & 0xff)));
                const dst = pregs[0];
                const src = pregs[1];
                const va_src = fpAlias(src);
                switch (elem) {
                    .i8 => try self.emit(.umov(gpW(dst), .{ .alias = va_src, .format = .{ .element = .{ .size = .byte, .index = lane } } })),
                    .i16 => try self.emit(.umov(gpW(dst), .{ .alias = va_src, .format = .{ .element = .{ .size = .half, .index = lane } } })),
                    .i32 => try self.emit(.umov(gpW(dst), .{ .alias = va_src, .format = .{ .element = .{ .size = .single, .index = lane } } })),
                    .i64 => try self.emit(.umov(gpX(dst), .{ .alias = va_src, .format = .{ .element = .{ .size = .double, .index = lane } } })),
                    .f32 => {
                        if (lane == 0 and dst == src) return;
                        try self.emit(.dup(fpS(dst), .{ .alias = va_src, .format = .{ .element = .{ .size = .single, .index = lane } } }));
                    },
                    .f64 => {
                        if (lane == 0 and dst == src) return;
                        try self.emit(.dup(fpD(dst), .{ .alias = va_src, .format = .{ .element = .{ .size = .double, .index = lane } } }));
                    },
                }
            },

            .vinsert => {
                const lane: u4 = @intCast(vi.payload >> 8);
                const elem: ir.VecElem = @fromBackingInt(@as(u8, @intCast(vi.payload & 0xff)));
                const dst = pregs[0];
                const vec = pregs[1];
                var val = pregs[2];
                // Defensively preserve `val` if an untied caller ever aliased `dst == val` with `dst != vec` on float lanes.
                if ((elem == .f32 or elem == .f64) and dst != vec and dst == val) {
                    const vtmp = a64_target.emitter_scratch_fp;
                    try self.emitVMov(vtmp, val);
                    val = vtmp;
                }
                try self.emitVMov(dst, vec);
                const va_dst = fpAlias(dst);
                switch (elem) {
                    .i8 => try self.emit(.ins(.{ .alias = va_dst, .format = .{ .element = .{ .size = .byte, .index = lane } } }, gpW(val))),
                    .i16 => try self.emit(.ins(.{ .alias = va_dst, .format = .{ .element = .{ .size = .half, .index = lane } } }, gpW(val))),
                    .i32 => try self.emit(.ins(.{ .alias = va_dst, .format = .{ .element = .{ .size = .single, .index = lane } } }, gpW(val))),
                    .i64 => try self.emit(.ins(.{ .alias = va_dst, .format = .{ .element = .{ .size = .double, .index = lane } } }, gpX(val))),
                    .f32 => try self.emit(.ins(
                        .{ .alias = va_dst, .format = .{ .element = .{ .size = .single, .index = lane } } },
                        .{ .alias = fpAlias(val), .format = .{ .element = .{ .size = .single, .index = 0 } } },
                    )),
                    .f64 => try self.emit(.ins(
                        .{ .alias = va_dst, .format = .{ .element = .{ .size = .double, .index = lane } } },
                        .{ .alias = fpAlias(val), .format = .{ .element = .{ .size = .double, .index = 0 } } },
                    )),
                }
            },

            .vload_ext => {
                const vl = self.isel.vload_ext_ops.items[vi.payload];
                const dst = pregs[0];
                const base = pregs[1];
                const load_bytes: u8 = @intCast(16 * vl.src_elem.byteSize() / vl.dst_elem.byteSize());
                const addr = try self.emitMemAddr(base, vl.off, load_bytes);
                const ld_reg = switch (load_bytes) {
                    2 => fpAlias(dst).h(),
                    4 => fpAlias(dst).s(),
                    8 => fpAlias(dst).d(),
                    else => return error.Unsupported,
                };
                switch (addr.kind) {
                    .unsigned => try self.emit(.ldr(ld_reg, .{ .unsigned_offset = .{ .base = addr.reg, .offset = addr.u_off } })),
                    .unscaled => try self.emit(.ldur(ld_reg, addr.reg, addr.s_off)),
                    .zero => try self.emit(.ldr(ld_reg, .{ .base = addr.reg })),
                }
                // Chain `SXTL`/`UXTL` in place from `src_elem` up to `dst_elem`.
                var cur_bytes = vl.src_elem.byteSize();
                const dst_bytes = vl.dst_elem.byteSize();
                while (cur_bytes < dst_bytes) : (cur_bytes *= 2) {
                    const immh: u4 = switch (cur_bytes) {
                        1 => 0b0001, // 8b -> 8h
                        2 => 0b0010, // 4h -> 4s
                        4 => 0b0100, // 2s -> 2d
                        else => return error.Unsupported,
                    };
                    try self.emit(neonWidenZero(vl.signed, immh, dst, dst));
                }
            },

            .vfma => {
                const elem: ir.VecElem = @fromBackingInt(@as(u8, @intCast(vi.payload)));
                const is_f64 = (elem == .f64);
                const dst = pregs[0];
                const a_r = pregs[1];
                const b_r = pregs[2];
                const c_r = pregs[3];
                if (dst == c_r) {
                    try self.emit(neonFpThreeSame(0x4e20_cc00, is_f64, dst, a_r, b_r));
                } else if (dst == a_r or dst == b_r) {
                    const vtmp = a64_target.emitter_scratch_fp; // v30
                    try self.emitVMov(vtmp, c_r);
                    try self.emit(neonFpThreeSame(0x4e20_cc00, is_f64, vtmp, a_r, b_r));
                    try self.emitVMov(dst, vtmp);
                } else {
                    try self.emitVMov(dst, c_r);
                    try self.emit(neonFpThreeSame(0x4e20_cc00, is_f64, dst, a_r, b_r));
                }
            },

            .vcmp => {
                const elem: ir.VecElem = @fromBackingInt(@as(u8, @intCast(vi.payload & 0x0f)));
                const is_float = ((vi.payload >> 4) & 1) != 0;
                const cond_raw: u8 = @intCast(vi.payload >> 8);
                const dst = pregs[0];
                const lhs = pregs[1];
                const rhs = pregs[2];
                const vtmp = a64_target.emitter_scratch_fp; // v30
                if (!is_float) {
                    const cond: ICmpCond = @fromBackingInt(cond_raw);
                    const sz = vecElemSize(elem);
                    switch (cond) {
                        .eq => try self.emit(neonIntThreeSame(0x6e20_8c00, sz, dst, lhs, rhs)),
                        .ne => {
                            try self.emit(neonIntThreeSame(0x6e20_8c00, sz, dst, lhs, rhs));
                            try self.emit(.not(fpV16B(dst), fpV16B(dst)));
                        },
                        .sgt => try self.emit(neonIntThreeSame(0x4e20_3400, sz, dst, lhs, rhs)),
                        .sge => try self.emit(neonIntThreeSame(0x4e20_3c00, sz, dst, lhs, rhs)),
                        .slt => try self.emit(neonIntThreeSame(0x4e20_3400, sz, dst, rhs, lhs)),
                        .sle => try self.emit(neonIntThreeSame(0x4e20_3c00, sz, dst, rhs, lhs)),
                        .ugt => try self.emit(neonIntThreeSame(0x6e20_3400, sz, dst, lhs, rhs)),
                        .uge => try self.emit(neonIntThreeSame(0x6e20_3c00, sz, dst, lhs, rhs)),
                        .ult => try self.emit(neonIntThreeSame(0x6e20_3400, sz, dst, rhs, lhs)),
                        .ule => try self.emit(neonIntThreeSame(0x6e20_3c00, sz, dst, rhs, lhs)),
                    }
                } else {
                    // NEON `FCMEQ`/`FCMGT`/`FCMGE` all return 0 on NaN (ordered).
                    // Compound predicates (`one`, `ueq`, `ord`, `uno`) stage the first
                    // comparison in `v30` so `dst == lhs` or `dst == rhs` stays exact.
                    const cond: FCmpCond = @fromBackingInt(cond_raw);
                    const is_f64 = (elem == .f64);
                    switch (cond) {
                        .oeq => try self.emit(neonFpThreeSame(0x4e20_e400, is_f64, dst, lhs, rhs)),
                        .ogt => try self.emit(neonFpThreeSame(0x6ea0_e400, is_f64, dst, lhs, rhs)),
                        .oge => try self.emit(neonFpThreeSame(0x6e20_e400, is_f64, dst, lhs, rhs)),
                        .olt => try self.emit(neonFpThreeSame(0x6ea0_e400, is_f64, dst, rhs, lhs)),
                        .ole => try self.emit(neonFpThreeSame(0x6e20_e400, is_f64, dst, rhs, lhs)),
                        .one => {
                            try self.emit(neonFpThreeSame(0x6ea0_e400, is_f64, vtmp, lhs, rhs));
                            try self.emit(neonFpThreeSame(0x6ea0_e400, is_f64, dst, rhs, lhs));
                            try self.emit(.orr(fpV16B(dst), fpV16B(dst), .{ .register = fpV16B(vtmp) }));
                        },
                        .ord => {
                            try self.emit(neonFpThreeSame(0x6e20_e400, is_f64, vtmp, lhs, rhs));
                            try self.emit(neonFpThreeSame(0x6ea0_e400, is_f64, dst, rhs, lhs));
                            try self.emit(.orr(fpV16B(dst), fpV16B(dst), .{ .register = fpV16B(vtmp) }));
                        },
                        .uno => {
                            try self.emit(neonFpThreeSame(0x6e20_e400, is_f64, vtmp, lhs, rhs));
                            try self.emit(neonFpThreeSame(0x6ea0_e400, is_f64, dst, rhs, lhs));
                            try self.emit(.orr(fpV16B(dst), fpV16B(dst), .{ .register = fpV16B(vtmp) }));
                            try self.emit(.not(fpV16B(dst), fpV16B(dst)));
                        },
                        .une => {
                            try self.emit(neonFpThreeSame(0x4e20_e400, is_f64, dst, lhs, rhs));
                            try self.emit(.not(fpV16B(dst), fpV16B(dst)));
                        },
                        .ule => {
                            try self.emit(neonFpThreeSame(0x6ea0_e400, is_f64, dst, lhs, rhs));
                            try self.emit(.not(fpV16B(dst), fpV16B(dst)));
                        },
                        .ult => {
                            try self.emit(neonFpThreeSame(0x6e20_e400, is_f64, dst, lhs, rhs));
                            try self.emit(.not(fpV16B(dst), fpV16B(dst)));
                        },
                        .uge => {
                            try self.emit(neonFpThreeSame(0x6ea0_e400, is_f64, dst, rhs, lhs));
                            try self.emit(.not(fpV16B(dst), fpV16B(dst)));
                        },
                        .ugt => {
                            try self.emit(neonFpThreeSame(0x6e20_e400, is_f64, dst, rhs, lhs));
                            try self.emit(.not(fpV16B(dst), fpV16B(dst)));
                        },
                        .ueq => {
                            try self.emit(neonFpThreeSame(0x6ea0_e400, is_f64, vtmp, lhs, rhs));
                            try self.emit(neonFpThreeSame(0x6ea0_e400, is_f64, dst, rhs, lhs));
                            try self.emit(.orr(fpV16B(dst), fpV16B(dst), .{ .register = fpV16B(vtmp) }));
                            try self.emit(.not(fpV16B(dst), fpV16B(dst)));
                        },
                    }
                }
            },

            .vselect => {
                const dst = pregs[0];
                const mask_r = pregs[1];
                const t_r = pregs[2];
                const f_r = pregs[3];
                if (dst == mask_r) {
                    try self.emit(.bsl(fpV16B(dst), fpV16B(t_r), fpV16B(f_r)));
                } else if (dst == t_r or dst == f_r) {
                    const vtmp = a64_target.emitter_scratch_fp; // v30
                    try self.emitVMov(vtmp, mask_r);
                    try self.emit(.bsl(fpV16B(vtmp), fpV16B(t_r), fpV16B(f_r)));
                    try self.emitVMov(dst, vtmp);
                } else {
                    try self.emitVMov(dst, mask_r);
                    try self.emit(.bsl(fpV16B(dst), fpV16B(t_r), fpV16B(f_r)));
                }
            },

            .vmovemask => {
                // Pure-NEON 8-instruction branchless 16-byte MSB mask (`v128 -> i32` low 16 bits):
                // zero GP constants, zero GP multiplies, zero GP scratch clobbers, and a single
                // NEON->GP crossing (`UMOV`).
                //
                // How each step halves the byte count while doubling valid bits per byte:
                //   1. `USHR v30.16B, vSrc.16B, #7`  -> 16 bytes of 1 bit  `[m0..m15]`
                //   2. `USRA v30.8H, v30.8H, #7`     -> 8 halfwords whose low byte is 2 bits `m_{2j+1}:m_{2j}`
                //   3. `XTN  v30.8B, v30.8H`         -> 8 clean bytes of 2 bits `[p0..p7]`
                //   4. `USRA v30.4H, v30.4H, #6`     -> 4 halfwords whose low byte is 4 bits
                //   5. `XTN  v30.8B, v30.8H`         -> 4 clean bytes of 4 bits `[q0..q3]`
                //   6. `USRA v30.4H, v30.4H, #4`     -> 2 halfwords whose low bytes are `m0..m7` & `m8..m15`
                //   7. `XTN  v30.8B, v30.8H`         -> bytes `[0..1]` hold the exact 16-bit mask
                //   8. `UMOV wDst, v30.H[0]`         -> zero-extended 16-bit result in `wDst`
                const dst = pregs[0];
                const src = pregs[1];
                const vtmp = a64_target.emitter_scratch_fp; // v30
                const va_tmp = fpAlias(vtmp);
                const t: u32 = vtmp.index();
                const xtn_8b: u32 = 0x0e21_2800 | (t << 5) | t; // xtn v30.8b, v30.8h
                try self.emit(@bitCast(@as(u32, 0x6f09_0400) | (@as(u32, src.index()) << 5) | t)); // ushr v30.16b, vSrc.16b, #7
                try self.emit(@bitCast(@as(u32, 0x6f19_1400) | (t << 5) | t)); // usra v30.8h, v30.8h, #7
                try self.emit(@bitCast(xtn_8b));
                try self.emit(@bitCast(@as(u32, 0x2f1a_1400) | (t << 5) | t)); // usra v30.4h, v30.4h, #6
                try self.emit(@bitCast(xtn_8b));
                try self.emit(@bitCast(@as(u32, 0x2f1c_1400) | (t << 5) | t)); // usra v30.4h, v30.4h, #4
                try self.emit(@bitCast(xtn_8b));
                try self.emit(.umov(gpW(dst), .{ .alias = va_tmp, .format = .{ .element = .{ .size = .half, .index = 0 } } }));
            },

            .vshift_imm => {
                const sop: ir.VecShiftOp = @fromBackingInt(@as(u8, @truncate(vi.payload >> 16)));
                const elem: ir.VecElem = @fromBackingInt(@as(u8, @truncate(vi.payload >> 8)));
                const amt: u32 = vi.payload & 0xff;
                const dst = pregs[0];
                const src = pregs[1];
                if (amt == 0) {
                    try self.emitVMov(dst, src);
                    return;
                }
                const esize: u32 = elem.bitWidth();
                const base: u32, const imm_field: u32 = switch (sop) {
                    .shl => .{ 0x4f00_5400, esize + amt },
                    .shr_s => .{ 0x4f00_0400, 2 * esize - amt },
                    .shr_u => .{ 0x6f00_0400, 2 * esize - amt },
                };
                try self.emit(@bitCast(base | (imm_field << 16) | (@as(u32, src.index()) << 5) | dst.index()));
            },

            .vshift_cnt => {
                // Prepare a clamped, signed-byte-broadcast NEON shift-count vector `Vd.16B`
                // from the unsigned 64-bit count in `Vn.D[0]`. Clamping unsigned `cnt` to
                // `esize` (<= 64, well inside signed `i8`) prevents wraparound for any count `>= 128`
                // and matches x86 `psll/psrl/psra` bit-for-bit. Replicating the signed 8-bit
                // amount into all 16 bytes populates bits `[7:0]` of every lane for all widths.
                const is_right = (vi.payload >> 8) != 0;
                const elem: ir.VecElem = @fromBackingInt(@as(u8, @truncate(vi.payload)));
                const dst = pregs[0];
                const raw_cnt = pregs[1];
                const esize: u32 = elem.bitWidth();

                try self.emit(.fmov(scratchX(), .{ .register = fpD(raw_cnt) }));
                if (self.isel.opts.has_cssc) {
                    // Single-instruction unsigned clamp: `UMIN x17, x17, #esize`.
                    try self.emit(@bitCast(@as(u32, 0x91cc_0000) | (esize << 10) | (@as(u32, 17) << 5) | 17));
                } else {
                    try self.emit(.subs(.xzr, scratchX(), .{ .immediate = @intCast(esize) }));
                    try self.emit(.movz(raScratchW(), @intCast(esize), .{ .lsl = .@"0" }));
                    try self.emit(.csel(scratchX(), scratchX(), raScratchX(), .lo));
                }
                if (is_right) {
                    try self.emit(.sub(scratchW(), .wzr, .{ .register = scratchW() }));
                }
                try self.emit(.dup(fpV16B(dst), scratchW()));
            },

            .vshift => {
                // Single-instruction NEON variable lane shift (`USHL`/`SSHL`) consuming a
                // loop-hoistable shift-count vector prepared by `vshift_cnt`.
                const is_signed = (vi.payload >> 8) != 0;
                const elem: ir.VecElem = @fromBackingInt(@as(u8, @truncate(vi.payload)));
                const dst = pregs[0];
                const src = pregs[1];
                const cnt_vec = pregs[2];
                const sz = vecElemSize(elem);
                const base: u32 = if (is_signed) 0x4e20_4400 else 0x6e20_4400; // sshl / ushl
                try self.emit(neonIntThreeSame(base, sz, dst, src, cnt_vec));
            },

            .vstore_trunc => {
                const vt = self.isel.vstore_trunc_ops.items[vi.payload];
                const base_pr = pregs[0];
                const val_pr = pregs[1];
                const vtmp = a64_target.emitter_scratch_fp; // v30
                const t: u32 = vtmp.index();
                const s: u32 = val_pr.index();

                const narrowWord = struct {
                    fn enc(mode: a64_isel.NarrowMode, size: u2, rd: u32, rn: u32) Instruction {
                        const base: u32 = switch (mode) {
                            .trunc => 0x0e21_2800, // xtn
                            .sqxtn => 0x0e21_4800, // sqxtn
                            .uqxtn => 0x2e21_4800, // uqxtn
                            .sqxtun => 0x2e21_2800, // sqxtun
                        };
                        return @bitCast(base | (@as(u32, size) << 22) | (rn << 5) | rd);
                    }
                }.enc;

                const store_bytes: u8 = @intCast(16 * vt.dst_elem.byteSize() / vt.src_elem.byteSize());
                if (vt.src_elem == .i32 and vt.dst_elem == .i8) {
                    // 2-step narrow: `4S -> 4H` then `8H -> 8B` (4B result in `s30`).
                    // For `.sqxtun` (`[0, 255]` clamp from signed `i32`), step 1 saturates signed
                    // `i32` to unsigned `u16` (`SQXTUN`), then step 2 saturates `u16` to `u8` (`UQXTN`).
                    try self.emit(narrowWord(vt.mode, 1, t, s));
                    const step2_mode: a64_isel.NarrowMode = if (vt.mode == .sqxtun) .uqxtn else vt.mode;
                    try self.emit(narrowWord(step2_mode, 0, t, t));
                } else {
                    const size: u2 = switch (vt.dst_elem) {
                        .i8 => 0, // 8h -> 8b
                        .i16 => 1, // 4s -> 4h
                        .i32 => 2, // 2d -> 2s
                        else => return error.Unsupported,
                    };
                    try self.emit(narrowWord(vt.mode, size, t, s));
                }

                const st_reg = switch (store_bytes) {
                    4 => fpS(vtmp),
                    8 => fpD(vtmp),
                    else => return error.Unsupported,
                };
                const addr = try self.emitMemAddr(base_pr, vt.off, store_bytes);
                switch (addr.kind) {
                    .unsigned => try self.emit(.str(st_reg, .{ .unsigned_offset = .{ .base = addr.reg, .offset = addr.u_off } })),
                    .unscaled => try self.emit(.stur(st_reg, addr.reg, addr.s_off)),
                    .zero => try self.emit(.str(st_reg, .{ .base = addr.reg })),
                }
            },

            .vstore_trunc_pair => {
                // Coalesced pair of contiguous narrowing vector stores: narrows `val_lo` into the
                // low half (`XTN`/`SQXTN`/`UQXTN`/`SQXTUN`), narrows `val_hi` into the upper half
                // (`...2`, bit 30 `Q=1`), and emits a single double-wide `STR D` (8B for `i32->i8`)
                // or `STR Q` (16B for `i16->i8`, `i32->i16`, `i64->i32`).
                const vt = self.isel.vstore_trunc_ops.items[vi.payload];
                const base_pr = pregs[0];
                const lo_pr = pregs[1];
                const hi_pr = pregs[2];
                const vtmp = a64_target.emitter_scratch_fp; // v30 (non-allocatable, never aliases lo/hi)
                const t: u32 = vtmp.index();
                const s_lo: u32 = lo_pr.index();
                const s_hi: u32 = hi_pr.index();

                const narrowWord = struct {
                    fn enc(mode: a64_isel.NarrowMode, size: u2, rd: u32, rn: u32, is_hi: bool) Instruction {
                        const base: u32 = switch (mode) {
                            .trunc => 0x0e21_2800, // xtn / xtn2
                            .sqxtn => 0x0e21_4800, // sqxtn / sqxtn2
                            .uqxtn => 0x2e21_4800, // uqxtn / uqxtn2
                            .sqxtun => 0x2e21_2800, // sqxtun / sqxtun2
                        };
                        const q_bit: u32 = if (is_hi) 0x4000_0000 else 0;
                        return @bitCast(base | q_bit | (@as(u32, size) << 22) | (rn << 5) | rd);
                    }
                }.enc;

                const store_bytes: u8 = @intCast(2 * (16 * vt.dst_elem.byteSize() / vt.src_elem.byteSize()));
                if (vt.src_elem == .i32 and vt.dst_elem == .i8) {
                    // Pack 2x4S -> 8H via `op` + `op2`, then narrow all 8H -> 8B in ONE instruction!
                    try self.emit(narrowWord(vt.mode, 1, t, s_lo, false));
                    try self.emit(narrowWord(vt.mode, 1, t, s_hi, true));
                    const step2_mode: a64_isel.NarrowMode = if (vt.mode == .sqxtun) .uqxtn else vt.mode;
                    try self.emit(narrowWord(step2_mode, 0, t, t, false));
                } else {
                    const size: u2 = switch (vt.dst_elem) {
                        .i8 => 0, // 8h -> 8b / 16b
                        .i16 => 1, // 4s -> 4h / 8h
                        .i32 => 2, // 2d -> 2s / 4s
                        else => return error.Unsupported,
                    };
                    try self.emit(narrowWord(vt.mode, size, t, s_lo, false));
                    try self.emit(narrowWord(vt.mode, size, t, s_hi, true));
                }

                const st_reg = switch (store_bytes) {
                    8 => fpD(vtmp),
                    16 => fpQ(vtmp),
                    else => return error.Unsupported,
                };
                const addr = try self.emitMemAddr(base_pr, vt.off, store_bytes);
                switch (addr.kind) {
                    .unsigned => try self.emit(.str(st_reg, .{ .unsigned_offset = .{ .base = addr.reg, .offset = addr.u_off } })),
                    .unscaled => try self.emit(.stur(st_reg, addr.reg, addr.s_off)),
                    .zero => try self.emit(.str(st_reg, .{ .base = addr.reg })),
                }
            },

            .vrev => {
                const elem: ir.VecElem = @fromBackingInt(@as(u8, @truncate(vi.payload)));
                const dst: u32 = pregs[0].index();
                const src: u32 = pregs[1].index();
                if (elem == .i64 or elem == .f64) {
                    // 2x64-bit lane reversal is a single `EXT Vd.16B, Vn.16B, Vn.16B, #8`.
                    try self.emit(@bitCast(@as(u32, 0x6e00_4000) | (src << 16) | (src << 5) | dst));
                } else {
                    // Reverse lanes inside each 64-bit half (`REV64`), then swap halves (`EXT #8`).
                    const sz = vecElemSize(elem);
                    try self.emit(@bitCast(@as(u32, 0x4e20_0800) | (@as(u32, sz) << 22) | (src << 5) | dst));
                    try self.emit(@bitCast(@as(u32, 0x6e00_4000) | (dst << 16) | (dst << 5) | dst));
                }
            },

            .vinterleave_lo, .vinterleave_hi => {
                const elem: ir.VecElem = @fromBackingInt(@as(u8, @truncate(vi.payload)));
                const sz = vecElemSize(elem);
                const base: u32 = if (op == .vinterleave_lo) 0x4e00_3800 else 0x4e00_7800; // zip1 / zip2
                try self.emit(@bitCast(base | (@as(u32, sz) << 22) | (@as(u32, pregs[2].index()) << 16) | (@as(u32, pregs[1].index()) << 5) | pregs[0].index()));
            },

            .vshufb => {
                // Bit-exact `PSHUFB` semantics on ARMv8 NEON: mask control bytes with `0x8f`
                // so bit 7 stays intact (`>= 128` => `TBL` zeroes) while bits `6:4` are cleared
                // (`0x00..0x7f` => `ctrl & 0x0f` in `0..15`, never spuriously zeroed by `TBL`).
                const dst: u32 = pregs[0].index();
                const tbl: u32 = pregs[1].index();
                const ctrl = pregs[2];
                const vtmp = a64_target.emitter_scratch_fp; // v30
                try self.emit(.movi(scratchV16B(), 0x8f, .{ .lsl = 0 }));
                try self.emit(.@"and"(scratchV16B(), fpV16B(ctrl), .{ .register = scratchV16B() }));
                try self.emit(@bitCast(@as(u32, 0x4e00_0000) | (@as(u32, vtmp.index()) << 16) | (tbl << 5) | dst));
            },

            .vdot => {
                // ARMv8.2 `FEAT_DotProd` `SDOT`/`UDOT Vd.4S, Vn.16B, Vm.16B` (in-place accumulate).
                const base: u32 = if (vi.payload != 0) 0x4e80_9400 else 0x6e80_9400; // sdot / udot
                const dst = pregs[0];
                const a_r = pregs[1];
                const b_r = pregs[2];
                const acc_r = pregs[3];
                if (dst == acc_r) {
                    try self.emit(@bitCast(base | (@as(u32, b_r.index()) << 16) | (@as(u32, a_r.index()) << 5) | dst.index()));
                } else if (dst == a_r or dst == b_r) {
                    const vtmp = a64_target.emitter_scratch_fp; // v30
                    try self.emitVMov(vtmp, acc_r);
                    try self.emit(@bitCast(base | (@as(u32, b_r.index()) << 16) | (@as(u32, a_r.index()) << 5) | vtmp.index()));
                    try self.emitVMov(dst, vtmp);
                } else {
                    try self.emitVMov(dst, acc_r);
                    try self.emit(@bitCast(base | (@as(u32, b_r.index()) << 16) | (@as(u32, a_r.index()) << 5) | dst.index()));
                }
            },

            .veor3 => {
                // ARMv8.2 `FEAT_SHA3` `EOR3 Vd.16B, Vn.16B, Vm.16B, Va.16B` (`Vn ^ Vm ^ Va`).
                const word: u32 = 0xce00_0000 |
                    (@as(u32, pregs[2].index()) << 16) |
                    (@as(u32, pregs[3].index()) << 10) |
                    (@as(u32, pregs[1].index()) << 5) |
                    pregs[0].index();
                try self.emit(@bitCast(word));
            },

            .vbcax => {
                // ARMv8.2 `FEAT_SHA3` `BCAX Vd.16B, Vn.16B, Vm.16B, Va.16B` (`Vn ^ (Vm & ~Va)`).
                const word: u32 = 0xce20_0000 |
                    (@as(u32, pregs[2].index()) << 16) |
                    (@as(u32, pregs[3].index()) << 10) |
                    (@as(u32, pregs[1].index()) << 5) |
                    pregs[0].index();
                try self.emit(@bitCast(word));
            },

            .vxar => {
                // ARMv8.2 `FEAT_SHA3` `XAR Vd.2D, Vn.2D, Vm.2D, #imm6` (`ROR64(Vn ^ Vm, imm6)`).
                const imm6: u32 = vi.payload & 0x3f;
                const word: u32 = 0xce80_0000 |
                    (@as(u32, pregs[2].index()) << 16) |
                    (imm6 << 10) |
                    (@as(u32, pregs[1].index()) << 5) |
                    pregs[0].index();
                try self.emit(@bitCast(word));
            },

            .vrax1 => {
                // ARMv8.2 `FEAT_SHA3` `RAX1 Vd.2D, Vn.2D, Vm.2D` (`Vn ^ ROL64(Vm, 1)`).
                const word: u32 = 0xce60_8c00 |
                    (@as(u32, pregs[2].index()) << 16) |
                    (@as(u32, pregs[1].index()) << 5) |
                    pregs[0].index();
                try self.emit(@bitCast(word));
            },
        }
    }

    // ------------------------------------------------------------------------
    // Branch patching & Mir finalization
    // ------------------------------------------------------------------------

    /// Patches all recorded branch fixups and dense `br_table` jump tables in `body_fwd`,
    /// relaxing any out-of-range conditional/compare/bit-test branches (`b.cond`/`cbz`/`cbnz`
    /// exceeding ±1 MiB `i21`, or `tbz`/`tbnz` exceeding ±32 KiB `i16`) into an inverted short
    /// skip (`+8`) over an unconditional `b` (±128 MiB `i28`).
    /// Remaps `block_starts`, `fixups`, `jump_tables`, and all forward reloc indices in O(N) per pass.
    pub fn patchBranches(self: *Emitter) EmitError!void {
        const gpa = self.gpa;

        // Fast path: if every branch already fits in its native encoding, patch in place
        // with zero allocations.
        const initial_body_len: i64 = @intCast(self.body_fwd.items.len);
        var needs_relax = false;
        for (self.fixups.items) |fx| {
            const target_idx: i64 = switch (fx.target) {
                .block => |mb| @intCast(self.block_starts[mb.index()]),
                .epilogue => initial_body_len,
            };
            const delta_bytes: i64 = (target_idx - @as(i64, fx.inst_idx)) * 4;
            switch (fx.kind) {
                .b => {},
                .b_cond, .cbz, .cbnz => {
                    if (delta_bytes < std.math.minInt(i21) or delta_bytes > std.math.maxInt(i21)) {
                        needs_relax = true;
                        break;
                    }
                },
                .tbz, .tbnz => {
                    if (delta_bytes < std.math.minInt(i16) or delta_bytes > std.math.maxInt(i16)) {
                        needs_relax = true;
                        break;
                    }
                },
            }
        }

        if (needs_relax) {
            // Fixed-point relaxation: each conditional/test branch can be relaxed to `.b` at most
            // once, so the loop always terminates even if shifting pushes another branch over range.
            while (true) {
                const old_len = self.body_fwd.items.len;
                const old_len_i64: i64 = @intCast(old_len);
                const relax_flags = try gpa.alloc(bool, self.fixups.items.len);
                defer gpa.free(relax_flags);
                @memset(relax_flags, false);

                var relax_count: usize = 0;
                for (self.fixups.items, 0..) |fx, fi| {
                    const target_idx: i64 = switch (fx.target) {
                        .block => |mb| @intCast(self.block_starts[mb.index()]),
                        .epilogue => old_len_i64,
                    };
                    const delta_bytes: i64 = (target_idx - @as(i64, fx.inst_idx)) * 4;
                    switch (fx.kind) {
                        .b => {},
                        .b_cond, .cbz, .cbnz => {
                            if (delta_bytes < std.math.minInt(i21) or delta_bytes > std.math.maxInt(i21)) {
                                relax_flags[fi] = true;
                                relax_count += 1;
                            }
                        },
                        .tbz, .tbnz => {
                            if (delta_bytes < std.math.minInt(i16) or delta_bytes > std.math.maxInt(i16)) {
                                relax_flags[fi] = true;
                                relax_count += 1;
                            }
                        },
                    }
                }
                if (relax_count == 0) break;

                // Mark which instruction indices get an inserted `b target` slot right after them.
                const insert_after = try gpa.alloc(bool, old_len);
                defer gpa.free(insert_after);
                @memset(insert_after, false);
                for (self.fixups.items, 0..) |fx, fi| {
                    if (relax_flags[fi]) insert_after[fx.inst_idx] = true;
                }

                // Prefix sum mapping old instruction index -> new instruction index.
                const new_idx = try gpa.alloc(u32, old_len);
                defer gpa.free(new_idx);
                var running: u32 = 0;
                for (0..old_len) |i| {
                    new_idx[i] = running;
                    running += 1;
                    if (insert_after[i]) running += 1;
                }
                const new_len: u32 = running;

                var new_body: std.ArrayListUnmanaged(Instruction) = .empty;
                errdefer new_body.deinit(gpa);
                try new_body.ensureTotalCapacityPrecise(gpa, new_len);
                for (0..old_len) |i| {
                    new_body.appendAssumeCapacity(self.body_fwd.items[i]);
                    if (insert_after[i]) {
                        new_body.appendAssumeCapacity(.b(0));
                    }
                }

                // Rewrite relaxed branches to inverted short skip (`+8`) over the inserted `b`.
                for (self.fixups.items, 0..) |*fx, fi| {
                    const mapped = new_idx[fx.inst_idx];
                    if (relax_flags[fi]) {
                        new_body.items[mapped] = switch (fx.kind) {
                            .b_cond => .@"b."(invertCond(fx.cond), 8),
                            .cbz => .cbnz(fx.reg, 8),
                            .cbnz => .cbz(fx.reg, 8),
                            .tbz => .tbnz(fx.reg, fx.bit, 8),
                            .tbnz => .tbz(fx.reg, fx.bit, 8),
                            .b => unreachable,
                        };
                        fx.inst_idx = mapped + 1;
                        fx.kind = .b;
                    } else {
                        fx.inst_idx = mapped;
                    }
                }

                for (self.block_starts) |*bs| {
                    bs.* = if (bs.* == old_len) new_len else new_idx[bs.*];
                }
                for (self.jump_tables.items) |*jt| {
                    jt.table_start_idx = new_idx[jt.table_start_idx];
                }
                for (self.nav_relocs_fwd.items) |*r| r.fwd_idx = new_idx[r.fwd_idx];
                for (self.uav_relocs_fwd.items) |*r| r.fwd_idx = new_idx[r.fwd_idx];
                for (self.lazy_relocs_fwd.items) |*r| r.fwd_idx = new_idx[r.fwd_idx];
                for (self.global_relocs_fwd.items) |*r| r.fwd_idx = new_idx[r.fwd_idx];

                self.body_fwd.deinit(gpa);
                self.body_fwd = new_body;
            }
        }

        const body_len: i64 = @intCast(self.body_fwd.items.len);
        for (self.fixups.items) |fx| {
            const target_idx: i64 = switch (fx.target) {
                .block => |mb| @intCast(self.block_starts[mb.index()]),
                .epilogue => body_len,
            };
            const delta_bytes: i64 = (target_idx - @as(i64, fx.inst_idx)) * 4;
            switch (fx.kind) {
                .b => {
                    if (delta_bytes < std.math.minInt(i28) or delta_bytes > std.math.maxInt(i28)) {
                        return error.Unsupported;
                    }
                    self.body_fwd.items[fx.inst_idx] = .b(@intCast(delta_bytes));
                },
                .b_cond => {
                    if (delta_bytes < std.math.minInt(i21) or delta_bytes > std.math.maxInt(i21)) {
                        return error.Unsupported;
                    }
                    self.body_fwd.items[fx.inst_idx] = .@"b."(fx.cond, @intCast(delta_bytes));
                },
                .cbz => {
                    if (delta_bytes < std.math.minInt(i21) or delta_bytes > std.math.maxInt(i21)) {
                        return error.Unsupported;
                    }
                    self.body_fwd.items[fx.inst_idx] = .cbz(fx.reg, @intCast(delta_bytes));
                },
                .cbnz => {
                    if (delta_bytes < std.math.minInt(i21) or delta_bytes > std.math.maxInt(i21)) {
                        return error.Unsupported;
                    }
                    self.body_fwd.items[fx.inst_idx] = .cbnz(fx.reg, @intCast(delta_bytes));
                },
                .tbz => {
                    if (delta_bytes < std.math.minInt(i16) or delta_bytes > std.math.maxInt(i16)) {
                        return error.Unsupported;
                    }
                    self.body_fwd.items[fx.inst_idx] = .tbz(fx.reg, fx.bit, @intCast(delta_bytes));
                },
                .tbnz => {
                    if (delta_bytes < std.math.minInt(i16) or delta_bytes > std.math.maxInt(i16)) {
                        return error.Unsupported;
                    }
                    self.body_fwd.items[fx.inst_idx] = .tbnz(fx.reg, fx.bit, @intCast(delta_bytes));
                },
            }
        }

        // Patch 4-byte signed PC-relative jump table entries (`(target - table_start) * 4`).
        for (self.jump_tables.items) |jt| {
            const tbl_base: i64 = @intCast(jt.table_start_idx);
            for (0..jt.entries_len) |ei| {
                const target_mb = self.jump_table_targets.items[jt.entries_start + ei];
                const target_idx: i64 = @intCast(self.block_starts[target_mb.index()]);
                const delta_bytes: i64 = (target_idx - tbl_base) * 4;
                if (delta_bytes < std.math.minInt(i32) or delta_bytes > std.math.maxInt(i32)) {
                    return error.Unsupported;
                }
                const word: u32 = @bitCast(@as(i32, @intCast(delta_bytes)));
                self.body_fwd.items[jt.table_start_idx + ei] = @bitCast(word);
            }
        }
    }

    fn finalizeMir(self: *Emitter) Allocator.Error!Mir {
        const gpa = self.gpa;
        const body_len = self.body_fwd.items.len;
        const pro_len = self.prologue_fwd.items.len;
        const epi_len = self.epilogue_fwd.items.len;

        // `codegen/aarch64/Mir.zig:deinit` requires a single contiguous allocation
        // ordered `[body | prologue | epilogue]` with `body` and `epilogue` stored
        // in reverse execution order and `prologue` in forward execution order.
        const total = body_len + pro_len + epi_len;
        const buf = try gpa.alloc(Instruction, total);
        errdefer gpa.free(buf);

        for (0..body_len) |i| {
            buf[body_len - 1 - i] = self.body_fwd.items[i];
        }
        @memcpy(buf[body_len .. body_len + pro_len], self.prologue_fwd.items);
        for (0..epi_len) |i| {
            buf[body_len + pro_len + (epi_len - 1 - i)] = self.epilogue_fwd.items[i];
        }

        const nav_relocs = try gpa.alloc(Mir.Reloc.Nav, self.nav_relocs_fwd.items.len);
        errdefer gpa.free(nav_relocs);
        for (self.nav_relocs_fwd.items, 0..) |nr, i| {
            nav_relocs[i] = .{
                .nav = nr.nav,
                .reloc = .{ .label = @intCast(body_len - 1 - nr.fwd_idx) },
            };
        }

        const uav_relocs = try gpa.alloc(Mir.Reloc.Uav, self.uav_relocs_fwd.items.len);
        errdefer gpa.free(uav_relocs);
        for (self.uav_relocs_fwd.items, 0..) |ur, i| {
            uav_relocs[i] = .{
                .uav = ur.uav,
                .reloc = .{ .label = @intCast(body_len - 1 - ur.fwd_idx) },
            };
        }

        const lazy_relocs = try gpa.alloc(Mir.Reloc.Lazy, self.lazy_relocs_fwd.items.len);
        errdefer gpa.free(lazy_relocs);
        for (self.lazy_relocs_fwd.items, 0..) |lr, i| {
            lazy_relocs[i] = .{
                .symbol = lr.symbol,
                .reloc = .{ .label = @intCast(body_len - 1 - lr.fwd_idx) },
            };
        }

        const global_relocs = try gpa.alloc(Mir.Reloc.Global, self.global_relocs_fwd.items.len);
        errdefer gpa.free(global_relocs);
        for (self.global_relocs_fwd.items, 0..) |gr, i| {
            global_relocs[i] = .{
                .name = gr.name,
                .reloc = .{ .label = @intCast(body_len - 1 - gr.fwd_idx) },
            };
        }

        return .{
            .body = buf[0..body_len],
            .prologue = buf[body_len .. body_len + pro_len],
            .epilogue = buf[body_len + pro_len .. total],
            .literals = &.{},
            .nav_relocs = nav_relocs,
            .uav_relocs = uav_relocs,
            .lazy_relocs = lazy_relocs,
            .global_relocs = global_relocs,
            .literal_relocs = &.{},
        };
    }
};

test {
    _ = @import("emit_mir_test.zig");
}
