//! Zero-extension analysis, pre-ISel fusion discovery, and top-level `select()` driver
//! for ZestSSA x86_64 instruction selection.
//!
//! Runs the pre-ISel analysis passes (use counts, effective-operand cross-block liveness,
//! cmp/load/bswap/RMW/branch fusion discovery, sibling tail-call stack-escape reachability)
//! and invokes `isel.Ctx` to lower every SSA instruction into `mach.VFunc` virtual x86_64 ops.

const std = @import("std");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;

const ir = @import("../../ir.zig");
const cfg_mod = @import("../../cfg.zig");
const mach = @import("../../mach.zig");
const xtarget = @import("target.zig");
const frame_layout = @import("frame_layout.zig");
const isel_ops = @import("isel_ops.zig");
const isel_match = @import("isel_match.zig");
const isel = @import("isel.zig");

const Func = ir.Func;
const InstId = ir.InstId;
const BlockId = ir.BlockId;
const ScalarType = ir.ScalarType;
const ICmpCond = ir.ICmpCond;
const VReg = mach.VReg;
const MBlockId = mach.MBlockId;
const RegClass = mach.RegClass;
const Operand = mach.Operand;
const Ctx = isel.Ctx;

const IselError = isel_ops.IselError;
const X86Op = isel_ops.X86Op;
const IselOptions = isel_ops.IselOptions;
const IselResult = isel_ops.IselResult;
const scalarRegClass = isel_ops.scalarRegClass;
const scalarByteSize = isel_ops.scalarByteSize;
const isVbinSupported = isel_ops.isVbinSupported;
const fitsI32 = isel_ops.fitsI32;

const AddSubCarryPlan = isel_match.AddSubCarryPlan;
const NONE_CARRY_PLAN = isel_match.NONE_CARRY_PLAN;
const BrIfMemImm = isel_match.BrIfMemImm;
const FusionInfo = isel_match.FusionInfo;
const RmwStoreInfo = isel_match.RmwStoreInfo;
const canEmitCallMemset = isel_match.canEmitCallMemset;
const computeCrossBlockLiveness = isel_match.computeCrossBlockLiveness;
const constI32Func = isel_match.constI32Func;
const isAlignedZeroFillLen = isel_match.isAlignedZeroFillLen;
const isBarrierFreeBetween = isel_match.isBarrierFreeBetween;
const isUnextLoadRip = isel_match.isUnextLoadRip;
const matchAddSubCarryInBlock = isel_match.matchAddSubCarryInBlock;
const matchAndn = isel_match.matchAndn;
const matchArgAddrLoad = isel_match.matchArgAddrLoad;
const matchAsciiVreduceCmp = isel_match.matchAsciiVreduceCmp;
const matchBextr = isel_match.matchBextr;
const matchBitMod = isel_match.matchBitMod;
const matchBitTestBranch = isel_match.matchBitTestBranch;
const matchBitTestRegBranch = isel_match.matchBitTestRegBranch;
const matchBitTestRegPairBranch = isel_match.matchBitTestRegPairBranch;
const matchBitmaskBranch = isel_match.matchBitmaskBranch;
const matchBmi1Bls = isel_match.matchBmi1Bls;
const matchBrIfMemImmCandidate = isel_match.matchBrIfMemImmCandidate;
const matchBrIfTestMemImmCandidate = isel_match.matchBrIfTestMemImmCandidate;
const matchBtImmBranch = isel_match.matchBtImmBranch;
const matchBzhi = isel_match.matchBzhi;
const matchCmpCarryAlu = isel_match.matchCmpCarryAlu;
const matchDirectSymCmpImm = isel_match.matchDirectSymCmpImm;
const matchDirectSymLoad = isel_match.matchDirectSymLoad;
const matchDirectSymStore = isel_match.matchDirectSymStore;
const matchDynamicFunnelShift = isel_match.matchDynamicFunnelShift;
const matchFpMinMaxSelect = isel_match.matchFpMinMaxSelect;
const matchFunnelShift = isel_match.matchFunnelShift;
const matchIndexDelta = isel_match.matchIndexDelta;
const matchLeaSib = isel_match.matchLeaSib;
const matchMemAddr = isel_match.matchMemAddr;
const matchSbbMaskSelect = isel_match.matchSbbMaskSelect;
const matchSmallConstMemcpy = isel_match.matchSmallConstMemcpy;
const matchSmallConstMemmove = isel_match.matchSmallConstMemmove;
const matchSmallZeroMemset = isel_match.matchSmallZeroMemset;
const matchStaticSymSib = isel_match.matchStaticSymSib;
const matchVcmpBlend = isel_match.matchVcmpBlend;
const matchVfunnel = isel_match.matchVfunnel;
const matchVpandn = isel_match.matchVpandn;
const matchVpdpWssd = isel_match.matchVpdpWssd;
const matchVptestCmp = isel_match.matchVptestCmp;
const matchVpternlog = isel_match.matchVpternlog;
const matchVrotate = isel_match.matchVrotate;
const matchVarMemcpy = isel_match.matchVarMemcpy;
const matchVarZeroMemset = isel_match.matchVarZeroMemset;
const matchWideConstZeroMemset = isel_match.matchWideConstZeroMemset;
const storeImm32 = isel_match.storeImm32;
const stripRedundantShiftCount = isel_match.stripRedundantShiftCount;

/// Returns true iff `val_id` is an `.i32` SSA value whose x86_64 MIR lowering ALWAYS writes
/// its 32-bit GP destination register via an x86-64 32-bit GP instruction (which architecturally
/// zeros bits `[63:32]`), making a subsequent `zext(i32 -> i64)` a no-op when `dst == src`.
///
/// Why: Hot indexing loops (`base64_encode`, `crc32c_slice8`, `radix_sort_u32`) compute 32-bit
/// shifts/masks (`shrl`/`andl`) and zero-extend to `usize` for table lookup, emitting redundant
/// `movl %r8d, %r8d` instructions when `zext` is lowered blindly.
/// How: Strictly allowlists 32-bit GP ops whose x86_64 lowering unconditionally writes `r32`.
/// Conservatively returns `false` for `.param` (ABI upper 32 bits undefined), `.trunc`,
/// `.bitcast`, `.call*`, `.select`, `.icmp`/`.fcmp`, `.vextract`, and variable-count legacy
/// shifts/rotates (where `cl & 31 == 0` is a no-op that may not write the destination register).
pub fn isGuaranteedZeroExt32(func: *const Func, val_id: InstId, opts: IselOptions) bool {
    const src = func.instConst(val_id);
    if (src.ty != .i32) return false;
    return switch (src.op) {
        .iconst,
        .load,
        .add,
        .sub,
        .mul,
        .div_u,
        .div_s,
        .rem_u,
        .rem_s,
        .bit_and,
        .bit_xor,
        .neg,
        .bit_not,
        .bswap,
        .bit_reverse,
        .clz,
        .ctz,
        .popcnt,
        .x86_crc32,
        .zext,
        .sext,
        .trunc,
        .vmovemask,
        .vreduce,
        .vextract,
        => true,
        // 32-bit `.bit_or` normally writes `r32` (zero-extending `[63:32]`), EXCEPT when
        // lowered to dynamic `shld_cl`/`shrd_cl` where `cl & 31 == 0` is an architectural
        // no-op that leaves bits `[63:32]` dirty.
        .bit_or => matchDynamicFunnelShift(func, src, null) == null,
        .shl, .shr_u, .shr_s => blk: {
            // `selectInst` lowers constant-count shifts via legacy `shl/shr/sar r32, imm8`
            // even when `has_bmi2 == true`, so `(imm & 31) == 0` is an architectural no-op
            // that leaves bits `[63:32]` dirty; only variable-count shifts use BMI2 `shlx/shrx/sarx`.
            const b = func.instConst(src.data.bin.b);
            if (b.op == .iconst) break :blk (b.data.imm64 & 31) != 0;
            break :blk opts.has_bmi2;
        },
        .rotl, .rotr => blk: {
            const b = func.instConst(src.data.bin.b);
            if (b.op != .iconst) break :blk false;
            break :blk opts.has_bmi2 or (b.data.imm64 & 31) != 0;
        },
        else => false,
    };
}

/// Proves with bounded recursion that a 64-bit integer SSA value already has bits `[63:32]`
/// equal to zero on x86_64, allowing `trunc(i64 -> i32)` to elide `movl r32, r32` when
/// `dst == src` (e.g. `and(x, 0xf)` -> `trunc(i32)` -> `zext(i64)` in `pfree`).
pub fn isUpper32Zero64(func: *const Func, val_id: InstId, opts: IselOptions, depth: u8) bool {
    const inst = func.instConst(val_id);
    if (inst.ty == .i32) return isGuaranteedZeroExt32(func, val_id, opts);
    if (inst.ty != .i64) return false;
    return switch (inst.op) {
        .iconst => inst.data.imm64 <= std.math.maxInt(u32),
        .zext => blk: {
            const src_ty = func.instConst(inst.data.un.a).ty;
            break :blk src_ty == .i1 or src_ty == .i8 or src_ty == .i16 or src_ty == .i32;
        },
        .clz, .ctz, .popcnt, .vmovemask => true,
        .bit_and => depth > 0 and
            (isUpper32Zero64(func, inst.data.bin.a, opts, depth - 1) or
                isUpper32Zero64(func, inst.data.bin.b, opts, depth - 1)),
        .bit_or, .bit_xor => depth > 0 and
            isUpper32Zero64(func, inst.data.bin.a, opts, depth - 1) and
            isUpper32Zero64(func, inst.data.bin.b, opts, depth - 1),
        .shr_u => blk: {
            const b = func.instConst(inst.data.bin.b);
            break :blk b.op == .iconst and b.data.imm64 >= 32 and b.data.imm64 < 64;
        },
        .select => depth > 0 and
            isUpper32Zero64(func, inst.data.select.t, opts, depth - 1) and
            isUpper32Zero64(func, inst.data.select.f, opts, depth - 1),
        else => false,
    };
}

/// Returns true iff an individual SSA instruction `val_id` of width 1, 2, or 4 bytes is
/// guaranteed to produce a zero-extended 64-bit value in its x86_64 GP register (all bits
/// `[width*8 .. 63]` are zero, preserved across regalloc `movq` `move_reg` and `movzx`/`movl`
/// `load_spill`). Conservative: returns `false` for ABI entry params, narrow ALU ops (`andb`/
/// `addb`/`subb`), and PIC `load_rip` of `i8`/`i16` (which emits unextended `movb`/`movw`).
fn isGuaranteedZeroExt64Single(func: *const Func, val_id: InstId, opts: IselOptions) bool {
    const src = func.instConst(val_id);
    return switch (src.ty) {
        .i32 => isGuaranteedZeroExt32(func, val_id, opts),
        .i8, .i16 => switch (src.op) {
            .load => !isUnextLoadRip(func, src, opts),
            .zext, .vreduce, .vextract, .bit_reverse, .f32_to_f16 => true,
            .iconst => blk: {
                const max_v: u64 = if (src.ty == .i8) 0xff else 0xffff;
                break :blk src.data.imm64 <= max_v;
            },
            .trunc => blk: {
                // `clz`/`ctz`/`popcnt` on `.i32`/`.i64` always produce an exact value in
                // `[0, 64]` with bits `[63:8]` guaranteed zero; `.trunc` to `i8`/`i16`
                // copies all 64 bits (`movq`) or coalesces away, and narrow `load_spill`
                // reloads with `movzx`, so zero-extension holds across registers and spills.
                const inner = func.instConst(src.data.un.a);
                break :blk (inner.op == .clz or inner.op == .ctz or inner.op == .popcnt) and
                    (inner.ty == .i32 or inner.ty == .i64);
            },
            else => false,
        },
        else => false,
    };
}

/// Cross-block zero-extension proof for `br_table` indices (`i8`/`i16`/`i32`).
/// Extends `isGuaranteedZeroExt64Single` to non-entry block parameters whose every incoming
/// non-self edge passes a value proven zero-extended by `isGuaranteedZeroExt64Single`.
pub fn isGuaranteedZeroExt64(func: *const Func, cfg: *const cfg_mod.Cfg, val_id: InstId, opts: IselOptions) bool {
    if (isGuaranteedZeroExt64Single(func, val_id, opts)) return true;
    const src = func.instConst(val_id);
    if (src.op != .block_param) return false;
    if (src.ty != .i8 and src.ty != .i16 and src.ty != .i32) return false;
    const bb = src.block;
    if (bb == .none or bb.index() == 0) return false;
    const param_idx = src.data.param_index;
    const preds = cfg.preds(bb);
    if (preds.len == 0) return false;

    var saw_non_self = false;
    for (preds) |p| {
        const ptid = func.blockConst(p).terminator() orelse return false;
        const pterm = func.instConst(ptid);
        switch (pterm.op) {
            .jmp => {
                if (pterm.data.jmp.target != bb) continue;
                const args = func.extraInsts(pterm.data.jmp.args);
                if (param_idx >= args.len) return false;
                const arg = args[param_idx];
                if (arg != val_id) {
                    if (!isGuaranteedZeroExt64Single(func, arg, opts)) return false;
                    saw_non_self = true;
                }
            },
            .br_if => {
                const br = func.getBrIf(pterm.data.br_if.payload);
                const edges = [2]struct { tgt: BlockId, args: ir.ExtraRange }{
                    .{ .tgt = br.then_bb, .args = br.then_args },
                    .{ .tgt = br.else_bb, .args = br.else_args },
                };
                for (edges) |e| {
                    if (e.tgt != bb) continue;
                    const args = func.extraInsts(e.args);
                    if (param_idx >= args.len) return false;
                    const arg = args[param_idx];
                    if (arg != val_id) {
                        if (!isGuaranteedZeroExt64Single(func, arg, opts)) return false;
                        saw_non_self = true;
                    }
                }
            },
            .br_table => {
                const view = func.getBrTable(pterm.data.br_table.payload);
                if (view.default_bb == bb) {
                    const args = func.extraInsts(view.default_args);
                    if (param_idx >= args.len) return false;
                    const arg = args[param_idx];
                    if (arg != val_id) {
                        if (!isGuaranteedZeroExt64Single(func, arg, opts)) return false;
                        saw_non_self = true;
                    }
                }
                for (0..view.case_count) |ci| {
                    const c = view.caseAt(func, @intCast(ci));
                    if (c.target != bb) continue;
                    const args = func.extraInsts(c.args);
                    if (param_idx >= args.len) return false;
                    const arg = args[param_idx];
                    if (arg != val_id) {
                        if (!isGuaranteedZeroExt64Single(func, arg, opts)) return false;
                        saw_non_self = true;
                    }
                }
            },
            else => return false,
        }
    }
    return saw_non_self;
}

pub fn select(
    gpa: Allocator,
    func: *const Func,
    cfg: *const cfg_mod.Cfg,
    opts: IselOptions,
) IselError!IselResult {
    if (func.target.ptr_bits != 64 or func.target.endian != .little) return error.Unsupported;
    if (func.blocks.items.len == 0) return error.Unsupported;
    if (func.gpu_shared_slots.items.len > 0) return error.Unsupported;

    // Validate live stack slots fit the 256 KiB frame model and supported alignment (<= 64B).
    // Note: non-escaping 32B vector slots promoted by `mem2reg` have `size == 0` and are skipped;
    // surviving 32B/64B-aligned slots dynamically realign `rsp` via `and rsp, -stack_align` while
    // keeping `rbp` anchored for epilogue teardown and incoming stack args (`[rbp + 16 + off]`).
    const max_slot_frame: u64 = 262144;
    var total_slot_bytes: u64 = 0;
    for (func.slots.items) |slot| {
        if (slot.size == 0) continue;
        const al: u64 = @max(slot.alignment, 1);
        if (al > 64 or !std.math.isPowerOfTwo(al) or slot.size > max_slot_frame) return error.Unsupported;
        total_slot_bytes = std.mem.alignForward(u64, total_slot_bytes + slot.size, al);
        if (total_slot_bytes > max_slot_frame) return error.Unsupported;
    }

    // Validate return types for `.auto` / SysV / Win64 ABI (0, 1 scalar/vector, or 2 scalar
    // GP/FP values in rax/rdx/xmm0/xmm1 per SysV AMD64 §3.2.3).
    if (func.ret_types.items.len > 2) return error.Unsupported;
    for (func.ret_types.items) |rt| {
        if (scalarRegClass(rt) == null) return error.Unsupported;
        if (func.ret_types.items.len == 2 and rt.isVector()) return error.Unsupported;
    }

    // Kernel GP-only mode (`-sse2` / `+soft_float`): reject any reachable float/vector IR
    // cleanly so downstream regalloc/emit_mir never touch XMM/YMM/x87 state.
    if (!opts.has_sse2) {
        for (func.ret_types.items) |rt| {
            if (rt.isFloat() or rt.isVector()) return error.Unsupported;
        }
        for (cfg.rpo) |bid| {
            const blk = func.blockConst(bid);
            for (blk.params.items) |pid| {
                const pty = func.instConst(pid).ty;
                if (pty.isFloat() or pty.isVector()) return error.Unsupported;
            }
            for (blk.insts.items) |iid| {
                const inst = func.instConst(iid);
                if (inst.ty.isFloat() or inst.ty.isVector()) return error.Unsupported;
                const FpChecker = struct {
                    f: *const Func,
                    fn visit(c: *@This(), ref: InstId) error{Unsupported}!void {
                        const rty = c.f.instConst(ref).ty;
                        if (rty.isFloat() or rty.isVector()) return error.Unsupported;
                    }
                };
                var chk: FpChecker = .{ .f = func };
                try func.forEachOperand(inst, &chk, error{Unsupported}, FpChecker.visit);
            }
        }
    }

    const allow_rbp = @import("frame_layout.zig").canOmitFramePointer(func, opts.omit_frame_pointer, opts.needs_stack_probe);
    const base_target_desc = switch (func.abi_cc) {
        .sysv => if (allow_rbp) xtarget.sysv_target_desc_omit_fp else xtarget.sysv_target_desc,
        .win64 => if (allow_rbp) xtarget.win64_target_desc_omit_fp else xtarget.win64_target_desc,
        .auto => if (opts.use_sysv_auto_regs)
            (if (opts.any_error_tracing)
                (if (allow_rbp) xtarget.auto_target_desc_kernel_err_trace_omit_fp else xtarget.auto_target_desc_kernel_err_trace)
            else
                (if (allow_rbp) xtarget.auto_target_desc_kernel_omit_fp else xtarget.auto_target_desc_kernel))
        else if (opts.any_error_tracing)
            (if (allow_rbp) xtarget.auto_target_desc_err_trace_omit_fp else xtarget.auto_target_desc_err_trace)
        else
            (if (allow_rbp) xtarget.auto_target_desc_omit_fp else xtarget.auto_target_desc),
        .aapcs64 => return error.Unsupported,
    };
    const enable_32_fp = opts.has_avx512f and opts.has_avx512vl;
    const target_desc = if (enable_32_fp) xtarget.withAvx512Regs(base_target_desc) else base_target_desc;

    var out: IselResult = .{
        .vfunc = mach.VFunc.init(func.name, target_desc),
    };
    errdefer out.deinit(gpa);

    const num_insts = func.insts.items.len;
    const num_blocks = func.blocks.items.len;

    // Count reachable uses of each SSA value for single-use and multi-use cmp-br fusion.
    const use_counts = try gpa.alloc(u32, num_insts);
    defer gpa.free(use_counts);
    @memset(use_counts, 0);
    const cmp_fusible_uses = try gpa.alloc(u32, num_insts);
    defer gpa.free(cmp_fusible_uses);
    @memset(cmp_fusible_uses, 0);

    for (cfg.rpo) |bid| {
        const blk = func.blockConst(bid);
        for (blk.insts.items) |iid| {
            const inst = func.instConst(iid);
            const UseCounter = struct {
                counts: []u32,
                fn visit(c: *@This(), ref: InstId) error{}!void {
                    c.counts[ref.index()] +|= 1;
                }
            };
            var c: UseCounter = .{ .counts = use_counts };
            func.forEachOperand(inst, &c, error{}, UseCounter.visit) catch unreachable;
            if (inst.op == .br_if) {
                cmp_fusible_uses[inst.data.br_if.cond.index()] +|= 1;
            } else if (inst.op == .select and scalarRegClass(inst.ty) == .gp) {
                cmp_fusible_uses[inst.data.select.cond.index()] +|= 1;
            }
        }
    }

    // Create 1:1 MBlocks matching ir.Func BlockIds.
    for (0..num_blocks) |bi| {
        const mb = try out.vfunc.addBlock(gpa);
        assert(mb.index() == bi);
        const mb_ptr = out.vfunc.block(mb);
        mb_ptr.loop_depth = @intCast(@min(cfg.loop_depth[bi], std.math.maxInt(u16)));
        const ssa_blk = func.blockConst(BlockId.fromIndex(@intCast(bi)));
        if (ssa_blk.is_cold) {
            mb_ptr.is_cold = true;
        } else if (ssa_blk.terminator()) |tid| {
            const top = func.instConst(tid).op;
            if (top == .trap or top == .unreach) {
                mb_ptr.is_cold = true;
            }
        }
    }

    // Map each SSA InstId -> VReg.
    const inst_vreg = try gpa.alloc(VReg, num_insts);
    defer gpa.free(inst_vreg);
    @memset(inst_vreg, .none);

    // Pre-allocate VRegs for all block parameters:
    // - bb0 params are mapped to fixed `.auto`, `.x86_64_sysv`, or `.x86_64_win` entry ABI regs.
    // - bb1..bbN params become MBlock params.
    const param_gprs: []const mach.PhysReg = switch (func.abi_cc) {
        .sysv => &xtarget.sysv_int_param_regs,
        .win64 => &xtarget.win64_int_param_regs,
        .auto => if (opts.use_sysv_auto_regs)
            (if (opts.any_error_tracing) xtarget.auto_int_param_regs_kernel[0..7] else &xtarget.auto_int_param_regs_kernel)
        else if (opts.any_error_tracing)
            xtarget.auto_int_param_regs[0..7]
        else
            &xtarget.auto_int_param_regs,
        .aapcs64 => unreachable,
    };
    const max_gp_params: usize = param_gprs.len;
    {
        const entry_blk = func.blockConst(BlockId.fromIndex(0));
        var entry_ops: std.ArrayListUnmanaged(Operand) = .empty;
        defer entry_ops.deinit(gpa);
        const StackArgDef = struct { vreg: VReg, off: u32, bs: u8, is_fp: bool };
        var stack_arg_defs: std.ArrayListUnmanaged(StackArgDef) = .empty;
        defer stack_arg_defs.deinit(gpa);

        var gp_i: usize = 0;
        var fp_i: usize = 0;
        var win64_pos: usize = 0;
        // Win64 reserves 32 bytes of caller shadow/home space above the return address,
        // so the 5th positional parameter sits at +32 (`[rbp + 48]` / `[rsp + frame + 40]`).
        var stack_param_off: u32 = if (func.abi_cc == .win64) 32 else 0;
        for (entry_blk.params.items) |pid| {
            const pty = func.instConst(pid).ty;
            if (pty == .v256 and !opts.has_avx2) return error.Unsupported;
            if (pty == .v512 and !opts.has_avx512f) return error.Unsupported;
            const rc = scalarRegClass(pty) orelse return error.Unsupported;
            const bs = scalarByteSize(pty) orelse return error.Unsupported;
            const preg: ?mach.PhysReg = if (func.abi_cc == .win64) blk: {
                if (win64_pos < 4) {
                    const r = switch (rc) {
                        .gp => xtarget.win64_int_param_regs[win64_pos],
                        .fp => xtarget.win64_fp_param_regs[win64_pos],
                    };
                    win64_pos += 1;
                    break :blk r;
                }
                win64_pos += 1;
                break :blk null;
            } else switch (rc) {
                .gp => blk: {
                    if (gp_i < max_gp_params) {
                        const r = param_gprs[gp_i];
                        gp_i += 1;
                        break :blk r;
                    }
                    break :blk null;
                },
                .fp => blk: {
                    if (fp_i < xtarget.auto_sse_param_regs.len) {
                        const r = xtarget.auto_sse_param_regs[fp_i];
                        fp_i += 1;
                        break :blk r;
                    }
                    break :blk null;
                },
            };
            const vr = try out.vfunc.addVReg(gpa, rc, bs);
            inst_vreg[pid.index()] = vr;
            if (preg) |r| {
                try entry_ops.append(gpa, .{
                    .vreg = vr,
                    .kind = .def,
                    .constraint = .{ .fixed = r },
                });
            } else {
                // Incoming stack parameter: SysV (>6 GP / >8 FP), Win64 (>4 positional),
                // or `.auto` (>8 GP / >8 FP) scalar params occupy 8-byte slots in left-to-right order.
                if (pty.isVector()) return error.Unsupported;
                const off = stack_param_off;
                stack_param_off = std.math.add(u32, off, 8) catch return error.Unsupported;
                if (off > std.math.maxInt(i32) - 64) return error.Unsupported;
                try stack_arg_defs.append(gpa, .{
                    .vreg = vr,
                    .off = off,
                    .bs = bs,
                    .is_fp = rc == .fp,
                });
            }
        }
        if (entry_ops.items.len > 0) {
            _ = try out.vfunc.appendInst(gpa, MBlockId.fromIndex(0), @backingInt(X86Op.entry_args), entry_ops.items, .{});
        }
        if (stack_arg_defs.items.len > 0) {
            out.has_arg_addr = true;
            for (stack_arg_defs.items) |sa| {
                const mem_idx: u32 = @intCast(out.mem_ops.items.len);
                try out.mem_ops.append(gpa, .{
                    .disp = @intCast(sa.off),
                    .byte_size = sa.bs,
                    .is_fp = sa.is_fp,
                });
                _ = try out.vfunc.appendInst(gpa, MBlockId.fromIndex(0), @backingInt(X86Op.load_arg), &.{
                    .{ .vreg = sa.vreg, .kind = .def },
                }, .{ .payload = mem_idx });
            }
        }
    }

    for (1..num_blocks) |bi| {
        const blk = func.blockConst(BlockId.fromIndex(@intCast(bi)));
        const mb = MBlockId.fromIndex(@intCast(bi));
        for (blk.params.items) |pid| {
            const pty = func.instConst(pid).ty;
            if (pty == .v256 and !opts.has_avx2) return error.Unsupported;
            if (pty == .v512 and !opts.has_avx512f) return error.Unsupported;
            const rc = scalarRegClass(pty) orelse return error.Unsupported;
            const bs = scalarByteSize(pty) orelse return error.Unsupported;
            const vr = try out.vfunc.addBlockParam(gpa, mb, rc, bs);
            inst_vreg[pid.index()] = vr;
        }
    }

    // Track fused compare instructions and fused zext(load) so they aren't emitted twice.
    const fused_cmp = try gpa.alloc(bool, num_insts);
    defer gpa.free(fused_cmp);
    @memset(fused_cmp, false);

    const fused_zext_load = try gpa.alloc(bool, num_insts);
    defer gpa.free(fused_zext_load);
    @memset(fused_zext_load, false);
    const fused_cmp_load = try gpa.alloc(bool, num_insts);
    defer gpa.free(fused_cmp_load);
    @memset(fused_cmp_load, false);
    const fused_cmp_ext = try gpa.alloc(bool, num_insts);
    defer gpa.free(fused_cmp_ext);
    @memset(fused_cmp_ext, false);
    const br_if_mem_imm = try gpa.alloc(BrIfMemImm, num_insts);
    defer gpa.free(br_if_mem_imm);
    @memset(br_if_mem_imm, .{});

    for (cfg.rpo) |bid| {
        const blk = func.blockConst(bid);
        for (blk.insts.items, 0..) |iid, ii| {
            const inst = func.instConst(iid);
            if (inst.op == .stack_addr) {
                const al = @max(func.slots.items[inst.data.slot_off.slot.index()].alignment, 1);
                if (al > 64 or !std.math.isPowerOfTwo(al)) return error.Unsupported;
            }
            if ((inst.op == .zext or inst.op == .sext) and ii > 0) {
                const src_id = inst.data.un.a;
                if (blk.insts.items[ii - 1] == src_id and use_counts[src_id.index()] == 1) {
                    const src_inst = func.instConst(src_id);
                    const src_ok = src_inst.op == .load and (src_inst.ty == .i8 or src_inst.ty == .i16 or src_inst.ty == .i32);
                    const dst_ok = if (inst.op == .sext)
                        (inst.ty == .i32 or inst.ty == .i64) and (scalarByteSize(src_inst.ty) orelse 8) < (scalarByteSize(inst.ty) orelse 0)
                    else
                        true;
                    if (src_ok and dst_ok and !isUnextLoadRip(func, src_inst, opts)) {
                        const is_pic_sym = inst.op == .sext and !opts.allowDirectSymPc32() and
                            matchDirectSymLoad(func, src_inst.data.load.ptr, src_inst.data.load.off, scalarByteSize(src_inst.ty) orelse 8, false) != null;
                        if (!is_pic_sym) {
                            fused_zext_load[src_id.index()] = true;
                        }
                    }
                }
            }
            if (inst.op == .icmp and use_counts[iid.index()] > 1 and
                cmp_fusible_uses[iid.index()] == use_counts[iid.index()])
            {
                // Multi-use GP `icmp` consumed exclusively by `br_if`/`select`:
                // rematerializing `cmp; jcc`/`cmovcc` at each use eliminates `setcc`, `test`,
                // and the materialized `i1` live range.
                // - `icmp(reg, imm32)` always has `<= 0` net GP register pressure.
                // - `icmp(reg, reg)` is fused when at least one operand is already used
                //   elsewhere (`use_counts > 1`, e.g. `pos < len` in loops) so we never
                //   replace 1 `i1` flag with 2 otherwise-dead GP registers across blocks.
                // Exclude `matchAsciiVreduceCmp` so `vpmovmskb` is never duplicated.
                const lhs_ty = func.instConst(inst.data.icmp.a).ty;
                if (scalarRegClass(lhs_ty) == .gp and matchAsciiVreduceCmp(func, inst, opts) == null) {
                    if (scalarByteSize(lhs_ty)) |bs| {
                        const has_imm = constI32Func(func, inst.data.icmp.b, bs) != null or
                            constI32Func(func, inst.data.icmp.a, bs) != null;
                        const shared_op = use_counts[inst.data.icmp.a.index()] > 1 or
                            use_counts[inst.data.icmp.b.index()] > 1;
                        if (has_imm or shared_op) {
                            fused_cmp[iid.index()] = true;
                        }
                    }
                }
            }
            if (inst.op == .select and scalarRegClass(inst.ty) == .gp) {
                const cond_id = inst.data.select.cond;
                const cond_inst = func.instConst(cond_id);
                if (cond_inst.op == .icmp and cond_inst.block == bid and use_counts[cond_id.index()] == 1) {
                    const lhs_ty = func.instConst(cond_inst.data.icmp.a).ty;
                    if (scalarByteSize(lhs_ty) != null) {
                        fused_cmp[cond_id.index()] = true;
                    }
                }
            }
        }
        if (blk.insts.items.len > 0) {
            const term_id = blk.insts.items[blk.insts.items.len - 1];
            const term = func.instConst(term_id);
            if (term.op == .br_if) {
                const cond_id = term.data.br_if.cond;
                const cond_inst = func.instConst(cond_id);
                if (cond_inst.block == bid and use_counts[cond_id.index()] == 1 and
                    (cond_inst.op == .icmp or cond_inst.op == .fcmp))
                {
                    fused_cmp[cond_id.index()] = true;
                    if (cond_inst.op == .icmp) {
                        const lhs_ty = func.instConst(cond_inst.data.icmp.a).ty;
                        if (lhs_ty != .i1 and scalarRegClass(lhs_ty) == .gp) {
                            if (scalarByteSize(lhs_ty)) |bs| {
                                // Rank 5: fused `br_if(icmp(load [mem] | zext/sext(load [mem]), iconst))`
                                // -> single `cmp $imm, [mem]; jcc` (never using static `.uav`/`.nav` SIB
                                // because trailing immediates would shift the disp32 relocation offset!).
                                if (matchBrIfMemImmCandidate(func, cond_inst, bid, use_counts)) |cand| {
                                    if (isBarrierFreeBetween(func, blk.insts.items, cand.ld, blk.insts.items.len - 1)) {
                                        fused_zext_load[cand.ld.index()] = false;
                                        fused_cmp_load[cand.ld.index()] = true;
                                        if (cand.ext != .none) fused_cmp_ext[cand.ext.index()] = true;
                                        br_if_mem_imm[cond_id.index()] = cand;
                                    }
                                } else if (matchBrIfTestMemImmCandidate(func, cond_inst, bid, use_counts)) |cand| {
                                    if (isBarrierFreeBetween(func, blk.insts.items, cand.ld, blk.insts.items.len - 1)) {
                                        fused_zext_load[cand.ld.index()] = false;
                                        fused_cmp_load[cand.ld.index()] = true;
                                        if (cand.ext != .none) fused_cmp_ext[cand.ext.index()] = true;
                                        if (cand.bit_and != .none) fused_cmp_ext[cand.bit_and.index()] = true;
                                        br_if_mem_imm[cond_id.index()] = cand;
                                    }
                                } else if (constI32Func(func, cond_inst.data.icmp.b, bs) == null and
                                    constI32Func(func, cond_inst.data.icmp.a, bs) == null)
                                {
                                    const cands = [2]InstId{ cond_inst.data.icmp.b, cond_inst.data.icmp.a };
                                    for (cands) |cand_id| {
                                        const ci_ld = func.instConst(cand_id);
                                        if (ci_ld.op != .load or ci_ld.block != bid or use_counts[cand_id.index()] != 1) continue;
                                        if (fused_zext_load[cand_id.index()] or ci_ld.ty != lhs_ty) continue;
                                        if (ci_ld.data.load.flags.is_volatile or ci_ld.data.load.flags.is_atomic) continue;
                                        if (matchMemAddr(func, ci_ld.data.load.ptr, ci_ld.data.load.off, use_counts) == .stack) continue;
                                        if (isBarrierFreeBetween(func, blk.insts.items, cand_id, blk.insts.items.len - 1)) {
                                            fused_cmp_load[cand_id.index()] = true;
                                            break;
                                        }
                                    }
                                }
                            }
                        }
                    }
                } else if (cond_inst.block == bid and use_counts[cond_id.index()] == 1) {
                    // Direct boolean memory test `br_if(load.i1 [mem])` -> `cmpb $0, [mem]; jne/je`
                    // (e.g. PostgreSQL `MemoryContextReset`'s `if (!context->isReset)`), and bit-0 test
                    // `br_if(trunc(load.{i8,i16,i32,i64} [mem], .i1))` -> `testb $1, [mem]; jne/je`.
                    // Guarded identically to `matchBrIfMemImmCandidate` (single-use, same block,
                    // non-volatile/non-atomic, zero barriers between load and `br_if`).
                    if (cond_inst.op == .load and cond_inst.ty == .i1 and
                        !cond_inst.data.load.flags.is_volatile and !cond_inst.data.load.flags.is_atomic and
                        isBarrierFreeBetween(func, blk.insts.items, cond_id, blk.insts.items.len - 1))
                    {
                        fused_cmp[cond_id.index()] = true;
                        fused_zext_load[cond_id.index()] = false;
                        fused_cmp_load[cond_id.index()] = true;
                        br_if_mem_imm[cond_id.index()] = .{
                            .ld = cond_id,
                            .cond = .ne,
                            .byte_size = 1,
                            .imm32 = 0,
                        };
                    } else if (cond_inst.op == .trunc and cond_inst.ty == .i1 and func.target.endian == .little) {
                        const ld_id = cond_inst.data.un.a;
                        const ld = func.instConst(ld_id);
                        if (ld.op == .load and ld.block == bid and use_counts[ld_id.index()] == 1 and
                            (ld.ty == .i8 or ld.ty == .i16 or ld.ty == .i32 or ld.ty == .i64) and
                            !ld.data.load.flags.is_volatile and !ld.data.load.flags.is_atomic and
                            isBarrierFreeBetween(func, blk.insts.items, ld_id, blk.insts.items.len - 1))
                        {
                            fused_cmp[cond_id.index()] = true;
                            fused_zext_load[ld_id.index()] = false;
                            fused_cmp_load[ld_id.index()] = true;
                            br_if_mem_imm[cond_id.index()] = .{
                                .ld = ld_id,
                                .is_bit_test = true,
                                .cond = .ne,
                                .byte_size = 1,
                                .imm32 = 1,
                            };
                        }
                    }
                }
            }
        }
    }

    // Fuse `call_indirect(load(addr), ...)` -> `call_indirect_mem` / `tail_call_indirect_mem`.
    const call_mem_ld = try gpa.alloc(InstId, num_insts);
    defer gpa.free(call_mem_ld);
    @memset(call_mem_ld, .none);
    {
        for (cfg.rpo) |bid| {
            const blk = func.blockConst(bid);
            const insts = blk.insts.items;
            for (insts, 0..) |iid, ci| {
                const inst = func.instConst(iid);
                if (inst.op != .call_indirect) continue;
                const raw_args = func.extraInsts(inst.data.call.args);
                if (raw_args.len == 0) continue;
                const ld_id = raw_args[0];
                const ld = func.instConst(ld_id);
                if (ld.op != .load or ld.block != bid or use_counts[ld_id.index()] != 1) continue;
                if (ld.ty != .ptr and ld.ty != .i64) continue;
                if (ld.data.load.flags.is_volatile or ld.data.load.flags.is_atomic) continue;
                if (fused_zext_load[ld_id.index()] or fused_cmp_load[ld_id.index()]) continue;
                if (!isBarrierFreeBetween(func, insts, ld_id, ci)) continue;
                const addr = matchMemAddr(func, ld.data.load.ptr, ld.data.load.off, use_counts);
                const is_sib = switch (addr) {
                    .reg, .reg_disp => false,
                    .sib => |s| blk_sib: {
                        if (s.base == s.index) continue;
                        break :blk_sib true;
                    },
                    .stack, .stack_sib => continue,
                };
                const sysv_varargs = inst.data.call.sysv_varargs_fp_count;
                const is_tail_pos = (!opts.any_error_tracing and !func.a64_sret and func.call_stack_bytes == 0) and ci + 2 == insts.len;
                // Forbid `tail_call_indirect_mem` when the function has any stack slots so a
                // pointer derived from a local slot (e.g. `select(&slotA, &slotB)`) cannot be
                // dereferenced after the epilogue pops the frame. Pure dispatchers (`pfree`,
                // `repalloc_extended`) have `slots.len == 0` and still fuse to `jmp *mem`.
                if (is_tail_pos and func.slots.items.len > 0) continue;
                const is_sysv_call = inst.data.call.cc == @backingInt(std.builtin.CallingConvention.Tag.x86_64_sysv);
                if (sysv_varargs != .none) continue;
                if (is_tail_pos) {
                    // Check exact caller-saved register budget for `tail_call_indirect_mem`:
                    // SysV non-varargs has `rax, r11` (2); `.auto` needs 1 or 2 unused caller-saved int param regs.
                    if (!is_sysv_call) {
                        const call_int_regs: []const mach.PhysReg = if (opts.use_sysv_auto_regs)
                            &xtarget.auto_int_param_regs_kernel
                        else
                            &xtarget.auto_int_param_regs;
                        var gp_i: usize = 0;
                        for (raw_args[1..]) |a| {
                            if (scalarRegClass(func.instConst(a).ty) == .gp) gp_i += 1;
                        }
                        const need: usize = if (is_sib) 2 else 1;
                        if (gp_i + need > call_int_regs.len) continue;
                    }
                }
                fused_cmp_load[ld_id.index()] = true;
                call_mem_ld[iid.index()] = ld_id;
            }
        }
    }

    // VEX `vbin(reg, load128/load256)` memory-operand fusion:
    // Both 128-bit VEX (`has_avx`) and 256-bit VEX (`has_avx2`) packed ALU memory operands
    // require ZERO alignment (unlike legacy SSE2 `addps`/`paddd` which fault on unaligned 16B).
    const fused_vbin_load = try gpa.alloc(bool, num_insts);
    defer gpa.free(fused_vbin_load);
    @memset(fused_vbin_load, false);
    const vbin_fused_mem = try gpa.alloc(InstId, num_insts);
    defer gpa.free(vbin_fused_mem);
    @memset(vbin_fused_mem, .none);

    if (opts.has_avx) {
        // Reserve multi-node vector fusions (`vpdpwssd`, `vrotate`, `vfunnel`, `vpternlog`,
        // `vpandn`) before fusing loads into `vbin`, so load folding never steals an operand
        // from a stronger 1-instruction AVX-512 / VEX fusion.
        const vpandn_reserved = try gpa.alloc(bool, num_insts);
        defer gpa.free(vpandn_reserved);
        @memset(vpandn_reserved, false);
        for (cfg.rpo) |bid| {
            for (func.blockConst(bid).insts.items) |iid| {
                const inst = func.instConst(iid);
                if (matchVpdpWssd(func, inst, use_counts, &.{}, opts)) |dp| {
                    vpandn_reserved[iid.index()] = true;
                    vpandn_reserved[dp.madd_id.index()] = true;
                } else if (matchVrotate(func, inst, use_counts, opts)) |rot| {
                    vpandn_reserved[iid.index()] = true;
                    vpandn_reserved[rot.consumed[0].index()] = true;
                    vpandn_reserved[rot.consumed[1].index()] = true;
                } else if (matchVfunnel(func, inst, use_counts, opts)) |fnl| {
                    vpandn_reserved[iid.index()] = true;
                    vpandn_reserved[fnl.consumed[0].index()] = true;
                    vpandn_reserved[fnl.consumed[1].index()] = true;
                } else if (matchVpternlog(func, inst, use_counts, &.{}, opts)) |tl| {
                    vpandn_reserved[iid.index()] = true;
                    for (tl.consumed[0..tl.consumed_len]) |cid| {
                        if (cid != .none) vpandn_reserved[cid.index()] = true;
                    }
                } else if (matchVpandn(func, inst, use_counts, &.{})) |pn| {
                    vpandn_reserved[iid.index()] = true;
                    vpandn_reserved[pn.xor_id.index()] = true;
                }
            }
        }
        for (cfg.rpo) |bid| {
            const blk = func.blockConst(bid);
            const insts = blk.insts.items;
            for (insts, 0..) |iid, cur_pos| {
                if (vpandn_reserved[iid.index()]) continue;
                const inst = func.instConst(iid);
                if (inst.op != .vbin or !inst.ty.isVector()) continue;
                const vb = inst.data.vbin;
                if (!isVbinSupported(vb.op, vb.elem, inst.ty, opts)) continue;
                const is_comm = vb.op != .sub and vb.op != .div;
                const cands: [2]InstId = if (is_comm) .{ vb.b, vb.a } else .{ vb.b, .none };
                for (cands) |cand_id| {
                    if (cand_id == .none) continue;
                    const ci_ld = func.instConst(cand_id);
                    if (ci_ld.op != .load or ci_ld.ty != inst.ty or ci_ld.block != bid) continue;
                    if (use_counts[cand_id.index()] != 1) continue;
                    if (ci_ld.data.load.flags.is_volatile or ci_ld.data.load.flags.is_atomic) continue;
                    if (matchArgAddrLoad(func, ci_ld) != null) continue;
                    if (fused_zext_load[cand_id.index()] or fused_cmp_load[cand_id.index()] or fused_vbin_load[cand_id.index()]) continue;
                    if (isBarrierFreeBetween(func, insts, cand_id, cur_pos)) {
                        fused_vbin_load[cand_id.index()] = true;
                        vbin_fused_mem[iid.index()] = cand_id;
                        break;
                    }
                }
            }
        }
    }

    // FMA3 memory-operand fusion (`vfmadd{132,213,231}{ss,sd,ps,pd}`):
    // Fuses a single-use, same-block, barrier-free `.load` directly into the `rm` (3rd) slot
    // of scalar `.fma` (`f32`/`f64`) and vector `.vfma` (`v128`/`v256`; VEX memory operands
    // have no alignment requirement). Prefers fusing a multiplicand (`b`, then `a`) over `c`
    // so accumulator loops keep `c` in-register and emit `vfmadd231* acc, a, [mem_b]`.
    const fused_fma_load = try gpa.alloc(bool, num_insts);
    defer gpa.free(fused_fma_load);
    @memset(fused_fma_load, false);
    const fma_fused_mem = try gpa.alloc(InstId, num_insts);
    defer gpa.free(fma_fused_mem);
    @memset(fma_fused_mem, .none);

    if (opts.has_fma) {
        for (cfg.rpo) |bid| {
            const blk = func.blockConst(bid);
            const insts = blk.insts.items;
            for (insts, 0..) |iid, cur_pos| {
                const inst = func.instConst(iid);
                const cands: [3]InstId = switch (inst.op) {
                    .fma => if (inst.ty == .f32 or inst.ty == .f64)
                        .{ inst.data.fma.b, inst.data.fma.a, inst.data.fma.c }
                    else
                        continue,
                    .vfma => if (inst.ty == .v128 or (inst.ty == .v256 and opts.has_avx2) or (inst.ty == .v512 and opts.has_avx512f))
                        .{ inst.data.vfma.b, inst.data.vfma.a, inst.data.vfma.c }
                    else
                        continue,
                    else => continue,
                };
                for (cands) |cand_id| {
                    const ci_ld = func.instConst(cand_id);
                    if (ci_ld.op != .load or ci_ld.ty != inst.ty or ci_ld.block != bid) continue;
                    if (use_counts[cand_id.index()] != 1) continue;
                    if (ci_ld.data.load.flags.is_volatile or ci_ld.data.load.flags.is_atomic) continue;
                    if (matchArgAddrLoad(func, ci_ld) != null) continue;
                    if (fused_zext_load[cand_id.index()] or fused_cmp_load[cand_id.index()] or
                        fused_vbin_load[cand_id.index()] or fused_fma_load[cand_id.index()]) continue;
                    if (isBarrierFreeBetween(func, insts, cand_id, cur_pos)) {
                        fused_fma_load[cand_id.index()] = true;
                        fma_fused_mem[iid.index()] = cand_id;
                        break;
                    }
                }
            }
        }
    }

    // Memory-operand `vsplat` broadcast fusion:
    // Fuses a single-use, same-block, barrier-free scalar `.load` directly into 1-instruction
    // `vbroadcastss`/`vbroadcastsd`/`vmovddup` (AVX FP) or `vpbroadcastb/w/d/q` (AVX2 INT).
    const fused_vsplat_load = try gpa.alloc(bool, num_insts);
    defer gpa.free(fused_vsplat_load);
    @memset(fused_vsplat_load, false);
    const vsplat_fused_mem = try gpa.alloc(InstId, num_insts);
    defer gpa.free(vsplat_fused_mem);
    @memset(vsplat_fused_mem, .none);

    if (opts.has_avx or opts.has_avx2) {
        for (cfg.rpo) |bid| {
            const blk = func.blockConst(bid);
            const insts = blk.insts.items;
            for (insts, 0..) |iid, cur_pos| {
                const inst = func.instConst(iid);
                if (inst.op != .vsplat) continue;
                if (inst.ty == .v256 and !opts.has_avx2) continue;
                if (inst.ty == .v512 and !opts.has_avx512f) continue;
                if (!inst.ty.isVector()) continue;
                const elem = inst.data.vsplat.elem;
                if (inst.ty == .v512 and (elem == .i8 or elem == .i16) and !opts.has_avx512bw) continue;
                const is_fp_elem = elem == .f32 or elem == .f64;
                if (is_fp_elem) {
                    if (!(inst.ty == .v256 or inst.ty == .v512 or opts.has_avx)) continue;
                } else {
                    if (!opts.has_avx2) continue;
                }
                const cand_id = inst.data.vsplat.a;
                const ci_ld = func.instConst(cand_id);
                if (ci_ld.op != .load or ci_ld.ty != elem.scalarType() or ci_ld.block != bid) continue;
                if (use_counts[cand_id.index()] != 1) continue;
                if (ci_ld.data.load.flags.is_volatile or ci_ld.data.load.flags.is_atomic) continue;
                if (matchArgAddrLoad(func, ci_ld) != null) continue;
                if (fused_zext_load[cand_id.index()] or fused_cmp_load[cand_id.index()] or
                    fused_vbin_load[cand_id.index()] or fused_fma_load[cand_id.index()] or
                    fused_vsplat_load[cand_id.index()]) continue;
                if (isBarrierFreeBetween(func, insts, cand_id, cur_pos)) {
                    fused_vsplat_load[cand_id.index()] = true;
                    vsplat_fused_mem[iid.index()] = cand_id;
                }
            }
        }
    }

    // GP memory-destination RMW fusion:
    // - Direct (`i8`/`i16`/`i32`/`i64`): `ld = load [addr]; op = alu(ld, rhs); store [addr], op`
    // - Widened (`i8`/`i16`/`i32`, e.g. PG `heap_fill_tuple`'s `trunc16(and32(zext32(load16), 0xfff8))`):
    //   `ld = load [addr]; ext = zext/sext(ld); op = alu(ext, rhs); tr = trunc(op); store [addr], tr`
    // Same block, single-use chain, non-volatile/non-atomic, exact same `(ptr, off, width)`,
    // and zero intervening stores/calls/barriers/traps -> single `add/sub/and/or/xor [mem], imm/reg`.
    // Runs BEFORE `gp_alu_fused_mem` so histogram & bitfield loops fuse all ops into 1 insn!
    const fused_rmw_load = try gpa.alloc(bool, num_insts);
    defer gpa.free(fused_rmw_load);
    @memset(fused_rmw_load, false);
    const fused_rmw_alu = try gpa.alloc(bool, num_insts);
    defer gpa.free(fused_rmw_alu);
    @memset(fused_rmw_alu, false);
    const rmw_store_match = try gpa.alloc(RmwStoreInfo, num_insts);
    defer gpa.free(rmw_store_match);
    @memset(rmw_store_match, .{});

    for (cfg.rpo) |bid| {
        const blk = func.blockConst(bid);
        const insts = blk.insts.items;
        for (insts, 0..) |st_id, st_pos| {
            const st_inst = func.instConst(st_id);
            if (st_inst.op != .store) continue;
            if (st_inst.data.store.flags.is_volatile or st_inst.data.store.flags.is_atomic) continue;
            const st_val_id = st_inst.data.store.val;
            const st_val_inst = func.instConst(st_val_id);
            const store_ty = st_val_inst.ty;
            if (store_ty != .i8 and store_ty != .i16 and store_ty != .i32 and store_ty != .i64) continue;
            if (st_val_inst.block != bid or use_counts[st_val_id.index()] != 1) continue;

            // Unwrap optional single-use `trunc(alu(...))` wrapper for narrow RMW ops.
            const trunc_id: InstId = if (st_val_inst.op == .trunc) st_val_id else .none;
            const alu_id: InstId = if (trunc_id != .none) st_val_inst.data.un.a else st_val_id;
            const alu_inst = func.instConst(alu_id);
            if (alu_inst.block != bid or use_counts[alu_id.index()] != 1) continue;
            if (trunc_id != .none) {
                const st_bs = scalarByteSize(store_ty) orelse continue;
                const alu_bs = scalarByteSize(alu_inst.ty) orelse continue;
                if (alu_inst.ty != .i16 and alu_inst.ty != .i32 and alu_inst.ty != .i64) continue;
                if (alu_bs <= st_bs) continue;
            }
            const is_comm = switch (alu_inst.op) {
                .add, .bit_and, .bit_or, .bit_xor => true,
                .sub => false,
                else => continue,
            };
            const cands: [2]struct { lhs: InstId, rhs: InstId } = if (is_comm) .{
                .{ .lhs = alu_inst.data.bin.a, .rhs = alu_inst.data.bin.b },
                .{ .lhs = alu_inst.data.bin.b, .rhs = alu_inst.data.bin.a },
            } else .{
                .{ .lhs = alu_inst.data.bin.a, .rhs = alu_inst.data.bin.b },
                .{ .lhs = .none, .rhs = .none },
            };
            for (cands) |cand| {
                if (cand.lhs == .none) continue;
                var ext_id: InstId = .none;
                var ld_id: InstId = cand.lhs;
                if (trunc_id != .none) {
                    const ext_inst = func.instConst(cand.lhs);
                    if ((ext_inst.op != .zext and ext_inst.op != .sext) or
                        ext_inst.block != bid or use_counts[cand.lhs.index()] != 1) continue;
                    ext_id = cand.lhs;
                    ld_id = ext_inst.data.un.a;
                }
                const ld_inst = func.instConst(ld_id);
                if (ld_inst.op != .load or ld_inst.ty != store_ty or ld_inst.block != bid) continue;
                if (use_counts[ld_id.index()] != 1) continue;
                if (ld_inst.data.load.flags.is_volatile or ld_inst.data.load.flags.is_atomic) continue;
                if (ld_inst.data.load.ptr != st_inst.data.store.ptr or ld_inst.data.load.off != st_inst.data.store.off) continue;
                // In widened mode, `fused_zext_load[ld_id]` may have been claimed by `ext_id`;
                // allow reclaiming it here (clearing `fused_zext_load[ld_id]` below).
                if ((ext_id == .none and fused_zext_load[ld_id.index()]) or fused_cmp_load[ld_id.index()] or
                    fused_vbin_load[ld_id.index()] or fused_fma_load[ld_id.index()] or
                    fused_vsplat_load[ld_id.index()] or fused_rmw_load[ld_id.index()]) continue;

                // Soundness: the fused RMW instruction executes in place at `st_pos` (NOT `ld_pos`),
                // so only `ld` moves down while the store stays fixed at `st_pos`. Intervening plain
                // non-volatile `.read` loads still execute before the store and observe the pre-store
                // memory value; `isBarrierFreeBetween` blocks all writes, barriers (incl. `.tls_addr`),
                // and potentially trapping instructions between `ld_id` and `st_pos`.
                if (isBarrierFreeBetween(func, insts, ld_id, st_pos)) {
                    if (ext_id != .none) {
                        fused_zext_load[ld_id.index()] = false;
                        fused_rmw_alu[ext_id.index()] = true;
                    }
                    if (trunc_id != .none) {
                        fused_rmw_alu[trunc_id.index()] = true;
                    }
                    fused_rmw_load[ld_id.index()] = true;
                    fused_rmw_alu[alu_id.index()] = true;
                    rmw_store_match[st_id.index()] = .{
                        .ld = ld_id,
                        .alu = alu_id,
                        .rhs = cand.rhs,
                    };
                    break;
                }
            }
        }
    }

    // 2-limb 128-bit (and 64-bit) carry/borrow fusion (`add; adc` / `sub; sbb`).
    // Discovered BEFORE `gp_alu_fused_mem` so 2-limb carry pairs are never broken by load fusion.
    var add_sub_carry_plans: std.ArrayListUnmanaged(AddSubCarryPlan) = .empty;
    defer add_sub_carry_plans.deinit(gpa);
    const add_sub_carry_idx = try gpa.alloc(u32, num_insts);
    defer gpa.free(add_sub_carry_idx);
    @memset(add_sub_carry_idx, NONE_CARRY_PLAN);
    const fused_carry_absorbed = try gpa.alloc(bool, num_insts);
    defer gpa.free(fused_carry_absorbed);
    @memset(fused_carry_absorbed, false);
    {
        const inst_pos = try gpa.alloc(u32, num_insts);
        defer gpa.free(inst_pos);
        @memset(inst_pos, std.math.maxInt(u32));
        for (cfg.rpo) |bid| {
            try matchAddSubCarryInBlock(
                gpa,
                func,
                bid,
                use_counts,
                fused_rmw_alu,
                inst_pos,
                &add_sub_carry_plans,
                add_sub_carry_idx,
                fused_carry_absorbed,
            );
        }
    }

    // GP `alu(reg, load32/64)` memory-operand fusion (`add`/`sub`/`and`/`or`/`xor`
    // directly against `[base + idx*scale + disp]`, `[base + disp]`, or `[rbp - slot + disp]`).
    const fused_gp_alu_load = try gpa.alloc(bool, num_insts);
    defer gpa.free(fused_gp_alu_load);
    @memset(fused_gp_alu_load, false);
    const gp_alu_fused_mem = try gpa.alloc(InstId, num_insts);
    defer gpa.free(gp_alu_fused_mem);
    @memset(gp_alu_fused_mem, .none);

    for (cfg.rpo) |bid| {
        const blk = func.blockConst(bid);
        const insts = blk.insts.items;
        for (insts, 0..) |iid, cur_pos| {
            if (fused_rmw_alu[iid.index()] or add_sub_carry_idx[iid.index()] != NONE_CARRY_PLAN or fused_carry_absorbed[iid.index()]) continue;
            const inst = func.instConst(iid);
            if (inst.ty != .i32 and inst.ty != .i64) continue;
            const is_comm = switch (inst.op) {
                .add, .bit_and, .bit_or, .bit_xor => true,
                .sub => false,
                else => continue,
            };
            // Let BMI1 `blsr`/`blsi`/`blsmsk`, `andn`, BMI2 `bzhi`, and single-limb `cmp; adc/sbb`
            // handle bit-manipulation & carry idioms rather than fusing a load into `add/sub/and/xor`.
            if (matchBmi1Bls(func, inst, opts) != null or matchAndn(func, inst, opts) != null or
                matchBzhi(func, inst, opts, use_counts) != null or matchCmpCarryAlu(func, inst, use_counts) != null) continue;
            const bs = scalarByteSize(inst.ty) orelse continue;
            // If either operand already folds as an immediate, keep immediate encoding
            // (so `add(1, single_use_load)` never gets fused before `matchIndexDelta` peels it).
            if (constI32Func(func, inst.data.bin.b, bs) != null or
                (is_comm and constI32Func(func, inst.data.bin.a, bs) != null)) continue;
            const cands: [2]InstId = if (is_comm) .{ inst.data.bin.b, inst.data.bin.a } else .{ inst.data.bin.b, .none };
            for (cands) |cand_id| {
                if (cand_id == .none) continue;
                const ci_ld = func.instConst(cand_id);
                if (ci_ld.op != .load or ci_ld.ty != inst.ty or ci_ld.block != bid) continue;
                if (use_counts[cand_id.index()] != 1) continue;
                if (ci_ld.data.load.flags.is_volatile or ci_ld.data.load.flags.is_atomic) continue;
                if (matchArgAddrLoad(func, ci_ld) != null) continue;
                if (fused_zext_load[cand_id.index()] or fused_cmp_load[cand_id.index()] or
                    fused_vbin_load[cand_id.index()] or fused_fma_load[cand_id.index()] or
                    fused_vsplat_load[cand_id.index()] or fused_gp_alu_load[cand_id.index()] or
                    fused_rmw_load[cand_id.index()]) continue;
                if (isBarrierFreeBetween(func, insts, cand_id, cur_pos)) {
                    fused_gp_alu_load[cand_id.index()] = true;
                    gp_alu_fused_mem[iid.index()] = cand_id;
                    break;
                }
            }
        }
    }

    // Fused big-endian `movbe` load/store matching (when `opts.has_movbe`, 16/32/64-bit,
    // non-volatile, non-atomic, same block, single-use, barrier-free).
    // Match `movbe_load` first and forbid `movbe_store` from claiming a `bswap` whose
    // source load is already fused into `movbe_load`, preventing a dropped load on
    // `store(dst, bswap(load(src)))`.
    const fused_bswap_load = try gpa.alloc(bool, num_insts);
    defer gpa.free(fused_bswap_load);
    @memset(fused_bswap_load, false);
    const fused_bswap_store = try gpa.alloc(bool, num_insts);
    defer gpa.free(fused_bswap_store);
    @memset(fused_bswap_store, false);
    const movbe_store_bswap = try gpa.alloc(InstId, num_insts);
    defer gpa.free(movbe_store_bswap);
    @memset(movbe_store_bswap, .none);

    if (opts.has_movbe) {
        for (cfg.rpo) |bid| {
            const blk = func.blockConst(bid);
            const insts = blk.insts.items;
            for (insts, 0..) |iid, cur_pos| {
                const inst = func.instConst(iid);
                if (inst.op == .bswap and (inst.ty == .i32 or inst.ty == .i64)) {
                    const ld_id = inst.data.un.a;
                    const ld = func.instConst(ld_id);
                    if (ld.op == .load and ld.ty == inst.ty and ld.block == bid and
                        use_counts[ld_id.index()] == 1 and
                        !ld.data.load.flags.is_volatile and !ld.data.load.flags.is_atomic and
                        !fused_zext_load[ld_id.index()] and !fused_cmp_load[ld_id.index()] and
                        !fused_vbin_load[ld_id.index()] and !fused_fma_load[ld_id.index()] and
                        !fused_vsplat_load[ld_id.index()] and !fused_gp_alu_load[ld_id.index()] and
                        !fused_rmw_load[ld_id.index()] and !fused_bswap_load[ld_id.index()] and
                        isBarrierFreeBetween(func, insts, ld_id, cur_pos))
                    {
                        fused_bswap_load[ld_id.index()] = true;
                    }
                } else if (inst.op == .store and !inst.data.store.flags.is_volatile and !inst.data.store.flags.is_atomic and
                    rmw_store_match[iid.index()].alu == .none)
                {
                    const bs_id = inst.data.store.val;
                    const bs_inst = func.instConst(bs_id);
                    if (bs_inst.op == .bswap and (bs_inst.ty == .i16 or bs_inst.ty == .i32 or bs_inst.ty == .i64) and
                        bs_inst.block == bid and use_counts[bs_id.index()] == 1 and
                        !fused_bswap_load[bs_inst.data.un.a.index()] and
                        !fused_bswap_store[bs_id.index()])
                    {
                        fused_bswap_store[bs_id.index()] = true;
                        movbe_store_bswap[iid.index()] = bs_id;
                    }
                }
            }
        }
    }

    // Pre-scan for existing calls, dynamic `.memcpy` sites, and dynamic zero `.memset` sites so:
    // 1. Leaf functions never become non-leaf solely to call `memcpy`/`memset` (so ALL leaf
    //    functions use inline GP-only `rep_movsq_fast` instead of slow `rep movsb`).
    // 2. Non-leaf functions use inline GP-only `rep_movsq_fast` ONLY when `dyn_memcpy_count == 1`
    //    (e.g. `internal_putbytes`, `pstrdup`) or for in-loop sites when `dyn_memcpy_count <= 2`;
    //    multi-site non-leaf functions (`>= 2` non-loop sites or `>= 3` sites) keep compact 5B
    //    `call_memcpy` to prevent `.text` / L1i bloat (`pg_sha256_update`, `detoast_attr`, etc.).
    // 3. Non-leaf functions with `>= 2` dynamic zero `.memset` sites (e.g. `palloc0` and
    //    `MemoryContextAllocZero`, which have a hot aligned loop-idiom fill AND a fallback
    //    unaligned/`> 1024B` fill) keep inline `rep_stosq_zero` on AT MOST ONE hot non-cold site
    //    (preferring in-loop, then aligned loop-idiom, then first non-cold RPO site) and lower
    //    cold/secondary sites to compact 5B `call_memset` (or sibling `tail_call_memset`).
    var func_has_calls = false;
    var dyn_memcpy_count: u32 = 0;
    var hot_var_zero_memset: InstId = .none;
    var hot_var_zero_score: u8 = 0;
    for (cfg.rpo) |bid| {
        const blk = func.blockConst(bid);
        const in_loop = cfg.loop_depth[bid.index()] > 0;
        for (blk.insts.items) |iid| {
            const inst = func.instConst(iid);
            if (inst.op == .call or inst.op == .call_indirect or inst.op == .call_ret2 or
                (inst.op == .memmove and matchSmallConstMemmove(func, inst, use_counts) == null))
            {
                func_has_calls = true;
            } else if (matchVarMemcpy(func, inst)) {
                dyn_memcpy_count +|= 1;
            } else if (!blk.is_cold and matchVarZeroMemset(func, inst)) {
                const score: u8 = if (in_loop)
                    3
                else if (isAlignedZeroFillLen(func, inst.data.mem_op.len))
                    2
                else
                    1;
                if (score > hot_var_zero_score) {
                    hot_var_zero_score = score;
                    hot_var_zero_memset = iid;
                }
            }
        }
    }

    // Hardware SSE4.2 `crc32 dst, [mem]` memory-operand load fusion:
    // Fuses a single-use, same-block, barrier-free 1/2/4/8-byte `.load` directly into the
    // source operand of `.x86_crc32` (matching `std.hash.crc.Crc32c`'s `crc32q [ptr], crc`).
    const fused_crc32_load = try gpa.alloc(bool, num_insts);
    defer gpa.free(fused_crc32_load);
    @memset(fused_crc32_load, false);
    const crc32_fused_mem = try gpa.alloc(InstId, num_insts);
    defer gpa.free(crc32_fused_mem);
    @memset(crc32_fused_mem, .none);

    if (opts.has_crc32) {
        for (cfg.rpo) |bid| {
            const blk = func.blockConst(bid);
            const insts = blk.insts.items;
            for (insts, 0..) |iid, cur_pos| {
                const inst = func.instConst(iid);
                if (inst.op != .x86_crc32) continue;
                const cand_id = inst.data.bin.b;
                const ci_ld = func.instConst(cand_id);
                if (ci_ld.op != .load or ci_ld.block != bid) continue;
                if (use_counts[cand_id.index()] != 1) continue;
                if (ci_ld.data.load.flags.is_volatile or ci_ld.data.load.flags.is_atomic) continue;
                if (matchArgAddrLoad(func, ci_ld) != null) continue;
                if (fused_zext_load[cand_id.index()] or fused_cmp_load[cand_id.index()] or fused_vbin_load[cand_id.index()] or fused_fma_load[cand_id.index()] or fused_vsplat_load[cand_id.index()] or fused_gp_alu_load[cand_id.index()] or fused_rmw_load[cand_id.index()] or fused_bswap_load[cand_id.index()] or fused_crc32_load[cand_id.index()]) continue;
                if (isBarrierFreeBetween(func, insts, cand_id, cur_pos)) {
                    fused_crc32_load[cand_id.index()] = true;
                    crc32_fused_mem[iid.index()] = cand_id;
                }
            }
        }
    }

    // Backward demand worklist: compute the exact set of SSA instructions whose VRegs
    // are actually needed after immediate folding, stack_addr folding, SIB fusion,
    // cmp->br_if fusion, and zext(load) fusion. Dead constants/addresses are elided!
    const needed = try gpa.alloc(bool, num_insts);
    defer gpa.free(needed);
    @memset(needed, false);

    {
        var work: std.ArrayListUnmanaged(InstId) = .empty;
        defer work.deinit(gpa);

        const DemandHelper = struct {
            needed: []bool,
            use_counts: []const u32,
            work: *std.ArrayListUnmanaged(InstId),
            gpa: Allocator,

            fn mark(self: *@This(), id: InstId) Allocator.Error!void {
                if (id == .none) return;
                if (!self.needed[id.index()]) {
                    self.needed[id.index()] = true;
                    try self.work.append(self.gpa, id);
                }
            }

            fn markAddr(self: *@This(), f: *const Func, ptr_id: InstId, base_off: i32) Allocator.Error!void {
                switch (matchMemAddr(f, ptr_id, base_off, self.use_counts)) {
                    .stack => {},
                    .stack_sib => |s| try self.mark(s.index),
                    .sib => |s| {
                        try self.mark(s.base);
                        try self.mark(s.index);
                    },
                    .reg_disp => |rd| try self.mark(rd.base),
                    .reg => |r| try self.mark(r),
                }
            }

            fn markReadAddr(self: *@This(), f: *const Func, ptr_id: InstId, base_off: i32, allow_sym_sib: bool) Allocator.Error!void {
                if (allow_sym_sib) {
                    if (matchStaticSymSib(f, ptr_id, base_off, self.use_counts)) |ss| {
                        try self.mark(ss.index);
                        return;
                    }
                }
                try self.markAddr(f, ptr_id, base_off);
            }
        };
        var dh: DemandHelper = .{ .needed = needed, .use_counts = use_counts, .work = &work, .gpa = gpa };
        const fusion_pre: FusionInfo = .{
            .cfg = cfg,
            .fused_cmp = fused_cmp,
            .fused_zext_load = fused_zext_load,
            .fused_cmp_load = fused_cmp_load,
            .fused_cmp_ext = fused_cmp_ext,
            .br_if_mem_imm = br_if_mem_imm,
            .fused_vbin_load = fused_vbin_load,
            .fused_fma_load = fused_fma_load,
            .fused_vsplat_load = fused_vsplat_load,
            .fused_gp_alu_load = fused_gp_alu_load,
            .fused_rmw_load = fused_rmw_load,
            .fused_rmw_alu = fused_rmw_alu,
            .fused_bswap_load = fused_bswap_load,
            .fused_bswap_store = fused_bswap_store,
            .movbe_store_bswap = movbe_store_bswap,
            .rmw_store_alu = rmw_store_match,
            .vbin_fused_mem = vbin_fused_mem,
            .crc32_fused_mem = crc32_fused_mem,
            .fma_fused_mem = fma_fused_mem,
            .vsplat_fused_mem = vsplat_fused_mem,
            .gp_alu_fused_mem = gp_alu_fused_mem,
            .call_mem_ld = call_mem_ld,
            .fused_crc32_load = fused_crc32_load,
            .use_counts = use_counts,
            .opts = opts,
            .func_has_calls = func_has_calls,
            .hot_var_zero_memset = hot_var_zero_memset,
        };

        // Seed block params and all side-effecting / root instructions in reachable blocks.
        for (cfg.rpo) |bid| {
            const blk = func.blockConst(bid);
            for (blk.params.items) |pid| needed[pid.index()] = true;
            for (blk.insts.items) |iid| {
                const inst = func.instConst(iid);
                const is_root = switch (inst.op) {
                    // Block params are seeded directly in `needed` above without entering `work`.
                    .block_param => false,
                    .load => !inst.isDeadRemovable() and !fused_zext_load[iid.index()] and !fused_cmp_load[iid.index()] and !fused_vbin_load[iid.index()] and !fused_fma_load[iid.index()] and !fused_vsplat_load[iid.index()] and !fused_gp_alu_load[iid.index()] and !fused_rmw_load[iid.index()] and !fused_bswap_load[iid.index()] and !fused_crc32_load[iid.index()],
                    .zext, .sext => fused_zext_load[inst.data.un.a.index()] and !func.instConst(inst.data.un.a).isDeadRemovable(),
                    // Preserve every non-dead-removable op (writes, calls, barriers, `.tls_addr`,
                    // trapping divs and `float_to_int_{s,u}`, volatile/atomic `vload_ext`, terminators).
                    else => !inst.isDeadRemovable(),
                };
                if (is_root) try dh.mark(iid);
            }
        }

        while (work.items.len > 0) {
            const iid = work.pop().?;
            const inst = func.instConst(iid);
            switch (inst.op) {
                .block_param, .iconst, .fconst, .vzero, .undef, .stack_addr, .sym_addr, .tls_addr, .arg_addr, .call_arg_addr, .ret_addr, .compiler_barrier, .a64_isb, .gpu_builtin, .gpu_push_const, .gpu_shared_ptr, .gpu_barrier, .gpu_cp_async_ctl, .trap, .unreach => {},
                .asm_barrier, .a64_xpaclri, .a64_capture_context, .float_to_f16 => try dh.mark(inst.data.un.a),
                .a64_crc32 => {
                    try dh.mark(inst.data.crc32.a);
                    try dh.mark(inst.data.crc32.b);
                },
                .vdot => {
                    try dh.mark(inst.data.vdot.a);
                    try dh.mark(inst.data.vdot.b);
                    try dh.mark(inst.data.vdot.acc);
                },
                .gpu_subgroup => try dh.mark(inst.data.gpu_subgroup.a),
                .gpu_pack_f16x2 => {
                    try dh.mark(inst.data.bin.a);
                    try dh.mark(inst.data.bin.b);
                },
                .gpu_pk_fma_f16 => {
                    try dh.mark(inst.data.fma.a);
                    try dh.mark(inst.data.fma.b);
                    try dh.mark(inst.data.fma.c);
                },
                .gpu_mma => {
                    for (func.extraInsts(inst.data.gpu_mma.args)) |aid| try dh.mark(aid);
                },
                .gpu_mma_extract => try dh.mark(inst.data.gpu_mma_extract.mma),
                .gpu_cp_async => {
                    try dh.mark(inst.data.gpu_cp_async.dst_shared);
                    try dh.mark(inst.data.gpu_cp_async.src_global);
                },
                .gpu_ldmatrix => try dh.mark(inst.data.gpu_ldmatrix.ptr),
                .gpu_ldmatrix_extract => try dh.mark(inst.data.gpu_ldmatrix_extract.tok),
                .gpu_atomic => {
                    try dh.mark(inst.data.gpu_atomic.ptr);
                    try dh.mark(inst.data.gpu_atomic.val);
                },
                .atomic_rmw => {
                    try dh.mark(inst.data.atomic_rmw.ptr);
                    try dh.mark(inst.data.atomic_rmw.val);
                },
                .prefetch => {
                    const pf = inst.data.prefetch;
                    if (pf.cache == 0 and (opts.has_sse2 or (pf.rw == 1 and opts.has_prfchw))) {
                        try dh.markAddr(func, pf.ptr, 0);
                    }
                },
                .x86_crc32 => {
                    try dh.mark(inst.data.bin.a);
                    const fused_ld = crc32_fused_mem[iid.index()];
                    if (fused_ld != .none) {
                        const ld = func.instConst(fused_ld);
                        try dh.markAddr(func, ld.data.load.ptr, ld.data.load.off);
                    } else {
                        try dh.mark(inst.data.bin.b);
                    }
                },
                .atomic_cmpxchg => {
                    try dh.mark(inst.data.atomic_cmpxchg.ptr);
                    try dh.mark(inst.data.atomic_cmpxchg.expected);
                    try dh.mark(inst.data.atomic_cmpxchg.new_val);
                },
                .load => {
                    const bs = scalarByteSize(inst.ty) orelse 8;
                    if (matchArgAddrLoad(func, inst) != null) {
                        // Direct incoming stack-arg load (`load_arg`) needs no base reg.
                    } else if (!inst.ty.isFloat() and !inst.ty.isVector() and
                        matchDirectSymLoad(func, inst.data.load.ptr, inst.data.load.off, bs, opts.allowDirectSymPc32()) != null)
                    {
                        // Direct RIP-relative global load (`mov sym(%rip), dst`) needs no base reg.
                    } else {
                        const allow_uav = opts.allow_abs_sym_sib and !inst.ty.isFloat() and !inst.ty.isVector();
                        try dh.markReadAddr(func, inst.data.load.ptr, inst.data.load.off, allow_uav);
                    }
                },
                .vload_ext => try dh.markAddr(func, inst.data.vload_ext.ptr, inst.data.vload_ext.off),
                .vstore_trunc => {
                    try dh.markAddr(func, inst.data.vstore_trunc.ptr, inst.data.vstore_trunc.off);
                    try dh.mark(inst.data.vstore_trunc.val);
                },
                .store => {
                    const rmw = rmw_store_match[iid.index()];
                    const movbe_bs = movbe_store_bswap[iid.index()];
                    const is_seq_cst_store = inst.data.store.flags.is_atomic and inst.data.store.flags.ordering == .seq_cst;
                    const store_val_ty = func.instConst(inst.data.store.val).ty;
                    const store_bs = scalarByteSize(store_val_ty) orelse 8;
                    const is_direct_rip_store = rmw.alu == .none and movbe_bs == .none and
                        !store_val_ty.isFloat() and !store_val_ty.isVector() and
                        matchDirectSymStore(func, inst.data.store.ptr, inst.data.store.off, store_bs, opts.allowDirectSymPc32()) != null;
                    if (!is_direct_rip_store) {
                        try dh.markAddr(func, inst.data.store.ptr, inst.data.store.off);
                    }
                    if (rmw.alu != .none) {
                        if (constI32Func(func, rmw.rhs, store_bs) == null) {
                            try dh.mark(rmw.rhs);
                        }
                    } else if (movbe_bs != .none) {
                        try dh.mark(func.instConst(movbe_bs).data.un.a);
                    } else if (is_seq_cst_store or storeImm32(func, inst.data.store.val) == null) {
                        try dh.mark(inst.data.store.val);
                    }
                },
                .memcpy => {
                    if (matchSmallConstMemcpy(func, inst, use_counts)) |m| {
                        if (m.len > 0) {
                            try dh.markAddr(func, inst.data.mem_op.dst, 0);
                            try dh.markAddr(func, inst.data.mem_op.src_or_byte, 0);
                        }
                    } else {
                        try dh.mark(inst.data.mem_op.dst);
                        try dh.mark(inst.data.mem_op.src_or_byte);
                        try dh.mark(inst.data.mem_op.len);
                    }
                },
                .memmove => {
                    if (matchSmallConstMemmove(func, inst, use_counts)) |m| {
                        if (m.len > 0) {
                            try dh.markAddr(func, inst.data.mem_op.dst, 0);
                            try dh.markAddr(func, inst.data.mem_op.src_or_byte, 0);
                        }
                    } else {
                        try dh.mark(inst.data.mem_op.dst);
                        try dh.mark(inst.data.mem_op.src_or_byte);
                        try dh.mark(inst.data.mem_op.len);
                    }
                },
                .memset => {
                    if (matchSmallZeroMemset(func, inst, use_counts)) |m| {
                        if (m.len > 0) {
                            try dh.markAddr(func, inst.data.mem_op.dst, 0);
                        }
                    } else if (!canEmitCallMemset(func, iid, inst, opts, func_has_calls, hot_var_zero_memset) and matchWideConstZeroMemset(func, inst) != null) {
                        // `rep_stosq_const` emits `xor eax, eax` + immediate qword count directly;
                        // skipping `src_or_byte` and `len` avoids dead `mov_imm` instructions.
                        try dh.mark(inst.data.mem_op.dst);
                    } else if (!canEmitCallMemset(func, iid, inst, opts, func_has_calls, hot_var_zero_memset) and matchVarZeroMemset(func, inst)) {
                        // `rep_stosq_zero` zeros `eax` internally; skipping `src_or_byte` avoids
                        // emitting a duplicate `xor %eax, %eax` immediately before `rep_stosq_zero`!
                        try dh.mark(inst.data.mem_op.dst);
                        try dh.mark(inst.data.mem_op.len);
                    } else {
                        try dh.mark(inst.data.mem_op.dst);
                        try dh.mark(inst.data.mem_op.src_or_byte);
                        try dh.mark(inst.data.mem_op.len);
                    }
                },
                .bswap => {
                    const src_id = inst.data.un.a;
                    if (fused_bswap_load[src_id.index()]) {
                        const ld = func.instConst(src_id);
                        try dh.markAddr(func, ld.data.load.ptr, ld.data.load.off);
                    } else {
                        try dh.mark(src_id);
                    }
                },
                .zext, .sext => {
                    const src_id = inst.data.un.a;
                    if (fused_zext_load[src_id.index()]) {
                        const ld = func.instConst(src_id);
                        const bs = scalarByteSize(ld.ty) orelse 8;
                        const allow_sym = opts.allowDirectSymPc32() or inst.op == .zext;
                        if (matchArgAddrLoad(func, ld) != null) {
                            // Direct `load_arg` (movzx/movsx/movsxd from incoming stack arg).
                        } else if (!allow_sym or matchDirectSymLoad(func, ld.data.load.ptr, ld.data.load.off, bs, opts.allowDirectSymPc32()) == null) {
                            try dh.markReadAddr(func, ld.data.load.ptr, ld.data.load.off, opts.allow_abs_sym_sib);
                        }
                    } else {
                        try dh.mark(src_id);
                    }
                },
                .call_indirect => {
                    const raw_args = func.extraInsts(inst.data.call.args);
                    if (raw_args.len > 0 and call_mem_ld[iid.index()] == raw_args[0]) {
                        const ld = func.instConst(raw_args[0]);
                        try dh.markAddr(func, ld.data.load.ptr, ld.data.load.off);
                        for (raw_args[1..]) |a| try dh.mark(a);
                    } else {
                        for (raw_args) |a| try dh.mark(a);
                    }
                },
                .add, .ptr_add, .sub, .bit_and, .bit_or, .bit_xor => {
                    if (add_sub_carry_idx[iid.index()] != NONE_CARRY_PLAN) {
                        const plan = add_sub_carry_plans.items[add_sub_carry_idx[iid.index()]];
                        if (iid == plan.hi_id) {
                            try dh.mark(plan.a_lo);
                            if (!plan.lo_has_imm) try dh.mark(plan.b_lo);
                            try dh.mark(plan.a_hi);
                            if (!plan.hi_has_imm) try dh.mark(plan.b_hi);
                        } else {
                            // `lo_id` demanded: mark `lo`'s own inputs so if `hi_id` turns out
                            // dead and the plan cancels, `lo_id` still has all inputs marked.
                            try dh.mark(plan.a_lo);
                            if (!plan.lo_has_imm) try dh.mark(plan.b_lo);
                        }
                        continue;
                    }
                    const fused_ld = gp_alu_fused_mem[iid.index()];
                    if (fused_ld != .none) {
                        const other = if (inst.data.bin.a == fused_ld) inst.data.bin.b else inst.data.bin.a;
                        try dh.mark(other);
                        const ld = func.instConst(fused_ld);
                        try dh.markReadAddr(func, ld.data.load.ptr, ld.data.load.off, opts.allow_abs_sym_sib);
                    } else if (matchBmi1Bls(func, inst, opts)) |bls| {
                        try dh.mark(bls.src);
                    } else if (matchBzhi(func, inst, opts, use_counts)) |bz| {
                        try dh.mark(bz.src);
                        try dh.mark(bz.n);
                    } else if (matchBitMod(func, inst, fusion_pre)) |bm| {
                        try dh.mark(bm.src);
                        if (!bm.is_imm) try dh.mark(bm.bit_idx);
                    } else if (matchAndn(func, inst, opts)) |an| {
                        try dh.mark(an.not_src);
                        try dh.mark(an.other);
                    } else if (matchBextr(func, cfg, inst, opts, use_counts)) |bx| {
                        try dh.mark(bx.src);
                    } else if (matchFunnelShift(func, inst, fusion_pre)) |fs| {
                        try dh.mark(fs.hi);
                        try dh.mark(fs.lo);
                        if (fs.cnt != .none) try dh.mark(fs.cnt);
                    } else if (matchCmpCarryAlu(func, inst, use_counts)) |cc| {
                        try dh.mark(cc.base);
                        try dh.mark(cc.x);
                        if (!cc.has_imm) try dh.mark(cc.y);
                    } else if (matchLeaSib(func, inst, use_counts, gp_alu_fused_mem)) |ls| {
                        try dh.mark(ls.base);
                        try dh.mark(ls.index);
                    } else {
                        try dh.mark(inst.data.bin.a);
                        const bs = scalarByteSize(inst.ty) orelse 8;
                        if (constI32Func(func, inst.data.bin.b, bs) == null) {
                            try dh.mark(inst.data.bin.b);
                        }
                    }
                },
                .mul => {
                    try dh.mark(inst.data.bin.a);
                    const bs = scalarByteSize(inst.ty) orelse 8;
                    const can_fold_mul = (inst.ty == .i32 or inst.ty == .i64) and constI32Func(func, inst.data.bin.b, bs) != null;
                    if (!can_fold_mul) try dh.mark(inst.data.bin.b);
                },
                .shl, .shr_u, .shr_s, .rotl, .rotr => {
                    try dh.mark(inst.data.bin.a);
                    if (func.instConst(inst.data.bin.b).op != .iconst) {
                        try dh.mark(stripRedundantShiftCount(func, inst, fusion_pre));
                    }
                },
                .int_to_ptr => {
                    // Constant `int_to_ptr(iconst)` (e.g. `null`) is lowered directly as a
                    // rematerializable `mov_imm`, so its inner `iconst` is not needed.
                    if (func.instConst(inst.data.un.a).op != .iconst) {
                        try dh.mark(inst.data.un.a);
                    }
                },
                .icmp => {
                    if (matchBitTestBranch(func, inst, use_counts, gp_alu_fused_mem)) |btb| {
                        try dh.mark(btb.src);
                    } else if (matchVptestCmp(func, inst, use_counts, opts)) |vp| {
                        try dh.mark(vp.vec_id);
                    } else if (matchAsciiVreduceCmp(func, inst, opts)) |am| {
                        try dh.mark(am.vec_id);
                    } else {
                        const bs = scalarByteSize(func.instConst(inst.data.icmp.a).ty) orelse 8;
                        if (constI32Func(func, inst.data.icmp.b, bs) != null) {
                            try dh.mark(inst.data.icmp.a);
                        } else if (constI32Func(func, inst.data.icmp.a, bs) != null) {
                            try dh.mark(inst.data.icmp.b);
                        } else {
                            try dh.mark(inst.data.icmp.a);
                            try dh.mark(inst.data.icmp.b);
                        }
                    }
                },
                .select => {
                    const cond_id = inst.data.select.cond;
                    if (matchFpMinMaxSelect(func, inst) != null) {
                        // IEEE-754 bit-exact `(v)minss/sd`/`(v)maxss/sd` consumes only `t` and `f`,
                        // leaving single-use `fcmp` unreferenced and dead-eliminated!
                    } else if (matchSbbMaskSelect(func, inst, fused_cmp)) |sm| {
                        // Branchless `neg x; sbb dst, dst` / `cmp x, y/imm; sbb dst, dst`:
                        // neither `-1` nor `0` needs to be materialized!
                        try dh.mark(sm.x);
                        if (sm.kind == .cmp_sbb) try dh.mark(sm.y);
                        continue;
                    } else if (fused_cmp[cond_id.index()]) {
                        const ci = func.instConst(cond_id);
                        if (matchBitTestBranch(func, ci, use_counts, gp_alu_fused_mem)) |btb| {
                            try dh.mark(btb.src);
                        } else if (matchAsciiVreduceCmp(func, ci, opts)) |am| {
                            try dh.mark(am.vec_id);
                        } else {
                            const bs = scalarByteSize(func.instConst(ci.data.icmp.a).ty) orelse 8;
                            if (constI32Func(func, ci.data.icmp.b, bs) != null) {
                                try dh.mark(ci.data.icmp.a);
                            } else if (constI32Func(func, ci.data.icmp.a, bs) != null) {
                                try dh.mark(ci.data.icmp.b);
                            } else {
                                try dh.mark(ci.data.icmp.a);
                                try dh.mark(ci.data.icmp.b);
                            }
                        }
                    } else {
                        try dh.mark(cond_id);
                    }
                    try dh.mark(inst.data.select.t);
                    try dh.mark(inst.data.select.f);
                },
                .br_if => {
                    const cond_id = inst.data.br_if.cond;
                    if (matchBitmaskBranch(func, cond_id)) |bt| {
                        try dh.mark(bt.diff);
                        try dh.mark(bt.mask);
                    } else if (fused_cmp[cond_id.index()]) {
                        const bmi = br_if_mem_imm[cond_id.index()];
                        if (bmi.ld != .none) {
                            const ld = func.instConst(bmi.ld);
                            if (bmi.is_bit_test or matchDirectSymCmpImm(func, ld.data.load.ptr, ld.data.load.off, bmi.byte_size, opts.allowDirectSymPc32()) == null) {
                                try dh.markAddr(func, ld.data.load.ptr, ld.data.load.off);
                            }
                        } else {
                            const ci = func.instConst(cond_id);
                            if (ci.op == .icmp) {
                                if (matchBitTestRegBranch(func, ci, fusion_pre)) |btr| {
                                    try dh.mark(btr.src);
                                    try dh.mark(btr.bit_idx);
                                } else if (matchBitTestBranch(func, ci, use_counts, gp_alu_fused_mem)) |btb| {
                                    try dh.mark(btb.src);
                                } else if (matchBtImmBranch(func, ci, use_counts, gp_alu_fused_mem)) |btb| {
                                    try dh.mark(btb.src);
                                } else if (matchBitTestRegPairBranch(func, ci, use_counts, gp_alu_fused_mem)) |btp| {
                                    try dh.mark(btp.lhs);
                                    try dh.mark(btp.rhs);
                                } else if (matchVptestCmp(func, ci, use_counts, opts)) |vp| {
                                    try dh.mark(vp.vec_id);
                                } else if (matchAsciiVreduceCmp(func, ci, opts)) |am| {
                                    try dh.mark(am.vec_id);
                                } else {
                                    const bs = scalarByteSize(func.instConst(ci.data.icmp.a).ty) orelse 8;
                                    if (constI32Func(func, ci.data.icmp.b, bs) != null) {
                                        try dh.mark(ci.data.icmp.a);
                                    } else if (constI32Func(func, ci.data.icmp.a, bs) != null) {
                                        try dh.mark(ci.data.icmp.b);
                                    } else if (fused_cmp_load[ci.data.icmp.b.index()]) {
                                        try dh.mark(ci.data.icmp.a);
                                        const ld = func.instConst(ci.data.icmp.b);
                                        if (matchDirectSymCmpImm(func, ld.data.load.ptr, ld.data.load.off, bs, opts.allowDirectSymPc32()) == null) {
                                            try dh.markAddr(func, ld.data.load.ptr, ld.data.load.off);
                                        }
                                    } else if (fused_cmp_load[ci.data.icmp.a.index()]) {
                                        try dh.mark(ci.data.icmp.b);
                                        const ld = func.instConst(ci.data.icmp.a);
                                        if (matchDirectSymCmpImm(func, ld.data.load.ptr, ld.data.load.off, bs, opts.allowDirectSymPc32()) == null) {
                                            try dh.markAddr(func, ld.data.load.ptr, ld.data.load.off);
                                        }
                                    } else {
                                        try dh.mark(ci.data.icmp.a);
                                        try dh.mark(ci.data.icmp.b);
                                    }
                                }
                            } else {
                                try dh.mark(ci.data.fcmp.a);
                                try dh.mark(ci.data.fcmp.b);
                            }
                        }
                    } else {
                        try dh.mark(cond_id);
                    }
                    const br = func.getBrIf(inst.data.br_if.payload);
                    for (func.extraInsts(br.then_args)) |a| try dh.mark(a);
                    for (func.extraInsts(br.else_args)) |a| try dh.mark(a);
                },
                .vbin => {
                    const fused_ld = vbin_fused_mem[iid.index()];
                    if (fused_ld != .none) {
                        const other = if (inst.data.vbin.a == fused_ld) inst.data.vbin.b else inst.data.vbin.a;
                        try dh.mark(other);
                        const ld = func.instConst(fused_ld);
                        try dh.markAddr(func, ld.data.load.ptr, ld.data.load.off);
                    } else if (matchVpdpWssd(func, inst, use_counts, fused_vbin_load, opts)) |dp| {
                        try dh.mark(dp.acc);
                        try dh.mark(dp.a);
                        try dh.mark(dp.b);
                    } else if (matchVrotate(func, inst, use_counts, opts)) |rot| {
                        try dh.mark(rot.src);
                        if (rot.cnt != .none) try dh.mark(rot.cnt);
                    } else if (matchVfunnel(func, inst, use_counts, opts)) |fnl| {
                        try dh.mark(fnl.hi);
                        try dh.mark(fnl.lo);
                        if (fnl.cnt != .none) try dh.mark(fnl.cnt);
                    } else if (matchVpternlog(func, inst, use_counts, fused_vbin_load, opts)) |tl| {
                        try dh.mark(tl.a);
                        try dh.mark(tl.b);
                        try dh.mark(tl.c);
                    } else if (matchVpandn(func, inst, use_counts, fused_vbin_load)) |pn| {
                        try dh.mark(pn.not_src);
                        try dh.mark(pn.other);
                    } else {
                        try dh.mark(inst.data.vbin.a);
                        try dh.mark(inst.data.vbin.b);
                    }
                },
                .vselect => {
                    if (matchVcmpBlend(func, inst, use_counts, opts)) |cb| {
                        try dh.mark(cb.ca);
                        try dh.mark(cb.cb);
                        try dh.mark(cb.t);
                        try dh.mark(cb.f);
                    } else {
                        try dh.mark(inst.data.vselect.mask);
                        try dh.mark(inst.data.vselect.t);
                        try dh.mark(inst.data.vselect.f);
                    }
                },
                .fma => {
                    const fused_ld = fma_fused_mem[iid.index()];
                    if (fused_ld != .none) {
                        if (inst.data.fma.a != fused_ld) try dh.mark(inst.data.fma.a);
                        if (inst.data.fma.b != fused_ld) try dh.mark(inst.data.fma.b);
                        if (inst.data.fma.c != fused_ld) try dh.mark(inst.data.fma.c);
                        const ld = func.instConst(fused_ld);
                        try dh.markAddr(func, ld.data.load.ptr, ld.data.load.off);
                    } else {
                        try dh.mark(inst.data.fma.a);
                        try dh.mark(inst.data.fma.b);
                        try dh.mark(inst.data.fma.c);
                    }
                },
                .vfma => {
                    const fused_ld = fma_fused_mem[iid.index()];
                    if (fused_ld != .none) {
                        if (inst.data.vfma.a != fused_ld) try dh.mark(inst.data.vfma.a);
                        if (inst.data.vfma.b != fused_ld) try dh.mark(inst.data.vfma.b);
                        if (inst.data.vfma.c != fused_ld) try dh.mark(inst.data.vfma.c);
                        const ld = func.instConst(fused_ld);
                        try dh.markAddr(func, ld.data.load.ptr, ld.data.load.off);
                    } else {
                        try dh.mark(inst.data.vfma.a);
                        try dh.mark(inst.data.vfma.b);
                        try dh.mark(inst.data.vfma.c);
                    }
                },
                .vsplat => {
                    const fused_ld = vsplat_fused_mem[iid.index()];
                    if (fused_ld != .none) {
                        const ld = func.instConst(fused_ld);
                        try dh.markAddr(func, ld.data.load.ptr, ld.data.load.off);
                    } else {
                        try dh.mark(inst.data.vsplat.a);
                    }
                },
                .vinsert => {
                    const vi = inst.data.vinsert;
                    if (!(inst.ty == .v128 and vi.lane == 0 and (vi.elem == .i32 or vi.elem == .i64) and func.instConst(vi.vec).op == .vzero)) {
                        try dh.mark(vi.vec);
                    }
                    try dh.mark(vi.val);
                },
                else => {
                    try func.forEachOperand(inst, &dh, Allocator.Error, DemandHelper.mark);
                },
            }
        }
    }

    // Finalize 2-limb carry/borrow plans after demand analysis: cancel any plan whose `hi_id`
    // is dead, ensure `lo_id` is marked `needed` for VReg allocation, and skip the non-emit partner.
    const fused_carry_skip = try gpa.alloc(bool, num_insts);
    defer gpa.free(fused_carry_skip);
    @memset(fused_carry_skip, false);
    for (add_sub_carry_plans.items) |plan| {
        if (!needed[plan.hi_id.index()]) {
            add_sub_carry_idx[plan.lo_id.index()] = NONE_CARRY_PLAN;
            add_sub_carry_idx[plan.hi_id.index()] = NONE_CARRY_PLAN;
        } else {
            needed[plan.lo_id.index()] = true;
            const skip_id = if (plan.emit_at == plan.lo_id) plan.hi_id else plan.lo_id;
            fused_carry_skip[skip_id.index()] = true;
        }
    }

    // Pre-allocate VRegs ONLY for needed value-producing instructions in reachable blocks.
    for (cfg.rpo) |bid| {
        const blk = func.blockConst(bid);
        for (blk.insts.items) |iid| {
            if (!needed[iid.index()] or fused_cmp[iid.index()] or fused_zext_load[iid.index()] or fused_cmp_load[iid.index()] or fused_cmp_ext[iid.index()] or fused_vbin_load[iid.index()] or fused_fma_load[iid.index()] or fused_vsplat_load[iid.index()] or fused_gp_alu_load[iid.index()] or fused_bswap_load[iid.index()] or fused_bswap_store[iid.index()] or fused_crc32_load[iid.index()]) continue;
            const inst = func.instConst(iid);
            if (inst.ty == .void) continue;
            if (inst.ty == .v256 and !opts.has_avx2) return error.Unsupported;
            if (inst.ty == .v512 and !opts.has_avx512f) return error.Unsupported;
            const rc = scalarRegClass(inst.ty) orelse return error.Unsupported;
            const bs = scalarByteSize(inst.ty) orelse return error.Unsupported;
            // On x86_64, 64-bit `ptr_to_int` (`ptr -> i64`) and non-constant `int_to_ptr`
            // (`i64 -> ptr`) are zero-cost bit-identical type casts. Aliasing directly to the
            // source VReg (visited earlier by RPO dominance) eliminates spurious identity moves
            // and cross-block register pressure (e.g. PG `AllocSetAlloc` `ptr_to_int(freeptr)`).
            if (rc == .gp and bs == 8 and (inst.op == .ptr_to_int or inst.op == .int_to_ptr)) {
                const src_id = inst.data.un.a;
                const src_inst = func.instConst(src_id);
                const src_bs = scalarByteSize(src_inst.ty) orelse 0;
                const src_vr = inst_vreg[src_id.index()];
                if (!(inst.op == .int_to_ptr and src_inst.op == .iconst) and src_bs == 8 and src_vr != .none and out.vfunc.vregInfo(src_vr).class == .gp) {
                    inst_vreg[iid.index()] = src_vr;
                    continue;
                }
            }
            inst_vreg[iid.index()] = try out.vfunc.addVReg(gpa, rc, bs);
        }
    }

    // Pair same-block or dominating-block 64-bit `mul(a, b)` + `mul_hi_u(a, b)` (in either
    // operand or instruction order) into a single widening multiply (`mulx` on BMI2 or `mul`).
    // Why: `Wyhash.final2` and 128-bit widening multiplies often have `mul` and `mul_hi_u`
    // separated across a dominating block and a dominated block after CFG/LICM transforms;
    // emitting `mulx_u` at the dominating site defines both `lo` and `hi` in one instruction
    // while preserving SSA dominance for all uses of the skipped partner.
    const fused_mul_partner = try gpa.alloc(InstId, num_insts);
    defer gpa.free(fused_mul_partner);
    @memset(fused_mul_partner, .none);
    const fused_mul_skip = try gpa.alloc(bool, num_insts);
    defer gpa.free(fused_mul_skip);
    @memset(fused_mul_skip, false);

    {
        var mul_insts: std.ArrayListUnmanaged(InstId) = .empty;
        defer mul_insts.deinit(gpa);
        for (cfg.rpo) |bid| {
            const blk = func.blockConst(bid);
            for (blk.insts.items) |iid| {
                if (!needed[iid.index()]) continue;
                const inst = func.instConst(iid);
                if (inst.ty == .i64 and (inst.op == .mul or inst.op == .mul_hi_u)) {
                    try mul_insts.append(gpa, iid);
                }
            }
        }
        // RPO order guarantees any dominating block appears before every block it dominates,
        // and within the same block instructions appear in program order.
        for (mul_insts.items, 0..) |iid, i| {
            if (fused_mul_partner[iid.index()] != .none or fused_mul_skip[iid.index()]) continue;
            const inst = func.instConst(iid);
            const want_op: ir.Opcode = if (inst.op == .mul) .mul_hi_u else .mul;
            const a = inst.data.bin.a;
            const b = inst.data.bin.b;
            if (inst_vreg[a.index()] == .none or inst_vreg[b.index()] == .none) continue;
            const dom_bb = inst.block;
            for (mul_insts.items[i + 1 ..]) |pid| {
                if (fused_mul_partner[pid.index()] != .none or fused_mul_skip[pid.index()]) continue;
                const p = func.instConst(pid);
                if (p.op != want_op) continue;
                const same_ops = (p.data.bin.a == a and p.data.bin.b == b) or
                    (p.data.bin.a == b and p.data.bin.b == a);
                if (!same_ops) continue;
                if (p.block == dom_bb or cfg.strictlyDominates(dom_bb, p.block)) {
                    fused_mul_partner[iid.index()] = pid;
                    fused_mul_skip[pid.index()] = true;
                    break;
                }
            }
        }
    }

    // Compute exact cross-block SSA `live_out` bitsets so commutative 2-address `swap_tied`
    // checks true machine-level operand liveness after the instruction instead of global `use_counts`.
    const fusion: FusionInfo = .{
        .cfg = cfg,
        .fused_cmp = fused_cmp,
        .fused_zext_load = fused_zext_load,
        .fused_cmp_load = fused_cmp_load,
        .fused_cmp_ext = fused_cmp_ext,
        .br_if_mem_imm = br_if_mem_imm,
        .fused_vbin_load = fused_vbin_load,
        .fused_fma_load = fused_fma_load,
        .fused_vsplat_load = fused_vsplat_load,
        .fused_gp_alu_load = fused_gp_alu_load,
        .fused_rmw_load = fused_rmw_load,
        .fused_rmw_alu = fused_rmw_alu,
        .fused_bswap_load = fused_bswap_load,
        .fused_bswap_store = fused_bswap_store,
        .movbe_store_bswap = movbe_store_bswap,
        .rmw_store_alu = rmw_store_match,
        .vbin_fused_mem = vbin_fused_mem,
        .crc32_fused_mem = crc32_fused_mem,
        .fma_fused_mem = fma_fused_mem,
        .vsplat_fused_mem = vsplat_fused_mem,
        .gp_alu_fused_mem = gp_alu_fused_mem,
        .call_mem_ld = call_mem_ld,
        .fused_crc32_load = fused_crc32_load,
        .add_sub_carry_idx = add_sub_carry_idx,
        .add_sub_carry_plans = add_sub_carry_plans.items,
        .fused_carry_skip = fused_carry_skip,
        .use_counts = use_counts,
        .opts = opts,
        .func_has_calls = func_has_calls,
        .hot_var_zero_memset = hot_var_zero_memset,
    };
    var liveness = try computeCrossBlockLiveness(gpa, func, cfg, needed, fusion);
    defer liveness.deinit(gpa);

    // Determine whole-function sibling tail-call eligibility plus exact per-block
    // forward reachability of materialized (`needed`) `stack_addr` instructions.
    //
    // Why: A function-wide ban on `stack_addr` / `slot.escaped` disables sibling tail
    // calls on EVERY hot switch/dispatch arm whenever a single cold arm takes the
    // address of a local variable (`&tmp`). Computing forward CFG reachability of
    // materialized `stack_addr` keeps cold arms conservative (`call` + `ret`) while
    // letting hot arms with no reaching `stack_addr` emit direct sibling `jmp`s
    // (which shrink-wrapping can keep completely frameless in `F`!).
    //
    // Soundness invariants:
    // - Whole-function disqualifiers stay global: error-return tracing, `a64_sret`,
    //   `returns_twice` calls, outgoing/incoming stack arguments (`call_stack_bytes > 0`,
    //   `has_arg_addr`, `call_arg_addr`, `arg_addr`).
    // - If any `StackSlot` is marked `slot.escaped == true` without a materialized
    //   (`needed`) `stack_addr` referencing it in reachable blocks (e.g., synthetic or
    //   opaque escape metadata), fail closed globally (`func_allows_tail_call = false`).
    // - Otherwise, seed `block_has_stack_addr[bi]` at every block containing a `needed`
    //   `.stack_addr`, propagate forward across CFG edges (including loop backedges) to
    //   fixpoint into `stack_addr_entry_reached`, and allow `tryLowerTailCall` at `(bid, ii)`
    //   iff `!stack_addr_entry_reached[bid]` and no `needed` `.stack_addr` precedes `ii` in `bid`.
    var func_allows_tail_call = !opts.any_error_tracing and !func.a64_sret and !func.calls_returns_twice and func.call_stack_bytes == 0 and !out.has_arg_addr;
    const block_has_stack_addr = try gpa.alloc(bool, num_blocks);
    defer gpa.free(block_has_stack_addr);
    @memset(block_has_stack_addr, false);
    const stack_addr_entry_reached = try gpa.alloc(bool, num_blocks);
    defer gpa.free(stack_addr_entry_reached);
    @memset(stack_addr_entry_reached, false);
    if (func_allows_tail_call) {
        const slot_seen_stack_addr = try gpa.alloc(bool, func.slots.items.len);
        defer gpa.free(slot_seen_stack_addr);
        @memset(slot_seen_stack_addr, false);
        var any_needed_stack_addr = false;
        for (cfg.rpo) |bid| {
            for (func.blockConst(bid).insts.items) |iid| {
                const inst = func.instConst(iid);
                if (inst.op == .call_arg_addr or inst.op == .arg_addr) {
                    func_allows_tail_call = false;
                    break;
                }
                if (inst.op == .stack_addr and needed[iid.index()]) {
                    block_has_stack_addr[bid.index()] = true;
                    slot_seen_stack_addr[inst.data.slot_off.slot.index()] = true;
                    any_needed_stack_addr = true;
                }
            }
            if (!func_allows_tail_call) break;
        }
        if (func_allows_tail_call) {
            for (func.slots.items, 0..) |slot, si| {
                if (slot.escaped and !slot_seen_stack_addr[si]) {
                    func_allows_tail_call = false;
                    break;
                }
            }
        }
        if (func_allows_tail_call and any_needed_stack_addr) {
            // Forward fixpoint over RPO: `entry_reached[b] |= any pred p with entry_reached[p] || has_stack_addr[p]`.
            var changed = true;
            while (changed) {
                changed = false;
                for (cfg.rpo) |bid| {
                    const bi = bid.index();
                    if (stack_addr_entry_reached[bi]) continue;
                    for (cfg.preds(bid)) |pred| {
                        const pi = pred.index();
                        if (stack_addr_entry_reached[pi] or block_has_stack_addr[pi]) {
                            stack_addr_entry_reached[bi] = true;
                            changed = true;
                            break;
                        }
                    }
                }
            }
        }
    }

    // Lower each reachable block in RPO order.
    var ctx: Ctx = .{
        .gpa = gpa,
        .func = func,
        .cfg = cfg,
        .out = &out,
        .inst_vreg = inst_vreg,
        .fused_cmp = fused_cmp,
        .fused_zext_load = fused_zext_load,
        .fused_cmp_load = fused_cmp_load,
        .fused_bswap_load = fused_bswap_load,
        .movbe_store_bswap = movbe_store_bswap,
        .br_if_mem_imm = br_if_mem_imm,
        .vbin_fused_mem = vbin_fused_mem,
        .crc32_fused_mem = crc32_fused_mem,
        .fma_fused_mem = fma_fused_mem,
        .vsplat_fused_mem = vsplat_fused_mem,
        .gp_alu_fused_mem = gp_alu_fused_mem,
        .rmw_store_match = rmw_store_match,
        .call_mem_ld = call_mem_ld,
        .add_sub_carry_idx = add_sub_carry_idx,
        .add_sub_carry_plans = add_sub_carry_plans.items,
        .use_counts = use_counts,
        .fused_mul_partner = fused_mul_partner,
        .fusion = fusion,
        .liveness = &liveness,
        .opts = opts,
        .func_allows_tail_call = func_allows_tail_call,
        .func_has_calls = func_has_calls,
        .dyn_memcpy_count = dyn_memcpy_count,
        .hot_var_zero_memset = hot_var_zero_memset,
    };

    for (cfg.rpo) |bid| {
        const blk = func.blockConst(bid);
        const mb = MBlockId.fromIndex(bid.index());
        var stack_addr_seen = stack_addr_entry_reached[bid.index()];
        var ii: usize = 0;
        while (ii < blk.insts.items.len) : (ii += 1) {
            const iid = blk.insts.items[ii];
            if (!needed[iid.index()] or fused_cmp[iid.index()] or fused_zext_load[iid.index()] or fused_cmp_load[iid.index()] or fused_cmp_ext[iid.index()] or fused_vbin_load[iid.index()] or fused_fma_load[iid.index()] or fused_vsplat_load[iid.index()] or fused_gp_alu_load[iid.index()] or fused_rmw_load[iid.index()] or fused_rmw_alu[iid.index()] or fused_bswap_load[iid.index()] or fused_bswap_store[iid.index()] or fused_crc32_load[iid.index()] or fused_mul_skip[iid.index()] or fused_carry_skip[iid.index()]) continue;
            if (func.instConst(iid).op == .stack_addr) {
                stack_addr_seen = true;
            }
            if (func_allows_tail_call and !stack_addr_seen and ii + 2 == blk.insts.items.len and
                try ctx.tryLowerTailCall(mb, iid, blk.insts.items[ii + 1]))
            {
                // Consumed both `.call`/`.call_indirect` and the immediately following `.ret`/`.jmp`.
                ii += 1;
                continue;
            }
            const ret2_id: ?InstId = if (ii + 1 < blk.insts.items.len and
                func.instConst(blk.insts.items[ii + 1]).op == .call_ret2)
            blk: {
                ii += 1;
                break :blk blk.insts.items[ii];
            } else null;
            try ctx.lowerInst(bid, mb, blk, ii, iid, ret2_id);
        }
    }

    // Stamp `allow_scratch_gp_temp` and (when 32 FP regs are enabled under AVX-512F+VL)
    // `restrict_fp_low16` from single exhaustive audited tables so no VEX/SSE-only op
    // can ever receive `xmm16..31` / `ymm16..31` from register allocation.
    for (out.vfunc.insts.items) |*vi| {
        const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
        if (x86OpAllowsScratchGpTemp(xop)) {
            vi.flags.allow_scratch_gp_temp = true;
        }
        if (enable_32_fp and x86InstRequiresLow16Fp(&out, vi, opts)) {
            vi.flags.restrict_fp_low16 = true;
            // Prevent regalloc from rematerializing a low-16-only def (e.g. `vconst_shuf`)
            // directly into an `xmm16..31` reload register at an EVEX-capable use site.
            // Keep `is_hoistable` intact so `mach_licm` still hoists it to loop preheaders.
            vi.flags.is_remat = false;
        }
    }

    return out;
}

/// Exhaustively classifies whether an x86_64 `VInst` requires all its `.fp` operands to
/// reside in `xmm0..15` / `ymm0..15` when AVX-512F+VL unlocks `xmm16..31`.
///
/// Why: Legacy SSE and 2/3-byte VEX encodings cannot address vector registers `>= 16`.
/// Any op without an EVEX form (or whose EVEX form requires AVX-512BW/DQ not present on
/// the target) returns `true` so `regalloc_legalize` constrains its FP operands to `0..15`
/// and automatically inserts EVEX `move_reg` copies when needed.
fn x86InstRequiresLow16Fp(out: *const IselResult, vi: *const mach.VInst, opts: IselOptions) bool {
    const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
    return switch (xop) {
        // Pure GP / control-flow / call / ABI-fixed ops (no non-fixed EVEX hazard).
        .entry_args,
        .mov_imm,
        .stack_addr,
        .sym_addr,
        .sym_uav,
        .arg_addr,
        .call_arg_addr,
        .store_imm,
        .store_slot_imm,
        .store_sib_imm,
        .store_imm_rip,
        .atomic_store_sc,
        .atomic_store_sc_slot,
        .atomic_store_sc_sib,
        .atomic_store_sc_rip,
        .atomic_rmw,
        .atomic_cmpxchg,
        .prefetch_mem,
        .prefetch_sib,
        .rep_movsb,
        .rep_movsq_fast,
        .rep_stosb,
        .rep_stosq_const,
        .rep_stosq_zero,
        .rep_stosq_var,
        .call_memcpy,
        .call_memmove,
        .call_memset,
        .tail_call_memset,
        .movbe_load,
        .movbe_store,
        .lea_add,
        .lea_add_imm,
        .lea_scale,
        .lea_sib,
        .imul_imm,
        .rorx_imm,
        .shlx,
        .shrx,
        .sarx,
        .andn,
        .blsr,
        .blsi,
        .blsmsk,
        .bextr,
        .bzhi,
        .gp_alu_mem,
        .gp_alu_sib,
        .gp_rmw_mem,
        .gp_rmw_sib,
        .add,
        .add_imm,
        .sub,
        .sub_imm,
        .add_sub_carry,
        .cmp_carry_alu,
        .cmp_imm_carry_alu,
        .neg_sbb_mask,
        .cmp_sbb_mask,
        .cmp_imm_sbb_mask,
        .imul,
        .bit_and,
        .bit_and_imm,
        .bit_or,
        .bit_or_imm,
        .bit_xor,
        .bit_xor_imm,
        .bit_mod_reg,
        .bit_mod_imm,
        .shl_cl,
        .shr_cl,
        .sar_cl,
        .shl_imm,
        .shr_imm,
        .sar_imm,
        .shld_imm,
        .shrd_imm,
        .shld_cl,
        .shrd_cl,
        .rol_cl,
        .ror_cl,
        .rol_imm,
        .ror_imm,
        .neg,
        .bit_not,
        .bool_not,
        .bswap,
        .clz,
        .clz_bsr,
        .ctz,
        .ctz_bsf,
        .popcnt,
        .div_u,
        .div_s,
        .rem_u,
        .rem_s,
        .mul_hi_u,
        .mul_hi_s,
        .mul_wide_u,
        .mulx_u,
        .mulx_hi_u,
        .zext,
        .sext,
        .trunc,
        .trunc_i1,
        .crc32,
        .crc32_mem,
        .crc32_sib,
        .icmp,
        .icmp_imm,
        .test_imm_setcc,
        .select_gp,
        .cmp_select_gp,
        .cmp_imm_select_gp,
        .test_imm_select_gp,
        .call_nav,
        .call_extern_sym,
        .call_indirect,
        .call_indirect_mem,
        .tail_call_nav,
        .tail_call_indirect,
        .tail_call_indirect_mem,
        .jmp,
        .br_if,
        .br_if_icmp,
        .br_if_icmp_imm,
        .br_if_icmp_mem,
        .br_if_icmp_sib,
        .br_if_icmp_mem_imm,
        .br_if_icmp_sib_imm,
        .br_if_cmp_rip_imm,
        .br_if_icmp_rip,
        .br_if_test_mem_imm,
        .br_if_test_sib_imm,
        .br_if_test_imm,
        .br_if_test_reg,
        .br_if_bt_imm,
        .br_if_bt_reg,
        .br_if_bt,
        .lea_table_base,
        .br_table,
        .ret,
        .trap,
        .unreach,
        => false,

        // Full base AVX-512F + VL EVEX ops (work on all 32 vector registers `xmm0..31` / `ymm0..31` / `zmm0..31`).
        .fconst_bits,
        .load,
        .load_slot,
        .load_arg,
        .store,
        .store_slot,
        .store_sib,
        .bitcast_gp_to_fp,
        .bitcast_fp_to_gp,
        .int_to_float_s,
        .int_to_float_u,
        .float_to_int_s,
        .float_to_int_u,
        .float_cast,
        .f16_to_f32,
        .fadd,
        .fsub,
        .fmul,
        .fdiv,
        .fp_min,
        .fp_max,
        .fmin_num,
        .fmax_num,
        .fma,
        .fma_mem,
        .fma_sib,
        .fneg,
        .fabs,
        .fsqrt,
        .fround,
        .fcmp,
        .br_if_fcmp,
        .select_fp,
        .vzero,
        .vfma,
        .vpandn,
        .vpternlog,
        .vrotate_imm,
        .vrotate_var,
        .vfunnel_imm,
        .vfunnel_var,
        .vpdp,
        .vcmp_blend,
        => false,

        // SIB FP loads with UAV/NAV base emit linker relocations through `Mir.Memory` + `encoder.zig`.
        .load_sib => blk: {
            const m = out.mem_ops.items[vi.payload];
            break :blk m.is_fp and (m.uav_id != isel.NONE_UAV or m.nav_id != isel.NONE_UAV);
        },

        // RIP-relative FP loads/stores emit linker relocations through `Mir.Memory` + `encoder.zig`.
        .load_rip,
        .store_rip,
        => out.mem_ops.items[vi.payload].is_fp,

        // VEX/SSE-only ops without EVEX encodings (or kept compact VEX on 128/256b).
        .vmovemask,
        .vptest_setcc,
        .br_if_vptest,
        .vconst_shuf,
        .vrev,
        .vinterleave_lo,
        .vinterleave_hi,
        .pclmulqdq,
        .aes,
        .sha256,
        => true,

        // `f32_to_f16` uses `vpextrw` (AVX-512BW for EVEX `xmm16..31`).
        .f32_to_f16 => !opts.has_avx512bw,

        // `vpshufb` and `vpalignr` EVEX forms require AVX-512BW.
        .vshufb, .valignr => !opts.has_avx512bw,

        // Sub-feature-dependent vector ops (`i8`/`i16` require AVX-512BW for EVEX).
        .vsplat => blk: {
            const elem: ir.VecElem = @fromBackingInt(@as(u8, @truncate(vi.payload)));
            break :blk (elem == .i8 or elem == .i16) and !opts.has_avx512bw;
        },
        .vsplat_mem, .vsplat_sib => blk: {
            const elem = out.vsplat_mem_ops.items[vi.payload].elem;
            break :blk (elem == .i8 or elem == .i16) and !opts.has_avx512bw;
        },
        .vbin => blk: {
            const vop: ir.VecBinOp = @fromBackingInt(@as(u8, @truncate(vi.payload >> 8)));
            const elem: ir.VecElem = @fromBackingInt(@as(u8, @truncate(vi.payload)));
            const is_bitwise = vop == .bit_and or vop == .bit_or or vop == .bit_xor;
            break :blk !is_bitwise and (elem == .i8 or elem == .i16) and !opts.has_avx512bw;
        },
        .vbin_mem, .vbin_sib => blk: {
            const vm = out.vbin_mem_ops.items[vi.payload];
            const is_bitwise = vm.vop == .bit_and or vm.vop == .bit_or or vm.vop == .bit_xor;
            break :blk !is_bitwise and (vm.elem == .i8 or vm.elem == .i16) and !opts.has_avx512bw;
        },
        .vun => blk: {
            const elem: ir.VecElem = @fromBackingInt(@as(u8, @truncate(vi.payload)));
            break :blk (elem == .i8 or elem == .i16) and !opts.has_avx512bw;
        },
        .vshift_imm => blk: {
            const elem: ir.VecElem = @fromBackingInt(@as(u8, @truncate(vi.payload >> 8)));
            break :blk elem == .i16 and !opts.has_avx512bw;
        },
        .vshift, .vshift_var => blk: {
            const elem: ir.VecElem = @fromBackingInt(@as(u8, @truncate(vi.payload)));
            break :blk elem == .i16 and !opts.has_avx512bw;
        },
        .vload_ext_mem, .vload_ext_sib => blk: {
            const vl = out.vload_ext_ops.items[vi.payload];
            break :blk (vl.src_elem == .i8 and vl.dst_elem == .i16) and !opts.has_avx512bw;
        },
        .vstore_trunc_mem, .vstore_trunc_sib => blk: {
            const vt = out.vstore_trunc_ops.items[vi.payload];
            break :blk (vt.src_elem == .i16 and vt.dst_elem == .i8) and !opts.has_avx512bw;
        },
        .vreduce => blk: {
            const elem: ir.VecElem = @fromBackingInt(@as(u8, @truncate(vi.payload)));
            break :blk (elem == .i8 or elem == .i16) and !opts.has_avx512bw;
        },
        .vcmp, .vselect => blk: {
            const elem: ir.VecElem = @fromBackingInt(@as(u8, @truncate(vi.payload)));
            if (elem == .i8 or elem == .i16) break :blk !opts.has_avx512bw;
            break :blk !opts.has_avx512dq;
        },
        .vextract, .vinsert => blk: {
            const elem: ir.VecElem = @fromBackingInt(@as(u8, @truncate(vi.payload)));
            if (elem == .i8 or elem == .i16) break :blk !opts.has_avx512bw;
            if (elem == .i32 or elem == .i64) break :blk !opts.has_avx512dq;
            // Scalar float extract/insert uses VEX `vextractps`/`vinsertps`/`vunpcklpd` on v128/v256.
            break :blk true;
        },
    };
}

/// Conservative allowlist of x86_64 VInst opcodes guaranteed NEVER to read or clobber
/// `r10` (`xtarget.gp.r10`) internally during `emit_mir.emitVInst`.
///
/// Explicitly excludes every op that touches `r10` internally (`fconst_bits`, `div_*`,
/// `rem_*`, `add_sub_carry`, `clz_bsr`, `ctz_bsf`, `int_to_float_*`, `float_to_int_*`,
/// `vreduce`, `fcmp`, `br_if_fcmp`, `br_table`), plus all calls, string ops, and terminators.
fn x86OpAllowsScratchGpTemp(xop: X86Op) bool {
    return switch (xop) {
        .mov_imm,
        .load,
        .load_slot,
        .load_sib,
        .load_rip,
        .movbe_load,
        .store,
        .store_slot,
        .store_sib,
        .store_rip,
        .movbe_store,
        .store_imm,
        .store_slot_imm,
        .store_sib_imm,
        .store_imm_rip,
        .lea_add,
        .lea_add_imm,
        .lea_scale,
        .lea_sib,
        .imul_imm,
        .rorx_imm,
        .shlx,
        .shrx,
        .sarx,
        .andn,
        .blsr,
        .blsi,
        .blsmsk,
        .bextr,
        .bzhi,
        .fp_min,
        .fp_max,
        .fmin_num,
        .fmax_num,
        .fma,
        .fma_mem,
        .fma_sib,
        .vfma,
        .vpdp,
        .vpternlog,
        .vrotate_imm,
        .vrotate_var,
        .vfunnel_imm,
        .vfunnel_var,
        .vcmp_blend,
        .fneg,
        .fabs,
        .vsplat_mem,
        .vsplat_sib,
        .vbin_mem,
        .vbin_sib,
        .gp_alu_mem,
        .gp_alu_sib,
        .gp_rmw_mem,
        .gp_rmw_sib,
        .add,
        .add_imm,
        .sub,
        .sub_imm,
        .cmp_carry_alu,
        .cmp_imm_carry_alu,
        .neg_sbb_mask,
        .cmp_sbb_mask,
        .cmp_imm_sbb_mask,
        .imul,
        .mulx_u,
        .mulx_hi_u,
        .bit_and,
        .bit_and_imm,
        .bit_or,
        .bit_or_imm,
        .bit_xor,
        .bit_xor_imm,
        .bit_mod_reg,
        .bit_mod_imm,
        .shl_cl,
        .shr_cl,
        .sar_cl,
        .shl_imm,
        .shr_imm,
        .sar_imm,
        .shld_imm,
        .shrd_imm,
        .shld_cl,
        .shrd_cl,
        .rol_cl,
        .ror_cl,
        .rol_imm,
        .ror_imm,
        .neg,
        .bit_not,
        .bool_not,
        .bswap,
        .clz,
        .ctz,
        .popcnt,
        .zext,
        .sext,
        .trunc,
        .trunc_i1,
        .bitcast_gp_to_fp,
        .bitcast_fp_to_gp,
        .f32_to_f16,
        .prefetch_mem,
        .prefetch_sib,
        .vshift_var,
        .vun,
        .vpandn,
        .valignr,
        .vptest_setcc,
        .crc32,
        .crc32_mem,
        .crc32_sib,
        .pclmulqdq,
        .aes,
        .sha256,
        => true,
        else => false,
    };
}
