//! ZestSSA -> x86_64 Instruction Selection (ISel, M4).
//!
//! Architecture-specific lowering facade: re-exports the x86_64 VInst opcodes/metadata
//! (`isel_ops.zig`) and `select()` driver (`isel_select.zig`), and implements `Ctx`
//! instruction lowering (`tryLowerTailCall`, `lowerLoadIntoSigned`, `lowerInst`).
//! All target-independent SSA IR stays untouched; this module bridges `ir.Func` -> `mach.VFunc`
//! for target-independent `regalloc.allocate` and `emit_mir.emitMir`.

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
const isel_select = @import("isel_select.zig");

const Func = ir.Func;
const InstId = ir.InstId;
const BlockId = ir.BlockId;
const ScalarType = ir.ScalarType;
const ICmpCond = ir.ICmpCond;
const FCmpCond = ir.FCmpCond;
const VReg = mach.VReg;
const MBlockId = mach.MBlockId;
const RegClass = mach.RegClass;
const Operand = mach.Operand;

// Re-exported x86_64 ISel opcodes, descriptors, options, and result container (`isel_ops.zig`).
pub const IselError = isel_ops.IselError;
pub const X86Op = isel_ops.X86Op;
pub const NONE_UAV = isel_ops.NONE_UAV;
pub const MemOp = isel_ops.MemOp;
pub const CmpOp = isel_ops.CmpOp;
pub const BitModKind = isel_ops.BitModKind;
pub const AddSubCarryOp = isel_ops.AddSubCarryOp;
pub const PrefetchOp = isel_ops.PrefetchOp;
pub const CastOp = isel_ops.CastOp;
pub const BrTableCase = isel_ops.BrTableCase;
pub const BrTableData = isel_ops.BrTableData;
pub const VecMemOp = isel_ops.VecMemOp;
pub const FmaForm = isel_ops.FmaForm;
pub const FmaMemOp = isel_ops.FmaMemOp;
pub const VecSplatMemOp = isel_ops.VecSplatMemOp;
pub const ShufMaskKind = isel_ops.ShufMaskKind;
pub const VecLoadExtOp = isel_ops.VecLoadExtOp;
pub const VecStoreTruncOp = isel_ops.VecStoreTruncOp;
pub const GpAluMemKind = isel_ops.GpAluMemKind;
pub const GpAluMemOp = isel_ops.GpAluMemOp;
pub const GpRmwMemOp = isel_ops.GpRmwMemOp;
pub const JumpTableMeta = isel_ops.JumpTableMeta;
pub const shouldUseJumpTable = isel_ops.shouldUseJumpTable;
pub const IselOptions = isel_ops.IselOptions;
pub const CallNavOp = isel_ops.CallNavOp;
pub const encodeCallIndirectVarArgs = isel_ops.encodeCallIndirectVarArgs;
pub const decodeCallIndirectVarArgs = isel_ops.decodeCallIndirectVarArgs;
pub const encodeCallIndirectMemPayload = isel_ops.encodeCallIndirectMemPayload;
pub const decodeCallIndirectMemPayload = isel_ops.decodeCallIndirectMemPayload;
pub const encodeAtomicRmwPayload = isel_ops.encodeAtomicRmwPayload;
pub const decodeAtomicRmwPayload = isel_ops.decodeAtomicRmwPayload;
pub const StoreImmOp = isel_ops.StoreImmOp;
pub const IselResult = isel_ops.IselResult;

// Re-exported top-level selection entry point (`isel_select.zig`).
pub const select = isel_select.select;

const scalarRegClass = isel_ops.scalarRegClass;
const scalarByteSize = isel_ops.scalarByteSize;
const isVbinSupported = isel_ops.isVbinSupported;
const fitsI32 = isel_ops.fitsI32;

const isGuaranteedZeroExt32 = isel_select.isGuaranteedZeroExt32;
const isUpper32Zero64 = isel_select.isUpper32Zero64;
const isGuaranteedZeroExt64 = isel_select.isGuaranteedZeroExt64;

const AddSubCarryPlan = isel_match.AddSubCarryPlan;
const NONE_CARRY_PLAN = isel_match.NONE_CARRY_PLAN;
const BextrCtrlEntry = isel_match.BextrCtrlEntry;
const BrIfMemImm = isel_match.BrIfMemImm;
const CrossBlockLiveness = isel_match.CrossBlockLiveness;
const FusionInfo = isel_match.FusionInfo;
const MemAddrMatch = isel_match.MemAddrMatch;
const RmwStoreInfo = isel_match.RmwStoreInfo;
const canEmitCallMemcpy = isel_match.canEmitCallMemcpy;
const canEmitCallMemset = isel_match.canEmitCallMemset;
const constI32Func = isel_match.constI32Func;
const isUnextLoadRip = isel_match.isUnextLoadRip;
const isUsedLaterInBlock = isel_match.isUsedLaterInBlock;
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
const matchBtImmBranch = isel_match.matchBtImmBranch;
const matchBzhi = isel_match.matchBzhi;
const matchCmpCarryAlu = isel_match.matchCmpCarryAlu;
const matchDirectSymCmpImm = isel_match.matchDirectSymCmpImm;
const matchDirectSymLoad = isel_match.matchDirectSymLoad;
const matchDirectSymStore = isel_match.matchDirectSymStore;
const matchFpMinMaxSelect = isel_match.matchFpMinMaxSelect;
const matchFunnelShift = isel_match.matchFunnelShift;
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
const matchVarNonZeroMemset = isel_match.matchVarNonZeroMemset;
const matchVarZeroMemset = isel_match.matchVarZeroMemset;
const matchWideConstZeroMemset = isel_match.matchWideConstZeroMemset;
const max_arg_addr_off = isel_match.max_arg_addr_off;
const storeImm32 = isel_match.storeImm32;
const stripRedundantShiftCount = isel_match.stripRedundantShiftCount;

pub const Ctx = struct {
    gpa: Allocator,
    func: *const Func,
    cfg: *const cfg_mod.Cfg,
    out: *IselResult,
    inst_vreg: []const VReg,
    fused_cmp: []const bool,
    fused_zext_load: []const bool,
    fused_cmp_load: []const bool,
    fused_bswap_load: []const bool,
    movbe_store_bswap: []const InstId,
    br_if_mem_imm: []const BrIfMemImm,
    vbin_fused_mem: []const InstId,
    crc32_fused_mem: []const InstId,
    fma_fused_mem: []const InstId,
    vsplat_fused_mem: []const InstId,
    gp_alu_fused_mem: []const InstId,
    rmw_store_match: []const RmwStoreInfo,
    call_mem_ld: []const InstId,
    add_sub_carry_idx: []const u32,
    add_sub_carry_plans: []const AddSubCarryPlan,
    use_counts: []const u32,
    fused_mul_partner: []const InstId,
    fusion: FusionInfo,
    liveness: *const CrossBlockLiveness,
    opts: IselOptions,
    func_allows_tail_call: bool = false,
    func_has_calls: bool = false,
    dyn_memcpy_count: u32 = 0,
    hot_var_zero_memset: InstId = .none,
    bextr_cache_mb: MBlockId = .none,
    bextr_cache: [8]BextrCtrlEntry = @splat(.{}),
    bextr_cache_len: usize = 0,

    /// Returns a block-deduplicated GP VReg holding BMI1 `bextr` control word `(len << 8) | start`,
    /// marked `is_remat + is_hoistable` so `mach_licm` hoists it once into the loop preheader
    /// and `regalloc` can rematerialize it cheaply under extreme register pressure.
    fn getOrEmitBextrCtrl(self: *Ctx, mb: MBlockId, ctrl: u16, bs: u8) Allocator.Error!VReg {
        if (self.bextr_cache_mb != mb) {
            self.bextr_cache_mb = mb;
            self.bextr_cache_len = 0;
        }
        for (self.bextr_cache[0..self.bextr_cache_len]) |e| {
            if (e.ctrl == ctrl and e.bs == bs) return e.vreg;
        }
        const vf = &self.out.vfunc;
        const v_ctrl = try vf.addVReg(self.gpa, .gp, bs);
        const payload = try self.addImm64(@as(u64, ctrl));
        _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.mov_imm), &.{
            .{ .vreg = v_ctrl, .kind = .def },
        }, .{
            .flags = .{ .is_remat = true, .is_hoistable = true },
            .payload = payload,
        });
        if (self.bextr_cache_len < self.bextr_cache.len) {
            self.bextr_cache[self.bextr_cache_len] = .{ .ctrl = ctrl, .bs = bs, .vreg = v_ctrl };
            self.bextr_cache_len += 1;
        }
        return v_ctrl;
    }

    /// Returns `true` iff `id` is live strictly after instruction `inst_idx` in `cur_bid`
    /// (used later in `blk`, live-out of `cur_bid`, or conservatively via `use_counts` when
    /// cross-block liveness fell back on an oversized CFG).
    fn isLiveAfter(
        self: *const Ctx,
        cur_bid: BlockId,
        blk: *const ir.Block,
        inst_idx: usize,
        id: InstId,
    ) bool {
        if (isUsedLaterInBlock(self.func, blk, inst_idx, id, self.fusion)) return true;
        if (self.liveness.valid) return self.liveness.isLiveOut(cur_bid, id);
        return self.use_counts[id.index()] > 1;
    }

    /// Decides whether a commutative 2-address op (`dst = op(a, b)`) should swap operands so
    /// `dst` ties to `b` instead of `a`. Swaps ONLY when `a` is still live after this
    /// instruction (later in `blk` or in `live_out[cur_bid]`) and `b` is dead.
    fn shouldSwapTied(
        self: *const Ctx,
        cur_bid: BlockId,
        blk: *const ir.Block,
        inst_idx: usize,
        a: InstId,
        b: InstId,
    ) bool {
        const a_later = isUsedLaterInBlock(self.func, blk, inst_idx, a, self.fusion);
        const b_later = isUsedLaterInBlock(self.func, blk, inst_idx, b, self.fusion);
        if (self.liveness.valid) {
            const a_live = a_later or self.liveness.isLiveOut(cur_bid, a);
            const b_live = b_later or self.liveness.isLiveOut(cur_bid, b);
            return a_live and !b_live;
        }
        return (a_later and !b_later) or
            (!a_later and !b_later and
                self.use_counts[a.index()] > 1 and self.use_counts[b.index()] == 1);
    }

    fn vregOf(self: *const Ctx, id: InstId) VReg {
        const v = self.inst_vreg[id.index()];
        assert(v != .none);
        return v;
    }

    fn constI32(self: *const Ctx, id: InstId, byte_size: u8) ?i32 {
        return constI32Func(self.func, id, byte_size);
    }

    fn addImm64(self: *Ctx, val: u64) Allocator.Error!u32 {
        const idx: u32 = @intCast(self.out.imms64.items.len);
        try self.out.imms64.append(self.gpa, val);
        return idx;
    }

    fn addMemOp(self: *Ctx, m: MemOp) Allocator.Error!u32 {
        const idx: u32 = @intCast(self.out.mem_ops.items.len);
        try self.out.mem_ops.append(self.gpa, m);
        return idx;
    }

    fn addStoreImmOp(self: *Ctx, s: StoreImmOp) Allocator.Error!u32 {
        const idx: u32 = @intCast(self.out.store_imm_ops.items.len);
        try self.out.store_imm_ops.append(self.gpa, s);
        return idx;
    }

    fn addPrefetchOp(self: *Ctx, p: PrefetchOp) Allocator.Error!u32 {
        const idx: u32 = @intCast(self.out.prefetch_ops.items.len);
        try self.out.prefetch_ops.append(self.gpa, p);
        return idx;
    }

    /// Attempts to lower a `.call`/`.call_indirect` immediately followed by either `.ret`
    /// OR a bare `.jmp(ret_bb, args)` into a single-instruction `ret` block (`ret_bb.insts.len == 1`)
    /// into a sibling tail call (`X86Op.tail_call_nav` / `X86Op.tail_call_indirect`), returning
    /// `true` iff both instructions were consumed.
    ///
    /// Why: Eliminates call/return overhead and stack-frame setup on hot C-ABI dispatchers
    /// (`palloc`, `AllocSetAlloc`, `MemoryContextAlloc`, `MemoryContextReset` sharing an early-return
    /// `ret` block). Fails closed (returning `false` so normal `call; ret/jmp` lowering runs)
    /// whenever calling conventions mismatch, return types differ, Win64 shadow-space/SEH applies,
    /// `ret_bb` performs any work before returning, or an `.auto` indirect call exhausts all
    /// caller-saved GP registers.
    pub fn tryLowerTailCall(self: *Ctx, mb: MBlockId, call_id: InstId, term_id: InstId) IselError!bool {
        if (!self.func_allows_tail_call) return false;
        const call_inst = self.func.instConst(call_id);
        const term_inst = self.func.instConst(term_id);

        // Sibling tail call for C ABI `memset(dst, byte, len)` when followed directly by
        // `ret void`, `ret dst`, or `jmp bare_ret_bb(dst)` in a SysV C ABI function.
        //
        // Why: ISO C guarantees `memset` returns `dst` in `%rax`. Tail-calling `memset`
        // on fallback zero-fill paths (`palloc0`, `MemoryContextAllocZero`) eliminates both
        // the 130B duplicate inline memset body AND avoids keeping `dst` live across a
        // non-tail `call memset` (which would otherwise spill or add a callee-saved push
        // + stack-alignment `sub rsp` to the hot path!).
        if (call_inst.op == .memset) {
            if (self.func.abi_cc != .sysv or self.opts.c_abi_is_win64) return false;
            if (matchSmallZeroMemset(self.func, call_inst, self.use_counts) != null) return false;
            if (!canEmitCallMemset(self.func, call_id, call_inst, self.opts, self.func_has_calls, self.hot_var_zero_memset)) return false;

            const dst_id = call_inst.data.mem_op.dst;
            const ret_ok = blk_ret: {
                const is_void = self.func.ret_types.items.len == 0;
                const is_ptr_ret = self.func.ret_types.items.len == 1 and
                    (self.func.ret_types.items[0] == .ptr or self.func.ret_types.items[0] == .i64);
                if (!is_void and !is_ptr_ret) break :blk_ret false;
                switch (term_inst.op) {
                    .ret => {
                        const ret_vals = self.func.extraInsts(term_inst.data.ret.vals);
                        if (is_void) break :blk_ret ret_vals.len == 0;
                        break :blk_ret ret_vals.len == 1 and ret_vals[0] == dst_id;
                    },
                    .jmp => {
                        const target_bb = term_inst.data.jmp.target;
                        if (target_bb == BlockId.fromIndex(0)) break :blk_ret false;
                        const ret_blk = self.func.blockConst(target_bb);
                        if (ret_blk.insts.items.len != 1) break :blk_ret false;
                        const ret_inst = self.func.instConst(ret_blk.insts.items[0]);
                        if (ret_inst.op != .ret) break :blk_ret false;
                        const ret_vals = self.func.extraInsts(ret_inst.data.ret.vals);
                        if (is_void) break :blk_ret ret_vals.len == 0;
                        if (ret_vals.len != 1) break :blk_ret false;
                        const rv = ret_vals[0];
                        if (rv == dst_id) break :blk_ret true;
                        const rv_i = self.func.instConst(rv);
                        if (rv_i.op == .block_param and rv_i.block == target_bb) {
                            const jmp_args = self.func.extraInsts(term_inst.data.jmp.args);
                            const pidx = rv_i.data.param_index;
                            break :blk_ret pidx < jmp_args.len and jmp_args[pidx] == dst_id;
                        }
                        break :blk_ret false;
                    },
                    else => break :blk_ret false,
                }
            };
            if (!ret_ok) return false;

            const dst_v = self.vregOf(dst_id);
            const byte_id = call_inst.data.mem_op.src_or_byte;
            const byte_v = self.vregOf(byte_id);
            const len_v = self.vregOf(call_inst.data.mem_op.len);
            const bi = self.func.instConst(byte_id);
            // Only skip `movzx esi, sil` when the full 64-bit immediate is 0 (materialized
            // via `xor esi, esi`, leaving all upper bits guaranteed zero); an unmasked `.i8`
            // constant like `0x100` would materialize non-zero upper bits in `esi`.
            const skip_zext = bi.op == .iconst and bi.data.imm64 == 0;
            const payload: u32 = @as(u32, @intFromBool(skip_zext)) << 1;
            self.out.has_calls = true;
            if (self.out.outgoing_calls == .none) {
                self.out.outgoing_calls = .c_abi_only;
            }
            _ = try self.out.vfunc.appendInst(self.gpa, mb, @backingInt(X86Op.tail_call_memset), &.{
                .{ .vreg = dst_v, .kind = .use, .constraint = .{ .fixed = xtarget.gp.rdi } },
                .{ .vreg = byte_v, .kind = .use, .constraint = .{ .fixed = xtarget.gp.rsi } },
                .{ .vreg = len_v, .kind = .use, .constraint = .{ .fixed = xtarget.gp.rdx } },
            }, .{
                .flags = .{ .is_terminator = true, .is_ret = true },
                .payload = payload,
            });
            return true;
        }

        if (call_inst.op != .call and call_inst.op != .call_indirect) return false;

        const is_indirect = call_inst.op == .call_indirect;
        if (!is_indirect and call_inst.data.call.sym_kind != .nav) return false;
        if (call_inst.data.call.flags.is_a64_sret) return false;

        // Require exact matching return arity and scalar type (void or single value returned directly),
        // either via immediate `.ret` or via `.jmp(ret_bb, args)` into a bare return-only block.
        switch (term_inst.op) {
            .ret => {
                const ret_vals = self.func.extraInsts(term_inst.data.ret.vals);
                if (call_inst.ty == .void) {
                    if (ret_vals.len != 0 or self.func.ret_types.items.len != 0) return false;
                } else {
                    if (ret_vals.len != 1 or ret_vals[0] != call_id) return false;
                    if (self.func.ret_types.items.len != 1 or self.func.ret_types.items[0] != call_inst.ty) return false;
                    if (self.use_counts[call_id.index()] != 1) return false;
                }
            },
            .jmp => {
                const target_bb = term_inst.data.jmp.target;
                if (target_bb == BlockId.fromIndex(0)) return false;
                const ret_blk = self.func.blockConst(target_bb);
                if (ret_blk.insts.items.len != 1) return false;
                const ret_inst = self.func.instConst(ret_blk.insts.items[0]);
                if (ret_inst.op != .ret) return false;
                const jmp_args = self.func.extraInsts(term_inst.data.jmp.args);
                const ret_vals = self.func.extraInsts(ret_inst.data.ret.vals);
                if (call_inst.ty == .void) {
                    if (ret_vals.len != 0 or self.func.ret_types.items.len != 0) return false;
                    if (jmp_args.len != 0 or ret_blk.params.items.len != 0) return false;
                } else {
                    if (self.func.ret_types.items.len != 1 or self.func.ret_types.items[0] != call_inst.ty) return false;
                    if (self.use_counts[call_id.index()] != 1) return false;
                    if (ret_vals.len != 1 or jmp_args.len != 1 or ret_blk.params.items.len != 1) return false;
                    if (ret_vals[0] != ret_blk.params.items[0] or jmp_args[0] != call_id) return false;
                }
            },
            else => return false,
        }

        // Strict calling-convention match (never across CCs, never Win64 due to shadow space/SEH).
        const is_sysv_call = call_inst.data.call.cc == @backingInt(std.builtin.CallingConvention.Tag.x86_64_sysv);
        const is_auto_call = call_inst.data.call.cc == @backingInt(std.builtin.CallingConvention.Tag.auto);
        const cc_matches = switch (self.func.abi_cc) {
            .sysv => is_sysv_call,
            .auto => is_auto_call,
            .win64, .aapcs64 => false,
        };
        if (!cc_matches) return false;

        const sysv_varargs = call_inst.data.call.sysv_varargs_fp_count;
        if (sysv_varargs != .none) {
            if (!is_sysv_call or sysv_varargs.count().? > 8) return false;
        }

        const raw_args = self.func.extraInsts(call_inst.data.call.args);
        if (is_indirect and raw_args.len == 0) return false;
        const call_args = if (is_indirect) raw_args[1..] else raw_args;
        const call_int_regs: []const mach.PhysReg = if (is_sysv_call)
            &xtarget.sysv_int_param_regs
        else if (self.opts.use_sysv_auto_regs)
            &xtarget.auto_int_param_regs_kernel
        else
            &xtarget.auto_int_param_regs;

        // Pre-validate argument register counts before appending operands.
        var gp_i: usize = 0;
        var fp_i: usize = 0;
        for (call_args) |arg_id| {
            const arg_rc = scalarRegClass(self.func.instConst(arg_id).ty) orelse return false;
            switch (arg_rc) {
                .gp => {
                    if (gp_i >= call_int_regs.len) return false;
                    gp_i += 1;
                },
                .fp => {
                    if (fp_i >= xtarget.auto_sse_param_regs.len) return false;
                    fp_i += 1;
                },
            }
        }
        if (sysv_varargs.count()) |fp_n| {
            if (fp_n < fp_i) return false;
        }

        // Indirect tail call fused with a single-use 64-bit `.load` -> `jmp *mem` (`tail_call_indirect_mem`).
        const fused_call_ld = if (is_indirect and self.call_mem_ld[call_id.index()] == raw_args[0])
            self.func.instConst(raw_args[0])
        else
            null;
        if (fused_call_ld) |ld| {
            const addr = matchMemAddr(self.func, ld.data.load.ptr, ld.data.load.off, self.use_counts);
            var mem_op: MemOp = .{ .byte_size = 8 };
            var addr_vregs: [2]VReg = undefined;
            var addr_len: usize = 0;
            switch (addr) {
                .reg => |r| {
                    mem_op.disp = ld.data.load.off;
                    addr_vregs[0] = self.vregOf(r);
                    addr_len = 1;
                },
                .reg_disp => |rd| {
                    mem_op.disp = rd.disp;
                    addr_vregs[0] = self.vregOf(rd.base);
                    addr_len = 1;
                },
                .sib => |s| {
                    mem_op.disp = s.disp;
                    mem_op.scale = s.scale;
                    mem_op.is_fp = true; // marks SIB addressing for `tail_call_indirect_mem`
                    addr_vregs[0] = self.vregOf(s.base);
                    addr_vregs[1] = self.vregOf(s.index);
                    addr_len = 2;
                },
                .stack, .stack_sib => unreachable,
            }
            var free_cs: [2]mach.PhysReg = undefined;
            if (is_sysv_call) {
                if (sysv_varargs == .none) {
                    free_cs = .{ xtarget.gp.rax, xtarget.gp.r11 };
                } else {
                    assert(addr_len == 1);
                    free_cs = .{ xtarget.gp.r11, .none };
                }
            } else {
                free_cs = .{ call_int_regs[call_int_regs.len - 1], if (addr_len == 2) call_int_regs[call_int_regs.len - 2] else .none };
            }
            var mem_ops_list: std.ArrayListUnmanaged(Operand) = .empty;
            defer mem_ops_list.deinit(self.gpa);
            for (addr_vregs[0..addr_len], 0..) |vr, ai| {
                try mem_ops_list.append(self.gpa, .{
                    .vreg = vr,
                    .kind = .use,
                    .constraint = .{ .fixed = free_cs[ai] },
                });
            }
            gp_i = 0;
            fp_i = 0;
            for (call_args) |arg_id| {
                const arg_rc = scalarRegClass(self.func.instConst(arg_id).ty).?;
                const preg = switch (arg_rc) {
                    .gp => blk: {
                        const r = call_int_regs[gp_i];
                        gp_i += 1;
                        break :blk r;
                    },
                    .fp => blk: {
                        const r = xtarget.auto_sse_param_regs[fp_i];
                        fp_i += 1;
                        break :blk r;
                    },
                };
                try mem_ops_list.append(self.gpa, .{
                    .vreg = self.vregOf(arg_id),
                    .kind = .use,
                    .constraint = .{ .fixed = preg },
                });
            }
            const mem_idx = try self.addMemOp(mem_op);
            _ = try self.out.vfunc.appendInst(self.gpa, mb, @backingInt(X86Op.tail_call_indirect_mem), mem_ops_list.items, .{
                .flags = .{ .is_terminator = true, .is_ret = true },
                .payload = encodeCallIndirectMemPayload(mem_idx, sysv_varargs),
            });
            return true;
        }

        // Indirect tail call MUST pin its target pointer to a caller-saved GP register that
        // neither overlaps any argument register nor gets overwritten by epilogue `pop`s or `%al`.
        const indirect_reg: mach.PhysReg = if (is_indirect) blk_reg: {
            if (is_sysv_call) {
                break :blk_reg if (sysv_varargs == .none) xtarget.gp.rax else xtarget.gp.r11;
            }
            // `.auto`: last unused caller-saved int param register (fails closed if all 8 used).
            if (gp_i >= call_int_regs.len) return false;
            break :blk_reg call_int_regs[call_int_regs.len - 1];
        } else .none;

        var ops: std.ArrayListUnmanaged(Operand) = .empty;
        defer ops.deinit(self.gpa);
        if (is_indirect) {
            try ops.append(self.gpa, .{
                .vreg = self.vregOf(raw_args[0]),
                .kind = .use,
                .constraint = .{ .fixed = indirect_reg },
            });
        }
        gp_i = 0;
        fp_i = 0;
        for (call_args) |arg_id| {
            const arg_rc = scalarRegClass(self.func.instConst(arg_id).ty).?;
            const preg = switch (arg_rc) {
                .gp => blk: {
                    const r = call_int_regs[gp_i];
                    gp_i += 1;
                    break :blk r;
                },
                .fp => blk: {
                    const r = xtarget.auto_sse_param_regs[fp_i];
                    fp_i += 1;
                    break :blk r;
                },
            };
            try ops.append(self.gpa, .{
                .vreg = self.vregOf(arg_id),
                .kind = .use,
                .constraint = .{ .fixed = preg },
            });
        }

        const vf = &self.out.vfunc;
        if (is_indirect) {
            _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.tail_call_indirect), ops.items, .{
                .flags = .{ .is_terminator = true, .is_ret = true },
                .payload = encodeCallIndirectVarArgs(sysv_varargs),
            });
        } else {
            const nav_idx: u32 = @intCast(self.out.call_navs.items.len);
            try self.out.call_navs.append(self.gpa, .{
                .nav_id = call_inst.data.call.sym_id,
                .sysv_varargs_fp_count = sysv_varargs,
            });
            _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.tail_call_nav), ops.items, .{
                .flags = .{ .is_terminator = true, .is_ret = true },
                .payload = nav_idx,
            });
        }
        return true;
    }

    fn addVecMemOp(self: *Ctx, m: VecMemOp) Allocator.Error!u32 {
        const idx: u32 = @intCast(self.out.vbin_mem_ops.items.len);
        try self.out.vbin_mem_ops.append(self.gpa, m);
        return idx;
    }

    fn addAddSubCarryOp(self: *Ctx, op: AddSubCarryOp) Allocator.Error!u32 {
        const idx: u32 = @intCast(self.out.add_sub_carry_ops.items.len);
        try self.out.add_sub_carry_ops.append(self.gpa, op);
        return idx;
    }

    fn addFmaMemOp(self: *Ctx, m: FmaMemOp) Allocator.Error!u32 {
        const idx: u32 = @intCast(self.out.fma_mem_ops.items.len);
        try self.out.fma_mem_ops.append(self.gpa, m);
        return idx;
    }

    fn addVecSplatMemOp(self: *Ctx, m: VecSplatMemOp) Allocator.Error!u32 {
        const idx: u32 = @intCast(self.out.vsplat_mem_ops.items.len);
        try self.out.vsplat_mem_ops.append(self.gpa, m);
        return idx;
    }

    /// Emits a 0-input, hoistable & rematerializable `[v]pshufb` shuffle-mask constant
    /// (`X86Op.vconst_shuf`) so `mach_licm` hoists it once into loop preheaders and CSEs
    /// duplicates in unrolled bodies.
    fn emitShufMaskConst(self: *Ctx, mb: MBlockId, byte_size: u8, kind: ShufMaskKind) Allocator.Error!VReg {
        const vf = &self.out.vfunc;
        const vr = try vf.addVReg(self.gpa, .fp, byte_size);
        _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.vconst_shuf), &.{
            .{ .vreg = vr, .kind = .def },
        }, .{
            .flags = .{ .is_hoistable = true, .is_remat = true },
            .payload = @backingInt(kind),
        });
        return vr;
    }

    /// Shared liveness-guided FMA3 lowering for both scalar `.fma` (`f32`/`f64`) and packed
    /// `.vfma` (`v128`/`v256` with `.f32`/`.f64`).
    ///
    /// Why: Hardcoding `vfmadd132` (`dst` tied to `a`) forces a `vmov*` copy on every
    /// iteration of `acc = a * b + acc` dot/GEMM loops. Tying `dst` to `c` (`vfmadd231`)
    /// whenever `c` is dead after the FMA — and folding single-use loads directly into the
    /// `rm` slot (`vfmadd231`/`vfmadd213`/`vfmadd132`) — eliminates both copies and loads.
    fn lowerFmaCommon(
        self: *Ctx,
        cur_bid: BlockId,
        mb: MBlockId,
        blk: *const ir.Block,
        inst_idx: usize,
        iid: InstId,
        dst_ty: ScalarType,
        elem: ir.VecElem,
        a: InstId,
        b: InstId,
        c: InstId,
        is_vec: bool,
    ) Allocator.Error!void {
        const vf = &self.out.vfunc;
        const dst = self.vregOf(iid);
        const bs = scalarByteSize(dst_ty).?;
        const fused_ld = self.fma_fused_mem[iid.index()];
        if (fused_ld != .none) {
            const ld = self.func.instConst(fused_ld);
            const form: FmaForm, const tied_v: VReg, const reg_v: VReg = if (fused_ld == b or fused_ld == a) blk_mul: {
                const other = if (fused_ld == b) a else b;
                const c_live = self.isLiveAfter(cur_bid, blk, inst_idx, c);
                const other_live = self.isLiveAfter(cur_bid, blk, inst_idx, other);
                if (!c_live or other_live) {
                    // `vfmadd231 dst(=c), other, [mem]` -> `other * [mem] + c`
                    break :blk_mul .{ .madd231, self.vregOf(c), self.vregOf(other) };
                } else {
                    // `vfmadd132 dst(=other), c, [mem]` -> `other * [mem] + c`
                    break :blk_mul .{ .madd132, self.vregOf(other), self.vregOf(c) };
                }
            } else blk_add: {
                // `fused_ld == c`: `vfmadd213 dst(=tied), reg, [mem_c]` -> `reg * tied + [mem_c]`
                const a_live = self.isLiveAfter(cur_bid, blk, inst_idx, a);
                const b_live = self.isLiveAfter(cur_bid, blk, inst_idx, b);
                if (!a_live or b_live) {
                    break :blk_add .{ .madd213, self.vregOf(a), self.vregOf(b) };
                } else {
                    break :blk_add .{ .madd213, self.vregOf(b), self.vregOf(a) };
                }
            };
            switch (matchMemAddr(self.func, ld.data.load.ptr, ld.data.load.off, self.use_counts)) {
                .stack_sib => |s| {
                    const payload = try self.addFmaMemOp(.{
                        .form = form,
                        .elem = elem,
                        .mem = .{ .slot = s.slot, .disp = s.disp, .byte_size = bs, .scale = s.scale, .is_fp = true },
                    });
                    _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.fma_sib), &.{
                        .{ .vreg = dst, .kind = .def, .constraint = .{ .tied = 1 } },
                        .{ .vreg = tied_v, .kind = .use },
                        .{ .vreg = reg_v, .kind = .use },
                        .{ .vreg = self.vregOf(s.index), .kind = .use },
                    }, .{ .payload = payload });
                },
                .sib => |s| {
                    const payload = try self.addFmaMemOp(.{
                        .form = form,
                        .elem = elem,
                        .mem = .{ .disp = s.disp, .byte_size = bs, .scale = s.scale, .is_fp = true },
                    });
                    _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.fma_sib), &.{
                        .{ .vreg = dst, .kind = .def, .constraint = .{ .tied = 1 } },
                        .{ .vreg = tied_v, .kind = .use },
                        .{ .vreg = reg_v, .kind = .use },
                        .{ .vreg = self.vregOf(s.base), .kind = .use },
                        .{ .vreg = self.vregOf(s.index), .kind = .use },
                    }, .{ .payload = payload });
                },
                .stack => |st| {
                    const payload = try self.addFmaMemOp(.{
                        .form = form,
                        .elem = elem,
                        .mem = .{ .slot = st.slot, .disp = st.disp, .byte_size = bs, .is_fp = true },
                    });
                    _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.fma_mem), &.{
                        .{ .vreg = dst, .kind = .def, .constraint = .{ .tied = 1 } },
                        .{ .vreg = tied_v, .kind = .use },
                        .{ .vreg = reg_v, .kind = .use },
                    }, .{ .payload = payload });
                },
                .reg_disp => |rd| {
                    const payload = try self.addFmaMemOp(.{
                        .form = form,
                        .elem = elem,
                        .mem = .{ .disp = rd.disp, .byte_size = bs, .is_fp = true },
                    });
                    _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.fma_mem), &.{
                        .{ .vreg = dst, .kind = .def, .constraint = .{ .tied = 1 } },
                        .{ .vreg = tied_v, .kind = .use },
                        .{ .vreg = reg_v, .kind = .use },
                        .{ .vreg = self.vregOf(rd.base), .kind = .use },
                    }, .{ .payload = payload });
                },
                .reg => |r| {
                    const payload = try self.addFmaMemOp(.{
                        .form = form,
                        .elem = elem,
                        .mem = .{ .disp = ld.data.load.off, .byte_size = bs, .is_fp = true },
                    });
                    _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.fma_mem), &.{
                        .{ .vreg = dst, .kind = .def, .constraint = .{ .tied = 1 } },
                        .{ .vreg = tied_v, .kind = .use },
                        .{ .vreg = reg_v, .kind = .use },
                        .{ .vreg = self.vregOf(r), .kind = .use },
                    }, .{ .payload = payload });
                },
            }
            return;
        }

        // Register-only FMA3: prefer tying `dst` to `c` (`vfmadd231`) whenever `c` is dead
        // (the common loop accumulator!) or all three operands remain live; otherwise tie to
        // whichever multiplicand (`a` or `b`) is dead (`vfmadd213`, switching to `vfmadd132`
        // automatically in `emit_mir` if `spill_fold` folds operand 2).
        const a_live = self.isLiveAfter(cur_bid, blk, inst_idx, a);
        const b_live = self.isLiveAfter(cur_bid, blk, inst_idx, b);
        const c_live = self.isLiveAfter(cur_bid, blk, inst_idx, c);
        const a_v = self.vregOf(a);
        const b_v = self.vregOf(b);
        const c_v = self.vregOf(c);

        const tied_is_addend: bool, const op1: VReg, const op2: VReg, const op3: VReg =
            if (!c_live or (a_live and b_live))
                .{ true, c_v, a_v, b_v }
            else if (!a_live)
                .{ false, a_v, b_v, c_v }
            else
                .{ false, b_v, a_v, c_v };

        const xop: X86Op = if (is_vec) .vfma else .fma;
        const payload: u32 = if (is_vec)
            (@as(u32, @intFromBool(tied_is_addend)) << 8) | @backingInt(elem)
        else
            @intFromBool(tied_is_addend);
        _ = try vf.appendInst(self.gpa, mb, @backingInt(xop), &.{
            .{ .vreg = dst, .kind = .def, .constraint = .{ .tied = 1 } },
            .{ .vreg = op1, .kind = .use },
            .{ .vreg = op2, .kind = .use },
            .{ .vreg = op3, .kind = .use },
        }, .{ .payload = payload });
    }

    fn addVecLoadExtOp(self: *Ctx, m: VecLoadExtOp) Allocator.Error!u32 {
        const idx: u32 = @intCast(self.out.vload_ext_ops.items.len);
        try self.out.vload_ext_ops.append(self.gpa, m);
        return idx;
    }

    fn addVecStoreTruncOp(self: *Ctx, m: VecStoreTruncOp) Allocator.Error!u32 {
        const idx: u32 = @intCast(self.out.vstore_trunc_ops.items.len);
        try self.out.vstore_trunc_ops.append(self.gpa, m);
        return idx;
    }

    fn addGpAluMemOp(self: *Ctx, m: GpAluMemOp) Allocator.Error!u32 {
        const idx: u32 = @intCast(self.out.gp_alu_mem_ops.items.len);
        try self.out.gp_alu_mem_ops.append(self.gpa, m);
        return idx;
    }

    fn addGpRmwMemOp(self: *Ctx, m: GpRmwMemOp) Allocator.Error!u32 {
        const idx: u32 = @intCast(self.out.gp_rmw_mem_ops.items.len);
        try self.out.gp_rmw_mem_ops.append(self.gpa, m);
        return idx;
    }

    fn addCmpOp(self: *Ctx, c: CmpOp) Allocator.Error!u32 {
        const idx: u32 = @intCast(self.out.cmp_ops.items.len);
        try self.out.cmp_ops.append(self.gpa, c);
        return idx;
    }

    fn addCastOp(self: *Ctx, c: CastOp) Allocator.Error!u32 {
        const idx: u32 = @intCast(self.out.cast_ops.items.len);
        try self.out.cast_ops.append(self.gpa, c);
        return idx;
    }

    fn addEdgeFromRange(self: *Ctx, mb: MBlockId, target: BlockId, args_range: ir.ExtraRange) Allocator.Error!void {
        const ir_args = self.func.extraInsts(args_range);
        var vargs: std.ArrayListUnmanaged(VReg) = .empty;
        defer vargs.deinit(self.gpa);
        try vargs.ensureTotalCapacity(self.gpa, ir_args.len);
        for (ir_args) |a| vargs.appendAssumeCapacity(self.vregOf(a));
        try self.out.vfunc.addEdge(self.gpa, mb, MBlockId.fromIndex(target.index()), vargs.items);
    }

    /// Emits a synthesized 3-argument C ABI memory helper call (`call_memcpy`, `call_memmove`,
    /// or `call_memset`) with exact SysV/Win64 arg registers, clobber masks, and Win64 32-byte
    /// shadow space.
    fn emitCAbiMemCall(
        self: *Ctx,
        mb: MBlockId,
        xop: X86Op,
        dst_v: VReg,
        arg1_v: VReg,
        len_v: VReg,
        skip_zext_arg1: bool,
    ) Allocator.Error!void {
        const is_win64_target = self.opts.c_abi_is_win64 or self.func.abi_cc == .win64;
        const arg_regs: [3]mach.PhysReg = if (is_win64_target)
            .{ xtarget.gp.rcx, xtarget.gp.rdx, xtarget.gp.r8 }
        else
            .{ xtarget.gp.rdi, xtarget.gp.rsi, xtarget.gp.rdx };
        const clobbers_gp = if (is_win64_target)
            xtarget.win64_call_clobbers_gp
        else
            xtarget.sysv_call_clobbers_gp;
        self.out.has_calls = true;
        if (self.out.outgoing_calls == .none) {
            self.out.outgoing_calls = .c_abi_only;
        }
        if (is_win64_target) {
            self.out.min_call_stack_bytes = @max(self.out.min_call_stack_bytes, 32);
        }
        const payload: u32 = if (xop == .call_memset)
            @as(u32, @intFromBool(is_win64_target)) | (@as(u32, @intFromBool(skip_zext_arg1)) << 1)
        else
            0;
        _ = try self.out.vfunc.appendInst(self.gpa, mb, @backingInt(xop), &.{
            .{ .vreg = dst_v, .kind = .use, .constraint = .{ .fixed = arg_regs[0] } },
            .{ .vreg = arg1_v, .kind = .use, .constraint = .{ .fixed = arg_regs[1] } },
            .{ .vreg = len_v, .kind = .use, .constraint = .{ .fixed = arg_regs[2] } },
        }, .{
            .flags = .{ .is_call = true },
            .payload = payload,
            .clobbers_gp = clobbers_gp,
            .clobbers_fp = if (self.opts.has_avx512f and self.opts.has_avx512vl)
                xtarget.auto_call_clobbers_fp_avx512
            else
                xtarget.auto_call_clobbers_fp,
        });
    }

    fn lowerLoadInto(self: *Ctx, mb: MBlockId, dst: VReg, inst: *const ir.Inst) IselError!void {
        return self.lowerLoadIntoSigned(mb, dst, inst, false);
    }

    fn lowerLoadIntoSigned(self: *Ctx, mb: MBlockId, dst: VReg, inst: *const ir.Inst, is_signed: bool) IselError!void {
        // x86_64 TSO: aligned 1/2/4/8-byte scalar GP loads are naturally atomic!
        if (inst.data.load.flags.is_atomic and (inst.ty.isFloat() or inst.ty.isVector() or inst.ty == .i1)) {
            return error.Unsupported;
        }
        const vf = &self.out.vfunc;
        const bs = scalarByteSize(inst.ty) orelse return error.Unsupported;
        const is_fp = inst.ty.isFloat() or inst.ty.isVector();
        if (matchArgAddrLoad(self.func, inst)) |arg_off| {
            self.out.has_arg_addr = true;
            const payload = try self.addMemOp(.{
                .disp = @intCast(arg_off),
                .byte_size = bs,
                .is_fp = is_fp,
                .is_signed = is_signed,
            });
            _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.load_arg), &.{
                .{ .vreg = dst, .kind = .def },
            }, .{ .payload = payload });
            return;
        }
        const allow_direct = self.opts.allowDirectSymPc32();
        if (!is_fp and (!is_signed or allow_direct)) {
            if (matchDirectSymLoad(self.func, inst.data.load.ptr, inst.data.load.off, bs, allow_direct)) |ds| {
                const payload = try self.addMemOp(.{
                    .disp = ds.disp,
                    .byte_size = bs,
                    // On `load_rip` (strictly GP), `is_fp` signals non-PIC ELF `movzx` for <32b loads.
                    .is_fp = bs < 4 and allow_direct and !is_signed,
                    .is_signed = is_signed,
                    .uav_id = if (ds.sym_kind == .uav) ds.sym_id else NONE_UAV,
                    .nav_id = if (ds.sym_kind == .nav) ds.sym_id else NONE_UAV,
                });
                _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.load_rip), &.{
                    .{ .vreg = dst, .kind = .def },
                }, .{ .payload = payload });
                return;
            }
        }
        if (self.opts.allow_abs_sym_sib and !is_fp) {
            if (matchStaticSymSib(self.func, inst.data.load.ptr, inst.data.load.off, self.use_counts)) |ss| {
                const idx_v = self.vregOf(ss.index);
                const payload = try self.addMemOp(.{
                    .disp = ss.disp,
                    .byte_size = bs,
                    .scale = ss.scale,
                    .is_fp = false,
                    .is_signed = is_signed,
                    .uav_id = if (ss.sym_kind == .uav) ss.sym_id else NONE_UAV,
                    .nav_id = if (ss.sym_kind == .nav) ss.sym_id else NONE_UAV,
                });
                _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.load_sib), &.{
                    .{ .vreg = dst, .kind = .def },
                    .{ .vreg = idx_v, .kind = .use },
                }, .{ .payload = payload });
                return;
            }
        }
        switch (matchMemAddr(self.func, inst.data.load.ptr, inst.data.load.off, self.use_counts)) {
            .stack => |st| {
                const payload = try self.addMemOp(.{
                    .slot = st.slot,
                    .disp = st.disp,
                    .byte_size = bs,
                    .is_fp = is_fp,
                    .is_signed = is_signed,
                });
                _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.load_slot), &.{
                    .{ .vreg = dst, .kind = .def },
                }, .{ .payload = payload });
            },
            .stack_sib => |s| {
                const idx_v = self.vregOf(s.index);
                const payload = try self.addMemOp(.{
                    .slot = s.slot,
                    .disp = s.disp,
                    .byte_size = bs,
                    .scale = s.scale,
                    .is_fp = is_fp,
                    .is_signed = is_signed,
                });
                _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.load_sib), &.{
                    .{ .vreg = dst, .kind = .def },
                    .{ .vreg = idx_v, .kind = .use },
                }, .{ .payload = payload });
            },
            .sib => |s| {
                const base_v = self.vregOf(s.base);
                const idx_v = self.vregOf(s.index);
                const payload = try self.addMemOp(.{
                    .disp = s.disp,
                    .byte_size = bs,
                    .scale = s.scale,
                    .is_fp = is_fp,
                    .is_signed = is_signed,
                });
                _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.load_sib), &.{
                    .{ .vreg = dst, .kind = .def },
                    .{ .vreg = base_v, .kind = .use },
                    .{ .vreg = idx_v, .kind = .use },
                }, .{ .payload = payload });
            },
            .reg_disp => |rd| {
                const ptr_v = self.vregOf(rd.base);
                const payload = try self.addMemOp(.{
                    .disp = rd.disp,
                    .byte_size = bs,
                    .is_fp = is_fp,
                    .is_signed = is_signed,
                });
                _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.load), &.{
                    .{ .vreg = dst, .kind = .def },
                    .{ .vreg = ptr_v, .kind = .use },
                }, .{ .payload = payload });
            },
            .reg => |r| {
                const ptr_v = self.vregOf(r);
                const payload = try self.addMemOp(.{
                    .disp = inst.data.load.off,
                    .byte_size = bs,
                    .is_fp = is_fp,
                    .is_signed = is_signed,
                });
                _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.load), &.{
                    .{ .vreg = dst, .kind = .def },
                    .{ .vreg = ptr_v, .kind = .use },
                }, .{ .payload = payload });
            },
        }
    }

    /// Emits a single chunk load (`load_slot`, `load_sib`, or `load`) at `addr + off`
    /// into a freshly allocated temporary VReg for inline constant-size `.memcpy` lowering.
    fn emitMemChunkLoad(
        self: *Ctx,
        mb: MBlockId,
        addr: MemAddrMatch,
        off: i32,
        byte_size: u8,
        is_fp: bool,
    ) IselError!VReg {
        const vf = &self.out.vfunc;
        const dst_v = try vf.addVReg(self.gpa, if (is_fp) .fp else .gp, byte_size);
        switch (addr) {
            .stack => |st| {
                const payload = try self.addMemOp(.{
                    .slot = st.slot,
                    .disp = st.disp + off,
                    .byte_size = byte_size,
                    .is_fp = is_fp,
                });
                _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.load_slot), &.{
                    .{ .vreg = dst_v, .kind = .def },
                }, .{ .payload = payload });
            },
            .stack_sib => |s| {
                const payload = try self.addMemOp(.{
                    .slot = s.slot,
                    .disp = s.disp + off,
                    .byte_size = byte_size,
                    .scale = s.scale,
                    .is_fp = is_fp,
                });
                _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.load_sib), &.{
                    .{ .vreg = dst_v, .kind = .def },
                    .{ .vreg = self.vregOf(s.index), .kind = .use },
                }, .{ .payload = payload });
            },
            .sib => |s| {
                const payload = try self.addMemOp(.{
                    .disp = s.disp + off,
                    .byte_size = byte_size,
                    .scale = s.scale,
                    .is_fp = is_fp,
                });
                _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.load_sib), &.{
                    .{ .vreg = dst_v, .kind = .def },
                    .{ .vreg = self.vregOf(s.base), .kind = .use },
                    .{ .vreg = self.vregOf(s.index), .kind = .use },
                }, .{ .payload = payload });
            },
            .reg_disp => |rd| {
                const payload = try self.addMemOp(.{
                    .disp = rd.disp + off,
                    .byte_size = byte_size,
                    .is_fp = is_fp,
                });
                _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.load), &.{
                    .{ .vreg = dst_v, .kind = .def },
                    .{ .vreg = self.vregOf(rd.base), .kind = .use },
                }, .{ .payload = payload });
            },
            .reg => |r| {
                const payload = try self.addMemOp(.{
                    .disp = off,
                    .byte_size = byte_size,
                    .is_fp = is_fp,
                });
                _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.load), &.{
                    .{ .vreg = dst_v, .kind = .def },
                    .{ .vreg = self.vregOf(r), .kind = .use },
                }, .{ .payload = payload });
            },
        }
        return dst_v;
    }

    /// Emits a single zero-chunk store (`store_slot`, `store_sib`, or `store`) at `addr + off`
    /// for inline small-zero `memset` lowering.
    fn emitZeroChunkStore(
        self: *Ctx,
        mb: MBlockId,
        addr: MemAddrMatch,
        off: i32,
        byte_size: u8,
        is_fp: bool,
        zero_v: VReg,
    ) IselError!void {
        const vf = &self.out.vfunc;
        switch (addr) {
            .stack => |st| {
                const payload = try self.addMemOp(.{
                    .slot = st.slot,
                    .disp = st.disp + off,
                    .byte_size = byte_size,
                    .is_fp = is_fp,
                });
                _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.store_slot), &.{
                    .{ .vreg = zero_v, .kind = .use },
                }, .{ .payload = payload });
            },
            .stack_sib => |s| {
                const payload = try self.addMemOp(.{
                    .slot = s.slot,
                    .disp = s.disp + off,
                    .byte_size = byte_size,
                    .scale = s.scale,
                    .is_fp = is_fp,
                });
                _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.store_sib), &.{
                    .{ .vreg = self.vregOf(s.index), .kind = .use },
                    .{ .vreg = zero_v, .kind = .use },
                }, .{ .payload = payload });
            },
            .sib => |s| {
                const payload = try self.addMemOp(.{
                    .disp = s.disp + off,
                    .byte_size = byte_size,
                    .scale = s.scale,
                    .is_fp = is_fp,
                });
                _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.store_sib), &.{
                    .{ .vreg = self.vregOf(s.base), .kind = .use },
                    .{ .vreg = self.vregOf(s.index), .kind = .use },
                    .{ .vreg = zero_v, .kind = .use },
                }, .{ .payload = payload });
            },
            .reg_disp => |rd| {
                const payload = try self.addMemOp(.{
                    .disp = rd.disp + off,
                    .byte_size = byte_size,
                    .is_fp = is_fp,
                });
                _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.store), &.{
                    .{ .vreg = self.vregOf(rd.base), .kind = .use },
                    .{ .vreg = zero_v, .kind = .use },
                }, .{ .payload = payload });
            },
            .reg => |r| {
                const payload = try self.addMemOp(.{
                    .disp = off,
                    .byte_size = byte_size,
                    .is_fp = is_fp,
                });
                _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.store), &.{
                    .{ .vreg = self.vregOf(r), .kind = .use },
                    .{ .vreg = zero_v, .kind = .use },
                }, .{ .payload = payload });
            },
        }
    }

    pub fn lowerInst(self: *Ctx, cur_bid: ir.BlockId, mb: MBlockId, blk: *const ir.Block, inst_idx: usize, iid: InstId, ret2_id: ?InstId) IselError!void {
        const inst = self.func.instConst(iid);
        const vf = &self.out.vfunc;

        switch (inst.op) {
            .block_param => unreachable,
            .iconst => {
                const dst = self.vregOf(iid);
                const payload = try self.addImm64(inst.data.imm64);
                const imm_s: i64 = @bitCast(inst.data.imm64);
                const is_movabs = inst.data.imm64 > std.math.maxInt(u32) and (imm_s < std.math.minInt(i32) or imm_s >= 0);
                _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.mov_imm), &.{
                    .{ .vreg = dst, .kind = .def },
                }, .{
                    .flags = .{ .is_remat = true, .is_hoistable = is_movabs },
                    .payload = payload,
                });
            },
            .fconst => {
                const dst = self.vregOf(iid);
                const payload = try self.addImm64(inst.data.imm64);
                _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.fconst_bits), &.{
                    .{ .vreg = dst, .kind = .def },
                }, .{
                    .flags = .{
                        .is_hoistable = inst.data.imm64 != 0,
                        .is_remat = inst.data.imm64 == 0,
                    },
                    .payload = payload,
                });
            },
            .vzero => {
                if (inst.ty == .v256 and !self.opts.has_avx2) return error.Unsupported;
                if (inst.ty == .v512 and !self.opts.has_avx512f) return error.Unsupported;
                const dst = self.vregOf(iid);
                _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.vzero), &.{
                    .{ .vreg = dst, .kind = .def },
                }, .{ .flags = .{ .is_remat = true } });
            },
            .vsplat => {
                if (inst.ty == .v256 and !self.opts.has_avx2) return error.Unsupported;
                if (inst.ty == .v512 and !self.opts.has_avx512f) return error.Unsupported;
                const dst = self.vregOf(iid);
                const elem = inst.data.vsplat.elem;
                if (inst.ty == .v512 and (elem == .i8 or elem == .i16) and !self.opts.has_avx512bw) return error.Unsupported;
                const fused_ld = self.vsplat_fused_mem[iid.index()];
                if (fused_ld != .none) {
                    const ld = self.func.instConst(fused_ld);
                    const elem_bs: u8 = @intCast(elem.byteSize());
                    const is_fp = elem == .f32 or elem == .f64;
                    switch (matchMemAddr(self.func, ld.data.load.ptr, ld.data.load.off, self.use_counts)) {
                        .stack_sib => |s| {
                            const payload = try self.addVecSplatMemOp(.{
                                .elem = elem,
                                .mem = .{ .slot = s.slot, .disp = s.disp, .byte_size = elem_bs, .scale = s.scale, .is_fp = is_fp },
                            });
                            _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.vsplat_sib), &.{
                                .{ .vreg = dst, .kind = .def },
                                .{ .vreg = self.vregOf(s.index), .kind = .use },
                            }, .{ .payload = payload });
                        },
                        .sib => |s| {
                            const payload = try self.addVecSplatMemOp(.{
                                .elem = elem,
                                .mem = .{ .disp = s.disp, .byte_size = elem_bs, .scale = s.scale, .is_fp = is_fp },
                            });
                            _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.vsplat_sib), &.{
                                .{ .vreg = dst, .kind = .def },
                                .{ .vreg = self.vregOf(s.base), .kind = .use },
                                .{ .vreg = self.vregOf(s.index), .kind = .use },
                            }, .{ .payload = payload });
                        },
                        .stack => |st| {
                            const payload = try self.addVecSplatMemOp(.{
                                .elem = elem,
                                .mem = .{ .slot = st.slot, .disp = st.disp, .byte_size = elem_bs, .is_fp = is_fp },
                            });
                            _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.vsplat_mem), &.{
                                .{ .vreg = dst, .kind = .def },
                            }, .{ .payload = payload });
                        },
                        .reg_disp => |rd| {
                            const payload = try self.addVecSplatMemOp(.{
                                .elem = elem,
                                .mem = .{ .disp = rd.disp, .byte_size = elem_bs, .is_fp = is_fp },
                            });
                            _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.vsplat_mem), &.{
                                .{ .vreg = dst, .kind = .def },
                                .{ .vreg = self.vregOf(rd.base), .kind = .use },
                            }, .{ .payload = payload });
                        },
                        .reg => |r| {
                            const payload = try self.addVecSplatMemOp(.{
                                .elem = elem,
                                .mem = .{ .disp = ld.data.load.off, .byte_size = elem_bs, .is_fp = is_fp },
                            });
                            _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.vsplat_mem), &.{
                                .{ .vreg = dst, .kind = .def },
                                .{ .vreg = self.vregOf(r), .kind = .use },
                            }, .{ .payload = payload });
                        },
                    }
                    return;
                }
                const src_v = self.vregOf(inst.data.vsplat.a);
                _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.vsplat), &.{
                    .{ .vreg = dst, .kind = .def },
                    .{ .vreg = src_v, .kind = .use },
                }, .{
                    .flags = .{ .is_hoistable = true },
                    .payload = @backingInt(elem),
                });
            },
            .vbin => {
                const vb = inst.data.vbin;
                if (!isVbinSupported(vb.op, vb.elem, inst.ty, self.opts)) return error.Unsupported;
                const dst = self.vregOf(iid);
                const fused_ld = self.vbin_fused_mem[iid.index()];
                if (fused_ld != .none) {
                    const vec_bs: u8 = scalarByteSize(inst.ty).?;
                    const reg_op_id = if (vb.a == fused_ld) vb.b else vb.a;
                    const reg_v = self.vregOf(reg_op_id);
                    const ld = self.func.instConst(fused_ld);
                    switch (matchMemAddr(self.func, ld.data.load.ptr, ld.data.load.off, self.use_counts)) {
                        .stack => |st| {
                            const payload = try self.addVecMemOp(.{
                                .vop = vb.op,
                                .elem = vb.elem,
                                .mem = .{
                                    .slot = st.slot,
                                    .disp = st.disp,
                                    .byte_size = vec_bs,
                                    .is_fp = true,
                                },
                            });
                            _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.vbin_mem), &.{
                                .{ .vreg = dst, .kind = .def },
                                .{ .vreg = reg_v, .kind = .use },
                            }, .{ .payload = payload });
                        },
                        .stack_sib => |s| {
                            const payload = try self.addVecMemOp(.{
                                .vop = vb.op,
                                .elem = vb.elem,
                                .mem = .{
                                    .slot = s.slot,
                                    .disp = s.disp,
                                    .byte_size = vec_bs,
                                    .scale = s.scale,
                                    .is_fp = true,
                                },
                            });
                            _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.vbin_sib), &.{
                                .{ .vreg = dst, .kind = .def },
                                .{ .vreg = reg_v, .kind = .use },
                                .{ .vreg = self.vregOf(s.index), .kind = .use },
                            }, .{ .payload = payload });
                        },
                        .sib => |s| {
                            const payload = try self.addVecMemOp(.{
                                .vop = vb.op,
                                .elem = vb.elem,
                                .mem = .{
                                    .disp = s.disp,
                                    .byte_size = vec_bs,
                                    .scale = s.scale,
                                    .is_fp = true,
                                },
                            });
                            _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.vbin_sib), &.{
                                .{ .vreg = dst, .kind = .def },
                                .{ .vreg = reg_v, .kind = .use },
                                .{ .vreg = self.vregOf(s.base), .kind = .use },
                                .{ .vreg = self.vregOf(s.index), .kind = .use },
                            }, .{ .payload = payload });
                        },
                        .reg_disp => |rd| {
                            const payload = try self.addVecMemOp(.{
                                .vop = vb.op,
                                .elem = vb.elem,
                                .mem = .{
                                    .disp = rd.disp,
                                    .byte_size = vec_bs,
                                    .is_fp = true,
                                },
                            });
                            _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.vbin_mem), &.{
                                .{ .vreg = dst, .kind = .def },
                                .{ .vreg = reg_v, .kind = .use },
                                .{ .vreg = self.vregOf(rd.base), .kind = .use },
                            }, .{ .payload = payload });
                        },
                        .reg => |r| {
                            const payload = try self.addVecMemOp(.{
                                .vop = vb.op,
                                .elem = vb.elem,
                                .mem = .{
                                    .disp = ld.data.load.off,
                                    .byte_size = vec_bs,
                                    .is_fp = true,
                                },
                            });
                            _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.vbin_mem), &.{
                                .{ .vreg = dst, .kind = .def },
                                .{ .vreg = reg_v, .kind = .use },
                                .{ .vreg = self.vregOf(r), .kind = .use },
                            }, .{ .payload = payload });
                        },
                    }
                    return;
                }
                if (matchVpdpWssd(self.func, inst, self.use_counts, self.fusion.fused_vbin_load, self.opts)) |dp| {
                    _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.vpdp), &.{
                        .{ .vreg = dst, .kind = .def, .constraint = .{ .tied = 1 } },
                        .{ .vreg = self.vregOf(dp.acc), .kind = .use },
                        .{ .vreg = self.vregOf(dp.a), .kind = .use },
                        .{ .vreg = self.vregOf(dp.b), .kind = .use },
                    }, .{ .payload = @backingInt(ir.VecElem.i16) });
                    return;
                }
                if (matchVrotate(self.func, inst, self.use_counts, self.opts)) |rot| {
                    if (rot.cnt == .none) {
                        const payload: u32 = (@as(u32, @intFromBool(rot.is_left)) << 16) | (@as(u32, @backingInt(rot.elem)) << 8) | rot.amt;
                        _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.vrotate_imm), &.{
                            .{ .vreg = dst, .kind = .def },
                            .{ .vreg = self.vregOf(rot.src), .kind = .use },
                        }, .{ .payload = payload });
                    } else {
                        const payload: u32 = (@as(u32, @intFromBool(rot.is_left)) << 8) | @backingInt(rot.elem);
                        _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.vrotate_var), &.{
                            .{ .vreg = dst, .kind = .def },
                            .{ .vreg = self.vregOf(rot.src), .kind = .use },
                            .{ .vreg = self.vregOf(rot.cnt), .kind = .use },
                        }, .{ .payload = payload });
                    }
                    return;
                }
                if (matchVfunnel(self.func, inst, self.use_counts, self.opts)) |fnl| {
                    if (fnl.cnt == .none) {
                        const payload: u32 = (@as(u32, @intFromBool(fnl.is_left)) << 16) | (@as(u32, @backingInt(fnl.elem)) << 8) | fnl.amt;
                        _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.vfunnel_imm), &.{
                            .{ .vreg = dst, .kind = .def },
                            .{ .vreg = self.vregOf(fnl.hi), .kind = .use },
                            .{ .vreg = self.vregOf(fnl.lo), .kind = .use },
                        }, .{ .payload = payload });
                    } else {
                        const payload: u32 = (@as(u32, @intFromBool(fnl.is_left)) << 8) | @backingInt(fnl.elem);
                        _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.vfunnel_var), &.{
                            .{ .vreg = dst, .kind = .def, .constraint = .{ .tied = 1 } },
                            .{ .vreg = self.vregOf(fnl.hi), .kind = .use },
                            .{ .vreg = self.vregOf(fnl.lo), .kind = .use },
                            .{ .vreg = self.vregOf(fnl.cnt), .kind = .use },
                        }, .{ .payload = payload });
                    }
                    return;
                }
                if (matchVpternlog(self.func, inst, self.use_counts, self.fusion.fused_vbin_load, self.opts)) |tl| {
                    const is_64: u32 = @intFromBool(vb.elem == .i64 or vb.elem == .f64);
                    const payload: u32 = (is_64 << 8) | tl.imm8;
                    _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.vpternlog), &.{
                        .{ .vreg = dst, .kind = .def, .constraint = .{ .tied = 1 } },
                        .{ .vreg = self.vregOf(tl.a), .kind = .use },
                        .{ .vreg = self.vregOf(tl.b), .kind = .use },
                        .{ .vreg = self.vregOf(tl.c), .kind = .use },
                    }, .{ .payload = payload });
                    return;
                }
                if (matchVpandn(self.func, inst, self.use_counts, self.fusion.fused_vbin_load)) |pn| {
                    const use_vex = inst.ty != .v128 or self.opts.has_avx;
                    const def_constraint: mach.RegConstraint = if (use_vex) .any else .{ .tied = 1 };
                    _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.vpandn), &.{
                        .{ .vreg = dst, .kind = .def, .constraint = def_constraint },
                        .{ .vreg = self.vregOf(pn.not_src), .kind = .use },
                        .{ .vreg = self.vregOf(pn.other), .kind = .use },
                    }, .{});
                    return;
                }
                const a_v = self.vregOf(vb.a);
                const b_v = self.vregOf(vb.b);
                const payload: u32 = (@as(u32, @backingInt(vb.op)) << 8) | @backingInt(vb.elem);
                // VEX 128-bit, AVX2 256-bit, and EVEX 512-bit packed ALU instructions are 3-address;
                // legacy SSE2 128-bit instructions are 2-address (def tied to a_v).
                const def_constraint: mach.RegConstraint = if (inst.ty != .v128 or self.opts.has_avx) .any else .{ .tied = 1 };
                _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.vbin), &.{
                    .{ .vreg = dst, .kind = .def, .constraint = def_constraint },
                    .{ .vreg = a_v, .kind = .use },
                    .{ .vreg = b_v, .kind = .use },
                }, .{ .payload = payload });
            },
            .vreduce => {
                const vr = inst.data.vred;
                const src_ty = self.func.instConst(vr.a).ty;
                if (src_ty == .v256 and !self.opts.has_avx2) return error.Unsupported;
                // `.v512` shuffle-reduce tree lowers through EVEX.256 -> EVEX.128, requiring AVX-512VL.
                if (src_ty == .v512 and (!self.opts.has_avx512f or !self.opts.has_avx512vl)) return error.Unsupported;
                if (src_ty == .v512 and (vr.elem == .i8 or vr.elem == .i16) and !self.opts.has_avx512bw) return error.Unsupported;
                if (vr.elem == .f32 or vr.elem == .f64) return error.Unsupported;
                switch (vr.op) {
                    .smin, .smax, .umin, .umax => {
                        const as_bin: ir.VecBinOp = switch (vr.op) {
                            .smin => .smin,
                            .smax => .smax,
                            .umin => .umin,
                            .umax => .umax,
                            else => unreachable,
                        };
                        if (vr.elem == .i64) {
                            if (!isVbinSupported(as_bin, .i64, src_ty, self.opts)) return error.Unsupported;
                        } else if (src_ty == .v256 or src_ty == .v512) {
                            if (!isVbinSupported(as_bin, vr.elem, src_ty, self.opts)) return error.Unsupported;
                        }
                    },
                    else => {},
                }
                const dst = self.vregOf(iid);
                const a_v = self.vregOf(vr.a);
                // Allocate a disjoint `.early_def` vector temp (`tmp_fp != src` and `!= xmm15`) so
                // `emit_mir` can execute a log2 SIMD shuffle-reduce tree across v128/v256/v512.
                const tmp_fp = try vf.addVReg(self.gpa, .fp, if (src_ty == .v512) 32 else 16);
                const payload: u32 = (@as(u32, @backingInt(vr.op)) << 8) | @backingInt(vr.elem);
                _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.vreduce), &.{
                    .{ .vreg = dst, .kind = .def },
                    .{ .vreg = a_v, .kind = .use },
                    .{ .vreg = tmp_fp, .kind = .early_def },
                }, .{ .payload = payload, .clobbers_fp = xtarget.fp.xmm15.mask() });
            },
            .vextract => {
                const vx = inst.data.vextract;
                const src_ty = self.func.instConst(vx.a).ty;
                if (src_ty == .v256 and !self.opts.has_avx2) return error.Unsupported;
                if (src_ty == .v512 and !self.opts.has_avx512f) return error.Unsupported;
                if (src_ty == .v512 and (vx.elem == .i8 or vx.elem == .i16) and !self.opts.has_avx512bw) return error.Unsupported;
                if (src_ty == .v512 and (vx.elem == .i32 or vx.elem == .i64) and !self.opts.has_avx512dq) return error.Unsupported;
                const dst = self.vregOf(iid);
                const src_v = self.vregOf(vx.a);
                const lanes_128: u8 = @intCast(16 / vx.elem.byteSize());
                const in_hi = vx.lane >= lanes_128;
                const sub_lane: u8 = vx.lane % lanes_128;
                const is_int = vx.elem != .f32 and vx.elem != .f64;
                const uses_xmm15 = (src_ty == .v512 and in_hi) or (is_int and (in_hi or (sub_lane != 0 and vx.elem != .i16 and !self.opts.has_sse4_1 and !self.opts.has_avx)));
                const clobbers_fp: u64 = if (uses_xmm15) xtarget.fp.xmm15.mask() else 0;
                const payload: u32 = (@as(u32, vx.lane) << 8) | @backingInt(vx.elem);
                _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.vextract), &.{
                    .{ .vreg = dst, .kind = .def },
                    .{ .vreg = src_v, .kind = .use },
                }, .{ .payload = payload, .clobbers_fp = clobbers_fp });
            },
            .vinsert => {
                const vi = inst.data.vinsert;
                if (inst.ty == .v256 and !self.opts.has_avx2) return error.Unsupported;
                if (inst.ty == .v512 and (!self.opts.has_avx512f or !self.opts.has_avx512vl)) return error.Unsupported;
                if (inst.ty == .v512 and (vi.elem == .i8 or vi.elem == .i16) and !self.opts.has_avx512bw) return error.Unsupported;
                if (inst.ty == .v512 and (vi.elem == .i32 or vi.elem == .i64) and !self.opts.has_avx512dq) return error.Unsupported;
                // `vinsert(.v128, .i32/.i64, lane=0, vzero, val)` lowers to a single zero-extending
                // `[v]movd xmm, r32` or `[v]movq xmm, r64` (even on baseline SSE2, eliminating `vzero`
                // and `vmovdqa + vpinsrd/q`).
                if (inst.ty == .v128 and vi.lane == 0 and (vi.elem == .i32 or vi.elem == .i64) and
                    self.func.instConst(vi.vec).op == .vzero)
                {
                    const dst = self.vregOf(iid);
                    const val_v = self.vregOf(vi.val);
                    const bs: u8 = if (vi.elem == .i64) 8 else 4;
                    const cp = try self.addCastOp(.{ .src_bytes = bs, .dst_bytes = bs });
                    _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.bitcast_gp_to_fp), &.{
                        .{ .vreg = dst, .kind = .def },
                        .{ .vreg = val_v, .kind = .use },
                    }, .{ .payload = cp });
                    return;
                }
                if (vi.elem != .f64 and !self.opts.has_sse4_1 and !self.opts.has_avx) return error.Unsupported;
                const dst = self.vregOf(iid);
                const vec_v = self.vregOf(vi.vec);
                const val_v = self.vregOf(vi.val);
                const payload: u32 = (@as(u32, vi.lane) << 8) | @backingInt(vi.elem);
                _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.vinsert), &.{
                    .{ .vreg = dst, .kind = .def, .constraint = .{ .tied = 1 } },
                    .{ .vreg = vec_v, .kind = .use },
                    .{ .vreg = val_v, .kind = .use },
                }, .{ .payload = payload, .clobbers_fp = if (inst.ty == .v256 or inst.ty == .v512) xtarget.fp.xmm15.mask() else 0 });
            },
            .vload_ext => {
                const vl = inst.data.vload_ext;
                if (inst.ty == .v256 and !self.opts.has_avx2) return error.Unsupported;
                if (inst.ty == .v512 and !self.opts.has_avx512f) return error.Unsupported;
                if (inst.ty == .v512 and vl.src_elem == .i8 and vl.dst_elem == .i16 and !self.opts.has_avx512bw) return error.Unsupported;
                if (inst.ty == .v128 and !self.opts.has_sse4_1 and !self.opts.has_avx) return error.Unsupported;
                const dst = self.vregOf(iid);
                const vec_bytes: u8 = scalarByteSize(inst.ty).?;
                const mem_bytes: u8 = @intCast((@as(u32, vec_bytes) / vl.dst_elem.byteSize()) * vl.src_elem.byteSize());
                switch (matchMemAddr(self.func, vl.ptr, vl.off, self.use_counts)) {
                    .stack_sib => |s| {
                        const payload = try self.addVecLoadExtOp(.{
                            .src_elem = vl.src_elem,
                            .dst_elem = vl.dst_elem,
                            .signed = vl.signed,
                            .mem = .{ .slot = s.slot, .disp = s.disp, .byte_size = mem_bytes, .scale = s.scale, .is_fp = true },
                        });
                        _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.vload_ext_sib), &.{
                            .{ .vreg = dst, .kind = .def },
                            .{ .vreg = self.vregOf(s.index), .kind = .use },
                        }, .{ .payload = payload });
                    },
                    .sib => |s| {
                        const payload = try self.addVecLoadExtOp(.{
                            .src_elem = vl.src_elem,
                            .dst_elem = vl.dst_elem,
                            .signed = vl.signed,
                            .mem = .{ .disp = s.disp, .byte_size = mem_bytes, .scale = s.scale, .is_fp = true },
                        });
                        _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.vload_ext_sib), &.{
                            .{ .vreg = dst, .kind = .def },
                            .{ .vreg = self.vregOf(s.base), .kind = .use },
                            .{ .vreg = self.vregOf(s.index), .kind = .use },
                        }, .{ .payload = payload });
                    },
                    .stack => |st| {
                        const payload = try self.addVecLoadExtOp(.{
                            .src_elem = vl.src_elem,
                            .dst_elem = vl.dst_elem,
                            .signed = vl.signed,
                            .mem = .{ .slot = st.slot, .disp = st.disp, .byte_size = mem_bytes, .is_fp = true },
                        });
                        _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.vload_ext_mem), &.{
                            .{ .vreg = dst, .kind = .def },
                        }, .{ .payload = payload });
                    },
                    .reg_disp => |rd| {
                        const payload = try self.addVecLoadExtOp(.{
                            .src_elem = vl.src_elem,
                            .dst_elem = vl.dst_elem,
                            .signed = vl.signed,
                            .mem = .{ .disp = rd.disp, .byte_size = mem_bytes, .is_fp = true },
                        });
                        _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.vload_ext_mem), &.{
                            .{ .vreg = dst, .kind = .def },
                            .{ .vreg = self.vregOf(rd.base), .kind = .use },
                        }, .{ .payload = payload });
                    },
                    .reg => |r| {
                        const payload = try self.addVecLoadExtOp(.{
                            .src_elem = vl.src_elem,
                            .dst_elem = vl.dst_elem,
                            .signed = vl.signed,
                            .mem = .{ .disp = vl.off, .byte_size = mem_bytes, .is_fp = true },
                        });
                        _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.vload_ext_mem), &.{
                            .{ .vreg = dst, .kind = .def },
                            .{ .vreg = self.vregOf(r), .kind = .use },
                        }, .{ .payload = payload });
                    },
                }
            },
            .vfma => {
                if (!self.opts.has_fma) return error.Unsupported;
                if (inst.ty == .v256 and !self.opts.has_avx2) return error.Unsupported;
                if (inst.ty == .v512 and !self.opts.has_avx512f) return error.Unsupported;
                const vf_data = inst.data.vfma;
                try self.lowerFmaCommon(cur_bid, mb, blk, inst_idx, iid, inst.ty, vf_data.elem, vf_data.a, vf_data.b, vf_data.c, true);
            },
            .vdp => {
                if (!self.opts.has_avx512vnni) return error.Unsupported;
                if (inst.ty != .v512 and !self.opts.has_avx512vl) return error.Unsupported;
                const vd = inst.data.vfma;
                _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.vpdp), &.{
                    .{ .vreg = self.vregOf(iid), .kind = .def, .constraint = .{ .tied = 1 } },
                    .{ .vreg = self.vregOf(vd.c), .kind = .use },
                    .{ .vreg = self.vregOf(vd.a), .kind = .use },
                    .{ .vreg = self.vregOf(vd.b), .kind = .use },
                }, .{ .payload = @backingInt(vd.elem) });
            },
            .vcmp => {
                const vc = inst.data.vcmp;
                if (inst.ty == .v256 and !self.opts.has_avx2) return error.Unsupported;
                if (inst.ty == .v512) {
                    if (!self.opts.has_avx512f) return error.Unsupported;
                    if ((vc.elem == .i8 or vc.elem == .i16) and !self.opts.has_avx512bw) return error.Unsupported;
                    if ((vc.elem == .i32 or vc.elem == .i64 or vc.elem == .f32 or vc.elem == .f64) and !self.opts.has_avx512dq) return error.Unsupported;
                }
                const use_vex = inst.ty != .v128 or self.opts.has_avx;
                if (!vc.is_float) {
                    const ic: ICmpCond = @fromBackingInt(vc.cond);
                    if (ic != .eq and ic != .sgt and ic != .slt) return error.Unsupported;
                    if (vc.elem == .i64 and inst.ty == .v128) {
                        if (ic == .eq) {
                            if (!self.opts.has_sse4_1 and !self.opts.has_avx) return error.Unsupported;
                        } else {
                            if (!self.opts.has_sse4_2 and !self.opts.has_avx) return error.Unsupported;
                        }
                    }
                } else {
                    const fc: FCmpCond = @fromBackingInt(vc.cond);
                    if (!use_vex) {
                        switch (fc) {
                            .oeq, .olt, .ole, .ogt, .oge, .uno, .une, .uge, .ugt, .ord => {},
                            else => return error.Unsupported,
                        }
                    }
                }
                const dst = self.vregOf(iid);
                var a_v = self.vregOf(vc.a);
                var b_v = self.vregOf(vc.b);
                var eff_cond = vc.cond;
                if (!vc.is_float and @as(ICmpCond, @fromBackingInt(vc.cond)) == .slt) {
                    std.mem.swap(VReg, &a_v, &b_v);
                    eff_cond = @backingInt(ICmpCond.sgt);
                } else if (vc.is_float and !use_vex) {
                    const fc: FCmpCond = @fromBackingInt(vc.cond);
                    if (fc == .ogt) {
                        std.mem.swap(VReg, &a_v, &b_v);
                        eff_cond = @backingInt(FCmpCond.olt);
                    } else if (fc == .oge) {
                        std.mem.swap(VReg, &a_v, &b_v);
                        eff_cond = @backingInt(FCmpCond.ole);
                    }
                }
                const payload: u32 = (@as(u32, eff_cond) << 9) | (@as(u32, @intFromBool(vc.is_float)) << 8) | @backingInt(vc.elem);
                const def_c: mach.RegConstraint = if (use_vex) .any else .{ .tied = 1 };
                _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.vcmp), &.{
                    .{ .vreg = dst, .kind = .def, .constraint = def_c },
                    .{ .vreg = a_v, .kind = .use },
                    .{ .vreg = b_v, .kind = .use },
                }, .{ .payload = payload });
            },
            .vselect => {
                const vs = inst.data.vselect;
                if (inst.ty == .v256 and !self.opts.has_avx2) return error.Unsupported;
                if (inst.ty == .v512 and !self.opts.has_avx512f) return error.Unsupported;
                const dst = self.vregOf(iid);
                if (matchVcmpBlend(self.func, inst, self.use_counts, self.opts)) |cb| {
                    // `evex.vpcmpToK` natively encodes all 10 signed/unsigned `ICmpCond` predicates
                    // directly without swapping operands.
                    const payload: u32 = (@as(u32, cb.cond) << 9) | (@as(u32, @intFromBool(cb.is_float)) << 8) | @backingInt(cb.elem);
                    _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.vcmp_blend), &.{
                        .{ .vreg = dst, .kind = .def },
                        .{ .vreg = self.vregOf(cb.ca), .kind = .use },
                        .{ .vreg = self.vregOf(cb.cb), .kind = .use },
                        .{ .vreg = self.vregOf(cb.t), .kind = .use },
                        .{ .vreg = self.vregOf(cb.f), .kind = .use },
                    }, .{ .payload = payload });
                    return;
                }
                if (inst.ty == .v512) {
                    if ((vs.elem == .i8 or vs.elem == .i16) and !self.opts.has_avx512bw) return error.Unsupported;
                    if ((vs.elem == .i32 or vs.elem == .i64 or vs.elem == .f32 or vs.elem == .f64) and !self.opts.has_avx512dq) return error.Unsupported;
                }
                const use_vex = inst.ty != .v128 or self.opts.has_avx;
                const mask_v = self.vregOf(vs.mask);
                const t_v = self.vregOf(vs.t);
                const f_v = self.vregOf(vs.f);
                if (use_vex) {
                    _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.vselect), &.{
                        .{ .vreg = dst, .kind = .def },
                        .{ .vreg = mask_v, .kind = .use },
                        .{ .vreg = t_v, .kind = .use },
                        .{ .vreg = f_v, .kind = .use },
                    }, .{ .payload = @backingInt(vs.elem) });
                } else if (self.opts.has_sse4_1) {
                    // SSE4.1 `pblendvb`/`blendvps`/`blendvpd dst(=f), t, <xmm0>`: 1 instruction,
                    // zero `xmm15` clobber (`dst` tied to `f`, `mask` pinned to implicit `xmm0`).
                    _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.vselect), &.{
                        .{ .vreg = dst, .kind = .def, .constraint = .{ .tied = 3 } },
                        .{ .vreg = mask_v, .kind = .use, .constraint = .{ .fixed = xtarget.fp.xmm0 } },
                        .{ .vreg = t_v, .kind = .use },
                        .{ .vreg = f_v, .kind = .use },
                    }, .{ .payload = @backingInt(vs.elem) });
                } else {
                    _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.vselect), &.{
                        .{ .vreg = dst, .kind = .def, .constraint = .{ .tied = 2 } },
                        .{ .vreg = mask_v, .kind = .use },
                        .{ .vreg = t_v, .kind = .use },
                        .{ .vreg = f_v, .kind = .use },
                    }, .{ .payload = @backingInt(vs.elem), .clobbers_fp = xtarget.fp.xmm15.mask() });
                }
            },
            .vmovemask => {
                const src_ty = self.func.instConst(inst.data.un.a).ty;
                if (src_ty == .v512) return error.Unsupported;
                if (src_ty == .v256 and !self.opts.has_avx2) return error.Unsupported;
                const dst = self.vregOf(iid);
                const src_v = self.vregOf(inst.data.un.a);
                _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.vmovemask), &.{
                    .{ .vreg = dst, .kind = .def },
                    .{ .vreg = src_v, .kind = .use },
                }, .{});
            },
            .vshufb => {
                if (inst.ty == .v512) {
                    if (!self.opts.has_avx512bw) return error.Unsupported;
                } else if (inst.ty == .v256) {
                    if (!self.opts.has_avx2) return error.Unsupported;
                } else {
                    if (!self.opts.has_ssse3 and !self.opts.has_avx) return error.Unsupported;
                }
                const use_vex = inst.ty != .v128 or self.opts.has_avx;
                const dst = self.vregOf(iid);
                const a_v = self.vregOf(inst.data.bin.a);
                const b_v = self.vregOf(inst.data.bin.b);
                const def_c: mach.RegConstraint = if (use_vex) .any else .{ .tied = 1 };
                _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.vshufb), &.{
                    .{ .vreg = dst, .kind = .def, .constraint = def_c },
                    .{ .vreg = a_v, .kind = .use },
                    .{ .vreg = b_v, .kind = .use },
                }, .{});
            },
            .vshift_imm => {
                // `.v256` requires AVX2; `.v512` requires AVX-512F (+ BW for `i16`).
                // SSE2/AVX2/AVX-512F lack byte shifts; signed `.i64` arithmetic right shift (`vpsraq`)
                // requires AVX-512F (+ VL for `v128`/`v256`).
                const vs = inst.data.vshift_imm;
                if (inst.ty == .v256 and !self.opts.has_avx2) return error.Unsupported;
                if (vs.elem == .i8) return error.Unsupported;
                if (inst.ty == .v512 and (!self.opts.has_avx512f or (vs.elem == .i16 and !self.opts.has_avx512bw))) return error.Unsupported;
                if (vs.op == .shr_s and vs.elem == .i64) {
                    if (!(self.opts.has_avx512f and (inst.ty == .v512 or self.opts.has_avx512vl))) return error.Unsupported;
                }
                const use_vex = inst.ty != .v128 or self.opts.has_avx;
                const dst = self.vregOf(iid);
                const a_v = self.vregOf(vs.a);
                const def_c: mach.RegConstraint = if (use_vex) .any else .{ .tied = 1 };
                const payload: u32 = (@as(u32, @backingInt(vs.op)) << 16) | (@as(u32, @backingInt(vs.elem)) << 8) | vs.amt;
                _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.vshift_imm), &.{
                    .{ .vreg = dst, .kind = .def, .constraint = def_c },
                    .{ .vreg = a_v, .kind = .use },
                }, .{ .payload = payload });
            },
            .vshift => {
                const vs = inst.data.vshift;
                if (vs.elem == .i8) return error.Unsupported;
                const has_evex = self.opts.has_avx512f and (inst.ty == .v512 or self.opts.has_avx512vl);
                if (vs.per_lane) {
                    // Per-lane variable shifts: AVX2 for d/q(shl/srl) + d(sra); AVX-512F+VL adds `vpsravq` + ZMM; AVX-512BW+VL adds `vpsllvw/srlvw/sravw`.
                    if (inst.ty == .v512 and !self.opts.has_avx512f) return error.Unsupported;
                    if (vs.elem == .i16) {
                        if (!(has_evex and self.opts.has_avx512bw)) return error.Unsupported;
                    } else if (vs.elem == .i64 and vs.op == .shr_s) {
                        if (!has_evex) return error.Unsupported;
                    } else if (vs.elem == .i32 or vs.elem == .i64) {
                        if (inst.ty != .v512 and !self.opts.has_avx2) return error.Unsupported;
                    } else {
                        return error.Unsupported;
                    }
                    const dst = self.vregOf(iid);
                    const a_v = self.vregOf(vs.a);
                    const cnt_v = self.vregOf(vs.cnt);
                    const payload: u32 = (@as(u32, @backingInt(vs.op)) << 8) | @backingInt(vs.elem);
                    _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.vshift_var), &.{
                        .{ .vreg = dst, .kind = .def },
                        .{ .vreg = a_v, .kind = .use },
                        .{ .vreg = cnt_v, .kind = .use },
                    }, .{ .payload = payload });
                } else {
                    if (inst.ty == .v256 and !self.opts.has_avx2) return error.Unsupported;
                    if (inst.ty == .v512 and (!self.opts.has_avx512f or (vs.elem == .i16 and !self.opts.has_avx512bw))) return error.Unsupported;
                    if (vs.op == .shr_s and vs.elem == .i64 and !has_evex) return error.Unsupported;
                    const use_vex = inst.ty != .v128 or self.opts.has_avx;
                    const dst = self.vregOf(iid);
                    const a_v = self.vregOf(vs.a);
                    const cnt_v = self.vregOf(vs.cnt);
                    const def_c: mach.RegConstraint = if (use_vex) .any else .{ .tied = 1 };
                    const payload: u32 = (@as(u32, @backingInt(vs.op)) << 8) | @backingInt(vs.elem);
                    _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.vshift), &.{
                        .{ .vreg = dst, .kind = .def, .constraint = def_c },
                        .{ .vreg = a_v, .kind = .use },
                        .{ .vreg = cnt_v, .kind = .use },
                    }, .{ .payload = payload });
                }
            },
            .vun => {
                const vu = inst.data.vun;
                const has_evex = self.opts.has_avx512f and (inst.ty == .v512 or self.opts.has_avx512vl);
                if (inst.ty == .v256 and !self.opts.has_avx2) return error.Unsupported;
                if (inst.ty == .v512 and !self.opts.has_avx512f) return error.Unsupported;
                switch (vu.op) {
                    .abs => {
                        if (vu.elem == .i64) {
                            if (!has_evex) return error.Unsupported;
                        } else if (inst.ty == .v512 and (vu.elem == .i8 or vu.elem == .i16)) {
                            if (!self.opts.has_avx512bw) return error.Unsupported;
                        } else if (inst.ty == .v128 and !self.opts.has_ssse3 and !self.opts.has_avx) {
                            return error.Unsupported;
                        }
                    },
                    .ffloor, .fceil, .ftrunc, .fround_even => if (inst.ty == .v128 and !self.opts.has_sse4_1 and !self.opts.has_avx) return error.Unsupported,
                    .fsqrt, .i32_to_f32, .f32_to_i32 => {},
                    .popcnt => {
                        if (vu.elem == .i32 or vu.elem == .i64) {
                            if (!(has_evex and self.opts.has_avx512vpopcntdq)) return error.Unsupported;
                        } else {
                            if (!(has_evex and self.opts.has_avx512bitalg)) return error.Unsupported;
                        }
                    },
                    .i64_to_f64, .u64_to_f64, .f64_to_i64, .f64_to_u64 => {
                        if (!(has_evex and self.opts.has_avx512dq)) return error.Unsupported;
                    },
                }
                const dst = self.vregOf(iid);
                const a_v = self.vregOf(vu.a);
                const payload: u32 = (@as(u32, @backingInt(vu.op)) << 8) | @backingInt(vu.elem);
                _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.vun), &.{
                    .{ .vreg = dst, .kind = .def },
                    .{ .vreg = a_v, .kind = .use },
                }, .{ .payload = payload });
            },
            .valignr => {
                const va = inst.data.valignr;
                if (inst.ty == .v512) {
                    if (!self.opts.has_avx512bw) return error.Unsupported;
                } else if (inst.ty == .v256) {
                    if (!self.opts.has_avx2) return error.Unsupported;
                } else {
                    if (!self.opts.has_ssse3 and !self.opts.has_avx) return error.Unsupported;
                }
                const use_vex = inst.ty != .v128 or self.opts.has_avx;
                const def_c: mach.RegConstraint = if (use_vex) .any else .{ .tied = 1 };
                _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.valignr), &.{
                    .{ .vreg = self.vregOf(iid), .kind = .def, .constraint = def_c },
                    .{ .vreg = self.vregOf(va.a), .kind = .use },
                    .{ .vreg = self.vregOf(va.b), .kind = .use },
                }, .{ .payload = va.imm });
            },
            .x86_crc32 => {
                if (!self.opts.has_crc32) return error.Unsupported;
                const dst = self.vregOf(iid);
                const acc_v = self.vregOf(inst.data.bin.a);
                const fused_ld_id = self.crc32_fused_mem[iid.index()];
                if (fused_ld_id != .none) {
                    const ld = self.func.instConst(fused_ld_id);
                    const src_bs = scalarByteSize(ld.ty) orelse return error.Unsupported;
                    switch (matchMemAddr(self.func, ld.data.load.ptr, ld.data.load.off, self.use_counts)) {
                        .stack => |st| {
                            const payload = try self.addMemOp(.{ .slot = st.slot, .disp = st.disp, .byte_size = src_bs });
                            _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.crc32_mem), &.{
                                .{ .vreg = dst, .kind = .def, .constraint = .{ .tied = 1 } },
                                .{ .vreg = acc_v, .kind = .use },
                            }, .{ .payload = payload });
                        },
                        .stack_sib => |s| {
                            const payload = try self.addMemOp(.{ .slot = s.slot, .disp = s.disp, .byte_size = src_bs, .scale = s.scale });
                            _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.crc32_sib), &.{
                                .{ .vreg = dst, .kind = .def, .constraint = .{ .tied = 1 } },
                                .{ .vreg = acc_v, .kind = .use },
                                .{ .vreg = self.vregOf(s.index), .kind = .use },
                            }, .{ .payload = payload });
                        },
                        .sib => |s| {
                            const payload = try self.addMemOp(.{ .disp = s.disp, .byte_size = src_bs, .scale = s.scale });
                            _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.crc32_sib), &.{
                                .{ .vreg = dst, .kind = .def, .constraint = .{ .tied = 1 } },
                                .{ .vreg = acc_v, .kind = .use },
                                .{ .vreg = self.vregOf(s.base), .kind = .use },
                                .{ .vreg = self.vregOf(s.index), .kind = .use },
                            }, .{ .payload = payload });
                        },
                        .reg_disp => |rd| {
                            const payload = try self.addMemOp(.{ .disp = rd.disp, .byte_size = src_bs });
                            _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.crc32_mem), &.{
                                .{ .vreg = dst, .kind = .def, .constraint = .{ .tied = 1 } },
                                .{ .vreg = acc_v, .kind = .use },
                                .{ .vreg = self.vregOf(rd.base), .kind = .use },
                            }, .{ .payload = payload });
                        },
                        .reg => |r| {
                            const payload = try self.addMemOp(.{ .disp = ld.data.load.off, .byte_size = src_bs });
                            _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.crc32_mem), &.{
                                .{ .vreg = dst, .kind = .def, .constraint = .{ .tied = 1 } },
                                .{ .vreg = acc_v, .kind = .use },
                                .{ .vreg = self.vregOf(r), .kind = .use },
                            }, .{ .payload = payload });
                        },
                    }
                    return;
                }
                const src_bs = scalarByteSize(self.func.instConst(inst.data.bin.b).ty) orelse return error.Unsupported;
                _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.crc32), &.{
                    .{ .vreg = dst, .kind = .def, .constraint = .{ .tied = 1 } },
                    .{ .vreg = acc_v, .kind = .use },
                    .{ .vreg = self.vregOf(inst.data.bin.b), .kind = .use },
                }, .{ .payload = src_bs });
            },
            .x86_pclmulqdq => {
                if (inst.ty != .v128 or !self.opts.has_pclmul) return error.Unsupported;
                const pc = inst.data.valignr;
                const def_c: mach.RegConstraint = if (self.opts.has_avx) .any else .{ .tied = 1 };
                _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.pclmulqdq), &.{
                    .{ .vreg = self.vregOf(iid), .kind = .def, .constraint = def_c },
                    .{ .vreg = self.vregOf(pc.a), .kind = .use },
                    .{ .vreg = self.vregOf(pc.b), .kind = .use },
                }, .{ .payload = pc.imm });
            },
            .x86_aes => {
                if (inst.ty != .v128 and inst.ty != .v256) return error.Unsupported;
                const ae = inst.data.x86_aes;
                if (inst.ty == .v256) {
                    if (!self.opts.has_vaes) return error.Unsupported;
                    if (ae.op == .imc or ae.op == .keygenassist) return error.Unsupported;
                } else {
                    if (!self.opts.has_aes) return error.Unsupported;
                }
                const use_vex = inst.ty == .v256 or self.opts.has_avx;
                const payload: u32 = (@as(u32, ae.imm) << 8) | @backingInt(ae.op);
                switch (ae.op) {
                    .enc, .enclast, .dec, .declast => {
                        const def_c: mach.RegConstraint = if (use_vex) .any else .{ .tied = 1 };
                        _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.aes), &.{
                            .{ .vreg = self.vregOf(iid), .kind = .def, .constraint = def_c },
                            .{ .vreg = self.vregOf(ae.a), .kind = .use },
                            .{ .vreg = self.vregOf(ae.b), .kind = .use },
                        }, .{ .payload = payload });
                    },
                    .imc, .keygenassist => {
                        _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.aes), &.{
                            .{ .vreg = self.vregOf(iid), .kind = .def },
                            .{ .vreg = self.vregOf(ae.a), .kind = .use },
                        }, .{ .payload = payload });
                    },
                }
            },
            .x86_sha256 => {
                if (inst.ty != .v128 or !self.opts.has_sha) return error.Unsupported;
                const sh = inst.data.x86_sha256;
                switch (sh.op) {
                    .msg1, .msg2 => {
                        _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.sha256), &.{
                            .{ .vreg = self.vregOf(iid), .kind = .def, .constraint = .{ .tied = 1 } },
                            .{ .vreg = self.vregOf(sh.a), .kind = .use },
                            .{ .vreg = self.vregOf(sh.b), .kind = .use },
                        }, .{ .payload = @backingInt(sh.op) });
                    },
                    .rnds2 => {
                        _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.sha256), &.{
                            .{ .vreg = self.vregOf(iid), .kind = .def, .constraint = .{ .tied = 1 } },
                            .{ .vreg = self.vregOf(sh.a), .kind = .use },
                            .{ .vreg = self.vregOf(sh.b), .kind = .use },
                            .{ .vreg = self.vregOf(sh.c), .kind = .use, .constraint = .{ .fixed = xtarget.fp.xmm0 } },
                        }, .{ .payload = @backingInt(sh.op) });
                    },
                }
            },
            .prefetch => {
                const pf = inst.data.prefetch;
                if (pf.cache != 0) return;
                if (!self.opts.has_sse2 and !(pf.rw == 1 and self.opts.has_prfchw)) return;
                switch (matchMemAddr(self.func, pf.ptr, 0, self.use_counts)) {
                    .stack => |st| {
                        const payload = try self.addPrefetchOp(.{
                            .mem = .{ .slot = st.slot, .disp = st.disp, .byte_size = 1 },
                            .rw = pf.rw,
                            .locality = pf.locality,
                        });
                        _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.prefetch_mem), &.{}, .{ .payload = payload });
                    },
                    .stack_sib => |s| {
                        const payload = try self.addPrefetchOp(.{
                            .mem = .{ .slot = s.slot, .disp = s.disp, .byte_size = 1, .scale = s.scale },
                            .rw = pf.rw,
                            .locality = pf.locality,
                        });
                        _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.prefetch_sib), &.{
                            .{ .vreg = self.vregOf(s.index), .kind = .use },
                        }, .{ .payload = payload });
                    },
                    .sib => |s| {
                        const payload = try self.addPrefetchOp(.{
                            .mem = .{ .disp = s.disp, .byte_size = 1, .scale = s.scale },
                            .rw = pf.rw,
                            .locality = pf.locality,
                        });
                        _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.prefetch_sib), &.{
                            .{ .vreg = self.vregOf(s.base), .kind = .use },
                            .{ .vreg = self.vregOf(s.index), .kind = .use },
                        }, .{ .payload = payload });
                    },
                    .reg_disp => |rd| {
                        const payload = try self.addPrefetchOp(.{
                            .mem = .{ .disp = rd.disp, .byte_size = 1 },
                            .rw = pf.rw,
                            .locality = pf.locality,
                        });
                        _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.prefetch_mem), &.{
                            .{ .vreg = self.vregOf(rd.base), .kind = .use },
                        }, .{ .payload = payload });
                    },
                    .reg => |r| {
                        const payload = try self.addPrefetchOp(.{
                            .mem = .{ .disp = 0, .byte_size = 1 },
                            .rw = pf.rw,
                            .locality = pf.locality,
                        });
                        _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.prefetch_mem), &.{
                            .{ .vreg = self.vregOf(r), .kind = .use },
                        }, .{ .payload = payload });
                    },
                }
            },
            .vstore_trunc => {
                // Contiguous narrowing vector store (`i32->{i8,i16}`, `i16->i8`, `i64->i32`):
                // `.v256` requires AVX2; `.v128` lowers on baseline SSE2 (via `packssdw`/`packuswb`/`pshufd`)
                // as well as AVX without requiring SSE4.1.
                // `emit_mir` packs into dedicated scratch `xmm15`/`ymm15` to keep `val` live; declaring
                // `.clobbers_fp = xmm15` ensures Win64 shrink-wrapping keeps it in post-prologue `C`
                // after callee-saved `xmm15` is saved, never in frameless `F`.
                const vt = inst.data.vstore_trunc;
                const val_ty = self.func.instConst(vt.val).ty;
                if (val_ty == .v256 and !self.opts.has_avx2) return error.Unsupported;
                if (val_ty == .v512 and !self.opts.has_avx512f) return error.Unsupported;
                if (val_ty == .v512 and vt.src_elem == .i16 and vt.dst_elem == .i8 and !self.opts.has_avx512bw) return error.Unsupported;
                const val_v = self.vregOf(vt.val);
                const vec_bytes: u8 = scalarByteSize(val_ty).?;
                const mem_bytes: u8 = @intCast((@as(u32, vec_bytes) / vt.src_elem.byteSize()) * vt.dst_elem.byteSize());
                // AVX-512 native `vpmovdb`/`vpmovdw`/`vpmovwb`/`vpmovqd` narrows & stores in 1
                // instruction with zero scratch `xmm15` clobber and zero shuffle mask constant!
                const use_evex_trunc = self.opts.has_avx512f and
                    (val_ty == .v512 or self.opts.has_avx512vl) and
                    (!(vt.src_elem == .i16 and vt.dst_elem == .i8) or self.opts.has_avx512bw);
                const clobbers_fp: u64 = if (use_evex_trunc) 0 else xtarget.fp.xmm15.mask();
                const shuf_kind: ?ShufMaskKind = if (!use_evex_trunc and self.cfg.loop_depth[cur_bid.index()] > 0 and
                    ((val_ty == .v256 and self.opts.has_avx2) or
                        (val_ty == .v128 and (self.opts.has_ssse3 or self.opts.has_avx))))
                blk_sk: {
                    if (vt.src_elem == .i32 and vt.dst_elem == .i8) break :blk_sk .trunc_i32_i8;
                    if (vt.src_elem == .i16 and vt.dst_elem == .i8) break :blk_sk .trunc_i16_i8;
                    if (vt.src_elem == .i32 and vt.dst_elem == .i16) break :blk_sk .trunc_i32_i16;
                    break :blk_sk null;
                } else null;
                const mask_v: ?VReg = if (shuf_kind) |sk| try self.emitShufMaskConst(mb, vec_bytes, sk) else null;
                const has_mask = mask_v != null;
                switch (matchMemAddr(self.func, vt.ptr, vt.off, self.use_counts)) {
                    .stack_sib => |s| {
                        const payload = try self.addVecStoreTruncOp(.{
                            .src_elem = vt.src_elem,
                            .dst_elem = vt.dst_elem,
                            .mem = .{ .slot = s.slot, .disp = s.disp, .byte_size = mem_bytes, .scale = s.scale, .is_fp = true },
                            .has_mask = has_mask,
                        });
                        if (mask_v) |mv| {
                            _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.vstore_trunc_sib), &.{
                                .{ .vreg = val_v, .kind = .use },
                                .{ .vreg = self.vregOf(s.index), .kind = .use },
                                .{ .vreg = mv, .kind = .use },
                            }, .{ .payload = payload, .clobbers_fp = clobbers_fp });
                        } else {
                            _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.vstore_trunc_sib), &.{
                                .{ .vreg = val_v, .kind = .use },
                                .{ .vreg = self.vregOf(s.index), .kind = .use },
                            }, .{ .payload = payload, .clobbers_fp = clobbers_fp });
                        }
                    },
                    .sib => |s| {
                        const payload = try self.addVecStoreTruncOp(.{
                            .src_elem = vt.src_elem,
                            .dst_elem = vt.dst_elem,
                            .mem = .{ .disp = s.disp, .byte_size = mem_bytes, .scale = s.scale, .is_fp = true },
                            .has_mask = has_mask,
                        });
                        if (mask_v) |mv| {
                            _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.vstore_trunc_sib), &.{
                                .{ .vreg = val_v, .kind = .use },
                                .{ .vreg = self.vregOf(s.base), .kind = .use },
                                .{ .vreg = self.vregOf(s.index), .kind = .use },
                                .{ .vreg = mv, .kind = .use },
                            }, .{ .payload = payload, .clobbers_fp = clobbers_fp });
                        } else {
                            _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.vstore_trunc_sib), &.{
                                .{ .vreg = val_v, .kind = .use },
                                .{ .vreg = self.vregOf(s.base), .kind = .use },
                                .{ .vreg = self.vregOf(s.index), .kind = .use },
                            }, .{ .payload = payload, .clobbers_fp = clobbers_fp });
                        }
                    },
                    .stack => |st| {
                        const payload = try self.addVecStoreTruncOp(.{
                            .src_elem = vt.src_elem,
                            .dst_elem = vt.dst_elem,
                            .mem = .{ .slot = st.slot, .disp = st.disp, .byte_size = mem_bytes, .is_fp = true },
                            .has_mask = has_mask,
                        });
                        if (mask_v) |mv| {
                            _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.vstore_trunc_mem), &.{
                                .{ .vreg = val_v, .kind = .use },
                                .{ .vreg = mv, .kind = .use },
                            }, .{ .payload = payload, .clobbers_fp = clobbers_fp });
                        } else {
                            _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.vstore_trunc_mem), &.{
                                .{ .vreg = val_v, .kind = .use },
                            }, .{ .payload = payload, .clobbers_fp = clobbers_fp });
                        }
                    },
                    .reg_disp => |rd| {
                        const payload = try self.addVecStoreTruncOp(.{
                            .src_elem = vt.src_elem,
                            .dst_elem = vt.dst_elem,
                            .mem = .{ .disp = rd.disp, .byte_size = mem_bytes, .is_fp = true },
                            .has_mask = has_mask,
                        });
                        if (mask_v) |mv| {
                            _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.vstore_trunc_mem), &.{
                                .{ .vreg = val_v, .kind = .use },
                                .{ .vreg = self.vregOf(rd.base), .kind = .use },
                                .{ .vreg = mv, .kind = .use },
                            }, .{ .payload = payload, .clobbers_fp = clobbers_fp });
                        } else {
                            _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.vstore_trunc_mem), &.{
                                .{ .vreg = val_v, .kind = .use },
                                .{ .vreg = self.vregOf(rd.base), .kind = .use },
                            }, .{ .payload = payload, .clobbers_fp = clobbers_fp });
                        }
                    },
                    .reg => |r| {
                        const payload = try self.addVecStoreTruncOp(.{
                            .src_elem = vt.src_elem,
                            .dst_elem = vt.dst_elem,
                            .mem = .{ .disp = vt.off, .byte_size = mem_bytes, .is_fp = true },
                            .has_mask = has_mask,
                        });
                        if (mask_v) |mv| {
                            _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.vstore_trunc_mem), &.{
                                .{ .vreg = val_v, .kind = .use },
                                .{ .vreg = self.vregOf(r), .kind = .use },
                                .{ .vreg = mv, .kind = .use },
                            }, .{ .payload = payload, .clobbers_fp = clobbers_fp });
                        } else {
                            _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.vstore_trunc_mem), &.{
                                .{ .vreg = val_v, .kind = .use },
                                .{ .vreg = self.vregOf(r), .kind = .use },
                            }, .{ .payload = payload, .clobbers_fp = clobbers_fp });
                        }
                    },
                }
            },
            .vrev => {
                const vr = inst.data.vrev;
                if (inst.ty == .v512) return error.Unsupported;
                if (inst.ty == .v256 and !self.opts.has_avx2) return error.Unsupported;
                const use_vex = inst.ty == .v256 or self.opts.has_avx;
                const dst = self.vregOf(iid);
                const a_v = self.vregOf(vr.a);
                const def_c: mach.RegConstraint = if (use_vex) .any else .{ .tied = 1 };
                const vec_bytes: u8 = if (inst.ty == .v256) 32 else 16;
                const can_pshufb = self.cfg.loop_depth[cur_bid.index()] > 0 and
                    ((inst.ty == .v256 and self.opts.has_avx2) or
                        (inst.ty == .v128 and (self.opts.has_avx or (self.opts.has_ssse3 and self.opts.has_sse4_1))));
                const shuf_kind: ?ShufMaskKind = if (can_pshufb) switch (vr.elem) {
                    .i8 => .rev16_bytes,
                    .i16 => .rev8_words,
                    else => null,
                } else null;
                if (shuf_kind) |sk| {
                    const mask_v = try self.emitShufMaskConst(mb, vec_bytes, sk);
                    _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.vrev), &.{
                        .{ .vreg = dst, .kind = .def, .constraint = def_c },
                        .{ .vreg = a_v, .kind = .use },
                        .{ .vreg = mask_v, .kind = .use },
                    }, .{ .payload = @backingInt(vr.elem), .clobbers_fp = 0 });
                } else {
                    const clobbers_fp: u64 = if (vr.elem == .i8) xtarget.fp.xmm15.mask() else 0;
                    _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.vrev), &.{
                        .{ .vreg = dst, .kind = .def, .constraint = def_c },
                        .{ .vreg = a_v, .kind = .use },
                    }, .{ .payload = @backingInt(vr.elem), .clobbers_fp = clobbers_fp });
                }
            },
            .vinterleave_lo, .vinterleave_hi => {
                // Full-width lane interleaving (lower or upper half):
                // - `.v256` requires AVX2 and uses scratch `ymm15` to cross the 128-bit lane
                //   boundary (`vpunpckl* ymm15, a, b` + `vpunpckh* dst, a, b` + `vperm2{i,f}128`),
                //   so it declares `.clobbers_fp = xmm15` for Win64 shrink-wrapping safety.
                // - `.v128` lowers directly via single `[v]punpck{l,h}*` / `[v]unpck{l,h}{ps,pd}`
                //   with zero scratch (`clobbers_fp = 0`), tying `dst` to `a` on 2-op SSE2.
                const vi = inst.data.vinterleave;
                if (inst.ty == .v512) return error.Unsupported;
                if (inst.ty == .v256 and !self.opts.has_avx2) return error.Unsupported;
                const use_vex = inst.ty == .v256 or self.opts.has_avx;
                const dst = self.vregOf(iid);
                const a_v = self.vregOf(vi.a);
                const b_v = self.vregOf(vi.b);
                const def_c: mach.RegConstraint = if (use_vex) .any else .{ .tied = 1 };
                const clobbers_fp: u64 = if (inst.ty == .v256) xtarget.fp.xmm15.mask() else 0;
                const xop: X86Op = if (inst.op == .vinterleave_lo) .vinterleave_lo else .vinterleave_hi;
                _ = try vf.appendInst(self.gpa, mb, @backingInt(xop), &.{
                    .{ .vreg = dst, .kind = .def, .constraint = def_c },
                    .{ .vreg = a_v, .kind = .use },
                    .{ .vreg = b_v, .kind = .use },
                }, .{ .payload = @backingInt(vi.elem), .clobbers_fp = clobbers_fp });
            },
            .undef => {
                const dst = self.vregOf(iid);
                if (inst.ty.isVector()) {
                    _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.vzero), &.{
                        .{ .vreg = dst, .kind = .def },
                    }, .{ .flags = .{ .is_remat = true } });
                } else {
                    const payload = try self.addImm64(0);
                    const op: X86Op = if (inst.ty.isFloat()) .fconst_bits else .mov_imm;
                    _ = try vf.appendInst(self.gpa, mb, @backingInt(op), &.{
                        .{ .vreg = dst, .kind = .def },
                    }, .{ .flags = .{ .is_remat = true }, .payload = payload });
                }
            },
            .stack_addr => {
                if (inst.data.slot_off.off > std.math.maxInt(i32)) return error.Unsupported;
                const slot_al = @max(self.func.slots.items[inst.data.slot_off.slot.index()].alignment, 1);
                if (slot_al > 64 or !std.math.isPowerOfTwo(slot_al)) return error.Unsupported;
                const dst = self.vregOf(iid);
                const payload = try self.addMemOp(.{
                    .slot = inst.data.slot_off.slot,
                    .disp = @intCast(inst.data.slot_off.off),
                    .byte_size = 8,
                    .is_fp = false,
                });
                _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.stack_addr), &.{
                    .{ .vreg = dst, .kind = .def },
                }, .{
                    .flags = .{ .is_remat = true },
                    .payload = payload,
                });
            },
            .sym_addr => {
                const dst = self.vregOf(iid);
                switch (inst.data.sym.kind) {
                    .nav => {
                        const idx: u32 = @intCast(self.out.sym_navs.items.len);
                        try self.out.sym_navs.append(self.gpa, inst.data.sym.id);
                        _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.sym_addr), &.{
                            .{ .vreg = dst, .kind = .def },
                        }, .{
                            .flags = .{ .is_remat = true, .is_hoistable = true },
                            .payload = idx,
                        });
                    },
                    .uav => {
                        _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.sym_uav), &.{
                            .{ .vreg = dst, .kind = .def },
                        }, .{
                            .flags = .{ .is_remat = true, .is_hoistable = true },
                            .payload = inst.data.sym.id,
                        });
                    },
                    else => return error.Unsupported,
                }
            },
            .arg_addr => {
                if (@as(i64, inst.data.param_index) > max_arg_addr_off) return error.Unsupported;
                self.out.has_arg_addr = true;
                const dst = self.vregOf(iid);
                _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.arg_addr), &.{
                    .{ .vreg = dst, .kind = .def },
                }, .{
                    .flags = .{ .is_remat = true },
                    .payload = inst.data.param_index,
                });
            },
            .call_arg_addr => {
                if (inst.data.param_index > std.math.maxInt(i32)) return error.Unsupported;
                const dst = self.vregOf(iid);
                _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.call_arg_addr), &.{
                    .{ .vreg = dst, .kind = .def },
                }, .{ .payload = inst.data.param_index });
            },
            .load => {
                const dst = self.vregOf(iid);
                try self.lowerLoadInto(mb, dst, inst);
            },
            .store => {
                const val_ty = self.func.instConst(inst.data.store.val).ty;
                if (inst.data.store.flags.is_atomic and (val_ty.isFloat() or val_ty.isVector() or val_ty == .i1)) {
                    return error.Unsupported;
                }
                const rmw = self.rmw_store_match[iid.index()];
                if (rmw.alu != .none) {
                    const alu_inst = self.func.instConst(rmw.alu);
                    const bs = scalarByteSize(val_ty) orelse return error.Unsupported;
                    const kind: GpAluMemKind = switch (alu_inst.op) {
                        .add => .add,
                        .sub => .sub,
                        .bit_and => .bit_and,
                        .bit_or => .bit_or,
                        .bit_xor => .bit_xor,
                        else => unreachable,
                    };
                    const imm_opt = self.constI32(rmw.rhs, bs);
                    const is_imm = imm_opt != null;
                    const imm32: i32 = imm_opt orelse 0;
                    switch (matchMemAddr(self.func, inst.data.store.ptr, inst.data.store.off, self.use_counts)) {
                        .stack => |st| {
                            const payload = try self.addGpRmwMemOp(.{
                                .kind = kind,
                                .mem = .{ .slot = st.slot, .disp = st.disp, .byte_size = bs },
                                .is_imm = is_imm,
                                .imm32 = imm32,
                            });
                            if (is_imm) {
                                _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.gp_rmw_mem), &.{}, .{ .payload = payload });
                            } else {
                                _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.gp_rmw_mem), &.{
                                    .{ .vreg = self.vregOf(rmw.rhs), .kind = .use },
                                }, .{ .payload = payload });
                            }
                        },
                        .stack_sib => |s| {
                            const payload = try self.addGpRmwMemOp(.{
                                .kind = kind,
                                .mem = .{ .slot = s.slot, .disp = s.disp, .byte_size = bs, .scale = s.scale },
                                .is_imm = is_imm,
                                .imm32 = imm32,
                            });
                            if (is_imm) {
                                _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.gp_rmw_sib), &.{
                                    .{ .vreg = self.vregOf(s.index), .kind = .use },
                                }, .{ .payload = payload });
                            } else {
                                _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.gp_rmw_sib), &.{
                                    .{ .vreg = self.vregOf(s.index), .kind = .use },
                                    .{ .vreg = self.vregOf(rmw.rhs), .kind = .use },
                                }, .{ .payload = payload });
                            }
                        },
                        .sib => |s| {
                            const payload = try self.addGpRmwMemOp(.{
                                .kind = kind,
                                .mem = .{ .disp = s.disp, .byte_size = bs, .scale = s.scale },
                                .is_imm = is_imm,
                                .imm32 = imm32,
                            });
                            if (is_imm) {
                                _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.gp_rmw_sib), &.{
                                    .{ .vreg = self.vregOf(s.base), .kind = .use },
                                    .{ .vreg = self.vregOf(s.index), .kind = .use },
                                }, .{ .payload = payload });
                            } else {
                                _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.gp_rmw_sib), &.{
                                    .{ .vreg = self.vregOf(s.base), .kind = .use },
                                    .{ .vreg = self.vregOf(s.index), .kind = .use },
                                    .{ .vreg = self.vregOf(rmw.rhs), .kind = .use },
                                }, .{ .payload = payload });
                            }
                        },
                        .reg_disp => |rd| {
                            const payload = try self.addGpRmwMemOp(.{
                                .kind = kind,
                                .mem = .{ .disp = rd.disp, .byte_size = bs },
                                .is_imm = is_imm,
                                .imm32 = imm32,
                            });
                            if (is_imm) {
                                _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.gp_rmw_mem), &.{
                                    .{ .vreg = self.vregOf(rd.base), .kind = .use },
                                }, .{ .payload = payload });
                            } else {
                                _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.gp_rmw_mem), &.{
                                    .{ .vreg = self.vregOf(rd.base), .kind = .use },
                                    .{ .vreg = self.vregOf(rmw.rhs), .kind = .use },
                                }, .{ .payload = payload });
                            }
                        },
                        .reg => |r| {
                            const payload = try self.addGpRmwMemOp(.{
                                .kind = kind,
                                .mem = .{ .disp = inst.data.store.off, .byte_size = bs },
                                .is_imm = is_imm,
                                .imm32 = imm32,
                            });
                            if (is_imm) {
                                _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.gp_rmw_mem), &.{
                                    .{ .vreg = self.vregOf(r), .kind = .use },
                                }, .{ .payload = payload });
                            } else {
                                _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.gp_rmw_mem), &.{
                                    .{ .vreg = self.vregOf(r), .kind = .use },
                                    .{ .vreg = self.vregOf(rmw.rhs), .kind = .use },
                                }, .{ .payload = payload });
                            }
                        },
                    }
                    return;
                }
                const bs = scalarByteSize(val_ty) orelse return error.Unsupported;
                const is_fp = val_ty.isFloat() or val_ty.isVector();
                const movbe_bs = self.movbe_store_bswap[iid.index()];
                if (movbe_bs != .none) {
                    const val_v = self.vregOf(self.func.instConst(movbe_bs).data.un.a);
                    switch (matchMemAddr(self.func, inst.data.store.ptr, inst.data.store.off, self.use_counts)) {
                        .stack => |st| {
                            const payload = try self.addMemOp(.{ .slot = st.slot, .disp = st.disp, .byte_size = bs });
                            _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.movbe_store), &.{
                                .{ .vreg = val_v, .kind = .use },
                            }, .{ .payload = payload });
                        },
                        .stack_sib => |s| {
                            const payload = try self.addMemOp(.{ .slot = s.slot, .disp = s.disp, .byte_size = bs, .scale = s.scale });
                            _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.movbe_store), &.{
                                .{ .vreg = self.vregOf(s.index), .kind = .use },
                                .{ .vreg = val_v, .kind = .use },
                            }, .{ .payload = payload });
                        },
                        .sib => |s| {
                            const payload = try self.addMemOp(.{ .disp = s.disp, .byte_size = bs, .scale = s.scale });
                            _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.movbe_store), &.{
                                .{ .vreg = self.vregOf(s.base), .kind = .use },
                                .{ .vreg = self.vregOf(s.index), .kind = .use },
                                .{ .vreg = val_v, .kind = .use },
                            }, .{ .payload = payload });
                        },
                        .reg_disp => |rd| {
                            const payload = try self.addMemOp(.{ .disp = rd.disp, .byte_size = bs });
                            _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.movbe_store), &.{
                                .{ .vreg = self.vregOf(rd.base), .kind = .use },
                                .{ .vreg = val_v, .kind = .use },
                            }, .{ .payload = payload });
                        },
                        .reg => |r| {
                            const payload = try self.addMemOp(.{ .disp = inst.data.store.off, .byte_size = bs });
                            _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.movbe_store), &.{
                                .{ .vreg = self.vregOf(r), .kind = .use },
                                .{ .vreg = val_v, .kind = .use },
                            }, .{ .payload = payload });
                        },
                    }
                    return;
                }
                const is_seq_cst_store = inst.data.store.flags.is_atomic and inst.data.store.flags.ordering == .seq_cst;
                if (is_seq_cst_store and (is_fp or (bs != 1 and bs != 2 and bs != 4 and bs != 8))) {
                    return error.Unsupported;
                }
                if (!is_fp and !is_seq_cst_store) {
                    if (storeImm32(self.func, inst.data.store.val)) |imm32| {
                        if (matchDirectSymStore(self.func, inst.data.store.ptr, inst.data.store.off, bs, self.opts.allowDirectSymPc32())) |ds| {
                            const payload = try self.addStoreImmOp(.{
                                .mem = .{
                                    .disp = ds.disp,
                                    .byte_size = bs,
                                    .nav_id = ds.sym_id,
                                },
                                .imm32 = imm32,
                            });
                            _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.store_imm_rip), &.{}, .{ .payload = payload });
                            return;
                        }
                        switch (matchMemAddr(self.func, inst.data.store.ptr, inst.data.store.off, self.use_counts)) {
                            .stack => |st| {
                                const payload = try self.addStoreImmOp(.{
                                    .mem = .{ .slot = st.slot, .disp = st.disp, .byte_size = bs },
                                    .imm32 = imm32,
                                });
                                _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.store_slot_imm), &.{}, .{ .payload = payload });
                            },
                            .stack_sib => |s| {
                                const payload = try self.addStoreImmOp(.{
                                    .mem = .{ .slot = s.slot, .disp = s.disp, .byte_size = bs, .scale = s.scale },
                                    .imm32 = imm32,
                                });
                                _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.store_sib_imm), &.{
                                    .{ .vreg = self.vregOf(s.index), .kind = .use },
                                }, .{ .payload = payload });
                            },
                            .sib => |s| {
                                const payload = try self.addStoreImmOp(.{
                                    .mem = .{ .disp = s.disp, .byte_size = bs, .scale = s.scale },
                                    .imm32 = imm32,
                                });
                                _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.store_sib_imm), &.{
                                    .{ .vreg = self.vregOf(s.base), .kind = .use },
                                    .{ .vreg = self.vregOf(s.index), .kind = .use },
                                }, .{ .payload = payload });
                            },
                            .reg_disp => |rd| {
                                const payload = try self.addStoreImmOp(.{
                                    .mem = .{ .disp = rd.disp, .byte_size = bs },
                                    .imm32 = imm32,
                                });
                                _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.store_imm), &.{
                                    .{ .vreg = self.vregOf(rd.base), .kind = .use },
                                }, .{ .payload = payload });
                            },
                            .reg => |r| {
                                const payload = try self.addStoreImmOp(.{
                                    .mem = .{ .disp = inst.data.store.off, .byte_size = bs },
                                    .imm32 = imm32,
                                });
                                _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.store_imm), &.{
                                    .{ .vreg = self.vregOf(r), .kind = .use },
                                }, .{ .payload = payload });
                            },
                        }
                        return;
                    }
                }
                const val_v = self.vregOf(inst.data.store.val);
                const op_rip: X86Op = if (is_seq_cst_store) .atomic_store_sc_rip else .store_rip;
                const op_slot: X86Op = if (is_seq_cst_store) .atomic_store_sc_slot else .store_slot;
                const op_sib: X86Op = if (is_seq_cst_store) .atomic_store_sc_sib else .store_sib;
                const op_reg: X86Op = if (is_seq_cst_store) .atomic_store_sc else .store;
                const sc_clobbers: u64 = if (is_seq_cst_store) xtarget.gp.r10.mask() else 0;
                if (!is_fp) {
                    if (matchDirectSymStore(self.func, inst.data.store.ptr, inst.data.store.off, bs, self.opts.allowDirectSymPc32())) |ds| {
                        const payload = try self.addMemOp(.{
                            .disp = ds.disp,
                            .byte_size = bs,
                            .nav_id = ds.sym_id,
                        });
                        _ = try vf.appendInst(self.gpa, mb, @backingInt(op_rip), &.{
                            .{ .vreg = val_v, .kind = .use },
                        }, .{ .payload = payload, .clobbers_gp = sc_clobbers });
                        return;
                    }
                }
                switch (matchMemAddr(self.func, inst.data.store.ptr, inst.data.store.off, self.use_counts)) {
                    .stack => |st| {
                        const payload = try self.addMemOp(.{
                            .slot = st.slot,
                            .disp = st.disp,
                            .byte_size = bs,
                            .is_fp = is_fp,
                        });
                        _ = try vf.appendInst(self.gpa, mb, @backingInt(op_slot), &.{
                            .{ .vreg = val_v, .kind = .use },
                        }, .{ .payload = payload, .clobbers_gp = sc_clobbers });
                    },
                    .stack_sib => |s| {
                        const idx_v = self.vregOf(s.index);
                        const payload = try self.addMemOp(.{
                            .slot = s.slot,
                            .disp = s.disp,
                            .byte_size = bs,
                            .scale = s.scale,
                            .is_fp = is_fp,
                        });
                        _ = try vf.appendInst(self.gpa, mb, @backingInt(op_sib), &.{
                            .{ .vreg = idx_v, .kind = .use },
                            .{ .vreg = val_v, .kind = .use },
                        }, .{ .payload = payload, .clobbers_gp = sc_clobbers });
                    },
                    .sib => |s| {
                        const base_v = self.vregOf(s.base);
                        const idx_v = self.vregOf(s.index);
                        const payload = try self.addMemOp(.{
                            .disp = s.disp,
                            .byte_size = bs,
                            .scale = s.scale,
                            .is_fp = is_fp,
                        });
                        _ = try vf.appendInst(self.gpa, mb, @backingInt(op_sib), &.{
                            .{ .vreg = base_v, .kind = .use },
                            .{ .vreg = idx_v, .kind = .use },
                            .{ .vreg = val_v, .kind = .use },
                        }, .{ .payload = payload, .clobbers_gp = sc_clobbers });
                    },
                    .reg_disp => |rd| {
                        const ptr_v = self.vregOf(rd.base);
                        const payload = try self.addMemOp(.{
                            .disp = rd.disp,
                            .byte_size = bs,
                            .is_fp = is_fp,
                        });
                        _ = try vf.appendInst(self.gpa, mb, @backingInt(op_reg), &.{
                            .{ .vreg = ptr_v, .kind = .use },
                            .{ .vreg = val_v, .kind = .use },
                        }, .{ .payload = payload, .clobbers_gp = sc_clobbers });
                    },
                    .reg => |r| {
                        const ptr_v = self.vregOf(r);
                        const payload = try self.addMemOp(.{
                            .disp = inst.data.store.off,
                            .byte_size = bs,
                            .is_fp = is_fp,
                        });
                        _ = try vf.appendInst(self.gpa, mb, @backingInt(op_reg), &.{
                            .{ .vreg = ptr_v, .kind = .use },
                            .{ .vreg = val_v, .kind = .use },
                        }, .{ .payload = payload, .clobbers_gp = sc_clobbers });
                    },
                }
            },
            .memcpy => {
                if (matchSmallConstMemcpy(self.func, inst, self.use_counts)) |m| {
                    if (m.len == 0) return;
                    // Emit non-overlapping descending chunks (`32B` AVX2 / `16B` SSE2 /
                    // `8/4/2/1B` GP) so small constant-size copies avoid `rep movsb`'s
                    // microcode startup penalty and remain strictly overlap-safe.
                    var off: u32 = 0;
                    while (off < m.len) {
                        const rem = m.len - off;
                        const chunk: u8 = if (rem >= 32 and self.opts.has_sse2 and self.opts.has_avx2)
                            32
                        else if (rem >= 16 and self.opts.has_sse2)
                            16
                        else if (rem >= 8)
                            8
                        else if (rem >= 4)
                            4
                        else if (rem >= 2)
                            2
                        else
                            1;
                        const is_fp = chunk >= 16;
                        const tmp_v = try self.emitMemChunkLoad(mb, m.src_addr, @intCast(off), chunk, is_fp);
                        try self.emitZeroChunkStore(mb, m.dst_addr, @intCast(off), chunk, is_fp, tmp_v);
                        off += chunk;
                    }
                    return;
                }
                const dst_v = self.vregOf(inst.data.mem_op.dst);
                const src_v = self.vregOf(inst.data.mem_op.src_or_byte);
                const len_v = self.vregOf(inst.data.mem_op.len);
                // Dynamic non-volatile `.memcpy` in leaf functions, single-site non-leaf functions,
                // or in-loop sites with `<= 2` dynamic sites uses GP-only `rep_movsq_fast`
                // (fast 0..64B overlapping scalar copies + >64B overlapping-tail `rep movsq`,
                // zero `rep movsb` stalls and zero caller-saved call clobbers). Multi-site non-leaf
                // functions and non-FSRM >256B constant copies keep compact 5B `call_memcpy`;
                // volatile/atomic and FSRM >256B constant copies keep `rep_movsb`.
                const memcpy_in_loop = self.cfg.loop_depth[inst.block.index()] > 0;
                if (canEmitCallMemcpy(self.func, inst, self.opts, self.func_has_calls, self.dyn_memcpy_count, memcpy_in_loop)) {
                    try self.emitCAbiMemCall(mb, .call_memcpy, dst_v, src_v, len_v, false);
                } else if (matchVarMemcpy(self.func, inst)) {
                    _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.rep_movsq_fast), &.{
                        .{ .vreg = dst_v, .kind = .use, .constraint = .{ .fixed = xtarget.gp.rdi } },
                        .{ .vreg = src_v, .kind = .use, .constraint = .{ .fixed = xtarget.gp.rsi } },
                        .{ .vreg = len_v, .kind = .use, .constraint = .{ .fixed = xtarget.gp.rcx } },
                    }, .{
                        .clobbers_gp = xtarget.gp.rdi.mask() | xtarget.gp.rsi.mask() | xtarget.gp.rcx.mask() | xtarget.gp.rax.mask() | xtarget.gp.r10.mask(),
                    });
                } else {
                    _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.rep_movsb), &.{
                        .{ .vreg = dst_v, .kind = .use, .constraint = .{ .fixed = xtarget.gp.rdi } },
                        .{ .vreg = src_v, .kind = .use, .constraint = .{ .fixed = xtarget.gp.rsi } },
                        .{ .vreg = len_v, .kind = .use, .constraint = .{ .fixed = xtarget.gp.rcx } },
                    }, .{
                        .clobbers_gp = xtarget.gp.rdi.mask() | xtarget.gp.rsi.mask() | xtarget.gp.rcx.mask(),
                    });
                }
            },
            .memmove => {
                if (inst.data.mem_op.flags.is_atomic) return error.Unsupported;
                if (matchSmallConstMemmove(self.func, inst, self.use_counts)) |m| {
                    const len = m.len;
                    if (len == 0) return;
                    // Overlap-safe inline lowering for `1 <= len <= 32`: plan up to 4 chunks
                    // (using overlapping head+tail pairs where legal for minimal register pressure),
                    // emit EVERY source load first, then emit EVERY destination store.
                    const ChunkSpec = struct { off: i32, size: u8, is_fp: bool };
                    var chunks: [4]ChunkSpec = undefined;
                    var n_chunks: usize = 0;
                    if (len == 32 and self.opts.has_sse2 and self.opts.has_avx2) {
                        chunks[0] = .{ .off = 0, .size = 32, .is_fp = true };
                        n_chunks = 1;
                    } else if (len == 16 and self.opts.has_sse2) {
                        chunks[0] = .{ .off = 0, .size = 16, .is_fp = true };
                        n_chunks = 1;
                    } else if (len > 16 and self.opts.has_sse2) {
                        chunks[0] = .{ .off = 0, .size = 16, .is_fp = true };
                        chunks[1] = .{ .off = @intCast(len - 16), .size = 16, .is_fp = true };
                        n_chunks = 2;
                    } else if (len == 8 or len == 4 or len == 2 or len == 1) {
                        chunks[0] = .{ .off = 0, .size = @intCast(len), .is_fp = false };
                        n_chunks = 1;
                    } else if (len == 3) {
                        chunks[0] = .{ .off = 0, .size = 2, .is_fp = false };
                        chunks[1] = .{ .off = 1, .size = 2, .is_fp = false };
                        n_chunks = 2;
                    } else if (len >= 5 and len <= 7) {
                        chunks[0] = .{ .off = 0, .size = 4, .is_fp = false };
                        chunks[1] = .{ .off = @intCast(len - 4), .size = 4, .is_fp = false };
                        n_chunks = 2;
                    } else if (len >= 9 and len <= 15) {
                        chunks[0] = .{ .off = 0, .size = 8, .is_fp = false };
                        chunks[1] = .{ .off = @intCast(len - 8), .size = 8, .is_fp = false };
                        n_chunks = 2;
                    } else {
                        // `!has_sse2` with `16 <= len <= 32`: 8B chunks + overlapping tail 8B chunk.
                        var off: u32 = 0;
                        while (off + 8 <= len) : (off += 8) {
                            chunks[n_chunks] = .{ .off = @intCast(off), .size = 8, .is_fp = false };
                            n_chunks += 1;
                        }
                        if (len % 8 != 0) {
                            chunks[n_chunks] = .{ .off = @intCast(len - 8), .size = 8, .is_fp = false };
                            n_chunks += 1;
                        }
                    }

                    var temps: [4]VReg = undefined;
                    for (chunks[0..n_chunks], 0..) |ch, ci| {
                        temps[ci] = try self.emitMemChunkLoad(mb, m.src_addr, ch.off, ch.size, ch.is_fp);
                    }
                    for (chunks[0..n_chunks], 0..) |ch, ci| {
                        try self.emitZeroChunkStore(mb, m.dst_addr, ch.off, ch.size, ch.is_fp, temps[ci]);
                    }
                    return;
                }
                // Under `any_error_tracing`, `%r9` holds the live `*StackTrace` pointer and is
                // neither allocatable nor saved in the prologue/epilogue; external C `memmove`
                // clobbers `%r9`, so fail closed rather than corrupting error-return traces.
                if (self.opts.any_error_tracing) return error.Unsupported;
                const dst_v = self.vregOf(inst.data.mem_op.dst);
                const src_v = self.vregOf(inst.data.mem_op.src_or_byte);
                const len_v = self.vregOf(inst.data.mem_op.len);
                try self.emitCAbiMemCall(mb, .call_memmove, dst_v, src_v, len_v, false);
            },
            .memset => {
                if (matchSmallZeroMemset(self.func, inst, self.use_counts)) |m| {
                    const len = m.len;
                    if (len == 0) return;
                    // Emit inline unaligned zero stores (using 32B YMM on AVX2, 16B XMM on SSE2+,
                    // or 8/4/2/1B GP stores for tiny buffers) to avoid `rep stosb`'s microcode startup
                    // penalty on small stack-array zero-inits (e.g. `var w: [64]u32 = @splat(0)`).
                    const addr = m.addr;
                    const chunk: u32 = if (len >= 32 and self.opts.has_sse2 and self.opts.has_avx2)
                        32
                    else if (len >= 16 and self.opts.has_sse2)
                        16
                    else if (len >= 8)
                        8
                    else if (len >= 4)
                        4
                    else if (len >= 2)
                        2
                    else
                        1;
                    const is_fp = chunk >= 16;
                    const zero_v = if (is_fp) blk_z: {
                        const zv = try vf.addVReg(self.gpa, .fp, @intCast(chunk));
                        _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.vzero), &.{
                            .{ .vreg = zv, .kind = .def },
                        }, .{ .flags = .{ .is_remat = true } });
                        break :blk_z zv;
                    } else blk_z: {
                        const zv = try vf.addVReg(self.gpa, .gp, 8);
                        const payload = try self.addImm64(0);
                        _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.mov_imm), &.{
                            .{ .vreg = zv, .kind = .def },
                        }, .{ .flags = .{ .is_remat = true }, .payload = payload });
                        break :blk_z zv;
                    };

                    var off: u32 = 0;
                    while (off + chunk <= len) : (off += chunk) {
                        try self.emitZeroChunkStore(mb, addr, @intCast(off), @intCast(chunk), is_fp, zero_v);
                    }
                    if (len % chunk != 0) {
                        try self.emitZeroChunkStore(mb, addr, @intCast(len - chunk), @intCast(chunk), is_fp, zero_v);
                    }
                    return;
                }
                if (canEmitCallMemset(self.func, iid, inst, self.opts, self.func_has_calls, self.hot_var_zero_memset)) {
                    const dst_v = self.vregOf(inst.data.mem_op.dst);
                    const byte_id = inst.data.mem_op.src_or_byte;
                    const byte_v = self.vregOf(byte_id);
                    const len_v = self.vregOf(inst.data.mem_op.len);
                    const bi = self.func.instConst(byte_id);
                    // Only skip `movzx` when the full 64-bit immediate is 0 (guaranteed zeroed
                    // across all 32 bits by `xor r32, r32`); unmasked `.i8` constants like `0x100`
                    // leave non-zero upper bits in the C `int` argument register.
                    const skip_zext = bi.op == .iconst and bi.data.imm64 == 0;
                    try self.emitCAbiMemCall(mb, .call_memset, dst_v, byte_v, len_v, skip_zext);
                    return;
                }
                if (matchWideConstZeroMemset(self.func, inst)) |len| {
                    const dst_v = self.vregOf(inst.data.mem_op.dst);
                    const payload = try self.addImm64(len);
                    _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.rep_stosq_const), &.{
                        .{ .vreg = dst_v, .kind = .use, .constraint = .{ .fixed = xtarget.gp.rdi } },
                    }, .{
                        .payload = payload,
                        .clobbers_gp = xtarget.gp.rdi.mask() | xtarget.gp.rax.mask() | xtarget.gp.rcx.mask(),
                    });
                    return;
                }
                if (matchVarZeroMemset(self.func, inst)) {
                    const dst_v = self.vregOf(inst.data.mem_op.dst);
                    const len_v = self.vregOf(inst.data.mem_op.len);
                    _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.rep_stosq_zero), &.{
                        .{ .vreg = dst_v, .kind = .use, .constraint = .{ .fixed = xtarget.gp.rdi } },
                        .{ .vreg = len_v, .kind = .use, .constraint = .{ .fixed = xtarget.gp.rcx } },
                    }, .{
                        .clobbers_gp = xtarget.gp.rdi.mask() | xtarget.gp.rax.mask() | xtarget.gp.rcx.mask(),
                    });
                    return;
                }
                if (matchVarNonZeroMemset(self.func, inst)) {
                    const dst_v = self.vregOf(inst.data.mem_op.dst);
                    const byte_v = self.vregOf(inst.data.mem_op.src_or_byte);
                    const len_v = self.vregOf(inst.data.mem_op.len);
                    _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.rep_stosq_var), &.{
                        .{ .vreg = dst_v, .kind = .use, .constraint = .{ .fixed = xtarget.gp.rdi } },
                        .{ .vreg = byte_v, .kind = .use, .constraint = .{ .fixed = xtarget.gp.rax } },
                        .{ .vreg = len_v, .kind = .use, .constraint = .{ .fixed = xtarget.gp.rcx } },
                    }, .{
                        .clobbers_gp = xtarget.gp.rdi.mask() | xtarget.gp.rax.mask() | xtarget.gp.rcx.mask() | xtarget.gp.r10.mask(),
                    });
                    return;
                }
                const dst_v = self.vregOf(inst.data.mem_op.dst);
                const byte_v = self.vregOf(inst.data.mem_op.src_or_byte);
                const len_v = self.vregOf(inst.data.mem_op.len);
                _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.rep_stosb), &.{
                    .{ .vreg = dst_v, .kind = .use, .constraint = .{ .fixed = xtarget.gp.rdi } },
                    .{ .vreg = byte_v, .kind = .use, .constraint = .{ .fixed = xtarget.gp.rax } },
                    .{ .vreg = len_v, .kind = .use, .constraint = .{ .fixed = xtarget.gp.rcx } },
                }, .{
                    .clobbers_gp = xtarget.gp.rdi.mask() | xtarget.gp.rax.mask() | xtarget.gp.rcx.mask(),
                });
            },
            .mul_hi_u, .mul_hi_s => {
                if (inst.ty != .i64) return error.Unsupported;
                if (inst.op == .mul_hi_u and self.fused_mul_partner[iid.index()] != .none) {
                    const lo_id = self.fused_mul_partner[iid.index()];
                    try self.emitFusedMulWideU(mb, lo_id, iid, inst.data.bin.a, inst.data.bin.b);
                    return;
                }
                const dst = self.vregOf(iid);
                const a_v = self.vregOf(inst.data.bin.a);
                const b_v = self.vregOf(inst.data.bin.b);
                if (inst.op == .mul_hi_u and self.opts.has_bmi2) {
                    // BMI2 `mulx dst, dst, src` (implicit `rdx` multiplier): Intel SDM Vol. 2
                    // guarantees that when both destinations are identical, the high 64 bits
                    // are written to `dst` with zero `rax` clobber, zero flags clobber, and
                    // native spill-operand folding on `src` (`op[2]`).
                    _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.mulx_hi_u), &.{
                        .{ .vreg = dst, .kind = .def },
                        .{ .vreg = a_v, .kind = .use, .constraint = .{ .fixed = xtarget.gp.rdx } },
                        .{ .vreg = b_v, .kind = .use },
                    }, .{});
                    return;
                }
                const op: X86Op = if (inst.op == .mul_hi_u) .mul_hi_u else .mul_hi_s;
                _ = try vf.appendInst(self.gpa, mb, @backingInt(op), &.{
                    .{ .vreg = dst, .kind = .def, .constraint = .{ .fixed = xtarget.gp.rdx } },
                    .{ .vreg = a_v, .kind = .use, .constraint = .{ .fixed = xtarget.gp.rax } },
                    .{ .vreg = b_v, .kind = .use },
                }, .{
                    .clobbers_gp = xtarget.gp.rax.mask() | xtarget.gp.rdx.mask(),
                });
            },
            .add, .ptr_add, .sub, .bit_and, .bit_or, .bit_xor => {
                const bs = scalarByteSize(inst.ty) orelse return error.Unsupported;

                // 0. Fused 2-limb 128-bit (or 64-bit) carry/borrow pair (`add; adc` / `sub; sbb`).
                if (self.add_sub_carry_idx[iid.index()] != NONE_CARRY_PLAN) {
                    const plan = self.add_sub_carry_plans[self.add_sub_carry_idx[iid.index()]];
                    assert(plan.emit_at == iid);
                    const payload = try self.addAddSubCarryOp(.{
                        .is_sub = plan.is_sub,
                        .byte_size = bs,
                        .lo_has_imm = plan.lo_has_imm,
                        .hi_has_imm = plan.hi_has_imm,
                        .lo_imm32 = plan.lo_imm32,
                        .hi_imm32 = plan.hi_imm32,
                    });
                    var op_buf: [6]Operand = undefined;
                    op_buf[0] = .{ .vreg = self.vregOf(plan.lo_id), .kind = .def, .constraint = .{ .tied = 2 } };
                    op_buf[1] = .{ .vreg = self.vregOf(plan.hi_id), .kind = .def, .constraint = .{ .tied = 3 } };
                    op_buf[2] = .{ .vreg = self.vregOf(plan.a_lo), .kind = .use };
                    op_buf[3] = .{ .vreg = self.vregOf(plan.a_hi), .kind = .use };
                    var n_ops: usize = 4;
                    if (!plan.lo_has_imm) {
                        op_buf[n_ops] = .{ .vreg = self.vregOf(plan.b_lo), .kind = .use };
                        n_ops += 1;
                    }
                    if (!plan.hi_has_imm) {
                        op_buf[n_ops] = .{ .vreg = self.vregOf(plan.b_hi), .kind = .use };
                        n_ops += 1;
                    }
                    _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.add_sub_carry), op_buf[0..n_ops], .{
                        .payload = payload,
                    });
                    return;
                }

                const dst = self.vregOf(iid);

                // 1. Fused GP memory-operand ALU (`add/sub/and/or/xor reg, [mem]`).
                const fused_ld = self.gp_alu_fused_mem[iid.index()];
                if (fused_ld != .none) {
                    const other_id = if (inst.data.bin.a == fused_ld) inst.data.bin.b else inst.data.bin.a;
                    const other_v = self.vregOf(other_id);
                    const ld = self.func.instConst(fused_ld);
                    const kind: GpAluMemKind = switch (inst.op) {
                        .add => .add,
                        .sub => .sub,
                        .bit_and => .bit_and,
                        .bit_or => .bit_or,
                        .bit_xor => .bit_xor,
                        else => unreachable,
                    };
                    if (self.opts.allow_abs_sym_sib) {
                        if (matchStaticSymSib(self.func, ld.data.load.ptr, ld.data.load.off, self.use_counts)) |ss| {
                            const payload = try self.addGpAluMemOp(.{
                                .kind = kind,
                                .mem = .{
                                    .disp = ss.disp,
                                    .byte_size = bs,
                                    .scale = ss.scale,
                                    .uav_id = if (ss.sym_kind == .uav) ss.sym_id else NONE_UAV,
                                    .nav_id = if (ss.sym_kind == .nav) ss.sym_id else NONE_UAV,
                                },
                            });
                            _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.gp_alu_sib), &.{
                                .{ .vreg = dst, .kind = .def, .constraint = .{ .tied = 1 } },
                                .{ .vreg = other_v, .kind = .use },
                                .{ .vreg = self.vregOf(ss.index), .kind = .use },
                            }, .{ .payload = payload });
                            return;
                        }
                    }
                    switch (matchMemAddr(self.func, ld.data.load.ptr, ld.data.load.off, self.use_counts)) {
                        .stack_sib => |s| {
                            const payload = try self.addGpAluMemOp(.{
                                .kind = kind,
                                .mem = .{ .slot = s.slot, .disp = s.disp, .byte_size = bs, .scale = s.scale },
                            });
                            _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.gp_alu_sib), &.{
                                .{ .vreg = dst, .kind = .def, .constraint = .{ .tied = 1 } },
                                .{ .vreg = other_v, .kind = .use },
                                .{ .vreg = self.vregOf(s.index), .kind = .use },
                            }, .{ .payload = payload });
                        },
                        .sib => |s| {
                            const payload = try self.addGpAluMemOp(.{
                                .kind = kind,
                                .mem = .{ .disp = s.disp, .byte_size = bs, .scale = s.scale },
                            });
                            _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.gp_alu_sib), &.{
                                .{ .vreg = dst, .kind = .def, .constraint = .{ .tied = 1 } },
                                .{ .vreg = other_v, .kind = .use },
                                .{ .vreg = self.vregOf(s.base), .kind = .use },
                                .{ .vreg = self.vregOf(s.index), .kind = .use },
                            }, .{ .payload = payload });
                        },
                        .stack => |st| {
                            const payload = try self.addGpAluMemOp(.{
                                .kind = kind,
                                .mem = .{ .slot = st.slot, .disp = st.disp, .byte_size = bs },
                            });
                            _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.gp_alu_mem), &.{
                                .{ .vreg = dst, .kind = .def, .constraint = .{ .tied = 1 } },
                                .{ .vreg = other_v, .kind = .use },
                            }, .{ .payload = payload });
                        },
                        .reg_disp => |rd| {
                            const payload = try self.addGpAluMemOp(.{
                                .kind = kind,
                                .mem = .{ .disp = rd.disp, .byte_size = bs },
                            });
                            _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.gp_alu_mem), &.{
                                .{ .vreg = dst, .kind = .def, .constraint = .{ .tied = 1 } },
                                .{ .vreg = other_v, .kind = .use },
                                .{ .vreg = self.vregOf(rd.base), .kind = .use },
                            }, .{ .payload = payload });
                        },
                        .reg => |r| {
                            const payload = try self.addGpAluMemOp(.{
                                .kind = kind,
                                .mem = .{ .disp = ld.data.load.off, .byte_size = bs },
                            });
                            _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.gp_alu_mem), &.{
                                .{ .vreg = dst, .kind = .def, .constraint = .{ .tied = 1 } },
                                .{ .vreg = other_v, .kind = .use },
                                .{ .vreg = self.vregOf(r), .kind = .use },
                            }, .{ .payload = payload });
                        },
                    }
                    return;
                }

                // 2. BMI1 2-address non-destructive `blsr`/`blsi`/`blsmsk` for lowest-set-bit idioms.
                if (matchBmi1Bls(self.func, inst, self.opts)) |bls| {
                    _ = try vf.appendInst(self.gpa, mb, @backingInt(bls.op), &.{
                        .{ .vreg = dst, .kind = .def },
                        .{ .vreg = self.vregOf(bls.src), .kind = .use },
                    }, .{});
                    return;
                }

                // 2b. BMI2 3-address `bzhi dst, src, n` for `src & ((1 << n) - 1)`.
                if (matchBzhi(self.func, inst, self.opts, self.use_counts)) |bz| {
                    _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.bzhi), &.{
                        .{ .vreg = dst, .kind = .def },
                        .{ .vreg = self.vregOf(bz.src), .kind = .use },
                        .{ .vreg = self.vregOf(bz.n), .kind = .use },
                    }, .{});
                    return;
                }

                // 2c. Baseline register-only `bts`/`btr`/`btc`: 64-bit high-bit `imm8` (`31..63`,
                //     eliminating `movabs` + temp reg) outside loops (inside loops `mach_licm`
                //     hoists `movabs` so 4-port `or`/`and`/`xor` is faster on Zen 3), and
                //     register-register only when `!has_bmi2` (on BMI2 CPUs, 1-cycle `shlx` +
                //     `or`/`andn`/`xor` avoids 2-cycle `bts`/`btr`/`btc r, r`).
                if (matchBitMod(self.func, inst, self.fusion)) |bm| {
                    if (bm.is_imm) {
                        const payload: u32 = (@as(u32, @backingInt(bm.kind)) << 8) | bm.imm_bit;
                        _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.bit_mod_imm), &.{
                            .{ .vreg = dst, .kind = .def, .constraint = .{ .tied = 1 } },
                            .{ .vreg = self.vregOf(bm.src), .kind = .use },
                        }, .{ .payload = payload });
                    } else {
                        _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.bit_mod_reg), &.{
                            .{ .vreg = dst, .kind = .def, .constraint = .{ .tied = 1 } },
                            .{ .vreg = self.vregOf(bm.src), .kind = .use },
                            .{ .vreg = self.vregOf(bm.bit_idx), .kind = .use },
                        }, .{ .payload = @backingInt(bm.kind) });
                    }
                    return;
                }

                // 3. BMI1 3-address `andn dst, not_src, other` for `(~x) & y`.
                if (matchAndn(self.func, inst, self.opts)) |an| {
                    _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.andn), &.{
                        .{ .vreg = dst, .kind = .def },
                        .{ .vreg = self.vregOf(an.not_src), .kind = .use },
                        .{ .vreg = self.vregOf(an.other), .kind = .use },
                    }, .{});
                    return;
                }

                // 4. BMI1 3-address `bextr dst, src, ctrl` for `(src >>u start) & ((1 << len) - 1)` in loops.
                if (matchBextr(self.func, self.cfg, inst, self.opts, self.use_counts)) |bx| {
                    const ctrl_v = try self.getOrEmitBextrCtrl(mb, bx.ctrl, bs);
                    _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.bextr), &.{
                        .{ .vreg = dst, .kind = .def },
                        .{ .vreg = self.vregOf(bx.src), .kind = .use },
                        .{ .vreg = ctrl_v, .kind = .use },
                    }, .{});
                    return;
                }

                // 4b. Baseline double-precision funnel shifts (`shld`/`shrd`, immediate or `cl`).
                if (matchFunnelShift(self.func, inst, self.fusion)) |fs| {
                    const hi_v = self.vregOf(fs.hi);
                    const lo_v = self.vregOf(fs.lo);
                    if (fs.cnt == .none) {
                        // Both `shld hi, lo, k_left` and `shrd lo, hi, k_right` compute the exact
                        // same bit pattern; pick whichever ties `dst` to the dead operand!
                        const use_shrd = self.shouldSwapTied(cur_bid, blk, inst_idx, fs.hi, fs.lo);
                        if (use_shrd) {
                            _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.shrd_imm), &.{
                                .{ .vreg = dst, .kind = .def, .constraint = .{ .tied = 1 } },
                                .{ .vreg = lo_v, .kind = .use },
                                .{ .vreg = hi_v, .kind = .use },
                            }, .{ .payload = fs.k_right });
                        } else {
                            _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.shld_imm), &.{
                                .{ .vreg = dst, .kind = .def, .constraint = .{ .tied = 1 } },
                                .{ .vreg = hi_v, .kind = .use },
                                .{ .vreg = lo_v, .kind = .use },
                            }, .{ .payload = fs.k_left });
                        }
                    } else {
                        const cnt_v = self.vregOf(fs.cnt);
                        if (fs.is_right) {
                            _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.shrd_cl), &.{
                                .{ .vreg = dst, .kind = .def, .constraint = .{ .tied = 1 } },
                                .{ .vreg = lo_v, .kind = .use },
                                .{ .vreg = hi_v, .kind = .use },
                                .{ .vreg = cnt_v, .kind = .use, .constraint = .{ .fixed = xtarget.gp.rcx } },
                            }, .{});
                        } else {
                            _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.shld_cl), &.{
                                .{ .vreg = dst, .kind = .def, .constraint = .{ .tied = 1 } },
                                .{ .vreg = hi_v, .kind = .use },
                                .{ .vreg = lo_v, .kind = .use },
                                .{ .vreg = cnt_v, .kind = .use, .constraint = .{ .fixed = xtarget.gp.rcx } },
                            }, .{});
                        }
                    }
                    return;
                }

                // 4c. Single-limb carry/borrow idiom (`cmp x, y/imm; adc/sbb base, 0`).
                if (matchCmpCarryAlu(self.func, inst, self.use_counts)) |cc| {
                    const payload = try self.addCmpOp(.{
                        .is_fp = false,
                        .is_sub = cc.is_sub,
                        .icond = .ult,
                        .byte_size = cc.cmp_bs,
                        .imm32 = cc.imm32,
                    });
                    if (cc.has_imm) {
                        _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.cmp_imm_carry_alu), &.{
                            .{ .vreg = dst, .kind = .def, .constraint = .{ .tied = 1 } },
                            .{ .vreg = self.vregOf(cc.base), .kind = .use },
                            .{ .vreg = self.vregOf(cc.x), .kind = .use },
                        }, .{ .payload = payload });
                    } else {
                        _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.cmp_carry_alu), &.{
                            .{ .vreg = dst, .kind = .def, .constraint = .{ .tied = 1 } },
                            .{ .vreg = self.vregOf(cc.base), .kind = .use },
                            .{ .vreg = self.vregOf(cc.x), .kind = .use },
                            .{ .vreg = self.vregOf(cc.y), .kind = .use },
                        }, .{ .payload = payload });
                    }
                    return;
                }

                // 5. Scaled-index `lea dst, [base + idx*scale + disp]` BEFORE reading `bin.a`
                //    so commutative `add(shl(idx, k), base)` never calls `vregOf` on a dead `shl`.
                if (matchLeaSib(self.func, inst, self.use_counts, self.gp_alu_fused_mem)) |ls| {
                    const payload = try self.addMemOp(.{ .scale = ls.scale, .disp = ls.disp, .byte_size = bs });
                    _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.lea_sib), &.{
                        .{ .vreg = dst, .kind = .def },
                        .{ .vreg = self.vregOf(ls.base), .kind = .use },
                        .{ .vreg = self.vregOf(ls.index), .kind = .use },
                    }, .{ .payload = payload });
                    return;
                }

                const a_v = self.vregOf(inst.data.bin.a);
                // For 1-bit unsigned `u1` (`.i1`), wrapping add/sub mod 2 is exact XOR!
                const eff_op = if (inst.ty == .i1 and (inst.op == .add or inst.op == .sub))
                    ir.Opcode.bit_xor
                else
                    inst.op;
                const use_lea = (eff_op == .add or eff_op == .ptr_add) and (bs == 4 or bs == 8);
                if (eff_op == .bit_and and (bs == 4 or bs == 8)) {
                    // Non-destructive byte/word mask: `(x & 0xff)` -> `movzbl r8, r32` and
                    // `(x & 0xffff)` -> `movzwl r16, r32` (3-4B, zero-extends to 64b, NOT tied
                    // so regalloc avoids pre-op copies when `x` stays live!).
                    const b_inst = self.func.instConst(inst.data.bin.b);
                    if (b_inst.op == .iconst) {
                        const width_mask: u64 = if (bs == 8) std.math.maxInt(u64) else std.math.maxInt(u32);
                        const mask_val = b_inst.data.imm64 & width_mask;
                        if (mask_val == 0xff or mask_val == 0xffff) {
                            const payload = try self.addCastOp(.{
                                .src_bytes = if (mask_val == 0xff) 1 else 2,
                                .dst_bytes = bs,
                            });
                            _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.zext), &.{
                                .{ .vreg = dst, .kind = .def },
                                .{ .vreg = a_v, .kind = .use },
                            }, .{ .payload = payload });
                            return;
                        }
                    }
                }
                if (self.constI32(inst.data.bin.b, bs)) |imm| {
                    const use_lea_sub = eff_op == .sub and (bs == 4 or bs == 8) and imm != std.math.minInt(i32);
                    if (use_lea or use_lea_sub) {
                        const eff_imm: i32 = if (use_lea_sub) -imm else imm;
                        const payload = try self.addImm64(@bitCast(@as(i64, eff_imm)));
                        _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.lea_add_imm), &.{
                            .{ .vreg = dst, .kind = .def },
                            .{ .vreg = a_v, .kind = .use },
                        }, .{ .payload = payload });
                    } else {
                        const payload = try self.addImm64(@bitCast(@as(i64, imm)));
                        const op: X86Op = switch (eff_op) {
                            .add, .ptr_add => .add_imm,
                            .sub => .sub_imm,
                            .bit_and => .bit_and_imm,
                            .bit_or => .bit_or_imm,
                            .bit_xor => .bit_xor_imm,
                            else => unreachable,
                        };
                        _ = try vf.appendInst(self.gpa, mb, @backingInt(op), &.{
                            .{ .vreg = dst, .kind = .def, .constraint = .{ .tied = 1 } },
                            .{ .vreg = a_v, .kind = .use },
                        }, .{ .payload = payload });
                    }
                } else {
                    const b_v = self.vregOf(inst.data.bin.b);
                    if (use_lea) {
                        _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.lea_add), &.{
                            .{ .vreg = dst, .kind = .def },
                            .{ .vreg = a_v, .kind = .use },
                            .{ .vreg = b_v, .kind = .use },
                        }, .{});
                    } else {
                        const op: X86Op = switch (eff_op) {
                            .add, .ptr_add => .add,
                            .sub => .sub,
                            .bit_and => .bit_and,
                            .bit_or => .bit_or,
                            .bit_xor => .bit_xor,
                            else => unreachable,
                        };
                        // For commutative 2-address ops, tie `dst` to the operand that is dead after
                        // this instruction (neither used later in `blk` nor live-out of `cur_bid`),
                        // avoiding a pre-op register copy without mis-swapping dead loop accumulators.
                        const is_comm = eff_op != .sub;
                        const swap_tied = is_comm and self.shouldSwapTied(cur_bid, blk, inst_idx, inst.data.bin.a, inst.data.bin.b);
                        const lhs_v = if (swap_tied) b_v else a_v;
                        const rhs_v = if (swap_tied) a_v else b_v;
                        _ = try vf.appendInst(self.gpa, mb, @backingInt(op), &.{
                            .{ .vreg = dst, .kind = .def, .constraint = .{ .tied = 1 } },
                            .{ .vreg = lhs_v, .kind = .use },
                            .{ .vreg = rhs_v, .kind = .use },
                        }, .{});
                    }
                }
            },
            .mul => {
                if (self.fused_mul_partner[iid.index()] != .none) {
                    const hi_id = self.fused_mul_partner[iid.index()];
                    try self.emitFusedMulWideU(mb, iid, hi_id, inst.data.bin.a, inst.data.bin.b);
                    return;
                }
                const dst = self.vregOf(iid);
                const bs = scalarByteSize(inst.ty) orelse return error.Unsupported;
                const a_v = self.vregOf(inst.data.bin.a);
                if (inst.ty == .i32 or inst.ty == .i64) {
                    if (self.constI32(inst.data.bin.b, bs)) |imm| {
                        if (imm == 3 or imm == 5 or imm == 9) {
                            _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.lea_scale), &.{
                                .{ .vreg = dst, .kind = .def },
                                .{ .vreg = a_v, .kind = .use },
                            }, .{ .payload = @intCast(imm - 1) });
                            return;
                        }
                        // `{3, 5, 9} * 2^k` (`k in 1..3`: 6, 10, 12, 18, 20, 24, 36, 40, 72)
                        // lowers to 2x 1-cycle ops (`lea_scale` + `shl_imm`) instead of 3-cycle `imul`.
                        if (imm > 0) {
                            const imm_u: u32 = @intCast(imm);
                            const sh: u5 = @intCast(@ctz(imm_u));
                            if (sh >= 1 and sh <= 3) {
                                const m = imm_u >> sh;
                                if (m == 3 or m == 5 or m == 9) {
                                    const tmp = try vf.addVReg(self.gpa, .gp, bs);
                                    _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.lea_scale), &.{
                                        .{ .vreg = tmp, .kind = .def },
                                        .{ .vreg = a_v, .kind = .use },
                                    }, .{ .payload = @intCast(m - 1) });
                                    _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.shl_imm), &.{
                                        .{ .vreg = dst, .kind = .def, .constraint = .{ .tied = 1 } },
                                        .{ .vreg = tmp, .kind = .use },
                                    }, .{ .payload = sh });
                                    return;
                                }
                            }
                            // Strength-reduce `mul(x, 2^k - 1)` (`k in 3..31`: 7, 15, 31, 63, ...,
                            // 0x7fff_ffff) to `(x << k) - x`: cuts latency from 3-cycle `imul` to
                            // 2x 1-cycle ALU ops (`shl_imm` + `sub`) with zero multiplier-port pressure,
                            // exact in wrapping two's-complement arithmetic across both `i32` and `i64`.
                            if (imm_u >= 7 and std.math.isPowerOfTwo(imm_u + 1)) {
                                const k: u5 = @intCast(@ctz(imm_u + 1));
                                const tmp = try vf.addVReg(self.gpa, .gp, bs);
                                _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.shl_imm), &.{
                                    .{ .vreg = tmp, .kind = .def, .constraint = .{ .tied = 1 } },
                                    .{ .vreg = a_v, .kind = .use },
                                }, .{ .payload = k });
                                _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.sub), &.{
                                    .{ .vreg = dst, .kind = .def, .constraint = .{ .tied = 1 } },
                                    .{ .vreg = tmp, .kind = .use },
                                    .{ .vreg = a_v, .kind = .use },
                                }, .{});
                                return;
                            }
                        }
                        const payload = try self.addImm64(@bitCast(@as(i64, imm)));
                        _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.imul_imm), &.{
                            .{ .vreg = dst, .kind = .def },
                            .{ .vreg = a_v, .kind = .use },
                        }, .{ .payload = payload });
                        return;
                    }
                }
                const b_v = self.vregOf(inst.data.bin.b);
                const swap_tied = self.shouldSwapTied(cur_bid, blk, inst_idx, inst.data.bin.a, inst.data.bin.b);
                const lhs_v = if (swap_tied) b_v else a_v;
                const rhs_v = if (swap_tied) a_v else b_v;
                _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.imul), &.{
                    .{ .vreg = dst, .kind = .def, .constraint = .{ .tied = 1 } },
                    .{ .vreg = lhs_v, .kind = .use },
                    .{ .vreg = rhs_v, .kind = .use },
                }, .{});
            },
            .div_u, .div_s, .rem_u, .rem_s => {
                const dst = self.vregOf(iid);
                const a_v = self.vregOf(inst.data.bin.a);
                const b_v = self.vregOf(inst.data.bin.b);
                // Divisor must NOT be in rax or rdx (emit_mir copies divisor to r10 scratch
                // before `xor edx, edx` / `cdq` / `cqo` so even if b_v is rdx it is safe!).
                const is_rem = inst.op == .rem_u or inst.op == .rem_s;
                const op: X86Op = switch (inst.op) {
                    .div_u => .div_u,
                    .div_s => .div_s,
                    .rem_u => .rem_u,
                    .rem_s => .rem_s,
                    else => unreachable,
                };
                const def_reg = if (is_rem) xtarget.gp.rdx else xtarget.gp.rax;
                _ = try vf.appendInst(self.gpa, mb, @backingInt(op), &.{
                    .{ .vreg = dst, .kind = .def, .constraint = .{ .fixed = def_reg } },
                    .{ .vreg = a_v, .kind = .use, .constraint = .{ .fixed = xtarget.gp.rax } },
                    .{ .vreg = b_v, .kind = .use },
                }, .{
                    .clobbers_gp = xtarget.gp.rax.mask() | xtarget.gp.rdx.mask(),
                });
            },
            .shl, .shr_u, .shr_s, .rotl, .rotr => {
                if (inst.ty == .i1) return error.Unsupported;
                const dst = self.vregOf(iid);
                const a_v = self.vregOf(inst.data.bin.a);
                const b_inst = self.func.instConst(inst.data.bin.b);
                if (b_inst.op == .iconst) {
                    if (self.opts.has_bmi2 and (inst.op == .rotl or inst.op == .rotr) and (inst.ty == .i32 or inst.ty == .i64)) {
                        const bits: u64 = if (inst.ty == .i64) 64 else 32;
                        const amt = b_inst.data.imm64 & (bits - 1);
                        const ror_amt: u8 = @truncate(if (inst.op == .rotr) amt else (bits - amt) & (bits - 1));
                        _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.rorx_imm), &.{
                            .{ .vreg = dst, .kind = .def },
                            .{ .vreg = a_v, .kind = .use },
                        }, .{ .payload = ror_amt });
                        return;
                    }
                    // BMI2 non-destructive `rorx` for masked logical right shift `(x >>u sh) & mask`:
                    // when the single user in `blk` masks off all `sh` rotated-in top bits (`mask >> (bits - sh) == 0`,
                    // e.g. `(lo >> 8) & 0xff` in CRC-32C or `(triple >> 12) & 0x3f` in Base64), `rorx dst, x, sh`
                    // produces identical low bits in 3-address form with ZERO pre-shift register copy!
                    if (self.opts.has_bmi2 and inst.op == .shr_u and (inst.ty == .i32 or inst.ty == .i64) and self.use_counts[iid.index()] == 1) {
                        const bits: u64 = if (inst.ty == .i64) 64 else 32;
                        const sh = b_inst.data.imm64;
                        if (sh > 0 and sh < bits) {
                            const width_mask: u64 = if (inst.ty == .i64) std.math.maxInt(u64) else std.math.maxInt(u32);
                            const keep_shift: u6 = @intCast(bits - sh);
                            var mask_discards_top = false;
                            for (blk.insts.items[inst_idx + 1 ..]) |later_id| {
                                const later = self.func.instConst(later_id);
                                if (later.op == .bit_and and later.ty == inst.ty and
                                    (later.data.bin.a == iid or later.data.bin.b == iid))
                                {
                                    const other_id = if (later.data.bin.a == iid) later.data.bin.b else later.data.bin.a;
                                    const oi = self.func.instConst(other_id);
                                    if (oi.op == .iconst and ((oi.data.imm64 & width_mask) >> keep_shift) == 0) {
                                        mask_discards_top = true;
                                    }
                                    break;
                                }
                            }
                            if (mask_discards_top) {
                                _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.rorx_imm), &.{
                                    .{ .vreg = dst, .kind = .def },
                                    .{ .vreg = a_v, .kind = .use },
                                }, .{ .payload = @truncate(sh) });
                                return;
                            }
                        }
                    }
                    const op: X86Op = switch (inst.op) {
                        .shl => .shl_imm,
                        .shr_u => .shr_imm,
                        .shr_s => .sar_imm,
                        .rotl => .rol_imm,
                        .rotr => .ror_imm,
                        else => unreachable,
                    };
                    const shift_amt: u8 = @truncate(b_inst.data.imm64 & 63);
                    _ = try vf.appendInst(self.gpa, mb, @backingInt(op), &.{
                        .{ .vreg = dst, .kind = .def, .constraint = .{ .tied = 1 } },
                        .{ .vreg = a_v, .kind = .use },
                    }, .{ .payload = shift_amt });
                } else {
                    const eff_b = stripRedundantShiftCount(self.func, inst, self.fusion);
                    const b_v = self.vregOf(eff_b);
                    if (self.opts.has_bmi2 and (inst.op == .shl or inst.op == .shr_u or inst.op == .shr_s) and (inst.ty == .i32 or inst.ty == .i64)) {
                        // BMI2 3-address non-destructive flag-free variable shift:
                        // shift count can live in ANY GP register (no `rcx` pinning!).
                        const op: X86Op = switch (inst.op) {
                            .shl => .shlx,
                            .shr_u => .shrx,
                            .shr_s => .sarx,
                            else => unreachable,
                        };
                        _ = try vf.appendInst(self.gpa, mb, @backingInt(op), &.{
                            .{ .vreg = dst, .kind = .def },
                            .{ .vreg = a_v, .kind = .use },
                            .{ .vreg = b_v, .kind = .use },
                        }, .{});
                        return;
                    }
                    const op: X86Op = switch (inst.op) {
                        .shl => .shl_cl,
                        .shr_u => .shr_cl,
                        .shr_s => .sar_cl,
                        .rotl => .rol_cl,
                        .rotr => .ror_cl,
                        else => unreachable,
                    };
                    _ = try vf.appendInst(self.gpa, mb, @backingInt(op), &.{
                        .{ .vreg = dst, .kind = .def, .constraint = .{ .tied = 1 } },
                        .{ .vreg = a_v, .kind = .use },
                        .{ .vreg = b_v, .kind = .use, .constraint = .{ .fixed = xtarget.gp.rcx } },
                    }, .{});
                }
            },
            .neg => {
                const dst = self.vregOf(iid);
                const a_v = self.vregOf(inst.data.un.a);
                if (inst.ty == .i1) {
                    // For u1 (`.i1`), -% x == x (mod 2); mask to ensure clean 0/1.
                    const payload = try self.addCastOp(.{ .src_bytes = 1, .dst_bytes = 1 });
                    _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.trunc_i1), &.{
                        .{ .vreg = dst, .kind = .def },
                        .{ .vreg = a_v, .kind = .use },
                    }, .{ .payload = payload });
                } else {
                    _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.neg), &.{
                        .{ .vreg = dst, .kind = .def, .constraint = .{ .tied = 1 } },
                        .{ .vreg = a_v, .kind = .use },
                    }, .{});
                }
            },
            .bit_not => {
                const dst = self.vregOf(iid);
                const a_v = self.vregOf(inst.data.un.a);
                const op: X86Op = if (inst.ty == .i1) .bool_not else .bit_not;
                _ = try vf.appendInst(self.gpa, mb, @backingInt(op), &.{
                    .{ .vreg = dst, .kind = .def, .constraint = .{ .tied = 1 } },
                    .{ .vreg = a_v, .kind = .use },
                }, .{});
            },
            .bswap => {
                if (inst.ty != .i8 and inst.ty != .i16 and inst.ty != .i32 and inst.ty != .i64) return error.Unsupported;
                const dst = self.vregOf(iid);
                const src_id = inst.data.un.a;
                if (inst.ty == .i8) {
                    // Byte-swap of a single byte is an identity copy.
                    _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.bswap), &.{
                        .{ .vreg = dst, .kind = .def, .constraint = .{ .tied = 1 } },
                        .{ .vreg = self.vregOf(src_id), .kind = .use },
                    }, .{});
                    return;
                }
                if (self.fused_bswap_load[src_id.index()]) {
                    const ld = self.func.instConst(src_id);
                    const bs = scalarByteSize(ld.ty) orelse return error.Unsupported;
                    switch (matchMemAddr(self.func, ld.data.load.ptr, ld.data.load.off, self.use_counts)) {
                        .stack => |st| {
                            const payload = try self.addMemOp(.{ .slot = st.slot, .disp = st.disp, .byte_size = bs });
                            _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.movbe_load), &.{
                                .{ .vreg = dst, .kind = .def },
                            }, .{ .payload = payload });
                        },
                        .stack_sib => |s| {
                            const payload = try self.addMemOp(.{ .slot = s.slot, .disp = s.disp, .byte_size = bs, .scale = s.scale });
                            _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.movbe_load), &.{
                                .{ .vreg = dst, .kind = .def },
                                .{ .vreg = self.vregOf(s.index), .kind = .use },
                            }, .{ .payload = payload });
                        },
                        .sib => |s| {
                            const payload = try self.addMemOp(.{ .disp = s.disp, .byte_size = bs, .scale = s.scale });
                            _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.movbe_load), &.{
                                .{ .vreg = dst, .kind = .def },
                                .{ .vreg = self.vregOf(s.base), .kind = .use },
                                .{ .vreg = self.vregOf(s.index), .kind = .use },
                            }, .{ .payload = payload });
                        },
                        .reg_disp => |rd| {
                            const payload = try self.addMemOp(.{ .disp = rd.disp, .byte_size = bs });
                            _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.movbe_load), &.{
                                .{ .vreg = dst, .kind = .def },
                                .{ .vreg = self.vregOf(rd.base), .kind = .use },
                            }, .{ .payload = payload });
                        },
                        .reg => |r| {
                            const payload = try self.addMemOp(.{ .disp = ld.data.load.off, .byte_size = bs });
                            _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.movbe_load), &.{
                                .{ .vreg = dst, .kind = .def },
                                .{ .vreg = self.vregOf(r), .kind = .use },
                            }, .{ .payload = payload });
                        },
                    }
                    return;
                }
                const a_v = self.vregOf(src_id);
                _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.bswap), &.{
                    .{ .vreg = dst, .kind = .def, .constraint = .{ .tied = 1 } },
                    .{ .vreg = a_v, .kind = .use },
                }, .{});
            },
            .bit_reverse => {
                // Expand `@bitReverse` into composable VInsts instead of a monolithic
                // scratch-clobbering pseudo-op so `mach_licm` hoists all 64-bit `movabs`
                // masks out of loops and regalloc executes independent bit-reverses in
                // parallel without `%r10`/`%r11` serialization.
                const dst = self.vregOf(iid);
                const a_v = self.vregOf(inst.data.un.a);
                switch (inst.ty) {
                    .i1 => {
                        const cp = try self.addCastOp(.{ .src_bytes = 1, .dst_bytes = 1 });
                        _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.trunc), &.{
                            .{ .vreg = dst, .kind = .def },
                            .{ .vreg = a_v, .kind = .use },
                        }, .{ .flags = .{ .is_move = true }, .payload = cp });
                    },
                    .i8 => {
                        // Exact 8-bit magic-multiply bit reverse with guaranteed zero bits [63:8]:
                        // `(((zext(b) * 0x80200802) & 0x0884422110) * 0x0101010101000000) >> 56`.
                        const z = try vf.addVReg(self.gpa, .gp, 8);
                        const zp = try self.addCastOp(.{ .src_bytes = 1, .dst_bytes = 8 });
                        _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.zext), &.{
                            .{ .vreg = z, .kind = .def },
                            .{ .vreg = a_v, .kind = .use },
                        }, .{ .payload = zp });

                        const c1 = try vf.addVReg(self.gpa, .gp, 8);
                        const p1 = try self.addImm64(0x8020_0802);
                        _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.mov_imm), &.{
                            .{ .vreg = c1, .kind = .def },
                        }, .{ .flags = .{ .is_remat = true }, .payload = p1 });

                        const t1 = try vf.addVReg(self.gpa, .gp, 8);
                        _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.imul), &.{
                            .{ .vreg = t1, .kind = .def, .constraint = .{ .tied = 1 } },
                            .{ .vreg = z, .kind = .use },
                            .{ .vreg = c1, .kind = .use },
                        }, .{});

                        const c2 = try vf.addVReg(self.gpa, .gp, 8);
                        const p2 = try self.addImm64(0x0000_0008_8442_2110);
                        _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.mov_imm), &.{
                            .{ .vreg = c2, .kind = .def },
                        }, .{ .flags = .{ .is_remat = true }, .payload = p2 });

                        const t2 = try vf.addVReg(self.gpa, .gp, 8);
                        _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.bit_and), &.{
                            .{ .vreg = t2, .kind = .def, .constraint = .{ .tied = 1 } },
                            .{ .vreg = t1, .kind = .use },
                            .{ .vreg = c2, .kind = .use },
                        }, .{});

                        const c3 = try vf.addVReg(self.gpa, .gp, 8);
                        const p3 = try self.addImm64(0x0101_0101_0100_0000);
                        _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.mov_imm), &.{
                            .{ .vreg = c3, .kind = .def },
                        }, .{ .flags = .{ .is_remat = true }, .payload = p3 });

                        const t3 = try vf.addVReg(self.gpa, .gp, 8);
                        _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.imul), &.{
                            .{ .vreg = t3, .kind = .def, .constraint = .{ .tied = 1 } },
                            .{ .vreg = t2, .kind = .use },
                            .{ .vreg = c3, .kind = .use },
                        }, .{});

                        const t4 = try vf.addVReg(self.gpa, .gp, 8);
                        _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.shr_imm), &.{
                            .{ .vreg = t4, .kind = .def, .constraint = .{ .tied = 1 } },
                            .{ .vreg = t3, .kind = .use },
                        }, .{ .payload = 56 });

                        const cp = try self.addCastOp(.{ .src_bytes = 8, .dst_bytes = 1 });
                        _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.trunc), &.{
                            .{ .vreg = dst, .kind = .def },
                            .{ .vreg = t4, .kind = .use },
                        }, .{ .flags = .{ .is_move = true }, .payload = cp });
                    },
                    .i16, .i32 => {
                        const is16 = inst.ty == .i16;
                        var cur: VReg = undefined;
                        if (is16) {
                            const z = try vf.addVReg(self.gpa, .gp, 4);
                            const zp = try self.addCastOp(.{ .src_bytes = 2, .dst_bytes = 4 });
                            _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.zext), &.{
                                .{ .vreg = z, .kind = .def },
                                .{ .vreg = a_v, .kind = .use },
                            }, .{ .payload = zp });
                            const sw = try vf.addVReg(self.gpa, .gp, 4);
                            _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.bswap), &.{
                                .{ .vreg = sw, .kind = .def, .constraint = .{ .tied = 1 } },
                                .{ .vreg = z, .kind = .use },
                            }, .{});
                            cur = try vf.addVReg(self.gpa, .gp, 4);
                            _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.shr_imm), &.{
                                .{ .vreg = cur, .kind = .def, .constraint = .{ .tied = 1 } },
                                .{ .vreg = sw, .kind = .use },
                            }, .{ .payload = 16 });
                        } else {
                            cur = try vf.addVReg(self.gpa, .gp, 4);
                            _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.bswap), &.{
                                .{ .vreg = cur, .kind = .def, .constraint = .{ .tied = 1 } },
                                .{ .vreg = a_v, .kind = .use },
                            }, .{});
                        }
                        const stages: [3]struct { sh: u32, mask: u64 } = if (is16) .{
                            .{ .sh = 4, .mask = 0x0f0f },
                            .{ .sh = 2, .mask = 0x3333 },
                            .{ .sh = 1, .mask = 0x5555 },
                        } else .{
                            .{ .sh = 4, .mask = 0x0f0f_0f0f },
                            .{ .sh = 2, .mask = 0x3333_3333 },
                            .{ .sh = 1, .mask = 0x5555_5555 },
                        };
                        for (stages, 0..) |st, si| {
                            const mp = try self.addImm64(st.mask);
                            const hi_sh = try vf.addVReg(self.gpa, .gp, 4);
                            _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.shr_imm), &.{
                                .{ .vreg = hi_sh, .kind = .def, .constraint = .{ .tied = 1 } },
                                .{ .vreg = cur, .kind = .use },
                            }, .{ .payload = st.sh });
                            const hi = try vf.addVReg(self.gpa, .gp, 4);
                            _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.bit_and_imm), &.{
                                .{ .vreg = hi, .kind = .def, .constraint = .{ .tied = 1 } },
                                .{ .vreg = hi_sh, .kind = .use },
                            }, .{ .payload = mp });

                            const lo_m = try vf.addVReg(self.gpa, .gp, 4);
                            _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.bit_and_imm), &.{
                                .{ .vreg = lo_m, .kind = .def, .constraint = .{ .tied = 1 } },
                                .{ .vreg = cur, .kind = .use },
                            }, .{ .payload = mp });
                            const lo = try vf.addVReg(self.gpa, .gp, 4);
                            if (st.sh == 1) {
                                _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.lea_add), &.{
                                    .{ .vreg = lo, .kind = .def },
                                    .{ .vreg = lo_m, .kind = .use },
                                    .{ .vreg = lo_m, .kind = .use },
                                }, .{});
                            } else {
                                _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.shl_imm), &.{
                                    .{ .vreg = lo, .kind = .def, .constraint = .{ .tied = 1 } },
                                    .{ .vreg = lo_m, .kind = .use },
                                }, .{ .payload = st.sh });
                            }

                            const next = if (!is16 and si == 2) dst else try vf.addVReg(self.gpa, .gp, 4);
                            _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.bit_or), &.{
                                .{ .vreg = next, .kind = .def, .constraint = .{ .tied = 1 } },
                                .{ .vreg = hi, .kind = .use },
                                .{ .vreg = lo, .kind = .use },
                            }, .{});
                            cur = next;
                        }
                        if (is16) {
                            const cp = try self.addCastOp(.{ .src_bytes = 4, .dst_bytes = 2 });
                            _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.trunc), &.{
                                .{ .vreg = dst, .kind = .def },
                                .{ .vreg = cur, .kind = .use },
                            }, .{ .flags = .{ .is_move = true }, .payload = cp });
                        }
                    },
                    .i64 => {
                        var cur = try vf.addVReg(self.gpa, .gp, 8);
                        _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.bswap), &.{
                            .{ .vreg = cur, .kind = .def, .constraint = .{ .tied = 1 } },
                            .{ .vreg = a_v, .kind = .use },
                        }, .{});
                        const stages = [_]struct { sh: u32, mask: u64 }{
                            .{ .sh = 4, .mask = 0x0f0f_0f0f_0f0f_0f0f },
                            .{ .sh = 2, .mask = 0x3333_3333_3333_3333 },
                            .{ .sh = 1, .mask = 0x5555_5555_5555_5555 },
                        };
                        for (stages, 0..) |st, si| {
                            const mask_v = try vf.addVReg(self.gpa, .gp, 8);
                            const mp = try self.addImm64(st.mask);
                            _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.mov_imm), &.{
                                .{ .vreg = mask_v, .kind = .def },
                            }, .{ .flags = .{ .is_remat = true }, .payload = mp });

                            const hi_sh = try vf.addVReg(self.gpa, .gp, 8);
                            _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.shr_imm), &.{
                                .{ .vreg = hi_sh, .kind = .def, .constraint = .{ .tied = 1 } },
                                .{ .vreg = cur, .kind = .use },
                            }, .{ .payload = st.sh });
                            const hi = try vf.addVReg(self.gpa, .gp, 8);
                            _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.bit_and), &.{
                                .{ .vreg = hi, .kind = .def, .constraint = .{ .tied = 1 } },
                                .{ .vreg = hi_sh, .kind = .use },
                                .{ .vreg = mask_v, .kind = .use },
                            }, .{});

                            const lo_m = try vf.addVReg(self.gpa, .gp, 8);
                            _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.bit_and), &.{
                                .{ .vreg = lo_m, .kind = .def, .constraint = .{ .tied = 1 } },
                                .{ .vreg = cur, .kind = .use },
                                .{ .vreg = mask_v, .kind = .use },
                            }, .{});
                            const lo = try vf.addVReg(self.gpa, .gp, 8);
                            if (st.sh == 1) {
                                _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.lea_add), &.{
                                    .{ .vreg = lo, .kind = .def },
                                    .{ .vreg = lo_m, .kind = .use },
                                    .{ .vreg = lo_m, .kind = .use },
                                }, .{});
                            } else {
                                _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.shl_imm), &.{
                                    .{ .vreg = lo, .kind = .def, .constraint = .{ .tied = 1 } },
                                    .{ .vreg = lo_m, .kind = .use },
                                }, .{ .payload = st.sh });
                            }

                            const next = if (si == 2) dst else try vf.addVReg(self.gpa, .gp, 8);
                            _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.bit_or), &.{
                                .{ .vreg = next, .kind = .def, .constraint = .{ .tied = 1 } },
                                .{ .vreg = hi, .kind = .use },
                                .{ .vreg = lo, .kind = .use },
                            }, .{});
                            cur = next;
                        }
                    },
                    else => return error.Unsupported,
                }
            },
            .clz => {
                if (inst.ty != .i32 and inst.ty != .i64) return error.Unsupported;
                const dst = self.vregOf(iid);
                const a_v = self.vregOf(inst.data.un.a);
                const op: X86Op = if (self.opts.has_lzcnt) .clz else .clz_bsr;
                _ = try vf.appendInst(self.gpa, mb, @backingInt(op), &.{
                    .{ .vreg = dst, .kind = .def },
                    .{ .vreg = a_v, .kind = .use },
                }, .{});
            },
            .ctz => {
                if (inst.ty != .i32 and inst.ty != .i64) return error.Unsupported;
                const dst = self.vregOf(iid);
                const a_v = self.vregOf(inst.data.un.a);
                const op: X86Op = if (self.opts.has_bmi) .ctz else .ctz_bsf;
                _ = try vf.appendInst(self.gpa, mb, @backingInt(op), &.{
                    .{ .vreg = dst, .kind = .def },
                    .{ .vreg = a_v, .kind = .use },
                }, .{});
            },
            .popcnt => {
                if (!self.opts.has_popcnt) return error.Unsupported;
                if (inst.ty != .i32 and inst.ty != .i64) return error.Unsupported;
                const dst = self.vregOf(iid);
                const a_v = self.vregOf(inst.data.un.a);
                _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.popcnt), &.{
                    .{ .vreg = dst, .kind = .def },
                    .{ .vreg = a_v, .kind = .use },
                }, .{});
            },
            .zext, .sext, .trunc => {
                const dst = self.vregOf(iid);
                const src_inst = self.func.instConst(inst.data.un.a);
                if ((inst.op == .zext or inst.op == .sext) and self.fused_zext_load[inst.data.un.a.index()]) {
                    // Load of i8/i16/i32 zero- or sign-extends directly into 32/64-bit GP dst!
                    try self.lowerLoadIntoSigned(mb, dst, src_inst, inst.op == .sext);
                    return;
                }
                const src_ty = src_inst.ty;
                const src_bs = scalarByteSize(src_ty) orelse return error.Unsupported;
                const dst_bs = scalarByteSize(inst.ty) orelse return error.Unsupported;
                const a_v = self.vregOf(inst.data.un.a);
                // On x86_64, GP loads of i8/i16/i32 (`movzbl`/`movzwl`/`movl`) and their
                // spill reloads (`load_spill`) always zero-extend all 64 bits of the GP register,
                // and `move_reg` copies all 64 bits. Thus widening a non-fused i8/i16/i32 load
                // needs no `movzx`; emit a coalescable 64-bit identity move (`.trunc` 8->8,
                // `is_move = true`) so regalloc eliminates the instruction entirely when coalesced.
                if (inst.op == .zext and src_inst.op == .load and
                    (src_ty == .i8 or src_ty == .i16 or src_ty == .i32) and
                    !isUnextLoadRip(self.func, src_inst, self.opts))
                {
                    const payload = try self.addCastOp(.{ .src_bytes = 8, .dst_bytes = 8 });
                    _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.trunc), &.{
                        .{ .vreg = dst, .kind = .def },
                        .{ .vreg = a_v, .kind = .use },
                    }, .{ .flags = .{ .is_move = true }, .payload = payload });
                    return;
                }
                if (inst.op == .sext and src_ty == .i1) return error.Unsupported;
                const elidable_zext32 = inst.op == .zext and src_bs == 4 and dst_bs == 8 and
                    isGuaranteedZeroExt32(self.func, inst.data.un.a, self.opts);
                const elidable_zext_narrow = inst.op == .zext and (src_ty == .i8 or src_ty == .i16) and
                    isGuaranteedZeroExt64(self.func, self.cfg, inst.data.un.a, self.opts);
                const elidable_trunc32 = inst.op == .trunc and src_bs == 8 and dst_bs == 4 and
                    isUpper32Zero64(self.func, inst.data.un.a, self.opts, 4);
                const payload = try self.addCastOp(.{
                    .src_bytes = src_bs,
                    .dst_bytes = dst_bs,
                    .signed = inst.op == .sext,
                    .src_zero_ext_32 = elidable_zext32 or elidable_trunc32,
                    .src_zero_ext_narrow = elidable_zext_narrow,
                });
                const op: X86Op = switch (inst.op) {
                    .zext => .zext,
                    .sext => .sext,
                    .trunc => if (inst.ty == .i1) .trunc_i1 else .trunc,
                    else => unreachable,
                };
                // Narrow GP truncations to 1B/2B (not `.i1`), and 4B truncations whose source is
                // already proven upper-32-zero, emit ZERO instructions when `dst == src`; mark
                // `is_move = true` so regalloc coalesces them away!
                const coalescable_trunc = inst.op == .trunc and inst.ty != .i1 and
                    (dst_bs == 1 or dst_bs == 2 or elidable_trunc32);
                _ = try vf.appendInst(self.gpa, mb, @backingInt(op), &.{
                    .{ .vreg = dst, .kind = .def },
                    .{ .vreg = a_v, .kind = .use },
                }, .{ .flags = .{ .is_move = elidable_zext32 or elidable_zext_narrow or coalescable_trunc }, .payload = payload });
            },
            .ptr_to_int, .int_to_ptr => {
                const dst = self.vregOf(iid);
                if (inst.op == .int_to_ptr) {
                    const src = self.func.instConst(inst.data.un.a);
                    if (src.op == .iconst) {
                        const payload = try self.addImm64(src.data.imm64);
                        const imm_s: i64 = @bitCast(src.data.imm64);
                        const is_movabs = src.data.imm64 > std.math.maxInt(u32) and (imm_s < std.math.minInt(i32) or imm_s >= 0);
                        _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.mov_imm), &.{
                            .{ .vreg = dst, .kind = .def },
                        }, .{
                            .flags = .{ .is_remat = true, .is_hoistable = is_movabs },
                            .payload = payload,
                        });
                        return;
                    }
                }
                const a_v = self.vregOf(inst.data.un.a);
                // Already aliased directly to source VReg in pre-allocation -> zero VInst!
                if (dst == a_v) return;
                // 64-bit identity move (coalesced by regalloc!).
                const payload = try self.addCastOp(.{ .src_bytes = 8, .dst_bytes = 8 });
                _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.trunc), &.{
                    .{ .vreg = dst, .kind = .def },
                    .{ .vreg = a_v, .kind = .use },
                }, .{ .flags = .{ .is_move = true }, .payload = payload });
            },
            .bitcast => {
                const dst = self.vregOf(iid);
                const src_ty = self.func.instConst(inst.data.un.a).ty;
                const src_rc = scalarRegClass(src_ty) orelse return error.Unsupported;
                const dst_rc = scalarRegClass(inst.ty) orelse return error.Unsupported;
                const bs = scalarByteSize(inst.ty) orelse return error.Unsupported;
                const a_v = self.vregOf(inst.data.un.a);
                const payload = try self.addCastOp(.{ .src_bytes = bs, .dst_bytes = bs });
                const op: X86Op = if (src_rc == .gp and dst_rc == .fp)
                    .bitcast_gp_to_fp
                else if (src_rc == .fp and dst_rc == .gp)
                    .bitcast_fp_to_gp
                else if (src_rc == .gp and dst_rc == .gp)
                    .trunc
                else
                    return error.Unsupported;
                _ = try vf.appendInst(self.gpa, mb, @backingInt(op), &.{
                    .{ .vreg = dst, .kind = .def },
                    .{ .vreg = a_v, .kind = .use },
                }, .{ .payload = payload });
            },
            .int_to_float_s, .int_to_float_u => {
                const dst = self.vregOf(iid);
                const src_ty = self.func.instConst(inst.data.un.a).ty;
                const src_bs = scalarByteSize(src_ty) orelse return error.Unsupported;
                const dst_bs = scalarByteSize(inst.ty) orelse return error.Unsupported;
                const a_v = self.vregOf(inst.data.un.a);
                const payload = try self.addCastOp(.{
                    .src_bytes = src_bs,
                    .dst_bytes = dst_bs,
                    .signed = inst.op == .int_to_float_s,
                });
                const op: X86Op = if (inst.op == .int_to_float_s) .int_to_float_s else .int_to_float_u;
                _ = try vf.appendInst(self.gpa, mb, @backingInt(op), &.{
                    .{ .vreg = dst, .kind = .def },
                    .{ .vreg = a_v, .kind = .use },
                }, .{ .payload = payload });
            },
            .float_to_int_s, .float_to_int_u => {
                const dst = self.vregOf(iid);
                const src_ty = self.func.instConst(inst.data.un.a).ty;
                const src_bs = scalarByteSize(src_ty) orelse return error.Unsupported;
                const dst_bs = scalarByteSize(inst.ty) orelse return error.Unsupported;
                const a_v = self.vregOf(inst.data.un.a);
                const payload = try self.addCastOp(.{
                    .src_bytes = src_bs,
                    .dst_bytes = dst_bs,
                    .signed = inst.op == .float_to_int_s,
                });
                const op: X86Op = if (inst.op == .float_to_int_s) .float_to_int_s else .float_to_int_u;
                // `float_to_int_u` -> `i64` uses reserved scratch `xmm15` for the 2^63 threshold/subtract;
                // declaring `.clobbers_fp` ensures Win64 shrink-wrapping never places it in frameless `F`
                // before callee-saved `xmm15` is saved in the prologue.
                const clobbers_fp: u64 = if (inst.op == .float_to_int_u and dst_bs == 8) xtarget.fp.xmm15.mask() else 0;
                _ = try vf.appendInst(self.gpa, mb, @backingInt(op), &.{
                    .{ .vreg = dst, .kind = .def },
                    .{ .vreg = a_v, .kind = .use },
                }, .{ .payload = payload, .clobbers_fp = clobbers_fp });
            },
            .float_cast => {
                const dst = self.vregOf(iid);
                const src_ty = self.func.instConst(inst.data.un.a).ty;
                const src_bs = scalarByteSize(src_ty) orelse return error.Unsupported;
                const dst_bs = scalarByteSize(inst.ty) orelse return error.Unsupported;
                const a_v = self.vregOf(inst.data.un.a);
                const payload = try self.addCastOp(.{ .src_bytes = src_bs, .dst_bytes = dst_bs });
                _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.float_cast), &.{
                    .{ .vreg = dst, .kind = .def },
                    .{ .vreg = a_v, .kind = .use },
                }, .{ .payload = payload });
            },
            .fadd, .fsub, .fmul, .fdiv => {
                const dst = self.vregOf(iid);
                const a_v = self.vregOf(inst.data.bin.a);
                const b_v = self.vregOf(inst.data.bin.b);
                const op: X86Op = switch (inst.op) {
                    .fadd => .fadd,
                    .fsub => .fsub,
                    .fmul => .fmul,
                    .fdiv => .fdiv,
                    else => unreachable,
                };
                const def_constraint: mach.RegConstraint = if (self.opts.has_avx) .any else .{ .tied = 1 };
                _ = try vf.appendInst(self.gpa, mb, @backingInt(op), &.{
                    .{ .vreg = dst, .kind = .def, .constraint = def_constraint },
                    .{ .vreg = a_v, .kind = .use },
                    .{ .vreg = b_v, .kind = .use },
                }, .{});
            },
            .fmin, .fmax => {
                // IEEE-754 minimumNumber/maximumNumber (`@min`/`@max` on scalar `f32`/`f64`).
                // Pinning `dst` as `.early_def` guarantees `dst != a` and `dst != b` (even when
                // `a == b`), so `emit_mir` can write raw `(v)min/max` into `dst` without
                // clobbering either operand before the equal-zero / NaN disambiguation path.
                if (inst.ty != .f32 and inst.ty != .f64) return error.Unsupported;
                const dst = self.vregOf(iid);
                const a_v = self.vregOf(inst.data.bin.a);
                const b_v = self.vregOf(inst.data.bin.b);
                const op: X86Op = if (inst.op == .fmin) .fmin_num else .fmax_num;
                _ = try vf.appendInst(self.gpa, mb, @backingInt(op), &.{
                    .{ .vreg = dst, .kind = .early_def },
                    .{ .vreg = a_v, .kind = .use },
                    .{ .vreg = b_v, .kind = .use },
                }, .{});
            },
            .fma => {
                if (!self.opts.has_fma or (inst.ty != .f32 and inst.ty != .f64)) return error.Unsupported;
                const elem: ir.VecElem = if (inst.ty == .f32) .f32 else .f64;
                try self.lowerFmaCommon(cur_bid, mb, blk, inst_idx, iid, inst.ty, elem, inst.data.fma.a, inst.data.fma.b, inst.data.fma.c, false);
            },
            .f16_to_f32 => {
                // F16C conversion (`vmovd` + `vcvtph2ps`) uses VEX encodings requiring AVX.
                if (!self.opts.has_f16c or !self.opts.has_avx) return error.Unsupported;
                const dst = self.vregOf(iid);
                const a_v = self.vregOf(inst.data.un.a);
                _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.f16_to_f32), &.{
                    .{ .vreg = dst, .kind = .def },
                    .{ .vreg = a_v, .kind = .use },
                }, .{ .clobbers_gp = xtarget.gp.r10.mask() });
            },
            .f32_to_f16 => {
                // F16C conversion (`vcvtps2ph` + `vpextrw`) uses VEX encodings requiring AVX.
                if (!self.opts.has_f16c or !self.opts.has_avx) return error.Unsupported;
                const dst = self.vregOf(iid);
                const a_v = self.vregOf(inst.data.un.a);
                _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.f32_to_f16), &.{
                    .{ .vreg = dst, .kind = .def },
                    .{ .vreg = a_v, .kind = .use },
                }, .{ .clobbers_fp = xtarget.fp.xmm15.mask() });
            },
            .fexp, .float_to_f16, .a64_crc32, .vdot, .gpu_pack_f16x2, .gpu_pk_fma_f16, .gpu_mma, .gpu_mma_extract, .gpu_cp_async, .gpu_cp_async_ctl, .gpu_ldmatrix, .gpu_ldmatrix_extract => return error.Unsupported,
            .ffloor, .fceil, .ftrunc, .fround_even => {
                // SSE4.1/AVX single-instruction scalar rounding (`(v)roundss/sd`); fails closed
                // cleanly on baseline SSE2 targets without SSE4.1.
                if (!self.opts.has_sse4_1 and !self.opts.has_avx) return error.Unsupported;
                if (inst.ty != .f32 and inst.ty != .f64) return error.Unsupported;
                const dst = self.vregOf(iid);
                const a_v = self.vregOf(inst.data.un.a);
                // x86_64 RoundMode imm8: suppress precision exception (bit 3 = 0x8) | direction:
                // nearest-even = 0x8, floor/down = 0x9, ceil/up = 0xA, trunc/zero = 0xB.
                const round_imm: u32 = switch (inst.op) {
                    .fround_even => 0x8,
                    .ffloor => 0x9,
                    .fceil => 0xA,
                    .ftrunc => 0xB,
                    else => unreachable,
                };
                _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.fround), &.{
                    .{ .vreg = dst, .kind = .def },
                    .{ .vreg = a_v, .kind = .use },
                }, .{ .payload = round_imm });
            },
            .fneg, .fabs, .fsqrt => {
                const dst = self.vregOf(iid);
                const a_v = self.vregOf(inst.data.un.a);
                if (inst.op == .fsqrt) {
                    _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.fsqrt), &.{
                        .{ .vreg = dst, .kind = .def },
                        .{ .vreg = a_v, .kind = .use },
                    }, .{});
                } else {
                    const op: X86Op = if (inst.op == .fneg) .fneg else .fabs;
                    const def_constraint: mach.RegConstraint = if (self.opts.has_avx) .any else .{ .tied = 1 };
                    _ = try vf.appendInst(self.gpa, mb, @backingInt(op), &.{
                        .{ .vreg = dst, .kind = .def, .constraint = def_constraint },
                        .{ .vreg = a_v, .kind = .use },
                    }, .{ .clobbers_fp = xtarget.fp.xmm15.mask() });
                }
            },
            .icmp => {
                const dst = self.vregOf(iid);
                if (matchBitTestBranch(self.func, inst, self.use_counts, self.gp_alu_fused_mem)) |btb| {
                    const payload = try self.addCmpOp(.{
                        .is_fp = false,
                        .icond = btb.cond,
                        .byte_size = btb.byte_size,
                        .imm32 = btb.imm32,
                        .is_sign_bit = btb.is_sign_bit,
                    });
                    _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.test_imm_setcc), &.{
                        .{ .vreg = dst, .kind = .def },
                        .{ .vreg = self.vregOf(btb.src), .kind = .use },
                    }, .{ .payload = payload });
                } else if (matchVptestCmp(self.func, inst, self.use_counts, self.opts)) |vp| {
                    _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.vptest_setcc), &.{
                        .{ .vreg = dst, .kind = .def },
                        .{ .vreg = self.vregOf(vp.vec_id), .kind = .use },
                    }, .{ .payload = @backingInt(vp.cond) });
                } else if (matchAsciiVreduceCmp(self.func, inst, self.opts)) |am| {
                    const mask_vr = try vf.addVReg(self.gpa, .gp, 4);
                    _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.vmovemask), &.{
                        .{ .vreg = mask_vr, .kind = .def },
                        .{ .vreg = self.vregOf(am.vec_id), .kind = .use },
                    }, .{});
                    const payload = try self.addCmpOp(.{
                        .is_fp = false,
                        .icond = am.cond,
                        .byte_size = 4,
                        .imm32 = 0,
                    });
                    _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.icmp_imm), &.{
                        .{ .vreg = dst, .kind = .def },
                        .{ .vreg = mask_vr, .kind = .use },
                    }, .{ .payload = payload });
                } else {
                    const lhs_ty = self.func.instConst(inst.data.icmp.a).ty;
                    const bs = scalarByteSize(lhs_ty) orelse return error.Unsupported;
                    if (self.constI32(inst.data.icmp.b, bs)) |imm| {
                        const a_v = self.vregOf(inst.data.icmp.a);
                        const payload = try self.addCmpOp(.{
                            .is_fp = false,
                            .icond = inst.data.icmp.cond,
                            .byte_size = bs,
                            .imm32 = imm,
                        });
                        _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.icmp_imm), &.{
                            .{ .vreg = dst, .kind = .def },
                            .{ .vreg = a_v, .kind = .use },
                        }, .{ .payload = payload });
                    } else if (self.constI32(inst.data.icmp.a, bs)) |imm| {
                        const b_v = self.vregOf(inst.data.icmp.b);
                        const payload = try self.addCmpOp(.{
                            .is_fp = false,
                            .icond = inst.data.icmp.cond.swap(),
                            .byte_size = bs,
                            .imm32 = imm,
                        });
                        _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.icmp_imm), &.{
                            .{ .vreg = dst, .kind = .def },
                            .{ .vreg = b_v, .kind = .use },
                        }, .{ .payload = payload });
                    } else {
                        const a_v = self.vregOf(inst.data.icmp.a);
                        const b_v = self.vregOf(inst.data.icmp.b);
                        const payload = try self.addCmpOp(.{
                            .is_fp = false,
                            .icond = inst.data.icmp.cond,
                            .byte_size = bs,
                        });
                        _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.icmp), &.{
                            .{ .vreg = dst, .kind = .def },
                            .{ .vreg = a_v, .kind = .use },
                            .{ .vreg = b_v, .kind = .use },
                        }, .{ .payload = payload });
                    }
                }
            },
            .fcmp => {
                const dst = self.vregOf(iid);
                const lhs_ty = self.func.instConst(inst.data.fcmp.a).ty;
                const bs = scalarByteSize(lhs_ty) orelse return error.Unsupported;
                const a_v = self.vregOf(inst.data.fcmp.a);
                const b_v = self.vregOf(inst.data.fcmp.b);
                const payload = try self.addCmpOp(.{
                    .is_fp = true,
                    .fcond = inst.data.fcmp.cond,
                    .byte_size = bs,
                });
                _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.fcmp), &.{
                    .{ .vreg = dst, .kind = .def },
                    .{ .vreg = a_v, .kind = .use },
                    .{ .vreg = b_v, .kind = .use },
                }, .{ .payload = payload });
            },
            .select => {
                const dst = self.vregOf(iid);
                const cond_id = inst.data.select.cond;
                // Check branchless `neg x; sbb dst, dst` / `cmp x, y/imm; sbb dst, dst` BEFORE
                // calling `vregOf` on `t` / `f`, because `DemandHelper` leaves constant `-1`/`0`
                // arms dead and unallocated!
                if (matchSbbMaskSelect(self.func, inst, self.fused_cmp)) |sm| {
                    switch (sm.kind) {
                        .neg_sbb => {
                            _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.neg_sbb_mask), &.{
                                .{ .vreg = dst, .kind = .def, .constraint = .{ .tied = 1 } },
                                .{ .vreg = self.vregOf(sm.x), .kind = .use },
                            }, .{ .payload = sm.cmp_bs });
                        },
                        .cmp_sbb => {
                            const payload = try self.addCmpOp(.{
                                .is_fp = false,
                                .icond = .ult,
                                .byte_size = sm.cmp_bs,
                            });
                            _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.cmp_sbb_mask), &.{
                                .{ .vreg = dst, .kind = .def },
                                .{ .vreg = self.vregOf(sm.x), .kind = .use },
                                .{ .vreg = self.vregOf(sm.y), .kind = .use },
                            }, .{ .payload = payload });
                        },
                        .cmp_imm_sbb => {
                            const payload = try self.addCmpOp(.{
                                .is_fp = false,
                                .icond = .ult,
                                .byte_size = sm.cmp_bs,
                                .imm32 = sm.imm32,
                            });
                            _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.cmp_imm_sbb_mask), &.{
                                .{ .vreg = dst, .kind = .def },
                                .{ .vreg = self.vregOf(sm.x), .kind = .use },
                            }, .{ .payload = payload });
                        },
                    }
                    return;
                }
                const t_v = self.vregOf(inst.data.select.t);
                const f_v = self.vregOf(inst.data.select.f);
                const rc = scalarRegClass(inst.ty) orelse return error.Unsupported;
                if (rc == .gp) {
                    if (self.fused_cmp[cond_id.index()]) {
                        const ci = self.func.instConst(cond_id);
                        assert(ci.op == .icmp);
                        if (matchBitTestBranch(self.func, ci, self.use_counts, self.gp_alu_fused_mem)) |btb| {
                            const payload = try self.addCmpOp(.{
                                .is_fp = false,
                                .icond = btb.cond,
                                .byte_size = btb.byte_size,
                                .imm32 = btb.imm32,
                                .is_sign_bit = btb.is_sign_bit,
                            });
                            _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.test_imm_select_gp), &.{
                                .{ .vreg = dst, .kind = .def, .constraint = .{ .tied = 2 } },
                                .{ .vreg = t_v, .kind = .use },
                                .{ .vreg = f_v, .kind = .use },
                                .{ .vreg = self.vregOf(btb.src), .kind = .use },
                            }, .{ .payload = payload });
                        } else if (matchAsciiVreduceCmp(self.func, ci, self.opts)) |am| {
                            const mask_vr = try vf.addVReg(self.gpa, .gp, 4);
                            _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.vmovemask), &.{
                                .{ .vreg = mask_vr, .kind = .def },
                                .{ .vreg = self.vregOf(am.vec_id), .kind = .use },
                            }, .{});
                            const payload = try self.addCmpOp(.{
                                .is_fp = false,
                                .icond = am.cond,
                                .byte_size = 4,
                                .imm32 = 0,
                            });
                            _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.cmp_imm_select_gp), &.{
                                .{ .vreg = dst, .kind = .def, .constraint = .{ .tied = 2 } },
                                .{ .vreg = t_v, .kind = .use },
                                .{ .vreg = f_v, .kind = .use },
                                .{ .vreg = mask_vr, .kind = .use },
                            }, .{ .payload = payload });
                        } else {
                            const lhs_ty = self.func.instConst(ci.data.icmp.a).ty;
                            const bs = scalarByteSize(lhs_ty) orelse return error.Unsupported;
                            if (self.constI32(ci.data.icmp.b, bs)) |imm| {
                                const a_v = self.vregOf(ci.data.icmp.a);
                                const payload = try self.addCmpOp(.{
                                    .is_fp = false,
                                    .icond = ci.data.icmp.cond,
                                    .byte_size = bs,
                                    .imm32 = imm,
                                });
                                _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.cmp_imm_select_gp), &.{
                                    .{ .vreg = dst, .kind = .def, .constraint = .{ .tied = 2 } },
                                    .{ .vreg = t_v, .kind = .use },
                                    .{ .vreg = f_v, .kind = .use },
                                    .{ .vreg = a_v, .kind = .use },
                                }, .{ .payload = payload });
                            } else if (self.constI32(ci.data.icmp.a, bs)) |imm| {
                                const b_v = self.vregOf(ci.data.icmp.b);
                                const payload = try self.addCmpOp(.{
                                    .is_fp = false,
                                    .icond = ci.data.icmp.cond.swap(),
                                    .byte_size = bs,
                                    .imm32 = imm,
                                });
                                _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.cmp_imm_select_gp), &.{
                                    .{ .vreg = dst, .kind = .def, .constraint = .{ .tied = 2 } },
                                    .{ .vreg = t_v, .kind = .use },
                                    .{ .vreg = f_v, .kind = .use },
                                    .{ .vreg = b_v, .kind = .use },
                                }, .{ .payload = payload });
                            } else {
                                const a_v = self.vregOf(ci.data.icmp.a);
                                const b_v = self.vregOf(ci.data.icmp.b);
                                const payload = try self.addCmpOp(.{
                                    .is_fp = false,
                                    .icond = ci.data.icmp.cond,
                                    .byte_size = bs,
                                });
                                _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.cmp_select_gp), &.{
                                    .{ .vreg = dst, .kind = .def, .constraint = .{ .tied = 2 } },
                                    .{ .vreg = t_v, .kind = .use },
                                    .{ .vreg = f_v, .kind = .use },
                                    .{ .vreg = a_v, .kind = .use },
                                    .{ .vreg = b_v, .kind = .use },
                                }, .{ .payload = payload });
                            }
                        }
                    } else {
                        const c_v = self.vregOf(cond_id);
                        // def0 tied to f_v (op[3]); cmovne dst, t_v!
                        _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.select_gp), &.{
                            .{ .vreg = dst, .kind = .def, .constraint = .{ .tied = 3 } },
                            .{ .vreg = c_v, .kind = .use },
                            .{ .vreg = t_v, .kind = .use },
                            .{ .vreg = f_v, .kind = .use },
                        }, .{});
                    }
                } else {
                    if (matchFpMinMaxSelect(self.func, inst)) |mm| {
                        const s1_v = self.vregOf(mm.src1);
                        const s2_v = self.vregOf(mm.src2);
                        // SSE2 `minss/maxss/minsd/maxsd dst, src2` computes `dst = (dst </> src2) ? dst : src2`
                        // (so `dst` MUST tie to `src1`); AVX `vminss/vmaxss/...` is 3-addr non-destructive.
                        const def_constraint: mach.RegConstraint = if (self.opts.has_avx) .any else .{ .tied = 1 };
                        _ = try vf.appendInst(self.gpa, mb, @backingInt(mm.op), &.{
                            .{ .vreg = dst, .kind = .def, .constraint = def_constraint },
                            .{ .vreg = s1_v, .kind = .use },
                            .{ .vreg = s2_v, .kind = .use },
                        }, .{});
                    } else {
                        const c_v = self.vregOf(cond_id);
                        // def0 tied to t_v (op[2]); test c; jnz done; movsd dst, f_v
                        _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.select_fp), &.{
                            .{ .vreg = dst, .kind = .def, .constraint = .{ .tied = 2 } },
                            .{ .vreg = c_v, .kind = .use },
                            .{ .vreg = t_v, .kind = .use },
                            .{ .vreg = f_v, .kind = .use },
                        }, .{});
                    }
                }
            },
            .call, .call_indirect => {
                const is_indirect = inst.op == .call_indirect;
                const is_extern_sym = !is_indirect and inst.data.call.sym_kind == .extern_sym;
                if (!is_indirect and inst.data.call.sym_kind != .nav and !is_extern_sym) return error.Unsupported;
                if (is_extern_sym and inst.data.call.sym_id >= self.func.extern_syms.items.len) return error.Unsupported;
                const raw_args = self.func.extraInsts(inst.data.call.args);
                if (is_indirect and raw_args.len == 0) return error.Unsupported;

                var ops: std.ArrayListUnmanaged(Operand) = .empty;
                defer ops.deinit(self.gpa);

                var gp_ret_i: usize = 0;
                var fp_ret_i: usize = 0;
                if (inst.ty != .void) {
                    if (ret2_id != null and inst.ty.isVector()) return error.Unsupported;
                    const ret_rc = scalarRegClass(inst.ty) orelse return error.Unsupported;
                    const ret_reg = if (ret_rc == .gp) blk: {
                        const r = xtarget.auto_int_return_regs[gp_ret_i];
                        gp_ret_i += 1;
                        break :blk r;
                    } else blk: {
                        const r = xtarget.auto_sse_return_regs[fp_ret_i];
                        fp_ret_i += 1;
                        break :blk r;
                    };
                    try ops.append(self.gpa, .{
                        .vreg = self.vregOf(iid),
                        .kind = .def,
                        .constraint = .{ .fixed = ret_reg },
                    });
                }
                if (ret2_id) |r2| {
                    const r2_ty = self.func.instConst(r2).ty;
                    if (r2_ty.isVector()) return error.Unsupported;
                    const r2_rc = scalarRegClass(r2_ty) orelse return error.Unsupported;
                    const r2_reg = if (r2_rc == .gp) blk: {
                        const r = xtarget.auto_int_return_regs[gp_ret_i];
                        gp_ret_i += 1;
                        break :blk r;
                    } else blk: {
                        const r = xtarget.auto_sse_return_regs[fp_ret_i];
                        fp_ret_i += 1;
                        break :blk r;
                    };
                    try ops.append(self.gpa, .{
                        .vreg = self.vregOf(r2),
                        .kind = .def,
                        .constraint = .{ .fixed = r2_reg },
                    });
                }

                var fused_call_mem_idx: ?u32 = null;
                if (is_indirect and self.call_mem_ld[iid.index()] == raw_args[0]) {
                    const ld = self.func.instConst(raw_args[0]);
                    const addr = matchMemAddr(self.func, ld.data.load.ptr, ld.data.load.off, self.use_counts);
                    var mem_op: MemOp = .{ .byte_size = 8 };
                    switch (addr) {
                        .reg => |r| {
                            mem_op.disp = ld.data.load.off;
                            try ops.append(self.gpa, .{ .vreg = self.vregOf(r), .kind = .use });
                        },
                        .reg_disp => |rd| {
                            mem_op.disp = rd.disp;
                            try ops.append(self.gpa, .{ .vreg = self.vregOf(rd.base), .kind = .use });
                        },
                        .sib => |s| {
                            mem_op.disp = s.disp;
                            mem_op.scale = s.scale;
                            mem_op.is_fp = true; // marks SIB addressing for `call_indirect_mem`
                            try ops.append(self.gpa, .{ .vreg = self.vregOf(s.base), .kind = .use });
                            try ops.append(self.gpa, .{ .vreg = self.vregOf(s.index), .kind = .use });
                        },
                        .stack, .stack_sib => unreachable,
                    }
                    fused_call_mem_idx = try self.addMemOp(mem_op);
                } else if (is_indirect) {
                    try ops.append(self.gpa, .{
                        .vreg = self.vregOf(raw_args[0]),
                        .kind = .use,
                    });
                }
                const is_sysv_call = inst.data.call.cc == @backingInt(std.builtin.CallingConvention.Tag.x86_64_sysv);
                const is_win64_call = inst.data.call.cc == @backingInt(std.builtin.CallingConvention.Tag.x86_64_win);
                const sysv_varargs = inst.data.call.sysv_varargs_fp_count;
                if (sysv_varargs != .none) {
                    if (!is_sysv_call or sysv_varargs.count().? > 8) return error.Unsupported;
                }
                const call_args = if (is_indirect) raw_args[1..] else raw_args;
                const call_int_regs: []const mach.PhysReg = if (is_sysv_call)
                    &xtarget.sysv_int_param_regs
                else if (is_win64_call)
                    &xtarget.win64_int_param_regs
                else if (self.opts.use_sysv_auto_regs)
                    (if (self.opts.any_error_tracing) xtarget.auto_int_param_regs_kernel[0..7] else &xtarget.auto_int_param_regs_kernel)
                else if (self.opts.any_error_tracing)
                    xtarget.auto_int_param_regs[0..7]
                else
                    &xtarget.auto_int_param_regs;
                var gp_i: usize = 0;
                var fp_i: usize = 0;
                var win64_pos: usize = 0;
                for (call_args) |arg_id| {
                    const arg_ty = self.func.instConst(arg_id).ty;
                    const arg_rc = scalarRegClass(arg_ty) orelse return error.Unsupported;
                    const preg = if (is_win64_call) blk: {
                        if (win64_pos >= 4) return error.Unsupported;
                        const r = switch (arg_rc) {
                            .gp => xtarget.win64_int_param_regs[win64_pos],
                            .fp => xtarget.win64_fp_param_regs[win64_pos],
                        };
                        win64_pos += 1;
                        break :blk r;
                    } else switch (arg_rc) {
                        .gp => blk: {
                            if (gp_i >= call_int_regs.len) return error.Unsupported;
                            const r = call_int_regs[gp_i];
                            gp_i += 1;
                            break :blk r;
                        },
                        .fp => blk: {
                            if (fp_i >= xtarget.auto_sse_param_regs.len) return error.Unsupported;
                            const r = xtarget.auto_sse_param_regs[fp_i];
                            fp_i += 1;
                            break :blk r;
                        },
                    };
                    try ops.append(self.gpa, .{
                        .vreg = self.vregOf(arg_id),
                        .kind = .use,
                        .constraint = .{ .fixed = preg },
                    });
                }
                // Under SysV AMD64 ABI §3.5.7, `%al` must be an upper bound (`fp_i <= fp_n <= 8`)
                // on the SSE vector registers passed; under-counting would drop variadic FP args.
                if (sysv_varargs.count()) |fp_n| {
                    if (fp_n < fp_i) return error.Unsupported;
                }

                const clobbers_gp = if (is_sysv_call)
                    xtarget.sysv_call_clobbers_gp
                else if (is_win64_call)
                    xtarget.win64_call_clobbers_gp
                else if (self.opts.use_sysv_auto_regs)
                    (if (self.opts.any_error_tracing) xtarget.auto_call_clobbers_gp_kernel_err_trace else xtarget.auto_call_clobbers_gp_kernel)
                else if (self.opts.any_error_tracing)
                    xtarget.auto_call_clobbers_gp_err_trace
                else
                    xtarget.auto_call_clobbers_gp;
                // Conservatively treat all outgoing calls (including `.x86_64_win`) as clobbering
                // `xmm0..xmm15`: upstream `CodeGen.zig` fallback Win64 callees do not preserve
                // `xmm6..xmm15`, and AVX2 upper 128-bit YMM lanes are volatile on Win64.
                // (ZestSSA `.win64` callees still strictly save/restore `xmm6..xmm15` for external callers.)
                const clobbers_fp = if (self.opts.has_avx512f and self.opts.has_avx512vl)
                    xtarget.auto_call_clobbers_fp_avx512
                else
                    xtarget.auto_call_clobbers_fp;
                self.out.has_calls = true;
                if (is_sysv_call or is_win64_call) {
                    if (self.out.outgoing_calls == .none) {
                        self.out.outgoing_calls = .c_abi_only;
                    }
                } else {
                    self.out.outgoing_calls = .includes_auto;
                }
                if (is_extern_sym and sysv_varargs != .none) return error.Unsupported;
                if (is_win64_call) {
                    self.out.min_call_stack_bytes = @max(self.out.min_call_stack_bytes, 32);
                }
                if (is_indirect) {
                    if (fused_call_mem_idx) |mem_idx| {
                        _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.call_indirect_mem), ops.items, .{
                            .flags = .{ .is_call = true },
                            .payload = encodeCallIndirectMemPayload(mem_idx, sysv_varargs),
                            .clobbers_gp = clobbers_gp,
                            .clobbers_fp = clobbers_fp,
                        });
                    } else {
                        _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.call_indirect), ops.items, .{
                            .flags = .{ .is_call = true },
                            .payload = encodeCallIndirectVarArgs(sysv_varargs),
                            .clobbers_gp = clobbers_gp,
                            .clobbers_fp = clobbers_fp,
                        });
                    }
                } else if (is_extern_sym) {
                    _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.call_extern_sym), ops.items, .{
                        .flags = .{ .is_call = true },
                        .payload = inst.data.call.sym_id,
                        .clobbers_gp = clobbers_gp,
                        .clobbers_fp = clobbers_fp,
                    });
                } else {
                    const nav_idx: u32 = @intCast(self.out.call_navs.items.len);
                    try self.out.call_navs.append(self.gpa, .{
                        .nav_id = inst.data.call.sym_id,
                        .sysv_varargs_fp_count = sysv_varargs,
                    });
                    _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.call_nav), ops.items, .{
                        .flags = .{ .is_call = true },
                        .payload = nav_idx,
                        .clobbers_gp = clobbers_gp,
                        .clobbers_fp = clobbers_fp,
                    });
                }
            },
            .call_ret2 => unreachable,
            .jmp => {
                _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.jmp), &.{}, .{
                    .flags = .{ .is_terminator = true },
                });
                try self.addEdgeFromRange(mb, inst.data.jmp.target, inst.data.jmp.args);
            },
            .br_if => {
                const cond_id = inst.data.br_if.cond;
                if (matchBitmaskBranch(self.func, cond_id)) |bt| {
                    const diff_v = self.vregOf(bt.diff);
                    const mask_v = self.vregOf(bt.mask);
                    const payload = try self.addCmpOp(.{
                        .is_fp = false,
                        .icond = .ule,
                        .byte_size = bt.byte_size,
                        .imm32 = bt.span,
                    });
                    _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.br_if_bt), &.{
                        .{ .vreg = diff_v, .kind = .use },
                        .{ .vreg = mask_v, .kind = .use },
                    }, .{
                        .flags = .{ .is_terminator = true },
                        .payload = payload,
                    });
                } else if (self.fused_cmp[cond_id.index()]) {
                    const bmi = self.br_if_mem_imm[cond_id.index()];
                    if (bmi.ld != .none) {
                        const ld = self.func.instConst(bmi.ld);
                        const direct_sym_cmp = if (!bmi.is_bit_test)
                            matchDirectSymCmpImm(self.func, ld.data.load.ptr, ld.data.load.off, bmi.byte_size, self.opts.allowDirectSymPc32())
                        else
                            null;
                        if (direct_sym_cmp) |ds| {
                            const payload = try self.addCmpOp(.{
                                .is_fp = false,
                                .icond = bmi.cond,
                                .byte_size = bmi.byte_size,
                                .disp = ds.disp,
                                .imm32 = bmi.imm32,
                                .uav_id = if (ds.sym_kind == .uav) ds.sym_id else NONE_UAV,
                                .nav_id = if (ds.sym_kind == .nav) ds.sym_id else NONE_UAV,
                            });
                            _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.br_if_cmp_rip_imm), &.{}, .{
                                .flags = .{ .is_terminator = true },
                                .payload = payload,
                            });
                        } else {
                            const mem_op: X86Op = if (bmi.is_bit_test) .br_if_test_mem_imm else .br_if_icmp_mem_imm;
                            const sib_op: X86Op = if (bmi.is_bit_test) .br_if_test_sib_imm else .br_if_icmp_sib_imm;
                            // Explicitly use `matchMemAddr` (NEVER static `.uav`/`.nav` SIB) because
                            // `cmp`/`test $imm, [mem]` has trailing immediate byte(s) after disp32.
                            switch (matchMemAddr(self.func, ld.data.load.ptr, ld.data.load.off, self.use_counts)) {
                                .stack => |st| {
                                    const payload = try self.addCmpOp(.{
                                        .slot = st.slot,
                                        .is_fp = false,
                                        .icond = bmi.cond,
                                        .byte_size = bmi.byte_size,
                                        .disp = st.disp,
                                        .imm32 = bmi.imm32,
                                    });
                                    _ = try vf.appendInst(self.gpa, mb, @backingInt(mem_op), &.{}, .{
                                        .flags = .{ .is_terminator = true },
                                        .payload = payload,
                                    });
                                },
                                .stack_sib => |s| {
                                    const payload = try self.addCmpOp(.{
                                        .slot = s.slot,
                                        .is_fp = false,
                                        .icond = bmi.cond,
                                        .byte_size = bmi.byte_size,
                                        .scale = s.scale,
                                        .disp = s.disp,
                                        .imm32 = bmi.imm32,
                                    });
                                    _ = try vf.appendInst(self.gpa, mb, @backingInt(sib_op), &.{
                                        .{ .vreg = self.vregOf(s.index), .kind = .use },
                                    }, .{
                                        .flags = .{ .is_terminator = true },
                                        .payload = payload,
                                    });
                                },
                                .sib => |s| {
                                    const payload = try self.addCmpOp(.{
                                        .is_fp = false,
                                        .icond = bmi.cond,
                                        .byte_size = bmi.byte_size,
                                        .scale = s.scale,
                                        .disp = s.disp,
                                        .imm32 = bmi.imm32,
                                    });
                                    _ = try vf.appendInst(self.gpa, mb, @backingInt(sib_op), &.{
                                        .{ .vreg = self.vregOf(s.base), .kind = .use },
                                        .{ .vreg = self.vregOf(s.index), .kind = .use },
                                    }, .{
                                        .flags = .{ .is_terminator = true },
                                        .payload = payload,
                                    });
                                },
                                .reg_disp => |rd| {
                                    const payload = try self.addCmpOp(.{
                                        .is_fp = false,
                                        .icond = bmi.cond,
                                        .byte_size = bmi.byte_size,
                                        .disp = rd.disp,
                                        .imm32 = bmi.imm32,
                                    });
                                    _ = try vf.appendInst(self.gpa, mb, @backingInt(mem_op), &.{
                                        .{ .vreg = self.vregOf(rd.base), .kind = .use },
                                    }, .{
                                        .flags = .{ .is_terminator = true },
                                        .payload = payload,
                                    });
                                },
                                .reg => |r| {
                                    const payload = try self.addCmpOp(.{
                                        .is_fp = false,
                                        .icond = bmi.cond,
                                        .byte_size = bmi.byte_size,
                                        .disp = ld.data.load.off,
                                        .imm32 = bmi.imm32,
                                    });
                                    _ = try vf.appendInst(self.gpa, mb, @backingInt(mem_op), &.{
                                        .{ .vreg = self.vregOf(r), .kind = .use },
                                    }, .{
                                        .flags = .{ .is_terminator = true },
                                        .payload = payload,
                                    });
                                },
                            }
                        }
                    } else {
                        const ci = self.func.instConst(cond_id);
                        if (ci.op == .icmp) {
                            if (matchBitTestRegBranch(self.func, ci, self.fusion)) |btr| {
                                const payload = try self.addCmpOp(.{
                                    .is_fp = false,
                                    .icond = btr.cond,
                                    .byte_size = btr.byte_size,
                                });
                                _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.br_if_bt_reg), &.{
                                    .{ .vreg = self.vregOf(btr.src), .kind = .use },
                                    .{ .vreg = self.vregOf(btr.bit_idx), .kind = .use },
                                }, .{
                                    .flags = .{ .is_terminator = true },
                                    .payload = payload,
                                });
                            } else if (matchBitTestBranch(self.func, ci, self.use_counts, self.gp_alu_fused_mem)) |btb| {
                                const payload = try self.addCmpOp(.{
                                    .is_fp = false,
                                    .is_sign_bit = btb.is_sign_bit,
                                    .icond = btb.cond,
                                    .byte_size = btb.byte_size,
                                    .imm32 = btb.imm32,
                                });
                                _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.br_if_test_imm), &.{
                                    .{ .vreg = self.vregOf(btb.src), .kind = .use },
                                }, .{
                                    .flags = .{ .is_terminator = true },
                                    .payload = payload,
                                });
                            } else if (matchBtImmBranch(self.func, ci, self.use_counts, self.gp_alu_fused_mem)) |btb| {
                                const payload = try self.addCmpOp(.{
                                    .is_fp = false,
                                    .icond = btb.cond,
                                    .byte_size = 8,
                                    .imm32 = btb.imm32,
                                });
                                _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.br_if_bt_imm), &.{
                                    .{ .vreg = self.vregOf(btb.src), .kind = .use },
                                }, .{
                                    .flags = .{ .is_terminator = true },
                                    .payload = payload,
                                });
                            } else if (matchBitTestRegPairBranch(self.func, ci, self.use_counts, self.gp_alu_fused_mem)) |btp| {
                                const payload = try self.addCmpOp(.{
                                    .is_fp = false,
                                    .icond = btp.cond,
                                    .byte_size = btp.byte_size,
                                });
                                _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.br_if_test_reg), &.{
                                    .{ .vreg = self.vregOf(btp.lhs), .kind = .use },
                                    .{ .vreg = self.vregOf(btp.rhs), .kind = .use },
                                }, .{
                                    .flags = .{ .is_terminator = true },
                                    .payload = payload,
                                });
                            } else if (matchVptestCmp(self.func, ci, self.use_counts, self.opts)) |vp| {
                                _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.br_if_vptest), &.{
                                    .{ .vreg = self.vregOf(vp.vec_id), .kind = .use },
                                }, .{
                                    .flags = .{ .is_terminator = true },
                                    .payload = @backingInt(vp.cond),
                                });
                            } else if (matchAsciiVreduceCmp(self.func, ci, self.opts)) |am| {
                                const mask_vr = try vf.addVReg(self.gpa, .gp, 4);
                                _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.vmovemask), &.{
                                    .{ .vreg = mask_vr, .kind = .def },
                                    .{ .vreg = self.vregOf(am.vec_id), .kind = .use },
                                }, .{});
                                const payload = try self.addCmpOp(.{
                                    .is_fp = false,
                                    .icond = am.cond,
                                    .byte_size = 4,
                                    .imm32 = 0,
                                });
                                _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.br_if_icmp_imm), &.{
                                    .{ .vreg = mask_vr, .kind = .use },
                                }, .{
                                    .flags = .{ .is_terminator = true },
                                    .payload = payload,
                                });
                            } else {
                                const lhs_ty = self.func.instConst(ci.data.icmp.a).ty;
                                const bs = scalarByteSize(lhs_ty) orelse return error.Unsupported;
                                if (self.constI32(ci.data.icmp.b, bs)) |imm| {
                                    const a_v = self.vregOf(ci.data.icmp.a);
                                    const payload = try self.addCmpOp(.{
                                        .is_fp = false,
                                        .icond = ci.data.icmp.cond,
                                        .byte_size = bs,
                                        .imm32 = imm,
                                    });
                                    _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.br_if_icmp_imm), &.{
                                        .{ .vreg = a_v, .kind = .use },
                                    }, .{
                                        .flags = .{ .is_terminator = true },
                                        .payload = payload,
                                    });
                                } else if (self.constI32(ci.data.icmp.a, bs)) |imm| {
                                    const b_v = self.vregOf(ci.data.icmp.b);
                                    const payload = try self.addCmpOp(.{
                                        .is_fp = false,
                                        .icond = ci.data.icmp.cond.swap(),
                                        .byte_size = bs,
                                        .imm32 = imm,
                                    });
                                    _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.br_if_icmp_imm), &.{
                                        .{ .vreg = b_v, .kind = .use },
                                    }, .{
                                        .flags = .{ .is_terminator = true },
                                        .payload = payload,
                                    });
                                } else if (self.fused_cmp_load[ci.data.icmp.b.index()] or self.fused_cmp_load[ci.data.icmp.a.index()]) {
                                    const load_on_rhs = self.fused_cmp_load[ci.data.icmp.b.index()];
                                    const ld_id = if (load_on_rhs) ci.data.icmp.b else ci.data.icmp.a;
                                    const reg_id = if (load_on_rhs) ci.data.icmp.a else ci.data.icmp.b;
                                    const cmp_cond = if (load_on_rhs) ci.data.icmp.cond else ci.data.icmp.cond.swap();
                                    const ld = self.func.instConst(ld_id);
                                    const reg_v = self.vregOf(reg_id);
                                    if (matchDirectSymCmpImm(self.func, ld.data.load.ptr, ld.data.load.off, bs, self.opts.allowDirectSymPc32())) |ds| {
                                        // Fold `cmp reg, [rip + nav/uav + disp]` directly so loop-invariant
                                        // global addresses (e.g. PG `pq_getbyte`'s `PqRecvLength`) don't
                                        // occupy a callee-saved register across loop calls!
                                        const payload = try self.addCmpOp(.{
                                            .is_fp = false,
                                            .icond = cmp_cond,
                                            .byte_size = bs,
                                            .disp = ds.disp,
                                            .uav_id = if (ds.sym_kind == .uav) ds.sym_id else NONE_UAV,
                                            .nav_id = if (ds.sym_kind == .nav) ds.sym_id else NONE_UAV,
                                        });
                                        _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.br_if_icmp_rip), &.{
                                            .{ .vreg = reg_v, .kind = .use },
                                        }, .{
                                            .flags = .{ .is_terminator = true },
                                            .payload = payload,
                                        });
                                    } else switch (matchMemAddr(self.func, ld.data.load.ptr, ld.data.load.off, self.use_counts)) {
                                        .stack_sib => |s| {
                                            const payload = try self.addCmpOp(.{
                                                .slot = s.slot,
                                                .is_fp = false,
                                                .icond = cmp_cond,
                                                .byte_size = bs,
                                                .scale = s.scale,
                                                .imm32 = s.disp,
                                            });
                                            _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.br_if_icmp_sib), &.{
                                                .{ .vreg = reg_v, .kind = .use },
                                                .{ .vreg = self.vregOf(s.index), .kind = .use },
                                            }, .{
                                                .flags = .{ .is_terminator = true },
                                                .payload = payload,
                                            });
                                        },
                                        .sib => |s| {
                                            const payload = try self.addCmpOp(.{
                                                .is_fp = false,
                                                .icond = cmp_cond,
                                                .byte_size = bs,
                                                .scale = s.scale,
                                                .imm32 = s.disp,
                                            });
                                            _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.br_if_icmp_sib), &.{
                                                .{ .vreg = reg_v, .kind = .use },
                                                .{ .vreg = self.vregOf(s.base), .kind = .use },
                                                .{ .vreg = self.vregOf(s.index), .kind = .use },
                                            }, .{
                                                .flags = .{ .is_terminator = true },
                                                .payload = payload,
                                            });
                                        },
                                        .reg_disp => |rd| {
                                            const payload = try self.addCmpOp(.{
                                                .is_fp = false,
                                                .icond = cmp_cond,
                                                .byte_size = bs,
                                                .imm32 = rd.disp,
                                            });
                                            _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.br_if_icmp_mem), &.{
                                                .{ .vreg = reg_v, .kind = .use },
                                                .{ .vreg = self.vregOf(rd.base), .kind = .use },
                                            }, .{
                                                .flags = .{ .is_terminator = true },
                                                .payload = payload,
                                            });
                                        },
                                        .reg => |r| {
                                            const payload = try self.addCmpOp(.{
                                                .is_fp = false,
                                                .icond = cmp_cond,
                                                .byte_size = bs,
                                                .imm32 = ld.data.load.off,
                                            });
                                            _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.br_if_icmp_mem), &.{
                                                .{ .vreg = reg_v, .kind = .use },
                                                .{ .vreg = self.vregOf(r), .kind = .use },
                                            }, .{
                                                .flags = .{ .is_terminator = true },
                                                .payload = payload,
                                            });
                                        },
                                        .stack => unreachable,
                                    }
                                } else {
                                    const a_v = self.vregOf(ci.data.icmp.a);
                                    const b_v = self.vregOf(ci.data.icmp.b);
                                    const payload = try self.addCmpOp(.{
                                        .is_fp = false,
                                        .icond = ci.data.icmp.cond,
                                        .byte_size = bs,
                                    });
                                    _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.br_if_icmp), &.{
                                        .{ .vreg = a_v, .kind = .use },
                                        .{ .vreg = b_v, .kind = .use },
                                    }, .{
                                        .flags = .{ .is_terminator = true },
                                        .payload = payload,
                                    });
                                }
                            }
                        } else {
                            assert(ci.op == .fcmp);
                            const lhs_ty = self.func.instConst(ci.data.fcmp.a).ty;
                            const bs = scalarByteSize(lhs_ty) orelse return error.Unsupported;
                            const a_v = self.vregOf(ci.data.fcmp.a);
                            const b_v = self.vregOf(ci.data.fcmp.b);
                            const payload = try self.addCmpOp(.{
                                .is_fp = true,
                                .fcond = ci.data.fcmp.cond,
                                .byte_size = bs,
                            });
                            _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.br_if_fcmp), &.{
                                .{ .vreg = a_v, .kind = .use },
                                .{ .vreg = b_v, .kind = .use },
                            }, .{
                                .flags = .{ .is_terminator = true },
                                .payload = payload,
                            });
                        }
                    }
                } else {
                    const cond_v = self.vregOf(cond_id);
                    _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.br_if), &.{
                        .{ .vreg = cond_v, .kind = .use },
                    }, .{ .flags = .{ .is_terminator = true } });
                }
                const br = self.func.getBrIf(inst.data.br_if.payload);
                try self.addEdgeFromRange(mb, br.then_bb, br.then_args);
                try self.addEdgeFromRange(mb, br.else_bb, br.else_args);
            },
            .br_table => {
                const view = self.func.getBrTable(inst.data.br_table.payload);
                if (view.case_count > 1024) return error.Unsupported;
                const val_ty = self.func.instConst(inst.data.br_table.val).ty;
                const bs = scalarByteSize(val_ty) orelse return error.Unsupported;
                const val_v = self.vregOf(inst.data.br_table.val);

                // succ[0] = default_bb; skip any case whose (target, args) equals default_bb
                // (defense-in-depth alongside `simplify_cfg`'s pruning) and deduplicate identical
                // (target, args) across cases so multi-value prongs share one successor edge!
                try self.addEdgeFromRange(mb, view.default_bb, view.default_args);
                const cases_start: u32 = @intCast(self.out.br_table_cases.items.len);
                const def_mb = MBlockId.fromIndex(view.default_bb.index());
                for (0..view.case_count) |ci| {
                    const c = view.caseAt(self.func, @intCast(ci));
                    const tgt_mb = MBlockId.fromIndex(c.target.index());
                    const c_args = self.func.extraInsts(c.args);
                    const succs = vf.blockConst(mb).succs.items;
                    // Skip cases identical to succ[0] (default).
                    if (tgt_mb == def_mb and c_args.len == succs[0].args.len) {
                        const def_vregs = vf.edge_args.items[succs[0].args.start .. succs[0].args.start + succs[0].args.len];
                        var eq_def = true;
                        for (c_args, def_vregs) |aid, dv| {
                            if (self.vregOf(aid) != dv) {
                                eq_def = false;
                                break;
                            }
                        }
                        if (eq_def) continue;
                    }
                    var found_si: ?u32 = null;
                    for (succs[1..], 1..) |edge, si| {
                        if (edge.target != tgt_mb or edge.args.len != c_args.len) continue;
                        const edge_vregs = vf.edge_args.items[edge.args.start .. edge.args.start + edge.args.len];
                        var eq = true;
                        for (c_args, edge_vregs) |aid, ev| {
                            if (self.vregOf(aid) != ev) {
                                eq = false;
                                break;
                            }
                        }
                        if (eq) {
                            found_si = @intCast(si);
                            break;
                        }
                    }
                    const si: u32 = if (found_si) |existing| existing else blk_new: {
                        const idx: u32 = @intCast(succs.len);
                        try self.addEdgeFromRange(mb, c.target, c.args);
                        break :blk_new idx;
                    };
                    try self.out.br_table_cases.append(self.gpa, .{
                        .lo = c.lo,
                        .hi = c.hi,
                        .succ_idx = si,
                    });
                }
                const emitted_cases_len: u32 = @intCast(self.out.br_table_cases.items.len - cases_start);
                if (emitted_cases_len == 0) {
                    // All switch cases matched `(default_bb, default_args)`: emit a direct
                    // unconditional `jmp` instead of a 0-case `br_table`.
                    _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.jmp), &.{}, .{
                        .flags = .{ .is_terminator = true },
                    });
                    return;
                }
                const tbl_idx: u32 = @intCast(self.out.br_tables.items.len);
                try self.out.br_tables.append(self.gpa, .{
                    .byte_size = bs,
                    .val_is_zext = isGuaranteedZeroExt64(self.func, self.cfg, inst.data.br_table.val, self.opts),
                    .cases_start = cases_start,
                    .cases_len = emitted_cases_len,
                });
                const cases_slice = self.out.br_table_cases.items[cases_start .. cases_start + emitted_cases_len];
                const succs_slice = vf.blockConst(mb).succs.items;
                if (shouldUseJumpTable(cases_slice, succs_slice, succs_slice[0].target, bs) != null) {
                    // Emit hoistable `lea table(%rip), v_base` so `mach_licm` lifts the
                    // jump-table base address out of dispatch loops into the preheader.
                    const v_base = try vf.addVReg(self.gpa, .gp, 8);
                    _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.lea_table_base), &.{
                        .{ .vreg = v_base, .kind = .def },
                    }, .{
                        .flags = .{ .is_hoistable = true },
                    });
                    _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.br_table), &.{
                        .{ .vreg = val_v, .kind = .use },
                        .{ .vreg = v_base, .kind = .use },
                    }, .{
                        .flags = .{ .is_terminator = true },
                        .payload = tbl_idx,
                    });
                } else {
                    _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.br_table), &.{
                        .{ .vreg = val_v, .kind = .use },
                    }, .{
                        .flags = .{ .is_terminator = true },
                        .payload = tbl_idx,
                    });
                }
            },
            .ret => {
                const vals = self.func.extraInsts(inst.data.ret.vals);
                if (vals.len > 2) return error.Unsupported;
                var ops: [2]Operand = undefined;
                var gp_ret_i: usize = 0;
                var fp_ret_i: usize = 0;
                for (vals, 0..) |v, idx| {
                    const rty = self.func.instConst(v).ty;
                    if (vals.len == 2 and rty.isVector()) return error.Unsupported;
                    const rc = scalarRegClass(rty) orelse return error.Unsupported;
                    const preg = if (rc == .gp) blk: {
                        const r = xtarget.auto_int_return_regs[gp_ret_i];
                        gp_ret_i += 1;
                        break :blk r;
                    } else blk: {
                        const r = xtarget.auto_sse_return_regs[fp_ret_i];
                        fp_ret_i += 1;
                        break :blk r;
                    };
                    ops[idx] = .{ .vreg = self.vregOf(v), .kind = .use, .constraint = .{ .fixed = preg } };
                }
                _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.ret), ops[0..vals.len], .{
                    .flags = .{ .is_terminator = true, .is_ret = true },
                });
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
                const bs = scalarByteSize(inst.ty) orelse return error.Unsupported;
                const dst = self.vregOf(iid);
                const ptr_v = self.vregOf(at.ptr);
                const val_v = self.vregOf(at.val);
                const payload = isel_ops.encodeAtomicRmwPayload(at.op, bs);
                // Direct `xchg`/`lock xadd` ops use an `.any` `.early_def` so `dst` is guaranteed
                // distinct from BOTH `ptr` and `val` (even when `ptr_to_int` aliases `ptr_v == val_v`
                // on `.sub`, where `neg dst` runs before `lock xadd [ptr], dst`).
                // CAS-loop ops pin `dst` as a fixed `.early_def` in `rax` (the implicit `cmpxchg`
                // accumulator), which reserves `rax` in both `used_use_gp` and `used_def_gp` so
                // `ptr` and `val` can NEVER alias `rax`, while `r10` stages the candidate new value.
                const is_cas = switch (at.op) {
                    .xchg, .add, .sub => false,
                    else => true,
                };
                if (is_cas) {
                    _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.atomic_rmw), &.{
                        .{ .vreg = dst, .kind = .early_def, .constraint = .{ .fixed = xtarget.gp.rax } },
                        .{ .vreg = ptr_v, .kind = .use },
                        .{ .vreg = val_v, .kind = .use },
                    }, .{
                        .payload = payload,
                        .clobbers_gp = xtarget.gp.r10.mask(),
                    });
                } else {
                    _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.atomic_rmw), &.{
                        .{ .vreg = dst, .kind = .early_def },
                        .{ .vreg = ptr_v, .kind = .use },
                        .{ .vreg = val_v, .kind = .use },
                    }, .{
                        .payload = payload,
                    });
                }
            },
            .atomic_cmpxchg => {
                const cx = inst.data.atomic_cmpxchg;
                switch (inst.ty) {
                    .i8, .i16, .i32, .i64, .ptr => {},
                    else => return error.Unsupported,
                }
                if (!cx.flags.is_atomic) return error.Unsupported;
                if (cx.flags.alignment() < inst.ty.byteSize(self.func.target)) return error.Unsupported;
                const bs = scalarByteSize(inst.ty) orelse return error.Unsupported;
                // Native x86_64 `lock cmpxchg [ptr], new_val` with implicit accumulator `rax`:
                // `def0` (observed previous value) and `use2` (`expected`) both bind to fixed `rax`.
                // `regalloc` copies `expected` out beforehand if it remains live after the CAS.
                _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.atomic_cmpxchg), &.{
                    .{ .vreg = self.vregOf(iid), .kind = .def, .constraint = .{ .fixed = xtarget.gp.rax } },
                    .{ .vreg = self.vregOf(cx.ptr), .kind = .use },
                    .{ .vreg = self.vregOf(cx.expected), .kind = .use, .constraint = .{ .fixed = xtarget.gp.rax } },
                    .{ .vreg = self.vregOf(cx.new_val), .kind = .use },
                }, .{ .payload = bs });
            },
            .compiler_barrier => {
                // Bidirectional compiler memory barrier (`asm volatile ("" ::: .{ .memory = true })`):
                // enforced across all IR optimization & ISel fusion passes; lowers to 0 machine insts.
            },
            .trap => {
                _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.trap), &.{}, .{
                    .flags = .{ .is_terminator = true },
                });
            },
            .unreach => {
                _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.unreach), &.{}, .{
                    .flags = .{ .is_terminator = true },
                });
            },
            else => return error.Unsupported,
        }
    }

    fn emitFusedMulWideU(self: *Ctx, mb: MBlockId, lo_id: InstId, hi_id: InstId, a_id: InstId, b_id: InstId) Allocator.Error!void {
        const vf = &self.out.vfunc;
        const lo_v = self.vregOf(lo_id);
        const hi_v = self.vregOf(hi_id);
        const a_v = self.vregOf(a_id);
        const b_v = self.vregOf(b_id);
        if (self.opts.has_bmi2) {
            // BMI2 `mulx hi, lo, src` (implicit multiplier in `rdx`): 1 inst, zero clobbers!
            // `regalloc` guarantees the two `.def` operands receive distinct GP registers.
            _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.mulx_u), &.{
                .{ .vreg = hi_v, .kind = .def },
                .{ .vreg = lo_v, .kind = .def },
                .{ .vreg = a_v, .kind = .use, .constraint = .{ .fixed = xtarget.gp.rdx } },
                .{ .vreg = b_v, .kind = .use },
            }, .{});
        } else {
            _ = try vf.appendInst(self.gpa, mb, @backingInt(X86Op.mul_wide_u), &.{
                .{ .vreg = lo_v, .kind = .def, .constraint = .{ .fixed = xtarget.gp.rax } },
                .{ .vreg = hi_v, .kind = .def, .constraint = .{ .fixed = xtarget.gp.rdx } },
                .{ .vreg = a_v, .kind = .use, .constraint = .{ .fixed = xtarget.gp.rax } },
                .{ .vreg = b_v, .kind = .use },
            }, .{
                .clobbers_gp = xtarget.gp.rax.mask() | xtarget.gp.rdx.mask(),
            });
        }
    }
};

test {
    _ = @import("isel_test.zig");
}
