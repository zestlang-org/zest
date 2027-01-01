//! Post-RA x86_64 VFunc -> `src/codegen/x86_64/Mir.zig` emitter.
//!
//! Translates register-allocated `mach.VFunc` + `regalloc.AllocResult` directly
//! into Zig's native `x86_64/Mir.zig`, reusing 100% of `Lower.zig`, `Emit.zig`
//! (including rel8 jump shortening & encoding), and the linker.

const std = @import("std");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;

const Mir = @import("../../../codegen/x86_64/Mir.zig");
const bits = @import("../../../codegen/x86_64/bits.zig");
const Register = bits.Register;
const Condition = bits.Condition;
const InternPool = @import("../../../InternPool.zig");

const ir = @import("../../ir.zig");
const mach = @import("../../mach.zig");
const regalloc = @import("../../regalloc.zig");
const xtarget = @import("target.zig");
const isel = @import("isel.zig");
const evex = @import("evex.zig");
const frame_layout = @import("frame_layout.zig");
const block_order = @import("block_order.zig");
const spill_fold = @import("spill_fold.zig");
const shrink_wrap = @import("shrink_wrap.zig");

const X86Op = isel.X86Op;
const PhysReg = mach.PhysReg;
const MBlockId = mach.MBlockId;
const Edit = regalloc.Edit;
const ICmpCond = ir.ICmpCond;
const FCmpCond = ir.FCmpCond;
const HoistRange = shrink_wrap.HoistRange;

// Re-exported block-ordering & cold-split helpers (`block_order.zig`) for callers & tests.
pub const computeBlockEmitOrderFull = block_order.computeBlockEmitOrderFull;
pub const nonNullDerefPreferred = block_order.nonNullDerefPreferred;
pub const validateColdSplitIdx = block_order.validateColdSplitIdx;

const JmpPatch = struct {
    mir_idx: Mir.Inst.Index,
    target: MBlockId,
    from_in_fast: bool = false,
    from_in_cold: bool = false,
};

const TablePatch = struct {
    table_idx: usize,
    target: MBlockId,
    from_in_fast: bool = false,
    from_in_cold: bool = false,
};

pub const EmitError = error{
    Unsupported,
} || Allocator.Error;

/// Emitted x86_64 MIR plus exact static stack-frame metrics for ZestSSA stack budgeting.
///
/// Why: Returning `total_stack_bytes` directly alongside `Mir` guarantees `stack_budget.zig`
/// and `ZEST_STACK_BUDGET=1` telemetry match the exact prologue/epilogue and transient
/// scratch pushes emitted into machine code, with zero divergence.
pub const EmitResult = struct {
    mir: Mir,
    /// Worst-case stack bytes consumed by this function itself (including the 8-byte
    /// x86_64 return address pushed by the caller's `call` instruction).
    total_stack_bytes: u32,
    /// True iff a frame (`push rbp; mov rbp, rsp`) was emitted.
    has_frame: bool,
    /// Bytes pushed for callee-saved GP registers.
    saved_gp_bytes: u32,
    /// Bytes subtracted from `rsp` for local slots, spill slots, and 16B alignment padding.
    sub_rsp_bytes: u32,
    /// Bytes subtracted from `rsp` for outgoing stack-passed call arguments.
    call_stack_bytes: u32,
    /// Worst-case padding subtracted by `and rsp, -stack_align` when dynamic alignment is emitted.
    dynamic_align_pad_bytes: u32,
    /// Peak transient push bytes emitted inside the body (e.g. `br_table` stashing `rax`).
    transient_push_bytes: u32,
    /// True iff cold-call shrink-wrapping hoisted the prologue out of the fast entry path.
    shrink_wrapped: bool = false,
};

/// Optional codegen and mitigation controls for `emitMir`.
///
/// Why: Grouping trailing booleans in a struct with explicit defaults eliminates
/// fragile positional-boolean lists across call sites and unit tests.
pub const EmitOptions = struct {
    has_ssse3: bool = false,
    has_sse4_1: bool = false,
    has_sse4_2: bool = false,
    has_avx: bool = false,
    has_avx2: bool = false,
    has_avx512f: bool = false,
    has_avx512vl: bool = false,
    has_avx512bw: bool = false,
    has_avx512dq: bool = false,
    has_avx512vbmi: bool = false,
    has_avx512vbmi2: bool = false,
    has_avx512vnni: bool = false,
    has_avx512vpopcntdq: bool = false,
    has_avx512bitalg: bool = false,
    has_prfchw: bool = false,
    strip: bool = false,
    /// Omit the `rbp` frame pointer when safe (no dynamic alignment, stack probes, or
    /// mid-body transient pushes), addressing locals, spills, and incoming stack args via `rsp`.
    omit_frame_pointer: bool = false,
    needs_stack_probe: bool = false,
    allow_jump_table: bool = false,
    use_rethunk: bool = false,
    use_ibt: bool = false,
    /// Lower `call_indirect` through Linux's `__x86_indirect_thunk_<reg>`.
    use_retpoline_calls: bool = false,
    /// Lower indirect jump-table branches through `__x86_indirect_thunk_r10`.
    use_retpoline_branches: bool = false,
};

pub fn emitMir(
    gpa: Allocator,
    ssa_func: *const ir.Func,
    isel_res: *const isel.IselResult,
    alloc: *const regalloc.AllocResult,
    opts: EmitOptions,
) EmitError!EmitResult {
    const has_avx512f = opts.has_avx512f;
    const has_avx512vl = opts.has_avx512vl;
    const has_avx512bw = opts.has_avx512bw;
    const has_avx512dq = opts.has_avx512dq;
    const has_avx512vbmi = opts.has_avx512vbmi;
    const has_avx512vbmi2 = opts.has_avx512vbmi2;
    const has_avx512vnni = opts.has_avx512vnni;
    const has_avx512vpopcntdq = opts.has_avx512vpopcntdq;
    const has_avx512bitalg = opts.has_avx512bitalg;
    const has_avx2 = opts.has_avx2 or has_avx512f;
    const has_avx = opts.has_avx or has_avx2;
    const has_ssse3 = opts.has_ssse3 or has_avx;
    const has_sse4_1 = opts.has_sse4_1 or has_avx;
    const has_sse4_2 = opts.has_sse4_2 or has_avx;
    const has_prfchw = opts.has_prfchw;
    const strip = opts.strip;
    const needs_stack_probe = opts.needs_stack_probe;
    const allow_jump_table = opts.allow_jump_table;
    const use_rethunk = opts.use_rethunk;
    const use_ibt = opts.use_ibt;
    const use_retpoline_calls = opts.use_retpoline_calls;
    const use_retpoline_branches = opts.use_retpoline_branches;
    const vfunc = &isel_res.vfunc;
    const num_blocks = vfunc.blocks.items.len;

    // 1. Collect used callee-saved GP registers and (for Win64) callee-saved XMM registers
    //    in deterministic ascending index order.
    var saved_gp_buf: [15]Register = undefined;
    var saved_gp_len: usize = 0;
    {
        var m = alloc.used_callee_saved_gp;
        while (m != 0) {
            const idx: u6 = @intCast(@ctz(m));
            m &= m - 1;
            saved_gp_buf[saved_gp_len] = xtarget.gpReg64(PhysReg.fromIndex(idx));
            saved_gp_len += 1;
        }
    }
    const saved_gp = saved_gp_buf[0..saved_gp_len];

    // On Win64, `xmm6..xmm15` are callee-saved. Because `emit_mir` and `regalloc` may use
    // `xmm15` as an internal scratch register whenever FP/SIMD vregs exist, conservatively
    // preserve `xmm15` too in any Win64 function that contains at least one `.fp` vreg.
    var effective_used_callee_saved_fp = alloc.used_callee_saved_fp;
    if (ssa_func.abi_cc == .win64) {
        for (vfunc.vregs.items) |vr| {
            if (vr.class == .fp) {
                effective_used_callee_saved_fp |= xtarget.fp.xmm15.mask();
                break;
            }
        }
    }
    var saved_fp_buf: [16]Register = undefined;
    var saved_fp_len: usize = 0;
    {
        var m = effective_used_callee_saved_fp;
        while (m != 0) {
            const idx: u6 = @intCast(@ctz(m));
            m &= m - 1;
            // Win64 only preserves xmm6..xmm15; xmm16..xmm31 are always caller-saved.
            assert(idx < 16);
            saved_fp_buf[saved_fp_len] = xtarget.fpReg(PhysReg.fromIndex(idx));
            saved_fp_len += 1;
        }
    }
    const saved_fp = saved_fp_buf[0..saved_fp_len];

    // 2. Lay out local IR StackSlots and RA SpillSlots via the shared `frame_layout` pass
    //    so emitted prologue offsets and static stack-budget totals share a single source of truth.
    const slot_used = try gpa.alloc(bool, ssa_func.slots.items.len);
    defer gpa.free(slot_used);
    @memset(slot_used, false);
    for (isel_res.mem_ops.items) |m| {
        if (m.slot != .none) slot_used[m.slot.index()] = true;
    }
    for (isel_res.store_imm_ops.items) |si| {
        if (si.mem.slot != .none) slot_used[si.mem.slot.index()] = true;
    }
    for (isel_res.gp_alu_mem_ops.items) |am| {
        if (am.mem.slot != .none) slot_used[am.mem.slot.index()] = true;
    }
    for (isel_res.gp_rmw_mem_ops.items) |rmw| {
        if (rmw.mem.slot != .none) slot_used[rmw.mem.slot.index()] = true;
    }
    for (isel_res.vbin_mem_ops.items) |vm| {
        if (vm.mem.slot != .none) slot_used[vm.mem.slot.index()] = true;
    }
    for (isel_res.fma_mem_ops.items) |fm| {
        if (fm.mem.slot != .none) slot_used[fm.mem.slot.index()] = true;
    }
    for (isel_res.vsplat_mem_ops.items) |vs| {
        if (vs.mem.slot != .none) slot_used[vs.mem.slot.index()] = true;
    }
    for (isel_res.vload_ext_ops.items) |vl| {
        if (vl.mem.slot != .none) slot_used[vl.mem.slot.index()] = true;
    }
    for (isel_res.vstore_trunc_ops.items) |vt| {
        if (vt.mem.slot != .none) slot_used[vt.mem.slot.index()] = true;
    }
    for (isel_res.prefetch_ops.items) |pf| {
        if (pf.mem.slot != .none) slot_used[pf.mem.slot.index()] = true;
    }
    for (isel_res.cmp_ops.items) |c| {
        if (c.slot != .none) slot_used[c.slot.index()] = true;
    }

    // Detect any `br_table` whose discriminant was allocated to scratch `r10` (which emits a
    // mid-body transient `push rax` / `pop rax` when not lowered via jump table), forcing a
    // stable `rbp` frame pointer so `[rsp + disp]` offsets and CFI CFA never drift mid-body.
    var has_transient_push = false;
    for (alloc.rpo_blocks) |bid| {
        const blk = vfunc.blockConst(bid);
        if (blk.insts.items.len == 0) continue;
        const term_id = blk.insts.items[blk.insts.items.len - 1];
        const term = vfunc.insts.items[term_id.index()];
        if (@as(X86Op, @fromBackingInt(@intCast(term.arch_op))) == .br_table and
            term.operands.len > 0 and
            alloc.operand_regs[term.operands.start] == xtarget.gp.r10)
        {
            has_transient_push = true;
            break;
        }
    }

    var layout = try frame_layout.compute(gpa, ssa_func, .{
        .used_callee_saved_gp = alloc.used_callee_saved_gp,
        .used_callee_saved_fp = effective_used_callee_saved_fp,
        .spill_slots = alloc.spill_slots,
        .slot_used = slot_used,
        .has_calls = isel_res.has_calls,
        .outgoing_calls = isel_res.outgoing_calls,
        .has_arg_addr = isel_res.has_arg_addr,
        .has_avx = has_avx,
        .needs_stack_probe = needs_stack_probe,
        .min_call_stack_bytes = isel_res.min_call_stack_bytes,
        .omit_frame_pointer = opts.omit_frame_pointer,
        .has_transient_push = has_transient_push,
    });
    defer layout.deinit(gpa);

    assert(layout.saved_gp_count == saved_gp.len);
    assert(layout.saved_fp_count == saved_fp.len);
    const saved_bytes: i32 = @intCast(layout.saved_bytes);
    const saved_fp_base_disp: i32 = layout.saved_fp_base_disp;
    const arg_addr_base_disp: i32 = layout.arg_addr_base_disp;
    const slot_disps = layout.slot_disps;
    const spill_disps = layout.spill_disps;
    const has_call_stack = @max(ssa_func.call_stack_bytes, isel_res.min_call_stack_bytes) > 0;
    const has_frame = layout.has_frame;
    // Invariant: `rbp` may only be allocated as a GP register when the frame pointer is omitted.
    assert(!(has_frame and (alloc.used_callee_saved_gp & xtarget.gp.rbp.mask()) != 0));
    const stack_align = layout.stack_align;
    const sub_rsp_bytes = layout.sub_rsp_bytes;
    const call_stack_aligned = layout.call_stack_aligned;
    const needs_dynamic_align = layout.needs_dynamic_align;
    const locals_use_rsp = layout.locals_use_rsp;

    // 3. Precompute `.at_target_entry` edge edits for multi-succ blocks and 1-succ
    //    blocks whose terminator has `.use` operands (split into a trampoline).
    const target_entry_edits = try gpa.alloc([]const Edit, num_blocks);
    defer gpa.free(target_entry_edits);
    @memset(target_entry_edits, &.{});
    for (alloc.rpo_blocks) |bid| {
        const blk = vfunc.blockConst(bid);
        if (regalloc.AllocResult.edgePlacement(vfunc, bid) == .at_target_entry) {
            for (blk.succs.items, 0..) |edge, si| {
                const eds = alloc.edgeEdits(bid, si);
                if (eds.len > 0) {
                    assert(target_entry_edits[edge.target.index()].len == 0);
                    target_entry_edits[edge.target.index()] = eds;
                }
            }
        }
    }

    // 3b. Hoist common flag-preserving `move_reg` edits out of `br_if*` trampoline pairs
    //     to right before `jcc` (between `cmp` and `jcc`, since x86 `mov`/`movdqa`/`movsd`
    //     never modify EFLAGS). When a trampoline loses all its edits it is bypassed completely,
    //     turning `jae exit; mov; jmp loop_hdr` into `mov; jb loop_hdr` (1 taken branch/iter).
    var hoisted_pool: std.ArrayListUnmanaged(Edit) = .empty;
    defer hoisted_pool.deinit(gpa);
    const hoist_ranges = try gpa.alloc(HoistRange, num_blocks);
    defer gpa.free(hoist_ranges);
    @memset(hoist_ranges, .{});
    const tramp_skip_mask = try gpa.alloc(u32, num_blocks);
    defer gpa.free(tramp_skip_mask);
    @memset(tramp_skip_mask, 0);
    const bypass_target = try gpa.alloc(MBlockId, num_blocks);
    defer gpa.free(bypass_target);
    @memset(bypass_target, .none);
    const skip_block = try gpa.alloc(bool, num_blocks);
    defer gpa.free(skip_block);
    @memset(skip_block, false);

    // 3a. Bypass empty no-op trampolines (0 insts, 0 params, 0 target-entry edits, 0 edge edits).
    //
    // Why: `mach.splitCriticalEdges` inserts a trampoline block on every critical edge before
    // regalloc; once regalloc coalesces its edge copies to empty (`edgeEdits.len == 0`), keeping
    // the empty trampoline alive breaks BOTH loop-backedge branch inversion (making `emitCondBranch`
    // fall through into an unconditional `jmp <hdr>`!) AND `scoreInLoopArm` guard-chain detection
    // (hiding true CFG successors behind trampoline blocks!).
    if (alloc.rpo_blocks.len > 0) {
        const entry_bid = alloc.rpo_blocks[0];
        for (alloc.rpo_blocks) |bid| {
            if (bid == entry_bid) continue;
            const bi = bid.index();
            const blk = vfunc.blockConst(bid);
            if (!blk.is_trampoline) continue;
            if (blk.insts.items.len != 0 or blk.params.items.len != 0 or blk.succs.items.len != 1) continue;
            if (target_entry_edits[bi].len != 0 or alloc.edgeEdits(bid, 0).len != 0) continue;
            // Guard against cycles of empty trampolines.
            var tgt = blk.succs.items[0].target;
            var steps: usize = 0;
            while (bypass_target[tgt.index()] != .none and steps < num_blocks) : (steps += 1) {
                tgt = bypass_target[tgt.index()];
            }
            if (tgt == bid) continue;
            bypass_target[bi] = tgt;
            skip_block[bi] = true;
        }
    }

    {
        const pred_count = try gpa.alloc(u32, num_blocks);
        defer gpa.free(pred_count);
        @memset(pred_count, 0);
        for (alloc.rpo_blocks) |bid| {
            for (vfunc.blockConst(bid).succs.items) |edge| {
                pred_count[edge.target.index()] += 1;
            }
        }

        for (alloc.rpo_blocks) |bid| {
            const blk = vfunc.blockConst(bid);
            if (blk.is_trampoline or blk.succs.items.len != 2 or blk.insts.items.len == 0) continue;
            const term_iid = blk.insts.items[blk.insts.items.len - 1];
            const term_op: X86Op = @fromBackingInt(@intCast(vfunc.insts.items[term_iid.index()].arch_op));
            const is_single_jcc = switch (term_op) {
                .br_if, .br_if_icmp, .br_if_icmp_imm, .br_if_icmp_mem, .br_if_icmp_sib, .br_if_icmp_mem_imm, .br_if_icmp_sib_imm, .br_if_cmp_rip_imm, .br_if_icmp_rip, .br_if_test_mem_imm, .br_if_test_sib_imm, .br_if_test_imm, .br_if_test_reg, .br_if_bt_imm, .br_if_bt_reg, .br_if_fcmp => true,
                else => false,
            };
            if (!is_single_jcc) continue;

            const t0 = blk.succs.items[0].target;
            const t1 = blk.succs.items[1].target;
            if (t0 == t1) continue;
            const b0 = vfunc.blockConst(t0);
            const b1 = vfunc.blockConst(t1);
            if (!b0.is_trampoline or !b1.is_trampoline) continue;
            // `mach_licm` may hoist pure VInsts into trampoline blocks; only hoist/bypass
            // pure empty edge-copy trampolines with 0 instructions, 0 params, and 1 successor.
            if (b0.insts.items.len != 0 or b1.insts.items.len != 0 or
                b0.params.items.len != 0 or b1.params.items.len != 0 or
                b0.succs.items.len != 1 or b1.succs.items.len != 1) continue;
            if (pred_count[t0.index()] != 1 or pred_count[t1.index()] != 1) continue;
            if (target_entry_edits[t0.index()].len != 0 or target_entry_edits[t1.index()].len != 0) continue;

            const e0 = alloc.edgeEdits(t0, 0);
            const e1 = alloc.edgeEdits(t1, 0);
            if (e0.len == 0 or e1.len == 0 or e0.len > 32 or e1.len > 32) continue;

            var skip0: u32 = 0;
            var skip1: u32 = 0;
            const pool_start: u32 = @intCast(hoisted_pool.items.len);

            var found_more = true;
            while (found_more) {
                found_more = false;
                for (e0, 0..) |ed0, i| {
                    if ((skip0 & (@as(u32, 1) << @intCast(i))) != 0) continue;
                    if (ed0 != .move_reg) continue;
                    const m0 = ed0.move_reg;
                    if (m0.dst == m0.src) continue;
                    if (!editCommutesToFront(e0, i, skip0, m0.class, m0.src, m0.dst)) continue;

                    var match_j: ?usize = null;
                    for (e1, 0..) |ed1, j| {
                        if ((skip1 & (@as(u32, 1) << @intCast(j))) != 0) continue;
                        if (ed1 != .move_reg) continue;
                        const m1 = ed1.move_reg;
                        if (m1.class == m0.class and m1.dst == m0.dst and m1.src == m0.src and m1.byte_size == m0.byte_size) {
                            if (editCommutesToFront(e1, j, skip1, m1.class, m1.src, m1.dst)) {
                                match_j = j;
                                break;
                            }
                        }
                    }
                    if (match_j) |j| {
                        try hoisted_pool.append(gpa, ed0);
                        skip0 |= (@as(u32, 1) << @intCast(i));
                        skip1 |= (@as(u32, 1) << @intCast(j));
                        found_more = true;
                        break;
                    }
                }
            }

            const count: u32 = @intCast(hoisted_pool.items.len - pool_start);
            if (count > 0) {
                hoist_ranges[bid.index()] = .{ .start = pool_start, .len = count };
                tramp_skip_mask[t0.index()] = skip0;
                tramp_skip_mask[t1.index()] = skip1;
                if (@popCount(skip0) == e0.len) {
                    bypass_target[t0.index()] = b0.succs.items[0].target;
                    skip_block[t0.index()] = true;
                }
                if (@popCount(skip1) == e1.len) {
                    bypass_target[t1.index()] = b1.succs.items[0].target;
                    skip_block[t1.index()] = true;
                }
            }
        }

        // 3b-2. Eliminate redundant GP `move_reg` edits inside single-predecessor pure
        //       trampolines when the predecessor block already established `reg[dst] == reg[src]`
        //       with no intervening write/clobber (e.g. `palloc0` loop `mov %rax, %rdx; cmp %rbx, %rdx;
        //       jae exit; mov %rax, %rdx; jmp hdr`). Once all edits in a trampoline are skipped,
        //       the trampoline is bypassed completely so `emitCondBranch` turns `jae; jmp` into `jb`!
        const CopyState = struct {
            group: [16]u32,
            next_id: u32,

            fn init() @This() {
                var s: @This() = .{ .group = undefined, .next_id = 16 };
                for (0..16) |r| s.group[r] = @intCast(r);
                return s;
            }
            fn kill(self: *@This(), pr: PhysReg) void {
                const ri = pr.index();
                if (ri < 16) {
                    self.group[ri] = self.next_id;
                    self.next_id += 1;
                }
            }
            fn killMask(self: *@This(), mask: u64) void {
                var m = mask & 0xffff;
                while (m != 0) {
                    const ri: u32 = @ctz(m);
                    self.group[ri] = self.next_id;
                    self.next_id += 1;
                    m &= m - 1;
                }
            }
            fn copy(self: *@This(), dst: PhysReg, src: PhysReg) void {
                const di = dst.index();
                const si = src.index();
                if (di < 16 and si < 16 and dst != xtarget.gp.r10 and src != xtarget.gp.r10) {
                    self.group[di] = self.group[si];
                } else {
                    self.kill(dst);
                }
            }
            fn applyEdits(self: *@This(), eds: []const Edit) void {
                for (eds) |ed| switch (ed) {
                    .move_reg => |m| if (m.class == .gp) self.copy(m.dst, m.src),
                    .load_spill => |l| if (l.class == .gp) self.kill(l.dst),
                    .remat => |rm| if (rm.class == .gp) self.kill(rm.dst),
                    .store_spill => {},
                };
            }
        };

        for (alloc.rpo_blocks) |bid| {
            const blk = vfunc.blockConst(bid);
            if (blk.is_trampoline or blk.insts.items.len == 0) continue;

            var has_cand_tramp = false;
            for (blk.succs.items) |edge| {
                const tid = edge.target;
                const ti = tid.index();
                if (skip_block[ti]) continue;
                const tb = vfunc.blockConst(tid);
                if (!tb.is_trampoline or tb.insts.items.len != 0 or tb.params.items.len != 0 or tb.succs.items.len != 1) continue;
                if (pred_count[ti] != 1 or target_entry_edits[ti].len != 0) continue;
                const te = alloc.edgeEdits(tid, 0);
                if (te.len > 0 and te.len <= 32) {
                    has_cand_tramp = true;
                    break;
                }
            }
            if (!has_cand_tramp) continue;

            var cs = CopyState.init();
            cs.applyEdits(target_entry_edits[bid.index()]);
            for (blk.insts.items) |iid| {
                if (alloc.isInstRematSkipped(vfunc, iid)) continue;
                const vi = vfunc.insts.items[iid.index()];
                if (vi.flags.is_terminator and blk.succs.items.len == 1 and
                    regalloc.AllocResult.edgePlacement(vfunc, bid) == .before_terminator)
                {
                    cs.applyEdits(alloc.edgeEdits(bid, 0));
                }
                const b_eds = alloc.beforeInstEdits(iid);
                cs.applyEdits(b_eds);
                const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
                const ops = vfunc.instOperands(iid);
                const regs = alloc.operand_regs[vi.operands.start .. vi.operands.start + vi.operands.len];
                if (xop == .trunc and b_eds.len == 0 and ops.len == 2 and regs.len == 2 and
                    isel_res.cast_ops.items[vi.payload].dst_bytes != 4)
                {
                    // `.trunc` with `dst_bytes != 4` and no spill fold emits `movq r64, r64`
                    // (or 0 bytes when `dst == src`), establishing exact 64-bit equality.
                    cs.copy(regs[0], regs[1]);
                } else {
                    cs.killMask(vi.clobbers_gp);
                    for (ops, regs) |op, pr| {
                        if (op.kind != .use and vfunc.vregInfo(op.vreg).class == .gp) {
                            cs.kill(pr);
                        }
                    }
                }
                cs.applyEdits(alloc.afterInstEdits(iid));
            }
            const hr = hoist_ranges[bid.index()];
            if (hr.len > 0) {
                cs.applyEdits(hoisted_pool.items[hr.start .. hr.start + hr.len]);
            }

            for (blk.succs.items) |edge| {
                const tid = edge.target;
                const ti = tid.index();
                if (skip_block[ti]) continue;
                const tb = vfunc.blockConst(tid);
                if (!tb.is_trampoline or tb.insts.items.len != 0 or tb.params.items.len != 0 or tb.succs.items.len != 1) continue;
                if (pred_count[ti] != 1 or target_entry_edits[ti].len != 0) continue;
                const te = alloc.edgeEdits(tid, 0);
                if (te.len == 0 or te.len > 32) continue;

                var tcs = cs;
                var skip_m = tramp_skip_mask[ti];
                for (te, 0..) |ed, ei| {
                    const bit: u32 = @as(u32, 1) << @intCast(ei);
                    if ((skip_m & bit) != 0) continue;
                    switch (ed) {
                        .move_reg => |m| {
                            if (m.class == .gp) {
                                const di = m.dst.index();
                                const si = m.src.index();
                                if (di < 16 and si < 16 and m.dst != xtarget.gp.r10 and m.src != xtarget.gp.r10 and
                                    tcs.group[di] == tcs.group[si])
                                {
                                    skip_m |= bit;
                                } else {
                                    tcs.copy(m.dst, m.src);
                                }
                            }
                        },
                        .load_spill => |l| if (l.class == .gp) tcs.kill(l.dst),
                        .remat => |rm| if (rm.class == .gp) tcs.kill(rm.dst),
                        .store_spill => {},
                    }
                }
                tramp_skip_mask[ti] = skip_m;
                if (@popCount(skip_m) == te.len) {
                    var tgt = tb.succs.items[0].target;
                    var steps: usize = 0;
                    while (bypass_target[tgt.index()] != .none and steps < num_blocks) : (steps += 1) {
                        tgt = bypass_target[tgt.index()];
                    }
                    if (tgt != tid) {
                        bypass_target[ti] = tgt;
                        skip_block[ti] = true;
                    }
                }
            }
        }
    }

    // 3c. Compute loop-aware hot-path block emission order so cold nested-branch arms inside
    //     loops (e.g. JSON `'\\'` escape handlers) are deferred after the hot straight-line
    //     backedge arm, eliminating extra taken branches on every loop iteration.
    const block_is_cold = try gpa.alloc(bool, num_blocks);
    defer gpa.free(block_is_cold);
    @memset(block_is_cold, false);
    const emit_order = try computeBlockEmitOrderFull(gpa, vfunc, alloc.rpo_blocks, bypass_target, skip_block, isel_res, block_is_cold);
    defer gpa.free(emit_order);

    // Compute per-block YMM upper-128-bit dirty reachability when `has_avx` is enabled and the
    // function has any 256-bit vreg or `.v256` entry parameter.
    //
    // Why: Emitting `vzeroupper` unconditionally on every `ret`/`call` whenever the function
    // contains a `.v256` loop anywhere penalizes scalar fast paths (e.g., `mem.eqlBytes` for
    // `len <= 16` or `mem.findScalarPos` for `len < 64`) that never execute a single YMM
    // instruction. Tracking forward YMM reachability over the CFG guarantees `vzeroupper` is
    // emitted ONLY on paths that can actually dirty YMM upper lanes, with zero overhead on
    // scalar-only functions (where `ymm_in` is skipped completely).
    var any_ymm_vreg = false;
    var entry_has_ymm_param = false;
    if (has_avx) {
        if (ssa_func.blocks.items.len > 0) {
            for (ssa_func.blocks.items[0].params.items) |pid| {
                const pty = ssa_func.instConst(pid).ty;
                if (pty == .v256 or pty == .v512) {
                    entry_has_ymm_param = true;
                    any_ymm_vreg = true;
                    break;
                }
            }
        }
        if (!any_ymm_vreg) {
            for (vfunc.vregs.items) |vr| {
                if (vr.byte_size >= 32) {
                    any_ymm_vreg = true;
                    break;
                }
            }
        }
    }

    var ymm_in: ?[]bool = null;
    defer if (ymm_in) |yi| gpa.free(yi);
    if (any_ymm_vreg) {
        const yi = try gpa.alloc(bool, num_blocks);
        errdefer gpa.free(yi);
        @memset(yi, false);
        const ymm_gen = try gpa.alloc(bool, num_blocks);
        defer gpa.free(ymm_gen);
        @memset(ymm_gen, false);
        const ymm_kill = try gpa.alloc(bool, num_blocks);
        defer gpa.free(ymm_kill);
        @memset(ymm_kill, false);
        const ymm_out = try gpa.alloc(bool, num_blocks);
        defer gpa.free(ymm_out);
        @memset(ymm_out, false);

        if (entry_has_ymm_param and num_blocks > 0) {
            yi[0] = true;
        }
        // Per-block exact forward transfer function `out = (in and !kill) or gen`:
        // - Any 256-bit YMM edit or instruction sets `gen = true`.
        // - Any non-YMM-arg, non-YMM-return call instruction clears upper YMM lanes
        //   (`emitVzeroupperBeforeCall` emits `vzeroupper` if dirty, and the callee returns
        //   with upper YMM clean per SysV/Win64 ABI), setting `kill = true; gen = false`.
        //   This prevents cold/init YMM blocks followed by a call (e.g. `pq_getmessage`
        //   zeroing a `jmp_buf` before `call __sigsetjmp`) from poisoning every downstream
        //   call and hot `ret` with redundant `vzeroupper` instructions.
        for (alloc.rpo_blocks) |bid| {
            const bi = bid.index();
            var gen = false;
            var kill = false;
            if (editsTouchYmm(target_entry_edits[bi])) {
                gen = true;
            }
            const blk = vfunc.blockConst(bid);
            for (blk.insts.items) |iid| {
                if (alloc.isInstRematSkipped(vfunc, iid)) continue;
                const inst = vfunc.insts.items[iid.index()];
                if (inst.flags.is_terminator and blk.succs.items.len == 1 and
                    regalloc.AllocResult.edgePlacement(vfunc, bid) == .before_terminator)
                {
                    if (editsTouchYmm(alloc.edgeEdits(bid, 0))) gen = true;
                }
                if (editsTouchYmm(alloc.beforeInstEdits(iid))) gen = true;
                if (instClearsYmm(vfunc, iid)) {
                    kill = true;
                    gen = false;
                } else if (instTouchesYmm(vfunc, iid)) {
                    gen = true;
                }
                if (editsTouchYmm(alloc.afterInstEdits(iid))) gen = true;
            }
            if (blk.is_trampoline and blk.succs.items.len == 1) {
                if (editsTouchYmm(alloc.edgeEdits(bid, 0))) gen = true;
            }
            const hr = hoist_ranges[bi];
            if (hr.len > 0 and editsTouchYmm(hoisted_pool.items[hr.start .. hr.start + hr.len])) {
                gen = true;
            }
            ymm_gen[bi] = gen;
            ymm_kill[bi] = kill;
        }

        // Monotone forward dataflow: `ymm_out[b] = (ymm_in[b] and !ymm_kill[b]) or ymm_gen[b]`,
        // `ymm_in[succ] |= ymm_out[b]`. Converges in 1-2 RPO passes.
        var changed = true;
        while (changed) {
            changed = false;
            for (alloc.rpo_blocks) |bid| {
                const bi = bid.index();
                const out = (yi[bi] and !ymm_kill[bi]) or ymm_gen[bi];
                if (out and !ymm_out[bi]) {
                    ymm_out[bi] = true;
                    changed = true;
                    for (vfunc.blockConst(bid).succs.items) |edge| {
                        const ti = edge.target.index();
                        if (!yi[ti]) {
                            yi[ti] = true;
                            changed = true;
                        }
                    }
                }
            }
        }
        ymm_in = yi;
    }

    const block_emit_pos = try gpa.alloc(u32, num_blocks);
    defer gpa.free(block_emit_pos);
    @memset(block_emit_pos, std.math.maxInt(u32));
    for (emit_order, 0..) |bid, oi| {
        block_emit_pos[bid.index()] = @intCast(oi);
    }

    var e: Emitter = .{
        .gpa = gpa,
        .ssa_func = ssa_func,
        .isel_res = isel_res,
        .alloc = alloc,
        .slot_disps = slot_disps,
        .spill_disps = spill_disps,
        .saved_gp = saved_gp,
        .saved_fp = saved_fp,
        .saved_bytes = saved_bytes,
        .saved_fp_base_disp = saved_fp_base_disp,
        .arg_addr_base_disp = arg_addr_base_disp,
        .sub_rsp_bytes = sub_rsp_bytes,
        .call_stack_aligned = call_stack_aligned,
        .has_ssse3 = has_ssse3,
        .has_sse4_1 = has_sse4_1,
        .has_sse4_2 = has_sse4_2,
        .has_avx = has_avx,
        .has_avx2 = has_avx2,
        .has_avx512f = has_avx512f,
        .has_avx512vl = has_avx512vl,
        .has_avx512bw = has_avx512bw,
        .has_avx512dq = has_avx512dq,
        .has_avx512vbmi = has_avx512vbmi,
        .has_avx512vbmi2 = has_avx512vbmi2,
        .has_avx512vnni = has_avx512vnni,
        .has_avx512vpopcntdq = has_avx512vpopcntdq,
        .has_avx512bitalg = has_avx512bitalg,
        .has_prfchw = has_prfchw,
        .ymm_dirty = false,
        .has_frame = has_frame,
        .has_calls = isel_res.has_calls or has_call_stack,
        .needs_dynamic_align = needs_dynamic_align,
        .locals_use_rsp = locals_use_rsp,
        .allow_jump_table = allow_jump_table,
        .use_rethunk = use_rethunk,
        .use_retpoline_calls = use_retpoline_calls,
        .use_retpoline_branches = use_retpoline_branches,
        .stack_align = stack_align,
        .hoisted_pool = hoisted_pool.items,
        .hoist_starts = hoist_ranges,
        .bypass_target = bypass_target,
        .block_emit_pos = block_emit_pos,
    };
    errdefer e.deinit();

    // 4. Optional cold-call shrink-wrapping when `!has_frame` and no incoming stack args exist.
    const has_prologue_work = (saved_gp.len > 0) or (saved_fp.len > 0) or (sub_rsp_bytes > 0) or (call_stack_aligned > 0);
    var sw = try shrink_wrap.ShrinkWrapPlan.plan(
        gpa,
        vfunc,
        isel_res,
        alloc,
        emit_order,
        block_emit_pos,
        bypass_target,
        has_frame,
        has_prologue_work,
        sub_rsp_bytes,
        call_stack_aligned,
        alloc.used_callee_saved_gp,
        effective_used_callee_saved_fp,
        saved_fp.len > 0,
        target_entry_edits,
        hoist_ranges,
        hoisted_pool.items,
        tramp_skip_mask,
    );
    defer sw.deinit(gpa);
    const in_cold = sw.in_cold;
    const cold_entry_targets = &sw.cold_entry_targets;
    const cold_entry_mir = sw.cold_entry_mir;
    const cold_exit_targets = &sw.cold_exit_targets;
    const cold_exit_mir = sw.cold_exit_mir;
    const shrink_wrapped = sw.shrink_wrapped;
    const allow_cold_rejoin = sw.allow_cold_rejoin;
    const deferred_copies = sw.deferred_copies;
    const deferred_len = sw.deferred_len;
    const cs_remap_active = sw.cs_remap_active;
    const cs_remap_tbl = sw.cs_remap_tbl;
    const deferred_entry_skip_mask = sw.deferred_entry_skip_mask;
    const deferred_entry_iid = sw.deferred_entry_iid;
    // 4c. Emit prologue (always emit CFI directives so `.eh_frame` unwind tables work even under `-fstrip`).
    if (use_ibt) {
        try e.asmNone(.{ ._64, .endbr });
    }
    if (!shrink_wrapped) {
        if (has_frame) {
            try e.asmR(.{ ._, .push }, .rbp);
            _ = try e.addInst(.{ .tag = .pseudo, .ops = .pseudo_cfi_adjust_cfa_offset_i_s, .data = .{ .i = .{ .i = 8 } } });
            _ = try e.addInst(.{ .tag = .pseudo, .ops = .pseudo_cfi_rel_offset_ri_s, .data = .{ .ri = .{ .r1 = .rbp, .i = 0 } } });
            try e.asmRR(.{ ._, .mov }, .rbp, .rsp);
            _ = try e.addInst(.{ .tag = .pseudo, .ops = .pseudo_cfi_def_cfa_register_r, .data = .{ .r = .{ .r1 = .rbp } } });
            for (saved_gp) |reg| {
                try e.asmR(.{ ._, .push }, reg);
            }
            if (locals_use_rsp) {
                // Over-aligned local stack slots (`align(32)` / `align(64)`): align `rsp` BEFORE
                // subtracting the aligned local+call-stack frame so `[rsp + disp]` is strictly
                // `stack_align`-aligned, while `rbp` stays anchored for epilogue teardown and
                // incoming stack parameters (`[rbp + 16 + off]`).
                try e.asmRI_s(.{ ._, .@"and" }, .rsp, -@as(i32, @intCast(stack_align)));
                const total_sub: u32 = sub_rsp_bytes + call_stack_aligned;
                if (needs_stack_probe and total_sub > 0 and total_sub + stack_align > 4096) {
                    // Touch `[rsp]` after `and rsp, -stack_align` so if dynamic alignment stepped
                    // into Windows' 4 KiB guard page, it is committed before `emitSubRsp` subtracts
                    // `total_sub` (which only probes internally when `total_sub > 4096`).
                    try e.asmMR(.{ ._, .@"test" }, regMem(.rsp, 0, .dword), .esp);
                }
                try e.emitSubRsp(total_sub, needs_stack_probe);
            } else if (needs_dynamic_align) {
                try e.emitSubRsp(sub_rsp_bytes, needs_stack_probe);
                if (needs_stack_probe and sub_rsp_bytes > 0 and sub_rsp_bytes + stack_align + call_stack_aligned > 4096) {
                    // Touch the current stack page before dynamic alignment + outgoing call frame
                    // so the combined adjustment can never leap over Windows' 4 KiB guard page.
                    try e.asmMR(.{ ._, .@"test" }, regMem(.rsp, 0, .dword), .esp);
                }
                try e.asmRI_s(.{ ._, .@"and" }, .rsp, -@as(i32, @intCast(stack_align)));
                try e.emitSubRsp(call_stack_aligned, needs_stack_probe);
            } else {
                const total_sub: u32 = sub_rsp_bytes + call_stack_aligned;
                try e.emitSubRsp(total_sub, needs_stack_probe);
            }
            // Save Win64 callee-saved XMM registers (`xmm6..xmm15`) into their 16B-aligned
            // slots after `rsp` is allocated and probed.
            const xmm_mov_tag: Mir.Inst.FixedTag = if (has_avx) .{ .v_dqa, .mov } else .{ ._dqa, .mov };
            for (saved_fp, 0..) |reg, fi| {
                const disp = if (locals_use_rsp)
                    saved_fp_base_disp + @as(i32, @intCast(fi)) * 16
                else
                    saved_fp_base_disp - @as(i32, @intCast(fi)) * 16;
                try e.asmMR(xmm_mov_tag, e.frameMem(disp, .xword), reg);
            }
        } else {
            try e.emitFramelessPrologue();
        }
    }

    // 5. Emit blocks in loop-aware hot-path layout order (with cold-entry stubs between `F` and `C`).
    const block_mir_start = try gpa.alloc(Mir.Inst.Index, num_blocks);
    defer gpa.free(block_mir_start);
    @memset(block_mir_start, 0);

    var patches: std.ArrayListUnmanaged(JmpPatch) = .empty;
    defer patches.deinit(gpa);

    var table_patches: std.ArrayListUnmanaged(TablePatch) = .empty;
    defer table_patches.deinit(gpa);

    // Reusable per-block scratch buffers for spill memory-operand / RMW folding
    // and post-fold no-op save+restore cancellation (zero per-block heap churn).
    var blk_folded_src: std.ArrayListUnmanaged(?Emitter.FoldedSpill) = .empty;
    defer blk_folded_src.deinit(gpa);
    var blk_folded_rmw: std.ArrayListUnmanaged(?Emitter.FoldedRmw) = .empty;
    defer blk_folded_rmw.deinit(gpa);
    var blk_before_skip: std.ArrayListUnmanaged(u64) = .empty;
    defer blk_before_skip.deinit(gpa);
    var blk_after_skip: std.ArrayListUnmanaged(u64) = .empty;
    defer blk_after_skip.deinit(gpa);
    const slot_dead_w = try gpa.alloc(u8, alloc.spill_slots.len);
    defer gpa.free(slot_dead_w);

    // Decide whether a shrink-wrapped function's entire `C` region is strictly cold (every block
    // in `C` is provably cold via `trap`/`unreach`/`@branchHint(.cold)`/cold propagation) and thus
    // eligible for `.text.unlikely` out-of-line splitting. Normal returning non-leaf slow paths
    // (e.g. `AllocSetAlloc` bump-pointer allocation, `smgrnblocks`, `cost_qual_eval_walker`) stay
    // shrink-wrapped (0-push fast path in `F`) while keeping `C` inline in `.text`, and any
    // trailing strictly-cold error suffix at the end of `C` can still split via `non_sw_cold_tail_start`.
    const entry_is_cold = emit_order.len > 0 and block_is_cold[emit_order[0].index()];
    const shrink_wrap_c_is_cold = !entry_is_cold and shrink_wrapped and block_order.isShrinkWrapColdTail(
        emit_order,
        in_cold,
        block_is_cold,
    );

    // Identify any contiguous strictly-cold tail suffix (`[s..emit_order.len)`, `s > 0`) for
    // ELF `.text.unlikely` cold-section splitting when `shrink_wrap_c_is_cold` is false
    // (skip when whole function is already cold). When `shrink_wrapped == true`, keep `s`
    // strictly inside `C` (`in_cold[emit_order[s - 2]]`) so `fast_bare_ret_mir`,
    // `cold_entry_stubs`, and any `cold_exit_targets` rejoin stubs stay in hot `.text`
    // with consistent post-prologue CFI entering `[s..emit_order.len)`.
    var non_sw_cold_tail_start: ?usize = null;
    if (!entry_is_cold and !shrink_wrap_c_is_cold and emit_order.len >= 2) {
        var s = emit_order.len;
        while (s > 1 and block_is_cold[emit_order[s - 1].index()] and
            (!shrink_wrapped or in_cold[emit_order[s - 2].index()])) : (s -= 1)
        {}
        if (s < emit_order.len) non_sw_cold_tail_start = s;
    }

    var candidate_cold_split: ?Mir.Inst.Index = null;
    // Precompute the union of deferred callee-saved and original caller-saved GP registers so
    // `coldExitTargetIgnoresDeferred` can omit dead `mov orig, cs` restores in cold-exit stubs
    // jumping to terminal `.ret` blocks in `F` that never read any deferred register.
    var deferred_reg_mask: u64 = 0;
    for (deferred_copies[0..deferred_len]) |dc| {
        deferred_reg_mask |= dc.cs.mask() | dc.orig.mask();
    }

    var emitted_cold_stubs = false;
    var emitted_cold_exit_stubs = false;
    for (emit_order, 0..) |bid, order_idx| {
        const cur_in_cold = shrink_wrapped and in_cold[bid.index()];
        const cur_in_non_sw_cold = non_sw_cold_tail_start != null and order_idx >= non_sw_cold_tail_start.?;
        if (non_sw_cold_tail_start != null and order_idx == non_sw_cold_tail_start.? and candidate_cold_split == null) {
            // Emit shrink-wrapped `C -> F` cold-exit epilogue stubs right BEFORE the strictly-cold
            // `.text.unlikely` tail so hot rejoin epilogues stay in `.text` (ending with an
            // unconditional `jmp` and restored post-prologue CFI) while strictly-cold error/trap
            // blocks split cleanly into `<fn>.cold`.
            if (shrink_wrapped and allow_cold_rejoin and cold_exit_targets.items.len > 0 and !emitted_cold_exit_stubs) {
                emitted_cold_exit_stubs = true;
                e.suppress_epilogue = false;
                e.cur_in_cold_region = false;
                e.fast_cs_remap_active = false;
                const total_sub: u32 = e.sub_rsp_bytes + e.call_stack_aligned;
                for (cold_exit_targets.items) |tgt| {
                    _ = try e.addInst(.{ .tag = .pseudo, .ops = .pseudo_cfi_remember_state_none, .data = .{ .none = .{} } });
                    e.last_cmp.clear();
                    e.cur_block_mir_start = @intCast(e.insts.len);
                    cold_exit_mir[tgt.index()] = @intCast(e.insts.len);
                    if (!shrink_wrap.targetIgnoresDeferred(vfunc, alloc, target_entry_edits, hoist_ranges, hoisted_pool.items, tgt, deferred_reg_mask)) {
                        for (deferred_copies[0..deferred_len]) |dc| {
                            try e.asmRR(.{ ._, .mov }, xtarget.gpReg64(dc.orig), xtarget.gpReg64(dc.cs));
                        }
                    }
                    if (total_sub > 0) {
                        try e.asmRI_s(.{ ._, .add }, .rsp, @intCast(total_sub));
                        _ = try e.addInst(.{ .tag = .pseudo, .ops = .pseudo_cfi_adjust_cfa_offset_i_s, .data = .{ .i = .{ .i = @bitCast(-@as(i32, @intCast(total_sub))) } } });
                    }
                    var gi: usize = e.saved_gp.len;
                    while (gi > 0) {
                        gi -= 1;
                        const reg = e.saved_gp[gi];
                        try e.asmR(.{ ._, .pop }, reg);
                        _ = try e.addInst(.{ .tag = .pseudo, .ops = .pseudo_cfi_adjust_cfa_offset_i_s, .data = .{ .i = .{ .i = @bitCast(@as(i32, -8)) } } });
                        _ = try e.addInst(.{ .tag = .pseudo, .ops = .pseudo_cfi_restore_r, .data = .{ .r = .{ .r1 = reg } } });
                    }
                    const j_idx = try e.asmJmpPlaceholder();
                    try patches.append(gpa, .{ .mir_idx = j_idx, .target = tgt });
                    _ = try e.addInst(.{ .tag = .pseudo, .ops = .pseudo_cfi_restore_state_none, .data = .{ .none = .{} } });
                }
            }
            candidate_cold_split = @intCast(e.insts.len);
        }
        if (shrink_wrapped and cur_in_cold and !emitted_cold_stubs) {
            emitted_cold_stubs = true;
            // Emit shared bare `ret` stubs (keyed by `ymm_in[tgt]`) at the end of `F` when any
            // fast branch targets a pure void-`ret` block dragged into `C` by a sibling cold path
            // (e.g. PostgreSQL `ResourceOwnerForgetLock`: `jg` hits bare `ret` directly instead of
            // `push;push;sub;pop;pop;ret`). Precompute `last_stub_idx` over NON-redirected entries
            // so the last emitted cold-entry stub always leaves DWARF CFI in post-prologue state.
            var fast_bare_ret_mir: [2]?Mir.Inst.Index = .{ null, null };
            var last_stub_idx: ?usize = null;
            const bare_helpers = struct {
                fn isPureVoidRet(
                    vf: *const mach.VFunc,
                    al: *const regalloc.AllocResult,
                    te_edits: []const []const Edit,
                    h_ranges: []const HoistRange,
                    tgt: MBlockId,
                ) bool {
                    const tblk = vf.blockConst(tgt);
                    if (tblk.insts.items.len != 1 or te_edits[tgt.index()].len != 0 or h_ranges[tgt.index()].len != 0) return false;
                    const tiid = tblk.insts.items[0];
                    const tvi = vf.insts.items[tiid.index()];
                    return @as(X86Op, @fromBackingInt(@intCast(tvi.arch_op))) == .ret and
                        tvi.operands.len == 0 and al.beforeInstEdits(tiid).len == 0;
                }
            };
            for (cold_entry_targets.items, 0..) |tgt, ei| {
                if (bare_helpers.isPureVoidRet(vfunc, alloc, target_entry_edits, hoist_ranges, tgt)) {
                    const need_vzu = if (ymm_in) |yi| yi[tgt.index()] else false;
                    const slot = &fast_bare_ret_mir[@intFromBool(need_vzu)];
                    if (slot.* == null) {
                        e.last_cmp.clear();
                        e.cur_block_mir_start = @intCast(e.insts.len);
                        slot.* = @intCast(e.insts.len);
                        const saved_sup = e.suppress_epilogue;
                        const saved_ymm = e.ymm_dirty;
                        e.suppress_epilogue = true;
                        e.ymm_dirty = need_vzu;
                        try e.emitEpilogueAndRet();
                        e.ymm_dirty = saved_ymm;
                        e.suppress_epilogue = saved_sup;
                    }
                    cold_entry_mir[tgt.index()] = slot.*.?;
                } else {
                    last_stub_idx = ei;
                }
            }
            // Start of the cold shrink-wrapped region (right after any hot `fast_bare_ret_mir`
            // stubs and strictly before the first cold-entry prologue stub's CFI directives)
            // when `shrink_wrap_c_is_cold` confirms `C` is a genuine cold slow/error path.
            if (shrink_wrap_c_is_cold) {
                candidate_cold_split = @intCast(e.insts.len);
            }
            // Emit cold-entry prologue stubs between `F` (CFA=rsp+8) and `C` (post-prologue).
            // All stubs except the last wrap their CFI adjustments in `remember_state`/`restore_state`
            // so the persistent CFI state entering `C` matches the post-prologue frame.
            for (cold_entry_targets.items, 0..) |tgt, ei| {
                if (bare_helpers.isPureVoidRet(vfunc, alloc, target_entry_edits, hoist_ranges, tgt)) {
                    continue;
                }
                const is_last = (last_stub_idx != null and ei == last_stub_idx.?);
                const falls_into_tgt = is_last and (tgt == bid);
                if (!is_last) {
                    _ = try e.addInst(.{ .tag = .pseudo, .ops = .pseudo_cfi_remember_state_none, .data = .{ .none = .{} } });
                }
                e.last_cmp.clear();
                e.cur_block_mir_start = @intCast(e.insts.len);
                cold_entry_mir[tgt.index()] = @intCast(e.insts.len);
                try e.emitFramelessPrologue();
                for (deferred_copies[0..deferred_len]) |dc| {
                    try e.asmRR(.{ ._, .mov }, xtarget.gpReg64(dc.cs), xtarget.gpReg64(dc.orig));
                }
                if (!falls_into_tgt) {
                    const j_idx = try e.asmJmpPlaceholder();
                    try patches.append(gpa, .{ .mir_idx = j_idx, .target = tgt, .from_in_fast = false });
                }
                if (!is_last) {
                    _ = try e.addInst(.{ .tag = .pseudo, .ops = .pseudo_cfi_restore_state_none, .data = .{ .none = .{} } });
                }
            }
        }
        e.suppress_epilogue = shrink_wrapped and !cur_in_cold;
        e.cur_in_cold_region = cur_in_cold or cur_in_non_sw_cold;
        e.fast_cs_remap_active = shrink_wrapped and !cur_in_cold and cs_remap_active;
        e.fast_cs_remap = cs_remap_tbl;

        const raw_next_bid: ?MBlockId = if (order_idx + 1 < emit_order.len)
            emit_order[order_idx + 1]
        else
            null;
        // Never fall through across either a shrink-wrapped `F -> C` boundary (which would skip
        // the cold-entry prologue stubs) or a non-shrink-wrapped hot -> cold-tail split boundary.
        const crosses_cold_split = (shrink_wrapped and !cur_in_cold and raw_next_bid != null and in_cold[raw_next_bid.?.index()]) or
            (non_sw_cold_tail_start != null and order_idx + 1 == non_sw_cold_tail_start.?);
        const next_bid: ?MBlockId = if (crosses_cold_split) null else raw_next_bid;
        const p_start = patches.items.len;
        const tp_start = table_patches.items.len;
        e.last_cmp.clear();
        e.cur_block_mir_start = @intCast(e.insts.len);
        block_mir_start[bid.index()] = @intCast(e.insts.len);
        e.ymm_dirty = if (ymm_in) |yi| yi[bid.index()] else false;

        // Emit incoming edge edits placed at target entry.
        if (target_entry_edits[bid.index()].len > 0) {
            try e.emitEdits(target_entry_edits[bid.index()]);
            if (any_ymm_vreg and editsTouchYmm(target_entry_edits[bid.index()])) e.ymm_dirty = true;
        }

        const blk = vfunc.blockConst(bid);
        const sf_ctx: spill_fold.SpillFoldCtx = .{
            .gpa = e.gpa,
            .isel_res = e.isel_res,
            .alloc = e.alloc,
            .spill_disps = e.spill_disps,
            .has_avx = e.has_avx,
            .has_avx2 = e.has_avx2,
            .fast_cs_remap_active = e.fast_cs_remap_active,
            .fast_cs_remap = &e.fast_cs_remap,
        };
        try sf_ctx.planBlockSpillFolds(
            bid,
            blk,
            &blk_folded_src,
            &blk_folded_rmw,
            &blk_before_skip,
            &blk_after_skip,
            slot_dead_w,
        );

        for (blk.insts.items, 0..) |iid, inst_i| {
            if (alloc.isInstRematSkipped(vfunc, iid)) continue;
            const inst = vfunc.insts.items[iid.index()];
            if (inst.flags.is_terminator and blk.succs.items.len == 1 and
                regalloc.AllocResult.edgePlacement(vfunc, bid) == .before_terminator)
            {
                const e_edits = alloc.edgeEdits(bid, 0);
                try e.emitEdits(e_edits);
                if (any_ymm_vreg and editsTouchYmm(e_edits)) e.ymm_dirty = true;
            }
            const before_edits = alloc.beforeInstEdits(iid);
            const after_edits = alloc.afterInstEdits(iid);
            const b_skip = blk_before_skip.items[inst_i];
            const a_skip = blk_after_skip.items[inst_i] | (if (e.fast_cs_remap_active and iid == deferred_entry_iid) deferred_entry_skip_mask else 0);
            const inst_uses_r10 = blk_r10: {
                const op_range = vfunc.insts.items[iid.index()].operands;
                const ops = vfunc.operands.items[op_range.start .. op_range.start + op_range.len];
                const regs = alloc.operand_regs[op_range.start .. op_range.start + op_range.len];
                for (ops, regs) |op, pr| {
                    if (op.kind == .use and pr == xtarget.gp.r10) break :blk_r10 true;
                }
                break :blk_r10 false;
            };
            const b_scratch_live: Emitter.ScratchOutLiveness = if (inst_uses_r10) .live else .dead;
            try e.emitEditsSkipping(before_edits, b_skip, b_scratch_live);
            if (any_ymm_vreg and editsTouchYmmSkipping(before_edits, b_skip)) e.ymm_dirty = true;
            try e.emitVInst(bid, iid, next_bid, blk_folded_src.items[inst_i], blk_folded_rmw.items[inst_i], &patches, &table_patches);
            if (any_ymm_vreg and instTouchesYmm(vfunc, iid)) e.ymm_dirty = true;
            try e.emitEditsSkipping(after_edits, a_skip, .dead);
            if (any_ymm_vreg and editsTouchYmmSkipping(after_edits, a_skip)) e.ymm_dirty = true;
        }

        if (blk.is_trampoline) {
            assert(blk.succs.items.len == 1);
            const skip_m = tramp_skip_mask[bid.index()];
            if (skip_m == 0) {
                try e.emitEdits(alloc.edgeEdits(bid, 0));
            } else {
                for (alloc.edgeEdits(bid, 0), 0..) |ed, ei| {
                    if (ei < 32 and (skip_m & (@as(u32, 1) << @intCast(ei))) != 0) continue;
                    try e.emitEdits((&ed)[0..1]);
                }
            }
            const tgt = e.resolveBypass(blk.succs.items[0].target);
            if (next_bid == null or next_bid.? != tgt) {
                const j_idx = try e.asmJmpPlaceholder();
                try patches.append(gpa, .{ .mir_idx = j_idx, .target = tgt });
            }
        }
        if (shrink_wrapped and !cur_in_cold) {
            for (patches.items[p_start..]) |*p| p.from_in_fast = true;
            for (table_patches.items[tp_start..]) |*tp| tp.from_in_fast = true;
        } else if (shrink_wrapped and cur_in_cold and allow_cold_rejoin) {
            for (patches.items[p_start..]) |*p| p.from_in_cold = true;
            for (table_patches.items[tp_start..]) |*tp| tp.from_in_cold = true;
        }
    }
    e.suppress_epilogue = false;
    e.fast_cs_remap_active = false;

    // Emit cold-exit epilogue stubs for `C -> F` rejoin edges.
    // Each stub restores deferred entry-arg registers (`mov orig, cs`), tears down the
    // frameless stack frame with exact `.eh_frame` CFI restores wrapped in `remember_state`/
    // `restore_state`, and jumps back to `tgt in F`.
    if (shrink_wrapped and allow_cold_rejoin and cold_exit_targets.items.len > 0 and !emitted_cold_exit_stubs) {
        const total_sub: u32 = e.sub_rsp_bytes + e.call_stack_aligned;
        for (cold_exit_targets.items) |tgt| {
            _ = try e.addInst(.{ .tag = .pseudo, .ops = .pseudo_cfi_remember_state_none, .data = .{ .none = .{} } });
            e.last_cmp.clear();
            e.cur_block_mir_start = @intCast(e.insts.len);
            cold_exit_mir[tgt.index()] = @intCast(e.insts.len);
            if (!shrink_wrap.targetIgnoresDeferred(vfunc, alloc, target_entry_edits, hoist_ranges, hoisted_pool.items, tgt, deferred_reg_mask)) {
                for (deferred_copies[0..deferred_len]) |dc| {
                    try e.asmRR(.{ ._, .mov }, xtarget.gpReg64(dc.orig), xtarget.gpReg64(dc.cs));
                }
            }
            if (total_sub > 0) {
                try e.asmRI_s(.{ ._, .add }, .rsp, @intCast(total_sub));
                _ = try e.addInst(.{ .tag = .pseudo, .ops = .pseudo_cfi_adjust_cfa_offset_i_s, .data = .{ .i = .{ .i = @bitCast(-@as(i32, @intCast(total_sub))) } } });
            }
            var gi: usize = e.saved_gp.len;
            while (gi > 0) {
                gi -= 1;
                const reg = e.saved_gp[gi];
                try e.asmR(.{ ._, .pop }, reg);
                _ = try e.addInst(.{ .tag = .pseudo, .ops = .pseudo_cfi_adjust_cfa_offset_i_s, .data = .{ .i = .{ .i = @bitCast(@as(i32, -8)) } } });
                _ = try e.addInst(.{ .tag = .pseudo, .ops = .pseudo_cfi_restore_r, .data = .{ .r = .{ .r1 = reg } } });
            }
            const j_idx = try e.asmJmpPlaceholder();
            try patches.append(gpa, .{ .mir_idx = j_idx, .target = tgt });
            _ = try e.addInst(.{ .tag = .pseudo, .ops = .pseudo_cfi_restore_state_none, .data = .{ .none = .{} } });
        }
    }

    // Ensure any jump targeting a trailing empty/unreach block resolves to a valid MIR index.
    var needs_tail_ud2 = false;
    for (patches.items) |p| {
        const tgt = e.resolveBypass(p.target);
        const dest = if (shrink_wrapped and p.from_in_fast and in_cold[tgt.index()])
            cold_entry_mir[tgt.index()]
        else if (shrink_wrapped and p.from_in_cold and !in_cold[tgt.index()])
            cold_exit_mir[tgt.index()]
        else
            block_mir_start[tgt.index()];
        if (dest >= e.insts.len) {
            needs_tail_ud2 = true;
            break;
        }
    }
    if (!needs_tail_ud2) {
        for (table_patches.items) |tp| {
            const tgt = e.resolveBypass(tp.target);
            const dest = if (shrink_wrapped and tp.from_in_fast and in_cold[tgt.index()])
                cold_entry_mir[tgt.index()]
            else if (shrink_wrapped and tp.from_in_cold and !in_cold[tgt.index()])
                cold_exit_mir[tgt.index()]
            else
                block_mir_start[tgt.index()];
            if (dest >= e.insts.len) {
                needs_tail_ud2 = true;
                break;
            }
        }
    }
    if (!needs_tail_ud2 and e.max_internal_jmp_target >= e.insts.len) {
        needs_tail_ud2 = true;
    }
    if (needs_tail_ud2) {
        try e.asmNone(.{ ._2, .ud });
    }

    // 6. Patch jump targets & jump tables.
    const inst_datas = e.insts.items(.data);
    for (patches.items) |p| {
        const tgt = e.resolveBypass(p.target);
        inst_datas[p.mir_idx].inst.inst = if (shrink_wrapped and p.from_in_fast and in_cold[tgt.index()])
            cold_entry_mir[tgt.index()]
        else if (shrink_wrapped and p.from_in_cold and !in_cold[tgt.index()])
            cold_exit_mir[tgt.index()]
        else
            block_mir_start[tgt.index()];
    }
    for (table_patches.items) |tp| {
        const tgt = e.resolveBypass(tp.target);
        e.table.items[tp.table_idx] = if (shrink_wrapped and tp.from_in_fast and in_cold[tgt.index()])
            cold_entry_mir[tgt.index()]
        else if (shrink_wrapped and tp.from_in_cold and !in_cold[tgt.index()])
            cold_exit_mir[tgt.index()]
        else
            block_mir_start[tgt.index()];
    }

    // Validate `candidate_cold_split` BEFORE appending trailing `.pseudo_dbg_end_none`:
    // requires non-empty hot prefix ending in no-fallthrough, >= 6 real MIR insts in cold,
    // reachable from hot, zero jump-table entries/uses in cold, and zero cross-split `.rip_inst`.
    const cold_split_idx: ?u32 = if (candidate_cold_split) |si|
        validateColdSplitIdx(e.insts.slice(), e.extra.items, e.table.items, si)
    else
        null;

    // Terminate `.debug_line` sequence when debug info is enabled (`!strip`).
    if (!strip) {
        _ = try e.addInst(.{
            .tag = .pseudo,
            .ops = .pseudo_dbg_end_none,
            .data = .{ .none = .{} },
        });
    }

    // Allocate/shrink `extra`, `table`, and `string_bytes` BEFORE detaching `e.insts` so OOM never leaks.
    const extra_owned = try e.extra.toOwnedSlice(gpa);
    errdefer gpa.free(extra_owned);
    const table_owned = try e.table.toOwnedSlice(gpa);
    errdefer gpa.free(table_owned);
    const string_bytes_owned = try e.string_bytes.toOwnedSlice(gpa);
    return .{
        .mir = .{
            .instructions = e.insts.toOwnedSlice(),
            .extra = extra_owned,
            .string_bytes = string_bytes_owned,
            .locals = &.{},
            .table = table_owned,
            .table_rel32 = table_owned.len > 0,
            .cold_split_idx = cold_split_idx,
            .frame_locs = .empty,
            .trace_origins = &.{},
        },
        .total_stack_bytes = layout.totalStackBytes(e.max_transient_push_bytes),
        .has_frame = layout.has_frame,
        .saved_gp_bytes = layout.saved_bytes,
        .sub_rsp_bytes = layout.sub_rsp_bytes,
        .call_stack_bytes = layout.call_stack_aligned,
        .dynamic_align_pad_bytes = layout.dynamic_align_pad_bytes,
        .transient_push_bytes = e.max_transient_push_bytes,
        .shrink_wrapped = shrink_wrapped,
    };
}


/// Block-local x86_64 EFLAGS cache tracking the most recent live `cmp lhs, rhs` or
/// `cmp lhs, imm32` whose operands and EFLAGS have not been modified since.
///
/// Maintained centrally inside `Emitter.addInst` via a strict allowlist of EFLAGS-preserving
/// MIR tags (`mov`, `movzx`, `movsx`, `lea`, `set`, `cmov`, `nop`, debug/CFI pseudos) so no
/// intervening instruction or regalloc edit (e.g. `xor r32, r32` zeroing) can silently
/// clobber EFLAGS or overwrite a compared register.
const LastCmp = struct {
    kind: enum { none, rr, ri, zero_full, zero_zf } = .none,
    lhs: Register = .rax,
    rhs: Register = .rax,
    imm32: i32 = 0,

    fn clear(self: *LastCmp) void {
        self.kind = .none;
    }

    fn matchRR(self: *const LastCmp, lhs: Register, rhs: Register, cond: ir.ICmpCond) ?ir.ICmpCond {
        if (self.kind != .rr) return null;
        if (self.lhs == lhs and self.rhs == rhs) return cond;
        if (self.lhs == rhs and self.rhs == lhs) return cond.swap();
        return null;
    }

    /// Returns true iff the current EFLAGS already represent `cmp lhs, imm32` for `cond`:
    /// - `.ri`: exact prior `cmp lhs, imm32` (all predicates).
    /// - `.zero_full`: prior `and`/`or`/`xor`/`test r, r` into `lhs` (CF=0, OF=0, exact SF/ZF/PF,
    ///   100% identical to `cmp lhs, 0` / `test lhs, lhs` for all predicates).
    /// - `.zero_zf`: prior `add`/`sub` into `lhs` (OF/CF may be set on overflow, so ONLY ZF-only
    ///   `eq`/`ne` predicates are valid).
    fn matchRI(self: *const LastCmp, lhs: Register, imm32: i32, cond: ir.ICmpCond) bool {
        return switch (self.kind) {
            .ri => self.lhs == lhs and self.imm32 == imm32,
            .zero_full => imm32 == 0 and self.lhs == lhs,
            .zero_zf => imm32 == 0 and self.lhs == lhs and (cond == .eq or cond == .ne),
            .none, .rr => false,
        };
    }

    fn touchesTrackedReg(self: *const LastCmp, reg: Register) bool {
        if (self.kind == .none) return false;
        if (reg.class() != .general_purpose) return false;
        const r64 = reg.to64();
        if (r64 == self.lhs.to64()) return true;
        if (self.kind == .rr and r64 == self.rhs.to64()) return true;
        return false;
    }
};

const Emitter = struct {
    gpa: Allocator,
    ssa_func: *const ir.Func,
    isel_res: *const isel.IselResult,
    alloc: *const regalloc.AllocResult,
    slot_disps: []const i32,
    spill_disps: []const i32,
    saved_gp: []const Register,
    saved_fp: []const Register,
    saved_bytes: i32,
    saved_fp_base_disp: i32,
    arg_addr_base_disp: i32,
    sub_rsp_bytes: u32,
    call_stack_aligned: u32,
    has_ssse3: bool,
    has_sse4_1: bool,
    has_sse4_2: bool,
    has_avx: bool,
    has_avx2: bool,
    has_avx512f: bool,
    has_avx512vl: bool,
    has_avx512bw: bool,
    has_avx512dq: bool,
    has_avx512vbmi: bool,
    has_avx512vbmi2: bool,
    has_avx512vnni: bool,
    has_avx512vpopcntdq: bool,
    has_avx512bitalg: bool,
    has_prfchw: bool,
    /// True iff any 256-bit YMM register may have dirty upper 128 bits at the current emission point.
    ymm_dirty: bool,
    has_frame: bool,
    suppress_epilogue: bool = false,
    cur_in_cold_region: bool = false,
    /// Shared epilogue tail-merge anchors indexed by `[in_cold_region][ymm_dirty]` so multiple
    /// return blocks sharing an identical frame teardown and CFI state jump to one epilogue.
    shared_epi_mir: [2][2]?Mir.Inst.Index = .{ .{ null, null }, .{ null, null } },
    /// Shared indirect tail-call epilogue anchors indexed by `[in_cold_region][callee_phys_reg]`
    /// so functions with multiple indirect tail-call sites (e.g. `expression_tree_walker_impl`)
    /// share one `add rsp; pop...; jmp *%reg` stub instead of duplicating epilogues and
    /// thrashing the indirect branch predictor.
    shared_tail_ind_mir: [2][16]?Mir.Inst.Index = .{ @splat(null), @splat(null) },
    fast_cs_remap_active: bool = false,
    fast_cs_remap: [16]PhysReg = undefined,
    has_calls: bool,
    needs_dynamic_align: bool,
    locals_use_rsp: bool = false,
    allow_jump_table: bool,
    use_rethunk: bool,
    use_retpoline_calls: bool,
    use_retpoline_branches: bool,
    stack_align: u32,
    hoisted_pool: []const Edit,
    hoist_starts: []const HoistRange,
    bypass_target: []const MBlockId,
    /// Per-block emission position in `emit_order` (`maxInt(u32)` if skipped), used by
    /// `emitCondBranch` to detect loop backedges when neither branch target is `next_bid`.
    block_emit_pos: []const u32,
    max_transient_push_bytes: u32 = 0,
    rethunk_str: ?Mir.NullTerminatedString = null,
    memcpy_str: ?Mir.NullTerminatedString = null,
    memmove_str: ?Mir.NullTerminatedString = null,
    memset_str: ?Mir.NullTerminatedString = null,
    /// Per-register interned `__x86_indirect_thunk_<reg>` symbol offsets for the
    /// 15 non-`rsp` 64-bit GPRs, avoiding duplicate strings across indirect calls/jumps.
    indirect_thunk_strs: [15]?Mir.NullTerminatedString = @splat(null),
    /// Block-local EFLAGS tracker for redundant `cmp` elimination (e.g. `btint4cmp`).
    last_cmp: LastCmp = .{},
    /// MIR start index of the current basic block / stub so intra-block peepholes (e.g.
    /// duplicate `xor r32, r32` elimination) never coalesce across branch targets.
    cur_block_mir_start: Mir.Inst.Index = 0,
    /// Highest MIR instruction index targeted by any intra-VInst local jump (e.g. dynamic
    /// `memset` or `u64 -> fp` `done` labels), so `emitMir` appends a trailing `ud2` whenever
    /// such a VInst is immediately followed by an empty `.unreach` block at the end of a function.
    max_internal_jmp_target: Mir.Inst.Index = 0,

    insts: std.MultiArrayList(Mir.Inst) = .empty,
    extra: std.ArrayListUnmanaged(u32) = .empty,
    table: std.ArrayListUnmanaged(Mir.Inst.Index) = .empty,
    string_bytes: std.ArrayListUnmanaged(u8) = .empty,

    fn deinit(self: *Emitter) void {
        self.insts.deinit(self.gpa);
        self.extra.deinit(self.gpa);
        self.table.deinit(self.gpa);
        self.string_bytes.deinit(self.gpa);
    }

    inline fn remapGpFast(self: *const Emitter, pr: PhysReg) PhysReg {
        if (self.fast_cs_remap_active and pr.index() < 16) return self.fast_cs_remap[pr.index()];
        return pr;
    }

    /// Returns the active stack-frame base register for local slots, spills, and XMM saves
    /// (`.rsp` when frame pointer is omitted OR when over-aligned `align(32)`/`align(64)`
    /// locals sit below `and rsp, -stack_align`; `.rbp` otherwise).
    inline fn frameBaseReg(self: *const Emitter) Register {
        return if (!self.has_frame or self.locals_use_rsp) .rsp else .rbp;
    }

    /// Builds a base-relative memory operand `[rbp + disp]` or `[rsp + disp]` for local slots,
    /// RA spills, and saved XMM slots matching the function's active frame layout.
    inline fn frameMem(self: *const Emitter, disp: i32, size: bits.Memory.Size) bits.Memory {
        return regMem(self.frameBaseReg(), disp, size);
    }

    /// Builds a base-relative memory operand for incoming stack parameters (`arg_addr` / `load_arg`):
    /// ALWAYS uses `.rbp` (`[rbp + 16 + off]`) when `has_frame == true` so dynamic `and rsp, -32`
    /// realignment can never shift incoming stack parameter addresses, and `.rsp` when `!has_frame`.
    inline fn argFrameMem(self: *const Emitter, disp: i32, size: bits.Memory.Size) bits.Memory {
        return regMem(if (self.has_frame) .rbp else .rsp, disp, size);
    }

    /// Computes the validated base-relative displacement for IR `StackSlot` `slot` plus `add_disp`.
    /// Asserts that unused zero-size sentinels (`0` when `rbp`-addressed, `-1` when `rsp`-addressed)
    /// are never dereferenced.
    inline fn slotDisp(self: *const Emitter, slot: ir.SlotId, add_disp: i32) i32 {
        const base_disp = self.slot_disps[slot.index()];
        if (self.has_frame and !self.locals_use_rsp) {
            assert(base_disp < 0);
        } else {
            assert(base_disp >= 0);
        }
        return std.math.add(i32, base_disp, add_disp) catch unreachable;
    }

    /// Computes the base-relative displacement for incoming stack-passed argument offset `param_off`.
    inline fn argAddrDisp(self: *const Emitter, param_off: u32) i32 {
        return std.math.add(i32, self.arg_addr_base_disp, @as(i32, @intCast(param_off))) catch unreachable;
    }

    fn resolveBypass(self: *const Emitter, bid: MBlockId) MBlockId {
        var cur = bid;
        var steps: usize = 0;
        while (self.bypass_target[cur.index()] != .none and steps < self.bypass_target.len) : (steps += 1) {
            cur = self.bypass_target[cur.index()];
        }
        return cur;
    }

    fn addInst(self: *Emitter, inst: Mir.Inst) Allocator.Error!Mir.Inst.Index {
        const idx: Mir.Inst.Index = @intCast(self.insts.len);
        try self.insts.append(self.gpa, inst);
        switch (inst.tag) {
            .cmp => {
                if (inst.ops == .rr and inst.data.rr.r1.class() == .general_purpose and inst.data.rr.r2.class() == .general_purpose and inst.data.rr.r1.size() == inst.data.rr.r2.size()) {
                    self.last_cmp = .{
                        .kind = .rr,
                        .lhs = inst.data.rr.r1,
                        .rhs = inst.data.rr.r2,
                    };
                } else if (inst.ops == .ri_s and inst.data.ri.r1.class() == .general_purpose) {
                    self.last_cmp = .{
                        .kind = .ri,
                        .lhs = inst.data.ri.r1,
                        .imm32 = @bitCast(inst.data.ri.i),
                    };
                } else {
                    self.last_cmp.clear();
                }
            },
            // Bitwise GP ALU clears CF=0, OF=0 and sets SF/ZF/PF identically to `test dst, dst`.
            .@"and", .@"or", .xor => {
                const dst_opt: ?Register = switch (inst.ops) {
                    .rr => inst.data.rr.r1,
                    .ri_s, .ri_u => inst.data.ri.r1,
                    .rm => inst.data.rx.r1,
                    else => null,
                };
                if (dst_opt) |r1| {
                    if (r1.class() == .general_purpose) {
                        self.last_cmp = .{ .kind = .zero_full, .lhs = r1 };
                    } else {
                        self.last_cmp.clear();
                    }
                } else {
                    self.last_cmp.clear();
                }
            },
            .@"test" => {
                if (inst.ops == .rr and inst.data.rr.r1 == inst.data.rr.r2 and inst.data.rr.r1.class() == .general_purpose) {
                    self.last_cmp = .{ .kind = .zero_full, .lhs = inst.data.rr.r1 };
                } else {
                    self.last_cmp.clear();
                }
            },
            // `add`/`sub` set exact ZF=(dst==0) but may set OF/CF, so only `.eq`/`.ne` can reuse EFLAGS.
            .add, .sub => {
                const dst_opt: ?Register = switch (inst.ops) {
                    .rr => inst.data.rr.r1,
                    .ri_s, .ri_u => inst.data.ri.r1,
                    .rm => inst.data.rx.r1,
                    else => null,
                };
                if (dst_opt) |r1| {
                    if (r1.class() == .general_purpose) {
                        self.last_cmp = .{ .kind = .zero_zf, .lhs = r1 };
                    } else {
                        self.last_cmp.clear();
                    }
                } else {
                    self.last_cmp.clear();
                }
            },
            // Strict EFLAGS-preserving allowlist (Intel SDM Vol. 2). Any other opcode
            // (including shifts, mul, call, jumps) immediately clears `last_cmp`.
            .mov, .movzx, .movsx, .lea, .cmov => {
                if (self.last_cmp.kind != .none) {
                    switch (inst.ops) {
                        .rr => if (self.last_cmp.touchesTrackedReg(inst.data.rr.r1)) self.last_cmp.clear(),
                        .ri_s, .ri_u, .ri_64 => if (self.last_cmp.touchesTrackedReg(inst.data.ri.r1)) self.last_cmp.clear(),
                        .rm => if (self.last_cmp.touchesTrackedReg(inst.data.rx.r1)) self.last_cmp.clear(),
                        .mr, .mi_s, .mi_u => {},
                        else => self.last_cmp.clear(),
                    }
                }
            },
            .set => {
                if (self.last_cmp.kind != .none) {
                    switch (inst.ops) {
                        .r => if (self.last_cmp.touchesTrackedReg(inst.data.r.r1)) self.last_cmp.clear(),
                        .m => {},
                        else => self.last_cmp.clear(),
                    }
                }
            },
            .nop => {},
            .pseudo => switch (inst.ops) {
                .pseudo_dbg_line_line_column,
                .pseudo_dbg_prologue_end_none,
                .pseudo_dbg_end_none,
                .pseudo_cfi_adjust_cfa_offset_i_s,
                .pseudo_cfi_rel_offset_ri_s,
                .pseudo_cfi_def_cfa_register_r,
                .pseudo_cfi_def_cfa_offset_i_s,
                .pseudo_cfi_restore_r,
                .pseudo_cfi_remember_state_none,
                .pseudo_cfi_restore_state_none,
                => {},
                else => self.last_cmp.clear(),
            },
            else => self.last_cmp.clear(),
        }
        return idx;
    }

    fn addExtra(self: *Emitter, data: anytype) Allocator.Error!u32 {
        const idx: u32 = @intCast(self.extra.items.len);
        const info = @typeInfo(@TypeOf(data)).@"struct";
        try self.extra.ensureUnusedCapacity(self.gpa, info.field_names.len);
        inline for (info.field_names, info.field_types) |field_name, field_type| {
            const val = @field(data, field_name);
            const raw: u32 = switch (@typeInfo(field_type)) {
                .@"enum" => @backingInt(val),
                .@"struct" => @bitCast(val),
                .int => @bitCast(val),
                else => @compileError("unsupported extra field type: " ++ @typeName(field_type)),
            };
            self.extra.appendAssumeCapacity(raw);
        }
        return idx;
    }

    /// Emits a pre-encoded EVEX or `k0..k7` VEX instruction as `.pseudo_raw_bytes` in `extra`.
    ///
    /// Why: `Mir.Inst.Tag` is `enum(u8)` with 252/256 variants already occupied. Packing raw
    /// bytes into `Mir.extra` via `Data.bytes` keeps `Mir.Inst.Tag` untouched, preserves exact
    /// instruction lengths in `maxMirInstBytes` for rel8 short-jump relaxation, and routes all
    /// AVX-512 encodings through one Intel-SDM-exact encoder (`evex.zig`).
    fn emitRaw(self: *Emitter, enc: evex.EncodedInst) Allocator.Error!void {
        assert(enc.len > 0 and enc.len <= 15);
        const words = (@as(usize, enc.len) + 3) >> 2;
        const payload: u32 = @intCast(self.extra.items.len);
        try self.extra.ensureUnusedCapacity(self.gpa, words);
        var word_buf: [4]u32 = @splat(0);
        @memcpy(std.mem.sliceAsBytes(word_buf[0..words])[0..enc.len], enc.slice());
        self.extra.appendSliceAssumeCapacity(word_buf[0..words]);
        _ = try self.addInst(.{
            .tag = .pseudo,
            .ops = .pseudo_raw_bytes,
            .data = .{ .bytes = .{ .payload = payload, .len = enc.len } },
        });
    }

    inline fn frameEvexMem(self: *const Emitter, disp: i32) evex.MemAddr {
        return evex.MemAddr.baseDisp(@intCast(self.frameBaseReg().enc()), disp);
    }

    fn asmNone(self: *Emitter, tag: Mir.Inst.FixedTag) Allocator.Error!void {
        _ = try self.addInst(.{
            .tag = tag[1],
            .ops = .none,
            .data = .{ .none = .{ .fixes = tag[0] } },
        });
    }

    fn asmR(self: *Emitter, tag: Mir.Inst.FixedTag, r1: Register) Allocator.Error!void {
        assertLow16Vec(r1);
        _ = try self.addInst(.{
            .tag = tag[1],
            .ops = .r,
            .data = .{ .r = .{ .fixes = tag[0], .r1 = r1 } },
        });
    }

    fn asmRR(self: *Emitter, tag: Mir.Inst.FixedTag, r1: Register, r2: Register) Allocator.Error!void {
        assertLow16Vec(r1);
        assertLow16Vec(r2);
        // Intra-block peephole: elide back-to-back identical `xor r32, r32` zeroing idioms
        // (same register AND identical EFLAGS: ZF=1, CF=OF=SF=0, PF=1).
        if (tag[1] == .xor and tag[0] == ._ and r1 == r2 and r1.size() == .dword and
            self.insts.len > self.cur_block_mir_start)
        {
            const prev_idx = self.insts.len - 1;
            const prev_tag = self.insts.items(.tag)[prev_idx];
            const prev_ops = self.insts.items(.ops)[prev_idx];
            if (prev_tag == .xor and prev_ops == .rr) {
                const prev_rr = self.insts.items(.data)[prev_idx].rr;
                if (prev_rr.fixes == ._ and prev_rr.r1 == r1 and prev_rr.r2 == r2) return;
            }
        }
        _ = try self.addInst(.{
            .tag = tag[1],
            .ops = .rr,
            .data = .{ .rr = .{ .fixes = tag[0], .r1 = r1, .r2 = r2 } },
        });
    }

    fn asmRRR(self: *Emitter, tag: Mir.Inst.FixedTag, r1: Register, r2: Register, r3: Register) Allocator.Error!void {
        assertLow16Vec(r1);
        assertLow16Vec(r2);
        assertLow16Vec(r3);
        _ = try self.addInst(.{
            .tag = tag[1],
            .ops = .rrr,
            .data = .{ .rrr = .{ .fixes = tag[0], .r1 = r1, .r2 = r2, .r3 = r3 } },
        });
    }

    fn asmRRRR(self: *Emitter, tag: Mir.Inst.FixedTag, r1: Register, r2: Register, r3: Register, r4: Register) Allocator.Error!void {
        assertLow16Vec(r1);
        assertLow16Vec(r2);
        assertLow16Vec(r3);
        assertLow16Vec(r4);
        _ = try self.addInst(.{
            .tag = tag[1],
            .ops = .rrrr,
            .data = .{ .rrrr = .{ .fixes = tag[0], .r1 = r1, .r2 = r2, .r3 = r3, .r4 = r4 } },
        });
    }

    fn asmRRRI_u(self: *Emitter, tag: Mir.Inst.FixedTag, r1: Register, r2: Register, r3: Register, imm: u8) Allocator.Error!void {
        assertLow16Vec(r1);
        assertLow16Vec(r2);
        assertLow16Vec(r3);
        _ = try self.addInst(.{
            .tag = tag[1],
            .ops = .rrri,
            .data = .{ .rrri = .{ .fixes = tag[0], .r1 = r1, .r2 = r2, .r3 = r3, .i = imm } },
        });
    }

    fn asmRRI_u(self: *Emitter, tag: Mir.Inst.FixedTag, r1: Register, r2: Register, imm: u32) Allocator.Error!void {
        assertLow16Vec(r1);
        assertLow16Vec(r2);
        _ = try self.addInst(.{
            .tag = tag[1],
            .ops = .rri_u,
            .data = .{ .rri = .{ .fixes = tag[0], .r1 = r1, .r2 = r2, .i = imm } },
        });
    }

    fn asmRRI_s(self: *Emitter, tag: Mir.Inst.FixedTag, r1: Register, r2: Register, imm: i32) Allocator.Error!void {
        assertLow16Vec(r1);
        assertLow16Vec(r2);
        _ = try self.addInst(.{
            .tag = tag[1],
            .ops = .rri_s,
            .data = .{ .rri = .{ .fixes = tag[0], .r1 = r1, .r2 = r2, .i = @bitCast(imm) } },
        });
    }

    fn asmRI_s(self: *Emitter, tag: Mir.Inst.FixedTag, r1: Register, imm: i32) Allocator.Error!void {
        assertLow16Vec(r1);
        _ = try self.addInst(.{
            .tag = tag[1],
            .ops = .ri_s,
            .data = .{ .ri = .{ .fixes = tag[0], .r1 = r1, .i = @bitCast(imm) } },
        });
    }

    fn asmRI_u(self: *Emitter, tag: Mir.Inst.FixedTag, r1: Register, imm: u32) Allocator.Error!void {
        assertLow16Vec(r1);
        _ = try self.addInst(.{
            .tag = tag[1],
            .ops = .ri_u,
            .data = .{ .ri = .{ .fixes = tag[0], .r1 = r1, .i = imm } },
        });
    }

    fn asmRI_64(self: *Emitter, tag: Mir.Inst.FixedTag, r1: Register, imm: u64) Allocator.Error!void {
        assertLow16Vec(r1);
        const payload = try self.addExtra(Mir.Imm64.encode(imm));
        _ = try self.addInst(.{
            .tag = tag[1],
            .ops = .ri_64,
            .data = .{ .ri = .{ .fixes = tag[0], .r1 = r1, .i = payload } },
        });
    }

    fn asmRM(self: *Emitter, tag: Mir.Inst.FixedTag, r1: Register, mem: bits.Memory) Allocator.Error!void {
        assertLow16Vec(r1);
        const payload = try self.addExtra(Mir.Memory.encode(mem));
        _ = try self.addInst(.{
            .tag = tag[1],
            .ops = .rm,
            .data = .{ .rx = .{ .fixes = tag[0], .r1 = r1, .payload = payload } },
        });
    }

    fn asmRRM(self: *Emitter, tag: Mir.Inst.FixedTag, r1: Register, r2: Register, mem: bits.Memory) Allocator.Error!void {
        assertLow16Vec(r1);
        assertLow16Vec(r2);
        const payload = try self.addExtra(Mir.Memory.encode(mem));
        _ = try self.addInst(.{
            .tag = tag[1],
            .ops = .rrm,
            .data = .{ .rrx = .{ .fixes = tag[0], .r1 = r1, .r2 = r2, .payload = payload } },
        });
    }

    /// Emits a register-memory-register instruction (e.g. BMI1/BMI2 `shlx`/`shrx`/`sarx`/
    /// `bzhi`/`bextr` with folded `[rbp+disp]` source operand) using `Mir.Inst.Ops.rmr`.
    fn asmRMR(self: *Emitter, tag: Mir.Inst.FixedTag, r1: Register, mem: bits.Memory, r2: Register) Allocator.Error!void {
        assertLow16Vec(r1);
        assertLow16Vec(r2);
        const payload = try self.addExtra(Mir.Memory.encode(mem));
        _ = try self.addInst(.{
            .tag = tag[1],
            .ops = .rmr,
            .data = .{ .rrx = .{ .fixes = tag[0], .r1 = r1, .r2 = r2, .payload = payload } },
        });
    }

    /// Emits a register-register-memory-imm8 instruction (e.g. AVX `vroundss`/`vroundsd`
    /// with folded `[rbp+disp]` source operand) using `Mir.Inst.Ops.rrmi`.
    fn asmRRMI_u(self: *Emitter, tag: Mir.Inst.FixedTag, r1: Register, r2: Register, mem: bits.Memory, imm: u8) Allocator.Error!void {
        assertLow16Vec(r1);
        assertLow16Vec(r2);
        const payload = try self.addExtra(Mir.Memory.encode(mem));
        _ = try self.addInst(.{
            .tag = tag[1],
            .ops = .rrmi,
            .data = .{ .rrix = .{ .fixes = tag[0], .r1 = r1, .r2 = r2, .i = imm, .payload = payload } },
        });
    }

    fn asmMR(self: *Emitter, tag: Mir.Inst.FixedTag, mem: bits.Memory, r1: Register) Allocator.Error!void {
        assertLow16Vec(r1);
        const payload = try self.addExtra(Mir.Memory.encode(mem));
        _ = try self.addInst(.{
            .tag = tag[1],
            .ops = .mr,
            .data = .{ .rx = .{ .fixes = tag[0], .r1 = r1, .payload = payload } },
        });
    }

    fn asmMI_s(self: *Emitter, tag: Mir.Inst.FixedTag, mem: bits.Memory, imm: i32) Allocator.Error!void {
        const payload = try self.addExtra(Mir.Imm32{ .imm = @bitCast(imm) });
        const mem_off = try self.addExtra(Mir.Memory.encode(mem));
        assert(mem_off == payload + 1);
        _ = try self.addInst(.{
            .tag = tag[1],
            .ops = .mi_s,
            .data = .{ .x = .{ .fixes = tag[0], .payload = payload } },
        });
    }

    /// Emits a memory-unsigned-immediate instruction (e.g. `testb/testw/testl $imm, [mem]`)
    /// using `Mir.Inst.Ops.mi_u` (`Imm32` followed immediately by `Mir.Memory` in `extra`).
    fn asmMI_u(self: *Emitter, tag: Mir.Inst.FixedTag, mem: bits.Memory, imm: u32) Allocator.Error!void {
        const payload = try self.addExtra(Mir.Imm32{ .imm = imm });
        const mem_off = try self.addExtra(Mir.Memory.encode(mem));
        assert(mem_off == payload + 1);
        _ = try self.addInst(.{
            .tag = tag[1],
            .ops = .mi_u,
            .data = .{ .x = .{ .fixes = tag[0], .payload = payload } },
        });
    }

    fn asmRMI_s(self: *Emitter, tag: Mir.Inst.FixedTag, r1: Register, mem: bits.Memory, imm: i32) Allocator.Error!void {
        assertLow16Vec(r1);
        const payload = try self.addExtra(Mir.Imm32{ .imm = @bitCast(imm) });
        const mem_off = try self.addExtra(Mir.Memory.encode(mem));
        assert(mem_off == payload + 1);
        _ = try self.addInst(.{
            .tag = tag[1],
            .ops = .rmi_s,
            .data = .{ .rx = .{ .fixes = tag[0], .r1 = r1, .payload = payload } },
        });
    }

    /// Emits a register-memory-unsigned-immediate instruction (e.g. BMI2 `rorx r32/r64, m32/m64, imm8`)
    /// matching `codegen/x86_64/Lower.zig`'s `.rmi_u` extra layout (`Imm32` followed by `Mir.Memory`).
    fn asmRMI_u(self: *Emitter, tag: Mir.Inst.FixedTag, r1: Register, mem: bits.Memory, imm: u32) Allocator.Error!void {
        assertLow16Vec(r1);
        const payload = try self.addExtra(Mir.Imm32{ .imm = imm });
        const mem_off = try self.addExtra(Mir.Memory.encode(mem));
        assert(mem_off == payload + 1);
        _ = try self.addInst(.{
            .tag = tag[1],
            .ops = .rmi_u,
            .data = .{ .rx = .{ .fixes = tag[0], .r1 = r1, .payload = payload } },
        });
    }

    fn asmM(self: *Emitter, tag: Mir.Inst.FixedTag, mem: bits.Memory) Allocator.Error!void {
        const payload = try self.addExtra(Mir.Memory.encode(mem));
        _ = try self.addInst(.{
            .tag = tag[1],
            .ops = .m,
            .data = .{ .x = .{ .fixes = tag[0], .payload = payload } },
        });
    }

    fn asmJmpPlaceholder(self: *Emitter) Allocator.Error!Mir.Inst.Index {
        return self.addInst(.{
            .tag = .j,
            .ops = .inst,
            .data = .{ .inst = .{ .fixes = ._mp, .inst = 0 } },
        });
    }

    fn asmJccPlaceholder(self: *Emitter, cc: Condition) Allocator.Error!Mir.Inst.Index {
        return self.addInst(.{
            .tag = switch (cc) {
                else => .j,
                .z_and_np, .nz_or_p => .pseudo,
            },
            .ops = switch (cc) {
                else => .inst,
                .z_and_np => .pseudo_j_z_and_np_inst,
                .nz_or_p => .pseudo_j_nz_or_p_inst,
            },
            .data = .{ .inst = .{
                .fixes = switch (cc) {
                    else => .fromCond(cc),
                    .z_and_np, .nz_or_p => ._,
                },
                .inst = 0,
            } },
        });
    }

    fn asmSetcc(self: *Emitter, cc: Condition, dst8: Register) Allocator.Error!void {
        _ = try self.addInst(.{
            .tag = switch (cc) {
                else => .set,
                .z_and_np, .nz_or_p => .pseudo,
            },
            .ops = switch (cc) {
                else => .r,
                .z_and_np => .pseudo_set_z_and_np_r,
                .nz_or_p => .pseudo_set_nz_or_p_r,
            },
            .data = switch (cc) {
                else => .{ .r = .{ .fixes = .fromCond(cc), .r1 = dst8 } },
                // Reserved GP scratch `r10b` is always free inside `emitVInst`!
                .z_and_np, .nz_or_p => .{ .rr = .{ .r1 = dst8, .r2 = .r10b } },
            },
        });
    }

    fn asmCmovcc(self: *Emitter, cc: Condition, dst: Register, src: Register) Allocator.Error!void {
        _ = try self.addInst(.{
            .tag = .cmov,
            .ops = .rr,
            .data = .{ .rr = .{ .fixes = .fromCond(cc), .r1 = dst, .r2 = src } },
        });
    }

    fn asmCmovccRM(self: *Emitter, cc: Condition, dst: Register, mem: bits.Memory) Allocator.Error!void {
        const payload = try self.addExtra(Mir.Memory.encode(mem));
        _ = try self.addInst(.{
            .tag = .cmov,
            .ops = .rm,
            .data = .{ .rx = .{ .fixes = .fromCond(cc), .r1 = dst, .payload = payload } },
        });
    }

    /// Emits a 1-instruction memory-operand scalar broadcast into `dst_pr` (`v128`/`v256`/`v512`):
    /// `vbroadcastss`/`vbroadcastsd`/`vmovddup` (AVX FP) or `vpbroadcastb/w/d/q` (AVX2/AVX-512 INT).
    fn emitVsplatMem(self: *Emitter, dst_pr: PhysReg, dst_bs: u8, elem: ir.VecElem, mem: bits.Memory) Allocator.Error!void {
        if (dst_bs == 64 or isHighFp(dst_pr)) {
            try self.emitRaw(evex.vbroadcastMem(
                elem == .f32 or elem == .f64,
                elemToEvex(elem),
                evex.VecLen.fromBytes(dst_bs),
                fpId(dst_pr),
                memToEvexAddr(mem),
            ));
            return;
        }
        const dst = xtarget.fpRegWidth(dst_pr, dst_bs);
        switch (elem) {
            .f32 => try self.asmRM(.{ .v_ss, .broadcast }, dst, mem),
            .f64 => if (dst_bs == 32) {
                try self.asmRM(.{ .v_sd, .broadcast }, dst, mem);
            } else {
                try self.asmRM(.{ .v_, .movddup }, dst, mem);
            },
            .i8 => try self.asmRM(.{ .vp_b, .broadcast }, dst, mem),
            .i16 => try self.asmRM(.{ .vp_w, .broadcast }, dst, mem),
            .i32 => try self.asmRM(.{ .vp_d, .broadcast }, dst, mem),
            .i64 => try self.asmRM(.{ .vp_q, .broadcast }, dst, mem),
        }
    }

    /// Materializes a PIC-safe, relocation-free `[v]pshufb` shuffle mask into `dst_pr`
    /// (`v128` or `v256`) using only scratch `r10` (zero `xmm15` clobber). Shared by
    /// `emitVInst(.vconst_shuf)` and `emitRemat(.vconst_shuf)`.
    fn emitShufMask(self: *Emitter, dst_pr: PhysReg, bs: u8, kind: isel.ShufMaskKind) Allocator.Error!void {
        const use_vex = bs == 32 or self.has_avx;
        const dst_x = xtarget.fpReg(dst_pr);
        switch (kind) {
            .rev16_bytes, .rev8_words => {
                const lo64: u64 = if (kind == .rev16_bytes) 0x0809_0a0b_0c0d_0e0f else 0x0908_0b0a_0d0c_0f0e;
                const hi64: u64 = if (kind == .rev16_bytes) 0x0001_0203_0405_0607 else 0x0100_0302_0504_0706;
                try self.emitMovImmGp(xtarget.gp.r10, lo64, 8);
                try self.asmRR(if (use_vex) .{ .v_q, .mov } else .{ ._q, .mov }, dst_x, .r10);
                try self.emitMovImmGp(xtarget.gp.r10, hi64, 8);
                if (use_vex) {
                    try self.asmRRRI_u(.{ .vp_q, .insr }, dst_x, dst_x, .r10, 1);
                } else {
                    try self.asmRRI_u(.{ .p_q, .insr }, dst_x, .r10, 1);
                }
                if (bs == 32) {
                    const dst_y = xtarget.fpReg256(dst_pr);
                    try self.asmRRRI_u(.{ .v_i128, .insert }, dst_y, dst_y, dst_x, 1);
                }
            },
            .trunc_i32_i8 => {
                try self.asmRI_u(.{ ._, .mov }, .r10d, 0x0c08_0400);
                try self.asmRR(if (use_vex) .{ .v_d, .mov } else .{ ._d, .mov }, dst_x, .r10d);
                if (bs == 32) {
                    try self.asmRR(.{ .vp_d, .broadcast }, xtarget.fpReg256(dst_pr), dst_x);
                }
            },
            .trunc_i16_i8, .trunc_i32_i16 => {
                const lo64: u64 = if (kind == .trunc_i16_i8) 0x0e0c_0a08_0604_0200 else 0x0d0c_0908_0504_0100;
                try self.emitMovImmGp(xtarget.gp.r10, lo64, 8);
                try self.asmRR(if (use_vex) .{ .v_q, .mov } else .{ ._q, .mov }, dst_x, .r10);
                if (bs == 32) {
                    try self.asmRR(.{ .vp_q, .broadcast }, xtarget.fpReg256(dst_pr), dst_x);
                }
            },
        }
    }

    fn emitMovImmGp(self: *Emitter, pr: PhysReg, val: u64, byte_size: u8) Allocator.Error!void {
        const r64 = xtarget.gpReg64(pr);
        const r32 = r64.to32();
        if (val == 0) {
            try self.asmRR(.{ ._, .xor }, r32, r32);
            return;
        }
        if (byte_size <= 4 or val <= std.math.maxInt(u32)) {
            try self.asmRI_u(.{ ._, .mov }, r32, @truncate(val));
            return;
        }
        const sval: i64 = @bitCast(val);
        if (sval >= std.math.minInt(i32) and sval <= std.math.maxInt(i32)) {
            try self.asmRI_s(.{ ._, .mov }, r64, @intCast(sval));
        } else {
            try self.asmRI_64(.{ ._, .mov }, r64, val);
        }
    }


    const FoldedSpill = spill_fold.FoldedSpill;
    const FoldedRmw = spill_fold.FoldedRmw;

    const ScratchOutLiveness = enum { dead, live };

    /// Emits the shared fast GP-only variable-length fill body used by `.rep_stosq_zero` and
    /// `.rep_stosq_var`.
    ///
    /// Preconditions:
    /// - `rdi` = destination pointer, `rcx` = unsigned byte length (`u64`).
    /// - `rax` = 8-byte replicated fill pattern (every byte equals `val & 0xff`).
    /// - Caller's VInst clobber mask includes `rdi | rax | rcx` (this helper NEVER touches
    ///   `r10` or any XMM/YMM register, so it is safe under `-sse2` and preserves `r10` on zero fills).
    ///
    /// Why: Executing `rep stosq` followed unconditionally by `rep stosb` incurs two separate
    /// ~12-18 cycle microcoded string-op startups on Zen 3 / Intel ERMS even when `len <= 64` or
    /// `len % 8 == 0` (`palloc0`). Direct overlapping scalar stores cover every length `0..64` in
    /// 0-8 store uops with zero `rep` instructions, and for `len > 64` the pre-written final 8B
    /// store at `[rdi + rcx - 8]` covers all `0..7` remainder bytes so `shr rcx, 3; rep stosq`
    /// finishes with ZERO branches and ZERO `rep stosb`.
    ///
    /// Soundness: All range comparisons are unsigned (`jb`/`jbe`/`ja`), `len == 0` performs ZERO
    /// stores (never dereferencing `rdi`), and every overlapping store lies strictly within
    /// `[rdi, rdi + rcx)`. Updates `cur_block_mir_start`, `last_cmp`, and `max_internal_jmp_target`
    /// at `.done` so later intra-block peepholes never coalesce across internal control flow.
    fn emitFastDynamicMemsetBody(self: *Emitter) Allocator.Error!void {
        try self.asmRI_s(.{ ._, .cmp }, .rcx, 8);
        const jb_lt8 = try self.asmJccPlaceholder(.b);

        // `rcx >= 8`: write leading and trailing 8 bytes (`[0..8)` and `[len-8..len)`).
        try self.asmMR(.{ ._, .mov }, regMem(.rdi, 0, .qword), .rax);
        try self.asmMR(.{ ._, .mov }, sibMem(.rdi, .rcx, .@"1", -8, .qword), .rax);
        try self.asmRI_s(.{ ._, .cmp }, .rcx, 16);
        const jbe_done_16 = try self.asmJccPlaceholder(.be);
        try self.asmRI_s(.{ ._, .cmp }, .rcx, 64);
        const ja_large = try self.asmJccPlaceholder(.a);

        // `17 <= rcx <= 64`: write `[8..16)` and `[len-16..len-8)`.
        try self.asmMR(.{ ._, .mov }, regMem(.rdi, 8, .qword), .rax);
        try self.asmMR(.{ ._, .mov }, sibMem(.rdi, .rcx, .@"1", -16, .qword), .rax);
        try self.asmRI_s(.{ ._, .cmp }, .rcx, 32);
        const jbe_done_32 = try self.asmJccPlaceholder(.be);

        // `33 <= rcx <= 64`: cover `[16..32)` and `[len-32..len-16)`.
        try self.asmMR(.{ ._, .mov }, regMem(.rdi, 16, .qword), .rax);
        try self.asmMR(.{ ._, .mov }, regMem(.rdi, 24, .qword), .rax);
        try self.asmMR(.{ ._, .mov }, sibMem(.rdi, .rcx, .@"1", -24, .qword), .rax);
        try self.asmMR(.{ ._, .mov }, sibMem(.rdi, .rcx, .@"1", -32, .qword), .rax);
        const jmp_done_64 = try self.asmJmpPlaceholder();

        // `0 <= rcx < 8`: overlapping 4B / 2B / 1B scalar stores; `rcx == 0` performs 0 stores.
        const lbl_lt8: Mir.Inst.Index = @intCast(self.insts.len);
        self.last_cmp.clear();
        try self.asmRI_s(.{ ._, .cmp }, .rcx, 4);
        const jb_lt4 = try self.asmJccPlaceholder(.b);
        try self.asmMR(.{ ._, .mov }, regMem(.rdi, 0, .dword), .eax);
        try self.asmMR(.{ ._, .mov }, sibMem(.rdi, .rcx, .@"1", -4, .dword), .eax);
        const jmp_done_4 = try self.asmJmpPlaceholder();

        const lbl_lt4: Mir.Inst.Index = @intCast(self.insts.len);
        self.last_cmp.clear();
        try self.asmRI_s(.{ ._, .cmp }, .rcx, 2);
        const jb_lt2 = try self.asmJccPlaceholder(.b);
        try self.asmMR(.{ ._, .mov }, regMem(.rdi, 0, .word), .ax);
        try self.asmMR(.{ ._, .mov }, sibMem(.rdi, .rcx, .@"1", -2, .word), .ax);
        const jmp_done_2 = try self.asmJmpPlaceholder();

        const lbl_lt2: Mir.Inst.Index = @intCast(self.insts.len);
        self.last_cmp.clear();
        try self.asmRR(.{ ._, .@"test" }, .rcx, .rcx);
        const je_done_0 = try self.asmJccPlaceholder(.z);
        try self.asmMR(.{ ._, .mov }, regMem(.rdi, 0, .byte), .al);
        const jmp_done_1 = try self.asmJmpPlaceholder();

        // `rcx > 64`: `[rdi + rcx - 8]` is already filled, so `shr rcx, 3; rep stosq` covers
        // `[0 .. (len >> 3) * 8)` which overlaps `[len - 8 .. len)` with zero remainder work.
        const lbl_large: Mir.Inst.Index = @intCast(self.insts.len);
        self.last_cmp.clear();
        try self.asmRI_u(.{ ._r, .sh }, .rcx, 3);
        try self.asmNone(.{ .@"rep _sq", .sto });

        const lbl_done: Mir.Inst.Index = @intCast(self.insts.len);
        self.cur_block_mir_start = lbl_done;
        self.last_cmp.clear();
        self.max_internal_jmp_target = @max(self.max_internal_jmp_target, lbl_done);

        const datas = self.insts.items(.data);
        datas[jb_lt8].inst.inst = lbl_lt8;
        datas[jbe_done_16].inst.inst = lbl_done;
        datas[ja_large].inst.inst = lbl_large;
        datas[jbe_done_32].inst.inst = lbl_done;
        datas[jmp_done_64].inst.inst = lbl_done;
        datas[jb_lt4].inst.inst = lbl_lt4;
        datas[jmp_done_4].inst.inst = lbl_done;
        datas[jb_lt2].inst.inst = lbl_lt2;
        datas[jmp_done_2].inst.inst = lbl_done;
        datas[je_done_0].inst.inst = lbl_done;
        datas[jmp_done_1].inst.inst = lbl_done;
    }

    /// Emits the fast GP-only variable-length copy body used by `.rep_movsq_fast`:
    /// - `rcx == 0`: jumps directly to `.done` (0 loads, 0 stores — never dereferences `rdi`/`rsi`).
    /// - `1..7`: overlapping 4B / 2B / 1B scalar loads (all loaded before storing) with ZERO `rep movsb`.
    /// - `8..16`: 2 overlapping 8B loads + 2 stores (`[0..8)` and `[len-8..len)`).
    /// - `17..32`: 2 additional overlapping 8B loads + 2 stores (`[8..16)` and `[len-16..len-8)`).
    /// - `33..64`: 4 additional overlapping 8B loads + 4 stores covering `[16..32)` and `[len-32..len-16)`.
    /// - `> 64`: `[len-8..len)` is already copied, so `shr rcx, 3; rep movsq` finishes `[0..(len>>3)*8)`
    ///   with ZERO `rep movsb` microcode stalls and ZERO XMM/caller-saved call clobbers.
    ///
    /// Clobbers: `rdi`, `rsi`, `rcx`, `rax`, `r10` (all declared in `isel.zig`).
    fn emitFastDynamicMemcpyBody(self: *Emitter) Allocator.Error!void {
        try self.asmRI_s(.{ ._, .cmp }, .rcx, 8);
        const jb_lt8 = try self.asmJccPlaceholder(.b);

        // `rcx >= 8`: copy leading and trailing 8 bytes (`[0..8)` and `[len-8..len)`).
        try self.asmRM(.{ ._, .mov }, .rax, regMem(.rsi, 0, .qword));
        try self.asmRM(.{ ._, .mov }, .r10, sibMem(.rsi, .rcx, .@"1", -8, .qword));
        try self.asmMR(.{ ._, .mov }, regMem(.rdi, 0, .qword), .rax);
        try self.asmMR(.{ ._, .mov }, sibMem(.rdi, .rcx, .@"1", -8, .qword), .r10);
        try self.asmRI_s(.{ ._, .cmp }, .rcx, 16);
        const jbe_done_16 = try self.asmJccPlaceholder(.be);
        try self.asmRI_s(.{ ._, .cmp }, .rcx, 64);
        const ja_large = try self.asmJccPlaceholder(.a);

        // `17 <= rcx <= 64`: copy `[8..16)` and `[len-16..len-8)`.
        try self.asmRM(.{ ._, .mov }, .rax, regMem(.rsi, 8, .qword));
        try self.asmRM(.{ ._, .mov }, .r10, sibMem(.rsi, .rcx, .@"1", -16, .qword));
        try self.asmMR(.{ ._, .mov }, regMem(.rdi, 8, .qword), .rax);
        try self.asmMR(.{ ._, .mov }, sibMem(.rdi, .rcx, .@"1", -16, .qword), .r10);
        try self.asmRI_s(.{ ._, .cmp }, .rcx, 32);
        const jbe_done_32 = try self.asmJccPlaceholder(.be);

        // `33 <= rcx <= 64`: cover `[16..32)` and `[len-32..len-16)`.
        try self.asmRM(.{ ._, .mov }, .rax, regMem(.rsi, 16, .qword));
        try self.asmRM(.{ ._, .mov }, .r10, regMem(.rsi, 24, .qword));
        try self.asmMR(.{ ._, .mov }, regMem(.rdi, 16, .qword), .rax);
        try self.asmMR(.{ ._, .mov }, regMem(.rdi, 24, .qword), .r10);
        try self.asmRM(.{ ._, .mov }, .rax, sibMem(.rsi, .rcx, .@"1", -32, .qword));
        try self.asmRM(.{ ._, .mov }, .r10, sibMem(.rsi, .rcx, .@"1", -24, .qword));
        try self.asmMR(.{ ._, .mov }, sibMem(.rdi, .rcx, .@"1", -32, .qword), .rax);
        try self.asmMR(.{ ._, .mov }, sibMem(.rdi, .rcx, .@"1", -24, .qword), .r10);
        const jmp_done_64 = try self.asmJmpPlaceholder();

        // `0 <= rcx < 8`: overlapping 4B / 2B / 1B scalar copies; `rcx == 0` performs 0 accesses.
        const lbl_lt8: Mir.Inst.Index = @intCast(self.insts.len);
        self.last_cmp.clear();
        try self.asmRI_s(.{ ._, .cmp }, .rcx, 4);
        const jb_lt4 = try self.asmJccPlaceholder(.b);
        try self.asmRM(.{ ._, .mov }, .eax, regMem(.rsi, 0, .dword));
        try self.asmRM(.{ ._, .mov }, .r10d, sibMem(.rsi, .rcx, .@"1", -4, .dword));
        try self.asmMR(.{ ._, .mov }, regMem(.rdi, 0, .dword), .eax);
        try self.asmMR(.{ ._, .mov }, sibMem(.rdi, .rcx, .@"1", -4, .dword), .r10d);
        const jmp_done_4 = try self.asmJmpPlaceholder();

        const lbl_lt4: Mir.Inst.Index = @intCast(self.insts.len);
        self.last_cmp.clear();
        try self.asmRI_s(.{ ._, .cmp }, .rcx, 2);
        const jb_lt2 = try self.asmJccPlaceholder(.b);
        try self.asmRM(.{ ._, .movzx }, .eax, regMem(.rsi, 0, .word));
        try self.asmRM(.{ ._, .movzx }, .r10d, sibMem(.rsi, .rcx, .@"1", -2, .word));
        try self.asmMR(.{ ._, .mov }, regMem(.rdi, 0, .word), .ax);
        try self.asmMR(.{ ._, .mov }, sibMem(.rdi, .rcx, .@"1", -2, .word), .r10w);
        const jmp_done_2 = try self.asmJmpPlaceholder();

        const lbl_lt2: Mir.Inst.Index = @intCast(self.insts.len);
        self.last_cmp.clear();
        try self.asmRR(.{ ._, .@"test" }, .rcx, .rcx);
        const je_done_0 = try self.asmJccPlaceholder(.z);
        try self.asmRM(.{ ._, .movzx }, .eax, regMem(.rsi, 0, .byte));
        try self.asmMR(.{ ._, .mov }, regMem(.rdi, 0, .byte), .al);
        const jmp_done_1 = try self.asmJmpPlaceholder();

        // `rcx > 64`: `[len-8..len)` is already copied, so `shr rcx, 3; rep movsq` covers
        // `[0..(len>>3)*8)` which overlaps `[len-8..len)` with zero remainder `rep movsb`.
        const lbl_large: Mir.Inst.Index = @intCast(self.insts.len);
        self.last_cmp.clear();
        try self.asmRI_u(.{ ._r, .sh }, .rcx, 3);
        try self.asmNone(.{ .@"rep _sq", .mov });

        const lbl_done: Mir.Inst.Index = @intCast(self.insts.len);
        self.cur_block_mir_start = lbl_done;
        self.last_cmp.clear();
        self.max_internal_jmp_target = @max(self.max_internal_jmp_target, lbl_done);

        const datas = self.insts.items(.data);
        datas[jb_lt8].inst.inst = lbl_lt8;
        datas[jbe_done_16].inst.inst = lbl_done;
        datas[ja_large].inst.inst = lbl_large;
        datas[jbe_done_32].inst.inst = lbl_done;
        datas[jmp_done_64].inst.inst = lbl_done;
        datas[jb_lt4].inst.inst = lbl_lt4;
        datas[jmp_done_4].inst.inst = lbl_done;
        datas[jb_lt2].inst.inst = lbl_lt2;
        datas[jmp_done_2].inst.inst = lbl_done;
        datas[je_done_0].inst.inst = lbl_done;
        datas[jmp_done_1].inst.inst = lbl_done;
    }

    fn emitEdits(self: *Emitter, edits: []const Edit) Allocator.Error!void {
        return self.emitEditsSkipping(edits, 0, .dead);
    }

    fn emitEditsSkipping(self: *Emitter, edits: []const Edit, skip_mask: u64, scratch_out: ScratchOutLiveness) Allocator.Error!void {
        var ei: usize = 0;
        while (ei < edits.len) : (ei += 1) {
            if (ei < 64 and (skip_mask & (@as(u64, 1) << @intCast(ei))) != 0) continue;
            const ed = edits[ei];
            // G6-B: Fuse `remat(r10, mov_imm) + store_spill(slot, r10)` directly into
            // `movb/w/l/q $imm32, [disp]` whenever `imm` fits signed i32 for `byte_size`,
            // `scratch_out == .dead` (the following instruction does not `.use` `r10`),
            // and `r10` is not read by a subsequent edit before being redefined.
            if (scratch_out == .dead and
                ed == .remat and ed.remat.class == .gp and ed.remat.dst == xtarget.gp.r10 and
                ei + 1 < edits.len and
                (ei + 1 >= 64 or (skip_mask & (@as(u64, 1) << @intCast(ei + 1))) == 0))
            {
                const next_ed = edits[ei + 1];
                if (next_ed == .store_spill and next_ed.store_spill.class == .gp and
                    next_ed.store_spill.src == ed.remat.dst and
                    next_ed.store_spill.byte_size == ed.remat.byte_size)
                {
                    const vinst = self.isel_res.vfunc.insts.items[ed.remat.inst.index()];
                    const rxop: X86Op = @fromBackingInt(@intCast(vinst.arch_op));
                    if (rxop == .mov_imm) {
                        const val = self.isel_res.imms64.items[vinst.payload];
                        const bs = ed.remat.byte_size;
                        const imm_opt: ?i32 = switch (bs) {
                            1 => @as(i8, @bitCast(@as(u8, @truncate(val)))),
                            2 => @as(i16, @bitCast(@as(u16, @truncate(val)))),
                            4 => @as(i32, @bitCast(@as(u32, @truncate(val)))),
                            8 => blk_i: {
                                const s: i64 = @bitCast(val);
                                break :blk_i if (s >= std.math.minInt(i32) and s <= std.math.maxInt(i32))
                                    @intCast(s)
                                else
                                    null;
                            },
                            else => null,
                        };
                        if (imm_opt) |imm32| {
                            var r10_read = false;
                            for (edits[ei + 2 ..], ei + 2..) |later, li| {
                                if (li < 64 and (skip_mask & (@as(u64, 1) << @intCast(li))) != 0) continue;
                                switch (later) {
                                    .move_reg => |m| if (m.class == .gp) {
                                        if (m.src == xtarget.gp.r10) {
                                            r10_read = true;
                                            break;
                                        }
                                        if (m.dst == xtarget.gp.r10) break;
                                    },
                                    .store_spill => |s| if (s.class == .gp and s.src == xtarget.gp.r10) {
                                        r10_read = true;
                                        break;
                                    },
                                    .load_spill => |l| if (l.class == .gp and l.dst == xtarget.gp.r10) break,
                                    .remat => |r| if (r.class == .gp and r.dst == xtarget.gp.r10) break,
                                }
                            }
                            if (!r10_read) {
                                const disp = self.spill_disps[next_ed.store_spill.slot.index()];
                                const mem = self.frameMem(disp, xtarget.memSize(bs));
                                try self.asmMI_s(.{ ._, .mov }, mem, imm32);
                                ei += 1;
                                continue;
                            }
                        }
                    }
                }
            }
            switch (ed) {
                .move_reg => |m| switch (m.class) {
                    .gp => {
                        const remapped_src = self.remapGpFast(m.src);
                        if (m.dst != remapped_src) {
                            try self.asmRR(.{ ._, .mov }, xtarget.gpReg64(m.dst), xtarget.gpReg64(remapped_src));
                        }
                    },
                    .fp => {
                        if (m.dst != m.src) {
                            if (m.byte_size == 64 or isHighFp(m.dst) or isHighFp(m.src)) {
                                try self.emitRaw(evex.vmovdqaRR(false, evex.VecLen.fromBytes(m.byte_size), fpId(m.dst), fpId(m.src)));
                            } else if (m.byte_size == 32) {
                                try self.asmRR(.{ .v_dqa, .mov }, xtarget.fpReg256(m.dst), xtarget.fpReg256(m.src));
                            } else if (self.has_avx) {
                                // 0-cycle VEX register rename with zero false dependency on dst and zero AVX<->SSE stall.
                                try self.asmRR(.{ .v_dqa, .mov }, xtarget.fpReg(m.dst), xtarget.fpReg(m.src));
                            } else if (m.byte_size == 16) {
                                try self.asmRR(.{ ._dqa, .mov }, xtarget.fpReg(m.dst), xtarget.fpReg(m.src));
                            } else {
                                // Always copy full 64 bits (movsd) to preserve both f32 and f64 safely.
                                try self.asmRR(.{ ._sd, .mov }, xtarget.fpReg(m.dst), xtarget.fpReg(m.src));
                            }
                        }
                    },
                },
                .load_spill => |l| {
                    const disp = self.spill_disps[l.slot.index()];
                    switch (l.class) {
                        .gp => {
                            const mem = self.frameMem(disp, xtarget.memSize(l.byte_size));
                            if (l.byte_size < 4) {
                                try self.asmRM(.{ ._, .movzx }, xtarget.gpReg(l.dst, 4), mem);
                            } else {
                                try self.asmRM(.{ ._, .mov }, xtarget.gpReg(l.dst, l.byte_size), mem);
                            }
                        },
                        .fp => {
                            if (l.byte_size == 64 or isHighFp(l.dst)) {
                                const addr = self.frameEvexMem(disp);
                                try self.emitRaw(switch (l.byte_size) {
                                    4 => evex.vmovsLoad(false, fpId(l.dst), addr),
                                    8 => evex.vmovsLoad(true, fpId(l.dst), addr),
                                    16, 32, 64 => evex.vmovdquLoad(.e32, evex.VecLen.fromBytes(l.byte_size), fpId(l.dst), addr, .none),
                                    else => unreachable,
                                });
                            } else {
                                const mem = self.frameMem(disp, xtarget.memSize(l.byte_size));
                                const tag: Mir.Inst.FixedTag = switch (l.byte_size) {
                                    4 => if (self.has_avx) .{ .v_ss, .mov } else .{ ._ss, .mov },
                                    8 => if (self.has_avx) .{ .v_sd, .mov } else .{ ._sd, .mov },
                                    16 => if (self.has_avx) .{ .v_dqu, .mov } else .{ ._dqu, .mov },
                                    32 => .{ .v_dqu, .mov },
                                    else => unreachable,
                                };
                                try self.asmRM(tag, xtarget.fpRegWidth(l.dst, l.byte_size), mem);
                            }
                        },
                    }
                },
                .store_spill => |s| {
                    const disp = self.spill_disps[s.slot.index()];
                    switch (s.class) {
                        .gp => {
                            const mem = self.frameMem(disp, xtarget.memSize(s.byte_size));
                            try self.asmMR(.{ ._, .mov }, mem, xtarget.gpReg(s.src, s.byte_size));
                        },
                        .fp => {
                            if (s.byte_size == 64 or isHighFp(s.src)) {
                                const addr = self.frameEvexMem(disp);
                                try self.emitRaw(switch (s.byte_size) {
                                    4 => evex.vmovsStore(false, addr, fpId(s.src)),
                                    8 => evex.vmovsStore(true, addr, fpId(s.src)),
                                    16, 32, 64 => evex.vmovdquStore(.e32, evex.VecLen.fromBytes(s.byte_size), addr, fpId(s.src), .none),
                                    else => unreachable,
                                });
                            } else {
                                const mem = self.frameMem(disp, xtarget.memSize(s.byte_size));
                                const tag: Mir.Inst.FixedTag = switch (s.byte_size) {
                                    4 => if (self.has_avx) .{ .v_ss, .mov } else .{ ._ss, .mov },
                                    8 => if (self.has_avx) .{ .v_sd, .mov } else .{ ._sd, .mov },
                                    16 => if (self.has_avx) .{ .v_dqu, .mov } else .{ ._dqu, .mov },
                                    32 => .{ .v_dqu, .mov },
                                    else => unreachable,
                                };
                                try self.asmMR(tag, mem, xtarget.fpRegWidth(s.src, s.byte_size));
                            }
                        },
                    }
                },
                .remat => |r| {
                    try self.emitRematInst(r.dst, r.inst, r.byte_size);
                },
            }
        }
    }

    fn emitRematInst(self: *Emitter, dst_pr: PhysReg, iid: mach.VInstId, byte_size: u8) Allocator.Error!void {
        const inst = self.isel_res.vfunc.insts.items[iid.index()];
        const xop: X86Op = @fromBackingInt(@intCast(inst.arch_op));
        switch (xop) {
            .mov_imm => {
                const val = self.isel_res.imms64.items[inst.payload];
                try self.emitMovImmGp(dst_pr, val, byte_size);
            },
            .fconst_bits => {
                const val = self.isel_res.imms64.items[inst.payload];
                assert(val == 0);
                if (isHighFp(dst_pr)) {
                    try self.emitRaw(evex.vpxordZero(fpId(dst_pr)));
                } else {
                    const dst = xtarget.fpReg(dst_pr);
                    if (self.has_avx) {
                        const ztag: Mir.Inst.FixedTag = if (byte_size == 4) .{ .v_ps, .xor } else .{ .v_pd, .xor };
                        try self.asmRRR(ztag, dst, dst, dst);
                    } else {
                        const ztag: Mir.Inst.FixedTag = if (byte_size == 4) .{ ._ps, .xor } else .{ ._pd, .xor };
                        try self.asmRR(ztag, dst, dst);
                    }
                }
            },
            .vzero => {
                if (byte_size == 64 or isHighFp(dst_pr)) {
                    if (self.has_avx512vl) {
                        try self.emitRaw(evex.vpxordZero(fpId(dst_pr)));
                    } else {
                        // Without AVX-512VL, EVEX.128 `vpxord` is #UD; EVEX.512 `vpxord zmm` is pure AVX-512F.
                        try self.emitRaw(evex.vpxordZero512(fpId(dst_pr)));
                    }
                } else {
                    const dst_x = xtarget.fpReg(dst_pr);
                    if (byte_size == 32 or self.has_avx) {
                        try self.asmRRR(.{ .vp_, .xor }, dst_x, dst_x, dst_x);
                    } else {
                        try self.asmRR(.{ .p_, .xor }, dst_x, dst_x);
                    }
                }
            },
            .vconst_shuf => {
                const kind: isel.ShufMaskKind = @fromBackingInt(@as(u8, @truncate(inst.payload)));
                try self.emitShufMask(dst_pr, byte_size, kind);
            },
            .stack_addr => {
                const m = self.isel_res.mem_ops.items[inst.payload];
                const disp = self.slotDisp(m.slot, m.disp);
                try self.asmRM(.{ ._, .lea }, xtarget.gpReg64(dst_pr), self.frameMem(disp, .qword));
            },
            .sym_addr => {
                const nav_id = self.isel_res.sym_navs.items[inst.payload];
                const nav: InternPool.Nav.Index = @fromBackingInt(nav_id);
                const mem: bits.Memory = .{
                    .base = .{ .nav = nav },
                    .mod = .{ .rm = .{ .size = .qword } },
                };
                try self.asmRM(.{ ._, .lea }, xtarget.gpReg64(dst_pr), mem);
            },
            .sym_uav => {
                const uav_entry = self.ssa_func.uavs.items[inst.payload];
                const mem: bits.Memory = .{
                    .base = .{ .uav = .{
                        .val = @fromBackingInt(uav_entry.val),
                        .orig_ty = @fromBackingInt(uav_entry.orig_ty),
                    } },
                    .mod = .{ .rm = .{ .size = .qword } },
                };
                try self.asmRM(.{ ._, .lea }, xtarget.gpReg64(dst_pr), mem);
            },
            .arg_addr => {
                const disp = self.argAddrDisp(inst.payload);
                try self.asmRM(.{ ._, .lea }, xtarget.gpReg64(dst_pr), self.argFrameMem(disp, .qword));
            },
            else => unreachable,
        }
    }

    fn emitVInst(
        self: *Emitter,
        bid: MBlockId,
        iid: mach.VInstId,
        next_bid: ?MBlockId,
        folded: ?FoldedSpill,
        folded_rmw: ?FoldedRmw,
        patches: *std.ArrayListUnmanaged(JmpPatch),
        table_patches: *std.ArrayListUnmanaged(TablePatch),
    ) Allocator.Error!void {
        const vfunc = &self.isel_res.vfunc;
        const inst = vfunc.insts.items[iid.index()];
        const op_range = inst.operands;
        const ops = vfunc.operands.items[op_range.start .. op_range.start + op_range.len];
        const raw_regs = self.alloc.operand_regs[op_range.start .. op_range.start + op_range.len];
        var remapped_buf: [32]PhysReg = undefined;
        const regs: []const PhysReg = if (self.fast_cs_remap_active and ops.len <= remapped_buf.len) blk_rm: {
            for (ops, raw_regs, 0..) |op, pr, ri| {
                remapped_buf[ri] = if (vfunc.vregInfo(op.vreg).class == .gp) self.remapGpFast(pr) else pr;
            }
            break :blk_rm remapped_buf[0..ops.len];
        } else raw_regs;
        const xop: X86Op = @fromBackingInt(@intCast(inst.arch_op));

        switch (xop) {
            .entry_args => {},
            .mov_imm => {
                const bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                const val = self.isel_res.imms64.items[inst.payload];
                try self.emitMovImmGp(regs[0], val, bs);
            },
            .fconst_bits => {
                const bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                const val = self.isel_res.imms64.items[inst.payload];
                if (isHighFp(regs[0])) {
                    if (val == 0) {
                        try self.emitRaw(evex.vpxordZero(fpId(regs[0])));
                    } else if (bs == 4) {
                        try self.asmRI_u(.{ ._, .mov }, .r10d, @truncate(val));
                        try self.emitRaw(evex.vmovGpToXmm(false, fpId(regs[0]), 10));
                    } else {
                        try self.emitMovImmGp(xtarget.gp.r10, val, 8);
                        try self.emitRaw(evex.vmovGpToXmm(true, fpId(regs[0]), 10));
                    }
                } else {
                    const dst = xtarget.fpReg(regs[0]);
                    if (val == 0) {
                        if (self.has_avx) {
                            const ztag: Mir.Inst.FixedTag = if (bs == 4) .{ .v_ps, .xor } else .{ .v_pd, .xor };
                            try self.asmRRR(ztag, dst, dst, dst);
                        } else {
                            const ztag: Mir.Inst.FixedTag = if (bs == 4) .{ ._ps, .xor } else .{ ._pd, .xor };
                            try self.asmRR(ztag, dst, dst);
                        }
                    } else if (bs == 4) {
                        try self.asmRI_u(.{ ._, .mov }, .r10d, @truncate(val));
                        try self.asmRR(if (self.has_avx) .{ .v_d, .mov } else .{ ._d, .mov }, dst, .r10d);
                    } else {
                        try self.emitMovImmGp(xtarget.gp.r10, val, 8);
                        try self.asmRR(if (self.has_avx) .{ .v_q, .mov } else .{ ._q, .mov }, dst, .r10);
                    }
                }
            },
            .stack_addr => {
                const m = self.isel_res.mem_ops.items[inst.payload];
                const disp = self.slotDisp(m.slot, m.disp);
                try self.asmRM(.{ ._, .lea }, xtarget.gpReg64(regs[0]), self.frameMem(disp, .qword));
            },
            .sym_addr => {
                const nav_id = self.isel_res.sym_navs.items[inst.payload];
                const nav: InternPool.Nav.Index = @fromBackingInt(nav_id);
                const mem: bits.Memory = .{
                    .base = .{ .nav = nav },
                    .mod = .{ .rm = .{ .size = .qword } },
                };
                try self.asmRM(.{ ._, .lea }, xtarget.gpReg64(regs[0]), mem);
            },
            .sym_uav => {
                const uav_entry = self.ssa_func.uavs.items[inst.payload];
                const mem: bits.Memory = .{
                    .base = .{ .uav = .{
                        .val = @fromBackingInt(uav_entry.val),
                        .orig_ty = @fromBackingInt(uav_entry.orig_ty),
                    } },
                    .mod = .{ .rm = .{ .size = .qword } },
                };
                try self.asmRM(.{ ._, .lea }, xtarget.gpReg64(regs[0]), mem);
            },
            .arg_addr => {
                const disp = self.argAddrDisp(inst.payload);
                try self.asmRM(.{ ._, .lea }, xtarget.gpReg64(regs[0]), self.argFrameMem(disp, .qword));
            },
            .load_arg => {
                const m = self.isel_res.mem_ops.items[inst.payload];
                const disp = self.argAddrDisp(@intCast(m.disp));
                const mem = self.argFrameMem(disp, xtarget.memSize(m.byte_size));
                if (m.is_fp) {
                    if (m.byte_size == 64 or isHighFp(regs[0])) {
                        const addr = memToEvexAddr(mem);
                        try self.emitRaw(switch (m.byte_size) {
                            4 => evex.vmovsLoad(false, fpId(regs[0]), addr),
                            8 => evex.vmovsLoad(true, fpId(regs[0]), addr),
                            16, 32, 64 => evex.vmovdquLoad(.e32, evex.VecLen.fromBytes(m.byte_size), fpId(regs[0]), addr, .none),
                            else => unreachable,
                        });
                    } else {
                        const tag: Mir.Inst.FixedTag = switch (m.byte_size) {
                            4 => if (self.has_avx) .{ .v_ss, .mov } else .{ ._ss, .mov },
                            8 => if (self.has_avx) .{ .v_sd, .mov } else .{ ._sd, .mov },
                            16 => if (self.has_avx) .{ .v_dqu, .mov } else .{ ._dqu, .mov },
                            32 => .{ .v_dqu, .mov },
                            else => unreachable,
                        };
                        try self.asmRM(tag, xtarget.fpRegWidth(regs[0], m.byte_size), mem);
                    }
                } else if (m.is_signed) {
                    const dst_bs: u8 = @max(4, vfunc.vregInfo(ops[0].vreg).byte_size);
                    const tag: Mir.Inst.FixedTag = if (m.byte_size == 4) .{ ._d, .movsx } else .{ ._, .movsx };
                    try self.asmRM(tag, xtarget.gpReg(regs[0], dst_bs), mem);
                } else if (m.byte_size < 4) {
                    // Always zero-extend sub-32-bit stack args into 32/64-bit dst register so
                    // caller padding garbage in the 8-byte slot never leaks into upper bits.
                    try self.asmRM(.{ ._, .movzx }, xtarget.gpReg(regs[0], 4), mem);
                } else {
                    try self.asmRM(.{ ._, .mov }, xtarget.gpReg(regs[0], m.byte_size), mem);
                }
            },
            .call_arg_addr => {
                const disp: i32 = @intCast(inst.payload);
                try self.asmRM(.{ ._, .lea }, xtarget.gpReg64(regs[0]), regMem(.rsp, disp, .qword));
            },
            .load, .load_slot, .load_sib => {
                const m = self.isel_res.mem_ops.items[inst.payload];
                const mem: bits.Memory = switch (xop) {
                    .load_slot => self.frameMem(self.slotDisp(m.slot, m.disp), xtarget.memSize(m.byte_size)),
                    .load_sib => if (m.uav_id != isel.NONE_UAV) blk_uav: {
                        const uav_entry = self.ssa_func.uavs.items[m.uav_id];
                        break :blk_uav bits.Memory{
                            .base = .{ .uav = .{
                                .val = @fromBackingInt(uav_entry.val),
                                .orig_ty = @fromBackingInt(uav_entry.orig_ty),
                            } },
                            .mod = .{ .rm = .{
                                .size = xtarget.memSize(m.byte_size),
                                .index = xtarget.gpReg64(regs[1]),
                                .scale = bits.Memory.Scale.fromFactor(@intCast(m.scale)),
                                .disp = m.disp,
                            } },
                        };
                    } else if (m.nav_id != isel.NONE_UAV) bits.Memory{
                        .base = .{ .nav = @fromBackingInt(m.nav_id) },
                        .mod = .{ .rm = .{
                            .size = xtarget.memSize(m.byte_size),
                            .index = xtarget.gpReg64(regs[1]),
                            .scale = bits.Memory.Scale.fromFactor(@intCast(m.scale)),
                            .disp = m.disp,
                        } },
                    } else if (m.slot != .none) self.stackSibMem(
                        m.slot,
                        xtarget.gpReg64(regs[1]),
                        bits.Memory.Scale.fromFactor(@intCast(m.scale)),
                        m.disp,
                        xtarget.memSize(m.byte_size),
                    ) else sibMem(
                        xtarget.gpReg64(regs[1]),
                        xtarget.gpReg64(regs[2]),
                        bits.Memory.Scale.fromFactor(@intCast(m.scale)),
                        m.disp,
                        xtarget.memSize(m.byte_size),
                    ),
                    else => regMem(xtarget.gpReg64(regs[1]), m.disp, xtarget.memSize(m.byte_size)),
                };
                if (m.is_fp) {
                    if (m.byte_size == 64 or isHighFp(regs[0])) {
                        const addr = memToEvexAddr(mem);
                        try self.emitRaw(switch (m.byte_size) {
                            4 => evex.vmovsLoad(false, fpId(regs[0]), addr),
                            8 => evex.vmovsLoad(true, fpId(regs[0]), addr),
                            16, 32, 64 => evex.vmovdquLoad(.e32, evex.VecLen.fromBytes(m.byte_size), fpId(regs[0]), addr, .none),
                            else => unreachable,
                        });
                    } else {
                        const tag: Mir.Inst.FixedTag = switch (m.byte_size) {
                            4 => if (self.has_avx) .{ .v_ss, .mov } else .{ ._ss, .mov },
                            8 => if (self.has_avx) .{ .v_sd, .mov } else .{ ._sd, .mov },
                            16 => if (self.has_avx) .{ .v_dqu, .mov } else .{ ._dqu, .mov },
                            32 => .{ .v_dqu, .mov },
                            else => unreachable,
                        };
                        try self.asmRM(tag, xtarget.fpRegWidth(regs[0], m.byte_size), mem);
                    }
                } else if (m.is_signed) {
                    const dst_bs: u8 = @max(4, vfunc.vregInfo(ops[0].vreg).byte_size);
                    const tag: Mir.Inst.FixedTag = if (m.byte_size == 4) .{ ._d, .movsx } else .{ ._, .movsx };
                    try self.asmRM(tag, xtarget.gpReg(regs[0], dst_bs), mem);
                } else if (m.byte_size < 4) {
                    try self.asmRM(.{ ._, .movzx }, xtarget.gpReg(regs[0], 4), mem);
                } else {
                    try self.asmRM(.{ ._, .mov }, xtarget.gpReg(regs[0], m.byte_size), mem);
                }
            },
            .load_rip => {
                const m = self.isel_res.mem_ops.items[inst.payload];
                const mem: bits.Memory = if (m.uav_id != isel.NONE_UAV) blk_uav: {
                    const uav_entry = self.ssa_func.uavs.items[m.uav_id];
                    break :blk_uav bits.Memory{
                        .base = .{ .uav = .{
                            .val = @fromBackingInt(uav_entry.val),
                            .orig_ty = @fromBackingInt(uav_entry.orig_ty),
                        } },
                        .mod = .{ .rm = .{ .size = xtarget.memSize(m.byte_size), .disp = m.disp } },
                    };
                } else bits.Memory{
                    .base = .{ .nav = @fromBackingInt(m.nav_id) },
                    .mod = .{ .rm = .{ .size = xtarget.memSize(m.byte_size), .disp = m.disp } },
                };
                // On non-PIC ELF (`allowDirectSymPc32()`), narrow loads use `movzx` to zero-extend
                // all 64 bits; on PIC/Mach-O/COFF `Emit.zig` lowers `.mov` directly (with GOT
                // expansion for extern 64-bit symbols) and ISel preserves explicit `zext` for <32b.
                if (m.is_signed) {
                    const dst_bs: u8 = @max(4, vfunc.vregInfo(ops[0].vreg).byte_size);
                    const tag: Mir.Inst.FixedTag = if (m.byte_size == 4) .{ ._d, .movsx } else .{ ._, .movsx };
                    try self.asmRM(tag, xtarget.gpReg(regs[0], dst_bs), mem);
                } else if (m.byte_size < 4 and m.is_fp) {
                    // `m.is_fp` repurposed on `load_rip` (always GP) to signal non-PIC `movzx`!
                    try self.asmRM(.{ ._, .movzx }, xtarget.gpReg(regs[0], 4), mem);
                } else {
                    try self.asmRM(.{ ._, .mov }, xtarget.gpReg(regs[0], m.byte_size), mem);
                }
            },
            .store, .store_slot, .store_sib => {
                const m = self.isel_res.mem_ops.items[inst.payload];
                const mem: bits.Memory = switch (xop) {
                    .store_slot => self.frameMem(self.slotDisp(m.slot, m.disp), xtarget.memSize(m.byte_size)),
                    .store_sib => if (m.slot != .none) self.stackSibMem(
                        m.slot,
                        xtarget.gpReg64(regs[0]),
                        bits.Memory.Scale.fromFactor(@intCast(m.scale)),
                        m.disp,
                        xtarget.memSize(m.byte_size),
                    ) else sibMem(
                        xtarget.gpReg64(regs[0]),
                        xtarget.gpReg64(regs[1]),
                        bits.Memory.Scale.fromFactor(@intCast(m.scale)),
                        m.disp,
                        xtarget.memSize(m.byte_size),
                    ),
                    else => regMem(xtarget.gpReg64(regs[0]), m.disp, xtarget.memSize(m.byte_size)),
                };
                const val_pr = switch (xop) {
                    .store_slot => regs[0],
                    .store_sib => if (m.slot != .none) regs[1] else regs[2],
                    else => regs[1],
                };
                if (m.is_fp) {
                    if (m.byte_size == 64 or isHighFp(val_pr)) {
                        const addr = memToEvexAddr(mem);
                        try self.emitRaw(switch (m.byte_size) {
                            4 => evex.vmovsStore(false, addr, fpId(val_pr)),
                            8 => evex.vmovsStore(true, addr, fpId(val_pr)),
                            16, 32, 64 => evex.vmovdquStore(.e32, evex.VecLen.fromBytes(m.byte_size), addr, fpId(val_pr), .none),
                            else => unreachable,
                        });
                    } else {
                        const tag: Mir.Inst.FixedTag = switch (m.byte_size) {
                            4 => if (self.has_avx) .{ .v_ss, .mov } else .{ ._ss, .mov },
                            8 => if (self.has_avx) .{ .v_sd, .mov } else .{ ._sd, .mov },
                            16 => if (self.has_avx) .{ .v_dqu, .mov } else .{ ._dqu, .mov },
                            32 => .{ .v_dqu, .mov },
                            else => unreachable,
                        };
                        try self.asmMR(tag, mem, xtarget.fpRegWidth(val_pr, m.byte_size));
                    }
                } else {
                    try self.asmMR(.{ ._, .mov }, mem, xtarget.gpReg(val_pr, m.byte_size));
                }
            },
            .store_rip => {
                const m = self.isel_res.mem_ops.items[inst.payload];
                const mem: bits.Memory = .{
                    .base = .{ .nav = @fromBackingInt(m.nav_id) },
                    .mod = .{ .rm = .{ .size = xtarget.memSize(m.byte_size), .disp = m.disp } },
                };
                try self.asmMR(.{ ._, .mov }, mem, xtarget.gpReg(regs[0], m.byte_size));
            },
            .atomic_store_sc, .atomic_store_sc_slot, .atomic_store_sc_sib, .atomic_store_sc_rip => {
                const m = self.isel_res.mem_ops.items[inst.payload];
                const mem: bits.Memory = switch (xop) {
                    .atomic_store_sc_rip => .{
                        .base = .{ .nav = @fromBackingInt(m.nav_id) },
                        .mod = .{ .rm = .{ .size = xtarget.memSize(m.byte_size), .disp = m.disp } },
                    },
                    .atomic_store_sc_slot => self.frameMem(self.slotDisp(m.slot, m.disp), xtarget.memSize(m.byte_size)),
                    .atomic_store_sc_sib => if (m.slot != .none) self.stackSibMem(
                        m.slot,
                        xtarget.gpReg64(regs[0]),
                        bits.Memory.Scale.fromFactor(@intCast(m.scale)),
                        m.disp,
                        xtarget.memSize(m.byte_size),
                    ) else sibMem(
                        xtarget.gpReg64(regs[0]),
                        xtarget.gpReg64(regs[1]),
                        bits.Memory.Scale.fromFactor(@intCast(m.scale)),
                        m.disp,
                        xtarget.memSize(m.byte_size),
                    ),
                    else => regMem(xtarget.gpReg64(regs[0]), m.disp, xtarget.memSize(m.byte_size)),
                };
                const val_pr = switch (xop) {
                    .atomic_store_sc_rip, .atomic_store_sc_slot => regs[0],
                    .atomic_store_sc_sib => if (m.slot != .none) regs[1] else regs[2],
                    else => regs[1],
                };
                assert(val_pr != xtarget.gp.r10);
                // Stage `val` into reserved GP scratch `r10` so `xchg`'s implicit writeback of
                // the old memory value NEVER clobbers `val`'s physical register if still live.
                if (m.byte_size == 8) {
                    try self.asmRR(.{ ._, .mov }, .r10, xtarget.gpReg64(val_pr));
                } else {
                    try self.asmRR(.{ ._, .mov }, .r10d, xtarget.gpReg(val_pr, 4));
                }
                // `xchg [mem], reg` implies hardware `LOCK` on x86_64, providing full StoreLoad
                // sequential consistency (`seq_cst`).
                try self.asmMR(.{ ._g, .xch }, mem, xtarget.gpReg(xtarget.gp.r10, m.byte_size));
            },
            .atomic_rmw => {
                const dec = isel.decodeAtomicRmwPayload(inst.payload);
                const bs = dec.byte_size;
                const dst_pr = regs[0];
                const ptr_pr = regs[1];
                const val_pr = regs[2];
                assert(dst_pr != ptr_pr and dst_pr != val_pr);
                assert(dst_pr != xtarget.gp.r10 and ptr_pr != xtarget.gp.r10 and val_pr != xtarget.gp.r10);
                const mem = regMem(xtarget.gpReg64(ptr_pr), 0, xtarget.memSize(bs));
                switch (dec.op) {
                    .xchg => {
                        if (bs == 8) {
                            try self.asmRR(.{ ._, .mov }, xtarget.gpReg64(dst_pr), xtarget.gpReg64(val_pr));
                        } else {
                            try self.asmRR(.{ ._, .mov }, xtarget.gpReg(dst_pr, 4), xtarget.gpReg(val_pr, 4));
                        }
                        try self.asmMR(.{ ._g, .xch }, mem, xtarget.gpReg(dst_pr, bs));
                        if (bs < 4) {
                            try self.asmRR(.{ ._, .movzx }, xtarget.gpReg(dst_pr, 4), xtarget.gpReg(dst_pr, bs));
                        }
                    },
                    .add, .sub => {
                        if (bs == 8) {
                            try self.asmRR(.{ ._, .mov }, xtarget.gpReg64(dst_pr), xtarget.gpReg64(val_pr));
                            if (dec.op == .sub) try self.asmR(.{ ._, .neg }, xtarget.gpReg64(dst_pr));
                        } else {
                            try self.asmRR(.{ ._, .mov }, xtarget.gpReg(dst_pr, 4), xtarget.gpReg(val_pr, 4));
                            // Two's-complement negation mod 2^32 matches mod 2^8 and mod 2^16
                            // in the low 8/16 bits with zero partial-register stalls.
                            if (dec.op == .sub) try self.asmR(.{ ._, .neg }, xtarget.gpReg(dst_pr, 4));
                        }
                        try self.asmMR(.{ .@"lock _", .xadd }, mem, xtarget.gpReg(dst_pr, bs));
                        if (bs < 4) {
                            try self.asmRR(.{ ._, .movzx }, xtarget.gpReg(dst_pr, 4), xtarget.gpReg(dst_pr, bs));
                        }
                    },
                    .bit_and, .bit_or, .bit_xor, .bit_nand, .max_s, .min_s, .max_u, .min_u => {
                        assert(dst_pr == xtarget.gp.rax);
                        // Initial load into `rax` (zero-extended for 1/2/4B). On CAS failure,
                        // `lock cmpxchg` updates only `al`/`ax`/`eax`/`rax`, preserving zeroed
                        // upper bits `[63:8]`/`[63:16]` across every retry and on loop exit.
                        if (bs < 4) {
                            try self.asmRM(.{ ._, .movzx }, .eax, mem);
                        } else if (bs == 4) {
                            try self.asmRM(.{ ._, .mov }, .eax, mem);
                        } else {
                            try self.asmRM(.{ ._, .mov }, .rax, mem);
                        }
                        const loop_lbl: Mir.Inst.Index = @intCast(self.insts.len);
                        self.cur_block_mir_start = loop_lbl;
                        self.last_cmp.clear();

                        const acc_w: Register = if (bs == 8) .rax else .eax;
                        const tmp_w: Register = if (bs == 8) .r10 else .r10d;
                        const val_w: Register = if (bs == 8) xtarget.gpReg64(val_pr) else xtarget.gpReg(val_pr, 4);
                        try self.asmRR(.{ ._, .mov }, tmp_w, acc_w);
                        switch (dec.op) {
                            .bit_and => try self.asmRR(.{ ._, .@"and" }, tmp_w, val_w),
                            .bit_or => try self.asmRR(.{ ._, .@"or" }, tmp_w, val_w),
                            .bit_xor => try self.asmRR(.{ ._, .xor }, tmp_w, val_w),
                            .bit_nand => {
                                try self.asmRR(.{ ._, .@"and" }, tmp_w, val_w);
                                try self.asmR(.{ ._, .not }, tmp_w);
                            },
                            .max_s, .min_s, .max_u, .min_u => {
                                // Compare at exact byte width `bs` so dirty upper bits in `val_pr`
                                // never affect 1/2B signed/unsigned ordering, then select with
                                // 32/64-bit `cmov` (x86 has no 8-bit `cmov`, and 32-bit `cmov`
                                // avoids 16-bit partial-register stalls).
                                try self.asmRR(.{ ._, .cmp }, xtarget.gpReg(xtarget.gp.rax, bs), xtarget.gpReg(val_pr, bs));
                                const cc: Condition = switch (dec.op) {
                                    .max_s => .l,
                                    .min_s => .g,
                                    .max_u => .b,
                                    .min_u => .a,
                                    else => unreachable,
                                };
                                try self.asmCmovcc(cc, tmp_w, val_w);
                            },
                            else => unreachable,
                        }
                        try self.asmMR(.{ .@"lock _", .cmpxchg }, mem, xtarget.gpReg(xtarget.gp.r10, bs));
                        const jne_idx = try self.asmJccPlaceholder(.ne);
                        self.insts.items(.data)[jne_idx].inst.inst = loop_lbl;

                        const after_lbl: Mir.Inst.Index = @intCast(self.insts.len);
                        self.cur_block_mir_start = after_lbl;
                        self.last_cmp.clear();
                        self.max_internal_jmp_target = @max(self.max_internal_jmp_target, loop_lbl);
                    },
                }
            },
            .atomic_cmpxchg => {
                const bs: u8 = @truncate(inst.payload);
                assert(regs[0] == xtarget.gp.rax and regs[2] == xtarget.gp.rax);
                const mem = regMem(xtarget.gpReg64(regs[1]), 0, xtarget.memSize(bs));
                try self.asmMR(.{ .@"lock _", .cmpxchg }, mem, xtarget.gpReg(regs[3], bs));
                // 8/16-bit `lock cmpxchg` only updates `al`/`ax` on failure and leaves upper bits
                // untouched on success; zero-extend to 64 bits so downstream consumers see clean bits.
                if (bs < 4) {
                    try self.asmRR(.{ ._, .movzx }, .eax, xtarget.gpReg(xtarget.gp.rax, bs));
                }
            },
            .prefetch_mem, .prefetch_sib => {
                const pf = self.isel_res.prefetch_ops.items[inst.payload];
                const m = pf.mem;
                const mem: bits.Memory = if (xop == .prefetch_sib)
                    if (m.slot != .none) self.stackSibMem(
                        m.slot,
                        xtarget.gpReg64(regs[0]),
                        bits.Memory.Scale.fromFactor(@intCast(m.scale)),
                        m.disp,
                        .byte,
                    ) else sibMem(
                        xtarget.gpReg64(regs[0]),
                        xtarget.gpReg64(regs[1]),
                        bits.Memory.Scale.fromFactor(@intCast(m.scale)),
                        m.disp,
                        .byte,
                    )
                else if (m.slot != .none)
                    self.frameMem(self.slotDisp(m.slot, m.disp), .byte)
                else
                    regMem(xtarget.gpReg64(regs[0]), m.disp, .byte);
                const fixes: Mir.Inst.Fixes = if (pf.rw == 1 and self.has_prfchw)
                    ._w
                else switch (pf.locality) {
                    0 => ._nta,
                    1 => ._t2,
                    2 => ._t1,
                    3 => ._t0,
                };
                try self.asmM(.{ fixes, .prefetch }, mem);
            },
            .store_imm, .store_slot_imm, .store_sib_imm, .store_imm_rip => {
                const si = self.isel_res.store_imm_ops.items[inst.payload];
                const m = si.mem;
                const mem: bits.Memory = switch (xop) {
                    .store_imm_rip => .{
                        .base = .{ .nav = @fromBackingInt(m.nav_id) },
                        .mod = .{ .rm = .{ .size = xtarget.memSize(m.byte_size), .disp = m.disp } },
                    },
                    .store_slot_imm => self.frameMem(self.slotDisp(m.slot, m.disp), xtarget.memSize(m.byte_size)),
                    .store_sib_imm => if (m.slot != .none) self.stackSibMem(
                        m.slot,
                        xtarget.gpReg64(regs[0]),
                        bits.Memory.Scale.fromFactor(@intCast(m.scale)),
                        m.disp,
                        xtarget.memSize(m.byte_size),
                    ) else sibMem(
                        xtarget.gpReg64(regs[0]),
                        xtarget.gpReg64(regs[1]),
                        bits.Memory.Scale.fromFactor(@intCast(m.scale)),
                        m.disp,
                        xtarget.memSize(m.byte_size),
                    ),
                    else => regMem(xtarget.gpReg64(regs[0]), m.disp, xtarget.memSize(m.byte_size)),
                };
                try self.asmMI_s(.{ ._, .mov }, mem, si.imm32);
            },
            .rep_movsb => {
                try self.asmNone(.{ .@"rep _sb", .mov });
            },
            .rep_movsq_fast => {
                try self.emitFastDynamicMemcpyBody();
            },
            .movbe_load => {
                const m = self.isel_res.mem_ops.items[inst.payload];
                const mem: bits.Memory = if (m.slot != .none)
                    if (ops.len == 1)
                        self.frameMem(self.slotDisp(m.slot, m.disp), xtarget.memSize(m.byte_size))
                    else
                        self.stackSibMem(
                            m.slot,
                            xtarget.gpReg64(regs[1]),
                            bits.Memory.Scale.fromFactor(@intCast(m.scale)),
                            m.disp,
                            xtarget.memSize(m.byte_size),
                        )
                else if (ops.len == 2)
                    regMem(xtarget.gpReg64(regs[1]), m.disp, xtarget.memSize(m.byte_size))
                else
                    sibMem(
                        xtarget.gpReg64(regs[1]),
                        xtarget.gpReg64(regs[2]),
                        bits.Memory.Scale.fromFactor(@intCast(m.scale)),
                        m.disp,
                        xtarget.memSize(m.byte_size),
                    );
                try self.asmRM(.{ ._be, .mov }, xtarget.gpReg(regs[0], m.byte_size), mem);
            },
            .movbe_store => {
                const m = self.isel_res.mem_ops.items[inst.payload];
                const mem: bits.Memory = if (m.slot != .none)
                    if (ops.len == 1)
                        self.frameMem(self.slotDisp(m.slot, m.disp), xtarget.memSize(m.byte_size))
                    else
                        self.stackSibMem(
                            m.slot,
                            xtarget.gpReg64(regs[0]),
                            bits.Memory.Scale.fromFactor(@intCast(m.scale)),
                            m.disp,
                            xtarget.memSize(m.byte_size),
                        )
                else if (ops.len == 2)
                    regMem(xtarget.gpReg64(regs[0]), m.disp, xtarget.memSize(m.byte_size))
                else
                    sibMem(
                        xtarget.gpReg64(regs[0]),
                        xtarget.gpReg64(regs[1]),
                        bits.Memory.Scale.fromFactor(@intCast(m.scale)),
                        m.disp,
                        xtarget.memSize(m.byte_size),
                    );
                const val_pr = regs[ops.len - 1];
                try self.asmMR(.{ ._be, .mov }, mem, xtarget.gpReg(val_pr, m.byte_size));
            },
            .rep_stosb => {
                try self.asmNone(.{ .@"rep _sb", .sto });
            },
            .rep_stosq_const => {
                const len = self.isel_res.imms64.items[inst.payload];
                const qwords = len >> 3;
                const rem = len & 7;
                try self.asmRR(.{ ._, .xor }, .eax, .eax);
                if (qwords > 0) {
                    if (qwords <= std.math.maxInt(u32)) {
                        try self.asmRI_u(.{ ._, .mov }, .ecx, @intCast(qwords));
                    } else {
                        try self.asmRI_64(.{ ._, .mov }, .rcx, qwords);
                    }
                    try self.asmNone(.{ .@"rep _sq", .sto });
                }
                if ((rem & 4) != 0) try self.asmNone(.{ ._sd, .sto });
                if ((rem & 2) != 0) try self.asmNone(.{ ._sw, .sto });
                if ((rem & 1) != 0) try self.asmNone(.{ ._sb, .sto });
            },
            .rep_stosq_zero => {
                // Fast GP-only variable-length zero fill: overlapping 0..64B scalar stores
                // (avoiding Zen 3 / Intel ERMS `rep stosq` ~15-cycle microcode startup on small
                // `palloc0` structs) + overlapping final 8B store & `shr rcx, 3; rep stosq` for
                // `> 64B` with ZERO `rep stosb` microcode stalls!
                try self.asmRR(.{ ._, .xor }, .eax, .eax);
                try self.emitFastDynamicMemsetBody();
            },
            .rep_stosq_var => {
                // Fast GP-only variable-length arbitrary-byte fill: zero-extend `al` to scrub
                // any dirty upper 56 bits of `rax`, splat across all 8 bytes via `0x0101010101010101`
                // (`r10` is declared clobbered), then share the overlapping store + `rep stosq` body.
                try self.asmRR(.{ ._, .movzx }, .eax, .al);
                try self.asmRI_64(.{ ._, .mov }, .r10, 0x0101_0101_0101_0101);
                try self.asmRR(.{ .i_, .mul }, .rax, .r10);
                try self.emitFastDynamicMemsetBody();
            },
            .call_memcpy => {
                try self.emitVzeroupperBeforeCall(vfunc, ops);
                const sym = self.memcpy_str orelse blk: {
                    const start: u32 = @intCast(self.string_bytes.items.len);
                    try self.string_bytes.appendSlice(self.gpa, "memcpy\x00");
                    const s: Mir.NullTerminatedString = @fromBackingInt(start);
                    self.memcpy_str = s;
                    break :blk s;
                };
                _ = try self.addInst(.{
                    .tag = .call,
                    .ops = .extern_func,
                    .data = .{ .extern_func = sym },
                });
            },
            .call_memmove => {
                try self.emitVzeroupperBeforeCall(vfunc, ops);
                const sym = self.memmove_str orelse blk: {
                    const start: u32 = @intCast(self.string_bytes.items.len);
                    try self.string_bytes.appendSlice(self.gpa, "memmove\x00");
                    const s: Mir.NullTerminatedString = @fromBackingInt(start);
                    self.memmove_str = s;
                    break :blk s;
                };
                _ = try self.addInst(.{
                    .tag = .call,
                    .ops = .extern_func,
                    .data = .{ .extern_func = sym },
                });
            },
            .call_memset => {
                try self.emitVzeroupperBeforeCall(vfunc, ops);
                // Zero-extend `i8` fill byte to full C `int` argument register (SysV `esi`, Win64 `edx`),
                // skipping when payload bit 1 marks a constant `0` (already zeroed by `xor esi, esi`).
                if ((inst.payload & 2) == 0) {
                    if ((inst.payload & 1) != 0) {
                        try self.asmRR(.{ ._, .movzx }, .edx, .dl);
                    } else {
                        try self.asmRR(.{ ._, .movzx }, .esi, .sil);
                    }
                }
                const sym = self.memset_str orelse blk: {
                    const start: u32 = @intCast(self.string_bytes.items.len);
                    try self.string_bytes.appendSlice(self.gpa, "memset\x00");
                    const s: Mir.NullTerminatedString = @fromBackingInt(start);
                    self.memset_str = s;
                    break :blk s;
                };
                _ = try self.addInst(.{
                    .tag = .call,
                    .ops = .extern_func,
                    .data = .{ .extern_func = sym },
                });
            },
            .tail_call_memset => {
                try self.emitVzeroupperBeforeCall(vfunc, ops);
                if ((inst.payload & 2) == 0) {
                    try self.asmRR(.{ ._, .movzx }, .esi, .sil);
                }
                try self.emitEpilogueFrame();
                const sym = self.memset_str orelse blk: {
                    const start: u32 = @intCast(self.string_bytes.items.len);
                    try self.string_bytes.appendSlice(self.gpa, "memset\x00");
                    const s: Mir.NullTerminatedString = @fromBackingInt(start);
                    self.memset_str = s;
                    break :blk s;
                };
                _ = try self.addInst(.{
                    .tag = .j,
                    .ops = .extern_func,
                    .data = .{ .extern_func = sym },
                });
            },
            .lea_add => {
                const bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                const dst_r = xtarget.gpReg(regs[0], bs);
                if (folded_rmw) |rmw| {
                    try self.asmMR(.{ ._, .add }, self.frameMem(rmw.disp, xtarget.memSize(rmw.byte_size)), xtarget.gpReg(rmw.rhs_reg, rmw.byte_size));
                } else if (folded) |f| {
                    try self.asmRM(.{ ._, .add }, dst_r, self.frameMem(f.disp, xtarget.memSize(bs)));
                } else if (regs[0] == regs[1]) {
                    try self.asmRR(.{ ._, .add }, dst_r, xtarget.gpReg(regs[2], bs));
                } else if (regs[0] == regs[2]) {
                    try self.asmRR(.{ ._, .add }, dst_r, xtarget.gpReg(regs[1], bs));
                } else {
                    // Both `r13` and `rbp` have `lowEnc() == 5`, forcing a slower 3-cycle
                    // `[base + index*1 + disp8=0]` LEA encoding when placed in the base slot.
                    const b_disp0 = regs[1] == xtarget.gp.r13 or regs[1] == xtarget.gp.rbp;
                    const i_disp0 = regs[2] == xtarget.gp.r13 or regs[2] == xtarget.gp.rbp;
                    const b_pr = if (b_disp0 and !i_disp0) regs[2] else regs[1];
                    const i_pr = if (b_pr == regs[1]) regs[2] else regs[1];
                    const mem = sibMem(xtarget.gpReg64(b_pr), xtarget.gpReg64(i_pr), .@"1", 0, .qword);
                    try self.asmRM(.{ ._, .lea }, dst_r, mem);
                }
            },
            .lea_add_imm => {
                const bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                const dst_r = xtarget.gpReg(regs[0], bs);
                const imm_s: i32 = @truncate(@as(i64, @bitCast(self.isel_res.imms64.items[inst.payload])));
                if (imm_s == 0) {
                    if (folded) |f| {
                        try self.asmRM(.{ ._, .mov }, dst_r, self.frameMem(f.disp, xtarget.memSize(bs)));
                    } else if (regs[0] != regs[1] or bs == 4) {
                        try self.asmRR(.{ ._, .mov }, dst_r, xtarget.gpReg(regs[1], bs));
                    }
                } else if (regs[0] == regs[1]) {
                    try self.asmRI_s(.{ ._, .add }, dst_r, imm_s);
                } else {
                    try self.asmRM(.{ ._, .lea }, dst_r, regMem(xtarget.gpReg64(regs[1]), imm_s, .qword));
                }
            },
            .lea_scale => {
                const bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                const dst_r = xtarget.gpReg(regs[0], bs);
                const src64 = xtarget.gpReg64(regs[1]);
                const mem = sibMem(src64, src64, bits.Memory.Scale.fromFactor(@intCast(inst.payload)), 0, .qword);
                try self.asmRM(.{ ._, .lea }, dst_r, mem);
            },
            .lea_sib => {
                const bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                const dst_r = xtarget.gpReg(regs[0], bs);
                const m = self.isel_res.mem_ops.items[inst.payload];
                const mem = sibMem(
                    xtarget.gpReg64(regs[1]),
                    xtarget.gpReg64(regs[2]),
                    bits.Memory.Scale.fromFactor(@intCast(m.scale)),
                    m.disp,
                    .qword,
                );
                try self.asmRM(.{ ._, .lea }, dst_r, mem);
            },
            .imul_imm => {
                const bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                const imm_s: i32 = @truncate(@as(i64, @bitCast(self.isel_res.imms64.items[inst.payload])));
                if (folded) |f| {
                    try self.asmRMI_s(.{ .i_, .mul }, xtarget.gpReg(regs[0], bs), self.frameMem(f.disp, xtarget.memSize(bs)), imm_s);
                } else {
                    try self.asmRRI_s(.{ .i_, .mul }, xtarget.gpReg(regs[0], bs), xtarget.gpReg(regs[1], bs), imm_s);
                }
            },
            .andn => {
                const bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                if (folded) |f| {
                    try self.asmRRM(.{ ._, .andn }, xtarget.gpReg(regs[0], bs), xtarget.gpReg(regs[1], bs), self.frameMem(f.disp, xtarget.memSize(bs)));
                } else {
                    try self.asmRRR(.{ ._, .andn }, xtarget.gpReg(regs[0], bs), xtarget.gpReg(regs[1], bs), xtarget.gpReg(regs[2], bs));
                }
            },
            .blsr, .blsi, .blsmsk => {
                const bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                const tag: Mir.Inst.FixedTag = switch (xop) {
                    .blsr => .{ ._r, .bls },
                    .blsi => .{ ._i, .bls },
                    .blsmsk => .{ ._msk, .bls },
                    else => unreachable,
                };
                if (folded) |f| {
                    try self.asmRM(tag, xtarget.gpReg(regs[0], bs), self.frameMem(f.disp, xtarget.memSize(bs)));
                } else {
                    try self.asmRR(tag, xtarget.gpReg(regs[0], bs), xtarget.gpReg(regs[1], bs));
                }
            },
            .bextr => {
                const bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                if (folded) |f| {
                    try self.asmRMR(.{ ._, .bextr }, xtarget.gpReg(regs[0], bs), self.frameMem(f.disp, xtarget.memSize(bs)), xtarget.gpReg(regs[2], bs));
                } else {
                    try self.asmRRR(.{ ._, .bextr }, xtarget.gpReg(regs[0], bs), xtarget.gpReg(regs[1], bs), xtarget.gpReg(regs[2], bs));
                }
            },
            .bzhi => {
                const bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                if (folded) |f| {
                    try self.asmRMR(.{ ._, .bzhi }, xtarget.gpReg(regs[0], bs), self.frameMem(f.disp, xtarget.memSize(bs)), xtarget.gpReg(regs[2], bs));
                } else {
                    try self.asmRRR(.{ ._, .bzhi }, xtarget.gpReg(regs[0], bs), xtarget.gpReg(regs[1], bs), xtarget.gpReg(regs[2], bs));
                }
            },
            .gp_alu_mem, .gp_alu_sib => {
                const am = self.isel_res.gp_alu_mem_ops.items[inst.payload];
                const bs = am.mem.byte_size;
                const tag: Mir.Inst.FixedTag = switch (am.kind) {
                    .add => .{ ._, .add },
                    .sub => .{ ._, .sub },
                    .bit_and => .{ ._, .@"and" },
                    .bit_or => .{ ._, .@"or" },
                    .bit_xor => .{ ._, .xor },
                };
                const mem: bits.Memory = if (xop == .gp_alu_sib)
                    if (am.mem.uav_id != isel.NONE_UAV) blk_uav: {
                        const uav_entry = self.ssa_func.uavs.items[am.mem.uav_id];
                        break :blk_uav bits.Memory{
                            .base = .{ .uav = .{
                                .val = @fromBackingInt(uav_entry.val),
                                .orig_ty = @fromBackingInt(uav_entry.orig_ty),
                            } },
                            .mod = .{ .rm = .{
                                .size = xtarget.memSize(bs),
                                .index = xtarget.gpReg64(regs[2]),
                                .scale = bits.Memory.Scale.fromFactor(@intCast(am.mem.scale)),
                                .disp = am.mem.disp,
                            } },
                        };
                    } else if (am.mem.nav_id != isel.NONE_UAV) bits.Memory{
                        .base = .{ .nav = @fromBackingInt(am.mem.nav_id) },
                        .mod = .{ .rm = .{
                            .size = xtarget.memSize(bs),
                            .index = xtarget.gpReg64(regs[2]),
                            .scale = bits.Memory.Scale.fromFactor(@intCast(am.mem.scale)),
                            .disp = am.mem.disp,
                        } },
                    } else if (am.mem.slot != .none) self.stackSibMem(
                        am.mem.slot,
                        xtarget.gpReg64(regs[2]),
                        bits.Memory.Scale.fromFactor(@intCast(am.mem.scale)),
                        am.mem.disp,
                        xtarget.memSize(bs),
                    ) else sibMem(
                        xtarget.gpReg64(regs[2]),
                        xtarget.gpReg64(regs[3]),
                        bits.Memory.Scale.fromFactor(@intCast(am.mem.scale)),
                        am.mem.disp,
                        xtarget.memSize(bs),
                    )
                else if (am.mem.slot != .none)
                    self.frameMem(self.slotDisp(am.mem.slot, am.mem.disp), xtarget.memSize(bs))
                else
                    regMem(xtarget.gpReg64(regs[2]), am.mem.disp, xtarget.memSize(bs));
                try self.asmRM(tag, xtarget.gpReg(regs[0], bs), mem);
            },
            .gp_rmw_mem, .gp_rmw_sib => {
                const rmw = self.isel_res.gp_rmw_mem_ops.items[inst.payload];
                const bs = rmw.mem.byte_size;
                const tag: Mir.Inst.FixedTag = switch (rmw.kind) {
                    .add => .{ ._, .add },
                    .sub => .{ ._, .sub },
                    .bit_and => .{ ._, .@"and" },
                    .bit_or => .{ ._, .@"or" },
                    .bit_xor => .{ ._, .xor },
                };
                const mem: bits.Memory = if (xop == .gp_rmw_sib)
                    if (rmw.mem.slot != .none) self.stackSibMem(
                        rmw.mem.slot,
                        xtarget.gpReg64(regs[0]),
                        bits.Memory.Scale.fromFactor(@intCast(rmw.mem.scale)),
                        rmw.mem.disp,
                        xtarget.memSize(bs),
                    ) else sibMem(
                        xtarget.gpReg64(regs[0]),
                        xtarget.gpReg64(regs[1]),
                        bits.Memory.Scale.fromFactor(@intCast(rmw.mem.scale)),
                        rmw.mem.disp,
                        xtarget.memSize(bs),
                    )
                else if (rmw.mem.slot != .none)
                    self.frameMem(self.slotDisp(rmw.mem.slot, rmw.mem.disp), xtarget.memSize(bs))
                else
                    regMem(xtarget.gpReg64(regs[0]), rmw.mem.disp, xtarget.memSize(bs));
                if (rmw.is_imm) {
                    try self.asmMI_s(tag, mem, rmw.imm32);
                } else {
                    try self.asmMR(tag, mem, xtarget.gpReg(regs[regs.len - 1], bs));
                }
            },
            .add, .sub, .bit_and, .bit_or, .bit_xor => {
                const bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                const tag: Mir.Inst.FixedTag = switch (xop) {
                    .add => .{ ._, .add },
                    .sub => .{ ._, .sub },
                    .bit_and => .{ ._, .@"and" },
                    .bit_or => .{ ._, .@"or" },
                    .bit_xor => .{ ._, .xor },
                    else => unreachable,
                };
                if (folded_rmw) |rmw| {
                    try self.asmMR(tag, self.frameMem(rmw.disp, xtarget.memSize(rmw.byte_size)), xtarget.gpReg(rmw.rhs_reg, rmw.byte_size));
                } else if (folded) |f| {
                    try self.asmRM(tag, xtarget.gpReg(regs[0], bs), self.frameMem(f.disp, xtarget.memSize(bs)));
                } else {
                    try self.asmRR(tag, xtarget.gpReg(regs[0], bs), xtarget.gpReg(regs[2], bs));
                }
            },
            .add_imm, .sub_imm, .bit_and_imm, .bit_or_imm, .bit_xor_imm => {
                const bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                const imm_s: i32 = @truncate(@as(i64, @bitCast(self.isel_res.imms64.items[inst.payload])));
                const tag: Mir.Inst.FixedTag = switch (xop) {
                    .add_imm => .{ ._, .add },
                    .sub_imm => .{ ._, .sub },
                    .bit_and_imm => .{ ._, .@"and" },
                    .bit_or_imm => .{ ._, .@"or" },
                    .bit_xor_imm => .{ ._, .xor },
                    else => unreachable,
                };
                try self.asmRI_s(tag, xtarget.gpReg(regs[0], bs), imm_s);
            },
            .add_sub_carry => {
                // Fused 2-limb carry/borrow arithmetic (`add/sub lo, b_lo; adc/sbb hi, b_hi`).
                // Because both `def0(lo)` and `def1(hi)` are tied defs, regalloc guarantees
                // `regs[0] != regs[1]`. The only aliasing hazard is `b_hi == regs[0]` (same
                // VReg for `a_lo` and `b_hi`), handled by saving `regs[0]` into `r10` first.
                const info = self.isel_res.add_sub_carry_ops.items[inst.payload];
                const bs = info.byte_size;
                const lo_r = xtarget.gpReg(regs[0], bs);
                const hi_r = xtarget.gpReg(regs[1], bs);
                const lo_tag: Mir.Inst.FixedTag = if (info.is_sub) .{ ._, .sub } else .{ ._, .add };
                const hi_tag: Mir.Inst.FixedTag = if (info.is_sub) .{ ._, .sbb } else .{ ._, .adc };
                var op_i: usize = 4;
                const b_lo_pr: ?PhysReg = if (!info.lo_has_imm) blk_bl: {
                    const pr = regs[op_i];
                    op_i += 1;
                    break :blk_bl pr;
                } else null;
                const b_hi_pr: ?PhysReg = if (!info.hi_has_imm) regs[op_i] else null;

                var b_hi_r: ?Register = if (b_hi_pr) |pr| xtarget.gpReg(pr, bs) else null;
                if (b_hi_pr != null and b_hi_pr.? == regs[0]) {
                    const r10_w: Register = if (bs == 8) .r10 else .r10d;
                    try self.asmRR(.{ ._, .mov }, r10_w, lo_r);
                    b_hi_r = r10_w;
                }
                if (b_lo_pr) |pr| {
                    try self.asmRR(lo_tag, lo_r, xtarget.gpReg(pr, bs));
                } else {
                    try self.asmRI_s(lo_tag, lo_r, info.lo_imm32);
                }
                if (b_hi_r) |hr| {
                    try self.asmRR(hi_tag, hi_r, hr);
                } else {
                    try self.asmRI_s(hi_tag, hi_r, info.hi_imm32);
                }
            },
            .cmp_carry_alu => {
                const c = self.isel_res.cmp_ops.items[inst.payload];
                const dst_bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                const x_r = xtarget.gpReg(regs[2], c.byte_size);
                const y_r = xtarget.gpReg(regs[3], c.byte_size);
                // Reuse EFLAGS only on an exact non-swapped `cmp x_r, y_r` so CF == (x <u y).
                if (!(self.last_cmp.kind == .rr and self.last_cmp.lhs == x_r and self.last_cmp.rhs == y_r)) {
                    try self.asmRR(.{ ._, .cmp }, x_r, y_r);
                }
                const tag: Mir.Inst.FixedTag = if (c.is_sub) .{ ._, .sbb } else .{ ._, .adc };
                try self.asmRI_s(tag, xtarget.gpReg(regs[0], dst_bs), 0);
            },
            .cmp_imm_carry_alu => {
                const c = self.isel_res.cmp_ops.items[inst.payload];
                const dst_bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                const x_r = xtarget.gpReg(regs[2], c.byte_size);
                if (!(self.last_cmp.kind == .ri and self.last_cmp.lhs == x_r and self.last_cmp.imm32 == c.imm32)) {
                    try self.asmRI_s(.{ ._, .cmp }, x_r, c.imm32);
                }
                const tag: Mir.Inst.FixedTag = if (c.is_sub) .{ ._, .sbb } else .{ ._, .adc };
                try self.asmRI_s(tag, xtarget.gpReg(regs[0], dst_bs), 0);
            },
            .neg_sbb_mask => {
                const cmp_bs: u8 = @truncate(inst.payload);
                const dst_bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                try self.asmR(.{ ._, .neg }, xtarget.gpReg(regs[0], cmp_bs));
                const dst_r = xtarget.gpReg(regs[0], dst_bs);
                try self.asmRR(.{ ._, .sbb }, dst_r, dst_r);
            },
            .cmp_sbb_mask => {
                const c = self.isel_res.cmp_ops.items[inst.payload];
                const dst_bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                const x_r = xtarget.gpReg(regs[1], c.byte_size);
                const y_r = xtarget.gpReg(regs[2], c.byte_size);
                if (!(self.last_cmp.kind == .rr and self.last_cmp.lhs == x_r and self.last_cmp.rhs == y_r)) {
                    try self.asmRR(.{ ._, .cmp }, x_r, y_r);
                }
                const dst_r = xtarget.gpReg(regs[0], dst_bs);
                try self.asmRR(.{ ._, .sbb }, dst_r, dst_r);
            },
            .cmp_imm_sbb_mask => {
                const c = self.isel_res.cmp_ops.items[inst.payload];
                const dst_bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                const x_r = xtarget.gpReg(regs[1], c.byte_size);
                if (!(self.last_cmp.kind == .ri and self.last_cmp.lhs == x_r and self.last_cmp.imm32 == c.imm32)) {
                    try self.asmRI_s(.{ ._, .cmp }, x_r, c.imm32);
                }
                const dst_r = xtarget.gpReg(regs[0], dst_bs);
                try self.asmRR(.{ ._, .sbb }, dst_r, dst_r);
            },
            .bit_mod_reg => {
                // Strictly register-register `bts`/`btr`/`btc`: hardware masks bit index mod
                // operand width (unlike memory-operand `bts [mem], r`, which is forbidden here).
                const bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                const kind: isel.BitModKind = @fromBackingInt(@as(u8, @truncate(inst.payload)));
                const fix: Mir.Inst.Fixes = switch (kind) {
                    .bts => ._s,
                    .btr => ._r,
                    .btc => ._c,
                };
                try self.asmRR(.{ fix, .bt }, xtarget.gpReg(regs[0], bs), xtarget.gpReg(regs[2], bs));
            },
            .bit_mod_imm => {
                const bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                const kind: isel.BitModKind = @fromBackingInt(@as(u8, @truncate(inst.payload >> 8)));
                const bit: u8 = @truncate(inst.payload);
                const fix: Mir.Inst.Fixes = switch (kind) {
                    .bts => ._s,
                    .btr => ._r,
                    .btc => ._c,
                };
                try self.asmRI_u(.{ fix, .bt }, xtarget.gpReg(regs[0], bs), bit);
            },
            .imul => {
                const bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                if (folded) |f| {
                    try self.asmRM(.{ .i_, .mul }, xtarget.gpReg(regs[0], bs), self.frameMem(f.disp, xtarget.memSize(bs)));
                } else {
                    // x86 has no 2-op 8-bit imul; 32-bit imul computes identical low 8 bits!
                    const op_bs: u8 = if (bs == 1) 4 else bs;
                    try self.asmRR(.{ .i_, .mul }, xtarget.gpReg(regs[0], op_bs), xtarget.gpReg(regs[2], op_bs));
                }
            },
            .div_u, .div_s, .rem_u, .rem_s => {
                const bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                const is_signed = xop == .div_s or xop == .rem_s;
                const div_pr = regs[2];
                // Copy divisor into scratch r10 first so edx/rdx zeroing or sign-ext never clobbers it!
                if (bs == 1) {
                    const ext: Mir.Inst.FixedTag = if (is_signed) .{ ._, .movsx } else .{ ._, .movzx };
                    try self.asmRR(ext, .r10d, xtarget.gpReg(div_pr, 1));
                    try self.asmRR(ext, .eax, .al);
                    if (is_signed) try self.asmNone(.{ ._, .cdq }) else try self.asmRR(.{ ._, .xor }, .edx, .edx);
                    try self.asmR(if (is_signed) .{ .i_, .div } else .{ ._, .div }, .r10d);
                } else if (bs == 2) {
                    const ext: Mir.Inst.FixedTag = if (is_signed) .{ ._, .movsx } else .{ ._, .movzx };
                    try self.asmRR(ext, .r10d, xtarget.gpReg(div_pr, 2));
                    try self.asmRR(ext, .eax, .ax);
                    if (is_signed) try self.asmNone(.{ ._, .cdq }) else try self.asmRR(.{ ._, .xor }, .edx, .edx);
                    try self.asmR(if (is_signed) .{ .i_, .div } else .{ ._, .div }, .r10d);
                } else if (bs == 4) {
                    try self.asmRR(.{ ._, .mov }, .r10d, xtarget.gpReg(div_pr, 4));
                    if (is_signed) try self.asmNone(.{ ._, .cdq }) else try self.asmRR(.{ ._, .xor }, .edx, .edx);
                    try self.asmR(if (is_signed) .{ .i_, .div } else .{ ._, .div }, .r10d);
                } else {
                    try self.asmRR(.{ ._, .mov }, .r10, xtarget.gpReg64(div_pr));
                    if (is_signed) try self.asmNone(.{ ._, .cqo }) else try self.asmRR(.{ ._, .xor }, .edx, .edx);
                    try self.asmR(if (is_signed) .{ .i_, .div } else .{ ._, .div }, .r10);
                }
            },
            .mul_hi_u => {
                try self.asmR(.{ ._, .mul }, xtarget.gpReg64(regs[2]));
            },
            .mul_hi_s => {
                try self.asmR(.{ .i_, .mul }, xtarget.gpReg64(regs[2]));
            },
            .mul_wide_u => {
                try self.asmR(.{ ._, .mul }, xtarget.gpReg64(regs[3]));
            },
            .mulx_u => {
                // BMI2 `mulx hi, lo, src` (implicit multiplier in `rdx`; folds `[rbp+disp]` spills).
                if (folded) |f| {
                    try self.asmRRM(.{ ._x, .mul }, xtarget.gpReg64(regs[0]), xtarget.gpReg64(regs[1]), self.frameMem(f.disp, .qword));
                } else {
                    try self.asmRRR(.{ ._x, .mul }, xtarget.gpReg64(regs[0]), xtarget.gpReg64(regs[1]), xtarget.gpReg64(regs[3]));
                }
            },
            .mulx_hi_u => {
                // Standalone BMI2 `mulx dst, dst, src` (implicit multiplier in `rdx`):
                // Intel SDM Vol. 2 guarantees when both dst regs are equal, `dst` receives the
                // high 64 bits with zero `rax`/flags clobber and native `[rbp+disp]` folding.
                const dst_r = xtarget.gpReg64(regs[0]);
                if (folded) |f| {
                    try self.asmRRM(.{ ._x, .mul }, dst_r, dst_r, self.frameMem(f.disp, .qword));
                } else {
                    try self.asmRRR(.{ ._x, .mul }, dst_r, dst_r, xtarget.gpReg64(regs[2]));
                }
            },
            .rorx_imm => {
                const bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                if (folded) |f| {
                    try self.asmRMI_u(.{ ._rx, .ro }, xtarget.gpReg(regs[0], bs), self.frameMem(f.disp, xtarget.memSize(bs)), inst.payload);
                } else {
                    try self.asmRRI_u(.{ ._rx, .ro }, xtarget.gpReg(regs[0], bs), xtarget.gpReg(regs[1], bs), inst.payload);
                }
            },
            .shlx, .shrx, .sarx => {
                const bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                const tag: Mir.Inst.FixedTag = switch (xop) {
                    .shlx => .{ ._lx, .sh },
                    .shrx => .{ ._rx, .sh },
                    .sarx => .{ ._rx, .sa },
                    else => unreachable,
                };
                if (folded) |f| {
                    try self.asmRMR(tag, xtarget.gpReg(regs[0], bs), self.frameMem(f.disp, xtarget.memSize(bs)), xtarget.gpReg(regs[2], bs));
                } else {
                    try self.asmRRR(tag, xtarget.gpReg(regs[0], bs), xtarget.gpReg(regs[1], bs), xtarget.gpReg(regs[2], bs));
                }
            },
            .shld_imm, .shrd_imm => {
                const bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                const tag: Mir.Inst.FixedTag = if (xop == .shld_imm) .{ ._ld, .sh } else .{ ._rd, .sh };
                try self.asmRRI_u(tag, xtarget.gpReg(regs[0], bs), xtarget.gpReg(regs[2], bs), inst.payload);
            },
            .shld_cl, .shrd_cl => {
                const bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                const tag: Mir.Inst.FixedTag = if (xop == .shld_cl) .{ ._ld, .sh } else .{ ._rd, .sh };
                try self.asmRRR(tag, xtarget.gpReg(regs[0], bs), xtarget.gpReg(regs[2], bs), .cl);
            },
            .shl_cl, .shr_cl, .sar_cl, .rol_cl, .ror_cl => {
                const bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                const tag: Mir.Inst.FixedTag = switch (xop) {
                    .shl_cl => .{ ._l, .sh },
                    .shr_cl => .{ ._r, .sh },
                    .sar_cl => .{ ._r, .sa },
                    .rol_cl => .{ ._l, .ro },
                    .ror_cl => .{ ._r, .ro },
                    else => unreachable,
                };
                try self.asmRR(tag, xtarget.gpReg(regs[0], bs), .cl);
            },
            .shl_imm, .shr_imm, .sar_imm, .rol_imm, .ror_imm => {
                const bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                const tag: Mir.Inst.FixedTag = switch (xop) {
                    .shl_imm => .{ ._l, .sh },
                    .shr_imm => .{ ._r, .sh },
                    .sar_imm => .{ ._r, .sa },
                    .rol_imm => .{ ._l, .ro },
                    .ror_imm => .{ ._r, .ro },
                    else => unreachable,
                };
                try self.asmRI_u(tag, xtarget.gpReg(regs[0], bs), inst.payload);
            },
            .neg => {
                const bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                try self.asmR(.{ ._, .neg }, xtarget.gpReg(regs[0], bs));
            },
            .bit_not => {
                const bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                try self.asmR(.{ ._, .not }, xtarget.gpReg(regs[0], bs));
            },
            .bool_not => {
                try self.asmRI_u(.{ ._, .xor }, xtarget.gpReg(regs[0], 1), 1);
            },
            .bswap => {
                const bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                if (bs == 1) {
                    // 8-bit bswap is an architectural no-op (dst is tied to src).
                } else if (bs == 2) {
                    try self.asmRI_u(.{ ._l, .ro }, xtarget.gpReg(regs[0], 2), 8);
                } else {
                    try self.asmR(.{ .b_, .swap }, xtarget.gpReg(regs[0], bs));
                }
            },
            .clz => {
                const bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                if (folded) |f| {
                    try self.asmRM(.{ ._, .lzcnt }, xtarget.gpReg(regs[0], bs), self.frameMem(f.disp, xtarget.memSize(bs)));
                } else {
                    try self.asmRR(.{ ._, .lzcnt }, xtarget.gpReg(regs[0], bs), xtarget.gpReg(regs[1], bs));
                }
            },
            .clz_bsr => {
                // Baseline x86_64 branchless CLZ:
                //   bsr dst, src           ; dst = highest set bit (0..W-1), ZF = (src == 0)
                //   mov r10d, 2*W-1        ; 63 (i32) or 127 (i64); does NOT modify ZF
                //   cmove dst, r10         ; if src == 0, dst = 63 / 127
                //   xor dst, W-1           ; 0..W-1 -> W-1..0, and (2*W-1)^(W-1) == W
                const bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                const dst_r = xtarget.gpReg(regs[0], bs);
                const src_r = xtarget.gpReg(regs[1], bs);
                const zero_sentinel: u32 = if (bs == 8) 127 else 63;
                const xor_mask: u32 = if (bs == 8) 63 else 31;
                try self.asmRR(.{ ._r, .bs }, dst_r, src_r);
                try self.asmRI_u(.{ ._, .mov }, .r10d, zero_sentinel);
                try self.asmCmovcc(.e, dst_r, if (bs == 8) .r10 else .r10d);
                try self.asmRI_u(.{ ._, .xor }, dst_r, xor_mask);
            },
            .ctz => {
                const bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                if (folded) |f| {
                    try self.asmRM(.{ ._, .tzcnt }, xtarget.gpReg(regs[0], bs), self.frameMem(f.disp, xtarget.memSize(bs)));
                } else {
                    try self.asmRR(.{ ._, .tzcnt }, xtarget.gpReg(regs[0], bs), xtarget.gpReg(regs[1], bs));
                }
            },
            .ctz_bsf => {
                // Baseline x86_64 branchless CTZ:
                //   bsf dst, src           ; dst = lowest set bit (0..W-1), ZF = (src == 0)
                //   mov r10d, W            ; 32 (i32) or 64 (i64); does NOT modify ZF
                //   cmove dst, r10         ; if src == 0, dst = W
                const bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                const dst_r = xtarget.gpReg(regs[0], bs);
                const src_r = xtarget.gpReg(regs[1], bs);
                const width_bits: u32 = if (bs == 8) 64 else 32;
                try self.asmRR(.{ ._f, .bs }, dst_r, src_r);
                try self.asmRI_u(.{ ._, .mov }, .r10d, width_bits);
                try self.asmCmovcc(.e, dst_r, if (bs == 8) .r10 else .r10d);
            },
            .popcnt => {
                const bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                if (folded) |f| {
                    try self.asmRM(.{ ._, .popcnt }, xtarget.gpReg(regs[0], bs), self.frameMem(f.disp, xtarget.memSize(bs)));
                } else {
                    try self.asmRR(.{ ._, .popcnt }, xtarget.gpReg(regs[0], bs), xtarget.gpReg(regs[1], bs));
                }
            },
            .zext => {
                const c = self.isel_res.cast_ops.items[inst.payload];
                if (folded) |f| {
                    const mem = self.frameMem(f.disp, xtarget.memSize(c.src_bytes));
                    if (c.src_bytes < 4) {
                        try self.asmRM(.{ ._, .movzx }, xtarget.gpReg(regs[0], 4), mem);
                    } else if (c.src_bytes == 4) {
                        try self.asmRM(.{ ._, .mov }, xtarget.gpReg(regs[0], 4), mem);
                    } else {
                        try self.asmRM(.{ ._, .mov }, xtarget.gpReg64(regs[0]), mem);
                    }
                } else if (c.src_bytes < 4) {
                    if (c.src_zero_ext_narrow) {
                        if (regs[0] != regs[1]) {
                            // 32-bit `mov r32, r32` zero-extends to 64 bits and is shorter than `movq`.
                            try self.asmRR(.{ ._, .mov }, xtarget.gpReg(regs[0], 4), xtarget.gpReg(regs[1], 4));
                        }
                    } else {
                        // movzx r32, r8/r16 automatically zero-extends to 64 bits too!
                        try self.asmRR(.{ ._, .movzx }, xtarget.gpReg(regs[0], 4), xtarget.gpReg(regs[1], c.src_bytes));
                    }
                } else if (c.src_bytes == 4) {
                    // When the producer is proven to have already written a 32-bit GP register
                    // (which architecturally zeros bits [63:32]) and `regalloc` coalesced
                    // `dst == src`, no `movl r32, r32` is needed. (4B `load_spill` also uses
                    // `movl r32, mem`, and `move_reg` copies all 64 bits via `movq`, so zero-
                    // extension is preserved across spills and register moves.)
                    if (!(c.src_zero_ext_32 and regs[0] == regs[1])) {
                        try self.asmRR(.{ ._, .mov }, xtarget.gpReg(regs[0], 4), xtarget.gpReg(regs[1], 4));
                    }
                } else {
                    if (regs[0] != regs[1]) {
                        try self.asmRR(.{ ._, .mov }, xtarget.gpReg64(regs[0]), xtarget.gpReg64(regs[1]));
                    }
                }
            },
            .sext => {
                const c = self.isel_res.cast_ops.items[inst.payload];
                if (folded) |f| {
                    const mem = self.frameMem(f.disp, xtarget.memSize(c.src_bytes));
                    if (c.src_bytes == 4 and c.dst_bytes == 8) {
                        try self.asmRM(.{ ._d, .movsx }, xtarget.gpReg64(regs[0]), mem);
                    } else {
                        const dst_w: u8 = if (c.dst_bytes == 8) 8 else 4;
                        try self.asmRM(.{ ._, .movsx }, xtarget.gpReg(regs[0], dst_w), mem);
                    }
                } else if (c.src_bytes == 4 and c.dst_bytes == 8) {
                    try self.asmRR(.{ ._d, .movsx }, xtarget.gpReg64(regs[0]), xtarget.gpReg(regs[1], 4));
                } else {
                    const dst_w: u8 = if (c.dst_bytes == 8) 8 else 4;
                    try self.asmRR(.{ ._, .movsx }, xtarget.gpReg(regs[0], dst_w), xtarget.gpReg(regs[1], c.src_bytes));
                }
            },
            .trunc => {
                const c = self.isel_res.cast_ops.items[inst.payload];
                if (folded) |f| {
                    try self.asmRM(.{ ._, .mov }, xtarget.gpReg(regs[0], c.dst_bytes), self.frameMem(f.disp, xtarget.memSize(c.dst_bytes)));
                } else if (c.dst_bytes == 4) {
                    if (!(c.src_zero_ext_32 and regs[0] == regs[1])) {
                        try self.asmRR(.{ ._, .mov }, xtarget.gpReg(regs[0], 4), xtarget.gpReg(regs[1], 4));
                    }
                } else if (regs[0] != regs[1]) {
                    try self.asmRR(.{ ._, .mov }, xtarget.gpReg64(regs[0]), xtarget.gpReg64(regs[1]));
                }
            },
            .trunc_i1 => {
                if (regs[0] != regs[1]) {
                    try self.asmRR(.{ ._, .mov }, xtarget.gpReg(regs[0], 4), xtarget.gpReg(regs[1], 4));
                }
                try self.asmRI_u(.{ ._, .@"and" }, xtarget.gpReg(regs[0], 4), 1);
            },
            .bitcast_gp_to_fp => {
                const c = self.isel_res.cast_ops.items[inst.payload];
                if (isHighFp(regs[0])) {
                    try self.emitRaw(evex.vmovGpToXmm(c.dst_bytes == 8, fpId(regs[0]), gpId(regs[1])));
                } else if (c.dst_bytes == 4) {
                    try self.asmRR(if (self.has_avx) .{ .v_d, .mov } else .{ ._d, .mov }, xtarget.fpReg(regs[0]), xtarget.gpReg(regs[1], 4));
                } else {
                    try self.asmRR(if (self.has_avx) .{ .v_q, .mov } else .{ ._q, .mov }, xtarget.fpReg(regs[0]), xtarget.gpReg64(regs[1]));
                }
            },
            .bitcast_fp_to_gp => {
                const c = self.isel_res.cast_ops.items[inst.payload];
                if (isHighFp(regs[1])) {
                    try self.emitRaw(evex.vmovXmmToGp(c.dst_bytes == 8, gpId(regs[0]), fpId(regs[1])));
                } else if (c.dst_bytes == 4) {
                    try self.asmRR(if (self.has_avx) .{ .v_d, .mov } else .{ ._d, .mov }, xtarget.gpReg(regs[0], 4), xtarget.fpReg(regs[1]));
                } else {
                    try self.asmRR(if (self.has_avx) .{ .v_q, .mov } else .{ ._q, .mov }, xtarget.gpReg64(regs[0]), xtarget.fpReg(regs[1]));
                }
            },
            .int_to_float_s => {
                const c = self.isel_res.cast_ops.items[inst.payload];
                if (c.src_bytes < 4) {
                    try self.asmRR(.{ ._, .movsx }, .r10d, xtarget.gpReg(regs[1], c.src_bytes));
                    try self.emitCvtsi2Fp(c.dst_bytes, regs[0], .r10d);
                } else {
                    try self.emitCvtsi2Fp(c.dst_bytes, regs[0], xtarget.gpReg(regs[1], c.src_bytes));
                }
            },
            .int_to_float_u => {
                const c = self.isel_res.cast_ops.items[inst.payload];
                if (self.has_avx512f and (c.src_bytes == 8 or c.src_bytes == 4)) {
                    // AVX-512F native 1-instruction unsigned GP -> FP (`vcvtusi2ss`/`vcvtusi2sd`),
                    // eliminating the 14-instruction branchy `u64 -> fp` sequence completely.
                    const dst_id = fpId(regs[0]);
                    if (self.has_avx512vl) {
                        try self.emitRaw(evex.vpxordZero(dst_id));
                    } else {
                        // Without AVX-512VL, EVEX.128 `vpxord` is #UD; FP regs are `< 16`, so VEX
                        // `vxorps`/`vxorpd` breaks the partial-register dependency under pure AVX-512F.
                        const dst_x = xtarget.fpReg(regs[0]);
                        const ztag: Mir.Inst.FixedTag = if (c.dst_bytes == 4) .{ .v_ps, .xor } else .{ .v_pd, .xor };
                        try self.asmRRR(ztag, dst_x, dst_x, dst_x);
                    }
                    try self.emitRaw(evex.vcvtusi2Fp(c.dst_bytes == 8, c.src_bytes == 8, dst_id, dst_id, gpId(regs[1])));
                } else if (c.src_bytes < 4) {
                    try self.asmRR(.{ ._, .movzx }, .r10d, xtarget.gpReg(regs[1], c.src_bytes));
                    try self.emitCvtsi2Fp(c.dst_bytes, regs[0], .r10);
                } else if (c.src_bytes == 4) {
                    // mov r10d, r32 zero-extends u32 -> i64 so signed cvtsi2s{s,d} is 100% exact!
                    try self.asmRR(.{ ._, .mov }, .r10d, xtarget.gpReg(regs[1], 4));
                    try self.emitCvtsi2Fp(c.dst_bytes, regs[0], .r10);
                } else {
                    // Unsigned u64 -> f32/f64 exact IEEE-754 conversion using r10 scratch:
                    const dst = xtarget.fpReg(regs[0]);
                    const src64 = xtarget.gpReg64(regs[1]);
                    try self.asmRR(.{ ._, .@"test" }, src64, src64);
                    const js_idx = try self.asmJccPlaceholder(.s);
                    try self.emitCvtsi2Fp(c.dst_bytes, regs[0], src64);
                    const done_jmp = try self.asmJmpPlaceholder();
                    // High bit set (>= 2^63):
                    const high_start: Mir.Inst.Index = @intCast(self.insts.len);
                    try self.asmRR(.{ ._, .mov }, .r10, src64);
                    try self.asmRI_u(.{ ._r, .sh }, .r10, 1);
                    // Round-to-odd preserving sticky LSB: if (src & 1) r10 |= 1
                    try self.asmRI_u(.{ ._, .@"test" }, src64.to8(), 1);
                    const no_lsb_jmp = try self.asmJccPlaceholder(.z);
                    try self.asmRI_s(.{ ._, .@"or" }, .r10, 1);
                    const cvt_start: Mir.Inst.Index = @intCast(self.insts.len);
                    try self.emitCvtsi2Fp(c.dst_bytes, regs[0], .r10);
                    if (self.has_avx) {
                        const add_tag: Mir.Inst.FixedTag = if (c.dst_bytes == 4) .{ .v_ss, .add } else .{ .v_sd, .add };
                        try self.asmRRR(add_tag, dst, dst, dst);
                    } else {
                        const add_tag: Mir.Inst.FixedTag = if (c.dst_bytes == 4) .{ ._ss, .add } else .{ ._sd, .add };
                        try self.asmRR(add_tag, dst, dst);
                    }
                    const done_start: Mir.Inst.Index = @intCast(self.insts.len);
                    self.cur_block_mir_start = done_start;
                    self.last_cmp.clear();
                    self.max_internal_jmp_target = @max(self.max_internal_jmp_target, done_start);
                    // Patch internal short jumps!
                    const datas = self.insts.items(.data);
                    datas[js_idx].inst.inst = high_start;
                    datas[no_lsb_jmp].inst.inst = cvt_start;
                    datas[done_jmp].inst.inst = done_start;
                }
            },
            .float_to_int_s, .float_to_int_u => {
                const c = self.isel_res.cast_ops.items[inst.payload];
                if (xop == .float_to_int_u and c.dst_bytes == 8 and self.has_avx512f) {
                    // AVX-512F native 1-instruction `vcvttss2usi`/`vcvttsd2usi r64, xmm0..31`.
                    try self.emitRaw(evex.vcvttFp2usi(c.src_bytes == 8, true, gpId(regs[0]), fpId(regs[1])));
                } else if (isHighFp(regs[1])) {
                    const dst_is_64 = c.dst_bytes == 8 or xop == .float_to_int_u;
                    try self.emitRaw(evex.vcvttFp2si(c.src_bytes == 8, dst_is_64, gpId(regs[0]), fpId(regs[1])));
                } else {
                    const src = xtarget.fpReg(regs[1]);
                    const tag: Mir.Inst.FixedTag = if (self.has_avx)
                        (if (c.src_bytes == 4) .{ .v_, .cvttss2si } else .{ .v_, .cvttsd2si })
                    else
                        (if (c.src_bytes == 4) .{ ._, .cvttss2si } else .{ ._, .cvttsd2si });
                    if (xop == .float_to_int_u and c.dst_bytes == 8) {
                        // Exact IEEE-754 `f32`/`f64` -> `u64` conversion using reserved scratches
                        // `r10` + `xmm15` (`xmm15` is automatically preserved on Win64 whenever FP vregs exist):
                        const dst64 = xtarget.gpReg64(regs[0]);
                        if (c.src_bytes == 4) {
                            try self.asmRI_u(.{ ._, .mov }, .r10d, 0x5f00_0000); // 2^63 as f32
                            try self.asmRR(if (self.has_avx) .{ .v_d, .mov } else .{ ._d, .mov }, .xmm15, .r10d);
                            try self.asmRR(if (self.has_avx) .{ .v_ss, .ucomi } else .{ ._ss, .ucomi }, src, .xmm15);
                        } else {
                            try self.emitMovImmGp(xtarget.gp.r10, 0x43e0_0000_0000_0000, 8); // 2^63 as f64
                            try self.asmRR(if (self.has_avx) .{ .v_q, .mov } else .{ ._q, .mov }, .xmm15, .r10);
                            try self.asmRR(if (self.has_avx) .{ .v_sd, .ucomi } else .{ ._sd, .ucomi }, src, .xmm15);
                        }
                        const jae_high = try self.asmJccPlaceholder(.ae);
                        try self.asmRR(tag, dst64, src);
                        const jmp_done = try self.asmJmpPlaceholder();
                        const high_start: Mir.Inst.Index = @intCast(self.insts.len);
                        if (self.has_avx) {
                            const sub_tag: Mir.Inst.FixedTag = if (c.src_bytes == 4) .{ .v_ss, .sub } else .{ .v_sd, .sub };
                            try self.asmRRR(sub_tag, .xmm15, src, .xmm15);
                            try self.asmRR(tag, dst64, .xmm15);
                        } else {
                            const sub_tag: Mir.Inst.FixedTag = if (c.src_bytes == 4) .{ ._ss, .sub } else .{ ._sd, .sub };
                            try self.asmRR(sub_tag, .xmm15, src);
                            try self.asmRR(tag, dst64, .xmm15);
                            try self.asmR(.{ ._, .neg }, dst64);
                        }
                        try self.emitMovImmGp(xtarget.gp.r10, @as(u64, 1) << 63, 8);
                        try self.asmRR(.{ ._, .xor }, dst64, .r10);
                        const done_start: Mir.Inst.Index = @intCast(self.insts.len);
                        self.cur_block_mir_start = done_start;
                        self.last_cmp.clear();
                        self.max_internal_jmp_target = @max(self.max_internal_jmp_target, done_start);
                        const datas = self.insts.items(.data);
                        datas[jae_high].inst.inst = high_start;
                        datas[jmp_done].inst.inst = done_start;
                    } else {
                        const dst_w: u8 = if (c.dst_bytes == 8 or xop == .float_to_int_u) 8 else 4;
                        try self.asmRR(tag, xtarget.gpReg(regs[0], dst_w), src);
                    }
                }
            },
            .float_cast => {
                const c = self.isel_res.cast_ops.items[inst.payload];
                if (isHighFp(regs[0]) or isHighFp(regs[1])) {
                    const src_id = fpId(regs[1]);
                    try self.emitRaw(evex.vcvtFpToFpRR(c.src_bytes == 8, fpId(regs[0]), src_id, src_id));
                } else {
                    const dst = xtarget.fpReg(regs[0]);
                    const src = xtarget.fpReg(regs[1]);
                    if (self.has_avx) {
                        if (c.src_bytes == 4 and c.dst_bytes == 8) {
                            try self.asmRRR(.{ .v_sd, .cvtss2 }, dst, src, src);
                        } else {
                            try self.asmRRR(.{ .v_ss, .cvtsd2 }, dst, src, src);
                        }
                    } else {
                        if (c.src_bytes == 4 and c.dst_bytes == 8) {
                            try self.asmRR(.{ ._sd, .cvtss2 }, dst, src);
                        } else {
                            try self.asmRR(.{ ._ss, .cvtsd2 }, dst, src);
                        }
                    }
                }
            },
            .f16_to_f32 => {
                // Hardware F16C: zero-extend low 16 bits into `r10d` so upper 3 f16 lanes are
                // clean `+0.0h` (never sNaN), transfer to XMM, and convert via `vcvtph2ps`.
                try self.asmRR(.{ ._, .movzx }, .r10d, xtarget.gpReg(regs[1], 2));
                if (isHighFp(regs[0])) {
                    const dst_id = fpId(regs[0]);
                    try self.emitRaw(evex.vmovGpToXmm(false, dst_id, 10));
                    try self.emitRaw(evex.vcvtph2psRR(.v128, dst_id, dst_id));
                } else {
                    const dst = xtarget.fpReg(regs[0]);
                    try self.asmRR(.{ .v_d, .mov }, dst, .r10d);
                    try self.asmRR(.{ .v_ps, .cvtph2 }, dst, dst);
                }
            },
            .f32_to_f16 => {
                // Hardware F16C: `vcvtps2ph xmm15, src, 0` (round-to-nearest-even) followed by
                // `vpextrw dst32, xmm15, 0` which extracts lane 0 and zero-extends to 64 bits.
                const dst32 = xtarget.gpReg(regs[0], 4);
                if (isHighFp(regs[1])) {
                    try self.emitRaw(evex.vcvtps2phRR(.v128, 15, fpId(regs[1]), 0));
                    try self.asmRRI_u(.{ .vp_w, .extr }, dst32, .xmm15, 0);
                } else {
                    const src = xtarget.fpReg(regs[1]);
                    try self.asmRRI_u(.{ .v_, .cvtps2ph }, .xmm15, src, 0);
                    try self.asmRRI_u(.{ .vp_w, .extr }, dst32, .xmm15, 0);
                }
            },
            .fadd, .fsub, .fmul, .fdiv => {
                const bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                const ev_op: evex.ScalarFpOp = switch (xop) {
                    .fadd => .add,
                    .fsub => .sub,
                    .fmul => .mul,
                    .fdiv => .div,
                    else => unreachable,
                };
                const t: Mir.Inst.Tag = switch (xop) {
                    .fadd => .add,
                    .fsub => .sub,
                    .fmul => .mul,
                    .fdiv => .div,
                    else => unreachable,
                };
                if (folded) |f| {
                    const other_pr = if (f.op_idx == 2) regs[1] else regs[2];
                    if (isHighFp(regs[0]) or isHighFp(other_pr)) {
                        try self.emitRaw(evex.vscalarFpRM(ev_op, bs == 8, fpId(regs[0]), fpId(other_pr), self.frameEvexMem(f.disp)));
                    } else if (self.has_avx) {
                        const mem = self.frameMem(f.disp, xtarget.memSize(bs));
                        const fix: Mir.Inst.Fixes = if (bs == 4) .v_ss else .v_sd;
                        try self.asmRRM(.{ fix, t }, xtarget.fpReg(regs[0]), xtarget.fpReg(other_pr), mem);
                    } else {
                        assert(f.op_idx == 2);
                        const mem = self.frameMem(f.disp, xtarget.memSize(bs));
                        const fix: Mir.Inst.Fixes = if (bs == 4) ._ss else ._sd;
                        try self.asmRM(.{ fix, t }, xtarget.fpReg(regs[0]), mem);
                    }
                } else if (isHighFp(regs[0]) or isHighFp(regs[1]) or isHighFp(regs[2])) {
                    try self.emitRaw(evex.vscalarFpRR(ev_op, bs == 8, fpId(regs[0]), fpId(regs[1]), fpId(regs[2])));
                } else if (self.has_avx) {
                    const fix: Mir.Inst.Fixes = if (bs == 4) .v_ss else .v_sd;
                    try self.asmRRR(.{ fix, t }, xtarget.fpReg(regs[0]), xtarget.fpReg(regs[1]), xtarget.fpReg(regs[2]));
                } else {
                    const fix: Mir.Inst.Fixes = if (bs == 4) ._ss else ._sd;
                    try self.asmRR(.{ fix, t }, xtarget.fpReg(regs[0]), xtarget.fpReg(regs[2]));
                }
            },
            .fp_min, .fp_max => {
                const bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                const ev_op: evex.ScalarFpOp = if (xop == .fp_min) .min else .max;
                const t: Mir.Inst.Tag = if (xop == .fp_min) .min else .max;
                if (folded) |f| {
                    assert(f.op_idx == 2);
                    if (isHighFp(regs[0]) or isHighFp(regs[1])) {
                        try self.emitRaw(evex.vscalarFpRM(ev_op, bs == 8, fpId(regs[0]), fpId(regs[1]), self.frameEvexMem(f.disp)));
                    } else if (self.has_avx) {
                        const mem = self.frameMem(f.disp, xtarget.memSize(bs));
                        const fix: Mir.Inst.Fixes = if (bs == 4) .v_ss else .v_sd;
                        try self.asmRRM(.{ fix, t }, xtarget.fpReg(regs[0]), xtarget.fpReg(regs[1]), mem);
                    } else {
                        const mem = self.frameMem(f.disp, xtarget.memSize(bs));
                        const fix: Mir.Inst.Fixes = if (bs == 4) ._ss else ._sd;
                        try self.asmRM(.{ fix, t }, xtarget.fpReg(regs[0]), mem);
                    }
                } else if (isHighFp(regs[0]) or isHighFp(regs[1]) or isHighFp(regs[2])) {
                    try self.emitRaw(evex.vscalarFpRR(ev_op, bs == 8, fpId(regs[0]), fpId(regs[1]), fpId(regs[2])));
                } else if (self.has_avx) {
                    const fix: Mir.Inst.Fixes = if (bs == 4) .v_ss else .v_sd;
                    try self.asmRRR(.{ fix, t }, xtarget.fpReg(regs[0]), xtarget.fpReg(regs[1]), xtarget.fpReg(regs[2]));
                } else {
                    const fix: Mir.Inst.Fixes = if (bs == 4) ._ss else ._sd;
                    try self.asmRR(.{ fix, t }, xtarget.fpReg(regs[0]), xtarget.fpReg(regs[2]));
                }
            },
            .fmin_num, .fmax_num => {
                // IEEE-754-2019 minimumNumber / maximumNumber on scalar f32/f64.
                const bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                assert(regs[0] != regs[1] and regs[0] != regs[2]);
                const use_evex = isHighFp(regs[0]) or isHighFp(regs[1]) or isHighFp(regs[2]);
                if (use_evex) {
                    const is_f64 = bs == 8;
                    const d_id = fpId(regs[0]);
                    const a_id = fpId(regs[1]);
                    const b_id = fpId(regs[2]);
                    try self.emitRaw(evex.vscalarFpRR(if (xop == .fmin_num) .min else .max, is_f64, d_id, a_id, b_id));
                    try self.emitRaw(evex.vucomisRR(is_f64, a_id, b_id));
                    const jne_done = try self.asmJccPlaceholder(.ne);
                    const jp_nan = try self.asmJccPlaceholder(.p);
                    // Use base AVX-512F+VL `vpord`/`vpandd` (identical bitwise result to `vorps`/`vandps`, no DQ needed).
                    try self.emitRaw(evex.vpackedBinRR(if (xop == .fmin_num) .or_d else .and_d, .v128, d_id, a_id, b_id));
                    const jmp_done = try self.asmJmpPlaceholder();
                    const nan_idx: Mir.Inst.Index = @intCast(self.insts.len);
                    try self.emitRaw(evex.vucomisRR(is_f64, b_id, b_id));
                    const jnp_done = try self.asmJccPlaceholder(.np);
                    try self.emitRaw(evex.vmovapRR(is_f64, .v128, d_id, a_id));
                    const done_idx: Mir.Inst.Index = @intCast(self.insts.len);
                    self.insts.items(.data)[jne_done].inst.inst = done_idx;
                    self.insts.items(.data)[jp_nan].inst.inst = nan_idx;
                    self.insts.items(.data)[jmp_done].inst.inst = done_idx;
                    self.insts.items(.data)[jnp_done].inst.inst = done_idx;
                    self.cur_block_mir_start = done_idx;
                    self.last_cmp.clear();
                    self.max_internal_jmp_target = @max(self.max_internal_jmp_target, done_idx);
                } else {
                    const dst = xtarget.fpReg(regs[0]);
                    const a = xtarget.fpReg(regs[1]);
                    const b = xtarget.fpReg(regs[2]);
                    const mm_tag: Mir.Inst.Tag = if (xop == .fmin_num) .min else .max;
                    const bit_tag: Mir.Inst.Tag = if (xop == .fmin_num) .@"or" else .@"and";
                    const scalar_fix: Mir.Inst.Fixes = if (bs == 4)
                        (if (self.has_avx) .v_ss else ._ss)
                    else
                        (if (self.has_avx) .v_sd else ._sd);
                    const packed_fix: Mir.Inst.Fixes = if (bs == 4)
                        (if (self.has_avx) .v_ps else ._ps)
                    else
                        (if (self.has_avx) .v_pd else ._pd);

                    if (self.has_avx) {
                        try self.asmRRR(.{ scalar_fix, mm_tag }, dst, a, b);
                    } else {
                        try self.asmRR(.{ packed_fix, .mova }, dst, a);
                        try self.asmRR(.{ scalar_fix, mm_tag }, dst, b);
                    }
                    try self.asmRR(.{ scalar_fix, .ucomi }, a, b);
                    const jne_done = try self.asmJccPlaceholder(.ne);
                    const jp_nan = try self.asmJccPlaceholder(.p);

                    if (self.has_avx) {
                        try self.asmRRR(.{ packed_fix, bit_tag }, dst, a, b);
                    } else {
                        try self.asmRR(.{ packed_fix, bit_tag }, dst, a);
                    }
                    const jmp_done = try self.asmJmpPlaceholder();

                    const nan_idx: Mir.Inst.Index = @intCast(self.insts.len);
                    try self.asmRR(.{ scalar_fix, .ucomi }, b, b);
                    const jnp_done = try self.asmJccPlaceholder(.np);
                    try self.asmRR(.{ packed_fix, .mova }, dst, a);

                    const done_idx: Mir.Inst.Index = @intCast(self.insts.len);
                    self.insts.items(.data)[jne_done].inst.inst = done_idx;
                    self.insts.items(.data)[jp_nan].inst.inst = nan_idx;
                    self.insts.items(.data)[jmp_done].inst.inst = done_idx;
                    self.insts.items(.data)[jnp_done].inst.inst = done_idx;
                    self.cur_block_mir_start = done_idx;
                    self.last_cmp.clear();
                    self.max_internal_jmp_target = @max(self.max_internal_jmp_target, done_idx);
                }
            },
            .fma => {
                const bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                const fix: Mir.Inst.Fixes = if (bs == 4) .v_ss else .v_sd;
                const tied_is_addend = (inst.payload & 1) != 0;
                if (folded) |f| {
                    const order: evex.FmaOrder = if (tied_is_addend) .m231 else if (f.op_idx == 3) .m213 else .m132;
                    const reg_pr = if (tied_is_addend)
                        (if (f.op_idx == 3) regs[2] else regs[3])
                    else if (f.op_idx == 3)
                        regs[2]
                    else blk_f: {
                        assert(f.op_idx == 2);
                        break :blk_f regs[3];
                    };
                    if (isHighFp(regs[0]) or isHighFp(reg_pr)) {
                        try self.emitRaw(evex.vfmaddRM(order, true, bs == 8, .v128, fpId(regs[0]), fpId(reg_pr), self.frameEvexMem(f.disp)));
                    } else {
                        const dst = xtarget.fpReg(regs[0]);
                        const mem = self.frameMem(f.disp, xtarget.memSize(bs));
                        const tag: Mir.Inst.Tag = switch (order) {
                            .m132 => .fmadd132,
                            .m213 => .fmadd213,
                            .m231 => .fmadd231,
                        };
                        try self.asmRRM(.{ fix, tag }, dst, xtarget.fpReg(reg_pr), mem);
                    }
                } else if (isHighFp(regs[0]) or isHighFp(regs[2]) or isHighFp(regs[3])) {
                    const order: evex.FmaOrder = if (tied_is_addend) .m231 else .m213;
                    try self.emitRaw(evex.vfmaddRR(order, true, bs == 8, .v128, fpId(regs[0]), fpId(regs[2]), fpId(regs[3])));
                } else {
                    const dst = xtarget.fpReg(regs[0]);
                    const tag: Mir.Inst.Tag = if (tied_is_addend) .fmadd231 else .fmadd213;
                    try self.asmRRR(.{ fix, tag }, dst, xtarget.fpReg(regs[2]), xtarget.fpReg(regs[3]));
                }
            },
            .fma_mem, .fma_sib => {
                const fm = self.isel_res.fma_mem_ops.items[inst.payload];
                const bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                const msz = xtarget.memSize(bs);
                const mem: bits.Memory = if (xop == .fma_sib)
                    if (fm.mem.slot != .none) self.stackSibMem(
                        fm.mem.slot,
                        xtarget.gpReg64(regs[3]),
                        bits.Memory.Scale.fromFactor(@intCast(fm.mem.scale)),
                        fm.mem.disp,
                        msz,
                    ) else sibMem(
                        xtarget.gpReg64(regs[3]),
                        xtarget.gpReg64(regs[4]),
                        bits.Memory.Scale.fromFactor(@intCast(fm.mem.scale)),
                        fm.mem.disp,
                        msz,
                    )
                else if (fm.mem.slot != .none)
                    self.frameMem(self.slotDisp(fm.mem.slot, fm.mem.disp), msz)
                else
                    regMem(xtarget.gpReg64(regs[3]), fm.mem.disp, msz);
                if (bs == 64 or isHighFp(regs[0]) or isHighFp(regs[2])) {
                    const order: evex.FmaOrder = switch (fm.form) {
                        .madd132 => .m132,
                        .madd213 => .m213,
                        .madd231 => .m231,
                    };
                    const is_scalar = bs <= 8;
                    const is_f64 = if (is_scalar) bs == 8 else fm.elem == .f64;
                    try self.emitRaw(evex.vfmaddRM(order, is_scalar, is_f64, evex.VecLen.fromBytes(bs), fpId(regs[0]), fpId(regs[2]), memToEvexAddr(mem)));
                } else {
                    const fix: Mir.Inst.Fixes = switch (bs) {
                        4 => .v_ss,
                        8 => .v_sd,
                        16, 32 => if (fm.elem == .f32) .v_ps else .v_pd,
                        else => unreachable,
                    };
                    const tag: Mir.Inst.Tag = switch (fm.form) {
                        .madd132 => .fmadd132,
                        .madd213 => .fmadd213,
                        .madd231 => .fmadd231,
                    };
                    try self.asmRRM(.{ fix, tag }, xtarget.fpRegWidth(regs[0], bs), xtarget.fpRegWidth(regs[2], bs), mem);
                }
            },
            .fneg => {
                // Pure SIMD-domain sign-bit flip mask (`pcmpeqd xmm15; psll{d 31 / q 63} xmm15`):
                // eliminates the 10-byte `movabs r10` and GP->XMM domain-crossing stall.
                const bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                if (isHighFp(regs[0]) or isHighFp(regs[1])) {
                    try self.emitRaw(evex.vpternlogRR(false, .v128, 15, 15, 15, 0xFF));
                    try self.emitRaw(evex.vshiftImm(.shl, if (bs == 4) .e32 else .e64, .v128, 15, 15, if (bs == 4) 31 else 63));
                    try self.emitRaw(evex.vpackedBinRR(.xor_d, .v128, fpId(regs[0]), fpId(regs[1]), 15));
                } else {
                    const dst = xtarget.fpReg(regs[0]);
                    const src = xtarget.fpReg(regs[1]);
                    if (bs == 4) {
                        if (self.has_avx) {
                            try self.asmRRR(.{ .vp_d, .cmpeq }, .xmm15, .xmm15, .xmm15);
                            try self.asmRRI_u(.{ .vp_d, .sll }, .xmm15, .xmm15, 31);
                            try self.asmRRR(.{ .v_ps, .xor }, dst, src, .xmm15);
                        } else {
                            try self.asmRR(.{ .p_d, .cmpeq }, .xmm15, .xmm15);
                            try self.asmRI_u(.{ .p_d, .sll }, .xmm15, 31);
                            try self.asmRR(.{ ._ps, .xor }, dst, .xmm15);
                        }
                    } else {
                        if (self.has_avx) {
                            try self.asmRRR(.{ .vp_d, .cmpeq }, .xmm15, .xmm15, .xmm15);
                            try self.asmRRI_u(.{ .vp_q, .sll }, .xmm15, .xmm15, 63);
                            try self.asmRRR(.{ .v_pd, .xor }, dst, src, .xmm15);
                        } else {
                            try self.asmRR(.{ .p_d, .cmpeq }, .xmm15, .xmm15);
                            try self.asmRI_u(.{ .p_q, .sll }, .xmm15, 63);
                            try self.asmRR(.{ ._pd, .xor }, dst, .xmm15);
                        }
                    }
                }
            },
            .fabs => {
                // Pure SIMD-domain sign-bit clear mask (`pcmpeqd xmm15; psrl{d 1 / q 1} xmm15`):
                // eliminates the 10-byte `movabs r10` and GP->XMM domain-crossing stall.
                const bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                if (isHighFp(regs[0]) or isHighFp(regs[1])) {
                    try self.emitRaw(evex.vpternlogRR(false, .v128, 15, 15, 15, 0xFF));
                    try self.emitRaw(evex.vshiftImm(.shr_u, if (bs == 4) .e32 else .e64, .v128, 15, 15, 1));
                    try self.emitRaw(evex.vpackedBinRR(.and_d, .v128, fpId(regs[0]), fpId(regs[1]), 15));
                } else {
                    const dst = xtarget.fpReg(regs[0]);
                    const src = xtarget.fpReg(regs[1]);
                    if (bs == 4) {
                        if (self.has_avx) {
                            try self.asmRRR(.{ .vp_d, .cmpeq }, .xmm15, .xmm15, .xmm15);
                            try self.asmRRI_u(.{ .vp_d, .srl }, .xmm15, .xmm15, 1);
                            try self.asmRRR(.{ .v_ps, .@"and" }, dst, src, .xmm15);
                        } else {
                            try self.asmRR(.{ .p_d, .cmpeq }, .xmm15, .xmm15);
                            try self.asmRI_u(.{ .p_d, .srl }, .xmm15, 1);
                            try self.asmRR(.{ ._ps, .@"and" }, dst, .xmm15);
                        }
                    } else {
                        if (self.has_avx) {
                            try self.asmRRR(.{ .vp_d, .cmpeq }, .xmm15, .xmm15, .xmm15);
                            try self.asmRRI_u(.{ .vp_q, .srl }, .xmm15, .xmm15, 1);
                            try self.asmRRR(.{ .v_pd, .@"and" }, dst, src, .xmm15);
                        } else {
                            try self.asmRR(.{ .p_d, .cmpeq }, .xmm15, .xmm15);
                            try self.asmRI_u(.{ .p_q, .srl }, .xmm15, 1);
                            try self.asmRR(.{ ._pd, .@"and" }, dst, .xmm15);
                        }
                    }
                }
            },
            .fsqrt => {
                const bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                if (folded) |f| {
                    if (isHighFp(regs[0])) {
                        const d_id = fpId(regs[0]);
                        try self.emitRaw(evex.vsqrtsRM(bs == 8, d_id, d_id, self.frameEvexMem(f.disp)));
                    } else {
                        const dst = xtarget.fpReg(regs[0]);
                        const mem = self.frameMem(f.disp, xtarget.memSize(bs));
                        if (self.has_avx) {
                            const tag: Mir.Inst.FixedTag = if (bs == 4) .{ .v_ss, .sqrt } else .{ .v_sd, .sqrt };
                            try self.asmRRM(tag, dst, dst, mem);
                        } else {
                            const tag: Mir.Inst.FixedTag = if (bs == 4) .{ ._ss, .sqrt } else .{ ._sd, .sqrt };
                            try self.asmRM(tag, dst, mem);
                        }
                    }
                } else if (isHighFp(regs[0]) or isHighFp(regs[1])) {
                    const s_id = fpId(regs[1]);
                    try self.emitRaw(evex.vsqrtsRR(bs == 8, fpId(regs[0]), s_id, s_id));
                } else {
                    const dst = xtarget.fpReg(regs[0]);
                    const src = xtarget.fpReg(regs[1]);
                    if (self.has_avx) {
                        const tag: Mir.Inst.FixedTag = if (bs == 4) .{ .v_ss, .sqrt } else .{ .v_sd, .sqrt };
                        try self.asmRRR(tag, dst, src, src);
                    } else {
                        const tag: Mir.Inst.FixedTag = if (bs == 4) .{ ._ss, .sqrt } else .{ ._sd, .sqrt };
                        try self.asmRR(tag, dst, src);
                    }
                }
            },
            .fround => {
                const bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                const imm: u8 = @truncate(inst.payload);
                if (folded) |f| {
                    if (isHighFp(regs[0])) {
                        const d_id = fpId(regs[0]);
                        try self.emitRaw(evex.vrndscalesRM(bs == 8, d_id, d_id, self.frameEvexMem(f.disp), imm));
                    } else {
                        const dst = xtarget.fpReg(regs[0]);
                        const mem = self.frameMem(f.disp, xtarget.memSize(bs));
                        if (self.has_avx) {
                            const tag: Mir.Inst.FixedTag = if (bs == 4) .{ .v_ss, .round } else .{ .v_sd, .round };
                            try self.asmRRMI_u(tag, dst, dst, mem, imm);
                        } else {
                            const tag: Mir.Inst.FixedTag = if (bs == 4) .{ ._ss, .round } else .{ ._sd, .round };
                            try self.asmRMI_u(tag, dst, mem, imm);
                        }
                    }
                } else if (isHighFp(regs[0]) or isHighFp(regs[1])) {
                    const s_id = fpId(regs[1]);
                    try self.emitRaw(evex.vrndscalesRR(bs == 8, fpId(regs[0]), s_id, s_id, imm));
                } else {
                    const dst = xtarget.fpReg(regs[0]);
                    const src = xtarget.fpReg(regs[1]);
                    if (self.has_avx) {
                        const tag: Mir.Inst.FixedTag = if (bs == 4) .{ .v_ss, .round } else .{ .v_sd, .round };
                        try self.asmRRRI_u(tag, dst, src, src, imm);
                    } else {
                        const tag: Mir.Inst.FixedTag = if (bs == 4) .{ ._ss, .round } else .{ ._sd, .round };
                        try self.asmRRI_u(tag, dst, src, imm);
                    }
                }
            },
            .vzero => {
                const bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                if (bs == 64 or isHighFp(regs[0])) {
                    if (self.has_avx512vl) {
                        try self.emitRaw(evex.vpxordZero(fpId(regs[0])));
                    } else {
                        // Pure AVX-512F 512-bit zeroing idiom when AVX-512VL is absent.
                        try self.emitRaw(evex.vpxordZero512(fpId(regs[0])));
                    }
                } else {
                    const dst_x = xtarget.fpReg(regs[0]);
                    if (bs == 32 or self.has_avx) {
                        // `vpxor xmm, xmm, xmm` zeroes the entire 256-bit `ymm` register!
                        try self.asmRRR(.{ .vp_, .xor }, dst_x, dst_x, dst_x);
                    } else {
                        try self.asmRR(.{ .p_, .xor }, dst_x, dst_x);
                    }
                }
            },
            .vconst_shuf => {
                const bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                const kind: isel.ShufMaskKind = @fromBackingInt(@as(u8, @truncate(inst.payload)));
                try self.emitShufMask(regs[0], bs, kind);
            },
            .vsplat => {
                const bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                const elem: ir.VecElem = @fromBackingInt(@as(u8, @truncate(inst.payload)));
                if (folded) |f| {
                    const mem = self.frameMem(f.disp, xtarget.memSize(@intCast(elem.byteSize())));
                    try self.emitVsplatMem(regs[0], bs, elem, mem);
                } else if (elem != .f32 and elem != .f64 and self.has_avx512f and (bs == 64 or self.has_avx512vl) and ((elem != .i8 and elem != .i16) or self.has_avx512bw)) {
                    // AVX-512 direct 1-instruction GP -> vector broadcast (`vpbroadcast{b,w,d,q} dst, gp`).
                    try self.emitRaw(evex.vpbroadcastGp(elemToEvex(elem), evex.VecLen.fromBytes(bs), fpId(regs[0]), gpId(regs[1])));
                } else if ((elem == .f32 or elem == .f64) and (bs == 64 or isHighFp(regs[0]) or isHighFp(regs[1]))) {
                    try self.emitRaw(evex.vbroadcastReg(true, elemToEvex(elem), evex.VecLen.fromBytes(bs), fpId(regs[0]), fpId(regs[1])));
                } else {
                    const dst_x = xtarget.fpReg(regs[0]);
                    if (bs == 32) {
                        const dst_y = xtarget.fpReg256(regs[0]);
                        switch (elem) {
                            .i8 => {
                                try self.asmRR(.{ .v_d, .mov }, dst_x, xtarget.gpReg(regs[1], 4));
                                try self.asmRR(.{ .vp_b, .broadcast }, dst_y, dst_x);
                            },
                            .i16 => {
                                try self.asmRR(.{ .v_d, .mov }, dst_x, xtarget.gpReg(regs[1], 4));
                                try self.asmRR(.{ .vp_w, .broadcast }, dst_y, dst_x);
                            },
                            .i32 => {
                                try self.asmRR(.{ .v_d, .mov }, dst_x, xtarget.gpReg(regs[1], 4));
                                try self.asmRR(.{ .vp_d, .broadcast }, dst_y, dst_x);
                            },
                            .i64 => {
                                try self.asmRR(.{ .v_q, .mov }, dst_x, xtarget.gpReg64(regs[1]));
                                try self.asmRR(.{ .vp_q, .broadcast }, dst_y, dst_x);
                            },
                            .f32 => {
                                try self.asmRR(.{ .v_ss, .broadcast }, dst_y, xtarget.fpReg(regs[1]));
                            },
                            .f64 => {
                                try self.asmRR(.{ .v_sd, .broadcast }, dst_y, xtarget.fpReg(regs[1]));
                            },
                        }
                    } else if (self.has_avx2) {
                        // AVX2 128-bit broadcasts: 2 insns for `i8`/`i16`/`i32`/`i64` (down from 3-4
                        // unpack+shuf insns) and 1 insn for `f32`/`f64`.
                        switch (elem) {
                            .i8 => {
                                try self.asmRR(.{ .v_d, .mov }, dst_x, xtarget.gpReg(regs[1], 4));
                                try self.asmRR(.{ .vp_b, .broadcast }, dst_x, dst_x);
                            },
                            .i16 => {
                                try self.asmRR(.{ .v_d, .mov }, dst_x, xtarget.gpReg(regs[1], 4));
                                try self.asmRR(.{ .vp_w, .broadcast }, dst_x, dst_x);
                            },
                            .i32 => {
                                try self.asmRR(.{ .v_d, .mov }, dst_x, xtarget.gpReg(regs[1], 4));
                                try self.asmRR(.{ .vp_d, .broadcast }, dst_x, dst_x);
                            },
                            .i64 => {
                                try self.asmRR(.{ .v_q, .mov }, dst_x, xtarget.gpReg64(regs[1]));
                                try self.asmRR(.{ .vp_q, .broadcast }, dst_x, dst_x);
                            },
                            .f32 => {
                                try self.asmRR(.{ .v_ss, .broadcast }, dst_x, xtarget.fpReg(regs[1]));
                            },
                            .f64 => {
                                try self.asmRR(.{ .v_, .movddup }, dst_x, xtarget.fpReg(regs[1]));
                            },
                        }
                    } else if (self.has_avx) {
                        switch (elem) {
                            .i8 => {
                                try self.asmRR(.{ .v_d, .mov }, dst_x, xtarget.gpReg(regs[1], 4));
                                try self.asmRRR(.{ .vp_, .unpcklbw }, dst_x, dst_x, dst_x);
                                try self.asmRRR(.{ .vp_, .unpcklwd }, dst_x, dst_x, dst_x);
                                try self.asmRRI_u(.{ .vp_d, .shuf }, dst_x, dst_x, 0);
                            },
                            .i16 => {
                                try self.asmRR(.{ .v_d, .mov }, dst_x, xtarget.gpReg(regs[1], 4));
                                try self.asmRRR(.{ .vp_, .unpcklwd }, dst_x, dst_x, dst_x);
                                try self.asmRRI_u(.{ .vp_d, .shuf }, dst_x, dst_x, 0);
                            },
                            .i32 => {
                                try self.asmRR(.{ .v_d, .mov }, dst_x, xtarget.gpReg(regs[1], 4));
                                try self.asmRRI_u(.{ .vp_d, .shuf }, dst_x, dst_x, 0);
                            },
                            .i64 => {
                                try self.asmRR(.{ .v_q, .mov }, dst_x, xtarget.gpReg64(regs[1]));
                                try self.asmRRR(.{ .vp_, .unpcklqdq }, dst_x, dst_x, dst_x);
                            },
                            .f32 => {
                                try self.asmRRI_u(.{ .vp_d, .shuf }, dst_x, xtarget.fpReg(regs[1]), 0);
                            },
                            .f64 => {
                                try self.asmRR(.{ .v_, .movddup }, dst_x, xtarget.fpReg(regs[1]));
                            },
                        }
                    } else {
                        switch (elem) {
                            .i8 => {
                                try self.asmRR(.{ ._d, .mov }, dst_x, xtarget.gpReg(regs[1], 4));
                                try self.asmRR(.{ .p_, .unpcklbw }, dst_x, dst_x);
                                try self.asmRR(.{ .p_, .unpcklwd }, dst_x, dst_x);
                                try self.asmRRI_u(.{ .p_d, .shuf }, dst_x, dst_x, 0);
                            },
                            .i16 => {
                                try self.asmRR(.{ ._d, .mov }, dst_x, xtarget.gpReg(regs[1], 4));
                                try self.asmRR(.{ .p_, .unpcklwd }, dst_x, dst_x);
                                try self.asmRRI_u(.{ .p_d, .shuf }, dst_x, dst_x, 0);
                            },
                            .i32 => {
                                try self.asmRR(.{ ._d, .mov }, dst_x, xtarget.gpReg(regs[1], 4));
                                try self.asmRRI_u(.{ .p_d, .shuf }, dst_x, dst_x, 0);
                            },
                            .i64 => {
                                try self.asmRR(.{ ._q, .mov }, dst_x, xtarget.gpReg64(regs[1]));
                                try self.asmRR(.{ .p_, .unpcklqdq }, dst_x, dst_x);
                            },
                            .f32 => {
                                try self.asmRRI_u(.{ .p_d, .shuf }, dst_x, xtarget.fpReg(regs[1]), 0);
                            },
                            .f64 => {
                                const src_x = xtarget.fpReg(regs[1]);
                                if (dst_x != src_x) {
                                    try self.asmRR(.{ ._dqa, .mov }, dst_x, src_x);
                                }
                                try self.asmRR(.{ .p_, .unpcklqdq }, dst_x, dst_x);
                            },
                        }
                    }
                }
            },
            .vsplat_mem, .vsplat_sib => {
                const vs = self.isel_res.vsplat_mem_ops.items[inst.payload];
                const bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                const msz = xtarget.memSize(vs.mem.byte_size);
                const mem: bits.Memory = if (xop == .vsplat_sib)
                    if (vs.mem.slot != .none) self.stackSibMem(
                        vs.mem.slot,
                        xtarget.gpReg64(regs[1]),
                        bits.Memory.Scale.fromFactor(@intCast(vs.mem.scale)),
                        vs.mem.disp,
                        msz,
                    ) else sibMem(
                        xtarget.gpReg64(regs[1]),
                        xtarget.gpReg64(regs[2]),
                        bits.Memory.Scale.fromFactor(@intCast(vs.mem.scale)),
                        vs.mem.disp,
                        msz,
                    )
                else if (vs.mem.slot != .none)
                    self.frameMem(self.slotDisp(vs.mem.slot, vs.mem.disp), msz)
                else
                    regMem(xtarget.gpReg64(regs[1]), vs.mem.disp, msz);
                try self.emitVsplatMem(regs[0], bs, vs.elem, mem);
            },
            .vbin => {
                const bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                const vop: ir.VecBinOp = @fromBackingInt(@as(u8, @truncate(inst.payload >> 8)));
                const elem: ir.VecElem = @fromBackingInt(@as(u8, @truncate(inst.payload)));
                if (folded) |f| {
                    assert(bs >= 32 or self.has_avx);
                    const reg_pr = if (f.op_idx == 2) regs[1] else regs[2];
                    if (bs == 64 or isEvexOnlyVbin(vop, elem) or isHighFp(regs[0]) or isHighFp(reg_pr)) {
                        try self.emitRaw(evex.vpackedBinRM(
                            vbinToEvexPacked(vop, elem),
                            evex.VecLen.fromBytes(bs),
                            fpId(regs[0]),
                            fpId(reg_pr),
                            self.frameEvexMem(f.disp),
                        ));
                    } else {
                        try self.asmRRM(
                            vbinTag256(vop, elem),
                            xtarget.fpRegWidth(regs[0], bs),
                            xtarget.fpRegWidth(reg_pr, bs),
                            self.frameMem(f.disp, xtarget.memSize(bs)),
                        );
                    }
                } else if (bs == 64 or isEvexOnlyVbin(vop, elem) or isHighFp(regs[0]) or isHighFp(regs[1]) or isHighFp(regs[2])) {
                    try self.emitRaw(evex.vpackedBinRR(
                        vbinToEvexPacked(vop, elem),
                        evex.VecLen.fromBytes(bs),
                        fpId(regs[0]),
                        fpId(regs[1]),
                        fpId(regs[2]),
                    ));
                } else if (bs == 32) {
                    const d = xtarget.fpReg256(regs[0]);
                    const a = xtarget.fpReg256(regs[1]);
                    const b = xtarget.fpReg256(regs[2]);
                    try self.asmRRR(vbinTag256(vop, elem), d, a, b);
                } else if (self.has_avx) {
                    const d = xtarget.fpReg(regs[0]);
                    const a = xtarget.fpReg(regs[1]);
                    const b = xtarget.fpReg(regs[2]);
                    try self.asmRRR(vbinTag256(vop, elem), d, a, b);
                } else {
                    const d = xtarget.fpReg(regs[0]);
                    const b = xtarget.fpReg(regs[2]);
                    try self.asmRR(vbinTag128(vop, elem), d, b);
                }
            },
            .vbin_mem, .vbin_sib => {
                const vm = self.isel_res.vbin_mem_ops.items[inst.payload];
                const bs = vm.mem.byte_size;
                const msz = xtarget.memSize(bs);
                const mem: bits.Memory = if (xop == .vbin_sib)
                    if (vm.mem.slot != .none) self.stackSibMem(
                        vm.mem.slot,
                        xtarget.gpReg64(regs[2]),
                        bits.Memory.Scale.fromFactor(@intCast(vm.mem.scale)),
                        vm.mem.disp,
                        msz,
                    ) else sibMem(
                        xtarget.gpReg64(regs[2]),
                        xtarget.gpReg64(regs[3]),
                        bits.Memory.Scale.fromFactor(@intCast(vm.mem.scale)),
                        vm.mem.disp,
                        msz,
                    )
                else if (vm.mem.slot != .none)
                    self.frameMem(self.slotDisp(vm.mem.slot, vm.mem.disp), msz)
                else
                    regMem(xtarget.gpReg64(regs[2]), vm.mem.disp, msz);
                if (bs == 64 or isEvexOnlyVbin(vm.vop, vm.elem) or isHighFp(regs[0]) or isHighFp(regs[1])) {
                    try self.emitRaw(evex.vpackedBinRM(
                        vbinToEvexPacked(vm.vop, vm.elem),
                        evex.VecLen.fromBytes(bs),
                        fpId(regs[0]),
                        fpId(regs[1]),
                        memToEvexAddr(mem),
                    ));
                } else {
                    try self.asmRRM(vbinTag256(vm.vop, vm.elem), xtarget.fpRegWidth(regs[0], bs), xtarget.fpRegWidth(regs[1], bs), mem);
                }
            },
            .vreduce => {
                // Horizontal reduction of v128/v256/v512 integer vector into GP dst via a log2 SIMD
                // shuffle-reduce tree (using scratch `xmm15` + disjoint `.early_def` `tmp_x`)
                // and `[v]psadbw` against zero for `.add .i8` (5-7 insns total, down from 39!).
                const src_bs = vfunc.vregInfo(ops[1].vreg).byte_size;
                const vop: ir.VecRedOp = @fromBackingInt(@as(u8, @truncate(inst.payload >> 8)));
                const elem: ir.VecElem = @fromBackingInt(@as(u8, @truncate(inst.payload)));
                const as_bin: ir.VecBinOp = switch (vop) {
                    .add => .add,
                    .bit_and => .bit_and,
                    .bit_or => .bit_or,
                    .bit_xor => .bit_xor,
                    .smin => .smin,
                    .smax => .smax,
                    .umin => .umin,
                    .umax => .umax,
                    .fmin, .fmax => unreachable,
                };
                const need_evex_red = src_bs == 64 or isHighFp(regs[1]) or isHighFp(regs[2]) or isEvexOnlyVbin(as_bin, elem);
                if (need_evex_red) {
                    const src_id = fpId(regs[1]);
                    const tmp_id = fpId(regs[2]);
                    assert(tmp_id != 15 and tmp_id != src_id);
                    if (elem == .i8 and vop == .add) {
                        var cur: evex.VReg5 = src_id;
                        if (src_bs == 64) {
                            try self.emitRaw(evex.vextractSubvec(true, .v512, 15, src_id, 1));
                            try self.emitRaw(evex.vpackedBinRR(.add_i8, .v256, 15, 15, src_id));
                            try self.emitRaw(evex.vextractSubvec(false, .v256, tmp_id, 15, 1));
                            try self.emitRaw(evex.vpackedBinRR(.add_i8, .v128, 15, 15, tmp_id));
                            cur = 15;
                        } else if (src_bs == 32) {
                            try self.emitRaw(evex.vextractSubvec(false, .v256, 15, src_id, 1));
                            try self.emitRaw(evex.vpackedBinRR(.add_i8, .v128, 15, 15, src_id));
                            cur = 15;
                        }
                        try self.emitRaw(evex.vpxordZero(tmp_id));
                        try self.emitRaw(evex.vpsadbwRR(.v128, 15, cur, tmp_id));
                        try self.emitRaw(evex.vpsrldq(.v128, tmp_id, 15, 8));
                        try self.emitRaw(evex.vpackedBinRR(.add_i32, .v128, 15, 15, tmp_id));
                        try self.emitRaw(evex.vpextrGp(.e8, gpId(regs[0]), 15, 0));
                    } else {
                        const ev_comb = vbinToEvexPacked(as_bin, elem);
                        const shifts: []const u8 = switch (elem) {
                            .i64 => &.{8},
                            .i32 => &.{ 8, 4 },
                            .i16 => &.{ 8, 4, 2 },
                            .i8 => &.{ 8, 4, 2, 1 },
                            else => unreachable,
                        };
                        var cur: evex.VReg5 = src_id;
                        if (src_bs == 64) {
                            try self.emitRaw(evex.vextractSubvec(true, .v512, 15, src_id, 1));
                            try self.emitRaw(evex.vpackedBinRR(ev_comb, .v256, 15, 15, src_id));
                            try self.emitRaw(evex.vextractSubvec(false, .v256, tmp_id, 15, 1));
                            try self.emitRaw(evex.vpackedBinRR(ev_comb, .v128, 15, 15, tmp_id));
                            cur = 15;
                        } else if (src_bs == 32) {
                            try self.emitRaw(evex.vextractSubvec(false, .v256, 15, src_id, 1));
                            try self.emitRaw(evex.vpackedBinRR(ev_comb, .v128, 15, 15, src_id));
                            cur = 15;
                        }
                        for (shifts) |sh| {
                            if (elem == .i32 or elem == .i64) {
                                // EVEX `vpsrldq` requires AVX-512BW; `vpshufd` only needs AVX-512F+VL.
                                // sh==8: high qword [3,2] -> low qword [1,0] (0xEE); sh==4: dword 1 -> 0 (0x55).
                                try self.emitRaw(evex.vpshufdRR(.v128, tmp_id, cur, if (sh == 8) 0xEE else 0x55));
                            } else {
                                try self.emitRaw(evex.vpsrldq(.v128, tmp_id, cur, sh));
                            }
                            try self.emitRaw(evex.vpackedBinRR(ev_comb, .v128, 15, cur, tmp_id));
                            cur = 15;
                        }
                        switch (elem) {
                            .i64 => try self.emitRaw(evex.vmovXmmToGp(true, gpId(regs[0]), 15)),
                            .i32 => try self.emitRaw(evex.vmovXmmToGp(false, gpId(regs[0]), 15)),
                            .i16 => try self.emitRaw(evex.vpextrGp(.e16, gpId(regs[0]), 15, 0)),
                            .i8 => try self.emitRaw(evex.vpextrGp(.e8, gpId(regs[0]), 15, 0)),
                            else => unreachable,
                        }
                    }
                    return;
                }
                const dst64 = xtarget.gpReg64(regs[0]);
                const dst32 = xtarget.gpReg(regs[0], 4);
                const dst16 = xtarget.gpReg(regs[0], 2);
                const dst8 = xtarget.gpReg(regs[0], 1);
                const src_x = xtarget.fpReg(regs[1]);
                const tmp_x = xtarget.fpReg(regs[2]);
                assert(tmp_x != .xmm15 and tmp_x != src_x);
                const use_vex = src_bs == 32 or self.has_avx;
                const use_sse4_1 = self.has_sse4_1 or use_vex;

                const has_simd_comb = switch (vop) {
                    .add, .bit_and, .bit_or, .bit_xor => true,
                    .umin, .umax => elem == .i8 or use_sse4_1,
                    .smin, .smax => elem == .i16 or use_sse4_1,
                    .fmin, .fmax => unreachable,
                };

                if (elem == .i8 and vop == .add) {
                    // `[v]psadbw` against zero sums 8 unsigned bytes per qword without overflow
                    // (`<= 2040`); since modular 8-bit addition is identical for signed and unsigned
                    // bytes, reducing both 64-bit halves and extracting byte 0 is bit-exact!
                    if (src_bs == 32) {
                        const src_y = xtarget.fpReg256(regs[1]);
                        try self.asmRRI_u(.{ .v_i128, .extract }, .xmm15, src_y, 1);
                        try self.asmRRR(.{ .vp_b, .add }, .xmm15, .xmm15, src_x);
                        try self.asmRRR(.{ .vp_, .xor }, tmp_x, tmp_x, tmp_x);
                        try self.asmRRR(.{ .vp_w, .sadb }, .xmm15, .xmm15, tmp_x);
                        try self.asmRRI_u(.{ .vp_dq, .srl }, tmp_x, .xmm15, 8);
                        try self.asmRRR(.{ .vp_d, .add }, .xmm15, .xmm15, tmp_x);
                        try self.asmRRI_u(.{ .vp_b, .extr }, dst32, .xmm15, 0);
                    } else if (use_vex) {
                        try self.asmRRR(.{ .vp_, .xor }, .xmm15, .xmm15, .xmm15);
                        try self.asmRRR(.{ .vp_w, .sadb }, .xmm15, .xmm15, src_x);
                        try self.asmRRI_u(.{ .vp_dq, .srl }, tmp_x, .xmm15, 8);
                        try self.asmRRR(.{ .vp_d, .add }, .xmm15, .xmm15, tmp_x);
                        try self.asmRRI_u(.{ .vp_b, .extr }, dst32, .xmm15, 0);
                    } else {
                        try self.asmRR(.{ .p_, .xor }, .xmm15, .xmm15);
                        try self.asmRR(.{ .p_w, .sadb }, .xmm15, src_x);
                        try self.asmRR(.{ ._dqa, .mov }, tmp_x, .xmm15);
                        try self.asmRI_u(.{ .p_dq, .srl }, tmp_x, 8);
                        try self.asmRR(.{ .p_d, .add }, .xmm15, tmp_x);
                        if (use_sse4_1) {
                            try self.asmRRI_u(.{ .p_b, .extr }, dst32, .xmm15, 0);
                        } else {
                            try self.asmRR(.{ ._d, .mov }, dst32, .xmm15);
                            try self.asmRR(.{ ._, .movzx }, dst32, dst8);
                        }
                    }
                } else if (has_simd_comb) {
                    // Log2 SIMD shuffle-reduce tree: at every byte shift `s in {8, 4, 2, 1}`,
                    // valid lanes in `[0 .. s-1]` combine strictly with `[s .. 2*s-1]`, so
                    // zero-filled upper bytes of `[v]psrldq` never pollute `bit_and` or `min`/`max`.
                    const shifts: []const u32 = switch (elem) {
                        .i64 => &.{8},
                        .i32 => &.{ 8, 4 },
                        .i16 => &.{ 8, 4, 2 },
                        .i8 => &.{ 8, 4, 2, 1 },
                        else => unreachable,
                    };
                    if (use_vex) {
                        const comb = vbinTag256(as_bin, elem);
                        var first_src: Register = src_x;
                        if (src_bs == 32) {
                            const src_y = xtarget.fpReg256(regs[1]);
                            try self.asmRRI_u(.{ .v_i128, .extract }, .xmm15, src_y, 1);
                            try self.asmRRR(comb, .xmm15, .xmm15, src_x);
                            first_src = .xmm15;
                        }
                        for (shifts, 0..) |sh, si| {
                            const cur = if (si == 0) first_src else .xmm15;
                            try self.asmRRI_u(.{ .vp_dq, .srl }, tmp_x, cur, sh);
                            try self.asmRRR(comb, .xmm15, cur, tmp_x);
                        }
                        switch (elem) {
                            .i64 => try self.asmRR(.{ .v_q, .mov }, dst64, .xmm15),
                            .i32 => try self.asmRR(.{ .v_d, .mov }, dst32, .xmm15),
                            .i16 => try self.asmRRI_u(.{ .vp_w, .extr }, dst32, .xmm15, 0),
                            .i8 => try self.asmRRI_u(.{ .vp_b, .extr }, dst32, .xmm15, 0),
                            else => unreachable,
                        }
                    } else {
                        const comb = vbinTag128(as_bin, elem);
                        try self.asmRR(.{ ._dqa, .mov }, .xmm15, src_x);
                        for (shifts) |sh| {
                            try self.asmRR(.{ ._dqa, .mov }, tmp_x, .xmm15);
                            try self.asmRI_u(.{ .p_dq, .srl }, tmp_x, sh);
                            try self.asmRR(comb, .xmm15, tmp_x);
                        }
                        switch (elem) {
                            .i64 => try self.asmRR(.{ ._q, .mov }, dst64, .xmm15),
                            .i32 => try self.asmRR(.{ ._d, .mov }, dst32, .xmm15),
                            .i16 => try self.asmRRI_u(.{ .p_w, .extr }, dst32, .xmm15, 0),
                            .i8 => {
                                if (use_sse4_1) {
                                    try self.asmRRI_u(.{ .p_b, .extr }, dst32, .xmm15, 0);
                                } else {
                                    try self.asmRR(.{ ._d, .mov }, dst32, .xmm15);
                                    try self.asmRR(.{ ._, .movzx }, dst32, dst8);
                                }
                            },
                            else => unreachable,
                        }
                    }
                } else {
                    // Baseline SSE2 (no SSE4.1) fallback for `i8 smin/smax`, `i16 umin/umax`,
                    // and `i32 smin/smax/umin/umax` (always `v128` since `v256` implies AVX2).
                    assert(src_bs == 16 and !use_vex);
                    const cc: Condition = switch (vop) {
                        .smin => .l,
                        .smax => .g,
                        .umin => .b,
                        .umax => .a,
                        else => unreachable,
                    };
                    const lanes_per_qword: usize = switch (elem) {
                        .i8 => 8,
                        .i16 => 4,
                        .i32 => 2,
                        else => unreachable,
                    };
                    const shift_bits: u32 = switch (elem) {
                        .i8 => 8,
                        .i16 => 16,
                        .i32 => 32,
                        else => unreachable,
                    };
                    const cmp_dst: Register = switch (elem) {
                        .i8 => dst8,
                        .i16 => dst16,
                        .i32 => dst32,
                        else => unreachable,
                    };
                    const cmp_r10: Register = switch (elem) {
                        .i8 => .r10b,
                        .i16 => .r10w,
                        .i32 => .r10d,
                        else => unreachable,
                    };
                    try self.asmRR(.{ ._dqa, .mov }, .xmm15, src_x);
                    try self.asmRR(.{ ._q, .mov }, .r10, .xmm15);
                    try self.asmRR(.{ ._, .mov }, dst32, .r10d);
                    for (1..lanes_per_qword) |_| {
                        try self.asmRI_u(.{ ._r, .sh }, .r10, shift_bits);
                        try self.asmRR(.{ ._, .cmp }, cmp_r10, cmp_dst);
                        try self.asmCmovcc(cc, dst32, .r10d);
                    }
                    try self.asmRI_u(.{ .p_dq, .srl }, .xmm15, 8);
                    try self.asmRR(.{ ._q, .mov }, .r10, .xmm15);
                    try self.asmRR(.{ ._, .cmp }, cmp_r10, cmp_dst);
                    try self.asmCmovcc(cc, dst32, .r10d);
                    for (1..lanes_per_qword) |_| {
                        try self.asmRI_u(.{ ._r, .sh }, .r10, shift_bits);
                        try self.asmRR(.{ ._, .cmp }, cmp_r10, cmp_dst);
                        try self.asmCmovcc(cc, dst32, .r10d);
                    }
                    if (elem == .i16) {
                        try self.asmRR(.{ ._, .movzx }, dst32, dst16);
                    } else if (elem == .i8) {
                        try self.asmRR(.{ ._, .movzx }, dst32, dst8);
                    }
                }
            },
            .vextract => {
                const src_bs = vfunc.vregInfo(ops[1].vreg).byte_size;
                const lane: u8 = @truncate(inst.payload >> 8);
                const elem: ir.VecElem = @fromBackingInt(@as(u8, @truncate(inst.payload)));
                const lanes_128: u8 = @intCast(16 / elem.byteSize());
                const quarter: u8 = lane / lanes_128;
                const in_hi = quarter != 0;
                const sub_lane: u8 = lane % lanes_128;
                const is_fp_elem = elem == .f32 or elem == .f64;
                if (src_bs == 64 or isHighFp(regs[1]) or (is_fp_elem and isHighFp(regs[0]))) {
                    const vl = evex.VecLen.fromBytes(src_bs);
                    if (is_fp_elem) {
                        const dst_x = xtarget.fpReg(regs[0]);
                        if (quarter != 0) {
                            try self.emitRaw(evex.vextractSubvec(false, vl, fpId(regs[0]), fpId(regs[1]), quarter));
                        } else if (regs[0] != regs[1]) {
                            if (isHighFp(regs[0]) or isHighFp(regs[1])) {
                                try self.emitRaw(evex.vmovapRR(elem == .f64, .v128, fpId(regs[0]), fpId(regs[1])));
                            } else {
                                // Use VEX `vmovapd`/`vmovaps` on low16 regs to avoid requiring AVX-512VL.
                                try self.asmRR(if (elem == .f64) .{ .v_pd, .mova } else .{ .v_ps, .mova }, dst_x, xtarget.fpReg(regs[1]));
                            }
                        }
                        if (elem == .f64 and sub_lane == 1) {
                            try self.asmRRR(.{ .v_pd, .unpckh }, dst_x, dst_x, dst_x);
                        } else if (elem == .f32 and sub_lane != 0) {
                            try self.asmRRI_u(.{ .vp_d, .shuf }, dst_x, dst_x, sub_lane);
                        }
                    } else {
                        const lane_xmm: evex.VReg5 = if (quarter != 0) blk_q: {
                            try self.emitRaw(evex.vextractSubvec(false, vl, 15, fpId(regs[1]), quarter));
                            break :blk_q 15;
                        } else fpId(regs[1]);
                        if (sub_lane == 0 and elem == .i64) {
                            try self.emitRaw(evex.vmovXmmToGp(true, gpId(regs[0]), lane_xmm));
                        } else if (sub_lane == 0 and elem == .i32) {
                            try self.emitRaw(evex.vmovXmmToGp(false, gpId(regs[0]), lane_xmm));
                        } else {
                            try self.emitRaw(evex.vpextrGp(elemToEvex(elem), gpId(regs[0]), lane_xmm, sub_lane));
                        }
                    }
                    return;
                }
                const use_vex = src_bs == 32 or self.has_avx;
                const use_sse4_1 = self.has_sse4_1 or use_vex;
                const src_x = xtarget.fpReg(regs[1]);
                switch (elem) {
                    .f64 => {
                        const dst_x = xtarget.fpReg(regs[0]);
                        if (in_hi) {
                            try self.asmRRI_u(.{ .v_f128, .extract }, dst_x, xtarget.fpReg256(regs[1]), 1);
                            if (sub_lane == 1) {
                                try self.asmRRR(.{ .v_pd, .unpckh }, dst_x, dst_x, dst_x);
                            }
                        } else if (sub_lane == 1) {
                            if (use_vex) {
                                try self.asmRRR(.{ .v_pd, .unpckh }, dst_x, src_x, src_x);
                            } else {
                                if (dst_x != src_x) try self.asmRR(.{ ._pd, .mova }, dst_x, src_x);
                                try self.asmRR(.{ ._pd, .unpckh }, dst_x, dst_x);
                            }
                        } else if (dst_x != src_x) {
                            try self.asmRR(if (use_vex) .{ .v_pd, .mova } else .{ ._pd, .mova }, dst_x, src_x);
                        }
                    },
                    .f32 => {
                        const dst_x = xtarget.fpReg(regs[0]);
                        if (in_hi) {
                            try self.asmRRI_u(.{ .v_f128, .extract }, dst_x, xtarget.fpReg256(regs[1]), 1);
                            if (sub_lane != 0) {
                                try self.asmRRI_u(.{ .vp_d, .shuf }, dst_x, dst_x, sub_lane);
                            }
                        } else if (sub_lane != 0) {
                            try self.asmRRI_u(if (use_vex) .{ .vp_d, .shuf } else .{ .p_d, .shuf }, dst_x, src_x, sub_lane);
                        } else if (dst_x != src_x) {
                            try self.asmRR(if (use_vex) .{ .v_ps, .mova } else .{ ._ps, .mova }, dst_x, src_x);
                        }
                    },
                    .i64 => {
                        const dst64 = xtarget.gpReg64(regs[0]);
                        const movq_tag: Mir.Inst.FixedTag = if (use_vex) .{ .v_q, .mov } else .{ ._q, .mov };
                        if (in_hi) {
                            try self.asmRRI_u(.{ .v_i128, .extract }, .xmm15, xtarget.fpReg256(regs[1]), 1);
                            if (sub_lane == 1) {
                                try self.asmRRI_u(.{ .vp_q, .extr }, dst64, .xmm15, 1);
                            } else {
                                try self.asmRR(movq_tag, dst64, .xmm15);
                            }
                        } else if (sub_lane == 1) {
                            if (use_sse4_1) {
                                try self.asmRRI_u(if (use_vex) .{ .vp_q, .extr } else .{ .p_q, .extr }, dst64, src_x, 1);
                            } else {
                                try self.asmRR(.{ ._dqa, .mov }, .xmm15, src_x);
                                try self.asmRI_u(.{ .p_dq, .srl }, .xmm15, 8);
                                try self.asmRR(movq_tag, dst64, .xmm15);
                            }
                        } else {
                            try self.asmRR(movq_tag, dst64, src_x);
                        }
                    },
                    .i32 => {
                        const dst32 = xtarget.gpReg(regs[0], 4);
                        const movd_tag: Mir.Inst.FixedTag = if (use_vex) .{ .v_d, .mov } else .{ ._d, .mov };
                        if (in_hi) {
                            try self.asmRRI_u(.{ .v_i128, .extract }, .xmm15, xtarget.fpReg256(regs[1]), 1);
                            if (sub_lane != 0) {
                                try self.asmRRI_u(.{ .vp_d, .extr }, dst32, .xmm15, sub_lane);
                            } else {
                                try self.asmRR(movd_tag, dst32, .xmm15);
                            }
                        } else if (sub_lane != 0) {
                            if (use_sse4_1) {
                                try self.asmRRI_u(if (use_vex) .{ .vp_d, .extr } else .{ .p_d, .extr }, dst32, src_x, sub_lane);
                            } else {
                                try self.asmRRI_u(.{ .p_d, .shuf }, .xmm15, src_x, sub_lane);
                                try self.asmRR(movd_tag, dst32, .xmm15);
                            }
                        } else {
                            try self.asmRR(movd_tag, dst32, src_x);
                        }
                    },
                    .i16 => {
                        // `[v]pextrw r32, xmm, imm8` is baseline SSE2/AVX and zero-extends to 64b!
                        const dst32 = xtarget.gpReg(regs[0], 4);
                        if (in_hi) {
                            try self.asmRRI_u(.{ .v_i128, .extract }, .xmm15, xtarget.fpReg256(regs[1]), 1);
                            try self.asmRRI_u(.{ .vp_w, .extr }, dst32, .xmm15, sub_lane);
                        } else {
                            try self.asmRRI_u(if (use_vex) .{ .vp_w, .extr } else .{ .p_w, .extr }, dst32, src_x, sub_lane);
                        }
                    },
                    .i8 => {
                        const dst32 = xtarget.gpReg(regs[0], 4);
                        if (in_hi) {
                            try self.asmRRI_u(.{ .v_i128, .extract }, .xmm15, xtarget.fpReg256(regs[1]), 1);
                            try self.asmRRI_u(.{ .vp_b, .extr }, dst32, .xmm15, sub_lane);
                        } else if (use_sse4_1) {
                            // `[v]pextrb r32, xmm, imm8` extracts & zero-extends in 1 insn with zero `xmm15` clobber.
                            try self.asmRRI_u(if (use_vex) .{ .vp_b, .extr } else .{ .p_b, .extr }, dst32, src_x, sub_lane);
                        } else {
                            const byte_off: u32 = sub_lane;
                            if (byte_off != 0) {
                                try self.asmRR(.{ ._dqa, .mov }, .xmm15, src_x);
                                try self.asmRI_u(.{ .p_dq, .srl }, .xmm15, byte_off);
                                try self.asmRR(.{ ._d, .mov }, dst32, .xmm15);
                            } else {
                                try self.asmRR(.{ ._d, .mov }, dst32, src_x);
                            }
                            try self.asmRR(.{ ._, .movzx }, dst32, xtarget.gpReg(regs[0], 1));
                        }
                    },
                }
            },
            .vinsert => {
                const bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                const lane: u8 = @truncate(inst.payload >> 8);
                const elem: ir.VecElem = @fromBackingInt(@as(u8, @truncate(inst.payload)));
                const lanes_128: u8 = @intCast(16 / elem.byteSize());
                const quarter: u8 = lane / lanes_128;
                const half: u8 = quarter;
                const sub_lane: u8 = lane % lanes_128;
                const is_fp_elem = elem == .f32 or elem == .f64;
                if (bs == 64 or isHighFp(regs[0]) or isHighFp(regs[1]) or (is_fp_elem and isHighFp(regs[2]))) {
                    const vl = evex.VecLen.fromBytes(bs);
                    if (is_fp_elem) {
                        const lo_src_reg: Register = if (quarter != 0) blk_q: {
                            try self.emitRaw(evex.vextractSubvec(false, vl, 15, fpId(regs[1]), quarter));
                            break :blk_q .xmm15;
                        } else xtarget.fpReg(regs[1]);
                        const val_x = xtarget.fpReg(regs[2]);
                        if (elem == .f64) {
                            if (sub_lane == 0) {
                                try self.asmRRR(.{ .v_sd, .mov }, .xmm15, lo_src_reg, val_x);
                            } else {
                                try self.asmRRR(.{ .v_pd, .unpckl }, .xmm15, lo_src_reg, val_x);
                            }
                        } else {
                            try self.asmRRRI_u(.{ .v_ps, .insert }, .xmm15, lo_src_reg, val_x, sub_lane << 4);
                        }
                        try self.emitRaw(evex.vinsertSubvec(false, vl, fpId(regs[0]), fpId(regs[1]), 15, quarter));
                    } else if (bs == 16) {
                        try self.emitRaw(evex.vpinsrGp(elemToEvex(elem), fpId(regs[0]), fpId(regs[1]), gpId(regs[2]), sub_lane));
                    } else {
                        const lo_src: evex.VReg5 = if (quarter != 0) blk_q: {
                            try self.emitRaw(evex.vextractSubvec(false, vl, 15, fpId(regs[1]), quarter));
                            break :blk_q 15;
                        } else fpId(regs[1]);
                        try self.emitRaw(evex.vpinsrGp(elemToEvex(elem), 15, lo_src, gpId(regs[2]), sub_lane));
                        try self.emitRaw(evex.vinsertSubvec(false, vl, fpId(regs[0]), fpId(regs[1]), 15, quarter));
                    }
                    return;
                }
                const dst_x = xtarget.fpReg(regs[0]);
                const vec_x = xtarget.fpReg(regs[1]);
                if (bs == 32) {
                    const dst_y = xtarget.fpReg256(regs[0]);
                    const vec_y = xtarget.fpReg256(regs[1]);
                    const lo_src: Register = if (half == 1) blk: {
                        const ext_tag: Mir.Inst.FixedTag = if (elem == .f32 or elem == .f64) .{ .v_f128, .extract } else .{ .v_i128, .extract };
                        try self.asmRRI_u(ext_tag, .xmm15, vec_y, 1);
                        break :blk .xmm15;
                    } else vec_x;
                    switch (elem) {
                        .f64 => {
                            const val_x = xtarget.fpReg(regs[2]);
                            if (sub_lane == 0) {
                                try self.asmRRR(.{ .v_sd, .mov }, .xmm15, lo_src, val_x);
                            } else {
                                try self.asmRRR(.{ .v_pd, .unpckl }, .xmm15, lo_src, val_x);
                            }
                            try self.asmRRRI_u(.{ .v_f128, .insert }, dst_y, vec_y, .xmm15, half);
                        },
                        .f32 => {
                            const val_x = xtarget.fpReg(regs[2]);
                            try self.asmRRRI_u(.{ .v_ps, .insert }, .xmm15, lo_src, val_x, sub_lane << 4);
                            try self.asmRRRI_u(.{ .v_f128, .insert }, dst_y, vec_y, .xmm15, half);
                        },
                        .i64 => {
                            try self.asmRRRI_u(.{ .vp_q, .insr }, .xmm15, lo_src, xtarget.gpReg64(regs[2]), sub_lane);
                            try self.asmRRRI_u(.{ .v_i128, .insert }, dst_y, vec_y, .xmm15, half);
                        },
                        .i32 => {
                            try self.asmRRRI_u(.{ .vp_d, .insr }, .xmm15, lo_src, xtarget.gpReg(regs[2], 4), sub_lane);
                            try self.asmRRRI_u(.{ .v_i128, .insert }, dst_y, vec_y, .xmm15, half);
                        },
                        .i16 => {
                            try self.asmRRRI_u(.{ .vp_w, .insr }, .xmm15, lo_src, xtarget.gpReg(regs[2], 4), sub_lane);
                            try self.asmRRRI_u(.{ .v_i128, .insert }, dst_y, vec_y, .xmm15, half);
                        },
                        .i8 => {
                            try self.asmRRRI_u(.{ .vp_b, .insr }, .xmm15, lo_src, xtarget.gpReg(regs[2], 4), sub_lane);
                            try self.asmRRRI_u(.{ .v_i128, .insert }, dst_y, vec_y, .xmm15, half);
                        },
                    }
                } else if (self.has_avx) {
                    switch (elem) {
                        .f64 => {
                            const val_x = xtarget.fpReg(regs[2]);
                            if (sub_lane == 0) {
                                try self.asmRRR(.{ .v_sd, .mov }, dst_x, vec_x, val_x);
                            } else {
                                try self.asmRRR(.{ .v_pd, .unpckl }, dst_x, vec_x, val_x);
                            }
                        },
                        .f32 => try self.asmRRRI_u(.{ .v_ps, .insert }, dst_x, vec_x, xtarget.fpReg(regs[2]), sub_lane << 4),
                        .i64 => try self.asmRRRI_u(.{ .vp_q, .insr }, dst_x, vec_x, xtarget.gpReg64(regs[2]), sub_lane),
                        .i32 => try self.asmRRRI_u(.{ .vp_d, .insr }, dst_x, vec_x, xtarget.gpReg(regs[2], 4), sub_lane),
                        .i16 => try self.asmRRRI_u(.{ .vp_w, .insr }, dst_x, vec_x, xtarget.gpReg(regs[2], 4), sub_lane),
                        .i8 => try self.asmRRRI_u(.{ .vp_b, .insr }, dst_x, vec_x, xtarget.gpReg(regs[2], 4), sub_lane),
                    }
                } else {
                    switch (elem) {
                        .f64 => {
                            const val_x = xtarget.fpReg(regs[2]);
                            if (sub_lane == 0) {
                                try self.asmRR(.{ ._sd, .mov }, dst_x, val_x);
                            } else {
                                try self.asmRR(.{ ._pd, .unpckl }, dst_x, val_x);
                            }
                        },
                        .f32 => try self.asmRRI_u(.{ ._ps, .insert }, dst_x, xtarget.fpReg(regs[2]), @as(u32, sub_lane) << 4),
                        .i64 => try self.asmRRI_u(.{ .p_q, .insr }, dst_x, xtarget.gpReg64(regs[2]), sub_lane),
                        .i32 => try self.asmRRI_u(.{ .p_d, .insr }, dst_x, xtarget.gpReg(regs[2], 4), sub_lane),
                        .i16 => try self.asmRRI_u(.{ .p_w, .insr }, dst_x, xtarget.gpReg(regs[2], 4), sub_lane),
                        .i8 => try self.asmRRI_u(.{ .p_b, .insr }, dst_x, xtarget.gpReg(regs[2], 4), sub_lane),
                    }
                }
            },
            .vload_ext_mem, .vload_ext_sib => {
                const vl = self.isel_res.vload_ext_ops.items[inst.payload];
                const dst_bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                const use_vex = dst_bs == 32 or self.has_avx;
                const msz = xtarget.memSize(vl.mem.byte_size);
                const mem: bits.Memory = if (xop == .vload_ext_sib)
                    if (vl.mem.slot != .none) self.stackSibMem(
                        vl.mem.slot,
                        xtarget.gpReg64(regs[1]),
                        bits.Memory.Scale.fromFactor(@intCast(vl.mem.scale)),
                        vl.mem.disp,
                        msz,
                    ) else sibMem(
                        xtarget.gpReg64(regs[1]),
                        xtarget.gpReg64(regs[2]),
                        bits.Memory.Scale.fromFactor(@intCast(vl.mem.scale)),
                        vl.mem.disp,
                        msz,
                    )
                else if (vl.mem.slot != .none)
                    self.frameMem(self.slotDisp(vl.mem.slot, vl.mem.disp), msz)
                else
                    regMem(xtarget.gpReg64(regs[1]), vl.mem.disp, msz);
                if (dst_bs == 64 or isHighFp(regs[0])) {
                    try self.emitRaw(evex.vpmovExtLoad(
                        elemToEvex(vl.src_elem),
                        elemToEvex(vl.dst_elem),
                        vl.signed,
                        evex.VecLen.fromBytes(dst_bs),
                        fpId(regs[0]),
                        memToEvexAddr(mem),
                    ));
                } else {
                    const dst = xtarget.fpRegWidth(regs[0], dst_bs);
                    const tag: Mir.Inst.FixedTag = vloadExtTag(
                        vl.src_elem,
                        vl.dst_elem,
                        if (vl.signed) .signed else .unsigned,
                        if (use_vex) .vex else .sse,
                    );
                    try self.asmRM(tag, dst, mem);
                }
            },
            .vfma => {
                const bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                const tied_is_addend = ((inst.payload >> 8) & 1) != 0;
                const elem: ir.VecElem = @fromBackingInt(@as(u8, @truncate(inst.payload)));
                const fix: Mir.Inst.Fixes = if (elem == .f32) .v_ps else .v_pd;
                if (folded) |f| {
                    const order: evex.FmaOrder = if (tied_is_addend) .m231 else if (f.op_idx == 3) .m213 else .m132;
                    const reg_pr = if (tied_is_addend)
                        (if (f.op_idx == 3) regs[2] else regs[3])
                    else if (f.op_idx == 3)
                        regs[2]
                    else blk_f: {
                        assert(f.op_idx == 2);
                        break :blk_f regs[3];
                    };
                    if (bs == 64 or isHighFp(regs[0]) or isHighFp(reg_pr)) {
                        try self.emitRaw(evex.vfmaddRM(order, false, elem == .f64, evex.VecLen.fromBytes(bs), fpId(regs[0]), fpId(reg_pr), self.frameEvexMem(f.disp)));
                    } else {
                        const dst = xtarget.fpRegWidth(regs[0], bs);
                        const mem = self.frameMem(f.disp, xtarget.memSize(bs));
                        const tag: Mir.Inst.Tag = switch (order) {
                            .m132 => .fmadd132,
                            .m213 => .fmadd213,
                            .m231 => .fmadd231,
                        };
                        try self.asmRRM(.{ fix, tag }, dst, xtarget.fpRegWidth(reg_pr, bs), mem);
                    }
                } else if (bs == 64 or isHighFp(regs[0]) or isHighFp(regs[2]) or isHighFp(regs[3])) {
                    const order: evex.FmaOrder = if (tied_is_addend) .m231 else .m213;
                    try self.emitRaw(evex.vfmaddRR(order, false, elem == .f64, evex.VecLen.fromBytes(bs), fpId(regs[0]), fpId(regs[2]), fpId(regs[3])));
                } else {
                    const dst = xtarget.fpRegWidth(regs[0], bs);
                    const tag: Mir.Inst.Tag = if (tied_is_addend) .fmadd231 else .fmadd213;
                    try self.asmRRR(
                        .{ fix, tag },
                        dst,
                        xtarget.fpRegWidth(regs[2], bs),
                        xtarget.fpRegWidth(regs[3], bs),
                    );
                }
            },
            .vcmp => {
                const bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                const cond_u8: u8 = @truncate(inst.payload >> 9);
                const is_float = ((inst.payload >> 8) & 1) != 0;
                const elem: ir.VecElem = @fromBackingInt(@as(u8, @truncate(inst.payload)));
                if (bs == 64 or isHighFp(regs[0]) or isHighFp(regs[1]) or isHighFp(regs[2])) {
                    const vl = evex.VecLen.fromBytes(bs);
                    const ev_elem = elemToEvex(elem);
                    if (!is_float) {
                        const spec = icmpToEvexVpcmp(@fromBackingInt(cond_u8));
                        try self.emitRaw(evex.vpcmpToK(ev_elem, spec.is_unsigned, vl, 1, fpId(regs[1]), fpId(regs[2]), spec.imm));
                    } else {
                        const fc: ir.FCmpCond = @fromBackingInt(cond_u8);
                        try self.emitRaw(evex.vcmpFpToK(ev_elem == .e64, vl, 1, fpId(regs[1]), fpId(regs[2]), fcmpCondImm(fc)));
                    }
                    try self.emitRaw(evex.vpmovKToVec(ev_elem, vl, fpId(regs[0]), 1));
                    return;
                }
                const use_vex = bs == 32 or self.has_avx;
                if (!is_float) {
                    const ic: ir.ICmpCond = @fromBackingInt(cond_u8);
                    const tag: Mir.Inst.FixedTag = if (use_vex) switch (ic) {
                        .eq => switch (elem) {
                            .i8 => .{ .vp_b, .cmpeq },
                            .i16 => .{ .vp_w, .cmpeq },
                            .i32 => .{ .vp_d, .cmpeq },
                            .i64 => .{ .vp_q, .cmpeq },
                            else => unreachable,
                        },
                        .sgt => switch (elem) {
                            .i8 => .{ .vp_b, .cmpgt },
                            .i16 => .{ .vp_w, .cmpgt },
                            .i32 => .{ .vp_d, .cmpgt },
                            .i64 => .{ .vp_q, .cmpgt },
                            else => unreachable,
                        },
                        else => unreachable,
                    } else switch (ic) {
                        .eq => switch (elem) {
                            .i8 => .{ .p_b, .cmpeq },
                            .i16 => .{ .p_w, .cmpeq },
                            .i32 => .{ .p_d, .cmpeq },
                            .i64 => .{ .p_q, .cmpeq },
                            else => unreachable,
                        },
                        .sgt => switch (elem) {
                            .i8 => .{ .p_b, .cmpgt },
                            .i16 => .{ .p_w, .cmpgt },
                            .i32 => .{ .p_d, .cmpgt },
                            .i64 => .{ .p_q, .cmpgt },
                            else => unreachable,
                        },
                        else => unreachable,
                    };
                    if (use_vex) {
                        try self.asmRRR(tag, xtarget.fpRegWidth(regs[0], bs), xtarget.fpRegWidth(regs[1], bs), xtarget.fpRegWidth(regs[2], bs));
                    } else {
                        try self.asmRR(tag, xtarget.fpReg(regs[0]), xtarget.fpReg(regs[2]));
                    }
                } else {
                    const fc: ir.FCmpCond = @fromBackingInt(cond_u8);
                    const imm: u8 = switch (fc) {
                        .oeq => 0,
                        .olt => 1,
                        .ole => 2,
                        .uno => 3,
                        .une => 4,
                        .uge => 5,
                        .ugt => 6,
                        .ord => 7,
                        .ueq => 8,
                        .ult => 9,
                        .ule => 10,
                        .one => 12,
                        .oge => 13,
                        .ogt => 14,
                    };
                    if (use_vex) {
                        const tag: Mir.Inst.FixedTag = if (elem == .f32) .{ .v_ps, .cmp } else .{ .v_pd, .cmp };
                        try self.asmRRRI_u(tag, xtarget.fpRegWidth(regs[0], bs), xtarget.fpRegWidth(regs[1], bs), xtarget.fpRegWidth(regs[2], bs), imm);
                    } else {
                        const tag: Mir.Inst.FixedTag = if (elem == .f32) .{ ._ps, .cmp } else .{ ._pd, .cmp };
                        try self.asmRRI_u(tag, xtarget.fpReg(regs[0]), xtarget.fpReg(regs[2]), imm);
                    }
                }
            },
            .vselect => {
                const bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                const elem: ir.VecElem = @fromBackingInt(@as(u8, @truncate(inst.payload)));
                if (bs == 64 or isHighFp(regs[0]) or isHighFp(regs[1]) or isHighFp(regs[2]) or isHighFp(regs[3])) {
                    const vl = evex.VecLen.fromBytes(bs);
                    const ev_elem = elemToEvex(elem);
                    try self.emitRaw(evex.vpmovVecToK(ev_elem, vl, 1, fpId(regs[1])));
                    try self.emitRaw(evex.vblendmRR(elem == .f32 or elem == .f64, ev_elem, vl, fpId(regs[0]), fpId(regs[3]), fpId(regs[2]), 1));
                } else if (bs == 32 or self.has_avx) {
                    const tag: Mir.Inst.FixedTag = switch (elem) {
                        .f32 => .{ .v_ps, .blendv },
                        .f64 => .{ .v_pd, .blendv },
                        else => .{ .vp_b, .blendv },
                    };
                    // `v[p]blendv* dst, f, t, mask` selects `t` where MSB(mask) == 1, else `f`.
                    try self.asmRRRR(
                        tag,
                        xtarget.fpRegWidth(regs[0], bs),
                        xtarget.fpRegWidth(regs[3], bs),
                        xtarget.fpRegWidth(regs[2], bs),
                        xtarget.fpRegWidth(regs[1], bs),
                    );
                } else if (self.has_sse4_1) {
                    // SSE4.1 1-instruction `pblendvb`/`blendvps`/`blendvpd dst(=f), t, <xmm0>`.
                    assert(regs[0] == regs[3]);
                    assert(regs[1] == xtarget.fp.xmm0);
                    const tag: Mir.Inst.FixedTag = switch (elem) {
                        .f32 => .{ ._ps, .blendv },
                        .f64 => .{ ._pd, .blendv },
                        else => .{ .p_b, .blendv },
                    };
                    try self.asmRR(tag, xtarget.fpReg(regs[0]), xtarget.fpReg(regs[2]));
                } else {
                    // Baseline SSE2 (`dst` tied to `t`): `xmm15 = (~mask) & f; dst &= mask; dst |= xmm15`.
                    const dst_x = xtarget.fpReg(regs[0]);
                    const mask_x = xtarget.fpReg(regs[1]);
                    const f_x = xtarget.fpReg(regs[3]);
                    try self.asmRR(.{ ._dqa, .mov }, .xmm15, mask_x);
                    try self.asmRR(.{ .p_, .andn }, .xmm15, f_x);
                    try self.asmRR(.{ .p_, .@"and" }, dst_x, mask_x);
                    try self.asmRR(.{ .p_, .@"or" }, dst_x, .xmm15);
                }
            },
            .vmovemask => {
                const src_bs = vfunc.vregInfo(ops[1].vreg).byte_size;
                const dst32 = xtarget.gpReg(regs[0], 4);
                if (src_bs == 32 or self.has_avx) {
                    try self.asmRR(.{ .vp_b, .movmsk }, dst32, xtarget.fpRegWidth(regs[1], src_bs));
                } else {
                    try self.asmRR(.{ .p_b, .movmsk }, dst32, xtarget.fpReg(regs[1]));
                }
            },
            .vshufb => {
                const bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                if (bs == 64 or isHighFp(regs[0]) or isHighFp(regs[1]) or isHighFp(regs[2])) {
                    try self.emitRaw(evex.vpshufbRR(evex.VecLen.fromBytes(bs), fpId(regs[0]), fpId(regs[1]), fpId(regs[2])));
                } else if (bs == 32 or self.has_avx) {
                    try self.asmRRR(
                        .{ .vp_b, .shuf },
                        xtarget.fpRegWidth(regs[0], bs),
                        xtarget.fpRegWidth(regs[1], bs),
                        xtarget.fpRegWidth(regs[2], bs),
                    );
                } else {
                    try self.asmRR(.{ .p_b, .shuf }, xtarget.fpReg(regs[0]), xtarget.fpReg(regs[2]));
                }
            },
            .vshift_imm => {
                const bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                const op: ir.VecShiftOp = @fromBackingInt(@as(u8, @truncate(inst.payload >> 16)));
                const elem: ir.VecElem = @fromBackingInt(@as(u8, @truncate(inst.payload >> 8)));
                const amt: u8 = @truncate(inst.payload & 0xff);
                if (bs == 64 or (op == .shr_s and elem == .i64) or isHighFp(regs[0]) or isHighFp(regs[1])) {
                    try self.emitRaw(evex.vshiftImm(shiftKindToEvex(op), elemToEvex(elem), evex.VecLen.fromBytes(bs), fpId(regs[0]), fpId(regs[1]), amt));
                    return;
                }
                const use_vex = bs == 32 or self.has_avx;
                const fix: Mir.Inst.Fixes = switch (elem) {
                    .i16 => if (use_vex) .vp_w else .p_w,
                    .i32 => if (use_vex) .vp_d else .p_d,
                    .i64 => if (use_vex) .vp_q else .p_q,
                    else => unreachable,
                };
                const tag: Mir.Inst.Tag = switch (op) {
                    .shl => .sll,
                    .shr_u => .srl,
                    .shr_s => .sra,
                };
                if (use_vex) {
                    try self.asmRRI_u(
                        .{ fix, tag },
                        xtarget.fpRegWidth(regs[0], bs),
                        xtarget.fpRegWidth(regs[1], bs),
                        amt,
                    );
                } else {
                    assert(regs[0] == regs[1]);
                    try self.asmRI_u(.{ fix, tag }, xtarget.fpReg(regs[0]), amt);
                }
            },
            .vshift => {
                const bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                const op: ir.VecShiftOp = @fromBackingInt(@as(u8, @truncate(inst.payload >> 8)));
                const elem: ir.VecElem = @fromBackingInt(@as(u8, @truncate(inst.payload & 0xff)));
                if (bs == 64 or (op == .shr_s and elem == .i64) or isHighFp(regs[0]) or isHighFp(regs[1]) or isHighFp(regs[2])) {
                    try self.emitRaw(evex.vshiftCountRR(shiftKindToEvex(op), elemToEvex(elem), evex.VecLen.fromBytes(bs), fpId(regs[0]), fpId(regs[1]), fpId(regs[2])));
                    return;
                }
                const use_vex = bs == 32 or self.has_avx;
                const fix: Mir.Inst.Fixes = switch (elem) {
                    .i16 => if (use_vex) .vp_w else .p_w,
                    .i32 => if (use_vex) .vp_d else .p_d,
                    .i64 => if (use_vex) .vp_q else .p_q,
                    else => unreachable,
                };
                const tag: Mir.Inst.Tag = switch (op) {
                    .shl => .sll,
                    .shr_u => .srl,
                    .shr_s => .sra,
                };
                if (use_vex) {
                    try self.asmRRR(
                        .{ fix, tag },
                        xtarget.fpRegWidth(regs[0], bs),
                        xtarget.fpRegWidth(regs[1], bs),
                        xtarget.fpReg(regs[2]),
                    );
                } else {
                    assert(regs[0] == regs[1]);
                    try self.asmRR(.{ fix, tag }, xtarget.fpReg(regs[0]), xtarget.fpReg(regs[2]));
                }
            },
            .vshift_var => {
                // AVX2/AVX-512 per-lane variable shifts: `vpsllv/vpsrlv/vpsrav{w,d,q}` (includes `vpsravq`!).
                const bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                const op: ir.VecShiftOp = @fromBackingInt(@as(u8, @truncate(inst.payload >> 8)));
                const elem: ir.VecElem = @fromBackingInt(@as(u8, @truncate(inst.payload & 0xff)));
                const need_evex = bs == 64 or elem == .i16 or (op == .shr_s and elem == .i64) or
                    isHighFp(regs[0]) or isHighFp(regs[1]) or (folded == null and isHighFp(regs[2]));
                if (need_evex) {
                    const vl = evex.VecLen.fromBytes(bs);
                    if (folded) |f| {
                        try self.emitRaw(evex.vshiftVarRM(shiftKindToEvex(op), elemToEvex(elem), vl, fpId(regs[0]), fpId(regs[1]), self.frameEvexMem(f.disp)));
                    } else {
                        try self.emitRaw(evex.vshiftVarRR(shiftKindToEvex(op), elemToEvex(elem), vl, fpId(regs[0]), fpId(regs[1]), fpId(regs[2])));
                    }
                    return;
                }
                const fix: Mir.Inst.Fixes = if (elem == .i32) .vp_d else .vp_q;
                const tag: Mir.Inst.Tag = switch (op) {
                    .shl => .sllv,
                    .shr_u => .srlv,
                    .shr_s => .srav,
                };
                if (folded) |f| {
                    try self.asmRRM(
                        .{ fix, tag },
                        xtarget.fpRegWidth(regs[0], bs),
                        xtarget.fpRegWidth(regs[1], bs),
                        self.frameMem(f.disp, xtarget.memSize(bs)),
                    );
                } else {
                    try self.asmRRR(
                        .{ fix, tag },
                        xtarget.fpRegWidth(regs[0], bs),
                        xtarget.fpRegWidth(regs[1], bs),
                        xtarget.fpRegWidth(regs[2], bs),
                    );
                }
            },
            .vun => {
                const bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                const uop: ir.VecUnOp = @fromBackingInt(@as(u8, @truncate(inst.payload >> 8)));
                const elem: ir.VecElem = @fromBackingInt(@as(u8, @truncate(inst.payload & 0xff)));
                const vl = evex.VecLen.fromBytes(bs);
                const use_evex_reg = bs == 64 or isHighFp(regs[0]) or (folded == null and isHighFp(regs[1]));
                switch (uop) {
                    .popcnt => {
                        if (folded) |f| {
                            try self.emitRaw(evex.vpopcntRM(elemToEvex(elem), vl, fpId(regs[0]), self.frameEvexMem(f.disp)));
                        } else {
                            try self.emitRaw(evex.vpopcntRR(elemToEvex(elem), vl, fpId(regs[0]), fpId(regs[1])));
                        }
                    },
                    .i64_to_f64, .u64_to_f64, .f64_to_i64, .f64_to_u64 => {
                        const cvt_op: evex.VecCvt64Op = switch (uop) {
                            .i64_to_f64 => .i64_to_f64,
                            .u64_to_f64 => .u64_to_f64,
                            .f64_to_i64 => .f64_to_i64,
                            .f64_to_u64 => .f64_to_u64,
                            else => unreachable,
                        };
                        if (folded) |f| {
                            try self.emitRaw(evex.vcvt64RM(cvt_op, vl, fpId(regs[0]), self.frameEvexMem(f.disp)));
                        } else {
                            try self.emitRaw(evex.vcvt64RR(cvt_op, vl, fpId(regs[0]), fpId(regs[1])));
                        }
                    },
                    .ffloor, .fceil, .ftrunc, .fround_even => {
                        const imm: u8 = switch (uop) {
                            .fround_even => 0x8,
                            .ffloor => 0x9,
                            .fceil => 0xA,
                            .ftrunc => 0xB,
                            else => unreachable,
                        };
                        if (use_evex_reg) {
                            if (folded) |f| {
                                try self.emitRaw(evex.vrndscalepRM(elem == .f64, vl, fpId(regs[0]), self.frameEvexMem(f.disp), imm));
                            } else {
                                try self.emitRaw(evex.vrndscalepRR(elem == .f64, vl, fpId(regs[0]), fpId(regs[1]), imm));
                            }
                        } else {
                            const use_vex = bs == 32 or self.has_avx;
                            const dst = xtarget.fpRegWidth(regs[0], bs);
                            const tag: Mir.Inst.FixedTag = if (use_vex)
                                (if (elem == .f32) .{ .v_ps, .round } else .{ .v_pd, .round })
                            else
                                (if (elem == .f32) .{ ._ps, .round } else .{ ._pd, .round });
                            if (folded) |f| {
                                try self.asmRMI_u(tag, dst, self.frameMem(f.disp, xtarget.memSize(bs)), imm);
                            } else {
                                try self.asmRRI_u(tag, dst, xtarget.fpRegWidth(regs[1], bs), imm);
                            }
                        }
                    },
                    else => {
                        if (use_evex_reg or (uop == .abs and elem == .i64)) {
                            const ev_op: evex.PackedUnOp = switch (uop) {
                                .abs => switch (elem) {
                                    .i8 => .abs_i8,
                                    .i16 => .abs_i16,
                                    .i32 => .abs_i32,
                                    .i64 => .abs_i64,
                                    else => unreachable,
                                },
                                .fsqrt => if (elem == .f32) .fsqrt_f32 else .fsqrt_f64,
                                .i32_to_f32 => .i32_to_f32,
                                .f32_to_i32 => .f32_to_i32,
                                else => unreachable,
                            };
                            if (folded) |f| {
                                try self.emitRaw(evex.vpackedUnRM(ev_op, vl, fpId(regs[0]), self.frameEvexMem(f.disp)));
                            } else {
                                try self.emitRaw(evex.vpackedUnRR(ev_op, vl, fpId(regs[0]), fpId(regs[1])));
                            }
                        } else {
                            const use_vex = bs == 32 or self.has_avx;
                            const dst = xtarget.fpRegWidth(regs[0], bs);
                            const tag: Mir.Inst.FixedTag = switch (uop) {
                                .abs => switch (elem) {
                                    .i8 => if (use_vex) .{ .vp_b, .abs } else .{ .p_b, .abs },
                                    .i16 => if (use_vex) .{ .vp_w, .abs } else .{ .p_w, .abs },
                                    .i32 => if (use_vex) .{ .vp_d, .abs } else .{ .p_d, .abs },
                                    else => unreachable,
                                },
                                .fsqrt => if (use_vex)
                                    (if (elem == .f32) .{ .v_ps, .sqrt } else .{ .v_pd, .sqrt })
                                else
                                    (if (elem == .f32) .{ ._ps, .sqrt } else .{ ._pd, .sqrt }),
                                .i32_to_f32 => if (use_vex) .{ .v_ps, .cvtdq2 } else .{ ._ps, .cvtdq2 },
                                .f32_to_i32 => if (use_vex) .{ .v_, .cvttps2dq } else .{ ._, .cvttps2dq },
                                else => unreachable,
                            };
                            if (folded) |f| {
                                try self.asmRM(tag, dst, self.frameMem(f.disp, xtarget.memSize(bs)));
                            } else {
                                try self.asmRR(tag, dst, xtarget.fpRegWidth(regs[1], bs));
                            }
                        }
                    },
                }
            },
            .vpandn => {
                const bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                if (bs == 64 or isHighFp(regs[0]) or isHighFp(regs[1]) or (folded == null and isHighFp(regs[2]))) {
                    const vl = evex.VecLen.fromBytes(bs);
                    if (folded) |f| {
                        try self.emitRaw(evex.vpackedBinRM(.andn_d, vl, fpId(regs[0]), fpId(regs[1]), self.frameEvexMem(f.disp)));
                    } else {
                        try self.emitRaw(evex.vpackedBinRR(.andn_d, vl, fpId(regs[0]), fpId(regs[1]), fpId(regs[2])));
                    }
                    return;
                }
                const use_vex = bs == 32 or self.has_avx;
                if (folded) |f| {
                    assert(use_vex);
                    try self.asmRRM(
                        .{ .vp_, .andn },
                        xtarget.fpRegWidth(regs[0], bs),
                        xtarget.fpRegWidth(regs[1], bs),
                        self.frameMem(f.disp, xtarget.memSize(bs)),
                    );
                } else if (use_vex) {
                    try self.asmRRR(
                        .{ .vp_, .andn },
                        xtarget.fpRegWidth(regs[0], bs),
                        xtarget.fpRegWidth(regs[1], bs),
                        xtarget.fpRegWidth(regs[2], bs),
                    );
                } else {
                    assert(regs[0] == regs[1]);
                    try self.asmRR(.{ .p_, .andn }, xtarget.fpReg(regs[0]), xtarget.fpReg(regs[2]));
                }
            },
            .vpternlog => {
                const bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                const is_64 = ((inst.payload >> 8) & 1) != 0;
                const imm8: u8 = @truncate(inst.payload);
                const vl = evex.VecLen.fromBytes(bs);
                assert(regs[0] == regs[1]);
                if (folded) |f| {
                    assert(f.op_idx == 3);
                    try self.emitRaw(evex.vpternlogRM(is_64, vl, fpId(regs[0]), fpId(regs[2]), self.frameEvexMem(f.disp), imm8));
                } else {
                    try self.emitRaw(evex.vpternlogRR(is_64, vl, fpId(regs[0]), fpId(regs[2]), fpId(regs[3]), imm8));
                }
            },
            .vrotate_imm => {
                const bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                const is_left = ((inst.payload >> 16) & 1) != 0;
                const elem: ir.VecElem = @fromBackingInt(@as(u8, @truncate(inst.payload >> 8)));
                const amt: u8 = @truncate(inst.payload);
                try self.emitRaw(evex.vrotateImm(is_left, elem == .i64, evex.VecLen.fromBytes(bs), fpId(regs[0]), fpId(regs[1]), amt));
            },
            .vrotate_var => {
                const bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                const is_left = ((inst.payload >> 8) & 1) != 0;
                const elem: ir.VecElem = @fromBackingInt(@as(u8, @truncate(inst.payload)));
                const vl = evex.VecLen.fromBytes(bs);
                if (folded) |f| {
                    assert(f.op_idx == 2);
                    try self.emitRaw(evex.vrotateVarRM(is_left, elem == .i64, vl, fpId(regs[0]), fpId(regs[1]), self.frameEvexMem(f.disp)));
                } else {
                    try self.emitRaw(evex.vrotateVarRR(is_left, elem == .i64, vl, fpId(regs[0]), fpId(regs[1]), fpId(regs[2])));
                }
            },
            .vfunnel_imm => {
                const bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                const is_left = ((inst.payload >> 16) & 1) != 0;
                const elem: ir.VecElem = @fromBackingInt(@as(u8, @truncate(inst.payload >> 8)));
                const amt: u8 = @truncate(inst.payload);
                try self.emitRaw(evex.vfunnelImmRR(is_left, elemToEvex(elem), evex.VecLen.fromBytes(bs), fpId(regs[0]), fpId(regs[1]), fpId(regs[2]), amt));
            },
            .vfunnel_var => {
                const bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                const is_left = ((inst.payload >> 8) & 1) != 0;
                const elem: ir.VecElem = @fromBackingInt(@as(u8, @truncate(inst.payload)));
                assert(regs[0] == regs[1]);
                try self.emitRaw(evex.vfunnelVarRR(is_left, elemToEvex(elem), evex.VecLen.fromBytes(bs), fpId(regs[0]), fpId(regs[2]), fpId(regs[3])));
            },
            .vpdp => {
                const bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                const elem: ir.VecElem = @fromBackingInt(@as(u8, @truncate(inst.payload)));
                const is_wssd = elem == .i16;
                const vl = evex.VecLen.fromBytes(bs);
                assert(regs[0] == regs[1]);
                if (folded) |f| {
                    assert(f.op_idx == 3);
                    try self.emitRaw(evex.vpdpRM(is_wssd, vl, fpId(regs[0]), fpId(regs[2]), self.frameEvexMem(f.disp)));
                } else {
                    try self.emitRaw(evex.vpdpRR(is_wssd, vl, fpId(regs[0]), fpId(regs[2]), fpId(regs[3])));
                }
            },
            .vcmp_blend => {
                const bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                const cond_u8: u8 = @truncate(inst.payload >> 9);
                const is_float = ((inst.payload >> 8) & 1) != 0;
                const elem: ir.VecElem = @fromBackingInt(@as(u8, @truncate(inst.payload)));
                const vl = evex.VecLen.fromBytes(bs);
                const ev_elem = elemToEvex(elem);
                if (!is_float) {
                    const spec = icmpToEvexVpcmp(@fromBackingInt(cond_u8));
                    try self.emitRaw(evex.vpcmpToK(ev_elem, spec.is_unsigned, vl, 1, fpId(regs[1]), fpId(regs[2]), spec.imm));
                } else {
                    assert(ev_elem == .e32 or ev_elem == .e64);
                    const fc: ir.FCmpCond = @fromBackingInt(cond_u8);
                    try self.emitRaw(evex.vcmpFpToK(ev_elem == .e64, vl, 1, fpId(regs[1]), fpId(regs[2]), fcmpCondImm(fc)));
                }
                // `ops = [dst, ca, cb, t, f]`; `vblendmRR` selects `true_src` where k1 bit == 1, else `false_src`.
                try self.emitRaw(evex.vblendmRR(is_float, ev_elem, vl, fpId(regs[0]), fpId(regs[4]), fpId(regs[3]), 1));
            },
            .valignr => {
                const bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                const imm: u8 = @truncate(inst.payload);
                if (bs == 64 or isHighFp(regs[0]) or isHighFp(regs[1]) or (folded == null and isHighFp(regs[2]))) {
                    const vl = evex.VecLen.fromBytes(bs);
                    if (folded) |f| {
                        try self.emitRaw(evex.vpalignrRM(vl, fpId(regs[0]), fpId(regs[1]), self.frameEvexMem(f.disp), imm));
                    } else {
                        try self.emitRaw(evex.vpalignrRR(vl, fpId(regs[0]), fpId(regs[1]), fpId(regs[2]), imm));
                    }
                    return;
                }
                const use_vex = bs == 32 or self.has_avx;
                if (folded) |f| {
                    assert(use_vex);
                    try self.asmRRMI_u(
                        .{ .vp_, .alignr },
                        xtarget.fpRegWidth(regs[0], bs),
                        xtarget.fpRegWidth(regs[1], bs),
                        self.frameMem(f.disp, xtarget.memSize(bs)),
                        imm,
                    );
                } else if (use_vex) {
                    try self.asmRRRI_u(
                        .{ .vp_, .alignr },
                        xtarget.fpRegWidth(regs[0], bs),
                        xtarget.fpRegWidth(regs[1], bs),
                        xtarget.fpRegWidth(regs[2], bs),
                        imm,
                    );
                } else {
                    assert(regs[0] == regs[1]);
                    try self.asmRRI_u(.{ .p_, .alignr }, xtarget.fpReg(regs[0]), xtarget.fpReg(regs[2]), imm);
                }
            },
            .vptest_setcc => {
                const src_bs = vfunc.vregInfo(ops[1].vreg).byte_size;
                const ic: ICmpCond = @fromBackingInt(@as(u8, @truncate(inst.payload)));
                const vreg = xtarget.fpRegWidth(regs[1], src_bs);
                const tag: Mir.Inst.FixedTag = if (src_bs == 32 or self.has_avx) .{ .vp_, .@"test" } else .{ .p_, .@"test" };
                try self.asmRR(tag, vreg, vreg);
                const cc: Condition = if (ic == .eq) .z else .nz;
                try self.asmSetcc(cc, xtarget.gpReg(regs[0], 1));
            },
            .crc32 => {
                const dst_bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                const src_bs: u8 = @truncate(inst.payload);
                // x86 `crc32` supports `(r64, rm8)`, `(r64, rm64)`, and `(r32, rm8/16/32)`.
                // For 64-bit accumulators with 2B/4B inputs, `crc32 r32, rm16/32` updates the
                // 32-bit CRC and architecturally zero-extends bits `[63:32]`.
                const dst_r = if (src_bs == 8 or (src_bs == 1 and dst_bs == 8))
                    xtarget.gpReg64(regs[0])
                else
                    xtarget.gpReg(regs[0], 4);
                if (folded) |f| {
                    try self.asmRM(.{ ._, .crc32 }, dst_r, self.frameMem(f.disp, xtarget.memSize(src_bs)));
                } else {
                    try self.asmRR(.{ ._, .crc32 }, dst_r, xtarget.gpReg(regs[2], src_bs));
                }
            },
            .crc32_mem, .crc32_sib => {
                const m = self.isel_res.mem_ops.items[inst.payload];
                const dst_bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                const dst_r = if (m.byte_size == 8 or (m.byte_size == 1 and dst_bs == 8))
                    xtarget.gpReg64(regs[0])
                else
                    xtarget.gpReg(regs[0], 4);
                const msz = xtarget.memSize(m.byte_size);
                const mem: bits.Memory = if (xop == .crc32_sib)
                    if (m.slot != .none) self.stackSibMem(
                        m.slot,
                        xtarget.gpReg64(regs[2]),
                        bits.Memory.Scale.fromFactor(@intCast(m.scale)),
                        m.disp,
                        msz,
                    ) else sibMem(
                        xtarget.gpReg64(regs[2]),
                        xtarget.gpReg64(regs[3]),
                        bits.Memory.Scale.fromFactor(@intCast(m.scale)),
                        m.disp,
                        msz,
                    )
                else if (m.slot != .none)
                    self.frameMem(self.slotDisp(m.slot, m.disp), msz)
                else
                    regMem(xtarget.gpReg64(regs[2]), m.disp, msz);
                try self.asmRM(.{ ._, .crc32 }, dst_r, mem);
            },
            .pclmulqdq => {
                const imm: u8 = @truncate(inst.payload);
                if (folded) |f| {
                    assert(self.has_avx);
                    try self.asmRRMI_u(
                        .{ .vpcl_qdq, .mul },
                        xtarget.fpReg(regs[0]),
                        xtarget.fpReg(regs[1]),
                        self.frameMem(f.disp, .xword),
                        imm,
                    );
                } else if (self.has_avx) {
                    try self.asmRRRI_u(.{ .vpcl_qdq, .mul }, xtarget.fpReg(regs[0]), xtarget.fpReg(regs[1]), xtarget.fpReg(regs[2]), imm);
                } else {
                    assert(regs[0] == regs[1]);
                    try self.asmRRI_u(.{ .pcl_qdq, .mul }, xtarget.fpReg(regs[0]), xtarget.fpReg(regs[2]), imm);
                }
            },
            .aes => {
                const bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                const ae_op: ir.X86AesOp = @fromBackingInt(@as(u8, @truncate(inst.payload & 0xff)));
                const imm: u8 = @truncate(inst.payload >> 8);
                const use_vex = bs == 32 or self.has_avx;
                const fix: Mir.Inst.Fixes = if (use_vex) .v_ else ._;
                const tag: Mir.Inst.Tag = switch (ae_op) {
                    .enc => .aesenc,
                    .enclast => .aesenclast,
                    .dec => .aesdec,
                    .declast => .aesdeclast,
                    .imc => .aesimc,
                    .keygenassist => .aeskeygenassist,
                };
                switch (ae_op) {
                    .enc, .enclast, .dec, .declast => {
                        if (folded) |f| {
                            assert(use_vex);
                            try self.asmRRM(
                                .{ fix, tag },
                                xtarget.fpRegWidth(regs[0], bs),
                                xtarget.fpRegWidth(regs[1], bs),
                                self.frameMem(f.disp, xtarget.memSize(bs)),
                            );
                        } else if (use_vex) {
                            try self.asmRRR(
                                .{ fix, tag },
                                xtarget.fpRegWidth(regs[0], bs),
                                xtarget.fpRegWidth(regs[1], bs),
                                xtarget.fpRegWidth(regs[2], bs),
                            );
                        } else {
                            assert(regs[0] == regs[1]);
                            try self.asmRR(.{ fix, tag }, xtarget.fpReg(regs[0]), xtarget.fpReg(regs[2]));
                        }
                    },
                    .imc => {
                        if (folded) |f| {
                            try self.asmRM(.{ fix, tag }, xtarget.fpReg(regs[0]), self.frameMem(f.disp, .xword));
                        } else {
                            try self.asmRR(.{ fix, tag }, xtarget.fpReg(regs[0]), xtarget.fpReg(regs[1]));
                        }
                    },
                    .keygenassist => {
                        if (folded) |f| {
                            try self.asmRMI_u(.{ fix, tag }, xtarget.fpReg(regs[0]), self.frameMem(f.disp, .xword), imm);
                        } else {
                            try self.asmRRI_u(.{ fix, tag }, xtarget.fpReg(regs[0]), xtarget.fpReg(regs[1]), imm);
                        }
                    },
                }
            },
            .sha256 => {
                const sh_op: ir.X86Sha256Op = @fromBackingInt(@as(u8, @truncate(inst.payload)));
                assert(regs[0] == regs[1]);
                const dst_x = xtarget.fpReg(regs[0]);
                const b_x = xtarget.fpReg(regs[2]);
                switch (sh_op) {
                    .msg1 => try self.asmRR(.{ ._1, .sha256msg }, dst_x, b_x),
                    .msg2 => try self.asmRR(.{ ._2, .sha256msg }, dst_x, b_x),
                    .rnds2 => {
                        assert(regs[3] == xtarget.fp.xmm0);
                        try self.asmRR(.{ ._2, .sha256rnds }, dst_x, b_x);
                    },
                }
            },
            .vstore_trunc_mem, .vstore_trunc_sib => {
                // Bit-exact truncating pack + store using only dedicated scratch `xmm15`/`ymm15`
                // (leaving the source vector register untouched and requiring zero memory constants).
                // Pre-masking lanes into signed/unsigned non-saturating ranges guarantees `packssdw` /
                // `vpackusdw` / `packuswb` act as pure modular truncation for all 2^W input values.
                const vt = self.isel_res.vstore_trunc_ops.items[inst.payload];
                const val_bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                const use_vex = val_bs == 32 or self.has_avx;
                const msz = xtarget.memSize(vt.mem.byte_size);
                const mem: bits.Memory = if (xop == .vstore_trunc_sib)
                    if (vt.mem.slot != .none) self.stackSibMem(
                        vt.mem.slot,
                        xtarget.gpReg64(regs[1]),
                        bits.Memory.Scale.fromFactor(@intCast(vt.mem.scale)),
                        vt.mem.disp,
                        msz,
                    ) else sibMem(
                        xtarget.gpReg64(regs[1]),
                        xtarget.gpReg64(regs[2]),
                        bits.Memory.Scale.fromFactor(@intCast(vt.mem.scale)),
                        vt.mem.disp,
                        msz,
                    )
                else if (vt.mem.slot != .none)
                    self.frameMem(self.slotDisp(vt.mem.slot, vt.mem.disp), msz)
                else
                    regMem(xtarget.gpReg64(regs[1]), vt.mem.disp, msz);

                const use_evex_trunc = self.has_avx512f and (val_bs == 64 or self.has_avx512vl) and
                    (!(vt.src_elem == .i16 and vt.dst_elem == .i8) or self.has_avx512bw);
                if (use_evex_trunc) {
                    // AVX-512 native 1-instruction narrowing store (`vpmovdb`/`vpmovdw`/`vpmovwb`/`vpmovqd`).
                    try self.emitRaw(evex.vpmovTruncStore(
                        elemToEvex(vt.src_elem),
                        elemToEvex(vt.dst_elem),
                        evex.VecLen.fromBytes(val_bs),
                        memToEvexAddr(mem),
                        fpId(regs[0]),
                    ));
                } else if (val_bs == 32) {
                    const src_y = xtarget.fpRegWidth(regs[0], 32);
                    if (vt.has_mask) {
                        const mask_y = xtarget.fpRegWidth(regs[regs.len - 1], 32);
                        try self.asmRRR(.{ .vp_b, .shuf }, .ymm15, src_y, mask_y);
                        try self.asmRRI_u(.{ .v_q, .perm }, .ymm15, .ymm15, 0xD8);
                        if (vt.src_elem == .i32 and vt.dst_elem == .i8) {
                            try self.asmRRI_u(.{ .vp_d, .shuf }, .xmm15, .xmm15, 0x08);
                            try self.asmMR(.{ .v_q, .mov }, mem, .xmm15);
                        } else {
                            // `i16 -> i8` (16B) and `i32 -> i16` (16B): `vpermq 0xD8` already packed all 16 bytes into `xmm15`!
                            try self.asmMR(.{ .v_dqu, .mov }, mem, .xmm15);
                        }
                    } else if (vt.src_elem == .i32 and vt.dst_elem == .i8) {
                        // 8 x i32 -> 8 x u8 (8B store via `vmovq [mem], xmm15`).
                        try self.asmRRI_u(.{ .vp_d, .sll }, .ymm15, src_y, 24);
                        try self.asmRRI_u(.{ .vp_d, .srl }, .ymm15, .ymm15, 24);
                        try self.asmRRR(.{ .vp_w, .ackusd }, .ymm15, .ymm15, .ymm15);
                        try self.asmRRI_u(.{ .v_q, .perm }, .ymm15, .ymm15, 0xD8);
                        try self.asmRRR(.{ .vp_b, .ackusw }, .xmm15, .xmm15, .xmm15);
                        try self.asmMR(.{ .v_q, .mov }, mem, .xmm15);
                    } else if (vt.src_elem == .i32 and vt.dst_elem == .i16) {
                        // 8 x i32 -> 8 x u16 (16B store via `vmovdqu [mem], xmm15`).
                        try self.asmRRI_u(.{ .vp_d, .sll }, .ymm15, src_y, 16);
                        try self.asmRRI_u(.{ .vp_d, .srl }, .ymm15, .ymm15, 16);
                        try self.asmRRR(.{ .vp_w, .ackusd }, .ymm15, .ymm15, .ymm15);
                        try self.asmRRI_u(.{ .v_q, .perm }, .ymm15, .ymm15, 0xD8);
                        try self.asmMR(.{ .v_dqu, .mov }, mem, .xmm15);
                    } else if (vt.src_elem == .i16 and vt.dst_elem == .i8) {
                        // 16 x i16 -> 16 x u8 (16B store via `vmovdqu [mem], xmm15`).
                        try self.asmRRI_u(.{ .vp_w, .sll }, .ymm15, src_y, 8);
                        try self.asmRRI_u(.{ .vp_w, .srl }, .ymm15, .ymm15, 8);
                        try self.asmRRR(.{ .vp_b, .ackusw }, .ymm15, .ymm15, .ymm15);
                        try self.asmRRI_u(.{ .v_q, .perm }, .ymm15, .ymm15, 0xD8);
                        try self.asmMR(.{ .v_dqu, .mov }, mem, .xmm15);
                    } else if (vt.src_elem == .i64 and vt.dst_elem == .i32) {
                        // 4 x i64 -> 4 x i32 (16B store via `vmovdqu [mem], xmm15`).
                        try self.asmRRI_u(.{ .vp_d, .shuf }, .ymm15, src_y, 0x08);
                        try self.asmRRI_u(.{ .v_q, .perm }, .ymm15, .ymm15, 0xD8);
                        try self.asmMR(.{ .v_dqu, .mov }, mem, .xmm15);
                    } else unreachable;
                } else {
                    const src_x = xtarget.fpReg(regs[0]);
                    if (vt.has_mask) {
                        const mask_x = xtarget.fpReg(regs[regs.len - 1]);
                        if (use_vex) {
                            try self.asmRRR(.{ .vp_b, .shuf }, .xmm15, src_x, mask_x);
                            const st_tag: Mir.Inst.FixedTag = if (vt.src_elem == .i32 and vt.dst_elem == .i8) .{ .v_d, .mov } else .{ .v_q, .mov };
                            try self.asmMR(st_tag, mem, .xmm15);
                        } else {
                            try self.asmRR(.{ ._dqa, .mov }, .xmm15, src_x);
                            try self.asmRR(.{ .p_b, .shuf }, .xmm15, mask_x);
                            const st_tag: Mir.Inst.FixedTag = if (vt.src_elem == .i32 and vt.dst_elem == .i8) .{ ._d, .mov } else .{ ._q, .mov };
                            try self.asmMR(st_tag, mem, .xmm15);
                        }
                    } else if (vt.src_elem == .i32 and vt.dst_elem == .i8) {
                        // 4 x i32 -> 4 x u8 (4B store via `[v]movd [mem], xmm15`).
                        if (use_vex) {
                            // 3-addr `vpshufb xmm15, src_x, xmm15` needs only a 32-bit immediate
                            // mask (`0x0c080400`) and cuts the serial chain from 4c -> 1c!
                            try self.asmRI_u(.{ ._, .mov }, .r10d, 0x0c08_0400);
                            try self.asmRR(.{ .v_d, .mov }, .xmm15, .r10d);
                            try self.asmRRR(.{ .vp_b, .shuf }, .xmm15, src_x, .xmm15);
                            try self.asmMR(.{ .v_d, .mov }, mem, .xmm15);
                        } else {
                            try self.asmRR(.{ ._dqa, .mov }, .xmm15, src_x);
                            try self.asmRI_u(.{ .p_d, .sll }, .xmm15, 24);
                            try self.asmRI_u(.{ .p_d, .srl }, .xmm15, 24);
                            try self.asmRR(.{ .p_w, .ackssd }, .xmm15, .xmm15);
                            try self.asmRR(.{ .p_b, .ackusw }, .xmm15, .xmm15);
                            try self.asmMR(.{ ._d, .mov }, mem, .xmm15);
                        }
                    } else if (vt.src_elem == .i32 and vt.dst_elem == .i16) {
                        // 4 x i32 -> 4 x i16 (8B store via `[v]movq [mem], xmm15`).
                        // Sign-extending low 16 bits into `[-32768, 32767]` makes SSE2 `packssdw`
                        // exact without saturation and without requiring SSE4.1 `packusdw`.
                        if (use_vex) {
                            try self.asmRRI_u(.{ .vp_d, .sll }, .xmm15, src_x, 16);
                            try self.asmRRI_u(.{ .vp_d, .sra }, .xmm15, .xmm15, 16);
                            try self.asmRRR(.{ .vp_w, .ackssd }, .xmm15, .xmm15, .xmm15);
                            try self.asmMR(.{ .v_q, .mov }, mem, .xmm15);
                        } else {
                            try self.asmRR(.{ ._dqa, .mov }, .xmm15, src_x);
                            try self.asmRI_u(.{ .p_d, .sll }, .xmm15, 16);
                            try self.asmRI_u(.{ .p_d, .sra }, .xmm15, 16);
                            try self.asmRR(.{ .p_w, .ackssd }, .xmm15, .xmm15);
                            try self.asmMR(.{ ._q, .mov }, mem, .xmm15);
                        }
                    } else if (vt.src_elem == .i16 and vt.dst_elem == .i8) {
                        // 8 x i16 -> 8 x u8 (8B store via `[v]movq [mem], xmm15`).
                        if (use_vex) {
                            try self.asmRRI_u(.{ .vp_w, .sll }, .xmm15, src_x, 8);
                            try self.asmRRI_u(.{ .vp_w, .srl }, .xmm15, .xmm15, 8);
                            try self.asmRRR(.{ .vp_b, .ackusw }, .xmm15, .xmm15, .xmm15);
                            try self.asmMR(.{ .v_q, .mov }, mem, .xmm15);
                        } else {
                            try self.asmRR(.{ ._dqa, .mov }, .xmm15, src_x);
                            try self.asmRI_u(.{ .p_w, .sll }, .xmm15, 8);
                            try self.asmRI_u(.{ .p_w, .srl }, .xmm15, 8);
                            try self.asmRR(.{ .p_b, .ackusw }, .xmm15, .xmm15);
                            try self.asmMR(.{ ._q, .mov }, mem, .xmm15);
                        }
                    } else if (vt.src_elem == .i64 and vt.dst_elem == .i32) {
                        // 2 x i64 -> 2 x i32 (8B store via `[v]movq [mem], xmm15`).
                        if (use_vex) {
                            try self.asmRRI_u(.{ .vp_d, .shuf }, .xmm15, src_x, 0x08);
                            try self.asmMR(.{ .v_q, .mov }, mem, .xmm15);
                        } else {
                            try self.asmRRI_u(.{ .p_d, .shuf }, .xmm15, src_x, 0x08);
                            try self.asmMR(.{ ._q, .mov }, mem, .xmm15);
                        }
                    } else unreachable;
                }
            },
            .vrev => {
                // Full-width register-only lane reversal (zero memory constants, SSE2/AVX/AVX2).
                // When a pre-materialized `[v]pshufb` mask is supplied (`ops.len == 3`, hoisted
                // out of loops by `mach_licm`), `.i8` and `.i16` shrink to 1 insn on v128
                // (`[v]pshufb`) or 2 insns on v256 (`vpshufb` + `vperm2i128`) with zero `xmm15` clobber.
                const bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                const elem: ir.VecElem = @fromBackingInt(@as(u8, @truncate(inst.payload)));
                const use_vex = bs == 32 or self.has_avx;
                if (ops.len == 3) {
                    if (bs == 32) {
                        const dst_y = xtarget.fpRegWidth(regs[0], 32);
                        const src_y = xtarget.fpRegWidth(regs[1], 32);
                        const mask_y = xtarget.fpRegWidth(regs[2], 32);
                        try self.asmRRR(.{ .vp_b, .shuf }, dst_y, src_y, mask_y);
                        try self.asmRRRI_u(.{ .v_i128, .perm2 }, dst_y, dst_y, dst_y, 0x01);
                    } else if (use_vex) {
                        try self.asmRRR(.{ .vp_b, .shuf }, xtarget.fpReg(regs[0]), xtarget.fpReg(regs[1]), xtarget.fpReg(regs[2]));
                    } else {
                        assert(regs[0] == regs[1]);
                        try self.asmRR(.{ .p_b, .shuf }, xtarget.fpReg(regs[0]), xtarget.fpReg(regs[2]));
                    }
                } else if (bs == 32) {
                    const dst_y = xtarget.fpRegWidth(regs[0], 32);
                    const src_y = xtarget.fpRegWidth(regs[1], 32);
                    switch (elem) {
                        .f32 => {
                            try self.asmRRI_u(.{ .v_ps, .permil }, dst_y, src_y, 0x1B);
                            try self.asmRRRI_u(.{ .v_f128, .perm2 }, dst_y, dst_y, dst_y, 0x01);
                        },
                        .i32 => {
                            try self.asmRRI_u(.{ .vp_d, .shuf }, dst_y, src_y, 0x1B);
                            try self.asmRRRI_u(.{ .v_i128, .perm2 }, dst_y, dst_y, dst_y, 0x01);
                        },
                        .f64 => try self.asmRRI_u(.{ .v_pd, .perm }, dst_y, src_y, 0x1B),
                        .i64 => try self.asmRRI_u(.{ .v_q, .perm }, dst_y, src_y, 0x1B),
                        .i16 => {
                            try self.asmRRI_u(.{ .vp_w, .shufl }, dst_y, src_y, 0x1B);
                            try self.asmRRI_u(.{ .vp_w, .shufh }, dst_y, dst_y, 0x1B);
                            try self.asmRRI_u(.{ .v_q, .perm }, dst_y, dst_y, 0x1B);
                        },
                        .i8 => {
                            try self.asmRRI_u(.{ .vp_w, .shufl }, dst_y, src_y, 0x1B);
                            try self.asmRRI_u(.{ .vp_w, .shufh }, dst_y, dst_y, 0x1B);
                            try self.asmRRI_u(.{ .v_q, .perm }, dst_y, dst_y, 0x1B);
                            try self.asmRRI_u(.{ .vp_w, .sll }, .ymm15, dst_y, 8);
                            try self.asmRRI_u(.{ .vp_w, .srl }, dst_y, dst_y, 8);
                            try self.asmRRR(.{ .vp_, .@"or" }, dst_y, dst_y, .ymm15);
                        },
                    }
                } else if (use_vex) {
                    const dst_x = xtarget.fpReg(regs[0]);
                    const src_x = xtarget.fpReg(regs[1]);
                    switch (elem) {
                        .f32 => try self.asmRRRI_u(.{ .v_ps, .shuf }, dst_x, src_x, src_x, 0x1B),
                        .f64 => try self.asmRRRI_u(.{ .v_pd, .shuf }, dst_x, src_x, src_x, 0x01),
                        .i32 => try self.asmRRI_u(.{ .vp_d, .shuf }, dst_x, src_x, 0x1B),
                        .i64 => try self.asmRRI_u(.{ .vp_d, .shuf }, dst_x, src_x, 0x4E),
                        .i16 => {
                            try self.asmRRI_u(.{ .vp_w, .shufl }, dst_x, src_x, 0x1B);
                            try self.asmRRI_u(.{ .vp_w, .shufh }, dst_x, dst_x, 0x1B);
                            try self.asmRRI_u(.{ .vp_d, .shuf }, dst_x, dst_x, 0x4E);
                        },
                        .i8 => {
                            try self.asmRRI_u(.{ .vp_w, .shufl }, dst_x, src_x, 0x1B);
                            try self.asmRRI_u(.{ .vp_w, .shufh }, dst_x, dst_x, 0x1B);
                            try self.asmRRI_u(.{ .vp_d, .shuf }, dst_x, dst_x, 0x4E);
                            try self.asmRRI_u(.{ .vp_w, .sll }, .xmm15, dst_x, 8);
                            try self.asmRRI_u(.{ .vp_w, .srl }, dst_x, dst_x, 8);
                            try self.asmRRR(.{ .vp_, .@"or" }, dst_x, dst_x, .xmm15);
                        },
                    }
                } else {
                    assert(regs[0] == regs[1]);
                    const dst_x = xtarget.fpReg(regs[0]);
                    switch (elem) {
                        .f32 => try self.asmRRI_u(.{ ._ps, .shuf }, dst_x, dst_x, 0x1B),
                        .f64 => try self.asmRRI_u(.{ ._pd, .shuf }, dst_x, dst_x, 0x01),
                        .i32 => try self.asmRRI_u(.{ .p_d, .shuf }, dst_x, dst_x, 0x1B),
                        .i64 => try self.asmRRI_u(.{ .p_d, .shuf }, dst_x, dst_x, 0x4E),
                        .i16 => {
                            try self.asmRRI_u(.{ .p_w, .shufl }, dst_x, dst_x, 0x1B);
                            try self.asmRRI_u(.{ .p_w, .shufh }, dst_x, dst_x, 0x1B);
                            try self.asmRRI_u(.{ .p_d, .shuf }, dst_x, dst_x, 0x4E);
                        },
                        .i8 => {
                            try self.asmRRI_u(.{ .p_w, .shufl }, dst_x, dst_x, 0x1B);
                            try self.asmRRI_u(.{ .p_w, .shufh }, dst_x, dst_x, 0x1B);
                            try self.asmRRI_u(.{ .p_d, .shuf }, dst_x, dst_x, 0x4E);
                            try self.asmRR(.{ ._dqa, .mov }, .xmm15, dst_x);
                            try self.asmRI_u(.{ .p_w, .sll }, .xmm15, 8);
                            try self.asmRI_u(.{ .p_w, .srl }, dst_x, 8);
                            try self.asmRR(.{ .p_, .@"or" }, dst_x, .xmm15);
                        },
                    }
                }
            },
            .vinterleave_lo, .vinterleave_hi => {
                // Full-width register-only lane interleaving (zero memory constants, SSE2/AVX/AVX2).
                // On AVX2 `v256`, `vpunpckl*`/`vpunpckh*` operate in-lane within each 128-bit half;
                // computing `A = vpunpckl(a, b)` into scratch `ymm15` first (leaving `a` and `b`
                // intact even when `dst == a` or `dst == b`), then `B = vpunpckh(a, b)` into `dst`,
                // then `vperm2{i,f}128(ymm15, dst, 0x20 / 0x31)` produces true full-register
                // interleaved lower/upper halves without any register aliasing hazard.
                const bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                const elem: ir.VecElem = @fromBackingInt(@as(u8, @truncate(inst.payload)));
                const is_lo = xop == .vinterleave_lo;
                const use_vex = bs == 32 or self.has_avx;
                if (bs == 32) {
                    const dst_y = xtarget.fpRegWidth(regs[0], 32);
                    const a_y = xtarget.fpRegWidth(regs[1], 32);
                    const b_y = xtarget.fpRegWidth(regs[2], 32);
                    const perm_imm: u8 = if (is_lo) 0x20 else 0x31;
                    switch (elem) {
                        .i8 => {
                            try self.asmRRR(.{ .vp_, .unpcklbw }, .ymm15, a_y, b_y);
                            try self.asmRRR(.{ .vp_, .unpckhbw }, dst_y, a_y, b_y);
                            try self.asmRRRI_u(.{ .v_i128, .perm2 }, dst_y, .ymm15, dst_y, perm_imm);
                        },
                        .i16 => {
                            try self.asmRRR(.{ .vp_, .unpcklwd }, .ymm15, a_y, b_y);
                            try self.asmRRR(.{ .vp_, .unpckhwd }, dst_y, a_y, b_y);
                            try self.asmRRRI_u(.{ .v_i128, .perm2 }, dst_y, .ymm15, dst_y, perm_imm);
                        },
                        .i32 => {
                            try self.asmRRR(.{ .vp_, .unpckldq }, .ymm15, a_y, b_y);
                            try self.asmRRR(.{ .vp_, .unpckhdq }, dst_y, a_y, b_y);
                            try self.asmRRRI_u(.{ .v_i128, .perm2 }, dst_y, .ymm15, dst_y, perm_imm);
                        },
                        .i64 => {
                            try self.asmRRR(.{ .vp_, .unpcklqdq }, .ymm15, a_y, b_y);
                            try self.asmRRR(.{ .vp_, .unpckhqdq }, dst_y, a_y, b_y);
                            try self.asmRRRI_u(.{ .v_i128, .perm2 }, dst_y, .ymm15, dst_y, perm_imm);
                        },
                        .f32 => {
                            try self.asmRRR(.{ .v_ps, .unpckl }, .ymm15, a_y, b_y);
                            try self.asmRRR(.{ .v_ps, .unpckh }, dst_y, a_y, b_y);
                            try self.asmRRRI_u(.{ .v_f128, .perm2 }, dst_y, .ymm15, dst_y, perm_imm);
                        },
                        .f64 => {
                            try self.asmRRR(.{ .v_pd, .unpckl }, .ymm15, a_y, b_y);
                            try self.asmRRR(.{ .v_pd, .unpckh }, dst_y, a_y, b_y);
                            try self.asmRRRI_u(.{ .v_f128, .perm2 }, dst_y, .ymm15, dst_y, perm_imm);
                        },
                    }
                } else if (use_vex) {
                    const dst_x = xtarget.fpReg(regs[0]);
                    const a_x = xtarget.fpReg(regs[1]);
                    const b_x = xtarget.fpReg(regs[2]);
                    if (is_lo) {
                        switch (elem) {
                            .i8 => try self.asmRRR(.{ .vp_, .unpcklbw }, dst_x, a_x, b_x),
                            .i16 => try self.asmRRR(.{ .vp_, .unpcklwd }, dst_x, a_x, b_x),
                            .i32 => try self.asmRRR(.{ .vp_, .unpckldq }, dst_x, a_x, b_x),
                            .i64 => try self.asmRRR(.{ .vp_, .unpcklqdq }, dst_x, a_x, b_x),
                            .f32 => try self.asmRRR(.{ .v_ps, .unpckl }, dst_x, a_x, b_x),
                            .f64 => try self.asmRRR(.{ .v_pd, .unpckl }, dst_x, a_x, b_x),
                        }
                    } else {
                        switch (elem) {
                            .i8 => try self.asmRRR(.{ .vp_, .unpckhbw }, dst_x, a_x, b_x),
                            .i16 => try self.asmRRR(.{ .vp_, .unpckhwd }, dst_x, a_x, b_x),
                            .i32 => try self.asmRRR(.{ .vp_, .unpckhdq }, dst_x, a_x, b_x),
                            .i64 => try self.asmRRR(.{ .vp_, .unpckhqdq }, dst_x, a_x, b_x),
                            .f32 => try self.asmRRR(.{ .v_ps, .unpckh }, dst_x, a_x, b_x),
                            .f64 => try self.asmRRR(.{ .v_pd, .unpckh }, dst_x, a_x, b_x),
                        }
                    }
                } else {
                    assert(regs[0] == regs[1]);
                    const dst_x = xtarget.fpReg(regs[0]);
                    const b_x = xtarget.fpReg(regs[2]);
                    if (is_lo) {
                        switch (elem) {
                            .i8 => try self.asmRR(.{ .p_, .unpcklbw }, dst_x, b_x),
                            .i16 => try self.asmRR(.{ .p_, .unpcklwd }, dst_x, b_x),
                            .i32 => try self.asmRR(.{ .p_, .unpckldq }, dst_x, b_x),
                            .i64 => try self.asmRR(.{ .p_, .unpcklqdq }, dst_x, b_x),
                            .f32 => try self.asmRR(.{ ._ps, .unpckl }, dst_x, b_x),
                            .f64 => try self.asmRR(.{ ._pd, .unpckl }, dst_x, b_x),
                        }
                    } else {
                        switch (elem) {
                            .i8 => try self.asmRR(.{ .p_, .unpckhbw }, dst_x, b_x),
                            .i16 => try self.asmRR(.{ .p_, .unpckhwd }, dst_x, b_x),
                            .i32 => try self.asmRR(.{ .p_, .unpckhdq }, dst_x, b_x),
                            .i64 => try self.asmRR(.{ .p_, .unpckhqdq }, dst_x, b_x),
                            .f32 => try self.asmRR(.{ ._ps, .unpckh }, dst_x, b_x),
                            .f64 => try self.asmRR(.{ ._pd, .unpckh }, dst_x, b_x),
                        }
                    }
                }
            },
            .icmp => {
                const c = self.isel_res.cmp_ops.items[inst.payload];
                var eff_cond = c.icond;
                if (folded) |f| {
                    const mem = self.frameMem(f.disp, xtarget.memSize(c.byte_size));
                    if (f.op_idx == 2) {
                        // `cmp lhs_reg, [frame+disp]` -> computes `lhs - rhs` (exact flags!).
                        try self.asmRM(.{ ._, .cmp }, xtarget.gpReg(regs[1], c.byte_size), mem);
                    } else {
                        assert(f.op_idx == 1);
                        // `cmp [frame+disp], rhs_reg` -> computes `lhs - rhs` (exact flags!).
                        try self.asmMR(.{ ._, .cmp }, mem, xtarget.gpReg(regs[2], c.byte_size));
                    }
                } else {
                    const lhs_r = xtarget.gpReg(regs[1], c.byte_size);
                    const rhs_r = xtarget.gpReg(regs[2], c.byte_size);
                    if (self.last_cmp.matchRR(lhs_r, rhs_r, c.icond)) |reused| {
                        eff_cond = reused;
                    } else {
                        try self.asmRR(.{ ._, .cmp }, lhs_r, rhs_r);
                    }
                }
                try self.asmSetcc(icmpToCond(eff_cond), xtarget.gpReg(regs[0], 1));
            },
            .icmp_imm => {
                const c = self.isel_res.cmp_ops.items[inst.payload];
                const cc = if (folded) |f| blk: {
                    try self.asmMI_s(.{ ._, .cmp }, self.frameMem(f.disp, xtarget.memSize(c.byte_size)), c.imm32);
                    break :blk icmpToCond(c.icond);
                } else blk: {
                    const lhs_r = xtarget.gpReg(regs[1], c.byte_size);
                    if (self.last_cmp.matchRI(lhs_r, c.imm32, c.icond)) {
                        break :blk icmpToCond(c.icond);
                    }
                    break :blk try self.emitICmpImmCond(c, regs[1]);
                };
                try self.asmSetcc(cc, xtarget.gpReg(regs[0], 1));
            },
            .test_imm_setcc => {
                const c = self.isel_res.cmp_ops.items[inst.payload];
                const cc = try self.emitTestImmCond(c, regs[1]);
                try self.asmSetcc(cc, xtarget.gpReg(regs[0], 1));
            },
            .fcmp => {
                const c = self.isel_res.cmp_ops.items[inst.payload];
                const cc = if (folded) |f|
                    try self.emitUcomiFolded(c.byte_size, c.fcond, regs[1], regs[2], f.op_idx == 1, f.disp)
                else
                    try self.emitUcomi(c.byte_size, c.fcond, regs[1], regs[2]);
                try self.asmSetcc(cc, xtarget.gpReg(regs[0], 1));
            },
            .select_gp => {
                const bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                const op_bs: u8 = if (bs == 1) 4 else bs;
                if (folded != null and folded.?.op_idx == 1) {
                    try self.asmMI_s(.{ ._, .cmp }, self.frameMem(folded.?.disp, .byte), 0);
                } else {
                    const c8 = xtarget.gpReg(regs[1], 1);
                    if (!self.last_cmp.matchRI(c8, 0, .ne)) {
                        try self.asmRR(.{ ._, .@"test" }, c8, c8);
                    }
                }
                if (folded != null and folded.?.op_idx == 2) {
                    try self.asmCmovccRM(.nz, xtarget.gpReg(regs[0], op_bs), self.frameMem(folded.?.disp, xtarget.memSize(op_bs)));
                } else {
                    try self.asmCmovcc(.nz, xtarget.gpReg(regs[0], op_bs), xtarget.gpReg(regs[2], op_bs));
                }
            },
            .cmp_select_gp => {
                const bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                const op_bs: u8 = if (bs == 1) 4 else bs;
                const c = self.isel_res.cmp_ops.items[inst.payload];
                var eff_cond = c.icond;
                if (folded != null and folded.?.op_idx == 4) {
                    try self.asmRM(.{ ._, .cmp }, xtarget.gpReg(regs[3], c.byte_size), self.frameMem(folded.?.disp, xtarget.memSize(c.byte_size)));
                } else if (folded != null and folded.?.op_idx == 3) {
                    try self.asmMR(.{ ._, .cmp }, self.frameMem(folded.?.disp, xtarget.memSize(c.byte_size)), xtarget.gpReg(regs[4], c.byte_size));
                } else {
                    const lhs_r = xtarget.gpReg(regs[3], c.byte_size);
                    const rhs_r = xtarget.gpReg(regs[4], c.byte_size);
                    if (self.last_cmp.matchRR(lhs_r, rhs_r, c.icond)) |reused| {
                        eff_cond = reused;
                    } else {
                        try self.asmRR(.{ ._, .cmp }, lhs_r, rhs_r);
                    }
                }
                if (folded != null and folded.?.op_idx == 1) {
                    try self.asmCmovccRM(icmpToCond(eff_cond), xtarget.gpReg(regs[0], op_bs), self.frameMem(folded.?.disp, xtarget.memSize(op_bs)));
                } else {
                    try self.asmCmovcc(icmpToCond(eff_cond), xtarget.gpReg(regs[0], op_bs), xtarget.gpReg(regs[1], op_bs));
                }
            },
            .cmp_imm_select_gp => {
                const bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                const op_bs: u8 = if (bs == 1) 4 else bs;
                const c = self.isel_res.cmp_ops.items[inst.payload];
                const cc = if (folded != null and folded.?.op_idx == 3) blk: {
                    try self.asmMI_s(.{ ._, .cmp }, self.frameMem(folded.?.disp, xtarget.memSize(c.byte_size)), c.imm32);
                    break :blk icmpToCond(c.icond);
                } else blk: {
                    const lhs_r = xtarget.gpReg(regs[3], c.byte_size);
                    if (self.last_cmp.matchRI(lhs_r, c.imm32, c.icond)) {
                        break :blk icmpToCond(c.icond);
                    }
                    break :blk try self.emitICmpImmCond(c, regs[3]);
                };
                if (folded != null and folded.?.op_idx == 1) {
                    try self.asmCmovccRM(cc, xtarget.gpReg(regs[0], op_bs), self.frameMem(folded.?.disp, xtarget.memSize(op_bs)));
                } else {
                    try self.asmCmovcc(cc, xtarget.gpReg(regs[0], op_bs), xtarget.gpReg(regs[1], op_bs));
                }
            },
            .test_imm_select_gp => {
                const bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                const op_bs: u8 = if (bs == 1) 4 else bs;
                const c = self.isel_res.cmp_ops.items[inst.payload];
                const cc = try self.emitTestImmCond(c, regs[3]);
                if (folded != null and folded.?.op_idx == 1) {
                    try self.asmCmovccRM(cc, xtarget.gpReg(regs[0], op_bs), self.frameMem(folded.?.disp, xtarget.memSize(op_bs)));
                } else {
                    try self.asmCmovcc(cc, xtarget.gpReg(regs[0], op_bs), xtarget.gpReg(regs[1], op_bs));
                }
            },
            .select_fp => {
                const bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                const c8 = xtarget.gpReg(regs[1], 1);
                if (!self.last_cmp.matchRI(c8, 0, .ne)) {
                    try self.asmRR(.{ ._, .@"test" }, c8, c8);
                }
                const skip_idx = try self.asmJccPlaceholder(.nz);
                if (bs == 64 or isHighFp(regs[0]) or isHighFp(regs[3])) {
                    try self.emitRaw(evex.vmovdqaRR(false, evex.VecLen.fromBytes(bs), fpId(regs[0]), fpId(regs[3])));
                } else if (bs == 32) {
                    try self.asmRR(.{ .v_dqa, .mov }, xtarget.fpReg256(regs[0]), xtarget.fpReg256(regs[3]));
                } else if (self.has_avx) {
                    try self.asmRR(.{ .v_dqa, .mov }, xtarget.fpReg(regs[0]), xtarget.fpReg(regs[3]));
                } else if (bs == 16) {
                    try self.asmRR(.{ ._dqa, .mov }, xtarget.fpReg(regs[0]), xtarget.fpReg(regs[3]));
                } else {
                    const tag: Mir.Inst.FixedTag = if (bs == 4) .{ ._ss, .mov } else .{ ._sd, .mov };
                    try self.asmRR(tag, xtarget.fpReg(regs[0]), xtarget.fpReg(regs[3]));
                }
                const end_idx: Mir.Inst.Index = @intCast(self.insts.len);
                self.cur_block_mir_start = end_idx;
                self.last_cmp.clear();
                self.max_internal_jmp_target = @max(self.max_internal_jmp_target, end_idx);
                self.insts.items(.data)[skip_idx].inst.inst = end_idx;
            },
            .call_nav => {
                try self.emitVzeroupperBeforeCall(vfunc, ops);
                const call_op = self.isel_res.call_navs.items[inst.payload];
                if (call_op.sysv_varargs_fp_count.count()) |fp_n| {
                    try self.emitSysVVarArgsAl(fp_n);
                }
                const nav: InternPool.Nav.Index = @fromBackingInt(call_op.nav_id);
                _ = try self.addInst(.{
                    .tag = .call,
                    .ops = .nav,
                    .data = .{ .nav = .{ .index = nav, .off = 0 } },
                });
            },
            .call_extern_sym => {
                try self.emitVzeroupperBeforeCall(vfunc, ops);
                const sym_name = self.ssa_func.extern_syms.items[inst.payload];
                const start: u32 = @intCast(self.string_bytes.items.len);
                try self.string_bytes.ensureUnusedCapacity(self.gpa, sym_name.len + 1);
                self.string_bytes.appendSliceAssumeCapacity(sym_name);
                self.string_bytes.appendAssumeCapacity(0);
                const sym: Mir.NullTerminatedString = @fromBackingInt(start);
                _ = try self.addInst(.{
                    .tag = .call,
                    .ops = .extern_func,
                    .data = .{ .extern_func = sym },
                });
            },
            .call_indirect => {
                try self.emitVzeroupperBeforeCall(vfunc, ops);
                var def_count: usize = 0;
                for (ops) |op| {
                    if (op.kind == .def or op.kind == .early_def) def_count += 1;
                }
                var callee_reg = xtarget.gpReg64(regs[def_count]);
                if (isel.decodeCallIndirectVarArgs(inst.payload).count()) |fp_n| {
                    // System V variadic calls must pass `fp_n` in `%al` (`%eax`); evacuate
                    // callee pointer to the reserved caller-saved RA scratch register `%r10`
                    // if register allocation placed the indirect callee in `%rax`.
                    if (callee_reg == .rax) {
                        try self.asmRR(.{ ._, .mov }, .r10, .rax);
                        callee_reg = .r10;
                    }
                    try self.emitSysVVarArgsAl(fp_n);
                }
                if (self.use_retpoline_calls) {
                    try self.emitIndirectThunk(.call, callee_reg);
                } else {
                    try self.asmR(.{ ._, .call }, callee_reg);
                }
            },
            .call_indirect_mem => {
                try self.emitVzeroupperBeforeCall(vfunc, ops);
                const info = isel.decodeCallIndirectMemPayload(inst.payload);
                const m = self.isel_res.mem_ops.items[info.mem_idx];
                var def_count: usize = 0;
                for (ops) |op| {
                    if (op.kind == .def or op.kind == .early_def) def_count += 1;
                }
                const mem: bits.Memory = if (m.is_fp)
                    sibMem(
                        xtarget.gpReg64(regs[def_count]),
                        xtarget.gpReg64(regs[def_count + 1]),
                        bits.Memory.Scale.fromFactor(@intCast(m.scale)),
                        m.disp,
                        .qword,
                    )
                else
                    regMem(xtarget.gpReg64(regs[def_count]), m.disp, .qword);
                if (self.use_retpoline_calls) {
                    try self.asmRM(.{ ._, .mov }, .r10, mem);
                    try self.emitIndirectThunk(.call, .r10);
                } else {
                    try self.asmM(.{ ._, .call }, mem);
                }
            },
            .tail_call_indirect_mem => {
                try self.emitVzeroupperBeforeCall(vfunc, ops);
                try self.emitEpilogueFrame();
                const info = isel.decodeCallIndirectMemPayload(inst.payload);
                const m = self.isel_res.mem_ops.items[info.mem_idx];
                const mem: bits.Memory = if (m.is_fp)
                    sibMem(
                        xtarget.gpReg64(regs[0]),
                        xtarget.gpReg64(regs[1]),
                        bits.Memory.Scale.fromFactor(@intCast(m.scale)),
                        m.disp,
                        .qword,
                    )
                else
                    regMem(xtarget.gpReg64(regs[0]), m.disp, .qword);
                if (info.varargs.count()) |fp_n| {
                    try self.emitSysVVarArgsAl(fp_n);
                }
                if (self.use_retpoline_calls or self.use_retpoline_branches) {
                    try self.asmRM(.{ ._, .mov }, .r10, mem);
                    try self.emitIndirectThunk(.j, .r10);
                } else {
                    try self.asmM(.{ ._mp, .j }, mem);
                }
            },
            .tail_call_nav => {
                try self.emitVzeroupperBeforeCall(vfunc, ops);
                try self.emitEpilogueFrame();
                const call_op = self.isel_res.call_navs.items[inst.payload];
                if (call_op.sysv_varargs_fp_count.count()) |fp_n| {
                    try self.emitSysVVarArgsAl(fp_n);
                }
                const nav: InternPool.Nav.Index = @fromBackingInt(call_op.nav_id);
                _ = try self.addInst(.{
                    .tag = .j,
                    .ops = .nav,
                    .data = .{ .nav = .{ .index = nav, .off = 0 } },
                });
            },
            .tail_call_indirect => {
                // Indirect callee is pinned by ISel to a caller-saved register (`rax` for
                // non-varargs SysV, `r11` for varargs SysV, or an unused caller-saved GP reg
                // for `.auto`), so `emitEpilogueFrame()` never overwrites it (nor `%eax` when
                // setting SysV varargs `%al` before frame teardown).
                try self.emitVzeroupperBeforeCall(vfunc, ops);
                const callee_pr = regs[0];
                const callee_reg = xtarget.gpReg64(callee_pr);
                if (isel.decodeCallIndirectVarArgs(inst.payload).count()) |fp_n| {
                    assert(callee_reg != .rax);
                    try self.emitSysVVarArgsAl(fp_n);
                }
                const total_sub: u32 = self.sub_rsp_bytes + self.call_stack_aligned;
                const epi_cost = @as(usize, @intFromBool(self.has_frame)) + self.saved_gp.len +
                    self.saved_fp.len * 2 + @as(usize, @intFromBool(total_sub > 0));
                const share_epi = !self.suppress_epilogue and epi_cost >= 4 and callee_pr.index() < 16;
                if (share_epi) {
                    const reg_i: usize = @intFromBool(self.cur_in_cold_region);
                    const slot = &self.shared_tail_ind_mir[reg_i][callee_pr.index()];
                    if (slot.*) |anchor| {
                        const j_idx = try self.asmJmpPlaceholder();
                        self.insts.items(.data)[j_idx].inst.inst = anchor;
                    } else {
                        slot.* = @intCast(self.insts.len);
                        try self.emitEpilogueFrame();
                        if (self.use_retpoline_calls or self.use_retpoline_branches) {
                            try self.emitIndirectThunk(.j, callee_reg);
                        } else {
                            try self.asmR(.{ ._mp, .j }, callee_reg);
                        }
                    }
                } else {
                    try self.emitEpilogueFrame();
                    if (self.use_retpoline_calls or self.use_retpoline_branches) {
                        try self.emitIndirectThunk(.j, callee_reg);
                    } else {
                        try self.asmR(.{ ._mp, .j }, callee_reg);
                    }
                }
            },
            .jmp => {
                const tgt = self.resolveBypass(vfunc.blockConst(bid).succs.items[0].target);
                if (next_bid == null or next_bid.? != tgt) {
                    const j_idx = try self.asmJmpPlaceholder();
                    try patches.append(self.gpa, .{ .mir_idx = j_idx, .target = tgt });
                }
            },
            .br_if => {
                const hoisted_before = self.canEmitHoistedBeforeCmp(bid, ops, regs, folded);
                if (hoisted_before) try self.emitHoistedEdits(bid);
                if (folded) |f| {
                    try self.asmMI_s(.{ ._, .cmp }, self.frameMem(f.disp, .byte), 0);
                } else {
                    const c8 = xtarget.gpReg(regs[0], 1);
                    if (!self.last_cmp.matchRI(c8, 0, .ne)) {
                        try self.asmRR(.{ ._, .@"test" }, c8, c8);
                    }
                }
                try self.emitCondBranch(bid, .nz, next_bid, patches, !hoisted_before);
            },
            .br_if_icmp => {
                const hoisted_before = self.canEmitHoistedBeforeCmp(bid, ops, regs, folded);
                if (hoisted_before) try self.emitHoistedEdits(bid);
                const c = self.isel_res.cmp_ops.items[inst.payload];
                var eff_cond = c.icond;
                if (folded) |f| {
                    const mem = self.frameMem(f.disp, xtarget.memSize(c.byte_size));
                    if (f.op_idx == 1) {
                        try self.asmRM(.{ ._, .cmp }, xtarget.gpReg(regs[0], c.byte_size), mem);
                    } else {
                        assert(f.op_idx == 0);
                        try self.asmMR(.{ ._, .cmp }, mem, xtarget.gpReg(regs[1], c.byte_size));
                    }
                } else {
                    const lhs_r = xtarget.gpReg(regs[0], c.byte_size);
                    const rhs_r = xtarget.gpReg(regs[1], c.byte_size);
                    if (self.last_cmp.matchRR(lhs_r, rhs_r, c.icond)) |reused| {
                        eff_cond = reused;
                    } else {
                        try self.asmRR(.{ ._, .cmp }, lhs_r, rhs_r);
                    }
                }
                try self.emitCondBranch(bid, icmpToCond(eff_cond), next_bid, patches, !hoisted_before);
            },
            .br_if_icmp_imm => {
                const hoisted_before = self.canEmitHoistedBeforeCmp(bid, ops, regs, folded);
                if (hoisted_before) try self.emitHoistedEdits(bid);
                const c = self.isel_res.cmp_ops.items[inst.payload];
                const cc = if (folded) |f| blk: {
                    try self.asmMI_s(.{ ._, .cmp }, self.frameMem(f.disp, xtarget.memSize(c.byte_size)), c.imm32);
                    break :blk icmpToCond(c.icond);
                } else blk: {
                    const lhs_r = xtarget.gpReg(regs[0], c.byte_size);
                    if (self.last_cmp.matchRI(lhs_r, c.imm32, c.icond)) {
                        break :blk icmpToCond(c.icond);
                    }
                    break :blk try self.emitICmpImmCond(c, regs[0]);
                };
                try self.emitCondBranch(bid, cc, next_bid, patches, !hoisted_before);
            },
            .br_if_icmp_mem => {
                const hoisted_before = self.canEmitHoistedBeforeCmp(bid, ops, regs, folded);
                if (hoisted_before) try self.emitHoistedEdits(bid);
                const c = self.isel_res.cmp_ops.items[inst.payload];
                const mem = regMem(xtarget.gpReg64(regs[1]), c.imm32, xtarget.memSize(c.byte_size));
                try self.asmRM(.{ ._, .cmp }, xtarget.gpReg(regs[0], c.byte_size), mem);
                try self.emitCondBranch(bid, icmpToCond(c.icond), next_bid, patches, !hoisted_before);
            },
            .br_if_icmp_sib => {
                const hoisted_before = self.canEmitHoistedBeforeCmp(bid, ops, regs, folded);
                if (hoisted_before) try self.emitHoistedEdits(bid);
                const c = self.isel_res.cmp_ops.items[inst.payload];
                const mem = if (c.slot != .none) self.stackSibMem(
                    c.slot,
                    xtarget.gpReg64(regs[1]),
                    bits.Memory.Scale.fromFactor(@intCast(c.scale)),
                    c.imm32,
                    xtarget.memSize(c.byte_size),
                ) else sibMem(
                    xtarget.gpReg64(regs[1]),
                    xtarget.gpReg64(regs[2]),
                    bits.Memory.Scale.fromFactor(@intCast(c.scale)),
                    c.imm32,
                    xtarget.memSize(c.byte_size),
                );
                try self.asmRM(.{ ._, .cmp }, xtarget.gpReg(regs[0], c.byte_size), mem);
                try self.emitCondBranch(bid, icmpToCond(c.icond), next_bid, patches, !hoisted_before);
            },
            .br_if_cmp_rip_imm => {
                const hoisted_before = self.canEmitHoistedBeforeCmp(bid, ops, regs, folded);
                if (hoisted_before) try self.emitHoistedEdits(bid);
                const c = self.isel_res.cmp_ops.items[inst.payload];
                const mem: bits.Memory = if (c.uav_id != isel.NONE_UAV) blk_uav: {
                    const uav_entry = self.ssa_func.uavs.items[c.uav_id];
                    break :blk_uav bits.Memory{
                        .base = .{ .uav = .{
                            .val = @fromBackingInt(uav_entry.val),
                            .orig_ty = @fromBackingInt(uav_entry.orig_ty),
                        } },
                        .mod = .{ .rm = .{ .size = xtarget.memSize(c.byte_size), .disp = c.disp } },
                    };
                } else bits.Memory{
                    .base = .{ .nav = @fromBackingInt(c.nav_id) },
                    .mod = .{ .rm = .{ .size = xtarget.memSize(c.byte_size), .disp = c.disp } },
                };
                try self.asmMI_s(.{ ._, .cmp }, mem, c.imm32);
                try self.emitCondBranch(bid, icmpToCond(c.icond), next_bid, patches, !hoisted_before);
            },
            .br_if_icmp_rip => {
                const hoisted_before = self.canEmitHoistedBeforeCmp(bid, ops, regs, folded);
                if (hoisted_before) try self.emitHoistedEdits(bid);
                const c = self.isel_res.cmp_ops.items[inst.payload];
                const mem: bits.Memory = if (c.uav_id != isel.NONE_UAV) blk_uav: {
                    const uav_entry = self.ssa_func.uavs.items[c.uav_id];
                    break :blk_uav bits.Memory{
                        .base = .{ .uav = .{
                            .val = @fromBackingInt(uav_entry.val),
                            .orig_ty = @fromBackingInt(uav_entry.orig_ty),
                        } },
                        .mod = .{ .rm = .{ .size = xtarget.memSize(c.byte_size), .disp = c.disp } },
                    };
                } else bits.Memory{
                    .base = .{ .nav = @fromBackingInt(c.nav_id) },
                    .mod = .{ .rm = .{ .size = xtarget.memSize(c.byte_size), .disp = c.disp } },
                };
                try self.asmRM(.{ ._, .cmp }, xtarget.gpReg(regs[0], c.byte_size), mem);
                try self.emitCondBranch(bid, icmpToCond(c.icond), next_bid, patches, !hoisted_before);
            },
            .br_if_icmp_mem_imm => {
                const hoisted_before = self.canEmitHoistedBeforeCmp(bid, ops, regs, folded);
                if (hoisted_before) try self.emitHoistedEdits(bid);
                const c = self.isel_res.cmp_ops.items[inst.payload];
                const mem = if (c.slot != .none)
                    self.frameMem(self.slotDisp(c.slot, c.disp), xtarget.memSize(c.byte_size))
                else
                    regMem(xtarget.gpReg64(regs[0]), c.disp, xtarget.memSize(c.byte_size));
                try self.asmMI_s(.{ ._, .cmp }, mem, c.imm32);
                try self.emitCondBranch(bid, icmpToCond(c.icond), next_bid, patches, !hoisted_before);
            },
            .br_if_icmp_sib_imm => {
                const hoisted_before = self.canEmitHoistedBeforeCmp(bid, ops, regs, folded);
                if (hoisted_before) try self.emitHoistedEdits(bid);
                const c = self.isel_res.cmp_ops.items[inst.payload];
                const mem = if (c.slot != .none) self.stackSibMem(
                    c.slot,
                    xtarget.gpReg64(regs[0]),
                    bits.Memory.Scale.fromFactor(@intCast(c.scale)),
                    c.disp,
                    xtarget.memSize(c.byte_size),
                ) else sibMem(
                    xtarget.gpReg64(regs[0]),
                    xtarget.gpReg64(regs[1]),
                    bits.Memory.Scale.fromFactor(@intCast(c.scale)),
                    c.disp,
                    xtarget.memSize(c.byte_size),
                );
                try self.asmMI_s(.{ ._, .cmp }, mem, c.imm32);
                try self.emitCondBranch(bid, icmpToCond(c.icond), next_bid, patches, !hoisted_before);
            },
            .br_if_test_mem_imm => {
                const hoisted_before = self.canEmitHoistedBeforeCmp(bid, ops, regs, folded);
                if (hoisted_before) try self.emitHoistedEdits(bid);
                const c = self.isel_res.cmp_ops.items[inst.payload];
                const mem = if (c.slot != .none)
                    self.frameMem(self.slotDisp(c.slot, c.disp), xtarget.memSize(c.byte_size))
                else
                    regMem(xtarget.gpReg64(regs[0]), c.disp, xtarget.memSize(c.byte_size));
                if (c.byte_size == 8) {
                    try self.asmMI_s(.{ ._, .@"test" }, mem, c.imm32);
                } else {
                    try self.asmMI_u(.{ ._, .@"test" }, mem, @bitCast(c.imm32));
                }
                try self.emitCondBranch(bid, icmpToCond(c.icond), next_bid, patches, !hoisted_before);
            },
            .br_if_test_sib_imm => {
                const hoisted_before = self.canEmitHoistedBeforeCmp(bid, ops, regs, folded);
                if (hoisted_before) try self.emitHoistedEdits(bid);
                const c = self.isel_res.cmp_ops.items[inst.payload];
                const mem = if (c.slot != .none) self.stackSibMem(
                    c.slot,
                    xtarget.gpReg64(regs[0]),
                    bits.Memory.Scale.fromFactor(@intCast(c.scale)),
                    c.disp,
                    xtarget.memSize(c.byte_size),
                ) else sibMem(
                    xtarget.gpReg64(regs[0]),
                    xtarget.gpReg64(regs[1]),
                    bits.Memory.Scale.fromFactor(@intCast(c.scale)),
                    c.disp,
                    xtarget.memSize(c.byte_size),
                );
                if (c.byte_size == 8) {
                    try self.asmMI_s(.{ ._, .@"test" }, mem, c.imm32);
                } else {
                    try self.asmMI_u(.{ ._, .@"test" }, mem, @bitCast(c.imm32));
                }
                try self.emitCondBranch(bid, icmpToCond(c.icond), next_bid, patches, !hoisted_before);
            },
            .br_if_test_imm => {
                const hoisted_before = self.canEmitHoistedBeforeCmp(bid, ops, regs, folded);
                if (hoisted_before) try self.emitHoistedEdits(bid);
                const c = self.isel_res.cmp_ops.items[inst.payload];
                const cc = try self.emitTestImmCond(c, regs[0]);
                try self.emitCondBranch(bid, cc, next_bid, patches, !hoisted_before);
            },
            .br_if_test_reg => {
                const hoisted_before = self.canEmitHoistedBeforeCmp(bid, ops, regs, folded);
                if (hoisted_before) try self.emitHoistedEdits(bid);
                const c = self.isel_res.cmp_ops.items[inst.payload];
                try self.asmRR(.{ ._, .@"test" }, xtarget.gpReg(regs[0], c.byte_size), xtarget.gpReg(regs[1], c.byte_size));
                try self.emitCondBranch(bid, icmpToCond(c.icond), next_bid, patches, !hoisted_before);
            },
            .br_if_bt_imm => {
                const hoisted_before = self.canEmitHoistedBeforeCmp(bid, ops, regs, folded);
                if (hoisted_before) try self.emitHoistedEdits(bid);
                const c = self.isel_res.cmp_ops.items[inst.payload];
                try self.asmRI_u(.{ ._, .bt }, xtarget.gpReg64(regs[0]), @intCast(c.imm32));
                const cc: Condition = if (c.icond == .eq) .nc else .c;
                try self.emitCondBranch(bid, cc, next_bid, patches, !hoisted_before);
            },
            .br_if_bt_reg => {
                const hoisted_before = self.canEmitHoistedBeforeCmp(bid, ops, regs, folded);
                if (hoisted_before) try self.emitHoistedEdits(bid);
                const c = self.isel_res.cmp_ops.items[inst.payload];
                try self.asmRR(.{ ._, .bt }, xtarget.gpReg(regs[0], c.byte_size), xtarget.gpReg(regs[1], c.byte_size));
                const cc: Condition = if (c.icond == .eq) .nc else .c;
                try self.emitCondBranch(bid, cc, next_bid, patches, !hoisted_before);
            },
            .br_if_fcmp => {
                const hoisted_before = self.canEmitHoistedBeforeCmp(bid, ops, regs, folded);
                if (hoisted_before) try self.emitHoistedEdits(bid);
                const c = self.isel_res.cmp_ops.items[inst.payload];
                const cc = if (folded) |f|
                    try self.emitUcomiFolded(c.byte_size, c.fcond, regs[0], regs[1], f.op_idx == 0, f.disp)
                else
                    try self.emitUcomi(c.byte_size, c.fcond, regs[0], regs[1]);
                try self.emitCondBranch(bid, cc, next_bid, patches, !hoisted_before);
            },
            .br_if_vptest => {
                const hoisted_before = self.canEmitHoistedBeforeCmp(bid, ops, regs, folded);
                if (hoisted_before) try self.emitHoistedEdits(bid);
                const src_bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                const ic: ICmpCond = @fromBackingInt(@as(u8, @truncate(inst.payload)));
                const vreg = xtarget.fpRegWidth(regs[0], src_bs);
                const tag: Mir.Inst.FixedTag = if (src_bs == 32 or self.has_avx) .{ .vp_, .@"test" } else .{ .p_, .@"test" };
                try self.asmRR(tag, vreg, vreg);
                const cc: Condition = if (ic == .eq) .z else .nz;
                try self.emitCondBranch(bid, cc, next_bid, patches, !hoisted_before);
            },
            .br_if_bt => {
                // Fused 64-bit bitmask membership branch:
                // `cmp diff, span; ja else_bb; bt mask, diff; jc/jnc then_bb/else_bb`.
                // Both `ja` and `jnc` target `succs[1]` (which is already a critical-edge
                // trampoline if `else_bb` has parallel copies), preserving all edge args.
                const c = self.isel_res.cmp_ops.items[inst.payload];
                const succs = vfunc.blockConst(bid).succs.items;
                const else_bb = succs[1].target;
                try self.asmRI_s(.{ ._, .cmp }, xtarget.gpReg(regs[0], c.byte_size), c.imm32);
                const ja_else = try self.asmJccPlaceholder(.a);
                try patches.append(self.gpa, .{ .mir_idx = ja_else, .target = else_bb });
                try self.asmRR(.{ ._, .bt }, xtarget.gpReg64(regs[1]), xtarget.gpReg64(regs[0]));
                try self.emitCondBranch(bid, .c, next_bid, patches, true);
            },
            .lea_table_base => {
                // Only emit the RIP-relative table base when jump tables are enabled;
                // otherwise `br_table` falls back to branch/bitmask lowering and `regs[0]` is unused.
                if (self.allow_jump_table) {
                    try self.asmRM(.{ ._, .lea }, xtarget.gpReg64(regs[0]), .{
                        .base = .rip_table,
                        .mod = .{ .rm = .{ .size = .qword, .disp = 0 } },
                    });
                }
            },
            .br_table => {
                const tbl = self.isel_res.br_tables.items[inst.payload];
                const cases = self.isel_res.br_table_cases.items[tbl.cases_start .. tbl.cases_start + tbl.cases_len];
                const succs = vfunc.blockConst(bid).succs.items;
                const val_pr = regs[0];
                const default_bb = succs[0].target;

                // Compact 4-byte PC-relative jump table (`movsxd r10, [base + r10*4 + disp]; add r10, base; jmp r10`):
                // halves `.text` table footprint vs 8-byte absolute pointers, emits zero linker relocations
                // (safe across ELF/MachO/COFF and PIC/PIE), and pairs with `mach_licm`-hoisted `lea_table_base`.
                if (self.allow_jump_table and regs.len >= 2 and regs[1] != xtarget.gp.r10) jt: {
                    const meta = isel.shouldUseJumpTable(cases, succs, default_bb, tbl.byte_size) orelse break :jt;
                    const min_lo = meta.min_lo;
                    const table_len = meta.table_len;
                    const base_pr = regs[1];
                    const base_reg = xtarget.gpReg64(base_pr);

                    const table_start = self.table.items.len;
                    const disp_bytes: u64 = @as(u64, table_start) * 4;
                    if (disp_bytes > std.math.maxInt(i32)) break :jt;

                    // Compute `index = zext(val) - min_lo` and range-check `index <= table_len - 1`.
                    //
                    // When `tbl.val_is_zext` (cross-block SSA zero-extension proof from `isel`, e.g.
                    // GP `load`/`zext`/`iconst`/loop-carried `load` param) or same-block zero-extending
                    // GP load holds:
                    // - If `min_lo == 0`: compare and index directly with `val_pr`, eliminating
                    //   `movzbl`/`movzwl`/`movl` completely!
                    // - If `min_lo != 0`: `leal -min_lo(%val64), %r10d` fuses move + subtract + 32->64
                    //   zero-extend into a single instruction!
                    // Otherwise keep explicit `movzx`/`mov` so dirty upper bits of ABI params, narrow
                    // ALU ops, or PIC `load_rip` of `i8`/`i16` can never corrupt the table index.
                    const val_zext64 = tbl.val_is_zext or
                        ((tbl.byte_size == 1 or tbl.byte_size == 2) and self.isBlockLoadZeroExtGP(bid, ops[0].vreg, tbl.byte_size));
                    const idx_reg: Register = if (tbl.byte_size <= 4) blk_idx: {
                        if (val_zext64 and min_lo == 0) {
                            try self.asmRI_s(.{ ._, .cmp }, xtarget.gpReg(val_pr, 4), @intCast(table_len - 1));
                            break :blk_idx xtarget.gpReg64(val_pr);
                        } else if ((val_zext64 or tbl.byte_size == 4) and min_lo != 0) {
                            // `shouldUseJumpTable` guarantees `min_lo <= maxInt(i32)`, so `-min_lo`
                            // always fits in `i32` (`-maxInt(i32) == minInt(i32) + 1`).
                            const neg_lo: i32 = -@as(i32, @intCast(min_lo));
                            try self.asmRM(.{ ._, .lea }, .r10d, regMem(xtarget.gpReg64(val_pr), neg_lo, .qword));
                            try self.asmRI_s(.{ ._, .cmp }, .r10d, @intCast(table_len - 1));
                            break :blk_idx .r10;
                        } else {
                            switch (tbl.byte_size) {
                                1 => try self.asmRR(.{ ._, .movzx }, .r10d, xtarget.gpReg(val_pr, 1)),
                                2 => try self.asmRR(.{ ._, .movzx }, .r10d, xtarget.gpReg(val_pr, 2)),
                                4 => try self.asmRR(.{ ._, .mov }, .r10d, xtarget.gpReg(val_pr, 4)),
                                else => unreachable,
                            }
                            if (min_lo != 0) {
                                try self.asmRI_s(.{ ._, .sub }, .r10d, @intCast(min_lo));
                            }
                            try self.asmRI_s(.{ ._, .cmp }, .r10d, @intCast(table_len - 1));
                            break :blk_idx .r10;
                        }
                    } else blk_idx64: {
                        if (min_lo != 0) {
                            const neg_lo: i32 = -@as(i32, @intCast(min_lo));
                            try self.asmRM(.{ ._, .lea }, .r10, regMem(xtarget.gpReg64(val_pr), neg_lo, .qword));
                            try self.asmRI_s(.{ ._, .cmp }, .r10, @intCast(table_len - 1));
                            break :blk_idx64 .r10;
                        } else {
                            try self.asmRI_s(.{ ._, .cmp }, xtarget.gpReg64(val_pr), @intCast(table_len - 1));
                            break :blk_idx64 xtarget.gpReg64(val_pr);
                        }
                    };
                    assert(idx_reg != .rsp);
                    const j_def = try self.asmJccPlaceholder(.a);
                    try patches.append(self.gpa, .{ .mir_idx = j_def, .target = default_bb });

                    try self.table.appendNTimes(self.gpa, 0, table_len);
                    const patch_base = table_patches.items.len;
                    try table_patches.ensureUnusedCapacity(self.gpa, table_len);
                    for (0..table_len) |ti| {
                        table_patches.appendAssumeCapacity(.{
                            .table_idx = table_start + ti,
                            .target = default_bb,
                        });
                    }
                    for (cases) |c| {
                        const tgt = succs[c.succ_idx].target;
                        const s_i: usize = @intCast(c.lo - min_lo);
                        const e_i: usize = @intCast(c.hi - min_lo);
                        for (s_i..e_i + 1) |ti| {
                            table_patches.items[patch_base + ti].target = tgt;
                        }
                    }

                    try self.asmRM(.{ ._d, .movsx }, .r10, .{
                        .base = .{ .reg = base_reg },
                        .mod = .{ .rm = .{
                            .size = .dword,
                            .index = idx_reg,
                            .scale = .@"4",
                            .disp = @intCast(disp_bytes),
                        } },
                    });
                    try self.asmRR(.{ ._, .add }, .r10, base_reg);
                    if (self.use_retpoline_branches) {
                        try self.emitIndirectThunk(.j, .r10);
                    } else {
                        try self.asmR(.{ ._mp, .j }, .r10);
                    }
                    return;
                }

                // If regalloc assigned scratch `r10` to `val_pr`, stash `rax` on the stack
                // and move `r10` -> `rax` so `r10` stays free for range / 64-bit comparisons!
                const stashed_rax = val_pr == xtarget.gp.r10;
                const eff_pr = if (stashed_rax) xtarget.gp.rax else val_pr;
                const val_reg = xtarget.gpReg(eff_pr, tbl.byte_size);
                if (stashed_rax) {
                    self.max_transient_push_bytes = @max(self.max_transient_push_bytes, 8);
                    try self.asmR(.{ ._, .push }, .rax);
                    try self.asmRR(.{ ._, .mov }, .rax, .r10);
                }

                // Bitmask `bt` dispatch for multi-value targets in `[0..63]` (e.g. ASCII whitespace
                // `' ' | '\t' | '\n' | '\r'` in `skipWs` and `benchLexer`): replaces 3..N sequential
                // `cmp`/`je` branches with a single `cmp + ja + bt + jc`!
                // Note: x86 `bt r64, r64` uses `bit_idx mod 64`, so the leading unsigned `cmp val, max_hi`
                // + `ja` guard is mandatory to reject all values `> max_hi` (including `>= 64`).
                var bt_skip_succ: ?u32 = null;
                if (!stashed_rax and cases.len >= 3) {
                    var best_succ: ?u32 = null;
                    var best_count: usize = 0;
                    var best_max_hi: u64 = 0;
                    var best_mask: u64 = 0;
                    for (cases) |c0| {
                        if (c0.lo > c0.hi or c0.hi >= 64) continue;
                        const s = c0.succ_idx;
                        if (best_succ != null and best_succ.? == s) continue;
                        var cnt: usize = 0;
                        var max_hi: u64 = 0;
                        var mask: u64 = 0;
                        var ok = true;
                        for (cases) |c| {
                            if (c.succ_idx != s) continue;
                            if (c.lo > c.hi or c.hi >= 64) {
                                ok = false;
                                break;
                            }
                            cnt += 1;
                            if (c.hi > max_hi) max_hi = c.hi;
                            var v = c.lo;
                            while (v <= c.hi) : (v += 1) {
                                mask |= (@as(u64, 1) << @intCast(v));
                            }
                        }
                        if (ok and cnt >= 3 and cnt > best_count and mask != 0) {
                            var overlap = false;
                            for (cases) |c| {
                                if (c.succ_idx == s) continue;
                                if (c.lo <= c.hi and c.lo <= max_hi) {
                                    const hi_clamped = @min(c.hi, max_hi);
                                    var v = c.lo;
                                    while (v <= hi_clamped) : (v += 1) {
                                        if ((mask & (@as(u64, 1) << @intCast(v))) != 0) {
                                            overlap = true;
                                            break;
                                        }
                                    }
                                }
                                if (overlap) break;
                            }
                            if (!overlap) {
                                best_succ = s;
                                best_count = cnt;
                                best_max_hi = max_hi;
                                best_mask = mask;
                            }
                        }
                    }

                    if (best_succ) |s| {
                        bt_skip_succ = s;
                        const bt_tgt = self.resolveBypass(succs[s].target);
                        const def_resolved = self.resolveBypass(default_bb);
                        if (best_count == cases.len) {
                            try self.asmRI_s(.{ ._, .cmp }, val_reg, @intCast(best_max_hi));
                            const ja_def = try self.asmJccPlaceholder(.a);
                            try patches.append(self.gpa, .{ .mir_idx = ja_def, .target = def_resolved });
                            try self.emitMovImmGp(xtarget.gp.r10, best_mask, 8);
                            try self.asmRR(.{ ._, .bt }, .r10, xtarget.gpReg64(eff_pr));
                            if (next_bid != null and next_bid.? == bt_tgt) {
                                const jnc_def = try self.asmJccPlaceholder(.nc);
                                try patches.append(self.gpa, .{ .mir_idx = jnc_def, .target = def_resolved });
                            } else {
                                const jc_hit = try self.asmJccPlaceholder(.c);
                                try patches.append(self.gpa, .{ .mir_idx = jc_hit, .target = bt_tgt });
                                if (next_bid == null or next_bid.? != def_resolved) {
                                    const j_def = try self.asmJmpPlaceholder();
                                    try patches.append(self.gpa, .{ .mir_idx = j_def, .target = def_resolved });
                                }
                            }
                            return;
                        } else {
                            try self.asmRI_s(.{ ._, .cmp }, val_reg, @intCast(best_max_hi));
                            const ja_next = try self.asmJccPlaceholder(.a);
                            try self.emitMovImmGp(xtarget.gp.r10, best_mask, 8);
                            try self.asmRR(.{ ._, .bt }, .r10, xtarget.gpReg64(eff_pr));
                            const jc_hit = try self.asmJccPlaceholder(.c);
                            try patches.append(self.gpa, .{ .mir_idx = jc_hit, .target = bt_tgt });
                            self.insts.items(.data)[ja_next].inst.inst = @intCast(self.insts.len);
                        }
                    }
                }

                // Track case indices already folded into an earlier ASCII bit-0x20 pair check,
                // and track `r10d = zext(val_reg) -% r10_sub_base` across consecutive `< 4`-byte
                // range checks so we emit `movzx r10d, val_reg` once instead of before every range.
                var folded_mask: u64 = 0;
                var r10_sub_base: ?u64 = null;

                for (cases, 0..) |c, ci| {
                    if (bt_skip_succ != null and c.succ_idx == bt_skip_succ.?) continue;
                    if (ci < 64 and (folded_mask & (@as(u64, 1) << @intCast(ci))) != 0) continue;
                    const tgt = succs[c.succ_idx].target;
                    if (c.lo == c.hi) {
                        if (fitsImm32ForCmp(c.lo, tbl.byte_size)) |imm| {
                            try self.asmRI_s(.{ ._, .cmp }, val_reg, imm);
                        } else {
                            try self.emitMovImmGp(xtarget.gp.r10, c.lo, tbl.byte_size);
                            try self.asmRR(.{ ._, .cmp }, val_reg, xtarget.gpReg(xtarget.gp.r10, tbl.byte_size));
                            r10_sub_base = null;
                        }
                        if (stashed_rax) {
                            const skip = try self.asmJccPlaceholder(.ne);
                            try self.asmR(.{ ._, .pop }, .rax);
                            const j_idx = try self.asmJmpPlaceholder();
                            try patches.append(self.gpa, .{ .mir_idx = j_idx, .target = tgt });
                            self.insts.items(.data)[skip].inst.inst = @intCast(self.insts.len);
                        } else {
                            const j_idx = try self.asmJccPlaceholder(.e);
                            try patches.append(self.gpa, .{ .mir_idx = j_idx, .target = tgt });
                        }
                    } else {
                        // Unsigned range check: (val -% lo) <= (hi - lo) using r10 scratch!
                        const span = c.hi - c.lo;
                        var use_two_cmp = false;

                        // ASCII / bit-0x20 case-pair range folding: two equal-width ranges
                        // `[lo_a, lo_a+w]` and `[lo_a|0x20, (lo_a|0x20)+w]` targeting the same
                        // successor with `w <= 31` and `(lo_a & 0x20) == 0 == (hi_a & 0x20)`
                        // (e.g. `'A'..'Z'` + `'a'..'z'`) fold into `(val | 0x20) - lo_b <= w`!
                        var folded_pair_lo_b: ?u64 = null;
                        if (tbl.byte_size <= 4 and span <= 31) {
                            const search_end = @min(cases.len, 64);
                            if (ci + 1 < search_end) {
                                for (ci + 1..search_end) |cj| {
                                    if ((folded_mask & (@as(u64, 1) << @intCast(cj))) != 0) continue;
                                    const c2 = cases[cj];
                                    if (bt_skip_succ != null and c2.succ_idx == bt_skip_succ.?) continue;
                                    if (c2.succ_idx != c.succ_idx or c2.lo >= c2.hi) continue;
                                    if (c2.hi - c2.lo != span) continue;
                                    const lo_a = @min(c.lo, c2.lo);
                                    const hi_a = @min(c.hi, c2.hi);
                                    const lo_b = @max(c.lo, c2.lo);
                                    if ((lo_a & 0x20) == 0 and (hi_a & 0x20) == 0 and
                                        (lo_a | 0x20) == lo_b and lo_b <= std.math.maxInt(i32))
                                    {
                                        folded_mask |= (@as(u64, 1) << @intCast(cj));
                                        folded_pair_lo_b = lo_b;
                                        break;
                                    }
                                }
                            }
                        }

                        if (folded_pair_lo_b) |lo_b| {
                            if (tbl.byte_size < 4 and !tbl.val_is_zext) {
                                try self.asmRR(.{ ._, .movzx }, .r10d, val_reg);
                            } else {
                                try self.asmRR(.{ ._, .mov }, .r10d, xtarget.gpReg(val_pr, 4));
                            }
                            try self.asmRI_s(.{ ._, .@"or" }, .r10d, 0x20);
                            try self.asmRI_s(.{ ._, .sub }, .r10d, @intCast(lo_b));
                            try self.asmRI_s(.{ ._, .cmp }, .r10d, @intCast(span));
                            r10_sub_base = null;
                        } else if (tbl.byte_size < 4) {
                            if (r10_sub_base) |prev_lo| {
                                // `r10d` already holds `(zext(val_reg) -% prev_lo) mod 2^32`;
                                // shift modularly to `zext(val_reg) -% c.lo` without re-issuing `movzx`.
                                if (c.lo > prev_lo) {
                                    try self.asmRI_s(.{ ._, .sub }, .r10d, @intCast(c.lo - prev_lo));
                                } else if (c.lo < prev_lo) {
                                    try self.asmRI_s(.{ ._, .add }, .r10d, @intCast(prev_lo - c.lo));
                                }
                            } else if (tbl.val_is_zext) {
                                if (c.lo != 0 and c.lo <= std.math.maxInt(i32)) {
                                    const neg_lo: i32 = -@as(i32, @intCast(c.lo));
                                    try self.asmRM(.{ ._, .lea }, .r10d, regMem(xtarget.gpReg64(val_pr), neg_lo, .qword));
                                } else {
                                    try self.asmRR(.{ ._, .mov }, .r10d, xtarget.gpReg(val_pr, 4));
                                    if (c.lo != 0) try self.asmRI_s(.{ ._, .sub }, .r10d, @intCast(c.lo));
                                }
                            } else {
                                try self.asmRR(.{ ._, .movzx }, .r10d, val_reg);
                                if (c.lo != 0) try self.asmRI_s(.{ ._, .sub }, .r10d, @intCast(c.lo));
                            }
                            try self.asmRI_s(.{ ._, .cmp }, .r10d, @intCast(span));
                            r10_sub_base = c.lo;
                        } else if (tbl.byte_size == 4) {
                            try self.asmRR(.{ ._, .mov }, .r10d, val_reg);
                            if (c.lo != 0) try self.asmRI_u(.{ ._, .sub }, .r10d, @truncate(c.lo));
                            try self.asmRI_u(.{ ._, .cmp }, .r10d, @truncate(span));
                            r10_sub_base = null;
                        } else {
                            const lo_imm = fitsImm32ForCmp(c.lo, 8);
                            const span_imm = fitsImm32ForCmp(span, 8);
                            if ((c.lo == 0 or lo_imm != null) and span_imm != null) {
                                try self.asmRR(.{ ._, .mov }, .r10, val_reg);
                                if (c.lo != 0) try self.asmRI_s(.{ ._, .sub }, .r10, lo_imm.?);
                                try self.asmRI_s(.{ ._, .cmp }, .r10, span_imm.?);
                            } else {
                                use_two_cmp = true;
                            }
                            r10_sub_base = null;
                        }
                        if (use_two_cmp) {
                            try self.emitMovImmGp(xtarget.gp.r10, c.lo, 8);
                            try self.asmRR(.{ ._, .cmp }, val_reg, .r10);
                            const skip_lo = try self.asmJccPlaceholder(.b);
                            try self.emitMovImmGp(xtarget.gp.r10, c.hi, 8);
                            try self.asmRR(.{ ._, .cmp }, val_reg, .r10);
                            if (stashed_rax) {
                                const skip_hi = try self.asmJccPlaceholder(.a);
                                try self.asmR(.{ ._, .pop }, .rax);
                                const hit_idx = try self.asmJmpPlaceholder();
                                try patches.append(self.gpa, .{ .mir_idx = hit_idx, .target = tgt });
                                self.insts.items(.data)[skip_hi].inst.inst = @intCast(self.insts.len);
                            } else {
                                const hit_idx = try self.asmJccPlaceholder(.be);
                                try patches.append(self.gpa, .{ .mir_idx = hit_idx, .target = tgt });
                            }
                            self.insts.items(.data)[skip_lo].inst.inst = @intCast(self.insts.len);
                        } else if (stashed_rax) {
                            const skip = try self.asmJccPlaceholder(.a);
                            try self.asmR(.{ ._, .pop }, .rax);
                            const j_idx = try self.asmJmpPlaceholder();
                            try patches.append(self.gpa, .{ .mir_idx = j_idx, .target = tgt });
                            self.insts.items(.data)[skip].inst.inst = @intCast(self.insts.len);
                        } else {
                            const j_idx = try self.asmJccPlaceholder(.be);
                            try patches.append(self.gpa, .{ .mir_idx = j_idx, .target = tgt });
                        }
                    }
                }
                if (stashed_rax) {
                    try self.asmR(.{ ._, .pop }, .rax);
                }
                const def_tgt = self.resolveBypass(succs[0].target);
                if (next_bid == null or next_bid.? != def_tgt) {
                    const j_idx = try self.asmJmpPlaceholder();
                    try patches.append(self.gpa, .{ .mir_idx = j_idx, .target = def_tgt });
                }
            },
            .ret => {
                const total_sub: u32 = self.sub_rsp_bytes + self.call_stack_aligned;
                // Match LLVM TailDuplicator / GCC -O2: duplicate short epilogues (`< 6` steps)
                // as direct `pop; ret` even inside shrink-wrapped regions (where `cur_in_cold_region`
                // covers the entire post-guard body), avoiding taken backward `jmp`s on returns.
                const epi_cost = @as(usize, @intFromBool(self.has_frame)) + self.saved_gp.len +
                    self.saved_fp.len * 2 + @as(usize, @intFromBool(total_sub > 0));
                const nontrivial_epi = !self.suppress_epilogue and !self.use_rethunk and epi_cost >= 6;
                if (nontrivial_epi) {
                    const reg_i: usize = @intFromBool(self.cur_in_cold_region);
                    const ymm_i: usize = @intFromBool(self.ymm_dirty);
                    if (self.shared_epi_mir[reg_i][ymm_i]) |anchor| {
                        const j_idx = try self.asmJmpPlaceholder();
                        self.insts.items(.data)[j_idx].inst.inst = anchor;
                    } else {
                        self.shared_epi_mir[reg_i][ymm_i] = @intCast(self.insts.len);
                        try self.emitEpilogueAndRet();
                    }
                } else {
                    try self.emitEpilogueAndRet();
                }
            },
            .trap => {
                try self.asmNone(.{ ._2, .ud });
            },
            .unreach => {
                try self.asmNone(.{ ._2, .ud });
            },
        }
    }

    /// Emits a non-destructive bitmask `test` instruction (reusing `.zero_full` EFLAGS for
    /// sign-bit tests when available and narrowing `imm <= 0xff` ZF-only tests to `testb`)
    /// and returns the matching x86 condition code. Shared by `.br_if_test_imm`,
    /// `.test_imm_setcc`, and `.test_imm_select_gp`.
    fn emitTestImmCond(self: *Emitter, c: isel.CmpOp, src_pr: PhysReg) Allocator.Error!Condition {
        const r = xtarget.gpReg(src_pr, c.byte_size);
        if (c.is_sign_bit) {
            if (!(self.last_cmp.kind == .zero_full and self.last_cmp.lhs == r)) {
                try self.asmRR(.{ ._, .@"test" }, r, r);
            }
            return if (c.icond == .eq) .ns else .s;
        }
        const imm_u: u32 = @bitCast(c.imm32);
        // Narrow to `testb $imm8, %r8` (saves 3B per test) strictly for ZF-only
        // predicates (`eq`/`ne`), since `SF` differs when `imm8 == 0x80`.
        if ((c.icond == .eq or c.icond == .ne) and imm_u <= 0xff) {
            try self.asmRI_u(.{ ._, .@"test" }, xtarget.gpReg(src_pr, 1), imm_u);
        } else if (c.byte_size == 8) {
            try self.asmRI_s(.{ ._, .@"test" }, r, c.imm32);
        } else {
            try self.asmRI_u(.{ ._, .@"test" }, r, imm_u);
        }
        return icmpToCond(c.icond);
    }

    fn emitICmpImmCond(self: *Emitter, c: isel.CmpOp, a_pr: PhysReg) Allocator.Error!Condition {
        const r = xtarget.gpReg(a_pr, c.byte_size);
        if (c.imm32 == 0 and isTestZeroSafe(c.icond)) {
            try self.asmRR(.{ ._, .@"test" }, r, r);
            return icmpToCond(c.icond);
        }
        if (c.byte_size == 1) {
            if (c.imm32 == -128 and (c.icond == .uge or c.icond == .ult)) {
                try self.asmRR(.{ ._, .@"test" }, r, r);
                return if (c.icond == .uge) .s else .ns;
            }
            if (c.imm32 == 127 and (c.icond == .ugt or c.icond == .ule)) {
                try self.asmRR(.{ ._, .@"test" }, r, r);
                return if (c.icond == .ugt) .s else .ns;
            }
        }
        try self.asmRI_s(.{ ._, .cmp }, r, c.imm32);
        return icmpToCond(c.icond);
    }

    fn emitCvtsi2Fp(self: *Emitter, dst_bytes: u8, dst_pr: PhysReg, src_gp: Register) Allocator.Error!void {
        if (isHighFp(dst_pr)) {
            const dst_id = fpId(dst_pr);
            try self.emitRaw(evex.vpxordZero(dst_id));
            try self.emitRaw(evex.vcvtsi2Fp(dst_bytes == 8, src_gp.size() == .qword, dst_id, dst_id, @intCast(src_gp.enc())));
            return;
        }
        const dst = xtarget.fpReg(dst_pr);
        if (self.has_avx) {
            // Break partial-register false dependency on `dst` via 0-cycle zeroing idiom.
            try self.asmRRR(.{ .v_ps, .xor }, dst, dst, dst);
            const tag: Mir.Inst.FixedTag = if (dst_bytes == 4) .{ .v_ss, .cvtsi2 } else .{ .v_sd, .cvtsi2 };
            try self.asmRRR(tag, dst, dst, src_gp);
        } else {
            const tag: Mir.Inst.FixedTag = if (dst_bytes == 4) .{ ._ss, .cvtsi2 } else .{ ._sd, .cvtsi2 };
            try self.asmRR(tag, dst, src_gp);
        }
    }

    fn emitVzeroupperBeforeCall(self: *Emitter, vfunc: *const mach.VFunc, ops: []const mach.Operand) Allocator.Error!void {
        if (!self.ymm_dirty) return;
        for (ops) |op| {
            if (op.kind == .use and vfunc.vregInfo(op.vreg).byte_size >= 32) return;
        }
        try self.asmNone(.{ .v_, .zeroupper });
        self.ymm_dirty = false;
    }

    /// Emits the x86_64 System V AMD64 C variadic ABI SSE-argument register count into `%eax`
    /// (`%al`) strictly before a `call` instruction.
    ///
    /// Why: SysV variadic callees inspect `%al` (`0..8`) to know how many `xmm0..xmm7`
    /// registers to spill into the `va_list` register save area. Using 32-bit `xor %eax, %eax`
    /// (for 0) or `mov $N, %eax` (for 1..8) avoids partial-register stalls on `%al` and keeps
    /// code size minimal (2 bytes for 0, 5 bytes for 1..8).
    fn emitSysVVarArgsAl(self: *Emitter, fp_count: u8) Allocator.Error!void {
        assert(fp_count <= 8);
        if (fp_count == 0) {
            try self.asmRR(.{ ._, .xor }, .eax, .eax);
        } else {
            try self.asmRI_u(.{ ._, .mov }, .eax, fp_count);
        }
    }

    fn emitUcomi(self: *Emitter, byte_size: u8, fcond: FCmpCond, a_pr: PhysReg, b_pr: PhysReg) Allocator.Error!Condition {
        if (isHighFp(a_pr) or isHighFp(b_pr)) {
            const is_f64 = byte_size == 8;
            const a_id = fpId(a_pr);
            const b_id = fpId(b_pr);
            return switch (fcond) {
                .oeq => blk: {
                    try self.emitRaw(evex.vucomisRR(is_f64, a_id, b_id));
                    break :blk .z_and_np;
                },
                .une => blk: {
                    try self.emitRaw(evex.vucomisRR(is_f64, a_id, b_id));
                    break :blk .nz_or_p;
                },
                .ogt => blk: {
                    try self.emitRaw(evex.vucomisRR(is_f64, a_id, b_id));
                    break :blk .a;
                },
                .oge => blk: {
                    try self.emitRaw(evex.vucomisRR(is_f64, a_id, b_id));
                    break :blk .ae;
                },
                .olt => blk: {
                    try self.emitRaw(evex.vucomisRR(is_f64, b_id, a_id));
                    break :blk .a;
                },
                .ole => blk: {
                    try self.emitRaw(evex.vucomisRR(is_f64, b_id, a_id));
                    break :blk .ae;
                },
                .ult => blk: {
                    try self.emitRaw(evex.vucomisRR(is_f64, a_id, b_id));
                    break :blk .b;
                },
                .ule => blk: {
                    try self.emitRaw(evex.vucomisRR(is_f64, a_id, b_id));
                    break :blk .be;
                },
                .ugt => blk: {
                    try self.emitRaw(evex.vucomisRR(is_f64, b_id, a_id));
                    break :blk .b;
                },
                .uge => blk: {
                    try self.emitRaw(evex.vucomisRR(is_f64, b_id, a_id));
                    break :blk .be;
                },
                .ord => blk: {
                    try self.emitRaw(evex.vucomisRR(is_f64, a_id, b_id));
                    break :blk .np;
                },
                .uno => blk: {
                    try self.emitRaw(evex.vucomisRR(is_f64, a_id, b_id));
                    break :blk .p;
                },
                .ueq => blk: {
                    try self.emitRaw(evex.vucomisRR(is_f64, a_id, b_id));
                    break :blk .e;
                },
                .one => blk: {
                    try self.emitRaw(evex.vucomisRR(is_f64, a_id, b_id));
                    break :blk .ne;
                },
            };
        }
        const tag: Mir.Inst.FixedTag = if (self.has_avx)
            (if (byte_size == 4) .{ .v_ss, .ucomi } else .{ .v_sd, .ucomi })
        else
            (if (byte_size == 4) .{ ._ss, .ucomi } else .{ ._sd, .ucomi });
        const a = xtarget.fpReg(a_pr);
        const b = xtarget.fpReg(b_pr);
        return switch (fcond) {
            .oeq => blk: {
                try self.asmRR(tag, a, b);
                break :blk .z_and_np;
            },
            .une => blk: {
                try self.asmRR(tag, a, b);
                break :blk .nz_or_p;
            },
            .ogt => blk: {
                try self.asmRR(tag, a, b);
                break :blk .a;
            },
            .oge => blk: {
                try self.asmRR(tag, a, b);
                break :blk .ae;
            },
            .olt => blk: {
                try self.asmRR(tag, b, a);
                break :blk .a;
            },
            .ole => blk: {
                try self.asmRR(tag, b, a);
                break :blk .ae;
            },
            .ult => blk: {
                try self.asmRR(tag, a, b);
                break :blk .b;
            },
            .ule => blk: {
                try self.asmRR(tag, a, b);
                break :blk .be;
            },
            .ugt => blk: {
                try self.asmRR(tag, b, a);
                break :blk .b;
            },
            .uge => blk: {
                try self.asmRR(tag, b, a);
                break :blk .be;
            },
            .ord => blk: {
                try self.asmRR(tag, a, b);
                break :blk .np;
            },
            .uno => blk: {
                try self.asmRR(tag, a, b);
                break :blk .p;
            },
            .ueq => blk: {
                try self.asmRR(tag, a, b);
                break :blk .e;
            },
            .one => blk: {
                try self.asmRR(tag, a, b);
                break :blk .ne;
            },
        };
    }

    /// Emits `(v)ucomiss/sd reg, [rbp + disp]` when either `a` (`fold_lhs == true`) or `b`
    /// (`fold_lhs == false`) was folded from a spill slot. Must only be called when
    /// `findFoldableSpill` verified the folded operand matches the `rm` slot of `fcond`.
    fn emitUcomiFolded(
        self: *Emitter,
        byte_size: u8,
        fcond: FCmpCond,
        a_pr: PhysReg,
        b_pr: PhysReg,
        fold_lhs: bool,
        disp: i32,
    ) Allocator.Error!Condition {
        const tag: Mir.Inst.FixedTag = if (self.has_avx)
            (if (byte_size == 4) .{ .v_ss, .ucomi } else .{ .v_sd, .ucomi })
        else
            (if (byte_size == 4) .{ ._ss, .ucomi } else .{ ._sd, .ucomi });
        const reg_pr = if (fold_lhs) b_pr else a_pr;
        if (isHighFp(reg_pr)) {
            try self.emitRaw(evex.vucomisRM(byte_size == 8, fpId(reg_pr), self.frameEvexMem(disp)));
        } else {
            const mem = self.frameMem(disp, xtarget.memSize(byte_size));
            try self.asmRM(tag, xtarget.fpReg(reg_pr), mem);
        }
        return switch (fcond) {
            .oeq => .z_and_np,
            .une => .nz_or_p,
            .ogt => blk: {
                assert(!fold_lhs);
                break :blk .a;
            },
            .oge => blk: {
                assert(!fold_lhs);
                break :blk .ae;
            },
            .olt => blk: {
                assert(fold_lhs);
                break :blk .a;
            },
            .ole => blk: {
                assert(fold_lhs);
                break :blk .ae;
            },
            .ult => blk: {
                assert(!fold_lhs);
                break :blk .b;
            },
            .ule => blk: {
                assert(!fold_lhs);
                break :blk .be;
            },
            .ugt => blk: {
                assert(fold_lhs);
                break :blk .b;
            },
            .uge => blk: {
                assert(fold_lhs);
                break :blk .be;
            },
            .ord => .np,
            .uno => .p,
            .ueq => .e,
            .one => .ne,
        };
    }

    /// Builds a frame-base-relative SIB operand `[rbp/rsp + index*scale + (slot_disp + disp)]`.
    /// `isel.matchStackBase` caps `|disp| <= 16 MiB` and `frame_layout` caps frames at 256 KiB,
    /// so `slot_disp + disp` is guaranteed to fit in signed `i32` without needing `r10`.
    fn stackSibMem(
        self: *const Emitter,
        slot: ir.SlotId,
        index: Register,
        scale: bits.Memory.Scale,
        disp: i32,
        size: bits.Memory.Size,
    ) bits.Memory {
        const total_disp = self.slotDisp(slot, disp);
        assert(index != .rsp);
        return sibMem(self.frameBaseReg(), index, scale, total_disp, size);
    }

    /// Returns true iff `vreg` is defined in `bid` by a non-FP `.load`/`.load_slot`/`.load_sib`
    /// of exact width `byte_size` (`1` or `2`). Because `emitVInst` lowers all narrow GP loads
    /// via `movzx r32, mem` (zero-extending to 64 bits) and regalloc's `move_reg`/`load_spill`
    /// preserve zero-extension, the physical register's upper bits are guaranteed zero.
    fn isBlockLoadZeroExtGP(self: *const Emitter, bid: MBlockId, vreg: mach.VReg, byte_size: u8) bool {
        const vfunc = &self.isel_res.vfunc;
        const blk = vfunc.blockConst(bid);
        for (blk.insts.items) |iid| {
            const vi = vfunc.insts.items[iid.index()];
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            switch (xop) {
                .load, .load_slot, .load_sib => {
                    const vi_ops = vfunc.instOperands(iid);
                    if (vi_ops.len > 0 and vi_ops[0].vreg == vreg) {
                        const m = self.isel_res.mem_ops.items[vi.payload];
                        return !m.is_fp and m.byte_size == byte_size;
                    }
                },
                else => {},
            }
        }
        return false;
    }

    /// Returns true iff `bid` has hoisted `move_reg` edits and NONE of them write a physical
    /// register read by the branch's compare instruction (`ops`/`regs`, excluding any folded
    /// spill operand). When true, emitting the hoisted moves BEFORE `cmp`/`test`/`ucomi` is
    /// semantically identical to emitting them after, while keeping `cmp`/`test` immediately
    /// adjacent to `jcc` so x86-64 CPUs macro-fuse the pair into a single uop.
    fn canEmitHoistedBeforeCmp(
        self: *const Emitter,
        bid: MBlockId,
        ops: []const mach.Operand,
        regs: []const PhysReg,
        folded: ?FoldedSpill,
    ) bool {
        const hr = self.hoist_starts[bid.index()];
        if (hr.len == 0) return false;
        const vfunc = &self.isel_res.vfunc;
        const hoisted = self.hoisted_pool[hr.start .. hr.start + hr.len];
        for (hoisted) |ed| {
            if (ed != .move_reg) return false;
            const m = ed.move_reg;
            for (ops, 0..) |op, oi| {
                if (folded != null and folded.?.op_idx == oi) continue;
                const op_class = vfunc.vregInfo(op.vreg).class;
                if (m.class == op_class and m.dst == regs[oi]) return false;
            }
        }
        return true;
    }

    fn emitHoistedEdits(self: *Emitter, bid: MBlockId) Allocator.Error!void {
        const hr = self.hoist_starts[bid.index()];
        if (hr.len > 0) {
            const hoisted = self.hoisted_pool[hr.start .. hr.start + hr.len];
            try self.emitEdits(hoisted);
            if (editsTouchYmm(hoisted)) self.ymm_dirty = true;
        }
    }

    fn emitCondBranch(
        self: *Emitter,
        bid: MBlockId,
        cc: Condition,
        next_bid: ?MBlockId,
        patches: *std.ArrayListUnmanaged(JmpPatch),
        emit_hoisted: bool,
    ) Allocator.Error!void {
        // Emit any remaining flag-preserving `move_reg` edits hoisted from both branch
        // trampolines (only when they clobber a compare input register; disjoint edits were
        // already emitted before `cmp`/`test` to preserve x86-64 `cmp+jcc` macro-fusion).
        if (emit_hoisted) {
            try self.emitHoistedEdits(bid);
        }
        const succs = self.isel_res.vfunc.blockConst(bid).succs.items;
        const raw_then = succs[0].target;
        const raw_else = succs[1].target;
        const then_bb = self.resolveBypass(raw_then);
        const else_bb = self.resolveBypass(raw_else);
        if (next_bid != null and next_bid.? == else_bb) {
            const j_idx = try self.asmJccPlaceholder(cc);
            try patches.append(self.gpa, .{ .mir_idx = j_idx, .target = then_bb });
        } else if (next_bid != null and next_bid.? == then_bb) {
            const j_idx = try self.asmJccPlaceholder(cc.negate());
            try patches.append(self.gpa, .{ .mir_idx = j_idx, .target = else_bb });
        } else {
            // Neither target is fallthrough (`next_bid`). When `else_bb` is a hot loop backedge
            // (or strictly deeper loop block) while `then_bb` is a forward exit, invert `jcc exit;
            // jmp hdr` -> `jcc_inv hdr; jmp exit` so the hot loop iteration executes ONE branch
            // instead of TWO!
            //
            // Soundness: Restrict inversion to single-`jcc` conditions (`cc != .z_and_np` and
            // `cc != .nz_or_p`). For all single-`jcc` conditions (including single-`jcc` FP `ucomi`
            // conditions `a/na`, `ae/nae`, `b/nb`, `be/nbe`, `e/ne`, `p/np`), `cc.negate()` is the
            // exact EFLAGS complement and preserves full IEEE 754 NaN semantics.
            const cur_pos = self.block_emit_pos[bid.index()];
            const then_pos = self.block_emit_pos[then_bb.index()];
            const else_pos = self.block_emit_pos[else_bb.index()];
            const is_single_jcc = (cc != .z_and_np and cc != .nz_or_p);
            const valid_pos = (cur_pos != std.math.maxInt(u32) and
                then_pos != std.math.maxInt(u32) and
                else_pos != std.math.maxInt(u32));
            const else_is_backedge = valid_pos and else_pos <= cur_pos;
            const then_is_forward = valid_pos and then_pos > cur_pos;
            const then_is_backedge = valid_pos and then_pos <= cur_pos;
            const else_is_forward = valid_pos and else_pos > cur_pos;
            const else_deeper = self.isel_res.vfunc.blockConst(else_bb).loop_depth >
                self.isel_res.vfunc.blockConst(then_bb).loop_depth;
            const invert_to_else = is_single_jcc and ((else_is_backedge and then_is_forward) or
                (else_deeper and !(then_is_backedge and else_is_forward)));

            if (invert_to_else) {
                const j1 = try self.asmJccPlaceholder(cc.negate());
                try patches.append(self.gpa, .{ .mir_idx = j1, .target = else_bb });
                const j2 = try self.asmJmpPlaceholder();
                try patches.append(self.gpa, .{ .mir_idx = j2, .target = then_bb });
            } else {
                const j1 = try self.asmJccPlaceholder(cc);
                try patches.append(self.gpa, .{ .mir_idx = j1, .target = then_bb });
                const j2 = try self.asmJmpPlaceholder();
                try patches.append(self.gpa, .{ .mir_idx = j2, .target = else_bb });
            }
        }
    }

    /// Subtracts `amount` bytes from `rsp`, emitting page-by-page Windows stack probes
    /// via Zig's native MIR probe pseudos whenever `needs_stack_probe` is true and
    /// `amount > 4096`. Uses `r10` (caller-saved and never a parameter register in `.auto`,
    /// `.x86_64_sysv`, or `.x86_64_win`) as the loop counter for large frames (>= 20 KiB).
    fn emitSubRsp(self: *Emitter, amount: u32, needs_stack_probe: bool) Allocator.Error!void {
        if (amount == 0) return;
        const page_size: u32 = 4096;
        // Mirrors `src/codegen/x86_64/Lower.zig:pseudo_probe_adjust_unrolled_max_insts` (5).
        const unrolled_max_pages: u32 = 5;
        if (!needs_stack_probe or amount <= page_size) {
            try self.asmRI_s(.{ ._, .sub }, .rsp, @intCast(amount));
        } else if (amount < page_size * unrolled_max_pages) {
            _ = try self.addInst(.{
                .tag = .pseudo,
                .ops = .pseudo_probe_adjust_unrolled_ri_s,
                .data = .{ .ri = .{ .r1 = .rsp, .i = amount } },
            });
        } else {
            _ = try self.addInst(.{
                .tag = .pseudo,
                .ops = .pseudo_probe_adjust_setup_rri_s,
                .data = .{ .rri = .{ .r1 = .rsp, .r2 = .r10, .i = amount } },
            });
            _ = try self.addInst(.{
                .tag = .pseudo,
                .ops = .pseudo_probe_adjust_loop_rr,
                .data = .{ .rr = .{ .r1 = .rsp, .r2 = .r10 } },
            });
        }
    }

    /// Emits the frameless / `-fomit-frame-pointer` prologue with exact `.eh_frame` CFI updates.
    fn emitFramelessPrologue(self: *Emitter) Allocator.Error!void {
        for (self.saved_gp) |reg| {
            try self.asmR(.{ ._, .push }, reg);
            _ = try self.addInst(.{ .tag = .pseudo, .ops = .pseudo_cfi_adjust_cfa_offset_i_s, .data = .{ .i = .{ .i = 8 } } });
            _ = try self.addInst(.{ .tag = .pseudo, .ops = .pseudo_cfi_rel_offset_ri_s, .data = .{ .ri = .{ .r1 = reg, .i = 0 } } });
        }
        const total_sub: u32 = self.sub_rsp_bytes + self.call_stack_aligned;
        if (total_sub > 0) {
            try self.emitSubRsp(total_sub, false);
            _ = try self.addInst(.{ .tag = .pseudo, .ops = .pseudo_cfi_adjust_cfa_offset_i_s, .data = .{ .i = .{ .i = total_sub } } });
        }
        const xmm_mov_tag: Mir.Inst.FixedTag = if (self.has_avx) .{ .v_dqa, .mov } else .{ ._dqa, .mov };
        for (self.saved_fp, 0..) |reg, fi| {
            const disp = self.saved_fp_base_disp + @as(i32, @intCast(fi)) * 16;
            try self.asmMR(xmm_mov_tag, self.frameMem(disp, .xword), reg);
        }
    }

    /// Restores callee-saved XMM/GP registers and tears down the stack frame without
    /// emitting `ret`, shared by `.ret`, `.tail_call_nav`, and `.tail_call_indirect`.
    fn emitEpilogueFrame(self: *Emitter) Allocator.Error!void {
        if (self.suppress_epilogue) return;
        const total_sub: u32 = self.sub_rsp_bytes + self.call_stack_aligned;
        if (!self.has_frame and self.saved_gp.len == 0 and self.saved_fp.len == 0 and total_sub == 0) return;
        // Restore Win64 callee-saved XMM registers before releasing the stack frame.
        const xmm_mov_tag: Mir.Inst.FixedTag = if (self.has_avx) .{ .v_dqa, .mov } else .{ ._dqa, .mov };
        for (self.saved_fp, 0..) |reg, fi| {
            const disp = if (self.has_frame and !self.locals_use_rsp)
                self.saved_fp_base_disp - @as(i32, @intCast(fi)) * 16
            else
                self.saved_fp_base_disp + @as(i32, @intCast(fi)) * 16;
            try self.asmRM(xmm_mov_tag, reg, self.frameMem(disp, .xword));
        }
        if (self.needs_dynamic_align) {
            assert(self.has_frame);
            if (self.saved_bytes == 0) {
                try self.asmRR(.{ ._, .mov }, .rsp, .rbp);
            } else {
                try self.asmRM(.{ ._, .lea }, .rsp, rbpMem(-self.saved_bytes, .qword));
            }
        } else if (total_sub > 0) {
            try self.asmRI_s(.{ ._, .add }, .rsp, @intCast(total_sub));
        }
        var i: usize = self.saved_gp.len;
        while (i > 0) {
            i -= 1;
            try self.asmR(.{ ._, .pop }, self.saved_gp[i]);
        }
        if (self.has_frame) {
            try self.asmR(.{ ._, .pop }, .rbp);
        }
    }

    fn emitEpilogueAndRet(self: *Emitter) Allocator.Error!void {
        try self.emitEpilogueFrame();
        if (self.ymm_dirty) {
            var returns_ymm = false;
            for (self.ssa_func.ret_types.items) |rt| {
                if (rt == .v256 or rt == .v512) {
                    returns_ymm = true;
                    break;
                }
            }
            if (!returns_ymm) {
                try self.asmNone(.{ .v_, .zeroupper });
            }
        }
        if (self.use_rethunk) {
            const sym = self.rethunk_str orelse blk: {
                const start: u32 = @intCast(self.string_bytes.items.len);
                try self.string_bytes.appendSlice(self.gpa, "__x86_return_thunk\x00");
                const s: Mir.NullTerminatedString = @fromBackingInt(start);
                self.rethunk_str = s;
                break :blk s;
            };
            _ = try self.addInst(.{
                .tag = .j,
                .ops = .extern_func,
                .data = .{ .extern_func = sym },
            });
        } else {
            try self.asmNone(.{ ._, .ret });
        }
    }

    /// Maps each non-`rsp` 64-bit GPR to a dense index `0..14` for `indirect_thunk_strs`.
    fn indirectThunkSlot(reg: Register) ?usize {
        return switch (reg) {
            .rax => 0,
            .rbx => 1,
            .rcx => 2,
            .rdx => 3,
            .rsi => 4,
            .rdi => 5,
            .rbp => 6,
            .r8 => 7,
            .r9 => 8,
            .r10 => 9,
            .r11 => 10,
            .r12 => 11,
            .r13 => 12,
            .r14 => 13,
            .r15 => 14,
            else => null,
        };
    }

    /// Interns `__x86_indirect_thunk_<reg>\x00` once per register inside this function's MIR.
    fn internIndirectThunk(self: *Emitter, reg: Register) Allocator.Error!Mir.NullTerminatedString {
        const slot = indirectThunkSlot(reg).?;
        if (self.indirect_thunk_strs[slot]) |existing| return existing;
        const name = bits.indirectThunkName(reg).?;
        const start: u32 = @intCast(self.string_bytes.items.len);
        try self.string_bytes.ensureUnusedCapacity(self.gpa, name.len + 1);
        self.string_bytes.appendSliceAssumeCapacity(name);
        self.string_bytes.appendAssumeCapacity(0);
        const s: Mir.NullTerminatedString = @fromBackingInt(start);
        self.indirect_thunk_strs[slot] = s;
        return s;
    }

    /// Emits `call` or `jmp` to Linux's external retpoline thunk `__x86_indirect_thunk_<reg>`.
    ///
    /// How: Uses `target_reg`'s dedicated thunk directly when it is a non-`rsp` 64-bit GPR,
    /// avoiding extra moves and preserving every argument register (including `rax` for variadics).
    /// If `target_reg` has no thunk symbol (e.g. `%rsp`), reloads it into ZestSSA's dedicated
    /// unallocated scratch register `.r10` (never `.r11`, which is callee-saved under `.auto`
    /// and integer parameter #3 under kernel `.auto`).
    fn emitIndirectThunk(self: *Emitter, op_tag: Mir.Inst.Tag, target_reg: Register) Allocator.Error!void {
        assert(op_tag == .call or op_tag == .j);
        assert(target_reg.isClass(.general_purpose) and target_reg.size() == .qword);
        const thunk_reg: Register = if (indirectThunkSlot(target_reg) != null)
            target_reg
        else blk: {
            try self.asmRR(.{ ._, .mov }, .r10, target_reg);
            break :blk .r10;
        };
        const sym = try self.internIndirectThunk(thunk_reg);
        _ = try self.addInst(.{
            .tag = op_tag,
            .ops = .extern_func,
            .data = .{ .extern_func = sym },
        });
    }
};

/// Returns `true` iff `edits[idx]` (a `move_reg` from `src` to `dst` in `class`) can safely
/// commute before all earlier unskipped edits `edits[0..idx]` without changing register state.
///
/// Why: Parallel-copy lowering may emit independent moves in different orders on the two arms
/// of a `br_if`; checking that no earlier unskipped edit writes `src` or reads/writes `dst`
/// allows hoisting common moves even when they are not at index 0 of both trampolines.
fn editCommutesToFront(
    edits: []const Edit,
    idx: usize,
    skip_mask: u32,
    class: mach.RegClass,
    src: PhysReg,
    dst: PhysReg,
) bool {
    for (edits[0..idx], 0..) |prev, pi| {
        if ((skip_mask & (@as(u32, 1) << @intCast(pi))) != 0) continue;
        switch (prev) {
            .move_reg => |m| {
                if (m.class == class and (m.dst == src or m.dst == dst or m.src == dst)) return false;
            },
            .load_spill => |l| {
                if (l.class == class and (l.dst == src or l.dst == dst)) return false;
            },
            .store_spill => |s| {
                if (s.class == class and s.src == dst) return false;
            },
            .remat => |r| {
                if (r.class == class and (r.dst == src or r.dst == dst)) return false;
            },
        }
    }
    return true;
}


/// Returns true iff `iid` has any 256-bit or 512-bit virtual register operand, meaning
/// emitting `iid` can touch a YMM/ZMM register and dirty its upper 128+ bits.
fn instTouchesYmm(vfunc: *const mach.VFunc, iid: mach.VInstId) bool {
    for (vfunc.instOperands(iid)) |op| {
        if (vfunc.vregInfo(op.vreg).byte_size >= 32) return true;
    }
    return false;
}

/// Returns true iff `iid` is a non-tail C/auto ABI call that emits `vzeroupper` before
/// calling (when YMM is dirty) and returns with clean upper YMM lanes (neither passing nor
/// returning a 32-byte YMM register).
fn instClearsYmm(vfunc: *const mach.VFunc, iid: mach.VInstId) bool {
    const inst = vfunc.insts.items[iid.index()];
    if (!inst.flags.is_call) return false;
    const xop: X86Op = @fromBackingInt(@intCast(inst.arch_op));
    switch (xop) {
        .call_nav,
        .call_extern_sym,
        .call_indirect,
        .call_indirect_mem,
        .call_memcpy,
        .call_memmove,
        .call_memset,
        => {},
        else => return false,
    }
    return !instTouchesYmm(vfunc, iid);
}

/// Returns true iff any register-allocator edit in `edits` moves, spills, reloads, or
/// rematerializes a 256-bit (32-byte) YMM register.
fn editsTouchYmm(edits: []const Edit) bool {
    return editsTouchYmmSkipping(edits, 0);
}

fn editsTouchYmmSkipping(edits: []const Edit, skip_mask: u64) bool {
    for (edits, 0..) |ed, ei| {
        if (ei < 64 and (skip_mask & (@as(u64, 1) << @intCast(ei))) != 0) continue;
        const bs: u8 = switch (ed) {
            .move_reg => |m| m.byte_size,
            .load_spill => |l| l.byte_size,
            .store_spill => |s| s.byte_size,
            .remat => |r| r.byte_size,
        };
        if (bs >= 32) return true;
    }
    return false;
}

/// Structural invariant guard: legacy SSE and 2/3-byte VEX MIR helpers can only encode
/// `xmm0..xmm15` / `ymm0..ymm15` (never `xmm16..31`, `ymm16..31`, or `zmm0..31`).
fn assertLow16Vec(r: Register) void {
    if (r.class() == .sse) {
        assert(r.size() != .zword);
        assert(r.id() < 32);
    }
}

fn isHighFp(pr: PhysReg) bool {
    return pr.index() >= 16;
}

fn fpId(pr: PhysReg) evex.VReg5 {
    return xtarget.fpRegHwId(pr);
}

fn gpId(pr: PhysReg) evex.GpReg4 {
    return xtarget.gpRegHwId(pr);
}

fn memToEvexAddr(mem: bits.Memory) evex.MemAddr {
    const rm = mem.mod.rm;
    const base_hw: ?evex.GpReg4 = switch (mem.base) {
        .none => null,
        .reg => |r| @intCast(r.enc()),
        else => unreachable,
    };
    const idx_hw: ?evex.GpReg4 = if (rm.index != .none) @intCast(rm.index.enc()) else null;
    const scale_pow: u2 = switch (rm.scale) {
        .@"1" => 0,
        .@"2" => 1,
        .@"4" => 2,
        .@"8" => 3,
    };
    return .{
        .base = base_hw,
        .index = idx_hw,
        .scale = scale_pow,
        .disp = rm.disp,
    };
}

fn elemToEvex(e: ir.VecElem) evex.ElemWidth {
    return switch (e) {
        .i8 => .e8,
        .i16 => .e16,
        .i32, .f32 => .e32,
        .i64, .f64 => .e64,
    };
}

fn shiftKindToEvex(op: ir.VecShiftOp) evex.ShiftKind {
    return switch (op) {
        .shl => .shl,
        .shr_u => .shr_u,
        .shr_s => .shr_s,
    };
}

fn isEvexOnlyVbin(vop: ir.VecBinOp, elem: ir.VecElem) bool {
    if (elem != .i64) return false;
    return switch (vop) {
        .mul, .smin, .smax, .umin, .umax => true,
        else => false,
    };
}

fn vbinToEvexPacked(vop: ir.VecBinOp, elem: ir.VecElem) evex.PackedBinOp {
    return switch (vop) {
        .add => switch (elem) {
            .i8 => .add_i8,
            .i16 => .add_i16,
            .i32 => .add_i32,
            .i64 => .add_i64,
            .f32 => .add_f32,
            .f64 => .add_f64,
        },
        .sub => switch (elem) {
            .i8 => .sub_i8,
            .i16 => .sub_i16,
            .i32 => .sub_i32,
            .i64 => .sub_i64,
            .f32 => .sub_f32,
            .f64 => .sub_f64,
        },
        .mul => switch (elem) {
            .i16 => .mul_i16,
            .i32 => .mul_i32,
            .i64 => .mul_i64,
            .f32 => .mul_f32,
            .f64 => .mul_f64,
            else => unreachable,
        },
        .div => switch (elem) {
            .f32 => .div_f32,
            .f64 => .div_f64,
            else => unreachable,
        },
        .uavg => switch (elem) {
            .i8 => .uavg_i8,
            .i16 => .uavg_i16,
            else => unreachable,
        },
        .maddwd => switch (elem) {
            .i16 => .maddwd,
            else => unreachable,
        },
        .bit_and => if (elem == .i64 or elem == .f64) .and_q else .and_d,
        .bit_or => if (elem == .i64 or elem == .f64) .or_q else .or_d,
        .bit_xor => if (elem == .i64 or elem == .f64) .xor_q else .xor_d,
        .smin => switch (elem) {
            .i8 => .smin_i8,
            .i16 => .smin_i16,
            .i32 => .smin_i32,
            .i64 => .smin_i64,
            else => unreachable,
        },
        .smax => switch (elem) {
            .i8 => .smax_i8,
            .i16 => .smax_i16,
            .i32 => .smax_i32,
            .i64 => .smax_i64,
            else => unreachable,
        },
        .umin => switch (elem) {
            .i8 => .umin_i8,
            .i16 => .umin_i16,
            .i32 => .umin_i32,
            .i64 => .umin_i64,
            else => unreachable,
        },
        .umax => switch (elem) {
            .i8 => .umax_i8,
            .i16 => .umax_i16,
            .i32 => .umax_i32,
            .i64 => .umax_i64,
            else => unreachable,
        },
        .sadd_sat, .ssub_sat => unreachable,
    };
}

/// Maps all 10 `ICmpCond` predicates to EVEX `vpcmp{b,w,d,q}` / `vpcmp{ub,uw,ud,uq}`
/// `(is_unsigned, imm8)` encodings (`0=EQ, 1=LT, 2=LE, 4=NEQ, 5=NLT/GE, 6=NLE/GT`).
fn icmpToEvexVpcmp(ic: ir.ICmpCond) struct { is_unsigned: bool, imm: u8 } {
    return switch (ic) {
        .eq => .{ .is_unsigned = false, .imm = 0 },
        .slt => .{ .is_unsigned = false, .imm = 1 },
        .sle => .{ .is_unsigned = false, .imm = 2 },
        .ne => .{ .is_unsigned = false, .imm = 4 },
        .sge => .{ .is_unsigned = false, .imm = 5 },
        .sgt => .{ .is_unsigned = false, .imm = 6 },
        .ult => .{ .is_unsigned = true, .imm = 1 },
        .ule => .{ .is_unsigned = true, .imm = 2 },
        .uge => .{ .is_unsigned = true, .imm = 5 },
        .ugt => .{ .is_unsigned = true, .imm = 6 },
    };
}

fn fcmpCondImm(fc: ir.FCmpCond) u8 {
    return switch (fc) {
        .oeq => 0,
        .olt => 1,
        .ole => 2,
        .uno => 3,
        .une => 4,
        .uge => 5,
        .ugt => 6,
        .ord => 7,
        .ueq => 8,
        .ult => 9,
        .ule => 10,
        .one => 12,
        .oge => 13,
        .ogt => 14,
    };
}

fn vbinTag256(vop: ir.VecBinOp, elem: ir.VecElem) Mir.Inst.FixedTag {
    return switch (vop) {
        .add => switch (elem) {
            .i8 => .{ .vp_b, .add },
            .i16 => .{ .vp_w, .add },
            .i32 => .{ .vp_d, .add },
            .i64 => .{ .vp_q, .add },
            .f32 => .{ .v_ps, .add },
            .f64 => .{ .v_pd, .add },
        },
        .sub => switch (elem) {
            .i8 => .{ .vp_b, .sub },
            .i16 => .{ .vp_w, .sub },
            .i32 => .{ .vp_d, .sub },
            .i64 => .{ .vp_q, .sub },
            .f32 => .{ .v_ps, .sub },
            .f64 => .{ .v_pd, .sub },
        },
        .mul => switch (elem) {
            .i16 => .{ .vp_w, .mull },
            .i32 => .{ .vp_d, .mull },
            .f32 => .{ .v_ps, .mul },
            .f64 => .{ .v_pd, .mul },
            else => unreachable,
        },
        .div => switch (elem) {
            .f32 => .{ .v_ps, .div },
            .f64 => .{ .v_pd, .div },
            else => unreachable,
        },
        .uavg => switch (elem) {
            .i8 => .{ .vp_b, .avg },
            .i16 => .{ .vp_w, .avg },
            else => unreachable,
        },
        .maddwd => switch (elem) {
            .i16 => .{ .vp_d, .maddw },
            else => unreachable,
        },
        .bit_and => .{ .vp_, .@"and" },
        .bit_or => .{ .vp_, .@"or" },
        .bit_xor => .{ .vp_, .xor },
        .smin => switch (elem) {
            .i8 => .{ .vp_b, .mins },
            .i16 => .{ .vp_w, .mins },
            .i32 => .{ .vp_d, .mins },
            else => unreachable,
        },
        .smax => switch (elem) {
            .i8 => .{ .vp_b, .maxs },
            .i16 => .{ .vp_w, .maxs },
            .i32 => .{ .vp_d, .maxs },
            else => unreachable,
        },
        .umin => switch (elem) {
            .i8 => .{ .vp_b, .minu },
            .i16 => .{ .vp_w, .minu },
            .i32 => .{ .vp_d, .minu },
            else => unreachable,
        },
        .umax => switch (elem) {
            .i8 => .{ .vp_b, .maxu },
            .i16 => .{ .vp_w, .maxu },
            .i32 => .{ .vp_d, .maxu },
            else => unreachable,
        },
        .sadd_sat, .ssub_sat => unreachable,
    };
}

fn vbinTag128(vop: ir.VecBinOp, elem: ir.VecElem) Mir.Inst.FixedTag {
    return switch (vop) {
        .add => switch (elem) {
            .i8 => .{ .p_b, .add },
            .i16 => .{ .p_w, .add },
            .i32 => .{ .p_d, .add },
            .i64 => .{ .p_q, .add },
            .f32 => .{ ._ps, .add },
            .f64 => .{ ._pd, .add },
        },
        .sub => switch (elem) {
            .i8 => .{ .p_b, .sub },
            .i16 => .{ .p_w, .sub },
            .i32 => .{ .p_d, .sub },
            .i64 => .{ .p_q, .sub },
            .f32 => .{ ._ps, .sub },
            .f64 => .{ ._pd, .sub },
        },
        .mul => switch (elem) {
            .i16 => .{ .p_w, .mull },
            .i32 => .{ .p_d, .mull },
            .f32 => .{ ._ps, .mul },
            .f64 => .{ ._pd, .mul },
            else => unreachable,
        },
        .div => switch (elem) {
            .f32 => .{ ._ps, .div },
            .f64 => .{ ._pd, .div },
            else => unreachable,
        },
        .uavg => switch (elem) {
            .i8 => .{ .p_b, .avg },
            .i16 => .{ .p_w, .avg },
            else => unreachable,
        },
        .maddwd => switch (elem) {
            .i16 => .{ .p_d, .maddw },
            else => unreachable,
        },
        .bit_and => .{ .p_, .@"and" },
        .bit_or => .{ .p_, .@"or" },
        .bit_xor => .{ .p_, .xor },
        .smin => switch (elem) {
            .i8 => .{ .p_b, .mins },
            .i16 => .{ .p_w, .mins },
            .i32 => .{ .p_d, .mins },
            else => unreachable,
        },
        .smax => switch (elem) {
            .i8 => .{ .p_b, .maxs },
            .i16 => .{ .p_w, .maxs },
            .i32 => .{ .p_d, .maxs },
            else => unreachable,
        },
        .umin => switch (elem) {
            .i8 => .{ .p_b, .minu },
            .i16 => .{ .p_w, .minu },
            .i32 => .{ .p_d, .minu },
            else => unreachable,
        },
        .umax => switch (elem) {
            .i8 => .{ .p_b, .maxu },
            .i16 => .{ .p_w, .maxu },
            .i32 => .{ .p_d, .maxu },
            else => unreachable,
        },
        .sadd_sat, .ssub_sat => unreachable,
    };
}

const Signedness = enum { unsigned, signed };
const SimdEncoding = enum { sse, vex };

fn vloadExtTag(src: ir.VecElem, dst: ir.VecElem, signedness: Signedness, encoding: SimdEncoding) Mir.Inst.FixedTag {
    const op: Mir.Inst.Tag = switch (src) {
        .i8 => switch (signedness) {
            .signed => .movsxb,
            .unsigned => .movzxb,
        },
        .i16 => switch (signedness) {
            .signed => .movsxw,
            .unsigned => .movzxw,
        },
        .i32 => switch (signedness) {
            .signed => .movsxd,
            .unsigned => .movzxd,
        },
        else => unreachable,
    };
    const fix: Mir.Inst.Fixes = switch (dst) {
        .i16 => switch (encoding) {
            .vex => .vp_w,
            .sse => .p_w,
        },
        .i32 => switch (encoding) {
            .vex => .vp_d,
            .sse => .p_d,
        },
        .i64 => switch (encoding) {
            .vex => .vp_q,
            .sse => .p_q,
        },
        else => unreachable,
    };
    return .{ fix, op };
}

fn rbpMem(disp: i32, size: bits.Memory.Size) bits.Memory {
    return .{
        .base = .{ .reg = .rbp },
        .mod = .{ .rm = .{ .size = size, .disp = disp } },
    };
}

pub fn regMem(base: Register, disp: i32, size: bits.Memory.Size) bits.Memory {
    return .{
        .base = .{ .reg = base },
        .mod = .{ .rm = .{ .size = size, .disp = disp } },
    };
}

fn sibMem(base: Register, index: Register, scale: bits.Memory.Scale, disp: i32, size: bits.Memory.Size) bits.Memory {
    return .{
        .base = .{ .reg = base },
        .mod = .{ .rm = .{ .size = size, .index = index, .scale = scale, .disp = disp } },
    };
}

fn isTestZeroSafe(c: ICmpCond) bool {
    _ = c;
    // `test r, r` clears `CF=0, OF=0` and sets `ZF=(r==0), SF=msb(r), PF=parity(r[7:0])`,
    // matching `cmp $0, r` identically for all 10 signed and unsigned predicates.
    return true;
}

fn icmpToCond(c: ICmpCond) Condition {
    return switch (c) {
        .eq => .e,
        .ne => .ne,
        .slt => .l,
        .sle => .le,
        .sgt => .g,
        .sge => .ge,
        .ult => .b,
        .ule => .be,
        .ugt => .a,
        .uge => .ae,
    };
}

fn fitsImm32ForCmp(val: u64, byte_size: u8) ?i32 {
    return switch (byte_size) {
        1 => @as(i8, @bitCast(@as(u8, @truncate(val)))),
        2 => @as(i16, @bitCast(@as(u16, @truncate(val)))),
        4 => @as(i32, @bitCast(@as(u32, @truncate(val)))),
        8 => blk: {
            const s: i64 = @bitCast(val);
            if (s >= std.math.minInt(i32) and s <= std.math.maxInt(i32)) break :blk @intCast(s);
            break :blk null;
        },
        else => null,
    };
}

test {
    _ = @import("emit_mir_test.zig");
    _ = @import("diff_fuzz_test.zig");
}
