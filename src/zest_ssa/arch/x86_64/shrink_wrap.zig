//! Cold-call shrink-wrapping analysis and partition planner for ZestSSA x86_64 MIR emission.
//!
//! Partitions frameless functions without incoming stack arguments into a push-free fast
//! region `F` (CFA = `rsp+8`) and a cold region `C` (post-prologue), using:
//! - Deferrable entry-arg / `bb0` callee-saved GP copy analysis (`DeferredCsCopy`)
//! - Forward-closure single-exit shrink-wrapping (zero `C -> F` edges)
//! - Fallback O(V + E) iterative Tarjan SCC cold-rejoining partitioning (`C -> F` rejoin stubs)
//! - Dead deferred-register restore elision for terminal `.ret` rejoin targets (`targetIgnoresDeferred`)

const std = @import("std");
const Allocator = std.mem.Allocator;

const Mir = @import("../../../codegen/x86_64/Mir.zig");
const mach = @import("../../mach.zig");
const regalloc = @import("../../regalloc.zig");
const xtarget = @import("target.zig");
const isel = @import("isel.zig");
const block_order = @import("block_order.zig");

const X86Op = isel.X86Op;
const PhysReg = mach.PhysReg;
const MBlockId = mach.MBlockId;
const Edit = regalloc.Edit;

/// Slice descriptor into `hoisted_pool` for a block's hoisted pre-terminator edits.
pub const HoistRange = struct {
    start: u32 = 0,
    len: u32 = 0,
};

/// Describes an entry callee-saved GP save deferred from `bb0` into cold-entry prologue stubs
/// so the fast region `F` reads the original caller-saved register directly without pushes.
pub const DeferredCsCopy = struct {
    cs: PhysReg,
    orig: PhysReg,
    entry_iid: mach.VInstId,
    edit_idx: u8,
    /// True when deferred from a `bb0` single-def GP instruction (4.0b) whose def is remapped
    /// directly to `orig` in `F`; false when deferred from an `entry_args` after-edit (4.0).
    is_bb0_def: bool = false,
};

/// Follows empty-block bypass forwarding chains to the ultimate target block.
pub inline fn resolveBypass(bypass_target: []const MBlockId, bid: MBlockId) MBlockId {
    var cur = bid;
    var steps: usize = 0;
    while (bypass_target[cur.index()] != .none and steps < bypass_target.len) : (steps += 1) {
        cur = bypass_target[cur.index()];
    }
    return cur;
}

/// Owned cold-call shrink-wrapping plan produced before MIR prologue and block emission.
pub const ShrinkWrapPlan = struct {
    in_cold: []bool,
    cold_entry_targets: std.ArrayListUnmanaged(MBlockId) = .empty,
    cold_entry_mir: []Mir.Inst.Index,
    cold_exit_targets: std.ArrayListUnmanaged(MBlockId) = .empty,
    cold_exit_mir: []Mir.Inst.Index,
    shrink_wrapped: bool = false,
    allow_cold_rejoin: bool = false,
    deferred_copies: [15]DeferredCsCopy = undefined,
    deferred_len: usize = 0,
    cs_remap_active: bool = false,
    cs_remap_tbl: [16]PhysReg,
    deferred_entry_skip_mask: u64 = 0,
    deferred_entry_iid: mach.VInstId = .none,

    pub fn deinit(self: *ShrinkWrapPlan, gpa: Allocator) void {
        gpa.free(self.in_cold);
        self.cold_entry_targets.deinit(gpa);
        gpa.free(self.cold_entry_mir);
        self.cold_exit_targets.deinit(gpa);
        gpa.free(self.cold_exit_mir);
    }

    /// Computes the shrink-wrapping partition for `vfunc`. On success with `shrink_wrapped == true`,
    /// reorders `emit_order` in place to `[F blocks] ++ [C blocks]` and updates `block_emit_pos`.
    pub fn plan(
        gpa: Allocator,
        vfunc: *const mach.VFunc,
        isel_res: *const isel.IselResult,
        alloc: *const regalloc.AllocResult,
        emit_order: []MBlockId,
        block_emit_pos: []u32,
        bypass_target: []const MBlockId,
        has_frame: bool,
        has_prologue_work: bool,
        sub_rsp_bytes: u32,
        call_stack_aligned: u32,
        saved_gp_mask: u64,
        saved_fp_mask: u64,
        has_saved_fp: bool,
        target_entry_edits: []const []const Edit,
        hoist_ranges: []const HoistRange,
        hoisted_pool: []const Edit,
        tramp_skip_mask: []const u32,
    ) Allocator.Error!ShrinkWrapPlan {
        const num_blocks = vfunc.blocks.items.len;
        const in_cold = try gpa.alloc(bool, num_blocks);
        errdefer gpa.free(in_cold);
        @memset(in_cold, false);

        var cold_entry_targets: std.ArrayListUnmanaged(MBlockId) = .empty;
        errdefer cold_entry_targets.deinit(gpa);

        const cold_entry_mir = try gpa.alloc(Mir.Inst.Index, num_blocks);
        errdefer gpa.free(cold_entry_mir);
        @memset(cold_entry_mir, std.math.maxInt(Mir.Inst.Index));

        var cold_exit_targets: std.ArrayListUnmanaged(MBlockId) = .empty;
        errdefer cold_exit_targets.deinit(gpa);

        const cold_exit_mir = try gpa.alloc(Mir.Inst.Index, num_blocks);
        errdefer gpa.free(cold_exit_mir);
        @memset(cold_exit_mir, std.math.maxInt(Mir.Inst.Index));

        var shrink_wrapped = false;
        var allow_cold_rejoin = false;
        var deferred_copies: [15]DeferredCsCopy = undefined;
        var deferred_len: usize = 0;
        var cs_remap_active = false;
        var cs_remap_tbl: [16]PhysReg = undefined;
        for (0..16) |ri| cs_remap_tbl[ri] = PhysReg.fromIndex(@intCast(ri));
        var deferred_entry_skip_mask: u64 = 0;
        var deferred_entry_iid: mach.VInstId = .none;

        if (!has_frame and !isel_res.has_arg_addr and has_prologue_work and alloc.rpo_blocks.len >= 2) {

            // 4.0 Detect deferrable entry-argument callee-saved GP saves (`mov rbx, rsi` right after
            //     `entry_args` in `bb0`). Deferring these copies from `bb0` into the cold-entry stub
            //     (and remapping reads of `cs` -> `orig` inside `F`) lets real SysV functions like
            //     PostgreSQL's `AllocSetFree` / `ResourceOwnerRemember` take a completely push-free,
            //     copy-free fast path!
            const raw_entry_bid = emit_order[0];
            var cand_deferred: [15]DeferredCsCopy = undefined;
            var cand_len: usize = 0;
            var cand_cs_mask: u64 = 0;
            var cand_orig_mask: u64 = 0;
            var entry_arg_iid: mach.VInstId = .none;
            {
                const eblk = vfunc.blockConst(raw_entry_bid);
                for (eblk.insts.items) |iid| {
                    const vi = vfunc.insts.items[iid.index()];
                    if (@as(X86Op, @fromBackingInt(@intCast(vi.arch_op))) != .entry_args) continue;
                    entry_arg_iid = iid;
                    const a_eds = alloc.afterInstEdits(iid);
                    for (a_eds, 0..) |ed, ei| {
                        if (ei >= 64 or ed != .move_reg) continue;
                        const m = ed.move_reg;
                        if (m.class != .gp) continue;
                        if ((m.dst.mask() & saved_gp_mask) == 0) continue;
                        if ((m.src.mask() & saved_gp_mask) != 0) continue;
                        if (m.src == xtarget.gp.r10) continue;
                        if ((cand_cs_mask & m.dst.mask()) != 0) continue;
                        if ((cand_orig_mask & m.src.mask()) != 0) continue;
                        if (cand_len < cand_deferred.len) {
                            cand_deferred[cand_len] = .{
                                .cs = m.dst,
                                .orig = m.src,
                                .entry_iid = iid,
                                .edit_idx = @intCast(ei),
                            };
                            cand_cs_mask |= m.dst.mask();
                            cand_orig_mask |= m.src.mask();
                            cand_len += 1;
                        }
                    }
                    break;
                }
            }
            // 4.0b Generalize beyond `entry_args` after-edits to pure single-def GP instructions in
            //      `bb0` (`mov_imm`, `sym_addr`, `sym_uav`, `load_rip`, `lea_add_imm`, `lea_add`,
            //      `mov_rr`, `load`, `load_sib`, `zext`, `sext`, `trunc`) whose def is a callee-saved
            //      GP reg (e.g. PG `AllocSetFree` computing `lea -0x8(%rbx), %r15` in `bb0` right
            //      after `mov %rdi, %rbx`, or `GetCurrentTransactionId` loading `ShmemVariableCache`
            //      into `%rbx`). Remap `cs -> tmp` (a caller-saved reg untouched across candidate fast
            //      blocks) inside `F`, and emit `mov cs, tmp` in the cold-entry stub!
            var any_bb0_def = false;
            var deferred_def_iids_mask: [15]mach.VInstId = @splat(.none);
            {
                const eblk = vfunc.blockConst(raw_entry_bid);
                var bb0_written_gp: u64 = 0;
                for (eblk.insts.items) |iid| {
                    if (alloc.isInstRematSkipped(vfunc, iid)) continue;
                    const vi = vfunc.insts.items[iid.index()];
                    bb0_written_gp |= vi.clobbers_gp;
                    const ops = vfunc.instOperands(iid);
                    const regs = alloc.operand_regs[vi.operands.start .. vi.operands.start + vi.operands.len];
                    for (ops, regs) |op, pr| {
                        if (op.kind != .use and vfunc.vregInfo(op.vreg).class == .gp) {
                            bb0_written_gp |= pr.mask();
                        }
                    }
                    for (alloc.beforeInstEdits(iid)) |ed| switch (ed) {
                        .move_reg => |m| if (m.class == .gp) {
                            bb0_written_gp |= m.dst.mask();
                        },
                        .load_spill => |l| if (l.class == .gp) {
                            bb0_written_gp |= l.dst.mask();
                        },
                        .remat => |rm| if (rm.class == .gp) {
                            bb0_written_gp |= rm.dst.mask();
                        },
                        .store_spill => {},
                    };
                    for (alloc.afterInstEdits(iid)) |ed| switch (ed) {
                        .move_reg => |m| if (m.class == .gp) {
                            bb0_written_gp |= m.dst.mask();
                        },
                        .load_spill => |l| if (l.class == .gp) {
                            bb0_written_gp |= l.dst.mask();
                        },
                        .remat => |rm| if (rm.class == .gp) {
                            bb0_written_gp |= rm.dst.mask();
                        },
                        .store_spill => {},
                    };
                }
                // Also collect caller-saved GP regs written in other non-call, non-stack blocks so
                // `4.0b` prefers a temp reg completely untouched across the entire fast path `F`
                // (e.g. `AllocSetFree`'s fast path writes `rax`/`rcx`/`rdx` while `rsi`/`r8`/`r9`/`r11`
                // remain free).
                var non_call_written_gp: u64 = bb0_written_gp;
                for (emit_order) |bid| {
                    if (bid == raw_entry_bid) continue;
                    const blk = vfunc.blockConst(bid);
                    var blk_has_call_or_stack = false;
                    var blk_written: u64 = 0;
                    for (blk.insts.items) |iid| {
                        if (alloc.isInstRematSkipped(vfunc, iid)) continue;
                        const vi = vfunc.insts.items[iid.index()];
                        const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
                        switch (xop) {
                            .call_nav, .call_extern_sym, .call_indirect, .call_indirect_mem, .call_memcpy, .call_memmove, .call_memset, .stack_addr, .arg_addr, .load_arg, .call_arg_addr, .load_slot, .store_slot, .store_slot_imm, .atomic_store_sc_slot => {
                                blk_has_call_or_stack = true;
                                break;
                            },
                            else => {},
                        }
                        blk_written |= vi.clobbers_gp;
                        const ops = vfunc.instOperands(iid);
                        const regs = alloc.operand_regs[vi.operands.start .. vi.operands.start + vi.operands.len];
                        for (ops, regs) |op, pr| {
                            if (op.kind != .use and vfunc.vregInfo(op.vreg).class == .gp) {
                                blk_written |= pr.mask();
                            }
                        }
                    }
                    if (!blk_has_call_or_stack) non_call_written_gp |= blk_written;
                }
                // Prefer REX-free caller-saved regs (`rsi, rdi, rcx, rdx, rax`) before `r8, r9, r11`.
                const caller_cands = [_]PhysReg{
                    xtarget.gp.rsi, xtarget.gp.rdi, xtarget.gp.rcx, xtarget.gp.rdx,
                    xtarget.gp.r8,  xtarget.gp.r9,  xtarget.gp.r11, xtarget.gp.rax,
                };
                for (eblk.insts.items) |iid| {
                    if (alloc.isInstRematSkipped(vfunc, iid)) continue;
                    const vi = vfunc.insts.items[iid.index()];
                    const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
                    switch (xop) {
                        .mov_imm, .sym_addr, .sym_uav, .load_rip, .lea_add_imm, .lea_add, .lea_scale, .lea_sib, .zext, .sext, .trunc => {},
                        .load, .load_sib => {
                            if (isel_res.mem_ops.items[vi.payload].slot != .none) continue;
                        },
                        else => continue,
                    }
                    if (vi.operands.len == 0 or vi.clobbers_gp != 0 or vi.clobbers_fp != 0) continue;
                    const ops = vfunc.instOperands(iid);
                    const regs = alloc.operand_regs[vi.operands.start .. vi.operands.start + vi.operands.len];
                    if (ops[0].kind != .def or vfunc.vregInfo(ops[0].vreg).class != .gp) continue;
                    const cs = regs[0];
                    if ((cs.mask() & saved_gp_mask) == 0) continue;
                    if ((cand_cs_mask & cs.mask()) != 0) continue;
                    // Ensure all source operands are pure `.use` and don't read an un-deferred CS reg
                    // (or `cs` itself) or a floating-point CS reg.
                    var uses_ok = true;
                    for (ops[1..], regs[1..]) |op, pr| {
                        if (op.kind != .use) {
                            uses_ok = false;
                            break;
                        }
                        const is_gp = vfunc.vregInfo(op.vreg).class == .gp;
                        if (is_gp) {
                            if ((pr.mask() & (saved_gp_mask & ~cand_cs_mask)) != 0) {
                                uses_ok = false;
                                break;
                            }
                        } else if ((pr.mask() & saved_fp_mask) != 0) {
                            uses_ok = false;
                            break;
                        }
                    }
                    if (!uses_ok) continue;
                    // Reject if before/after edits on this instruction touch `cs` or spills.
                    var edits_ok = true;
                    for (alloc.beforeInstEdits(iid)) |ed| switch (ed) {
                        .load_spill, .store_spill => edits_ok = false,
                        .move_reg => |m| if (m.class == .gp and (m.dst == cs or m.src == cs)) {
                            edits_ok = false;
                        },
                        .remat => |rm| if (rm.class == .gp and rm.dst == cs) {
                            edits_ok = false;
                        },
                    };
                    for (alloc.afterInstEdits(iid)) |ed| switch (ed) {
                        .load_spill, .store_spill => edits_ok = false,
                        .move_reg => |m| if (m.class == .gp and (m.dst == cs or m.src == cs)) {
                            edits_ok = false;
                        },
                        .remat => |rm| if (rm.class == .gp and rm.dst == cs) {
                            edits_ok = false;
                        },
                    };
                    if (!edits_ok) continue;
                    // Pick a caller-saved GP reg untouched across all non-call blocks first, falling
                    // back to one untouched in `bb0` (still validated across `F` by `vinstTouchFrame`).
                    var free_tmp: ?PhysReg = null;
                    for (caller_cands) |c| {
                        if ((vfunc.target.gp_caller_saved & c.mask()) == 0) continue;
                        if ((non_call_written_gp & c.mask()) == 0 and (cand_orig_mask & c.mask()) == 0) {
                            free_tmp = c;
                            break;
                        }
                    }
                    if (free_tmp == null) {
                        for (caller_cands) |c| {
                            if ((vfunc.target.gp_caller_saved & c.mask()) == 0) continue;
                            if ((bb0_written_gp & c.mask()) == 0 and (cand_orig_mask & c.mask()) == 0) {
                                free_tmp = c;
                                break;
                            }
                        }
                    }
                    if (free_tmp) |tmp| {
                        if (cand_len < cand_deferred.len) {
                            cand_deferred[cand_len] = .{
                                .cs = cs,
                                .orig = tmp,
                                .entry_iid = iid,
                                .edit_idx = 0,
                                .is_bb0_def = true,
                            };
                            deferred_def_iids_mask[cand_len] = iid;
                            cand_cs_mask |= cs.mask();
                            cand_orig_mask |= tmp.mask();
                            cand_len += 1;
                            any_bb0_def = true;
                        }
                    }
                }
            }
            const effective_gp_mask_for_sw = saved_gp_mask & ~cand_cs_mask;

            const sw_helpers = struct {
                fn editsTouchFrame(vf: *const mach.VFunc, eds: []const Edit, skip_mask: u64, gp_m: u64, fp_m: u64) bool {
                    for (eds, 0..) |ed, ei| {
                        if (ei < 64 and (skip_mask & (@as(u64, 1) << @intCast(ei))) != 0) continue;
                        switch (ed) {
                            .load_spill, .store_spill => return true,
                            .move_reg => |m| {
                                const mask = if (m.class == .gp) gp_m else fp_m;
                                if ((m.src.mask() & mask) != 0 or (m.dst.mask() & mask) != 0) return true;
                            },
                            .remat => |rm| {
                                // Rematerialized stack/arg address calculations depend on the active
                                // stack frame layout and must execute in `C`.
                                const rm_op: X86Op = @fromBackingInt(@intCast(vf.insts.items[rm.inst.index()].arch_op));
                                if (rm_op == .stack_addr or rm_op == .arg_addr or rm_op == .call_arg_addr) return true;
                                const mask = if (rm.class == .gp) gp_m else fp_m;
                                if ((rm.dst.mask() & mask) != 0) return true;
                            },
                        }
                    }
                    return false;
                }
                fn editsWriteMask(eds: []const Edit, skip_mask: u64, gp_write_mask: u64) bool {
                    for (eds, 0..) |ed, ei| {
                        if (ei < 64 and (skip_mask & (@as(u64, 1) << @intCast(ei))) != 0) continue;
                        switch (ed) {
                            .store_spill => {},
                            .load_spill => |l| if (l.class == .gp and (l.dst.mask() & gp_write_mask) != 0) return true,
                            .move_reg => |m| if (m.class == .gp and (m.dst.mask() & gp_write_mask) != 0) return true,
                            .remat => |rm| if (rm.class == .gp and (rm.dst.mask() & gp_write_mask) != 0) return true,
                        }
                    }
                    return false;
                }
                /// Verifies that a sibling tail call's `beforeInstEdits` neither overwrites any
                /// deferred callee-saved register nor clobbers a backing caller-saved `orig` register
                /// before a later edit or deferred `.use` operand reads it through `remap`.
                fn tailCallBeforeEditsSafe(
                    vf: *const mach.VFunc,
                    al: *const regalloc.AllocResult,
                    iid: mach.VInstId,
                    b_eds: []const Edit,
                    remap: *const [16]PhysReg,
                    def_cs_m: u64,
                    orig_m: u64,
                ) bool {
                    if (editsWriteMask(b_eds, 0, def_cs_m)) return false;
                    var written_orig: u64 = 0;
                    for (b_eds) |ed| switch (ed) {
                        .load_spill, .store_spill => return false,
                        .move_reg => |m| {
                            if (m.class == .gp) {
                                const eff_src = if (m.src.index() < 16) remap[m.src.index()] else m.src;
                                if ((eff_src.mask() & written_orig) != 0) return false;
                                if ((m.dst.mask() & orig_m) != 0) written_orig |= m.dst.mask();
                            }
                        },
                        .remat => |rm| {
                            if (rm.class == .gp and (rm.dst.mask() & orig_m) != 0) {
                                written_orig |= rm.dst.mask();
                            }
                        },
                    };
                    if (written_orig != 0) {
                        const vi = vf.insts.items[iid.index()];
                        const ops = vf.instOperands(iid);
                        const regs = al.operand_regs[vi.operands.start .. vi.operands.start + vi.operands.len];
                        for (ops, regs) |op, pr| {
                            if (op.kind != .use or vf.vregInfo(op.vreg).class != .gp) continue;
                            if ((pr.mask() & def_cs_m) != 0 and pr.index() < 16) {
                                if ((remap[pr.index()].mask() & written_orig) != 0) return false;
                            }
                        }
                    }
                    return true;
                }
                fn vinstTouchFrame(
                    vf: *const mach.VFunc,
                    ir_res: *const isel.IselResult,
                    al: *const regalloc.AllocResult,
                    iid: mach.VInstId,
                    gp_m: u64,
                    fp_m: u64,
                    def_cs_m: u64,
                    orig_m: u64,
                    def_is_deferred_bb0: bool,
                ) bool {
                    const vi = vf.insts.items[iid.index()];
                    if ((vi.clobbers_gp & (gp_m | def_cs_m)) != 0 or (vi.clobbers_fp & fp_m) != 0) return true;
                    const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
                    const is_tail_call = block_order.isTailCallOp(xop);
                    if (!is_tail_call and xop != .entry_args and (vi.clobbers_gp & orig_m) != 0) return true;
                    if (def_cs_m != 0 and vi.operands.len > 32) return true;
                    switch (xop) {
                        // Non-tail calls and explicit stack-frame operations must execute in `C`.
                        .call_nav, .call_extern_sym, .call_indirect, .call_indirect_mem, .call_memcpy, .call_memmove, .call_memset, .stack_addr, .arg_addr, .load_arg, .call_arg_addr, .load_slot, .store_slot, .store_slot_imm, .atomic_store_sc_slot => return true,
                        .load, .load_sib, .load_rip, .movbe_load, .store, .store_sib, .store_rip, .movbe_store, .atomic_store_sc, .atomic_store_sc_sib, .atomic_store_sc_rip, .crc32_mem, .crc32_sib => {
                            if (ir_res.mem_ops.items[vi.payload].slot != .none) return true;
                        },
                        .prefetch_mem, .prefetch_sib => {
                            if (ir_res.prefetch_ops.items[vi.payload].mem.slot != .none) return true;
                        },
                        .store_imm, .store_sib_imm, .store_imm_rip => {
                            if (ir_res.store_imm_ops.items[vi.payload].mem.slot != .none) return true;
                        },
                        .gp_alu_mem, .gp_alu_sib => {
                            if (ir_res.gp_alu_mem_ops.items[vi.payload].mem.slot != .none) return true;
                        },
                        .gp_rmw_mem, .gp_rmw_sib => {
                            if (ir_res.gp_rmw_mem_ops.items[vi.payload].mem.slot != .none) return true;
                        },
                        .vbin_mem, .vbin_sib => {
                            if (ir_res.vbin_mem_ops.items[vi.payload].mem.slot != .none) return true;
                        },
                        .fma_mem, .fma_sib => {
                            if (ir_res.fma_mem_ops.items[vi.payload].mem.slot != .none) return true;
                        },
                        .vsplat_mem, .vsplat_sib => {
                            if (ir_res.vsplat_mem_ops.items[vi.payload].mem.slot != .none) return true;
                        },
                        .vload_ext_mem, .vload_ext_sib => {
                            if (ir_res.vload_ext_ops.items[vi.payload].mem.slot != .none) return true;
                        },
                        .vstore_trunc_mem, .vstore_trunc_sib => {
                            if (ir_res.vstore_trunc_ops.items[vi.payload].mem.slot != .none) return true;
                        },
                        .br_if_icmp_mem, .br_if_icmp_sib, .br_if_icmp_mem_imm, .br_if_icmp_sib_imm, .br_if_test_mem_imm, .br_if_test_sib_imm => {
                            if (ir_res.cmp_ops.items[vi.payload].slot != .none) return true;
                        },
                        else => {},
                    }
                    const ops = vf.instOperands(iid);
                    const regs = al.operand_regs[vi.operands.start .. vi.operands.start + vi.operands.len];
                    // Exact match with `emitVInst`'s zero-instruction cast elision: only treat an
                    // in-place same-width cast as non-modifying when `emitVInst` emits ZERO instructions
                    // (never `.sext`, never `4->4` without `src_zero_ext_32`, never narrow `zext`
                    // without `src_zero_ext_narrow`).
                    const is_noop_cast = blk_nc: {
                        if ((xop != .trunc and xop != .zext) or ops.len != 2 or regs[0] != regs[1]) break :blk_nc false;
                        const c = ir_res.cast_ops.items[vi.payload];
                        if (c.src_bytes != c.dst_bytes) break :blk_nc false;
                        if (c.src_bytes == 8) break :blk_nc true;
                        if (c.src_bytes == 4) break :blk_nc c.src_zero_ext_32;
                        break :blk_nc xop == .zext and c.src_zero_ext_narrow;
                    };
                    for (ops, regs) |op, pr| {
                        const is_gp = vf.vregInfo(op.vreg).class == .gp;
                        const mask = if (is_gp) gp_m else fp_m;
                        if ((pr.mask() & mask) != 0) return true;
                        if (is_gp and op.kind != .use and !is_noop_cast) {
                            // A deferred callee-saved reg may only be read (never redefined) in `F`,
                            // except at the deferred `bb0` def itself (whose def is remapped to `orig`).
                            if (!def_is_deferred_bb0 and (pr.mask() & def_cs_m) != 0) return true;
                            if (xop != .entry_args and !is_tail_call and (pr.mask() & orig_m) != 0) return true;
                        }
                    }
                    return false;
                }
                /// Returns true iff `iid` writes or clobbers any register in `gp_write_mask`.
                fn vinstWritesMask(
                    vf: *const mach.VFunc,
                    al: *const regalloc.AllocResult,
                    iid: mach.VInstId,
                    gp_write_mask: u64,
                ) bool {
                    if (gp_write_mask == 0) return false;
                    const vi = vf.insts.items[iid.index()];
                    if ((vi.clobbers_gp & gp_write_mask) != 0) return true;
                    const ops = vf.instOperands(iid);
                    const regs = al.operand_regs[vi.operands.start .. vi.operands.start + vi.operands.len];
                    for (ops, regs) |op, pr| {
                        if (op.kind != .use and vf.vregInfo(op.vreg).class == .gp and (pr.mask() & gp_write_mask) != 0) {
                            return true;
                        }
                    }
                    return false;
                }
                /// Returns true iff `iid` reads any register in `gp_read_mask` directly.
                fn vinstReadsMask(
                    vf: *const mach.VFunc,
                    al: *const regalloc.AllocResult,
                    iid: mach.VInstId,
                    gp_read_mask: u64,
                ) bool {
                    if (gp_read_mask == 0) return false;
                    const vi = vf.insts.items[iid.index()];
                    const ops = vf.instOperands(iid);
                    const regs = al.operand_regs[vi.operands.start .. vi.operands.start + vi.operands.len];
                    for (ops, regs) |op, pr| {
                        if (op.kind == .use and vf.vregInfo(op.vreg).class == .gp and (pr.mask() & gp_read_mask) != 0) {
                            return true;
                        }
                    }
                    return false;
                }
                /// Returns true iff any edit reads a GP register in `gp_read_mask` directly.
                fn editsReadMask(eds: []const Edit, gp_read_mask: u64) bool {
                    if (gp_read_mask == 0) return false;
                    for (eds) |ed| switch (ed) {
                        .move_reg => |m| if (m.class == .gp and (m.src.mask() & gp_read_mask) != 0) return true,
                        .store_spill => |s| if (s.class == .gp and (s.src.mask() & gp_read_mask) != 0) return true,
                        else => {},
                    };
                    return false;
                }
            };

            var cand_skip_mask: u64 = 0;
            var cand_remap_tbl: [16]PhysReg = undefined;
            for (0..16) |ri| cand_remap_tbl[ri] = PhysReg.fromIndex(@intCast(ri));
            for (cand_deferred[0..cand_len]) |dc| {
                if (!dc.is_bb0_def) {
                    cand_skip_mask |= (@as(u64, 1) << @intCast(dc.edit_idx));
                }
                cand_remap_tbl[dc.cs.index()] = dc.orig;
            }

            // Run classification once with deferred copies enabled (if any), and if `raw_entry_bid`
            // itself fails (e.g. an instruction in `F` clobbers `orig`), retry with zero deferred copies.
            const max_attempts: usize = if (cand_len > 0) 2 else 1;
            var attempt: usize = 0;
            while (attempt < max_attempts) : (attempt += 1) {
                const use_defer = (cand_len > 0 and attempt == 0);
                const gp_m = if (use_defer) effective_gp_mask_for_sw else saved_gp_mask;
                const def_cs_m = if (use_defer) cand_cs_mask else 0;
                const orig_m = if (use_defer) cand_orig_mask else 0;
                const forbid_write_m = def_cs_m | orig_m;

                @memset(in_cold, false);
                var bfs_q: std.ArrayListUnmanaged(MBlockId) = .empty;
                defer bfs_q.deinit(gpa);
                for (emit_order) |bid| {
                    const bi = bid.index();
                    const blk = vfunc.blockConst(bid);
                    var is_bad = sw_helpers.editsTouchFrame(vfunc, target_entry_edits[bi], 0, gp_m, saved_fp_mask) or
                        (use_defer and sw_helpers.editsWriteMask(target_entry_edits[bi], 0, forbid_write_m));
                    if (!is_bad) {
                        const hr = hoist_ranges[bi];
                        if (hr.len > 0) {
                            const h_eds = hoisted_pool[hr.start .. hr.start + hr.len];
                            if (sw_helpers.editsTouchFrame(vfunc, h_eds, 0, gp_m, saved_fp_mask) or
                                (use_defer and sw_helpers.editsWriteMask(h_eds, 0, forbid_write_m)))
                            {
                                is_bad = true;
                            }
                        }
                    }
                    if (!is_bad and blk.succs.items.len == 1 and
                        (blk.is_trampoline or regalloc.AllocResult.edgePlacement(vfunc, bid) == .before_terminator))
                    {
                        const e_eds = alloc.edgeEdits(bid, 0);
                        if (sw_helpers.editsTouchFrame(vfunc, e_eds, 0, gp_m, saved_fp_mask) or
                            (use_defer and sw_helpers.editsWriteMask(e_eds, 0, forbid_write_m)))
                        {
                            is_bad = true;
                        }
                    }
                    if (!is_bad) {
                        for (blk.insts.items) |iid| {
                            if (alloc.isInstRematSkipped(vfunc, iid)) continue;
                            const b_eds = alloc.beforeInstEdits(iid);
                            const a_eds = alloc.afterInstEdits(iid);
                            const a_skip = if (use_defer and iid == entry_arg_iid) cand_skip_mask else 0;
                            const vi = vfunc.insts.items[iid.index()];
                            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
                            const is_tail_call = block_order.isTailCallOp(xop);
                            var is_def_bb0 = false;
                            if (use_defer and any_bb0_def) {
                                for (deferred_def_iids_mask[0..cand_len]) |di| {
                                    if (di == iid) {
                                        is_def_bb0 = true;
                                        break;
                                    }
                                }
                            }
                            const bad_b_defer = use_defer and (if (is_tail_call)
                                !sw_helpers.tailCallBeforeEditsSafe(vfunc, alloc, iid, b_eds, &cand_remap_tbl, def_cs_m, orig_m)
                            else
                                sw_helpers.editsWriteMask(b_eds, 0, forbid_write_m));
                            if (sw_helpers.editsTouchFrame(vfunc, b_eds, 0, gp_m, saved_fp_mask) or
                                sw_helpers.editsTouchFrame(vfunc, a_eds, a_skip, gp_m, saved_fp_mask) or
                                bad_b_defer or
                                (use_defer and sw_helpers.editsWriteMask(a_eds, a_skip, forbid_write_m)) or
                                sw_helpers.vinstTouchFrame(vfunc, isel_res, alloc, iid, gp_m, saved_fp_mask, def_cs_m, orig_m, is_def_bb0))
                            {
                                is_bad = true;
                                break;
                            }
                        }
                    }
                    if (is_bad) {
                        in_cold[bi] = true;
                        try bfs_q.append(gpa, bid);
                    }
                }

                // Forward BFS closure over bypassed successors guarantees ZERO edges `C -> F`.
                var q_i: usize = 0;
                while (q_i < bfs_q.items.len) : (q_i += 1) {
                    const u = bfs_q.items[q_i];
                    for (vfunc.blockConst(u).succs.items) |edge| {
                        const v = resolveBypass(bypass_target, edge.target);
                        if (!in_cold[v.index()]) {
                            in_cold[v.index()] = true;
                            try bfs_q.append(gpa, v);
                        }
                    }
                }

                var fast_has_exit = false;
                if (!in_cold[raw_entry_bid.index()]) {
                    for (emit_order) |bid| {
                        if (in_cold[bid.index()]) continue;
                        const blk = vfunc.blockConst(bid);
                        if (blk.insts.items.len == 0) continue;
                        const top: X86Op = @fromBackingInt(@intCast(vfunc.insts.items[blk.insts.items[blk.insts.items.len - 1].index()].arch_op));
                        if (top == .ret or block_order.isTailCallOp(top)) {
                            fast_has_exit = true;
                            break;
                        }
                    }
                }

                if (fast_has_exit) {
                    shrink_wrapped = true;
                    if (use_defer) {
                        deferred_len = cand_len;
                        deferred_copies = cand_deferred;
                        deferred_entry_iid = entry_arg_iid;
                        deferred_entry_skip_mask = cand_skip_mask;
                        cs_remap_active = true;
                        for (deferred_copies[0..deferred_len]) |dc| {
                            cs_remap_tbl[dc.cs.index()] = dc.orig;
                        }
                    }
                    break;
                }

                // Fallback: cold-rejoining shrink-wrapping (e.g. PG `ResourceOwnerRemember`:
                // cold `errstart`/`errfinish` error block that rejoins the fast tail block!).
                // Re-seed `in_cold` WITHOUT forward-closing `C -> F` edges; require:
                //   1. No saved XMM regs (`saved_fp.len == 0`) so cold-exit stubs stay tiny GP-only.
                //   2. Entry block is in `F` and `F` has at least one exit (`ret` / tail call).
                //   3. No instruction or edit in `C` overwrites any deferred `cs` register (so each
                //      `cs` faithfully holds its original entry `orig` value on every `C -> F` exit).
                //   4. No `C -> F` edge edit writes `orig` or `cs`, and no `C -> raw_entry_bid` edge
                //      exists when deferred entry-arg copies are active.
                if (!has_saved_fp) {
                    @memset(in_cold, false);
                    var any_cold_rejoin = false;
                    for (emit_order) |bid| {
                        const bi = bid.index();
                        const blk = vfunc.blockConst(bid);
                        var is_bad = sw_helpers.editsTouchFrame(vfunc, target_entry_edits[bi], 0, gp_m, saved_fp_mask) or
                            (use_defer and sw_helpers.editsWriteMask(target_entry_edits[bi], 0, forbid_write_m));
                        if (!is_bad) {
                            const hr = hoist_ranges[bi];
                            if (hr.len > 0) {
                                const h_eds = hoisted_pool[hr.start .. hr.start + hr.len];
                                if (sw_helpers.editsTouchFrame(vfunc, h_eds, 0, gp_m, saved_fp_mask) or
                                    (use_defer and sw_helpers.editsWriteMask(h_eds, 0, forbid_write_m)))
                                {
                                    is_bad = true;
                                }
                            }
                        }
                        if (!is_bad and blk.succs.items.len == 1 and
                            (blk.is_trampoline or regalloc.AllocResult.edgePlacement(vfunc, bid) == .before_terminator))
                        {
                            const e_eds = alloc.edgeEdits(bid, 0);
                            if (sw_helpers.editsTouchFrame(vfunc, e_eds, 0, gp_m, saved_fp_mask) or
                                (use_defer and sw_helpers.editsWriteMask(e_eds, 0, forbid_write_m)))
                            {
                                is_bad = true;
                            }
                        }
                        if (!is_bad) {
                            for (blk.insts.items) |iid| {
                                if (alloc.isInstRematSkipped(vfunc, iid)) continue;
                                const b_eds = alloc.beforeInstEdits(iid);
                                const a_eds = alloc.afterInstEdits(iid);
                                const a_skip = if (use_defer and iid == entry_arg_iid) cand_skip_mask else 0;
                                const vi = vfunc.insts.items[iid.index()];
                                const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
                                const is_tail_call = block_order.isTailCallOp(xop);
                                var is_def_bb0 = false;
                                if (use_defer and any_bb0_def) {
                                    for (deferred_def_iids_mask[0..cand_len]) |di| {
                                        if (di == iid) {
                                            is_def_bb0 = true;
                                            break;
                                        }
                                    }
                                }
                                const bad_b_defer = use_defer and (if (is_tail_call)
                                    !sw_helpers.tailCallBeforeEditsSafe(vfunc, alloc, iid, b_eds, &cand_remap_tbl, def_cs_m, orig_m)
                                else
                                    sw_helpers.editsWriteMask(b_eds, 0, forbid_write_m));
                                if (sw_helpers.editsTouchFrame(vfunc, b_eds, 0, gp_m, saved_fp_mask) or
                                    sw_helpers.editsTouchFrame(vfunc, a_eds, a_skip, gp_m, saved_fp_mask) or
                                    bad_b_defer or
                                    (use_defer and sw_helpers.editsWriteMask(a_eds, a_skip, forbid_write_m)) or
                                    sw_helpers.vinstTouchFrame(vfunc, isel_res, alloc, iid, gp_m, saved_fp_mask, def_cs_m, orig_m, is_def_bb0))
                                {
                                    is_bad = true;
                                    break;
                                }
                            }
                        }
                        if (is_bad) {
                            in_cold[bi] = true;
                            any_cold_rejoin = true;
                        }
                    }
                    // Close `in_cold` under all `C -> ... -> F -> ... -> C` paths in ONE exact pass:
                    // any block both reachable from `C` and able to reach `C` must stay in `C`,
                    // guaranteeing that once a `cold_exit_stub` pops callee-saved registers on a
                    // `C -> F` exit, control can NEVER re-enter `C` with clobbered `C`-live regs
                    // (e.g. PG `save_ps_display_args`).
                    // Only allow `bb0` zero-use CS deferral (`4.0b`) on non-rejoining cold exits
                    // (e.g. `GetCurrentTransactionId`); never wrap hot rejoin calls like
                    // `StartTransactionCommand` in cold-rejoin trampolines.
                    var rejoin_ok = any_cold_rejoin and !in_cold[raw_entry_bid.index()] and !(use_defer and any_bb0_def);
                    if (rejoin_ok) {
                        const from_cold = try gpa.alloc(bool, num_blocks);
                        defer gpa.free(from_cold);
                        @memset(from_cold, false);
                        const to_cold = try gpa.alloc(bool, num_blocks);
                        defer gpa.free(to_cold);
                        @memset(to_cold, false);

                        var fwd_q: std.ArrayListUnmanaged(MBlockId) = .empty;
                        defer fwd_q.deinit(gpa);
                        var bwd_q: std.ArrayListUnmanaged(MBlockId) = .empty;
                        defer bwd_q.deinit(gpa);

                        // Build reverse edges over bypassed successors.
                        const rev_counts = try gpa.alloc(u32, num_blocks);
                        defer gpa.free(rev_counts);
                        @memset(rev_counts, 0);
                        for (emit_order) |u| {
                            const bi = u.index();
                            if (in_cold[bi]) {
                                from_cold[bi] = true;
                                to_cold[bi] = true;
                                try fwd_q.append(gpa, u);
                                try bwd_q.append(gpa, u);
                            }
                            for (vfunc.blockConst(u).succs.items) |edge| {
                                const v = resolveBypass(bypass_target, edge.target);
                                rev_counts[v.index()] += 1;
                            }
                        }
                        const rev_offsets = try gpa.alloc(u32, num_blocks + 1);
                        defer gpa.free(rev_offsets);
                        rev_offsets[0] = 0;
                        for (0..num_blocks) |i| rev_offsets[i + 1] = rev_offsets[i] + rev_counts[i];
                        const rev_preds = try gpa.alloc(MBlockId, rev_offsets[num_blocks]);
                        defer gpa.free(rev_preds);
                        @memset(rev_counts, 0);
                        for (emit_order) |u| {
                            for (vfunc.blockConst(u).succs.items) |edge| {
                                const vi = resolveBypass(bypass_target, edge.target).index();
                                rev_preds[rev_offsets[vi] + rev_counts[vi]] = u;
                                rev_counts[vi] += 1;
                            }
                        }

                        var qi: usize = 0;
                        while (qi < fwd_q.items.len) : (qi += 1) {
                            const u = fwd_q.items[qi];
                            for (vfunc.blockConst(u).succs.items) |edge| {
                                const v = resolveBypass(bypass_target, edge.target);
                                if (!from_cold[v.index()]) {
                                    from_cold[v.index()] = true;
                                    try fwd_q.append(gpa, v);
                                }
                            }
                        }
                        qi = 0;
                        while (qi < bwd_q.items.len) : (qi += 1) {
                            const v = bwd_q.items[qi];
                            const vi = v.index();
                            for (rev_preds[rev_offsets[vi]..rev_offsets[vi + 1]]) |u| {
                                if (!to_cold[u.index()]) {
                                    to_cold[u.index()] = true;
                                    try bwd_q.append(gpa, u);
                                }
                            }
                        }
                        // Close `in_cold` under `C -> ... -> F -> ... -> C` paths.
                        // General rule: any block both reachable from `C` and able to reach `C` is
                        // pulled into `C` so exiting `C` never pops callee-saved regs or tears down
                        // stack frame state needed by a later `C` block.
                        //
                        // Pure-leaf cold-rejoin exception (e.g. PG `ResourceOwnerEnlarge`
                        // and `ResourceOwnerForget`):
                        // When `sub_rsp_bytes == 0 and call_stack_aligned == 0` (ZERO stack frame
                        // state, pure GP push/pop only!), an `F` block `bi` (`from_cold && to_cold`)
                        // with ZERO non-deferred callee-saved GP / deferred `orig` registers live-in
                        // AND not in the same SCC as any `in_cold` block (allowing pure-leaf loops
                        // wholly inside `F`, while forbidding `C <-> F` cycles) can safely remain in
                        // `F`: `cold_exit_stub(bi)` restores `dc.orig = dc.cs` and pops `saved_gp`
                        // back to entry state, and any later `F -> C2` transition re-runs
                        // `cold_entry_stub(C2)` cleanly — unlocking 0-push fast returns!
                        const allow_dag_f_mid = (sub_rsp_bytes == 0 and call_stack_aligned == 0);
                        var live_in_gp: ?[]u64 = null;
                        defer if (live_in_gp) |lg| gpa.free(lg);
                        if (allow_dag_f_mid) {
                            const lg = try gpa.alloc(u64, num_blocks);
                            @memset(lg, 0);
                            live_in_gp = lg;

                            const liveness_helpers = struct {
                                fn stepEditsBwd(eds: []const Edit, skip_mask: u32, live: *u64) void {
                                    var ei: usize = eds.len;
                                    while (ei > 0) {
                                        ei -= 1;
                                        if (ei < 32 and (skip_mask & (@as(u32, 1) << @intCast(ei))) != 0) continue;
                                        switch (eds[ei]) {
                                            .move_reg => |m| if (m.class == .gp) {
                                                live.* &= ~m.dst.mask();
                                                live.* |= m.src.mask();
                                            },
                                            .load_spill => |l| if (l.class == .gp) {
                                                live.* &= ~l.dst.mask();
                                            },
                                            .store_spill => |s| if (s.class == .gp) {
                                                live.* |= s.src.mask();
                                            },
                                            .remat => |r| if (r.class == .gp) {
                                                live.* &= ~r.dst.mask();
                                            },
                                        }
                                    }
                                }
                            };

                            var lv_changed = true;
                            while (lv_changed) {
                                lv_changed = false;
                                var ri: usize = emit_order.len;
                                while (ri > 0) {
                                    ri -= 1;
                                    const bid = emit_order[ri];
                                    const bi = bid.index();
                                    const blk = vfunc.blockConst(bid);
                                    var cur_live: u64 = 0;
                                    for (blk.succs.items) |edge| {
                                        cur_live |= lg[resolveBypass(bypass_target, edge.target).index()];
                                    }
                                    if (blk.is_trampoline) {
                                        // Non-bypassed trampolines skip hoisted edits via `tramp_skip_mask[bi]`,
                                        // and may ALSO hold `mach_licm`-hoisted `blk.insts` (e.g. `movabs` in
                                        // `ResourceOwnerEnlarge` loop preheaders) executed BEFORE `edgeEdits`.
                                        if (blk.succs.items.len == 1) {
                                            liveness_helpers.stepEditsBwd(alloc.edgeEdits(bid, 0), tramp_skip_mask[bi], &cur_live);
                                        }
                                    } else {
                                        // `hoisted_pool[bi]` executes at block EXIT (around the conditional branch).
                                        const hr = hoist_ranges[bi];
                                        if (hr.len > 0) {
                                            liveness_helpers.stepEditsBwd(hoisted_pool[hr.start .. hr.start + hr.len], 0, &cur_live);
                                        }
                                    }
                                    const has_before_term_edge = !blk.is_trampoline and blk.succs.items.len == 1 and
                                        regalloc.AllocResult.edgePlacement(vfunc, bid) == .before_terminator;
                                    var ii: usize = blk.insts.items.len;
                                    while (ii > 0) {
                                        ii -= 1;
                                        const iid = blk.insts.items[ii];
                                        if (alloc.isInstRematSkipped(vfunc, iid)) continue;
                                        liveness_helpers.stepEditsBwd(alloc.afterInstEdits(iid), 0, &cur_live);
                                        const vi = vfunc.insts.items[iid.index()];
                                        const ops = vfunc.instOperands(iid);
                                        const regs = alloc.operand_regs[vi.operands.start .. vi.operands.start + vi.operands.len];
                                        // Kill full-width (>= 4B) non-early GP defs & clobbers first.
                                        cur_live &= ~vi.clobbers_gp;
                                        for (ops, regs) |op, pr| {
                                            if (op.kind == .def and pr != .none) {
                                                const info = vfunc.vregInfo(op.vreg);
                                                if (info.class == .gp and info.byte_size >= 4) {
                                                    cur_live &= ~pr.mask();
                                                }
                                            }
                                        }
                                        // Then mark all GP uses live.
                                        for (ops, regs) |op, pr| {
                                            if (op.kind == .use and pr != .none and vfunc.vregInfo(op.vreg).class == .gp) {
                                                cur_live |= pr.mask();
                                            }
                                        }
                                        liveness_helpers.stepEditsBwd(alloc.beforeInstEdits(iid), 0, &cur_live);
                                        // Forward emission runs `.before_terminator` edge edits immediately before
                                        // the terminator, so backward liveness steps them immediately after it.
                                        if (vi.flags.is_terminator and has_before_term_edge) {
                                            liveness_helpers.stepEditsBwd(alloc.edgeEdits(bid, 0), 0, &cur_live);
                                        }
                                    }
                                    liveness_helpers.stepEditsBwd(target_entry_edits[bi], 0, &cur_live);
                                    if (cur_live != lg[bi]) {
                                        lg[bi] = cur_live;
                                        lv_changed = true;
                                    }
                                }
                            }
                        }

                        // Forbid keeping `bi` in `F` whenever any non-deferred callee-saved GP reg OR
                        // any deferred `orig` reg is live-in: `cold_exit_stub(bi)` pops `saved_gp` AND
                        // overwrites every `dc.orig` with `dc.cs` (`mov orig, cs`), which would clobber
                        // a `C1`-computed value live in `orig` across `bi` into `C2`.
                        const forbidden_f_mid_live_in = (saved_gp_mask & ~def_cs_m) | orig_m;

                        // Step 1: Pull into `in_cold` any `from_cold && to_cold` block that cannot
                        // safely stay in `F` due to stack frame state or forbidden live-in GP regs.
                        // Note: adding nodes from `from_cold ∩ to_cold` into `in_cold` leaves both
                        // `from_cold` and `to_cold` mathematically invariant.
                        for (emit_order) |bid| {
                            const bi = bid.index();
                            if (in_cold[bi] or !(from_cold[bi] and to_cold[bi])) continue;
                            if (!allow_dag_f_mid or (live_in_gp.?[bi] & forbidden_f_mid_live_in) != 0) {
                                in_cold[bi] = true;
                            }
                        }

                        // Step 2: Single O(V + E) iterative Tarjan SCC pass over the
                        // bypassed CFG to pull every block sharing a cycle with any `in_cold` block
                        // into `in_cold`. Pure-leaf loops wholly inside `F` (e.g. PG
                        // `ResourceOwnerForget`'s inline array search loop `C1 -> F_loop <-> F_loop
                        // -> C2` / fast `ret`) form `in_cold`-free SCCs and stay in `F` with 0 pushes
                        // and 0 pops; any `F` block in an SCC containing an `in_cold` block is pulled
                        // into `in_cold` so prologue/epilogue stubs NEVER run inside a loop.
                        if (allow_dag_f_mid) {
                            const DfsFrame = struct { u: u32, edge_i: u32 };
                            const disc = try gpa.alloc(u32, num_blocks);
                            defer gpa.free(disc);
                            @memset(disc, 0);
                            const low = try gpa.alloc(u32, num_blocks);
                            defer gpa.free(low);
                            const on_stack = try gpa.alloc(bool, num_blocks);
                            defer gpa.free(on_stack);
                            @memset(on_stack, false);
                            var tarjan_stack: std.ArrayListUnmanaged(u32) = .empty;
                            defer tarjan_stack.deinit(gpa);
                            var dfs_stack: std.ArrayListUnmanaged(DfsFrame) = .empty;
                            defer dfs_stack.deinit(gpa);
                            try tarjan_stack.ensureTotalCapacity(gpa, num_blocks);
                            try dfs_stack.ensureTotalCapacity(gpa, num_blocks);

                            var timer: u32 = 0;
                            for (emit_order) |start_bid| {
                                const s = start_bid.index();
                                if (disc[s] != 0) continue;
                                timer += 1;
                                disc[s] = timer;
                                low[s] = timer;
                                on_stack[s] = true;
                                tarjan_stack.appendAssumeCapacity(s);
                                dfs_stack.appendAssumeCapacity(.{ .u = s, .edge_i = 0 });

                                while (dfs_stack.items.len > 0) {
                                    const top_idx = dfs_stack.items.len - 1;
                                    const u = dfs_stack.items[top_idx].u;
                                    const ei = dfs_stack.items[top_idx].edge_i;
                                    const succs = vfunc.blockConst(MBlockId.fromIndex(u)).succs.items;
                                    if (ei < succs.len) {
                                        dfs_stack.items[top_idx].edge_i = ei + 1;
                                        const v = resolveBypass(bypass_target, succs[ei].target).index();
                                        if (disc[v] == 0) {
                                            timer += 1;
                                            disc[v] = timer;
                                            low[v] = timer;
                                            on_stack[v] = true;
                                            tarjan_stack.appendAssumeCapacity(v);
                                            dfs_stack.appendAssumeCapacity(.{ .u = v, .edge_i = 0 });
                                        } else if (on_stack[v]) {
                                            if (disc[v] < low[u]) low[u] = disc[v];
                                        }
                                    } else {
                                        _ = dfs_stack.pop();
                                        if (dfs_stack.items.len > 0) {
                                            const parent = dfs_stack.items[dfs_stack.items.len - 1].u;
                                            if (low[u] < low[parent]) low[parent] = low[u];
                                        }
                                        if (low[u] == disc[u]) {
                                            // Find start of this SCC on `tarjan_stack` and check if any member is in `in_cold`.
                                            var scc_start = tarjan_stack.items.len;
                                            var scc_has_cold = false;
                                            while (scc_start > 0) {
                                                scc_start -= 1;
                                                const m = tarjan_stack.items[scc_start];
                                                if (in_cold[m]) scc_has_cold = true;
                                                if (m == u) break;
                                            }
                                            for (tarjan_stack.items[scc_start..]) |m| {
                                                on_stack[m] = false;
                                                if (scc_has_cold) in_cold[m] = true;
                                            }
                                            tarjan_stack.shrinkRetainingCapacity(scc_start);
                                        }
                                    }
                                }
                            }

                            // Step 3: Pull into `in_cold` any `from_cold && to_cold` block
                            // that is NOT reachable from `raw_entry_bid` strictly within `F`. A block
                            // dominated by `C` can never execute on a push-free fast path; keeping it
                            // in `F` would only add a pointless `C1 -> cold_exit_stub (pop) -> F_mid
                            // -> cold_entry_stub (push) -> C2` round-trip.
                            if (!in_cold[raw_entry_bid.index()]) {
                                const fast_reach = try gpa.alloc(bool, num_blocks);
                                defer gpa.free(fast_reach);
                                @memset(fast_reach, false);
                                var fr_q: std.ArrayListUnmanaged(MBlockId) = .empty;
                                defer fr_q.deinit(gpa);
                                fast_reach[raw_entry_bid.index()] = true;
                                try fr_q.append(gpa, raw_entry_bid);
                                var fr_i: usize = 0;
                                while (fr_i < fr_q.items.len) : (fr_i += 1) {
                                    const u = fr_q.items[fr_i];
                                    for (vfunc.blockConst(u).succs.items) |edge| {
                                        const v = resolveBypass(bypass_target, edge.target);
                                        if (!in_cold[v.index()] and !fast_reach[v.index()]) {
                                            fast_reach[v.index()] = true;
                                            try fr_q.append(gpa, v);
                                        }
                                    }
                                }
                                for (emit_order) |bid| {
                                    const bi = bid.index();
                                    if (!in_cold[bi] and from_cold[bi] and to_cold[bi] and !fast_reach[bi]) {
                                        in_cold[bi] = true;
                                    }
                                }
                            }
                        }
                        rejoin_ok = !in_cold[raw_entry_bid.index()];
                        // In any `F_post` block (`from_cold && !in_cold`), forbid direct reads of
                        // `orig_m` (because `cold_exit_stub` overwrites every `dc.orig` with `dc.cs`,
                        // which would clobber a value computed into `dc.orig` inside `C` — e.g. PG
                        // `timeout_ffi.insert_timeout` passing `&active_timeouts` in `rsi`!).
                        if (rejoin_ok and use_defer) {
                            for (emit_order) |bid| {
                                const bi = bid.index();
                                if (in_cold[bi] or !from_cold[bi]) continue;
                                if (sw_helpers.editsReadMask(target_entry_edits[bi], orig_m)) {
                                    rejoin_ok = false;
                                    break;
                                }
                                const hr = hoist_ranges[bi];
                                if (hr.len > 0 and sw_helpers.editsReadMask(hoisted_pool[hr.start .. hr.start + hr.len], orig_m)) {
                                    rejoin_ok = false;
                                    break;
                                }
                                const blk = vfunc.blockConst(bid);
                                if (blk.succs.items.len == 1 and
                                    (blk.is_trampoline or regalloc.AllocResult.edgePlacement(vfunc, bid) == .before_terminator) and
                                    sw_helpers.editsReadMask(alloc.edgeEdits(bid, 0), orig_m))
                                {
                                    rejoin_ok = false;
                                    break;
                                }
                                for (blk.insts.items) |iid| {
                                    if (alloc.isInstRematSkipped(vfunc, iid)) continue;
                                    const vi = vfunc.insts.items[iid.index()];
                                    const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
                                    const is_tail_call = block_order.isTailCallOp(xop);
                                    var inst_orig_m = orig_m;
                                    if (is_tail_call) {
                                        // `tailCallBeforeEditsSafe` already verified any `orig_m` written in
                                        // `beforeInstEdits` is a `mov orig, cs` (identity in `F`), so the tail
                                        // call's own read of that `orig` arg does not observe a `C`-computed reg.
                                        for (alloc.beforeInstEdits(iid)) |ed| switch (ed) {
                                            .move_reg => |m| if (m.class == .gp) {
                                                inst_orig_m &= ~m.dst.mask();
                                            },
                                            else => {},
                                        };
                                    }
                                    if (sw_helpers.editsReadMask(alloc.beforeInstEdits(iid), orig_m) or
                                        sw_helpers.editsReadMask(alloc.afterInstEdits(iid), orig_m) or
                                        sw_helpers.vinstReadsMask(vfunc, alloc, iid, inst_orig_m))
                                    {
                                        rejoin_ok = false;
                                        break;
                                    }
                                }
                                if (!rejoin_ok) break;
                            }
                        }
                    }
                    if (rejoin_ok) {
                        // Require at least one exit (`ret` / tail call) reachable from `raw_entry_bid`
                        // strictly within `F` (so unconditional `F -> C -> F_post` paths like
                        // `bb0 -> bb_cold -> bb_ret` are NOT spuriously shrink-wrapped!).
                        var rejoin_fast_exit = false;
                        {
                            const fast_vis = try gpa.alloc(bool, num_blocks);
                            defer gpa.free(fast_vis);
                            @memset(fast_vis, false);
                            var fast_q: std.ArrayListUnmanaged(MBlockId) = .empty;
                            defer fast_q.deinit(gpa);
                            fast_vis[raw_entry_bid.index()] = true;
                            try fast_q.append(gpa, raw_entry_bid);
                            var fqi: usize = 0;
                            while (fqi < fast_q.items.len) : (fqi += 1) {
                                const fb = fast_q.items[fqi];
                                const fblk = vfunc.blockConst(fb);
                                if (fblk.insts.items.len > 0) {
                                    const top: X86Op = @fromBackingInt(@intCast(vfunc.insts.items[fblk.insts.items[fblk.insts.items.len - 1].index()].arch_op));
                                    if (top == .ret or block_order.isTailCallOp(top)) {
                                        rejoin_fast_exit = true;
                                    }
                                }
                                for (fblk.succs.items) |edge| {
                                    const fv = resolveBypass(bypass_target, edge.target);
                                    if (!in_cold[fv.index()] and !fast_vis[fv.index()]) {
                                        fast_vis[fv.index()] = true;
                                        try fast_q.append(gpa, fv);
                                    }
                                }
                            }
                        }
                        for (emit_order) |bid| {
                            const bi = bid.index();
                            const blk = vfunc.blockConst(bid);
                            if (!in_cold[bi]) continue;
                            if (use_defer) {
                                // `C` MAY modify `def_cs_m` (e.g. PostgreSQL `lappend` assigning
                                // `list = palloc(...)` into deferred `%rbx` before rejoining the
                                // fast tail block): `cold_exit_stub` runs `mov orig, cs` before
                                // popping `saved_gp`, transferring the updated value directly into
                                // `F`'s remapped `orig` register. We only forbid `C -> F` edge edits
                                // from writing `orig_m` (which `cold_exit_stub` immediately overwrites)
                                // and forbid `C -> raw_entry_bid` backedges.
                                if (blk.succs.items.len == 1 and
                                    (blk.is_trampoline or regalloc.AllocResult.edgePlacement(vfunc, bid) == .before_terminator))
                                {
                                    const e_eds = alloc.edgeEdits(bid, 0);
                                    const tgt = resolveBypass(bypass_target, blk.succs.items[0].target);
                                    if (!in_cold[tgt.index()] and sw_helpers.editsWriteMask(e_eds, 0, orig_m)) {
                                        rejoin_ok = false;
                                        break;
                                    }
                                }
                                for (blk.succs.items) |edge| {
                                    const v = resolveBypass(bypass_target, edge.target);
                                    if (!in_cold[v.index()] and v == raw_entry_bid) {
                                        rejoin_ok = false;
                                        break;
                                    }
                                }
                                if (!rejoin_ok) break;
                            }
                        }
                        if (!rejoin_fast_exit) rejoin_ok = false;
                    }
                    if (rejoin_ok) {
                        shrink_wrapped = true;
                        allow_cold_rejoin = true;
                        if (use_defer) {
                            deferred_len = cand_len;
                            deferred_copies = cand_deferred;
                            deferred_entry_iid = entry_arg_iid;
                            deferred_entry_skip_mask = cand_skip_mask;
                            cs_remap_active = true;
                            for (deferred_copies[0..deferred_len]) |dc| {
                                cs_remap_tbl[dc.cs.index()] = dc.orig;
                            }
                        }
                        break;
                    }
                }
                @memset(in_cold, false);
            }

            if (shrink_wrapped) {
                // Partition `emit_order` into `[all F blocks] ++ [all C blocks]` keeping relative order!
                var part_order: std.ArrayListUnmanaged(MBlockId) = .empty;
                defer part_order.deinit(gpa);
                try part_order.ensureTotalCapacity(gpa, emit_order.len);
                for (emit_order) |bid| {
                    if (!in_cold[bid.index()]) part_order.appendAssumeCapacity(bid);
                }
                for (emit_order) |bid| {
                    if (in_cold[bid.index()]) part_order.appendAssumeCapacity(bid);
                }
                @memcpy(emit_order, part_order.items);
                for (emit_order, 0..) |bid, oi| {
                    block_emit_pos[bid.index()] = @intCast(oi);
                }

                // Collect cold-entry targets `v in C` entered from `F` (and cold-exit targets
                // `v in F` re-entered from `C` when `allow_cold_rejoin` is active).
                const seen_cold_entry = try gpa.alloc(bool, num_blocks);
                defer gpa.free(seen_cold_entry);
                @memset(seen_cold_entry, false);
                const seen_cold_exit = try gpa.alloc(bool, num_blocks);
                defer gpa.free(seen_cold_exit);
                @memset(seen_cold_exit, false);
                for (emit_order) |u| {
                    const u_cold = in_cold[u.index()];
                    for (vfunc.blockConst(u).succs.items) |edge| {
                        const v = resolveBypass(bypass_target, edge.target);
                        if (!u_cold and in_cold[v.index()]) {
                            if (!seen_cold_entry[v.index()]) {
                                seen_cold_entry[v.index()] = true;
                                try cold_entry_targets.append(gpa, v);
                            }
                        } else if (allow_cold_rejoin and u_cold and !in_cold[v.index()]) {
                            if (!seen_cold_exit[v.index()]) {
                                seen_cold_exit[v.index()] = true;
                                try cold_exit_targets.append(gpa, v);
                            }
                        }
                    }
                }
                if (cold_entry_targets.items.len == 0) {
                    shrink_wrapped = false;
                    allow_cold_rejoin = false;
                    cs_remap_active = false;
                    deferred_len = 0;
                    cold_exit_targets.clearRetainingCapacity();
                    @memset(in_cold, false);
                }
            }
        }


        return .{
            .in_cold = in_cold,
            .cold_entry_targets = cold_entry_targets,
            .cold_entry_mir = cold_entry_mir,
            .cold_exit_targets = cold_exit_targets,
            .cold_exit_mir = cold_exit_mir,
            .shrink_wrapped = shrink_wrapped,
            .allow_cold_rejoin = allow_cold_rejoin,
            .deferred_copies = deferred_copies,
            .deferred_len = deferred_len,
            .cs_remap_active = cs_remap_active,
            .cs_remap_tbl = cs_remap_tbl,
            .deferred_entry_skip_mask = deferred_entry_skip_mask,
            .deferred_entry_iid = deferred_entry_iid,
        };
    }
};

/// Returns true iff `tgt` (a fast-region `F` rejoin target) is a terminal `.ret` block
/// whose entry/hoisted/instruction edits and `.use` operands never read any register
/// in `deferred_mask` (`dc.cs` or `dc.orig`), making `mov orig, cs` in `cold_exit_stub`
/// completely dead.
pub fn targetIgnoresDeferred(
    vf: *const mach.VFunc,
    al: *const regalloc.AllocResult,
    te_edits: []const []const Edit,
    h_ranges: []const HoistRange,
    h_pool: []const Edit,
    tgt: MBlockId,
    deferred_mask: u64,
) bool {
    if (deferred_mask == 0) return true;
    const tblk = vf.blockConst(tgt);
    if (tblk.succs.items.len != 0 or tblk.insts.items.len == 0) return false;
    const last_op: X86Op = @fromBackingInt(@intCast(vf.insts.items[tblk.insts.items[tblk.insts.items.len - 1].index()].arch_op));
    if (last_op != .ret) return false;
    const ti = tgt.index();
    for (te_edits[ti]) |ed| switch (ed) {
        .move_reg => |m| if (m.class == .gp and (m.src.mask() & deferred_mask) != 0) return false,
        .store_spill => |s| if (s.class == .gp and (s.src.mask() & deferred_mask) != 0) return false,
        else => {},
    };
    const hr = h_ranges[ti];
    for (h_pool[hr.start .. hr.start + hr.len]) |ed| switch (ed) {
        .move_reg => |m| if (m.class == .gp and (m.src.mask() & deferred_mask) != 0) return false,
        .store_spill => |s| if (s.class == .gp and (s.src.mask() & deferred_mask) != 0) return false,
        else => {},
    };
    for (tblk.insts.items) |iid| {
        if (al.isInstRematSkipped(vf, iid)) continue;
        for (al.beforeInstEdits(iid)) |ed| switch (ed) {
            .move_reg => |m| if (m.class == .gp and (m.src.mask() & deferred_mask) != 0) return false,
            .store_spill => |s| if (s.class == .gp and (s.src.mask() & deferred_mask) != 0) return false,
            else => {},
        };
        for (al.afterInstEdits(iid)) |ed| switch (ed) {
            .move_reg => |m| if (m.class == .gp and (m.src.mask() & deferred_mask) != 0) return false,
            .store_spill => |s| if (s.class == .gp and (s.src.mask() & deferred_mask) != 0) return false,
            else => {},
        };
        const vi = vf.insts.items[iid.index()];
        const ops = vf.instOperands(iid);
        const regs = al.operand_regs[vi.operands.start .. vi.operands.start + vi.operands.len];
        for (ops, regs) |op, pr| {
            if (op.kind == .use and vf.vregInfo(op.vreg).class == .gp and (pr.mask() & deferred_mask) != 0) {
                return false;
            }
        }
    }
    return true;
}
