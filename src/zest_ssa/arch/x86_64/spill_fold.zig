//! Per-block spill memory-operand folding, spill-slot RMW folding, and post-fold
//! no-op save+restore cancellation for ZestSSA x86_64 MIR emission.
//!
//! Runs immediately before instruction emission for each basic block to fuse regalloc
//! `load_spill` / `store_spill` edits directly into memory-operand x86_64 instructions
//! (`op reg, [rbp+disp]` and `op [rbp+disp], reg`) without changing register assignments.

const std = @import("std");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;

const mach = @import("../../mach.zig");
const regalloc = @import("../../regalloc.zig");
const isel = @import("isel.zig");

const X86Op = isel.X86Op;
const PhysReg = mach.PhysReg;
const MBlockId = mach.MBlockId;
const Edit = regalloc.Edit;

/// Describes a single `before_inst` `Edit.load_spill` that has been proven safe to fold
/// directly as an `[rbp + disp]` memory operand into the immediately following `VInst`.
pub const FoldedSpill = struct {
    edit_idx: usize,
    op_idx: usize,
    disp: i32,
    byte_size: u8,
};

/// Describes a fused spill-slot memory-destination RMW (`load_spill(r_tmp, slot)` +
/// `add/sub/and/or/xor(r_tmp, r_other)` + `store_spill(r_tmp, slot)` -> `op r_other, [rbp+disp]`)
/// proven safe because `r_tmp` is dead immediately after `after_edits[store_edit_idx]`.
pub const FoldedRmw = struct {
    load_edit_idx: usize,
    store_edit_idx: usize,
    rhs_reg: PhysReg,
    disp: i32,
    byte_size: u8,
};

/// Lightweight borrowed view of emitter state required to plan per-block spill folds.
pub const SpillFoldCtx = struct {
    gpa: Allocator,
    isel_res: *const isel.IselResult,
    alloc: *const regalloc.AllocResult,
    spill_disps: []const i32,
    has_avx: bool,
    has_avx2: bool,
    fast_cs_remap_active: bool,
    fast_cs_remap: *const [16]PhysReg,

    inline fn remapGpFast(self: *const SpillFoldCtx, pr: PhysReg) PhysReg {
        if (self.fast_cs_remap_active and pr.index() < 16) return self.fast_cs_remap[pr.index()];
        return pr;
    }

    /// Proves whether GP register `r_tmp` is guaranteed overwritten at full width (64b / 32b zero-ext)
    /// before any read, call, terminator, or block exit starting at `after_tail` of `blk_insts[inst_i]`.
    /// Conservative: never treats a `foldable` `before_inst` `load_spill` as a guaranteed kill
    /// (since that load may later fold away), and returns `false` on any ambiguity.
    fn isGpRegDeadAfter(
        self: *const SpillFoldCtx,
        blk_insts: []const mach.VInstId,
        inst_i: usize,
        after_tail: []const Edit,
        r_tmp: PhysReg,
    ) bool {
        const vfunc = &self.isel_res.vfunc;
        const scanEdits = struct {
            fn check(edits: []const Edit, r: PhysReg) enum { live, dead, unknown } {
                for (edits) |ed| {
                    switch (ed) {
                        .move_reg => |m| if (m.class == .gp) {
                            if (m.src == r) return .live;
                            if (m.dst == r) return .dead;
                        },
                        .store_spill => |s| if (s.class == .gp and s.src == r) return .live,
                        .load_spill => |l| if (l.class == .gp and l.dst == r) {
                            if (!l.foldable) return .dead;
                        },
                        .remat => |rm| if (rm.class == .gp and rm.dst == r) return .dead,
                    }
                }
                return .unknown;
            }
        }.check;

        switch (scanEdits(after_tail, r_tmp)) {
            .live => return false,
            .dead => return true,
            .unknown => {},
        }

        for (blk_insts[inst_i + 1 ..]) |next_iid| {
            if (self.alloc.isInstRematSkipped(vfunc, next_iid)) continue;
            const next_inst = vfunc.insts.items[next_iid.index()];
            if (next_inst.flags.is_terminator) return false;

            switch (scanEdits(self.alloc.beforeInstEdits(next_iid), r_tmp)) {
                .live => return false,
                .dead => return true,
                .unknown => {},
            }

            if (next_inst.flags.is_call or next_inst.flags.is_ret) return false;
            const op_range = next_inst.operands;
            const ops = vfunc.operands.items[op_range.start .. op_range.start + op_range.len];
            const regs = self.alloc.operand_regs[op_range.start .. op_range.start + op_range.len];
            // Check uses/early_defs first: a tied def also reads `r_tmp` via its partner use!
            for (ops, regs) |op, pr| {
                if (op.kind != .def and vfunc.vregInfo(op.vreg).class == .gp and pr == r_tmp) {
                    return false;
                }
            }
            if ((next_inst.clobbers_gp & r_tmp.mask()) != 0) return false;
            for (ops, regs) |op, pr| {
                if (op.kind == .def and pr == r_tmp) {
                    const info = vfunc.vregInfo(op.vreg);
                    if (info.class == .gp and info.byte_size >= 4) return true;
                }
            }

            switch (scanEdits(self.alloc.afterInstEdits(next_iid), r_tmp)) {
                .live => return false,
                .dead => return true,
                .unknown => {},
            }
        }
        return false;
    }

    /// Matches a spill-slot memory-destination RMW on `iid`:
    /// `before_edits[ld]: load_spill(r_tmp, S, bs, foldable)` + `op(r_tmp, r_other)` +
    /// `after_edits[st]: store_spill(r_tmp, S, bs)` where `r_tmp` is dead immediately after `st`.
    /// Note: ZestSSA x86_64 never carries EFLAGS live across `VInst` boundaries, so replacing
    /// `lea_add` / `add` / `sub` / `and` / `or` / `xor` with memory-destination `op [rbp+disp], r_other`
    /// is 100% semantics-preserving.
    fn tryMatchFoldRmw(
        self: *const SpillFoldCtx,
        blk_insts: []const mach.VInstId,
        inst_i: usize,
        iid: mach.VInstId,
        before_edits: []const Edit,
        after_edits: []const Edit,
    ) ?FoldedRmw {
        if (before_edits.len == 0 or after_edits.len == 0) return null;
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
            .add, .sub, .bit_and, .bit_or, .bit_xor, .lea_add => {},
            else => return null,
        }
        if (ops.len < 3) return null;

        const bs = vfunc.vregInfo(ops[0].vreg).byte_size;
        if (bs != 4 and bs != 8) return null;

        const pair: struct { r_tmp: PhysReg, r_other: PhysReg } = switch (xop) {
            .add, .sub, .bit_and, .bit_or, .bit_xor => .{ .r_tmp = regs[0], .r_other = regs[2] },
            .lea_add => if (regs[0] == regs[1])
                .{ .r_tmp = regs[0], .r_other = regs[2] }
            else if (regs[0] == regs[2])
                .{ .r_tmp = regs[0], .r_other = regs[1] }
            else
                return null,
            else => unreachable,
        };
        if (pair.r_tmp == pair.r_other) return null;

        // Find the last `foldable` GP `load_spill` into `r_tmp` in `before_edits`.
        var ld_idx_opt: ?usize = null;
        var ld_slot: mach.SpillSlot = .none;
        var bi: usize = before_edits.len;
        while (bi > 0) {
            bi -= 1;
            const ed = before_edits[bi];
            if (ed == .load_spill) {
                const l = ed.load_spill;
                if (l.foldable and l.class == .gp and l.dst == pair.r_tmp and l.byte_size == bs) {
                    ld_idx_opt = bi;
                    ld_slot = l.slot;
                    break;
                }
            }
        }
        const ld_idx = ld_idx_opt orelse return null;
        if (ld_idx >= 64) return null;

        // Verify no later edit in `before_edits` reads/writes `r_tmp` or stores to `ld_slot`.
        for (before_edits[ld_idx + 1 ..]) |later| {
            switch (later) {
                .move_reg => |m| if (m.class == .gp and (m.src == pair.r_tmp or m.dst == pair.r_tmp)) return null,
                .load_spill => |l| if (l.class == .gp and l.dst == pair.r_tmp) return null,
                .store_spill => |s| if ((s.class == .gp and s.src == pair.r_tmp) or s.slot == ld_slot) return null,
                .remat => |r| if (r.class == .gp and r.dst == pair.r_tmp) return null,
            }
        }

        // Find matching `store_spill(r_tmp, ld_slot, bs)` in `after_edits` with no intervening
        // read/write of `r_tmp` or `ld_slot`.
        var st_idx_opt: ?usize = null;
        for (after_edits, 0..) |ae, ai| {
            switch (ae) {
                .store_spill => |s| {
                    if (s.class == .gp and s.slot == ld_slot and s.src == pair.r_tmp and s.byte_size == bs) {
                        st_idx_opt = ai;
                        break;
                    }
                    if ((s.class == .gp and s.src == pair.r_tmp) or s.slot == ld_slot) return null;
                },
                .load_spill => |l| if ((l.class == .gp and l.dst == pair.r_tmp) or l.slot == ld_slot) return null,
                .move_reg => |m| if (m.class == .gp and (m.src == pair.r_tmp or m.dst == pair.r_tmp)) return null,
                .remat => |r| if (r.class == .gp and r.dst == pair.r_tmp) return null,
            }
        }
        const st_idx = st_idx_opt orelse return null;
        if (st_idx >= 64) return null;

        // `r_tmp` MUST be dead immediately after `after_edits[st_idx]`!
        if (!self.isGpRegDeadAfter(blk_insts, inst_i, after_edits[st_idx + 1 ..], pair.r_tmp)) return null;

        return .{
            .load_edit_idx = ld_idx,
            .store_edit_idx = st_idx,
            .rhs_reg = pair.r_other,
            .disp = self.spill_disps[ld_slot.index()],
            .byte_size = bs,
        };
    }

    /// Plans per-block spill memory-operand folds (`FoldedSpill`), spill-slot RMW folds
    /// (`FoldedRmw`), and post-fold no-op save+restore pair cancellation.
    ///
    /// Why: `legalizeInst` reserves and saves/restores an evicted register BEFORE `emit_mir`
    /// folds a spilled operand directly into `[rbp+disp]` (e.g. `addl -0x48(%rbp), %eax` or
    /// `xorl %r13d, -0x48(%rbp)`). Once the operand folds, the saved register is never modified
    /// by the instruction: cancelling the redundant `after_inst` restore and (when the save
    /// slot is dead afterwards) the `before_inst` save eliminates the entire no-op save/restore
    /// pair without risking miscompilation if `runForwardSpillCachePass` reused the save slot later.
    pub fn planBlockSpillFolds(
        self: *const SpillFoldCtx,
        bid: MBlockId,
        blk: *const mach.MBlock,
        folded_src: *std.ArrayListUnmanaged(?FoldedSpill),
        folded_rmw: *std.ArrayListUnmanaged(?FoldedRmw),
        before_skip: *std.ArrayListUnmanaged(u64),
        after_skip: *std.ArrayListUnmanaged(u64),
        slot_dead_w: []u8,
    ) Allocator.Error!void {
        const vfunc = &self.isel_res.vfunc;
        const n_insts = blk.insts.items.len;
        folded_src.clearRetainingCapacity();
        folded_rmw.clearRetainingCapacity();
        before_skip.clearRetainingCapacity();
        after_skip.clearRetainingCapacity();
        if (n_insts == 0) return;

        try folded_src.appendNTimes(self.gpa, null, n_insts);
        try folded_rmw.appendNTimes(self.gpa, null, n_insts);
        try before_skip.appendNTimes(self.gpa, 0, n_insts);
        try after_skip.appendNTimes(self.gpa, 0, n_insts);

        var any_folded = false;
        var any_rmw = false;

        for (blk.insts.items, 0..) |iid, k| {
            if (self.alloc.isInstRematSkipped(vfunc, iid)) continue;
            const before_edits = self.alloc.beforeInstEdits(iid);
            const after_edits = self.alloc.afterInstEdits(iid);
            if (self.tryMatchFoldRmw(blk.insts.items, k, iid, before_edits, after_edits)) |rmw| {
                folded_rmw.items[k] = rmw;
                before_skip.items[k] |= (@as(u64, 1) << @intCast(rmw.load_edit_idx));
                after_skip.items[k] |= (@as(u64, 1) << @intCast(rmw.store_edit_idx));
                any_folded = true;
                any_rmw = true;
            } else if (self.findFoldableSpill(iid, before_edits, after_edits)) |f| {
                if (f.edit_idx < 64) {
                    folded_src.items[k] = f;
                    before_skip.items[k] |= (@as(u64, 1) << @intCast(f.edit_idx));
                    any_folded = true;
                }
            }
        }

        if (!any_folded) return;

        // Pass 1: Cancel any `after_inst` `load_spill(rc, r, save_s, w)` that restores a register
        // saved in `before_inst` `store_spill(rc, save_s, r, w)` when `r` was never modified in between!
        var any_restore_cancelled = false;
        for (blk.insts.items, 0..) |iid, k| {
            if (folded_src.items[k] == null and folded_rmw.items[k] == null) continue;
            const before_edits = self.alloc.beforeInstEdits(iid);
            const after_edits = self.alloc.afterInstEdits(iid);
            if (before_edits.len == 0 or after_edits.len == 0) continue;

            const inst = vfunc.insts.items[iid.index()];
            const op_range = inst.operands;
            const ops = vfunc.operands.items[op_range.start .. op_range.start + op_range.len];
            const regs = self.alloc.operand_regs[op_range.start .. op_range.start + op_range.len];
            const is_rmw = folded_rmw.items[k] != null;

            for (after_edits, 0..) |ae, li| {
                if (li >= 64 or (after_skip.items[k] & (@as(u64, 1) << @intCast(li))) != 0) continue;
                if (ae != .load_spill) continue;
                const l = ae.load_spill;

                // 1) Check if `VInst` writes or clobbers `(l.class, l.dst)`.
                var inst_writes_r = false;
                if (!is_rmw) {
                    const clob_m = if (l.class == .gp)
                        inst.clobbers_gp
                    else
                        (inst.clobbers_fp | (if (inst.flags.is_call and l.byte_size > 8) vfunc.target.fp_call_clobbers_wide else 0));
                    if ((clob_m & l.dst.mask()) != 0) inst_writes_r = true;
                    if (!inst_writes_r) {
                        for (ops, regs) |op, pr| {
                            if (op.kind != .use and vfunc.vregInfo(op.vreg).class == l.class and pr == l.dst) {
                                inst_writes_r = true;
                                break;
                            }
                        }
                    }
                }
                if (inst_writes_r) continue;

                // 2) Verify no earlier non-skipped edit in `after_edits[0..li]` modifies `l.dst` or `l.slot`.
                var clean_after = true;
                for (after_edits[0..li], 0..) |prev_a, pi| {
                    if (pi < 64 and (after_skip.items[k] & (@as(u64, 1) << @intCast(pi))) != 0) continue;
                    switch (prev_a) {
                        .move_reg => |m| if (m.class == l.class and m.dst == l.dst) {
                            clean_after = false;
                            break;
                        },
                        .load_spill => |l2| if (l2.class == l.class and l2.dst == l.dst) {
                            clean_after = false;
                            break;
                        },
                        .store_spill => |s| if (s.slot == l.slot) {
                            clean_after = false;
                            break;
                        },
                        .remat => |rm| if (rm.class == l.class and rm.dst == l.dst) {
                            clean_after = false;
                            break;
                        },
                    }
                }
                if (!clean_after) continue;

                // 3) Scan `before_edits` backwards for the matching `store_spill(l.class, l.slot, l.dst, l.byte_size)`
                //    with no intervening non-skipped edit writing `l.dst` or `l.slot`.
                var matched_save = false;
                var si: usize = before_edits.len;
                while (si > 0) {
                    si -= 1;
                    if (si < 64 and (before_skip.items[k] & (@as(u64, 1) << @intCast(si))) != 0) continue;
                    const be = before_edits[si];
                    switch (be) {
                        .store_spill => |s| {
                            if (s.class == l.class and s.slot == l.slot and s.src == l.dst and s.byte_size == l.byte_size) {
                                matched_save = true;
                                break;
                            }
                            if (s.slot == l.slot) break;
                        },
                        .move_reg => |m| if (m.class == l.class and m.dst == l.dst) break,
                        .load_spill => |l2| if (l2.class == l.class and l2.dst == l.dst) break,
                        .remat => |rm| if (rm.class == l.class and rm.dst == l.dst) break,
                    }
                }
                if (matched_save) {
                    after_skip.items[k] |= (@as(u64, 1) << @intCast(li));
                    any_restore_cancelled = true;
                }
            }
        }

        // Pass 2: Backward dead `store_spill` elimination over remaining non-skipped edits.
        // Deletes the matching `before_inst` save-store ONLY if `save_slot` is dead afterwards
        // (preserving it if `runForwardSpillCachePass` elided a later store to `save_slot`!).
        if ((any_restore_cancelled or any_rmw) and slot_dead_w.len > 0) {
            const home_bound = @min(@as(usize, self.alloc.num_home_slots), slot_dead_w.len);
            @memset(slot_dead_w[0..home_bound], 0);
            if (home_bound < slot_dead_w.len) {
                @memset(slot_dead_w[home_bound..], 255);
            }

            var k: usize = n_insts;
            while (k > 0) {
                k -= 1;
                const iid = blk.insts.items[k];
                if (self.alloc.isInstRematSkipped(vfunc, iid)) continue;
                const inst = vfunc.insts.items[iid.index()];

                const after_edits = self.alloc.afterInstEdits(iid);
                var ai: usize = after_edits.len;
                while (ai > 0) {
                    ai -= 1;
                    if (ai < 64 and (after_skip.items[k] & (@as(u64, 1) << @intCast(ai))) != 0) continue;
                    switch (after_edits[ai]) {
                        .load_spill => |l| slot_dead_w[l.slot.index()] = 0,
                        .store_spill => |s| {
                            const si = s.slot.index();
                            if (ai < 64 and slot_dead_w[si] >= s.byte_size) {
                                after_skip.items[k] |= (@as(u64, 1) << @intCast(ai));
                            } else {
                                slot_dead_w[si] = @max(slot_dead_w[si], s.byte_size);
                            }
                        },
                        .move_reg, .remat => {},
                    }
                }

                const before_edits = self.alloc.beforeInstEdits(iid);
                // `VInst k` itself now reads any folded spill slot directly from `[rbp+disp]`
                // (even though the original `load_spill` edit in `before_edits` is skipped), so
                // mark that slot live before scanning `before_edits` and earlier instructions.
                if (folded_src.items[k]) |f| {
                    const f_slot = before_edits[f.edit_idx].load_spill.slot;
                    slot_dead_w[f_slot.index()] = 0;
                }
                if (folded_rmw.items[k]) |rmw| {
                    const r_slot = before_edits[rmw.load_edit_idx].load_spill.slot;
                    slot_dead_w[r_slot.index()] = 0;
                }
                var bi: usize = before_edits.len;
                while (bi > 0) {
                    bi -= 1;
                    if (bi < 64 and (before_skip.items[k] & (@as(u64, 1) << @intCast(bi))) != 0) continue;
                    switch (before_edits[bi]) {
                        .load_spill => |l| slot_dead_w[l.slot.index()] = 0,
                        .store_spill => |s| {
                            const si = s.slot.index();
                            if (bi < 64 and slot_dead_w[si] >= s.byte_size) {
                                before_skip.items[k] |= (@as(u64, 1) << @intCast(bi));
                            } else {
                                slot_dead_w[si] = @max(slot_dead_w[si], s.byte_size);
                            }
                        },
                        .move_reg, .remat => {},
                    }
                }

                if (inst.flags.is_terminator and blk.succs.items.len == 1 and
                    regalloc.AllocResult.edgePlacement(vfunc, bid) == .before_terminator)
                {
                    @memset(slot_dead_w, 0);
                }
            }
        }
    }

    /// Checks all soundness guards for folding `before_edits[ei]` (`load_spill`) into operand
    /// `cand_op_idx` of `iid`:
    /// 1. `regalloc` marked `l.foldable == true` (single-instruction `.use` reload, NOT a
    ///    split-boundary / call-boundary restore and NOT reused by `optimizeBlockSpillReloads`).
    /// 2. `l.class`, `l.dst`, and operand byte width match the target instruction's memory operand.
    /// 3. No OTHER operand of `iid` reads `l.dst`, is an `early_def` on `l.dst`, or is a tied def on `l.dst`.
    /// 4. No later edit in `before_edits[ei + 1 ..]` reads/writes `l.dst` OR stores to `l.slot`.
    /// 5. If `iid` does not define `(l.class, l.dst)`, no edit in `after_edits` reads `l.dst`.
    fn tryMatchFoldOp(
        self: *const SpillFoldCtx,
        ops: []const mach.Operand,
        regs: []const PhysReg,
        before_edits: []const Edit,
        after_edits: []const Edit,
        cand_op_idx: usize,
        expected_class: mach.RegClass,
        expected_size: u8,
        allow_wider_slot: bool,
    ) ?FoldedSpill {
        const vfunc = &self.isel_res.vfunc;
        const target_reg = regs[cand_op_idx];

        // Guard 3: verify no other operand of `iid` conflicts with `target_reg`.
        var inst_defines_target = false;
        for (ops, 0..) |op, oi| {
            if (oi == cand_op_idx) continue;
            if (vfunc.vregInfo(op.vreg).class != expected_class) continue;
            if (regs[oi] != target_reg) continue;
            switch (op.kind) {
                .use, .early_def => return null,
                .def => {
                    if (op.constraint == .tied) return null;
                    inst_defines_target = true;
                },
            }
        }

        // Guard 5: if `iid` does not overwrite `target_reg`, no `after_inst` edit may read it.
        if (!inst_defines_target) {
            for (after_edits) |ae| {
                switch (ae) {
                    .move_reg => |m| if (m.class == expected_class and m.src == target_reg) return null,
                    .store_spill => |s| if (s.class == expected_class and s.src == target_reg) return null,
                    .load_spill, .remat => {},
                }
            }
        }

        // Scan `before_edits` for a `foldable` `load_spill` targeting `(expected_class, target_reg)`.
        var ei: usize = before_edits.len;
        while (ei > 0) {
            ei -= 1;
            const ed = before_edits[ei];
            if (ed != .load_spill) continue;
            const l = ed.load_spill;
            if (!l.foldable or l.class != expected_class or l.dst != target_reg) continue;
            const size_ok = if (allow_wider_slot)
                l.byte_size >= expected_size
            else
                l.byte_size == expected_size;
            if (!size_ok) continue;

            // Guard 4: verify no later `before_inst` edit reads/writes `l.dst` or clobbers `l.slot`.
            var safe = true;
            for (before_edits[ei + 1 ..]) |later| {
                switch (later) {
                    .move_reg => |m| if (m.class == l.class and (m.src == l.dst or m.dst == l.dst)) {
                        safe = false;
                        break;
                    },
                    .load_spill => |l2| if (l2.class == l.class and l2.dst == l.dst) {
                        safe = false;
                        break;
                    },
                    .store_spill => |s| if ((s.class == l.class and s.src == l.dst) or s.slot == l.slot) {
                        safe = false;
                        break;
                    },
                    .remat => |r| if (r.class == l.class and r.dst == l.dst) {
                        safe = false;
                        break;
                    },
                }
            }
            if (!safe) continue;

            return .{
                .edit_idx = ei,
                .op_idx = cand_op_idx,
                .disp = self.spill_disps[l.slot.index()],
                .byte_size = expected_size,
            };
        }
        return null;
    }

    /// Detects at most one `before_inst` `load_spill` edit that can be folded directly as an
    /// x86_64 `[rbp + disp]` memory operand into `iid`.
    /// Note: legacy SSE packed ops require 16-byte alignment and are never folded here;
    /// scalar SSE/VEX ops (`f32`/`f64`), GP ALU/BMI/bit-count ops, and VEX-encoded packed ops
    /// (`vbin` v128/v256 under AVX, `vfma`, `vsplat`) have zero alignment requirements.
    fn findFoldableSpill(
        self: *const SpillFoldCtx,
        iid: mach.VInstId,
        before_edits: []const Edit,
        after_edits: []const Edit,
    ) ?FoldedSpill {
        if (before_edits.len == 0) return null;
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

        return switch (xop) {
            .add, .sub, .bit_and, .bit_or, .bit_xor => blk: {
                const bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                if (bs != 1 and bs != 2 and bs != 4 and bs != 8) break :blk null;
                break :blk self.tryMatchFoldOp(ops, regs, before_edits, after_edits, 2, .gp, bs, false);
            },
            .lea_add => blk: {
                const bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                if (bs != 4 and bs != 8) break :blk null;
                if (regs[0] == regs[1]) {
                    break :blk self.tryMatchFoldOp(ops, regs, before_edits, after_edits, 2, .gp, bs, false);
                } else if (regs[0] == regs[2]) {
                    break :blk self.tryMatchFoldOp(ops, regs, before_edits, after_edits, 1, .gp, bs, false);
                }
                break :blk null;
            },
            .lea_add_imm => blk: {
                const bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                const imm_s: i32 = @truncate(@as(i64, @bitCast(self.isel_res.imms64.items[inst.payload])));
                if (imm_s != 0 or (bs != 4 and bs != 8)) break :blk null;
                break :blk self.tryMatchFoldOp(ops, regs, before_edits, after_edits, 1, .gp, bs, false);
            },
            .imul => blk: {
                const bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                // Skip 8-bit imul: `emitVInst` widens 8-bit `imul` to 32-bit, which must not read 4B from a 1B slot.
                if (bs != 2 and bs != 4 and bs != 8) break :blk null;
                break :blk self.tryMatchFoldOp(ops, regs, before_edits, after_edits, 2, .gp, bs, false);
            },
            .imul_imm => blk: {
                const bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                if (bs != 4 and bs != 8) break :blk null;
                break :blk self.tryMatchFoldOp(ops, regs, before_edits, after_edits, 1, .gp, bs, false);
            },
            .rorx_imm => blk: {
                // BMI2 `rorx r32/r64, m32/m64, imm8` natively accepts a memory source operand!
                const bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                if (bs != 4 and bs != 8) break :blk null;
                break :blk self.tryMatchFoldOp(ops, regs, before_edits, after_edits, 1, .gp, bs, false);
            },
            .shlx, .shrx, .sarx, .bzhi, .bextr => blk: {
                // BMI1/BMI2 RMV encodings (`shlx`/`shrx`/`sarx`/`bzhi`/`bextr dst, [mem], reg`)
                // fold `src` (`op_idx = 1`) directly into `[rbp+disp]`!
                const bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                if (bs != 4 and bs != 8) break :blk null;
                break :blk self.tryMatchFoldOp(ops, regs, before_edits, after_edits, 1, .gp, bs, false);
            },
            .andn => blk: {
                // BMI1 RVM encoding (`andn dst, not_src, [mem]`) folds `other` (`op_idx = 2`).
                const bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                if (bs != 4 and bs != 8) break :blk null;
                break :blk self.tryMatchFoldOp(ops, regs, before_edits, after_edits, 2, .gp, bs, false);
            },
            .blsr, .blsi, .blsmsk, .popcnt, .clz, .ctz => blk: {
                // BMI1 VM (`blsr`/`blsi`/`blsmsk`) and bit-count RM (`popcnt`/`lzcnt`/`tzcnt`)
                // fold their source operand (`op_idx = 1`) directly into `[rbp+disp]`.
                const bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                if (bs != 4 and bs != 8) break :blk null;
                break :blk self.tryMatchFoldOp(ops, regs, before_edits, after_edits, 1, .gp, bs, false);
            },
            .mulx_u => self.tryMatchFoldOp(ops, regs, before_edits, after_edits, 3, .gp, 8, false),
            .mulx_hi_u => self.tryMatchFoldOp(ops, regs, before_edits, after_edits, 2, .gp, 8, false),
            .icmp => blk: {
                const c = self.isel_res.cmp_ops.items[inst.payload];
                if (c.byte_size != 1 and c.byte_size != 2 and c.byte_size != 4 and c.byte_size != 8) break :blk null;
                break :blk self.tryMatchFoldOp(ops, regs, before_edits, after_edits, 2, .gp, c.byte_size, false) orelse
                    self.tryMatchFoldOp(ops, regs, before_edits, after_edits, 1, .gp, c.byte_size, false);
            },
            .br_if_icmp => blk: {
                const c = self.isel_res.cmp_ops.items[inst.payload];
                if (c.byte_size != 1 and c.byte_size != 2 and c.byte_size != 4 and c.byte_size != 8) break :blk null;
                break :blk self.tryMatchFoldOp(ops, regs, before_edits, after_edits, 1, .gp, c.byte_size, false) orelse
                    self.tryMatchFoldOp(ops, regs, before_edits, after_edits, 0, .gp, c.byte_size, false);
            },
            .icmp_imm, .br_if_icmp_imm => blk: {
                const c = self.isel_res.cmp_ops.items[inst.payload];
                if (c.byte_size != 1 and c.byte_size != 2 and c.byte_size != 4 and c.byte_size != 8) break :blk null;
                const use_idx: usize = if (xop == .icmp_imm) 1 else 0;
                break :blk self.tryMatchFoldOp(ops, regs, before_edits, after_edits, use_idx, .gp, c.byte_size, false);
            },
            .select_gp => blk: {
                const bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                if (bs == 2 or bs == 4 or bs == 8) {
                    if (self.tryMatchFoldOp(ops, regs, before_edits, after_edits, 2, .gp, bs, false)) |f| break :blk f;
                }
                break :blk self.tryMatchFoldOp(ops, regs, before_edits, after_edits, 1, .gp, 1, false);
            },
            .cmp_select_gp => blk: {
                const c = self.isel_res.cmp_ops.items[inst.payload];
                if (c.byte_size == 1 or c.byte_size == 2 or c.byte_size == 4 or c.byte_size == 8) {
                    if (self.tryMatchFoldOp(ops, regs, before_edits, after_edits, 4, .gp, c.byte_size, false)) |f| break :blk f;
                    if (self.tryMatchFoldOp(ops, regs, before_edits, after_edits, 3, .gp, c.byte_size, false)) |f| break :blk f;
                }
                const bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                if (bs == 2 or bs == 4 or bs == 8) {
                    break :blk self.tryMatchFoldOp(ops, regs, before_edits, after_edits, 1, .gp, bs, false);
                }
                break :blk null;
            },
            .cmp_imm_select_gp => blk: {
                const c = self.isel_res.cmp_ops.items[inst.payload];
                if (c.byte_size == 1 or c.byte_size == 2 or c.byte_size == 4 or c.byte_size == 8) {
                    if (self.tryMatchFoldOp(ops, regs, before_edits, after_edits, 3, .gp, c.byte_size, false)) |f| break :blk f;
                }
                const bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                if (bs == 2 or bs == 4 or bs == 8) {
                    break :blk self.tryMatchFoldOp(ops, regs, before_edits, after_edits, 1, .gp, bs, false);
                }
                break :blk null;
            },
            .test_imm_select_gp => blk: {
                const bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                if (bs == 2 or bs == 4 or bs == 8) {
                    break :blk self.tryMatchFoldOp(ops, regs, before_edits, after_edits, 1, .gp, bs, false);
                }
                break :blk null;
            },
            .br_if => self.tryMatchFoldOp(ops, regs, before_edits, after_edits, 0, .gp, 1, false),
            .zext => blk: {
                const c = self.isel_res.cast_ops.items[inst.payload];
                if (c.src_bytes != 1 and c.src_bytes != 2 and c.src_bytes != 4 and c.src_bytes != 8) break :blk null;
                break :blk self.tryMatchFoldOp(ops, regs, before_edits, after_edits, 1, .gp, c.src_bytes, false);
            },
            .sext => blk: {
                const c = self.isel_res.cast_ops.items[inst.payload];
                if (c.src_bytes != 1 and c.src_bytes != 2 and c.src_bytes != 4) break :blk null;
                break :blk self.tryMatchFoldOp(ops, regs, before_edits, after_edits, 1, .gp, c.src_bytes, false);
            },
            .trunc => blk: {
                const c = self.isel_res.cast_ops.items[inst.payload];
                if (c.dst_bytes != 4 and c.dst_bytes != 8) break :blk null;
                break :blk self.tryMatchFoldOp(ops, regs, before_edits, after_edits, 1, .gp, c.dst_bytes, true);
            },
            .fadd, .fsub, .fmul, .fdiv => blk: {
                const bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                if (bs != 4 and bs != 8) break :blk null;
                if (self.tryMatchFoldOp(ops, regs, before_edits, after_edits, 2, .fp, bs, false)) |f| break :blk f;
                // Under 3-address VEX, commutative `vaddss/sd` & `vmulss/sd` can also fold lhs (op 1).
                if (self.has_avx and (xop == .fadd or xop == .fmul)) {
                    break :blk self.tryMatchFoldOp(ops, regs, before_edits, after_edits, 1, .fp, bs, false);
                }
                break :blk null;
            },
            .fp_min, .fp_max => blk: {
                const bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                if (bs != 4 and bs != 8) break :blk null;
                // Non-commutative on NaN / +-0.0: ONLY `src2` (`op_idx = 2`) may be the memory operand!
                break :blk self.tryMatchFoldOp(ops, regs, before_edits, after_edits, 2, .fp, bs, false);
            },
            .fsqrt, .fround => blk: {
                // Scalar FP `(v)sqrtss`/`(v)sqrtsd` and `(v)roundss`/`(v)roundsd` have zero
                // alignment requirement on `[rbp+disp]` memory operands.
                const bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                if (bs != 4 and bs != 8) break :blk null;
                break :blk self.tryMatchFoldOp(ops, regs, before_edits, after_edits, 1, .fp, bs, false);
            },
            .vbin => blk: {
                // VEX 128-bit (`has_avx`), 256-bit (`bs == 32`), and EVEX 512-bit (`bs == 64`)
                // packed ALU memory operands require zero alignment; commutative ops can fold either operand!
                const bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                if (bs != 64 and bs != 32 and !(bs == 16 and self.has_avx)) break :blk null;
                const vop: @import("../../ir.zig").VecBinOp = @fromBackingInt(@as(u8, @truncate(inst.payload >> 8)));
                if (self.tryMatchFoldOp(ops, regs, before_edits, after_edits, 2, .fp, bs, false)) |f| break :blk f;
                if (vop != .sub and vop != .div) {
                    break :blk self.tryMatchFoldOp(ops, regs, before_edits, after_edits, 1, .fp, bs, false);
                }
                break :blk null;
            },
            .vshift_var, .vpandn, .valignr, .vrotate_var => blk: {
                // VEX 128/256-bit and EVEX 128/256/512-bit 3-op memory operands require zero alignment.
                const bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                if (bs != 64 and bs != 32 and !(bs == 16 and self.has_avx)) break :blk null;
                break :blk self.tryMatchFoldOp(ops, regs, before_edits, after_edits, 2, .fp, bs, false);
            },
            .vpternlog, .vpdp => blk: {
                // EVEX `vpternlogd/q dst(=a), b, [mem_c], imm8` and `vpdp{busd,wssd} dst(=acc), a, [mem_b]`.
                const bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                if (bs != 16 and bs != 32 and bs != 64) break :blk null;
                break :blk self.tryMatchFoldOp(ops, regs, before_edits, after_edits, 3, .fp, bs, false);
            },
            .vun => blk: {
                const bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                if (bs != 64 and bs != 32 and !(bs == 16 and self.has_avx)) break :blk null;
                break :blk self.tryMatchFoldOp(ops, regs, before_edits, after_edits, 1, .fp, bs, false);
            },
            .crc32 => blk: {
                const src_bs: u8 = @truncate(inst.payload);
                if (src_bs != 1 and src_bs != 2 and src_bs != 4 and src_bs != 8) break :blk null;
                break :blk self.tryMatchFoldOp(ops, regs, before_edits, after_edits, 2, .gp, src_bs, false);
            },
            .pclmulqdq => blk: {
                const bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                if (!(bs == 16 and self.has_avx)) break :blk null;
                break :blk self.tryMatchFoldOp(ops, regs, before_edits, after_edits, 2, .fp, bs, false);
            },
            .aes => blk: {
                const bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                if (bs != 32 and !(bs == 16 and self.has_avx)) break :blk null;
                const op_idx: usize = if (ops.len == 3) 2 else 1;
                break :blk self.tryMatchFoldOp(ops, regs, before_edits, after_edits, op_idx, .fp, bs, false);
            },
            .fma, .vfma => blk: {
                // VEX/EVEX FMA3 memory operands (`vfmadd{132,213,231}{ss,sd,ps,pd}`) require zero
                // alignment for scalar (4/8B) and vector (16/32/64B) spills. Because `emit_mir`
                // selects `231`/`213`/`132` dynamically based on `folded.op_idx`, either non-tied
                // operand (`op 3` or `op 2`) can fold cleanly into `[rbp+disp]`!
                const bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                if (bs != 4 and bs != 8 and bs != 16 and bs != 32 and bs != 64) break :blk null;
                break :blk self.tryMatchFoldOp(ops, regs, before_edits, after_edits, 3, .fp, bs, false) orelse
                    self.tryMatchFoldOp(ops, regs, before_edits, after_edits, 2, .fp, bs, false);
            },
            .vsplat => blk: {
                // Fold a spilled scalar directly into 1-instruction `vbroadcastss`/`vbroadcastsd`/
                // `vmovddup` (AVX FP) or `vpbroadcastb/w/d/q` (AVX2/AVX-512 INT).
                const dst_bs = vfunc.vregInfo(ops[0].vreg).byte_size;
                const elem: @import("../../ir.zig").VecElem = @fromBackingInt(@as(u8, @truncate(inst.payload)));
                const elem_bs: u8 = @intCast(elem.byteSize());
                const is_fp = elem == .f32 or elem == .f64;
                if (is_fp) {
                    if (!(dst_bs == 64 or dst_bs == 32 or self.has_avx)) break :blk null;
                    break :blk self.tryMatchFoldOp(ops, regs, before_edits, after_edits, 1, .fp, elem_bs, false);
                } else {
                    if (!self.has_avx2) break :blk null;
                    break :blk self.tryMatchFoldOp(ops, regs, before_edits, after_edits, 1, .gp, elem_bs, false);
                }
            },
            .fcmp, .br_if_fcmp => blk: {
                const c = self.isel_res.cmp_ops.items[inst.payload];
                if (c.byte_size != 4 and c.byte_size != 8) break :blk null;
                const lhs_idx: usize = if (xop == .fcmp) 1 else 0;
                const rhs_idx: usize = lhs_idx + 1;
                // Match the exact operand that lands in the `rm` (2nd) slot of `(v)ucomiss/sd`!
                switch (c.fcond) {
                    .ogt, .oge, .ult, .ule => break :blk self.tryMatchFoldOp(ops, regs, before_edits, after_edits, rhs_idx, .fp, c.byte_size, false),
                    .olt, .ole, .ugt, .uge => break :blk self.tryMatchFoldOp(ops, regs, before_edits, after_edits, lhs_idx, .fp, c.byte_size, false),
                    // Symmetric flag conditions (ZF/PF identical whether ucomi(a,b) or ucomi(b,a)).
                    .oeq, .une, .ord, .uno, .ueq, .one => break :blk self.tryMatchFoldOp(ops, regs, before_edits, after_edits, rhs_idx, .fp, c.byte_size, false) orelse
                        self.tryMatchFoldOp(ops, regs, before_edits, after_edits, lhs_idx, .fp, c.byte_size, false),
                }
            },
            else => null,
        };
    }

};
