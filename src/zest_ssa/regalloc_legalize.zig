//! Per-instruction operand legalization (`LegalizeCtx`), fixed/tied/early-def
//! constraint resolution, and cycle-breaking parallel-copy emission (`resolveParallelCopies`)
//! for ZestSSA's target-independent register allocator.
//!
//! Extracted from `regalloc.zig`, which re-exports `resolveParallelCopies` and drives
//! per-block legalization from `regalloc.allocate`.

const std = @import("std");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;

const mach = @import("mach.zig");
const regalloc = @import("regalloc.zig");
const regalloc_spill_cache = @import("regalloc_spill_cache.zig");

const RegClass = mach.RegClass;
const PhysReg = mach.PhysReg;
const VReg = mach.VReg;
const MBlockId = mach.MBlockId;
const VInstId = mach.VInstId;
const SpillSlot = mach.SpillSlot;
const ExtraRange = mach.ExtraRange;
const TargetDesc = mach.TargetDesc;
const Operand = mach.Operand;
const VFunc = mach.VFunc;

const AllocError = regalloc.AllocError;
const Location = regalloc.Location;
const SpillSlotInfo = regalloc.SpillSlotInfo;
const Edit = regalloc.Edit;
const ParallelCopy = regalloc.ParallelCopy;
const SplitState = regalloc.SplitState;
const BlockCacheHint = regalloc_spill_cache.BlockCacheHint;
const isDefOfInst = regalloc.isDefOfInst;
const allocSpillSlot = regalloc.allocSpillSlot;
const spillAlign = regalloc.spillAlign;
const testBit = regalloc.testBit;

pub const LegalizeCtx = struct {
    gpa: Allocator,
    vfunc: *const VFunc,
    split_state: *const SplitState,
    inst_pos: []const u32,
    operand_regs: []PhysReg,
    spill_slots: *std.ArrayListUnmanaged(SpillSlotInfo),
    edits: *std.ArrayListUnmanaged(Edit),
    cycle_tmp_slot: *SpillSlot,
    save_slot_pool: *[4]std.ArrayListUnmanaged(SpillSlot),
    func_used_regs: [2]u64 = .{ 0, 0 },
    cache_hint: BlockCacheHint = .{},

    fn acquireSaveSlot(self: *LegalizeCtx, used_counts: *[4]usize, byte_size: u8) Allocator.Error!SpillSlot {
        const cls: usize = if (byte_size <= 8) 0 else if (byte_size <= 16) 1 else if (byte_size <= 32) 2 else 3;
        const pool = &self.save_slot_pool[cls];
        const idx = used_counts[cls];
        used_counts[cls] = idx + 1;
        if (idx < pool.items.len) {
            const slot = pool.items[idx];
            if (cls == 3) {
                const slot_info = &self.spill_slots.items[slot.index()];
                if (byte_size > slot_info.size) {
                    slot_info.size = byte_size;
                    slot_info.alignment = spillAlign(byte_size);
                }
            }
            return slot;
        }
        const slot_sz: u8 = switch (cls) {
            0 => 8,
            1 => 16,
            2 => 32,
            else => byte_size,
        };
        const slot = try allocSpillSlot(self.gpa, self.spill_slots, slot_sz);
        try pool.append(self.gpa, slot);
        return slot;
    }

    pub fn legalizeInst(
        self: *LegalizeCtx,
        bid: MBlockId,
        iid: VInstId,
        live_after: []const u64,
        before_range: *ExtraRange,
        after_range: *ExtraRange,
    ) AllocError!void {
        _ = bid;
        const inst = self.vfunc.insts.items[iid.index()];
        const pos = self.inst_pos[iid.index()];
        const def_pos = pos + 2;
        const is_split_call = self.split_state.is_split_call_inst[iid.index()];
        const op_range = inst.operands;
        const ops = self.vfunc.operands.items[op_range.start .. op_range.start + op_range.len];
        const op_regs = self.operand_regs[op_range.start .. op_range.start + op_range.len];
        const target = self.vfunc.target;

        // If this instruction is rematerialized at its uses, skip its original definition completely.
        if (inst.flags.is_remat and ops.len == 1 and ops[0].kind == .def) {
            const h = self.split_state.homeAtPos(ops[0].vreg, def_pos);
            if (h == .remat and h.remat == iid) {
                before_range.* = .{};
                after_range.* = .{};
                return;
            }
        }

        // Compute live-through register bitmasks (vregs live after inst EXCEPT defs of inst).
        // For intra-block split calls (`is_split_call == true`), a live-through VReg may have
        // distinct pre-call (`pos`), call-bridge (`pos + 1`), and post-call (`pos + 2`) homes:
        // we track split transitions explicitly in `split_lts` and keep `non_split_lt_*` for
        // steady-state live-through registers handled by the fast save/restore path.
        const SplitLiveThrough = struct {
            vreg: VReg,
            loc_in: Location,
            loc_mid: Location,
            loc_out: Location,
        };
        var split_lts: std.ArrayListUnmanaged(SplitLiveThrough) = .empty;
        defer split_lts.deinit(self.gpa);

        var live_through_gp: u64 = 0;
        var live_through_fp: u64 = 0;
        var non_split_lt_gp: u64 = 0;
        var non_split_lt_fp: u64 = 0;
        var non_split_lt_fp_wide: u64 = 0;
        // Also track max byte size of any live-through vreg per phys reg (for exact save/restore width).
        var lt_size_gp: [64]u8 = @splat(8);
        var lt_size_fp: [64]u8 = @splat(8);

        for (live_after, 0..) |word_val, wi| {
            var bits = word_val;
            while (bits != 0) {
                const tz: usize = @ctz(bits);
                bits &= bits - 1;
                const vi = wi * 64 + tz;
                if (vi >= self.vfunc.vregs.items.len) continue;
                const v = VReg.fromIndex(@intCast(vi));
                if (isDefOfInst(ops, v)) continue;
                const loc_in = self.split_state.homeAtPos(v, pos);
                if (is_split_call and self.split_state.is_split[vi]) {
                    const loc_mid = self.split_state.homeAtPos(v, pos + 1);
                    const loc_out = self.split_state.homeAtPos(v, def_pos);
                    if (!loc_in.eql(loc_mid) or !loc_mid.eql(loc_out)) {
                        try split_lts.append(self.gpa, .{
                            .vreg = v,
                            .loc_in = loc_in,
                            .loc_mid = loc_mid,
                            .loc_out = loc_out,
                        });
                        if (loc_mid == .reg) {
                            const info = self.vfunc.vregInfo(v);
                            const r = loc_mid.reg;
                            if (info.class == .gp) {
                                live_through_gp |= r.mask();
                            } else {
                                live_through_fp |= r.mask();
                            }
                        }
                        continue;
                    }
                }
                if (loc_in == .reg) {
                    const info = self.vfunc.vregInfo(v);
                    const r = loc_in.reg;
                    if (info.class == .gp) {
                        live_through_gp |= r.mask();
                        non_split_lt_gp |= r.mask();
                        lt_size_gp[r.index()] = @max(lt_size_gp[r.index()], info.byte_size);
                    } else {
                        live_through_fp |= r.mask();
                        non_split_lt_fp |= r.mask();
                        if (info.byte_size > 8) non_split_lt_fp_wide |= r.mask();
                        lt_size_fp[r.index()] = @max(lt_size_fp[r.index()], info.byte_size);
                    }
                }
            }
        }

        // Per-class masks of registers already assigned to uses / defs of this instruction.
        var used_use_gp: u64 = 0;
        var used_use_fp: u64 = 0;
        var used_def_gp: u64 = 0;
        var used_def_fp: u64 = 0;

        // Safe non-scratch-clobbering GP instructions explicitly marked `allow_scratch_gp_temp`
        // may borrow `target.scratch_gp` for AT MOST ONE temporary GP operand when all
        // allocatable GP registers are live-through, avoiding emergency save/restore traffic!
        const can_use_scratch_gp = inst.flags.allow_scratch_gp_temp and
            !inst.flags.is_call and
            !inst.flags.is_terminator and
            (inst.clobbers_gp & target.scratch_gp.mask()) == 0;

        // Per-instruction FP register bank restriction (e.g. x86_64 legacy/VEX ops without
        // EVEX encodings cannot address `xmm16..31`; masking `fp_mask` structurally enforces
        // `0..15` and triggers EVEX `move_reg` legalization automatically when a home is `>= 16`).
        const fp_bank_mask: u64 = if (inst.flags.restrict_fp_low16) 0xffff else std.math.maxInt(u64);

        // 2a. Assign fixed uses first.
        for (ops, 0..) |op, oi| {
            if (op.kind != .use or op.constraint != .fixed) continue;
            const r = op.constraint.fixed;
            op_regs[oi] = r;
            if (self.vfunc.vregInfo(op.vreg).class == .gp) {
                used_use_gp |= r.mask();
            } else {
                used_use_fp |= r.mask();
            }
        }

        // Reserve fixed defs & fixed early_defs in `used_def_*` so tied/any defs don't collide.
        for (ops, 0..) |op, oi| {
            if (op.kind == .use or op.constraint != .fixed) continue;
            const r = op.constraint.fixed;
            op_regs[oi] = r;
            if (self.vfunc.vregInfo(op.vreg).class == .gp) {
                used_def_gp |= r.mask();
                if (op.kind == .early_def) used_use_gp |= r.mask();
            } else {
                used_def_fp |= r.mask();
                if (op.kind == .early_def) used_use_fp |= r.mask();
            }
        }

        // 2b. Assign tied defs and their partner uses.
        for (ops, 0..) |op, oi| {
            if (op.kind != .def or op.constraint != .tied) continue;
            const use_idx = op.constraint.tied;
            const u_op = ops[use_idx];
            const rc = self.vfunc.vregInfo(op.vreg).class;
            const allocatable = target.allocatableMask(rc) & (if (rc == .fp) fp_bank_mask else std.math.maxInt(u64));
            const lt_mask = if (rc == .gp) live_through_gp else live_through_fp;
            const u_mask = if (rc == .gp) &used_use_gp else &used_use_fp;
            const d_mask = if (rc == .gp) &used_def_gp else &used_def_fp;

            var chosen: PhysReg = .none;
            if (op_regs[use_idx] != .none) {
                // Partner use already had a fixed reg: tied def MUST use it.
                chosen = op_regs[use_idx];
                if ((d_mask.* & chosen.mask()) != 0) return error.InvalidOperand;
            } else {
                const blocked = u_mask.* | d_mask.*;
                const avail = allocatable & ~blocked;
                if (avail == 0) return error.InsufficientRegisters;

                const u_home = self.split_state.homeAtPos(u_op.vreg, pos);
                const d_home = self.split_state.homeAtPos(op.vreg, def_pos);
                const u_live_through = testBit(live_after, u_op.vreg.index()) and !isDefOfInst(ops, u_op.vreg);

                // Check if picking `d_home` would collide with another `.use` operand's home
                // (which forces a 3-move swap cycle before the instruction!).
                var d_home_used_by_other = false;
                if (d_home == .reg) {
                    for (ops, 0..) |other_op, oj| {
                        if (oj == use_idx or other_op.kind != .use) continue;
                        if (self.split_state.homeAtPos(other_op.vreg, pos).eql(d_home)) {
                            d_home_used_by_other = true;
                            break;
                        }
                    }
                }

                // Prefer u_home if u dies here and u_home is available (0 pre-copy, and avoids
                // 3-move swap cycles when d_home holds another use of this instruction!).
                if (u_home == .reg and !u_live_through and (avail & u_home.reg.mask()) != 0 and
                    (d_home == .spill or d_home.eql(u_home) or d_home_used_by_other))
                {
                    chosen = u_home.reg;
                } else if (d_home == .reg and (avail & d_home.reg.mask()) != 0 and (lt_mask & d_home.reg.mask()) == 0) {
                    // Prefer d_home if it doesn't clobber a live-through reg (0 post-copy).
                    chosen = d_home.reg;
                } else if ((avail & ~lt_mask) != 0) {
                    const pref_slot: ?SpillSlot = if (u_home == .spill) u_home.spill else null;
                    chosen = self.cache_hint.pickFreeReg(rc, avail & ~lt_mask, pref_slot, self.vfunc.vregInfo(u_op.vreg).byte_size);
                } else if (rc == .gp and can_use_scratch_gp and ((used_use_gp | used_def_gp) & target.scratch_gp.mask()) == 0) {
                    chosen = target.scratch_gp;
                } else {
                    chosen = PhysReg.fromIndex(@intCast(@ctz(avail)));
                }
            }

            op_regs[use_idx] = chosen;
            op_regs[oi] = chosen;
            u_mask.* |= chosen.mask();
            d_mask.* |= chosen.mask();
        }

        // Precompute physical registers that this instruction's defs/clobbers will overwrite
        // (including `.any` defs whose linear-scan home is `.reg`) so Step 2c avoids loading
        // a spilled use operand into a register that this very instruction immediately clobbers.
        var inst_def_gp: u64 = used_def_gp | inst.clobbers_gp;
        var inst_def_fp: u64 = used_def_fp | inst.clobbers_fp;
        for (ops, 0..) |op, oi| {
            if (op.kind == .use or op_regs[oi] != .none) continue;
            const d_home = self.split_state.homeAtPos(op.vreg, def_pos);
            if (d_home == .reg) {
                if (self.vfunc.vregInfo(op.vreg).class == .gp) {
                    inst_def_gp |= d_home.reg.mask();
                } else {
                    inst_def_fp |= d_home.reg.mask();
                }
            }
        }

        // 2c. Assign remaining `.any` uses.
        for (ops, 0..) |op, oi| {
            if (op.kind != .use or op_regs[oi] != .none) continue;
            const rc = self.vfunc.vregInfo(op.vreg).class;
            const allocatable = target.allocatableMask(rc) & (if (rc == .fp) fp_bank_mask else std.math.maxInt(u64));
            const lt_mask = if (rc == .gp) live_through_gp else live_through_fp;
            const u_mask = if (rc == .gp) &used_use_gp else &used_use_fp;

            // If another already-assigned use holds the EXACT same VReg, safely reuse its PhysReg!
            var reuse_reg: PhysReg = .none;
            for (ops, 0..) |other, oj| {
                if (other.kind == .use and other.vreg == op.vreg and op_regs[oj] != .none) {
                    reuse_reg = op_regs[oj];
                    break;
                }
            }
            if (reuse_reg != .none) {
                op_regs[oi] = reuse_reg;
                continue;
            }

            const avail = allocatable & ~u_mask.*;
            const home = self.split_state.homeAtPos(op.vreg, pos);
            var chosen: PhysReg = .none;
            if (home == .reg and (avail & home.reg.mask()) != 0) {
                chosen = home.reg;
            } else if ((avail & ~lt_mask) != 0) {
                const pref_slot: ?SpillSlot = if (home == .spill) home.spill else null;
                const avoid_mask = if (rc == .gp) inst_def_gp else inst_def_fp;
                const pref_regs = self.func_used_regs[@backingInt(rc)];
                chosen = self.cache_hint.pickFreeRegUse(rc, avail & ~lt_mask, avoid_mask, pref_regs, pref_slot, self.vfunc.vregInfo(op.vreg).byte_size);
            } else if (inst.flags.is_terminator) {
                // Terminators cannot emit after_inst restores; use reserved scratch if all
                // allocatable regs hold live-through values.
                const scr = target.scratchReg(rc);
                if ((u_mask.* & scr.mask()) != 0) return error.InsufficientRegisters;
                chosen = scr;
            } else if (rc == .gp and can_use_scratch_gp and ((used_use_gp | used_def_gp) & target.scratch_gp.mask()) == 0) {
                chosen = target.scratch_gp;
            } else if (avail != 0) {
                chosen = PhysReg.fromIndex(@intCast(@ctz(avail)));
            } else {
                return error.InsufficientRegisters;
            }

            op_regs[oi] = chosen;
            u_mask.* |= chosen.mask();
        }

        // 2d. Assign remaining `.any` early_defs (must not overlap uses OR defs).
        for (ops, 0..) |op, oi| {
            if (op.kind != .early_def or op_regs[oi] != .none) continue;
            const rc = self.vfunc.vregInfo(op.vreg).class;
            const allocatable = target.allocatableMask(rc) & (if (rc == .fp) fp_bank_mask else std.math.maxInt(u64));
            const lt_mask = if (rc == .gp) live_through_gp else live_through_fp;
            const u_mask = if (rc == .gp) &used_use_gp else &used_use_fp;
            const d_mask = if (rc == .gp) &used_def_gp else &used_def_fp;

            const avail = allocatable & ~(u_mask.* | d_mask.* | inst.clobbersMask(rc));
            if (avail == 0) return error.InsufficientRegisters;
            const home = self.split_state.homeAtPos(op.vreg, def_pos);
            const chosen: PhysReg = if (home == .reg and (avail & home.reg.mask()) != 0 and (lt_mask & home.reg.mask()) == 0)
                home.reg
            else if ((avail & ~lt_mask) != 0)
                self.cache_hint.pickFreeReg(rc, avail & ~lt_mask, null, 0)
            else if (rc == .gp and can_use_scratch_gp and ((used_use_gp | used_def_gp) & target.scratch_gp.mask()) == 0)
                target.scratch_gp
            else
                PhysReg.fromIndex(@intCast(@ctz(avail)));

            op_regs[oi] = chosen;
            u_mask.* |= chosen.mask();
            d_mask.* |= chosen.mask();
        }

        // 2e. Assign remaining `.any` normal defs (may overlap dying uses, not other defs).
        for (ops, 0..) |op, oi| {
            if (op.kind != .def or op_regs[oi] != .none) continue;
            const rc = self.vfunc.vregInfo(op.vreg).class;
            const allocatable = target.allocatableMask(rc) & (if (rc == .fp) fp_bank_mask else std.math.maxInt(u64));
            const lt_mask = if (rc == .gp) live_through_gp else live_through_fp;
            const d_mask = if (rc == .gp) &used_def_gp else &used_def_fp;

            const avail = allocatable & ~d_mask.*;
            if (avail == 0) return error.InsufficientRegisters;
            const home = self.split_state.homeAtPos(op.vreg, def_pos);
            const chosen: PhysReg = if (home == .reg and (avail & home.reg.mask()) != 0 and (lt_mask & home.reg.mask()) == 0)
                home.reg
            else if ((avail & ~lt_mask) != 0)
                self.cache_hint.pickFreeReg(rc, avail & ~lt_mask, null, 0)
            else if (rc == .gp and can_use_scratch_gp and (used_def_gp & target.scratch_gp.mask()) == 0)
                target.scratch_gp
            else
                PhysReg.fromIndex(@intCast(@ctz(avail)));

            op_regs[oi] = chosen;
            d_mask.* |= chosen.mask();
        }

        // 3. Build pre-inst parallel copies and compute modified/clobbered masks.
        var pre_copies: std.ArrayListUnmanaged(ParallelCopy) = .empty;
        defer pre_copies.deinit(self.gpa);

        var pre_dst_gp: u64 = 0;
        var pre_dst_fp: u64 = 0;

        for (ops, 0..) |op, oi| {
            if (op.kind != .use) continue;
            const dst_reg = op_regs[oi];
            const src_loc = self.split_state.homeAtPos(op.vreg, pos);
            if (src_loc == .none) return error.InvalidOperand;
            const info = self.vfunc.vregInfo(op.vreg);
            const dst_loc: Location = .{ .reg = dst_reg };
            if (dst_loc.eql(src_loc)) continue;

            // Deduplicate if two uses of the same VReg share the same dst_reg.
            var dup = false;
            for (pre_copies.items) |pc| {
                if (pc.class == info.class and pc.dst.eql(dst_loc)) {
                    assert(pc.src.eql(src_loc));
                    dup = true;
                    break;
                }
            }
            if (dup) continue;

            try pre_copies.append(self.gpa, .{
                .class = info.class,
                .dst = dst_loc,
                .src = src_loc,
                .byte_size = info.byte_size,
                // Single-instruction `.use` reload from a spill slot is foldable unless a
                // subsequent cache hit in `optimizeBlockSpillReloads` pins it non-foldable!
                .foldable = (src_loc == .spill),
            });
            if (info.class == .gp) {
                pre_dst_gp |= dst_reg.mask();
            } else {
                pre_dst_fp |= dst_reg.mask();
            }
        }

        // Any steady-state live-through register written by pre_copies, defs, or inst clobbers
        // must be saved before pre_copies and restored in after_inst.
        const save_gp = non_split_lt_gp & (pre_dst_gp | used_def_gp | inst.clobbers_gp);
        const wide_call_clob_fp = if (inst.flags.is_call) target.fp_call_clobbers_wide else 0;
        const save_fp = (non_split_lt_fp & (pre_dst_fp | used_def_fp | inst.clobbers_fp)) |
            (non_split_lt_fp_wide & wide_call_clob_fp);

        if (inst.flags.is_terminator and (save_gp != 0 or save_fp != 0)) {
            return error.InsufficientRegisters;
        }

        var post_copies: std.ArrayListUnmanaged(ParallelCopy) = .empty;
        defer post_copies.deinit(self.gpa);

        var save_used_counts: [4]usize = @splat(0);

        // Emit intra-block call-boundary live-through transitions (`loc_in -> loc_mid` in
        // `pre_copies` and `loc_mid -> loc_out` in `post_copies`, both strictly non-foldable!).
        for (split_lts.items) |slt| {
            const info = self.vfunc.vregInfo(slt.vreg);
            switch (slt.loc_mid) {
                .reg => |r| {
                    const rb = r.mask();
                    const conflict_mask = if (info.class == .gp)
                        (pre_dst_gp | used_def_gp | inst.clobbers_gp | (if (!slt.loc_in.eql(slt.loc_mid)) used_use_gp else 0))
                    else
                        (pre_dst_fp | used_def_fp | inst.clobbers_fp | (if (info.byte_size > 8) wide_call_clob_fp else 0) | (if (!slt.loc_in.eql(slt.loc_mid)) used_use_fp else 0));
                    if ((rb & conflict_mask) != 0) {
                        // `r` cannot hold `vreg` across this call (collides with call operand/clobber);
                        // route `loc_in -> save_slot` before the call and `save_slot -> loc_out` after!
                        const slot = try self.acquireSaveSlot(&save_used_counts, info.byte_size);
                        try pre_copies.append(self.gpa, .{
                            .class = info.class,
                            .dst = .{ .spill = slot },
                            .src = slt.loc_in,
                            .byte_size = info.byte_size,
                            .foldable = false,
                        });
                        if (slt.loc_out != .none and slt.loc_out != .remat) {
                            try post_copies.append(self.gpa, .{
                                .class = info.class,
                                .dst = slt.loc_out,
                                .src = .{ .spill = slot },
                                .byte_size = info.byte_size,
                                .foldable = false,
                            });
                        }
                    } else {
                        if (!slt.loc_in.eql(slt.loc_mid)) {
                            try pre_copies.append(self.gpa, .{
                                .class = info.class,
                                .dst = slt.loc_mid,
                                .src = slt.loc_in,
                                .byte_size = info.byte_size,
                                .foldable = false,
                            });
                        }
                        if (!slt.loc_mid.eql(slt.loc_out) and slt.loc_out != .none and slt.loc_out != .remat) {
                            try post_copies.append(self.gpa, .{
                                .class = info.class,
                                .dst = slt.loc_out,
                                .src = slt.loc_mid,
                                .byte_size = info.byte_size,
                                .foldable = false,
                            });
                        }
                    }
                },
                .spill => {
                    if (!slt.loc_in.eql(slt.loc_mid)) {
                        try pre_copies.append(self.gpa, .{
                            .class = info.class,
                            .dst = slt.loc_mid,
                            .src = slt.loc_in,
                            .byte_size = info.byte_size,
                            .foldable = false,
                        });
                    }
                    if (!slt.loc_mid.eql(slt.loc_out) and slt.loc_out != .none and slt.loc_out != .remat) {
                        try post_copies.append(self.gpa, .{
                            .class = info.class,
                            .dst = slt.loc_out,
                            .src = slt.loc_mid,
                            .byte_size = info.byte_size,
                            .foldable = false,
                        });
                    }
                },
                .remat => {
                    if (!slt.loc_mid.eql(slt.loc_out) and slt.loc_out != .none and slt.loc_out != .remat) {
                        try post_copies.append(self.gpa, .{
                            .class = info.class,
                            .dst = slt.loc_out,
                            .src = slt.loc_mid,
                            .byte_size = info.byte_size,
                            .foldable = false,
                        });
                    }
                },
                .none => return error.InvalidOperand,
            }
        }

        // Emit before_inst edits: (1) save evicted live-through regs, (2) pre_copies.
        const before_start: u32 = @intCast(self.edits.items.len);

        var saved_slots_gp: [64]SpillSlot = @splat(.none);
        var saved_slots_fp: [64]SpillSlot = @splat(.none);
        {
            var m = save_gp;
            while (m != 0) {
                const idx: u6 = @intCast(@ctz(m));
                m &= m - 1;
                const slot = try self.acquireSaveSlot(&save_used_counts, lt_size_gp[idx]);
                saved_slots_gp[idx] = slot;
                try self.edits.append(self.gpa, .{ .store_spill = .{
                    .class = .gp,
                    .slot = slot,
                    .src = PhysReg.fromIndex(idx),
                    .byte_size = lt_size_gp[idx],
                } });
            }
        }
        {
            var m = save_fp;
            while (m != 0) {
                const idx: u6 = @intCast(@ctz(m));
                m &= m - 1;
                const slot = try self.acquireSaveSlot(&save_used_counts, lt_size_fp[idx]);
                saved_slots_fp[idx] = slot;
                try self.edits.append(self.gpa, .{ .store_spill = .{
                    .class = .fp,
                    .slot = slot,
                    .src = PhysReg.fromIndex(idx),
                    .byte_size = lt_size_fp[idx],
                } });
            }
        }

        if (pre_copies.items.len > 0) {
            try resolveParallelCopies(
                self.gpa,
                target,
                pre_copies.items,
                self.spill_slots,
                self.cycle_tmp_slot,
                self.edits,
            );
        }
        before_range.* = .{
            .start = before_start,
            .len = @intCast(self.edits.items.len - before_start),
        };

        // 4. Emit after_inst parallel copy: def writebacks + live-through restores + split restores!
        for (ops, 0..) |op, oi| {
            if (op.kind == .use) continue;
            const src_reg = op_regs[oi];
            const dst_loc = self.split_state.homeAtPos(op.vreg, def_pos);
            if (dst_loc == .none) continue;
            const src_loc: Location = .{ .reg = src_reg };
            if (dst_loc.eql(src_loc)) continue;
            const info = self.vfunc.vregInfo(op.vreg);
            try post_copies.append(self.gpa, .{
                .class = info.class,
                .dst = dst_loc,
                .src = src_loc,
                .byte_size = info.byte_size,
            });
        }

        {
            var m = save_gp;
            while (m != 0) {
                const idx: u6 = @intCast(@ctz(m));
                m &= m - 1;
                try post_copies.append(self.gpa, .{
                    .class = .gp,
                    .dst = .{ .reg = PhysReg.fromIndex(idx) },
                    .src = .{ .spill = saved_slots_gp[idx] },
                    .byte_size = lt_size_gp[idx],
                });
            }
        }
        {
            var m = save_fp;
            while (m != 0) {
                const idx: u6 = @intCast(@ctz(m));
                m &= m - 1;
                try post_copies.append(self.gpa, .{
                    .class = .fp,
                    .dst = .{ .reg = PhysReg.fromIndex(idx) },
                    .src = .{ .spill = saved_slots_fp[idx] },
                    .byte_size = lt_size_fp[idx],
                });
            }
        }

        const after_start: u32 = @intCast(self.edits.items.len);
        if (post_copies.items.len > 0) {
            assert(!inst.flags.is_terminator);
            try resolveParallelCopies(
                self.gpa,
                target,
                post_copies.items,
                self.spill_slots,
                self.cycle_tmp_slot,
                self.edits,
            );
        }
        after_range.* = .{
            .start = after_start,
            .len = @intCast(self.edits.items.len - after_start),
        };

        // 5. Advance forward spill-cache hint across `before_inst` -> `iid` -> `after_inst`
        //    (mirroring `runForwardSpillCachePass` in exact forward execution order!).
        if (inst.flags.is_call or inst.flags.is_terminator) {
            self.cache_hint.clear();
        } else {
            self.cache_hint.applyEdits(target, self.edits.items[before_range.start .. before_range.start + before_range.len]);
            self.cache_hint.invalidateMask(.gp, used_def_gp | inst.clobbers_gp);
            self.cache_hint.invalidateMask(.fp, used_def_fp | inst.clobbers_fp);
            self.cache_hint.applyEdits(target, self.edits.items[after_range.start .. after_range.start + after_range.len]);
        }
    }
};

/// Resolves simultaneous parallel copies into sequential `Edit`s using at most
/// one reserved scratch register per class (plus a reusable temp spill slot
/// only if a pure spill-to-spill cycle exists).
pub fn resolveParallelCopies(
    gpa: Allocator,
    target: TargetDesc,
    input: []const ParallelCopy,
    spill_slots: *std.ArrayListUnmanaged(SpillSlotInfo),
    cycle_tmp_slot: *SpillSlot,
    out_edits: *std.ArrayListUnmanaged(Edit),
) Allocator.Error!void {
    if (input.len == 0) return;

    // Work on a mutable copy with no-ops filtered out.
    var work: std.ArrayListUnmanaged(ParallelCopy) = .empty;
    defer work.deinit(gpa);
    try work.ensureTotalCapacity(gpa, input.len);
    for (input) |pc| {
        if (!pc.dst.eql(pc.src)) {
            work.appendAssumeCapacity(pc);
        }
    }

    // Keep all copies (including dst == scratch) in `work` so source-dependency
    // ordering never overwrites a register before a scratch-destined copy reads it.
    var scratch_occupied: [2]bool = .{ false, false };
    var scratch_size: [2]u8 = .{ 8, 8 };
    // Dedicated slot for temporarily preserving a live `scratch` register around a
    // `spill <- spill` / `spill <- remat` move. Kept strictly distinct from `cycle_tmp_slot`
    // so saving `scratch` can NEVER overwrite a value staged in `cycle_tmp_slot`!
    var scratch_save_slot: SpillSlot = .none;

    const ensureSlot = struct {
        fn get(
            alloc: Allocator,
            slots: *std.ArrayListUnmanaged(SpillSlotInfo),
            slot_ptr: *SpillSlot,
            min_sz: u8,
        ) Allocator.Error!SpillSlot {
            if (slot_ptr.* == .none) {
                slot_ptr.* = try allocSpillSlot(alloc, slots, min_sz);
            } else {
                const slot_info = &slots.items[slot_ptr.*.index()];
                if (min_sz > slot_info.size) {
                    slot_info.size = min_sz;
                    slot_info.alignment = spillAlign(min_sz);
                }
            }
            return slot_ptr.*;
        }
    }.get;

    while (work.items.len > 0) {
        // Track whether any remaining copy in `work` reads a reserved scratch register
        // (e.g. `post_copies` storing a `legalizeInst` `%r10` temp def back to its spill slot)
        // and accumulate the widest read size across all such copies so saving/restoring
        // `scratch` never truncates an 8-byte live value to 4 bytes.
        var scratch_read_in_work: [2]bool = .{ false, false };
        var read_scratch_size: [2]u8 = .{ 0, 0 };
        for (work.items) |item| {
            if (item.src == .reg and item.src.reg == target.scratchReg(item.class)) {
                const ci = @backingInt(item.class);
                scratch_read_in_work[ci] = true;
                read_scratch_size[ci] = @max(read_scratch_size[ci], item.byte_size);
            }
        }

        // 1. Look for a ready copy whose `dst` is NOT read as `src` by any remaining copy.
        //    Prefer non-scratch destinations first so `scratch` stays free for cycles/spill-moves.
        var ready_non_scratch: ?usize = null;
        var ready_spill_with_occ_scratch: ?usize = null;
        var ready_scratch_needs_read: ?usize = null;
        var ready_scratch_any: ?usize = null;

        for (work.items, 0..) |cand, ci| {
            var dst_is_read = false;
            for (work.items) |other| {
                if (locationsOverlap(cand.class, cand.dst, other.class, other.src)) {
                    dst_is_read = true;
                    break;
                }
            }
            if (dst_is_read) continue;

            const is_scratch_dst = cand.dst == .reg and cand.dst.reg == target.scratchReg(cand.class);
            const scratch_busy = scratch_occupied[@backingInt(cand.class)] or scratch_read_in_work[@backingInt(cand.class)];
            if (!is_scratch_dst) {
                // Defer `spill <- spill` or `spill <- remat` if its class's scratch reg is busy.
                if (cand.dst == .spill and (cand.src == .spill or cand.src == .remat) and scratch_busy) {
                    ready_spill_with_occ_scratch = ci;
                    continue;
                }
                ready_non_scratch = ci;
                break;
            } else {
                ready_scratch_any = ci;
                // Check if `cand.src` is overwritten by some other remaining copy!
                for (work.items) |other| {
                    if (locationsOverlap(other.class, other.dst, cand.class, cand.src)) {
                        ready_scratch_needs_read = ci;
                        break;
                    }
                }
            }
        }

        if (ready_non_scratch) |ri| {
            const pc = work.swapRemove(ri);
            try emitSingleMove(gpa, target, pc, out_edits);
            continue;
        }

        // If a scratch-destined copy reads a `src` that is about to be clobbered by a cycle,
        // emit it BEFORE breaking the cycle (and mark its class's scratch occupied).
        if (ready_scratch_needs_read) |ri| {
            const pc = work.swapRemove(ri);
            try emitSingleMove(gpa, target, pc, out_edits);
            scratch_occupied[@backingInt(pc.class)] = true;
            scratch_size[@backingInt(pc.class)] = pc.byte_size;
            continue;
        }

        // If a ready `spill <- spill` or `spill <- remat` copy is deferred solely because
        // `scratch` is occupied/read, preserve `scratch` in dedicated `scratch_save_slot`
        // (distinct from `cycle_tmp_slot`!), emit the copy, and restore `scratch`.
        if (ready_spill_with_occ_scratch) |ri| {
            const pc = work.swapRemove(ri);
            const pci = @backingInt(pc.class);
            const save_sz: u8 = @max(if (scratch_occupied[pci]) scratch_size[pci] else 0, read_scratch_size[pci]);
            const save_slot = try ensureSlot(gpa, spill_slots, &scratch_save_slot, save_sz);
            const scratch = target.scratchReg(pc.class);
            try out_edits.append(gpa, .{ .store_spill = .{
                .class = pc.class,
                .slot = save_slot,
                .src = scratch,
                .byte_size = save_sz,
            } });
            try emitSingleMove(gpa, target, pc, out_edits);
            try out_edits.append(gpa, .{ .load_spill = .{
                .class = pc.class,
                .dst = scratch,
                .slot = save_slot,
                .byte_size = save_sz,
            } });
            continue;
        }

        // Find a non-scratch copy in `work` to break its cycle while scratch is still free
        // (or using `cycle_tmp_slot` if scratch is occupied/read or the cycle has `spill <- spill`).
        var cycle_seed_idx: ?usize = null;
        for (work.items, 0..) |cand, ci| {
            const is_scratch_dst = cand.dst == .reg and cand.dst.reg == target.scratchReg(cand.class);
            if (!is_scratch_dst) {
                cycle_seed_idx = ci;
                break;
            }
        }

        if (cycle_seed_idx == null) {
            // Only scratch-destined copies remain!
            const pc = work.swapRemove(ready_scratch_any.?);
            try emitSingleMove(gpa, target, pc, out_edits);
            scratch_occupied[@backingInt(pc.class)] = true;
            scratch_size[@backingInt(pc.class)] = pc.byte_size;
            continue;
        }

        const c0 = work.items[cycle_seed_idx.?];
        const c0_ci = @backingInt(c0.class);
        const scratch_busy = scratch_occupied[c0_ci] or scratch_read_in_work[c0_ci];
        const has_spill_to_spill = cycleHasSpillToSpill(work.items, c0);
        const can_use_scratch = !has_spill_to_spill and !scratch_busy;

        if (can_use_scratch) {
            // Fast path: break cycle in reserved scratch register (0 stack traffic!).
            const break_copy = findRegDstInCycle(work.items, c0) orelse c0;
            const scratch = target.scratchReg(break_copy.class);
            const tmp_loc: Location = .{ .reg = scratch };
            var save_sz: u8 = break_copy.byte_size;
            for (work.items) |item| {
                if (locationsOverlap(break_copy.class, break_copy.dst, item.class, item.src)) {
                    save_sz = @max(save_sz, item.byte_size);
                }
            }
            try emitSingleMove(gpa, target, .{
                .class = break_copy.class,
                .dst = tmp_loc,
                .src = break_copy.dst,
                .byte_size = save_sz,
            }, out_edits);
            for (work.items) |*item| {
                if (locationsOverlap(break_copy.class, break_copy.dst, item.class, item.src)) {
                    item.src = tmp_loc;
                    item.foldable = false;
                }
            }
        } else {
            // Spill-to-spill cycle or scratch busy: break via reusable `cycle_tmp_slot`.
            // Prefer breaking at a `.reg` dst when scratch is busy so `store_spill` doesn't need scratch.
            const break_copy = if (scratch_busy)
                (findRegDstInCycle(work.items, c0) orelse c0)
            else
                c0;
            var save_sz: u8 = break_copy.byte_size;
            for (work.items) |item| {
                if (locationsOverlap(break_copy.class, break_copy.dst, item.class, item.src)) {
                    save_sz = @max(save_sz, item.byte_size);
                }
            }
            var max_sz: u8 = save_sz;
            for (work.items) |item| max_sz = @max(max_sz, item.byte_size);
            const tmp_slot = try ensureSlot(gpa, spill_slots, cycle_tmp_slot, max_sz);
            const tmp_loc: Location = .{ .spill = tmp_slot };
            const bci = @backingInt(break_copy.class);
            const need_save_scratch = break_copy.dst == .spill and (scratch_occupied[bci] or scratch_read_in_work[bci]);
            if (need_save_scratch) {
                const scr_sz: u8 = @max(if (scratch_occupied[bci]) scratch_size[bci] else 0, read_scratch_size[bci]);
                const save_slot = try ensureSlot(gpa, spill_slots, &scratch_save_slot, scr_sz);
                const scratch = target.scratchReg(break_copy.class);
                try out_edits.append(gpa, .{ .store_spill = .{
                    .class = break_copy.class,
                    .slot = save_slot,
                    .src = scratch,
                    .byte_size = scr_sz,
                } });
                try emitSingleMove(gpa, target, .{
                    .class = break_copy.class,
                    .dst = tmp_loc,
                    .src = break_copy.dst,
                    .byte_size = save_sz,
                }, out_edits);
                try out_edits.append(gpa, .{ .load_spill = .{
                    .class = break_copy.class,
                    .dst = scratch,
                    .slot = save_slot,
                    .byte_size = scr_sz,
                } });
            } else {
                try emitSingleMove(gpa, target, .{
                    .class = break_copy.class,
                    .dst = tmp_loc,
                    .src = break_copy.dst,
                    .byte_size = save_sz,
                }, out_edits);
            }
            for (work.items) |*item| {
                if (locationsOverlap(break_copy.class, break_copy.dst, item.class, item.src)) {
                    item.src = tmp_loc;
                    item.foldable = false;
                }
            }
        }
    }
}

fn locationsOverlap(c_a: RegClass, a: Location, c_b: RegClass, b: Location) bool {
    return switch (a) {
        .none, .remat => false,
        .reg => |ra| b == .reg and c_a == c_b and b.reg == ra,
        .spill => |sa| b == .spill and b.spill == sa,
    };
}

fn cycleHasSpillToSpill(work: []const ParallelCopy, start: ParallelCopy) bool {
    var cur = start;
    for (0..work.len) |_| {
        if (cur.dst == .spill and cur.src == .spill) return true;
        var next: ?ParallelCopy = null;
        for (work) |item| {
            if (locationsOverlap(cur.class, cur.src, item.class, item.dst)) {
                next = item;
                break;
            }
        }
        cur = next orelse return false;
        if (locationsOverlap(cur.class, cur.dst, start.class, start.dst)) return false;
    }
    return false;
}

fn findRegDstInCycle(work: []const ParallelCopy, start: ParallelCopy) ?ParallelCopy {
    var cur = start;
    for (0..work.len) |_| {
        if (cur.dst == .reg) return cur;
        var next: ?ParallelCopy = null;
        for (work) |item| {
            if (locationsOverlap(cur.class, cur.src, item.class, item.dst)) {
                next = item;
                break;
            }
        }
        cur = next orelse return null;
        if (locationsOverlap(cur.class, cur.dst, start.class, start.dst)) return null;
    }
    return null;
}

fn emitSingleMove(
    gpa: Allocator,
    target: TargetDesc,
    pc: ParallelCopy,
    out_edits: *std.ArrayListUnmanaged(Edit),
) Allocator.Error!void {
    switch (pc.dst) {
        .reg => |dst_r| switch (pc.src) {
            .reg => |src_r| {
                if (dst_r != src_r) {
                    try out_edits.append(gpa, .{ .move_reg = .{
                        .class = pc.class,
                        .dst = dst_r,
                        .src = src_r,
                        .byte_size = pc.byte_size,
                    } });
                }
            },
            .spill => |src_s| {
                try out_edits.append(gpa, .{ .load_spill = .{
                    .class = pc.class,
                    .dst = dst_r,
                    .slot = src_s,
                    .byte_size = pc.byte_size,
                    .foldable = pc.foldable,
                } });
            },
            .remat => |inst_id| {
                try out_edits.append(gpa, .{ .remat = .{
                    .class = pc.class,
                    .dst = dst_r,
                    .inst = inst_id,
                    .byte_size = pc.byte_size,
                } });
            },
            .none => unreachable,
        },
        .spill => |dst_s| switch (pc.src) {
            .reg => |src_r| {
                try out_edits.append(gpa, .{ .store_spill = .{
                    .class = pc.class,
                    .slot = dst_s,
                    .src = src_r,
                    .byte_size = pc.byte_size,
                } });
            },
            .spill => |src_s| {
                if (dst_s != src_s) {
                    const scratch = target.scratchReg(pc.class);
                    try out_edits.append(gpa, .{ .load_spill = .{
                        .class = pc.class,
                        .dst = scratch,
                        .slot = src_s,
                        .byte_size = pc.byte_size,
                    } });
                    try out_edits.append(gpa, .{ .store_spill = .{
                        .class = pc.class,
                        .slot = dst_s,
                        .src = scratch,
                        .byte_size = pc.byte_size,
                    } });
                }
            },
            .remat => |inst_id| {
                const scratch = target.scratchReg(pc.class);
                try out_edits.append(gpa, .{ .remat = .{
                    .class = pc.class,
                    .dst = scratch,
                    .inst = inst_id,
                    .byte_size = pc.byte_size,
                } });
                try out_edits.append(gpa, .{ .store_spill = .{
                    .class = pc.class,
                    .slot = dst_s,
                    .src = scratch,
                    .byte_size = pc.byte_size,
                } });
            },
            .none => unreachable,
        },
        .none, .remat => unreachable,
    }
}

