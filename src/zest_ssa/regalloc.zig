//! Target-independent linear-scan register allocator (Wimmer-Franz style) with
//! fixed/tied/early-def constraints, per-instruction legalization, and
//! cycle-breaking parallel-copy resolution.
//!
//! Zero x86_64 / AArch64 / RISC-V assumptions: parameterized solely by
//! `mach.TargetDesc`.
//!
//! Delegates segmented greedy allocation (`regalloc_greedy.zig`), intra-block spill
//! reload/store caching (`regalloc_spill_cache.zig`), and instruction legalization /
//! parallel-copy resolution (`regalloc_legalize.zig`) while re-exporting all public APIs.

const std = @import("std");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;

const mach = @import("mach.zig");
const regalloc_greedy = @import("regalloc_greedy.zig");
const regalloc_spill_cache = @import("regalloc_spill_cache.zig");
const regalloc_legalize = @import("regalloc_legalize.zig");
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

// Re-exported regalloc passes & utilities (`regalloc_legalize.zig`, `regalloc_spill_cache.zig`).
pub const resolveParallelCopies = regalloc_legalize.resolveParallelCopies;
pub const runForwardSpillCachePassForTest = regalloc_spill_cache.runForwardSpillCachePassForTest;

pub const AllocError = error{
    EmptyFunction,
    InvalidOperand,
    InvalidEdge,
    InsufficientRegisters,
} || mach.TargetError || Allocator.Error;

pub const Location = union(enum) {
    none,
    reg: PhysReg,
    spill: SpillSlot,
    remat: VInstId,

    pub fn eql(a: Location, b: Location) bool {
        return switch (a) {
            .none => b == .none,
            .reg => |ra| b == .reg and b.reg == ra,
            .spill => |sa| b == .spill and b.spill == sa,
            .remat => |ia| b == .remat and b.remat == ia,
        };
    }
};

pub const SpillSlotInfo = struct {
    size: u16,
    alignment: u16,
};

pub const Edit = union(enum) {
    move_reg: struct { class: RegClass, dst: PhysReg, src: PhysReg, byte_size: u8 },
    /// Reloads a spilled value from `slot` into `dst`.
    /// `foldable` is `true` ONLY when `regalloc` proves this reload is a single-instruction
    /// `.use` legalization load in `before_inst` that is NOT reused by `optimizeBlockSpillReloads`
    /// and NOT a split-boundary, call-boundary, or live-through home restore. Target emitters
    /// (e.g. x86_64) may fold a `foldable` load directly into a memory operand of the next VInst.
    load_spill: struct { class: RegClass, dst: PhysReg, slot: SpillSlot, byte_size: u8, foldable: bool = false },
    store_spill: struct { class: RegClass, slot: SpillSlot, src: PhysReg, byte_size: u8 },
    remat: struct { class: RegClass, dst: PhysReg, inst: VInstId, byte_size: u8 },
};

pub const EdgePlacement = enum {
    /// Emit at the end of `from_block` immediately before its unconditional terminator.
    before_terminator,
    /// Emit at the very start of `target_block` (which has exactly 1 incoming edge).
    at_target_entry,
};

pub const AllocResult = struct {
    /// Reachable blocks in RPO layout order (hot paths before cold blocks).
    rpo_blocks: []MBlockId,
    /// Allocated `PhysReg` for every `Operand` in `VFunc.operands` (1:1 indexed).
    operand_regs: []PhysReg,
    /// Home location assigned to every `VReg` (for debugging / introspection).
    vreg_homes: []Location,
    /// Allocated spill slots (stack frame spill area).
    spill_slots: []SpillSlotInfo,
    /// Number of vreg home spill slots (`0..num_home_slots`). Slots at index
    /// `>= num_home_slots` are intra-instruction emergency save slots or parallel-copy
    /// cycle temp slots that are never live across basic-block boundaries.
    num_home_slots: u32,
    /// Flat arena of inserted move / spill / reload edits.
    edits: []Edit,
    /// Edits to emit immediately before each `VInst` (indexed by `VInstId`).
    before_inst: []ExtraRange,
    /// Edits to emit immediately after each `VInst` (indexed by `VInstId`).
    after_inst: []ExtraRange,
    /// Edits to emit on each CFG edge `(b, succ_idx)`, indexed by `block_edge_base[b] + succ_idx`.
    edge_edits: []ExtraRange,
    /// Base offset into `edge_edits` for each `MBlockId`.
    block_edge_base: []u32,
    /// Callee-saved GP registers modified anywhere in the function.
    used_callee_saved_gp: u64,
    /// Callee-saved FP registers modified anywhere in the function.
    used_callee_saved_fp: u64,

    pub fn deinit(self: *AllocResult, gpa: Allocator) void {
        gpa.free(self.rpo_blocks);
        gpa.free(self.operand_regs);
        gpa.free(self.vreg_homes);
        gpa.free(self.spill_slots);
        gpa.free(self.edits);
        gpa.free(self.before_inst);
        gpa.free(self.after_inst);
        gpa.free(self.edge_edits);
        gpa.free(self.block_edge_base);
        self.* = undefined;
    }

    pub fn beforeInstEdits(self: *const AllocResult, inst: VInstId) []const Edit {
        const r = self.before_inst[inst.index()];
        if (r.len == 0) return &.{};
        return self.edits[r.start .. r.start + r.len];
    }

    pub fn afterInstEdits(self: *const AllocResult, inst: VInstId) []const Edit {
        const r = self.after_inst[inst.index()];
        if (r.len == 0) return &.{};
        return self.edits[r.start .. r.start + r.len];
    }

    pub fn edgeEdits(self: *const AllocResult, from: MBlockId, succ_idx: usize) []const Edit {
        const idx = self.block_edge_base[from.index()] + succ_idx;
        const r = self.edge_edits[idx];
        if (r.len == 0) return &.{};
        return self.edits[r.start .. r.start + r.len];
    }

    pub fn edgePlacement(vfunc: *const VFunc, from: MBlockId) EdgePlacement {
        const blk = vfunc.blockConst(from);
        if (blk.succs.items.len > 1) return .at_target_entry;
        // 1-successor blocks ending in a terminator with `.use` operands are split by
        // `mach.splitCriticalEdges` into `from -> tramp -> target`, so place edits on
        // `from -> tramp` at `tramp`'s entry AFTER the terminator executes!
        if (blk.succs.items.len == 1 and blk.insts.items.len > 0) {
            const last_iid = blk.insts.items[blk.insts.items.len - 1];
            const last_inst = vfunc.insts.items[last_iid.index()];
            if (last_inst.flags.is_terminator) {
                for (vfunc.instOperands(last_iid)) |op| {
                    if (op.kind == .use) return .at_target_entry;
                }
            }
        }
        return .before_terminator;
    }

    /// Returns `true` if `iid` is a rematerializable single-def instruction whose
    /// output vreg was assigned `.remat(iid)`, so the original def site should be skipped.
    pub fn isInstRematSkipped(self: *const AllocResult, vfunc: *const VFunc, iid: VInstId) bool {
        const inst = vfunc.insts.items[iid.index()];
        if (!inst.flags.is_remat) return false;
        const ops = vfunc.instOperands(iid);
        if (ops.len != 1 or ops[0].kind != .def) return false;
        const home = self.vreg_homes[ops[0].vreg.index()];
        return home == .remat and home.remat == iid;
    }
};

pub const ParallelCopy = struct {
    class: RegClass,
    dst: Location,
    src: Location,
    byte_size: u8,
    /// True only for single-instruction `.use` spill reloads in `legalizeInst`'s `pre_copies`.
    foldable: bool = false,
};

pub const ClobberPoint = struct {
    pos: u32,
    mask_gp: u64,
    mask_fp: u64,
    /// Call-only clobbers affecting wide FP vregs (`byte_size > 8`, e.g. AAPCS64 `v8..v15`).
    mask_fp_wide: u64 = 0,
    avoid_gp: u64 = 0,
    avoid_fp: u64 = 0,
};

/// Returns the clobber mask applicable to a vreg of class `rc` and width `byte_size`.
pub inline fn clobberMaskFor(rc: RegClass, byte_size: u8, mask_gp: u64, mask_fp: u64, mask_fp_wide: u64) u64 {
    return if (rc == .gp) mask_gp else (mask_fp | (if (byte_size > 8) mask_fp_wide else 0));
}

pub const LiveSeg = struct {
    start: u32,
    end: u32,
};

/// Contiguous sub-range of a VReg's lifetime within a single basic block.
/// Call-free blocks have at most 1 `BlockSpan` per VReg (`is_block_first == is_block_last == true`).
/// Blocks with call split points partition a call-crossing VReg into alternating call-free
/// intervals and 1-point call-bridge spans (`is_call_bridge == true`, `start == end == call_pos + 1`)
/// so pre-call and post-call regions can independently receive caller-saved registers.
pub const BlockSpan = struct {
    rpo_idx: u32,
    bid: MBlockId,
    start: u32,
    end: u32,
    use_weight: u64,
    forb: u64,
    avoid: u64,
    is_def_block: bool,
    is_block_first: bool = true,
    is_block_last: bool = true,
    is_call_bridge: bool = false,
    loc: Location,
};

pub const SplitState = struct {
    vreg_homes: []Location,
    is_split: []bool,
    vreg_span_ranges: []ExtraRange,
    all_spans: []BlockSpan,
    block_rpo_idx: []u32,
    /// Indexed by `VInstId`; `true` iff this call instruction was used as an intra-block
    /// split boundary when building `all_spans`.
    is_split_call_inst: []bool,
    any_split: bool = false,

    /// Returns the assigned `Location` of `v` at exact linear program point `pos`.
    /// Because each VReg's `all_spans` slice is strictly sorted and pairwise disjoint by
    /// `[start, end]`, binary search finds the exact sub-span covering `pos` in O(log k).
    pub inline fn homeAtPos(self: *const SplitState, v: VReg, pos: u32) Location {
        const vi = v.index();
        if (!self.is_split[vi]) return self.vreg_homes[vi];
        const r = self.vreg_span_ranges[vi];
        const spans = self.all_spans[r.start .. r.start + r.len];
        var lo: usize = 0;
        var hi: usize = spans.len;
        while (lo < hi) {
            const mid = lo + (hi - lo) / 2;
            const sp = spans[mid];
            if (sp.end < pos) {
                lo = mid + 1;
            } else if (sp.start > pos) {
                hi = mid;
            } else {
                return sp.loc;
            }
        }
        return self.vreg_homes[vi];
    }

    /// Returns the `Location` of `v` at entry to `bid` (the first sub-span of `v` in `bid`).
    pub inline fn homeAtBlockStart(self: *const SplitState, v: VReg, bid: MBlockId) Location {
        const vi = v.index();
        if (!self.is_split[vi]) return self.vreg_homes[vi];
        const r = self.vreg_span_ranges[vi];
        const spans = self.all_spans[r.start .. r.start + r.len];
        const target_rpo = self.block_rpo_idx[bid.index()];
        // Lower bound on `rpo_idx`: finds the FIRST sub-span in `bid`.
        var lo: usize = 0;
        var hi: usize = spans.len;
        while (lo < hi) {
            const mid = lo + (hi - lo) / 2;
            if (spans[mid].rpo_idx < target_rpo) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        if (lo < spans.len and spans[lo].rpo_idx == target_rpo) {
            return spans[lo].loc;
        }
        return self.vreg_homes[vi];
    }

    /// Returns the `Location` of `v` at exit from `bid` (the last sub-span of `v` in `bid`).
    pub inline fn homeAtBlockEnd(self: *const SplitState, v: VReg, bid: MBlockId) Location {
        const vi = v.index();
        if (!self.is_split[vi]) return self.vreg_homes[vi];
        const r = self.vreg_span_ranges[vi];
        const spans = self.all_spans[r.start .. r.start + r.len];
        const target_rpo = self.block_rpo_idx[bid.index()];
        // Upper bound on `rpo_idx`: `lo - 1` is the LAST sub-span in `bid`.
        var lo: usize = 0;
        var hi: usize = spans.len;
        while (lo < hi) {
            const mid = lo + (hi - lo) / 2;
            if (spans[mid].rpo_idx <= target_rpo) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        if (lo > 0 and spans[lo - 1].rpo_idx == target_rpo) {
            return spans[lo - 1].loc;
        }
        return self.vreg_homes[vi];
    }
};

/// Allocates physical registers and spill slots for `vfunc`.
/// May split critical edges in `vfunc` by appending trampoline blocks.
pub fn allocate(gpa: Allocator, vfunc: *VFunc) AllocError!AllocResult {
    try vfunc.target.validate();
    if (vfunc.blocks.items.len == 0) return error.EmptyFunction;
    try validateVFunc(vfunc);

    // 1. Split critical edges so every edge with block-param args has a unique
    //    collision-free edit placement (either end of pred or entry of succ).
    _ = try mach.splitCriticalEdges(gpa, vfunc);

    const num_blocks = vfunc.blocks.items.len;
    const num_vregs = vfunc.vregs.items.len;
    const num_insts = vfunc.insts.items.len;

    // 2. Compute RPO layout (placing cold blocks later).
    var rpo_list: std.ArrayListUnmanaged(MBlockId) = .empty;
    errdefer rpo_list.deinit(gpa);
    const reachable = try gpa.alloc(bool, num_blocks);
    defer gpa.free(reachable);
    @memset(reachable, false);

    try computeRpo(gpa, vfunc, &rpo_list, reachable);
    const rpo_blocks = try rpo_list.toOwnedSlice(gpa);
    errdefer gpa.free(rpo_blocks);

    // Assign linear program points to every reachable block & instruction.
    const block_start = try gpa.alloc(u32, num_blocks);
    defer gpa.free(block_start);
    const block_end = try gpa.alloc(u32, num_blocks);
    defer gpa.free(block_end);
    @memset(block_start, 0);
    @memset(block_end, 0);

    const inst_pos = try gpa.alloc(u32, num_insts);
    defer gpa.free(inst_pos);
    @memset(inst_pos, 0);

    var clobbers: std.ArrayListUnmanaged(ClobberPoint) = .empty;
    defer clobbers.deinit(gpa);

    var cursor: u32 = 0;
    for (rpo_blocks) |bid| {
        const bi = bid.index();
        block_start[bi] = cursor;
        cursor += 2; // block-param def slot at block_start[bi]
        const blk = vfunc.blockConst(bid);
        const is_noreturn_blk = blk.succs.items.len == 0;
        for (blk.insts.items, 0..) |iid, inst_i| {
            inst_pos[iid.index()] = cursor;
            const inst = vfunc.insts.items[iid.index()];
            var avoid_gp: u64 = 0;
            var avoid_fp: u64 = 0;
            for (vfunc.instOperands(iid)) |op| {
                if (op.constraint == .fixed) {
                    const m = op.constraint.fixed.mask();
                    switch (vfunc.vregInfo(op.vreg).class) {
                        .gp => avoid_gp |= m,
                        .fp => avoid_fp |= m,
                    }
                }
            }
            // A call in a 0-successor block with no subsequent uses in that block
            // (e.g. `call std.debug.panic*(...); unreach;`) never returns and has
            // zero live-out vregs, so it cannot clobber any live-through register!
            var skip_call_clobber = false;
            if (is_noreturn_blk and inst.flags.is_call) {
                var has_later_use = false;
                for (blk.insts.items[inst_i + 1 ..]) |later_iid| {
                    for (vfunc.instOperands(later_iid)) |lop| {
                        if (lop.kind == .use) {
                            has_later_use = true;
                            break;
                        }
                    }
                    if (has_later_use) break;
                }
                skip_call_clobber = !has_later_use;
            }
            const eff_clobbers_gp = (if (skip_call_clobber) 0 else inst.clobbers_gp) | (if (inst.flags.is_terminator) avoid_gp else 0);
            const eff_clobbers_fp = (if (skip_call_clobber) 0 else inst.clobbers_fp) | (if (inst.flags.is_terminator) avoid_fp else 0);
            const eff_clobbers_fp_wide = if (skip_call_clobber or !inst.flags.is_call) 0 else vfunc.target.fp_call_clobbers_wide;
            if (eff_clobbers_gp != 0 or eff_clobbers_fp != 0 or eff_clobbers_fp_wide != 0 or avoid_gp != 0 or avoid_fp != 0) {
                // 3-point layout: pos = use/early_def start, pos + 1 = clobber, pos + 2 = def.
                try clobbers.append(gpa, .{
                    .pos = cursor + 1,
                    .mask_gp = eff_clobbers_gp,
                    .mask_fp = eff_clobbers_fp,
                    .mask_fp_wide = eff_clobbers_fp_wide,
                    .avoid_gp = avoid_gp,
                    .avoid_fp = avoid_fp,
                });
            }
            cursor += 3;
        }
        cursor += 2; // edge-arg use slot at block_end[bi] - 2
        block_end[bi] = cursor;
    }

    // 3. Exact backward dataflow liveness over reachable blocks.
    const words = (num_vregs + 63) / 64;
    const live_in = try gpa.alloc(u64, num_blocks * words);
    defer gpa.free(live_in);
    @memset(live_in, 0);
    const live_out = try gpa.alloc(u64, num_blocks * words);
    defer gpa.free(live_out);
    @memset(live_out, 0);

    if (words > 0) {
        try computeLiveness(gpa, vfunc, rpo_blocks, words, live_in, live_out);
    }

    // 4. Build exact segmented live ranges & run priority-ordered greedy allocation
    //    with lazy block-boundary live-range splitting and spill-slot reuse.
    const vreg_homes = try gpa.alloc(Location, num_vregs);
    errdefer gpa.free(vreg_homes);
    @memset(vreg_homes, .none);

    var spill_slots: std.ArrayListUnmanaged(SpillSlotInfo) = .empty;
    errdefer spill_slots.deinit(gpa);

    const is_split = try gpa.alloc(bool, num_vregs);
    defer gpa.free(is_split);
    @memset(is_split, false);
    const vreg_span_ranges = try gpa.alloc(ExtraRange, num_vregs);
    defer gpa.free(vreg_span_ranges);
    @memset(vreg_span_ranges, .{});
    const block_rpo_idx = try gpa.alloc(u32, num_blocks);
    defer gpa.free(block_rpo_idx);
    @memset(block_rpo_idx, std.math.maxInt(u32));
    for (rpo_blocks, 0..) |bid, ri| {
        block_rpo_idx[bid.index()] = @intCast(ri);
    }

    const is_split_call_inst = try gpa.alloc(bool, num_insts);
    defer gpa.free(is_split_call_inst);
    @memset(is_split_call_inst, false);

    var split_state: SplitState = .{
        .vreg_homes = vreg_homes,
        .is_split = is_split,
        .vreg_span_ranges = vreg_span_ranges,
        .all_spans = &.{},
        .block_rpo_idx = block_rpo_idx,
        .is_split_call_inst = is_split_call_inst,
        .any_split = false,
    };
    defer gpa.free(split_state.all_spans);

    if (num_vregs > 0) {
        try regalloc_greedy.runSegmentedGreedyAlloc(
            gpa,
            vfunc,
            rpo_blocks,
            block_start,
            block_end,
            inst_pos,
            clobbers.items,
            words,
            live_in,
            live_out,
            &split_state,
            &spill_slots,
        );
    }

    // Record the boundary between vreg home spill slots (which may be live across blocks)
    // and Phase 2 emergency save / cycle-temp slots (strictly intra-instruction / intra-edge).
    const num_home_slots: u32 = @intCast(spill_slots.items.len);

    // 5. Phase 2: Per-instruction legalization & edge parallel-copy resolution.
    const operand_regs = try gpa.alloc(PhysReg, vfunc.operands.items.len);
    errdefer gpa.free(operand_regs);
    @memset(operand_regs, .none);

    const before_inst = try gpa.alloc(ExtraRange, num_insts);
    errdefer gpa.free(before_inst);
    @memset(before_inst, .{});

    const after_inst = try gpa.alloc(ExtraRange, num_insts);
    errdefer gpa.free(after_inst);
    @memset(after_inst, .{});

    const block_edge_base = try gpa.alloc(u32, num_blocks);
    errdefer gpa.free(block_edge_base);
    var total_edges: u32 = 0;
    for (vfunc.blocks.items, 0..) |*blk, bi| {
        block_edge_base[bi] = total_edges;
        total_edges += @intCast(blk.succs.items.len);
    }
    const edge_edits = try gpa.alloc(ExtraRange, total_edges);
    errdefer gpa.free(edge_edits);
    @memset(edge_edits, .{});

    var edits: std.ArrayListUnmanaged(Edit) = .empty;
    errdefer edits.deinit(gpa);

    // Reusable temp spill slot for pure spill-to-spill parallel-copy cycles.
    var cycle_tmp_slot: SpillSlot = .none;

    // Reusable per-instruction live-through save slots (stored in before_inst,
    // immediately restored in after_inst of the same instruction).
    var save_slot_pool: [4]std.ArrayListUnmanaged(SpillSlot) = .{ .empty, .empty, .empty, .empty };
    defer for (&save_slot_pool) |*p| p.deinit(gpa);

    // Reusable per-block live bitset and per-operand live-after flags so `legalizeInst`
    // can walk each block in FORWARD execution order with exact `live_after` bitsets.
    const cur_live = try gpa.alloc(u64, words);
    defer gpa.free(cur_live);
    const op_live_after = try gpa.alloc(bool, vfunc.operands.items.len);
    defer gpa.free(op_live_after);

    // Precompute registers already touched by linear scan / fixed operands / clobbers
    // (plus caller-saved regs) so `legalizeInst`'s spill-temp selection can prefer high-index
    // already-used regs without forcing extra callee-saved prologue/epilogue saves.
    var func_used_regs: [2]u64 = .{ vfunc.target.gp_caller_saved, vfunc.target.fp_caller_saved };
    for (vfunc.vregs.items, split_state.vreg_homes) |info, h| {
        if (h == .reg) func_used_regs[@backingInt(info.class)] |= h.reg.mask();
    }
    for (vfunc.insts.items) |inst| {
        func_used_regs[@backingInt(RegClass.gp)] |= inst.clobbers_gp;
        func_used_regs[@backingInt(RegClass.fp)] |= inst.clobbers_fp;
    }
    for (vfunc.operands.items) |op| {
        if (op.constraint == .fixed) {
            func_used_regs[@backingInt(vfunc.vregInfo(op.vreg).class)] |= op.constraint.fixed.mask();
        }
    }

    var legalize_ctx: regalloc_legalize.LegalizeCtx = .{
        .gpa = gpa,
        .vfunc = vfunc,
        .split_state = &split_state,
        .inst_pos = inst_pos,
        .operand_regs = operand_regs,
        .spill_slots = &spill_slots,
        .edits = &edits,
        .cycle_tmp_slot = &cycle_tmp_slot,
        .save_slot_pool = &save_slot_pool,
        .func_used_regs = func_used_regs,
    };

    for (rpo_blocks) |bid| {
        const bi = bid.index();
        const blk = vfunc.blockConst(bid);

        // Pass A (backward): compute exact `live_after` at every instruction and snapshot
        // `op_live_after[oi]` for each operand. At the end of this scan, `cur_live` equals
        // exact `live_before[0]`.
        if (words > 0) {
            @memcpy(cur_live, live_out[bi * words .. (bi + 1) * words]);
        }
        var bk: usize = blk.insts.items.len;
        while (bk > 0) {
            bk -= 1;
            const iid = blk.insts.items[bk];
            const op_range = vfunc.insts.items[iid.index()].operands;
            const ops = vfunc.operands.items[op_range.start .. op_range.start + op_range.len];
            for (ops, 0..) |op, oi| {
                op_live_after[op_range.start + oi] = testBit(cur_live, op.vreg.index());
            }
            for (ops) |op| {
                if (op.kind != .use) clearBit(cur_live, op.vreg.index());
            }
            for (ops) |op| {
                if (op.kind == .use) setBit(cur_live, op.vreg.index());
            }
        }

        // Pass B (forward): replay exact `live_after[k]` forward from `live_before[0]` so
        // `legalizeInst`'s reload-cache hint tracks the exact forward register-cache state
        // that `runForwardSpillCachePass` will see!
        legalize_ctx.cache_hint.clear();
        for (blk.insts.items) |iid| {
            const op_range = vfunc.insts.items[iid.index()].operands;
            const ops = vfunc.operands.items[op_range.start .. op_range.start + op_range.len];
            for (ops, 0..) |op, oi| {
                if (op.kind == .use and !op_live_after[op_range.start + oi]) {
                    clearBit(cur_live, op.vreg.index());
                }
            }
            for (ops, 0..) |op, oi| {
                if (op.kind != .use) {
                    if (op_live_after[op_range.start + oi]) {
                        setBit(cur_live, op.vreg.index());
                    } else {
                        clearBit(cur_live, op.vreg.index());
                    }
                }
            }
            try legalize_ctx.legalizeInst(bid, iid, cur_live, &before_inst[iid.index()], &after_inst[iid.index()]);
        }
        if (words > 0) {
            assert(std.mem.eql(u64, cur_live, live_out[bi * words .. (bi + 1) * words]));
        }

        // Resolve parallel copies on every outgoing edge (block-param args + split live-throughs).
        for (blk.succs.items, 0..) |edge, si| {
            const target_blk = vfunc.blockConst(edge.target);
            const args = vfunc.edgeArgs(edge);
            if (args.len == 0 and !split_state.any_split) continue;

            var copies: std.ArrayListUnmanaged(ParallelCopy) = .empty;
            defer copies.deinit(gpa);

            for (args, target_blk.params.items) |arg_v, param_v| {
                const dst_loc = split_state.homeAtBlockStart(param_v, edge.target);
                const src_loc = split_state.homeAtBlockEnd(arg_v, bid);
                if (dst_loc == .none or dst_loc == .remat) continue; // dead or remat block parameter
                if (src_loc == .none) return error.InvalidEdge;
                if (dst_loc.eql(src_loc)) continue;
                const info = vfunc.vregInfo(param_v);
                try copies.append(gpa, .{
                    .class = info.class,
                    .dst = dst_loc,
                    .src = src_loc,
                    .byte_size = info.byte_size,
                });
            }

            if (split_state.any_split and words > 0) {
                const ti = edge.target.index();
                const succ_in = live_in[ti * words .. (ti + 1) * words];
                for (0..words) |wi| {
                    var bits = succ_in[wi];
                    while (bits != 0) {
                        const tz: usize = @ctz(bits);
                        bits &= bits - 1;
                        const vi = wi * 64 + tz;
                        if (vi >= num_vregs or !split_state.is_split[vi]) continue;
                        const v = VReg.fromIndex(@intCast(vi));
                        if (isBlockParam(target_blk, v)) continue;
                        const src_loc = split_state.homeAtBlockEnd(v, bid);
                        const dst_loc = split_state.homeAtBlockStart(v, edge.target);
                        if (dst_loc == .none or dst_loc == .remat) continue;
                        if (src_loc == .none) return error.InvalidEdge;
                        if (dst_loc.eql(src_loc)) continue;
                        const info = vfunc.vregInfo(v);
                        try copies.append(gpa, .{
                            .class = info.class,
                            .dst = dst_loc,
                            .src = src_loc,
                            .byte_size = info.byte_size,
                        });
                    }
                }
            }

            if (copies.items.len > 0) {
                const start_edit: u32 = @intCast(edits.items.len);
                try resolveParallelCopies(gpa, vfunc.target, copies.items, &spill_slots, &cycle_tmp_slot, &edits);
                edge_edits[block_edge_base[bi] + si] = .{
                    .start = start_edit,
                    .len = @intCast(edits.items.len - start_edit),
                };
            }
        }
    }

    // 5b. Intra-block redundant spill-reload, dead-load, and dead-store elimination.
    try regalloc_spill_cache.optimizeBlockSpillReloads(
        gpa,
        vfunc,
        rpo_blocks,
        &split_state,
        operand_regs,
        live_in,
        live_out,
        words,
        num_home_slots,
        spill_slots.items.len,
        before_inst,
        after_inst,
        edge_edits,
        block_edge_base,
        &edits,
    );

    // 6. Compute exact touched callee-saved register masks (operands, edits, AND inst clobbers).
    var used_gp: u64 = 0;
    var used_fp: u64 = 0;
    for (rpo_blocks) |bid| {
        const blk = vfunc.blockConst(bid);
        for (blk.insts.items) |iid| {
            const inst = vfunc.insts.items[iid.index()];
            used_gp |= inst.clobbers_gp;
            used_fp |= inst.clobbers_fp;
        }
    }
    for (vfunc.operands.items, operand_regs) |op, pr| {
        if (pr == .none) continue;
        switch (vfunc.vregInfo(op.vreg).class) {
            .gp => used_gp |= pr.mask(),
            .fp => used_fp |= pr.mask(),
        }
    }
    for (edits.items) |ed| {
        switch (ed) {
            .move_reg => |m| switch (m.class) {
                .gp => used_gp |= m.dst.mask() | m.src.mask(),
                .fp => used_fp |= m.dst.mask() | m.src.mask(),
            },
            .load_spill => |l| switch (l.class) {
                .gp => used_gp |= l.dst.mask(),
                .fp => used_fp |= l.dst.mask(),
            },
            .store_spill => |s| switch (s.class) {
                .gp => used_gp |= s.src.mask(),
                .fp => used_fp |= s.src.mask(),
            },
            .remat => |r| switch (r.class) {
                .gp => used_gp |= r.dst.mask(),
                .fp => used_fp |= r.dst.mask(),
            },
        }
    }

    const final_slots = try spill_slots.toOwnedSlice(gpa);
    errdefer gpa.free(final_slots);
    const final_edits = try edits.toOwnedSlice(gpa);

    return .{
        .rpo_blocks = rpo_blocks,
        .operand_regs = operand_regs,
        .vreg_homes = vreg_homes,
        .spill_slots = final_slots,
        .num_home_slots = num_home_slots,
        .edits = final_edits,
        .before_inst = before_inst,
        .after_inst = after_inst,
        .edge_edits = edge_edits,
        .block_edge_base = block_edge_base,
        .used_callee_saved_gp = used_gp & vfunc.target.gp_callee_saved,
        .used_callee_saved_fp = used_fp & vfunc.target.fp_callee_saved,
    };
}

fn validateVFunc(vfunc: *const VFunc) AllocError!void {
    const num_vregs = vfunc.vregs.items.len;
    const num_blocks = vfunc.blocks.items.len;
    const num_insts = vfunc.insts.items.len;
    const num_ops = vfunc.operands.items.len;

    for (vfunc.blocks.items) |*blk| {
        for (blk.params.items) |v| {
            if (v == .none or v.index() >= num_vregs) return error.InvalidOperand;
        }
        for (blk.insts.items) |iid| {
            if (iid == .none or iid.index() >= num_insts) return error.InvalidOperand;
        }
        for (blk.succs.items) |edge| {
            if (edge.target == .none or edge.target.index() >= num_blocks) return error.InvalidEdge;
            const target_blk = vfunc.blockConst(edge.target);
            if (@as(u64, edge.args.start) + edge.args.len > vfunc.edge_args.items.len) return error.InvalidEdge;
            if (edge.args.len != target_blk.params.items.len) return error.InvalidEdge;
            const args = vfunc.edgeArgs(edge);
            for (args, target_blk.params.items) |a, p| {
                if (a == .none or a.index() >= num_vregs) return error.InvalidEdge;
                if (vfunc.vregInfo(a).class != vfunc.vregInfo(p).class) return error.InvalidEdge;
            }
        }
    }

    for (vfunc.insts.items) |inst| {
        if (@as(u64, inst.operands.start) + inst.operands.len > num_ops) return error.InvalidOperand;
        const ops = vfunc.operands.items[inst.operands.start .. inst.operands.start + inst.operands.len];
        var fixed_use_gp: u64 = 0;
        var fixed_use_fp: u64 = 0;
        var fixed_def_gp: u64 = 0;
        var fixed_def_fp: u64 = 0;
        var tied_uses_seen: u64 = 0;
        for (ops, 0..) |op, oi| {
            if (op.vreg == .none or op.vreg.index() >= num_vregs) return error.InvalidOperand;
            const rc = vfunc.vregInfo(op.vreg).class;
            if (inst.flags.is_terminator and op.kind != .use) return error.InvalidOperand;
            // Disallow duplicate def/early_def of the same VReg on one instruction.
            if (op.kind != .use) {
                for (ops[0..oi]) |prev| {
                    if (prev.kind != .use and prev.vreg == op.vreg) return error.InvalidOperand;
                }
            }
            switch (op.constraint) {
                .any => {},
                .fixed => |r| {
                    if (!r.isValid()) return error.InvalidOperand;
                    if ((vfunc.target.allocatableMask(rc) & r.mask()) == 0) return error.InvalidOperand;
                    if (op.kind == .use) {
                        const m = if (rc == .gp) &fixed_use_gp else &fixed_use_fp;
                        // Duplicate fixed reg is only valid if referring to the exact same VReg.
                        if ((m.* & r.mask()) != 0) {
                            var same = false;
                            for (ops) |other| {
                                if (other.kind == .use and other.constraint == .fixed and other.constraint.fixed == r and other.vreg == op.vreg) {
                                    same = true;
                                } else if (other.kind == .use and other.constraint == .fixed and other.constraint.fixed == r and other.vreg != op.vreg) {
                                    return error.InvalidOperand;
                                }
                            }
                            if (!same) return error.InvalidOperand;
                        }
                        m.* |= r.mask();
                    } else {
                        const m = if (rc == .gp) &fixed_def_gp else &fixed_def_fp;
                        if ((m.* & r.mask()) != 0) return error.InvalidOperand;
                        m.* |= r.mask();
                    }
                },
                .tied => |use_idx| {
                    if (op.kind != .def) return error.InvalidOperand;
                    if (use_idx >= ops.len or use_idx >= 64) return error.InvalidOperand;
                    const u_op = ops[use_idx];
                    if (u_op.kind != .use) return error.InvalidOperand;
                    if (vfunc.vregInfo(u_op.vreg).class != rc) return error.InvalidOperand;
                    const bit = @as(u64, 1) << @intCast(use_idx);
                    if ((tied_uses_seen & bit) != 0) return error.InvalidOperand;
                    tied_uses_seen |= bit;
                },
            }
        }
        // Check cross-operand collisions after collecting all fixed masks:
        // 1) early_def fixed reg vs fixed use reg
        // 2) tied def pointing to a fixed use whose reg collides with a fixed def
        for (ops) |op| {
            if (op.kind == .early_def and op.constraint == .fixed) {
                const r = op.constraint.fixed;
                const um = if (vfunc.vregInfo(op.vreg).class == .gp) fixed_use_gp else fixed_use_fp;
                if ((um & r.mask()) != 0) return error.InvalidOperand;
            } else if (op.kind == .def and op.constraint == .tied) {
                const u_op = ops[op.constraint.tied];
                if (u_op.constraint == .fixed) {
                    const r = u_op.constraint.fixed;
                    const dm = if (vfunc.vregInfo(op.vreg).class == .gp) fixed_def_gp else fixed_def_fp;
                    if ((dm & r.mask()) != 0) return error.InvalidOperand;
                }
            }
        }
    }
}

pub fn isColdNoReturnBlock(vfunc: *const VFunc, bid: MBlockId) bool {
    if (bid.index() == 0) return false;
    const mb = vfunc.blockConst(bid);
    if (mb.succs.items.len != 0) return false;
    if (mb.is_cold) return true;
    // Any 0-successor non-entry block that does not end in a normal `ret` (e.g.
    // panic call + trap/unreach) is a cold noreturn tail block on every target.
    if (mb.insts.items.len == 0) return false;
    const last = &vfunc.insts.items[mb.insts.items[mb.insts.items.len - 1].index()];
    return !last.flags.is_ret;
}

fn computeRpo(
    gpa: Allocator,
    vfunc: *const VFunc,
    rpo_out: *std.ArrayListUnmanaged(MBlockId),
    reachable: []bool,
) Allocator.Error!void {
    // Hot-loop-aware RPO: in DFS postorder, children pushed FIRST finish EARLIER and
    // land LATER after reversing into RPO. So push cold / trampoline / lower-loop-depth /
    // else-arm successors FIRST, and push hot inner-loop bodies LAST so they land
    // immediately after their loop header (fall-through hot path!).
    const Frame = struct {
        bid: MBlockId,
        ordered_start: u32,
        ordered_len: u32,
        next_idx: u32,
    };

    var postorder: std.ArrayListUnmanaged(MBlockId) = .empty;
    defer postorder.deinit(gpa);

    var ordered_succs: std.ArrayListUnmanaged(MBlockId) = .empty;
    defer ordered_succs.deinit(gpa);

    var stack: std.ArrayListUnmanaged(Frame) = .empty;
    defer stack.deinit(gpa);

    const pushOrderedSuccs = struct {
        fn push(
            alloc: Allocator,
            vf: *const VFunc,
            bid: MBlockId,
            buf: *std.ArrayListUnmanaged(MBlockId),
        ) Allocator.Error!struct { start: u32, len: u32 } {
            const succs = vf.blockConst(bid).succs.items;
            const start: u32 = @intCast(buf.items.len);
            if (succs.len == 0) return .{ .start = start, .len = 0 };

            const Ranked = struct {
                target: MBlockId,
                priority: u32,
                orig_idx: u32,
            };
            var ranked: std.ArrayListUnmanaged(Ranked) = .empty;
            defer ranked.deinit(alloc);
            try ranked.ensureTotalCapacity(alloc, succs.len);

            for (succs, 0..) |edge, si| {
                const tb = vf.blockConst(edge.target);
                // Higher priority => pushed LATER => lands EARLIER in RPO (hotter fall-through)!
                var prio: u32 = 0;
                if (!tb.is_cold and !isColdNoReturnBlock(vf, edge.target)) prio += 100_000;
                if (!tb.is_trampoline) prio += 10_000;
                prio += @as(u32, @min(tb.loop_depth, 255)) * 64;
                if (si == 0) prio += 1; // prefer `then` arm when tied
                ranked.appendAssumeCapacity(.{
                    .target = edge.target,
                    .priority = prio,
                    .orig_idx = @intCast(si),
                });
            }

            // Sort ascending by priority: lowest priority pushed first, highest pushed last!
            std.mem.sort(Ranked, ranked.items, {}, struct {
                fn lessThan(_: void, a: Ranked, b: Ranked) bool {
                    if (a.priority != b.priority) return a.priority < b.priority;
                    return a.orig_idx > b.orig_idx;
                }
            }.lessThan);

            try buf.ensureUnusedCapacity(alloc, ranked.items.len);
            for (ranked.items) |r| buf.appendAssumeCapacity(r.target);
            return .{ .start = start, .len = @intCast(ranked.items.len) };
        }
    }.push;

    reachable[0] = true;
    const root_span = try pushOrderedSuccs(gpa, vfunc, MBlockId.fromIndex(0), &ordered_succs);
    try stack.append(gpa, .{
        .bid = MBlockId.fromIndex(0),
        .ordered_start = root_span.start,
        .ordered_len = root_span.len,
        .next_idx = 0,
    });

    while (stack.items.len > 0) {
        const top = &stack.items[stack.items.len - 1];
        if (top.next_idx < top.ordered_len) {
            const target = ordered_succs.items[top.ordered_start + top.next_idx];
            top.next_idx += 1;
            if (!reachable[target.index()]) {
                reachable[target.index()] = true;
                const span = try pushOrderedSuccs(gpa, vfunc, target, &ordered_succs);
                try stack.append(gpa, .{
                    .bid = target,
                    .ordered_start = span.start,
                    .ordered_len = span.len,
                    .next_idx = 0,
                });
            }
        } else {
            const finished = stack.pop().?;
            ordered_succs.shrinkRetainingCapacity(finished.ordered_start);
            try postorder.append(gpa, finished.bid);
        }
    }

    // Emit RPO (reverse postorder). Note: we deliberately do NOT sink cold 0-succ
    // blocks to the very end of RPO before linear-scan RA, because panic blocks use
    // values from earlier loops and tail-sinking stretches their live intervals across
    // unrelated loops, increasing register pressure. DFS priority (`!isColdNoReturnBlock`)
    // already keeps hot continuations before cold panic arms locally!
    try rpo_out.ensureTotalCapacity(gpa, postorder.items.len);
    var i: usize = postorder.items.len;
    while (i > 0) {
        i -= 1;
        rpo_out.appendAssumeCapacity(postorder.items[i]);
    }
}

fn computeLiveness(
    gpa: Allocator,
    vfunc: *const VFunc,
    rpo_blocks: []const MBlockId,
    words: usize,
    live_in: []u64,
    live_out: []u64,
) Allocator.Error!void {
    const num_blocks = vfunc.blocks.items.len;
    const block_use = try gpa.alloc(u64, num_blocks * words);
    defer gpa.free(block_use);
    @memset(block_use, 0);
    const block_def = try gpa.alloc(u64, num_blocks * words);
    defer gpa.free(block_def);
    @memset(block_def, 0);

    // Compute per-block upward-exposed uses and defs (excluding block params from block_def
    // because block params are cleared specifically on incoming edges).
    for (rpo_blocks) |bid| {
        const bi = bid.index();
        const blk = vfunc.blockConst(bid);
        const u_set = block_use[bi * words .. (bi + 1) * words];
        const d_set = block_def[bi * words .. (bi + 1) * words];

        for (blk.insts.items) |iid| {
            const ops = vfunc.instOperands(iid);
            for (ops) |op| {
                if (op.kind == .use) {
                    const vi = op.vreg.index();
                    if (!testBit(d_set, vi)) setBit(u_set, vi);
                }
            }
            for (ops) |op| {
                if (op.kind != .use) {
                    setBit(d_set, op.vreg.index());
                }
            }
        }
    }

    const tmp_edge = try gpa.alloc(u64, words);
    defer gpa.free(tmp_edge);
    const new_out = try gpa.alloc(u64, words);
    defer gpa.free(new_out);

    var changed = true;
    while (changed) {
        changed = false;
        var ri: usize = rpo_blocks.len;
        while (ri > 0) {
            ri -= 1;
            const bid = rpo_blocks[ri];
            const bi = bid.index();
            const blk = vfunc.blockConst(bid);

            @memset(new_out, 0);
            for (blk.succs.items) |edge| {
                const ti = edge.target.index();
                const target_blk = vfunc.blockConst(edge.target);
                @memcpy(tmp_edge, live_in[ti * words .. (ti + 1) * words]);
                for (target_blk.params.items) |p| clearBit(tmp_edge, p.index());
                for (vfunc.edgeArgs(edge)) |a| setBit(tmp_edge, a.index());
                for (0..words) |w| new_out[w] |= tmp_edge[w];
            }

            const out_slice = live_out[bi * words .. (bi + 1) * words];
            const in_slice = live_in[bi * words .. (bi + 1) * words];
            const u_set = block_use[bi * words .. (bi + 1) * words];
            const d_set = block_def[bi * words .. (bi + 1) * words];

            for (0..words) |w| {
                const next_out = new_out[w];
                const next_in = u_set[w] | (next_out & ~d_set[w]);
                if (next_out != out_slice[w] or next_in != in_slice[w]) {
                    out_slice[w] = next_out;
                    in_slice[w] = next_in;
                    changed = true;
                }
            }
        }
    }
}


pub fn isBlockParam(blk: *const mach.MBlock, v: VReg) bool {
    for (blk.params.items) |p| {
        if (p == v) return true;
    }
    return false;
}

pub fn blockWeight(vfunc: *const VFunc, bid: MBlockId) u64 {
    const blk = vfunc.blockConst(bid);
    if (blk.is_cold or isColdNoReturnBlock(vfunc, bid)) return 1;
    return loopWeight(blk.loop_depth);
}


pub fn isDefOfInst(ops: []const Operand, v: VReg) bool {
    for (ops) |op| {
        if (op.kind != .use and op.vreg == v) return true;
    }
    return false;
}

pub fn allocSpillSlot(
    gpa: Allocator,
    spill_slots: *std.ArrayListUnmanaged(SpillSlotInfo),
    byte_size: u8,
) Allocator.Error!SpillSlot {
    const id = SpillSlot.fromIndex(@intCast(spill_slots.items.len));
    const sz: u16 = @max(@as(u16, byte_size), 1);
    try spill_slots.append(gpa, .{
        .size = sz,
        .alignment = spillAlign(byte_size),
    });
    return id;
}

pub fn spillAlign(byte_size: u8) u16 {
    if (byte_size <= 1) return 1;
    if (byte_size <= 2) return 2;
    if (byte_size <= 4) return 4;
    if (byte_size <= 8) return 8;
    if (byte_size <= 16) return 16;
    return 32;
}

pub fn loopWeight(depth: u16) u64 {
    return switch (@min(depth, 4)) {
        0 => 4,
        1 => 128,
        2 => 4096,
        3 => 131072,
        else => 4194304,
    };
}

inline fn setBit(words: []u64, idx: u32) void {
    words[idx >> 6] |= @as(u64, 1) << @intCast(idx & 63);
}

inline fn clearBit(words: []u64, idx: u32) void {
    words[idx >> 6] &= ~(@as(u64, 1) << @intCast(idx & 63));
}

pub inline fn testBit(words: []const u64, idx: u32) bool {
    return (words[idx >> 6] & (@as(u64, 1) << @intCast(idx & 63))) != 0;
}
