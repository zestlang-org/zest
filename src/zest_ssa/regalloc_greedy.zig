//! Segmented greedy register allocation, loop-backedge affinity grouping,
//! live-range splitting/eviction, and spill-slot coloring for ZestSSA.
//!
//! Extracted from `regalloc.zig`, which drives liveness/RPO and calls
//! `runSegmentedGreedyAlloc`. Parameterized solely by `mach.TargetDesc`.

const std = @import("std");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;

const mach = @import("mach.zig");
const regalloc = @import("regalloc.zig");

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

const Location = regalloc.Location;
const SpillSlotInfo = regalloc.SpillSlotInfo;
const AllocResult = regalloc.AllocResult;
const ClobberPoint = regalloc.ClobberPoint;
const LiveSeg = regalloc.LiveSeg;
const BlockSpan = regalloc.BlockSpan;
const SplitState = regalloc.SplitState;
const clobberMaskFor = regalloc.clobberMaskFor;
const isColdNoReturnBlock = regalloc.isColdNoReturnBlock;
const isBlockParam = regalloc.isBlockParam;
const blockWeight = regalloc.blockWeight;
const allocSpillSlot = regalloc.allocSpillSlot;
const spillAlign = regalloc.spillAlign;
const loopWeight = regalloc.loopWeight;
const testBit = regalloc.testBit;

const Bundle = struct {
    vreg: VReg,
    span_indices: []u32,
    segs: []LiveSeg,
    weight: u64,
    prio_weight: u64,
    /// Heap ordering priority (equals `group_max_prio[root]` for loop-backedge affinity
    /// groups so every member of a loop-carried chain allocates consecutively with consistent
    /// priority, avoiding split-brain register/spill mismatches across the backedge).
    heap_prio: u64 = 0,
    /// Heap tie-break length (equals `group_total_len[root]` for backedge affinity groups).
    heap_len: u32 = 0,
    /// Heap tie-break cluster key (`root` for backedge groups, `maxInt(u32)` otherwise).
    group_key: u32 = std.math.maxInt(u32),
    /// Spill weight density (`(prio_weight * 64) / max(total_len, 1)`), used by bounded
    /// eviction to let short hot loop ranges evict long low-density outer live-throughs
    /// without ping-pong cycles.
    density: u64,
    total_len: u32,
    forb: u64,
    avoid: u64,
    splits_done: u8,
    evictions: u8,
    /// True iff at least one span in `span_indices` lies inside a loop (`loop_depth > 0`).
    has_loop_use: bool = false,
};

pub fn runSegmentedGreedyAlloc(
    gpa: Allocator,
    vfunc: *const VFunc,
    rpo_blocks: []const MBlockId,
    block_start: []const u32,
    block_end: []const u32,
    inst_pos: []const u32,
    clobbers: []const ClobberPoint,
    words: usize,
    live_in: []const u64,
    live_out: []const u64,
    split_state: *SplitState,
    spill_slots: *std.ArrayListUnmanaged(SpillSlotInfo),
) Allocator.Error!void {
    const num_vregs = vfunc.vregs.items.len;
    const num_blocks = vfunc.blocks.items.len;

    const hints = try gpa.alloc(PhysReg, num_vregs);
    defer gpa.free(hints);
    @memset(hints, .none);

    // Secondary fixed-register hint capturing the hottest `.use` fixed constraint on each
    // VReg (e.g. a parameter defined in `%rdi` and forwarded to a call/tail-call arg in `%rsi`).
    const use_hints = try gpa.alloc(PhysReg, num_vregs);
    defer gpa.free(use_hints);
    @memset(use_hints, .none);

    const use_hint_weights = try gpa.alloc(u64, num_vregs);
    defer gpa.free(use_hint_weights);
    @memset(use_hint_weights, 0);

    const extra_avoid = try gpa.alloc(u64, num_vregs);
    defer gpa.free(extra_avoid);
    @memset(extra_avoid, 0);

    const tied_uses = try gpa.alloc(VReg, num_vregs);
    defer gpa.free(tied_uses);
    @memset(tied_uses, .none);

    const coalesce_partners = try gpa.alloc(VReg, num_vregs);
    defer gpa.free(coalesce_partners);
    @memset(coalesce_partners, .none);

    const coalesce_prios = try gpa.alloc(u64, num_vregs);
    defer gpa.free(coalesce_prios);
    @memset(coalesce_prios, 0);

    const def_counts = try gpa.alloc(u32, num_vregs);
    defer gpa.free(def_counts);
    @memset(def_counts, 0);

    const remat_insts = try gpa.alloc(VInstId, num_vregs);
    defer gpa.free(remat_insts);
    @memset(remat_insts, .none);

    // Precompute incoming predecessors for every reachable block (used by split edge-cost
    // and spill-slot boundary occupancy).
    const pred_counts = try gpa.alloc(u32, num_blocks);
    defer gpa.free(pred_counts);
    @memset(pred_counts, 0);
    for (rpo_blocks) |bid| {
        for (vfunc.blockConst(bid).succs.items) |edge| {
            pred_counts[edge.target.index()] += 1;
        }
    }
    const pred_ranges = try gpa.alloc(ExtraRange, num_blocks);
    defer gpa.free(pred_ranges);
    var total_preds: u32 = 0;
    for (0..num_blocks) |bi| {
        pred_ranges[bi] = .{ .start = total_preds, .len = pred_counts[bi] };
        total_preds += pred_counts[bi];
    }
    const all_preds = try gpa.alloc(MBlockId, total_preds);
    defer gpa.free(all_preds);
    @memset(pred_counts, 0);
    for (rpo_blocks) |bid| {
        for (vfunc.blockConst(bid).succs.items) |edge| {
            const ti = edge.target.index();
            all_preds[pred_ranges[ti].start + pred_counts[ti]] = bid;
            pred_counts[ti] += 1;
        }
    }

    // Maximum intra-block call split points per basic block (caps worst-case span count
    // in huge straight-line blocks with hundreds of calls, guaranteeing linear compile time).
    const max_call_splits_per_block: usize = 16;

    // Affinity edges collected during the single RPO scan for pre-allocation phi/copy/tied
    // bundle coalescing (union-find over non-overlapping VRegs).
    var affinity_edges: std.ArrayListUnmanaged(AffinityEdge) = .empty;
    defer affinity_edges.deinit(gpa);

    // Build exact per-block (and intra-block call-partitioned) live spans for every VReg
    // in a single sparse pass over RPO blocks.
    const RawSpan = struct {
        vi: u32,
        span: BlockSpan,
    };
    var raw_spans: std.ArrayListUnmanaged(RawSpan) = .empty;
    defer raw_spans.deinit(gpa);

    const span_counts = try gpa.alloc(u32, num_vregs);
    defer gpa.free(span_counts);
    @memset(span_counts, 0);

    // Sparse per-block scratch arrays indexed by `vi`.
    const seen_stamp = try gpa.alloc(u32, num_vregs);
    defer gpa.free(seen_stamp);
    @memset(seen_stamp, 0);
    const blk_smin = try gpa.alloc(u32, num_vregs);
    defer gpa.free(blk_smin);
    const blk_smax = try gpa.alloc(u32, num_vregs);
    defer gpa.free(blk_smax);
    const blk_wsum = try gpa.alloc(u64, num_vregs);
    defer gpa.free(blk_wsum);
    const blk_is_def = try gpa.alloc(bool, num_vregs);
    defer gpa.free(blk_is_def);
    const touched_slot = try gpa.alloc(u32, num_vregs);
    defer gpa.free(touched_slot);

    var touched_vregs: std.ArrayListUnmanaged(u32) = .empty;
    defer touched_vregs.deinit(gpa);

    // Per-sub-segment weights & def flags for call-bearing blocks (only populated when a
    // block actually has >= 1 intra-block call split point!).
    var seg_weights: std.ArrayListUnmanaged([max_call_splits_per_block + 1]u64) = .empty;
    defer seg_weights.deinit(gpa);
    var seg_def_idx: std.ArrayListUnmanaged(u8) = .empty;
    defer seg_def_idx.deinit(gpa);

    const AccessKind = enum { use, def };
    const SegmentTracking = enum { none, record };

    const touchPos = struct {
        fn touch(
            alloc: Allocator,
            vi: u32,
            pos: u32,
            w_add: u64,
            access: AccessKind,
            seg_i: usize,
            seg_tracking: SegmentTracking,
            stamp: u32,
            stamps: []u32,
            smin: []u32,
            smax: []u32,
            wsum: []u64,
            is_defs: []bool,
            t_slot: []u32,
            touched: *std.ArrayListUnmanaged(u32),
            s_weights: *std.ArrayListUnmanaged([max_call_splits_per_block + 1]u64),
            s_def_idx: *std.ArrayListUnmanaged(u8),
        ) Allocator.Error!void {
            const is_def = access == .def;
            if (stamps[vi] != stamp) {
                stamps[vi] = stamp;
                smin[vi] = pos;
                smax[vi] = pos;
                wsum[vi] = w_add;
                is_defs[vi] = is_def;
                const slot: u32 = @intCast(touched.items.len);
                t_slot[vi] = slot;
                try touched.append(alloc, vi);
                if (seg_tracking == .record) {
                    var sw: [max_call_splits_per_block + 1]u64 = @splat(0);
                    sw[seg_i] = w_add;
                    try s_weights.append(alloc, sw);
                    try s_def_idx.append(alloc, if (is_def) @intCast(seg_i) else 255);
                }
            } else {
                if (pos < smin[vi]) smin[vi] = pos;
                if (pos > smax[vi]) smax[vi] = pos;
                wsum[vi] +|= w_add;
                if (is_def) is_defs[vi] = true;
                if (seg_tracking == .record) {
                    const slot = t_slot[vi];
                    s_weights.items[slot][seg_i] +|= w_add;
                    if (is_def) s_def_idx.items[slot] = @intCast(seg_i);
                }
            }
        }
    }.touch;

    const CallSplit = struct {
        pos: u32,
        mask_gp: u64,
        mask_fp: u64,
        mask_fp_wide: u64,
        avoid_gp: u64,
        avoid_fp: u64,
    };

    var clobber_cursor: usize = 0;

    for (rpo_blocks, 0..) |bid, rpo_idx| {
        const bi = bid.index();
        const blk = vfunc.blockConst(bid);
        const b_start = block_start[bi];
        const b_end = block_end[bi];
        const stamp: u32 = @intCast(rpo_idx + 1);
        const blk_w = blockWeight(vfunc, bid);
        touched_vregs.clearRetainingCapacity();
        seg_weights.clearRetainingCapacity();
        seg_def_idx.clearRetainingCapacity();

        // Advance `clobber_cursor` to the slice of `clobbers` inside `[b_start, b_end)`.
        while (clobber_cursor < clobbers.len and clobbers[clobber_cursor].pos < b_start) : (clobber_cursor += 1) {}
        var clobber_end = clobber_cursor;
        while (clobber_end < clobbers.len and clobbers[clobber_end].pos < b_end) : (clobber_end += 1) {}
        const blk_clobbers = clobbers[clobber_cursor..clobber_end];
        clobber_cursor = clobber_end;

        // Identify up to `max_call_splits_per_block` intra-block call split points in `bid`.
        // Only split on non-terminator calls with non-zero clobbers and no early_def / use+def
        // aliasing of the same VReg so fixed call-arg and return constraints stay intact.
        var call_splits: [max_call_splits_per_block]CallSplit = undefined;
        var num_call_splits: usize = 0;
        if (blk_clobbers.len > 0) {
            var ci: usize = 0;
            for (blk.insts.items) |iid| {
                if (num_call_splits >= max_call_splits_per_block) break;
                const inst = vfunc.insts.items[iid.index()];
                if (!inst.flags.is_call or inst.flags.is_terminator) continue;
                const pos = inst_pos[iid.index()];
                const clob_pos = pos + 1;
                while (ci < blk_clobbers.len and blk_clobbers[ci].pos < clob_pos) : (ci += 1) {}
                if (ci >= blk_clobbers.len or blk_clobbers[ci].pos != clob_pos) continue;
                const cp = blk_clobbers[ci];
                if ((cp.mask_gp | cp.mask_fp | cp.mask_fp_wide) == 0) continue;

                // Ensure no early_def and no VReg is both used and defined at this call.
                const ops = vfunc.instOperands(iid);
                var safe_split = true;
                for (ops) |op| {
                    if (op.kind == .early_def) {
                        safe_split = false;
                        break;
                    }
                    if (op.kind == .def) {
                        for (ops) |uop| {
                            if (uop.kind == .use and uop.vreg == op.vreg) {
                                safe_split = false;
                                break;
                            }
                        }
                        if (!safe_split) break;
                    }
                }
                if (!safe_split) continue;

                split_state.is_split_call_inst[iid.index()] = true;
                call_splits[num_call_splits] = .{
                    .pos = pos,
                    .mask_gp = cp.mask_gp,
                    .mask_fp = cp.mask_fp,
                    .mask_fp_wide = cp.mask_fp_wide,
                    .avoid_gp = cp.avoid_gp,
                    .avoid_fp = cp.avoid_fp,
                };
                num_call_splits += 1;
            }
        }
        const seg_tracking: SegmentTracking = if (num_call_splits > 0) .record else .none;

        if (words > 0) {
            const in_slice = live_in[bi * words .. (bi + 1) * words];
            const out_slice = live_out[bi * words .. (bi + 1) * words];
            for (0..words) |wi| {
                var bits = in_slice[wi];
                while (bits != 0) {
                    const tz: usize = @ctz(bits);
                    bits &= bits - 1;
                    const vi = wi * 64 + tz;
                    if (vi < num_vregs) {
                        try touchPos(gpa, @intCast(vi), b_start, 0, .use, 0, seg_tracking, stamp, seen_stamp, blk_smin, blk_smax, blk_wsum, blk_is_def, touched_slot, &touched_vregs, &seg_weights, &seg_def_idx);
                    }
                }
                bits = out_slice[wi];
                while (bits != 0) {
                    const tz: usize = @ctz(bits);
                    bits &= bits - 1;
                    const vi = wi * 64 + tz;
                    if (vi < num_vregs) {
                        try touchPos(gpa, @intCast(vi), b_end - 1, 0, .use, num_call_splits, seg_tracking, stamp, seen_stamp, blk_smin, blk_smax, blk_wsum, blk_is_def, touched_slot, &touched_vregs, &seg_weights, &seg_def_idx);
                    }
                }
            }
        }

        for (blk.params.items) |p| {
            const vi = p.index();
            def_counts[vi] +|= 1;
            try touchPos(gpa, vi, b_start, blk_w, .def, 0, seg_tracking, stamp, seen_stamp, blk_smin, blk_smax, blk_wsum, blk_is_def, touched_slot, &touched_vregs, &seg_weights, &seg_def_idx);
        }

        var cur_seg: usize = 0;
        for (blk.insts.items) |iid| {
            const pos = inst_pos[iid.index()];
            const inst = vfunc.insts.items[iid.index()];
            const ops = vfunc.instOperands(iid);
            const is_split_call = split_state.is_split_call_inst[iid.index()];

            if (inst.flags.is_remat and
                !inst.flags.is_call and
                !inst.flags.is_terminator and
                !inst.flags.is_ret and
                inst.clobbers_gp == 0 and
                inst.clobbers_fp == 0 and
                ops.len == 1 and
                ops[0].kind == .def and
                ops[0].constraint == .any)
            {
                remat_insts[ops[0].vreg.index()] = iid;
            }
            if (inst.flags.is_move and ops.len == 2 and ops[0].kind == .def and ops[1].kind == .use) {
                const dv = ops[0].vreg;
                const sv = ops[1].vreg;
                if (dv != sv and vfunc.vregInfo(dv).class == vfunc.vregInfo(sv).class) {
                    try affinity_edges.append(gpa, .{ .u = dv.index(), .v = sv.index(), .weight = blk_w });
                    if (blk_w >= coalesce_prios[dv.index()]) {
                        coalesce_partners[dv.index()] = sv;
                        coalesce_prios[dv.index()] = blk_w;
                    }
                    if (blk_w >= coalesce_prios[sv.index()]) {
                        coalesce_partners[sv.index()] = dv;
                        coalesce_prios[sv.index()] = blk_w;
                    }
                }
            }
            var inst_fixed_use_gp: u64 = 0;
            var inst_fixed_use_fp: u64 = 0;
            const def_seg: usize = if (is_split_call) cur_seg + 1 else cur_seg;
            for (ops) |op| {
                const vi = op.vreg.index();
                switch (op.kind) {
                    .use => try touchPos(gpa, vi, pos, blk_w, .use, cur_seg, seg_tracking, stamp, seen_stamp, blk_smin, blk_smax, blk_wsum, blk_is_def, touched_slot, &touched_vregs, &seg_weights, &seg_def_idx),
                    .early_def => {
                        def_counts[vi] +|= 1;
                        try touchPos(gpa, vi, pos, blk_w, .def, cur_seg, seg_tracking, stamp, seen_stamp, blk_smin, blk_smax, blk_wsum, blk_is_def, touched_slot, &touched_vregs, &seg_weights, &seg_def_idx);
                        try touchPos(gpa, vi, pos + 2, 0, .def, def_seg, seg_tracking, stamp, seen_stamp, blk_smin, blk_smax, blk_wsum, blk_is_def, touched_slot, &touched_vregs, &seg_weights, &seg_def_idx);
                    },
                    .def => {
                        def_counts[vi] +|= 1;
                        try touchPos(gpa, vi, pos + 2, blk_w, .def, def_seg, seg_tracking, stamp, seen_stamp, blk_smin, blk_smax, blk_wsum, blk_is_def, touched_slot, &touched_vregs, &seg_weights, &seg_def_idx);
                    },
                }
                switch (op.constraint) {
                    .fixed => |r| {
                        if (op.kind == .use) {
                            if (use_hints[vi] == .none or blk_w > use_hint_weights[vi]) {
                                use_hints[vi] = r;
                                use_hint_weights[vi] = blk_w;
                            }
                            if (hints[vi] == .none) hints[vi] = r;
                            switch (vfunc.vregInfo(op.vreg).class) {
                                .gp => inst_fixed_use_gp |= r.mask(),
                                .fp => inst_fixed_use_fp |= r.mask(),
                            }
                        } else if (hints[vi] == .none) {
                            hints[vi] = r;
                        }
                    },
                    .tied => |use_idx| {
                        const u_vreg = ops[use_idx].vreg;
                        if (tied_uses[vi] == .none) tied_uses[vi] = u_vreg;
                        // Record bidirectional coalescing preference so whichever of {def, use}
                        // allocates first under priority ordering, the other coalesces with it!
                        if (u_vreg != op.vreg and vfunc.vregInfo(u_vreg).class == vfunc.vregInfo(op.vreg).class) {
                            try affinity_edges.append(gpa, .{ .u = vi, .v = u_vreg.index(), .weight = blk_w });
                            if (blk_w >= coalesce_prios[u_vreg.index()]) {
                                coalesce_partners[u_vreg.index()] = op.vreg;
                                coalesce_prios[u_vreg.index()] = blk_w;
                            }
                            if (blk_w >= coalesce_prios[vi]) {
                                coalesce_partners[vi] = u_vreg;
                                coalesce_prios[vi] = blk_w;
                            }
                        }
                    },
                    .any => {},
                }
            }
            if (inst.flags.restrict_fp_low16) {
                for (ops) |op| {
                    if (vfunc.vregInfo(op.vreg).class == .fp) {
                        extra_avoid[op.vreg.index()] |= ~@as(u64, 0xffff);
                    }
                }
            }
            if (is_split_call) cur_seg += 1;
            if (inst_fixed_use_gp != 0 or inst_fixed_use_fp != 0) {
                for (ops) |op| {
                    if (op.kind == .use and op.constraint != .fixed) {
                        const fm = switch (vfunc.vregInfo(op.vreg).class) {
                            .gp => inst_fixed_use_gp,
                            .fp => inst_fixed_use_fp,
                        };
                        extra_avoid[op.vreg.index()] |= fm;
                    }
                }
            }
        }

        for (blk.succs.items) |edge| {
            const target_blk = vfunc.blockConst(edge.target);
            const edge_w = loopWeight(@max(blk.loop_depth, target_blk.loop_depth));
            const is_backedge = split_state.block_rpo_idx[edge.target.index()] <= rpo_idx;
            const aff_w: u64 = if (is_backedge) edge_w *| 2 else edge_w;
            const args = vfunc.edgeArgs(edge);
            for (args, target_blk.params.items) |a, p| {
                const vi = a.index();
                try touchPos(gpa, vi, b_end - 2, blk_w, .use, num_call_splits, seg_tracking, stamp, seen_stamp, blk_smin, blk_smax, blk_wsum, blk_is_def, touched_slot, &touched_vregs, &seg_weights, &seg_def_idx);
                if (a != p and vfunc.vregInfo(a).class == vfunc.vregInfo(p).class) {
                    try affinity_edges.append(gpa, .{
                        .u = p.index(),
                        .v = a.index(),
                        .weight = aff_w,
                        .is_backedge = is_backedge,
                    });
                    if (edge_w >= coalesce_prios[p.index()]) {
                        coalesce_partners[p.index()] = a;
                        coalesce_prios[p.index()] = edge_w;
                    }
                    if (edge_w >= coalesce_prios[a.index()]) {
                        coalesce_partners[a.index()] = p;
                        coalesce_prios[a.index()] = edge_w;
                    }
                }
            }
        }

        for (touched_vregs.items) |vi| {
            const s = blk_smin[vi];
            const e = blk_smax[vi];
            const rc = vfunc.vregs.items[vi].class;

            // Fast path: no intra-block call split points in `bid`, or VReg doesn't cross any
            // split call that clobbers its RegClass.
            var did_sub_split = false;
            if (seg_tracking == .record and s < e) {
                var j_first: usize = 0;
                while (j_first < num_call_splits and s > call_splits[j_first].pos) : (j_first += 1) {}
                var j_last: usize = num_call_splits;
                while (j_last > 0 and e < call_splits[j_last - 1].pos + 2) : (j_last -= 1) {}

                if (j_first < j_last) {
                    const v_bs = vfunc.vregs.items[vi].byte_size;
                    var any_rc_clobber = false;
                    for (j_first..j_last) |cj| {
                        const cm = clobberMaskFor(rc, v_bs, call_splits[cj].mask_gp, call_splits[cj].mask_fp, call_splits[cj].mask_fp_wide);
                        if (cm != 0) {
                            any_rc_clobber = true;
                            break;
                        }
                    }
                    if (any_rc_clobber) {
                        did_sub_split = true;
                        const slot = touched_slot[vi];
                        const sw = seg_weights.items[slot];
                        const d_idx = seg_def_idx.items[slot];

                        for (j_first..j_last + 1) |j| {
                            const seg_s: u32 = if (j == j_first) s else call_splits[j - 1].pos + 2;
                            const seg_e: u32 = if (j == j_last) e else call_splits[j].pos;
                            assert(seg_s <= seg_e);
                            var seg_forb: u64 = 0;
                            var seg_avoid: u64 = 0;
                            for (blk_clobbers) |cp| {
                                if (cp.pos > seg_s and cp.pos < seg_e) {
                                    seg_forb |= clobberMaskFor(rc, v_bs, cp.mask_gp, cp.mask_fp, cp.mask_fp_wide);
                                    seg_avoid |= if (rc == .gp) cp.avoid_gp else cp.avoid_fp;
                                }
                            }
                            try raw_spans.append(gpa, .{
                                .vi = vi,
                                .span = .{
                                    .rpo_idx = @intCast(rpo_idx),
                                    .bid = bid,
                                    .start = seg_s,
                                    .end = seg_e,
                                    .use_weight = sw[j],
                                    .forb = seg_forb,
                                    .avoid = seg_avoid,
                                    .is_def_block = (d_idx == j),
                                    .is_block_first = (j == j_first),
                                    .is_block_last = (j == j_last),
                                    .is_call_bridge = false,
                                    .loc = .none,
                                },
                            });
                            span_counts[vi] += 1;

                            if (j < j_last) {
                                const cs = call_splits[j];
                                try raw_spans.append(gpa, .{
                                    .vi = vi,
                                    .span = .{
                                        .rpo_idx = @intCast(rpo_idx),
                                        .bid = bid,
                                        .start = cs.pos + 1,
                                        .end = cs.pos + 1,
                                        .use_weight = 0,
                                        .forb = clobberMaskFor(rc, v_bs, cs.mask_gp, cs.mask_fp, cs.mask_fp_wide),
                                        .avoid = if (rc == .gp) cs.avoid_gp else cs.avoid_fp,
                                        .is_def_block = false,
                                        .is_block_first = false,
                                        .is_block_last = false,
                                        .is_call_bridge = true,
                                        .loc = .none,
                                    },
                                });
                                span_counts[vi] += 1;
                            }
                        }
                    }
                }
            }

            if (!did_sub_split) {
                const v_bs = vfunc.vregs.items[vi].byte_size;
                var forb: u64 = 0;
                var avoid: u64 = 0;
                for (blk_clobbers) |cp| {
                    if (cp.pos > s and cp.pos < e) {
                        forb |= clobberMaskFor(rc, v_bs, cp.mask_gp, cp.mask_fp, cp.mask_fp_wide);
                        avoid |= if (rc == .gp) cp.avoid_gp else cp.avoid_fp;
                    }
                }
                try raw_spans.append(gpa, .{
                    .vi = vi,
                    .span = .{
                        .rpo_idx = @intCast(rpo_idx),
                        .bid = bid,
                        .start = s,
                        .end = e,
                        .use_weight = blk_wsum[vi],
                        .forb = forb,
                        .avoid = avoid,
                        .is_def_block = blk_is_def[vi],
                        .is_block_first = true,
                        .is_block_last = true,
                        .is_call_bridge = false,
                        .loc = .none,
                    },
                });
                span_counts[vi] += 1;
            }
        }
    }

    // Propagate fixed-register hints & avoid masks backward through 2-address tied uses.
    for (0..2) |_| {
        for (0..num_vregs) |vi| {
            const tu = tied_uses[vi];
            if (tu == .none) continue;
            if (hints[vi] != .none and hints[tu.index()] == .none) {
                hints[tu.index()] = hints[vi];
            }
            if (use_hints[vi] != .none and use_hints[tu.index()] == .none) {
                use_hints[tu.index()] = use_hints[vi];
            }
            extra_avoid[tu.index()] |= extra_avoid[vi];
        }
    }

    // Only allow rematerialization for true single-def vregs.
    for (0..num_vregs) |vi| {
        if (remat_insts[vi] != .none and def_counts[vi] != 1) {
            remat_insts[vi] = .none;
        }
    }

    // Bucket-sort `raw_spans` into `split_state.all_spans` grouped by VReg.
    // Because `raw_spans` was collected in increasing `(rpo_idx, start)` order, each VReg's
    // slice is automatically sorted and pairwise disjoint by `[start, end]`!
    const all_spans = try gpa.alloc(BlockSpan, raw_spans.items.len);
    split_state.all_spans = all_spans;
    var span_off: u32 = 0;
    for (0..num_vregs) |vi| {
        split_state.vreg_span_ranges[vi] = .{ .start = span_off, .len = span_counts[vi] };
        span_off += span_counts[vi];
    }
    @memset(span_counts, 0);
    for (raw_spans.items) |rs| {
        const dst_idx = split_state.vreg_span_ranges[rs.vi].start + span_counts[rs.vi];
        all_spans[dst_idx] = rs.span;
        span_counts[rs.vi] += 1;
    }

    // Build pre-allocation phi/copy/tied affinity bundles via union-find over non-overlapping
    // VRegs, so multi-step loop backedge + tied chains share strong register preferences.
    const aff_root = try gpa.alloc(u32, num_vregs);
    defer gpa.free(aff_root);
    const aff_hint = try gpa.alloc(PhysReg, num_vregs);
    defer gpa.free(aff_hint);
    const group_has_backedge = try gpa.alloc(bool, num_vregs);
    defer gpa.free(group_has_backedge);
    try buildAffinityGroups(
        gpa,
        vfunc,
        split_state,
        hints,
        affinity_edges.items,
        aff_root,
        aff_hint,
        group_has_backedge,
    );

    // Allocate independently per register class.
    inline for (.{ RegClass.gp, RegClass.fp }) |rc| {
        try allocateClass(
            gpa,
            vfunc,
            rc,
            rpo_blocks,
            inst_pos,
            words,
            live_in,
            pred_ranges,
            all_preds,
            hints,
            use_hints,
            extra_avoid,
            tied_uses,
            coalesce_partners,
            aff_root,
            aff_hint,
            group_has_backedge,
            remat_insts,
            split_state,
        );
    }

    // Phase 1.5: Assign reusable spill slots to all spilled spans (identical slot for
    // every spilled span of the same VReg, coalescing disjoint members of the same
    // affinity group onto a shared slot so loop-backedge copies become 0-inst no-ops!).
    try assignSpillSlots(
        gpa,
        vfunc,
        block_start,
        block_end,
        pred_ranges,
        all_preds,
        aff_root,
        split_state,
        spill_slots,
    );

    // Finalize `vreg_homes`, `is_split`, and `any_split`.
    var any_split = false;
    for (0..num_vregs) |vi| {
        const r = split_state.vreg_span_ranges[vi];
        if (r.len == 0) {
            split_state.vreg_homes[vi] = .none;
            split_state.is_split[vi] = false;
            continue;
        }
        const spans = all_spans[r.start .. r.start + r.len];
        const first_loc = spans[0].loc;
        var def_loc = first_loc;
        var mixed = false;
        for (spans) |sp| {
            if (sp.is_def_block) def_loc = sp.loc;
            if (!sp.loc.eql(first_loc)) mixed = true;
        }
        split_state.vreg_homes[vi] = def_loc;
        split_state.is_split[vi] = mixed;
        if (mixed) any_split = true;
    }
    split_state.any_split = any_split;
}

const AffinityEdge = struct {
    u: u32,
    v: u32,
    weight: u64,
    is_backedge: bool = false,
};

/// Groups non-interfering VRegs connected by hot block-param backedges, tied 2-address
/// operands, and explicit moves into union-find affinity bundles (capped at 32 members).
/// Every member shares `aff_hint[root]` (fixed ABI preference), `group_has_backedge[root]`
/// (whether any affinity edge in the group is a loop backedge), and dynamically shares the
/// first physical register assigned to any member of the bundle during `allocateClass`.
fn buildAffinityGroups(
    gpa: Allocator,
    vfunc: *const VFunc,
    split_state: *const SplitState,
    hints: []const PhysReg,
    edges_in: []AffinityEdge,
    aff_root_out: []u32,
    aff_hint_out: []PhysReg,
    group_has_backedge_out: []bool,
) Allocator.Error!void {
    const num_vregs = vfunc.vregs.items.len;
    for (0..num_vregs) |vi| {
        aff_root_out[vi] = @intCast(vi);
        aff_hint_out[vi] = hints[vi];
        group_has_backedge_out[vi] = false;
    }
    if (edges_in.len == 0) return;

    const uf_size = try gpa.alloc(u16, num_vregs);
    defer gpa.free(uf_size);
    @memset(uf_size, 1);

    const uf_forb = try gpa.alloc(u64, num_vregs);
    defer gpa.free(uf_forb);
    for (0..num_vregs) |vi| {
        const r = split_state.vreg_span_ranges[vi];
        var f: u64 = 0;
        for (split_state.all_spans[r.start .. r.start + r.len]) |sp| f |= sp.forb;
        uf_forb[vi] = f;
    }

    // Track exact sorted, coalesced live segments per active union-find root so merging
    // two affinity groups enforces true group-level pairwise disjointness (Chaitin/Briggs
    // invariant). Checking only `(e.u, e.v)` pairwise allowed a shared seed value (e.g.
    // `initval` passed to 3 loop accumulators `a_phi, b_phi, c_phi`) to merge all 3
    // overlapping accumulators into a single colliding group whose `group_reg` thrashed!
    const uf_segs = try gpa.alloc(std.ArrayListUnmanaged(LiveSeg), num_vregs);
    defer {
        for (uf_segs) |*s| s.deinit(gpa);
        gpa.free(uf_segs);
    }
    @memset(uf_segs, .empty);
    const uf_segs_init = try gpa.alloc(bool, num_vregs);
    defer gpa.free(uf_segs_init);
    @memset(uf_segs_init, false);
    var merge_scratch: std.ArrayListUnmanaged(LiveSeg) = .empty;
    defer merge_scratch.deinit(gpa);

    const ensureRootSegs = struct {
        fn init(
            alloc: Allocator,
            ss: *const SplitState,
            segs_tbl: []std.ArrayListUnmanaged(LiveSeg),
            inited: []bool,
            root: u32,
        ) Allocator.Error!void {
            if (inited[root]) return;
            inited[root] = true;
            const r = ss.vreg_span_ranges[root];
            if (r.len == 0) return;
            try segs_tbl[root].ensureTotalCapacity(alloc, r.len);
            for (ss.all_spans[r.start .. r.start + r.len]) |sp| {
                appendCoalescedSegAssumeCapacity(&segs_tbl[root], sp.start, sp.end);
            }
        }
    }.init;

    // Process hottest affinity edges first (loop backedges -> inner-loop tied chains -> outer copies).
    std.mem.sort(AffinityEdge, edges_in, {}, struct {
        fn lessThan(_: void, a: AffinityEdge, b: AffinityEdge) bool {
            if (a.weight != b.weight) return a.weight > b.weight;
            if (a.u != b.u) return a.u < b.u;
            return a.v < b.v;
        }
    }.lessThan);

    const max_group_size: u16 = 32;
    for (edges_in) |e| {
        if (e.u == e.v) continue;
        const ru = ufFind(aff_root_out, e.u);
        const rv = ufFind(aff_root_out, e.v);
        if (ru == rv) {
            if (e.is_backedge) group_has_backedge_out[ru] = true;
            continue;
        }
        if (uf_size[ru] + uf_size[rv] > max_group_size) continue;
        const r_u = split_state.vreg_span_ranges[e.u];
        const r_v = split_state.vreg_span_ranges[e.v];
        if (r_u.len == 0 or r_v.len == 0) continue;

        const rc = vfunc.vregs.items[e.u].class;
        const comb_forb = uf_forb[ru] | uf_forb[rv];
        if ((vfunc.target.allocatableMask(rc) & ~comb_forb) == 0) continue;

        try ensureRootSegs(gpa, split_state, uf_segs, uf_segs_init, ru);
        try ensureRootSegs(gpa, split_state, uf_segs, uf_segs_init, rv);

        // Enforce full group-level non-overlap so every member in a group can share one register.
        if (segmentsOverlap(uf_segs[ru].items, uf_segs[rv].items)) continue;

        // Union by size so `ufFind` stays flat.
        const keep = if (uf_size[ru] >= uf_size[rv]) ru else rv;
        const drop = if (keep == ru) rv else ru;
        try insertSegsSorted(gpa, &uf_segs[keep], uf_segs[drop].items, &merge_scratch);
        uf_segs[drop].clearAndFree(gpa);
        aff_root_out[drop] = keep;
        uf_size[keep] += uf_size[drop];
        uf_forb[keep] = comb_forb;
        group_has_backedge_out[keep] = group_has_backedge_out[keep] or group_has_backedge_out[drop] or e.is_backedge;
        if (aff_hint_out[keep] == .none and aff_hint_out[drop] != .none) {
            aff_hint_out[keep] = aff_hint_out[drop];
        }
    }

    // Flatten every entry directly to its canonical root for O(1) lookup in `allocateClass`.
    for (0..num_vregs) |vi| {
        aff_root_out[vi] = ufFind(aff_root_out, @intCast(vi));
    }
}

fn ufFind(parent: []u32, x0: u32) u32 {
    var x = x0;
    while (parent[x] != x) {
        parent[x] = parent[parent[x]];
        x = parent[x];
    }
    return x;
}

const MaxBundleHeap = struct {
    items: std.ArrayListUnmanaged(Bundle) = .empty,

    fn deinit(self: *MaxBundleHeap, gpa: Allocator) void {
        for (self.items.items) |b| {
            gpa.free(b.span_indices);
            gpa.free(b.segs);
        }
        self.items.deinit(gpa);
    }

    fn pushAssumeCapacity(self: *MaxBundleHeap, b: Bundle) void {
        self.items.appendAssumeCapacity(b);
        var idx = self.items.items.len - 1;
        while (idx > 0) {
            const parent = (idx - 1) / 2;
            if (bundleHigherPrio(self.items.items[idx], self.items.items[parent])) {
                const tmp = self.items.items[parent];
                self.items.items[parent] = self.items.items[idx];
                self.items.items[idx] = tmp;
                idx = parent;
            } else break;
        }
    }

    fn pop(self: *MaxBundleHeap) ?Bundle {
        if (self.items.items.len == 0) return null;
        const top = self.items.items[0];
        const last = self.items.pop().?;
        if (self.items.items.len > 0) {
            self.items.items[0] = last;
            var idx: usize = 0;
            const n = self.items.items.len;
            while (true) {
                const left = idx * 2 + 1;
                const right = left + 1;
                var best = idx;
                if (left < n and bundleHigherPrio(self.items.items[left], self.items.items[best])) best = left;
                if (right < n and bundleHigherPrio(self.items.items[right], self.items.items[best])) best = right;
                if (best == idx) break;
                const tmp = self.items.items[best];
                self.items.items[best] = self.items.items[idx];
                self.items.items[idx] = tmp;
                idx = best;
            }
        }
        return top;
    }
};

fn bundleHigherPrio(a: Bundle, b: Bundle) bool {
    if (a.heap_prio != b.heap_prio) return a.heap_prio > b.heap_prio;
    if (a.heap_len != b.heap_len) return a.heap_len > b.heap_len;
    if (a.group_key != b.group_key) return a.group_key < b.group_key;
    if (a.total_len != b.total_len) return a.total_len > b.total_len;
    const as = if (a.segs.len > 0) a.segs[0].start else 0;
    const bs = if (b.segs.len > 0) b.segs[0].start else 0;
    if (as != bs) return as < bs;
    return a.vreg.index() < b.vreg.index();
}

inline fn bundleDensity(prio_weight: u64, total_len: u32) u64 {
    if (prio_weight == 0) return 0;
    const len: u64 = @max(@as(u64, total_len), 1);
    return (prio_weight *| 64) / len;
}

fn makeBundle(
    gpa: Allocator,
    vfunc: *const VFunc,
    vreg: VReg,
    span_indices: []u32,
    all_spans: []const BlockSpan,
    extra_avoid: u64,
    is_remat: bool,
    splits_done: u8,
    evictions: u8,
) Allocator.Error!Bundle {
    var segs_list: std.ArrayListUnmanaged(LiveSeg) = .empty;
    errdefer segs_list.deinit(gpa);
    try segs_list.ensureTotalCapacity(gpa, span_indices.len);

    var weight: u64 = 0;
    var forb: u64 = 0;
    var avoid: u64 = extra_avoid;
    var has_loop_use = false;
    for (span_indices) |si| {
        const sp = all_spans[si];
        weight +|= sp.use_weight;
        forb |= sp.forb;
        avoid |= sp.avoid;
        if (vfunc.blockConst(sp.bid).loop_depth > 0) has_loop_use = true;
        appendCoalescedSegAssumeCapacity(&segs_list, sp.start, sp.end);
    }

    var total_len: u32 = 0;
    for (segs_list.items) |sg| {
        total_len +|= sg.end - sg.start + 1;
    }

    const prio_weight: u64 = if (is_remat and weight > 0) @max(1, weight / 8) else weight;
    const segs = try segs_list.toOwnedSlice(gpa);

    return .{
        .vreg = vreg,
        .span_indices = span_indices,
        .segs = segs,
        .weight = weight,
        .prio_weight = prio_weight,
        .heap_prio = prio_weight,
        .heap_len = total_len,
        .group_key = std.math.maxInt(u32),
        .density = bundleDensity(prio_weight, total_len),
        .total_len = total_len,
        .forb = forb,
        .avoid = avoid,
        .splits_done = splits_done,
        .evictions = evictions,
        .has_loop_use = has_loop_use,
    };
}

fn appendCoalescedSegAssumeCapacity(list: *std.ArrayListUnmanaged(LiveSeg), start: u32, end: u32) void {
    if (list.items.len > 0) {
        const last = &list.items[list.items.len - 1];
        if (start <= last.end +| 1) {
            if (end > last.end) last.end = end;
            return;
        }
    }
    list.appendAssumeCapacity(.{ .start = start, .end = end });
}

fn segmentsOverlap(a: []const LiveSeg, b: []const LiveSeg) bool {
    if (a.len == 0 or b.len == 0) return false;
    if (a[a.len - 1].end < b[0].start or b[b.len - 1].end < a[0].start) return false;

    // Binary search `a` for the first segment with `end >= b[0].start`.
    var i: usize = 0;
    var hi: usize = a.len;
    while (i < hi) {
        const mid = i + (hi - i) / 2;
        if (a[mid].end < b[0].start) {
            i = mid + 1;
        } else {
            hi = mid;
        }
    }

    var j: usize = 0;
    while (i < a.len and j < b.len) {
        if (a[i].end < b[j].start) {
            i += 1;
        } else if (b[j].end < a[i].start) {
            j += 1;
        } else {
            return true;
        }
    }
    return false;
}

fn regOverlapsRange(occ: []const LiveSeg, start: u32, end: u32) bool {
    if (occ.len == 0) return false;
    if (occ[occ.len - 1].end < start or end < occ[0].start) return false;
    var lo: usize = 0;
    var hi: usize = occ.len;
    while (lo < hi) {
        const mid = lo + (hi - lo) / 2;
        if (occ[mid].end < start) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    return lo < occ.len and occ[lo].start <= end;
}

fn insertSegsSorted(
    gpa: Allocator,
    occ: *std.ArrayListUnmanaged(LiveSeg),
    add: []const LiveSeg,
    scratch: *std.ArrayListUnmanaged(LiveSeg),
) Allocator.Error!void {
    if (add.len == 0) return;
    // Fast path: all added segments lie strictly after existing segments.
    if (occ.items.len == 0 or add[0].start > occ.items[occ.items.len - 1].end +| 1) {
        try occ.appendSlice(gpa, add);
        return;
    }

    scratch.clearRetainingCapacity();
    try scratch.ensureTotalCapacity(gpa, occ.items.len + add.len);
    var i: usize = 0;
    var j: usize = 0;
    while (i < occ.items.len and j < add.len) {
        if (occ.items[i].start <= add[j].start) {
            appendCoalescedSegAssumeCapacity(scratch, occ.items[i].start, occ.items[i].end);
            i += 1;
        } else {
            appendCoalescedSegAssumeCapacity(scratch, add[j].start, add[j].end);
            j += 1;
        }
    }
    while (i < occ.items.len) : (i += 1) {
        appendCoalescedSegAssumeCapacity(scratch, occ.items[i].start, occ.items[i].end);
    }
    while (j < add.len) : (j += 1) {
        appendCoalescedSegAssumeCapacity(scratch, add[j].start, add[j].end);
    }
    occ.clearRetainingCapacity();
    try occ.appendSlice(gpa, scratch.items);
}

fn splitEdgeWeight(
    vfunc: *const VFunc,
    u: MBlockId,
    v: MBlockId,
    pred_ranges: []const ExtraRange,
    block_rpo_idx: []const u32,
) u64 {
    const ub = vfunc.blockConst(u);
    const vb = vfunc.blockConst(v);
    if (ub.is_cold or vb.is_cold or isColdNoReturnBlock(vfunc, u) or isColdNoReturnBlock(vfunc, v)) {
        return 1;
    }
    const base = loopWeight(@min(ub.loop_depth, vb.loop_depth));
    // Loop backedges execute every iteration — keep full weight (never split across backedges cheaply!).
    if (block_rpo_idx[v.index()] <= block_rpo_idx[u.index()]) {
        return base;
    }
    if (ub.succs.items.len > 1 or pred_ranges[v.index()].len > 1) {
        return @max(1, base / 2);
    }
    return base;
}

/// Reusable O(1)-reset stamp tables for `computeSplitEdgeCost` (handles both intra-block
/// sub-span transitions and inter-block CFG edges accurately).
const SplitCostScratch = struct {
    in_cur_span: []u32,
    in_a_span: []u32,
    blk_first_stamp: []u32,
    blk_first_span: []u32,
    blk_last_stamp: []u32,
    blk_last_span: []u32,
    cur_gen: u32 = 0,
    a_gen: u32 = 0,

    fn init(gpa: Allocator, num_spans: usize, num_blocks: usize) Allocator.Error!SplitCostScratch {
        const in_cur_span = try gpa.alloc(u32, num_spans);
        errdefer gpa.free(in_cur_span);
        @memset(in_cur_span, 0);
        const in_a_span = try gpa.alloc(u32, num_spans);
        errdefer gpa.free(in_a_span);
        @memset(in_a_span, 0);
        const blk_first_stamp = try gpa.alloc(u32, num_blocks);
        errdefer gpa.free(blk_first_stamp);
        @memset(blk_first_stamp, 0);
        const blk_first_span = try gpa.alloc(u32, num_blocks);
        errdefer gpa.free(blk_first_span);
        const blk_last_stamp = try gpa.alloc(u32, num_blocks);
        errdefer gpa.free(blk_last_stamp);
        @memset(blk_last_stamp, 0);
        const blk_last_span = try gpa.alloc(u32, num_blocks);
        errdefer gpa.free(blk_last_span);
        return .{
            .in_cur_span = in_cur_span,
            .in_a_span = in_a_span,
            .blk_first_stamp = blk_first_stamp,
            .blk_first_span = blk_first_span,
            .blk_last_stamp = blk_last_stamp,
            .blk_last_span = blk_last_span,
        };
    }

    fn deinit(self: *SplitCostScratch, gpa: Allocator) void {
        gpa.free(self.in_cur_span);
        gpa.free(self.in_a_span);
        gpa.free(self.blk_first_stamp);
        gpa.free(self.blk_first_span);
        gpa.free(self.blk_last_stamp);
        gpa.free(self.blk_last_span);
    }

    fn beginBundle(self: *SplitCostScratch, span_indices: []const u32, all_spans: []const BlockSpan) void {
        self.cur_gen +%= 1;
        if (self.cur_gen == 0) {
            @memset(self.in_cur_span, 0);
            @memset(self.blk_first_stamp, 0);
            @memset(self.blk_last_stamp, 0);
            self.cur_gen = 1;
        }
        const g = self.cur_gen;
        for (span_indices) |si| {
            self.in_cur_span[si] = g;
            const sp = all_spans[si];
            const bi = sp.bid.index();
            if (sp.is_block_first) {
                self.blk_first_stamp[bi] = g;
                self.blk_first_span[bi] = si;
            }
            if (sp.is_block_last) {
                self.blk_last_stamp[bi] = g;
                self.blk_last_span[bi] = si;
            }
        }
    }

    fn nextSetA(self: *SplitCostScratch) u32 {
        self.a_gen +%= 1;
        if (self.a_gen == 0) {
            @memset(self.in_a_span, 0);
            self.a_gen = 1;
        }
        return self.a_gen;
    }
};

/// Computes the weighted transition cost of separating `set_a` from `cur \ set_a`,
/// summing BOTH intra-block adjacent sub-span cuts (e.g. pre-call <-> call-bridge <-> post-call)
/// and inter-block CFG live-through edge cuts.
fn computeSplitEdgeCost(
    vfunc: *const VFunc,
    vreg: VReg,
    set_a: []const u32,
    all_spans: []const BlockSpan,
    words: usize,
    live_in: []const u64,
    pred_ranges: []const ExtraRange,
    all_preds: []const MBlockId,
    block_rpo_idx: []const u32,
    sc: *SplitCostScratch,
) u64 {
    const vi = vreg.index();
    const cur_stamp = sc.cur_gen;
    const a_stamp = sc.nextSetA();
    for (set_a) |si| {
        sc.in_a_span[si] = a_stamp;
    }

    var cost: u64 = 0;
    for (set_a) |si| {
        const sp = all_spans[si];
        const u = sp.bid;
        const ui = u.index();

        // 1. Intra-block adjacent sub-spans `(si -> si + 1)` and `(si - 1 -> si)`.
        if (!sp.is_block_last) {
            const next_si = si + 1;
            if (sc.in_cur_span[next_si] == cur_stamp and sc.in_a_span[next_si] != a_stamp) {
                cost +|= blockWeight(vfunc, u);
            }
        }
        if (!sp.is_block_first) {
            const prev_si = si - 1;
            if (sc.in_cur_span[prev_si] == cur_stamp and sc.in_a_span[prev_si] != a_stamp) {
                cost +|= blockWeight(vfunc, u);
            }
        }

        if (words == 0) continue;

        // 2. Inter-block outgoing edges `u -> v` (only from the LAST sub-span of `u` to the FIRST of `v`).
        if (sp.is_block_last) {
            for (vfunc.blockConst(u).succs.items) |edge| {
                const v = edge.target;
                const tv = v.index();
                if (sc.blk_first_stamp[tv] == cur_stamp) {
                    const t_si = sc.blk_first_span[tv];
                    if (sc.in_a_span[t_si] != a_stamp) {
                        const succ_in = live_in[tv * words .. (tv + 1) * words];
                        if (testBit(succ_in, vi) and !isBlockParam(vfunc.blockConst(v), vreg)) {
                            cost +|= splitEdgeWeight(vfunc, u, v, pred_ranges, block_rpo_idx);
                        }
                    }
                }
            }
        }

        // 3. Inter-block incoming edges `p -> u` (only into the FIRST sub-span of `u` from the LAST of `p`).
        if (sp.is_block_first) {
            const u_in = live_in[ui * words .. (ui + 1) * words];
            if (testBit(u_in, vi) and !isBlockParam(vfunc.blockConst(u), vreg)) {
                const pr = pred_ranges[ui];
                for (all_preds[pr.start .. pr.start + pr.len]) |p| {
                    const pi = p.index();
                    if (sc.blk_last_stamp[pi] == cur_stamp) {
                        const p_si = sc.blk_last_span[pi];
                        if (sc.in_a_span[p_si] != a_stamp) {
                            cost +|= splitEdgeWeight(vfunc, p, u, pred_ranges, block_rpo_idx);
                        }
                    }
                }
            }
        }
    }
    return cost;
}

fn findPreferredRegForVReg(
    v: VReg,
    split_state: *const SplitState,
    first_rpo: u32,
) PhysReg {
    if (v == .none) return .none;
    const r = split_state.vreg_span_ranges[v.index()];
    if (r.len == 0) return .none;
    const spans = split_state.all_spans[r.start .. r.start + r.len];
    // Prefer the partner's location at the closest block to `first_rpo`, or any assigned reg.
    var fallback: PhysReg = .none;
    for (spans) |sp| {
        if (sp.loc == .reg) {
            if (sp.rpo_idx >= first_rpo) return sp.loc.reg;
            fallback = sp.loc.reg;
        }
    }
    return fallback;
}

const TermCap = struct {
    iid: VInstId = .none,
    pos: u32 = 0,
    max_lt: u8 = 255,
    lt_count: u8 = 0,
};

fn isUseOfInst(vfunc: *const VFunc, iid: VInstId, v: VReg) bool {
    for (vfunc.instOperands(iid)) |op| {
        if (op.kind == .use and op.vreg == v) return true;
    }
    return false;
}

fn spanBlockedByTermCap(
    vfunc: *const VFunc,
    term_caps: []const TermCap,
    sp: BlockSpan,
    v: VReg,
) bool {
    const tc = term_caps[sp.bid.index()];
    if (tc.iid == .none) return false;
    if (sp.end <= tc.pos) return false;
    if (isUseOfInst(vfunc, tc.iid, v)) return false;
    return tc.lt_count >= tc.max_lt;
}

fn recordSpansOnTermCaps(
    vfunc: *const VFunc,
    term_caps: []TermCap,
    all_spans: []const BlockSpan,
    span_indices: []const u32,
    v: VReg,
) void {
    for (span_indices) |si| {
        const sp = all_spans[si];
        const tc = &term_caps[sp.bid.index()];
        if (tc.iid == .none) continue;
        if (sp.end <= tc.pos) continue;
        if (isUseOfInst(vfunc, tc.iid, v)) continue;
        tc.lt_count +|= 1;
    }
}

fn unrecordSpansOnTermCaps(
    vfunc: *const VFunc,
    term_caps: []TermCap,
    all_spans: []const BlockSpan,
    span_indices: []const u32,
    v: VReg,
) void {
    for (span_indices) |si| {
        const sp = all_spans[si];
        const tc = &term_caps[sp.bid.index()];
        if (tc.iid == .none) continue;
        if (sp.end <= tc.pos) continue;
        if (isUseOfInst(vfunc, tc.iid, v)) continue;
        assert(tc.lt_count > 0);
        tc.lt_count -= 1;
    }
}

/// Tracks a single live register assignment for bounded eviction/recoloring.
/// Ownership invariant: while `alive == true`, `span_indices` and `segs` are owned by this
/// record and `reg_occ[reg]` contains the exact union of all alive records in `reg_recs[reg]`.
/// Upon eviction, `alive` becomes `false` and ownership transfers back to a re-enqueued `Bundle`.
const AssignedRecord = struct {
    vreg: VReg,
    reg: PhysReg,
    weight: u64,
    prio_weight: u64,
    density: u64,
    total_len: u32,
    forb: u64,
    avoid: u64,
    span_indices: []u32,
    segs: []LiveSeg,
    splits_done: u8,
    evictions: u8,
    has_loop_use: bool,
    alive: bool,
};

fn allocateClass(
    gpa: Allocator,
    vfunc: *const VFunc,
    rc: RegClass,
    rpo_blocks: []const MBlockId,
    inst_pos: []const u32,
    words: usize,
    live_in: []const u64,
    pred_ranges: []const ExtraRange,
    all_preds: []const MBlockId,
    hints: []const PhysReg,
    use_hints: []const PhysReg,
    extra_avoid: []const u64,
    tied_uses: []const VReg,
    coalesce_partners: []const VReg,
    aff_root: []const u32,
    aff_hint: []const PhysReg,
    group_has_backedge: []const bool,
    remat_insts: []const VInstId,
    split_state: *SplitState,
) Allocator.Error!void {
    const num_blocks = vfunc.blocks.items.len;
    const num_vregs = vfunc.vregs.items.len;
    const all_spans = split_state.all_spans;

    const allocatable = vfunc.target.allocatableMask(rc);
    const allocatable_count: u8 = @intCast(@popCount(allocatable));

    // Identify caller-saved GP registers that carry incoming entry arguments whose live
    // ranges actually cross a call/clobber point. Preferring other caller-saved GP regs for
    // non-loop temporaries avoids clobbering those entry-arg regs on the fast path — unlocking
    // push-free/copy-free cold-call and cold-rejoining shrink-wrapping (e.g. PG
    // `ResourceOwnerRemember`, `AllocSetFree`) without adding REX prefixes in call-free or
    // non-crossing functions.
    var entry_arg_gp_mask: u64 = 0;
    if (rc == .gp and rpo_blocks.len >= 2) {
        const eblk = vfunc.blockConst(rpo_blocks[0]);
        if (eblk.insts.items.len > 0) {
            const first_iid = eblk.insts.items[0];
            const first_inst = vfunc.insts.items[first_iid.index()];
            if (!first_inst.flags.is_call and !first_inst.flags.is_terminator and first_inst.clobbers_gp == 0) {
                const ops = vfunc.instOperands(first_iid);
                var all_fixed_defs = ops.len > 0;
                var mask: u64 = 0;
                for (ops) |op| {
                    if (op.kind != .def or op.constraint != .fixed) {
                        all_fixed_defs = false;
                        break;
                    }
                    if (vfunc.vregInfo(op.vreg).class != .gp) continue;
                    const pm = op.constraint.fixed.mask();
                    if ((pm & vfunc.target.gp_caller_saved) == 0) continue;
                    // Filter to entry-arg VRegs that actually cross a call/clobber point.
                    const vr = split_state.vreg_span_ranges[op.vreg.index()];
                    var crosses_clobber = false;
                    for (all_spans[vr.start .. vr.start + vr.len]) |sp| {
                        if (sp.is_call_bridge or (sp.forb & pm) != 0) {
                            crosses_clobber = true;
                            break;
                        }
                    }
                    if (crosses_clobber) mask |= pm;
                }
                if (all_fixed_defs) entry_arg_gp_mask = mask;
            }
        }
    }

    // Precompute live-through register caps for multi-use terminators (`k >= 2` distinct
    // uses in class `rc`). Since terminators cannot emit after_inst restores, at most
    // `allocatable_count - (k - 1)` non-use live-through VRegs may hold registers across
    // the terminator so legalization always has >= `k - 1` free regs + 1 scratch reg.
    const term_caps = try gpa.alloc(TermCap, num_blocks);
    defer gpa.free(term_caps);
    @memset(term_caps, .{});
    for (rpo_blocks) |bid| {
        const blk = vfunc.blockConst(bid);
        if (blk.insts.items.len == 0) continue;
        const last_iid = blk.insts.items[blk.insts.items.len - 1];
        const last_inst = vfunc.insts.items[last_iid.index()];
        if (!last_inst.flags.is_terminator) continue;
        const ops = vfunc.instOperands(last_iid);
        var distinct_uses: u8 = 0;
        for (ops, 0..) |op, oi| {
            if (op.kind != .use or vfunc.vregInfo(op.vreg).class != rc) continue;
            var dup = false;
            for (ops[0..oi]) |prev| {
                if (prev.kind == .use and prev.vreg == op.vreg) {
                    dup = true;
                    break;
                }
            }
            if (!dup) distinct_uses +|= 1;
        }
        if (distinct_uses >= 2) {
            const need: u8 = distinct_uses - 1;
            term_caps[bid.index()] = .{
                .iid = last_iid,
                .pos = inst_pos[last_iid.index()],
                .max_lt = if (allocatable_count > need) allocatable_count - need else 0,
                .lt_count = 0,
            };
        }
    }

    var heap: MaxBundleHeap = .{};
    defer heap.deinit(gpa);

    // Per-affinity-group remaining in-loop heap bundle count and bounding live interval
    // `[group_min_pos, group_max_pos]`. Used in Step 1b so an unrelated inner-loop
    // bundle avoids stealing a register already claimed by an overlapping affinity group
    // that still has unallocated in-loop peers (never dirtying a callee-saved register for
    // a cold depth-0 seed/exit copy like `initval`).
    const group_loop_remaining = try gpa.alloc(u32, num_vregs);
    defer gpa.free(group_loop_remaining);
    @memset(group_loop_remaining, 0);
    const group_size = try gpa.alloc(u32, num_vregs);
    defer gpa.free(group_size);
    @memset(group_size, 0);
    const group_min_pos = try gpa.alloc(u32, num_vregs);
    defer gpa.free(group_min_pos);
    @memset(group_min_pos, std.math.maxInt(u32));
    const group_max_pos = try gpa.alloc(u32, num_vregs);
    defer gpa.free(group_max_pos);
    @memset(group_max_pos, 0);
    const group_first_bid = try gpa.alloc(MBlockId, num_vregs);
    defer gpa.free(group_first_bid);
    @memset(group_first_bid, .none);
    const group_multi_block = try gpa.alloc(bool, num_vregs);
    defer gpa.free(group_multi_block);
    @memset(group_multi_block, false);
    const group_max_prio = try gpa.alloc(u64, num_vregs);
    defer gpa.free(group_max_prio);
    @memset(group_max_prio, 0);
    const group_total_len = try gpa.alloc(u32, num_vregs);
    defer gpa.free(group_total_len);
    @memset(group_total_len, 0);

    // Stage initial bundles first so backedge affinity groups can compute their unified
    // `(group_max_prio, group_total_len)` heap ordering before pushing into `heap`.
    // Why: In high-pressure loops (e.g. ChaCha20/BLAKE3 16-word state), individual `s_in`
    // and `s_out` segments have skewed lengths and exit-use weights; unifying heap priority
    // and clustering by `group_key = root` pops every member of a loop-carried chain
    // consecutively so the whole chain either claims ONE register or spills cleanly together.
    var init_bundles: std.ArrayListUnmanaged(Bundle) = .empty;
    defer {
        for (init_bundles.items) |b| {
            gpa.free(b.span_indices);
            gpa.free(b.segs);
        }
        init_bundles.deinit(gpa);
    }

    var num_vregs_in_class: u32 = 0;
    for (vfunc.vregs.items, 0..) |info, vi| {
        if (info.class != rc) continue;
        const r = split_state.vreg_span_ranges[vi];
        if (r.len == 0) continue;
        num_vregs_in_class += 1;

        try init_bundles.ensureUnusedCapacity(gpa, 1);
        const span_indices = try gpa.alloc(u32, r.len);
        errdefer gpa.free(span_indices);
        for (0..r.len) |k| span_indices[k] = r.start + @as(u32, @intCast(k));

        const b = try makeBundle(
            gpa,
            vfunc,
            VReg.fromIndex(@intCast(vi)),
            span_indices,
            all_spans,
            extra_avoid[vi],
            remat_insts[vi] != .none,
            0,
            0,
        );
        const g_root = aff_root[vi];
        group_size[g_root] += 1;
        if (b.has_loop_use) group_loop_remaining[g_root] += 1;
        if (b.segs.len > 0) {
            group_min_pos[g_root] = @min(group_min_pos[g_root], b.segs[0].start);
            group_max_pos[g_root] = @max(group_max_pos[g_root], b.segs[b.segs.len - 1].end);
        }
        if (b.prio_weight > group_max_prio[g_root]) group_max_prio[g_root] = b.prio_weight;
        group_total_len[g_root] +|= b.total_len;
        if (!group_multi_block[g_root]) {
            for (span_indices) |si| {
                const sbid = all_spans[si].bid;
                if (group_first_bid[g_root] == .none) {
                    group_first_bid[g_root] = sbid;
                } else if (group_first_bid[g_root] != sbid) {
                    group_multi_block[g_root] = true;
                    break;
                }
            }
        }
        init_bundles.appendAssumeCapacity(b);
    }

    try heap.items.ensureUnusedCapacity(gpa, init_bundles.items.len);
    for (init_bundles.items) |*b| {
        const g_root = aff_root[b.vreg.index()];
        // Cluster both loop-backedge groups AND multi-member in-loop 2-address tied chains
        // (`sub -> xor -> add`) consecutively on the heap so every pairwise-disjoint member
        // claims the same physical register before unrelated temporaries can split the chain.
        const cluster_be = group_has_backedge[g_root] and b.has_loop_use;
        const cluster_in_loop_chain = group_size[g_root] >= 2 and b.has_loop_use and b.prio_weight *| 2 >= group_max_prio[g_root];
        if ((cluster_be or cluster_in_loop_chain) and remat_insts[b.vreg.index()] == .none) {
            b.heap_prio = group_max_prio[g_root];
            b.heap_len = group_total_len[g_root];
            b.group_key = g_root;
        }
        heap.pushAssumeCapacity(b.*);
    }
    // Ownership of all staged bundles transferred into `heap`.
    init_bundles.clearRetainingCapacity();

    // Dynamic preferred register per affinity group (updated as members are allocated),
    // plus the most recent affinity group root owning each physical register.
    const group_reg = try gpa.alloc(PhysReg, num_vregs);
    defer gpa.free(group_reg);
    @memset(group_reg, .none);
    const NONE_GROUP: u32 = std.math.maxInt(u32);
    var reg_group_owner: [64]u32 = @splat(NONE_GROUP);

    const caller_saved = vfunc.target.callerSavedMask(rc);
    const callee_saved = vfunc.target.calleeSavedMask(rc);

    var reg_occ: [64]std.ArrayListUnmanaged(LiveSeg) = @splat(.empty);
    defer for (&reg_occ) |*l| l.deinit(gpa);

    // Per-register sorted live segments of VRegs that have a direct `.use` fixed constraint
    // on that register. Used during allocation to avoid stealing an overlapping call/tail-call
    // operand's target register (preventing domino shuffles like `rdi -> rax -> rsi`).
    // Tracks `prefix_max_end` for O(log N) overlap pruning and `span_idx` to skip spans
    // that have already been assigned or spilled.
    const HintSeg = struct {
        start: u32,
        end: u32,
        prefix_max_end: u32 = 0,
        vreg: u32,
        span_idx: u32,
    };
    var use_hint_occ: [64]std.ArrayListUnmanaged(HintSeg) = @splat(.empty);
    defer for (&use_hint_occ) |*l| l.deinit(gpa);
    for (0..num_vregs) |vi| {
        if (vfunc.vregs.items[vi].class != rc) continue;
        const ur = use_hints[vi];
        if (ur == .none or (allocatable & ur.mask()) == 0) continue;
        const sp_range = split_state.vreg_span_ranges[vi];
        if (sp_range.len == 0) continue;
        const list = &use_hint_occ[ur.index()];
        for (all_spans[sp_range.start .. sp_range.start + sp_range.len], 0..) |sp, offset| {
            // Skip spans whose `forb` already forbids `ur` so unallocatable hints never
            // steer unrelated neighbors away from a usable register.
            if ((sp.forb & ur.mask()) != 0) continue;
            try list.append(gpa, .{
                .start = sp.start,
                .end = sp.end,
                .vreg = @intCast(vi),
                .span_idx = sp_range.start + @as(u32, @intCast(offset)),
            });
        }
    }
    for (&use_hint_occ) |*list| {
        if (list.items.len == 0) continue;
        if (list.items.len > 1) {
            std.mem.sort(HintSeg, list.items, {}, struct {
                fn lessThan(_: void, a: HintSeg, b: HintSeg) bool {
                    return a.start < b.start;
                }
            }.lessThan);
        }
        var run_max: u32 = 0;
        for (list.items) |*hs| {
            if (hs.end > run_max) run_max = hs.end;
            hs.prefix_max_end = run_max;
        }
    }

    var assigned: std.ArrayListUnmanaged(AssignedRecord) = .empty;
    defer {
        for (assigned.items) |rec| {
            if (rec.span_indices.len > 0) gpa.free(rec.span_indices);
            if (rec.segs.len > 0) gpa.free(rec.segs);
        }
        assigned.deinit(gpa);
    }

    var reg_recs: [64]std.ArrayListUnmanaged(u32) = @splat(.empty);
    defer for (&reg_recs) |*l| l.deinit(gpa);

    var seg_scratch: std.ArrayListUnmanaged(LiveSeg) = .empty;
    defer seg_scratch.deinit(gpa);

    var fit_buf: std.ArrayListUnmanaged(u32) = .empty;
    defer fit_buf.deinit(gpa);
    var rest_buf: std.ArrayListUnmanaged(u32) = .empty;
    defer rest_buf.deinit(gpa);
    var best_fit_buf: std.ArrayListUnmanaged(u32) = .empty;
    defer best_fit_buf.deinit(gpa);
    var best_rest_buf: std.ArrayListUnmanaged(u32) = .empty;
    defer best_rest_buf.deinit(gpa);
    var evict_cands: std.ArrayListUnmanaged(u32) = .empty;
    defer evict_cands.deinit(gpa);
    var best_evict_cands: std.ArrayListUnmanaged(u32) = .empty;
    defer best_evict_cands.deinit(gpa);
    var overlap_spans: std.ArrayListUnmanaged(u32) = .empty;
    defer overlap_spans.deinit(gpa);

    var split_scratch = try SplitCostScratch.init(gpa, all_spans.len, num_blocks);
    defer split_scratch.deinit(gpa);

    const max_splits_per_vreg: u8 = 4;
    const max_per_vreg_evictions: u8 = 2;
    const max_evictions: u32 = @max(64, num_vregs_in_class *| 2);
    var total_evictions: u32 = 0;

    // Unified helper so Step 1, Bounded Eviction, and Strategy 2 all maintain the exact
    // invariant: `reg_occ[r]` == union of `assigned[id].segs` for alive `id` in `reg_recs[r]`.
    const assignToReg = struct {
        fn commit(
            alloc: Allocator,
            vf: *const VFunc,
            reg: PhysReg,
            vreg: VReg,
            span_indices: []u32,
            segs: []LiveSeg,
            weight: u64,
            prio_weight: u64,
            density: u64,
            total_len: u32,
            forb: u64,
            avoid: u64,
            splits_done: u8,
            evictions: u8,
            has_loop_use: bool,
            spans: []BlockSpan,
            t_caps: []TermCap,
            r_occ: *[64]std.ArrayListUnmanaged(LiveSeg),
            r_recs: *[64]std.ArrayListUnmanaged(u32),
            recs: *std.ArrayListUnmanaged(AssignedRecord),
            scratch: *std.ArrayListUnmanaged(LiveSeg),
            a_root: []const u32,
            g_reg: []PhysReg,
            r_owner: *[64]u32,
        ) Allocator.Error!void {
            const ri = reg.index();
            const rec_id: u32 = @intCast(recs.items.len);
            try recs.ensureUnusedCapacity(alloc, 1);
            try r_recs[ri].ensureUnusedCapacity(alloc, 1);
            try insertSegsSorted(alloc, &r_occ[ri], segs, scratch);
            for (span_indices) |si| {
                spans[si].loc = .{ .reg = reg };
            }
            recordSpansOnTermCaps(vf, t_caps, spans, span_indices, vreg);
            recs.appendAssumeCapacity(.{
                .vreg = vreg,
                .reg = reg,
                .weight = weight,
                .prio_weight = prio_weight,
                .density = density,
                .total_len = total_len,
                .forb = forb,
                .avoid = avoid,
                .span_indices = span_indices,
                .segs = segs,
                .splits_done = splits_done,
                .evictions = evictions,
                .has_loop_use = has_loop_use,
                .alive = true,
            });
            r_recs[ri].appendAssumeCapacity(rec_id);
            const gr = a_root[vreg.index()];
            // Preserve the primary register claimed by the first (highest-priority / longest)
            // member of the affinity group so a local register conflict in one sibling inner
            // loop cannot overwrite `g_reg[gr]` and poison unrelated sibling members.
            if (g_reg[gr] == .none) {
                g_reg[gr] = reg;
                r_owner[ri] = gr;
            } else if (g_reg[gr] == reg) {
                r_owner[ri] = gr;
            }
        }
    }.commit;

    while (heap.pop()) |cur| {
        var owns_cur = true;
        defer if (owns_cur) {
            gpa.free(cur.span_indices);
            gpa.free(cur.segs);
        };

        const vi = cur.vreg.index();
        const root = aff_root[vi];
        if (cur.has_loop_use) {
            assert(group_loop_remaining[root] > 0);
            group_loop_remaining[root] -= 1;
        }
        const allowed = allocatable & ~cur.forb;
        const first_rpo = all_spans[cur.span_indices[0]].rpo_idx;

        // 1. Try assigning a single physical register for the entire bundle (if no span
        //    would exceed a multi-use terminator's live-through register cap).
        var blocked_by_term = false;
        for (cur.span_indices) |si| {
            if (spanBlockedByTermCap(vfunc, term_caps, all_spans[si], cur.vreg)) {
                blocked_by_term = true;
                break;
            }
        }

        // Build bitmask of registers claimed as `.use` fixed hints by any OTHER unassigned
        // overlapping live range (e.g. a forwarded parameter avoids `%rdi` when a sibling value
        // must be passed in `%rdi` at the overlapping call/tail-call).
        var avoid_neighbor_use_hints: u64 = 0;
        if (allowed != 0 and cur.segs.len > 0) {
            const cur_first_start = cur.segs[0].start;
            const cur_last_end = cur.segs[cur.segs.len - 1].end;
            var am = allowed;
            while (am != 0) {
                const r_idx: u6 = @intCast(@ctz(am));
                am &= am - 1;
                const hlist = use_hint_occ[r_idx].items;
                if (hlist.len == 0) continue;
                if (hlist[hlist.len - 1].prefix_max_end < cur_first_start or cur_last_end < hlist[0].start) continue;
                var lo: usize = 0;
                var hi: usize = hlist.len;
                while (lo < hi) {
                    const mid = lo + (hi - lo) / 2;
                    if (hlist[mid].prefix_max_end < cur_first_start) {
                        lo = mid + 1;
                    } else {
                        hi = mid;
                    }
                }
                var si: usize = 0;
                var hi_idx: usize = lo;
                while (si < cur.segs.len and hi_idx < hlist.len) {
                    const cs = cur.segs[si];
                    const hs = hlist[hi_idx];
                    if (hs.start > cur_last_end) break;
                    if (hs.vreg == vi or all_spans[hs.span_idx].loc != .none or hs.end < cs.start) {
                        hi_idx += 1;
                    } else if (cs.end < hs.start) {
                        si += 1;
                    } else {
                        avoid_neighbor_use_hints |= (@as(u64, 1) << r_idx);
                        break;
                    }
                }
            }
        }

        const def_h = hints[vi];
        const use_h = use_hints[vi];
        // Prefer secondary `use_h` ahead of `def_h` when `def_h` is contended by an overlapping
        // neighbor's fixed `.use` constraint (e.g. `palloc(size)`: `size` has def `%rdi`, use
        // `%rsi`, while `ctx` overlaps and needs `%rdi` -> pick `%rsi` directly!).
        const swap_def_use = use_h != .none and def_h != .none and use_h != def_h and
            (avoid_neighbor_use_hints & def_h.mask()) != 0 and
            (avoid_neighbor_use_hints & use_h.mask()) == 0;
        const primary_fixed_h = if (swap_def_use) use_h else def_h;
        const secondary_fixed_h = if (swap_def_use) def_h else (if (use_h != def_h) use_h else .none);

        const hint_regs = [_]PhysReg{
            findPreferredRegForVReg(tied_uses[vi], split_state, first_rpo),
            findPreferredRegForVReg(coalesce_partners[vi], split_state, first_rpo),
            group_reg[root],
            findPreferredRegForVReg(cur.vreg, split_state, first_rpo),
            primary_fixed_h,
            secondary_fixed_h,
            aff_hint[root],
        };

        var chosen: PhysReg = .none;
        if (allowed != 0 and !blocked_by_term) {
            const pref_mask = if ((allowed & ~cur.avoid) != 0) allowed & ~cur.avoid else allowed;
            // For low-weight rematerializable values (e.g. constants `0, 1, 5` with <= 2 uses
            // outside loops live across a call: `1 def + <=2 uses` at depth 0 => weight <= 12),
            // prefer `.remat` over dirtying a brand-new, previously unused callee-saved register
            // (avoiding prologue push/pop on every call). Already-used callee-saved registers
            // (`reg_occ.len > 0`) and loop-hot constants (depth >= 1 adds `loopWeight(1) = 128`
            // per use) remain eligible as usual.
            const avoid_fresh_callee_saved = remat_insts[vi] != .none and cur.weight <= loopWeight(0) * 3;

            // 1a. Try coalescing & affinity hints. Only the direct def hint (`hints[vi]`, at index 4
            //     when unswapped or index 5 when `swap_def_use` promotes `use_hints[vi]` ahead of it)
            //     may bypass `cur.avoid`; `use_hints[vi]` and transitive `aff_hint[root]` must respect
            //     `pref_mask`!
            for (hint_regs, 0..) |hr, hi| {
                if (hr == .none) continue;
                const is_direct_def = (hi == 4 and !swap_def_use) or (hi == 5 and swap_def_use);
                const check_mask = if (is_direct_def) allowed else pref_mask;
                if ((check_mask & hr.mask()) == 0) continue;
                if (avoid_fresh_callee_saved and (callee_saved & hr.mask()) != 0 and reg_occ[hr.index()].items.len == 0) {
                    continue;
                }
                if (!segmentsOverlap(reg_occ[hr.index()].items, cur.segs)) {
                    chosen = hr;
                    break;
                }
            }

            // 1b. Scan preferred registers (avoiding registers claimed by an overlapping
            //     pending affinity group so sibling inner loops don't steal an outer-loop
            //     accumulator's coalesced register), then fallback `allowed`.
            if (chosen == .none) {
                var pending_conflict: u64 = 0;
                if (cur.segs.len > 0) {
                    const cur_start = cur.segs[0].start;
                    const cur_end = cur.segs[cur.segs.len - 1].end;
                    // Only apply cross-group conflict avoidance for multi-block or loop-backedge
                    // affinity groups that still have pending in-loop peers, and only apply
                    // `blocks_own_group` when choosing the group's initial register (never
                    // penalizing a register already owned by `root` itself!).
                    const has_protected_peers = group_reg[root] == .none and group_loop_remaining[root] > 0 and (group_multi_block[root] or group_has_backedge[root]);
                    var pm = pref_mask;
                    while (pm != 0) {
                        const r_idx: u6 = @intCast(@ctz(pm));
                        pm &= pm - 1;
                        const g = reg_group_owner[r_idx];
                        const other_group_claims = g != NONE_GROUP and g != root and
                            (group_multi_block[g] or group_has_backedge[g]) and group_loop_remaining[g] > 0 and
                            group_reg[g].isValid() and group_reg[g].index() == r_idx and
                            group_min_pos[g] <= cur_end and cur_start <= group_max_pos[g];
                        const blocks_own_group = has_protected_peers and
                            group_min_pos[root] <= group_max_pos[root] and
                            regOverlapsRange(reg_occ[r_idx].items, group_min_pos[root], group_max_pos[root]);
                        if (other_group_claims or blocks_own_group) {
                            pending_conflict |= (@as(u64, 1) << r_idx);
                        }
                    }
                }
                const free_pref = pref_mask & ~pending_conflict;
                const conf_pref = pref_mask & pending_conflict;
                // Inside loops (`cur.has_loop_use`), prefer a non-conflicting callee-saved
                // register over stealing a pending affinity group's caller-saved register
                // (avoids per-iteration copies without increasing total register pressure).
                // Outside loops (`!cur.has_loop_use` — note `loopWeight(0) == 4`, so checking
                // `cur.weight > 1` previously misclassified every depth-0 VReg as in-loop!),
                // keep caller-saved strictly first so leaf functions never pay an extra
                // prologue push/pop.
                const non_entry_cs = caller_saved & ~entry_arg_gp_mask;
                const entry_cs = caller_saved & entry_arg_gp_mask;
                const clean_non_entry_cs = free_pref & non_entry_cs & ~avoid_neighbor_use_hints;
                const hinted_non_entry_cs = free_pref & non_entry_cs & avoid_neighbor_use_hints;
                const clean_entry_cs = free_pref & entry_cs & ~avoid_neighbor_use_hints;
                const hinted_entry_cs = free_pref & entry_cs & avoid_neighbor_use_hints;
                const search_order = if (cur.has_loop_use) [_]u64{
                    clean_non_entry_cs,
                    hinted_non_entry_cs,
                    clean_entry_cs,
                    hinted_entry_cs,
                    free_pref & callee_saved,
                    free_pref & ~(caller_saved | callee_saved),
                    conf_pref & non_entry_cs,
                    conf_pref & entry_cs,
                    conf_pref & callee_saved,
                    conf_pref & ~(caller_saved | callee_saved),
                    (allowed & ~pref_mask) & caller_saved,
                    (allowed & ~pref_mask) & callee_saved,
                    (allowed & ~pref_mask) & ~(caller_saved | callee_saved),
                } else [_]u64{
                    clean_non_entry_cs,
                    hinted_non_entry_cs,
                    clean_entry_cs,
                    hinted_entry_cs,
                    conf_pref & non_entry_cs,
                    conf_pref & entry_cs,
                    free_pref & callee_saved,
                    conf_pref & callee_saved,
                    pref_mask & ~(caller_saved | callee_saved),
                    (allowed & ~pref_mask) & caller_saved,
                    (allowed & ~pref_mask) & callee_saved,
                    (allowed & ~pref_mask) & ~(caller_saved | callee_saved),
                    0,
                };
                for (search_order) |mask| {
                    var m = mask;
                    while (m != 0) {
                        const r_idx: u6 = @intCast(@ctz(m));
                        m &= m - 1;
                        if (avoid_fresh_callee_saved and (callee_saved & (@as(u64, 1) << r_idx)) != 0 and reg_occ[r_idx].items.len == 0) {
                            continue;
                        }
                        if (!segmentsOverlap(reg_occ[r_idx].items, cur.segs)) {
                            chosen = PhysReg.fromIndex(r_idx);
                            break;
                        }
                    }
                    if (chosen != .none) break;
                }
            }
        }

        if (chosen != .none) {
            try assignToReg(
                gpa,
                vfunc,
                chosen,
                cur.vreg,
                cur.span_indices,
                cur.segs,
                cur.weight,
                cur.prio_weight,
                cur.density,
                cur.total_len,
                cur.forb,
                cur.avoid,
                cur.splits_done,
                cur.evictions,
                cur.has_loop_use,
                all_spans,
                term_caps,
                &reg_occ,
                &reg_recs,
                &assigned,
                &seg_scratch,
                aff_root,
                group_reg,
                &reg_group_owner,
            );
            owns_cur = false;
            continue;
        }

        // 1.5. Bounded eviction / recoloring:
        // If `cur` is a hot (non-remat) bundle blocked by lower-weight or lower-density
        // splittable ranges occupying a register `r`, evict those conflicting ranges so they
        // can recolor or split around `cur`, and grant `r` to `cur`.
        // Termination is strictly guaranteed by `total_evictions < max_evictions`, per-victim
        // `evictions < max_per_vreg_evictions`, and strict cost/density monotonicity.
        if (total_evictions < max_evictions and
            allowed != 0 and
            !blocked_by_term and
            cur.prio_weight > 0 and
            remat_insts[vi] == .none)
        {
            var best_evict_r: PhysReg = .none;
            var best_evict_score: i128 = 0;
            best_evict_cands.clearRetainingCapacity();

            var rm = allowed;
            while (rm != 0) {
                const r_idx: u6 = @intCast(@ctz(rm));
                rm &= rm - 1;
                const r = PhysReg.fromIndex(r_idx);

                evict_cands.clearRetainingCapacity();
                var total_cost: u64 = 0;
                var eligible = true;

                for (reg_recs[r_idx].items) |rec_id| {
                    const rec = &assigned.items[rec_id];
                    if (!rec.alive) continue;
                    if (!segmentsOverlap(rec.segs, cur.segs)) continue;

                    if (rec.evictions >= max_per_vreg_evictions) {
                        eligible = false;
                        break;
                    }

                    // Protect already-coalesced loop-backedge chains from split-brain eviction
                    // by same-loop peers: require `cur.prio_weight` to strictly exceed the
                    // victim's backedge group weight (nested inner loops with 10x weight still win!).
                    const rec_root = aff_root[rec.vreg.index()];
                    const rec_eff_prio: u64 = if (group_has_backedge[rec_root])
                        @max(rec.prio_weight, group_max_prio[rec_root])
                    else
                        rec.prio_weight;

                    // Step 2 never splits rematerializable VRegs, so only treat non-remat multi-span
                    // victims as splittable here; otherwise evicting a remat VReg with `prio_weight >= cur`
                    // under a partial-split cost assumption degrades it to full `.remat` everywhere!
                    const rec_can_split = rec.span_indices.len >= 2 and
                        rec.splits_done < max_splits_per_vreg and
                        remat_insts[rec.vreg.index()] == .none;
                    var rec_cost: u64 = undefined;
                    if (rec_eff_prio < cur.prio_weight and rec.density <= cur.density) {
                        rec_cost = rec_eff_prio;
                    } else if (rec_can_split and rec.density < cur.density and
                        (!group_has_backedge[rec_root] or cur.prio_weight > group_max_prio[rec_root]))
                    {
                        // Compute the exact cost of splitting `rec` off the spans overlapping `cur`.
                        overlap_spans.clearRetainingCapacity();
                        var overlap_w: u64 = 0;
                        for (rec.span_indices) |rsi| {
                            const rsp = all_spans[rsi];
                            if (regOverlapsRange(cur.segs, rsp.start, rsp.end)) {
                                try overlap_spans.append(gpa, rsi);
                                overlap_w +|= rsp.use_weight;
                            }
                        }
                        if (overlap_spans.items.len == 0 or overlap_spans.items.len == rec.span_indices.len) {
                            // `cur` overlaps ALL of `rec`, so `rec` cannot split around `cur`!
                            eligible = false;
                            break;
                        }
                        split_scratch.beginBundle(rec.span_indices, all_spans);
                        const edge_c = computeSplitEdgeCost(
                            vfunc,
                            rec.vreg,
                            overlap_spans.items,
                            all_spans,
                            words,
                            live_in,
                            pred_ranges,
                            all_preds,
                            split_state.block_rpo_idx,
                            &split_scratch,
                        );
                        rec_cost = overlap_w +| edge_c;
                        if (rec_cost >= cur.prio_weight) {
                            eligible = false;
                            break;
                        }
                    } else {
                        eligible = false;
                        break;
                    }

                    total_cost +|= rec_cost;
                    if (total_cost >= cur.prio_weight) {
                        eligible = false;
                        break;
                    }
                    try evict_cands.append(gpa, rec_id);
                }

                if (!eligible or evict_cands.items.len == 0) continue;

                const r_bit = r.mask();
                var score: i128 = @as(i128, @intCast(cur.prio_weight - total_cost)) * 16;
                if ((cur.avoid & r_bit) == 0) score += 4;
                for (hint_regs) |hr| {
                    if (hr == r) {
                        score += 2;
                        break;
                    }
                }
                if ((caller_saved & r_bit) != 0) score += 1;

                if (score > best_evict_score) {
                    best_evict_score = score;
                    best_evict_r = r;
                    best_evict_cands.clearRetainingCapacity();
                    try best_evict_cands.appendSlice(gpa, evict_cands.items);
                }
            }

            if (best_evict_r != .none) {
                const ri = best_evict_r.index();
                try heap.items.ensureUnusedCapacity(gpa, best_evict_cands.items.len);

                // Evict all conflicting victims on `best_evict_r` and re-enqueue them onto `heap`.
                for (best_evict_cands.items) |rec_id| {
                    const rec = &assigned.items[rec_id];
                    assert(rec.alive and rec.reg == best_evict_r);
                    rec.alive = false;
                    unrecordSpansOnTermCaps(vfunc, term_caps, all_spans, rec.span_indices, rec.vreg);
                    for (rec.span_indices) |rsi| {
                        all_spans[rsi].loc = .none;
                    }
                    const rec_root = aff_root[rec.vreg.index()];
                    const is_be_evict = group_has_backedge[rec_root] and rec.has_loop_use and remat_insts[rec.vreg.index()] == .none;
                    const evicted_bundle: Bundle = .{
                        .vreg = rec.vreg,
                        .span_indices = rec.span_indices,
                        .segs = rec.segs,
                        .weight = rec.weight,
                        .prio_weight = rec.prio_weight,
                        .heap_prio = if (is_be_evict) group_max_prio[rec_root] else rec.prio_weight,
                        .heap_len = if (is_be_evict) group_total_len[rec_root] else rec.total_len,
                        .group_key = if (is_be_evict) rec_root else std.math.maxInt(u32),
                        .density = rec.density,
                        .total_len = rec.total_len,
                        .forb = rec.forb,
                        .avoid = rec.avoid,
                        .splits_done = rec.splits_done,
                        .evictions = rec.evictions + 1,
                        .has_loop_use = rec.has_loop_use,
                    };
                    // Transfer slice ownership cleanly back to `heap` so `assigned` won't double-free.
                    rec.span_indices = &.{};
                    rec.segs = &.{};
                    if (evicted_bundle.has_loop_use) group_loop_remaining[rec_root] += 1;
                    heap.pushAssumeCapacity(evicted_bundle);
                }

                // Compact dead records out of `reg_recs[ri]` and rebuild `reg_occ[ri]` from remaining alive records.
                var write_i: usize = 0;
                reg_occ[ri].clearRetainingCapacity();
                for (reg_recs[ri].items) |rec_id| {
                    const rec = &assigned.items[rec_id];
                    if (!rec.alive) continue;
                    reg_recs[ri].items[write_i] = rec_id;
                    write_i += 1;
                    try insertSegsSorted(gpa, &reg_occ[ri], rec.segs, &seg_scratch);
                }
                reg_recs[ri].shrinkRetainingCapacity(write_i);

                // Commit `cur` to `best_evict_r`.
                try assignToReg(
                    gpa,
                    vfunc,
                    best_evict_r,
                    cur.vreg,
                    cur.span_indices,
                    cur.segs,
                    cur.weight,
                    cur.prio_weight,
                    cur.density,
                    cur.total_len,
                    cur.forb,
                    cur.avoid,
                    cur.splits_done,
                    cur.evictions,
                    cur.has_loop_use,
                    all_spans,
                    term_caps,
                    &reg_occ,
                    &reg_recs,
                    &assigned,
                    &seg_scratch,
                    aff_root,
                    group_reg,
                    &reg_group_owner,
                );
                owns_cur = false;
                total_evictions += 1;
                continue;
            }
        }

        // 2. No single register fits or can be evicted for all of `cur` -> Lazy on-demand splitting
        //    (covers both inter-block CFG splits and intra-block call-boundary splits!).
        if (cur.span_indices.len >= 2 and cur.splits_done < max_splits_per_vreg and
            cur.weight > 0 and remat_insts[vi] == .none)
        {
            split_scratch.beginBundle(cur.span_indices, all_spans);

            // Strategy 1: Call-boundary split (separate call-free hot blocks / sub-block intervals
            // from call-crossing blocks / call-bridge points).
            if (cur.forb != 0) {
                fit_buf.clearRetainingCapacity();
                rest_buf.clearRetainingCapacity();
                var free_w: u64 = 0;
                for (cur.span_indices) |si| {
                    const sp = all_spans[si];
                    // For intra-block call-split sub-spans, only split a segment into a register
                    // when its local `use_weight` strictly exceeds `blockWeight` (i.e. >= 2 local
                    // accesses), so a single-def or 0-use pre-call segment stays spilled alongside
                    // the call bridge instead of paying a redundant register + store_spill!
                    const is_intra_sub = !(sp.is_block_first and sp.is_block_last);
                    const intra_ok = !is_intra_sub or sp.use_weight > blockWeight(vfunc, sp.bid);
                    if (sp.forb == 0 and intra_ok) {
                        try fit_buf.append(gpa, si);
                        free_w +|= sp.use_weight;
                    } else {
                        try rest_buf.append(gpa, si);
                    }
                }
                if (fit_buf.items.len > 0 and rest_buf.items.len > 0 and free_w > 0) {
                    const edge_cost = computeSplitEdgeCost(
                        vfunc,
                        cur.vreg,
                        fit_buf.items,
                        all_spans,
                        words,
                        live_in,
                        pred_ranges,
                        all_preds,
                        split_state.block_rpo_idx,
                        &split_scratch,
                    );
                    if (free_w > edge_cost) {
                        // Verify enough weight in `fit_buf` can actually fit in at least one
                        // allocatable register (handles both same-reg and different-reg pre/post splits!).
                        var coverable_w: u64 = 0;
                        for (fit_buf.items) |si| {
                            const sp = all_spans[si];
                            if (spanBlockedByTermCap(vfunc, term_caps, sp, cur.vreg)) continue;
                            var rm = allocatable;
                            while (rm != 0) {
                                const r_idx: u6 = @intCast(@ctz(rm));
                                rm &= rm - 1;
                                if (!regOverlapsRange(reg_occ[r_idx].items, sp.start, sp.end)) {
                                    coverable_w +|= sp.use_weight;
                                    break;
                                }
                            }
                        }
                        if (coverable_w > edge_cost) {
                            try heap.items.ensureUnusedCapacity(gpa, 2);
                            const a_spans = try gpa.dupe(u32, fit_buf.items);
                            const ba = makeBundle(gpa, vfunc, cur.vreg, a_spans, all_spans, extra_avoid[vi], false, cur.splits_done + 1, cur.evictions) catch |err| {
                                gpa.free(a_spans);
                                return err;
                            };
                            errdefer {
                                gpa.free(ba.span_indices);
                                gpa.free(ba.segs);
                            }
                            const b_spans = try gpa.dupe(u32, rest_buf.items);
                            const bb = makeBundle(gpa, vfunc, cur.vreg, b_spans, all_spans, extra_avoid[vi], false, cur.splits_done + 1, cur.evictions) catch |err| {
                                gpa.free(b_spans);
                                return err;
                            };
                            if (ba.has_loop_use) group_loop_remaining[root] += 1;
                            if (bb.has_loop_use) group_loop_remaining[root] += 1;
                            heap.pushAssumeCapacity(ba);
                            heap.pushAssumeCapacity(bb);
                            continue;
                        }
                    }
                }
            }

            // Strategy 2: Best-register conflict split (keeps `cur` in a register across non-conflicting
            // loops/regions/sub-block segments and splits off conflicting/live-through regions).
            var best_r: PhysReg = .none;
            var best_score: i128 = 0;
            best_fit_buf.clearRetainingCapacity();
            best_rest_buf.clearRetainingCapacity();

            const sibling_reg = findPreferredRegForVReg(cur.vreg, split_state, first_rpo);
            const partner_reg = findPreferredRegForVReg(coalesce_partners[vi], split_state, first_rpo);
            const grp_reg = group_reg[root];

            var rm = allocatable;
            while (rm != 0) {
                const r_idx: u6 = @intCast(@ctz(rm));
                rm &= rm - 1;
                const r = PhysReg.fromIndex(r_idx);
                const r_bit = r.mask();

                fit_buf.clearRetainingCapacity();
                rest_buf.clearRetainingCapacity();
                var fit_w: u64 = 0;
                var fit_avoid: u64 = extra_avoid[vi];
                for (cur.span_indices) |si| {
                    const sp = all_spans[si];
                    if ((sp.forb & r_bit) == 0 and
                        !spanBlockedByTermCap(vfunc, term_caps, sp, cur.vreg) and
                        !regOverlapsRange(reg_occ[r_idx].items, sp.start, sp.end))
                    {
                        try fit_buf.append(gpa, si);
                        fit_w +|= sp.use_weight;
                        fit_avoid |= sp.avoid;
                    } else {
                        try rest_buf.append(gpa, si);
                    }
                }
                if (fit_buf.items.len == 0 or rest_buf.items.len == 0 or fit_w == 0) continue;

                const edge_cost = computeSplitEdgeCost(
                    vfunc,
                    cur.vreg,
                    fit_buf.items,
                    all_spans,
                    words,
                    live_in,
                    pred_ranges,
                    all_preds,
                    split_state.block_rpo_idx,
                    &split_scratch,
                );
                if (fit_w <= edge_cost) continue;

                var score: i128 = @as(i128, @intCast(fit_w - edge_cost)) * 16;
                if ((fit_avoid & r_bit) == 0) score += 4;
                if (r == sibling_reg or r == partner_reg or r == grp_reg) score += 2;
                if ((caller_saved & r_bit) != 0) score += 1;

                if (score > best_score) {
                    best_score = score;
                    best_r = r;
                    best_fit_buf.clearRetainingCapacity();
                    try best_fit_buf.appendSlice(gpa, fit_buf.items);
                    best_rest_buf.clearRetainingCapacity();
                    try best_rest_buf.appendSlice(gpa, rest_buf.items);
                }
            }

            if (best_r != .none) {
                const fit_spans = try gpa.dupe(u32, best_fit_buf.items);
                const fit_b = makeBundle(gpa, vfunc, cur.vreg, fit_spans, all_spans, extra_avoid[vi], false, cur.splits_done + 1, cur.evictions) catch |err| {
                    gpa.free(fit_spans);
                    return err;
                };
                errdefer {
                    gpa.free(fit_b.span_indices);
                    gpa.free(fit_b.segs);
                }

                // Allocate `rest_bundle` BEFORE committing `fit_b` so OOM leaves allocator state clean.
                try heap.items.ensureUnusedCapacity(gpa, 1);
                const rest_spans = try gpa.dupe(u32, best_rest_buf.items);
                const rest_bundle = makeBundle(gpa, vfunc, cur.vreg, rest_spans, all_spans, extra_avoid[vi], false, cur.splits_done + 1, cur.evictions) catch |err| {
                    gpa.free(rest_spans);
                    return err;
                };
                errdefer {
                    gpa.free(rest_bundle.span_indices);
                    gpa.free(rest_bundle.segs);
                }

                try assignToReg(
                    gpa,
                    vfunc,
                    best_r,
                    fit_b.vreg,
                    fit_b.span_indices,
                    fit_b.segs,
                    fit_b.weight,
                    fit_b.prio_weight,
                    fit_b.density,
                    fit_b.total_len,
                    fit_b.forb,
                    fit_b.avoid,
                    fit_b.splits_done,
                    fit_b.evictions,
                    fit_b.has_loop_use,
                    all_spans,
                    term_caps,
                    &reg_occ,
                    &reg_recs,
                    &assigned,
                    &seg_scratch,
                    aff_root,
                    group_reg,
                    &reg_group_owner,
                );
                if (rest_bundle.has_loop_use) group_loop_remaining[root] += 1;
                heap.pushAssumeCapacity(rest_bundle);
                continue;
            }
        }

        // 3. Fallback: rematerialize or mark for Phase 1.5 spill-slot coloring.
        if (remat_insts[vi] != .none) {
            for (cur.span_indices) |si| {
                all_spans[si].loc = .{ .remat = remat_insts[vi] };
            }
        } else {
            for (cur.span_indices) |si| {
                all_spans[si].loc = .{ .spill = .none };
            }
        }
    }
}

/// Assigns reusable stack spill slots to all spilled VReg spans using affinity-guided
/// spill-slot coalescing.
///
/// Why: When a loop-carried chain (`s_in` -> ... -> `s_out`) spills under high register
/// pressure (e.g. ChaCha20/BLAKE3), assigning every non-overlapping member of the same
/// affinity group to the EXACT SAME home spill slot turns the backedge parallel copy
/// `slot(s_out) -> slot(s_in)` into a 0-instruction no-op and unlocks intra-loop RMW
/// folding and dead-store elimination.
///
/// How: Processes spilled VRegs grouped contiguously by `aff_root` (multi-member groups
/// first). Within a single affinity group `root`, `active_core_occ` tracks the inclusive
/// `[start, end]` union of core `BlockSpan`s (including ±1 call-bridge extensions) while
/// `slot_occ[si]` holds the full edge-extended segments of all OTHER groups. Two members
/// of the same affinity group coalesce into `active_slot` iff BOTH:
/// 1. `v_core_segs` is 100% disjoint from `active_core_occ` (never coalesces simultaneously
///    live intervals, while allowing handoff at parallel-copy edge points), AND
/// 2. `v_full_segs` is 100% disjoint from `slot_occ[active_slot]` (preserving full
///    edge-point separation against every unrelated VReg from other groups).
fn assignSpillSlots(
    gpa: Allocator,
    vfunc: *const VFunc,
    block_start: []const u32,
    block_end: []const u32,
    pred_ranges: []const ExtraRange,
    all_preds: []const MBlockId,
    aff_root: []const u32,
    split_state: *SplitState,
    spill_slots: *std.ArrayListUnmanaged(SpillSlotInfo),
) Allocator.Error!void {
    const num_vregs = vfunc.vregs.items.len;
    const all_spans = split_state.all_spans;

    // Collect spilled VRegs and count spilled members per affinity group so multi-member
    // affinity groups are processed contiguously before singletons.
    const group_spilled_count = try gpa.alloc(u32, num_vregs);
    defer gpa.free(group_spilled_count);
    @memset(group_spilled_count, 0);

    var spilled_vregs: std.ArrayListUnmanaged(u32) = .empty;
    defer spilled_vregs.deinit(gpa);
    for (0..num_vregs) |vi| {
        const r = split_state.vreg_span_ranges[vi];
        if (r.len == 0) continue;
        for (all_spans[r.start .. r.start + r.len]) |sp| {
            if (sp.loc == .spill) {
                try spilled_vregs.append(gpa, @intCast(vi));
                group_spilled_count[aff_root[vi]] += 1;
                break;
            }
        }
    }
    if (spilled_vregs.items.len == 0) return;

    const SortCtx = struct {
        aff_root: []const u32,
        group_cnt: []const u32,
        fn lessThan(ctx: @This(), a: u32, b: u32) bool {
            const ra = ctx.aff_root[a];
            const rb = ctx.aff_root[b];
            const ma = ctx.group_cnt[ra] >= 2;
            const mb = ctx.group_cnt[rb] >= 2;
            if (ma != mb) return ma;
            if (ra != rb) return ra < rb;
            return a < b;
        }
    };
    std.mem.sort(u32, spilled_vregs.items, SortCtx{
        .aff_root = aff_root,
        .group_cnt = group_spilled_count,
    }, SortCtx.lessThan);

    var slot_occ: std.ArrayListUnmanaged(std.ArrayListUnmanaged(LiveSeg)) = .empty;
    defer {
        for (slot_occ.items) |*l| l.deinit(gpa);
        slot_occ.deinit(gpa);
    }

    var v_core_segs: std.ArrayListUnmanaged(LiveSeg) = .empty;
    defer v_core_segs.deinit(gpa);
    var v_full_segs: std.ArrayListUnmanaged(LiveSeg) = .empty;
    defer v_full_segs.deinit(gpa);
    var seg_scratch: std.ArrayListUnmanaged(LiveSeg) = .empty;
    defer seg_scratch.deinit(gpa);

    var active_core_occ: std.ArrayListUnmanaged(LiveSeg) = .empty;
    defer active_core_occ.deinit(gpa);
    var active_full_occ: std.ArrayListUnmanaged(LiveSeg) = .empty;
    defer active_full_occ.deinit(gpa);

    const sortAndCoalesce = struct {
        fn run(
            alloc: Allocator,
            segs: *std.ArrayListUnmanaged(LiveSeg),
            scratch: *std.ArrayListUnmanaged(LiveSeg),
        ) Allocator.Error!void {
            std.mem.sort(LiveSeg, segs.items, {}, struct {
                fn lessThan(_: void, a: LiveSeg, b: LiveSeg) bool {
                    if (a.start != b.start) return a.start < b.start;
                    return a.end < b.end;
                }
            }.lessThan);
            scratch.clearRetainingCapacity();
            try scratch.ensureTotalCapacity(alloc, segs.items.len);
            for (segs.items) |sg| {
                appendCoalescedSegAssumeCapacity(scratch, sg.start, sg.end);
            }
            segs.clearRetainingCapacity();
            try segs.appendSlice(alloc, scratch.items);
        }
    }.run;

    const NONE_GROUP: u32 = std.math.maxInt(u32);
    var cur_group: u32 = NONE_GROUP;
    var active_slot: SpillSlot = .none;

    for (spilled_vregs.items) |vi_u32| {
        const vi: usize = vi_u32;
        const root = aff_root[vi];
        if (root != cur_group) {
            if (active_slot != .none) {
                try insertSegsSorted(gpa, &slot_occ.items[active_slot.index()], active_full_occ.items, &seg_scratch);
            }
            cur_group = root;
            active_slot = .none;
            active_core_occ.clearRetainingCapacity();
            active_full_occ.clearRetainingCapacity();
        }

        const r = split_state.vreg_span_ranges[vi];
        const spans = all_spans[r.start .. r.start + r.len];

        // 1. Collect core block-span segments (including ±1 intra-block call-bridge extensions).
        v_core_segs.clearRetainingCapacity();
        v_full_segs.clearRetainingCapacity();
        for (spans) |sp| {
            if (sp.loc != .spill) continue;
            // Extend by 1 point across intra-block split boundaries so `before_inst` store_spill
            // (`call_pos`) and `after_inst` load_spill (`call_pos + 2`) never alias another VReg's slot.
            const seg_s: u32 = if (!sp.is_block_first) sp.start -| 1 else sp.start;
            const seg_e: u32 = if (!sp.is_block_last) sp.end +| 1 else sp.end;
            try v_core_segs.append(gpa, .{ .start = seg_s, .end = seg_e });
            try v_full_segs.append(gpa, .{ .start = seg_s, .end = seg_e });

            const bi = sp.bid.index();
            // Only reserve incoming/outgoing edge-copy points when this VReg actually crosses
            // the block boundary (`sp.start == block_start[bi]` for `live_in`/block-params, and
            // `sp.end >= block_end[bi] - 2` for `live_out`/outgoing edge args).
            if (sp.is_block_first and sp.start == block_start[bi]) {
                const pr = pred_ranges[bi];
                for (all_preds[pr.start .. pr.start + pr.len]) |pred_bid| {
                    const pt: u32 = if (AllocResult.edgePlacement(vfunc, pred_bid) == .before_terminator)
                        block_end[pred_bid.index()] - 2
                    else
                        block_start[bi];
                    try v_full_segs.append(gpa, .{ .start = pt, .end = pt });
                }
            }
            if (sp.is_block_last and sp.end >= block_end[bi] - 2) {
                const blk = vfunc.blockConst(sp.bid);
                const sp_placement = AllocResult.edgePlacement(vfunc, sp.bid);
                for (blk.succs.items) |edge| {
                    const pt: u32 = if (sp_placement == .before_terminator)
                        block_end[bi] - 2
                    else
                        block_start[edge.target.index()];
                    try v_full_segs.append(gpa, .{ .start = pt, .end = pt });
                }
            }
        }

        try sortAndCoalesce(gpa, &v_core_segs, &seg_scratch);
        try sortAndCoalesce(gpa, &v_full_segs, &seg_scratch);

        const byte_size = vfunc.vregs.items[vi].byte_size;
        const need_sz: u16 = @max(@as(u16, byte_size), 1);
        const need_align = spillAlign(byte_size);

        var chosen_slot: SpillSlot = .none;
        // 2a. First try coalescing into this affinity group's active spill slot!
        if (active_slot != .none) {
            const asi = active_slot.index();
            const sinfo = spill_slots.items[asi];
            if (sinfo.size == need_sz and sinfo.alignment == need_align and
                !segmentsOverlap(active_core_occ.items, v_core_segs.items) and
                !segmentsOverlap(slot_occ.items[asi].items, v_full_segs.items))
            {
                chosen_slot = active_slot;
            }
        }
        // 2b. Otherwise scan existing slots for a disjoint fit against all completed groups
        //     (and against `active_core_occ` if `si == active_slot`).
        if (chosen_slot == .none) {
            for (spill_slots.items, 0..) |sinfo, si| {
                if (sinfo.size != need_sz or sinfo.alignment != need_align) continue;
                if (active_slot != .none and si == active_slot.index()) continue;
                if (!segmentsOverlap(slot_occ.items[si].items, v_full_segs.items)) {
                    chosen_slot = SpillSlot.fromIndex(@intCast(si));
                    break;
                }
            }
        }
        if (chosen_slot == .none) {
            chosen_slot = try allocSpillSlot(gpa, spill_slots, byte_size);
            try slot_occ.append(gpa, .empty);
        }

        if (active_slot == .none) {
            active_slot = chosen_slot;
        }
        if (chosen_slot == active_slot) {
            try insertSegsSorted(gpa, &active_core_occ, v_core_segs.items, &seg_scratch);
            try insertSegsSorted(gpa, &active_full_occ, v_full_segs.items, &seg_scratch);
        } else {
            try insertSegsSorted(gpa, &slot_occ.items[chosen_slot.index()], v_full_segs.items, &seg_scratch);
        }

        for (spans) |*sp| {
            if (sp.loc == .spill) sp.loc = .{ .spill = chosen_slot };
        }
    }

    if (active_slot != .none) {
        try insertSegsSorted(gpa, &slot_occ.items[active_slot.index()], active_full_occ.items, &seg_scratch);
    }
}

