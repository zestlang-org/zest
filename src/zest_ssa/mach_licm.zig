//! Target-independent Virtual-Register MachineLICM for ZestSSA (M8).
//!
//! Operates purely on `mach.VFunc` (before `regalloc.allocate`) and hoists
//! target-marked `is_hoistable` pure machine instructions (e.g. non-zero float
//! constants, 64-bit immediates, symbol/stack address materializations) out of
//! call-free natural loops into dedicated single-entry preheaders under a
//! register-pressure cap so hoisting never introduces spills.

const std = @import("std");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;

const mach = @import("mach.zig");

const VFunc = mach.VFunc;
const VReg = mach.VReg;
const VInstId = mach.VInstId;
const MBlockId = mach.MBlockId;
const RegClass = mach.RegClass;

pub const Stats = struct {
    insts_hoisted: u32 = 0,
};

const invalid_rpo: u32 = std.math.maxInt(u32);

pub fn run(gpa: Allocator, vfunc: *VFunc) Allocator.Error!Stats {
    var stats: Stats = .{};
    const num_blocks = vfunc.blocks.items.len;
    const num_vregs = vfunc.vregs.items.len;
    if (num_blocks == 0 or num_vregs == 0) return stats;
    if (num_blocks >= 2) {
        try hoistLoops(gpa, vfunc, &stats);
    }
    // Deduplicate identical 0-input expensive `is_hoistable & is_remat` constants (`movabs`)
    // within a short call-free span (`<= 16` insts) in the same basic block.
    try cseIntraBlockRematConsts(gpa, vfunc);
    // Always clean up dead 0-use pure `is_remat` defs (e.g. from `isel` pattern fusions on
    // loop-free functions or Step 6 constant localization in `ResourceOwnerEnlarge`) before RA!
    try eliminateDeadRematDefs(gpa, vfunc);
    return stats;
}

/// Hoists pure `is_hoistable` virtual instructions out of call-free natural loops and
/// localizes outside-loop `is_remat` constants into loop preheaders.
fn hoistLoops(gpa: Allocator, vfunc: *VFunc, stats: *Stats) Allocator.Error!void {
    const num_blocks = vfunc.blocks.items.len;
    const num_vregs = vfunc.vregs.items.len;

    // 1. Compute RPO of reachable MBlocks from bb0 (iterative DFS).
    var rpo_list: std.ArrayListUnmanaged(MBlockId) = .empty;
    defer rpo_list.deinit(gpa);

    const rpo_idx = try gpa.alloc(u32, num_blocks);
    defer gpa.free(rpo_idx);
    @memset(rpo_idx, invalid_rpo);

    {
        const visited = try gpa.alloc(bool, num_blocks);
        defer gpa.free(visited);
        @memset(visited, false);

        const Frame = struct { b: u32, next_succ: u32 };
        var stack: std.ArrayListUnmanaged(Frame) = .empty;
        defer stack.deinit(gpa);

        visited[0] = true;
        try stack.append(gpa, .{ .b = 0, .next_succ = 0 });

        var postorder: std.ArrayListUnmanaged(MBlockId) = .empty;
        defer postorder.deinit(gpa);

        while (stack.items.len > 0) {
            const top = &stack.items[stack.items.len - 1];
            const succs = vfunc.blocks.items[top.b].succs.items;
            if (top.next_succ < succs.len) {
                const sb = succs[top.next_succ].target.index();
                top.next_succ += 1;
                if (!visited[sb]) {
                    visited[sb] = true;
                    try stack.append(gpa, .{ .b = sb, .next_succ = 0 });
                }
            } else {
                const done_b = top.b;
                _ = stack.pop();
                try postorder.append(gpa, MBlockId.fromIndex(done_b));
            }
        }

        try rpo_list.ensureTotalCapacity(gpa, postorder.items.len);
        var pi: usize = postorder.items.len;
        while (pi > 0) {
            pi -= 1;
            const b = postorder.items[pi];
            rpo_idx[b.index()] = @intCast(rpo_list.items.len);
            rpo_list.appendAssumeCapacity(b);
        }
    }

    const rpo = rpo_list.items;
    if (rpo.len < 2) return;

    // 2. Build CSR predecessor lists over reachable blocks.
    const pred_counts = try gpa.alloc(u32, num_blocks);
    defer gpa.free(pred_counts);
    @memset(pred_counts, 0);

    var total_edges: usize = 0;
    for (rpo) |b| {
        for (vfunc.blocks.items[b.index()].succs.items) |edge| {
            const t = edge.target.index();
            pred_counts[t] += 1;
            total_edges += 1;
        }
    }

    const pred_starts = try gpa.alloc(u32, num_blocks + 1);
    defer gpa.free(pred_starts);
    {
        var acc: u32 = 0;
        for (0..num_blocks) |bi| {
            pred_starts[bi] = acc;
            acc += pred_counts[bi];
        }
        pred_starts[num_blocks] = acc;
    }

    const pred_data = try gpa.alloc(MBlockId, total_edges);
    defer gpa.free(pred_data);
    {
        const cursors = try gpa.dupe(u32, pred_starts[0..num_blocks]);
        defer gpa.free(cursors);
        for (rpo) |b| {
            for (vfunc.blocks.items[b.index()].succs.items) |edge| {
                const t = edge.target.index();
                pred_data[cursors[t]] = b;
                cursors[t] += 1;
            }
        }
    }

    // 3. Cooper-Harvey-Kennedy iterative dominators (indexed by RPO position).
    const doms = try gpa.alloc(u32, rpo.len);
    defer gpa.free(doms);
    @memset(doms, invalid_rpo);
    doms[0] = 0;

    var dom_changed = true;
    while (dom_changed) {
        dom_changed = false;
        for (1..rpo.len) |ri| {
            const b = rpo[ri];
            const ps = pred_data[pred_starts[b.index()]..pred_starts[b.index() + 1]];
            var new_idom: u32 = invalid_rpo;
            for (ps) |p| {
                const pr = rpo_idx[p.index()];
                if (pr == invalid_rpo or doms[pr] == invalid_rpo) continue;
                if (new_idom == invalid_rpo) {
                    new_idom = pr;
                } else {
                    new_idom = intersectDom(doms, pr, new_idom);
                }
            }
            if (new_idom != invalid_rpo and doms[ri] != new_idom) {
                doms[ri] = new_idom;
                dom_changed = true;
            }
        }
    }

    // 4. Discover natural loops by header (merged across backedges to the same header).
    const LoopEntry = struct {
        header: MBlockId,
        blocks: std.ArrayListUnmanaged(MBlockId) = .empty,
    };
    var loops: std.ArrayListUnmanaged(LoopEntry) = .empty;
    defer {
        for (loops.items) |*l| l.blocks.deinit(gpa);
        loops.deinit(gpa);
    }

    const header_to_loop = try gpa.alloc(u32, num_blocks);
    defer gpa.free(header_to_loop);
    @memset(header_to_loop, invalid_rpo);

    const seen_mark = try gpa.alloc(u32, num_blocks);
    defer gpa.free(seen_mark);
    @memset(seen_mark, 0);
    var mark_epoch: u32 = 0;

    var work: std.ArrayListUnmanaged(MBlockId) = .empty;
    defer work.deinit(gpa);

    for (rpo) |u| {
        const u_rpo = rpo_idx[u.index()];
        for (vfunc.blocks.items[u.index()].succs.items) |edge| {
            const h = edge.target;
            const h_rpo = rpo_idx[h.index()];
            if (h_rpo == invalid_rpo) continue;
            if (!dominatesRpo(doms, h_rpo, u_rpo)) continue;

            // Backedge `u -> h`!
            var li = header_to_loop[h.index()];
            if (li == invalid_rpo) {
                li = @intCast(loops.items.len);
                header_to_loop[h.index()] = li;
                try loops.append(gpa, .{ .header = h });
                try loops.items[li].blocks.append(gpa, h);
            }

            mark_epoch += 1;
            for (loops.items[li].blocks.items) |existing| {
                seen_mark[existing.index()] = mark_epoch;
            }

            work.clearRetainingCapacity();
            if (seen_mark[u.index()] != mark_epoch) {
                seen_mark[u.index()] = mark_epoch;
                try loops.items[li].blocks.append(gpa, u);
                try work.append(gpa, u);
            }
            while (work.items.len > 0) {
                const cur = work.pop().?;
                const ps = pred_data[pred_starts[cur.index()]..pred_starts[cur.index() + 1]];
                for (ps) |p| {
                    if (seen_mark[p.index()] != mark_epoch) {
                        seen_mark[p.index()] = mark_epoch;
                        try loops.items[li].blocks.append(gpa, p);
                        try work.append(gpa, p);
                    }
                }
            }
        }
    }

    // Sort loops innermost-first (smallest block count first).
    if (loops.items.len > 1) {
        std.mem.sort(LoopEntry, loops.items, {}, struct {
            fn lessThan(_: void, a: LoopEntry, b: LoopEntry) bool {
                return a.blocks.items.len < b.blocks.items.len;
            }
        }.lessThan);
    }

    // 5. Count global definitions per VReg (must be == 1 to hoist safely) and record
    //    0-use single-def `is_hoistable & is_remat` constants for call-free loop localization.
    //    `vreg_def_count` and `in_loop_vreg` are dynamic because Step 6 adds localized vregs
    //    for inner loops before outer loops are visited!
    var vreg_def_count: std.ArrayListUnmanaged(u32) = .empty;
    defer vreg_def_count.deinit(gpa);
    try vreg_def_count.appendNTimes(gpa, 0, num_vregs);

    const vreg_const_inst = try gpa.alloc(VInstId, num_vregs);
    defer gpa.free(vreg_const_inst);
    @memset(vreg_const_inst, .none);

    const vreg_const_block = try gpa.alloc(MBlockId, num_vregs);
    defer gpa.free(vreg_const_block);
    @memset(vreg_const_block, .none);

    var func_has_calls = false;
    for (rpo) |b| {
        const mb = &vfunc.blocks.items[b.index()];
        for (mb.params.items) |vr| {
            vreg_def_count.items[vr.index()] +|= 1;
        }
        for (mb.insts.items) |iid| {
            const inst = &vfunc.insts.items[iid.index()];
            if (inst.flags.is_call) func_has_calls = true;
            const ops = vfunc.instOperands(iid);
            for (ops) |op| {
                if (op.kind == .def or op.kind == .early_def) {
                    vreg_def_count.items[op.vreg.index()] +|= 1;
                }
            }
            if (inst.flags.is_remat and
                !inst.flags.is_call and !inst.flags.is_terminator and !inst.flags.is_ret and
                inst.clobbers_gp == 0 and inst.clobbers_fp == 0 and
                ops.len == 1 and ops[0].kind == .def and ops[0].constraint == .any)
            {
                vreg_const_inst[ops[0].vreg.index()] = iid;
                vreg_const_block[ops[0].vreg.index()] = b;
            }
        }
    }

    if (loops.items.len > 0) {
        // Register-pressure caps per call-free loop.
        const alloc_gp: u32 = @popCount(vfunc.target.allocatableMask(.gp));
        const alloc_fp: u32 = @popCount(vfunc.target.allocatableMask(.fp));
        const max_gp_hoist: u32 = @min(4, alloc_gp / 3);
        const max_fp_hoist: u32 = @min(5, alloc_fp / 3);

        const in_loop_blk = try gpa.alloc(bool, num_blocks);
        defer gpa.free(in_loop_blk);
        var in_loop_vreg: std.ArrayListUnmanaged(bool) = .empty;
        defer in_loop_vreg.deinit(gpa);
        try in_loop_vreg.appendNTimes(gpa, false, num_vregs);

        var rpo_lblocks: std.ArrayListUnmanaged(MBlockId) = .empty;
        defer rpo_lblocks.deinit(gpa);

        for (loops.items) |*loop| {
            const hdr = loop.header;
            if (hdr.index() == 0) continue;

            @memset(in_loop_blk, false);
            @memset(in_loop_vreg.items, false);
            for (loop.blocks.items) |bid| in_loop_blk[bid.index()] = true;

            // Require a unique external predecessor `pre_bb` dominating `hdr`.
            // When `pre_bb` is a dedicated single-successor preheader (`pre_succs.len == 1`),
            // any `is_hoistable` pure op (GP or FP/YMM) can be hoisted into `pre_bb`.
            // When `pre_bb` is a rotated-loop entry guard (`br_if` with `pre_succs.len > 1`),
            // hoisting pure non-trapping GP materializations (`lea_table_base`, `sym_addr`,
            // `sym_uav`, `mov_imm`) is still 100% fault-safe and avoids re-materializing table
            // bases inside rotated loops; FP/YMM ops are NOT hoisted across `br_if` so scalar
            // fast paths never dirty YMM upper lanes or trigger extra `vzeroupper` instructions.
            var pre_bb: MBlockId = .none;
            var ext_preds: usize = 0;
            const hdr_preds = pred_data[pred_starts[hdr.index()]..pred_starts[hdr.index() + 1]];
            for (hdr_preds) |p| {
                if (!in_loop_blk[p.index()]) {
                    pre_bb = p;
                    ext_preds += 1;
                }
            }
            if (ext_preds != 1 or pre_bb == .none) continue;

            const pre_succs = vfunc.blocks.items[pre_bb.index()].succs.items;
            const pre_is_dedicated = pre_succs.len == 1 and pre_succs[0].target == hdr;
            var pre_targets_hdr = false;
            for (pre_succs) |edge| {
                if (edge.target == hdr) {
                    pre_targets_hdr = true;
                    break;
                }
            }
            if (!pre_targets_hdr) continue;

            // Verify no non-header loop block has an external predecessor.
            var single_entry = true;
            var has_call = false;
            for (loop.blocks.items) |bid| {
                if (bid != hdr) {
                    const ps = pred_data[pred_starts[bid.index()]..pred_starts[bid.index() + 1]];
                    for (ps) |p| {
                        if (!in_loop_blk[p.index()]) {
                            single_entry = false;
                            break;
                        }
                    }
                    if (!single_entry) break;
                }
                const mb = &vfunc.blocks.items[bid.index()];
                for (mb.params.items) |vr| in_loop_vreg.items[vr.index()] = true;
                for (mb.insts.items) |iid| {
                    const inst = &vfunc.insts.items[iid.index()];
                    if (inst.flags.is_call) has_call = true;
                    for (vfunc.instOperands(iid)) |op| {
                        if (op.kind == .def or op.kind == .early_def) {
                            in_loop_vreg.items[op.vreg.index()] = true;
                        }
                    }
                }
            }
            if (!single_entry or has_call) continue;

            rpo_lblocks.clearRetainingCapacity();
            for (rpo) |bid| {
                if (in_loop_blk[bid.index()]) try rpo_lblocks.append(gpa, bid);
            }

            var hoisted_gp: u32 = 0;
            var hoisted_fp: u32 = 0;

            var round: usize = 0;
            while (round < 4) : (round += 1) {
                var changed_round = false;

                for (rpo_lblocks.items) |bid| {
                    var idx: usize = 0;
                    while (idx < vfunc.blocks.items[bid.index()].insts.items.len) {
                        const iid = vfunc.blocks.items[bid.index()].insts.items[idx];
                        const inst = &vfunc.insts.items[iid.index()];

                        if (!inst.flags.is_hoistable or
                            inst.flags.is_call or
                            inst.flags.is_terminator or
                            inst.flags.is_ret or
                            inst.clobbers_gp != 0 or
                            inst.clobbers_fp != 0)
                        {
                            idx += 1;
                            continue;
                        }

                        var def_gp: u32 = 0;
                        var def_fp: u32 = 0;
                        var ok = true;
                        for (vfunc.instOperands(iid)) |op| {
                            if (op.constraint != .any) {
                                ok = false;
                                break;
                            }
                            switch (op.kind) {
                                .use => {
                                    if (in_loop_vreg.items[op.vreg.index()]) {
                                        ok = false;
                                        break;
                                    }
                                },
                                .def, .early_def => {
                                    if (vreg_def_count.items[op.vreg.index()] != 1) {
                                        ok = false;
                                        break;
                                    }
                                    switch (vfunc.vregInfo(op.vreg).class) {
                                        .gp => def_gp += 1,
                                        .fp => def_fp += 1,
                                    }
                                },
                            }
                        }

                        if (!ok or (def_gp == 0 and def_fp == 0)) {
                            idx += 1;
                            continue;
                        }
                        if (!pre_is_dedicated and def_fp > 0) {
                            idx += 1;
                            continue;
                        }
                        if (hoisted_gp + def_gp > max_gp_hoist or hoisted_fp + def_fp > max_fp_hoist) {
                            idx += 1;
                            continue;
                        }

                        // Hoist `iid` out of `bid` into `pre_bb` right before `pre_bb`'s trailing terminator(s).
                        _ = vfunc.blocks.items[bid.index()].insts.orderedRemove(idx);
                        try insertBeforeTerminators(gpa, vfunc, pre_bb, iid);
                        for (vfunc.instOperands(iid)) |op| {
                            if (op.kind == .def or op.kind == .early_def) {
                                in_loop_vreg.items[op.vreg.index()] = false;
                            }
                        }
                        hoisted_gp += def_gp;
                        hoisted_fp += def_fp;
                        stats.insts_hoisted += 1;
                        changed_round = true;
                    }
                }
                if (!changed_round) break;
            }

            // 6. Localize outside-loop `is_hoistable & is_remat` constants into `pre_bb` when
            //    the function contains calls elsewhere (so a call in another loop cannot force
            //    a call-free inner loop to rematerialize 64-bit constants on every iteration!).
            if (func_has_calls and (hoisted_gp < max_gp_hoist or hoisted_fp < max_fp_hoist)) {
                const loc_map = try gpa.alloc(VReg, num_vregs);
                defer gpa.free(loc_map);
                @memset(loc_map, .none);

                var any_loc = false;
                for (rpo_lblocks.items) |bid| {
                    const mb = &vfunc.blocks.items[bid.index()];
                    for (mb.insts.items) |iid| {
                        const op_range = vfunc.insts.items[iid.index()].operands;
                        var oi: usize = 0;
                        while (oi < op_range.len) : (oi += 1) {
                            const op = vfunc.operands.items[op_range.start + oi];
                            if (op.kind != .use) continue;
                            const vi = op.vreg.index();
                            if (vi >= num_vregs or in_loop_vreg.items[vi] or loc_map[vi] != .none) continue;
                            if (vreg_def_count.items[vi] != 1) continue;
                            const def_iid = vreg_const_inst[vi];
                            if (def_iid == .none or vreg_const_block[vi] == pre_bb) continue;

                            const info = vfunc.vregInfo(op.vreg);
                            switch (info.class) {
                                .gp => if (hoisted_gp >= max_gp_hoist) continue,
                                .fp => if (!pre_is_dedicated or hoisted_fp >= max_fp_hoist) continue,
                            }
                            const v_loc = try vfunc.addVReg(gpa, info.class, info.byte_size);
                            try vreg_def_count.append(gpa, 1);
                            try in_loop_vreg.append(gpa, false);
                            assert(vreg_def_count.items.len == vfunc.vregs.items.len);
                            assert(in_loop_vreg.items.len == vfunc.vregs.items.len);
                            const def_inst = vfunc.insts.items[def_iid.index()];
                            const cloned_iid = try vfunc.appendInst(gpa, pre_bb, def_inst.arch_op, &.{
                                .{ .vreg = v_loc, .kind = .def },
                            }, .{
                                .flags = def_inst.flags,
                                .payload = def_inst.payload,
                            });
                            // Move cloned inst from end of `pre_bb` to before `pre_bb`'s terminators.
                            _ = vfunc.blocks.items[pre_bb.index()].insts.pop();
                            try insertBeforeTerminators(gpa, vfunc, pre_bb, cloned_iid);

                            loc_map[vi] = v_loc;
                            switch (info.class) {
                                .gp => hoisted_gp += 1,
                                .fp => hoisted_fp += 1,
                            }
                            stats.insts_hoisted += 1;
                            any_loc = true;
                        }
                    }
                }

                if (any_loc) {
                    for (rpo_lblocks.items) |bid| {
                        const mb = &vfunc.blocks.items[bid.index()];
                        for (mb.insts.items) |iid| {
                            const r = vfunc.insts.items[iid.index()].operands;
                            for (vfunc.operands.items[r.start .. r.start + r.len]) |*op| {
                                if (op.kind == .use and op.vreg.index() < num_vregs and loc_map[op.vreg.index()] != .none) {
                                    op.vreg = loc_map[op.vreg.index()];
                                }
                            }
                        }
                        for (mb.succs.items) |edge| {
                            for (vfunc.edge_args.items[edge.args.start .. edge.args.start + edge.args.len]) |*vr| {
                                if (vr.index() < num_vregs and loc_map[vr.index()] != .none) {
                                    vr.* = loc_map[vr.index()];
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // 7. Localize multi-use 64-bit `is_hoistable & is_remat` constants (`movabs`) into short
    //    call-free dominated clusters (e.g. Wyhash `bb6 -> {bb13,bb14} -> bb12` inside a loop
    //    with a cold `grow` call) so RA keeps one caller-saved register instead of remating twice!
    if (func_has_calls) {
        try localizeShortRematClusters(
            gpa,
            vfunc,
            rpo,
            rpo_idx,
            doms,
            pred_starts,
            pred_data,
            vreg_def_count.items,
            vreg_const_inst,
            vreg_const_block,
            num_vregs,
        );
    }

    // Sink single-block-used remat constants across sibling loops to shrink live ranges.
    if (loops.items.len > 0) {
        try sinkRematConstants(gpa, vfunc, rpo, rpo_idx, doms, &loops);
    }
}

/// Localizes single-def 0-input 8-byte GP `is_hoistable & is_remat` constants (`movabs`)
/// defined in a distant outer block into a short call-free dominated cluster rooted at block `B`
/// when `func_has_calls == true` and `v` is used `>= 2` times across `B` and/or dominated
/// blocks `D` within `<= 4` call-free blocks and `<= 16` instructions of `B`'s first use.
///
/// Why: GVN hoists shared 64-bit Wyhash constants (`0xe7037ed1a0b428db`) to `bb0`, making
/// their global live range cross cold calls (e.g. `AutoHashMap.grow`). RA then assigns `.remat`
/// and emits two separate 10-byte `movabs` instructions 6 instructions apart across the tiny
/// call-free capacity diamond `bb6 -> {bb13, bb14} -> bb12`. Cloning a local `v_loc` right
/// before the first use in `B` gives `v_loc` a tiny call-free live range that fits in a free
/// caller-saved register (and stays `.is_remat = true` as a zero-spill fallback under pressure).
fn localizeShortRematClusters(
    gpa: Allocator,
    vfunc: *VFunc,
    rpo: []const MBlockId,
    rpo_idx: []const u32,
    doms: []const u32,
    pred_starts: []const u32,
    pred_data: []const MBlockId,
    vreg_def_count: []const u32,
    vreg_const_inst: []const VInstId,
    vreg_const_block: []const MBlockId,
    orig_num_vregs: usize,
) Allocator.Error!void {
    const num_blocks = vfunc.blocks.items.len;
    const MAX_CLUSTER_BLOCKS: usize = 4;
    const MAX_CLUSTER_INSTS: usize = 16;
    const MAX_LOCAL_PER_ROOT: usize = 2;

    const blk_has_call = try gpa.alloc(bool, num_blocks);
    defer gpa.free(blk_has_call);
    @memset(blk_has_call, false);
    for (rpo) |b| {
        for (vfunc.blocks.items[b.index()].insts.items) |iid| {
            if (vfunc.insts.items[iid.index()].flags.is_call) {
                blk_has_call[b.index()] = true;
                break;
            }
        }
    }

    const vis_mark = try gpa.alloc(u32, num_blocks);
    defer gpa.free(vis_mark);
    @memset(vis_mark, 0);
    var epoch: u32 = 0;

    var bw_stack: [MAX_CLUSTER_BLOCKS + 2]MBlockId = undefined;

    for (rpo) |root_bid| {
        const root_bi = root_bid.index();
        const root_rpo = rpo_idx[root_bi];
        const root_depth = vfunc.blocks.items[root_bi].loop_depth;
        if (vfunc.blocks.items[root_bi].is_trampoline) continue;

        var localized_here: usize = 0;

        // Scan uses in `root_bid` in instruction order.
        var inst_pos: usize = 0;
        while (inst_pos < vfunc.blocks.items[root_bi].insts.items.len) : (inst_pos += 1) {
            if (localized_here >= MAX_LOCAL_PER_ROOT) break;
            const iid = vfunc.blocks.items[root_bi].insts.items[inst_pos];
            const op_range = vfunc.insts.items[iid.index()].operands;

            var cand_vi: ?usize = null;
            for (vfunc.operands.items[op_range.start .. op_range.start + op_range.len]) |op| {
                if (op.kind != .use) continue;
                const vi = op.vreg.index();
                if (vi >= orig_num_vregs) continue;
                if (vreg_def_count[vi] != 1) continue;
                const def_iid = vreg_const_inst[vi];
                if (def_iid == .none or vreg_const_block[vi] == root_bid) continue;
                const def_inst = vfunc.insts.items[def_iid.index()];
                if (!def_inst.flags.is_hoistable or !def_inst.flags.is_remat) continue;
                const info = vfunc.vregInfo(op.vreg);
                if (info.class != .gp or info.byte_size != 8) continue;
                cand_vi = vi;
                break;
            }
            const vi = cand_vi orelse continue;
            const orig_vreg = VReg.fromIndex(@intCast(vi));

            // Count same-block uses from `inst_pos` up to the first call or `MAX_CLUSTER_INSTS`.
            const root_insts = vfunc.blocks.items[root_bi].insts.items;
            var total_cluster_uses: usize = 0;
            var root_call_after = false;
            var root_end_pos: usize = root_insts.len;
            var root_last_in_span_pos: usize = inst_pos;
            {
                var p = inst_pos;
                while (p < root_insts.len) : (p += 1) {
                    const piid = root_insts[p];
                    const pinst = vfunc.insts.items[piid.index()];
                    const pr = pinst.operands;
                    var used_here = false;
                    for (vfunc.operands.items[pr.start .. pr.start + pr.len]) |op| {
                        if (op.kind == .use and op.vreg == orig_vreg) used_here = true;
                    }
                    if (used_here and (p - inst_pos) <= MAX_CLUSTER_INSTS) {
                        total_cluster_uses += 1;
                        root_last_in_span_pos = p;
                    }
                    if (pinst.flags.is_call) {
                        root_call_after = true;
                        root_end_pos = p + 1;
                        break;
                    }
                }
            }

            // Find dominated blocks `D != root_bid` with same `loop_depth`, reachable via
            // `<= MAX_CLUSTER_BLOCKS` call-free blocks and `<= MAX_CLUSTER_INSTS` insts
            // from `inst_pos` in `root_bid`.
            var dom_targets: [MAX_CLUSTER_BLOCKS]MBlockId = undefined;
            var n_dom_targets: usize = 0;
            const root_tail_insts = root_insts.len - inst_pos;

            if (!root_call_after and root_tail_insts <= MAX_CLUSTER_INSTS) {
                for (rpo) |cand_d| {
                    const d_bi = cand_d.index();
                    if (cand_d == root_bid or vfunc.blocks.items[d_bi].loop_depth != root_depth) continue;
                    const d_rpo = rpo_idx[d_bi];
                    if (d_rpo <= root_rpo or !dominatesRpo(doms, root_rpo, d_rpo)) continue;
                    if (vfunc.blocks.items[d_bi].is_trampoline) continue;

                    // Check if `cand_d` uses `orig_vreg` before any call in `cand_d`.
                    var d_uses: usize = 0;
                    var d_last_use_pos: usize = 0;
                    for (vfunc.blocks.items[d_bi].insts.items, 0..) |diid, dp| {
                        const dinst = vfunc.insts.items[diid.index()];
                        const dr = dinst.operands;
                        var used = false;
                        for (vfunc.operands.items[dr.start .. dr.start + dr.len]) |op| {
                            if (op.kind == .use and op.vreg == orig_vreg) used = true;
                        }
                        if (used) {
                            d_uses += 1;
                            d_last_use_pos = dp;
                        }
                        if (dinst.flags.is_call) break;
                    }
                    if (d_uses == 0) continue;

                    // Verify every path `root_bid ->* cand_d` stays within `MAX_CLUSTER_BLOCKS`,
                    // `MAX_CLUSTER_INSTS`, and has zero calls in intermediate blocks.
                    epoch += 1;
                    vis_mark[d_bi] = epoch;
                    vis_mark[root_bi] = epoch;
                    var sp: usize = 0;
                    bw_stack[sp] = cand_d;
                    sp += 1;
                    var path_blocks: usize = 1; // counts `cand_d` + intermediate blocks
                    var path_insts: usize = root_tail_insts + d_last_use_pos + 1;
                    var path_ok = path_insts <= MAX_CLUSTER_INSTS;

                    while (sp > 0 and path_ok) {
                        sp -= 1;
                        const cur = bw_stack[sp];
                        const ps = pred_data[pred_starts[cur.index()]..pred_starts[cur.index() + 1]];
                        if (ps.len == 0) {
                            path_ok = false;
                            break;
                        }
                        for (ps) |p| {
                            if (p == root_bid) continue;
                            const p_bi = p.index();
                            const p_rpo = rpo_idx[p_bi];
                            if (p_rpo == invalid_rpo or !dominatesRpo(doms, root_rpo, p_rpo)) {
                                path_ok = false;
                                break;
                            }
                            if (blk_has_call[p_bi]) {
                                path_ok = false;
                                break;
                            }
                            if (vis_mark[p_bi] != epoch) {
                                vis_mark[p_bi] = epoch;
                                path_blocks += 1;
                                path_insts += vfunc.blocks.items[p_bi].insts.items.len;
                                if (path_blocks > MAX_CLUSTER_BLOCKS or path_insts > MAX_CLUSTER_INSTS) {
                                    path_ok = false;
                                    break;
                                }
                                bw_stack[sp] = p;
                                sp += 1;
                            }
                        }
                    }

                    if (path_ok and n_dom_targets < MAX_CLUSTER_BLOCKS) {
                        dom_targets[n_dom_targets] = cand_d;
                        n_dom_targets += 1;
                        total_cluster_uses += d_uses;
                    }
                }
            }

            if (total_cluster_uses < 2) continue;

            // Clone `def_inst` right before `inst_pos` in `root_bid` into fresh `v_loc`.
            const def_iid = vreg_const_inst[vi];
            const def_inst = vfunc.insts.items[def_iid.index()];
            const v_loc = try vfunc.addVReg(gpa, .gp, 8);
            const cloned_iid = try vfunc.appendInst(gpa, root_bid, def_inst.arch_op, &.{
                .{ .vreg = v_loc, .kind = .def },
            }, .{
                .flags = .{ .is_remat = true, .is_hoistable = false },
                .payload = def_inst.payload,
            });
            _ = vfunc.blocks.items[root_bi].insts.pop();
            try vfunc.blocks.items[root_bi].insts.insert(gpa, inst_pos, cloned_iid);

            // Rewrite uses in `root_bid`: when cross-block `dom_targets` exist, `root_tail_insts`
            // is already bounded by `MAX_CLUSTER_INSTS`; when intra-block only (`n_dom_targets == 0`),
            // stop at `root_last_in_span_pos + 2` (shifted +1 for `cloned_iid`) so distant uses
            // past `MAX_CLUSTER_INSTS` stay on `orig_vreg` instead of stretching `v_loc`'s live range.
            const raw_end = if (n_dom_targets == 0) root_last_in_span_pos + 2 else root_end_pos + 1;
            const shifted_end = @min(raw_end, vfunc.blocks.items[root_bi].insts.items.len);
            for (vfunc.blocks.items[root_bi].insts.items[inst_pos + 1 .. shifted_end]) |riid| {
                const r = vfunc.insts.items[riid.index()].operands;
                for (vfunc.operands.items[r.start .. r.start + r.len]) |*op| {
                    if (op.kind == .use and op.vreg == orig_vreg) op.vreg = v_loc;
                }
            }
            // Rewrite uses in matched dominated cluster blocks `dom_targets` (up to any call).
            for (dom_targets[0..n_dom_targets]) |dbid| {
                for (vfunc.blocks.items[dbid.index()].insts.items) |diid| {
                    const dinst = vfunc.insts.items[diid.index()];
                    const r = dinst.operands;
                    for (vfunc.operands.items[r.start .. r.start + r.len]) |*op| {
                        if (op.kind == .use and op.vreg == orig_vreg) op.vreg = v_loc;
                    }
                    if (dinst.flags.is_call) break;
                }
            }

            localized_here += 1;
            inst_pos += 1; // skip past the newly inserted `cloned_iid`
        }
    }
}

/// Intra-block CSE for duplicate 0-input single-def `is_hoistable & is_remat` constants
/// (e.g. duplicate 64-bit `movabs` / non-zero FP constants) within `<= 16` instructions of
/// the same call-free span in a basic block.
///
/// Why:
/// - Both x86_64 and AArch64 represent 0-input `is_hoistable & is_remat` materializations
///   (`mov_imm`, `fconst_bits`, `sym_addr`, `sym_uav`, `lea_table_base`) solely via
///   `(arch_op, payload, dst_class, dst_byte_size)`, so matching all four guarantees identical
///   runtime values with zero side effects.
/// - Rewriting ONLY uses within the same call-free `<= 16`-instruction span in `mb` (up to the
///   next call in `mb`, never across calls or into other blocks) guarantees `prev_vr`'s live
///   range is NEVER stretched across a call or distant instructions. When all uses of the
///   duplicate VReg fall inside that span, `eliminateDeadRematDefs` deletes the duplicate def.
fn cseIntraBlockRematConsts(gpa: Allocator, vfunc: *VFunc) Allocator.Error!void {
    const n_vregs = vfunc.vregs.items.len;
    if (n_vregs == 0) return;

    const def_counts = try gpa.alloc(u32, n_vregs);
    defer gpa.free(def_counts);
    @memset(def_counts, 0);
    for (vfunc.blocks.items) |*mb| {
        for (mb.params.items) |vr| def_counts[vr.index()] +|= 1;
        for (mb.insts.items) |iid| {
            for (vfunc.instOperands(iid)) |op| {
                if (op.kind == .def or op.kind == .early_def) def_counts[op.vreg.index()] +|= 1;
            }
        }
    }

    const Seen = struct {
        arch_op: u16,
        payload: u32,
        class: RegClass,
        byte_size: u8,
        vreg: VReg,
        pos: usize,
    };
    var seen: [16]Seen = undefined;

    for (vfunc.blocks.items) |*mb| {
        var n_seen: usize = 0;
        const insts = mb.insts.items;
        for (insts, 0..) |iid, pos| {
            const inst = vfunc.insts.items[iid.index()];
            if (inst.flags.is_call) {
                n_seen = 0;
                continue;
            }
            const ops = vfunc.instOperands(iid);
            if (inst.flags.is_hoistable and inst.flags.is_remat and
                !inst.flags.is_terminator and !inst.flags.is_ret and
                inst.clobbers_gp == 0 and inst.clobbers_fp == 0 and
                ops.len == 1 and ops[0].kind == .def and ops[0].constraint == .any)
            {
                const vr = ops[0].vreg;
                if (def_counts[vr.index()] != 1) continue;
                const info = vfunc.vregInfo(vr);
                var matched: ?struct { vreg: VReg, pos: usize } = null;
                for (seen[0..n_seen]) |s| {
                    if (pos - s.pos <= 16 and s.arch_op == inst.arch_op and s.payload == inst.payload and
                        s.class == info.class and s.byte_size == info.byte_size)
                    {
                        matched = .{ .vreg = s.vreg, .pos = s.pos };
                        break;
                    }
                }
                if (matched) |prev| {
                    // Rewrite ONLY uses of `vr` inside the same call-free span (`<= 16` insts
                    // from `prev.pos` and strictly before any call in `mb`).
                    const max_pos = @min(insts.len, prev.pos + 17);
                    for (insts[pos + 1 .. max_pos]) |uiid| {
                        const uinst = vfunc.insts.items[uiid.index()];
                        const r = uinst.operands;
                        for (vfunc.operands.items[r.start .. r.start + r.len]) |*op| {
                            if (op.kind == .use and op.vreg == vr) op.vreg = prev.vreg;
                        }
                        if (uinst.flags.is_call) break;
                    }
                } else if (n_seen < seen.len) {
                    seen[n_seen] = .{
                        .arch_op = inst.arch_op,
                        .payload = inst.payload,
                        .class = info.class,
                        .byte_size = info.byte_size,
                        .vreg = vr,
                        .pos = pos,
                    };
                    n_seen += 1;
                }
            }
        }
    }
}

/// Sinks pure, single-def `is_remat` 0-input constants (`mov_imm`, `vzero`, `sym_addr`,
/// `sym_uav`, `stack_addr`, etc.) whose ONLY remaining uses (operands + outgoing edge args)
/// all reside in a single strictly dominated, non-loop, non-trampoline block `target_bb`.
///
/// Why: After x86_64 ISel folds immediate operands (`cmp $0`, `test`) into instructions, a
/// constant such as `0` defined in a dominating preheader often has only one remaining VReg use
/// in a later sibling loop's preheader (e.g. PG `ResourceOwnerForget` initializing the cold
/// hash-table probe counter `i = 0`). Leaving `xor %esi, %esi` above the hot inline array loop
/// wastes a GP register across the entire hot loop and can collide with deferred entry-arg
/// registers (`%rsi`), blocking 0-push shrink-wrapping.
///
/// How: Scans all blocks in `vfunc` to collect per-VReg single-block use targets (marking
/// multi-block uses with a sentinel). Any eligible constant defined in `def_bb` whose unique
/// user block `target_bb` is reachable, strictly dominated by `def_bb`, not inside any natural
/// loop, and not a trampoline is moved to index `0` of `target_bb` (always after `params` and
/// before all instructions and edge args in `target_bb`, since `target_bb != bb0`).
fn sinkRematConstants(
    gpa: Allocator,
    vfunc: *VFunc,
    rpo: []const MBlockId,
    rpo_idx: []const u32,
    doms: []const u32,
    loops: anytype,
) Allocator.Error!void {
    const num_blocks = vfunc.blocks.items.len;
    const n_vregs = vfunc.vregs.items.len;
    if (n_vregs == 0 or num_blocks < 2) return;

    const in_any_loop = try gpa.alloc(bool, num_blocks);
    defer gpa.free(in_any_loop);
    @memset(in_any_loop, false);
    for (loops.items) |*l| {
        for (l.blocks.items) |bid| in_any_loop[bid.index()] = true;
    }

    const no_use: u32 = std.math.maxInt(u32);
    const multi_use: u32 = std.math.maxInt(u32) - 1;

    const def_counts = try gpa.alloc(u32, n_vregs);
    defer gpa.free(def_counts);
    @memset(def_counts, 0);

    const unique_use_blk = try gpa.alloc(u32, n_vregs);
    defer gpa.free(unique_use_blk);
    @memset(unique_use_blk, no_use);

    const recordUse = struct {
        fn f(arr: []u32, v_idx: u32, blk_idx: u32, empty_v: u32, multi_v: u32) void {
            const cur = arr[v_idx];
            if (cur == empty_v) {
                arr[v_idx] = blk_idx;
            } else if (cur != blk_idx) {
                arr[v_idx] = multi_v;
            }
        }
    }.f;

    for (vfunc.blocks.items, 0..) |*mb, bi| {
        const b32: u32 = @intCast(bi);
        for (mb.params.items) |vr| def_counts[vr.index()] +|= 1;
        for (mb.insts.items) |iid| {
            for (vfunc.instOperands(iid)) |op| {
                switch (op.kind) {
                    .use => recordUse(unique_use_blk, op.vreg.index(), b32, no_use, multi_use),
                    .def, .early_def => def_counts[op.vreg.index()] +|= 1,
                }
            }
        }
        for (mb.succs.items) |edge| {
            for (vfunc.edgeArgs(edge)) |vr| {
                recordUse(unique_use_blk, vr.index(), b32, no_use, multi_use);
            }
        }
    }

    for (rpo) |def_bid| {
        const def_bi = def_bid.index();
        const def_rpo = rpo_idx[def_bi];
        const mb = &vfunc.blocks.items[def_bi];
        var w: usize = 0;
        for (mb.insts.items) |iid| {
            const inst = vfunc.insts.items[iid.index()];
            const ops = vfunc.instOperands(iid);
            var sunk = false;
            if (inst.flags.is_remat and
                !inst.flags.is_call and !inst.flags.is_terminator and !inst.flags.is_ret and
                inst.clobbers_gp == 0 and inst.clobbers_fp == 0 and
                ops.len == 1 and ops[0].kind == .def and ops[0].constraint == .any)
            {
                const vi = ops[0].vreg.index();
                const tgt_bi = unique_use_blk[vi];
                if (def_counts[vi] == 1 and tgt_bi != no_use and tgt_bi != multi_use and tgt_bi != def_bi and tgt_bi != 0) {
                    const tgt_rpo = rpo_idx[tgt_bi];
                    if (tgt_rpo != invalid_rpo and
                        !in_any_loop[tgt_bi] and
                        !vfunc.blocks.items[tgt_bi].is_trampoline and
                        dominatesRpo(doms, def_rpo, tgt_rpo))
                    {
                        try vfunc.blocks.items[tgt_bi].insts.insert(gpa, 0, iid);
                        sunk = true;
                    }
                }
            }
            if (!sunk) {
                mb.insts.items[w] = iid;
                w += 1;
            }
        }
        mb.insts.items.len = w;
    }
}

/// Deletes pure, single-def `is_remat` virtual instructions whose defined VReg has zero
/// remaining uses across all blocks (operands and outgoing edge arguments).
///
/// Why: Step 6 constant localization rewrites all loop uses of a 64-bit `mov_imm` (`movabs`)
/// to a fresh preheader clone (`v_loc`), leaving the original `movabs` in the entry/guard block
/// with 0 uses (which RA previously assigned to `%rax`, emitting 3 consecutive dead `movabs`
/// overwriting `%rax` in PG `ResourceOwnerEnlarge`). Likewise, `isel` fusions such as
/// `rep_stosq_zero` can leave a 0-use `mov_imm(0)` (`xor %eax, %eax`) before `regalloc`.
///
/// How: Counts all `.use` operands and `edge_args` plus all `.def`/`.early_def`/param defs
/// across every block in `vfunc`, then compacts out any single-def `is_remat` VInst with
/// `use_count == 0`, `def_count == 1`, zero clobbers, and no call/terminator/ret flags.
fn eliminateDeadRematDefs(gpa: Allocator, vfunc: *VFunc) Allocator.Error!void {
    const n_vregs = vfunc.vregs.items.len;
    if (n_vregs == 0) return;

    const use_counts = try gpa.alloc(u32, n_vregs);
    defer gpa.free(use_counts);
    @memset(use_counts, 0);

    const def_counts = try gpa.alloc(u32, n_vregs);
    defer gpa.free(def_counts);
    @memset(def_counts, 0);

    for (vfunc.blocks.items) |*mb| {
        for (mb.params.items) |vr| def_counts[vr.index()] +|= 1;
        for (mb.insts.items) |iid| {
            for (vfunc.instOperands(iid)) |op| {
                switch (op.kind) {
                    .use => use_counts[op.vreg.index()] +|= 1,
                    .def, .early_def => def_counts[op.vreg.index()] +|= 1,
                }
            }
        }
        for (mb.succs.items) |edge| {
            for (vfunc.edgeArgs(edge)) |vr| use_counts[vr.index()] +|= 1;
        }
    }

    for (vfunc.blocks.items) |*mb| {
        var w: usize = 0;
        for (mb.insts.items) |iid| {
            const inst = vfunc.insts.items[iid.index()];
            const ops = vfunc.instOperands(iid);
            const is_dead_remat = inst.flags.is_remat and
                !inst.flags.is_call and
                !inst.flags.is_terminator and
                !inst.flags.is_ret and
                inst.clobbers_gp == 0 and
                inst.clobbers_fp == 0 and
                ops.len == 1 and
                ops[0].kind == .def and
                ops[0].constraint == .any and
                use_counts[ops[0].vreg.index()] == 0 and
                def_counts[ops[0].vreg.index()] == 1;
            if (!is_dead_remat) {
                mb.insts.items[w] = iid;
                w += 1;
            }
        }
        mb.insts.items.len = w;
    }
}

fn insertBeforeTerminators(gpa: Allocator, vfunc: *VFunc, pre_bb: MBlockId, iid: VInstId) Allocator.Error!void {
    const insts = &vfunc.blocks.items[pre_bb.index()].insts;
    var insert_pos: usize = insts.items.len;
    while (insert_pos > 0) {
        const prev = &vfunc.insts.items[insts.items[insert_pos - 1].index()];
        if (!prev.flags.is_terminator) break;
        insert_pos -= 1;
    }
    try insts.insert(gpa, insert_pos, iid);
}

fn intersectDom(doms: []const u32, b1_in: u32, b2_in: u32) u32 {
    var f1 = b1_in;
    var f2 = b2_in;
    while (f1 != f2) {
        while (f1 > f2) f1 = doms[f1];
        while (f2 > f1) f2 = doms[f2];
    }
    return f1;
}

fn dominatesRpo(doms: []const u32, a: u32, b_in: u32) bool {
    var cur = b_in;
    while (cur > a) {
        const next = doms[cur];
        if (next == invalid_rpo or next == cur) return false;
        cur = next;
    }
    return cur == a;
}
