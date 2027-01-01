//! Target-independent loop CFG transformations for ZestSSA:
//! - `runLoopUnswitch`: SSA-sound loop unswitching on loop-invariant `br_if` conditions.
//! - `rotateLoops`: top-tested to bottom-tested loop rotation (eliminating one unconditional
//!   backedge branch per iteration and exposing guarded preheader conditions).
//! - `unrollCountedLoops` (+ `tryUnrollEarlyExit2BlockLoop`): counted-loop and small
//!   early-exit 2-block loop unrolling.

const std = @import("std");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;

const ir = @import("ir.zig");
const cfg_mod = @import("cfg.zig");
const alias_mod = @import("alias.zig");
const simplify_cfg = @import("simplify_cfg.zig");
const licm = @import("licm.zig");

const Func = ir.Func;
const Inst = ir.Inst;
const InstId = ir.InstId;
const BlockId = ir.BlockId;
const Opcode = ir.Opcode;
const ScalarType = ir.ScalarType;
const ExtraRange = ir.ExtraRange;
const Cfg = cfg_mod.Cfg;
const LoopId = cfg_mod.LoopId;

/// Unswitches loops containing a loop-invariant `br_if` condition (e.g. `map.size == 0`,
/// `map.metadata == null`, `len >= 4`). Strictly verifies that no loop-defined value is used
/// directly outside the loop (LCSSA check), guaranteeing 100% SSA dominance preservation!
pub fn runLoopUnswitch(
    gpa: Allocator,
    func: *Func,
    cfg: *const Cfg,
    stats: *licm.Stats,
) Allocator.Error!bool {
    const num_blocks = func.blocks.items.len;
    const num_insts = func.insts.items.len;

    const in_loop_blk = try gpa.alloc(bool, num_blocks);
    defer gpa.free(in_loop_blk);
    const in_loop_def = try gpa.alloc(bool, num_insts);
    defer gpa.free(in_loop_def);

    var any_unswitched = false;
    var unswitch_count: u32 = 0;

    // Scan innermost-first; stop after 1 unswitch per call (caller recomputes CFG if needed)
    // or up to 2 total on independent loops.
    var li: usize = cfg.loops.len;
    while (li > 0 and unswitch_count < 1) {
        li -= 1;
        const loop = &cfg.loops[li];
        const lblocks = cfg.loopBlocks(LoopId.fromIndex(@intCast(li)));
        if (lblocks.len == 0 or lblocks.len > 20) continue;

        var total_insts: usize = 0;
        for (lblocks) |bid| total_insts += func.blockConst(bid).insts.items.len;
        if (total_insts > 200) continue;

        @memset(in_loop_blk, false);
        @memset(in_loop_def, false);
        var has_sync_barrier = false;
        for (lblocks) |bid| {
            in_loop_blk[bid.index()] = true;
            const blk = func.blockConst(bid);
            for (blk.params.items) |pid| in_loop_def[pid.index()] = true;
            for (blk.insts.items) |iid| {
                in_loop_def[iid.index()] = true;
                const op = func.instConst(iid).op;
                // Block unswitching on any non-call barrier op (GPU sync/collectives, atomics,
                // fences, context capture, `.tls_addr`); regular CPU calls remain unswitchable.
                if (op.traits().mem_effect == .barrier and op != .call and op != .call_indirect and op != .call_ret2) {
                    has_sync_barrier = true;
                }
            }
        }
        // Duplicating GPU barriers, subgroup collectives, atomics, fences, or `.tls_addr`
        // thunks across unswitched loop clones breaks SIMT convergence and barrier identity.
        if (has_sync_barrier) continue;

        // Require dedicated `.jmp` preheader (1 external pred to `loop.header`, no external edges to other loop blocks).
        const hdr = loop.header;
        if (hdr.index() == 0) continue;
        var pre_bb: BlockId = .none;
        var ext_preds: usize = 0;
        for (cfg.preds(hdr)) |p| {
            if (!in_loop_blk[p.index()]) {
                pre_bb = p;
                ext_preds += 1;
            }
        }
        if (ext_preds != 1) continue;
        const pre_term_id = func.blockConst(pre_bb).terminator() orelse continue;
        const pre_term = func.instConst(pre_term_id);
        if (pre_term.op != .jmp or pre_term.data.jmp.target != hdr) continue;

        // Verify single-entry (no non-header loop block has an external predecessor).
        var single_entry = true;
        for (lblocks) |bid| {
            if (bid == hdr) continue;
            for (cfg.preds(bid)) |p| {
                if (!in_loop_blk[p.index()]) {
                    single_entry = false;
                    break;
                }
            }
            if (!single_entry) break;
        }
        if (!single_entry) continue;

        // Check LCSSA: find any in-loop defs used outside the loop.
        // If any escape, we can still insert LCSSA block params on demand when the loop
        // has a single dedicated exit block `exit_bb` (all preds inside the loop, no br_table)
        // that dominates every outside-loop use and whose preds are all dominated by each def.
        var escaped_vals: std.ArrayListUnmanaged(InstId) = .empty;
        defer escaped_vals.deinit(gpa);
        var exit_bb: BlockId = .none;
        var can_lcssa = true;
        {
            const LcssaCollect = struct {
                gpa: Allocator,
                in_loop_def: []const bool,
                escaped: *std.ArrayListUnmanaged(InstId),
                use_bb: BlockId = .none,
                exit_bb: BlockId = .none,
                cfg: *const Cfg,
                ok: bool = true,
                fn visit(c: *@This(), op_id: InstId) Allocator.Error!void {
                    if (!c.ok) return;
                    if (op_id != .none and op_id.index() < c.in_loop_def.len and c.in_loop_def[op_id.index()]) {
                        if (c.exit_bb == .none or !c.cfg.dominates(c.exit_bb, c.use_bb)) {
                            c.ok = false;
                            return;
                        }
                        for (c.escaped.items) |ev| {
                            if (ev == op_id) return;
                        }
                        if (c.escaped.items.len >= 16) {
                            c.ok = false;
                            return;
                        }
                        try c.escaped.append(c.gpa, op_id);
                    }
                }
            };

            // Identify single exit block (if any).
            var exit_count: usize = 0;
            for (cfg.rpo) |s| {
                if (in_loop_blk[s.index()]) continue;
                var has_loop_pred = false;
                for (cfg.preds(s)) |p| {
                    if (in_loop_blk[p.index()]) {
                        has_loop_pred = true;
                        break;
                    }
                }
                if (has_loop_pred) {
                    if (exit_bb == .none) {
                        exit_bb = s;
                        exit_count = 1;
                    } else if (exit_bb != s) {
                        exit_count += 1;
                    }
                }
            }
            if (exit_count != 1 or exit_bb.index() == 0) {
                exit_bb = .none;
            } else {
                // Verify all predecessors of `exit_bb` are inside the loop and none is `.br_table`.
                for (cfg.preds(exit_bb)) |p| {
                    if (!in_loop_blk[p.index()]) {
                        exit_bb = .none;
                        break;
                    }
                    const pt_id = func.blockConst(p).terminator() orelse {
                        exit_bb = .none;
                        break;
                    };
                    const pt_op = func.instConst(pt_id).op;
                    if (pt_op != .jmp and pt_op != .br_if) {
                        exit_bb = .none;
                        break;
                    }
                }
            }

            var lc: LcssaCollect = .{
                .gpa = gpa,
                .in_loop_def = in_loop_def,
                .escaped = &escaped_vals,
                .exit_bb = exit_bb,
                .cfg = cfg,
            };
            for (cfg.rpo) |bid| {
                if (in_loop_blk[bid.index()]) continue;
                lc.use_bb = bid;
                for (func.blockConst(bid).insts.items) |iid| {
                    try func.forEachOperand(func.instConst(iid), &lc, Allocator.Error, LcssaCollect.visit);
                    if (!lc.ok) break;
                }
                if (!lc.ok) break;
            }
            if (!lc.ok) {
                can_lcssa = false;
            } else if (escaped_vals.items.len > 0) {
                // Verify every escaping def dominates every predecessor of `exit_bb`.
                for (escaped_vals.items) |ev| {
                    const def_bb = func.instConst(ev).block;
                    if (def_bb == .none) {
                        can_lcssa = false;
                        break;
                    }
                    for (cfg.preds(exit_bb)) |p| {
                        if (!cfg.dominates(def_bb, p)) {
                            can_lcssa = false;
                            break;
                        }
                    }
                    if (!can_lcssa) break;
                }
            }
        }
        if (!can_lcssa) continue;

        // Find a loop-invariant `br_if` condition inside `loop`!
        var inv_cond: InstId = .none;
        for (lblocks) |bid| {
            const term_id = func.blockConst(bid).terminator() orelse continue;
            const term = func.instConst(term_id);
            if (term.op == .br_if) {
                const br = func.getBrIf(term.data.br_if.payload);
                const c = term.data.br_if.cond;
                if (br.then_bb != br.else_bb and !in_loop_def[c.index()] and func.instConst(c).op != .iconst) {
                    inv_cond = c;
                    break;
                }
            }
        }
        if (inv_cond == .none) continue;

        // Insert on-demand LCSSA block params on `exit_bb` for any escaping in-loop defs!
        if (escaped_vals.items.len > 0) {
            const lcssa_map = try gpa.alloc(InstId, num_insts);
            defer gpa.free(lcssa_map);
            @memset(lcssa_map, .none);

            for (escaped_vals.items) |ev| {
                const p_exit = try func.addBlockParam(gpa, exit_bb, func.instConst(ev).ty);
                lcssa_map[ev.index()] = p_exit;
            }
            for (cfg.rpo) |bid| {
                if (in_loop_blk[bid.index()]) continue;
                for (func.blockConst(bid).insts.items) |iid| {
                    simplify_cfg.rewriteOperands(func, iid, lcssa_map);
                }
            }
            var edge_buf: std.ArrayListUnmanaged(InstId) = .empty;
            defer edge_buf.deinit(gpa);
            const exit_preds = cfg.preds(exit_bb);
            for (exit_preds, 0..) |p, pi| {
                var dup_pred = false;
                for (exit_preds[0..pi]) |prev| {
                    if (prev == p) {
                        dup_pred = true;
                        break;
                    }
                }
                if (dup_pred) continue;
                const pt_id = func.blockConst(p).terminator().?;
                const pt = func.instConst(pt_id);
                switch (pt.op) {
                    .jmp => {
                        edge_buf.clearRetainingCapacity();
                        try edge_buf.appendSlice(gpa, func.extraInsts(pt.data.jmp.args));
                        try edge_buf.appendSlice(gpa, escaped_vals.items);
                        const new_range = try func.addInstList(gpa, edge_buf.items);
                        func.instPtr(pt_id).data.jmp.args = new_range;
                    },
                    .br_if => {
                        const payload = pt.data.br_if.payload;
                        const br = func.getBrIf(payload);
                        if (br.then_bb == exit_bb) {
                            edge_buf.clearRetainingCapacity();
                            try edge_buf.appendSlice(gpa, func.extraInsts(br.then_args));
                            try edge_buf.appendSlice(gpa, escaped_vals.items);
                            const new_range = try func.addInstList(gpa, edge_buf.items);
                            func.extra.items[payload + 1] = new_range.start;
                            func.extra.items[payload + 2] = new_range.len;
                        }
                        if (br.else_bb == exit_bb) {
                            edge_buf.clearRetainingCapacity();
                            try edge_buf.appendSlice(gpa, func.extraInsts(br.else_args));
                            try edge_buf.appendSlice(gpa, escaped_vals.items);
                            const new_range = try func.addInstList(gpa, edge_buf.items);
                            func.extra.items[payload + 4] = new_range.start;
                            func.extra.items[payload + 5] = new_range.len;
                        }
                    },
                    else => unreachable,
                }
            }
        }

        // Clone `loop` into `L_false`; specialize original `loop` for `inv_cond = 1` and clone for `inv_cond = 0`!
        const block_map = try gpa.alloc(BlockId, num_blocks);
        defer gpa.free(block_map);
        @memset(block_map, .none);

        const inst_map = try gpa.alloc(InstId, num_insts);
        defer gpa.free(inst_map);
        @memset(inst_map, .none);

        // 1. Allocate cloned blocks & cloned block params.
        for (lblocks) |old_bb| {
            const new_bb = try func.addBlock(gpa);
            block_map[old_bb.index()] = new_bb;
            const param_count = func.blockConst(old_bb).params.items.len;
            for (0..param_count) |pi| {
                const old_pid = func.blockConst(old_bb).params.items[pi];
                const pty = func.instConst(old_pid).ty;
                const new_pid = try func.addBlockParam(gpa, new_bb, pty);
                inst_map[old_pid.index()] = new_pid;
            }
        }

        // 2. Pre-allocate cloned inst slots for every instruction in `lblocks` so forward/self refs map cleanly.
        const mapInst = struct {
            fn f(im: []const InstId, id: InstId) InstId {
                if (id == .none or id.index() >= im.len) return id;
                return if (im[id.index()] != .none) im[id.index()] else id;
            }
        }.f;
        const mapBlock = struct {
            fn f(bm: []const BlockId, b: BlockId) BlockId {
                if (b == .none or b.index() >= bm.len) return b;
                return if (bm[b.index()] != .none) bm[b.index()] else b;
            }
        }.f;

        for (lblocks) |old_bb| {
            const new_bb = block_map[old_bb.index()];
            const inst_count = func.blockConst(old_bb).insts.items.len;
            for (0..inst_count) |ii| {
                const old_iid = func.blockConst(old_bb).insts.items[ii];
                const old_inst = func.instConst(old_iid).*;
                const new_iid = try func.appendInst(gpa, new_bb, old_inst.op, old_inst.ty, old_inst.data);
                inst_map[old_iid.index()] = new_iid;
            }
        }

        // Create constant 1 (for original loop = true branch) and 0 (for cloned loop = false branch) in `pre_bb`.
        const c_true = try func.appendInst(gpa, pre_bb, .iconst, .i1, .{ .imm64 = 1 });
        _ = func.blockPtr(pre_bb).insts.pop();
        try licm.insertBeforeTerminator(gpa, func, pre_bb, c_true);

        const c_false = try func.appendInst(gpa, pre_bb, .iconst, .i1, .{ .imm64 = 0 });
        _ = func.blockPtr(pre_bb).insts.pop();
        try licm.insertBeforeTerminator(gpa, func, pre_bb, c_false);

        // 3. Rewrite all operands, extra lists, and block targets in the cloned loop,
        //    and replace `inv_cond` -> `c_false` in clone, `inv_cond` -> `c_true` in original!
        var tmp_args: std.ArrayListUnmanaged(InstId) = .empty;
        defer tmp_args.deinit(gpa);

        for (lblocks) |old_bb| {
            const new_bb = block_map[old_bb.index()];
            const inst_count = func.blockConst(old_bb).insts.items.len;
            for (0..inst_count) |ii| {
                const old_iid = func.blockConst(old_bb).insts.items[ii];
                const new_iid = func.blockConst(new_bb).insts.items[ii];

                // Specialize `br_if inv_cond` and `select inv_cond` in original loop to `c_true`.
                const old_op = func.instConst(old_iid).op;
                if (old_op == .br_if and func.instConst(old_iid).data.br_if.cond == inv_cond) {
                    func.instPtr(old_iid).data.br_if.cond = c_true;
                } else if (old_op == .select and func.instConst(old_iid).data.select.cond == inv_cond) {
                    func.instPtr(old_iid).data.select.cond = c_true;
                }

                try remapClonedInst(gpa, func, new_iid, inst_map, block_map, mapInst, mapBlock, inv_cond, c_false, &tmp_args);
            }
        }

        // 4. Replace `pre_bb`'s `jmp hdr(args)` with `br_if inv_cond, hdr(args), new_hdr(args)`!
        const orig_args_copy = try gpa.dupe(InstId, func.extraInsts(func.instConst(pre_term_id).data.jmp.args));
        defer gpa.free(orig_args_copy);
        const new_hdr = block_map[hdr.index()];

        // Pop old `jmp` and append `br_if`.
        _ = func.blockPtr(pre_bb).insts.pop();
        func.instPtr(pre_term_id).block = .none;
        _ = try func.addBrIf(gpa, pre_bb, inv_cond, hdr, orig_args_copy, new_hdr, orig_args_copy);

        stats.loops_unswitched += 1;
        unswitch_count += 1;
        any_unswitched = true;
    }

    return any_unswitched;
}

fn remapClonedInst(
    gpa: Allocator,
    func: *Func,
    new_iid: InstId,
    inst_map: []const InstId,
    block_map: []const BlockId,
    comptime mapInst: fn ([]const InstId, InstId) InstId,
    comptime mapBlock: fn ([]const BlockId, BlockId) BlockId,
    inv_cond: InstId,
    c_false: InstId,
    tmp_args: *std.ArrayListUnmanaged(InstId),
) Allocator.Error!void {
    const op = func.instConst(new_iid).op;
    switch (op) {
        // Extra-pool and block-target opcodes allocate fresh `func.extra` slices so the
        // cloned loop never aliases the original loop's operand lists or branch payloads.
        .gpu_mma => {
            const old_range = func.instConst(new_iid).data.gpu_mma.args;
            const new_range = try cloneMappedList(gpa, func, old_range, inst_map, mapInst, tmp_args);
            func.instPtr(new_iid).data.gpu_mma.args = new_range;
        },
        .call, .call_indirect => {
            const old_range = func.instConst(new_iid).data.call.args;
            const new_range = try cloneMappedList(gpa, func, old_range, inst_map, mapInst, tmp_args);
            func.instPtr(new_iid).data.call.args = new_range;
        },
        .jmp => {
            const old_jmp = func.instConst(new_iid).data.jmp;
            const new_args = try cloneMappedList(gpa, func, old_jmp.args, inst_map, mapInst, tmp_args);
            func.instPtr(new_iid).data.jmp = .{
                .target = mapBlock(block_map, old_jmp.target),
                .args = new_args,
            };
        },
        .br_if => {
            const old_cond = func.instConst(new_iid).data.br_if.cond;
            const old_br = func.getBrIf(func.instConst(new_iid).data.br_if.payload);
            const new_then_args = try cloneMappedList(gpa, func, old_br.then_args, inst_map, mapInst, tmp_args);
            const new_else_args = try cloneMappedList(gpa, func, old_br.else_args, inst_map, mapInst, tmp_args);
            const new_payload: u32 = @intCast(func.extra.items.len);
            try func.extra.appendSlice(gpa, &.{
                @backingInt(mapBlock(block_map, old_br.then_bb)),
                new_then_args.start,
                new_then_args.len,
                @backingInt(mapBlock(block_map, old_br.else_bb)),
                new_else_args.start,
                new_else_args.len,
            });
            func.instPtr(new_iid).data.br_if = .{
                .cond = if (old_cond == inv_cond) c_false else mapInst(inst_map, old_cond),
                .payload = new_payload,
            };
        },
        .br_table => {
            const old_val = func.instConst(new_iid).data.br_table.val;
            const view = func.getBrTable(func.instConst(new_iid).data.br_table.payload);
            const def_args = try cloneMappedList(gpa, func, view.default_args, inst_map, mapInst, tmp_args);
            var cases_out: std.ArrayListUnmanaged(ir.SwitchCase) = .empty;
            defer cases_out.deinit(gpa);
            for (0..view.case_count) |ci| {
                const c = view.caseAt(func, @intCast(ci));
                const c_args = try cloneMappedList(gpa, func, c.args, inst_map, mapInst, tmp_args);
                try cases_out.append(gpa, .{
                    .lo = c.lo,
                    .hi = c.hi,
                    .target = mapBlock(block_map, c.target),
                    .args = c_args,
                });
            }
            const new_payload: u32 = @intCast(func.extra.items.len);
            try func.extra.ensureUnusedCapacity(gpa, 4 + cases_out.items.len * 7);
            func.extra.appendSliceAssumeCapacity(&.{
                @backingInt(mapBlock(block_map, view.default_bb)),
                def_args.start,
                def_args.len,
                @intCast(cases_out.items.len),
            });
            for (cases_out.items) |c| {
                func.extra.appendSliceAssumeCapacity(&.{
                    @truncate(c.lo),
                    @truncate(c.lo >> 32),
                    @truncate(c.hi),
                    @truncate(c.hi >> 32),
                    @backingInt(c.target),
                    c.args.start,
                    c.args.len,
                });
            }
            func.instPtr(new_iid).data.br_table = .{
                .val = mapInst(inst_map, old_val),
                .payload = new_payload,
            };
        },
        .ret => {
            const old_vals = func.instConst(new_iid).data.ret.vals;
            const new_vals = try cloneMappedList(gpa, func, old_vals, inst_map, mapInst, tmp_args);
            func.instPtr(new_iid).data.ret.vals = new_vals;
        },
        .select => {
            const p = func.instPtr(new_iid);
            p.data.select.cond = if (p.data.select.cond == inv_cond) c_false else mapInst(inst_map, p.data.select.cond);
            p.data.select.t = mapInst(inst_map, p.data.select.t);
            p.data.select.f = mapInst(inst_map, p.data.select.f);
        },
        else => {
            func.remapOperands(func.instPtr(new_iid), inst_map, mapInst);
        },
    }
}

fn cloneMappedList(
    gpa: Allocator,
    func: *Func,
    range: ExtraRange,
    inst_map: []const InstId,
    comptime mapInst: fn ([]const InstId, InstId) InstId,
    tmp: *std.ArrayListUnmanaged(InstId),
) Allocator.Error!ExtraRange {
    if (range.len == 0) return .empty;
    tmp.clearRetainingCapacity();
    try tmp.ensureTotalCapacity(gpa, range.len);
    for (func.extraInsts(range)) |id| {
        tmp.appendAssumeCapacity(mapInst(inst_map, id));
    }
    return func.addInstList(gpa, tmp.items);
}

/// Returns true iff `inst` is safe to duplicate from a loop header into both the
/// loop preheader and the loop latch during bottom-tested loop rotation.
/// Pure ops and non-volatile/non-atomic loads are safe because the rotated guard
/// executes on the exact same dynamic paths as the original header test (preheader
/// before iteration 0; latch before iteration k+1), never hoisting a load past a
/// dominating bounds check.
fn isSafeToDuplicateInHeader(inst: *const Inst) bool {
    return switch (inst.op) {
        .block_param,
        .call_arg_addr,
        .ret_addr,
        .a64_xpaclri,
        .gpu_builtin,
        .gpu_push_const,
        .gpu_shared_ptr,
        .gpu_mma_extract,
        .gpu_ldmatrix_extract,
        => false,
        // Safe to duplicate on the exact same dynamic execution paths (preheader / latch).
        .float_to_int_s, .float_to_int_u => true,
        .load, .vload_ext => inst.memEffect() == .read,
        else => blk: {
            const t = inst.op.traits();
            break :blk t.mem_effect == .none and !t.may_trap and !t.is_terminator;
        },
    };
}

fn lookupSmallMap(keys: []const InstId, vals: []const InstId, id: InstId) InstId {
    for (keys, vals) |k, v| {
        if (k == id) return v;
    }
    return id;
}

/// Clones `hdr`'s non-terminator instructions and terminating `br_if` into `dst`
/// (replacing `dst`'s terminating `jmp hdr(edge_args)`).
///
/// Maps `hdr`'s block parameters to `edge_args`, appends cloned instructions to `dst`,
/// and builds the rotated `Body` and `Exit` argument lists (original edge args plus
/// any header-defined values promoted to `Body`/`Exit` block params).
fn cloneHeaderTestInto(
    gpa: Allocator,
    func: *Func,
    dst: BlockId,
    hdr_params: []const InstId,
    hdr_non_term: []const InstId,
    hdr_cond: InstId,
    body_bb: BlockId,
    exit_bb: BlockId,
    body_is_then: bool,
    orig_body_args: []const InstId,
    orig_exit_args: []const InstId,
    edge_args: []const InstId,
    hdr_defs: []const InstId,
    needs_body_param: []const bool,
    needs_exit_param: []const bool,
    tmp_body_args: *std.ArrayListUnmanaged(InstId),
    tmp_exit_args: *std.ArrayListUnmanaged(InstId),
) Allocator.Error!void {
    assert(hdr_params.len == edge_args.len);
    var map_keys: [32]InstId = undefined;
    var map_vals: [32]InstId = undefined;
    var map_len: usize = 0;

    for (hdr_params, edge_args) |pid, arg| {
        map_keys[map_len] = pid;
        map_vals[map_len] = arg;
        map_len += 1;
    }

    // Remove `dst`'s terminating `jmp hdr(...)`.
    const old_jmp_id = func.blockPtr(dst).insts.pop().?;
    func.instPtr(old_jmp_id).block = .none;

    const SmallMap = struct {
        keys: []const InstId,
        vals: []const InstId,
        fn map(m: @This(), id: InstId) InstId {
            return lookupSmallMap(m.keys, m.vals, id);
        }
    };

    // Clone each header instruction into `dst` with remapped operands.
    for (hdr_non_term) |hid| {
        const orig = func.instConst(hid).*;
        const new_id = try func.appendInst(gpa, dst, orig.op, orig.ty, orig.data);
        func.remapOperands(
            func.instPtr(new_id),
            SmallMap{ .keys = map_keys[0..map_len], .vals = map_vals[0..map_len] },
            SmallMap.map,
        );
        map_keys[map_len] = hid;
        map_vals[map_len] = new_id;
        map_len += 1;
    }

    tmp_body_args.clearRetainingCapacity();
    for (orig_body_args) |a| {
        try tmp_body_args.append(gpa, lookupSmallMap(map_keys[0..map_len], map_vals[0..map_len], a));
    }
    for (hdr_defs, 0..) |def_id, di| {
        if (needs_body_param[di]) {
            try tmp_body_args.append(gpa, lookupSmallMap(map_keys[0..map_len], map_vals[0..map_len], def_id));
        }
    }

    tmp_exit_args.clearRetainingCapacity();
    for (orig_exit_args) |a| {
        try tmp_exit_args.append(gpa, lookupSmallMap(map_keys[0..map_len], map_vals[0..map_len], a));
    }
    for (hdr_defs, 0..) |def_id, di| {
        if (needs_exit_param[di]) {
            try tmp_exit_args.append(gpa, lookupSmallMap(map_keys[0..map_len], map_vals[0..map_len], def_id));
        }
    }

    const mapped_cond = lookupSmallMap(map_keys[0..map_len], map_vals[0..map_len], hdr_cond);
    if (body_is_then) {
        _ = try func.addBrIf(gpa, dst, mapped_cond, body_bb, tmp_body_args.items, exit_bb, tmp_exit_args.items);
    } else {
        _ = try func.addBrIf(gpa, dst, mapped_cond, exit_bb, tmp_exit_args.items, body_bb, tmp_body_args.items);
    }
}

/// Bottom-tested Loop Rotation pass (run after `licm` and `vec_loop`, before `sinkPureInsts`).
///
/// Transforms top-tested single-latch natural loops (`cmp; jcc exit; body; jmp header`)
/// into bottom-tested loops (`preheader guard -> body; cmp; jcc body`) with a single
/// conditional backedge and zero unconditional `jmp` inside the loop.
///
/// Safety invariants:
/// - Only rotates single-latch natural loops with a dedicated single preheader `P -> H`,
///   a small header (`<= 8` non-terminator insts, total header defs `<= 32`), and a
///   single-predecessor loop body `Body`.
/// - Only duplicates pure ops and non-volatile/non-atomic loads (`isSafeToDuplicateInHeader`).
/// - Preserves strict SSA dominance: header-defined values used inside `L \ {H}` or
///   blocks dominated by `Body` become block parameters of `Body`; values used in blocks
///   dominated by a single-pred `Exit` become block parameters of `Exit`. Any other
///   escaping header use causes the loop to be skipped cleanly.
pub fn rotateLoops(gpa: Allocator, func: *Func, cfg_ptr: *Cfg) Allocator.Error!u32 {
    var total_rotated: u32 = 0;

    var init_args_buf: std.ArrayListUnmanaged(InstId) = .empty;
    defer init_args_buf.deinit(gpa);
    var next_args_buf: std.ArrayListUnmanaged(InstId) = .empty;
    defer next_args_buf.deinit(gpa);
    var orig_body_args_buf: std.ArrayListUnmanaged(InstId) = .empty;
    defer orig_body_args_buf.deinit(gpa);
    var orig_exit_args_buf: std.ArrayListUnmanaged(InstId) = .empty;
    defer orig_exit_args_buf.deinit(gpa);
    var hdr_params_buf: std.ArrayListUnmanaged(InstId) = .empty;
    defer hdr_params_buf.deinit(gpa);
    var hdr_insts_buf: std.ArrayListUnmanaged(InstId) = .empty;
    defer hdr_insts_buf.deinit(gpa);
    var tmp_body_args: std.ArrayListUnmanaged(InstId) = .empty;
    defer tmp_body_args.deinit(gpa);
    var tmp_exit_args: std.ArrayListUnmanaged(InstId) = .empty;
    defer tmp_exit_args.deinit(gpa);

    const max_rounds: usize = @min(@max(func.blocks.items.len, 8), 64);
    var round: usize = 0;
    while (round < max_rounds) : (round += 1) {
        const cfg = cfg_ptr;
        if (cfg.is_irreducible or cfg.loops.len == 0) break;

        const num_blocks = func.blocks.items.len;
        const touched = try gpa.alloc(bool, num_blocks);
        defer gpa.free(touched);
        @memset(touched, false);

        const in_loop = try gpa.alloc(bool, num_blocks);
        defer gpa.free(in_loop);

        var round_rotated: u32 = 0;
        for (cfg.loops, 0..) |loop, li| {
            const lid = cfg_mod.LoopId.fromIndex(@intCast(li));
            const hdr = loop.header;
            if (hdr.index() == 0) continue;
            if (touched[hdr.index()]) continue;

            // Support single- and multi-latch natural loops (`1 <= latches.len <= 8`),
            // e.g. string/lexer inner loops with separate normal & escape backedges.
            const latches = cfg.loopLatches(lid);
            if (latches.len == 0 or latches.len > 8) continue;

            // Mark blocks belonging to this loop before classifying predecessors.
            @memset(in_loop, false);
            for (cfg.loopBlocks(lid)) |lb| in_loop[lb.index()] = true;

            var latches_ok = true;
            var any_jmp_latch = false;
            var latch_is_br_if: [8]bool = @splat(false);
            for (latches, 0..) |latch, l_idx| {
                if (latch == hdr or touched[latch.index()]) {
                    latches_ok = false;
                    break;
                }
                for (latches[0..l_idx]) |prev_l| {
                    if (prev_l == latch) {
                        latches_ok = false;
                        break;
                    }
                }
                if (!latches_ok) break;
                const l_tid = func.blockConst(latch).terminator() orelse {
                    latches_ok = false;
                    break;
                };
                const l_term = func.instConst(l_tid);
                switch (l_term.op) {
                    .jmp => {
                        if (l_term.data.jmp.target != hdr) {
                            latches_ok = false;
                            break;
                        }
                        any_jmp_latch = true;
                    },
                    .br_if => {
                        const lbr = func.getBrIf(l_term.data.br_if.payload);
                        if ((lbr.then_bb == hdr) == (lbr.else_bb == hdr)) {
                            latches_ok = false;
                            break;
                        }
                        latch_is_br_if[l_idx] = true;
                    },
                    else => {
                        latches_ok = false;
                        break;
                    },
                }
            }
            // Require at least one unconditional `jmp hdr` backedge: rotating a loop
            // whose latches are already all `br_if` cannot eliminate any unconditional
            // jump and would otherwise ping-pong multi-exit loops across rounds.
            if (!latches_ok or !any_jmp_latch) continue;

            // Collect unique outside predecessors (`1..8`). Every predecessor of `hdr` must be
            // either an outside predecessor (ending in `.jmp` or `.br_if`) or one of `latches`,
            // so detaching `hdr` never leaves a dangling edge. When `ext_preds >= 2` (e.g. an
            // `if/else` diamond entering a loop whose empty preheader was forwarded away), we
            // synthesize a dedicated preheader block `synth_pre` below.
            var ext_preds_buf: [8]BlockId = undefined;
            var ext_preds: usize = 0;
            var preds_ok = true;
            for (cfg.preds(hdr)) |p| {
                if (in_loop[p.index()]) {
                    var is_latch = false;
                    for (latches) |latch| {
                        if (latch == p) {
                            is_latch = true;
                            break;
                        }
                    }
                    if (!is_latch) {
                        preds_ok = false;
                        break;
                    }
                    continue;
                }
                if (p == hdr or touched[p.index()]) {
                    preds_ok = false;
                    break;
                }
                var dup = false;
                for (ext_preds_buf[0..ext_preds]) |prev_p| {
                    if (prev_p == p) {
                        dup = true;
                        break;
                    }
                }
                if (!dup) {
                    if (ext_preds >= ext_preds_buf.len) {
                        preds_ok = false;
                        break;
                    }
                    ext_preds_buf[ext_preds] = p;
                    ext_preds += 1;
                }
            }
            if (!preds_ok or ext_preds == 0) continue;

            var pre_is_br_if = false;
            const hdr_param_count = func.blockConst(hdr).params.items.len;
            for (ext_preds_buf[0..ext_preds]) |ep| {
                const ep_tid = func.blockConst(ep).terminator() orelse {
                    preds_ok = false;
                    break;
                };
                const ep_term = func.instConst(ep_tid);
                switch (ep_term.op) {
                    .jmp => {
                        if (ep_term.data.jmp.target != hdr or func.extraInsts(ep_term.data.jmp.args).len != hdr_param_count) {
                            preds_ok = false;
                            break;
                        }
                    },
                    .br_if => {
                        const pbr = func.getBrIf(ep_term.data.br_if.payload);
                        if (ext_preds == 1) {
                            if ((pbr.then_bb == hdr) == (pbr.else_bb == hdr)) {
                                preds_ok = false;
                                break;
                            }
                            const pa = func.extraInsts(if (pbr.then_bb == hdr) pbr.then_args else pbr.else_args);
                            if (pa.len != hdr_param_count) {
                                preds_ok = false;
                                break;
                            }
                            pre_is_br_if = true;
                        } else {
                            if (pbr.then_bb != hdr and pbr.else_bb != hdr) {
                                preds_ok = false;
                                break;
                            }
                            if (pbr.then_bb == hdr and func.extraInsts(pbr.then_args).len != hdr_param_count) {
                                preds_ok = false;
                                break;
                            }
                            if (pbr.else_bb == hdr and func.extraInsts(pbr.else_args).len != hdr_param_count) {
                                preds_ok = false;
                                break;
                            }
                        }
                    },
                    else => {
                        preds_ok = false;
                        break;
                    },
                }
            }
            if (!preds_ok) continue;
            const pre_bb: BlockId = ext_preds_buf[0];

            // Inspect header terminator: must be `br_if` with 1 in-loop target (`Body`)
            // and 1 out-of-loop target (`Exit`).
            const hdr_blk = func.blockConst(hdr);
            if (hdr_blk.insts.items.len == 0) continue;
            const n_non_term = hdr_blk.insts.items.len - 1;
            if (n_non_term > 8) continue;
            const total_hdr_defs = hdr_blk.params.items.len + n_non_term;
            if (total_hdr_defs > 32) continue;

            const hdr_tid = hdr_blk.insts.items[n_non_term];
            const hdr_term = func.instConst(hdr_tid);
            if (hdr_term.op != .br_if) continue;

            const br = func.getBrIf(hdr_term.data.br_if.payload);
            const then_in = in_loop[br.then_bb.index()];
            const else_in = in_loop[br.else_bb.index()];
            if (then_in == else_in) continue;

            const body_is_then = then_in;
            const body_bb = if (body_is_then) br.then_bb else br.else_bb;
            const exit_bb = if (body_is_then) br.else_bb else br.then_bb;
            if (body_bb == hdr or exit_bb == hdr or body_bb == exit_bb) continue;
            if (touched[body_bb.index()] or touched[exit_bb.index()]) continue;
            // `Body` becomes the new loop header; require single entry from `H`.
            if (cfg.preds(body_bb).len != 1) continue;

            // Verify every header non-terminator instruction is safe to duplicate.
            var safe_hdr = true;
            for (hdr_blk.insts.items[0..n_non_term]) |hid| {
                if (!isSafeToDuplicateInHeader(func.instConst(hid))) {
                    safe_hdr = false;
                    break;
                }
            }
            if (!safe_hdr) continue;

            // Collect all header-defined SSA values (`params` + `non_term insts`).
            var hdr_defs: [32]InstId = undefined;
            for (hdr_blk.params.items, 0..) |pid, pi| hdr_defs[pi] = pid;
            for (hdr_blk.insts.items[0..n_non_term], 0..) |hid, hi| {
                hdr_defs[hdr_blk.params.items.len + hi] = hid;
            }
            const defs_slice = hdr_defs[0..total_hdr_defs];

            // Classify uses of header-defined values in all reachable blocks `u != hdr`.
            // Allow promoting header defs to `exit_bb` params whenever ALL non-header predecessors
            // of `exit_bb` are strictly dominated by `body_bb` (covering both direct in-loop early
            // `break` edges and intermediate early-exit landing pads `bb_break -> exit_bb` that do
            // not reach a latch and thus are not in `in_loop`). Because `body_bb` dominates every
            // such predecessor `ep`, `body_param_ids[di]` is guaranteed in scope at `ep`.
            var needs_body_param: [32]bool = @splat(false);
            var needs_exit_param: [32]bool = @splat(false);
            var exit_loop_only = exit_bb.index() != 0 and cfg.preds(exit_bb).len >= 1 and cfg.dominates(hdr, exit_bb);
            var exit_has_body_preds = false;
            if (exit_loop_only) {
                for (cfg.preds(exit_bb)) |ep| {
                    if (ep == hdr) continue;
                    exit_has_body_preds = true;
                    if (!cfg.dominates(body_bb, ep)) {
                        exit_loop_only = false;
                        break;
                    }
                    const ep_tid = func.blockConst(ep).terminator() orelse {
                        exit_loop_only = false;
                        break;
                    };
                    const ep_op = func.instConst(ep_tid).op;
                    if (ep_op != .jmp and ep_op != .br_if) {
                        exit_loop_only = false;
                        break;
                    }
                }
            }
            var escape_ok = true;

            const EscapeScanner = struct {
                defs: []const InstId,
                in_body_dom: bool,
                in_exit_dom: bool,
                needs_body: *[32]bool,
                needs_exit: *[32]bool,
                ok: *bool,
                fn visit(s: *@This(), ref: InstId) error{}!void {
                    for (s.defs, 0..) |d, di| {
                        if (ref == d) {
                            if (s.in_body_dom) {
                                s.needs_body[di] = true;
                            } else if (s.in_exit_dom) {
                                s.needs_exit[di] = true;
                            } else {
                                s.ok.* = false;
                            }
                            return;
                        }
                    }
                }
            };

            for (cfg.rpo) |u| {
                if (u == hdr) continue;
                const in_body_dom = in_loop[u.index()] or cfg.dominates(body_bb, u);
                const in_exit_dom = !in_body_dom and exit_loop_only and cfg.dominates(exit_bb, u);
                var scanner: EscapeScanner = .{
                    .defs = defs_slice,
                    .in_body_dom = in_body_dom,
                    .in_exit_dom = in_exit_dom,
                    .needs_body = &needs_body_param,
                    .needs_exit = &needs_exit_param,
                    .ok = &escape_ok,
                };
                for (func.blockConst(u).insts.items) |iid| {
                    func.forEachOperand(func.instConst(iid), &scanner, error{}, EscapeScanner.visit) catch unreachable;
                    if (!escape_ok) break;
                }
                if (!escape_ok) break;
            }
            if (!escape_ok) continue;

            // If `exit_bb` also has early-exit predecessors inside `L \ {hdr}`, any header def
            // promoted to an `exit_bb` parameter must also be forwarded through `body_bb` so
            // those early-exit edges can pass `body_param_ids[di]` into `exit_bb`.
            if (exit_has_body_preds) {
                for (0..total_hdr_defs) |di| {
                    if (needs_exit_param[di]) needs_body_param[di] = true;
                }
            }

            // Sanity-check incoming jump arities on every latch (outside preds already verified).
            var arity_ok = true;
            for (latches, 0..) |latch, l_idx| {
                const l_tid = func.blockConst(latch).terminator().?;
                const l_term = func.instConst(l_tid);
                const l_args = if (latch_is_br_if[l_idx]) blk: {
                    const lbr = func.getBrIf(l_term.data.br_if.payload);
                    break :blk func.extraInsts(if (lbr.then_bb == hdr) lbr.then_args else lbr.else_args);
                } else func.extraInsts(l_term.data.jmp.args);
                if (l_args.len != hdr_blk.params.items.len) {
                    arity_ok = false;
                    break;
                }
            }
            if (!arity_ok) continue;

            // Copy header lists and edge arg slices before mutating `func.insts` / `func.extra`.
            hdr_params_buf.clearRetainingCapacity();
            try hdr_params_buf.appendSlice(gpa, hdr_blk.params.items);
            hdr_insts_buf.clearRetainingCapacity();
            try hdr_insts_buf.appendSlice(gpa, hdr_blk.insts.items[0..n_non_term]);
            init_args_buf.clearRetainingCapacity();
            if (ext_preds == 1) {
                const pre_tid_cur = func.blockConst(pre_bb).terminator().?;
                const pre_term_cur = func.instConst(pre_tid_cur);
                const pre_args = if (pre_is_br_if) blk: {
                    const pbr = func.getBrIf(pre_term_cur.data.br_if.payload);
                    break :blk func.extraInsts(if (pbr.then_bb == hdr) pbr.then_args else pbr.else_args);
                } else func.extraInsts(pre_term_cur.data.jmp.args);
                try init_args_buf.appendSlice(gpa, pre_args);
            }
            orig_body_args_buf.clearRetainingCapacity();
            try orig_body_args_buf.appendSlice(gpa, func.extraInsts(if (body_is_then) br.then_args else br.else_args));
            orig_exit_args_buf.clearRetainingCapacity();
            try orig_exit_args_buf.appendSlice(gpa, func.extraInsts(if (body_is_then) br.else_args else br.then_args));
            const hdr_cond = hdr_term.data.br_if.cond;

            // Add promoted block parameters to `Body` and `Exit` and rewrite dominated uses.
            var body_param_ids: [32]InstId = @splat(.none);
            var exit_param_ids: [32]InstId = @splat(.none);
            var any_body_rewrites = false;
            var any_exit_rewrites = false;
            for (defs_slice, 0..) |def_id, di| {
                const ty = func.instConst(def_id).ty;
                if (needs_body_param[di]) {
                    body_param_ids[di] = try func.addBlockParam(gpa, body_bb, ty);
                    any_body_rewrites = true;
                }
                if (needs_exit_param[di]) {
                    exit_param_ids[di] = try func.addBlockParam(gpa, exit_bb, ty);
                    any_exit_rewrites = true;
                }
            }

            if (any_body_rewrites or any_exit_rewrites) {
                const body_repl = try gpa.alloc(InstId, func.insts.items.len);
                defer gpa.free(body_repl);
                @memset(body_repl, .none);
                const exit_repl = try gpa.alloc(InstId, func.insts.items.len);
                defer gpa.free(exit_repl);
                @memset(exit_repl, .none);
                for (defs_slice, 0..) |def_id, di| {
                    if (body_param_ids[di] != .none) body_repl[def_id.index()] = body_param_ids[di];
                    if (exit_param_ids[di] != .none) exit_repl[def_id.index()] = exit_param_ids[di];
                }
                for (cfg.rpo) |u| {
                    if (u == hdr) continue;
                    const in_body_dom = in_loop[u.index()] or cfg.dominates(body_bb, u);
                    if (in_body_dom and any_body_rewrites) {
                        for (func.blockConst(u).insts.items) |iid| {
                            simplify_cfg.rewriteOperands(func, iid, body_repl);
                        }
                    } else if (!in_body_dom and exit_loop_only and cfg.dominates(exit_bb, u) and any_exit_rewrites) {
                        for (func.blockConst(u).insts.items) |iid| {
                            simplify_cfg.rewriteOperands(func, iid, exit_repl);
                        }
                    }
                }
            }

            // Append promoted `exit_bb` arguments (`body_param_ids[di]`) to every in-loop
            // early-exit predecessor `ep != hdr` targeting `exit_bb` (done AFTER rewriting
            // `L \ {hdr}` so existing edge args already reference `body_bb`'s params).
            if (any_exit_rewrites and exit_has_body_preds) {
                const exit_preds = cfg.preds(exit_bb);
                for (exit_preds, 0..) |ep, epi| {
                    if (ep == hdr) continue;
                    var dup = false;
                    for (exit_preds[0..epi]) |prev| {
                        if (prev == ep) {
                            dup = true;
                            break;
                        }
                    }
                    if (dup) continue;
                    const ep_tid = func.blockConst(ep).terminator().?;
                    const ep_op = func.instConst(ep_tid).op;
                    switch (ep_op) {
                        .jmp => {
                            if (func.instConst(ep_tid).data.jmp.target == exit_bb) {
                                tmp_exit_args.clearRetainingCapacity();
                                try tmp_exit_args.appendSlice(gpa, func.extraInsts(func.instConst(ep_tid).data.jmp.args));
                                for (0..total_hdr_defs) |di| {
                                    if (needs_exit_param[di]) try tmp_exit_args.append(gpa, body_param_ids[di]);
                                }
                                const new_range = try func.addInstList(gpa, tmp_exit_args.items);
                                func.instPtr(ep_tid).data.jmp.args = new_range;
                            }
                        },
                        .br_if => {
                            const payload_idx = func.instConst(ep_tid).data.br_if.payload;
                            const ep_br = func.getBrIf(payload_idx);
                            if (ep_br.then_bb == exit_bb) {
                                tmp_exit_args.clearRetainingCapacity();
                                try tmp_exit_args.appendSlice(gpa, func.extraInsts(ep_br.then_args));
                                for (0..total_hdr_defs) |di| {
                                    if (needs_exit_param[di]) try tmp_exit_args.append(gpa, body_param_ids[di]);
                                }
                                const new_range = try func.addInstList(gpa, tmp_exit_args.items);
                                func.extra.items[payload_idx + 1] = new_range.start;
                                func.extra.items[payload_idx + 2] = new_range.len;
                            }
                            if (ep_br.else_bb == exit_bb) {
                                tmp_exit_args.clearRetainingCapacity();
                                try tmp_exit_args.appendSlice(gpa, func.extraInsts(ep_br.else_args));
                                for (0..total_hdr_defs) |di| {
                                    if (needs_exit_param[di]) try tmp_exit_args.append(gpa, body_param_ids[di]);
                                }
                                const new_range = try func.addInstList(gpa, tmp_exit_args.items);
                                func.extra.items[payload_idx + 4] = new_range.start;
                                func.extra.items[payload_idx + 5] = new_range.len;
                            }
                        },
                        else => unreachable,
                    }
                }
            }

            // Determine the entry guard block:
            // - When `ext_preds >= 2`: synthesize a dedicated preheader `synth_pre` with block
            //   params matching `hdr`'s params, redirect every outside predecessor edge to
            //   `synth_pre`, and clone the header guard into `synth_pre`.
            // - When `ext_preds == 1` and `pre_is_br_if`: split the `br_if -> hdr` edge.
            // - Otherwise reuse the unique `.jmp` preheader `pre_bb` directly.
            const entry_guard_bb: BlockId = if (ext_preds > 1) blk_synth: {
                const synth_pre = try func.addBlock(gpa);
                init_args_buf.clearRetainingCapacity();
                for (hdr_params_buf.items) |hp| {
                    const sp = try func.addBlockParam(gpa, synth_pre, func.instConst(hp).ty);
                    try init_args_buf.append(gpa, sp);
                }
                _ = try func.addJmp(gpa, synth_pre, hdr, &.{});
                for (ext_preds_buf[0..ext_preds]) |ep| {
                    const ep_tid = func.blockConst(ep).terminator().?;
                    switch (func.instConst(ep_tid).op) {
                        .jmp => {
                            if (func.instConst(ep_tid).data.jmp.target == hdr) {
                                func.instPtr(ep_tid).data.jmp.target = synth_pre;
                            }
                        },
                        .br_if => {
                            const pl = func.instConst(ep_tid).data.br_if.payload;
                            const pbr = func.getBrIf(pl);
                            if (pbr.then_bb == hdr) func.extra.items[pl + 0] = @backingInt(synth_pre);
                            if (pbr.else_bb == hdr) func.extra.items[pl + 3] = @backingInt(synth_pre);
                        },
                        else => unreachable,
                    }
                }
                break :blk_synth synth_pre;
            } else if (pre_is_br_if) blk: {
                const split_bb = try func.addBlock(gpa);
                _ = try func.addJmp(gpa, split_bb, hdr, &.{});
                const pre_tid_cur = func.blockConst(pre_bb).terminator().?;
                const payload_idx = func.instConst(pre_tid_cur).data.br_if.payload;
                const pbr = func.getBrIf(payload_idx);
                if (pbr.then_bb == hdr) {
                    func.extra.items[payload_idx + 0] = @backingInt(split_bb);
                    func.extra.items[payload_idx + 1] = 0;
                    func.extra.items[payload_idx + 2] = 0;
                } else {
                    func.extra.items[payload_idx + 3] = @backingInt(split_bb);
                    func.extra.items[payload_idx + 4] = 0;
                    func.extra.items[payload_idx + 5] = 0;
                }
                break :blk split_bb;
            } else pre_bb;

            // Clone header test into entry guard block and into EVERY latch (bottom-tested backedges).
            try cloneHeaderTestInto(
                gpa,
                func,
                entry_guard_bb,
                hdr_params_buf.items,
                hdr_insts_buf.items,
                hdr_cond,
                body_bb,
                exit_bb,
                body_is_then,
                orig_body_args_buf.items,
                orig_exit_args_buf.items,
                init_args_buf.items,
                defs_slice,
                needs_body_param[0..total_hdr_defs],
                needs_exit_param[0..total_hdr_defs],
                &tmp_body_args,
                &tmp_exit_args,
            );
            for (latches, 0..) |latch, l_idx| {
                // Read `latch`'s `next_args` AFTER rewriting `L \ {H}` so any header-def
                // forwarded by `latch` now references `Body`'s new block parameter.
                const l_tid = func.blockConst(latch).terminator().?;
                const latch_dst_bb: BlockId = if (latch_is_br_if[l_idx]) blk: {
                    const payload_idx = func.instConst(l_tid).data.br_if.payload;
                    const lbr = func.getBrIf(payload_idx);
                    next_args_buf.clearRetainingCapacity();
                    try next_args_buf.appendSlice(gpa, func.extraInsts(if (lbr.then_bb == hdr) lbr.then_args else lbr.else_args));
                    const split_bb = try func.addBlock(gpa);
                    _ = try func.addJmp(gpa, split_bb, hdr, &.{});
                    if (lbr.then_bb == hdr) {
                        func.extra.items[payload_idx + 0] = @backingInt(split_bb);
                        func.extra.items[payload_idx + 1] = 0;
                        func.extra.items[payload_idx + 2] = 0;
                    } else {
                        func.extra.items[payload_idx + 3] = @backingInt(split_bb);
                        func.extra.items[payload_idx + 4] = 0;
                        func.extra.items[payload_idx + 5] = 0;
                    }
                    break :blk split_bb;
                } else blk: {
                    next_args_buf.clearRetainingCapacity();
                    try next_args_buf.appendSlice(gpa, func.extraInsts(func.instConst(l_tid).data.jmp.args));
                    break :blk latch;
                };

                try cloneHeaderTestInto(
                    gpa,
                    func,
                    latch_dst_bb,
                    hdr_params_buf.items,
                    hdr_insts_buf.items,
                    hdr_cond,
                    body_bb,
                    exit_bb,
                    body_is_then,
                    orig_body_args_buf.items,
                    orig_exit_args_buf.items,
                    next_args_buf.items,
                    defs_slice,
                    needs_body_param[0..total_hdr_defs],
                    needs_exit_param[0..total_hdr_defs],
                    &tmp_body_args,
                    &tmp_exit_args,
                );
            }

            // Detach the now-dead original header `H` (compacted by `simplify_cfg`).
            for (func.blockConst(hdr).insts.items) |iid| func.instPtr(iid).block = .none;
            for (func.blockConst(hdr).params.items) |pid| func.instPtr(pid).block = .none;
            func.blockPtr(hdr).insts.clearRetainingCapacity();
            func.blockPtr(hdr).params.clearRetainingCapacity();

            for (ext_preds_buf[0..ext_preds]) |ep| touched[ep.index()] = true;
            touched[hdr.index()] = true;
            touched[body_bb.index()] = true;
            for (latches) |latch| touched[latch.index()] = true;
            touched[exit_bb.index()] = true;
            round_rotated += 1;
            // Recompute `Cfg` (`cfg.rpo`, dominators, loop nests) immediately before rotating
            // another loop so any newly created `split_bb` is visible to escape analysis and
            // operand rewriting in subsequent nested/outer loop rotations.
            break;
        }

        total_rotated += round_rotated;
        if (round_rotated == 0) break;

        cfg_ptr.deinit(gpa);
        cfg_ptr.* = try Cfg.compute(gpa, func);
    }

    return total_rotated;
}

/// Returns true iff `inst` is safe to clone during counted loop unrolling.
/// Allows pure operations and non-volatile/non-atomic loads and stores; rejects calls,
/// traps, memory intrinsics, fences, and terminators.
fn isSafeToUnrollInst(inst: *const Inst) bool {
    if (isSafeToDuplicateInHeader(inst)) return true;
    return inst.op == .store and inst.memEffect() == .write;
}

/// Helper to remap an `InstId` through `val_map` (identity when unmapped).
inline fn remapUnrollVal(id: InstId, val_map: []const InstId) InstId {
    if (id == .none or id.index() >= val_map.len) return id;
    const m = val_map[id.index()];
    return if (m != .none) m else id;
}

fn remapUnrollValCtx(val_map: []const InstId, id: InstId) InstId {
    return remapUnrollVal(id, val_map);
}

/// Clones `orig_iid` into `dst_bb`, remapping every SSA operand via `val_map`.
fn cloneInstForUnroll(
    gpa: Allocator,
    func: *Func,
    dst_bb: BlockId,
    orig_iid: InstId,
    val_map: []const InstId,
) Allocator.Error!InstId {
    const orig = func.instConst(orig_iid).*;
    const new_id = try func.appendInst(gpa, dst_bb, orig.op, orig.ty, orig.data);
    func.remapOperands(func.instPtr(new_id), val_map, remapUnrollValCtx);
    return new_id;
}

/// General Counted Loop Unrolling pass (run after `rotateLoops` and before cleanup `gvn` + `licm`).
///
/// Matches single-block rotated counted loops `B` with exact constant trip count `N >= 4`
/// and unit stride (`iv_next = iv + 1`), then selects a general unroll factor `U`:
/// - For cyclic shift-register / FIFO loops (where non-IV block params shift into each other
///   on the backedge, e.g. crypto rounds, Fibonacci, FIR filters), prefers `U = K` (the state
///   rotation period, `2 <= K <= 8`) when `N % K == 0` and `body * K <= 512`, eliminating ALL
///   inter-iteration register-rotation copies!
/// - For non-cyclic counted loops (e.g. recurrence / message-schedule loops), prefers `U = 4`
///   when `N % 4 == 0` and `body <= 48`, else `U = 2` when `N % 2 == 0` and `body <= 64`.
///
/// Because `N % U == 0`, the unrolled block has zero intermediate exits; SSA values thread
/// directly across iterations and any dominated external uses in `u != B` receive the final
/// `(U-1)`-th iteration's value.
pub fn unrollCountedLoops(gpa: Allocator, func: *Func, cfg: *const Cfg) Allocator.Error!u32 {
    if (cfg.is_irreducible or cfg.loops.len == 0) return 0;

    var total_unrolled: u32 = 0;
    var owned_cfg: ?Cfg = null;
    defer if (owned_cfg) |*c| c.deinit(gpa);
    var active_cfg: *const Cfg = cfg;

    var orig_params: std.ArrayListUnmanaged(InstId) = .empty;
    defer orig_params.deinit(gpa);
    var orig_body: std.ArrayListUnmanaged(InstId) = .empty;
    defer orig_body.deinit(gpa);
    var orig_back_args: std.ArrayListUnmanaged(InstId) = .empty;
    defer orig_back_args.deinit(gpa);
    var orig_exit_args: std.ArrayListUnmanaged(InstId) = .empty;
    defer orig_exit_args.deinit(gpa);
    var iter_params: std.ArrayListUnmanaged(InstId) = .empty;
    defer iter_params.deinit(gpa);
    var final_back_args: std.ArrayListUnmanaged(InstId) = .empty;
    defer final_back_args.deinit(gpa);
    var final_exit_args: std.ArrayListUnmanaged(InstId) = .empty;
    defer final_exit_args.deinit(gpa);

    // Phase 1: Fully unroll 2-block early-exit counted loops, recomputing `active_cfg`
    // after each unroll so adjacent/chained loops (`L1.early_bb == L2.header`) always see
    // exact predecessors without re-unrolling any 1-block counted loops.
    var round: usize = 0;
    outer: while (round < 8) : (round += 1) {
        if (active_cfg.is_irreducible or active_cfg.loops.len == 0) break;
        const has_unreach_pred = try active_cfg.computeHasUnreachPred(gpa, func);
        defer if (has_unreach_pred) |u| gpa.free(u);

        for (active_cfg.loops, 0..) |loop, li| {
            const lid = cfg_mod.LoopId.fromIndex(@intCast(li));
            const lblocks = active_cfg.loopBlocks(lid);
            if (lblocks.len != 2) continue;
            if (has_unreach_pred) |u| {
                if (u[lblocks[0].index()] or u[lblocks[1].index()]) continue;
            }
            if (try tryUnrollEarlyExit2BlockLoop(gpa, func, active_cfg, loop.header, lblocks)) {
                total_unrolled += 1;
                const new_cfg = try cfg_mod.Cfg.compute(gpa, func);
                if (owned_cfg) |*old_c| old_c.deinit(gpa);
                owned_cfg = new_cfg;
                active_cfg = &owned_cfg.?;
                continue :outer;
            }
        }
        break;
    }

    // Phase 2: Partially unroll single-block counted loops once against the fresh `active_cfg`.
    if (!active_cfg.is_irreducible and active_cfg.loops.len > 0) {
        const has_unreach_pred = try active_cfg.computeHasUnreachPred(gpa, func);
        defer if (has_unreach_pred) |u| gpa.free(u);

        for (active_cfg.loops, 0..) |loop, li| {
            const lid = cfg_mod.LoopId.fromIndex(@intCast(li));
            const lblocks = active_cfg.loopBlocks(lid);
            if (lblocks.len != 1) continue;
            const bb = loop.header;
            if (bb.index() == 0) continue;
            if (has_unreach_pred) |u| {
                if (u[bb.index()]) continue;
            }

            const blk = func.blockConst(bb);
            if (blk.insts.items.len < 2 or blk.params.items.len == 0) continue;
            const n_non_term = blk.insts.items.len - 1;
            if (n_non_term > 128) continue;

            // Require `bb` to end in `br_if(cond, then_bb, else_bb)` with one self-edge `bb -> bb`
            // and one exit edge `bb -> exit_bb` (`exit_bb != bb`).
            const term_id = blk.insts.items[n_non_term];
            const term = func.instConst(term_id);
            if (term.op != .br_if) continue;
            const br = func.getBrIf(term.data.br_if.payload);
            if ((br.then_bb == bb) == (br.else_bb == bb)) continue;
            const back_is_then = (br.then_bb == bb);
            const exit_bb = if (back_is_then) br.else_bb else br.then_bb;

            // Require exactly 1 external predecessor `pre_bb != bb` (plus the single self-edge).
            var pre_bb: BlockId = .none;
            var ext_preds: usize = 0;
            var self_preds: usize = 0;
            for (active_cfg.preds(bb)) |p| {
                if (p == bb) {
                    self_preds += 1;
                } else {
                    ext_preds += 1;
                    pre_bb = p;
                }
            }
            if (ext_preds != 1 or self_preds != 1 or pre_bb == .none) continue;

            // Extract `init_args` from the unique edge `pre_bb -> bb`.
            const pre_tid = func.blockConst(pre_bb).terminator() orelse continue;
            const pre_term = func.instConst(pre_tid);
            const init_args: []const InstId = switch (pre_term.op) {
                .jmp => blk: {
                    if (pre_term.data.jmp.target != bb) continue;
                    break :blk func.extraInsts(pre_term.data.jmp.args);
                },
                .br_if => blk: {
                    const pbr = func.getBrIf(pre_term.data.br_if.payload);
                    if ((pbr.then_bb == bb) == (pbr.else_bb == bb)) continue;
                    break :blk func.extraInsts(if (pbr.then_bb == bb) pbr.then_args else pbr.else_args);
                },
                else => continue,
            };
            const back_args = func.extraInsts(if (back_is_then) br.then_args else br.else_args);
            if (init_args.len != blk.params.items.len or back_args.len != blk.params.items.len) continue;

            // Match counted loop condition `icmp_{ult,ne,slt}(iv_next, const_limit)` defined in `bb`.
            const cond_id = term.data.br_if.cond;
            const cond_inst = func.instConst(cond_id);
            if (cond_inst.op != .icmp or cond_inst.block != bb) continue;
            var eff_cond = if (back_is_then) cond_inst.data.icmp.cond else cond_inst.data.icmp.cond.invert();
            var cmp_lhs = cond_inst.data.icmp.a;
            var cmp_rhs = cond_inst.data.icmp.b;
            if (func.instConst(cmp_lhs).op == .iconst and func.instConst(cmp_rhs).op != .iconst) {
                std.mem.swap(InstId, &cmp_lhs, &cmp_rhs);
                eff_cond = eff_cond.swap();
            }
            if (eff_cond != .ult and eff_cond != .ne and eff_cond != .slt) continue;
            const limit_inst = func.instConst(cmp_rhs);
            if (limit_inst.op != .iconst) continue;

            // Match `iv_next = add(p_iv, 1)` where `p_iv` is a block param of `bb` and
            // `back_args[iv_idx] == iv_next`.
            const iv_next_inst = func.instConst(cmp_lhs);
            if (iv_next_inst.op != .add or iv_next_inst.block != bb) continue;
            const iv_ty = iv_next_inst.ty;
            const iv_bits = iv_ty.bitSize(func.target);
            if (iv_bits < 8 or iv_bits > 64) continue;
            const iv_mask: u64 = if (iv_bits == 64) std.math.maxInt(u64) else (@as(u64, 1) << @intCast(iv_bits)) - 1;

            var iv_param: InstId = .none;
            const add_a = func.instConst(iv_next_inst.data.bin.a);
            const add_b = func.instConst(iv_next_inst.data.bin.b);
            if (add_b.op == .iconst and (add_b.data.imm64 & iv_mask) == 1) {
                iv_param = iv_next_inst.data.bin.a;
            } else if (add_a.op == .iconst and (add_a.data.imm64 & iv_mask) == 1) {
                iv_param = iv_next_inst.data.bin.b;
            } else continue;

            var iv_idx: ?usize = null;
            for (blk.params.items, 0..) |pid, pi| {
                if (pid == iv_param) {
                    iv_idx = pi;
                    break;
                }
            }
            const idx_iv = iv_idx orelse continue;
            if (back_args[idx_iv] != cmp_lhs) continue;

            const init_inst = func.instConst(init_args[idx_iv]);
            if (init_inst.op != .iconst) continue;

            // Compute exact constant trip count `N`.
            const trip_count: u64 = switch (eff_cond) {
                .ult, .ne => blk: {
                    const init_u = init_inst.data.imm64 & iv_mask;
                    const lim_u = limit_inst.data.imm64 & iv_mask;
                    if (init_u >= lim_u) continue;
                    break :blk lim_u - init_u;
                },
                .slt => blk: {
                    const sh: u6 = @intCast(64 - iv_bits);
                    const init_s: i64 = @as(i64, @bitCast(init_inst.data.imm64 << sh)) >> sh;
                    const lim_s: i64 = @as(i64, @bitCast(limit_inst.data.imm64 << sh)) >> sh;
                    if (init_s >= lim_s) continue;
                    const diff: u64 = @as(u64, @bitCast(lim_s)) -% @as(u64, @bitCast(init_s));
                    break :blk diff;
                },
                else => unreachable,
            };
            if (trip_count < 4 or trip_count > 1_000_000) continue;

            // Verify all non-terminator instructions in `bb` are safe to clone.
            var all_safe = true;
            for (blk.insts.items[0..n_non_term]) |iid| {
                if (!isSafeToUnrollInst(func.instConst(iid))) {
                    all_safe = false;
                    break;
                }
            }
            if (!all_safe) continue;

            // Detect cyclic shift-register / FIFO block-param rotation to choose `U`.
            const n_params = blk.params.items.len;
            const total_state = n_params - 1;
            var copy_params: usize = 0;
            var max_chain_len: usize = 0;
            for (0..n_params) |pi| {
                if (pi == idx_iv) continue;
                // Follow pure copy chain `p_cur <- p_src` among non-IV params.
                var cur_idx = pi;
                var chain: usize = 1;
                while (chain <= 8) {
                    const src = back_args[cur_idx];
                    var found_src: ?usize = null;
                    for (blk.params.items, 0..) |cand, ci| {
                        if (ci != idx_iv and ci != cur_idx and cand == src) {
                            found_src = ci;
                            break;
                        }
                    }
                    if (found_src) |next_ci| {
                        if (chain == 1) copy_params += 1;
                        chain += 1;
                        if (next_ci == pi) break;
                        cur_idx = next_ci;
                    } else break;
                }
                if (chain > max_chain_len) max_chain_len = chain;
            }

            const unroll_factor: usize = blk: {
                if (copy_params >= 2 and total_state >= 2 and total_state <= 8 and copy_params * 2 >= total_state) {
                    const k = total_state;
                    if (trip_count % k == 0 and n_non_term * k <= 512) break :blk k;
                    if (k >= 4 and trip_count % 4 == 0 and n_non_term * 4 <= 320) break :blk 4;
                    if (trip_count % 2 == 0 and n_non_term * 2 <= 256) break :blk 2;
                    continue;
                } else if (max_chain_len >= 2 and max_chain_len <= 8 and copy_params >= 1) {
                    const k = max_chain_len;
                    if (trip_count % k == 0 and n_non_term * k <= 512) break :blk k;
                    if (trip_count % 4 == 0 and n_non_term * 4 <= 320) break :blk 4;
                    if (trip_count % 2 == 0 and n_non_term * 2 <= 256) break :blk 2;
                    continue;
                } else {
                    if (trip_count % 4 == 0 and n_non_term <= 48) break :blk 4;
                    if (trip_count % 2 == 0 and n_non_term <= 64) break :blk 2;
                    continue;
                }
            };

            // Snapshot original lists before mutating `func.insts` / `func.extra`.
            orig_params.clearRetainingCapacity();
            try orig_params.appendSlice(gpa, blk.params.items);
            orig_body.clearRetainingCapacity();
            try orig_body.appendSlice(gpa, blk.insts.items[0..n_non_term]);
            orig_back_args.clearRetainingCapacity();
            try orig_back_args.appendSlice(gpa, back_args);
            orig_exit_args.clearRetainingCapacity();
            try orig_exit_args.appendSlice(gpa, func.extraInsts(if (back_is_then) br.else_args else br.then_args));

            // Remove old terminator from `bb` (iter 0's body stays in place!).
            _ = func.blockPtr(bb).insts.pop();
            func.instPtr(term_id).block = .none;

            const orig_num_insts = func.insts.items.len;
            const val_map = try gpa.alloc(InstId, orig_num_insts);
            defer gpa.free(val_map);
            @memset(val_map, .none);
            for (orig_params.items) |pid| val_map[pid.index()] = pid;
            for (orig_body.items) |iid| val_map[iid.index()] = iid;

            // Clone iterations `1 .. unroll_factor - 1` into `bb`, threading SSA values directly.
            for (1..unroll_factor) |_| {
                iter_params.clearRetainingCapacity();
                for (orig_back_args.items) |arg| {
                    try iter_params.append(gpa, remapUnrollVal(arg, val_map));
                }
                for (orig_params.items, 0..) |pid, pi| {
                    val_map[pid.index()] = iter_params.items[pi];
                }
                for (orig_body.items) |orig_iid| {
                    const cloned = try cloneInstForUnroll(gpa, func, bb, orig_iid, val_map);
                    val_map[orig_iid.index()] = cloned;
                }
            }

            // Emit final `br_if` using the `(unroll_factor - 1)`-th iteration's condition and args.
            final_back_args.clearRetainingCapacity();
            for (orig_back_args.items) |arg| {
                try final_back_args.append(gpa, remapUnrollVal(arg, val_map));
            }
            final_exit_args.clearRetainingCapacity();
            for (orig_exit_args.items) |arg| {
                try final_exit_args.append(gpa, remapUnrollVal(arg, val_map));
            }
            const final_cond = remapUnrollVal(cond_id, val_map);
            if (back_is_then) {
                _ = try func.addBrIf(gpa, bb, final_cond, bb, final_back_args.items, exit_bb, final_exit_args.items);
            } else {
                _ = try func.addBrIf(gpa, bb, final_cond, exit_bb, final_exit_args.items, bb, final_back_args.items);
            }

            // Rewrite any dominated external uses of `bb`'s original defs in blocks `u != bb`
            // to the final `(unroll_factor - 1)`-th iteration's values.
            for (func.blocks.items, 0..) |*ub, ubi| {
                if (ubi == bb.index()) continue;
                for (ub.insts.items) |iid| {
                    simplify_cfg.rewriteOperands(func, iid, val_map);
                }
            }

            total_unrolled += 1;
        }
    }

    return total_unrolled;
}

/// Fully unrolls small 2-block early-exit counted loops (`2 <= trip_count <= 18`, total
/// unrolled instruction budget `<= 160`) in either:
/// - **Post-rotated shape** (the exact output of `rotateLoops` on `http1.zest:eqIgnoreCaseLower`):
///   `header(iv) -> br_if(early_cond, early_bb, latch)`
///   `latch()    -> iv_next = iv + 1; br_if(iv_next < const_lim, header(iv_next), normal_bb)`
/// - **Pre-test shape**:
///   `header(iv) -> br_if(iv < const_lim, body, normal_bb)`
///   `body()     -> iv_next = iv + 1; br_if(early_cond, early_bb, header(iv_next))`
///
/// Why: Full unrolling turns `i` into constants `0, 1, ..., len-1`, enabling `gvn.foldConstUavLoads`
/// to fold immutable `.rodata` string literals directly into `cmpb $imm` instructions.
fn tryUnrollEarlyExit2BlockLoop(
    gpa: Allocator,
    func: *Func,
    cfg: *const Cfg,
    header: BlockId,
    lblocks: []const BlockId,
) Allocator.Error!bool {
    if (header.index() == 0) return false;
    const other: BlockId = if (lblocks[0] == header) lblocks[1] else lblocks[0];
    if (other == header or other.index() == 0) return false;

    const hdr_blk = func.blockConst(header);
    const oth_blk = func.blockConst(other);
    if (hdr_blk.params.items.len == 0 or oth_blk.params.items.len != 0) return false;
    if (hdr_blk.insts.items.len == 0 or oth_blk.insts.items.len == 0) return false;

    // Require `other` to have exactly 1 predecessor (`header`), and `header` to have
    // exactly 1 external predecessor `pre_bb` plus 1 internal predecessor (`other`).
    const oth_preds = cfg.preds(other);
    if (oth_preds.len != 1 or oth_preds[0] != header) return false;
    var pre_bb: BlockId = .none;
    var ext_preds: usize = 0;
    var back_preds: usize = 0;
    for (cfg.preds(header)) |p| {
        if (p == other) {
            back_preds += 1;
        } else {
            ext_preds += 1;
            pre_bb = p;
        }
    }
    if (ext_preds != 1 or back_preds != 1 or pre_bb == .none or pre_bb == header or pre_bb == other) return false;

    // Extract `init_args` from `pre_bb -> header`.
    const pre_tid = func.blockConst(pre_bb).terminator() orelse return false;
    const pre_term = func.instConst(pre_tid);
    const init_args_range: ir.ExtraRange = switch (pre_term.op) {
        .jmp => blk: {
            if (pre_term.data.jmp.target != header) return false;
            break :blk pre_term.data.jmp.args;
        },
        .br_if => blk: {
            const pbr = func.getBrIf(pre_term.data.br_if.payload);
            if ((pbr.then_bb == header) == (pbr.else_bb == header)) return false;
            break :blk if (pbr.then_bb == header) pbr.then_args else pbr.else_args;
        },
        else => return false,
    };
    const init_args = func.extraInsts(init_args_range);
    if (init_args.len != hdr_blk.params.items.len) return false;

    const hdr_n_body = hdr_blk.insts.items.len - 1;
    const oth_n_body = oth_blk.insts.items.len - 1;
    if (hdr_n_body + oth_n_body == 0 or hdr_n_body + oth_n_body > 80) return false;

    const hdr_tid = hdr_blk.insts.items[hdr_n_body];
    const oth_tid = oth_blk.insts.items[oth_n_body];
    const hdr_term = func.instConst(hdr_tid);
    const oth_term = func.instConst(oth_tid);
    if (hdr_term.op != .br_if or oth_term.op != .br_if) return false;
    const hbr = func.getBrIf(hdr_term.data.br_if.payload);
    const obr = func.getBrIf(oth_term.data.br_if.payload);

    // Detect post-rotated vs pre-test shape.
    const Shape = enum { rotated, pretest };
    var shape: Shape = undefined;
    var early_cond: InstId = .none;
    var early_is_then = false;
    var early_bb: BlockId = .none;
    var early_args_range: ir.ExtraRange = .{};
    var loop_cond_id: InstId = .none;
    var loop_cond_block: BlockId = .none;
    var back_is_then = false;
    var normal_bb: BlockId = .none;
    var exit_args_range: ir.ExtraRange = .{};
    var back_args_range: ir.ExtraRange = .{};

    if (!(((hbr.then_bb == other) != (hbr.else_bb == other)) and
        ((obr.then_bb == header) != (obr.else_bb == header))))
    {
        return false;
    }

    // Default to post-rotated shape: `header` checks early exit, `other` (latch) checks loop bound.
    shape = .rotated;
    {
        const cont_is_then = (hbr.then_bb == other);
        if (cont_is_then and hbr.then_args.len != 0) return false;
        if (!cont_is_then and hbr.else_args.len != 0) return false;
        early_is_then = !cont_is_then;
        early_bb = if (early_is_then) hbr.then_bb else hbr.else_bb;
        early_args_range = if (early_is_then) hbr.then_args else hbr.else_args;
        early_cond = hdr_term.data.br_if.cond;

        back_is_then = (obr.then_bb == header);
        normal_bb = if (back_is_then) obr.else_bb else obr.then_bb;
        exit_args_range = if (back_is_then) obr.else_args else obr.then_args;
        back_args_range = if (back_is_then) obr.then_args else obr.else_args;
        loop_cond_id = oth_term.data.br_if.cond;
        loop_cond_block = other;
    }

    // Refine rotated vs pretest by checking where the counted bound `icmp` lives.
    const oth_cond = func.instConst(oth_term.data.br_if.cond);
    const oth_has_const = oth_cond.block == other and oth_cond.op == .icmp and
        (func.instConst(oth_cond.data.icmp.a).op == .iconst or func.instConst(oth_cond.data.icmp.b).op == .iconst);
    if (oth_has_const) {
        shape = .rotated;
    } else if (func.instConst(hdr_term.data.br_if.cond).op == .icmp and
        (func.instConst(func.instConst(hdr_term.data.br_if.cond).data.icmp.a).op == .block_param or
            func.instConst(func.instConst(hdr_term.data.br_if.cond).data.icmp.b).op == .block_param))
    {
        shape = .pretest;
        const body_is_then = (hbr.then_bb == other);
        if (body_is_then and hbr.then_args.len != 0) return false;
        if (!body_is_then and hbr.else_args.len != 0) return false;
        loop_cond_id = hdr_term.data.br_if.cond;
        loop_cond_block = header;
        back_is_then = body_is_then;
        normal_bb = if (body_is_then) hbr.else_bb else hbr.then_bb;
        exit_args_range = if (body_is_then) hbr.else_args else hbr.then_args;

        const cont_is_then = (obr.then_bb == header);
        early_is_then = !cont_is_then;
        early_bb = if (early_is_then) obr.then_bb else obr.else_bb;
        early_args_range = if (early_is_then) obr.then_args else obr.else_args;
        back_args_range = if (cont_is_then) obr.then_args else obr.else_args;
        early_cond = oth_term.data.br_if.cond;
    }

    if (early_bb == header or early_bb == other or normal_bb == header or normal_bb == other) return false;
    const back_args = func.extraInsts(back_args_range);
    if (back_args.len != hdr_blk.params.items.len) return false;

    // Match counted loop bound `icmp` against constant `limit`.
    const cond_inst = func.instConst(loop_cond_id);
    if (cond_inst.op != .icmp) return false;
    var eff_cond = if (back_is_then) cond_inst.data.icmp.cond else cond_inst.data.icmp.cond.invert();
    var cmp_lhs = cond_inst.data.icmp.a;
    var cmp_rhs = cond_inst.data.icmp.b;
    if (func.instConst(cmp_lhs).op == .iconst and func.instConst(cmp_rhs).op != .iconst) {
        std.mem.swap(InstId, &cmp_lhs, &cmp_rhs);
        eff_cond = eff_cond.swap();
    }
    if (eff_cond != .ult and eff_cond != .ne and eff_cond != .slt) return false;
    const limit_inst = func.instConst(cmp_rhs);
    if (limit_inst.op != .iconst) return false;

    var iv_param: InstId = .none;
    var iv_ty: ScalarType = .i64;
    if (shape == .rotated) {
        if (cond_inst.block != loop_cond_block) return false;
        const iv_next_inst = func.instConst(cmp_lhs);
        if (iv_next_inst.op != .add or iv_next_inst.block != other) return false;
        iv_ty = iv_next_inst.ty;
        const iv_bits = iv_ty.bitSize(func.target);
        if (iv_bits < 8 or iv_bits > 64) return false;
        const iv_mask: u64 = if (iv_bits == 64) std.math.maxInt(u64) else (@as(u64, 1) << @intCast(iv_bits)) - 1;
        const add_a = func.instConst(iv_next_inst.data.bin.a);
        const add_b = func.instConst(iv_next_inst.data.bin.b);
        if (add_b.op == .iconst and (add_b.data.imm64 & iv_mask) == 1) {
            iv_param = iv_next_inst.data.bin.a;
        } else if (add_a.op == .iconst and (add_a.data.imm64 & iv_mask) == 1) {
            iv_param = iv_next_inst.data.bin.b;
        } else return false;
        var found_idx: ?usize = null;
        for (hdr_blk.params.items, 0..) |pid, pi| {
            if (pid == iv_param) {
                found_idx = pi;
                break;
            }
        }
        const idx_iv = found_idx orelse return false;
        if (back_args[idx_iv] != cmp_lhs) return false;
    } else {
        // Pre-test shape: `cmp_lhs` is `iv_param` directly; `back_args[idx_iv]` is `add(iv_param, 1)` in `other`.
        iv_param = cmp_lhs;
        var found_idx: ?usize = null;
        for (hdr_blk.params.items, 0..) |pid, pi| {
            if (pid == iv_param) {
                found_idx = pi;
                break;
            }
        }
        const idx_iv = found_idx orelse return false;
        const iv_next_id = back_args[idx_iv];
        const iv_next_inst = func.instConst(iv_next_id);
        if (iv_next_inst.op != .add or iv_next_inst.block != other) return false;
        iv_ty = iv_next_inst.ty;
        const iv_bits = iv_ty.bitSize(func.target);
        if (iv_bits < 8 or iv_bits > 64) return false;
        const iv_mask: u64 = if (iv_bits == 64) std.math.maxInt(u64) else (@as(u64, 1) << @intCast(iv_bits)) - 1;
        const add_a = func.instConst(iv_next_inst.data.bin.a);
        const add_b = func.instConst(iv_next_inst.data.bin.b);
        const ok_step = (add_a.op == .iconst and (add_a.data.imm64 & iv_mask) == 1 and iv_next_inst.data.bin.b == iv_param) or
            (add_b.op == .iconst and (add_b.data.imm64 & iv_mask) == 1 and iv_next_inst.data.bin.a == iv_param);
        if (!ok_step) return false;
    }

    var iv_idx: usize = 0;
    for (hdr_blk.params.items, 0..) |pid, pi| {
        if (pid == iv_param) {
            iv_idx = pi;
            break;
        }
    }
    const init_inst = func.instConst(init_args[iv_idx]);
    if (init_inst.op != .iconst) return false;

    const iv_bits = iv_ty.bitSize(func.target);
    const iv_mask: u64 = if (iv_bits == 64) std.math.maxInt(u64) else (@as(u64, 1) << @intCast(iv_bits)) - 1;
    const trip_count: u64 = switch (eff_cond) {
        .ult, .ne => blk: {
            const init_u = init_inst.data.imm64 & iv_mask;
            const lim_u = limit_inst.data.imm64 & iv_mask;
            if (init_u >= lim_u) return false;
            break :blk lim_u - init_u;
        },
        .slt => blk: {
            const sh: u6 = @intCast(64 - iv_bits);
            const init_s: i64 = @as(i64, @bitCast(init_inst.data.imm64 << sh)) >> sh;
            const lim_s: i64 = @as(i64, @bitCast(limit_inst.data.imm64 << sh)) >> sh;
            if (init_s >= lim_s) return false;
            break :blk @as(u64, @bitCast(lim_s)) -% @as(u64, @bitCast(init_s));
        },
        else => unreachable,
    };
    // Allow up to 18 iterations (covers HTTP/1.1 "transfer-encoding" length 17!)
    // capped strictly by total unrolled instruction count <= 160.
    if (trip_count < 2 or trip_count > 18) return false;
    if ((hdr_n_body + oth_n_body) * trip_count > 160) return false;

    // Verify instruction safety for cloning.
    for (hdr_blk.insts.items[0..hdr_n_body]) |iid| {
        const inst = func.instConst(iid);
        if (shape == .pretest) {
            if (!isSafeToDuplicateInHeader(inst)) return false;
        } else {
            if (!isSafeToUnrollInst(inst)) return false;
        }
    }
    for (oth_blk.insts.items[0..oth_n_body]) |iid| {
        if (!isSafeToUnrollInst(func.instConst(iid))) return false;
    }

    // Soundness guard: NO block outside `{header, other}` may directly reference any block param
    // or instruction defined inside `{header, other}` (only edge args on exit edges are allowed,
    // and they are remapped per iteration!).
    const num_insts_orig = func.insts.items.len;
    const is_loop_def = try gpa.alloc(bool, num_insts_orig);
    defer gpa.free(is_loop_def);
    @memset(is_loop_def, false);
    for (hdr_blk.params.items) |pid| is_loop_def[pid.index()] = true;
    for (hdr_blk.insts.items[0..hdr_n_body]) |iid| is_loop_def[iid.index()] = true;
    for (oth_blk.insts.items[0..oth_n_body]) |iid| is_loop_def[iid.index()] = true;

    const ExtRefCtx = struct {
        defs: []const bool,
        found: bool = false,
        fn check(c: *@This(), op_id: InstId) error{}!void {
            if (op_id != .none and op_id.index() < c.defs.len and c.defs[op_id.index()]) {
                c.found = true;
            }
        }
    };
    var ext_ctx: ExtRefCtx = .{ .defs = is_loop_def };
    for (func.blocks.items, 0..) |ub, ubi| {
        if (ubi == header.index() or ubi == other.index()) continue;
        for (ub.insts.items) |iid| {
            try func.forEachOperand(func.instConst(iid), &ext_ctx, error{}, ExtRefCtx.check);
            if (ext_ctx.found) return false;
        }
    }

    // Snapshot all lists BEFORE mutating `func.insts` / `func.blocks` / `func.extra`.
    const orig_params = try gpa.dupe(InstId, hdr_blk.params.items);
    defer gpa.free(orig_params);
    const orig_hdr_body = try gpa.dupe(InstId, hdr_blk.insts.items[0..hdr_n_body]);
    defer gpa.free(orig_hdr_body);
    const orig_oth_body = try gpa.dupe(InstId, oth_blk.insts.items[0..oth_n_body]);
    defer gpa.free(orig_oth_body);
    const orig_init_args = try gpa.dupe(InstId, init_args);
    defer gpa.free(orig_init_args);
    const orig_back_args = try gpa.dupe(InstId, back_args);
    defer gpa.free(orig_back_args);
    const orig_early_args = try gpa.dupe(InstId, func.extraInsts(early_args_range));
    defer gpa.free(orig_early_args);
    const orig_exit_args = try gpa.dupe(InstId, func.extraInsts(exit_args_range));
    defer gpa.free(orig_exit_args);

    // Clear edge args on `pre_bb -> header` and clear `header`'s params/body and `other`'s body.
    switch (func.instConst(pre_tid).op) {
        .jmp => func.instPtr(pre_tid).data.jmp.args = .empty,
        .br_if => {
            const payload = func.instConst(pre_tid).data.br_if.payload;
            const pbr = func.getBrIf(payload);
            if (pbr.then_bb == header) {
                func.extra.items[payload + 2] = 0;
            } else {
                func.extra.items[payload + 5] = 0;
            }
        },
        else => unreachable,
    }
    func.blockPtr(header).params.clearRetainingCapacity();
    func.blockPtr(header).insts.clearRetainingCapacity();
    func.blockPtr(other).insts.clearRetainingCapacity();

    const val_map = try gpa.alloc(InstId, num_insts_orig);
    defer gpa.free(val_map);
    @memset(val_map, .none);
    for (orig_params, 0..) |pid, pi| val_map[pid.index()] = orig_init_args[pi];

    const iter_params = try gpa.alloc(InstId, orig_params.len);
    defer gpa.free(iter_params);
    var early_buf: std.ArrayListUnmanaged(InstId) = .empty;
    defer early_buf.deinit(gpa);
    var exit_buf: std.ArrayListUnmanaged(InstId) = .empty;
    defer exit_buf.deinit(gpa);

    var cur_bb = header;
    const trips: usize = @intCast(trip_count);
    for (0..trips) |k| {
        if (shape == .rotated) {
            if (k > 0) {
                for (orig_oth_body) |lid| {
                    val_map[lid.index()] = try cloneInstForUnroll(gpa, func, cur_bb, lid, val_map);
                }
                for (orig_back_args, 0..) |arg, pi| iter_params[pi] = remapUnrollVal(arg, val_map);
                for (orig_params, 0..) |pid, pi| val_map[pid.index()] = iter_params[pi];
            }
            for (orig_hdr_body) |hid| {
                val_map[hid.index()] = try cloneInstForUnroll(gpa, func, cur_bb, hid, val_map);
            }
        } else {
            for (orig_hdr_body) |hid| {
                val_map[hid.index()] = try cloneInstForUnroll(gpa, func, cur_bb, hid, val_map);
            }
            for (orig_oth_body) |lid| {
                val_map[lid.index()] = try cloneInstForUnroll(gpa, func, cur_bb, lid, val_map);
            }
        }

        early_buf.clearRetainingCapacity();
        for (orig_early_args) |arg| try early_buf.append(gpa, remapUnrollVal(arg, val_map));
        const next_bb = try func.addBlock(gpa);
        const cond_k = remapUnrollVal(early_cond, val_map);
        if (early_is_then) {
            _ = try func.addBrIf(gpa, cur_bb, cond_k, early_bb, early_buf.items, next_bb, &.{});
        } else {
            _ = try func.addBrIf(gpa, cur_bb, cond_k, next_bb, &.{}, early_bb, early_buf.items);
        }

        if (shape == .pretest) {
            for (orig_back_args, 0..) |arg, pi| iter_params[pi] = remapUnrollVal(arg, val_map);
            for (orig_params, 0..) |pid, pi| val_map[pid.index()] = iter_params[pi];
        }
        cur_bb = next_bb;
    }

    // Emit final fall-through block entering `normal_bb`.
    if (shape == .rotated) {
        for (orig_oth_body) |lid| {
            val_map[lid.index()] = try cloneInstForUnroll(gpa, func, cur_bb, lid, val_map);
        }
    } else {
        for (orig_hdr_body) |hid| {
            val_map[hid.index()] = try cloneInstForUnroll(gpa, func, cur_bb, hid, val_map);
        }
    }
    exit_buf.clearRetainingCapacity();
    for (orig_exit_args) |arg| try exit_buf.append(gpa, remapUnrollVal(arg, val_map));
    _ = try func.addJmp(gpa, cur_bb, normal_bb, exit_buf.items);

    // Terminate dead detached `other` block cleanly so `verify` sees a valid terminator.
    _ = try func.appendInst(gpa, other, .unreach, .void, .{ .none = {} });

    // Detach old template instructions.
    for (orig_params) |pid| func.instPtr(pid).block = .none;
    for (orig_hdr_body) |hid| func.instPtr(hid).block = .none;
    for (orig_oth_body) |lid| func.instPtr(lid).block = .none;
    func.instPtr(hdr_tid).block = .none;
    func.instPtr(oth_tid).block = .none;

    return true;
}

/// Outer-loop unroll-and-jam factor selection for `unrollAndJamLoops`.
///
/// Why: `x2` halves destination memory load/store traffic while `x4` cuts it by 75%
/// when register pressure and load-base budgets permit.
pub const UnrollJamFactor = enum(u8) {
    x2 = 2,
    x4 = 4,

    pub fn count(self: UnrollJamFactor) u32 {
        return @backingInt(self);
    }
};

/// Configuration for `unrollAndJamLoops`.
pub const UnrollJamConfig = struct {
    /// Maximum outer-loop unroll-and-jam factor. Automatically steps down from `.x4`
    /// to `.x2` (or skips) when load-base count, live broadcast pressure, or body size
    /// budgets would risk vector/GP spills.
    max_factor: UnrollJamFactor = .x4,
};

/// Summary statistics returned by `unrollAndJamLoops`.
pub const UnrollJamStats = struct {
    loops_jammed: u32 = 0,
    total_factor: u32 = 0,

    pub fn changedAny(self: UnrollJamStats) bool {
        return self.loops_jammed > 0;
    }
};

/// Polarity and signedness of a canonical counted loop guard (`iv < limit`).
const CountedBoundKind = enum {
    unsigned_lt,
    signed_lt,
};

/// Verified 2-level nested accumulation loop matched by `matchUnrollJamNest`.
///
/// Represents the canonical pre-vectorization shape:
///   `k_hdr(k) -> [k_body ->] j_hdr(j) <-> j_body -> k_latch -> k_hdr(k + 1)`
/// where `j_body` accumulates into a `k`-invariant, `j`-injective destination element
/// `dst[j] = f(dst[j], rhs(k, j))` with proven alias disjointness against every other
/// load in both `k_body` and `j_body`.
const MatchedUnrollJamNest = struct {
    k_hdr: BlockId,
    k_body: ?BlockId,
    j_hdr: BlockId,
    j_body: BlockId,
    k_latch: BlockId,
    k_iv: InstId,
    k_ty: ScalarType,
    k_bound_kind: CountedBoundKind,
    k_lim: InstId,
    k_lim_in_hdr_const: ?u64,
    j_iv: InstId,
    j_ty: ScalarType,
    j_bound_kind: CountedBoundKind,
    j_init: InstId,
    j_lim: InstId,
    /// Non-null iff `j_lim` is an `iconst` defined directly inside `j_hdr` (so `j_main_hdr`
    /// must materialize its own `iconst` and remap any `j_body` uses to it).
    j_lim_in_j_hdr_const: ?u64,
    j_next_id: InstId,
    acc_load_id: InstId,
    store_id: InstId,
    store_val_id: InstId,
    dst_ptr: InstId,
    dst_off: i32,
    uf: u32,
};

/// Matches a canonical counted `<` comparison (`iv < limit` or swapped/inverted forms)
/// given whether the loop body is on the `then` branch of `br_if`.
fn matchStrictLtBound(
    cond_inst: *const Inst,
    iv_id: InstId,
    body_on_then: bool,
) ?struct { kind: CountedBoundKind, limit: InstId } {
    if (cond_inst.op != .icmp) return null;
    const eff_cond = if (body_on_then) cond_inst.data.icmp.cond else cond_inst.data.icmp.cond.invert();
    const a = cond_inst.data.icmp.a;
    const b = cond_inst.data.icmp.b;
    if (a == iv_id) {
        return switch (eff_cond) {
            .ult => .{ .kind = .unsigned_lt, .limit = b },
            .slt => .{ .kind = .signed_lt, .limit = b },
            else => null,
        };
    }
    if (b == iv_id) {
        return switch (eff_cond) {
            .ugt => .{ .kind = .unsigned_lt, .limit = a },
            .sgt => .{ .kind = .signed_lt, .limit = a },
            else => null,
        };
    }
    return null;
}

/// Returns true iff `inst` is safe to clone and reorder across jammed outer-loop iterations.
///
/// Why separate from `isSafeToDuplicateInHeader`: loop rotation preserves dynamic execution
/// order of header instructions, whereas unroll-and-jam executes outer preamble iterations
/// `k+1..k+uf-1` before inner loop `k` and jams `j`-body steps across `dst` stores.
/// Therefore trapping casts (`.float_to_int_s`/`.float_to_int_u`, `may_trap = true`) and
/// `.vload_ext` (which would bypass `.load`-only alias verification) MUST be rejected.
fn isSafeForUnrollJam(inst: *const Inst) bool {
    return switch (inst.op) {
        .block_param,
        .call_arg_addr,
        .ret_addr,
        .a64_xpaclri,
        .gpu_builtin,
        .gpu_push_const,
        .gpu_shared_ptr,
        .gpu_mma_extract,
        .gpu_ldmatrix_extract,
        .float_to_int_s,
        .float_to_int_u,
        .vload_ext,
        => false,
        .load => inst.memEffect() == .read,
        else => blk: {
            const t = inst.op.traits();
            break :blk t.mem_effect == .none and !t.may_trap and !t.is_terminator;
        },
    };
}

/// Returns true iff `inst` is `add(iv_id, 1)` or `add(1, iv_id)` in `iv_ty`.
fn isUnitStepAdd(func: *const Func, inst_id: InstId, iv_id: InstId, iv_ty: ScalarType) bool {
    const inst = func.instConst(inst_id);
    if (inst.op != .add or inst.ty != iv_ty) return false;
    const bits = iv_ty.bitSize(func.target);
    const mask: u64 = if (bits == 64) std.math.maxInt(u64) else (@as(u64, 1) << @intCast(bits)) - 1;
    const a = func.instConst(inst.data.bin.a);
    const b = func.instConst(inst.data.bin.b);
    return (inst.data.bin.a == iv_id and b.op == .iconst and (b.data.imm64 & mask) == 1) or
        (inst.data.bin.b == iv_id and a.op == .iconst and (a.data.imm64 & mask) == 1);
}

/// Verifies that `ptr_id` addresses distinct, non-overlapping `store_size`-byte elements
/// for every distinct inner IV value `j_iv`, with a base pointer strictly dominating `k_hdr`
/// (invariant in both outer `k` and inner `j`).
///
/// Why: Jamming outer iterations `k..k+uf-1` inside the `j` loop requires zero loop-carried
/// dependence across `j` on `dst`. If two distinct `j` values could overlap (e.g. a 1-byte
/// stride on an 8-byte `f64` store), jamming would evaluate `k+1` at `j` before `k` at `j+1`
/// and corrupt overlapping bytes.
fn isInjectiveKInvariantDstPtr(
    func: *const Func,
    cfg: *const Cfg,
    k_hdr: BlockId,
    j_body: BlockId,
    j_iv: InstId,
    j_ty: ScalarType,
    ptr_id: InstId,
    store_size: u32,
) bool {
    const ptr_inst = func.instConst(ptr_id);
    if (ptr_inst.op != .ptr_add or ptr_inst.block != j_body) return false;

    const base_id = ptr_inst.data.bin.a;
    const off_id = ptr_inst.data.bin.b;
    const base_blk = func.instConst(base_id).block;
    if (base_blk == .none or base_blk == k_hdr or !cfg.dominates(base_blk, k_hdr)) return false;

    const ptr_int_ty = func.target.ptrIntType();
    const off_inst = func.instConst(off_id);
    if (off_inst.ty != ptr_int_ty) return false;

    const matchesJExt = struct {
        fn check(f: *const Func, jb: BlockId, jiv: InstId, jty: ScalarType, pty: ScalarType, cand: InstId) bool {
            if (cand == jiv and jty == pty) return true;
            const ci = f.instConst(cand);
            if (ci.block != jb) return false;
            return (ci.op == .zext or ci.op == .sext) and ci.data.un.a == jiv and jty == .i32;
        }
    }.check;

    // 1. Direct 1-byte stride (`ptr_add(base, j_ext)`) valid only for 1-byte stores.
    if (matchesJExt(func, j_body, j_iv, j_ty, ptr_int_ty, off_id)) {
        return store_size == 1;
    }
    if (off_inst.block != j_body) return false;

    // 2. Power-of-two shift stride (`shl(j_ext, c)` with `2^c >= store_size` and `c <= 6`).
    if (off_inst.op == .shl and matchesJExt(func, j_body, j_iv, j_ty, ptr_int_ty, off_inst.data.bin.a)) {
        const sh_i = func.instConst(off_inst.data.bin.b);
        if (sh_i.op == .iconst and sh_i.data.imm64 <= 6) {
            const stride: u64 = @as(u64, 1) << @intCast(sh_i.data.imm64);
            return stride >= store_size;
        }
        return false;
    }

    // 3. Constant multiply stride (`mul(j_ext, c)` with `store_size <= c <= 64`).
    if (off_inst.op == .mul) {
        const a_is_j = matchesJExt(func, j_body, j_iv, j_ty, ptr_int_ty, off_inst.data.bin.a);
        const b_is_j = matchesJExt(func, j_body, j_iv, j_ty, ptr_int_ty, off_inst.data.bin.b);
        if (a_is_j) {
            const ci = func.instConst(off_inst.data.bin.b);
            if (ci.op == .iconst and ci.data.imm64 >= store_size and ci.data.imm64 <= 64) return true;
        } else if (b_is_j) {
            const ci = func.instConst(off_inst.data.bin.a);
            if (ci.op == .iconst and ci.data.imm64 >= store_size and ci.data.imm64 <= 64) return true;
        }
    }

    return false;
}

/// Checks whether a candidate 2-level loop nest `(outer_lid, inner_lid)` satisfies every
/// structural, dependence, alias, trap-safety, and register-pressure requirement for
/// outer-loop unroll-and-jam.
fn matchUnrollJamNest(
    gpa: Allocator,
    func: *const Func,
    cfg: *const Cfg,
    aa: *const alias_mod.AliasCtx,
    outer_lid: LoopId,
    inner_lid: LoopId,
    has_unreach_pred: ?[]const bool,
    config: UnrollJamConfig,
) Allocator.Error!?MatchedUnrollJamNest {
    const outer_lp = cfg.loops[outer_lid.index()];
    const inner_lp = cfg.loops[inner_lid.index()];
    const outer_blocks = cfg.loopBlocks(outer_lid);
    const inner_blocks = cfg.loopBlocks(inner_lid);

    if (inner_blocks.len != 2) return null;
    if (outer_blocks.len != 4 and outer_blocks.len != 5) return null;

    const k_hdr = outer_lp.header;
    const j_hdr = inner_lp.header;
    if (k_hdr.index() == 0 or j_hdr.index() == 0 or k_hdr == j_hdr) return null;
    if (has_unreach_pred) |u| {
        if (u[k_hdr.index()]) return null;
    }

    // Require `inner_lid` to be the sole child loop of `outer_lid` and to be innermost.
    for (cfg.loops, 0..) |lp, li| {
        if (lp.parent == inner_lid) return null;
        if (lp.parent == outer_lid and li != inner_lid.index()) return null;
    }

    const outer_latches = cfg.loopLatches(outer_lid);
    const inner_latches = cfg.loopLatches(inner_lid);
    if (outer_latches.len != 1 or inner_latches.len != 1) return null;
    const k_latch = outer_latches[0];
    const j_body = inner_latches[0];
    if (k_latch == k_hdr or j_body == j_hdr) return null;
    if (j_body != inner_blocks[0] and j_body != inner_blocks[1]) return null;

    // Identify optional `k_body` block (present in 5-block nests like `matmulF64`).
    var k_body_opt: ?BlockId = null;
    if (outer_blocks.len == 5) {
        for (outer_blocks) |b| {
            if (b != k_hdr and b != j_hdr and b != j_body and b != k_latch) {
                k_body_opt = b;
                break;
            }
        }
        if (k_body_opt == null) return null;
    }

    // Verify `k_hdr` predecessors: >= 1 external pred (all `.jmp` or `.br_if`), plus `k_latch`.
    const k_hdr_blk = func.blockConst(k_hdr);
    if (k_hdr_blk.params.items.len != 1) return null;
    const k_iv = k_hdr_blk.params.items[0];
    const ptr_int_ty = func.target.ptrIntType();
    const k_ty = func.instConst(k_iv).ty;
    if (k_ty != ptr_int_ty and k_ty != .i32) return null;

    var ext_preds: usize = 0;
    var single_ext_pred: BlockId = .none;
    var saw_k_latch = false;
    for (cfg.preds(k_hdr)) |p| {
        if (p == k_latch) {
            saw_k_latch = true;
            continue;
        }
        if (p == k_hdr or p == j_hdr or p == j_body or (k_body_opt != null and p == k_body_opt.?)) {
            return null;
        }
        const pt_id = func.blockConst(p).terminator() orelse return null;
        const pt = func.instConst(pt_id);
        switch (pt.op) {
            .jmp => {
                if (pt.data.jmp.target != k_hdr or func.extraInsts(pt.data.jmp.args).len != 1) return null;
            },
            .br_if => {
                const pbr = func.getBrIf(pt.data.br_if.payload);
                if (pbr.then_bb == k_hdr and func.extraInsts(pbr.then_args).len != 1) return null;
                if (pbr.else_bb == k_hdr and func.extraInsts(pbr.else_args).len != 1) return null;
            },
            else => return null,
        }
        ext_preds += 1;
        single_ext_pred = p;
    }
    if (!saw_k_latch or ext_preds == 0) return null;

    // Inspect `k_hdr` terminator: `br_if cond_k, k_entry, outer_exit`.
    const k_term_id = k_hdr_blk.terminator() orelse return null;
    const k_term = func.instConst(k_term_id);
    if (k_term.op != .br_if) return null;
    const k_br = func.getBrIf(k_term.data.br_if.payload);
    const k_entry_expected = k_body_opt orelse j_hdr;
    const k_body_on_then: bool = if (k_br.then_bb == k_entry_expected and k_br.else_bb != k_entry_expected)
        true
    else if (k_br.else_bb == k_entry_expected and k_br.then_bb != k_entry_expected)
        false
    else
        return null;
    const outer_exit = if (k_body_on_then) k_br.else_bb else k_br.then_bb;
    // `outer_exit` must lie outside `OuterLoop`.
    for (outer_blocks) |ob| {
        if (ob == outer_exit) return null;
    }
    if (k_body_opt != null) {
        const entry_args = if (k_body_on_then) k_br.then_args else k_br.else_args;
        if (entry_args.len != 0) return null;
    }

    const k_cond_id = k_term.data.br_if.cond;
    const k_cond = func.instConst(k_cond_id);
    if (k_cond.block != k_hdr) return null;
    const k_bound = matchStrictLtBound(k_cond, k_iv, k_body_on_then) orelse return null;
    const k_lim = k_bound.limit;
    const k_lim_inst = func.instConst(k_lim);
    var k_lim_in_hdr_const: ?u64 = null;
    if (k_lim_inst.block == k_hdr) {
        if (k_lim_inst.op != .iconst) return null;
        k_lim_in_hdr_const = k_lim_inst.data.imm64;
    } else if (k_lim_inst.block == .none or !cfg.dominates(k_lim_inst.block, k_hdr)) {
        return null;
    }
    // `k_hdr` may contain ONLY `k_cond`, optional `k_lim` iconst, and `k_term`.
    for (k_hdr_blk.insts.items) |iid| {
        if (iid == k_term_id or iid == k_cond_id) continue;
        if (k_lim_in_hdr_const != null and iid == k_lim) continue;
        return null;
    }

    // Verify `k_body` (if present) and extract `j_init`.
    var j_init: InstId = .none;
    if (k_body_opt) |kb| {
        const kb_preds = cfg.preds(kb);
        if (kb_preds.len != 1 or kb_preds[0] != k_hdr) return null;
        const kb_blk = func.blockConst(kb);
        if (kb_blk.params.items.len != 0 or kb_blk.insts.items.len == 0) return null;
        const kb_n_body = kb_blk.insts.items.len - 1;
        if (kb_n_body > 32) return null;
        const kb_tid = kb_blk.insts.items[kb_n_body];
        const kb_term = func.instConst(kb_tid);
        if (kb_term.op != .jmp or kb_term.data.jmp.target != j_hdr) return null;
        const kb_args = func.extraInsts(kb_term.data.jmp.args);
        if (kb_args.len != 1) return null;
        j_init = kb_args[0];

        // Every instruction in `k_body` must be pure/non-trapping or a plain non-volatile/non-atomic load.
        for (kb_blk.insts.items[0..kb_n_body]) |iid| {
            if (!isSafeForUnrollJam(func.instConst(iid))) return null;
        }
    } else {
        const entry_args = func.extraInsts(if (k_body_on_then) k_br.then_args else k_br.else_args);
        if (entry_args.len != 1) return null;
        j_init = entry_args[0];
    }

    // `j_init` must be invariant in `k`: strictly dominates `k_hdr`, or is `k_lim` (remapped
    // via `k_lim_pre`), or is an `iconst` in `k_body` (remapped via `kb_shared_map`).
    const j_init_inst = func.instConst(j_init);
    const j_init_ok = (j_init_inst.block != .none and j_init_inst.block != k_hdr and cfg.dominates(j_init_inst.block, k_hdr)) or
        (k_lim_in_hdr_const != null and j_init == k_lim) or
        (k_body_opt != null and j_init_inst.block == k_body_opt.? and j_init_inst.op == .iconst);
    if (!j_init_ok) return null;

    // Verify `j_hdr` structure and `k`-invariant bound `j_lim` (strictly rejects triangular loops!).
    const j_hdr_preds = cfg.preds(j_hdr);
    if (j_hdr_preds.len != 2) return null;
    const j_pre_expected = k_body_opt orelse k_hdr;
    if (!((j_hdr_preds[0] == j_pre_expected and j_hdr_preds[1] == j_body) or
        (j_hdr_preds[0] == j_body and j_hdr_preds[1] == j_pre_expected)))
    {
        return null;
    }
    const j_hdr_blk = func.blockConst(j_hdr);
    if (j_hdr_blk.params.items.len != 1) return null;
    const j_iv = j_hdr_blk.params.items[0];
    const j_ty = func.instConst(j_iv).ty;
    if (j_ty != ptr_int_ty and j_ty != .i32) return null;

    const j_term_id = j_hdr_blk.terminator() orelse return null;
    const j_term = func.instConst(j_term_id);
    if (j_term.op != .br_if) return null;
    const j_br = func.getBrIf(j_term.data.br_if.payload);
    const j_body_on_then: bool = if (j_br.then_bb == j_body and j_br.else_bb == k_latch and j_br.then_args.len == 0 and j_br.else_args.len == 0)
        true
    else if (j_br.else_bb == j_body and j_br.then_bb == k_latch and j_br.then_args.len == 0 and j_br.else_args.len == 0)
        false
    else
        return null;

    const j_cond_id = j_term.data.br_if.cond;
    const j_cond = func.instConst(j_cond_id);
    if (j_cond.block != j_hdr) return null;
    const j_bound = matchStrictLtBound(j_cond, j_iv, j_body_on_then) orelse return null;
    const j_lim = j_bound.limit;
    const j_lim_inst = func.instConst(j_lim);
    var j_lim_in_j_hdr_const: ?u64 = null;
    if (j_lim_inst.block == j_hdr) {
        if (j_lim_inst.op != .iconst) return null;
        j_lim_in_j_hdr_const = j_lim_inst.data.imm64;
    } else if (k_lim_in_hdr_const != null and j_lim == k_lim) {
        // Shared constant bound in `k_hdr` — remapped to `k_lim_pre` in `uj_pre`.
    } else if (k_body_opt != null and j_lim_inst.block == k_body_opt.? and j_lim_inst.op == .iconst) {
        // Constant bound in `k_body` — remapped via `kb_shared_map` in `k_main_body`.
    } else if (j_lim_inst.block == .none or j_lim_inst.block == k_hdr or !cfg.dominates(j_lim_inst.block, k_hdr)) {
        // Rejects `j < k` or any bound computed inside `OuterLoop`!
        return null;
    }
    for (j_hdr_blk.insts.items) |iid| {
        if (iid == j_term_id or iid == j_cond_id) continue;
        if (j_lim_in_j_hdr_const != null and iid == j_lim) continue;
        return null;
    }

    // Verify `k_latch`: sole pred `j_hdr`, 0 params, ONLY `k_next = add(k_iv, 1)` (+ optional `iconst 1`) + `jmp k_hdr(k_next)`.
    const kl_preds = cfg.preds(k_latch);
    if (kl_preds.len != 1 or kl_preds[0] != j_hdr) return null;
    const kl_blk = func.blockConst(k_latch);
    if (kl_blk.params.items.len != 0 or kl_blk.insts.items.len == 0) return null;
    const kl_tid = kl_blk.terminator().?;
    const kl_term = func.instConst(kl_tid);
    if (kl_term.op != .jmp or kl_term.data.jmp.target != k_hdr) return null;
    const kl_args = func.extraInsts(kl_term.data.jmp.args);
    if (kl_args.len != 1) return null;
    const k_next_id = kl_args[0];
    if (func.instConst(k_next_id).block != k_latch or !isUnitStepAdd(func, k_next_id, k_iv, k_ty)) return null;
    for (kl_blk.insts.items) |iid| {
        if (iid == kl_tid or iid == k_next_id) continue;
        const inst = func.instConst(iid);
        if (inst.op == .iconst) continue;
        return null;
    }

    // Verify `j_body`: sole pred `j_hdr`, 0 params, `jmp j_hdr(j_next)`, single store, pure + plain loads only.
    const jb_preds = cfg.preds(j_body);
    if (jb_preds.len != 1 or jb_preds[0] != j_hdr) return null;
    const jb_blk = func.blockConst(j_body);
    if (jb_blk.params.items.len != 0 or jb_blk.insts.items.len < 2) return null;
    const jb_n_body = jb_blk.insts.items.len - 1;
    if (jb_n_body > 40) return null;
    const jb_tid = jb_blk.insts.items[jb_n_body];
    const jb_term = func.instConst(jb_tid);
    if (jb_term.op != .jmp or jb_term.data.jmp.target != j_hdr) return null;
    const jb_args = func.extraInsts(jb_term.data.jmp.args);
    if (jb_args.len != 1) return null;
    const j_next_id = jb_args[0];
    if (func.instConst(j_next_id).block != j_body or !isUnitStepAdd(func, j_next_id, j_iv, j_ty)) return null;

    var store_id: InstId = .none;
    for (jb_blk.insts.items[0..jb_n_body]) |iid| {
        const inst = func.instConst(iid);
        if (inst.op == .store) {
            if (inst.memEffect() != .write) return null;
            if (store_id != .none) return null; // Only single-store accumulation loops.
            store_id = iid;
        } else if (!isSafeForUnrollJam(inst)) {
            return null;
        }
    }
    if (store_id == .none) return null;

    const store_inst = func.instConst(store_id);
    const dst_ptr = store_inst.data.store.ptr;
    const dst_off = store_inst.data.store.off;
    const store_val_id = store_inst.data.store.val;
    const store_val_ty = func.instConst(store_val_id).ty;
    if (store_val_ty == .void or store_val_ty.isVector()) return null;
    const store_size = store_val_ty.byteSize(func.target);
    if (store_size != 1 and store_size != 2 and store_size != 4 and store_size != 8) return null;

    // Verify `dst_ptr` is `k`-invariant and strictly injective in `j` with stride >= `store_size`.
    if (!isInjectiveKInvariantDstPtr(func, cfg, k_hdr, j_body, j_iv, j_ty, dst_ptr, store_size)) {
        return null;
    }

    // Locate the unique accumulation load `acc_load` reading `[dst_ptr + dst_off]` with type `store_val_ty`,
    // and verify every OTHER load in `j_body` and `k_body` is mathematically proven disjoint from `dst`.
    var acc_load_id: InstId = .none;
    for (jb_blk.insts.items[0..jb_n_body]) |iid| {
        const inst = func.instConst(iid);
        if (inst.op != .load) continue;
        if (inst.data.load.ptr == dst_ptr and inst.data.load.off == dst_off and inst.ty == store_val_ty) {
            if (acc_load_id != .none) return null; // Ambiguous duplicate load of dst[j].
            acc_load_id = iid;
        } else {
            const ld_size = inst.ty.byteSize(func.target);
            if (aa.mayStoreClobber(dst_ptr, dst_off, store_size, inst.data.load.ptr, inst.data.load.off, ld_size, inst.data.load.flags)) {
                return null;
            }
        }
    }
    if (acc_load_id == .none or store_val_id == acc_load_id) return null;

    if (k_body_opt) |kb| {
        const kb_blk = func.blockConst(kb);
        for (kb_blk.insts.items[0 .. kb_blk.insts.items.len - 1]) |iid| {
            const inst = func.instConst(iid);
            if (inst.op != .load) continue;
            const ld_size = inst.ty.byteSize(func.target);
            if (aa.mayStoreClobber(dst_ptr, dst_off, store_size, inst.data.load.ptr, inst.data.load.off, ld_size, inst.data.load.flags)) {
                return null;
            }
        }
    }

    // Verify no instruction in `{k_body, j_hdr, j_body, k_latch}` or non-param inst in `k_hdr`
    // escapes `OuterLoop`, and no instruction in `{j_hdr, j_body}` escapes `InnerLoop`.
    {
        const EscapeCtx = struct {
            func: *const Func,
            k_hdr: BlockId,
            k_body: ?BlockId,
            j_hdr: BlockId,
            j_body: BlockId,
            k_latch: BlockId,
            cur_blk: BlockId = .none,
            bad: bool = false,

            fn inOuter(self: *const @This(), b: BlockId) bool {
                return b == self.k_hdr or b == self.j_hdr or b == self.j_body or b == self.k_latch or
                    (self.k_body != null and b == self.k_body.?);
            }

            fn inInner(self: *const @This(), b: BlockId) bool {
                return b == self.j_hdr or b == self.j_body;
            }

            fn visit(self: *@This(), ref: InstId) error{}!void {
                if (self.bad or ref == .none) return;
                const inst = self.func.instConst(ref);
                const db = inst.block;
                if (self.inInner(db) and !self.inInner(self.cur_blk)) {
                    self.bad = true;
                    return;
                }
                if (self.inOuter(db) and !self.inOuter(self.cur_blk)) {
                    // `k_hdr`'s block param `k_iv` may escape because `k_hdr` remains the
                    // sole exit block dominating `outer_exit`; all other defs may not escape.
                    if (!(db == self.k_hdr and inst.op == .block_param)) {
                        self.bad = true;
                    }
                }
            }
        };
        var ectx: EscapeCtx = .{
            .func = func,
            .k_hdr = k_hdr,
            .k_body = k_body_opt,
            .j_hdr = j_hdr,
            .j_body = j_body,
            .k_latch = k_latch,
        };
        for (func.blocks.items, 0..) |*blk, bi| {
            ectx.cur_blk = BlockId.fromIndex(@intCast(bi));
            for (blk.insts.items) |iid| {
                func.forEachOperand(func.instConst(iid), &ectx, error{}, EscapeCtx.visit) catch unreachable;
                if (ectx.bad) return null;
            }
        }
    }

    // Reject any reference inside `k_body` or `j_body` to non-remapped header instructions
    // (`k_cond_id`, `j_cond_id`, etc.) which live in the original headers and do not dominate
    // the newly emitted jammed blocks.
    {
        const HdrRefCheck = struct {
            func: *const Func,
            k_hdr: BlockId,
            j_hdr: BlockId,
            k_iv: InstId,
            j_iv: InstId,
            k_lim_remapped: InstId,
            j_lim_remapped: InstId,
            bad: bool = false,
            fn visit(self: *@This(), ref: InstId) error{}!void {
                if (self.bad or ref == .none) return;
                const db = self.func.instConst(ref).block;
                if (db == self.k_hdr and ref != self.k_iv and ref != self.k_lim_remapped) {
                    self.bad = true;
                } else if (db == self.j_hdr and ref != self.j_iv and ref != self.j_lim_remapped) {
                    self.bad = true;
                }
            }
        };
        var hrc: HdrRefCheck = .{
            .func = func,
            .k_hdr = k_hdr,
            .j_hdr = j_hdr,
            .k_iv = k_iv,
            .j_iv = j_iv,
            .k_lim_remapped = if (k_lim_in_hdr_const != null) k_lim else .none,
            .j_lim_remapped = if (j_lim_in_j_hdr_const != null) j_lim else .none,
        };
        if (k_body_opt) |kb| {
            for (func.blockConst(kb).insts.items) |iid| {
                func.forEachOperand(func.instConst(iid), &hrc, error{}, HdrRefCheck.visit) catch unreachable;
                if (hrc.bad) return null;
            }
        }
        for (jb_blk.insts.items) |iid| {
            func.forEachOperand(func.instConst(iid), &hrc, error{}, HdrRefCheck.visit) catch unreachable;
            if (hrc.bad) return null;
        }
    }

    // Verify `store_val_id` actually depends on `acc_load_id` (true accumulation, not pure overwrite)
    // and compute exact `k`-dependence starting ONLY from `k_iv` so `k`-invariant instructions in
    // `k_body` (e.g. unhoisted small `iconst`s like `3` or `1`) stay shared and never taint `dst_ptr`
    // or `j_next_id` or inflate `k_live_scalars`.
    const num_insts = func.insts.items.len;
    const dep_acc = try gpa.alloc(bool, num_insts);
    defer gpa.free(dep_acc);
    @memset(dep_acc, false);
    dep_acc[acc_load_id.index()] = true;

    const dep_k = try gpa.alloc(bool, num_insts);
    defer gpa.free(dep_k);
    @memset(dep_k, false);
    dep_k[k_iv.index()] = true;

    const KbDepProp = struct {
        dep_k: []const bool,
        hit_k: bool = false,
        fn visit(self: *@This(), op_id: InstId) error{}!void {
            if (op_id != .none and op_id.index() < self.dep_k.len and self.dep_k[op_id.index()]) {
                self.hit_k = true;
            }
        }
    };
    if (k_body_opt) |kb| {
        const kb_blk = func.blockConst(kb);
        for (kb_blk.insts.items[0 .. kb_blk.insts.items.len - 1]) |iid| {
            var kdp: KbDepProp = .{ .dep_k = dep_k };
            func.forEachOperand(func.instConst(iid), &kdp, error{}, KbDepProp.visit) catch unreachable;
            if (kdp.hit_k) dep_k[iid.index()] = true;
        }
    }

    const used_k_in_j = try gpa.alloc(bool, num_insts);
    defer gpa.free(used_k_in_j);
    @memset(used_k_in_j, false);

    const DepCheck = struct {
        dep_acc: []const bool,
        dep_k: []const bool,
        used_k_in_j: []bool,
        k_iv: InstId,
        k_body: ?BlockId,
        func: *const Func,
        hit_acc: bool = false,
        hit_k: bool = false,
        fn visit(self: *@This(), op_id: InstId) error{}!void {
            if (op_id == .none) return;
            if (self.dep_acc[op_id.index()]) self.hit_acc = true;
            if (self.dep_k[op_id.index()]) self.hit_k = true;
            if (self.dep_k[op_id.index()] and
                (op_id == self.k_iv or (self.k_body != null and self.func.instConst(op_id).block == self.k_body.?)))
            {
                self.used_k_in_j[op_id.index()] = true;
            }
        }
    };

    var k_dep_j_loads: u32 = 0;
    var k_inv_j_loads: u32 = 0;
    for (jb_blk.insts.items[0..jb_n_body]) |iid| {
        if (iid == acc_load_id or iid == store_id) continue;
        var dc: DepCheck = .{
            .dep_acc = dep_acc,
            .dep_k = dep_k,
            .used_k_in_j = used_k_in_j,
            .k_iv = k_iv,
            .k_body = k_body_opt,
            .func = func,
        };
        func.forEachOperand(func.instConst(iid), &dc, error{}, DepCheck.visit) catch unreachable;
        if (dc.hit_acc) dep_acc[iid.index()] = true;
        if (dc.hit_k) dep_k[iid.index()] = true;
        if (func.instConst(iid).op == .load) {
            if (dc.hit_k) k_dep_j_loads += 1 else k_inv_j_loads += 1;
        }
    }
    if (!dep_acc[store_val_id.index()]) return null;
    if (dep_k[dst_ptr.index()] or dep_acc[dst_ptr.index()]) return null;
    if (dep_k[j_next_id.index()] or dep_acc[j_next_id.index()]) return null;

    // Count distinct truly `k`-dependent `k_body` / `k_iv` values live across `j_body`.
    var k_live_ptrs: u32 = 0;
    var k_live_scalars: u32 = 0;
    if (used_k_in_j[k_iv.index()]) k_live_scalars += 1;
    if (k_body_opt) |kb| {
        const kb_blk = func.blockConst(kb);
        for (kb_blk.insts.items[0 .. kb_blk.insts.items.len - 1]) |iid| {
            if (!used_k_in_j[iid.index()]) continue;
            if (func.instConst(iid).ty == .ptr) {
                k_live_ptrs += 1;
            } else {
                k_live_scalars += 1;
            }
        }
    }

    // Select register-pressure-aware unroll-and-jam factor (`4` or `2`).
    const kb_len: u32 = if (k_body_opt) |kb| @intCast(func.blockConst(kb).insts.items.len - 1) else 0;
    const jb_len: u32 = @intCast(jb_n_body);
    var uf: u32 = config.max_factor.count();

    // If outer trip count is a known compile-time constant, cap `uf` accordingly.
    if (ext_preds == 1 and k_lim_inst.op == .iconst) {
        const pre_tid = func.blockConst(single_ext_pred).terminator().?;
        const pre_term = func.instConst(pre_tid);
        const k_init_id_opt: ?InstId = switch (pre_term.op) {
            .jmp => func.extraInsts(pre_term.data.jmp.args)[0],
            .br_if => blk: {
                const pbr = func.getBrIf(pre_term.data.br_if.payload);
                if (pbr.then_bb == k_hdr and pbr.else_bb != k_hdr) {
                    break :blk func.extraInsts(pbr.then_args)[0];
                } else if (pbr.else_bb == k_hdr and pbr.then_bb != k_hdr) {
                    break :blk func.extraInsts(pbr.else_args)[0];
                } else break :blk null;
            },
            else => null,
        };
        if (k_init_id_opt) |ki_id| {
            const ki_inst = func.instConst(ki_id);
            if (ki_inst.op == .iconst) {
                const bits = k_ty.bitSize(func.target);
                const mask: u64 = if (bits == 64) std.math.maxInt(u64) else (@as(u64, 1) << @intCast(bits)) - 1;
                const tc_opt: ?u64 = switch (k_bound.kind) {
                    .unsigned_lt => blk: {
                        const lo = ki_inst.data.imm64 & mask;
                        const hi = k_lim_inst.data.imm64 & mask;
                        break :blk if (lo < hi) hi - lo else 0;
                    },
                    .signed_lt => blk: {
                        const sh: u6 = @intCast(64 - bits);
                        const lo_s: i64 = @as(i64, @bitCast(ki_inst.data.imm64 << sh)) >> sh;
                        const hi_s: i64 = @as(i64, @bitCast(k_lim_inst.data.imm64 << sh)) >> sh;
                        break :blk if (lo_s < hi_s) @as(u64, @bitCast(hi_s)) -% @as(u64, @bitCast(lo_s)) else 0;
                    },
                };
                if (tc_opt) |tc| {
                    if (tc < 2) return null;
                    if (tc < uf) uf = 2;
                }
            }
        }
    }

    const fitsBudget = struct {
        fn check(
            cand_uf: u32,
            kinv_ld: u32,
            kdep_ld: u32,
            kl_ptrs: u32,
            kl_sc: u32,
            kbl: u32,
            jbl: u32,
        ) bool {
            const total_load_bases = 1 + kinv_ld + cand_uf * kdep_ld;
            if (total_load_bases > 6) return false;
            if (cand_uf * kl_ptrs > 4) return false;
            if (cand_uf * kl_sc > 4) return false;
            const inst_cap: u32 = if (cand_uf >= 4) 48 else 64;
            if (kbl * cand_uf > inst_cap or jbl * cand_uf > inst_cap) return false;
            return true;
        }
    }.check;

    while (uf >= 2 and !fitsBudget(uf, k_inv_j_loads, k_dep_j_loads, k_live_ptrs, k_live_scalars, kb_len, jb_len)) {
        uf /= 2;
    }
    if (uf < 2) return null;

    return .{
        .k_hdr = k_hdr,
        .k_body = k_body_opt,
        .j_hdr = j_hdr,
        .j_body = j_body,
        .k_latch = k_latch,
        .k_iv = k_iv,
        .k_ty = k_ty,
        .k_bound_kind = k_bound.kind,
        .k_lim = k_lim,
        .k_lim_in_hdr_const = k_lim_in_hdr_const,
        .j_iv = j_iv,
        .j_ty = j_ty,
        .j_bound_kind = j_bound.kind,
        .j_init = j_init,
        .j_lim = j_lim,
        .j_lim_in_j_hdr_const = j_lim_in_j_hdr_const,
        .j_next_id = j_next_id,
        .acc_load_id = acc_load_id,
        .store_id = store_id,
        .store_val_id = store_val_id,
        .dst_ptr = dst_ptr,
        .dst_off = dst_off,
        .uf = uf,
    };
}

/// Emits the jammed main loop (`uj_pre -> k_main_body -> j_main_hdr <-> j_main_body -> k_main_latch`)
/// in front of the original outer loop `m.k_hdr`, reusing `m.k_hdr` unmodified as the remainder
/// epilogue so every exit edge and dominating use of `k_iv` stays intact.
fn emitUnrollAndJam(
    gpa: Allocator,
    func: *Func,
    cfg: *const Cfg,
    m: *const MatchedUnrollJamNest,
) Allocator.Error!void {
    const uf = m.uf;
    assert(uf == 2 or uf == 4);

    // Snapshot external predecessors and body instruction lists before mutating `func`.
    var ext_preds: std.ArrayListUnmanaged(BlockId) = .empty;
    defer ext_preds.deinit(gpa);
    for (cfg.preds(m.k_hdr)) |p| {
        if (p == m.k_latch) continue;
        var dup = false;
        for (ext_preds.items) |prev| {
            if (prev == p) {
                dup = true;
                break;
            }
        }
        if (!dup) try ext_preds.append(gpa, p);
    }

    const kb_insts: []const InstId = if (m.k_body) |kb|
        try gpa.dupe(InstId, func.blockConst(kb).insts.items[0 .. func.blockConst(kb).insts.items.len - 1])
    else
        &.{};
    defer if (kb_insts.len > 0) gpa.free(kb_insts);

    const jb_blk_orig = func.blockConst(m.j_body);
    const jb_insts = try gpa.dupe(InstId, jb_blk_orig.insts.items[0 .. jb_blk_orig.insts.items.len - 1]);
    defer gpa.free(jb_insts);

    const orig_num_insts = func.insts.items.len;
    const store_flags = func.instConst(m.store_id).data.store.flags;

    // Classify `k_body` and `j_body` instructions by true dependence on `k_iv` / `acc_load`:
    // - `is_k_dep[ki]` is true iff `k_body` instruction `ki` transitively depends on `m.k_iv`.
    //   Non-`k`-dependent `k_body` instructions (e.g. unhoisted small `iconst`s) emit ONCE in
    //   `k_main_body` into `kb_shared_map` and are shared across all `uf` steps and `j_main_body`.
    // - `is_step_dep[ji]` is true iff `j_body` instruction `ji` transitively depends on `m.k_iv`,
    //   a `k`-dependent `k_body` instruction, or `acc_load`. Non-dependent `j_body` instructions
    //   (including `dst_ptr` and `j_next_id`) emit ONCE; dependent instructions emit once per jam
    //   step `u = 0..uf-1` threading `acc_load -> cur_acc` in exact left-to-right order!
    const is_k_dep = try gpa.alloc(bool, orig_num_insts);
    defer gpa.free(is_k_dep);
    @memset(is_k_dep, false);
    is_k_dep[m.k_iv.index()] = true;

    const StepDepProp = struct {
        dep: []const bool,
        hit: bool = false,
        fn visit(self: *@This(), op_id: InstId) error{}!void {
            if (op_id != .none and op_id.index() < self.dep.len and self.dep[op_id.index()]) {
                self.hit = true;
            }
        }
    };
    for (kb_insts) |ki| {
        var kdp: StepDepProp = .{ .dep = is_k_dep };
        func.forEachOperand(func.instConst(ki), &kdp, error{}, StepDepProp.visit) catch unreachable;
        if (kdp.hit) is_k_dep[ki.index()] = true;
    }

    const is_step_dep = try gpa.alloc(bool, orig_num_insts);
    defer gpa.free(is_step_dep);
    @memcpy(is_step_dep, is_k_dep);
    is_step_dep[m.acc_load_id.index()] = true;

    for (jb_insts) |iid| {
        if (iid == m.acc_load_id or iid == m.store_id) continue;
        var sdp: StepDepProp = .{ .dep = is_step_dep };
        func.forEachOperand(func.instConst(iid), &sdp, error{}, StepDepProp.visit) catch unreachable;
        if (sdp.hit) is_step_dep[iid.index()] = true;
    }
    assert(!is_step_dep[m.dst_ptr.index()]);
    assert(!is_step_dep[m.j_next_id.index()]);

    // Allocate the 5 new blocks for the unroll-and-jam dispatch and jammed loop nest.
    const uj_pre = try func.addBlock(gpa);
    const k_main_body = try func.addBlock(gpa);
    const j_main_hdr = try func.addBlock(gpa);
    const j_main_body = try func.addBlock(gpa);
    const k_main_latch = try func.addBlock(gpa);

    const k_in = try func.addBlockParam(gpa, uj_pre, m.k_ty);
    const k_m = try func.addBlockParam(gpa, k_main_body, m.k_ty);
    const j_m = try func.addBlockParam(gpa, j_main_hdr, m.j_ty);

    // 1. Redirect all external predecessor edges targeting `m.k_hdr` to `uj_pre`.
    for (ext_preds.items) |ep| {
        const ep_tid = func.blockConst(ep).terminator().?;
        switch (func.instConst(ep_tid).op) {
            .jmp => {
                if (func.instConst(ep_tid).data.jmp.target == m.k_hdr) {
                    func.instPtr(ep_tid).data.jmp.target = uj_pre;
                }
            },
            .br_if => {
                const pl = func.instConst(ep_tid).data.br_if.payload;
                const pbr = func.getBrIf(pl);
                if (pbr.then_bb == m.k_hdr) func.extra.items[pl + 0] = @backingInt(uj_pre);
                if (pbr.else_bb == m.k_hdr) func.extra.items[pl + 3] = @backingInt(uj_pre);
            },
            else => unreachable,
        }
    }

    // 2. Populate `uj_pre`: wrap-free guard `in_bounds & ((k_lim - k_in) >=u uf)`.
    //    `k_main_lim = k_in + ((k_lim - k_in) & ~(uf - 1))` never wraps across the entire
    //    signed/unsigned integer range, and `k_m` hits `k_main_lim` identically on exit.
    const k_lim_pre: InstId = if (m.k_lim_in_hdr_const) |cval|
        try func.addIconst(gpa, uj_pre, m.k_ty, cval)
    else
        m.k_lim;
    const k_bits = m.k_ty.bitSize(func.target);
    const k_mask: u64 = if (k_bits == 64) std.math.maxInt(u64) else (@as(u64, 1) << @intCast(k_bits)) - 1;
    const in_bounds_cond: ir.ICmpCond = switch (m.k_bound_kind) {
        .unsigned_lt => .ult,
        .signed_lt => .slt,
    };
    const in_bounds = try func.appendInst(gpa, uj_pre, .icmp, .i1, .{
        .icmp = .{ .cond = in_bounds_cond, .a = k_in, .b = k_lim_pre },
    });
    const rem_k = try func.appendInst(gpa, uj_pre, .sub, m.k_ty, .{
        .bin = .{ .a = k_lim_pre, .b = k_in },
    });
    const c_uf = try func.addIconst(gpa, uj_pre, m.k_ty, uf);
    const enough = try func.appendInst(gpa, uj_pre, .icmp, .i1, .{
        .icmp = .{ .cond = .uge, .a = rem_k, .b = c_uf },
    });
    const has_main = try func.appendInst(gpa, uj_pre, .bit_and, .i1, .{
        .bin = .{ .a = in_bounds, .b = enough },
    });
    const mask_imm: u64 = (~(@as(u64, uf) - 1)) & k_mask;
    const c_mask = try func.addIconst(gpa, uj_pre, m.k_ty, mask_imm);
    const main_trips = try func.appendInst(gpa, uj_pre, .bit_and, m.k_ty, .{
        .bin = .{ .a = rem_k, .b = c_mask },
    });
    const k_main_lim = try func.appendInst(gpa, uj_pre, .add, m.k_ty, .{
        .bin = .{ .a = k_in, .b = main_trips },
    });
    _ = try func.addBrIf(gpa, uj_pre, has_main, k_main_body, &.{k_in}, m.k_hdr, &.{k_in});

    // 3. Populate `k_main_body(k_m)`:
    //    (a) seed `kb_shared_map` with `k_lim -> k_lim_pre` (when `k_lim` lived in `k_hdr`) and
    //        emit all `k`-invariant `k_body` instructions ONCE,
    //    (b) compute `k_m + 0..uf-1` and clone truly `k`-dependent `k_body` instructions `uf` times.
    const kb_shared_map = try gpa.alloc(InstId, orig_num_insts);
    defer gpa.free(kb_shared_map);
    @memset(kb_shared_map, .none);
    if (m.k_lim_in_hdr_const != null) {
        kb_shared_map[m.k_lim.index()] = k_lim_pre;
    }
    for (kb_insts) |orig_ki| {
        if (is_k_dep[orig_ki.index()]) continue;
        const cloned = try cloneInstForUnroll(gpa, func, k_main_body, orig_ki, kb_shared_map);
        kb_shared_map[orig_ki.index()] = cloned;
    }

    var k_vals: [4]InstId = @splat(.none);
    k_vals[0] = k_m;
    for (1..uf) |u| {
        const c_u = try func.addIconst(gpa, k_main_body, m.k_ty, u);
        k_vals[u] = try func.appendInst(gpa, k_main_body, .add, m.k_ty, .{
            .bin = .{ .a = k_m, .b = c_u },
        });
    }

    const kb_clones = try gpa.alloc(InstId, uf * kb_insts.len);
    defer gpa.free(kb_clones);
    @memset(kb_clones, .none);
    const tmp_map = try gpa.alloc(InstId, orig_num_insts);
    defer gpa.free(tmp_map);

    for (0..uf) |u| {
        @memcpy(tmp_map, kb_shared_map);
        tmp_map[m.k_iv.index()] = k_vals[u];
        for (kb_insts, 0..) |orig_ki, ki_idx| {
            if (!is_k_dep[orig_ki.index()]) continue;
            const cloned = try cloneInstForUnroll(gpa, func, k_main_body, orig_ki, tmp_map);
            tmp_map[orig_ki.index()] = cloned;
            kb_clones[u * kb_insts.len + ki_idx] = cloned;
        }
    }

    const j_init_m = remapUnrollVal(m.j_init, kb_shared_map);
    _ = try func.addJmp(gpa, k_main_body, j_main_hdr, &.{j_init_m});

    // 4. Populate `j_main_hdr(j_m)`: canonical top-tested inner loop header for `vec_loop`.
    const j_lim_m: InstId = if (m.j_lim_in_j_hdr_const) |cval|
        try func.addIconst(gpa, j_main_hdr, m.j_ty, cval)
    else
        remapUnrollVal(m.j_lim, kb_shared_map);
    const j_cond_op: ir.ICmpCond = switch (m.j_bound_kind) {
        .unsigned_lt => .ult,
        .signed_lt => .slt,
    };
    const cond_jm = try func.appendInst(gpa, j_main_hdr, .icmp, .i1, .{
        .icmp = .{ .cond = j_cond_op, .a = j_m, .b = j_lim_m },
    });
    _ = try func.addBrIf(gpa, j_main_hdr, cond_jm, j_main_body, &.{}, k_main_latch, &.{});

    // 5. Populate `j_main_body`:
    //    (a) shared `k`-invariant insts (seeded with `kb_shared_map`, `j_iv -> j_m`, and
    //        `j_lim -> j_lim_m` when `j_lim` lived in `j_hdr`),
    //    (b) single `acc_load` of `dst[j]`,
    //    (c) `uf` jammed update chains preserving exact left-associative evaluation order,
    //    (d) single `store` of final accumulator back to `dst[j]`.
    const shared_map = try gpa.alloc(InstId, orig_num_insts);
    defer gpa.free(shared_map);
    @memcpy(shared_map, kb_shared_map);
    shared_map[m.j_iv.index()] = j_m;
    if (m.j_lim_in_j_hdr_const != null) {
        shared_map[m.j_lim.index()] = j_lim_m;
    }

    for (jb_insts) |orig_ji| {
        if (orig_ji == m.acc_load_id or orig_ji == m.store_id) continue;
        if (is_step_dep[orig_ji.index()]) continue;
        const cloned = try cloneInstForUnroll(gpa, func, j_main_body, orig_ji, shared_map);
        shared_map[orig_ji.index()] = cloned;
    }
    assert(shared_map[m.dst_ptr.index()] != .none);
    assert(shared_map[m.j_next_id.index()] != .none);

    const acc_load_m = try cloneInstForUnroll(gpa, func, j_main_body, m.acc_load_id, shared_map);
    var cur_acc = acc_load_m;

    for (0..uf) |u| {
        @memcpy(tmp_map, shared_map);
        tmp_map[m.k_iv.index()] = k_vals[u];
        for (kb_insts, 0..) |orig_ki, ki_idx| {
            if (!is_k_dep[orig_ki.index()]) continue;
            tmp_map[orig_ki.index()] = kb_clones[u * kb_insts.len + ki_idx];
        }
        tmp_map[m.acc_load_id.index()] = cur_acc;

        for (jb_insts) |orig_ji| {
            if (orig_ji == m.acc_load_id or orig_ji == m.store_id) continue;
            if (!is_step_dep[orig_ji.index()]) continue;
            const cloned = try cloneInstForUnroll(gpa, func, j_main_body, orig_ji, tmp_map);
            tmp_map[orig_ji.index()] = cloned;
        }
        cur_acc = remapUnrollVal(m.store_val_id, tmp_map);
    }

    const dst_ptr_m = remapUnrollVal(m.dst_ptr, shared_map);
    _ = try func.appendInst(gpa, j_main_body, .store, .void, .{
        .store = .{ .ptr = dst_ptr_m, .val = cur_acc, .off = m.dst_off, .flags = store_flags },
    });
    const j_m_next = remapUnrollVal(m.j_next_id, shared_map);
    _ = try func.addJmp(gpa, j_main_body, j_main_hdr, &.{j_m_next});

    // 6. Populate `k_main_latch`: step `k_m += uf` and loop until `k_m_next == k_main_lim`,
    //    then hand off `k_m_next` to the original `m.k_hdr` remainder epilogue.
    const k_m_next = try func.appendInst(gpa, k_main_latch, .add, m.k_ty, .{
        .bin = .{ .a = k_m, .b = c_uf },
    });
    const cond_km = try func.appendInst(gpa, k_main_latch, .icmp, .i1, .{
        .icmp = .{ .cond = .ne, .a = k_m_next, .b = k_main_lim },
    });
    _ = try func.addBrIf(gpa, k_main_latch, cond_km, k_main_body, &.{k_m_next}, m.k_hdr, &.{k_m_next});
}

/// Performs target-independent outer-loop unroll-and-jam on canonical 2-level nested
/// accumulation loops (`for k { preamble(k); for j { dst[j] = op(dst[j], rhs(k, j)); } }`).
///
/// Why: In dense linear algebra and stencil-free row accumulations (`matmul_f64`), each
/// outer `k` iteration loads and stores the entire `dst` row `c_row[0..n]`. Fusing `UF`
/// (`2` or `4`) consecutive outer `k` iterations into a single inner `j` pass cuts `dst`
/// L1 load/store traffic by `50%`–`75%` while preserving exact left-associative IEEE-754
/// evaluation order `(((c[j] + a0*b0[j]) + a1*b1[j]) ...)` with zero fast-math reassociation.
/// Running immediately before `vec_loop.run` lets the auto-vectorizer automatically vectorize
/// the jammed inner loop across both x86_64 (AVX2/AVX-512) and AArch64 (NEON).
///
/// How: Scans innermost 2-block counted loops with a canonical 4- or 5-block parent loop,
/// verifies strict alias disjointness (`AliasCtx`), `j`-injective `k`-invariant destination
/// addressing, trap/side-effect freedom, and register-pressure budgets, then emits a
/// wrap-free `uj_pre` guard + bottom-tested jammed outer loop feeding into the untouched
/// original outer loop as the remainder epilogue.
pub fn unrollAndJamLoops(
    gpa: Allocator,
    func: *Func,
    cfg_ptr: *Cfg,
    config: UnrollJamConfig,
) Allocator.Error!UnrollJamStats {
    var stats: UnrollJamStats = .{};
    if (cfg_ptr.is_irreducible or cfg_ptr.loops.len < 2) return stats;

    const num_orig_blocks = func.blocks.items.len;
    const done_hdr = try gpa.alloc(bool, num_orig_blocks);
    defer gpa.free(done_hdr);
    @memset(done_hdr, false);

    const max_rounds: usize = @min(@max(cfg_ptr.loops.len, 4), 16);
    var round: usize = 0;
    while (round < max_rounds) : (round += 1) {
        const cfg = cfg_ptr;
        if (cfg.is_irreducible or cfg.loops.len < 2) break;

        const has_unreach_pred = try cfg.computeHasUnreachPred(gpa, func);
        defer if (has_unreach_pred) |u| gpa.free(u);

        var aa_opt: ?alias_mod.AliasCtx = null;
        defer if (aa_opt) |*aa| aa.deinit(gpa);

        var transformed_this_round = false;
        for (cfg.loops, 0..) |inner_lp, inner_li| {
            if (inner_lp.parent == .none) continue;
            const inner_lid = LoopId.fromIndex(@intCast(inner_li));
            if (cfg.loopBlocks(inner_lid).len != 2) continue;

            const outer_lid = inner_lp.parent;
            const outer_hdr = cfg.loops[outer_lid.index()].header;
            if (outer_hdr.index() >= num_orig_blocks or done_hdr[outer_hdr.index()]) continue;

            const outer_len = cfg.loopBlocks(outer_lid).len;
            if (outer_len != 4 and outer_len != 5) continue;

            if (aa_opt == null) {
                aa_opt = try alias_mod.AliasCtx.compute(gpa, func, cfg);
            }
            const matched = (try matchUnrollJamNest(
                gpa,
                func,
                cfg,
                &aa_opt.?,
                outer_lid,
                inner_lid,
                has_unreach_pred,
                config,
            )) orelse continue;

            try emitUnrollAndJam(gpa, func, cfg, &matched);
            done_hdr[outer_hdr.index()] = true;
            stats.loops_jammed += 1;
            stats.total_factor += matched.uf;
            transformed_this_round = true;
            break;
        }

        if (!transformed_this_round) break;
        const new_cfg = try Cfg.compute(gpa, func);
        cfg_ptr.deinit(gpa);
        cfg_ptr.* = new_cfg;
    }

    return stats;
}
