//! Target-independent `br_table` param localization, disjoint bitfield fusion,
//! range-check folding, and OR-chain / `br_table` bitmask lowering for ZestSSA.
//!
//! Extracted from `simplify_cfg.zig` (which runs these passes inside its fixpoint
//! driver `simplify_cfg.run`). Zero target-arch coupling: operates purely on `ir.Func`
//! and `cfg.Cfg`.

const std = @import("std");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;

const ir = @import("ir.zig");
const cfg_mod = @import("cfg.zig");
const eval = @import("eval.zig");
const gvn = @import("gvn.zig");
const simplify_cfg = @import("simplify_cfg.zig");

const Func = ir.Func;
const InstId = ir.InstId;
const BlockId = ir.BlockId;
const ScalarType = ir.ScalarType;
const ICmpCond = ir.ICmpCond;
const ExtraRange = ir.ExtraRange;
const Cfg = cfg_mod.Cfg;
const Stats = simplify_cfg.Stats;
const computeUseCounts = simplify_cfg.computeUseCounts;
const blockParamsStayLocal = simplify_cfg.blockParamsStayLocal;
const matchBrTableParam = simplify_cfg.matchBrTableParam;
const rewriteOperands = simplify_cfg.rewriteOperands;

/// Pushes escaping loop-carried block parameters of a pure `br_table(param)` dispatch
/// block `bb` down into the needed dominator-tree children of `bb` so that all params
/// of `bb` become strictly local to `bb`.
///
/// Why: Zig labeled-switch state machines (`state: switch (State.start)` in
/// `std.zig.Tokenizer.next`) carry loop state (`result.tag`, `result.loc.start`) as
/// block params on the dispatch block `bb` and reference them directly in arms and the
/// post-switch exit block. That made `blockParamsStayLocal(bb)` false and blocked
/// `threadConstantBlockParams` from threading `continue :state .next` directly to the
/// target arm.
///
/// How: By the dominator-tree theorem, every reachable predecessor `p` of a child `C`
/// (`idom(C) == bb`) is either `bb` itself or inside `DomSubtree(C')` for a unique
/// child `C'` of `bb`. Propagating `needs[C]` backward across predecessors, adding the
/// needed block params to each `C`, rewriting uses in `DomSubtree(C)` to `C`'s new
/// params, and forwarding args on every edge `p -> C` preserves 100% valid SSA and
/// makes every param of `bb` local so `threadConstantBlockParams` threads all constant
/// state edges immediately afterward.
pub fn localizeBrTableEscapingParams(gpa: Allocator, func: *Func) Allocator.Error!bool {
    const num_blocks = func.blocks.items.len;
    if (num_blocks < 3) return false;

    const total_uses = try computeUseCounts(gpa, func);
    defer gpa.free(total_uses);

    // Quick pre-scan: find candidate pure `br_table(param)` dispatch blocks whose
    // discriminant param is local (`uses == 1`) while other params escape.
    var cand_bb: BlockId = .none;
    var cand_state_idx: usize = 0;

    for (1..num_blocks) |bi| {
        const bb = BlockId.fromIndex(@intCast(bi));
        const blk = func.blockConst(bb);
        if (blk.params.items.len < 2 or blk.params.items.len > 17) continue;
        const m = matchBrTableParam(func, bb, total_uses) orelse continue;
        const sidx = m.param_idx;
        if (total_uses[blk.params.items[sidx].index()] != 1) continue;
        if (blockParamsStayLocal(func, bb, total_uses)) continue;

        const term = func.instConst(blk.terminator().?);
        // Only localize if at least one incoming edge passes an `.iconst` for `sidx`
        // that resolves to a non-self target block.
        const view = func.getBrTable(term.data.br_table.payload);
        var has_const_edge = false;
        for (0..num_blocks) |pbi| {
            const pblk = func.blockConst(BlockId.fromIndex(@intCast(pbi)));
            const ptid = pblk.terminator() orelse continue;
            const pt = func.instConst(ptid);
            const checkArgs = struct {
                fn f(fn_ptr: *const Func, er: ExtraRange, idx: usize, vmask: u64, v: ir.Func.BrTableView, self_bb: BlockId) bool {
                    const args = fn_ptr.extraInsts(er);
                    if (idx >= args.len) return false;
                    const ai = fn_ptr.instConst(args[idx]);
                    if (ai.op != .iconst) return false;
                    const cval = ai.data.imm64 & vmask;
                    var tgt = v.default_bb;
                    for (0..v.case_count) |ci| {
                        const c = v.caseAt(fn_ptr, @intCast(ci));
                        if (cval >= c.lo and cval <= c.hi) {
                            tgt = c.target;
                            break;
                        }
                    }
                    return tgt != self_bb;
                }
            }.f;
            switch (pt.op) {
                .jmp => if (pt.data.jmp.target == bb and checkArgs(func, pt.data.jmp.args, sidx, m.val_mask, view, bb)) {
                    has_const_edge = true;
                    break;
                },
                .br_if => {
                    const pbr = func.getBrIf(pt.data.br_if.payload);
                    if ((pbr.then_bb == bb and checkArgs(func, pbr.then_args, sidx, m.val_mask, view, bb)) or
                        (pbr.else_bb == bb and checkArgs(func, pbr.else_args, sidx, m.val_mask, view, bb)))
                    {
                        has_const_edge = true;
                        break;
                    }
                },
                .br_table => {
                    const pv = func.getBrTable(pt.data.br_table.payload);
                    if (pv.default_bb == bb and checkArgs(func, pv.default_args, sidx, m.val_mask, view, bb)) {
                        has_const_edge = true;
                        break;
                    }
                    for (0..pv.case_count) |ci| {
                        const c = pv.caseAt(func, @intCast(ci));
                        if (c.target == bb and checkArgs(func, c.args, sidx, m.val_mask, view, bb)) {
                            has_const_edge = true;
                            break;
                        }
                    }
                    if (has_const_edge) break;
                },
                else => {},
            }
        }
        if (has_const_edge) {
            cand_bb = bb;
            cand_state_idx = sidx;
            break;
        }
    }

    if (cand_bb == .none) return false;

    var cfg = try cfg_mod.Cfg.compute(gpa, func);
    defer cfg.deinit(gpa);
    if (cfg.rpo_index[cand_bb.index()] == cfg_mod.invalid_rpo) return false;

    const bb = cand_bb;
    const pcount = func.blockConst(bb).params.items.len;
    var orig_params: [17]InstId = @splat(.none);
    for (0..pcount) |pi| orig_params[pi] = func.blockConst(bb).params.items[pi];

    // Map each escaping param to a compact bit index 0..esc_count-1 (<= 16).
    var esc_param_idx: [16]usize = undefined;
    var esc_count: usize = 0;
    for (0..pcount) |pi| {
        if (pi == cand_state_idx) continue;
        if (total_uses[orig_params[pi].index()] == 0) continue;
        if (esc_count >= 16) return false;
        esc_param_idx[esc_count] = pi;
        esc_count += 1;
    }
    if (esc_count == 0) return false;

    const topDomChild = struct {
        fn f(c: *const Cfg, b: BlockId, root: BlockId) BlockId {
            var cur = b;
            while (cur != .none and cur != root) {
                const parent = c.idom[cur.index()];
                if (parent == root) return cur;
                cur = parent;
            }
            return .none;
        }
    }.f;

    // 1. Collect direct uses of escaping params in all blocks; bail if any unreachable block uses them.
    const needs = try gpa.alloc(u16, num_blocks);
    defer gpa.free(needs);
    @memset(needs, 0);

    var work: std.ArrayListUnmanaged(BlockId) = .empty;
    defer work.deinit(gpa);

    const UseScanner = struct {
        orig: *const [17]InstId,
        esc_idx: *const [16]usize,
        esc_n: usize,
        mask: u16 = 0,
        fn visit(self: *@This(), ref: InstId) error{}!void {
            for (0..self.esc_n) |ei| {
                if (ref == self.orig[self.esc_idx[ei]]) {
                    self.mask |= @as(u16, 1) << @intCast(ei);
                }
            }
        }
    };

    for (0..num_blocks) |ubi| {
        const ubb = BlockId.fromIndex(@intCast(ubi));
        if (ubb == bb) continue;
        const ublk = func.blockConst(ubb);
        if (ublk.insts.items.len == 0) continue;
        var sc: UseScanner = .{ .orig = &orig_params, .esc_idx = &esc_param_idx, .esc_n = esc_count };
        for (ublk.insts.items) |iid| {
            func.forEachOperand(func.instConst(iid), &sc, error{}, UseScanner.visit) catch unreachable;
        }
        if (sc.mask == 0) continue;
        if (cfg.rpo_index[ubi] == cfg_mod.invalid_rpo) return false; // Unreachable block references escaping param.
        const child = topDomChild(&cfg, ubb, bb);
        if (child == .none) return false;
        const prev = needs[child.index()];
        if ((prev | sc.mask) != prev) {
            needs[child.index()] = prev | sc.mask;
            try work.append(gpa, child);
        }
    }

    // 2. Propagate `needs` backward across predecessors of each dominator-tree child `C`.
    while (work.pop()) |child| {
        const cmask = needs[child.index()];
        for (cfg.preds(child)) |p| {
            if (p == bb) continue;
            const pchild = topDomChild(&cfg, p, bb);
            if (pchild == .none) return false;
            const prev = needs[pchild.index()];
            if ((prev | cmask) != prev) {
                needs[pchild.index()] = prev | cmask;
                try work.append(gpa, pchild);
            }
        }
    }

    // 3. Guard: no needed child `C` may have an unreachable predecessor (keeps `verify` valid),
    //    and cap total added block params to avoid blowup on pathological generated switches.
    var total_added: usize = 0;
    for (0..num_blocks) |ci| {
        if (needs[ci] != 0) total_added += @popCount(needs[ci]);
    }
    if (total_added == 0 or total_added > 512) return false;

    for (0..num_blocks) |pbi| {
        if (cfg.rpo_index[pbi] != cfg_mod.invalid_rpo) continue;
        const pblk = func.blockConst(BlockId.fromIndex(@intCast(pbi)));
        const ptid = pblk.terminator() orelse continue;
        const pt = func.instConst(ptid);
        switch (pt.op) {
            .jmp => if (needs[pt.data.jmp.target.index()] != 0) return false,
            .br_if => {
                const pbr = func.getBrIf(pt.data.br_if.payload);
                if (needs[pbr.then_bb.index()] != 0 or needs[pbr.else_bb.index()] != 0) return false;
            },
            .br_table => {
                const pv = func.getBrTable(pt.data.br_table.payload);
                if (needs[pv.default_bb.index()] != 0) return false;
                for (0..pv.case_count) |ci| {
                    if (needs[pv.caseAt(func, @intCast(ci)).target.index()] != 0) return false;
                }
            },
            else => {},
        }
    }

    // 4. Add new block params to each needed child `C` in ascending escaping-param order.
    const child_params = try gpa.alloc([16]InstId, num_blocks);
    defer gpa.free(child_params);
    for (child_params) |*cp| cp.* = @splat(.none);

    for (0..num_blocks) |ci| {
        const mask = needs[ci];
        if (mask == 0) continue;
        const cbb = BlockId.fromIndex(@intCast(ci));
        for (0..esc_count) |ei| {
            if ((mask & (@as(u16, 1) << @intCast(ei))) != 0) {
                const pty = func.instConst(orig_params[esc_param_idx[ei]]).ty;
                child_params[ci][ei] = try func.addBlockParam(gpa, cbb, pty);
            }
        }
    }

    // 5. Rewrite all uses of `orig_params` inside each `DomSubtree(C)` to `child_params[C]`.
    const rep = try gpa.alloc(InstId, func.insts.items.len);
    defer gpa.free(rep);
    @memset(rep, .none);

    for (cfg.rpo) |ubb| {
        if (ubb == bb) continue;
        const child = topDomChild(&cfg, ubb, bb);
        if (child == .none) continue;
        const mask = needs[child.index()];
        if (mask == 0) continue;
        for (0..esc_count) |ei| {
            if ((mask & (@as(u16, 1) << @intCast(ei))) != 0) {
                rep[orig_params[esc_param_idx[ei]].index()] = child_params[child.index()][ei];
            }
        }
        for (func.blockConst(ubb).insts.items) |iid| {
            rewriteOperands(func, iid, rep);
        }
        for (0..esc_count) |ei| {
            if ((mask & (@as(u16, 1) << @intCast(ei))) != 0) {
                rep[orig_params[esc_param_idx[ei]].index()] = .none;
            }
        }
    }

    // 6. Append forwarded arguments to every reachable edge `p -> C` where `needs[C] != 0`.
    var tmp_args: std.ArrayListUnmanaged(InstId) = .empty;
    defer tmp_args.deinit(gpa);

    const buildForwarded = struct {
        fn f(
            g: Allocator,
            fn_ptr: *Func,
            p: BlockId,
            dst: BlockId,
            existing: ExtraRange,
            root: BlockId,
            c: *const Cfg,
            needs_arr: []const u16,
            cp_arr: []const [16]InstId,
            orig: *const [17]InstId,
            esc_idx: *const [16]usize,
            esc_n: usize,
            buf: *std.ArrayListUnmanaged(InstId),
        ) Allocator.Error!?ExtraRange {
            const dmask = needs_arr[dst.index()];
            if (dmask == 0) return null;
            buf.clearRetainingCapacity();
            try buf.appendSlice(g, fn_ptr.extraInsts(existing));
            const pchild = if (p == root) BlockId.none else topDomChild(c, p, root);
            for (0..esc_n) |ei| {
                if ((dmask & (@as(u16, 1) << @intCast(ei))) != 0) {
                    const arg = if (p == root) orig[esc_idx[ei]] else cp_arr[pchild.index()][ei];
                    assert(arg != .none);
                    try buf.append(g, arg);
                }
            }
            return try fn_ptr.addInstList(g, buf.items);
        }
    }.f;

    for (cfg.rpo) |p| {
        const pblk = func.blockConst(p);
        const ptid = pblk.terminator() orelse continue;
        const pt = func.instConst(ptid);
        switch (pt.op) {
            .jmp => {
                if (try buildForwarded(gpa, func, p, pt.data.jmp.target, pt.data.jmp.args, bb, &cfg, needs, child_params, &orig_params, &esc_param_idx, esc_count, &tmp_args)) |nr| {
                    func.instPtr(ptid).data.jmp.args = nr;
                }
            },
            .br_if => {
                const pl = pt.data.br_if.payload;
                const pbr0 = func.getBrIf(pl);
                if (try buildForwarded(gpa, func, p, pbr0.then_bb, pbr0.then_args, bb, &cfg, needs, child_params, &orig_params, &esc_param_idx, esc_count, &tmp_args)) |nr| {
                    func.extra.items[pl + 1] = nr.start;
                    func.extra.items[pl + 2] = nr.len;
                }
                const pbr1 = func.getBrIf(pl);
                if (try buildForwarded(gpa, func, p, pbr1.else_bb, pbr1.else_args, bb, &cfg, needs, child_params, &orig_params, &esc_param_idx, esc_count, &tmp_args)) |nr| {
                    func.extra.items[pl + 4] = nr.start;
                    func.extra.items[pl + 5] = nr.len;
                }
            },
            .br_table => {
                const pl = pt.data.br_table.payload;
                const pv0 = func.getBrTable(pl);
                if (try buildForwarded(gpa, func, p, pv0.default_bb, pv0.default_args, bb, &cfg, needs, child_params, &orig_params, &esc_param_idx, esc_count, &tmp_args)) |nr| {
                    func.extra.items[pl + 1] = nr.start;
                    func.extra.items[pl + 2] = nr.len;
                }
                for (0..pv0.case_count) |ci| {
                    const pv = func.getBrTable(pl);
                    const c = pv.caseAt(func, @intCast(ci));
                    if (try buildForwarded(gpa, func, p, c.target, c.args, bb, &cfg, needs, child_params, &orig_params, &esc_param_idx, esc_count, &tmp_args)) |nr| {
                        const off = pv.cases_base + @as(u32, @intCast(ci)) * 7;
                        func.extra.items[off + 5] = nr.start;
                        func.extra.items[off + 6] = nr.len;
                    }
                }
            },
            else => {},
        }
    }

    return true;
}

/// Fuses short-circuiting disjoint bitfield branch pairs (`if (c1 and c2) T else F`)
/// where `c1` and `c2` test disjoint bitfields of the same integer `x` (such as
/// `std.hash_map.Metadata.isUsed() and metadata.fingerprint == fp`):
///   `bb1: br_if c1, bb2(), F(args_f)`
///   `bb2: (<= 3 pure insts); br_if c2, T(args_t), F(args_f)`
/// into a single branch `bb1: (bb2 pure insts); bit_and(c1, c2); br_if, T(args_t), F(args_f)`.
/// `gvn` immediately folds `bit_and(c1, c2)` into a single compare `x == (fp | 0x80)` and
/// `licm` hoists `fp | 0x80` out of the hash-table probe loop!
pub fn fuseDisjointBitfieldBranches(gpa: Allocator, func: *Func, stats: *Stats) Allocator.Error!bool {
    const num_blocks = func.blocks.items.len;
    if (num_blocks < 3) return false;

    const pred_count = try gpa.alloc(u32, num_blocks);
    defer gpa.free(pred_count);
    @memset(pred_count, 0);

    for (0..num_blocks) |bi| {
        const blk = func.blockConst(BlockId.fromIndex(@intCast(bi)));
        const tid = blk.terminator() orelse continue;
        const term = func.instConst(tid);
        switch (term.op) {
            .jmp => pred_count[term.data.jmp.target.index()] +|= 1,
            .br_if => {
                const br = func.getBrIf(term.data.br_if.payload);
                pred_count[br.then_bb.index()] +|= 1;
                pred_count[br.else_bb.index()] +|= 1;
            },
            .br_table => {
                const view = func.getBrTable(term.data.br_table.payload);
                pred_count[view.default_bb.index()] +|= 1;
                for (0..view.case_count) |ci| {
                    pred_count[view.caseAt(func, @intCast(ci)).target.index()] +|= 1;
                }
            },
            else => {},
        }
    }

    var changed = false;
    for (0..num_blocks) |bi| {
        const bb1 = BlockId.fromIndex(@intCast(bi));
        const blk1 = func.blockConst(bb1);
        const tid1 = blk1.terminator() orelse continue;
        const term1 = func.instConst(tid1);
        if (term1.op != .br_if) continue;

        const pl1 = term1.data.br_if.payload;
        const br1 = func.getBrIf(pl1);
        const c1 = term1.data.br_if.cond;
        const bf1_raw = gvn.matchBitfieldEq(func, c1, func.target) orelse continue;

        const sides = [2]struct { bb2: BlockId, bb2_args: ExtraRange, fail_bb: BlockId, fail_args: ExtraRange, neg1: bool }{
            .{ .bb2 = br1.then_bb, .bb2_args = br1.then_args, .fail_bb = br1.else_bb, .fail_args = br1.else_args, .neg1 = false },
            .{ .bb2 = br1.else_bb, .bb2_args = br1.else_args, .fail_bb = br1.then_bb, .fail_args = br1.then_args, .neg1 = true },
        };

        for (sides) |side| {
            if (side.bb2 == bb1 or side.bb2 == side.fail_bb or side.bb2.index() == 0) continue;
            if (side.bb2_args.len != 0) continue;
            if (pred_count[side.bb2.index()] != 1) continue;
            // For negated c1, only invert single-bit constant tests so the conjunction remains a BitfieldEq.
            if (side.neg1 and (bf1_raw.val != .none or !std.math.isPowerOfTwo(bf1_raw.mask))) continue;

            const blk2 = func.blockConst(side.bb2);
            if (blk2.params.items.len != 0) continue;
            if (blk2.insts.items.len == 0 or blk2.insts.items.len > 4) continue;
            const tid2 = blk2.insts.items[blk2.insts.items.len - 1];
            const term2 = func.instConst(tid2);
            if (term2.op != .br_if) continue;

            var all_pure = true;
            for (blk2.insts.items[0 .. blk2.insts.items.len - 1]) |iid| {
                if (!func.instConst(iid).op.isPure()) {
                    all_pure = false;
                    break;
                }
            }
            if (!all_pure) continue;

            const br2 = func.getBrIf(term2.data.br_if.payload);
            const c2 = term2.data.br_if.cond;
            const bf2_raw = gvn.matchBitfieldEq(func, c2, func.target) orelse continue;
            if (bf1_raw.base != bf2_raw.base or bf1_raw.ty != bf2_raw.ty) continue;

            const fail_args_slice = func.extraInsts(side.fail_args);
            const match_else = br2.else_bb == side.fail_bb and std.mem.eql(InstId, func.extraInsts(br2.else_args), fail_args_slice);
            const match_then = br2.then_bb == side.fail_bb and std.mem.eql(InstId, func.extraInsts(br2.then_args), fail_args_slice);
            if (!match_else and !match_then) continue;

            const neg2 = !match_else;
            if (neg2 and (bf2_raw.val != .none or !std.math.isPowerOfTwo(bf2_raw.mask))) continue;

            const v1_const = if (side.neg1) bf1_raw.const_val ^ bf1_raw.mask else bf1_raw.const_val;
            const v2_const = if (neg2) bf2_raw.const_val ^ bf2_raw.mask else bf2_raw.const_val;
            const both_const_zero = bf1_raw.val == .none and bf2_raw.val == .none and v1_const == 0 and v2_const == 0;
            if (!both_const_zero and (bf1_raw.mask & bf2_raw.mask) != 0) continue;

            const succ_bb = if (neg2) br2.else_bb else br2.then_bb;
            const succ_args = if (neg2) br2.else_args else br2.then_args;
            const fail_bb = side.fail_bb;
            const fail_args = side.fail_args;

            // Hoist `bb2`'s pure instructions into `bb1` before `term1`, combine `c1 & c2`,
            // and rewrite `term1` to branch directly to `succ_bb` / `fail_bb`.
            _ = func.blockPtr(bb1).insts.pop(); // remove `tid1` temporarily
            const n_hoist = func.blockConst(side.bb2).insts.items.len - 1;
            for (0..n_hoist) |hi| {
                const hi_id = func.blockConst(side.bb2).insts.items[hi];
                func.instPtr(hi_id).block = bb1;
                try func.blockPtr(bb1).insts.append(gpa, hi_id);
            }
            const fused_cond: InstId = blk_fc: {
                // When both bitfield tests have constant expected values, emit the combined
                // `(base & (m1 | m2)) == (v1 | v2)` directly instead of `bit_not`/`bit_and`
                // so final-pass `simplify_cfg` (after the last GVN) still lowers to one
                // `test $(m1|m2), reg; jne fail_bb` (e.g. PG `HeapTupleSatisfiesMVCC`)!
                if (bf1_raw.val == .none and bf2_raw.val == .none) {
                    const bits = bf1_raw.ty.bitSize(func.target);
                    if (bits >= 8 and bits <= 64) {
                        const full: u64 = if (bits == 64) std.math.maxInt(u64) else (@as(u64, 1) << @intCast(bits)) - 1;
                        const combined_mask = (bf1_raw.mask | bf2_raw.mask) & full;
                        const combined_val = (v1_const | v2_const) & full;
                        if (combined_mask != 0) {
                            const lhs_id: InstId = if (combined_mask == full)
                                bf1_raw.base
                            else blk_lhs: {
                                const mc = try func.addIconst(gpa, bb1, bf1_raw.ty, combined_mask);
                                break :blk_lhs try func.appendInst(gpa, bb1, .bit_and, bf1_raw.ty, .{ .bin = .{ .a = bf1_raw.base, .b = mc } });
                            };
                            const rhs_id = try func.addIconst(gpa, bb1, bf1_raw.ty, combined_val);
                            break :blk_fc try func.appendInst(gpa, bb1, .icmp, .i1, .{ .icmp = .{
                                .cond = .eq,
                                .a = lhs_id,
                                .b = rhs_id,
                            } });
                        }
                    }
                }
                const c1_eff = if (side.neg1)
                    try func.appendInst(gpa, bb1, .bit_not, .i1, .{ .un = .{ .a = c1 } })
                else
                    c1;
                const c2_eff = if (neg2)
                    try func.appendInst(gpa, bb1, .bit_not, .i1, .{ .un = .{ .a = c2 } })
                else
                    c2;
                break :blk_fc try func.appendInst(gpa, bb1, .bit_and, .i1, .{ .bin = .{ .a = c1_eff, .b = c2_eff } });
            };

            func.instPtr(tid1).data.br_if.cond = fused_cond;
            func.extra.items[pl1 + 0] = @backingInt(succ_bb);
            func.extra.items[pl1 + 1] = succ_args.start;
            func.extra.items[pl1 + 2] = succ_args.len;
            func.extra.items[pl1 + 3] = @backingInt(fail_bb);
            func.extra.items[pl1 + 4] = fail_args.start;
            func.extra.items[pl1 + 5] = fail_args.len;
            try func.blockPtr(bb1).insts.append(gpa, tid1);

            func.instPtr(tid2).block = .none;
            func.blockPtr(side.bb2).insts.clearRetainingCapacity();
            pred_count[side.bb2.index()] = 0;

            stats.branches_folded += 1;
            changed = true;
            break;
        }
    }
    return changed;
}

pub fn scalarIntMask(ty: ScalarType) ?struct { bits: u16, mask: u64 } {
    const bits: u16 = switch (ty) {
        .i8 => 8,
        .i16 => 16,
        .i32 => 32,
        .i64 => 64,
        else => return null,
    };
    return .{ .bits = bits, .mask = eval.maskBits(std.math.maxInt(u64), bits) };
}

const BoundCheck = struct {
    base: InstId,
    ty: ScalarType,
    is_signed: bool,
    is_lower: bool,
    bound_u: u64,
    bound_s: i64,
};

/// Matches a one-sided integer comparison against a constant (`x >= k`, `x <= k`,
/// `x > k`, `x < k`, signed or unsigned, either operand order, optionally negated)
/// and normalizes strict inequalities to inclusive bounds.
fn matchBoundCheck(func: *const Func, cond_id_in: InstId, negated_in: bool) ?BoundCheck {
    var cond_id = cond_id_in;
    var negated = negated_in;
    while (func.instConst(cond_id).op == .bit_not and func.instConst(cond_id).ty == .i1) {
        cond_id = func.instConst(cond_id).data.un.a;
        negated = !negated;
    }
    const inst = func.instConst(cond_id);
    if (inst.op != .icmp) return null;
    const a_inst = func.instConst(inst.data.icmp.a);
    const b_inst = func.instConst(inst.data.icmp.b);
    var base: InstId = undefined;
    var raw_k: u64 = undefined;
    var cond = inst.data.icmp.cond;
    if (b_inst.op == .iconst and a_inst.op != .iconst) {
        base = inst.data.icmp.a;
        raw_k = b_inst.data.imm64;
    } else if (a_inst.op == .iconst and b_inst.op != .iconst) {
        base = inst.data.icmp.b;
        raw_k = a_inst.data.imm64;
        cond = cond.swap();
    } else {
        return null;
    }
    const ty = func.instConst(base).ty;
    const info = scalarIntMask(ty) orelse return null;
    const k_u = raw_k & info.mask;
    if (negated) cond = cond.invert();

    const s_min: i64 = if (info.bits == 64) std.math.minInt(i64) else -(@as(i64, 1) << @intCast(info.bits - 1));
    const s_max: i64 = @intCast((@as(u64, 1) << @intCast(info.bits - 1)) - 1);
    const k_s = eval.sextBits(k_u, info.bits);

    return switch (cond) {
        .uge => .{ .base = base, .ty = ty, .is_signed = false, .is_lower = true, .bound_u = k_u, .bound_s = 0 },
        .ugt => if (k_u < info.mask)
            .{ .base = base, .ty = ty, .is_signed = false, .is_lower = true, .bound_u = k_u + 1, .bound_s = 0 }
        else
            null,
        .ule => .{ .base = base, .ty = ty, .is_signed = false, .is_lower = false, .bound_u = k_u, .bound_s = 0 },
        .ult => if (k_u > 0)
            .{ .base = base, .ty = ty, .is_signed = false, .is_lower = false, .bound_u = k_u - 1, .bound_s = 0 }
        else
            null,
        .sge => .{ .base = base, .ty = ty, .is_signed = true, .is_lower = true, .bound_u = 0, .bound_s = k_s },
        .sgt => if (k_s < s_max)
            .{ .base = base, .ty = ty, .is_signed = true, .is_lower = true, .bound_u = 0, .bound_s = k_s + 1 }
        else
            null,
        .sle => .{ .base = base, .ty = ty, .is_signed = true, .is_lower = false, .bound_u = 0, .bound_s = k_s },
        .slt => if (k_s > s_min)
            .{ .base = base, .ty = ty, .is_signed = true, .is_lower = false, .bound_u = 0, .bound_s = k_s - 1 }
        else
            null,
        .eq, .ne => null,
    };
}

/// Combines a lower bound and an upper bound on the same integer into a single unsigned
/// wrapped range check `(x - lo_u) <=u span_u`. Returns `null` if the bounds are incompatible,
/// degenerate (`lo > hi`), or cover the entire domain (`span_u == full_mask`).
fn combineRangeBounds(b1: BoundCheck, b2: BoundCheck) ?struct { lo_u: u64, span_u: u64 } {
    if (b1.base != b2.base or b1.ty != b2.ty or b1.is_signed != b2.is_signed) return null;
    if (b1.is_lower == b2.is_lower) return null;
    const info = scalarIntMask(b1.ty) orelse return null;
    const lo = if (b1.is_lower) b1 else b2;
    const hi = if (b1.is_lower) b2 else b1;

    if (!b1.is_signed) {
        if (lo.bound_u > hi.bound_u) return null;
        const span_u = hi.bound_u - lo.bound_u;
        if (span_u == info.mask) return null;
        return .{ .lo_u = lo.bound_u, .span_u = span_u };
    } else {
        if (lo.bound_s > hi.bound_s) return null;
        const lo_u = @as(u64, @bitCast(lo.bound_s)) & info.mask;
        const hi_u = @as(u64, @bitCast(hi.bound_s)) & info.mask;
        const span_u = (hi_u -% lo_u) & info.mask;
        if (span_u == info.mask) return null;
        return .{ .lo_u = lo_u, .span_u = span_u };
    }
}

/// Appends `(base - lo_u) <=u span_u` (or `base <=u span_u` when `lo_u == 0`, or `>u` when
/// `inverted`) to the end of `bb` and returns the `.i1` result.
fn appendRangeCheck(
    gpa: Allocator,
    func: *Func,
    bb: BlockId,
    base: InstId,
    ty: ScalarType,
    lo_u: u64,
    span_u: u64,
    inverted: bool,
) Allocator.Error!InstId {
    const lhs = if (lo_u == 0) base else blk: {
        const c_lo = try func.addIconst(gpa, bb, ty, lo_u);
        break :blk try func.appendInst(gpa, bb, .sub, ty, .{ .bin = .{ .a = base, .b = c_lo } });
    };
    const c_span = try func.addIconst(gpa, bb, ty, span_u);
    const cond: ICmpCond = if (inverted) .ugt else .ule;
    return try func.appendInst(gpa, bb, .icmp, .i1, .{ .icmp = .{ .cond = cond, .a = lhs, .b = c_span } });
}

const ConstRange = struct {
    base: InstId,
    ty: ScalarType,
    lo: u64,
    hi: u64,
};

/// Matches a constant equality or non-wrapping unsigned range test on an integer `x`:
/// `x == k`, `x <=u hi`, `x <u hi`, `x >=u lo` / `x >u lo` (when upper span `< 128`),
/// `(x - lo) <=u span`, or `(x - lo) <u span`. Also peels a single lossless widening
/// `zext(x)` when `[lo, hi]` fits inside `x`'s unsigned domain so mixed `u8`/`zext(u8)`
/// checks share the same base value. Rejects wrap-around ranges (`lo + span > full_mask`)
/// so the matched interval `[lo, hi]` is exact after zero-extending `x` to `.i64`.
fn matchConstRange(func: *const Func, cond_id_in: InstId, negated_in: bool) ?ConstRange {
    var cond_id = cond_id_in;
    var negated = negated_in;
    while (func.instConst(cond_id).op == .bit_not and func.instConst(cond_id).ty == .i1) {
        cond_id = func.instConst(cond_id).data.un.a;
        negated = !negated;
    }
    const inst = func.instConst(cond_id);
    if (inst.op != .icmp) return null;
    const a_inst = func.instConst(inst.data.icmp.a);
    const b_inst = func.instConst(inst.data.icmp.b);
    var lhs: InstId = undefined;
    var raw_k: u64 = undefined;
    var cond = inst.data.icmp.cond;
    if (b_inst.op == .iconst and a_inst.op != .iconst) {
        lhs = inst.data.icmp.a;
        raw_k = b_inst.data.imm64;
    } else if (a_inst.op == .iconst and b_inst.op != .iconst) {
        lhs = inst.data.icmp.b;
        raw_k = a_inst.data.imm64;
        cond = cond.swap();
    } else {
        return null;
    }
    const ty = func.instConst(lhs).ty;
    const info = scalarIntMask(ty) orelse return null;
    const k = raw_k & info.mask;
    if (negated) cond = cond.invert();

    const raw_range: ConstRange = switch (cond) {
        .eq => .{ .base = lhs, .ty = ty, .lo = k, .hi = k },
        .ule, .ult => blk_u: {
            const span: u64 = if (cond == .ule) k else if (k > 0) k - 1 else return null;
            const lhs_inst = func.instConst(lhs);
            if (lhs_inst.op == .sub and lhs_inst.ty == ty) {
                const sub_rhs = func.instConst(lhs_inst.data.bin.b);
                if (sub_rhs.op == .iconst) {
                    const lo = sub_rhs.data.imm64 & info.mask;
                    const hi = std.math.add(u64, lo, span) catch return null;
                    if (hi <= info.mask) {
                        break :blk_u .{ .base = lhs_inst.data.bin.a, .ty = ty, .lo = lo, .hi = hi };
                    }
                    return null;
                }
            }
            if (span <= info.mask) {
                break :blk_u .{ .base = lhs, .ty = ty, .lo = 0, .hi = span };
            }
            return null;
        },
        .uge, .ugt => blk_g: {
            const lo: u64 = if (cond == .uge) k else if (k < info.mask) k + 1 else return null;
            // Only match narrow upper-domain intervals (`[lo, info.mask]` with span < 128,
            // e.g. `c >= 0x7f` on `u8`) to avoid synthesizing huge non-bitmaskable spans.
            if (info.mask - lo < 128) {
                break :blk_g .{ .base = lhs, .ty = ty, .lo = lo, .hi = info.mask };
            }
            return null;
        },
        else => return null,
    };

    // Peel lossless widening `zext(narrow)` when `[lo, hi]` lies wholly inside `narrow`'s range.
    const base_inst = func.instConst(raw_range.base);
    if (base_inst.op == .zext) {
        const inner_id = base_inst.data.un.a;
        const inner_ty = func.instConst(inner_id).ty;
        if (scalarIntMask(inner_ty)) |inner_info| {
            if (raw_range.hi <= inner_info.mask) {
                return .{ .base = inner_id, .ty = inner_ty, .lo = raw_range.lo, .hi = raw_range.hi };
            }
        }
    }
    return raw_range;
}

/// Strategy for lowering a set of constant integer intervals `[lo, hi]` on the same SSA value
/// into a branchless membership predicate without `.rodata` tables or memory loads.
const BitmaskPlan = union(enum) {
    /// All values in `[min_c, max_c]` are contiguous 1s: lowers to `(x - min_c) <=u (max_c - min_c)`.
    contiguous: struct { min_c: u64, max_c: u64 },
    /// Span `max_c - min_c < 64`: lowers to a single 64-bit bitmask test.
    single64: struct { min_c: u64, max_c: u64, mask: u64 },
    /// All values `< 128` spanning both `[0..63]` and `[64..127]` (ASCII char classes such as
    /// HTTP/1.1 `isTchar` `0x21..0x7e` and control-char sets `1..9, 0xb..0xc, 0xe..0x1f, 0x7f`):
    /// lowers to two register-held 64-bit masks selected via `select(x < 64, lo_mask, hi_mask)`.
    split128: struct { max_c: u64, lo_mask: u64, hi_mask: u64 },
};

/// Pure classifier inspecting `ranges` without mutating the IR.
/// Returns `null` if the set has too few ranges for its span or exceeds both the 64-bit
/// sliding-window bound (`max_c - min_c < 64`) and the 128-bit ASCII bound (`max_c < 128`).
fn planRangesBitmask(ranges: []const ConstRange, min_for_64: usize, min_for_128: usize) ?BitmaskPlan {
    if (ranges.len == 0) return null;
    var min_c: u64 = std.math.maxInt(u64);
    var max_c: u64 = 0;
    for (ranges) |rg| {
        if (rg.lo > rg.hi) return null;
        if (rg.lo < min_c) min_c = rg.lo;
        if (rg.hi > max_c) max_c = rg.hi;
    }
    if (max_c < min_c) return null;

    const span = max_c - min_c;
    if (span < 64) {
        if (ranges.len < min_for_64) return null;
        var mask: u64 = 0;
        for (ranges) |rg| {
            const lo_bit: u6 = @intCast(rg.lo - min_c);
            const width: u7 = @intCast(rg.hi - rg.lo + 1);
            const seg_mask: u64 = if (width == 64)
                std.math.maxInt(u64)
            else
                ((@as(u64, 1) << @intCast(width)) - 1) << lo_bit;
            mask |= seg_mask;
        }
        if (mask == 0) return null;
        const all_ones: u64 = if (span == 63) std.math.maxInt(u64) else (@as(u64, 1) << @intCast(span + 1)) - 1;
        if ((mask & all_ones) == all_ones) {
            return .{ .contiguous = .{ .min_c = min_c, .max_c = max_c } };
        }
        return .{ .single64 = .{ .min_c = min_c, .max_c = max_c, .mask = mask } };
    }

    if (max_c < 128 and ranges.len >= min_for_128) {
        var lo_mask: u64 = 0;
        var hi_mask: u64 = 0;
        for (ranges) |rg| {
            if (rg.lo < 64) {
                const seg_hi = @min(rg.hi, 63);
                const lo_bit: u6 = @intCast(rg.lo);
                const width: u7 = @intCast(seg_hi - rg.lo + 1);
                const seg_mask: u64 = if (width == 64)
                    std.math.maxInt(u64)
                else
                    ((@as(u64, 1) << @intCast(width)) - 1) << lo_bit;
                lo_mask |= seg_mask;
            }
            if (rg.hi >= 64) {
                const seg_lo = @max(rg.lo, 64);
                const lo_bit: u6 = @intCast(seg_lo - 64);
                const width: u7 = @intCast(rg.hi - seg_lo + 1);
                const seg_mask: u64 = if (width == 64)
                    std.math.maxInt(u64)
                else
                    ((@as(u64, 1) << @intCast(width)) - 1) << lo_bit;
                hi_mask |= seg_mask;
            }
        }
        if (lo_mask == 0 and hi_mask == 0) return null;
        // Check if the merged union covers `[min_c, max_c]` contiguously (single range check!).
        const total_pop: u64 = @as(u64, @popCount(lo_mask)) + @as(u64, @popCount(hi_mask));
        if (total_pop == span + 1) {
            return .{ .contiguous = .{ .min_c = min_c, .max_c = max_c } };
        }
        return .{ .split128 = .{ .max_c = max_c, .lo_mask = lo_mask, .hi_mask = hi_mask } };
    }

    return null;
}

/// Emits IR for a validated `BitmaskPlan` appended to the end of `bb`, returning the `.i1` predicate.
fn emitBitmaskPlan(
    gpa: Allocator,
    func: *Func,
    bb: BlockId,
    base: InstId,
    ty: ScalarType,
    plan: BitmaskPlan,
) Allocator.Error!InstId {
    return switch (plan) {
        .contiguous => |c| try appendRangeCheck(gpa, func, bb, base, ty, c.min_c, c.max_c - c.min_c, false),
        .single64 => |s| try appendBitmaskTest(gpa, func, bb, base, ty, s.min_c, s.max_c, s.mask),
        .split128 => |s| try appendSplit128BitmaskTest(gpa, func, bb, base, ty, s.max_c, s.lo_mask, s.hi_mask),
    };
}

/// Appends a branchless 128-bit split-bitmask membership test for `base` over `[0, max_c]`
/// (`max_c < 128`, spanning both `0..63` and `64..127` — e.g., ASCII character classes like
/// HTTP/1.1 `isTchar` `0x21..0x7e` and control-char classes `1..9, 0xb..0xc, 0xe..0x1f, 0x7f`):
///   `x64      = zext64(base)`
///   `in_range = x64 <=u max_c`
///   `is_lo    = x64 <u 64`
///   `sel_mask = select(is_lo, lo_mask, hi_mask)`
///   `bit_set  = ((sel_mask >> (x64 & 63)) & 1) != 0`
///   `res      = in_range & bit_set`
/// Zero `.rodata` tables and zero memory loads; on x86_64 `isel` fuses `br_if(res)` into
/// `cmp $64; cmovb; cmp $max_c; ja miss; bt sel_mask, x64; jc hit` (and strips `& 63` on `shrx`).
fn appendSplit128BitmaskTest(
    gpa: Allocator,
    func: *Func,
    bb: BlockId,
    base: InstId,
    ty: ScalarType,
    max_c: u64,
    lo_mask: u64,
    hi_mask: u64,
) Allocator.Error!InstId {
    const x64 = if (ty == .i64)
        base
    else
        try func.appendInst(gpa, bb, .zext, .i64, .{ .un = .{ .a = base } });
    const c_max = try func.addIconst(gpa, bb, .i64, max_c);
    const in_range = try func.appendInst(gpa, bb, .icmp, .i1, .{ .icmp = .{ .cond = .ule, .a = x64, .b = c_max } });
    const c_64 = try func.addIconst(gpa, bb, .i64, 64);
    const is_lo = try func.appendInst(gpa, bb, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = x64, .b = c_64 } });
    const c_lo = try func.addIconst(gpa, bb, .i64, lo_mask);
    const c_hi = try func.addIconst(gpa, bb, .i64, hi_mask);
    const sel_mask = try func.appendInst(gpa, bb, .select, .i64, .{ .select = .{ .cond = is_lo, .t = c_lo, .f = c_hi } });
    const c_63 = try func.addIconst(gpa, bb, .i64, 63);
    const bit_idx = try func.appendInst(gpa, bb, .bit_and, .i64, .{ .bin = .{ .a = x64, .b = c_63 } });
    const shifted = try func.appendInst(gpa, bb, .shr_u, .i64, .{ .bin = .{ .a = sel_mask, .b = bit_idx } });
    const c_one = try func.addIconst(gpa, bb, .i64, 1);
    const bit_val = try func.appendInst(gpa, bb, .bit_and, .i64, .{ .bin = .{ .a = shifted, .b = c_one } });
    const c_zero = try func.addIconst(gpa, bb, .i64, 0);
    const bit_set = try func.appendInst(gpa, bb, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = bit_val, .b = c_zero } });
    return try func.appendInst(gpa, bb, .bit_and, .i1, .{ .bin = .{ .a = in_range, .b = bit_set } });
}

/// Appends a branchless 64-bit bitmask membership test for `base` in `mask` over `[min_c, max_c]`
/// (`max_c - min_c < 64`):
///   `d = zext64(base) - min_c`
///   `in_range = d <=u (max_c - min_c)`
///   `bit = ((mask >> (d & 63)) & 1) != 0`
///   `res = in_range & bit`
/// Masking the shift count with `63` keeps `shr_u` strictly in-bounds even when `d >= 64`.
fn appendBitmaskTest(
    gpa: Allocator,
    func: *Func,
    bb: BlockId,
    base: InstId,
    ty: ScalarType,
    min_c: u64,
    max_c: u64,
    mask: u64,
) Allocator.Error!InstId {
    const span = max_c - min_c;
    const x64 = if (ty == .i64)
        base
    else
        try func.appendInst(gpa, bb, .zext, .i64, .{ .un = .{ .a = base } });
    const d = if (min_c == 0) x64 else blk: {
        const c_min = try func.addIconst(gpa, bb, .i64, min_c);
        break :blk try func.appendInst(gpa, bb, .sub, .i64, .{ .bin = .{ .a = x64, .b = c_min } });
    };
    const c_span = try func.addIconst(gpa, bb, .i64, span);
    const in_range = try func.appendInst(gpa, bb, .icmp, .i1, .{ .icmp = .{ .cond = .ule, .a = d, .b = c_span } });
    const all_ones: u64 = if (span == 63) std.math.maxInt(u64) else (@as(u64, 1) << @intCast(span + 1)) - 1;
    if ((mask & all_ones) == all_ones) return in_range;

    const c_63 = try func.addIconst(gpa, bb, .i64, 63);
    const d_safe = try func.appendInst(gpa, bb, .bit_and, .i64, .{ .bin = .{ .a = d, .b = c_63 } });
    const c_mask = try func.addIconst(gpa, bb, .i64, mask);
    const shifted = try func.appendInst(gpa, bb, .shr_u, .i64, .{ .bin = .{ .a = c_mask, .b = d_safe } });
    const c_one = try func.addIconst(gpa, bb, .i64, 1);
    const bit_val = try func.appendInst(gpa, bb, .bit_and, .i64, .{ .bin = .{ .a = shifted, .b = c_one } });
    const c_zero = try func.addIconst(gpa, bb, .i64, 0);
    const bit_set = try func.appendInst(gpa, bb, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = bit_val, .b = c_zero } });
    return try func.appendInst(gpa, bb, .bit_and, .i1, .{ .bin = .{ .a = in_range, .b = bit_set } });
}

/// Returns true iff every non-terminator instruction in `bb` is pure and is used ONLY
/// by non-terminator instructions in `bb` or by `bb`'s terminating `br_if.cond`
/// (excluding terminator edge arguments `then_args`/`else_args`, which survive when
/// `bb` is detached and folded into its predecessor).
pub fn blockInstsArePureAndLocal(func: *const Func, bb: BlockId, total_uses: []const u32) bool {
    const blk = func.blockConst(bb);
    if (blk.insts.items.len == 0) return false;
    const n_non_term = blk.insts.items.len - 1;
    const term = func.instConst(blk.insts.items[n_non_term]);
    const LocalCounter = struct {
        target: InstId,
        count: u32 = 0,
        fn visit(s: *@This(), ref: InstId) error{}!void {
            if (ref == s.target) s.count +|= 1;
        }
    };
    for (blk.insts.items[0..n_non_term]) |iid| {
        if (!func.instConst(iid).op.isPure()) return false;
        var ctx: LocalCounter = .{ .target = iid };
        for (blk.insts.items[0..n_non_term]) |other_id| {
            func.forEachOperand(func.instConst(other_id), &ctx, error{}, LocalCounter.visit) catch unreachable;
        }
        if (term.op == .br_if and term.data.br_if.cond == iid) {
            ctx.count +|= 1;
        }
        if (total_uses[iid.index()] != ctx.count) return false;
    }
    return true;
}

/// Folds short-circuiting range-check branch pairs:
///   `bb1: br_if (x >= lo), bb2, F(args_f)`
///   `bb2: br_if (x <= hi), T(args_t), F(args_f)`
/// (in any branch polarity, signed or unsigned) into a single branch:
///   `bb1: br_if ((x - lo) <=u (hi - lo)), T(args_t), F(args_f)`.
/// Eliminates the second compare+branch on character-class checks like `'a' <= c && c <= 'z'`.
pub fn foldRangeCheckBranches(gpa: Allocator, func: *Func, stats: *Stats) Allocator.Error!bool {
    const num_blocks = func.blocks.items.len;
    if (num_blocks < 3) return false;

    const pred_count = try gpa.alloc(u32, num_blocks);
    defer gpa.free(pred_count);
    @memset(pred_count, 0);
    for (0..num_blocks) |bi| {
        const blk = func.blockConst(BlockId.fromIndex(@intCast(bi)));
        const tid = blk.terminator() orelse continue;
        const term = func.instConst(tid);
        switch (term.op) {
            .jmp => pred_count[term.data.jmp.target.index()] +|= 1,
            .br_if => {
                const br = func.getBrIf(term.data.br_if.payload);
                pred_count[br.then_bb.index()] +|= 1;
                pred_count[br.else_bb.index()] +|= 1;
            },
            .br_table => {
                const view = func.getBrTable(term.data.br_table.payload);
                pred_count[view.default_bb.index()] +|= 1;
                for (0..view.case_count) |ci| {
                    pred_count[view.caseAt(func, @intCast(ci)).target.index()] +|= 1;
                }
            },
            else => {},
        }
    }

    const total_uses = try computeUseCounts(gpa, func);
    defer gpa.free(total_uses);

    var changed = false;
    for (0..num_blocks) |bi| {
        const bb1 = BlockId.fromIndex(@intCast(bi));
        const blk1 = func.blockConst(bb1);
        const tid1 = blk1.terminator() orelse continue;
        const term1 = func.instConst(tid1);
        if (term1.op != .br_if) continue;

        const pl1 = term1.data.br_if.payload;
        const br1 = func.getBrIf(pl1);
        const c1 = term1.data.br_if.cond;

        const sides = [2]struct { bb2: BlockId, bb2_args: ExtraRange, fail_bb: BlockId, fail_args: ExtraRange, neg1: bool }{
            .{ .bb2 = br1.then_bb, .bb2_args = br1.then_args, .fail_bb = br1.else_bb, .fail_args = br1.else_args, .neg1 = false },
            .{ .bb2 = br1.else_bb, .bb2_args = br1.else_args, .fail_bb = br1.then_bb, .fail_args = br1.then_args, .neg1 = true },
        };

        for (sides) |side| {
            if (side.bb2 == bb1 or side.bb2 == side.fail_bb or side.bb2.index() == 0) continue;
            if (side.bb2_args.len != 0) continue;
            if (pred_count[side.bb2.index()] != 1) continue;

            const b1 = matchBoundCheck(func, c1, side.neg1) orelse continue;
            const blk2 = func.blockConst(side.bb2);
            if (blk2.params.items.len != 0) continue;
            if (blk2.insts.items.len == 0 or blk2.insts.items.len > 4) continue;
            const tid2 = blk2.insts.items[blk2.insts.items.len - 1];
            const term2 = func.instConst(tid2);
            if (term2.op != .br_if) continue;
            if (!blockInstsArePureAndLocal(func, side.bb2, total_uses)) continue;

            const br2 = func.getBrIf(term2.data.br_if.payload);
            const fail_args_slice = func.extraInsts(side.fail_args);
            const match_else = br2.else_bb == side.fail_bb and std.mem.eql(InstId, func.extraInsts(br2.else_args), fail_args_slice);
            const match_then = br2.then_bb == side.fail_bb and std.mem.eql(InstId, func.extraInsts(br2.then_args), fail_args_slice);
            if (!match_else and !match_then) continue;

            const neg2 = !match_else;
            const b2 = matchBoundCheck(func, term2.data.br_if.cond, neg2) orelse continue;
            const range = combineRangeBounds(b1, b2) orelse continue;

            const succ_bb = if (neg2) br2.else_bb else br2.then_bb;
            const succ_args = if (neg2) br2.else_args else br2.then_args;

            _ = func.blockPtr(bb1).insts.pop(); // remove `tid1` temporarily
            const range_cond = try appendRangeCheck(gpa, func, bb1, b1.base, b1.ty, range.lo_u, range.span_u, false);
            func.instPtr(tid1).data.br_if.cond = range_cond;
            func.extra.items[pl1 + 0] = @backingInt(succ_bb);
            func.extra.items[pl1 + 1] = succ_args.start;
            func.extra.items[pl1 + 2] = succ_args.len;
            func.extra.items[pl1 + 3] = @backingInt(side.fail_bb);
            func.extra.items[pl1 + 4] = side.fail_args.start;
            func.extra.items[pl1 + 5] = side.fail_args.len;
            try func.blockPtr(bb1).insts.append(gpa, tid1);

            for (func.blockConst(side.bb2).insts.items) |old_id| {
                func.instPtr(old_id).block = .none;
            }
            func.blockPtr(side.bb2).insts.clearRetainingCapacity();
            pred_count[side.bb2.index()] = 0;

            stats.branches_folded += 1;
            changed = true;
            break;
        }
    }
    return changed;
}

/// Folds short-circuiting multi-constant `or`-chains (or dual `and` of `!=` chains) of `>= 3`
/// equality/range tests on the same integer `x` whose `[min_c, max_c]` span is `< 64` into a
/// single branch testing a 64-bit bitmask (`(x - min_c) <=u span && ((mask >> ((x - min_c) & 63)) & 1) != 0`).
/// Replaces 6-branch character-class checks (e.g. JSON number chars `+-0..9.eE`) with 1 branch.
pub fn foldOrChainToBitmaskBranches(gpa: Allocator, func: *Func, stats: *Stats) Allocator.Error!bool {
    const num_blocks = func.blocks.items.len;
    if (num_blocks < 4) return false;

    const pred_count = try gpa.alloc(u32, num_blocks);
    defer gpa.free(pred_count);
    @memset(pred_count, 0);
    for (0..num_blocks) |bi| {
        const blk = func.blockConst(BlockId.fromIndex(@intCast(bi)));
        const tid = blk.terminator() orelse continue;
        const term = func.instConst(tid);
        switch (term.op) {
            .jmp => pred_count[term.data.jmp.target.index()] +|= 1,
            .br_if => {
                const br = func.getBrIf(term.data.br_if.payload);
                pred_count[br.then_bb.index()] +|= 1;
                pred_count[br.else_bb.index()] +|= 1;
            },
            .br_table => {
                const view = func.getBrTable(term.data.br_table.payload);
                pred_count[view.default_bb.index()] +|= 1;
                for (0..view.case_count) |ci| {
                    pred_count[view.caseAt(func, @intCast(ci)).target.index()] +|= 1;
                }
            },
            else => {},
        }
    }

    const total_uses = try computeUseCounts(gpa, func);
    defer gpa.free(total_uses);

    var changed = false;
    for (0..num_blocks) |bi| {
        const bb0 = BlockId.fromIndex(@intCast(bi));
        const blk0 = func.blockConst(bb0);
        const tid0 = blk0.terminator() orelse continue;
        const term0 = func.instConst(tid0);
        if (term0.op != .br_if) continue;

        const pl0 = term0.data.br_if.payload;
        const br0 = func.getBrIf(pl0);
        const c0 = term0.data.br_if.cond;

        const starts = [2]struct { true_bb: BlockId, true_args: ExtraRange, next_bb: BlockId, next_args: ExtraRange, neg0: bool }{
            .{ .true_bb = br0.then_bb, .true_args = br0.then_args, .next_bb = br0.else_bb, .next_args = br0.else_args, .neg0 = false },
            .{ .true_bb = br0.else_bb, .true_args = br0.else_args, .next_bb = br0.then_bb, .next_args = br0.then_args, .neg0 = true },
        };

        for (starts) |st| {
            const r0 = matchConstRange(func, c0, st.neg0) orelse continue;
            if (st.next_args.len != 0) continue;

            var ranges: [64]ConstRange = undefined;
            var chain_bbs: [64]BlockId = undefined;
            ranges[0] = r0;
            var n_ranges: usize = 1;
            var n_chain: usize = 0;

            var cur = st.next_bb;
            var cur_args_empty = true;
            var false_bb: BlockId = st.next_bb;
            var false_args: ExtraRange = st.next_args;
            const true_args_slice = func.extraInsts(st.true_args);

            while (n_ranges < ranges.len and cur_args_empty) {
                if (cur == bb0 or cur == st.true_bb or cur.index() == 0) break;
                if (pred_count[cur.index()] != 1) break;
                var seen = false;
                for (chain_bbs[0..n_chain]) |prev_bb| {
                    if (prev_bb == cur) {
                        seen = true;
                        break;
                    }
                }
                if (seen) break;

                const cblk = func.blockConst(cur);
                if (cblk.params.items.len != 0) break;
                if (cblk.insts.items.len == 0 or cblk.insts.items.len > 8) break;
                const ctid = cblk.insts.items[cblk.insts.items.len - 1];
                const cterm = func.instConst(ctid);
                if (cterm.op != .br_if) break;
                if (!blockInstsArePureAndLocal(func, cur, total_uses)) break;

                const cbr = func.getBrIf(cterm.data.br_if.payload);
                const match_then = cbr.then_bb == st.true_bb and std.mem.eql(InstId, func.extraInsts(cbr.then_args), true_args_slice);
                const match_else = cbr.else_bb == st.true_bb and std.mem.eql(InstId, func.extraInsts(cbr.else_args), true_args_slice);
                if (!match_then and !match_else) break;

                const neg_c = !match_then;
                const rc = matchConstRange(func, cterm.data.br_if.cond, neg_c) orelse break;
                if (rc.base != r0.base or rc.ty != r0.ty) break;

                ranges[n_ranges] = rc;
                n_ranges += 1;
                chain_bbs[n_chain] = cur;
                n_chain += 1;

                false_bb = if (neg_c) cbr.then_bb else cbr.else_bb;
                false_args = if (neg_c) cbr.then_args else cbr.else_args;
                cur = false_bb;
                cur_args_empty = (false_args.len == 0);
            }

            const plan = planRangesBitmask(ranges[0..n_ranges], 3, 6) orelse continue;

            _ = func.blockPtr(bb0).insts.pop(); // remove `tid0` temporarily
            const bm_cond = try emitBitmaskPlan(gpa, func, bb0, r0.base, r0.ty, plan);
            func.instPtr(tid0).data.br_if.cond = bm_cond;
            func.extra.items[pl0 + 0] = @backingInt(st.true_bb);
            func.extra.items[pl0 + 1] = st.true_args.start;
            func.extra.items[pl0 + 2] = st.true_args.len;
            func.extra.items[pl0 + 3] = @backingInt(false_bb);
            func.extra.items[pl0 + 4] = false_args.start;
            func.extra.items[pl0 + 5] = false_args.len;
            try func.blockPtr(bb0).insts.append(gpa, tid0);

            for (chain_bbs[0..n_chain]) |cbb| {
                for (func.blockConst(cbb).insts.items) |old_id| {
                    func.instPtr(old_id).block = .none;
                }
                func.blockPtr(cbb).insts.clearRetainingCapacity();
                pred_count[cbb.index()] = 0;
            }

            stats.branches_folded += @intCast(n_chain);
            changed = true;
            break;
        }
    }
    return changed;
}

/// Lowers 2-outcome `br_table` terminators (e.g. Zig `switch (c) { '0'...'9', 'A'...'Z', ... => hit, else => miss }`)
/// where every case targets the exact same `(hit_bb, hit_args)` into a target-independent
/// 64-bit or 128-bit split bitmask `br_if`. Avoids 18-branch sequential fallback chains on
/// ASCII character classifiers (`isTchar`, control-char tables) across both x86_64 and AArch64.
pub fn foldTwoTargetBrTableToBitmask(gpa: Allocator, func: *Func, stats: *Stats) Allocator.Error!bool {
    var changed = false;
    for (0..func.blocks.items.len) |bi| {
        const bb = BlockId.fromIndex(@intCast(bi));
        const blk = func.blockConst(bb);
        const tid = blk.terminator() orelse continue;
        const term = func.instConst(tid);
        if (term.op != .br_table) continue;

        const view = func.getBrTable(term.data.br_table.payload);
        if (view.case_count < 3 or view.case_count > 64) continue;
        const val_id = term.data.br_table.val;
        const val_ty = func.instConst(val_id).ty;
        const info = scalarIntMask(val_ty) orelse continue;

        const first_case = view.caseAt(func, 0);
        const hit_bb = first_case.target;
        const hit_args = first_case.args;
        const hit_args_slice = func.extraInsts(hit_args);

        var ranges: [64]ConstRange = undefined;
        var all_same_hit = true;
        for (0..view.case_count) |ci| {
            const c = view.caseAt(func, @intCast(ci));
            if (c.target != hit_bb or !std.mem.eql(InstId, func.extraInsts(c.args), hit_args_slice)) {
                all_same_hit = false;
                break;
            }
            if (c.lo > c.hi or c.hi > info.mask) {
                all_same_hit = false;
                break;
            }
            ranges[ci] = .{ .base = val_id, .ty = val_ty, .lo = c.lo, .hi = c.hi };
        }
        if (!all_same_hit) continue;

        const plan = planRangesBitmask(ranges[0..view.case_count], 3, 6) orelse continue;
        const def_bb = view.default_bb;
        const def_args = view.default_args;

        // Pop old `br_table`, emit bitmask predicate, and append replacement `br_if`.
        _ = func.blockPtr(bb).insts.pop();
        func.instPtr(tid).block = .none;
        const bm_cond = try emitBitmaskPlan(gpa, func, bb, val_id, val_ty, plan);
        const new_pl: u32 = @intCast(func.extra.items.len);
        try func.extra.appendSlice(gpa, &.{
            @backingInt(hit_bb),
            hit_args.start,
            hit_args.len,
            @backingInt(def_bb),
            def_args.start,
            def_args.len,
        });
        _ = try func.appendInst(gpa, bb, .br_if, .void, .{ .br_if = .{ .cond = bm_cond, .payload = new_pl } });
        stats.branches_folded += 1;
        changed = true;
    }
    return changed;
}

/// Target group aggregated across non-default `br_table` cases that jump to the exact
/// same `(target, args)` edge, storing the shifted 64-bit bitmask relative to `min_lo`.
const SwitchBitmaskGroup = struct {
    target: BlockId,
    args: ExtraRange,
    mask: u64,
    case_count: u16,
    value_count: u16,
    min_lo: u64,
};

/// Canonicalized non-default `br_table` case entry stored in a flat stack buffer for
/// zero-allocation sorting and gap/cluster analysis.
const FlatSwitchCase = struct {
    lo: u64,
    hi: u64,
    target: BlockId,
    args: ExtraRange,
};

/// Returns true iff two `br_table` destination edges target the identical block and
/// pass the exact same SSA value list as block arguments.
fn switchEdgeEql(func: *const Func, a_bb: BlockId, a_args: ExtraRange, b_bb: BlockId, b_args: ExtraRange) bool {
    if (a_bb != b_bb or a_args.len != b_args.len) return false;
    return std.mem.eql(InstId, func.extraInsts(a_args), func.extraInsts(b_args));
}

/// Clones an existing `ExtraRange` slice in `func.extra` into a freshly appended disjoint
/// range, reserving capacity up front so slicing `func.extra.items` cannot be invalidated
/// by reallocation.
///
/// Why: `Func.remapOperands` mutates `extraInstsMut(range)` in place per instruction.
/// Sharing a single non-empty `ExtraRange` across two live terminators (such as two
/// split `br_table` halves or a range guard + bitmask test sharing `def_args`) causes
/// dominator-scoped rewrites like `propagateDominatedEqualities` on one terminator to
/// silently corrupt the other terminator's edge arguments!
fn cloneExtraRange(gpa: Allocator, func: *Func, range: ExtraRange) Allocator.Error!ExtraRange {
    if (range.len == 0) return .empty;
    try func.extra.ensureUnusedCapacity(gpa, range.len);
    const new_start: u32 = @intCast(func.extra.items.len);
    const src = func.extra.items[range.start..][0..range.len];
    func.extra.appendSliceAssumeCapacity(src);
    return .{ .start = new_start, .len = range.len };
}

/// Appends a `br_if` terminator to `bb` with freshly cloned, disjoint `ExtraRange` edge
/// argument lists (mandatory so in-place `Func.remapOperands` on one branch edge can never
/// alias or corrupt another live terminator's edge arguments).
fn appendBrIfRanges(
    gpa: Allocator,
    func: *Func,
    bb: BlockId,
    cond: InstId,
    then_bb: BlockId,
    then_args: ExtraRange,
    else_bb: BlockId,
    else_args: ExtraRange,
) Allocator.Error!void {
    const cloned_then = try cloneExtraRange(gpa, func, then_args);
    const cloned_else = try cloneExtraRange(gpa, func, else_args);
    const pl: u32 = @intCast(func.extra.items.len);
    try func.extra.appendSlice(gpa, &.{
        @backingInt(then_bb),
        cloned_then.start,
        cloned_then.len,
        @backingInt(else_bb),
        cloned_else.start,
        cloned_else.len,
    });
    _ = try func.appendInst(gpa, bb, .br_if, .void, .{ .br_if = .{ .cond = cond, .payload = pl } });
}

/// Appends a `br_table` terminator to `bb` from pre-validated `FlatSwitchCase` entries,
/// cloning `def_args` and every case's `args` into disjoint `ExtraRange`s before writing
/// the contiguous `4 + cases.len * 7`-word payload (mandatory so in-place
/// `Func.remapOperands` on one split switch half can never alias the sibling half).
fn appendBrTableFlat(
    gpa: Allocator,
    func: *Func,
    bb: BlockId,
    val_id: InstId,
    def_bb: BlockId,
    def_args: ExtraRange,
    cases: []const FlatSwitchCase,
) Allocator.Error!void {
    var cloned_case_args: [256]ExtraRange = undefined;
    assert(cases.len <= cloned_case_args.len);
    const cloned_def = try cloneExtraRange(gpa, func, def_args);
    for (cases, 0..) |c, i| {
        cloned_case_args[i] = try cloneExtraRange(gpa, func, c.args);
    }
    const pl: u32 = @intCast(func.extra.items.len);
    try func.extra.ensureUnusedCapacity(gpa, 4 + cases.len * 7);
    func.extra.appendSliceAssumeCapacity(&.{
        @backingInt(def_bb),
        cloned_def.start,
        cloned_def.len,
        @intCast(cases.len),
    });
    for (cases, 0..) |c, i| {
        const ca = cloned_case_args[i];
        func.extra.appendSliceAssumeCapacity(&.{
            @truncate(c.lo),
            @truncate(c.lo >> 32),
            @truncate(c.hi),
            @truncate(c.hi >> 32),
            @backingInt(c.target),
            ca.start,
            ca.len,
        });
    }
    _ = try func.appendInst(gpa, bb, .br_table, .void, .{ .br_table = .{ .val = val_id, .payload = pl } });
}

/// Counts distinct `(target, args)` destinations in a flat slice of non-default switch cases.
/// Returns `max_track + 1` as a saturated sentinel once more than `max_track` distinct targets appear.
fn countDistinctTargets(func: *const Func, cases: []const FlatSwitchCase, comptime max_track: usize) usize {
    var seen: [max_track]struct { target: BlockId, args: ExtraRange } = undefined;
    var count: usize = 0;
    for (cases) |c| {
        var found = false;
        for (seen[0..count]) |s| {
            if (switchEdgeEql(func, c.target, c.args, s.target, s.args)) {
                found = true;
                break;
            }
        }
        if (!found) {
            if (count == max_track) return max_track + 1;
            seen[count] = .{ .target = c.target, .args = c.args };
            count += 1;
        }
    }
    return count;
}

/// Lowers compact multi-target `br_table` terminators (`2..=3` distinct non-default
/// `(target, args)` destinations over a `< 64` span with `>= max(4, T + 1)` cases) into a
/// single unsigned range check plus a shared `bit = 1ULL << ((zext64(val) -% min_lo) & 63)`
/// and `((bit & mask_i) != 0)` conditional branch chain.
///
/// Why: Replaces both indirect jump tables (which incur L1 table loads and indirect BTB
/// mispredictions on CPUs like Zen 1) and long sequential `cmp`/`je` chains with 0-memory-load
/// conditional bit-test branches that lower on x86_64 to `lea + cmp/ja + shlx + test/jne`
/// (with `u32` masks requiring zero registers and 64-bit masks hoisted out of loops by LICM).
///
/// Soundness: `(zext64(val) -% min_lo) <=u (max_hi - min_lo)` is exact for all integer widths
/// `i8..i64` (including `min_lo` near `maxInt(u64)`) because `min_lo + span == max_hi <= maxInt(u64)`
/// prevents any `val < min_lo` wraparound from landing in `0..=span`. Masking the shift count
/// with `63` keeps `shl` strictly in-bounds in IR and is stripped for free by x86_64 ISel.
pub fn foldMultiTargetBrTableToBitmask(gpa: Allocator, func: *Func, stats: *Stats) Allocator.Error!bool {
    var changed = false;
    const orig_num_blocks = func.blocks.items.len;

    for (0..orig_num_blocks) |bi| {
        const bb = BlockId.fromIndex(@intCast(bi));
        const blk = func.blockConst(bb);
        const tid = blk.terminator() orelse continue;
        const term = func.instConst(tid);
        if (term.op != .br_table) continue;

        const view = func.getBrTable(term.data.br_table.payload);
        if (view.case_count < 4 or view.case_count > 64) continue;
        const val_id = term.data.br_table.val;
        const val_ty = func.instConst(val_id).ty;
        if (val_ty == .i1) continue;
        const info = scalarIntMask(val_ty) orelse continue;
        const def_bb = view.default_bb;
        const def_args = view.default_args;

        var flat: [64]FlatSwitchCase = undefined;
        var n_flat: usize = 0;
        var min_lo: u64 = std.math.maxInt(u64);
        var max_hi: u64 = 0;
        var valid = true;
        for (0..view.case_count) |ci| {
            const c = view.caseAt(func, @intCast(ci));
            if (c.lo > c.hi or c.hi > info.mask) {
                valid = false;
                break;
            }
            if (switchEdgeEql(func, c.target, c.args, def_bb, def_args)) continue;
            flat[n_flat] = .{ .lo = c.lo, .hi = c.hi, .target = c.target, .args = c.args };
            n_flat += 1;
            if (c.lo < min_lo) min_lo = c.lo;
            if (c.hi > max_hi) max_hi = c.hi;
        }
        if (!valid or n_flat < 4) continue;

        // Sort and coalesce adjacent same-target intervals (`prev.hi + 1 == cur.lo`) so
        // contiguous runs like `0, 1, 2, 3, 4, 5 => A; 6 => B` count as 2 ranges rather
        // than 7 fragmented cases (a 2-range switch is already faster as 2 compares).
        std.mem.sort(FlatSwitchCase, flat[0..n_flat], {}, struct {
            fn lessThan(_: void, a: FlatSwitchCase, b: FlatSwitchCase) bool {
                return a.lo < b.lo;
            }
        }.lessThan);
        var n_merged: usize = 0;
        for (flat[0..n_flat]) |c| {
            if (n_merged > 0) {
                const prev = &flat[n_merged - 1];
                if (c.lo <= prev.hi) {
                    valid = false;
                    break;
                }
                if (prev.hi + 1 == c.lo and switchEdgeEql(func, prev.target, prev.args, c.target, c.args)) {
                    prev.hi = c.hi;
                    continue;
                }
            }
            flat[n_merged] = c;
            n_merged += 1;
        }
        if (!valid or n_merged < 4) continue;

        const span = max_hi - min_lo;
        if (span >= 64) continue;

        // Aggregate coalesced intervals by distinct `(target, args)` into up to 3 bitmask groups.
        var groups: [3]SwitchBitmaskGroup = undefined;
        var n_groups: usize = 0;
        var union_mask: u64 = 0;
        var ok_groups = true;
        for (flat[0..n_merged]) |c| {
            const lo_bit: u6 = @intCast(c.lo - min_lo);
            const width: u7 = @intCast(c.hi - c.lo + 1);
            const seg_mask: u64 = if (width == 64)
                std.math.maxInt(u64)
            else
                ((@as(u64, 1) << @intCast(width)) - 1) << lo_bit;
            // Belt-and-suspenders: reject overlapping case ranges rather than miscompiling.
            if ((union_mask & seg_mask) != 0) {
                ok_groups = false;
                break;
            }
            union_mask |= seg_mask;

            var found_idx: ?usize = null;
            for (groups[0..n_groups], 0..) |g, gi| {
                if (switchEdgeEql(func, c.target, c.args, g.target, g.args)) {
                    found_idx = gi;
                    break;
                }
            }
            if (found_idx) |gi| {
                groups[gi].mask |= seg_mask;
                groups[gi].case_count += 1;
                groups[gi].value_count +|= @intCast(width);
                if (c.lo < groups[gi].min_lo) groups[gi].min_lo = c.lo;
            } else {
                if (n_groups >= 3) {
                    ok_groups = false;
                    break;
                }
                groups[n_groups] = .{
                    .target = c.target,
                    .args = c.args,
                    .mask = seg_mask,
                    .case_count = 1,
                    .value_count = @intCast(width),
                    .min_lo = c.lo,
                };
                n_groups += 1;
            }
        }
        if (!ok_groups or n_groups < 2 or n_merged < @max(@as(usize, 4), n_groups + 1)) continue;

        const all_ones: u64 = if (span == 63) std.math.maxInt(u64) else (@as(u64, 1) << @intCast(span + 1)) - 1;
        const all_covered = (union_mask & all_ones) == all_ones;

        // Deterministic dispatch ordering:
        // 1. `u32` masks first (emit zero-register `testl $imm32, r32` on x86_64, AND place
        //    any 64-bit mask last so `all_covered` elides it completely!).
        // 2. Higher covered value count first, then higher case count, then lower `min_lo`.
        std.mem.sort(SwitchBitmaskGroup, groups[0..n_groups], {}, struct {
            fn lessThan(_: void, a: SwitchBitmaskGroup, b: SwitchBitmaskGroup) bool {
                const a_u32 = (a.mask >> 32) == 0;
                const b_u32 = (b.mask >> 32) == 0;
                if (a_u32 != b_u32) return a_u32;
                if (a.value_count != b.value_count) return a.value_count > b.value_count;
                if (a.case_count != b.case_count) return a.case_count > b.case_count;
                return a.min_lo < b.min_lo;
            }
        }.lessThan);

        // Detach old `br_table` and emit single unsigned range guard in `bb`.
        _ = func.blockPtr(bb).insts.pop();
        func.instPtr(tid).block = .none;

        const x64 = if (val_ty == .i64)
            val_id
        else
            try func.appendInst(gpa, bb, .zext, .i64, .{ .un = .{ .a = val_id } });
        const d = if (min_lo == 0) x64 else blk_d: {
            const c_min = try func.addIconst(gpa, bb, .i64, min_lo);
            break :blk_d try func.appendInst(gpa, bb, .sub, .i64, .{ .bin = .{ .a = x64, .b = c_min } });
        };
        const c_span = try func.addIconst(gpa, bb, .i64, span);
        const in_range = try func.appendInst(gpa, bb, .icmp, .i1, .{ .icmp = .{ .cond = .ule, .a = d, .b = c_span } });

        const bb_disp = try func.addBlock(gpa);
        try appendBrIfRanges(gpa, func, bb, in_range, bb_disp, .{}, def_bb, def_args);

        // Inside `bb_disp`, `0 <= d <= span <= 63` holds unconditionally.
        const c_63 = try func.addIconst(gpa, bb_disp, .i64, 63);
        const d_safe = try func.appendInst(gpa, bb_disp, .bit_and, .i64, .{ .bin = .{ .a = d, .b = c_63 } });
        const c_one = try func.addIconst(gpa, bb_disp, .i64, 1);
        const bit = try func.appendInst(gpa, bb_disp, .shl, .i64, .{ .bin = .{ .a = c_one, .b = d_safe } });

        const num_tests: usize = if (all_covered) n_groups - 1 else n_groups;
        var cur_bb = bb_disp;
        for (0..num_tests) |gi| {
            const g = groups[gi];
            const c_mask = try func.addIconst(gpa, cur_bb, .i64, g.mask);
            const masked = try func.appendInst(gpa, cur_bb, .bit_and, .i64, .{ .bin = .{ .a = bit, .b = c_mask } });
            const c_zero = try func.addIconst(gpa, cur_bb, .i64, 0);
            const hit = try func.appendInst(gpa, cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = masked, .b = c_zero } });

            const is_last_test = (gi + 1 == num_tests);
            if (is_last_test) {
                if (all_covered) {
                    const last_g = groups[n_groups - 1];
                    try appendBrIfRanges(gpa, func, cur_bb, hit, g.target, g.args, last_g.target, last_g.args);
                } else {
                    try appendBrIfRanges(gpa, func, cur_bb, hit, g.target, g.args, def_bb, def_args);
                }
            } else {
                const next_bb = try func.addBlock(gpa);
                try appendBrIfRanges(gpa, func, cur_bb, hit, g.target, g.args, next_bb, .{});
                cur_bb = next_bb;
            }
        }

        stats.branches_folded += 1;
        changed = true;
    }
    return changed;
}

/// Splits sparse `br_table` terminators at a large contiguous default-only gap into a
/// two-way `br_if (val <=u pivot), bb_lo, bb_hi` decision node so subsequent rounds of
/// `foldTwoTargetBrTableToBitmask` / `foldMultiTargetBrTableToBitmask` (or compact dense
/// jump tables) can lower each cluster independently without a single oversized indirect
/// jump table spanning empty chasms.
///
/// Trigger conditions (conservative so dense switches like bytecode VMs stay one jump table):
/// 1. **Bit-test cluster decomposition:** `gap >= 8`, both halves satisfy `span < 64` and
///    `<= 3` distinct non-default targets, and the unsplit switch has `total_span >= 64` or
///    `>= 4` distinct targets (e.g. JSON token switches spanning `0x22..0x3a` + `0x5b..0x7d`).
/// 2. **Large dead-hole split:** `gap >= 32`, `total_span >= 64`, `gap * 3 >= total_span`
///    (at least one-third of the table is a single empty gap), both halves have `>= 2` cases,
///    and splitting yields bit-testable or compact `< 512`-span sub-tables.
pub fn splitSparseBrTableClusters(gpa: Allocator, func: *Func, stats: *Stats) Allocator.Error!bool {
    var changed = false;
    const orig_num_blocks = func.blocks.items.len;

    for (0..orig_num_blocks) |bi| {
        const bb = BlockId.fromIndex(@intCast(bi));
        const blk = func.blockConst(bb);
        const tid = blk.terminator() orelse continue;
        const term = func.instConst(tid);
        if (term.op != .br_table) continue;

        const view = func.getBrTable(term.data.br_table.payload);
        if (view.case_count < 4 or view.case_count > 256) continue;
        const val_id = term.data.br_table.val;
        const val_ty = func.instConst(val_id).ty;
        if (val_ty == .i1) continue;
        const info = scalarIntMask(val_ty) orelse continue;
        const def_bb = view.default_bb;
        const def_args = view.default_args;

        var sorted: [256]FlatSwitchCase = undefined;
        var n: usize = 0;
        var valid = true;
        for (0..view.case_count) |ci| {
            const c = view.caseAt(func, @intCast(ci));
            if (c.lo > c.hi or c.hi > info.mask) {
                valid = false;
                break;
            }
            if (switchEdgeEql(func, c.target, c.args, def_bb, def_args)) continue;
            sorted[n] = .{ .lo = c.lo, .hi = c.hi, .target = c.target, .args = c.args };
            n += 1;
        }
        if (!valid or n < 4) continue;

        std.mem.sort(FlatSwitchCase, sorted[0..n], {}, struct {
            fn lessThan(_: void, a: FlatSwitchCase, b: FlatSwitchCase) bool {
                return a.lo < b.lo;
            }
        }.lessThan);
        for (1..n) |i| {
            if (sorted[i].lo <= sorted[i - 1].hi) {
                valid = false;
                break;
            }
        }
        if (!valid) continue;

        const total_span = sorted[n - 1].hi - sorted[0].lo;
        const total_targets = countDistinctTargets(func, sorted[0..n], 4);
        // Compact `<= 3`-target `< 64`-span switches are already handled without splitting.
        if (total_span < 64 and total_targets <= 3) continue;

        var best_split: ?usize = null;
        var best_is_bitmask_pair = false;
        var best_gap: u64 = 0;

        for (1..n) |i| {
            const gap = sorted[i].lo - sorted[i - 1].hi - 1;
            if (gap < 8) continue;

            const span_l = sorted[i - 1].hi - sorted[0].lo;
            const span_r = sorted[n - 1].hi - sorted[i].lo;
            const t_l = countDistinctTargets(func, sorted[0..i], 3);
            const t_r = countDistinctTargets(func, sorted[i..n], 3);
            const left_bm = span_l < 64 and t_l <= 3;
            const right_bm = span_r < 64 and t_r <= 3;

            const cond1 = left_bm and right_bm and (total_span >= 64 or total_targets >= 4);
            const cond2 = gap >= 32 and total_span >= 64 and gap *| 3 >= total_span and
                i >= 2 and (n - i) >= 2 and (left_bm or right_bm or (span_l < 512 and span_r < 512));
            if (!cond1 and !cond2) continue;

            const better = if (best_split == null)
                true
            else if (cond1 != best_is_bitmask_pair)
                cond1
            else
                gap > best_gap;

            if (better) {
                best_split = i;
                best_is_bitmask_pair = cond1;
                best_gap = gap;
            }
        }

        const split_idx = best_split orelse continue;
        const pivot = sorted[split_idx - 1].hi;
        assert(pivot <= info.mask);

        const bb_lo = try func.addBlock(gpa);
        const bb_hi = try func.addBlock(gpa);

        _ = func.blockPtr(bb).insts.pop();
        func.instPtr(tid).block = .none;

        const c_pivot = try func.addIconst(gpa, bb, val_ty, pivot);
        const is_lo = try func.appendInst(gpa, bb, .icmp, .i1, .{ .icmp = .{ .cond = .ule, .a = val_id, .b = c_pivot } });
        try appendBrIfRanges(gpa, func, bb, is_lo, bb_lo, .{}, bb_hi, .{});

        try appendBrTableFlat(gpa, func, bb_lo, val_id, def_bb, def_args, sorted[0..split_idx]);
        try appendBrTableFlat(gpa, func, bb_hi, val_id, def_bb, def_args, sorted[split_idx..n]);

        stats.branches_folded += 1;
        changed = true;
    }
    return changed;
}

/// Collects constant equality/range leaves of a `.i1` `bit_or` tree on the same `(base, ty)`.
fn collectBitOrConstRanges(
    func: *const Func,
    id: InstId,
    out: *[64]ConstRange,
    count: *usize,
    depth: u8,
) bool {
    if (depth > 64 or count.* >= out.len) return false;
    const inst = func.instConst(id);
    if (inst.op == .bit_or and inst.ty == .i1) {
        return collectBitOrConstRanges(func, inst.data.bin.a, out, count, depth + 1) and
            collectBitOrConstRanges(func, inst.data.bin.b, out, count, depth + 1);
    }
    const r = matchConstRange(func, id, false) orelse return false;
    if (count.* > 0 and (r.base != out[0].base or r.ty != out[0].ty)) return false;
    out[count.*] = r;
    count.* += 1;
    return true;
}

/// Folds value-level `.i1` range checks (`(x >= lo) & (x <= hi)` -> `(x - lo) <=u (hi - lo)`,
/// `(x < lo) | (x > hi)` -> `(x - lo) >u (hi - lo)`) and `>= 3`-leaf `.i1` `bit_or` chains
/// on the same integer with `< 64` span into a 64-bit bitmask test.
pub fn foldValueRangeAndBitmask(gpa: Allocator, func: *Func, stats: *Stats) Allocator.Error!bool {
    const total_uses = try computeUseCounts(gpa, func);
    defer gpa.free(total_uses);

    var replace: std.ArrayListUnmanaged(InstId) = .empty;
    defer replace.deinit(gpa);
    try replace.resize(gpa, func.insts.items.len);
    @memset(replace.items, .none);

    var any_replaced = false;
    const num_blocks = func.blocks.items.len;
    for (0..num_blocks) |bi| {
        const bb = BlockId.fromIndex(@intCast(bi));
        const orig_len = func.blockConst(bb).insts.items.len;
        if (orig_len == 0) continue;

        // Track `.i1` `bit_or` nodes consumed by a parent `.i1` `bit_or` in the same block
        // so multi-leaf `bit_or` chains are folded once at their root.
        var idx: usize = 0;
        while (idx < func.blockConst(bb).insts.items.len) : (idx += 1) {
            const iid = func.blockConst(bb).insts.items[idx];
            if (iid.index() >= total_uses.len or total_uses[iid.index()] == 0) continue;
            const inst = func.instConst(iid);
            if (inst.ty != .i1) continue;
            if (inst.op != .bit_and and inst.op != .bit_or) continue;

            var replacement: InstId = .none;
            const before_tail_len = func.blockConst(bb).insts.items.len;

            if (inst.op == .bit_and) {
                if (matchBoundCheck(func, inst.data.bin.a, false)) |b1| {
                    if (matchBoundCheck(func, inst.data.bin.b, false)) |b2| {
                        if (combineRangeBounds(b1, b2)) |rg| {
                            replacement = try appendRangeCheck(gpa, func, bb, b1.base, b1.ty, rg.lo_u, rg.span_u, false);
                        }
                    }
                }
            } else {
                // First try De Morgan negated range: `(x < lo) | (x > hi)` -> `(x - lo) >u (hi - lo)`.
                if (matchBoundCheck(func, inst.data.bin.a, true)) |b1| {
                    if (matchBoundCheck(func, inst.data.bin.b, true)) |b2| {
                        if (combineRangeBounds(b1, b2)) |rg| {
                            replacement = try appendRangeCheck(gpa, func, bb, b1.base, b1.ty, rg.lo_u, rg.span_u, true);
                        }
                    }
                }
                // Otherwise try `>= 3`-leaf constant `bit_or` chain -> 64-bit bitmask.
                if (replacement == .none) {
                    var has_parent_or = false;
                    for (func.blockConst(bb).insts.items[idx + 1 ..]) |later_id| {
                        const later = func.instConst(later_id);
                        if (later.op == .bit_or and later.ty == .i1 and (later.data.bin.a == iid or later.data.bin.b == iid)) {
                            has_parent_or = true;
                            break;
                        }
                    }
                    if (!has_parent_or) {
                        var ranges: [64]ConstRange = undefined;
                        var n_ranges: usize = 0;
                        if (collectBitOrConstRanges(func, iid, &ranges, &n_ranges, 0)) {
                            if (planRangesBitmask(ranges[0..n_ranges], 3, 6)) |plan| {
                                replacement = try emitBitmaskPlan(gpa, func, bb, ranges[0].base, ranges[0].ty, plan);
                            }
                        }
                    }
                }
            }

            if (replacement != .none) {
                // Move the newly appended instructions (from `before_tail_len..new_len`)
                // right before `idx` so dominance is preserved for all uses of `iid`.
                const blk_insts = &func.blockPtr(bb).insts;
                const new_count = blk_insts.items.len - before_tail_len;
                std.mem.rotate(InstId, blk_insts.items[idx..], blk_insts.items.len - idx - new_count);
                idx += new_count; // `iid` is now at `idx`; loop will advance past it.

                if (replace.items.len < func.insts.items.len) {
                    const old_rlen = replace.items.len;
                    try replace.resize(gpa, func.insts.items.len);
                    @memset(replace.items[old_rlen..], .none);
                }
                replace.items[iid.index()] = replacement;
                any_replaced = true;
                stats.branches_folded += 1;
            }
        }
    }

    if (any_replaced) {
        for (func.blocks.items) |*blk| {
            for (blk.insts.items) |iid| {
                rewriteOperands(func, iid, replace.items);
            }
        }
    }
    return any_replaced;
}
