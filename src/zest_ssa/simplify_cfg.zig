//! Target-independent CFG simplification and block-parameter jump threading.
//!
//! Transformations (iterated to a bounded fixpoint):
//! 1. Constant-branch folding (`br_if(iconst)`, identical-target `br_if`, `br_table(iconst)`)
//! 2. Pure `.unreach` arm folding (NEVER folds `.trap` safety checks!)
//! 3. Jump threading: specializes `br_if(param)`, `br_if(icmp(param, const))`, and
//!    `br_table(param)` along incoming edges that pass a constant `iconst`
//! 4. Empty jump-block forwarding (eliminates trampoline/bounce blocks)
//! 5. Single-predecessor linear block merging (`A -> B` where `B` has 1 incoming edge)
//! 6. Dead unreachable-block compaction (dense `BlockId` renumbering)
//!
//! Zero target-arch coupling: operates purely on `ir.Func` and `cfg.Cfg`.
//! Delegates range/bitmask folding (`cfg_range_bitmask.zig`), dominator-guided folding
//! (`cfg_dom_fold.zig`), and if-conversion/tail-merging/TRE (`cfg_tail_ifconv.zig`)
//! while re-exporting all existing public APIs.

const std = @import("std");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;

const ir = @import("ir.zig");
const cfg_mod = @import("cfg.zig");
const eval = @import("eval.zig");
const cfg_range_bitmask = @import("cfg_range_bitmask.zig");
const cfg_dom_fold = @import("cfg_dom_fold.zig");
const cfg_tail_ifconv = @import("cfg_tail_ifconv.zig");

const Func = ir.Func;
const Inst = ir.Inst;
const InstId = ir.InstId;
const BlockId = ir.BlockId;
const ScalarType = ir.ScalarType;
const ICmpCond = ir.ICmpCond;
const ExtraRange = ir.ExtraRange;
const Cfg = cfg_mod.Cfg;

// Re-exported CFG passes (`cfg_tail_ifconv.zig`).
pub const eliminateSelfTailRecursion = cfg_tail_ifconv.eliminateSelfTailRecursion;
pub const lowerConstEqlBytesCalls = cfg_tail_ifconv.lowerConstEqlBytesCalls;

pub const Stats = struct {
    branches_folded: u32 = 0,
    unreach_folded: u32 = 0,
    jumps_threaded: u32 = 0,
    empty_forwarded: u32 = 0,
    blocks_merged: u32 = 0,
    blocks_removed: u32 = 0,
    params_removed: u32 = 0,
    if_converted: u32 = 0,
    returns_merged: u32 = 0,
    blocks_tail_merged: u32 = 0,

    pub fn changedAny(self: Stats) bool {
        return self.branches_folded > 0 or
            self.unreach_folded > 0 or
            self.jumps_threaded > 0 or
            self.empty_forwarded > 0 or
            self.blocks_merged > 0 or
            self.blocks_removed > 0 or
            self.params_removed > 0 or
            self.if_converted > 0 or
            self.returns_merged > 0 or
            self.blocks_tail_merged > 0;
    }
};

/// Evaluates an integer comparison on masked `u64` constant operands.
pub fn evalICmpConst(cond: ICmpCond, a_raw: u64, b_raw: u64, ty: ScalarType, target: ir.TargetConfig) ?bool {
    const bits = ty.bitSize(target);
    if (bits == 0 or bits > 64) return null;
    const mask: u64 = if (bits == 64) std.math.maxInt(u64) else (@as(u64, 1) << @intCast(bits)) - 1;
    const ua = a_raw & mask;
    const ub = b_raw & mask;
    const sa = eval.sextBits(ua, bits);
    const sb = eval.sextBits(ub, bits);
    return switch (cond) {
        .eq => ua == ub,
        .ne => ua != ub,
        .ult => ua < ub,
        .ule => ua <= ub,
        .ugt => ua > ub,
        .uge => ua >= ub,
        .slt => sa < sb,
        .sle => sa <= sb,
        .sgt => sa > sb,
        .sge => sa >= sb,
    };
}

/// Runs CFG simplification to a bounded fixpoint (max 8 rounds), compacting
/// dead unreachable blocks if any became unreachable.
pub fn run(gpa: Allocator, func: *Func) Allocator.Error!Stats {
    var stats: Stats = .{};
    if (func.blocks.items.len == 0) return stats;

    var round: usize = 0;
    while (round < 8) : (round += 1) {
        var round_changed = false;

        if (try foldConstantAndUnreachBranches(gpa, func, &stats)) round_changed = true;
        if (try foldIdentityCondReturns(gpa, func, &stats)) round_changed = true;
        if (try cfg_dom_fold.propagateDominatedEqualities(gpa, func, &stats)) round_changed = true;
        if (try cfg_dom_fold.foldDominatedBranchConditions(gpa, func, &stats)) round_changed = true;
        if (try removeUnusedBlockParams(gpa, func, &stats)) round_changed = true;
        if (try cfg_range_bitmask.localizeBrTableEscapingParams(gpa, func)) round_changed = true;
        if (try threadConstantBlockParams(gpa, func, &stats)) round_changed = true;
        if (try threadDiamondConstantParamBlocks(gpa, func, &stats)) round_changed = true;
        if (try forwardEmptyJumpBlocks(gpa, func, &stats)) round_changed = true;
        if (try cfg_tail_ifconv.ifConvertPureBranches(gpa, func, &stats)) round_changed = true;
        if (try cfg_range_bitmask.fuseDisjointBitfieldBranches(gpa, func, &stats)) round_changed = true;
        if (try cfg_range_bitmask.foldRangeCheckBranches(gpa, func, &stats)) round_changed = true;
        if (try cfg_range_bitmask.foldOrChainToBitmaskBranches(gpa, func, &stats)) round_changed = true;
        if (try cfg_range_bitmask.foldTwoTargetBrTableToBitmask(gpa, func, &stats)) round_changed = true;
        if (try cfg_range_bitmask.foldMultiTargetBrTableToBitmask(gpa, func, &stats)) round_changed = true;
        if (try cfg_range_bitmask.splitSparseBrTableClusters(gpa, func, &stats)) round_changed = true;
        if (try cfg_range_bitmask.foldValueRangeAndBitmask(gpa, func, &stats)) round_changed = true;
        if (try cfg_dom_fold.subsumeDisjointGuards(gpa, func, &stats)) round_changed = true;
        if (try cfg_tail_ifconv.tailMergeIdenticalReturnBlocks(gpa, func, &stats)) round_changed = true;
        if (try compactUnreachableBlocks(gpa, func, &stats)) round_changed = true;
        if (try cfg_tail_ifconv.tailMergeIdenticalBlocks(gpa, func, &stats)) round_changed = true;
        if (try compactUnreachableBlocks(gpa, func, &stats)) round_changed = true;
        if (try eliminateSinglePredBlockParams(gpa, func, &stats)) round_changed = true;
        if (try eliminateUniformBlockParams(gpa, func, &stats)) round_changed = true;
        if (try mergeLinearBlocks(gpa, func, &stats)) round_changed = true;

        if (!round_changed) break;
    }

    _ = try compactUnreachableBlocks(gpa, func, &stats);
    return stats;
}

fn isPureUnreachBlock(func: *const Func, bb: BlockId) bool {
    const blk = func.blockConst(bb);
    if (blk.insts.items.len != 1) return false;
    return func.instConst(blk.insts.items[0]).op == .unreach;
}

/// Result of `extractPureRetVal`: either a live SSA value visible at the branch site or an
/// inline constant immediate (safe even when the `.iconst` lived inside the return block).
const PureRetVal = union(enum) {
    inst: InstId,
    imm: u64,
};

/// Extracts the returned SSA value or constant immediate from a pure return block
/// (allowing zero-side-effect `.iconst` definitions inside the block and up to 2 pure
/// `.jmp` trampoline hops), substituting incoming `edge_args` for block parameters.
fn extractPureRetVal(func: *const Func, start_bb: BlockId, start_edge_args: ExtraRange) ?PureRetVal {
    var bb = start_bb;
    var edge_args = start_edge_args;
    var hops: u32 = 0;
    while (hops < 3) : (hops += 1) {
        const blk = func.blockConst(bb);
        if (blk.insts.items.len == 0) return null;
        // All non-terminator instructions in the block must be pure `.iconst`s.
        for (blk.insts.items[0 .. blk.insts.items.len - 1]) |iid| {
            if (func.instConst(iid).op != .iconst) return null;
        }
        const term = func.instConst(blk.insts.items[blk.insts.items.len - 1]);
        switch (term.op) {
            .ret => {
                const rvals = func.extraInsts(term.data.ret.vals);
                if (rvals.len != 1) return null;
                const rv = rvals[0];
                const rv_inst = func.instConst(rv);
                if (rv_inst.op == .iconst) return .{ .imm = rv_inst.data.imm64 };
                if (rv_inst.block == bb) {
                    // Must be a block param of `bb`.
                    if (rv_inst.op != .block_param) return null;
                    const pidx = rv_inst.data.param_index;
                    if (pidx >= edge_args.len) return null;
                    const passed = func.extraInsts(edge_args)[pidx];
                    const pi = func.instConst(passed);
                    if (pi.op == .iconst) return .{ .imm = pi.data.imm64 };
                    return .{ .inst = passed };
                }
                return .{ .inst = rv };
            },
            .jmp => {
                const next_bb = term.data.jmp.target;
                if (next_bb == bb) return null;
                const jargs = func.extraInsts(term.data.jmp.args);
                // Only follow trampolines that don't synthesize non-const local args
                // (or forward 0/1 args cleanly).
                if (jargs.len == 0) {
                    bb = next_bb;
                    edge_args = .empty;
                    continue;
                }
                if (jargs.len == 1) {
                    const a0 = jargs[0];
                    const a0_i = func.instConst(a0);
                    if (a0_i.block == bb and a0_i.op == .block_param) {
                        const pidx = a0_i.data.param_index;
                        if (pidx >= edge_args.len) return null;
                        // Follow with a single-element view from `edge_args` only if `edge_args.len == 1`.
                        if (edge_args.len != 1 or pidx != 0) return null;
                        bb = next_bb;
                        continue;
                    }
                    bb = next_bb;
                    edge_args = term.data.jmp.args;
                    continue;
                }
                return null;
            },
            else => return null,
        }
    }
    return null;
}

/// Returns true iff extracted pure return value `pv` matches SSA operand `id` (by `InstId`
/// identity or by matching `.iconst` immediate value).
fn pureRetMatchesInst(func: *const Func, pv: PureRetVal, id: InstId) bool {
    return switch (pv) {
        .inst => |i| i == id,
        .imm => |v| blk: {
            const inst = func.instConst(id);
            break :blk inst.op == .iconst and inst.data.imm64 == v;
        },
    };
}

/// Removes `target_id` from `blk` when it is pure (`isPure()`) and has zero remaining uses
/// across `func`, freeing dead comparisons/constants left between a tail call and `ret`.
fn removeIfUnusedPureInBlock(func: *Func, blk: *ir.Block, target_id: InstId) bool {
    const ti = func.instConst(target_id);
    if (!ti.op.isPure()) return false;
    const Finder = struct {
        needle: InstId,
        found: bool = false,
        fn visit(self: *@This(), id: InstId) error{}!void {
            if (id == self.needle) self.found = true;
        }
    };
    var f: Finder = .{ .needle = target_id };
    for (func.blocks.items) |*b| {
        for (b.insts.items) |iid| {
            func.forEachOperand(func.instConst(iid), &f, error{}, Finder.visit) catch unreachable;
            if (f.found) return false;
        }
    }
    for (blk.insts.items, 0..) |iid, idx| {
        if (iid == target_id) {
            _ = blk.insts.orderedRemove(idx);
            func.instPtr(target_id).block = .none;
            return true;
        }
    }
    return false;
}

/// Folds identity conditional return diamonds directly into `ret x`:
///   `br_if(icmp_eq(x, c), bb_ret_c, bb_ret_x)` -> `ret x`
///   `br_if(icmp_ne(x, c), bb_ret_x, bb_ret_c)` -> `ret x`
///   `br_if(b: i1, bb_ret_1, bb_ret_0)` -> `ret b` (when `ret_ty == .i1`)
/// Unblocks both sibling tail calls (`repalloc_extended`, indirect `walker` calls) and
/// self-tail-recursion elimination (`expression_tree_walker_impl`).
fn foldIdentityCondReturns(gpa: Allocator, func: *Func, stats: *Stats) Allocator.Error!bool {
    if (func.ret_types.items.len != 1) return false;
    const ret_ty = func.ret_types.items[0];
    var changed = false;
    for (func.blocks.items) |*blk| {
        if (blk.insts.items.len == 0) continue;
        const term_id = blk.insts.items[blk.insts.items.len - 1];
        const term = func.instConst(term_id);
        if (term.op != .br_if) continue;
        const cond_id = term.data.br_if.cond;
        const cond_i = func.instConst(cond_id);
        const br = func.getBrIf(term.data.br_if.payload);
        const t_val = extractPureRetVal(func, br.then_bb, br.then_args) orelse continue;
        const e_val = extractPureRetVal(func, br.else_bb, br.else_args) orelse continue;

        var x_val: ?InstId = null;
        if (cond_i.op == .icmp) {
            const ic = cond_i.data.icmp;
            if (ic.cond == .eq or ic.cond == .ne) {
                const a = ic.a;
                const b = ic.b;
                x_val = if (ic.cond == .eq) blk_eq: {
                    if (pureRetMatchesInst(func, t_val, b) and pureRetMatchesInst(func, e_val, a)) break :blk_eq a;
                    if (pureRetMatchesInst(func, t_val, a) and pureRetMatchesInst(func, e_val, b)) break :blk_eq b;
                    if (ret_ty == .i1 and t_val == .imm and t_val.imm == 0 and e_val == .imm and e_val.imm == 1) {
                        const bi = func.instConst(b);
                        if (bi.op == .iconst and bi.data.imm64 == 0 and func.instConst(a).ty == .i1) break :blk_eq a;
                        const ai = func.instConst(a);
                        if (ai.op == .iconst and ai.data.imm64 == 0 and func.instConst(b).ty == .i1) break :blk_eq b;
                    }
                    break :blk_eq null;
                } else blk_ne: {
                    if (pureRetMatchesInst(func, t_val, a) and pureRetMatchesInst(func, e_val, b)) break :blk_ne a;
                    if (pureRetMatchesInst(func, t_val, b) and pureRetMatchesInst(func, e_val, a)) break :blk_ne b;
                    if (ret_ty == .i1 and t_val == .imm and t_val.imm == 1 and e_val == .imm and e_val.imm == 0) {
                        const bi = func.instConst(b);
                        if (bi.op == .iconst and bi.data.imm64 == 0 and func.instConst(a).ty == .i1) break :blk_ne a;
                        const ai = func.instConst(a);
                        if (ai.op == .iconst and ai.data.imm64 == 0 and func.instConst(b).ty == .i1) break :blk_ne b;
                    }
                    break :blk_ne null;
                };
            }
        }
        if (x_val == null and ret_ty == .i1 and cond_i.ty == .i1) {
            if (t_val == .imm and t_val.imm == 1 and e_val == .imm and e_val.imm == 0) {
                x_val = cond_id;
            }
        }
        if (x_val) |rv| {
            if (func.instConst(rv).ty != ret_ty) continue;
            const dead_cond_a: InstId = if (cond_i.op == .icmp) cond_i.data.icmp.a else .none;
            const dead_cond_b: InstId = if (cond_i.op == .icmp) cond_i.data.icmp.b else .none;
            const one = [1]InstId{rv};
            const r = try func.addInstList(gpa, &one);
            const term_p = func.instPtr(term_id);
            term_p.op = .ret;
            term_p.ty = .void;
            term_p.data = .{ .ret = .{ .vals = r } };
            if (cond_id != rv) {
                if (removeIfUnusedPureInBlock(func, blk, cond_id)) {
                    if (dead_cond_a != .none and dead_cond_a != rv) {
                        _ = removeIfUnusedPureInBlock(func, blk, dead_cond_a);
                    }
                    if (dead_cond_b != .none and dead_cond_b != rv) {
                        _ = removeIfUnusedPureInBlock(func, blk, dead_cond_b);
                    }
                }
            }
            stats.branches_folded += 1;
            changed = true;
        }
    }
    return changed;
}

pub fn extraArgsEqual(func: *const Func, a: ExtraRange, b: ExtraRange) bool {
    if (a.len != b.len) return false;
    const sa = func.extraInsts(a);
    const sb = func.extraInsts(b);
    return std.mem.eql(InstId, sa, sb);
}

fn foldConstantAndUnreachBranches(gpa: Allocator, func: *Func, stats: *Stats) Allocator.Error!bool {
    var changed = false;

    for (func.blocks.items, 0..) |*blk, bi| {
        const bb = BlockId.fromIndex(@intCast(bi));
        if (blk.insts.items.len == 0) continue;
        const term_id = blk.insts.items[blk.insts.items.len - 1];
        const term = func.instConst(term_id);

        switch (term.op) {
            .br_if => {
                const payload = term.data.br_if.payload;
                const br = func.getBrIf(payload);
                const cond_id = term.data.br_if.cond;
                const cond_inst = func.instConst(cond_id);

                // 1. Constant condition `br_if(iconst)`
                if (cond_inst.op == .iconst) {
                    const take_then = cond_inst.data.imm64 != 0;
                    const dst_bb = if (take_then) br.then_bb else br.else_bb;
                    const dst_args = if (take_then) br.then_args else br.else_args;
                    const mut_t = func.instPtr(term_id);
                    mut_t.op = .jmp;
                    mut_t.data = .{ .jmp = .{ .target = dst_bb, .args = dst_args } };
                    stats.branches_folded += 1;
                    changed = true;
                    continue;
                }

                // 1b. Strip `trunc(zext*(x: i1))` wrapper on `br_if` condition.
                if (cond_inst.op == .trunc) {
                    var src_id = cond_inst.data.un.a;
                    var steps: usize = 0;
                    while (steps < 8) : (steps += 1) {
                        const si = func.instConst(src_id);
                        if (si.op != .zext) break;
                        src_id = si.data.un.a;
                    }
                    if (func.instConst(src_id).ty == .i1) {
                        func.instPtr(term_id).data.br_if.cond = src_id;
                        changed = true;
                        continue;
                    }
                }

                // 1c. Constant `br_if(icmp(iconst, iconst))`, self-compare `icmp(x, x)`,
                //     and `br_if(icmp(cond, zext*(x: i1), iconst))` (e.g. exposed after CFG
                //     block-param substitution when GVN has already run).
                if (cond_inst.op == .icmp) {
                    const cmp = cond_inst.data.icmp;
                    const a_i = func.instConst(cmp.a);
                    const b_i = func.instConst(cmp.b);
                    const maybe_const: ?bool = if (cmp.a == cmp.b)
                        switch (cmp.cond) {
                            .eq, .sle, .sge, .ule, .uge => true,
                            .ne, .slt, .sgt, .ult, .ugt => false,
                        }
                    else if (a_i.op == .iconst and b_i.op == .iconst)
                        evalICmpConst(cmp.cond, a_i.data.imm64, b_i.data.imm64, a_i.ty, func.target)
                    else
                        null;

                    if (maybe_const) |take_then| {
                        const dst_bb = if (take_then) br.then_bb else br.else_bb;
                        const dst_args = if (take_then) br.then_args else br.else_args;
                        const mut_t = func.instPtr(term_id);
                        mut_t.op = .jmp;
                        mut_t.data = .{ .jmp = .{ .target = dst_bb, .args = dst_args } };
                        stats.branches_folded += 1;
                        changed = true;
                        continue;
                    }

                    // Strip `icmp(cond, zext*(x: i1), iconst)` (or constant on LHS) directly on `br_if`.
                    const norm: ?struct { cond: ICmpCond, lhs: InstId, rhs_k: u64, cmp_ty: ScalarType } =
                        if (b_i.op == .iconst)
                            .{ .cond = cmp.cond, .lhs = cmp.a, .rhs_k = b_i.data.imm64, .cmp_ty = a_i.ty }
                        else if (a_i.op == .iconst)
                            .{ .cond = cmp.cond.swap(), .lhs = cmp.b, .rhs_k = a_i.data.imm64, .cmp_ty = b_i.ty }
                        else
                            null;
                    if (norm) |n| {
                        var base_id = n.lhs;
                        var steps: usize = 0;
                        while (steps < 8) : (steps += 1) {
                            const bi_inst = func.instConst(base_id);
                            if (bi_inst.op != .zext) break;
                            base_id = bi_inst.data.un.a;
                        }
                        if (func.instConst(base_id).ty == .i1) {
                            const wf = evalICmpConst(n.cond, 0, n.rhs_k, n.cmp_ty, func.target);
                            const wt = evalICmpConst(n.cond, 1, n.rhs_k, n.cmp_ty, func.target);
                            if (wf != null and wt != null) {
                                if (wt.? == wf.?) {
                                    const dst_bb = if (wt.?) br.then_bb else br.else_bb;
                                    const dst_args = if (wt.?) br.then_args else br.else_args;
                                    const mut_t = func.instPtr(term_id);
                                    mut_t.op = .jmp;
                                    mut_t.data = .{ .jmp = .{ .target = dst_bb, .args = dst_args } };
                                    stats.branches_folded += 1;
                                    changed = true;
                                    continue;
                                }
                                func.instPtr(term_id).data.br_if.cond = base_id;
                                if (!wt.?) {
                                    // Negated sense: swap `(then_bb, then_args) <-> (else_bb, else_args)`.
                                    const s = func.extra.items[payload..][0..6];
                                    std.mem.swap(u32, &s[0], &s[3]);
                                    std.mem.swap(u32, &s[1], &s[4]);
                                    std.mem.swap(u32, &s[2], &s[5]);
                                }
                                changed = true;
                                continue;
                            }
                        }
                    }
                }

                // 2. Identical target & identical args
                if (br.then_bb == br.else_bb and extraArgsEqual(func, br.then_args, br.else_args)) {
                    const mut_t = func.instPtr(term_id);
                    mut_t.op = .jmp;
                    mut_t.data = .{ .jmp = .{ .target = br.then_bb, .args = br.then_args } };
                    stats.branches_folded += 1;
                    changed = true;
                    continue;
                }

                // 3. Pure `.unreach` arm fold (never folds `.trap`!)
                const then_unreach = isPureUnreachBlock(func, br.then_bb);
                const else_unreach = isPureUnreachBlock(func, br.else_bb);
                if (then_unreach and else_unreach) {
                    const mut_t = func.instPtr(term_id);
                    mut_t.op = .unreach;
                    mut_t.data = .{ .none = {} };
                    stats.unreach_folded += 1;
                    changed = true;
                } else if (then_unreach) {
                    const mut_t = func.instPtr(term_id);
                    mut_t.op = .jmp;
                    mut_t.data = .{ .jmp = .{ .target = br.else_bb, .args = br.else_args } };
                    stats.unreach_folded += 1;
                    changed = true;
                } else if (else_unreach) {
                    const mut_t = func.instPtr(term_id);
                    mut_t.op = .jmp;
                    mut_t.data = .{ .jmp = .{ .target = br.then_bb, .args = br.then_args } };
                    stats.unreach_folded += 1;
                    changed = true;
                }
            },
            .br_table => {
                const view = func.getBrTable(term.data.br_table.payload);
                const val_inst = func.instConst(term.data.br_table.val);
                if (val_inst.op == .iconst) {
                    const v = val_inst.data.imm64;
                    var dst_bb = view.default_bb;
                    var dst_args = view.default_args;
                    for (0..view.case_count) |ci| {
                        const c = view.caseAt(func, @intCast(ci));
                        if (v >= c.lo and v <= c.hi) {
                            dst_bb = c.target;
                            dst_args = c.args;
                            break;
                        }
                    }
                    const mut_t = func.instPtr(term_id);
                    mut_t.op = .jmp;
                    mut_t.data = .{ .jmp = .{ .target = dst_bb, .args = dst_args } };
                    stats.branches_folded += 1;
                    changed = true;
                } else if (view.case_count == 0) {
                    const mut_t = func.instPtr(term_id);
                    mut_t.op = .jmp;
                    mut_t.data = .{ .jmp = .{ .target = view.default_bb, .args = view.default_args } };
                    stats.branches_folded += 1;
                    changed = true;
                } else {
                    // Prune any `br_table` cases whose `(target, args)` equal `(default_bb, default_args)`.
                    // If 0 cases remain -> `jmp default`; if 1 single-value case (`lo == hi`) remains ->
                    // `br_if(icmp_eq(val, lo), case_target, default)` (unlocking `test r, r; jz` and
                    // `omit_frame_pointer`).
                    var kept_count: u32 = 0;
                    var first_kept_ci: u32 = 0;
                    for (0..view.case_count) |ci| {
                        const c = view.caseAt(func, @intCast(ci));
                        if (c.target != view.default_bb or !extraArgsEqual(func, c.args, view.default_args)) {
                            if (kept_count == 0) first_kept_ci = @intCast(ci);
                            kept_count += 1;
                        }
                    }
                    if (kept_count == 0) {
                        const mut_t = func.instPtr(term_id);
                        mut_t.op = .jmp;
                        mut_t.data = .{ .jmp = .{ .target = view.default_bb, .args = view.default_args } };
                        stats.branches_folded += 1;
                        changed = true;
                    } else if (kept_count == 1) {
                        const only_c = view.caseAt(func, first_kept_ci);
                        const val_id = term.data.br_table.val;
                        const val_ty = func.instConst(val_id).ty;
                        const single_val_ok = only_c.lo == only_c.hi and blk_m: {
                            const info = brTableIntMask(val_ty) orelse break :blk_m false;
                            break :blk_m only_c.lo <= info.mask;
                        };
                        if (single_val_ok) {
                            const term_pos = func.blockConst(bb).insts.items.len - 1;
                            const c_imm = try func.addIconst(gpa, bb, val_ty, only_c.lo);
                            const cmp_id = try func.appendInst(gpa, bb, .icmp, .i1, .{
                                .icmp = .{ .cond = .eq, .a = val_id, .b = c_imm },
                            });
                            const blk_insts = &func.blockPtr(bb).insts;
                            blk_insts.items.len -= 2;
                            try blk_insts.insertSlice(gpa, term_pos, &.{ c_imm, cmp_id });
                            const br_payload: u32 = @intCast(func.extra.items.len);
                            try func.extra.appendSlice(gpa, &.{
                                @backingInt(only_c.target),
                                only_c.args.start,
                                only_c.args.len,
                                @backingInt(view.default_bb),
                                view.default_args.start,
                                view.default_args.len,
                            });
                            const mut_t = func.instPtr(term_id);
                            mut_t.op = .br_if;
                            mut_t.data = .{ .br_if = .{ .cond = cmp_id, .payload = br_payload } };
                            stats.branches_folded += 1;
                            changed = true;
                        } else if (kept_count < view.case_count) {
                            const new_payload: u32 = @intCast(func.extra.items.len);
                            try func.extra.ensureUnusedCapacity(gpa, 4 + 7);
                            func.extra.appendSliceAssumeCapacity(&.{
                                @backingInt(view.default_bb),
                                view.default_args.start,
                                view.default_args.len,
                                1,
                                @truncate(only_c.lo),
                                @truncate(only_c.lo >> 32),
                                @truncate(only_c.hi),
                                @truncate(only_c.hi >> 32),
                                @backingInt(only_c.target),
                                only_c.args.start,
                                only_c.args.len,
                            });
                            func.instPtr(term_id).data.br_table.payload = new_payload;
                            stats.branches_folded += 1;
                            changed = true;
                        }
                    } else if (kept_count < view.case_count) {
                        const new_payload: u32 = @intCast(func.extra.items.len);
                        try func.extra.ensureUnusedCapacity(gpa, 4 + @as(usize, kept_count) * 7);
                        func.extra.appendSliceAssumeCapacity(&.{
                            @backingInt(view.default_bb),
                            view.default_args.start,
                            view.default_args.len,
                            kept_count,
                        });
                        for (0..view.case_count) |ci| {
                            const c = view.caseAt(func, @intCast(ci));
                            if (c.target == view.default_bb and extraArgsEqual(func, c.args, view.default_args)) continue;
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
                        func.instPtr(term_id).data.br_table.payload = new_payload;
                        stats.branches_folded += 1;
                        changed = true;
                    }
                }
            },
            else => {},
        }
    }

    return changed;
}

const ThreadSpec = union(enum) {
    none,
    br_if_param: struct { param_idx: u32 },
    br_if_icmp_param: struct { param_idx: u32, cond: ICmpCond, rhs_const: u64, cmp_ty: ScalarType },
    br_table_param: struct { param_idx: u32, val_mask: u64 },
};

pub const BrTableParamMatch = struct {
    param_idx: u32,
    /// Bitmask applied to an incoming constant argument to reproduce the exact value
    /// dispatched by `br_table` (handles direct `br_table(param)` as well as Zig's
    /// odd-width enum canonicalization `bit_and(param, mask)` and `zext`/`trunc(param)`).
    val_mask: u64,
};

/// Returns `(bits, mask)` for scalar integer `br_table` discriminants, including `.i1`
/// (2-variant Zig `enum { s0, s1 }` goto state machines such as PG `socket_putmessage`).
fn brTableIntMask(ty: ScalarType) ?struct { bits: u16, mask: u64 } {
    if (ty == .i1) return .{ .bits = 1, .mask = 1 };
    const info = cfg_range_bitmask.scalarIntMask(ty) orelse return null;
    return .{ .bits = info.bits, .mask = info.mask };
}

/// Matches a pure `br_table` dispatch block `bb` whose only live side effect is branching
/// on one of its own block parameters `p`, optionally through a single single-use pure
/// masking/width-conversion instruction (`bit_and(p, iconst)`, `zext(p)`, or `trunc(p)`).
///
/// Why: Zig labeled-switch state machines with odd-width enums (e.g. `Tokenizer.State`
/// backed by `u6` -> `and $0x3f`) emit `[iconst(0x3f)?, bit_and(state, 0x3f), br_table]`
/// in the dispatch header. Allowing that exact single-use mask lets `localizeBrTableEscapingParams`
/// and `threadConstantBlockParams` eliminate 100% of indirect dispatch jumps on constant
/// state transitions (`continue :state .identifier` -> tight direct inner loop).
pub fn matchBrTableParam(func: *const Func, bb: BlockId, total_uses: []const u32) ?BrTableParamMatch {
    const blk = func.blockConst(bb);
    const n = blk.insts.items.len;
    if (blk.params.items.len == 0 or n == 0 or n > 3) return null;
    const term_id = blk.insts.items[n - 1];
    const term = func.instConst(term_id);
    if (term.op != .br_table) return null;

    const val_id = term.data.br_table.val;
    const val_inst = func.instConst(val_id);

    if (n == 1) {
        if (val_inst.op != .block_param or val_inst.block != bb) return null;
        const info = brTableIntMask(val_inst.ty) orelse return null;
        return .{ .param_idx = val_inst.data.param_index, .val_mask = info.mask };
    }

    // `n == 2` or `n == 3`: `val_id` must be a single-use pure transform in `bb`
    // (`bit_and(param, iconst)`, `zext(param)`, or `trunc(param)`), and any third
    // instruction in `bb` may only be the single-use `iconst` feeding `bit_and`.
    if (val_inst.block != bb or total_uses[val_id.index()] != 1) return null;
    var param_id: InstId = .none;
    var const_id: InstId = .none;
    var mask: u64 = 0;

    switch (val_inst.op) {
        .bit_and => {
            const a_id = val_inst.data.bin.a;
            const b_id = val_inst.data.bin.b;
            const a_i = func.instConst(a_id);
            const b_i = func.instConst(b_id);
            const out_info = brTableIntMask(val_inst.ty) orelse return null;
            if (a_i.op == .block_param and a_i.block == bb and b_i.op == .iconst) {
                param_id = a_id;
                const_id = b_id;
                mask = b_i.data.imm64 & out_info.mask;
            } else if (b_i.op == .block_param and b_i.block == bb and a_i.op == .iconst) {
                param_id = b_id;
                const_id = a_id;
                mask = a_i.data.imm64 & out_info.mask;
            } else {
                return null;
            }
        },
        .zext => {
            const a_id = val_inst.data.un.a;
            const a_i = func.instConst(a_id);
            if (a_i.op != .block_param or a_i.block != bb) return null;
            const in_info = brTableIntMask(a_i.ty) orelse return null;
            param_id = a_id;
            mask = in_info.mask;
        },
        .trunc => {
            const a_id = val_inst.data.un.a;
            const a_i = func.instConst(a_id);
            if (a_i.op != .block_param or a_i.block != bb) return null;
            const out_info = brTableIntMask(val_inst.ty) orelse return null;
            param_id = a_id;
            mask = out_info.mask;
        },
        else => return null,
    }

    // Ensure every non-terminator instruction in `bb` is strictly `val_id` or `const_id`
    // (with `total_uses == 1`) so bypassing `bb` drops zero side effects or escaping defs.
    for (blk.insts.items[0 .. n - 1]) |iid| {
        if (iid == val_id) continue;
        if (const_id != .none and iid == const_id and total_uses[iid.index()] == 1) continue;
        return null;
    }

    return .{
        .param_idx = func.instConst(param_id).data.param_index,
        .val_mask = mask,
    };
}

pub fn computeUseCounts(gpa: Allocator, func: *const Func) Allocator.Error![]u32 {
    const counts = try gpa.alloc(u32, func.insts.items.len);
    @memset(counts, 0);
    for (func.blocks.items) |*blk| {
        for (blk.insts.items) |iid| {
            const inst = func.instConst(iid);
            const Counter = struct {
                c: []u32,
                fn visit(s: *@This(), ref: InstId) error{}!void {
                    s.c[ref.index()] +|= 1;
                }
            };
            var ctx: Counter = .{ .c = counts };
            func.forEachOperand(inst, &ctx, error{}, Counter.visit) catch unreachable;
        }
    }
    return counts;
}

/// Returns true iff NO block param of `bb` is used outside `bb`'s own instructions.
pub fn blockParamsStayLocal(func: *const Func, bb: BlockId, total_uses: []const u32) bool {
    const blk = func.blockConst(bb);
    if (blk.params.items.len == 0) return true;

    for (blk.params.items) |pid| {
        var local_uses: u32 = 0;
        for (blk.insts.items) |iid| {
            const inst = func.instConst(iid);
            const LocalCounter = struct {
                target: InstId,
                n: u32 = 0,
                fn visit(s: *@This(), ref: InstId) error{}!void {
                    if (ref == s.target) s.n += 1;
                }
            };
            var lc: LocalCounter = .{ .target = pid };
            func.forEachOperand(inst, &lc, error{}, LocalCounter.visit) catch unreachable;
            local_uses += lc.n;
        }
        if (local_uses != total_uses[pid.index()]) return false;
    }
    return true;
}

fn substituteEdgeArgs(
    gpa: Allocator,
    func: *const Func,
    src_blk: BlockId,
    incoming_args: ExtraRange,
    target_args: ExtraRange,
    out: *std.ArrayListUnmanaged(InstId),
) Allocator.Error!void {
    out.clearRetainingCapacity();
    const in_slice = func.extraInsts(incoming_args);
    const tgt_slice = func.extraInsts(target_args);
    const src_params = func.blockConst(src_blk).params.items;
    try out.ensureTotalCapacity(gpa, tgt_slice.len);

    for (tgt_slice) |arg| {
        const a_inst = func.instConst(arg);
        if (a_inst.op == .block_param and a_inst.block == src_blk) {
            const pidx = a_inst.data.param_index;
            assert(pidx < src_params.len and pidx < in_slice.len);
            out.appendAssumeCapacity(in_slice[pidx]);
        } else {
            out.appendAssumeCapacity(arg);
        }
    }
}

/// Threads incoming edges carrying a constant block argument straight through
/// pure dispatch blocks (`br_if(param)`, `br_if(icmp(param, const))`, `br_table(param)`).
fn threadConstantBlockParams(gpa: Allocator, func: *Func, stats: *Stats) Allocator.Error!bool {
    const num_blocks = func.blocks.items.len;
    const total_uses = try computeUseCounts(gpa, func);
    defer gpa.free(total_uses);

    const specs = try gpa.alloc(ThreadSpec, num_blocks);
    defer gpa.free(specs);
    @memset(specs, .none);

    const params_local = try gpa.alloc(bool, num_blocks);
    defer gpa.free(params_local);
    @memset(params_local, false);

    var any_spec = false;
    for (1..num_blocks) |bi| {
        const bb = BlockId.fromIndex(@intCast(bi));
        const blk = func.blockConst(bb);
        if (blk.params.items.len == 0 or blk.insts.items.len == 0) continue;
        const term_id = blk.insts.items[blk.insts.items.len - 1];
        const term = func.instConst(term_id);

        if (matchBrTableParam(func, bb, total_uses)) |m| {
            params_local[bi] = blockParamsStayLocal(func, bb, total_uses);
            specs[bi] = .{ .br_table_param = .{ .param_idx = m.param_idx, .val_mask = m.val_mask } };
            any_spec = true;
        } else if (blk.insts.items.len == 1) {
            params_local[bi] = blockParamsStayLocal(func, bb, total_uses);
            if (term.op == .br_if) {
                const ci = func.instConst(term.data.br_if.cond);
                if (ci.op == .block_param and ci.block == bb) {
                    specs[bi] = .{ .br_if_param = .{ .param_idx = ci.data.param_index } };
                    any_spec = true;
                }
            }
        } else if (term.op == .br_if) {
            var all_pure = true;
            for (blk.insts.items[0 .. blk.insts.items.len - 1]) |iid| {
                if (!func.instConst(iid).op.isPure()) {
                    all_pure = false;
                    break;
                }
            }
            if (!all_pure) continue;
            const cond_id = term.data.br_if.cond;
            const cond_inst = func.instConst(cond_id);
            if (cond_inst.op == .block_param and cond_inst.block == bb) {
                // Extra pure insts in `bb` -> only safe to thread to 0-succ sinks (`params_local = false`).
                params_local[bi] = false;
                specs[bi] = .{ .br_if_param = .{ .param_idx = cond_inst.data.param_index } };
                any_spec = true;
            } else if (cond_inst.op == .icmp and cond_inst.block == bb) {
                const is_strict_two = (blk.insts.items.len == 2 and total_uses[cond_id.index()] == 1);
                params_local[bi] = is_strict_two and blockParamsStayLocal(func, bb, total_uses);
                const lhs = func.instConst(cond_inst.data.icmp.a);
                const rhs = func.instConst(cond_inst.data.icmp.b);
                if (lhs.op == .block_param and lhs.block == bb and rhs.op == .iconst) {
                    specs[bi] = .{ .br_if_icmp_param = .{
                        .param_idx = lhs.data.param_index,
                        .cond = cond_inst.data.icmp.cond,
                        .rhs_const = rhs.data.imm64,
                        .cmp_ty = lhs.ty,
                    } };
                    any_spec = true;
                } else if (rhs.op == .block_param and rhs.block == bb and lhs.op == .iconst) {
                    specs[bi] = .{ .br_if_icmp_param = .{
                        .param_idx = rhs.data.param_index,
                        .cond = cond_inst.data.icmp.cond.swap(),
                        .rhs_const = lhs.data.imm64,
                        .cmp_ty = rhs.ty,
                    } };
                    any_spec = true;
                }
            }
        }
    }

    if (!any_spec) return false;

    var changed = false;
    var sub_args: std.ArrayListUnmanaged(InstId) = .empty;
    defer sub_args.deinit(gpa);

    for (0..num_blocks) |bi| {
        const blk = func.blockConst(BlockId.fromIndex(@intCast(bi)));
        if (blk.insts.items.len == 0) continue;
        const term_id = blk.insts.items[blk.insts.items.len - 1];
        const term = func.instConst(term_id);

        switch (term.op) {
            .jmp => {
                if (try tryThreadEdge(gpa, func, specs, params_local, term.data.jmp.target, term.data.jmp.args, &sub_args)) |res| {
                    const new_range = try func.addInstList(gpa, sub_args.items);
                    func.instPtr(term_id).data.jmp = .{ .target = res, .args = new_range };
                    stats.jumps_threaded += 1;
                    changed = true;
                }
            },
            .br_if => {
                const payload = term.data.br_if.payload;
                const br = func.getBrIf(payload);
                if (try tryThreadEdge(gpa, func, specs, params_local, br.then_bb, br.then_args, &sub_args)) |res| {
                    const new_range = try func.addInstList(gpa, sub_args.items);
                    func.extra.items[payload + 0] = @backingInt(res);
                    func.extra.items[payload + 1] = new_range.start;
                    func.extra.items[payload + 2] = new_range.len;
                    stats.jumps_threaded += 1;
                    changed = true;
                }
                if (try tryThreadEdge(gpa, func, specs, params_local, br.else_bb, br.else_args, &sub_args)) |res| {
                    const new_range = try func.addInstList(gpa, sub_args.items);
                    func.extra.items[payload + 3] = @backingInt(res);
                    func.extra.items[payload + 4] = new_range.start;
                    func.extra.items[payload + 5] = new_range.len;
                    stats.jumps_threaded += 1;
                    changed = true;
                }
            },
            .br_table => {
                const payload = term.data.br_table.payload;
                const view = func.getBrTable(payload);
                if (try tryThreadEdge(gpa, func, specs, params_local, view.default_bb, view.default_args, &sub_args)) |res| {
                    const new_range = try func.addInstList(gpa, sub_args.items);
                    func.extra.items[payload + 0] = @backingInt(res);
                    func.extra.items[payload + 1] = new_range.start;
                    func.extra.items[payload + 2] = new_range.len;
                    stats.jumps_threaded += 1;
                    changed = true;
                }
                for (0..view.case_count) |ci| {
                    const c = view.caseAt(func, @intCast(ci));
                    if (try tryThreadEdge(gpa, func, specs, params_local, c.target, c.args, &sub_args)) |res| {
                        const new_range = try func.addInstList(gpa, sub_args.items);
                        const off = view.cases_base + @as(u32, @intCast(ci)) * 7;
                        func.extra.items[off + 4] = @backingInt(res);
                        func.extra.items[off + 5] = new_range.start;
                        func.extra.items[off + 6] = new_range.len;
                        stats.jumps_threaded += 1;
                        changed = true;
                    }
                }
            },
            else => {},
        }
    }

    return changed;
}

/// Removes completely unused block parameters (`total_uses == 0`) from non-entry
/// blocks and strips their corresponding arguments from every incoming edge in O(B + E).
fn removeUnusedBlockParams(gpa: Allocator, func: *Func, stats: *Stats) Allocator.Error!bool {
    const num_blocks = func.blocks.items.len;
    if (num_blocks <= 1) return false;

    const total_uses = try computeUseCounts(gpa, func);
    defer gpa.free(total_uses);

    const KeepSpan = struct { start: u32 = 0, len: u32 = 0 };
    const keep_spans = try gpa.alloc(KeepSpan, num_blocks);
    defer gpa.free(keep_spans);
    @memset(keep_spans, .{});

    var keep_buf: std.ArrayListUnmanaged(bool) = .empty;
    defer keep_buf.deinit(gpa);

    var any_removed = false;
    for (1..num_blocks) |bi| {
        const bb = BlockId.fromIndex(@intCast(bi));
        const blk = func.blockConst(bb);
        if (blk.insts.items.len == 0 or blk.params.items.len == 0) continue;

        var has_unused = false;
        for (blk.params.items) |pid| {
            if (total_uses[pid.index()] == 0) {
                has_unused = true;
                break;
            }
        }
        if (!has_unused) continue;

        const old_len = blk.params.items.len;
        const start: u32 = @intCast(keep_buf.items.len);
        try keep_buf.ensureUnusedCapacity(gpa, old_len);

        var new_idx: u32 = 0;
        for (blk.params.items) |pid| {
            if (total_uses[pid.index()] == 0) {
                keep_buf.appendAssumeCapacity(false);
                func.instPtr(pid).block = .none;
                stats.params_removed += 1;
            } else {
                keep_buf.appendAssumeCapacity(true);
                func.blockPtr(bb).params.items[new_idx] = pid;
                func.instPtr(pid).data.param_index = new_idx;
                new_idx += 1;
            }
        }
        func.blockPtr(bb).params.items.len = new_idx;
        keep_spans[bi] = .{ .start = start, .len = @intCast(old_len) };
        any_removed = true;
    }

    if (!any_removed) return false;

    const filterArgs = struct {
        fn f(g: Allocator, fn_ptr: *Func, range: ExtraRange, k_mask: []const bool, buf: *std.ArrayListUnmanaged(InstId)) Allocator.Error!ExtraRange {
            buf.clearRetainingCapacity();
            const args = fn_ptr.extraInsts(range);
            assert(args.len == k_mask.len);
            for (args, 0..) |a, ai| {
                if (k_mask[ai]) try buf.append(g, a);
            }
            return fn_ptr.addInstList(g, buf.items);
        }
    }.f;

    var tmp_args: std.ArrayListUnmanaged(InstId) = .empty;
    defer tmp_args.deinit(gpa);

    for (0..num_blocks) |pbi| {
        const pblk = func.blockConst(BlockId.fromIndex(@intCast(pbi)));
        if (pblk.insts.items.len == 0) continue;
        const tid = pblk.insts.items[pblk.insts.items.len - 1];
        const term = func.instConst(tid);
        switch (term.op) {
            .jmp => {
                const sp = keep_spans[term.data.jmp.target.index()];
                if (sp.len > 0) {
                    const nr = try filterArgs(gpa, func, term.data.jmp.args, keep_buf.items[sp.start .. sp.start + sp.len], &tmp_args);
                    func.instPtr(tid).data.jmp.args = nr;
                }
            },
            .br_if => {
                const payload = term.data.br_if.payload;
                const br = func.getBrIf(payload);
                const sp_t = keep_spans[br.then_bb.index()];
                if (sp_t.len > 0) {
                    const nr = try filterArgs(gpa, func, br.then_args, keep_buf.items[sp_t.start .. sp_t.start + sp_t.len], &tmp_args);
                    func.extra.items[payload + 1] = nr.start;
                    func.extra.items[payload + 2] = nr.len;
                }
                const br2 = func.getBrIf(payload);
                const sp_e = keep_spans[br2.else_bb.index()];
                if (sp_e.len > 0) {
                    const nr = try filterArgs(gpa, func, br2.else_args, keep_buf.items[sp_e.start .. sp_e.start + sp_e.len], &tmp_args);
                    func.extra.items[payload + 4] = nr.start;
                    func.extra.items[payload + 5] = nr.len;
                }
            },
            .br_table => {
                const payload = term.data.br_table.payload;
                const view0 = func.getBrTable(payload);
                const sp_d = keep_spans[view0.default_bb.index()];
                if (sp_d.len > 0) {
                    const nr = try filterArgs(gpa, func, view0.default_args, keep_buf.items[sp_d.start .. sp_d.start + sp_d.len], &tmp_args);
                    func.extra.items[payload + 1] = nr.start;
                    func.extra.items[payload + 2] = nr.len;
                }
                const case_count = view0.case_count;
                const cases_base = view0.cases_base;
                for (0..case_count) |ci| {
                    const c = func.getBrTable(payload).caseAt(func, @intCast(ci));
                    const sp_c = keep_spans[c.target.index()];
                    if (sp_c.len > 0) {
                        const nr = try filterArgs(gpa, func, c.args, keep_buf.items[sp_c.start .. sp_c.start + sp_c.len], &tmp_args);
                        const off = cases_base + @as(u32, @intCast(ci)) * 7;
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

/// Threads pure 1-instruction `br_if(param, then_bb(), else_bb())` dispatch blocks
/// that ALSO carry payload block parameters used only in `then_bb` / `else_bb`
/// when EVERY incoming edge passes a compile-time constant for `param`.
/// Runs in O(B + N) via CSR predecessor lists and O(1) per-inst use-block summaries.
fn threadDiamondConstantParamBlocks(gpa: Allocator, func: *Func, stats: *Stats) Allocator.Error!bool {
    const num_blocks = func.blocks.items.len;
    if (num_blocks <= 2) return false;

    // 0. Quick O(B) pre-scan for structural candidates so functions without diamond
    //    dispatch blocks allocate nothing.
    var candidates: std.ArrayListUnmanaged(BlockId) = .empty;
    defer candidates.deinit(gpa);
    for (1..num_blocks) |bi| {
        const bb = BlockId.fromIndex(@intCast(bi));
        const blk = func.blockConst(bb);
        if (blk.insts.items.len != 1 or blk.params.items.len < 2 or blk.params.items.len > 16) continue;
        const term = func.instConst(blk.insts.items[0]);
        if (term.op != .br_if) continue;
        const cond_inst = func.instConst(term.data.br_if.cond);
        if (cond_inst.op != .block_param or cond_inst.block != bb) continue;
        const br = func.getBrIf(term.data.br_if.payload);
        if (br.then_bb == br.else_bb or br.then_bb == bb or br.else_bb == bb) continue;
        if (br.then_bb.index() == 0 or br.else_bb.index() == 0) continue;
        if (br.then_args.len != 0 or br.else_args.len != 0) continue;
        if (func.blockConst(br.then_bb).params.items.len != 0 or func.blockConst(br.else_bb).params.items.len != 0) continue;
        try candidates.append(gpa, bb);
    }
    if (candidates.items.len == 0) return false;

    // 1. Build O(B + E) CSR predecessor table & br_table target mask.
    const pred_counts = try gpa.alloc(u32, num_blocks);
    defer gpa.free(pred_counts);
    @memset(pred_counts, 0);
    const has_br_table_pred = try gpa.alloc(bool, num_blocks);
    defer gpa.free(has_br_table_pred);
    @memset(has_br_table_pred, false);

    var total_edges: usize = 0;
    for (0..num_blocks) |pbi| {
        const pblk = func.blockConst(BlockId.fromIndex(@intCast(pbi)));
        if (pblk.insts.items.len == 0) continue;
        const pt = func.instConst(pblk.insts.items[pblk.insts.items.len - 1]);
        switch (pt.op) {
            .jmp => {
                pred_counts[pt.data.jmp.target.index()] += 1;
                total_edges += 1;
            },
            .br_if => {
                const pbr = func.getBrIf(pt.data.br_if.payload);
                pred_counts[pbr.then_bb.index()] += 1;
                pred_counts[pbr.else_bb.index()] += 1;
                total_edges += 2;
            },
            .br_table => {
                const view = func.getBrTable(pt.data.br_table.payload);
                has_br_table_pred[view.default_bb.index()] = true;
                for (0..view.case_count) |ci| {
                    const c = view.caseAt(func, @intCast(ci));
                    has_br_table_pred[c.target.index()] = true;
                }
            },
            else => {},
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
    const pred_data = try gpa.alloc(BlockId, total_edges);
    defer gpa.free(pred_data);
    {
        const cursors = try gpa.dupe(u32, pred_starts[0..num_blocks]);
        defer gpa.free(cursors);
        for (0..num_blocks) |pbi| {
            const pbb = BlockId.fromIndex(@intCast(pbi));
            const pblk = func.blockConst(pbb);
            if (pblk.insts.items.len == 0) continue;
            const pt = func.instConst(pblk.insts.items[pblk.insts.items.len - 1]);
            switch (pt.op) {
                .jmp => {
                    const ti = pt.data.jmp.target.index();
                    pred_data[cursors[ti]] = pbb;
                    cursors[ti] += 1;
                },
                .br_if => {
                    const pbr = func.getBrIf(pt.data.br_if.payload);
                    const ti = pbr.then_bb.index();
                    pred_data[cursors[ti]] = pbb;
                    cursors[ti] += 1;
                    const ei = pbr.else_bb.index();
                    pred_data[cursors[ei]] = pbb;
                    cursors[ei] += 1;
                },
                else => {},
            }
        }
    }

    // 2. Build O(N) per-inst use count + up to 2 distinct use blocks summary.
    const UseSummary = struct {
        count: u32 = 0,
        bb1: BlockId = .none,
        bb2: BlockId = .none,
        too_many: bool = false,
    };
    const uses = try gpa.alloc(UseSummary, func.insts.items.len);
    defer gpa.free(uses);
    @memset(uses, .{});
    {
        const Rec = struct {
            u: []UseSummary,
            cur_bb: BlockId = .none,
            fn visit(r: *@This(), ref: InstId) error{}!void {
                const s = &r.u[ref.index()];
                s.count +|= 1;
                if (s.bb1 == .none or s.bb1 == r.cur_bb) {
                    s.bb1 = r.cur_bb;
                } else if (s.bb2 == .none or s.bb2 == r.cur_bb) {
                    s.bb2 = r.cur_bb;
                } else {
                    s.too_many = true;
                }
            }
        };
        var rec: Rec = .{ .u = uses };
        for (0..num_blocks) |ubi| {
            const ubb = BlockId.fromIndex(@intCast(ubi));
            rec.cur_bb = ubb;
            for (func.blockConst(ubb).insts.items) |iid| {
                func.forEachOperand(func.instConst(iid), &rec, error{}, Rec.visit) catch unreachable;
            }
        }
    }

    var changed = false;
    var tmp_args: std.ArrayListUnmanaged(InstId) = .empty;
    defer tmp_args.deinit(gpa);

    for (candidates.items) |bb| {
        const blk = func.blockConst(bb);
        const term = func.instConst(blk.insts.items[0]);
        const cond_inst = func.instConst(term.data.br_if.cond);
        const cond_idx: usize = cond_inst.data.param_index;
        if (uses[blk.params.items[cond_idx].index()].count != 1) continue;

        const br = func.getBrIf(term.data.br_if.payload);
        const then_bb = br.then_bb;
        const else_bb = br.else_bb;
        if (has_br_table_pred[bb.index()] or has_br_table_pred[then_bb.index()] or has_br_table_pred[else_bb.index()]) continue;

        const bb_preds = pred_data[pred_starts[bb.index()]..pred_starts[bb.index() + 1]];
        if (bb_preds.len == 0) continue;

        // Check every incoming edge to `bb` passes an `.iconst` for `cond_idx` and isn't from `then_bb`/`else_bb`.
        var ok = true;
        for (bb_preds, 0..) |pbb, idx| {
            if (pbb == then_bb or pbb == else_bb) {
                ok = false;
                break;
            }
            var dup = false;
            for (bb_preds[0..idx]) |prev| {
                if (prev == pbb) {
                    dup = true;
                    break;
                }
            }
            if (dup) continue;
            const pblk = func.blockConst(pbb);
            const pt = func.instConst(pblk.insts.items[pblk.insts.items.len - 1]);
            switch (pt.op) {
                .jmp => {
                    const args = func.extraInsts(pt.data.jmp.args);
                    if (args.len != blk.params.items.len or func.instConst(args[cond_idx]).op != .iconst) {
                        ok = false;
                        break;
                    }
                },
                .br_if => {
                    const pbr = func.getBrIf(pt.data.br_if.payload);
                    if (pbr.then_bb == bb) {
                        const args = func.extraInsts(pbr.then_args);
                        if (args.len != blk.params.items.len or func.instConst(args[cond_idx]).op != .iconst) {
                            ok = false;
                            break;
                        }
                    }
                    if (pbr.else_bb == bb) {
                        const args = func.extraInsts(pbr.else_args);
                        if (args.len != blk.params.items.len or func.instConst(args[cond_idx]).op != .iconst) {
                            ok = false;
                            break;
                        }
                    }
                },
                else => unreachable,
            }
        }
        if (!ok) continue;

        // Check predecessor topology of `then_bb` and `else_bb` in O(deg)!
        var then_only_bb = true;
        var then_only_bb_or_else = true;
        var else_jumps_to_then = false;
        for (pred_data[pred_starts[then_bb.index()]..pred_starts[then_bb.index() + 1]]) |pbb| {
            if (pbb != bb) then_only_bb = false;
            if (pbb != bb and pbb != else_bb) then_only_bb_or_else = false;
            if (pbb == else_bb) else_jumps_to_then = true;
        }
        var else_only_bb = true;
        var else_only_bb_or_then = true;
        var then_jumps_to_else = false;
        for (pred_data[pred_starts[else_bb.index()]..pred_starts[else_bb.index() + 1]]) |pbb| {
            if (pbb != bb) else_only_bb = false;
            if (pbb != bb and pbb != then_bb) else_only_bb_or_then = false;
            if (pbb == then_bb) then_jumps_to_else = true;
        }
        if (else_jumps_to_then and then_jumps_to_else) continue;

        // Check every non-cond param of `bb` is ONLY used in `{then_bb, else_bb}` in O(1) per param!
        const pcount = blk.params.items.len;
        var used_in_then: [16]bool = @splat(false);
        var used_in_else: [16]bool = @splat(false);
        for (0..pcount) |pi| {
            if (pi == cond_idx) continue;
            const us = uses[blk.params.items[pi].index()];
            if (us.too_many) {
                ok = false;
                break;
            }
            const ubs = [2]BlockId{ us.bb1, us.bb2 };
            for (ubs) |ubb| {
                if (ubb == .none) continue;
                if (ubb == then_bb) {
                    used_in_then[pi] = true;
                } else if (ubb == else_bb) {
                    used_in_else[pi] = true;
                } else {
                    ok = false;
                    break;
                }
            }
            if (!ok) break;
        }
        if (!ok) continue;

        const then_diamond = then_only_bb_or_else and else_only_bb;
        const else_diamond = else_only_bb_or_then and then_only_bb;
        var any_then_need = false;
        var any_else_need = false;
        for (0..pcount) |pi| {
            if (pi == cond_idx) continue;
            if (used_in_then[pi]) {
                if (!(then_only_bb or then_diamond)) {
                    ok = false;
                    break;
                }
                any_then_need = true;
            }
            if (used_in_else[pi]) {
                if (!(else_only_bb or else_diamond)) {
                    ok = false;
                    break;
                }
                any_else_need = true;
            }
        }
        if (!ok) continue;

        var need_then: [16]bool = @splat(false);
        var need_else: [16]bool = @splat(false);
        for (0..pcount) |pi| {
            if (pi == cond_idx) continue;
            need_then[pi] = used_in_then[pi] or (used_in_else[pi] and then_jumps_to_else);
            need_else[pi] = used_in_else[pi] or (used_in_then[pi] and else_jumps_to_then);
        }

        var orig_params: [16]InstId = @splat(.none);
        for (0..pcount) |pi| orig_params[pi] = func.blockConst(bb).params.items[pi];

        var p_then: [16]InstId = @splat(.none);
        var p_else: [16]InstId = @splat(.none);
        for (0..pcount) |pi| {
            const pty = func.instConst(orig_params[pi]).ty;
            if (need_then[pi]) p_then[pi] = try func.addBlockParam(gpa, then_bb, pty);
            if (need_else[pi]) p_else[pi] = try func.addBlockParam(gpa, else_bb, pty);
        }

        const rep_len = func.insts.items.len;
        const rep = try gpa.alloc(InstId, rep_len);
        defer gpa.free(rep);

        if (any_then_need) {
            @memset(rep, .none);
            for (0..pcount) |pi| {
                if (need_then[pi]) rep[orig_params[pi].index()] = p_then[pi];
            }
            for (func.blockConst(then_bb).insts.items) |iid| rewriteOperands(func, iid, rep);
        }
        if (any_else_need) {
            @memset(rep, .none);
            for (0..pcount) |pi| {
                if (need_else[pi]) rep[orig_params[pi].index()] = p_else[pi];
            }
            for (func.blockConst(else_bb).insts.items) |iid| rewriteOperands(func, iid, rep);
        }

        const appendBridgeArgs = struct {
            fn f(
                g: Allocator,
                fn_ptr: *Func,
                src_bb: BlockId,
                dst_bb: BlockId,
                need_dst: *const [16]bool,
                src_params: *const [16]InstId,
                pc: usize,
                buf: *std.ArrayListUnmanaged(InstId),
            ) Allocator.Error!void {
                buf.clearRetainingCapacity();
                for (0..pc) |pi| {
                    if (need_dst[pi]) try buf.append(g, src_params[pi]);
                }
                if (buf.items.len == 0) return;
                const tid = fn_ptr.blockConst(src_bb).terminator().?;
                const t = fn_ptr.instConst(tid);
                switch (t.op) {
                    .jmp => {
                        if (t.data.jmp.target == dst_bb) {
                            const nr = try fn_ptr.addInstList(g, buf.items);
                            fn_ptr.instPtr(tid).data.jmp.args = nr;
                        }
                    },
                    .br_if => {
                        const pl = t.data.br_if.payload;
                        const sbr = fn_ptr.getBrIf(pl);
                        if (sbr.then_bb == dst_bb) {
                            const nr = try fn_ptr.addInstList(g, buf.items);
                            fn_ptr.extra.items[pl + 1] = nr.start;
                            fn_ptr.extra.items[pl + 2] = nr.len;
                        }
                        if (sbr.else_bb == dst_bb) {
                            const nr = try fn_ptr.addInstList(g, buf.items);
                            fn_ptr.extra.items[pl + 4] = nr.start;
                            fn_ptr.extra.items[pl + 5] = nr.len;
                        }
                    },
                    else => unreachable,
                }
            }
        }.f;

        if (else_jumps_to_then) {
            try appendBridgeArgs(gpa, func, else_bb, then_bb, &need_then, &p_else, pcount, &tmp_args);
        }
        if (then_jumps_to_else) {
            try appendBridgeArgs(gpa, func, then_bb, else_bb, &need_else, &p_then, pcount, &tmp_args);
        }

        // Redirect every incoming edge to `bb` directly to `then_bb` or `else_bb`.
        for (bb_preds, 0..) |pbb, idx| {
            var dup = false;
            for (bb_preds[0..idx]) |prev| {
                if (prev == pbb) {
                    dup = true;
                    break;
                }
            }
            if (dup) continue;
            const pblk = func.blockConst(pbb);
            const tid = pblk.insts.items[pblk.insts.items.len - 1];
            const pt = func.instConst(tid);
            switch (pt.op) {
                .jmp => {
                    if (pt.data.jmp.target == bb) {
                        const args = func.extraInsts(pt.data.jmp.args);
                        const is_true = func.instConst(args[cond_idx]).data.imm64 != 0;
                        const dst = if (is_true) then_bb else else_bb;
                        const need = if (is_true) &need_then else &need_else;
                        tmp_args.clearRetainingCapacity();
                        for (0..pcount) |pi| {
                            if (need[pi]) try tmp_args.append(gpa, args[pi]);
                        }
                        const nr = try func.addInstList(gpa, tmp_args.items);
                        func.instPtr(tid).data.jmp = .{ .target = dst, .args = nr };
                        stats.jumps_threaded += 1;
                        changed = true;
                    }
                },
                .br_if => {
                    const pl = pt.data.br_if.payload;
                    const pbr0 = func.getBrIf(pl);
                    if (pbr0.then_bb == bb) {
                        const args = func.extraInsts(pbr0.then_args);
                        const is_true = func.instConst(args[cond_idx]).data.imm64 != 0;
                        const dst = if (is_true) then_bb else else_bb;
                        const need = if (is_true) &need_then else &need_else;
                        tmp_args.clearRetainingCapacity();
                        for (0..pcount) |pi| {
                            if (need[pi]) try tmp_args.append(gpa, args[pi]);
                        }
                        const nr = try func.addInstList(gpa, tmp_args.items);
                        func.extra.items[pl + 0] = @backingInt(dst);
                        func.extra.items[pl + 1] = nr.start;
                        func.extra.items[pl + 2] = nr.len;
                        stats.jumps_threaded += 1;
                        changed = true;
                    }
                    const pbr1 = func.getBrIf(pl);
                    if (pbr1.else_bb == bb) {
                        const args = func.extraInsts(pbr1.else_args);
                        const is_true = func.instConst(args[cond_idx]).data.imm64 != 0;
                        const dst = if (is_true) then_bb else else_bb;
                        const need = if (is_true) &need_then else &need_else;
                        tmp_args.clearRetainingCapacity();
                        for (0..pcount) |pi| {
                            if (need[pi]) try tmp_args.append(gpa, args[pi]);
                        }
                        const nr = try func.addInstList(gpa, tmp_args.items);
                        func.extra.items[pl + 3] = @backingInt(dst);
                        func.extra.items[pl + 4] = nr.start;
                        func.extra.items[pl + 5] = nr.len;
                        stats.jumps_threaded += 1;
                        changed = true;
                    }
                },
                else => {},
            }
        }

        // Immediately clear now-unreachable `bb` so downstream passes (e.g. `forwardEmptyJumpBlocks`)
        // never see `bb`'s stale 0-arg `br_if` targeting `then_bb`/`else_bb` after we added params!
        for (func.blockConst(bb).params.items) |pid| func.instPtr(pid).block = .none;
        for (func.blockConst(bb).insts.items) |iid| func.instPtr(iid).block = .none;
        func.blockPtr(bb).params.clearRetainingCapacity();
        func.blockPtr(bb).insts.clearRetainingCapacity();
        break;
    }

    return changed;
}

fn isSafeZeroSuccSinkForTarget(func: *const Func, target: BlockId, sink: BlockId) bool {
    if (sink == target) return false;
    const sblk = func.blockConst(sink);
    const tid = sblk.terminator() orelse return false;
    switch (func.instConst(tid).op) {
        .trap, .unreach, .ret => {},
        else => return false,
    }
    const SinkCheck = struct {
        func: *const Func,
        target: BlockId,
        uses_target_def: bool = false,
        fn visit(self: *@This(), used: InstId) error{}!void {
            if (used != .none and self.func.instConst(used).block == self.target) {
                self.uses_target_def = true;
            }
        }
    };
    var chk: SinkCheck = .{ .func = func, .target = target };
    for (sblk.insts.items) |iid| {
        func.forEachOperand(func.instConst(iid), &chk, error{}, SinkCheck.visit) catch unreachable;
        if (chk.uses_target_def) return false;
    }
    return true;
}

fn tryThreadEdge(
    gpa: Allocator,
    func: *const Func,
    specs: []const ThreadSpec,
    params_local: []const bool,
    target: BlockId,
    in_args: ExtraRange,
    out_args: *std.ArrayListUnmanaged(InstId),
) Allocator.Error!?BlockId {
    const spec = specs[target.index()];
    if (spec == .none) return null;
    const args = func.extraInsts(in_args);
    const tblk = func.blockConst(target);
    const local_ok = params_local[target.index()];

    const term_id = tblk.terminator() orelse return null;
    const term_inst = func.instConst(term_id);
    var next_bb: BlockId = .none;
    var next_args: ExtraRange = .empty;
    switch (spec) {
        .none => return null,
        .br_if_param => |s| {
            const arg_inst = func.instConst(args[s.param_idx]);
            if (arg_inst.op != .iconst) return null;
            const br = func.getBrIf(term_inst.data.br_if.payload);
            next_bb = if (arg_inst.data.imm64 != 0) br.then_bb else br.else_bb;
            next_args = if (arg_inst.data.imm64 != 0) br.then_args else br.else_args;
        },
        .br_if_icmp_param => |s| {
            const arg_inst = func.instConst(args[s.param_idx]);
            if (arg_inst.op != .iconst) return null;
            const taken = evalICmpConst(s.cond, arg_inst.data.imm64, s.rhs_const, s.cmp_ty, func.target) orelse return null;
            const br = func.getBrIf(term_inst.data.br_if.payload);
            next_bb = if (taken) br.then_bb else br.else_bb;
            next_args = if (taken) br.then_args else br.else_args;
        },
        .br_table_param => |s| {
            const arg_inst = func.instConst(args[s.param_idx]);
            if (arg_inst.op != .iconst) return null;
            const v = arg_inst.data.imm64 & s.val_mask;
            const view = func.getBrTable(term_inst.data.br_table.payload);
            next_bb = view.default_bb;
            next_args = view.default_args;
            for (0..view.case_count) |ci| {
                const c = view.caseAt(func, @intCast(ci));
                if (v >= c.lo and v <= c.hi) {
                    next_bb = c.target;
                    next_args = c.args;
                    break;
                }
            }
        },
    }
    if (next_bb == target) return null;
    if (!local_ok) {
        if (next_args.len != 0 or !isSafeZeroSuccSinkForTarget(func, target, next_bb)) return null;
    }
    try substituteEdgeArgs(gpa, func, target, in_args, next_args, out_args);
    return next_bb;
}

/// Forwards edges targeting trivial empty jump blocks (`B: [dead pure insts]; jmp T(args)`)
/// straight to `T`, substituting any `B.params` safely (only when `B.params` never escape `B`).
///
/// Allowing dead pure non-terminator instructions lets chains like `StartTransactionCommand`
/// (`cmp $k, x; je T` collapsing to `icmp; jmp T` before DCE runs) forward and collapse in a
/// single `simplify_cfg` fixpoint instead of stalling on stale `icmp`/`iconst` instructions.
fn forwardEmptyJumpBlocks(gpa: Allocator, func: *Func, stats: *Stats) Allocator.Error!bool {
    const num_blocks = func.blocks.items.len;
    const total_uses = try computeUseCounts(gpa, func);
    defer gpa.free(total_uses);

    const is_empty_jmp = try gpa.alloc(bool, num_blocks);
    defer gpa.free(is_empty_jmp);
    @memset(is_empty_jmp, false);

    var any_empty = false;
    for (1..num_blocks) |bi| {
        const bb = BlockId.fromIndex(@intCast(bi));
        const blk = func.blockConst(bb);
        if (blk.insts.items.len == 0) continue;
        const term = func.instConst(blk.insts.items[blk.insts.items.len - 1]);
        if (term.op != .jmp) continue;
        if (term.data.jmp.target == bb) continue; // self-loop!
        var only_dead_pure = true;
        const n_non_term = blk.insts.items.len - 1;
        // Walk backwards so dead local chains (e.g. `k = iconst; eq = icmp(x, k); jmp T`
        // left behind after collapsing `br_if`) are recognized as wholly dead even before
        // DCE runs. Any instruction used by `jmp.args` or outside `bb` stops forwarding.
        if (n_non_term > 0) {
            const jmp_args = func.extraInsts(term.data.jmp.args);
            for (blk.insts.items[0..n_non_term]) |iid| {
                if (!func.instConst(iid).op.isPure()) {
                    only_dead_pure = false;
                    break;
                }
                for (jmp_args) |arg| {
                    if (arg == iid) {
                        only_dead_pure = false;
                        break;
                    }
                }
                if (!only_dead_pure) break;
            }
            if (only_dead_pure) {
                var dead_set = try gpa.alloc(bool, n_non_term);
                defer gpa.free(dead_set);
                @memset(dead_set, false);
                var ri = n_non_term;
                while (ri > 0) {
                    ri -= 1;
                    const iid = blk.insts.items[ri];
                    const DeadUseCounter = struct {
                        target: InstId,
                        count: u32 = 0,
                        fn visit(s: *@This(), ref: InstId) error{}!void {
                            if (ref == s.target) s.count +|= 1;
                        }
                    };
                    var cnt: DeadUseCounter = .{ .target = iid };
                    for (ri + 1..n_non_term) |later| {
                        if (!dead_set[later]) continue;
                        func.forEachOperand(func.instConst(blk.insts.items[later]), &cnt, error{}, DeadUseCounter.visit) catch unreachable;
                    }
                    if (total_uses[iid.index()] != cnt.count) {
                        only_dead_pure = false;
                        break;
                    }
                    dead_set[ri] = true;
                }
            }
        }
        if (!only_dead_pure) continue;
        if (!blockParamsStayLocal(func, bb, total_uses)) continue;
        is_empty_jmp[bi] = true;
        any_empty = true;
    }

    if (!any_empty) return false;

    var changed = false;
    var sub_args: std.ArrayListUnmanaged(InstId) = .empty;
    defer sub_args.deinit(gpa);

    for (0..num_blocks) |bi| {
        const cur_bb = BlockId.fromIndex(@intCast(bi));
        const blk = func.blockConst(cur_bb);
        if (blk.insts.items.len == 0) continue;
        const term_id = blk.insts.items[blk.insts.items.len - 1];
        const term = func.instConst(term_id);

        switch (term.op) {
            .jmp => {
                const tgt = term.data.jmp.target;
                if (tgt != cur_bb and is_empty_jmp[tgt.index()]) {
                    const t_blk = func.blockConst(tgt);
                    const t_jmp = func.instConst(t_blk.insts.items[t_blk.insts.items.len - 1]).data.jmp;
                    try substituteEdgeArgs(gpa, func, tgt, term.data.jmp.args, t_jmp.args, &sub_args);
                    const new_range = try func.addInstList(gpa, sub_args.items);
                    func.instPtr(term_id).data.jmp = .{ .target = t_jmp.target, .args = new_range };
                    stats.empty_forwarded += 1;
                    changed = true;
                }
            },
            .br_if => {
                const payload = term.data.br_if.payload;
                const br = func.getBrIf(payload);
                if (br.then_bb != cur_bb and is_empty_jmp[br.then_bb.index()]) {
                    const t_blk = func.blockConst(br.then_bb);
                    const t_jmp = func.instConst(t_blk.insts.items[t_blk.insts.items.len - 1]).data.jmp;
                    try substituteEdgeArgs(gpa, func, br.then_bb, br.then_args, t_jmp.args, &sub_args);
                    const new_range = try func.addInstList(gpa, sub_args.items);
                    func.extra.items[payload + 0] = @backingInt(t_jmp.target);
                    func.extra.items[payload + 1] = new_range.start;
                    func.extra.items[payload + 2] = new_range.len;
                    stats.empty_forwarded += 1;
                    changed = true;
                }
                if (br.else_bb != cur_bb and is_empty_jmp[br.else_bb.index()]) {
                    const t_blk = func.blockConst(br.else_bb);
                    const t_jmp = func.instConst(t_blk.insts.items[t_blk.insts.items.len - 1]).data.jmp;
                    try substituteEdgeArgs(gpa, func, br.else_bb, br.else_args, t_jmp.args, &sub_args);
                    const new_range = try func.addInstList(gpa, sub_args.items);
                    func.extra.items[payload + 3] = @backingInt(t_jmp.target);
                    func.extra.items[payload + 4] = new_range.start;
                    func.extra.items[payload + 5] = new_range.len;
                    stats.empty_forwarded += 1;
                    changed = true;
                }
            },
            .br_table => {
                const payload = term.data.br_table.payload;
                const view = func.getBrTable(payload);
                if (view.default_bb != cur_bb and is_empty_jmp[view.default_bb.index()]) {
                    const t_blk = func.blockConst(view.default_bb);
                    const t_jmp = func.instConst(t_blk.insts.items[t_blk.insts.items.len - 1]).data.jmp;
                    try substituteEdgeArgs(gpa, func, view.default_bb, view.default_args, t_jmp.args, &sub_args);
                    const new_range = try func.addInstList(gpa, sub_args.items);
                    func.extra.items[payload + 0] = @backingInt(t_jmp.target);
                    func.extra.items[payload + 1] = new_range.start;
                    func.extra.items[payload + 2] = new_range.len;
                    stats.empty_forwarded += 1;
                    changed = true;
                }
                for (0..view.case_count) |ci| {
                    const c = view.caseAt(func, @intCast(ci));
                    if (c.target != cur_bb and is_empty_jmp[c.target.index()]) {
                        const t_blk = func.blockConst(c.target);
                        const t_jmp = func.instConst(t_blk.insts.items[t_blk.insts.items.len - 1]).data.jmp;
                        try substituteEdgeArgs(gpa, func, c.target, c.args, t_jmp.args, &sub_args);
                        const new_range = try func.addInstList(gpa, sub_args.items);
                        const off = view.cases_base + @as(u32, @intCast(ci)) * 7;
                        func.extra.items[off + 4] = @backingInt(t_jmp.target);
                        func.extra.items[off + 5] = new_range.start;
                        func.extra.items[off + 6] = new_range.len;
                        stats.empty_forwarded += 1;
                        changed = true;
                    }
                }
            },
            else => {},
        }
    }

    return changed;
}

/// Eliminates block parameters on any reachable non-entry block `B` that has
/// strictly ONE incoming CFG edge across the entire function (e.g. `br_if`
/// checked-arithmetic `ok(res)` target, or a single `br_table` arm).
/// Must run after `compactUnreachableBlocks` so every block is reachable from `bb0`,
/// guaranteeing that the sole predecessor `P != B` strictly dominates `B`.
fn eliminateSinglePredBlockParams(gpa: Allocator, func: *Func, stats: *Stats) Allocator.Error!bool {
    const num_blocks = func.blocks.items.len;
    if (num_blocks <= 1) return false;

    const in_edges = try gpa.alloc(u32, num_blocks);
    defer gpa.free(in_edges);
    @memset(in_edges, 0);
    in_edges[0] = 1; // implicit entry edge

    const sole_pred = try gpa.alloc(BlockId, num_blocks);
    defer gpa.free(sole_pred);
    @memset(sole_pred, .none);

    const sole_args = try gpa.alloc(ExtraRange, num_blocks);
    defer gpa.free(sole_args);
    @memset(sole_args, ExtraRange.empty);

    for (func.blocks.items, 0..) |*blk, bi| {
        if (blk.insts.items.len == 0) continue;
        const src_bb = BlockId.fromIndex(@intCast(bi));
        const term = func.instConst(blk.insts.items[blk.insts.items.len - 1]);
        const EdgeRec = struct {
            src: BlockId,
            counts: []u32,
            preds: []BlockId,
            args: []ExtraRange,
            fn visit(c: *@This(), target: BlockId, edge_args: ExtraRange) error{}!void {
                const ti = target.index();
                c.counts[ti] +|= 1;
                if (c.counts[ti] == 1) {
                    c.preds[ti] = c.src;
                    c.args[ti] = edge_args;
                }
            }
        };
        var er: EdgeRec = .{ .src = src_bb, .counts = in_edges, .preds = sole_pred, .args = sole_args };
        func.forEachSuccEdge(term, &er, error{}, EdgeRec.visit) catch unreachable;
    }

    var any_candidate = false;
    for (1..num_blocks) |bi| {
        const bb = BlockId.fromIndex(@intCast(bi));
        if (in_edges[bi] == 1 and sole_pred[bi] != .none and sole_pred[bi] != bb and func.blockConst(bb).params.items.len > 0) {
            any_candidate = true;
            break;
        }
    }
    if (!any_candidate) return false;

    const replace = try gpa.alloc(InstId, func.insts.items.len);
    defer gpa.free(replace);
    @memset(replace, .none);

    const cleared = try gpa.alloc(bool, num_blocks);
    defer gpa.free(cleared);
    @memset(cleared, false);

    for (1..num_blocks) |bi| {
        const bb = BlockId.fromIndex(@intCast(bi));
        const blk = func.blockPtr(bb);
        if (in_edges[bi] != 1 or sole_pred[bi] == .none or sole_pred[bi] == bb) continue;
        if (blk.params.items.len == 0) continue;

        const args = func.extraInsts(sole_args[bi]);
        assert(args.len == blk.params.items.len);
        for (blk.params.items, args) |pid, arg_id| {
            if (arg_id != pid) {
                replace[pid.index()] = arg_id;
            }
            func.instPtr(pid).block = .none;
            stats.params_removed += 1;
        }
        blk.params.clearRetainingCapacity();
        cleared[bi] = true;
    }

    // Clear outgoing edge argument ranges for every cleared target block.
    for (func.blocks.items) |*blk| {
        if (blk.insts.items.len == 0) continue;
        const term_id = blk.insts.items[blk.insts.items.len - 1];
        const term = func.instPtr(term_id);
        switch (term.op) {
            .jmp => {
                if (cleared[term.data.jmp.target.index()]) {
                    term.data.jmp.args = ExtraRange.empty;
                }
            },
            .br_if => {
                const payload = term.data.br_if.payload;
                const br = func.getBrIf(payload);
                if (cleared[br.then_bb.index()]) {
                    func.extra.items[payload + 1] = 0;
                    func.extra.items[payload + 2] = 0;
                }
                if (cleared[br.else_bb.index()]) {
                    func.extra.items[payload + 4] = 0;
                    func.extra.items[payload + 5] = 0;
                }
            },
            .br_table => {
                const payload = term.data.br_table.payload;
                const view = func.getBrTable(payload);
                if (cleared[view.default_bb.index()]) {
                    func.extra.items[payload + 1] = 0;
                    func.extra.items[payload + 2] = 0;
                }
                for (0..view.case_count) |ci| {
                    const c = view.caseAt(func, @intCast(ci));
                    if (cleared[c.target.index()]) {
                        const off = view.cases_base + @as(u32, @intCast(ci)) * 7;
                        func.extra.items[off + 5] = 0;
                        func.extra.items[off + 6] = 0;
                    }
                }
            },
            else => {},
        }
    }

    // Path-compress replacement chains (e.g. single-pred chain B1 -> B2) and rewrite all operands.
    for (replace, 0..) |r, idx| {
        if (r == .none) continue;
        var cur = r;
        var steps: usize = 0;
        while (cur.index() < replace.len and replace[cur.index()] != .none and steps < replace.len) : (steps += 1) {
            const next = replace[cur.index()];
            if (next == cur) break;
            cur = next;
        }
        replace[idx] = cur;
    }
    for (func.blocks.items) |*blk| {
        for (blk.insts.items) |iid| {
            rewriteOperands(func, iid, replace);
        }
    }

    return true;
}

/// Replaces any block parameter `p = B.params[i]` (on a multi-predecessor block `B != bb0`)
/// where every incoming edge passes either `p` itself or the exact same dominating value `v`
/// (with at least one non-self edge).
///
/// Why: Loop rotation (`licm.rotateLoops`) and CFG transformations often leave invariant
/// constants (e.g. `iconst 3` in `base64Encode`) threaded as a loop-header block parameter.
/// Replacing `p` with `v` removes the redundant parameter and restores immediate/displacement
/// folding (`add(di, 3)` -> `0x3(%base,%idx)`).
///
/// How: Runs after `compactUnreachableBlocks` so every block is reachable. Tracks per-param
/// uniform incoming value in one pass over all CFG edges, lazily computes `Cfg` only when a
/// candidate exists to verify `cfg.strictlyDominates(v.block, B)`, and rewrites all uses so
/// `removeUnusedBlockParams` deletes the parameter cleanly.
fn eliminateUniformBlockParams(gpa: Allocator, func: *Func, stats: *Stats) Allocator.Error!bool {
    const num_blocks = func.blocks.items.len;
    if (num_blocks <= 1) return false;

    const block_param_base = try gpa.alloc(u32, num_blocks);
    defer gpa.free(block_param_base);
    var total_params: u32 = 0;
    for (func.blocks.items, 0..) |*blk, bi| {
        block_param_base[bi] = total_params;
        if (bi > 0) total_params += @intCast(blk.params.items.len);
    }
    if (total_params == 0) return false;

    const NONE_VAL: InstId = .none;
    const param_val = try gpa.alloc(InstId, total_params);
    defer gpa.free(param_val);
    @memset(param_val, NONE_VAL);

    const param_mixed = try gpa.alloc(bool, total_params);
    defer gpa.free(param_mixed);
    @memset(param_mixed, false);

    for (func.blocks.items) |*blk| {
        if (blk.insts.items.len == 0) continue;
        const term = func.instConst(blk.insts.items[blk.insts.items.len - 1]);
        const EdgeScan = struct {
            f: *const Func,
            base: []const u32,
            vals: []InstId,
            mixed: []bool,

            fn visit(c: *@This(), target: BlockId, edge_args: ExtraRange) error{}!void {
                const ti = target.index();
                if (ti == 0) return;
                const tgt_params = c.f.blockConst(target).params.items;
                if (tgt_params.len == 0) return;
                const args = c.f.extraInsts(edge_args);
                assert(args.len == tgt_params.len);
                const off = c.base[ti];
                for (tgt_params, args, 0..) |pid, arg_id, pi| {
                    if (arg_id == pid) continue; // ignore self-loop edges
                    const slot = off + pi;
                    if (c.mixed[slot]) continue;
                    if (c.vals[slot] == .none) {
                        c.vals[slot] = arg_id;
                    } else if (c.vals[slot] != arg_id) {
                        c.mixed[slot] = true;
                    }
                }
            }
        };
        var es: EdgeScan = .{
            .f = func,
            .base = block_param_base,
            .vals = param_val,
            .mixed = param_mixed,
        };
        func.forEachSuccEdge(term, &es, error{}, EdgeScan.visit) catch unreachable;
    }

    var any_cand = false;
    for (0..total_params) |si| {
        if (!param_mixed[si] and param_val[si] != .none) {
            any_cand = true;
            break;
        }
    }
    if (!any_cand) return false;

    var cfg = try Cfg.compute(gpa, func);
    defer cfg.deinit(gpa);

    const replace = try gpa.alloc(InstId, func.insts.items.len);
    defer gpa.free(replace);
    @memset(replace, .none);

    var any_replaced = false;
    for (1..num_blocks) |bi| {
        const bb = BlockId.fromIndex(@intCast(bi));
        const params = func.blockConst(bb).params.items;
        if (params.len == 0) continue;
        const off = block_param_base[bi];
        for (params, 0..) |pid, pi| {
            const slot = off + pi;
            if (param_mixed[slot] or param_val[slot] == .none) continue;
            const v = param_val[slot];
            const v_blk = func.instConst(v).block;
            if (v_blk == .none or !cfg.strictlyDominates(v_blk, bb)) continue;
            replace[pid.index()] = v;
            any_replaced = true;
        }
    }
    if (!any_replaced) return false;

    // Path-compress replacement chains (e.g. nested uniform params) before rewriting.
    for (replace, 0..) |r, idx| {
        if (r == .none) continue;
        var cur = r;
        var steps: usize = 0;
        while (cur.index() < replace.len and replace[cur.index()] != .none and steps < replace.len) : (steps += 1) {
            const next = replace[cur.index()];
            if (next == cur) break;
            cur = next;
        }
        replace[idx] = cur;
    }
    for (func.blocks.items) |*blk| {
        for (blk.insts.items) |iid| {
            rewriteOperands(func, iid, replace);
        }
    }

    // Immediately prune the now-unused parameters so follow-up passes see clean block signatures.
    _ = try removeUnusedBlockParams(gpa, func, stats);
    return true;
}

/// Merges `A -> B` whenever `A` ends in unconditional `jmp B(args)` (`B != A`, `B != bb0`)
/// and `B` has exactly ONE incoming CFG edge across the entire function.
fn mergeLinearBlocks(gpa: Allocator, func: *Func, stats: *Stats) Allocator.Error!bool {
    const num_blocks = func.blocks.items.len;
    const in_edges = try gpa.alloc(u32, num_blocks);
    defer gpa.free(in_edges);
    @memset(in_edges, 0);
    in_edges[0] = 1; // implicit entry edge

    for (func.blocks.items) |*blk| {
        if (blk.insts.items.len == 0) continue;
        const term = func.instConst(blk.insts.items[blk.insts.items.len - 1]);
        const EdgeCounter = struct {
            counts: []u32,
            fn visit(c: *@This(), target: BlockId, _: ExtraRange) error{}!void {
                c.counts[target.index()] +|= 1;
            }
        };
        var ec: EdgeCounter = .{ .counts = in_edges };
        func.forEachSuccEdge(term, &ec, error{}, EdgeCounter.visit) catch unreachable;
    }

    const replace = try gpa.alloc(InstId, func.insts.items.len);
    defer gpa.free(replace);
    @memset(replace, .none);

    var changed = false;
    var any_param_replaced = false;

    for (0..num_blocks) |ai| {
        const a_bb = BlockId.fromIndex(@intCast(ai));
        while (true) {
            const a_blk = func.blockConst(a_bb);
            if (a_blk.insts.items.len == 0) break;
            const term_id = a_blk.insts.items[a_blk.insts.items.len - 1];
            const term = func.instConst(term_id);
            if (term.op != .jmp) break;
            const b_bb = term.data.jmp.target;
            if (b_bb == a_bb or b_bb.index() == 0) break;
            if (in_edges[b_bb.index()] != 1) break;
            const b_blk = func.blockConst(b_bb);
            if (b_blk.insts.items.len == 0) break;

            // Map B's params to A's jump arguments.
            const j_args = func.extraInsts(term.data.jmp.args);
            for (b_blk.params.items, j_args) |pid, arg_id| {
                // Chase `replace` in case `arg_id` was itself a merged param!
                var resolved = arg_id;
                var steps: usize = 0;
                while (resolved.index() < replace.len and replace[resolved.index()] != .none and steps < replace.len) : (steps += 1) {
                    const next = replace[resolved.index()];
                    if (next == resolved) break;
                    resolved = next;
                }
                if (resolved != pid) {
                    replace[pid.index()] = resolved;
                    any_param_replaced = true;
                }
                func.instPtr(pid).block = .none;
            }

            // Detach A's jmp terminator and splice B's instructions onto A.
            _ = func.blockPtr(a_bb).insts.pop();
            func.instPtr(term_id).block = .none;
            const b_insts = func.blockPtr(b_bb).insts.items;
            try func.blockPtr(a_bb).insts.appendSlice(gpa, b_insts);
            for (b_insts) |iid| {
                func.instPtr(iid).block = a_bb;
            }

            func.blockPtr(b_bb).params.clearRetainingCapacity();
            func.blockPtr(b_bb).insts.clearRetainingCapacity();
            // Leave a dummy `.unreach` in now-dead B so B remains structurally valid until compaction.
            _ = try func.appendInst(gpa, b_bb, .unreach, .void, .{ .none = {} });
            in_edges[b_bb.index()] = 0;

            stats.blocks_merged += 1;
            changed = true;
        }
    }

    if (any_param_replaced) {
        // Compress chains in `replace` and rewrite all operands.
        for (replace, 0..) |r, idx| {
            if (r == .none) continue;
            var cur = r;
            var steps: usize = 0;
            while (cur.index() < replace.len and replace[cur.index()] != .none and steps < replace.len) : (steps += 1) {
                const next = replace[cur.index()];
                if (next == cur) break;
                cur = next;
            }
            replace[idx] = cur;
        }
        for (func.blocks.items) |*blk| {
            for (blk.insts.items) |iid| {
                rewriteOperands(func, iid, replace);
            }
        }
    }

    return changed;
}

/// Removes all blocks unreachable from `bb0` and densely renumbers surviving `BlockId`s.
pub fn compactUnreachableBlocks(gpa: Allocator, func: *Func, stats: *Stats) Allocator.Error!bool {
    const num_blocks = func.blocks.items.len;
    if (num_blocks <= 1) return false;

    const reachable = try gpa.alloc(bool, num_blocks);
    defer gpa.free(reachable);
    @memset(reachable, false);

    var stack: std.ArrayListUnmanaged(BlockId) = .empty;
    defer stack.deinit(gpa);
    reachable[0] = true;
    try stack.append(gpa, BlockId.fromIndex(0));

    while (stack.items.len > 0) {
        const bb = stack.pop().?;
        const blk = func.blockConst(bb);
        if (blk.insts.items.len == 0) continue;
        const term = func.instConst(blk.insts.items[blk.insts.items.len - 1]);
        const Pusher = struct {
            gpa: Allocator,
            reach: []bool,
            stk: *std.ArrayListUnmanaged(BlockId),
            fn visit(p: *@This(), target: BlockId, _: ExtraRange) Allocator.Error!void {
                if (!p.reach[target.index()]) {
                    p.reach[target.index()] = true;
                    try p.stk.append(p.gpa, target);
                }
            }
        };
        var p: Pusher = .{ .gpa = gpa, .reach = reachable, .stk = &stack };
        try func.forEachSuccEdge(term, &p, Allocator.Error, Pusher.visit);
    }

    const remap = try gpa.alloc(BlockId, num_blocks);
    defer gpa.free(remap);
    @memset(remap, .none);

    var new_count: u32 = 0;
    for (0..num_blocks) |bi| {
        if (reachable[bi]) {
            remap[bi] = BlockId.fromIndex(new_count);
            new_count += 1;
        }
    }
    if (new_count == num_blocks) return false;

    stats.blocks_removed += @intCast(num_blocks - new_count);

    // Compact blocks array in-place, freeing dead blocks' lists and detaching their insts.
    for (0..num_blocks) |bi| {
        if (!reachable[bi]) {
            const dead = &func.blocks.items[bi];
            for (dead.params.items) |pid| func.instPtr(pid).block = .none;
            for (dead.insts.items) |iid| func.instPtr(iid).block = .none;
            dead.deinit(gpa);
        } else {
            const dst_i = remap[bi].index();
            if (dst_i != bi) {
                func.blocks.items[dst_i] = func.blocks.items[bi];
            }
        }
    }
    func.blocks.items.len = new_count;

    // Update `inst.block` and terminator block targets for all surviving blocks.
    for (func.blocks.items, 0..) |*blk, bi| {
        const new_bb = BlockId.fromIndex(@intCast(bi));
        for (blk.params.items) |pid| func.instPtr(pid).block = new_bb;
        for (blk.insts.items) |iid| func.instPtr(iid).block = new_bb;
        if (blk.insts.items.len == 0) continue;
        const term_id = blk.insts.items[blk.insts.items.len - 1];
        const term = func.instPtr(term_id);
        switch (term.op) {
            .jmp => {
                term.data.jmp.target = remap[term.data.jmp.target.index()];
            },
            .br_if => {
                const payload = term.data.br_if.payload;
                const old_t: BlockId = @fromBackingInt(func.extra.items[payload + 0]);
                const old_e: BlockId = @fromBackingInt(func.extra.items[payload + 3]);
                func.extra.items[payload + 0] = @backingInt(remap[old_t.index()]);
                func.extra.items[payload + 3] = @backingInt(remap[old_e.index()]);
            },
            .br_table => {
                const payload = term.data.br_table.payload;
                const view = func.getBrTable(payload);
                func.extra.items[payload + 0] = @backingInt(remap[view.default_bb.index()]);
                for (0..view.case_count) |ci| {
                    const off = view.cases_base + @as(u32, @intCast(ci)) * 7;
                    const old_c: BlockId = @fromBackingInt(func.extra.items[off + 4]);
                    func.extra.items[off + 4] = @backingInt(remap[old_c.index()]);
                }
            },
            else => {},
        }
    }

    return true;
}

fn replaceId(map: []const InstId, id: InstId) InstId {
    if (id == .none or id.index() >= map.len) return id;
    const rep = map[id.index()];
    return if (rep != .none) rep else id;
}

pub fn rewriteOperands(func: *Func, iid: InstId, map: []const InstId) void {
    const inst = func.instPtr(iid);
    func.remapOperands(inst, map, replaceId);
}
