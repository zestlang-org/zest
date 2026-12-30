//! Target-independent dominator-guided equality propagation, dominated branch
//! condition folding, and disjoint guard subsumption for ZestSSA.
//!
//! Extracted from `simplify_cfg.zig` (which runs these passes inside its fixpoint
//! driver `simplify_cfg.run`). Operates purely on `ir.Func` and `cfg.Cfg` dominator
//! trees with sound single-predecessor edge verification.

const std = @import("std");
const Allocator = std.mem.Allocator;

const ir = @import("ir.zig");
const cfg_mod = @import("cfg.zig");
const eval = @import("eval.zig");
const simplify_cfg = @import("simplify_cfg.zig");
const cfg_range_bitmask = @import("cfg_range_bitmask.zig");

const Func = ir.Func;
const InstId = ir.InstId;
const BlockId = ir.BlockId;
const ICmpCond = ir.ICmpCond;
const ExtraRange = ir.ExtraRange;
const Cfg = cfg_mod.Cfg;
const Stats = simplify_cfg.Stats;
const evalICmpConst = simplify_cfg.evalICmpConst;
const rewriteOperands = simplify_cfg.rewriteOperands;
const computeUseCounts = simplify_cfg.computeUseCounts;
const extraArgsEqual = simplify_cfg.extraArgsEqual;
const scalarIntMask = cfg_range_bitmask.scalarIntMask;
const blockInstsArePureAndLocal = cfg_range_bitmask.blockInstsArePureAndLocal;

/// Propagates constant equality facts `x == K` along single-predecessor `br_if` edges into
/// `eq_bb` and every block strictly dominated by `eq_bb` (e.g. `consumeCrlf` switching on `x`
/// right after proving `x == K`).
///
/// Soundness:
/// - Tracks exact incoming edge count (NOT deduplicated predecessor count) and requires
///   `edge_count[eq_bb] == 1` and `eq_bb != bb`, ensuring `eq_bb` is reachable ONLY via the
///   edge where `x == K` holds (never from `else_bb` or a loop backedge).
/// - Substitutes strictly while recursing into `eq_bb`'s dominator-tree subtree, popping on
///   exit so siblings (e.g. `else_bb` or merge blocks whose `idom` is `bb`) are never touched.
/// - Reuses the existing dominating `iconst` `K_id` (zero new instructions allocated).
pub fn propagateDominatedEqualities(gpa: Allocator, func: *Func, stats: *Stats) Allocator.Error!bool {
    const num_blocks = func.blocks.items.len;
    if (num_blocks < 2 or func.insts.items.len == 0) return false;

    var cfg = try Cfg.compute(gpa, func);
    defer cfg.deinit(gpa);

    const edge_count = try gpa.alloc(u32, num_blocks);
    defer gpa.free(edge_count);
    @memset(edge_count, 0);
    for (0..num_blocks) |bi| {
        const blk = func.blockConst(BlockId.fromIndex(@intCast(bi)));
        const tid = blk.terminator() orelse continue;
        const term = func.instConst(tid);
        switch (term.op) {
            .jmp => edge_count[term.data.jmp.target.index()] +|= 1,
            .br_if => {
                const br = func.getBrIf(term.data.br_if.payload);
                edge_count[br.then_bb.index()] +|= 1;
                edge_count[br.else_bb.index()] +|= 1;
            },
            .br_table => {
                const view = func.getBrTable(term.data.br_table.payload);
                edge_count[view.default_bb.index()] +|= 1;
                for (0..view.case_count) |ci| {
                    edge_count[view.caseAt(func, @intCast(ci)).target.index()] +|= 1;
                }
            },
            else => {},
        }
    }

    const subst = try gpa.alloc(InstId, func.insts.items.len);
    defer gpa.free(subst);
    @memset(subst, .none);

    var changed = false;
    var active_count: u32 = 0;

    const Dfs = struct {
        func: *Func,
        cfg: *const Cfg,
        edge_count: []const u32,
        subst: []InstId,
        active_count: *u32,
        changed: *bool,
        stats: *Stats,

        fn visit(self: *@This(), bb: BlockId) void {
            if (self.active_count.* > 0) {
                for (self.func.blockConst(bb).insts.items) |iid| {
                    // Check whether any operand of `iid` actually hits `subst` before mutating.
                    const Checker = struct {
                        map: []const InstId,
                        hit: bool = false,
                        fn cb(s: *@This(), ref: InstId) error{}!void {
                            if (ref != .none and ref.index() < s.map.len and s.map[ref.index()] != .none) {
                                s.hit = true;
                            }
                        }
                    };
                    var chk: Checker = .{ .map = self.subst };
                    self.func.forEachOperand(self.func.instConst(iid), &chk, error{}, Checker.cb) catch unreachable;
                    if (chk.hit) {
                        rewriteOperands(self.func, iid, self.subst);
                        self.changed.* = true;
                        self.stats.branches_folded += 1;
                    }
                }
            }

            // Detect equality fact `x == K_id` emitted by `bb`'s terminating `br_if`.
            var eq_bb: BlockId = .none;
            var eq_var: InstId = .none;
            var eq_const: InstId = .none;
            if (self.func.blockConst(bb).terminator()) |tid| {
                const term = self.func.instConst(tid);
                if (term.op == .br_if) {
                    const ci = self.func.instConst(term.data.br_if.cond);
                    if (ci.op == .icmp and (ci.data.icmp.cond == .eq or ci.data.icmp.cond == .ne)) {
                        const a = ci.data.icmp.a;
                        const b = ci.data.icmp.b;
                        const ai = self.func.instConst(a);
                        const bi_inst = self.func.instConst(b);
                        const pair: ?struct { v: InstId, k: InstId } =
                            if (bi_inst.op == .iconst and ai.op != .iconst and ai.ty.isInt() and ai.ty == bi_inst.ty)
                                .{ .v = a, .k = b }
                            else if (ai.op == .iconst and bi_inst.op != .iconst and bi_inst.ty.isInt() and ai.ty == bi_inst.ty)
                                .{ .v = b, .k = a }
                            else
                                null;
                        if (pair) |pk| {
                            const br = self.func.getBrIf(term.data.br_if.payload);
                            const cand_bb = if (ci.data.icmp.cond == .eq) br.then_bb else br.else_bb;
                            if (cand_bb != bb and
                                cand_bb.index() != 0 and
                                self.edge_count[cand_bb.index()] == 1 and
                                self.subst[pk.v.index()] == .none)
                            {
                                eq_bb = cand_bb;
                                eq_var = pk.v;
                                eq_const = pk.k;
                            }
                        }
                    }
                }
            }

            // Recurse into dominator-tree children, pushing `eq_var -> eq_const` strictly
            // for `eq_bb`'s subtree so siblings (`else_bb`, merge blocks) stay untouched.
            for (self.cfg.domChildren(bb)) |child| {
                if (child == eq_bb) {
                    self.subst[eq_var.index()] = eq_const;
                    self.active_count.* += 1;
                    self.visit(child);
                    self.active_count.* -= 1;
                    self.subst[eq_var.index()] = .none;
                } else {
                    self.visit(child);
                }
            }
        }
    };

    var dfs: Dfs = .{
        .func = func,
        .cfg = &cfg,
        .edge_count = edge_count,
        .subst = subst,
        .active_count = &active_count,
        .changed = &changed,
        .stats = stats,
    };
    dfs.visit(BlockId.fromIndex(0));
    return changed;
}

/// Canonical operand view for structural comparison matching in `foldDominatedBranchConditions`.
/// Peels lossless `ptr_bits`-width `int_to_ptr` / `ptr_to_int` casts and masks `.iconst`
/// immediates to their exact SSA bit width so distinct null-pointer materializations
/// (`int_to_ptr(0)`) and unmasked narrow constants compare accurately without conflating
/// lossy truncations (`ptr_to_int(.i32, p)`) or zero-extensions (`int_to_ptr(.ptr, x_i32)`).
const CanonicalCmpOp = union(enum) {
    const_val: u64,
    inst: InstId,
};

fn canonicalCmpOperand(func: *const Func, id0: InstId) CanonicalCmpOp {
    var cur = id0;
    var depth: u8 = 0;
    while (depth < 4) : (depth += 1) {
        const inst = func.instConst(cur);
        switch (inst.op) {
            .iconst => {
                const bits = inst.ty.bitSize(func.target);
                if (bits == 0 or bits > 64) return .{ .inst = cur };
                const mask: u64 = if (bits == 64) std.math.maxInt(u64) else (@as(u64, 1) << @intCast(bits)) - 1;
                return .{ .const_val = inst.data.imm64 & mask };
            },
            .ptr_to_int => {
                if (inst.ty.bitSize(func.target) != func.target.ptr_bits) return .{ .inst = cur };
                cur = inst.data.un.a;
            },
            .int_to_ptr => {
                if (func.instConst(inst.data.un.a).ty.bitSize(func.target) != func.target.ptr_bits) return .{ .inst = cur };
                cur = inst.data.un.a;
            },
            else => return .{ .inst = cur },
        }
    }
    return .{ .inst = cur };
}

fn canonicalCmpOpEql(a: CanonicalCmpOp, b: CanonicalCmpOp) bool {
    return switch (a) {
        .const_val => |va| b == .const_val and b.const_val == va,
        .inst => |ia| b == .inst and b.inst == ia,
    };
}

/// Evaluates whether dominating branch fact `(fact_cond == fact_truth)` logically determines
/// the boolean outcome of `target_cond` (returning `true`/`false`, or `null` if unknown).
///
/// Handles:
/// - Exact SSA identity (`target_cond == fact_cond`), covering any `.i1` predicate.
/// - Structural `.icmp` match (including swapped operands via `cond.swap()` and distinct
///   `iconst` / `int_to_ptr(iconst)` constant materializations): same predicate -> `fact_truth`,
///   inverted predicate -> `!fact_truth`.
/// - Known-equality specialization: if the active fact proves `x == K1`, evaluates any
///   `icmp(c2, x, K2)` via `evalICmpConst`.
fn evalCondFromDomFact(func: *const Func, fact_cond: InstId, fact_truth: bool, target_cond: InstId) ?bool {
    if (target_cond == fact_cond) return fact_truth;

    const fi = func.instConst(fact_cond);
    const ti = func.instConst(target_cond);
    if (fi.op != .icmp or ti.op != .icmp) return null;

    const f_ty = func.instConst(fi.data.icmp.a).ty;
    const t_ty = func.instConst(ti.data.icmp.a).ty;
    if (f_ty != t_ty) return null;

    const fa = canonicalCmpOperand(func, fi.data.icmp.a);
    const fb = canonicalCmpOperand(func, fi.data.icmp.b);
    const ta = canonicalCmpOperand(func, ti.data.icmp.a);
    const tb = canonicalCmpOperand(func, ti.data.icmp.b);

    const f_cond = fi.data.icmp.cond;
    const t_cond_norm: ?ICmpCond =
        if (canonicalCmpOpEql(fa, ta) and canonicalCmpOpEql(fb, tb))
            ti.data.icmp.cond
        else if (canonicalCmpOpEql(fa, tb) and canonicalCmpOpEql(fb, ta))
            ti.data.icmp.cond.swap()
        else
            null;
    if (t_cond_norm) |tc| {
        if (tc == f_cond) return fact_truth;
        if (tc == f_cond.invert()) return !fact_truth;
    }

    // If the dominating fact establishes exact equality `x == K1`, evaluate `icmp(t_cond, x, K2)`.
    const effective_eq = (f_cond == .eq and fact_truth) or (f_cond == .ne and !fact_truth);
    if (effective_eq) {
        const f_pair: ?struct { x: InstId, k1: u64 } =
            if (fa == .inst and fb == .const_val)
                .{ .x = fa.inst, .k1 = fb.const_val }
            else if (fb == .inst and fa == .const_val)
                .{ .x = fb.inst, .k1 = fa.const_val }
            else
                null;
        if (f_pair) |fp| {
            if (ta == .inst and ta.inst == fp.x and tb == .const_val) {
                return evalICmpConst(ti.data.icmp.cond, fp.k1, tb.const_val, t_ty, func.target);
            }
            if (tb == .inst and tb.inst == fp.x and ta == .const_val) {
                return evalICmpConst(ti.data.icmp.cond.swap(), fp.k1, ta.const_val, t_ty, func.target);
            }
        }
    }
    return null;
}

/// Folds redundant conditional branches whose predicate is already proven `true` or `false`
/// by a dominating `br_if` edge along the dominator tree.
///
/// Why: Inlining a guarded loop or helper behind an identical outer guard (e.g.
/// `if (p != null) { while (p != null) ... }`) leaves back-to-back identical `test reg, reg`
/// branches because `propagateDominatedEqualities` only substitutes integer `x == K` facts
/// (not pointer `!= null` or arbitrary `.i1` predicates). Folding the dominated `br_if` to
/// an unconditional `jmp` lets `forwardEmptyJumpBlocks` + `mergeLinearBlocks` collapse the
/// redundant test completely.
///
/// Soundness: A branch fact `(cond, true/false)` is pushed strictly when recursing into a
/// dominator-tree child `child` with `edge_count[child] == 1` (and `child != bb`, `child != 0`),
/// guaranteeing every dynamic path entering `child`'s dominator subtree traversed that unique
/// `br_if` edge. Facts are popped upon leaving `child`'s subtree, so sibling arms and merge
/// blocks are never affected.
pub fn foldDominatedBranchConditions(gpa: Allocator, func: *Func, stats: *Stats) Allocator.Error!bool {
    const num_blocks = func.blocks.items.len;
    if (num_blocks < 2 or func.insts.items.len == 0) return false;

    var cfg = try Cfg.compute(gpa, func);
    defer cfg.deinit(gpa);

    const edge_count = try gpa.alloc(u32, num_blocks);
    defer gpa.free(edge_count);
    @memset(edge_count, 0);
    for (0..num_blocks) |bi| {
        const blk = func.blockConst(BlockId.fromIndex(@intCast(bi)));
        const tid = blk.terminator() orelse continue;
        const term = func.instConst(tid);
        switch (term.op) {
            .jmp => edge_count[term.data.jmp.target.index()] +|= 1,
            .br_if => {
                const br = func.getBrIf(term.data.br_if.payload);
                edge_count[br.then_bb.index()] +|= 1;
                edge_count[br.else_bb.index()] +|= 1;
            },
            .br_table => {
                const view = func.getBrTable(term.data.br_table.payload);
                edge_count[view.default_bb.index()] +|= 1;
                for (0..view.case_count) |ci| {
                    edge_count[view.caseAt(func, @intCast(ci)).target.index()] +|= 1;
                }
            },
            else => {},
        }
    }

    const DomCondFact = struct { cond_id: InstId, truth: bool };
    var facts_buf: [64]DomCondFact = undefined;
    var facts_len: usize = 0;
    var changed = false;

    const Dfs = struct {
        func: *Func,
        cfg: *const Cfg,
        edge_count: []const u32,
        facts: *[64]DomCondFact,
        facts_len: *usize,
        changed: *bool,
        stats: *Stats,

        fn visit(self: *@This(), bb: BlockId) void {
            var then_child: BlockId = .none;
            var else_child: BlockId = .none;
            var pushed_cond: InstId = .none;

            if (self.func.blockConst(bb).terminator()) |tid| {
                const term = self.func.instConst(tid);
                if (term.op == .br_if) {
                    const cond_id = term.data.br_if.cond;
                    var known: ?bool = null;
                    var fi = self.facts_len.*;
                    while (fi > 0) {
                        fi -= 1;
                        const fact = self.facts[fi];
                        if (evalCondFromDomFact(self.func, fact.cond_id, fact.truth, cond_id)) |res| {
                            known = res;
                            break;
                        }
                    }
                    if (known) |k| {
                        const br = self.func.getBrIf(term.data.br_if.payload);
                        const mut_t = self.func.instPtr(tid);
                        mut_t.op = .jmp;
                        mut_t.data = .{ .jmp = .{
                            .target = if (k) br.then_bb else br.else_bb,
                            .args = if (k) br.then_args else br.else_args,
                        } };
                        self.stats.branches_folded += 1;
                        self.changed.* = true;
                    } else if (self.facts_len.* < self.facts.len) {
                        const br = self.func.getBrIf(term.data.br_if.payload);
                        pushed_cond = cond_id;
                        if (br.then_bb != bb and br.then_bb.index() != 0 and self.edge_count[br.then_bb.index()] == 1) {
                            then_child = br.then_bb;
                        }
                        if (br.else_bb != bb and br.else_bb.index() != 0 and self.edge_count[br.else_bb.index()] == 1) {
                            else_child = br.else_bb;
                        }
                    }
                }
            }

            for (self.cfg.domChildren(bb)) |child| {
                if (pushed_cond != .none and (child == then_child or child == else_child) and self.facts_len.* < self.facts.len) {
                    self.facts[self.facts_len.*] = .{ .cond_id = pushed_cond, .truth = (child == then_child) };
                    self.facts_len.* += 1;
                    self.visit(child);
                    self.facts_len.* -= 1;
                } else {
                    self.visit(child);
                }
            }
        }
    };

    var dfs: Dfs = .{
        .func = func,
        .cfg = &cfg,
        .edge_count = edge_count,
        .facts = &facts_buf,
        .facts_len = &facts_len,
        .changed = &changed,
        .stats = stats,
    };
    dfs.visit(BlockId.fromIndex(0));
    return changed;
}

/// Evaluates a pure, non-trapping integer/boolean SSA DAG rooted at `id` under the single
/// assumption that `bound_var == bound_val`. Returns `null` if evaluation encounters any
/// unknown variable, side-effecting op, division/remainder, exceeds `depth >= 16`, or
/// exhausts the bounded `steps_left` node budget (preventing exponential diamond-DAG walks).
fn evalPureDagWithBinding(func: *const Func, id: InstId, bound_var: InstId, bound_val: u64, depth: u32, steps_left: *u32) ?u64 {
    if (depth >= 16 or steps_left.* == 0) return null;
    steps_left.* -= 1;
    const inst = func.instConst(id);
    const info_bits: u16, const info_mask: u64 = if (inst.ty == .i1)
        .{ 1, 1 }
    else if (scalarIntMask(inst.ty)) |m|
        .{ m.bits, m.mask }
    else
        return null;
    const info = .{ .bits = info_bits, .mask = info_mask };
    if (id == bound_var) return bound_val & info.mask;
    return switch (inst.op) {
        .iconst => inst.data.imm64 & info.mask,
        .zext => blk: {
            const v = evalPureDagWithBinding(func, inst.data.un.a, bound_var, bound_val, depth + 1, steps_left) orelse return null;
            break :blk v & info.mask;
        },
        .sext => blk: {
            const src_info = scalarIntMask(func.instConst(inst.data.un.a).ty) orelse return null;
            const v = evalPureDagWithBinding(func, inst.data.un.a, bound_var, bound_val, depth + 1, steps_left) orelse return null;
            break :blk @as(u64, @bitCast(eval.sextBits(v & src_info.mask, src_info.bits))) & info.mask;
        },
        .trunc => blk: {
            const v = evalPureDagWithBinding(func, inst.data.un.a, bound_var, bound_val, depth + 1, steps_left) orelse return null;
            break :blk v & info.mask;
        },
        .add => blk: {
            const a = evalPureDagWithBinding(func, inst.data.bin.a, bound_var, bound_val, depth + 1, steps_left) orelse return null;
            const b = evalPureDagWithBinding(func, inst.data.bin.b, bound_var, bound_val, depth + 1, steps_left) orelse return null;
            break :blk (a +% b) & info.mask;
        },
        .sub => blk: {
            const a = evalPureDagWithBinding(func, inst.data.bin.a, bound_var, bound_val, depth + 1, steps_left) orelse return null;
            const b = evalPureDagWithBinding(func, inst.data.bin.b, bound_var, bound_val, depth + 1, steps_left) orelse return null;
            break :blk (a -% b) & info.mask;
        },
        .mul => blk: {
            const a = evalPureDagWithBinding(func, inst.data.bin.a, bound_var, bound_val, depth + 1, steps_left) orelse return null;
            const b = evalPureDagWithBinding(func, inst.data.bin.b, bound_var, bound_val, depth + 1, steps_left) orelse return null;
            break :blk (a *% b) & info.mask;
        },
        .bit_and => blk: {
            const a = evalPureDagWithBinding(func, inst.data.bin.a, bound_var, bound_val, depth + 1, steps_left) orelse return null;
            const b = evalPureDagWithBinding(func, inst.data.bin.b, bound_var, bound_val, depth + 1, steps_left) orelse return null;
            break :blk (a & b) & info.mask;
        },
        .bit_or => blk: {
            const a = evalPureDagWithBinding(func, inst.data.bin.a, bound_var, bound_val, depth + 1, steps_left) orelse return null;
            const b = evalPureDagWithBinding(func, inst.data.bin.b, bound_var, bound_val, depth + 1, steps_left) orelse return null;
            break :blk (a | b) & info.mask;
        },
        .bit_xor => blk: {
            const a = evalPureDagWithBinding(func, inst.data.bin.a, bound_var, bound_val, depth + 1, steps_left) orelse return null;
            const b = evalPureDagWithBinding(func, inst.data.bin.b, bound_var, bound_val, depth + 1, steps_left) orelse return null;
            break :blk (a ^ b) & info.mask;
        },
        .shl => blk: {
            const a = evalPureDagWithBinding(func, inst.data.bin.a, bound_var, bound_val, depth + 1, steps_left) orelse return null;
            const b = evalPureDagWithBinding(func, inst.data.bin.b, bound_var, bound_val, depth + 1, steps_left) orelse return null;
            if (b >= info.bits) return null;
            break :blk (a << @intCast(b)) & info.mask;
        },
        .shr_u => blk: {
            const a = evalPureDagWithBinding(func, inst.data.bin.a, bound_var, bound_val, depth + 1, steps_left) orelse return null;
            const b = evalPureDagWithBinding(func, inst.data.bin.b, bound_var, bound_val, depth + 1, steps_left) orelse return null;
            if (b >= info.bits) return null;
            break :blk ((a & info.mask) >> @intCast(b)) & info.mask;
        },
        .shr_s => blk: {
            const a = evalPureDagWithBinding(func, inst.data.bin.a, bound_var, bound_val, depth + 1, steps_left) orelse return null;
            const b = evalPureDagWithBinding(func, inst.data.bin.b, bound_var, bound_val, depth + 1, steps_left) orelse return null;
            if (b >= info.bits) return null;
            const sa = eval.sextBits(a & info.mask, info.bits);
            break :blk @as(u64, @bitCast(sa >> @intCast(b))) & info.mask;
        },
        .icmp => blk: {
            const cmp_ty = func.instConst(inst.data.icmp.a).ty;
            const a = evalPureDagWithBinding(func, inst.data.icmp.a, bound_var, bound_val, depth + 1, steps_left) orelse return null;
            const b = evalPureDagWithBinding(func, inst.data.icmp.b, bound_var, bound_val, depth + 1, steps_left) orelse return null;
            const res = evalICmpConst(inst.data.icmp.cond, a, b, cmp_ty, func.target) orelse return null;
            break :blk @intFromBool(res);
        },
        .select => blk: {
            const c = evalPureDagWithBinding(func, inst.data.select.cond, bound_var, bound_val, depth + 1, steps_left) orelse return null;
            const arm = if (c != 0) inst.data.select.t else inst.data.select.f;
            break :blk evalPureDagWithBinding(func, arm, bound_var, bound_val, depth + 1, steps_left);
        },
        else => null,
    };
}

/// Subsumes redundant/disjoint guards feeding the exact same error block as a subsequent
/// equality check:
///   `B1: br_if(cond1(x), ERR(err_args), B2)`
///   `B2: [pure local insts]; br_if(x != C, ERR(err_args), ok_bb)`
/// (or dual polarity `B1: br_if(cond1(x), B2, ERR)` / `B2: br_if(x == C, ok_bb, ERR)`).
///
/// Proof:
/// - If `x == C` and `cond1(C) == false` (resp. `true` on dual polarity), `B1` always goes
///   to `B2`, which takes `ok_bb`.
/// - If `x != C`, `B1` goes either to `ERR(err_args)` directly or to `B2`, which goes to
///   `ERR(err_args)`. Bypassing `B1` straight to `B2` preserves observable behavior for ALL `x`.
/// Collapses multi-branch character-class checks before a final `x == ':'` check (e.g.
/// `http1.zest:stepHeaderNameByte`) down to a single compare + branch.
pub fn subsumeDisjointGuards(gpa: Allocator, func: *Func, stats: *Stats) Allocator.Error!bool {
    const num_blocks = func.blocks.items.len;
    if (num_blocks < 3) return false;

    const total_uses = try computeUseCounts(gpa, func);
    defer gpa.free(total_uses);

    var changed = false;
    for (0..num_blocks) |bi| {
        const bb1 = BlockId.fromIndex(@intCast(bi));
        const blk1 = func.blockConst(bb1);
        const tid1 = blk1.terminator() orelse continue;
        const term1 = func.instConst(tid1);
        if (term1.op != .br_if) continue;

        const br1 = func.getBrIf(term1.data.br_if.payload);
        const sides = [2]struct {
            bb2: BlockId,
            bb2_args: ExtraRange,
            err_bb: BlockId,
            err_args: ExtraRange,
            want_cond1_at_c: bool,
        }{
            .{ .bb2 = br1.else_bb, .bb2_args = br1.else_args, .err_bb = br1.then_bb, .err_args = br1.then_args, .want_cond1_at_c = false },
            .{ .bb2 = br1.then_bb, .bb2_args = br1.then_args, .err_bb = br1.else_bb, .err_args = br1.else_args, .want_cond1_at_c = true },
        };

        for (sides) |side| {
            if (side.bb2 == bb1 or side.bb2 == side.err_bb or side.bb2.index() == 0) continue;
            if (side.bb2_args.len != 0) continue;
            const blk2 = func.blockConst(side.bb2);
            if (blk2.params.items.len != 0) continue;
            if (blk2.insts.items.len == 0 or blk2.insts.items.len > 8) continue;
            const tid2 = blk2.insts.items[blk2.insts.items.len - 1];
            const term2 = func.instConst(tid2);
            if (term2.op != .br_if) continue;
            if (!blockInstsArePureAndLocal(func, side.bb2, total_uses)) continue;

            const br2 = func.getBrIf(term2.data.br_if.payload);
            const c2 = func.instConst(term2.data.br_if.cond);
            if (c2.op != .icmp) continue;

            const matches_ne_err = c2.data.icmp.cond == .ne and
                br2.then_bb == side.err_bb and
                extraArgsEqual(func, br2.then_args, side.err_args);
            const matches_eq_err = c2.data.icmp.cond == .eq and
                br2.else_bb == side.err_bb and
                extraArgsEqual(func, br2.else_args, side.err_args);
            if (!matches_ne_err and !matches_eq_err) continue;

            const a = c2.data.icmp.a;
            const b = c2.data.icmp.b;
            const ai = func.instConst(a);
            const bi_inst = func.instConst(b);
            const bound_x: InstId, const bound_c: u64 =
                if (bi_inst.op == .iconst and ai.op != .iconst and scalarIntMask(ai.ty) != null)
                    .{ a, bi_inst.data.imm64 }
                else if (ai.op == .iconst and bi_inst.op != .iconst and scalarIntMask(bi_inst.ty) != null)
                    .{ b, ai.data.imm64 }
                else
                    continue;

            var steps_left: u32 = 64;
            const eval_res = evalPureDagWithBinding(func, term1.data.br_if.cond, bound_x, bound_c, 0, &steps_left) orelse continue;
            if ((eval_res != 0) != side.want_cond1_at_c) continue;

            const mut_t1 = func.instPtr(tid1);
            mut_t1.op = .jmp;
            mut_t1.data = .{ .jmp = .{ .target = side.bb2, .args = .{} } };
            stats.branches_folded += 1;
            changed = true;
            break;
        }
    }
    return changed;
}
