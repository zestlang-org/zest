//! Target-independent loop induction-variable strength reduction and zero-fill idiom
//! recognition for ZestSSA.
//!
//! Houses three loop-IV passes:
//! - `strengthReduceScaledIvs`: replaces loop-carried scaled-IV pointer arithmetic with a
//!   derived pointer induction variable stepped by the constant byte stride.
//! - `strengthReduceMulIvs`: strength-reduces `mul(iv, const)` expressions inside natural
//!   loops into an additive recurrence stepped by `const * step`.
//! - `recognizeZeroFillLoops`: recognizes canonical counted byte/word zero-fill loops and
//!   replaces them with a single `memset` instruction.

const std = @import("std");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;

const ir = @import("ir.zig");
const cfg_mod = @import("cfg.zig");
const simplify_cfg = @import("simplify_cfg.zig");
const sink = @import("sink.zig");

const Func = ir.Func;
const InstId = ir.InstId;
const BlockId = ir.BlockId;
const Opcode = ir.Opcode;
const ScalarType = ir.ScalarType;
const Cfg = cfg_mod.Cfg;
const LoopId = cfg_mod.LoopId;

/// Inserts a new `iconst` into `bb` immediately before `bb`'s terminator so it dominates
/// every successor of `bb` without disturbing block-terminator invariants.
fn insertIconstBeforeTerm(
    gpa: Allocator,
    func: *Func,
    bb: BlockId,
    ty: ScalarType,
    val: u64,
) Allocator.Error!InstId {
    const id = try func.addIconst(gpa, bb, ty, val);
    const insts = &func.blockPtr(bb).insts;
    const n = insts.items.len;
    assert(n >= 2);
    // Swap the newly appended `iconst` with the terminator immediately preceding it.
    std.mem.swap(InstId, &insts.items[n - 2], &insts.items[n - 1]);
    return id;
}

fn matchConstScaleOfIv(func: *const Func, inst: *const ir.Inst, iv: InstId, iv_ty: ScalarType) ?u64 {
    if (inst.ty != iv_ty) return null;
    if (inst.op == .shl and inst.data.bin.a == iv) {
        const sh_i = func.instConst(inst.data.bin.b);
        if (sh_i.op == .iconst and sh_i.data.imm64 >= 1 and sh_i.data.imm64 <= 16) {
            return @as(u64, 1) << @intCast(sh_i.data.imm64);
        }
    } else if (inst.op == .mul) {
        const c_id: InstId = if (inst.data.bin.a == iv)
            inst.data.bin.b
        else if (inst.data.bin.b == iv)
            inst.data.bin.a
        else
            return null;
        const ci = func.instConst(c_id);
        if (ci.op == .iconst and ci.data.imm64 >= 2 and ci.data.imm64 <= 65536) {
            return ci.data.imm64;
        }
    }
    return null;
}

/// Returns true iff block `bid` belongs to loop `lid` (either directly or inside a
/// nested sub-loop of `lid`).
fn isBlockInLoop(cfg: *const Cfg, bid: BlockId, lid: LoopId) bool {
    return sink.isSameOrAncestorLoop(cfg, lid, cfg.block_loop[bid.index()]);
}

/// Strength-reduces counted induction variables whose ONLY non-latch/non-guard uses are
/// identical constant-scale `shl(iv, k)` or `mul(iv, C)` ops (e.g. BLAKE3's round counter
/// `r = 0..7` used solely via `r << 4` to index `blake3_msg_schedule`).
///
/// Why: Keeping an unscaled `r = 0..7` forces a `shl $4` on every iteration AND splits `r`
/// from `r << 4` into two separate live ranges under high register pressure (causing `r` to
/// spill in BLAKE3!). Scaling the IV directly (`r_off = 0, 16, ..., 112`) eliminates both
/// the shift and the extra live range, raising `r_off`'s spill weight so it stays in a GP reg.
///
/// How: Requires a single outside preheader edge (`init_c`), a single backedge (`iv + step_c`),
/// a dominating upper-bounding loop-exiting `br_if` guard (`stay_cond` in `{ult, ule, eq, ne}`
/// against constant `limit_c`, with exact divisibility & strict `init_c < limit_c` for post-inc
/// `.ne`), zero other uses of `iv`/`iv_next` across the entire function, and a strict
/// checked-arithmetic no-overflow proof `(limit_c + step_c + 1) * scale <= max_val`.
pub fn strengthReduceScaledIvs(gpa: Allocator, func: *Func, cfg: *const Cfg) Allocator.Error!u32 {
    if (cfg.loops.len == 0 or cfg.is_irreducible) return 0;

    var total_reduced: u32 = 0;
    var scale_insts: std.ArrayListUnmanaged(InstId) = .empty;
    defer scale_insts.deinit(gpa);

    for (cfg.loops, 0..) |lp, li| {
        const lid = LoopId.fromIndex(@intCast(li));
        const header = lp.header;
        if (header.index() == 0) continue;

        // Require exactly 1 outside predecessor (`preheader`) and 1 inside predecessor (`latch`).
        var preheader: BlockId = .none;
        var latch: BlockId = .none;
        var outside_cnt: usize = 0;
        var inside_cnt: usize = 0;
        for (cfg.preds(header)) |p| {
            if (isBlockInLoop(cfg, p, lid)) {
                latch = p;
                inside_cnt += 1;
            } else {
                preheader = p;
                outside_cnt += 1;
            }
        }
        if (outside_cnt != 1 or inside_cnt != 1) continue;
        if (!cfg.dominates(preheader, header)) continue;

        const pre_tid = func.blockConst(preheader).terminator() orelse continue;
        const latch_tid = func.blockConst(latch).terminator() orelse continue;

        const pre_args_range = uniqueEdgeArgs(func, pre_tid, header) orelse continue;
        const latch_args_range = uniqueEdgeArgs(func, latch_tid, header) orelse continue;

        const hdr_params = func.blockConst(header).params.items;
        if (pre_args_range.len != hdr_params.len or latch_args_range.len != hdr_params.len) continue;

        for (hdr_params, 0..) |iv, pidx| {
            const iv_ty = func.instConst(iv).ty;
            if (iv_ty != .i64 and iv_ty != .i32) continue;
            const max_val: u64 = if (iv_ty == .i64) std.math.maxInt(u64) else std.math.maxInt(u32);

            const init_arg = func.extraInsts(pre_args_range)[pidx];
            const init_inst = func.instConst(init_arg);
            if (init_inst.op != .iconst) continue;
            const init_c = init_inst.data.imm64;

            const iv_next = func.extraInsts(latch_args_range)[pidx];
            const next_inst = func.instConst(iv_next);
            if (next_inst.op != .add or next_inst.ty != iv_ty) continue;
            if (!isBlockInLoop(cfg, next_inst.block, lid)) continue;
            const step_is_b = next_inst.data.bin.a == iv;
            const step_is_a = next_inst.data.bin.b == iv;
            if (!step_is_b and !step_is_a) continue;
            const step_id = if (step_is_b) next_inst.data.bin.b else next_inst.data.bin.a;
            const step_inst = func.instConst(step_id);
            if (step_inst.op != .iconst or step_inst.data.imm64 == 0) continue;
            const step_c = step_inst.data.imm64;

            // Scan ALL uses of `iv` and `iv_next` across the entire function.
            scale_insts.clearRetainingCapacity();
            var scale: u64 = 0;
            var guard_cmp: InstId = .none;
            var guard_uses_next = false;
            var limit_c: u64 = 0;
            var limit_is_b = true;
            var guard_cond: ir.ICmpCond = .ult;
            var valid = true;

            for (func.blocks.items) |*blk| {
                if (!valid) break;
                for (blk.insts.items) |iid| {
                    if (!valid) break;
                    const inst = func.instConst(iid);

                    // Check if `iid` uses `iv` or `iv_next`.
                    const UseScan = struct {
                        target_iv: InstId,
                        target_next: InstId,
                        uses_iv: u32 = 0,
                        uses_next: u32 = 0,
                        fn visit(self: *@This(), op_id: InstId) error{}!void {
                            if (op_id == self.target_iv) self.uses_iv += 1;
                            if (op_id == self.target_next) self.uses_next += 1;
                        }
                    };
                    var us: UseScan = .{ .target_iv = iv, .target_next = iv_next };
                    func.forEachOperand(inst, &us, error{}, UseScan.visit) catch unreachable;

                    if (us.uses_iv > 0) {
                        if (iid == iv_next) {
                            if (us.uses_iv != 1) valid = false;
                        } else if (matchConstScaleOfIv(func, inst, iv, iv_ty)) |sc| {
                            if (scale == 0) {
                                scale = sc;
                            } else if (scale != sc) {
                                valid = false;
                            }
                            try scale_insts.append(gpa, iid);
                        } else if (inst.op == .icmp and guard_cmp == .none and us.uses_iv == 1 and us.uses_next == 0) {
                            const c_is_b = inst.data.icmp.a == iv;
                            const other = if (c_is_b) inst.data.icmp.b else inst.data.icmp.a;
                            const oi = func.instConst(other);
                            if (oi.op == .iconst) {
                                switch (inst.data.icmp.cond) {
                                    .ult, .ule, .ugt, .uge, .ne, .eq => {
                                        guard_cmp = iid;
                                        guard_uses_next = false;
                                        limit_c = oi.data.imm64;
                                        limit_is_b = c_is_b;
                                        guard_cond = inst.data.icmp.cond;
                                    },
                                    else => valid = false,
                                }
                            } else {
                                valid = false;
                            }
                        } else {
                            valid = false;
                        }
                    }

                    if (us.uses_next > 0) {
                        if (iid == latch_tid) {
                            // `iv_next` may ONLY appear in `latch_tid` at `latch_args[pidx]`!
                            if (us.uses_next != 1) valid = false;
                        } else if (inst.op == .icmp and guard_cmp == .none and us.uses_next == 1 and us.uses_iv == 0) {
                            const c_is_b = inst.data.icmp.a == iv_next;
                            const other = if (c_is_b) inst.data.icmp.b else inst.data.icmp.a;
                            const oi = func.instConst(other);
                            if (oi.op == .iconst) {
                                switch (inst.data.icmp.cond) {
                                    .ult, .ule, .ugt, .uge, .ne, .eq => {
                                        guard_cmp = iid;
                                        guard_uses_next = true;
                                        limit_c = oi.data.imm64;
                                        limit_is_b = c_is_b;
                                        guard_cond = inst.data.icmp.cond;
                                    },
                                    else => valid = false,
                                }
                            } else {
                                valid = false;
                            }
                        } else {
                            valid = false;
                        }
                    }
                }
            }

            if (!valid or scale == 0 or scale_insts.items.len == 0 or guard_cmp == .none) continue;

            // Prove `guard_cmp` drives a loop-exiting `br_if` in a block `guard_bb` directly
            // in `lid` that dominates `latch`, and extract the exact `stay_cond` under which
            // execution stays inside `lid`.
            const guard_bb = func.instConst(guard_cmp).block;
            if (cfg.block_loop[guard_bb.index()] != lid) continue;
            if (!cfg.dominates(guard_bb, latch)) continue;
            const guard_tid = func.blockConst(guard_bb).terminator() orelse continue;
            const guard_term = func.instConst(guard_tid);
            if (guard_term.op != .br_if or guard_term.data.br_if.cond != guard_cmp) continue;
            const guard_br = func.getBrIf(guard_term.data.br_if.payload);
            const then_in = isBlockInLoop(cfg, guard_br.then_bb, lid);
            const else_in = isBlockInLoop(cfg, guard_br.else_bb, lid);
            if (then_in == else_in) continue; // Both arms stay (inner branch) or both exit.

            // Normalize to `val <stay_cond> limit_c` for staying inside `lid`.
            var stay_cond = if (limit_is_b) guard_cond else guard_cond.swap();
            if (!then_in) stay_cond = stay_cond.invert();
            switch (stay_cond) {
                .ult, .ule, .eq, .ne => {},
                else => continue, // Reject lower-bounding `.ugt`/`.uge` which can wrap around maxInt!
            }

            // Strict no-overflow proof in unsigned `iv_ty` arithmetic:
            // `(limit_c + step_c + 1) * scale <= max_val`, `init_c <= limit_c`, and for
            // `stay_cond == .ne` exact divisibility + strict `init_c < limit_c` when post-inc
            // so iteration 0 cannot overshoot `limit_c` and wrap around 2^W.
            if (init_c > limit_c) continue;
            if (stay_cond == .ne) {
                if (guard_uses_next and init_c == limit_c) continue;
                if ((limit_c - init_c) % step_c != 0) continue;
            }
            const bound1 = std.math.add(u64, limit_c, step_c) catch continue;
            const bound2 = std.math.add(u64, bound1, 1) catch continue;
            const max_scaled = std.math.mul(u64, bound2, scale) catch continue;
            if (max_scaled > max_val) continue;

            const init_scaled = init_c * scale;
            const step_scaled = step_c * scale;
            const limit_scaled = limit_c * scale;

            // Emit scaled constants into `preheader` before its terminator so they strictly
            // dominate the entire loop.
            const c_init_s = try insertIconstBeforeTerm(gpa, func, preheader, iv_ty, init_scaled);
            const c_step_s = try insertIconstBeforeTerm(gpa, func, preheader, iv_ty, step_scaled);
            const c_lim_s = try insertIconstBeforeTerm(gpa, func, preheader, iv_ty, limit_scaled);

            // Update preheader edge arg, `iv_next` step, and `guard_cmp` limit in place.
            func.extra.items[pre_args_range.start + pidx] = @backingInt(c_init_s);
            if (step_is_b) {
                func.instPtr(iv_next).data.bin.b = c_step_s;
            } else {
                func.instPtr(iv_next).data.bin.a = c_step_s;
            }
            if (limit_is_b) {
                func.instPtr(guard_cmp).data.icmp.b = c_lim_s;
            } else {
                func.instPtr(guard_cmp).data.icmp.a = c_lim_s;
            }

            // Rewrite every use of every `scale_inst` to `iv` directly and delete the dead
            // `scale_inst`s from their blocks.
            const repl = try gpa.alloc(InstId, func.insts.items.len);
            defer gpa.free(repl);
            @memset(repl, .none);
            for (scale_insts.items) |si| {
                repl[si.index()] = iv;
            }
            for (func.blocks.items) |*blk| {
                for (blk.insts.items) |iid| {
                    simplify_cfg.rewriteOperands(func, iid, repl);
                }
                var write_i: usize = 0;
                for (blk.insts.items) |iid| {
                    if (repl[iid.index()] != .none) continue;
                    blk.insts.items[write_i] = iid;
                    write_i += 1;
                }
                blk.insts.items.len = write_i;
            }

            total_reduced += 1;
        }
    }

    return total_reduced;
}

/// Inserts a binary instruction (`op(a, b)`) into `bb` immediately before `bb`'s terminator.
fn insertBinBeforeTerm(
    gpa: Allocator,
    func: *Func,
    bb: BlockId,
    op: Opcode,
    ty: ScalarType,
    a: InstId,
    b: InstId,
) Allocator.Error!InstId {
    const id = try func.appendInst(gpa, bb, op, ty, .{ .bin = .{ .a = a, .b = b } });
    const insts = &func.blockPtr(bb).insts;
    const n = insts.items.len;
    assert(n >= 2);
    std.mem.swap(InstId, &insts.items[n - 2], &insts.items[n - 1]);
    return id;
}

/// Returns true iff `mc` is a trivial multiplier that already lowers to 0/1-cycle
/// `shl` or `lea (r, r, 2/4/8)` on x86_64/AArch64 and should NOT consume an extra IV register.
fn isTrivialMulConst(mc: u64) bool {
    return mc == 0 or mc == 1 or mc == 3 or mc == 5 or mc == 9 or std.math.isPowerOfTwo(mc);
}

/// Replaces loop-carried induction-variable multiplications `mul(iv, const_c)` — and
/// optionally `add(mul(iv, const_c), inv_offset)` when `mul` is single-use and `inv_offset`
/// is loop-invariant — directly inside a loop `L` with strength-reduced wrapping induction
/// variables:
///   `(init + k * step) *% C +% inv == (init *% C +% inv) +% k *% (step *% C)  (mod 2^W)`
///
/// Why: Eliminates 3-cycle `imul`s in hot hash/index loops (e.g. `runHashmapChurn`'s
/// `i *% 0x9e3779b1` and `i *% 13 +% round`), while folding `inv_offset` into the preheader
/// init so `round` doesn't even stay live inside the inner loop.
///
/// How:
/// - Works with constant OR runtime `init` (computing `init *% C` in the preheader when
///   non-constant), and both `add(iv, const_step)` and `sub(iv, const_step)` steps.
/// - Refuses loops with a HOT call (a call block dominating the latch), while allowing loops
///   with ONLY COLD calls (e.g. `AutoHashMap.grow` guarded by `available < 1`) under a tighter
///   cap (`MAX_SR_WITH_COLD_CALL = 2`, `MAX_HDR_PARAMS_WITH_COLD_CALL = 6`) and strictly
///   for unconditionally-executed (`dominates(bid, latch)`) `mul`s.
/// - Skips `{0, 1, 2, 3, 4, 5, 8, 9}` and powers of two that already lower to 1-cycle `shl`/`lea`.
pub fn strengthReduceMulIvs(gpa: Allocator, func: *Func, cfg: *const Cfg) Allocator.Error!u32 {
    if (cfg.loops.len == 0 or cfg.is_irreducible) return 0;

    const MAX_SR_PER_LOOP: usize = 3;
    const MAX_HDR_PARAMS: usize = 10;
    const MAX_SR_WITH_COLD_CALL: usize = 2;
    const MAX_HDR_PARAMS_WITH_COLD_CALL: usize = 6;

    const reachable = try gpa.alloc(bool, func.blocks.items.len);
    defer gpa.free(reachable);
    @memset(reachable, false);
    for (cfg.rpo) |bid| reachable[bid.index()] = true;

    const setEdgeArgs = struct {
        fn set(gpa_i: Allocator, f: *Func, tid: InstId, target: BlockId, old_range: ir.ExtraRange, extra_arg: InstId) Allocator.Error!void {
            const new_start: u32 = @intCast(f.extra.items.len);
            try f.extra.ensureUnusedCapacity(gpa_i, old_range.len + 1);
            for (0..old_range.len) |k| {
                f.extra.appendAssumeCapacity(f.extra.items[old_range.start + k]);
            }
            f.extra.appendAssumeCapacity(@backingInt(extra_arg));
            const new_range: ir.ExtraRange = .{ .start = new_start, .len = old_range.len + 1 };
            const t = f.instPtr(tid);
            switch (t.op) {
                .jmp => t.data.jmp.args = new_range,
                .br_if => {
                    const payload = t.data.br_if.payload;
                    const then_bb: BlockId = @fromBackingInt(f.extra.items[payload]);
                    if (then_bb == target) {
                        f.extra.items[payload + 1] = new_range.start;
                        f.extra.items[payload + 2] = new_range.len;
                    } else {
                        f.extra.items[payload + 4] = new_range.start;
                        f.extra.items[payload + 5] = new_range.len;
                    }
                },
                else => unreachable,
            }
        }
    }.set;

    var total_reduced: u32 = 0;

    for (cfg.loops, 0..) |lp, li| {
        const lid = LoopId.fromIndex(@intCast(li));
        const header = lp.header;
        if (header.index() == 0) continue;
        if (func.blockConst(header).params.items.len >= MAX_HDR_PARAMS) continue;

        // Refuse to add block params if ANY unreachable block targets `header` (would break verify).
        var has_unreach_pred = false;
        for (func.blocks.items, 0..) |*blk, bi| {
            if (reachable[bi]) continue;
            const tid = blk.terminator() orelse continue;
            const t = func.instConst(tid);
            switch (t.op) {
                .jmp => if (t.data.jmp.target == header) {
                    has_unreach_pred = true;
                },
                .br_if => {
                    const br = func.getBrIf(t.data.br_if.payload);
                    if (br.then_bb == header or br.else_bb == header) has_unreach_pred = true;
                },
                .br_table => {
                    const bt = func.getBrTable(t.data.br_table.payload);
                    if (bt.default_bb == header) has_unreach_pred = true;
                    for (0..bt.case_count) |ci| {
                        if (bt.caseAt(func, @intCast(ci)).target == header) {
                            has_unreach_pred = true;
                            break;
                        }
                    }
                },
                else => {},
            }
            if (has_unreach_pred) break;
        }
        if (has_unreach_pred) continue;

        // Require exactly 1 outside predecessor (`preheader`) dominating `header` and 1 latch.
        var preheader: BlockId = .none;
        var latch: BlockId = .none;
        var outside_cnt: usize = 0;
        var inside_cnt: usize = 0;
        for (cfg.preds(header)) |p| {
            if (isBlockInLoop(cfg, p, lid)) {
                latch = p;
                inside_cnt += 1;
            } else {
                preheader = p;
                outside_cnt += 1;
            }
        }
        if (outside_cnt != 1 or inside_cnt != 1) continue;
        if (!cfg.dominates(preheader, header)) continue;

        // Distinguish hot calls (dominating the latch — execute every iteration) from cold
        // guarded calls (e.g. `AutoHashMap.grow` when `available < 1`, not dominating latch).
        var loop_has_hot_call = false;
        var loop_has_cold_call = false;
        for (cfg.rpo) |bid| {
            if (!isBlockInLoop(cfg, bid, lid)) continue;
            for (func.blockConst(bid).insts.items) |iid| {
                const op = func.instConst(iid).op;
                if (op == .call or op == .call_indirect) {
                    if (cfg.dominates(bid, latch)) {
                        loop_has_hot_call = true;
                    } else {
                        loop_has_cold_call = true;
                    }
                    break;
                }
            }
            if (loop_has_hot_call) break;
        }
        if (loop_has_hot_call) continue;

        const max_sr_this_loop = if (loop_has_cold_call) MAX_SR_WITH_COLD_CALL else MAX_SR_PER_LOOP;
        const max_hdr_this_loop = if (loop_has_cold_call) MAX_HDR_PARAMS_WITH_COLD_CALL else MAX_HDR_PARAMS;
        if (func.blockConst(header).params.items.len >= max_hdr_this_loop) continue;

        const pre_tid = func.blockConst(preheader).terminator() orelse continue;
        const latch_tid = func.blockConst(latch).terminator() orelse continue;
        if (uniqueEdgeArgs(func, pre_tid, header) == null) continue;
        if (uniqueEdgeArgs(func, latch_tid, header) == null) continue;

        // Count global uses + unique user across ALL blocks so we can safely fold
        // single-use `add(mul(iv, K), inv_offset)` into preheader init!
        const orig_inst_len = func.insts.items.len;
        const use_counts = try gpa.alloc(u32, orig_inst_len);
        defer gpa.free(use_counts);
        @memset(use_counts, 0);
        const sole_user = try gpa.alloc(InstId, orig_inst_len);
        defer gpa.free(sole_user);
        @memset(sole_user, .none);
        {
            const UseCtx = struct {
                counts: []u32,
                users: []InstId,
                cur_user: InstId = .none,
                fn visit(c: *@This(), ref: InstId) error{}!void {
                    if (ref != .none and ref.index() < c.counts.len) {
                        c.counts[ref.index()] +|= 1;
                        c.users[ref.index()] = c.cur_user;
                    }
                }
            };
            var uctx: UseCtx = .{ .counts = use_counts, .users = sole_user };
            for (func.blocks.items) |*blk| {
                for (blk.insts.items) |iid| {
                    uctx.cur_user = iid;
                    func.forEachOperand(func.instConst(iid), &uctx, error{}, UseCtx.visit) catch unreachable;
                }
            }
        }

        const orig_param_count = func.blockConst(header).params.items.len;
        var added_in_loop: usize = 0;

        for (0..orig_param_count) |pidx| {
            if (added_in_loop >= max_sr_this_loop) break;
            if (func.blockConst(header).params.items.len >= max_hdr_this_loop) break;
            const iv = func.blockConst(header).params.items[pidx];
            const iv_ty = func.instConst(iv).ty;
            if (iv_ty != .i64 and iv_ty != .i32) continue;
            const mask: u64 = if (iv_ty == .i64) std.math.maxInt(u64) else std.math.maxInt(u32);

            const pre_args_r = uniqueEdgeArgs(func, pre_tid, header) orelse break;
            const latch_args_r = uniqueEdgeArgs(func, latch_tid, header) orelse break;
            if (pre_args_r.len != func.blockConst(header).params.items.len or
                latch_args_r.len != func.blockConst(header).params.items.len) break;

            const init_id: InstId = @fromBackingInt(func.extra.items[pre_args_r.start + pidx]);
            const init_inst = func.instConst(init_id);
            if (init_inst.ty != iv_ty) continue;
            const init_const_opt: ?u64 = if (init_inst.op == .iconst) init_inst.data.imm64 & mask else null;

            const iv_next_id: InstId = @fromBackingInt(func.extra.items[latch_args_r.start + pidx]);
            const next_inst = func.instConst(iv_next_id);
            if (next_inst.ty != iv_ty) continue;
            if (!isBlockInLoop(cfg, next_inst.block, lid)) continue;
            const step_c: u64 = blk_step: {
                if (next_inst.op == .add) {
                    const step_id = if (next_inst.data.bin.a == iv)
                        next_inst.data.bin.b
                    else if (next_inst.data.bin.b == iv)
                        next_inst.data.bin.a
                    else
                        continue;
                    const si = func.instConst(step_id);
                    if (si.op != .iconst) continue;
                    break :blk_step si.data.imm64 & mask;
                } else if (next_inst.op == .sub and next_inst.data.bin.a == iv) {
                    const si = func.instConst(next_inst.data.bin.b);
                    if (si.op != .iconst) continue;
                    break :blk_step (0 -% si.data.imm64) & mask;
                } else continue;
            };
            if (step_c == 0) continue;

            // Collect unique non-trivial `mul(iv, const_c)` (or `add(mul(iv, const_c), inv_offset)`)
            // directly inside `lid`. When the loop has a cold call, only reduce unconditionally-
            // executed (`dominates(bid, latch)`) hot `mul`s so cold-path `mul`s never add pressure.
            const Cand = struct {
                mul_id: InstId,
                mul_c: u64,
                inv_add_id: InstId = .none,
                inv_offset: InstId = .none,
            };
            var cands: [MAX_SR_PER_LOOP]Cand = undefined;
            var n_cands: usize = 0;

            for (cfg.rpo) |bid| {
                if (cfg.block_loop[bid.index()] != lid) continue;
                if (loop_has_cold_call and !cfg.dominates(bid, latch)) continue;
                for (func.blockConst(bid).insts.items) |iid| {
                    const inst = func.instConst(iid);
                    if (inst.op != .mul or inst.ty != iv_ty) continue;
                    const c_id = if (inst.data.bin.a == iv)
                        inst.data.bin.b
                    else if (inst.data.bin.b == iv)
                        inst.data.bin.a
                    else
                        continue;
                    const ci = func.instConst(c_id);
                    if (ci.op != .iconst) continue;
                    const mc = ci.data.imm64 & mask;
                    if (isTrivialMulConst(mc)) continue;

                    // Check if this `mul` is single-use inside `add(mul, inv)` where `inv`
                    // dominates `preheader` (e.g. `i *% 13 +% round` in `runHashmapChurn`).
                    var inv_add_id: InstId = .none;
                    var inv_offset: InstId = .none;
                    if (iid.index() < orig_inst_len and use_counts[iid.index()] == 1) {
                        const uid = sole_user[iid.index()];
                        if (uid != .none) {
                            const uinst = func.instConst(uid);
                            if (uinst.op == .add and uinst.ty == iv_ty and
                                uinst.block != .none and cfg.block_loop[uinst.block.index()] == lid and
                                (!loop_has_cold_call or cfg.dominates(uinst.block, latch)))
                            {
                                const other = if (uinst.data.bin.a == iid)
                                    uinst.data.bin.b
                                else if (uinst.data.bin.b == iid)
                                    uinst.data.bin.a
                                else
                                    InstId.none;
                                if (other != .none and other != iid) {
                                    const obb = func.instConst(other).block;
                                    if (obb != .none and cfg.dominates(obb, preheader)) {
                                        inv_add_id = uid;
                                        inv_offset = other;
                                    }
                                }
                            }
                        }
                    }

                    // Deduplicate candidates for the same `(iv, mc)`:
                    // - If a bare `mul(iv, mc)` (`inv_offset == .none`) already exists, skip any
                    //   further bare or fused candidate for `mc` (the single bare IV replaces all
                    //   `mul(iv, mc)` in `lid`, avoiding a second IV reg AND preventing double-delete!).
                    // - If an earlier fused candidate `(mc, prev_inv)` exists and we now encounter a
                    //   bare `mul(iv, mc)`, upgrade that earlier candidate in-place to bare so one IV
                    //   covers both safely.
                    var handled = false;
                    for (cands[0..n_cands]) |*prev| {
                        if (prev.mul_c == mc) {
                            if (prev.inv_offset == .none) {
                                handled = true;
                                break;
                            } else if (inv_offset == .none) {
                                prev.* = .{ .mul_id = iid, .mul_c = mc };
                                handled = true;
                                break;
                            } else if (prev.inv_offset == inv_offset) {
                                handled = true;
                                break;
                            }
                        }
                    }
                    if (handled) continue;
                    if (added_in_loop + n_cands >= max_sr_this_loop) break;
                    if (func.blockConst(header).params.items.len + n_cands >= max_hdr_this_loop) break;
                    cands[n_cands] = .{
                        .mul_id = iid,
                        .mul_c = mc,
                        .inv_add_id = inv_add_id,
                        .inv_offset = inv_offset,
                    };
                    n_cands += 1;
                }
            }

            for (cands[0..n_cands]) |cand| {
                // Skip if an earlier candidate already removed this instruction.
                if (func.instConst(cand.mul_id).block == .none) continue;
                if (cand.inv_add_id != .none and func.instConst(cand.inv_add_id).block == .none) continue;
                const step_sr = (step_c *% cand.mul_c) & mask;

                // Materialize `init_sr = init *% K (+% inv_offset)` in `preheader`, folding
                // to a single `iconst` whenever operands are constant.
                const init_sr_id: InstId = blk_init: {
                    const inv_const_opt: ?u64 = if (cand.inv_offset != .none and func.instConst(cand.inv_offset).op == .iconst)
                        func.instConst(cand.inv_offset).data.imm64 & mask
                    else
                        null;
                    if (init_const_opt) |init_c| {
                        const base_init = (init_c *% cand.mul_c) & mask;
                        if (cand.inv_offset == .none) {
                            break :blk_init try insertIconstBeforeTerm(gpa, func, preheader, iv_ty, base_init);
                        } else if (inv_const_opt) |inv_c| {
                            break :blk_init try insertIconstBeforeTerm(gpa, func, preheader, iv_ty, (base_init +% inv_c) & mask);
                        } else if (base_init == 0) {
                            // `0 *% K +% inv == inv` — zero instructions needed in preheader!
                            break :blk_init cand.inv_offset;
                        } else {
                            const c_base = try insertIconstBeforeTerm(gpa, func, preheader, iv_ty, base_init);
                            break :blk_init try insertBinBeforeTerm(gpa, func, preheader, .add, iv_ty, c_base, cand.inv_offset);
                        }
                    } else {
                        const c_k = try insertIconstBeforeTerm(gpa, func, preheader, iv_ty, cand.mul_c);
                        const mul_init = try insertBinBeforeTerm(gpa, func, preheader, .mul, iv_ty, init_id, c_k);
                        if (cand.inv_offset == .none) {
                            break :blk_init mul_init;
                        } else {
                            break :blk_init try insertBinBeforeTerm(gpa, func, preheader, .add, iv_ty, mul_init, cand.inv_offset);
                        }
                    }
                };

                // Place `c_step_sr` in `preheader` so large 64-bit step constants materialize
                // once before the loop instead of `movabs` on every backedge iteration.
                const c_step_sr = try insertIconstBeforeTerm(gpa, func, preheader, iv_ty, step_sr);
                const sr_iv = try func.addBlockParam(gpa, header, iv_ty);

                const latch_blk = func.blockPtr(latch);
                const latch_term_idx = latch_blk.insts.items.len - 1;
                const sr_next = try func.appendInst(gpa, latch, .add, iv_ty, .{ .bin = .{ .a = sr_iv, .b = c_step_sr } });
                // Move `sr_next` immediately before `latch_tid` (which `appendInst` placed after).
                _ = func.blockPtr(latch).insts.pop();
                try func.blockPtr(latch).insts.insert(gpa, latch_term_idx, sr_next);

                const cur_pre_r = uniqueEdgeArgs(func, pre_tid, header).?;
                try setEdgeArgs(gpa, func, pre_tid, header, cur_pre_r, init_sr_id);
                const cur_latch_r = uniqueEdgeArgs(func, latch_tid, header).?;
                try setEdgeArgs(gpa, func, latch_tid, header, cur_latch_r, sr_next);

                if (cand.inv_add_id != .none) {
                    // Replace the fused `add(mul(iv, K), inv)` with `sr_iv` and delete both
                    // `inv_add_id` and its sole-use `cand.mul_id`.
                    const repl = try gpa.alloc(InstId, func.insts.items.len);
                    defer gpa.free(repl);
                    @memset(repl, .none);
                    repl[cand.inv_add_id.index()] = sr_iv;
                    for (func.blocks.items) |*blk| {
                        for (blk.insts.items) |iid| {
                            simplify_cfg.rewriteOperands(func, iid, repl);
                        }
                    }
                    for ([_]InstId{ cand.inv_add_id, cand.mul_id }) |rm_id| {
                        const rm_bid = func.instConst(rm_id).block;
                        if (rm_bid == .none) continue;
                        const rm_blk = func.blockPtr(rm_bid);
                        for (rm_blk.insts.items, 0..) |mi, k| {
                            if (mi == rm_id) {
                                _ = rm_blk.insts.orderedRemove(k);
                                func.instPtr(rm_id).block = .none;
                                break;
                            }
                        }
                    }
                } else {
                    // Replace ALL matching bare `mul(iv, cand.mul_c)` directly in `lid` with `sr_iv`
                    // and delete them from their blocks in one pass.
                    var dup_muls: std.ArrayListUnmanaged(InstId) = .empty;
                    defer dup_muls.deinit(gpa);
                    for (cfg.rpo) |bid| {
                        if (cfg.block_loop[bid.index()] != lid) continue;
                        if (loop_has_cold_call and !cfg.dominates(bid, latch)) continue;
                        for (func.blockConst(bid).insts.items) |iid| {
                            const inst = func.instConst(iid);
                            if (inst.op != .mul or inst.ty != iv_ty) continue;
                            const c_id = if (inst.data.bin.a == iv)
                                inst.data.bin.b
                            else if (inst.data.bin.b == iv)
                                inst.data.bin.a
                            else
                                continue;
                            const ci = func.instConst(c_id);
                            if (ci.op != .iconst) continue;
                            if ((ci.data.imm64 & mask) != cand.mul_c) continue;
                            try dup_muls.append(gpa, iid);
                        }
                    }
                    const repl = try gpa.alloc(InstId, func.insts.items.len);
                    defer gpa.free(repl);
                    @memset(repl, .none);
                    for (dup_muls.items) |mid| {
                        repl[mid.index()] = sr_iv;
                    }
                    for (func.blocks.items) |*blk| {
                        for (blk.insts.items) |iid| {
                            simplify_cfg.rewriteOperands(func, iid, repl);
                        }
                    }
                    for (dup_muls.items) |mid| {
                        const mblk = func.blockPtr(func.instConst(mid).block);
                        for (mblk.insts.items, 0..) |mi, k| {
                            if (mi == mid) {
                                _ = mblk.insts.orderedRemove(k);
                                func.instPtr(mid).block = .none;
                                break;
                            }
                        }
                    }
                }

                added_in_loop += 1;
                total_reduced += 1;
            }
        }
    }

    return total_reduced;
}

/// Returns the unique edge argument range from `term_id` targeting `target`, or `null`
/// if `term_id` does not jump to `target` uniquely (e.g. `br_table` or both arms of `br_if`).
fn uniqueEdgeArgs(func: *const Func, term_id: InstId, target: BlockId) ?ir.ExtraRange {
    const term = func.instConst(term_id);
    return switch (term.op) {
        .jmp => if (term.data.jmp.target == target) term.data.jmp.args else null,
        .br_if => blk: {
            const br = func.getBrIf(term.data.br_if.payload);
            if (br.then_bb == target and br.else_bb != target) break :blk br.then_args;
            if (br.else_bb == target and br.then_bb != target) break :blk br.else_args;
            break :blk null;
        },
        else => null,
    };
}

/// Returns true iff `cond_id` in `pre_bb` is an unsigned `<` comparison proving
/// `start_arg <u end_ref` along the edge entering `loop_bb` (handling both `.ptr`
/// and `ptr_to_int` representations and swapped `.ugt` / inverted `else` senses).
fn preheaderProvesStartLtEnd(
    func: *const Func,
    pre_bb: BlockId,
    loop_bb: BlockId,
    start_arg: InstId,
    end_ref: InstId,
    end_ptr_opt: ?InstId,
) bool {
    const pre_term_id = func.blockConst(pre_bb).terminator() orelse return false;
    const pre_term = func.instConst(pre_term_id);
    if (pre_term.op != .br_if) return false;
    const br = func.getBrIf(pre_term.data.br_if.payload);
    if (br.then_bb == br.else_bb) return false;
    const take_then = if (br.then_bb == loop_bb)
        true
    else if (br.else_bb == loop_bb)
        false
    else
        return false;

    const ci = func.instConst(pre_term.data.br_if.cond);
    if (ci.op != .icmp) return false;
    const eff = if (take_then) ci.data.icmp.cond else ci.data.icmp.cond.invert();
    const lhs, const rhs = switch (eff) {
        .ult => .{ ci.data.icmp.a, ci.data.icmp.b },
        .ugt => .{ ci.data.icmp.b, ci.data.icmp.a },
        else => return false,
    };
    const ptr_int_ty = func.target.ptrIntType();
    const lhs_ty = func.instConst(lhs).ty;
    if (lhs_ty != .ptr and lhs_ty != ptr_int_ty) return false;

    const matchesRef = struct {
        fn f(fn_p: *const Func, cand: InstId, target: InstId, target_ptr: ?InstId) bool {
            if (cand == target) return true;
            if (target_ptr) |tp| {
                if (cand == tp) return true;
            }
            const c_inst = fn_p.instConst(cand);
            if (c_inst.op == .ptr_to_int) {
                if (c_inst.data.un.a == target) return true;
                if (target_ptr) |tp| {
                    if (c_inst.data.un.a == tp) return true;
                }
            }
            const t_inst = fn_p.instConst(target);
            if (t_inst.op == .ptr_to_int and cand == t_inst.data.un.a) return true;
            return false;
        }
    }.f;

    return matchesRef(func, lhs, start_arg, null) and matchesRef(func, rhs, end_ref, end_ptr_opt);
}

/// Recognizes canonical single-block pointer-strided zero-fill loops (such as PostgreSQL's
/// `palloc0` / `MemSetAligned` loop after `rotateLoops`):
///
/// ```
/// L(p):
///   store(p, 0, off=0)                 // stride in {1, 2, 4, 8}, non-volatile, non-atomic
///   p_next = ptr_add(p, stride)        // (or add(p, stride) for ptr_int_type)
///   br_if(p_next <u end, L(p_next), exit(exit_args))
/// ```
///
/// and replaces the loop body in-place with a single `.memset(p, 0, nbytes)` + `jmp exit`,
/// letting x86_64 lower it to fast `rep stosq` / small vector stores instead of a scalar loop.
///
/// Soundness invariants:
/// 1. Zero escaping SSA definitions (neither `p`, `p_next`, nor any other inst in `L` is used
///    outside `L` or in `exit_args`).
/// 2. Only ONE side-effecting instruction in `L` (the `.store`); zero `.load`s or calls inside
///    `L`, and `end` is loop-invariant (defined outside `L`), ruling out pointer/bound aliasing.
/// 3. Exact `do-while` byte count: when `start <u end`, writes
///    `(((end - start - 1) & ~(stride - 1)) + stride)` bytes (handles unaligned `end - start`
///    exact to the last store, e.g. `13B` with `stride = 8` -> `16B`!); when `start >=u end`
///    on an unguarded `do-while` entry, selects `stride` bytes (never underflows `end - start`).
///    Guarded `while` loops whose preheader already proved `start <u end` skip the `select`
///    and skip `L` completely when `start >=u end` (`0` writes).
pub fn recognizeZeroFillLoops(gpa: Allocator, func: *Func, cfg: *const Cfg) Allocator.Error!u32 {
    const num_blocks = func.blocks.items.len;
    if (num_blocks < 2) return 0;

    const ptr_int_ty = func.target.ptrIntType();
    const ptr_mask: u64 = if (func.target.ptr_bits == 64) std.math.maxInt(u64) else std.math.maxInt(u32);

    // Precompute which SSA values are referenced outside their defining block (O(N)).
    const used_outside = try gpa.alloc(bool, func.insts.items.len);
    defer gpa.free(used_outside);
    @memset(used_outside, false);
    for (func.blocks.items, 0..) |*blk, bi| {
        if (cfg.rpo_index[bi] == std.math.maxInt(u32)) continue;
        for (blk.insts.items) |iid| {
            const inst = func.instConst(iid);
            const Marker = struct {
                f: *const Func,
                use_bi: usize,
                out: []bool,
                fn visit(s: *@This(), ref: InstId) error{}!void {
                    const def_bb = s.f.instConst(ref).block;
                    if (def_bb != .none and def_bb.index() != s.use_bi) {
                        s.out[ref.index()] = true;
                    }
                }
            };
            var m: Marker = .{ .f = func, .use_bi = bi, .out = used_outside };
            func.forEachOperand(inst, &m, error{}, Marker.visit) catch unreachable;
        }
    }

    var folded: u32 = 0;
    for (1..num_blocks) |bi| {
        if (cfg.rpo_index[bi] == std.math.maxInt(u32)) continue;
        const loop_bb = BlockId.fromIndex(@intCast(bi));
        const blk = func.blockConst(loop_bb);
        if (blk.params.items.len != 1) continue;
        if (blk.insts.items.len < 3) continue;

        const p = blk.params.items[0];
        const p_ty = func.instConst(p).ty;
        if (p_ty != .ptr and p_ty != ptr_int_ty) continue;
        if (used_outside[p.index()]) continue;

        const term_id = blk.terminator() orelse continue;
        const term = func.instConst(term_id);
        if (term.op != .br_if) continue;
        const br = func.getBrIf(term.data.br_if.payload);
        if (br.then_bb == br.else_bb) continue;
        const back_on_then = if (br.then_bb == loop_bb)
            true
        else if (br.else_bb == loop_bb)
            false
        else
            continue;

        const back_args = if (back_on_then) br.then_args else br.else_args;
        const exit_bb = if (back_on_then) br.else_bb else br.then_bb;
        const exit_args = if (back_on_then) br.else_args else br.then_args;
        if (back_args.len != 1) continue;
        const p_next = func.extraInsts(back_args)[0];

        // Ensure NO exit edge arg references any SSA value defined inside `loop_bb`.
        var exit_uses_local = false;
        for (func.extraInsts(exit_args)) |earg| {
            if (func.instConst(earg).block == loop_bb) {
                exit_uses_local = true;
                break;
            }
        }
        if (exit_uses_local) continue;

        // Verify loop body contains EXACTLY one `.store` and all other non-terminator
        // instructions are pure and strictly local to `loop_bb`.
        var store_id: InstId = .none;
        var body_ok = true;
        for (blk.insts.items[0 .. blk.insts.items.len - 1]) |iid| {
            if (used_outside[iid.index()]) {
                body_ok = false;
                break;
            }
            const inst = func.instConst(iid);
            if (inst.op == .store) {
                if (store_id != .none) {
                    body_ok = false;
                    break;
                }
                store_id = iid;
            } else if (!inst.op.isPure()) {
                // Reject side-effecting, potentially trapping (`float_to_int_{s,u}`, div/rem),
                // and barrier (`tls_addr`, atomics, fences) ops so they are never silently deleted.
                body_ok = false;
                break;
            }
        }
        if (!body_ok or store_id == .none) continue;

        // Validate the single zero store: `store(p, 0, off=0)`, non-volatile, non-atomic,
        // generic address space, `stride == store_bytes in {1, 2, 4, 8}`.
        const st = func.instConst(store_id).data.store;
        if (st.off != 0) continue;
        if (st.flags.is_volatile or st.flags.is_atomic or st.flags.addr_space != .generic) continue;
        const store_ptr_ok = if (p_ty == .ptr)
            st.ptr == p
        else blk_sp: {
            const spi = func.instConst(st.ptr);
            break :blk_sp spi.op == .int_to_ptr and spi.data.un.a == p;
        };
        if (!store_ptr_ok) continue;

        const val_inst = func.instConst(st.val);
        const is_zero_val = (val_inst.op == .iconst or val_inst.op == .fconst) and val_inst.data.imm64 == 0;
        if (!is_zero_val) continue;
        const store_bytes = val_inst.ty.byteSize(func.target);
        if (store_bytes != 1 and store_bytes != 2 and store_bytes != 4 and store_bytes != 8) continue;

        // Validate induction update: `p_next = ptr_add(p, stride)` or `add(p, stride)`.
        const p_next_inst = func.instConst(p_next);
        if (p_next_inst.block != loop_bb) continue;
        const step_ok = blk_step: {
            if (p_ty == .ptr) {
                if (p_next_inst.op != .ptr_add or p_next_inst.data.bin.a != p) break :blk_step false;
                const sb = func.instConst(p_next_inst.data.bin.b);
                break :blk_step sb.op == .iconst and (sb.data.imm64 & ptr_mask) == store_bytes;
            } else {
                if (p_next_inst.op != .add) break :blk_step false;
                const other = if (p_next_inst.data.bin.a == p)
                    p_next_inst.data.bin.b
                else if (p_next_inst.data.bin.b == p)
                    p_next_inst.data.bin.a
                else
                    break :blk_step false;
                const sb = func.instConst(other);
                break :blk_step sb.op == .iconst and (sb.data.imm64 & ptr_mask) == store_bytes;
            }
        };
        if (!step_ok) continue;

        // Validate loop-continue condition: `p_next <u end` (strict unsigned less-than).
        const cond_inst = func.instConst(term.data.br_if.cond);
        if (cond_inst.op != .icmp) continue;
        const eff_cond = if (back_on_then) cond_inst.data.icmp.cond else cond_inst.data.icmp.cond.invert();
        const cmp_lhs, const cmp_rhs = switch (eff_cond) {
            .ult => .{ cond_inst.data.icmp.a, cond_inst.data.icmp.b },
            .ugt => .{ cond_inst.data.icmp.b, cond_inst.data.icmp.a },
            else => continue,
        };
        const cmp_ty = func.instConst(cmp_lhs).ty;
        if (cmp_ty != .ptr and cmp_ty != ptr_int_ty) continue;

        const lhs_is_pnext = cmp_lhs == p_next or
            (func.instConst(cmp_lhs).op == .ptr_to_int and func.instConst(cmp_lhs).data.un.a == p_next);
        if (!lhs_is_pnext) continue;

        // Resolve loop-invariant `end` operand defined strictly outside `loop_bb`.
        var end_inv: InstId = .none;
        var end_ptr_opt: ?InstId = null;
        const rhs_inst = func.instConst(cmp_rhs);
        if (rhs_inst.block != loop_bb) {
            end_inv = cmp_rhs;
            if (rhs_inst.ty == .ptr) {
                end_ptr_opt = cmp_rhs;
            } else if (rhs_inst.op == .ptr_to_int and func.instConst(rhs_inst.data.un.a).block != loop_bb) {
                end_ptr_opt = rhs_inst.data.un.a;
            }
        } else if (rhs_inst.op == .ptr_to_int and func.instConst(rhs_inst.data.un.a).block != loop_bb) {
            end_inv = rhs_inst.data.un.a;
            end_ptr_opt = rhs_inst.data.un.a;
        } else {
            continue;
        }

        // Inspect non-backedge predecessors: require >= 1; check if a unique preheader
        // already guards `start <u end` (avoiding the unguarded `select` on `while` loops).
        var pre_bb: BlockId = .none;
        var non_self_preds: u32 = 0;
        for (cfg.preds(loop_bb)) |pred| {
            if (pred == loop_bb) continue;
            pre_bb = pred;
            non_self_preds += 1;
        }
        if (non_self_preds == 0) continue;

        var preheader_proves_lt = false;
        var direct_len: ?InstId = null;
        if (non_self_preds == 1) {
            const pre_term_id = func.blockConst(pre_bb).terminator();
            if (pre_term_id) |ptid| {
                if (uniqueEdgeArgs(func, ptid, loop_bb)) |pre_args| {
                    if (pre_args.len == 1) {
                        const start_arg = func.extraInsts(pre_args)[0];
                        preheader_proves_lt = preheaderProvesStartLtEnd(
                            func,
                            pre_bb,
                            loop_bb,
                            start_arg,
                            end_inv,
                            end_ptr_opt,
                        );
                        // When `end_ptr == ptr_add(start_arg, len)`, modular subtraction
                        // `ptr_to_int(end_ptr) -% ptr_to_int(start_arg)` is identically `len`.
                        if (end_ptr_opt) |ep| {
                            const epi = func.instConst(ep);
                            if (epi.op == .ptr_add and epi.data.bin.a == start_arg) {
                                const len_id = epi.data.bin.b;
                                const len_i = func.instConst(len_id);
                                if (len_i.block != loop_bb and len_i.ty == ptr_int_ty) {
                                    direct_len = len_id;
                                }
                            }
                        }
                    }
                }
            }
        }

        // Rewrite `loop_bb` in-place: detach old body instructions, keep `loop_bb.params[0] = p`,
        // compute exact byte count, emit `.memset(dst, 0, nbytes, flags)`, and `jmp exit_bb(exit_args)`.
        const st_flags = st.flags;
        const mut_blk = func.blockPtr(loop_bb);
        for (mut_blk.insts.items) |old_iid| {
            func.instPtr(old_iid).block = .none;
        }
        mut_blk.insts.clearRetainingCapacity();

        const dst_ptr: InstId = if (p_ty == .ptr)
            p
        else
            try func.appendInst(gpa, loop_bb, .int_to_ptr, .ptr, .{ .un = .{ .a = p } });

        const u_start: InstId = if (!preheader_proves_lt or direct_len == null)
            (if (p_ty == .ptr)
                try func.appendInst(gpa, loop_bb, .ptr_to_int, ptr_int_ty, .{ .un = .{ .a = p } })
            else
                p)
        else
            .none;

        const u_end: InstId = if (!preheader_proves_lt or direct_len == null)
            (if (func.instConst(end_inv).ty == ptr_int_ty)
                end_inv
            else
                try func.appendInst(gpa, loop_bb, .ptr_to_int, ptr_int_ty, .{ .un = .{ .a = end_inv } }))
        else
            .none;

        const diff: InstId = if (direct_len) |dl|
            dl
        else
            try func.appendInst(gpa, loop_bb, .sub, ptr_int_ty, .{ .bin = .{ .a = u_end, .b = u_start } });

        const stride_u64: u64 = store_bytes;
        var c_stride: InstId = .none;
        const nbytes_lt: InstId = if (store_bytes == 1) diff else blk_align: {
            const c1 = try func.addIconst(gpa, loop_bb, ptr_int_ty, 1);
            const diff_m1 = try func.appendInst(gpa, loop_bb, .sub, ptr_int_ty, .{ .bin = .{ .a = diff, .b = c1 } });
            const c_mask = try func.addIconst(gpa, loop_bb, ptr_int_ty, (~(stride_u64 - 1)) & ptr_mask);
            const aligned_m1 = try func.appendInst(gpa, loop_bb, .bit_and, ptr_int_ty, .{ .bin = .{ .a = diff_m1, .b = c_mask } });
            c_stride = try func.addIconst(gpa, loop_bb, ptr_int_ty, stride_u64);
            break :blk_align try func.appendInst(gpa, loop_bb, .add, ptr_int_ty, .{ .bin = .{ .a = aligned_m1, .b = c_stride } });
        };

        const nbytes: InstId = if (preheader_proves_lt) nbytes_lt else blk_sel: {
            const is_lt = try func.appendInst(gpa, loop_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = u_start, .b = u_end } });
            const cs = if (c_stride != .none) c_stride else try func.addIconst(gpa, loop_bb, ptr_int_ty, stride_u64);
            break :blk_sel try func.appendInst(gpa, loop_bb, .select, ptr_int_ty, .{ .select = .{ .cond = is_lt, .t = nbytes_lt, .f = cs } });
        };

        const zero_u8 = try func.addIconst(gpa, loop_bb, .i8, 0);
        _ = try func.appendInst(gpa, loop_bb, .memset, .void, .{ .mem_op = .{
            .dst = dst_ptr,
            .src_or_byte = zero_u8,
            .len = nbytes,
            .flags = st_flags,
        } });
        _ = try func.appendInst(gpa, loop_bb, .jmp, .void, .{ .jmp = .{
            .target = exit_bb,
            .args = exit_args,
        } });
        folded += 1;
    }

    return folded;
}
