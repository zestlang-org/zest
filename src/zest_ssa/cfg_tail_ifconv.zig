//! Target-independent if-conversion, self-tail-recursion elimination, constant
//! byte-equality lowering, and identical return/block tail-merging for ZestSSA.
//!
//! Extracted from `simplify_cfg.zig`, which re-exports `eliminateSelfTailRecursion`
//! and `lowerConstEqlBytesCalls` and invokes the remaining passes inside `run`.

const std = @import("std");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;

const ir = @import("ir.zig");
const simplify_cfg = @import("simplify_cfg.zig");

const Func = ir.Func;
const InstId = ir.InstId;
const BlockId = ir.BlockId;
const ScalarType = ir.ScalarType;
const ExtraRange = ir.ExtraRange;
const Stats = simplify_cfg.Stats;
const computeUseCounts = simplify_cfg.computeUseCounts;
const rewriteOperands = simplify_cfg.rewriteOperands;

fn isCheapSpeculatableOp(op: ir.Opcode) bool {
    return op.traits().cheap_speculatable;
}

fn isCmovSelectableType(ty: ScalarType) bool {
    return switch (ty) {
        .i1, .i8, .i16, .i32, .i64, .ptr => true,
        else => false,
    };
}

/// Returns true iff `.select` of `ty` is natively legal on BOTH x86_64 (`select_gp`/`select_fp`)
/// and AArch64 (`csel`/`fcsel`). Excludes `.i128`, `.v128`, `.v256`, and `.void`.
fn isSameTargetSelectType(ty: ScalarType) bool {
    return switch (ty) {
        .i1, .i8, .i16, .i32, .i64, .ptr, .f32, .f64 => true,
        else => false,
    };
}

/// Checks whether `arm_bb` is a small pure straight-line block (`0..6` total body
/// instructions with `<= 4` non-constant cheap side-effect-free ops) with 0 block params
/// ending in `jmp join_bb(...)`, where every non-local operand of `arm_bb`'s instructions
/// and `jmp` args is defined in a block present in `dom_chain` (guaranteed to dominate
/// `pred_bb`).
///
/// Counting non-constant ALU ops separately from free `.iconst`/`.fconst` materializations
/// lets compact branchless clamping diamonds (e.g. `if (a & ~M) (~a >> 31) & M else a`)
/// if-convert cleanly into straight-line `select`s and unlock downstream vectorization.
fn isPureIfConvArm(
    func: *const Func,
    arm_bb: BlockId,
    inst_block: []const BlockId,
    dom_chain: []const BlockId,
) ?struct { target: BlockId, args: ExtraRange, body_len: usize, alu_cost: usize } {
    const blk = func.blockConst(arm_bb);
    if (blk.params.items.len != 0) return null;
    if (blk.insts.items.len == 0 or blk.insts.items.len > 7) return null;
    const term_id = blk.insts.items[blk.insts.items.len - 1];
    const term = func.instConst(term_id);
    if (term.op != .jmp) return null;
    const body = blk.insts.items[0 .. blk.insts.items.len - 1];

    const inDomOrArm = struct {
        fn ok(id: InstId, arm: BlockId, ib: []const BlockId, chain: []const BlockId) bool {
            if (id == .none or id.index() >= ib.len) return false;
            const b = ib[id.index()];
            if (b == arm) return true;
            for (chain) |d| {
                if (b == d) return true;
            }
            return false;
        }
    }.ok;

    var alu_cost: usize = 0;
    for (body) |iid| {
        const inst = func.instConst(iid);
        if (!isCheapSpeculatableOp(inst.op)) return null;
        if (!isCmovSelectableType(inst.ty)) return null;
        if (inst.op == .icmp and !isCmovSelectableType(func.instConst(inst.data.icmp.a).ty)) return null;
        if (inst.op != .iconst and inst.op != .fconst) {
            alu_cost += 1;
            if (alu_cost > 4) return null;
        }
        const CheckCb = struct {
            arm: BlockId,
            ib: []const BlockId,
            chain: []const BlockId,
            valid: bool = true,
            fn visit(self: *@This(), used: InstId) error{}!void {
                if (!inDomOrArm(used, self.arm, self.ib, self.chain)) self.valid = false;
            }
        };
        var cb: CheckCb = .{ .arm = arm_bb, .ib = inst_block, .chain = dom_chain };
        func.forEachOperand(inst, &cb, error{}, CheckCb.visit) catch unreachable;
        if (!cb.valid) return null;
    }

    for (func.extraInsts(term.data.jmp.args)) |arg_id| {
        if (!inDomOrArm(arg_id, arm_bb, inst_block, dom_chain)) return null;
    }

    return .{
        .target = term.data.jmp.target,
        .args = term.data.jmp.args,
        .body_len = body.len,
        .alu_cost = alu_cost,
    };
}

/// Summary of a single-store diamond arm eligible for same-address store-diamond sinking.
const StoreIfConvArm = struct {
    target: BlockId,
    args: ExtraRange,
    store_id: InstId,
    store_ptr: InstId,
    store_off: i32,
    store_val: InstId,
    store_val_ty: ScalarType,
    store_flags: ir.MemFlags,
    pure_len: usize,
    alu_cost: usize,
};

/// Checks whether `arm_bb` is a small straight-line block with 0 block params ending in
/// `jmp join_bb(...)` that executes **exact one** non-volatile, non-atomic `.store` to a
/// base pointer dominating `pred_bb` (`dom_chain`), plus `0..9` pure cheap speculatable
/// instructions (`<= 5` non-constant ALU ops) and ZERO other memory or side-effecting ops.
///
/// Why: When BOTH arms of a diamond unconditionally write to the exact same `(ptr, off, ty, addr_space)`,
/// evaluating both pure values in `pred_bb`, selecting the stored value with `.select`, and
/// emitting a single unconditional `.store` is 100% fault- and race-equivalent — never
/// speculating a store on a path that would not have written that address.
fn isStoreIfConvArm(
    func: *const Func,
    arm_bb: BlockId,
    inst_block: []const BlockId,
    dom_chain: []const BlockId,
) ?StoreIfConvArm {
    const blk = func.blockConst(arm_bb);
    if (blk.params.items.len != 0) return null;
    // At least 1 store + 1 jmp; at most 9 pure insts + 1 store + 1 jmp.
    if (blk.insts.items.len < 2 or blk.insts.items.len > 11) return null;
    const term_id = blk.insts.items[blk.insts.items.len - 1];
    const term = func.instConst(term_id);
    if (term.op != .jmp) return null;
    const body = blk.insts.items[0 .. blk.insts.items.len - 1];

    const inDom = struct {
        fn ok(id: InstId, ib: []const BlockId, chain: []const BlockId) bool {
            if (id == .none or id.index() >= ib.len) return false;
            const b = ib[id.index()];
            for (chain) |d| {
                if (b == d) return true;
            }
            return false;
        }
    }.ok;

    const inDomOrArm = struct {
        fn ok(id: InstId, arm: BlockId, ib: []const BlockId, chain: []const BlockId) bool {
            if (id == .none or id.index() >= ib.len) return false;
            const b = ib[id.index()];
            if (b == arm) return true;
            for (chain) |d| {
                if (b == d) return true;
            }
            return false;
        }
    }.ok;

    var found_store: ?InstId = null;
    var alu_cost: usize = 0;
    for (body) |iid| {
        const inst = func.instConst(iid);
        if (inst.op == .store) {
            if (found_store != null) return null; // >1 store in arm
            const st = inst.data.store;
            if (st.flags.is_volatile or st.flags.is_atomic) return null;
            if (!inDom(st.ptr, inst_block, dom_chain)) return null;
            if (!inDomOrArm(st.val, arm_bb, inst_block, dom_chain)) return null;
            const val_ty = func.instConst(st.val).ty;
            if (!isSameTargetSelectType(val_ty)) return null;
            found_store = iid;
            continue;
        }
        if (!isCheapSpeculatableOp(inst.op) and inst.op != .fconst) return null;
        if (!isSameTargetSelectType(inst.ty)) return null;
        if (inst.op == .icmp and !isCmovSelectableType(func.instConst(inst.data.icmp.a).ty)) return null;
        if (inst.op != .iconst and inst.op != .fconst) {
            alu_cost += 1;
            if (alu_cost > 5) return null;
        }
        const CheckCb = struct {
            arm: BlockId,
            ib: []const BlockId,
            chain: []const BlockId,
            valid: bool = true,
            fn visit(self: *@This(), used: InstId) error{}!void {
                if (!inDomOrArm(used, self.arm, self.ib, self.chain)) self.valid = false;
            }
        };
        var cb: CheckCb = .{ .arm = arm_bb, .ib = inst_block, .chain = dom_chain };
        func.forEachOperand(inst, &cb, error{}, CheckCb.visit) catch unreachable;
        if (!cb.valid) return null;
    }

    const store_id = found_store orelse return null;
    for (func.extraInsts(term.data.jmp.args)) |arg_id| {
        if (!inDomOrArm(arg_id, arm_bb, inst_block, dom_chain)) return null;
    }

    const st = func.instConst(store_id).data.store;
    return .{
        .target = term.data.jmp.target,
        .args = term.data.jmp.args,
        .store_id = store_id,
        .store_ptr = st.ptr,
        .store_off = st.off,
        .store_val = st.val,
        .store_val_ty = func.instConst(st.val).ty,
        .store_flags = st.flags,
        .pure_len = body.len - 1,
        .alu_cost = alu_cost,
    };
}

/// Clones every pure instruction in `arm_bb` (skipping `store_id` and terminator) into
/// `pred_bb` immediately before `pred_bb`'s terminator, returning the remapped stored value
/// and populating `out_args` with remapped `jmp` arguments.
fn cloneStoreArmBeforeTerm(
    gpa: Allocator,
    func: *Func,
    pred_bb: BlockId,
    arm_bb: BlockId,
    store_id: InstId,
    store_val: InstId,
    arm_args: ExtraRange,
    out_args: *std.ArrayListUnmanaged(InstId),
) Allocator.Error!InstId {
    const body_len = func.blockConst(arm_bb).insts.items.len - 1;
    var orig_ids: [10]InstId = undefined;
    var cloned_ids: [10]InstId = undefined;
    var mapped_count: usize = 0;

    const LocalMap = struct {
        orig: []const InstId,
        cloned: []const InstId,
        fn map(m: @This(), id: InstId) InstId {
            for (m.orig, m.cloned) |oi, ci| {
                if (id == oi) return ci;
            }
            return id;
        }
    };

    for (0..body_len) |i| {
        const old_id = func.blockConst(arm_bb).insts.items[i];
        if (old_id == store_id) continue;
        orig_ids[mapped_count] = old_id;
        const old_inst = func.instConst(old_id).*;
        const new_id = InstId.fromIndex(@intCast(func.insts.items.len));
        var new_inst = old_inst;
        new_inst.block = pred_bb;
        func.remapOperands(&new_inst, LocalMap{ .orig = orig_ids[0..mapped_count], .cloned = cloned_ids[0..mapped_count] }, LocalMap.map);

        try func.insts.append(gpa, new_inst);
        cloned_ids[mapped_count] = new_id;
        mapped_count += 1;
        const p_insts = &func.blockPtr(pred_bb).insts;
        try p_insts.insert(gpa, p_insts.items.len - 1, new_id);
    }

    const mapper: LocalMap = .{ .orig = orig_ids[0..mapped_count], .cloned = cloned_ids[0..mapped_count] };
    out_args.clearRetainingCapacity();
    const raw_args = func.extraInsts(arm_args);
    try out_args.ensureTotalCapacity(gpa, raw_args.len);
    for (raw_args) |arg_id| {
        out_args.appendAssumeCapacity(mapper.map(arg_id));
    }
    return mapper.map(store_val);
}

/// Clones `arm_bb`'s `0..6` pure body instructions into `pred_bb` immediately before
/// `pred_bb`'s terminator and returns the remapped `jmp` args in `out_args`.
fn clonePureArmBeforeTerm(
    gpa: Allocator,
    func: *Func,
    pred_bb: BlockId,
    arm_bb: BlockId,
    arm_args: ExtraRange,
    out_args: *std.ArrayListUnmanaged(InstId),
) Allocator.Error!void {
    const body_len = func.blockConst(arm_bb).insts.items.len - 1;
    var orig_ids: [6]InstId = undefined;
    var cloned_ids: [6]InstId = undefined;

    for (0..body_len) |i| {
        const old_id = func.blockConst(arm_bb).insts.items[i];
        orig_ids[i] = old_id;
        const old_inst = func.instConst(old_id).*;
        const new_id = InstId.fromIndex(@intCast(func.insts.items.len));
        var new_inst = old_inst;
        new_inst.block = pred_bb;

        const LocalMap = struct {
            orig: []const InstId,
            cloned: []const InstId,
            fn map(m: @This(), id: InstId) InstId {
                for (m.orig, m.cloned) |oi, ci| {
                    if (id == oi) return ci;
                }
                return id;
            }
        };
        func.remapOperands(&new_inst, LocalMap{ .orig = orig_ids[0..i], .cloned = cloned_ids[0..i] }, LocalMap.map);

        try func.insts.append(gpa, new_inst);
        cloned_ids[i] = new_id;
        // Insert before `pred_bb`'s terminator.
        const p_insts = &func.blockPtr(pred_bb).insts;
        try p_insts.insert(gpa, p_insts.items.len - 1, new_id);
    }

    out_args.clearRetainingCapacity();
    const raw_args = func.extraInsts(arm_args);
    try out_args.ensureTotalCapacity(gpa, raw_args.len);
    for (raw_args) |arg_id| {
        var mapped = arg_id;
        for (orig_ids[0..body_len], cloned_ids[0..body_len]) |oi, ci| {
            if (arg_id == oi) {
                mapped = ci;
                break;
            }
        }
        out_args.appendAssumeCapacity(mapped);
    }
}

/// If-converts same-target branches (`br_if c, T(a), T(b)`), small pure diamonds
/// (`br_if c, T, F -> join`), and pure triangles (`br_if c, A, join` / `br_if c, join, A`)
/// with 1..2 differing selectable args into straight-line `select` instructions (which lower
/// to branchless `cmovCC` on x86_64 and `csel`/`fcsel` on AArch64).
pub fn ifConvertPureBranches(gpa: Allocator, func: *Func, stats: *Stats) Allocator.Error!bool {
    const num_blocks = func.blocks.items.len;
    if (num_blocks == 0) return false;

    // Build predecessor count + unique predecessor per block (for dominance chain).
    const pred_count = try gpa.alloc(u32, num_blocks);
    defer gpa.free(pred_count);
    @memset(pred_count, 0);
    const unique_pred = try gpa.alloc(BlockId, num_blocks);
    defer gpa.free(unique_pred);
    @memset(unique_pred, .none);
    // Implicit function-entry predecessor into bb0.
    pred_count[0] = 1;

    for (func.blocks.items, 0..) |*blk, bi| {
        if (blk.insts.items.len == 0) continue;
        const bid = BlockId.fromIndex(@intCast(bi));
        const term = func.instConst(blk.insts.items[blk.insts.items.len - 1]);
        switch (term.op) {
            .jmp => {
                const ti = term.data.jmp.target.index();
                pred_count[ti] += 1;
                unique_pred[ti] = bid;
            },
            .br_if => {
                const br = func.getBrIf(term.data.br_if.payload);
                pred_count[br.then_bb.index()] += 1;
                unique_pred[br.then_bb.index()] = bid;
                pred_count[br.else_bb.index()] += 1;
                unique_pred[br.else_bb.index()] = bid;
            },
            .br_table => {
                const view = func.getBrTable(term.data.br_table.payload);
                pred_count[view.default_bb.index()] += 1;
                unique_pred[view.default_bb.index()] = bid;
                for (0..view.case_count) |ci| {
                    const c = view.caseAt(func, @intCast(ci));
                    pred_count[c.target.index()] += 1;
                    unique_pred[c.target.index()] = bid;
                }
            },
            else => {},
        }
    }

    // Build `inst -> defining block` table for dominance verification.
    const inst_block = try gpa.alloc(BlockId, func.insts.items.len);
    defer gpa.free(inst_block);
    @memset(inst_block, .none);
    for (func.blocks.items, 0..) |*blk, bi| {
        const bid = BlockId.fromIndex(@intCast(bi));
        for (blk.params.items) |pid| inst_block[pid.index()] = bid;
        for (blk.insts.items) |iid| inst_block[iid.index()] = bid;
    }

    var t_args_buf: std.ArrayListUnmanaged(InstId) = .empty;
    defer t_args_buf.deinit(gpa);
    var f_args_buf: std.ArrayListUnmanaged(InstId) = .empty;
    defer f_args_buf.deinit(gpa);
    var merged_args: std.ArrayListUnmanaged(InstId) = .empty;
    defer merged_args.deinit(gpa);

    var changed = false;

    for (0..num_blocks) |bi| {
        const bid = BlockId.fromIndex(@intCast(bi));
        const blk_insts = func.blockConst(bid).insts.items;
        if (blk_insts.len == 0) continue;
        const term_id = blk_insts[blk_insts.len - 1];
        const term = func.instConst(term_id);
        if (term.op != .br_if) continue;

        const cond_id = term.data.br_if.cond;
        const br = func.getBrIf(term.data.br_if.payload);
        const then_bb = br.then_bb;
        const else_bb = br.else_bb;

        // Case 0: Same-target `br_if cond, target(then_args), target(else_args)` (e.g.
        // `lo = if (table[mid] < key) mid else lo;` in branchless binary search).
        //
        // Why: Both arms already target the same join block with zero side effects; keeping
        // a conditional branch forces unpredictable 50/50 branch mispredicts AND prevents
        // `mergeLinearBlocks` from fusing the join block into the loop body.
        // How: When 0 args differ, collapse straight to `jmp target(then_args)`. When 1..2
        // args differ and every differing param type is legal for `.select` on both x86_64
        // and AArch64, emit `.select` before the terminator and rewrite to `jmp target(...)`.
        if (then_bb == else_bb) {
            const target_params = func.blockConst(then_bb).params.items;
            const t_raw = func.extraInsts(br.then_args);
            const f_raw = func.extraInsts(br.else_args);
            if (t_raw.len == f_raw.len and t_raw.len == target_params.len) {
                var diff_count: usize = 0;
                var ok_types = true;
                for (t_raw, f_raw, target_params) |tv, fv, jp| {
                    if (tv != fv) {
                        diff_count += 1;
                        if (!isSameTargetSelectType(func.instConst(jp).ty)) {
                            ok_types = false;
                            break;
                        }
                    }
                }
                if (diff_count == 0) {
                    const mut_t = func.instPtr(term_id);
                    mut_t.op = .jmp;
                    mut_t.data = .{ .jmp = .{ .target = then_bb, .args = br.then_args } };
                    if (pred_count[then_bb.index()] > 1) pred_count[then_bb.index()] -= 1;
                    stats.if_converted += 1;
                    changed = true;
                    continue;
                }
                if (ok_types and diff_count <= 2) {
                    // Snapshot `t_raw` / `f_raw` before mutating `func.insts`/`func.extra`.
                    t_args_buf.clearRetainingCapacity();
                    try t_args_buf.appendSlice(gpa, t_raw);
                    f_args_buf.clearRetainingCapacity();
                    try f_args_buf.appendSlice(gpa, f_raw);
                    merged_args.clearRetainingCapacity();
                    for (t_args_buf.items, f_args_buf.items, target_params) |tv, fv, jp| {
                        if (tv == fv) {
                            try merged_args.append(gpa, tv);
                        } else {
                            const sel_ty = func.instConst(jp).ty;
                            const sel_id = InstId.fromIndex(@intCast(func.insts.items.len));
                            try func.insts.append(gpa, .{
                                .op = .select,
                                .ty = sel_ty,
                                .block = bid,
                                .data = .{ .select = .{ .cond = cond_id, .t = tv, .f = fv } },
                            });
                            const p_insts = &func.blockPtr(bid).insts;
                            try p_insts.insert(gpa, p_insts.items.len - 1, sel_id);
                            try merged_args.append(gpa, sel_id);
                        }
                    }
                    const new_args = try func.addInstList(gpa, merged_args.items);
                    const mut_t = func.instPtr(term_id);
                    mut_t.op = .jmp;
                    mut_t.data = .{ .jmp = .{ .target = then_bb, .args = new_args } };
                    if (pred_count[then_bb.index()] > 1) pred_count[then_bb.index()] -= 1;
                    stats.if_converted += 1;
                    changed = true;
                    continue;
                }
            }
            continue;
        }
        if (num_blocks < 3 or then_bb == bid or else_bb == bid) continue;

        // Collect guaranteed-dominating block chain for `bid`:
        // `{bid, single-pred ancestors..., bb0}`.
        var dom_chain: [8]BlockId = undefined;
        var dom_len: usize = 0;
        var cur = bid;
        while (dom_len < 7) {
            dom_chain[dom_len] = cur;
            dom_len += 1;
            if (cur.index() == 0) break;
            if (pred_count[cur.index()] != 1) break;
            const p = unique_pred[cur.index()];
            if (p == .none) break;
            var seen = false;
            for (dom_chain[0..dom_len]) |d| {
                if (d == p) {
                    seen = true;
                    break;
                }
            }
            if (seen) break;
            cur = p;
        }
        // Entry block bb0 dominates every reachable block.
        var has_bb0 = false;
        for (dom_chain[0..dom_len]) |d| {
            if (d.index() == 0) has_bb0 = true;
        }
        if (!has_bb0 and dom_len < 8) {
            dom_chain[dom_len] = BlockId.fromIndex(0);
            dom_len += 1;
        }
        const dom_slice = dom_chain[0..dom_len];

        // Case 1: Pure Diamond (`then_bb` and `else_bb` both pure 0..3 insts -> same `join_bb`).
        if (br.then_args.len == 0 and br.else_args.len == 0 and
            pred_count[then_bb.index()] == 1 and pred_count[else_bb.index()] == 1)
        {
            if (isPureIfConvArm(func, then_bb, inst_block, dom_slice)) |ta| {
                if (isPureIfConvArm(func, else_bb, inst_block, dom_slice)) |fa| {
                    if (ta.target == fa.target and ta.target != then_bb and ta.target != else_bb and
                        ta.args.len == fa.args.len and ta.args.len > 0 and ta.alu_cost + fa.alu_cost <= 5)
                    {
                        const join_params = func.blockConst(ta.target).params.items;
                        var diff_count: usize = 0;
                        var ok_types = true;
                        const t_raw = func.extraInsts(ta.args);
                        const f_raw = func.extraInsts(fa.args);
                        for (t_raw, f_raw, join_params) |tv, fv, jp| {
                            if (tv != fv) {
                                diff_count += 1;
                                if (!isCmovSelectableType(func.instConst(jp).ty)) {
                                    ok_types = false;
                                    break;
                                }
                            }
                        }
                        if (ok_types and diff_count >= 1 and diff_count <= 2) {
                            try clonePureArmBeforeTerm(gpa, func, bid, then_bb, ta.args, &t_args_buf);
                            try clonePureArmBeforeTerm(gpa, func, bid, else_bb, fa.args, &f_args_buf);
                            merged_args.clearRetainingCapacity();
                            for (t_args_buf.items, f_args_buf.items, join_params) |tv, fv, jp| {
                                if (tv == fv) {
                                    try merged_args.append(gpa, tv);
                                } else {
                                    const sel_ty = func.instConst(jp).ty;
                                    const sel_id = InstId.fromIndex(@intCast(func.insts.items.len));
                                    try func.insts.append(gpa, .{
                                        .op = .select,
                                        .ty = sel_ty,
                                        .block = bid,
                                        .data = .{ .select = .{ .cond = cond_id, .t = tv, .f = fv } },
                                    });
                                    const p_insts = &func.blockPtr(bid).insts;
                                    try p_insts.insert(gpa, p_insts.items.len - 1, sel_id);
                                    try merged_args.append(gpa, sel_id);
                                }
                            }
                            const new_args = try func.addInstList(gpa, merged_args.items);
                            const mut_t = func.instPtr(term_id);
                            mut_t.op = .jmp;
                            mut_t.data = .{ .jmp = .{ .target = ta.target, .args = new_args } };
                            stats.if_converted += 1;
                            changed = true;
                            continue;
                        }
                    }
                }
            }

            // Case 1b: Same-Address Store Diamond (`then_bb` and `else_bb` BOTH unconditionally
            // execute a single non-volatile, non-atomic `.store` to the identical `(ptr, off, ty, addr_space)`
            // -> evaluate pure arm values in `bid`, `select` stored value, emit ONE unconditional `.store`).
            if (isStoreIfConvArm(func, then_bb, inst_block, dom_slice)) |ts| {
                if (isStoreIfConvArm(func, else_bb, inst_block, dom_slice)) |fs| {
                    if (ts.target == fs.target and ts.target != then_bb and ts.target != else_bb and
                        ts.store_ptr == fs.store_ptr and ts.store_off == fs.store_off and
                        ts.store_val_ty == fs.store_val_ty and
                        ts.store_flags.addr_space == fs.store_flags.addr_space and
                        ts.args.len == fs.args.len and ts.alu_cost + fs.alu_cost <= 7)
                    {
                        const join_params = func.blockConst(ts.target).params.items;
                        var diff_count: usize = 0;
                        var ok_types = ts.args.len == join_params.len;
                        if (ok_types) {
                            const t_raw = func.extraInsts(ts.args);
                            const f_raw = func.extraInsts(fs.args);
                            for (t_raw, f_raw, join_params) |tv, fv, jp| {
                                if (tv != fv) {
                                    diff_count += 1;
                                    if (!isSameTargetSelectType(func.instConst(jp).ty)) {
                                        ok_types = false;
                                        break;
                                    }
                                }
                            }
                        }
                        if (ok_types and diff_count <= 2) {
                            const then_val = try cloneStoreArmBeforeTerm(gpa, func, bid, then_bb, ts.store_id, ts.store_val, ts.args, &t_args_buf);
                            const else_val = try cloneStoreArmBeforeTerm(gpa, func, bid, else_bb, fs.store_id, fs.store_val, fs.args, &f_args_buf);

                            const merged_val: InstId = if (then_val == else_val) then_val else blk: {
                                const sel_id = InstId.fromIndex(@intCast(func.insts.items.len));
                                try func.insts.append(gpa, .{
                                    .op = .select,
                                    .ty = ts.store_val_ty,
                                    .block = bid,
                                    .data = .{ .select = .{ .cond = cond_id, .t = then_val, .f = else_val } },
                                });
                                const p_insts = &func.blockPtr(bid).insts;
                                try p_insts.insert(gpa, p_insts.items.len - 1, sel_id);
                                break :blk sel_id;
                            };

                            var merged_flags = ts.store_flags;
                            merged_flags.align_log2 = @min(ts.store_flags.align_log2, fs.store_flags.align_log2);
                            const new_store_id = InstId.fromIndex(@intCast(func.insts.items.len));
                            try func.insts.append(gpa, .{
                                .op = .store,
                                .ty = .void,
                                .block = bid,
                                .data = .{ .store = .{
                                    .ptr = ts.store_ptr,
                                    .val = merged_val,
                                    .off = ts.store_off,
                                    .flags = merged_flags,
                                } },
                            });
                            {
                                const p_insts = &func.blockPtr(bid).insts;
                                try p_insts.insert(gpa, p_insts.items.len - 1, new_store_id);
                            }

                            merged_args.clearRetainingCapacity();
                            for (t_args_buf.items, f_args_buf.items, join_params) |tv, fv, jp| {
                                if (tv == fv) {
                                    try merged_args.append(gpa, tv);
                                } else {
                                    const sel_ty = func.instConst(jp).ty;
                                    const sel_id = InstId.fromIndex(@intCast(func.insts.items.len));
                                    try func.insts.append(gpa, .{
                                        .op = .select,
                                        .ty = sel_ty,
                                        .block = bid,
                                        .data = .{ .select = .{ .cond = cond_id, .t = tv, .f = fv } },
                                    });
                                    const p_insts = &func.blockPtr(bid).insts;
                                    try p_insts.insert(gpa, p_insts.items.len - 1, sel_id);
                                    try merged_args.append(gpa, sel_id);
                                }
                            }
                            const new_args = try func.addInstList(gpa, merged_args.items);
                            const mut_t = func.instPtr(term_id);
                            mut_t.op = .jmp;
                            mut_t.data = .{ .jmp = .{ .target = ts.target, .args = new_args } };
                            stats.if_converted += 1;
                            changed = true;
                            continue;
                        }
                    }
                }
            }
        }

        // Case 2: Pure Triangle (`br_if c, arm_bb(), join_bb(other_args)` or swapped).
        inline for (.{ true, false }) |arm_is_then| {
            const arm_bb = if (arm_is_then) then_bb else else_bb;
            const join_bb = if (arm_is_then) else_bb else then_bb;
            const arm_edge_args = if (arm_is_then) br.then_args else br.else_args;
            const join_edge_args = if (arm_is_then) br.else_args else br.then_args;
            if (arm_edge_args.len == 0 and join_edge_args.len > 0) {
                if (isPureIfConvArm(func, arm_bb, inst_block, dom_slice)) |arm_info| {
                    if (arm_info.target == join_bb and arm_info.args.len == join_edge_args.len) {
                        const join_params = func.blockConst(join_bb).params.items;
                        const a_raw = func.extraInsts(arm_info.args);
                        const j_raw = func.extraInsts(join_edge_args);
                        var diff_count: usize = 0;
                        var ok_types = true;
                        for (a_raw, j_raw, join_params) |av, jv, jp| {
                            if (av != jv) {
                                diff_count += 1;
                                if (!isCmovSelectableType(func.instConst(jp).ty)) {
                                    ok_types = false;
                                    break;
                                }
                            }
                        }
                        if (ok_types and diff_count >= 1 and diff_count <= 2) {
                            // Copy `j_raw` before `func.insts`/`func.extra` mutates.
                            f_args_buf.clearRetainingCapacity();
                            try f_args_buf.appendSlice(gpa, j_raw);
                            try clonePureArmBeforeTerm(gpa, func, bid, arm_bb, arm_info.args, &t_args_buf);
                            merged_args.clearRetainingCapacity();
                            for (t_args_buf.items, f_args_buf.items, join_params) |av, jv, jp| {
                                if (av == jv) {
                                    try merged_args.append(gpa, av);
                                } else {
                                    const sel_ty = func.instConst(jp).ty;
                                    const sel_id = InstId.fromIndex(@intCast(func.insts.items.len));
                                    try func.insts.append(gpa, .{
                                        .op = .select,
                                        .ty = sel_ty,
                                        .block = bid,
                                        .data = .{ .select = .{
                                            .cond = cond_id,
                                            .t = if (arm_is_then) av else jv,
                                            .f = if (arm_is_then) jv else av,
                                        } },
                                    });
                                    const p_insts = &func.blockPtr(bid).insts;
                                    try p_insts.insert(gpa, p_insts.items.len - 1, sel_id);
                                    try merged_args.append(gpa, sel_id);
                                }
                            }
                            const new_args = try func.addInstList(gpa, merged_args.items);
                            const mut_t = func.instPtr(term_id);
                            mut_t.op = .jmp;
                            mut_t.data = .{ .jmp = .{ .target = join_bb, .args = new_args } };
                            stats.if_converted += 1;
                            changed = true;
                            break;
                        }
                    }
                }
            }
        }
    }

    return changed;
}

/// Returns true iff any live `.stack_addr` in `func` can escape to a callee, memory,
/// integer cast, or block parameter, making stack-slot reuse across self-tail-recursive
/// iterations unsound (e.g. passing `&local` down a recursive chain).
fn hasEscapingStackSlot(gpa: Allocator, func: *const Func) Allocator.Error!bool {
    var any_stack_addr = false;
    for (func.blocks.items) |*blk| {
        for (blk.insts.items) |iid| {
            const inst = func.instConst(iid);
            if (inst.op == .stack_addr) {
                const slot = func.slots.items[inst.data.slot_off.slot.index()];
                if (slot.escaped or slot.is_arg_area) return true;
                any_stack_addr = true;
            }
        }
    }
    if (!any_stack_addr) return false;

    const is_stack_ptr = try gpa.alloc(bool, func.insts.items.len);
    defer gpa.free(is_stack_ptr);
    @memset(is_stack_ptr, false);

    // Fixed-point propagate stack-pointer provenance through `ptr_add`/`bitcast`
    // and reject any use other than direct `.load`/`.store` address operand.
    var changed = true;
    while (changed) {
        changed = false;
        for (func.blocks.items) |*blk| {
            for (blk.insts.items) |iid| {
                const inst = func.instConst(iid);
                const idx = iid.index();
                switch (inst.op) {
                    .stack_addr => {
                        if (!is_stack_ptr[idx]) {
                            is_stack_ptr[idx] = true;
                            changed = true;
                        }
                    },
                    .ptr_add => {
                        if (is_stack_ptr[inst.data.bin.a.index()] and !is_stack_ptr[idx]) {
                            is_stack_ptr[idx] = true;
                            changed = true;
                        }
                    },
                    .bitcast => {
                        if (inst.ty == .ptr and is_stack_ptr[inst.data.un.a.index()] and !is_stack_ptr[idx]) {
                            is_stack_ptr[idx] = true;
                            changed = true;
                        }
                    },
                    else => {},
                }
            }
        }
    }

    const EscCheck = struct {
        is_sp: []const bool,
        escaped: bool = false,

        fn visit(self: *@This(), id: InstId) error{}!void {
            if (id != .none and id.index() < self.is_sp.len and self.is_sp[id.index()]) {
                self.escaped = true;
            }
        }
    };
    for (func.blocks.items) |*blk| {
        for (blk.insts.items) |iid| {
            const inst = func.instConst(iid);
            switch (inst.op) {
                .stack_addr, .load => {},
                .store => {
                    // Address operand `.ptr` is safe; storing the stack address itself as `.val` escapes!
                    if (is_stack_ptr[inst.data.store.val.index()]) return true;
                },
                .ptr_add => {
                    if (is_stack_ptr[inst.data.bin.b.index()]) return true;
                },
                .bitcast => {
                    if (inst.ty != .ptr and is_stack_ptr[inst.data.un.a.index()]) return true;
                },
                else => {
                    var chk: EscCheck = .{ .is_sp = is_stack_ptr };
                    func.forEachOperand(inst, &chk, error{}, EscCheck.visit) catch unreachable;
                    if (chk.escaped) return true;
                },
            }
        }
    }
    return false;
}

/// Self-Tail-Recursion Elimination (TRE): converts direct self-tail calls into an SSA
/// backedge jumping to a new loop header after the entry block.
///
/// Why: Recursive tree/list walkers (e.g. `expression_tree_walker_impl`) spend significant
/// time in `call`/`ret` + callee-saved push/pop traffic on linear chains (`T_OpExpr ->
/// T_List -> T_FuncExpr`). Turning direct self-tail calls into a loop backedge executes
/// zero `call`/`ret` and zero stack pushes per tail step, and lets `eliminateUniformBlockParams`
/// keep invariant parameters (`walker`, `context`) in fixed registers with zero backedge moves.
///
/// Soundness guards:
/// - Rejects functions with `.arg_addr` (incoming stack args), `.ret_addr`, `a64_sret`,
///   multi-value returns (`ret_types.len > 1`), or any escaping `.stack_addr` slot.
/// - Only transforms direct `.call` instructions tagged `flags.is_self_call == true`
///   (non-interposable, non-varargs, non-`sret`, zero outgoing stack args, not `.call_never_tail`)
///   whose argument count and types match entry block parameters 1-to-1 and whose result is
///   immediately returned via `.ret(call_id)` (or `.jmp` to a bare `ret(bp0)` / `ret()` block)
///   with zero other uses.
pub fn eliminateSelfTailRecursion(gpa: Allocator, func: *Func) Allocator.Error!u32 {
    if (func.blocks.items.len == 0) return 0;
    if (func.a64_sret or func.calls_returns_twice or func.ret_types.items.len > 1) return 0;

    // Fast pre-scan: 99%+ of functions have no `is_self_call` and pay zero allocation cost.
    var has_self_call = false;
    for (func.blocks.items) |*blk| {
        for (blk.insts.items) |iid| {
            const inst = func.instConst(iid);
            if (inst.op == .arg_addr or inst.op == .ret_addr) return 0;
            if (inst.op == .call and inst.data.call.flags.is_self_call) {
                has_self_call = true;
            }
        }
    }
    if (!has_self_call) return 0;
    if (try hasEscapingStackSlot(gpa, func)) return 0;

    const use_counts = try computeUseCounts(gpa, func);
    defer gpa.free(use_counts);

    // Strip any dead pure instructions sitting immediately before a block terminator
    // (e.g. a leftover `iconst 0` + `icmp_ne(call_res, 0)` after `foldConstantAndUnreachBranches`
    // and `foldIdentityCondReturns` peeled `br_if(icmp_ne(call_res, 0), ret_1, ret_0)` -> `ret call_res`).
    // Decrementing operand `use_counts` as each dead pure inst is removed restores `use_counts[call_res] == 1`
    // without requiring an extra GVN pass before TRE.
    const DecUses = struct {
        counts: []u32,
        fn visit(self: *@This(), id: InstId) error{}!void {
            if (id != .none and id.index() < self.counts.len and self.counts[id.index()] > 0) {
                self.counts[id.index()] -= 1;
            }
        }
    };
    var dec: DecUses = .{ .counts = use_counts };
    for (func.blocks.items) |*blk| {
        if (blk.insts.items.len < 2) continue;
        const term_id = blk.insts.items[blk.insts.items.len - 1];
        const term_op = func.instConst(term_id).op;
        if (term_op != .ret and term_op != .jmp) continue;
        while (blk.insts.items.len >= 2) {
            const prev_id = blk.insts.items[blk.insts.items.len - 2];
            const prev_i = func.instConst(prev_id);
            if (!prev_i.op.isPure() or use_counts[prev_id.index()] != 0) break;
            func.forEachOperand(prev_i, &dec, error{}, DecUses.visit) catch unreachable;
            func.instPtr(prev_id).block = .none;
            blk.insts.items[blk.insts.items.len - 2] = term_id;
            blk.insts.items.len -= 1;
        }
    }

    const entry_params = func.blocks.items[0].params.items;
    const expected_ret_ty: ScalarType = if (func.ret_types.items.len == 1) func.ret_types.items[0] else .void;

    var tail_sites: std.ArrayListUnmanaged(u32) = .empty;
    defer tail_sites.deinit(gpa);

    for (func.blocks.items, 0..) |*blk, bi| {
        if (blk.insts.items.len < 2) continue;
        const call_id = blk.insts.items[blk.insts.items.len - 2];
        const term_id = blk.insts.items[blk.insts.items.len - 1];
        const call_i = func.instConst(call_id);
        if (call_i.op != .call or !call_i.data.call.flags.is_self_call) continue;
        if (call_i.data.call.flags.is_a64_sret or call_i.data.call.sysv_varargs_fp_count != .none) continue;
        if (call_i.ty != expected_ret_ty) continue;

        const call_args = func.extraInsts(call_i.data.call.args);
        if (call_args.len != entry_params.len) continue;
        var types_ok = true;
        for (call_args, entry_params) |arg_id, ep_id| {
            if (func.instConst(arg_id).ty != func.instConst(ep_id).ty) {
                types_ok = false;
                break;
            }
        }
        if (!types_ok) continue;

        const expected_uses: u32 = if (expected_ret_ty == .void) 0 else 1;
        if (use_counts[call_id.index()] != expected_uses) continue;

        const term = func.instConst(term_id);
        const is_tail_ret: bool = switch (term.op) {
            .ret => blk_ret: {
                const rvals = func.extraInsts(term.data.ret.vals);
                if (expected_ret_ty == .void) {
                    break :blk_ret rvals.len == 0;
                } else {
                    break :blk_ret rvals.len == 1 and rvals[0] == call_id;
                }
            },
            .jmp => blk_jmp: {
                const tgt = term.data.jmp.target;
                if (tgt.index() == 0 or tgt.index() == bi) break :blk_jmp false;
                const tgt_blk = func.blockConst(tgt);
                if (tgt_blk.insts.items.len != 1) break :blk_jmp false;
                const tgt_term = func.instConst(tgt_blk.insts.items[0]);
                if (tgt_term.op != .ret) break :blk_jmp false;
                const rvals = func.extraInsts(tgt_term.data.ret.vals);
                const jargs = func.extraInsts(term.data.jmp.args);
                if (expected_ret_ty == .void) {
                    break :blk_jmp tgt_blk.params.items.len == 0 and jargs.len == 0 and rvals.len == 0;
                } else {
                    break :blk_jmp tgt_blk.params.items.len == 1 and
                        jargs.len == 1 and jargs[0] == call_id and
                        rvals.len == 1 and rvals[0] == tgt_blk.params.items[0];
                }
            },
            else => false,
        };
        if (is_tail_ret) {
            try tail_sites.append(gpa, @intCast(bi));
        }
    }

    if (tail_sites.items.len == 0) return 0;

    // Split `bb0`: keep entry parameters in `bb0` (`jmp loop_hdr(orig_params...)`), move all
    // original `bb0` instructions into `loop_hdr(hdr_params...)`, and rewrite every use of
    // `orig_params[i]` outside `bb0` to `hdr_params[i]`.
    const orig_params = try gpa.dupe(InstId, func.blocks.items[0].params.items);
    defer gpa.free(orig_params);

    const loop_hdr = try func.addBlock(gpa);
    const hdr_params = try gpa.alloc(InstId, orig_params.len);
    defer gpa.free(hdr_params);
    for (orig_params, 0..) |op_id, i| {
        hdr_params[i] = try func.addBlockParam(gpa, loop_hdr, func.instConst(op_id).ty);
    }

    const old_entry_insts = func.blocks.items[0].insts;
    func.blocks.items[0].insts = .empty;
    func.blocks.items[loop_hdr.index()].insts = old_entry_insts;
    func.blocks.items[loop_hdr.index()].is_cold = func.blocks.items[0].is_cold;
    func.blocks.items[0].is_cold = false;
    for (func.blocks.items[loop_hdr.index()].insts.items) |iid| {
        func.instPtr(iid).block = loop_hdr;
    }
    _ = try func.addJmp(gpa, BlockId.fromIndex(0), loop_hdr, orig_params);

    const remap = try gpa.alloc(InstId, func.insts.items.len);
    defer gpa.free(remap);
    @memset(remap, .none);
    for (orig_params, hdr_params) |op_id, hp_id| {
        remap[op_id.index()] = hp_id;
    }
    for (func.blocks.items[1..]) |*blk| {
        for (blk.insts.items) |iid| {
            rewriteOperands(func, iid, remap);
        }
    }

    // Rewrite every qualifying self-tail call + return into `jmp loop_hdr(call_args...)`.
    for (tail_sites.items) |orig_bi| {
        const actual_bb: BlockId = if (orig_bi == 0) loop_hdr else BlockId.fromIndex(orig_bi);
        const blk = func.blockPtr(actual_bb);
        const n = blk.insts.items.len;
        const call_id = blk.insts.items[n - 2];
        const term_id = blk.insts.items[n - 1];
        const call_args_range = func.instConst(call_id).data.call.args;

        func.instPtr(call_id).block = .none;
        const term_p = func.instPtr(term_id);
        term_p.op = .jmp;
        term_p.ty = .void;
        term_p.data = .{ .jmp = .{ .target = loop_hdr, .args = call_args_range } };
        blk.insts.items[n - 2] = term_id;
        blk.insts.items.len = n - 1;
    }

    return @intCast(tail_sites.items.len);
}

/// Lowers `std.mem.eqlBytes(p1, len1, p2, len2)` calls (tagged with `is_std_eql_bytes = true`
/// during AIR lowering) whose slice lengths have folded to constants after `mem2reg` +
/// `simplify_cfg` + `gvn`.
///
/// Why: `std.mem.sliceAsBytes` inserts a runtime `if (slice.len == 0)` diamond before calling
/// `mem.eqlBytes`, so `len1`/`len2` often start as `block_param`s during AIR lowering and only
/// become `iconst(N)` after the first `simplify_cfg` + `gvn` pass. Lowering `0 <= N <= 16`
/// (and mismatched constant lengths) here eliminates the out-of-line call, preserves UAV
/// relocations for `func_cache` soundness (no UAV bytes are read after `func_cache.computeKey`),
/// and unlocks leaf-frame elision and LICM in callers.
pub fn lowerConstEqlBytesCalls(gpa: Allocator, func: *Func) Allocator.Error!usize {
    var lowered: usize = 0;
    var replace: std.ArrayListUnmanaged(InstId) = .empty;
    defer replace.deinit(gpa);

    for (func.blocks.items, 0..) |*blk, bi| {
        if (blk.insts.items.len == 0) continue;
        const bid = BlockId.fromIndex(@intCast(bi));
        var pos: usize = 0;
        while (pos < blk.insts.items.len) {
            const cid = blk.insts.items[pos];
            const cinst = func.instConst(cid);
            if (cinst.op != .call or !cinst.data.call.flags.is_std_eql_bytes or cinst.ty != .i1) {
                pos += 1;
                continue;
            }
            const args = func.extraInsts(cinst.data.call.args);
            if (args.len != 4) {
                pos += 1;
                continue;
            }
            const len1_inst = func.instConst(args[1]);
            const len2_inst = func.instConst(args[3]);
            if (len1_inst.op != .iconst or len2_inst.op != .iconst) {
                pos += 1;
                continue;
            }
            const len1 = len1_inst.data.imm64;
            const len2 = len2_inst.data.imm64;
            if (len1 == len2 and len1 > 16) {
                pos += 1;
                continue;
            }

            const p1 = args[0];
            const p2 = args[2];
            const old_len = blk.insts.items.len;
            const eq_id: InstId = if (len1 != len2)
                try func.addIconst(gpa, bid, .i1, 0)
            else
                try ir.emitConstEqlBytes(func, gpa, bid, p1, p2, len1, null, null);

            // Re-fetch block pointer after `func` mutations and splice the newly appended
            // instructions directly into `pos` in place of the removed call.
            const mut_blk = func.blockPtr(bid);
            const new_count = mut_blk.insts.items.len - old_len;
            var tmp_buf: [16]InstId = undefined;
            std.debug.assert(new_count <= tmp_buf.len);
            @memcpy(tmp_buf[0..new_count], mut_blk.insts.items[old_len..]);
            mut_blk.insts.items.len = old_len;
            try mut_blk.insts.replaceRange(gpa, pos, 1, tmp_buf[0..new_count]);

            func.instPtr(cid).block = .none;
            if (replace.items.len < func.insts.items.len) {
                const start = replace.items.len;
                try replace.resize(gpa, func.insts.items.len);
                for (start..replace.items.len) |i| {
                    replace.items[i] = InstId.fromIndex(@intCast(i));
                }
            }
            replace.items[cid.index()] = eq_id;
            lowered += 1;
            pos += new_count;
        }
    }

    if (lowered > 0) {
        if (replace.items.len < func.insts.items.len) {
            const start = replace.items.len;
            try replace.resize(gpa, func.insts.items.len);
            for (start..replace.items.len) |i| {
                replace.items[i] = InstId.fromIndex(@intCast(i));
            }
        }
        for (func.blocks.items) |blk| {
            if (blk.insts.items.len == 0) continue;
            for (blk.insts.items) |iid| {
                rewriteOperands(func, iid, replace.items);
            }
        }
    }
    return lowered;
}

const TailRetKey = struct {
    kind: enum(u8) { void_ret, iconst, fconst, vzero },
    ty: ScalarType = .void,
    imm64: u64 = 0,
};

const TailRetInfo = struct {
    key: TailRetKey,
    /// True when the block's return value requires no external non-`bb0` definition
    /// (i.e. `ret void`, `ret` of a `bb0`-defined constant, or local `[const; ret const]`),
    /// so ANY predecessor in the function can safely jump to this block without violating SSA.
    self_contained: bool,
};

fn classifyTrivialRetBlock(func: *const Func, bb: BlockId) ?TailRetInfo {
    const blk = func.blockConst(bb);
    if (blk.params.items.len != 0) return null;
    if (blk.insts.items.len == 1) {
        const term = func.instConst(blk.insts.items[0]);
        if (term.op != .ret) return null;
        const vals = func.extraInsts(term.data.ret.vals);
        if (vals.len == 0) {
            return .{ .key = .{ .kind = .void_ret }, .self_contained = true };
        }
        if (vals.len == 1) {
            const vi = func.instConst(vals[0]);
            const sc = vi.block == BlockId.fromIndex(0);
            return switch (vi.op) {
                .iconst => .{ .key = .{ .kind = .iconst, .ty = vi.ty, .imm64 = vi.data.imm64 }, .self_contained = sc },
                .fconst => .{ .key = .{ .kind = .fconst, .ty = vi.ty, .imm64 = vi.data.imm64 }, .self_contained = sc },
                .vzero => .{ .key = .{ .kind = .vzero, .ty = vi.ty }, .self_contained = sc },
                else => null,
            };
        }
        return null;
    }
    if (blk.insts.items.len == 2) {
        const cid = blk.insts.items[0];
        const term = func.instConst(blk.insts.items[1]);
        if (term.op != .ret) return null;
        const vals = func.extraInsts(term.data.ret.vals);
        if (vals.len != 1 or vals[0] != cid) return null;
        const ci = func.instConst(cid);
        return switch (ci.op) {
            .iconst => .{ .key = .{ .kind = .iconst, .ty = ci.ty, .imm64 = ci.data.imm64 }, .self_contained = true },
            .fconst => .{ .key = .{ .kind = .fconst, .ty = ci.ty, .imm64 = ci.data.imm64 }, .self_contained = true },
            .vzero => .{ .key = .{ .kind = .vzero, .ty = ci.ty }, .self_contained = true },
            else => null,
        };
    }
    return null;
}

/// Tail-merges identical parameterless `ret void` or `ret <const>` blocks (e.g.
/// early-error `return 0` blocks in parsers/validators like `validateUtf8Count`)
/// into a single self-contained canonical return block, shrinking code size and
/// improving I-cache density.
///
/// Soundness: if the chosen canonical block referenced a constant defined in a
/// non-entry block (not `bb0`), a local clone of that constant is materialized
/// inside the canonical block before redirecting any predecessors, guaranteeing
/// strict SSA dominance regardless of which predecessors now branch to it.
pub fn tailMergeIdenticalReturnBlocks(gpa: Allocator, func: *Func, stats: *Stats) Allocator.Error!bool {
    const num_blocks = func.blocks.items.len;
    if (num_blocks <= 2) return false;

    const Group = struct {
        canon_bb: BlockId,
        self_contained: bool,
        count: u32,
    };

    var groups: std.AutoHashMapUnmanaged(TailRetKey, Group) = .empty;
    defer groups.deinit(gpa);

    const blk_keys = try gpa.alloc(?TailRetKey, num_blocks);
    defer gpa.free(blk_keys);
    @memset(blk_keys, null);

    var any_mergeable = false;
    for (1..num_blocks) |bi| {
        const bb = BlockId.fromIndex(@intCast(bi));
        const info = classifyTrivialRetBlock(func, bb) orelse continue;
        blk_keys[bi] = info.key;
        const gop = try groups.getOrPut(gpa, info.key);
        if (!gop.found_existing) {
            gop.value_ptr.* = .{
                .canon_bb = bb,
                .self_contained = info.self_contained,
                .count = 1,
            };
        } else {
            gop.value_ptr.count += 1;
            if (!gop.value_ptr.self_contained and info.self_contained) {
                gop.value_ptr.canon_bb = bb;
                gop.value_ptr.self_contained = true;
            }
            any_mergeable = true;
        }
    }
    if (!any_mergeable) return false;

    // Ensure every multi-block canonical target is self-contained before redirecting edges.
    var it = groups.iterator();
    while (it.next()) |entry| {
        if (entry.value_ptr.count < 2 or entry.value_ptr.self_contained) continue;
        const canon_bb = entry.value_ptr.canon_bb;
        const key = entry.key_ptr.*;
        const local_c: InstId = switch (key.kind) {
            .iconst => try func.addIconst(gpa, canon_bb, key.ty, key.imm64),
            .fconst => try func.appendInst(gpa, canon_bb, .fconst, key.ty, .{ .imm64 = key.imm64 }),
            .vzero => try func.appendInst(gpa, canon_bb, .vzero, key.ty, .{ .none = {} }),
            .void_ret => unreachable,
        };
        // Move `local_c` before the terminating `ret` and update `ret`'s operand to `local_c`.
        const cblk = func.blockPtr(canon_bb);
        const ret_id = cblk.insts.items[0];
        cblk.insts.items[0] = local_c;
        cblk.insts.items[1] = ret_id;
        const new_vals = try func.addInstList(gpa, &.{local_c});
        func.instPtr(ret_id).data.ret.vals = new_vals;
        entry.value_ptr.self_contained = true;
    }

    const redirect = try gpa.alloc(BlockId, num_blocks);
    defer gpa.free(redirect);
    @memset(redirect, .none);
    for (1..num_blocks) |bi| {
        const key = blk_keys[bi] orelse continue;
        const g = groups.get(key).?;
        if (g.count >= 2 and g.canon_bb.index() != bi) {
            redirect[bi] = g.canon_bb;
            // A merged canonical return block stays cold iff ALL merged inputs were cold;
            // merging a hot return into an earlier cold return must clear `is_cold` so hot
            // paths are never dragged into `.text.unlikely`.
            if (!func.blockConst(BlockId.fromIndex(@intCast(bi))).is_cold) {
                func.blockPtr(g.canon_bb).is_cold = false;
            }
        }
    }

    var changed = false;
    for (0..num_blocks) |bi| {
        const blk = func.blockConst(BlockId.fromIndex(@intCast(bi)));
        if (blk.insts.items.len == 0) continue;
        const term_id = blk.insts.items[blk.insts.items.len - 1];
        const term = func.instConst(term_id);
        switch (term.op) {
            .jmp => {
                const dst = redirect[term.data.jmp.target.index()];
                if (dst != .none) {
                    func.instPtr(term_id).data.jmp.target = dst;
                    stats.returns_merged += 1;
                    changed = true;
                }
            },
            .br_if => {
                const payload = term.data.br_if.payload;
                const br = func.getBrIf(payload);
                const then_dst = redirect[br.then_bb.index()];
                if (then_dst != .none) {
                    func.extra.items[payload + 0] = @backingInt(then_dst);
                    stats.returns_merged += 1;
                    changed = true;
                }
                const else_dst = redirect[br.else_bb.index()];
                if (else_dst != .none) {
                    func.extra.items[payload + 3] = @backingInt(else_dst);
                    stats.returns_merged += 1;
                    changed = true;
                }
            },
            .br_table => {
                const payload = term.data.br_table.payload;
                const view = func.getBrTable(payload);
                const def_dst = redirect[view.default_bb.index()];
                if (def_dst != .none) {
                    func.extra.items[payload + 0] = @backingInt(def_dst);
                    stats.returns_merged += 1;
                    changed = true;
                }
                for (0..view.case_count) |ci| {
                    const base = payload + 4 + ci * 7;
                    const c_bb: BlockId = @fromBackingInt(func.extra.items[base + 4]);
                    const c_dst = redirect[c_bb.index()];
                    if (c_dst != .none) {
                        func.extra.items[base + 4] = @backingInt(c_dst);
                        stats.returns_merged += 1;
                        changed = true;
                    }
                }
            },
            else => {},
        }
    }
    return changed;
}

/// Canonical operand identifier for alpha-equivalent intra-block structural comparison:
/// local SSA defs inside the candidate block are numbered by their instruction index `0..cur_idx-1`,
/// while external SSA operands keep their exact `InstId` (guaranteeing dominance invariance).
const CanonRef = struct {
    is_local: bool,
    id: u32,

    fn eql(a: CanonRef, b: CanonRef) bool {
        return a.is_local == b.is_local and a.id == b.id;
    }
};

fn canonRefForBlock(func: *const Func, bb: BlockId, cur_idx: usize, ref: InstId) ?CanonRef {
    if (ref == .none) return null;
    const inst = func.instConst(ref);
    if (inst.block == bb) {
        const items = func.blockConst(bb).insts.items[0..cur_idx];
        for (items, 0..) |iid, li| {
            if (iid == ref) return .{ .is_local = true, .id = @intCast(li) };
        }
        return null;
    }
    return .{ .is_local = false, .id = ref.index() };
}

fn hashCanonRef(h: *std.hash.Wyhash, func: *const Func, bb: BlockId, cur_idx: usize, ref: InstId) bool {
    const cr = canonRefForBlock(func, bb, cur_idx, ref) orelse return false;
    h.update(&.{@intFromBool(cr.is_local)});
    h.update(std.mem.asBytes(&cr.id));
    return true;
}

fn hashCanonInstRange(h: *std.hash.Wyhash, func: *const Func, bb: BlockId, cur_idx: usize, range: ExtraRange) bool {
    const slice = func.extraInsts(range);
    const n: u32 = @intCast(slice.len);
    h.update(std.mem.asBytes(&n));
    for (slice) |ref| {
        if (!hashCanonRef(h, func, bb, cur_idx, ref)) return false;
    }
    return true;
}

fn canonRefsEqual(func: *const Func, bb_a: BlockId, bb_b: BlockId, cur_idx: usize, ref_a: InstId, ref_b: InstId) bool {
    const ca = canonRefForBlock(func, bb_a, cur_idx, ref_a) orelse return false;
    const cb = canonRefForBlock(func, bb_b, cur_idx, ref_b) orelse return false;
    return ca.eql(cb);
}

fn canonInstRangesEqual(func: *const Func, bb_a: BlockId, bb_b: BlockId, cur_idx: usize, range_a: ExtraRange, range_b: ExtraRange) bool {
    const sa = func.extraInsts(range_a);
    const sb = func.extraInsts(range_b);
    if (sa.len != sb.len) return false;
    for (sa, sb) |ra, rb| {
        if (!canonRefsEqual(func, bb_a, bb_b, cur_idx, ra, rb)) return false;
    }
    return true;
}

/// Computes a 64-bit structural hash of a parameterless block `bb` up to intra-block SSA
/// alpha-renaming. Returns `null` for GPU/SIMT blocks (preserving barrier uniformity) or
/// blocks exceeding the size bound.
fn hashCanonicalBlock(func: *const Func, bb: BlockId) ?u64 {
    const blk = func.blockConst(bb);
    const n = blk.insts.items.len;
    if (blk.params.items.len != 0 or n == 0 or n > 48) return null;

    var h = std.hash.Wyhash.init(0x9e3779b97f4a7c15);
    const n32: u32 = @intCast(n);
    h.update(std.mem.asBytes(&n32));

    for (blk.insts.items, 0..) |iid, idx| {
        const inst = func.instConst(iid);
        h.update(&.{ @intFromEnum(inst.op), @intFromEnum(inst.ty) });
        switch (inst.op) {
            .block_param,
            .gpu_pack_f16x2,
            .gpu_pk_fma_f16,
            .gpu_builtin,
            .gpu_push_const,
            .gpu_shared_ptr,
            .gpu_barrier,
            .gpu_subgroup,
            .gpu_mma,
            .gpu_mma_extract,
            .gpu_cp_async,
            .gpu_cp_async_ctl,
            .gpu_ldmatrix,
            .gpu_ldmatrix_extract,
            .gpu_atomic,
            => return null,

            .undef, .ret_addr, .vzero, .compiler_barrier, .a64_isb, .trap, .unreach => {},

            .iconst, .fconst => {
                h.update(std.mem.asBytes(&inst.data.imm64));
            },
            .stack_addr => {
                const s_idx = @backingInt(inst.data.slot_off.slot);
                h.update(std.mem.asBytes(&s_idx));
                h.update(std.mem.asBytes(&inst.data.slot_off.off));
            },
            .arg_addr, .call_arg_addr => {
                h.update(std.mem.asBytes(&inst.data.param_index));
            },
            .sym_addr, .tls_addr => {
                h.update(&.{ @intFromEnum(inst.data.sym.kind), @intFromBool(inst.data.sym.is_extern) });
                h.update(std.mem.asBytes(&inst.data.sym.id));
            },
            .asm_barrier,
            .a64_xpaclri,
            .a64_capture_context,
            .a64_aesmc,
            .a64_aesimc,
            .clz,
            .ctz,
            .popcnt,
            .bswap,
            .bit_reverse,
            .neg,
            .bit_not,
            .fneg,
            .fabs,
            .fsqrt,
            .ffloor,
            .fceil,
            .ftrunc,
            .fround,
            .fround_even,
            .fexp,
            .vmovemask,
            .zext,
            .sext,
            .trunc,
            .bitcast,
            .int_to_float_s,
            .int_to_float_u,
            .float_to_int_s,
            .float_to_int_u,
            .float_cast,
            .f16_to_f32,
            .f32_to_f16,
            .float_to_f16,
            .ptr_to_int,
            .int_to_ptr,
            .call_ret2,
            => {
                if (!hashCanonRef(&h, func, bb, idx, inst.data.un.a)) return null;
            },
            .prefetch => {
                h.update(&.{ inst.data.prefetch.rw, inst.data.prefetch.locality, inst.data.prefetch.cache });
                if (!hashCanonRef(&h, func, bb, idx, inst.data.prefetch.ptr)) return null;
            },
            .vun => {
                h.update(&.{ @intFromEnum(inst.data.vun.op), @intFromEnum(inst.data.vun.elem) });
                if (!hashCanonRef(&h, func, bb, idx, inst.data.vun.a)) return null;
            },
            .valignr, .x86_pclmulqdq => {
                h.update(&.{inst.data.valignr.imm});
                if (!hashCanonRef(&h, func, bb, idx, inst.data.valignr.a)) return null;
                if (!hashCanonRef(&h, func, bb, idx, inst.data.valignr.b)) return null;
            },
            .x86_aes => {
                h.update(&.{ @intFromEnum(inst.data.x86_aes.op), inst.data.x86_aes.imm });
                if (!hashCanonRef(&h, func, bb, idx, inst.data.x86_aes.a)) return null;
                if (inst.data.x86_aes.b != .none and !hashCanonRef(&h, func, bb, idx, inst.data.x86_aes.b)) return null;
            },
            .x86_sha256 => {
                h.update(&.{@intFromEnum(inst.data.x86_sha256.op)});
                if (!hashCanonRef(&h, func, bb, idx, inst.data.x86_sha256.a)) return null;
                if (!hashCanonRef(&h, func, bb, idx, inst.data.x86_sha256.b)) return null;
                if (inst.data.x86_sha256.c != .none and !hashCanonRef(&h, func, bb, idx, inst.data.x86_sha256.c)) return null;
            },
            .a64_sha256su0,
            .a64_aese,
            .a64_aesd,
            .a64_pmull,
            .a64_pmull2,
            .a64_tbl,
            .a64_ext12,
            .add,
            .sub,
            .mul,
            .mul_hi_u,
            .mul_hi_s,
            .div_u,
            .div_s,
            .rem_u,
            .rem_s,
            .bit_and,
            .bit_or,
            .bit_xor,
            .shl,
            .shr_u,
            .shr_s,
            .rotl,
            .rotr,
            .ptr_add,
            .fadd,
            .fsub,
            .fmul,
            .fdiv,
            .fmin,
            .fmax,
            .vshufb,
            .x86_crc32,
            => {
                if (!hashCanonRef(&h, func, bb, idx, inst.data.bin.a)) return null;
                if (!hashCanonRef(&h, func, bb, idx, inst.data.bin.b)) return null;
            },
            .a64_sha256su1, .a64_sha256h, .a64_sha256h2, .fma => {
                if (!hashCanonRef(&h, func, bb, idx, inst.data.fma.a)) return null;
                if (!hashCanonRef(&h, func, bb, idx, inst.data.fma.b)) return null;
                if (!hashCanonRef(&h, func, bb, idx, inst.data.fma.c)) return null;
            },
            .a64_crc32 => {
                h.update(&.{@intFromBool(inst.data.crc32.castagnoli)});
                if (!hashCanonRef(&h, func, bb, idx, inst.data.crc32.a)) return null;
                if (!hashCanonRef(&h, func, bb, idx, inst.data.crc32.b)) return null;
            },
            .vdot => {
                h.update(&.{@intFromBool(inst.data.vdot.signed)});
                if (!hashCanonRef(&h, func, bb, idx, inst.data.vdot.a)) return null;
                if (!hashCanonRef(&h, func, bb, idx, inst.data.vdot.b)) return null;
                if (!hashCanonRef(&h, func, bb, idx, inst.data.vdot.acc)) return null;
            },
            .load => {
                const fl: u16 = @bitCast(inst.data.load.flags);
                h.update(std.mem.asBytes(&fl));
                h.update(std.mem.asBytes(&inst.data.load.off));
                if (!hashCanonRef(&h, func, bb, idx, inst.data.load.ptr)) return null;
            },
            .store => {
                const fl: u16 = @bitCast(inst.data.store.flags);
                h.update(std.mem.asBytes(&fl));
                h.update(std.mem.asBytes(&inst.data.store.off));
                if (!hashCanonRef(&h, func, bb, idx, inst.data.store.ptr)) return null;
                if (!hashCanonRef(&h, func, bb, idx, inst.data.store.val)) return null;
            },
            .memcpy, .memmove, .memset => {
                const fl: u16 = @bitCast(inst.data.mem_op.flags);
                h.update(std.mem.asBytes(&fl));
                if (!hashCanonRef(&h, func, bb, idx, inst.data.mem_op.dst)) return null;
                if (!hashCanonRef(&h, func, bb, idx, inst.data.mem_op.src_or_byte)) return null;
                if (!hashCanonRef(&h, func, bb, idx, inst.data.mem_op.len)) return null;
            },
            .vsplat => {
                h.update(&.{@intFromEnum(inst.data.vsplat.elem)});
                if (!hashCanonRef(&h, func, bb, idx, inst.data.vsplat.a)) return null;
            },
            .vbin => {
                h.update(&.{ @intFromEnum(inst.data.vbin.op), @intFromEnum(inst.data.vbin.elem) });
                if (!hashCanonRef(&h, func, bb, idx, inst.data.vbin.a)) return null;
                if (!hashCanonRef(&h, func, bb, idx, inst.data.vbin.b)) return null;
            },
            .vreduce => {
                h.update(&.{ @intFromEnum(inst.data.vred.op), @intFromEnum(inst.data.vred.elem) });
                if (!hashCanonRef(&h, func, bb, idx, inst.data.vred.a)) return null;
            },
            .vextract => {
                h.update(&.{ @intFromEnum(inst.data.vextract.elem), inst.data.vextract.lane });
                if (!hashCanonRef(&h, func, bb, idx, inst.data.vextract.a)) return null;
            },
            .vinsert => {
                h.update(&.{ @intFromEnum(inst.data.vinsert.elem), inst.data.vinsert.lane });
                if (!hashCanonRef(&h, func, bb, idx, inst.data.vinsert.vec)) return null;
                if (!hashCanonRef(&h, func, bb, idx, inst.data.vinsert.val)) return null;
            },
            .vshift_imm => {
                h.update(&.{ @intFromEnum(inst.data.vshift_imm.op), @intFromEnum(inst.data.vshift_imm.elem), inst.data.vshift_imm.amt });
                if (!hashCanonRef(&h, func, bb, idx, inst.data.vshift_imm.a)) return null;
            },
            .vshift => {
                h.update(&.{ @intFromEnum(inst.data.vshift.op), @intFromEnum(inst.data.vshift.elem), @intFromBool(inst.data.vshift.per_lane) });
                if (!hashCanonRef(&h, func, bb, idx, inst.data.vshift.a)) return null;
                if (!hashCanonRef(&h, func, bb, idx, inst.data.vshift.cnt)) return null;
            },
            .vload_ext => {
                const fl: u16 = @bitCast(inst.data.vload_ext.flags);
                h.update(&.{ @intFromEnum(inst.data.vload_ext.src_elem), @intFromEnum(inst.data.vload_ext.dst_elem), @intFromBool(inst.data.vload_ext.signed) });
                h.update(std.mem.asBytes(&fl));
                h.update(std.mem.asBytes(&inst.data.vload_ext.off));
                if (!hashCanonRef(&h, func, bb, idx, inst.data.vload_ext.ptr)) return null;
            },
            .vstore_trunc => {
                const fl: u16 = @bitCast(inst.data.vstore_trunc.flags);
                h.update(&.{ @intFromEnum(inst.data.vstore_trunc.src_elem), @intFromEnum(inst.data.vstore_trunc.dst_elem) });
                h.update(std.mem.asBytes(&fl));
                h.update(std.mem.asBytes(&inst.data.vstore_trunc.off));
                if (!hashCanonRef(&h, func, bb, idx, inst.data.vstore_trunc.ptr)) return null;
                if (!hashCanonRef(&h, func, bb, idx, inst.data.vstore_trunc.val)) return null;
            },
            .vrev => {
                h.update(&.{@intFromEnum(inst.data.vrev.elem)});
                if (!hashCanonRef(&h, func, bb, idx, inst.data.vrev.a)) return null;
            },
            .vinterleave_lo, .vinterleave_hi => {
                h.update(&.{@intFromEnum(inst.data.vinterleave.elem)});
                if (!hashCanonRef(&h, func, bb, idx, inst.data.vinterleave.a)) return null;
                if (!hashCanonRef(&h, func, bb, idx, inst.data.vinterleave.b)) return null;
            },
            .vfma, .vdp => {
                h.update(&.{@intFromEnum(inst.data.vfma.elem)});
                if (!hashCanonRef(&h, func, bb, idx, inst.data.vfma.a)) return null;
                if (!hashCanonRef(&h, func, bb, idx, inst.data.vfma.b)) return null;
                if (!hashCanonRef(&h, func, bb, idx, inst.data.vfma.c)) return null;
            },
            .vcmp => {
                h.update(&.{ @intFromEnum(inst.data.vcmp.elem), @intFromBool(inst.data.vcmp.is_float), inst.data.vcmp.cond });
                if (!hashCanonRef(&h, func, bb, idx, inst.data.vcmp.a)) return null;
                if (!hashCanonRef(&h, func, bb, idx, inst.data.vcmp.b)) return null;
            },
            .vselect => {
                h.update(&.{@intFromEnum(inst.data.vselect.elem)});
                if (!hashCanonRef(&h, func, bb, idx, inst.data.vselect.mask)) return null;
                if (!hashCanonRef(&h, func, bb, idx, inst.data.vselect.t)) return null;
                if (!hashCanonRef(&h, func, bb, idx, inst.data.vselect.f)) return null;
            },
            .icmp => {
                h.update(&.{@intFromEnum(inst.data.icmp.cond)});
                if (!hashCanonRef(&h, func, bb, idx, inst.data.icmp.a)) return null;
                if (!hashCanonRef(&h, func, bb, idx, inst.data.icmp.b)) return null;
            },
            .fcmp => {
                h.update(&.{@intFromEnum(inst.data.fcmp.cond)});
                if (!hashCanonRef(&h, func, bb, idx, inst.data.fcmp.a)) return null;
                if (!hashCanonRef(&h, func, bb, idx, inst.data.fcmp.b)) return null;
            },
            .select => {
                if (!hashCanonRef(&h, func, bb, idx, inst.data.select.cond)) return null;
                if (!hashCanonRef(&h, func, bb, idx, inst.data.select.t)) return null;
                if (!hashCanonRef(&h, func, bb, idx, inst.data.select.f)) return null;
            },
            .atomic_rmw => {
                const fl: u16 = @bitCast(inst.data.atomic_rmw.flags);
                h.update(&.{@intFromEnum(inst.data.atomic_rmw.op)});
                h.update(std.mem.asBytes(&fl));
                if (!hashCanonRef(&h, func, bb, idx, inst.data.atomic_rmw.ptr)) return null;
                if (!hashCanonRef(&h, func, bb, idx, inst.data.atomic_rmw.val)) return null;
            },
            .atomic_cmpxchg => {
                const fl: u16 = @bitCast(inst.data.atomic_cmpxchg.flags);
                h.update(&.{@intFromBool(inst.data.atomic_cmpxchg.is_weak)});
                h.update(std.mem.asBytes(&fl));
                if (!hashCanonRef(&h, func, bb, idx, inst.data.atomic_cmpxchg.ptr)) return null;
                if (!hashCanonRef(&h, func, bb, idx, inst.data.atomic_cmpxchg.expected)) return null;
                if (!hashCanonRef(&h, func, bb, idx, inst.data.atomic_cmpxchg.new_val)) return null;
            },
            .call, .call_indirect => {
                const c = inst.data.call;
                const cf: u8 = @bitCast(c.flags);
                if (inst.op == .call) {
                    h.update(&.{@intFromEnum(c.sym_kind)});
                    h.update(std.mem.asBytes(&c.sym_id));
                }
                h.update(&.{ c.cc, cf, @backingInt(c.sysv_varargs_fp_count) });
                h.update(std.mem.asBytes(&c.nocapture_mask));
                if (!hashCanonInstRange(&h, func, bb, idx, c.args)) return null;
            },
            .jmp => {
                const tgt = @backingInt(inst.data.jmp.target);
                h.update(std.mem.asBytes(&tgt));
                if (!hashCanonInstRange(&h, func, bb, idx, inst.data.jmp.args)) return null;
            },
            .br_if => {
                if (!hashCanonRef(&h, func, bb, idx, inst.data.br_if.cond)) return null;
                const br = func.getBrIf(inst.data.br_if.payload);
                const tb = @backingInt(br.then_bb);
                const eb = @backingInt(br.else_bb);
                h.update(std.mem.asBytes(&tb));
                if (!hashCanonInstRange(&h, func, bb, idx, br.then_args)) return null;
                h.update(std.mem.asBytes(&eb));
                if (!hashCanonInstRange(&h, func, bb, idx, br.else_args)) return null;
            },
            .br_table => {
                if (!hashCanonRef(&h, func, bb, idx, inst.data.br_table.val)) return null;
                const view = func.getBrTable(inst.data.br_table.payload);
                const db = @backingInt(view.default_bb);
                h.update(std.mem.asBytes(&db));
                if (!hashCanonInstRange(&h, func, bb, idx, view.default_args)) return null;
                h.update(std.mem.asBytes(&view.case_count));
                for (0..view.case_count) |ci| {
                    const sc = view.caseAt(func, @intCast(ci));
                    const ct = @backingInt(sc.target);
                    h.update(std.mem.asBytes(&sc.lo));
                    h.update(std.mem.asBytes(&sc.hi));
                    h.update(std.mem.asBytes(&ct));
                    if (!hashCanonInstRange(&h, func, bb, idx, sc.args)) return null;
                }
            },
            .ret => {
                if (!hashCanonInstRange(&h, func, bb, idx, inst.data.ret.vals)) return null;
            },
        }
    }
    return h.final();
}

/// Exact structural alpha-equivalence predicate for two parameterless blocks `bb_a` and `bb_b`.
/// Every instruction, type, metadata flag, external `InstId`, intra-block def index, and
/// terminator target/arg list must match identically (zero hash-collision false positives).
fn blocksStructurallyEqual(func: *const Func, bb_a: BlockId, bb_b: BlockId) bool {
    const ba = func.blockConst(bb_a);
    const bb = func.blockConst(bb_b);
    if (ba.params.items.len != 0 or bb.params.items.len != 0) return false;
    if (ba.insts.items.len != bb.insts.items.len) return false;

    for (ba.insts.items, bb.insts.items, 0..) |ida, idb, idx| {
        const ia = func.instConst(ida);
        const ib = func.instConst(idb);
        if (ia.op != ib.op or ia.ty != ib.ty) return false;
        switch (ia.op) {
            .block_param,
            .gpu_pack_f16x2,
            .gpu_pk_fma_f16,
            .gpu_builtin,
            .gpu_push_const,
            .gpu_shared_ptr,
            .gpu_barrier,
            .gpu_subgroup,
            .gpu_mma,
            .gpu_mma_extract,
            .gpu_cp_async,
            .gpu_cp_async_ctl,
            .gpu_ldmatrix,
            .gpu_ldmatrix_extract,
            .gpu_atomic,
            => return false,

            .undef, .ret_addr, .vzero, .compiler_barrier, .a64_isb, .trap, .unreach => {},

            .iconst, .fconst => {
                if (ia.data.imm64 != ib.data.imm64) return false;
            },
            .stack_addr => {
                if (ia.data.slot_off.slot != ib.data.slot_off.slot or
                    ia.data.slot_off.off != ib.data.slot_off.off) return false;
            },
            .arg_addr, .call_arg_addr => {
                if (ia.data.param_index != ib.data.param_index) return false;
            },
            .sym_addr, .tls_addr => {
                if (ia.data.sym.kind != ib.data.sym.kind or
                    ia.data.sym.id != ib.data.sym.id or
                    ia.data.sym.is_extern != ib.data.sym.is_extern) return false;
            },
            .asm_barrier,
            .a64_xpaclri,
            .a64_capture_context,
            .a64_aesmc,
            .a64_aesimc,
            .clz,
            .ctz,
            .popcnt,
            .bswap,
            .bit_reverse,
            .neg,
            .bit_not,
            .fneg,
            .fabs,
            .fsqrt,
            .ffloor,
            .fceil,
            .ftrunc,
            .fround,
            .fround_even,
            .fexp,
            .vmovemask,
            .zext,
            .sext,
            .trunc,
            .bitcast,
            .int_to_float_s,
            .int_to_float_u,
            .float_to_int_s,
            .float_to_int_u,
            .float_cast,
            .f16_to_f32,
            .f32_to_f16,
            .float_to_f16,
            .ptr_to_int,
            .int_to_ptr,
            .call_ret2,
            => {
                if (!canonRefsEqual(func, bb_a, bb_b, idx, ia.data.un.a, ib.data.un.a)) return false;
            },
            .prefetch => {
                if (ia.data.prefetch.rw != ib.data.prefetch.rw or
                    ia.data.prefetch.locality != ib.data.prefetch.locality or
                    ia.data.prefetch.cache != ib.data.prefetch.cache) return false;
                if (!canonRefsEqual(func, bb_a, bb_b, idx, ia.data.prefetch.ptr, ib.data.prefetch.ptr)) return false;
            },
            .vun => {
                if (ia.data.vun.op != ib.data.vun.op or ia.data.vun.elem != ib.data.vun.elem) return false;
                if (!canonRefsEqual(func, bb_a, bb_b, idx, ia.data.vun.a, ib.data.vun.a)) return false;
            },
            .valignr, .x86_pclmulqdq => {
                if (ia.data.valignr.imm != ib.data.valignr.imm) return false;
                if (!canonRefsEqual(func, bb_a, bb_b, idx, ia.data.valignr.a, ib.data.valignr.a)) return false;
                if (!canonRefsEqual(func, bb_a, bb_b, idx, ia.data.valignr.b, ib.data.valignr.b)) return false;
            },
            .x86_aes => {
                if (ia.data.x86_aes.op != ib.data.x86_aes.op or ia.data.x86_aes.imm != ib.data.x86_aes.imm) return false;
                if ((ia.data.x86_aes.b == .none) != (ib.data.x86_aes.b == .none)) return false;
                if (!canonRefsEqual(func, bb_a, bb_b, idx, ia.data.x86_aes.a, ib.data.x86_aes.a)) return false;
                if (ia.data.x86_aes.b != .none and !canonRefsEqual(func, bb_a, bb_b, idx, ia.data.x86_aes.b, ib.data.x86_aes.b)) return false;
            },
            .x86_sha256 => {
                if (ia.data.x86_sha256.op != ib.data.x86_sha256.op) return false;
                if ((ia.data.x86_sha256.c == .none) != (ib.data.x86_sha256.c == .none)) return false;
                if (!canonRefsEqual(func, bb_a, bb_b, idx, ia.data.x86_sha256.a, ib.data.x86_sha256.a)) return false;
                if (!canonRefsEqual(func, bb_a, bb_b, idx, ia.data.x86_sha256.b, ib.data.x86_sha256.b)) return false;
                if (ia.data.x86_sha256.c != .none and !canonRefsEqual(func, bb_a, bb_b, idx, ia.data.x86_sha256.c, ib.data.x86_sha256.c)) return false;
            },
            .a64_sha256su0,
            .a64_aese,
            .a64_aesd,
            .a64_pmull,
            .a64_pmull2,
            .a64_tbl,
            .a64_ext12,
            .add,
            .sub,
            .mul,
            .mul_hi_u,
            .mul_hi_s,
            .div_u,
            .div_s,
            .rem_u,
            .rem_s,
            .bit_and,
            .bit_or,
            .bit_xor,
            .shl,
            .shr_u,
            .shr_s,
            .rotl,
            .rotr,
            .ptr_add,
            .fadd,
            .fsub,
            .fmul,
            .fdiv,
            .fmin,
            .fmax,
            .vshufb,
            .x86_crc32,
            => {
                if (!canonRefsEqual(func, bb_a, bb_b, idx, ia.data.bin.a, ib.data.bin.a)) return false;
                if (!canonRefsEqual(func, bb_a, bb_b, idx, ia.data.bin.b, ib.data.bin.b)) return false;
            },
            .a64_sha256su1, .a64_sha256h, .a64_sha256h2, .fma => {
                if (!canonRefsEqual(func, bb_a, bb_b, idx, ia.data.fma.a, ib.data.fma.a)) return false;
                if (!canonRefsEqual(func, bb_a, bb_b, idx, ia.data.fma.b, ib.data.fma.b)) return false;
                if (!canonRefsEqual(func, bb_a, bb_b, idx, ia.data.fma.c, ib.data.fma.c)) return false;
            },
            .a64_crc32 => {
                if (ia.data.crc32.castagnoli != ib.data.crc32.castagnoli) return false;
                if (!canonRefsEqual(func, bb_a, bb_b, idx, ia.data.crc32.a, ib.data.crc32.a)) return false;
                if (!canonRefsEqual(func, bb_a, bb_b, idx, ia.data.crc32.b, ib.data.crc32.b)) return false;
            },
            .vdot => {
                if (ia.data.vdot.signed != ib.data.vdot.signed) return false;
                if (!canonRefsEqual(func, bb_a, bb_b, idx, ia.data.vdot.a, ib.data.vdot.a)) return false;
                if (!canonRefsEqual(func, bb_a, bb_b, idx, ia.data.vdot.b, ib.data.vdot.b)) return false;
                if (!canonRefsEqual(func, bb_a, bb_b, idx, ia.data.vdot.acc, ib.data.vdot.acc)) return false;
            },
            .load => {
                if (@as(u16, @bitCast(ia.data.load.flags)) != @as(u16, @bitCast(ib.data.load.flags))) return false;
                if (ia.data.load.off != ib.data.load.off) return false;
                if (!canonRefsEqual(func, bb_a, bb_b, idx, ia.data.load.ptr, ib.data.load.ptr)) return false;
            },
            .store => {
                if (@as(u16, @bitCast(ia.data.store.flags)) != @as(u16, @bitCast(ib.data.store.flags))) return false;
                if (ia.data.store.off != ib.data.store.off) return false;
                if (!canonRefsEqual(func, bb_a, bb_b, idx, ia.data.store.ptr, ib.data.store.ptr)) return false;
                if (!canonRefsEqual(func, bb_a, bb_b, idx, ia.data.store.val, ib.data.store.val)) return false;
            },
            .memcpy, .memmove, .memset => {
                if (@as(u16, @bitCast(ia.data.mem_op.flags)) != @as(u16, @bitCast(ib.data.mem_op.flags))) return false;
                if (!canonRefsEqual(func, bb_a, bb_b, idx, ia.data.mem_op.dst, ib.data.mem_op.dst)) return false;
                if (!canonRefsEqual(func, bb_a, bb_b, idx, ia.data.mem_op.src_or_byte, ib.data.mem_op.src_or_byte)) return false;
                if (!canonRefsEqual(func, bb_a, bb_b, idx, ia.data.mem_op.len, ib.data.mem_op.len)) return false;
            },
            .vsplat => {
                if (ia.data.vsplat.elem != ib.data.vsplat.elem) return false;
                if (!canonRefsEqual(func, bb_a, bb_b, idx, ia.data.vsplat.a, ib.data.vsplat.a)) return false;
            },
            .vbin => {
                if (ia.data.vbin.op != ib.data.vbin.op or ia.data.vbin.elem != ib.data.vbin.elem) return false;
                if (!canonRefsEqual(func, bb_a, bb_b, idx, ia.data.vbin.a, ib.data.vbin.a)) return false;
                if (!canonRefsEqual(func, bb_a, bb_b, idx, ia.data.vbin.b, ib.data.vbin.b)) return false;
            },
            .vreduce => {
                if (ia.data.vred.op != ib.data.vred.op or ia.data.vred.elem != ib.data.vred.elem) return false;
                if (!canonRefsEqual(func, bb_a, bb_b, idx, ia.data.vred.a, ib.data.vred.a)) return false;
            },
            .vextract => {
                if (ia.data.vextract.elem != ib.data.vextract.elem or ia.data.vextract.lane != ib.data.vextract.lane) return false;
                if (!canonRefsEqual(func, bb_a, bb_b, idx, ia.data.vextract.a, ib.data.vextract.a)) return false;
            },
            .vinsert => {
                if (ia.data.vinsert.elem != ib.data.vinsert.elem or ia.data.vinsert.lane != ib.data.vinsert.lane) return false;
                if (!canonRefsEqual(func, bb_a, bb_b, idx, ia.data.vinsert.vec, ib.data.vinsert.vec)) return false;
                if (!canonRefsEqual(func, bb_a, bb_b, idx, ia.data.vinsert.val, ib.data.vinsert.val)) return false;
            },
            .vshift_imm => {
                if (ia.data.vshift_imm.op != ib.data.vshift_imm.op or
                    ia.data.vshift_imm.elem != ib.data.vshift_imm.elem or
                    ia.data.vshift_imm.amt != ib.data.vshift_imm.amt) return false;
                if (!canonRefsEqual(func, bb_a, bb_b, idx, ia.data.vshift_imm.a, ib.data.vshift_imm.a)) return false;
            },
            .vshift => {
                if (ia.data.vshift.op != ib.data.vshift.op or
                    ia.data.vshift.elem != ib.data.vshift.elem or
                    ia.data.vshift.per_lane != ib.data.vshift.per_lane) return false;
                if (!canonRefsEqual(func, bb_a, bb_b, idx, ia.data.vshift.a, ib.data.vshift.a)) return false;
                if (!canonRefsEqual(func, bb_a, bb_b, idx, ia.data.vshift.cnt, ib.data.vshift.cnt)) return false;
            },
            .vload_ext => {
                if (ia.data.vload_ext.src_elem != ib.data.vload_ext.src_elem or
                    ia.data.vload_ext.dst_elem != ib.data.vload_ext.dst_elem or
                    ia.data.vload_ext.signed != ib.data.vload_ext.signed or
                    @as(u16, @bitCast(ia.data.vload_ext.flags)) != @as(u16, @bitCast(ib.data.vload_ext.flags)) or
                    ia.data.vload_ext.off != ib.data.vload_ext.off) return false;
                if (!canonRefsEqual(func, bb_a, bb_b, idx, ia.data.vload_ext.ptr, ib.data.vload_ext.ptr)) return false;
            },
            .vstore_trunc => {
                if (ia.data.vstore_trunc.src_elem != ib.data.vstore_trunc.src_elem or
                    ia.data.vstore_trunc.dst_elem != ib.data.vstore_trunc.dst_elem or
                    @as(u16, @bitCast(ia.data.vstore_trunc.flags)) != @as(u16, @bitCast(ib.data.vstore_trunc.flags)) or
                    ia.data.vstore_trunc.off != ib.data.vstore_trunc.off) return false;
                if (!canonRefsEqual(func, bb_a, bb_b, idx, ia.data.vstore_trunc.ptr, ib.data.vstore_trunc.ptr)) return false;
                if (!canonRefsEqual(func, bb_a, bb_b, idx, ia.data.vstore_trunc.val, ib.data.vstore_trunc.val)) return false;
            },
            .vrev => {
                if (ia.data.vrev.elem != ib.data.vrev.elem) return false;
                if (!canonRefsEqual(func, bb_a, bb_b, idx, ia.data.vrev.a, ib.data.vrev.a)) return false;
            },
            .vinterleave_lo, .vinterleave_hi => {
                if (ia.data.vinterleave.elem != ib.data.vinterleave.elem) return false;
                if (!canonRefsEqual(func, bb_a, bb_b, idx, ia.data.vinterleave.a, ib.data.vinterleave.a)) return false;
                if (!canonRefsEqual(func, bb_a, bb_b, idx, ia.data.vinterleave.b, ib.data.vinterleave.b)) return false;
            },
            .vfma, .vdp => {
                if (ia.data.vfma.elem != ib.data.vfma.elem) return false;
                if (!canonRefsEqual(func, bb_a, bb_b, idx, ia.data.vfma.a, ib.data.vfma.a)) return false;
                if (!canonRefsEqual(func, bb_a, bb_b, idx, ia.data.vfma.b, ib.data.vfma.b)) return false;
                if (!canonRefsEqual(func, bb_a, bb_b, idx, ia.data.vfma.c, ib.data.vfma.c)) return false;
            },
            .vcmp => {
                if (ia.data.vcmp.elem != ib.data.vcmp.elem or
                    ia.data.vcmp.is_float != ib.data.vcmp.is_float or
                    ia.data.vcmp.cond != ib.data.vcmp.cond) return false;
                if (!canonRefsEqual(func, bb_a, bb_b, idx, ia.data.vcmp.a, ib.data.vcmp.a)) return false;
                if (!canonRefsEqual(func, bb_a, bb_b, idx, ia.data.vcmp.b, ib.data.vcmp.b)) return false;
            },
            .vselect => {
                if (ia.data.vselect.elem != ib.data.vselect.elem) return false;
                if (!canonRefsEqual(func, bb_a, bb_b, idx, ia.data.vselect.mask, ib.data.vselect.mask)) return false;
                if (!canonRefsEqual(func, bb_a, bb_b, idx, ia.data.vselect.t, ib.data.vselect.t)) return false;
                if (!canonRefsEqual(func, bb_a, bb_b, idx, ia.data.vselect.f, ib.data.vselect.f)) return false;
            },
            .icmp => {
                if (ia.data.icmp.cond != ib.data.icmp.cond) return false;
                if (!canonRefsEqual(func, bb_a, bb_b, idx, ia.data.icmp.a, ib.data.icmp.a)) return false;
                if (!canonRefsEqual(func, bb_a, bb_b, idx, ia.data.icmp.b, ib.data.icmp.b)) return false;
            },
            .fcmp => {
                if (ia.data.fcmp.cond != ib.data.fcmp.cond) return false;
                if (!canonRefsEqual(func, bb_a, bb_b, idx, ia.data.fcmp.a, ib.data.fcmp.a)) return false;
                if (!canonRefsEqual(func, bb_a, bb_b, idx, ia.data.fcmp.b, ib.data.fcmp.b)) return false;
            },
            .select => {
                if (!canonRefsEqual(func, bb_a, bb_b, idx, ia.data.select.cond, ib.data.select.cond)) return false;
                if (!canonRefsEqual(func, bb_a, bb_b, idx, ia.data.select.t, ib.data.select.t)) return false;
                if (!canonRefsEqual(func, bb_a, bb_b, idx, ia.data.select.f, ib.data.select.f)) return false;
            },
            .atomic_rmw => {
                if (ia.data.atomic_rmw.op != ib.data.atomic_rmw.op or
                    @as(u16, @bitCast(ia.data.atomic_rmw.flags)) != @as(u16, @bitCast(ib.data.atomic_rmw.flags))) return false;
                if (!canonRefsEqual(func, bb_a, bb_b, idx, ia.data.atomic_rmw.ptr, ib.data.atomic_rmw.ptr)) return false;
                if (!canonRefsEqual(func, bb_a, bb_b, idx, ia.data.atomic_rmw.val, ib.data.atomic_rmw.val)) return false;
            },
            .atomic_cmpxchg => {
                if (ia.data.atomic_cmpxchg.is_weak != ib.data.atomic_cmpxchg.is_weak or
                    @as(u16, @bitCast(ia.data.atomic_cmpxchg.flags)) != @as(u16, @bitCast(ib.data.atomic_cmpxchg.flags))) return false;
                if (!canonRefsEqual(func, bb_a, bb_b, idx, ia.data.atomic_cmpxchg.ptr, ib.data.atomic_cmpxchg.ptr)) return false;
                if (!canonRefsEqual(func, bb_a, bb_b, idx, ia.data.atomic_cmpxchg.expected, ib.data.atomic_cmpxchg.expected)) return false;
                if (!canonRefsEqual(func, bb_a, bb_b, idx, ia.data.atomic_cmpxchg.new_val, ib.data.atomic_cmpxchg.new_val)) return false;
            },
            .call, .call_indirect => {
                const ca = ia.data.call;
                const cb = ib.data.call;
                if (ia.op == .call and (ca.sym_kind != cb.sym_kind or ca.sym_id != cb.sym_id)) return false;
                if (ca.cc != cb.cc or
                    ca.nocapture_mask != cb.nocapture_mask or
                    @as(u8, @bitCast(ca.flags)) != @as(u8, @bitCast(cb.flags)) or
                    ca.sysv_varargs_fp_count != cb.sysv_varargs_fp_count) return false;
                if (!canonInstRangesEqual(func, bb_a, bb_b, idx, ca.args, cb.args)) return false;
            },
            .jmp => {
                if (ia.data.jmp.target != ib.data.jmp.target) return false;
                if (!canonInstRangesEqual(func, bb_a, bb_b, idx, ia.data.jmp.args, ib.data.jmp.args)) return false;
            },
            .br_if => {
                if (!canonRefsEqual(func, bb_a, bb_b, idx, ia.data.br_if.cond, ib.data.br_if.cond)) return false;
                const bra = func.getBrIf(ia.data.br_if.payload);
                const brb = func.getBrIf(ib.data.br_if.payload);
                if (bra.then_bb != brb.then_bb or bra.else_bb != brb.else_bb) return false;
                if (!canonInstRangesEqual(func, bb_a, bb_b, idx, bra.then_args, brb.then_args)) return false;
                if (!canonInstRangesEqual(func, bb_a, bb_b, idx, bra.else_args, brb.else_args)) return false;
            },
            .br_table => {
                if (!canonRefsEqual(func, bb_a, bb_b, idx, ia.data.br_table.val, ib.data.br_table.val)) return false;
                const va = func.getBrTable(ia.data.br_table.payload);
                const vb = func.getBrTable(ib.data.br_table.payload);
                if (va.default_bb != vb.default_bb or va.case_count != vb.case_count) return false;
                if (!canonInstRangesEqual(func, bb_a, bb_b, idx, va.default_args, vb.default_args)) return false;
                for (0..va.case_count) |ci| {
                    const sca = va.caseAt(func, @intCast(ci));
                    const scb = vb.caseAt(func, @intCast(ci));
                    if (sca.lo != scb.lo or sca.hi != scb.hi or sca.target != scb.target) return false;
                    if (!canonInstRangesEqual(func, bb_a, bb_b, idx, sca.args, scb.args)) return false;
                }
            },
            .ret => {
                if (!canonInstRangesEqual(func, bb_a, bb_b, idx, ia.data.ret.vals, ib.data.ret.vals)) return false;
            },
        }
    }
    return true;
}

/// Tail-merges structurally identical parameterless basic blocks (e.g. duplicate switch arms
/// in large AST/tree walkers such as PostgreSQL `expression_tree_walker_impl`) in a bounded
/// bottom-up fixpoint (up to 4 passes), collapsing both single-block switch arms and
/// multi-block identical tail chains.
///
/// Soundness invariants:
/// 1. Reachability BFS from `bb0` restricts candidates and canonical targets to reachable
///    blocks so unreachable blocks with stale dominance can never become live.
/// 2. Escaping-def analysis forbids merging any block whose intra-block SSA definitions are
///    referenced outside that block.
/// 3. External SSA operands must match by exact `InstId`: because both blocks are reachable in
///    valid SSA, every external operand strictly dominates both blocks and therefore dominates
///    every reachable predecessor redirected to the canonical block.
/// 4. GPU/SIMT blocks are excluded to preserve convergent barrier/subgroup uniformity.
pub fn tailMergeIdenticalBlocks(gpa: Allocator, func: *Func, stats: *Stats) Allocator.Error!bool {
    const num_blocks = func.blocks.items.len;
    if (num_blocks <= 2) return false;

    const reachable = try gpa.alloc(bool, num_blocks);
    defer gpa.free(reachable);
    const has_escaping_def = try gpa.alloc(bool, num_blocks);
    defer gpa.free(has_escaping_def);
    const redirect = try gpa.alloc(BlockId, num_blocks);
    defer gpa.free(redirect);

    var bfs_q: std.ArrayListUnmanaged(BlockId) = .empty;
    defer bfs_q.deinit(gpa);

    const Cand = struct {
        hash: u64,
        bb: BlockId,

        fn lessThan(_: void, a: @This(), b: @This()) bool {
            if (a.hash != b.hash) return a.hash < b.hash;
            return a.bb.index() < b.bb.index();
        }
    };
    var cands: std.ArrayListUnmanaged(Cand) = .empty;
    defer cands.deinit(gpa);
    var reps: std.ArrayListUnmanaged(BlockId) = .empty;
    defer reps.deinit(gpa);

    var any_changed = false;
    var pass: usize = 0;
    while (pass < 4) : (pass += 1) {
        // 1. Reachability BFS from `bb0`.
        @memset(reachable, false);
        bfs_q.clearRetainingCapacity();
        reachable[0] = true;
        try bfs_q.append(gpa, BlockId.fromIndex(0));
        var qi: usize = 0;
        while (qi < bfs_q.items.len) : (qi += 1) {
            const u = bfs_q.items[qi];
            const term_id = func.blockConst(u).terminator() orelse continue;
            const term = func.instConst(term_id);
            switch (term.op) {
                .jmp => {
                    const t = term.data.jmp.target;
                    if (!reachable[t.index()]) {
                        reachable[t.index()] = true;
                        try bfs_q.append(gpa, t);
                    }
                },
                .br_if => {
                    const br = func.getBrIf(term.data.br_if.payload);
                    if (!reachable[br.then_bb.index()]) {
                        reachable[br.then_bb.index()] = true;
                        try bfs_q.append(gpa, br.then_bb);
                    }
                    if (!reachable[br.else_bb.index()]) {
                        reachable[br.else_bb.index()] = true;
                        try bfs_q.append(gpa, br.else_bb);
                    }
                },
                .br_table => {
                    const view = func.getBrTable(term.data.br_table.payload);
                    if (!reachable[view.default_bb.index()]) {
                        reachable[view.default_bb.index()] = true;
                        try bfs_q.append(gpa, view.default_bb);
                    }
                    for (0..view.case_count) |ci| {
                        const c = view.caseAt(func, @intCast(ci));
                        if (!reachable[c.target.index()]) {
                            reachable[c.target.index()] = true;
                            try bfs_q.append(gpa, c.target);
                        }
                    }
                },
                else => {},
            }
        }

        // 2. O(N) escaping-def scan across all reachable blocks.
        @memset(has_escaping_def, false);
        for (bfs_q.items) |u| {
            const u_idx = u.index();
            const blk = func.blockConst(u);
            for (blk.insts.items) |iid| {
                const inst = func.instConst(iid);
                const EscMarker = struct {
                    f: *const Func,
                    use_bi: u32,
                    esc: []bool,
                    fn visit(s: *@This(), ref: InstId) error{}!void {
                        const def_bb = s.f.instConst(ref).block;
                        if (def_bb != .none and def_bb.index() != s.use_bi) {
                            s.esc[def_bb.index()] = true;
                        }
                    }
                };
                var em: EscMarker = .{ .f = func, .use_bi = u_idx, .esc = has_escaping_def };
                func.forEachOperand(inst, &em, error{}, EscMarker.visit) catch unreachable;
            }
        }

        // 3. Collect and hash eligible reachable non-entry blocks.
        cands.clearRetainingCapacity();
        for (1..num_blocks) |bi| {
            if (!reachable[bi] or has_escaping_def[bi]) continue;
            const bb = BlockId.fromIndex(@intCast(bi));
            const h = hashCanonicalBlock(func, bb) orelse continue;
            try cands.append(gpa, .{ .hash = h, .bb = bb });
        }
        if (cands.items.len < 2) break;

        // 4. Flat sort by `(hash, bb_index)` and match equivalence classes exactly.
        std.mem.sort(Cand, cands.items, {}, Cand.lessThan);
        @memset(redirect, .none);
        var any_redir = false;
        var i: usize = 0;
        while (i < cands.items.len) {
            var j = i + 1;
            while (j < cands.items.len and cands.items[j].hash == cands.items[i].hash) : (j += 1) {}
            if (j - i >= 2) {
                reps.clearRetainingCapacity();
                for (cands.items[i..j]) |c| {
                    var matched_rep: BlockId = .none;
                    for (reps.items) |rep| {
                        if (blocksStructurallyEqual(func, rep, c.bb)) {
                            matched_rep = rep;
                            break;
                        }
                    }
                    if (matched_rep != .none) {
                        redirect[c.bb.index()] = matched_rep;
                        if (!func.blockConst(c.bb).is_cold) {
                            func.blockPtr(matched_rep).is_cold = false;
                        }
                        any_redir = true;
                    } else {
                        try reps.append(gpa, c.bb);
                    }
                }
            }
            i = j;
        }
        if (!any_redir) break;

        // 5. Redirect all reachable predecessor edges to canonical representatives.
        var pass_changed = false;
        for (bfs_q.items) |u| {
            const term_id = func.blockConst(u).terminator() orelse continue;
            const term = func.instConst(term_id);
            switch (term.op) {
                .jmp => {
                    const dst = redirect[term.data.jmp.target.index()];
                    if (dst != .none) {
                        assert(func.blockConst(dst).params.items.len == 0);
                        func.instPtr(term_id).data.jmp.target = dst;
                        stats.blocks_tail_merged += 1;
                        pass_changed = true;
                    }
                },
                .br_if => {
                    const payload = term.data.br_if.payload;
                    const br = func.getBrIf(payload);
                    const then_dst = redirect[br.then_bb.index()];
                    if (then_dst != .none) {
                        assert(func.blockConst(then_dst).params.items.len == 0);
                        func.extra.items[payload + 0] = @backingInt(then_dst);
                        stats.blocks_tail_merged += 1;
                        pass_changed = true;
                    }
                    const else_dst = redirect[br.else_bb.index()];
                    if (else_dst != .none) {
                        assert(func.blockConst(else_dst).params.items.len == 0);
                        func.extra.items[payload + 3] = @backingInt(else_dst);
                        stats.blocks_tail_merged += 1;
                        pass_changed = true;
                    }
                },
                .br_table => {
                    const payload = term.data.br_table.payload;
                    const view = func.getBrTable(payload);
                    const def_dst = redirect[view.default_bb.index()];
                    if (def_dst != .none) {
                        assert(func.blockConst(def_dst).params.items.len == 0);
                        func.extra.items[payload + 0] = @backingInt(def_dst);
                        stats.blocks_tail_merged += 1;
                        pass_changed = true;
                    }
                    for (0..view.case_count) |ci| {
                        const base = payload + 4 + ci * 7;
                        const c_bb: BlockId = @fromBackingInt(func.extra.items[base + 4]);
                        const c_dst = redirect[c_bb.index()];
                        if (c_dst != .none) {
                            assert(func.blockConst(c_dst).params.items.len == 0);
                            func.extra.items[base + 4] = @backingInt(c_dst);
                            stats.blocks_tail_merged += 1;
                            pass_changed = true;
                        }
                    }
                },
                else => {},
            }
        }
        if (!pass_changed) break;
        any_changed = true;
    }

    return any_changed;
}
