//! Target-independent instruction & load sinking and dead same-location load elimination
//! for ZestSSA.
//!
//! Houses four post-LICM / late-SSA passes:
//! - `sinkPureInsts`: sinks pure, non-trapping computations down to the dominator-tree LCA
//!   of their uses (without entering deeper/sibling loops) to shorten live ranges.
//! - `sinkLocalLoads`: sinks same-block loads closer to their first use across barrier-free
//!   intervals to reduce register pressure.
//! - `eliminateDeadSameLocLoads`: deletes dead loads proven non-trapping by a same-location
//!   dominating or post-dominating load/store with zero intervening barriers.
//! - `sinkColdLoads`: sinks loads from a block into a single-predecessor successor when all
//!   uses are dominated by that successor and no barrier intervenes.

const std = @import("std");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;

const ir = @import("ir.zig");
const cfg_mod = @import("cfg.zig");
const alias = @import("alias.zig");

const Func = ir.Func;
const Inst = ir.Inst;
const InstId = ir.InstId;
const BlockId = ir.BlockId;
const Opcode = ir.Opcode;
const Cfg = cfg_mod.Cfg;
const AliasCtx = alias.AliasCtx;

fn isSinkablePureOp(op: Opcode) bool {
    // Constants, zero-cost address roots, block params, GPU reads/extracts, and XPAC
    // do not benefit from sinking (constants and base addresses rematerialize at use sites).
    return switch (op) {
        .block_param,
        .iconst,
        .fconst,
        .vzero,
        .undef,
        .stack_addr,
        .sym_addr,
        .arg_addr,
        .call_arg_addr,
        .ret_addr,
        .a64_xpaclri,
        .gpu_builtin,
        .gpu_push_const,
        .gpu_shared_ptr,
        .gpu_mma_extract,
        .gpu_ldmatrix_extract,
        => false,
        else => blk: {
            const t = op.traits();
            break :blk t.mem_effect == .none and !t.may_trap and !t.is_terminator;
        },
    };
}

fn domLca(cfg: *const Cfg, a_in: BlockId, b_in: BlockId) BlockId {
    if (a_in == .none) return b_in;
    if (b_in == .none) return a_in;
    var a = a_in;
    while (a != .none and !cfg.dominates(a, b_in)) {
        a = cfg.idom[a.index()];
    }
    return a;
}

/// Returns true iff `candidate` is `.none` (outside all loops), equals `descendant`,
/// or is an enclosing ancestor loop of `descendant`. Used by `sinkPureInsts` so pure
/// instructions can sink OUT of inner loops into enclosing/exit blocks (strictly reducing
/// execution frequency) without ever sinking into a deeper or unrelated sibling loop.
pub fn isSameOrAncestorLoop(cfg: *const Cfg, candidate: cfg_mod.LoopId, descendant: cfg_mod.LoopId) bool {
    if (candidate == .none or candidate == descendant) return true;
    var cur = descendant;
    while (cur != .none) {
        if (cur == candidate) return true;
        cur = cfg.loops[cur.index()].parent;
    }
    return false;
}

/// Target-independent pure-instruction sinking: moves pure, non-trapping
/// computations down to the dominator-tree LCA of all their uses (walking up
/// `idom` if the LCA lies inside a deeper or sibling loop) as long as the
/// destination stays in the same or an enclosing/outer loop (`isSameOrAncestorLoop`).
/// Shortens live ranges across calls/diamonds and sinks loop-exit-only address
/// computations out of inner loops without ever increasing execution count.
pub fn sinkPureInsts(gpa: Allocator, func: *Func, cfg: *const Cfg) Allocator.Error!u32 {
    if (cfg.rpo.len <= 1 or cfg.is_irreducible) return 0;
    const num_insts = func.insts.items.len;
    const lca = try gpa.alloc(BlockId, num_insts);
    defer gpa.free(lca);

    var total_sunk: u32 = 0;
    var round: usize = 0;
    while (round < 4) : (round += 1) {
        @memset(lca, .none);

        const LcaVisitor = struct {
            cfg: *const Cfg,
            lca: []BlockId,
            cur_bb: BlockId = .none,
            fn visit(v: *@This(), op_id: InstId) error{}!void {
                if (op_id == .none or op_id.index() >= v.lca.len) return;
                v.lca[op_id.index()] = domLca(v.cfg, v.lca[op_id.index()], v.cur_bb);
            }
        };
        var vis: LcaVisitor = .{ .cfg = cfg, .lca = lca };
        for (cfg.rpo) |bid| {
            vis.cur_bb = bid;
            for (func.blockConst(bid).insts.items) |iid| {
                func.forEachOperand(func.instConst(iid), &vis, error{}, LcaVisitor.visit) catch unreachable;
            }
        }

        var round_sunk: u32 = 0;
        var ri: usize = cfg.rpo.len;
        while (ri > 0) {
            ri -= 1;
            const def_bb = cfg.rpo[ri];
            const def_loop = cfg.block_loop[def_bb.index()];
            var ii: usize = func.blockConst(def_bb).insts.items.len;
            while (ii > 0) {
                ii -= 1;
                const iid = func.blockConst(def_bb).insts.items[ii];
                if (!isSinkablePureOp(func.instConst(iid).op)) continue;
                var target_bb = lca[iid.index()];
                if (target_bb == .none or target_bb == def_bb) continue;
                if (!cfg.strictlyDominates(def_bb, target_bb)) continue;
                // Walk up `idom` if `target_bb` lies in a deeper or unrelated sibling loop:
                // this sinks `L1`-defined values used only in sibling `L2` to `L2`'s preheader
                // while never undoing LICM (never sinking into a loop not enclosing `def_bb`).
                while (target_bb != def_bb and !isSameOrAncestorLoop(cfg, cfg.block_loop[target_bb.index()], def_loop)) {
                    target_bb = cfg.idom[target_bb.index()];
                    if (target_bb == .none) break;
                }
                if (target_bb == .none or target_bb == def_bb) continue;
                if (!cfg.strictlyDominates(def_bb, target_bb)) continue;

                _ = func.blockPtr(def_bb).insts.orderedRemove(ii);
                try func.blockPtr(target_bb).insts.insert(gpa, 0, iid);
                func.instPtr(iid).block = target_bb;
                round_sunk += 1;
            }
        }
        total_sunk += round_sunk;
        if (round_sunk == 0) break;
    }
    return total_sunk;
}

/// Returns `true` iff `inst` may write memory, synchronize, trap, or otherwise act as a
/// strict reordering barrier for intra-block load sinking (`sinkLocalLoads`).
///
/// Derived directly from `ir.Opcode.traits()` and `ir.Inst.memEffect()`: only pure
/// non-trapping ops (`.none`) and non-volatile/non-atomic loads (`.read`) return `false`.
fn isLocalLoadSinkBarrier(inst: *const Inst) bool {
    const t = inst.op.traits();
    if (t.may_trap or t.is_terminator) return true;
    return switch (inst.memEffect()) {
        .none, .read => false,
        .write, .barrier => true,
    };
}

/// Returns `true` iff `id` is a zero-register constant or static/frame base address whose
/// live range costs zero GP registers to extend across pure arithmetic.
fn isZeroRegAddrOrConst(func: *const Func, id: InstId) bool {
    return switch (func.instConst(id).op) {
        .iconst, .stack_addr, .sym_addr, .arg_addr, .call_arg_addr => true,
        else => false,
    };
}

/// Returns `true` iff `inst` is a pure single-use address/extension helper whose sinking
/// keeps register pressure `<= 1` (either a unary cast/extension or a binary address/index
/// op with at least one zero-register constant/base operand).
fn isPressureNeutralLoadHelper(func: *const Func, inst: *const Inst) bool {
    return switch (inst.op) {
        .zext, .sext, .trunc, .bitcast, .ptr_to_int, .int_to_ptr => true,
        .ptr_add, .shl, .add, .sub => isZeroRegAddrOrConst(func, inst.data.bin.a) or
            isZeroRegAddrOrConst(func, inst.data.bin.b),
        else => false,
    };
}

/// Intra-block sinking of single-use non-aliasing loads (and their single-use address /
/// extension chains) immediately before their unique consumer in the same block.
///
/// Why: Unrolled crypto/hashing loops (e.g. `blake3Compress` quarter-rounds) pre-load
/// multiple table/message words (`sched[0]`, `sched[1]`, `m[sched[0]]`, `m[sched[1]]`)
/// ahead of long arithmetic chains, keeping loaded indices live across 8+ instructions
/// and forcing stack spills/reloads under high register pressure.
///
/// How: Performs one global use-count pass followed by a single reverse scan per block.
/// Because each link in a single-use chain (`ptr_add -> load -> zext -> shl -> ptr_add -> load`)
/// is visited after its consumer, moving each eligible instruction to `consumer_pos - 1`
/// sinks the entire chain in exact topological order in one pass, while strictly stopping
/// at any memory-writing, synchronizing, volatile, atomic, or potentially trapping barrier.
pub fn sinkLocalLoads(gpa: Allocator, func: *Func) Allocator.Error!u32 {
    const num_insts = func.insts.items.len;
    if (num_insts == 0 or func.blocks.items.len == 0) return 0;

    const use_counts = try gpa.alloc(u32, num_insts);
    defer gpa.free(use_counts);
    @memset(use_counts, 0);

    const CountCtx = struct {
        counts: []u32,
        fn visit(self: *@This(), id: InstId) error{}!void {
            if (id != .none and id.index() < self.counts.len) {
                self.counts[id.index()] += 1;
            }
        }
    };
    var count_ctx: CountCtx = .{ .counts = use_counts };
    for (func.blocks.items) |*blk| {
        for (blk.insts.items) |iid| {
            func.forEachOperand(func.instConst(iid), &count_ctx, error{}, CountCtx.visit) catch unreachable;
        }
    }

    const NONE_POS: u32 = std.math.maxInt(u32);
    const local_pos = try gpa.alloc(u32, num_insts);
    defer gpa.free(local_pos);
    @memset(local_pos, NONE_POS);

    const unique_user = try gpa.alloc(InstId, num_insts);
    defer gpa.free(unique_user);
    @memset(unique_user, .none);

    const sunk_in_block = try gpa.alloc(bool, num_insts);
    defer gpa.free(sunk_in_block);
    @memset(sunk_in_block, false);

    const MAX_BLOCK_INSTS: usize = 2048;
    var total_sunk: u32 = 0;

    for (func.blocks.items, 0..) |*blk, bi| {
        const insts = blk.insts.items;
        if (insts.len < 4 or insts.len > MAX_BLOCK_INSTS) continue;
        const n_non_term = insts.len - 1;
        const bid = BlockId.fromIndex(@intCast(bi));

        for (insts, 0..) |iid, idx| {
            local_pos[iid.index()] = @intCast(idx);
        }
        defer {
            for (insts) |iid| {
                local_pos[iid.index()] = NONE_POS;
                unique_user[iid.index()] = .none;
                sunk_in_block[iid.index()] = false;
            }
        }

        const UserCtx = struct {
            counts: []const u32,
            lpos: []const u32,
            uuser: []InstId,
            cur: InstId = .none,
            fn visit(self: *@This(), op_id: InstId) error{}!void {
                if (op_id == .none or op_id.index() >= self.counts.len) return;
                if (self.counts[op_id.index()] == 1 and self.lpos[op_id.index()] != NONE_POS) {
                    self.uuser[op_id.index()] = self.cur;
                }
            }
        };
        var user_ctx: UserCtx = .{ .counts = use_counts, .lpos = local_pos, .uuser = unique_user };
        for (insts) |iid| {
            user_ctx.cur = iid;
            func.forEachOperand(func.instConst(iid), &user_ctx, error{}, UserCtx.visit) catch unreachable;
        }

        var i: usize = n_non_term;
        while (i > 0) {
            i -= 1;
            const iid = insts[i];
            if (use_counts[iid.index()] != 1) continue;
            const user_id = unique_user[iid.index()];
            if (user_id == .none) continue;
            const u_pos = local_pos[user_id.index()];
            if (u_pos == NONE_POS or u_pos <= i + 1) continue;

            const user_inst = func.instConst(user_id);
            // Never insert an instruction between `.call`/`.call_indirect` and `.call_ret2`.
            if (user_inst.op == .call_ret2) continue;

            const inst = func.instConst(iid);
            var scan_start: usize = i + 1;
            const eligible = blk_el: {
                if (inst.op == .load) {
                    break :blk_el !inst.data.load.flags.is_volatile and !inst.data.load.flags.is_atomic;
                }
                if (!isPressureNeutralLoadHelper(func, inst)) break :blk_el false;
                // Case B(i): pressure-neutral address/index/ext helper feeding a load or an already-sunk link.
                if (user_inst.op == .load or sunk_in_block[user_id.index()]) {
                    break :blk_el true;
                }
                // Case B(ii): `zext(load)` / `sext(load)` — sink only if the inner single-use load
                // can ALSO follow without crossing any barrier (preserves `fused_zext_load`).
                if (inst.op == .zext or inst.op == .sext) {
                    const src_id = inst.data.un.a;
                    const src = func.instConst(src_id);
                    if (src.op == .load and src.block == bid and use_counts[src_id.index()] == 1 and
                        !src.data.load.flags.is_volatile and !src.data.load.flags.is_atomic)
                    {
                        const src_pos = local_pos[src_id.index()];
                        if (src_pos != NONE_POS and src_pos < i) {
                            scan_start = src_pos + 1;
                            break :blk_el true;
                        }
                    }
                }
                break :blk_el false;
            };
            if (!eligible) continue;

            var blocked = false;
            for (insts[scan_start..u_pos]) |mid_id| {
                if (isLocalLoadSinkBarrier(func.instConst(mid_id))) {
                    blocked = true;
                    break;
                }
            }
            if (blocked) continue;

            // Rotate `insts[i..u_pos]` left by 1 so `iid` lands at `u_pos - 1` immediately
            // before `user_id`, leaving all indices `< i` untouched for the continuing reverse scan.
            const dst_pos = u_pos - 1;
            std.mem.copyForwards(InstId, insts[i..dst_pos], insts[i + 1 .. u_pos]);
            insts[dst_pos] = iid;
            for (insts[i..u_pos], i..) |moved_id, new_idx| {
                local_pos[moved_id.index()] = @intCast(new_idx);
            }
            sunk_in_block[iid.index()] = true;
            total_sunk += 1;
        }
    }

    return total_sunk;
}

/// Returns `true` iff `inst` is a hard barrier across which `eliminateDeadSameLocLoads`
/// must not assume a pointer stays mapped/readable or side-effect ordering is unaffected.
/// Reuses `isLocalLoadSinkBarrier`'s strict allowlist while additionally allowing
/// non-volatile, non-atomic `.store` instructions.
fn isDeadLoadBarrier(inst: *const Inst) bool {
    if (inst.op == .store) return inst.memEffect() == .barrier;
    return isLocalLoadSinkBarrier(inst);
}

/// Eliminates dead (`use_count == 0`) non-volatile, non-atomic `.load` instructions that are
/// provably non-trapping because the exact same `(ptr, off)` with width `>= load_bytes` is:
/// - (A) post-dominated in the same block (with zero intervening calls/traps/volatiles/atomics)
///   by a non-volatile, non-atomic `.load` or `.store`, OR
/// - (B) dominated along a call-free, barrier-free single-predecessor chain in the dominator
///   tree by an earlier non-volatile, non-atomic `.load` or `.store`.
///
/// Why: HashMap/struct updates frequently leave dead metadata loads right before overwriting
/// the same slot (e.g. `movzx edx, [rsi+rax]; mov [rsi+rax], r8b`). Checking zero intervening
/// calls/barriers preserves exact trapping semantics even across `munmap`/`mprotect`.
pub fn eliminateDeadSameLocLoads(gpa: Allocator, func: *Func, cfg: *const Cfg) Allocator.Error!u32 {
    if (cfg.rpo.len == 0 or func.insts.items.len == 0) return 0;

    var aa = try AliasCtx.compute(gpa, func, cfg);
    defer aa.deinit(gpa);

    const num_insts = func.insts.items.len;
    const use_counts = try gpa.alloc(u32, num_insts);
    defer gpa.free(use_counts);
    @memset(use_counts, 0);

    const CountCtx = struct {
        counts: []u32,
        fn visit(self: *@This(), id: InstId) error{}!void {
            if (id != .none and id.index() < self.counts.len) self.counts[id.index()] +|= 1;
        }
    };
    var count_ctx: CountCtx = .{ .counts = use_counts };
    for (func.blocks.items) |*blk| {
        for (blk.insts.items) |iid| {
            func.forEachOperand(func.instConst(iid), &count_ctx, error{}, CountCtx.visit) catch unreachable;
        }
    }

    const AccessLoc = struct {
        ptr: InstId,
        off: i32,
        bytes: u64,
    };

    var removed_flag = try gpa.alloc(bool, num_insts);
    defer gpa.free(removed_flag);
    @memset(removed_flag, false);

    var total_removed: u32 = 0;

    // Pass A: Same-block post-dominating access at exact same location with `>= bytes`.
    for (cfg.rpo) |bid| {
        const insts = func.blockConst(bid).insts.items;
        if (insts.len < 2) continue;
        const n_non_term = insts.len - 1;
        var seen: std.ArrayListUnmanaged(AccessLoc) = .empty;
        defer seen.deinit(gpa);

        var i: usize = n_non_term;
        while (i > 0) {
            i -= 1;
            const iid = insts[i];
            const inst = func.instConst(iid);
            if (isDeadLoadBarrier(inst)) {
                seen.clearRetainingCapacity();
                continue;
            }
            if (inst.op == .store) {
                // Any intervening store to a different address could fault first if the dead
                // load was originally ordered before it, so reset `seen` before recording this store.
                seen.clearRetainingCapacity();
                const st = inst.data.store;
                const sz = func.instConst(st.val).ty.byteSize(func.target);
                if (sz > 0 and seen.items.len < 64) {
                    try seen.append(gpa, .{ .ptr = st.ptr, .off = st.off, .bytes = sz });
                }
            } else if (inst.op == .load) {
                const ld = inst.data.load;
                const sz = inst.ty.byteSize(func.target);
                if (sz == 0) continue;
                var covered = false;
                for (seen.items) |loc| {
                    if (loc.bytes >= sz and aa.sameExactLoc(ld.ptr, ld.off, loc.ptr, loc.off)) {
                        covered = true;
                        break;
                    }
                }
                if (covered and use_counts[iid.index()] == 0) {
                    removed_flag[iid.index()] = true;
                    total_removed += 1;
                } else if (seen.items.len < 64) {
                    try seen.append(gpa, .{ .ptr = ld.ptr, .off = ld.off, .bytes = sz });
                }
            }
        }
    }

    // Pass B: Dominating access along call-free, barrier-free single-predecessor domtree paths.
    if (!cfg.is_irreducible) {
        var dom_locs: std.ArrayListUnmanaged(AccessLoc) = .empty;
        defer dom_locs.deinit(gpa);
        const Frame = struct { bb: BlockId, next_child: usize, undo_mark: usize, saved_parent: ?[]AccessLoc = null };
        var stack: std.ArrayListUnmanaged(Frame) = .empty;
        defer {
            for (stack.items) |fr| {
                if (fr.saved_parent) |sv| gpa.free(sv);
            }
            stack.deinit(gpa);
        }

        const processDomBlock = struct {
            fn run(
                gpa_i: Allocator,
                f: *const Func,
                aa_i: *const AliasCtx,
                uc: []const u32,
                rem: []bool,
                locs: *std.ArrayListUnmanaged(AccessLoc),
                saved_parent: ?*?[]AccessLoc,
                parent_mark: usize,
                bid: BlockId,
                tot: *u32,
            ) Allocator.Error!void {
                const insts = f.blockConst(bid).insts.items;
                const n_non_term = if (insts.len > 0) insts.len - 1 else 0;
                for (insts[0..n_non_term]) |iid| {
                    if (rem[iid.index()]) continue;
                    const inst = f.instConst(iid);
                    if (isDeadLoadBarrier(inst)) {
                        // Snapshot ONLY the parent prefix `[0..parent_mark]` before the first
                        // clear so popping this frame never leaks this block's own pre-barrier
                        // accesses into a sibling subtree.
                        if (saved_parent) |sp| {
                            if (sp.* == null and parent_mark > 0) {
                                assert(locs.items.len >= parent_mark);
                                sp.* = try gpa_i.dupe(AccessLoc, locs.items[0..parent_mark]);
                            }
                        }
                        locs.clearRetainingCapacity();
                        continue;
                    }
                    if (inst.op == .store) {
                        const st = inst.data.store;
                        const sz = f.instConst(st.val).ty.byteSize(f.target);
                        if (sz > 0 and locs.items.len < 64) {
                            try locs.append(gpa_i, .{ .ptr = st.ptr, .off = st.off, .bytes = sz });
                        }
                    } else if (inst.op == .load) {
                        const ld = inst.data.load;
                        const sz = inst.ty.byteSize(f.target);
                        if (sz == 0) continue;
                        var covered = false;
                        for (locs.items) |loc| {
                            if (loc.bytes >= sz and aa_i.sameExactLoc(ld.ptr, ld.off, loc.ptr, loc.off)) {
                                covered = true;
                                break;
                            }
                        }
                        if (covered and uc[iid.index()] == 0) {
                            rem[iid.index()] = true;
                            tot.* += 1;
                        } else if (locs.items.len < 64) {
                            try locs.append(gpa_i, .{ .ptr = ld.ptr, .off = ld.off, .bytes = sz });
                        }
                    }
                }
            }
        }.run;

        const root = BlockId.fromIndex(0);
        try processDomBlock(gpa, func, &aa, use_counts, removed_flag, &dom_locs, null, 0, root, &total_removed);
        try stack.append(gpa, .{ .bb = root, .next_child = 0, .undo_mark = 0 });

        while (stack.items.len > 0) {
            const top = &stack.items[stack.items.len - 1];
            const children = cfg.domChildren(top.bb);
            if (top.next_child < children.len) {
                const child = children[top.next_child];
                top.next_child += 1;
                const preds = cfg.preds(child);
                const can_inherit = preds.len == 1 and preds[0] == top.bb;
                const mark = dom_locs.items.len;
                var saved: ?[]AccessLoc = null;
                if (!can_inherit) {
                    if (mark > 0) {
                        saved = try gpa.dupe(AccessLoc, dom_locs.items);
                        dom_locs.clearRetainingCapacity();
                    }
                }
                errdefer if (saved) |sv| gpa.free(sv);
                try processDomBlock(gpa, func, &aa, use_counts, removed_flag, &dom_locs, &saved, mark, child, &total_removed);
                try stack.append(gpa, .{ .bb = child, .next_child = 0, .undo_mark = mark, .saved_parent = saved });
            } else {
                const popped = stack.pop().?;
                if (popped.saved_parent) |sv| {
                    dom_locs.clearRetainingCapacity();
                    try dom_locs.appendSlice(gpa, sv);
                    gpa.free(sv);
                } else if (dom_locs.items.len > popped.undo_mark) {
                    dom_locs.items.len = popped.undo_mark;
                }
            }
        }
    }

    if (total_removed > 0) {
        for (cfg.rpo) |bid| {
            const blk = func.blockPtr(bid);
            var write_i: usize = 0;
            for (blk.insts.items) |iid| {
                if (removed_flag[iid.index()]) {
                    func.instPtr(iid).block = .none;
                } else {
                    blk.insts.items[write_i] = iid;
                    write_i += 1;
                }
            }
            blk.insts.items.len = write_i;
        }
    }

    return total_removed;
}

/// Cross-block sinking of non-volatile, non-atomic `.load` instructions from a branching
/// block `B` into a single-predecessor successor `S` when ALL uses of the load are dominated
/// by `S` (and never in `B` or unreachable blocks), with zero memory/trap barriers between
/// the load and `B`'s terminator, and without sinking into a deeper or sibling loop.
///
/// Why: Struct fields like `map.allocator` in `std.AutoHashMap.put` (or cold error-context
/// fields in PostgreSQL) are often loaded in the hot loop body before `if (unlikely_cond)`
/// even though they are only consumed inside the cold successor arm.
pub fn sinkColdLoads(gpa: Allocator, func: *Func, cfg: *const Cfg) Allocator.Error!u32 {
    if (cfg.rpo.len <= 1 or cfg.is_irreducible) return 0;

    const num_insts = func.insts.items.len;
    const num_blocks = func.blocks.items.len;
    if (num_insts == 0) return 0;

    const reachable = try gpa.alloc(bool, num_blocks);
    defer gpa.free(reachable);
    @memset(reachable, false);
    for (cfg.rpo) |bid| reachable[bid.index()] = true;

    // Build CSR list of user instructions per operand across ALL blocks (including unreachable
    // blocks so `verify.verify` never sees a dominance violation on a dead edge).
    const use_counts = try gpa.alloc(u32, num_insts);
    defer gpa.free(use_counts);
    @memset(use_counts, 0);
    const CountCtx = struct {
        counts: []u32,
        fn visit(self: *@This(), id: InstId) error{}!void {
            if (id != .none and id.index() < self.counts.len) self.counts[id.index()] +|= 1;
        }
    };
    var count_ctx: CountCtx = .{ .counts = use_counts };
    for (func.blocks.items) |*blk| {
        for (blk.insts.items) |iid| {
            func.forEachOperand(func.instConst(iid), &count_ctx, error{}, CountCtx.visit) catch unreachable;
        }
    }

    const use_off = try gpa.alloc(u32, num_insts + 1);
    defer gpa.free(use_off);
    use_off[0] = 0;
    for (0..num_insts) |ii| use_off[ii + 1] = use_off[ii] + use_counts[ii];
    const use_buf = try gpa.alloc(InstId, use_off[num_insts]);
    defer gpa.free(use_buf);
    @memset(use_counts, 0);
    const FillCtx = struct {
        off: []const u32,
        counts: []u32,
        buf: []InstId,
        user: InstId = .none,
        fn visit(self: *@This(), id: InstId) error{}!void {
            if (id == .none or id.index() >= self.counts.len) return;
            const pos = self.off[id.index()] + self.counts[id.index()];
            self.buf[pos] = self.user;
            self.counts[id.index()] += 1;
        }
    };
    var fill_ctx: FillCtx = .{ .off = use_off, .counts = use_counts, .buf = use_buf };
    for (func.blocks.items) |*blk| {
        for (blk.insts.items) |iid| {
            fill_ctx.user = iid;
            func.forEachOperand(func.instConst(iid), &fill_ctx, error{}, FillCtx.visit) catch unreachable;
        }
    }

    var total_sunk: u32 = 0;
    var ri: usize = cfg.rpo.len;
    while (ri > 0) {
        ri -= 1;
        const bid = cfg.rpo[ri];
        const blk = func.blockConst(bid);
        if (blk.insts.items.len < 2) continue;
        const tid = blk.insts.items[blk.insts.items.len - 1];
        const term = func.instConst(tid);
        if (term.op != .br_if) continue;
        const br = func.getBrIf(term.data.br_if.payload);
        if (br.then_bb == br.else_bb) continue;

        const b_loop = cfg.block_loop[bid.index()];
        var cands: [2]BlockId = .{ .none, .none };
        var n_cands: usize = 0;
        for ([_]BlockId{ br.then_bb, br.else_bb }) |s| {
            if (s == bid or !reachable[s.index()]) continue;
            if (cfg.preds(s).len != 1 or cfg.preds(s)[0] != bid) continue;
            if (!isSameOrAncestorLoop(cfg, cfg.block_loop[s.index()], b_loop)) continue;
            cands[n_cands] = s;
            n_cands += 1;
        }
        if (n_cands == 0) continue;

        // Scan backwards from the terminator, stopping at the first memory/trap/sync barrier.
        const n_non_term = blk.insts.items.len - 1;
        var i: usize = n_non_term;
        while (i > 0) {
            i -= 1;
            const iid = func.blockConst(bid).insts.items[i];
            const inst = func.instConst(iid);
            if (isLocalLoadSinkBarrier(inst)) break;
            if (inst.op != .load) continue;
            if (inst.data.load.flags.is_volatile or inst.data.load.flags.is_atomic) continue;
            const uses = use_buf[use_off[iid.index()]..use_off[iid.index() + 1]];
            if (uses.len == 0) continue;

            var target: BlockId = .none;
            for (cands[0..n_cands]) |s| {
                var all_in_s = true;
                for (uses) |u| {
                    const u_bb = func.instConst(u).block;
                    if (u_bb == .none or u_bb == bid or !reachable[u_bb.index()] or !cfg.dominates(s, u_bb)) {
                        all_in_s = false;
                        break;
                    }
                }
                if (all_in_s) {
                    target = s;
                    break;
                }
            }
            if (target == .none) continue;

            _ = func.blockPtr(bid).insts.orderedRemove(i);
            try func.blockPtr(target).insts.insert(gpa, 0, iid);
            func.instPtr(iid).block = target;
            total_sunk += 1;
        }
    }

    return total_sunk;
}
