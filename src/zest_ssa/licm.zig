//! Target-independent Alias Analysis (`BasicAA` + `nocapture`), Local Load-Forwarding/DSE,
//! Loop-Invariant Code Motion (LICM), and loop/sinking facade for ZestSSA (M8).
//!
//! 100% architecture-independent: operates solely on `ir.Func` + `cfg.Cfg`.
//! Re-exports the split pass modules (`alias.zig`, `loop_transform.zig`, `sink.zig`,
//! `loop_iv.zig`) so all existing callers continue importing `licm.zig` unchanged.

const std = @import("std");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;

const ir = @import("ir.zig");
const cfg_mod = @import("cfg.zig");
const simplify_cfg = @import("simplify_cfg.zig");
const alias = @import("alias.zig");
const loop_transform = @import("loop_transform.zig");
const sink = @import("sink.zig");
const loop_iv = @import("loop_iv.zig");

const Func = ir.Func;
const Inst = ir.Inst;
const InstId = ir.InstId;
const BlockId = ir.BlockId;
const SlotId = ir.SlotId;
const Opcode = ir.Opcode;
const ScalarType = ir.ScalarType;
const ExtraRange = ir.ExtraRange;
const Cfg = cfg_mod.Cfg;
const LoopId = cfg_mod.LoopId;
const NaturalLoop = cfg_mod.NaturalLoop;

// Re-exported alias analysis types & helpers (`alias.zig`).
pub const BaseObj = alias.BaseObj;
pub const PtrOrigin = alias.PtrOrigin;
pub const OffsetRange = alias.OffsetRange;
pub const maxNoWrapOffset = alias.maxNoWrapOffset;
pub const nonNegBoundedRange = alias.nonNegBoundedRange;
pub const AliasCtx = alias.AliasCtx;

// Re-exported loop CFG transformations (`loop_transform.zig`).
pub const runLoopUnswitch = loop_transform.runLoopUnswitch;
pub const rotateLoops = loop_transform.rotateLoops;
pub const unrollCountedLoops = loop_transform.unrollCountedLoops;
pub const UnrollJamFactor = loop_transform.UnrollJamFactor;
pub const UnrollJamConfig = loop_transform.UnrollJamConfig;
pub const UnrollJamStats = loop_transform.UnrollJamStats;
pub const unrollAndJamLoops = loop_transform.unrollAndJamLoops;

// Re-exported sinking & dead-load elimination passes (`sink.zig`).
pub const sinkPureInsts = sink.sinkPureInsts;
pub const sinkLocalLoads = sink.sinkLocalLoads;
pub const eliminateDeadSameLocLoads = sink.eliminateDeadSameLocLoads;
pub const sinkColdLoads = sink.sinkColdLoads;

// Re-exported loop IV strength reduction & idiom recognition (`loop_iv.zig`).
pub const strengthReduceScaledIvs = loop_iv.strengthReduceScaledIvs;
pub const strengthReduceMulIvs = loop_iv.strengthReduceMulIvs;
pub const recognizeZeroFillLoops = loop_iv.recognizeZeroFillLoops;

pub const Stats = struct {
    loads_forwarded: u32 = 0,
    loads_promoted: u32 = 0,
    stores_sunk: u32 = 0,
    dead_stores_removed: u32 = 0,
    insts_hoisted: u32 = 0,
    loads_hoisted: u32 = 0,
    diamonds_hoisted: u32 = 0,
    loops_unswitched: u32 = 0,
    preheaders_created: u32 = 0,

    pub fn changedAny(self: Stats) bool {
        return self.loads_forwarded > 0 or
            self.loads_promoted > 0 or
            self.stores_sunk > 0 or
            self.dead_stores_removed > 0 or
            self.insts_hoisted > 0 or
            self.loads_hoisted > 0 or
            self.diamonds_hoisted > 0 or
            self.loops_unswitched > 0 or
            self.preheaders_created > 0;
    }

    pub fn cfgChanged(self: Stats) bool {
        return self.diamonds_hoisted > 0 or
            self.loops_unswitched > 0 or
            self.preheaders_created > 0 or
            self.stores_sunk > 0;
    }
};

/// Runs M8 passes on `func`:
/// 1. Local redundant load forwarding & dead store elimination (BasicAA + nocapture)
/// 2. Innermost-first Loop-Invariant Code Motion (pure ops, expensive consts, alias-free loads)
/// 3. SSA-sound Loop Unswitching on loop-invariant `br_if` conditions
pub fn run(gpa: Allocator, func: *Func, cfg_ptr: *Cfg) Allocator.Error!Stats {
    var stats: Stats = .{};
    if (func.blocks.items.len == 0) return stats;

    // 1. Local redundant load forwarding & dead store elimination.
    {
        var aa = try AliasCtx.compute(gpa, func, cfg_ptr);
        defer aa.deinit(gpa);
        try runLocalMemOpt(gpa, func, cfg_ptr, &aa, &stats);
    }

    // 2. Ensure dedicated preheaders for single-entry natural loops before LICM & scalar
    //    promotion. Per-loop single-entry checks inside `ensureLoopPreheaders` guarantee
    //    soundness even when an unrelated part of the function (e.g. a labeled-switch state
    //    machine like `std.zig.Tokenizer.next`) contains an irreducible cycle.
    if (cfg_ptr.loops.len > 0 and cfg_ptr.loops.len <= 64) {
        if (try ensureLoopPreheaders(gpa, func, cfg_ptr, &stats)) {
            cfg_ptr.deinit(gpa);
            cfg_ptr.* = try Cfg.compute(gpa, func);
        }
    }

    // 3. LICM over single-entry natural loops (innermost-first), fault-safe pure multi-block
    //    diamond hoisting (e.g. `HashMap.capacity()`), and loop-carried scalar promotion
    //    (hoisting header loads and, when alias-free & exit-dominated, sinking stores to exits).
    if (cfg_ptr.loops.len > 0) {
        const prev_hoisted = stats.loads_hoisted;
        const prev_promoted = stats.loads_promoted;
        try runLicm(gpa, func, cfg_ptr, &stats);
        if (!cfg_ptr.is_irreducible and try hoistPureDiamonds(gpa, func, cfg_ptr, &stats)) {
            // Re-run scalar LICM immediately so instructions consuming the hoisted diamond
            // result (e.g. `zext(cap)` / `end = metadata + cap`) move to the new preheader
            // and expose loop-invariant conditions to loop unswitching in the same pass.
            try runLicm(gpa, func, cfg_ptr, &stats);
        }
        var promote_rounds: usize = 0;
        while (promote_rounds < 4) : (promote_rounds += 1) {
            if (!try promoteLoopMemory(gpa, func, cfg_ptr, &stats)) break;
            cfg_ptr.deinit(gpa);
            cfg_ptr.* = try Cfg.compute(gpa, func);
        }
        // Forward newly hoisted/preheader loads against dominating stores in the same preheader block!
        if (stats.loads_hoisted > prev_hoisted or stats.loads_promoted > prev_promoted) {
            var aa = try AliasCtx.compute(gpa, func, cfg_ptr);
            defer aa.deinit(gpa);
            try runLocalMemOpt(gpa, func, cfg_ptr, &aa, &stats);
        }
    }

    // 4. Loop Unswitching on loop-invariant `br_if` conditions (bounded by non-cold block
    //    count so ReleaseSafe cold panic blocks don't block unswitching hot loops).
    if (cfg_ptr.loops.len > 0 and !cfg_ptr.is_irreducible and func.blocks.items.len <= 512) {
        var hot_blocks: usize = 0;
        for (func.blocks.items) |*blk| {
            const is_cold = if (blk.terminator()) |tid| blk_c: {
                const top = func.instConst(tid).op;
                break :blk_c (top == .trap or top == .unreach);
            } else false;
            if (!is_cold) hot_blocks += 1;
        }
        if (hot_blocks <= 180) {
            const unswitched = try runLoopUnswitch(gpa, func, cfg_ptr, &stats);
            if (unswitched) {
                cfg_ptr.deinit(gpa);
                cfg_ptr.* = try Cfg.compute(gpa, func);
            }
        }
    }

    return stats;
}

const MemEntry = struct {
    ptr: InstId,
    off: i32,
    size: u32,
    ty: ScalarType,
    val: InstId,
    /// Non-`.none` if this entry was created by a store that has not yet been read.
    dead_store_candidate: InstId = .none,
};

/// Returns true iff `bid` contains an ordering barrier (volatile/atomic access,
/// fence, atomic RMW, GPU sync, or `.tls_addr`) that blocks all cross-block load
/// forwarding through `bid`. Non-atomic calls, stores, and bulk memory ops are
/// checked per-location in `blockMayClobberLoc` so `const_ro` parameters and
/// uncaptured local slots can forward across intervening calls.
fn blockHasHardBarrier(func: *const Func, bid: BlockId) bool {
    const blk = func.blockConst(bid);
    for (blk.insts.items) |iid| {
        const inst = func.instConst(iid);
        switch (inst.op) {
            .call, .call_indirect, .call_ret2 => continue,
            else => if (inst.memEffect() == .barrier) return true,
        }
    }
    return false;
}

/// Returns true iff any instruction in `bid` may clobber a non-volatile, non-atomic load
/// at `(ptr + off, size)` according to `aa`.
///
/// Handles `.store` and `.vstore_trunc` with exact written byte-range alias queries so
/// disjoint locations can still forward across intervening writes, while conservatively
/// returning `true` for any other `.write` or `.barrier` instruction so future memory-writing
/// opcodes can never silently bypass cross-block clobber detection.
fn blockMayClobberLoc(
    func: *const Func,
    aa: *const AliasCtx,
    bid: BlockId,
    ptr: InstId,
    off: i32,
    size: u32,
) bool {
    const blk = func.blockConst(bid);
    for (blk.insts.items) |iid| {
        const inst = func.instConst(iid);
        switch (inst.op) {
            .store => {
                if (inst.memEffect() == .barrier) return true;
                const val_size = func.instConst(inst.data.store.val).ty.byteSize(func.target);
                if (aa.mayStoreClobber(inst.data.store.ptr, inst.data.store.off, val_size, ptr, off, size, .{})) {
                    return true;
                }
            },
            .vstore_trunc => {
                if (inst.memEffect() == .barrier) return true;
                const vt = inst.data.vstore_trunc;
                const val_bytes = func.instConst(vt.val).ty.byteSize(func.target);
                const store_bytes = (val_bytes / vt.src_elem.byteSize()) * vt.dst_elem.byteSize();
                if (aa.mayStoreClobber(vt.ptr, vt.off, store_bytes, ptr, off, size, .{})) {
                    return true;
                }
            },
            .call, .call_indirect => {
                if (aa.mayCallClobber(func, inst, ptr, off, size, .{})) return true;
            },
            .call_ret2 => {},
            .memcpy, .memmove, .memset => {
                if (inst.memEffect() == .barrier) return true;
                if (!aa.isConstRoPtr(ptr)) return true;
            },
            else => if (inst.memEffect() == .write or inst.memEffect() == .barrier) return true,
        }
    }
    return false;
}

/// Collects all blocks strictly on paths from `idom` (strictly dominating `bid`) to `bid`
/// (including `bid` itself if `bid` is reachable backward from `preds(bid)` via a loop backedge).
/// Returns `null` if any intervening block has a hard memory barrier (call/memcpy/volatile/atomic)
/// or if the search exceeds the bounded budget.
fn collectInterveningBlocks(
    cfg: *const Cfg,
    block_has_barrier: []const bool,
    bid: BlockId,
    idom: BlockId,
    out_buf: *[32]BlockId,
) ?usize {
    if (bid.index() == 0 or idom == .none or idom == bid) return null;
    const preds = cfg.preds(bid);
    if (preds.len == 0) return null;
    if (preds.len == 1 and preds[0] == idom) return 0;

    var vis_len: usize = 0;
    var queue: [32]BlockId = undefined;
    var q_head: usize = 0;
    var q_tail: usize = 0;

    for (preds) |p| {
        if (p == idom) continue;
        if (p.index() == 0) return null;
        if (block_has_barrier[p.index()]) return null;
        var dup = false;
        for (out_buf[0..vis_len]) |v| {
            if (v == p) {
                dup = true;
                break;
            }
        }
        if (dup) continue;
        if (vis_len >= out_buf.len) return null;
        out_buf[vis_len] = p;
        vis_len += 1;
        queue[q_tail] = p;
        q_tail += 1;
    }

    while (q_head < q_tail) : (q_head += 1) {
        const cur = queue[q_head];
        for (cfg.preds(cur)) |p| {
            if (p == idom) continue;
            if (p.index() == 0) return null;
            if (block_has_barrier[p.index()]) return null;
            var dup = false;
            for (out_buf[0..vis_len]) |v| {
                if (v == p) {
                    dup = true;
                    break;
                }
            }
            if (dup) continue;
            if (vis_len >= out_buf.len) return null;
            out_buf[vis_len] = p;
            vis_len += 1;
            queue[q_tail] = p;
            q_tail += 1;
        }
    }
    return vis_len;
}

fn runLocalMemOpt(
    gpa: Allocator,
    func: *Func,
    cfg: *const Cfg,
    aa: *const AliasCtx,
    stats: *Stats,
) Allocator.Error!void {
    const num_insts = func.insts.items.len;
    const num_blocks = func.blocks.items.len;
    const replace = try gpa.alloc(InstId, num_insts);
    defer gpa.free(replace);
    @memset(replace, .none);

    const block_has_barrier = try gpa.alloc(bool, num_blocks);
    defer gpa.free(block_has_barrier);
    for (0..num_blocks) |bi| {
        block_has_barrier[bi] = blockHasHardBarrier(func, BlockId.fromIndex(@intCast(bi)));
    }

    // Flat pool of per-block exit entries so dominated children inherit non-clobbered loads!
    var exit_pool: std.ArrayListUnmanaged(MemEntry) = .empty;
    defer exit_pool.deinit(gpa);
    const exit_start = try gpa.alloc(u32, num_blocks);
    defer gpa.free(exit_start);
    const exit_len = try gpa.alloc(u16, num_blocks);
    defer gpa.free(exit_len);
    @memset(exit_start, 0);
    @memset(exit_len, 0);
    const visited_block = try gpa.alloc(bool, num_blocks);
    defer gpa.free(visited_block);
    @memset(visited_block, false);
    const has_unreach_pred = try cfg.computeHasUnreachPred(gpa, func);
    defer if (has_unreach_pred) |u| gpa.free(u);
    var edge_arg_buf: std.ArrayListUnmanaged(InstId) = .empty;
    defer edge_arg_buf.deinit(gpa);

    var any_replaced = false;
    var entries: [32]MemEntry = undefined;
    var entry_len: usize = 0;
    var out_insts: std.ArrayListUnmanaged(InstId) = .empty;
    defer out_insts.deinit(gpa);

    for (cfg.rpo) |bid| {
        entry_len = 0;
        if (bid.index() != 0) {
            const idom = cfg.idom[bid.index()];
            if (idom != .none and exit_len[idom.index()] > 0) {
                var inter_buf: [32]BlockId = undefined;
                if (collectInterveningBlocks(cfg, block_has_barrier, bid, idom, &inter_buf)) |inter_len| {
                    const st = exit_start[idom.index()];
                    const ln = exit_len[idom.index()];
                    for (exit_pool.items[st .. st + ln]) |e| {
                        var clobbered = false;
                        for (inter_buf[0..inter_len]) |ib| {
                            if (blockMayClobberLoc(func, aa, ib, e.ptr, e.off, e.size)) {
                                clobbered = true;
                                break;
                            }
                        }
                        if (!clobbered and entry_len < entries.len) {
                            var inh = e;
                            inh.dead_store_candidate = .none; // never cross-block DSE!
                            entries[entry_len] = inh;
                            entry_len += 1;
                        }
                    }
                }
            }
            // Cross-block all-predecessors common-value intersection: when EVERY predecessor of
            // `bid` has already been visited in RPO and agrees on the exact live value for
            // `(ptr, off, size, ty)`, inherit it directly (zero new block params).
            const preds = cfg.preds(bid);
            if (preds.len >= 2 and entry_len < entries.len) {
                var all_vis = true;
                for (preds) |p| {
                    if (!visited_block[p.index()] or exit_len[p.index()] == 0) {
                        all_vis = false;
                        break;
                    }
                }
                if (all_vis) {
                    const p0 = preds[0];
                    const s0 = exit_start[p0.index()];
                    const l0 = exit_len[p0.index()];
                    for (exit_pool.items[s0 .. s0 + l0]) |e0| {
                        if (entry_len >= entries.len) break;
                        const vb = func.instConst(e0.val).block;
                        const pb = func.instConst(e0.ptr).block;
                        if (vb == .none or pb == .none) continue;
                        if (!cfg.dominates(vb, bid) or !cfg.dominates(pb, bid)) continue;
                        var matched_all = true;
                        for (preds[1..]) |pk| {
                            const sk = exit_start[pk.index()];
                            const lk = exit_len[pk.index()];
                            var found = false;
                            for (exit_pool.items[sk .. sk + lk]) |ek| {
                                if (ek.val == e0.val and ek.ty == e0.ty and ek.size == e0.size and
                                    aa.sameExactLoc(ek.ptr, ek.off, e0.ptr, e0.off))
                                {
                                    found = true;
                                    break;
                                }
                            }
                            if (!found) {
                                matched_all = false;
                                break;
                            }
                        }
                        if (!matched_all) continue;
                        var dup = false;
                        for (entries[0..entry_len]) |ex| {
                            if (ex.ty == e0.ty and ex.size == e0.size and aa.sameExactLoc(ex.ptr, ex.off, e0.ptr, e0.off)) {
                                dup = true;
                                break;
                            }
                        }
                        if (!dup) {
                            var inh = e0;
                            inh.dead_store_candidate = .none;
                            entries[entry_len] = inh;
                            entry_len += 1;
                        }
                    }
                }
            }
        }
        // Track whether any memory write/call/barrier occurred before the current instruction in `bid`
        // for 2-predecessor differing-value load forwarding.
        var clobbered_before_load = false;
        const can_phi_fwd_2pred: bool = blk_phi: {
            if (bid.index() == 0) break :blk_phi false;
            if (has_unreach_pred) |u| {
                if (u[bid.index()]) break :blk_phi false;
            }
            const preds = cfg.preds(bid);
            if (preds.len != 2) break :blk_phi false;
            const p0 = preds[0];
            const p1 = preds[1];
            if (p0 == p1 or p0 == bid or p1 == bid) break :blk_phi false;
            if (!visited_block[p0.index()] or !visited_block[p1.index()]) break :blk_phi false;
            if (exit_len[p0.index()] == 0 or exit_len[p1.index()] == 0) break :blk_phi false;
            for (preds) |p| {
                const tid = func.blockConst(p).terminator() orelse break :blk_phi false;
                const t = func.instConst(tid);
                switch (t.op) {
                    .jmp => if (t.data.jmp.target != bid) break :blk_phi false,
                    .br_if => {
                        const br = func.getBrIf(t.data.br_if.payload);
                        if ((br.then_bb == bid) == (br.else_bb == bid)) break :blk_phi false;
                    },
                    else => break :blk_phi false,
                }
            }
            break :blk_phi true;
        };
        out_insts.clearRetainingCapacity();
        const orig_insts = try gpa.dupe(InstId, func.blockConst(bid).insts.items);
        defer gpa.free(orig_insts);

        for (orig_insts) |iid| {
            if (any_replaced) {
                simplify_cfg.rewriteOperands(func, iid, replace);
            }
            const inst = func.instConst(iid);

            switch (inst.op) {
                .vload_ext => {
                    if (inst.memEffect() == .barrier) {
                        // Volatile/atomic widened load is an observation barrier: drop forwarding & DSE state.
                        entry_len = 0;
                        clobbered_before_load = true;
                    } else {
                        // Widened vector load reads memory that may overlap any pending store: keep forwarding
                        // values intact but prevent dead-store elimination of earlier stores.
                        for (entries[0..entry_len]) |*e| e.dead_store_candidate = .none;
                    }
                    try out_insts.append(gpa, iid);
                    continue;
                },
                .call_ret2 => {
                    // Pseudo-extract of the 2nd return register of the immediately preceding
                    // `.call`/`.call_indirect`, which already applied alias-precise clobbering.
                    try out_insts.append(gpa, iid);
                    continue;
                },
                .load => {
                    if (inst.data.load.flags.is_volatile or inst.data.load.flags.is_atomic) {
                        // Volatile/atomic load is an observation barrier: do not forward or DSE past it.
                        entry_len = 0;
                        clobbered_before_load = true;
                        try out_insts.append(gpa, iid);
                        continue;
                    }
                    const ptr = inst.data.load.ptr;
                    const off = inst.data.load.off;
                    const size = inst.ty.byteSize(func.target);
                    const load_ty = inst.ty;

                    const FwdKind = union(enum) {
                        none,
                        exact: InstId,
                        cast_op: struct { op: ir.Opcode, src: InstId },
                        subword_le: struct { src: InstId, src_ty: ScalarType, shift_bits: u64 },
                    };
                    var fwd: FwdKind = .none;
                    for (entries[0..entry_len]) |*e| {
                        if (fwd == .none and aa.sameExactLoc(e.ptr, e.off, ptr, off)) {
                            if (e.ty == load_ty) {
                                fwd = .{ .exact = e.val };
                                e.dead_store_candidate = .none;
                                continue;
                            }
                            if (e.size == size and size > 0) {
                                const ptr_int_ty: ScalarType = if (func.target.ptr_bits == 32) .i32 else .i64;
                                if (e.ty == ptr_int_ty and load_ty == .ptr) {
                                    fwd = .{ .cast_op = .{ .op = .int_to_ptr, .src = e.val } };
                                    e.dead_store_candidate = .none;
                                    continue;
                                } else if (e.ty == .ptr and load_ty == ptr_int_ty) {
                                    fwd = .{ .cast_op = .{ .op = .ptr_to_int, .src = e.val } };
                                    e.dead_store_candidate = .none;
                                    continue;
                                } else if ((e.ty == .i64 and load_ty == .f64) or (e.ty == .f64 and load_ty == .i64) or
                                    (e.ty == .i32 and load_ty == .f32) or (e.ty == .f32 and load_ty == .i32))
                                {
                                    fwd = .{ .cast_op = .{ .op = .bitcast, .src = e.val } };
                                    e.dead_store_candidate = .none;
                                    continue;
                                }
                            }
                        }
                        if (fwd == .none and func.target.endian == .little and
                            e.ty.isInt() and e.ty != .i1 and e.ty != .i128 and
                            load_ty.isInt() and load_ty != .i1 and load_ty != .i128 and
                            size > 0 and size < e.size)
                        {
                            if (aa.exactByteDelta(e.ptr, e.off, ptr, off)) |delta| {
                                if (delta >= 0 and delta + @as(i128, size) <= @as(i128, e.size)) {
                                    fwd = .{ .subword_le = .{
                                        .src = e.val,
                                        .src_ty = e.ty,
                                        .shift_bits = @intCast(delta * 8),
                                    } };
                                    e.dead_store_candidate = .none;
                                    continue;
                                }
                            }
                        }
                        if (aa.mayAlias(e.ptr, e.off, e.size, ptr, off, size)) {
                            e.dead_store_candidate = .none;
                        }
                    }

                    switch (fwd) {
                        .exact => |val_id| {
                            replace[iid.index()] = val_id;
                            func.instPtr(iid).block = .none;
                            any_replaced = true;
                            stats.loads_forwarded += 1;
                            continue;
                        },
                        .cast_op => |co| {
                            const p = func.instPtr(iid);
                            p.op = co.op;
                            p.data = .{ .un = .{ .a = co.src } };
                            stats.loads_forwarded += 1;
                            try out_insts.append(gpa, iid);
                            continue;
                        },
                        .subword_le => |sw| {
                            var src_id = sw.src;
                            if (sw.shift_bits > 0) {
                                const sh_c = InstId.fromIndex(@intCast(func.insts.items.len));
                                try func.insts.append(gpa, .{
                                    .op = .iconst,
                                    .ty = sw.src_ty,
                                    .block = bid,
                                    .data = .{ .imm64 = sw.shift_bits },
                                });
                                try out_insts.append(gpa, sh_c);
                                const shifted = InstId.fromIndex(@intCast(func.insts.items.len));
                                try func.insts.append(gpa, .{
                                    .op = .shr_u,
                                    .ty = sw.src_ty,
                                    .block = bid,
                                    .data = .{ .bin = .{ .a = src_id, .b = sh_c } },
                                });
                                try out_insts.append(gpa, shifted);
                                src_id = shifted;
                            }
                            const p = func.instPtr(iid);
                            p.op = .trunc;
                            p.data = .{ .un = .{ .a = src_id } };
                            stats.loads_forwarded += 1;
                            try out_insts.append(gpa, iid);
                            continue;
                        },
                        .none => {},
                    }

                    // 2-predecessor differing-value load forwarding: if both predecessors exit with
                    // a live value of the exact same type at `sameExactLoc`, materialize a block param
                    // on `bid` and forward the load directly (eliminating the reload at merge blocks).
                    if (can_phi_fwd_2pred and !clobbered_before_load and load_ty != .void and iid.index() < replace.len) {
                        const preds = cfg.preds(bid);
                        const p0 = preds[0];
                        const p1 = preds[1];
                        const s0 = exit_start[p0.index()];
                        const l0 = exit_len[p0.index()];
                        const s1 = exit_start[p1.index()];
                        const l1 = exit_len[p1.index()];
                        var v0: InstId = .none;
                        var v1: InstId = .none;
                        for (exit_pool.items[s0 .. s0 + l0]) |e0| {
                            if (e0.ty == load_ty and e0.size == size and aa.sameExactLoc(e0.ptr, e0.off, ptr, off)) {
                                if (func.instConst(e0.val).block != .none) v0 = e0.val;
                                break;
                            }
                        }
                        if (v0 != .none) {
                            for (exit_pool.items[s1 .. s1 + l1]) |e1| {
                                if (e1.ty == load_ty and e1.size == size and aa.sameExactLoc(e1.ptr, e1.off, ptr, off)) {
                                    if (func.instConst(e1.val).block != .none) v1 = e1.val;
                                    break;
                                }
                            }
                        }
                        if (v0 != .none and v1 != .none) {
                            const phi_val = try func.addBlockParam(gpa, bid, load_ty);
                            const pair_preds = [2]BlockId{ p0, p1 };
                            const pair_vals = [2]InstId{ v0, v1 };
                            for (pair_preds, pair_vals) |pb, pv| {
                                const tid = func.blockConst(pb).terminator().?;
                                const t = func.instConst(tid);
                                edge_arg_buf.clearRetainingCapacity();
                                switch (t.op) {
                                    .jmp => {
                                        try edge_arg_buf.appendSlice(gpa, func.extraInsts(t.data.jmp.args));
                                        try edge_arg_buf.append(gpa, pv);
                                        func.instPtr(tid).data.jmp.args = try func.addInstList(gpa, edge_arg_buf.items);
                                    },
                                    .br_if => {
                                        const payload = t.data.br_if.payload;
                                        const br = func.getBrIf(payload);
                                        if (br.then_bb == bid) {
                                            try edge_arg_buf.appendSlice(gpa, func.extraInsts(br.then_args));
                                            try edge_arg_buf.append(gpa, pv);
                                            const nr = try func.addInstList(gpa, edge_arg_buf.items);
                                            func.extra.items[payload + 1] = nr.start;
                                            func.extra.items[payload + 2] = nr.len;
                                        } else {
                                            try edge_arg_buf.appendSlice(gpa, func.extraInsts(br.else_args));
                                            try edge_arg_buf.append(gpa, pv);
                                            const nr = try func.addInstList(gpa, edge_arg_buf.items);
                                            func.extra.items[payload + 4] = nr.start;
                                            func.extra.items[payload + 5] = nr.len;
                                        }
                                    },
                                    else => unreachable,
                                }
                            }
                            replace[iid.index()] = phi_val;
                            func.instPtr(iid).block = .none;
                            any_replaced = true;
                            stats.loads_forwarded += 1;
                            if (entry_len < entries.len) {
                                entries[entry_len] = .{
                                    .ptr = ptr,
                                    .off = off,
                                    .size = size,
                                    .ty = load_ty,
                                    .val = phi_val,
                                    .dead_store_candidate = .none,
                                };
                                entry_len += 1;
                            }
                            continue;
                        }
                    }

                    if (entry_len < entries.len) {
                        entries[entry_len] = .{
                            .ptr = ptr,
                            .off = off,
                            .size = size,
                            .ty = load_ty,
                            .val = iid,
                            .dead_store_candidate = .none,
                        };
                        entry_len += 1;
                    }
                    try out_insts.append(gpa, iid);
                },
                .store => {
                    clobbered_before_load = true;
                    if (inst.data.store.flags.is_volatile or inst.data.store.flags.is_atomic) {
                        entry_len = 0;
                        try out_insts.append(gpa, iid);
                        continue;
                    }
                    const ptr = inst.data.store.ptr;
                    const off = inst.data.store.off;
                    const val_id = inst.data.store.val;
                    const val_ty = func.instConst(val_id).ty;
                    const size = val_ty.byteSize(func.target);

                    // Check for overwritten dead store and invalidate aliasing entries.
                    var keep_e: usize = 0;
                    for (entries[0..entry_len]) |e| {
                        if (e.dead_store_candidate != .none and e.size == size and aa.sameExactLoc(e.ptr, e.off, ptr, off)) {
                            const dead_id = e.dead_store_candidate;
                            for (out_insts.items, 0..) |oi, k| {
                                if (oi == dead_id) {
                                    _ = out_insts.orderedRemove(k);
                                    func.instPtr(dead_id).block = .none;
                                    stats.dead_stores_removed += 1;
                                    break;
                                }
                            }
                            continue;
                        }
                        if (aa.mayStoreClobber(ptr, off, size, e.ptr, e.off, e.size, .{})) {
                            continue;
                        }
                        entries[keep_e] = e;
                        keep_e += 1;
                    }
                    entry_len = keep_e;

                    if (entry_len < entries.len) {
                        entries[entry_len] = .{
                            .ptr = ptr,
                            .off = off,
                            .size = size,
                            .ty = val_ty,
                            .val = val_id,
                            .dead_store_candidate = if (aa.isConstRoPtr(ptr)) .none else iid,
                        };
                        entry_len += 1;
                    }
                    try out_insts.append(gpa, iid);
                },
                .call, .call_indirect => {
                    clobbered_before_load = true;
                    // Preserve `const_ro` entries and non-captured local StackSlots not passed to this call!
                    var keep_e: usize = 0;
                    for (entries[0..entry_len]) |e| {
                        if (!aa.mayCallClobber(func, inst, e.ptr, e.off, e.size, .{})) {
                            entries[keep_e] = e;
                            keep_e += 1;
                        }
                    }
                    entry_len = keep_e;
                    try out_insts.append(gpa, iid);
                },
                .memcpy, .memmove, .memset => {
                    clobbered_before_load = true;
                    if (inst.data.mem_op.flags.is_volatile or inst.data.mem_op.flags.is_atomic) {
                        entry_len = 0;
                    } else {
                        var keep_e: usize = 0;
                        for (entries[0..entry_len]) |e| {
                            if (aa.isConstRoPtr(e.ptr)) {
                                entries[keep_e] = e;
                                keep_e += 1;
                            }
                        }
                        entry_len = keep_e;
                    }
                    try out_insts.append(gpa, iid);
                },
                .ret => {
                    // In `zest_verified` functions, eliminate dead trailing stores to non-captured,
                    // non-arg-area local stack slots: no subsequent load or call in this block reads
                    // them, and the slot dies immediately upon function return.
                    if (aa.zest_verified) {
                        for (entries[0..entry_len]) |e| {
                            if (e.dead_store_candidate == .none) continue;
                            if (e.ptr.index() >= aa.origins.len) continue;
                            const base = aa.origins[e.ptr.index()].base;
                            if (base != .slot) continue;
                            const si = base.slot.index();
                            if (aa.slot_captured[si] or aa.slot_is_arg_area[si]) continue;
                            const dead_id = e.dead_store_candidate;
                            for (out_insts.items, 0..) |oi, k| {
                                if (oi == dead_id) {
                                    _ = out_insts.orderedRemove(k);
                                    func.instPtr(dead_id).block = .none;
                                    stats.dead_stores_removed += 1;
                                    break;
                                }
                            }
                        }
                    }
                    entry_len = 0;
                    try out_insts.append(gpa, iid);
                },
                else => {
                    // Ordering, synchronization, atomic, TLS thunk, and any other write/barrier
                    // instructions clear forwarding & DSE state.
                    const eff = inst.memEffect();
                    if (eff == .barrier or eff == .write) {
                        entry_len = 0;
                        clobbered_before_load = true;
                    }
                    try out_insts.append(gpa, iid);
                },
            }
        }
        const blk = func.blockPtr(bid);
        blk.insts.clearRetainingCapacity();
        try blk.insts.appendSlice(gpa, out_insts.items);
        if (entry_len > 0) {
            exit_start[bid.index()] = @intCast(exit_pool.items.len);
            exit_len[bid.index()] = @intCast(entry_len);
            try exit_pool.appendSlice(gpa, entries[0..entry_len]);
        }
        visited_block[bid.index()] = true;
    }

    // Propagate replacements into any remaining blocks / backedges!
    if (any_replaced) {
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
                simplify_cfg.rewriteOperands(func, iid, replace);
            }
        }
    }
}

fn fitsSignedI32(val: u64) bool {
    const s: i64 = @bitCast(val);
    return s >= std.math.minInt(i32) and s <= std.math.maxInt(i32);
}

fn isHoistablePureOp(inst: *const Inst) bool {
    return switch (inst.op) {
        .fconst => inst.data.imm64 != 0,
        .iconst => !fitsSignedI32(inst.data.imm64),
        // Zero-cost / pseudo / extract ops that do not benefit from loop hoisting.
        .block_param,
        .undef,
        .vzero,
        .stack_addr,
        .arg_addr,
        .call_arg_addr,
        .ret_addr,
        .a64_xpaclri,
        .gpu_mma_extract,
        .gpu_ldmatrix_extract,
        => false,
        else => blk: {
            const t = inst.op.traits();
            break :blk t.mem_effect == .none and !t.may_trap and !t.is_terminator;
        },
    };
}

/// Synthesizes a dedicated `.jmp`-terminated preheader block for every single-entry natural
/// loop whose external entry edges do not already funnel through a single `.jmp` predecessor.
///
/// Why: State-machine loops (e.g. `std.zig.Tokenizer.next`) frequently enter a single-entry
/// loop from a `br_if`, a `br_table` arm, or multiple external blocks (`ext_count >= 2`).
/// Funneling all external entry edges through one fresh `pre_bb` (carrying matching block
/// params) gives `runLicm` and `promoteLoopMemory` a unique dominating insertion point
/// without altering any in-loop backedges.
fn ensureLoopPreheaders(
    gpa: Allocator,
    func: *Func,
    cfg: *const Cfg,
    stats: *Stats,
) Allocator.Error!bool {
    const num_blocks = func.blocks.items.len;
    const in_loop_blk = try gpa.alloc(bool, num_blocks);
    defer gpa.free(in_loop_blk);
    var ext_preds: std.ArrayListUnmanaged(BlockId) = .empty;
    defer ext_preds.deinit(gpa);
    var pre_params: std.ArrayListUnmanaged(InstId) = .empty;
    defer pre_params.deinit(gpa);

    var any_created = false;
    for (cfg.loops, 0..) |*loop, li| {
        const hdr = loop.header;
        if (hdr.index() == 0) continue;
        const lblocks = cfg.loopBlocks(LoopId.fromIndex(@intCast(li)));

        @memset(in_loop_blk, false);
        for (lblocks) |bid| in_loop_blk[bid.index()] = true;

        ext_preds.clearRetainingCapacity();
        for (cfg.preds(hdr)) |p| {
            if (!in_loop_blk[p.index()]) {
                // Deduplicate multi-edge predecessors (e.g. `br_table` with several cases to `hdr`).
                var dup = false;
                for (ext_preds.items) |prev| {
                    if (prev == p) {
                        dup = true;
                        break;
                    }
                }
                if (!dup) try ext_preds.append(gpa, p);
            }
        }
        if (ext_preds.items.len == 0) continue;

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

        // Already has a dedicated `.jmp` preheader if there is a single external `.jmp` pred.
        if (ext_preds.items.len == 1) {
            const term_id = func.blockConst(ext_preds.items[0]).terminator() orelse continue;
            if (func.instConst(term_id).op == .jmp) continue;
        }

        // Verify every external predecessor ends in a rewriteable branch terminator.
        var all_ok = true;
        for (ext_preds.items) |p| {
            const term_id = func.blockConst(p).terminator() orelse {
                all_ok = false;
                break;
            };
            const top = func.instConst(term_id).op;
            if (top != .jmp and top != .br_if and top != .br_table) {
                all_ok = false;
                break;
            }
        }
        if (!all_ok) continue;

        // Create `pre_bb` with block parameters matching `hdr`, then jump unconditionally to `hdr`.
        const pre_bb = try func.addBlock(gpa);
        pre_params.clearRetainingCapacity();
        const hdr_param_count = func.blockConst(hdr).params.items.len;
        for (0..hdr_param_count) |pi| {
            const hp = func.blockConst(hdr).params.items[pi];
            const pty = func.instConst(hp).ty;
            const pp = try func.addBlockParam(gpa, pre_bb, pty);
            try pre_params.append(gpa, pp);
        }
        _ = try func.addJmp(gpa, pre_bb, hdr, pre_params.items);

        // Redirect every external edge targeting `hdr` to `pre_bb`, keeping its existing arg list.
        for (ext_preds.items) |p| {
            const term_id = func.blockConst(p).terminator().?;
            const term = func.instConst(term_id);
            switch (term.op) {
                .jmp => {
                    if (term.data.jmp.target == hdr) {
                        func.instPtr(term_id).data.jmp.target = pre_bb;
                    }
                },
                .br_if => {
                    const payload = term.data.br_if.payload;
                    const br = func.getBrIf(payload);
                    if (br.then_bb == hdr) {
                        func.extra.items[payload + 0] = @backingInt(pre_bb);
                    }
                    if (br.else_bb == hdr) {
                        func.extra.items[payload + 3] = @backingInt(pre_bb);
                    }
                },
                .br_table => {
                    const payload = term.data.br_table.payload;
                    const view = func.getBrTable(payload);
                    if (view.default_bb == hdr) {
                        func.extra.items[payload + 0] = @backingInt(pre_bb);
                    }
                    for (0..view.case_count) |ci| {
                        const off = view.cases_base + @as(u32, @intCast(ci)) * 7;
                        const tgt: BlockId = @fromBackingInt(func.extra.items[off + 4]);
                        if (tgt == hdr) {
                            func.extra.items[off + 4] = @backingInt(pre_bb);
                        }
                    }
                },
                else => unreachable,
            }
        }
        stats.preheaders_created += 1;
        any_created = true;
    }
    return any_created;
}

fn findDedicatedPreheader(
    func: *const Func,
    cfg: *const Cfg,
    loop: *const NaturalLoop,
    lblocks: []const BlockId,
    in_loop_blk: []const bool,
) ?BlockId {
    const hdr = loop.header;
    if (hdr.index() == 0) return null;

    var ext_pred: BlockId = .none;
    var ext_count: usize = 0;
    for (cfg.preds(hdr)) |p| {
        if (!in_loop_blk[p.index()]) {
            ext_pred = p;
            ext_count += 1;
        }
    }
    if (ext_count != 1) return null;

    for (lblocks) |bid| {
        if (bid == hdr) continue;
        for (cfg.preds(bid)) |p| {
            if (!in_loop_blk[p.index()]) return null;
        }
    }

    const p_blk = func.blockConst(ext_pred);
    const term_id = p_blk.terminator() orelse return null;
    const term = func.instConst(term_id);
    if (term.op == .jmp and term.data.jmp.target == hdr) {
        return ext_pred;
    }
    return null;
}

fn runLicm(
    gpa: Allocator,
    func: *Func,
    cfg: *const Cfg,
    stats: *Stats,
) Allocator.Error!void {
    var aa = try AliasCtx.compute(gpa, func, cfg);
    defer aa.deinit(gpa);

    const num_blocks = func.blocks.items.len;
    const num_insts = func.insts.items.len;

    const in_loop_blk = try gpa.alloc(bool, num_blocks);
    defer gpa.free(in_loop_blk);
    const in_loop_def = try gpa.alloc(bool, num_insts);
    defer gpa.free(in_loop_def);

    const StoreInfo = struct { ptr: InstId, off: i32, size: u32 };
    var loop_stores: std.ArrayListUnmanaged(StoreInfo) = .empty;
    defer loop_stores.deinit(gpa);
    var loop_calls: std.ArrayListUnmanaged(InstId) = .empty;
    defer loop_calls.deinit(gpa);

    // Process loops innermost-first (reverse of `cfg.loops` which is outer-to-inner).
    var li: usize = cfg.loops.len;
    while (li > 0) {
        li -= 1;
        const loop = &cfg.loops[li];
        const lblocks = cfg.loopBlocks(LoopId.fromIndex(@intCast(li)));

        @memset(in_loop_blk, false);
        @memset(in_loop_def, false);
        loop_stores.clearRetainingCapacity();
        loop_calls.clearRetainingCapacity();

        var has_any_call = false;
        var has_atomic_or_volatile = false;
        var has_opaque_non_atomic_write = false;

        for (lblocks) |bid| {
            in_loop_blk[bid.index()] = true;
            const blk = func.blockConst(bid);
            for (blk.params.items) |pid| in_loop_def[pid.index()] = true;
            for (blk.insts.items) |iid| {
                in_loop_def[iid.index()] = true;
                const inst = func.instConst(iid);
                switch (inst.op) {
                    .store => {
                        if (inst.memEffect() == .barrier) {
                            has_atomic_or_volatile = true;
                        }
                        const vty = func.instConst(inst.data.store.val).ty;
                        try loop_stores.append(gpa, .{
                            .ptr = inst.data.store.ptr,
                            .off = inst.data.store.off,
                            .size = vty.byteSize(func.target),
                        });
                    },
                    .call, .call_indirect => {
                        has_any_call = true;
                        try loop_calls.append(gpa, iid);
                    },
                    // Pseudo-extract of 2nd return register; preceding `.call` is tracked in `loop_calls`.
                    .call_ret2 => {},
                    .memcpy, .memmove, .memset => {
                        if (inst.memEffect() == .barrier) {
                            has_atomic_or_volatile = true;
                        } else {
                            has_opaque_non_atomic_write = true;
                        }
                    },
                    else => switch (inst.memEffect()) {
                        .barrier => has_atomic_or_volatile = true,
                        .write => has_opaque_non_atomic_write = true,
                        .none, .read => {},
                    },
                }
            }
        }

        const pre_bb = findDedicatedPreheader(func, cfg, loop, lblocks, in_loop_blk) orelse continue;
        // Guard: skip if any unreachable block still targets `loop.header` (adding a header
        // block param would leave an unreachable edge with mismatched arg count).
        if (cfg.hasUnreachablePredTargeting(func, loop.header)) continue;

        // Sort loop blocks in RPO order so dominating loop defs are checked first.
        var rpo_lblocks: std.ArrayListUnmanaged(BlockId) = .empty;
        defer rpo_lblocks.deinit(gpa);
        for (cfg.rpo) |bid| {
            if (in_loop_blk[bid.index()]) try rpo_lblocks.append(gpa, bid);
        }

        var hoisted_budget: u32 = 0;
        const max_hoist_per_loop: u32 = if (has_any_call) 4 else 12;

        var round: usize = 0;
        while (round < 6 and hoisted_budget < max_hoist_per_loop) : (round += 1) {
            var changed_round = false;

            for (rpo_lblocks.items) |bid| {
                const is_hdr = (bid == loop.header);
                var hdr_prefix_may_trap = false;
                var idx: usize = 0;
                while (idx < func.blockConst(bid).insts.items.len and hoisted_budget < max_hoist_per_loop) {
                    const iid = func.blockConst(bid).insts.items[idx];
                    const inst = func.instConst(iid);
                    if (inst.op.isTerminator()) {
                        idx += 1;
                        continue;
                    }

                    // Track whether any earlier instruction in `loop.header` may trap/exit/write/barrier
                    // (including `.tls_addr`, volatile/atomic loads, calls, stores, fences, and traps).
                    const inst_traits = inst.op.traits();
                    const inst_eff = inst.memEffect();
                    const inst_may_trap_or_effect = inst_traits.may_trap or inst_eff == .write or inst_eff == .barrier;

                    // Check if every operand is loop-invariant (or an in-loop small `iconst` we can co-hoist).
                    const OpCheck = struct {
                        func: *const Func,
                        in_loop_def: []const bool,
                        all_inv: bool = true,
                        small_consts: [4]InstId = .{ .none, .none, .none, .none },
                        small_len: usize = 0,

                        fn visit(c: *@This(), op_id: InstId) error{}!void {
                            if (op_id == .none or !c.all_inv) return;
                            if (!c.in_loop_def[op_id.index()]) return;
                            const oi = c.func.instConst(op_id);
                            if (oi.op == .iconst and fitsSignedI32(oi.data.imm64) and c.small_len < c.small_consts.len) {
                                for (c.small_consts[0..c.small_len]) |prev| {
                                    if (prev == op_id) return;
                                }
                                c.small_consts[c.small_len] = op_id;
                                c.small_len += 1;
                                return;
                            }
                            c.all_inv = false;
                        }
                    };
                    var oc: OpCheck = .{ .func = func, .in_loop_def = in_loop_def };
                    func.forEachOperand(inst, &oc, error{}, OpCheck.visit) catch unreachable;
                    if (!oc.all_inv) {
                        if (is_hdr and inst_may_trap_or_effect) hdr_prefix_may_trap = true;
                        idx += 1;
                        continue;
                    }

                    var can_hoist = false;
                    var is_load = false;
                    if (isHoistablePureOp(inst)) {
                        // Avoid hoisting cheap 1-inst address/zero ops across calls (prevents spills).
                        const skip_across_call = has_any_call and switch (inst.op) {
                            .stack_addr, .arg_addr, .vzero => true,
                            else => false,
                        };
                        if (!skip_across_call) can_hoist = true;
                    } else if (inst.op == .load and !inst.data.load.flags.is_volatile and !inst.data.load.flags.is_atomic) {
                        const ptr = inst.data.load.ptr;
                        const off = inst.data.load.off;
                        const size = inst.ty.byteSize(func.target);
                        const orig = aa.origins[ptr.index()];

                        // 1. Fault-safety: either in header before any trapping/effectful instruction,
                        //    an in-bounds read from a local StackSlot, an in-bounds alignment-safe read
                        //    from a non-optional Core Zest single-item pointer param, or already
                        //    dereferenced at the exact same location before `pre_bb`.
                        const fault_safe = (is_hdr and !hdr_prefix_may_trap) or blk_fs: {
                            if (orig.base == .slot and orig.off != null) {
                                const slot_sz = func.slots.items[orig.base.slot.index()].size;
                                const lo: i128 = @as(i128, orig.off.?) + @as(i128, off);
                                if (lo >= 0 and lo + @as(i128, size) <= @as(i128, slot_sz)) break :blk_fs true;
                            }
                            if (isProvenDereferenceableParamLoad(func, &aa, inst)) break :blk_fs true;
                            if (isLocationDereferencedBeforePreheader(func, cfg, &aa, pre_bb, loop.header, ptr, off, size, inst.data.load.flags.alignment())) {
                                break :blk_fs true;
                            }
                            break :blk_fs false;
                        };

                        // 2. Alias-safety against every writer/call/barrier in the loop.
                        const alias_safe = fault_safe and blk_as: {
                            if (has_atomic_or_volatile) break :blk_as false;
                            if (has_opaque_non_atomic_write and !aa.isConstRoPtr(ptr)) break :blk_as false;
                            for (loop_calls.items) |call_iid| {
                                if (aa.mayCallClobber(func, func.instConst(call_iid), ptr, off, size, inst.data.load.flags)) {
                                    break :blk_as false;
                                }
                            }
                            for (loop_stores.items) |st| {
                                if (aa.mayStoreClobber(st.ptr, st.off, st.size, ptr, off, size, inst.data.load.flags)) {
                                    break :blk_as false;
                                }
                            }
                            break :blk_as true;
                        };
                        if (alias_safe) {
                            can_hoist = true;
                            is_load = true;
                        }
                    }

                    if (!can_hoist) {
                        if (is_hdr and inst_may_trap_or_effect) hdr_prefix_may_trap = true;
                        idx += 1;
                        continue;
                    }

                    // Co-hoist any small `iconst` operands needed by this instruction first!
                    for (oc.small_consts[0..oc.small_len]) |cid| {
                        const c_blk = func.instConst(cid).block;
                        removeInstFromBlock(func, c_blk, cid);
                        try insertBeforeTerminator(gpa, func, pre_bb, cid);
                        in_loop_def[cid.index()] = false;
                        // Re-sync `idx` if `c_blk == bid` and `cid` was earlier in `bid`.
                        if (c_blk == bid) {
                            var found: usize = 0;
                            for (func.blockConst(bid).insts.items, 0..) |x, xi| {
                                if (x == iid) {
                                    found = xi;
                                    break;
                                }
                            }
                            idx = found;
                        }
                    }

                    // Move `iid` out of `bid` into `pre_bb` right before `pre_bb`'s terminator.
                    _ = func.blockPtr(bid).insts.orderedRemove(idx);
                    try insertBeforeTerminator(gpa, func, pre_bb, iid);
                    in_loop_def[iid.index()] = false;
                    hoisted_budget += 1;
                    stats.insts_hoisted += 1;
                    if (is_load) stats.loads_hoisted += 1;
                    changed_round = true;
                }
            }
            if (!changed_round) break;
        }
    }
}

/// Returns true iff `[ptr + off .. ptr + off + size)` is proven already dereferenced with
/// at least `req_align` alignment and without any intervening call, volatile, or atomic memory
/// operation (which could free/unmap memory or release ownership to another thread) either:
/// - along the unique single-predecessor straight-line chain ending at `pre_bb`, or
/// - in the safe prefix of `loop_hdr` (before the first trapping/effectful op).
fn isLocationDereferencedBeforePreheader(
    func: *const Func,
    cfg: *const Cfg,
    aa: *const AliasCtx,
    pre_bb: BlockId,
    loop_hdr: BlockId,
    ptr: InstId,
    off: i32,
    size: u32,
    req_align: u32,
) bool {
    if (size == 0) return false;
    // 1. Check safe prefix of `loop_hdr` (always executes unconditionally on loop entry).
    //    Stop at any trapping/effectful op or any non-matching load that is not a proven
    //    in-bounds local stack-slot load (which could itself fault before reaching a later load).
    for (func.blockConst(loop_hdr).insts.items) |iid| {
        const inst = func.instConst(iid);
        if (inst.op == .load) {
            if (inst.memEffect() == .barrier) break;
            if (inst.ty.byteSize(func.target) >= size and
                inst.data.load.flags.alignment() >= req_align and
                aa.sameExactLoc(inst.data.load.ptr, inst.data.load.off, ptr, off))
            {
                return true;
            }
            if (!isProvenInBoundsSlotLoad(func, aa, inst)) break;
            continue;
        }
        const t = inst.op.traits();
        const eff = inst.memEffect();
        if (inst.op == .vload_ext or t.may_trap or t.is_terminator or eff == .write or eff == .barrier) break;
    }
    // 2. Walk backwards through `pre_bb` and any unique single-predecessor ancestors,
    //    stopping immediately at any call, volatile/atomic memory op, or barrier (including
    //    `.tls_addr`, which might release ownership or deallocate `ptr`), or multi-pred join.
    var cur = pre_bb;
    var steps: usize = 0;
    while (steps < 16) : (steps += 1) {
        const insts = func.blockConst(cur).insts.items;
        var i: usize = insts.len;
        while (i > 0) {
            i -= 1;
            const inst = func.instConst(insts[i]);
            switch (inst.op) {
                .call, .call_indirect => if (!aa.isConstRoPtr(ptr)) return false,
                // Pseudo-extract of 2nd return register; preceding `.call` is checked above.
                .call_ret2 => {},
                .load => {
                    if (inst.memEffect() == .barrier) return false;
                    if (inst.ty.byteSize(func.target) >= size and
                        inst.data.load.flags.alignment() >= req_align and
                        aa.sameExactLoc(inst.data.load.ptr, inst.data.load.off, ptr, off))
                    {
                        return true;
                    }
                },
                .store => {
                    if (inst.memEffect() == .barrier) return false;
                    const st_sz = func.instConst(inst.data.store.val).ty.byteSize(func.target);
                    if (st_sz >= size and
                        inst.data.store.flags.alignment() >= req_align and
                        aa.sameExactLoc(inst.data.store.ptr, inst.data.store.off, ptr, off))
                    {
                        return true;
                    }
                },
                else => {
                    if (inst.memEffect() == .barrier) return false;
                },
            }
        }
        const preds = cfg.preds(cur);
        if (preds.len != 1) break;
        const next = preds[0];
        if (next == cur) break;
        cur = next;
    }
    return false;
}

fn isDiamondPureConst(op: Opcode) bool {
    return switch (op) {
        .iconst, .fconst, .vzero, .undef => true,
        else => false,
    };
}

fn isDiamondPureOp(inst: *const Inst) bool {
    return switch (inst.op) {
        .iconst, .fconst, .vzero, .undef, .stack_addr, .sym_addr, .arg_addr => true,
        else => isHoistablePureOp(inst),
    };
}

/// Returns true iff `inst` (a non-volatile, non-atomic `.load`) reads strictly in-bounds
/// and alignment-safely from a Core Zest verified non-optional single-item pointer parameter
/// (`*T` / `*const T` / `sret`). Always returns `false` for slices, optional pointers, and
/// plain Zig functions.
fn isProvenDereferenceableParamLoad(func: *const Func, aa: *const AliasCtx, inst: *const Inst) bool {
    assert(inst.op == .load);
    if (!aa.zest_verified) return false;
    if (inst.data.load.flags.is_volatile or inst.data.load.flags.is_atomic) return false;
    const ptr = inst.data.load.ptr;
    if (ptr.index() >= aa.origins.len) return false;
    const orig = aa.origins[ptr.index()];
    if (orig.base != .param or orig.off == null) return false;
    const pidx = orig.base.param;
    if (pidx >= func.param_deref.len) return false;
    const dinfo = func.param_deref[pidx];
    if (dinfo.bytes == 0) return false;
    const size = inst.ty.byteSize(func.target);
    if (size == 0) return false;
    const lo: i128 = @as(i128, orig.off.?) + @as(i128, inst.data.load.off);
    if (lo < 0 or lo + @as(i128, size) > @as(i128, dinfo.bytes)) return false;
    if (inst.data.load.flags.align_log2 > dinfo.align_log2) return false;
    const req_align: i128 = @as(i128, 1) << inst.data.load.flags.align_log2;
    return @mod(lo, req_align) == 0;
}

fn isProvenInBoundsSlotLoad(func: *const Func, aa: *const AliasCtx, inst: *const Inst) bool {
    assert(inst.op == .load);
    if (inst.data.load.flags.is_volatile or inst.data.load.flags.is_atomic) return false;
    const ptr = inst.data.load.ptr;
    if (ptr.index() >= aa.origins.len) return false;
    const orig = aa.origins[ptr.index()];
    if (orig.base != .slot or orig.off == null) return false;
    const size = inst.ty.byteSize(func.target);
    const slot_sz = func.slots.items[orig.base.slot.index()].size;
    const lo: i128 = @as(i128, orig.off.?) + @as(i128, inst.data.load.off);
    return lo >= 0 and lo + @as(i128, size) <= @as(i128, slot_sz);
}

fn instMayTrapOrEffectForDiamond(func: *const Func, aa: *const AliasCtx, inst: *const Inst) bool {
    if (inst.op == .load) return !isProvenInBoundsSlotLoad(func, aa, inst);
    const t = inst.op.traits();
    return inst.memEffect() != .none or t.may_trap or t.is_terminator;
}

/// Returns true iff every execution entering `loop_hdr` is guaranteed to reach `cond_bb`
/// (and reach `cond_bb`'s terminator) along a finite loop-internal DAG without executing
/// any trap, call, store, volatile/atomic access, potentially-faulting load, or loop exit.
///
/// Why: hoisting a diamond containing a pointer load (e.g. `if (p == null) 0 else p.capacity`)
/// to a loop's dedicated preheader is only fault-safe when entering the loop unconditionally
/// executes the diamond on the first iteration (protecting 0-trip loops where `p` may be
/// non-null but unmapped when `n == 0`).
fn isGuaranteedExecutedBeforeTrapsOrExits(
    func: *const Func,
    cfg: *const Cfg,
    aa: *const AliasCtx,
    loop_hdr: BlockId,
    cond_bb: BlockId,
    in_loop_blk: []const bool,
) bool {
    if (!cfg.dominates(loop_hdr, cond_bb)) return false;

    var queue: [16]BlockId = undefined;
    var visited: [16]BlockId = undefined;
    var q_head: usize = 0;
    var q_tail: usize = 1;
    var vis_len: usize = 1;
    queue[0] = loop_hdr;
    visited[0] = loop_hdr;

    while (q_head < q_tail) : (q_head += 1) {
        const b = queue[q_head];
        const insts = func.blockConst(b).insts.items;
        if (insts.len == 0) return false;

        // Every non-terminator instruction along the entry prefix (including in `cond_bb`
        // itself before its `br_if`) must be non-trapping and effect-free.
        for (insts[0 .. insts.len - 1]) |iid| {
            if (instMayTrapOrEffectForDiamond(func, aa, func.instConst(iid))) return false;
        }
        if (b == cond_bb) continue;

        const term = func.instConst(insts[insts.len - 1]);
        var succs: [2]BlockId = .{ .none, .none };
        var succ_len: usize = 0;
        switch (term.op) {
            .jmp => {
                succs[0] = term.data.jmp.target;
                succ_len = 1;
            },
            .br_if => {
                const br = func.getBrIf(term.data.br_if.payload);
                succs[0] = br.then_bb;
                succs[1] = br.else_bb;
                succ_len = 2;
            },
            else => return false,
        }

        const b_rpo = cfg.rpo_index[b.index()];
        for (succs[0..succ_len]) |s| {
            if (!in_loop_blk[s.index()]) return false;
            if (s == loop_hdr) return false;
            if (cfg.rpo_index[s.index()] <= b_rpo) return false;
            var seen = false;
            for (visited[0..vis_len]) |v| {
                if (v == s) {
                    seen = true;
                    break;
                }
            }
            if (!seen) {
                if (vis_len >= visited.len) return false;
                visited[vis_len] = s;
                vis_len += 1;
                queue[q_tail] = s;
                q_tail += 1;
            }
        }
    }
    return true;
}

fn isSinglePredDiamondArm(
    func: *const Func,
    cfg: *const Cfg,
    arm_bb: BlockId,
    cond_bb: BlockId,
    loop_hdr: BlockId,
    in_loop_blk: []const bool,
) ?BlockId {
    if (arm_bb == loop_hdr or arm_bb == cond_bb) return null;
    if (!in_loop_blk[arm_bb.index()]) return null;
    const preds = cfg.preds(arm_bb);
    if (preds.len != 1 or preds[0] != cond_bb) return null;
    const blk = func.blockConst(arm_bb);
    if (blk.params.items.len != 0) return null;
    const term_id = blk.terminator() orelse return null;
    const term = func.instConst(term_id);
    if (term.op != .jmp) return null;
    const dst = term.data.jmp.target;
    if (dst == arm_bb or dst == cond_bb or dst == loop_hdr) return null;
    if (!in_loop_blk[dst.index()]) return null;
    return dst;
}

fn hasExactTwoPreds(cfg: *const Cfg, bb: BlockId, p0: BlockId, p1: BlockId) bool {
    const preds = cfg.preds(bb);
    if (preds.len != 2) return false;
    return (preds[0] == p0 and preds[1] == p1) or (preds[0] == p1 and preds[1] == p0);
}

/// Hoists small, fault-safe, loop-invariant pure multi-block diamonds and triangles
/// (e.g. `HashMap.capacity()`: `if (metadata == null) 0 else header.capacity`) out of
/// natural loops into their dedicated preheader by splicing the diamond arms directly
/// between `pre_bb` and a newly created join preheader `h_join_bb`.
///
/// Soundness invariants enforced:
/// - `cond_bb` ends with `br_if cond` where `cond` is loop-invariant (`!in_loop_def`).
/// - Shape is a single-entry, single-join diamond (`cond -> arm_t/arm_e -> join`) or
///   triangle (`cond -> join` + `cond -> arm -> join`) whose `join` has ONLY those two
///   predecessors and `1..8` block parameters.
/// - Every instruction in the arms is pure and non-trapping (no divisions, stores, calls,
///   volatile/atomic ops, or traps); non-volatile non-atomic `.load`s are allowed ONLY if
///   they do not alias any write/call in the entire loop AND either are proven dereferenceable
///   before `pre_bb` or `cond_bb` executes unconditionally on loop entry before any trap/exit.
/// - Because `h_join_bb` becomes the new dedicated preheader dominating `loop.header`, moving
///   `join_bb`'s block parameters directly to `h_join_bb` preserves strict SSA dominance across
///   the entire function with zero whole-function operand rewrites and zero dead blocks.
fn hoistPureDiamonds(
    gpa: Allocator,
    func: *Func,
    cfg_ptr: *Cfg,
    stats: *Stats,
) Allocator.Error!bool {
    const MAX_ARM_INSTS: usize = 16;
    const MAX_JOIN_PARAMS: usize = 8;
    const MAX_CONST_CLONES: usize = 16;

    const StoreInfo = struct { ptr: InstId, off: i32, size: u32 };
    var loop_stores: std.ArrayListUnmanaged(StoreInfo) = .empty;
    defer loop_stores.deinit(gpa);
    var loop_calls: std.ArrayListUnmanaged(InstId) = .empty;
    defer loop_calls.deinit(gpa);
    var rpo_lblocks: std.ArrayListUnmanaged(BlockId) = .empty;
    defer rpo_lblocks.deinit(gpa);

    var any_hoisted = false;
    var hoist_round: u32 = 0;
    while (hoist_round < 4) : (hoist_round += 1) {
        const cfg = cfg_ptr;
        if (cfg.loops.len == 0 or cfg.is_irreducible) break;

        var aa = try AliasCtx.compute(gpa, func, cfg);
        defer aa.deinit(gpa);

        const num_blocks = func.blocks.items.len;
        const num_insts = func.insts.items.len;

        const in_loop_blk = try gpa.alloc(bool, num_blocks);
        defer gpa.free(in_loop_blk);
        const in_loop_def = try gpa.alloc(bool, num_insts);
        defer gpa.free(in_loop_def);

        // Count raw incoming successor edges across ALL blocks (including unreachable blocks)
        // because `verify.verify` validates edge-arg counts on unreachable blocks too: clearing
        // `join_bb.params` is only legal when no block outside the two diamond preds targets it.
        const raw_pred_edges = try gpa.alloc(u32, num_blocks);
        defer gpa.free(raw_pred_edges);
        @memset(raw_pred_edges, 0);
        {
            const EdgeCounter = struct {
                counts: []u32,
                fn visit(c: *@This(), target: BlockId, _: ExtraRange) error{}!void {
                    if (target != .none and target.index() < c.counts.len) {
                        c.counts[target.index()] += 1;
                    }
                }
            };
            var ec: EdgeCounter = .{ .counts = raw_pred_edges };
            for (func.blocks.items) |*blk| {
                const tid = blk.terminator() orelse continue;
                func.forEachSuccEdge(func.instConst(tid), &ec, error{}, EdgeCounter.visit) catch unreachable;
            }
        }

        var hoisted_this_round = false;

        // Process loops innermost-first so nested loops hoist out before enclosing loops.
        var li: usize = cfg.loops.len;
        while (li > 0 and !hoisted_this_round) {
            li -= 1;
            const loop = &cfg.loops[li];
            const lblocks = cfg.loopBlocks(LoopId.fromIndex(@intCast(li)));

            @memset(in_loop_blk, false);
            @memset(in_loop_def, false);
            loop_stores.clearRetainingCapacity();
            loop_calls.clearRetainingCapacity();

            var has_atomic_or_volatile = false;
            var has_opaque_non_atomic_write = false;

            for (lblocks) |bid| {
                in_loop_blk[bid.index()] = true;
                const blk = func.blockConst(bid);
                for (blk.params.items) |pid| in_loop_def[pid.index()] = true;
                for (blk.insts.items) |iid| {
                    in_loop_def[iid.index()] = true;
                    const inst = func.instConst(iid);
                    switch (inst.op) {
                        .store => {
                            if (inst.memEffect() == .barrier) {
                                has_atomic_or_volatile = true;
                            }
                            const vty = func.instConst(inst.data.store.val).ty;
                            try loop_stores.append(gpa, .{
                                .ptr = inst.data.store.ptr,
                                .off = inst.data.store.off,
                                .size = vty.byteSize(func.target),
                            });
                        },
                        .call, .call_indirect => {
                            try loop_calls.append(gpa, iid);
                        },
                        // Pseudo-extract of 2nd return register; preceding `.call` is tracked in `loop_calls`.
                        .call_ret2 => {},
                        .memcpy, .memmove, .memset => {
                            if (inst.memEffect() == .barrier) {
                                has_atomic_or_volatile = true;
                            } else {
                                has_opaque_non_atomic_write = true;
                            }
                        },
                        else => switch (inst.memEffect()) {
                            .barrier => has_atomic_or_volatile = true,
                            .write => has_opaque_non_atomic_write = true,
                            .none, .read => {},
                        },
                    }
                }
            }

            const pre_bb = findDedicatedPreheader(func, cfg, loop, lblocks, in_loop_blk) orelse continue;
            // Guard: skip if any unreachable block still targets `loop.header` (adding a header
            // block param would leave an unreachable edge with mismatched arg count).
            if (cfg.hasUnreachablePredTargeting(func, loop.header)) continue;

            rpo_lblocks.clearRetainingCapacity();
            for (cfg.rpo) |bid| {
                if (in_loop_blk[bid.index()]) try rpo_lblocks.append(gpa, bid);
            }

            for (rpo_lblocks.items) |cond_bb| {
                const cond_term_id = func.blockConst(cond_bb).terminator() orelse continue;
                const cond_term = func.instConst(cond_term_id);
                if (cond_term.op != .br_if) continue;

                const cond = cond_term.data.br_if.cond;
                if (cond.index() >= in_loop_def.len or in_loop_def[cond.index()]) continue;
                if (func.instConst(cond).op == .iconst) continue;

                const br = func.getBrIf(cond_term.data.br_if.payload);
                const t_bb = br.then_bb;
                const e_bb = br.else_bb;
                if (t_bb == e_bb) continue;
                if (!in_loop_blk[t_bb.index()] or !in_loop_blk[e_bb.index()]) continue;

                var arm_t: ?BlockId = null;
                var arm_e: ?BlockId = null;
                var join_bb: BlockId = .none;

                const t_dst = isSinglePredDiamondArm(func, cfg, t_bb, cond_bb, loop.header, in_loop_blk);
                const e_dst = isSinglePredDiamondArm(func, cfg, e_bb, cond_bb, loop.header, in_loop_blk);

                if (t_dst != null and e_dst != null and t_dst.? == e_dst.?) {
                    const jb = t_dst.?;
                    if (!hasExactTwoPreds(cfg, jb, t_bb, e_bb)) continue;
                    arm_t = t_bb;
                    arm_e = e_bb;
                    join_bb = jb;
                } else if (t_dst != null and t_dst.? == e_bb and e_bb != loop.header and e_bb != cond_bb) {
                    if (!hasExactTwoPreds(cfg, e_bb, cond_bb, t_bb)) continue;
                    arm_t = t_bb;
                    arm_e = null;
                    join_bb = e_bb;
                } else if (e_dst != null and e_dst.? == t_bb and t_bb != loop.header and t_bb != cond_bb) {
                    if (!hasExactTwoPreds(cfg, t_bb, cond_bb, e_bb)) continue;
                    arm_t = null;
                    arm_e = e_bb;
                    join_bb = t_bb;
                } else {
                    continue;
                }

                if (!cfg.strictlyDominates(cond_bb, join_bb)) continue;
                if (raw_pred_edges[join_bb.index()] != 2) continue;

                const join_params_len = func.blockConst(join_bb).params.items.len;
                if (join_params_len == 0 or join_params_len > MAX_JOIN_PARAMS) continue;

                var total_arm_insts: usize = 0;
                if (arm_t) |at| total_arm_insts += func.blockConst(at).insts.items.len - 1;
                if (arm_e) |ae| total_arm_insts += func.blockConst(ae).insts.items.len - 1;
                if (total_arm_insts > MAX_ARM_INSTS) continue;

                // Validate purity, loop-invariance, alias-safety, and collect any in-loop
                // constant operands (defined outside the arm) that need cloning into `pre_bb`.
                var const_clones: [MAX_CONST_CLONES]InstId = undefined;
                var const_clone_len: usize = 0;
                var needs_uncond_entry = false;
                var diamond_ok = true;

                const ArmOpChecker = struct {
                    func: *const Func,
                    in_loop_def: []const bool,
                    arm_prefix: []const InstId,
                    const_clones: *[MAX_CONST_CLONES]InstId,
                    const_clone_len: *usize,
                    ok: bool = true,

                    fn visit(c: *@This(), op_id: InstId) error{}!void {
                        if (op_id == .none or !c.ok) return;
                        if (op_id.index() >= c.in_loop_def.len or !c.in_loop_def[op_id.index()]) return;
                        for (c.arm_prefix) |prev| {
                            if (prev == op_id) return;
                        }
                        if (isDiamondPureConst(c.func.instConst(op_id).op)) {
                            for (c.const_clones[0..c.const_clone_len.*]) |cc| {
                                if (cc == op_id) return;
                            }
                            if (c.const_clone_len.* >= c.const_clones.len) {
                                c.ok = false;
                                return;
                            }
                            c.const_clones[c.const_clone_len.*] = op_id;
                            c.const_clone_len.* += 1;
                            return;
                        }
                        c.ok = false;
                    }
                };

                const arms = [_]?BlockId{ arm_t, arm_e };
                for (arms) |arm_opt| {
                    const arm_bb = arm_opt orelse continue;
                    const arm_insts = func.blockConst(arm_bb).insts.items;
                    for (arm_insts, 0..) |iid, pos| {
                        const inst = func.instConst(iid);
                        const is_term = (pos + 1 == arm_insts.len);
                        if (!is_term) {
                            if (isDiamondPureOp(inst)) {
                                // Always pure and non-trapping.
                            } else if (inst.op == .load and !inst.data.load.flags.is_volatile and !inst.data.load.flags.is_atomic) {
                                const ptr = inst.data.load.ptr;
                                const off = inst.data.load.off;
                                const size = inst.ty.byteSize(func.target);

                                // Alias-safety against every write/call/barrier in the loop.
                                if (has_atomic_or_volatile) {
                                    diamond_ok = false;
                                    break;
                                }
                                if (has_opaque_non_atomic_write and !aa.isConstRoPtr(ptr)) {
                                    diamond_ok = false;
                                    break;
                                }
                                for (loop_calls.items) |call_iid| {
                                    if (aa.mayCallClobber(func, func.instConst(call_iid), ptr, off, size, inst.data.load.flags)) {
                                        diamond_ok = false;
                                        break;
                                    }
                                }
                                if (!diamond_ok) break;
                                for (loop_stores.items) |st| {
                                    if (aa.mayStoreClobber(st.ptr, st.off, st.size, ptr, off, size, inst.data.load.flags)) {
                                        diamond_ok = false;
                                        break;
                                    }
                                }
                                if (!diamond_ok) break;

                                // Fault-safety: if not proven dereferenceable before `pre_bb`,
                                // require `cond_bb` to execute unconditionally on loop entry.
                                const safe_pre = isProvenInBoundsSlotLoad(func, &aa, inst) or
                                    isProvenDereferenceableParamLoad(func, &aa, inst) or
                                    isLocationDereferencedBeforePreheader(
                                        func,
                                        cfg,
                                        &aa,
                                        pre_bb,
                                        loop.header,
                                        ptr,
                                        off,
                                        size,
                                        inst.data.load.flags.alignment(),
                                    );
                                if (!safe_pre) {
                                    needs_uncond_entry = true;
                                }
                            } else {
                                diamond_ok = false;
                                break;
                            }
                        }

                        var chk: ArmOpChecker = .{
                            .func = func,
                            .in_loop_def = in_loop_def,
                            .arm_prefix = arm_insts[0..pos],
                            .const_clones = &const_clones,
                            .const_clone_len = &const_clone_len,
                        };
                        func.forEachOperand(inst, &chk, error{}, ArmOpChecker.visit) catch unreachable;
                        if (!chk.ok) {
                            diamond_ok = false;
                            break;
                        }
                    }
                    if (!diamond_ok) break;
                }
                if (!diamond_ok) continue;

                // Check direct triangle edge args from `cond_bb` to `join_bb`.
                const direct_args = if (arm_t == null)
                    func.extraInsts(br.then_args)
                else if (arm_e == null)
                    func.extraInsts(br.else_args)
                else
                    &[_]InstId{};
                for (direct_args) |arg_id| {
                    var chk: ArmOpChecker = .{
                        .func = func,
                        .in_loop_def = in_loop_def,
                        .arm_prefix = &.{},
                        .const_clones = &const_clones,
                        .const_clone_len = &const_clone_len,
                    };
                    chk.visit(arg_id) catch unreachable;
                    if (!chk.ok) {
                        diamond_ok = false;
                        break;
                    }
                }
                if (!diamond_ok) continue;

                // Enforce 0-trip fault safety whenever any arm load is not already proven
                // dereferenceable before `pre_bb`.
                if (needs_uncond_entry and !isGuaranteedExecutedBeforeTrapsOrExits(func, cfg, &aa, loop.header, cond_bb, in_loop_blk)) {
                    continue;
                }

                // === Commit diamond hoist into `pre_bb`! ===

                // 1. Clone any referenced in-loop constants into `pre_bb` before its terminator.
                var const_repl: []InstId = &.{};
                defer if (const_repl.len > 0) gpa.free(const_repl);
                if (const_clone_len > 0) {
                    const_repl = try gpa.alloc(InstId, num_insts);
                    @memset(const_repl, .none);
                    for (const_clones[0..const_clone_len]) |cid| {
                        const orig_c = func.instConst(cid).*;
                        const new_cid = InstId.fromIndex(@intCast(func.insts.items.len));
                        try func.insts.append(gpa, .{
                            .op = orig_c.op,
                            .ty = orig_c.ty,
                            .block = pre_bb,
                            .data = orig_c.data,
                        });
                        try insertBeforeTerminator(gpa, func, pre_bb, new_cid);
                        const_repl[cid.index()] = new_cid;
                    }
                }

                // 2. Snapshot `pre_bb`'s edge args to `loop.header` and direct triangle args
                //    before mutating `func.extra`.
                const pre_term_id = func.blockConst(pre_bb).terminator().?;
                const orig_pre_args = try gpa.dupe(InstId, func.extraInsts(func.instConst(pre_term_id).data.jmp.args));
                defer gpa.free(orig_pre_args);

                var mapped_direct_args: [MAX_JOIN_PARAMS]InstId = undefined;
                const mapped_direct_len = direct_args.len;
                for (direct_args, 0..) |arg_id, ai| {
                    mapped_direct_args[ai] = if (const_repl.len > 0 and arg_id.index() < const_repl.len and const_repl[arg_id.index()] != .none)
                        const_repl[arg_id.index()]
                    else
                        arg_id;
                }

                // 3. Create `h_join_bb`, move `join_bb.params` to `h_join_bb.params`, and
                //    terminate `h_join_bb` with `jmp loop.header(orig_pre_args)`.
                const h_join_bb = try func.addBlock(gpa);
                for (func.blockConst(join_bb).params.items) |pid| {
                    try func.blockPtr(h_join_bb).params.append(gpa, pid);
                    func.instPtr(pid).block = h_join_bb;
                }
                func.blockPtr(join_bb).params.clearRetainingCapacity();
                _ = try func.addJmp(gpa, h_join_bb, loop.header, orig_pre_args);

                // 4. Splice arms to target `h_join_bb` and rewrite any cloned constant operands.
                for (arms) |arm_opt| {
                    const arm_bb = arm_opt orelse continue;
                    if (const_repl.len > 0) {
                        for (func.blockConst(arm_bb).insts.items) |iid| {
                            simplify_cfg.rewriteOperands(func, iid, const_repl);
                        }
                    }
                    const arm_term_id = func.blockConst(arm_bb).terminator().?;
                    func.instPtr(arm_term_id).data.jmp.target = h_join_bb;
                }

                // 5. Replace `pre_bb`'s `jmp loop.header` with `br_if cond, new_t, new_e`.
                const new_t_bb = arm_t orelse h_join_bb;
                const new_t_args: []const InstId = if (arm_t == null) mapped_direct_args[0..mapped_direct_len] else &.{};
                const new_e_bb = arm_e orelse h_join_bb;
                const new_e_args: []const InstId = if (arm_e == null) mapped_direct_args[0..mapped_direct_len] else &.{};

                _ = func.blockPtr(pre_bb).insts.pop();
                func.instPtr(pre_term_id).block = .none;
                _ = try func.addBrIf(gpa, pre_bb, cond, new_t_bb, new_t_args, new_e_bb, new_e_args);

                // 6. Collapse the original diamond inside the loop: `cond_bb` jumps straight to `join_bb()`.
                _ = func.blockPtr(cond_bb).insts.pop();
                func.instPtr(cond_term_id).block = .none;
                _ = try func.addJmp(gpa, cond_bb, join_bb, &.{});

                stats.diamonds_hoisted += 1;
                any_hoisted = true;
                hoisted_this_round = true;
                break;
            }
        }

        if (!hoisted_this_round) break;
        cfg_ptr.deinit(gpa);
        cfg_ptr.* = try Cfg.compute(gpa, func);
    }

    return any_hoisted;
}

/// Promotes loop-carried memory loads (e.g. `self.pos` in `while (self.pos < self.src.len) { ... self.pos += 1; }`)
/// into a loop-header SSA block parameter when:
/// - the loop has a dedicated preheader (`jmp loop_hdr`) and contains no calls or opaque writes;
/// - every store in the loop either does not alias `[p + off]` or writes the exact same location and type;
/// Returns `true` iff `inst` (a non-volatile, non-atomic `.load`) is mathematically guaranteed
/// not to fault — either an in-bounds read from a local `StackSlot` or a proven-dereferenceable
/// non-optional Core Zest single-item pointer parameter load.
fn isProvenSafeLoad(func: *const Func, aa: *const AliasCtx, inst: *const Inst) bool {
    const ptr = inst.data.load.ptr;
    const off = inst.data.load.off;
    const size = inst.ty.byteSize(func.target);
    if (size > 0 and ptr.index() < aa.origins.len) {
        const orig = aa.origins[ptr.index()];
        if (orig.base == .slot and orig.off != null) {
            const slot_sz = func.slots.items[orig.base.slot.index()].size;
            const lo: i128 = @as(i128, orig.off.?) + @as(i128, off);
            if (lo >= 0 and lo + @as(i128, size) <= @as(i128, slot_sz)) return true;
        }
    }
    return isProvenDereferenceableParamLoad(func, aa, inst);
}

/// Loop-carried memory scalar promotion (`promoteLoopMemory`) for single-entry natural loops.
///
/// Why: Tight scanner/parser/accumulator loops (e.g. `std.zig.Tokenizer.next` updating
/// `self.index`, or local-slot accumulators) repeatedly load, update, and store the same
/// loop-invariant scalar location `[ptr + off]`, incurring a 5-cycle store-to-load forwarding
/// stall on every iteration.
///
/// How: For each single-entry natural loop (innermost-first, including loops with `.br_table`
/// backedges and loops inside functions with unrelated irreducible cycles):
/// 1. Finds a candidate `[ptr + off]` loaded in `loop.header`'s fault-safe prefix and stored
///    at the exact same location/type in the loop, with no aliasing other stores, calls, or
///    memory barriers, and uniform reaching SSA values at all in-loop merges (no inner cycles).
/// 2. Hoists the initial load into the dedicated preheader `pre_bb`, threads a new block param
///    `v_phi` through `loop.header` and all `.jmp`/`.br_if`/`.br_table` backedges, and replaces
///    every exact-location load in the loop with its reaching SSA value.
/// 3. **Full store sinking (register promotion):** When additionally NO other load in the loop
///    may alias `[ptr + off]`, the loop contains no trapping ops, and EVERY loop exit edge is
///    dominated by an exact-location store (`out_stored[u] == true`), deletes all in-loop stores
///    to `[ptr + off]` and sinks the final store onto each loop exit edge (splitting conditional
///    or `br_table` exit edges into dedicated exit-store blocks). Otherwise, leaves the stores
///    in place so aliasing reads and early exits observe exact memory state while still
///    eliminating the store-to-load forwarding reload!
///
/// Returns `true` iff any CFG blocks were added (requiring `Cfg.compute` refresh).
fn promoteLoopMemory(
    gpa: Allocator,
    func: *Func,
    cfg: *const Cfg,
    stats: *Stats,
) Allocator.Error!bool {
    if (cfg.loops.len == 0) return false;

    const orig_num_blocks = func.blocks.items.len;
    const in_loop_blk = try gpa.alloc(bool, orig_num_blocks);
    defer gpa.free(in_loop_blk);
    const visited = try gpa.alloc(bool, orig_num_blocks);
    defer gpa.free(visited);
    const out_val = try gpa.alloc(InstId, orig_num_blocks);
    defer gpa.free(out_val);
    const out_stored = try gpa.alloc(bool, orig_num_blocks);
    defer gpa.free(out_stored);

    var rpo_lblocks: std.ArrayListUnmanaged(BlockId) = .empty;
    defer rpo_lblocks.deinit(gpa);
    const StoreInfo = struct { ptr: InstId, off: i32, size: u32, val_ty: ScalarType };
    var loop_stores: std.ArrayListUnmanaged(StoreInfo) = .empty;
    defer loop_stores.deinit(gpa);
    const LoadRepl = struct { ld: InstId, val: InstId };
    var repls: std.ArrayListUnmanaged(LoadRepl) = .empty;
    defer repls.deinit(gpa);
    var exact_stores: std.ArrayListUnmanaged(InstId) = .empty;
    defer exact_stores.deinit(gpa);
    var edge_buf: std.ArrayListUnmanaged(InstId) = .empty;
    defer edge_buf.deinit(gpa);

    // Sentinel ID representing the soon-to-be-created header block parameter `v_phi`.
    const SENTINEL_PHI = InstId.fromIndex(std.math.maxInt(u32) - 1);

    // Process loops innermost-first. Recompute `AliasCtx` per loop only if we actually mutated IR.
    var aa_opt: ?AliasCtx = null;
    defer if (aa_opt) |*a| a.deinit(gpa);
    var cfg_changed = false;

    var li: usize = cfg.loops.len;
    while (li > 0) {
        li -= 1;
        const loop = &cfg.loops[li];
        const lblocks = cfg.loopBlocks(LoopId.fromIndex(@intCast(li)));

        @memset(in_loop_blk, false);
        for (lblocks) |bid| in_loop_blk[bid.index()] = true;

        const pre_bb = findDedicatedPreheader(func, cfg, loop, lblocks, in_loop_blk) orelse continue;
        // Guard: skip if any unreachable block still targets `loop.header` (adding a header
        // block param would leave an unreachable edge with mismatched arg count).
        if (cfg.hasUnreachablePredTargeting(func, loop.header)) continue;

        // Verify all backedges targeting `loop.header` use `.jmp`, `.br_if`, or `.br_table`.
        var backedges_ok = true;
        var has_backedge = false;
        for (cfg.preds(loop.header)) |p| {
            if (!in_loop_blk[p.index()]) continue;
            has_backedge = true;
            const tid = func.blockConst(p).terminator() orelse {
                backedges_ok = false;
                break;
            };
            const top = func.instConst(tid).op;
            if (top != .jmp and top != .br_if and top != .br_table) {
                backedges_ok = false;
                break;
            }
        }
        if (!backedges_ok or !has_backedge) continue;

        const num_insts = func.insts.items.len;
        const in_loop_def = try gpa.alloc(bool, num_insts);
        defer gpa.free(in_loop_def);
        @memset(in_loop_def, false);

        loop_stores.clearRetainingCapacity();
        var has_blocker = false;
        var has_vload_ext = false;
        var has_trapping_op = false;
        for (lblocks) |bid| {
            const blk = func.blockConst(bid);
            for (blk.params.items) |pid| in_loop_def[pid.index()] = true;
            for (blk.insts.items) |iid| {
                in_loop_def[iid.index()] = true;
                const inst = func.instConst(iid);
                switch (inst.op) {
                    .vload_ext => {
                        has_vload_ext = true;
                        if (inst.memEffect() == .barrier) has_blocker = true;
                    },
                    .store => {
                        if (inst.memEffect() == .barrier) has_blocker = true;
                        const vty = func.instConst(inst.data.store.val).ty;
                        try loop_stores.append(gpa, .{
                            .ptr = inst.data.store.ptr,
                            .off = inst.data.store.off,
                            .size = vty.byteSize(func.target),
                            .val_ty = vty,
                        });
                    },
                    else => {
                        // Any opaque write or barrier (calls, memops, volatile/atomic loads,
                        // fences, atomics, GPU syncs, `.tls_addr`) blocks loop scalar promotion.
                        const eff = inst.memEffect();
                        if (eff == .write or eff == .barrier) {
                            has_blocker = true;
                        } else if (inst.op.traits().may_trap) {
                            has_trapping_op = true;
                        }
                    },
                }
            }
        }
        if (has_blocker or loop_stores.items.len == 0) continue;

        if (aa_opt == null) {
            aa_opt = try AliasCtx.compute(gpa, func, cfg);
        }
        const aa = &aa_opt.?;

        rpo_lblocks.clearRetainingCapacity();
        for (cfg.rpo) |bid| {
            if (in_loop_blk[bid.index()]) try rpo_lblocks.append(gpa, bid);
        }
        if (rpo_lblocks.items.len == 0 or rpo_lblocks.items[0] != loop.header) continue;

        // Scan the fault-safe prefix of `loop.header` for a promotable loop-carried load.
        const hdr_insts = func.blockConst(loop.header).insts.items;
        var saw_may_fault_load = false;
        for (hdr_insts) |cand_id| {
            const cand = func.instConst(cand_id);
            const cand_traits = cand.op.traits();
            const cand_eff = cand.memEffect();
            const stops_prefix = cand.op == .vload_ext or cand_traits.may_trap or cand_traits.is_terminator or cand_eff == .write or cand_eff == .barrier;
            if (stops_prefix) break;
            if (cand.op != .load) continue;
            const ptr = cand.data.load.ptr;
            const off = cand.data.load.off;
            const ty = cand.ty;
            const sz = ty.byteSize(func.target);
            const cand_proven_safe = isProvenSafeLoad(func, aa, cand);
            const cand_ok_after_fault_load = !saw_may_fault_load or cand_proven_safe or
                isLocationDereferencedBeforePreheader(func, cfg, aa, pre_bb, loop.header, ptr, off, sz, cand.data.load.flags.alignment());
            if (!cand_proven_safe) saw_may_fault_load = true;
            if (!cand_ok_after_fault_load) continue;
            if (sz == 0 or ptr.index() >= in_loop_def.len or in_loop_def[ptr.index()]) continue;

            // Every store in the loop must either be NoAlias or an exact-location store of type `ty`.
            var has_exact_store = false;
            var alias_ok = true;
            for (loop_stores.items) |st| {
                if (aa.sameExactLoc(ptr, off, st.ptr, st.off)) {
                    if (st.val_ty != ty or st.size != sz) {
                        alias_ok = false;
                        break;
                    }
                    has_exact_store = true;
                } else if (aa.mayStoreClobber(st.ptr, st.off, st.size, ptr, off, sz, cand.data.load.flags)) {
                    alias_ok = false;
                    break;
                }
            }
            if (!alias_ok or !has_exact_store) continue;

            // Forward RPO dataflow over the loop to verify every in-loop merge agrees on one
            // reaching value, collect exact loads/stores, and check store-sinking safety.
            @memset(visited, false);
            @memset(out_val, .none);
            @memset(out_stored, false);
            repls.clearRetainingCapacity();
            exact_stores.clearRetainingCapacity();

            var flow_ok = true;
            var has_other_aliasing_load = has_vload_ext;
            var has_other_may_fault_load = false;
            for (rpo_lblocks.items) |bid| {
                var cur_val: InstId = .none;
                var cur_stored = false;
                if (bid == loop.header) {
                    cur_val = SENTINEL_PHI;
                    cur_stored = false;
                } else {
                    const preds = cfg.preds(bid);
                    if (preds.len == 0) {
                        flow_ok = false;
                        break;
                    }
                    cur_stored = true;
                    for (preds) |p| {
                        if (!in_loop_blk[p.index()] or !visited[p.index()]) {
                            flow_ok = false;
                            break;
                        }
                        const pv = out_val[p.index()];
                        if (cur_val == .none) {
                            cur_val = pv;
                        } else if (cur_val != pv) {
                            flow_ok = false;
                            break;
                        }
                        if (!out_stored[p.index()]) cur_stored = false;
                    }
                    if (!flow_ok) break;
                }

                for (func.blockConst(bid).insts.items) |iid| {
                    const inst = func.instConst(iid);
                    if (inst.op == .load) {
                        if (aa.sameExactLoc(ptr, off, inst.data.load.ptr, inst.data.load.off)) {
                            if (inst.ty == ty) {
                                try repls.append(gpa, .{ .ld = iid, .val = cur_val });
                            } else {
                                // Mixed-width load of same address: cannot sink stores; keep load.
                                has_other_aliasing_load = true;
                            }
                        } else {
                            if (!has_other_aliasing_load) {
                                const lsz = inst.ty.byteSize(func.target);
                                if (aa.mayAlias(inst.data.load.ptr, inst.data.load.off, lsz, ptr, off, sz)) {
                                    has_other_aliasing_load = true;
                                }
                            }
                            if (!has_other_may_fault_load and !isProvenSafeLoad(func, aa, inst)) {
                                has_other_may_fault_load = true;
                            }
                        }
                    } else if (inst.op == .store) {
                        if (aa.sameExactLoc(ptr, off, inst.data.store.ptr, inst.data.store.off)) {
                            cur_val = inst.data.store.val;
                            cur_stored = true;
                            try exact_stores.append(gpa, iid);
                        }
                    }
                }
                visited[bid.index()] = true;
                out_val[bid.index()] = cur_val;
                out_stored[bid.index()] = cur_stored;
            }
            if (!flow_ok or repls.items.len == 0) continue;

            // Verify every backedge pred was visited and has a valid value.
            for (cfg.preds(loop.header)) |p| {
                if (!in_loop_blk[p.index()]) continue;
                if (!visited[p.index()] or out_val[p.index()] == .none) {
                    flow_ok = false;
                    break;
                }
            }
            if (!flow_ok) continue;

            // Determine whether full store-sinking scalar promotion is 100% race/trap/alias-safe:
            // every loop exit path must be dominated by an exact store (`out_stored[u] == true`),
            // and for non-local-slot locations we must not sink a store past a potentially-faulting
            // load of another pointer.
            const is_uncaptured_slot = ptr.index() < aa.origins.len and
                aa.origins[ptr.index()].base == .slot and
                !aa.slot_captured[aa.origins[ptr.index()].base.slot.index()];
            var can_sink_stores = !has_other_aliasing_load and !has_trapping_op and
                (is_uncaptured_slot or !has_other_may_fault_load) and exact_stores.items.len > 0;
            if (can_sink_stores) {
                for (rpo_lblocks.items) |u| {
                    const tid = func.blockConst(u).terminator() orelse {
                        can_sink_stores = false;
                        break;
                    };
                    const term = func.instConst(tid);
                    var has_exit = false;
                    switch (term.op) {
                        .ret => has_exit = true,
                        .jmp => {
                            const t = term.data.jmp.target;
                            if (t.index() >= orig_num_blocks or !in_loop_blk[t.index()]) has_exit = true;
                        },
                        .br_if => {
                            const br = func.getBrIf(term.data.br_if.payload);
                            if (br.then_bb.index() >= orig_num_blocks or !in_loop_blk[br.then_bb.index()]) has_exit = true;
                            if (br.else_bb.index() >= orig_num_blocks or !in_loop_blk[br.else_bb.index()]) has_exit = true;
                        },
                        .br_table => {
                            const view = func.getBrTable(term.data.br_table.payload);
                            if (view.default_bb.index() >= orig_num_blocks or !in_loop_blk[view.default_bb.index()]) {
                                has_exit = true;
                            } else {
                                for (0..view.case_count) |ci| {
                                    const c = view.caseAt(func, @intCast(ci));
                                    if (c.target.index() >= orig_num_blocks or !in_loop_blk[c.target.index()]) {
                                        has_exit = true;
                                        break;
                                    }
                                }
                            }
                        },
                        else => {
                            can_sink_stores = false;
                            break;
                        },
                    }
                    if (has_exit and !out_stored[u.index()]) {
                        can_sink_stores = false;
                        break;
                    }
                }
            }

            // Capture conservative minimum alignment across ALL exact stores before mutating IR.
            var sink_store_flags = if (exact_stores.items.len > 0)
                func.instConst(exact_stores.items[0]).data.store.flags
            else
                cand.data.load.flags;
            if (exact_stores.items.len > 1) {
                for (exact_stores.items[1..]) |st_id| {
                    sink_store_flags.align_log2 = @min(
                        sink_store_flags.align_log2,
                        func.instConst(st_id).data.store.flags.align_log2,
                    );
                }
            }

            // Commit promotion!
            // 1. Insert initial load in `pre_bb` before its `.jmp` terminator.
            const v_init = InstId.fromIndex(@intCast(func.insts.items.len));
            try func.insts.append(gpa, .{
                .op = .load,
                .ty = ty,
                .block = pre_bb,
                .data = .{ .load = .{ .ptr = ptr, .off = off, .flags = cand.data.load.flags } },
            });
            try insertBeforeTerminator(gpa, func, pre_bb, v_init);

            // 2. Add loop-carried block parameter `v_phi` to `loop.header`.
            const v_phi = try func.addBlockParam(gpa, loop.header, ty);

            // 3. Append `v_init` to `pre_bb`'s `.jmp` edge args, and `out_val[latch]` to every backedge.
            const pre_term_id = func.blockConst(pre_bb).terminator().?;
            edge_buf.clearRetainingCapacity();
            try edge_buf.appendSlice(gpa, func.extraInsts(func.instConst(pre_term_id).data.jmp.args));
            try edge_buf.append(gpa, v_init);
            const pre_new_args = try func.addInstList(gpa, edge_buf.items);
            func.instPtr(pre_term_id).data.jmp.args = pre_new_args;

            const hdr_preds = cfg.preds(loop.header);
            for (hdr_preds, 0..) |p, pi| {
                if (!in_loop_blk[p.index()]) continue;
                // Deduplicate multi-edge predecessors (e.g. `br_if`/`br_table` with multiple arms to `loop.header`).
                var dup = false;
                for (hdr_preds[0..pi]) |prev_p| {
                    if (prev_p == p) {
                        dup = true;
                        break;
                    }
                }
                if (dup) continue;
                const raw_v = out_val[p.index()];
                const edge_v = if (raw_v == SENTINEL_PHI) v_phi else raw_v;
                const pt_id = func.blockConst(p).terminator().?;
                const pt = func.instConst(pt_id);
                switch (pt.op) {
                    .jmp => {
                        edge_buf.clearRetainingCapacity();
                        try edge_buf.appendSlice(gpa, func.extraInsts(pt.data.jmp.args));
                        try edge_buf.append(gpa, edge_v);
                        const new_range = try func.addInstList(gpa, edge_buf.items);
                        func.instPtr(pt_id).data.jmp.args = new_range;
                    },
                    .br_if => {
                        const payload = pt.data.br_if.payload;
                        const br = func.getBrIf(payload);
                        if (br.then_bb == loop.header) {
                            edge_buf.clearRetainingCapacity();
                            try edge_buf.appendSlice(gpa, func.extraInsts(br.then_args));
                            try edge_buf.append(gpa, edge_v);
                            const new_range = try func.addInstList(gpa, edge_buf.items);
                            func.extra.items[payload + 1] = new_range.start;
                            func.extra.items[payload + 2] = new_range.len;
                        }
                        if (br.else_bb == loop.header) {
                            edge_buf.clearRetainingCapacity();
                            try edge_buf.appendSlice(gpa, func.extraInsts(br.else_args));
                            try edge_buf.append(gpa, edge_v);
                            const new_range = try func.addInstList(gpa, edge_buf.items);
                            func.extra.items[payload + 4] = new_range.start;
                            func.extra.items[payload + 5] = new_range.len;
                        }
                    },
                    .br_table => {
                        const payload = pt.data.br_table.payload;
                        const view = func.getBrTable(payload);
                        if (view.default_bb == loop.header) {
                            edge_buf.clearRetainingCapacity();
                            try edge_buf.appendSlice(gpa, func.extraInsts(view.default_args));
                            try edge_buf.append(gpa, edge_v);
                            const new_range = try func.addInstList(gpa, edge_buf.items);
                            func.extra.items[payload + 1] = new_range.start;
                            func.extra.items[payload + 2] = new_range.len;
                        }
                        for (0..view.case_count) |ci| {
                            const c = view.caseAt(func, @intCast(ci));
                            if (c.target == loop.header) {
                                edge_buf.clearRetainingCapacity();
                                try edge_buf.appendSlice(gpa, func.extraInsts(c.args));
                                try edge_buf.append(gpa, edge_v);
                                const new_range = try func.addInstList(gpa, edge_buf.items);
                                const off_c = view.cases_base + @as(u32, @intCast(ci)) * 7;
                                func.extra.items[off_c + 5] = new_range.start;
                                func.extra.items[off_c + 6] = new_range.len;
                            }
                        }
                    },
                    else => unreachable,
                }
            }

            // 4. Rewrite all uses of every promoted load (resolving any chains) and delete them.
            const repl_map = try gpa.alloc(InstId, func.insts.items.len);
            defer gpa.free(repl_map);
            @memset(repl_map, .none);
            for (repls.items) |r| {
                repl_map[r.ld.index()] = if (r.val == SENTINEL_PHI) v_phi else r.val;
            }
            for (repl_map, 0..) |r, idx| {
                if (r == .none) continue;
                var cur = r;
                var steps: usize = 0;
                while (cur.index() < repl_map.len and repl_map[cur.index()] != .none and steps < repl_map.len) : (steps += 1) {
                    const next = repl_map[cur.index()];
                    if (next == cur) break;
                    cur = next;
                }
                repl_map[idx] = cur;
            }
            for (func.blocks.items) |*blk| {
                for (blk.insts.items) |iid| {
                    simplify_cfg.rewriteOperands(func, iid, repl_map);
                }
            }
            for (repls.items) |r| {
                const blk_id = func.instConst(r.ld).block;
                if (blk_id != .none) {
                    removeInstFromBlock(func, blk_id, r.ld);
                    func.instPtr(r.ld).block = .none;
                    stats.loads_promoted += 1;
                }
            }

            // 5. If full store sinking is safe, delete all in-loop exact stores and emit the
            //    final store on every loop exit edge.
            if (can_sink_stores) {
                for (exact_stores.items) |st_id| {
                    const blk_id = func.instConst(st_id).block;
                    if (blk_id != .none) {
                        removeInstFromBlock(func, blk_id, st_id);
                        func.instPtr(st_id).block = .none;
                        stats.stores_sunk += 1;
                    }
                }

                for (rpo_lblocks.items) |u| {
                    const raw_v = out_val[u.index()];
                    var exit_v = if (raw_v == SENTINEL_PHI) v_phi else raw_v;
                    if (exit_v.index() < repl_map.len and repl_map[exit_v.index()] != .none) {
                        exit_v = repl_map[exit_v.index()];
                    }
                    const tid = func.blockConst(u).terminator().?;
                    const term = func.instConst(tid);
                    switch (term.op) {
                        .ret => {
                            const st_new = InstId.fromIndex(@intCast(func.insts.items.len));
                            try func.insts.append(gpa, .{
                                .op = .store,
                                .ty = .void,
                                .block = u,
                                .data = .{ .store = .{ .ptr = ptr, .val = exit_v, .off = off, .flags = sink_store_flags } },
                            });
                            try insertBeforeTerminator(gpa, func, u, st_new);
                        },
                        .jmp => {
                            const tgt = term.data.jmp.target;
                            if (tgt.index() >= orig_num_blocks or !in_loop_blk[tgt.index()]) {
                                const st_new = InstId.fromIndex(@intCast(func.insts.items.len));
                                try func.insts.append(gpa, .{
                                    .op = .store,
                                    .ty = .void,
                                    .block = u,
                                    .data = .{ .store = .{ .ptr = ptr, .val = exit_v, .off = off, .flags = sink_store_flags } },
                                });
                                try insertBeforeTerminator(gpa, func, u, st_new);
                            }
                        },
                        .br_if => {
                            const payload = term.data.br_if.payload;
                            const br = func.getBrIf(payload);
                            if (br.then_bb.index() >= orig_num_blocks or !in_loop_blk[br.then_bb.index()]) {
                                const orig_args = try gpa.dupe(InstId, func.extraInsts(br.then_args));
                                defer gpa.free(orig_args);
                                const exit_bb = try func.addBlock(gpa);
                                _ = try func.appendInst(gpa, exit_bb, .store, .void, .{ .store = .{
                                    .ptr = ptr,
                                    .val = exit_v,
                                    .off = off,
                                    .flags = sink_store_flags,
                                } });
                                _ = try func.addJmp(gpa, exit_bb, br.then_bb, orig_args);
                                func.extra.items[payload + 0] = @backingInt(exit_bb);
                                func.extra.items[payload + 1] = 0;
                                func.extra.items[payload + 2] = 0;
                                cfg_changed = true;
                            }
                            if (br.else_bb.index() >= orig_num_blocks or !in_loop_blk[br.else_bb.index()]) {
                                const orig_args = try gpa.dupe(InstId, func.extraInsts(br.else_args));
                                defer gpa.free(orig_args);
                                const exit_bb = try func.addBlock(gpa);
                                _ = try func.appendInst(gpa, exit_bb, .store, .void, .{ .store = .{
                                    .ptr = ptr,
                                    .val = exit_v,
                                    .off = off,
                                    .flags = sink_store_flags,
                                } });
                                _ = try func.addJmp(gpa, exit_bb, br.else_bb, orig_args);
                                func.extra.items[payload + 3] = @backingInt(exit_bb);
                                func.extra.items[payload + 4] = 0;
                                func.extra.items[payload + 5] = 0;
                                cfg_changed = true;
                            }
                        },
                        .br_table => {
                            const payload = term.data.br_table.payload;
                            const view = func.getBrTable(payload);
                            if (view.default_bb.index() >= orig_num_blocks or !in_loop_blk[view.default_bb.index()]) {
                                const orig_args = try gpa.dupe(InstId, func.extraInsts(view.default_args));
                                defer gpa.free(orig_args);
                                const exit_bb = try func.addBlock(gpa);
                                _ = try func.appendInst(gpa, exit_bb, .store, .void, .{ .store = .{
                                    .ptr = ptr,
                                    .val = exit_v,
                                    .off = off,
                                    .flags = sink_store_flags,
                                } });
                                _ = try func.addJmp(gpa, exit_bb, view.default_bb, orig_args);
                                func.extra.items[payload + 0] = @backingInt(exit_bb);
                                func.extra.items[payload + 1] = 0;
                                func.extra.items[payload + 2] = 0;
                                cfg_changed = true;
                            }
                            for (0..view.case_count) |ci| {
                                const c = view.caseAt(func, @intCast(ci));
                                if (c.target.index() >= orig_num_blocks or !in_loop_blk[c.target.index()]) {
                                    const orig_args = try gpa.dupe(InstId, func.extraInsts(c.args));
                                    defer gpa.free(orig_args);
                                    const exit_bb = try func.addBlock(gpa);
                                    _ = try func.appendInst(gpa, exit_bb, .store, .void, .{ .store = .{
                                        .ptr = ptr,
                                        .val = exit_v,
                                        .off = off,
                                        .flags = sink_store_flags,
                                    } });
                                    _ = try func.addJmp(gpa, exit_bb, c.target, orig_args);
                                    const off_c = view.cases_base + @as(u32, @intCast(ci)) * 7;
                                    func.extra.items[off_c + 4] = @backingInt(exit_bb);
                                    func.extra.items[off_c + 5] = 0;
                                    func.extra.items[off_c + 6] = 0;
                                    cfg_changed = true;
                                }
                            }
                        },
                        else => unreachable,
                    }
                }
            }

            // Invalidate `aa_opt` because `func.insts.items` grew with `v_init` & `v_phi`.
            if (aa_opt) |*a| {
                a.deinit(gpa);
                aa_opt = null;
            }
            // If exit-edge splitting added CFG blocks, stop immediately so the caller refreshes
            // `Cfg` before processing enclosing outer loops (avoids stale `preds`/`loopBlocks`).
            if (cfg_changed) return true;
            break; // At most 1 promoted location per loop per pass keeps `in_loop_def` exact.
        }
    }
    return cfg_changed;
}

fn removeInstFromBlock(func: *Func, bb: BlockId, iid: InstId) void {
    const blk = func.blockPtr(bb);
    for (blk.insts.items, 0..) |x, i| {
        if (x == iid) {
            _ = blk.insts.orderedRemove(i);
            return;
        }
    }
    unreachable;
}

pub fn insertBeforeTerminator(gpa: Allocator, func: *Func, bb: BlockId, iid: InstId) Allocator.Error!void {
    const blk = func.blockPtr(bb);
    assert(blk.insts.items.len >= 1);
    try blk.insts.insert(gpa, blk.insts.items.len - 1, iid);
    func.instPtr(iid).block = bb;
}
