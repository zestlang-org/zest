//! Post-legalization intra-block spill-reload caching, dead spill-store/load
//! elimination, and forward-order register-cache hinting (`BlockCacheHint`) for ZestSSA.
//!
//! Extracted from `regalloc.zig`, which invokes `optimizeBlockSpillReloads` and
//! re-exports `runForwardSpillCachePassForTest`. Zero target-arch assumptions:
//! parameterized solely by `mach.TargetDesc`.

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
const VFunc = mach.VFunc;

const Location = regalloc.Location;
const Edit = regalloc.Edit;
const AllocResult = regalloc.AllocResult;
const SplitState = regalloc.SplitState;

/// Intra-block spill-edit cleanup combining:
/// 1. Forward spill-slot value cache (`runForwardSpillCachePass`): eliminates redundant
///    `load_spill`s, converts cross-register reloads to `move_reg`, and deletes redundant
///    `store_spill(r, s)` when `r` already holds the exact unmodified value of slot `s`
///    (eliminating `after_inst: load_spill(r, save)` -> `before_inst: store_spill(r, save)`).
/// 2. Backward dead spill-load elimination (`eliminateDeadBlockSpillLoads`): deletes any
///    `load_spill` / `move_reg` / `remat` whose destination register is unconditionally
///    overwritten at full width before any possible read, call, terminator, or block exit.
/// 3. If pass 2 deleted any dead edits, a second forward pass collapses newly adjacent
///    `store_spill(r, s)` -> `load_spill(r, s)` pairs exposed by removing the dead restore.
pub fn optimizeBlockSpillReloads(
    gpa: Allocator,
    vfunc: *const VFunc,
    rpo_blocks: []const MBlockId,
    split_state: *const SplitState,
    operand_regs: []const PhysReg,
    live_in: []const u64,
    live_out: []const u64,
    words: usize,
    num_home_slots: u32,
    num_spill_slots: usize,
    before_inst: []ExtraRange,
    after_inst: []ExtraRange,
    edge_edits: []ExtraRange,
    block_edge_base: []const u32,
    edits: *std.ArrayListUnmanaged(Edit),
) Allocator.Error!void {
    if (edits.items.len == 0) return;

    var round: usize = 0;
    while (round < 2) : (round += 1) {
        try runForwardSpillCachePass(
            gpa,
            vfunc,
            rpo_blocks,
            split_state,
            operand_regs,
            before_inst,
            after_inst,
            edge_edits,
            block_edge_base,
            edits,
        );
        const dead_loads = try eliminateDeadBlockSpillLoads(
            gpa,
            vfunc,
            rpo_blocks,
            split_state,
            operand_regs,
            before_inst,
            after_inst,
            edge_edits,
            block_edge_base,
            edits,
        );
        const dead_stores = try eliminateDeadBlockSpillStores(
            gpa,
            vfunc,
            rpo_blocks,
            split_state,
            live_in,
            live_out,
            words,
            num_home_slots,
            num_spill_slots,
            before_inst,
            after_inst,
            edge_edits,
            block_edge_base,
            edits,
        );
        if (dead_loads == 0 and dead_stores == 0) break;
    }
}

/// Backward intra-block pass that deletes dead `store_spill(r, slot, w)` edits whose
/// spill slot is never read before being overwritten at `>= w` bytes or reaching block
/// exit without being live-out.
///
/// Why: Once `runForwardSpillCachePass` eliminates a reload between two back-to-back
/// updates (or between a single-block spilled temporary's def and its immediate sole use,
/// e.g. BLAKE3's `movzbl` index spill), the `store_spill` becomes completely dead. Using
/// exact `live_out` + outgoing edge homes/edits lets us eliminate dead home spill stores
/// in addition to overwritten stores and emergency save slots.
///
/// How: For each block `bid`, initializes `slot_dead_w` to `255` (dead) and marks live
/// (`0`) every spill slot holding:
/// - a `live_out[bi]` vreg's block-end or def home,
/// - an outgoing `edgeArgs` value or successor `block_param` (covering coalesced
///   spill-to-spill edges with 0 edge edits),
/// - any split live-through vreg in `live_in[succ]` whose successor entry home
///   `homeAtBlockStart(v, succ)` is `.spill` (critical because `runForwardSpillCachePass`
///   can elide a `.at_target_entry` outgoing edge `store_spill(S, r)` when `r` already
///   cached `S` from an earlier in-block `store_spill`, making that in-block store the
///   sole initializer of `S` for `succ`!),
/// - or a `.load_spill` in `.at_target_entry` outgoing edits.
/// Walks backward through `after_inst` and `before_inst` (and scans `.before_terminator`
/// edge edits in reverse without deleting them to model their exact reads/overwrites,
/// including fallthrough blocks with no explicit terminator instruction).
fn eliminateDeadBlockSpillStores(
    gpa: Allocator,
    vfunc: *const VFunc,
    rpo_blocks: []const MBlockId,
    split_state: *const SplitState,
    live_in: []const u64,
    live_out: []const u64,
    words: usize,
    num_home_slots: u32,
    num_spill_slots: usize,
    before_inst: []ExtraRange,
    after_inst: []ExtraRange,
    edge_edits: []ExtraRange,
    block_edge_base: []const u32,
    edits: *std.ArrayListUnmanaged(Edit),
) Allocator.Error!u32 {
    _ = num_home_slots;
    const old_edits = edits.items;
    if (old_edits.len == 0 or num_spill_slots == 0) return 0;

    const keep = try gpa.alloc(bool, old_edits.len);
    defer gpa.free(keep);
    @memset(keep, true);

    const slot_dead_w = try gpa.alloc(u8, num_spill_slots);
    defer gpa.free(slot_dead_w);

    var deleted: u32 = 0;

    const scanReverse = struct {
        fn run(
            all_edits: []const Edit,
            range: ExtraRange,
            keep_mask: ?[]bool,
            dead_w: []u8,
            del_count: *u32,
        ) void {
            if (range.len == 0) return;
            var ei: usize = range.len;
            while (ei > 0) {
                ei -= 1;
                const abs_idx = range.start + ei;
                switch (all_edits[abs_idx]) {
                    .load_spill => |l| {
                        dead_w[l.slot.index()] = 0;
                    },
                    .store_spill => |s| {
                        const si = s.slot.index();
                        if (keep_mask != null and dead_w[si] >= s.byte_size) {
                            keep_mask.?[abs_idx] = false;
                            del_count.* += 1;
                        } else {
                            dead_w[si] = @max(dead_w[si], s.byte_size);
                        }
                    },
                    .move_reg, .remat => {},
                }
            }
        }
    }.run;

    for (rpo_blocks) |bid| {
        const bi = bid.index();
        const blk = vfunc.blockConst(bid);
        @memset(slot_dead_w, 255);

        // 1. Mark spill slots live for all vregs live-out of `bid`.
        if (words > 0) {
            const out_bits = live_out[bi * words .. (bi + 1) * words];
            for (out_bits, 0..) |word_val, wi| {
                var bits = word_val;
                while (bits != 0) {
                    const tz: usize = @ctz(bits);
                    bits &= bits - 1;
                    const vi = wi * 64 + tz;
                    if (vi >= vfunc.vregs.items.len) continue;
                    const v = VReg.fromIndex(@intCast(vi));
                    if (split_state.homeAtBlockEnd(v, bid) == .spill) {
                        slot_dead_w[split_state.homeAtBlockEnd(v, bid).spill.index()] = 0;
                    }
                    if (split_state.vreg_homes[vi] == .spill) {
                        slot_dead_w[split_state.vreg_homes[vi].spill.index()] = 0;
                    }
                }
            }
        }

        // 2. Mark spill slots live for outgoing edge arguments, successor block params
        //    (covering coalesced spill-to-spill edges), split live-through vregs whose
        //    successor entry home is a spill slot (whose `.at_target_entry` edge store
        //    may have been elided by `runForwardSpillCachePass`), and `.at_target_entry`
        //    edge-edit reads.
        const is_before_term_edge = blk.succs.items.len == 1 and
            AllocResult.edgePlacement(vfunc, bid) == .before_terminator;
        for (blk.succs.items, 0..) |edge, si| {
            const target_blk = vfunc.blockConst(edge.target);
            for (vfunc.edgeArgs(edge)) |arg_v| {
                const h_end = split_state.homeAtBlockEnd(arg_v, bid);
                if (h_end == .spill) slot_dead_w[h_end.spill.index()] = 0;
            }
            for (target_blk.params.items) |param_v| {
                const h_start = split_state.homeAtBlockStart(param_v, edge.target);
                if (h_start == .spill) slot_dead_w[h_start.spill.index()] = 0;
            }
            if (split_state.any_split and words > 0) {
                const ti = edge.target.index();
                const succ_in = live_in[ti * words .. (ti + 1) * words];
                for (succ_in, 0..) |word_val, wi| {
                    var bits = word_val;
                    while (bits != 0) {
                        const tz: usize = @ctz(bits);
                        bits &= bits - 1;
                        const vi = wi * 64 + tz;
                        if (vi >= vfunc.vregs.items.len or !split_state.is_split[vi]) continue;
                        const v = VReg.fromIndex(@intCast(vi));
                        const h_start = split_state.homeAtBlockStart(v, edge.target);
                        if (h_start == .spill) slot_dead_w[h_start.spill.index()] = 0;
                    }
                }
            }
            if (!is_before_term_edge) {
                const er = edge_edits[block_edge_base[bi] + si];
                for (old_edits[er.start .. er.start + er.len]) |ed| {
                    if (ed == .load_spill) slot_dead_w[ed.load_spill.slot.index()] = 0;
                }
            }
        }

        const has_term_inst = blk.insts.items.len > 0 and
            vfunc.insts.items[blk.insts.items[blk.insts.items.len - 1].index()].flags.is_terminator;
        if (is_before_term_edge and !has_term_inst) {
            scanReverse(old_edits, edge_edits[block_edge_base[bi]], null, slot_dead_w, &deleted);
        }

        var k: usize = blk.insts.items.len;
        while (k > 0) {
            k -= 1;
            const iid = blk.insts.items[k];
            const inst = vfunc.insts.items[iid.index()];
            const ops = vfunc.instOperands(iid);
            if (inst.flags.is_remat and ops.len == 1 and ops[0].kind == .def) {
                const h = split_state.vreg_homes[ops[0].vreg.index()];
                if (h == .remat and h.remat == iid) continue;
            }

            scanReverse(old_edits, after_inst[iid.index()], keep, slot_dead_w, &deleted);
            scanReverse(old_edits, before_inst[iid.index()], keep, slot_dead_w, &deleted);

            // Edge edits for `.before_terminator` blocks execute immediately before the
            // terminator's `before_inst`; scan them in reverse to model their exact reads
            // and overwrites without deleting edge edits.
            if (inst.flags.is_terminator and is_before_term_edge) {
                scanReverse(old_edits, edge_edits[block_edge_base[bi]], null, slot_dead_w, &deleted);
            }
        }
    }

    if (deleted == 0) return 0;

    var new_edits: std.ArrayListUnmanaged(Edit) = .empty;
    errdefer new_edits.deinit(gpa);
    try new_edits.ensureTotalCapacity(gpa, old_edits.len - deleted);

    const compactRange = struct {
        fn run(src: []const Edit, keep_mask: []const bool, range: *ExtraRange, out: *std.ArrayListUnmanaged(Edit)) void {
            if (range.len == 0) {
                range.* = .{};
                return;
            }
            const out_start: u32 = @intCast(out.items.len);
            for (range.start..range.start + range.len) |abs_idx| {
                if (keep_mask[abs_idx]) {
                    out.appendAssumeCapacity(src[abs_idx]);
                }
            }
            const new_len: u32 = @intCast(out.items.len - out_start);
            range.* = if (new_len == 0) .{} else .{ .start = out_start, .len = new_len };
        }
    }.run;

    for (rpo_blocks) |bid| {
        const bi = bid.index();
        const blk = vfunc.blockConst(bid);
        for (blk.insts.items) |iid| {
            compactRange(old_edits, keep, &before_inst[iid.index()], &new_edits);
            compactRange(old_edits, keep, &after_inst[iid.index()], &new_edits);
        }
        for (0..blk.succs.items.len) |si| {
            const er = &edge_edits[block_edge_base[bi] + si];
            if (er.len == 0) {
                er.* = .{};
                continue;
            }
            const out_start: u32 = @intCast(new_edits.items.len);
            new_edits.appendSliceAssumeCapacity(old_edits[er.start .. er.start + er.len]);
            er.start = out_start;
        }
    }

    edits.deinit(gpa);
    edits.* = new_edits;
    return deleted;
}

/// Forward intra-block pass over `before_inst` / `after_inst` edits that tracks which
/// physical registers currently hold an exact clean copy of a `SpillSlot` (same class
/// and exact `byte_size`). Eliminates redundant `load_spill`s and redundant `store_spill`s
/// into/from the same register+slot, and replaces `load_spill`s with a 0-latency `move_reg`
/// when another register already holds the exact spill slot value.
pub fn runForwardSpillCachePass(
    gpa: Allocator,
    vfunc: *const VFunc,
    rpo_blocks: []const MBlockId,
    split_state: *const SplitState,
    operand_regs: []const PhysReg,
    before_inst: []ExtraRange,
    after_inst: []ExtraRange,
    edge_edits: []ExtraRange,
    block_edge_base: []const u32,
    edits: *std.ArrayListUnmanaged(Edit),
) Allocator.Error!void {
    if (edits.items.len == 0) return;

    var new_edits: std.ArrayListUnmanaged(Edit) = .empty;
    errdefer new_edits.deinit(gpa);
    try new_edits.ensureTotalCapacity(gpa, edits.items.len);

    const old_edits = edits.items;

    const Cache = struct {
        const NO_ORIGIN: u32 = std.math.maxInt(u32);

        slot: [2][64]SpillSlot = .{ @splat(.none), @splat(.none) },
        size: [2][64]u8 = .{ @splat(0), @splat(0) },
        /// Index in `out` of the `Edit.load_spill` that populated each cached register
        /// (`NO_ORIGIN` if populated by `store_spill` or uncached). Whenever a later edit
        /// hits this cache entry, we clear `out[origin].load_spill.foldable = false` so
        /// target memory-operand folding never elides a load that a later instruction reuses!
        origin_edit: [2][64]u32 = .{ @splat(NO_ORIGIN), @splat(NO_ORIGIN) },
        /// Tracks clean `.remat` (`VInstId`, `byte_size`) currently live in each physical
        /// register within the current basic block so duplicate 64-bit `movabs` / FP constant
        /// rematerializations drop outright (same reg) or become 3B `move_reg` (different reg).
        remat_inst: [2][64]VInstId = .{ @splat(.none), @splat(.none) },
        remat_size: [2][64]u8 = .{ @splat(0), @splat(0) },

        fn clear(self: *@This()) void {
            self.slot = .{ @splat(.none), @splat(.none) };
            self.size = .{ @splat(0), @splat(0) };
            self.origin_edit = .{ @splat(NO_ORIGIN), @splat(NO_ORIGIN) };
            self.remat_inst = .{ @splat(.none), @splat(.none) };
            self.remat_size = .{ @splat(0), @splat(0) };
        }

        fn invalidateReg(self: *@This(), rc: RegClass, r: PhysReg) void {
            const ci = @backingInt(rc);
            self.slot[ci][r.index()] = .none;
            self.origin_edit[ci][r.index()] = NO_ORIGIN;
            self.remat_inst[ci][r.index()] = .none;
            self.remat_size[ci][r.index()] = 0;
        }

        fn invalidateMask(self: *@This(), rc: RegClass, mask: u64) void {
            var m = mask;
            const ci = @backingInt(rc);
            while (m != 0) {
                const idx: usize = @ctz(m);
                m &= m - 1;
                self.slot[ci][idx] = .none;
                self.origin_edit[ci][idx] = NO_ORIGIN;
                self.remat_inst[ci][idx] = .none;
                self.remat_size[ci][idx] = 0;
            }
        }

        /// Invalidates cached FP spill reloads wider than 8 bytes (e.g. AAPCS64
        /// `v8..v15` across calls) without evicting preserved 64-bit `d8..d15` values.
        fn invalidateWideFpMask(self: *@This(), mask: u64) void {
            var m = mask;
            const ci = @backingInt(RegClass.fp);
            while (m != 0) {
                const idx: usize = @ctz(m);
                m &= m - 1;
                if (self.size[ci][idx] > 8) {
                    self.slot[ci][idx] = .none;
                    self.origin_edit[ci][idx] = NO_ORIGIN;
                }
                if (self.remat_size[ci][idx] > 8) {
                    self.remat_inst[ci][idx] = .none;
                    self.remat_size[ci][idx] = 0;
                }
            }
        }

        fn invalidateSlot(self: *@This(), s: SpillSlot) void {
            for (0..2) |ci| {
                for (0..64) |ri| {
                    if (self.slot[ci][ri] == s) {
                        self.slot[ci][ri] = .none;
                        self.origin_edit[ci][ri] = NO_ORIGIN;
                    }
                }
            }
        }

        fn findSlotReg(self: *const @This(), rc: RegClass, s: SpillSlot, byte_size: u8) ?PhysReg {
            const ci = @backingInt(rc);
            for (0..64) |ri| {
                if (self.slot[ci][ri] == s and self.size[ci][ri] == byte_size) {
                    return PhysReg.fromIndex(@intCast(ri));
                }
            }
            return null;
        }

        fn findRematReg(self: *const @This(), rc: RegClass, inst_id: VInstId, byte_size: u8) ?PhysReg {
            const ci = @backingInt(rc);
            for (0..64) |ri| {
                if (self.remat_inst[ci][ri] == inst_id and self.remat_size[ci][ri] == byte_size) {
                    return PhysReg.fromIndex(@intCast(ri));
                }
            }
            return null;
        }

        fn markOriginUnfoldable(self: *const @This(), ci: usize, r: PhysReg, out: *std.ArrayListUnmanaged(Edit)) void {
            const orig = self.origin_edit[ci][r.index()];
            if (orig != NO_ORIGIN) {
                assert(out.items[orig] == .load_spill);
                out.items[orig].load_spill.foldable = false;
            }
        }

        fn canCache(target: TargetDesc, rc: RegClass, r: PhysReg, byte_size: u8, allow_scratch_gp: bool) bool {
            // Only cache `target.scratch_gp` when the surrounding instruction explicitly
            // guarantees `allow_scratch_gp_temp` (never clobbers scratch internally).
            // Never cache `target.scratch_fp` (FP scratch is not audited scratch-free).
            if (r == target.scratchReg(rc)) {
                if (rc != .gp or !allow_scratch_gp) return false;
            }
            // Require `byte_size >= 4` for GP so sub-32-bit `load_spill` (`movzx`) zero-extension
            // semantics are never bypassed by a 64-bit `move_reg` or stale upper bits from `store_spill`.
            if (rc == .gp and byte_size < 4) return false;
            return true;
        }

        fn processRange(
            self: *@This(),
            alloc: Allocator,
            vfunc_p: *const VFunc,
            allow_scratch_gp: bool,
            src_edits: []const Edit,
            range: *ExtraRange,
            out: *std.ArrayListUnmanaged(Edit),
        ) Allocator.Error!void {
            const target = vfunc_p.target;
            if (range.len == 0) {
                range.* = .{};
                return;
            }
            const slice = src_edits[range.start .. range.start + range.len];
            const out_start: u32 = @intCast(out.items.len);

            for (slice) |ed| {
                switch (ed) {
                    .load_spill => |l| {
                        const ci = @backingInt(l.class);
                        const cacheable = canCache(target, l.class, l.dst, l.byte_size, allow_scratch_gp);
                        const allow_hit = cacheable or (l.class == .gp and l.dst == target.scratch_gp and l.byte_size >= 4);
                        if (allow_hit and self.slot[ci][l.dst.index()] == l.slot and self.size[ci][l.dst.index()] == l.byte_size) {
                            // Exact value is ALREADY in `l.dst` — drop redundant reload, and pin
                            // the originating `load_spill` non-foldable so `l.dst` stays materialized!
                            self.markOriginUnfoldable(ci, l.dst, out);
                            continue;
                        }
                        var new_origin: u32 = NO_ORIGIN;
                        if ((l.class == .fp or l.byte_size >= 4) and self.findSlotReg(l.class, l.slot, l.byte_size) != null) {
                            const cached_r = self.findSlotReg(l.class, l.slot, l.byte_size).?;
                            // Another register holds the exact spill value — pin its originating
                            // load non-foldable and emit a reg-reg move instead of a memory load!
                            self.markOriginUnfoldable(ci, cached_r, out);
                            new_origin = self.origin_edit[ci][cached_r.index()];
                            try out.append(alloc, .{ .move_reg = .{
                                .class = l.class,
                                .dst = l.dst,
                                .src = cached_r,
                                .byte_size = l.byte_size,
                            } });
                        } else {
                            new_origin = @intCast(out.items.len);
                            try out.append(alloc, ed);
                        }
                        self.remat_inst[ci][l.dst.index()] = .none;
                        self.remat_size[ci][l.dst.index()] = 0;
                        if (cacheable) {
                            self.slot[ci][l.dst.index()] = l.slot;
                            self.size[ci][l.dst.index()] = l.byte_size;
                            self.origin_edit[ci][l.dst.index()] = new_origin;
                        } else {
                            self.slot[ci][l.dst.index()] = .none;
                            self.origin_edit[ci][l.dst.index()] = NO_ORIGIN;
                        }
                    },
                    .store_spill => |s| {
                        const ci = @backingInt(s.class);
                        const cacheable = canCache(target, s.class, s.src, s.byte_size, allow_scratch_gp);
                        if (cacheable and
                            self.slot[ci][s.src.index()] == s.slot and
                            self.size[ci][s.src.index()] == s.byte_size)
                        {
                            // Slot `s.slot` ALREADY holds the exact value in `s.src` (e.g.
                            // `after_inst: load_spill(r, save)` -> `before_inst: store_spill(r, save)`):
                            // drop the redundant store without altering the cache!
                            self.markOriginUnfoldable(ci, s.src, out);
                            continue;
                        }
                        // Also drop immediate `load_spill(r, s, w) -> store_spill(s, r, w)` pairs
                        // within the same edit range even when `r == scratch` or `w < 4` (e.g.
                        // narrow `u8`/`bool` spilled loop phis in `parseHeaders`).
                        if (out.items.len > out_start) {
                            const prev_idx = out.items.len - 1;
                            if (out.items[prev_idx] == .load_spill) {
                                const pl = out.items[prev_idx].load_spill;
                                if (pl.class == s.class and pl.dst == s.src and pl.slot == s.slot and pl.byte_size == s.byte_size) {
                                    out.items[prev_idx].load_spill.foldable = false;
                                    continue;
                                }
                            }
                        }
                        try out.append(alloc, ed);
                        self.invalidateSlot(s.slot);
                        // Do NOT cache `scratch_gp` after `remat(scratch_gp) + store_spill(s, scratch_gp)`:
                        // x86_64 `emitEditsSkipping` may fuse that pair into `mov $imm32, [disp]` without
                        // materializing `scratch_gp`, so a later `load_spill` rewritten to `move_reg(dst, r10)`
                        // would read stale garbage.
                        const prev_was_scratch_remat = s.class == .gp and s.src == target.scratch_gp and
                            out.items.len >= 2 + out_start and
                            out.items[out.items.len - 2] == .remat and
                            out.items[out.items.len - 2].remat.class == .gp and
                            out.items[out.items.len - 2].remat.dst == target.scratch_gp;
                        if (prev_was_scratch_remat) {
                            self.remat_inst[ci][s.src.index()] = .none;
                            self.remat_size[ci][s.src.index()] = 0;
                        }
                        if (cacheable and !prev_was_scratch_remat) {
                            self.slot[ci][s.src.index()] = s.slot;
                            self.size[ci][s.src.index()] = s.byte_size;
                            self.origin_edit[ci][s.src.index()] = NO_ORIGIN;
                        }
                    },
                    .move_reg => |m| {
                        try out.append(alloc, ed);
                        const ci = @backingInt(m.class);
                        const src_slot = self.slot[ci][m.src.index()];
                        const src_sz = self.size[ci][m.src.index()];
                        const src_orig = self.origin_edit[ci][m.src.index()];
                        const src_rm = self.remat_inst[ci][m.src.index()];
                        const src_rm_sz = self.remat_size[ci][m.src.index()];
                        const dst_cacheable = canCache(target, m.class, m.dst, m.byte_size, allow_scratch_gp);
                        if (src_slot != .none and src_sz == m.byte_size and dst_cacheable) {
                            self.slot[ci][m.dst.index()] = src_slot;
                            self.size[ci][m.dst.index()] = src_sz;
                            self.origin_edit[ci][m.dst.index()] = src_orig;
                        } else {
                            self.slot[ci][m.dst.index()] = .none;
                            self.origin_edit[ci][m.dst.index()] = NO_ORIGIN;
                        }
                        if (src_rm != .none and src_rm_sz == m.byte_size and dst_cacheable) {
                            self.remat_inst[ci][m.dst.index()] = src_rm;
                            self.remat_size[ci][m.dst.index()] = src_rm_sz;
                        } else {
                            self.remat_inst[ci][m.dst.index()] = .none;
                            self.remat_size[ci][m.dst.index()] = 0;
                        }
                    },
                    .remat => |r| {
                        const ci = @backingInt(r.class);
                        const is_expensive_remat = vfunc_p.insts.items[r.inst.index()].flags.is_hoistable;
                        // Only cache non-scratch GP/FP regs (or `scratch_gp` for `is_hoistable` 64-bit
                        // `movabs`, which `emitEditsSkipping` never folds into `mov $imm32, [disp]`).
                        const cacheable = canCache(target, r.class, r.dst, r.byte_size, allow_scratch_gp and is_expensive_remat);
                        // Mirror `.load_spill`: allow dropping a redundant hit on `scratch_gp` even
                        // when the current instruction doesn't permit caching new values in `scratch_gp`,
                        // avoiding a self-move `move_reg(r10, r10)` and premature cache eviction.
                        const allow_hit = cacheable or (r.class == .gp and r.dst == target.scratch_gp and r.byte_size >= 4);
                        if (allow_hit and self.remat_inst[ci][r.dst.index()] == r.inst and self.remat_size[ci][r.dst.index()] == r.byte_size) {
                            // `r.dst` already holds the exact rematerialized constant — drop duplicate!
                            continue;
                        }
                        if (is_expensive_remat and (r.class == .fp or r.byte_size >= 4)) {
                            if (self.findRematReg(r.class, r.inst, r.byte_size)) |cached_r| {
                                try out.append(alloc, .{ .move_reg = .{
                                    .class = r.class,
                                    .dst = r.dst,
                                    .src = cached_r,
                                    .byte_size = r.byte_size,
                                } });
                                self.invalidateReg(r.class, r.dst);
                                if (cacheable) {
                                    self.remat_inst[ci][r.dst.index()] = r.inst;
                                    self.remat_size[ci][r.dst.index()] = r.byte_size;
                                }
                                continue;
                            }
                        }
                        try out.append(alloc, ed);
                        self.invalidateReg(r.class, r.dst);
                        // FP constant rematerialization (e.g. x86_64 `fconst_bits`) may clobber `scratch_gp`.
                        if (r.class == .fp) self.invalidateReg(.gp, target.scratch_gp);
                        if (cacheable) {
                            self.remat_inst[ci][r.dst.index()] = r.inst;
                            self.remat_size[ci][r.dst.index()] = r.byte_size;
                        }
                    },
                }
            }

            const new_len: u32 = @intCast(out.items.len - out_start);
            range.* = if (new_len == 0) .{} else .{
                .start = out_start,
                .len = new_len,
            };
        }
    };

    var cache: Cache = .{};
    for (rpo_blocks) |bid| {
        const bi = bid.index();
        const blk = vfunc.blockConst(bid);
        cache.clear();

        for (blk.insts.items) |iid| {
            const inst = vfunc.insts.items[iid.index()];
            const ops = vfunc.instOperands(iid);
            // Skip rematerialized single-def instructions (matches `isInstRematSkipped`).
            if (inst.flags.is_remat and ops.len == 1 and ops[0].kind == .def) {
                const h = split_state.vreg_homes[ops[0].vreg.index()];
                if (h == .remat and h.remat == iid) {
                    before_inst[iid.index()] = .{};
                    after_inst[iid.index()] = .{};
                    continue;
                }
            }
            // For `.before_terminator` blocks, edge edits run right before `beforeInstEdits(iid)`,
            // so clear cache conservatively before the terminator.
            if (inst.flags.is_terminator and blk.succs.items.len == 1 and
                AllocResult.edgePlacement(vfunc, bid) == .before_terminator)
            {
                cache.clear();
            }

            const inst_preserves_scratch_gp = inst.flags.allow_scratch_gp_temp and
                !inst.flags.is_call and
                !inst.flags.is_terminator and
                (inst.clobbers_gp & vfunc.target.scratch_gp.mask()) == 0;

            try cache.processRange(gpa, vfunc, inst_preserves_scratch_gp, old_edits, &before_inst[iid.index()], &new_edits);

            // Invalidate every register modified or clobbered by `iid` (and `scratch_gp`
            // unless `iid` is explicitly proven scratch-free via `allow_scratch_gp_temp`).
            const op_regs = operand_regs[inst.operands.start .. inst.operands.start + inst.operands.len];
            for (ops, op_regs) |op, pr| {
                if (op.kind != .use and pr != .none) {
                    cache.invalidateReg(vfunc.vregInfo(op.vreg).class, pr);
                }
            }
            cache.invalidateMask(.gp, inst.clobbers_gp);
            cache.invalidateMask(.fp, inst.clobbers_fp);
            if (inst.flags.is_call and vfunc.target.fp_call_clobbers_wide != 0) {
                cache.invalidateWideFpMask(vfunc.target.fp_call_clobbers_wide);
            }
            if (!inst_preserves_scratch_gp) {
                cache.invalidateReg(.gp, vfunc.target.scratch_gp);
            }
            cache.invalidateReg(.fp, vfunc.target.scratch_fp);

            try cache.processRange(gpa, vfunc, inst_preserves_scratch_gp, old_edits, &after_inst[iid.index()], &new_edits);
        }

        // Eliminate redundant `store_spill` / `load_spill` pairs on outgoing edge edits
        // (e.g. spilled loop-carried phis copying `slot X -> reg -> slot X` on backedges).
        // Snapshot `cache` per sibling edge so mutations on edge 0 never leak into edge 1!
        // For `.before_terminator` single-successor blocks, edge edits execute BEFORE the
        // terminator's `before_inst` edits, so start from a clean cache conservatively.
        const edge_base_cache: Cache = if (blk.succs.items.len == 1 and AllocResult.edgePlacement(vfunc, bid) == .before_terminator)
            .{}
        else
            cache;
        for (0..blk.succs.items.len) |si| {
            const er = &edge_edits[block_edge_base[bi] + si];
            if (er.len == 0) {
                er.* = .{};
                continue;
            }
            var edge_cache = edge_base_cache;
            try edge_cache.processRange(gpa, vfunc, false, old_edits, er, &new_edits);
        }
    }

    edits.deinit(gpa);
    edits.* = new_edits;
}

/// Test entrypoint exposing `runForwardSpillCachePass` without requiring a full `SplitState`.
pub fn runForwardSpillCachePassForTest(
    gpa: Allocator,
    vfunc: *const VFunc,
    rpo_blocks: []const MBlockId,
    operand_regs: []const PhysReg,
    before_inst: []ExtraRange,
    after_inst: []ExtraRange,
    edge_edits: []ExtraRange,
    block_edge_base: []const u32,
    edits: *std.ArrayListUnmanaged(Edit),
) Allocator.Error!void {
    const empty_homes = try gpa.alloc(Location, vfunc.vregs.items.len);
    defer gpa.free(empty_homes);
    @memset(empty_homes, .none);
    const dummy: SplitState = .{
        .vreg_homes = empty_homes,
        .is_split = &.{},
        .vreg_span_ranges = &.{},
        .all_spans = &.{},
        .block_rpo_idx = &.{},
        .is_split_call_inst = &.{},
        .any_split = false,
    };
    try runForwardSpillCachePass(
        gpa,
        vfunc,
        rpo_blocks,
        &dummy,
        operand_regs,
        before_inst,
        after_inst,
        edge_edits,
        block_edge_base,
        edits,
    );
}

/// Backward intra-block pass that deletes dead `load_spill`, `move_reg`, and `remat` edits
/// whose destination register is guaranteed to be overwritten at full width before any read,
/// call, terminator, or block exit.
///
/// Why: Under high register pressure (e.g. ChaCha20), `legalizeInst` emits `after_inst[i]:
/// load_spill(r, save)` followed by `before_inst[i+1]: store_spill(r, save)` (removed by the
/// forward cache pass) and immediately overwrites `r` with another reload or def. Deleting the
/// dead restore removes both the redundant memory load and unlocks follow-up reload coalescing.
///
/// How: Tracks `dead_width[rc][reg]` backwards per block (`0` = potentially live).
/// - All registers start live (`0`) at block exit and before calls/returns/terminators/edge-edits.
/// - GP `load_spill` / `move_reg` / `remat` and `>= 4`-byte GP `VInst` defs unconditionally
///   overwrite all 64 bits (zero-extending on x86_64 and AArch64), so `kill_width = 8`; 1B/2B
///   GP `VInst` defs are partial-reg writes (`kill_width = 0`, never kill an earlier load).
/// - FP writes only kill widths `<= byte_size` so a 16B XMM load never kills a 32B YMM load.
/// - A `foldable` `before_inst` `load_spill` may be elided by target memory-operand folding,
///   so it only marks `dst` dead if `dst` is ALSO guaranteed overwritten by or after the
///   following `VInst` (`dead_after_inst[ci][dst] >= kill_width`).
fn eliminateDeadBlockSpillLoads(
    gpa: Allocator,
    vfunc: *const VFunc,
    rpo_blocks: []const MBlockId,
    split_state: *const SplitState,
    operand_regs: []const PhysReg,
    before_inst: []ExtraRange,
    after_inst: []ExtraRange,
    edge_edits: []ExtraRange,
    block_edge_base: []const u32,
    edits: *std.ArrayListUnmanaged(Edit),
) Allocator.Error!u32 {
    const old_edits = edits.items;
    if (old_edits.len == 0) return 0;

    const keep = try gpa.alloc(bool, old_edits.len);
    defer gpa.free(keep);
    @memset(keep, true);

    const target = vfunc.target;
    var deleted: u32 = 0;

    const processReverse = struct {
        fn run(
            tgt: TargetDesc,
            all_edits: []const Edit,
            range: ExtraRange,
            keep_mask: []bool,
            dead_w: *[2][64]u8,
            dead_after: *const [2][64]u8,
            del_count: *u32,
        ) void {
            if (range.len == 0) return;
            var ei: usize = range.len;
            while (ei > 0) {
                ei -= 1;
                const abs_idx = range.start + ei;
                const ed = all_edits[abs_idx];
                switch (ed) {
                    .load_spill => |l| {
                        const ci = @backingInt(l.class);
                        const di = l.dst.index();
                        const req_w: u8 = if (l.class == .gp) 8 else l.byte_size;
                        const kill_w: u8 = if (l.class == .gp) 8 else l.byte_size;
                        if (l.dst != tgt.scratchReg(l.class) and dead_w[ci][di] >= req_w) {
                            keep_mask[abs_idx] = false;
                            del_count.* += 1;
                        } else if (!l.foldable or dead_after[ci][di] >= kill_w) {
                            dead_w[ci][di] = @max(dead_w[ci][di], kill_w);
                        }
                    },
                    .store_spill => |s| {
                        dead_w[@backingInt(s.class)][s.src.index()] = 0;
                    },
                    .move_reg => |m| {
                        const ci = @backingInt(m.class);
                        const di = m.dst.index();
                        const si = m.src.index();
                        const req_w: u8 = if (m.class == .gp) 8 else m.byte_size;
                        const kill_w: u8 = if (m.class == .gp) 8 else m.byte_size;
                        if (m.dst != tgt.scratchReg(m.class) and dead_w[ci][di] >= req_w) {
                            keep_mask[abs_idx] = false;
                            del_count.* += 1;
                        } else {
                            dead_w[ci][di] = @max(dead_w[ci][di], kill_w);
                            dead_w[ci][si] = 0;
                        }
                    },
                    .remat => |r| {
                        const ci = @backingInt(r.class);
                        const di = r.dst.index();
                        const req_w: u8 = if (r.class == .gp) 8 else r.byte_size;
                        const kill_w: u8 = if (r.class == .gp) 8 else r.byte_size;
                        if (r.dst != tgt.scratchReg(r.class) and dead_w[ci][di] >= req_w) {
                            keep_mask[abs_idx] = false;
                            del_count.* += 1;
                        } else {
                            dead_w[ci][di] = @max(dead_w[ci][di], kill_w);
                        }
                    },
                }
            }
        }
    }.run;

    const zero_dead: [2][64]u8 = .{ @splat(0), @splat(0) };

    for (rpo_blocks) |bid| {
        const blk = vfunc.blockConst(bid);
        var dead_w: [2][64]u8 = zero_dead;

        var k: usize = blk.insts.items.len;
        while (k > 0) {
            k -= 1;
            const iid = blk.insts.items[k];
            const inst = vfunc.insts.items[iid.index()];
            const ops = vfunc.instOperands(iid);
            if (inst.flags.is_remat and ops.len == 1 and ops[0].kind == .def) {
                const h = split_state.vreg_homes[ops[0].vreg.index()];
                if (h == .remat and h.remat == iid) continue;
            }

            // 1. Walk `after_inst` edits in reverse (`after_inst` loads are never foldable).
            processReverse(target, old_edits, after_inst[iid.index()], keep, &dead_w, &zero_dead, &deleted);

            // 2. Step backward across `VInst` `iid`, recording `dead_after` for foldable
            //    `before_inst` reload verification.
            var dead_after: [2][64]u8 = zero_dead;
            if (inst.flags.is_call or inst.flags.is_ret or inst.flags.is_terminator) {
                dead_w = zero_dead;
            } else {
                dead_after = dead_w;
                const op_regs = operand_regs[inst.operands.start .. inst.operands.start + inst.operands.len];
                for (ops, op_regs) |op, pr| {
                    if (op.kind == .def and pr != .none) {
                        const info = vfunc.vregInfo(op.vreg);
                        const ci = @backingInt(info.class);
                        const kill_w: u8 = if (info.class == .gp)
                            (if (info.byte_size >= 4) 8 else 0)
                        else
                            info.byte_size;
                        if (kill_w > 0) {
                            dead_after[ci][pr.index()] = @max(dead_after[ci][pr.index()], kill_w);
                            dead_w[ci][pr.index()] = @max(dead_w[ci][pr.index()], kill_w);
                        }
                    }
                }
                // Any operand read by `iid` (including `.early_def` / tied `.use`) is LIVE before `iid`.
                for (ops, op_regs) |op, pr| {
                    if (op.kind != .def and pr != .none) {
                        const ci = @backingInt(vfunc.vregInfo(op.vreg).class);
                        dead_w[ci][pr.index()] = 0;
                    }
                }
                // Conservatively treat clobbered and scratch registers as potentially read/live.
                var cm_gp = inst.clobbers_gp | target.scratch_gp.mask();
                while (cm_gp != 0) {
                    const idx: usize = @ctz(cm_gp);
                    cm_gp &= cm_gp - 1;
                    dead_w[@backingInt(RegClass.gp)][idx] = 0;
                }
                var cm_fp = inst.clobbers_fp | target.scratch_fp.mask();
                while (cm_fp != 0) {
                    const idx: usize = @ctz(cm_fp);
                    cm_fp &= cm_fp - 1;
                    dead_w[@backingInt(RegClass.fp)][idx] = 0;
                }
            }

            // 3. Walk `before_inst` edits in reverse.
            processReverse(target, old_edits, before_inst[iid.index()], keep, &dead_w, &dead_after, &deleted);

            // Edge edits for `.before_terminator` blocks execute immediately before the
            // terminator's `before_inst`, so conservatively mark all regs live above them.
            if (inst.flags.is_terminator and blk.succs.items.len == 1 and
                AllocResult.edgePlacement(vfunc, bid) == .before_terminator)
            {
                dead_w = zero_dead;
            }
        }
    }

    if (deleted == 0) return 0;

    // Compact surviving edits in-place into a fresh flat buffer and update all ranges.
    var new_edits: std.ArrayListUnmanaged(Edit) = .empty;
    errdefer new_edits.deinit(gpa);
    try new_edits.ensureTotalCapacity(gpa, old_edits.len - deleted);

    const compactRange = struct {
        fn run(src: []const Edit, keep_mask: []const bool, range: *ExtraRange, out: *std.ArrayListUnmanaged(Edit)) void {
            if (range.len == 0) {
                range.* = .{};
                return;
            }
            const out_start: u32 = @intCast(out.items.len);
            for (range.start..range.start + range.len) |abs_idx| {
                if (keep_mask[abs_idx]) {
                    out.appendAssumeCapacity(src[abs_idx]);
                }
            }
            const new_len: u32 = @intCast(out.items.len - out_start);
            range.* = if (new_len == 0) .{} else .{ .start = out_start, .len = new_len };
        }
    }.run;

    for (rpo_blocks) |bid| {
        const bi = bid.index();
        const blk = vfunc.blockConst(bid);
        for (blk.insts.items) |iid| {
            compactRange(old_edits, keep, &before_inst[iid.index()], &new_edits);
            compactRange(old_edits, keep, &after_inst[iid.index()], &new_edits);
        }
        for (0..blk.succs.items.len) |si| {
            const er = &edge_edits[block_edge_base[bi] + si];
            if (er.len == 0) {
                er.* = .{};
                continue;
            }
            const out_start: u32 = @intCast(new_edits.items.len);
            new_edits.appendSliceAssumeCapacity(old_edits[er.start .. er.start + er.len]);
            er.start = out_start;
        }
    }

    edits.deinit(gpa);
    edits.* = new_edits;
    return deleted;
}

/// Lightweight per-block forward spill-cache hint used by `LegalizeCtx` during
/// forward-order `legalizeInst` traversal.
///
/// Why: Always selecting `@ctz(avail & ~lt_mask)` causes consecutive spilled-pointer
/// stores interleaved with spilled-value ALU ops (e.g. ChaCha20/BLAKE3 epilogues) to
/// repeatedly clobber the cached `out`/`cv` pointer register, defeating
/// `runForwardSpillCachePass` 14–16 times in a row.
///
/// How: Tracks which `(slot, byte_size)` is currently sitting unmodified in each free
/// register in forward execution order (mirroring `runForwardSpillCachePass`):
/// 1. When a spilled `.use` needs a free reg and its `(slot, byte_size)` is already in a
///    free reg `r`, pick `r` so `runForwardSpillCachePass` deletes the `load_spill`!
/// 2. Otherwise prefer a free reg NOT currently holding another cached slot (`free_mask & ~cached_mask`)
///    so unrelated temps/defs avoid evicting cached pointers like `out`/`cv`.
/// Purely a preference hint among already-free regs — `runForwardSpillCachePass` remains
/// the sole authoritative proof of load elimination.
pub const BlockCacheHint = struct {
    cached_slot: [2][64]SpillSlot = .{ @splat(.none), @splat(.none) },
    cached_size: [2][64]u8 = .{ @splat(0), @splat(0) },
    /// Monotonic access stamp per `(class, reg)` for LRU eviction when every register
    /// in `free_mask` already holds a cached spill slot (keeps hot pointers like `out`/`cv`
    /// pinned while evicting stale single-use word reloads!).
    last_tick: [2][64]u32 = .{ @splat(0), @splat(0) },
    cached_mask: [2]u64 = .{ 0, 0 },
    tick: u32 = 1,

    pub fn clear(self: *BlockCacheHint) void {
        self.cached_slot = .{ @splat(.none), @splat(.none) };
        self.cached_size = .{ @splat(0), @splat(0) };
        self.last_tick = .{ @splat(0), @splat(0) };
        self.cached_mask = .{ 0, 0 };
        self.tick = 1;
    }

    pub fn set(self: *BlockCacheHint, rc: RegClass, r: PhysReg, slot: SpillSlot, byte_size: u8) void {
        const ci = @backingInt(rc);
        const ri = r.index();
        self.cached_slot[ci][ri] = slot;
        self.cached_size[ci][ri] = byte_size;
        self.last_tick[ci][ri] = self.tick;
        self.tick +|= 1;
        self.cached_mask[ci] |= r.mask();
    }

    pub fn invalidateReg(self: *BlockCacheHint, rc: RegClass, r: PhysReg) void {
        const ci = @backingInt(rc);
        const ri = r.index();
        self.cached_slot[ci][ri] = .none;
        self.cached_size[ci][ri] = 0;
        self.last_tick[ci][ri] = 0;
        self.cached_mask[ci] &= ~r.mask();
    }

    pub fn invalidateMask(self: *BlockCacheHint, rc: RegClass, mask: u64) void {
        const ci = @backingInt(rc);
        var m = mask & self.cached_mask[ci];
        while (m != 0) {
            const ri: usize = @ctz(m);
            m &= m - 1;
            self.cached_slot[ci][ri] = .none;
            self.cached_size[ci][ri] = 0;
            self.last_tick[ci][ri] = 0;
        }
        self.cached_mask[ci] &= ~mask;
    }

    pub fn invalidateSlot(self: *BlockCacheHint, slot: SpillSlot) void {
        for (0..2) |ci| {
            var m = self.cached_mask[ci];
            while (m != 0) {
                const ri: u6 = @intCast(@ctz(m));
                m &= m - 1;
                if (self.cached_slot[ci][ri] == slot) {
                    self.cached_slot[ci][ri] = .none;
                    self.cached_size[ci][ri] = 0;
                    self.last_tick[ci][ri] = 0;
                    self.cached_mask[ci] &= ~(@as(u64, 1) << ri);
                }
            }
        }
    }

    pub fn findCachedReg(self: *const BlockCacheHint, rc: RegClass, free_mask: u64, slot_opt: ?SpillSlot, byte_size: u8) ?PhysReg {
        const ci = @backingInt(rc);
        if (slot_opt) |s| {
            if (rc == .fp or byte_size >= 4) {
                var m = free_mask & self.cached_mask[ci];
                while (m != 0) {
                    const ri: u6 = @intCast(@ctz(m));
                    m &= m - 1;
                    if (self.cached_slot[ci][ri] == s and self.cached_size[ci][ri] == byte_size) {
                        return PhysReg.fromIndex(ri);
                    }
                }
            }
        }
        return null;
    }

    /// Selects a free register from `free_mask` (`!= 0`), preferring:
    /// 1. An exact `(slot, byte_size)` match already cached in `free_mask` (100% cache hit!),
    /// 2. A free register NOT holding another cached slot (`free_mask & ~cached_mask`),
    /// 3. The least-recently-used (minimum `last_tick`) cached register in `free_mask` so
    ///    repeatedly accessed spilled pointers (`out`, `cv`) survive across single-use reloads!
    pub fn pickFreeReg(self: *const BlockCacheHint, rc: RegClass, free_mask: u64, slot_opt: ?SpillSlot, byte_size: u8) PhysReg {
        assert(free_mask != 0);
        if (self.findCachedReg(rc, free_mask, slot_opt, byte_size)) |hit| return hit;
        const ci = @backingInt(rc);
        const uncached = free_mask & ~self.cached_mask[ci];
        if (uncached != 0) return PhysReg.fromIndex(@intCast(@ctz(uncached)));

        var best_ri: u6 = @intCast(@ctz(free_mask));
        var best_tick: u32 = self.last_tick[ci][best_ri];
        var m = free_mask & (free_mask - 1);
        while (m != 0) {
            const ri: u6 = @intCast(@ctz(m));
            m &= m - 1;
            const t = self.last_tick[ci][ri];
            if (t < best_tick) {
                best_tick = t;
                best_ri = ri;
            }
        }
        return PhysReg.fromIndex(best_ri);
    }

    /// Def-aware free-register selector for spilled non-tied `.use` operands (e.g. a load's
    /// spilled base pointer):
    /// 1. Exact cache hit outside `avoid_mask` (0 reloads AND survives this instruction's def!).
    /// 2. Exact cache hit inside `free_mask` (0 reloads right now!).
    /// 3. Otherwise (must reload), avoid `avoid_mask` when non-empty and pick from the HIGH
    ///    end (`63 - @clz`) of already-used/caller-saved uncached free registers so the newly
    ///    reloaded pointer sits opposite linear scan's low-bit `@ctz` def assignments (killing
    ///    cascading self-clobber reloads like BLAKE3's 8x `cv` prologue loads!).
    pub fn pickFreeRegUse(
        self: *const BlockCacheHint,
        rc: RegClass,
        free_mask: u64,
        avoid_mask: u64,
        prefer_mask: u64,
        slot_opt: ?SpillSlot,
        byte_size: u8,
    ) PhysReg {
        assert(free_mask != 0);
        const non_def = free_mask & ~avoid_mask;
        if (non_def != 0) {
            if (self.findCachedReg(rc, non_def, slot_opt, byte_size)) |hit| return hit;
        }
        if (self.findCachedReg(rc, free_mask, slot_opt, byte_size)) |hit| return hit;

        const cand = if (non_def != 0) non_def else free_mask;
        const ci = @backingInt(rc);
        const uncached = cand & ~self.cached_mask[ci];
        if (uncached != 0) {
            const pool = if ((uncached & prefer_mask) != 0) (uncached & prefer_mask) else uncached;
            return PhysReg.fromIndex(@intCast(63 - @clz(pool)));
        }

        var best_ri: u6 = @intCast(@ctz(cand));
        var best_tick: u32 = self.last_tick[ci][best_ri];
        var m = cand & (cand - 1);
        while (m != 0) {
            const ri: u6 = @intCast(@ctz(m));
            m &= m - 1;
            const t = self.last_tick[ci][ri];
            if (t < best_tick) {
                best_tick = t;
                best_ri = ri;
            }
        }
        return PhysReg.fromIndex(best_ri);
    }

    pub fn applyEdits(self: *BlockCacheHint, target: TargetDesc, edits_slice: []const Edit) void {
        for (edits_slice) |ed| {
            switch (ed) {
                .load_spill => |l| {
                    if (l.dst != target.scratchReg(l.class) and (l.class == .fp or l.byte_size >= 4)) {
                        self.set(l.class, l.dst, l.slot, l.byte_size);
                    } else {
                        self.invalidateReg(l.class, l.dst);
                    }
                },
                .store_spill => |s| {
                    self.invalidateSlot(s.slot);
                    if (s.src != target.scratchReg(s.class) and (s.class == .fp or s.byte_size >= 4)) {
                        self.set(s.class, s.src, s.slot, s.byte_size);
                    }
                },
                .move_reg => |m| {
                    const ci = @backingInt(m.class);
                    const si = m.src.index();
                    const s_slot = self.cached_slot[ci][si];
                    const s_sz = self.cached_size[ci][si];
                    if (s_slot != .none and s_sz == m.byte_size and m.dst != target.scratchReg(m.class) and
                        (m.class == .fp or m.byte_size >= 4))
                    {
                        self.set(m.class, m.dst, s_slot, s_sz);
                    } else {
                        self.invalidateReg(m.class, m.dst);
                    }
                },
                .remat => |rm| self.invalidateReg(rm.class, rm.dst),
            }
        }
    }
};

