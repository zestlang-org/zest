//! Loop-aware hot-path block layout, cold-tail validation, and static branch-preference
//! heuristics for ZestSSA x86_64 MIR emission.
//!
//! Computes the emission order (`computeBlockEmitOrderFull`) that keeps loop bodies
//! contiguous with fall-through backedges, prefers non-null pointer dereferences and
//! non-negative signed fast paths, and validates `.text.unlikely` cold-section splits
//! (`validateColdSplitIdx`).

const std = @import("std");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;

const Mir = @import("../../../codegen/x86_64/Mir.zig");
const mach = @import("../../mach.zig");
const isel = @import("isel.zig");

const X86Op = isel.X86Op;
const MBlockId = mach.MBlockId;

/// Returns `true` iff `bid` directly dereferences `target_vreg` as a memory base pointer
/// (load/store/cmp-mem/test-mem) within its leading instructions.
fn blockDerefsVReg(
    vfunc: *const mach.VFunc,
    isel_res: *const isel.IselResult,
    bid: MBlockId,
    target_vreg: mach.VReg,
) bool {
    const blk = vfunc.blockConst(bid);
    const limit = @min(blk.insts.items.len, 16);
    for (blk.insts.items[0..limit]) |iid| {
        const mi = vfunc.insts.items[iid.index()];
        const xop: X86Op = @fromBackingInt(@intCast(mi.arch_op));
        const ops = vfunc.instOperands(iid);
        switch (xop) {
            .load => if (ops.len >= 2 and ops[1].vreg == target_vreg) return true,
            .movbe_load => {
                const m = isel_res.mem_ops.items[mi.payload];
                if (m.slot == .none and ops.len >= 2 and ops[1].vreg == target_vreg) return true;
            },
            .movbe_store => {
                const m = isel_res.mem_ops.items[mi.payload];
                if (m.slot == .none and ops.len >= 2 and ops[0].vreg == target_vreg) return true;
            },
            .load_sib => {
                const m = isel_res.mem_ops.items[mi.payload];
                if (m.slot == .none and m.uav_id == isel.NONE_UAV and m.nav_id == isel.NONE_UAV and
                    ops.len >= 2 and ops[1].vreg == target_vreg) return true;
            },
            .store, .store_imm, .atomic_store_sc => if (ops.len >= 1 and ops[0].vreg == target_vreg) return true,
            .atomic_rmw => if (ops.len >= 2 and ops[1].vreg == target_vreg) return true,
            .store_sib, .atomic_store_sc_sib => {
                const m = isel_res.mem_ops.items[mi.payload];
                if (m.slot == .none and m.uav_id == isel.NONE_UAV and m.nav_id == isel.NONE_UAV and
                    ops.len >= 1 and ops[0].vreg == target_vreg) return true;
            },
            .store_sib_imm => {
                const m = isel_res.store_imm_ops.items[mi.payload].mem;
                if (m.slot == .none and m.uav_id == isel.NONE_UAV and m.nav_id == isel.NONE_UAV and
                    ops.len >= 1 and ops[0].vreg == target_vreg) return true;
            },
            .br_if_icmp_mem_imm, .br_if_test_mem_imm => {
                const cmp = isel_res.cmp_ops.items[mi.payload];
                if (cmp.slot == .none and ops.len >= 1 and ops[0].vreg == target_vreg) return true;
            },
            else => {},
        }
    }
    return false;
}

/// If `cur` branches on `ptr == 0` / `ptr != 0` (`br_if_icmp_imm` with `byte_size == 8` and
/// `imm32 == 0`) and the non-null arm dereferences `ptr` as a memory base pointer, returns
/// that non-null target block so layout places it in the zero-branch fallthrough.
pub fn nonNullDerefPreferred(
    vfunc: *const mach.VFunc,
    isel_res_opt: ?*const isel.IselResult,
    bt: []const MBlockId,
    cur: MBlockId,
) ?MBlockId {
    const isel_res = isel_res_opt orelse return null;
    const blk = vfunc.blockConst(cur);
    if (blk.succs.items.len != 2 or blk.insts.items.len == 0) return null;
    const term_id = blk.insts.items[blk.insts.items.len - 1];
    const term = vfunc.insts.items[term_id.index()];
    const xop: X86Op = @fromBackingInt(@intCast(term.arch_op));
    if (xop != .br_if_icmp_imm) return null;
    const cmp = isel_res.cmp_ops.items[term.payload];
    if (cmp.is_fp or cmp.byte_size != 8 or cmp.imm32 != 0) return null;
    if (cmp.icond != .eq and cmp.icond != .ne) return null;
    const ops = vfunc.instOperands(term_id);
    if (ops.len < 1) return null;
    const tested_vreg = ops[0].vreg;
    var raw_s0 = blk.succs.items[0].target;
    var raw_s1 = blk.succs.items[1].target;
    var steps: usize = 0;
    while (bt[raw_s0.index()] != .none and steps < bt.len) : (steps += 1) raw_s0 = bt[raw_s0.index()];
    steps = 0;
    while (bt[raw_s1.index()] != .none and steps < bt.len) : (steps += 1) raw_s1 = bt[raw_s1.index()];
    const nz_tgt = if (cmp.icond == .ne) raw_s0 else raw_s1;
    if (blockDerefsVReg(vfunc, isel_res, nz_tgt, tested_vreg)) return nz_tgt;
    return null;
}

/// Follows `bypass_target` chains and pure empty single-successor critical-edge trampolines
/// (`is_trampoline and insts.len == 0 and succs.len == 1`) to locate the underlying target
/// block without walking past trampolines into which `mach_licm` hoisted instructions.
fn resolveEmptyTrampolineTarget(
    vfunc: *const mach.VFunc,
    bt: []const MBlockId,
    raw_bid: MBlockId,
) MBlockId {
    var bid = raw_bid;
    var steps: usize = 0;
    while (steps < bt.len + 4) : (steps += 1) {
        if (bt[bid.index()] != .none) {
            bid = bt[bid.index()];
            continue;
        }
        const b = vfunc.blockConst(bid);
        if (b.is_trampoline and b.insts.items.len == 0 and b.succs.items.len == 1) {
            bid = b.succs.items[0].target;
            continue;
        }
        break;
    }
    return bid;
}

/// Returns `true` iff `raw_bid` (following bypasses and pure empty single-successor trampolines)
/// is a trivial early-return block: 0 successors, `1..=4` VInsts ending in `.ret` (NOT a tail
/// call), with no calls, memory operations, or ALU work — only constant/symbol materialization
/// and trivial casts (e.g. `return false;`, `return null;`, `return 0;`, or bare `return;`).
fn isTrivialEarlyRet(
    vfunc: *const mach.VFunc,
    bt: []const MBlockId,
    raw_bid: MBlockId,
) bool {
    const bid = resolveEmptyTrampolineTarget(vfunc, bt, raw_bid);
    const blk = vfunc.blockConst(bid);
    if (blk.is_trampoline or blk.succs.items.len != 0) return false;
    if (blk.insts.items.len == 0 or blk.insts.items.len > 4) return false;
    const last_xop: X86Op = @fromBackingInt(@intCast(vfunc.insts.items[blk.insts.items[blk.insts.items.len - 1].index()].arch_op));
    if (last_xop != .ret) return false;
    for (blk.insts.items[0 .. blk.insts.items.len - 1]) |iid| {
        const xop: X86Op = @fromBackingInt(@intCast(vfunc.insts.items[iid.index()].arch_op));
        switch (xop) {
            .mov_imm, .fconst_bits, .sym_addr, .sym_uav, .zext, .sext, .trunc, .trunc_i1 => {},
            else => return false,
        }
    }
    return true;
}

/// Detects an early null/zero guard (`if (ptr == null) return false/0/void; <body...>`) whose
/// `== 0` arm is a trivial early return (`isTrivialEarlyRet`) and whose `!= 0` arm enters a
/// non-trivial multi-block body (`!is_ret[nz_real]`, resolving pure empty trampolines, e.g.
/// `check_stack_depth(); switch(...)` in `expression_tree_walker_impl`).
///
/// Why: `reaches_call_or_trap` otherwise ranks the call-free trivial `return false` block ahead
/// of a body that starts with a call, forcing a taken 6-byte `jne` on every non-null call.
///
/// How: Only matches explicit `== 0 -> trivial ret` guards (never `!= 0 -> ret` like
/// `if (context->isReset) return;`), requires `!is_ret[nz_real]` after resolving pure empty
/// trampolines (so single-block `if (ptr != null) free(ptr);` or critical-edge trampolines into
/// shared `call + ret` blocks keep their null return inline), and cannot disturb shrink-wrapped
/// leaf fast paths (whose `F` blocks are partitioned ahead of `C` after layout).
fn earlyZeroGuardBodyPreferred(
    vfunc: *const mach.VFunc,
    isel_res_opt: ?*const isel.IselResult,
    bt: []const MBlockId,
    is_ret: []const bool,
    cur: MBlockId,
) ?MBlockId {
    const isel_res = isel_res_opt orelse return null;
    const blk = vfunc.blockConst(cur);
    if (blk.succs.items.len != 2 or blk.insts.items.len == 0) return null;
    const term_id = blk.insts.items[blk.insts.items.len - 1];
    const term = vfunc.insts.items[term_id.index()];
    const xop: X86Op = @fromBackingInt(@intCast(term.arch_op));
    if (xop != .br_if_icmp_imm and xop != .br_if_icmp_mem_imm) return null;
    const cmp = isel_res.cmp_ops.items[term.payload];
    if (cmp.is_fp or cmp.imm32 != 0) return null;
    if (cmp.icond != .eq and cmp.icond != .ne) return null;

    var raw_s0 = blk.succs.items[0].target;
    var raw_s1 = blk.succs.items[1].target;
    var steps: usize = 0;
    while (bt[raw_s0.index()] != .none and steps < bt.len) : (steps += 1) raw_s0 = bt[raw_s0.index()];
    steps = 0;
    while (bt[raw_s1.index()] != .none and steps < bt.len) : (steps += 1) raw_s1 = bt[raw_s1.index()];

    const zero_tgt = if (cmp.icond == .eq) raw_s0 else raw_s1;
    const nz_tgt = if (cmp.icond == .ne) raw_s0 else raw_s1;
    const nz_real = resolveEmptyTrampolineTarget(vfunc, bt, nz_tgt);
    if (is_ret[nz_real.index()]) return null;
    if (!isTrivialEarlyRet(vfunc, bt, zero_tgt)) return null;
    return nz_tgt;
}

/// Static branch prediction heuristic (`PRED_NEGATIVE_RETURN` / signed `< 0` unlikely):
/// when `cur` branches on a signed integer comparison against zero (`x <s 0`, `x >=s 0`,
/// `x <=s -1`, `x >s -1`, or a sign-bit `test` mask), returns the `>= 0` successor so block
/// layout places the common non-negative fast path straight-line as fallthrough and sinks
/// the negative sentinel/error/local-buffer path out-of-line.
///
/// Priority: Strictly subordinate to explicit `is_cold` / `@branchHint`, loop backedges/exits,
/// `earlyZeroGuardBodyPreferred`, `reaches_call_or_trap`, `is_ret`, and `nonNullDerefPreferred`,
/// breaking ties on equal non-cold diamond branches instead of arbitrary RPO order.
fn nonNegativeSignedPreferred(
    vfunc: *const mach.VFunc,
    isel_res_opt: ?*const isel.IselResult,
    bt: []const MBlockId,
    cur: MBlockId,
) ?MBlockId {
    const isel_res = isel_res_opt orelse return null;
    const blk = vfunc.blockConst(cur);
    if (blk.succs.items.len != 2 or blk.insts.items.len == 0) return null;
    const term_id = blk.insts.items[blk.insts.items.len - 1];
    const term = vfunc.insts.items[term_id.index()];
    const xop: X86Op = @fromBackingInt(@intCast(term.arch_op));

    const prefer_s0: bool = switch (xop) {
        .br_if_icmp_imm, .br_if_icmp_mem_imm, .br_if_icmp_sib_imm => blk_cmp: {
            const cmp = isel_res.cmp_ops.items[term.payload];
            if (cmp.is_fp) return null;
            if ((cmp.icond == .slt and cmp.imm32 == 0) or (cmp.icond == .sle and cmp.imm32 == -1)) {
                break :blk_cmp false; // `s0` is `< 0`, `s1` is `>= 0`
            }
            if ((cmp.icond == .sge and cmp.imm32 == 0) or (cmp.icond == .sgt and cmp.imm32 == -1)) {
                break :blk_cmp true; // `s0` is `>= 0`, `s1` is `< 0`
            }
            return null;
        },
        .br_if_test_imm, .br_if_test_mem_imm, .br_if_test_sib_imm => blk_tst: {
            const cmp = isel_res.cmp_ops.items[term.payload];
            if (cmp.is_fp) return null;
            const sign_mask: ?i32 = switch (cmp.byte_size) {
                1 => 0x80,
                2 => 0x8000,
                4 => @bitCast(@as(u32, 0x8000_0000)),
                else => null,
            };
            const sm = sign_mask orelse return null;
            if (cmp.imm32 != sm) return null;
            if (cmp.icond == .ne) break :blk_tst false; // `s0` is sign-bit-set (`< 0`)
            if (cmp.icond == .eq) break :blk_tst true; // `s0` is sign-bit-clear (`>= 0`)
            return null;
        },
        else => return null,
    };

    var tgt = blk.succs.items[if (prefer_s0) 0 else 1].target;
    var steps: usize = 0;
    while (bt[tgt.index()] != .none and steps < bt.len) : (steps += 1) tgt = bt[tgt.index()];
    return tgt;
}

/// Returns true iff a shrink-wrapped function's entire `C` region (`in_cold[bi] == true`)
/// consists exclusively of provably cold blocks (`block_is_cold[bi] == true` — terminating in
/// `trap`/`unreach`, explicitly marked `@branchHint(.cold)` / `try_cold`, or only reachable
/// through / exiting to cold blocks) and is therefore safe to banish to `.text.unlikely`.
///
/// Why: Shrink-wrapping is profitable even when `C` is a normal returning non-leaf path (like
/// `AllocSetAlloc` bump-pointer allocation or `smgrnblocks`), because `F` still avoids saving
/// callee-saved registers. Splitting a frequently-executed returning `C` into `.text.unlikely`
/// 6 MB away thrashes L1i/iTLB; keeping non-cold `C` inline in `.text` preserves 0-push fast
/// paths while reserving `.text.unlikely` strictly for genuinely cold error/trap/hinted paths.
pub fn isShrinkWrapColdTail(
    emit_order: []const MBlockId,
    in_cold: []const bool,
    block_is_cold: []const bool,
) bool {
    var any_c = false;
    for (emit_order) |bid| {
        const bi = bid.index();
        if (!in_cold[bi]) continue;
        any_c = true;
        if (!block_is_cold[bi]) return false;
    }
    return any_c;
}

/// Minimum number of real (non-pseudo) MIR instructions in a cold tail suffix to justify
/// splitting it into a separate `.text.unlikely` ELF atom (~24+ bytes of machine code,
/// ensuring the 6-byte cross-section `rel32` branch + ELF symbol overhead pays off cleanly).
const min_cold_split_real_insts: usize = 6;

/// Validates a candidate `cold_split_idx` separating hot MIR `[0..split_idx)` from a cold
/// tail `[split_idx..mir_code_len)` for ELF `.text.unlikely` out-of-line splitting.
///
/// Enforces all soundness and profitability invariants:
/// 1. Hot prefix is non-empty and its last real instruction never falls through (`ret`,
///    unconditional `jmp`, sibling tail-call `j`, `ud2`, or `int3`).
/// 2. Cold tail contains at least `min_cold_split_real_insts` real instructions and is
///    referenced by at least one jump from hot (no unreachable orphan cold atoms).
/// 3. No jump-table entry (or its resolved jump chain) targets `>= split_idx`, and no
///    instruction in cold references `.table` or `.rip_table`.
/// 4. No `.rip_inst` memory operand crosses `split_idx`.
pub fn validateColdSplitIdx(
    insts: std.MultiArrayList(Mir.Inst).Slice,
    extra: []const u32,
    table: []const Mir.Inst.Index,
    split_idx: Mir.Inst.Index,
) ?u32 {
    const mir_len = insts.len;
    if (split_idx == 0 or split_idx >= mir_len) return null;

    const tags = insts.items(.tag);
    const ops = insts.items(.ops);
    const datas = insts.items(.data);

    const resolveTarget = struct {
        fn get(t_arr: []const Mir.Inst.Tag, o_arr: []const Mir.Inst.Ops, d_arr: []const Mir.Inst.Data, start: Mir.Inst.Index) Mir.Inst.Index {
            var cur = start;
            var steps: u32 = 0;
            while (steps < 32 and cur < t_arr.len) : (steps += 1) {
                if (t_arr[cur] == .j and o_arr[cur] == .inst and d_arr[cur].inst.fixes == ._mp) {
                    const next = d_arr[cur].inst.inst;
                    if (next == cur) break;
                    cur = next;
                } else if (t_arr[cur] == .pseudo and o_arr[cur] != .pseudo_j_z_and_np_inst and o_arr[cur] != .pseudo_j_nz_or_p_inst and
                    o_arr[cur] != .pseudo_set_z_and_np_r and o_arr[cur] != .pseudo_set_nz_or_p_r and
                    o_arr[cur] != .pseudo_probe_align_ri_s and o_arr[cur] != .pseudo_probe_adjust_setup_rri_s and
                    o_arr[cur] != .pseudo_probe_adjust_loop_rr and o_arr[cur] != .pseudo_probe_adjust_unrolled_ri_s)
                {
                    if (cur + 1 >= t_arr.len) break;
                    cur += 1;
                } else break;
            }
            return cur;
        }
    }.get;

    // 1. Hot prefix must be non-empty and terminate with a non-falling-through instruction.
    var last_hot_real: ?usize = null;
    var i: usize = split_idx;
    while (i > 0) {
        i -= 1;
        if (tags[i] != .pseudo) {
            last_hot_real = i;
            break;
        }
        // Multi-instruction pseudos count as real (and fall through).
        switch (ops[i]) {
            .pseudo_j_z_and_np_inst,
            .pseudo_j_nz_or_p_inst,
            .pseudo_set_z_and_np_r,
            .pseudo_set_nz_or_p_r,
            .pseudo_probe_align_ri_s,
            .pseudo_probe_adjust_setup_rri_s,
            .pseudo_probe_adjust_loop_rr,
            .pseudo_probe_adjust_unrolled_ri_s,
            => return null,
            else => {},
        }
    }
    const last_hot = last_hot_real orelse return null;
    const hot_ends_cleanly = switch (tags[last_hot]) {
        .ret, .ud => true,
        .int => ops[last_hot] == .none,
        .j => switch (ops[last_hot]) {
            .inst => datas[last_hot].inst.fixes == ._mp,
            .r => datas[last_hot].r.fixes == ._mp,
            .m => datas[last_hot].x.fixes == ._mp,
            .extern_func, .nav, .uav, .lazy_sym => true,
            else => false,
        },
        else => false,
    };
    if (!hot_ends_cleanly) return null;

    // 2. Count real instructions in cold tail; reject tiny tails (< 6 insts / < ~24 bytes).
    var cold_real_insts: usize = 0;
    for (split_idx..mir_len) |ci| {
        if (tags[ci] != .pseudo) {
            cold_real_insts += 1;
        } else switch (ops[ci]) {
            .pseudo_j_z_and_np_inst,
            .pseudo_j_nz_or_p_inst,
            .pseudo_set_z_and_np_r,
            .pseudo_set_nz_or_p_r,
            .pseudo_probe_align_ri_s,
            .pseudo_probe_adjust_setup_rri_s,
            .pseudo_probe_adjust_loop_rr,
            .pseudo_probe_adjust_unrolled_ri_s,
            => cold_real_insts += 1,
            else => {},
        }
    }
    if (cold_real_insts < min_cold_split_real_insts) return null;

    // 3. Rel32 ELF `.rodata.jt` jump-table entries may target either hot (`< split_idx`) or
    //    cold (`>= split_idx`) via per-entry `R_X86_64_PC32` relocations against `func_sym` /
    //    `cold_sym`. Count cold-targeted entries toward `has_hot_to_cold` while step 4 still
    //    forbids any `.table` / `.rip_table` base load inside cold.
    var has_hot_to_cold = false;
    for (table) |entry| {
        if (entry >= split_idx or resolveTarget(tags, ops, datas, entry) >= split_idx) {
            has_hot_to_cold = true;
        }
    }

    // 4. Verify at least one hot jump or jump-table entry reaches cold, no jump-table base
    //    sits in cold, and no `.rip_inst` memory reference crosses `split_idx`.
    for (0..mir_len) |mi| {
        const in_cold_side = mi >= split_idx;
        switch (ops[mi]) {
            .inst, .pseudo_j_z_and_np_inst, .pseudo_j_nz_or_p_inst => {
                if (!in_cold_side) {
                    const tgt = resolveTarget(tags, ops, datas, datas[mi].inst.inst);
                    if (tgt >= split_idx) has_hot_to_cold = true;
                }
            },
            .rm,
            .mr,
            .rrm,
            .rmr,
            .mrr,
            .rmi,
            .mri,
            .rrmr,
            .rrmi,
            .m,
            .rmi_s,
            .rmi_u,
            .mi_s,
            .mi_u,
            .pseudo_cmov_nz_or_p_rm,
            .pseudo_set_z_and_np_m,
            .pseudo_set_nz_or_p_m,
            => {
                const payload: u32 = switch (ops[mi]) {
                    .rm, .mr, .pseudo_cmov_nz_or_p_rm, .pseudo_set_z_and_np_m, .pseudo_set_nz_or_p_m => datas[mi].rx.payload,
                    .rmi_s, .rmi_u => datas[mi].rx.payload + 1,
                    .rrm, .rmr, .mrr => datas[mi].rrx.payload,
                    .rmi, .mri => datas[mi].rix.payload,
                    .rrmr => datas[mi].rrrx.payload,
                    .rrmi => datas[mi].rrix.payload,
                    .m => datas[mi].x.payload,
                    .mi_s, .mi_u => datas[mi].x.payload + 1,
                    else => unreachable,
                };
                if (@as(u64, payload) + 1 < extra.len) {
                    const info: Mir.Memory.Info = @bitCast(extra[payload]);
                    if (in_cold_side and (info.base == .table or info.base == .rip_table)) return null;
                    if (info.base == .rip_inst) {
                        const raw_target = extra[payload + 1];
                        const resolved_target = resolveTarget(tags, ops, datas, raw_target);
                        if ((raw_target >= split_idx) != in_cold_side or (resolved_target >= split_idx) != in_cold_side) {
                            return null;
                        }
                    }
                }
            },
            else => {},
        }
    }
    if (!has_hot_to_cold) return null;

    return split_idx;
}

/// Computes a loop-aware hot-path block emission order from `rpo_blocks`.
///
/// Why: Raw RPO visits `then_bb` before `else_bb`, which places cold nested-branch handlers
/// (like JSON `'\\'` escape blocks) directly in the middle of hot inner loops, forcing an
/// extra taken branch on every iteration.
///
/// How:
/// 1. Detects natural loop headers via RPO backedges (`rpo_pos[h] <= rpo_pos[u]`) and marks
///    each block's innermost loop header and nesting depth in outer-to-inner RPO order.
/// 2. Greedily builds straight-line traces starting from entry `rpo_blocks[0]`:
///    - At a `br_if` inside a loop `L`, prefers staying inside `L` over exiting `L`.
///    - When both arms stay inside `L`, scores each arm to prefer short straight-line blocks
///      that directly target `L`'s header (direct latches) over nested-branch cold handlers.
///    - Keeps all non-cold blocks of a loop contiguous before leaving the loop, and defers
///      `trap`/`unreach` blocks to the end of the function.
pub fn computeBlockEmitOrderFull(
    gpa: Allocator,
    vfunc: *const mach.VFunc,
    rpo_blocks: []const MBlockId,
    bypass_target: []const MBlockId,
    skip_block: []const bool,
    isel_res_opt: ?*const isel.IselResult,
    is_cold_out: ?[]bool,
) Allocator.Error![]MBlockId {
    const num_blocks = vfunc.blocks.items.len;
    if (rpo_blocks.len == 0) return try gpa.alloc(MBlockId, 0);

    const resolve = struct {
        inline fn get(bt: []const MBlockId, b: MBlockId) MBlockId {
            var cur = b;
            var steps: usize = 0;
            while (bt[cur.index()] != .none and steps < bt.len) : (steps += 1) {
                cur = bt[cur.index()];
            }
            return cur;
        }
    }.get;

    // 1. Map each reachable block to its RPO position and classify cold/ret/call blocks.
    const rpo_pos = try gpa.alloc(u32, num_blocks);
    defer gpa.free(rpo_pos);
    @memset(rpo_pos, std.math.maxInt(u32));
    const is_cold = try gpa.alloc(bool, num_blocks);
    defer gpa.free(is_cold);
    @memset(is_cold, false);
    const is_ret = try gpa.alloc(bool, num_blocks);
    defer gpa.free(is_ret);
    @memset(is_ret, false);
    // Blocks executing a call or sibling tail call are treated as colder than call-free
    // sibling fast paths (e.g. `lappend` `call palloc` and `AllocSetAlloc` slow-path calls)
    // so the call-free hot path falls through straight-line with zero taken branches.
    const has_call = try gpa.alloc(bool, num_blocks);
    defer gpa.free(has_call);
    @memset(has_call, false);

    for (rpo_blocks, 0..) |bid, i| {
        const bi = bid.index();
        rpo_pos[bi] = @intCast(i);
        const blk = vfunc.blockConst(bid);
        if (blk.is_cold) is_cold[bi] = true;
        if (!blk.is_trampoline and blk.insts.items.len > 0) {
            const top: X86Op = @fromBackingInt(@intCast(vfunc.insts.items[blk.insts.items[blk.insts.items.len - 1].index()].arch_op));
            if (top == .trap or top == .unreach) is_cold[bi] = true;
            if (top == .ret or isTailCallOp(top)) is_ret[bi] = true;
            if (isTailCallOp(top)) {
                has_call[bi] = true;
            } else {
                for (blk.insts.items) |iid| {
                    if (vfunc.insts.items[iid.index()].flags.is_call) {
                        has_call[bi] = true;
                        break;
                    }
                }
            }
        }
    }
    // Propagate `has_call` and `is_cold` across single-successor critical-edge trampolines so a
    // trampoline feeding directly into a cold call or trap/cold arm is also sunk cleanly.
    for (rpo_blocks) |bid| {
        const blk = vfunc.blockConst(bid);
        if (blk.is_trampoline and blk.succs.items.len == 1) {
            const tgt = resolve(bypass_target, blk.succs.items[0].target);
            has_call[bid.index()] = has_call[tgt.index()];
            if (is_cold[tgt.index()]) is_cold[bid.index()] = true;
        }
    }

    // 2. Build CSR predecessor lists and outgoing edge counts on resolved edges for
    //    both loop membership backward BFS and multi-hop cold-call reachability.
    const pred_counts = try gpa.alloc(u32, num_blocks);
    defer gpa.free(pred_counts);
    @memset(pred_counts, 0);
    const unmarked_succs = try gpa.alloc(u32, num_blocks);
    defer gpa.free(unmarked_succs);
    @memset(unmarked_succs, 0);
    var total_edges: usize = 0;
    for (rpo_blocks) |bid| {
        if (skip_block[bid.index()]) continue;
        for (vfunc.blockConst(bid).succs.items) |edge| {
            const tgt = resolve(bypass_target, edge.target);
            if (rpo_pos[tgt.index()] != std.math.maxInt(u32)) {
                pred_counts[tgt.index()] += 1;
                unmarked_succs[bid.index()] += 1;
                total_edges += 1;
            }
        }
    }
    const pred_off = try gpa.alloc(u32, num_blocks + 1);
    defer gpa.free(pred_off);
    pred_off[0] = 0;
    for (0..num_blocks) |bi| pred_off[bi + 1] = pred_off[bi] + pred_counts[bi];
    const pred_buf = try gpa.alloc(MBlockId, total_edges);
    defer gpa.free(pred_buf);
    @memset(pred_counts, 0);
    for (rpo_blocks) |bid| {
        if (skip_block[bid.index()]) continue;
        for (vfunc.blockConst(bid).succs.items) |edge| {
            const tgt = resolve(bypass_target, edge.target);
            const ti = tgt.index();
            if (rpo_pos[ti] != std.math.maxInt(u32)) {
                pred_buf[pred_off[ti] + pred_counts[ti]] = bid;
                pred_counts[ti] += 1;
            }
        }
    }

    // 2a. Backward post-dominance propagation for `is_cold`: any non-entry block whose EVERY
    //     resolved outgoing edge leads into an `is_cold` block (e.g. a panic-arg setup block
    //     feeding a `.trap`/`.unreach` block) is also strictly cold so the entire cold error
    //     chain sinks together to the end of `emit_order`.
    {
        const cold_unmarked = try gpa.alloc(u32, num_blocks);
        defer gpa.free(cold_unmarked);
        @memcpy(cold_unmarked, unmarked_succs);
        var cq: std.ArrayListUnmanaged(MBlockId) = .empty;
        defer cq.deinit(gpa);
        const entry_bi = rpo_blocks[0].index();
        for (rpo_blocks) |bid| {
            const bi = bid.index();
            if (skip_block[bi]) continue;
            if (is_cold[bi]) try cq.append(gpa, bid);
        }
        var c_head: usize = 0;
        while (c_head < cq.items.len) : (c_head += 1) {
            const u = cq.items[c_head];
            const ui = u.index();
            for (pred_buf[pred_off[ui]..pred_off[ui + 1]]) |p| {
                const pi = p.index();
                if (pi == entry_bi or is_cold[pi]) continue;
                assert(cold_unmarked[pi] > 0);
                cold_unmarked[pi] -= 1;
                if (cold_unmarked[pi] == 0) {
                    is_cold[pi] = true;
                    try cq.append(gpa, p);
                }
            }
        }
    }
    // 2a'. Forward hot-reachability propagation for `is_cold` (when `entry` itself is hot):
    //      Any reachable block with NO path from `entry` avoiding `is_cold` blocks (e.g. inner
    //      `if`/`else` branches or loops nested inside an `@branchHint(.cold)` arm) can only
    //      execute after entering cold code, so it is strictly cold too. Hot rejoin blocks
    //      reachable via any non-cold path stay hot (`hot_reachable == true`).
    if (!is_cold[rpo_blocks[0].index()]) {
        const hot_reachable = try gpa.alloc(bool, num_blocks);
        defer gpa.free(hot_reachable);
        @memset(hot_reachable, false);
        var hq: std.ArrayListUnmanaged(MBlockId) = .empty;
        defer hq.deinit(gpa);
        const entry_bid = rpo_blocks[0];
        if (!skip_block[entry_bid.index()]) {
            hot_reachable[entry_bid.index()] = true;
            try hq.append(gpa, entry_bid);
        }
        var h_head: usize = 0;
        while (h_head < hq.items.len) : (h_head += 1) {
            const u = hq.items[h_head];
            for (vfunc.blockConst(u).succs.items) |edge| {
                const v = resolve(bypass_target, edge.target);
                const vi = v.index();
                if (rpo_pos[vi] == std.math.maxInt(u32) or skip_block[vi]) continue;
                if (is_cold[vi] or hot_reachable[vi]) continue;
                hot_reachable[vi] = true;
                try hq.append(gpa, v);
            }
        }
        for (rpo_blocks) |bid| {
            const bi = bid.index();
            if (skip_block[bi]) continue;
            if (!hot_reachable[bi]) is_cold[bi] = true;
        }
    }
    if (is_cold_out) |out| {
        @memcpy(out, is_cold);
    }

    // 2b. O(V+E) backward post-dominance propagation (`reaches_call_or_trap`):
    //     Marks block `b` cold whenever `b` itself executes a call/trap OR **every**
    //     outgoing edge of `b` leads into a block already marked `reaches_call_or_trap`
    //     (meaning any execution entering `b` must hit a call or trap before returning).
    //
    // Why: Sinks multi-hop cold guard chains like PostgreSQL `AllocSetFree`'s 5-block
    // `is_external -> ... -> call free / call ereport` chain behind its call-free fast-path
    // return arm, while never falsely marking call-free loops (whose backedges keep
    // `unmarked_succs > 0`) or normal joins that can return without calling.
    const reaches_call_or_trap = try gpa.alloc(bool, num_blocks);
    defer gpa.free(reaches_call_or_trap);
    @memset(reaches_call_or_trap, false);
    {
        var cold_q: std.ArrayListUnmanaged(MBlockId) = .empty;
        defer cold_q.deinit(gpa);
        for (rpo_blocks) |bid| {
            const bi = bid.index();
            if (skip_block[bi]) continue;
            if (has_call[bi] or is_cold[bi]) {
                reaches_call_or_trap[bi] = true;
                try cold_q.append(gpa, bid);
            }
        }
        var q_head: usize = 0;
        while (q_head < cold_q.items.len) : (q_head += 1) {
            const u = cold_q.items[q_head];
            const ui = u.index();
            for (pred_buf[pred_off[ui]..pred_off[ui + 1]]) |p| {
                const pi = p.index();
                if (reaches_call_or_trap[pi]) continue;
                assert(unmarked_succs[pi] > 0);
                unmarked_succs[pi] -= 1;
                if (unmarked_succs[pi] == 0) {
                    reaches_call_or_trap[pi] = true;
                    try cold_q.append(gpa, p);
                }
            }
        }
    }

    // 3. Identify true loop backedges via iterative DFS from `rpo_blocks[0]` (`dfs_state[tgt] == 1`
    //    means `tgt` is an active DFS ancestor of `u`, so DAG cross-edges `B -> C` where `C` is
    //    already finished are NEVER misclassified as loop backedges!).
    const Backedge = struct { from: MBlockId, to: MBlockId };
    var backedges: std.ArrayListUnmanaged(Backedge) = .empty;
    defer backedges.deinit(gpa);
    {
        const dfs_state = try gpa.alloc(u8, num_blocks);
        defer gpa.free(dfs_state);
        @memset(dfs_state, 0);
        const Frame = struct { bid: MBlockId, next_succ: usize };
        var stack: std.ArrayListUnmanaged(Frame) = .empty;
        defer stack.deinit(gpa);

        const entry = rpo_blocks[0];
        if (!skip_block[entry.index()]) {
            dfs_state[entry.index()] = 1;
            try stack.append(gpa, .{ .bid = entry, .next_succ = 0 });
        }
        while (stack.items.len > 0) {
            const top = &stack.items[stack.items.len - 1];
            const succs = vfunc.blockConst(top.bid).succs.items;
            if (top.next_succ < succs.len) {
                const raw_tgt = succs[top.next_succ].target;
                top.next_succ += 1;
                const tgt = resolve(bypass_target, raw_tgt);
                const ti = tgt.index();
                if (rpo_pos[ti] == std.math.maxInt(u32) or skip_block[ti]) continue;
                if (dfs_state[ti] == 0) {
                    dfs_state[ti] = 1;
                    try stack.append(gpa, .{ .bid = tgt, .next_succ = 0 });
                } else if (dfs_state[ti] == 1) {
                    try backedges.append(gpa, .{ .from = top.bid, .to = tgt });
                }
            } else {
                dfs_state[top.bid.index()] = 2;
                _ = stack.pop();
            }
        }
    }

    // Identify innermost loop header and nesting depth per block in outer-to-inner RPO order.
    const block_hdr = try gpa.alloc(MBlockId, num_blocks);
    defer gpa.free(block_hdr);
    @memset(block_hdr, .none);
    const block_depth = try gpa.alloc(u16, num_blocks);
    defer gpa.free(block_depth);
    @memset(block_depth, 0);

    const mark_stamp = try gpa.alloc(u32, num_blocks);
    defer gpa.free(mark_stamp);
    @memset(mark_stamp, 0);
    var bfs_q: std.ArrayListUnmanaged(MBlockId) = .empty;
    defer bfs_q.deinit(gpa);

    var stamp: u32 = 0;
    for (rpo_blocks) |h_bid| {
        const hi = h_bid.index();
        if (skip_block[hi]) continue;
        const h_pos = rpo_pos[hi];

        bfs_q.clearRetainingCapacity();
        var has_backedge = false;
        for (backedges.items) |be| {
            if (be.to != h_bid) continue;
            if (!has_backedge) {
                has_backedge = true;
                stamp += 1;
                mark_stamp[hi] = stamp;
            }
            const pi = be.from.index();
            if (mark_stamp[pi] != stamp) {
                mark_stamp[pi] = stamp;
                try bfs_q.append(gpa, be.from);
            }
        }
        if (!has_backedge) continue;
        block_hdr[hi] = h_bid;
        block_depth[hi] +|= 1;

        var q_head: usize = 0;
        while (q_head < bfs_q.items.len) : (q_head += 1) {
            const u = bfs_q.items[q_head];
            const ui = u.index();
            block_hdr[ui] = h_bid;
            block_depth[ui] +|= 1;
            for (pred_buf[pred_off[ui]..pred_off[ui + 1]]) |p| {
                const pi = p.index();
                if (mark_stamp[pi] != stamp and rpo_pos[pi] >= h_pos and rpo_pos[pi] != std.math.maxInt(u32)) {
                    mark_stamp[pi] = stamp;
                    try bfs_q.append(gpa, p);
                }
            }
        }
    }

    // Helper: score an in-loop successor candidate `cand` (relative to sibling `other`) for
    // fallthrough placement.
    //
    // Why: Blindly penalizing every `succs.len >= 2` block with `-80` broke short-circuit guard
    // chains inside loops (`if (b < 0x20 or b == '"' or b == '\\') count += 1;` in
    // `json_escape_scan`), pushing the 99%-taken predicate chain out-of-line and putting the rare
    // `count += 1` action block inline as fallthrough (2 taken branches per normal ASCII byte!).
    // How: Inspects the mutual edge topology between `cand` and `other`:
    // - Direct loop-header latches (`hits_hdr`) remain highest priority (+100, preserving
    //   `fnv1a_json_scan` hot-arm fallthrough over cold nested escape handlers).
    // - A multi-branch guard continuation targeting `other` (`is_guard_chain`, e.g. `check_b ->
    //   {action, check_c}`) scores +40 so chained `or`/`and` guards stay straight-line fallthrough.
    // - At the end of a triangle (`if (c) arm; join`), the join continuation (`is_triangle_join`)
    //   scores +20 and the 1-succ conditional side-arm (`is_triangle_arm`) scores -20, keeping
    //   normal execution 0-branch fallthrough and deferring rare action blocks out-of-line.
    // - At a 1-succ diamond (`cand -> J`, `other -> J`) at the tail of an `or`-guard chain
    //   (e.g. when `ifConvertPureBranches` folded the final predicate into `cmov`, making `cand`
    //   a 4-inst block and shared action `other` a 2-inst block), `other` has `in_deg > 1`
    //   (shared short-circuit target) while `cand` has `in_deg == 1` (unique continuation),
    //   so `cand` scores +30 to keep the entire normal path 0-branch fallthrough!
    const scoreInLoopArm = struct {
        fn hasSucc(vf: *const mach.VFunc, bt: []const MBlockId, from: MBlockId, tgt: MBlockId) bool {
            for (vf.blockConst(from).succs.items) |e| {
                const s = resolve(bt, e.target);
                if (s == tgt) return true;
                // Look through a single-successor critical-edge copy trampoline so a direct
                // loop latch with edge edits (`bb_norm -> tramp -> bb_hdr`) still scores as
                // `hits_hdr` rather than falling behind a nested-branch cold escape block.
                const sb = vf.blockConst(s);
                if (sb.is_trampoline and sb.succs.items.len == 1 and resolve(bt, sb.succs.items[0].target) == tgt) {
                    return true;
                }
            }
            return false;
        }

        fn score(
            vf: *const mach.VFunc,
            bt: []const MBlockId,
            poff: []const u32,
            call_flags: []const bool,
            cand: MBlockId,
            other: MBlockId,
            hdr: MBlockId,
            non_null_pref: ?MBlockId,
            non_neg_pref: ?MBlockId,
        ) i32 {
            const blk = vf.blockConst(cand);
            const call_penalty: i32 = if (call_flags[cand.index()] and !call_flags[other.index()]) -150 else 0;
            // Beats the 40-point `is_triangle_join (+20)` vs `is_triangle_arm (-20)` swing so
            // `if (ptr == null) 0 else ptr[-8]` triangles fall through the non-null deref arm,
            // while staying strictly below `hits_hdr (+100)` and `call_penalty (-150)`.
            const nn_bonus: i32 = if (non_null_pref == cand) 50 else 0;
            // Mild static tie-breaker (`+15`, strictly below `is_triangle_join (+20)`) so equal
            // in-loop signed `< 0` diamonds fall through the `>= 0` arm without overriding loop
            // latches, guard chains, triangles, call avoidance, or non-null derefs.
            const non_neg_bonus: i32 = if (non_neg_pref == cand) 15 else 0;
            if (blk.is_trampoline) {
                const tgt = resolve(bt, blk.succs.items[0].target);
                return (if (tgt == hdr) @as(i32, 200) else @as(i32, 20)) + call_penalty + nn_bonus + non_neg_bonus;
            }
            const hits_hdr = hasSucc(vf, bt, cand, hdr);
            const hits_other = hasSucc(vf, bt, cand, other);
            const other_blk = vf.blockConst(other);
            const other_hits_cand = hasSucc(vf, bt, other, cand);
            const is_guard_chain = blk.succs.items.len >= 2 and hits_other and !other_hits_cand;
            const is_triangle_join = other_blk.succs.items.len == 1 and other_hits_cand and !hits_other;
            const is_triangle_arm = blk.succs.items.len == 1 and hits_other and !other_hits_cand;
            const same_single_join = blk.succs.items.len == 1 and other_blk.succs.items.len == 1 and
                resolve(bt, blk.succs.items[0].target) == resolve(bt, other_blk.succs.items[0].target);
            const cand_in_deg = poff[cand.index() + 1] - poff[cand.index()];
            const other_in_deg = poff[other.index() + 1] - poff[other.index()];
            const is_unique_diamond_cont = same_single_join and cand_in_deg == 1 and other_in_deg > 1;

            var s: i32 = call_penalty + nn_bonus + non_neg_bonus;
            if (hits_hdr) {
                s += 100;
            } else if (is_guard_chain) {
                s += 40;
            } else if (is_unique_diamond_cont) {
                s += 30;
            } else if (is_triangle_join) {
                s += 20;
            } else if (is_triangle_arm) {
                s -= 20;
            } else if (blk.succs.items.len >= 2) {
                // Nested-branch cold handler inside loop (e.g. escape sequence).
                s -= 80;
            }
            s -= @intCast(@min(blk.insts.items.len, 64));
            return s;
        }
    }.score;

    // 4. Greedy loop-aware trace layout starting at `rpo_blocks[0]`.
    const placed = try gpa.alloc(bool, num_blocks);
    defer gpa.free(placed);
    @memset(placed, false);
    for (0..num_blocks) |bi| {
        if (skip_block[bi]) placed[bi] = true;
    }

    var order: std.ArrayListUnmanaged(MBlockId) = .empty;
    errdefer order.deinit(gpa);
    try order.ensureTotalCapacity(gpa, rpo_blocks.len);

    var cur_opt: ?MBlockId = if (!placed[rpo_blocks[0].index()]) rpo_blocks[0] else null;
    while (cur_opt) |cur| {
        order.appendAssumeCapacity(cur);
        placed[cur.index()] = true;

        const cur_blk = vfunc.blockConst(cur);
        const cur_hdr = block_hdr[cur.index()];
        const cur_depth = block_depth[cur.index()];

        var next_pick: ?MBlockId = null;
        if (cur_blk.succs.items.len == 1) {
            const s = resolve(bypass_target, cur_blk.succs.items[0].target);
            const si = s.index();
            if (rpo_pos[si] != std.math.maxInt(u32) and !placed[si] and !is_cold[si]) {
                if (cur_depth == 0 or block_hdr[si] == cur_hdr or block_depth[si] > cur_depth) {
                    next_pick = s;
                }
            }
        } else if (cur_blk.succs.items.len == 2) {
            const s0 = resolve(bypass_target, cur_blk.succs.items[0].target);
            const s1 = resolve(bypass_target, cur_blk.succs.items[1].target);
            const ok0 = rpo_pos[s0.index()] != std.math.maxInt(u32) and !placed[s0.index()] and !is_cold[s0.index()];
            const ok1 = rpo_pos[s1.index()] != std.math.maxInt(u32) and !placed[s1.index()] and !is_cold[s1.index()];

            const nn_pref = nonNullDerefPreferred(vfunc, isel_res_opt, bypass_target, cur);
            const non_neg_pref = nonNegativeSignedPreferred(vfunc, isel_res_opt, bypass_target, cur);
            if (cur_hdr != .none) {
                const in0 = ok0 and (block_hdr[s0.index()] == cur_hdr or block_depth[s0.index()] > cur_depth);
                const in1 = ok1 and (block_hdr[s1.index()] == cur_hdr or block_depth[s1.index()] > cur_depth);
                if (in0 and !in1) {
                    next_pick = s0;
                } else if (in1 and !in0) {
                    next_pick = s1;
                } else if (in0 and in1) {
                    const sc0 = scoreInLoopArm(vfunc, bypass_target, pred_off, reaches_call_or_trap, s0, s1, cur_hdr, nn_pref, non_neg_pref);
                    const sc1 = scoreInLoopArm(vfunc, bypass_target, pred_off, reaches_call_or_trap, s1, s0, cur_hdr, nn_pref, non_neg_pref);
                    if (sc1 > sc0) {
                        next_pick = s1;
                    } else if (sc0 > sc1) {
                        next_pick = s0;
                    } else {
                        next_pick = if (rpo_pos[s0.index()] <= rpo_pos[s1.index()]) s0 else s1;
                    }
                }
            } else {
                if (ok0 and !ok1) {
                    next_pick = s0;
                } else if (ok1 and !ok0) {
                    next_pick = s1;
                } else if (ok0 and ok1) {
                    // For early null/zero guards (`if (p == null) return false; body...`), keep the
                    // non-trivial body as straight-line fallthrough so non-null calls don't pay a
                    // taken 6-byte `jne` before entering the body (shrink-wrapped fast paths are
                    // partitioned ahead of `C` after layout and remain unaffected).
                    const zero_guard_body = earlyZeroGuardBodyPreferred(vfunc, isel_res_opt, bypass_target, is_ret, cur);
                    if (zero_guard_body == s0) {
                        next_pick = s0;
                    } else if (zero_guard_body == s1) {
                        next_pick = s1;
                    } else if (reaches_call_or_trap[s0.index()] and !reaches_call_or_trap[s1.index()]) {
                        // Prefer call-free fast-path successor over cold-call / multi-hop cold-chain
                        // sibling so hot paths (e.g. `lappend`, `AllocSetAlloc`, `AllocSetFree`) fall
                        // through inline with zero taken branches.
                        next_pick = s1;
                    } else if (reaches_call_or_trap[s1.index()] and !reaches_call_or_trap[s0.index()]) {
                        next_pick = s0;
                    } else if (is_ret[s0.index()] and !is_ret[s1.index()]) {
                        next_pick = s1;
                    } else if (is_ret[s1.index()] and !is_ret[s0.index()]) {
                        next_pick = s0;
                    } else if (nn_pref == s0) {
                        next_pick = s0;
                    } else if (nn_pref == s1) {
                        next_pick = s1;
                    } else if (non_neg_pref == s0) {
                        next_pick = s0;
                    } else if (non_neg_pref == s1) {
                        next_pick = s1;
                    } else {
                        next_pick = if (rpo_pos[s0.index()] <= rpo_pos[s1.index()]) s0 else s1;
                    }
                }
            }
        }

        if (next_pick == null and cur_hdr != .none) {
            // Keep remaining non-cold blocks of the current loop contiguous, preferring
            // call-free loop blocks before cold-call loop blocks.
            for (rpo_blocks) |cand| {
                const ci = cand.index();
                if (!placed[ci] and !is_cold[ci] and !reaches_call_or_trap[ci] and block_hdr[ci] == cur_hdr) {
                    next_pick = cand;
                    break;
                }
            }
            if (next_pick == null) {
                for (rpo_blocks) |cand| {
                    const ci = cand.index();
                    if (!placed[ci] and !is_cold[ci] and block_hdr[ci] == cur_hdr) {
                        next_pick = cand;
                        break;
                    }
                }
            }
        }
        if (next_pick == null) {
            // Outside loops, defer cold-call / multi-hop cold-chain blocks after call-free
            // blocks (and trap/unreach blocks last).
            for (rpo_blocks) |cand| {
                const ci = cand.index();
                if (!placed[ci] and !is_cold[ci] and !reaches_call_or_trap[ci]) {
                    next_pick = cand;
                    break;
                }
            }
        }
        if (next_pick == null) {
            for (rpo_blocks) |cand| {
                const ci = cand.index();
                if (!placed[ci] and !is_cold[ci]) {
                    next_pick = cand;
                    break;
                }
            }
        }
        if (next_pick == null) {
            for (rpo_blocks) |cand| {
                const ci = cand.index();
                if (!placed[ci]) {
                    next_pick = cand;
                    break;
                }
            }
        }
        cur_opt = next_pick;
    }

    return try order.toOwnedSlice(gpa);
}

/// Returns true iff `xop` is a sibling tail-call terminator (`jmp target` after epilogue).
pub inline fn isTailCallOp(xop: X86Op) bool {
    return xop == .tail_call_nav or
        xop == .tail_call_indirect or
        xop == .tail_call_indirect_mem or
        xop == .tail_call_memset;
}
