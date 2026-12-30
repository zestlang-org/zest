//! Shared AIR instruction/extra-array rewriting and operand-use helpers for ZestOpt.
//!
//! Why: Multiple ZestOpt passes (`sroa`, `short_circuit`, `swap_widen`, `unroll`,
//! `unwrap_block`, `dataflow`, `inline`) mutate `Air.instructions` and `Air.extra`,
//! count SSA operand uses across nested structured bodies, filter debug pseudo-ops,
//! and rebuild `switch_br` / `loop_switch_br` extra payloads. Centralising these
//! low-level primitives eliminates verbatim duplication while preserving exact
//! `Air.extra` layout and instruction-slice synchronization invariants.

const std = @import("std");
const Allocator = std.mem.Allocator;

const Air = @import("../Air.zig");
const Zcu = @import("../Zcu.zig");
const air_walk = @import("air_walk.zig");

/// Half-open `[start .. start + len)` slice index into `Air.extra` or a scratch buffer.
pub const ExtraRange = struct {
    start: u32,
    len: u32,
};

/// Descriptor for a single `switch_br` / `loop_switch_br` case captured before rewriting,
/// allowing `emitRewrittenSwitchExtra` to splice modified bodies alongside unchanged cases
/// in a single pre-allocated `Air.extra` append.
pub const SwitchCaseRange = struct {
    items: ExtraRange,
    ranges: ExtraRange,
    body: ExtraRange,
    new_body: ExtraRange = .{ .start = 0, .len = 0 },
    body_changed: bool = false,
};

/// Appends one instruction to `air_instructions` and immediately resynchronizes
/// `air.instructions` so subsequent reads through `air` never observe a stale slice
/// after backing-array reallocation.
pub fn appendInst(
    gpa: Allocator,
    air: *Air,
    air_instructions: *std.MultiArrayList(Air.Inst),
    tag: Air.Inst.Tag,
    data: Air.Inst.Data,
) Allocator.Error!Air.Inst.Index {
    const idx: Air.Inst.Index = @fromBackingInt(@as(u32, @intCast(air_instructions.len)));
    try air_instructions.append(gpa, .{ .tag = tag, .data = data });
    air.instructions = air_instructions.slice();
    return idx;
}

/// Appends an `Air.Block` extra payload (`[body.len, body...]`) to `air.extra` in a
/// single capacity-reserved write and returns its starting `Air.extra` index.
pub fn appendBlockExtra(
    gpa: Allocator,
    air: *Air,
    body: []const Air.Inst.Index,
) Allocator.Error!u32 {
    const start: u32 = @intCast(air.extra.items.len);
    try air.extra.ensureUnusedCapacity(gpa, 1 + body.len);
    air.extra.appendAssumeCapacity(@intCast(body.len));
    air.extra.appendSliceAssumeCapacity(@ptrCast(body));
    return start;
}

/// Callback state for `countOperandUse`.
pub const UseCountCtx = struct {
    use_counts: []u32,
};

/// Increments `u.use_counts[idx]` whenever `ref` refers to an instruction index within bounds.
pub fn countOperandUse(u: *UseCountCtx, ref: *Air.Inst.Ref) void {
    if (ref.toIndexAllowNone()) |idx| {
        const raw = @backingInt(idx);
        if (raw < u.use_counts.len) {
            u.use_counts[raw] += 1;
        }
    }
}

/// Recursively counts operand references across `body` and all nested structured AIR
/// control-flow bodies (`block`, `loop`, `dbg_inline_block`, `try*`, `cond_br`, `switch_br`).
pub fn countUsesBody(
    zcu: *const Zcu,
    air: *Air,
    body: []const Air.Inst.Index,
    use_counts: []u32,
) void {
    var u: UseCountCtx = .{ .use_counts = use_counts };
    const tags = air.instructions.items(.tag);
    for (body) |inst| {
        air_walk.forEachOperandAir(zcu, air, inst, &u, countOperandUse);
        switch (tags[@backingInt(inst)]) {
            .block, .loop => countUsesBody(zcu, air, air.unwrapBlock(inst).body, use_counts),
            .dbg_inline_block => countUsesBody(zcu, air, air.unwrapDbgBlock(inst).body, use_counts),
            .@"try", .try_cold => countUsesBody(zcu, air, air.unwrapTry(inst).else_body, use_counts),
            .try_ptr, .try_ptr_cold => countUsesBody(zcu, air, air.unwrapTryPtr(inst).else_body, use_counts),
            .cond_br => {
                const cb = air.unwrapCondBr(inst);
                countUsesBody(zcu, air, cb.then_body, use_counts);
                countUsesBody(zcu, air, cb.else_body, use_counts);
            },
            .switch_br, .loop_switch_br => {
                const sw = air.unwrapSwitch(inst);
                var it = sw.iterateCases();
                while (it.next()) |case| {
                    countUsesBody(zcu, air, case.body, use_counts);
                }
                const eb = it.elseBody();
                if (eb.len > 0) countUsesBody(zcu, air, eb, use_counts);
            },
            else => {},
        }
    }
}

/// Returns true iff `tag` is a pure statement-position debug marker (`dbg_stmt`/`dbg_empty_stmt`)
/// with no operands or runtime semantics.
pub fn isDbgOnly(tag: Air.Inst.Tag) bool {
    return tag == .dbg_stmt or tag == .dbg_empty_stmt;
}

/// Returns true iff `tag` is any runtime-noop debug pseudo-instruction (statement markers
/// plus variable/argument debug bindings).
pub fn isDbgNoop(tag: Air.Inst.Tag) bool {
    return isDbgOnly(tag) or
        tag == .dbg_var_val or tag == .dbg_var_ptr or tag == .dbg_arg_inline;
}

/// Scans `sw`'s cases from `air.extra` into `out` and returns the original `else` body range.
///
/// Why: Recording all source `ExtraRange` offsets before mutating `air.extra` lets a pass
/// recursively rewrite nested switch arms without holding slices into `air.extra.items`
/// across reallocations.
pub fn collectSwitchCaseRanges(
    air: *const Air,
    gpa: Allocator,
    sw: Air.UnwrappedSwitch,
    out: *std.ArrayListUnmanaged(SwitchCaseRange),
) Allocator.Error!ExtraRange {
    try out.ensureTotalCapacity(gpa, sw.cases_len);
    var cursor: u32 = sw.cases_start;
    var case_i: u32 = 0;
    while (case_i < sw.cases_len) : (case_i += 1) {
        const extra = air.extraData(Air.SwitchBr.Case, cursor);
        var idx: u32 = @intCast(extra.end);
        const items_start = idx;
        const items_len = extra.data.items_len;
        idx += items_len;
        const ranges_start = idx;
        const ranges_len = extra.data.ranges_len;
        idx += ranges_len * 2;
        const body_start = idx;
        const body_len = extra.data.body_len;
        idx += body_len;
        out.appendAssumeCapacity(.{
            .items = .{ .start = items_start, .len = items_len },
            .ranges = .{ .start = ranges_start, .len = ranges_len },
            .body = .{ .start = body_start, .len = body_len },
        });
        cursor = idx;
    }
    return .{ .start = cursor, .len = sw.else_body_len };
}

/// Appends a rewritten `Air.SwitchBr` extra payload to `air.extra` and returns its start index.
///
/// How: Pre-allocates `total_words` once before reading existing ranges from `air.extra.items`,
/// guaranteeing source slices below `start` cannot be invalidated by reallocation.
pub fn emitRewrittenSwitchExtra(
    air: *Air,
    gpa: Allocator,
    hints: ExtraRange,
    cases: []const SwitchCaseRange,
    case_insts_buf: []const Air.Inst.Index,
    else_orig: ExtraRange,
    else_new: []const Air.Inst.Index,
    else_changed: bool,
) Allocator.Error!u32 {
    const final_else_len: u32 = if (else_changed) @intCast(else_new.len) else else_orig.len;
    var total_words: usize = 2 + hints.len + final_else_len;
    for (cases) |c| {
        const blen: usize = if (c.body_changed) c.new_body.len else c.body.len;
        total_words += 3 + c.items.len + @as(usize, c.ranges.len) * 2 + blen;
    }
    try air.extra.ensureUnusedCapacity(gpa, total_words);
    const start: u32 = @intCast(air.extra.items.len);
    air.extra.appendAssumeCapacity(@intCast(cases.len));
    air.extra.appendAssumeCapacity(final_else_len);
    air.extra.appendSliceAssumeCapacity(air.extra.items[hints.start..][0..hints.len]);
    for (cases) |c| {
        const blen: u32 = if (c.body_changed) c.new_body.len else c.body.len;
        air.extra.appendAssumeCapacity(c.items.len);
        air.extra.appendAssumeCapacity(c.ranges.len);
        air.extra.appendAssumeCapacity(blen);
        air.extra.appendSliceAssumeCapacity(air.extra.items[c.items.start..][0..c.items.len]);
        air.extra.appendSliceAssumeCapacity(air.extra.items[c.ranges.start..][0 .. @as(usize, c.ranges.len) * 2]);
        if (c.body_changed) {
            air.extra.appendSliceAssumeCapacity(@ptrCast(case_insts_buf[c.new_body.start..][0..c.new_body.len]));
        } else {
            air.extra.appendSliceAssumeCapacity(air.extra.items[c.body.start..][0..c.body.len]);
        }
    }
    if (else_changed) {
        air.extra.appendSliceAssumeCapacity(@ptrCast(else_new));
    } else {
        air.extra.appendSliceAssumeCapacity(air.extra.items[else_orig.start..][0..else_orig.len]);
    }
    return start;
}
