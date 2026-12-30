//! Target-independent Alias Analysis (`BasicAA` + `nocapture` + bounded non-negative
//! offset ranges) for ZestSSA.
//!
//! Tracks SSA pointer provenance (`BaseObj` / `PtrOrigin`), slot escape sets, and
//! Core Zest parameter alias masks (`param_const_ro_mask`, `param_mut_noalias_mask`)
//! so LICM, GVN, loop vectorization, and dead-load elimination can prove disjointness
//! and call non-clobbering in O(1) per query.

const std = @import("std");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;

const ir = @import("ir.zig");
const cfg_mod = @import("cfg.zig");

const Func = ir.Func;
const Inst = ir.Inst;
const InstId = ir.InstId;
const SlotId = ir.SlotId;
const Cfg = cfg_mod.Cfg;

/// Abstract memory base object for SSA pointer origin tracking.
///
/// `param` stores the entry block parameter index (`0..bb0.params.len-1`) directly so Core
/// Zest `param_const_ro_mask` / `param_mut_noalias_mask` lookups take a single O(1) bit test
/// with zero auxiliary lookup tables.
pub const BaseObj = union(enum) {
    slot: SlotId,
    param: u32,
    sym: struct { kind: ir.SymKind, id: u32 },
    arg_area: u32,
    call_area: u32,
    unknown: InstId,

    pub fn eql(a: BaseObj, b: BaseObj) bool {
        return switch (a) {
            .slot => |s| b == .slot and b.slot == s,
            .param => |p| b == .param and b.param == p,
            .sym => |s| b == .sym and b.sym.kind == s.kind and b.sym.id == s.id,
            .arg_area => |x| b == .arg_area and b.arg_area == x,
            .call_area => |x| b == .call_area and b.call_area == x,
            .unknown => |u| b == .unknown and b.unknown == u,
        };
    }
};

pub const PtrOrigin = struct {
    base: BaseObj,
    off: ?i64 = null,
    /// When `off == null` and `has_range == true`, the pointer lies within the proven
    /// non-negative, wrap-free byte interval `[min_off, max_off]` relative to `base`.
    min_off: i64 = 0,
    max_off: i64 = 0,
    has_range: bool = false,
};

const ByteRange = struct {
    lo: i128,
    hi: i128,
};

pub const OffsetRange = struct {
    min: u64,
    max: u64,
};

/// Upper bound on byte offsets allowed in non-negative range disjointness proofs.
/// On 64-bit targets, capping at 2^47 guarantees `base + off` cannot wrap the 64-bit
/// address space across canonical memory; on 32-bit targets, capping at `maxInt(i32)`
/// guarantees no 32-bit address wraparound.
pub inline fn maxNoWrapOffset(ptr_bits: u8) u64 {
    return if (ptr_bits == 32) std.math.maxInt(i32) else (@as(u64, 1) << 47);
}

/// Computes a conservative non-negative, overflow-free byte range `[min, max]` for an
/// integer offset expression (bounded to depth 6, zero heap allocation).
///
/// Matches: non-negative `iconst`, `zext` from `<= 32`-bit integers, `sext` whose input
/// is itself proven non-negative, `bit_and` with a non-negative constant mask, `lshr`,
/// `urem` by a non-zero constant, and checked `shl`/`mul`/`add` over bounded sub-expressions.
pub fn nonNegBoundedRange(func: *const Func, id: InstId, depth: u8) ?OffsetRange {
    if (depth >= 6 or id == .none or id.index() >= func.insts.items.len) return null;
    const cap = maxNoWrapOffset(func.target.ptr_bits);
    const inst = func.instConst(id);
    const bits = inst.ty.bitSize(func.target);
    if (!inst.ty.isInt() or bits == 0 or bits > 64) return null;
    const bit_mask: u64 = if (bits == 64) std.math.maxInt(u64) else (@as(u64, 1) << @intCast(bits)) - 1;
    const ty_max: u64 = @min(bit_mask, cap);

    return switch (inst.op) {
        .iconst => blk: {
            const v = inst.data.imm64 & bit_mask;
            if (v > ty_max) break :blk null;
            break :blk .{ .min = v, .max = v };
        },
        .zext => blk: {
            const src_id = inst.data.un.a;
            if (src_id == .none or src_id.index() >= func.insts.items.len) break :blk null;
            const src_bits = func.instConst(src_id).ty.bitSize(func.target);
            if (src_bits == 0 or src_bits > 32) break :blk null;
            if (nonNegBoundedRange(func, src_id, depth + 1)) |sub| {
                if (sub.max <= ty_max) break :blk sub;
            }
            const smax = (@as(u64, 1) << @intCast(src_bits)) - 1;
            if (smax > ty_max) break :blk null;
            break :blk .{ .min = 0, .max = smax };
        },
        .sext => blk: {
            // Only accept `sext` when its input is itself proven non-negative within the
            // source type's signed positive half (so sign extension cannot turn it negative).
            const src_id = inst.data.un.a;
            if (src_id == .none or src_id.index() >= func.insts.items.len) break :blk null;
            const src_bits = func.instConst(src_id).ty.bitSize(func.target);
            if (src_bits == 0 or src_bits > 64) break :blk null;
            const src_signed_max: u64 = (@as(u64, 1) << @intCast(src_bits - 1)) - 1;
            const sub = nonNegBoundedRange(func, src_id, depth + 1) orelse break :blk null;
            if (sub.max > src_signed_max or sub.max > ty_max) break :blk null;
            break :blk sub;
        },
        .shr_u => blk: {
            const sh_i = func.instConst(inst.data.bin.b);
            if (sh_i.op != .iconst) break :blk null;
            const sh = sh_i.data.imm64 & bit_mask;
            if (sh >= bits) break :blk null;
            if (nonNegBoundedRange(func, inst.data.bin.a, depth + 1)) |r| {
                const hi = r.max >> @intCast(sh);
                if (hi <= ty_max) break :blk .{ .min = r.min >> @intCast(sh), .max = hi };
            }
            const hi = bit_mask >> @intCast(sh);
            if (hi > ty_max) break :blk null;
            break :blk .{ .min = 0, .max = hi };
        },
        .rem_u => blk: {
            const mod_i = func.instConst(inst.data.bin.b);
            if (mod_i.op != .iconst) break :blk null;
            const m = mod_i.data.imm64 & bit_mask;
            if (m == 0) break :blk null;
            const hi = m - 1;
            if (hi > ty_max) break :blk null;
            break :blk .{ .min = 0, .max = hi };
        },
        .bit_and => blk: {
            const a = func.instConst(inst.data.bin.a);
            const b = func.instConst(inst.data.bin.b);
            if (b.op == .iconst) {
                const m = b.data.imm64 & bit_mask;
                if (m <= ty_max) break :blk .{ .min = 0, .max = m };
            }
            if (a.op == .iconst) {
                const m = a.data.imm64 & bit_mask;
                if (m <= ty_max) break :blk .{ .min = 0, .max = m };
            }
            break :blk null;
        },
        .shl => blk: {
            const sh_i = func.instConst(inst.data.bin.b);
            if (sh_i.op != .iconst) break :blk null;
            const sh = sh_i.data.imm64 & bit_mask;
            if (sh >= bits or sh > 31) break :blk null;
            const scale: u64 = @as(u64, 1) << @intCast(sh);
            const r = nonNegBoundedRange(func, inst.data.bin.a, depth + 1) orelse break :blk null;
            const hi = std.math.mul(u64, r.max, scale) catch break :blk null;
            if (hi > ty_max) break :blk null;
            const lo = r.min * scale;
            break :blk .{ .min = lo, .max = hi };
        },
        .mul => blk: {
            const a_i = func.instConst(inst.data.bin.a);
            const b_i = func.instConst(inst.data.bin.b);
            var c: u64 = 0;
            var other: InstId = .none;
            if (b_i.op == .iconst) {
                c = b_i.data.imm64 & bit_mask;
                other = inst.data.bin.a;
            } else if (a_i.op == .iconst) {
                c = a_i.data.imm64 & bit_mask;
                other = inst.data.bin.b;
            } else break :blk null;
            if (c == 0 or c > ty_max) break :blk null;
            const r = nonNegBoundedRange(func, other, depth + 1) orelse break :blk null;
            const hi = std.math.mul(u64, r.max, c) catch break :blk null;
            if (hi > ty_max) break :blk null;
            const lo = r.min * c;
            break :blk .{ .min = lo, .max = hi };
        },
        .add => blk: {
            const ra = nonNegBoundedRange(func, inst.data.bin.a, depth + 1) orelse break :blk null;
            const rb = nonNegBoundedRange(func, inst.data.bin.b, depth + 1) orelse break :blk null;
            const hi = std.math.add(u64, ra.max, rb.max) catch break :blk null;
            if (hi > ty_max) break :blk null;
            const lo = ra.min + rb.min;
            break :blk .{ .min = lo, .max = hi };
        },
        else => null,
    };
}

/// Converts a `PtrOrigin` plus `(off, size)` into a wrap-free non-negative byte interval
/// `[lo, hi)` when proven bounded within `[0, maxNoWrapOffset(ptr_bits)]`.
fn originByteRange(o: PtrOrigin, off: i32, size: u32, ptr_bits: u8) ?ByteRange {
    const cap: i128 = @intCast(maxNoWrapOffset(ptr_bits));
    const min_base: i128 = if (o.off) |v|
        @as(i128, v)
    else if (o.has_range)
        @as(i128, o.min_off)
    else
        return null;
    const max_base: i128 = if (o.off) |v|
        @as(i128, v)
    else if (o.has_range)
        @as(i128, o.max_off)
    else
        return null;
    const lo = min_base + @as(i128, off);
    const hi = max_base + @as(i128, off) + @as(i128, size);
    if (lo < 0 or hi < lo or hi > cap) return null;
    return .{ .lo = lo, .hi = hi };
}

/// Function-wide pointer-origin, capture, and Core Zest alias/immutability analysis context.
///
/// Computes flat dense arrays (`origins`, `slot_captured`, `slot_is_arg_area`) in one RPO
/// pass and snapshots `Func`'s Core Zest borrow bitmasks so hot-path alias/clobber queries
/// execute in O(1) with zero pointer chasing.
pub const AliasCtx = struct {
    origins: []PtrOrigin,
    slot_captured: []bool,
    slot_is_arg_area: []bool,
    zest_verified: bool,
    param_const_ro_mask: u64,
    param_mut_noalias_mask: u64,
    ptr_bits: u8 = 64,

    pub fn compute(gpa: Allocator, func: *const Func, cfg: *const Cfg) Allocator.Error!AliasCtx {
        const num_insts = func.insts.items.len;
        const num_slots = func.slots.items.len;

        const origins = try gpa.alloc(PtrOrigin, num_insts);
        errdefer gpa.free(origins);
        for (origins, 0..) |*o, i| {
            o.* = .{ .base = .{ .unknown = InstId.fromIndex(@intCast(i)) }, .off = 0 };
        }

        const slot_captured = try gpa.alloc(bool, num_slots);
        errdefer gpa.free(slot_captured);
        const slot_is_arg_area = try gpa.alloc(bool, num_slots);
        errdefer gpa.free(slot_is_arg_area);
        for (func.slots.items, 0..) |slot, si| {
            slot_captured[si] = slot.escaped or slot.is_arg_area;
            slot_is_arg_area[si] = slot.is_arg_area;
        }

        // Compute pointer origins in RPO order (entry params + instructions).
        for (cfg.rpo) |bid| {
            const blk = func.blockConst(bid);
            for (blk.params.items) |pid| {
                const inst = func.instConst(pid);
                if (inst.ty == .ptr) {
                    if (bid.index() == 0) {
                        origins[pid.index()] = .{ .base = .{ .param = inst.data.param_index }, .off = 0 };
                    } else {
                        origins[pid.index()] = .{ .base = .{ .unknown = pid }, .off = 0 };
                    }
                }
            }
            for (blk.insts.items) |iid| {
                const inst = func.instConst(iid);
                if (inst.ty != .ptr) continue;
                origins[iid.index()] = switch (inst.op) {
                    .stack_addr => .{
                        .base = .{ .slot = inst.data.slot_off.slot },
                        .off = @intCast(inst.data.slot_off.off),
                    },
                    .sym_addr => .{
                        .base = .{ .sym = .{ .kind = inst.data.sym.kind, .id = inst.data.sym.id } },
                        .off = 0,
                    },
                    .arg_addr => .{
                        .base = .{ .arg_area = inst.data.param_index },
                        .off = 0,
                    },
                    .call_arg_addr => .{
                        .base = .{ .call_area = inst.data.param_index },
                        .off = 0,
                    },
                    .ptr_add => blk: {
                        const base_orig = origins[inst.data.bin.a.index()];
                        const off_inst = func.instConst(inst.data.bin.b);
                        const new_off: ?i64 = if (base_orig.off != null and off_inst.op == .iconst) off_b: {
                            const delta: i64 = if (func.target.ptr_bits == 32)
                                @as(i32, @bitCast(@as(u32, @truncate(off_inst.data.imm64))))
                            else
                                @bitCast(off_inst.data.imm64);
                            const sum = std.math.add(i64, base_orig.off.?, delta) catch break :off_b null;
                            if (func.target.ptr_bits == 32 and (sum < std.math.minInt(i32) or sum > std.math.maxInt(i32))) {
                                break :off_b null;
                            }
                            break :off_b sum;
                        } else null;
                        if (new_off != null) {
                            break :blk .{ .base = base_orig.base, .off = new_off };
                        }
                        const cap = maxNoWrapOffset(func.target.ptr_bits);
                        const base_min: ?i64 = if (base_orig.off) |v|
                            (if (v >= 0 and @as(u64, @intCast(v)) <= cap) v else null)
                        else if (base_orig.has_range)
                            base_orig.min_off
                        else
                            null;
                        const base_max: ?i64 = if (base_orig.off) |v| v else if (base_orig.has_range) base_orig.max_off else null;
                        if (base_min != null and base_max != null) {
                            if (nonNegBoundedRange(func, inst.data.bin.b, 0)) |off_r| {
                                const min_sum = std.math.add(i64, base_min.?, @intCast(off_r.min)) catch break :blk .{ .base = base_orig.base, .off = null };
                                const max_sum = std.math.add(i64, base_max.?, @intCast(off_r.max)) catch break :blk .{ .base = base_orig.base, .off = null };
                                if (min_sum >= 0 and @as(u64, @intCast(max_sum)) <= cap) {
                                    break :blk .{
                                        .base = base_orig.base,
                                        .off = null,
                                        .min_off = min_sum,
                                        .max_off = max_sum,
                                        .has_range = true,
                                    };
                                }
                            }
                        }
                        break :blk .{ .base = base_orig.base, .off = null };
                    },
                    else => .{ .base = .{ .unknown = iid }, .off = 0 },
                };
            }
        }

        // Compute conservative `slot_captured` across all reachable blocks.
        const CapCtx = struct {
            origins: []const PtrOrigin,
            captured: []bool,

            fn mark(c: *@This(), op_id: InstId) error{}!void {
                if (op_id == .none) return;
                if (c.origins[op_id.index()].base == .slot) {
                    c.captured[c.origins[op_id.index()].base.slot.index()] = true;
                }
            }
        };
        var cap_ctx: CapCtx = .{ .origins = origins, .captured = slot_captured };

        for (cfg.rpo) |bid| {
            const blk = func.blockConst(bid);
            for (blk.insts.items) |iid| {
                const inst = func.instConst(iid);
                switch (inst.op) {
                    .block_param, .iconst, .fconst, .vzero, .undef, .stack_addr, .sym_addr, .tls_addr, .arg_addr, .call_arg_addr, .ret_addr, .compiler_barrier, .a64_isb, .gpu_builtin, .gpu_push_const, .gpu_shared_ptr, .gpu_barrier, .gpu_cp_async_ctl, .trap, .unreach => {},
                    .asm_barrier, .a64_xpaclri, .a64_capture_context => try cap_ctx.mark(inst.data.un.a),
                    .ptr_add => {
                        // Base pointer derivation does not capture; offset cannot be a slot ptr.
                        try cap_ctx.mark(inst.data.bin.b);
                    },
                    .load => {},
                    .icmp => {
                        // Only null checks (`p == 0` / `p != 0`) are non-capturing; comparing a pointer
                        // against another pointer or non-zero address leaks its identity and captures it.
                        const a = inst.data.icmp.a;
                        const b = inst.data.icmp.b;
                        const a_zero = func.instConst(a).op == .iconst and func.instConst(a).data.imm64 == 0;
                        const b_zero = func.instConst(b).op == .iconst and func.instConst(b).data.imm64 == 0;
                        const is_null_check = (inst.data.icmp.cond == .eq or inst.data.icmp.cond == .ne) and (a_zero or b_zero);
                        if (!is_null_check) {
                            try cap_ctx.mark(a);
                            try cap_ctx.mark(b);
                        }
                    },
                    .store => {
                        // Destination address does not capture; stored VALUE does!
                        try cap_ctx.mark(inst.data.store.val);
                    },
                    .memcpy, .memmove => {
                        // Copying to/from a slot does not capture its address.
                    },
                    .memset => {},
                    .call => {
                        const args = func.extraInsts(inst.data.call.args);
                        const nc = inst.data.call.nocapture_mask;
                        for (args, 0..) |arg_id, ai| {
                            const is_nc = ai < 32 and ((nc & (@as(u32, 1) << @intCast(ai))) != 0);
                            if (!is_nc) try cap_ctx.mark(arg_id);
                        }
                    },
                    else => {
                        try func.forEachOperand(inst, &cap_ctx, error{}, CapCtx.mark);
                    },
                }
            }
        }

        return .{
            .origins = origins,
            .slot_captured = slot_captured,
            .slot_is_arg_area = slot_is_arg_area,
            .zest_verified = func.zest_verified,
            .param_const_ro_mask = if (func.zest_verified) func.param_const_ro_mask else 0,
            .param_mut_noalias_mask = if (func.zest_verified) func.param_mut_noalias_mask else 0,
            .ptr_bits = func.target.ptr_bits,
        };
    }

    pub fn deinit(self: *AliasCtx, gpa: Allocator) void {
        gpa.free(self.origins);
        gpa.free(self.slot_captured);
        gpa.free(self.slot_is_arg_area);
    }

    /// Returns true iff entry parameter `param_idx` is a deeply interior-immutable
    /// `*const T` / `[]const T` in a Core Zest verified function.
    pub inline fn isConstRoParam(self: *const AliasCtx, param_idx: u32) bool {
        return self.zest_verified and param_idx < 64 and
            ((self.param_const_ro_mask & (@as(u64, 1) << @intCast(param_idx))) != 0);
    }

    /// Returns true iff entry parameter `param_idx` is an exclusive mutable `*T` / `[]T`
    /// or `sret` pointer in a Core Zest verified function.
    pub inline fn isMutNoaliasParam(self: *const AliasCtx, param_idx: u32) bool {
        return self.zest_verified and param_idx < 64 and
            ((self.param_mut_noalias_mask & (@as(u64, 1) << @intCast(param_idx))) != 0);
    }

    /// Returns true iff `ptr` derives from a deeply interior-immutable `*const T` / `[]const T`
    /// Returns `true` if `ptr` provably points into immutable read-only storage:
    /// either a compiler-emitted `.uav` constant (`.rodata`, always immutable even
    /// outside Core Zest) or a deeply interior-immutable `*const T`/`[]const T`
    /// entry parameter of a Core Zest verified function.
    pub fn isConstRoPtr(self: *const AliasCtx, ptr: InstId) bool {
        if (ptr.index() >= self.origins.len) return false;
        const orig = self.origins[ptr.index()];
        if (orig.base == .sym and orig.base.sym.kind == .uav) return true;
        if (!self.zest_verified) return false;
        return orig.base == .param and self.isConstRoParam(orig.base.param);
    }

    /// Returns `true` if memory access `(ptr_a + off_a, size_a)` may alias `(ptr_b + off_b, size_b)`.
    /// Conservative: returns `false` ONLY when mathematically proven disjoint!
    pub fn mayAlias(
        self: *const AliasCtx,
        ptr_a: InstId,
        off_a: i32,
        size_a: u32,
        ptr_b: InstId,
        off_b: i32,
        size_b: u32,
    ) bool {
        if (size_a == 0 or size_b == 0) return false;
        if (ptr_a.index() >= self.origins.len or ptr_b.index() >= self.origins.len) return true;
        const oa = self.origins[ptr_a.index()];
        const ob = self.origins[ptr_b.index()];

        if (oa.base.eql(ob.base)) {
            if (oa.off != null and ob.off != null) {
                const a0: i128 = @as(i128, oa.off.?) + @as(i128, off_a);
                const b0: i128 = @as(i128, ob.off.?) + @as(i128, off_b);
                const a1: i128 = a0 + @as(i128, size_a);
                const b1: i128 = b0 + @as(i128, size_b);
                return a0 < b1 and b0 < a1;
            }
            if (originByteRange(oa, off_a, size_a, self.ptr_bits)) |ra| {
                if (originByteRange(ob, off_b, size_b, self.ptr_bits)) |rb| {
                    return ra.lo < rb.hi and rb.lo < ra.hi;
                }
            }
            return true;
        }

        // Distinct base objects:
        if (oa.base == .slot and ob.base == .slot) return false;
        if (oa.base == .slot and !self.slot_captured[oa.base.slot.index()]) return false;
        if (ob.base == .slot and !self.slot_captured[ob.base.slot.index()]) return false;
        if ((oa.base == .sym and (ob.base == .arg_area or ob.base == .call_area)) or
            (ob.base == .sym and (oa.base == .arg_area or oa.base == .call_area)))
        {
            return false;
        }

        if (self.zest_verified) {
            // 1. Exclusive mutable borrow (`*T`, `[]T`, `sret`) cannot alias any other entry param.
            if (oa.base == .param and ob.base == .param) {
                if (self.isMutNoaliasParam(oa.base.param) or self.isMutNoaliasParam(ob.base.param)) {
                    return false;
                }
            }
            // 2. Entry pointer parameter (`mut_noalias` or `const_ro`) cannot alias a local
            //    callee stack frame slot (`!is_arg_area`), which did not exist in the caller.
            if (oa.base == .param and ob.base == .slot and
                (self.isMutNoaliasParam(oa.base.param) or self.isConstRoParam(oa.base.param)) and
                !self.slot_is_arg_area[ob.base.slot.index()])
            {
                return false;
            }
            if (ob.base == .param and oa.base == .slot and
                (self.isMutNoaliasParam(ob.base.param) or self.isConstRoParam(ob.base.param)) and
                !self.slot_is_arg_area[oa.base.slot.index()])
            {
                return false;
            }
            // 3. Exclusive mutable borrow (`mut_noalias`, which excludes `std.atomic.Value` and
            //    `std.zest.Mutex`) cannot alias any global symbol (`.sym`): Core Zest forbids
            //    mutable globals of all other types and forbids mutating `const` globals.
            if (oa.base == .param and ob.base == .sym and self.isMutNoaliasParam(oa.base.param)) {
                return false;
            }
            if (ob.base == .param and oa.base == .sym and self.isMutNoaliasParam(ob.base.param)) {
                return false;
            }
        }
        return true;
    }

    /// Returns `true` if a non-volatile, non-atomic store to `(store_ptr + store_off, store_size)`
    /// may modify the bytes read by `(load_ptr + load_off, load_size)` with `load_flags`.
    ///
    /// Why separate from symmetric `mayAlias`: two `const_ro` params (or a `const_ro` param and
    /// an unknown read pointer) can legitimately overlap, so `mayAlias` stays `true`, whereas a
    /// non-atomic store in a `zest_verified` function can never mutate a deeply interior-immutable
    /// `*const T` / `[]const T` parameter.
    pub fn mayStoreClobber(
        self: *const AliasCtx,
        store_ptr: InstId,
        store_off: i32,
        store_size: u32,
        load_ptr: InstId,
        load_off: i32,
        load_size: u32,
        load_flags: ir.MemFlags,
    ) bool {
        if (load_flags.is_volatile or load_flags.is_atomic) return true;
        if (self.isConstRoPtr(load_ptr)) return false;
        return self.mayAlias(store_ptr, store_off, store_size, load_ptr, load_off, load_size);
    }

    /// Returns `true` if `call_inst` (`.call` or `.call_indirect`) may modify the bytes read by
    /// `(load_ptr + load_off, load_size)` with `load_flags`.
    ///
    /// Returns `false` when:
    /// - `load_ptr` is a deeply interior-immutable `*const T` / `[]const T` param in a
    ///   `zest_verified` function (and the load is neither volatile nor atomic), OR
    /// - `load_ptr` is an uncaptured local `StackSlot` that is NOT passed as an argument to
    ///   `call_inst`. Inspecting `call_inst`'s own arguments prevents miscompilation when a
    ///   `nocapture` call mutates `&x` directly while still preserving `x` across later unrelated calls.
    pub fn mayCallClobber(
        self: *const AliasCtx,
        func: *const Func,
        call_inst: *const Inst,
        load_ptr: InstId,
        load_off: i32,
        load_size: u32,
        load_flags: ir.MemFlags,
    ) bool {
        _ = load_off;
        _ = load_size;
        if (load_flags.is_volatile or load_flags.is_atomic) return true;
        if (self.isConstRoPtr(load_ptr)) return false;
        if (load_ptr.index() >= self.origins.len) return true;
        const base = self.origins[load_ptr.index()].base;
        if (base == .slot and !self.slot_captured[base.slot.index()]) {
            const args = func.extraInsts(call_inst.data.call.args);
            for (args) |arg_id| {
                if (arg_id.index() >= self.origins.len) return true;
                const ab = self.origins[arg_id.index()].base;
                if (ab == .slot and ab.slot == base.slot) return true;
            }
            return false;
        }
        return true;
    }

    pub fn sameExactLoc(
        self: *const AliasCtx,
        ptr_a: InstId,
        off_a: i32,
        ptr_b: InstId,
        off_b: i32,
    ) bool {
        if (ptr_a == ptr_b and off_a == off_b) return true;
        if (ptr_a.index() >= self.origins.len or ptr_b.index() >= self.origins.len) return false;
        const oa = self.origins[ptr_a.index()];
        const ob = self.origins[ptr_b.index()];
        if (!oa.base.eql(ob.base)) return false;
        if (oa.off == null or ob.off == null) return false;
        const a0: i128 = @as(i128, oa.off.?) + @as(i128, off_a);
        const b0: i128 = @as(i128, ob.off.?) + @as(i128, off_b);
        return a0 == b0;
    }

    pub fn exactByteDelta(
        self: *const AliasCtx,
        base_ptr: InstId,
        base_off: i32,
        sub_ptr: InstId,
        sub_off: i32,
    ) ?i128 {
        if (base_ptr == sub_ptr) {
            return @as(i128, sub_off) - @as(i128, base_off);
        }
        if (base_ptr.index() >= self.origins.len or sub_ptr.index() >= self.origins.len) return null;
        const oa = self.origins[base_ptr.index()];
        const ob = self.origins[sub_ptr.index()];
        if (!oa.base.eql(ob.base)) return null;
        if (oa.off == null or ob.off == null) return null;
        const a0: i128 = @as(i128, oa.off.?) + @as(i128, base_off);
        const b0: i128 = @as(i128, ob.off.?) + @as(i128, sub_off);
        return b0 - a0;
    }
};
