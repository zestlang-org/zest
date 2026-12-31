//! Constant materialization, typed load/store, and aggregate/memory lowering for AIR -> ZestSSA.
//!
//! Handles immutable constant-load folding (`tryFoldImmutableConstLoad`), typed
//! `emitLoadVal`/`emitStoreVal` and aggregate copy/fill helpers, `storeInternedConstInto`,
//! `lowerInternedConst`, `lowerConstPtr`/`lowerPushConstPtr`/`lowerSharedPtr`,
//! `lowerAggregateInit`, `lowerArraySplatInto`, `lowerUnionInit`, `lowerMemcopy`,
//! and `lowerMemset`. Extracted from `lower_air.zig`.

const std = @import("std");
const assert = std.debug.assert;

const Air = @import("../../Air.zig");
const InternPool = @import("../../InternPool.zig");
const Type = @import("../../Type.zig");
const Value = @import("../../Value.zig");
const codegen = @import("../../codegen.zig");

const ir = @import("../ir.zig");
const lower_air = @import("../lower_air.zig");
const abi = @import("abi.zig");

const InstId = ir.InstId;
const BlockId = ir.BlockId;
const ScalarType = ir.ScalarType;
const ICmpCond = ir.ICmpCond;
const MemFlags = ir.MemFlags;

const LowerError = lower_air.LowerError;
const LoweredVal = lower_air.LoweredVal;
const LowerCtx = lower_air.LowerCtx;
const memFlagsForAlign = LowerCtx.memFlagsForAlign;
const subFlags = LowerCtx.subFlags;
const constIntVal = abi.constIntVal;

/// Recursively flattens a small aggregate (`ty`) into up to `max_leaves` (16) non-overlapping
/// scalar leaf fields at exact byte offsets (`base_off + offset`).
///
/// Supported:
/// - `.@"struct"` with `.auto` or `.@"extern"` layout (never `.@"packed"`),
/// - `.array` with `1..=16` elements (including any sentinel element),
/// - scalar leaves (`mapScalarType`) with `abiSize` in `{1, 2, 4, 8}`.
/// Returns `false` if depth exceeds 8, leaf count exceeds 16, offset overflows `i32`,
/// any non-scalar/wide/vector/packed field is encountered, or any layout is ambiguous.
pub fn flattenCopyLeaves(
    self: *const LowerCtx,
    ty: Type,
    base_off: u64,
    depth: u8,
    out: *[16]ir.CopyLeaf,
    count: *usize,
    saw_extern_struct: *bool,
) bool {
    if (depth > 8) return false;
    const zcu = self.zcu;
    if (!ty.hasRuntimeBits(zcu)) return true;

    switch (ty.zigTypeTag(zcu)) {
        .@"struct" => {
            const layout = ty.containerLayout(zcu);
            if (layout != .auto and layout != .@"extern") return false;
            if (layout == .@"extern") saw_extern_struct.* = true;
            const fcount = ty.structFieldCount(zcu);
            if (fcount == 0) return true;
            for (0..fcount) |fi| {
                if (ty.structFieldIsComptime(fi, zcu)) continue;
                const fty = ty.fieldType(fi, zcu);
                if (!fty.hasRuntimeBits(zcu)) continue;
                const foff = std.math.add(u64, base_off, ty.structFieldOffset(fi, zcu)) catch return false;
                if (!self.flattenCopyLeaves(fty, foff, depth + 1, out, count, saw_extern_struct)) return false;
            }
            return true;
        },
        .array => {
            const total_len = ty.arrayLenIncludingSentinel(zcu);
            if (total_len == 0) return true;
            if (total_len > 16) return false;
            const elem_ty = ty.childType(zcu);
            const elem_sz = elem_ty.abiSize(zcu);
            if (elem_sz == 0) return true;
            // Never explode 8..16-byte flat byte arrays (`[8]u8`, `[16]u8`) into individual
            // 1-byte loads/stores on host targets: doing so exhausts GP registers, forces
            // callee-saved spills, and defeats `mem2reg` width matching against `.v128`/`.i64`
            // vector/word bitcasts. Fall through to `emitCopyBytes` instead.
            if (!self.is_spirv_kernel and elem_sz == 1 and total_len >= 8) return false;
            for (0..@intCast(total_len)) |idx| {
                const eoff = std.math.add(u64, base_off, idx * elem_sz) catch return false;
                if (!self.flattenCopyLeaves(elem_ty, eoff, depth + 1, out, count, saw_extern_struct)) return false;
            }
            return true;
        },
        else => {
            const sty = self.mapScalarType(ty) orelse return false;
            if (sty == .void or sty == .i128 or sty.isVector()) return false;
            const sz = ty.abiSize(zcu);
            if (sz != 1 and sz != 2 and sz != 4 and sz != 8) return false;
            if (base_off > std.math.maxInt(i32)) return false;
            if (count.* >= out.len) return false;
            out[count.*] = .{
                .off = @intCast(base_off),
                .size = @intCast(sz),
                .sty = sty,
            };
            count.* += 1;
            return true;
        },
    }
}

/// Attempts to copy `ty` from `src_ptr` to `dst_ptr` using flattened field-exact scalar
/// loads/stores via `ir.emitCopyLeaves` (up to 16 leaves, `<= 128` bytes).
/// Returns `true` if emitted, `false` if caller should fall back to `emitCopyBytes`/`memmove`.
pub fn tryEmitCopyTypedLeaves(
    self: *LowerCtx,
    dst_ptr: InstId,
    src_ptr: InstId,
    ty: Type,
    dst_flags: MemFlags,
    src_flags: MemFlags,
) LowerError!bool {
    const zcu = self.zcu;
    if (src_flags.is_volatile or dst_flags.is_volatile or src_flags.is_atomic or dst_flags.is_atomic) return false;
    const size = ty.abiSize(zcu);
    if (size == 0 or size > 128) return false;
    var leaves: [16]ir.CopyLeaf = undefined;
    var count: usize = 0;
    var saw_extern = false;
    if (!self.flattenCopyLeaves(ty, 0, 0, &leaves, &count, &saw_extern)) return false;
    if (count == 0) return true;
    const slice = leaves[0..count];
    if (ir.leavesHaveOverlap(slice)) return false;
    // Preserve bit-exact padding bytes for `.extern` structs on host targets (e.g. C `memcmp`
    // or hashing) by falling back unless the leaves cover every byte of the aggregate.
    if (saw_extern and !self.is_spirv_kernel and ir.leavesHavePadding(slice, size)) return false;
    try ir.emitCopyLeaves(self.func, self.gpa, self.cur_bb, dst_ptr, src_ptr, slice, dst_flags, src_flags, self.sret_ptr);
    return true;
}

/// Copies a typed aggregate from `src_ptr` to `dst_ptr`, preferring field-exact
/// scalar loads/stores for `.error_union`, nested `.auto`/`.extern` structs, and small
/// fixed scalar arrays (up to 16 leaves, `<= 128` bytes) so:
/// 1) M5 byte-slice SROA + mem2reg promotes temp aggregate slots to pure SSA regs, and
/// 2) x86_64 never suffers store-to-load forwarding stalls across mixed widths (e.g. i8 -> i64).
pub fn emitCopyTyped(
    self: *LowerCtx,
    dst_ptr: InstId,
    src_ptr: InstId,
    ty: Type,
    dst_flags: MemFlags,
    src_flags: MemFlags,
) LowerError!void {
    const zcu = self.zcu;
    switch (ty.zigTypeTag(zcu)) {
        .error_union => {
            const payload_ty = ty.errorUnionPayload(zcu);
            if (self.errIntTy()) |err_sty| {
                const err_off = codegen.errUnionErrorOffset(payload_ty, zcu);
                const pay_off = codegen.errUnionPayloadOffset(payload_ty, zcu);
                if (err_off <= std.math.maxInt(i32) and pay_off <= std.math.maxInt(i32)) {
                    if (!payload_ty.hasRuntimeBits(zcu)) {
                        const err_v = try self.func.appendInst(self.gpa, self.cur_bb, .load, err_sty, .{
                            .load = .{ .ptr = src_ptr, .off = @intCast(err_off), .flags = subFlags(src_flags, err_off) },
                        });
                        _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
                            .store = .{ .ptr = dst_ptr, .val = err_v, .off = @intCast(err_off), .flags = subFlags(dst_flags, err_off) },
                        });
                        return;
                    } else if (self.mapScalarType(payload_ty)) |pay_sty| {
                        const pay_v = try self.func.appendInst(self.gpa, self.cur_bb, .load, pay_sty, .{
                            .load = .{ .ptr = src_ptr, .off = @intCast(pay_off), .flags = subFlags(src_flags, pay_off) },
                        });
                        const err_v = try self.func.appendInst(self.gpa, self.cur_bb, .load, err_sty, .{
                            .load = .{ .ptr = src_ptr, .off = @intCast(err_off), .flags = subFlags(src_flags, err_off) },
                        });
                        _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
                            .store = .{ .ptr = dst_ptr, .val = pay_v, .off = @intCast(pay_off), .flags = subFlags(dst_flags, pay_off) },
                        });
                        _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
                            .store = .{ .ptr = dst_ptr, .val = err_v, .off = @intCast(err_off), .flags = subFlags(dst_flags, err_off) },
                        });
                        return;
                    }
                }
            }
        },
        .optional => {
            // Copy non-payload optionals (`?T` laid out as `{ payload: T, has_value: u8 }`)
            // using typed payload + tag loads/stores (matching `.error_union` above) so:
            // 1) `mem2reg` promotes temporary `?u5`/`?usize` slots into pure SSA registers, and
            // 2) returning `?usize` via `sret` avoids `vmovdqu` store-forwarding stalls over
            //    mixed `.i64`/`.i8` partial stores.
            if (!ty.optionalReprIsPayload(zcu) and !src_flags.is_volatile and !dst_flags.is_volatile and !src_flags.is_atomic and !dst_flags.is_atomic) {
                const child_ty = ty.optionalChild(zcu);
                const child_size = child_ty.abiSize(zcu);
                if (child_size <= std.math.maxInt(i32)) {
                    if (!child_ty.hasRuntimeBits(zcu)) {
                        const tag_v = try self.func.appendInst(self.gpa, self.cur_bb, .load, .i8, .{
                            .load = .{ .ptr = src_ptr, .off = 0, .flags = src_flags },
                        });
                        _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
                            .store = .{ .ptr = dst_ptr, .val = tag_v, .off = 0, .flags = dst_flags },
                        });
                        return;
                    } else if (self.mapScalarType(child_ty)) |pay_sty| {
                        const pay_v = try self.func.appendInst(self.gpa, self.cur_bb, .load, pay_sty, .{
                            .load = .{ .ptr = src_ptr, .off = 0, .flags = src_flags },
                        });
                        const tag_v = try self.func.appendInst(self.gpa, self.cur_bb, .load, .i8, .{
                            .load = .{ .ptr = src_ptr, .off = @intCast(child_size), .flags = subFlags(src_flags, child_size) },
                        });
                        _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
                            .store = .{ .ptr = dst_ptr, .val = pay_v, .off = 0, .flags = dst_flags },
                        });
                        _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
                            .store = .{ .ptr = dst_ptr, .val = tag_v, .off = @intCast(child_size), .flags = subFlags(dst_flags, child_size) },
                        });
                        return;
                    }
                }
            }
        },
        .@"struct", .array => {
            if (try self.tryEmitCopyTypedLeaves(dst_ptr, src_ptr, ty, dst_flags, src_flags)) {
                return;
            }
        },
        else => {},
    }
    try self.emitCopyBytes(dst_ptr, src_ptr, ty.abiSize(zcu), dst_flags, src_flags);
}

/// Copies `size` bytes from `src_ptr` to `dst_ptr`.
/// For `size <= 64`, emits unrolled 8/4/2/1-byte scalar loads/stores so M5 SROA + mem2reg
/// can completely eliminate non-escaping aggregate slots into pure SSA registers!
pub fn emitCopyBytes(
    self: *LowerCtx,
    dst_ptr: InstId,
    src_ptr: InstId,
    size: u64,
    dst_flags: MemFlags,
    src_flags: MemFlags,
) LowerError!void {
    if (size == 0) return;
    if (size <= 64) {
        var off: u64 = 0;
        const allow_vec = !src_flags.is_volatile and !dst_flags.is_volatile;
        while (off < size) {
            const rem = size - off;
            // Prefer full-width SIMD chunks for 16B/32B non-volatile copies so
            // `[16]u8`/`[32]u8` loads bitcast to `@Vector(16/32, u8)` match
            // store/load widths and are promoted to pure SSA regs by `mem2reg`.
            const chunk: u64, const sty: ScalarType = if (allow_vec and rem >= 32 and self.has_avx2)
                .{ 32, .v256 }
            else if (allow_vec and rem >= 16)
                .{ 16, .v128 }
            else if (rem >= 8)
                .{ 8, .i64 }
            else if (rem >= 4)
                .{ 4, .i32 }
            else if (rem >= 2)
                .{ 2, .i16 }
            else
                .{ 1, .i8 };
            const off_i32: i32 = @intCast(off);
            const v = try self.func.appendInst(self.gpa, self.cur_bb, .load, sty, .{
                .load = .{ .ptr = src_ptr, .off = off_i32, .flags = subFlags(src_flags, off) },
            });
            _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
                .store = .{ .ptr = dst_ptr, .val = v, .off = off_i32, .flags = subFlags(dst_flags, off) },
            });
            off += chunk;
        }
        return;
    }
    const len_c = try self.func.addIconst(self.gpa, self.cur_bb, self.ptrIntTy(), size);
    _ = try self.func.appendInst(self.gpa, self.cur_bb, .memcpy, .void, .{
        .mem_op = .{
            .dst = dst_ptr,
            .src_or_byte = src_ptr,
            .len = len_c,
            .flags = memFlagsForAlign(@min(dst_flags.alignment(), src_flags.alignment()), dst_flags.is_volatile or src_flags.is_volatile),
        },
    });
}

/// Fills `size` bytes at `dst_ptr` with constant `byte_val`.
pub fn emitFillConstBytes(self: *LowerCtx, dst_ptr: InstId, byte_val: u8, size: u64, dst_flags: MemFlags) LowerError!void {
    if (size == 0) return;
    if (size <= 64) {
        const b64: u64 = @as(u64, byte_val) * 0x0101_0101_0101_0101;
        var off: u64 = 0;
        while (off < size) {
            const rem = size - off;
            const chunk: u64, const sty: ScalarType, const imm: u64 = if (rem >= 8)
                .{ 8, .i64, b64 }
            else if (rem >= 4)
                .{ 4, .i32, b64 & 0xffff_ffff }
            else if (rem >= 2)
                .{ 2, .i16, b64 & 0xffff }
            else
                .{ 1, .i8, byte_val };
            const val_id = try self.func.addIconst(self.gpa, self.cur_bb, sty, imm);
            _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
                .store = .{ .ptr = dst_ptr, .val = val_id, .off = @intCast(off), .flags = subFlags(dst_flags, off) },
            });
            off += chunk;
        }
        return;
    }
    if (self.is_spirv_kernel) return self.fail("gpu_memset");
    const bv = try self.func.addIconst(self.gpa, self.cur_bb, .i8, byte_val);
    const len_c = try self.func.addIconst(self.gpa, self.cur_bb, self.ptrIntTy(), size);
    _ = try self.func.appendInst(self.gpa, self.cur_bb, .memset, .void, .{
        .mem_op = .{ .dst = dst_ptr, .src_or_byte = bv, .len = len_c, .flags = dst_flags },
    });
}

/// Loads `byte_count` (1..8) contiguous little-endian bytes starting at `ptr_id + base_off`
/// into an `.i64` with upper unused bytes zeroed, without over-reading past `base_off + byte_count`.
/// Decomposes greedily into power-of-2 chunks (8, 4, 2, 1) and adjusts alignment via `subFlags`.
pub fn emitLoadBytesToU64(self: *LowerCtx, ptr_id: InstId, base_off: i32, byte_count: u64, base_flags: MemFlags) LowerError!InstId {
    if (self.zcu.getTarget().cpu.arch.endian() != .little) return self.fail("load_pair_odd_be");
    if (byte_count == 0 or byte_count > 8) return self.fail("load_pair_odd_bytes");
    if (base_flags.is_volatile and byte_count != 1 and byte_count != 2 and byte_count != 4 and byte_count != 8) {
        return self.fail("load_pair_odd_volatile");
    }
    var off: u64 = 0;
    var acc: ?InstId = null;
    while (off < byte_count) {
        const rem = byte_count - off;
        const chunk: u64, const sty: ScalarType = if (rem >= 8)
            .{ 8, .i64 }
        else if (rem >= 4)
            .{ 4, .i32 }
        else if (rem >= 2)
            .{ 2, .i16 }
        else
            .{ 1, .i8 };
        const cur_off = std.math.add(i32, base_off, @intCast(off)) catch return self.fail("load_off_ovf");
        const raw = try self.func.appendInst(self.gpa, self.cur_bb, .load, sty, .{
            .load = .{ .ptr = ptr_id, .off = cur_off, .flags = subFlags(base_flags, off) },
        });
        const ext = if (sty == .i64)
            raw
        else
            try self.func.appendInst(self.gpa, self.cur_bb, .zext, .i64, .{ .un = .{ .a = raw } });
        const part = if (off == 0) ext else blk: {
            const sh_c = try self.func.addIconst(self.gpa, self.cur_bb, .i64, off * 8);
            break :blk try self.func.appendInst(self.gpa, self.cur_bb, .shl, .i64, .{ .bin = .{ .a = ext, .b = sh_c } });
        };
        acc = if (acc) |prev|
            try self.func.appendInst(self.gpa, self.cur_bb, .bit_or, .i64, .{ .bin = .{ .a = prev, .b = part } })
        else
            part;
        off += chunk;
    }
    return acc.?;
}

/// Stores the low `byte_count` (1..8) little-endian bytes of `.i64` `val` to `ptr_id + base_off`
/// without over-writing past `base_off + byte_count`. Decomposes greedily into power-of-2 chunks.
pub fn emitStoreU64Bytes(self: *LowerCtx, ptr_id: InstId, base_off: i32, val: InstId, byte_count: u64, base_flags: MemFlags) LowerError!void {
    if (self.zcu.getTarget().cpu.arch.endian() != .little) return self.fail("store_pair_odd_be");
    if (byte_count == 0 or byte_count > 8) return self.fail("store_pair_odd_bytes");
    if (base_flags.is_volatile and byte_count != 1 and byte_count != 2 and byte_count != 4 and byte_count != 8) {
        return self.fail("store_pair_odd_volatile");
    }
    var off: u64 = 0;
    while (off < byte_count) {
        const rem = byte_count - off;
        const chunk: u64, const sty: ScalarType = if (rem >= 8)
            .{ 8, .i64 }
        else if (rem >= 4)
            .{ 4, .i32 }
        else if (rem >= 2)
            .{ 2, .i16 }
        else
            .{ 1, .i8 };
        const shifted = if (off == 0) val else blk: {
            const sh_c = try self.func.addIconst(self.gpa, self.cur_bb, .i64, off * 8);
            break :blk try self.func.appendInst(self.gpa, self.cur_bb, .shr_u, .i64, .{ .bin = .{ .a = val, .b = sh_c } });
        };
        const part = if (sty == .i64)
            shifted
        else
            try self.func.appendInst(self.gpa, self.cur_bb, .trunc, sty, .{ .un = .{ .a = shifted } });
        const cur_off = std.math.add(i32, base_off, @intCast(off)) catch return self.fail("store_off_ovf");
        _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
            .store = .{ .ptr = ptr_id, .val = part, .off = cur_off, .flags = subFlags(base_flags, off) },
        });
        off += chunk;
    }
}

/// Attempts to fold a non-volatile, non-atomic scalar or pointer load at a constant byte
/// offset from an immutable `.rodata` global (`const`, non-`extern`, non-`threadlocal`, no
/// custom `linksection`, generic `addrspace` `.nav`, or `isConstPtr` `.uav`).
///
/// Why: `StaticStringMap` metadata (`kvs.len`, `kvs.keys.ptr`, `kvs.values.ptr`) lives in
/// immutable `.rodata` globals; folding these loads directly to `iconst`/`sym_addr` eliminates
/// redundant `.rodata` loads and spills (e.g. the sole spill in `std.zig.Tokenizer.next`).
pub fn tryFoldImmutableConstLoad(
    self: *LowerCtx,
    ptr_id: InstId,
    base_off: i32,
    ty: Type,
    flags: MemFlags,
) LowerError!?LoweredVal {
    if (flags.is_volatile or flags.is_atomic or base_off < 0) return null;
    if (self.is_spirv_kernel) return null;
    const zcu = self.zcu;
    const ip = self.ip;
    const sty = self.mapScalarType(ty) orelse return null;
    if (sty == .void or sty == .i128 or sty.isVector()) return null;

    var cur = ptr_id;
    var byte_off: u64 = @intCast(base_off);
    var root_val_ip: InternPool.Index = .none;
    var steps: usize = 0;
    while (steps < 8) : (steps += 1) {
        const inst = self.func.instConst(cur);
        switch (inst.op) {
            .ptr_add => {
                const off = constIntVal(self.func, inst.data.bin.b, 8) orelse return null;
                byte_off = std.math.add(u64, byte_off, off) catch return null;
                cur = inst.data.bin.a;
            },
            .sym_addr => {
                switch (inst.data.sym.kind) {
                    .nav => {
                        if (inst.data.sym.is_extern) return null;
                        const nav: InternPool.Nav.Index = @fromBackingInt(inst.data.sym.id);
                        const nav_obj = ip.getNav(nav);
                        const resolved = nav_obj.resolved orelse return null;
                        if (!resolved.@"const" or
                            resolved.is_extern_decl or
                            nav_obj.getExtern(ip) != null or
                            resolved.@"threadlocal" or
                            resolved.@"linksection" != .none or
                            resolved.@"addrspace" != .generic or
                            resolved.value == .none)
                        {
                            return null;
                        }
                        root_val_ip = resolved.value;
                    },
                    .uav => {
                        if (inst.data.sym.id >= self.func.uavs.items.len) return null;
                        const uav = self.func.uavs.items[inst.data.sym.id];
                        const orig_ty: Type = .fromInterned(@fromBackingInt(@intCast(uav.orig_ty)));
                        if (!orig_ty.isConstPtr(zcu)) return null;
                        root_val_ip = @fromBackingInt(@intCast(uav.val));
                    },
                    else => return null,
                }
                break;
            },
            else => return null,
        }
    }
    if (root_val_ip == .none) return null;

    // Walk down immutable aggregates/slices to locate the exact scalar or pointer leaf.
    var cur_val_ip = root_val_ip;
    var cur_off = byte_off;
    var depth: usize = 0;
    while (depth < 8) : (depth += 1) {
        const cur_val = Value.fromInterned(cur_val_ip);
        if (cur_val.isUndef(zcu)) return null;
        const cur_ty = cur_val.typeOf(zcu);
        if (!cur_ty.hasRuntimeBits(zcu)) return null;
        const cur_size = cur_ty.abiSize(zcu);
        if (cur_off >= cur_size) return null;

        // Slice metadata field extraction (`ptr` at 0, `len` at `ptrBytes`).
        if (self.isSliceRep(cur_ty)) {
            const key = ip.indexToKey(cur_val_ip);
            if (key != .slice) return null;
            if (cur_off == 0 and ty.zigTypeTag(zcu) == .pointer and !self.isSliceRep(ty)) {
                const ptr_val = try self.tryLowerConstPtrNoFail(key.slice.ptr, 0);
                return if (ptr_val) |p| .{ .scalar = p } else null;
            }
            if (cur_off == self.target.ptrBytes() and sty == self.ptrIntTy() and ty.zigTypeTag(zcu) == .int and
                ty.intInfo(zcu).bits == self.target.ptr_bits)
            {
                const len_val = Value.fromInterned(key.slice.len);
                if (len_val.isUndef(zcu)) return null;
                const len_u = len_val.toUnsignedInt(zcu);
                const id = try self.func.addIconst(self.gpa, self.cur_bb, sty, len_u);
                return .{ .scalar = id };
            }
            return null;
        }

        // Leaf match: exact offset 0 and compatible scalar/pointer type.
        if (cur_off == 0 and cur_size == ty.abiSize(zcu)) {
            if (cur_ty.toIntern() == ty.toIntern()) {
                switch (ty.zigTypeTag(zcu)) {
                    .bool => {
                        const id = try self.func.addIconst(self.gpa, self.cur_bb, .i1, if (cur_val.toBool()) 1 else 0);
                        return .{ .scalar = id };
                    },
                    .int, .@"enum", .error_set => {
                        const saved_why = if (self.why_out) |out| out.* else null;
                        const bits = self.intConstBits(cur_val, ty, sty) catch |err| switch (err) {
                            error.OutOfMemory => return error.OutOfMemory,
                            error.Unsupported => {
                                if (self.why_out) |out| out.* = saved_why;
                                return null;
                            },
                        };
                        const id = try self.func.addIconst(self.gpa, self.cur_bb, sty, bits);
                        return .{ .scalar = id };
                    },
                    .float => {
                        const fbits: u64 = switch (sty) {
                            .f32 => @as(u32, @bitCast(cur_val.toFloat(f32, zcu))),
                            .f64 => @bitCast(cur_val.toFloat(f64, zcu)),
                            else => return null,
                        };
                        const id = try self.func.addFconst(self.gpa, self.cur_bb, sty, fbits);
                        return .{ .scalar = id };
                    },
                    .pointer => {
                        if (self.isSliceRep(ty)) return null;
                        const ptr_val = try self.tryLowerConstPtrNoFail(cur_val_ip, 0);
                        return if (ptr_val) |p| .{ .scalar = p } else null;
                    },
                    .optional => {
                        if (self.isSupportedPtrLikeOptional(ty)) {
                            if (cur_val.isNull(zcu)) {
                                const zero = try self.func.addIconst(self.gpa, self.cur_bb, self.ptrIntTy(), 0);
                                const p = try self.func.appendInst(self.gpa, self.cur_bb, .int_to_ptr, .ptr, .{ .un = .{ .a = zero } });
                                return .{ .scalar = p };
                            }
                            const ok = ip.indexToKey(cur_val_ip);
                            if (ok == .opt) {
                                const ptr_val = try self.tryLowerConstPtrNoFail(ok.opt.val, 0);
                                return if (ptr_val) |p| .{ .scalar = p } else null;
                            }
                        }
                        return null;
                    },
                    else => return null,
                }
            }
            // Compatible pointer load (e.g. `[*]const T` loaded from `*const [N]T`).
            if (ty.zigTypeTag(zcu) == .pointer and cur_ty.zigTypeTag(zcu) == .pointer and
                !self.isSliceRep(ty) and !self.isSliceRep(cur_ty))
            {
                const ptr_val = try self.tryLowerConstPtrNoFail(cur_val_ip, 0);
                return if (ptr_val) |p| .{ .scalar = p } else null;
            }
        }

        // Descend into aggregate fields or array elements.
        const key = ip.indexToKey(cur_val_ip);
        if (key != .aggregate) return null;
        const agg = key.aggregate;
        switch (cur_ty.zigTypeTag(zcu)) {
            .@"struct" => {
                if (cur_ty.containerLayout(zcu) == .@"packed") return null;
                const fcount = cur_ty.structFieldCount(zcu);
                var found = false;
                for (0..fcount) |fi| {
                    if (cur_ty.structFieldIsComptime(fi, zcu)) continue;
                    const fty = cur_ty.fieldType(fi, zcu);
                    if (!fty.hasRuntimeBits(zcu)) continue;
                    const foff = cur_ty.structFieldOffset(fi, zcu);
                    const fsz = fty.abiSize(zcu);
                    if (cur_off >= foff and cur_off - foff < fsz) {
                        cur_val_ip = switch (agg.storage) {
                            .elems => |elems| elems[fi],
                            .repeated_elem => |e| e,
                            .bytes => return null,
                        };
                        cur_off -= foff;
                        found = true;
                        break;
                    }
                }
                if (!found) return null;
            },
            .array => {
                const elem_ty = cur_ty.childType(zcu);
                const elem_sz = elem_ty.abiSize(zcu);
                if (elem_sz == 0) return null;
                const total_len = cur_ty.arrayLenIncludingSentinel(zcu);
                if (agg.storage == .bytes) {
                    if (elem_ty.toIntern() != .u8_type) return null;
                    const sz = ty.abiSize(zcu);
                    if (ty.zigTypeTag(zcu) != .int or (sz != 1 and sz != 2 and sz != 4 and sz != 8) or
                        ty.intInfo(zcu).bits != sz * 8) return null;
                    const bytes = agg.storage.bytes.toSlice(@intCast(total_len), ip);
                    if (cur_off > bytes.len or bytes.len - cur_off < sz) return null;
                    const slice = bytes[@intCast(cur_off)..][0..@intCast(sz)];
                    const end = self.target.endian;
                    const val: u64 = switch (sz) {
                        1 => slice[0],
                        2 => std.mem.readInt(u16, slice[0..2], end),
                        4 => std.mem.readInt(u32, slice[0..4], end),
                        8 => std.mem.readInt(u64, slice[0..8], end),
                        else => return null,
                    };
                    const id = try self.func.addIconst(self.gpa, self.cur_bb, sty, val);
                    return .{ .scalar = id };
                }
                const idx = cur_off / elem_sz;
                if (idx >= total_len) return null;
                cur_val_ip = switch (agg.storage) {
                    .elems => |elems| elems[@intCast(idx)],
                    .repeated_elem => |e| e,
                    .bytes => unreachable,
                };
                cur_off -= idx * elem_sz;
            },
            else => return null,
        }
    }
    return null;
}

/// Best-effort constant pointer lowering that returns `null` without recording `fail_reason`.
pub fn tryLowerConstPtrNoFail(self: *LowerCtx, val_ip: InternPool.Index, extra_offset: u64) LowerError!?InstId {
    const zcu = self.zcu;
    const ip = self.ip;
    const val = Value.fromInterned(val_ip);
    if (val.isUndef(zcu)) return null;
    const key = ip.indexToKey(val_ip);
    if (key != .ptr) return null;
    const p = key.ptr;
    const total_off = std.math.add(u64, p.byte_offset, extra_offset) catch return null;
    switch (p.base_addr) {
        .int => {
            if (self.target.ptr_bits == 32 and total_off > std.math.maxInt(u32)) return null;
            const c = try self.func.addIconst(self.gpa, self.cur_bb, self.ptrIntTy(), total_off);
            return try self.func.appendInst(self.gpa, self.cur_bb, .int_to_ptr, .ptr, .{ .un = .{ .a = c } });
        },
        .nav => |nav| {
            const nav_obj = ip.getNav(nav);
            const resolved = nav_obj.resolved orelse return null;
            if (resolved.@"threadlocal") return null;
            const is_extern = nav_obj.getExtern(ip) != null;
            const nav_ty: Type = .fromInterned(resolved.type);
            if (!nav_ty.isRuntimeFnOrHasRuntimeBits(zcu) and !is_extern) return null;
            const base_id = try self.func.appendInst(self.gpa, self.cur_bb, .sym_addr, .ptr, .{
                .sym = .{ .kind = .nav, .id = @backingInt(nav), .is_extern = is_extern },
            });
            return try self.emitPtrAddConst(base_id, total_off);
        },
        .uav => |uav| {
            const uav_ty = Value.fromInterned(uav.val).typeOf(zcu);
            if (!uav_ty.isRuntimeFnOrHasRuntimeBits(zcu)) return null;
            const uav_idx = try self.func.addUav(self.gpa, @backingInt(uav.val), @backingInt(uav.orig_ty));
            const base_id = try self.func.appendInst(self.gpa, self.cur_bb, .sym_addr, .ptr, .{
                .sym = .{ .kind = .uav, .id = uav_idx },
            });
            return try self.emitPtrAddConst(base_id, total_off);
        },
        .opt_payload => |opt_ptr| return self.tryLowerConstPtrNoFail(opt_ptr, total_off),
        .eu_payload => |eu_ptr| {
            const eu_ty = Value.fromInterned(eu_ptr).typeOf(zcu).childType(zcu);
            const pay_off = codegen.errUnionPayloadOffset(eu_ty.errorUnionPayload(zcu), zcu);
            return self.tryLowerConstPtrNoFail(eu_ptr, std.math.add(u64, total_off, pay_off) catch return null);
        },
        .arr_elem => |arr_elem| {
            const base_ty = Value.fromInterned(arr_elem.base).typeOf(zcu).childType(zcu);
            const elem_size = base_ty.childType(zcu).abiSize(zcu);
            const elem_off = std.math.mul(u64, arr_elem.index, elem_size) catch return null;
            return self.tryLowerConstPtrNoFail(arr_elem.base, std.math.add(u64, total_off, elem_off) catch return null);
        },
        else => return null,
    }
}

/// Loads a value of type `ty` from `ptr_id + base_off`.
pub fn emitLoadVal(self: *LowerCtx, ptr_id: InstId, base_off: i32, ty: Type, flags: MemFlags) LowerError!LoweredVal {
    return emitLoadValOpts(self, ptr_id, base_off, ty, flags, false);
}

/// Loads a value of type `ty` from `ptr_id + base_off`.
///
/// When `prefer_wide_copy` is true (because the AIR `.load` feeds `.array_to_vector` or
/// `.bit_cast`), non-volatile `.array`/aggregate slot copies bypass per-element leaf
/// flattening and use `emitCopyBytes` (`.v256`/`.v128`/`.i64`/`.i32` chunks) so the store
/// width matches the subsequent vector/scalar load and `mem2reg` eliminates the temporary
/// stack slot completely.
pub fn emitLoadValOpts(
    self: *LowerCtx,
    ptr_id: InstId,
    base_off: i32,
    ty: Type,
    flags: MemFlags,
    prefer_wide_copy: bool,
) LowerError!LoweredVal {
    const zcu = self.zcu;
    if (!ty.hasRuntimeBits(zcu)) return .void;
    if (try self.tryFoldImmutableConstLoad(ptr_id, base_off, ty, flags)) |folded| {
        return folded;
    }
    if (self.isSliceRep(ty)) {
        const p = try self.func.appendInst(self.gpa, self.cur_bb, .load, .ptr, .{
            .load = .{ .ptr = ptr_id, .off = base_off, .flags = flags },
        });
        const l = try self.func.appendInst(self.gpa, self.cur_bb, .load, self.ptrIntTy(), .{
            .load = .{
                .ptr = ptr_id,
                .off = std.math.add(i32, base_off, @intCast(self.target.ptrBytes())) catch return self.fail("load_off_ovf"),
                .flags = self.sliceLenMemFlags(flags),
            },
        });
        return .{ .slice = .{ .ptr = p, .len = l } };
    }
    if (self.is128Int(ty) or self.isA64F128(ty)) {
        const lo = try self.func.appendInst(self.gpa, self.cur_bb, .load, .i64, .{
            .load = .{ .ptr = ptr_id, .off = base_off, .flags = flags },
        });
        const hi_off = std.math.add(i32, base_off, 8) catch return self.fail("load_off_ovf");
        const hi_flags = subFlags(flags, 8);
        const hi = if (self.pairIntBits(ty)) |bits| blk: {
            if (bits == 128) {
                break :blk try self.func.appendInst(self.gpa, self.cur_bb, .load, .i64, .{
                    .load = .{ .ptr = ptr_id, .off = hi_off, .flags = hi_flags },
                });
            }
            if (bits == 96) {
                // Load only the 4 defined bytes [8..12] so uninitialized padding [12..16] is never read.
                const hi32 = try self.func.appendInst(self.gpa, self.cur_bb, .load, .i32, .{
                    .load = .{ .ptr = ptr_id, .off = hi_off, .flags = hi_flags },
                });
                const ext_op: ir.Opcode = if (self.isSignedIntType(ty)) .sext else .zext;
                break :blk try self.func.appendInst(self.gpa, self.cur_bb, ext_op, .i64, .{ .un = .{ .a = hi32 } });
            }
            if (bits == 80) {
                // Load only the 2 defined bytes [8..10] so uninitialized padding [10..16] is never read.
                const hi16 = try self.func.appendInst(self.gpa, self.cur_bb, .load, .i16, .{
                    .load = .{ .ptr = ptr_id, .off = hi_off, .flags = hi_flags },
                });
                const ext_op: ir.Opcode = if (self.isSignedIntType(ty)) .sext else .zext;
                break :blk try self.func.appendInst(self.gpa, self.cur_bb, ext_op, .i64, .{ .un = .{ .a = hi16 } });
            }
            const hi_bytes: u64 = (@as(u64, bits - 64) + 7) / 8;
            const raw_hi = try self.emitLoadBytesToU64(ptr_id, hi_off, hi_bytes, hi_flags);
            break :blk try self.canonPairHi(raw_hi, bits, self.isSignedIntType(ty));
        } else try self.func.appendInst(self.gpa, self.cur_bb, .load, .i64, .{
            .load = .{ .ptr = ptr_id, .off = hi_off, .flags = hi_flags },
        });
        return .{ .pair128 = .{ .lo = lo, .hi = hi } };
    }
    if (self.isA64F80(ty)) {
        const lo = try self.func.appendInst(self.gpa, self.cur_bb, .load, .i64, .{
            .load = .{ .ptr = ptr_id, .off = base_off, .flags = flags },
        });
        const hi16 = try self.func.appendInst(self.gpa, self.cur_bb, .load, .i16, .{
            .load = .{
                .ptr = ptr_id,
                .off = std.math.add(i32, base_off, 8) catch return self.fail("load_off_ovf"),
                .flags = subFlags(flags, 8),
            },
        });
        const hi = try self.func.appendInst(self.gpa, self.cur_bb, .zext, .i64, .{ .un = .{ .a = hi16 } });
        return .{ .pair128 = .{ .lo = lo, .hi = hi } };
    }
    if (self.shiftCountVecInfo(ty) != null) {
        const ld = try self.func.appendInst(self.gpa, self.cur_bb, .load, .v128, .{
            .load = .{ .ptr = ptr_id, .off = base_off, .flags = flags },
        });
        return .{ .scalar = ld };
    }
    if (self.isScalarF16(ty)) {
        const ld = try self.func.appendInst(self.gpa, self.cur_bb, .load, .i16, .{
            .load = .{ .ptr = ptr_id, .off = base_off, .flags = flags },
        });
        return .{ .scalar = ld };
    }
    if (self.mapScalarType(ty)) |sty| {
        const ld = try self.func.appendInst(self.gpa, self.cur_bb, .load, sty, .{
            .load = .{ .ptr = ptr_id, .off = base_off, .flags = flags },
        });
        return .{ .scalar = ld };
    }
    if (self.isSupportedMemType(ty) or self.wideIntVecInfo(ty) != null or self.packedIntVecInfo(ty) != null) {
        const slot_ptr = try self.allocSlotForType(ty);
        const src_ptr = if (base_off == 0)
            ptr_id
        else if (base_off > 0)
            try self.emitPtrAddConst(ptr_id, @intCast(base_off))
        else
            return self.fail("load_neg_off");
        const align_b = ty.abiAlignment(zcu).toByteUnits() orelse 1;
        if (prefer_wide_copy and !flags.is_volatile and !flags.is_atomic and !self.is_spirv_kernel) {
            try self.emitCopyBytes(slot_ptr, src_ptr, ty.abiSize(zcu), memFlagsForAlign(align_b, false), flags);
        } else {
            try self.emitCopyTyped(slot_ptr, src_ptr, ty, memFlagsForAlign(align_b, false), flags);
        }
        return .{ .mem = .{ .ptr = slot_ptr, .ty = ty } };
    }
    return self.fail("load_ty");
}

/// Stores a `LoweredVal` of type `ty` into `ptr_id + base_off`.
pub fn emitStoreVal(self: *LowerCtx, ptr_id: InstId, base_off: i32, ty: Type, val: LoweredVal, flags: MemFlags, is_safe: bool) LowerError!void {
    const zcu = self.zcu;
    if (!ty.hasRuntimeBits(zcu)) return;
    switch (val) {
        .void => {},
        .scalar => |raw_val| {
            // In unsafe/ReleaseFast (`!is_safe`), storing `undef` through a non-volatile,
            // non-atomic pointer has no observable effect and can be elided. Volatile/atomic
            // stores and `.store_safe` (`0xaa` poison) are NEVER skipped.
            if (!is_safe and !flags.is_volatile and !flags.is_atomic and self.func.instConst(raw_val).op == .undef) return;
            const val_id = try self.resolveSafeVal(is_safe, raw_val);
            _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
                .store = .{ .ptr = ptr_id, .val = val_id, .off = base_off, .flags = flags },
            });
        },
        .slice => |sl| {
            if (!is_safe and !flags.is_volatile and !flags.is_atomic and
                self.func.instConst(sl.ptr).op == .undef and self.func.instConst(sl.len).op == .undef) return;
            const p_val = try self.resolveSafeVal(is_safe, sl.ptr);
            const l_val = try self.resolveSafeVal(is_safe, sl.len);
            _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
                .store = .{ .ptr = ptr_id, .val = p_val, .off = base_off, .flags = flags },
            });
            _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
                .store = .{
                    .ptr = ptr_id,
                    .val = l_val,
                    .off = std.math.add(i32, base_off, @intCast(self.target.ptrBytes())) catch return self.fail("store_off_ovf"),
                    .flags = self.sliceLenMemFlags(flags),
                },
            });
        },
        .pair128 => |p128| {
            if (!is_safe and !flags.is_volatile and !flags.is_atomic and
                self.func.instConst(p128.lo).op == .undef and self.func.instConst(p128.hi).op == .undef) return;
            const lo = try self.resolveSafeVal(is_safe, p128.lo);
            const hi = try self.resolveSafeVal(is_safe, p128.hi);
            _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
                .store = .{ .ptr = ptr_id, .val = lo, .off = base_off, .flags = flags },
            });
            const hi_off = std.math.add(i32, base_off, 8) catch return self.fail("store_off_ovf");
            const hi_flags = subFlags(flags, 8);
            if (self.isA64F80(ty)) {
                const hi16 = try self.func.appendInst(self.gpa, self.cur_bb, .trunc, .i16, .{ .un = .{ .a = hi } });
                _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
                    .store = .{ .ptr = ptr_id, .val = hi16, .off = hi_off, .flags = hi_flags },
                });
            } else if (self.pairIntBits(ty)) |bits| {
                const abi_size = ty.abiSize(zcu);
                const hi_canon = if (bits == 128)
                    hi
                else
                    try self.canonPairHi(hi, bits, self.isSignedIntType(ty));
                if (abi_size >= 16) {
                    // All standard 65..128-bit integers (including `i96`, `u96`, `i80`, `u80`)
                    // have `@sizeOf(T) == 16` (`abiSize == 16`). Upstream `x86_64/CodeGen` and
                    // AArch64 `Select.zig` read the full 8-byte high word at `base_off + 8`
                    // (e.g. `movq 8(%rsp), %rdx` + `sbbq` / `seto` in `i96` `sub_safe`),
                    // relying on bytes `[8..16]` being canonically sign- or zero-extended.
                    // Storing only `bits - 64` bits leaves upper padding bytes as uninitialized
                    // stack garbage across `sret`/pointer boundaries and triggers spurious
                    // overflow panics.
                    _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
                        .store = .{ .ptr = ptr_id, .val = hi_canon, .off = hi_off, .flags = hi_flags },
                    });
                } else {
                    if (abi_size <= 8) return self.fail("store_pair_abi_size");
                    const hi_bytes: u64 = abi_size - 8;
                    if (hi_bytes == 4) {
                        const hi32 = try self.func.appendInst(self.gpa, self.cur_bb, .trunc, .i32, .{ .un = .{ .a = hi_canon } });
                        _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
                            .store = .{ .ptr = ptr_id, .val = hi32, .off = hi_off, .flags = hi_flags },
                        });
                    } else if (hi_bytes == 2) {
                        const hi16 = try self.func.appendInst(self.gpa, self.cur_bb, .trunc, .i16, .{ .un = .{ .a = hi_canon } });
                        _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
                            .store = .{ .ptr = ptr_id, .val = hi16, .off = hi_off, .flags = hi_flags },
                        });
                    } else {
                        try self.emitStoreU64Bytes(ptr_id, hi_off, hi_canon, hi_bytes, hi_flags);
                    }
                }
            } else {
                _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
                    .store = .{ .ptr = ptr_id, .val = hi, .off = hi_off, .flags = hi_flags },
                });
            }
        },
        .mem => |m| {
            const dst_ptr = if (base_off == 0)
                ptr_id
            else if (base_off > 0)
                try self.emitPtrAddConst(ptr_id, @intCast(base_off))
            else
                return self.fail("store_neg_off");
            const src_align = ty.abiAlignment(zcu).toByteUnits() orelse 1;
            try self.emitCopyTyped(dst_ptr, m.ptr, ty, flags, memFlagsForAlign(src_align, false));
        },
        .vec_mask => return self.fail("store_vec_mask"),
        .vec_bits => return self.fail("store_vec_bits"),
        .push_const_ptr => return self.fail("store_push_const_ptr"),
        .shared_ptr => return self.fail("store_shared_ptr"),
        .none => return self.fail("store_none"),
    }
}


/// Returns `b` iff every one of the low `byte_len` (1..8) little-endian bytes of `bits`
/// equals `b` (e.g. `0` for all-zero scalars, `0xaa` for `u8`/`u32` `0xaaaa_aaaa`).
fn uniformBytesOfU64(bits: u64, byte_len: u64) ?u8 {
    if (byte_len == 0 or byte_len > 8) return null;
    const b: u8 = @truncate(bits);
    var i: u64 = 1;
    while (i < byte_len) : (i += 1) {
        if (@as(u8, @truncate(bits >> @intCast(i * 8))) != b) return null;
    }
    return b;
}

/// Recursively detects whether compile-time constant `val_ip` has a uniform repeated byte
/// pattern across all of its runtime bytes (e.g. all-zero `0`/`+0.0`/`null`/zero-struct/
/// zero-array or uniform byte `0xaa`), enabling single-call `memset` lowering for `@splat`
/// and large constant array initializers without `.rodata` UAV bloat.
///
/// Respects instruction-level `is_safe` (e.g. `.store_safe` / `@setRuntimeSafety(true)`):
/// when `is_safe` is true, optionals with undefined payload/len bytes (`?[]T = null`,
/// non-payload `?T = null`) return `null` so safe-mode `0xaa` fill is preserved.
pub fn uniformSplatByte(self: *const LowerCtx, val_ip: InternPool.Index, depth: u8, is_safe: bool) ?u8 {
    if (depth > 16) return null;
    const zcu = self.zcu;
    const ip = self.ip;
    const val = Value.fromInterned(val_ip);
    const ty = val.typeOf(zcu);
    if (!ty.hasRuntimeBits(zcu)) return null;
    if (val.isUndef(zcu)) return null;

    return switch (ty.zigTypeTag(zcu)) {
        .bool => if (val.toBool()) @as(u8, 1) else @as(u8, 0),
        .int, .@"enum", .error_set => blk_i: {
            const sz = ty.abiSize(zcu);
            if (sz >= 1 and sz <= 8) {
                const sty = self.mapScalarType(ty) orelse break :blk_i null;
                const bits = self.intConstBits(val, ty, sty) catch break :blk_i null;
                break :blk_i uniformBytesOfU64(bits, sz);
            }
            if (sz == 16 and self.is128Int(ty)) {
                const raw_val = switch (ip.indexToKey(val.toIntern())) {
                    .enum_tag => val.backingInt(zcu),
                    .bitpack => |bp| Value.fromInterned(bp.backing_int_val),
                    else => val,
                };
                if (raw_val.isUndef(zcu)) break :blk_i null;
                var space: Value.BigIntSpace = undefined;
                const bi_val = raw_val.toBigInt(&space, zcu);
                var bytes: [16]u8 = @splat(0);
                bi_val.writeTwosComplement(&bytes, .little);
                const b0 = bytes[0];
                for (bytes[1..]) |b| if (b != b0) break :blk_i null;
                break :blk_i b0;
            }
            break :blk_i null;
        },
        .float => switch (ty.floatBits(zcu.getTarget())) {
            32 => uniformBytesOfU64(@as(u32, @bitCast(val.toFloat(f32, zcu))), 4),
            64 => uniformBytesOfU64(@bitCast(val.toFloat(f64, zcu)), 8),
            else => null,
        },
        .pointer => blk_p: {
            if (ty.ptrSize(zcu) == .slice) break :blk_p null;
            const p = switch (ip.indexToKey(val_ip)) {
                .ptr => |ptr| ptr,
                else => break :blk_p null,
            };
            if (p.base_addr != .int) break :blk_p null;
            break :blk_p uniformBytesOfU64(p.byte_offset, ty.abiSize(zcu));
        },
        .optional => blk_o: {
            if (val.isNull(zcu)) {
                const child_ty = ty.optionalChild(zcu);
                if (ty.isPtrLikeOptional(zcu) or child_ty.zigTypeTag(zcu) == .error_set or !child_ty.hasRuntimeBits(zcu)) {
                    break :blk_o @as(u8, 0);
                }
                // Optional slices (`?[]T = null`, where `.len` is undefined) and non-payload
                // optionals (`{ payload, flag: u8 }`) only allow all-zero fill when `!is_safe`.
                break :blk_o if (!is_safe) @as(u8, 0) else null;
            }
            if (ty.optionalReprIsPayload(zcu)) {
                const opt = switch (ip.indexToKey(val_ip)) {
                    .opt => |o| o,
                    else => break :blk_o null,
                };
                break :blk_o self.uniformSplatByte(opt.val, depth + 1, is_safe);
            }
            break :blk_o null;
        },
        .@"struct" => blk_s: {
            if (ty.containerLayout(zcu) == .@"packed") {
                const sz = ty.abiSize(zcu);
                if (sz >= 1 and sz <= 8) {
                    const sty = self.mapScalarType(ty) orelse break :blk_s null;
                    const bits = self.intConstBits(val, ty, sty) catch break :blk_s null;
                    break :blk_s uniformBytesOfU64(bits, sz);
                }
                break :blk_s null;
            }
            const agg = switch (ip.indexToKey(val_ip)) {
                .aggregate => |a| a,
                else => break :blk_s null,
            };
            var common: ?u8 = null;
            const field_count = ty.structFieldCount(zcu);
            for (0..field_count) |fi| {
                if (ty.structFieldIsComptime(fi, zcu)) continue;
                const ft = ty.fieldType(fi, zcu);
                if (!ft.hasRuntimeBits(zcu)) continue;
                const elem_ip: InternPool.Index = switch (agg.storage) {
                    .elems => |elems| elems[fi],
                    .repeated_elem => |elem| elem,
                    .bytes => break :blk_s null,
                };
                const fb = self.uniformSplatByte(elem_ip, depth + 1, is_safe) orelse break :blk_s null;
                if (common) |prev| {
                    if (prev != fb) break :blk_s null;
                } else {
                    common = fb;
                }
            }
            break :blk_s common;
        },
        .array => blk_a: {
            const agg = switch (ip.indexToKey(val_ip)) {
                .aggregate => |a| a,
                else => break :blk_a null,
            };
            const total_len = ty.arrayLenIncludingSentinel(zcu);
            if (total_len == 0) break :blk_a null;
            switch (agg.storage) {
                .bytes => |bytes| {
                    const slice = bytes.toSlice(total_len, ip);
                    if (slice.len == 0) break :blk_a null;
                    const b0 = slice[0];
                    for (slice[1..]) |b| if (b != b0) break :blk_a null;
                    break :blk_a b0;
                },
                .repeated_elem => |elem| {
                    const b0 = self.uniformSplatByte(elem, depth + 1, is_safe) orelse break :blk_a null;
                    if (ty.sentinel(zcu)) |sent_val| {
                        const bs = self.uniformSplatByte(sent_val.toIntern(), depth + 1, is_safe) orelse break :blk_a null;
                        if (bs != b0) break :blk_a null;
                    }
                    break :blk_a b0;
                },
                .elems => |elems| {
                    var common: ?u8 = null;
                    for (0..@intCast(total_len)) |idx| {
                        const eb = self.uniformSplatByte(elems[idx], depth + 1, is_safe) orelse break :blk_a null;
                        if (common) |prev| {
                            if (prev != eb) break :blk_a null;
                        } else {
                            common = eb;
                        }
                    }
                    break :blk_a common;
                },
            }
        },
        .@"union" => blk_u: {
            if (ty.containerLayout(zcu) == .@"packed") {
                const sz = ty.abiSize(zcu);
                if (sz >= 1 and sz <= 8) {
                    const sty = self.mapScalarType(ty) orelse break :blk_u null;
                    const bits = self.intConstBits(val, ty, sty) catch break :blk_u null;
                    break :blk_u uniformBytesOfU64(bits, sz);
                }
                break :blk_u null;
            }
            const un = switch (ip.indexToKey(val_ip)) {
                .un => |u| u,
                else => break :blk_u null,
            };
            const layout = ty.unionGetLayout(zcu);
            var common: ?u8 = null;
            if (layout.tag_size > 0) {
                if (un.tag == .none) break :blk_u null;
                common = self.uniformSplatByte(un.tag, depth + 1, is_safe) orelse break :blk_u null;
            }
            if (layout.payload_size > 0) {
                const pv = Value.fromInterned(un.val);
                const pty = pv.typeOf(zcu);
                if (pty.hasRuntimeBits(zcu)) {
                    const pb = self.uniformSplatByte(un.val, depth + 1, is_safe) orelse break :blk_u null;
                    if (common) |prev| {
                        if (prev != pb) break :blk_u null;
                    } else {
                        common = pb;
                    }
                    // Inactive trailing union payload bytes are undefined; only overwrite
                    // them with `common` when runtime safety poison is not required.
                    if (pty.abiSize(zcu) < layout.payload_size and is_safe) break :blk_u null;
                } else if (is_safe) {
                    break :blk_u null;
                }
            }
            break :blk_u common;
        },
        .vector => blk_v: {
            const elem_ty = ty.childType(zcu);
            const total_len: u64 = ty.vectorLen(zcu);
            const elem_size = elem_ty.abiSize(zcu);
            if (total_len == 0 or elem_size == 0 or elem_ty.bitSize(zcu) != elem_size * 8 or total_len * elem_size != ty.abiSize(zcu)) {
                break :blk_v null;
            }
            const agg = switch (ip.indexToKey(val_ip)) {
                .aggregate => |a| a,
                else => break :blk_v null,
            };
            switch (agg.storage) {
                .bytes => |bytes| {
                    const slice = bytes.toSlice(total_len, ip);
                    if (slice.len == 0) break :blk_v null;
                    const b0 = slice[0];
                    for (slice[1..]) |b| if (b != b0) break :blk_v null;
                    break :blk_v b0;
                },
                .repeated_elem => |elem| {
                    break :blk_v self.uniformSplatByte(elem, depth + 1, is_safe);
                },
                .elems => |elems| {
                    var common: ?u8 = null;
                    for (0..@intCast(total_len)) |idx| {
                        const eb = self.uniformSplatByte(elems[idx], depth + 1, is_safe) orelse break :blk_v null;
                        if (common) |prev| {
                            if (prev != eb) break :blk_v null;
                        } else {
                            common = eb;
                        }
                    }
                    break :blk_v common;
                },
            }
        },
        else => null,
    };
}

/// Stores an interned compile-time constant directly into `dst_ptr + base_off`.
pub fn storeInternedConstInto(
    self: *LowerCtx,
    dst_ptr: InstId,
    base_off: u64,
    val_ip: InternPool.Index,
    dst_flags: MemFlags,
    is_safe: bool,
) LowerError!void {
    const zcu = self.zcu;
    const ip = self.ip;
    const val = Value.fromInterned(val_ip);
    const ty = val.typeOf(zcu);
    if (!ty.hasRuntimeBits(zcu)) return;

    if (val.isUndef(zcu)) {
        if (is_safe) {
            const dst = try self.emitPtrAddConst(dst_ptr, base_off);
            try self.emitFillConstBytes(dst, 0xaa, ty.abiSize(zcu), subFlags(dst_flags, base_off));
        } else if (dst_flags.is_volatile) {
            const dst = try self.emitPtrAddConst(dst_ptr, base_off);
            try self.emitFillConstBytes(dst, 0x00, ty.abiSize(zcu), subFlags(dst_flags, base_off));
        }
        return;
    }

    // Scalar / slice / 128-bit / AArch64 bit-transparent float fast path:
    if (self.isSliceRep(ty) or self.is128Int(ty) or self.isScalarF16(ty) or self.isA64F80(ty) or self.isA64F128(ty) or self.mapScalarType(ty) != null) {
        const lv = try self.lowerInternedConst(val_ip);
        if (base_off > std.math.maxInt(i32)) return self.fail("const_store_off");
        try self.emitStoreVal(dst_ptr, @intCast(base_off), ty, lv, subFlags(dst_flags, base_off), is_safe);
        return;
    }

    // Uniform-byte aggregate fast path (structs, tuples, arrays, unions, vectors > 64B):
    // Lower large all-zero / uniform-byte aggregates (e.g. PG `GinState` 9.6 KB, `RelMapFile`
    // 524 B, `[32]FmgrInfo` 1.5 KB) directly to `.memset` (`rep stosq` in leaf functions,
    // `call memset` in non-leaf functions) instead of emitting hundreds/thousands of scalar
    // `mov [rsp+...], 0` stores. Keeping the threshold strictly `> 64B` preserves field-level
    // stores on small local aggregates so `mem2reg`/SROA can promote their fields to registers.
    const total_size = ty.abiSize(zcu);
    if (total_size > 64 and !dst_flags.is_volatile and !self.is_spirv_kernel) {
        if (self.uniformSplatByte(val_ip, 0, is_safe)) |b| {
            const dst = try self.emitPtrAddConst(dst_ptr, base_off);
            try self.emitFillConstBytes(dst, b, total_size, subFlags(dst_flags, base_off));
            return;
        }
    }

    switch (ip.indexToKey(val_ip)) {
        .opt => |opt| {
            const payload_ty = ty.optionalChild(zcu);
            const payload_size = payload_ty.abiSize(zcu);
            const is_non_null: u8 = if (opt.val != .none) 1 else 0;
            if (opt.val != .none and payload_ty.hasRuntimeBits(zcu)) {
                try self.storeInternedConstInto(dst_ptr, base_off, opt.val, dst_flags, is_safe);
            } else if (is_safe and payload_ty.hasRuntimeBits(zcu)) {
                const p = try self.emitPtrAddConst(dst_ptr, base_off);
                try self.emitFillConstBytes(p, 0xaa, payload_size, subFlags(dst_flags, base_off));
            }
            const flag_off = base_off + payload_size;
            if (flag_off > std.math.maxInt(i32)) return self.fail("opt_flag_off");
            const flag_c = try self.func.addIconst(self.gpa, self.cur_bb, .i8, is_non_null);
            _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
                .store = .{ .ptr = dst_ptr, .val = flag_c, .off = @intCast(flag_off), .flags = subFlags(dst_flags, flag_off) },
            });
        },
        .error_union => |eu| {
            const payload_ty = ty.errorUnionPayload(zcu);
            const err_sty = self.errIntTy() orelse return self.fail("err_sty");
            const err_off = base_off + codegen.errUnionErrorOffset(payload_ty, zcu);
            const pay_off = base_off + codegen.errUnionPayloadOffset(payload_ty, zcu);
            const err_code: u64 = switch (eu.val) {
                .err_name => |name| try self.pt.getErrorValue(name),
                .payload => 0,
            };
            if (err_off > std.math.maxInt(i32)) return self.fail("eu_err_off");
            const ec = try self.func.addIconst(self.gpa, self.cur_bb, err_sty, err_code);
            _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
                .store = .{ .ptr = dst_ptr, .val = ec, .off = @intCast(err_off), .flags = subFlags(dst_flags, err_off) },
            });
            switch (eu.val) {
                .payload => |pay_ip| {
                    try self.storeInternedConstInto(dst_ptr, pay_off, pay_ip, dst_flags, is_safe);
                },
                .err_name => {
                    if (is_safe and payload_ty.hasRuntimeBits(zcu)) {
                        const p = try self.emitPtrAddConst(dst_ptr, pay_off);
                        try self.emitFillConstBytes(p, 0xaa, payload_ty.abiSize(zcu), subFlags(dst_flags, pay_off));
                    }
                },
            }
        },
        .un => |un| {
            const layout = ty.unionGetLayout(zcu);
            if (layout.tag_size > 0) {
                if (un.tag == .none) return self.fail("un_const_notag");
                try self.storeInternedConstInto(dst_ptr, base_off + layout.tagOffset(), un.tag, dst_flags, is_safe);
            }
            if (layout.payload_size > 0) {
                try self.storeInternedConstInto(dst_ptr, base_off + layout.payloadOffset(), un.val, dst_flags, is_safe);
            }
        },
        .aggregate => |agg| switch (ip.indexToKey(ty.toIntern())) {
            .struct_type, .tuple_type => {
                if (ty.containerLayout(zcu) == .@"packed") return self.fail("agg_const_packed");
                const field_count = ty.structFieldCount(zcu);
                for (0..field_count) |fi| {
                    // Comptime fields occupy zero runtime bytes and report `structFieldOffset == 0`
                    // even when their field type has `hasRuntimeBits(zcu) == true` (e.g. `u64` or
                    // `*const [N:0]u8`); storing them would clobber offset 0 or overflow small slots.
                    if (ty.structFieldIsComptime(fi, zcu)) continue;
                    const field_ty = ty.fieldType(fi, zcu);
                    if (!field_ty.hasRuntimeBits(zcu)) continue;
                    const foff = ty.structFieldOffset(fi, zcu);
                    const elem_ip: InternPool.Index = switch (agg.storage) {
                        .elems => |elems| elems[fi],
                        .repeated_elem => |elem| elem,
                        .bytes => return self.fail("agg_struct_bytes"),
                    };
                    try self.storeInternedConstInto(dst_ptr, base_off + foff, elem_ip, dst_flags, is_safe);
                }
            },
            .array_type => |arr| {
                const total_len = arr.lenIncludingSentinel();
                const elem_ty: Type = .fromInterned(arr.child);
                const elem_size = elem_ty.abiSize(zcu);
                if (total_len > 64) {
                    // Uniform-byte constant arrays (e.g. `[8192]u8 = @splat(0)` or zero-inited
                    // struct arrays like `[291]itemIdCompactData`) lower directly to `.memset`
                    // without materializing an 8 KiB `.rodata` UAV!
                    if (self.uniformSplatByte(val_ip, 0, is_safe)) |b| {
                        const dst = try self.emitPtrAddConst(dst_ptr, base_off);
                        try self.emitFillConstBytes(dst, b, ty.abiSize(zcu), subFlags(dst_flags, base_off));
                        return;
                    }
                    // Large constant array: materialize as a UAV and memcpy from it!
                    const orig_ptr_ty = try self.pt.singleConstPtrType(ty);
                    const uav_idx = try self.func.addUav(self.gpa, @backingInt(val_ip), @backingInt(orig_ptr_ty.toIntern()));
                    const uav_ptr = try self.func.appendInst(self.gpa, self.cur_bb, .sym_addr, .ptr, .{
                        .sym = .{ .kind = .uav, .id = uav_idx },
                    });
                    const dst = try self.emitPtrAddConst(dst_ptr, base_off);
                    const al = ty.abiAlignment(zcu).toByteUnits() orelse 1;
                    try self.emitCopyBytes(dst, uav_ptr, ty.abiSize(zcu), subFlags(dst_flags, base_off), memFlagsForAlign(al, false));
                    return;
                }
                switch (agg.storage) {
                    .bytes => |bytes| {
                        const slice = bytes.toSlice(total_len, ip);
                        for (slice, 0..) |b, idx| {
                            const b_off = base_off + idx;
                            if (b_off > std.math.maxInt(i32)) return self.fail("arr_byte_off");
                            const bc = try self.func.addIconst(self.gpa, self.cur_bb, .i8, b);
                            _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
                                .store = .{ .ptr = dst_ptr, .val = bc, .off = @intCast(b_off), .flags = subFlags(dst_flags, b_off) },
                            });
                        }
                    },
                    .elems => |elems| {
                        for (0..@intCast(total_len)) |idx| {
                            try self.storeInternedConstInto(dst_ptr, base_off + idx * elem_size, elems[idx], dst_flags, is_safe);
                        }
                    },
                    .repeated_elem => |elem| {
                        const repeated_bytes = arr.len * elem_size;
                        // Fast-path all-zero repeated array initializers (e.g. `@splat(0)`):
                        // emit wide 64-bit stores / `memset` instead of N scalar element stores.
                        const elem_val = Value.fromInterned(elem);
                        const is_zero_elem = !elem_val.isUndef(zcu) and blk: {
                            switch (elem_ty.zigTypeTag(zcu)) {
                                .int => {
                                    if (elem_ty.intInfo(zcu).bits <= 64 and self.mapScalarType(elem_ty) != null) {
                                        break :blk (self.intConstBits(elem_val, elem_ty, self.mapScalarType(elem_ty).?) catch 1) == 0;
                                    }
                                    break :blk false;
                                },
                                .float => switch (elem_ty.floatBits(zcu.getTarget())) {
                                    32 => break :blk @as(u32, @bitCast(elem_val.toFloat(f32, zcu))) == 0,
                                    64 => break :blk @as(u64, @bitCast(elem_val.toFloat(f64, zcu))) == 0,
                                    else => break :blk false,
                                },
                                .bool => break :blk !elem_val.toBool(),
                                else => break :blk false,
                            }
                        };
                        if (is_zero_elem and repeated_bytes >= 16) {
                            const dst = try self.emitPtrAddConst(dst_ptr, base_off);
                            try self.emitFillConstBytes(dst, 0, repeated_bytes, subFlags(dst_flags, base_off));
                            if (arr.sentinel != .none) {
                                try self.storeInternedConstInto(dst_ptr, base_off + repeated_bytes, arr.sentinel, dst_flags, is_safe);
                            }
                        } else {
                            for (0..@intCast(total_len)) |idx| {
                                const e_ip = if (idx < arr.len) elem else arr.sentinel;
                                try self.storeInternedConstInto(dst_ptr, base_off + idx * elem_size, e_ip, dst_flags, is_safe);
                            }
                        }
                    },
                }
            },
            .vector_type => |vec| {
                const total_len: u64 = vec.len;
                const elem_ty: Type = .fromInterned(vec.child);
                if (self.packedIntVecInfo(ty)) |pv| {
                    var packed_bits: u64 = 0;
                    const lane_mask: u64 = (@as(u64, 1) << @intCast(pv.elem_bits)) - 1;
                    for (0..pv.len) |idx| {
                        const elem_ip: InternPool.Index = switch (agg.storage) {
                            .elems => |elems| elems[idx],
                            .repeated_elem => |elem| elem,
                            .bytes => |bytes| {
                                const b = bytes.at(idx, ip);
                                packed_bits |= (@as(u64, b) & lane_mask) << @intCast(idx * pv.elem_bits);
                                continue;
                            },
                        };
                        const ev = Value.fromInterned(elem_ip);
                        const lane_val: u64 = if (ev.isUndef(zcu))
                            (if (is_safe) 0xaaaa_aaaa_aaaa_aaaa & lane_mask else 0)
                        else
                            (try self.intConstBits(ev, elem_ty, pv.elem_sty)) & lane_mask;
                        packed_bits |= lane_val << @intCast(idx * pv.elem_bits);
                    }
                    if (base_off > std.math.maxInt(i32)) return self.fail("vec_const_off");
                    const c = try self.func.addIconst(self.gpa, self.cur_bb, pv.store_sty, packed_bits);
                    _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
                        .store = .{ .ptr = dst_ptr, .val = c, .off = @intCast(base_off), .flags = subFlags(dst_flags, base_off) },
                    });
                    return;
                }
                const elem_size = elem_ty.abiSize(zcu);
                // Bit-packed vectors (e.g. `@Vector(32, bool)`, `@Vector(8, u4)`, `@Vector(4, u24)`)
                // pack elements tighter than `elem_ty.abiSize`, so element-wise stores at
                // `idx * elem_size` would overflow the destination slot and corrupt adjacent fields.
                if (elem_size == 0 or elem_ty.bitSize(zcu) != elem_size * 8 or total_len * elem_size > ty.abiSize(zcu)) {
                    return self.fail("vec_const_packed");
                }
                if (total_len > 64) {
                    const orig_ptr_ty = try self.pt.singleConstPtrType(ty);
                    const uav_idx = try self.func.addUav(self.gpa, @backingInt(val_ip), @backingInt(orig_ptr_ty.toIntern()));
                    const uav_ptr = try self.func.appendInst(self.gpa, self.cur_bb, .sym_addr, .ptr, .{
                        .sym = .{ .kind = .uav, .id = uav_idx },
                    });
                    const dst = try self.emitPtrAddConst(dst_ptr, base_off);
                    const al = ty.abiAlignment(zcu).toByteUnits() orelse 1;
                    try self.emitCopyBytes(dst, uav_ptr, ty.abiSize(zcu), subFlags(dst_flags, base_off), memFlagsForAlign(al, false));
                    return;
                }
                switch (agg.storage) {
                    .bytes => |bytes| {
                        const slice = bytes.toSlice(total_len, ip);
                        for (slice, 0..) |b, idx| {
                            const b_off = base_off + idx;
                            if (b_off > std.math.maxInt(i32)) return self.fail("arr_byte_off");
                            const bc = try self.func.addIconst(self.gpa, self.cur_bb, .i8, b);
                            _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
                                .store = .{ .ptr = dst_ptr, .val = bc, .off = @intCast(b_off), .flags = subFlags(dst_flags, b_off) },
                            });
                        }
                    },
                    .elems => |elems| {
                        for (0..@intCast(total_len)) |idx| {
                            try self.storeInternedConstInto(dst_ptr, base_off + idx * elem_size, elems[idx], dst_flags, is_safe);
                        }
                    },
                    .repeated_elem => |elem| {
                        for (0..@intCast(total_len)) |idx| {
                            try self.storeInternedConstInto(dst_ptr, base_off + idx * elem_size, elem, dst_flags, is_safe);
                        }
                    },
                }
            },
            else => return self.fail("agg_const_ty"),
        },
        .int => {
            if (!self.isWideMemInt(ty)) return self.fail("mem_const_int");
            const orig_ptr_ty = try self.pt.singleConstPtrType(ty);
            const uav_idx = try self.func.addUav(self.gpa, @backingInt(val_ip), @backingInt(orig_ptr_ty.toIntern()));
            const uav_ptr = try self.func.appendInst(self.gpa, self.cur_bb, .sym_addr, .ptr, .{
                .sym = .{ .kind = .uav, .id = uav_idx },
            });
            const dst = try self.emitPtrAddConst(dst_ptr, base_off);
            const al = ty.abiAlignment(zcu).toByteUnits() orelse 1;
            try self.emitCopyBytes(dst, uav_ptr, ty.abiSize(zcu), subFlags(dst_flags, base_off), memFlagsForAlign(al, false));
        },
        else => return self.fail("mem_const_key"),
    }
}

pub fn lowerInternedConst(self: *LowerCtx, val_ip: InternPool.Index) LowerError!LoweredVal {
    const zcu = self.zcu;
    const ip = self.ip;
    const val = Value.fromInterned(val_ip);
    const ty = val.typeOf(zcu);

    if (!ty.hasRuntimeBits(zcu)) return .void;

    if (self.isSliceRep(ty)) {
        if (val.isUndef(zcu)) {
            const p = try self.func.appendInst(self.gpa, self.cur_bb, .undef, .ptr, .{ .none = {} });
            const l = try self.func.appendInst(self.gpa, self.cur_bb, .undef, self.ptrIntTy(), .{ .none = {} });
            return .{ .slice = .{ .ptr = p, .len = l } };
        }
        if (self.isSliceLikeOptional(ty)) {
            if (val.isNull(zcu)) {
                const zero = try self.func.addIconst(self.gpa, self.cur_bb, self.ptrIntTy(), 0);
                const p = try self.func.appendInst(self.gpa, self.cur_bb, .int_to_ptr, .ptr, .{ .un = .{ .a = zero } });
                const l = try self.func.appendInst(self.gpa, self.cur_bb, .undef, self.ptrIntTy(), .{ .none = {} });
                return .{ .slice = .{ .ptr = p, .len = l } };
            }
            if (ip.indexToKey(val_ip) == .opt) {
                return self.lowerInternedConst(ip.indexToKey(val_ip).opt.val);
            }
            return self.fail("opt_slice_const");
        }
        if (ip.indexToKey(val_ip) == .slice) {
            const s = ip.indexToKey(val_ip).slice;
            const pv = try self.lowerInternedConst(s.ptr);
            const lv = try self.lowerInternedConst(s.len);
            if (pv == .scalar and lv == .scalar) {
                return .{ .slice = .{ .ptr = pv.scalar, .len = lv.scalar } };
            }
        }
        return self.fail("slice_const");
    }

    if (self.is128Int(ty)) {
        const raw_val = switch (ip.indexToKey(val.toIntern())) {
            .enum_tag => val.backingInt(zcu),
            .bitpack => |bp| Value.fromInterned(bp.backing_int_val),
            else => val,
        };
        if (raw_val.isUndef(zcu)) {
            const lo = try self.func.appendInst(self.gpa, self.cur_bb, .undef, .i64, .{ .none = {} });
            const hi = try self.func.appendInst(self.gpa, self.cur_bb, .undef, .i64, .{ .none = {} });
            return .{ .pair128 = .{ .lo = lo, .hi = hi } };
        }
        var space: Value.BigIntSpace = undefined;
        const bi_val = raw_val.toBigInt(&space, zcu);
        var bytes: [16]u8 = @splat(0);
        bi_val.writeTwosComplement(&bytes, .little);
        const lo_bits = std.mem.readInt(u64, bytes[0..8], .little);
        const hi_bits = std.mem.readInt(u64, bytes[8..16], .little);
        const lo = try self.func.addIconst(self.gpa, self.cur_bb, .i64, lo_bits);
        const hi = try self.func.addIconst(self.gpa, self.cur_bb, .i64, hi_bits);
        return .{ .pair128 = .{ .lo = lo, .hi = hi } };
    }
    if (self.isScalarF16(ty)) {
        if (val.isUndef(zcu)) {
            const id = try self.func.appendInst(self.gpa, self.cur_bb, .undef, .i16, .{ .none = {} });
            return .{ .scalar = id };
        }
        const bits: u16 = @bitCast(val.toFloat(f16, zcu));
        const id = try self.func.addIconst(self.gpa, self.cur_bb, .i16, bits);
        return .{ .scalar = id };
    }
    if (self.isA64F80(ty) or self.isA64F128(ty)) {
        if (val.isUndef(zcu)) {
            const lo = try self.func.appendInst(self.gpa, self.cur_bb, .undef, .i64, .{ .none = {} });
            const hi = try self.func.appendInst(self.gpa, self.cur_bb, .undef, .i64, .{ .none = {} });
            return .{ .pair128 = .{ .lo = lo, .hi = hi } };
        }
        const bits: u128 = if (self.isA64F80(ty))
            @as(u80, @bitCast(val.toFloat(f80, zcu)))
        else
            @bitCast(val.toFloat(f128, zcu));
        const lo = try self.func.addIconst(self.gpa, self.cur_bb, .i64, @truncate(bits));
        const hi = try self.func.addIconst(self.gpa, self.cur_bb, .i64, @truncate(bits >> 64));
        return .{ .pair128 = .{ .lo = lo, .hi = hi } };
    }

    // Push-constant pointers are tracked statically as byte offsets rather than SSA scalars.
    if (self.is_spirv_kernel and self.isPushConstPtr(ty)) {
        return self.lowerPushConstPtr(val_ip, 0);
    }
    // Workgroup-shared pointers stay tagged with their deduplicated `GpuSharedSlot` provenance.
    if (self.is_spirv_kernel and self.isSharedPtr(ty)) {
        return self.lowerSharedPtr(val_ip, 0);
    }

    if (self.mapScalarType(ty)) |sty| {
        if (sty == .void) return .void;

        if (val.isUndef(zcu)) {
            const id = try self.func.appendInst(self.gpa, self.cur_bb, .undef, sty, .{ .none = {} });
            return .{ .scalar = id };
        }

        switch (ty.zigTypeTag(zcu)) {
            .bool => {
                const b: u64 = if (val.toBool()) 1 else 0;
                const id = try self.func.addIconst(self.gpa, self.cur_bb, .i1, b);
                return .{ .scalar = id };
            },
            .int, .@"enum", .error_set, .error_union, .@"struct", .@"union" => {
                const bits = try self.intConstBits(val, ty, sty);
                const id = try self.func.addIconst(self.gpa, self.cur_bb, sty, bits);
                return .{ .scalar = id };
            },
            .float => {
                const fbits: u64 = switch (sty) {
                    .f32 => @as(u32, @bitCast(val.toFloat(f32, zcu))),
                    .f64 => @bitCast(val.toFloat(f64, zcu)),
                    else => return self.fail("float_const"),
                };
                const id = try self.func.addFconst(self.gpa, self.cur_bb, sty, fbits);
                return .{ .scalar = id };
            },
            .optional => {
                if (self.isErrSetOptional(ty)) {
                    if (val.isNull(zcu)) {
                        const zero = try self.func.addIconst(self.gpa, self.cur_bb, sty, 0);
                        return .{ .scalar = zero };
                    }
                    if (ip.indexToKey(val_ip) == .opt) {
                        return self.lowerInternedConst(ip.indexToKey(val_ip).opt.val);
                    }
                    return self.fail("opt_err_const");
                }
                // Pointer-like optional: null is 0, payload is the pointer value.
                if (val.isNull(zcu)) {
                    const zero = try self.func.addIconst(self.gpa, self.cur_bb, self.ptrIntTy(), 0);
                    const p = try self.func.appendInst(self.gpa, self.cur_bb, .int_to_ptr, .ptr, .{ .un = .{ .a = zero } });
                    return .{ .scalar = p };
                }
                if (ip.indexToKey(val_ip) == .opt) {
                    return self.lowerInternedConst(ip.indexToKey(val_ip).opt.val);
                }
                return self.fail("opt_ptr_const");
            },
            .pointer => {
                return self.lowerConstPtr(val_ip, 0);
            },
            .vector => {
                // Support zero-initialized SIMD vectors (e.g. `@splat(0)` / `.{ 0, 0, 0, 0 }`).
                const elem_ty = ty.childType(zcu);
                const signed_elem = self.isSignedIntType(elem_ty);
                const key = ip.indexToKey(val_ip);
                if (key == .aggregate) {
                    const is_all_zero = switch (key.aggregate.storage) {
                        .repeated_elem => |e| blk: {
                            if (elem_ty.zigTypeTag(zcu) != .int) break :blk false;
                            const ev = Value.fromInterned(e);
                            if (ev.isUndef(zcu)) break :blk false;
                            break :blk if (signed_elem) ev.toSignedInt(zcu) == 0 else ev.toUnsignedInt(zcu) == 0;
                        },
                        .elems => |elems| blk: {
                            if (elem_ty.zigTypeTag(zcu) != .int) break :blk false;
                            for (elems) |e| {
                                const ev = Value.fromInterned(e);
                                if (ev.isUndef(zcu)) break :blk false;
                                const z = if (signed_elem) ev.toSignedInt(zcu) == 0 else ev.toUnsignedInt(zcu) == 0;
                                if (!z) break :blk false;
                            }
                            break :blk true;
                        },
                        .bytes => |b| blk: {
                            for (b.toSlice(ty.vectorLen(zcu), ip)) |byte| {
                                if (byte != 0) break :blk false;
                            }
                            break :blk true;
                        },
                    };
                    if (is_all_zero) {
                        const id = try self.func.appendInst(self.gpa, self.cur_bb, .vzero, sty, .{ .none = {} });
                        return .{ .scalar = id };
                    }
                }
                // Materialize non-zero 16-byte / 32-byte SIMD vector constants from a `.rodata` UAV
                // via `.sym_addr` + `.load .v128/.v256` (endian-exact across all element types and
                // aggregate storages: `.repeated_elem`, `.elems`, `.bytes`).
                if (((sty == .v128 and ty.abiSize(zcu) == 16) or (sty == .v256 and ty.abiSize(zcu) == 32)) and !val.isUndef(zcu)) {
                    const orig_ptr_ty = try self.pt.singleConstPtrType(ty);
                    const uav_idx = try self.func.addUav(self.gpa, @backingInt(val_ip), @backingInt(orig_ptr_ty.toIntern()));
                    const uav_ptr = try self.func.appendInst(self.gpa, self.cur_bb, .sym_addr, .ptr, .{
                        .sym = .{ .kind = .uav, .id = uav_idx },
                    });
                    const default_al: u32 = if (sty == .v256) 32 else 16;
                    const al = ty.abiAlignment(zcu).toByteUnits() orelse default_al;
                    const id = try self.func.appendInst(self.gpa, self.cur_bb, .load, sty, .{
                        .load = .{ .ptr = uav_ptr, .off = 0, .flags = memFlagsForAlign(al, false) },
                    });
                    return .{ .scalar = id };
                }
                return self.fail("vec_const");
            },
            else => return self.fail("scalar_const_tag"),
        }
    }

    if (self.isSupportedMemType(ty) or self.wideIntVecInfo(ty) != null or self.packedIntVecInfo(ty) != null) {
        // Compile-time constant arrays (e.g. lookup tables indexed via `array_elem_val`)
        // and large constant aggregates (>16B) are read-only values in AIR: emit a direct
        // `.rodata` UAV symbol address instead of allocating a stack slot and copying/storing
        // every element inside the current basic block (which could be inside a hot loop!).
        // Small non-array constants (<=16B) keep stack-slot materialization so SROA/mem2reg
        // can fold individual field reads directly to scalar immediates.
        if (!val.isUndef(zcu) and (ty.zigTypeTag(zcu) == .array or ty.abiSize(zcu) > 16)) {
            const orig_ptr_ty = try self.pt.singleConstPtrType(ty);
            const uav_idx = try self.func.addUav(self.gpa, @backingInt(val_ip), @backingInt(orig_ptr_ty.toIntern()));
            const uav_ptr = try self.func.appendInst(self.gpa, self.cur_bb, .sym_addr, .ptr, .{
                .sym = .{ .kind = .uav, .id = uav_idx },
            });
            return .{ .mem = .{ .ptr = uav_ptr, .ty = ty } };
        }
        const slot_ptr = try self.allocSlotForType(ty);
        const al = ty.abiAlignment(zcu).toByteUnits() orelse 1;
        try self.storeInternedConstInto(slot_ptr, 0, val_ip, memFlagsForAlign(al, false), false);
        return .{ .mem = .{ .ptr = slot_ptr, .ty = ty } };
    }

    return self.fail("interned_const_ty");
}

/// Resolves a compile-time `push_constant` pointer derivation (`.nav`, `.field`, `.arr_elem`)
/// into a flat byte offset inside the SPIR-V push-constant root block.
pub fn lowerPushConstPtr(self: *LowerCtx, ptr_ip: InternPool.Index, extra_offset: u64) LowerError!LoweredVal {
    const zcu = self.zcu;
    const ip = self.ip;
    const key = ip.indexToKey(ptr_ip);
    if (key != .ptr) return self.fail("push_const_ptr_key");
    const p = key.ptr;
    if (!self.isPushConstPtr(.fromInterned(p.ty))) return self.fail("push_const_ptr_ty");
    const total_off = std.math.add(u64, p.byte_offset, extra_offset) catch return self.fail("push_const_off_ovf");
    switch (p.base_addr) {
        .nav => |nav| {
            const nav_obj = ip.getNav(nav);
            if (nav_obj.getExtern(ip) == null) return self.fail("push_const_non_extern");
            const resolved = nav_obj.resolved orelse return self.fail("push_const_unresolved");
            if (resolved.@"addrspace" != .push_constant) return self.fail("push_const_bad_as");
            if (self.push_const_nav) |prev| {
                if (prev != nav) return self.fail("multiple_push_const_navs");
            } else {
                self.push_const_nav = nav;
            }
            if (total_off > std.math.maxInt(u32)) return self.fail("push_const_off_u32");
            return .{ .push_const_ptr = @intCast(total_off) };
        },
        .field => |field| {
            const base_ty = Value.fromInterned(field.base).typeOf(zcu).childType(zcu);
            const field_off: u64 = switch (base_ty.zigTypeTag(zcu)) {
                .@"struct" => if (base_ty.containerLayout(zcu) != .@"packed") blk: {
                    if (base_ty.structFieldIsComptime(@intCast(field.index), zcu)) return self.fail("push_const_comptime_field");
                    break :blk base_ty.structFieldOffset(@intCast(field.index), zcu);
                } else return self.fail("push_const_packed_field"),
                .@"union" => if (base_ty.containerLayout(zcu) != .@"packed")
                    base_ty.unionGetLayout(zcu).payloadOffset()
                else
                    return self.fail("push_const_packed_union"),
                else => return self.fail("push_const_field_base"),
            };
            return self.lowerPushConstPtr(field.base, std.math.add(u64, total_off, field_off) catch return self.fail("push_const_off_ovf"));
        },
        .arr_elem => |arr_elem| {
            const base_ty = Value.fromInterned(arr_elem.base).typeOf(zcu).childType(zcu);
            const elem_size = base_ty.childType(zcu).abiSize(zcu);
            const elem_off = std.math.mul(u64, arr_elem.index, elem_size) catch return self.fail("push_const_arr_ovf");
            return self.lowerPushConstPtr(arr_elem.base, std.math.add(u64, total_off, elem_off) catch return self.fail("push_const_off_ovf"));
        },
        else => return self.fail("push_const_ptr_base"),
    }
}

/// Resolves a compile-time `addrspace(.shared)` pointer derivation (`.nav`, `.arr_elem`)
/// into a deduplicated `GpuSharedSlot` + `gpu_shared_ptr(slot, byte_off)` instruction.
///
/// Deduplicating by `Nav.Index` ensures every reference to the same workgroup array
/// targets a single SPIR-V `Workgroup` `OpVariable`, regardless of indexing form.
pub fn lowerSharedPtr(self: *LowerCtx, ptr_ip: InternPool.Index, extra_offset: u64) LowerError!LoweredVal {
    const zcu = self.zcu;
    const ip = self.ip;
    const key = ip.indexToKey(ptr_ip);
    if (key != .ptr) return self.fail("shared_ptr_key");
    const p = key.ptr;
    if (!self.isSharedPtr(.fromInterned(p.ty))) return self.fail("shared_ptr_ty");
    const total_off = std.math.add(u64, p.byte_offset, extra_offset) catch return self.fail("shared_off_ovf");
    switch (p.base_addr) {
        .nav => |nav| {
            const nav_obj = ip.getNav(nav);
            if (nav_obj.getExtern(ip) == null) return self.fail("shared_non_extern");
            const resolved = nav_obj.resolved orelse return self.fail("shared_unresolved");
            if (resolved.@"addrspace" != .shared) return self.fail("shared_bad_as");
            const nav_ty: Type = .fromInterned(resolved.type);
            if (nav_ty.zigTypeTag(zcu) != .array) return self.fail("shared_non_array");
            const arr_len = nav_ty.arrayLen(zcu);
            if (arr_len == 0 or arr_len > std.math.maxInt(u32)) return self.fail("shared_arr_len");
            const elem_ty = nav_ty.childType(zcu);
            const elem_sty = self.mapScalarType(elem_ty) orelse return self.fail("shared_elem_ty");
            switch (elem_sty) {
                .i8, .i16, .i32, .i64, .f32, .f64 => {},
                else => return self.fail("shared_elem_ty"),
            }
            const elem_bytes = elem_sty.byteSize(self.target);
            if (elem_bytes == 0 or total_off > std.math.maxInt(u32) or (total_off % elem_bytes) != 0) {
                return self.fail("shared_off_align");
            }
            const align_bytes: u64 = nav_ty.abiAlignment(zcu).toByteUnits() orelse elem_bytes;
            if (align_bytes == 0 or align_bytes > 32768 or !std.math.isPowerOfTwo(align_bytes)) {
                return self.fail("shared_align");
            }
            const slot: ir.SlotId = if (self.shared_nav_slots.get(nav)) |existing|
                existing
            else blk: {
                // Reject distinct `addrspace(.shared)` extern navs that share the same
                // symbol name so differently typed declarations cannot collide across backends.
                const nav_name = nav_obj.getExtern(ip).?.name.toSlice(ip);
                var prev_it = self.shared_nav_slots.keyIterator();
                while (prev_it.next()) |prev_nav| {
                    if (ip.getNav(prev_nav.*).getExtern(ip)) |prev_ext| {
                        if (std.mem.eql(u8, prev_ext.name.toSlice(ip), nav_name)) {
                            return self.fail("shared_name_collision");
                        }
                    }
                }
                const id = try self.func.addGpuSharedSlot(self.gpa, .{
                    .elem_ty = elem_sty,
                    .len = @intCast(arr_len),
                    .alignment = @intCast(align_bytes),
                });
                try self.shared_nav_slots.put(self.gpa, nav, id);
                break :blk id;
            };
            const ptr_id = try self.func.appendInst(self.gpa, self.cur_bb, .gpu_shared_ptr, .ptr, .{
                .slot_off = .{ .slot = slot, .off = @intCast(total_off) },
            });
            return .{ .shared_ptr = .{ .slot = slot, .ptr = ptr_id } };
        },
        .arr_elem => |arr_elem| {
            const base_ty = Value.fromInterned(arr_elem.base).typeOf(zcu).childType(zcu);
            const elem_size = base_ty.childType(zcu).abiSize(zcu);
            const elem_off = std.math.mul(u64, arr_elem.index, elem_size) catch return self.fail("shared_arr_ovf");
            return self.lowerSharedPtr(arr_elem.base, std.math.add(u64, total_off, elem_off) catch return self.fail("shared_off_ovf"));
        },
        else => return self.fail("shared_ptr_base"),
    }
}

pub fn lowerConstPtr(self: *LowerCtx, ptr_ip: InternPool.Index, extra_offset: u64) LowerError!LoweredVal {
    const zcu = self.zcu;
    const ip = self.ip;
    const key = ip.indexToKey(ptr_ip);
    if (key != .ptr) return self.fail("const_ptr_key");
    const p = key.ptr;
    if (!self.isSupportedScalarPtr(.fromInterned(p.ty))) return self.fail("const_ptr_unsup");
    const total_off = std.math.add(u64, p.byte_offset, extra_offset) catch return self.fail("const_ptr_off_ovf");
    switch (p.base_addr) {
        .int => {
            if (self.target.ptr_bits == 32 and total_off > std.math.maxInt(u32)) return self.fail("const_ptr_int32");
            const c = try self.func.addIconst(self.gpa, self.cur_bb, self.ptrIntTy(), total_off);
            const ptr_id = try self.func.appendInst(self.gpa, self.cur_bb, .int_to_ptr, .ptr, .{ .un = .{ .a = c } });
            return .{ .scalar = ptr_id };
        },
        .nav => |nav| {
            const nav_obj = ip.getNav(nav);
            const resolved = nav_obj.resolved orelse return self.fail("const_ptr_nav_unresolved");
            if (resolved.@"threadlocal") return self.fail("const_ptr_tls");
            const is_extern = nav_obj.getExtern(ip) != null;
            const nav_ty: Type = .fromInterned(resolved.type);
            if (!nav_ty.isRuntimeFnOrHasRuntimeBits(zcu) and !is_extern) {
                return self.emitDanglingZstPtr(zcu.navAlignment(nav), total_off);
            }
            const base_id = try self.func.appendInst(self.gpa, self.cur_bb, .sym_addr, .ptr, .{
                .sym = .{ .kind = .nav, .id = @backingInt(nav), .is_extern = is_extern },
            });
            return .{ .scalar = try self.emitPtrAddConst(base_id, total_off) };
        },
        .uav => |uav| {
            const uav_ty = Value.fromInterned(uav.val).typeOf(zcu);
            if (!uav_ty.isRuntimeFnOrHasRuntimeBits(zcu)) {
                const alignment = Type.fromInterned(uav.orig_ty).ptrAlignment(zcu);
                return self.emitDanglingZstPtr(alignment, total_off);
            }
            const uav_idx = try self.func.addUav(self.gpa, @backingInt(uav.val), @backingInt(uav.orig_ty));
            const base_id = try self.func.appendInst(self.gpa, self.cur_bb, .sym_addr, .ptr, .{
                .sym = .{ .kind = .uav, .id = uav_idx },
            });
            return .{ .scalar = try self.emitPtrAddConst(base_id, total_off) };
        },
        .opt_payload => |opt_ptr| {
            return self.lowerConstPtr(opt_ptr, total_off);
        },
        .eu_payload => |eu_ptr| {
            const eu_ty = Value.fromInterned(eu_ptr).typeOf(zcu).childType(zcu);
            const pay_off = codegen.errUnionPayloadOffset(eu_ty.errorUnionPayload(zcu), zcu);
            return self.lowerConstPtr(eu_ptr, std.math.add(u64, total_off, pay_off) catch return self.fail("const_ptr_eu_ovf"));
        },
        .field => |field| {
            const base_ty = Value.fromInterned(field.base).typeOf(zcu).childType(zcu);
            const field_off: u64 = switch (base_ty.zigTypeTag(zcu)) {
                .pointer => blk: {
                    if (!self.isSliceType(base_ty)) return self.fail("const_ptr_field_ptr");
                    break :blk switch (field.index) {
                        Value.slice_ptr_index => 0,
                        Value.slice_len_index => self.target.ptrBytes(),
                        else => return self.fail("const_ptr_field_slice_idx"),
                    };
                },
                .@"struct" => if (base_ty.containerLayout(zcu) != .@"packed") blk: {
                    // Comptime fields have no runtime storage and report `structFieldOffset == 0`.
                    if (base_ty.structFieldIsComptime(@intCast(field.index), zcu)) return self.fail("const_ptr_comptime_field");
                    break :blk base_ty.structFieldOffset(@intCast(field.index), zcu);
                } else return self.fail("const_ptr_packed_field"),
                .@"union" => if (base_ty.containerLayout(zcu) != .@"packed")
                    base_ty.unionGetLayout(zcu).payloadOffset()
                else
                    return self.fail("const_ptr_packed_union"),
                else => return self.fail("const_ptr_field_base"),
            };
            return self.lowerConstPtr(field.base, std.math.add(u64, total_off, field_off) catch return self.fail("const_ptr_field_ovf"));
        },
        .arr_elem => |arr_elem| {
            const base_ty = Value.fromInterned(arr_elem.base).typeOf(zcu).childType(zcu);
            const elem_size = base_ty.childType(zcu).abiSize(zcu);
            const elem_off = std.math.mul(u64, arr_elem.index, elem_size) catch return self.fail("const_ptr_arr_ovf");
            return self.lowerConstPtr(arr_elem.base, std.math.add(u64, total_off, elem_off) catch return self.fail("const_ptr_arr_ovf"));
        },
        else => return self.fail("const_ptr_base"),
    }
}


pub fn lowerAggFieldVal(self: *LowerCtx, agg_ty: Type, agg_val: LoweredVal, field_idx: u32, field_ty: Type) LowerError!LoweredVal {
    const zcu = self.zcu;
    if (agg_ty.zigTypeTag(zcu) == .@"struct" and agg_ty.containerLayout(zcu) == .@"packed") {
        const loaded = zcu.typeToPackedStruct(agg_ty) orelse return self.fail("afv_packed_load");
        const bit_off = zcu.structPackedFieldBitOffset(loaded, field_idx);
        const dst_sty = self.mapScalarType(field_ty) orelse return self.fail("afv_packed_dst");
        if (!dst_sty.isInt()) return self.fail("afv_packed_nonint");
        const back_id, const back_sty = switch (agg_val) {
            .scalar => |id| .{ id, self.func.instConst(id).ty },
            .pair128 => |p| blk: {
                if (bit_off >= 128) return self.fail("afv_packed_bit_off");
                const shifted_lo = if (bit_off == 0)
                    p.lo
                else if (bit_off == 64)
                    p.hi
                else if (bit_off < 64) sblk: {
                    const rsh = try self.func.addIconst(self.gpa, self.cur_bb, .i64, bit_off);
                    const lsh = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 64 - bit_off);
                    const lo_part = try self.func.appendInst(self.gpa, self.cur_bb, .shr_u, .i64, .{ .bin = .{ .a = p.lo, .b = rsh } });
                    const hi_part = try self.func.appendInst(self.gpa, self.cur_bb, .shl, .i64, .{ .bin = .{ .a = p.hi, .b = lsh } });
                    break :sblk try self.func.appendInst(self.gpa, self.cur_bb, .bit_or, .i64, .{ .bin = .{ .a = lo_part, .b = hi_part } });
                } else sblk: {
                    const rsh = try self.func.addIconst(self.gpa, self.cur_bb, .i64, bit_off - 64);
                    break :sblk try self.func.appendInst(self.gpa, self.cur_bb, .shr_u, .i64, .{ .bin = .{ .a = p.hi, .b = rsh } });
                };
                break :blk .{ shifted_lo, ScalarType.i64 };
            },
            else => return self.fail("afv_packed_nonscalar"),
        };
        const shifted = if (agg_val == .pair128 or bit_off == 0) back_id else blk: {
            const sh_c = try self.func.addIconst(self.gpa, self.cur_bb, back_sty, bit_off);
            break :blk try self.func.appendInst(self.gpa, self.cur_bb, .shr_u, back_sty, .{ .bin = .{ .a = back_id, .b = sh_c } });
        };
        const src_bits = back_sty.bitSize(self.target);
        const dst_bits = dst_sty.bitSize(self.target);
        var res = if (dst_bits == src_bits)
            shifted
        else if (dst_bits < src_bits)
            try self.func.appendInst(self.gpa, self.cur_bb, .trunc, dst_sty, .{ .un = .{ .a = shifted } })
        else
            try self.func.appendInst(self.gpa, self.cur_bb, .zext, dst_sty, .{ .un = .{ .a = shifted } });
        if (self.isSignedIntType(field_ty)) {
            const fbits = field_ty.intInfo(zcu).bits;
            if (fbits < dst_bits) {
                const lsh = try self.func.addIconst(self.gpa, self.cur_bb, dst_sty, dst_bits - fbits);
                const up = try self.func.appendInst(self.gpa, self.cur_bb, .shl, dst_sty, .{ .bin = .{ .a = res, .b = lsh } });
                res = try self.func.appendInst(self.gpa, self.cur_bb, .shr_s, dst_sty, .{ .bin = .{ .a = up, .b = lsh } });
            }
        } else {
            res = try self.maskOddIfNeeded(res, field_ty, dst_sty);
        }
        return .{ .scalar = res };
    }

    if (agg_val != .mem) return self.fail("afv_nonmem");
    const off: u64 = switch (agg_ty.zigTypeTag(zcu)) {
        .@"struct" => agg_ty.structFieldOffset(field_idx, zcu),
        .@"union" => agg_ty.unionGetLayout(zcu).payloadOffset(),
        else => return self.fail("afv_agg_ty"),
    };
    if (off > std.math.maxInt(i32)) return self.fail("afv_off");
    const al = agg_ty.abiAlignment(zcu).toByteUnits() orelse 1;
    return self.emitLoadVal(agg_val.mem.ptr, @intCast(off), field_ty, subFlags(memFlagsForAlign(al, false), off));
}

pub fn lowerAggregateInit(self: *LowerCtx, agg_ty: Type, payload: u32) LowerError!LoweredVal {
    const zcu = self.zcu;
    if (!agg_ty.hasRuntimeBits(zcu)) return .void;
    if (agg_ty.isVector(zcu)) {
        if (self.packedIntVecInfo(agg_ty)) |pv| {
            const elems: []const Air.Inst.Ref = @ptrCast(self.air.extra.items[payload..][0..pv.len]);
            const slot_ptr = try self.allocSlotForType(agg_ty);
            const vec_align = agg_ty.abiAlignment(zcu).toByteUnits() orelse 1;
            const lane_mask: u64 = (@as(u64, 1) << @intCast(pv.elem_bits)) - 1;
            const mask_c = try self.func.addIconst(self.gpa, self.cur_bb, .i64, lane_mask);
            var acc = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 0);
            for (elems, 0..) |er, idx| {
                const ev = try self.lowerScalarRef(er);
                const ev64 = if (pv.elem_sty == .i64) ev else try self.func.appendInst(self.gpa, self.cur_bb, .zext, .i64, .{ .un = .{ .a = ev } });
                const masked = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, .i64, .{ .bin = .{ .a = ev64, .b = mask_c } });
                const bit_off: u64 = @as(u64, idx) * pv.elem_bits;
                const placed = if (bit_off == 0) masked else blk: {
                    const sh = try self.func.addIconst(self.gpa, self.cur_bb, .i64, bit_off);
                    break :blk try self.func.appendInst(self.gpa, self.cur_bb, .shl, .i64, .{ .bin = .{ .a = masked, .b = sh } });
                };
                acc = try self.func.appendInst(self.gpa, self.cur_bb, .bit_or, .i64, .{ .bin = .{ .a = acc, .b = placed } });
            }
            const out_val = if (pv.store_sty == .i64) acc else try self.func.appendInst(self.gpa, self.cur_bb, .trunc, pv.store_sty, .{ .un = .{ .a = acc } });
            _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
                .store = .{ .ptr = slot_ptr, .val = out_val, .off = 0, .flags = memFlagsForAlign(vec_align, false) },
            });
            return .{ .mem = .{ .ptr = slot_ptr, .ty = agg_ty } };
        }
        const is_wide_int_vec = self.mapVectorType(agg_ty) == null;
        if (is_wide_int_vec and self.wideIntVecInfo(agg_ty) == null) return self.fail("agg_init_vec");
        const len: usize = @intCast(agg_ty.vectorLen(zcu));
        const elems: []const Air.Inst.Ref = @ptrCast(self.air.extra.items[payload..][0..len]);
        const elem_ty = agg_ty.childType(zcu);
        const elem_size = elem_ty.abiSize(zcu);

        // Fast-path: contiguous array-to-vector coercion lowered as `aggregate_init` of
        // `array_elem_val(base, 0), ..., array_elem_val(base, len - 1)` -> single vector load!
        if (len > 0) blk: {
            var common_base: ?Air.Inst.Ref = null;
            const tags_arr = self.air.instructions.items(.tag);
            const datas_arr = self.air.instructions.items(.data);
            for (elems, 0..) |er, idx| {
                const inst_idx = er.toIndexAllowNone() orelse break :blk;
                const raw_i = @backingInt(inst_idx);
                if (tags_arr[raw_i] != .array_elem_val) break :blk;
                const bin = datas_arr[raw_i].bin_op;
                const idx_ip = bin.rhs.toInterned() orelse break :blk;
                const idx_val: Value = .fromInterned(idx_ip);
                if (idx_val.isUndef(zcu)) break :blk;
                if ((idx_val.getUnsignedInt(zcu) orelse break :blk) != idx) break :blk;
                if (common_base) |cb| {
                    if (cb != bin.lhs) break :blk;
                } else {
                    common_base = bin.lhs;
                }
            }
            if (common_base) |base_ref| {
                const base_ty = self.air.typeOf(base_ref, self.ip);
                const base_tag = base_ty.zigTypeTag(zcu);
                if ((base_tag == .array or base_tag == .vector) and
                    base_ty.childType(zcu).toIntern() == elem_ty.toIntern() and
                    base_ty.abiSize(zcu) == agg_ty.abiSize(zcu))
                {
                    const base_val = try self.lowerRef(base_ref);
                    const ptr = try self.ensureMemPtr(base_val, base_ty);
                    const al = @min(base_ty.abiAlignment(zcu).toByteUnits() orelse 1, agg_ty.abiAlignment(zcu).toByteUnits() orelse 1);
                    if (is_wide_int_vec) {
                        const slot_ptr = try self.allocSlotForType(agg_ty);
                        const dst_flags = memFlagsForAlign(agg_ty.abiAlignment(zcu).toByteUnits() orelse 1, false);
                        try self.emitCopyBytes(slot_ptr, ptr, agg_ty.abiSize(zcu), dst_flags, memFlagsForAlign(al, false));
                        return .{ .mem = .{ .ptr = slot_ptr, .ty = agg_ty } };
                    }
                    return self.emitLoadVal(ptr, 0, agg_ty, memFlagsForAlign(al, false));
                }
            }
        }

        // General vector aggregate_init: populate a temp stack slot and load as `vt.sty`
        // (or keep as `.mem` for wide integer vectors).
        const slot_ptr = try self.allocSlotForType(agg_ty);
        const vec_align = agg_ty.abiAlignment(zcu).toByteUnits() orelse 1;
        const base_flags = memFlagsForAlign(vec_align, false);
        for (elems, 0..) |er, idx| {
            const ev = try self.lowerRef(er);
            const off: u64 = @as(u64, idx) * elem_size;
            try self.emitStoreVal(slot_ptr, @intCast(off), elem_ty, ev, subFlags(base_flags, off), false);
        }
        if (is_wide_int_vec) return .{ .mem = .{ .ptr = slot_ptr, .ty = agg_ty } };
        return self.emitLoadVal(slot_ptr, 0, agg_ty, base_flags);
    }

    switch (agg_ty.zigTypeTag(zcu)) {
        .@"struct" => {
            const field_count = agg_ty.structFieldCount(zcu);
            const elems: []const Air.Inst.Ref = @ptrCast(self.air.extra.items[payload..][0..field_count]);
            if (agg_ty.containerLayout(zcu) == .@"packed") {
                const back_ty = agg_ty.backingIntType(zcu);
                const loaded = zcu.typeToPackedStruct(agg_ty) orelse return self.fail("agg_init_packed_load");
                if (self.pairIntBits(back_ty)) |pbits| {
                    var acc_lo = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 0);
                    var acc_hi = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 0);
                    for (elems, 0..) |elem_ref, fi| {
                        if (agg_ty.structFieldIsComptime(fi, zcu)) continue;
                        const fty = agg_ty.fieldType(fi, zcu);
                        if (!fty.hasRuntimeBits(zcu)) continue;
                        const bit_off = zcu.structPackedFieldBitOffset(loaded, @intCast(fi));
                        if (bit_off >= 128) return self.fail("agg_init_packed_bit_off");
                        const fbits = fty.bitSize(zcu);
                        if (fbits > 128) return self.fail("agg_init_packed_field");
                        const raw_val = try self.lowerRef(elem_ref);
                        // Wide fields (e.g. `u112` mantissa in `FloatRepr(f128)`) lower to `.pair128`.
                        // Zero-extend `hi` to `fbits - 64` so signed/unmasked upper bits never leak into
                        // higher packed fields (such as `exponent` and `sign`).
                        if (raw_val == .pair128) {
                            const p = raw_val.pair128;
                            if (fbits > 64) {
                                const val_lo = p.lo;
                                const val_hi = try self.canonPairHi(p.hi, @intCast(fbits), false);
                                if (bit_off == 0) {
                                    acc_lo = try self.func.appendInst(self.gpa, self.cur_bb, .bit_or, .i64, .{ .bin = .{ .a = acc_lo, .b = val_lo } });
                                    acc_hi = try self.func.appendInst(self.gpa, self.cur_bb, .bit_or, .i64, .{ .bin = .{ .a = acc_hi, .b = val_hi } });
                                } else if (bit_off == 64) {
                                    acc_hi = try self.func.appendInst(self.gpa, self.cur_bb, .bit_or, .i64, .{ .bin = .{ .a = acc_hi, .b = val_lo } });
                                } else if (bit_off < 64) {
                                    const lsh = try self.func.addIconst(self.gpa, self.cur_bb, .i64, bit_off);
                                    const rsh = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 64 - bit_off);
                                    const lo_part = try self.func.appendInst(self.gpa, self.cur_bb, .shl, .i64, .{ .bin = .{ .a = val_lo, .b = lsh } });
                                    const carry = try self.func.appendInst(self.gpa, self.cur_bb, .shr_u, .i64, .{ .bin = .{ .a = val_lo, .b = rsh } });
                                    const hi_shifted = try self.func.appendInst(self.gpa, self.cur_bb, .shl, .i64, .{ .bin = .{ .a = val_hi, .b = lsh } });
                                    const hi_part = try self.func.appendInst(self.gpa, self.cur_bb, .bit_or, .i64, .{ .bin = .{ .a = hi_shifted, .b = carry } });
                                    acc_lo = try self.func.appendInst(self.gpa, self.cur_bb, .bit_or, .i64, .{ .bin = .{ .a = acc_lo, .b = lo_part } });
                                    acc_hi = try self.func.appendInst(self.gpa, self.cur_bb, .bit_or, .i64, .{ .bin = .{ .a = acc_hi, .b = hi_part } });
                                } else {
                                    const lsh = try self.func.addIconst(self.gpa, self.cur_bb, .i64, bit_off - 64);
                                    const hi_part = try self.func.appendInst(self.gpa, self.cur_bb, .shl, .i64, .{ .bin = .{ .a = val_lo, .b = lsh } });
                                    acc_hi = try self.func.appendInst(self.gpa, self.cur_bb, .bit_or, .i64, .{ .bin = .{ .a = acc_hi, .b = hi_part } });
                                }
                                continue;
                            }
                        }
                        var fv = switch (raw_val) {
                            .scalar => |id| id,
                            .pair128 => |p| p.lo,
                            else => return self.fail("expected_scalar"),
                        };
                        const fsty = self.func.instConst(fv).ty;
                        if (fsty == .ptr) {
                            fv = try self.func.appendInst(self.gpa, self.cur_bb, .ptr_to_int, self.ptrIntTy(), .{ .un = .{ .a = fv } });
                        }
                        const cur_sty = self.func.instConst(fv).ty;
                        if (!cur_sty.isInt()) return self.fail("agg_init_packed_field");
                        const widened = if (cur_sty == .i64)
                            fv
                        else if (cur_sty.bitSize(self.target) < 64)
                            try self.func.appendInst(self.gpa, self.cur_bb, .zext, .i64, .{ .un = .{ .a = fv } })
                        else
                            try self.func.appendInst(self.gpa, self.cur_bb, .trunc, .i64, .{ .un = .{ .a = fv } });
                        const masked = if (fbits < 64) blk: {
                            const m = try self.func.addIconst(self.gpa, self.cur_bb, .i64, (@as(u64, 1) << @intCast(fbits)) - 1);
                            break :blk try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, .i64, .{ .bin = .{ .a = widened, .b = m } });
                        } else widened;
                        if (bit_off == 0) {
                            acc_lo = try self.func.appendInst(self.gpa, self.cur_bb, .bit_or, .i64, .{ .bin = .{ .a = acc_lo, .b = masked } });
                        } else if (bit_off == 64) {
                            acc_hi = try self.func.appendInst(self.gpa, self.cur_bb, .bit_or, .i64, .{ .bin = .{ .a = acc_hi, .b = masked } });
                        } else if (bit_off < 64) {
                            const lsh = try self.func.addIconst(self.gpa, self.cur_bb, .i64, bit_off);
                            const lo_part = try self.func.appendInst(self.gpa, self.cur_bb, .shl, .i64, .{ .bin = .{ .a = masked, .b = lsh } });
                            acc_lo = try self.func.appendInst(self.gpa, self.cur_bb, .bit_or, .i64, .{ .bin = .{ .a = acc_lo, .b = lo_part } });
                            if (bit_off + fbits > 64) {
                                const rsh = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 64 - bit_off);
                                const hi_part = try self.func.appendInst(self.gpa, self.cur_bb, .shr_u, .i64, .{ .bin = .{ .a = masked, .b = rsh } });
                                acc_hi = try self.func.appendInst(self.gpa, self.cur_bb, .bit_or, .i64, .{ .bin = .{ .a = acc_hi, .b = hi_part } });
                            }
                        } else {
                            const lsh = try self.func.addIconst(self.gpa, self.cur_bb, .i64, bit_off - 64);
                            const hi_part = try self.func.appendInst(self.gpa, self.cur_bb, .shl, .i64, .{ .bin = .{ .a = masked, .b = lsh } });
                            acc_hi = try self.func.appendInst(self.gpa, self.cur_bb, .bit_or, .i64, .{ .bin = .{ .a = acc_hi, .b = hi_part } });
                        }
                    }
                    acc_hi = try self.canonPairHi(acc_hi, pbits, self.isSignedIntType(agg_ty));
                    return .{ .pair128 = .{ .lo = acc_lo, .hi = acc_hi } };
                }
                const back_sty = self.mapScalarType(back_ty) orelse return self.fail("agg_init_packed_ty");
                var acc = try self.func.addIconst(self.gpa, self.cur_bb, back_sty, 0);
                for (elems, 0..) |elem_ref, fi| {
                    if (agg_ty.structFieldIsComptime(fi, zcu)) continue;
                    const fty = agg_ty.fieldType(fi, zcu);
                    if (!fty.hasRuntimeBits(zcu)) continue;
                    const bit_off = zcu.structPackedFieldBitOffset(loaded, @intCast(fi));
                    var fv = try self.lowerScalarRef(elem_ref);
                    const fsty = self.func.instConst(fv).ty;
                    if (fsty == .ptr) {
                        fv = try self.func.appendInst(self.gpa, self.cur_bb, .ptr_to_int, self.ptrIntTy(), .{ .un = .{ .a = fv } });
                    }
                    const cur_sty = self.func.instConst(fv).ty;
                    if (!cur_sty.isInt()) return self.fail("agg_init_packed_field");
                    const widened = if (cur_sty == back_sty)
                        fv
                    else if (cur_sty.bitSize(self.target) < back_sty.bitSize(self.target))
                        try self.func.appendInst(self.gpa, self.cur_bb, .zext, back_sty, .{ .un = .{ .a = fv } })
                    else
                        try self.func.appendInst(self.gpa, self.cur_bb, .trunc, back_sty, .{ .un = .{ .a = fv } });
                    const fbits = fty.bitSize(zcu);
                    const masked = if (fbits < back_sty.bitSize(self.target)) blk: {
                        const m = try self.func.addIconst(self.gpa, self.cur_bb, back_sty, (@as(u64, 1) << @intCast(fbits)) - 1);
                        break :blk try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, back_sty, .{ .bin = .{ .a = widened, .b = m } });
                    } else widened;
                    const placed = if (bit_off == 0) masked else blk: {
                        const sh = try self.func.addIconst(self.gpa, self.cur_bb, back_sty, bit_off);
                        break :blk try self.func.appendInst(self.gpa, self.cur_bb, .shl, back_sty, .{ .bin = .{ .a = masked, .b = sh } });
                    };
                    acc = try self.func.appendInst(self.gpa, self.cur_bb, .bit_or, back_sty, .{ .bin = .{ .a = acc, .b = placed } });
                }
                return .{ .scalar = acc };
            }

            const slot_ptr = try self.allocSlotForType(agg_ty);
            const al = agg_ty.abiAlignment(zcu).toByteUnits() orelse 1;
            const flags = memFlagsForAlign(al, false);
            for (elems, 0..) |elem_ref, fi| {
                // Comptime fields occupy zero runtime bytes and report `structFieldOffset == 0`
                // even when their field type has `hasRuntimeBits(zcu) == true` (e.g. `u64` or
                // `*const [N:0]u8`); storing them would clobber offset 0 or overflow small slots.
                if (agg_ty.structFieldIsComptime(fi, zcu)) continue;
                const fty = agg_ty.fieldType(fi, zcu);
                if (!fty.hasRuntimeBits(zcu)) continue;
                const off = agg_ty.structFieldOffset(fi, zcu);
                if (off > std.math.maxInt(i32)) return self.fail("agg_init_off");
                const ev = try self.lowerRef(elem_ref);
                try self.emitStoreVal(slot_ptr, @intCast(off), fty, ev, subFlags(flags, off), false);
            }
            return .{ .mem = .{ .ptr = slot_ptr, .ty = agg_ty } };
        },
        .array => {
            if (!agg_ty.hasRuntimeBits(zcu)) return .void;
            const arr_len: usize = @intCast(agg_ty.arrayLen(zcu));
            const elem_ty = agg_ty.childType(zcu);
            const elem_size = elem_ty.abiSize(zcu);
            const elems: []const Air.Inst.Ref = @ptrCast(self.air.extra.items[payload..][0..arr_len]);
            const slot_ptr = try self.allocSlotForType(agg_ty);
            const al = agg_ty.abiAlignment(zcu).toByteUnits() orelse 1;
            const flags = memFlagsForAlign(al, false);

            // `Air/Legalize.zig` expands x86_64 runtime array `@splat(elem)` into an
            // `.aggregate_init` whose `elems` slice repeats `elem` `arr_len` times.
            // Recognize repeated-ref initializers (e.g. `zestDefaultInit([8192]u8)` or
            // `[291]itemIdCompactData`) and lower via `lowerArraySplatInto` (single `.memset`
            // for uniform/1B fills, or a compact counted loop for large non-uniform elements)
            // instead of emitting `arr_len` unrolled scalar stores.
            if (arr_len > 0) {
                const first = elems[0];
                var all_same_ref = true;
                for (elems[1..]) |e| {
                    if (e != first) {
                        all_same_ref = false;
                        break;
                    }
                }
                if (all_same_ref) {
                    try self.lowerArraySplatInto(slot_ptr, agg_ty, first, flags, self.is_safe_mode);
                    return .{ .mem = .{ .ptr = slot_ptr, .ty = agg_ty } };
                }
                // Distinct interned constants that all share one uniform byte pattern
                // (e.g. `[1024]u8{ 0, 0, ... }` with non-deduplicated refs) also fold to `.memset`
                // on CPU targets (GPU backends do not implement `.memset`).
                if (!self.is_spirv_kernel and arr_len > 16 and elem_size > 0) {
                    var common_byte: ?u8 = null;
                    var all_uniform = true;
                    for (elems) |elem_ref| {
                        const e_ip = elem_ref.toInterned() orelse {
                            all_uniform = false;
                            break;
                        };
                        const eb = self.uniformSplatByte(e_ip, 0, self.is_safe_mode) orelse {
                            all_uniform = false;
                            break;
                        };
                        if (common_byte) |prev| {
                            if (prev != eb) {
                                all_uniform = false;
                                break;
                            }
                        } else {
                            common_byte = eb;
                        }
                    }
                    if (all_uniform) {
                        if (common_byte) |b| {
                            const data_bytes = std.math.mul(u64, arr_len, elem_size) catch return self.fail("arr_init_off");
                            try self.emitFillConstBytes(slot_ptr, b, data_bytes, flags);
                            if (agg_ty.sentinel(zcu)) |sent| {
                                try self.storeInternedConstInto(slot_ptr, data_bytes, sent.toIntern(), flags, self.is_safe_mode);
                            }
                            return .{ .mem = .{ .ptr = slot_ptr, .ty = agg_ty } };
                        }
                    }
                }
            }

            for (elems, 0..) |elem_ref, idx| {
                const off = idx * elem_size;
                if (off > std.math.maxInt(i32)) return self.fail("arr_init_off");
                if (elem_ref.toInterned()) |e_ip| {
                    if (self.mapScalarType(elem_ty) == null and self.isSupportedMemType(elem_ty)) {
                        try self.storeInternedConstInto(slot_ptr, off, e_ip, flags, self.is_safe_mode);
                        continue;
                    }
                }
                const ev = try self.lowerRef(elem_ref);
                try self.emitStoreVal(slot_ptr, @intCast(off), elem_ty, ev, subFlags(flags, off), self.is_safe_mode);
            }
            if (agg_ty.sentinel(zcu)) |sent| {
                const sent_off = arr_len * elem_size;
                try self.storeInternedConstInto(slot_ptr, sent_off, sent.toIntern(), flags, self.is_safe_mode);
            }
            return .{ .mem = .{ .ptr = slot_ptr, .ty = agg_ty } };
        },
        else => return self.fail("agg_init_ty"),
    }
}

/// Emits a compact counted loop storing `elem_val` into `dst_ptr[0..data_bytes)` in steps of
/// `elem_size`, using `subFlags(dst_flags, elem_size)` so alignment, `is_volatile`, and
/// `addr_space` are all preserved accurately across every iteration.
pub fn emitArraySplatLoop(
    self: *LowerCtx,
    dst_ptr: InstId,
    elem_ty: Type,
    elem_size: u64,
    data_bytes: u64,
    elem_val: LoweredVal,
    dst_flags: MemFlags,
    is_safe: bool,
) LowerError!void {
    const loop_bb = try self.func.addBlock(self.gpa);
    const done_bb = try self.func.addBlock(self.gpa);
    const ptr_ty = self.ptrIntTy();
    const zero_idx = try self.func.addIconst(self.gpa, self.cur_bb, ptr_ty, 0);
    const end_off = try self.func.addIconst(self.gpa, self.cur_bb, ptr_ty, data_bytes);
    const step_c = try self.func.addIconst(self.gpa, self.cur_bb, ptr_ty, elem_size);
    _ = try self.func.addJmp(self.gpa, self.cur_bb, loop_bb, &.{zero_idx});

    self.cur_bb = loop_bb;
    const cur_off = try self.func.addBlockParam(self.gpa, loop_bb, ptr_ty);
    const elem_ptr = try self.func.appendInst(self.gpa, loop_bb, .ptr_add, .ptr, .{
        .bin = .{ .a = dst_ptr, .b = cur_off },
    });
    try self.emitStoreVal(elem_ptr, 0, elem_ty, elem_val, subFlags(dst_flags, elem_size), is_safe);
    const next_off = try self.func.appendInst(self.gpa, self.cur_bb, .add, ptr_ty, .{
        .bin = .{ .a = cur_off, .b = step_c },
    });
    const more = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{
        .icmp = .{ .cond = .ult, .a = next_off, .b = end_off },
    });
    _ = try self.func.addBrIf(self.gpa, self.cur_bb, more, loop_bb, &.{next_off}, done_bb, &.{});
    self.cur_bb = done_bb;
}

/// Fills an array stack slot `dst_ptr` of type `arr_ty` with repeated element `elem_ref`
/// (plus any array sentinel at offset `arr_len * elem_size`).
///
/// Shared by AIR `.splat` and `Air/Legalize`-expanded `.aggregate_init` `.array`:
/// - Small arrays (`<= 16` elems and `<= 128B`) emit element-typed stores so `mem2reg`/SROA
///   promotes local accumulators (`[4]f32`, `[4]u32`, `[1..16]u8`) to SSA registers on both
///   CPU and GPU, avoiding wide-chunk store-to-load stalls and avoiding `rep stosb` on tiny
///   runtime byte literals.
/// - Large uniform/1B CPU arrays lower to a single `.memset` (`rep stosb` on x86_64).
/// - Large non-uniform runtime arrays (and large GPU arrays) lower to a compact counted loop.
pub fn lowerArraySplatInto(
    self: *LowerCtx,
    dst_ptr: InstId,
    arr_ty: Type,
    elem_ref: Air.Inst.Ref,
    dst_flags: MemFlags,
    is_safe: bool,
) LowerError!void {
    const zcu = self.zcu;
    const elem_ty = arr_ty.childType(zcu);
    const arr_len = arr_ty.arrayLen(zcu);
    const elem_size = elem_ty.abiSize(zcu);
    const data_bytes = std.math.mul(u64, arr_len, elem_size) catch return self.fail("splat_size_ovf");
    if (self.target.ptr_bits == 32 and data_bytes > std.math.maxInt(u32)) return self.fail("splat_size_ovf");
    const is_small = arr_len <= 16 and data_bytes <= 128;

    payload: {
        if (arr_len == 0 or elem_size == 0 or !elem_ty.hasRuntimeBits(zcu)) break :payload;

        // Step 1: Handle compile-time `undefined` before lowering so Debug/ReleaseSafe always
        // poisons with `0xaa` (even for struct/aggregate elements, never copying an uninitialized
        // temp slot or emitting an 8192-iter byte loop), while unsafe mode stays a zero-cost no-op.
        if (elem_ref.toInterned()) |op_ip| {
            if (Value.fromInterned(op_ip).isUndef(zcu)) {
                if (is_safe) {
                    // Small scalar arrays keep element-typed poison stores so `mem2reg` can
                    // still promote them on CPU and GPU.
                    if (is_small) {
                        if (self.mapScalarType(elem_ty)) |sty| {
                            const poison = try self.emitSafetyPoison(sty);
                            for (0..@intCast(arr_len)) |idx| {
                                const off: u64 = @as(u64, idx) * elem_size;
                                try self.emitStoreVal(dst_ptr, @intCast(off), elem_ty, .{ .scalar = poison }, subFlags(dst_flags, off), false);
                            }
                            break :payload;
                        }
                    }
                    if (!self.is_spirv_kernel or data_bytes <= 64) {
                        try self.emitFillConstBytes(dst_ptr, 0xaa, data_bytes, dst_flags);
                        break :payload;
                    }
                    if (self.mapScalarType(elem_ty)) |sty| {
                        const poison = try self.emitSafetyPoison(sty);
                        try self.emitArraySplatLoop(dst_ptr, elem_ty, elem_size, data_bytes, .{ .scalar = poison }, dst_flags, false);
                        break :payload;
                    }
                    return self.fail("gpu_splat_undef");
                } else if (dst_flags.is_volatile) {
                    if (!self.is_spirv_kernel or data_bytes <= 64) {
                        try self.emitFillConstBytes(dst_ptr, 0, data_bytes, dst_flags);
                        break :payload;
                    }
                    if (self.mapScalarType(elem_ty)) |sty| {
                        const zero_v = if (sty.isFloat())
                            try self.func.addFconst(self.gpa, self.cur_bb, sty, 0)
                        else
                            try self.func.addIconst(self.gpa, self.cur_bb, sty, 0);
                        try self.emitArraySplatLoop(dst_ptr, elem_ty, elem_size, data_bytes, .{ .scalar = zero_v }, dst_flags, false);
                        break :payload;
                    }
                    return self.fail("gpu_splat_undef");
                } else {
                    break :payload;
                }
            }
        }

        // Step 2: Small arrays (`<= 16` elems and `<= 128B`) ALWAYS emit element-typed stores
        // so `mem2reg`/SROA promotes `[4]f32{ 0, ... }`, `[4]u32{ 0, ... }`, and `[1]u8{ c }`
        // cleanly on both CPU and GPU without store-to-load stalls or `rep stosb`.
        if (is_small) {
            if (elem_ref.toInterned()) |op_ip| {
                if (self.mapScalarType(elem_ty) == null and self.isSupportedMemType(elem_ty)) {
                    for (0..@intCast(arr_len)) |idx| {
                        try self.storeInternedConstInto(dst_ptr, @as(u64, idx) * elem_size, op_ip, dst_flags, is_safe);
                    }
                    break :payload;
                }
            }
            const elem_val = try self.lowerRef(elem_ref);
            for (0..@intCast(arr_len)) |idx| {
                const off: u64 = @as(u64, idx) * elem_size;
                try self.emitStoreVal(dst_ptr, @intCast(off), elem_ty, elem_val, subFlags(dst_flags, off), is_safe);
            }
            break :payload;
        }

        // Step 3: Large arrays (`arr_len > 16` or `data_bytes > 128`):
        // Fast path A (CPU only — GPU backends have no `.memset`): uniform-byte compile-time
        // constant -> single `emitFillConstBytes` (`.memset` / `rep stosb`).
        if (!self.is_spirv_kernel) {
            if (elem_ref.toInterned()) |op_ip| {
                if (self.uniformSplatByte(op_ip, 0, is_safe)) |b| {
                    try self.emitFillConstBytes(dst_ptr, b, data_bytes, dst_flags);
                    break :payload;
                }
            }
        }

        // Fast path B: runtime scalar `.undef`, uniform `.iconst`, `+0.0` `.fconst`, or
        // 1-byte scalar (`u8`/`i8`/`bool`) -> single `emitFillConstBytes` / `.memset` (CPU).
        const elem_val = try self.lowerRef(elem_ref);
        if (elem_val == .scalar) {
            const elem_id = elem_val.scalar;
            const elem_inst = self.func.instConst(elem_id);
            if (elem_inst.op == .undef) {
                if (is_safe) {
                    if (!self.is_spirv_kernel) {
                        try self.emitFillConstBytes(dst_ptr, 0xaa, data_bytes, dst_flags);
                        break :payload;
                    }
                } else if (dst_flags.is_volatile) {
                    if (!self.is_spirv_kernel) {
                        try self.emitFillConstBytes(dst_ptr, 0, data_bytes, dst_flags);
                        break :payload;
                    }
                } else {
                    break :payload;
                }
            }
            if (!self.is_spirv_kernel) {
                if (elem_inst.op == .iconst and elem_size >= 1 and elem_size <= 8) {
                    if (uniformBytesOfU64(elem_inst.data.imm64, elem_size)) |b| {
                        try self.emitFillConstBytes(dst_ptr, b, data_bytes, dst_flags);
                        break :payload;
                    }
                }
                if (elem_inst.op == .fconst and elem_inst.data.imm64 == 0 and
                    (elem_inst.ty == .f32 or elem_inst.ty == .f64) and
                    (elem_size == 4 or elem_size == 8))
                {
                    try self.emitFillConstBytes(dst_ptr, 0, data_bytes, dst_flags);
                    break :payload;
                }
                if (elem_size == 1 and elem_inst.op != .undef and (elem_inst.ty == .i8 or elem_inst.ty == .i1)) {
                    const byte_id = if (elem_inst.ty == .i8)
                        elem_id
                    else
                        try self.func.appendInst(self.gpa, self.cur_bb, .zext, .i8, .{ .un = .{ .a = elem_id } });
                    const len_c = try self.func.addIconst(self.gpa, self.cur_bb, self.ptrIntTy(), data_bytes);
                    _ = try self.func.appendInst(self.gpa, self.cur_bb, .memset, .void, .{
                        .mem_op = .{ .dst = dst_ptr, .src_or_byte = byte_id, .len = len_c, .flags = dst_flags },
                    });
                    break :payload;
                }
            }
        }

        // Step 4: General large non-uniform runtime array (or large GPU array): compact
        // counted loop filling `dst_ptr[0..data_bytes)` in steps of `elem_size`.
        try self.emitArraySplatLoop(dst_ptr, elem_ty, elem_size, data_bytes, elem_val, dst_flags, is_safe);
    }

    if (arr_ty.sentinel(zcu)) |sent| {
        if (elem_ty.hasRuntimeBits(zcu)) {
            try self.storeInternedConstInto(dst_ptr, data_bytes, sent.toIntern(), dst_flags, is_safe);
        }
    }
}

pub fn lowerUnionInit(self: *LowerCtx, u_ty: Type, field_idx: u32, init_ref: Air.Inst.Ref) LowerError!LoweredVal {
    const zcu = self.zcu;
    if (u_ty.containerLayout(zcu) == .@"packed") return self.fail("union_init_packed");
    const layout = u_ty.unionGetLayout(zcu);
    const slot_ptr = try self.allocSlotForType(u_ty);
    const al = u_ty.abiAlignment(zcu).toByteUnits() orelse 1;
    const flags = memFlagsForAlign(al, false);

    const init_ty = self.air.typeOf(init_ref, self.ip);
    if (init_ty.hasRuntimeBits(zcu)) {
        const pay_off = layout.payloadOffset();
        if (pay_off > std.math.maxInt(i32)) return self.fail("uinit_pay_off");
        const iv = try self.lowerRef(init_ref);
        try self.emitStoreVal(slot_ptr, @intCast(pay_off), init_ty, iv, subFlags(flags, pay_off), false);
    }

    if (layout.tag_size > 0) {
        // Use `unionTagTypeRuntime` so untagged unions with a Debug/ReleaseSafe safety tag
        // also initialize their runtime tag slot.
        const tag_ty = u_ty.unionTagTypeRuntime(zcu) orelse return self.fail("uinit_notag");
        const tag_val = try self.pt.enumValueFieldIndex(tag_ty, field_idx);
        const tag_off = layout.tagOffset();
        try self.storeInternedConstInto(slot_ptr, tag_off, tag_val.toIntern(), flags, false);
    }

    return .{ .mem = .{ .ptr = slot_ptr, .ty = u_ty } };
}

/// Lower AIR `.memcpy` or `.memmove` to IR `.memcpy`/`.memmove`.
/// Fixed-length `.memcpy` uses `emitCopyBytes` for inline chunked loads/stores;
/// `.memmove` always emits IR `.memmove` so overlapping ranges stay direction-safe.
pub fn lowerMemcopy(self: *LowerCtx, lhs_ref: Air.Inst.Ref, rhs_ref: Air.Inst.Ref, is_memmove: bool) LowerError!void {
    const zcu = self.zcu;
    const ip = self.ip;
    const dst_ty = self.air.typeOf(lhs_ref, ip);
    const src_ty = self.air.typeOf(rhs_ref, ip);
    if (dst_ty.zigTypeTag(zcu) != .pointer) {
        return self.fail(if (is_memmove) "memmove_dst_ptr" else "memcpy_dst_ptr");
    }
    if (src_ty.zigTypeTag(zcu) != .pointer) {
        return self.fail(if (is_memmove) "memmove_src_ptr" else "memcpy_src_ptr");
    }
    const elem_ty: Type = switch (dst_ty.ptrSize(zcu)) {
        .slice => dst_ty.childType(zcu),
        .one => blk: {
            const arr_ty = dst_ty.childType(zcu);
            if (arr_ty.zigTypeTag(zcu) != .array) {
                return self.fail(if (is_memmove) "memmove_dst_ptr" else "memcpy_dst_ptr");
            }
            break :blk arr_ty.childType(zcu);
        },
        else => return self.fail(if (is_memmove) "memmove_dst_ptr" else "memcpy_dst_ptr"),
    };
    const elem_size = elem_ty.abiSize(zcu);
    if (elem_size == 0) return;

    const dst_ptr: InstId, const count_opt: ?InstId, const const_count: ?u64 = switch (dst_ty.ptrSize(zcu)) {
        .slice => blk: {
            const sl = try self.lowerRef(lhs_ref);
            if (sl != .slice) return self.fail(if (is_memmove) "memmove_dst_sl" else "memcpy_dst_sl");
            break :blk .{ sl.slice.ptr, sl.slice.len, null };
        },
        .one => .{ try self.lowerScalarRef(lhs_ref), null, dst_ty.childType(zcu).arrayLen(zcu) },
        else => unreachable,
    };
    const src_ptr: InstId = switch (src_ty.ptrSize(zcu)) {
        .slice => blk: {
            const sl = try self.lowerRef(rhs_ref);
            if (sl != .slice) return self.fail(if (is_memmove) "memmove_src_sl" else "memcpy_src_sl");
            break :blk sl.slice.ptr;
        },
        else => try self.lowerScalarRef(rhs_ref),
    };

    const dst_flags = try self.memFlagsForPtr(dst_ty);
    const src_flags = try self.memFlagsForPtr(src_ty);
    if (dst_flags.is_atomic or src_flags.is_atomic) {
        return self.fail(if (is_memmove) "memmove_atomic" else "memcpy_atomic");
    }
    const op: ir.Opcode = if (is_memmove) .memmove else .memcpy;
    const flags = memFlagsForAlign(@min(dst_flags.alignment(), src_flags.alignment()), dst_flags.is_volatile or src_flags.is_volatile);
    if (const_count) |n| {
        const total = std.math.mul(u64, n, elem_size) catch {
            return self.fail(if (is_memmove) "memmove_const_ovf" else "memcpy_const_ovf");
        };
        if (total == 0) return;
        if (self.target.ptr_bits == 32 and total > std.math.maxInt(u32)) {
            return self.fail(if (is_memmove) "memmove_len32" else "memcpy_len32");
        }
        if (!is_memmove) {
            try self.emitCopyBytes(dst_ptr, src_ptr, total, dst_flags, src_flags);
            return;
        }
        const len_c = try self.func.addIconst(self.gpa, self.cur_bb, self.ptrIntTy(), total);
        _ = try self.func.appendInst(self.gpa, self.cur_bb, op, .void, .{
            .mem_op = .{
                .dst = dst_ptr,
                .src_or_byte = src_ptr,
                .len = len_c,
                .flags = flags,
            },
        });
        return;
    }
    const byte_len = try self.emitScaledIndex(count_opt.?, elem_size);
    _ = try self.func.appendInst(self.gpa, self.cur_bb, op, .void, .{
        .mem_op = .{
            .dst = dst_ptr,
            .src_or_byte = src_ptr,
            .len = byte_len,
            .flags = flags,
        },
    });
}

pub fn lowerMemset(self: *LowerCtx, lhs_ref: Air.Inst.Ref, rhs_ref: Air.Inst.Ref, is_safe: bool) LowerError!void {
    const zcu = self.zcu;
    const ip = self.ip;
    const dst_ty = self.air.typeOf(lhs_ref, ip);
    const elem_ty = self.air.typeOf(rhs_ref, ip);
    const elem_size = elem_ty.abiSize(zcu);
    if (elem_size == 0) return;

    const is_undef = if (rhs_ref.toInterned()) |rip| Value.fromInterned(rip).isUndef(zcu) else false;
    if (is_undef and !is_safe) return;

    const dst_ptr: InstId, const count_opt: ?InstId, const const_count: ?u64 = switch (dst_ty.ptrSize(zcu)) {
        .slice => blk: {
            const sl = try self.lowerRef(lhs_ref);
            if (sl != .slice) return self.fail("memset_dst_sl");
            break :blk .{ sl.slice.ptr, sl.slice.len, null };
        },
        .one => .{ try self.lowerScalarRef(lhs_ref), null, dst_ty.childType(zcu).arrayLen(zcu) },
        else => return self.fail("memset_dst_ptr"),
    };
    const dst_flags = try self.memFlagsForPtr(dst_ty);

    if (is_undef and is_safe) {
        if (const_count) |n| {
            const total = std.math.mul(u64, n, elem_size) catch return self.fail("memset_ovf");
            try self.emitFillConstBytes(dst_ptr, 0xaa, total, dst_flags);
            return;
        }
        const byte_len = try self.emitScaledIndex(count_opt.?, elem_size);
        const poison = try self.func.addIconst(self.gpa, self.cur_bb, .i8, 0xaa);
        _ = try self.func.appendInst(self.gpa, self.cur_bb, .memset, .void, .{
            .mem_op = .{ .dst = dst_ptr, .src_or_byte = poison, .len = byte_len, .flags = dst_flags },
        });
        return;
    }

    if (elem_size == 1) {
        const raw_byte = try self.lowerScalarRef(rhs_ref);
        const byte_val = if (self.func.instConst(raw_byte).ty == .i8)
            raw_byte
        else if (self.func.instConst(raw_byte).ty == .i1)
            try self.func.appendInst(self.gpa, self.cur_bb, .zext, .i8, .{ .un = .{ .a = raw_byte } })
        else
            return self.fail("memset_byte_ty");
        const len_id = if (const_count) |n|
            try self.func.addIconst(self.gpa, self.cur_bb, self.ptrIntTy(), n)
        else
            count_opt.?;
        _ = try self.func.appendInst(self.gpa, self.cur_bb, .memset, .void, .{
            .mem_op = .{ .dst = dst_ptr, .src_or_byte = byte_val, .len = len_id, .flags = dst_flags },
        });
        return;
    }

    // Multi-byte element memset: emit a small counted loop storing `elem_val`!
    const elem_val = try self.lowerRef(rhs_ref);
    const total_count = if (const_count) |n|
        try self.func.addIconst(self.gpa, self.cur_bb, self.ptrIntTy(), n)
    else
        count_opt.?;
    const zero = try self.func.addIconst(self.gpa, self.cur_bb, self.ptrIntTy(), 0);
    const one = try self.func.addIconst(self.gpa, self.cur_bb, self.ptrIntTy(), 1);
    const hdr_bb = try self.func.addBlock(self.gpa);
    const body_bb = try self.func.addBlock(self.gpa);
    const exit_bb = try self.func.addBlock(self.gpa);
    const idx_p = try self.func.addBlockParam(self.gpa, hdr_bb, self.ptrIntTy());

    _ = try self.func.addJmp(self.gpa, self.cur_bb, hdr_bb, &.{zero});

    self.cur_bb = hdr_bb;
    const cond = try self.func.appendInst(self.gpa, hdr_bb, .icmp, .i1, .{
        .icmp = .{ .cond = .ult, .a = idx_p, .b = total_count },
    });
    _ = try self.func.addBrIf(self.gpa, hdr_bb, cond, body_bb, &.{}, exit_bb, &.{});

    self.cur_bb = body_bb;
    const scaled = try self.emitScaledIndex(idx_p, elem_size);
    const ep = try self.func.appendInst(self.gpa, body_bb, .ptr_add, .ptr, .{
        .bin = .{ .a = dst_ptr, .b = scaled },
    });
    const stride_align: u64 = @as(u64, 1) << @intCast(@ctz(elem_size));
    try self.emitStoreVal(ep, 0, elem_ty, elem_val, memFlagsForAlign(@min(dst_flags.alignment(), stride_align), dst_flags.is_volatile), is_safe);
    const next_idx = try self.func.appendInst(self.gpa, body_bb, .add, self.ptrIntTy(), .{
        .bin = .{ .a = idx_p, .b = one },
    });
    _ = try self.func.addJmp(self.gpa, body_bb, hdr_bb, &.{next_idx});

    self.cur_bb = exit_bb;
}

