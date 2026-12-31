//! Integer/float cast, bitcast, 128-bit/wide arithmetic, division/modulo, overflow/saturating
//! arithmetic, vector shift, and AArch64 soft-float lowering for AIR -> ZestSSA.
//!
//! Extracted from `lower_air.zig` and re-attached to `LowerCtx` via method aliases.

const std = @import("std");
const assert = std.debug.assert;

const Air = @import("../../Air.zig");
const InternPool = @import("../../InternPool.zig");
const Type = @import("../../Type.zig");
const Value = @import("../../Value.zig");

const ir = @import("../ir.zig");
const lower_air = @import("../lower_air.zig");

const InstId = ir.InstId;
const ScalarType = ir.ScalarType;
const ICmpCond = ir.ICmpCond;
const FCmpCond = ir.FCmpCond;
const MemFlags = ir.MemFlags;

const LowerError = lower_air.LowerError;
const LoweredVal = lower_air.LoweredVal;
const LowerCtx = lower_air.LowerCtx;
const memFlagsForAlign = LowerCtx.memFlagsForAlign;
const subFlags = LowerCtx.subFlags;

pub fn lowerIntCastOrTrunc(self: *LowerCtx, src_ty: Type, dst_ty: Type, op_ref: Air.Inst.Ref) LowerError!LoweredVal {
    const zcu = self.zcu;
    // Vector-to-vector integer cast / truncate (e.g., `@Vector(8, u16) -> @Vector(8, u8)`).
    // Lower lane-by-lane through stack slots so SROA eliminates the temporary when non-escaping
    // and non-128-bit result vectors (like `@Vector(8, u8)`) stay supported.
    if (src_ty.isVector(zcu) and dst_ty.isVector(zcu)) {
        const len = src_ty.vectorLen(zcu);
        if (len == 0 or len > 64 or len != dst_ty.vectorLen(zcu)) return self.fail("icast_vec_len");
        if (self.isBoolOrU1Vec(src_ty)) |blen| {
            const src_val = try self.lowerRef(op_ref);
            const bits = try self.vecBoolToBits(src_val, blen);
            if (self.isBoolOrU1Vec(dst_ty) != null) {
                return .{ .vec_bits = .{ .bits = bits, .len = blen } };
            }
            if (self.packedIntVecInfo(dst_ty)) |pv| {
                const dst_ptr = try self.allocSlotForType(dst_ty);
                const dst_align = dst_ty.abiAlignment(zcu).toByteUnits() orelse 1;
                const one64 = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 1);
                var acc = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 0);
                for (0..len) |i| {
                    const shifted = if (i == 0) bits else blk: {
                        const sh = try self.func.addIconst(self.gpa, self.cur_bb, .i64, i);
                        break :blk try self.func.appendInst(self.gpa, self.cur_bb, .shr_u, .i64, .{ .bin = .{ .a = bits, .b = sh } });
                    };
                    const bit = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, .i64, .{ .bin = .{ .a = shifted, .b = one64 } });
                    const bit_off: u64 = @as(u64, i) * pv.elem_bits;
                    const placed = if (bit_off == 0) bit else blk: {
                        const sh = try self.func.addIconst(self.gpa, self.cur_bb, .i64, bit_off);
                        break :blk try self.func.appendInst(self.gpa, self.cur_bb, .shl, .i64, .{ .bin = .{ .a = bit, .b = sh } });
                    };
                    acc = try self.func.appendInst(self.gpa, self.cur_bb, .bit_or, .i64, .{ .bin = .{ .a = acc, .b = placed } });
                }
                const out_val = if (pv.store_sty == .i64) acc else try self.func.appendInst(self.gpa, self.cur_bb, .trunc, pv.store_sty, .{ .un = .{ .a = acc } });
                _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
                    .store = .{ .ptr = dst_ptr, .val = out_val, .off = 0, .flags = memFlagsForAlign(dst_align, false) },
                });
                return .{ .mem = .{ .ptr = dst_ptr, .ty = dst_ty } };
            }
            const dst_elem_ty = dst_ty.childType(zcu);
            const dst_elem_sty = self.mapScalarType(dst_elem_ty) orelse return self.fail("icast_vec_dst");
            if (!dst_elem_sty.isInt() or dst_elem_sty == .i1) return self.fail("icast_vec_dst");
            const dst_elem_size = dst_elem_ty.abiSize(zcu);
            if (dst_elem_size == 0 or dst_elem_size * 8 != dst_elem_ty.bitSize(zcu) or dst_elem_size * len > dst_ty.abiSize(zcu)) return self.fail("icast_vec_stride");
            const dst_ptr = try self.allocSlotForType(dst_ty);
            const dst_align = dst_ty.abiAlignment(zcu).toByteUnits() orelse 1;
            const base_flags = memFlagsForAlign(dst_align, false);
            const one64 = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 1);
            for (0..len) |i| {
                const shifted = if (i == 0) bits else blk: {
                    const sh = try self.func.addIconst(self.gpa, self.cur_bb, .i64, i);
                    break :blk try self.func.appendInst(self.gpa, self.cur_bb, .shr_u, .i64, .{ .bin = .{ .a = bits, .b = sh } });
                };
                const bit = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, .i64, .{ .bin = .{ .a = shifted, .b = one64 } });
                const val_s = if (dst_elem_sty == .i64) bit else try self.func.appendInst(self.gpa, self.cur_bb, .trunc, dst_elem_sty, .{ .un = .{ .a = bit } });
                const off: u64 = @as(u64, i) * dst_elem_size;
                _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
                    .store = .{ .ptr = dst_ptr, .val = val_s, .off = @intCast(off), .flags = subFlags(base_flags, off) },
                });
            }
            if (self.mapScalarType(dst_ty) == null) {
                return .{ .mem = .{ .ptr = dst_ptr, .ty = dst_ty } };
            }
            return self.emitLoadVal(dst_ptr, 0, dst_ty, base_flags);
        }
        const src_elem_ty = src_ty.childType(zcu);
        const dst_elem_ty = dst_ty.childType(zcu);
        const src_elem_sty = self.mapScalarType(src_elem_ty) orelse return self.fail("icast_vec_src");
        const dst_elem_sty = self.mapScalarType(dst_elem_ty) orelse return self.fail("icast_vec_dst");
        if (!src_elem_sty.isInt() or !dst_elem_sty.isInt()) return self.fail("icast_vec_nonint");
        if (src_elem_sty == .i1 or dst_elem_sty == .i1) return self.fail("icast_vec_i1");
        const src_pv = self.packedIntVecInfo(src_ty);
        const src_elem_size = src_elem_ty.abiSize(zcu);
        if (src_pv == null and (src_elem_size == 0 or src_elem_size * 8 != src_elem_ty.bitSize(zcu) or src_elem_size * len > src_ty.abiSize(zcu))) return self.fail("icast_vec_stride");

        const dst_pv = self.packedIntVecInfo(dst_ty);
        const dst_elem_size = dst_elem_ty.abiSize(zcu);
        if (dst_pv == null and (dst_elem_size == 0 or dst_elem_size * 8 != dst_elem_ty.bitSize(zcu) or dst_elem_size * len > dst_ty.abiSize(zcu))) return self.fail("icast_vec_stride");

        const src_val = try self.lowerRef(op_ref);
        const src_ptr = try self.ensureMemPtr(src_val, src_ty);
        const src_elem_align = src_elem_ty.abiAlignment(zcu).toByteUnits() orelse 1;
        const src_align = @min(src_ty.abiAlignment(zcu).toByteUnits() orelse 1, src_elem_align);
        const src_bits = src_elem_sty.bitSize(self.target);
        const dst_bits = dst_elem_sty.bitSize(self.target);
        const src_signed = self.isSignedIntType(src_elem_ty);

        // If the source vector is bit-packed, load the backing integer once and unpack per lane.
        const src_packed64: InstId, const src_packed_mask_c: InstId = if (src_pv) |spv| blk: {
            const raw = try self.func.appendInst(self.gpa, self.cur_bb, .load, spv.store_sty, .{
                .load = .{ .ptr = src_ptr, .off = 0, .flags = memFlagsForAlign(src_ty.abiAlignment(zcu).toByteUnits() orelse 1, false) },
            });
            const raw64 = if (spv.store_sty == .i64) raw else try self.func.appendInst(self.gpa, self.cur_bb, .zext, .i64, .{ .un = .{ .a = raw } });
            const smask: u64 = (@as(u64, 1) << @intCast(spv.elem_bits)) - 1;
            const smask_c = try self.func.addIconst(self.gpa, self.cur_bb, .i64, smask);
            break :blk .{ raw64, smask_c };
        } else .{ .none, .none };

        if (dst_pv) |pv| {
            const dst_ptr = try self.allocSlotForType(dst_ty);
            const dst_align = dst_ty.abiAlignment(zcu).toByteUnits() orelse 1;
            const lane_mask: u64 = (@as(u64, 1) << @intCast(pv.elem_bits)) - 1;
            const mask_c = try self.func.addIconst(self.gpa, self.cur_bb, .i64, lane_mask);
            var acc = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 0);
            const src_elem_bytes: i32 = @intCast(src_elem_size);
            for (0..len) |i| {
                const a64: InstId = if (src_pv) |spv| blk: {
                    const bit_off: u64 = @as(u64, i) * spv.elem_bits;
                    const shifted = if (bit_off == 0) src_packed64 else shblk: {
                        const sh = try self.func.addIconst(self.gpa, self.cur_bb, .i64, bit_off);
                        break :shblk try self.func.appendInst(self.gpa, self.cur_bb, .shr_u, .i64, .{ .bin = .{ .a = src_packed64, .b = sh } });
                    };
                    break :blk try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, .i64, .{ .bin = .{ .a = shifted, .b = src_packed_mask_c } });
                } else blk: {
                    const idx: i32 = @intCast(i);
                    const raw_elem = try self.emitLoadVal(src_ptr, idx * src_elem_bytes, src_elem_ty, memFlagsForAlign(src_align, false));
                    const raw_id = if (raw_elem == .scalar) raw_elem.scalar else return self.fail("icast_vec_load");
                    const a = try self.canonOddIfNeeded(raw_id, src_elem_ty, src_elem_sty);
                    break :blk if (src_elem_sty == .i64) a else try self.func.appendInst(self.gpa, self.cur_bb, if (src_signed) .sext else .zext, .i64, .{ .un = .{ .a = a } });
                };
                const masked = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, .i64, .{ .bin = .{ .a = a64, .b = mask_c } });
                const bit_off: u64 = @as(u64, i) * pv.elem_bits;
                const placed = if (bit_off == 0) masked else blk: {
                    const sh = try self.func.addIconst(self.gpa, self.cur_bb, .i64, bit_off);
                    break :blk try self.func.appendInst(self.gpa, self.cur_bb, .shl, .i64, .{ .bin = .{ .a = masked, .b = sh } });
                };
                acc = try self.func.appendInst(self.gpa, self.cur_bb, .bit_or, .i64, .{ .bin = .{ .a = acc, .b = placed } });
            }
            const out_val = if (pv.store_sty == .i64) acc else try self.func.appendInst(self.gpa, self.cur_bb, .trunc, pv.store_sty, .{ .un = .{ .a = acc } });
            _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
                .store = .{ .ptr = dst_ptr, .val = out_val, .off = 0, .flags = memFlagsForAlign(dst_align, false) },
            });
            return .{ .mem = .{ .ptr = dst_ptr, .ty = dst_ty } };
        }

        const dst_elem_align = dst_elem_ty.abiAlignment(zcu).toByteUnits() orelse 1;
        const dst_align = @max(dst_ty.abiAlignment(zcu).toByteUnits() orelse 1, dst_elem_align);
        const dst_size = dst_ty.abiSize(zcu);
        const dst_slot = try self.func.addSlot(self.gpa, .{ .size = @intCast(dst_size), .alignment = @intCast(dst_align) });
        const dst_ptr = try self.func.appendInst(self.gpa, self.cur_bb, .stack_addr, .ptr, .{
            .slot_off = .{ .slot = dst_slot, .off = 0 },
        });
        const src_elem_bytes: i32 = @intCast(src_elem_size);
        const dst_elem_bytes: i32 = @intCast(dst_elem_size);
        for (0..len) |i| {
            const idx: i32 = @intCast(i);
            const a: InstId = if (src_pv) |spv| blk: {
                const bit_off: u64 = @as(u64, i) * spv.elem_bits;
                const shifted = if (bit_off == 0) src_packed64 else shblk: {
                    const sh = try self.func.addIconst(self.gpa, self.cur_bb, .i64, bit_off);
                    break :shblk try self.func.appendInst(self.gpa, self.cur_bb, .shr_u, .i64, .{ .bin = .{ .a = src_packed64, .b = sh } });
                };
                const lane64 = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, .i64, .{ .bin = .{ .a = shifted, .b = src_packed_mask_c } });
                break :blk if (src_elem_sty == .i64) lane64 else try self.func.appendInst(self.gpa, self.cur_bb, .trunc, src_elem_sty, .{ .un = .{ .a = lane64 } });
            } else blk: {
                const raw_elem = try self.emitLoadVal(src_ptr, idx * src_elem_bytes, src_elem_ty, memFlagsForAlign(src_align, false));
                const raw_id = if (raw_elem == .scalar) raw_elem.scalar else return self.fail("icast_vec_load");
                break :blk try self.canonOddIfNeeded(raw_id, src_elem_ty, src_elem_sty);
            };
            var res = if (src_bits == dst_bits)
                a
            else if (src_bits < dst_bits) blk: {
                const op: ir.Opcode = if (src_signed) .sext else .zext;
                break :blk try self.func.appendInst(self.gpa, self.cur_bb, op, dst_elem_sty, .{ .un = .{ .a = a } });
            } else try self.func.appendInst(self.gpa, self.cur_bb, .trunc, dst_elem_sty, .{ .un = .{ .a = a } });
            res = try self.canonOddIfNeeded(res, dst_elem_ty, dst_elem_sty);
            try self.emitStoreVal(dst_ptr, idx * dst_elem_bytes, dst_elem_ty, .{ .scalar = res }, memFlagsForAlign(dst_elem_align, false), false);
        }
        if (self.mapScalarType(dst_ty) == null) {
            return .{ .mem = .{ .ptr = dst_ptr, .ty = dst_ty } };
        }
        return self.emitLoadVal(dst_ptr, 0, dst_ty, memFlagsForAlign(dst_align, false));
    }

    // 128-bit / 96-bit conversions
    const src_pair_bits = self.pairIntBits(src_ty);
    const dst_pair_bits = self.pairIntBits(dst_ty);
    const src_128 = src_pair_bits != null;
    const dst_128 = dst_pair_bits != null;
    if (src_128 and dst_128) {
        if (dst_pair_bits.? < 128) {
            const p = try self.lowerPair128Ref(op_ref);
            const hi = try self.canonPairHi(p.hi, dst_pair_bits.?, self.isSignedIntType(dst_ty));
            return .{ .pair128 = .{ .lo = p.lo, .hi = hi } };
        }
        return self.lowerRef(op_ref);
    }
    if (src_128) {
        const p = try self.lowerPair128Ref(op_ref);
        const dst_sty = self.mapScalarType(dst_ty) orelse return self.fail("trunc128_dst");
        if (!dst_sty.isInt()) return self.fail("trunc128_nonint");
        var res = if (dst_sty == .i64)
            p.lo
        else
            try self.func.appendInst(self.gpa, self.cur_bb, .trunc, dst_sty, .{ .un = .{ .a = p.lo } });
        res = try self.canonOddIfNeeded(res, dst_ty, dst_sty);
        return .{ .scalar = res };
    }
    if (dst_128) {
        const src_sty = self.mapScalarType(src_ty) orelse return self.fail("widen128_src");
        if (!src_sty.isInt()) return self.fail("widen128_nonint");
        const raw_a = try self.lowerScalarRef(op_ref);
        const a = try self.canonOddIfNeeded(raw_a, src_ty, src_sty);
        const signed = self.isSignedIntType(src_ty);
        const lo = if (src_sty == .i64)
            a
        else
            try self.func.appendInst(self.gpa, self.cur_bb, if (signed) .sext else .zext, .i64, .{ .un = .{ .a = a } });
        const hi = if (signed) blk: {
            const c63 = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 63);
            break :blk try self.func.appendInst(self.gpa, self.cur_bb, .shr_s, .i64, .{ .bin = .{ .a = lo, .b = c63 } });
        } else try self.func.addIconst(self.gpa, self.cur_bb, .i64, 0);
        return .{ .pair128 = .{ .lo = lo, .hi = hi } };
    }

    const src_sty = self.mapScalarType(src_ty) orelse return self.fail("icast_src");
    const dst_sty = self.mapScalarType(dst_ty) orelse return self.fail("icast_dst");
    if (!src_sty.isInt() or !dst_sty.isInt()) return self.fail("icast_nonint");
    const raw_a = try self.lowerScalarRef(op_ref);
    const a = try self.canonOddIfNeeded(raw_a, src_ty, src_sty);
    const src_bits = src_sty.bitSize(self.target);
    const dst_bits = dst_sty.bitSize(self.target);
    var res = if (src_bits == dst_bits)
        a
    else if (src_bits < dst_bits) blk: {
        const op: ir.Opcode = if (self.isSignedIntType(src_ty)) .sext else .zext;
        break :blk try self.func.appendInst(self.gpa, self.cur_bb, op, dst_sty, .{ .un = .{ .a = a } });
    } else try self.func.appendInst(self.gpa, self.cur_bb, .trunc, dst_sty, .{ .un = .{ .a = a } });
    res = try self.canonOddIfNeeded(res, dst_ty, dst_sty);
    return .{ .scalar = res };
}

pub fn lowerBitCast(self: *LowerCtx, src_ty: Type, dst_ty: Type, op_ref: Air.Inst.Ref) LowerError!LoweredVal {
    const zcu = self.zcu;
    if (!dst_ty.hasRuntimeBits(zcu)) return .void;

    const src_sty_opt = self.mapScalarType(src_ty);
    const dst_sty_opt = self.mapScalarType(dst_ty);
    if (src_sty_opt != null and dst_sty_opt != null) {
        const src_sty = src_sty_opt.?;
        const dst_sty = dst_sty_opt.?;
        const a = try self.lowerScalarRef(op_ref);
        if (src_sty == dst_sty) {
            const res = if (dst_sty.isInt()) try self.canonOddIfNeeded(a, dst_ty, dst_sty) else a;
            return .{ .scalar = res };
        } else if (src_sty == .ptr and dst_sty.isInt() and dst_sty.bitSize(self.target) == self.target.ptr_bits) {
            const id = try self.func.appendInst(self.gpa, self.cur_bb, .ptr_to_int, dst_sty, .{ .un = .{ .a = a } });
            return .{ .scalar = id };
        } else if (src_sty.isInt() and dst_sty == .ptr and src_sty.bitSize(self.target) == self.target.ptr_bits) {
            const id = try self.func.appendInst(self.gpa, self.cur_bb, .int_to_ptr, .ptr, .{ .un = .{ .a = a } });
            return .{ .scalar = id };
        } else if (src_sty == .i8 and dst_sty == .i1 and
            src_ty.bitSize(zcu) == 1 and dst_ty.bitSize(zcu) == 1)
        {
            // Signed `i1` (`.i8` sign-extended) -> unsigned `u1`/`bool`/`enum(u1)`/1b packed (`.i1`):
            // truncate directly to bit 0 so upper sign bits never leak into `.i1`.
            const id = try self.func.appendInst(self.gpa, self.cur_bb, .trunc, .i1, .{ .un = .{ .a = a } });
            return .{ .scalar = id };
        } else if (src_sty == .i1 and dst_sty == .i8 and
            src_ty.bitSize(zcu) == 1 and dst_ty.bitSize(zcu) == 1)
        {
            // Unsigned `u1`/`bool`/`enum(u1)`/1b packed (`.i1`) -> signed `i1` (`.i8` sign-extended):
            // zero-extend to `.i8` and canonicalize via `(x << 7) >>s 7` without a stack slot.
            const ext = try self.func.appendInst(self.gpa, self.cur_bb, .zext, .i8, .{ .un = .{ .a = a } });
            return .{ .scalar = try self.canonOddIfNeeded(ext, dst_ty, .i8) };
        } else if (src_sty != .ptr and dst_sty != .ptr and
            src_sty.bitSize(self.target) == dst_sty.bitSize(self.target))
        {
            const id = try self.func.appendInst(self.gpa, self.cur_bb, .bitcast, dst_sty, .{ .un = .{ .a = a } });
            return .{ .scalar = id };
        }
    }

    // `@as(u16/u32, @bitCast(bool_vec16/32))` from `cmp_vector` -> `vmovemask`!
    // Bitcast `@Vector(N, bool)` / `@Vector(N, u1)` <-> `@Vector(N, u1)` / `@Vector(N, bool)` or `uN`.
    if (self.isBoolOrU1Vec(src_ty)) |src_blen| {
        const src_val = try self.lowerRef(op_ref);
        if (self.isBoolOrU1Vec(dst_ty)) |dst_blen| {
            if (src_blen == dst_blen) {
                const bits = try self.vecBoolToBits(src_val, src_blen);
                return .{ .vec_bits = .{ .bits = bits, .len = dst_blen } };
            }
        }
        if (dst_ty.zigTypeTag(zcu) == .int and dst_ty.intInfo(zcu).bits == src_blen) {
            if (src_val == .vec_mask and src_val.vec_mask.len == src_blen) {
                var bits = try vecMaskToBitmask(self, src_val.vec_mask);
                const dst_sty = self.mapScalarType(dst_ty) orelse return self.fail("bitcast_ty");
                if (dst_sty != .i32) {
                    bits = try self.func.appendInst(self.gpa, self.cur_bb, .trunc, dst_sty, .{
                        .un = .{ .a = bits },
                    });
                }
                return .{ .scalar = try self.canonOddIfNeeded(bits, dst_ty, dst_sty) };
            }
            if (src_val == .vec_bits) {
                const dst_sty = self.mapScalarType(dst_ty) orelse return self.fail("bitcast_ty");
                var bits = src_val.vec_bits.bits;
                if (dst_sty != .i64) {
                    bits = try self.func.appendInst(self.gpa, self.cur_bb, .trunc, dst_sty, .{
                        .un = .{ .a = bits },
                    });
                }
                return .{ .scalar = try self.canonOddIfNeeded(bits, dst_ty, dst_sty) };
            }
        }
    }

    // General same-ABI-size bitcast via stack slot (M5 SROA eliminates the slot when non-escaping!).
    // Supported non-bool SIMD vectors (`mapVectorType != null`) have identical memory layout to `[N]T`.
    const src_size = src_ty.abiSize(zcu);
    const dst_size = dst_ty.abiSize(zcu);
    const max_alloc = self.maxStackAllocSize();
    const src_vec_ok = !src_ty.isVector(zcu) or self.mapVectorType(src_ty) != null or self.wideIntVecInfo(src_ty) != null or self.packedIntVecInfo(src_ty) != null;
    const dst_vec_ok = !dst_ty.isVector(zcu) or self.mapVectorType(dst_ty) != null or self.wideIntVecInfo(dst_ty) != null or self.packedIntVecInfo(dst_ty) != null;
    if (src_size == dst_size and src_size > 0 and src_size <= max_alloc and src_vec_ok and dst_vec_ok) {
        const src_val = try self.lowerRef(op_ref);
        const ptr = try self.ensureMemPtr(src_val, src_ty);
        const al = @min(src_ty.abiAlignment(zcu).toByteUnits() orelse 1, dst_ty.abiAlignment(zcu).toByteUnits() orelse 1);
        const loaded = try self.emitLoadVal(ptr, 0, dst_ty, memFlagsForAlign(al, false));
        if (loaded == .scalar) {
            if (self.mapScalarType(dst_ty)) |dst_sty| {
                if (dst_sty.isInt()) {
                    return .{ .scalar = try self.canonOddIfNeeded(loaded.scalar, dst_ty, dst_sty) };
                }
            }
        }
        return loaded;
    }

    // Same-bit-width bitcast where `abiSize` differs due to ABI rounding on non-power-of-two
    // byte-sized types (e.g. `[3]u8` <-> `u24`, `[5]u8` <-> `u40`, `[3]u32` <-> `u96`/`i96`,
    // `[10]u8` <-> `f80`). On little-endian targets, copy through a zero-padded slot of size
    // `@max(src_size, dst_size)` so trailing padding bytes are never read out of bounds or
    // leaked into upper bits.
    if (self.target.endian == .little and src_size != dst_size and
        src_size > 0 and dst_size > 0 and src_size <= max_alloc and dst_size <= max_alloc and
        src_vec_ok and dst_vec_ok and
        self.canBitCastMemType(src_ty) and self.canBitCastMemType(dst_ty) and
        src_ty.bitSize(zcu) == dst_ty.bitSize(zcu))
    {
        const src_align = src_ty.abiAlignment(zcu).toByteUnits() orelse 1;
        const dst_align = dst_ty.abiAlignment(zcu).toByteUnits() orelse 1;
        const slot_align = @max(src_align, dst_align);
        const max_align: u64 = if (self.isAarch64()) 32768 else 64;
        if (slot_align > max_align) return self.fail("slot_align_gt16");

        const slot_size = @max(src_size, dst_size);
        const slot_ptr = try self.allocTempSlot(slot_size, slot_align);
        const slot_flags = memFlagsForAlign(slot_align, false);
        if (dst_size > src_size) {
            try self.emitFillConstBytes(slot_ptr, 0, slot_size, slot_flags);
        }
        const src_val = try self.lowerRef(op_ref);
        try self.emitStoreVal(slot_ptr, 0, src_ty, src_val, slot_flags, false);
        const loaded = try self.emitLoadVal(slot_ptr, 0, dst_ty, slot_flags);
        if (loaded == .scalar) {
            if (self.mapScalarType(dst_ty)) |dst_sty| {
                if (dst_sty.isInt()) {
                    return .{ .scalar = try self.canonOddIfNeeded(loaded.scalar, dst_ty, dst_sty) };
                }
            }
        }
        return loaded;
    }

    return self.fail("bitcast_ty");
}

pub fn canBitCastMemType(self: *const LowerCtx, ty: Type) bool {
    return self.is128Int(ty) or self.isA64F128(ty) or self.isA64F80(ty) or self.isScalarF16(ty) or
        self.mapScalarType(ty) != null or self.isSupportedMemType(ty) or self.wideIntVecInfo(ty) != null or self.packedIntVecInfo(ty) != null;
}

pub fn lowerArith128(self: *LowerCtx, tag: Air.Inst.Tag, lhs_ty: Type, lhs_ref: Air.Inst.Ref, rhs_ref: Air.Inst.Ref) LowerError!LoweredVal {
    const a = try self.lowerPair128Ref(lhs_ref);
    const b = try self.lowerPair128Ref(rhs_ref);
    const pair_bits = self.pairIntBits(lhs_ty) orelse 128;
    const signed = self.isSignedIntType(lhs_ty);
    switch (tag) {
        .add, .add_wrap, .add_optimized => {
            const lo = try self.func.appendInst(self.gpa, self.cur_bb, .add, .i64, .{ .bin = .{ .a = a.lo, .b = b.lo } });
            const carry1 = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{
                .icmp = .{ .cond = .ult, .a = lo, .b = a.lo },
            });
            const carry = try self.func.appendInst(self.gpa, self.cur_bb, .zext, .i64, .{ .un = .{ .a = carry1 } });
            const hi0 = try self.func.appendInst(self.gpa, self.cur_bb, .add, .i64, .{ .bin = .{ .a = a.hi, .b = b.hi } });
            const raw_hi = try self.func.appendInst(self.gpa, self.cur_bb, .add, .i64, .{ .bin = .{ .a = hi0, .b = carry } });
            const hi = try self.canonPairHi(raw_hi, pair_bits, signed);
            return .{ .pair128 = .{ .lo = lo, .hi = hi } };
        },
        .sub, .sub_wrap, .sub_optimized => {
            const borrow1 = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{
                .icmp = .{ .cond = .ult, .a = a.lo, .b = b.lo },
            });
            const borrow = try self.func.appendInst(self.gpa, self.cur_bb, .zext, .i64, .{ .un = .{ .a = borrow1 } });
            const lo = try self.func.appendInst(self.gpa, self.cur_bb, .sub, .i64, .{ .bin = .{ .a = a.lo, .b = b.lo } });
            const hi0 = try self.func.appendInst(self.gpa, self.cur_bb, .sub, .i64, .{ .bin = .{ .a = a.hi, .b = b.hi } });
            const raw_hi = try self.func.appendInst(self.gpa, self.cur_bb, .sub, .i64, .{ .bin = .{ .a = hi0, .b = borrow } });
            const hi = try self.canonPairHi(raw_hi, pair_bits, signed);
            return .{ .pair128 = .{ .lo = lo, .hi = hi } };
        },
        .mul, .mul_wrap, .mul_optimized => {
            // lo = a.lo * b.lo
            // hi = mul_hi_u(a.lo, b.lo) + a.lo * b.hi + a.hi * b.lo
            // (When a.hi == 0 and b.hi == 0, GVN folds cross-terms away leaving just mul + mul_hi_u!)
            const lo = try self.func.appendInst(self.gpa, self.cur_bb, .mul, .i64, .{ .bin = .{ .a = a.lo, .b = b.lo } });
            var hi = try self.func.appendInst(self.gpa, self.cur_bb, .mul_hi_u, .i64, .{ .bin = .{ .a = a.lo, .b = b.lo } });
            const a_hi_zero = self.func.instConst(a.hi).op == .iconst and self.func.instConst(a.hi).data.imm64 == 0;
            const b_hi_zero = self.func.instConst(b.hi).op == .iconst and self.func.instConst(b.hi).data.imm64 == 0;
            if (!b_hi_zero) {
                const t1 = try self.func.appendInst(self.gpa, self.cur_bb, .mul, .i64, .{ .bin = .{ .a = a.lo, .b = b.hi } });
                hi = try self.func.appendInst(self.gpa, self.cur_bb, .add, .i64, .{ .bin = .{ .a = hi, .b = t1 } });
            }
            if (!a_hi_zero) {
                const t2 = try self.func.appendInst(self.gpa, self.cur_bb, .mul, .i64, .{ .bin = .{ .a = a.hi, .b = b.lo } });
                hi = try self.func.appendInst(self.gpa, self.cur_bb, .add, .i64, .{ .bin = .{ .a = hi, .b = t2 } });
            }
            hi = try self.canonPairHi(hi, pair_bits, signed);
            return .{ .pair128 = .{ .lo = lo, .hi = hi } };
        },
        else => unreachable,
    }
}

/// Lowers division and remainder AIR ops (`div_trunc`, `div_exact`, `div_floor`,
/// `div_ceil`, `rem`, `mod`, plus their `*_optimized` variants) for scalar ints,
/// 96/128-bit integer pairs, and AArch64 floats (`f16`/`f32`/`f64`/`f80`/`f128`).
/// Scalar ints delegate to `ir.Func.emitScalarDivMod`; 96/128-bit integer pairs with
/// a positive `u32` constant divisor delegate to `ir.Func.emitPairDivModConstU32`
/// (handling `Io.Threaded.timestampToPosix` / `sleepNanosleep` division by
/// `std.time.ns_per_s` with zero libcalls); AArch64 `f16` widens through `f32`
/// (exact for `fmodf` and matching `Select.zig` on non-FP16 targets), while
/// `f80`/`f128` lower to `compiler_rt` soft/hard-ABI libcalls.
pub fn lowerDivMod(self: *LowerCtx, tag: Air.Inst.Tag, lhs_ref: Air.Inst.Ref, rhs_ref: Air.Inst.Ref) LowerError!LoweredVal {
    const ty = self.air.typeOf(lhs_ref, self.ip);
    const kind: ir.DivModKind = switch (tag) {
        .div_trunc, .div_trunc_optimized, .div_exact, .div_exact_optimized => .trunc,
        .rem, .rem_optimized => .rem,
        .div_floor, .div_floor_optimized => .floor,
        .div_ceil, .div_ceil_optimized => .ceil,
        .mod, .mod_optimized => .mod,
        else => unreachable,
    };
    const fail_reason: []const u8 = switch (tag) {
        .div_floor, .div_floor_optimized => "div_floor",
        .div_ceil, .div_ceil_optimized => "div_ceil",
        .mod, .mod_optimized => "mod",
        else => "div_ty",
    };
    if (self.pairIntBits(ty)) |bits| {
        const d_opt: ?u32 = if (bits == 96 or bits == 128) blk: {
            const rip = rhs_ref.toInterned() orelse break :blk null;
            const val = Value.fromInterned(rip);
            if (val.isUndef(self.zcu)) break :blk null;
            var space: Value.BigIntSpace = undefined;
            const bi_val = val.toBigInt(&space, self.zcu);
            if (!bi_val.positive) break :blk null;
            var bytes: [16]u8 = @splat(0);
            bi_val.writeTwosComplement(&bytes, .little);
            const lo_bits = std.mem.readInt(u64, bytes[0..8], .little);
            const hi_bits = std.mem.readInt(u64, bytes[8..16], .little);
            if (hi_bits != 0 or lo_bits == 0 or lo_bits > std.math.maxInt(u32)) break :blk null;
            break :blk @intCast(lo_bits);
        } else null;
        if (d_opt) |d| {
            const a = try self.lowerPair128Ref(lhs_ref);
            const signed = self.isSignedIntType(ty);
            const out = try self.func.emitPairDivModConstU32(self.gpa, self.cur_bb, a.lo, a.hi, bits, signed, kind, d);
            return .{ .pair128 = .{ .lo = out.lo, .hi = out.hi } };
        }
        if (self.isAarch64()) {
            const a = try self.lowerPair128Ref(lhs_ref);
            const b = try self.lowerPair128Ref(rhs_ref);
            const signed = self.isSignedIntType(ty);
            const is_be = self.target.endian == .big;
            // Canonicalize upper halves for 65..127-bit ints so stale high bits cannot
            // corrupt the 128-bit `__*divti3` / `__*modti3` libcall result.
            const a_hi = try self.canonPairHi(a.hi, bits, signed);
            const b_hi = try self.canonPairHi(b.hi, bits, signed);
            const args = if (is_be)
                [4]InstId{ a_hi, a.lo, b_hi, b.lo }
            else
                [4]InstId{ a.lo, a_hi, b.lo, b_hi };
            const div_sym_name: [:0]const u8 = if (signed) "__divti3" else "__udivti3";
            const mod_sym_name: [:0]const u8 = if (signed) "__modti3" else "__umodti3";
            if (kind == .trunc or (kind == .floor and !signed)) {
                const sym_id = try self.func.addExternSym(self.gpa, div_sym_name);
                const r0 = try self.func.addCall(self.gpa, self.cur_bb, .i64, .extern_sym, sym_id, 0, &args);
                const r1 = try self.func.appendInst(self.gpa, self.cur_bb, .call_ret2, .i64, .{
                    .un = .{ .a = r0 },
                });
                return .{ .pair128 = .{ .lo = if (is_be) r1 else r0, .hi = if (is_be) r0 else r1 } };
            }
            if (kind == .floor or kind == .ceil) {
                const div_sym_id = try self.func.addExternSym(self.gpa, div_sym_name);
                const q0 = try self.func.addCall(self.gpa, self.cur_bb, .i64, .extern_sym, div_sym_id, 0, &args);
                const q1 = try self.func.appendInst(self.gpa, self.cur_bb, .call_ret2, .i64, .{
                    .un = .{ .a = q0 },
                });
                const q_lo = if (is_be) q1 else q0;
                const q_hi = if (is_be) q0 else q1;
                const mod_sym_id = try self.func.addExternSym(self.gpa, mod_sym_name);
                const r0 = try self.func.addCall(self.gpa, self.cur_bb, .i64, .extern_sym, mod_sym_id, 0, &args);
                const r1 = try self.func.appendInst(self.gpa, self.cur_bb, .call_ret2, .i64, .{
                    .un = .{ .a = r0 },
                });
                const rem_lo = if (is_be) r1 else r0;
                const rem_hi = if (is_be) r0 else r1;
                const zero = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 0);
                const one = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 1);
                const r_any = try self.func.appendInst(self.gpa, self.cur_bb, .bit_or, .i64, .{
                    .bin = .{ .a = rem_lo, .b = rem_hi },
                });
                const r_nz = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{
                    .icmp = .{ .cond = .ne, .a = r_any, .b = zero },
                });
                const need_adj: InstId = if (signed) blk: {
                    const sign_diff = try self.func.appendInst(self.gpa, self.cur_bb, .bit_xor, .i64, .{
                        .bin = .{ .a = rem_hi, .b = b_hi },
                    });
                    const sign_match = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{
                        .icmp = .{ .cond = if (kind == .floor) .slt else .sge, .a = sign_diff, .b = zero },
                    });
                    break :blk try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, .i1, .{
                        .bin = .{ .a = r_nz, .b = sign_match },
                    });
                } else r_nz;
                const adj_lo, const adj_hi = if (kind == .floor) blk: {
                    // Signed floor adjustment: q = q - 1 (borrow from q_hi when q_lo == 0).
                    const d_lo = try self.func.appendInst(self.gpa, self.cur_bb, .sub, .i64, .{
                        .bin = .{ .a = q_lo, .b = one },
                    });
                    const borrow = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{
                        .icmp = .{ .cond = .eq, .a = q_lo, .b = zero },
                    });
                    const borrow_i64 = try self.func.appendInst(self.gpa, self.cur_bb, .zext, .i64, .{
                        .un = .{ .a = borrow },
                    });
                    const d_hi = try self.func.appendInst(self.gpa, self.cur_bb, .sub, .i64, .{
                        .bin = .{ .a = q_hi, .b = borrow_i64 },
                    });
                    break :blk .{ d_lo, d_hi };
                } else blk: {
                    // Ceil adjustment: q = q + 1 (carry into q_hi when q_lo + 1 == 0).
                    const d_lo = try self.func.appendInst(self.gpa, self.cur_bb, .add, .i64, .{
                        .bin = .{ .a = q_lo, .b = one },
                    });
                    const carry = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{
                        .icmp = .{ .cond = .eq, .a = d_lo, .b = zero },
                    });
                    const carry_i64 = try self.func.appendInst(self.gpa, self.cur_bb, .zext, .i64, .{
                        .un = .{ .a = carry },
                    });
                    const d_hi = try self.func.appendInst(self.gpa, self.cur_bb, .add, .i64, .{
                        .bin = .{ .a = q_hi, .b = carry_i64 },
                    });
                    break :blk .{ d_lo, d_hi };
                };
                const out_lo = try self.func.appendInst(self.gpa, self.cur_bb, .select, .i64, .{
                    .select = .{ .cond = need_adj, .t = adj_lo, .f = q_lo },
                });
                const out_hi = try self.func.appendInst(self.gpa, self.cur_bb, .select, .i64, .{
                    .select = .{ .cond = need_adj, .t = adj_hi, .f = q_hi },
                });
                return .{ .pair128 = .{ .lo = out_lo, .hi = out_hi } };
            }
            const sym_id = try self.func.addExternSym(self.gpa, mod_sym_name);
            const r0 = try self.func.addCall(self.gpa, self.cur_bb, .i64, .extern_sym, sym_id, 0, &args);
            const r1 = try self.func.appendInst(self.gpa, self.cur_bb, .call_ret2, .i64, .{
                .un = .{ .a = r0 },
            });
            const rem_lo = if (is_be) r1 else r0;
            const rem_hi = if (is_be) r0 else r1;
            if (kind == .mod and signed) {
                // Convert truncated remainder `r` from `__modti3` into floored modulo:
                // if `r != 0` and `r` has the opposite sign of `b`, return `r + b`.
                const zero = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 0);
                const r_any = try self.func.appendInst(self.gpa, self.cur_bb, .bit_or, .i64, .{
                    .bin = .{ .a = rem_lo, .b = rem_hi },
                });
                const r_nz = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{
                    .icmp = .{ .cond = .ne, .a = r_any, .b = zero },
                });
                const sign_diff = try self.func.appendInst(self.gpa, self.cur_bb, .bit_xor, .i64, .{
                    .bin = .{ .a = rem_hi, .b = b_hi },
                });
                const opp_sign = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{
                    .icmp = .{ .cond = .slt, .a = sign_diff, .b = zero },
                });
                const need_adj = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, .i1, .{
                    .bin = .{ .a = r_nz, .b = opp_sign },
                });
                const adj_lo = try self.func.appendInst(self.gpa, self.cur_bb, .add, .i64, .{
                    .bin = .{ .a = rem_lo, .b = b.lo },
                });
                const carry = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{
                    .icmp = .{ .cond = .ult, .a = adj_lo, .b = rem_lo },
                });
                const carry_i64 = try self.func.appendInst(self.gpa, self.cur_bb, .zext, .i64, .{
                    .un = .{ .a = carry },
                });
                const adj_hi0 = try self.func.appendInst(self.gpa, self.cur_bb, .add, .i64, .{
                    .bin = .{ .a = rem_hi, .b = b_hi },
                });
                const adj_hi = try self.func.appendInst(self.gpa, self.cur_bb, .add, .i64, .{
                    .bin = .{ .a = adj_hi0, .b = carry_i64 },
                });
                const out_lo = try self.func.appendInst(self.gpa, self.cur_bb, .select, .i64, .{
                    .select = .{ .cond = need_adj, .t = adj_lo, .f = rem_lo },
                });
                const out_hi = try self.func.appendInst(self.gpa, self.cur_bb, .select, .i64, .{
                    .select = .{ .cond = need_adj, .t = adj_hi, .f = rem_hi },
                });
                return .{ .pair128 = .{ .lo = out_lo, .hi = out_hi } };
            }
            return .{ .pair128 = .{ .lo = rem_lo, .hi = rem_hi } };
        }
        return self.fail(fail_reason);
    }
    if (self.isAarch64()) {
        if (self.isA64F16(ty)) {
            const a_f32 = try self.emitF16ToF32(try self.lowerScalarRef(lhs_ref));
            const b_f32 = try self.emitF16ToF32(try self.lowerScalarRef(rhs_ref));
            const res_f32 = try self.emitA64FloatDivMod(tag, .f32, a_f32, b_f32);
            return .{ .scalar = try self.emitFloatToF16(res_f32, .f32) };
        }
        if (self.isA64F80(ty) or self.isA64F128(ty)) {
            const is_f80 = self.isA64F80(ty);
            const a_val = try self.lowerRef(lhs_ref);
            const b_val = try self.lowerRef(rhs_ref);
            if (a_val != .pair128 or b_val != .pair128) return self.fail(fail_reason);
            return switch (tag) {
                .div_exact, .div_exact_optimized => self.emitA64SoftFloatBinLibcall(
                    if (is_f80) "__divxf3" else "__divtf3",
                    is_f80,
                    a_val.pair128,
                    b_val.pair128,
                ),
                .div_trunc, .div_trunc_optimized, .div_floor, .div_floor_optimized, .div_ceil, .div_ceil_optimized => blk: {
                    const q = try self.emitA64SoftFloatBinLibcall(
                        if (is_f80) "__divxf3" else "__divtf3",
                        is_f80,
                        a_val.pair128,
                        b_val.pair128,
                    );
                    const round_sym: [:0]const u8 = switch (tag) {
                        .div_trunc, .div_trunc_optimized => if (is_f80) "__truncx" else "truncf128",
                        .div_floor, .div_floor_optimized => if (is_f80) "__floorx" else "floorf128",
                        .div_ceil, .div_ceil_optimized => if (is_f80) "__ceilx" else "ceilf128",
                        else => unreachable,
                    };
                    break :blk try self.emitA64SoftFloatUnLibcall(round_sym, is_f80, q.pair128);
                },
                .rem, .rem_optimized => self.emitA64SoftFloatBinLibcall(
                    if (is_f80) "__fmodx" else "fmodf128",
                    is_f80,
                    a_val.pair128,
                    b_val.pair128,
                ),
                .mod, .mod_optimized => self.emitA64SoftFloatMod(is_f80, a_val.pair128, b_val.pair128),
                else => unreachable,
            };
        }
    }
    const sty = self.mapScalarType(ty) orelse return self.fail(fail_reason);
    if (sty.isFloat()) {
        const a = try self.lowerScalarRef(lhs_ref);
        const b = try self.lowerScalarRef(rhs_ref);
        if (tag == .div_exact or tag == .div_exact_optimized) {
            return .{
                .scalar = try self.func.appendInst(self.gpa, self.cur_bb, .fdiv, sty, .{ .bin = .{ .a = a, .b = b } }),
            };
        }
        if (self.isAarch64() and (sty == .f32 or sty == .f64)) {
            return .{ .scalar = try self.emitA64FloatDivMod(tag, sty, a, b) };
        }
        return switch (tag) {
            .div_floor, .div_floor_optimized => self.fail("div_floor"),
            .div_ceil, .div_ceil_optimized => self.fail("div_ceil"),
            .mod, .mod_optimized => self.fail("mod"),
            else => self.fail("div_float_trunc"),
        };
    }
    if (!sty.isInt()) return self.fail("div_op");
    const is_odd_s = self.oddSignedBits(ty) != null;
    const is_odd = self.oddUnsignedBits(ty) != null or is_odd_s;
    const a_raw = try self.lowerScalarRef(lhs_ref);
    const b_raw = try self.lowerScalarRef(rhs_ref);
    // Canonicalize odd-width operands into the container integer width:
    // unsigned [0, 2^k) zero-extended and signed [-2^(k-1), 2^(k-1)) sign-extended.
    // Container div/rem/floor/ceil/mod then compute exact results without wrapping.
    const a = if (is_odd) try self.canonOddIfNeeded(a_raw, ty, sty) else a_raw;
    const b = if (is_odd) try self.canonOddIfNeeded(b_raw, ty, sty) else b_raw;
    const signed = self.isSignedIntType(ty);
    const raw_res = try self.func.emitScalarDivMod(self.gpa, self.cur_bb, sty, signed, kind, a, b);
    const res = if (is_odd_s) try self.canonOddIfNeeded(raw_res, ty, sty) else raw_res;
    return .{ .scalar = res };
}

/// Lowers safety-checked `add_safe` / `sub_safe` for scalar integers and 96/128-bit integer pairs,
/// branching to a `.trap` block on overflow.
pub fn lowerSafeAddSub(self: *LowerCtx, tag: Air.Inst.Tag, lhs_ref: Air.Inst.Ref, rhs_ref: Air.Inst.Ref) LowerError!LoweredVal {
    const ty = self.air.typeOf(lhs_ref, self.ip);
    const signed = self.isSignedIntType(ty);
    if (self.pairIntBits(ty)) |bits| {
        const a = try self.lowerPair128Ref(lhs_ref);
        const b = try self.lowerPair128Ref(rhs_ref);
        const is_add = tag == .add_safe;
        const lo: InstId, const raw_hi: InstId = if (is_add) blk: {
            const l = try self.func.appendInst(self.gpa, self.cur_bb, .add, .i64, .{ .bin = .{ .a = a.lo, .b = b.lo } });
            const c1 = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = l, .b = a.lo } });
            const carry = try self.func.appendInst(self.gpa, self.cur_bb, .zext, .i64, .{ .un = .{ .a = c1 } });
            const hi0 = try self.func.appendInst(self.gpa, self.cur_bb, .add, .i64, .{ .bin = .{ .a = a.hi, .b = b.hi } });
            const h = try self.func.appendInst(self.gpa, self.cur_bb, .add, .i64, .{ .bin = .{ .a = hi0, .b = carry } });
            break :blk .{ l, h };
        } else blk: {
            const b1 = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = a.lo, .b = b.lo } });
            const borrow = try self.func.appendInst(self.gpa, self.cur_bb, .zext, .i64, .{ .un = .{ .a = b1 } });
            const l = try self.func.appendInst(self.gpa, self.cur_bb, .sub, .i64, .{ .bin = .{ .a = a.lo, .b = b.lo } });
            const hi0 = try self.func.appendInst(self.gpa, self.cur_bb, .sub, .i64, .{ .bin = .{ .a = a.hi, .b = b.hi } });
            const h = try self.func.appendInst(self.gpa, self.cur_bb, .sub, .i64, .{ .bin = .{ .a = hi0, .b = borrow } });
            break :blk .{ l, h };
        };
        const hi: InstId, const ovf: InstId = if (bits < 128) blk: {
            // Because a.hi and b.hi are canonically extended from `bits - 64` bits, raw_hi never overflows i64/u64;
            // it overflows `bits` bits iff raw_hi differs from its canonicalized form.
            const canon = try self.canonPairHi(raw_hi, bits, signed);
            const o = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = raw_hi, .b = canon } });
            break :blk .{ canon, o };
        } else if (!signed) blk: {
            const o = if (is_add) blk2: {
                const hi_lt = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = raw_hi, .b = a.hi } });
                const hi_eq = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = raw_hi, .b = a.hi } });
                const lo_lt = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = lo, .b = a.lo } });
                const eq_and_lo = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, .i1, .{ .bin = .{ .a = hi_eq, .b = lo_lt } });
                break :blk2 try self.func.appendInst(self.gpa, self.cur_bb, .bit_or, .i1, .{ .bin = .{ .a = hi_lt, .b = eq_and_lo } });
            } else blk2: {
                const hi_lt = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = a.hi, .b = b.hi } });
                const hi_eq = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = a.hi, .b = b.hi } });
                const lo_lt = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = a.lo, .b = b.lo } });
                const eq_and_lo = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, .i1, .{ .bin = .{ .a = hi_eq, .b = lo_lt } });
                break :blk2 try self.func.appendInst(self.gpa, self.cur_bb, .bit_or, .i1, .{ .bin = .{ .a = hi_lt, .b = eq_and_lo } });
            };
            break :blk .{ raw_hi, o };
        } else blk: {
            const zero = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 0);
            const x1 = if (is_add)
                try self.func.appendInst(self.gpa, self.cur_bb, .bit_xor, .i64, .{ .bin = .{ .a = raw_hi, .b = a.hi } })
            else
                try self.func.appendInst(self.gpa, self.cur_bb, .bit_xor, .i64, .{ .bin = .{ .a = a.hi, .b = b.hi } });
            const x2 = if (is_add)
                try self.func.appendInst(self.gpa, self.cur_bb, .bit_xor, .i64, .{ .bin = .{ .a = raw_hi, .b = b.hi } })
            else
                try self.func.appendInst(self.gpa, self.cur_bb, .bit_xor, .i64, .{ .bin = .{ .a = a.hi, .b = raw_hi } });
            const both = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, .i64, .{ .bin = .{ .a = x1, .b = x2 } });
            const o = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .slt, .a = both, .b = zero } });
            break :blk .{ raw_hi, o };
        };
        const trap_bb = try self.func.addBlock(self.gpa);
        const ok_bb = try self.func.addBlock(self.gpa);
        _ = try self.func.addBrIf(self.gpa, self.cur_bb, ovf, trap_bb, &.{}, ok_bb, &.{});
        _ = try self.func.appendInst(self.gpa, trap_bb, .trap, .void, .{ .none = {} });
        self.cur_bb = ok_bb;
        return .{ .pair128 = .{ .lo = lo, .hi = hi } };
    }
    const sty = self.mapScalarType(ty) orelse return self.fail(if (tag == .add_safe) "add_safe" else "sub_safe");
    if (!sty.isInt()) return self.fail(if (tag == .add_safe) "add_safe" else "sub_safe");
    if (sty == .i1) {
        // Unsigned 1-bit (`u1`) checked add/sub (e.g. `EnumIndexer.indexOf` on 2-variant
        // enums like `link.File.LazySymbol.Kind`). `mapScalarType` already rejects signed `i1`.
        // Lower via pure `.i1` bitwise ops so ISel and `eval` never see `.add`/`.sub` on `.i1`.
        if (signed) return self.fail(if (tag == .add_safe) "add_safe" else "sub_safe");
        const a = try self.lowerScalarRef(lhs_ref);
        const b = try self.lowerScalarRef(rhs_ref);
        const res = try self.func.appendInst(self.gpa, self.cur_bb, .bit_xor, .i1, .{ .bin = .{ .a = a, .b = b } });
        const ovf = if (tag == .add_safe)
            try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, .i1, .{ .bin = .{ .a = a, .b = b } })
        else blk: {
            const one = try self.func.addIconst(self.gpa, self.cur_bb, .i1, 1);
            const not_a = try self.func.appendInst(self.gpa, self.cur_bb, .bit_xor, .i1, .{ .bin = .{ .a = a, .b = one } });
            break :blk try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, .i1, .{ .bin = .{ .a = not_a, .b = b } });
        };
        const trap_bb = try self.func.addBlock(self.gpa);
        const ok_bb = try self.func.addBlock(self.gpa);
        _ = try self.func.addBrIf(self.gpa, self.cur_bb, ovf, trap_bb, &.{}, ok_bb, &.{});
        _ = try self.func.appendInst(self.gpa, trap_bb, .trap, .void, .{ .none = {} });
        self.cur_bb = ok_bb;
        return .{ .scalar = res };
    }
    if (self.oddSignedBits(ty) != null) {
        // Odd-width signed ints live in the next power-of-two container (`ob < sty_bits`),
        // so sign-extending both operands guarantees `a + b` / `a - b` cannot wrap the
        // container. Comparing `res` against its re-canonicalized form detects exact signed
        // overflow/underflow for every `i2..i63`, and `res` is already sign-extended on `ok_bb`.
        const raw_a = try self.lowerScalarRef(lhs_ref);
        const raw_b = try self.lowerScalarRef(rhs_ref);
        const a = try self.canonOddIfNeeded(raw_a, ty, sty);
        const b = try self.canonOddIfNeeded(raw_b, ty, sty);
        const op: ir.Opcode = if (tag == .add_safe) .add else .sub;
        const res = try self.func.appendInst(self.gpa, self.cur_bb, op, sty, .{ .bin = .{ .a = a, .b = b } });
        const canon = try self.canonOddIfNeeded(res, ty, sty);
        const ovf = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = res, .b = canon } });
        const trap_bb = try self.func.addBlock(self.gpa);
        const ok_bb = try self.func.addBlock(self.gpa);
        _ = try self.func.addBrIf(self.gpa, self.cur_bb, ovf, trap_bb, &.{}, ok_bb, &.{});
        _ = try self.func.appendInst(self.gpa, trap_bb, .trap, .void, .{ .none = {} });
        self.cur_bb = ok_bb;
        return .{ .scalar = res };
    }
    if (self.oddUnsignedBits(ty)) |ob| {
        // Odd-width unsigned ints live in the next power-of-two container (`ob < sty_bits`),
        // so masking both operands guarantees `a + b <= 2 * (2^ob - 1) < 2^sty_bits` and never
        // wraps the container. Overflow/underflow checks therefore compare directly against
        // `all_ones` (add) or `b` (sub) without risking container wraparound.
        const raw_a = try self.lowerScalarRef(lhs_ref);
        const raw_b = try self.lowerScalarRef(rhs_ref);
        const a = try self.maskOddIfNeeded(raw_a, ty, sty);
        const b = try self.maskOddIfNeeded(raw_b, ty, sty);
        const all_ones: u64 = (@as(u64, 1) << @intCast(ob)) - 1;
        const res: InstId, const ovf: InstId = if (tag == .add_safe) blk: {
            const s = try self.func.appendInst(self.gpa, self.cur_bb, .add, sty, .{ .bin = .{ .a = a, .b = b } });
            const max_c = try self.func.addIconst(self.gpa, self.cur_bb, sty, all_ones);
            const o = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ugt, .a = s, .b = max_c } });
            break :blk .{ s, o };
        } else blk: {
            const s = try self.func.appendInst(self.gpa, self.cur_bb, .sub, sty, .{ .bin = .{ .a = a, .b = b } });
            const o = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = a, .b = b } });
            break :blk .{ s, o };
        };
        const trap_bb = try self.func.addBlock(self.gpa);
        const ok_bb = try self.func.addBlock(self.gpa);
        _ = try self.func.addBrIf(self.gpa, self.cur_bb, ovf, trap_bb, &.{}, ok_bb, &.{});
        _ = try self.func.appendInst(self.gpa, trap_bb, .trap, .void, .{ .none = {} });
        self.cur_bb = ok_bb;
        return .{ .scalar = res };
    }
    const a = try self.lowerScalarRef(lhs_ref);
    const b = try self.lowerScalarRef(rhs_ref);
    const res: InstId, const ovf: InstId = if (tag == .add_safe) blk: {
        const s = try self.func.appendInst(self.gpa, self.cur_bb, .add, sty, .{ .bin = .{ .a = a, .b = b } });
        const o = if (!signed)
            try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = s, .b = a } })
        else ov: {
            const xa = try self.func.appendInst(self.gpa, self.cur_bb, .bit_xor, sty, .{ .bin = .{ .a = s, .b = a } });
            const xb = try self.func.appendInst(self.gpa, self.cur_bb, .bit_xor, sty, .{ .bin = .{ .a = s, .b = b } });
            const both = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, sty, .{ .bin = .{ .a = xa, .b = xb } });
            const zero = try self.func.addIconst(self.gpa, self.cur_bb, sty, 0);
            break :ov try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .slt, .a = both, .b = zero } });
        };
        break :blk .{ s, o };
    } else blk: {
        const s = try self.func.appendInst(self.gpa, self.cur_bb, .sub, sty, .{ .bin = .{ .a = a, .b = b } });
        const o = if (!signed)
            try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = a, .b = b } })
        else ov: {
            const xab = try self.func.appendInst(self.gpa, self.cur_bb, .bit_xor, sty, .{ .bin = .{ .a = a, .b = b } });
            const xas = try self.func.appendInst(self.gpa, self.cur_bb, .bit_xor, sty, .{ .bin = .{ .a = a, .b = s } });
            const both = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, sty, .{ .bin = .{ .a = xab, .b = xas } });
            const zero = try self.func.addIconst(self.gpa, self.cur_bb, sty, 0);
            break :ov try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .slt, .a = both, .b = zero } });
        };
        break :blk .{ s, o };
    };
    const trap_bb = try self.func.addBlock(self.gpa);
    const ok_bb = try self.func.addBlock(self.gpa);
    _ = try self.func.addBrIf(self.gpa, self.cur_bb, ovf, trap_bb, &.{}, ok_bb, &.{});
    _ = try self.func.appendInst(self.gpa, trap_bb, .trap, .void, .{ .none = {} });
    self.cur_bb = ok_bb;
    return .{ .scalar = res };
}

/// Emits overflow-checked multiplication for already-masked odd-width unsigned integers
/// (`ob` in `2..7, 9..15, 17..31, 33..63`). For `ob <= 31`, widening to `.i64` cannot wrap
/// `u64`, so a single `ugt` against `all_ones` suffices. For `33 <= ob <= 63`, uses
/// `mul_hi_u != 0 || lo >u all_ones`. Callers must mask `a` and `b` to `ob` bits first;
/// `lo` is truncated to `sty` and may contain upper bits above `ob` when `ovf == 1`.
pub fn emitOddUnsignedMulOvf(
    self: *LowerCtx,
    sty: ScalarType,
    ob: u16,
    a: InstId,
    b: InstId,
) LowerError!struct { lo: InstId, ovf: InstId } {
    const all_ones: u64 = (@as(u64, 1) << @intCast(ob)) - 1;
    if (ob <= 31) {
        const a64 = try self.func.appendInst(self.gpa, self.cur_bb, .zext, .i64, .{ .un = .{ .a = a } });
        const b64 = try self.func.appendInst(self.gpa, self.cur_bb, .zext, .i64, .{ .un = .{ .a = b } });
        const p64 = try self.func.appendInst(self.gpa, self.cur_bb, .mul, .i64, .{ .bin = .{ .a = a64, .b = b64 } });
        const max_c64 = try self.func.addIconst(self.gpa, self.cur_bb, .i64, all_ones);
        const ovf = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ugt, .a = p64, .b = max_c64 } });
        const lo = if (sty == .i64)
            p64
        else
            try self.func.appendInst(self.gpa, self.cur_bb, .trunc, sty, .{ .un = .{ .a = p64 } });
        return .{ .lo = lo, .ovf = ovf };
    }
    const lo = try self.func.appendInst(self.gpa, self.cur_bb, .mul, .i64, .{ .bin = .{ .a = a, .b = b } });
    const hi = try self.func.appendInst(self.gpa, self.cur_bb, .mul_hi_u, .i64, .{ .bin = .{ .a = a, .b = b } });
    const zero = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 0);
    const max_c = try self.func.addIconst(self.gpa, self.cur_bb, .i64, all_ones);
    const hi_nz = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = hi, .b = zero } });
    const lo_gt = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ugt, .a = lo, .b = max_c } });
    const ovf = try self.func.appendInst(self.gpa, self.cur_bb, .bit_or, .i1, .{ .bin = .{ .a = hi_nz, .b = lo_gt } });
    return .{ .lo = lo, .ovf = ovf };
}

/// Lowers safety-checked `mul_safe` for scalar integers (`i8..i64` / `u8..u64`),
/// odd-width unsigned integers (`2..63` non-power-of-two), and 96/128-bit integer pairs
/// (`i96`/`u96`/`i128`/`u128`), branching to `.trap` on overflow.
pub fn lowerSafeMul(self: *LowerCtx, lhs_ref: Air.Inst.Ref, rhs_ref: Air.Inst.Ref) LowerError!LoweredVal {
    const ty = self.air.typeOf(lhs_ref, self.ip);
    if (ty.isVector(self.zcu)) {
        const is_native = self.mapVectorType(ty) != null;
        const len: usize, const elem_ty: Type, const elem_sty: ScalarType, const elem_bytes: u64 = if (self.mapVectorType(ty)) |vt|
            .{ @intCast(ty.vectorLen(self.zcu)), ty.childType(self.zcu), vt.elem.scalarType(), vt.elem.byteSize() }
        else if (self.wideIntVecInfo(ty)) |wv|
            .{ wv.len, wv.elem_ty, wv.elem_sty, wv.elem_bytes }
        else
            return self.fail("mul_safe");
        const signed = self.isSignedIntType(elem_ty);
        const bits = elem_sty.bitSize(self.target);
        const a_val = try self.lowerRef(lhs_ref);
        const b_val = try self.lowerRef(rhs_ref);
        const a_ptr = try self.ensureMemPtr(a_val, ty);
        const b_ptr = try self.ensureMemPtr(b_val, ty);
        const dst_ptr = try self.allocSlotForType(ty);
        const al = ty.abiAlignment(self.zcu).toByteUnits() orelse 1;
        const base_flags = memFlagsForAlign(al, false);
        var any_ovf = try self.func.addIconst(self.gpa, self.cur_bb, .i1, 0);
        for (0..len) |idx| {
            const off: u64 = @as(u64, idx) * elem_bytes;
            const fl = subFlags(base_flags, off);
            const ea = try self.func.appendInst(self.gpa, self.cur_bb, .load, elem_sty, .{
                .load = .{ .ptr = a_ptr, .off = @intCast(off), .flags = fl },
            });
            const eb = try self.func.appendInst(self.gpa, self.cur_bb, .load, elem_sty, .{
                .load = .{ .ptr = b_ptr, .off = @intCast(off), .flags = fl },
            });
            const ep = try self.func.appendInst(self.gpa, self.cur_bb, .mul, elem_sty, .{
                .bin = .{ .a = ea, .b = eb },
            });
            const lane_ovf: InstId = if (bits < 64) ov: {
                const ext_op: ir.Opcode = if (signed) .sext else .zext;
                const a64 = try self.func.appendInst(self.gpa, self.cur_bb, ext_op, .i64, .{ .un = .{ .a = ea } });
                const b64 = try self.func.appendInst(self.gpa, self.cur_bb, ext_op, .i64, .{ .un = .{ .a = eb } });
                const p64 = try self.func.appendInst(self.gpa, self.cur_bb, .mul, .i64, .{ .bin = .{ .a = a64, .b = b64 } });
                const p_ext = try self.func.appendInst(self.gpa, self.cur_bb, ext_op, .i64, .{ .un = .{ .a = ep } });
                break :ov try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = p64, .b = p_ext } });
            } else ov: {
                const hi = try self.func.appendInst(self.gpa, self.cur_bb, if (signed) .mul_hi_s else .mul_hi_u, .i64, .{ .bin = .{ .a = ea, .b = eb } });
                const expected_hi = if (signed) exp: {
                    const c63 = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 63);
                    break :exp try self.func.appendInst(self.gpa, self.cur_bb, .shr_s, .i64, .{ .bin = .{ .a = ep, .b = c63 } });
                } else try self.func.addIconst(self.gpa, self.cur_bb, .i64, 0);
                break :ov try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = hi, .b = expected_hi } });
            };
            any_ovf = try self.func.appendInst(self.gpa, self.cur_bb, .bit_or, .i1, .{ .bin = .{ .a = any_ovf, .b = lane_ovf } });
            _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
                .store = .{ .ptr = dst_ptr, .val = ep, .off = @intCast(off), .flags = fl },
            });
        }
        const trap_bb = try self.func.addBlock(self.gpa);
        const ok_bb = try self.func.addBlock(self.gpa);
        _ = try self.func.addBrIf(self.gpa, self.cur_bb, any_ovf, trap_bb, &.{}, ok_bb, &.{});
        _ = try self.func.appendInst(self.gpa, trap_bb, .trap, .void, .{ .none = {} });
        self.cur_bb = ok_bb;
        if (is_native) return self.emitLoadVal(dst_ptr, 0, ty, base_flags);
        return .{ .mem = .{ .ptr = dst_ptr, .ty = ty } };
    }
    if (self.pairIntBits(ty)) |bits| {
        if (bits != 96 and bits != 128) return self.fail("mul_safe");
        const signed = self.isSignedIntType(ty);
        const a = try self.lowerPair128Ref(lhs_ref);
        const b = try self.lowerPair128Ref(rhs_ref);
        const res = try self.func.emitPairSafeMul(self.gpa, self.cur_bb, a.lo, a.hi, b.lo, b.hi, bits, signed);
        const trap_bb = try self.func.addBlock(self.gpa);
        const ok_bb = try self.func.addBlock(self.gpa);
        _ = try self.func.addBrIf(self.gpa, self.cur_bb, res.ovf, trap_bb, &.{}, ok_bb, &.{});
        _ = try self.func.appendInst(self.gpa, trap_bb, .trap, .void, .{ .none = {} });
        self.cur_bb = ok_bb;
        return .{ .pair128 = .{ .lo = res.lo, .hi = res.hi } };
    }
    const sty = self.mapScalarType(ty) orelse return self.fail("mul_safe");
    if (!sty.isInt() or sty == .i1) return self.fail("mul_safe");
    if (self.oddSignedBits(ty) != null) return self.fail("odd_signed_mul_safe");
    if (self.oddUnsignedBits(ty)) |ob| {
        const raw_a = try self.lowerScalarRef(lhs_ref);
        const raw_b = try self.lowerScalarRef(rhs_ref);
        const a = try self.maskOddIfNeeded(raw_a, ty, sty);
        const b = try self.maskOddIfNeeded(raw_b, ty, sty);
        const res = try self.emitOddUnsignedMulOvf(sty, ob, a, b);
        const trap_bb = try self.func.addBlock(self.gpa);
        const ok_bb = try self.func.addBlock(self.gpa);
        _ = try self.func.addBrIf(self.gpa, self.cur_bb, res.ovf, trap_bb, &.{}, ok_bb, &.{});
        _ = try self.func.appendInst(self.gpa, trap_bb, .trap, .void, .{ .none = {} });
        self.cur_bb = ok_bb;
        return .{ .scalar = res.lo };
    }
    const signed = self.isSignedIntType(ty);
    const a = try self.lowerScalarRef(lhs_ref);
    const b = try self.lowerScalarRef(rhs_ref);
    const p = try self.func.appendInst(self.gpa, self.cur_bb, .mul, sty, .{ .bin = .{ .a = a, .b = b } });
    const bits = sty.bitSize(self.target);
    const ovf: InstId = if (bits < 64) ov: {
        const ext_op: ir.Opcode = if (signed) .sext else .zext;
        const a64 = try self.func.appendInst(self.gpa, self.cur_bb, ext_op, .i64, .{ .un = .{ .a = a } });
        const b64 = try self.func.appendInst(self.gpa, self.cur_bb, ext_op, .i64, .{ .un = .{ .a = b } });
        const p64 = try self.func.appendInst(self.gpa, self.cur_bb, .mul, .i64, .{ .bin = .{ .a = a64, .b = b64 } });
        const p_ext = try self.func.appendInst(self.gpa, self.cur_bb, ext_op, .i64, .{ .un = .{ .a = p } });
        break :ov try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = p64, .b = p_ext } });
    } else ov: {
        const hi = try self.func.appendInst(self.gpa, self.cur_bb, if (signed) .mul_hi_s else .mul_hi_u, .i64, .{ .bin = .{ .a = a, .b = b } });
        const expected_hi = if (signed) exp: {
            const c63 = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 63);
            break :exp try self.func.appendInst(self.gpa, self.cur_bb, .shr_s, .i64, .{ .bin = .{ .a = p, .b = c63 } });
        } else try self.func.addIconst(self.gpa, self.cur_bb, .i64, 0);
        break :ov try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = hi, .b = expected_hi } });
    };
    const trap_bb = try self.func.addBlock(self.gpa);
    const ok_bb = try self.func.addBlock(self.gpa);
    _ = try self.func.addBrIf(self.gpa, self.cur_bb, ovf, trap_bb, &.{}, ok_bb, &.{});
    _ = try self.func.appendInst(self.gpa, trap_bb, .trap, .void, .{ .none = {} });
    self.cur_bb = ok_bb;
    return .{ .scalar = p };
}

/// Lowers `.shl`/`.shl_exact`/`.shr`/`.shr_exact` on a 128-bit or 256-bit integer `@Vector`.
/// Uniform compile-time constant shifts on supported integer elements (`.i16`/`.i32`, plus
/// `.i64` for `shl`/`shr_u`) lower directly to a single `.vshift_imm` (`[v]psll/psrl/psra`)
/// on x86_64 (or identity for `amt == 0`). Non-uniform or `.i8`/AArch64 `.v128` shifts fall
/// back to lane-by-lane `vextract` + scalar shift + `vinsert`; unsupported `.v256` shifts
/// fail closed.
pub fn lowerVecShift(
    self: *LowerCtx,
    tag: Air.Inst.Tag,
    lhs_ty: Type,
    lhs_ref: Air.Inst.Ref,
    rhs_ref: Air.Inst.Ref,
) LowerError!LoweredVal {
    const vt = self.mapVectorType(lhs_ty) orelse return self.fail("shift_nonint");
    if (vt.sty != .v128 and vt.sty != .v256) return self.fail("shift_nonint");
    const zcu = self.zcu;
    const elem_ty = lhs_ty.childType(zcu);
    const elem_sty = vt.elem.scalarType();
    const vec_bytes: usize = if (vt.sty == .v256) 32 else 16;
    const len: usize = vec_bytes / vt.elem.byteSize();
    const op: ir.Opcode = switch (tag) {
        .shl, .shl_exact => .shl,
        .shr, .shr_exact => if (self.isSignedIntType(elem_ty)) .shr_s else .shr_u,
        else => unreachable,
    };
    const rhs_ty = self.air.typeOf(rhs_ref, self.ip);
    if (!rhs_ty.isVector(zcu)) return self.fail("shift_nonint");
    const rhs_elem_ty = rhs_ty.childType(zcu);
    const a_vec = try self.lowerScalarRef(lhs_ref);
    if (rhs_ref.toInterned()) |rip| {
        const key = self.ip.indexToKey(rip);
        if (key != .aggregate) return self.fail("shift_nonint");
        const rhs_elem_sty = self.mapScalarType(rhs_elem_ty) orelse return self.fail("shift_nonint");
        var uniform_amt: ?u64 = null;
        var all_same = true;
        switch (key.aggregate.storage) {
            .repeated_elem => |elem| {
                uniform_amt = try self.intConstBits(Value.fromInterned(elem), rhs_elem_ty, rhs_elem_sty);
            },
            .elems => |elems| {
                for (0..len) |idx| {
                    const amt_i = try self.intConstBits(Value.fromInterned(elems[idx]), rhs_elem_ty, rhs_elem_sty);
                    if (uniform_amt) |prev| {
                        if (amt_i != prev) {
                            all_same = false;
                            break;
                        }
                    } else {
                        uniform_amt = amt_i;
                    }
                }
            },
            .bytes => |bytes| {
                if (rhs_elem_ty.bitSize(zcu) > 8) return self.fail("shift_nonint");
                const slice = bytes.toSlice(len, self.ip);
                for (0..len) |idx| {
                    const amt_i: u64 = slice[idx];
                    if (uniform_amt) |prev| {
                        if (amt_i != prev) {
                            all_same = false;
                            break;
                        }
                    } else {
                        uniform_amt = amt_i;
                    }
                }
            },
        }
        if (all_same) {
            const shift_amt = uniform_amt.?;
            if (shift_amt == 0) return .{ .scalar = a_vec };
            const shift_op: ir.VecShiftOp = switch (op) {
                .shl => .shl,
                .shr_u => .shr_u,
                .shr_s => .shr_s,
                else => unreachable,
            };
            const arch = zcu.getTarget().cpu.arch;
            const elem_ok = switch (arch) {
                .x86_64 => switch (vt.elem) {
                    .i16, .i32 => true,
                    .i64 => shift_op != .shr_s,
                    else => false,
                },
                .aarch64 => vt.sty == .v128 and zcu.getTarget().cpu.has(.aarch64, .neon) and switch (vt.elem) {
                    .i8, .i16, .i32, .i64 => true,
                    else => false,
                },
                else => false,
            };
            if (elem_ok and shift_amt < vt.elem.bitWidth()) {
                const res_v = try self.func.appendInst(self.gpa, self.cur_bb, .vshift_imm, vt.sty, .{
                    .vshift_imm = .{
                        .op = shift_op,
                        .elem = vt.elem,
                        .amt = @intCast(shift_amt),
                        .a = a_vec,
                    },
                });
                return .{ .scalar = res_v };
            }
        }
        // AVX2 per-lane variable shift for non-uniform constant shift vectors on `i32`
        // (`vpsllvd`/`vpsrlvd`/`vpsravd`) and `i64` (`vpsllvq`/`vpsrlvq`), both `v128` and `v256`.
        const shift_op_c: ir.VecShiftOp = switch (op) {
            .shl => .shl,
            .shr_u => .shr_u,
            .shr_s => .shr_s,
            else => unreachable,
        };
        const var_shift_ok = zcu.getTarget().cpu.arch == .x86_64 and
            zcu.getTarget().cpu.has(.x86, .avx2) and
            (vt.elem == .i32 or (vt.elem == .i64 and shift_op_c != .shr_s));
        if (var_shift_ok) {
            var cnt_v = try self.func.appendInst(self.gpa, self.cur_bb, .vzero, vt.sty, .{ .none = {} });
            for (0..len) |idx| {
                const shift_amt: u64 = switch (key.aggregate.storage) {
                    .elems => |elems| try self.intConstBits(Value.fromInterned(elems[idx]), rhs_elem_ty, rhs_elem_sty),
                    .repeated_elem => |elem| try self.intConstBits(Value.fromInterned(elem), rhs_elem_ty, rhs_elem_sty),
                    .bytes => |bytes| if (rhs_elem_ty.bitSize(zcu) <= 8 and idx < len) bytes.toSlice(len, self.ip)[idx] else return self.fail("shift_nonint"),
                };
                if (shift_amt != 0) {
                    const b_i = try self.func.addIconst(self.gpa, self.cur_bb, elem_sty, shift_amt);
                    cnt_v = try self.func.appendInst(self.gpa, self.cur_bb, .vinsert, vt.sty, .{
                        .vinsert = .{ .elem = vt.elem, .lane = @intCast(idx), .vec = cnt_v, .val = b_i },
                    });
                }
            }
            const res_v = try self.func.appendInst(self.gpa, self.cur_bb, .vshift, vt.sty, .{
                .vshift = .{ .op = shift_op_c, .elem = vt.elem, .per_lane = true, .a = a_vec, .cnt = cnt_v },
            });
            return .{ .scalar = res_v };
        }
        if (vt.sty != .v128) return self.fail("shift_nonint");
        var res = a_vec;
        for (0..len) |idx| {
            const shift_amt: u64 = switch (key.aggregate.storage) {
                .elems => |elems| try self.intConstBits(Value.fromInterned(elems[idx]), rhs_elem_ty, rhs_elem_sty),
                .repeated_elem => |elem| try self.intConstBits(Value.fromInterned(elem), rhs_elem_ty, rhs_elem_sty),
                .bytes => |bytes| if (rhs_elem_ty.bitSize(zcu) <= 8 and idx < len) bytes.toSlice(len, self.ip)[idx] else return self.fail("shift_nonint"),
            };
            const a_i = try self.func.appendInst(self.gpa, self.cur_bb, .vextract, elem_sty, .{
                .vextract = .{ .elem = vt.elem, .lane = @intCast(idx), .a = a_vec },
            });
            const b_i = try self.func.addIconst(self.gpa, self.cur_bb, elem_sty, shift_amt);
            const r_i = try self.func.appendInst(self.gpa, self.cur_bb, op, elem_sty, .{
                .bin = .{ .a = a_i, .b = b_i },
            });
            res = try self.func.appendInst(self.gpa, self.cur_bb, .vinsert, .v128, .{
                .vinsert = .{ .elem = vt.elem, .lane = @intCast(idx), .vec = res, .val = r_i },
            });
        }
        return .{ .scalar = res };
    }
    const shift_op_rt: ir.VecShiftOp = switch (op) {
        .shl => .shl,
        .shr_u => .shr_u,
        .shr_s => .shr_s,
        else => unreachable,
    };
    const avx2_var_ok = zcu.getTarget().cpu.arch == .x86_64 and
        zcu.getTarget().cpu.has(.x86, .avx2) and
        (vt.elem == .i32 or (vt.elem == .i64 and shift_op_rt != .shr_s));
    if (avx2_var_ok) {
        if (self.mapVectorType(rhs_ty)) |rvt| {
            if (rvt.sty == vt.sty and rvt.elem == vt.elem) {
                const b_vec = try self.lowerScalarRef(rhs_ref);
                const res_v = try self.func.appendInst(self.gpa, self.cur_bb, .vshift, vt.sty, .{
                    .vshift = .{ .op = shift_op_rt, .elem = vt.elem, .per_lane = true, .a = a_vec, .cnt = b_vec },
                });
                return .{ .scalar = res_v };
            }
        }
        // x86_64 `+avx2` byte-lane shift-count vectors (`@Vector(4/8, u5)` and `@Vector(2/4, u6)`),
        // loaded as a 16-byte `.v128` scalar (`bytes[0..len]` holding 1 byte per lane):
        // unpack via `.vload_ext(.i8 -> vt.elem, signed = false)` (`vpmovzxbd`/`vpmovzxbq`)
        // and issue a single AVX2 `vpsllvd`/`vpsrlvd`/`vpsravd`/`vpsllvq`/`vpsrlvq`.
        if (self.shiftCountVecInfo(rhs_ty)) |sc| {
            if (sc.len == len) {
                const rhs_v128 = try self.lowerScalarRef(rhs_ref);
                const slot = try self.func.addSlot(self.gpa, .{ .size = 16, .alignment = 16 });
                const slot_ptr = try self.func.appendInst(self.gpa, self.cur_bb, .stack_addr, .ptr, .{
                    .slot_off = .{ .slot = slot, .off = 0 },
                });
                const fl = memFlagsForAlign(16, false);
                _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
                    .store = .{ .ptr = slot_ptr, .val = rhs_v128, .off = 0, .flags = fl },
                });
                const cnt_v = try self.func.appendInst(self.gpa, self.cur_bb, .vload_ext, vt.sty, .{
                    .vload_ext = .{
                        .src_elem = .i8,
                        .dst_elem = vt.elem,
                        .signed = false,
                        .flags = fl,
                        .ptr = slot_ptr,
                        .off = 0,
                    },
                });
                const res_v = try self.func.appendInst(self.gpa, self.cur_bb, .vshift, vt.sty, .{
                    .vshift = .{ .op = shift_op_rt, .elem = vt.elem, .per_lane = true, .a = a_vec, .cnt = cnt_v },
                });
                return .{ .scalar = res_v };
            }
        }
        // Zig requires `@Vector(N, Log2Int(Elem))` (`u5` for `u32/i32`, `u6` for `u64`),
        // which `packedIntVecInfo` holds bit-packed in a `.mem` slot of `store_sty`.
        // Unpack the `len` unsigned count lanes into a `vt.sty` vector and issue a single
        // AVX2 `vpsllvd`/`vpsrlvd`/`vpsravd`/`vpsllvq`/`vpsrlvq`.
        if (self.packedIntVecInfo(rhs_ty)) |pv| {
            if (pv.len == len) {
                const rhs_val = try self.lowerRef(rhs_ref);
                if (rhs_val == .mem) {
                    const al = rhs_ty.abiAlignment(zcu).toByteUnits() orelse 1;
                    const raw_packed = try self.func.appendInst(self.gpa, self.cur_bb, .load, pv.store_sty, .{
                        .load = .{ .ptr = rhs_val.mem.ptr, .off = 0, .flags = memFlagsForAlign(al, false) },
                    });
                    const packed64 = if (pv.store_sty == .i64)
                        raw_packed
                    else
                        try self.func.appendInst(self.gpa, self.cur_bb, .zext, .i64, .{ .un = .{ .a = raw_packed } });
                    const lane_mask = (@as(u64, 1) << @intCast(pv.elem_bits)) - 1;
                    const mask_c = try self.func.addIconst(self.gpa, self.cur_bb, .i64, lane_mask);
                    var cnt_v = try self.func.appendInst(self.gpa, self.cur_bb, .vzero, vt.sty, .{ .none = {} });
                    for (0..len) |idx| {
                        const bit_off: u64 = @as(u64, idx) * pv.elem_bits;
                        const shifted = if (bit_off == 0) packed64 else blk: {
                            const sh_c = try self.func.addIconst(self.gpa, self.cur_bb, .i64, bit_off);
                            break :blk try self.func.appendInst(self.gpa, self.cur_bb, .shr_u, .i64, .{ .bin = .{ .a = packed64, .b = sh_c } });
                        };
                        const masked = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, .i64, .{ .bin = .{ .a = shifted, .b = mask_c } });
                        const lane_val = if (elem_sty == .i64)
                            masked
                        else
                            try self.func.appendInst(self.gpa, self.cur_bb, .trunc, elem_sty, .{ .un = .{ .a = masked } });
                        cnt_v = try self.func.appendInst(self.gpa, self.cur_bb, .vinsert, vt.sty, .{
                            .vinsert = .{ .elem = vt.elem, .lane = @intCast(idx), .vec = cnt_v, .val = lane_val },
                        });
                    }
                    const res_v = try self.func.appendInst(self.gpa, self.cur_bb, .vshift, vt.sty, .{
                        .vshift = .{ .op = shift_op_rt, .elem = vt.elem, .per_lane = true, .a = a_vec, .cnt = cnt_v },
                    });
                    return .{ .scalar = res_v };
                }
            }
        }
    }
    if (vt.sty != .v128) return self.fail("shift_nonint");
    var res = a_vec;
    if (self.mapVectorType(rhs_ty)) |rvt| {
        if (rvt.sty == .v128 and rvt.elem == vt.elem) {
            const b_vec = try self.lowerScalarRef(rhs_ref);
            for (0..len) |idx| {
                const a_i = try self.func.appendInst(self.gpa, self.cur_bb, .vextract, elem_sty, .{
                    .vextract = .{ .elem = vt.elem, .lane = @intCast(idx), .a = a_vec },
                });
                const b_i = try self.func.appendInst(self.gpa, self.cur_bb, .vextract, elem_sty, .{
                    .vextract = .{ .elem = vt.elem, .lane = @intCast(idx), .a = b_vec },
                });
                const r_i = try self.func.appendInst(self.gpa, self.cur_bb, op, elem_sty, .{
                    .bin = .{ .a = a_i, .b = b_i },
                });
                res = try self.func.appendInst(self.gpa, self.cur_bb, .vinsert, .v128, .{
                    .vinsert = .{ .elem = vt.elem, .lane = @intCast(idx), .vec = res, .val = r_i },
                });
            }
            return .{ .scalar = res };
        }
    }
    return self.fail("shift_nonint");
}

pub fn lowerShift128(self: *LowerCtx, tag: Air.Inst.Tag, lhs_ty: Type, lhs_ref: Air.Inst.Ref, rhs_ref: Air.Inst.Ref) LowerError!LoweredVal {
    const a = try self.lowerPair128Ref(lhs_ref);
    const signed = self.isSignedIntType(lhs_ty);
    const bits = self.pairIntBits(lhs_ty) orelse 128;
    // Fast path for constant shift amounts (e.g. `m >> 64` in Wyhash.mum!).
    if (rhs_ref.toInterned()) |rip| {
        const v = Value.fromInterned(rip);
        if (!v.isUndef(self.zcu)) {
            const k = v.toUnsignedInt(self.zcu);
            if (k == 0) return .{ .pair128 = .{ .lo = a.lo, .hi = a.hi } };
            if (k >= bits) return self.fail("shift128_oob");
            const zero = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 0);
            if (tag == .shl or tag == .shl_exact) {
                if (k == 64) {
                    const hi = try self.canonPairHi(a.lo, bits, signed);
                    return .{ .pair128 = .{ .lo = zero, .hi = hi } };
                } else if (k > 64) {
                    const sk = try self.func.addIconst(self.gpa, self.cur_bb, .i64, k - 64);
                    const raw_hi = try self.func.appendInst(self.gpa, self.cur_bb, .shl, .i64, .{ .bin = .{ .a = a.lo, .b = sk } });
                    const hi = try self.canonPairHi(raw_hi, bits, signed);
                    return .{ .pair128 = .{ .lo = zero, .hi = hi } };
                } else {
                    const sk = try self.func.addIconst(self.gpa, self.cur_bb, .i64, k);
                    const rk = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 64 - k);
                    const lo = try self.func.appendInst(self.gpa, self.cur_bb, .shl, .i64, .{ .bin = .{ .a = a.lo, .b = sk } });
                    const hi1 = try self.func.appendInst(self.gpa, self.cur_bb, .shl, .i64, .{ .bin = .{ .a = a.hi, .b = sk } });
                    const hi2 = try self.func.appendInst(self.gpa, self.cur_bb, .shr_u, .i64, .{ .bin = .{ .a = a.lo, .b = rk } });
                    const raw_hi = try self.func.appendInst(self.gpa, self.cur_bb, .bit_or, .i64, .{ .bin = .{ .a = hi1, .b = hi2 } });
                    const hi = try self.canonPairHi(raw_hi, bits, signed);
                    return .{ .pair128 = .{ .lo = lo, .hi = hi } };
                }
            } else {
                const shr_op: ir.Opcode = if (signed) .shr_s else .shr_u;
                const sign_fill = if (signed) blk: {
                    const c63 = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 63);
                    break :blk try self.func.appendInst(self.gpa, self.cur_bb, .shr_s, .i64, .{ .bin = .{ .a = a.hi, .b = c63 } });
                } else zero;
                if (k == 64) {
                    return .{ .pair128 = .{ .lo = a.hi, .hi = sign_fill } };
                } else if (k > 64) {
                    const sk = try self.func.addIconst(self.gpa, self.cur_bb, .i64, k - 64);
                    const lo = try self.func.appendInst(self.gpa, self.cur_bb, shr_op, .i64, .{ .bin = .{ .a = a.hi, .b = sk } });
                    return .{ .pair128 = .{ .lo = lo, .hi = sign_fill } };
                } else {
                    const sk = try self.func.addIconst(self.gpa, self.cur_bb, .i64, k);
                    const lk = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 64 - k);
                    const hi = try self.func.appendInst(self.gpa, self.cur_bb, shr_op, .i64, .{ .bin = .{ .a = a.hi, .b = sk } });
                    const lo1 = try self.func.appendInst(self.gpa, self.cur_bb, .shr_u, .i64, .{ .bin = .{ .a = a.lo, .b = sk } });
                    const lo2 = try self.func.appendInst(self.gpa, self.cur_bb, .shl, .i64, .{ .bin = .{ .a = a.hi, .b = lk } });
                    const lo = try self.func.appendInst(self.gpa, self.cur_bb, .bit_or, .i64, .{ .bin = .{ .a = lo1, .b = lo2 } });
                    return .{ .pair128 = .{ .lo = lo, .hi = hi } };
                }
            }
        }
    }
    // Branchless dynamic 65..128-bit shift with every lane shift strictly in 0..63.
    // Splitting the cross-lane carry as `(x >> 1) >> (63 - sh64)` (or `<<`) guarded by
    // `select(sh64 == 0, 0, ...)` avoids the `64 - sh64 == 64` modulo-64 wrap bug on
    // AArch64 and x86_64 hardware shift instructions.
    const rhs_ty = self.air.typeOf(rhs_ref, self.ip);
    const raw_sh = try self.lowerShiftAmount(rhs_ref, .i64);
    const sh = try self.maskOddIfNeeded(raw_sh, rhs_ty, .i64);

    const zero = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 0);
    const one = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 1);
    const c63 = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 63);
    const c64 = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 64);

    const sh64 = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, .i64, .{ .bin = .{ .a = sh, .b = c63 } });
    const inv = try self.func.appendInst(self.gpa, self.cur_bb, .sub, .i64, .{ .bin = .{ .a = c63, .b = sh64 } });
    const is_zero = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = sh64, .b = zero } });
    const is_big = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .uge, .a = sh, .b = c64 } });

    if (tag == .shl or tag == .shl_exact) {
        const lo_small = try self.func.appendInst(self.gpa, self.cur_bb, .shl, .i64, .{ .bin = .{ .a = a.lo, .b = sh64 } });
        const lo_shr1 = try self.func.appendInst(self.gpa, self.cur_bb, .shr_u, .i64, .{ .bin = .{ .a = a.lo, .b = one } });
        const carry_raw = try self.func.appendInst(self.gpa, self.cur_bb, .shr_u, .i64, .{ .bin = .{ .a = lo_shr1, .b = inv } });
        const carry = try self.func.appendInst(self.gpa, self.cur_bb, .select, .i64, .{ .select = .{ .cond = is_zero, .t = zero, .f = carry_raw } });
        const hi_shift = try self.func.appendInst(self.gpa, self.cur_bb, .shl, .i64, .{ .bin = .{ .a = a.hi, .b = sh64 } });
        const hi_small = try self.func.appendInst(self.gpa, self.cur_bb, .bit_or, .i64, .{ .bin = .{ .a = hi_shift, .b = carry } });
        const lo = try self.func.appendInst(self.gpa, self.cur_bb, .select, .i64, .{ .select = .{ .cond = is_big, .t = zero, .f = lo_small } });
        const raw_hi = try self.func.appendInst(self.gpa, self.cur_bb, .select, .i64, .{ .select = .{ .cond = is_big, .t = lo_small, .f = hi_small } });
        const hi = try self.canonPairHi(raw_hi, bits, signed);
        return .{ .pair128 = .{ .lo = lo, .hi = hi } };
    } else {
        const shr_op: ir.Opcode = if (signed) .shr_s else .shr_u;
        const a_hi = try self.canonPairHi(a.hi, bits, signed);
        const sign_fill = if (signed)
            try self.func.appendInst(self.gpa, self.cur_bb, .shr_s, .i64, .{ .bin = .{ .a = a_hi, .b = c63 } })
        else
            zero;
        const hi_small = try self.func.appendInst(self.gpa, self.cur_bb, shr_op, .i64, .{ .bin = .{ .a = a_hi, .b = sh64 } });
        const hi_shl1 = try self.func.appendInst(self.gpa, self.cur_bb, .shl, .i64, .{ .bin = .{ .a = a_hi, .b = one } });
        const carry_raw = try self.func.appendInst(self.gpa, self.cur_bb, .shl, .i64, .{ .bin = .{ .a = hi_shl1, .b = inv } });
        const carry = try self.func.appendInst(self.gpa, self.cur_bb, .select, .i64, .{ .select = .{ .cond = is_zero, .t = zero, .f = carry_raw } });
        const lo_shift = try self.func.appendInst(self.gpa, self.cur_bb, .shr_u, .i64, .{ .bin = .{ .a = a.lo, .b = sh64 } });
        const lo_small = try self.func.appendInst(self.gpa, self.cur_bb, .bit_or, .i64, .{ .bin = .{ .a = lo_shift, .b = carry } });
        const lo = try self.func.appendInst(self.gpa, self.cur_bb, .select, .i64, .{ .select = .{ .cond = is_big, .t = hi_small, .f = lo_small } });
        const hi = try self.func.appendInst(self.gpa, self.cur_bb, .select, .i64, .{ .select = .{ .cond = is_big, .t = sign_fill, .f = hi_small } });
        return .{ .pair128 = .{ .lo = lo, .hi = hi } };
    }
}

/// Lowers `==` / `!=` for non-ptr-like, non-error-set optionals (`?bool`, `?usize`,
/// `?uN`, `?iN`, `?enum`, `?f32`, `?f64`, `?void`, etc.) backed by `.mem` slots.
/// Branches before loading the payload so uninitialized/poison payload bytes are never
/// read when either operand is `null`. Odd-width unsigned payloads are masked before `icmp`.
pub fn lowerCmpOptional(self: *LowerCtx, opt_ty: Type, lhs_ref: Air.Inst.Ref, rhs_ref: Air.Inst.Ref, is_eq: bool) LowerError!InstId {
    const zcu = self.zcu;
    const child_ty = opt_ty.optionalChild(zcu);
    const child_has_bits = child_ty.hasRuntimeBits(zcu);
    const pay_sty_opt: ?ScalarType = if (child_has_bits) blk: {
        const s = self.mapScalarType(child_ty) orelse return self.fail("cmp_opt_pay_ty");
        if (s == .void or s.isVector() or s == .i128) return self.fail("cmp_opt_pay_ty");
        break :blk s;
    } else null;
    if (child_ty.abiSize(zcu) > std.math.maxInt(i32)) return self.fail("cmp_opt_off");

    const a = try self.lowerRef(lhs_ref);
    const b = try self.lowerRef(rhs_ref);
    if (a != .mem or b != .mem) return self.fail("cmp_opt_val");

    const a_nn = try self.emitIsNull(a, opt_ty, true);
    const b_nn = try self.emitIsNull(b, opt_ty, true);
    if (!child_has_bits) {
        return self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{
            .icmp = .{ .cond = if (is_eq) .eq else .ne, .a = a_nn, .b = b_nn },
        });
    }

    const pay_sty = pay_sty_opt.?;
    const same_tag = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{
        .icmp = .{ .cond = .eq, .a = a_nn, .b = b_nn },
    });
    const both_nn = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, .i1, .{
        .bin = .{ .a = a_nn, .b = b_nn },
    });
    const bb_pay = try self.func.addBlock(self.gpa);
    const bb_tag = try self.func.addBlock(self.gpa);
    const bb_merge = try self.func.addBlock(self.gpa);
    const res_param = try self.func.addBlockParam(self.gpa, bb_merge, .i1);

    _ = try self.func.addBrIf(self.gpa, self.cur_bb, both_nn, bb_pay, &.{}, bb_tag, &.{});

    // Tag-only path: at least one operand is null, so equality is true iff both are null.
    self.cur_bb = bb_tag;
    const tag_res = if (is_eq) same_tag else blk: {
        const one = try self.func.addIconst(self.gpa, self.cur_bb, .i1, 1);
        break :blk try self.func.appendInst(self.gpa, self.cur_bb, .bit_xor, .i1, .{ .bin = .{ .a = same_tag, .b = one } });
    };
    _ = try self.func.addJmp(self.gpa, self.cur_bb, bb_merge, &.{tag_res});

    // Payload path: both operands are non-null, safe to load and compare payloads.
    self.cur_bb = bb_pay;
    const al = child_ty.abiAlignment(zcu).toByteUnits() orelse 1;
    const flags = memFlagsForAlign(al, false);
    var a_pay = try self.func.appendInst(self.gpa, self.cur_bb, .load, pay_sty, .{
        .load = .{ .ptr = a.mem.ptr, .off = 0, .flags = flags },
    });
    var b_pay = try self.func.appendInst(self.gpa, self.cur_bb, .load, pay_sty, .{
        .load = .{ .ptr = b.mem.ptr, .off = 0, .flags = flags },
    });
    const pay_res = if (pay_sty.isFloat())
        try self.func.appendInst(self.gpa, self.cur_bb, .fcmp, .i1, .{
            .fcmp = .{ .cond = if (is_eq) .oeq else .une, .a = a_pay, .b = b_pay },
        })
    else blk: {
        a_pay = try self.canonOddIfNeeded(a_pay, child_ty, pay_sty);
        b_pay = try self.canonOddIfNeeded(b_pay, child_ty, pay_sty);
        break :blk try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{
            .icmp = .{ .cond = if (is_eq) .eq else .ne, .a = a_pay, .b = b_pay },
        });
    };
    _ = try self.func.addJmp(self.gpa, self.cur_bb, bb_merge, &.{pay_res});

    self.cur_bb = bb_merge;
    return res_param;
}

pub fn lowerCmp128(self: *LowerCtx, tag: Air.Inst.Tag, lhs_ty: Type, lhs_ref: Air.Inst.Ref, rhs_ref: Air.Inst.Ref) LowerError!InstId {
    const a = try self.lowerPair128Ref(lhs_ref);
    const b = try self.lowerPair128Ref(rhs_ref);
    const signed = self.isSignedIntType(lhs_ty);
    switch (tag) {
        .cmp_eq, .cmp_eq_optimized => {
            const eq_lo = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = a.lo, .b = b.lo } });
            const eq_hi = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = a.hi, .b = b.hi } });
            return self.func.appendInst(self.gpa, self.cur_bb, .bit_and, .i1, .{ .bin = .{ .a = eq_lo, .b = eq_hi } });
        },
        .cmp_neq, .cmp_neq_optimized => {
            const ne_lo = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = a.lo, .b = b.lo } });
            const ne_hi = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = a.hi, .b = b.hi } });
            return self.func.appendInst(self.gpa, self.cur_bb, .bit_or, .i1, .{ .bin = .{ .a = ne_lo, .b = ne_hi } });
        },
        .cmp_lt, .cmp_lt_optimized, .cmp_lte, .cmp_lte_optimized, .cmp_gt, .cmp_gt_optimized, .cmp_gte, .cmp_gte_optimized => {
            const hi_cond: ICmpCond = switch (tag) {
                .cmp_lt, .cmp_lt_optimized, .cmp_lte, .cmp_lte_optimized => if (signed) .slt else .ult,
                .cmp_gt, .cmp_gt_optimized, .cmp_gte, .cmp_gte_optimized => if (signed) .sgt else .ugt,
                else => unreachable,
            };
            const lo_cond: ICmpCond = switch (tag) {
                .cmp_lt, .cmp_lt_optimized => .ult,
                .cmp_lte, .cmp_lte_optimized => .ule,
                .cmp_gt, .cmp_gt_optimized => .ugt,
                .cmp_gte, .cmp_gte_optimized => .uge,
                else => unreachable,
            };
            const eq_hi = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = a.hi, .b = b.hi } });
            const cmp_hi = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = hi_cond, .a = a.hi, .b = b.hi } });
            const cmp_lo = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = lo_cond, .a = a.lo, .b = b.lo } });
            return self.func.appendInst(self.gpa, self.cur_bb, .select, .i1, .{ .select = .{ .cond = eq_hi, .t = cmp_lo, .f = cmp_hi } });
        },
        else => unreachable,
    }
}

/// Masks the upper 48 bits of an `f80` exponent word so non-zero junk never leaks
/// into `compiler_rt.f80.Abi` inputs or out of libcall return values.
pub fn emitMaskF80Hi(self: *LowerCtx, hi: InstId) LowerError!InstId {
    const mask = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 0xffff);
    return self.func.appendInst(self.gpa, self.cur_bb, .bit_and, .i64, .{ .bin = .{ .a = hi, .b = mask } });
}

/// Calls a `compiler_rt` builtin returning `f80` or `f128` on AArch64, honoring
/// `compilerRtFloatAbi` for both `.soft` (`x0:x1` via `call_ret2`) and `.hard`
/// (`v0` extracted via `vextract`). Masks `f80` high limbs to 16 bits.
pub fn emitA64SoftFloatPairRet(
    self: *LowerCtx,
    sym_name: [:0]const u8,
    is_f80: bool,
    args: []const InstId,
) LowerError!LoweredVal {
    const target = self.zcu.getTarget();
    const is_soft = std.zig.target.compilerRtFloatAbi(target, if (is_f80) 80 else 128) == .soft;
    const sym_id = try self.func.addExternSym(self.gpa, sym_name);
    if (is_soft) {
        const is_be = !is_f80 and target.cpu.arch.endian() == .big;
        const r0 = try self.func.addCall(self.gpa, self.cur_bb, .i64, .extern_sym, sym_id, 0, args);
        const r1 = try self.func.appendInst(self.gpa, self.cur_bb, .call_ret2, .i64, .{
            .un = .{ .a = r0 },
        });
        if (is_be) {
            return .{ .pair128 = .{ .lo = r1, .hi = r0 } };
        }
        return .{ .pair128 = .{ .lo = r0, .hi = if (is_f80) try self.emitMaskF80Hi(r1) else r1 } };
    }
    const vr = try self.func.addCall(self.gpa, self.cur_bb, .v128, .extern_sym, sym_id, 0, args);
    const lo = try self.func.appendInst(self.gpa, self.cur_bb, .vextract, .i64, .{
        .vextract = .{ .a = vr, .elem = .i64, .lane = 0 },
    });
    const hi = try self.func.appendInst(self.gpa, self.cur_bb, .vextract, .i64, .{
        .vextract = .{ .a = vr, .elem = .i64, .lane = 1 },
    });
    return .{ .pair128 = .{ .lo = lo, .hi = hi } };
}

/// Lowers unary `f80`/`f128` rounding (`floor`/`ceil`/`trunc_float`/`round`) on AArch64
/// to the exact `compiler_rt` symbol (`__floorx`/`floorf128`, etc.).
pub fn emitA64SoftFloatUnLibcall(
    self: *LowerCtx,
    sym_name: [:0]const u8,
    is_f80: bool,
    a: @FieldType(LoweredVal, "pair128"),
) LowerError!LoweredVal {
    const target = self.zcu.getTarget();
    const is_soft = std.zig.target.compilerRtFloatAbi(target, if (is_f80) 80 else 128) == .soft;
    if (is_soft) {
        const is_be = !is_f80 and target.cpu.arch.endian() == .big;
        const a_hi = if (is_f80) try self.emitMaskF80Hi(a.hi) else a.hi;
        const args = if (is_be) [2]InstId{ a_hi, a.lo } else [2]InstId{ a.lo, a_hi };
        return self.emitA64SoftFloatPairRet(sym_name, is_f80, &args);
    }
    const va = try self.emitPackA64F128Ret(a.lo, a.hi);
    return self.emitA64SoftFloatPairRet(sym_name, is_f80, &.{va});
}

/// Computes IEEE-754 `@rem(a, b)` for `f32`/`f64` on AArch64 via `fmodf`/`fmod`.
pub fn emitA64FloatRem(self: *LowerCtx, sty: ScalarType, a: InstId, b: InstId) LowerError!InstId {
    std.debug.assert(sty == .f32 or sty == .f64);
    const sym_name: [:0]const u8 = if (sty == .f32) "fmodf" else "fmod";
    const sym_id = try self.func.addExternSym(self.gpa, sym_name);
    return self.func.addCall(self.gpa, self.cur_bb, sty, .extern_sym, sym_id, 0, &.{ a, b });
}

/// Lowers float division/remainder AIR ops (`div_exact`, `div_trunc`, `div_floor`,
/// `div_ceil`, `rem`, `mod`, plus `*_optimized` variants) for `f32`/`f64` on AArch64.
/// Rounding divisions emit `fdiv` followed by the corresponding `frint{z,m,p}` op;
/// `rem` calls `fmodf`/`fmod` directly; `mod` adds the ordered-comparison sign fixup.
pub fn emitA64FloatDivMod(self: *LowerCtx, tag: Air.Inst.Tag, sty: ScalarType, a: InstId, b: InstId) LowerError!InstId {
    std.debug.assert(sty == .f32 or sty == .f64);
    return switch (tag) {
        .div_exact, .div_exact_optimized => self.func.appendInst(self.gpa, self.cur_bb, .fdiv, sty, .{ .bin = .{ .a = a, .b = b } }),
        .div_trunc, .div_trunc_optimized, .div_floor, .div_floor_optimized, .div_ceil, .div_ceil_optimized => blk: {
            const q = try self.func.appendInst(self.gpa, self.cur_bb, .fdiv, sty, .{ .bin = .{ .a = a, .b = b } });
            const round_op: ir.Opcode = switch (tag) {
                .div_trunc, .div_trunc_optimized => .ftrunc,
                .div_floor, .div_floor_optimized => .ffloor,
                .div_ceil, .div_ceil_optimized => .fceil,
                else => unreachable,
            };
            break :blk self.func.appendInst(self.gpa, self.cur_bb, round_op, sty, .{ .un = .{ .a = q } });
        },
        .rem, .rem_optimized => self.emitA64FloatRem(sty, a, b),
        .mod, .mod_optimized => self.emitA64FloatMod(sty, a, b),
        else => unreachable,
    };
}

/// Computes IEEE-754 `@mod(a, b)` for `f32`/`f64` on AArch64 via `fmodf`/`fmod` plus
/// an ordered-comparison sign fixup that leaves NaN and `±0.0` untouched.
pub fn emitA64FloatMod(self: *LowerCtx, sty: ScalarType, a: InstId, b: InstId) LowerError!InstId {
    const rem = try self.emitA64FloatRem(sty, a, b);
    // Ordered comparisons keep NaN and ±0.0 untouched: adjust only when
    // `rem` and `b` are strictly nonzero with opposite signs.
    const zero = try self.func.addFconst(self.gpa, self.cur_bb, sty, 0);
    const rem_lt = try self.func.appendInst(self.gpa, self.cur_bb, .fcmp, .i1, .{ .fcmp = .{ .cond = .olt, .a = rem, .b = zero } });
    const rem_gt = try self.func.appendInst(self.gpa, self.cur_bb, .fcmp, .i1, .{ .fcmp = .{ .cond = .ogt, .a = rem, .b = zero } });
    const b_lt = try self.func.appendInst(self.gpa, self.cur_bb, .fcmp, .i1, .{ .fcmp = .{ .cond = .olt, .a = b, .b = zero } });
    const b_gt = try self.func.appendInst(self.gpa, self.cur_bb, .fcmp, .i1, .{ .fcmp = .{ .cond = .ogt, .a = b, .b = zero } });
    const adj1 = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, .i1, .{ .bin = .{ .a = rem_lt, .b = b_gt } });
    const adj2 = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, .i1, .{ .bin = .{ .a = rem_gt, .b = b_lt } });
    const adj = try self.func.appendInst(self.gpa, self.cur_bb, .bit_or, .i1, .{ .bin = .{ .a = adj1, .b = adj2 } });
    const rem_plus_b = try self.func.appendInst(self.gpa, self.cur_bb, .fadd, sty, .{ .bin = .{ .a = rem, .b = b } });
    return self.func.appendInst(self.gpa, self.cur_bb, .select, sty, .{
        .select = .{ .cond = adj, .t = rem_plus_b, .f = rem },
    });
}

/// Computes IEEE-754 `@mod(a, b)` for soft-float `f80`/`f128` on AArch64 via
/// `__fmodx`/`fmodf128` and `__addxf3`/`__addtf3`. Uses exact bit-level NaN/zero/sign
/// checks matching `lowerCmpSoftF80`/`lowerCmpSoftF128` so NaN and `±0.0` are untouched
/// and unmasked upper bits in `f80.hi` cannot affect the adjustment predicate.
pub fn emitA64SoftFloatMod(
    self: *LowerCtx,
    is_f80: bool,
    a: @FieldType(LoweredVal, "pair128"),
    b: @FieldType(LoweredVal, "pair128"),
) LowerError!LoweredVal {
    const fmod_sym: [:0]const u8 = if (is_f80) "__fmodx" else "fmodf128";
    const add_sym: [:0]const u8 = if (is_f80) "__addxf3" else "__addtf3";
    const rem_val = try self.emitA64SoftFloatBinLibcall(fmod_sym, is_f80, a, b);
    const rem = rem_val.pair128;
    const rem_plus_b = (try self.emitA64SoftFloatBinLibcall(add_sym, is_f80, rem, b)).pair128;

    const zero = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 0);
    const exp_inf = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 0x7FFF);
    const one_i1 = try self.func.addIconst(self.gpa, self.cur_bb, .i1, 1);

    const classify = struct {
        fn f(
            ctx: *LowerCtx,
            is_f80_arg: bool,
            lo: InstId,
            hi: InstId,
            zero_: InstId,
            exp_inf_: InstId,
            one_i1_: InstId,
        ) LowerError!struct { active: InstId, sign: InstId } {
            if (is_f80_arg) {
                const es_mask = try ctx.func.addIconst(ctx.gpa, ctx.cur_bb, .i64, 0xFFFF);
                const frac_mask = try ctx.func.addIconst(ctx.gpa, ctx.cur_bb, .i64, 0x7FFF_FFFF_FFFF_FFFF);
                const sh_sign = try ctx.func.addIconst(ctx.gpa, ctx.cur_bb, .i64, 15);
                const es = try ctx.func.appendInst(ctx.gpa, ctx.cur_bb, .bit_and, .i64, .{ .bin = .{ .a = hi, .b = es_mask } });
                const exp = try ctx.func.appendInst(ctx.gpa, ctx.cur_bb, .bit_and, .i64, .{ .bin = .{ .a = es, .b = exp_inf_ } });
                const frac = try ctx.func.appendInst(ctx.gpa, ctx.cur_bb, .bit_and, .i64, .{ .bin = .{ .a = lo, .b = frac_mask } });
                const sbit = try ctx.func.appendInst(ctx.gpa, ctx.cur_bb, .shr_u, .i64, .{ .bin = .{ .a = es, .b = sh_sign } });
                const sign = try ctx.func.appendInst(ctx.gpa, ctx.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = sbit, .b = zero_ } });
                const is_exp_inf = try ctx.func.appendInst(ctx.gpa, ctx.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = exp, .b = exp_inf_ } });
                const has_frac = try ctx.func.appendInst(ctx.gpa, ctx.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = frac, .b = zero_ } });
                const is_nan = try ctx.func.appendInst(ctx.gpa, ctx.cur_bb, .bit_and, .i1, .{ .bin = .{ .a = is_exp_inf, .b = has_frac } });
                const exp_or_mant = try ctx.func.appendInst(ctx.gpa, ctx.cur_bb, .bit_or, .i64, .{ .bin = .{ .a = exp, .b = lo } });
                const is_zero = try ctx.func.appendInst(ctx.gpa, ctx.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = exp_or_mant, .b = zero_ } });
                const inactive = try ctx.func.appendInst(ctx.gpa, ctx.cur_bb, .bit_or, .i1, .{ .bin = .{ .a = is_nan, .b = is_zero } });
                const active = try ctx.func.appendInst(ctx.gpa, ctx.cur_bb, .bit_xor, .i1, .{ .bin = .{ .a = inactive, .b = one_i1_ } });
                return .{ .active = active, .sign = sign };
            }
            const abs_mask = try ctx.func.addIconst(ctx.gpa, ctx.cur_bb, .i64, 0x7FFF_FFFF_FFFF_FFFF);
            const mant_mask = try ctx.func.addIconst(ctx.gpa, ctx.cur_bb, .i64, 0x0000_FFFF_FFFF_FFFF);
            const sh_sign = try ctx.func.addIconst(ctx.gpa, ctx.cur_bb, .i64, 63);
            const sh_exp = try ctx.func.addIconst(ctx.gpa, ctx.cur_bb, .i64, 48);
            const abs_hi = try ctx.func.appendInst(ctx.gpa, ctx.cur_bb, .bit_and, .i64, .{ .bin = .{ .a = hi, .b = abs_mask } });
            const exp = try ctx.func.appendInst(ctx.gpa, ctx.cur_bb, .shr_u, .i64, .{ .bin = .{ .a = abs_hi, .b = sh_exp } });
            const mant_hi = try ctx.func.appendInst(ctx.gpa, ctx.cur_bb, .bit_and, .i64, .{ .bin = .{ .a = hi, .b = mant_mask } });
            const mant_or = try ctx.func.appendInst(ctx.gpa, ctx.cur_bb, .bit_or, .i64, .{ .bin = .{ .a = mant_hi, .b = lo } });
            const sbit = try ctx.func.appendInst(ctx.gpa, ctx.cur_bb, .shr_u, .i64, .{ .bin = .{ .a = hi, .b = sh_sign } });
            const sign = try ctx.func.appendInst(ctx.gpa, ctx.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = sbit, .b = zero_ } });
            const is_exp_inf = try ctx.func.appendInst(ctx.gpa, ctx.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = exp, .b = exp_inf_ } });
            const has_mant = try ctx.func.appendInst(ctx.gpa, ctx.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = mant_or, .b = zero_ } });
            const is_nan = try ctx.func.appendInst(ctx.gpa, ctx.cur_bb, .bit_and, .i1, .{ .bin = .{ .a = is_exp_inf, .b = has_mant } });
            const abs_or = try ctx.func.appendInst(ctx.gpa, ctx.cur_bb, .bit_or, .i64, .{ .bin = .{ .a = abs_hi, .b = lo } });
            const is_zero = try ctx.func.appendInst(ctx.gpa, ctx.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = abs_or, .b = zero_ } });
            const inactive = try ctx.func.appendInst(ctx.gpa, ctx.cur_bb, .bit_or, .i1, .{ .bin = .{ .a = is_nan, .b = is_zero } });
            const active = try ctx.func.appendInst(ctx.gpa, ctx.cur_bb, .bit_xor, .i1, .{ .bin = .{ .a = inactive, .b = one_i1_ } });
            return .{ .active = active, .sign = sign };
        }
    }.f;

    const dr = try classify(self, is_f80, rem.lo, rem.hi, zero, exp_inf, one_i1);
    const db = try classify(self, is_f80, b.lo, b.hi, zero, exp_inf, one_i1);
    const both_active = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, .i1, .{ .bin = .{ .a = dr.active, .b = db.active } });
    const opp_sign = try self.func.appendInst(self.gpa, self.cur_bb, .bit_xor, .i1, .{ .bin = .{ .a = dr.sign, .b = db.sign } });
    const adj = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, .i1, .{ .bin = .{ .a = both_active, .b = opp_sign } });
    const out_lo = try self.func.appendInst(self.gpa, self.cur_bb, .select, .i64, .{ .select = .{ .cond = adj, .t = rem_plus_b.lo, .f = rem.lo } });
    const out_hi = try self.func.appendInst(self.gpa, self.cur_bb, .select, .i64, .{ .select = .{ .cond = adj, .t = rem_plus_b.hi, .f = rem.hi } });
    return .{ .pair128 = .{ .lo = out_lo, .hi = out_hi } };
}

/// Lowers `float_from_int` on AArch64 when the destination is `f16`/`f80`/`f128` or the
/// source is a `65..128`-bit integer pair. Returns `null` to fall back to the generic scalar path.
///
/// For `f16` with `<= 53`-bit integer sources, converts via `.f64` and `emitFloatToF16(.f64)`
/// because `f64` represents every `<= 53`-bit integer exactly (zero double rounding, zero
/// libcalls). Larger integers (canonicalized to 128 bits via `canonPairHi` when `65..127`-bit)
/// and `f80`/`f128` destinations call the matching `compiler_rt` `__float*` builtin.
pub fn emitA64FloatFromInt(
    self: *LowerCtx,
    src_ty: Type,
    dst_ty: Type,
    operand: Air.Inst.Ref,
) LowerError!?LoweredVal {
    if (src_ty.zigTypeTag(self.zcu) != .int) return null;
    if (dst_ty.zigTypeTag(self.zcu) != .float) return null;
    const target = self.zcu.getTarget();
    const is_be = target.cpu.arch.endian() == .big;
    const src_info = src_ty.intInfo(self.zcu);
    const src_bits = src_info.bits;
    const signed = src_info.signedness == .signed;

    if (self.isScalarF16(dst_ty)) {
        if (src_bits <= 53) {
            const raw = try self.lowerScalarRef(operand);
            const raw_ty = self.func.instConst(raw).ty;
            const a = try self.canonOddIfNeeded(raw, src_ty, raw_ty);
            const op: ir.Opcode = if (signed) .int_to_float_s else .int_to_float_u;
            const f = try self.func.appendInst(self.gpa, self.cur_bb, op, .f64, .{ .un = .{ .a = a } });
            return .{ .scalar = try self.emitFloatToF16(f, .f64) };
        }
        if (!self.isA64F16(dst_ty)) return null;
        if (src_bits <= 64) {
            const raw = try self.lowerScalarRef(operand);
            const raw_ty = self.func.instConst(raw).ty;
            const canon = try self.canonOddIfNeeded(raw, src_ty, raw_ty);
            const a = if (raw_ty == .i64)
                canon
            else
                try self.func.appendInst(self.gpa, self.cur_bb, if (signed) .sext else .zext, .i64, .{ .un = .{ .a = canon } });
            const sym_name: [:0]const u8 = if (signed) "__floatdihf" else "__floatundihf";
            const sym_id = try self.func.addExternSym(self.gpa, sym_name);
            const vr = try self.func.addCall(self.gpa, self.cur_bb, .v128, .extern_sym, sym_id, 0, &.{a});
            const h = try self.func.appendInst(self.gpa, self.cur_bb, .vextract, .i16, .{
                .vextract = .{ .a = vr, .elem = .i16, .lane = 0 },
            });
            return .{ .scalar = h };
        }
        if (src_bits > 64 and src_bits <= 128) {
            const sym_name: [:0]const u8 = if (signed) "__floattihf" else "__floatuntihf";
            const sym_id = try self.func.addExternSym(self.gpa, sym_name);
            const v = try self.lowerRef(operand);
            if (v != .pair128) return self.fail("f2i_src");
            const hi = try self.canonPairHi(v.pair128.hi, src_bits, signed);
            const args = if (is_be) [2]InstId{ hi, v.pair128.lo } else [2]InstId{ v.pair128.lo, hi };
            const vr = try self.func.addCall(self.gpa, self.cur_bb, .v128, .extern_sym, sym_id, 0, &args);
            const h = try self.func.appendInst(self.gpa, self.cur_bb, .vextract, .i16, .{
                .vextract = .{ .a = vr, .elem = .i16, .lane = 0 },
            });
            return .{ .scalar = h };
        }
        return null;
    }

    if (self.isA64F80(dst_ty) or self.isA64F128(dst_ty)) {
        const is_f80 = self.isA64F80(dst_ty);
        if (src_bits <= 32) {
            const raw = try self.lowerScalarRef(operand);
            const raw_ty = self.func.instConst(raw).ty;
            const canon = try self.canonOddIfNeeded(raw, src_ty, raw_ty);
            const a = if (raw_ty == .i32)
                canon
            else
                try self.func.appendInst(self.gpa, self.cur_bb, if (signed) .sext else .zext, .i32, .{ .un = .{ .a = canon } });
            const sym_name: [:0]const u8 = if (is_f80)
                (if (signed) "__floatsixf" else "__floatunsixf")
            else
                (if (signed) "__floatsitf" else "__floatunsitf");
            return try self.emitA64SoftFloatPairRet(sym_name, is_f80, &.{a});
        }
        if (src_bits <= 64) {
            const raw = try self.lowerScalarRef(operand);
            const raw_ty = self.func.instConst(raw).ty;
            const canon = try self.canonOddIfNeeded(raw, src_ty, raw_ty);
            const a = if (raw_ty == .i64)
                canon
            else
                try self.func.appendInst(self.gpa, self.cur_bb, if (signed) .sext else .zext, .i64, .{ .un = .{ .a = canon } });
            const sym_name: [:0]const u8 = if (is_f80)
                (if (signed) "__floatdixf" else "__floatundixf")
            else
                (if (signed) "__floatditf" else "__floatunditf");
            return try self.emitA64SoftFloatPairRet(sym_name, is_f80, &.{a});
        }
        if (src_bits > 64 and src_bits <= 128) {
            const v = try self.lowerRef(operand);
            if (v != .pair128) return self.fail("f2i_src");
            const hi = try self.canonPairHi(v.pair128.hi, src_bits, signed);
            const args = if (is_be) [2]InstId{ hi, v.pair128.lo } else [2]InstId{ v.pair128.lo, hi };
            const sym_name: [:0]const u8 = if (is_f80)
                (if (signed) "__floattixf" else "__floatuntixf")
            else
                (if (signed) "__floattitf" else "__floatuntitf");
            return try self.emitA64SoftFloatPairRet(sym_name, is_f80, &args);
        }
        return null;
    }

    if (src_bits > 64 and src_bits <= 128) {
        const dst_sty = self.mapScalarType(dst_ty) orelse return null;
        if (dst_sty != .f32 and dst_sty != .f64) return null;
        const v = try self.lowerRef(operand);
        if (v != .pair128) return self.fail("f2i_src");
        const hi = try self.canonPairHi(v.pair128.hi, src_bits, signed);
        const args = if (is_be) [2]InstId{ hi, v.pair128.lo } else [2]InstId{ v.pair128.lo, hi };
        const sym_name: [:0]const u8 = if (dst_sty == .f32)
            (if (signed) "__floattisf" else "__floatuntisf")
        else
            (if (signed) "__floattidf" else "__floatuntidf");
        const sym_id = try self.func.addExternSym(self.gpa, sym_name);
        return .{ .scalar = try self.func.addCall(self.gpa, self.cur_bb, dst_sty, .extern_sym, sym_id, 0, &args) };
    }
    return null;
}

/// Lowers `int_from_float` / `int_from_float_optimized` on AArch64 when the source is
/// `f16`/`f80`/`f128` or the destination is a `65..128`-bit integer pair. Returns `null`
/// to fall back to the generic scalar path.
///
/// For `f16` -> `<= 64`-bit integers, widens via `emitF16ToF32` (exact for all `f16`
/// values) and uses hardware `fcvtzs`/`fcvtzu`. All other combinations call the matching
/// `compiler_rt` `__fix*` builtin, canonicalizing the upper limb via `canonPairHi` when
/// `dst_bits` is `65..127`.
pub fn emitA64IntFromFloat(
    self: *LowerCtx,
    src_ty: Type,
    dst_ty: Type,
    operand: Air.Inst.Ref,
) LowerError!?LoweredVal {
    if (src_ty.zigTypeTag(self.zcu) != .float) return null;
    if (dst_ty.zigTypeTag(self.zcu) != .int) return null;
    const target = self.zcu.getTarget();
    const is_be = target.cpu.arch.endian() == .big;
    const dst_info = dst_ty.intInfo(self.zcu);
    const dst_bits = dst_info.bits;
    const signed = dst_info.signedness == .signed;

    if (self.isScalarF16(src_ty)) {
        if (dst_bits <= 64) {
            const dst_sty = self.mapScalarType(dst_ty) orelse return null;
            const f = try self.emitF16ToF32(try self.lowerScalarRef(operand));
            const op: ir.Opcode = if (signed) .float_to_int_s else .float_to_int_u;
            const raw = try self.func.appendInst(self.gpa, self.cur_bb, op, dst_sty, .{ .un = .{ .a = f } });
            return .{ .scalar = try self.canonOddIfNeeded(raw, dst_ty, dst_sty) };
        }
        if (!self.isA64F16(src_ty)) return null;
        if (dst_bits > 64 and dst_bits <= 128) {
            const vh = try self.emitPackA64F16Ret(try self.lowerScalarRef(operand));
            const sym_name: [:0]const u8 = if (signed) "__fixhfti" else "__fixunshfti";
            const sym_id = try self.func.addExternSym(self.gpa, sym_name);
            const r0 = try self.func.addCall(self.gpa, self.cur_bb, .i64, .extern_sym, sym_id, 0, &.{vh});
            const r1 = try self.func.appendInst(self.gpa, self.cur_bb, .call_ret2, .i64, .{
                .un = .{ .a = r0 },
            });
            const lo = if (is_be) r1 else r0;
            const hi = try self.canonPairHi(if (is_be) r0 else r1, dst_bits, signed);
            return .{ .pair128 = .{ .lo = lo, .hi = hi } };
        }
        return null;
    }

    if (self.isA64F80(src_ty) or self.isA64F128(src_ty)) {
        const is_f80 = self.isA64F80(src_ty);
        const v = try self.lowerRef(operand);
        if (v != .pair128) return self.fail("i2f_src");
        var args_buf: [2]InstId = undefined;
        var arg_count: usize = 0;
        if (is_f80) {
            args_buf[0] = v.pair128.lo;
            args_buf[1] = try self.emitMaskF80Hi(v.pair128.hi);
            arg_count = 2;
        } else if (std.zig.target.compilerRtFloatAbi(target, 128) == .soft) {
            args_buf[0] = if (is_be) v.pair128.hi else v.pair128.lo;
            args_buf[1] = if (is_be) v.pair128.lo else v.pair128.hi;
            arg_count = 2;
        } else {
            args_buf[0] = try self.emitPackA64F128Ret(v.pair128.lo, v.pair128.hi);
            arg_count = 1;
        }
        const args = args_buf[0..arg_count];

        if (dst_bits <= 32) {
            const dst_sty = self.mapScalarType(dst_ty) orelse return null;
            const sym_name: [:0]const u8 = if (is_f80)
                (if (signed) "__fixxfsi" else "__fixunsxfsi")
            else
                (if (signed) "__fixtfsi" else "__fixunstfsi");
            const sym_id = try self.func.addExternSym(self.gpa, sym_name);
            const r = try self.func.addCall(self.gpa, self.cur_bb, .i32, .extern_sym, sym_id, 0, args);
            const raw = if (dst_sty == .i32) r else try self.func.appendInst(self.gpa, self.cur_bb, .trunc, dst_sty, .{ .un = .{ .a = r } });
            return .{ .scalar = try self.canonOddIfNeeded(raw, dst_ty, dst_sty) };
        }
        if (dst_bits <= 64) {
            const dst_sty = self.mapScalarType(dst_ty) orelse return null;
            const sym_name: [:0]const u8 = if (is_f80)
                (if (signed) "__fixxfdi" else "__fixunsxfdi")
            else
                (if (signed) "__fixtfdi" else "__fixunstfdi");
            const sym_id = try self.func.addExternSym(self.gpa, sym_name);
            const r = try self.func.addCall(self.gpa, self.cur_bb, .i64, .extern_sym, sym_id, 0, args);
            const raw = if (dst_sty == .i64) r else try self.func.appendInst(self.gpa, self.cur_bb, .trunc, dst_sty, .{ .un = .{ .a = r } });
            return .{ .scalar = try self.canonOddIfNeeded(raw, dst_ty, dst_sty) };
        }
        if (dst_bits > 64 and dst_bits <= 128) {
            const sym_name: [:0]const u8 = if (is_f80)
                (if (signed) "__fixxfti" else "__fixunsxfti")
            else
                (if (signed) "__fixtfti" else "__fixunstfti");
            const sym_id = try self.func.addExternSym(self.gpa, sym_name);
            const r0 = try self.func.addCall(self.gpa, self.cur_bb, .i64, .extern_sym, sym_id, 0, args);
            const r1 = try self.func.appendInst(self.gpa, self.cur_bb, .call_ret2, .i64, .{
                .un = .{ .a = r0 },
            });
            const lo = if (is_be) r1 else r0;
            const hi = try self.canonPairHi(if (is_be) r0 else r1, dst_bits, signed);
            return .{ .pair128 = .{ .lo = lo, .hi = hi } };
        }
        return null;
    }

    if (dst_bits > 64 and dst_bits <= 128) {
        const src_sty = self.mapScalarType(src_ty) orelse return null;
        if (src_sty != .f32 and src_sty != .f64) return null;
        const a = try self.lowerScalarRef(operand);
        const sym_name: [:0]const u8 = if (src_sty == .f32)
            (if (signed) "__fixsfti" else "__fixunssfti")
        else
            (if (signed) "__fixdfti" else "__fixunsdfti");
        const sym_id = try self.func.addExternSym(self.gpa, sym_name);
        const r0 = try self.func.addCall(self.gpa, self.cur_bb, .i64, .extern_sym, sym_id, 0, &.{a});
        const r1 = try self.func.appendInst(self.gpa, self.cur_bb, .call_ret2, .i64, .{
            .un = .{ .a = r0 },
        });
        const lo = if (is_be) r1 else r0;
        const hi = try self.canonPairHi(if (is_be) r0 else r1, dst_bits, signed);
        return .{ .pair128 = .{ .lo = lo, .hi = hi } };
    }
    return null;
}

/// Lowers binary `f80`/`f128` arithmetic (`add`/`sub`/`mul`/`div`) on AArch64 to a
/// direct `.extern_sym` call to the corresponding `compiler_rt` builtin (`__addxf3`,
/// `__addtf3`, etc.), respecting `std.zig.target.compilerRtFloatAbi` for both `.soft`
/// (`x0:x1`, `x2:x3` -> `x0:x1`) and `.hard` (`v0`, `v1` -> `v0`) ABIs.
pub fn emitA64SoftFloatBinLibcall(
    self: *LowerCtx,
    sym_name: [:0]const u8,
    is_f80: bool,
    a: @FieldType(LoweredVal, "pair128"),
    b: @FieldType(LoweredVal, "pair128"),
) LowerError!LoweredVal {
    const target = self.zcu.getTarget();
    const is_soft = std.zig.target.compilerRtFloatAbi(target, if (is_f80) 80 else 128) == .soft;
    const sym_id = try self.func.addExternSym(self.gpa, sym_name);

    if (is_soft) {
        const is_be = !is_f80 and target.cpu.arch.endian() == .big;
        const a_hi = if (is_f80) try self.emitMaskF80Hi(a.hi) else a.hi;
        const b_hi = if (is_f80) try self.emitMaskF80Hi(b.hi) else b.hi;
        const args = if (is_be)
            [4]InstId{ a_hi, a.lo, b_hi, b.lo }
        else
            [4]InstId{ a.lo, a_hi, b.lo, b_hi };
        const r0 = try self.func.addCall(self.gpa, self.cur_bb, .i64, .extern_sym, sym_id, 0, &args);
        const r1 = try self.func.appendInst(self.gpa, self.cur_bb, .call_ret2, .i64, .{
            .un = .{ .a = r0 },
        });
        if (is_be) {
            return .{ .pair128 = .{ .lo = r1, .hi = r0 } };
        }
        return .{ .pair128 = .{ .lo = r0, .hi = if (is_f80) try self.emitMaskF80Hi(r1) else r1 } };
    }

    // Hard ABI for `f128` (e.g. `aarch64-linux`): `q0`/`q1` -> `q0`.
    const va = try self.emitPackA64F128Ret(a.lo, a.hi);
    const vb = try self.emitPackA64F128Ret(b.lo, b.hi);
    const vr = try self.func.addCall(self.gpa, self.cur_bb, .v128, .extern_sym, sym_id, 0, &.{ va, vb });
    const lo = try self.func.appendInst(self.gpa, self.cur_bb, .vextract, .i64, .{
        .vextract = .{ .a = vr, .elem = .i64, .lane = 0 },
    });
    const hi = try self.func.appendInst(self.gpa, self.cur_bb, .vextract, .i64, .{
        .vextract = .{ .a = vr, .elem = .i64, .lane = 1 },
    });
    return .{ .pair128 = .{ .lo = lo, .hi = hi } };
}

/// Lowers ternary `f80`/`f128` fused multiply-add (`mul_add`) on AArch64 to the exact
/// `compiler_rt` symbol (`__fmax`/`fmaf128`), honoring `compilerRtFloatAbi` for `.soft`
/// (`x0:x1`, `x2:x3`, `x4:x5`) and `.hard` (`q0`, `q1`, `q2`).
pub fn emitA64SoftFloatTerLibcall(
    self: *LowerCtx,
    sym_name: [:0]const u8,
    is_f80: bool,
    a: @FieldType(LoweredVal, "pair128"),
    b: @FieldType(LoweredVal, "pair128"),
    c: @FieldType(LoweredVal, "pair128"),
) LowerError!LoweredVal {
    const target = self.zcu.getTarget();
    const is_soft = std.zig.target.compilerRtFloatAbi(target, if (is_f80) 80 else 128) == .soft;
    if (is_soft) {
        const is_be = !is_f80 and target.cpu.arch.endian() == .big;
        const a_hi = if (is_f80) try self.emitMaskF80Hi(a.hi) else a.hi;
        const b_hi = if (is_f80) try self.emitMaskF80Hi(b.hi) else b.hi;
        const c_hi = if (is_f80) try self.emitMaskF80Hi(c.hi) else c.hi;
        const args = if (is_be)
            [6]InstId{ a_hi, a.lo, b_hi, b.lo, c_hi, c.lo }
        else
            [6]InstId{ a.lo, a_hi, b.lo, b_hi, c.lo, c_hi };
        return self.emitA64SoftFloatPairRet(sym_name, is_f80, &args);
    }
    const va = try self.emitPackA64F128Ret(a.lo, a.hi);
    const vb = try self.emitPackA64F128Ret(b.lo, b.hi);
    const vc = try self.emitPackA64F128Ret(c.lo, c.hi);
    return self.emitA64SoftFloatPairRet(sym_name, is_f80, &.{ va, vb, vc });
}

/// Lowers `fpext`/`fptrunc` when either source or destination is `f80` or `f128` on AArch64
/// via a `.extern_sym` call to the exact `compiler_rt` conversion builtin (`__extend*`,
/// `__trunc*`), honoring `compilerRtFloatAbi` and `f16Conv` (`.hard` on AArch64).
pub fn emitA64SoftFloatCastLibcall(
    self: *LowerCtx,
    src_ty: Type,
    dst_ty: Type,
    operand: Air.Inst.Ref,
) LowerError!LoweredVal {
    const target = self.zcu.getTarget();
    if (src_ty.zigTypeTag(self.zcu) != .float or dst_ty.zigTypeTag(self.zcu) != .float) {
        return self.fail("fpcast_nonfloat");
    }
    const src_bits = src_ty.floatBits(target);
    const dst_bits = dst_ty.floatBits(target);
    if (src_bits == dst_bits) {
        return self.lowerRef(operand);
    }

    const sym_name: [:0]const u8 = switch (src_bits) {
        16 => switch (dst_bits) {
            80 => "__extendhfxf2",
            128 => "__extendhftf2",
            else => return self.fail("fpcast_dst"),
        },
        32 => switch (dst_bits) {
            80 => "__extendsfxf2",
            128 => "__extendsftf2",
            else => return self.fail("fpcast_dst"),
        },
        64 => switch (dst_bits) {
            80 => "__extenddfxf2",
            128 => "__extenddftf2",
            else => return self.fail("fpcast_dst"),
        },
        80 => switch (dst_bits) {
            16 => "__truncxfhf2",
            32 => "__truncxfsf2",
            64 => "__truncxfdf2",
            128 => "__extendxftf2",
            else => return self.fail("fpcast_dst"),
        },
        128 => switch (dst_bits) {
            16 => "__trunctfhf2",
            32 => "__trunctfsf2",
            64 => "__trunctfdf2",
            80 => "__trunctfxf2",
            else => return self.fail("fpcast_dst"),
        },
        else => return self.fail("fpcast_src"),
    };

    const src_val = try self.lowerRef(operand);
    const is_be = target.cpu.arch.endian() == .big;
    var args_buf: [2]InstId = undefined;
    var arg_count: usize = 0;

    switch (src_bits) {
        16 => {
            if (src_val != .scalar) return self.fail("fpcast_src");
            args_buf[0] = try self.emitPackA64F16Ret(src_val.scalar);
            arg_count = 1;
        },
        32, 64 => {
            if (src_val != .scalar) return self.fail("fpcast_src");
            args_buf[0] = src_val.scalar;
            arg_count = 1;
        },
        80 => {
            if (src_val != .pair128) return self.fail("fpcast_src");
            args_buf[0] = src_val.pair128.lo;
            args_buf[1] = try self.emitMaskF80Hi(src_val.pair128.hi);
            arg_count = 2;
        },
        128 => {
            if (src_val != .pair128) return self.fail("fpcast_src");
            if (std.zig.target.compilerRtFloatAbi(target, 128) == .soft) {
                args_buf[0] = if (is_be) src_val.pair128.hi else src_val.pair128.lo;
                args_buf[1] = if (is_be) src_val.pair128.lo else src_val.pair128.hi;
                arg_count = 2;
            } else {
                args_buf[0] = try self.emitPackA64F128Ret(src_val.pair128.lo, src_val.pair128.hi);
                arg_count = 1;
            }
        },
        else => unreachable,
    }

    const sym_id = try self.func.addExternSym(self.gpa, sym_name);
    switch (dst_bits) {
        16 => {
            const vr = try self.func.addCall(self.gpa, self.cur_bb, .v128, .extern_sym, sym_id, 0, args_buf[0..arg_count]);
            const h = try self.func.appendInst(self.gpa, self.cur_bb, .vextract, .i16, .{
                .vextract = .{ .a = vr, .elem = .i16, .lane = 0 },
            });
            return .{ .scalar = h };
        },
        32 => {
            const r = try self.func.addCall(self.gpa, self.cur_bb, .f32, .extern_sym, sym_id, 0, args_buf[0..arg_count]);
            return .{ .scalar = r };
        },
        64 => {
            const r = try self.func.addCall(self.gpa, self.cur_bb, .f64, .extern_sym, sym_id, 0, args_buf[0..arg_count]);
            return .{ .scalar = r };
        },
        80 => {
            const r0 = try self.func.addCall(self.gpa, self.cur_bb, .i64, .extern_sym, sym_id, 0, args_buf[0..arg_count]);
            const r1 = try self.func.appendInst(self.gpa, self.cur_bb, .call_ret2, .i64, .{
                .un = .{ .a = r0 },
            });
            return .{ .pair128 = .{ .lo = r0, .hi = try self.emitMaskF80Hi(r1) } };
        },
        128 => {
            if (std.zig.target.compilerRtFloatAbi(target, 128) == .soft) {
                const r0 = try self.func.addCall(self.gpa, self.cur_bb, .i64, .extern_sym, sym_id, 0, args_buf[0..arg_count]);
                const r1 = try self.func.appendInst(self.gpa, self.cur_bb, .call_ret2, .i64, .{
                    .un = .{ .a = r0 },
                });
                return if (is_be)
                    .{ .pair128 = .{ .lo = r1, .hi = r0 } }
                else
                    .{ .pair128 = .{ .lo = r0, .hi = r1 } };
            }
            const vr = try self.func.addCall(self.gpa, self.cur_bb, .v128, .extern_sym, sym_id, 0, args_buf[0..arg_count]);
            const lo = try self.func.appendInst(self.gpa, self.cur_bb, .vextract, .i64, .{
                .vextract = .{ .a = vr, .elem = .i64, .lane = 0 },
            });
            const hi = try self.func.appendInst(self.gpa, self.cur_bb, .vextract, .i64, .{
                .vextract = .{ .a = vr, .elem = .i64, .lane = 1 },
            });
            return .{ .pair128 = .{ .lo = lo, .hi = hi } };
        },
        else => unreachable,
    }
}

/// Emits branchless, zero-libcall IEEE-754 comparison for soft-float types
/// (`f16`, `f80`, `f128`) given pre-decomposed NaN/zero/sign flags (`.i1`) and
/// unsigned magnitude ordering (`.i1`). Sharing this logic guarantees identical
/// signed-zero and NaN semantics across all three formats and keeps `compiler_rt`
/// free of recursive soft-float libcalls.
pub fn emitSoftFloatCmp(
    self: *LowerCtx,
    tag: Air.Inst.Tag,
    a_nan: InstId,
    b_nan: InstId,
    a_zero: InstId,
    b_zero: InstId,
    a_sign: InstId,
    b_sign: InstId,
    mag_eq: InstId,
    mag_lt: InstId,
    mag_gt: InstId,
) LowerError!InstId {
    const one = try self.func.addIconst(self.gpa, self.cur_bb, .i1, 1);
    const either_nan = try self.func.appendInst(self.gpa, self.cur_bb, .bit_or, .i1, .{ .bin = .{ .a = a_nan, .b = b_nan } });
    const no_nan = try self.func.appendInst(self.gpa, self.cur_bb, .bit_xor, .i1, .{ .bin = .{ .a = either_nan, .b = one } });
    const both_zero = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, .i1, .{ .bin = .{ .a = a_zero, .b = b_zero } });
    const same_sign = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = a_sign, .b = b_sign } });
    const diff_sign = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = a_sign, .b = b_sign } });

    const emitEq = struct {
        fn f(ctx: *LowerCtx, no_nan_: InstId, both_zero_: InstId, same_sign_: InstId, mag_eq_: InstId) LowerError!InstId {
            const same_bits = try ctx.func.appendInst(ctx.gpa, ctx.cur_bb, .bit_and, .i1, .{ .bin = .{ .a = mag_eq_, .b = same_sign_ } });
            const raw_eq = try ctx.func.appendInst(ctx.gpa, ctx.cur_bb, .bit_or, .i1, .{ .bin = .{ .a = both_zero_, .b = same_bits } });
            return ctx.func.appendInst(ctx.gpa, ctx.cur_bb, .bit_and, .i1, .{ .bin = .{ .a = no_nan_, .b = raw_eq } });
        }
    }.f;

    const emitOrd = struct {
        fn f(
            ctx: *LowerCtx,
            no_nan_: InstId,
            both_zero_: InstId,
            diff_sign_: InstId,
            one_: InstId,
            first_sign: InstId,
            first_mag_lt: InstId,
            first_mag_gt: InstId,
        ) LowerError!InstId {
            // With matching signs: positive values compare `|a| < |b|`, negative
            // values reverse to `|a| > |b|`. With differing signs (and not both zero),
            // `first < second` iff `first` is negative.
            const not_both_zero = try ctx.func.appendInst(ctx.gpa, ctx.cur_bb, .bit_xor, .i1, .{ .bin = .{ .a = both_zero_, .b = one_ } });
            const ordered = try ctx.func.appendInst(ctx.gpa, ctx.cur_bb, .bit_and, .i1, .{ .bin = .{ .a = no_nan_, .b = not_both_zero } });
            const same_sign_lt = try ctx.func.appendInst(ctx.gpa, ctx.cur_bb, .select, .i1, .{
                .select = .{ .cond = first_sign, .t = first_mag_gt, .f = first_mag_lt },
            });
            const raw_lt = try ctx.func.appendInst(ctx.gpa, ctx.cur_bb, .select, .i1, .{
                .select = .{ .cond = diff_sign_, .t = first_sign, .f = same_sign_lt },
            });
            return ctx.func.appendInst(ctx.gpa, ctx.cur_bb, .bit_and, .i1, .{ .bin = .{ .a = ordered, .b = raw_lt } });
        }
    }.f;

    return switch (tag) {
        .cmp_eq, .cmp_eq_optimized => emitEq(self, no_nan, both_zero, same_sign, mag_eq),
        .cmp_neq, .cmp_neq_optimized => blk: {
            const eq = try emitEq(self, no_nan, both_zero, same_sign, mag_eq);
            break :blk self.func.appendInst(self.gpa, self.cur_bb, .bit_xor, .i1, .{ .bin = .{ .a = eq, .b = one } });
        },
        .cmp_lt, .cmp_lt_optimized => emitOrd(self, no_nan, both_zero, diff_sign, one, a_sign, mag_lt, mag_gt),
        .cmp_lte, .cmp_lte_optimized => blk: {
            const lt = try emitOrd(self, no_nan, both_zero, diff_sign, one, a_sign, mag_lt, mag_gt);
            const eq = try emitEq(self, no_nan, both_zero, same_sign, mag_eq);
            break :blk self.func.appendInst(self.gpa, self.cur_bb, .bit_or, .i1, .{ .bin = .{ .a = lt, .b = eq } });
        },
        .cmp_gt, .cmp_gt_optimized => emitOrd(self, no_nan, both_zero, diff_sign, one, b_sign, mag_gt, mag_lt),
        .cmp_gte, .cmp_gte_optimized => blk: {
            const gt = try emitOrd(self, no_nan, both_zero, diff_sign, one, b_sign, mag_gt, mag_lt);
            const eq = try emitEq(self, no_nan, both_zero, same_sign, mag_eq);
            break :blk self.func.appendInst(self.gpa, self.cur_bb, .bit_or, .i1, .{ .bin = .{ .a = gt, .b = eq } });
        },
        else => unreachable,
    };
}

/// Computes unsigned `(hi, lo)` magnitude relations (`mag_eq`, `mag_lt`, `mag_gt`)
/// for decomposed `f128`/`f80` pairs.
pub fn emitPairMagCmp(
    self: *LowerCtx,
    a_hi: InstId,
    a_lo: InstId,
    b_hi: InstId,
    b_lo: InstId,
) LowerError!struct { eq: InstId, lt: InstId, gt: InstId } {
    const hi_eq = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = a_hi, .b = b_hi } });
    const lo_eq = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = a_lo, .b = b_lo } });
    const mag_eq = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, .i1, .{ .bin = .{ .a = hi_eq, .b = lo_eq } });
    const hi_lt = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = a_hi, .b = b_hi } });
    const lo_lt = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = a_lo, .b = b_lo } });
    const mag_lt = try self.func.appendInst(self.gpa, self.cur_bb, .select, .i1, .{ .select = .{ .cond = hi_eq, .t = lo_lt, .f = hi_lt } });
    const hi_gt = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ugt, .a = a_hi, .b = b_hi } });
    const lo_gt = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ugt, .a = a_lo, .b = b_lo } });
    const mag_gt = try self.func.appendInst(self.gpa, self.cur_bb, .select, .i1, .{ .select = .{ .cond = hi_eq, .t = lo_gt, .f = hi_gt } });
    return .{ .eq = mag_eq, .lt = mag_lt, .gt = mag_gt };
}

const SoftFloatDecomp = struct {
    mag_hi: InstId,
    sign: InstId,
    is_nan: InstId,
    is_zero: InstId,
};

/// Decomposes an `f128` `(lo, hi)` pair into unsigned magnitude high limb, sign, NaN, and zero flags.
pub fn decomposeSoftF128(self: *LowerCtx, lo: InstId, hi: InstId) LowerError!SoftFloatDecomp {
    const zero = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 0);
    const abs_mask = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 0x7FFF_FFFF_FFFF_FFFF);
    const mant_mask = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 0x0000_FFFF_FFFF_FFFF);
    const exp_inf = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 0x7FFF);
    const sh_sign = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 63);
    const sh_exp = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 48);

    const sign_bit = try self.func.appendInst(self.gpa, self.cur_bb, .shr_u, .i64, .{ .bin = .{ .a = hi, .b = sh_sign } });
    const sign = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = sign_bit, .b = zero } });
    const abs_hi = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, .i64, .{ .bin = .{ .a = hi, .b = abs_mask } });
    const exp = try self.func.appendInst(self.gpa, self.cur_bb, .shr_u, .i64, .{ .bin = .{ .a = abs_hi, .b = sh_exp } });
    const mant_hi = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, .i64, .{ .bin = .{ .a = abs_hi, .b = mant_mask } });
    const mant_any = try self.func.appendInst(self.gpa, self.cur_bb, .bit_or, .i64, .{ .bin = .{ .a = mant_hi, .b = lo } });
    const is_exp_inf = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = exp, .b = exp_inf } });
    const has_mant = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = mant_any, .b = zero } });
    const is_nan = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, .i1, .{ .bin = .{ .a = is_exp_inf, .b = has_mant } });
    const abs_or_lo = try self.func.appendInst(self.gpa, self.cur_bb, .bit_or, .i64, .{ .bin = .{ .a = abs_hi, .b = lo } });
    const is_zero = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = abs_or_lo, .b = zero } });
    return .{ .mag_hi = abs_hi, .sign = sign, .is_nan = is_nan, .is_zero = is_zero };
}

/// Decomposes an `f80` `(mant, exp_sign)` pair into masked exponent, sign, NaN, and zero flags.
/// Masks `hi` to 16 bits so any junk upper 48 bits in the container register cannot affect
/// sign, exponent, zero, or NaN classification.
pub fn decomposeSoftF80(self: *LowerCtx, mant: InstId, hi: InstId) LowerError!SoftFloatDecomp {
    const zero = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 0);
    const es_mask = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 0xFFFF);
    const exp_mask = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 0x7FFF);
    const frac_mask = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 0x7FFF_FFFF_FFFF_FFFF);
    const sh_sign = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 15);

    const es = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, .i64, .{ .bin = .{ .a = hi, .b = es_mask } });
    const sign_bit = try self.func.appendInst(self.gpa, self.cur_bb, .shr_u, .i64, .{ .bin = .{ .a = es, .b = sh_sign } });
    const sign = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = sign_bit, .b = zero } });
    const exp = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, .i64, .{ .bin = .{ .a = es, .b = exp_mask } });
    const frac = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, .i64, .{ .bin = .{ .a = mant, .b = frac_mask } });
    const is_exp_inf = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = exp, .b = exp_mask } });
    const has_frac = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = frac, .b = zero } });
    const is_nan = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, .i1, .{ .bin = .{ .a = is_exp_inf, .b = has_frac } });
    const exp_or_mant = try self.func.appendInst(self.gpa, self.cur_bb, .bit_or, .i64, .{ .bin = .{ .a = exp, .b = mant } });
    const is_zero = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = exp_or_mant, .b = zero } });
    return .{ .mag_hi = exp, .sign = sign, .is_nan = is_nan, .is_zero = is_zero };
}

/// Lowers AArch64 `f128` comparisons via branchless integer operations on `(lo, hi)`.
pub fn lowerCmpSoftF128(self: *LowerCtx, tag: Air.Inst.Tag, lhs_ref: Air.Inst.Ref, rhs_ref: Air.Inst.Ref) LowerError!InstId {
    const a = try self.lowerPair128Ref(lhs_ref);
    const b = try self.lowerPair128Ref(rhs_ref);
    const da = try self.decomposeSoftF128(a.lo, a.hi);
    const db = try self.decomposeSoftF128(b.lo, b.hi);
    const mag = try self.emitPairMagCmp(da.mag_hi, a.lo, db.mag_hi, b.lo);
    return self.emitSoftFloatCmp(tag, da.is_nan, db.is_nan, da.is_zero, db.is_zero, da.sign, db.sign, mag.eq, mag.lt, mag.gt);
}

/// Lowers AArch64 `f80` comparisons via branchless integer operations on `(mant, exp_sign)`.
pub fn lowerCmpSoftF80(self: *LowerCtx, tag: Air.Inst.Tag, lhs_ref: Air.Inst.Ref, rhs_ref: Air.Inst.Ref) LowerError!InstId {
    const a = try self.lowerPair128Ref(lhs_ref);
    const b = try self.lowerPair128Ref(rhs_ref);
    const da = try self.decomposeSoftF80(a.lo, a.hi);
    const db = try self.decomposeSoftF80(b.lo, b.hi);
    const mag = try self.emitPairMagCmp(da.mag_hi, a.lo, db.mag_hi, b.lo);
    return self.emitSoftFloatCmp(tag, da.is_nan, db.is_nan, da.is_zero, db.is_zero, da.sign, db.sign, mag.eq, mag.lt, mag.gt);
}

/// Lowers AArch64 `f80`/`f128` `@min`/`@max` via branchless IEEE-754 `minNum`/`maxNum`:
/// if one operand is NaN the other is returned; for `±0.0`, `@min` returns `-0.0` and
/// `@max` returns `+0.0`.
pub fn lowerMinMaxSoftFloat(self: *LowerCtx, tag: Air.Inst.Tag, is_f80: bool, lhs_ref: Air.Inst.Ref, rhs_ref: Air.Inst.Ref) LowerError!LoweredVal {
    const a = try self.lowerPair128Ref(lhs_ref);
    const b = try self.lowerPair128Ref(rhs_ref);
    const da = if (is_f80) try self.decomposeSoftF80(a.lo, a.hi) else try self.decomposeSoftF128(a.lo, a.hi);
    const db = if (is_f80) try self.decomposeSoftF80(b.lo, b.hi) else try self.decomposeSoftF128(b.lo, b.hi);
    const mag = try self.emitPairMagCmp(da.mag_hi, a.lo, db.mag_hi, b.lo);
    const cmp_tag: Air.Inst.Tag = if (tag == .min) .cmp_lt else .cmp_gt;
    const ord_pick = try self.emitSoftFloatCmp(cmp_tag, da.is_nan, db.is_nan, da.is_zero, db.is_zero, da.sign, db.sign, mag.eq, mag.lt, mag.gt);
    const both_zero = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, .i1, .{ .bin = .{ .a = da.is_zero, .b = db.is_zero } });
    const zero_pick_a = if (tag == .min) da.sign else db.sign;
    const ord_or_zero = try self.func.appendInst(self.gpa, self.cur_bb, .select, .i1, .{
        .select = .{ .cond = both_zero, .t = zero_pick_a, .f = ord_pick },
    });
    const one = try self.func.addIconst(self.gpa, self.cur_bb, .i1, 1);
    const a_not_nan = try self.func.appendInst(self.gpa, self.cur_bb, .bit_xor, .i1, .{ .bin = .{ .a = da.is_nan, .b = one } });
    const b_nan_or_ord = try self.func.appendInst(self.gpa, self.cur_bb, .bit_or, .i1, .{ .bin = .{ .a = db.is_nan, .b = ord_or_zero } });
    const pick_a = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, .i1, .{ .bin = .{ .a = a_not_nan, .b = b_nan_or_ord } });
    const lo = try self.func.appendInst(self.gpa, self.cur_bb, .select, .i64, .{ .select = .{ .cond = pick_a, .t = a.lo, .f = b.lo } });
    const hi = try self.func.appendInst(self.gpa, self.cur_bb, .select, .i64, .{ .select = .{ .cond = pick_a, .t = a.hi, .f = b.hi } });
    return .{ .pair128 = .{ .lo = lo, .hi = hi } };
}

/// Lowers AArch64 `f16` comparisons via branchless 16-bit integer operations.
pub fn lowerCmpSoftF16(self: *LowerCtx, tag: Air.Inst.Tag, lhs_ref: Air.Inst.Ref, rhs_ref: Air.Inst.Ref) LowerError!InstId {
    const a = try self.lowerScalarRef(lhs_ref);
    const b = try self.lowerScalarRef(rhs_ref);
    const zero = try self.func.addIconst(self.gpa, self.cur_bb, .i16, 0);
    const abs_mask = try self.func.addIconst(self.gpa, self.cur_bb, .i16, 0x7FFF);
    const inf_bits = try self.func.addIconst(self.gpa, self.cur_bb, .i16, 0x7C00);
    const sh_sign = try self.func.addIconst(self.gpa, self.cur_bb, .i16, 15);

    const a_sign_bit = try self.func.appendInst(self.gpa, self.cur_bb, .shr_u, .i16, .{ .bin = .{ .a = a, .b = sh_sign } });
    const b_sign_bit = try self.func.appendInst(self.gpa, self.cur_bb, .shr_u, .i16, .{ .bin = .{ .a = b, .b = sh_sign } });
    const a_sign = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = a_sign_bit, .b = zero } });
    const b_sign = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = b_sign_bit, .b = zero } });
    const a_abs = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, .i16, .{ .bin = .{ .a = a, .b = abs_mask } });
    const b_abs = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, .i16, .{ .bin = .{ .a = b, .b = abs_mask } });
    const a_nan = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ugt, .a = a_abs, .b = inf_bits } });
    const b_nan = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ugt, .a = b_abs, .b = inf_bits } });
    const a_zero = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = a_abs, .b = zero } });
    const b_zero = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = b_abs, .b = zero } });
    const mag_eq = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = a_abs, .b = b_abs } });
    const mag_lt = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = a_abs, .b = b_abs } });
    const mag_gt = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ugt, .a = a_abs, .b = b_abs } });
    return self.emitSoftFloatCmp(tag, a_nan, b_nan, a_zero, b_zero, a_sign, b_sign, mag_eq, mag_lt, mag_gt);
}

/// Converts an IEEE-754 binary16 bit pattern (`.i16`) to `.f32`.
/// On x86_64 with hardware F16C, emits a single `.f16_to_f32` (`vcvtph2ps`).
/// Elsewhere (e.g. AArch64 without `FEAT_FP16`), uses pure branchless integer operations
/// exact for all 65,536 `f16` values (sNaN inputs are quieted by setting bit 22).
pub fn emitF16ToF32(self: *LowerCtx, h: InstId) LowerError!InstId {
    if (self.hasX86F16C()) {
        return self.func.appendInst(self.gpa, self.cur_bb, .f16_to_f32, .f32, .{ .un = .{ .a = h } });
    }
    // Baseline ARMv8.0-A (`FEAT_FP` / `fp_armv8`) provides hardware `FCVT Sd, Hn` (exact
    // for all 65,536 binary16 inputs, quieting sNaN identically), replacing ~35 integer ops.
    if (self.isAarch64() and self.zcu.getTarget().cpu.has(.aarch64, .fp_armv8)) {
        return self.func.appendInst(self.gpa, self.cur_bb, .f16_to_f32, .f32, .{
            .un = .{ .a = h },
        });
    }
    const w = try self.func.appendInst(self.gpa, self.cur_bb, .zext, .i32, .{ .un = .{ .a = h } });
    const c0 = try self.func.addIconst(self.gpa, self.cur_bb, .i32, 0);
    const c10 = try self.func.addIconst(self.gpa, self.cur_bb, .i32, 10);
    const c13 = try self.func.addIconst(self.gpa, self.cur_bb, .i32, 13);
    const c16 = try self.func.addIconst(self.gpa, self.cur_bb, .i32, 16);
    const c21 = try self.func.addIconst(self.gpa, self.cur_bb, .i32, 21);
    const c23 = try self.func.addIconst(self.gpa, self.cur_bb, .i32, 23);
    const c112 = try self.func.addIconst(self.gpa, self.cur_bb, .i32, 112);
    const c113 = try self.func.addIconst(self.gpa, self.cur_bb, .i32, 113);
    const m_sign = try self.func.addIconst(self.gpa, self.cur_bb, .i32, 0x8000);
    const m_exp = try self.func.addIconst(self.gpa, self.cur_bb, .i32, 0x1F);
    const m_mant = try self.func.addIconst(self.gpa, self.cur_bb, .i32, 0x03FF);
    const c_inf = try self.func.addIconst(self.gpa, self.cur_bb, .i32, 0x7F80_0000);
    const c_qnan = try self.func.addIconst(self.gpa, self.cur_bb, .i32, 0x7FC0_0000);

    const sign_lo = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, .i32, .{ .bin = .{ .a = w, .b = m_sign } });
    const sign = try self.func.appendInst(self.gpa, self.cur_bb, .shl, .i32, .{ .bin = .{ .a = sign_lo, .b = c16 } });
    const exp_sh = try self.func.appendInst(self.gpa, self.cur_bb, .shr_u, .i32, .{ .bin = .{ .a = w, .b = c10 } });
    const exp = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, .i32, .{ .bin = .{ .a = exp_sh, .b = m_exp } });
    const mant = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, .i32, .{ .bin = .{ .a = w, .b = m_mant } });
    const mant_sh13 = try self.func.appendInst(self.gpa, self.cur_bb, .shl, .i32, .{ .bin = .{ .a = mant, .b = c13 } });

    // Normal case: rebias exponent from 15 to 127 (+112) and shift mantissa left by 13.
    const norm_exp_val = try self.func.appendInst(self.gpa, self.cur_bb, .add, .i32, .{ .bin = .{ .a = exp, .b = c112 } });
    const norm_exp = try self.func.appendInst(self.gpa, self.cur_bb, .shl, .i32, .{ .bin = .{ .a = norm_exp_val, .b = c23 } });
    const norm = try self.func.appendInst(self.gpa, self.cur_bb, .bit_or, .i32, .{ .bin = .{ .a = norm_exp, .b = mant_sh13 } });

    // Subnormal case: `mant` is in 1..1023 so `clz32(mant)` is in 22..31 and `shift` is in 1..10.
    // (`mant == 0` yields `shift == 11`, harmless because it is masked out by `mant_is_zero`.)
    const lz = try self.func.appendInst(self.gpa, self.cur_bb, .clz, .i32, .{ .un = .{ .a = mant } });
    const shift = try self.func.appendInst(self.gpa, self.cur_bb, .sub, .i32, .{ .bin = .{ .a = lz, .b = c21 } });
    const sub_sh = try self.func.appendInst(self.gpa, self.cur_bb, .shl, .i32, .{ .bin = .{ .a = mant, .b = shift } });
    const sub_masked = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, .i32, .{ .bin = .{ .a = sub_sh, .b = m_mant } });
    const sub_mant = try self.func.appendInst(self.gpa, self.cur_bb, .shl, .i32, .{ .bin = .{ .a = sub_masked, .b = c13 } });
    const sub_exp_val = try self.func.appendInst(self.gpa, self.cur_bb, .sub, .i32, .{ .bin = .{ .a = c113, .b = shift } });
    const sub_exp = try self.func.appendInst(self.gpa, self.cur_bb, .shl, .i32, .{ .bin = .{ .a = sub_exp_val, .b = c23 } });
    const sub = try self.func.appendInst(self.gpa, self.cur_bb, .bit_or, .i32, .{ .bin = .{ .a = sub_exp, .b = sub_mant } });

    const mant_is_zero = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = mant, .b = c0 } });
    const exp_is_zero = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = exp, .b = c0 } });
    const exp_is_max = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = exp, .b = m_exp } });
    const nan_bits = try self.func.appendInst(self.gpa, self.cur_bb, .bit_or, .i32, .{ .bin = .{ .a = c_qnan, .b = mant_sh13 } });
    const inf_or_nan = try self.func.appendInst(self.gpa, self.cur_bb, .select, .i32, .{ .select = .{ .cond = mant_is_zero, .t = c_inf, .f = nan_bits } });
    const zero_or_sub = try self.func.appendInst(self.gpa, self.cur_bb, .select, .i32, .{ .select = .{ .cond = mant_is_zero, .t = c0, .f = sub } });
    const finite = try self.func.appendInst(self.gpa, self.cur_bb, .select, .i32, .{ .select = .{ .cond = exp_is_zero, .t = zero_or_sub, .f = norm } });
    const mag = try self.func.appendInst(self.gpa, self.cur_bb, .select, .i32, .{ .select = .{ .cond = exp_is_max, .t = inf_or_nan, .f = finite } });
    const bits = try self.func.appendInst(self.gpa, self.cur_bb, .bit_or, .i32, .{ .bin = .{ .a = sign, .b = mag } });
    return self.func.appendInst(self.gpa, self.cur_bb, .bitcast, .f32, .{ .un = .{ .a = bits } });
}

/// Converts `.f32` or `.f64` directly to an IEEE-754 binary16 bit pattern (`.i16`) with
/// exact round-to-nearest-even semantics. On x86_64 with hardware F16C, `.f32 -> f16`
/// emits a single `.f32_to_f16` (`vcvtps2ph imm=0`). `.f64 -> f16` always converts directly
/// in integer arithmetic to avoid `f64 -> f32 -> f16` double rounding.
pub fn emitFloatToF16(self: *LowerCtx, f: InstId, src_sty: ScalarType) LowerError!InstId {
    if (src_sty == .f32 and self.hasX86F16C()) {
        return self.func.appendInst(self.gpa, self.cur_bb, .f32_to_f16, .i16, .{ .un = .{ .a = f } });
    }
    // Baseline ARMv8.0-A (`FEAT_FP` / `fp_armv8`) provides single-rounding hardware
    // `FCVT Hd, Sn` (`f32 -> f16`) and `FCVT Hd, Dn` (`f64 -> f16`, zero double rounding),
    // replacing ~60 branchless integer operations with 2 instructions.
    if (self.isAarch64() and self.zcu.getTarget().cpu.has(.aarch64, .fp_armv8)) {
        return self.func.appendInst(self.gpa, self.cur_bb, .float_to_f16, .i16, .{
            .un = .{ .a = f },
        });
    }
    const is_f64 = src_sty == .f64;
    const inty: ScalarType = if (is_f64) .i64 else .i32;
    const exp_shift: u64 = if (is_f64) 52 else 23;
    const exp_mask: u64 = if (is_f64) 0x7FF else 0xFF;
    const exp_bias: u64 = exp_mask >> 1;
    const sign_shift: u64 = if (is_f64) 48 else 16;
    const mant_mask: u64 = (@as(u64, 1) << @intCast(exp_shift)) - 1;
    const implicit_bit: u64 = @as(u64, 1) << @intCast(exp_shift);
    const bias_diff: u64 = exp_bias - 15;
    const min_norm_exp: u64 = exp_bias - 14;
    const max_norm_exp: u64 = exp_bias + 15;
    const min_sub_exp: u64 = exp_bias - 25;
    const mant_drop: u64 = exp_shift - 10;
    const drop_mask: u64 = (@as(u64, 1) << @intCast(mant_drop)) - 1;
    const drop_half: u64 = @as(u64, 1) << @intCast(mant_drop - 1);
    const sub_rsh_base: u64 = min_norm_exp + mant_drop;
    const rsh_lo: u64 = mant_drop + 1;
    const rsh_hi: u64 = exp_shift + 1;

    const bits = try self.func.appendInst(self.gpa, self.cur_bb, .bitcast, inty, .{ .un = .{ .a = f } });
    const c0 = try self.func.addIconst(self.gpa, self.cur_bb, inty, 0);
    const c1 = try self.func.addIconst(self.gpa, self.cur_bb, inty, 1);
    const c10 = try self.func.addIconst(self.gpa, self.cur_bb, inty, 10);
    const c_sign_sh = try self.func.addIconst(self.gpa, self.cur_bb, inty, sign_shift);
    const c_sign_mask = try self.func.addIconst(self.gpa, self.cur_bb, inty, 0x8000);
    const c_exp_sh = try self.func.addIconst(self.gpa, self.cur_bb, inty, exp_shift);
    const c_exp_mask = try self.func.addIconst(self.gpa, self.cur_bb, inty, exp_mask);
    const c_mant_mask = try self.func.addIconst(self.gpa, self.cur_bb, inty, mant_mask);
    const c_implicit = try self.func.addIconst(self.gpa, self.cur_bb, inty, implicit_bit);
    const c_bias_diff = try self.func.addIconst(self.gpa, self.cur_bb, inty, bias_diff);
    const c_min_norm = try self.func.addIconst(self.gpa, self.cur_bb, inty, min_norm_exp);
    const c_max_norm = try self.func.addIconst(self.gpa, self.cur_bb, inty, max_norm_exp);
    const c_min_sub = try self.func.addIconst(self.gpa, self.cur_bb, inty, min_sub_exp);
    const c_mant_drop = try self.func.addIconst(self.gpa, self.cur_bb, inty, mant_drop);
    const c_drop_mask = try self.func.addIconst(self.gpa, self.cur_bb, inty, drop_mask);
    const c_drop_half = try self.func.addIconst(self.gpa, self.cur_bb, inty, drop_half);
    const c_rsh_base = try self.func.addIconst(self.gpa, self.cur_bb, inty, sub_rsh_base);
    const c_rsh_lo = try self.func.addIconst(self.gpa, self.cur_bb, inty, rsh_lo);
    const c_rsh_hi = try self.func.addIconst(self.gpa, self.cur_bb, inty, rsh_hi);
    const c_h_mant_mask = try self.func.addIconst(self.gpa, self.cur_bb, inty, 0x03FF);
    const c_h_inf = try self.func.addIconst(self.gpa, self.cur_bb, inty, 0x7C00);
    const c_h_qnan = try self.func.addIconst(self.gpa, self.cur_bb, inty, 0x7E00);

    const sign_sh = try self.func.appendInst(self.gpa, self.cur_bb, .shr_u, inty, .{ .bin = .{ .a = bits, .b = c_sign_sh } });
    const sign = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, inty, .{ .bin = .{ .a = sign_sh, .b = c_sign_mask } });
    const exp_sh_v = try self.func.appendInst(self.gpa, self.cur_bb, .shr_u, inty, .{ .bin = .{ .a = bits, .b = c_exp_sh } });
    const exp = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, inty, .{ .bin = .{ .a = exp_sh_v, .b = c_exp_mask } });
    const mant = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, inty, .{ .bin = .{ .a = bits, .b = c_mant_mask } });
    const mant_kept = try self.func.appendInst(self.gpa, self.cur_bb, .shr_u, inty, .{ .bin = .{ .a = mant, .b = c_mant_drop } });

    // Normal range: round-to-nearest-even; mantissa carry naturally increments exponent
    // and overflows `exp == max_norm_exp, mant == 0x3FF` straight into `0x7C00` (inf).
    const h_exp_val = try self.func.appendInst(self.gpa, self.cur_bb, .sub, inty, .{ .bin = .{ .a = exp, .b = c_bias_diff } });
    const h_exp = try self.func.appendInst(self.gpa, self.cur_bb, .shl, inty, .{ .bin = .{ .a = h_exp_val, .b = c10 } });
    const n_rem = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, inty, .{ .bin = .{ .a = mant, .b = c_drop_mask } });
    const n_gt = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ugt, .a = n_rem, .b = c_drop_half } });
    const n_eq = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = n_rem, .b = c_drop_half } });
    const n_lsb = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, inty, .{ .bin = .{ .a = mant_kept, .b = c1 } });
    const n_odd = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = n_lsb, .b = c0 } });
    const n_tie = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, .i1, .{ .bin = .{ .a = n_eq, .b = n_odd } });
    const n_rnd = try self.func.appendInst(self.gpa, self.cur_bb, .bit_or, .i1, .{ .bin = .{ .a = n_gt, .b = n_tie } });
    const n_rnd_i = try self.func.appendInst(self.gpa, self.cur_bb, .zext, inty, .{ .un = .{ .a = n_rnd } });
    const norm_base = try self.func.appendInst(self.gpa, self.cur_bb, .bit_or, inty, .{ .bin = .{ .a = h_exp, .b = mant_kept } });
    const norm = try self.func.appendInst(self.gpa, self.cur_bb, .add, inty, .{ .bin = .{ .a = norm_base, .b = n_rnd_i } });

    // Subnormal range (`min_sub_exp <= exp < min_norm_exp`): clamp `rsh` into `[rsh_lo, rsh_hi]`
    // so out-of-range inputs never invoke modulo-width shift behavior.
    const full_mant = try self.func.appendInst(self.gpa, self.cur_bb, .bit_or, inty, .{ .bin = .{ .a = mant, .b = c_implicit } });
    const rsh_raw = try self.func.appendInst(self.gpa, self.cur_bb, .sub, inty, .{ .bin = .{ .a = c_rsh_base, .b = exp } });
    const is_below_sub = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = exp, .b = c_min_sub } });
    const is_ge_norm = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .uge, .a = exp, .b = c_min_norm } });
    const rsh_c1 = try self.func.appendInst(self.gpa, self.cur_bb, .select, inty, .{ .select = .{ .cond = is_below_sub, .t = c_rsh_hi, .f = rsh_raw } });
    const rsh = try self.func.appendInst(self.gpa, self.cur_bb, .select, inty, .{ .select = .{ .cond = is_ge_norm, .t = c_rsh_lo, .f = rsh_c1 } });
    const s_kept = try self.func.appendInst(self.gpa, self.cur_bb, .shr_u, inty, .{ .bin = .{ .a = full_mant, .b = rsh } });
    const s_pow = try self.func.appendInst(self.gpa, self.cur_bb, .shl, inty, .{ .bin = .{ .a = c1, .b = rsh } });
    const s_mask = try self.func.appendInst(self.gpa, self.cur_bb, .sub, inty, .{ .bin = .{ .a = s_pow, .b = c1 } });
    const rsh_m1 = try self.func.appendInst(self.gpa, self.cur_bb, .sub, inty, .{ .bin = .{ .a = rsh, .b = c1 } });
    const s_half = try self.func.appendInst(self.gpa, self.cur_bb, .shl, inty, .{ .bin = .{ .a = c1, .b = rsh_m1 } });
    const s_rem = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, inty, .{ .bin = .{ .a = full_mant, .b = s_mask } });
    const s_gt = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ugt, .a = s_rem, .b = s_half } });
    const s_eq = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = s_rem, .b = s_half } });
    const s_lsb = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, inty, .{ .bin = .{ .a = s_kept, .b = c1 } });
    const s_odd = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = s_lsb, .b = c0 } });
    const s_tie = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, .i1, .{ .bin = .{ .a = s_eq, .b = s_odd } });
    const s_rnd = try self.func.appendInst(self.gpa, self.cur_bb, .bit_or, .i1, .{ .bin = .{ .a = s_gt, .b = s_tie } });
    const s_rnd_i = try self.func.appendInst(self.gpa, self.cur_bb, .zext, inty, .{ .un = .{ .a = s_rnd } });
    const sub = try self.func.appendInst(self.gpa, self.cur_bb, .add, inty, .{ .bin = .{ .a = s_kept, .b = s_rnd_i } });

    const mant_is_zero = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = mant, .b = c0 } });
    const is_inf_nan = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = exp, .b = c_exp_mask } });
    const is_ovf = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ugt, .a = exp, .b = c_max_norm } });
    const nan_payload = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, inty, .{ .bin = .{ .a = mant_kept, .b = c_h_mant_mask } });
    const nan_bits = try self.func.appendInst(self.gpa, self.cur_bb, .bit_or, inty, .{ .bin = .{ .a = c_h_qnan, .b = nan_payload } });
    const inf_or_nan = try self.func.appendInst(self.gpa, self.cur_bb, .select, inty, .{ .select = .{ .cond = mant_is_zero, .t = c_h_inf, .f = nan_bits } });
    const sub_or_zero = try self.func.appendInst(self.gpa, self.cur_bb, .select, inty, .{ .select = .{ .cond = is_below_sub, .t = c0, .f = sub } });
    const fin_low = try self.func.appendInst(self.gpa, self.cur_bb, .select, inty, .{ .select = .{ .cond = is_ge_norm, .t = norm, .f = sub_or_zero } });
    const finite = try self.func.appendInst(self.gpa, self.cur_bb, .select, inty, .{ .select = .{ .cond = is_ovf, .t = c_h_inf, .f = fin_low } });
    const mag = try self.func.appendInst(self.gpa, self.cur_bb, .select, inty, .{ .select = .{ .cond = is_inf_nan, .t = inf_or_nan, .f = finite } });
    const res = try self.func.appendInst(self.gpa, self.cur_bb, .bit_or, inty, .{ .bin = .{ .a = sign, .b = mag } });
    return self.func.appendInst(self.gpa, self.cur_bb, .trunc, .i16, .{ .un = .{ .a = res } });
}

/// Computes the two's-complement negation of a 128-bit `(lo, hi)` pair.
pub fn emitPairNeg128(self: *LowerCtx, lo: InstId, hi: InstId) LowerError!struct { lo: InstId, hi: InstId } {
    const zero = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 0);
    const one = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 1);
    const inv_lo = try self.func.appendInst(self.gpa, self.cur_bb, .bit_not, .i64, .{ .un = .{ .a = lo } });
    const inv_hi = try self.func.appendInst(self.gpa, self.cur_bb, .bit_not, .i64, .{ .un = .{ .a = hi } });
    const neg_lo = try self.func.appendInst(self.gpa, self.cur_bb, .add, .i64, .{ .bin = .{ .a = inv_lo, .b = one } });
    const carry = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{
        .icmp = .{ .cond = .eq, .a = neg_lo, .b = zero },
    });
    const carry_i64 = try self.func.appendInst(self.gpa, self.cur_bb, .zext, .i64, .{ .un = .{ .a = carry } });
    const neg_hi = try self.func.appendInst(self.gpa, self.cur_bb, .add, .i64, .{ .bin = .{ .a = inv_hi, .b = carry_i64 } });
    return .{ .lo = neg_lo, .hi = neg_hi };
}

/// Computes the exact unsigned 128-bit product `(lo, hi)` and overflow bit for two
/// 64-bit limb pairs. Overflow fires if any term contributes at or above bit 128.
pub fn emitPairMulU128WithOvf(
    self: *LowerCtx,
    a_lo: InstId,
    a_hi: InstId,
    b_lo: InstId,
    b_hi: InstId,
) LowerError!struct { lo: InstId, hi: InstId, ovf: InstId } {
    const zero = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 0);
    const p_lo = try self.func.appendInst(self.gpa, self.cur_bb, .mul, .i64, .{ .bin = .{ .a = a_lo, .b = b_lo } });
    const p00_hi = try self.func.appendInst(self.gpa, self.cur_bb, .mul_hi_u, .i64, .{ .bin = .{ .a = a_lo, .b = b_lo } });
    const p01_lo = try self.func.appendInst(self.gpa, self.cur_bb, .mul, .i64, .{ .bin = .{ .a = a_lo, .b = b_hi } });
    const p01_hi = try self.func.appendInst(self.gpa, self.cur_bb, .mul_hi_u, .i64, .{ .bin = .{ .a = a_lo, .b = b_hi } });
    const p10_lo = try self.func.appendInst(self.gpa, self.cur_bb, .mul, .i64, .{ .bin = .{ .a = a_hi, .b = b_lo } });
    const p10_hi = try self.func.appendInst(self.gpa, self.cur_bb, .mul_hi_u, .i64, .{ .bin = .{ .a = a_hi, .b = b_lo } });
    const t1 = try self.func.appendInst(self.gpa, self.cur_bb, .add, .i64, .{ .bin = .{ .a = p00_hi, .b = p01_lo } });
    const c1 = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = t1, .b = p00_hi } });
    const p_hi = try self.func.appendInst(self.gpa, self.cur_bb, .add, .i64, .{ .bin = .{ .a = t1, .b = p10_lo } });
    const c2 = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = p_hi, .b = t1 } });
    const a_hi_nz = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = a_hi, .b = zero } });
    const b_hi_nz = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = b_hi, .b = zero } });
    const both_hi = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, .i1, .{ .bin = .{ .a = a_hi_nz, .b = b_hi_nz } });
    const p01_ovf = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = p01_hi, .b = zero } });
    const p10_ovf = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = p10_hi, .b = zero } });
    var ovf = try self.func.appendInst(self.gpa, self.cur_bb, .bit_or, .i1, .{ .bin = .{ .a = both_hi, .b = c1 } });
    ovf = try self.func.appendInst(self.gpa, self.cur_bb, .bit_or, .i1, .{ .bin = .{ .a = ovf, .b = c2 } });
    ovf = try self.func.appendInst(self.gpa, self.cur_bb, .bit_or, .i1, .{ .bin = .{ .a = ovf, .b = p01_ovf } });
    ovf = try self.func.appendInst(self.gpa, self.cur_bb, .bit_or, .i1, .{ .bin = .{ .a = ovf, .b = p10_ovf } });
    return .{ .lo = p_lo, .hi = p_hi, .ovf = ovf };
}

/// Lowers `add_with_overflow` / `sub_with_overflow` / `mul_with_overflow` for
/// `65..128`-bit integer pairs, storing the resulting `{ int, u1 }` tuple in a stack slot.
pub fn lowerPairWithOverflow(
    self: *LowerCtx,
    tag: Air.Inst.Tag,
    res_ty: Type,
    lhs_ty: Type,
    bits: u16,
    lhs_ref: Air.Inst.Ref,
    rhs_ref: Air.Inst.Ref,
) LowerError!LoweredVal {
    const zcu = self.zcu;
    if (tag != .add_with_overflow and tag != .sub_with_overflow and tag != .mul_with_overflow) {
        return self.fail("ovf_pair_op");
    }
    const signed = self.isSignedIntType(lhs_ty);
    const a_raw = try self.lowerPair128Ref(lhs_ref);
    const b_raw = try self.lowerPair128Ref(rhs_ref);
    const a_lo = a_raw.lo;
    const b_lo = b_raw.lo;
    const a_hi = try self.canonPairHi(a_raw.hi, bits, signed);
    const b_hi = try self.canonPairHi(b_raw.hi, bits, signed);

    const res_lo: InstId, const res_hi: InstId, const ovf: InstId = switch (tag) {
        .add_with_overflow => blk: {
            const sum_lo = try self.func.appendInst(self.gpa, self.cur_bb, .add, .i64, .{ .bin = .{ .a = a_lo, .b = b_lo } });
            const carry1 = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = sum_lo, .b = a_lo } });
            const carry_i64 = try self.func.appendInst(self.gpa, self.cur_bb, .zext, .i64, .{ .un = .{ .a = carry1 } });
            const hi0 = try self.func.appendInst(self.gpa, self.cur_bb, .add, .i64, .{ .bin = .{ .a = a_hi, .b = b_hi } });
            const r_hi = try self.func.appendInst(self.gpa, self.cur_bb, .add, .i64, .{ .bin = .{ .a = hi0, .b = carry_i64 } });
            const ovf_full: InstId = if (!signed) o: {
                const c_hi0 = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = hi0, .b = a_hi } });
                const c_hi1 = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = r_hi, .b = hi0 } });
                break :o try self.func.appendInst(self.gpa, self.cur_bb, .bit_or, .i1, .{ .bin = .{ .a = c_hi0, .b = c_hi1 } });
            } else o: {
                const xa = try self.func.appendInst(self.gpa, self.cur_bb, .bit_xor, .i64, .{ .bin = .{ .a = r_hi, .b = a_hi } });
                const xb = try self.func.appendInst(self.gpa, self.cur_bb, .bit_xor, .i64, .{ .bin = .{ .a = r_hi, .b = b_hi } });
                const both = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, .i64, .{ .bin = .{ .a = xa, .b = xb } });
                const zero = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 0);
                break :o try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .slt, .a = both, .b = zero } });
            };
            const canon_hi = try self.canonPairHi(r_hi, bits, signed);
            const o: InstId = if (bits == 128)
                ovf_full
            else
                try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = r_hi, .b = canon_hi } });
            break :blk .{ sum_lo, canon_hi, o };
        },
        .sub_with_overflow => blk: {
            const borrow1 = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = a_lo, .b = b_lo } });
            const borrow_i64 = try self.func.appendInst(self.gpa, self.cur_bb, .zext, .i64, .{ .un = .{ .a = borrow1 } });
            const diff_lo = try self.func.appendInst(self.gpa, self.cur_bb, .sub, .i64, .{ .bin = .{ .a = a_lo, .b = b_lo } });
            const hi0 = try self.func.appendInst(self.gpa, self.cur_bb, .sub, .i64, .{ .bin = .{ .a = a_hi, .b = b_hi } });
            const r_hi = try self.func.appendInst(self.gpa, self.cur_bb, .sub, .i64, .{ .bin = .{ .a = hi0, .b = borrow_i64 } });
            const ovf_full: InstId = if (!signed) o: {
                const b_hi0 = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = a_hi, .b = b_hi } });
                const b_hi1 = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = hi0, .b = borrow_i64 } });
                break :o try self.func.appendInst(self.gpa, self.cur_bb, .bit_or, .i1, .{ .bin = .{ .a = b_hi0, .b = b_hi1 } });
            } else o: {
                const xab = try self.func.appendInst(self.gpa, self.cur_bb, .bit_xor, .i64, .{ .bin = .{ .a = a_hi, .b = b_hi } });
                const xad = try self.func.appendInst(self.gpa, self.cur_bb, .bit_xor, .i64, .{ .bin = .{ .a = a_hi, .b = r_hi } });
                const both = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, .i64, .{ .bin = .{ .a = xab, .b = xad } });
                const zero = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 0);
                break :o try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .slt, .a = both, .b = zero } });
            };
            const canon_hi = try self.canonPairHi(r_hi, bits, signed);
            const o: InstId = if (bits == 128 or !signed)
                ovf_full
            else
                try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = r_hi, .b = canon_hi } });
            break :blk .{ diff_lo, canon_hi, o };
        },
        .mul_with_overflow => blk: {
            if (!signed) {
                const m = try self.emitPairMulU128WithOvf(a_lo, a_hi, b_lo, b_hi);
                const canon_hi = try self.canonPairHi(m.hi, bits, false);
                const o: InstId = if (bits == 128) m.ovf else o_odd: {
                    const hi_trunc = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = m.hi, .b = canon_hi } });
                    break :o_odd try self.func.appendInst(self.gpa, self.cur_bb, .bit_or, .i1, .{ .bin = .{ .a = m.ovf, .b = hi_trunc } });
                };
                break :blk .{ m.lo, canon_hi, o };
            }
            const zero = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 0);
            const neg_a = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .slt, .a = a_hi, .b = zero } });
            const neg_b = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .slt, .a = b_hi, .b = zero } });
            const neg_res = try self.func.appendInst(self.gpa, self.cur_bb, .bit_xor, .i1, .{ .bin = .{ .a = neg_a, .b = neg_b } });
            const na = try self.emitPairNeg128(a_lo, a_hi);
            const nb = try self.emitPairNeg128(b_lo, b_hi);
            const abs_a_lo = try self.func.appendInst(self.gpa, self.cur_bb, .select, .i64, .{ .select = .{ .cond = neg_a, .t = na.lo, .f = a_lo } });
            const abs_a_hi = try self.func.appendInst(self.gpa, self.cur_bb, .select, .i64, .{ .select = .{ .cond = neg_a, .t = na.hi, .f = a_hi } });
            const abs_b_lo = try self.func.appendInst(self.gpa, self.cur_bb, .select, .i64, .{ .select = .{ .cond = neg_b, .t = nb.lo, .f = b_lo } });
            const abs_b_hi = try self.func.appendInst(self.gpa, self.cur_bb, .select, .i64, .{ .select = .{ .cond = neg_b, .t = nb.hi, .f = b_hi } });
            const m = try self.emitPairMulU128WithOvf(abs_a_lo, abs_a_hi, abs_b_lo, abs_b_hi);
            const nm = try self.emitPairNeg128(m.lo, m.hi);
            const p_lo = try self.func.appendInst(self.gpa, self.cur_bb, .select, .i64, .{ .select = .{ .cond = neg_res, .t = nm.lo, .f = m.lo } });
            const p_hi_raw = try self.func.appendInst(self.gpa, self.cur_bb, .select, .i64, .{ .select = .{ .cond = neg_res, .t = nm.hi, .f = m.hi } });
            const p_hi = try self.canonPairHi(p_hi_raw, bits, true);
            const hi_bits: u16 = bits - 64;
            const sign_hi_c = try self.func.addIconst(self.gpa, self.cur_bb, .i64, @as(u64, 1) << @intCast(hi_bits - 1));
            const ovf_pos = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .uge, .a = m.hi, .b = sign_hi_c } });
            const gt_sign = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ugt, .a = m.hi, .b = sign_hi_c } });
            const eq_sign = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = m.hi, .b = sign_hi_c } });
            const lo_nz = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = m.lo, .b = zero } });
            const eq_and_lo = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, .i1, .{ .bin = .{ .a = eq_sign, .b = lo_nz } });
            const ovf_neg = try self.func.appendInst(self.gpa, self.cur_bb, .bit_or, .i1, .{ .bin = .{ .a = gt_sign, .b = eq_and_lo } });
            const ovf_sign = try self.func.appendInst(self.gpa, self.cur_bb, .select, .i1, .{ .select = .{ .cond = neg_res, .t = ovf_neg, .f = ovf_pos } });
            const o = try self.func.appendInst(self.gpa, self.cur_bb, .bit_or, .i1, .{ .bin = .{ .a = m.ovf, .b = ovf_sign } });
            break :blk .{ p_lo, p_hi, o };
        },
        else => unreachable,
    };

    const slot_ptr = try self.allocSlotForType(res_ty);
    const al = res_ty.abiAlignment(zcu).toByteUnits() orelse 1;
    const flags = memFlagsForAlign(al, false);
    const off0 = res_ty.structFieldOffset(0, zcu);
    const off1 = res_ty.structFieldOffset(1, zcu);
    try self.emitStoreVal(slot_ptr, @intCast(off0), lhs_ty, .{ .pair128 = .{ .lo = res_lo, .hi = res_hi } }, subFlags(flags, off0), false);
    _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
        .store = .{ .ptr = slot_ptr, .val = ovf, .off = @intCast(off1), .flags = subFlags(flags, off1) },
    });
    return .{ .mem = .{ .ptr = slot_ptr, .ty = res_ty } };
}

pub fn lowerWithOverflow(self: *LowerCtx, tag: Air.Inst.Tag, res_ty: Type, lhs_ref: Air.Inst.Ref, rhs_ref: Air.Inst.Ref) LowerError!LoweredVal {
    const zcu = self.zcu;
    const lhs_ty = self.air.typeOf(lhs_ref, self.ip);
    if (self.pairIntBits(lhs_ty)) |bits| {
        return self.lowerPairWithOverflow(tag, res_ty, lhs_ty, bits, lhs_ref, rhs_ref);
    }
    const sty = self.mapScalarType(lhs_ty) orelse return self.fail("ovf_ty");
    if (!sty.isInt() or sty == .i1) return self.fail("ovf_nonint");
    const signed = self.isSignedIntType(lhs_ty);
    const a = try self.lowerScalarRef(lhs_ref);

    const res: InstId, const ovf: InstId = if (self.oddSignedBits(lhs_ty)) |ob| blk_sodd: {
        // Odd-width signed ints live in the next power-of-two container (`ob < sty_bits`).
        // Sign-extending both operands guarantees `a + b` / `a - b` cannot wrap the container,
        // and comparing the raw result against its re-sign-extended canonical form detects
        // exact signed overflow/underflow for every `i2..i63`.
        const am = try self.sextOddIfNeeded(a, lhs_ty, sty);
        break :blk_sodd switch (tag) {
            .add_with_overflow => blk: {
                const bm = try self.sextOddIfNeeded(try self.lowerScalarRef(rhs_ref), lhs_ty, sty);
                const s = try self.func.appendInst(self.gpa, self.cur_bb, .add, sty, .{ .bin = .{ .a = am, .b = bm } });
                const r = try self.sextOddIfNeeded(s, lhs_ty, sty);
                const o = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = s, .b = r } });
                break :blk .{ r, o };
            },
            .sub_with_overflow => blk: {
                const bm = try self.sextOddIfNeeded(try self.lowerScalarRef(rhs_ref), lhs_ty, sty);
                const d = try self.func.appendInst(self.gpa, self.cur_bb, .sub, sty, .{ .bin = .{ .a = am, .b = bm } });
                const r = try self.sextOddIfNeeded(d, lhs_ty, sty);
                const o = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = d, .b = r } });
                break :blk .{ r, o };
            },
            .mul_with_overflow => blk: {
                const bm = try self.sextOddIfNeeded(try self.lowerScalarRef(rhs_ref), lhs_ty, sty);
                if (ob <= 31) {
                    const a64 = if (sty == .i64) am else try self.func.appendInst(self.gpa, self.cur_bb, .sext, .i64, .{ .un = .{ .a = am } });
                    const b64 = if (sty == .i64) bm else try self.func.appendInst(self.gpa, self.cur_bb, .sext, .i64, .{ .un = .{ .a = bm } });
                    const p64 = try self.func.appendInst(self.gpa, self.cur_bb, .mul, .i64, .{ .bin = .{ .a = a64, .b = b64 } });
                    const p_sty = if (sty == .i64) p64 else try self.func.appendInst(self.gpa, self.cur_bb, .trunc, sty, .{ .un = .{ .a = p64 } });
                    const r = try self.sextOddIfNeeded(p_sty, lhs_ty, sty);
                    const r64 = if (sty == .i64) r else try self.func.appendInst(self.gpa, self.cur_bb, .sext, .i64, .{ .un = .{ .a = r } });
                    const o = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = p64, .b = r64 } });
                    break :blk .{ r, o };
                }
                const lo = try self.func.appendInst(self.gpa, self.cur_bb, .mul, .i64, .{ .bin = .{ .a = am, .b = bm } });
                const hi = try self.func.appendInst(self.gpa, self.cur_bb, .mul_hi_s, .i64, .{ .bin = .{ .a = am, .b = bm } });
                const r = try self.sextOddIfNeeded(lo, lhs_ty, .i64);
                const c63 = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 63);
                const exp_hi = try self.func.appendInst(self.gpa, self.cur_bb, .shr_s, .i64, .{ .bin = .{ .a = r, .b = c63 } });
                const hi_bad = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = hi, .b = exp_hi } });
                const lo_bad = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = lo, .b = r } });
                const o = try self.func.appendInst(self.gpa, self.cur_bb, .bit_or, .i1, .{ .bin = .{ .a = hi_bad, .b = lo_bad } });
                break :blk .{ r, o };
            },
            .shl_with_overflow => blk: {
                const sh = try self.lowerShiftAmount(rhs_ref, sty);
                const raw_r = try self.func.appendInst(self.gpa, self.cur_bb, .shl, sty, .{ .bin = .{ .a = am, .b = sh } });
                const r = try self.sextOddIfNeeded(raw_r, lhs_ty, sty);
                const back = try self.func.appendInst(self.gpa, self.cur_bb, .shr_s, sty, .{ .bin = .{ .a = r, .b = sh } });
                const o = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = back, .b = am } });
                break :blk .{ r, o };
            },
            else => return self.fail("odd_signed_ovf"),
        };
    } else if (self.oddUnsignedBits(lhs_ty)) |ob| blk_odd: {
        // Odd-width unsigned ints live in the next power-of-two container (`ob < sty_bits`).
        // Mask both operands so dirty upper bits cannot affect arithmetic or overflow flags,
        // and mask the wrapped result back to `0..all_ones`.
        const all_ones: u64 = (@as(u64, 1) << @intCast(ob)) - 1;
        const max_c = try self.func.addIconst(self.gpa, self.cur_bb, sty, all_ones);
        break :blk_odd switch (tag) {
            .add_with_overflow => blk: {
                const am = try self.maskOddIfNeeded(a, lhs_ty, sty);
                const raw_b = try self.lowerScalarRef(rhs_ref);
                const bm = try self.maskOddIfNeeded(raw_b, lhs_ty, sty);
                const s = try self.func.appendInst(self.gpa, self.cur_bb, .add, sty, .{ .bin = .{ .a = am, .b = bm } });
                const o = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ugt, .a = s, .b = max_c } });
                const r = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, sty, .{ .bin = .{ .a = s, .b = max_c } });
                break :blk .{ r, o };
            },
            .sub_with_overflow => blk: {
                const am = try self.maskOddIfNeeded(a, lhs_ty, sty);
                const raw_b = try self.lowerScalarRef(rhs_ref);
                const bm = try self.maskOddIfNeeded(raw_b, lhs_ty, sty);
                const d = try self.func.appendInst(self.gpa, self.cur_bb, .sub, sty, .{ .bin = .{ .a = am, .b = bm } });
                const o = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = am, .b = bm } });
                const r = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, sty, .{ .bin = .{ .a = d, .b = max_c } });
                break :blk .{ r, o };
            },
            .mul_with_overflow => blk: {
                const am = try self.maskOddIfNeeded(a, lhs_ty, sty);
                const raw_b = try self.lowerScalarRef(rhs_ref);
                const bm = try self.maskOddIfNeeded(raw_b, lhs_ty, sty);
                const m = try self.emitOddUnsignedMulOvf(sty, ob, am, bm);
                const r = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, sty, .{ .bin = .{ .a = m.lo, .b = max_c } });
                break :blk .{ r, m.ovf };
            },
            .shl_with_overflow => blk: {
                const am = try self.maskOddIfNeeded(a, lhs_ty, sty);
                const sh = try self.lowerShiftAmount(rhs_ref, sty);
                const raw_r = try self.func.appendInst(self.gpa, self.cur_bb, .shl, sty, .{ .bin = .{ .a = am, .b = sh } });
                const r = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, sty, .{ .bin = .{ .a = raw_r, .b = max_c } });
                const back = try self.func.appendInst(self.gpa, self.cur_bb, .shr_u, sty, .{ .bin = .{ .a = r, .b = sh } });
                const o = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = back, .b = am } });
                break :blk .{ r, o };
            },
            else => return self.fail("ovf_odd"),
        };
    } else switch (tag) {
        .add_with_overflow => blk: {
            const b = try self.lowerScalarRef(rhs_ref);
            const s = try self.func.appendInst(self.gpa, self.cur_bb, .add, sty, .{ .bin = .{ .a = a, .b = b } });
            const o = if (!signed)
                try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = s, .b = a } })
            else ov: {
                // Signed add overflow iff ((s ^ a) & (s ^ b)) < 0
                const xa = try self.func.appendInst(self.gpa, self.cur_bb, .bit_xor, sty, .{ .bin = .{ .a = s, .b = a } });
                const xb = try self.func.appendInst(self.gpa, self.cur_bb, .bit_xor, sty, .{ .bin = .{ .a = s, .b = b } });
                const both = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, sty, .{ .bin = .{ .a = xa, .b = xb } });
                const zero = try self.func.addIconst(self.gpa, self.cur_bb, sty, 0);
                break :ov try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .slt, .a = both, .b = zero } });
            };
            break :blk .{ s, o };
        },
        .sub_with_overflow => blk: {
            const b = try self.lowerScalarRef(rhs_ref);
            const d = try self.func.appendInst(self.gpa, self.cur_bb, .sub, sty, .{ .bin = .{ .a = a, .b = b } });
            const o = if (!signed)
                try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = a, .b = b } })
            else ov: {
                // Signed sub overflow iff ((a ^ b) & (a ^ d)) < 0
                const xab = try self.func.appendInst(self.gpa, self.cur_bb, .bit_xor, sty, .{ .bin = .{ .a = a, .b = b } });
                const xad = try self.func.appendInst(self.gpa, self.cur_bb, .bit_xor, sty, .{ .bin = .{ .a = a, .b = d } });
                const both = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, sty, .{ .bin = .{ .a = xab, .b = xad } });
                const zero = try self.func.addIconst(self.gpa, self.cur_bb, sty, 0);
                break :ov try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .slt, .a = both, .b = zero } });
            };
            break :blk .{ d, o };
        },
        .mul_with_overflow => blk: {
            const b = try self.lowerScalarRef(rhs_ref);
            const p = try self.func.appendInst(self.gpa, self.cur_bb, .mul, sty, .{ .bin = .{ .a = a, .b = b } });
            const bits = sty.bitSize(self.target);
            const o: InstId = if (bits < 64) ov: {
                const ext_op: ir.Opcode = if (signed) .sext else .zext;
                const a64 = try self.func.appendInst(self.gpa, self.cur_bb, ext_op, .i64, .{ .un = .{ .a = a } });
                const b64 = try self.func.appendInst(self.gpa, self.cur_bb, ext_op, .i64, .{ .un = .{ .a = b } });
                const p64 = try self.func.appendInst(self.gpa, self.cur_bb, .mul, .i64, .{ .bin = .{ .a = a64, .b = b64 } });
                const p_ext = try self.func.appendInst(self.gpa, self.cur_bb, ext_op, .i64, .{ .un = .{ .a = p } });
                break :ov try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = p64, .b = p_ext } });
            } else ov: {
                const hi = try self.func.appendInst(self.gpa, self.cur_bb, if (signed) .mul_hi_s else .mul_hi_u, .i64, .{ .bin = .{ .a = a, .b = b } });
                const expected_hi = if (signed) exp: {
                    const c63 = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 63);
                    break :exp try self.func.appendInst(self.gpa, self.cur_bb, .shr_s, .i64, .{ .bin = .{ .a = p, .b = c63 } });
                } else try self.func.addIconst(self.gpa, self.cur_bb, .i64, 0);
                break :ov try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = hi, .b = expected_hi } });
            };
            break :blk .{ p, o };
        },
        .shl_with_overflow => blk: {
            const sh = try self.lowerShiftAmount(rhs_ref, sty);
            const r = try self.func.appendInst(self.gpa, self.cur_bb, .shl, sty, .{ .bin = .{ .a = a, .b = sh } });
            const back = try self.func.appendInst(self.gpa, self.cur_bb, if (signed) .shr_s else .shr_u, sty, .{ .bin = .{ .a = r, .b = sh } });
            const o = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = back, .b = a } });
            break :blk .{ r, o };
        },
        else => unreachable,
    };

    const slot_ptr = try self.allocSlotForType(res_ty);
    const al = res_ty.abiAlignment(zcu).toByteUnits() orelse 1;
    const flags = memFlagsForAlign(al, false);
    const off0 = res_ty.structFieldOffset(0, zcu);
    const off1 = res_ty.structFieldOffset(1, zcu);
    _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
        .store = .{ .ptr = slot_ptr, .val = res, .off = @intCast(off0), .flags = subFlags(flags, off0) },
    });
    _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
        .store = .{ .ptr = slot_ptr, .val = ovf, .off = @intCast(off1), .flags = subFlags(flags, off1) },
    });
    return .{ .mem = .{ .ptr = slot_ptr, .ty = res_ty } };
}

pub fn lowerSatArith(self: *LowerCtx, tag: Air.Inst.Tag, lhs_ref: Air.Inst.Ref, rhs_ref: Air.Inst.Ref) LowerError!LoweredVal {
    const lhs_ty = self.air.typeOf(lhs_ref, self.ip);
    if (self.pairIntBits(lhs_ty)) |bits| {
        return self.lowerPairSatArith(tag, lhs_ty, bits, lhs_ref, rhs_ref);
    }
    const odd_bits = self.oddUnsignedBits(lhs_ty);
    const sty = self.mapScalarType(lhs_ty) orelse return self.fail("sat_ty");
    if (!sty.isInt()) return self.fail("sat_nonint");
    if (sty == .i1) {
        // For 1-bit integers (`u1` and `i1`), `a <<| b == a` for every shift amount `b`:
        // `0 <<| b == 0`, `1 <<| b == 1` (saturates to max `1`), `-1 <<| b == -1` (saturates to min `-1`).
        if (tag == .shl_sat) return .{ .scalar = try self.lowerScalarRef(lhs_ref) };
        return self.fail("sat_nonint");
    }
    if (self.oddSignedBits(lhs_ty) != null) return self.fail("odd_signed_sat");
    const signed = self.isSignedIntType(lhs_ty);
    const sty_bits = sty.bitSize(self.target);
    const bits = odd_bits orelse sty_bits;
    const all_ones: u64 = if (bits == 64) std.math.maxInt(u64) else (@as(u64, 1) << @intCast(bits)) - 1;
    const sign_bit: u64 = @as(u64, 1) << @intCast(bits - 1);
    const smax: u64 = sign_bit - 1;
    const smin: u64 = sign_bit;
    const a_raw = try self.lowerScalarRef(lhs_ref);
    const a = if (odd_bits != null) try self.maskOddIfNeeded(a_raw, lhs_ty, sty) else a_raw;

    switch (tag) {
        .add_sat => {
            const b_raw = try self.lowerScalarRef(rhs_ref);
            const b = if (odd_bits != null) try self.maskOddIfNeeded(b_raw, lhs_ty, sty) else b_raw;
            const s = try self.func.appendInst(self.gpa, self.cur_bb, .add, sty, .{ .bin = .{ .a = a, .b = b } });
            if (!signed) {
                const max_c = try self.func.addIconst(self.gpa, self.cur_bb, sty, all_ones);
                // Odd-width unsigned operands are masked strictly narrower than `sty`, so
                // `a + b` cannot wrap in `sty` and overflow is simply `s > all_ones`.
                const ovf = if (odd_bits != null)
                    try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ugt, .a = s, .b = max_c } })
                else
                    try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = s, .b = a } });
                return .{ .scalar = try self.func.appendInst(self.gpa, self.cur_bb, .select, sty, .{ .select = .{ .cond = ovf, .t = max_c, .f = s } }) };
            }
            const xa = try self.func.appendInst(self.gpa, self.cur_bb, .bit_xor, sty, .{ .bin = .{ .a = s, .b = a } });
            const xb = try self.func.appendInst(self.gpa, self.cur_bb, .bit_xor, sty, .{ .bin = .{ .a = s, .b = b } });
            const both = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, sty, .{ .bin = .{ .a = xa, .b = xb } });
            const zero = try self.func.addIconst(self.gpa, self.cur_bb, sty, 0);
            const ovf = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .slt, .a = both, .b = zero } });
            const a_neg = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .slt, .a = a, .b = zero } });
            const c_min = try self.func.addIconst(self.gpa, self.cur_bb, sty, smin);
            const c_max = try self.func.addIconst(self.gpa, self.cur_bb, sty, smax);
            const sat = try self.func.appendInst(self.gpa, self.cur_bb, .select, sty, .{ .select = .{ .cond = a_neg, .t = c_min, .f = c_max } });
            return .{ .scalar = try self.func.appendInst(self.gpa, self.cur_bb, .select, sty, .{ .select = .{ .cond = ovf, .t = sat, .f = s } }) };
        },
        .sub_sat => {
            const b_raw = try self.lowerScalarRef(rhs_ref);
            const b = if (odd_bits != null) try self.maskOddIfNeeded(b_raw, lhs_ty, sty) else b_raw;
            const d = try self.func.appendInst(self.gpa, self.cur_bb, .sub, sty, .{ .bin = .{ .a = a, .b = b } });
            if (!signed) {
                const ovf = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = a, .b = b } });
                const zero = try self.func.addIconst(self.gpa, self.cur_bb, sty, 0);
                return .{ .scalar = try self.func.appendInst(self.gpa, self.cur_bb, .select, sty, .{ .select = .{ .cond = ovf, .t = zero, .f = d } }) };
            }
            const xab = try self.func.appendInst(self.gpa, self.cur_bb, .bit_xor, sty, .{ .bin = .{ .a = a, .b = b } });
            const xad = try self.func.appendInst(self.gpa, self.cur_bb, .bit_xor, sty, .{ .bin = .{ .a = a, .b = d } });
            const both = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, sty, .{ .bin = .{ .a = xab, .b = xad } });
            const zero = try self.func.addIconst(self.gpa, self.cur_bb, sty, 0);
            const ovf = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .slt, .a = both, .b = zero } });
            const a_neg = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .slt, .a = a, .b = zero } });
            const c_min = try self.func.addIconst(self.gpa, self.cur_bb, sty, smin);
            const c_max = try self.func.addIconst(self.gpa, self.cur_bb, sty, smax);
            const sat = try self.func.appendInst(self.gpa, self.cur_bb, .select, sty, .{ .select = .{ .cond = a_neg, .t = c_min, .f = c_max } });
            return .{ .scalar = try self.func.appendInst(self.gpa, self.cur_bb, .select, sty, .{ .select = .{ .cond = ovf, .t = sat, .f = d } }) };
        },
        .mul_sat => {
            const b_raw = try self.lowerScalarRef(rhs_ref);
            const b = if (odd_bits != null) try self.maskOddIfNeeded(b_raw, lhs_ty, sty) else b_raw;
            const p = try self.func.appendInst(self.gpa, self.cur_bb, .mul, sty, .{ .bin = .{ .a = a, .b = b } });
            const ovf: InstId = if (sty_bits < 64) ov: {
                const ext_op: ir.Opcode = if (signed) .sext else .zext;
                const a64 = try self.func.appendInst(self.gpa, self.cur_bb, ext_op, .i64, .{ .un = .{ .a = a } });
                const b64 = try self.func.appendInst(self.gpa, self.cur_bb, ext_op, .i64, .{ .un = .{ .a = b } });
                const p64 = try self.func.appendInst(self.gpa, self.cur_bb, .mul, .i64, .{ .bin = .{ .a = a64, .b = b64 } });
                if (odd_bits != null) {
                    const max_c64 = try self.func.addIconst(self.gpa, self.cur_bb, .i64, all_ones);
                    break :ov try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ugt, .a = p64, .b = max_c64 } });
                }
                const p_ext = try self.func.appendInst(self.gpa, self.cur_bb, ext_op, .i64, .{ .un = .{ .a = p } });
                break :ov try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = p64, .b = p_ext } });
            } else ov: {
                const hi = try self.func.appendInst(self.gpa, self.cur_bb, if (signed) .mul_hi_s else .mul_hi_u, .i64, .{ .bin = .{ .a = a, .b = b } });
                const expected_hi = if (signed) exp: {
                    const c63 = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 63);
                    break :exp try self.func.appendInst(self.gpa, self.cur_bb, .shr_s, .i64, .{ .bin = .{ .a = p, .b = c63 } });
                } else try self.func.addIconst(self.gpa, self.cur_bb, .i64, 0);
                const hi_ovf = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = hi, .b = expected_hi } });
                if (odd_bits != null) {
                    const max_c64 = try self.func.addIconst(self.gpa, self.cur_bb, .i64, all_ones);
                    const lo_ovf = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ugt, .a = p, .b = max_c64 } });
                    break :ov try self.func.appendInst(self.gpa, self.cur_bb, .bit_or, .i1, .{ .bin = .{ .a = hi_ovf, .b = lo_ovf } });
                }
                break :ov hi_ovf;
            };
            if (!signed) {
                const max_c = try self.func.addIconst(self.gpa, self.cur_bb, sty, all_ones);
                return .{ .scalar = try self.func.appendInst(self.gpa, self.cur_bb, .select, sty, .{ .select = .{ .cond = ovf, .t = max_c, .f = p } }) };
            }
            const xab = try self.func.appendInst(self.gpa, self.cur_bb, .bit_xor, sty, .{ .bin = .{ .a = a, .b = b } });
            const zero = try self.func.addIconst(self.gpa, self.cur_bb, sty, 0);
            const neg_res = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .slt, .a = xab, .b = zero } });
            const c_min = try self.func.addIconst(self.gpa, self.cur_bb, sty, smin);
            const c_max = try self.func.addIconst(self.gpa, self.cur_bb, sty, smax);
            const sat = try self.func.appendInst(self.gpa, self.cur_bb, .select, sty, .{ .select = .{ .cond = neg_res, .t = c_min, .f = c_max } });
            return .{ .scalar = try self.func.appendInst(self.gpa, self.cur_bb, .select, sty, .{ .select = .{ .cond = ovf, .t = sat, .f = p } }) };
        },
        .shl_sat => {
            // `shl_sat` allows an arbitrary unsigned integer shift amount `rhs` (not necessarily
            // the same width as `lhs`). Widen `rhs` to `.i64` before testing `b >= bits` so wide
            // shift counts (e.g. `u64` value `256` shifting a `u8`) never truncate to `0`.
            const rhs_ty = self.air.typeOf(rhs_ref, self.ip);
            const rhs_sty = self.mapScalarType(rhs_ty) orelse return self.fail("shl_sat_rhs");
            if (!rhs_sty.isInt()) return self.fail("shl_sat_rhs");
            const b_raw = try self.lowerScalarRef(rhs_ref);
            const b_masked = try self.maskOddIfNeeded(b_raw, rhs_ty, rhs_sty);
            const b64 = if (rhs_sty == .i64)
                b_masked
            else
                try self.func.appendInst(self.gpa, self.cur_bb, .zext, .i64, .{ .un = .{ .a = b_masked } });
            const c_bits64 = try self.func.addIconst(self.gpa, self.cur_bb, .i64, bits);
            const ge_bits = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{
                .icmp = .{ .cond = .uge, .a = b64, .b = c_bits64 },
            });
            const zero64 = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 0);
            // Clamp shift amount to 0 when `b >= bits` so hardware shifts never see out-of-range
            // counts, and `a == 0` with `b >= bits` naturally yields `res = 0` with `ovf = false`.
            const sh_amt64 = try self.func.appendInst(self.gpa, self.cur_bb, .select, .i64, .{
                .select = .{ .cond = ge_bits, .t = zero64, .f = b64 },
            });
            const sh_amt = if (sty == .i64)
                sh_amt64
            else
                try self.func.appendInst(self.gpa, self.cur_bb, .trunc, sty, .{ .un = .{ .a = sh_amt64 } });
            const raw_res = try self.func.appendInst(self.gpa, self.cur_bb, .shl, sty, .{ .bin = .{ .a = a, .b = sh_amt } });
            const res = if (odd_bits != null) blk: {
                const mask_c = try self.func.addIconst(self.gpa, self.cur_bb, sty, all_ones);
                break :blk try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, sty, .{ .bin = .{ .a = raw_res, .b = mask_c } });
            } else raw_res;
            const back = try self.func.appendInst(self.gpa, self.cur_bb, if (signed) .shr_s else .shr_u, sty, .{
                .bin = .{ .a = res, .b = sh_amt },
            });
            const shift_ovf = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{
                .icmp = .{ .cond = .ne, .a = back, .b = a },
            });
            const zero = try self.func.addIconst(self.gpa, self.cur_bb, sty, 0);
            const a_nz = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{
                .icmp = .{ .cond = .ne, .a = a, .b = zero },
            });
            const ge_ovf = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, .i1, .{
                .bin = .{ .a = ge_bits, .b = a_nz },
            });
            const ovf = try self.func.appendInst(self.gpa, self.cur_bb, .bit_or, .i1, .{
                .bin = .{ .a = shift_ovf, .b = ge_ovf },
            });
            if (!signed) {
                const max_c = try self.func.addIconst(self.gpa, self.cur_bb, sty, all_ones);
                return .{ .scalar = try self.func.appendInst(self.gpa, self.cur_bb, .select, sty, .{
                    .select = .{ .cond = ovf, .t = max_c, .f = res },
                }) };
            }
            const a_neg = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{
                .icmp = .{ .cond = .slt, .a = a, .b = zero },
            });
            const c_min = try self.func.addIconst(self.gpa, self.cur_bb, sty, smin);
            const c_max = try self.func.addIconst(self.gpa, self.cur_bb, sty, smax);
            const sat = try self.func.appendInst(self.gpa, self.cur_bb, .select, sty, .{
                .select = .{ .cond = a_neg, .t = c_min, .f = c_max },
            });
            return .{ .scalar = try self.func.appendInst(self.gpa, self.cur_bb, .select, sty, .{
                .select = .{ .cond = ovf, .t = sat, .f = res },
            }) };
        },
        else => return self.fail("shl_sat"),
    }
}

/// Extracts a dense `vm.len`-bit unsigned mask (in an `.i32` with upper bits zeroed) from a
/// SIMD lane-mask vector (`vcmp` output where each lane is all-1s or all-0s).
///
/// How: `vmovemask` (`vpmovmskb`/`pmovmskb` on x86_64, pure NEON on AArch64) extracts the MSB
/// of every byte. For `.i8` lanes that mask is already 1 bit per lane; for `.i16`/`.i32`/`.i64`
/// lanes each lane produces 2/4/8 identical adjacent bits which branchless SWAR shift-or-mask
/// compaction packs down to 1 bit per lane, followed by an optional full-width XOR for inverted
/// predicates (`!=`, `<=`, `>=`).
fn vecMaskToBitmask(self: *LowerCtx, vm: anytype) LowerError!InstId {
    var bits = try self.func.appendInst(self.gpa, self.cur_bb, .vmovemask, .i32, .{
        .un = .{ .a = vm.mask },
    });
    const is_v256 = (vm.sty == .v256);
    switch (vm.elem) {
        .i8 => {},
        .i16 => {
            bits = try emitSwarCompactStep(self, bits, 0x5555_5555, 0);
            bits = try emitSwarCompactStep(self, bits, 0x3333_3333, 1);
            bits = try emitSwarCompactStep(self, bits, 0x0F0F_0F0F, 2);
            bits = try emitSwarCompactStep(self, bits, 0x00FF_00FF, 4);
            if (is_v256) {
                bits = try emitSwarCompactStep(self, bits, 0x0000_FFFF, 8);
            }
        },
        .i32 => {
            bits = try emitSwarCompactStep(self, bits, 0x1111_1111, 0);
            bits = try emitSwarCompactStep(self, bits, 0x0303_0303, 3);
            bits = try emitSwarCompactStep(self, bits, 0x000F_000F, 6);
            if (is_v256) {
                bits = try emitSwarCompactStep(self, bits, 0x0000_00FF, 12);
            }
        },
        .i64 => {
            bits = try emitSwarCompactStep(self, bits, 0x0101_0101, 0);
            bits = try emitSwarCompactStep(self, bits, 0x0003_0003, 7);
            if (is_v256) {
                bits = try emitSwarCompactStep(self, bits, 0x0000_000F, 14);
            }
        },
        else => return self.fail("vec_mask_to_bits"),
    }
    if (vm.inverted) {
        const full_mask: u64 = if (vm.len == 32) 0xFFFF_FFFF else (@as(u64, 1) << @intCast(vm.len)) - 1;
        const fm = try self.func.addIconst(self.gpa, self.cur_bb, .i32, full_mask);
        bits = try self.func.appendInst(self.gpa, self.cur_bb, .bit_xor, .i32, .{
            .bin = .{ .a = bits, .b = fm },
        });
    }
    return bits;
}

/// Emits one SWAR bit-compaction stage: `x & mask` when `shift == 0`, else `(x | (x >> shift)) & mask`.
fn emitSwarCompactStep(self: *LowerCtx, x: InstId, mask_val: u32, shift: u5) LowerError!InstId {
    const val = if (shift == 0) x else blk: {
        const sh_c = try self.func.addIconst(self.gpa, self.cur_bb, .i32, shift);
        const shr = try self.func.appendInst(self.gpa, self.cur_bb, .shr_u, .i32, .{
            .bin = .{ .a = x, .b = sh_c },
        });
        break :blk try self.func.appendInst(self.gpa, self.cur_bb, .bit_or, .i32, .{
            .bin = .{ .a = x, .b = shr },
        });
    };
    const m_c = try self.func.addIconst(self.gpa, self.cur_bb, .i32, mask_val);
    return self.func.appendInst(self.gpa, self.cur_bb, .bit_and, .i32, .{
        .bin = .{ .a = val, .b = m_c },
    });
}

/// Converts a `.vec_bits` or `.vec_mask` (`@Vector(N, bool)` / `@Vector(N, u1)`)
/// into a canonical `.i64` bitmask with lane `i` in bit `i` and upper bits `len..64` zeroed.
pub fn vecBoolToBits(self: *LowerCtx, val: LoweredVal, len: u8) LowerError!InstId {
    switch (val) {
        .vec_bits => |vb| {
            if (vb.len != len) return self.fail("vec_bits_len");
            return vb.bits;
        },
        .vec_mask => |vm| {
            if (vm.len != len) return self.fail("vec_mask_to_bits");
            const bits32 = try vecMaskToBitmask(self, vm);
            return self.func.appendInst(self.gpa, self.cur_bb, .zext, .i64, .{ .un = .{ .a = bits32 } });
        },
        else => return self.fail("vec_bool_val"),
    }
}

/// Emits one scalar reduction step (`Add`/`And`/`Or`/`Xor`/`Min`/`Max`) for lane-by-lane
/// vector reductions on `wideIntVecInfo`, `packedIntVecInfo`, and `Min`/`Max` on `v128`.
pub fn emitScalarReduceStep(
    self: *LowerCtx,
    op: std.builtin.ReduceOp,
    sty: ScalarType,
    signed: bool,
    acc: InstId,
    lane: InstId,
) LowerError!InstId {
    return switch (op) {
        .Add => self.func.appendInst(self.gpa, self.cur_bb, .add, sty, .{ .bin = .{ .a = acc, .b = lane } }),
        .And => self.func.appendInst(self.gpa, self.cur_bb, .bit_and, sty, .{ .bin = .{ .a = acc, .b = lane } }),
        .Or => self.func.appendInst(self.gpa, self.cur_bb, .bit_or, sty, .{ .bin = .{ .a = acc, .b = lane } }),
        .Xor => self.func.appendInst(self.gpa, self.cur_bb, .bit_xor, sty, .{ .bin = .{ .a = acc, .b = lane } }),
        .Min => blk: {
            const cond = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{
                .icmp = .{ .cond = if (signed) .slt else .ult, .a = lane, .b = acc },
            });
            break :blk self.func.appendInst(self.gpa, self.cur_bb, .select, sty, .{
                .select = .{ .cond = cond, .t = lane, .f = acc },
            });
        },
        .Max => blk: {
            const cond = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{
                .icmp = .{ .cond = if (signed) .sgt else .ugt, .a = lane, .b = acc },
            });
            break :blk self.func.appendInst(self.gpa, self.cur_bb, .select, sty, .{
                .select = .{ .cond = cond, .t = lane, .f = acc },
            });
        },
        else => self.fail("reduce_op"),
    };
}

/// Lowers equality and ordering comparisons on little-endian `> 128`-bit byte-aligned integers
/// (`u256`, `u384`, `i256`, etc.) branchlessly across their 64-bit limbs.
pub fn lowerCmpWideInt(self: *LowerCtx, tag: Air.Inst.Tag, lhs_ty: Type, lhs_ref: Air.Inst.Ref, rhs_ref: Air.Inst.Ref) LowerError!InstId {
    const zcu = self.zcu;
    const limbs: usize = @intCast(lhs_ty.intInfo(zcu).bits / 64);
    const signed = self.isSignedIntType(lhs_ty);
    const a_val = try self.lowerRef(lhs_ref);
    const b_val = try self.lowerRef(rhs_ref);
    const a_ptr = try self.ensureMemPtr(a_val, lhs_ty);
    const b_ptr = try self.ensureMemPtr(b_val, lhs_ty);
    const al = lhs_ty.abiAlignment(zcu).toByteUnits() orelse 1;
    const base_flags = memFlagsForAlign(al, false);

    if (tag == .cmp_eq or tag == .cmp_eq_optimized or tag == .cmp_neq or tag == .cmp_neq_optimized) {
        var diff = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 0);
        for (0..limbs) |i| {
            const off: u64 = @as(u64, i) * 8;
            const fl = subFlags(base_flags, off);
            const la = try self.func.appendInst(self.gpa, self.cur_bb, .load, .i64, .{
                .load = .{ .ptr = a_ptr, .off = @intCast(off), .flags = fl },
            });
            const lb = try self.func.appendInst(self.gpa, self.cur_bb, .load, .i64, .{
                .load = .{ .ptr = b_ptr, .off = @intCast(off), .flags = fl },
            });
            const x = try self.func.appendInst(self.gpa, self.cur_bb, .bit_xor, .i64, .{ .bin = .{ .a = la, .b = lb } });
            diff = try self.func.appendInst(self.gpa, self.cur_bb, .bit_or, .i64, .{ .bin = .{ .a = diff, .b = x } });
        }
        const zero = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 0);
        const cond: ir.ICmpCond = if (tag == .cmp_eq or tag == .cmp_eq_optimized) .eq else .ne;
        return self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{
            .icmp = .{ .cond = cond, .a = diff, .b = zero },
        });
    }

    // Branchless bottom-up limb recurrence:
    // `res[i] = if (lhs[i] == rhs[i]) res[i-1] else (lhs[i] < rhs[i])`
    // with `res[-1] = false` for `<` / `>` and `res[-1] = true` for `<=` / `>=`.
    // Swapping `(a, b)` maps `>` -> `<` and `>=` -> `<=`.
    const swap = (tag == .cmp_gt or tag == .cmp_gt_optimized or tag == .cmp_gte or tag == .cmp_gte_optimized);
    const or_eq = (tag == .cmp_lte or tag == .cmp_lte_optimized or tag == .cmp_gte or tag == .cmp_gte_optimized);
    const lhs_p = if (swap) b_ptr else a_ptr;
    const rhs_p = if (swap) a_ptr else b_ptr;
    var res = try self.func.addIconst(self.gpa, self.cur_bb, .i1, if (or_eq) 1 else 0);
    for (0..limbs) |i| {
        const off: u64 = @as(u64, i) * 8;
        const fl = subFlags(base_flags, off);
        const la = try self.func.appendInst(self.gpa, self.cur_bb, .load, .i64, .{
            .load = .{ .ptr = lhs_p, .off = @intCast(off), .flags = fl },
        });
        const lb = try self.func.appendInst(self.gpa, self.cur_bb, .load, .i64, .{
            .load = .{ .ptr = rhs_p, .off = @intCast(off), .flags = fl },
        });
        const lt_cond: ir.ICmpCond = if (signed and i == limbs - 1) .slt else .ult;
        const is_lt = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{
            .icmp = .{ .cond = lt_cond, .a = la, .b = lb },
        });
        const is_eq = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{
            .icmp = .{ .cond = .eq, .a = la, .b = lb },
        });
        res = try self.func.appendInst(self.gpa, self.cur_bb, .select, .i1, .{
            .select = .{ .cond = is_eq, .t = res, .f = is_lt },
        });
    }
    return res;
}

/// Lowers saturating `add_sat` / `sub_sat` for `65..128`-bit integer pairs
/// (e.g., `i96` timestamps/durations inside `Compilation.Timer.finish`).
///
/// Both high lanes are canonicalized first so `bits < 128` overflow reduces
/// cleanly to `raw_hi != canon_hi` (since the full 128-bit sum/diff cannot
/// wrap for inputs `<= 127` bits). Full 128-bit ops detect carry/borrow out
/// of bit 127 (unsigned) or sign-bit flip (signed).
pub fn lowerPairSatArith(
    self: *LowerCtx,
    tag: Air.Inst.Tag,
    lhs_ty: Type,
    bits: u16,
    lhs_ref: Air.Inst.Ref,
    rhs_ref: Air.Inst.Ref,
) LowerError!LoweredVal {
    if (tag != .add_sat and tag != .sub_sat) return self.fail("sat_pair_op");
    const signed = self.isSignedIntType(lhs_ty);
    const a_raw = try self.lowerPair128Ref(lhs_ref);
    const b_raw = try self.lowerPair128Ref(rhs_ref);
    const a_lo = a_raw.lo;
    const b_lo = b_raw.lo;
    const a_hi = try self.canonPairHi(a_raw.hi, bits, signed);
    const b_hi = try self.canonPairHi(b_raw.hi, bits, signed);
    const hi_bits: u16 = bits - 64;

    const lo: InstId, const raw_hi: InstId, const ovf_full: InstId = switch (tag) {
        .add_sat => blk: {
            const sum_lo = try self.func.appendInst(self.gpa, self.cur_bb, .add, .i64, .{ .bin = .{ .a = a_lo, .b = b_lo } });
            const carry1 = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{
                .icmp = .{ .cond = .ult, .a = sum_lo, .b = a_lo },
            });
            const carry_i64 = try self.func.appendInst(self.gpa, self.cur_bb, .zext, .i64, .{ .un = .{ .a = carry1 } });
            const hi0 = try self.func.appendInst(self.gpa, self.cur_bb, .add, .i64, .{ .bin = .{ .a = a_hi, .b = b_hi } });
            const r_hi = try self.func.appendInst(self.gpa, self.cur_bb, .add, .i64, .{ .bin = .{ .a = hi0, .b = carry_i64 } });
            const ovf: InstId = if (!signed) o: {
                const c_hi0 = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{
                    .icmp = .{ .cond = .ult, .a = hi0, .b = a_hi },
                });
                const c_hi1 = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{
                    .icmp = .{ .cond = .ult, .a = r_hi, .b = hi0 },
                });
                break :o try self.func.appendInst(self.gpa, self.cur_bb, .bit_or, .i1, .{
                    .bin = .{ .a = c_hi0, .b = c_hi1 },
                });
            } else o: {
                // Signed 128-bit add overflows iff ((r_hi ^ a_hi) & (r_hi ^ b_hi)) < 0.
                const xa = try self.func.appendInst(self.gpa, self.cur_bb, .bit_xor, .i64, .{ .bin = .{ .a = r_hi, .b = a_hi } });
                const xb = try self.func.appendInst(self.gpa, self.cur_bb, .bit_xor, .i64, .{ .bin = .{ .a = r_hi, .b = b_hi } });
                const both = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, .i64, .{ .bin = .{ .a = xa, .b = xb } });
                const zero = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 0);
                break :o try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{
                    .icmp = .{ .cond = .slt, .a = both, .b = zero },
                });
            };
            break :blk .{ sum_lo, r_hi, ovf };
        },
        .sub_sat => blk: {
            const borrow1 = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{
                .icmp = .{ .cond = .ult, .a = a_lo, .b = b_lo },
            });
            const borrow_i64 = try self.func.appendInst(self.gpa, self.cur_bb, .zext, .i64, .{ .un = .{ .a = borrow1 } });
            const diff_lo = try self.func.appendInst(self.gpa, self.cur_bb, .sub, .i64, .{ .bin = .{ .a = a_lo, .b = b_lo } });
            const hi0 = try self.func.appendInst(self.gpa, self.cur_bb, .sub, .i64, .{ .bin = .{ .a = a_hi, .b = b_hi } });
            const r_hi = try self.func.appendInst(self.gpa, self.cur_bb, .sub, .i64, .{ .bin = .{ .a = hi0, .b = borrow_i64 } });
            const ovf: InstId = if (!signed) o: {
                const b_hi0 = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{
                    .icmp = .{ .cond = .ult, .a = a_hi, .b = b_hi },
                });
                const b_hi1 = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{
                    .icmp = .{ .cond = .ult, .a = hi0, .b = borrow_i64 },
                });
                break :o try self.func.appendInst(self.gpa, self.cur_bb, .bit_or, .i1, .{
                    .bin = .{ .a = b_hi0, .b = b_hi1 },
                });
            } else o: {
                // Signed 128-bit sub overflows iff ((a_hi ^ b_hi) & (a_hi ^ r_hi)) < 0.
                const xab = try self.func.appendInst(self.gpa, self.cur_bb, .bit_xor, .i64, .{ .bin = .{ .a = a_hi, .b = b_hi } });
                const xad = try self.func.appendInst(self.gpa, self.cur_bb, .bit_xor, .i64, .{ .bin = .{ .a = a_hi, .b = r_hi } });
                const both = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, .i64, .{ .bin = .{ .a = xab, .b = xad } });
                const zero = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 0);
                break :o try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{
                    .icmp = .{ .cond = .slt, .a = both, .b = zero },
                });
            };
            break :blk .{ diff_lo, r_hi, ovf };
        },
        else => unreachable,
    };

    const canon_hi = try self.canonPairHi(raw_hi, bits, signed);
    // For `bits < 128`, unsigned `sub_sat` underflows when `ovf_full` (borrow out of bit 127);
    // all other `bits < 128` ops cannot wrap 128 bits, so `raw_hi != canon_hi` is exact.
    const ovf: InstId = if (bits == 128 or (!signed and tag == .sub_sat))
        ovf_full
    else
        try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{
            .icmp = .{ .cond = .ne, .a = raw_hi, .b = canon_hi },
        });

    if (!signed) {
        const sat_lo_val: u64 = if (tag == .add_sat) std.math.maxInt(u64) else 0;
        const sat_hi_val: u64 = if (tag == .add_sat)
            (if (hi_bits == 64) std.math.maxInt(u64) else (@as(u64, 1) << @intCast(hi_bits)) - 1)
        else
            0;
        const c_sat_lo = try self.func.addIconst(self.gpa, self.cur_bb, .i64, sat_lo_val);
        const c_sat_hi = try self.func.addIconst(self.gpa, self.cur_bb, .i64, sat_hi_val);
        const res_lo = try self.func.appendInst(self.gpa, self.cur_bb, .select, .i64, .{
            .select = .{ .cond = ovf, .t = c_sat_lo, .f = lo },
        });
        const res_hi = try self.func.appendInst(self.gpa, self.cur_bb, .select, .i64, .{
            .select = .{ .cond = ovf, .t = c_sat_hi, .f = canon_hi },
        });
        return .{ .pair128 = .{ .lo = res_lo, .hi = res_hi } };
    }

    const smax_hi: u64 = (@as(u64, 1) << @intCast(hi_bits - 1)) - 1;
    const smin_hi: u64 = 0 -% (@as(u64, 1) << @intCast(hi_bits - 1));
    const zero = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 0);
    const a_neg = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{
        .icmp = .{ .cond = .slt, .a = a_hi, .b = zero },
    });
    const c_max_lo = try self.func.addIconst(self.gpa, self.cur_bb, .i64, std.math.maxInt(u64));
    const c_min_hi = try self.func.addIconst(self.gpa, self.cur_bb, .i64, smin_hi);
    const c_max_hi = try self.func.addIconst(self.gpa, self.cur_bb, .i64, smax_hi);
    const sat_lo = try self.func.appendInst(self.gpa, self.cur_bb, .select, .i64, .{
        .select = .{ .cond = a_neg, .t = zero, .f = c_max_lo },
    });
    const sat_hi = try self.func.appendInst(self.gpa, self.cur_bb, .select, .i64, .{
        .select = .{ .cond = a_neg, .t = c_min_hi, .f = c_max_hi },
    });
    const res_lo = try self.func.appendInst(self.gpa, self.cur_bb, .select, .i64, .{
        .select = .{ .cond = ovf, .t = sat_lo, .f = lo },
    });
    const res_hi = try self.func.appendInst(self.gpa, self.cur_bb, .select, .i64, .{
        .select = .{ .cond = ovf, .t = sat_hi, .f = canon_hi },
    });
    return .{ .pair128 = .{ .lo = res_lo, .hi = res_hi } };
}

pub fn lowerShiftAmount(self: *LowerCtx, rhs_ref: Air.Inst.Ref, target_sty: ScalarType) LowerError!InstId {
    const zcu = self.zcu;
    const ip = self.ip;
    const rhs_ty = self.air.typeOf(rhs_ref, ip);
    if (rhs_ref.toInterned()) |rhs_ip| {
        const val = Value.fromInterned(rhs_ip);
        if (val.isUndef(zcu)) {
            return self.func.appendInst(self.gpa, self.cur_bb, .undef, target_sty, .{ .none = {} });
        }
        const shift_u64 = val.toUnsignedInt(zcu);
        const bits = target_sty.bitSize(self.target);
        const mask: u64 = if (bits >= 64) std.math.maxInt(u64) else (@as(u64, 1) << @intCast(bits)) - 1;
        return self.func.addIconst(self.gpa, self.cur_bb, target_sty, shift_u64 & mask);
    }
    const rhs_sty = self.mapScalarType(rhs_ty) orelse return self.fail("shift_amt_ty");
    const raw = try self.lowerScalarRef(rhs_ref);
    if (rhs_sty == target_sty) return raw;
    if (rhs_sty.bitSize(self.target) < target_sty.bitSize(self.target)) {
        return self.func.appendInst(self.gpa, self.cur_bb, .zext, target_sty, .{ .un = .{ .a = raw } });
    }
    return self.func.appendInst(self.gpa, self.cur_bb, .trunc, target_sty, .{ .un = .{ .a = raw } });
}

