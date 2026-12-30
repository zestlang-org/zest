//! Target ABI classification and parameter/return/call lowering for AIR -> ZestSSA.
//!
//! Handles AArch64 HFA/HVA and AAPCS64 classification, System V AMD64 and Win64
//! aggregate passing/return lowering, `lowerArg`, `lowerRet`, `lowerRetLoad`, and
//! `lowerCall` (including constant `std.mem.eql(u8, ...)` recognition).
//! Extracted from `lower_air.zig` and re-attached to `LowerCtx` via method aliases.

const std = @import("std");
const assert = std.debug.assert;

const Air = @import("../../Air.zig");
const InternPool = @import("../../InternPool.zig");
const Type = @import("../../Type.zig");
const Value = @import("../../Value.zig");
const Zcu = @import("../../Zcu.zig");
const ZestCommon = @import("../../zest_common.zig");
const codegen = @import("../../codegen.zig");
const x86_64_abi = @import("../../codegen/x86_64/abi.zig");

const ir = @import("../ir.zig");
const a64_target = @import("../arch/aarch64/target.zig");
const lower_air = @import("../lower_air.zig");

const InstId = ir.InstId;
const BlockId = ir.BlockId;
const ScalarType = ir.ScalarType;
const ICmpCond = ir.ICmpCond;
const MemFlags = ir.MemFlags;

const LowerError = lower_air.LowerError;
const LoweredVal = lower_air.LoweredVal;
const RetAbi = lower_air.RetAbi;
const LowerCtx = lower_air.LowerCtx;
const intTyForBytes = LowerCtx.intTyForBytes;
const memFlagsForAlign = LowerCtx.memFlagsForAlign;
const subFlags = LowerCtx.subFlags;

/// Recursively detects any floating-point or SIMD vector element inside `ty`
/// (including nested structs, unions, arrays like `[2]f32`, and `@Vector(2, f32)`),
/// matching `codegen/aarch64/Select.zig:CallAbiIterator.homogeneousAggregateBaseType`
/// so HFAs/HVAs are never misclassified as GP `gp_agg`.
fn containsFloatOrVector(ty: Type, zcu: *Zcu, depth: u8) bool {
    if (depth >= 16) return true; // Conservative bailout on deep nesting.
    if (!ty.hasRuntimeBits(zcu)) return false;
    return switch (ty.zigTypeTag(zcu)) {
        .float, .vector => true,
        .array => containsFloatOrVector(ty.childType(zcu), zcu, depth + 1),
        .@"struct" => {
            if (ty.containerLayout(zcu) == .@"packed") return false;
            const count = ty.structFieldCount(zcu);
            for (0..count) |fi| {
                if (containsFloatOrVector(ty.fieldType(fi, zcu), zcu, depth + 1)) return true;
            }
            return false;
        },
        .@"union" => {
            if (ty.containerLayout(zcu) == .@"packed") return false;
            const ip = &zcu.intern_pool;
            const loaded = zcu.typeToUnion(ty) orelse return true;
            for (loaded.field_types.get(ip)) |ft| {
                if (containsFloatOrVector(Type.fromInterned(ft), zcu, depth + 1)) return true;
            }
            return false;
        },
        else => false,
    };
}

/// Mirrors `Select.zig`'s `CallAbiIterator.homogeneousAggregateBaseType` verbatim
/// (including `mergeHfaField`'s handling of leading non-float fields at
/// `Select.zig:12413-12424`) so ZestSSA and upstream `Select.zig` never disagree on
/// GP vs FP register placement across call boundaries.
fn aarch64HfaBaseType(zcu: *Zcu, initial_ty: InternPool.Index) ?a64_target.HfaBase {
    const ip = &zcu.intern_pool;
    var ty = initial_ty;
    return type_key: switch (ip.indexToKey(ty)) {
        .array_type => |array_type| {
            ty = array_type.child;
            continue :type_key ip.indexToKey(ty);
        },
        .vector_type => switch (Type.fromInterned(ty).abiSize(zcu)) {
            8 => .vector64,
            16 => .vector128,
            else => null,
        },
        .simple_type => |simple_type| switch (simple_type) {
            .f16 => .half,
            .f32 => .single,
            .f64 => .double,
            .f128 => .quad,
            .c_longdouble => switch (zcu.getTarget().cTypeBitSize(.longdouble).?) {
                64 => .double,
                80 => null,
                128 => .quad,
                else => null,
            },
            else => null,
        },
        .struct_type => blk: {
            const loaded = ip.loadStructType(ty);
            if (loaded.layout == .@"packed") break :blk null;
            var common: ?a64_target.HfaBase = null;
            for (0.., loaded.field_types.get(ip)) |fi, ft| {
                if (loaded.field_is_comptime_bits.get(ip, fi)) continue;
                if (loaded.field_aligns.getOrNone(ip, fi) != .none) break :blk null;
                if (!Type.fromInterned(ft).hasRuntimeBits(zcu)) continue;
                const fdt = aarch64HfaBaseType(zcu, ft);
                if (!a64_target.mergeHfaField(&common, fdt)) break :blk null;
            }
            break :blk common;
        },
        .tuple_type => |tuple_type| blk: {
            var common: ?a64_target.HfaBase = null;
            for (tuple_type.values.get(ip), tuple_type.types.get(ip)) |fv, ft| {
                if (fv != .none) continue;
                const fdt = aarch64HfaBaseType(zcu, ft);
                if (!a64_target.mergeHfaField(&common, fdt)) break :blk null;
            }
            break :blk common;
        },
        else => null,
    };
}

/// Returns true if `ty` is classified as an AArch64 HFA/HVA (`v0..v3`) by
/// `Select.zig`'s `CallAbiIterator` (and must therefore fall back).
/// Non-HFA mixed-float structs (e.g. `math.frexp.Frexp(f64) = struct { significand: f64,
/// exponent: i32 }`) return false so they classify as `.gp_agg` / `.gp_pair` / `.sret`.
/// For Zig `.auto`, `Select.zig:12375` (`homogeneousAggregateBaseType`) never treats
/// unions as HFAs, so they return false. Under real AAPCS64 C ABI (`is_c_abi`),
/// `extern union` types containing floats or vectors stay fail-closed because a
/// homogeneous float/vector `extern union` is an HFA/HVA passed/returned in `v0..v3`.
pub fn isAarch64Hfa(self: *const LowerCtx, ty: Type, is_c_abi: bool) bool {
    const zcu = self.zcu;
    if (!ty.hasRuntimeBits(zcu)) return false;
    return switch (ty.zigTypeTag(zcu)) {
        .@"struct" => blk: {
            if (ty.containerLayout(zcu) == .@"packed") break :blk false;
            const fdt = aarch64HfaBaseType(zcu, ty.toIntern());
            break :blk a64_target.isHfaFromBase(ty.abiSize(zcu), fdt);
        },
        .@"union" => is_c_abi and ty.containerLayout(zcu) == .@"extern" and containsFloatOrVector(ty, zcu, 0),
        // Under Zig `.auto`, `Select.zig`'s `CallAbiIterator` never treats top-level
        // `.array_type` as an HFA/HVA (`1..8B` -> GP, `9..16B` -> GP pair, `>16B` -> indirect).
        // Nested arrays inside structs (like `BlockVec(N)`) are still inspected recursively
        // by `aarch64HfaBaseType`. Under C ABI (`is_c_abi`), keep float/vector arrays fail-closed.
        .array => is_c_abi and containsFloatOrVector(ty, zcu, 0),
        .float, .vector => true,
        else => false,
    };
}

/// Returns true if `ty` is an AArch64 2-element `f128` HFA (e.g. `Complex(f128)`),
/// which AAPCS64 passes and returns in two consecutive Q registers (`v0, v1`).
pub fn isAarch64F128PairHfa(self: *const LowerCtx, ty: Type) bool {
    const zcu = self.zcu;
    if (!self.isAarch64()) return false;
    if (!ty.hasRuntimeBits(zcu)) return false;
    if (ty.abiSize(zcu) != 32) return false;
    const ip = self.ip;
    const intern = ty.toIntern();
    return switch (ip.indexToKey(intern)) {
        .struct_type => blk: {
            const loaded = ip.loadStructType(intern);
            if (loaded.layout == .@"packed") break :blk false;
            if (aarch64HfaBaseType(zcu, intern) != .quad) break :blk false;
            var rt_fields: usize = 0;
            for (0.., loaded.field_types.get(ip)) |fi, ft| {
                if (loaded.field_is_comptime_bits.get(ip, fi)) continue;
                const fty = Type.fromInterned(ft);
                if (!fty.hasRuntimeBits(zcu)) continue;
                if (!self.isA64F128(fty)) break :blk false;
                rt_fields += 1;
            }
            break :blk rt_fields == 2;
        },
        else => false,
    };
}

const A64FloatHfa = struct {
    base: a64_target.HfaBase,
    elem_bytes: u64,
    count: u8,
};

/// Strict recursive base-type classifier for `.auto` AArch64 `f16`/`f32`/`f64`/`f128` HFAs.
/// Unlike `aarch64HfaBaseType` (which mirrors `Select.zig`'s leading-non-float quirk
/// to fail closed safely), this returns `null` on ANY non-float runtime field so
/// mixed structs like `{ i32, f64 }`, `f80` aggregates, packed structs,
/// custom-aligned fields, and unions stay fail-closed.
fn aarch64StrictFloatHfaBase(zcu: *Zcu, initial_ty: InternPool.Index, depth: u8) ?a64_target.HfaBase {
    if (depth >= 16) return null;
    const ip = &zcu.intern_pool;
    var ty = initial_ty;
    return type_key: switch (ip.indexToKey(ty)) {
        .array_type => |array_type| {
            if (array_type.len == 0 or array_type.len > 4) return null;
            ty = array_type.child;
            continue :type_key ip.indexToKey(ty);
        },
        .simple_type => |simple_type| switch (simple_type) {
            .f16 => .half,
            .f32 => .single,
            .f64 => .double,
            .f128 => .quad,
            .c_longdouble => switch (zcu.getTarget().cTypeBitSize(.longdouble).?) {
                64 => .double,
                128 => .quad,
                else => null,
            },
            else => null,
        },
        .struct_type => blk: {
            const loaded = ip.loadStructType(ty);
            if (loaded.layout == .@"packed") break :blk null;
            var common: ?a64_target.HfaBase = null;
            for (0.., loaded.field_types.get(ip)) |fi, ft| {
                if (loaded.field_is_comptime_bits.get(ip, fi)) continue;
                if (loaded.field_aligns.getOrNone(ip, fi) != .none) break :blk null;
                if (!Type.fromInterned(ft).hasRuntimeBits(zcu)) continue;
                const fdt = aarch64StrictFloatHfaBase(zcu, ft, depth + 1) orelse break :blk null;
                if (common == null) common = fdt else if (fdt != common) break :blk null;
            }
            break :blk common;
        },
        .tuple_type => |tuple_type| blk: {
            var common: ?a64_target.HfaBase = null;
            for (tuple_type.values.get(ip), tuple_type.types.get(ip)) |fv, ft| {
                if (fv != .none) continue;
                // Match `Select.zig:12416-12425` (`homogeneousTupleBaseType`): tuples do NOT
                // skip zero-bit fields, so `struct { f64, void }` is NOT an HFA.
                const fdt = aarch64StrictFloatHfaBase(zcu, ft, depth + 1) orelse break :blk null;
                if (common == null) common = fdt else if (fdt != common) break :blk null;
            }
            break :blk common;
        },
        else => null,
    };
}

/// Classifies a non-packed AArch64 `.auto` 1..4-element `f16`/`f32`/`f64`/`f128` HFA
/// (e.g. `struct { f16 }`, `struct { f128 }`, `[2]f64`, `[3]f32`, `struct { x: f64, y: f64 }`)
/// whose ABI size is exactly `count * elem_bytes`.
pub fn a64FloatHfa(self: *const LowerCtx, ty: Type) ?A64FloatHfa {
    const zcu = self.zcu;
    if (!self.isAarch64() or !ty.hasRuntimeBits(zcu)) return null;
    const tag = ty.zigTypeTag(zcu);
    if (tag != .array and tag != .@"struct") return null;
    if (tag == .@"struct" and ty.containerLayout(zcu) == .@"packed") return null;
    const base = aarch64StrictFloatHfaBase(zcu, ty.toIntern(), 0) orelse return null;
    const elem_bytes: u64 = switch (base) {
        .half => 2,
        .single => 4,
        .double => 8,
        .quad => 16,
        else => return null,
    };
    const abi_size = ty.abiSize(zcu);
    if (abi_size == 0 or abi_size % elem_bytes != 0) return null;
    const count = abi_size / elem_bytes;
    if (count < 1 or count > 4) return null;
    return .{ .base = base, .elem_bytes = elem_bytes, .count = @intCast(count) };
}

/// Classifies a non-packed AArch64 `.auto` 1..4-element HFA/HVA using
/// `Select.zig`'s exact `CallAbiIterator` rules (`Select.zig:12182-12194`,
/// `12232-12240`, `12375-12425`), including `mergeHfaField`'s leading-non-float
/// behavior (e.g. `struct { Type.Formatter, f128 }` -> 2x `.quad` in `v0, v1`)
/// and `.vector64`/`.vector128` HVAs.
///
/// ONLY valid for Zig `.auto` calling convention (never C ABI `is_c_abi`),
/// where upstream `Select.zig` splits the aggregate into `count` consecutive
/// `elem_bytes`-wide vector register parts (`v0..v7`) via `CallAbiIterator.vectors`.
pub fn a64AutoHfa(self: *const LowerCtx, ty: Type) ?A64FloatHfa {
    if (self.a64FloatHfa(ty)) |hfa| return hfa;
    const zcu = self.zcu;
    if (!self.isAarch64() or !ty.hasRuntimeBits(zcu)) return null;
    if (ty.zigTypeTag(zcu) != .@"struct") return null;
    if (ty.containerLayout(zcu) == .@"packed") return null;
    const base = aarch64HfaBaseType(zcu, ty.toIntern()) orelse return null;
    const elem_bytes: u64 = @as(u64, 1) << base.log2Size();
    const abi_size = ty.abiSize(zcu);
    if (abi_size == 0 or abi_size % elem_bytes != 0) return null;
    const count = abi_size / elem_bytes;
    if (count < 1 or count > 4) return null;
    return .{ .base = base, .elem_bytes = elem_bytes, .count = @intCast(count) };
}

/// Returns scalar type and element byte stride for a 2-element AArch64 float HFA
/// (`f16`, `f32`, `f64`, or `f128` pairs such as `Complex(f16)`, `Modf(f64)`, or
/// `Complex(f128)`), returned in `v0, v1`. `f16` elements are carried as `.v128`
/// (`vsplat(.i16)` / `vextract(.i16, 0)`) matching Ph49's `f16` HFA arg convention.
pub fn a64FloatHfaPair(self: *const LowerCtx, ty: Type) ?struct { sty: ScalarType, elem_bytes: i32 } {
    const hfa = self.a64FloatHfa(ty) orelse return null;
    if (hfa.count != 2) return null;
    const sty: ScalarType = switch (hfa.base) {
        .half => .v128,
        .single => .f32,
        .double => .f64,
        .quad => .v128,
        else => return null,
    };
    return .{ .sty = sty, .elem_bytes = @intCast(hfa.elem_bytes) };
}

/// Returns layout info for a non-power-of-two/wide integer `@Vector` (such as
/// `@Vector(6, usize)` in `Target.Cpu.Feature.Set`) that does not fit in a single
/// `v128`/`v256` register and is instead stored in a `.mem` stack slot and scalarized.
pub fn wideIntVecInfo(self: *const LowerCtx, ty: Type) ?struct { len: usize, elem_ty: Type, elem_sty: ScalarType, elem_bytes: u64 } {
    const zcu = self.zcu;
    if (ty.zigTypeTag(zcu) != .vector) return null;
    if (self.mapVectorType(ty) != null) return null;
    const len: usize = @intCast(ty.vectorLen(zcu));
    if (len == 0 or len > 64) return null;
    const elem_ty = ty.childType(zcu);
    if (elem_ty.zigTypeTag(zcu) != .int) return null;
    if (self.oddUnsignedBits(elem_ty) != null or self.oddSignedBits(elem_ty) != null) return null;
    const elem_sty = self.mapScalarType(elem_ty) orelse return null;
    if (!elem_sty.isInt() or elem_sty == .i1) return null;
    const elem_bytes = elem_ty.abiSize(zcu);
    if (elem_bytes == 0 or elem_bytes * len > ty.abiSize(zcu)) return null;
    return .{ .len = len, .elem_ty = elem_ty, .elem_sty = elem_sty, .elem_bytes = elem_bytes };
}

/// Darwin ARM64 C ABI (`.aarch64_aapcs_darwin`) requires callers to sign/zero-extend
/// `< 32`-bit integer/bool register arguments and callees to extend `< 32`-bit returns
/// to 32 bits. Return true if `ty` is a `< 32`-bit non-float scalar requiring extension.
pub fn isSub32IntScalar(self: *const LowerCtx, ty: Type) bool {
    if (ty.zigTypeTag(self.zcu) == .float) return false;
    return ty.abiSize(self.zcu) < 4;
}

/// Extends a sub-32-bit non-float scalar value to `.i32` per Darwin AAPCS64
/// (`sext` for signed integers/enums, `zext` for unsigned/bool/error_set;
/// odd-width unsigned values are masked first so garbage upper bits never leak).
pub fn extendDarwinSub32(self: *LowerCtx, val_id: InstId, ty: Type) LowerError!InstId {
    const sty = self.mapScalarType(ty) orelse return self.fail("darwin_sub32_ty");
    if (sty == .i32 or sty == .i64 or sty == .ptr or sty.isFloat() or sty.isVector() or sty == .void) {
        return val_id;
    }
    const canon = try self.canonOddIfNeeded(val_id, ty, sty);
    const op: ir.Opcode = if (self.isSignedIntType(ty)) .sext else .zext;
    return self.func.appendInst(self.gpa, self.cur_bb, op, .i32, .{ .un = .{ .a = canon } });
}

/// Returns per-register scalar type, element byte stride, and register count (1 or 2)
/// for an AArch64 HFA/HVA returned in `v0` (`.fp_single`) or `v0, v1` (`.fp_pair`).
/// Under Zig `.auto` (`!is_c_abi`), covers 1- and 2-element float/vector HVAs such as
/// `crypto.aes.armcrypto.Block` (`struct { repr: @Vector(2, u64) }`), `BlockVec(1)`,
/// and `BlockVec(2)`, matching `Select.zig`'s `CallAbiIterator.vectors`.
pub fn a64HfaRetInfo(self: *const LowerCtx, ty: Type, is_c_abi: bool) ?struct { sty: ScalarType, elem_bytes: i32, count: u8 } {
    if (self.a64FloatHfaPair(ty)) |hp| {
        return .{ .sty = hp.sty, .elem_bytes = hp.elem_bytes, .count = 2 };
    }
    if (is_c_abi) return null;
    const hfa = self.a64AutoHfa(ty) orelse return null;
    if (hfa.count != 1 and hfa.count != 2) return null;
    const sty: ScalarType = switch (hfa.base) {
        .half => .v128,
        .single => .f32,
        .double, .vector64 => .f64,
        .quad, .vector128 => .v128,
    };
    return .{ .sty = sty, .elem_bytes = @intCast(hfa.elem_bytes), .count = hfa.count };
}

/// Single eightbyte register class under System V AMD64 ABI §3.2.3.
///
/// Why: Separating `.sse4` (4-byte `f32`, `movss`) from `.sse8` (8-byte `f64` or two packed
/// `f32`s, `movsd`) guarantees that 4-byte (`{ f32 }`) and 12-byte (`{ f32, f32, f32 }`)
/// aggregates never perform an out-of-bounds 8-byte load or store past the object end.
pub const SysVEightbyteClass = enum(u8) {
    integer,
    sse4,
    sse8,
};

/// Register classification for a `1..16`-byte System V AMD64 C-ABI aggregate.
///
/// Covers pure GP (`{ integer }`, `{ integer, integer }`), pure SSE (`{ sse4/8 }`,
/// `{ sse8, sse4/8 }`), and mixed GP+SSE (`{ integer, sse4/8 }`, `{ sse8, integer }`).
pub const SysVRegAgg = struct {
    lo: SysVEightbyteClass,
    hi: ?SysVEightbyteClass = null,

    pub inline fn isPureGp(self: SysVRegAgg) bool {
        return self.lo == .integer and (self.hi == null or self.hi.? == .integer);
    }

    pub inline fn gpCount(self: SysVRegAgg) usize {
        return @as(usize, @intFromBool(self.lo == .integer)) +
            @as(usize, @intFromBool(self.hi == .integer));
    }

    pub inline fn fpCount(self: SysVRegAgg) usize {
        return @as(usize, @intFromBool(self.lo != .integer)) +
            @as(usize, @intFromBool(self.hi != null and self.hi.? != .integer));
    }

    pub inline fn loScalarType(self: SysVRegAgg, abi_size: u64) ?ScalarType {
        return switch (self.lo) {
            .integer => intTyForBytes(@min(abi_size, 8)),
            .sse4 => .f32,
            .sse8 => .f64,
        };
    }

    pub inline fn hiScalarType(self: SysVRegAgg, abi_size: u64) ?ScalarType {
        const h = self.hi orelse return null;
        if (abi_size <= 8) return null;
        return switch (h) {
            .integer => intTyForBytes(abi_size - 8),
            .sse4 => .f32,
            .sse8 => .f64,
        };
    }
};

/// Recursively verifies that every runtime leaf of `ty` placed at `base_off` satisfies
/// AMD64 SysV ABI §3.2.3 register classification with natural alignment and no
/// eightbyte-boundary crossing (allowing GP scalars and `f32`/`f64`, while failing closed
/// on `f16`/`f80`/`f128`, vectors, unaligned fields, slices, error unions, non-payload
/// optionals, `.auto` aggregates, and >64-bit ints).
pub fn sysVRegFieldsOk(self: *const LowerCtx, ty: Type, base_off: u64, depth: u8) bool {
    if (depth > 16) return false;
    const zcu = self.zcu;
    if (!ty.hasRuntimeBits(zcu)) return true;
    const sz = ty.abiSize(zcu);
    const nat_al = ty.abiAlignment(zcu).toByteUnits() orelse return false;
    if (nat_al == 0 or (base_off % nat_al) != 0) return false;

    return switch (ty.zigTypeTag(zcu)) {
        .bool, .@"enum", .error_set => sz >= 1 and sz <= 8 and (base_off / 8) == ((base_off + sz - 1) / 8),
        .pointer => ty.ptrSize(zcu) != .slice and sz >= 1 and sz <= 8 and (base_off / 8) == ((base_off + sz - 1) / 8),
        .int => ty.intInfo(zcu).bits <= 64 and sz >= 1 and sz <= 8 and (base_off / 8) == ((base_off + sz - 1) / 8),
        .float => blk_f: {
            const fbits = ty.floatBits(zcu.getTarget());
            break :blk_f (fbits == 32 or fbits == 64) and (sz == 4 or sz == 8) and (base_off / 8) == ((base_off + sz - 1) / 8);
        },
        .optional => if (ty.optionalReprIsPayload(zcu))
            self.sysVRegFieldsOk(ty.optionalChild(zcu), base_off, depth + 1)
        else
            false,
        .@"struct" => switch (ty.containerLayout(zcu)) {
            .@"packed" => sz >= 1 and sz <= 8 and (base_off / 8) == ((base_off + sz - 1) / 8),
            .@"extern" => blk_s: {
                const count = ty.structFieldCount(zcu);
                for (0..count) |fi| {
                    if (ty.structFieldIsComptime(fi, zcu)) continue;
                    const ft = ty.fieldType(fi, zcu);
                    if (!ft.hasRuntimeBits(zcu)) continue;
                    const foff = base_off + ty.structFieldOffset(fi, zcu);
                    if (!self.sysVRegFieldsOk(ft, foff, depth + 1)) break :blk_s false;
                }
                break :blk_s true;
            },
            .auto => false,
        },
        .@"union" => switch (ty.containerLayout(zcu)) {
            .@"packed" => sz >= 1 and sz <= 8 and (base_off / 8) == ((base_off + sz - 1) / 8),
            .@"extern" => blk_u: {
                const loaded = zcu.typeToUnion(ty) orelse break :blk_u false;
                for (loaded.field_types.get(self.ip)) |ft| {
                    if (!self.sysVRegFieldsOk(.fromInterned(ft), base_off, depth + 1)) break :blk_u false;
                }
                break :blk_u true;
            },
            .auto => false,
        },
        .array => blk_a: {
            if (ty.sentinel(zcu) != null) break :blk_a false;
            const elem_ty = ty.childType(zcu);
            const elem_sz = elem_ty.abiSize(zcu);
            const len = ty.arrayLen(zcu);
            if (len > 16) break :blk_a false;
            for (0..@intCast(len)) |i| {
                if (!self.sysVRegFieldsOk(elem_ty, base_off + @as(u64, i) * elem_sz, depth + 1)) break :blk_a false;
            }
            break :blk_a true;
        },
        else => false,
    };
}

/// Classifies a `1..16`-byte x86_64 SysV C-ABI aggregate into 1 or 2 GP/SSE eightbytes
/// (cross-checked against `codegen/x86_64/abi.zig:classifySystemV`).
/// Returns `null` (fail closed) for any X87/SSEUP/MEMORY/unaligned/complex/vector type.
pub fn classifySysVRegAgg(self: *const LowerCtx, ty: Type, ctx: x86_64_abi.Context) ?SysVRegAgg {
    const zcu = self.zcu;
    const tgt = zcu.getTarget();
    if (tgt.cpu.arch != .x86_64) return null;
    if (!self.isSupportedMemType(ty)) return null;
    if (self.mapScalarType(ty) != null or self.isSliceRep(ty)) return null;
    switch (ty.zigTypeTag(zcu)) {
        .@"struct", .@"union" => if (ty.containerLayout(zcu) != .@"extern") return null,
        .array => {},
        else => return null,
    }
    const abi_size = ty.abiSize(zcu);
    if (abi_size == 0 or abi_size > 16) return null;
    if (!self.sysVRegFieldsOk(ty, 0, 0)) return null;

    const soft_float = tgt.cpu.has(.x86, .soft_float);
    const classes = x86_64_abi.classifySystemV(ty, zcu, tgt, ctx);
    const lo_bytes = @min(abi_size, 8);
    const lo: SysVEightbyteClass = switch (classes[0]) {
        .integer => .integer,
        .float => if (lo_bytes >= 4 and !soft_float) .sse4 else return null,
        .float_combine, .sse => if (lo_bytes == 8 and !soft_float) .sse8 else return null,
        else => return null,
    };
    if (abi_size <= 8) {
        if (classes[1] != .none) return null;
        return .{ .lo = lo, .hi = null };
    }
    if (classes[2] != .none) return null;
    const hi_bytes = abi_size - 8;
    const hi: SysVEightbyteClass = switch (classes[1]) {
        .integer => .integer,
        .float => if (hi_bytes >= 4 and !soft_float) .sse4 else return null,
        .float_combine, .sse => if (hi_bytes == 8 and !soft_float) .sse8 else return null,
        else => return null,
    };
    return .{ .lo = lo, .hi = hi };
}

/// Packs a `<= 16B` SysV C-ABI register aggregate from memory at `ptr_id` into 1 or 2
/// GP/SSE SSA registers, strictly respecting exact in-bounds byte widths (`sse4` = 4B
/// `.f32`, `sse8` = 8B `.f64`, `integer` = exact `lo_bytes`/`hi_bytes`).
pub fn packSysVRegAgg(self: *LowerCtx, ptr_id: InstId, ty: Type, cls: SysVRegAgg) LowerError!struct { v0: InstId, v1: ?InstId } {
    const zcu = self.zcu;
    const abi_size = ty.abiSize(zcu);
    const align_b = ty.abiAlignment(zcu).toByteUnits() orelse 1;
    const lo_bytes = @min(abi_size, 8);
    const v0: InstId = switch (cls.lo) {
        .integer => try self.packMemRangeToGpReg(ptr_id, 0, lo_bytes, align_b),
        .sse4 => try self.func.appendInst(self.gpa, self.cur_bb, .load, .f32, .{
            .load = .{ .ptr = ptr_id, .off = 0, .flags = memFlagsForAlign(align_b, false) },
        }),
        .sse8 => try self.func.appendInst(self.gpa, self.cur_bb, .load, .f64, .{
            .load = .{ .ptr = ptr_id, .off = 0, .flags = memFlagsForAlign(align_b, false) },
        }),
    };
    const hi_cls = cls.hi orelse return .{ .v0 = v0, .v1 = null };
    const hi_bytes = abi_size - 8;
    const hi_flags = subFlags(memFlagsForAlign(align_b, false), 8);
    const v1: InstId = switch (hi_cls) {
        .integer => try self.packMemRangeToGpReg(ptr_id, 8, hi_bytes, align_b),
        .sse4 => try self.func.appendInst(self.gpa, self.cur_bb, .load, .f32, .{
            .load = .{ .ptr = ptr_id, .off = 8, .flags = hi_flags },
        }),
        .sse8 => try self.func.appendInst(self.gpa, self.cur_bb, .load, .f64, .{
            .load = .{ .ptr = ptr_id, .off = 8, .flags = hi_flags },
        }),
    };
    return .{ .v0 = v0, .v1 = v1 };
}

/// Unpacks 1 or 2 GP/SSE SSA registers of a `<= 16B` SysV C-ABI register aggregate into
/// a fresh stack slot sized to cover all stored lanes without out-of-bounds writes.
pub fn unpackSysVRegAggToMem(self: *LowerCtx, v0: InstId, v1_opt: ?InstId, ty: Type, cls: SysVRegAgg) LowerError!LoweredVal {
    const zcu = self.zcu;
    const abi_size = ty.abiSize(zcu);
    const lo_sty = cls.loScalarType(abi_size) orelse return self.fail("unpack_sysv_agg");
    const lo_bytes = lo_sty.byteSize(self.target);
    const written_end: u64 = if (v1_opt != null) blk_hi: {
        const hi_sty = cls.hiScalarType(abi_size) orelse return self.fail("unpack_sysv_agg");
        break :blk_hi 8 + hi_sty.byteSize(self.target);
    } else lo_bytes;
    const slot_size = @max(abi_size, written_end);
    const nat_align = ty.abiAlignment(zcu).toByteUnits() orelse 1;
    const slot_align = @min(@max(nat_align, if (slot_size >= 8) @as(u64, 8) else @as(u64, 4)), 16);
    const slot_ptr = try self.allocTempSlot(slot_size, slot_align);
    const flags = memFlagsForAlign(slot_align, false);
    _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
        .store = .{ .ptr = slot_ptr, .val = v0, .off = 0, .flags = flags },
    });
    if (v1_opt) |v1| {
        _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
            .store = .{ .ptr = slot_ptr, .val = v1, .off = 8, .flags = subFlags(flags, 8) },
        });
    }
    return .{ .mem = .{ .ptr = slot_ptr, .ty = ty } };
}

/// Returns true iff `ty` is an x86_64 SysV C-ABI aggregate classified as `MEMORY`
/// (`> 16B` or unaligned extern struct/union/array), passed on the stack in 8-byte-rounded
/// slots aligned to `max(8, abiAlignment)` (for `.arg`) or returned via hidden `sret`
/// pointer in `%rdi` and echoed in `%rax` (for `.ret`).
pub fn isSysVMemoryAgg(self: *const LowerCtx, ty: Type, ctx: x86_64_abi.Context) bool {
    const zcu = self.zcu;
    if (zcu.getTarget().cpu.arch != .x86_64) return false;
    if (!self.isSupportedMemType(ty)) return false;
    if (self.mapScalarType(ty) != null or self.isSliceRep(ty)) return false;
    switch (ty.zigTypeTag(zcu)) {
        .@"struct", .@"union" => if (ty.containerLayout(zcu) != .@"extern") return false,
        .array => {},
        else => return false,
    }
    if (ty.abiSize(zcu) == 0) return false;
    const classes = x86_64_abi.classifySystemV(ty, zcu, zcu.getTarget(), ctx);
    return classes[0] == .memory;
}

/// Returns true iff `ty` is returned indirectly via hidden `sret` pointer in `%rcx`
/// (and echoed in `%rax`) under Microsoft x64 (Win64) ABI.
pub fn isWin64MemoryRet(self: *const LowerCtx, ty: Type) bool {
    const zcu = self.zcu;
    if (zcu.getTarget().cpu.arch != .x86_64) return false;
    if (!self.isSupportedMemType(ty)) return false;
    if (self.mapScalarType(ty) != null or self.isSliceRep(ty)) return false;
    if (ty.abiSize(zcu) == 0) return false;
    return x86_64_abi.classifyWindows(ty, zcu, zcu.getTarget(), .ret) == .memory;
}

/// Emits a direct C-ABI libm `extern_sym` unary float call (`f32`/`f64`) on x86_64
/// (e.g. `sin`/`cos`/`tan`/`exp`/`log`/`round`), reserving Win64's mandatory 32B shadow space
/// on both Windows and UEFI (`cCallingConvention() == .x86_64_win`).
pub fn emitX86LibmUnaryCall(self: *LowerCtx, sym_name: [:0]const u8, sty: ScalarType, arg: InstId) LowerError!InstId {
    const is_win64 = if (self.zcu.getTarget().cCallingConvention()) |cc| cc == .x86_64_win else false;
    const cc_u8: u8 = @intCast(@backingInt(if (is_win64) std.builtin.CallingConvention.Tag.x86_64_win else std.builtin.CallingConvention.Tag.x86_64_sysv));
    if (is_win64) {
        self.func.call_stack_bytes = @max(self.func.call_stack_bytes, 32);
    }
    const sym_id = try self.func.addExternSym(self.gpa, sym_name);
    return self.func.addCall(self.gpa, self.cur_bb, sty, .extern_sym, sym_id, cc_u8, &.{arg});
}

/// Calling convention ABI class for return-value lowering (`classifyRetAbi`).
///
/// Replaces the `(is_c_abi, is_sysv_c_abi)` boolean pair so impossible states
/// (e.g. `is_c_abi = false, is_sysv_c_abi = true`) are unrepresentable at compile time.
pub const AbiKind = enum {
    auto,
    sysv_c,
    win64_c,
    aapcs64_c,
};

pub fn classifyRetAbi(self: *const LowerCtx, ret_ty: Type, abi_kind: AbiKind) ?RetAbi {
    const zcu = self.zcu;
    if (!ret_ty.hasRuntimeBits(zcu)) return .none;
    if (ret_ty.isVector(zcu)) {
        if (self.isAarch64() and (self.mapVectorType(ret_ty) != null or self.mapFloatVectorType(ret_ty) != null) and ret_ty.abiSize(zcu) == 16) return .scalar;
        return null;
    }
    if (ret_ty.zigTypeTag(zcu) == .float) {
        if (self.isA64F16(ret_ty) or self.isA64F128(ret_ty)) return .scalar;
        if (self.isA64F80(ret_ty)) return .gp_pair;
        return if (self.mapScalarType(ret_ty) != null) .scalar else null;
    }
    if (self.isSliceRep(ret_ty)) return .slice;
    if (self.mapScalarType(ret_ty) != null) return .scalar;
    const abi_size = ret_ty.abiSize(zcu);
    if (self.is128Int(ret_ty)) return if (self.isAarch64()) .gp_pair else .sret;
    if (!self.isSupportedMemType(ret_ty)) return null;
    if (self.isAarch64()) {
        // AArch64 HFAs/HVAs return in `v0..v3`; handle 1-element (`.fp_single` in `v0`)
        // and 2-element (`.fp_pair` in `v0, v1`) HFAs/HVAs directly, and defer 3/4-element
        // HFAs/HVAs to `Select.zig`.
        const is_aapcs64_c = abi_kind == .aapcs64_c;
        if (self.isAarch64Hfa(ret_ty, is_aapcs64_c)) {
            if (self.a64HfaRetInfo(ret_ty, is_aapcs64_c)) |hi| {
                return if (hi.count == 1) .fp_single else .fp_pair;
            }
            return null;
        }
        if (abi_size <= self.target.ptrBytes()) return .gp_agg;
        if (abi_size <= self.target.ptrBytes() * 2) return .gp_pair;
        // Non-HFA >16B aggregate returns indirectly via `x8` (`sret`).
        return .sret;
    }
    if (abi_kind == .sysv_c) {
        if (self.classifySysVRegAgg(ret_ty, .ret)) |sysv_cls| {
            if (sysv_cls.isPureGp()) {
                return if (sysv_cls.hi != null) .gp_pair else .gp_agg;
            }
            return .sysv_sse_agg;
        }
    }
    if (abi_size <= self.target.ptrBytes()) return .gp_agg;
    return .sret;
}


/// Records Core Zest immutability (`param_const_ro_mask`) or exclusive-mutable noalias
/// (`param_mut_noalias_mask`) metadata for an entry `.ptr` block parameter when the
/// enclosing function passed Core Zest verification (`self.func.zest_verified`).
///
/// Why: Core Zest enforces RW exclusivity (`zest.core.alias_conflict`), forbids `@constCast`,
/// and restricts interior mutability and mutable globals exclusively to `std.atomic.Value`
/// and `std.zest.Mutex`. Filtering out `many`/`c`/volatile/allowzero/opaque/interior-mutable
/// pointees ensures every set bit is 100% sound for alias, LICM, and SIMD overlap elision.
pub fn recordZestPtrParamMeta(self: *LowerCtx, param_inst: InstId, arg_ty: Type) void {
    if (!self.func.zest_verified) return;
    const inst = self.func.instConst(param_inst);
    assert(inst.op == .block_param and inst.ty == .ptr and inst.block.index() == 0);
    const pidx = inst.data.param_index;
    if (pidx >= 64) return;

    const zcu = self.zcu;
    // Unwrap ptr-like/slice-like optional (`?*T`, `?[]T`) to inspect the underlying pointer.
    const ptr_ty: Type = if (arg_ty.zigTypeTag(zcu) == .optional)
        arg_ty.optionalChild(zcu)
    else
        arg_ty;
    if (ptr_ty.zigTypeTag(zcu) != .pointer) return;

    const ptr_info = ptr_ty.ptrInfo(zcu);
    if (ptr_info.flags.size != .one and ptr_info.flags.size != .slice) return;
    if (ptr_info.flags.is_volatile or ptr_info.flags.is_allowzero) return;
    if (ptr_info.packed_offset.host_size != 0 or ptr_info.flags.vector_index != .none) return;
    if (ptr_info.flags.address_space != .generic) return;

    const child_ty = ptr_ty.childType(zcu);
    if (!child_ty.hasRuntimeBits(zcu)) return;
    if (!ZestCommon.isDeeplyInteriorImmutable(zcu, child_ty, 0)) return;

    const bit: u64 = @as(u64, 1) << @intCast(pidx);
    if (ptr_info.flags.is_const) {
        self.func.param_const_ro_mask |= bit;
    } else {
        self.func.param_mut_noalias_mask |= bit;
    }

    // Non-optional single-item `*T` / `*const T` pointers are guaranteed valid and
    // mapped for `@sizeOf(T)` bytes on function entry (never null, never 0-length slices).
    if (arg_ty.zigTypeTag(zcu) == .pointer and ptr_info.flags.size == .one and pidx < self.func.param_deref.len) {
        const abi_sz = child_ty.abiSize(zcu);
        const align_bytes = ptr_ty.ptrAlignment(zcu).toByteUnits() orelse 1;
        if (abi_sz > 0 and align_bytes > 0 and std.math.isPowerOfTwo(align_bytes)) {
            const shift: u5 = @intCast(@min(@ctz(align_bytes), 15));
            const capped_sz: u28 = @intCast(@min(abi_sz, std.math.maxInt(u28)));
            self.func.param_deref[pidx] = .{
                .bytes = capped_sz,
                .align_log2 = @intCast(shift),
            };
        }
    }
}

/// Enforces AAPCS64 rule C.8 on 16B-aligned GP-pair parameters (`f80`, 16B-aligned `pairIntBits`,
/// and 16B-aligned `9..16B` aggregates): when `arg_gp_left` is odd (`7, 5, 3, 1`), inserts an
/// unused `.i64` padding parameter on the entry block so `isel.zig`'s sequential `x0..x7` mapping
/// advances past the skipped register (and drives `ngrn == 7` to `0` so the pair spills to stack).
pub fn alignA64GpPair(self: *LowerCtx) LowerError!void {
    if ((self.arg_gp_left & 1) == 1) {
        _ = try self.func.addBlockParam(self.gpa, BlockId.fromIndex(0), .i64);
        self.arg_gp_left -= 1;
    }
}

/// Enforces AAPCS64 rule C.8 on 16B-aligned GP-pair call arguments (`f80`, 16B-aligned
/// `pairIntBits`, and 16B-aligned `9..16B` aggregates): when `gp_left` is odd (`7, 5, 3`),
/// emits a dummy zero `.i64` argument into `reg_args` so `aarch64/isel.zig`'s sequential
/// `x0..x7` assignment skips the odd register (`x1`, `x3`, `x5`). When `gp_left == 1`
/// (`ngrn == 7`), rounds `gp_left` down to `0` so the entire pair spills to the stack
/// (matching `Select.zig`'s `CallAbiIterator.integers` without emitting an unused `x7` move).
pub fn alignA64CallGpPair(
    self: *LowerCtx,
    gp_left: *usize,
    reg_args: *std.ArrayListUnmanaged(InstId),
) LowerError!void {
    if ((gp_left.* & 1) == 1) {
        if (gp_left.* > 1) {
            const pad = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 0);
            try reg_args.append(self.gpa, pad);
        }
        gp_left.* -= 1;
    }
}

pub fn lowerArg(self: *LowerCtx, arg_ty: Type) LowerError!LoweredVal {
    const zcu = self.zcu;
    if (!arg_ty.hasRuntimeBits(zcu)) return .void;
    if (self.is_spirv_kernel) return self.fail("spirv_kernel_arg");
    if (arg_ty.isVector(zcu)) {
        if (self.isAarch64() and (self.mapVectorType(arg_ty) != null or self.mapFloatVectorType(arg_ty) != null) and arg_ty.abiSize(zcu) == 16 and self.arg_fp_left >= 1) {
            self.arg_fp_left -= 1;
            return .{ .scalar = try self.func.addBlockParam(self.gpa, BlockId.fromIndex(0), .v128) };
        }
        if (self.isAarch64() and self.func.abi_cc == .auto and self.arg_gp_left >= 1 and
            (self.wideIntVecInfo(arg_ty) != null or self.packedIntVecInfo(arg_ty) != null))
        {
            const gp_sty: ?ScalarType = switch (arg_ty.abiSize(zcu)) {
                1 => .i8,
                2 => .i16,
                4 => .i32,
                8 => .i64,
                else => null,
            };
            if (gp_sty) |sty| {
                self.arg_gp_left -= 1;
                const p = try self.func.addBlockParam(self.gpa, BlockId.fromIndex(0), sty);
                const slot_ptr = try self.allocSlotForType(arg_ty);
                const al = arg_ty.abiAlignment(zcu).toByteUnits() orelse 1;
                _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
                    .store = .{ .ptr = slot_ptr, .val = p, .off = 0, .flags = memFlagsForAlign(al, false) },
                });
                return .{ .mem = .{ .ptr = slot_ptr, .ty = arg_ty } };
            }
        }
        return self.fail("arg_vec");
    }

    // Under System V AMD64 C ABI, support scalar GP/FP parameters (registers + 8B stack slots)
    // and <= 16B pure-INTEGER aggregates (1 GP reg / 2 GP regs / 8B or 16B stack slot,
    // strictly never splitting a 2-eightbyte struct across `%r9` + stack).
    if (self.func.abi_cc == .sysv) {
        if (arg_ty.zigTypeTag(zcu) == .float) {
            const sty = self.mapScalarType(arg_ty) orelse return self.fail("sysv_arg");
            if (self.arg_fp_left >= 1) {
                self.arg_fp_left -= 1;
                return .{ .scalar = try self.func.addBlockParam(self.gpa, BlockId.fromIndex(0), sty) };
            }
            const off = self.arg_stack_off;
            self.arg_stack_off = std.math.add(u32, off, 8) catch return self.fail("sysv_arg_ovf");
            const ptr_id = try self.func.appendInst(self.gpa, self.cur_bb, .arg_addr, .ptr, .{ .param_index = off });
            const al = arg_ty.abiAlignment(zcu).toByteUnits() orelse 1;
            return self.emitLoadVal(ptr_id, 0, arg_ty, memFlagsForAlign(al, false));
        }
        if (self.mapScalarType(arg_ty)) |sty| {
            if (sty.isFloat() or sty.isVector()) return self.fail("sysv_arg");
            if (self.arg_gp_left >= 1) {
                self.arg_gp_left -= 1;
                const p = try self.func.addBlockParam(self.gpa, BlockId.fromIndex(0), sty);
                return .{ .scalar = p };
            }
            const off = self.arg_stack_off;
            self.arg_stack_off = std.math.add(u32, off, 8) catch return self.fail("sysv_arg_ovf");
            const ptr_id = try self.func.appendInst(self.gpa, self.cur_bb, .arg_addr, .ptr, .{ .param_index = off });
            const al = arg_ty.abiAlignment(zcu).toByteUnits() orelse 1;
            return self.emitLoadVal(ptr_id, 0, arg_ty, memFlagsForAlign(al, false));
        }
        if (self.classifySysVRegAgg(arg_ty, .arg)) |sysv_cls| {
            const abi_size = arg_ty.abiSize(zcu);
            const nat_align = arg_ty.abiAlignment(zcu).toByteUnits() orelse 1;
            const param_align: u64 = @max(@as(u64, 8), nat_align);
            if (!std.math.isPowerOfTwo(param_align) or param_align > 64) return self.fail("sysv_arg_align");
            const need_gp = sysv_cls.gpCount();
            const need_fp = sysv_cls.fpCount();
            if (self.arg_gp_left >= need_gp and self.arg_fp_left >= need_fp) {
                self.arg_gp_left -= need_gp;
                self.arg_fp_left -= need_fp;
                if (sysv_cls.isPureGp()) {
                    if (sysv_cls.hi == null) {
                        const reg_sty = intTyForBytes(abi_size) orelse return self.fail("sysv_arg");
                        const p = try self.func.addBlockParam(self.gpa, BlockId.fromIndex(0), reg_sty);
                        return self.unpackGpRegToMem(p, arg_ty);
                    }
                    const lo = try self.func.addBlockParam(self.gpa, BlockId.fromIndex(0), .i64);
                    const hi = try self.func.addBlockParam(self.gpa, BlockId.fromIndex(0), .i64);
                    return self.unpackGpPairToMem(lo, hi, arg_ty);
                }
                const lo_sty = sysv_cls.loScalarType(abi_size) orelse return self.fail("sysv_arg");
                const v0 = try self.func.addBlockParam(self.gpa, BlockId.fromIndex(0), lo_sty);
                const v1: ?InstId = if (sysv_cls.hi != null) blk_hi: {
                    const hi_sty = sysv_cls.hiScalarType(abi_size) orelse return self.fail("sysv_arg");
                    break :blk_hi try self.func.addBlockParam(self.gpa, BlockId.fromIndex(0), hi_sty);
                } else null;
                return self.unpackSysVRegAggToMem(v0, v1, arg_ty, sysv_cls);
            }
            // AMD64 SysV ABI §3.2.3: never split a multi-eightbyte aggregate across registers
            // and stack; place the whole aggregate on the stack (8B or 16B aligned to
            // `max(8, abiAlignment)`) and leave `arg_gp_left` / `arg_fp_left` unchanged.
            const slot_bytes: u64 = if (sysv_cls.hi != null) 16 else 8;
            const off_u64 = std.mem.alignForward(u64, self.arg_stack_off, param_align);
            const next_u64 = std.math.add(u64, off_u64, slot_bytes) catch return self.fail("sysv_arg_ovf");
            if (next_u64 > std.math.maxInt(u32)) return self.fail("sysv_arg_ovf");
            self.arg_stack_off = @intCast(next_u64);
            const ptr_id = try self.func.appendInst(self.gpa, self.cur_bb, .arg_addr, .ptr, .{ .param_index = @intCast(off_u64) });
            return .{ .mem = .{ .ptr = ptr_id, .ty = arg_ty } };
        }
        if (self.isSysVMemoryAgg(arg_ty, .arg)) {
            // AMD64 SysV ABI §3.2.3: MEMORY-class aggregates (>16B or unaligned) are passed
            // directly on the stack aligned to `max(8, abiAlignment)` with size rounded up to 8B.
            const nat_align = arg_ty.abiAlignment(zcu).toByteUnits() orelse 1;
            const param_align: u64 = @max(@as(u64, 8), nat_align);
            if (!std.math.isPowerOfTwo(param_align) or param_align > 64) return self.fail("sysv_arg_align");
            const slot_bytes = std.mem.alignForward(u64, arg_ty.abiSize(zcu), 8);
            const off_u64 = std.mem.alignForward(u64, self.arg_stack_off, param_align);
            const next_u64 = std.math.add(u64, off_u64, slot_bytes) catch return self.fail("sysv_arg_ovf");
            if (next_u64 > std.math.maxInt(u32)) return self.fail("sysv_arg_ovf");
            self.arg_stack_off = @intCast(next_u64);
            const ptr_id = try self.func.appendInst(self.gpa, self.cur_bb, .arg_addr, .ptr, .{ .param_index = @intCast(off_u64) });
            return .{ .mem = .{ .ptr = ptr_id, .ty = arg_ty } };
        }
        return self.fail("sysv_arg");
    }

    // Under Win64 C ABI (`callconv(.c)` / `.x86_64_win`), parameters use strict positional
    // register pairing: slots 0..3 go in `rcx/xmm0`, `rdx/xmm1`, `r8/xmm2`, `r9/xmm3`;
    // slots 4+ sit in 8-byte stack slots starting at `[rbp + 48]` (above the 32B home space).
    // Non-scalar/aggregate >8B args (passed by hidden reference) fall back cleanly.
    if (self.func.abi_cc == .win64) {
        const sty = self.mapScalarType(arg_ty) orelse return self.fail("win64_arg");
        if (sty.isVector()) return self.fail("win64_arg");
        if (self.win64_arg_slot < 4) {
            self.win64_arg_slot += 1;
            const p = try self.func.addBlockParam(self.gpa, BlockId.fromIndex(0), sty);
            return .{ .scalar = p };
        }
        // Stack-passed Win64 arg: each parameter occupies an 8-byte aligned 8-byte slot.
        const off = self.arg_stack_off;
        self.arg_stack_off = std.math.add(u32, off, 8) catch return self.fail("win64_arg_ovf");
        const ptr_id = try self.func.appendInst(self.gpa, self.cur_bb, .arg_addr, .ptr, .{ .param_index = off });
        const al = arg_ty.abiAlignment(zcu).toByteUnits() orelse 1;
        return self.emitLoadVal(ptr_id, 0, arg_ty, memFlagsForAlign(al, false));
    }

    // Under AAPCS64 C ABI (`callconv(.c)` on AArch64), support scalar GP/FP parameters
    // in `x0..x7` / `v0..v7`, plus 8-byte aligned stack slots on Linux AAPCS64.
    // Under `.aarch64_aapcs_darwin`, sub-32-bit integer register args require caller
    // extension and <8B stack args pack tightly, so both fall back cleanly to `Select.zig`.
    if (self.func.abi_cc == .aapcs64) {
        if (arg_ty.zigTypeTag(zcu) == .float) {
            if (self.isA64F80(arg_ty)) {
                // `Select.zig:12150` lowers `f80` as `u80` in an even-aligned GP pair.
                try self.alignA64GpPair();
                if (self.arg_gp_left >= 2) {
                    self.arg_gp_left -= 2;
                    const lo = try self.func.addBlockParam(self.gpa, BlockId.fromIndex(0), .i64);
                    const hi = try self.func.addBlockParam(self.gpa, BlockId.fromIndex(0), .i64);
                    return .{ .pair128 = .{ .lo = lo, .hi = hi } };
                }
                const off = try self.allocIncomingStackArg(arg_ty);
                const ptr_id = try self.func.appendInst(self.gpa, self.cur_bb, .arg_addr, .ptr, .{ .param_index = off });
                const al = arg_ty.abiAlignment(zcu).toByteUnits() orelse 1;
                return self.emitLoadVal(ptr_id, 0, arg_ty, memFlagsForAlign(al, false));
            }
            if (self.isA64F16(arg_ty)) {
                if (self.arg_fp_left >= 1) {
                    self.arg_fp_left -= 1;
                    return .{ .scalar = try self.emitUnpackA64F16Param() };
                }
                if (self.is_darwin_aapcs64 and arg_ty.abiSize(zcu) < 8) return self.fail("aapcs64_darwin_stack");
                const off = try self.allocIncomingStackArg(arg_ty);
                const ptr_id = try self.func.appendInst(self.gpa, self.cur_bb, .arg_addr, .ptr, .{ .param_index = off });
                const al = arg_ty.abiAlignment(zcu).toByteUnits() orelse 1;
                return self.emitLoadVal(ptr_id, 0, arg_ty, memFlagsForAlign(al, false));
            }
            if (self.isA64F128(arg_ty)) {
                if (self.arg_fp_left >= 1) {
                    self.arg_fp_left -= 1;
                    return self.emitUnpackA64F128Param();
                }
                const off = try self.allocIncomingStackArg(arg_ty);
                const ptr_id = try self.func.appendInst(self.gpa, self.cur_bb, .arg_addr, .ptr, .{ .param_index = off });
                const al = arg_ty.abiAlignment(zcu).toByteUnits() orelse 1;
                return self.emitLoadVal(ptr_id, 0, arg_ty, memFlagsForAlign(al, false));
            }
            const sty = self.mapScalarType(arg_ty) orelse return self.fail("aapcs64_arg");
            if (self.arg_fp_left >= 1) {
                self.arg_fp_left -= 1;
                return .{ .scalar = try self.func.addBlockParam(self.gpa, BlockId.fromIndex(0), sty) };
            }
            if (self.is_darwin_aapcs64 and arg_ty.abiSize(zcu) < 8) return self.fail("aapcs64_darwin_stack");
            const off = try self.allocIncomingStackArg(arg_ty);
            const ptr_id = try self.func.appendInst(self.gpa, self.cur_bb, .arg_addr, .ptr, .{ .param_index = off });
            const al = arg_ty.abiAlignment(zcu).toByteUnits() orelse 1;
            return self.emitLoadVal(ptr_id, 0, arg_ty, memFlagsForAlign(al, false));
        }
        if (self.is128Int(arg_ty)) {
            const nat_align = arg_ty.abiAlignment(zcu).toByteUnits() orelse 1;
            if (nat_align == 16) try self.alignA64GpPair();
            if (self.arg_gp_left >= 2) {
                self.arg_gp_left -= 2;
                const lo = try self.func.addBlockParam(self.gpa, BlockId.fromIndex(0), .i64);
                const raw_hi = try self.func.addBlockParam(self.gpa, BlockId.fromIndex(0), .i64);
                const hi = if (self.pairIntBits(arg_ty)) |pbits|
                    try self.canonPairHi(raw_hi, pbits, self.isSignedIntType(arg_ty))
                else
                    raw_hi;
                return .{ .pair128 = .{ .lo = lo, .hi = hi } };
            }
            if (self.arg_gp_left == 1) return self.fail("a64_arg_i128_split");
            const off = try self.allocIncomingStackArg(arg_ty);
            const ptr_id = try self.func.appendInst(self.gpa, self.cur_bb, .arg_addr, .ptr, .{ .param_index = off });
            const al = arg_ty.abiAlignment(zcu).toByteUnits() orelse 1;
            return self.emitLoadVal(ptr_id, 0, arg_ty, memFlagsForAlign(al, false));
        }
        const sty = self.mapScalarType(arg_ty) orelse {
            // AAPCS64 B.4 / C.7 / C.8 / C.9: non-HFA composite parameters.
            // HFAs/HVAs (and mixed-float unions/arrays) stay fail-closed here.
            if (self.isSupportedMemType(arg_ty)) {
                switch (arg_ty.zigTypeTag(zcu)) {
                    .@"struct", .@"union", .array => {},
                    else => return self.fail("aapcs64_arg"),
                }
                if (self.isAarch64Hfa(arg_ty, true)) return self.fail("aapcs64_arg_hfa");
                const abi_size = arg_ty.abiSize(zcu);
                if (abi_size == 0) return .void;
                if (abi_size > self.target.ptrBytes() * 2) {
                    // AAPCS64 B.4: >16B non-HFA composite passed by indirect pointer.
                    if (self.arg_gp_left >= 1) {
                        self.arg_gp_left -= 1;
                        const p = try self.func.addBlockParam(self.gpa, BlockId.fromIndex(0), .ptr);
                        return .{ .mem = .{ .ptr = p, .ty = arg_ty } };
                    }
                    const off = try self.allocIncomingStackArg(Type.usize);
                    const addr_id = try self.func.appendInst(self.gpa, self.cur_bb, .arg_addr, .ptr, .{ .param_index = off });
                    const p = try self.func.appendInst(self.gpa, self.cur_bb, .load, .ptr, .{
                        .load = .{ .ptr = addr_id, .off = 0, .flags = memFlagsForAlign(self.target.ptrBytes(), false) },
                    });
                    return .{ .mem = .{ .ptr = p, .ty = arg_ty } };
                }
                if (abi_size > self.target.ptrBytes()) {
                    // AAPCS64 C.8 / C.9: 9..16B non-HFA composite in GP pair (even-aligned
                    // if naturally 16B-aligned), or stack if no pair fits. Fail closed when
                    // only 1 GP register remains (Select.zig diverges from C.9 on split).
                    const nat_align = arg_ty.abiAlignment(zcu).toByteUnits() orelse 1;
                    if (nat_align == 16) try self.alignA64GpPair();
                    if (self.arg_gp_left >= 2) {
                        self.arg_gp_left -= 2;
                        const lo = try self.func.addBlockParam(self.gpa, BlockId.fromIndex(0), .i64);
                        const hi = try self.func.addBlockParam(self.gpa, BlockId.fromIndex(0), .i64);
                        return self.unpackGpPairToMem(lo, hi, arg_ty);
                    }
                    if (self.arg_gp_left == 1) return self.fail("aapcs64_arg_pair_split");
                    const off = try self.allocIncomingStackArg(arg_ty);
                    const ptr_id = try self.func.appendInst(self.gpa, self.cur_bb, .arg_addr, .ptr, .{ .param_index = off });
                    return .{ .mem = .{ .ptr = ptr_id, .ty = arg_ty } };
                }
                // <= 8B non-HFA composite: 1 GP reg if available, else stack (fail closed on Darwin <8B stack).
                if (self.arg_gp_left >= 1) {
                    self.arg_gp_left -= 1;
                    const reg_sty = intTyForBytes(abi_size) orelse return self.fail("arg_gp_agg_sz");
                    const p = try self.func.addBlockParam(self.gpa, BlockId.fromIndex(0), reg_sty);
                    return self.unpackGpRegToMem(p, arg_ty);
                }
                if (self.is_darwin_aapcs64 and abi_size < 8) return self.fail("aapcs64_darwin_stack");
                const off = try self.allocIncomingStackArg(arg_ty);
                const ptr_id = try self.func.appendInst(self.gpa, self.cur_bb, .arg_addr, .ptr, .{ .param_index = off });
                return .{ .mem = .{ .ptr = ptr_id, .ty = arg_ty } };
            }
            return self.fail("aapcs64_arg");
        };
        if (sty.isFloat() or sty.isVector()) return self.fail("aapcs64_arg");
        if (self.arg_gp_left >= 1) {
            self.arg_gp_left -= 1;
            if (self.is_darwin_aapcs64 and self.isSub32IntScalar(arg_ty)) {
                const p32 = try self.func.addBlockParam(self.gpa, BlockId.fromIndex(0), .i32);
                const p = if (sty != .i32)
                    try self.func.appendInst(self.gpa, self.cur_bb, .trunc, sty, .{ .un = .{ .a = p32 } })
                else
                    p32;
                return .{ .scalar = try self.canonOddIfNeeded(p, arg_ty, sty) };
            }
            const p = try self.func.addBlockParam(self.gpa, BlockId.fromIndex(0), sty);
            if (sty == .ptr) self.recordZestPtrParamMeta(p, arg_ty);
            return .{ .scalar = p };
        }
        if (self.is_darwin_aapcs64 and arg_ty.abiSize(zcu) < 8) return self.fail("aapcs64_darwin_stack");
        const off = try self.allocIncomingStackArg(arg_ty);
        const ptr_id = try self.func.appendInst(self.gpa, self.cur_bb, .arg_addr, .ptr, .{ .param_index = off });
        const al = arg_ty.abiAlignment(zcu).toByteUnits() orelse 1;
        return self.emitLoadVal(ptr_id, 0, arg_ty, memFlagsForAlign(al, false));
    }

    // Float parameter: SSE/FP reg if available, else stack.
    if (arg_ty.zigTypeTag(zcu) == .float) {
        if (self.isA64F80(arg_ty)) {
            // `Select.zig:12150` lowers `f80` as `u80` in an even-aligned GP pair.
            try self.alignA64GpPair();
            if (self.arg_gp_left >= 2) {
                self.arg_gp_left -= 2;
                const lo = try self.func.addBlockParam(self.gpa, BlockId.fromIndex(0), .i64);
                const hi = try self.func.addBlockParam(self.gpa, BlockId.fromIndex(0), .i64);
                return .{ .pair128 = .{ .lo = lo, .hi = hi } };
            }
            const off = try self.allocIncomingStackArg(arg_ty);
            const ptr_id = try self.func.appendInst(self.gpa, self.cur_bb, .arg_addr, .ptr, .{ .param_index = off });
            const al = arg_ty.abiAlignment(zcu).toByteUnits() orelse 1;
            return self.emitLoadVal(ptr_id, 0, arg_ty, memFlagsForAlign(al, false));
        }
        if (self.isA64F16(arg_ty)) {
            if (self.arg_fp_left >= 1) {
                self.arg_fp_left -= 1;
                return .{ .scalar = try self.emitUnpackA64F16Param() };
            }
            const off = try self.allocIncomingStackArg(arg_ty);
            const ptr_id = try self.func.appendInst(self.gpa, self.cur_bb, .arg_addr, .ptr, .{ .param_index = off });
            const al = arg_ty.abiAlignment(zcu).toByteUnits() orelse 1;
            return self.emitLoadVal(ptr_id, 0, arg_ty, memFlagsForAlign(al, false));
        }
        if (self.isA64F128(arg_ty)) {
            if (self.arg_fp_left >= 1) {
                self.arg_fp_left -= 1;
                return self.emitUnpackA64F128Param();
            }
            const off = try self.allocIncomingStackArg(arg_ty);
            const ptr_id = try self.func.appendInst(self.gpa, self.cur_bb, .arg_addr, .ptr, .{ .param_index = off });
            const al = arg_ty.abiAlignment(zcu).toByteUnits() orelse 1;
            return self.emitLoadVal(ptr_id, 0, arg_ty, memFlagsForAlign(al, false));
        }
        const sty = self.mapScalarType(arg_ty) orelse return self.fail("arg_float_ty");
        if (self.arg_fp_left >= 1) {
            self.arg_fp_left -= 1;
            return .{ .scalar = try self.func.addBlockParam(self.gpa, BlockId.fromIndex(0), sty) };
        }
        const off = try self.allocIncomingStackArg(arg_ty);
        const ptr_id = try self.func.appendInst(self.gpa, self.cur_bb, .arg_addr, .ptr, .{ .param_index = off });
        const al = arg_ty.abiAlignment(zcu).toByteUnits() orelse 1;
        return self.emitLoadVal(ptr_id, 0, arg_ty, memFlagsForAlign(al, false));
    }

    // Slice (or `?[]T`) parameter: 2 GP regs if >= 2 left, else stack (16B).
    if (self.isSliceRep(arg_ty)) {
        if (self.arg_gp_left >= 2) {
            self.arg_gp_left -= 2;
            const p = try self.func.addBlockParam(self.gpa, BlockId.fromIndex(0), .ptr);
            const l = try self.func.addBlockParam(self.gpa, BlockId.fromIndex(0), self.ptrIntTy());
            self.recordZestPtrParamMeta(p, arg_ty);
            // Record paired `(ptr_pidx -> len_pidx)` for non-optional 1-byte slices (`[]u8` / `[]const u8`)
            // so speculative byte-scanning SIMD loops can prove `[ptr, ptr + len)` is dereferenceable.
            if (arg_ty.zigTypeTag(zcu) == .pointer) {
                const pinfo = arg_ty.ptrInfo(zcu);
                const child_ty = arg_ty.childType(zcu);
                if (pinfo.flags.size == .slice and !pinfo.flags.is_volatile and !pinfo.flags.is_allowzero and
                    pinfo.flags.address_space == .generic and pinfo.packed_offset.host_size == 0 and
                    pinfo.flags.vector_index == .none and child_ty.hasRuntimeBits(zcu) and child_ty.abiSize(zcu) == 1)
                {
                    const ptr_pidx = self.func.instConst(p).data.param_index;
                    const len_pidx = self.func.instConst(l).data.param_index;
                    if (ptr_pidx < self.func.param_slice_len.len and len_pidx < 0xff) {
                        self.func.param_slice_len[ptr_pidx] = @intCast(len_pidx);
                    }
                }
            }
            return .{ .slice = .{ .ptr = p, .len = l } };
        }
        // On AArch64 `.auto`, `Select.zig:12463` (`CallAbiIterator.integers`) splits a slice
        // across `x7` (`ptr`) + `[sp + alignForward(nsaa, 8)]` (`len`) when `arg_gp_left == 1`.
        // Keep C / `aarch64_aapcs*` fail-closed.
        if (self.isAarch64() and self.arg_gp_left == 1) {
            if (self.func.abi_cc != .auto) return self.fail("a64_slice_split");
            self.arg_gp_left = 0;
            const p = try self.func.addBlockParam(self.gpa, BlockId.fromIndex(0), .ptr);
            self.recordZestPtrParamMeta(p, arg_ty);
            const len_ty = self.target.ptrIntType();
            const off = try self.allocIncomingStackArg(Type.usize);
            const addr_id = try self.func.appendInst(self.gpa, self.cur_bb, .arg_addr, .ptr, .{ .param_index = off });
            const l = try self.func.appendInst(self.gpa, self.cur_bb, .load, len_ty, .{
                .load = .{ .ptr = addr_id, .off = 0, .flags = memFlagsForAlign(self.target.ptrBytes(), false) },
            });
            return .{ .slice = .{ .ptr = p, .len = l } };
        }
        const off = try self.allocIncomingStackArg(arg_ty);
        const ptr_id = try self.func.appendInst(self.gpa, self.cur_bb, .arg_addr, .ptr, .{ .param_index = off });
        return self.emitLoadVal(ptr_id, 0, arg_ty, memFlagsForAlign(self.target.ptrBytes(), false));
    }

    // Scalar GP parameter (<= 8 bytes).
    if (self.mapScalarType(arg_ty)) |sty| {
        if (self.arg_gp_left >= 1) {
            self.arg_gp_left -= 1;
            const p = try self.func.addBlockParam(self.gpa, BlockId.fromIndex(0), sty);
            if (sty == .ptr) self.recordZestPtrParamMeta(p, arg_ty);
            return .{ .scalar = p };
        }
        const off = try self.allocIncomingStackArg(arg_ty);
        const ptr_id = try self.func.appendInst(self.gpa, self.cur_bb, .arg_addr, .ptr, .{ .param_index = off });
        const al = arg_ty.abiAlignment(zcu).toByteUnits() orelse 1;
        return self.emitLoadVal(ptr_id, 0, arg_ty, memFlagsForAlign(al, false));
    }

    // 128-bit integer parameter:
    // - On x86_64 `.auto`: always on stack (abiSize == 16 > 8).
    // - On AArch64 `.auto`: `CallAbiIterator.integers` aligns `ngrn` to even when natural
    //   alignment is 16B and passes `(lo, hi)` in an even GP register pair (or stack if none left).
    if (self.is128Int(arg_ty)) {
        if (self.isAarch64()) {
            const nat_align = arg_ty.abiAlignment(zcu).toByteUnits() orelse 1;
            // Align odd `ngrn` with a dummy entry block param so `isel.zig` sequential GP mapping matches C.8.
            if (nat_align == 16) try self.alignA64GpPair();
            if (self.arg_gp_left >= 2) {
                self.arg_gp_left -= 2;
                const lo = try self.func.addBlockParam(self.gpa, BlockId.fromIndex(0), .i64);
                const raw_hi = try self.func.addBlockParam(self.gpa, BlockId.fromIndex(0), .i64);
                const hi = if (self.pairIntBits(arg_ty)) |pbits|
                    try self.canonPairHi(raw_hi, pbits, self.isSignedIntType(arg_ty))
                else
                    raw_hi;
                return .{ .pair128 = .{ .lo = lo, .hi = hi } };
            }
            if (self.arg_gp_left == 1) return self.fail("a64_arg_i128_split");
        }
        const off = try self.allocIncomingStackArg(arg_ty);
        const ptr_id = try self.func.appendInst(self.gpa, self.cur_bb, .arg_addr, .ptr, .{ .param_index = off });
        const al = arg_ty.abiAlignment(zcu).toByteUnits() orelse 1;
        return self.emitLoadVal(ptr_id, 0, arg_ty, memFlagsForAlign(al, false));
    }

    // Non-scalar `.mem` aggregate: <= 8B in GP reg if available, else stack!
    if (self.isSupportedMemType(arg_ty)) {
        const abi_size = arg_ty.abiSize(zcu);
        if (self.isAarch64()) {
            if (self.isAarch64Hfa(arg_ty, false)) {
                if (self.isAarch64F128PairHfa(arg_ty) and self.arg_fp_left >= 2) {
                    self.arg_fp_left -= 2;
                    const entry_bb = BlockId.fromIndex(0);
                    const v0 = try self.func.addBlockParam(self.gpa, entry_bb, .v128);
                    const v1 = try self.func.addBlockParam(self.gpa, entry_bb, .v128);
                    const slot = try self.allocSlotForType(arg_ty);
                    const flags = memFlagsForAlign(16, false);
                    _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
                        .store = .{ .ptr = slot, .val = v0, .off = 0, .flags = flags },
                    });
                    _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
                        .store = .{ .ptr = slot, .val = v1, .off = 16, .flags = flags },
                    });
                    return .{ .mem = .{ .ptr = slot, .ty = arg_ty } };
                }
                if (self.func.abi_cc == .auto) {
                    if (self.a64AutoHfa(arg_ty)) |hfa| {
                        if (self.arg_fp_left >= hfa.count) {
                            self.arg_fp_left -= hfa.count;
                            const entry_bb = BlockId.fromIndex(0);
                            const slot = try self.allocSlotForType(arg_ty);
                            const flags = memFlagsForAlign(@min(arg_ty.abiAlignment(zcu).toByteUnits() orelse 1, hfa.elem_bytes), false);
                            for (0..hfa.count) |i| {
                                const v = switch (hfa.base) {
                                    .half => try self.emitUnpackA64F16Param(),
                                    .single => try self.func.addBlockParam(self.gpa, entry_bb, .f32),
                                    .double, .vector64 => try self.func.addBlockParam(self.gpa, entry_bb, .f64),
                                    .quad, .vector128 => try self.func.addBlockParam(self.gpa, entry_bb, .v128),
                                };
                                const off: i32 = @intCast(i * hfa.elem_bytes);
                                _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
                                    .store = .{ .ptr = slot, .val = v, .off = off, .flags = flags },
                                });
                            }
                            return .{ .mem = .{ .ptr = slot, .ty = arg_ty } };
                        }
                    }
                }
                return self.fail("a64_arg_hfa");
            }
            if (abi_size > self.target.ptrBytes() * 2) {
                // `CallAbiIterator.indirect`: >16B non-HFA aggregate passed by pointer.
                if (self.arg_gp_left >= 1) {
                    self.arg_gp_left -= 1;
                    const p = try self.func.addBlockParam(self.gpa, BlockId.fromIndex(0), .ptr);
                    return .{ .mem = .{ .ptr = p, .ty = arg_ty } };
                }
                const off = try self.allocIncomingStackArg(Type.usize);
                const addr_id = try self.func.appendInst(self.gpa, self.cur_bb, .arg_addr, .ptr, .{ .param_index = off });
                const p = try self.func.appendInst(self.gpa, self.cur_bb, .load, .ptr, .{
                    .load = .{ .ptr = addr_id, .off = 0, .flags = memFlagsForAlign(self.target.ptrBytes(), false) },
                });
                return .{ .mem = .{ .ptr = p, .ty = arg_ty } };
            }
            if (abi_size > self.target.ptrBytes()) {
                const nat_align = arg_ty.abiAlignment(zcu).toByteUnits() orelse 1;
                if (nat_align == 16) try self.alignA64GpPair();
                if (self.arg_gp_left >= 2) {
                    self.arg_gp_left -= 2;
                    const lo = try self.func.addBlockParam(self.gpa, BlockId.fromIndex(0), .i64);
                    const hi = try self.func.addBlockParam(self.gpa, BlockId.fromIndex(0), .i64);
                    return self.unpackGpPairToMem(lo, hi, arg_ty);
                }
                if (self.arg_gp_left == 1) {
                    // Upstream `Select.zig:12463` (`CallAbiIterator.integers`) splits `<=8B`-aligned
                    // `9..16B` non-HFA `.auto` aggregates across `x7` (part 0, 8B) and `[sp + alignForward(nsaa, 8)]`
                    // (part 1, `hi_size = abi_size - 8`), advancing `nsaa` by `hi_size` (diverging from AAPCS64 C.9).
                    // Match that convention on `.auto` so ZestSSA stays ABI-compatible with internal Zig calls,
                    // while keeping C / `aarch64_aapcs*` fail-closed.
                    if (self.func.abi_cc != .auto) return self.fail("a64_arg_pair_split");
                    self.arg_gp_left = 0;
                    const lo = try self.func.addBlockParam(self.gpa, BlockId.fromIndex(0), .i64);
                    const hi_size = abi_size - 8;
                    const aligned = std.mem.alignForward(u64, self.arg_stack_off, 8);
                    const end = std.math.add(u64, aligned, hi_size) catch return self.fail("arg_stack_ovf");
                    if (end > std.math.maxInt(i32) - 64) return self.fail("arg_stack_huge");
                    self.arg_stack_off = @intCast(end);
                    const hi_ptr = try self.func.appendInst(self.gpa, self.cur_bb, .arg_addr, .ptr, .{ .param_index = @intCast(aligned) });
                    const slot_align = @min(@max(nat_align, 8), 16);
                    const slot_ptr = try self.allocTempSlot(abi_size, slot_align);
                    const slot_flags = memFlagsForAlign(slot_align, false);
                    _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
                        .store = .{ .ptr = slot_ptr, .val = lo, .off = 0, .flags = slot_flags },
                    });
                    const hi_dst = try self.emitPtrAddConst(slot_ptr, 8);
                    try self.emitCopyBytes(hi_dst, hi_ptr, hi_size, subFlags(slot_flags, 8), memFlagsForAlign(8, false));
                    return .{ .mem = .{ .ptr = slot_ptr, .ty = arg_ty } };
                }
                const off = try self.allocIncomingStackArg(arg_ty);
                const ptr_id = try self.func.appendInst(self.gpa, self.cur_bb, .arg_addr, .ptr, .{ .param_index = off });
                return .{ .mem = .{ .ptr = ptr_id, .ty = arg_ty } };
            }
        }
        if (abi_size <= self.target.ptrBytes() and self.arg_gp_left >= 1) {
            self.arg_gp_left -= 1;
            const reg_sty = intTyForBytes(abi_size) orelse return self.fail("arg_gp_agg_sz");
            const p = try self.func.addBlockParam(self.gpa, BlockId.fromIndex(0), reg_sty);
            return self.unpackGpRegToMem(p, arg_ty);
        }
        const off = try self.allocIncomingStackArg(arg_ty);
        const ptr_id = try self.func.appendInst(self.gpa, self.cur_bb, .arg_addr, .ptr, .{ .param_index = off });
        return .{ .mem = .{ .ptr = ptr_id, .ty = arg_ty } };
    }

    return self.fail("arg_ty");
}

pub fn allocIncomingStackArg(self: *LowerCtx, param_ty: Type) LowerError!u32 {
    const zcu = self.zcu;
    const natural_align: u64 = param_ty.abiAlignment(zcu).toByteUnits() orelse 1;
    // On AArch64 (`Select.zig:CallAbiIterator`), every stack-passed parameter aligns
    // to at least 8 bytes (matching AAPCS64 stack slot stride).
    const param_align: u64 = if (self.isAarch64()) @max(natural_align, 8) else natural_align;
    if (param_align == 0 or !std.math.isPowerOfTwo(param_align)) return self.fail("arg_stack_align");
    const aligned = std.mem.alignForward(u64, self.arg_stack_off, param_align);
    const end = std.math.add(u64, aligned, param_ty.abiSize(zcu)) catch return self.fail("arg_stack_ovf");
    if (end > std.math.maxInt(i32) - 64) return self.fail("arg_stack_huge");
    self.arg_stack_off = @intCast(end);
    return @intCast(aligned);
}

pub fn lowerRet(self: *LowerCtx, op: Air.Inst.Ref, is_safe: bool) LowerError!void {
    const zcu = self.zcu;
    const ret_ty = self.fn_ret_ty;
    switch (self.fn_ret_abi) {
        .none => {
            _ = try self.func.addRet(self.gpa, self.cur_bb, &.{});
        },
        .scalar => {
            if (self.isA64F16(ret_ty)) {
                const raw = try self.lowerScalarRef(op);
                const v16 = try self.resolveSafeVal(is_safe, raw);
                const pv = try self.emitPackA64F16Ret(v16);
                _ = try self.func.addRet(self.gpa, self.cur_bb, &.{pv});
            } else if (self.isA64F128(ret_ty)) {
                const p = try self.lowerPair128Ref(op);
                const lo = try self.resolveSafeVal(is_safe, p.lo);
                const hi = try self.resolveSafeVal(is_safe, p.hi);
                const pv = try self.emitPackA64F128Ret(lo, hi);
                _ = try self.func.addRet(self.gpa, self.cur_bb, &.{pv});
            } else {
                const raw = try self.lowerScalarRef(op);
                const v0 = try self.resolveSafeVal(is_safe, raw);
                const v = if (self.is_darwin_aapcs64 and self.isSub32IntScalar(ret_ty))
                    try self.extendDarwinSub32(v0, ret_ty)
                else
                    v0;
                _ = try self.func.addRet(self.gpa, self.cur_bb, &.{v});
            }
        },
        .slice => {
            const v = try self.lowerRef(op);
            if (v != .slice) return self.fail("ret_slice");
            const p_val = try self.resolveSafeVal(is_safe, v.slice.ptr);
            const l_val = try self.resolveSafeVal(is_safe, v.slice.len);
            _ = try self.func.addRet(self.gpa, self.cur_bb, &.{ p_val, l_val });
        },
        .gp_agg => {
            const ptr_id = if (is_safe and op.toInterned() != null) blk: {
                const op_ip = op.toInterned().?;
                const tmp_ptr = try self.allocSlotForType(ret_ty);
                const al = ret_ty.abiAlignment(zcu).toByteUnits() orelse 1;
                try self.storeInternedConstInto(tmp_ptr, 0, op_ip, memFlagsForAlign(al, false), true);
                break :blk tmp_ptr;
            } else blk: {
                const v = try self.lowerRef(op);
                if (v != .mem) return self.fail("ret_gp_agg");
                break :blk v.mem.ptr;
            };
            const packed_reg = try self.packMemToGpReg(ptr_id, ret_ty);
            _ = try self.func.addRet(self.gpa, self.cur_bb, &.{packed_reg});
        },
        .gp_pair => {
            if (self.is128Int(ret_ty) or self.isA64F80(ret_ty)) {
                const p = try self.lowerPair128Ref(op);
                const lo = try self.resolveSafeVal(is_safe, p.lo);
                const raw_hi = try self.resolveSafeVal(is_safe, p.hi);
                // Mask `f80` exponent word to 16 bits so uninitialized/non-zero upper
                // 48 bits in `x1[63:16]` never leak out in an `f80` return value.
                const hi = if (self.isA64F80(ret_ty)) blk: {
                    const mask = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 0xFFFF);
                    break :blk try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, .i64, .{
                        .bin = .{ .a = raw_hi, .b = mask },
                    });
                } else raw_hi;
                _ = try self.func.addRet(self.gpa, self.cur_bb, &.{ lo, hi });
            } else {
                const ptr_id = if (is_safe and op.toInterned() != null) blk: {
                    const op_ip = op.toInterned().?;
                    const tmp_ptr = try self.allocSlotForType(ret_ty);
                    const al = ret_ty.abiAlignment(zcu).toByteUnits() orelse 1;
                    try self.storeInternedConstInto(tmp_ptr, 0, op_ip, memFlagsForAlign(al, false), true);
                    break :blk tmp_ptr;
                } else blk: {
                    const v = try self.lowerRef(op);
                    if (v != .mem) return self.fail("ret_gp_pair");
                    break :blk v.mem.ptr;
                };
                const pair = try self.packMemToGpPair(ptr_id, ret_ty);
                _ = try self.func.addRet(self.gpa, self.cur_bb, &.{ pair.lo, pair.hi });
            }
        },
        .fp_single => {
            const hs = self.a64HfaRetInfo(ret_ty, self.func.abi_cc == .aapcs64) orelse return self.fail("ret_fp_single");
            const ptr_id = if (is_safe and op.toInterned() != null) blk: {
                const op_ip = op.toInterned().?;
                const tmp_ptr = try self.allocSlotForType(ret_ty);
                const al = ret_ty.abiAlignment(zcu).toByteUnits() orelse 1;
                try self.storeInternedConstInto(tmp_ptr, 0, op_ip, memFlagsForAlign(al, false), true);
                break :blk tmp_ptr;
            } else blk: {
                const v = try self.lowerRef(op);
                if (v != .mem) return self.fail("ret_fp_single");
                break :blk v.mem.ptr;
            };
            const flags = memFlagsForAlign(@min(ret_ty.abiAlignment(zcu).toByteUnits() orelse 1, @as(u64, @intCast(hs.elem_bytes))), false);
            if (hs.elem_bytes == 2) {
                const h0 = try self.func.appendInst(self.gpa, self.cur_bb, .load, .i16, .{
                    .load = .{ .ptr = ptr_id, .off = 0, .flags = flags },
                });
                const v0 = try self.emitPackA64F16Ret(h0);
                _ = try self.func.addRet(self.gpa, self.cur_bb, &.{v0});
            } else {
                const v0 = try self.func.appendInst(self.gpa, self.cur_bb, .load, hs.sty, .{
                    .load = .{ .ptr = ptr_id, .off = 0, .flags = flags },
                });
                _ = try self.func.addRet(self.gpa, self.cur_bb, &.{v0});
            }
        },
        .fp_pair => {
            const hp = self.a64HfaRetInfo(ret_ty, self.func.abi_cc == .aapcs64) orelse return self.fail("ret_fp_pair");
            const ptr_id = if (is_safe and op.toInterned() != null) blk: {
                const op_ip = op.toInterned().?;
                const tmp_ptr = try self.allocSlotForType(ret_ty);
                const al = ret_ty.abiAlignment(zcu).toByteUnits() orelse 1;
                try self.storeInternedConstInto(tmp_ptr, 0, op_ip, memFlagsForAlign(al, false), true);
                break :blk tmp_ptr;
            } else blk: {
                const v = try self.lowerRef(op);
                if (v != .mem) return self.fail("ret_fp_pair");
                break :blk v.mem.ptr;
            };
            const flags = memFlagsForAlign(@min(ret_ty.abiAlignment(zcu).toByteUnits() orelse 1, @as(u64, @intCast(hp.elem_bytes))), false);
            if (hp.elem_bytes == 2) {
                const h0 = try self.func.appendInst(self.gpa, self.cur_bb, .load, .i16, .{
                    .load = .{ .ptr = ptr_id, .off = 0, .flags = flags },
                });
                const h1 = try self.func.appendInst(self.gpa, self.cur_bb, .load, .i16, .{
                    .load = .{ .ptr = ptr_id, .off = 2, .flags = flags },
                });
                const v0 = try self.emitPackA64F16Ret(h0);
                const v1 = try self.emitPackA64F16Ret(h1);
                _ = try self.func.addRet(self.gpa, self.cur_bb, &.{ v0, v1 });
            } else {
                const v0 = try self.func.appendInst(self.gpa, self.cur_bb, .load, hp.sty, .{
                    .load = .{ .ptr = ptr_id, .off = 0, .flags = flags },
                });
                const v1 = try self.func.appendInst(self.gpa, self.cur_bb, .load, hp.sty, .{
                    .load = .{ .ptr = ptr_id, .off = hp.elem_bytes, .flags = flags },
                });
                _ = try self.func.addRet(self.gpa, self.cur_bb, &.{ v0, v1 });
            }
        },
        .sysv_sse_agg => {
            const cls = self.classifySysVRegAgg(ret_ty, .ret) orelse return self.fail("ret_sysv_sse");
            const ptr_id = if (is_safe and op.toInterned() != null) blk: {
                const op_ip = op.toInterned().?;
                const tmp_ptr = try self.allocSlotForType(ret_ty);
                const al = ret_ty.abiAlignment(zcu).toByteUnits() orelse 1;
                try self.storeInternedConstInto(tmp_ptr, 0, op_ip, memFlagsForAlign(al, false), true);
                break :blk tmp_ptr;
            } else blk: {
                const v = try self.lowerRef(op);
                if (v != .mem) return self.fail("ret_sysv_sse");
                break :blk v.mem.ptr;
            };
            const packed_ret = try self.packSysVRegAgg(ptr_id, ret_ty, cls);
            if (packed_ret.v1) |v1| {
                _ = try self.func.addRet(self.gpa, self.cur_bb, &.{ packed_ret.v0, v1 });
            } else {
                _ = try self.func.addRet(self.gpa, self.cur_bb, &.{packed_ret.v0});
            }
        },
        .sret => {
            assert(self.sret_ptr != .none);
            const al = ret_ty.abiAlignment(zcu).toByteUnits() orelse 1;
            const flags = memFlagsForAlign(al, false);
            if (op.toInterned()) |op_ip| {
                if (self.isSupportedMemType(ret_ty)) {
                    try self.storeInternedConstInto(self.sret_ptr, 0, op_ip, flags, is_safe);
                    if (self.func.a64_sret) {
                        _ = try self.func.addRet(self.gpa, self.cur_bb, &.{});
                    } else {
                        _ = try self.func.addRet(self.gpa, self.cur_bb, &.{self.sret_ptr});
                    }
                    return;
                }
            }
            const v = try self.lowerRef(op);
            try self.emitStoreVal(self.sret_ptr, 0, ret_ty, v, flags, is_safe);
            if (self.func.a64_sret) {
                _ = try self.func.addRet(self.gpa, self.cur_bb, &.{});
            } else {
                _ = try self.func.addRet(self.gpa, self.cur_bb, &.{self.sret_ptr});
            }
        },
    }
}

pub fn lowerRetLoad(self: *LowerCtx, ptr_ref: Air.Inst.Ref) LowerError!void {
    const zcu = self.zcu;
    const ptr_ty = self.air.typeOf(ptr_ref, self.ip);
    if (!self.isSupportedScalarPtr(ptr_ty)) return self.fail("ret_load_ptr");
    const ret_ty = ptr_ty.childType(zcu);
    switch (self.fn_ret_abi) {
        .none => {
            _ = try self.func.addRet(self.gpa, self.cur_bb, &.{});
        },
        .sret => {
            assert(self.sret_ptr != .none);
            const ptr_id = try self.lowerScalarRef(ptr_ref);
            if (ptr_id != self.sret_ptr) {
                const al = ret_ty.abiAlignment(zcu).toByteUnits() orelse 1;
                const size = ret_ty.abiSize(zcu);
                const dst_flags = memFlagsForAlign(al, false);
                const src_flags = try self.memFlagsForPtr(ptr_ty);
                if (!try self.tryEmitCopyTypedLeaves(self.sret_ptr, ptr_id, ret_ty, dst_flags, src_flags)) {
                    if (size > 64) {
                        const len_c = try self.func.addIconst(self.gpa, self.cur_bb, self.ptrIntTy(), size);
                        _ = try self.func.appendInst(self.gpa, self.cur_bb, .memmove, .void, .{
                            .mem_op = .{
                                .dst = self.sret_ptr,
                                .src_or_byte = ptr_id,
                                .len = len_c,
                                .flags = memFlagsForAlign(@min(dst_flags.alignment(), src_flags.alignment()), dst_flags.is_volatile or src_flags.is_volatile),
                            },
                        });
                    } else {
                        try self.emitCopyTyped(self.sret_ptr, ptr_id, ret_ty, dst_flags, src_flags);
                    }
                }
            }
            if (self.func.a64_sret) {
                _ = try self.func.addRet(self.gpa, self.cur_bb, &.{});
            } else {
                _ = try self.func.addRet(self.gpa, self.cur_bb, &.{self.sret_ptr});
            }
        },
        .gp_pair => {
            const ptr_id = try self.lowerScalarRef(ptr_ref);
            if (self.is128Int(ret_ty) or self.isA64F80(ret_ty)) {
                const flags = try self.memFlagsForPtr(ptr_ty);
                const lv = try self.emitLoadVal(ptr_id, 0, ret_ty, flags);
                if (lv != .pair128) return self.fail("ret_load_pair128");
                _ = try self.func.addRet(self.gpa, self.cur_bb, &.{ lv.pair128.lo, lv.pair128.hi });
            } else {
                const pair = try self.packMemToGpPair(ptr_id, ret_ty);
                _ = try self.func.addRet(self.gpa, self.cur_bb, &.{ pair.lo, pair.hi });
            }
        },
        .fp_single => {
            const hs = self.a64HfaRetInfo(ret_ty, self.func.abi_cc == .aapcs64) orelse return self.fail("ret_fp_single");
            const ptr_id = try self.lowerScalarRef(ptr_ref);
            const flags = try self.memFlagsForPtr(ptr_ty);
            if (hs.elem_bytes == 2) {
                const h0 = try self.func.appendInst(self.gpa, self.cur_bb, .load, .i16, .{
                    .load = .{ .ptr = ptr_id, .off = 0, .flags = flags },
                });
                const v0 = try self.emitPackA64F16Ret(h0);
                _ = try self.func.addRet(self.gpa, self.cur_bb, &.{v0});
            } else {
                const v0 = try self.func.appendInst(self.gpa, self.cur_bb, .load, hs.sty, .{
                    .load = .{ .ptr = ptr_id, .off = 0, .flags = flags },
                });
                _ = try self.func.addRet(self.gpa, self.cur_bb, &.{v0});
            }
        },
        .fp_pair => {
            const hp = self.a64HfaRetInfo(ret_ty, self.func.abi_cc == .aapcs64) orelse return self.fail("ret_fp_pair");
            const ptr_id = try self.lowerScalarRef(ptr_ref);
            const flags = try self.memFlagsForPtr(ptr_ty);
            if (hp.elem_bytes == 2) {
                const h0 = try self.func.appendInst(self.gpa, self.cur_bb, .load, .i16, .{
                    .load = .{ .ptr = ptr_id, .off = 0, .flags = flags },
                });
                const h1 = try self.func.appendInst(self.gpa, self.cur_bb, .load, .i16, .{
                    .load = .{ .ptr = ptr_id, .off = 2, .flags = flags },
                });
                const v0 = try self.emitPackA64F16Ret(h0);
                const v1 = try self.emitPackA64F16Ret(h1);
                _ = try self.func.addRet(self.gpa, self.cur_bb, &.{ v0, v1 });
            } else {
                const v0 = try self.func.appendInst(self.gpa, self.cur_bb, .load, hp.sty, .{
                    .load = .{ .ptr = ptr_id, .off = 0, .flags = flags },
                });
                const v1 = try self.func.appendInst(self.gpa, self.cur_bb, .load, hp.sty, .{
                    .load = .{ .ptr = ptr_id, .off = hp.elem_bytes, .flags = flags },
                });
                _ = try self.func.addRet(self.gpa, self.cur_bb, &.{ v0, v1 });
            }
        },
        .sysv_sse_agg => {
            const cls = self.classifySysVRegAgg(ret_ty, .ret) orelse return self.fail("ret_sysv_sse");
            const ptr_id = try self.lowerScalarRef(ptr_ref);
            const packed_ret = try self.packSysVRegAgg(ptr_id, ret_ty, cls);
            if (packed_ret.v1) |v1| {
                _ = try self.func.addRet(self.gpa, self.cur_bb, &.{ packed_ret.v0, v1 });
            } else {
                _ = try self.func.addRet(self.gpa, self.cur_bb, &.{packed_ret.v0});
            }
        },
        .gp_agg => {
            const ptr_id = try self.lowerScalarRef(ptr_ref);
            const packed_reg = try self.packMemToGpReg(ptr_id, ret_ty);
            _ = try self.func.addRet(self.gpa, self.cur_bb, &.{packed_reg});
        },
        .slice => {
            const flags = try self.memFlagsForPtr(ptr_ty);
            const ptr_id = try self.lowerScalarRef(ptr_ref);
            const p = try self.func.appendInst(self.gpa, self.cur_bb, .load, .ptr, .{
                .load = .{ .ptr = ptr_id, .off = 0, .flags = flags },
            });
            const l = try self.func.appendInst(self.gpa, self.cur_bb, .load, self.ptrIntTy(), .{
                .load = .{ .ptr = ptr_id, .off = @intCast(self.target.ptrBytes()), .flags = self.sliceLenMemFlags(flags) },
            });
            _ = try self.func.addRet(self.gpa, self.cur_bb, &.{ p, l });
        },
        .scalar => {
            const flags = try self.memFlagsForPtr(ptr_ty);
            const ptr_id = try self.lowerScalarRef(ptr_ref);
            if (self.isA64F16(ret_ty)) {
                const v16 = try self.func.appendInst(self.gpa, self.cur_bb, .load, .i16, .{
                    .load = .{ .ptr = ptr_id, .off = 0, .flags = flags },
                });
                const pv = try self.emitPackA64F16Ret(v16);
                _ = try self.func.addRet(self.gpa, self.cur_bb, &.{pv});
            } else if (self.isA64F128(ret_ty)) {
                const lv = try self.emitLoadVal(ptr_id, 0, ret_ty, flags);
                if (lv != .pair128) return self.fail("ret_load_f128");
                const pv = try self.emitPackA64F128Ret(lv.pair128.lo, lv.pair128.hi);
                _ = try self.func.addRet(self.gpa, self.cur_bb, &.{pv});
            } else {
                const sty = self.mapScalarType(ret_ty) orelse return self.fail("ret_load_scalar");
                const v0 = try self.func.appendInst(self.gpa, self.cur_bb, .load, sty, .{
                    .load = .{ .ptr = ptr_id, .off = 0, .flags = flags },
                });
                const v = if (self.is_darwin_aapcs64 and self.isSub32IntScalar(ret_ty))
                    try self.extendDarwinSub32(v0, ret_ty)
                else
                    v0;
                _ = try self.func.addRet(self.gpa, self.cur_bb, &.{v});
            }
        },
    }
}


/// Evaluates a simple constant integer SSA value (`iconst`, `copy`, or `mul`/`add`/`sub`
/// of constants, up to bounded depth) for compile-time length recognition during AIR lowering.
pub fn constIntVal(func: *const ir.Func, start_id: InstId, depth: u8) ?u64 {
    if (depth == 0) return null;
    const inst = func.instConst(start_id);
    return switch (inst.op) {
        .iconst => inst.data.imm64,
        .mul => blk: {
            const a = constIntVal(func, inst.data.bin.a, depth - 1) orelse break :blk null;
            const b = constIntVal(func, inst.data.bin.b, depth - 1) orelse break :blk null;
            break :blk a *% b;
        },
        .add => blk: {
            const a = constIntVal(func, inst.data.bin.a, depth - 1) orelse break :blk null;
            const b = constIntVal(func, inst.data.bin.b, depth - 1) orelse break :blk null;
            break :blk a +% b;
        },
        .sub => blk: {
            const a = constIntVal(func, inst.data.bin.a, depth - 1) orelse break :blk null;
            const b = constIntVal(func, inst.data.bin.b, depth - 1) orelse break :blk null;
            break :blk a -% b;
        },
        else => null,
    };
}

/// If `ptr_id` addresses a read-only byte-array UAV (e.g. a string literal) with at least
/// `need_len` bytes available at its offset, returns that constant byte slice so
/// `emitConstEqlBytes` can fold comparisons into immediate integer constants.
pub fn tryExtractConstBytes(self: *const LowerCtx, ptr_id: InstId, need_len: u64) ?[]const u8 {
    const zcu = self.zcu;
    const ip = self.ip;
    var cur = ptr_id;
    var byte_off: u64 = 0;
    var depth: u8 = 0;
    while (depth < 4) : (depth += 1) {
        const inst = self.func.instConst(cur);
        switch (inst.op) {
            .ptr_add => {
                const off = constIntVal(self.func, inst.data.bin.b, 4) orelse return null;
                byte_off = std.math.add(u64, byte_off, off) catch return null;
                cur = inst.data.bin.a;
            },
            .sym_addr => {
                if (inst.data.sym.kind != .uav) return null;
                if (inst.data.sym.id >= self.func.uavs.items.len) return null;
                const uav = self.func.uavs.items[inst.data.sym.id];
                const orig_ty: Type = .fromInterned(@fromBackingInt(@intCast(uav.orig_ty)));
                if (!orig_ty.isConstPtr(zcu)) return null;
                const key = ip.indexToKey(@fromBackingInt(@intCast(uav.val)));
                if (key != .aggregate) return null;
                const agg = key.aggregate;
                if (agg.storage != .bytes) return null;
                const agg_ty: Type = .fromInterned(agg.ty);
                if (agg_ty.zigTypeTag(zcu) != .array) return null;
                if (agg_ty.childType(zcu).toIntern() != .u8_type) return null;
                const arr_len: usize = @intCast(agg_ty.arrayLenIncludingSentinel(zcu));
                const bytes = agg.storage.bytes.toSlice(arr_len, ip);
                if (byte_off > bytes.len or bytes.len - byte_off < need_len) return null;
                return bytes[@intCast(byte_off)..][0..@intCast(need_len)];
            },
            else => return null,
        }
    }
    return null;
}

/// Returns true iff `nav` is `std.mem.eqlBytes` with `([]const u8, []const u8) bool` signature.
pub fn isStdEqlBytesCall(
    self: *const LowerCtx,
    nav: InternPool.Nav.Index,
    ret_ty: Type,
    a_ty: Type,
    a_val: LoweredVal,
    b_ty: Type,
    b_val: LoweredVal,
) bool {
    const zcu = self.zcu;
    const ip = self.ip;
    if (ret_ty.toIntern() != .bool_type) return false;
    if (a_val != .slice or b_val != .slice) return false;
    if (zcu.fileByIndex(zcu.navFileScopeIndex(nav)).mod != zcu.std_mod) return false;
    if (!std.mem.eql(u8, ip.getNav(nav).fqn.toSlice(ip), "mem.eqlBytes")) return false;
    if (a_ty.childType(zcu).toIntern() != .u8_type or b_ty.childType(zcu).toIntern() != .u8_type) return false;
    return true;
}

/// Recognizes direct calls to `std.mem.eqlBytes(a, b)` with compile-time constant slice
/// lengths (`<= 16` bytes, or mismatched constant lengths) and lowers them directly in SSA
/// via `ir.emitConstEqlBytes` instead of emitting an out-of-line call.
pub fn tryLowerConstEqlBytes(
    self: *LowerCtx,
    inst: Air.Inst.Index,
    a_val: LoweredVal,
    b_val: LoweredVal,
) LowerError!bool {
    const len1 = constIntVal(self.func, a_val.slice.len, 4) orelse return false;
    const len2 = constIntVal(self.func, b_val.slice.len, 4) orelse return false;
    if (len1 != len2) {
        const c_false = try self.func.addIconst(self.gpa, self.cur_bb, .i1, 0);
        self.vals[@backingInt(inst)] = .{ .scalar = c_false };
        return true;
    }
    if (len1 > 16) return false;

    const lhs_bytes = self.tryExtractConstBytes(a_val.slice.ptr, len1);
    const rhs_bytes = self.tryExtractConstBytes(b_val.slice.ptr, len1);
    const eq_id = try ir.emitConstEqlBytes(
        self.func,
        self.gpa,
        self.cur_bb,
        a_val.slice.ptr,
        b_val.slice.ptr,
        len1,
        lhs_bytes,
        rhs_bytes,
    );
    self.vals[@backingInt(inst)] = .{ .scalar = eq_id };
    return true;
}


pub fn lowerCall(self: *LowerCtx, inst: Air.Inst.Index) LowerError!void {
    const zcu = self.zcu;
    const ip = self.ip;
    const unwrapped = self.air.unwrapCall(inst);
    const callee_ty = self.air.typeOf(unwrapped.callee, ip);
    const fn_ty = if (callee_ty.zigTypeTag(zcu) == .pointer) blk: {
        if (!self.isSupportedScalarPtr(callee_ty)) return self.fail("call_callee_ptr");
        break :blk callee_ty.childType(zcu);
    } else callee_ty;
    const fn_info = zcu.typeToFunc(fn_ty) orelse return self.fail("call_fn_info");

    const direct_nav: ?InternPool.Nav.Index = if (unwrapped.callee.toInterned()) |c_ip| switch (ip.indexToKey(c_ip)) {
        .func => |f| f.owner_nav,
        .@"extern" => |e| e.owner_nav,
        .ptr => |p| if (p.byte_offset == 0 and p.base_addr == .nav) p.base_addr.nav else null,
        else => null,
    } else null;

    if (try self.tryLowerGpuIntrinsic(inst, direct_nav, fn_info, unwrapped.args)) {
        return;
    }

    const is_sysv_call = (fn_info.cc == .x86_64_sysv) and !self.any_error_tracing and self.zcu.getTarget().cpu.arch == .x86_64;
    const is_win64_call = (fn_info.cc == .x86_64_win) and !self.any_error_tracing and self.zcu.getTarget().cpu.arch == .x86_64;
    const is_aapcs64_call = (fn_info.cc == .aarch64_aapcs or fn_info.cc == .aarch64_aapcs_darwin) and !self.any_error_tracing and self.isAarch64();
    // Darwin ARM64 passes all variadic arguments on the stack in 8-byte aligned slots
    // (matching `Select.zig`'s `CallAbiIterator.nonSysvVarArg`).
    const is_aapcs64_darwin_varargs = fn_info.is_var_args and fn_info.cc == .aarch64_aapcs_darwin and !self.any_error_tracing and self.isAarch64();
    // System V AMD64 C variadic calls pass fixed and variadic scalar arguments using the
    // exact same GP (`rdi..r9`) / SSE (`xmm0..xmm7`) / 8-byte stack-slot rules, and pass
    // the exact count (`0..8`) of SSE register arguments in `%al`.
    const is_sysv_varargs = fn_info.is_var_args and is_sysv_call;
    if ((fn_info.is_var_args and !is_aapcs64_darwin_varargs and !is_sysv_varargs) or (fn_info.cc != .auto and !is_sysv_call and !is_win64_call and !is_aapcs64_call)) return self.fail("call_cc");

    const ret_ty: Type = .fromInterned(fn_info.return_type);
    const call_abi_kind: AbiKind = if (is_sysv_call)
        .sysv_c
    else if (is_win64_call)
        .win64_c
    else if (is_aapcs64_call)
        .aapcs64_c
    else
        .auto;
    const ret_abi = self.classifyRetAbi(ret_ty, call_abi_kind) orelse return self.fail("call_ret_abi");
    const sysv_ret_agg_ok = is_sysv_call and (ret_abi == .gp_agg or ret_abi == .gp_pair or ret_abi == .sysv_sse_agg) and self.classifySysVRegAgg(ret_ty, .ret) != null;
    const sysv_ret_sret_ok = is_sysv_call and ret_abi == .sret and self.isSysVMemoryAgg(ret_ty, .ret);
    const win64_ret_sret_ok = is_win64_call and ret_abi == .sret and self.isWin64MemoryRet(ret_ty);
    if ((is_sysv_call or is_win64_call or is_aapcs64_call) and ret_abi != .none and ret_abi != .scalar and !sysv_ret_agg_ok and !sysv_ret_sret_ok and !win64_ret_sret_ok and !(is_aapcs64_call and ret_abi == .gp_pair and (self.isA64F80(ret_ty) or self.is128Int(ret_ty)))) return self.fail("call_cc");
    const is_darwin_sub32_ret = fn_info.cc == .aarch64_aapcs_darwin and ret_abi == .scalar and self.isSub32IntScalar(ret_ty);

    var reg_args: std.ArrayListUnmanaged(InstId) = .empty;
    defer reg_args.deinit(self.gpa);

    if (direct_nav == null) {
        const callee_ptr = try self.lowerScalarRef(unwrapped.callee);
        try reg_args.append(self.gpa, callee_ptr);
    }

    var gp_left: usize = if (is_sysv_call) 6 else if (is_win64_call) 4 else if (self.any_error_tracing) 7 else 8;
    var fp_left: usize = if (is_win64_call) 4 else 8;
    // Win64 mandates 32 bytes of caller-allocated shadow/home space at `[rsp + 0..32)`
    // before every outgoing `call`, with stack args starting at `[rsp + 32]`.
    var stack_off: u64 = if (is_win64_call) 32 else 0;
    var win64_slot: usize = 0;
    var max_stack_align: u64 = 16;

    // Allocate sret slot and pass as first GP param if needed.
    // On AArch64 AAPCS64, `sret` is passed in `x8` and does NOT consume `x0..x7`.
    const is_a64_sret_call = self.isAarch64() and ret_abi == .sret;
    var sret_slot_ptr: InstId = .none;
    if (ret_abi == .sret) {
        sret_slot_ptr = try self.allocSlotForType(ret_ty);
        try reg_args.append(self.gpa, sret_slot_ptr);
        if (!is_a64_sret_call) gp_left -= 1;
        if (is_win64_call) win64_slot += 1;
    }

    // First lower all arguments before storing into call_frame (so nested/complex evals stay clean).
    const LoweredArg = struct {
        ty: Type,
        val: LoweredVal,
        ref: Air.Inst.Ref,
        is_a64_darwin_vararg: bool,
        is_sysv_vararg: bool,
    };
    var eval_args: std.ArrayListUnmanaged(LoweredArg) = .empty;
    defer eval_args.deinit(self.gpa);
    for (unwrapped.args, 0..) |arg_ref, raw_idx| {
        const arg_ty = self.air.typeOf(arg_ref, ip);
        if (!arg_ty.hasRuntimeBits(zcu)) continue;
        if (arg_ty.isVector(zcu)) {
            const ok_16b = self.isAarch64() and (self.mapVectorType(arg_ty) != null or self.mapFloatVectorType(arg_ty) != null) and arg_ty.abiSize(zcu) == 16;
            const ok_small = self.isAarch64() and fn_info.cc == .auto and
                (self.wideIntVecInfo(arg_ty) != null or self.packedIntVecInfo(arg_ty) != null) and
                switch (arg_ty.abiSize(zcu)) {
                    1, 2, 4, 8 => true,
                    else => false,
                };
            if (!ok_16b and !ok_small) {
                return self.fail("call_arg_vec");
            }
        }
        const is_a64_darwin_vararg = is_aapcs64_darwin_varargs and raw_idx >= fn_info.param_types.len;
        const is_sysv_vararg = is_sysv_varargs and raw_idx >= fn_info.param_types.len;
        const sysv_arg_agg_ok = is_sysv_call and !is_sysv_vararg and (self.classifySysVRegAgg(arg_ty, .arg) != null or self.isSysVMemoryAgg(arg_ty, .arg));
        if ((is_sysv_call or is_win64_call or is_aapcs64_call) and self.mapScalarType(arg_ty) == null and !sysv_arg_agg_ok and !(is_aapcs64_call and self.is128Int(arg_ty))) return self.fail("call_cc");
        if (is_a64_darwin_vararg and (arg_ty.zigTypeTag(zcu) == .float or arg_ty.abiSize(zcu) > 8)) return self.fail("call_a64_darwin_vararg_ty");
        if (self.isAarch64() and self.isSupportedMemType(arg_ty) and self.isAarch64Hfa(arg_ty, is_aapcs64_call) and
            !self.isAarch64F128PairHfa(arg_ty) and
            !(fn_info.cc == .auto and self.a64AutoHfa(arg_ty) != null))
        {
            return self.fail("call_a64_hfa");
        }
        const v = try self.lowerRef(arg_ref);
        try eval_args.append(self.gpa, .{
            .ty = arg_ty,
            .val = v,
            .ref = arg_ref,
            .is_a64_darwin_vararg = is_a64_darwin_vararg,
            .is_sysv_vararg = is_sysv_vararg,
        });
    }

    // Inline small constant-length `std.mem.eqlBytes(a, b)` calls (0..16B) directly in SSA
    // before emitting a call instruction, or tag the call so post-GVN `lowerConstEqlBytesCalls`
    // can inline it once `sliceAsBytes` diamonds fold to constant lengths.
    const is_std_eql_bytes: bool = if (direct_nav) |nav|
        eval_args.items.len == 2 and self.isStdEqlBytesCall(
            nav,
            ret_ty,
            eval_args.items[0].ty,
            eval_args.items[0].val,
            eval_args.items[1].ty,
            eval_args.items[1].val,
        )
    else
        false;
    if (is_std_eql_bytes) {
        if (try self.tryLowerConstEqlBytes(inst, eval_args.items[0].val, eval_args.items[1].val)) {
            return;
        }
    }

    const callee_nc: u32 = if (direct_nav) |nav|
        zcu.zest_inline_cache.getParamNoCapture(zcu.comp.io, nav)
    else
        0;
    // When a `zest_verified` function calls another non-extern Core Zest function whose
    // return type contains no pointers or slices AND none of its arguments can carry a
    // `std.zest.Scope` (which could spawn a thread capturing another pointer argument
    // past the call's return until `scope.waitAll()` / `scope.deinit()`), Core Zest's
    // 3-universe type wall and global rules prove no pointer argument can escape the call.
    // (`AliasCtx.mayCallClobber` still invalidates slots passed directly to *this* call!)
    const zest_call_all_nc: bool = blk_nc: {
        if (!self.func.zest_verified) break :blk_nc false;
        const nav = direct_nav orelse break :blk_nc false;
        const nav_obj = ip.getNav(nav);
        if (nav_obj.getExtern(ip) != null) break :blk_nc false;
        if (nav_obj.resolved) |r| {
            if (r.is_extern_decl) break :blk_nc false;
        }
        if (!zcu.fileByIndex(zcu.navFileScopeIndex(nav)).isZest()) break :blk_nc false;
        if (ZestCommon.typeCanContainPtrOrSlice(ret_ty, zcu, 0, .{
            .allow_opaque = true,
            .max_depth = 16,
            .unknown_fallback = true,
        })) break :blk_nc false;
        for (eval_args.items) |ea| {
            if (ZestCommon.typeCanContainScope(ea.ty, zcu, 0)) break :blk_nc false;
        }
        break :blk_nc true;
    };
    var ssa_nc_mask: u32 = if (ret_abi == .sret and zest_call_all_nc) 1 else 0;

    for (eval_args.items, 0..) |ea, arg_idx| {
        const is_nc = zest_call_all_nc or (arg_idx < 32 and ((callee_nc & (@as(u32, 1) << @intCast(arg_idx))) != 0));
        const arg_ty = ea.ty;
        if (ea.is_a64_darwin_vararg) {
            // Apple ARM64 varargs ABI places each variadic scalar in an 8-byte aligned 8-byte stack slot.
            if (ea.val != .scalar) return self.fail("call_a64_darwin_vararg_ty");
            stack_off = std.mem.alignForward(u64, stack_off, 8);
            max_stack_align = @max(max_stack_align, 8);
            if (stack_off > std.math.maxInt(i32) - 64) return self.fail("call_stack_ovf");
            const dst_ptr = try self.func.appendInst(self.gpa, self.cur_bb, .call_arg_addr, .ptr, .{
                .param_index = @intCast(stack_off),
            });
            const sty = self.mapScalarType(arg_ty) orelse return self.fail("call_a64_darwin_vararg_ty");
            if (sty.isFloat() or sty.isVector() or sty == .void or sty == .i128) return self.fail("call_a64_darwin_vararg_ty");
            // Always write the full 8-byte variadic stack slot (extending all <64-bit ints,
            // including 32-bit `i32`/`u32`/`c_int`/`c_uint` and odd-width ints, to `.i64`).
            const store_val = if (sty != .i64 and sty != .ptr) blk_ext: {
                const canon = try self.canonOddIfNeeded(ea.val.scalar, arg_ty, sty);
                break :blk_ext try self.func.appendInst(self.gpa, self.cur_bb, if (self.isSignedIntType(arg_ty)) .sext else .zext, .i64, .{
                    .un = .{ .a = canon },
                });
            } else if (sty == .i64)
                try self.canonOddIfNeeded(ea.val.scalar, arg_ty, sty)
            else
                ea.val.scalar;
            _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
                .store = .{ .ptr = dst_ptr, .val = store_val, .off = 0, .flags = memFlagsForAlign(8, false) },
            });
            stack_off = std.math.add(u64, stack_off, 8) catch return self.fail("call_stack_end_ovf");
            continue;
        }
        if (is_win64_call) {
            if (ea.val != .scalar) return self.fail("call_win64_val");
            if (win64_slot < 4) {
                win64_slot += 1;
                if (is_nc and reg_args.items.len < 32) {
                    ssa_nc_mask |= @as(u32, 1) << @intCast(reg_args.items.len);
                }
                try reg_args.append(self.gpa, ea.val.scalar);
            } else {
                // Win64 stack argument in 8-byte slot at `[rsp + 32 + (slot - 4) * 8]`.
                if (stack_off > std.math.maxInt(i32) - 64) return self.fail("call_stack_ovf");
                const dst_ptr = try self.func.appendInst(self.gpa, self.cur_bb, .call_arg_addr, .ptr, .{
                    .param_index = @intCast(stack_off),
                });
                const param_align: u64 = arg_ty.abiAlignment(zcu).toByteUnits() orelse 1;
                try self.emitStoreVal(dst_ptr, 0, arg_ty, ea.val, memFlagsForAlign(param_align, false), false);
                stack_off = std.math.add(u64, stack_off, 8) catch return self.fail("call_stack_end_ovf");
            }
            continue;
        }
        if (self.isAarch64() and arg_ty.isVector(zcu)) {
            if ((self.mapVectorType(arg_ty) != null or self.mapFloatVectorType(arg_ty) != null) and arg_ty.abiSize(zcu) == 16 and fp_left >= 1) {
                fp_left -= 1;
                if (ea.val != .scalar) return self.fail("call_a64_vec_val");
                try reg_args.append(self.gpa, ea.val.scalar);
                continue;
            }
            if (fn_info.cc == .auto and gp_left >= 1 and
                (self.wideIntVecInfo(arg_ty) != null or self.packedIntVecInfo(arg_ty) != null))
            {
                const gp_sty: ?ScalarType = switch (arg_ty.abiSize(zcu)) {
                    1 => .i8,
                    2 => .i16,
                    4 => .i32,
                    8 => .i64,
                    else => null,
                };
                if (gp_sty) |sty| {
                    gp_left -= 1;
                    const src_ptr = try self.ensureMemPtr(ea.val, arg_ty);
                    const al = arg_ty.abiAlignment(zcu).toByteUnits() orelse 1;
                    const raw = try self.func.appendInst(self.gpa, self.cur_bb, .load, sty, .{
                        .load = .{ .ptr = src_ptr, .off = 0, .flags = memFlagsForAlign(al, false) },
                    });
                    try reg_args.append(self.gpa, raw);
                    continue;
                }
            }
            return self.fail("call_arg_vec");
        }
        if (arg_ty.zigTypeTag(zcu) == .float) {
            if (self.isA64F80(arg_ty)) {
                try self.alignA64CallGpPair(&gp_left, &reg_args);
                if (gp_left >= 2) {
                    gp_left -= 2;
                    if (ea.val != .pair128) return self.fail("call_a64_f80_val");
                    try reg_args.append(self.gpa, ea.val.pair128.lo);
                    try reg_args.append(self.gpa, ea.val.pair128.hi);
                    continue;
                }
            } else if (self.isA64F16(arg_ty)) {
                if (fp_left >= 1) {
                    fp_left -= 1;
                    if (ea.val != .scalar) return self.fail("call_a64_f16_val");
                    const vp = try self.func.appendInst(self.gpa, self.cur_bb, .vsplat, .v128, .{
                        .vsplat = .{ .a = ea.val.scalar, .elem = .i16 },
                    });
                    try reg_args.append(self.gpa, vp);
                    continue;
                }
            } else if (self.isA64F128(arg_ty)) {
                if (fp_left >= 1) {
                    fp_left -= 1;
                    if (ea.val != .pair128) return self.fail("call_a64_f128_val");
                    const v0 = try self.func.appendInst(self.gpa, self.cur_bb, .vsplat, .v128, .{
                        .vsplat = .{ .a = ea.val.pair128.lo, .elem = .i64 },
                    });
                    const vp = try self.func.appendInst(self.gpa, self.cur_bb, .vinsert, .v128, .{
                        .vinsert = .{ .vec = v0, .val = ea.val.pair128.hi, .elem = .i64, .lane = 1 },
                    });
                    try reg_args.append(self.gpa, vp);
                    continue;
                }
            } else if (fp_left >= 1) {
                fp_left -= 1;
                if (ea.val != .scalar) return self.fail("call_fp_val");
                // C default argument promotion: ensure any variadic `f32` is promoted to `f64`.
                const fp_val = if (ea.is_sysv_vararg and self.func.instConst(ea.val.scalar).ty == .f32)
                    try self.func.appendInst(self.gpa, self.cur_bb, .float_cast, .f64, .{
                        .un = .{ .a = ea.val.scalar },
                    })
                else
                    ea.val.scalar;
                try reg_args.append(self.gpa, fp_val);
                continue;
            }
        } else if (self.isSliceRep(arg_ty)) {
            if (gp_left >= 2) {
                gp_left -= 2;
                if (ea.val != .slice) return self.fail("call_slice_val");
                if (is_nc and reg_args.items.len < 32) {
                    ssa_nc_mask |= @as(u32, 1) << @intCast(reg_args.items.len);
                }
                try reg_args.append(self.gpa, ea.val.slice.ptr);
                try reg_args.append(self.gpa, ea.val.slice.len);
                continue;
            }
            if (self.isAarch64() and gp_left == 1) {
                // Match upstream `Select.zig:12463` (`CallAbiIterator.integers`) on `.auto` calls:
                // `ptr` goes in `x7`, `len` goes at `[sp + alignForward(nsaa, 8)]`.
                // Keep C / `aarch64_aapcs*` fail-closed.
                if (fn_info.cc != .auto) return self.fail("call_a64_slice_split");
                if (ea.val != .slice) return self.fail("call_slice_val");
                gp_left = 0;
                if (is_nc and reg_args.items.len < 32) {
                    ssa_nc_mask |= @as(u32, 1) << @intCast(reg_args.items.len);
                }
                try reg_args.append(self.gpa, ea.val.slice.ptr);
                stack_off = std.mem.alignForward(u64, stack_off, 8);
                max_stack_align = @max(max_stack_align, 8);
                if (stack_off > std.math.maxInt(i32) - 64) return self.fail("call_stack_ovf");
                const len_dst = try self.func.appendInst(self.gpa, self.cur_bb, .call_arg_addr, .ptr, .{
                    .param_index = @intCast(stack_off),
                });
                _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
                    .store = .{ .ptr = len_dst, .val = ea.val.slice.len, .off = 0, .flags = memFlagsForAlign(8, false) },
                });
                stack_off = std.math.add(u64, stack_off, 8) catch return self.fail("call_stack_end_ovf");
                continue;
            }
        } else if (self.mapScalarType(arg_ty) != null) {
            if (gp_left >= 1) {
                gp_left -= 1;
                if (ea.val != .scalar) return self.fail("call_scalar_val");
                if (is_nc and reg_args.items.len < 32) {
                    ssa_nc_mask |= @as(u32, 1) << @intCast(reg_args.items.len);
                }
                const passed_val = if (fn_info.cc == .aarch64_aapcs_darwin and self.isSub32IntScalar(arg_ty))
                    try self.extendDarwinSub32(ea.val.scalar, arg_ty)
                else if (ea.is_sysv_vararg) blk_va_gp: {
                    const sty = self.mapScalarType(arg_ty) orelse return self.fail("call_cc");
                    if (sty == .i1 or sty == .i8 or sty == .i16) {
                        const canon = try self.canonOddIfNeeded(ea.val.scalar, arg_ty, sty);
                        break :blk_va_gp try self.func.appendInst(self.gpa, self.cur_bb, if (self.isSignedIntType(arg_ty)) .sext else .zext, .i32, .{
                            .un = .{ .a = canon },
                        });
                    }
                    if (sty == .i32 or sty == .i64) {
                        break :blk_va_gp try self.canonOddIfNeeded(ea.val.scalar, arg_ty, sty);
                    }
                    break :blk_va_gp ea.val.scalar;
                } else ea.val.scalar;
                try reg_args.append(self.gpa, passed_val);
                continue;
            }
        } else if (self.isAarch64() and self.is128Int(arg_ty)) {
            const nat_align = arg_ty.abiAlignment(zcu).toByteUnits() orelse 1;
            if (nat_align == 16) try self.alignA64CallGpPair(&gp_left, &reg_args);
            if (gp_left >= 2) {
                gp_left -= 2;
                if (ea.val != .pair128) return self.fail("call_a64_i128_val");
                try reg_args.append(self.gpa, ea.val.pair128.lo);
                try reg_args.append(self.gpa, ea.val.pair128.hi);
                continue;
            }
            if (gp_left == 1) return self.fail("call_a64_i128_split");
        } else if (self.isAarch64() and self.isAarch64F128PairHfa(arg_ty)) {
            if (fp_left < 2) return self.fail("call_a64_hfa");
            fp_left -= 2;
            const src_ptr = try self.ensureMemPtr(ea.val, arg_ty);
            const flags = memFlagsForAlign(16, false);
            const v0 = try self.func.appendInst(self.gpa, self.cur_bb, .load, .v128, .{
                .load = .{ .ptr = src_ptr, .off = 0, .flags = flags },
            });
            const v1 = try self.func.appendInst(self.gpa, self.cur_bb, .load, .v128, .{
                .load = .{ .ptr = src_ptr, .off = 16, .flags = flags },
            });
            try reg_args.append(self.gpa, v0);
            try reg_args.append(self.gpa, v1);
            continue;
        } else if (self.isAarch64() and fn_info.cc == .auto and self.isSupportedMemType(arg_ty) and self.isAarch64Hfa(arg_ty, is_aapcs64_call) and self.a64AutoHfa(arg_ty) != null) {
            const hfa = self.a64AutoHfa(arg_ty).?;
            if (fp_left < hfa.count) return self.fail("call_a64_hfa");
            if (ea.val != .mem) return self.fail("call_a64_hfa");
            fp_left -= hfa.count;
            const src_ptr = try self.ensureMemPtr(ea.val, arg_ty);
            const flags = memFlagsForAlign(@min(arg_ty.abiAlignment(zcu).toByteUnits() orelse 1, hfa.elem_bytes), false);
            for (0..hfa.count) |i| {
                const off: i32 = @intCast(i * hfa.elem_bytes);
                const v: InstId = switch (hfa.base) {
                    .half => blk_h: {
                        const bits = try self.func.appendInst(self.gpa, self.cur_bb, .load, .i16, .{
                            .load = .{ .ptr = src_ptr, .off = off, .flags = flags },
                        });
                        break :blk_h try self.func.appendInst(self.gpa, self.cur_bb, .vsplat, .v128, .{
                            .vsplat = .{ .a = bits, .elem = .i16 },
                        });
                    },
                    .single => try self.func.appendInst(self.gpa, self.cur_bb, .load, .f32, .{
                        .load = .{ .ptr = src_ptr, .off = off, .flags = flags },
                    }),
                    .double, .vector64 => try self.func.appendInst(self.gpa, self.cur_bb, .load, .f64, .{
                        .load = .{ .ptr = src_ptr, .off = off, .flags = flags },
                    }),
                    .quad, .vector128 => try self.func.appendInst(self.gpa, self.cur_bb, .load, .v128, .{
                        .load = .{ .ptr = src_ptr, .off = off, .flags = flags },
                    }),
                };
                try reg_args.append(self.gpa, v);
            }
            continue;
        } else if (self.isAarch64() and self.isSupportedMemType(arg_ty) and arg_ty.abiSize(zcu) > self.target.ptrBytes() * 2) {
            // `CallAbiIterator.indirect`: copy >16B non-HFA aggregate into a temp slot and pass its pointer.
            const src_ptr = try self.ensureMemPtr(ea.val, arg_ty);
            const tmp_ptr = try self.allocSlotForType(arg_ty);
            const al = arg_ty.abiAlignment(zcu).toByteUnits() orelse 1;
            const flags = memFlagsForAlign(al, false);
            try self.emitCopyBytes(tmp_ptr, src_ptr, arg_ty.abiSize(zcu), flags, flags);
            if (gp_left >= 1) {
                gp_left -= 1;
                try reg_args.append(self.gpa, tmp_ptr);
                continue;
            }
            // No GP regs left: store the pointer into the next 8-byte stack argument slot.
            stack_off = std.mem.alignForward(u64, stack_off, 8);
            max_stack_align = @max(max_stack_align, 8);
            if (stack_off > std.math.maxInt(i32) - 64) return self.fail("call_stack_ovf");
            const dst_ptr = try self.func.appendInst(self.gpa, self.cur_bb, .call_arg_addr, .ptr, .{
                .param_index = @intCast(stack_off),
            });
            _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
                .store = .{ .ptr = dst_ptr, .val = tmp_ptr, .off = 0, .flags = memFlagsForAlign(8, false) },
            });
            stack_off = std.math.add(u64, stack_off, 8) catch return self.fail("call_stack_end_ovf");
            continue;
        } else if (self.isAarch64() and self.isSupportedMemType(arg_ty) and arg_ty.abiSize(zcu) > self.target.ptrBytes()) {
            const nat_align = arg_ty.abiAlignment(zcu).toByteUnits() orelse 1;
            if (nat_align == 16) try self.alignA64CallGpPair(&gp_left, &reg_args);
            if (gp_left >= 2) {
                gp_left -= 2;
                if (ea.val != .mem) return self.fail("call_a64_pair_val");
                const pair = try self.packMemToGpPair(ea.val.mem.ptr, arg_ty);
                try reg_args.append(self.gpa, pair.lo);
                try reg_args.append(self.gpa, pair.hi);
                continue;
            }
            if (gp_left == 1) {
                // Match upstream `Select.zig:12463` (`CallAbiIterator.integers`) on `.auto` calls:
                // part 0 (8B) goes in `x7`, part 1 (`hi_size = abi_size - 8`) goes at
                // `[sp + alignForward(nsaa, 8)]`, advancing `nsaa` by `hi_size`.
                // Keep C / `aarch64_aapcs*` fail-closed.
                if (fn_info.cc != .auto) return self.fail("call_a64_pair_split");
                if (ea.val != .mem) return self.fail("call_a64_pair_val");
                gp_left = 0;
                const src_ptr = ea.val.mem.ptr;
                const src_flags = memFlagsForAlign(nat_align, false);
                const lo = try self.func.appendInst(self.gpa, self.cur_bb, .load, .i64, .{
                    .load = .{ .ptr = src_ptr, .off = 0, .flags = src_flags },
                });
                try reg_args.append(self.gpa, lo);
                const hi_size = arg_ty.abiSize(zcu) - 8;
                stack_off = std.mem.alignForward(u64, stack_off, 8);
                max_stack_align = @max(max_stack_align, 8);
                if (stack_off > std.math.maxInt(i32) - 64) return self.fail("call_stack_ovf");
                const hi_dst = try self.func.appendInst(self.gpa, self.cur_bb, .call_arg_addr, .ptr, .{
                    .param_index = @intCast(stack_off),
                });
                const hi_src = try self.emitPtrAddConst(src_ptr, 8);
                try self.emitCopyBytes(hi_dst, hi_src, hi_size, memFlagsForAlign(8, false), subFlags(src_flags, 8));
                stack_off = std.math.add(u64, stack_off, hi_size) catch return self.fail("call_stack_end_ovf");
                continue;
            }
        } else if (is_sysv_call and self.classifySysVRegAgg(arg_ty, .arg) != null) {
            const sysv_cls = self.classifySysVRegAgg(arg_ty, .arg).?;
            const src_ptr = try self.ensureMemPtr(ea.val, arg_ty);
            const src_al = arg_ty.abiAlignment(zcu).toByteUnits() orelse 1;
            const param_align: u64 = @max(@as(u64, 8), src_al);
            if (!std.math.isPowerOfTwo(param_align) or param_align > 64) return self.fail("call_stack_align");
            const need_gp = sysv_cls.gpCount();
            const need_fp = sysv_cls.fpCount();
            // AMD64 SysV ABI §3.2.3: pass in registers ONLY when all required GP and SSE
            // registers are available; otherwise place the entire aggregate on the stack
            // (8B or 16B aligned to `max(8, abiAlignment)`) without decrementing GP/FP counts.
            if (gp_left >= need_gp and fp_left >= need_fp) {
                gp_left -= need_gp;
                fp_left -= need_fp;
                if (sysv_cls.isPureGp()) {
                    if (sysv_cls.hi == null) {
                        const packed_reg = try self.packMemToGpReg(src_ptr, arg_ty);
                        try reg_args.append(self.gpa, packed_reg);
                    } else {
                        const pair = try self.packMemToGpPair(src_ptr, arg_ty);
                        try reg_args.append(self.gpa, pair.lo);
                        try reg_args.append(self.gpa, pair.hi);
                    }
                } else {
                    const packed_arg = try self.packSysVRegAgg(src_ptr, arg_ty, sysv_cls);
                    try reg_args.append(self.gpa, packed_arg.v0);
                    if (packed_arg.v1) |v1| try reg_args.append(self.gpa, v1);
                }
                continue;
            }
            const slot_bytes: u64 = if (sysv_cls.hi != null) 16 else 8;
            stack_off = std.mem.alignForward(u64, stack_off, param_align);
            max_stack_align = @max(max_stack_align, param_align);
            if (stack_off > std.math.maxInt(i32) - 64) return self.fail("call_stack_ovf");
            const dst_ptr = try self.func.appendInst(self.gpa, self.cur_bb, .call_arg_addr, .ptr, .{
                .param_index = @intCast(stack_off),
            });
            try self.emitCopyBytes(dst_ptr, src_ptr, arg_ty.abiSize(zcu), memFlagsForAlign(param_align, false), memFlagsForAlign(src_al, false));
            stack_off = std.math.add(u64, stack_off, slot_bytes) catch return self.fail("call_stack_end_ovf");
            continue;
        } else if (is_sysv_call and self.isSysVMemoryAgg(arg_ty, .arg)) {
            // AMD64 SysV ABI §3.2.3: MEMORY-class aggregate (>16B or unaligned) goes
            // directly onto the stack aligned to `max(8, abiAlignment)` with size rounded
            // up to 8 bytes; GP/FP register counters stay unchanged.
            const src_ptr = try self.ensureMemPtr(ea.val, arg_ty);
            const src_al = arg_ty.abiAlignment(zcu).toByteUnits() orelse 1;
            const param_align: u64 = @max(@as(u64, 8), src_al);
            if (!std.math.isPowerOfTwo(param_align) or param_align > 64) return self.fail("call_stack_align");
            const abi_size = arg_ty.abiSize(zcu);
            const slot_bytes = std.mem.alignForward(u64, abi_size, 8);
            stack_off = std.mem.alignForward(u64, stack_off, param_align);
            max_stack_align = @max(max_stack_align, param_align);
            if (stack_off > std.math.maxInt(i32) - 64) return self.fail("call_stack_ovf");
            const dst_ptr = try self.func.appendInst(self.gpa, self.cur_bb, .call_arg_addr, .ptr, .{
                .param_index = @intCast(stack_off),
            });
            try self.emitCopyBytes(dst_ptr, src_ptr, abi_size, memFlagsForAlign(param_align, false), memFlagsForAlign(src_al, false));
            stack_off = std.math.add(u64, stack_off, slot_bytes) catch return self.fail("call_stack_end_ovf");
            continue;
        } else if (self.isSupportedMemType(arg_ty) and arg_ty.abiSize(zcu) <= self.target.ptrBytes()) {
            if (gp_left >= 1) {
                gp_left -= 1;
                if (ea.val != .mem) return self.fail("call_gp_agg_val");
                const packed_reg = try self.packMemToGpReg(ea.val.mem.ptr, arg_ty);
                try reg_args.append(self.gpa, packed_reg);
                continue;
            }
        }

        if (is_sysv_call) {
            // System V AMD64 ABI places every register-overflow scalar argument (GP or SSE,
            // fixed or variadic) in an 8-byte aligned 8-byte stack slot at `[rsp + stack_off]`.
            if (ea.val != .scalar) return self.fail("call_cc");
            const sty = self.mapScalarType(arg_ty) orelse return self.fail("call_cc");
            if (sty.isVector() or sty == .void or sty == .i128) return self.fail("call_cc");
            stack_off = std.mem.alignForward(u64, stack_off, 8);
            max_stack_align = @max(max_stack_align, 8);
            if (stack_off > std.math.maxInt(i32) - 64) return self.fail("call_stack_ovf");
            const dst_ptr = try self.func.appendInst(self.gpa, self.cur_bb, .call_arg_addr, .ptr, .{
                .param_index = @intCast(stack_off),
            });
            const store_val: InstId = if (sty == .f32)
                if (ea.is_sysv_vararg)
                    try self.func.appendInst(self.gpa, self.cur_bb, .float_cast, .f64, .{ .un = .{ .a = ea.val.scalar } })
                else
                    ea.val.scalar
            else if (sty == .f64 or sty == .ptr)
                ea.val.scalar
            else if (sty == .i64)
                try self.canonOddIfNeeded(ea.val.scalar, arg_ty, sty)
            else blk_ext: {
                const canon = try self.canonOddIfNeeded(ea.val.scalar, arg_ty, sty);
                break :blk_ext try self.func.appendInst(self.gpa, self.cur_bb, if (self.isSignedIntType(arg_ty)) .sext else .zext, .i64, .{
                    .un = .{ .a = canon },
                });
            };
            const store_align: u64 = if (self.func.instConst(store_val).ty == .f32) 4 else 8;
            _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
                .store = .{ .ptr = dst_ptr, .val = store_val, .off = 0, .flags = memFlagsForAlign(store_align, false) },
            });
            stack_off = std.math.add(u64, stack_off, 8) catch return self.fail("call_stack_end_ovf");
            continue;
        }
        if (fn_info.cc == .aarch64_aapcs_darwin and arg_ty.abiSize(zcu) < 8) return self.fail("call_a64_darwin_stack");
        // Stack-passed argument (large aggregate, u128, or reg overflow)!
        const natural_align: u64 = arg_ty.abiAlignment(zcu).toByteUnits() orelse 1;
        const param_align: u64 = if (self.isAarch64()) @max(natural_align, 8) else natural_align;
        if (param_align == 0 or param_align > 64 or !std.math.isPowerOfTwo(param_align)) {
            return self.fail("call_stack_align");
        }
        stack_off = std.mem.alignForward(u64, stack_off, param_align);
        max_stack_align = @max(max_stack_align, param_align);
        if (stack_off > std.math.maxInt(i32) - 64) return self.fail("call_stack_ovf");
        const dst_ptr = try self.func.appendInst(self.gpa, self.cur_bb, .call_arg_addr, .ptr, .{
            .param_index = @intCast(stack_off),
        });
        try self.emitStoreVal(dst_ptr, 0, arg_ty, ea.val, memFlagsForAlign(param_align, false), false);
        stack_off = std.math.add(u64, stack_off, arg_ty.abiSize(zcu)) catch return self.fail("call_stack_end_ovf");
    }

    if (stack_off > 0) {
        if (stack_off > 65536) return self.fail("call_stack_huge");
        self.func.call_stack_bytes = @max(self.func.call_stack_bytes, @as(u32, @intCast(stack_off)));
        self.func.call_stack_align = @max(self.func.call_stack_align, @as(u16, @intCast(max_stack_align)));
    }

    const call_ret_sty: ScalarType = switch (ret_abi) {
        .none => .void,
        .scalar => if (self.isA64F16(ret_ty) or self.isA64F128(ret_ty))
            .v128
        else if (is_darwin_sub32_ret)
            .i32
        else
            self.mapScalarType(ret_ty) orelse return self.fail("call_ret_scalar"),
        .slice => .ptr,
        .gp_agg => intTyForBytes(ret_ty.abiSize(zcu)) orelse return self.fail("call_ret_gp_agg"),
        .gp_pair => .i64,
        .fp_single => (self.a64HfaRetInfo(ret_ty, is_aapcs64_call) orelse return self.fail("call_ret_fp_single")).sty,
        .fp_pair => (self.a64HfaRetInfo(ret_ty, is_aapcs64_call) orelse return self.fail("call_ret_fp_pair")).sty,
        .sysv_sse_agg => blk_sret: {
            const cls = self.classifySysVRegAgg(ret_ty, .ret) orelse return self.fail("call_ret_sysv_sse");
            break :blk_sret cls.loScalarType(ret_ty.abiSize(zcu)) orelse return self.fail("call_ret_sysv_sse");
        },
        .sret => if (is_a64_sret_call) .void else .ptr,
    };

    const cc_u8: u8 = @intCast(@backingInt(fn_info.cc));
    // Under x86_64 SysV varargs ABI, `%al` carries the exact count (`0..8`) of SSE
    // register arguments passed in `xmm0..xmm7` (never counting stack-spilled floats).
    const sysv_varargs_fp_count: ir.SysVVarArgsFpCount = if (is_sysv_varargs)
        ir.SysVVarArgsFpCount.fromCount(@intCast(8 - fp_left))
    else
        .none;
    const call_tag = self.air.instructions.items(.tag)[@backingInt(inst)];
    const is_self_call = self.allow_self_tre and
        direct_nav != null and direct_nav.? == self.owner_nav and
        call_tag != .call_never_tail and
        !fn_info.is_var_args and
        ret_abi != .sret and
        stack_off == (if (is_win64_call) @as(u64, 32) else 0);
    const call_id = if (direct_nav) |nav| blk: {
        const cid = try self.func.addCall(self.gpa, self.cur_bb, call_ret_sty, .nav, @backingInt(nav), cc_u8, reg_args.items);
        self.func.instPtr(cid).data.call.nocapture_mask = ssa_nc_mask;
        self.func.instPtr(cid).data.call.flags = .{
            .is_std_eql_bytes = is_std_eql_bytes,
            .is_a64_sret = is_a64_sret_call,
            .is_self_call = is_self_call,
        };
        self.func.instPtr(cid).data.call.sysv_varargs_fp_count = sysv_varargs_fp_count;
        break :blk cid;
    } else blk: {
        const range = try self.func.addInstList(self.gpa, reg_args.items);
        break :blk try self.func.appendInst(self.gpa, self.cur_bb, .call_indirect, call_ret_sty, .{
            .call = .{
                .sym_kind = .nav,
                .sym_id = 0,
                .args = range,
                .cc = cc_u8,
                .flags = .{ .is_a64_sret = is_a64_sret_call },
                .sysv_varargs_fp_count = sysv_varargs_fp_count,
            },
        });
    };

    const bi = @backingInt(inst);
    switch (ret_abi) {
        .none => self.vals[bi] = .void,
        .scalar => if (self.isA64F16(ret_ty)) {
            const h0 = try self.func.appendInst(self.gpa, self.cur_bb, .vextract, .i16, .{
                .vextract = .{ .a = call_id, .elem = .i16, .lane = 0 },
            });
            self.vals[bi] = .{ .scalar = h0 };
        } else if (self.isA64F128(ret_ty)) {
            const lo = try self.func.appendInst(self.gpa, self.cur_bb, .vextract, .i64, .{
                .vextract = .{ .a = call_id, .elem = .i64, .lane = 0 },
            });
            const hi = try self.func.appendInst(self.gpa, self.cur_bb, .vextract, .i64, .{
                .vextract = .{ .a = call_id, .elem = .i64, .lane = 1 },
            });
            self.vals[bi] = .{ .pair128 = .{ .lo = lo, .hi = hi } };
        } else if (is_darwin_sub32_ret) {
            const nat_sty = self.mapScalarType(ret_ty) orelse return self.fail("call_ret_scalar");
            const v = if (nat_sty != .i32)
                try self.func.appendInst(self.gpa, self.cur_bb, .trunc, nat_sty, .{ .un = .{ .a = call_id } })
            else
                call_id;
            self.vals[bi] = .{ .scalar = try self.canonOddIfNeeded(v, ret_ty, nat_sty) };
        } else {
            self.vals[bi] = .{ .scalar = call_id };
        },
        .slice => {
            const len_id = try self.func.appendInst(self.gpa, self.cur_bb, .call_ret2, self.ptrIntTy(), .{
                .un = .{ .a = call_id },
            });
            self.vals[bi] = .{ .slice = .{ .ptr = call_id, .len = len_id } };
        },
        .gp_agg => {
            self.vals[bi] = try self.unpackGpRegToMem(call_id, ret_ty);
        },
        .gp_pair => {
            const hi_id = try self.func.appendInst(self.gpa, self.cur_bb, .call_ret2, .i64, .{
                .un = .{ .a = call_id },
            });
            if (self.is128Int(ret_ty) or self.isA64F80(ret_ty)) {
                const hi = if (self.pairIntBits(ret_ty)) |pbits|
                    try self.canonPairHi(hi_id, pbits, self.isSignedIntType(ret_ty))
                else
                    hi_id;
                self.vals[bi] = .{ .pair128 = .{ .lo = call_id, .hi = hi } };
            } else {
                self.vals[bi] = try self.unpackGpPairToMem(call_id, hi_id, ret_ty);
            }
        },
        .fp_single => {
            const hs = self.a64HfaRetInfo(ret_ty, is_aapcs64_call) orelse return self.fail("call_ret_fp_single");
            const slot = try self.allocSlotForType(ret_ty);
            const flags = memFlagsForAlign(@min(ret_ty.abiAlignment(zcu).toByteUnits() orelse 1, @as(u64, @intCast(hs.elem_bytes))), false);
            if (hs.elem_bytes == 2) {
                const h0 = try self.func.appendInst(self.gpa, self.cur_bb, .vextract, .i16, .{
                    .vextract = .{ .a = call_id, .elem = .i16, .lane = 0 },
                });
                _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
                    .store = .{ .ptr = slot, .val = h0, .off = 0, .flags = flags },
                });
            } else {
                _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
                    .store = .{ .ptr = slot, .val = call_id, .off = 0, .flags = flags },
                });
            }
            self.vals[bi] = .{ .mem = .{ .ptr = slot, .ty = ret_ty } };
        },
        .fp_pair => {
            const hp = self.a64HfaRetInfo(ret_ty, is_aapcs64_call) orelse return self.fail("call_ret_fp_pair");
            const v1_id = try self.func.appendInst(self.gpa, self.cur_bb, .call_ret2, hp.sty, .{
                .un = .{ .a = call_id },
            });
            const slot = try self.allocSlotForType(ret_ty);
            const flags = memFlagsForAlign(@min(ret_ty.abiAlignment(zcu).toByteUnits() orelse 1, @as(u64, @intCast(hp.elem_bytes))), false);
            if (hp.elem_bytes == 2) {
                const h0 = try self.func.appendInst(self.gpa, self.cur_bb, .vextract, .i16, .{
                    .vextract = .{ .a = call_id, .elem = .i16, .lane = 0 },
                });
                const h1 = try self.func.appendInst(self.gpa, self.cur_bb, .vextract, .i16, .{
                    .vextract = .{ .a = v1_id, .elem = .i16, .lane = 0 },
                });
                _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
                    .store = .{ .ptr = slot, .val = h0, .off = 0, .flags = flags },
                });
                _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
                    .store = .{ .ptr = slot, .val = h1, .off = 2, .flags = flags },
                });
            } else {
                _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
                    .store = .{ .ptr = slot, .val = call_id, .off = 0, .flags = flags },
                });
                _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
                    .store = .{ .ptr = slot, .val = v1_id, .off = hp.elem_bytes, .flags = flags },
                });
            }
            self.vals[bi] = .{ .mem = .{ .ptr = slot, .ty = ret_ty } };
        },
        .sysv_sse_agg => {
            const cls = self.classifySysVRegAgg(ret_ty, .ret) orelse return self.fail("call_ret_sysv_sse");
            const v1_opt: ?InstId = if (cls.hi != null) blk_hi: {
                const hi_sty = cls.hiScalarType(ret_ty.abiSize(zcu)) orelse return self.fail("call_ret_sysv_sse");
                break :blk_hi try self.func.appendInst(self.gpa, self.cur_bb, .call_ret2, hi_sty, .{
                    .un = .{ .a = call_id },
                });
            } else null;
            self.vals[bi] = try self.unpackSysVRegAggToMem(call_id, v1_opt, ret_ty, cls);
        },
        .sret => {
            if (self.is128Int(ret_ty)) {
                self.vals[bi] = try self.emitLoadVal(sret_slot_ptr, 0, ret_ty, memFlagsForAlign(16, false));
            } else {
                self.vals[bi] = .{ .mem = .{ .ptr = sret_slot_ptr, .ty = ret_ty } };
            }
        },
    }

    if (ret_ty.isNoReturn(zcu)) {
        _ = try self.func.appendInst(self.gpa, self.cur_bb, .unreach, .void, .{ .none = {} });
        self.terminated = true;
    }
}
