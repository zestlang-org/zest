//! Target-independent lowering from Zig AIR (post-legalize) to ZestSSA IR.
//!
//! M7 full coverage:
//! - Scalars (bool/u1, unsigned u2..u64, signed i8/i16/i32/i64, f32/f64, enums, error sets,
//!   pointers, ptr-like optionals, optional error sets, packed structs/unions <= 64b)
//! - Slices (`[]T` and `?[]T`) lowered directly to scalar `(ptr, len)` SSA pairs
//! - 128-bit integers (`u128`/`i128`) lowered to `(lo: i64, hi: i64)` SSA pairs (with 1-inst `mul_hi_u`)
//! - Aggregates (structs, tuples, non-packed tagged/bare/extern unions, arrays, non-ptr optionals,
//!   non-void error unions) lowered to memory slots (`.mem`), automatically scalarized by M5 SROA+mem2reg
//! - Full `.auto` (`zigcc`) ABI: `sret`, register-pair slices, `<= 8B` GP reg aggregates,
//!   incoming/outgoing stack args (`arg_addr`/`call_arg_addr`), `call_indirect`, `call_ret2`,
//!   `ret_ptr`, `ret_load`, and `any_error_tracing` (`r9` preservation)
//! - Structured control flow (`block`, `loop`, `br`, `repeat`, `cond_br`, `switch_br` incl. signed ranges,
//!   `loop_switch_br`/`switch_dispatch`, `try`/`try_cold`/`try_ptr`/`try_ptr_cold`, `dbg_inline_block`,
//!   `ret`, `ret_safe`, `ret_load`, `trap`, `unreach`)
//! - UAV & recursive constant pointers, `aggregate_init`, `union_init`, `set_union_tag`, `get_union_tag`,
//!   `agg_field_val`, `memcpy`, `memset`/`memset_safe`, `select`, overflow/saturating arithmetic
//!
//! Any remaining unsupported AIR tag or type returns `error.Unsupported` cleanly so the caller
//! falls back per-function to the existing backend with zero side effects.
//!
//! Delegates ABI/call lowering (`lower_air/abi.zig`), constant/aggregate lowering
//! (`lower_air/const_agg.zig`), cast/arithmetic/soft-float lowering (`lower_air/arith.zig`),
//! and inline-asm/GPU intrinsic lowering (`lower_air/asm_accel.zig`) via `LowerCtx` aliases.

const std = @import("std");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;

const Air = @import("../Air.zig");
const InternPool = @import("../InternPool.zig");
const Type = @import("../Type.zig");
const Value = @import("../Value.zig");
const Zcu = @import("../Zcu.zig");
const zest_inline = @import("../zest_opt/inline.zig");
const codegen = @import("../codegen.zig");

const ir = @import("ir.zig");
const abi = @import("lower_air/abi.zig");
const const_agg = @import("lower_air/const_agg.zig");
const arith = @import("lower_air/arith.zig");
const asm_accel = @import("lower_air/asm_accel.zig");
const Func = ir.Func;
const InstId = ir.InstId;
const BlockId = ir.BlockId;
const SlotId = ir.SlotId;
const ScalarType = ir.ScalarType;
const TargetConfig = ir.TargetConfig;
const ICmpCond = ir.ICmpCond;
const FCmpCond = ir.FCmpCond;
const MemFlags = ir.MemFlags;

pub const LowerError = error{
    Unsupported,
} || Allocator.Error;

pub const LowerOptions = struct {
    any_error_tracing: bool = false,
    has_avx2: bool = false,
    /// When true, lowers a `spirv64-vulkan` `callconv(.spirv_kernel)` entry point:
    /// permits `.global`/`.physical_storage_buffer` pointers, tracks `.push_constant`
    /// struct byte offsets as `gpu_push_const`, and lowers GPU work-item builtins and `.exp`.
    is_spirv_kernel: bool = false,
    why_out: ?*?[]const u8 = null,
};

pub const LoweredVal = union(enum) {
    none,
    void,
    scalar: InstId,
    slice: struct { ptr: InstId, len: InstId },
    pair128: struct { lo: InstId, hi: InstId },
    mem: struct { ptr: InstId, ty: Type },
    /// Lane-mask SIMD vector for `@Vector(N, bool)` produced by `cmp_vector`.
    /// Each lane of width `elem` in `mask` is all-1s (`true`) or all-0s (`false`),
    /// logically negated when `inverted == true` so `a != b` needs zero extra ops
    /// beyond `vcmp(.eq)`. Never stored directly as a bit-packed bool vector.
    vec_mask: struct {
        mask: InstId,
        sty: ScalarType,
        elem: ir.VecElem,
        len: u32,
        inverted: bool,
    },
    /// Bit-packed `@Vector(N, bool)` or `@Vector(N, u1)` (`1 <= N <= 64`) stored in the low
    /// `len` bits of an `.i64` SSA value (upper bits `len..64` guaranteed zero).
    vec_bits: struct {
        bits: InstId,
        len: u8,
    },
    /// Pointer into the SPIR-V `push_constant` root block at a statically known byte offset.
    /// Materialized directly as `gpu_push_const(byte_off)` on `.load` so no dummy pointer SSA
    /// value enters ZestSSA (preserving `.grid_uniform` provenance and clean GVN/LICM).
    push_const_ptr: u32,
    /// Pointer into a SPIR-V `Workgroup` (`addrspace(.shared)`) array slot.
    /// Preserves `gpu_shared_ptr` provenance across `ptr_cast`/`ptr_elem_ptr`/`ptr_add` so
    /// loads and stores always tag `flags.addr_space = .shared` and emit `OpAccessChain`.
    shared_ptr: struct {
        slot: ir.SlotId,
        ptr: InstId,
    },
};

pub const BlockTarget = struct {
    cont_bb: BlockId,
    result_kind: ResultKind,
    result_val: LoweredVal,
    result_ty: Type,
    has_incoming: bool = false,
};

pub const ResultKind = enum {
    void,
    scalar,
    slice,
    pair128,
    mem,
    vec_mask,
    vec_bits,
};

pub const RetAbi = enum {
    none,
    scalar,
    slice,
    /// Non-scalar aggregate with `abiSize <= 8` passed in 1 GP reg (`rax` / `x0`).
    gp_agg,
    /// AArch64 AAPCS64 `.auto` `double_integer` (128-bit int or 9..16B non-HFA aggregate)
    /// returned in two GP regs (`x0:x1`).
    gp_pair,
    /// AArch64 `.auto` 1-element HFA/HVA (e.g. `crypto.aes.armcrypto.Block` or `BlockVec(1)`)
    /// returned in a single FP/SIMD register (`v0`).
    fp_single,
    /// AArch64 2-element HFA/HVA (e.g. `Complex(f128)`, `Modf(f64)`, `BlockVec(2)`)
    /// returned in two consecutive FP/SIMD registers (`v0, v1`).
    fp_pair,
    /// x86_64 System V AMD64 C-ABI `<= 16B` register aggregate with at least one SSE
    /// eightbyte: single SSE (`xmm0`), two SSE (`xmm0, xmm1`), or mixed (`rax, xmm0` / `xmm0, rax`).
    sysv_sse_agg,
    /// Non-slice GP-class type with `abiSize > 8` (or `> 16` on AArch64) returned via
    /// hidden `sret_ptr` (`param_gpr[0]` on x86_64, `x8` on AArch64).
    sret,
};

pub const LowerCtx = struct {
    gpa: Allocator,
    pt: Zcu.PerThread,
    zcu: *Zcu,
    ip: *const InternPool,
    air: *const Air,
    func: *Func,
    target: TargetConfig,
    any_error_tracing: bool,
    has_avx2: bool,
    /// True iff lowering a `spirv64-vulkan` compute kernel (`callconv(.spirv_kernel)`).
    is_spirv_kernel: bool = false,
    /// Single `addrspace(.push_constant)` extern nav permitted per SPIR-V kernel; any second
    /// distinct nav is rejected so two push-constant blocks can never alias to byte offset 0.
    push_const_nav: ?InternPool.Nav.Index = null,
    /// Maps each `addrspace(.shared)` global array nav to its deduplicated `GpuSharedSlot` index
    /// so repeated references (direct, constant-indexed, dynamic-indexed) alias one SPIR-V `Variable`.
    shared_nav_slots: std.AutoHashMapUnmanaged(InternPool.Nav.Index, ir.SlotId) = .empty,
    /// True iff the current function uses `.aarch64_aapcs_darwin` C calling convention.
    is_darwin_aapcs64: bool = false,
    /// True iff the owning module is compiled in `.debug` or `.safe` mode (for backend-side
    /// safety checks when `Sema` did not emit them, e.g. non-exhaustive `@tagName` on AArch64).
    is_safe_mode: bool = false,
    /// Owning `Nav` of the function being lowered (for direct self-call detection).
    owner_nav: InternPool.Nav.Index,
    /// True iff direct self-calls in this function may be marked `is_self_call` for
    /// SSA self-tail-recursion elimination (disabled for interposable/weak exports,
    /// incremental/partial-flush C-ABI exports, SPIR-V kernels, and error return tracing).
    allow_self_tre: bool = false,
    why_out: ?*?[]const u8,

    /// Lowered value for each `Air.Inst.Index`.
    vals: []LoweredVal,
    /// Per-AIR-instruction hint set when a `.load` result feeds `.array_to_vector` or
    /// `.bit_cast`, telling `emitLoadValOpts` to copy via wide chunks (`emitCopyBytes`)
    /// so `mem2reg` promotes `[4/8/16/32]u8` and vector-sized array loads without stack traffic.
    prefer_wide_load: []bool,
    /// Active AIR `.block`/`.dbg_inline_block` -> continuation `BlockId` + result.
    blocks: std.AutoHashMapUnmanaged(Air.Inst.Index, BlockTarget) = .empty,
    /// Active AIR `.loop` -> loop header `BlockId`.
    loops: std.AutoHashMapUnmanaged(Air.Inst.Index, BlockId) = .empty,
    /// Active AIR `.loop_switch_br` -> header `BlockId` (with 1 discriminant block param).
    loop_switches: std.AutoHashMapUnmanaged(Air.Inst.Index, BlockId) = .empty,

    /// Return ABI metadata for the current function.
    fn_ret_ty: Type,
    fn_ret_abi: RetAbi,
    sret_ptr: InstId = .none,

    /// Running ABI counters for incoming `.arg` instructions.
    arg_gp_left: usize,
    arg_fp_left: usize,
    /// Positional slot index (`0..3` in registers, `4+` on stack) for `.win64` incoming args.
    win64_arg_slot: usize = 0,
    arg_stack_off: u32 = 0,

    cur_bb: BlockId,
    terminated: bool = false,

    pub fn deinit(self: *LowerCtx) void {
        self.gpa.free(self.vals);
        self.gpa.free(self.prefer_wide_load);
        self.blocks.deinit(self.gpa);
        self.loops.deinit(self.gpa);
        self.loop_switches.deinit(self.gpa);
        self.shared_nav_slots.deinit(self.gpa);
    }

    pub fn fail(self: *const LowerCtx, reason: []const u8) LowerError {
        if (self.why_out) |out| {
            if (out.* == null) out.* = reason;
        }
        return error.Unsupported;
    }

    pub fn ptrIntTy(self: *const LowerCtx) ScalarType {
        return self.target.ptrIntType();
    }

    pub fn errIntTy(self: *const LowerCtx) ?ScalarType {
        const bits = Type.anyerror.intInfo(self.zcu).bits;
        return switch (bits) {
            8 => .i8,
            16 => .i16,
            32 => .i32,
            64 => .i64,
            else => null,
        };
    }

    pub fn intTyForBytes(n: u64) ?ScalarType {
        return switch (n) {
            1 => .i8,
            2 => .i16,
            3, 4 => .i32,
            5, 6, 7, 8 => .i64,
            else => null,
        };
    }

    pub fn exactIntTyForBytes(n: u64) ?ScalarType {
        return switch (n) {
            1 => .i8,
            2 => .i16,
            4 => .i32,
            8 => .i64,
            else => null,
        };
    }

    /// Returns true iff `ty` is a non-slice, non-packed pointer in the `push_constant` address space.
    pub fn isPushConstPtr(self: *const LowerCtx, ty: Type) bool {
        const zcu = self.zcu;
        if (ty.zigTypeTag(zcu) != .pointer) return false;
        const info = ty.ptrInfo(zcu);
        return info.flags.size != .slice and
            info.packed_offset.host_size == 0 and
            info.flags.vector_index == .none and
            info.flags.address_space == .push_constant;
    }

    /// Returns true iff `ty` is a non-slice, non-packed pointer in the `shared` (Workgroup) address space.
    pub fn isSharedPtr(self: *const LowerCtx, ty: Type) bool {
        const zcu = self.zcu;
        if (ty.zigTypeTag(zcu) != .pointer) return false;
        const info = ty.ptrInfo(zcu);
        return info.flags.size != .slice and
            info.packed_offset.host_size == 0 and
            info.flags.vector_index == .none and
            info.flags.address_space == .shared;
    }

    /// Returns the underlying scalar element byte size for a `shared` pointer target
    /// (unwrapping single-level arrays), or `null` if unsupported in `Workgroup` memory.
    pub fn sharedScalarByteSize(self: *const LowerCtx, ptr_ty: Type) ?u64 {
        const zcu = self.zcu;
        if (!self.isSharedPtr(ptr_ty)) return null;
        var elem_ty = ptr_ty.childType(zcu);
        if (elem_ty.zigTypeTag(zcu) == .array) {
            elem_ty = elem_ty.childType(zcu);
        }
        const sty = self.mapScalarType(elem_ty) orelse return null;
        return switch (sty) {
            .i8, .i16, .i32, .i64, .f32, .f64 => sty.byteSize(self.target),
            else => null,
        };
    }

    /// Returns true iff `ty` is a GPU global-memory pointer (`.global` or `.physical_storage_buffer`)
    /// valid when lowering a `spirv64-vulkan` compute kernel.
    pub fn isGlobalGpuPtr(self: *const LowerCtx, ty: Type) bool {
        if (!self.is_spirv_kernel) return false;
        const zcu = self.zcu;
        if (ty.zigTypeTag(zcu) != .pointer) return false;
        const info = ty.ptrInfo(zcu);
        return info.flags.size != .slice and
            info.packed_offset.host_size == 0 and
            info.flags.vector_index == .none and
            (info.flags.address_space == .global or info.flags.address_space == .physical_storage_buffer);
    }

    pub fn isSupportedScalarPtr(self: *const LowerCtx, ty: Type) bool {
        const zcu = self.zcu;
        if (ty.zigTypeTag(zcu) != .pointer) return false;
        const info = ty.ptrInfo(zcu);
        const as_ok = info.flags.address_space == .generic or
            (self.is_spirv_kernel and (info.flags.address_space == .global or info.flags.address_space == .physical_storage_buffer));
        return info.flags.size != .slice and
            info.packed_offset.host_size == 0 and
            info.flags.vector_index == .none and
            as_ok;
    }

    pub fn isSupportedPackedPtr(self: *const LowerCtx, ty: Type) bool {
        const zcu = self.zcu;
        if (ty.zigTypeTag(zcu) != .pointer) return false;
        const info = ty.ptrInfo(zcu);
        if (info.flags.size == .slice or info.flags.vector_index != .none or info.flags.address_space != .generic) {
            return false;
        }
        return switch (info.packed_offset.host_size) {
            1, 2, 4, 8 => true,
            3, 5, 6, 7, 9...16 => self.zcu.getTarget().cpu.arch.endian() == .little and !ty.isVolatilePtr(zcu),
            else => false,
        };
    }

    pub fn isZeroBitOffsetPackedPtr(self: *const LowerCtx, ty: Type) bool {
        if (!self.isSupportedPackedPtr(ty)) return false;
        return ty.ptrInfo(self.zcu).packed_offset.bit_offset == 0;
    }

    /// Returns true iff `ty` is a compile-time-indexed vector element pointer produced by
    /// `elemPtrVector` (`info.flags.vector_index != .none`, where `packed_offset.host_size`
    /// stores the vector length and `bit_offset == 0`). Accepts byte-aligned scalar elements
    /// and little-endian bit-packed odd-width unsigned integer vectors fitting in `<= 64` bits.
    pub fn isVectorElemPtr(self: *const LowerCtx, ty: Type) bool {
        const zcu = self.zcu;
        if (ty.zigTypeTag(zcu) != .pointer) return false;
        const info = ty.ptrInfo(zcu);
        if (info.flags.size != .one or info.flags.vector_index == .none or info.flags.address_space != .generic) {
            return false;
        }
        if (info.packed_offset.bit_offset != 0) return false;
        const elem_idx: u64 = @backingInt(info.flags.vector_index);
        if (elem_idx >= info.packed_offset.host_size) return false;
        const elem_ty = ty.childType(zcu);
        const elem_sty = self.mapScalarType(elem_ty) orelse return false;
        if (elem_sty == .void or elem_sty.isVector() or elem_sty == .i128) return false;
        const abi_bytes = elem_ty.abiSize(zcu);
        if (abi_bytes == 0) return false;
        if (abi_bytes * 8 == elem_ty.bitSize(zcu)) {
            return std.math.cast(i32, elem_idx * abi_bytes) != null;
        }
        // Little-endian bit-packed vector (`bool`/`u1` or odd-width unsigned int such as `@Vector(3, u10)`).
        const elem_bits = self.packedVecElemBits(elem_ty) orelse return false;
        const total_bits = @as(u64, info.packed_offset.host_size) * elem_bits;
        return packedStoreStyForBits(total_bits) != null;
    }

    /// Returns the lane bit width for a little-endian bit-packed vector element
    /// (`bool`/`u1` -> 1, or odd-width unsigned int `u2..u63` -> `bits`).
    pub fn packedVecElemBits(self: *const LowerCtx, elem_ty: Type) ?u16 {
        if (self.target.endian != .little) return null;
        if (elem_ty.zigTypeTag(self.zcu) == .bool) return 1;
        if (elem_ty.zigTypeTag(self.zcu) == .int) {
            const info = elem_ty.intInfo(self.zcu);
            if (info.signedness == .unsigned and info.bits == 1) return 1;
        }
        return self.oddUnsignedBits(elem_ty);
    }

    pub fn packedStoreStyForBits(total_bits: u64) ?ScalarType {
        if (total_bits == 0 or total_bits > 64) return null;
        if (total_bits <= 8) return .i8;
        if (total_bits <= 16) return .i16;
        if (total_bits <= 32) return .i32;
        return .i64;
    }

    /// Maximum single stack allocation / memory-value size allowed during AIR lowering.
    /// AArch64 `frame_layout.zig` supports up to 16 MiB frames; keep an 8 MiB per-slot ceiling
    /// there while preserving x86_64's 256 KiB ceiling.
    pub fn maxStackAllocSize(self: *const LowerCtx) u64 {
        return if (self.isAarch64()) 8 * 1024 * 1024 else 262144;
    }

    /// Returns true iff `ty` is a little-endian byte-aligned wide integer (`> 128` bits,
    /// multiple of 64 bits, e.g. `u256`, `u384`, `u512`) lowered as a `.mem` array of 64-bit limbs.
    pub fn isWideMemInt(self: *const LowerCtx, ty: Type) bool {
        const zcu = self.zcu;
        if (self.target.endian != .little) return false;
        if (ty.zigTypeTag(zcu) != .int) return false;
        const bits = ty.intInfo(zcu).bits;
        if (bits <= 128 or bits % 64 != 0) return false;
        const bytes: u64 = @as(u64, bits) / 8;
        return bytes == ty.abiSize(zcu) and bytes <= self.maxStackAllocSize();
    }

    /// Returns vector length `1..64` iff `ty` is `@Vector(N, bool)` or `@Vector(N, u1)`.
    pub fn isBoolOrU1Vec(self: *const LowerCtx, ty: Type) ?u8 {
        const zcu = self.zcu;
        if (ty.zigTypeTag(zcu) != .vector) return null;
        const len = ty.vectorLen(zcu);
        if (len == 0 or len > 64) return null;
        const child = ty.childType(zcu);
        const ok = switch (child.zigTypeTag(zcu)) {
            .bool => true,
            .int => child.intInfo(zcu).signedness == .unsigned and child.intInfo(zcu).bits == 1,
            else => false,
        };
        return if (ok) @intCast(len) else null;
    }

    pub fn vecBitsMask(len: u8) u64 {
        return if (len == 64) std.math.maxInt(u64) else (@as(u64, 1) << @intCast(len)) - 1;
    }

    /// Returns layout info for a little-endian bit-packed odd-width unsigned integer vector
    /// fitting in `<= 64` total bits (e.g. `@Vector(3, u10)` in `http.Client.parseInt3`).
    pub fn packedIntVecInfo(self: *const LowerCtx, ty: Type) ?struct {
        len: usize,
        elem_ty: Type,
        elem_sty: ScalarType,
        elem_bits: u16,
        store_sty: ScalarType,
    } {
        const zcu = self.zcu;
        if (self.target.endian != .little) return null;
        if (ty.zigTypeTag(zcu) != .vector) return null;
        if (self.mapVectorType(ty) != null) return null;
        const len: usize = @intCast(ty.vectorLen(zcu));
        if (len == 0 or len > 64) return null;
        const elem_ty = ty.childType(zcu);
        const ob = self.oddUnsignedBits(elem_ty) orelse return null;
        const elem_sty = self.mapScalarType(elem_ty) orelse return null;
        if (!elem_sty.isInt() or elem_sty == .i1) return null;
        const total_bits: u64 = @as(u64, len) * ob;
        const store_sty = packedStoreStyForBits(total_bits) orelse return null;
        if (ty.abiSize(zcu) != store_sty.byteSize(self.target)) return null;
        return .{
            .len = len,
            .elem_ty = elem_ty,
            .elem_sty = elem_sty,
            .elem_bits = ob,
            .store_sty = store_sty,
        };
    }

    /// Returns layout info for x86_64 `+avx2` sub-128-bit byte-lane unsigned shift-count
    /// vectors (`@Vector(4/8, u5)` and `@Vector(2/4, u6)`), which Zig stores in memory as
    /// 1 byte per lane zero-padded to 16 bytes (`abiSize == 16`).
    pub fn shiftCountVecInfo(self: *const LowerCtx, ty: Type) ?struct {
        len: usize,
        elem_bits: u16,
    } {
        const zcu = self.zcu;
        if (self.target.endian != .little) return null;
        if (zcu.getTarget().cpu.arch != .x86_64 or self.is_spirv_kernel or !self.has_avx2) return null;
        if (ty.zigTypeTag(zcu) != .vector) return null;
        if (self.mapVectorType(ty) != null) return null;
        const len: usize = @intCast(ty.vectorLen(zcu));
        if (len != 2 and len != 4 and len != 8) return null;
        const elem_ty = ty.childType(zcu);
        const ob = self.oddUnsignedBits(elem_ty) orelse return null;
        if (ob != 5 and ob != 6) return null;
        if (elem_ty.abiSize(zcu) != 1 or ty.abiSize(zcu) != 16) return null;
        return .{ .len = len, .elem_bits = ob };
    }

    pub fn isScalarPtrLike(self: *const LowerCtx, ty: Type) bool {
        return self.isSupportedScalarPtr(ty) or self.isSupportedPtrLikeOptional(ty) or self.isZeroBitOffsetPackedPtr(ty);
    }

    /// Maps a Zig `@Vector` type to a single native SSA vector register type (`.v128`, or `.v256`
    /// only when the target supports 256-bit SIMD via `self.has_avx2`). On targets without 256-bit
    /// vectors (such as AArch64 NEON or x86_64 without AVX2), 32-byte vectors return `null` so
    /// they route through `wideIntVecInfo` (`.mem` slot + 16-byte `.v128` chunks) rather than
    /// emitting `.v256` instructions that backend isel must reject.
    pub fn mapVectorType(self: *const LowerCtx, ty: Type) ?struct { sty: ScalarType, elem: ir.VecElem } {
        const zcu = self.zcu;
        if (ty.zigTypeTag(zcu) != .vector) return null;
        const len = ty.vectorLen(zcu);
        if (len == 0) return null;
        const elem_ty = ty.childType(zcu);
        const elem: ir.VecElem = switch (elem_ty.zigTypeTag(zcu)) {
            .int => switch (elem_ty.intInfo(zcu).bits) {
                8 => .i8,
                16 => .i16,
                32 => .i32,
                64 => .i64,
                else => return null,
            },
            else => return null,
        };
        const total_bytes = len * elem.byteSize();
        const sty: ScalarType = switch (total_bytes) {
            16 => .v128,
            32 => if (self.has_avx2) .v256 else return null,
            else => return null,
        };
        return .{ .sty = sty, .elem = elem };
    }

    /// Maps a 128-bit IEEE-754 float `@Vector` (`@Vector(4, f32)` or `@Vector(2, f64)`) to a
    /// native `.v128` vector register type on AArch64 NEON targets without widening
    /// `mapVectorType`'s integer-only contract.
    pub fn mapFloatVectorType(self: *const LowerCtx, ty: Type) ?struct { sty: ScalarType, elem: ir.VecElem } {
        if (!self.isAarch64() or !self.zcu.getTarget().cpu.has(.aarch64, .neon)) return null;
        const zcu = self.zcu;
        if (ty.zigTypeTag(zcu) != .vector) return null;
        const len = ty.vectorLen(zcu);
        if (len == 0) return null;
        const elem_ty = ty.childType(zcu);
        if (elem_ty.zigTypeTag(zcu) != .float) return null;
        const elem: ir.VecElem = switch (elem_ty.floatBits(zcu.getTarget())) {
            32 => .f32,
            64 => .f64,
            else => return null,
        };
        if (len * elem.byteSize() != 16) return null;
        return .{ .sty = .v128, .elem = elem };
    }

    pub fn isSliceType(self: *const LowerCtx, ty: Type) bool {
        const zcu = self.zcu;
        if (ty.zigTypeTag(zcu) != .pointer) return false;
        const info = ty.ptrInfo(zcu);
        return info.flags.size == .slice and
            info.packed_offset.host_size == 0 and
            info.flags.vector_index == .none and
            info.flags.address_space == .generic;
    }

    pub fn isSliceLikeOptional(self: *const LowerCtx, ty: Type) bool {
        const zcu = self.zcu;
        if (ty.zigTypeTag(zcu) != .optional) return false;
        if (!ty.optionalReprIsPayload(zcu)) return false;
        return self.isSliceType(ty.optionalChild(zcu));
    }

    pub fn isSliceRep(self: *const LowerCtx, ty: Type) bool {
        return self.isSliceType(ty) or self.isSliceLikeOptional(ty);
    }

    pub fn isSupportedPtrLikeOptional(self: *const LowerCtx, ty: Type) bool {
        const zcu = self.zcu;
        if (!ty.isPtrLikeOptional(zcu)) return false;
        if (ty.zigTypeTag(zcu) == .pointer) return self.isSupportedScalarPtr(ty);
        return self.isSupportedScalarPtr(ty.optionalChild(zcu));
    }

    pub fn isErrSetOptional(self: *const LowerCtx, ty: Type) bool {
        const zcu = self.zcu;
        if (ty.zigTypeTag(zcu) != .optional) return false;
        if (!ty.optionalReprIsPayload(zcu)) return false;
        return ty.optionalChild(zcu).zigTypeTag(zcu) == .error_set;
    }

    /// Returns the bit width (`65..128`) if `ty` is a wide integer/enum lowered as a `(lo, hi)` `i64` pair.
    /// For `65..127`-bit integers (including `u65` from `std.math.ceilPowerOfTwoPromote`, `i96`/`u96`,
    /// and `packed struct`/`packed union` types such as `compiler_rt.f80.Repr` / `f128.Repr`),
    /// `hi` is kept canonically sign- or zero-extended from its low `bits - 64` bits so comparisons,
    /// bitwise ops, shifts, and wrapping/checked add/sub share the exact 128-bit logic.
    pub fn pairIntBits(self: *const LowerCtx, ty: Type) ?u16 {
        const zcu = self.zcu;
        const bits: u16 = switch (ty.zigTypeTag(zcu)) {
            .int => ty.intInfo(zcu).bits,
            .@"enum" => Type.fromInterned(zcu.intern_pool.loadEnumType(ty.toIntern()).int_tag_type).intInfo(zcu).bits,
            .@"struct", .@"union" => if (ty.containerLayout(zcu) == .@"packed")
                ty.backingIntType(zcu).intInfo(zcu).bits
            else
                return null,
            else => return null,
        };
        return if (bits >= 65 and bits <= 128) bits else null;
    }

    pub fn is128Int(self: *const LowerCtx, ty: Type) bool {
        return self.pairIntBits(ty) != null;
    }

    /// Canonicalizes the upper `i64` lane of a `65..127`-bit integer pair to its valid
    /// `bits - 64` low bits (zero-extended for unsigned, sign-extended for signed).
    /// No-op for 128-bit integers; uses `trunc.i32` + `sext/zext.i64` for 96-bit.
    pub fn canonPairHi(self: *LowerCtx, hi: InstId, bits: u16, signed: bool) LowerError!InstId {
        if (bits == 128) return hi;
        if (bits == 96) {
            const h32 = try self.func.appendInst(self.gpa, self.cur_bb, .trunc, .i32, .{ .un = .{ .a = hi } });
            return self.func.appendInst(self.gpa, self.cur_bb, if (signed) .sext else .zext, .i64, .{ .un = .{ .a = h32 } });
        }
        if (bits == 80) {
            const h16 = try self.func.appendInst(self.gpa, self.cur_bb, .trunc, .i16, .{ .un = .{ .a = hi } });
            return self.func.appendInst(self.gpa, self.cur_bb, if (signed) .sext else .zext, .i64, .{ .un = .{ .a = h16 } });
        }
        std.debug.assert(bits > 64 and bits < 128);
        const hi_bits: u6 = @intCast(bits - 64);
        if (!signed) {
            const mask: u64 = (@as(u64, 1) << hi_bits) - 1;
            const m_c = try self.func.addIconst(self.gpa, self.cur_bb, .i64, mask);
            return self.func.appendInst(self.gpa, self.cur_bb, .bit_and, .i64, .{ .bin = .{ .a = hi, .b = m_c } });
        }
        const sh: u64 = 64 - @as(u64, hi_bits);
        const sh_c = try self.func.addIconst(self.gpa, self.cur_bb, .i64, sh);
        const tmp = try self.func.appendInst(self.gpa, self.cur_bb, .shl, .i64, .{ .bin = .{ .a = hi, .b = sh_c } });
        return self.func.appendInst(self.gpa, self.cur_bb, .shr_s, .i64, .{ .bin = .{ .a = tmp, .b = sh_c } });
    }

    /// Returns true for `f16` on AArch64, where `h0..h7` occupy bits `0..15` of `v0..v7`
    /// and memory/bitcast representations are bit-identical to `u16`.
    pub fn isA64F16(self: *const LowerCtx, ty: Type) bool {
        return self.isAarch64() and ty.zigTypeTag(self.zcu) == .float and ty.floatBits(self.zcu.getTarget()) == 16;
    }

    /// Returns true when targeting x86_64 with hardware F16C (`vcvtph2ps`/`vcvtps2ph`)
    /// usable (non-soft-float with SSE2 + AVX for VEX encodings + F16C).
    pub fn hasX86F16C(self: *const LowerCtx) bool {
        const target = self.zcu.getTarget();
        return target.cpu.arch == .x86_64 and !self.is_spirv_kernel and
            !target.cpu.has(.x86, .soft_float) and
            target.cpu.has(.x86, .sse2) and
            target.cpu.has(.x86, .avx) and
            target.cpu.has(.x86, .f16c);
    }

    /// Returns true for `f16` on x86_64 with hardware F16C (`vcvtph2ps`/`vcvtps2ph`)
    /// enabled (non-soft-float with AVX). Used for function bodies, memory loads/stores,
    /// and `@floatCast` conversions; by-value `f16` ABI params/returns remain gated on
    /// `isA64F16` (fail-closed on x86_64).
    pub fn isX86F16(self: *const LowerCtx, ty: Type) bool {
        const target = self.zcu.getTarget();
        return self.hasX86F16C() and
            ty.zigTypeTag(self.zcu) == .float and ty.floatBits(target) == 16;
    }

    /// Returns true for `f16` represented in SSA as an `.i16` IEEE-754 binary16 bit pattern
    /// (AArch64 soft/FP16 or x86_64 `+f16c` body operations).
    pub fn isScalarF16(self: *const LowerCtx, ty: Type) bool {
        return self.isA64F16(ty) or self.isX86F16(ty);
    }

    /// Returns true for `f80` on AArch64, which `Select.zig` lowers as `u80` in an
    /// even-aligned GP register pair (`x0:x1` etc.) with 10 significant bytes in memory.
    pub fn isA64F80(self: *const LowerCtx, ty: Type) bool {
        return self.isAarch64() and ty.zigTypeTag(self.zcu) == .float and ty.floatBits(self.zcu.getTarget()) == 80;
    }

    /// Returns true for `f128` on AArch64, where `q0..q7` occupy `v0..v7` and memory/bitcast
    /// representations are bit-identical to `pair128` (`u128`).
    pub fn isA64F128(self: *const LowerCtx, ty: Type) bool {
        return self.isAarch64() and ty.zigTypeTag(self.zcu) == .float and ty.floatBits(self.zcu.getTarget()) == 128;
    }

    /// Unpacks an AArch64 `f16` incoming FP register param (`v0..v7`) into an `i16` scalar
    /// via `vextract(.i16, lane=0)` (`umov wD, vN.h[0]`).
    pub fn emitUnpackA64F16Param(self: *LowerCtx) LowerError!InstId {
        const vp = try self.func.addBlockParam(self.gpa, BlockId.fromIndex(0), .v128);
        return self.func.appendInst(self.gpa, self.cur_bb, .vextract, .i16, .{
            .vextract = .{ .a = vp, .elem = .i16, .lane = 0 },
        });
    }

    /// Unpacks an AArch64 `f128` incoming FP register param (`v0..v7`) into a `(lo, hi)` `i64`
    /// pair via `vextract(.i64, lane=0/1)` (`umov xD, vN.d[lane]`).
    pub fn emitUnpackA64F128Param(self: *LowerCtx) LowerError!LoweredVal {
        const vp = try self.func.addBlockParam(self.gpa, BlockId.fromIndex(0), .v128);
        const lo = try self.func.appendInst(self.gpa, self.cur_bb, .vextract, .i64, .{
            .vextract = .{ .a = vp, .elem = .i64, .lane = 0 },
        });
        const hi = try self.func.appendInst(self.gpa, self.cur_bb, .vextract, .i64, .{
            .vextract = .{ .a = vp, .elem = .i64, .lane = 1 },
        });
        return .{ .pair128 = .{ .lo = lo, .hi = hi } };
    }

    /// Packs an `i16` bit-pattern scalar into `v0` (`h0`) as `.v128` for an AArch64 `f16` return.
    pub fn emitPackA64F16Ret(self: *LowerCtx, val: InstId) LowerError!InstId {
        return self.func.appendInst(self.gpa, self.cur_bb, .vsplat, .v128, .{
            .vsplat = .{ .a = val, .elem = .i16 },
        });
    }

    /// Packs a `(lo, hi)` `i64` pair into `v0` (`q0`) as `.v128` for an AArch64 `f128` return.
    pub fn emitPackA64F128Ret(self: *LowerCtx, lo: InstId, hi: InstId) LowerError!InstId {
        const v0 = try self.func.appendInst(self.gpa, self.cur_bb, .vsplat, .v128, .{
            .vsplat = .{ .a = lo, .elem = .i64 },
        });
        return self.func.appendInst(self.gpa, self.cur_bb, .vinsert, .v128, .{
            .vinsert = .{ .vec = v0, .val = hi, .elem = .i64, .lane = 1 },
        });
    }

    /// Returns the bit width of an integer/enum/packed-struct type if it is an odd-width unsigned
    /// integer (`2..63` bits not equal to 8/16/32/64) that requires masking on wrapping ops.
    pub fn oddUnsignedBits(self: *const LowerCtx, ty: Type) ?u16 {
        const zcu = self.zcu;
        const int_ty: Type = switch (ty.zigTypeTag(zcu)) {
            .int => ty,
            .@"enum" => Type.fromInterned(zcu.intern_pool.loadEnumType(ty.toIntern()).int_tag_type),
            .@"struct", .@"union" => if (ty.containerLayout(zcu) == .@"packed")
                ty.backingIntType(zcu)
            else
                return null,
            else => return null,
        };
        const info = int_ty.intInfo(zcu);
        if (info.signedness != .unsigned) return null;
        return switch (info.bits) {
            2...7, 9...15, 17...31, 33...63 => info.bits,
            else => null,
        };
    }

    /// Returns the bit width of an integer/enum/packed-struct type if it is an odd-width signed
    /// integer (`1..63` bits not equal to 8/16/32/64) that requires sign-extension to its container.
    /// Signed `i1` lives sign-extended (`0x00` / `0xff`) in `.i8`, unlike unsigned `bool`/`u1`.
    pub fn oddSignedBits(self: *const LowerCtx, ty: Type) ?u16 {
        const zcu = self.zcu;
        const int_ty: Type = switch (ty.zigTypeTag(zcu)) {
            .int => ty,
            .@"enum" => Type.fromInterned(zcu.intern_pool.loadEnumType(ty.toIntern()).int_tag_type),
            .@"struct", .@"union" => if (ty.containerLayout(zcu) == .@"packed")
                ty.backingIntType(zcu)
            else
                return null,
            else => return null,
        };
        const info = int_ty.intInfo(zcu);
        if (info.signedness != .signed) return null;
        return switch (info.bits) {
            1...7, 9...15, 17...31, 33...63 => info.bits,
            else => null,
        };
    }

    /// Maps Zig scalar types (including odd-width ints `u2..u63` and `i1..i63`, enums, error sets,
    /// `E!void`, ptr-like optionals, optional error sets, and `<= 64`-bit packed structs/unions)
    /// to a ZestSSA `ScalarType`. Returns `null` for slices, 128-bit ints, vectors, and `.mem` aggregates.
    pub fn mapScalarType(self: *const LowerCtx, ty: Type) ?ScalarType {
        const zcu = self.zcu;
        if (!ty.hasRuntimeBits(zcu)) return .void;
        return switch (ty.zigTypeTag(zcu)) {
            .bool => .i1,
            .int => blk: {
                const info = ty.intInfo(zcu);
                break :blk switch (info.bits) {
                    // Signed 1-bit `i1` is stored sign-extended (0x00 / 0xff) in `.i8`, unlike `bool`/`u1`.
                    1 => if (info.signedness == .unsigned) .i1 else .i8,
                    8 => .i8,
                    16 => .i16,
                    32 => .i32,
                    64 => .i64,
                    else => if (info.bits >= 2 and info.bits <= 63)
                        if (info.bits <= 8)
                            .i8
                        else if (info.bits <= 16)
                            .i16
                        else if (info.bits <= 32)
                            .i32
                        else
                            .i64
                    else
                        null,
                };
            },
            .@"enum" => self.mapScalarType(Type.fromInterned(zcu.intern_pool.loadEnumType(ty.toIntern()).int_tag_type)),
            .error_set => self.errIntTy(),
            .error_union => if (!ty.errorUnionPayload(zcu).hasRuntimeBits(zcu)) self.errIntTy() else null,
            .float => switch (ty.floatBits(zcu.getTarget())) {
                32 => .f32,
                64 => .f64,
                else => null,
            },
            .pointer => if (self.isSupportedScalarPtr(ty) or self.isSupportedPackedPtr(ty) or self.isVectorElemPtr(ty)) .ptr else null,
            .vector => if (self.mapVectorType(ty)) |v| v.sty else if (self.mapFloatVectorType(ty)) |v| v.sty else null,
            .optional => if (self.isSupportedPtrLikeOptional(ty))
                .ptr
            else if (self.isErrSetOptional(ty))
                self.errIntTy()
            else
                null,
            .@"struct", .@"union" => if (ty.containerLayout(zcu) == .@"packed")
                self.mapScalarType(ty.backingIntType(zcu))
            else
                null,
            else => null,
        };
    }

    pub fn isSupportedMemType(self: *const LowerCtx, ty: Type) bool {
        const zcu = self.zcu;
        if (!ty.hasRuntimeBits(zcu)) return false;
        if (ty.isVector(zcu)) return false;
        if (ty.abiSize(zcu) == 0 or ty.abiSize(zcu) > self.maxStackAllocSize()) return false;
        return switch (ty.zigTypeTag(zcu)) {
            .@"struct", .@"union" => ty.containerLayout(zcu) != .@"packed",
            .array => true,
            .optional => !ty.optionalReprIsPayload(zcu),
            .error_union => ty.errorUnionPayload(zcu).hasRuntimeBits(zcu),
            .int => self.isWideMemInt(ty),
            else => false,
        };
    }

    pub fn isAarch64(self: *const LowerCtx) bool {
        return self.zcu.getTarget().cpu.arch == .aarch64;
    }

    pub fn isX86_64(self: *const LowerCtx) bool {
        return self.zcu.getTarget().cpu.arch == .x86_64;
    }

    fn mapAtomicOrder(order: std.builtin.AtomicOrder) ir.AtomicOrdering {
        return switch (order) {
            .unordered => .unordered,
            .monotonic => .monotonic,
            .acquire => .acquire,
            .release => .release,
            .acq_rel => .acq_rel,
            .seq_cst => .seq_cst,
        };
    }

    /// Combines `cmpxchg` success and failure memory orderings into the strongest single
    /// `ir.AtomicOrdering` that satisfies both paths on hardware CAS (`CAS{,A,L,AL}`) and LL/SC.
    fn combineCmpxchgOrder(succ_ord: ir.AtomicOrdering, fail_ord: ir.AtomicOrdering) ir.AtomicOrdering {
        if (succ_ord == .seq_cst or fail_ord == .seq_cst) return .seq_cst;
        const has_acq = (succ_ord == .acquire or succ_ord == .acq_rel or fail_ord == .acquire or fail_ord == .acq_rel);
        const has_rel = (succ_ord == .release or succ_ord == .acq_rel or fail_ord == .release or fail_ord == .acq_rel);
        if (has_acq and has_rel) return .acq_rel;
        if (has_acq) return .acquire;
        if (has_rel) return .release;
        return .monotonic;
    }


    /// Returns true if `ty` has signed integer semantics: signed integers, signed-backed
    /// enums, or packed structs/unions with an explicit signed backing integer (e.g.
    /// `packed union(i32)`). Keeping this aligned with `mapScalarType` ensures `intConstBits`
    /// extracts negative `.bitpack` constants via `toSignedInt` rather than `toUnsignedInt`.
    pub fn isSignedIntType(self: *const LowerCtx, ty: Type) bool {
        const zcu = self.zcu;
        return switch (ty.zigTypeTag(zcu)) {
            .int => ty.intInfo(zcu).signedness == .signed,
            .@"enum" => Type.fromInterned(zcu.intern_pool.loadEnumType(ty.toIntern()).int_tag_type).intInfo(zcu).signedness == .signed,
            .@"struct", .@"union" => if (ty.containerLayout(zcu) == .@"packed")
                ty.backingIntType(zcu).intInfo(zcu).signedness == .signed
            else
                false,
            else => false,
        };
    }

    pub fn maskOddIfNeeded(self: *LowerCtx, id: InstId, ty: Type, sty: ScalarType) LowerError!InstId {
        const odd_bits = self.oddUnsignedBits(ty) orelse return id;
        const mask: u64 = (@as(u64, 1) << @intCast(odd_bits)) - 1;
        const m_c = try self.func.addIconst(self.gpa, self.cur_bb, sty, mask);
        return self.func.appendInst(self.gpa, self.cur_bb, .bit_and, sty, .{ .bin = .{ .a = id, .b = m_c } });
    }

    /// Sign-extends an odd-width signed integer (`i2..i63` non-power-of-two) from its logical
    /// bit width to its enclosing container `ScalarType` via `(x << shift) >>s shift`.
    pub fn sextOddIfNeeded(self: *LowerCtx, id: InstId, ty: Type, sty: ScalarType) LowerError!InstId {
        const odd_bits = self.oddSignedBits(ty) orelse return id;
        const sty_bits = sty.bitSize(self.target);
        const shift_amt: u64 = sty_bits - odd_bits;
        if (shift_amt == 0) return id;
        const sh = try self.func.addIconst(self.gpa, self.cur_bb, sty, shift_amt);
        const shl_v = try self.func.appendInst(self.gpa, self.cur_bb, .shl, sty, .{ .bin = .{ .a = id, .b = sh } });
        return self.func.appendInst(self.gpa, self.cur_bb, .shr_s, sty, .{ .bin = .{ .a = shl_v, .b = sh } });
    }

    /// Canonicalizes odd-width integer values inside their enclosing container register:
    /// zero-masks unsigned widths and sign-extends signed widths.
    pub fn canonOddIfNeeded(self: *LowerCtx, id: InstId, ty: Type, sty: ScalarType) LowerError!InstId {
        if (self.oddUnsignedBits(ty) != null) return self.maskOddIfNeeded(id, ty, sty);
        if (self.oddSignedBits(ty) != null) return self.sextOddIfNeeded(id, ty, sty);
        return id;
    }

    pub fn intConstBits(self: *const LowerCtx, val: Value, ty: Type, sty: ScalarType) LowerError!u64 {
        const zcu = self.zcu;
        const bits_width = sty.bitSize(self.target);
        if (bits_width > 64) return self.fail("int_const_gt64");
        if (ty.zigTypeTag(zcu) == .error_set) {
            const err_name = val.getErrorName(zcu).unwrap() orelse return self.fail("err_const_noname");
            return try self.pt.getErrorValue(err_name);
        }
        if (ty.zigTypeTag(zcu) == .error_union) {
            // `E!void`
            const eu = self.ip.indexToKey(val.toIntern()).error_union;
            return switch (eu.val) {
                .payload => 0,
                .err_name => |err_name| try self.pt.getErrorValue(err_name),
            };
        }
        const raw_val = switch (self.ip.indexToKey(val.toIntern())) {
            .enum_tag => val.backingInt(zcu),
            .bitpack => |bp| Value.fromInterned(bp.backing_int_val),
            else => val,
        };
        if (raw_val.isUndef(zcu)) return self.fail("int_const_undef");
        const raw: u64 = if (self.isSignedIntType(ty))
            @bitCast(raw_val.toSignedInt(zcu))
        else
            raw_val.toUnsignedInt(zcu);
        const eff_bits: u16 = self.oddUnsignedBits(ty) orelse bits_width;
        const mask: u64 = if (eff_bits == 64)
            std.math.maxInt(u64)
        else
            (@as(u64, 1) << @intCast(eff_bits)) - 1;
        return raw & mask;
    }

    /// Builds `MemFlags` for a `spirv64-vulkan` `addrspace(.shared)` pointer.
    pub fn memFlagsForSharedPtr(self: *const LowerCtx, ptr_ty: Type) LowerError!MemFlags {
        const zcu = self.zcu;
        if (!self.isSharedPtr(ptr_ty)) return self.fail("mem_flags_shared_ptr");
        const align_bytes: u64 = ptr_ty.ptrAlignment(zcu).toByteUnits() orelse 1;
        if (align_bytes == 0 or align_bytes > 32768 or !std.math.isPowerOfTwo(align_bytes)) {
            return self.fail("mem_flags_align");
        }
        var flags = MemFlags.fromAlign(@intCast(align_bytes));
        flags.is_volatile = ptr_ty.isVolatilePtr(zcu);
        flags.addr_space = .shared;
        return flags;
    }

    pub fn memFlagsForPtr(self: *const LowerCtx, ptr_ty: Type) LowerError!MemFlags {
        const zcu = self.zcu;
        if (!self.isSupportedScalarPtr(ptr_ty) and !self.isSliceType(ptr_ty)) return self.fail("mem_flags_ptr");
        const align_bytes: u64 = ptr_ty.ptrAlignment(zcu).toByteUnits() orelse 1;
        if (align_bytes == 0 or align_bytes > 32768 or !std.math.isPowerOfTwo(align_bytes)) {
            return self.fail("mem_flags_align");
        }
        var flags = MemFlags.fromAlign(@intCast(align_bytes));
        flags.is_volatile = ptr_ty.isVolatilePtr(zcu);
        if (self.isGlobalGpuPtr(ptr_ty)) flags.addr_space = .global;
        return flags;
    }

    pub fn memFlagsForAlign(align_bytes_in: u64, is_volatile: bool) MemFlags {
        const clamped: u64 = @min(@max(align_bytes_in, 1), 32768);
        const pow2: u32 = if (std.math.isPowerOfTwo(clamped)) @intCast(clamped) else 1;
        var flags = MemFlags.fromAlign(pow2);
        flags.is_volatile = is_volatile;
        return flags;
    }

    pub fn subFlags(base: MemFlags, off: u64) MemFlags {
        const eff_align: u64 = if (off == 0)
            base.alignment()
        else
            @min(@as(u64, base.alignment()), @as(u64, 1) << @intCast(@ctz(off)));
        var flags = memFlagsForAlign(eff_align, base.is_volatile);
        flags.addr_space = base.addr_space;
        return flags;
    }

    pub fn sliceLenMemFlags(self: *const LowerCtx, base_flags: MemFlags) MemFlags {
        var flags = MemFlags.fromAlign(@intCast(@min(base_flags.alignment(), self.target.ptrBytes())));
        flags.is_volatile = base_flags.is_volatile;
        flags.is_atomic = base_flags.is_atomic;
        flags.ordering = base_flags.ordering;
        return flags;
    }

    pub fn emitSafetyPoison(self: *LowerCtx, sty: ScalarType) LowerError!InstId {
        return switch (sty) {
            .i1 => self.func.addIconst(self.gpa, self.cur_bb, .i1, 0),
            .i8 => self.func.addIconst(self.gpa, self.cur_bb, .i8, 0xaa),
            .i16 => self.func.addIconst(self.gpa, self.cur_bb, .i16, 0xaaaa),
            .i32 => self.func.addIconst(self.gpa, self.cur_bb, .i32, 0xaaaa_aaaa),
            .i64 => self.func.addIconst(self.gpa, self.cur_bb, .i64, 0xaaaa_aaaa_aaaa_aaaa),
            .f32 => self.func.addFconst(self.gpa, self.cur_bb, .f32, 0xaaaa_aaaa),
            .f64 => self.func.addFconst(self.gpa, self.cur_bb, .f64, 0xaaaa_aaaa_aaaa_aaaa),
            .ptr => blk: {
                const bits: u64 = if (self.target.ptr_bits == 32) 0xaaaa_aaaa else 0xaaaa_aaaa_aaaa_aaaa;
                const c = try self.func.addIconst(self.gpa, self.cur_bb, self.ptrIntTy(), bits);
                break :blk self.func.appendInst(self.gpa, self.cur_bb, .int_to_ptr, .ptr, .{ .un = .{ .a = c } });
            },
            .v128, .v256 => blk: {
                const c = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 0xaaaa_aaaa_aaaa_aaaa);
                break :blk self.func.appendInst(self.gpa, self.cur_bb, .vsplat, sty, .{
                    .vsplat = .{ .elem = .i64, .a = c },
                });
            },
            else => self.fail("safety_poison_ty"),
        };
    }

    pub fn resolveSafeVal(self: *LowerCtx, is_safe: bool, id: InstId) LowerError!InstId {
        if (!is_safe) return id;
        const inst = self.func.instConst(id);
        if (inst.op == .undef) return self.emitSafetyPoison(inst.ty);
        return id;
    }

    pub fn allocTempSlot(self: *LowerCtx, size: u64, align_bytes_in: u64) LowerError!InstId {
        if (size == 0 or size > self.maxStackAllocSize()) return self.fail("temp_slot_size");
        // Preserve up to 32B alignment for SIMD vector temp slots so non-escaping slots
        // promote via `mem2reg` (`size == 0`), while any surviving >16B-aligned slot is
        // cleanly rejected by `isel.zig` instead of silently under-aligning.
        const align_bytes: u64 = @min(@max(align_bytes_in, 1), 32);
        if (!std.math.isPowerOfTwo(align_bytes)) return self.fail("temp_slot_align");
        const slot = try self.func.addSlot(self.gpa, .{
            .size = @intCast(size),
            .alignment = @intCast(align_bytes),
        });
        return self.func.appendInst(self.gpa, self.cur_bb, .stack_addr, .ptr, .{
            .slot_off = .{ .slot = slot, .off = 0 },
        });
    }

    pub fn allocSlotForType(self: *LowerCtx, ty: Type) LowerError!InstId {
        const zcu = self.zcu;
        const size = ty.abiSize(zcu);
        const align_bytes = ty.abiAlignment(zcu).toByteUnits() orelse 1;
        const max_align: u64 = if (self.isAarch64()) 32768 else 64;
        if (align_bytes > max_align) return self.fail("slot_align_gt16");
        return self.allocTempSlot(size, align_bytes);
    }


    /// Packs `byte_len` (`1..8`) bytes at `ptr_id + off` into a single GP scalar
    /// (`i8`/`i16`/`i32`/`i64`) without ever reading past `off + byte_len`.
    ///
    /// Why: SysV AMD64 C-ABI 12-byte mixed aggregates (e.g. `{ f32, f32, i32 }`) have a
    /// 4-byte second INTEGER eightbyte at `+8`, and 3/5/6/7-byte GP eightbytes must never
    /// issue an out-of-bounds wider load past the end of the source object.
    pub fn packMemRangeToGpReg(self: *LowerCtx, ptr_id: InstId, off: u32, byte_len: u64, base_align: u64) LowerError!InstId {
        const reg_sty = intTyForBytes(byte_len) orelse return self.fail("pack_gp_size");
        const src_flags = subFlags(memFlagsForAlign(base_align, false), off);
        if (exactIntTyForBytes(byte_len)) |exact_sty| {
            return self.func.appendInst(self.gpa, self.cur_bb, .load, exact_sty, .{
                .load = .{ .ptr = ptr_id, .off = @intCast(off), .flags = src_flags },
            });
        }
        // Odd size (3, 5, 6, 7 bytes): copy into a zeroed 4B/8B slot then load the full reg.
        const reg_bytes = reg_sty.byteSize(self.target);
        const tmp = try self.allocTempSlot(reg_bytes, reg_bytes);
        const tmp_flags = memFlagsForAlign(reg_bytes, false);
        try self.emitFillConstBytes(tmp, 0, reg_bytes, tmp_flags);
        const src_ptr = if (off == 0) ptr_id else try self.emitPtrAddConst(ptr_id, off);
        try self.emitCopyBytes(tmp, src_ptr, byte_len, tmp_flags, src_flags);
        return self.func.appendInst(self.gpa, self.cur_bb, .load, reg_sty, .{
            .load = .{ .ptr = tmp, .off = 0, .flags = tmp_flags },
        });
    }

    /// Packs a `<= 8`-byte `.mem` aggregate into a single GP scalar (`i8`/`i16`/`i32`/`i64`)
    /// matching `.auto` ABI `registerAlias(rax, abiSize)`.
    pub fn packMemToGpReg(self: *LowerCtx, ptr_id: InstId, ty: Type) LowerError!InstId {
        const size = ty.abiSize(self.zcu);
        const align_b = ty.abiAlignment(self.zcu).toByteUnits() orelse 1;
        return self.packMemRangeToGpReg(ptr_id, 0, size, align_b);
    }

    /// Unpacks a GP scalar (`i8`/`i16`/`i32`/`i64`) into a fresh `.mem` slot for a `<= 8`-byte aggregate.
    pub fn unpackGpRegToMem(self: *LowerCtx, reg_val: InstId, ty: Type) LowerError!LoweredVal {
        const size = ty.abiSize(self.zcu);
        const reg_sty = intTyForBytes(size) orelse return self.fail("unpack_gp_size");
        const reg_bytes = reg_sty.byteSize(self.target);
        const align_b = @max(ty.abiAlignment(self.zcu).toByteUnits() orelse 1, reg_bytes);
        const slot_ptr = try self.allocTempSlot(@max(size, reg_bytes), @min(align_b, 16));
        _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
            .store = .{ .ptr = slot_ptr, .val = reg_val, .off = 0, .flags = memFlagsForAlign(@min(align_b, 16), false) },
        });
        return .{ .mem = .{ .ptr = slot_ptr, .ty = ty } };
    }

    /// Packs a 9..16-byte non-HFA `.mem` aggregate into two GP scalars `(lo, hi)` (`x0:x1`)
    /// matching AAPCS64 `.auto` `CallAbiIterator.integers`.
    pub fn packMemToGpPair(self: *LowerCtx, ptr_id: InstId, ty: Type) LowerError!struct { lo: InstId, hi: InstId } {
        const size = ty.abiSize(self.zcu);
        if (size <= 8 or size > 16) return self.fail("pack_pair_size");
        const align_b = ty.abiAlignment(self.zcu).toByteUnits() orelse 1;
        if (size == 16) {
            const flags = memFlagsForAlign(align_b, false);
            const lo = try self.func.appendInst(self.gpa, self.cur_bb, .load, .i64, .{
                .load = .{ .ptr = ptr_id, .off = 0, .flags = flags },
            });
            const hi = try self.func.appendInst(self.gpa, self.cur_bb, .load, .i64, .{
                .load = .{ .ptr = ptr_id, .off = 8, .flags = flags },
            });
            return .{ .lo = lo, .hi = hi };
        }
        // Sizes 9..15: copy into a zeroed 16B slot so trailing bytes in `hi` are defined zero.
        const tmp = try self.allocTempSlot(16, 8);
        const tmp_flags = memFlagsForAlign(8, false);
        try self.emitFillConstBytes(tmp, 0, 16, tmp_flags);
        try self.emitCopyBytes(tmp, ptr_id, size, tmp_flags, memFlagsForAlign(align_b, false));
        const lo = try self.func.appendInst(self.gpa, self.cur_bb, .load, .i64, .{
            .load = .{ .ptr = tmp, .off = 0, .flags = tmp_flags },
        });
        const hi = try self.func.appendInst(self.gpa, self.cur_bb, .load, .i64, .{
            .load = .{ .ptr = tmp, .off = 8, .flags = tmp_flags },
        });
        return .{ .lo = lo, .hi = hi };
    }

    /// Unpacks two GP scalars `(lo, hi)` (`x0:x1`) into a fresh 16B-backed `.mem` slot for a
    /// 9..16-byte non-HFA aggregate.
    pub fn unpackGpPairToMem(self: *LowerCtx, lo: InstId, hi: InstId, ty: Type) LowerError!LoweredVal {
        const size = ty.abiSize(self.zcu);
        if (size <= 8 or size > 16) return self.fail("unpack_pair_size");
        const align_b = @min(@max(ty.abiAlignment(self.zcu).toByteUnits() orelse 1, 8), 16);
        const slot_ptr = try self.allocTempSlot(16, align_b);
        const flags = memFlagsForAlign(align_b, false);
        _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
            .store = .{ .ptr = slot_ptr, .val = lo, .off = 0, .flags = flags },
        });
        _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
            .store = .{ .ptr = slot_ptr, .val = hi, .off = 8, .flags = flags },
        });
        return .{ .mem = .{ .ptr = slot_ptr, .ty = ty } };
    }

    /// Materializes any `LoweredVal` into a memory pointer (zero-copy if already `.mem`).
    pub fn ensureMemPtr(self: *LowerCtx, val: LoweredVal, ty: Type) LowerError!InstId {
        if (val == .mem) return val.mem.ptr;
        const slot_ptr = try self.allocSlotForType(ty);
        const align_b = ty.abiAlignment(self.zcu).toByteUnits() orelse 1;
        try self.emitStoreVal(slot_ptr, 0, ty, val, memFlagsForAlign(align_b, false), false);
        return slot_ptr;
    }

    pub fn lowerRef(self: *LowerCtx, ref: Air.Inst.Ref) LowerError!LoweredVal {
        if (ref.toIndexAllowNone()) |idx| {
            const v = self.vals[@backingInt(idx)];
            if (v == .none) return self.fail("ref_none");
            return v;
        }
        const ip_idx = ref.toInterned() orelse return self.fail("ref_uninterned");
        return self.lowerInternedConst(ip_idx);
    }

    pub fn lowerScalarRef(self: *LowerCtx, ref: Air.Inst.Ref) LowerError!InstId {
        return switch (try self.lowerRef(ref)) {
            .scalar => |id| id,
            else => self.fail("expected_scalar"),
        };
    }

    pub fn lowerPair128Ref(self: *LowerCtx, ref: Air.Inst.Ref) LowerError!struct { lo: InstId, hi: InstId } {
        return switch (try self.lowerRef(ref)) {
            .pair128 => |p| .{ .lo = p.lo, .hi = p.hi },
            else => self.fail("expected_pair128"),
        };
    }


    /// Emits an aligned `0xaa...` dangling pointer immediate for a zero-sized `.nav` or `.uav`
    /// constant pointer (matching upstream `codegen.lowerValue`). Linkers (especially COFF) never
    /// allocate storage or symbol nodes for zero-bit values, so emitting `.sym_addr` relocations
    /// to them causes undefined-symbol errors or crashes during relocation resolution.
    pub fn emitDanglingZstPtr(
        self: *LowerCtx,
        alignment: InternPool.Alignment,
        byte_off: u64,
    ) LowerError!LoweredVal {
        const ptr_bits = self.target.ptr_bits;
        if (ptr_bits == 32 and byte_off > std.math.maxInt(u32)) return self.fail("const_ptr_zst_off32");
        const eff_align: InternPool.Alignment = if (alignment == .none) .@"1" else alignment;
        // Require `log2_align <= ptr_bits - 2` so `eff_align.forward(0xaa...)` cannot overflow
        // `u64` or wrap a 32-bit pointer to 0 (Zig's max language alignment is `1 << 29`).
        if (ptr_bits < 2 or @backingInt(eff_align) >= ptr_bits - 1) return self.fail("const_ptr_zst_align");
        // Create the `0xaa...` bit pattern (0xaaaaaaaa for 32-bit, 0xaaaaaaaaaaaaaaaa for 64-bit),
        // align forward to `eff_align`, then apply any derived constant byte offset.
        const undef_ptr_bits: u64 = @intCast((@as(u66, 1) << @intCast(ptr_bits + 1)) / 3);
        const aligned_base = eff_align.forward(undef_ptr_bits);
        const addr: u64 = if (ptr_bits == 32)
            @as(u32, @truncate(aligned_base)) +% @as(u32, @truncate(byte_off))
        else
            aligned_base +% byte_off;
        const c = try self.func.addIconst(self.gpa, self.cur_bb, self.ptrIntTy(), addr);
        const ptr_id = try self.func.appendInst(self.gpa, self.cur_bb, .int_to_ptr, .ptr, .{ .un = .{ .a = c } });
        return .{ .scalar = ptr_id };
    }

    pub fn emitPtrAddConst(self: *LowerCtx, base: InstId, byte_off: u64) LowerError!InstId {
        if (byte_off == 0) return base;
        if (self.target.ptr_bits == 32 and byte_off > std.math.maxInt(u32)) return self.fail("ptr_add_32");
        const off_c = try self.func.addIconst(self.gpa, self.cur_bb, self.ptrIntTy(), byte_off);
        return self.func.appendInst(self.gpa, self.cur_bb, .ptr_add, .ptr, .{
            .bin = .{ .a = base, .b = off_c },
        });
    }

    pub fn emitPtrSubConst(self: *LowerCtx, base: InstId, byte_off: u64) LowerError!InstId {
        if (byte_off == 0) return base;
        const neg_off: u64 = 0 -% byte_off;
        if (self.target.ptr_bits == 32) {
            if (byte_off > std.math.maxInt(u32)) return self.fail("ptr_sub_32");
            const off_c = try self.func.addIconst(self.gpa, self.cur_bb, .i32, @as(u32, @truncate(neg_off)));
            return self.func.appendInst(self.gpa, self.cur_bb, .ptr_add, .ptr, .{
                .bin = .{ .a = base, .b = off_c },
            });
        }
        const off_c = try self.func.addIconst(self.gpa, self.cur_bb, .i64, neg_off);
        return self.func.appendInst(self.gpa, self.cur_bb, .ptr_add, .ptr, .{
            .bin = .{ .a = base, .b = off_c },
        });
    }

    pub fn emitScaledIndex(self: *LowerCtx, idx_id: InstId, elem_size: u64) LowerError!InstId {
        const pit = self.ptrIntTy();
        const idx_ty = self.func.instConst(idx_id).ty;
        const widened = if (idx_ty == pit)
            idx_id
        else if (idx_ty.isInt() and idx_ty.bitSize(self.target) < pit.bitSize(self.target))
            try self.func.appendInst(self.gpa, self.cur_bb, .zext, pit, .{ .un = .{ .a = idx_id } })
        else
            return self.fail("scaled_idx_ty");

        if (elem_size == 1) return widened;
        if (self.target.ptr_bits == 32 and elem_size > std.math.maxInt(u32)) return self.fail("scaled_idx_32");
        const scale_c = try self.func.addIconst(self.gpa, self.cur_bb, pit, elem_size);
        return self.func.appendInst(self.gpa, self.cur_bb, .mul, pit, .{
            .bin = .{ .a = widened, .b = scale_c },
        });
    }

    pub fn emitIsNull(self: *LowerCtx, opt_val: LoweredVal, opt_ty: Type, invert: bool) LowerError!InstId {
        const zcu = self.zcu;
        const cond: ICmpCond = if (invert) .ne else .eq;
        if (self.isSupportedPtrLikeOptional(opt_ty)) {
            if (opt_val != .scalar) return self.fail("isnull_ptr_val");
            const zero_int = try self.func.addIconst(self.gpa, self.cur_bb, self.ptrIntTy(), 0);
            const zero_ptr = try self.func.appendInst(self.gpa, self.cur_bb, .int_to_ptr, .ptr, .{ .un = .{ .a = zero_int } });
            return self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{
                .icmp = .{ .cond = cond, .a = opt_val.scalar, .b = zero_ptr },
            });
        }
        if (self.isErrSetOptional(opt_ty)) {
            if (opt_val != .scalar) return self.fail("isnull_err_val");
            const sty = self.func.instConst(opt_val.scalar).ty;
            const zero = try self.func.addIconst(self.gpa, self.cur_bb, sty, 0);
            return self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{
                .icmp = .{ .cond = cond, .a = opt_val.scalar, .b = zero },
            });
        }
        if (self.isSliceLikeOptional(opt_ty)) {
            if (opt_val != .slice) return self.fail("isnull_slice_val");
            const zero_int = try self.func.addIconst(self.gpa, self.cur_bb, self.ptrIntTy(), 0);
            const zero_ptr = try self.func.appendInst(self.gpa, self.cur_bb, .int_to_ptr, .ptr, .{ .un = .{ .a = zero_int } });
            return self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{
                .icmp = .{ .cond = cond, .a = opt_val.slice.ptr, .b = zero_ptr },
            });
        }
        // Non-ptr optional: `is_non_null` flag byte at offset `child.abiSize`.
        if (opt_val != .mem) return self.fail("isnull_mem_val");
        const child_size = opt_ty.optionalChild(zcu).abiSize(zcu);
        if (child_size > std.math.maxInt(i32)) return self.fail("isnull_off");
        const flag = try self.func.appendInst(self.gpa, self.cur_bb, .load, .i8, .{
            .load = .{ .ptr = opt_val.mem.ptr, .off = @intCast(child_size), .flags = MemFlags.fromAlign(1) },
        });
        const zero = try self.func.addIconst(self.gpa, self.cur_bb, .i8, 0);
        return self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{
            .icmp = .{ .cond = cond, .a = flag, .b = zero },
        });
    }

    pub fn emitIsNullPtr(self: *LowerCtx, ptr_id: InstId, opt_ptr_ty: Type, invert: bool) LowerError!InstId {
        const zcu = self.zcu;
        if (!self.isSupportedScalarPtr(opt_ptr_ty)) return self.fail("isnull_ptr_ty");
        const opt_ty = opt_ptr_ty.childType(zcu);
        const flags = try self.memFlagsForPtr(opt_ptr_ty);
        const cond: ICmpCond = if (invert) .ne else .eq;
        if (self.isSupportedPtrLikeOptional(opt_ty) or self.isSliceLikeOptional(opt_ty)) {
            const p = try self.func.appendInst(self.gpa, self.cur_bb, .load, .ptr, .{
                .load = .{ .ptr = ptr_id, .off = 0, .flags = flags },
            });
            const zero_int = try self.func.addIconst(self.gpa, self.cur_bb, self.ptrIntTy(), 0);
            const zero_ptr = try self.func.appendInst(self.gpa, self.cur_bb, .int_to_ptr, .ptr, .{ .un = .{ .a = zero_int } });
            return self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{
                .icmp = .{ .cond = cond, .a = p, .b = zero_ptr },
            });
        }
        if (self.isErrSetOptional(opt_ty)) {
            const err_sty = self.errIntTy() orelse return self.fail("isnull_ptr_err");
            const e = try self.func.appendInst(self.gpa, self.cur_bb, .load, err_sty, .{
                .load = .{ .ptr = ptr_id, .off = 0, .flags = flags },
            });
            const zero = try self.func.addIconst(self.gpa, self.cur_bb, err_sty, 0);
            return self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{
                .icmp = .{ .cond = cond, .a = e, .b = zero },
            });
        }
        const child_size = opt_ty.optionalChild(zcu).abiSize(zcu);
        if (child_size > std.math.maxInt(i32)) return self.fail("isnull_ptr_off");
        const flag = try self.func.appendInst(self.gpa, self.cur_bb, .load, .i8, .{
            .load = .{ .ptr = ptr_id, .off = @intCast(child_size), .flags = subFlags(flags, child_size) },
        });
        const zero = try self.func.addIconst(self.gpa, self.cur_bb, .i8, 0);
        return self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{
            .icmp = .{ .cond = cond, .a = flag, .b = zero },
        });
    }

    pub fn emitErrCodeOfEu(self: *LowerCtx, eu_val: LoweredVal, eu_ty: Type) LowerError!InstId {
        const zcu = self.zcu;
        const payload_ty = eu_ty.errorUnionPayload(zcu);
        if (!payload_ty.hasRuntimeBits(zcu)) {
            if (eu_val != .scalar) return self.fail("eu_void_scalar");
            return eu_val.scalar;
        }
        if (eu_val != .mem) return self.fail("eu_mem");
        const err_sty = self.errIntTy() orelse return self.fail("eu_err_sty");
        const err_off = codegen.errUnionErrorOffset(payload_ty, zcu);
        if (err_off > std.math.maxInt(i32)) return self.fail("eu_err_off");
        const al = eu_ty.abiAlignment(zcu).toByteUnits() orelse 1;
        return self.func.appendInst(self.gpa, self.cur_bb, .load, err_sty, .{
            .load = .{ .ptr = eu_val.mem.ptr, .off = @intCast(err_off), .flags = subFlags(memFlagsForAlign(al, false), err_off) },
        });
    }

    pub fn emitErrCodeOfEuPtr(self: *LowerCtx, ptr_id: InstId, eu_ptr_ty: Type) LowerError!InstId {
        const zcu = self.zcu;
        if (!self.isSupportedScalarPtr(eu_ptr_ty)) return self.fail("eu_ptr_ty");
        const eu_ty = eu_ptr_ty.childType(zcu);
        const payload_ty = eu_ty.errorUnionPayload(zcu);
        const err_sty = self.errIntTy() orelse return self.fail("eu_ptr_err_sty");
        const flags = try self.memFlagsForPtr(eu_ptr_ty);
        const err_off = codegen.errUnionErrorOffset(payload_ty, zcu);
        if (err_off > std.math.maxInt(i32)) return self.fail("eu_ptr_err_off");
        return self.func.appendInst(self.gpa, self.cur_bb, .load, err_sty, .{
            .load = .{ .ptr = ptr_id, .off = @intCast(err_off), .flags = subFlags(flags, err_off) },
        });
    }

    pub fn lowerBody(self: *LowerCtx, body: []const Air.Inst.Index) LowerError!void {
        const zcu = self.zcu;
        const ip = self.ip;
        const tags = self.air.instructions.items(.tag);
        const datas = self.air.instructions.items(.data);

        for (body) |inst| {
            if (self.terminated) break;
            const bi = @backingInt(inst);
            const tag = tags[bi];

            switch (tag) {
                .dbg_stmt, .dbg_empty_stmt, .dbg_var_val, .dbg_var_ptr, .dbg_arg_inline => {
                    self.vals[bi] = .void;
                },
                .prefetch => {
                    const pf = datas[bi].prefetch;
                    if (self.zcu.getTarget().cpu.arch == .x86_64 and !self.is_spirv_kernel and pf.cache == .data) {
                        const ptr_ty = self.air.typeOf(pf.ptr, ip);
                        if (self.isSupportedScalarPtr(ptr_ty)) {
                            const ptr_id = try self.lowerScalarRef(pf.ptr);
                            _ = try self.func.appendInst(self.gpa, self.cur_bb, .prefetch, .void, .{
                                .prefetch = .{
                                    .ptr = ptr_id,
                                    .rw = if (pf.rw == .write) 1 else 0,
                                    .locality = pf.locality,
                                    .cache = 0,
                                },
                            });
                        }
                    }
                    self.vals[bi] = .void;
                },
                .err_return_trace, .set_err_return_trace, .save_err_return_trace_index => {
                    if (self.any_error_tracing) return self.fail("err_ret_trace_active");
                    self.vals[bi] = .void;
                },
                .arg => {
                    const arg_ty = datas[bi].arg.ty;
                    self.vals[bi] = try self.lowerArg(arg_ty);
                },
                .ret_ptr => {
                    const ptr_ty = datas[bi].ty;
                    if (!self.isSupportedScalarPtr(ptr_ty)) return self.fail("ret_ptr_ty");
                    const ret_ty = ptr_ty.childType(zcu);
                    if (!ret_ty.hasRuntimeBits(zcu)) {
                        const align_bytes = ptr_ty.ptrAlignment(zcu).toByteUnits() orelse 1;
                        if (align_bytes == 0 or align_bytes > 32768 or !std.math.isPowerOfTwo(align_bytes)) {
                            return self.fail("ret_ptr_zst_align");
                        }
                        const c = try self.func.addIconst(self.gpa, self.cur_bb, self.ptrIntTy(), 0xaaaa_0000);
                        const p = try self.func.appendInst(self.gpa, self.cur_bb, .int_to_ptr, .ptr, .{ .un = .{ .a = c } });
                        self.vals[bi] = .{ .scalar = p };
                    } else if (self.fn_ret_abi == .sret) {
                        assert(self.sret_ptr != .none);
                        self.vals[bi] = .{ .scalar = self.sret_ptr };
                    } else {
                        const slot_ptr = try self.allocSlotForType(ret_ty);
                        self.vals[bi] = .{ .scalar = slot_ptr };
                    }
                },
                .alloc => {
                    const ptr_ty = datas[bi].ty;
                    if (!self.isSupportedScalarPtr(ptr_ty)) return self.fail("alloc_ptr_ty");
                    const child_ty = ptr_ty.childType(zcu);
                    const align_bytes = ptr_ty.ptrAlignment(zcu).toByteUnits() orelse 1;
                    if (align_bytes == 0 or align_bytes > 32768 or !std.math.isPowerOfTwo(align_bytes)) {
                        return self.fail("alloc_align");
                    }
                    if (!child_ty.hasRuntimeBits(zcu)) {
                        const aligned_sentinel: u64 = 0xaaaa_0000;
                        assert(aligned_sentinel % align_bytes == 0);
                        const c = try self.func.addIconst(self.gpa, self.cur_bb, self.ptrIntTy(), aligned_sentinel);
                        const p = try self.func.appendInst(self.gpa, self.cur_bb, .int_to_ptr, .ptr, .{ .un = .{ .a = c } });
                        self.vals[bi] = .{ .scalar = p };
                    } else {
                        const size = child_ty.abiSize(zcu);
                        if (size > self.maxStackAllocSize()) return self.fail("alloc_size_huge");
                        const max_align: u64 = if (self.isAarch64()) 32768 else 64;
                        if (align_bytes > max_align) return self.fail("alloc_align_gt16");
                        const slot = try self.func.addSlot(self.gpa, .{
                            .size = @intCast(size),
                            .alignment = @intCast(align_bytes),
                        });
                        const addr = try self.func.appendInst(self.gpa, self.cur_bb, .stack_addr, .ptr, .{
                            .slot_off = .{ .slot = slot, .off = 0 },
                        });
                        self.vals[bi] = .{ .scalar = addr };
                    }
                },
                .load => {
                    const ty_op = datas[bi].ty_op;
                    const val_ty = ty_op.ty;
                    const ptr_ty = self.air.typeOf(ty_op.operand, ip);
                    if (!val_ty.hasRuntimeBits(zcu)) {
                        self.vals[bi] = .void;
                        continue;
                    }
                    if (self.isVectorElemPtr(ptr_ty)) {
                        const info = ptr_ty.ptrInfo(zcu);
                        const elem_ty = ptr_ty.childType(zcu);
                        if (val_ty.toIntern() != elem_ty.toIntern()) return self.fail("vec_elem_load_ty");
                        const elem_idx: u64 = @backingInt(info.flags.vector_index);
                        const align_b = ptr_ty.ptrAlignment(zcu).toByteUnits() orelse 1;
                        const base_ptr_id = try self.lowerScalarRef(ty_op.operand);
                        if (val_ty.abiSize(zcu) * 8 != val_ty.bitSize(zcu)) {
                            const ob = self.packedVecElemBits(val_ty) orelse return self.fail("vec_elem_load_ty");
                            const elem_sty = self.mapScalarType(val_ty) orelse return self.fail("vec_elem_load_ty");
                            const store_sty = packedStoreStyForBits(@as(u64, info.packed_offset.host_size) * ob) orelse return self.fail("vec_elem_load_ty");
                            const flags = memFlagsForAlign(align_b, ptr_ty.isVolatilePtr(zcu));
                            const raw = try self.func.appendInst(self.gpa, self.cur_bb, .load, store_sty, .{
                                .load = .{ .ptr = base_ptr_id, .off = 0, .flags = flags },
                            });
                            const raw64 = if (store_sty == .i64) raw else try self.func.appendInst(self.gpa, self.cur_bb, .zext, .i64, .{ .un = .{ .a = raw } });
                            const bit_off = elem_idx * ob;
                            const shifted = if (bit_off == 0) raw64 else blk: {
                                const sh = try self.func.addIconst(self.gpa, self.cur_bb, .i64, bit_off);
                                break :blk try self.func.appendInst(self.gpa, self.cur_bb, .shr_u, .i64, .{ .bin = .{ .a = raw64, .b = sh } });
                            };
                            const mask_c = try self.func.addIconst(self.gpa, self.cur_bb, .i64, (@as(u64, 1) << @intCast(ob)) - 1);
                            const masked = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, .i64, .{ .bin = .{ .a = shifted, .b = mask_c } });
                            const res = if (elem_sty == .i64) masked else try self.func.appendInst(self.gpa, self.cur_bb, .trunc, elem_sty, .{ .un = .{ .a = masked } });
                            self.vals[bi] = .{ .scalar = res };
                            continue;
                        }
                        const off: u64 = elem_idx * val_ty.abiSize(zcu);
                        const off_i32 = std.math.cast(i32, off) orelse return self.fail("vec_elem_load_off");
                        const flags = subFlags(memFlagsForAlign(align_b, ptr_ty.isVolatilePtr(zcu)), off);
                        self.vals[bi] = try self.emitLoadVal(base_ptr_id, off_i32, val_ty, flags);
                        continue;
                    }
                    if (self.isSupportedPackedPtr(ptr_ty)) {
                        self.vals[bi] = try self.lowerPackedLoad(ty_op.operand, ptr_ty, val_ty);
                        continue;
                    }
                    if (self.isPushConstPtr(ptr_ty)) {
                        if (!self.is_spirv_kernel) return self.fail("push_const_non_kernel");
                        const sty = self.mapScalarType(val_ty) orelse return self.fail("push_const_load_ty");
                        // Restrict frontend push-constant loads to 32/64-bit scalars and pointers;
                        // sub-word types (bool/i8/i16) risk adjacent-byte bleed or unmasked ABI layout.
                        switch (sty) {
                            .i32, .i64, .f32, .f64, .ptr => {},
                            else => return self.fail("push_const_load_ty"),
                        }
                        const byte_off = switch (try self.lowerRef(ty_op.operand)) {
                            .push_const_ptr => |off| off,
                            else => return self.fail("push_const_load_origin"),
                        };
                        const id = try self.func.appendInst(self.gpa, self.cur_bb, .gpu_push_const, sty, .{
                            .gpu_push_const = byte_off,
                        });
                        self.vals[bi] = .{ .scalar = id };
                        continue;
                    }
                    if (self.isSharedPtr(ptr_ty)) {
                        if (!self.is_spirv_kernel) return self.fail("shared_non_kernel");
                        const sty = self.mapScalarType(val_ty) orelse return self.fail("shared_load_ty");
                        if (sty == .void or sty.isVector() or sty == .i128) return self.fail("shared_load_ty");
                        const sp = switch (try self.lowerRef(ty_op.operand)) {
                            .shared_ptr => |s| s,
                            else => return self.fail("shared_load_origin"),
                        };
                        const slot = self.func.gpu_shared_slots.items[sp.slot.index()];
                        if (sty == .i1 and slot.elem_ty != .i8) return self.fail("shared_load_ty");
                        if (sty != .i1 and sty.byteSize(self.target) != slot.elem_ty.byteSize(self.target)) {
                            return self.fail("shared_load_ty");
                        }
                        const flags = try self.memFlagsForSharedPtr(ptr_ty);
                        self.vals[bi] = try self.emitLoadVal(sp.ptr, 0, val_ty, flags);
                        continue;
                    }
                    if (!self.isSupportedScalarPtr(ptr_ty)) return self.fail("load_ptr_ty");
                    const flags = try self.memFlagsForPtr(ptr_ty);
                    const ptr_id = try self.lowerScalarRef(ty_op.operand);
                    self.vals[bi] = try self.emitLoadValOpts(ptr_id, 0, val_ty, flags, self.prefer_wide_load[bi]);
                },
                .atomic_load => {
                    const al = datas[bi].atomic_load;
                    const ptr_ty = self.air.typeOf(al.ptr, ip);
                    const val_ty = self.air.typeOfIndex(inst, ip);
                    if (!self.isSupportedScalarPtr(ptr_ty)) return self.fail("atomic_load_ptr");
                    if (!val_ty.hasRuntimeBits(zcu)) {
                        self.vals[bi] = .void;
                        continue;
                    }
                    const sty = self.mapScalarType(val_ty) orelse return self.fail("atomic_load_ty");
                    if (sty.isVector() or sty == .i128) return self.fail("atomic_load_sty");
                    var flags = try self.memFlagsForPtr(ptr_ty);
                    if (flags.alignment() < sty.byteSize(self.target)) return self.fail("atomic_load_align");
                    flags.is_atomic = true;
                    flags.ordering = mapAtomicOrder(al.order);
                    const ptr_id = try self.lowerScalarRef(al.ptr);
                    if (sty == .i1) {
                        // Lower atomic `bool`/`enum(u1)` loads as a 1-byte atomic load (`ldarb` on AArch64,
                        // `mov` on x86_64) followed by `trunc` to `.i1` so the SSA value stays canonical 0/1.
                        const ld = try self.func.appendInst(self.gpa, self.cur_bb, .load, .i8, .{
                            .load = .{ .ptr = ptr_id, .off = 0, .flags = flags },
                        });
                        const tr = try self.func.appendInst(self.gpa, self.cur_bb, .trunc, .i1, .{
                            .un = .{ .a = ld },
                        });
                        self.vals[bi] = .{ .scalar = tr };
                    } else if (sty == .f32 or sty == .f64) {
                        // Lower atomic float loads via bit-exact integer atomic loads so hardware
                        // backends only need GP atomic paths (`ldar` / aligned `mov`).
                        const int_sty: ScalarType = if (sty == .f32) .i32 else .i64;
                        const ld = try self.func.appendInst(self.gpa, self.cur_bb, .load, int_sty, .{
                            .load = .{ .ptr = ptr_id, .off = 0, .flags = flags },
                        });
                        const flt = try self.func.appendInst(self.gpa, self.cur_bb, .bitcast, sty, .{
                            .un = .{ .a = ld },
                        });
                        self.vals[bi] = .{ .scalar = flt };
                    } else {
                        const ld = try self.func.appendInst(self.gpa, self.cur_bb, .load, sty, .{
                            .load = .{ .ptr = ptr_id, .off = 0, .flags = flags },
                        });
                        self.vals[bi] = .{ .scalar = ld };
                    }
                },
                .store, .store_safe => {
                    const bin = datas[bi].bin_op;
                    const ptr_ty = self.air.typeOf(bin.lhs, ip);
                    const val_ty = self.air.typeOf(bin.rhs, ip);
                    if (!val_ty.hasRuntimeBits(zcu)) {
                        self.vals[bi] = .void;
                        continue;
                    }
                    if (self.isVectorElemPtr(ptr_ty)) {
                        const info = ptr_ty.ptrInfo(zcu);
                        const elem_ty = ptr_ty.childType(zcu);
                        if (val_ty.toIntern() != elem_ty.toIntern()) return self.fail("vec_elem_store_ty");
                        if (tag == .store and !ptr_ty.isVolatilePtr(zcu)) {
                            if (bin.rhs.toInterned()) |rhs_ip| {
                                if (Value.fromInterned(rhs_ip).isUndef(zcu)) {
                                    self.vals[bi] = .void;
                                    continue;
                                }
                            }
                        }
                        const elem_idx: u64 = @backingInt(info.flags.vector_index);
                        const align_b = ptr_ty.ptrAlignment(zcu).toByteUnits() orelse 1;
                        const base_ptr_id = try self.lowerScalarRef(bin.lhs);
                        const rhs = try self.lowerRef(bin.rhs);
                        if (val_ty.abiSize(zcu) * 8 != val_ty.bitSize(zcu)) {
                            const ob = self.packedVecElemBits(val_ty) orelse return self.fail("vec_elem_store_ty");
                            const elem_sty = self.mapScalarType(val_ty) orelse return self.fail("vec_elem_store_ty");
                            const store_sty = packedStoreStyForBits(@as(u64, info.packed_offset.host_size) * ob) orelse return self.fail("vec_elem_store_ty");
                            const raw_rhs = if (rhs == .scalar) rhs.scalar else return self.fail("vec_elem_store_ty");
                            const val_id = try self.resolveSafeVal(tag == .store_safe, raw_rhs);
                            const val64 = if (elem_sty == .i64) val_id else try self.func.appendInst(self.gpa, self.cur_bb, .zext, .i64, .{ .un = .{ .a = val_id } });
                            const flags = memFlagsForAlign(align_b, ptr_ty.isVolatilePtr(zcu));
                            const cur = try self.func.appendInst(self.gpa, self.cur_bb, .load, store_sty, .{
                                .load = .{ .ptr = base_ptr_id, .off = 0, .flags = flags },
                            });
                            const cur64 = if (store_sty == .i64) cur else try self.func.appendInst(self.gpa, self.cur_bb, .zext, .i64, .{ .un = .{ .a = cur } });
                            const bit_off = elem_idx * ob;
                            const lane_mask: u64 = (@as(u64, 1) << @intCast(ob)) - 1;
                            const clr_c = try self.func.addIconst(self.gpa, self.cur_bb, .i64, ~(lane_mask << @intCast(bit_off)));
                            const cleared = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, .i64, .{ .bin = .{ .a = cur64, .b = clr_c } });
                            const m_c = try self.func.addIconst(self.gpa, self.cur_bb, .i64, lane_mask);
                            const masked_val = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, .i64, .{ .bin = .{ .a = val64, .b = m_c } });
                            const placed = if (bit_off == 0) masked_val else blk: {
                                const sh = try self.func.addIconst(self.gpa, self.cur_bb, .i64, bit_off);
                                break :blk try self.func.appendInst(self.gpa, self.cur_bb, .shl, .i64, .{ .bin = .{ .a = masked_val, .b = sh } });
                            };
                            const merged = try self.func.appendInst(self.gpa, self.cur_bb, .bit_or, .i64, .{ .bin = .{ .a = cleared, .b = placed } });
                            const out_val = if (store_sty == .i64) merged else try self.func.appendInst(self.gpa, self.cur_bb, .trunc, store_sty, .{ .un = .{ .a = merged } });
                            _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
                                .store = .{ .ptr = base_ptr_id, .val = out_val, .off = 0, .flags = flags },
                            });
                            self.vals[bi] = .void;
                            continue;
                        }
                        const off: u64 = elem_idx * val_ty.abiSize(zcu);
                        const off_i32 = std.math.cast(i32, off) orelse return self.fail("vec_elem_store_off");
                        const flags = subFlags(memFlagsForAlign(align_b, ptr_ty.isVolatilePtr(zcu)), off);
                        try self.emitStoreVal(base_ptr_id, off_i32, val_ty, rhs, flags, tag == .store_safe);
                        self.vals[bi] = .void;
                        continue;
                    }
                    if (self.isSupportedPackedPtr(ptr_ty)) {
                        try self.lowerPackedStore(bin.lhs, ptr_ty, bin.rhs, val_ty, tag == .store_safe);
                        self.vals[bi] = .void;
                        continue;
                    }
                    if (self.isSharedPtr(ptr_ty)) {
                        if (!self.is_spirv_kernel) return self.fail("shared_non_kernel");
                        const sty = self.mapScalarType(val_ty) orelse return self.fail("shared_store_ty");
                        if (sty == .void or sty.isVector() or sty == .i128) return self.fail("shared_store_ty");
                        const sp = switch (try self.lowerRef(bin.lhs)) {
                            .shared_ptr => |s| s,
                            else => return self.fail("shared_store_origin"),
                        };
                        const slot = self.func.gpu_shared_slots.items[sp.slot.index()];
                        if (sty == .i1 and slot.elem_ty != .i8) return self.fail("shared_store_ty");
                        if (sty != .i1 and sty.byteSize(self.target) != slot.elem_ty.byteSize(self.target)) {
                            return self.fail("shared_store_ty");
                        }
                        const flags = try self.memFlagsForSharedPtr(ptr_ty);
                        const rhs = try self.lowerRef(bin.rhs);
                        try self.emitStoreVal(sp.ptr, 0, val_ty, rhs, flags, tag == .store_safe);
                        self.vals[bi] = .void;
                        continue;
                    }
                    if (!self.isSupportedScalarPtr(ptr_ty)) return self.fail("store_ptr_ty");
                    const is_safe = tag == .store_safe;
                    const flags = try self.memFlagsForPtr(ptr_ty);
                    // In unsafe/ReleaseFast (`.store`, NOT `.store_safe`), storing `undefined` through
                    // a non-volatile pointer is a no-op (matching `lowerMemset` and `storeInternedConstInto`).
                    // Volatile stores and `.store_safe` (which writes `0xaa` poison) are NEVER skipped.
                    if (!is_safe and !flags.is_volatile) {
                        if (bin.rhs.toInterned()) |rhs_ip| {
                            if (Value.fromInterned(rhs_ip).isUndef(zcu)) {
                                self.vals[bi] = .void;
                                continue;
                            }
                        }
                    }
                    const ptr_id = try self.lowerScalarRef(bin.lhs);
                    if (bin.rhs.toInterned()) |rhs_ip| {
                        if (self.isSupportedMemType(val_ty)) {
                            try self.storeInternedConstInto(ptr_id, 0, rhs_ip, flags, is_safe);
                            self.vals[bi] = .void;
                            continue;
                        }
                    }
                    const rhs = try self.lowerRef(bin.rhs);
                    try self.emitStoreVal(ptr_id, 0, val_ty, rhs, flags, is_safe);
                    self.vals[bi] = .void;
                },
                .atomic_store_unordered, .atomic_store_monotonic, .atomic_store_release, .atomic_store_seq_cst => {
                    // On AArch64, `stlr`/`ldar` are RCsc primitives that provide sequential
                    // consistency directly; on x86_64, `seq_cst` stores emit `xchg [mem], r10`
                    // (implicit `LOCK` prefix = full StoreLoad barrier). Other targets stay fail-closed.
                    if (tag == .atomic_store_seq_cst and !self.isAarch64() and !self.isX86_64()) return self.fail("atomic_store_seq_cst");
                    const bin = datas[bi].bin_op;
                    const ptr_ty = self.air.typeOf(bin.lhs, ip);
                    const val_ty = self.air.typeOf(bin.rhs, ip);
                    if (!self.isSupportedScalarPtr(ptr_ty)) return self.fail("atomic_store_ptr");
                    if (!val_ty.hasRuntimeBits(zcu)) {
                        self.vals[bi] = .void;
                        continue;
                    }
                    const sty = self.mapScalarType(val_ty) orelse return self.fail("atomic_store_ty");
                    if (sty.isVector() or sty == .i128) return self.fail("atomic_store_sty");
                    var flags = try self.memFlagsForPtr(ptr_ty);
                    if (flags.alignment() < sty.byteSize(self.target)) return self.fail("atomic_store_align");
                    flags.is_atomic = true;
                    flags.ordering = switch (tag) {
                        .atomic_store_unordered => .unordered,
                        .atomic_store_monotonic => .monotonic,
                        .atomic_store_release => .release,
                        .atomic_store_seq_cst => .seq_cst,
                        else => unreachable,
                    };
                    const ptr_id = try self.lowerScalarRef(bin.lhs);
                    const val_id = try self.lowerScalarRef(bin.rhs);
                    if (sty == .i1) {
                        // Lower atomic `bool`/`enum(u1)` stores by zero-extending to `.i8` and
                        // issuing a 1-byte atomic store (`stlrb` on AArch64, `mov`/`xchg` on x86_64).
                        const ext = try self.func.appendInst(self.gpa, self.cur_bb, .zext, .i8, .{
                            .un = .{ .a = val_id },
                        });
                        _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
                            .store = .{ .ptr = ptr_id, .val = ext, .off = 0, .flags = flags },
                        });
                    } else if (sty == .f32 or sty == .f64) {
                        // Bitcast floats to 32/64-bit GP integers so `xchg`/`stlr` operate on GPRs.
                        const int_sty: ScalarType = if (sty == .f32) .i32 else .i64;
                        const bits_id = try self.func.appendInst(self.gpa, self.cur_bb, .bitcast, int_sty, .{
                            .un = .{ .a = val_id },
                        });
                        _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
                            .store = .{ .ptr = ptr_id, .val = bits_id, .off = 0, .flags = flags },
                        });
                    } else {
                        _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
                            .store = .{ .ptr = ptr_id, .val = val_id, .off = 0, .flags = flags },
                        });
                    }
                    self.vals[bi] = .void;
                },
                .memcpy, .memmove => {
                    const bin = datas[bi].bin_op;
                    try self.lowerMemcopy(bin.lhs, bin.rhs, tag == .memmove);
                    self.vals[bi] = .void;
                },
                .memset, .memset_safe => {
                    const bin = datas[bi].bin_op;
                    try self.lowerMemset(bin.lhs, bin.rhs, tag == .memset_safe);
                    self.vals[bi] = .void;
                },
                .add, .add_wrap, .add_optimized, .sub, .sub_wrap, .sub_optimized, .mul, .mul_wrap, .mul_optimized => {
                    const bin = datas[bi].bin_op;
                    const ty = self.air.typeOf(bin.lhs, ip);
                    if (self.is128Int(ty)) {
                        self.vals[bi] = try self.lowerArith128(tag, ty, bin.lhs, bin.rhs);
                        continue;
                    }
                    if (self.mapVectorType(ty)) |vt| {
                        const target = zcu.getTarget();
                        const vec_mul_ok = target.cpu.arch == .x86_64 and switch (vt.elem) {
                            .f32, .f64, .i16 => true,
                            .i32 => vt.sty == .v256 or target.cpu.has(.x86, .sse4_1) or target.cpu.has(.x86, .avx),
                            else => false,
                        };
                        if ((tag == .mul or tag == .mul_wrap or tag == .mul_optimized) and !vec_mul_ok) {
                            const len: usize = @intCast(ty.vectorLen(zcu));
                            const elem_sty = vt.elem.scalarType();
                            const elem_bytes = vt.elem.byteSize();
                            const a_val = try self.lowerRef(bin.lhs);
                            const b_val = try self.lowerRef(bin.rhs);
                            const a_ptr = try self.ensureMemPtr(a_val, ty);
                            const b_ptr = try self.ensureMemPtr(b_val, ty);
                            const dst_ptr = try self.allocSlotForType(ty);
                            const al = ty.abiAlignment(zcu).toByteUnits() orelse 1;
                            const base_flags = memFlagsForAlign(al, false);
                            for (0..len) |idx| {
                                const off: u64 = @as(u64, idx) * elem_bytes;
                                const fl = subFlags(base_flags, off);
                                const ea = try self.func.appendInst(self.gpa, self.cur_bb, .load, elem_sty, .{
                                    .load = .{ .ptr = a_ptr, .off = @intCast(off), .flags = fl },
                                });
                                const eb = try self.func.appendInst(self.gpa, self.cur_bb, .load, elem_sty, .{
                                    .load = .{ .ptr = b_ptr, .off = @intCast(off), .flags = fl },
                                });
                                const er = try self.func.appendInst(self.gpa, self.cur_bb, .mul, elem_sty, .{
                                    .bin = .{ .a = ea, .b = eb },
                                });
                                _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
                                    .store = .{ .ptr = dst_ptr, .val = er, .off = @intCast(off), .flags = fl },
                                });
                            }
                            self.vals[bi] = try self.emitLoadVal(dst_ptr, 0, ty, base_flags);
                            continue;
                        }
                        const vop: ir.VecBinOp = switch (tag) {
                            .add, .add_wrap, .add_optimized => .add,
                            .sub, .sub_wrap, .sub_optimized => .sub,
                            .mul, .mul_wrap, .mul_optimized => .mul,
                            else => unreachable,
                        };
                        const a = try self.lowerScalarRef(bin.lhs);
                        const b = try self.lowerScalarRef(bin.rhs);
                        const id = try self.func.appendInst(self.gpa, self.cur_bb, .vbin, vt.sty, .{
                            .vbin = .{ .op = vop, .elem = vt.elem, .a = a, .b = b },
                        });
                        self.vals[bi] = .{ .scalar = id };
                        continue;
                    }
                    if (self.wideIntVecInfo(ty)) |wv| {
                        const sop: ir.Opcode = switch (tag) {
                            .add, .add_wrap, .add_optimized => .add,
                            .sub, .sub_wrap, .sub_optimized => .sub,
                            .mul, .mul_wrap, .mul_optimized => .mul,
                            else => unreachable,
                        };
                        const a_val = try self.lowerRef(bin.lhs);
                        const b_val = try self.lowerRef(bin.rhs);
                        const a_ptr = try self.ensureMemPtr(a_val, ty);
                        const b_ptr = try self.ensureMemPtr(b_val, ty);
                        const dst_ptr = try self.allocSlotForType(ty);
                        const al = ty.abiAlignment(zcu).toByteUnits() orelse 1;
                        const base_flags = memFlagsForAlign(al, false);
                        for (0..wv.len) |idx| {
                            const off: u64 = @as(u64, idx) * wv.elem_bytes;
                            const fl = subFlags(base_flags, off);
                            const ea = try self.func.appendInst(self.gpa, self.cur_bb, .load, wv.elem_sty, .{
                                .load = .{ .ptr = a_ptr, .off = @intCast(off), .flags = fl },
                            });
                            const eb = try self.func.appendInst(self.gpa, self.cur_bb, .load, wv.elem_sty, .{
                                .load = .{ .ptr = b_ptr, .off = @intCast(off), .flags = fl },
                            });
                            const er = try self.func.appendInst(self.gpa, self.cur_bb, sop, wv.elem_sty, .{
                                .bin = .{ .a = ea, .b = eb },
                            });
                            _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
                                .store = .{ .ptr = dst_ptr, .val = er, .off = @intCast(off), .flags = fl },
                            });
                        }
                        self.vals[bi] = .{ .mem = .{ .ptr = dst_ptr, .ty = ty } };
                        continue;
                    }
                    if (self.packedIntVecInfo(ty)) |pv| {
                        const sop: ir.Opcode = switch (tag) {
                            .add, .add_wrap, .add_optimized => .add,
                            .sub, .sub_wrap, .sub_optimized => .sub,
                            .mul, .mul_wrap, .mul_optimized => .mul,
                            else => unreachable,
                        };
                        const a_val = try self.lowerRef(bin.lhs);
                        const b_val = try self.lowerRef(bin.rhs);
                        const a_ptr = try self.ensureMemPtr(a_val, ty);
                        const b_ptr = try self.ensureMemPtr(b_val, ty);
                        const dst_ptr = try self.allocSlotForType(ty);
                        const al = ty.abiAlignment(zcu).toByteUnits() orelse 1;
                        const base_flags = memFlagsForAlign(al, false);
                        const raw_a = try self.func.appendInst(self.gpa, self.cur_bb, .load, pv.store_sty, .{
                            .load = .{ .ptr = a_ptr, .off = 0, .flags = base_flags },
                        });
                        const raw_b = try self.func.appendInst(self.gpa, self.cur_bb, .load, pv.store_sty, .{
                            .load = .{ .ptr = b_ptr, .off = 0, .flags = base_flags },
                        });
                        const a64 = if (pv.store_sty == .i64) raw_a else try self.func.appendInst(self.gpa, self.cur_bb, .zext, .i64, .{ .un = .{ .a = raw_a } });
                        const b64 = if (pv.store_sty == .i64) raw_b else try self.func.appendInst(self.gpa, self.cur_bb, .zext, .i64, .{ .un = .{ .a = raw_b } });
                        const lane_mask: u64 = (@as(u64, 1) << @intCast(pv.elem_bits)) - 1;
                        const mask_c = try self.func.addIconst(self.gpa, self.cur_bb, .i64, lane_mask);
                        var acc = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 0);
                        for (0..pv.len) |idx| {
                            const bit_off: u64 = @as(u64, idx) * pv.elem_bits;
                            const ea_s = if (bit_off == 0) a64 else blk: {
                                const sh = try self.func.addIconst(self.gpa, self.cur_bb, .i64, bit_off);
                                break :blk try self.func.appendInst(self.gpa, self.cur_bb, .shr_u, .i64, .{ .bin = .{ .a = a64, .b = sh } });
                            };
                            const eb_s = if (bit_off == 0) b64 else blk: {
                                const sh = try self.func.addIconst(self.gpa, self.cur_bb, .i64, bit_off);
                                break :blk try self.func.appendInst(self.gpa, self.cur_bb, .shr_u, .i64, .{ .bin = .{ .a = b64, .b = sh } });
                            };
                            const ea = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, .i64, .{ .bin = .{ .a = ea_s, .b = mask_c } });
                            const eb = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, .i64, .{ .bin = .{ .a = eb_s, .b = mask_c } });
                            const er_raw = try self.func.appendInst(self.gpa, self.cur_bb, sop, .i64, .{ .bin = .{ .a = ea, .b = eb } });
                            const er = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, .i64, .{ .bin = .{ .a = er_raw, .b = mask_c } });
                            const placed = if (bit_off == 0) er else blk: {
                                const sh = try self.func.addIconst(self.gpa, self.cur_bb, .i64, bit_off);
                                break :blk try self.func.appendInst(self.gpa, self.cur_bb, .shl, .i64, .{ .bin = .{ .a = er, .b = sh } });
                            };
                            acc = try self.func.appendInst(self.gpa, self.cur_bb, .bit_or, .i64, .{ .bin = .{ .a = acc, .b = placed } });
                        }
                        const out_val = if (pv.store_sty == .i64) acc else try self.func.appendInst(self.gpa, self.cur_bb, .trunc, pv.store_sty, .{ .un = .{ .a = acc } });
                        _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
                            .store = .{ .ptr = dst_ptr, .val = out_val, .off = 0, .flags = base_flags },
                        });
                        self.vals[bi] = .{ .mem = .{ .ptr = dst_ptr, .ty = ty } };
                        continue;
                    }
                    if (self.isScalarF16(ty)) {
                        const a = try self.emitF16ToF32(try self.lowerScalarRef(bin.lhs));
                        const b = try self.emitF16ToF32(try self.lowerScalarRef(bin.rhs));
                        const op: ir.Opcode = switch (tag) {
                            .add, .add_wrap, .add_optimized => .fadd,
                            .sub, .sub_wrap, .sub_optimized => .fsub,
                            .mul, .mul_wrap, .mul_optimized => .fmul,
                            else => unreachable,
                        };
                        const res_f32 = try self.func.appendInst(self.gpa, self.cur_bb, op, .f32, .{ .bin = .{ .a = a, .b = b } });
                        self.vals[bi] = .{ .scalar = try self.emitFloatToF16(res_f32, .f32) };
                        continue;
                    }
                    if (self.isA64F80(ty) or self.isA64F128(ty)) {
                        const is_f80 = self.isA64F80(ty);
                        const sym_name: [:0]const u8 = switch (tag) {
                            .add, .add_wrap, .add_optimized => if (is_f80) "__addxf3" else "__addtf3",
                            .sub, .sub_wrap, .sub_optimized => if (is_f80) "__subxf3" else "__subtf3",
                            .mul, .mul_wrap, .mul_optimized => if (is_f80) "__mulxf3" else "__multf3",
                            else => unreachable,
                        };
                        const a = try self.lowerRef(bin.lhs);
                        const b = try self.lowerRef(bin.rhs);
                        if (a != .pair128 or b != .pair128) return self.fail("arith_soft_float_val");
                        self.vals[bi] = try self.emitA64SoftFloatBinLibcall(sym_name, is_f80, a.pair128, b.pair128);
                        continue;
                    }
                    const sty = self.mapScalarType(ty) orelse return self.fail("arith_ty");
                    const a = try self.lowerScalarRef(bin.lhs);
                    const b = try self.lowerScalarRef(bin.rhs);
                    const op: ir.Opcode = if (sty.isFloat()) switch (tag) {
                        .add, .add_wrap, .add_optimized => .fadd,
                        .sub, .sub_wrap, .sub_optimized => .fsub,
                        .mul, .mul_wrap, .mul_optimized => .fmul,
                        else => unreachable,
                    } else if (sty.isInt()) switch (tag) {
                        .add, .add_wrap, .add_optimized => .add,
                        .sub, .sub_wrap, .sub_optimized => .sub,
                        .mul, .mul_wrap, .mul_optimized => .mul,
                        else => unreachable,
                    } else return self.fail("arith_op");
                    var id = try self.func.appendInst(self.gpa, self.cur_bb, op, sty, .{ .bin = .{ .a = a, .b = b } });
                    if (sty.isInt()) {
                        id = try self.canonOddIfNeeded(id, ty, sty);
                    }
                    self.vals[bi] = .{ .scalar = id };
                },
                .add_safe, .sub_safe => {
                    const bin = datas[bi].bin_op;
                    self.vals[bi] = try self.lowerSafeAddSub(tag, bin.lhs, bin.rhs);
                },
                .mul_safe => {
                    const bin = datas[bi].bin_op;
                    self.vals[bi] = try self.lowerSafeMul(bin.lhs, bin.rhs);
                },
                .atomic_rmw => {
                    if (!self.isAarch64() and !self.isX86_64() and !self.is_spirv_kernel) return self.fail("atomic_rmw");
                    const pl_op = datas[bi].pl_op;
                    const extra = self.air.extraData(Air.AtomicRmw, pl_op.payload).data;
                    const ptr_ty = self.air.typeOf(pl_op.operand, ip);
                    const val_ty = self.air.typeOfIndex(inst, ip);
                    if (!self.isSupportedScalarPtr(ptr_ty)) return self.fail("atomic_rmw_ptr");
                    if (!val_ty.hasRuntimeBits(zcu)) {
                        self.vals[bi] = .void;
                        continue;
                    }
                    if (self.oddUnsignedBits(val_ty) != null or self.oddSignedBits(val_ty) != null) return self.fail("atomic_rmw_odd");
                    const sty = self.mapScalarType(val_ty) orelse return self.fail("atomic_rmw_ty");
                    var flags = try self.memFlagsForPtr(ptr_ty);
                    if (flags.alignment() < sty.byteSize(self.target)) return self.fail("atomic_rmw_align");
                    flags.is_atomic = true;
                    flags.ordering = mapAtomicOrder(extra.ordering());
                    if (self.is_spirv_kernel) {
                        if (sty != .i32 and sty != .i64) return self.fail("atomic_rmw_gpu_ty");
                        // PTX `atom.global.*` emitted by ZestSSA carries no acquire/release/seq_cst
                        // scope or ordering qualifiers, so only unordered/monotonic map faithfully.
                        const ord = extra.ordering();
                        if (ord != .unordered and ord != .monotonic) return self.fail("atomic_rmw_gpu_ordering");
                        // Require proven global address space so local/shared/generic pointers never
                        // emit `atom.global.*` and fault on GPU silicon.
                        if (flags.addr_space != .global) return self.fail("atomic_rmw_gpu_addrspace");
                        const signed = self.isSignedIntType(val_ty);
                        const gpu_op: ir.GpuAtomicOp = switch (extra.op()) {
                            .Xchg => .xchg,
                            .Add => .add,
                            .Max => if (signed) return self.fail("atomic_rmw_gpu_signed") else .max,
                            .Min => if (signed) return self.fail("atomic_rmw_gpu_signed") else .min,
                            else => return self.fail("atomic_rmw_gpu_op"),
                        };
                        const ptr_id = try self.lowerScalarRef(pl_op.operand);
                        const val_id = try self.lowerScalarRef(extra.operand);
                        const old = try self.func.appendInst(self.gpa, self.cur_bb, .gpu_atomic, sty, .{
                            .gpu_atomic = .{ .op = gpu_op, .flags = flags, .ptr = ptr_id, .val = val_id },
                        });
                        self.vals[bi] = .{ .scalar = old };
                        continue;
                    }
                    switch (sty) {
                        .i1 => switch (extra.op()) {
                            // `bool` in memory is 1 byte (`0`/`1`); only operations closed on `{0, 1}`
                            // can safely execute as 8-bit RMW without writing non-canonical bytes.
                            .Xchg, .And, .Or, .Xor => {},
                            else => return self.fail("atomic_rmw_sty"),
                        },
                        .i8, .i16, .i32, .i64 => {},
                        .ptr => if (extra.op() != .Xchg) return self.fail("atomic_rmw_ptr_op"),
                        .f32, .f64 => if (extra.op() != .Xchg) return self.fail("atomic_rmw_float_op"),
                        else => return self.fail("atomic_rmw_sty"),
                    }
                    const signed = self.isSignedIntType(val_ty);
                    const op: ir.AtomicRmwOp = switch (extra.op()) {
                        .Xchg => .xchg,
                        .Add => .add,
                        .Sub => .sub,
                        .And => .bit_and,
                        .Nand => .bit_nand,
                        .Or => .bit_or,
                        .Xor => .bit_xor,
                        .Max => if (signed) .max_s else .max_u,
                        .Min => if (signed) .min_s else .min_u,
                    };
                    const ptr_id = try self.lowerScalarRef(pl_op.operand);
                    const val_id = try self.lowerScalarRef(extra.operand);
                    if (sty == .i1) {
                        const val_i8 = try self.func.appendInst(self.gpa, self.cur_bb, .zext, .i8, .{ .un = .{ .a = val_id } });
                        const old_i8 = try self.func.appendInst(self.gpa, self.cur_bb, .atomic_rmw, .i8, .{
                            .atomic_rmw = .{ .op = op, .flags = flags, .ptr = ptr_id, .val = val_i8 },
                        });
                        const old_i1 = try self.func.appendInst(self.gpa, self.cur_bb, .trunc, .i1, .{ .un = .{ .a = old_i8 } });
                        self.vals[bi] = .{ .scalar = old_i1 };
                    } else if (sty == .f32 or sty == .f64) {
                        const int_sty: ScalarType = if (sty == .f32) .i32 else .i64;
                        const val_int = try self.func.appendInst(self.gpa, self.cur_bb, .bitcast, int_sty, .{ .un = .{ .a = val_id } });
                        const old_int = try self.func.appendInst(self.gpa, self.cur_bb, .atomic_rmw, int_sty, .{
                            .atomic_rmw = .{ .op = op, .flags = flags, .ptr = ptr_id, .val = val_int },
                        });
                        const old_flt = try self.func.appendInst(self.gpa, self.cur_bb, .bitcast, sty, .{ .un = .{ .a = old_int } });
                        self.vals[bi] = .{ .scalar = old_flt };
                    } else {
                        const old = try self.func.appendInst(self.gpa, self.cur_bb, .atomic_rmw, sty, .{
                            .atomic_rmw = .{ .op = op, .flags = flags, .ptr = ptr_id, .val = val_id },
                        });
                        self.vals[bi] = .{ .scalar = old };
                    }
                },
                .cmpxchg_weak, .cmpxchg_strong => {
                    const arch = self.zcu.getTarget().cpu.arch;
                    if (!self.isAarch64() and !(arch == .x86_64 and !self.is_spirv_kernel)) return self.fail("cmpxchg");
                    const ty_pl = datas[bi].ty_pl;
                    const extra = self.air.extraData(Air.Cmpxchg, ty_pl.payload).data;
                    const ptr_ty = self.air.typeOf(extra.ptr, ip);
                    const opt_ty = self.air.typeOfIndex(inst, ip);
                    if (opt_ty.zigTypeTag(zcu) != .optional) return self.fail("cmpxchg_res_ty");
                    if (!self.isSupportedScalarPtr(ptr_ty)) return self.fail("cmpxchg_ptr");
                    const val_ty = ptr_ty.childType(zcu);
                    if (!val_ty.hasRuntimeBits(zcu)) {
                        // Zero-sized cmpxchg always succeeds and returns `null`.
                        // Non-payload optionals (`?void` / `?struct {}`) are stored as `.mem`
                        // with a 1-byte `is_non_null` flag at offset 0.
                        if (opt_ty.optionalReprIsPayload(zcu)) return self.fail("cmpxchg_zst");
                        const slot_ptr = try self.allocSlotForType(opt_ty);
                        const al = opt_ty.abiAlignment(zcu).toByteUnits() orelse 1;
                        const opt_flags = memFlagsForAlign(al, false);
                        const zero = try self.func.addIconst(self.gpa, self.cur_bb, .i8, 0);
                        _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
                            .store = .{ .ptr = slot_ptr, .val = zero, .off = 0, .flags = opt_flags },
                        });
                        self.vals[bi] = .{ .mem = .{ .ptr = slot_ptr, .ty = opt_ty } };
                        continue;
                    }
                    if (self.oddUnsignedBits(val_ty) != null or self.oddSignedBits(val_ty) != null) return self.fail("cmpxchg_odd");
                    const sty = self.mapScalarType(val_ty) orelse return self.fail("cmpxchg_ty");
                    switch (sty) {
                        .i1, .i8, .i16, .i32, .i64, .ptr => {},
                        else => return self.fail("cmpxchg_sty"),
                    }
                    var flags = try self.memFlagsForPtr(ptr_ty);
                    if (flags.alignment() < sty.byteSize(self.target)) return self.fail("cmpxchg_align");
                    flags.is_atomic = true;
                    flags.ordering = combineCmpxchgOrder(
                        mapAtomicOrder(extra.successOrder()),
                        mapAtomicOrder(extra.failureOrder()),
                    );
                    const ptr_id = try self.lowerScalarRef(extra.ptr);
                    const exp_id = try self.lowerScalarRef(extra.expected_value);
                    const new_id = try self.lowerScalarRef(extra.new_value);
                    // Lower atomic `bool`/`enum(u1)` cmpxchg via a 1-byte `.i8` `atomic_cmpxchg`,
                    // comparing the raw `.i8` result against zero-extended `expected` so any
                    // non-canonical byte in memory still reports failure.
                    const cmpxchg_sty: ScalarType = if (sty == .i1) .i8 else sty;
                    const exp_cmp = if (sty == .i1)
                        try self.func.appendInst(self.gpa, self.cur_bb, .zext, .i8, .{ .un = .{ .a = exp_id } })
                    else
                        exp_id;
                    const new_cmp = if (sty == .i1)
                        try self.func.appendInst(self.gpa, self.cur_bb, .zext, .i8, .{ .un = .{ .a = new_id } })
                    else
                        new_id;
                    const old_cmp = try self.func.appendInst(self.gpa, self.cur_bb, .atomic_cmpxchg, cmpxchg_sty, .{
                        .atomic_cmpxchg = .{
                            .is_weak = (tag == .cmpxchg_weak),
                            .flags = flags,
                            .ptr = ptr_id,
                            .expected = exp_cmp,
                            .new_val = new_cmp,
                        },
                    });
                    const old = if (sty == .i1)
                        try self.func.appendInst(self.gpa, self.cur_bb, .trunc, .i1, .{ .un = .{ .a = old_cmp } })
                    else
                        old_cmp;
                    if (opt_ty.optionalReprIsPayload(zcu)) {
                        const ok = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{
                            .icmp = .{ .cond = .eq, .a = old_cmp, .b = exp_cmp },
                        });
                        const zero = if (sty == .ptr) blk: {
                            const zero_int = try self.func.addIconst(self.gpa, self.cur_bb, self.ptrIntTy(), 0);
                            break :blk try self.func.appendInst(self.gpa, self.cur_bb, .int_to_ptr, .ptr, .{ .un = .{ .a = zero_int } });
                        } else try self.func.addIconst(self.gpa, self.cur_bb, sty, 0);
                        const res = try self.func.appendInst(self.gpa, self.cur_bb, .select, sty, .{
                            .select = .{ .cond = ok, .t = zero, .f = old },
                        });
                        self.vals[bi] = .{ .scalar = res };
                    } else {
                        const slot_ptr = try self.allocSlotForType(opt_ty);
                        const al = opt_ty.abiAlignment(zcu).toByteUnits() orelse 1;
                        const opt_flags = memFlagsForAlign(al, false);
                        _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
                            .store = .{ .ptr = slot_ptr, .val = old, .off = 0, .flags = opt_flags },
                        });
                        const child_size = val_ty.abiSize(zcu);
                        if (child_size > std.math.maxInt(i32)) return self.fail("cmpxchg_opt_off");
                        const failed = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{
                            .icmp = .{ .cond = .ne, .a = old_cmp, .b = exp_cmp },
                        });
                        const tag_u8 = try self.func.appendInst(self.gpa, self.cur_bb, .zext, .i8, .{ .un = .{ .a = failed } });
                        _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
                            .store = .{ .ptr = slot_ptr, .val = tag_u8, .off = @intCast(child_size), .flags = subFlags(opt_flags, child_size) },
                        });
                        self.vals[bi] = .{ .mem = .{ .ptr = slot_ptr, .ty = opt_ty } };
                    }
                },
                .add_with_overflow, .sub_with_overflow, .mul_with_overflow, .shl_with_overflow => {
                    const ty_pl = datas[bi].ty_pl;
                    const extra = self.air.extraData(Air.Bin, ty_pl.payload).data;
                    self.vals[bi] = try self.lowerWithOverflow(tag, ty_pl.ty, extra.lhs, extra.rhs);
                },
                .add_sat, .sub_sat, .mul_sat, .shl_sat => {
                    const bin = datas[bi].bin_op;
                    self.vals[bi] = try self.lowerSatArith(tag, bin.lhs, bin.rhs);
                },
                .div_float, .div_float_optimized => {
                    const bin = datas[bi].bin_op;
                    const ty = self.air.typeOf(bin.lhs, ip);
                    if (self.zcu.getTarget().cpu.arch == .x86_64 and !self.is_spirv_kernel) {
                        if (self.mapVectorType(ty)) |vt| {
                            if ((vt.sty == .v128 or (vt.sty == .v256 and self.has_avx2)) and
                                (vt.elem == .f32 or vt.elem == .f64))
                            {
                                const a = try self.lowerScalarRef(bin.lhs);
                                const b = try self.lowerScalarRef(bin.rhs);
                                const id = try self.func.appendInst(self.gpa, self.cur_bb, .vbin, vt.sty, .{
                                    .vbin = .{ .op = .div, .elem = vt.elem, .a = a, .b = b },
                                });
                                self.vals[bi] = .{ .scalar = id };
                                continue;
                            }
                        }
                    }
                    if (self.isScalarF16(ty)) {
                        const a = try self.emitF16ToF32(try self.lowerScalarRef(bin.lhs));
                        const b = try self.emitF16ToF32(try self.lowerScalarRef(bin.rhs));
                        const res_f32 = try self.func.appendInst(self.gpa, self.cur_bb, .fdiv, .f32, .{ .bin = .{ .a = a, .b = b } });
                        self.vals[bi] = .{ .scalar = try self.emitFloatToF16(res_f32, .f32) };
                        continue;
                    }
                    if (self.isA64F80(ty) or self.isA64F128(ty)) {
                        const is_f80 = self.isA64F80(ty);
                        const sym_name: [:0]const u8 = if (is_f80) "__divxf3" else "__divtf3";
                        const a = try self.lowerRef(bin.lhs);
                        const b = try self.lowerRef(bin.rhs);
                        if (a != .pair128 or b != .pair128) return self.fail("div_soft_float_val");
                        self.vals[bi] = try self.emitA64SoftFloatBinLibcall(sym_name, is_f80, a.pair128, b.pair128);
                        continue;
                    }
                    const sty = self.mapScalarType(ty) orelse return self.fail("div_float_ty");
                    if (!sty.isFloat()) return self.fail("div_float_nonfloat");
                    const a = try self.lowerScalarRef(bin.lhs);
                    const b = try self.lowerScalarRef(bin.rhs);
                    const id = try self.func.appendInst(self.gpa, self.cur_bb, .fdiv, sty, .{ .bin = .{ .a = a, .b = b } });
                    self.vals[bi] = .{ .scalar = id };
                },
                .div_trunc,
                .div_trunc_optimized,
                .div_exact,
                .div_exact_optimized,
                .rem,
                .rem_optimized,
                .div_floor,
                .div_floor_optimized,
                .div_ceil,
                .div_ceil_optimized,
                .mod,
                .mod_optimized,
                => {
                    const bin = datas[bi].bin_op;
                    self.vals[bi] = try self.lowerDivMod(tag, bin.lhs, bin.rhs);
                },
                .bit_and, .bit_or, .xor => {
                    const bin = datas[bi].bin_op;
                    const ty = self.air.typeOf(bin.lhs, ip);
                    const op: ir.Opcode = switch (tag) {
                        .bit_and => .bit_and,
                        .bit_or => .bit_or,
                        .xor => .bit_xor,
                        else => unreachable,
                    };
                    if (self.is128Int(ty)) {
                        const a = try self.lowerPair128Ref(bin.lhs);
                        const b = try self.lowerPair128Ref(bin.rhs);
                        const lo = try self.func.appendInst(self.gpa, self.cur_bb, op, .i64, .{ .bin = .{ .a = a.lo, .b = b.lo } });
                        const hi = try self.func.appendInst(self.gpa, self.cur_bb, op, .i64, .{ .bin = .{ .a = a.hi, .b = b.hi } });
                        self.vals[bi] = .{ .pair128 = .{ .lo = lo, .hi = hi } };
                        continue;
                    }
                    if (self.isBoolOrU1Vec(ty)) |blen| {
                        const a_val = try self.lowerRef(bin.lhs);
                        const b_val = try self.lowerRef(bin.rhs);
                        const a_bits = try self.vecBoolToBits(a_val, blen);
                        const b_bits = try self.vecBoolToBits(b_val, blen);
                        const res = try self.func.appendInst(self.gpa, self.cur_bb, op, .i64, .{
                            .bin = .{ .a = a_bits, .b = b_bits },
                        });
                        self.vals[bi] = .{ .vec_bits = .{ .bits = res, .len = blen } };
                        continue;
                    }
                    if (self.mapVectorType(ty)) |vt| {
                        const vop: ir.VecBinOp = switch (tag) {
                            .bit_and => .bit_and,
                            .bit_or => .bit_or,
                            .xor => .bit_xor,
                            else => unreachable,
                        };
                        const a = try self.lowerScalarRef(bin.lhs);
                        const b = try self.lowerScalarRef(bin.rhs);
                        const id = try self.func.appendInst(self.gpa, self.cur_bb, .vbin, vt.sty, .{
                            .vbin = .{ .op = vop, .elem = vt.elem, .a = a, .b = b },
                        });
                        self.vals[bi] = .{ .scalar = id };
                        continue;
                    }
                    if (self.wideIntVecInfo(ty)) |wv| {
                        const a_val = try self.lowerRef(bin.lhs);
                        const b_val = try self.lowerRef(bin.rhs);
                        const a_ptr = try self.ensureMemPtr(a_val, ty);
                        const b_ptr = try self.ensureMemPtr(b_val, ty);
                        const dst_ptr = try self.allocSlotForType(ty);
                        const al = ty.abiAlignment(zcu).toByteUnits() orelse 1;
                        const base_flags = memFlagsForAlign(al, false);
                        const total_bytes = wv.len * wv.elem_bytes;
                        // Bitwise ops are lane-size independent: process 16-byte-multiple wide
                        // vectors (e.g. `@Vector(32, u8)` on AArch64 NEON / non-AVX2 x86_64) as
                        // `.v128` chunks instead of scalarizing into 32 byte loads/ops/stores.
                        if (!self.is_spirv_kernel and total_bytes >= 16 and total_bytes % 16 == 0) {
                            const vop: ir.VecBinOp = switch (tag) {
                                .bit_and => .bit_and,
                                .bit_or => .bit_or,
                                .xor => .bit_xor,
                                else => unreachable,
                            };
                            var off: u64 = 0;
                            while (off < total_bytes) : (off += 16) {
                                const fl = subFlags(base_flags, off);
                                const ea = try self.func.appendInst(self.gpa, self.cur_bb, .load, .v128, .{
                                    .load = .{ .ptr = a_ptr, .off = @intCast(off), .flags = fl },
                                });
                                const eb = try self.func.appendInst(self.gpa, self.cur_bb, .load, .v128, .{
                                    .load = .{ .ptr = b_ptr, .off = @intCast(off), .flags = fl },
                                });
                                const er = try self.func.appendInst(self.gpa, self.cur_bb, .vbin, .v128, .{
                                    .vbin = .{ .op = vop, .elem = .i8, .a = ea, .b = eb },
                                });
                                _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
                                    .store = .{ .ptr = dst_ptr, .val = er, .off = @intCast(off), .flags = fl },
                                });
                            }
                        } else {
                            for (0..wv.len) |idx| {
                                const off: u64 = @as(u64, idx) * wv.elem_bytes;
                                const fl = subFlags(base_flags, off);
                                const ea = try self.func.appendInst(self.gpa, self.cur_bb, .load, wv.elem_sty, .{
                                    .load = .{ .ptr = a_ptr, .off = @intCast(off), .flags = fl },
                                });
                                const eb = try self.func.appendInst(self.gpa, self.cur_bb, .load, wv.elem_sty, .{
                                    .load = .{ .ptr = b_ptr, .off = @intCast(off), .flags = fl },
                                });
                                const er = try self.func.appendInst(self.gpa, self.cur_bb, op, wv.elem_sty, .{
                                    .bin = .{ .a = ea, .b = eb },
                                });
                                _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
                                    .store = .{ .ptr = dst_ptr, .val = er, .off = @intCast(off), .flags = fl },
                                });
                            }
                        }
                        self.vals[bi] = .{ .mem = .{ .ptr = dst_ptr, .ty = ty } };
                        continue;
                    }
                    const sty = self.mapScalarType(ty) orelse return self.fail("bitop_ty");
                    if (!sty.isInt()) return self.fail("bitop_nonint");
                    const a = try self.lowerScalarRef(bin.lhs);
                    const b = try self.lowerScalarRef(bin.rhs);
                    const id = try self.func.appendInst(self.gpa, self.cur_bb, op, sty, .{ .bin = .{ .a = a, .b = b } });
                    self.vals[bi] = .{ .scalar = id };
                },
                .shl, .shl_exact, .shr, .shr_exact => {
                    const bin = datas[bi].bin_op;
                    const lhs_ty = self.air.typeOf(bin.lhs, ip);
                    if (self.is128Int(lhs_ty)) {
                        self.vals[bi] = try self.lowerShift128(tag, lhs_ty, bin.lhs, bin.rhs);
                        continue;
                    }
                    if (self.mapVectorType(lhs_ty) != null) {
                        self.vals[bi] = try self.lowerVecShift(tag, lhs_ty, bin.lhs, bin.rhs);
                        continue;
                    }
                    const sty = self.mapScalarType(lhs_ty) orelse return self.fail("shift_ty");
                    if (!sty.isInt()) return self.fail("shift_nonint");
                    const raw_a = try self.lowerScalarRef(bin.lhs);
                    const a = try self.canonOddIfNeeded(raw_a, lhs_ty, sty);
                    const raw_b = try self.lowerShiftAmount(bin.rhs, sty);
                    const op: ir.Opcode = switch (tag) {
                        .shl, .shl_exact => .shl,
                        .shr, .shr_exact => if (self.isSignedIntType(lhs_ty)) .shr_s else .shr_u,
                        else => unreachable,
                    };
                    var id = try self.func.appendInst(self.gpa, self.cur_bb, op, sty, .{ .bin = .{ .a = a, .b = raw_b } });
                    if (op == .shl) {
                        id = try self.canonOddIfNeeded(id, lhs_ty, sty);
                    }
                    self.vals[bi] = .{ .scalar = id };
                },
                .not => {
                    const ty_op = datas[bi].ty_op;
                    if (self.isBoolOrU1Vec(ty_op.ty)) |blen| {
                        const op_val = try self.lowerRef(ty_op.operand);
                        switch (op_val) {
                            .vec_mask => |vm_in| {
                                var vm = vm_in;
                                vm.inverted = !vm.inverted;
                                self.vals[bi] = .{ .vec_mask = vm };
                                continue;
                            },
                            .vec_bits => |vb| {
                                const m = try self.func.addIconst(self.gpa, self.cur_bb, .i64, vecBitsMask(blen));
                                const res = try self.func.appendInst(self.gpa, self.cur_bb, .bit_xor, .i64, .{
                                    .bin = .{ .a = vb.bits, .b = m },
                                });
                                self.vals[bi] = .{ .vec_bits = .{ .bits = res, .len = blen } };
                                continue;
                            },
                            else => return self.fail("not_vec_mask"),
                        }
                    }
                    if (self.is128Int(ty_op.ty)) {
                        const a = try self.lowerPair128Ref(ty_op.operand);
                        const lo = try self.func.appendInst(self.gpa, self.cur_bb, .bit_not, .i64, .{ .un = .{ .a = a.lo } });
                        const raw_hi = try self.func.appendInst(self.gpa, self.cur_bb, .bit_not, .i64, .{ .un = .{ .a = a.hi } });
                        const hi = if (self.pairIntBits(ty_op.ty)) |pbits|
                            try self.canonPairHi(raw_hi, pbits, self.isSignedIntType(ty_op.ty))
                        else
                            raw_hi;
                        self.vals[bi] = .{ .pair128 = .{ .lo = lo, .hi = hi } };
                        continue;
                    }
                    if (self.wideIntVecInfo(ty_op.ty)) |wv| {
                        const a_val = try self.lowerRef(ty_op.operand);
                        const a_ptr = try self.ensureMemPtr(a_val, ty_op.ty);
                        const dst_ptr = try self.allocSlotForType(ty_op.ty);
                        const al = ty_op.ty.abiAlignment(zcu).toByteUnits() orelse 1;
                        const base_flags = memFlagsForAlign(al, false);
                        for (0..wv.len) |idx| {
                            const off: u64 = @as(u64, idx) * wv.elem_bytes;
                            const fl = subFlags(base_flags, off);
                            const ea = try self.func.appendInst(self.gpa, self.cur_bb, .load, wv.elem_sty, .{
                                .load = .{ .ptr = a_ptr, .off = @intCast(off), .flags = fl },
                            });
                            const er = try self.func.appendInst(self.gpa, self.cur_bb, .bit_not, wv.elem_sty, .{
                                .un = .{ .a = ea },
                            });
                            _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
                                .store = .{ .ptr = dst_ptr, .val = er, .off = @intCast(off), .flags = fl },
                            });
                        }
                        self.vals[bi] = .{ .mem = .{ .ptr = dst_ptr, .ty = ty_op.ty } };
                        continue;
                    }
                    const sty = self.mapScalarType(ty_op.ty) orelse return self.fail("not_ty");
                    if (!sty.isInt()) return self.fail("not_nonint");
                    if (self.oddSignedBits(ty_op.ty) != null) return self.fail("odd_signed_not");
                    const a = try self.lowerScalarRef(ty_op.operand);
                    var id = try self.func.appendInst(self.gpa, self.cur_bb, .bit_not, sty, .{ .un = .{ .a = a } });
                    id = try self.maskOddIfNeeded(id, ty_op.ty, sty);
                    self.vals[bi] = .{ .scalar = id };
                },
                .neg, .neg_optimized => {
                    const un_op = datas[bi].un_op;
                    const ty = self.air.typeOf(un_op, ip);
                    if (self.isScalarF16(ty)) {
                        const a = try self.lowerScalarRef(un_op);
                        const sign_mask = try self.func.addIconst(self.gpa, self.cur_bb, .i16, 0x8000);
                        const id = try self.func.appendInst(self.gpa, self.cur_bb, .bit_xor, .i16, .{ .bin = .{ .a = a, .b = sign_mask } });
                        self.vals[bi] = .{ .scalar = id };
                        continue;
                    }
                    if (self.isA64F80(ty)) {
                        const p = try self.lowerPair128Ref(un_op);
                        const hi_mask = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 0xFFFF);
                        const hi16 = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, .i64, .{ .bin = .{ .a = p.hi, .b = hi_mask } });
                        const sign_mask = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 0x8000);
                        const hi = try self.func.appendInst(self.gpa, self.cur_bb, .bit_xor, .i64, .{ .bin = .{ .a = hi16, .b = sign_mask } });
                        self.vals[bi] = .{ .pair128 = .{ .lo = p.lo, .hi = hi } };
                        continue;
                    }
                    if (self.isA64F128(ty)) {
                        const p = try self.lowerPair128Ref(un_op);
                        const sign_mask = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 0x8000_0000_0000_0000);
                        const hi = try self.func.appendInst(self.gpa, self.cur_bb, .bit_xor, .i64, .{ .bin = .{ .a = p.hi, .b = sign_mask } });
                        self.vals[bi] = .{ .pair128 = .{ .lo = p.lo, .hi = hi } };
                        continue;
                    }
                    const sty = self.mapScalarType(ty) orelse return self.fail("neg_ty");
                    const a = try self.lowerScalarRef(un_op);
                    const op: ir.Opcode = if (sty.isFloat()) .fneg else if (sty.isInt()) .neg else return self.fail("neg_op");
                    var id = try self.func.appendInst(self.gpa, self.cur_bb, op, sty, .{ .un = .{ .a = a } });
                    if (sty.isInt()) {
                        if (self.oddSignedBits(ty) != null) return self.fail("odd_signed_neg");
                        id = try self.maskOddIfNeeded(id, ty, sty);
                    }
                    self.vals[bi] = .{ .scalar = id };
                },
                .abs => {
                    const ty_op = datas[bi].ty_op;
                    if (self.zcu.getTarget().cpu.arch == .x86_64 and !self.is_spirv_kernel) {
                        const src_ty = self.air.typeOf(ty_op.operand, ip);
                        if (self.mapVectorType(ty_op.ty)) |dvt| {
                            if (self.mapVectorType(src_ty)) |svt| {
                                const cpu = self.zcu.getTarget().cpu;
                                const can_pabs = (dvt.sty == .v128 and cpu.has(.x86, .ssse3)) or
                                    (dvt.sty == .v256 and self.has_avx2);
                                if (can_pabs and svt.sty == dvt.sty and svt.elem == dvt.elem and
                                    (dvt.elem == .i8 or dvt.elem == .i16 or dvt.elem == .i32) and
                                    self.isSignedIntType(src_ty.childType(zcu)) and
                                    !self.isSignedIntType(ty_op.ty.childType(zcu)))
                                {
                                    const a = try self.lowerScalarRef(ty_op.operand);
                                    const id = try self.func.appendInst(self.gpa, self.cur_bb, .vun, dvt.sty, .{
                                        .vun = .{ .op = .abs, .elem = dvt.elem, .a = a },
                                    });
                                    self.vals[bi] = .{ .scalar = id };
                                    continue;
                                }
                            }
                        }
                    }
                    if (self.isScalarF16(ty_op.ty)) {
                        const a = try self.lowerScalarRef(ty_op.operand);
                        const mask = try self.func.addIconst(self.gpa, self.cur_bb, .i16, 0x7FFF);
                        const id = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, .i16, .{ .bin = .{ .a = a, .b = mask } });
                        self.vals[bi] = .{ .scalar = id };
                        continue;
                    }
                    if (self.isA64F80(ty_op.ty)) {
                        const p = try self.lowerPair128Ref(ty_op.operand);
                        const mask = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 0x7FFF);
                        const hi = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, .i64, .{ .bin = .{ .a = p.hi, .b = mask } });
                        self.vals[bi] = .{ .pair128 = .{ .lo = p.lo, .hi = hi } };
                        continue;
                    }
                    if (self.isA64F128(ty_op.ty)) {
                        const p = try self.lowerPair128Ref(ty_op.operand);
                        const mask = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 0x7FFF_FFFF_FFFF_FFFF);
                        const hi = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, .i64, .{ .bin = .{ .a = p.hi, .b = mask } });
                        self.vals[bi] = .{ .pair128 = .{ .lo = p.lo, .hi = hi } };
                        continue;
                    }
                    if (self.pairIntBits(ty_op.ty)) |dst_bits| {
                        const src_ty = self.air.typeOf(ty_op.operand, ip);
                        const src_bits = self.pairIntBits(src_ty) orelse return self.fail("abs_src_ty");
                        if (src_bits != dst_bits or !self.isSignedIntType(src_ty) or self.isSignedIntType(ty_op.ty)) {
                            return self.fail("abs_int_mismatch");
                        }
                        const p = try self.lowerPair128Ref(ty_op.operand);
                        const hi = try self.canonPairHi(p.hi, src_bits, true);
                        const sh63 = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 63);
                        const sign = try self.func.appendInst(self.gpa, self.cur_bb, .shr_s, .i64, .{ .bin = .{ .a = hi, .b = sh63 } });
                        const inv_lo = try self.func.appendInst(self.gpa, self.cur_bb, .bit_xor, .i64, .{ .bin = .{ .a = p.lo, .b = sign } });
                        const inv_hi = try self.func.appendInst(self.gpa, self.cur_bb, .bit_xor, .i64, .{ .bin = .{ .a = hi, .b = sign } });
                        const one = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 1);
                        const carry_in = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, .i64, .{ .bin = .{ .a = sign, .b = one } });
                        const res_lo = try self.func.appendInst(self.gpa, self.cur_bb, .add, .i64, .{ .bin = .{ .a = inv_lo, .b = carry_in } });
                        const carry_out = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{
                            .icmp = .{ .cond = .ult, .a = res_lo, .b = inv_lo },
                        });
                        const carry_i64 = try self.func.appendInst(self.gpa, self.cur_bb, .zext, .i64, .{ .un = .{ .a = carry_out } });
                        const raw_res_hi = try self.func.appendInst(self.gpa, self.cur_bb, .add, .i64, .{ .bin = .{ .a = inv_hi, .b = carry_i64 } });
                        const res_hi = try self.canonPairHi(raw_res_hi, dst_bits, false);
                        self.vals[bi] = .{ .pair128 = .{ .lo = res_lo, .hi = res_hi } };
                        continue;
                    }
                    const sty = self.mapScalarType(ty_op.ty) orelse return self.fail("abs_ty");
                    if (sty.isFloat()) {
                        const a = try self.lowerScalarRef(ty_op.operand);
                        const id = try self.func.appendInst(self.gpa, self.cur_bb, .fabs, sty, .{ .un = .{ .a = a } });
                        self.vals[bi] = .{ .scalar = id };
                    } else if (sty.isInt()) {
                        const src_ty = self.air.typeOf(ty_op.operand, ip);
                        const src_sty = self.mapScalarType(src_ty) orelse return self.fail("abs_src_ty");
                        if (src_sty != sty or !self.isSignedIntType(src_ty)) return self.fail("abs_int_mismatch");
                        const raw_a = try self.lowerScalarRef(ty_op.operand);
                        const a = try self.canonOddIfNeeded(raw_a, src_ty, src_sty);
                        const zero = try self.func.addIconst(self.gpa, self.cur_bb, sty, 0);
                        const neg_a = try self.func.appendInst(self.gpa, self.cur_bb, .neg, sty, .{ .un = .{ .a = a } });
                        const is_neg = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{
                            .icmp = .{ .cond = .slt, .a = a, .b = zero },
                        });
                        const res = try self.func.appendInst(self.gpa, self.cur_bb, .select, sty, .{
                            .select = .{ .cond = is_neg, .t = neg_a, .f = a },
                        });
                        self.vals[bi] = .{ .scalar = res };
                    } else return self.fail("abs_unsup");
                },
                .floor, .ceil, .trunc_float, .round => {
                    const is_x86_64 = self.zcu.getTarget().cpu.arch == .x86_64 and !self.is_spirv_kernel;
                    if (!self.isAarch64() and !is_x86_64) return self.fail(@tagName(tag));
                    const un_op = datas[bi].un_op;
                    const ty = self.air.typeOf(un_op, ip);
                    if (is_x86_64 and tag == .round) {
                        if (self.any_error_tracing) return self.fail("round");
                        const sty = self.mapScalarType(ty) orelse return self.fail("round");
                        if (sty != .f32 and sty != .f64) return self.fail("round");
                        const a = try self.lowerScalarRef(un_op);
                        const id = try self.emitX86LibmUnaryCall(if (sty == .f32) "roundf" else "round", sty, a);
                        self.vals[bi] = .{ .scalar = id };
                        continue;
                    }
                    if (is_x86_64 and tag != .round) {
                        if (self.mapVectorType(ty)) |vt| {
                            const cpu = self.zcu.getTarget().cpu;
                            const can_vround = (vt.sty == .v128 and (cpu.has(.x86, .sse4_1) or cpu.has(.x86, .avx))) or
                                (vt.sty == .v256 and self.has_avx2);
                            if (can_vround and (vt.elem == .f32 or vt.elem == .f64)) {
                                const vop: ir.VecUnOp = switch (tag) {
                                    .floor => .ffloor,
                                    .ceil => .fceil,
                                    .trunc_float => .ftrunc,
                                    else => unreachable,
                                };
                                const a = try self.lowerScalarRef(un_op);
                                const id = try self.func.appendInst(self.gpa, self.cur_bb, .vun, vt.sty, .{
                                    .vun = .{ .op = vop, .elem = vt.elem, .a = a },
                                });
                                self.vals[bi] = .{ .scalar = id };
                                continue;
                            }
                        }
                    }
                    const op: ir.Opcode = switch (tag) {
                        .floor => .ffloor,
                        .ceil => .fceil,
                        .trunc_float => .ftrunc,
                        .round => .fround,
                        else => unreachable,
                    };
                    if (self.isScalarF16(ty)) {
                        const a = try self.emitF16ToF32(try self.lowerScalarRef(un_op));
                        const res_f32 = try self.func.appendInst(self.gpa, self.cur_bb, op, .f32, .{ .un = .{ .a = a } });
                        self.vals[bi] = .{ .scalar = try self.emitFloatToF16(res_f32, .f32) };
                        continue;
                    }
                    if (self.isA64F80(ty) or self.isA64F128(ty)) {
                        const is_f80 = self.isA64F80(ty);
                        const sym_name: [:0]const u8 = switch (tag) {
                            .floor => if (is_f80) "__floorx" else "floorf128",
                            .ceil => if (is_f80) "__ceilx" else "ceilf128",
                            .trunc_float => if (is_f80) "__truncx" else "truncf128",
                            .round => if (is_f80) "__roundx" else "roundf128",
                            else => unreachable,
                        };
                        const a_val = try self.lowerRef(un_op);
                        if (a_val != .pair128) return self.fail(@tagName(tag));
                        self.vals[bi] = try self.emitA64SoftFloatUnLibcall(sym_name, is_f80, a_val.pair128);
                        continue;
                    }
                    const sty = self.mapScalarType(ty) orelse return self.fail(@tagName(tag));
                    if (sty != .f32 and sty != .f64) return self.fail(@tagName(tag));
                    const a = try self.lowerScalarRef(un_op);
                    const id = try self.func.appendInst(self.gpa, self.cur_bb, op, sty, .{ .un = .{ .a = a } });
                    self.vals[bi] = .{ .scalar = id };
                },
                .sqrt => {
                    const un_op = datas[bi].un_op;
                    const ty = self.air.typeOf(un_op, ip);
                    if (self.zcu.getTarget().cpu.arch == .x86_64 and !self.is_spirv_kernel) {
                        if (self.mapVectorType(ty)) |vt| {
                            if ((vt.sty == .v128 or (vt.sty == .v256 and self.has_avx2)) and
                                (vt.elem == .f32 or vt.elem == .f64))
                            {
                                const a = try self.lowerScalarRef(un_op);
                                const id = try self.func.appendInst(self.gpa, self.cur_bb, .vun, vt.sty, .{
                                    .vun = .{ .op = .fsqrt, .elem = vt.elem, .a = a },
                                });
                                self.vals[bi] = .{ .scalar = id };
                                continue;
                            }
                        }
                    }
                    if (self.isScalarF16(ty)) {
                        const a = try self.emitF16ToF32(try self.lowerScalarRef(un_op));
                        const res_f32 = try self.func.appendInst(self.gpa, self.cur_bb, .fsqrt, .f32, .{ .un = .{ .a = a } });
                        self.vals[bi] = .{ .scalar = try self.emitFloatToF16(res_f32, .f32) };
                        continue;
                    }
                    if (self.isA64F80(ty) or self.isA64F128(ty)) {
                        const is_f80 = self.isA64F80(ty);
                        const sym_name: [:0]const u8 = if (is_f80) "__sqrtx" else "sqrtf128";
                        const a_val = try self.lowerRef(un_op);
                        if (a_val != .pair128) return self.fail("sqrt_ty");
                        self.vals[bi] = try self.emitA64SoftFloatUnLibcall(sym_name, is_f80, a_val.pair128);
                        continue;
                    }
                    const sty = self.mapScalarType(ty) orelse return self.fail("sqrt_ty");
                    if (!sty.isFloat()) return self.fail("sqrt_nonfloat");
                    const a = try self.lowerScalarRef(un_op);
                    const id = try self.func.appendInst(self.gpa, self.cur_bb, .fsqrt, sty, .{ .un = .{ .a = a } });
                    self.vals[bi] = .{ .scalar = id };
                },
                .log, .log2, .log10 => {
                    const is_x86_64 = self.zcu.getTarget().cpu.arch == .x86_64 and !self.is_spirv_kernel and !self.any_error_tracing;
                    if (!self.isAarch64() and !is_x86_64) return self.fail(@tagName(tag));
                    const un_op = datas[bi].un_op;
                    const ty = self.air.typeOf(un_op, ip);
                    if (is_x86_64) {
                        const sty = self.mapScalarType(ty) orelse return self.fail("log_ty");
                        if (sty != .f32 and sty != .f64) return self.fail("log_non_f32_f64");
                        const sym_name: [:0]const u8 = switch (tag) {
                            .log => if (sty == .f32) "logf" else "log",
                            .log2 => if (sty == .f32) "log2f" else "log2",
                            .log10 => if (sty == .f32) "log10f" else "log10",
                            else => unreachable,
                        };
                        const a = try self.lowerScalarRef(un_op);
                        self.vals[bi] = .{ .scalar = try self.emitX86LibmUnaryCall(sym_name, sty, a) };
                        continue;
                    }
                    if (self.isA64F16(ty)) {
                        const sym_name: [:0]const u8 = switch (tag) {
                            .log => "logf",
                            .log2 => "log2f",
                            .log10 => "log10f",
                            else => unreachable,
                        };
                        const a = try self.emitF16ToF32(try self.lowerScalarRef(un_op));
                        const sym_id = try self.func.addExternSym(self.gpa, sym_name);
                        const res_f32 = try self.func.addCall(self.gpa, self.cur_bb, .f32, .extern_sym, sym_id, 0, &.{a});
                        self.vals[bi] = .{ .scalar = try self.emitFloatToF16(res_f32, .f32) };
                        continue;
                    }
                    if (self.isA64F80(ty) or self.isA64F128(ty)) {
                        const is_f80 = self.isA64F80(ty);
                        const sym_name: [:0]const u8 = switch (tag) {
                            .log => if (is_f80) "__logx" else "logf128",
                            .log2 => if (is_f80) "__log2x" else "log2f128",
                            .log10 => if (is_f80) "__log10x" else "log10f128",
                            else => unreachable,
                        };
                        const a_val = try self.lowerRef(un_op);
                        if (a_val != .pair128) return self.fail(@tagName(tag));
                        self.vals[bi] = try self.emitA64SoftFloatUnLibcall(sym_name, is_f80, a_val.pair128);
                        continue;
                    }
                    const sty = self.mapScalarType(ty) orelse return self.fail("log_ty");
                    if (sty != .f32 and sty != .f64) return self.fail("log_non_f32_f64");
                    const sym_name: [:0]const u8 = switch (tag) {
                        .log => if (sty == .f32) "logf" else "log",
                        .log2 => if (sty == .f32) "log2f" else "log2",
                        .log10 => if (sty == .f32) "log10f" else "log10",
                        else => unreachable,
                    };
                    const a = try self.lowerScalarRef(un_op);
                    const sym_id = try self.func.addExternSym(self.gpa, sym_name);
                    const id = try self.func.addCall(self.gpa, self.cur_bb, sty, .extern_sym, sym_id, 0, &.{a});
                    self.vals[bi] = .{ .scalar = id };
                },
                .exp, .exp2 => {
                    const un_op = datas[bi].un_op;
                    const ty = self.air.typeOf(un_op, ip);
                    if (self.is_spirv_kernel) {
                        if (tag != .exp) return self.fail("exp2_kernel");
                        const sty = self.mapScalarType(ty) orelse return self.fail("exp_ty");
                        if (sty != .f32) return self.fail("exp_non_f32");
                        const a = try self.lowerScalarRef(un_op);
                        const id = try self.func.appendInst(self.gpa, self.cur_bb, .fexp, .f32, .{ .un = .{ .a = a } });
                        self.vals[bi] = .{ .scalar = id };
                        continue;
                    }
                    const is_x86_64 = self.zcu.getTarget().cpu.arch == .x86_64 and !self.any_error_tracing;
                    if (!self.isAarch64() and !is_x86_64) return self.fail(if (tag == .exp) "exp_non_kernel" else @tagName(tag));
                    if (is_x86_64) {
                        const sty = self.mapScalarType(ty) orelse return self.fail("exp_ty");
                        if (sty != .f32 and sty != .f64) return self.fail("exp_non_f32_f64");
                        const sym_name: [:0]const u8 = switch (tag) {
                            .exp => if (sty == .f32) "expf" else "exp",
                            .exp2 => if (sty == .f32) "exp2f" else "exp2",
                            else => unreachable,
                        };
                        const a = try self.lowerScalarRef(un_op);
                        self.vals[bi] = .{ .scalar = try self.emitX86LibmUnaryCall(sym_name, sty, a) };
                        continue;
                    }
                    if (self.isA64F16(ty)) {
                        const sym_name: [:0]const u8 = if (tag == .exp) "expf" else "exp2f";
                        const a = try self.emitF16ToF32(try self.lowerScalarRef(un_op));
                        const sym_id = try self.func.addExternSym(self.gpa, sym_name);
                        const res_f32 = try self.func.addCall(self.gpa, self.cur_bb, .f32, .extern_sym, sym_id, 0, &.{a});
                        self.vals[bi] = .{ .scalar = try self.emitFloatToF16(res_f32, .f32) };
                        continue;
                    }
                    if (self.isA64F80(ty) or self.isA64F128(ty)) {
                        const is_f80 = self.isA64F80(ty);
                        const sym_name: [:0]const u8 = switch (tag) {
                            .exp => if (is_f80) "__expx" else "expf128",
                            .exp2 => if (is_f80) "__exp2x" else "exp2f128",
                            else => unreachable,
                        };
                        const a_val = try self.lowerRef(un_op);
                        if (a_val != .pair128) return self.fail(@tagName(tag));
                        self.vals[bi] = try self.emitA64SoftFloatUnLibcall(sym_name, is_f80, a_val.pair128);
                        continue;
                    }
                    const sty = self.mapScalarType(ty) orelse return self.fail("exp_ty");
                    if (sty != .f32 and sty != .f64) return self.fail("exp_non_f32_f64");
                    const sym_name: [:0]const u8 = switch (tag) {
                        .exp => if (sty == .f32) "expf" else "exp",
                        .exp2 => if (sty == .f32) "exp2f" else "exp2",
                        else => unreachable,
                    };
                    const a = try self.lowerScalarRef(un_op);
                    const sym_id = try self.func.addExternSym(self.gpa, sym_name);
                    const id = try self.func.addCall(self.gpa, self.cur_bb, sty, .extern_sym, sym_id, 0, &.{a});
                    self.vals[bi] = .{ .scalar = id };
                },
                .sin, .cos, .tan => {
                    const is_x86_64 = self.zcu.getTarget().cpu.arch == .x86_64 and !self.is_spirv_kernel and !self.any_error_tracing;
                    if (!self.isAarch64() and !is_x86_64) return self.fail(@tagName(tag));
                    const un_op = datas[bi].un_op;
                    const ty = self.air.typeOf(un_op, ip);
                    if (is_x86_64) {
                        const sty = self.mapScalarType(ty) orelse return self.fail("trig_ty");
                        if (sty != .f32 and sty != .f64) return self.fail("trig_non_f32_f64");
                        const sym_name: [:0]const u8 = switch (tag) {
                            .sin => if (sty == .f32) "sinf" else "sin",
                            .cos => if (sty == .f32) "cosf" else "cos",
                            .tan => if (sty == .f32) "tanf" else "tan",
                            else => unreachable,
                        };
                        const a = try self.lowerScalarRef(un_op);
                        self.vals[bi] = .{ .scalar = try self.emitX86LibmUnaryCall(sym_name, sty, a) };
                        continue;
                    }
                    if (self.isA64F16(ty)) {
                        const sym_name: [:0]const u8 = switch (tag) {
                            .sin => "sinf",
                            .cos => "cosf",
                            .tan => "tanf",
                            else => unreachable,
                        };
                        const a = try self.emitF16ToF32(try self.lowerScalarRef(un_op));
                        const sym_id = try self.func.addExternSym(self.gpa, sym_name);
                        const res_f32 = try self.func.addCall(self.gpa, self.cur_bb, .f32, .extern_sym, sym_id, 0, &.{a});
                        self.vals[bi] = .{ .scalar = try self.emitFloatToF16(res_f32, .f32) };
                        continue;
                    }
                    if (self.isA64F80(ty) or self.isA64F128(ty)) {
                        const is_f80 = self.isA64F80(ty);
                        const sym_name: [:0]const u8 = switch (tag) {
                            .sin => if (is_f80) "__sinx" else "sinf128",
                            .cos => if (is_f80) "__cosx" else "cosf128",
                            .tan => if (is_f80) "__tanx" else "tanf128",
                            else => unreachable,
                        };
                        const a_val = try self.lowerRef(un_op);
                        if (a_val != .pair128) return self.fail(@tagName(tag));
                        self.vals[bi] = try self.emitA64SoftFloatUnLibcall(sym_name, is_f80, a_val.pair128);
                        continue;
                    }
                    const sty = self.mapScalarType(ty) orelse return self.fail("trig_ty");
                    if (sty != .f32 and sty != .f64) return self.fail("trig_non_f32_f64");
                    const sym_name: [:0]const u8 = switch (tag) {
                        .sin => if (sty == .f32) "sinf" else "sin",
                        .cos => if (sty == .f32) "cosf" else "cos",
                        .tan => if (sty == .f32) "tanf" else "tan",
                        else => unreachable,
                    };
                    const a = try self.lowerScalarRef(un_op);
                    const sym_id = try self.func.addExternSym(self.gpa, sym_name);
                    const id = try self.func.addCall(self.gpa, self.cur_bb, sty, .extern_sym, sym_id, 0, &.{a});
                    self.vals[bi] = .{ .scalar = id };
                },
                .work_item_id, .work_group_size, .work_group_id => {
                    if (!self.is_spirv_kernel) return self.fail("gpu_builtin_non_kernel");
                    const dim = datas[bi].pl_op.payload;
                    const builtin_kind: ir.GpuBuiltin = switch (tag) {
                        .work_item_id => switch (dim) {
                            0 => .local_id_x,
                            1 => .local_id_y,
                            2 => .local_id_z,
                            else => return self.fail("gpu_builtin_dim"),
                        },
                        .work_group_size => switch (dim) {
                            0 => .workgroup_size_x,
                            1 => .workgroup_size_y,
                            2 => .workgroup_size_z,
                            else => return self.fail("gpu_builtin_dim"),
                        },
                        .work_group_id => switch (dim) {
                            0 => .group_id_x,
                            1 => .group_id_y,
                            2 => .group_id_z,
                            else => return self.fail("gpu_builtin_dim"),
                        },
                        else => unreachable,
                    };
                    const id = try self.func.appendInst(self.gpa, self.cur_bb, .gpu_builtin, .i32, .{
                        .gpu_builtin = builtin_kind,
                    });
                    self.vals[bi] = .{ .scalar = id };
                },
                .mul_add => {
                    const pl_op = datas[bi].pl_op;
                    const bin_op = self.air.extraData(Air.Bin, pl_op.payload).data;
                    const ty = self.air.typeOf(pl_op.operand, ip);
                    if (self.isScalarF16(ty)) {
                        const a = try self.emitF16ToF32(try self.lowerScalarRef(bin_op.lhs));
                        const b = try self.emitF16ToF32(try self.lowerScalarRef(bin_op.rhs));
                        const c = try self.emitF16ToF32(try self.lowerScalarRef(pl_op.operand));
                        const res_f32 = try self.func.appendInst(self.gpa, self.cur_bb, .fma, .f32, .{
                            .fma = .{ .a = a, .b = b, .c = c },
                        });
                        self.vals[bi] = .{ .scalar = try self.emitFloatToF16(res_f32, .f32) };
                        continue;
                    }
                    if (self.isA64F80(ty) or self.isA64F128(ty)) {
                        const is_f80 = self.isA64F80(ty);
                        const sym_name: [:0]const u8 = if (is_f80) "__fmax" else "fmaf128";
                        const a_val = try self.lowerRef(bin_op.lhs);
                        const b_val = try self.lowerRef(bin_op.rhs);
                        const c_val = try self.lowerRef(pl_op.operand);
                        if (a_val != .pair128 or b_val != .pair128 or c_val != .pair128) return self.fail("mul_add_ty");
                        self.vals[bi] = try self.emitA64SoftFloatTerLibcall(sym_name, is_f80, a_val.pair128, b_val.pair128, c_val.pair128);
                        continue;
                    }
                    const sty = self.mapScalarType(ty) orelse return self.fail("mul_add_ty");
                    if (!sty.isFloat()) return self.fail("mul_add_nonfloat");
                    const a = try self.lowerScalarRef(bin_op.lhs);
                    const b = try self.lowerScalarRef(bin_op.rhs);
                    const c = try self.lowerScalarRef(pl_op.operand);
                    const id = try self.func.appendInst(self.gpa, self.cur_bb, .fma, sty, .{
                        .fma = .{ .a = a, .b = b, .c = c },
                    });
                    self.vals[bi] = .{ .scalar = id };
                },
                .min, .max => {
                    const bin = datas[bi].bin_op;
                    const ty = self.air.typeOf(bin.lhs, ip);
                    if (self.isA64F128(ty) or self.isA64F80(ty)) {
                        self.vals[bi] = try self.lowerMinMaxSoftFloat(tag, self.isA64F80(ty), bin.lhs, bin.rhs);
                        continue;
                    }
                    if (self.isScalarF16(ty)) {
                        const a = try self.emitF16ToF32(try self.lowerScalarRef(bin.lhs));
                        const b = try self.emitF16ToF32(try self.lowerScalarRef(bin.rhs));
                        const op: ir.Opcode = if (tag == .min) .fmin else .fmax;
                        const res_f32 = try self.func.appendInst(self.gpa, self.cur_bb, op, .f32, .{ .bin = .{ .a = a, .b = b } });
                        self.vals[bi] = .{ .scalar = try self.emitFloatToF16(res_f32, .f32) };
                        continue;
                    }
                    if (self.pairIntBits(ty)) |bits| {
                        const a = try self.lowerPair128Ref(bin.lhs);
                        const b = try self.lowerPair128Ref(bin.rhs);
                        const signed = self.isSignedIntType(ty);
                        const a_hi = try self.canonPairHi(a.hi, bits, signed);
                        const b_hi = try self.canonPairHi(b.hi, bits, signed);
                        const hi_eq = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{
                            .icmp = .{ .cond = .eq, .a = a_hi, .b = b_hi },
                        });
                        const hi_cond: ICmpCond = if (tag == .min)
                            (if (signed) .slt else .ult)
                        else
                            (if (signed) .sgt else .ugt);
                        const lo_cond: ICmpCond = if (tag == .min) .ult else .ugt;
                        const hi_win = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{
                            .icmp = .{ .cond = hi_cond, .a = a_hi, .b = b_hi },
                        });
                        // Lower 64-bit lane is always compared unsigned for two's-complement pairs.
                        const lo_win = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{
                            .icmp = .{ .cond = lo_cond, .a = a.lo, .b = b.lo },
                        });
                        const take_a = try self.func.appendInst(self.gpa, self.cur_bb, .select, .i1, .{
                            .select = .{ .cond = hi_eq, .t = lo_win, .f = hi_win },
                        });
                        const r_lo = try self.func.appendInst(self.gpa, self.cur_bb, .select, .i64, .{
                            .select = .{ .cond = take_a, .t = a.lo, .f = b.lo },
                        });
                        const r_hi = try self.func.appendInst(self.gpa, self.cur_bb, .select, .i64, .{
                            .select = .{ .cond = take_a, .t = a_hi, .f = b_hi },
                        });
                        self.vals[bi] = .{ .pair128 = .{ .lo = r_lo, .hi = r_hi } };
                        continue;
                    }
                    const sty = self.mapScalarType(ty) orelse return self.fail("minmax_ty");
                    const a = try self.lowerScalarRef(bin.lhs);
                    const b = try self.lowerScalarRef(bin.rhs);
                    if (sty.isFloat()) {
                        const op: ir.Opcode = if (tag == .min) .fmin else .fmax;
                        const id = try self.func.appendInst(self.gpa, self.cur_bb, op, sty, .{ .bin = .{ .a = a, .b = b } });
                        self.vals[bi] = .{ .scalar = id };
                    } else if (sty.isInt()) {
                        const ca = try self.canonOddIfNeeded(a, ty, sty);
                        const cb = try self.canonOddIfNeeded(b, ty, sty);
                        const signed = self.isSignedIntType(ty);
                        const cond: ICmpCond = if (tag == .min)
                            (if (signed) .slt else .ult)
                        else
                            (if (signed) .sgt else .ugt);
                        const cmp_id = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{
                            .icmp = .{ .cond = cond, .a = ca, .b = cb },
                        });
                        const sel_id = try self.func.appendInst(self.gpa, self.cur_bb, .select, sty, .{
                            .select = .{ .cond = cmp_id, .t = ca, .f = cb },
                        });
                        self.vals[bi] = .{ .scalar = sel_id };
                    } else return self.fail("minmax_op");
                },
                .clz, .ctz, .popcount => {
                    const ty_op = datas[bi].ty_op;
                    const src_ty = self.air.typeOf(ty_op.operand, ip);
                    const dst_sty = self.mapScalarType(ty_op.ty) orelse return self.fail("bitcnt_dst");
                    if (!dst_sty.isInt()) return self.fail("bitcnt_nonint");
                    if (self.pairIntBits(src_ty)) |bits| {
                        const p = try self.lowerPair128Ref(ty_op.operand);
                        // Always zero-extend unused upper bits for bit-count ops so signed
                        // `i65..i127` inspect only their `bits`-wide raw bit pattern.
                        const hi = try self.canonPairHi(p.hi, bits, false);
                        const raw: InstId = switch (tag) {
                            .clz => blk: {
                                const zero = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 0);
                                const sixty_four = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 64);
                                const hi_clz = try self.func.appendInst(self.gpa, self.cur_bb, .clz, .i64, .{ .un = .{ .a = hi } });
                                const lo_clz = try self.func.appendInst(self.gpa, self.cur_bb, .clz, .i64, .{ .un = .{ .a = p.lo } });
                                const lo_plus_64 = try self.func.appendInst(self.gpa, self.cur_bb, .add, .i64, .{ .bin = .{ .a = lo_clz, .b = sixty_four } });
                                const hi_is_zero = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{
                                    .icmp = .{ .cond = .eq, .a = hi, .b = zero },
                                });
                                const clz128 = try self.func.appendInst(self.gpa, self.cur_bb, .select, .i64, .{
                                    .select = .{ .cond = hi_is_zero, .t = lo_plus_64, .f = hi_clz },
                                });
                                if (bits == 128) break :blk clz128;
                                const pad: u64 = 128 - @as(u64, bits);
                                const pad_c = try self.func.addIconst(self.gpa, self.cur_bb, .i64, pad);
                                break :blk try self.func.appendInst(self.gpa, self.cur_bb, .sub, .i64, .{ .bin = .{ .a = clz128, .b = pad_c } });
                            },
                            .ctz => blk: {
                                const zero = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 0);
                                const sixty_four = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 64);
                                const lo_ctz = try self.func.appendInst(self.gpa, self.cur_bb, .ctz, .i64, .{ .un = .{ .a = p.lo } });
                                const hi_ctz = try self.func.appendInst(self.gpa, self.cur_bb, .ctz, .i64, .{ .un = .{ .a = hi } });
                                const hi_plus_64 = try self.func.appendInst(self.gpa, self.cur_bb, .add, .i64, .{ .bin = .{ .a = hi_ctz, .b = sixty_four } });
                                const lo_is_zero = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{
                                    .icmp = .{ .cond = .eq, .a = p.lo, .b = zero },
                                });
                                const ctz128 = try self.func.appendInst(self.gpa, self.cur_bb, .select, .i64, .{
                                    .select = .{ .cond = lo_is_zero, .t = hi_plus_64, .f = lo_ctz },
                                });
                                if (bits == 128) break :blk ctz128;
                                const hi_is_zero = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{
                                    .icmp = .{ .cond = .eq, .a = hi, .b = zero },
                                });
                                const both_zero = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, .i1, .{
                                    .bin = .{ .a = lo_is_zero, .b = hi_is_zero },
                                });
                                const bits_c = try self.func.addIconst(self.gpa, self.cur_bb, .i64, @as(u64, bits));
                                break :blk try self.func.appendInst(self.gpa, self.cur_bb, .select, .i64, .{
                                    .select = .{ .cond = both_zero, .t = bits_c, .f = ctz128 },
                                });
                            },
                            .popcount => blk: {
                                const lo_pop = try self.func.appendInst(self.gpa, self.cur_bb, .popcnt, .i64, .{ .un = .{ .a = p.lo } });
                                const hi_pop = try self.func.appendInst(self.gpa, self.cur_bb, .popcnt, .i64, .{ .un = .{ .a = hi } });
                                break :blk try self.func.appendInst(self.gpa, self.cur_bb, .add, .i64, .{ .bin = .{ .a = lo_pop, .b = hi_pop } });
                            },
                            else => unreachable,
                        };
                        const res = if (dst_sty == .i64)
                            raw
                        else if (dst_sty.bitSize(self.target) < 64)
                            try self.func.appendInst(self.gpa, self.cur_bb, .trunc, dst_sty, .{ .un = .{ .a = raw } })
                        else
                            try self.func.appendInst(self.gpa, self.cur_bb, .zext, dst_sty, .{ .un = .{ .a = raw } });
                        self.vals[bi] = .{ .scalar = res };
                        continue;
                    }
                    const src_sty = self.mapScalarType(src_ty) orelse return self.fail("bitcnt_src");
                    if (!src_sty.isInt()) return self.fail("bitcnt_nonint");
                    const raw_a = try self.lowerScalarRef(ty_op.operand);
                    if (self.oddSignedBits(src_ty) != null) return self.fail("odd_signed_bitcnt");
                    const odd_bits = self.oddUnsignedBits(src_ty);
                    const a = if (odd_bits != null) try self.maskOddIfNeeded(raw_a, src_ty, src_sty) else raw_a;
                    const op: ir.Opcode = switch (tag) {
                        .clz => .clz,
                        .ctz => .ctz,
                        .popcount => .popcnt,
                        else => unreachable,
                    };
                    const raw = if (odd_bits) |ob| switch (tag) {
                        .clz => blk: {
                            // `a` is masked to `ob` bits in a wider `src_sty` container, so
                            // `clz(a)` includes `container_bits - ob` leading zero padding bits.
                            const lead = try self.func.appendInst(self.gpa, self.cur_bb, .clz, src_sty, .{ .un = .{ .a = a } });
                            const pad: u64 = src_sty.bitSize(self.target) - ob;
                            const pad_c = try self.func.addIconst(self.gpa, self.cur_bb, src_sty, pad);
                            break :blk try self.func.appendInst(self.gpa, self.cur_bb, .sub, src_sty, .{ .bin = .{ .a = lead, .b = pad_c } });
                        },
                        .ctz => blk: {
                            // Setting bit `ob` forces `ctz(0)` to return `ob` without a branch.
                            const sentinel_c = try self.func.addIconst(self.gpa, self.cur_bb, src_sty, @as(u64, 1) << @intCast(ob));
                            const with_sentinel = try self.func.appendInst(self.gpa, self.cur_bb, .bit_or, src_sty, .{ .bin = .{ .a = a, .b = sentinel_c } });
                            break :blk try self.func.appendInst(self.gpa, self.cur_bb, .ctz, src_sty, .{ .un = .{ .a = with_sentinel } });
                        },
                        .popcount => try self.func.appendInst(self.gpa, self.cur_bb, .popcnt, src_sty, .{ .un = .{ .a = a } }),
                        else => unreachable,
                    } else try self.func.appendInst(self.gpa, self.cur_bb, op, src_sty, .{ .un = .{ .a = a } });
                    const res = if (dst_sty == src_sty)
                        raw
                    else if (dst_sty.bitSize(self.target) < src_sty.bitSize(self.target))
                        try self.func.appendInst(self.gpa, self.cur_bb, .trunc, dst_sty, .{ .un = .{ .a = raw } })
                    else
                        try self.func.appendInst(self.gpa, self.cur_bb, .zext, dst_sty, .{ .un = .{ .a = raw } });
                    self.vals[bi] = .{ .scalar = res };
                },
                .byte_swap => {
                    const ty_op = datas[bi].ty_op;
                    const ty = ty_op.ty;
                    if (self.pairIntBits(ty)) |bits| {
                        // Only unsigned byte-multiple widths (`u72`..`u128`) are valid `@byteSwap` targets.
                        // Swapping the two lanes and right-shifting by `128 - bits` drops swapped upper junk bits.
                        if (self.isSignedIntType(ty)) return self.fail("odd_signed_bswap");
                        if (bits % 8 != 0) return self.fail("bswap_odd");
                        const p = try self.lowerPair128Ref(ty_op.operand);
                        const new_lo_full = try self.func.appendInst(self.gpa, self.cur_bb, .bswap, .i64, .{ .un = .{ .a = p.hi } });
                        const new_hi_full = try self.func.appendInst(self.gpa, self.cur_bb, .bswap, .i64, .{ .un = .{ .a = p.lo } });
                        if (bits == 128) {
                            self.vals[bi] = .{ .pair128 = .{ .lo = new_lo_full, .hi = new_hi_full } };
                        } else {
                            const shift: u64 = 128 - @as(u64, bits);
                            const inv_shift: u64 = 64 - shift;
                            const sh_c = try self.func.addIconst(self.gpa, self.cur_bb, .i64, shift);
                            const inv_c = try self.func.addIconst(self.gpa, self.cur_bb, .i64, inv_shift);
                            const lo_part = try self.func.appendInst(self.gpa, self.cur_bb, .shr_u, .i64, .{ .bin = .{ .a = new_lo_full, .b = sh_c } });
                            const carry = try self.func.appendInst(self.gpa, self.cur_bb, .shl, .i64, .{ .bin = .{ .a = new_hi_full, .b = inv_c } });
                            const lo = try self.func.appendInst(self.gpa, self.cur_bb, .bit_or, .i64, .{ .bin = .{ .a = lo_part, .b = carry } });
                            const hi = try self.func.appendInst(self.gpa, self.cur_bb, .shr_u, .i64, .{ .bin = .{ .a = new_hi_full, .b = sh_c } });
                            self.vals[bi] = .{ .pair128 = .{ .lo = lo, .hi = hi } };
                        }
                        continue;
                    }
                    const sty = self.mapScalarType(ty) orelse return self.fail("bswap_ty");
                    if (!sty.isInt()) return self.fail("bswap_nonint");
                    const a = try self.lowerScalarRef(ty_op.operand);
                    var id = try self.func.appendInst(self.gpa, self.cur_bb, .bswap, sty, .{ .un = .{ .a = a } });
                    if (self.oddSignedBits(ty) != null) return self.fail("odd_signed_bswap");
                    if (self.oddUnsignedBits(ty)) |ob| {
                        // Only byte-multiple odd widths (`u24`/`u40`/`u48`/`u56`) are valid `@byteSwap` targets.
                        // Right-shifting the container bswap puts the swapped bytes in `[0..ob]` and zeroes upper bits.
                        if (ob % 8 != 0) return self.fail("bswap_odd");
                        const shift_amt = sty.bitSize(self.target) - ob;
                        const sh = try self.func.addIconst(self.gpa, self.cur_bb, sty, shift_amt);
                        id = try self.func.appendInst(self.gpa, self.cur_bb, .shr_u, sty, .{ .bin = .{ .a = id, .b = sh } });
                    }
                    self.vals[bi] = .{ .scalar = id };
                },
                .bit_reverse => {
                    const target = self.zcu.getTarget();
                    const is_x86_64 = target.cpu.arch == .x86_64 and !self.is_spirv_kernel;
                    if (!self.isAarch64() and !is_x86_64) return self.fail("bit_reverse");
                    const ty_op = datas[bi].ty_op;
                    const ty = ty_op.ty;
                    const sty = self.mapScalarType(ty) orelse return self.fail("bit_reverse_ty");
                    if (!sty.isInt()) return self.fail("bit_reverse_nonint");
                    const a = try self.lowerScalarRef(ty_op.operand);
                    // On x86_64 with SSE4.1+ (guarantees SSSE3 `vpshufb`, `pinsrd`/`pinsrq`,
                    // `pextrb`/`pextrw`), lower `i8`/`i16`/`i32`/`i64` bit-reverse via a
                    // zero-memory-load nibble-LUT `vpshufb` sequence in SSA IR so GVN + LICM
                    // deduplicate and hoist the LUT/mask constants out of loops, cutting
                    // per-iteration instructions in half and freeing GP ALU ports.
                    var id: InstId = if (is_x86_64 and !target.cpu.has(.x86, .soft_float) and
                        target.cpu.has(.x86, .sse4_1) and
                        (sty == .i8 or sty == .i16 or sty == .i32 or sty == .i64))
                    blk_shuf: {
                        const lut_lo0 = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 0x0e06_0a02_0c04_0800);
                        const lut_lo1 = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 0x0f07_0b03_0d05_0901);
                        // Build `lut_lo` from `vsplat(.i64, lut_lo0)` rather than `vzero` so LICM
                        // hoists `lut_lo` and `lut_hi` completely out of loops (`vzero` is not hoisted).
                        const lut_a = try self.func.appendInst(self.gpa, self.cur_bb, .vsplat, .v128, .{
                            .vsplat = .{ .elem = .i64, .a = lut_lo0 },
                        });
                        const lut_lo = try self.func.appendInst(self.gpa, self.cur_bb, .vinsert, .v128, .{
                            .vinsert = .{ .elem = .i64, .lane = 1, .vec = lut_a, .val = lut_lo1 },
                        });
                        const lut_hi = try self.func.appendInst(self.gpa, self.cur_bb, .vshift_imm, .v128, .{
                            .vshift_imm = .{ .op = .shl, .elem = .i16, .amt = 4, .a = lut_lo },
                        });
                        const c0f = try self.func.addIconst(self.gpa, self.cur_bb, .i8, 0x0f);
                        const mask0f = try self.func.appendInst(self.gpa, self.cur_bb, .vsplat, .v128, .{
                            .vsplat = .{ .elem = .i8, .a = c0f },
                        });
                        const vz = try self.func.appendInst(self.gpa, self.cur_bb, .vzero, .v128, .{ .none = {} });
                        const vx = switch (sty) {
                            .i64 => try self.func.appendInst(self.gpa, self.cur_bb, .vinsert, .v128, .{
                                .vinsert = .{ .elem = .i64, .lane = 0, .vec = vz, .val = a },
                            }),
                            .i32 => try self.func.appendInst(self.gpa, self.cur_bb, .vinsert, .v128, .{
                                .vinsert = .{ .elem = .i32, .lane = 0, .vec = vz, .val = a },
                            }),
                            .i16, .i8 => blk_in: {
                                const a32 = try self.func.appendInst(self.gpa, self.cur_bb, .zext, .i32, .{ .un = .{ .a = a } });
                                break :blk_in try self.func.appendInst(self.gpa, self.cur_bb, .vinsert, .v128, .{
                                    .vinsert = .{ .elem = .i32, .lane = 0, .vec = vz, .val = a32 },
                                });
                            },
                            else => unreachable,
                        };
                        const lo_nib = try self.func.appendInst(self.gpa, self.cur_bb, .vbin, .v128, .{
                            .vbin = .{ .op = .bit_and, .elem = .i8, .a = vx, .b = mask0f },
                        });
                        const hi_sh = try self.func.appendInst(self.gpa, self.cur_bb, .vshift_imm, .v128, .{
                            .vshift_imm = .{ .op = .shr_u, .elem = .i16, .amt = 4, .a = vx },
                        });
                        const hi_nib = try self.func.appendInst(self.gpa, self.cur_bb, .vbin, .v128, .{
                            .vbin = .{ .op = .bit_and, .elem = .i8, .a = hi_sh, .b = mask0f },
                        });
                        const lo_rev = try self.func.appendInst(self.gpa, self.cur_bb, .vshufb, .v128, .{
                            .bin = .{ .a = lut_hi, .b = lo_nib },
                        });
                        const hi_rev = try self.func.appendInst(self.gpa, self.cur_bb, .vshufb, .v128, .{
                            .bin = .{ .a = lut_lo, .b = hi_nib },
                        });
                        const rev_bytes = try self.func.appendInst(self.gpa, self.cur_bb, .vbin, .v128, .{
                            .vbin = .{ .op = .bit_or, .elem = .i8, .a = lo_rev, .b = hi_rev },
                        });
                        const ve: ir.VecElem = switch (sty) {
                            .i8 => .i8,
                            .i16 => .i16,
                            .i32 => .i32,
                            .i64 => .i64,
                            else => unreachable,
                        };
                        const ext = try self.func.appendInst(self.gpa, self.cur_bb, .vextract, sty, .{
                            .vextract = .{ .elem = ve, .lane = 0, .a = rev_bytes },
                        });
                        break :blk_shuf if (sty == .i8)
                            ext
                        else
                            try self.func.appendInst(self.gpa, self.cur_bb, .bswap, sty, .{ .un = .{ .a = ext } });
                    } else try self.func.appendInst(self.gpa, self.cur_bb, .bit_reverse, sty, .{ .un = .{ .a = a } });
                    if (self.oddUnsignedBits(ty)) |ob| {
                        // Reversing the container moves `[0..ob)` to `[sty_bits - ob .. sty_bits)`;
                        // logical right-shift restores them to `[0..ob)` with zeroed upper bits.
                        const shift_amt = sty.bitSize(self.target) - ob;
                        if (shift_amt != 0) {
                            const sh = try self.func.addIconst(self.gpa, self.cur_bb, sty, shift_amt);
                            id = try self.func.appendInst(self.gpa, self.cur_bb, .shr_u, sty, .{ .bin = .{ .a = id, .b = sh } });
                        }
                    } else if (self.oddSignedBits(ty)) |ob| {
                        // Reversing the container puts original bit 0 (the new sign bit) at `sty_bits - 1`;
                        // arithmetic right-shift moves `[0..ob)` into place and sign-extends the container.
                        const shift_amt = sty.bitSize(self.target) - ob;
                        if (shift_amt != 0) {
                            const sh = try self.func.addIconst(self.gpa, self.cur_bb, sty, shift_amt);
                            id = try self.func.appendInst(self.gpa, self.cur_bb, .shr_s, sty, .{ .bin = .{ .a = id, .b = sh } });
                        }
                    }
                    self.vals[bi] = .{ .scalar = id };
                },
                .cmp_eq,
                .cmp_eq_optimized,
                .cmp_neq,
                .cmp_neq_optimized,
                .cmp_lt,
                .cmp_lt_optimized,
                .cmp_lte,
                .cmp_lte_optimized,
                .cmp_gt,
                .cmp_gt_optimized,
                .cmp_gte,
                .cmp_gte_optimized,
                => {
                    const bin = datas[bi].bin_op;
                    const lhs_ty = self.air.typeOf(bin.lhs, ip);
                    if (self.is128Int(lhs_ty)) {
                        self.vals[bi] = .{ .scalar = try self.lowerCmp128(tag, lhs_ty, bin.lhs, bin.rhs) };
                        continue;
                    }
                    if (self.isWideMemInt(lhs_ty)) {
                        self.vals[bi] = .{ .scalar = try self.lowerCmpWideInt(tag, lhs_ty, bin.lhs, bin.rhs) };
                        continue;
                    }
                    if (self.isA64F128(lhs_ty)) {
                        self.vals[bi] = .{ .scalar = try self.lowerCmpSoftF128(tag, bin.lhs, bin.rhs) };
                        continue;
                    }
                    if (self.isA64F80(lhs_ty)) {
                        self.vals[bi] = .{ .scalar = try self.lowerCmpSoftF80(tag, bin.lhs, bin.rhs) };
                        continue;
                    }
                    if (self.isScalarF16(lhs_ty)) {
                        self.vals[bi] = .{ .scalar = try self.lowerCmpSoftF16(tag, bin.lhs, bin.rhs) };
                        continue;
                    }
                    if (lhs_ty.zigTypeTag(zcu) == .optional and
                        !self.isSupportedPtrLikeOptional(lhs_ty) and
                        !self.isErrSetOptional(lhs_ty))
                    {
                        const is_eq = switch (tag) {
                            .cmp_eq, .cmp_eq_optimized => true,
                            .cmp_neq, .cmp_neq_optimized => false,
                            else => return self.fail("cmp_opt_ord"),
                        };
                        self.vals[bi] = .{ .scalar = try self.lowerCmpOptional(lhs_ty, bin.lhs, bin.rhs, is_eq) };
                        continue;
                    }
                    const sty = self.mapScalarType(lhs_ty) orelse return self.fail("cmp_ty");
                    const a = try self.lowerScalarRef(bin.lhs);
                    const b = try self.lowerScalarRef(bin.rhs);
                    if (sty.isFloat()) {
                        const fcond: FCmpCond = switch (tag) {
                            .cmp_eq, .cmp_eq_optimized => .oeq,
                            .cmp_neq, .cmp_neq_optimized => .une,
                            .cmp_lt, .cmp_lt_optimized => .olt,
                            .cmp_lte, .cmp_lte_optimized => .ole,
                            .cmp_gt, .cmp_gt_optimized => .ogt,
                            .cmp_gte, .cmp_gte_optimized => .oge,
                            else => unreachable,
                        };
                        const id = try self.func.appendInst(self.gpa, self.cur_bb, .fcmp, .i1, .{
                            .fcmp = .{ .cond = fcond, .a = a, .b = b },
                        });
                        self.vals[bi] = .{ .scalar = id };
                    } else if (sty.isInt() or sty == .ptr) {
                        const signed = self.isSignedIntType(lhs_ty);
                        const a_cmp = if (sty.isInt()) try self.canonOddIfNeeded(a, lhs_ty, sty) else a;
                        const b_cmp = if (sty.isInt()) try self.canonOddIfNeeded(b, lhs_ty, sty) else b;
                        const icond: ICmpCond = switch (tag) {
                            .cmp_eq, .cmp_eq_optimized => .eq,
                            .cmp_neq, .cmp_neq_optimized => .ne,
                            .cmp_lt, .cmp_lt_optimized => if (signed) .slt else .ult,
                            .cmp_lte, .cmp_lte_optimized => if (signed) .sle else .ule,
                            .cmp_gt, .cmp_gt_optimized => if (signed) .sgt else .ugt,
                            .cmp_gte, .cmp_gte_optimized => if (signed) .sge else .uge,
                            else => unreachable,
                        };
                        const id = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{
                            .icmp = .{ .cond = icond, .a = a_cmp, .b = b_cmp },
                        });
                        self.vals[bi] = .{ .scalar = id };
                    } else {
                        return self.fail("cmp_op");
                    }
                },
                .is_null, .is_non_null => {
                    const un_op = datas[bi].un_op;
                    const op_ty = self.air.typeOf(un_op, ip);
                    const v = try self.lowerRef(un_op);
                    self.vals[bi] = .{ .scalar = try self.emitIsNull(v, op_ty, tag == .is_non_null) };
                },
                .is_null_ptr, .is_non_null_ptr => {
                    const un_op = datas[bi].un_op;
                    const ptr_ty = self.air.typeOf(un_op, ip);
                    const ptr_id = try self.lowerScalarRef(un_op);
                    self.vals[bi] = .{ .scalar = try self.emitIsNullPtr(ptr_id, ptr_ty, tag == .is_non_null_ptr) };
                },
                .optional_payload => {
                    const ty_op = datas[bi].ty_op;
                    const opt_ty = self.air.typeOf(ty_op.operand, ip);
                    const child_ty = ty_op.ty;
                    if (!child_ty.hasRuntimeBits(zcu)) {
                        self.vals[bi] = .void;
                        continue;
                    }
                    if (opt_ty.optionalReprIsPayload(zcu)) {
                        self.vals[bi] = try self.lowerRef(ty_op.operand);
                    } else {
                        const v = try self.lowerRef(ty_op.operand);
                        if (v != .mem) return self.fail("opt_pay_mem");
                        const al = opt_ty.abiAlignment(zcu).toByteUnits() orelse 1;
                        self.vals[bi] = try self.emitLoadVal(v.mem.ptr, 0, child_ty, memFlagsForAlign(al, false));
                    }
                },
                .optional_payload_ptr => {
                    const ty_op = datas[bi].ty_op;
                    const ptr_ty = self.air.typeOf(ty_op.operand, ip);
                    if (!self.isSupportedScalarPtr(ptr_ty) or !self.isSupportedScalarPtr(ty_op.ty)) return self.fail("opt_pay_ptr_ty");
                    // Payload is always at offset 0 for both ptr-like and non-ptr optionals!
                    self.vals[bi] = .{ .scalar = try self.lowerScalarRef(ty_op.operand) };
                },
                .optional_payload_ptr_set => {
                    const ty_op = datas[bi].ty_op;
                    const ptr_ty = self.air.typeOf(ty_op.operand, ip);
                    if (!self.isSupportedScalarPtr(ptr_ty) or !self.isSupportedScalarPtr(ty_op.ty)) return self.fail("opt_pay_ptr_set_ty");
                    const opt_ty = ptr_ty.childType(zcu);
                    const ptr_id = try self.lowerScalarRef(ty_op.operand);
                    if (!opt_ty.optionalReprIsPayload(zcu)) {
                        const child_size = opt_ty.optionalChild(zcu).abiSize(zcu);
                        if (child_size > std.math.maxInt(i32)) return self.fail("opt_set_off");
                        const flags = try self.memFlagsForPtr(ptr_ty);
                        const one = try self.func.addIconst(self.gpa, self.cur_bb, .i8, 1);
                        _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
                            .store = .{ .ptr = ptr_id, .val = one, .off = @intCast(child_size), .flags = subFlags(flags, child_size) },
                        });
                    }
                    self.vals[bi] = .{ .scalar = ptr_id };
                },
                .wrap_optional => {
                    const ty_op = datas[bi].ty_op;
                    const opt_ty = ty_op.ty;
                    const child_ty = opt_ty.optionalChild(zcu);
                    if (opt_ty.optionalReprIsPayload(zcu)) {
                        self.vals[bi] = try self.lowerRef(ty_op.operand);
                    } else {
                        const slot_ptr = try self.allocSlotForType(opt_ty);
                        const al = opt_ty.abiAlignment(zcu).toByteUnits() orelse 1;
                        const flags = memFlagsForAlign(al, false);
                        if (child_ty.hasRuntimeBits(zcu)) {
                            const pay_val = try self.lowerRef(ty_op.operand);
                            try self.emitStoreVal(slot_ptr, 0, child_ty, pay_val, flags, false);
                        }
                        const child_size = child_ty.abiSize(zcu);
                        if (child_size > std.math.maxInt(i32)) return self.fail("wrap_opt_off");
                        const one = try self.func.addIconst(self.gpa, self.cur_bb, .i8, 1);
                        _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
                            .store = .{ .ptr = slot_ptr, .val = one, .off = @intCast(child_size), .flags = subFlags(flags, child_size) },
                        });
                        self.vals[bi] = .{ .mem = .{ .ptr = slot_ptr, .ty = opt_ty } };
                    }
                },
                .is_err, .is_non_err => {
                    const un_op = datas[bi].un_op;
                    const eu_ty = self.air.typeOf(un_op, ip);
                    const eu_val = try self.lowerRef(un_op);
                    const err_code = try self.emitErrCodeOfEu(eu_val, eu_ty);
                    const err_sty = self.func.instConst(err_code).ty;
                    const zero = try self.func.addIconst(self.gpa, self.cur_bb, err_sty, 0);
                    const cond: ICmpCond = if (tag == .is_err) .ne else .eq;
                    self.vals[bi] = .{ .scalar = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{
                        .icmp = .{ .cond = cond, .a = err_code, .b = zero },
                    }) };
                },
                .is_err_ptr, .is_non_err_ptr => {
                    const un_op = datas[bi].un_op;
                    const eu_ptr_ty = self.air.typeOf(un_op, ip);
                    const ptr_id = try self.lowerScalarRef(un_op);
                    const err_code = try self.emitErrCodeOfEuPtr(ptr_id, eu_ptr_ty);
                    const err_sty = self.func.instConst(err_code).ty;
                    const zero = try self.func.addIconst(self.gpa, self.cur_bb, err_sty, 0);
                    const cond: ICmpCond = if (tag == .is_err_ptr) .ne else .eq;
                    self.vals[bi] = .{ .scalar = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{
                        .icmp = .{ .cond = cond, .a = err_code, .b = zero },
                    }) };
                },
                .is_named_enum_value => {
                    const un_op = datas[bi].un_op;
                    const enum_ty = self.air.typeOf(un_op, ip);
                    if (ip.indexToKey(enum_ty.toIntern()) != .enum_type) return self.fail("is_named_enum_non_enum");
                    const loaded_enum = ip.loadEnumType(enum_ty.toIntern());
                    const tag_ty = Type.fromInterned(loaded_enum.int_tag_type);
                    const int_info = tag_ty.intInfo(zcu);
                    if (int_info.bits == 0) {
                        const c = try self.func.addIconst(self.gpa, self.cur_bb, .i1, if (loaded_enum.field_names.len > 0) 1 else 0);
                        self.vals[bi] = .{ .scalar = c };
                    } else {
                        if (int_info.bits > 64) return self.fail("is_named_enum_wide");
                        const sty = self.mapScalarType(tag_ty) orelse return self.fail("is_named_enum_ty");
                        const sty_bits = sty.bitSize(self.target);
                        var val = try self.lowerScalarRef(un_op);
                        if (int_info.bits < sty_bits) {
                            if (int_info.signedness == .unsigned) {
                                const mask: u64 = (@as(u64, 1) << @intCast(int_info.bits)) - 1;
                                const cm = try self.func.addIconst(self.gpa, self.cur_bb, sty, mask);
                                val = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, sty, .{ .bin = .{ .a = val, .b = cm } });
                            } else {
                                const sh = try self.func.addIconst(self.gpa, self.cur_bb, sty, sty_bits - int_info.bits);
                                const shl_v = try self.func.appendInst(self.gpa, self.cur_bb, .shl, sty, .{ .bin = .{ .a = val, .b = sh } });
                                val = try self.func.appendInst(self.gpa, self.cur_bb, .shr_s, sty, .{ .bin = .{ .a = shl_v, .b = sh } });
                            }
                        }

                        if (loaded_enum.field_values.len == 0) {
                            const n_fields: u64 = loaded_enum.field_names.len;
                            if (n_fields == 0) {
                                self.vals[bi] = .{ .scalar = try self.func.addIconst(self.gpa, self.cur_bb, .i1, 0) };
                            } else if (int_info.bits < 64 and n_fields == (@as(u64, 1) << @intCast(int_info.bits))) {
                                self.vals[bi] = .{ .scalar = try self.func.addIconst(self.gpa, self.cur_bb, .i1, 1) };
                            } else {
                                const cn = try self.func.addIconst(self.gpa, self.cur_bb, sty, n_fields);
                                self.vals[bi] = .{ .scalar = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{
                                    .icmp = .{ .cond = .ult, .a = val, .b = cn },
                                }) };
                            }
                        } else {
                            const fvals = loaded_enum.field_values.get(ip);
                            if (fvals.len == 0) {
                                self.vals[bi] = .{ .scalar = try self.func.addIconst(self.gpa, self.cur_bb, .i1, 0) };
                            } else if (fvals.len <= 16) {
                                const sty_mask: u64 = if (sty_bits == 64) std.math.maxInt(u64) else (@as(u64, 1) << @intCast(sty_bits)) - 1;
                                var acc: InstId = .none;
                                for (fvals) |fv_ip| {
                                    const fv = Value.fromInterned(fv_ip);
                                    const raw_bits: u64 = if (int_info.signedness == .signed)
                                        @bitCast(fv.toSignedInt(zcu))
                                    else
                                        fv.toUnsignedInt(zcu);
                                    const cf = try self.func.addIconst(self.gpa, self.cur_bb, sty, raw_bits & sty_mask);
                                    const eq_i = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{
                                        .icmp = .{ .cond = .eq, .a = val, .b = cf },
                                    });
                                    acc = if (acc == .none)
                                        eq_i
                                    else
                                        try self.func.appendInst(self.gpa, self.cur_bb, .bit_or, .i1, .{ .bin = .{ .a = acc, .b = eq_i } });
                                }
                                self.vals[bi] = .{ .scalar = acc };
                            } else {
                                return self.fail("is_named_enum_large");
                            }
                        }
                    }
                },
                .error_name => {
                    if (!self.isAarch64()) return self.fail("error_name_arch");
                    const err_bits = zcu.errorSetBits();
                    if (err_bits == 0 or err_bits > 32) return self.fail("error_name_bits");
                    const un_op = datas[bi].un_op;
                    const err_ty = self.air.typeOf(un_op, ip);
                    const err_sty = self.mapScalarType(err_ty) orelse return self.fail("error_name_ty");
                    if (!err_sty.isInt()) return self.fail("error_name_nonint");
                    const raw_err = try self.lowerScalarRef(un_op);
                    const masked_err = try self.maskOddIfNeeded(raw_err, err_ty, err_sty);
                    const err_i64 = if (err_sty == .i64)
                        masked_err
                    else
                        try self.func.appendInst(self.gpa, self.cur_bb, .zext, .i64, .{ .un = .{ .a = masked_err } });

                    // Match `codegen/aarch64/Select.zig`'s `.error_name` table lookup:
                    // `LazySymbol{ .kind = .const_data (1), .ty = .anyerror_type }` holds a table of
                    // `u32` byte offsets indexed by error code followed by sentinel-0 strings relative
                    // to the same base address.
                    const lazy_id = try self.func.addLazySym(self.gpa, 1, @backingInt(InternPool.Index.anyerror_type));
                    const base = try self.func.appendInst(self.gpa, self.cur_bb, .sym_addr, .ptr, .{
                        .sym = .{ .kind = .lazy_sym, .id = lazy_id },
                    });
                    const sh2 = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 2);
                    const entry_off = try self.func.appendInst(self.gpa, self.cur_bb, .shl, .i64, .{
                        .bin = .{ .a = err_i64, .b = sh2 },
                    });
                    const entry_ptr = try self.func.appendInst(self.gpa, self.cur_bb, .ptr_add, .ptr, .{
                        .bin = .{ .a = base, .b = entry_off },
                    });
                    const start_u32 = try self.func.appendInst(self.gpa, self.cur_bb, .load, .i32, .{
                        .load = .{ .ptr = entry_ptr, .off = 0, .flags = MemFlags.fromAlign(4) },
                    });
                    const end_u32 = try self.func.appendInst(self.gpa, self.cur_bb, .load, .i32, .{
                        .load = .{ .ptr = entry_ptr, .off = 4, .flags = MemFlags.fromAlign(4) },
                    });
                    const start_i64 = try self.func.appendInst(self.gpa, self.cur_bb, .zext, .i64, .{
                        .un = .{ .a = start_u32 },
                    });
                    const name_ptr = try self.func.appendInst(self.gpa, self.cur_bb, .ptr_add, .ptr, .{
                        .bin = .{ .a = base, .b = start_i64 },
                    });
                    const one_i32 = try self.func.addIconst(self.gpa, self.cur_bb, .i32, 1);
                    const end_m1 = try self.func.appendInst(self.gpa, self.cur_bb, .sub, .i32, .{
                        .bin = .{ .a = end_u32, .b = one_i32 },
                    });
                    const len_u32 = try self.func.appendInst(self.gpa, self.cur_bb, .sub, .i32, .{
                        .bin = .{ .a = end_m1, .b = start_u32 },
                    });
                    const ptr_int_ty = self.ptrIntTy();
                    const name_len = if (ptr_int_ty == .i32)
                        len_u32
                    else
                        try self.func.appendInst(self.gpa, self.cur_bb, .zext, ptr_int_ty, .{ .un = .{ .a = len_u32 } });
                    self.vals[bi] = .{ .slice = .{ .ptr = name_ptr, .len = name_len } };
                },
                .tag_name => {
                    const un_op = datas[bi].un_op;
                    const enum_ty = self.air.typeOf(un_op, ip);
                    if (ip.indexToKey(enum_ty.toIntern()) != .enum_type) return self.fail("tag_name_non_enum");
                    const loaded_enum = ip.loadEnumType(enum_ty.toIntern());
                    const names = loaded_enum.field_names.get(ip);
                    if (names.len == 0) return self.fail("tag_name_empty");
                    const ptr_int_ty = self.ptrIntTy();

                    const tag_ty = Type.fromInterned(loaded_enum.int_tag_type);
                    const int_info = tag_ty.intInfo(zcu);
                    // On backends without `.is_named_enum_value` (e.g. AArch64), `Sema` does not
                    // emit a pre-check for `@tagName`, so trap here on unnamed values in safe builds.
                    const need_tag_safety = loaded_enum.nonexhaustive and
                        self.is_safe_mode and
                        !zcu.backendSupportsFeature(.is_named_enum_value);

                    if (names.len > 64) {
                        if (int_info.bits == 0 or int_info.bits > 64) return self.fail("tag_name_large");
                        const fvals = if (loaded_enum.field_values.len > 0) loaded_enum.field_values.get(ip) else &.{};
                        const sty = self.mapScalarType(tag_ty) orelse return self.fail("tag_name_ty");
                        const sty_bits = sty.bitSize(self.target);
                        const sty_mask: u64 = if (sty_bits == 64) std.math.maxInt(u64) else (@as(u64, 1) << @intCast(sty_bits)) - 1;
                        // Check whether tag values are dense/contiguous so we can use an O(1) offset table;
                        // otherwise fall back to a sorted `(tags[], offsets[], blob)` UAV table with O(log N) binary search.
                        var base_bits: u64 = 0;
                        var is_contiguous = true;
                        if (fvals.len > 0) {
                            if (fvals.len != names.len) return self.fail("tag_name_large");
                            const fv0 = Value.fromInterned(fvals[0]);
                            base_bits = if (int_info.signedness == .signed)
                                @bitCast(fv0.toSignedInt(zcu))
                            else
                                fv0.toUnsignedInt(zcu);
                            for (fvals[1..], 1..) |fv_ip, i| {
                                const fv = Value.fromInterned(fv_ip);
                                const cur_bits: u64 = if (int_info.signedness == .signed)
                                    @bitCast(fv.toSignedInt(zcu))
                                else
                                    fv.toUnsignedInt(zcu);
                                if (cur_bits != base_bits +% @as(u64, i)) {
                                    is_contiguous = false;
                                    break;
                                }
                            }
                        }

                        var blob: std.ArrayList(u8) = .empty;
                        defer blob.deinit(self.gpa);
                        const off_elems = try self.gpa.alloc(InternPool.Index, names.len + 1);
                        defer self.gpa.free(off_elems);

                        var tag_uav: u32 = 0;
                        var tag_entry_shift: u64 = 0;
                        var tag_entry_align: u64 = 1;

                        if (is_contiguous) {
                            var cur_off: u32 = 0;
                            for (names, 0..) |name_ip, idx| {
                                const s = name_ip.toSlice(ip);
                                off_elems[idx] = try self.pt.intern(.{ .int = .{
                                    .ty = .u32_type,
                                    .storage = .{ .u64 = cur_off },
                                } });
                                try blob.appendSlice(self.gpa, s);
                                try blob.append(self.gpa, 0);
                                cur_off = std.math.add(u32, cur_off, @intCast(s.len + 1)) catch return self.fail("tag_name_large");
                            }
                            off_elems[names.len] = try self.pt.intern(.{ .int = .{
                                .ty = .u32_type,
                                .storage = .{ .u64 = cur_off },
                            } });
                        } else {
                            // Sort entries by canonical unsigned `sty`-width bit pattern so both
                            // signed and unsigned (and odd-width) enums share a single `.ult` binary search.
                            const TagNameEntry = struct {
                                bits: u64,
                                name_ip: InternPool.NullTerminatedString,
                                fn lessThan(_: void, a: @This(), b: @This()) bool {
                                    return a.bits < b.bits;
                                }
                            };
                            const tag_entry_bits: u16 = switch (sty) {
                                .i8 => 8,
                                .i16 => 16,
                                .i32 => 32,
                                .i64 => 64,
                                else => return self.fail("tag_name_ty"),
                            };
                            tag_entry_shift = switch (sty) {
                                .i8 => 0,
                                .i16 => 1,
                                .i32 => 2,
                                .i64 => 3,
                                else => unreachable,
                            };
                            tag_entry_align = tag_entry_bits / 8;
                            const tag_entry_ty = try self.pt.intType(.unsigned, tag_entry_bits);

                            const entries = try self.gpa.alloc(TagNameEntry, names.len);
                            defer self.gpa.free(entries);
                            for (names, 0..) |name_ip, i| {
                                const fv = Value.fromInterned(fvals[i]);
                                const raw_bits: u64 = if (int_info.signedness == .signed)
                                    @bitCast(fv.toSignedInt(zcu))
                                else
                                    fv.toUnsignedInt(zcu);
                                entries[i] = .{
                                    .bits = raw_bits & sty_mask,
                                    .name_ip = name_ip,
                                };
                            }
                            std.mem.sort(TagNameEntry, entries, {}, TagNameEntry.lessThan);

                            const tag_elems = try self.gpa.alloc(InternPool.Index, names.len);
                            defer self.gpa.free(tag_elems);
                            var cur_off: u32 = 0;
                            for (entries, 0..) |entry, idx| {
                                tag_elems[idx] = try self.pt.intern(.{ .int = .{
                                    .ty = tag_entry_ty.toIntern(),
                                    .storage = .{ .u64 = entry.bits },
                                } });
                                const s = entry.name_ip.toSlice(ip);
                                off_elems[idx] = try self.pt.intern(.{ .int = .{
                                    .ty = .u32_type,
                                    .storage = .{ .u64 = cur_off },
                                } });
                                try blob.appendSlice(self.gpa, s);
                                try blob.append(self.gpa, 0);
                                cur_off = std.math.add(u32, cur_off, @intCast(s.len + 1)) catch return self.fail("tag_name_large");
                            }
                            off_elems[names.len] = try self.pt.intern(.{ .int = .{
                                .ty = .u32_type,
                                .storage = .{ .u64 = cur_off },
                            } });

                            const tag_arr_ty = try self.pt.arrayType(.{
                                .len = names.len,
                                .child = tag_entry_ty.toIntern(),
                            });
                            const tag_ptr_ty = try self.pt.singleConstPtrType(tag_arr_ty);
                            const tag_arr_val = try self.pt.intern(.{ .aggregate = .{
                                .ty = tag_arr_ty.toIntern(),
                                .storage = .{ .elems = tag_elems },
                            } });
                            tag_uav = try self.func.addUav(self.gpa, @backingInt(tag_arr_val), @backingInt(tag_ptr_ty.toIntern()));
                        }

                        const blob_str = try zcu.intern_pool.getOrPutString(self.gpa, zcu.comp.io, self.pt.tid, blob.items, .maybe_embedded_nulls);
                        const blob_arr_ty = try self.pt.arrayType(.{
                            .len = blob.items.len,
                            .child = .u8_type,
                        });
                        const blob_ptr_ty = try self.pt.singleConstPtrType(blob_arr_ty);
                        const blob_arr_val = try self.pt.intern(.{ .aggregate = .{
                            .ty = blob_arr_ty.toIntern(),
                            .storage = .{ .bytes = blob_str },
                        } });
                        const blob_uav = try self.func.addUav(self.gpa, @backingInt(blob_arr_val), @backingInt(blob_ptr_ty.toIntern()));

                        const off_arr_ty = try self.pt.arrayType(.{
                            .len = names.len + 1,
                            .child = .u32_type,
                        });
                        const off_ptr_ty = try self.pt.singleConstPtrType(off_arr_ty);
                        const off_arr_val = try self.pt.intern(.{ .aggregate = .{
                            .ty = off_arr_ty.toIntern(),
                            .storage = .{ .elems = off_elems },
                        } });
                        const off_uav = try self.func.addUav(self.gpa, @backingInt(off_arr_val), @backingInt(off_ptr_ty.toIntern()));

                        const raw_val = try self.lowerScalarRef(un_op);
                        const val = try self.canonOddIfNeeded(raw_val, tag_ty, sty);
                        const ptr_int_bits = ptr_int_ty.bitSize(self.target);
                        // Compare at full `max(sty_bits, ptr_int_bits)` width so upper bits of
                        // 64-bit tags on 32-bit targets can never truncate/alias into a valid tag.
                        const cmp_sty = if (sty_bits > ptr_int_bits) sty else ptr_int_ty;

                        const idx_val = if (is_contiguous) blk_idx: {
                            const adj_val = if (base_bits == 0) val else blk_adj: {
                                const base_c = try self.func.addIconst(self.gpa, self.cur_bb, sty, base_bits & sty_mask);
                                break :blk_adj try self.func.appendInst(self.gpa, self.cur_bb, .sub, sty, .{ .bin = .{ .a = val, .b = base_c } });
                            };
                            if (need_tag_safety) {
                                const cmp_val = if (cmp_sty == sty)
                                    adj_val
                                else
                                    try self.func.appendInst(self.gpa, self.cur_bb, .zext, cmp_sty, .{ .un = .{ .a = adj_val } });
                                const count_c = try self.func.addIconst(self.gpa, self.cur_bb, cmp_sty, names.len);
                                const in_range = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{
                                    .icmp = .{ .cond = .ult, .a = cmp_val, .b = count_c },
                                });
                                const ok_bb = try self.func.addBlock(self.gpa);
                                const trap_bb = try self.func.addBlock(self.gpa);
                                _ = try self.func.addBrIf(self.gpa, self.cur_bb, in_range, ok_bb, &.{}, trap_bb, &.{});
                                _ = try self.func.appendInst(self.gpa, trap_bb, .trap, .void, .{ .none = {} });
                                self.cur_bb = ok_bb;
                            }
                            break :blk_idx if (sty == ptr_int_ty)
                                adj_val
                            else if (sty_bits < ptr_int_bits)
                                try self.func.appendInst(self.gpa, self.cur_bb, .zext, ptr_int_ty, .{ .un = .{ .a = adj_val } })
                            else
                                try self.func.appendInst(self.gpa, self.cur_bb, .trunc, ptr_int_ty, .{ .un = .{ .a = adj_val } });
                        } else blk_idx: {
                            const val_u = if (cmp_sty == sty)
                                val
                            else
                                try self.func.appendInst(self.gpa, self.cur_bb, .zext, cmp_sty, .{ .un = .{ .a = val } });
                            const tag_base = try self.func.appendInst(self.gpa, self.cur_bb, .sym_addr, .ptr, .{
                                .sym = .{ .kind = .uav, .id = tag_uav },
                            });
                            const zero_p = try self.func.addIconst(self.gpa, self.cur_bb, ptr_int_ty, 0);
                            const len_p = try self.func.addIconst(self.gpa, self.cur_bb, ptr_int_ty, names.len);
                            const one_p = try self.func.addIconst(self.gpa, self.cur_bb, ptr_int_ty, 1);
                            const tag_sh = try self.func.addIconst(self.gpa, self.cur_bb, ptr_int_ty, tag_entry_shift);

                            const hdr_bb = try self.func.addBlock(self.gpa);
                            const lo_p = try self.func.addBlockParam(self.gpa, hdr_bb, ptr_int_ty);
                            const hi_p = try self.func.addBlockParam(self.gpa, hdr_bb, ptr_int_ty);
                            const body_bb = try self.func.addBlock(self.gpa);
                            const step_bb = try self.func.addBlock(self.gpa);
                            const found_bb = try self.func.addBlock(self.gpa);
                            const idx_found = try self.func.addBlockParam(self.gpa, found_bb, ptr_int_ty);
                            const trap_bb = try self.func.addBlock(self.gpa);

                            _ = try self.func.addJmp(self.gpa, self.cur_bb, hdr_bb, &.{ zero_p, len_p });

                            const has_more = try self.func.appendInst(self.gpa, hdr_bb, .icmp, .i1, .{
                                .icmp = .{ .cond = .ult, .a = lo_p, .b = hi_p },
                            });
                            _ = try self.func.addBrIf(self.gpa, hdr_bb, has_more, body_bb, &.{}, trap_bb, &.{});
                            _ = try self.func.appendInst(self.gpa, trap_bb, .trap, .void, .{ .none = {} });

                            const span = try self.func.appendInst(self.gpa, body_bb, .sub, ptr_int_ty, .{
                                .bin = .{ .a = hi_p, .b = lo_p },
                            });
                            const half = try self.func.appendInst(self.gpa, body_bb, .shr_u, ptr_int_ty, .{
                                .bin = .{ .a = span, .b = one_p },
                            });
                            const mid = try self.func.appendInst(self.gpa, body_bb, .add, ptr_int_ty, .{
                                .bin = .{ .a = lo_p, .b = half },
                            });
                            const byte_off = if (tag_entry_shift == 0)
                                mid
                            else
                                try self.func.appendInst(self.gpa, body_bb, .shl, ptr_int_ty, .{
                                    .bin = .{ .a = mid, .b = tag_sh },
                                });
                            const cur_ptr = try self.func.appendInst(self.gpa, body_bb, .ptr_add, .ptr, .{
                                .bin = .{ .a = tag_base, .b = byte_off },
                            });
                            const cur_raw = try self.func.appendInst(self.gpa, body_bb, .load, sty, .{
                                .load = .{ .ptr = cur_ptr, .off = 0, .flags = MemFlags.fromAlign(@intCast(tag_entry_align)) },
                            });
                            const cur_val = if (cmp_sty == sty)
                                cur_raw
                            else
                                try self.func.appendInst(self.gpa, body_bb, .zext, cmp_sty, .{ .un = .{ .a = cur_raw } });
                            const is_eq = try self.func.appendInst(self.gpa, body_bb, .icmp, .i1, .{
                                .icmp = .{ .cond = .eq, .a = cur_val, .b = val_u },
                            });
                            _ = try self.func.addBrIf(self.gpa, body_bb, is_eq, found_bb, &.{mid}, step_bb, &.{});

                            const is_lt = try self.func.appendInst(self.gpa, step_bb, .icmp, .i1, .{
                                .icmp = .{ .cond = .ult, .a = cur_val, .b = val_u },
                            });
                            const mid_p1 = try self.func.appendInst(self.gpa, step_bb, .add, ptr_int_ty, .{
                                .bin = .{ .a = mid, .b = one_p },
                            });
                            const new_lo = try self.func.appendInst(self.gpa, step_bb, .select, ptr_int_ty, .{
                                .select = .{ .cond = is_lt, .t = mid_p1, .f = lo_p },
                            });
                            const new_hi = try self.func.appendInst(self.gpa, step_bb, .select, ptr_int_ty, .{
                                .select = .{ .cond = is_lt, .t = hi_p, .f = mid },
                            });
                            _ = try self.func.addJmp(self.gpa, step_bb, hdr_bb, &.{ new_lo, new_hi });

                            self.cur_bb = found_bb;
                            break :blk_idx idx_found;
                        };
                        const off_base = try self.func.appendInst(self.gpa, self.cur_bb, .sym_addr, .ptr, .{
                            .sym = .{ .kind = .uav, .id = off_uav },
                        });
                        const sh2 = try self.func.addIconst(self.gpa, self.cur_bb, ptr_int_ty, 2);
                        const entry_off = try self.func.appendInst(self.gpa, self.cur_bb, .shl, ptr_int_ty, .{
                            .bin = .{ .a = idx_val, .b = sh2 },
                        });
                        const entry_ptr = try self.func.appendInst(self.gpa, self.cur_bb, .ptr_add, .ptr, .{
                            .bin = .{ .a = off_base, .b = entry_off },
                        });
                        const start_u32 = try self.func.appendInst(self.gpa, self.cur_bb, .load, .i32, .{
                            .load = .{ .ptr = entry_ptr, .off = 0, .flags = MemFlags.fromAlign(4) },
                        });
                        const end_u32 = try self.func.appendInst(self.gpa, self.cur_bb, .load, .i32, .{
                            .load = .{ .ptr = entry_ptr, .off = 4, .flags = MemFlags.fromAlign(4) },
                        });
                        const one_u32 = try self.func.addIconst(self.gpa, self.cur_bb, .i32, 1);
                        const end_m1 = try self.func.appendInst(self.gpa, self.cur_bb, .sub, .i32, .{
                            .bin = .{ .a = end_u32, .b = one_u32 },
                        });
                        const len_u32 = try self.func.appendInst(self.gpa, self.cur_bb, .sub, .i32, .{
                            .bin = .{ .a = end_m1, .b = start_u32 },
                        });
                        const blob_base = try self.func.appendInst(self.gpa, self.cur_bb, .sym_addr, .ptr, .{
                            .sym = .{ .kind = .uav, .id = blob_uav },
                        });
                        const start_p = if (ptr_int_ty == .i32)
                            start_u32
                        else
                            try self.func.appendInst(self.gpa, self.cur_bb, .zext, ptr_int_ty, .{ .un = .{ .a = start_u32 } });
                        const name_ptr = try self.func.appendInst(self.gpa, self.cur_bb, .ptr_add, .ptr, .{
                            .bin = .{ .a = blob_base, .b = start_p },
                        });
                        const name_len = if (ptr_int_ty == .i32)
                            len_u32
                        else
                            try self.func.appendInst(self.gpa, self.cur_bb, .zext, ptr_int_ty, .{ .un = .{ .a = len_u32 } });
                        self.vals[bi] = .{ .slice = .{ .ptr = name_ptr, .len = name_len } };
                        continue;
                    }

                    // Helper closure isn't available in Zig, so materialize each field's
                    // sentinel-0 byte array UAV directly and fold into a branchless select chain.
                    const first_name_ip = names[0];
                    const first_len = first_name_ip.length(ip);
                    const first_arr_ty = try self.pt.arrayType(.{
                        .len = first_len,
                        .sentinel = .zero_u8,
                        .child = .u8_type,
                    });
                    const first_ptr_ty = try self.pt.singleConstPtrType(first_arr_ty);
                    const first_arr_val = try self.pt.intern(.{ .aggregate = .{
                        .ty = first_arr_ty.toIntern(),
                        .storage = .{ .bytes = first_name_ip.toString() },
                    } });
                    const first_uav = try self.func.addUav(self.gpa, @backingInt(first_arr_val), @backingInt(first_ptr_ty.toIntern()));
                    var acc_ptr = try self.func.appendInst(self.gpa, self.cur_bb, .sym_addr, .ptr, .{
                        .sym = .{ .kind = .uav, .id = first_uav },
                    });
                    var acc_len = try self.func.addIconst(self.gpa, self.cur_bb, ptr_int_ty, first_len);

                    if (int_info.bits != 0 and (names.len > 1 or need_tag_safety)) {
                        if (int_info.bits > 64) return self.fail("tag_name_wide");
                        const sty = self.mapScalarType(tag_ty) orelse return self.fail("tag_name_ty");
                        const sty_bits = sty.bitSize(self.target);
                        const sty_mask: u64 = if (sty_bits == 64) std.math.maxInt(u64) else (@as(u64, 1) << @intCast(sty_bits)) - 1;
                        const raw_val = try self.lowerScalarRef(un_op);
                        const val = try self.canonOddIfNeeded(raw_val, tag_ty, sty);
                        const fvals = if (loaded_enum.field_values.len > 0) loaded_enum.field_values.get(ip) else &.{};
                        var matched: InstId = .none;
                        if (need_tag_safety) {
                            const first_raw_bits: u64 = if (fvals.len > 0) blk_fv0: {
                                const fv0 = Value.fromInterned(fvals[0]);
                                break :blk_fv0 if (int_info.signedness == .signed)
                                    @bitCast(fv0.toSignedInt(zcu))
                                else
                                    fv0.toUnsignedInt(zcu);
                            } else 0;
                            const cf0 = try self.func.addIconst(self.gpa, self.cur_bb, sty, first_raw_bits & sty_mask);
                            matched = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{
                                .icmp = .{ .cond = .eq, .a = val, .b = cf0 },
                            });
                        }
                        for (names[1..], 1..) |name_ip, idx| {
                            const name_len = name_ip.length(ip);
                            const arr_ty = try self.pt.arrayType(.{
                                .len = name_len,
                                .sentinel = .zero_u8,
                                .child = .u8_type,
                            });
                            const ptr_ty = try self.pt.singleConstPtrType(arr_ty);
                            const arr_val = try self.pt.intern(.{ .aggregate = .{
                                .ty = arr_ty.toIntern(),
                                .storage = .{ .bytes = name_ip.toString() },
                            } });
                            const uav_idx = try self.func.addUav(self.gpa, @backingInt(arr_val), @backingInt(ptr_ty.toIntern()));
                            const cand_ptr = try self.func.appendInst(self.gpa, self.cur_bb, .sym_addr, .ptr, .{
                                .sym = .{ .kind = .uav, .id = uav_idx },
                            });
                            const cand_len = try self.func.addIconst(self.gpa, self.cur_bb, ptr_int_ty, name_len);
                            const raw_bits: u64 = if (fvals.len > 0) blk_fv: {
                                const fv = Value.fromInterned(fvals[idx]);
                                break :blk_fv if (int_info.signedness == .signed)
                                    @bitCast(fv.toSignedInt(zcu))
                                else
                                    fv.toUnsignedInt(zcu);
                            } else @intCast(idx);
                            const cf = try self.func.addIconst(self.gpa, self.cur_bb, sty, raw_bits & sty_mask);
                            const is_eq = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{
                                .icmp = .{ .cond = .eq, .a = val, .b = cf },
                            });
                            acc_ptr = try self.func.appendInst(self.gpa, self.cur_bb, .select, .ptr, .{
                                .select = .{ .cond = is_eq, .t = cand_ptr, .f = acc_ptr },
                            });
                            acc_len = try self.func.appendInst(self.gpa, self.cur_bb, .select, ptr_int_ty, .{
                                .select = .{ .cond = is_eq, .t = cand_len, .f = acc_len },
                            });
                            if (need_tag_safety) {
                                matched = try self.func.appendInst(self.gpa, self.cur_bb, .bit_or, .i1, .{
                                    .bin = .{ .a = matched, .b = is_eq },
                                });
                            }
                        }
                        if (need_tag_safety) {
                            const ok_bb = try self.func.addBlock(self.gpa);
                            const trap_bb = try self.func.addBlock(self.gpa);
                            _ = try self.func.addBrIf(self.gpa, self.cur_bb, matched, ok_bb, &.{}, trap_bb, &.{});
                            _ = try self.func.appendInst(self.gpa, trap_bb, .trap, .void, .{ .none = {} });
                            self.cur_bb = ok_bb;
                        }
                    }
                    self.vals[bi] = .{ .slice = .{ .ptr = acc_ptr, .len = acc_len } };
                },
                .unwrap_errunion_err => {
                    const ty_op = datas[bi].ty_op;
                    const eu_ty = self.air.typeOf(ty_op.operand, ip);
                    const eu_val = try self.lowerRef(ty_op.operand);
                    self.vals[bi] = .{ .scalar = try self.emitErrCodeOfEu(eu_val, eu_ty) };
                },
                .unwrap_errunion_err_ptr => {
                    const ty_op = datas[bi].ty_op;
                    const eu_ptr_ty = self.air.typeOf(ty_op.operand, ip);
                    const ptr_id = try self.lowerScalarRef(ty_op.operand);
                    self.vals[bi] = .{ .scalar = try self.emitErrCodeOfEuPtr(ptr_id, eu_ptr_ty) };
                },
                .unwrap_errunion_payload => {
                    const ty_op = datas[bi].ty_op;
                    const eu_ty = self.air.typeOf(ty_op.operand, ip);
                    const payload_ty = ty_op.ty;
                    if (!payload_ty.hasRuntimeBits(zcu)) {
                        self.vals[bi] = .void;
                        continue;
                    }
                    const eu_val = try self.lowerRef(ty_op.operand);
                    if (eu_val != .mem) return self.fail("unwrap_eu_pay_mem");
                    const pay_off = codegen.errUnionPayloadOffset(payload_ty, zcu);
                    if (pay_off > std.math.maxInt(i32)) return self.fail("unwrap_eu_pay_off");
                    const al = eu_ty.abiAlignment(zcu).toByteUnits() orelse 1;
                    self.vals[bi] = try self.emitLoadVal(eu_val.mem.ptr, @intCast(pay_off), payload_ty, subFlags(memFlagsForAlign(al, false), pay_off));
                },
                .unwrap_errunion_payload_ptr => {
                    const ty_op = datas[bi].ty_op;
                    const eu_ptr_ty = self.air.typeOf(ty_op.operand, ip);
                    if (!self.isSupportedScalarPtr(eu_ptr_ty) or !self.isSupportedScalarPtr(ty_op.ty)) return self.fail("unwrap_eu_pay_ptr_ty");
                    const payload_ty = eu_ptr_ty.childType(zcu).errorUnionPayload(zcu);
                    const ptr_id = try self.lowerScalarRef(ty_op.operand);
                    const pay_off = codegen.errUnionPayloadOffset(payload_ty, zcu);
                    self.vals[bi] = .{ .scalar = try self.emitPtrAddConst(ptr_id, pay_off) };
                },
                .errunion_payload_ptr_set => {
                    const ty_op = datas[bi].ty_op;
                    const eu_ptr_ty = self.air.typeOf(ty_op.operand, ip);
                    if (!self.isSupportedScalarPtr(eu_ptr_ty) or !self.isSupportedScalarPtr(ty_op.ty)) return self.fail("eu_pay_ptr_set_ty");
                    const payload_ty = eu_ptr_ty.childType(zcu).errorUnionPayload(zcu);
                    const err_sty = self.errIntTy() orelse return self.fail("eu_set_err_sty");
                    const ptr_id = try self.lowerScalarRef(ty_op.operand);
                    const flags = try self.memFlagsForPtr(eu_ptr_ty);
                    const err_off = codegen.errUnionErrorOffset(payload_ty, zcu);
                    const pay_off = codegen.errUnionPayloadOffset(payload_ty, zcu);
                    if (err_off > std.math.maxInt(i32)) return self.fail("eu_set_err_off");
                    const zero = try self.func.addIconst(self.gpa, self.cur_bb, err_sty, 0);
                    _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
                        .store = .{ .ptr = ptr_id, .val = zero, .off = @intCast(err_off), .flags = subFlags(flags, err_off) },
                    });
                    self.vals[bi] = .{ .scalar = try self.emitPtrAddConst(ptr_id, pay_off) };
                },
                .wrap_errunion_err => {
                    const ty_op = datas[bi].ty_op;
                    const eu_ty = ty_op.ty;
                    const payload_ty = eu_ty.errorUnionPayload(zcu);
                    const err_id = try self.lowerScalarRef(ty_op.operand);
                    if (!payload_ty.hasRuntimeBits(zcu)) {
                        self.vals[bi] = .{ .scalar = err_id };
                        continue;
                    }
                    const slot_ptr = try self.allocSlotForType(eu_ty);
                    const al = eu_ty.abiAlignment(zcu).toByteUnits() orelse 1;
                    const flags = memFlagsForAlign(al, false);
                    const err_off = codegen.errUnionErrorOffset(payload_ty, zcu);
                    if (err_off > std.math.maxInt(i32)) return self.fail("wrap_eu_err_off");
                    _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
                        .store = .{ .ptr = slot_ptr, .val = err_id, .off = @intCast(err_off), .flags = subFlags(flags, err_off) },
                    });
                    self.vals[bi] = .{ .mem = .{ .ptr = slot_ptr, .ty = eu_ty } };
                },
                .wrap_errunion_payload => {
                    const ty_op = datas[bi].ty_op;
                    const eu_ty = ty_op.ty;
                    const payload_ty = eu_ty.errorUnionPayload(zcu);
                    const err_sty = self.errIntTy() orelse return self.fail("wrap_eu_pay_err_sty");
                    const zero = try self.func.addIconst(self.gpa, self.cur_bb, err_sty, 0);
                    if (!payload_ty.hasRuntimeBits(zcu)) {
                        self.vals[bi] = .{ .scalar = zero };
                        continue;
                    }
                    const slot_ptr = try self.allocSlotForType(eu_ty);
                    const al = eu_ty.abiAlignment(zcu).toByteUnits() orelse 1;
                    const flags = memFlagsForAlign(al, false);
                    const err_off = codegen.errUnionErrorOffset(payload_ty, zcu);
                    const pay_off = codegen.errUnionPayloadOffset(payload_ty, zcu);
                    if (err_off > std.math.maxInt(i32) or pay_off > std.math.maxInt(i32)) return self.fail("wrap_eu_pay_off");
                    _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
                        .store = .{ .ptr = slot_ptr, .val = zero, .off = @intCast(err_off), .flags = subFlags(flags, err_off) },
                    });
                    const pay_val = try self.lowerRef(ty_op.operand);
                    try self.emitStoreVal(slot_ptr, @intCast(pay_off), payload_ty, pay_val, subFlags(flags, pay_off), false);
                    self.vals[bi] = .{ .mem = .{ .ptr = slot_ptr, .ty = eu_ty } };
                },
                .error_cast => {
                    const ty_op = datas[bi].ty_op;
                    const v = try self.lowerRef(ty_op.operand);
                    // All Zig error sets share the global u16 error table; re-tag `.mem` with `ty_op.ty`.
                    self.vals[bi] = switch (v) {
                        .mem => |m| .{ .mem = .{ .ptr = m.ptr, .ty = ty_op.ty } },
                        else => v,
                    };
                },
                .@"try", .try_cold => {
                    const unwrapped = self.air.unwrapTry(inst);
                    const eu_ty = self.air.typeOf(unwrapped.error_union, ip);
                    const payload_ty = eu_ty.errorUnionPayload(zcu);
                    const eu_val = try self.lowerRef(unwrapped.error_union);
                    const err_code = try self.emitErrCodeOfEu(eu_val, eu_ty);
                    const err_sty = self.func.instConst(err_code).ty;
                    const zero = try self.func.addIconst(self.gpa, self.cur_bb, err_sty, 0);
                    const is_err = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{
                        .icmp = .{ .cond = .ne, .a = err_code, .b = zero },
                    });
                    const err_bb = try self.func.addBlock(self.gpa);
                    const ok_bb = try self.func.addBlock(self.gpa);
                    if (tag == .try_cold) self.func.blockPtr(err_bb).is_cold = true;
                    _ = try self.func.addBrIf(self.gpa, self.cur_bb, is_err, err_bb, &.{}, ok_bb, &.{});

                    self.cur_bb = err_bb;
                    self.terminated = false;
                    try self.lowerBody(unwrapped.else_body);
                    if (!self.terminated) return self.fail("try_else_unterm");

                    self.cur_bb = ok_bb;
                    self.terminated = false;
                    if (!payload_ty.hasRuntimeBits(zcu)) {
                        self.vals[bi] = .void;
                    } else {
                        if (eu_val != .mem) return self.fail("try_pay_mem");
                        const pay_off = codegen.errUnionPayloadOffset(payload_ty, zcu);
                        if (pay_off > std.math.maxInt(i32)) return self.fail("try_pay_off");
                        const al = eu_ty.abiAlignment(zcu).toByteUnits() orelse 1;
                        self.vals[bi] = try self.emitLoadVal(eu_val.mem.ptr, @intCast(pay_off), payload_ty, subFlags(memFlagsForAlign(al, false), pay_off));
                    }
                },
                .try_ptr, .try_ptr_cold => {
                    const unwrapped = self.air.unwrapTryPtr(inst);
                    const eu_ptr_ty = self.air.typeOf(unwrapped.error_union_ptr, ip);
                    const eu_ty = eu_ptr_ty.childType(zcu);
                    const payload_ty = eu_ty.errorUnionPayload(zcu);
                    const ptr_id = try self.lowerScalarRef(unwrapped.error_union_ptr);
                    const err_code = try self.emitErrCodeOfEuPtr(ptr_id, eu_ptr_ty);
                    const err_sty = self.func.instConst(err_code).ty;
                    const zero = try self.func.addIconst(self.gpa, self.cur_bb, err_sty, 0);
                    const is_err = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{
                        .icmp = .{ .cond = .ne, .a = err_code, .b = zero },
                    });
                    const err_bb = try self.func.addBlock(self.gpa);
                    const ok_bb = try self.func.addBlock(self.gpa);
                    if (tag == .try_ptr_cold) self.func.blockPtr(err_bb).is_cold = true;
                    _ = try self.func.addBrIf(self.gpa, self.cur_bb, is_err, err_bb, &.{}, ok_bb, &.{});

                    self.cur_bb = err_bb;
                    self.terminated = false;
                    try self.lowerBody(unwrapped.else_body);
                    if (!self.terminated) return self.fail("try_ptr_else_unterm");

                    self.cur_bb = ok_bb;
                    self.terminated = false;
                    const pay_off = codegen.errUnionPayloadOffset(payload_ty, zcu);
                    self.vals[bi] = .{ .scalar = try self.emitPtrAddConst(ptr_id, pay_off) };
                },
                .int_cast, .int_cast_safe, .trunc => {
                    const ty_op = datas[bi].ty_op;
                    const src_ty = self.air.typeOf(ty_op.operand, ip);
                    const dst_ty = ty_op.ty;
                    self.vals[bi] = try self.lowerIntCastOrTrunc(src_ty, dst_ty, ty_op.operand);
                },
                .bit_cast => {
                    const ty_op = datas[bi].ty_op;
                    const src_ty = self.air.typeOf(ty_op.operand, ip);
                    const dst_ty = ty_op.ty;
                    self.vals[bi] = try self.lowerBitCast(src_ty, dst_ty, ty_op.operand);
                },
                .reduce, .reduce_optimized => {
                    const red = datas[bi].reduce;
                    const vec_ty = self.air.typeOf(red.operand, ip);
                    if (self.isBoolOrU1Vec(vec_ty)) |blen| {
                        const op_val = try self.lowerRef(red.operand);
                        if (op_val == .vec_bits) {
                            const bits = op_val.vec_bits.bits;
                            const id: InstId = switch (red.operation) {
                                .Or => blk: {
                                    const z = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 0);
                                    break :blk try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{
                                        .icmp = .{ .cond = .ne, .a = bits, .b = z },
                                    });
                                },
                                .And => blk: {
                                    const fm = try self.func.addIconst(self.gpa, self.cur_bb, .i64, vecBitsMask(blen));
                                    break :blk try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{
                                        .icmp = .{ .cond = .eq, .a = bits, .b = fm },
                                    });
                                },
                                .Xor => blk: {
                                    const pc = try self.func.appendInst(self.gpa, self.cur_bb, .popcnt, .i64, .{ .un = .{ .a = bits } });
                                    const one = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 1);
                                    const parity = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, .i64, .{ .bin = .{ .a = pc, .b = one } });
                                    const z = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 0);
                                    break :blk try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{
                                        .icmp = .{ .cond = .ne, .a = parity, .b = z },
                                    });
                                },
                                else => return self.fail("reduce_bool_op"),
                            };
                            self.vals[bi] = .{ .scalar = id };
                            continue;
                        }
                        // Reduce a lane-mask vector (`cmp_vector`) to `i1` via `vmovemask` + `icmp`.
                        // Because every lane is all-1s or all-0s, every byte's MSB equals its lane's
                        // truth value regardless of element width (`i8`/`i16`/`i32`/`i64`).
                        if (op_val != .vec_mask) return self.fail("reduce_bool_vec");
                        const vm = op_val.vec_mask;
                        const full_mask: u64 = if (vm.sty == .v256) 0xFFFF_FFFF else 0xFFFF;
                        const bits = try self.func.appendInst(self.gpa, self.cur_bb, .vmovemask, .i32, .{
                            .un = .{ .a = vm.mask },
                        });
                        const rhs_val: u64, const cond: ir.ICmpCond = switch (red.operation) {
                            .Or => if (!vm.inverted) .{ 0, .ne } else .{ full_mask, .ne },
                            .And => if (!vm.inverted) .{ full_mask, .eq } else .{ 0, .eq },
                            else => return self.fail("reduce_bool_op"),
                        };
                        const rhs = try self.func.addIconst(self.gpa, self.cur_bb, .i32, rhs_val);
                        const id = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{
                            .icmp = .{ .cond = cond, .a = bits, .b = rhs },
                        });
                        self.vals[bi] = .{ .scalar = id };
                        continue;
                    }
                    if (self.wideIntVecInfo(vec_ty)) |wv| {
                        const signed = self.isSignedIntType(wv.elem_ty);
                        const op_val = try self.lowerRef(red.operand);
                        const ptr = try self.ensureMemPtr(op_val, vec_ty);
                        const al = vec_ty.abiAlignment(zcu).toByteUnits() orelse 1;
                        const base_flags = memFlagsForAlign(al, false);
                        var acc = try self.func.appendInst(self.gpa, self.cur_bb, .load, wv.elem_sty, .{
                            .load = .{ .ptr = ptr, .off = 0, .flags = base_flags },
                        });
                        for (1..wv.len) |idx| {
                            const off: u64 = @as(u64, idx) * wv.elem_bytes;
                            const lane = try self.func.appendInst(self.gpa, self.cur_bb, .load, wv.elem_sty, .{
                                .load = .{ .ptr = ptr, .off = @intCast(off), .flags = subFlags(base_flags, off) },
                            });
                            acc = try self.emitScalarReduceStep(red.operation, wv.elem_sty, signed, acc, lane);
                        }
                        self.vals[bi] = .{ .scalar = acc };
                        continue;
                    }
                    if (self.packedIntVecInfo(vec_ty)) |pv| {
                        const op_val = try self.lowerRef(red.operand);
                        const ptr = try self.ensureMemPtr(op_val, vec_ty);
                        const al = vec_ty.abiAlignment(zcu).toByteUnits() orelse 1;
                        const raw = try self.func.appendInst(self.gpa, self.cur_bb, .load, pv.store_sty, .{
                            .load = .{ .ptr = ptr, .off = 0, .flags = memFlagsForAlign(al, false) },
                        });
                        const raw64 = if (pv.store_sty == .i64) raw else try self.func.appendInst(self.gpa, self.cur_bb, .zext, .i64, .{ .un = .{ .a = raw } });
                        const lane_mask: u64 = (@as(u64, 1) << @intCast(pv.elem_bits)) - 1;
                        const mask_c = try self.func.addIconst(self.gpa, self.cur_bb, .i64, lane_mask);
                        var acc = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, .i64, .{ .bin = .{ .a = raw64, .b = mask_c } });
                        for (1..pv.len) |idx| {
                            const sh = try self.func.addIconst(self.gpa, self.cur_bb, .i64, @as(u64, idx) * pv.elem_bits);
                            const shifted = try self.func.appendInst(self.gpa, self.cur_bb, .shr_u, .i64, .{ .bin = .{ .a = raw64, .b = sh } });
                            const lane = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, .i64, .{ .bin = .{ .a = shifted, .b = mask_c } });
                            acc = try self.emitScalarReduceStep(red.operation, .i64, false, acc, lane);
                            acc = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, .i64, .{ .bin = .{ .a = acc, .b = mask_c } });
                        }
                        const res = if (pv.elem_sty == .i64) acc else try self.func.appendInst(self.gpa, self.cur_bb, .trunc, pv.elem_sty, .{ .un = .{ .a = acc } });
                        self.vals[bi] = .{ .scalar = res };
                        continue;
                    }
                    if (self.mapFloatVectorType(vec_ty)) |fvt| {
                        const rop: ir.VecRedOp = switch (red.operation) {
                            .Min => .fmin,
                            .Max => .fmax,
                            // Pairwise `FADDP` on 2x`f64` equals sequential `v[0] + v[1]`; on 4x`f32`
                            // pairwise tree sum is only valid under `.reduce_optimized` so strict
                            // `.reduce` never reassociates IEEE-754 addition.
                            .Add => if (fvt.elem == .f64 or tag == .reduce_optimized) .add else return self.fail("reduce_float_add_strict"),
                            else => return self.fail("reduce_float_op"),
                        };
                        const a = try self.lowerScalarRef(red.operand);
                        const id = try self.func.appendInst(self.gpa, self.cur_bb, .vreduce, fvt.elem.scalarType(), .{
                            .vred = .{ .op = rop, .elem = fvt.elem, .a = a },
                        });
                        self.vals[bi] = .{ .scalar = id };
                        continue;
                    }
                    const vt = self.mapVectorType(vec_ty) orelse return self.fail("reduce_ty");
                    if (red.operation == .Min or red.operation == .Max) {
                        const len: usize = @intCast(vec_ty.vectorLen(zcu));
                        const elem_sty = vt.elem.scalarType();
                        const elem_bytes = vt.elem.byteSize();
                        const signed = self.isSignedIntType(vec_ty.childType(zcu));
                        const op_val = try self.lowerRef(red.operand);
                        const ptr = try self.ensureMemPtr(op_val, vec_ty);
                        const al = vec_ty.abiAlignment(zcu).toByteUnits() orelse 1;
                        const base_flags = memFlagsForAlign(al, false);
                        var acc = try self.func.appendInst(self.gpa, self.cur_bb, .load, elem_sty, .{
                            .load = .{ .ptr = ptr, .off = 0, .flags = base_flags },
                        });
                        for (1..len) |idx| {
                            const off: u64 = @as(u64, idx) * elem_bytes;
                            const lane = try self.func.appendInst(self.gpa, self.cur_bb, .load, elem_sty, .{
                                .load = .{ .ptr = ptr, .off = @intCast(off), .flags = subFlags(base_flags, off) },
                            });
                            acc = try self.emitScalarReduceStep(red.operation, elem_sty, signed, acc, lane);
                        }
                        self.vals[bi] = .{ .scalar = acc };
                        continue;
                    }
                    const rop: ir.VecRedOp = switch (red.operation) {
                        .Add => .add,
                        .And => .bit_and,
                        .Or => .bit_or,
                        .Xor => .bit_xor,
                        else => return self.fail("reduce_op"),
                    };
                    const a = try self.lowerScalarRef(red.operand);
                    const id = try self.func.appendInst(self.gpa, self.cur_bb, .vreduce, vt.elem.scalarType(), .{
                        .vred = .{ .op = rop, .elem = vt.elem, .a = a },
                    });
                    self.vals[bi] = .{ .scalar = id };
                },
                .splat => {
                    const ty_op = datas[bi].ty_op;
                    if (self.wideIntVecInfo(ty_op.ty)) |wv| {
                        const a = try self.lowerScalarRef(ty_op.operand);
                        const dst_ptr = try self.allocSlotForType(ty_op.ty);
                        const al = ty_op.ty.abiAlignment(zcu).toByteUnits() orelse 1;
                        const base_flags = memFlagsForAlign(al, false);
                        const total_bytes = wv.len * wv.elem_bytes;
                        const vec_elem: ?ir.VecElem = switch (wv.elem_sty) {
                            .i8 => .i8,
                            .i16 => .i16,
                            .i32 => .i32,
                            .i64 => .i64,
                            else => null,
                        };
                        if (!self.is_spirv_kernel and vec_elem != null and total_bytes >= 16 and total_bytes % 16 == 0) {
                            const v = try self.func.appendInst(self.gpa, self.cur_bb, .vsplat, .v128, .{
                                .vsplat = .{ .elem = vec_elem.?, .a = a },
                            });
                            var off: u64 = 0;
                            while (off < total_bytes) : (off += 16) {
                                _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
                                    .store = .{ .ptr = dst_ptr, .val = v, .off = @intCast(off), .flags = subFlags(base_flags, off) },
                                });
                            }
                        } else {
                            for (0..wv.len) |idx| {
                                const off: u64 = @as(u64, idx) * wv.elem_bytes;
                                _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
                                    .store = .{ .ptr = dst_ptr, .val = a, .off = @intCast(off), .flags = subFlags(base_flags, off) },
                                });
                            }
                        }
                        self.vals[bi] = .{ .mem = .{ .ptr = dst_ptr, .ty = ty_op.ty } };
                        continue;
                    }
                    if (ty_op.ty.zigTypeTag(zcu) == .array) {
                        const arr_ty = ty_op.ty;
                        if (!arr_ty.hasRuntimeBits(zcu)) {
                            self.vals[bi] = .void;
                            continue;
                        }
                        if (!self.isSupportedMemType(arr_ty)) return self.fail("splat_ty");
                        const dst_ptr = try self.allocSlotForType(arr_ty);
                        const al = arr_ty.abiAlignment(zcu).toByteUnits() orelse 1;
                        try self.lowerArraySplatInto(dst_ptr, arr_ty, ty_op.operand, memFlagsForAlign(al, false), self.is_safe_mode);
                        self.vals[bi] = .{ .mem = .{ .ptr = dst_ptr, .ty = arr_ty } };
                        continue;
                    }
                    const vt = self.mapVectorType(ty_op.ty) orelse return self.fail("splat_ty");
                    const a = try self.lowerScalarRef(ty_op.operand);
                    const id = try self.func.appendInst(self.gpa, self.cur_bb, .vsplat, vt.sty, .{
                        .vsplat = .{ .elem = vt.elem, .a = a },
                    });
                    self.vals[bi] = .{ .scalar = id };
                },
                .array_to_vector => {
                    const ty_op = datas[bi].ty_op;
                    const src_ty = self.air.typeOf(ty_op.operand, ip);
                    const dst_ty = ty_op.ty;
                    if (self.mapVectorType(dst_ty) == null and self.wideIntVecInfo(dst_ty) == null) return self.fail("array_to_vec_ty");
                    const src_size = src_ty.abiSize(zcu);
                    const dst_size = dst_ty.abiSize(zcu);
                    if (src_size != dst_size) {
                        const wv = self.wideIntVecInfo(dst_ty) orelse return self.fail("array_to_vec_size");
                        if (src_size != wv.len * wv.elem_bytes or src_size > dst_size) return self.fail("array_to_vec_size");
                        const src_val = try self.lowerRef(ty_op.operand);
                        const ptr = try self.ensureMemPtr(src_val, src_ty);
                        const slot_ptr = try self.allocSlotForType(dst_ty);
                        const dst_al = dst_ty.abiAlignment(zcu).toByteUnits() orelse 1;
                        const src_al = src_ty.abiAlignment(zcu).toByteUnits() orelse 1;
                        try self.emitCopyBytes(slot_ptr, ptr, src_size, memFlagsForAlign(dst_al, false), memFlagsForAlign(src_al, false));
                        self.vals[bi] = .{ .mem = .{ .ptr = slot_ptr, .ty = dst_ty } };
                        continue;
                    }
                    const src_val = try self.lowerRef(ty_op.operand);
                    const ptr = try self.ensureMemPtr(src_val, src_ty);
                    const al = @min(src_ty.abiAlignment(zcu).toByteUnits() orelse 1, dst_ty.abiAlignment(zcu).toByteUnits() orelse 1);
                    self.vals[bi] = try self.emitLoadVal(ptr, 0, dst_ty, memFlagsForAlign(al, false));
                },
                .cmp_vector, .cmp_vector_optimized => {
                    const ty_pl = datas[bi].ty_pl;
                    const vc = self.air.extraData(Air.VectorCmp, ty_pl.payload).data;
                    const lhs_ty = self.air.typeOf(vc.lhs, ip);
                    const is_signed = self.isSignedIntType(lhs_ty.childType(zcu));
                    if (self.wideIntVecInfo(lhs_ty)) |wv| {
                        const icond: ir.ICmpCond = switch (vc.compareOperator()) {
                            .eq => .eq,
                            .neq => .ne,
                            .gt => if (is_signed) .sgt else .ugt,
                            .lt => if (is_signed) .slt else .ult,
                            .lte => if (is_signed) .sle else .ule,
                            .gte => if (is_signed) .sge else .uge,
                        };
                        const a_val = try self.lowerRef(vc.lhs);
                        const b_val = try self.lowerRef(vc.rhs);
                        const a_ptr = try self.ensureMemPtr(a_val, lhs_ty);
                        const b_ptr = try self.ensureMemPtr(b_val, lhs_ty);
                        const al = lhs_ty.abiAlignment(zcu).toByteUnits() orelse 1;
                        const base_flags = memFlagsForAlign(al, false);
                        var acc = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 0);
                        for (0..wv.len) |idx| {
                            const off: u64 = @as(u64, idx) * wv.elem_bytes;
                            const fl = subFlags(base_flags, off);
                            const ea = try self.func.appendInst(self.gpa, self.cur_bb, .load, wv.elem_sty, .{
                                .load = .{ .ptr = a_ptr, .off = @intCast(off), .flags = fl },
                            });
                            const eb = try self.func.appendInst(self.gpa, self.cur_bb, .load, wv.elem_sty, .{
                                .load = .{ .ptr = b_ptr, .off = @intCast(off), .flags = fl },
                            });
                            const cmp = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{
                                .icmp = .{ .cond = icond, .a = ea, .b = eb },
                            });
                            const bit = try self.func.appendInst(self.gpa, self.cur_bb, .zext, .i64, .{ .un = .{ .a = cmp } });
                            const placed = if (idx == 0) bit else blk: {
                                const sh = try self.func.addIconst(self.gpa, self.cur_bb, .i64, idx);
                                break :blk try self.func.appendInst(self.gpa, self.cur_bb, .shl, .i64, .{ .bin = .{ .a = bit, .b = sh } });
                            };
                            acc = try self.func.appendInst(self.gpa, self.cur_bb, .bit_or, .i64, .{ .bin = .{ .a = acc, .b = placed } });
                        }
                        self.vals[bi] = .{ .vec_bits = .{ .bits = acc, .len = @intCast(wv.len) } };
                        continue;
                    }
                    const vt = self.mapVectorType(lhs_ty) orelse return self.fail("cmp_vec_ty");
                    const cmp_op = vc.compareOperator();
                    const needs_sign_bias = !is_signed and (cmp_op == .gt or cmp_op == .lt or cmp_op == .lte or cmp_op == .gte);
                    const icond: ir.ICmpCond, const inverted: bool = switch (cmp_op) {
                        .eq => .{ .eq, false },
                        .neq => .{ .eq, true },
                        .gt => .{ .sgt, false },
                        .lt => .{ .slt, false },
                        .lte => .{ .sgt, true },
                        .gte => .{ .slt, true },
                    };
                    var a = try self.lowerScalarRef(vc.lhs);
                    var b = try self.lowerScalarRef(vc.rhs);
                    if (needs_sign_bias) {
                        // Unsigned ordering reduces to signed ordering after biasing both operands
                        // by XORing each lane's sign bit (`a >_u b` <=> `(a ^ S) >_s (b ^ S)`).
                        const sign_bit_val: u64 = switch (vt.elem) {
                            .i8 => 0x80,
                            .i16 => 0x8000,
                            .i32 => 0x8000_0000,
                            .i64 => 0x8000_0000_0000_0000,
                            .f32, .f64 => return self.fail("cmp_vec_float"),
                        };
                        const sb_scalar = try self.func.addIconst(self.gpa, self.cur_bb, vt.elem.scalarType(), sign_bit_val);
                        const sb_vec = try self.func.appendInst(self.gpa, self.cur_bb, .vsplat, vt.sty, .{
                            .vsplat = .{ .elem = vt.elem, .a = sb_scalar },
                        });
                        a = try self.func.appendInst(self.gpa, self.cur_bb, .vbin, vt.sty, .{
                            .vbin = .{ .op = .bit_xor, .elem = vt.elem, .a = a, .b = sb_vec },
                        });
                        b = try self.func.appendInst(self.gpa, self.cur_bb, .vbin, vt.sty, .{
                            .vbin = .{ .op = .bit_xor, .elem = vt.elem, .a = b, .b = sb_vec },
                        });
                    }
                    const mask = try self.func.appendInst(self.gpa, self.cur_bb, .vcmp, vt.sty, .{
                        .vcmp = .{
                            .elem = vt.elem,
                            .is_float = false,
                            .cond = @backingInt(icond),
                            .a = a,
                            .b = b,
                        },
                    });
                    self.vals[bi] = .{ .vec_mask = .{
                        .mask = mask,
                        .sty = vt.sty,
                        .elem = vt.elem,
                        .len = @intCast(lhs_ty.vectorLen(zcu)),
                        .inverted = inverted,
                    } };
                },
                .ptr_cast => {
                    const ty_op = datas[bi].ty_op;
                    const src_ty = self.air.typeOf(ty_op.operand, ip);
                    const dst_ty = ty_op.ty;
                    if (self.is_spirv_kernel and self.isPushConstPtr(src_ty) and self.isPushConstPtr(dst_ty)) {
                        self.vals[bi] = switch (try self.lowerRef(ty_op.operand)) {
                            .push_const_ptr => |off| .{ .push_const_ptr = off },
                            else => return self.fail("push_const_cast_origin"),
                        };
                    } else if (self.is_spirv_kernel and self.isSharedPtr(src_ty) and self.isSharedPtr(dst_ty)) {
                        const src_bytes = self.sharedScalarByteSize(src_ty) orelse return self.fail("shared_cast_ty");
                        const dst_bytes = self.sharedScalarByteSize(dst_ty) orelse return self.fail("shared_cast_ty");
                        if (src_bytes != dst_bytes) return self.fail("shared_cast_ty");
                        self.vals[bi] = switch (try self.lowerRef(ty_op.operand)) {
                            .shared_ptr => |sp| .{ .shared_ptr = sp },
                            else => return self.fail("shared_cast_origin"),
                        };
                    } else if (self.isSliceRep(src_ty) and self.isSliceRep(dst_ty)) {
                        self.vals[bi] = try self.lowerRef(ty_op.operand);
                    } else if (self.isVectorElemPtr(src_ty) or self.isVectorElemPtr(dst_ty)) {
                        const src_is_vep = self.isVectorElemPtr(src_ty);
                        const dst_is_vep = self.isVectorElemPtr(dst_ty);
                        if (src_is_vep and dst_is_vep) {
                            const src_info = src_ty.ptrInfo(zcu);
                            const dst_info = dst_ty.ptrInfo(zcu);
                            if (src_info.flags.vector_index != dst_info.flags.vector_index or
                                src_ty.childType(zcu).abiSize(zcu) != dst_ty.childType(zcu).abiSize(zcu))
                            {
                                return self.fail("ptr_cast_ty");
                            }
                            const a = try self.lowerScalarRef(ty_op.operand);
                            self.vals[bi] = .{ .scalar = a };
                        } else if (src_is_vep and self.isScalarPtrLike(dst_ty)) {
                            // Materialize the lane byte offset when dropping `vector_index` metadata
                            // so subsequent loads/stores through the plain pointer access the right lane.
                            // Bit-packed odd-width vector lanes cannot be addressed by a plain byte pointer.
                            const src_elem = src_ty.childType(zcu);
                            if (src_elem.abiSize(zcu) * 8 != src_elem.bitSize(zcu)) return self.fail("ptr_cast_ty");
                            const src_info = src_ty.ptrInfo(zcu);
                            const off = @as(u64, @backingInt(src_info.flags.vector_index)) * src_elem.abiSize(zcu);
                            const a = try self.lowerScalarRef(ty_op.operand);
                            const res = try self.emitPtrAddConst(a, off);
                            self.vals[bi] = .{ .scalar = res };
                        } else if (dst_is_vep and self.isSupportedScalarPtr(src_ty) and
                            src_ty.childType(zcu).zigTypeTag(zcu) == .vector)
                        {
                            // Exact `Sema.elemPtrVector` cast (`*@Vector(N, T)` -> lane-indexed `*T`):
                            // keep the vector base pointer intact; lane offset stays in type metadata.
                            const vec_ty = src_ty.childType(zcu);
                            const dst_info = dst_ty.ptrInfo(zcu);
                            if (dst_info.packed_offset.host_size != vec_ty.vectorLen(zcu) or
                                dst_ty.childType(zcu).abiSize(zcu) != vec_ty.childType(zcu).abiSize(zcu))
                            {
                                return self.fail("ptr_cast_ty");
                            }
                            const a = try self.lowerScalarRef(ty_op.operand);
                            self.vals[bi] = .{ .scalar = a };
                        } else {
                            return self.fail("ptr_cast_ty");
                        }
                    } else if ((self.isScalarPtrLike(src_ty) or self.isSupportedPackedPtr(src_ty)) and
                        (self.isScalarPtrLike(dst_ty) or self.isSupportedPackedPtr(dst_ty)))
                    {
                        const a = try self.lowerScalarRef(ty_op.operand);
                        self.vals[bi] = .{ .scalar = a };
                    } else {
                        return self.fail("ptr_cast_ty");
                    }
                },
                .int_from_ptr => {
                    const ty_op = datas[bi].ty_op;
                    const src_ty = self.air.typeOf(ty_op.operand, ip);
                    if (!self.isScalarPtrLike(src_ty)) return self.fail("int_from_ptr_ty");
                    const dst_sty = self.mapScalarType(ty_op.ty) orelse return self.fail("int_from_ptr_dst");
                    if (dst_sty != self.ptrIntTy()) return self.fail("int_from_ptr_dst");
                    const a = try self.lowerScalarRef(ty_op.operand);
                    const id = try self.func.appendInst(self.gpa, self.cur_bb, .ptr_to_int, dst_sty, .{ .un = .{ .a = a } });
                    self.vals[bi] = .{ .scalar = id };
                },
                .ptr_from_int => {
                    const ty_op = datas[bi].ty_op;
                    if (!self.isScalarPtrLike(ty_op.ty)) return self.fail("ptr_from_int_ty");
                    const a = try self.lowerScalarRef(ty_op.operand);
                    const id = try self.func.appendInst(self.gpa, self.cur_bb, .int_to_ptr, .ptr, .{ .un = .{ .a = a } });
                    self.vals[bi] = .{ .scalar = id };
                },
                .float_from_int => {
                    const ty_op = datas[bi].ty_op;
                    const src_ty = self.air.typeOf(ty_op.operand, ip);
                    if (self.zcu.getTarget().cpu.arch == .x86_64 and !self.is_spirv_kernel) {
                        if (self.mapVectorType(src_ty)) |svt| {
                            if (self.mapVectorType(ty_op.ty)) |dvt| {
                                if ((svt.sty == .v128 or (svt.sty == .v256 and self.has_avx2)) and
                                    svt.sty == dvt.sty and svt.elem == .i32 and dvt.elem == .f32 and
                                    self.isSignedIntType(src_ty.childType(zcu)))
                                {
                                    const a = try self.lowerScalarRef(ty_op.operand);
                                    const id = try self.func.appendInst(self.gpa, self.cur_bb, .vun, dvt.sty, .{
                                        .vun = .{ .op = .i32_to_f32, .elem = .i32, .a = a },
                                    });
                                    self.vals[bi] = .{ .scalar = id };
                                    continue;
                                }
                            }
                        }
                    }
                    if (self.isAarch64() or self.isX86F16(ty_op.ty)) {
                        if (try self.emitA64FloatFromInt(src_ty, ty_op.ty, ty_op.operand)) |val| {
                            self.vals[bi] = val;
                            continue;
                        }
                    }
                    const dst_sty = self.mapScalarType(ty_op.ty) orelse return self.fail("f2i_dst");
                    if (!dst_sty.isFloat()) return self.fail("f2i_nonfloat");
                    const raw = try self.lowerScalarRef(ty_op.operand);
                    const raw_ty = self.func.instConst(raw).ty;
                    const a = try self.canonOddIfNeeded(raw, src_ty, raw_ty);
                    const op: ir.Opcode = if (self.isSignedIntType(src_ty)) .int_to_float_s else .int_to_float_u;
                    const id = try self.func.appendInst(self.gpa, self.cur_bb, op, dst_sty, .{ .un = .{ .a = a } });
                    self.vals[bi] = .{ .scalar = id };
                },
                .int_from_float, .int_from_float_optimized, .int_from_float_safe, .int_from_float_optimized_safe => {
                    const ty_op = datas[bi].ty_op;
                    const is_safe_conv = tag == .int_from_float_safe or tag == .int_from_float_optimized_safe;
                    if (!is_safe_conv and self.zcu.getTarget().cpu.arch == .x86_64 and !self.is_spirv_kernel) {
                        const src_ty = self.air.typeOf(ty_op.operand, ip);
                        if (self.mapVectorType(src_ty)) |svt| {
                            if (self.mapVectorType(ty_op.ty)) |dvt| {
                                if ((svt.sty == .v128 or (svt.sty == .v256 and self.has_avx2)) and
                                    svt.sty == dvt.sty and svt.elem == .f32 and dvt.elem == .i32 and
                                    self.isSignedIntType(ty_op.ty.childType(zcu)))
                                {
                                    const a = try self.lowerScalarRef(ty_op.operand);
                                    const id = try self.func.appendInst(self.gpa, self.cur_bb, .vun, dvt.sty, .{
                                        .vun = .{ .op = .f32_to_i32, .elem = .f32, .a = a },
                                    });
                                    self.vals[bi] = .{ .scalar = id };
                                    continue;
                                }
                            }
                        }
                    }
                    if (!is_safe_conv and (self.isAarch64() or self.isX86F16(self.air.typeOf(ty_op.operand, ip)))) {
                        const src_ty = self.air.typeOf(ty_op.operand, ip);
                        if (try self.emitA64IntFromFloat(src_ty, ty_op.ty, ty_op.operand)) |val| {
                            self.vals[bi] = val;
                            continue;
                        }
                    }
                    const dst_sty = self.mapScalarType(ty_op.ty) orelse return self.fail(if (is_safe_conv) "int_from_float_safe" else "i2f_dst");
                    if (!dst_sty.isInt()) return self.fail(if (is_safe_conv) "int_from_float_safe" else "i2f_nonint");
                    const src_ty = self.air.typeOf(ty_op.operand, ip);
                    if (is_safe_conv) {
                        const src_f16 = self.isScalarF16(src_ty);
                        const f_val = if (src_f16)
                            try self.emitF16ToF32(try self.lowerScalarRef(ty_op.operand))
                        else
                            try self.lowerScalarRef(ty_op.operand);
                        const f_sty = self.func.instConst(f_val).ty;
                        if (f_sty != .f32 and f_sty != .f64) return self.fail("int_from_float_safe");
                        const dst_info = ty_op.ty.intInfo(zcu);
                        const w = dst_info.bits;
                        if (w == 0 or w > 64) return self.fail("int_from_float_safe");
                        const signed = dst_info.signedness == .signed;
                        // Exact IEEE-754 range checks for `trunc(x)` in `[minInt(T), maxInt(T)]`
                        // (ordered comparisons also reject NaN and infinities):
                        // - unsigned uW: `x > -1.0 && x < 2^W`
                        // - signed iW: `x < 2^(W-1)` and lower bound `x > -(2^(W-1)+1)` when exact
                        //   in `f_sty` (`W <= mantissa_bits`), else `x >= -2^(W-1)`.
                        const mant_bits: u16 = if (f_sty == .f32) 24 else 53;
                        const lo_f64: f64 = if (!signed)
                            -1.0
                        else if (w <= mant_bits)
                            -(std.math.ldexp(@as(f64, 1.0), @as(i32, @intCast(w - 1))) + 1.0)
                        else
                            -std.math.ldexp(@as(f64, 1.0), @as(i32, @intCast(w - 1)));
                        const hi_exp: i32 = if (!signed) @intCast(w) else @intCast(w - 1);
                        const hi_f64: f64 = std.math.ldexp(@as(f64, 1.0), hi_exp);
                        const lo_bits: u64 = if (f_sty == .f32) @as(u32, @bitCast(@as(f32, @floatCast(lo_f64)))) else @bitCast(lo_f64);
                        const hi_bits: u64 = if (f_sty == .f32) @as(u32, @bitCast(@as(f32, @floatCast(hi_f64)))) else @bitCast(hi_f64);
                        const lo_c = try self.func.addFconst(self.gpa, self.cur_bb, f_sty, lo_bits);
                        const hi_c = try self.func.addFconst(self.gpa, self.cur_bb, f_sty, hi_bits);
                        const lo_cond: ir.FCmpCond = if (signed and w > mant_bits) .oge else .ogt;
                        const lo_ok = try self.func.appendInst(self.gpa, self.cur_bb, .fcmp, .i1, .{
                            .fcmp = .{ .cond = lo_cond, .a = f_val, .b = lo_c },
                        });
                        const hi_ok = try self.func.appendInst(self.gpa, self.cur_bb, .fcmp, .i1, .{
                            .fcmp = .{ .cond = .olt, .a = f_val, .b = hi_c },
                        });
                        const ok = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, .i1, .{
                            .bin = .{ .a = lo_ok, .b = hi_ok },
                        });
                        const ok_bb = try self.func.addBlock(self.gpa);
                        const trap_bb = try self.func.addBlock(self.gpa);
                        _ = try self.func.addBrIf(self.gpa, self.cur_bb, ok, ok_bb, &.{}, trap_bb, &.{});
                        _ = try self.func.appendInst(self.gpa, trap_bb, .trap, .void, .{ .none = {} });
                        self.cur_bb = ok_bb;
                        const op: ir.Opcode = if (signed) .float_to_int_s else .float_to_int_u;
                        const raw_id = try self.func.appendInst(self.gpa, self.cur_bb, op, dst_sty, .{ .un = .{ .a = f_val } });
                        const id = try self.canonOddIfNeeded(raw_id, ty_op.ty, dst_sty);
                        self.vals[bi] = .{ .scalar = id };
                        continue;
                    }
                    const a = try self.lowerScalarRef(ty_op.operand);
                    const op: ir.Opcode = if (self.isSignedIntType(ty_op.ty)) .float_to_int_s else .float_to_int_u;
                    const raw_id = try self.func.appendInst(self.gpa, self.cur_bb, op, dst_sty, .{ .un = .{ .a = a } });
                    const id = try self.canonOddIfNeeded(raw_id, ty_op.ty, dst_sty);
                    self.vals[bi] = .{ .scalar = id };
                },
                .fpext, .fptrunc => {
                    const ty_op = datas[bi].ty_op;
                    const src_ty = self.air.typeOf(ty_op.operand, ip);
                    const src_is_f80 = self.isA64F80(src_ty);
                    const src_is_f128 = self.isA64F128(src_ty);
                    const dst_is_f80 = self.isA64F80(ty_op.ty);
                    const dst_is_f128 = self.isA64F128(ty_op.ty);
                    if (src_is_f80 or src_is_f128 or dst_is_f80 or dst_is_f128) {
                        self.vals[bi] = try self.emitA64SoftFloatCastLibcall(src_ty, ty_op.ty, ty_op.operand);
                        continue;
                    }
                    const src_is_f16 = self.isScalarF16(src_ty);
                    const dst_is_f16 = self.isScalarF16(ty_op.ty);
                    if (src_is_f16 and dst_is_f16) {
                        self.vals[bi] = .{ .scalar = try self.lowerScalarRef(ty_op.operand) };
                        continue;
                    }
                    if (src_is_f16) {
                        const dst_sty = self.mapScalarType(ty_op.ty) orelse return self.fail("fpcast_dst");
                        if (dst_sty != .f32 and dst_sty != .f64) return self.fail("fpcast_nonfloat");
                        const h = try self.lowerScalarRef(ty_op.operand);
                        const f = try self.emitF16ToF32(h);
                        self.vals[bi] = .{ .scalar = if (dst_sty == .f32)
                            f
                        else
                            try self.func.appendInst(self.gpa, self.cur_bb, .float_cast, .f64, .{ .un = .{ .a = f } }) };
                        continue;
                    }
                    if (dst_is_f16) {
                        const src_sty = self.mapScalarType(src_ty) orelse return self.fail("fpcast_src");
                        if (src_sty != .f32 and src_sty != .f64) return self.fail("fpcast_nonfloat");
                        const f = try self.lowerScalarRef(ty_op.operand);
                        self.vals[bi] = .{ .scalar = try self.emitFloatToF16(f, src_sty) };
                        continue;
                    }
                    const dst_sty = self.mapScalarType(ty_op.ty) orelse return self.fail("fpcast_dst");
                    if (!dst_sty.isFloat()) return self.fail("fpcast_nonfloat");
                    const a = try self.lowerScalarRef(ty_op.operand);
                    if (self.func.instConst(a).ty == dst_sty) {
                        self.vals[bi] = .{ .scalar = a };
                    } else {
                        const id = try self.func.appendInst(self.gpa, self.cur_bb, .float_cast, dst_sty, .{ .un = .{ .a = a } });
                        self.vals[bi] = .{ .scalar = id };
                    }
                },
                .struct_field_ptr_index_0,
                .struct_field_ptr_index_1,
                .struct_field_ptr_index_2,
                .struct_field_ptr_index_3,
                .struct_field_ptr,
                => {
                    const base_ref: Air.Inst.Ref, const field_idx: u32 = switch (tag) {
                        .struct_field_ptr_index_0 => .{ datas[bi].ty_op.operand, 0 },
                        .struct_field_ptr_index_1 => .{ datas[bi].ty_op.operand, 1 },
                        .struct_field_ptr_index_2 => .{ datas[bi].ty_op.operand, 2 },
                        .struct_field_ptr_index_3 => .{ datas[bi].ty_op.operand, 3 },
                        .struct_field_ptr => blk: {
                            const sf = self.air.extraData(Air.StructField, datas[bi].ty_pl.payload).data;
                            break :blk .{ sf.struct_operand, sf.field_index };
                        },
                        else => unreachable,
                    };
                    const base_ptr_ty = self.air.typeOf(base_ref, ip);
                    const res_ptr_ty = self.air.typeOfIndex(inst, ip);
                    if (self.is_spirv_kernel and self.isPushConstPtr(base_ptr_ty) and self.isPushConstPtr(res_ptr_ty)) {
                        const agg_ty = base_ptr_ty.childType(zcu);
                        const off: u64 = switch (agg_ty.zigTypeTag(zcu)) {
                            .@"struct" => if (agg_ty.containerLayout(zcu) != .@"packed") blk: {
                                if (agg_ty.structFieldIsComptime(field_idx, zcu)) return self.fail("sfp_comptime_field");
                                break :blk agg_ty.structFieldOffset(field_idx, zcu);
                            } else return self.fail("push_const_packed_field"),
                            .@"union" => if (agg_ty.containerLayout(zcu) != .@"packed")
                                agg_ty.unionGetLayout(zcu).payloadOffset()
                            else
                                return self.fail("push_const_packed_union"),
                            else => return self.fail("sfp_agg_ty"),
                        };
                        const base_off = switch (try self.lowerRef(base_ref)) {
                            .push_const_ptr => |bo| bo,
                            else => return self.fail("push_const_sfp_origin"),
                        };
                        const total = std.math.add(u64, base_off, off) catch return self.fail("push_const_off_ovf");
                        if (total > std.math.maxInt(u32)) return self.fail("push_const_off_u32");
                        self.vals[bi] = .{ .push_const_ptr = @intCast(total) };
                        continue;
                    }
                    const base_ok = self.isSupportedScalarPtr(base_ptr_ty) or self.isSupportedPackedPtr(base_ptr_ty);
                    const res_ok = self.isSupportedScalarPtr(res_ptr_ty) or self.isSupportedPackedPtr(res_ptr_ty);
                    if (!base_ok or !res_ok) {
                        return self.fail("sfp_ptr_ty");
                    }
                    const agg_ty = base_ptr_ty.childType(zcu);
                    const off: u64 = switch (agg_ty.zigTypeTag(zcu)) {
                        .@"struct" => if (agg_ty.containerLayout(zcu) != .@"packed") blk: {
                            // Comptime fields have no runtime storage and report `structFieldOffset == 0`.
                            if (agg_ty.structFieldIsComptime(field_idx, zcu)) return self.fail("sfp_comptime_field");
                            break :blk agg_ty.structFieldOffset(field_idx, zcu);
                        } else codegen.fieldOffset(base_ptr_ty, res_ptr_ty, field_idx, zcu),
                        .@"union" => if (agg_ty.containerLayout(zcu) != .@"packed")
                            agg_ty.unionGetLayout(zcu).payloadOffset()
                        else
                            codegen.fieldOffset(base_ptr_ty, res_ptr_ty, field_idx, zcu),
                        else => return self.fail("sfp_agg_ty"),
                    };
                    const base_id = try self.lowerScalarRef(base_ref);
                    const res_id = try self.emitPtrAddConst(base_id, off);
                    self.vals[bi] = .{ .scalar = res_id };
                },
                .field_parent_ptr => {
                    const ty_pl = datas[bi].ty_pl;
                    const extra = self.air.extraData(Air.FieldParentPtr, ty_pl.payload).data;
                    const field_ptr_ty = self.air.typeOf(extra.field_ptr, ip);
                    if (!self.isSupportedScalarPtr(field_ptr_ty) or !self.isSupportedScalarPtr(ty_pl.ty)) {
                        return self.fail("fpp_ptr_ty");
                    }
                    const parent_ty = ty_pl.ty.childType(zcu);
                    const off: u64 = switch (parent_ty.zigTypeTag(zcu)) {
                        .@"struct" => if (parent_ty.containerLayout(zcu) != .@"packed") blk: {
                            if (parent_ty.structFieldIsComptime(extra.field_index, zcu)) return self.fail("fpp_comptime_field");
                            break :blk parent_ty.structFieldOffset(extra.field_index, zcu);
                        } else return self.fail("fpp_packed"),
                        .@"union" => if (parent_ty.containerLayout(zcu) != .@"packed")
                            parent_ty.unionGetLayout(zcu).payloadOffset()
                        else
                            return self.fail("fpp_packed_u"),
                        else => return self.fail("fpp_parent"),
                    };
                    const base_id = try self.lowerScalarRef(extra.field_ptr);
                    self.vals[bi] = .{ .scalar = try self.emitPtrSubConst(base_id, off) };
                },
                .agg_field_val => {
                    const ty_pl = datas[bi].ty_pl;
                    const sf = self.air.extraData(Air.StructField, ty_pl.payload).data;
                    const field_ty = ty_pl.ty;
                    if (!field_ty.hasRuntimeBits(zcu)) {
                        self.vals[bi] = .void;
                        continue;
                    }
                    const agg_ty = self.air.typeOf(sf.struct_operand, ip);
                    if (agg_ty.zigTypeTag(zcu) == .@"struct" and agg_ty.structFieldIsComptime(sf.field_index, zcu)) {
                        // Comptime fields carry zero runtime storage and report `structFieldOffset == 0`
                        // even when their type has runtime bits; materialize their compile-time value
                        // directly instead of reading offset 0 of the aggregate slot.
                        const cval = (try agg_ty.structFieldValueComptime(self.pt, sf.field_index)) orelse
                            return self.fail("afv_comptime_noval");
                        self.vals[bi] = try self.lowerInternedConst(cval.toIntern());
                        continue;
                    }
                    const agg_val = try self.lowerRef(sf.struct_operand);
                    self.vals[bi] = try self.lowerAggFieldVal(agg_ty, agg_val, sf.field_index, field_ty);
                },
                .aggregate_init => {
                    const ty_pl = datas[bi].ty_pl;
                    self.vals[bi] = try self.lowerAggregateInit(ty_pl.ty, ty_pl.payload);
                },
                .union_init => {
                    const ty_pl = datas[bi].ty_pl;
                    const extra = self.air.extraData(Air.UnionInit, ty_pl.payload).data;
                    self.vals[bi] = try self.lowerUnionInit(ty_pl.ty, extra.field_index, extra.init);
                },
                .set_union_tag => {
                    const bin = datas[bi].bin_op;
                    const ptr_ty = self.air.typeOf(bin.lhs, ip);
                    if (!self.isSupportedScalarPtr(ptr_ty)) return self.fail("set_utag_ptr");
                    const u_ty = ptr_ty.childType(zcu);
                    const layout = u_ty.unionGetLayout(zcu);
                    if (layout.tag_size > 0) {
                        // Use `unionTagTypeRuntime` (not `unionTagType`) so untagged unions carrying
                        // a runtime safety tag in Debug/ReleaseSafe still store their tag.
                        const tag_ty = u_ty.unionTagTypeRuntime(zcu) orelse return self.fail("set_utag_notag");
                        const tag_val = try self.lowerRef(bin.rhs);
                        const ptr_id = try self.lowerScalarRef(bin.lhs);
                        const flags = try self.memFlagsForPtr(ptr_ty);
                        const tag_off = layout.tagOffset();
                        if (tag_off > std.math.maxInt(i32)) return self.fail("set_utag_off");
                        try self.emitStoreVal(ptr_id, @intCast(tag_off), tag_ty, tag_val, subFlags(flags, tag_off), false);
                    }
                    self.vals[bi] = .void;
                },
                .get_union_tag => {
                    const ty_op = datas[bi].ty_op;
                    const tag_ty = ty_op.ty;
                    if (!tag_ty.hasRuntimeBits(zcu)) {
                        self.vals[bi] = .void;
                        continue;
                    }
                    const u_ty = self.air.typeOf(ty_op.operand, ip);
                    const layout = u_ty.unionGetLayout(zcu);
                    const u_val = try self.lowerRef(ty_op.operand);
                    if (u_val != .mem) return self.fail("get_utag_mem");
                    const tag_off = layout.tagOffset();
                    if (tag_off > std.math.maxInt(i32)) return self.fail("get_utag_off");
                    const al = u_ty.abiAlignment(zcu).toByteUnits() orelse 1;
                    self.vals[bi] = try self.emitLoadVal(u_val.mem.ptr, @intCast(tag_off), tag_ty, subFlags(memFlagsForAlign(al, false), tag_off));
                },
                .array_elem_val => {
                    const bin = datas[bi].bin_op;
                    const arr_ty = self.air.typeOf(bin.lhs, ip);
                    const is_wide_vec = self.wideIntVecInfo(arr_ty) != null;
                    const is_vec = self.mapVectorType(arr_ty) != null;
                    if (arr_ty.zigTypeTag(zcu) != .array and !is_wide_vec and !is_vec) return self.fail("arr_elem_nonarr");
                    const elem_ty = arr_ty.childType(zcu);
                    if (!elem_ty.hasRuntimeBits(zcu)) {
                        self.vals[bi] = .void;
                        continue;
                    }
                    const arr_val = try self.lowerRef(bin.lhs);
                    const arr_ptr = if (is_wide_vec or is_vec)
                        try self.ensureMemPtr(arr_val, arr_ty)
                    else if (arr_val == .mem)
                        arr_val.mem.ptr
                    else
                        return self.fail("arr_elem_mem");
                    const elem_size = elem_ty.abiSize(zcu);
                    const idx_id = try self.lowerScalarRef(bin.rhs);
                    const scaled = try self.emitScaledIndex(idx_id, elem_size);
                    const elem_ptr = try self.func.appendInst(self.gpa, self.cur_bb, .ptr_add, .ptr, .{
                        .bin = .{ .a = arr_ptr, .b = scaled },
                    });
                    const al = elem_ty.abiAlignment(zcu).toByteUnits() orelse 1;
                    self.vals[bi] = try self.emitLoadVal(elem_ptr, 0, elem_ty, memFlagsForAlign(al, false));
                },
                .ptr_add, .ptr_sub => {
                    const ty_pl = datas[bi].ty_pl;
                    const extra = self.air.extraData(Air.Bin, ty_pl.payload).data;
                    const base_ty = self.air.typeOf(extra.lhs, ip);
                    if (self.is_spirv_kernel and self.isPushConstPtr(ty_pl.ty) and self.isPushConstPtr(base_ty)) {
                        const base_off = switch (try self.lowerRef(extra.lhs)) {
                            .push_const_ptr => |bo| bo,
                            else => return self.fail("push_const_ptr_add_origin"),
                        };
                        const elem_size = ty_pl.ty.childType(zcu).abiSize(zcu);
                        if (elem_size == 0) {
                            self.vals[bi] = .{ .push_const_ptr = base_off };
                            continue;
                        }
                        const rhs_ip = extra.rhs.toInterned() orelse return self.fail("push_const_ptr_add_rt");
                        const rhs_val = Value.fromInterned(rhs_ip);
                        if (rhs_val.isUndef(zcu)) return self.fail("push_const_ptr_add_undef");
                        const n_elems = rhs_val.getUnsignedInt(zcu) orelse return self.fail("push_const_ptr_add_rhs");
                        const delta = std.math.mul(u64, n_elems, elem_size) catch return self.fail("push_const_off_ovf");
                        const total: u64 = if (tag == .ptr_add)
                            std.math.add(u64, base_off, delta) catch return self.fail("push_const_off_ovf")
                        else
                            std.math.sub(u64, base_off, delta) catch return self.fail("push_const_off_ovf");
                        if (total > std.math.maxInt(u32)) return self.fail("push_const_off_u32");
                        self.vals[bi] = .{ .push_const_ptr = @intCast(total) };
                        continue;
                    }
                    if (self.is_spirv_kernel and self.isSharedPtr(ty_pl.ty) and self.isSharedPtr(base_ty)) {
                        const sp = switch (try self.lowerRef(extra.lhs)) {
                            .shared_ptr => |s| s,
                            else => return self.fail("shared_ptr_add_origin"),
                        };
                        const slot_bytes = self.func.gpu_shared_slots.items[sp.slot.index()].elem_ty.byteSize(self.target);
                        const elem_size = ty_pl.ty.childType(zcu).abiSize(zcu);
                        if (elem_size == 0) {
                            self.vals[bi] = .{ .shared_ptr = sp };
                            continue;
                        }
                        if (slot_bytes == 0 or (elem_size % slot_bytes) != 0) {
                            return self.fail("shared_elem_stride");
                        }
                        if (extra.rhs.toInterned()) |rhs_ip| {
                            const rhs_val = Value.fromInterned(rhs_ip);
                            if (!rhs_val.isUndef(zcu)) {
                                const n_elems = rhs_val.getUnsignedInt(zcu) orelse return self.fail("ptr_add_rhs");
                                const byte_off = std.math.mul(u64, n_elems, elem_size) catch return self.fail("ptr_add_ovf");
                                if ((byte_off % slot_bytes) != 0) return self.fail("shared_off_align");
                                const res = if (tag == .ptr_add)
                                    try self.emitPtrAddConst(sp.ptr, byte_off)
                                else
                                    try self.emitPtrSubConst(sp.ptr, byte_off);
                                self.vals[bi] = .{ .shared_ptr = .{ .slot = sp.slot, .ptr = res } };
                                continue;
                            }
                        }
                        const idx_id = try self.lowerScalarRef(extra.rhs);
                        const scaled = try self.emitScaledIndex(idx_id, elem_size);
                        const offset_id = if (tag == .ptr_add)
                            scaled
                        else
                            try self.func.appendInst(self.gpa, self.cur_bb, .neg, self.ptrIntTy(), .{ .un = .{ .a = scaled } });
                        const res = try self.func.appendInst(self.gpa, self.cur_bb, .ptr_add, .ptr, .{
                            .bin = .{ .a = sp.ptr, .b = offset_id },
                        });
                        self.vals[bi] = .{ .shared_ptr = .{ .slot = sp.slot, .ptr = res } };
                        continue;
                    }
                    if (!self.isSupportedScalarPtr(ty_pl.ty)) return self.fail("ptr_add_ty");
                    if (!self.isSupportedScalarPtr(base_ty)) return self.fail("ptr_add_lhs");
                    const elem_size = ty_pl.ty.childType(zcu).abiSize(zcu);
                    const base_id = try self.lowerScalarRef(extra.lhs);
                    if (elem_size == 0) {
                        self.vals[bi] = .{ .scalar = base_id };
                        continue;
                    }
                    if (extra.rhs.toInterned()) |rhs_ip| {
                        const rhs_val = Value.fromInterned(rhs_ip);
                        if (!rhs_val.isUndef(zcu)) {
                            const n_elems = rhs_val.getUnsignedInt(zcu) orelse return self.fail("ptr_add_rhs");
                            const byte_off = std.math.mul(u64, n_elems, elem_size) catch return self.fail("ptr_add_ovf");
                            const res = if (tag == .ptr_add)
                                try self.emitPtrAddConst(base_id, byte_off)
                            else
                                try self.emitPtrSubConst(base_id, byte_off);
                            self.vals[bi] = .{ .scalar = res };
                            continue;
                        }
                    }
                    const idx_id = try self.lowerScalarRef(extra.rhs);
                    const scaled = try self.emitScaledIndex(idx_id, elem_size);
                    const offset_id = if (tag == .ptr_add)
                        scaled
                    else
                        try self.func.appendInst(self.gpa, self.cur_bb, .neg, self.ptrIntTy(), .{ .un = .{ .a = scaled } });
                    const res = try self.func.appendInst(self.gpa, self.cur_bb, .ptr_add, .ptr, .{
                        .bin = .{ .a = base_id, .b = offset_id },
                    });
                    self.vals[bi] = .{ .scalar = res };
                },
                .ptr_elem_ptr, .slice_elem_ptr => {
                    const ty_pl = datas[bi].ty_pl;
                    const extra = self.air.extraData(Air.Bin, ty_pl.payload).data;
                    const base_ty = self.air.typeOf(extra.lhs, ip);
                    if (tag == .ptr_elem_ptr and self.is_spirv_kernel and self.isSharedPtr(ty_pl.ty) and self.isSharedPtr(base_ty)) {
                        const sp = switch (try self.lowerRef(extra.lhs)) {
                            .shared_ptr => |s| s,
                            else => return self.fail("shared_elem_ptr_origin"),
                        };
                        const slot_bytes = self.func.gpu_shared_slots.items[sp.slot.index()].elem_ty.byteSize(self.target);
                        const elem_size = ty_pl.ty.childType(zcu).abiSize(zcu);
                        if (elem_size == 0) {
                            self.vals[bi] = .{ .shared_ptr = sp };
                            continue;
                        }
                        if (slot_bytes == 0 or (elem_size % slot_bytes) != 0) {
                            return self.fail("shared_elem_stride");
                        }
                        const idx_id = try self.lowerScalarRef(extra.rhs);
                        const scaled = try self.emitScaledIndex(idx_id, elem_size);
                        const res = try self.func.appendInst(self.gpa, self.cur_bb, .ptr_add, .ptr, .{
                            .bin = .{ .a = sp.ptr, .b = scaled },
                        });
                        self.vals[bi] = .{ .shared_ptr = .{ .slot = sp.slot, .ptr = res } };
                        continue;
                    }
                    if (!self.isSupportedScalarPtr(ty_pl.ty)) return self.fail("elem_ptr_ty");
                    if (tag == .ptr_elem_ptr and !self.isSupportedScalarPtr(base_ty)) return self.fail("ptr_elem_base");
                    if (tag == .slice_elem_ptr and !self.isSliceType(base_ty)) return self.fail("slice_elem_base");
                    const elem_size = ty_pl.ty.childType(zcu).abiSize(zcu);
                    const base_id: InstId = if (tag == .ptr_elem_ptr)
                        try self.lowerScalarRef(extra.lhs)
                    else switch (try self.lowerRef(extra.lhs)) {
                        .slice => |sl| sl.ptr,
                        else => return self.fail("slice_elem_val"),
                    };
                    if (elem_size == 0) {
                        self.vals[bi] = .{ .scalar = base_id };
                        continue;
                    }
                    const idx_id = try self.lowerScalarRef(extra.rhs);
                    const scaled = try self.emitScaledIndex(idx_id, elem_size);
                    const res = try self.func.appendInst(self.gpa, self.cur_bb, .ptr_add, .ptr, .{
                        .bin = .{ .a = base_id, .b = scaled },
                    });
                    self.vals[bi] = .{ .scalar = res };
                },
                .ptr_elem_val, .slice_elem_val => {
                    const bin = datas[bi].bin_op;
                    const base_ty = self.air.typeOf(bin.lhs, ip);
                    if (tag == .ptr_elem_val and self.is_spirv_kernel and self.isSharedPtr(base_ty)) {
                        const elem_ty = base_ty.childType(zcu);
                        if (!elem_ty.hasRuntimeBits(zcu)) {
                            self.vals[bi] = .void;
                            continue;
                        }
                        const sty = self.mapScalarType(elem_ty) orelse return self.fail("shared_load_ty");
                        if (sty == .void or sty.isVector() or sty == .i128) return self.fail("shared_load_ty");
                        const sp = switch (try self.lowerRef(bin.lhs)) {
                            .shared_ptr => |s| s,
                            else => return self.fail("shared_eval_origin"),
                        };
                        const slot = self.func.gpu_shared_slots.items[sp.slot.index()];
                        if (sty == .i1 and slot.elem_ty != .i8) return self.fail("shared_load_ty");
                        if (sty != .i1 and sty.byteSize(self.target) != slot.elem_ty.byteSize(self.target)) {
                            return self.fail("shared_load_ty");
                        }
                        const base_flags = try self.memFlagsForSharedPtr(base_ty);
                        const elem_size = elem_ty.abiSize(zcu);
                        const stride_align: u64 = if (elem_size > 0) @as(u64, 1) << @intCast(@ctz(elem_size)) else 1;
                        var flags = MemFlags.fromAlign(@intCast(@min(base_flags.alignment(), stride_align)));
                        flags.is_volatile = base_flags.is_volatile;
                        flags.addr_space = .shared;
                        const idx_id = try self.lowerScalarRef(bin.rhs);
                        const scaled = try self.emitScaledIndex(idx_id, elem_size);
                        const elem_ptr = try self.func.appendInst(self.gpa, self.cur_bb, .ptr_add, .ptr, .{
                            .bin = .{ .a = sp.ptr, .b = scaled },
                        });
                        self.vals[bi] = try self.emitLoadVal(elem_ptr, 0, elem_ty, flags);
                        continue;
                    }
                    if (tag == .ptr_elem_val and !self.isSupportedScalarPtr(base_ty)) return self.fail("ptr_eval_base");
                    if (tag == .slice_elem_val and !self.isSliceType(base_ty)) return self.fail("slice_eval_base");
                    const elem_ty = base_ty.childType(zcu);
                    if (!elem_ty.hasRuntimeBits(zcu)) {
                        self.vals[bi] = .void;
                        continue;
                    }
                    const base_flags = try self.memFlagsForPtr(base_ty);
                    const elem_size = elem_ty.abiSize(zcu);
                    const stride_align: u64 = if (elem_size > 0) @as(u64, 1) << @intCast(@ctz(elem_size)) else 1;
                    var flags = MemFlags.fromAlign(@intCast(@min(base_flags.alignment(), stride_align)));
                    flags.is_volatile = base_flags.is_volatile;
                    flags.addr_space = base_flags.addr_space;
                    const base_id: InstId = if (tag == .ptr_elem_val)
                        try self.lowerScalarRef(bin.lhs)
                    else switch (try self.lowerRef(bin.lhs)) {
                        .slice => |sl| sl.ptr,
                        else => return self.fail("slice_eval_sl"),
                    };
                    const idx_id = try self.lowerScalarRef(bin.rhs);
                    const scaled = try self.emitScaledIndex(idx_id, elem_size);
                    const elem_ptr = try self.func.appendInst(self.gpa, self.cur_bb, .ptr_add, .ptr, .{
                        .bin = .{ .a = base_id, .b = scaled },
                    });
                    self.vals[bi] = try self.emitLoadVal(elem_ptr, 0, elem_ty, flags);
                },
                .slice => {
                    // Sema also emits `.slice` with an optional slice destination type (`?[]T`)
                    // when lowering `@ptrCast` to `?[]T` (e.g. `mem.Allocator.remap`).
                    if (!self.isSliceRep(datas[bi].ty_pl.ty)) return self.fail("slice_ty");
                    const extra = self.air.extraData(Air.Bin, datas[bi].ty_pl.payload).data;
                    const ptr_id = try self.lowerScalarRef(extra.lhs);
                    const len_id = try self.lowerScalarRef(extra.rhs);
                    self.vals[bi] = .{ .slice = .{ .ptr = ptr_id, .len = len_id } };
                },
                .slice_ptr => {
                    const sl = try self.lowerRef(datas[bi].ty_op.operand);
                    if (sl != .slice) return self.fail("slice_ptr_op");
                    self.vals[bi] = .{ .scalar = sl.slice.ptr };
                },
                .slice_len => {
                    const sl = try self.lowerRef(datas[bi].ty_op.operand);
                    if (sl != .slice) return self.fail("slice_len_op");
                    self.vals[bi] = .{ .scalar = sl.slice.len };
                },
                .ptr_slice_ptr_ptr => {
                    const ptr_ty = self.air.typeOf(datas[bi].ty_op.operand, ip);
                    if (!self.isSupportedScalarPtr(ptr_ty)) return self.fail("pspp_ty");
                    const ptr_id = try self.lowerScalarRef(datas[bi].ty_op.operand);
                    self.vals[bi] = .{ .scalar = ptr_id };
                },
                .ptr_slice_len_ptr => {
                    const ptr_ty = self.air.typeOf(datas[bi].ty_op.operand, ip);
                    if (!self.isSupportedScalarPtr(ptr_ty)) return self.fail("pslp_ty");
                    const ptr_id = try self.lowerScalarRef(datas[bi].ty_op.operand);
                    const res = try self.emitPtrAddConst(ptr_id, self.target.ptrBytes());
                    self.vals[bi] = .{ .scalar = res };
                },
                .array_to_slice => {
                    const ty_op = datas[bi].ty_op;
                    const arr_ptr_ty = self.air.typeOf(ty_op.operand, ip);
                    if (!self.isSupportedScalarPtr(arr_ptr_ty) or !self.isSliceType(ty_op.ty)) return self.fail("a2s_ty");
                    const arr_ty = arr_ptr_ty.childType(zcu);
                    if (arr_ty.zigTypeTag(zcu) != .array) return self.fail("a2s_nonarr");
                    const arr_len = arr_ty.arrayLen(zcu);
                    if (self.target.ptr_bits == 32 and arr_len > std.math.maxInt(u32)) return self.fail("a2s_len32");
                    const ptr_id = try self.lowerScalarRef(ty_op.operand);
                    const len_id = try self.func.addIconst(self.gpa, self.cur_bb, self.ptrIntTy(), arr_len);
                    self.vals[bi] = .{ .slice = .{ .ptr = ptr_id, .len = len_id } };
                },
                .block, .dbg_inline_block => {
                    const blk_ty = self.air.typeOfIndex(inst, ip);
                    const child_body = if (tag == .block)
                        self.air.unwrapBlock(inst).body
                    else
                        self.air.unwrapDbgBlock(inst).body;

                    const cont_bb = try self.func.addBlock(self.gpa);
                    const res_kind: ResultKind, const res_val: LoweredVal = if (!blk_ty.hasRuntimeBits(zcu))
                        .{ .void, .void }
                    else if (self.isSliceRep(blk_ty)) blk: {
                        const p = try self.func.addBlockParam(self.gpa, cont_bb, .ptr);
                        const l = try self.func.addBlockParam(self.gpa, cont_bb, self.ptrIntTy());
                        break :blk .{ .slice, .{ .slice = .{ .ptr = p, .len = l } } };
                    } else if (self.is128Int(blk_ty) or self.isA64F80(blk_ty) or self.isA64F128(blk_ty)) blk: {
                        const lo = try self.func.addBlockParam(self.gpa, cont_bb, .i64);
                        const hi = try self.func.addBlockParam(self.gpa, cont_bb, .i64);
                        break :blk .{ .pair128, .{ .pair128 = .{ .lo = lo, .hi = hi } } };
                    } else if (self.isScalarF16(blk_ty)) blk: {
                        const p = try self.func.addBlockParam(self.gpa, cont_bb, .i16);
                        break :blk .{ .scalar, .{ .scalar = p } };
                    } else if (self.mapScalarType(blk_ty)) |sty| blk: {
                        const p = try self.func.addBlockParam(self.gpa, cont_bb, sty);
                        break :blk .{ .scalar, .{ .scalar = p } };
                    } else if (blk_ty.isVector(zcu) and blk_ty.childType(zcu).zigTypeTag(zcu) == .bool and
                        (blk_ty.vectorLen(zcu) == 16 or (self.has_avx2 and blk_ty.vectorLen(zcu) == 32)))
                    blk: {
                        const vlen: u32 = @intCast(blk_ty.vectorLen(zcu));
                        const vsty: ScalarType = if (vlen == 32) .v256 else .v128;
                        const p = try self.func.addBlockParam(self.gpa, cont_bb, vsty);
                        break :blk .{ .vec_mask, .{ .vec_mask = .{
                            .mask = p,
                            .sty = vsty,
                            .elem = .i8,
                            .len = vlen,
                            .inverted = false,
                        } } };
                    } else if (self.isBoolOrU1Vec(blk_ty)) |blen| blk: {
                        const p = try self.func.addBlockParam(self.gpa, cont_bb, .i64);
                        break :blk .{ .vec_bits, .{ .vec_bits = .{ .bits = p, .len = blen } } };
                    } else if (self.isSupportedMemType(blk_ty) or self.wideIntVecInfo(blk_ty) != null or self.packedIntVecInfo(blk_ty) != null) blk: {
                        // Allocate dominating result slot; M5 SROA + mem2reg promotes it into pure SSA!
                        const slot_ptr = try self.allocSlotForType(blk_ty);
                        break :blk .{ .mem, .{ .mem = .{ .ptr = slot_ptr, .ty = blk_ty } } };
                    } else return self.fail("block_res_ty");

                    try self.blocks.put(self.gpa, inst, .{
                        .cont_bb = cont_bb,
                        .result_kind = res_kind,
                        .result_val = res_val,
                        .result_ty = blk_ty,
                    });
                    try self.lowerBody(child_body);
                    const bt = self.blocks.get(inst).?;
                    _ = self.blocks.remove(inst);

                    self.vals[bi] = bt.result_val;
                    self.cur_bb = cont_bb;
                    if (!bt.has_incoming) {
                        _ = try self.func.appendInst(self.gpa, cont_bb, .unreach, .void, .{ .none = {} });
                        self.terminated = true;
                    } else {
                        self.terminated = false;
                    }
                },
                .br => {
                    const br = datas[bi].br;
                    const bt = self.blocks.getPtr(br.block_inst) orelse return self.fail("br_target");
                    bt.has_incoming = true;
                    switch (bt.result_kind) {
                        .void => {
                            _ = try self.func.addJmp(self.gpa, self.cur_bb, bt.cont_bb, &.{});
                        },
                        .scalar => {
                            const v = try self.lowerScalarRef(br.operand);
                            _ = try self.func.addJmp(self.gpa, self.cur_bb, bt.cont_bb, &.{v});
                        },
                        .slice => {
                            const v = try self.lowerRef(br.operand);
                            if (v != .slice) return self.fail("br_slice");
                            _ = try self.func.addJmp(self.gpa, self.cur_bb, bt.cont_bb, &.{ v.slice.ptr, v.slice.len });
                        },
                        .pair128 => {
                            const v = try self.lowerPair128Ref(br.operand);
                            _ = try self.func.addJmp(self.gpa, self.cur_bb, bt.cont_bb, &.{ v.lo, v.hi });
                        },
                        .mem => {
                            const res_ptr = bt.result_val.mem.ptr;
                            const al = bt.result_ty.abiAlignment(zcu).toByteUnits() orelse 1;
                            const flags = memFlagsForAlign(al, false);
                            if (br.operand.toInterned()) |op_ip| {
                                try self.storeInternedConstInto(res_ptr, 0, op_ip, flags, false);
                            } else {
                                const v = try self.lowerRef(br.operand);
                                try self.emitStoreVal(res_ptr, 0, bt.result_ty, v, flags, false);
                            }
                            _ = try self.func.addJmp(self.gpa, self.cur_bb, bt.cont_bb, &.{});
                        },
                        .vec_mask => {
                            const v = try self.lowerRef(br.operand);
                            if (v != .vec_mask) return self.fail("br_vec_mask");
                            const dst_vm = bt.result_val.vec_mask;
                            const src_vm = v.vec_mask;
                            if (src_vm.sty != dst_vm.sty or src_vm.len != dst_vm.len) return self.fail("br_vec_mask_ty");
                            var m = src_vm.mask;
                            if (src_vm.inverted) {
                                // Materialize logical NOT of an all-1s/all-0s lane mask via `vcmp(.eq, m, 0)`.
                                const vz = try self.func.appendInst(self.gpa, self.cur_bb, .vzero, src_vm.sty, .{ .none = {} });
                                m = try self.func.appendInst(self.gpa, self.cur_bb, .vcmp, src_vm.sty, .{
                                    .vcmp = .{
                                        .elem = .i8,
                                        .is_float = false,
                                        .cond = @backingInt(ir.ICmpCond.eq),
                                        .a = m,
                                        .b = vz,
                                    },
                                });
                            }
                            _ = try self.func.addJmp(self.gpa, self.cur_bb, bt.cont_bb, &.{m});
                        },
                        .vec_bits => {
                            const v = try self.lowerRef(br.operand);
                            const bits = try self.vecBoolToBits(v, bt.result_val.vec_bits.len);
                            _ = try self.func.addJmp(self.gpa, self.cur_bb, bt.cont_bb, &.{bits});
                        },
                    }
                    self.terminated = true;
                },
                .loop => {
                    const child_body = self.air.unwrapBlock(inst).body;
                    const hdr_bb = try self.func.addBlock(self.gpa);
                    _ = try self.func.addJmp(self.gpa, self.cur_bb, hdr_bb, &.{});
                    try self.loops.put(self.gpa, inst, hdr_bb);
                    self.cur_bb = hdr_bb;
                    self.terminated = false;
                    try self.lowerBody(child_body);
                    _ = self.loops.remove(inst);
                    if (!self.terminated) return self.fail("loop_unterm");
                    self.terminated = true;
                },
                .repeat => {
                    const hdr_bb = self.loops.get(datas[bi].repeat.loop_inst) orelse return self.fail("repeat_target");
                    _ = try self.func.addJmp(self.gpa, self.cur_bb, hdr_bb, &.{});
                    self.terminated = true;
                },
                .cond_br => {
                    const cb = self.air.unwrapCondBr(inst);
                    const cond_id = try self.lowerScalarRef(cb.condition);
                    const then_bb = try self.func.addBlock(self.gpa);
                    const else_bb = try self.func.addBlock(self.gpa);
                    const then_cold = cb.branch_hints.true == .cold or cb.branch_hints.true == .unlikely or
                        (cb.branch_hints.true == .none and cb.branch_hints.false == .likely);
                    const else_cold = cb.branch_hints.false == .cold or cb.branch_hints.false == .unlikely or
                        (cb.branch_hints.false == .none and cb.branch_hints.true == .likely);
                    if (then_cold) self.func.blockPtr(then_bb).is_cold = true;
                    if (else_cold) self.func.blockPtr(else_bb).is_cold = true;
                    _ = try self.func.addBrIf(self.gpa, self.cur_bb, cond_id, then_bb, &.{}, else_bb, &.{});

                    self.cur_bb = then_bb;
                    self.terminated = false;
                    try self.lowerBody(cb.then_body);
                    if (!self.terminated) return self.fail("cond_br_then_unterm");

                    self.cur_bb = else_bb;
                    self.terminated = false;
                    try self.lowerBody(cb.else_body);
                    if (!self.terminated) return self.fail("cond_br_else_unterm");

                    self.terminated = true;
                },
                .switch_br => {
                    try self.lowerSwitchBr(inst, false);
                },
                .loop_switch_br => {
                    try self.lowerSwitchBr(inst, true);
                },
                .switch_dispatch => {
                    const br = datas[bi].br;
                    const hdr_bb = self.loop_switches.get(br.block_inst) orelse return self.fail("sw_dispatch_target");
                    const new_disc = try self.lowerScalarRef(br.operand);
                    _ = try self.func.addJmp(self.gpa, self.cur_bb, hdr_bb, &.{new_disc});
                    self.terminated = true;
                },
                .call, .call_never_tail, .call_never_inline => {
                    try self.lowerCall(inst);
                },
                .ret, .ret_safe => {
                    const op = datas[bi].un_op;
                    try self.lowerRet(op, tag == .ret_safe);
                    self.terminated = true;
                },
                .ret_load => {
                    const ptr_ref = datas[bi].un_op;
                    try self.lowerRetLoad(ptr_ref);
                    self.terminated = true;
                },
                .trap => {
                    _ = try self.func.appendInst(self.gpa, self.cur_bb, .trap, .void, .{ .none = {} });
                    self.terminated = true;
                },
                .unreach => {
                    _ = try self.func.appendInst(self.gpa, self.cur_bb, .unreach, .void, .{ .none = {} });
                    self.terminated = true;
                },
                .ret_addr => {
                    const arch = self.zcu.getTarget().cpu.arch;
                    if (arch == .aarch64) {
                        const ra = try self.func.appendInst(self.gpa, self.cur_bb, .ret_addr, .ptr, .{ .none = {} });
                        self.vals[bi] = .{ .scalar = ra };
                    } else if (arch == .x86_64) {
                        // `arg_addr(0)` forces a frame pointer (`has_arg_addr` -> `push rbp; mov rbp, rsp`)
                        // and yields `rbp + 16`; loading at offset `-8` reads the saved return address at `8(%rbp)`.
                        const p = try self.func.appendInst(self.gpa, self.cur_bb, .arg_addr, .ptr, .{ .param_index = 0 });
                        const ra = try self.func.appendInst(self.gpa, self.cur_bb, .load, self.ptrIntTy(), .{
                            .load = .{ .ptr = p, .off = -8, .flags = .{ .align_log2 = 3 } },
                        });
                        self.vals[bi] = .{ .scalar = ra };
                    } else {
                        return self.fail("ret_addr");
                    }
                },
                .assembly => {
                    try self.lowerAssembly(inst, datas[bi].ty_pl.ty);
                },
                .runtime_nav_ptr => {
                    const ty_nav = datas[bi].ty_nav;
                    if (!self.isSupportedScalarPtr(ty_nav.ty)) return self.fail("runtime_nav_ptr_ty");
                    const nav_obj = ip.getNav(ty_nav.nav);
                    const resolved = nav_obj.resolved orelse return self.fail("runtime_nav_ptr_unresolved");
                    if (resolved.@"threadlocal") {
                        if (!self.isAarch64() or !self.zcu.getTarget().os.tag.isDarwin()) {
                            return self.fail("runtime_nav_ptr_tls");
                        }
                        const is_extern = nav_obj.getExtern(ip) != null;
                        const nav_ty: Type = .fromInterned(resolved.type);
                        if (!nav_ty.isRuntimeFnOrHasRuntimeBits(zcu) and !is_extern) {
                            self.vals[bi] = try self.emitDanglingZstPtr(zcu.navAlignment(ty_nav.nav), 0);
                            continue;
                        }
                        // Local threadlocal vars live in __data/__bss in single-threaded Mach-O
                        // builds (ZigObject.zig:1134), whereas extern threadlocal symbols remain
                        // TLV descriptors unconditionally (ZigObject.zig:631).
                        const use_tlv = zcu.comp.config.any_non_single_threaded or is_extern;
                        const op: ir.Opcode = if (use_tlv) .tls_addr else .sym_addr;
                        const base_id = try self.func.appendInst(self.gpa, self.cur_bb, op, .ptr, .{
                            .sym = .{ .kind = .nav, .id = @backingInt(ty_nav.nav), .is_extern = is_extern },
                        });
                        self.vals[bi] = .{ .scalar = base_id };
                        continue;
                    }
                    const is_extern = nav_obj.getExtern(ip) != null;
                    const nav_ty: Type = .fromInterned(resolved.type);
                    if (!nav_ty.isRuntimeFnOrHasRuntimeBits(zcu) and !is_extern) {
                        self.vals[bi] = try self.emitDanglingZstPtr(zcu.navAlignment(ty_nav.nav), 0);
                        continue;
                    }
                    const base_id = try self.func.appendInst(self.gpa, self.cur_bb, .sym_addr, .ptr, .{
                        .sym = .{ .kind = .nav, .id = @backingInt(ty_nav.nav), .is_extern = is_extern },
                    });
                    self.vals[bi] = .{ .scalar = base_id };
                },
                else => return self.fail(@tagName(tag)),
            }
        }
    }

    /// Loads a packed host integer of 1..8 bytes from `ptr_id`.
    /// For non-power-of-two hosts (3, 5, 6, 7), performs strict little-endian sub-loads
    /// so bytes at or beyond `host_bytes` are never read.
    pub fn emitLoadHostInt(self: *LowerCtx, ptr_id: InstId, host_bytes: u64, flags: MemFlags) LowerError!InstId {
        if (host_bytes == 3) {
            if (self.zcu.getTarget().cpu.arch.endian() != .little) return self.fail("packed_load_be");
            if (flags.is_volatile) return self.fail("packed_load_volatile_3");
            const lo16 = try self.func.appendInst(self.gpa, self.cur_bb, .load, .i16, .{
                .load = .{ .ptr = ptr_id, .off = 0, .flags = flags },
            });
            const lo32 = try self.func.appendInst(self.gpa, self.cur_bb, .zext, .i32, .{ .un = .{ .a = lo16 } });
            const hi8 = try self.func.appendInst(self.gpa, self.cur_bb, .load, .i8, .{
                .load = .{ .ptr = ptr_id, .off = 2, .flags = subFlags(flags, 2) },
            });
            const hi32 = try self.func.appendInst(self.gpa, self.cur_bb, .zext, .i32, .{ .un = .{ .a = hi8 } });
            const sh16 = try self.func.addIconst(self.gpa, self.cur_bb, .i32, 16);
            const hi_sh = try self.func.appendInst(self.gpa, self.cur_bb, .shl, .i32, .{ .bin = .{ .a = hi32, .b = sh16 } });
            return self.func.appendInst(self.gpa, self.cur_bb, .bit_or, .i32, .{ .bin = .{ .a = lo32, .b = hi_sh } });
        }
        if (host_bytes == 5 or host_bytes == 6 or host_bytes == 7) {
            if (self.zcu.getTarget().cpu.arch.endian() != .little) return self.fail("packed_load_be");
            if (flags.is_volatile) return self.fail("packed_load_volatile_odd");
            const lo32 = try self.func.appendInst(self.gpa, self.cur_bb, .load, .i32, .{
                .load = .{ .ptr = ptr_id, .off = 0, .flags = flags },
            });
            var acc = try self.func.appendInst(self.gpa, self.cur_bb, .zext, .i64, .{ .un = .{ .a = lo32 } });
            const sh32 = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 32);
            if (host_bytes == 5) {
                const hi8 = try self.func.appendInst(self.gpa, self.cur_bb, .load, .i8, .{
                    .load = .{ .ptr = ptr_id, .off = 4, .flags = subFlags(flags, 4) },
                });
                const hi64 = try self.func.appendInst(self.gpa, self.cur_bb, .zext, .i64, .{ .un = .{ .a = hi8 } });
                const hi_sh = try self.func.appendInst(self.gpa, self.cur_bb, .shl, .i64, .{ .bin = .{ .a = hi64, .b = sh32 } });
                acc = try self.func.appendInst(self.gpa, self.cur_bb, .bit_or, .i64, .{ .bin = .{ .a = acc, .b = hi_sh } });
            } else {
                const mid16 = try self.func.appendInst(self.gpa, self.cur_bb, .load, .i16, .{
                    .load = .{ .ptr = ptr_id, .off = 4, .flags = subFlags(flags, 4) },
                });
                const mid64 = try self.func.appendInst(self.gpa, self.cur_bb, .zext, .i64, .{ .un = .{ .a = mid16 } });
                const mid_sh = try self.func.appendInst(self.gpa, self.cur_bb, .shl, .i64, .{ .bin = .{ .a = mid64, .b = sh32 } });
                acc = try self.func.appendInst(self.gpa, self.cur_bb, .bit_or, .i64, .{ .bin = .{ .a = acc, .b = mid_sh } });
                if (host_bytes == 7) {
                    const hi8 = try self.func.appendInst(self.gpa, self.cur_bb, .load, .i8, .{
                        .load = .{ .ptr = ptr_id, .off = 6, .flags = subFlags(flags, 6) },
                    });
                    const hi64 = try self.func.appendInst(self.gpa, self.cur_bb, .zext, .i64, .{ .un = .{ .a = hi8 } });
                    const sh48 = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 48);
                    const hi_sh = try self.func.appendInst(self.gpa, self.cur_bb, .shl, .i64, .{ .bin = .{ .a = hi64, .b = sh48 } });
                    acc = try self.func.appendInst(self.gpa, self.cur_bb, .bit_or, .i64, .{ .bin = .{ .a = acc, .b = hi_sh } });
                }
            }
            return acc;
        }
        const host_sty = exactIntTyForBytes(host_bytes) orelse return self.fail("packed_load_host");
        return self.func.appendInst(self.gpa, self.cur_bb, .load, host_sty, .{
            .load = .{ .ptr = ptr_id, .off = 0, .flags = flags },
        });
    }

    /// Stores a packed host integer of 1..8 bytes to `ptr_id`.
    /// For non-power-of-two hosts (3, 5, 6, 7), stores strictly bytes `[0..host_bytes)` on little-endian.
    pub fn emitStoreHostInt(self: *LowerCtx, ptr_id: InstId, host_bytes: u64, val: InstId, flags: MemFlags) LowerError!void {
        if (host_bytes == 3) {
            if (self.zcu.getTarget().cpu.arch.endian() != .little) return self.fail("packed_store_be");
            if (flags.is_volatile) return self.fail("packed_store_volatile_3");
            const lo16 = try self.func.appendInst(self.gpa, self.cur_bb, .trunc, .i16, .{ .un = .{ .a = val } });
            _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
                .store = .{ .ptr = ptr_id, .val = lo16, .off = 0, .flags = flags },
            });
            const sh16 = try self.func.addIconst(self.gpa, self.cur_bb, .i32, 16);
            const hi_sh = try self.func.appendInst(self.gpa, self.cur_bb, .shr_u, .i32, .{ .bin = .{ .a = val, .b = sh16 } });
            const hi8 = try self.func.appendInst(self.gpa, self.cur_bb, .trunc, .i8, .{ .un = .{ .a = hi_sh } });
            _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
                .store = .{ .ptr = ptr_id, .val = hi8, .off = 2, .flags = subFlags(flags, 2) },
            });
            return;
        }
        if (host_bytes == 5 or host_bytes == 6 or host_bytes == 7) {
            if (self.zcu.getTarget().cpu.arch.endian() != .little) return self.fail("packed_store_be");
            if (flags.is_volatile) return self.fail("packed_store_volatile_odd");
            const lo32 = try self.func.appendInst(self.gpa, self.cur_bb, .trunc, .i32, .{ .un = .{ .a = val } });
            _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
                .store = .{ .ptr = ptr_id, .val = lo32, .off = 0, .flags = flags },
            });
            const sh32 = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 32);
            const hi_sh = try self.func.appendInst(self.gpa, self.cur_bb, .shr_u, .i64, .{ .bin = .{ .a = val, .b = sh32 } });
            if (host_bytes == 5) {
                const hi8 = try self.func.appendInst(self.gpa, self.cur_bb, .trunc, .i8, .{ .un = .{ .a = hi_sh } });
                _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
                    .store = .{ .ptr = ptr_id, .val = hi8, .off = 4, .flags = subFlags(flags, 4) },
                });
            } else {
                const mid16 = try self.func.appendInst(self.gpa, self.cur_bb, .trunc, .i16, .{ .un = .{ .a = hi_sh } });
                _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
                    .store = .{ .ptr = ptr_id, .val = mid16, .off = 4, .flags = subFlags(flags, 4) },
                });
                if (host_bytes == 7) {
                    const sh48 = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 48);
                    const top_sh = try self.func.appendInst(self.gpa, self.cur_bb, .shr_u, .i64, .{ .bin = .{ .a = val, .b = sh48 } });
                    const hi8 = try self.func.appendInst(self.gpa, self.cur_bb, .trunc, .i8, .{ .un = .{ .a = top_sh } });
                    _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
                        .store = .{ .ptr = ptr_id, .val = hi8, .off = 6, .flags = subFlags(flags, 6) },
                    });
                }
            }
            return;
        }
        _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
            .store = .{ .ptr = ptr_id, .val = val, .off = 0, .flags = flags },
        });
    }

    const PackedWindow = struct {
        byte_off: u64,
        win_bytes: u64,
        local_bit_off: u16,
        host_sty: ScalarType,
        host_bits: u16,
    };

    /// Computes a non-overflowing scalar load/store window strictly inside `[0, host_bytes)`.
    ///
    /// For 10- and 16-byte packed hosts (e.g. `compiler_rt.f80.Repr` and `f128.Repr`),
    /// byte-aligned scalar fields (8/16/32/64-bit) map directly to their exact bytes so
    /// unrelated bytes are never touched and RMW loads are skipped. Non-byte-aligned fields
    /// are contained in the smallest 1/2/3/4/8-byte LE window inside `[0, host_bytes)`.
    pub fn packedWindow(
        self: *const LowerCtx,
        host_bytes: u64,
        bit_off: u16,
        fbits: u64,
        is_volatile: bool,
    ) ?PackedWindow {
        if (fbits == 0) return null;
        if (host_bytes <= 8) {
            const host_sty: ScalarType = switch (host_bytes) {
                3 => .i32,
                5, 6, 7 => .i64,
                else => exactIntTyForBytes(host_bytes) orelse return null,
            };
            const host_bits: u16 = switch (host_bytes) {
                3, 5, 6, 7 => @intCast(host_bytes * 8),
                else => host_sty.bitSize(self.target),
            };
            if (host_bytes == 5 or host_bytes == 6 or host_bytes == 7) {
                if (self.zcu.getTarget().cpu.arch.endian() != .little or is_volatile) return null;
            }
            if (fbits > host_bits or bit_off > host_bits - fbits) return null;
            return .{
                .byte_off = 0,
                .win_bytes = host_bytes,
                .local_bit_off = bit_off,
                .host_sty = host_sty,
                .host_bits = host_bits,
            };
        }
        if (host_bytes < 9 or host_bytes > 16) return null;
        if (self.zcu.getTarget().cpu.arch.endian() != .little or is_volatile) return null;
        const total_bits: u64 = host_bytes * 8;
        if (fbits > total_bits or bit_off > total_bits - fbits) return null;
        // Fast path: byte-aligned scalar-width fields touch only their own exact bytes.
        if (bit_off % 8 == 0 and (fbits == 8 or fbits == 16 or fbits == 32 or fbits == 64)) {
            const win_bytes = fbits / 8;
            const host_sty = exactIntTyForBytes(win_bytes) orelse return null;
            return .{
                .byte_off = bit_off / 8,
                .win_bytes = win_bytes,
                .local_bit_off = 0,
                .host_sty = host_sty,
                .host_bits = @intCast(fbits),
            };
        }
        const start_byte: u64 = bit_off / 8;
        const end_byte: u64 = (bit_off + fbits + 7) / 8;
        const span_bytes: u64 = end_byte - start_byte;
        const win_bytes: u64 = switch (span_bytes) {
            1, 2, 3, 4 => span_bytes,
            5...8 => 8,
            else => return null,
        };
        const win_byte_off: u64 = if (start_byte + win_bytes <= host_bytes)
            start_byte
        else if (host_bytes >= win_bytes)
            host_bytes - win_bytes
        else
            return null;
        const local_bit_off: u64 = bit_off - (win_byte_off * 8);
        const host_sty: ScalarType = if (win_bytes == 3) .i32 else exactIntTyForBytes(win_bytes) orelse return null;
        const host_bits: u16 = if (win_bytes == 3) 24 else host_sty.bitSize(self.target);
        if (fbits > host_bits or local_bit_off > host_bits - fbits) return null;
        return .{
            .byte_off = win_byte_off,
            .win_bytes = win_bytes,
            .local_bit_off = @intCast(local_bit_off),
            .host_sty = host_sty,
            .host_bits = host_bits,
        };
    }

    pub fn lowerPackedLoad(self: *LowerCtx, ptr_ref: Air.Inst.Ref, ptr_ty: Type, val_ty: Type) LowerError!LoweredVal {
        const zcu = self.zcu;
        const info = ptr_ty.ptrInfo(zcu);
        const host_bytes = info.packed_offset.host_size;
        const bit_off = info.packed_offset.bit_offset;
        const is_volatile = ptr_ty.isVolatilePtr(zcu);
        if (self.pairIntBits(val_ty)) |fbits| {
            if (host_bytes != 16 or self.zcu.getTarget().cpu.arch.endian() != .little or is_volatile) {
                return self.fail("packed_load_dst");
            }
            if (fbits > 128 or bit_off > 128 - fbits) return self.fail("packed_load_bits");
            const align_b = ptr_ty.ptrAlignment(zcu).toByteUnits() orelse 1;
            const base_ptr_id = try self.lowerScalarRef(ptr_ref);
            const lo_flags = subFlags(memFlagsForAlign(align_b, is_volatile), 0);
            const hi_flags = subFlags(memFlagsForAlign(align_b, is_volatile), 8);
            const raw_lo = try self.emitLoadHostInt(base_ptr_id, 8, lo_flags);
            const hi_ptr_id = try self.emitPtrAddConst(base_ptr_id, 8);
            const raw_hi = try self.emitLoadHostInt(hi_ptr_id, 8, hi_flags);
            var lo: InstId = undefined;
            var hi: InstId = undefined;
            if (bit_off == 0) {
                lo = raw_lo;
                hi = raw_hi;
            } else if (bit_off < 64) {
                const sh_r = try self.func.addIconst(self.gpa, self.cur_bb, .i64, bit_off);
                const sh_l = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 64 - bit_off);
                const lo_part = try self.func.appendInst(self.gpa, self.cur_bb, .shr_u, .i64, .{ .bin = .{ .a = raw_lo, .b = sh_r } });
                const hi_part = try self.func.appendInst(self.gpa, self.cur_bb, .shl, .i64, .{ .bin = .{ .a = raw_hi, .b = sh_l } });
                lo = try self.func.appendInst(self.gpa, self.cur_bb, .bit_or, .i64, .{ .bin = .{ .a = lo_part, .b = hi_part } });
                hi = try self.func.appendInst(self.gpa, self.cur_bb, .shr_u, .i64, .{ .bin = .{ .a = raw_hi, .b = sh_r } });
            } else {
                const sh_r = try self.func.addIconst(self.gpa, self.cur_bb, .i64, bit_off - 64);
                lo = try self.func.appendInst(self.gpa, self.cur_bb, .shr_u, .i64, .{ .bin = .{ .a = raw_hi, .b = sh_r } });
                hi = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 0);
            }
            if (fbits < 128) {
                if (self.isSignedIntType(val_ty)) {
                    const sh_c = try self.func.addIconst(self.gpa, self.cur_bb, .i64, 128 - fbits);
                    const up = try self.func.appendInst(self.gpa, self.cur_bb, .shl, .i64, .{ .bin = .{ .a = hi, .b = sh_c } });
                    hi = try self.func.appendInst(self.gpa, self.cur_bb, .shr_s, .i64, .{ .bin = .{ .a = up, .b = sh_c } });
                } else {
                    const hi_bits: u6 = @intCast(fbits - 64);
                    const mask = (@as(u64, 1) << hi_bits) - 1;
                    const mask_c = try self.func.addIconst(self.gpa, self.cur_bb, .i64, mask);
                    hi = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, .i64, .{ .bin = .{ .a = hi, .b = mask_c } });
                }
            }
            return .{ .pair128 = .{ .lo = lo, .hi = hi } };
        }
        const dst_sty = self.mapScalarType(val_ty) orelse return self.fail("packed_load_dst");
        if (!dst_sty.isInt()) return self.fail("packed_load_nonint");
        const fbits = val_ty.bitSize(zcu);
        const win = self.packedWindow(host_bytes, bit_off, fbits, is_volatile) orelse return self.fail("packed_load_bits");
        const host_sty = win.host_sty;
        const align_b = ptr_ty.ptrAlignment(zcu).toByteUnits() orelse 1;
        const win_flags = subFlags(memFlagsForAlign(align_b, is_volatile), win.byte_off);
        const base_ptr_id = try self.lowerScalarRef(ptr_ref);
        const win_ptr_id = try self.emitPtrAddConst(base_ptr_id, win.byte_off);
        const host_val = try self.emitLoadHostInt(win_ptr_id, win.win_bytes, win_flags);
        const shifted = if (win.local_bit_off == 0) host_val else blk: {
            const sh_c = try self.func.addIconst(self.gpa, self.cur_bb, host_sty, win.local_bit_off);
            break :blk try self.func.appendInst(self.gpa, self.cur_bb, .shr_u, host_sty, .{ .bin = .{ .a = host_val, .b = sh_c } });
        };
        const host_reg_bits = host_sty.bitSize(self.target);
        const dst_bits = dst_sty.bitSize(self.target);
        var res = if (dst_bits == host_reg_bits)
            shifted
        else if (dst_bits < host_reg_bits)
            try self.func.appendInst(self.gpa, self.cur_bb, .trunc, dst_sty, .{ .un = .{ .a = shifted } })
        else
            try self.func.appendInst(self.gpa, self.cur_bb, .zext, dst_sty, .{ .un = .{ .a = shifted } });
        if (self.isSignedIntType(val_ty)) {
            if (fbits < dst_bits) {
                const lsh = try self.func.addIconst(self.gpa, self.cur_bb, dst_sty, dst_bits - fbits);
                const up = try self.func.appendInst(self.gpa, self.cur_bb, .shl, dst_sty, .{ .bin = .{ .a = res, .b = lsh } });
                res = try self.func.appendInst(self.gpa, self.cur_bb, .shr_s, dst_sty, .{ .bin = .{ .a = up, .b = lsh } });
            }
        } else {
            res = try self.maskOddIfNeeded(res, val_ty, dst_sty);
        }
        return .{ .scalar = res };
    }

    pub fn lowerPackedStore(self: *LowerCtx, ptr_ref: Air.Inst.Ref, ptr_ty: Type, val_ref: Air.Inst.Ref, val_ty: Type, is_safe: bool) LowerError!void {
        const zcu = self.zcu;
        const info = ptr_ty.ptrInfo(zcu);
        const host_bytes = info.packed_offset.host_size;
        const bit_off = info.packed_offset.bit_offset;
        const is_volatile = ptr_ty.isVolatilePtr(zcu);
        const fbits = val_ty.bitSize(zcu);
        const win = self.packedWindow(host_bytes, bit_off, fbits, is_volatile) orelse return self.fail("packed_store_bits");
        if (!is_safe and !is_volatile) {
            if (val_ref.toInterned()) |val_ip| {
                if (Value.fromInterned(val_ip).isUndef(zcu)) return;
            }
        }
        const host_sty = win.host_sty;
        const host_bits = win.host_bits;
        const raw_val = try self.lowerScalarRef(val_ref);
        var fv = try self.resolveSafeVal(is_safe, raw_val);
        if (self.func.instConst(fv).ty == .ptr) {
            fv = try self.func.appendInst(self.gpa, self.cur_bb, .ptr_to_int, self.ptrIntTy(), .{ .un = .{ .a = fv } });
        }
        const fsty = self.func.instConst(fv).ty;
        if (!fsty.isInt()) return self.fail("packed_store_nonint");
        const host_reg_bits = host_sty.bitSize(self.target);
        const widened = if (fsty == host_sty)
            fv
        else if (fsty.bitSize(self.target) < host_reg_bits)
            try self.func.appendInst(self.gpa, self.cur_bb, .zext, host_sty, .{ .un = .{ .a = fv } })
        else
            try self.func.appendInst(self.gpa, self.cur_bb, .trunc, host_sty, .{ .un = .{ .a = fv } });
        const fmask: u64 = if (fbits == 64) std.math.maxInt(u64) else (@as(u64, 1) << @intCast(fbits)) - 1;
        const masked = if (fbits < host_bits) blk: {
            const mc = try self.func.addIconst(self.gpa, self.cur_bb, host_sty, fmask);
            break :blk try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, host_sty, .{ .bin = .{ .a = widened, .b = mc } });
        } else widened;
        const placed = if (win.local_bit_off == 0) masked else blk: {
            const sh = try self.func.addIconst(self.gpa, self.cur_bb, host_sty, win.local_bit_off);
            break :blk try self.func.appendInst(self.gpa, self.cur_bb, .shl, host_sty, .{ .bin = .{ .a = masked, .b = sh } });
        };

        const align_b = ptr_ty.ptrAlignment(zcu).toByteUnits() orelse 1;
        const win_flags = subFlags(memFlagsForAlign(align_b, is_volatile), win.byte_off);
        const base_ptr_id = try self.lowerScalarRef(ptr_ref);
        const win_ptr_id = try self.emitPtrAddConst(base_ptr_id, win.byte_off);
        const host_mask: u64 = if (host_bits == 64) std.math.maxInt(u64) else (@as(u64, 1) << @intCast(host_bits)) - 1;
        const clear_mask: u64 = (~(fmask << @intCast(win.local_bit_off))) & host_mask;
        const new_host = if (clear_mask == 0) placed else blk: {
            const old = try self.emitLoadHostInt(win_ptr_id, win.win_bytes, win_flags);
            const cm = try self.func.addIconst(self.gpa, self.cur_bb, host_sty, clear_mask);
            const cleared = try self.func.appendInst(self.gpa, self.cur_bb, .bit_and, host_sty, .{ .bin = .{ .a = old, .b = cm } });
            break :blk try self.func.appendInst(self.gpa, self.cur_bb, .bit_or, host_sty, .{ .bin = .{ .a = cleared, .b = placed } });
        };
        try self.emitStoreHostInt(win_ptr_id, win.win_bytes, new_host, win_flags);
    }


    pub fn lowerSwitchBr(self: *LowerCtx, inst: Air.Inst.Index, is_loop_switch: bool) LowerError!void {
        const ip = self.ip;
        const sw = self.air.unwrapSwitch(inst);
        const op_ty = self.air.typeOf(sw.operand, ip);
        const sty = self.mapScalarType(op_ty) orelse return self.fail("switch_ty");
        if (!sty.isInt() or sty.bitSize(self.target) > 64) return self.fail("switch_nonint");
        const raw_init_disc_id = try self.lowerScalarRef(sw.operand);
        const init_disc_id = try self.canonOddIfNeeded(raw_init_disc_id, op_ty, sty);

        const signed = self.isSignedIntType(op_ty);
        const bits = sty.bitSize(self.target);
        var has_signed_range = false;
        if (signed) {
            var chk = sw.iterateCases();
            while (chk.next()) |case| {
                if (case.ranges.len > 0) {
                    has_signed_range = true;
                    break;
                }
            }
        }
        const bias: u64 = if (has_signed_range) (@as(u64, 1) << @intCast(bits - 1)) else 0;

        var disc_id = init_disc_id;
        if (is_loop_switch) {
            const hdr_bb = try self.func.addBlock(self.gpa);
            const disc_param = try self.func.addBlockParam(self.gpa, hdr_bb, sty);
            _ = try self.func.addJmp(self.gpa, self.cur_bb, hdr_bb, &.{init_disc_id});
            try self.loop_switches.put(self.gpa, inst, hdr_bb);
            self.cur_bb = hdr_bb;
            disc_id = try self.canonOddIfNeeded(disc_param, op_ty, sty);
        }
        defer if (is_loop_switch) {
            _ = self.loop_switches.remove(inst);
        };

        const cmp_disc = if (has_signed_range) blk: {
            const bias_c = try self.func.addIconst(self.gpa, self.cur_bb, sty, bias);
            break :blk try self.func.appendInst(self.gpa, self.cur_bb, .bit_xor, sty, .{ .bin = .{ .a = disc_id, .b = bias_c } });
        } else disc_id;

        const default_bb = try self.func.addBlock(self.gpa);
        var case_inputs: std.ArrayListUnmanaged(Func.SwitchCaseInput) = .empty;
        defer case_inputs.deinit(self.gpa);

        const CaseBody = struct { bb: BlockId, body: []const Air.Inst.Index };
        var case_bodies: std.ArrayListUnmanaged(CaseBody) = .empty;
        defer case_bodies.deinit(self.gpa);

        var it = sw.iterateCases();
        while (it.next()) |case| {
            const case_bb = try self.func.addBlock(self.gpa);
            try case_bodies.append(self.gpa, .{ .bb = case_bb, .body = case.body });
            for (case.items) |item_ref| {
                const item_ip = item_ref.toInterned() orelse return self.fail("switch_item_nonconst");
                const v = Value.fromInterned(item_ip);
                const u = (try self.intConstBits(v, op_ty, sty)) ^ bias;
                try case_inputs.append(self.gpa, .{ .lo = u, .hi = u, .target = case_bb });
            }
            for (case.ranges) |r| {
                const lo_ip = r[0].toInterned() orelse return self.fail("switch_range_lo");
                const hi_ip = r[1].toInterned() orelse return self.fail("switch_range_hi");
                const lo = (try self.intConstBits(Value.fromInterned(lo_ip), op_ty, sty)) ^ bias;
                const hi = (try self.intConstBits(Value.fromInterned(hi_ip), op_ty, sty)) ^ bias;
                if (lo > hi) return self.fail("switch_range_inv");
                try case_inputs.append(self.gpa, .{ .lo = lo, .hi = hi, .target = case_bb });
            }
        }
        const else_body = it.elseBody();

        _ = try self.func.addBrTable(self.gpa, self.cur_bb, cmp_disc, default_bb, &.{}, case_inputs.items);

        for (case_bodies.items) |cb| {
            self.cur_bb = cb.bb;
            self.terminated = false;
            try self.lowerBody(cb.body);
            if (!self.terminated) return self.fail("switch_case_unterm");
        }

        self.cur_bb = default_bb;
        self.terminated = false;
        if (else_body.len > 0) {
            try self.lowerBody(else_body);
            if (!self.terminated) return self.fail("switch_else_unterm");
        } else {
            _ = try self.func.appendInst(self.gpa, default_bb, .unreach, .void, .{ .none = {} });
        }
        self.terminated = true;
    }


    // Delegated ABI / call lowering (`lower_air/abi.zig`).
    pub const isAarch64Hfa = abi.isAarch64Hfa;
    pub const isAarch64F128PairHfa = abi.isAarch64F128PairHfa;
    pub const a64FloatHfa = abi.a64FloatHfa;
    pub const a64AutoHfa = abi.a64AutoHfa;
    pub const a64FloatHfaPair = abi.a64FloatHfaPair;
    pub const wideIntVecInfo = abi.wideIntVecInfo;
    pub const isSub32IntScalar = abi.isSub32IntScalar;
    pub const extendDarwinSub32 = abi.extendDarwinSub32;
    pub const a64HfaRetInfo = abi.a64HfaRetInfo;
    pub const sysVRegFieldsOk = abi.sysVRegFieldsOk;
    pub const classifySysVRegAgg = abi.classifySysVRegAgg;
    pub const packSysVRegAgg = abi.packSysVRegAgg;
    pub const unpackSysVRegAggToMem = abi.unpackSysVRegAggToMem;
    pub const isSysVMemoryAgg = abi.isSysVMemoryAgg;
    pub const isWin64MemoryRet = abi.isWin64MemoryRet;
    pub const emitX86LibmUnaryCall = abi.emitX86LibmUnaryCall;
    pub const classifyRetAbi = abi.classifyRetAbi;
    pub const recordZestPtrParamMeta = abi.recordZestPtrParamMeta;
    pub const alignA64GpPair = abi.alignA64GpPair;
    pub const alignA64CallGpPair = abi.alignA64CallGpPair;
    pub const lowerArg = abi.lowerArg;
    pub const allocIncomingStackArg = abi.allocIncomingStackArg;
    pub const lowerRet = abi.lowerRet;
    pub const lowerRetLoad = abi.lowerRetLoad;
    pub const constIntVal = abi.constIntVal;
    pub const tryExtractConstBytes = abi.tryExtractConstBytes;
    pub const isStdEqlBytesCall = abi.isStdEqlBytesCall;
    pub const tryLowerConstEqlBytes = abi.tryLowerConstEqlBytes;
    pub const lowerCall = abi.lowerCall;

    // Delegated constant / aggregate / memory lowering (`lower_air/const_agg.zig`).
    pub const flattenCopyLeaves = const_agg.flattenCopyLeaves;
    pub const tryEmitCopyTypedLeaves = const_agg.tryEmitCopyTypedLeaves;
    pub const emitCopyTyped = const_agg.emitCopyTyped;
    pub const emitCopyBytes = const_agg.emitCopyBytes;
    pub const emitFillConstBytes = const_agg.emitFillConstBytes;
    pub const emitLoadBytesToU64 = const_agg.emitLoadBytesToU64;
    pub const emitStoreU64Bytes = const_agg.emitStoreU64Bytes;
    pub const tryFoldImmutableConstLoad = const_agg.tryFoldImmutableConstLoad;
    pub const tryLowerConstPtrNoFail = const_agg.tryLowerConstPtrNoFail;
    pub const emitLoadVal = const_agg.emitLoadVal;
    pub const emitLoadValOpts = const_agg.emitLoadValOpts;
    pub const emitStoreVal = const_agg.emitStoreVal;
    pub const uniformSplatByte = const_agg.uniformSplatByte;
    pub const storeInternedConstInto = const_agg.storeInternedConstInto;
    pub const lowerInternedConst = const_agg.lowerInternedConst;
    pub const lowerPushConstPtr = const_agg.lowerPushConstPtr;
    pub const lowerSharedPtr = const_agg.lowerSharedPtr;
    pub const lowerConstPtr = const_agg.lowerConstPtr;
    pub const lowerAggFieldVal = const_agg.lowerAggFieldVal;
    pub const lowerAggregateInit = const_agg.lowerAggregateInit;
    pub const emitArraySplatLoop = const_agg.emitArraySplatLoop;
    pub const lowerArraySplatInto = const_agg.lowerArraySplatInto;
    pub const lowerUnionInit = const_agg.lowerUnionInit;
    pub const lowerMemcopy = const_agg.lowerMemcopy;
    pub const lowerMemset = const_agg.lowerMemset;

    // Delegated cast / arithmetic / soft-float lowering (`lower_air/arith.zig`).
    pub const lowerIntCastOrTrunc = arith.lowerIntCastOrTrunc;
    pub const lowerBitCast = arith.lowerBitCast;
    pub const canBitCastMemType = arith.canBitCastMemType;
    pub const lowerArith128 = arith.lowerArith128;
    pub const lowerDivMod = arith.lowerDivMod;
    pub const lowerSafeAddSub = arith.lowerSafeAddSub;
    pub const emitOddUnsignedMulOvf = arith.emitOddUnsignedMulOvf;
    pub const lowerSafeMul = arith.lowerSafeMul;
    pub const lowerVecShift = arith.lowerVecShift;
    pub const lowerShift128 = arith.lowerShift128;
    pub const lowerCmpOptional = arith.lowerCmpOptional;
    pub const lowerCmp128 = arith.lowerCmp128;
    pub const emitMaskF80Hi = arith.emitMaskF80Hi;
    pub const emitA64SoftFloatPairRet = arith.emitA64SoftFloatPairRet;
    pub const emitA64SoftFloatUnLibcall = arith.emitA64SoftFloatUnLibcall;
    pub const emitA64FloatRem = arith.emitA64FloatRem;
    pub const emitA64FloatDivMod = arith.emitA64FloatDivMod;
    pub const emitA64FloatMod = arith.emitA64FloatMod;
    pub const emitA64SoftFloatMod = arith.emitA64SoftFloatMod;
    pub const emitA64FloatFromInt = arith.emitA64FloatFromInt;
    pub const emitA64IntFromFloat = arith.emitA64IntFromFloat;
    pub const emitA64SoftFloatBinLibcall = arith.emitA64SoftFloatBinLibcall;
    pub const emitA64SoftFloatTerLibcall = arith.emitA64SoftFloatTerLibcall;
    pub const emitA64SoftFloatCastLibcall = arith.emitA64SoftFloatCastLibcall;
    pub const emitSoftFloatCmp = arith.emitSoftFloatCmp;
    pub const emitPairMagCmp = arith.emitPairMagCmp;
    pub const decomposeSoftF128 = arith.decomposeSoftF128;
    pub const decomposeSoftF80 = arith.decomposeSoftF80;
    pub const lowerCmpSoftF128 = arith.lowerCmpSoftF128;
    pub const lowerCmpSoftF80 = arith.lowerCmpSoftF80;
    pub const lowerMinMaxSoftFloat = arith.lowerMinMaxSoftFloat;
    pub const lowerCmpSoftF16 = arith.lowerCmpSoftF16;
    pub const emitF16ToF32 = arith.emitF16ToF32;
    pub const emitFloatToF16 = arith.emitFloatToF16;
    pub const emitPairNeg128 = arith.emitPairNeg128;
    pub const emitPairMulU128WithOvf = arith.emitPairMulU128WithOvf;
    pub const lowerPairWithOverflow = arith.lowerPairWithOverflow;
    pub const lowerWithOverflow = arith.lowerWithOverflow;
    pub const lowerSatArith = arith.lowerSatArith;
    pub const vecBoolToBits = arith.vecBoolToBits;
    pub const emitScalarReduceStep = arith.emitScalarReduceStep;
    pub const lowerCmpWideInt = arith.lowerCmpWideInt;
    pub const lowerPairSatArith = arith.lowerPairSatArith;
    pub const lowerShiftAmount = arith.lowerShiftAmount;

    // Delegated inline-asm & accelerator intrinsic lowering (`lower_air/asm_accel.zig`).
    pub const lowerAssembly = asm_accel.lowerAssembly;
    pub const tryLowerGpuIntrinsic = asm_accel.tryLowerGpuIntrinsic;
};

pub fn lowerAirToSsa(
    gpa: Allocator,
    pt: Zcu.PerThread,
    func_index: InternPool.Index,
    air: *const Air,
    target: TargetConfig,
    opts: LowerOptions,
) LowerError!Func {
    const zcu = pt.zcu;
    const ip = &zcu.intern_pool;
    const func_info = zcu.funcInfo(func_index);
    const fn_ty: Type = .fromInterned(func_info.ty);
    const fn_info = zcu.typeToFunc(fn_ty) orelse return error.Unsupported;
    const is_spirv_kernel = opts.is_spirv_kernel;
    const is_aarch64 = zcu.getTarget().cpu.arch == .aarch64;
    if (is_spirv_kernel) {
        const tgt = zcu.getTarget();
        if (opts.any_error_tracing or
            fn_info.is_var_args or
            fn_info.cc != .spirv_kernel or
            tgt.cpu.arch != .spirv64 or
            tgt.os.tag != .vulkan)
        {
            if (opts.why_out) |w| w.* = "spirv_kernel_cfg";
            return error.Unsupported;
        }
    }
    if (is_aarch64 and opts.any_error_tracing) {
        if (opts.why_out) |w| w.* = "a64_err_trace";
        return error.Unsupported;
    }
    const is_sysv_cc = fn_info.cc == .x86_64_sysv and !opts.any_error_tracing and !is_aarch64 and !is_spirv_kernel;
    const is_win64_cc = fn_info.cc == .x86_64_win and !opts.any_error_tracing and !is_aarch64 and !is_spirv_kernel;
    const is_aapcs64_cc = (fn_info.cc == .aarch64_aapcs or fn_info.cc == .aarch64_aapcs_darwin) and !opts.any_error_tracing and is_aarch64 and !is_spirv_kernel;
    if (fn_info.is_var_args or (!is_spirv_kernel and fn_info.cc != .auto and !is_sysv_cc and !is_win64_cc and !is_aapcs64_cc)) {
        if (opts.why_out) |w| w.* = "fn_cc";
        return error.Unsupported;
    }

    const owner_nav = func_info.owner_nav;
    const owner_nav_obj = ip.getNav(owner_nav);
    const fqn = owner_nav_obj.fqn.toSlice(ip);
    var out = Func.init(fqn, target);
    errdefer out.deinit(gpa);
    out.abi_cc = if (is_sysv_cc) .sysv else if (is_win64_cc) .win64 else if (is_aapcs64_cc) .aapcs64 else .auto;

    const is_extern = (owner_nav_obj.getExtern(ip) != null) or
        (if (owner_nav_obj.resolved) |r| r.is_extern_decl else false);
    const owner_file = zcu.fileByIndex(zcu.navFileScopeIndex(owner_nav));
    out.zest_verified = owner_file.isZest() and
        !is_extern and
        !zcu.failed_analysis.contains(.wrap(.{ .func = func_index }));

    const entry_bb = try out.addBlock(gpa);
    const vals = try gpa.alloc(LoweredVal, air.instructions.len);
    @memset(vals, .none);

    // One-pass AIR consumer scan: mark `.load` instructions consumed by `.array_to_vector`
    // or `.bit_cast` so aggregate array loads (`[4]u8`, `[16]u8`, `[8]u16`, `[4]u32`, ...)
    // copy via wide `.i32`/`.i64`/`.v128`/`.v256` chunks matching their consumer width.
    const prefer_wide_load = gpa.alloc(bool, air.instructions.len) catch |err| {
        gpa.free(vals);
        return err;
    };
    @memset(prefer_wide_load, false);
    {
        const all_tags = air.instructions.items(.tag);
        const all_datas = air.instructions.items(.data);
        for (all_tags, all_datas) |t, d| {
            if (t == .array_to_vector or t == .bit_cast) {
                if (d.ty_op.operand.toIndex()) |op_idx| {
                    const oi: usize = @intFromEnum(op_idx);
                    if (all_tags[oi] == .load) {
                        prefer_wide_load[oi] = true;
                    }
                }
            }
        }
    }

    const owner_mod = owner_file.mod;
    out.calls_returns_twice = zest_inline.bodyCallsReturnsTwice(ip, air, air.getMainBody());
    const allow_self_tre: bool = tre_blk: {
        if (is_spirv_kernel or opts.any_error_tracing or out.calls_returns_twice) break :tre_blk false;
        const linkage = zcu.zest_inline_cache.getExportLinkage(zcu.comp.io, owner_nav);
        if (linkage == .weak) break :tre_blk false;
        if (fn_info.cc != .auto) {
            if (zcu.comp.config.incremental or zcu.zest_inline_cache.saw_partial_flush.load(.acquire)) {
                break :tre_blk false;
            }
            if (linkage == .strong) {
                const is_interposable = (owner_mod != null and owner_mod.?.pic) or
                    zcu.comp.config.rdynamic or
                    (zcu.comp.config.output_mode == .Lib and zcu.comp.config.link_mode == .dynamic);
                if (is_interposable) break :tre_blk false;
            }
        }
        break :tre_blk true;
    };
    const ret_ty: Type = .fromInterned(fn_info.return_type);
    var ctx: LowerCtx = .{
        .gpa = gpa,
        .pt = pt,
        .zcu = zcu,
        .ip = ip,
        .air = air,
        .func = &out,
        .target = target,
        .any_error_tracing = opts.any_error_tracing,
        .has_avx2 = opts.has_avx2,
        .is_spirv_kernel = is_spirv_kernel,
        .is_darwin_aapcs64 = fn_info.cc == .aarch64_aapcs_darwin,
        .is_safe_mode = if (owner_mod) |m| (m.optimize_mode == .debug or m.optimize_mode == .safe) else true,
        .owner_nav = owner_nav,
        .allow_self_tre = allow_self_tre,
        .why_out = opts.why_out,
        .vals = vals,
        .prefer_wide_load = prefer_wide_load,
        .fn_ret_ty = ret_ty,
        .fn_ret_abi = .none,
        .arg_gp_left = if (is_sysv_cc) 6 else if (is_win64_cc) 4 else if (opts.any_error_tracing) 7 else 8,
        .arg_fp_left = if (is_win64_cc) 4 else 8,
        // Win64 incoming stack args start above the caller's 32-byte home/shadow space (`[rbp + 48]`).
        .arg_stack_off = if (is_win64_cc) 32 else 0,
        .cur_bb = entry_bb,
    };
    defer ctx.deinit();

    const fn_abi_kind: abi.AbiKind = if (is_sysv_cc)
        .sysv_c
    else if (is_win64_cc)
        .win64_c
    else if (is_aapcs64_cc)
        .aapcs64_c
    else
        .auto;
    const ret_abi = ctx.classifyRetAbi(ret_ty, fn_abi_kind) orelse return ctx.fail("fn_ret_abi");
    if (is_spirv_kernel and ret_abi != .none) return ctx.fail("spirv_kernel_ret");
    // On AAPCS64 (Linux and Darwin), `.gp_agg` (x0), `.gp_pair` (x0:x1 for i128/non-HFA 9..16B),
    // and `.sret` (x8 for >16B non-HFA) match Zig `.auto` verbatim.
    // On x86_64 SysV C ABI, <=16B register aggregates return in `%rax` (`.gp_agg`),
    // `%rax:%rdx` (`.gp_pair`), or SSE/mixed registers (`xmm0`, `xmm0:xmm1`, `rax:xmm0`,
    // `xmm0:rax` via `.sysv_sse_agg`).
    const sysv_ret_agg_ok = is_sysv_cc and (ret_abi == .gp_agg or ret_abi == .gp_pair or ret_abi == .sysv_sse_agg) and ctx.classifySysVRegAgg(ret_ty, .ret) != null;
    const sysv_ret_sret_ok = is_sysv_cc and ret_abi == .sret and ctx.isSysVMemoryAgg(ret_ty, .ret);
    const win64_ret_sret_ok = is_win64_cc and ret_abi == .sret and ctx.isWin64MemoryRet(ret_ty);
    if ((is_sysv_cc or is_win64_cc) and ret_abi != .none and ret_abi != .scalar and !sysv_ret_agg_ok and !sysv_ret_sret_ok and !win64_ret_sret_ok) return ctx.fail("c_ret_abi");
    ctx.fn_ret_abi = ret_abi;

    switch (ret_abi) {
        .none => {},
        .scalar => {
            const ret_sty: ScalarType = if (ctx.isA64F16(ret_ty) or ctx.isA64F128(ret_ty))
                .v128
            else if (ctx.is_darwin_aapcs64 and ctx.isSub32IntScalar(ret_ty))
                .i32
            else
                ctx.mapScalarType(ret_ty) orelse return ctx.fail("fn_ret_scalar");
            if (ret_sty != .void) try out.addRetType(gpa, ret_sty);
        },
        .slice => {
            try out.addRetType(gpa, .ptr);
            try out.addRetType(gpa, target.ptrIntType());
        },
        .gp_agg => {
            const reg_sty = LowerCtx.intTyForBytes(ret_ty.abiSize(zcu)) orelse return ctx.fail("fn_ret_gp_agg");
            try out.addRetType(gpa, reg_sty);
        },
        .gp_pair => {
            try out.addRetType(gpa, .i64);
            try out.addRetType(gpa, .i64);
        },
        .fp_single => {
            const hs = ctx.a64HfaRetInfo(ret_ty, is_aapcs64_cc) orelse return ctx.fail("fn_ret_fp_single");
            try out.addRetType(gpa, hs.sty);
        },
        .fp_pair => {
            const hp = ctx.a64HfaRetInfo(ret_ty, is_aapcs64_cc) orelse return ctx.fail("fn_ret_fp_pair");
            try out.addRetType(gpa, hp.sty);
            try out.addRetType(gpa, hp.sty);
        },
        .sysv_sse_agg => {
            const cls = ctx.classifySysVRegAgg(ret_ty, .ret) orelse return ctx.fail("fn_ret_sysv_sse");
            const abi_sz = ret_ty.abiSize(zcu);
            const lo_sty = cls.loScalarType(abi_sz) orelse return ctx.fail("fn_ret_sysv_sse");
            try out.addRetType(gpa, lo_sty);
            if (cls.hi != null) {
                const hi_sty = cls.hiScalarType(abi_sz) orelse return ctx.fail("fn_ret_sysv_sse");
                try out.addRetType(gpa, hi_sty);
            }
        },
        .sret => {
            // Hidden sret pointer is passed in:
            // - x86_64: `param_gpr[0]` (`rax`/`rdi`) and returned in `rax`.
            // - AArch64: `x8` (does NOT consume `x0..x7`, returns void).
            ctx.sret_ptr = try out.addBlockParam(gpa, entry_bb, .ptr);
            if (is_aarch64) {
                out.a64_sret = true;
            } else {
                ctx.arg_gp_left -= 1;
                if (is_win64_cc) ctx.win64_arg_slot += 1;
                try out.addRetType(gpa, .ptr);
            }
            if (out.zest_verified) {
                const pidx = out.instConst(ctx.sret_ptr).data.param_index;
                if (pidx < 64) {
                    out.param_mut_noalias_mask |= @as(u64, 1) << @intCast(pidx);
                }
                if (pidx < out.param_deref.len) {
                    const abi_sz = ret_ty.abiSize(zcu);
                    const align_bytes = ret_ty.abiAlignment(zcu).toByteUnits() orelse 1;
                    if (abi_sz > 0 and align_bytes > 0 and std.math.isPowerOfTwo(align_bytes)) {
                        const shift: u5 = @intCast(@min(@ctz(align_bytes), 15));
                        out.param_deref[pidx] = .{
                            .bytes = @intCast(@min(abi_sz, std.math.maxInt(u28))),
                            .align_log2 = @intCast(shift),
                        };
                    }
                }
            }
        },
    }

    try ctx.lowerBody(air.getMainBody());
    if (!ctx.terminated) return ctx.fail("fn_unterm");

    return out;
}
