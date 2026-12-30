//! External Accelerator Plugin Seam (`ZACC` / `ZACR` ABI v1).
//!
//! ## Why this exists
//! Public Zest ships a zero-LLVM CPU compiler (`x86_64` + `aarch64`) with zero
//! proprietary GPU backend code linked into the `zest` binary. GPU and accelerator
//! compilation (NVIDIA PTX, AMD AMDGCN, Apple Metal MSL, Vulkan SPIR-V, TPU) plugs
//! in strictly across a versioned, process-isolated binary wire protocol spoken by
//! an external `zest-accel` executable (`zest-accel compile --abi=1`).
//!
//! This keeps the open-core compiler binary small, auditable, and decoupled from
//! vendor/client-specific accelerator codegens while allowing `zest-accel` plugins
//! to be distributed and updated independently without rebuilding `zest`.
//!
//! ## Wire Format (Canonical Little-Endian, Zero Padding)
//!
//! ### Request Envelope (`ZACC` v1)
//! ```text
//! Fixed Header (32 bytes):
//!   [0..4]   magic:           [4]u8 = "ZACC"
//!   [4..6]   version:         u16   = 1
//!   [6]      target_kind:     u8    (TargetKind: 0=ptx, 1=amdgcn, 2=msl, 3=spirv, 4=tpu)
//!   [7]      reserved:        u8    = 0
//!   [8..10]  flags:           u16   (RequestFlags bitfield; reserved bits must be 0)
//!   [10..12] entry_name_len:  u16   (<= MAX_NAME_BYTES)
//!   [12..14] target_arch_len: u16   (<= MAX_NAME_BYTES)
//!   [14..16] header_pad:      u16   = 0
//!   [16..28] workgroup_size:  [3]u32 (x, y, z)
//!   [28..32] push_const_size: u32
//!
//! Variable Header:
//!   entry_name:               [entry_name_len]u8
//!   target_arch:              [target_arch_len]u8
//!
//! Flat-SoA ZestSSA Function Section:
//!   func_payload_len:         u32
//!   func_payload:             [func_payload_len]u8
//!     func_name_len:          u16, func_name: [func_name_len]u8
//!     ptr_bits:               u8 (32 | 64)
//!     endian:                 u8 (0=little, 1=big)
//!     abi_cc:                 u8 (ir.AbiCc)
//!     func_flags:             u8 (bit0=zest_verified, bit1=a64_sret)
//!     param_const_ro_mask:    u64
//!     param_mut_noalias_mask: u64
//!     param_deref:            [16]u32 (low 28 bits = bytes, high 4 bits = align_log2)
//!     param_slice_len:        [16]u8
//!     call_stack_bytes:       u32
//!     call_stack_align:       u16 (non-zero power of two)
//!     ret_type_count:         u32, ret_types: [ret_type_count]u8
//!     stack_slot_count:       u32, stack_slots: (size: u32, align: u16, flags: u8) * N
//!     gpu_shared_slot_count:  u32, gpu_shared_slots: (elem_ty: u8, len: u32, align: u16) * N
//!     uav_count:              u32, uavs: (val: u32, orig_ty: u32) * N
//!     lazy_sym_count:         u32, lazy_syms: (kind: u8, ty: u32) * N
//!     extern_sym_count:       u32, extern_syms: (len: u16, bytes: [len]u8) * N
//!     block_count:            u32
//!       block_param_counts:   [block_count]u32
//!       block_inst_counts:    [block_count]u32
//!       block_params_flat:    [sum(block_param_counts)]u32
//!       block_insts_flat:     [sum(block_inst_counts)]u32
//!     const_count:            u32
//!       const_pool:           [const_count]u64
//!     extra_count:            u32
//!       extra:                [extra_count]u32
//!     inst_count:             u32
//!       inst_ops:             [inst_count]u8
//!       inst_tys:             [inst_count]u8
//!       inst_blocks:          [inst_count]u32
//!       inst_payloads:        opcode-dispatched canonical little-endian fields
//! ```
//!
//! ### Response Envelope (`ZACR` v1)
//! ```text
//! Fixed Header (16 bytes):
//!   [0..4]   magic:           [4]u8 = "ZACR"
//!   [4..6]   version:         u16   = 1
//!   [6]      status:          u8    (Status: 0=ok, 1=unsupported, 2=invalid_ir,
//!                                    3=license_required, 4=internal_error)
//!   [7]      reserved:        u8    = 0
//!   [8..12]  artifact_len:    u32   (16 + artifact_len + diag_len <= MAX_RESPONSE_BYTES)
//!   [12..16] diag_len:        u32   (<= MAX_DIAG_BYTES)
//!
//! Payload:
//!   artifact_bytes:           [artifact_len]u8
//!   diag_msg:                 [diag_len]u8
//! ```
//!
//! Every decoder bounds-checks every count, offset, enum discriminant, symbol/slot/
//! block/instruction reference, and total byte length before allocating or indexing
//! so corrupt or hostile frames fail cleanly with zero UB, zero leaks, and zero panics.

const std = @import("std");
const builtin = @import("builtin");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;

const ir = @import("ir.zig");

/// Wire protocol ABI version negotiated via `zest-accel compile --abi=1`.
pub const ABI_VERSION: u16 = 1;
/// Request envelope magic bytes.
pub const REQUEST_MAGIC: [4]u8 = "ZACC".*;
/// Response envelope magic bytes.
pub const RESPONSE_MAGIC: [4]u8 = "ZACR".*;
/// Fixed request header length in bytes.
pub const REQUEST_HEADER_SIZE: usize = 32;
/// Fixed response header length in bytes.
pub const RESPONSE_HEADER_SIZE: usize = 16;

/// Hard caps preventing corrupt or malicious envelopes from exhausting host memory.
pub const MAX_REQUEST_BYTES: usize = 64 * 1024 * 1024;
pub const MAX_RESPONSE_BYTES: usize = 64 * 1024 * 1024;
pub const MAX_DIAG_BYTES: usize = 256 * 1024;
pub const MAX_STDERR_BYTES: usize = 256 * 1024;
pub const MAX_NAME_BYTES: usize = 4096;
pub const MAX_BLOCKS: usize = 1 << 20;
pub const MAX_INSTS: usize = 1 << 22;
pub const MAX_EXTRA: usize = 1 << 23;
pub const MAX_CONSTS: usize = 1 << 20;
pub const MAX_SLOTS: usize = 1 << 16;
pub const MAX_SYMS: usize = 1 << 16;
pub const MAX_RET_TYPES: usize = 256;

/// Canonical user-facing message emitted when no `zest-accel` plugin binary is installed.
pub const NOT_INSTALLED_MSG: []const u8 =
    "GPU/accelerator compilation requires the 'zest-accel' plugin (not found). Set ZEST_ACCEL_BIN or install zest-accel.";

/// Default plugin executable basename on the current host OS.
pub const PLUGIN_EXE_NAME: []const u8 = if (builtin.os.tag == .windows) "zest-accel.exe" else "zest-accel";

/// Accelerator backend target requested from `zest-accel`.
pub const TargetKind = enum(u8) {
    ptx = 0,
    amdgcn = 1,
    msl = 2,
    spirv = 3,
    tpu = 4,

    /// Safely decodes an untrusted `ZACC` v1 header byte into a `TargetKind`,
    /// returning `null` for out-of-range discriminants instead of invoking enum UB.
    pub fn fromByte(b: u8) ?TargetKind {
        return switch (b) {
            0 => .ptx,
            1 => .amdgcn,
            2 => .msl,
            3 => .spirv,
            4 => .tpu,
            else => null,
        };
    }

    /// Parses a lowercase `ZEST_ACCEL_TARGET` name (`ptx`, `amdgcn`, `msl`, `spirv`,
    /// `tpu`) into a `TargetKind`, returning `null` on unknown target strings.
    pub fn parseName(name: []const u8) ?TargetKind {
        if (std.mem.eql(u8, name, "ptx")) return .ptx;
        if (std.mem.eql(u8, name, "amdgcn")) return .amdgcn;
        if (std.mem.eql(u8, name, "msl")) return .msl;
        if (std.mem.eql(u8, name, "spirv")) return .spirv;
        if (std.mem.eql(u8, name, "tpu")) return .tpu;
        return null;
    }

    /// Returns the human-readable env-flag label used in linker/compiler diagnostics
    /// when reporting errors for a requested accelerator target.
    pub fn envFlagLabel(self: TargetKind) []const u8 {
        return switch (self) {
            .ptx => "ZEST_SSA_PTX=1",
            .amdgcn => "ZEST_SSA_AMDGCN=1",
            .msl => "ZEST_SSA_MSL=1",
            .spirv => "ZEST_SSA_SPIRV=1",
            .tpu => "ZEST_SSA_TPU=1",
        };
    }
};

/// Bitfield of optional compilation modifiers carried in the `ZACC` v1 header.
/// Reserved bits must be zero on the wire.
pub const RequestFlags = packed struct(u16) {
    trace_waves: bool = false,
    fast_math: bool = false,
    debug_info: bool = false,
    _reserved: u13 = 0,
};

/// Structured completion status returned by `zest-accel` inside `ZACR` v1.
pub const Status = enum(u8) {
    ok = 0,
    unsupported = 1,
    invalid_ir = 2,
    license_required = 3,
    internal_error = 4,

    /// Safely decodes an untrusted `ZACR` v1 status byte into a `Status`,
    /// returning `null` for unknown discriminants instead of invoking enum UB.
    pub fn fromByte(b: u8) ?Status {
        return switch (b) {
            0 => .ok,
            1 => .unsupported,
            2 => .invalid_ir,
            3 => .license_required,
            4 => .internal_error,
            else => null,
        };
    }
};

/// Result of inspecting environment variables for an accelerator compilation request.
pub const EnvSelection = union(enum) {
    none,
    selected: TargetKind,
    conflict,
    invalid_target,
};

/// Parses accelerator target selection from `environ_map`.
///
/// Accepts either `ZEST_ACCEL_TARGET={ptx,amdgcn,msl,spirv,tpu}` or one of the
/// single-target flags `ZEST_SSA_{PTX,AMDGCN,MSL,SPIRV,TPU}=1`. Returns `.conflict`
/// if more than one target is requested simultaneously.
pub fn selectTargetFromEnv(environ_map: *const std.process.Environ.Map) EnvSelection {
    var chosen: ?TargetKind = null;
    var count: u8 = 0;

    if (environ_map.get("ZEST_ACCEL_TARGET")) |raw| {
        if (raw.len > 0) {
            chosen = TargetKind.parseName(raw) orelse return .invalid_target;
            count += 1;
        }
    }

    const flag_pairs = [_]struct { key: []const u8, kind: TargetKind }{
        .{ .key = "ZEST_SSA_PTX", .kind = .ptx },
        .{ .key = "ZEST_SSA_AMDGCN", .kind = .amdgcn },
        .{ .key = "ZEST_SSA_MSL", .kind = .msl },
        .{ .key = "ZEST_SSA_SPIRV", .kind = .spirv },
        .{ .key = "ZEST_SSA_TPU", .kind = .tpu },
    };
    for (flag_pairs) |fp| {
        if (environ_map.get(fp.key)) |v| {
            if (std.mem.eql(u8, v, "1")) {
                if (chosen != null and chosen.? != fp.kind) return .conflict;
                if (chosen == null) {
                    chosen = fp.kind;
                    count += 1;
                }
            }
        }
    }

    if (count == 0) return .none;
    if (count > 1) return .conflict;
    return .{ .selected = chosen.? };
}

/// Borrowed input payload for `encodeRequest` / `AccelSeam.compileKernel`.
pub const Request = struct {
    target_kind: TargetKind,
    flags: RequestFlags = .{},
    entry_name: []const u8,
    target_arch: []const u8 = "",
    workgroup_size: [3]u32 = .{ 1, 1, 1 },
    push_const_size: u32 = 0,
    func: *const ir.Func,
};

/// Owned request decoded from a `ZACC` v1 byte buffer.
///
/// Owns all heap-allocated strings (`entry_name`, `target_arch`, `func_name`, and
/// `extern_sym_storage` backing `func.extern_syms`) alongside `func` itself.
pub const DecodedRequest = struct {
    target_kind: TargetKind,
    flags: RequestFlags,
    entry_name: []u8,
    target_arch: []u8,
    workgroup_size: [3]u32,
    push_const_size: u32,
    func_name: []u8,
    /// Backing null-terminated allocations referenced by `func.extern_syms.items`.
    extern_sym_storage: [][:0]u8,
    func: ir.Func,

    /// Releases all owned string buffers, `extern_sym_storage`, and `func` storage
    /// using `gpa`, then invalidates `self` to catch accidental use-after-free.
    pub fn deinit(self: *DecodedRequest, gpa: Allocator) void {
        gpa.free(self.entry_name);
        gpa.free(self.target_arch);
        gpa.free(self.func_name);
        for (self.extern_sym_storage) |s| gpa.free(s);
        gpa.free(self.extern_sym_storage);
        self.func.deinit(gpa);
        self.* = undefined;
    }
};

/// Borrowed input payload for `encodeResponse`.
pub const Response = struct {
    status: Status,
    artifact_bytes: []const u8 = &.{},
    diag_msg: []const u8 = &.{},
};

/// Owned response decoded from a `ZACR` v1 byte buffer.
pub const DecodedResponse = struct {
    status: Status,
    artifact_bytes: []u8,
    diag_msg: []u8,

    /// Releases `artifact_bytes` and `diag_msg` with `gpa` and poisons `self`
    /// to prevent accidental double-free or use-after-free.
    pub fn deinit(self: *DecodedResponse, gpa: Allocator) void {
        gpa.free(self.artifact_bytes);
        gpa.free(self.diag_msg);
        self.* = undefined;
    }
};

/// Subprocess pipe capture caps passed to `AccelSeam.compileKernelWithBinaryLimits`.
pub const PipeLimits = struct {
    max_response_bytes: usize = MAX_RESPONSE_BYTES,
    max_stderr_bytes: usize = MAX_STDERR_BYTES,
};

/// Errors produced during `ZACC` / `ZACR` wire encoding and decoding.
pub const WireError = error{
    InvalidMagic,
    UnsupportedVersion,
    InvalidHeader,
    InvalidTargetKind,
    InvalidStatus,
    TruncatedPayload,
    TrailingBytes,
    PayloadTooLarge,
    InvalidIrPayload,
} || Allocator.Error;

/// Errors produced by `AccelSeam.compileKernel` and `compileKernelWithBinary`.
pub const CompileError = error{
    AccelPluginNotInstalled,
    AccelUnsupported,
    AccelInvalidIr,
    AccelLicenseRequired,
    AccelInternalError,
    AccelProcessFailed,
    ResponseTooLarge,
} || WireError;

// ============================================================================
// Wire Writers & Readers (Canonical Little-Endian, Bounds-Checked)
// ============================================================================

const BufWriter = struct {
    gpa: Allocator,
    buf: *std.ArrayListUnmanaged(u8),

    fn writeByte(self: *BufWriter, b: u8) Allocator.Error!void {
        try self.buf.append(self.gpa, b);
    }

    fn writeBytes(self: *BufWriter, bytes: []const u8) Allocator.Error!void {
        try self.buf.appendSlice(self.gpa, bytes);
    }

    fn writeInt(self: *BufWriter, comptime T: type, val: T) Allocator.Error!void {
        var tmp: [@sizeOf(T)]u8 = undefined;
        std.mem.writeInt(T, &tmp, val, .little);
        try self.buf.appendSlice(self.gpa, &tmp);
    }
};

const BufReader = struct {
    bytes: []const u8,
    pos: usize = 0,

    fn remaining(self: *const BufReader) usize {
        assert(self.pos <= self.bytes.len);
        return self.bytes.len - self.pos;
    }

    fn readBytes(self: *BufReader, n: usize) error{TruncatedPayload}![]const u8 {
        if (n > self.remaining()) return error.TruncatedPayload;
        const slice = self.bytes[self.pos..][0..n];
        self.pos += n;
        return slice;
    }

    fn readByte(self: *BufReader) error{TruncatedPayload}!u8 {
        const s = try self.readBytes(1);
        return s[0];
    }

    fn readInt(self: *BufReader, comptime T: type) error{TruncatedPayload}!T {
        const s = try self.readBytes(@sizeOf(T));
        return std.mem.readInt(T, s[0..@sizeOf(T)], .little);
    }
};

fn decodeEnum(comptime E: type, raw: u8) error{InvalidIrPayload}!E {
    const count = @typeInfo(E).@"enum".field_names.len;
    if (raw >= count) return error.InvalidIrPayload;
    return @fromBackingInt(@as(@typeInfo(E).@"enum".tag_type, @intCast(raw)));
}

/// Decodes a 16-bit wire `MemFlags` word without `@bitCast`ing untrusted bits into
/// closed enum `ir.AddrSpace` (preventing UB on discriminants 5..7 or non-zero `_pad`).
fn decodeMemFlags(raw: u16) error{InvalidIrPayload}!ir.MemFlags {
    if ((raw >> 9) != 0) return error.InvalidIrPayload;
    const addr_space = try decodeEnum(ir.AddrSpace, @as(u8, @intCast((raw >> 6) & 0x7)));
    return .{
        .is_volatile = (raw & 0x01) != 0,
        .is_atomic = (raw & 0x02) != 0,
        .align_log2 = @truncate(raw >> 2),
        .addr_space = addr_space,
        ._pad = 0,
    };
}

// ============================================================================
// ZACC v1 Request Serialization / Deserialization
// ============================================================================

/// Encodes `req` into a self-contained canonical little-endian `ZACC` v1 envelope.
///
/// Caller owns the returned slice and must free it with `gpa`.
pub fn encodeRequest(gpa: Allocator, req: *const Request) WireError![]u8 {
    if (req.entry_name.len > MAX_NAME_BYTES or req.target_arch.len > MAX_NAME_BYTES) {
        return error.PayloadTooLarge;
    }
    if (req.flags._reserved != 0) return error.InvalidHeader;

    var func_buf: std.ArrayListUnmanaged(u8) = .empty;
    defer func_buf.deinit(gpa);
    try encodeFuncInto(gpa, &func_buf, req.func);
    if (func_buf.items.len > std.math.maxInt(u32)) return error.PayloadTooLarge;

    const total_len = std.math.add(
        usize,
        REQUEST_HEADER_SIZE + 4,
        std.math.add(
            usize,
            req.entry_name.len + req.target_arch.len,
            func_buf.items.len,
        ) catch return error.PayloadTooLarge,
    ) catch return error.PayloadTooLarge;
    if (total_len > MAX_REQUEST_BYTES) return error.PayloadTooLarge;

    var out: std.ArrayListUnmanaged(u8) = .empty;
    errdefer out.deinit(gpa);
    try out.ensureTotalCapacity(gpa, total_len);

    var w: BufWriter = .{ .gpa = gpa, .buf = &out };
    try w.writeBytes(&REQUEST_MAGIC);
    try w.writeInt(u16, ABI_VERSION);
    try w.writeByte(@backingInt(req.target_kind));
    try w.writeByte(0); // reserved
    try w.writeInt(u16, @bitCast(req.flags));
    try w.writeInt(u16, @intCast(req.entry_name.len));
    try w.writeInt(u16, @intCast(req.target_arch.len));
    try w.writeInt(u16, 0); // header_pad
    try w.writeInt(u32, req.workgroup_size[0]);
    try w.writeInt(u32, req.workgroup_size[1]);
    try w.writeInt(u32, req.workgroup_size[2]);
    try w.writeInt(u32, req.push_const_size);
    assert(out.items.len == REQUEST_HEADER_SIZE);

    try w.writeBytes(req.entry_name);
    try w.writeBytes(req.target_arch);
    try w.writeInt(u32, @intCast(func_buf.items.len));
    try w.writeBytes(func_buf.items);
    assert(out.items.len == total_len);

    return out.toOwnedSlice(gpa);
}

/// Decodes and strictly validates a `ZACC` v1 request envelope.
///
/// Rejects malformed magic, unsupported ABI versions, non-zero reserved bytes,
/// oversized lengths, truncated buffers, trailing garbage, invalid IR enums, and
/// out-of-bounds IR references.
pub fn decodeRequest(gpa: Allocator, bytes: []const u8) WireError!DecodedRequest {
    if (bytes.len > MAX_REQUEST_BYTES) return error.PayloadTooLarge;
    if (bytes.len < REQUEST_HEADER_SIZE) return error.TruncatedPayload;

    var r: BufReader = .{ .bytes = bytes };
    const magic = try r.readBytes(4);
    if (!std.mem.eql(u8, magic, &REQUEST_MAGIC)) return error.InvalidMagic;

    const version = try r.readInt(u16);
    if (version != ABI_VERSION) return error.UnsupportedVersion;

    const target_kind = TargetKind.fromByte(try r.readByte()) orelse return error.InvalidTargetKind;
    const reserved = try r.readByte();
    if (reserved != 0) return error.InvalidHeader;

    const flags: RequestFlags = @bitCast(try r.readInt(u16));
    if (flags._reserved != 0) return error.InvalidHeader;

    const entry_name_len = try r.readInt(u16);
    const target_arch_len = try r.readInt(u16);
    const header_pad = try r.readInt(u16);
    if (header_pad != 0) return error.InvalidHeader;
    if (entry_name_len > MAX_NAME_BYTES or target_arch_len > MAX_NAME_BYTES) {
        return error.PayloadTooLarge;
    }

    const wg_x = try r.readInt(u32);
    const wg_y = try r.readInt(u32);
    const wg_z = try r.readInt(u32);
    const push_const_size = try r.readInt(u32);

    const entry_name_slice = try r.readBytes(entry_name_len);
    const target_arch_slice = try r.readBytes(target_arch_len);
    const func_payload_len = try r.readInt(u32);
    if (func_payload_len > MAX_REQUEST_BYTES) return error.PayloadTooLarge;
    const func_payload = try r.readBytes(func_payload_len);
    if (r.remaining() != 0) return error.TrailingBytes;

    const entry_name = try gpa.dupe(u8, entry_name_slice);
    errdefer gpa.free(entry_name);
    const target_arch = try gpa.dupe(u8, target_arch_slice);
    errdefer gpa.free(target_arch);

    var decoded_fn = try decodeFunc(gpa, func_payload);
    errdefer {
        gpa.free(decoded_fn.name);
        for (decoded_fn.extern_sym_storage) |s| gpa.free(s);
        gpa.free(decoded_fn.extern_sym_storage);
        decoded_fn.func.deinit(gpa);
    }

    return .{
        .target_kind = target_kind,
        .flags = flags,
        .entry_name = entry_name,
        .target_arch = target_arch,
        .workgroup_size = .{ wg_x, wg_y, wg_z },
        .push_const_size = push_const_size,
        .func_name = decoded_fn.name,
        .extern_sym_storage = decoded_fn.extern_sym_storage,
        .func = decoded_fn.func,
    };
}

// ============================================================================
// ZACR v1 Response Serialization / Deserialization
// ============================================================================

/// Encodes `resp` into a canonical little-endian `ZACR` v1 response envelope.
///
/// Caller owns the returned slice and must free it with `gpa`.
pub fn encodeResponse(gpa: Allocator, resp: *const Response) WireError![]u8 {
    if (resp.artifact_bytes.len > MAX_RESPONSE_BYTES or resp.diag_msg.len > MAX_DIAG_BYTES) {
        return error.PayloadTooLarge;
    }
    const payload_len = std.math.add(usize, resp.artifact_bytes.len, resp.diag_msg.len) catch {
        return error.PayloadTooLarge;
    };
    const total_len = std.math.add(usize, RESPONSE_HEADER_SIZE, payload_len) catch {
        return error.PayloadTooLarge;
    };
    if (total_len > MAX_RESPONSE_BYTES) return error.PayloadTooLarge;

    var out: std.ArrayListUnmanaged(u8) = .empty;
    errdefer out.deinit(gpa);
    try out.ensureTotalCapacity(gpa, total_len);

    var w: BufWriter = .{ .gpa = gpa, .buf = &out };
    try w.writeBytes(&RESPONSE_MAGIC);
    try w.writeInt(u16, ABI_VERSION);
    try w.writeByte(@backingInt(resp.status));
    try w.writeByte(0); // reserved
    try w.writeInt(u32, @intCast(resp.artifact_bytes.len));
    try w.writeInt(u32, @intCast(resp.diag_msg.len));
    assert(out.items.len == RESPONSE_HEADER_SIZE);

    try w.writeBytes(resp.artifact_bytes);
    try w.writeBytes(resp.diag_msg);
    assert(out.items.len == total_len);

    return out.toOwnedSlice(gpa);
}

/// Decodes and strictly validates a `ZACR` v1 response envelope.
pub fn decodeResponse(gpa: Allocator, bytes: []const u8) WireError!DecodedResponse {
    if (bytes.len > MAX_RESPONSE_BYTES) return error.PayloadTooLarge;
    if (bytes.len < RESPONSE_HEADER_SIZE) return error.TruncatedPayload;

    var r: BufReader = .{ .bytes = bytes };
    const magic = try r.readBytes(4);
    if (!std.mem.eql(u8, magic, &RESPONSE_MAGIC)) return error.InvalidMagic;

    const version = try r.readInt(u16);
    if (version != ABI_VERSION) return error.UnsupportedVersion;

    const status = Status.fromByte(try r.readByte()) orelse return error.InvalidStatus;
    const reserved = try r.readByte();
    if (reserved != 0) return error.InvalidHeader;

    const artifact_len = try r.readInt(u32);
    const diag_len = try r.readInt(u32);
    if (artifact_len > MAX_RESPONSE_BYTES or diag_len > MAX_DIAG_BYTES) {
        return error.PayloadTooLarge;
    }
    const payload_len = std.math.add(usize, artifact_len, diag_len) catch return error.PayloadTooLarge;
    const total_len = std.math.add(usize, RESPONSE_HEADER_SIZE, payload_len) catch return error.PayloadTooLarge;
    if (total_len > MAX_RESPONSE_BYTES) return error.PayloadTooLarge;

    const artifact_slice = try r.readBytes(artifact_len);
    const diag_slice = try r.readBytes(diag_len);
    if (r.remaining() != 0) return error.TrailingBytes;

    const artifact_bytes = try gpa.dupe(u8, artifact_slice);
    errdefer gpa.free(artifact_bytes);
    const diag_msg = try gpa.dupe(u8, diag_slice);
    errdefer gpa.free(diag_msg);

    return .{
        .status = status,
        .artifact_bytes = artifact_bytes,
        .diag_msg = diag_msg,
    };
}

// ============================================================================
// Flat-SoA ZestSSA IR Function Serialization / Deserialization
// ============================================================================

/// Serializes `func` losslessly into flat Structure-of-Arrays (SoA) sections:
/// function/alias metadata, slots, symbol tables (`uavs`, `lazy_syms`, `extern_syms`),
/// blocks, constants (`u64` immediate pool), `extra` pool, and instructions.
fn encodeFuncInto(gpa: Allocator, out: *std.ArrayListUnmanaged(u8), func: *const ir.Func) WireError!void {
    if (func.name.len > MAX_NAME_BYTES) return error.PayloadTooLarge;
    if (func.ret_types.items.len > MAX_RET_TYPES) return error.PayloadTooLarge;
    if (func.slots.items.len > MAX_SLOTS or func.gpu_shared_slots.items.len > MAX_SLOTS) {
        return error.PayloadTooLarge;
    }
    if (func.uavs.items.len > MAX_SYMS or func.lazy_syms.items.len > MAX_SYMS or func.extern_syms.items.len > MAX_SYMS) {
        return error.PayloadTooLarge;
    }
    if (func.blocks.items.len > MAX_BLOCKS) return error.PayloadTooLarge;
    if (func.insts.items.len > MAX_INSTS) return error.PayloadTooLarge;
    if (func.extra.items.len > MAX_EXTRA) return error.PayloadTooLarge;
    if (func.target.ptr_bits != 32 and func.target.ptr_bits != 64) return error.InvalidIrPayload;
    if (func.call_stack_align == 0 or !std.math.isPowerOfTwo(func.call_stack_align)) return error.InvalidIrPayload;

    // Collect dense u64 constant pool for `.iconst` and `.fconst` instructions so
    // the wire format separates flat constant data from instruction streams.
    var const_pool: std.ArrayListUnmanaged(u64) = .empty;
    defer const_pool.deinit(gpa);
    const inst_const_idx = try gpa.alloc(u32, func.insts.items.len);
    defer gpa.free(inst_const_idx);
    @memset(inst_const_idx, 0);

    var const_map: std.AutoHashMapUnmanaged(u64, u32) = .empty;
    defer const_map.deinit(gpa);

    for (func.insts.items, 0..) |inst, idx| {
        if (inst.op == .iconst or inst.op == .fconst) {
            const gop = try const_map.getOrPut(gpa, inst.data.imm64);
            if (!gop.found_existing) {
                if (const_pool.items.len >= MAX_CONSTS) return error.PayloadTooLarge;
                const pool_idx: u32 = @intCast(const_pool.items.len);
                try const_pool.append(gpa, inst.data.imm64);
                gop.value_ptr.* = pool_idx;
            }
            inst_const_idx[idx] = gop.value_ptr.*;
        }
    }

    var w: BufWriter = .{ .gpa = gpa, .buf = out };

    // Function & Core Zest proof metadata
    try w.writeInt(u16, @intCast(func.name.len));
    try w.writeBytes(func.name);
    try w.writeByte(func.target.ptr_bits);
    try w.writeByte(if (func.target.endian == .little) 0 else 1);
    try w.writeByte(@backingInt(func.abi_cc));
    const func_flags: u8 =
        (@as(u8, @intFromBool(func.zest_verified)) << 0) |
        (@as(u8, @intFromBool(func.a64_sret)) << 1);
    try w.writeByte(func_flags);
    try w.writeInt(u64, func.param_const_ro_mask);
    try w.writeInt(u64, func.param_mut_noalias_mask);
    for (func.param_deref) |dinfo| {
        const packed_word: u32 = @as(u32, dinfo.bytes) | (@as(u32, dinfo.align_log2) << 28);
        try w.writeInt(u32, packed_word);
    }
    try w.writeBytes(&func.param_slice_len);
    try w.writeInt(u32, func.call_stack_bytes);
    try w.writeInt(u16, func.call_stack_align);

    // Return types
    try w.writeInt(u32, @intCast(func.ret_types.items.len));
    for (func.ret_types.items) |rt| {
        try w.writeByte(@backingInt(rt));
    }

    // Stack slots
    try w.writeInt(u32, @intCast(func.slots.items.len));
    for (func.slots.items) |slot| {
        try w.writeInt(u32, slot.size);
        try w.writeInt(u16, slot.alignment);
        const sflags: u8 =
            (@as(u8, @intFromBool(slot.is_arg_area)) << 0) |
            (@as(u8, @intFromBool(slot.escaped)) << 1);
        try w.writeByte(sflags);
    }

    // GPU shared slots
    try w.writeInt(u32, @intCast(func.gpu_shared_slots.items.len));
    for (func.gpu_shared_slots.items) |gslot| {
        try w.writeByte(@backingInt(gslot.elem_ty));
        try w.writeInt(u32, gslot.len);
        try w.writeInt(u16, gslot.alignment);
    }

    // Symbol tables: UAVs, lazy symbols, and external symbols
    try w.writeInt(u32, @intCast(func.uavs.items.len));
    for (func.uavs.items) |uav| {
        try w.writeInt(u32, uav.val);
        try w.writeInt(u32, uav.orig_ty);
    }
    try w.writeInt(u32, @intCast(func.lazy_syms.items.len));
    for (func.lazy_syms.items) |ls| {
        if (ls.kind > 1) return error.InvalidIrPayload;
        try w.writeByte(ls.kind);
        try w.writeInt(u32, ls.ty);
    }
    try w.writeInt(u32, @intCast(func.extern_syms.items.len));
    for (func.extern_syms.items) |ext_sym| {
        if (ext_sym.len > MAX_NAME_BYTES) return error.PayloadTooLarge;
        try w.writeInt(u16, @intCast(ext_sym.len));
        try w.writeBytes(ext_sym);
    }

    // Blocks (flat SoA: counts arrays followed by packed param & inst ID arrays)
    try w.writeInt(u32, @intCast(func.blocks.items.len));
    for (func.blocks.items) |*blk| {
        try w.writeInt(u32, @intCast(blk.params.items.len));
    }
    for (func.blocks.items) |*blk| {
        try w.writeInt(u32, @intCast(blk.insts.items.len));
    }
    for (func.blocks.items) |*blk| {
        for (blk.params.items) |pid| {
            try w.writeInt(u32, @backingInt(pid));
        }
    }
    for (func.blocks.items) |*blk| {
        for (blk.insts.items) |iid| {
            try w.writeInt(u32, @backingInt(iid));
        }
    }

    // Constants pool (flat u64 array)
    try w.writeInt(u32, @intCast(const_pool.items.len));
    for (const_pool.items) |c| {
        try w.writeInt(u64, c);
    }

    // Extra pool (flat u32 array)
    try w.writeInt(u32, @intCast(func.extra.items.len));
    for (func.extra.items) |word| {
        try w.writeInt(u32, word);
    }

    // Instructions (flat SoA: ops[], tys[], blocks[], then canonical per-op payloads)
    try w.writeInt(u32, @intCast(func.insts.items.len));
    for (func.insts.items) |inst| {
        try w.writeByte(@backingInt(inst.op));
    }
    for (func.insts.items) |inst| {
        try w.writeByte(@backingInt(inst.ty));
    }
    for (func.insts.items) |inst| {
        try w.writeInt(u32, @backingInt(inst.block));
    }
    for (func.insts.items, 0..) |inst, idx| {
        try encodeInstPayload(&w, inst, inst_const_idx[idx]);
    }
}

fn encodeInstPayload(w: *BufWriter, inst: ir.Inst, const_idx: u32) Allocator.Error!void {
    switch (inst.op) {
        .block_param => try w.writeInt(u32, inst.data.param_index),
        .iconst, .fconst => try w.writeInt(u32, const_idx),
        .undef, .vzero, .ret_addr, .compiler_barrier, .a64_isb, .trap, .unreach => {},
        .stack_addr, .arg_addr, .call_arg_addr, .gpu_shared_ptr => {
            try w.writeInt(u32, @backingInt(inst.data.slot_off.slot));
            try w.writeInt(u32, inst.data.slot_off.off);
        },
        .sym_addr, .tls_addr => {
            try w.writeByte(@backingInt(inst.data.sym.kind));
            try w.writeInt(u32, inst.data.sym.id);
            try w.writeByte(@intFromBool(inst.data.sym.is_extern));
        },
        .asm_barrier,
        .a64_xpaclri,
        .a64_capture_context,
        .a64_aesmc,
        .a64_aesimc,
        .clz,
        .ctz,
        .popcnt,
        .bswap,
        .bit_reverse,
        .neg,
        .bit_not,
        .fneg,
        .fabs,
        .fsqrt,
        .ffloor,
        .fceil,
        .ftrunc,
        .fround,
        .fround_even,
        .fexp,
        .vmovemask,
        .zext,
        .sext,
        .trunc,
        .bitcast,
        .int_to_float_s,
        .int_to_float_u,
        .float_to_int_s,
        .float_to_int_u,
        .float_cast,
        .f16_to_f32,
        .f32_to_f16,
        .float_to_f16,
        .ptr_to_int,
        .int_to_ptr,
        .call_ret2,
        => try w.writeInt(u32, @backingInt(inst.data.un.a)),

        .a64_sha256su0,
        .a64_aese,
        .a64_aesd,
        .a64_pmull,
        .a64_pmull2,
        .a64_tbl,
        .a64_ext12,
        .add,
        .sub,
        .mul,
        .mul_hi_u,
        .mul_hi_s,
        .div_u,
        .div_s,
        .rem_u,
        .rem_s,
        .bit_and,
        .bit_or,
        .bit_xor,
        .shl,
        .shr_u,
        .shr_s,
        .rotl,
        .rotr,
        .ptr_add,
        .fadd,
        .fsub,
        .fmul,
        .fdiv,
        .fmin,
        .fmax,
        .vshufb,
        .x86_crc32,
        .gpu_pack_f16x2,
        => {
            try w.writeInt(u32, @backingInt(inst.data.bin.a));
            try w.writeInt(u32, @backingInt(inst.data.bin.b));
        },

        .a64_sha256su1, .a64_sha256h, .a64_sha256h2, .fma, .gpu_pk_fma_f16 => {
            try w.writeInt(u32, @backingInt(inst.data.fma.a));
            try w.writeInt(u32, @backingInt(inst.data.fma.b));
            try w.writeInt(u32, @backingInt(inst.data.fma.c));
        },
        .load => {
            try w.writeInt(u32, @backingInt(inst.data.load.ptr));
            try w.writeInt(i32, inst.data.load.off);
            var mf = inst.data.load.flags;
            mf._pad = 0;
            try w.writeInt(u16, @bitCast(mf));
        },
        .store => {
            try w.writeInt(u32, @backingInt(inst.data.store.ptr));
            try w.writeInt(u32, @backingInt(inst.data.store.val));
            try w.writeInt(i32, inst.data.store.off);
            var mf = inst.data.store.flags;
            mf._pad = 0;
            try w.writeInt(u16, @bitCast(mf));
        },
        .memcpy, .memmove, .memset => {
            try w.writeInt(u32, @backingInt(inst.data.mem_op.dst));
            try w.writeInt(u32, @backingInt(inst.data.mem_op.src_or_byte));
            try w.writeInt(u32, @backingInt(inst.data.mem_op.len));
            var mf = inst.data.mem_op.flags;
            mf._pad = 0;
            try w.writeInt(u16, @bitCast(mf));
        },
        .vsplat => {
            try w.writeByte(@backingInt(inst.data.vsplat.elem));
            try w.writeInt(u32, @backingInt(inst.data.vsplat.a));
        },
        .vbin => {
            try w.writeByte(@backingInt(inst.data.vbin.op));
            try w.writeByte(@backingInt(inst.data.vbin.elem));
            try w.writeInt(u32, @backingInt(inst.data.vbin.a));
            try w.writeInt(u32, @backingInt(inst.data.vbin.b));
        },
        .vreduce => {
            try w.writeByte(@backingInt(inst.data.vred.op));
            try w.writeByte(@backingInt(inst.data.vred.elem));
            try w.writeInt(u32, @backingInt(inst.data.vred.a));
        },
        .vextract => {
            try w.writeByte(@backingInt(inst.data.vextract.elem));
            try w.writeByte(inst.data.vextract.lane);
            try w.writeInt(u32, @backingInt(inst.data.vextract.a));
        },
        .vinsert => {
            try w.writeByte(@backingInt(inst.data.vinsert.elem));
            try w.writeByte(inst.data.vinsert.lane);
            try w.writeInt(u32, @backingInt(inst.data.vinsert.vec));
            try w.writeInt(u32, @backingInt(inst.data.vinsert.val));
        },
        .vload_ext => {
            try w.writeByte(@backingInt(inst.data.vload_ext.src_elem));
            try w.writeByte(@backingInt(inst.data.vload_ext.dst_elem));
            try w.writeByte(@intFromBool(inst.data.vload_ext.signed));
            var mf = inst.data.vload_ext.flags;
            mf._pad = 0;
            try w.writeInt(u16, @bitCast(mf));
            try w.writeInt(u32, @backingInt(inst.data.vload_ext.ptr));
            try w.writeInt(i32, inst.data.vload_ext.off);
        },
        .vfma, .vdp => {
            try w.writeByte(@backingInt(inst.data.vfma.elem));
            try w.writeInt(u32, @backingInt(inst.data.vfma.a));
            try w.writeInt(u32, @backingInt(inst.data.vfma.b));
            try w.writeInt(u32, @backingInt(inst.data.vfma.c));
        },
        .vdot => {
            try w.writeByte(@intFromBool(inst.data.vdot.signed));
            try w.writeInt(u32, @backingInt(inst.data.vdot.a));
            try w.writeInt(u32, @backingInt(inst.data.vdot.b));
            try w.writeInt(u32, @backingInt(inst.data.vdot.acc));
        },
        .a64_crc32 => {
            try w.writeByte(@intFromBool(inst.data.crc32.castagnoli));
            try w.writeInt(u32, @backingInt(inst.data.crc32.a));
            try w.writeInt(u32, @backingInt(inst.data.crc32.b));
        },
        .vun => {
            try w.writeByte(@backingInt(inst.data.vun.op));
            try w.writeByte(@backingInt(inst.data.vun.elem));
            try w.writeInt(u32, @backingInt(inst.data.vun.a));
        },
        .valignr, .x86_pclmulqdq => {
            try w.writeByte(inst.data.valignr.imm);
            try w.writeInt(u32, @backingInt(inst.data.valignr.a));
            try w.writeInt(u32, @backingInt(inst.data.valignr.b));
        },
        .vshift => {
            try w.writeByte(@backingInt(inst.data.vshift.op));
            try w.writeByte(@backingInt(inst.data.vshift.elem));
            try w.writeByte(@intFromBool(inst.data.vshift.per_lane));
            try w.writeInt(u32, @backingInt(inst.data.vshift.a));
            try w.writeInt(u32, @backingInt(inst.data.vshift.cnt));
        },
        .vstore_trunc => {
            try w.writeByte(@backingInt(inst.data.vstore_trunc.src_elem));
            try w.writeByte(@backingInt(inst.data.vstore_trunc.dst_elem));
            var mf = inst.data.vstore_trunc.flags;
            mf._pad = 0;
            try w.writeInt(u16, @bitCast(mf));
            try w.writeInt(u32, @backingInt(inst.data.vstore_trunc.ptr));
            try w.writeInt(u32, @backingInt(inst.data.vstore_trunc.val));
            try w.writeInt(i32, inst.data.vstore_trunc.off);
        },
        .vrev => {
            try w.writeByte(@backingInt(inst.data.vrev.elem));
            try w.writeInt(u32, @backingInt(inst.data.vrev.a));
        },
        .vinterleave_lo, .vinterleave_hi => {
            try w.writeByte(@backingInt(inst.data.vinterleave.elem));
            try w.writeInt(u32, @backingInt(inst.data.vinterleave.a));
            try w.writeInt(u32, @backingInt(inst.data.vinterleave.b));
        },
        .prefetch => {
            try w.writeInt(u32, @backingInt(inst.data.prefetch.ptr));
            try w.writeByte(inst.data.prefetch.rw);
            try w.writeByte(inst.data.prefetch.locality);
            try w.writeByte(inst.data.prefetch.cache);
        },
        .x86_aes => {
            try w.writeByte(@backingInt(inst.data.x86_aes.op));
            try w.writeByte(inst.data.x86_aes.imm);
            try w.writeInt(u32, @backingInt(inst.data.x86_aes.a));
            try w.writeInt(u32, @backingInt(inst.data.x86_aes.b));
        },
        .x86_sha256 => {
            try w.writeByte(@backingInt(inst.data.x86_sha256.op));
            try w.writeInt(u32, @backingInt(inst.data.x86_sha256.a));
            try w.writeInt(u32, @backingInt(inst.data.x86_sha256.b));
            try w.writeInt(u32, @backingInt(inst.data.x86_sha256.c));
        },
        .vcmp => {
            try w.writeByte(@backingInt(inst.data.vcmp.elem));
            try w.writeByte(@intFromBool(inst.data.vcmp.is_float));
            try w.writeByte(inst.data.vcmp.cond);
            try w.writeInt(u32, @backingInt(inst.data.vcmp.a));
            try w.writeInt(u32, @backingInt(inst.data.vcmp.b));
        },
        .vselect => {
            try w.writeByte(@backingInt(inst.data.vselect.elem));
            try w.writeInt(u32, @backingInt(inst.data.vselect.mask));
            try w.writeInt(u32, @backingInt(inst.data.vselect.t));
            try w.writeInt(u32, @backingInt(inst.data.vselect.f));
        },
        .vshift_imm => {
            try w.writeByte(@backingInt(inst.data.vshift_imm.op));
            try w.writeByte(@backingInt(inst.data.vshift_imm.elem));
            try w.writeByte(inst.data.vshift_imm.amt);
            try w.writeInt(u32, @backingInt(inst.data.vshift_imm.a));
        },
        .icmp => {
            try w.writeByte(@backingInt(inst.data.icmp.cond));
            try w.writeInt(u32, @backingInt(inst.data.icmp.a));
            try w.writeInt(u32, @backingInt(inst.data.icmp.b));
        },
        .fcmp => {
            try w.writeByte(@backingInt(inst.data.fcmp.cond));
            try w.writeInt(u32, @backingInt(inst.data.fcmp.a));
            try w.writeInt(u32, @backingInt(inst.data.fcmp.b));
        },
        .select => {
            try w.writeInt(u32, @backingInt(inst.data.select.cond));
            try w.writeInt(u32, @backingInt(inst.data.select.t));
            try w.writeInt(u32, @backingInt(inst.data.select.f));
        },
        .gpu_builtin => try w.writeByte(@backingInt(inst.data.gpu_builtin)),
        .gpu_push_const => try w.writeInt(u32, inst.data.gpu_push_const),
        .gpu_barrier => try w.writeByte(@backingInt(inst.data.gpu_barrier)),
        .gpu_subgroup => {
            try w.writeByte(@backingInt(inst.data.gpu_subgroup.op));
            try w.writeInt(u32, @backingInt(inst.data.gpu_subgroup.a));
        },
        .gpu_mma => {
            try w.writeByte(@backingInt(inst.data.gpu_mma.kind));
            try w.writeInt(u32, inst.data.gpu_mma.args.start);
            try w.writeInt(u32, inst.data.gpu_mma.args.len);
        },
        .gpu_mma_extract => {
            try w.writeInt(u32, @backingInt(inst.data.gpu_mma_extract.mma));
            try w.writeByte(inst.data.gpu_mma_extract.lane);
        },
        .gpu_cp_async => {
            try w.writeInt(u32, @backingInt(inst.data.gpu_cp_async.dst_shared));
            try w.writeInt(u32, @backingInt(inst.data.gpu_cp_async.src_global));
            try w.writeByte(@backingInt(inst.data.gpu_cp_async.mode));
        },
        .gpu_cp_async_ctl => {
            try w.writeByte(@backingInt(inst.data.gpu_cp_async_ctl.op));
            try w.writeByte(inst.data.gpu_cp_async_ctl.count);
        },
        .gpu_ldmatrix => {
            try w.writeInt(u32, @backingInt(inst.data.gpu_ldmatrix.ptr));
            try w.writeByte(@backingInt(inst.data.gpu_ldmatrix.kind));
        },
        .gpu_ldmatrix_extract => {
            try w.writeInt(u32, @backingInt(inst.data.gpu_ldmatrix_extract.tok));
            try w.writeByte(inst.data.gpu_ldmatrix_extract.lane);
        },
        .gpu_atomic => {
            try w.writeByte(@backingInt(inst.data.gpu_atomic.op));
            var mf = inst.data.gpu_atomic.flags;
            mf._pad = 0;
            try w.writeInt(u16, @bitCast(mf));
            try w.writeInt(u32, @backingInt(inst.data.gpu_atomic.ptr));
            try w.writeInt(u32, @backingInt(inst.data.gpu_atomic.val));
        },
        .atomic_rmw => {
            try w.writeByte(@backingInt(inst.data.atomic_rmw.op));
            var mf = inst.data.atomic_rmw.flags;
            mf._pad = 0;
            try w.writeInt(u16, @bitCast(mf));
            try w.writeInt(u32, @backingInt(inst.data.atomic_rmw.ptr));
            try w.writeInt(u32, @backingInt(inst.data.atomic_rmw.val));
        },
        .atomic_cmpxchg => {
            try w.writeByte(@intFromBool(inst.data.atomic_cmpxchg.is_weak));
            var mf = inst.data.atomic_cmpxchg.flags;
            mf._pad = 0;
            try w.writeInt(u16, @bitCast(mf));
            try w.writeInt(u32, @backingInt(inst.data.atomic_cmpxchg.ptr));
            try w.writeInt(u32, @backingInt(inst.data.atomic_cmpxchg.expected));
            try w.writeInt(u32, @backingInt(inst.data.atomic_cmpxchg.new_val));
        },
        .call, .call_indirect => {
            try w.writeByte(@backingInt(inst.data.call.sym_kind));
            try w.writeInt(u32, inst.data.call.sym_id);
            try w.writeInt(u32, inst.data.call.args.start);
            try w.writeInt(u32, inst.data.call.args.len);
            try w.writeByte(inst.data.call.cc);
            try w.writeInt(u32, inst.data.call.nocapture_mask);
            var cflags = inst.data.call.flags;
            cflags._pad = 0;
            try w.writeByte(@bitCast(cflags));
            try w.writeByte(@backingInt(inst.data.call.sysv_varargs_fp_count));
        },
        .jmp => {
            try w.writeInt(u32, @backingInt(inst.data.jmp.target));
            try w.writeInt(u32, inst.data.jmp.args.start);
            try w.writeInt(u32, inst.data.jmp.args.len);
        },
        .br_if => {
            try w.writeInt(u32, @backingInt(inst.data.br_if.cond));
            try w.writeInt(u32, inst.data.br_if.payload);
        },
        .br_table => {
            try w.writeInt(u32, @backingInt(inst.data.br_table.val));
            try w.writeInt(u32, inst.data.br_table.payload);
        },
        .ret => {
            try w.writeInt(u32, inst.data.ret.vals.start);
            try w.writeInt(u32, inst.data.ret.vals.len);
        },
    }
}

const DecodedFunc = struct {
    name: []u8,
    extern_sym_storage: [][:0]u8,
    func: ir.Func,
};

fn decodeFunc(gpa: Allocator, bytes: []const u8) WireError!DecodedFunc {
    var r: BufReader = .{ .bytes = bytes };

    const func_name_len = try r.readInt(u16);
    if (func_name_len > MAX_NAME_BYTES) return error.PayloadTooLarge;
    const func_name_slice = try r.readBytes(func_name_len);

    const ptr_bits = try r.readByte();
    if (ptr_bits != 32 and ptr_bits != 64) return error.InvalidIrPayload;
    const endian_byte = try r.readByte();
    if (endian_byte > 1) return error.InvalidIrPayload;
    const abi_cc = try decodeEnum(ir.AbiCc, try r.readByte());
    const func_flags = try r.readByte();
    if ((func_flags & ~@as(u8, 0x03)) != 0) return error.InvalidIrPayload;

    const param_const_ro_mask = try r.readInt(u64);
    const param_mut_noalias_mask = try r.readInt(u64);
    var param_deref: [16]ir.ParamDerefInfo = @splat(.{});
    for (&param_deref) |*dinfo| {
        const w = try r.readInt(u32);
        dinfo.* = .{
            .bytes = @truncate(w),
            .align_log2 = @truncate(w >> 28),
        };
    }
    const slice_len_bytes = try r.readBytes(16);
    var param_slice_len: [16]u8 = undefined;
    @memcpy(&param_slice_len, slice_len_bytes);
    const call_stack_bytes = try r.readInt(u32);
    const call_stack_align = try r.readInt(u16);
    if (call_stack_align == 0 or !std.math.isPowerOfTwo(call_stack_align)) {
        return error.InvalidIrPayload;
    }

    const func_name = try gpa.dupe(u8, func_name_slice);
    errdefer gpa.free(func_name);

    var func = ir.Func.init(func_name, .{
        .ptr_bits = ptr_bits,
        .endian = if (endian_byte == 0) .little else .big,
    });
    errdefer func.deinit(gpa);
    func.abi_cc = abi_cc;
    func.zest_verified = (func_flags & 0x01) != 0;
    func.a64_sret = (func_flags & 0x02) != 0;
    func.param_const_ro_mask = param_const_ro_mask;
    func.param_mut_noalias_mask = param_mut_noalias_mask;
    func.param_deref = param_deref;
    func.param_slice_len = param_slice_len;
    func.call_stack_bytes = call_stack_bytes;
    func.call_stack_align = call_stack_align;

    // Return types
    const ret_count = try r.readInt(u32);
    if (ret_count > MAX_RET_TYPES) return error.PayloadTooLarge;
    if (ret_count > r.remaining()) return error.TruncatedPayload;
    try func.ret_types.ensureTotalCapacity(gpa, ret_count);
    for (0..ret_count) |_| {
        const ty = try decodeEnum(ir.ScalarType, try r.readByte());
        if (ty == .void) return error.InvalidIrPayload;
        func.ret_types.appendAssumeCapacity(ty);
    }

    // Stack slots
    const slot_count = try r.readInt(u32);
    if (slot_count > MAX_SLOTS) return error.PayloadTooLarge;
    const slot_bytes = std.math.mul(usize, slot_count, 7) catch return error.PayloadTooLarge;
    if (slot_bytes > r.remaining()) return error.TruncatedPayload;
    try func.slots.ensureTotalCapacity(gpa, slot_count);
    for (0..slot_count) |_| {
        const size = try r.readInt(u32);
        const alignment = try r.readInt(u16);
        const sflags = try r.readByte();
        if (alignment == 0 or !std.math.isPowerOfTwo(alignment)) return error.InvalidIrPayload;
        if ((sflags & ~@as(u8, 0x03)) != 0) return error.InvalidIrPayload;
        func.slots.appendAssumeCapacity(.{
            .size = size,
            .alignment = alignment,
            .is_arg_area = (sflags & 0x01) != 0,
            .escaped = (sflags & 0x02) != 0,
        });
    }

    // GPU shared slots
    const gslot_count = try r.readInt(u32);
    if (gslot_count > MAX_SLOTS) return error.PayloadTooLarge;
    const gslot_bytes = std.math.mul(usize, gslot_count, 7) catch return error.PayloadTooLarge;
    if (gslot_bytes > r.remaining()) return error.TruncatedPayload;
    try func.gpu_shared_slots.ensureTotalCapacity(gpa, gslot_count);
    for (0..gslot_count) |_| {
        const elem_ty = try decodeEnum(ir.ScalarType, try r.readByte());
        const len = try r.readInt(u32);
        const alignment = try r.readInt(u16);
        if (elem_ty == .void or elem_ty.isVector() or len == 0) return error.InvalidIrPayload;
        if (alignment == 0 or !std.math.isPowerOfTwo(alignment)) return error.InvalidIrPayload;
        func.gpu_shared_slots.appendAssumeCapacity(.{
            .elem_ty = elem_ty,
            .len = len,
            .alignment = alignment,
        });
    }

    // Symbol tables: UAVs, lazy symbols, and external symbols
    const uav_count = try r.readInt(u32);
    if (uav_count > MAX_SYMS) return error.PayloadTooLarge;
    const uav_bytes = std.math.mul(usize, uav_count, 8) catch return error.PayloadTooLarge;
    if (uav_bytes > r.remaining()) return error.TruncatedPayload;
    try func.uavs.ensureTotalCapacity(gpa, uav_count);
    for (0..uav_count) |_| {
        func.uavs.appendAssumeCapacity(.{
            .val = try r.readInt(u32),
            .orig_ty = try r.readInt(u32),
        });
    }

    const lazy_count = try r.readInt(u32);
    if (lazy_count > MAX_SYMS) return error.PayloadTooLarge;
    const lazy_bytes = std.math.mul(usize, lazy_count, 5) catch return error.PayloadTooLarge;
    if (lazy_bytes > r.remaining()) return error.TruncatedPayload;
    try func.lazy_syms.ensureTotalCapacity(gpa, lazy_count);
    for (0..lazy_count) |_| {
        const kind = try r.readByte();
        if (kind > 1) return error.InvalidIrPayload;
        const ty = try r.readInt(u32);
        func.lazy_syms.appendAssumeCapacity(.{ .kind = kind, .ty = ty });
    }

    const ext_count = try r.readInt(u32);
    if (ext_count > MAX_SYMS) return error.PayloadTooLarge;
    const ext_min_bytes = std.math.mul(usize, ext_count, 2) catch return error.PayloadTooLarge;
    if (ext_min_bytes > r.remaining()) return error.TruncatedPayload;

    var ext_storage_list: std.ArrayListUnmanaged([:0]u8) = .empty;
    errdefer {
        for (ext_storage_list.items) |s| gpa.free(s);
        ext_storage_list.deinit(gpa);
    }
    try ext_storage_list.ensureTotalCapacity(gpa, ext_count);
    try func.extern_syms.ensureTotalCapacity(gpa, ext_count);
    for (0..ext_count) |_| {
        const name_len = try r.readInt(u16);
        if (name_len > MAX_NAME_BYTES) return error.PayloadTooLarge;
        const name_slice = try r.readBytes(name_len);
        if (std.mem.indexOfScalar(u8, name_slice, 0) != null) return error.InvalidIrPayload;
        const owned = try gpa.dupeSentinel(u8, name_slice, 0);
        ext_storage_list.appendAssumeCapacity(owned);
        func.extern_syms.appendAssumeCapacity(owned);
    }

    // Blocks (flat SoA)
    const block_count = try r.readInt(u32);
    if (block_count > MAX_BLOCKS) return error.PayloadTooLarge;
    const block_hdr_bytes = std.math.mul(usize, block_count, 8) catch return error.PayloadTooLarge;
    if (block_hdr_bytes > r.remaining()) return error.TruncatedPayload;

    const param_counts = try gpa.alloc(u32, block_count);
    defer gpa.free(param_counts);
    const inst_counts = try gpa.alloc(u32, block_count);
    defer gpa.free(inst_counts);

    var total_params: usize = 0;
    for (param_counts) |*c| {
        c.* = try r.readInt(u32);
        total_params = std.math.add(usize, total_params, c.*) catch return error.PayloadTooLarge;
        if (total_params > MAX_INSTS) return error.PayloadTooLarge;
    }
    var total_block_insts: usize = 0;
    for (inst_counts) |*c| {
        c.* = try r.readInt(u32);
        total_block_insts = std.math.add(usize, total_block_insts, c.*) catch return error.PayloadTooLarge;
        if (total_block_insts > MAX_INSTS) return error.PayloadTooLarge;
    }

    const flat_ids_count = std.math.add(usize, total_params, total_block_insts) catch return error.PayloadTooLarge;
    const flat_ids_bytes = std.math.mul(usize, flat_ids_count, 4) catch return error.PayloadTooLarge;
    if (flat_ids_bytes > r.remaining()) return error.TruncatedPayload;

    try func.blocks.ensureTotalCapacity(gpa, block_count);
    for (0..block_count) |_| {
        func.blocks.appendAssumeCapacity(.{});
    }
    for (func.blocks.items, param_counts) |*blk, n| {
        try blk.params.ensureTotalCapacity(gpa, n);
        for (0..n) |_| {
            blk.params.appendAssumeCapacity(@fromBackingInt(try r.readInt(u32)));
        }
    }
    for (func.blocks.items, inst_counts) |*blk, n| {
        try blk.insts.ensureTotalCapacity(gpa, n);
        for (0..n) |_| {
            blk.insts.appendAssumeCapacity(@fromBackingInt(try r.readInt(u32)));
        }
    }

    // Constants pool (flat u64 array)
    const const_count = try r.readInt(u32);
    if (const_count > MAX_CONSTS) return error.PayloadTooLarge;
    const const_bytes = std.math.mul(usize, const_count, 8) catch return error.PayloadTooLarge;
    if (const_bytes > r.remaining()) return error.TruncatedPayload;
    const const_pool = try gpa.alloc(u64, const_count);
    defer gpa.free(const_pool);
    for (const_pool) |*c| {
        c.* = try r.readInt(u64);
    }

    // Extra pool (flat u32 array)
    const extra_count = try r.readInt(u32);
    if (extra_count > MAX_EXTRA) return error.PayloadTooLarge;
    const extra_bytes = std.math.mul(usize, extra_count, 4) catch return error.PayloadTooLarge;
    if (extra_bytes > r.remaining()) return error.TruncatedPayload;
    try func.extra.ensureTotalCapacity(gpa, extra_count);
    for (0..extra_count) |_| {
        func.extra.appendAssumeCapacity(try r.readInt(u32));
    }

    // Instructions (flat SoA)
    const inst_count = try r.readInt(u32);
    if (inst_count > MAX_INSTS) return error.PayloadTooLarge;
    const inst_soa_bytes = std.math.mul(usize, inst_count, 6) catch return error.PayloadTooLarge;
    if (inst_soa_bytes > r.remaining()) return error.TruncatedPayload;

    // Validate block param/inst references now that `inst_count` is known.
    for (func.blocks.items) |*blk| {
        for (blk.params.items) |pid| {
            if (pid == .none or pid.index() >= inst_count) return error.InvalidIrPayload;
        }
        for (blk.insts.items) |iid| {
            if (iid == .none or iid.index() >= inst_count) return error.InvalidIrPayload;
        }
    }

    const inst_ops = try gpa.alloc(ir.Opcode, inst_count);
    defer gpa.free(inst_ops);
    for (inst_ops) |*op| {
        op.* = try decodeEnum(ir.Opcode, try r.readByte());
    }

    const inst_tys = try gpa.alloc(ir.ScalarType, inst_count);
    defer gpa.free(inst_tys);
    for (inst_tys) |*ty| {
        ty.* = try decodeEnum(ir.ScalarType, try r.readByte());
    }

    const inst_blocks = try gpa.alloc(ir.BlockId, inst_count);
    defer gpa.free(inst_blocks);
    for (inst_blocks) |*bb| {
        const raw_bb: ir.BlockId = @fromBackingInt(try r.readInt(u32));
        if (raw_bb != .none and raw_bb.index() >= block_count) return error.InvalidIrPayload;
        bb.* = raw_bb;
    }

    try func.insts.ensureTotalCapacity(gpa, inst_count);
    for (0..inst_count) |i| {
        const data = try decodeInstPayload(&r, inst_ops[i], const_pool);
        func.insts.appendAssumeCapacity(.{
            .op = inst_ops[i],
            .ty = inst_tys[i],
            .block = inst_blocks[i],
            .data = data,
        });
    }

    if (r.remaining() != 0) return error.TrailingBytes;

    // Strictly validate EVERY decoded SlotId, BlockId, SymKind/sym_id, ExtraRange,
    // br_if/br_table payload offset, and operand InstId before handing IR to a plugin.
    try validateDecodedFunc(&func);

    const extern_sym_storage = try ext_storage_list.toOwnedSlice(gpa);
    return .{
        .name = func_name,
        .extern_sym_storage = extern_sym_storage,
        .func = func,
    };
}

fn checkInstId(id: ir.InstId, inst_count: usize) error{InvalidIrPayload}!void {
    if (id == .none or id.index() >= inst_count) return error.InvalidIrPayload;
}

fn checkBlockId(id: ir.BlockId, block_count: usize) error{InvalidIrPayload}!void {
    if (id == .none or id.index() >= block_count) return error.InvalidIrPayload;
}

fn checkExtraRange(range: ir.ExtraRange, extra_len: usize) error{InvalidIrPayload}!void {
    const end = std.math.add(u64, range.start, range.len) catch return error.InvalidIrPayload;
    if (end > extra_len) return error.InvalidIrPayload;
}

fn checkExtraInstList(func: *const ir.Func, range: ir.ExtraRange) error{InvalidIrPayload}!void {
    try checkExtraRange(range, func.extra.items.len);
    const inst_count = func.insts.items.len;
    for (func.extraInsts(range)) |id| {
        try checkInstId(id, inst_count);
    }
}

fn checkSymRef(kind: ir.SymKind, id: u32, func: *const ir.Func) error{InvalidIrPayload}!void {
    switch (kind) {
        .nav => {},
        .uav => if (id >= func.uavs.items.len) return error.InvalidIrPayload,
        .lazy_sym => if (id >= func.lazy_syms.items.len) return error.InvalidIrPayload,
        .extern_sym => if (id >= func.extern_syms.items.len) return error.InvalidIrPayload,
    }
}

/// Validates every index, slice range, and payload offset inside a decoded `ir.Func`
/// so hostile or corrupt `ZACC` v1 payloads can never trigger OOB slicing or panics.
fn validateDecodedFunc(func: *const ir.Func) error{InvalidIrPayload}!void {
    const inst_count = func.insts.items.len;
    const block_count = func.blocks.items.len;
    const extra_len = func.extra.items.len;

    for (func.insts.items) |*inst| {
        switch (inst.op) {
            .block_param,
            .iconst,
            .fconst,
            .undef,
            .vzero,
            .ret_addr,
            .compiler_barrier,
            .a64_isb,
            .gpu_builtin,
            .gpu_push_const,
            .gpu_barrier,
            .gpu_cp_async_ctl,
            .trap,
            .unreach,
            => {},
            .stack_addr, .arg_addr, .call_arg_addr => {
                const slot = inst.data.slot_off.slot;
                if (slot == .none or slot.index() >= func.slots.items.len) return error.InvalidIrPayload;
            },
            .gpu_shared_ptr => {
                const slot = inst.data.slot_off.slot;
                if (slot == .none or slot.index() >= func.gpu_shared_slots.items.len) return error.InvalidIrPayload;
            },
            .sym_addr, .tls_addr => {
                try checkSymRef(inst.data.sym.kind, inst.data.sym.id, func);
            },
            .asm_barrier,
            .a64_xpaclri,
            .a64_capture_context,
            .a64_aesmc,
            .a64_aesimc,
            .clz,
            .ctz,
            .popcnt,
            .bswap,
            .bit_reverse,
            .neg,
            .bit_not,
            .fneg,
            .fabs,
            .fsqrt,
            .ffloor,
            .fceil,
            .ftrunc,
            .fround,
            .fround_even,
            .fexp,
            .vmovemask,
            .zext,
            .sext,
            .trunc,
            .bitcast,
            .int_to_float_s,
            .int_to_float_u,
            .float_to_int_s,
            .float_to_int_u,
            .float_cast,
            .f16_to_f32,
            .f32_to_f16,
            .float_to_f16,
            .ptr_to_int,
            .int_to_ptr,
            .call_ret2,
            => try checkInstId(inst.data.un.a, inst_count),

            .a64_sha256su0,
            .a64_aese,
            .a64_aesd,
            .a64_pmull,
            .a64_pmull2,
            .a64_tbl,
            .a64_ext12,
            .add,
            .sub,
            .mul,
            .mul_hi_u,
            .mul_hi_s,
            .div_u,
            .div_s,
            .rem_u,
            .rem_s,
            .bit_and,
            .bit_or,
            .bit_xor,
            .shl,
            .shr_u,
            .shr_s,
            .rotl,
            .rotr,
            .ptr_add,
            .fadd,
            .fsub,
            .fmul,
            .fdiv,
            .fmin,
            .fmax,
            .vshufb,
            .x86_crc32,
            .gpu_pack_f16x2,
            => {
                try checkInstId(inst.data.bin.a, inst_count);
                try checkInstId(inst.data.bin.b, inst_count);
            },

            .a64_sha256su1, .a64_sha256h, .a64_sha256h2, .fma, .gpu_pk_fma_f16 => {
                try checkInstId(inst.data.fma.a, inst_count);
                try checkInstId(inst.data.fma.b, inst_count);
                try checkInstId(inst.data.fma.c, inst_count);
            },
            .load => try checkInstId(inst.data.load.ptr, inst_count),
            .store => {
                try checkInstId(inst.data.store.ptr, inst_count);
                try checkInstId(inst.data.store.val, inst_count);
            },
            .memcpy, .memmove, .memset => {
                try checkInstId(inst.data.mem_op.dst, inst_count);
                try checkInstId(inst.data.mem_op.src_or_byte, inst_count);
                try checkInstId(inst.data.mem_op.len, inst_count);
            },
            .vsplat => try checkInstId(inst.data.vsplat.a, inst_count),
            .vbin => {
                try checkInstId(inst.data.vbin.a, inst_count);
                try checkInstId(inst.data.vbin.b, inst_count);
            },
            .vreduce => try checkInstId(inst.data.vred.a, inst_count),
            .vextract => try checkInstId(inst.data.vextract.a, inst_count),
            .vinsert => {
                try checkInstId(inst.data.vinsert.vec, inst_count);
                try checkInstId(inst.data.vinsert.val, inst_count);
            },
            .vload_ext => try checkInstId(inst.data.vload_ext.ptr, inst_count),
            .vfma, .vdp => {
                try checkInstId(inst.data.vfma.a, inst_count);
                try checkInstId(inst.data.vfma.b, inst_count);
                try checkInstId(inst.data.vfma.c, inst_count);
            },
            .vdot => {
                try checkInstId(inst.data.vdot.a, inst_count);
                try checkInstId(inst.data.vdot.b, inst_count);
                try checkInstId(inst.data.vdot.acc, inst_count);
            },
            .a64_crc32 => {
                try checkInstId(inst.data.crc32.a, inst_count);
                try checkInstId(inst.data.crc32.b, inst_count);
            },
            .vun => try checkInstId(inst.data.vun.a, inst_count),
            .valignr, .x86_pclmulqdq => {
                try checkInstId(inst.data.valignr.a, inst_count);
                try checkInstId(inst.data.valignr.b, inst_count);
            },
            .vshift => {
                try checkInstId(inst.data.vshift.a, inst_count);
                try checkInstId(inst.data.vshift.cnt, inst_count);
            },
            .vstore_trunc => {
                try checkInstId(inst.data.vstore_trunc.ptr, inst_count);
                try checkInstId(inst.data.vstore_trunc.val, inst_count);
            },
            .vrev => try checkInstId(inst.data.vrev.a, inst_count),
            .vinterleave_lo, .vinterleave_hi => {
                try checkInstId(inst.data.vinterleave.a, inst_count);
                try checkInstId(inst.data.vinterleave.b, inst_count);
            },
            .prefetch => try checkInstId(inst.data.prefetch.ptr, inst_count),
            .x86_aes => {
                try checkInstId(inst.data.x86_aes.a, inst_count);
                if (inst.data.x86_aes.b != .none) try checkInstId(inst.data.x86_aes.b, inst_count);
            },
            .x86_sha256 => {
                try checkInstId(inst.data.x86_sha256.a, inst_count);
                try checkInstId(inst.data.x86_sha256.b, inst_count);
                if (inst.data.x86_sha256.c != .none) try checkInstId(inst.data.x86_sha256.c, inst_count);
            },
            .vcmp => {
                try checkInstId(inst.data.vcmp.a, inst_count);
                try checkInstId(inst.data.vcmp.b, inst_count);
            },
            .vselect => {
                try checkInstId(inst.data.vselect.mask, inst_count);
                try checkInstId(inst.data.vselect.t, inst_count);
                try checkInstId(inst.data.vselect.f, inst_count);
            },
            .vshift_imm => try checkInstId(inst.data.vshift_imm.a, inst_count),
            .icmp => {
                try checkInstId(inst.data.icmp.a, inst_count);
                try checkInstId(inst.data.icmp.b, inst_count);
            },
            .fcmp => {
                try checkInstId(inst.data.fcmp.a, inst_count);
                try checkInstId(inst.data.fcmp.b, inst_count);
            },
            .select => {
                try checkInstId(inst.data.select.cond, inst_count);
                try checkInstId(inst.data.select.t, inst_count);
                try checkInstId(inst.data.select.f, inst_count);
            },
            .gpu_subgroup => try checkInstId(inst.data.gpu_subgroup.a, inst_count),
            .gpu_mma => try checkExtraInstList(func, inst.data.gpu_mma.args),
            .gpu_mma_extract => try checkInstId(inst.data.gpu_mma_extract.mma, inst_count),
            .gpu_cp_async => {
                try checkInstId(inst.data.gpu_cp_async.dst_shared, inst_count);
                try checkInstId(inst.data.gpu_cp_async.src_global, inst_count);
            },
            .gpu_ldmatrix => try checkInstId(inst.data.gpu_ldmatrix.ptr, inst_count),
            .gpu_ldmatrix_extract => try checkInstId(inst.data.gpu_ldmatrix_extract.tok, inst_count),
            .gpu_atomic => {
                try checkInstId(inst.data.gpu_atomic.ptr, inst_count);
                try checkInstId(inst.data.gpu_atomic.val, inst_count);
            },
            .atomic_rmw => {
                try checkInstId(inst.data.atomic_rmw.ptr, inst_count);
                try checkInstId(inst.data.atomic_rmw.val, inst_count);
            },
            .atomic_cmpxchg => {
                try checkInstId(inst.data.atomic_cmpxchg.ptr, inst_count);
                try checkInstId(inst.data.atomic_cmpxchg.expected, inst_count);
                try checkInstId(inst.data.atomic_cmpxchg.new_val, inst_count);
            },
            .call, .call_indirect => {
                try checkSymRef(inst.data.call.sym_kind, inst.data.call.sym_id, func);
                try checkExtraInstList(func, inst.data.call.args);
            },
            .jmp => {
                try checkBlockId(inst.data.jmp.target, block_count);
                try checkExtraInstList(func, inst.data.jmp.args);
            },
            .br_if => {
                try checkInstId(inst.data.br_if.cond, inst_count);
                const end = std.math.add(u64, inst.data.br_if.payload, 6) catch return error.InvalidIrPayload;
                if (end > extra_len) return error.InvalidIrPayload;
                const br = func.getBrIf(inst.data.br_if.payload);
                try checkBlockId(br.then_bb, block_count);
                try checkBlockId(br.else_bb, block_count);
                try checkExtraInstList(func, br.then_args);
                try checkExtraInstList(func, br.else_args);
            },
            .br_table => {
                try checkInstId(inst.data.br_table.val, inst_count);
                const hdr_end = std.math.add(u64, inst.data.br_table.payload, 4) catch return error.InvalidIrPayload;
                if (hdr_end > extra_len) return error.InvalidIrPayload;
                const bt = func.getBrTable(inst.data.br_table.payload);
                try checkBlockId(bt.default_bb, block_count);
                try checkExtraInstList(func, bt.default_args);
                const cases_words = std.math.mul(u64, bt.case_count, 7) catch return error.InvalidIrPayload;
                const cases_end = std.math.add(u64, bt.cases_base, cases_words) catch return error.InvalidIrPayload;
                if (cases_end > extra_len) return error.InvalidIrPayload;
                var ci: u32 = 0;
                while (ci < bt.case_count) : (ci += 1) {
                    const c = bt.caseAt(func, ci);
                    try checkBlockId(c.target, block_count);
                    try checkExtraInstList(func, c.args);
                }
            },
            .ret => try checkExtraInstList(func, inst.data.ret.vals),
        }
    }
}

fn decodeInstPayload(r: *BufReader, op: ir.Opcode, const_pool: []const u64) WireError!ir.InstData {
    return switch (op) {
        .block_param => .{ .param_index = try r.readInt(u32) },
        .iconst, .fconst => blk: {
            const idx = try r.readInt(u32);
            if (idx >= const_pool.len) return error.InvalidIrPayload;
            break :blk .{ .imm64 = const_pool[idx] };
        },
        .undef, .vzero, .ret_addr, .compiler_barrier, .a64_isb, .trap, .unreach => .{ .none = {} },
        .stack_addr, .arg_addr, .call_arg_addr, .gpu_shared_ptr => .{ .slot_off = .{
            .slot = @fromBackingInt(try r.readInt(u32)),
            .off = try r.readInt(u32),
        } },
        .sym_addr, .tls_addr => blk: {
            const kind = try decodeEnum(ir.SymKind, try r.readByte());
            const id = try r.readInt(u32);
            const ext_b = try r.readByte();
            if (ext_b > 1) return error.InvalidIrPayload;
            break :blk .{ .sym = .{ .kind = kind, .id = id, .is_extern = ext_b != 0 } };
        },
        .asm_barrier,
        .a64_xpaclri,
        .a64_capture_context,
        .a64_aesmc,
        .a64_aesimc,
        .clz,
        .ctz,
        .popcnt,
        .bswap,
        .bit_reverse,
        .neg,
        .bit_not,
        .fneg,
        .fabs,
        .fsqrt,
        .ffloor,
        .fceil,
        .ftrunc,
        .fround,
        .fround_even,
        .fexp,
        .vmovemask,
        .zext,
        .sext,
        .trunc,
        .bitcast,
        .int_to_float_s,
        .int_to_float_u,
        .float_to_int_s,
        .float_to_int_u,
        .float_cast,
        .f16_to_f32,
        .f32_to_f16,
        .float_to_f16,
        .ptr_to_int,
        .int_to_ptr,
        .call_ret2,
        => .{ .un = .{ .a = @fromBackingInt(try r.readInt(u32)) } },

        .a64_sha256su0,
        .a64_aese,
        .a64_aesd,
        .a64_pmull,
        .a64_pmull2,
        .a64_tbl,
        .a64_ext12,
        .add,
        .sub,
        .mul,
        .mul_hi_u,
        .mul_hi_s,
        .div_u,
        .div_s,
        .rem_u,
        .rem_s,
        .bit_and,
        .bit_or,
        .bit_xor,
        .shl,
        .shr_u,
        .shr_s,
        .rotl,
        .rotr,
        .ptr_add,
        .fadd,
        .fsub,
        .fmul,
        .fdiv,
        .fmin,
        .fmax,
        .vshufb,
        .x86_crc32,
        .gpu_pack_f16x2,
        => .{ .bin = .{
            .a = @fromBackingInt(try r.readInt(u32)),
            .b = @fromBackingInt(try r.readInt(u32)),
        } },

        .a64_sha256su1, .a64_sha256h, .a64_sha256h2, .fma, .gpu_pk_fma_f16 => .{ .fma = .{
            .a = @fromBackingInt(try r.readInt(u32)),
            .b = @fromBackingInt(try r.readInt(u32)),
            .c = @fromBackingInt(try r.readInt(u32)),
        } },
        .load => .{ .load = .{
            .ptr = @fromBackingInt(try r.readInt(u32)),
            .off = try r.readInt(i32),
            .flags = try decodeMemFlags(try r.readInt(u16)),
        } },
        .store => .{ .store = .{
            .ptr = @fromBackingInt(try r.readInt(u32)),
            .val = @fromBackingInt(try r.readInt(u32)),
            .off = try r.readInt(i32),
            .flags = try decodeMemFlags(try r.readInt(u16)),
        } },
        .memcpy, .memmove, .memset => .{ .mem_op = .{
            .dst = @fromBackingInt(try r.readInt(u32)),
            .src_or_byte = @fromBackingInt(try r.readInt(u32)),
            .len = @fromBackingInt(try r.readInt(u32)),
            .flags = try decodeMemFlags(try r.readInt(u16)),
        } },
        .vsplat => .{ .vsplat = .{
            .elem = try decodeEnum(ir.VecElem, try r.readByte()),
            .a = @fromBackingInt(try r.readInt(u32)),
        } },
        .vbin => .{ .vbin = .{
            .op = try decodeEnum(ir.VecBinOp, try r.readByte()),
            .elem = try decodeEnum(ir.VecElem, try r.readByte()),
            .a = @fromBackingInt(try r.readInt(u32)),
            .b = @fromBackingInt(try r.readInt(u32)),
        } },
        .vreduce => .{ .vred = .{
            .op = try decodeEnum(ir.VecRedOp, try r.readByte()),
            .elem = try decodeEnum(ir.VecElem, try r.readByte()),
            .a = @fromBackingInt(try r.readInt(u32)),
        } },
        .vextract => .{ .vextract = .{
            .elem = try decodeEnum(ir.VecElem, try r.readByte()),
            .lane = try r.readByte(),
            .a = @fromBackingInt(try r.readInt(u32)),
        } },
        .vinsert => .{ .vinsert = .{
            .elem = try decodeEnum(ir.VecElem, try r.readByte()),
            .lane = try r.readByte(),
            .vec = @fromBackingInt(try r.readInt(u32)),
            .val = @fromBackingInt(try r.readInt(u32)),
        } },
        .vload_ext => blk: {
            const src_elem = try decodeEnum(ir.VecElem, try r.readByte());
            const dst_elem = try decodeEnum(ir.VecElem, try r.readByte());
            const signed_b = try r.readByte();
            if (signed_b > 1) return error.InvalidIrPayload;
            const flags = try decodeMemFlags(try r.readInt(u16));
            const ptr: ir.InstId = @fromBackingInt(try r.readInt(u32));
            const off = try r.readInt(i32);
            break :blk .{ .vload_ext = .{
                .src_elem = src_elem,
                .dst_elem = dst_elem,
                .signed = signed_b != 0,
                .flags = flags,
                .ptr = ptr,
                .off = off,
            } };
        },
        .vfma, .vdp => .{ .vfma = .{
            .elem = try decodeEnum(ir.VecElem, try r.readByte()),
            .a = @fromBackingInt(try r.readInt(u32)),
            .b = @fromBackingInt(try r.readInt(u32)),
            .c = @fromBackingInt(try r.readInt(u32)),
        } },
        .vdot => blk: {
            const signed_b = try r.readByte();
            if (signed_b > 1) return error.InvalidIrPayload;
            break :blk .{ .vdot = .{
                .signed = signed_b != 0,
                .a = @fromBackingInt(try r.readInt(u32)),
                .b = @fromBackingInt(try r.readInt(u32)),
                .acc = @fromBackingInt(try r.readInt(u32)),
            } };
        },
        .a64_crc32 => blk: {
            const cast_b = try r.readByte();
            if (cast_b > 1) return error.InvalidIrPayload;
            break :blk .{ .crc32 = .{
                .castagnoli = cast_b != 0,
                .a = @fromBackingInt(try r.readInt(u32)),
                .b = @fromBackingInt(try r.readInt(u32)),
            } };
        },
        .vun => .{ .vun = .{
            .op = try decodeEnum(ir.VecUnOp, try r.readByte()),
            .elem = try decodeEnum(ir.VecElem, try r.readByte()),
            .a = @fromBackingInt(try r.readInt(u32)),
        } },
        .valignr, .x86_pclmulqdq => .{ .valignr = .{
            .imm = try r.readByte(),
            .a = @fromBackingInt(try r.readInt(u32)),
            .b = @fromBackingInt(try r.readInt(u32)),
        } },
        .vshift => blk: {
            const sop = try decodeEnum(ir.VecShiftOp, try r.readByte());
            const elem = try decodeEnum(ir.VecElem, try r.readByte());
            const per_lane_b = try r.readByte();
            if (per_lane_b > 1) return error.InvalidIrPayload;
            break :blk .{ .vshift = .{
                .op = sop,
                .elem = elem,
                .per_lane = per_lane_b != 0,
                .a = @fromBackingInt(try r.readInt(u32)),
                .cnt = @fromBackingInt(try r.readInt(u32)),
            } };
        },
        .vstore_trunc => .{ .vstore_trunc = .{
            .src_elem = try decodeEnum(ir.VecElem, try r.readByte()),
            .dst_elem = try decodeEnum(ir.VecElem, try r.readByte()),
            .flags = try decodeMemFlags(try r.readInt(u16)),
            .ptr = @fromBackingInt(try r.readInt(u32)),
            .val = @fromBackingInt(try r.readInt(u32)),
            .off = try r.readInt(i32),
        } },
        .vrev => .{ .vrev = .{
            .elem = try decodeEnum(ir.VecElem, try r.readByte()),
            .a = @fromBackingInt(try r.readInt(u32)),
        } },
        .vinterleave_lo, .vinterleave_hi => .{ .vinterleave = .{
            .elem = try decodeEnum(ir.VecElem, try r.readByte()),
            .a = @fromBackingInt(try r.readInt(u32)),
            .b = @fromBackingInt(try r.readInt(u32)),
        } },
        .prefetch => blk: {
            const ptr: ir.InstId = @fromBackingInt(try r.readInt(u32));
            const rw_b = try r.readByte();
            const loc_b = try r.readByte();
            const cache_b = try r.readByte();
            if (rw_b > 1 or loc_b > 3 or cache_b > 1) return error.InvalidIrPayload;
            break :blk .{ .prefetch = .{
                .ptr = ptr,
                .rw = @intCast(rw_b),
                .locality = @intCast(loc_b),
                .cache = @intCast(cache_b),
            } };
        },
        .x86_aes => .{ .x86_aes = .{
            .op = try decodeEnum(ir.X86AesOp, try r.readByte()),
            .imm = try r.readByte(),
            .a = @fromBackingInt(try r.readInt(u32)),
            .b = @fromBackingInt(try r.readInt(u32)),
        } },
        .x86_sha256 => .{ .x86_sha256 = .{
            .op = try decodeEnum(ir.X86Sha256Op, try r.readByte()),
            .a = @fromBackingInt(try r.readInt(u32)),
            .b = @fromBackingInt(try r.readInt(u32)),
            .c = @fromBackingInt(try r.readInt(u32)),
        } },
        .vcmp => blk: {
            const elem = try decodeEnum(ir.VecElem, try r.readByte());
            const is_float_b = try r.readByte();
            if (is_float_b > 1) return error.InvalidIrPayload;
            const cond = try r.readByte();
            if (is_float_b != 0) {
                _ = try decodeEnum(ir.FCmpCond, cond);
            } else {
                _ = try decodeEnum(ir.ICmpCond, cond);
            }
            break :blk .{ .vcmp = .{
                .elem = elem,
                .is_float = is_float_b != 0,
                .cond = cond,
                .a = @fromBackingInt(try r.readInt(u32)),
                .b = @fromBackingInt(try r.readInt(u32)),
            } };
        },
        .vselect => .{ .vselect = .{
            .elem = try decodeEnum(ir.VecElem, try r.readByte()),
            .mask = @fromBackingInt(try r.readInt(u32)),
            .t = @fromBackingInt(try r.readInt(u32)),
            .f = @fromBackingInt(try r.readInt(u32)),
        } },
        .vshift_imm => .{ .vshift_imm = .{
            .op = try decodeEnum(ir.VecShiftOp, try r.readByte()),
            .elem = try decodeEnum(ir.VecElem, try r.readByte()),
            .amt = try r.readByte(),
            .a = @fromBackingInt(try r.readInt(u32)),
        } },
        .icmp => .{ .icmp = .{
            .cond = try decodeEnum(ir.ICmpCond, try r.readByte()),
            .a = @fromBackingInt(try r.readInt(u32)),
            .b = @fromBackingInt(try r.readInt(u32)),
        } },
        .fcmp => .{ .fcmp = .{
            .cond = try decodeEnum(ir.FCmpCond, try r.readByte()),
            .a = @fromBackingInt(try r.readInt(u32)),
            .b = @fromBackingInt(try r.readInt(u32)),
        } },
        .select => .{ .select = .{
            .cond = @fromBackingInt(try r.readInt(u32)),
            .t = @fromBackingInt(try r.readInt(u32)),
            .f = @fromBackingInt(try r.readInt(u32)),
        } },
        .gpu_builtin => .{ .gpu_builtin = try decodeEnum(ir.GpuBuiltin, try r.readByte()) },
        .gpu_push_const => .{ .gpu_push_const = try r.readInt(u32) },
        .gpu_barrier => .{ .gpu_barrier = try decodeEnum(ir.GpuBarrierKind, try r.readByte()) },
        .gpu_subgroup => .{ .gpu_subgroup = .{
            .op = try decodeEnum(ir.GpuSubgroupOp, try r.readByte()),
            .a = @fromBackingInt(try r.readInt(u32)),
        } },
        .gpu_mma => .{ .gpu_mma = .{
            .kind = try decodeEnum(ir.GpuMmaKind, try r.readByte()),
            .args = .{ .start = try r.readInt(u32), .len = try r.readInt(u32) },
        } },
        .gpu_mma_extract => .{ .gpu_mma_extract = .{
            .mma = @fromBackingInt(try r.readInt(u32)),
            .lane = try r.readByte(),
        } },
        .gpu_cp_async => .{ .gpu_cp_async = .{
            .dst_shared = @fromBackingInt(try r.readInt(u32)),
            .src_global = @fromBackingInt(try r.readInt(u32)),
            .mode = try decodeEnum(ir.GpuCpAsyncMode, try r.readByte()),
        } },
        .gpu_cp_async_ctl => .{ .gpu_cp_async_ctl = .{
            .op = try decodeEnum(ir.GpuCpAsyncCtl, try r.readByte()),
            .count = try r.readByte(),
        } },
        .gpu_ldmatrix => .{ .gpu_ldmatrix = .{
            .ptr = @fromBackingInt(try r.readInt(u32)),
            .kind = try decodeEnum(ir.GpuLdMatrixKind, try r.readByte()),
        } },
        .gpu_ldmatrix_extract => .{ .gpu_ldmatrix_extract = .{
            .tok = @fromBackingInt(try r.readInt(u32)),
            .lane = try r.readByte(),
        } },
        .gpu_atomic => .{ .gpu_atomic = .{
            .op = try decodeEnum(ir.GpuAtomicOp, try r.readByte()),
            .flags = try decodeMemFlags(try r.readInt(u16)),
            .ptr = @fromBackingInt(try r.readInt(u32)),
            .val = @fromBackingInt(try r.readInt(u32)),
        } },
        .atomic_rmw => .{ .atomic_rmw = .{
            .op = try decodeEnum(ir.AtomicRmwOp, try r.readByte()),
            .flags = try decodeMemFlags(try r.readInt(u16)),
            .ptr = @fromBackingInt(try r.readInt(u32)),
            .val = @fromBackingInt(try r.readInt(u32)),
        } },
        .atomic_cmpxchg => blk: {
            const weak_b = try r.readByte();
            if (weak_b > 1) return error.InvalidIrPayload;
            break :blk .{ .atomic_cmpxchg = .{
                .is_weak = weak_b != 0,
                .flags = try decodeMemFlags(try r.readInt(u16)),
                .ptr = @fromBackingInt(try r.readInt(u32)),
                .expected = @fromBackingInt(try r.readInt(u32)),
                .new_val = @fromBackingInt(try r.readInt(u32)),
            } };
        },
        .call, .call_indirect => blk: {
            const sym_kind = try decodeEnum(ir.SymKind, try r.readByte());
            const sym_id = try r.readInt(u32);
            const args_start = try r.readInt(u32);
            const args_len = try r.readInt(u32);
            const cc = try r.readByte();
            const nocapture_mask = try r.readInt(u32);
            const cflags_raw = try r.readByte();
            if ((cflags_raw & ~@as(u8, 0x07)) != 0) return error.InvalidIrPayload;
            const fp_raw = try r.readByte();
            if (fp_raw != 0xff and fp_raw > 8) return error.InvalidIrPayload;
            break :blk .{ .call = .{
                .sym_kind = sym_kind,
                .sym_id = sym_id,
                .args = .{ .start = args_start, .len = args_len },
                .cc = cc,
                .nocapture_mask = nocapture_mask,
                .flags = @bitCast(cflags_raw),
                .sysv_varargs_fp_count = @fromBackingInt(fp_raw),
            } };
        },
        .jmp => .{ .jmp = .{
            .target = @fromBackingInt(try r.readInt(u32)),
            .args = .{ .start = try r.readInt(u32), .len = try r.readInt(u32) },
        } },
        .br_if => .{ .br_if = .{
            .cond = @fromBackingInt(try r.readInt(u32)),
            .payload = try r.readInt(u32),
        } },
        .br_table => .{ .br_table = .{
            .val = @fromBackingInt(try r.readInt(u32)),
            .payload = try r.readInt(u32),
        } },
        .ret => .{ .ret = .{
            .vals = .{ .start = try r.readInt(u32), .len = try r.readInt(u32) },
        } },
    };
}

// ============================================================================
// Plugin Discovery & Subprocess Execution (`AccelSeam`)
// ============================================================================

/// Returns `true` iff `path` resolves to an existing, non-directory executable file.
fn isExecutableFile(io: std.Io, path: []const u8) bool {
    if (path.len == 0) return false;
    const st = std.Io.Dir.cwd().statFile(io, path, .{}) catch return false;
    if (st.kind != .file) return false;
    if (builtin.os.tag != .windows) {
        std.Io.Dir.cwd().access(io, path, .{ .execute = true }) catch return false;
    }
    return true;
}

fn setDiag(gpa: Allocator, diag_out: ?*?[]u8, msg: []const u8) Allocator.Error!void {
    const slot = diag_out orelse return;
    if (slot.*) |prev| {
        gpa.free(prev);
        slot.* = null;
    }
    if (msg.len == 0) return;
    slot.* = try gpa.dupe(u8, msg);
}

/// Streams `bytes` into `stdin_file` and unconditionally closes the write end so the
/// child observes EOF. Runs concurrently with stdout/stderr draining to avoid pipe
/// deadlocks on requests larger than the OS pipe buffer; ignores write errors (such
/// as `BrokenPipe`) when the plugin exits early.
fn writeStdinAndClose(io: std.Io, stdin_file: std.Io.File, bytes: []const u8) void {
    defer stdin_file.close(io);
    var write_buf: [4096]u8 = undefined;
    var writer = stdin_file.writer(io, &write_buf);
    writer.interface.writeAll(bytes) catch return;
    writer.interface.flush() catch return;
}

/// Captures up to `max_bytes` of `stderr_r.buffered()` into `dst` and discards all
/// buffered bytes from `stderr_r` so `MultiReader` drains stderr to EOF in O(1) RAM.
fn drainStderrCapped(
    gpa: Allocator,
    stderr_r: *std.Io.Reader,
    dst: *std.ArrayListUnmanaged(u8),
    max_bytes: usize,
) Allocator.Error!void {
    const avail = stderr_r.buffered();
    if (avail.len == 0) return;
    if (dst.items.len < max_bytes) {
        const take_n = @min(avail.len, max_bytes - dst.items.len);
        try dst.appendSlice(gpa, avail[0..take_n]);
    }
    stderr_r.toss(avail.len);
}

/// Process-isolated external accelerator plugin seam.
///
/// Discovery order:
/// 1. `ZEST_ACCEL_BIN` environment variable (if set and non-empty; explicit
///    override never silently falls through to `PATH` if invalid/missing).
/// 2. Sibling `zest-accel` next to the running `zest` executable.
/// 3. `PATH` directory scan for `zest-accel` (`zest-accel.exe` on Windows).
pub const AccelSeam = struct {
    /// Resolves the `zest-accel` plugin binary path, or returns `null` when absent.
    ///
    /// Caller owns the returned slice and must free it with `gpa`.
    pub fn resolveBinary(
        gpa: Allocator,
        io: std.Io,
        environ_map: *const std.process.Environ.Map,
    ) Allocator.Error!?[]u8 {
        // 1. Explicit `ZEST_ACCEL_BIN` override.
        if (environ_map.get("ZEST_ACCEL_BIN")) |override| {
            if (override.len > 0) {
                if (isExecutableFile(io, override)) {
                    return try gpa.dupe(u8, override);
                }
                return null;
            }
        }

        // 2. Sibling next to the currently running `zest` binary.
        var exe_dir_buf: [std.fs.max_path_bytes]u8 = undefined;
        if (std.process.executableDirPath(io, &exe_dir_buf)) |dir_len| {
            const candidate = try std.fs.path.join(gpa, &.{ exe_dir_buf[0..dir_len], PLUGIN_EXE_NAME });
            if (isExecutableFile(io, candidate)) return candidate;
            gpa.free(candidate);
        } else |_| {}

        // 3. Standard `PATH` lookup.
        if (environ_map.get("PATH")) |path_env| {
            var it = std.mem.splitScalar(u8, path_env, std.fs.path.delimiter);
            while (it.next()) |dir| {
                if (dir.len == 0) continue;
                const candidate = try std.fs.path.join(gpa, &.{ dir, PLUGIN_EXE_NAME });
                if (isExecutableFile(io, candidate)) return candidate;
                gpa.free(candidate);
            }
        }

        return null;
    }

    /// Discovers `zest-accel` and compiles `req` over the `ZACC`/`ZACR` v1 pipe protocol.
    ///
    /// When `zest-accel` is not installed (default Open-Core build), populates
    /// `diag_out` with `NOT_INSTALLED_MSG` and returns `error.AccelPluginNotInstalled`.
    pub fn compileKernel(
        gpa: Allocator,
        io: std.Io,
        environ_map: *const std.process.Environ.Map,
        req: *const Request,
        diag_out: ?*?[]u8,
    ) CompileError![]u8 {
        const bin_path = (try resolveBinary(gpa, io, environ_map)) orelse {
            try setDiag(gpa, diag_out, NOT_INSTALLED_MSG);
            return error.AccelPluginNotInstalled;
        };
        defer gpa.free(bin_path);
        return compileKernelWithBinary(gpa, io, bin_path, req, diag_out);
    }

    /// Spawns `bin_path compile --abi=1`, streams the `ZACC` v1 envelope to stdin
    /// concurrently with draining stdout/stderr, validates the `ZACR` v1 response
    /// under default protocol size caps, and returns the compiled artifact bytes.
    pub fn compileKernelWithBinary(
        gpa: Allocator,
        io: std.Io,
        bin_path: []const u8,
        req: *const Request,
        diag_out: ?*?[]u8,
    ) CompileError![]u8 {
        return compileKernelWithBinaryLimits(gpa, io, bin_path, req, diag_out, .{});
    }

    /// Same as `compileKernelWithBinary`, with explicit `PipeLimits` for testing
    /// response-size and stderr-cap enforcement without allocating 64 MiB buffers.
    ///
    /// Concurrency & teardown invariants (LIFO `defer` order):
    /// 1. Inner `mr.deinit()` ALWAYS cancels active `MultiReader` batch reads before
    ///    any pipe FD is closed by `child.kill(io)` or `child.wait(io)`.
    /// 2. On early return (`ResponseTooLarge` or read error), `child.kill(io)` runs
    ///    next so a blocked stdin writer unblocks with `BrokenPipe`.
    /// 3. `stdin_future.await(io)` joins the writer task before `gpa.free(req_bytes)`.
    pub fn compileKernelWithBinaryLimits(
        gpa: Allocator,
        io: std.Io,
        bin_path: []const u8,
        req: *const Request,
        diag_out: ?*?[]u8,
        limits: PipeLimits,
    ) CompileError![]u8 {
        const req_bytes = try encodeRequest(gpa, req);
        defer gpa.free(req_bytes);

        const argv = [_][]const u8{ bin_path, "compile", "--abi=1" };
        var child = std.process.spawn(io, .{
            .argv = &argv,
            .stdin = .pipe,
            .stdout = .pipe,
            .stderr = .pipe,
            .create_no_window = true,
        }) catch |err| {
            const msg = try std.fmt.allocPrint(gpa, "failed to launch zest-accel '{s}': {t}", .{ bin_path, err });
            defer gpa.free(msg);
            try setDiag(gpa, diag_out, msg);
            return error.AccelProcessFailed;
        };

        var stdin_future: ?std.Io.Future(void) = null;
        defer if (stdin_future) |*f| f.await(io);
        defer child.kill(io);

        // Transfer ownership of `child.stdin` to the concurrent writer task so
        // `child.kill` never double-closes it and large requests never deadlock
        // against plugin stderr/stdout output.
        const stdin_file = child.stdin.?;
        child.stdin = null;
        if (io.concurrent(writeStdinAndClose, .{ io, stdin_file, req_bytes })) |fut| {
            stdin_future = fut;
        } else |_| {
            writeStdinAndClose(io, stdin_file, req_bytes);
        }

        var stdout_bytes: []u8 = &.{};
        defer gpa.free(stdout_bytes);
        var stderr_cap_buf: std.ArrayListUnmanaged(u8) = .empty;
        defer stderr_cap_buf.deinit(gpa);

        // Scoped block guarantees `mr.deinit()` runs BEFORE `child.kill(io)` / `child.wait(io)`.
        {
            var mr_buf: std.Io.File.MultiReader.Buffer(2) = undefined;
            var mr: std.Io.File.MultiReader = undefined;
            mr.init(gpa, io, mr_buf.toStreams(), &.{ child.stdout.?, child.stderr.? });
            defer mr.deinit();

            const stdout_r = mr.reader(0);
            const stderr_r = mr.reader(1);
            var stdout_too_large = false;

            while (mr.fill(4096, .none)) |_| {
                try drainStderrCapped(gpa, stderr_r, &stderr_cap_buf, limits.max_stderr_bytes);
                if (stdout_r.buffered().len > limits.max_response_bytes) {
                    stdout_too_large = true;
                    break;
                }
            } else |err| switch (err) {
                error.EndOfStream => {},
                else => {
                    try setDiag(gpa, diag_out, "I/O error reading response from zest-accel");
                    return error.AccelProcessFailed;
                },
            }
            try drainStderrCapped(gpa, stderr_r, &stderr_cap_buf, limits.max_stderr_bytes);

            if (stdout_too_large) {
                try setDiag(gpa, diag_out, "zest-accel response exceeded maximum allowed size");
                return error.ResponseTooLarge;
            }

            mr.checkAnyError() catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                else => {
                    try setDiag(gpa, diag_out, "I/O error draining zest-accel streams");
                    return error.AccelProcessFailed;
                },
            };

            stdout_bytes = try mr.toOwnedSlice(0);
        }

        // Join concurrent stdin writer before reaping child.
        if (stdin_future) |*f| {
            f.await(io);
            stdin_future = null;
        }

        const term = child.wait(io) catch {
            try setDiag(gpa, diag_out, "failed waiting for zest-accel child process");
            return error.AccelProcessFailed;
        };

        const stderr_bytes = stderr_cap_buf.items;

        // If the child exited non-zero without producing a `ZACR` envelope, report stderr/exit code.
        const has_zacr_magic = stdout_bytes.len >= 4 and std.mem.eql(u8, stdout_bytes[0..4], &RESPONSE_MAGIC);
        if (!term.success() and !has_zacr_magic) {
            if (stderr_bytes.len > 0) {
                try setDiag(gpa, diag_out, std.mem.trimEnd(u8, stderr_bytes, "\r\n"));
            } else {
                var msg_buf: std.Io.Writer.Allocating = .init(gpa);
                defer msg_buf.deinit();
                msg_buf.writer.print("zest-accel {f}", .{term}) catch return error.OutOfMemory;
                try setDiag(gpa, diag_out, msg_buf.written());
            }
            return error.AccelProcessFailed;
        }

        var decoded = decodeResponse(gpa, stdout_bytes) catch |err| {
            if (stderr_bytes.len > 0) {
                try setDiag(gpa, diag_out, std.mem.trimEnd(u8, stderr_bytes, "\r\n"));
            }
            return err;
        };
        errdefer decoded.deinit(gpa);

        if (decoded.diag_msg.len > 0) {
            try setDiag(gpa, diag_out, decoded.diag_msg);
        }

        switch (decoded.status) {
            .ok => {
                if (!term.success()) {
                    if (decoded.diag_msg.len == 0) {
                        if (stderr_bytes.len > 0) {
                            try setDiag(gpa, diag_out, std.mem.trimEnd(u8, stderr_bytes, "\r\n"));
                        } else {
                            var msg_buf: std.Io.Writer.Allocating = .init(gpa);
                            defer msg_buf.deinit();
                            msg_buf.writer.print("zest-accel returned status ok but {f}", .{term}) catch return error.OutOfMemory;
                            try setDiag(gpa, diag_out, msg_buf.written());
                        }
                    }
                    return error.AccelProcessFailed;
                }
                const artifact = decoded.artifact_bytes;
                gpa.free(decoded.diag_msg);
                return artifact;
            },
            .unsupported => return error.AccelUnsupported,
            .invalid_ir => return error.AccelInvalidIr,
            .license_required => return error.AccelLicenseRequired,
            .internal_error => return error.AccelInternalError,
        }
    }
};
