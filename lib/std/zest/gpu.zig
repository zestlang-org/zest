//! Open-Core stub module for `std.zest.gpu`.
//!
//! ## Why this exists
//! Public Zest (`v0.4.0`) ships a zero-LLVM CPU compiler (`x86_64` and `aarch64`)
//! and safe Core `.zest` runtime primitives (`Arena`, `SlotMap`, `Uring`, `Kqueue`,
//! `Iocp`, `SimIo`, `pprof`). GPU and accelerator compilation (PTX, AMDGCN, Metal
//! MSL, SPIR-V, TPU) and accelerator runtimes are delivered via the external
//! `zest-accel` plugin across the versioned `ZACC` / `ZACR` v1 binary seam
//! (`docs/reference/zest-accel-seam.md`).
//!
//! Keeping this stub module at `std.zest.gpu` lets callers probe availability at
//! comptime (`std.zest.gpu.available`) and inspect the compiler's `ZACC` ABI
//! version (`std.zest.gpu.accel_abi_version`) without failing imports on systems
//! where `zest-accel` is not installed.

const std = @import("../std.zig");

/// `false` in the Open-Core Zest distribution without the `zest-accel` runtime.
pub const available: bool = false;

/// Binary wire protocol version spoken by `zest` when invoking `zest-accel compile --abi=1`.
pub const accel_abi_version: u16 = 1;

/// Canonical error returned when GPU/accelerator support is invoked without `zest-accel`.
pub const Error = error{
    AccelPluginNotInstalled,
};

/// Human-readable guidance matching the compiler's `accel_seam.NOT_INSTALLED_MSG`.
pub const not_installed_message: []const u8 =
    "GPU/accelerator compilation requires the 'zest-accel' plugin (not found). Set ZEST_ACCEL_BIN or install zest-accel.";

/// Accelerator targets supported by the `ZACC` v1 plugin protocol.
pub const TargetKind = enum(u8) {
    ptx = 0,
    amdgcn = 1,
    msl = 2,
    spirv = 3,
    tpu = 4,
};

/// Helper for callers that want an explicit error when `zest-accel` is absent.
pub fn requireAvailable() Error!void {
    return error.AccelPluginNotInstalled;
}

test "std.zest.gpu Open-Core stub contract" {
    try std.testing.expect(!available);
    try std.testing.expectEqual(@as(u16, 1), accel_abi_version);
    try std.testing.expectError(error.AccelPluginNotInstalled, requireAvailable());
    try std.testing.expect(std.mem.indexOf(u8, not_installed_message, "zest-accel") != null);
}
