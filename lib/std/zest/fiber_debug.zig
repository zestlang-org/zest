//! Zero-overhead, ABI-stable debug registry for Zest async fibers (`zest dap`).
//!
//! Why: Cooperative async fibers (`std.zest.SimIo`, `std.zest.Uring`) multiplex
//! many logical tasks onto 1..N OS threads. Standard OS-thread debuggers only see
//! the currently active fiber on each OS thread while every parked fiber is
//! invisible inside user-space scheduler memory. Exporting a tiny, flat, fixed-
//! stride symbol (`__zest_debug_fiber_registry`) lets `zest dap` (and external
//! debuggers) inspect EVERY active and parked fiber, its exact wait reason and
//! target, its saved SP/FP/IP stack frame chain, and its spawn site with zero
//! heap allocations on the hot path.
//!
//! How:
//! - `__zest_debug_fiber_registry` is a 40-byte `.data` header carrying a magic
//!   tag (`"ZESTFIB1"`), ABI version (`1`), `slot_count`, `entry_stride` (`128`),
//!   `active_fiber_id`, and `entries_ptr` (populated lazily on first fiber
//!   registration so `.bss` backing storage stays zero-cost on disk and 0 RSS
//!   until fibers actually run).
//! - Each `FiberEntry` is a 128-byte (2 cache lines) `extern struct` updated via
//!   atomic scalar stores on fiber spawn, context switch, wait-state transition,
//!   and teardown.

const std = @import("../std.zig");
const builtin = @import("builtin");
const Io = std.Io;

/// Magic signature (`"ZESTFIB1"` in big-endian ASCII) validating the registry header.
pub const magic: u64 = 0x5A45_5354_4649_4231;

/// ABI version of `FiberRegistryHeader` and `FiberEntry`.
pub const version: u32 = 1;

/// Maximum number of concurrent fiber debug slots tracked in the flat `.bss` table.
pub const max_slots: u32 = 256;

/// Maximum inline UTF-8 bytes stored for a fiber's optional human-readable name.
pub const max_name_bytes: usize = 48;

/// Execution / suspension state of a tracked async fiber.
pub const State = enum(u8) {
    empty = 0,
    running = 1,
    ready = 2,
    waiting_io = 3,
    waiting_timer = 4,
    waiting_channel = 5,
    waiting_await = 6,
    completed = 7,
};

/// Semantic category describing what resource a parked fiber is waiting on.
pub const WaitKind = enum(u8) {
    none = 0,
    io_fd = 1,
    timer_ns = 2,
    futex_or_channel = 3,
    await_fiber = 4,
    await_group = 5,
};

/// Flat, ABI-stable 128-byte per-fiber metadata entry read directly from target
/// process memory by `zest dap`.
pub const FiberEntry = extern struct {
    /// Monotonic or scheduler-assigned fiber identifier (`0` = root/main fiber).
    id: u64 = 0,
    /// `State` enum integer value (`0` = unoccupied slot).
    state: u8 = 0,
    /// `WaitKind` enum integer value.
    wait_kind: u8 = 0,
    _pad0: u16 = 0,
    /// Optional explicit 1-based spawn source line (0 => resolve from `spawn_pc` via DWARF).
    spawn_line: u32 = 0,
    /// Resource identifier for `wait_kind` (fd, timer deadline ns, futex address, or awaited fiber ID).
    wait_target: u64 = 0,
    /// Saved stack pointer (`rsp` on x86_64, `sp` on aarch64/riscv64) captured on park.
    saved_sp: u64 = 0,
    /// Saved frame pointer (`rbp` on x86_64, `x29` on aarch64, `s0` on riscv64) captured on park.
    saved_fp: u64 = 0,
    /// Saved instruction pointer (`rip` on x86_64, `pc` on aarch64/riscv64) captured on park.
    saved_ip: u64 = 0,
    /// Return address captured at the fiber spawn call site for automatic DWARF source resolution.
    spawn_pc: u64 = 0,
    /// Optional pointer to UTF-8 spawn source filename bytes in target address space (`0` if unset).
    spawn_file_ptr: u64 = 0,
    /// Byte length of `spawn_file_ptr` (`0` if unset).
    spawn_file_len: u32 = 0,
    /// Byte length of the inline `name` UTF-8 slice (`<= max_name_bytes`).
    name_len: u32 = 0,
    /// Optional inline UTF-8 fiber name (not required to be NUL-terminated).
    name: [max_name_bytes]u8 = @splat(0),
    /// Reserved for future ABI-compatible extensions.
    _reserved: u64 = 0,
};

/// Flat, ABI-stable 40-byte header exported as symbol `__zest_debug_fiber_registry`.
pub const FiberRegistryHeader = extern struct {
    magic: u64 = magic,
    version: u32 = version,
    slot_count: u32 = max_slots,
    entry_stride: u32 = @sizeOf(FiberEntry),
    _pad0: u32 = 0,
    active_fiber_id: u64 = 0,
    entries_ptr: u64 = 0,
};

comptime {
    if (@sizeOf(FiberRegistryHeader) != 40) @compileError("FiberRegistryHeader ABI size mismatch");
    if (@sizeOf(FiberEntry) != 128) @compileError("FiberEntry ABI size mismatch");
    if (@offsetOf(FiberRegistryHeader, "active_fiber_id") != 24) @compileError("active_fiber_id ABI offset mismatch");
    if (@offsetOf(FiberRegistryHeader, "entries_ptr") != 32) @compileError("entries_ptr ABI offset mismatch");
    if (@offsetOf(FiberEntry, "saved_sp") != 24) @compileError("saved_sp ABI offset mismatch");
    if (@offsetOf(FiberEntry, "saved_fp") != 32) @compileError("saved_fp ABI offset mismatch");
    if (@offsetOf(FiberEntry, "saved_ip") != 40) @compileError("saved_ip ABI offset mismatch");
    if (@offsetOf(FiberEntry, "spawn_pc") != 48) @compileError("spawn_pc ABI offset mismatch");
    if (@offsetOf(FiberEntry, "name") != 72) @compileError("name ABI offset mismatch");
}

/// Exported debug anchor located by `zest dap` via ELF/Mach-O/PE symbol tables.
pub export var __zest_debug_fiber_registry: FiberRegistryHeader = .{};

/// Zero-initialized `.bss` backing array for up to `max_slots` concurrent fibers
/// (0 bytes on disk, 0 RSS pages until fibers actually register).
var __zest_debug_fiber_entries: [max_slots]FiberEntry = @splat(.{});

/// Normalized architecture-independent saved register triple extracted from `Io.fiber.Context`.
pub const SavedRegs = struct {
    sp: u64 = 0,
    fp: u64 = 0,
    ip: u64 = 0,
};

/// Extracts `(sp, fp, ip)` from a platform `std.Io.fiber.Context`.
pub inline fn extractContext(ctx: *const Io.fiber.Context) SavedRegs {
    if (comptime !Io.fiber.supported) return .{};
    return switch (builtin.cpu.arch) {
        .x86_64 => .{ .sp = ctx.rsp, .fp = ctx.rbp, .ip = ctx.rip },
        .aarch64, .riscv64 => .{ .sp = ctx.sp, .fp = ctx.fp, .ip = ctx.pc },
        else => .{},
    };
}

/// Lazily publishes `__zest_debug_fiber_entries` address into the exported header.
pub inline fn ensureInitialized() void {
    if (@atomicLoad(u64, &__zest_debug_fiber_registry.entries_ptr, .monotonic) == 0) {
        const ptr_addr: u64 = @intFromPtr(&__zest_debug_fiber_entries[0]);
        @atomicStore(u64, &__zest_debug_fiber_registry.entries_ptr, ptr_addr, .release);
    }
}

/// Registers a newly created (or root) fiber in `slot_idx` with zero allocations.
pub inline fn registerFiber(
    slot_idx: u32,
    id: u64,
    state: State,
    regs: SavedRegs,
    spawn_pc: u64,
    name: []const u8,
) void {
    ensureInitialized();
    if (slot_idx >= max_slots) return;
    const entry = &__zest_debug_fiber_entries[slot_idx];
    @atomicStore(u64, &entry.id, id, .monotonic);
    @atomicStore(u8, &entry.wait_kind, @intFromEnum(WaitKind.none), .monotonic);
    @atomicStore(u64, &entry.wait_target, 0, .monotonic);
    @atomicStore(u64, &entry.saved_sp, regs.sp, .monotonic);
    @atomicStore(u64, &entry.saved_fp, regs.fp, .monotonic);
    @atomicStore(u64, &entry.saved_ip, regs.ip, .monotonic);
    @atomicStore(u64, &entry.spawn_pc, spawn_pc, .monotonic);
    @atomicStore(u64, &entry.spawn_file_ptr, 0, .monotonic);
    @atomicStore(u32, &entry.spawn_file_len, 0, .monotonic);
    @atomicStore(u32, &entry.spawn_line, 0, .monotonic);
    writeName(entry, name);
    @atomicStore(u8, &entry.state, @intFromEnum(state), .release);
    if (state == .running) {
        @atomicStore(u64, &__zest_debug_fiber_registry.active_fiber_id, id, .release);
    }
}

/// Updates a parked or yielded fiber's saved registers and wait metadata right after
/// `Io.fiber.contextSwitch` has populated `ctx`.
pub inline fn updateParked(
    slot_idx: u32,
    state: State,
    wait_kind: WaitKind,
    wait_target: u64,
    regs: SavedRegs,
) void {
    if (slot_idx >= max_slots) return;
    const entry = &__zest_debug_fiber_entries[slot_idx];
    @atomicStore(u64, &entry.saved_sp, regs.sp, .monotonic);
    @atomicStore(u64, &entry.saved_fp, regs.fp, .monotonic);
    @atomicStore(u64, &entry.saved_ip, regs.ip, .monotonic);
    @atomicStore(u8, &entry.wait_kind, @intFromEnum(wait_kind), .monotonic);
    @atomicStore(u64, &entry.wait_target, wait_target, .monotonic);
    @atomicStore(u8, &entry.state, @intFromEnum(state), .release);
}

/// Updates only the state and wait target of a fiber (e.g., when transitioning into a
/// wait state or waking to `.ready`).
pub inline fn updateState(slot_idx: u32, state: State, wait_kind: WaitKind, wait_target: u64) void {
    if (slot_idx >= max_slots) return;
    const entry = &__zest_debug_fiber_entries[slot_idx];
    @atomicStore(u8, &entry.wait_kind, @intFromEnum(wait_kind), .monotonic);
    @atomicStore(u64, &entry.wait_target, wait_target, .monotonic);
    @atomicStore(u8, &entry.state, @intFromEnum(state), .release);
}

/// Marks `slot_idx` as the currently executing fiber and updates `active_fiber_id`.
pub inline fn markRunning(slot_idx: u32, id: u64) void {
    ensureInitialized();
    @atomicStore(u64, &__zest_debug_fiber_registry.active_fiber_id, id, .release);
    if (slot_idx >= max_slots) return;
    const entry = &__zest_debug_fiber_entries[slot_idx];
    @atomicStore(u8, &entry.wait_kind, @intFromEnum(WaitKind.none), .monotonic);
    @atomicStore(u64, &entry.wait_target, 0, .monotonic);
    @atomicStore(u8, &entry.state, @intFromEnum(State.running), .release);
}

/// Attaches an explicit source file, line number, and optional human-readable name
/// (e.g. from `@src()`) to a registered fiber slot.
pub fn setSpawnInfo(slot_idx: u32, file: []const u8, line: u32, name: []const u8) void {
    ensureInitialized();
    if (slot_idx >= max_slots) return;
    const entry = &__zest_debug_fiber_entries[slot_idx];
    @atomicStore(u64, &entry.spawn_file_ptr, if (file.len > 0) @intFromPtr(file.ptr) else 0, .monotonic);
    @atomicStore(u32, &entry.spawn_file_len, @intCast(@min(file.len, std.math.maxInt(u32))), .monotonic);
    @atomicStore(u32, &entry.spawn_line, line, .monotonic);
    if (name.len > 0) writeName(entry, name);
}

/// Marks a fiber as completed (still inspectable until awaited/destroyed).
pub inline fn markCompleted(slot_idx: u32) void {
    if (slot_idx >= max_slots) return;
    const entry = &__zest_debug_fiber_entries[slot_idx];
    @atomicStore(u8, &entry.wait_kind, @intFromEnum(WaitKind.none), .monotonic);
    @atomicStore(u64, &entry.wait_target, 0, .monotonic);
    @atomicStore(u8, &entry.state, @intFromEnum(State.completed), .release);
}

/// Releases a fiber slot back to `.empty` when the fiber is destroyed.
pub inline fn unregisterFiber(slot_idx: u32) void {
    if (slot_idx >= max_slots) return;
    const entry = &__zest_debug_fiber_entries[slot_idx];
    @atomicStore(u8, &entry.state, @intFromEnum(State.empty), .release);
    @atomicStore(u8, &entry.wait_kind, @intFromEnum(WaitKind.none), .monotonic);
    @atomicStore(u64, &entry.wait_target, 0, .monotonic);
    @atomicStore(u64, &entry.saved_sp, 0, .monotonic);
    @atomicStore(u64, &entry.saved_fp, 0, .monotonic);
    @atomicStore(u64, &entry.saved_ip, 0, .monotonic);
}

/// Returns a value snapshot of slot `slot_idx` for in-process diagnostics and tests.
pub fn snapshotSlot(slot_idx: u32) ?FiberEntry {
    if (slot_idx >= max_slots) return null;
    const entry = __zest_debug_fiber_entries[slot_idx];
    if (entry.state == @intFromEnum(State.empty)) return null;
    return entry;
}

inline fn writeName(entry: *FiberEntry, name: []const u8) void {
    const n = @min(name.len, max_name_bytes);
    if (n > 0) {
        @memcpy(entry.name[0..n], name[0..n]);
    }
    @atomicStore(u32, &entry.name_len, @intCast(n), .monotonic);
}

test "fiber_debug registry ABI layout and zero-allocation lifecycle" {
    const testing = std.testing;
    registerFiber(0, 0, .running, .{ .sp = 0x7000, .fp = 0x7010, .ip = 0x401000 }, 0x400500, "root");
    registerFiber(1, 1, .ready, .{ .sp = 0x8000, .fp = 0x8010, .ip = 0x402000 }, 0x400600, "worker-a");
    setSpawnInfo(1, "app.zest", 42, "worker-a");
    updateParked(1, .waiting_timer, .timer_ns, 50_000_000, .{ .sp = 0x7ff0, .fp = 0x8000, .ip = 0x402080 });

    try testing.expectEqual(magic, __zest_debug_fiber_registry.magic);
    try testing.expectEqual(version, __zest_debug_fiber_registry.version);
    try testing.expectEqual(@as(u32, 128), __zest_debug_fiber_registry.entry_stride);
    try testing.expect(__zest_debug_fiber_registry.entries_ptr != 0);
    try testing.expectEqual(@as(u64, 0), __zest_debug_fiber_registry.active_fiber_id);

    const e1 = &__zest_debug_fiber_entries[1];
    try testing.expectEqual(@as(u64, 1), e1.id);
    try testing.expectEqual(@intFromEnum(State.waiting_timer), e1.state);
    try testing.expectEqual(@intFromEnum(WaitKind.timer_ns), e1.wait_kind);
    try testing.expectEqual(@as(u64, 50_000_000), e1.wait_target);
    try testing.expectEqual(@as(u64, 0x7ff0), e1.saved_sp);
    try testing.expectEqual(@as(u64, 0x8000), e1.saved_fp);
    try testing.expectEqual(@as(u64, 0x402080), e1.saved_ip);
    try testing.expectEqual(@as(u32, 42), e1.spawn_line);
    try testing.expectEqualStrings("worker-a", e1.name[0..e1.name_len]);

    markCompleted(1);
    try testing.expectEqual(@intFromEnum(State.completed), e1.state);
    unregisterFiber(1);
    unregisterFiber(0);
    try testing.expectEqual(@intFromEnum(State.empty), e1.state);
}

test "fiber_debug SimIo recycles debug slots past 256 sequential fibers and repeated sim.io() does not clobber active fiber" {
    const testing = std.testing;
    const SimIo = @import("sim_io.zig").SimIo;

    var sim = SimIo.init(testing.allocator, .{ .schedule_strategy = .fifo });
    defer sim.deinit();
    const io = sim.io();

    const Probe = struct {
        active_id_before_io: u64 = 0,
        active_id_after_io: u64 = 0,
        slot_seen: bool = false,
        slot_fiber_id: u64 = 0,

        fn run(s: *SimIo, out: *@This(), expected_id: u64) void {
            out.active_id_before_io = __zest_debug_fiber_registry.active_fiber_id;
            // Repeated `s.io()` from inside a running child fiber must NOT reset active_fiber_id to 0.
            _ = s.io();
            out.active_id_after_io = __zest_debug_fiber_registry.active_fiber_id;
            var idx: u32 = 1;
            while (idx < max_slots) : (idx += 1) {
                if (snapshotSlot(idx)) |entry| {
                    if (entry.id == expected_id and entry.state == @intFromEnum(State.running)) {
                        out.slot_seen = true;
                        out.slot_fiber_id = entry.id;
                        break;
                    }
                }
            }
        }
    };

    var last_probe: Probe = .{};
    var i: u64 = 1;
    while (i <= 300) : (i += 1) {
        var probe: Probe = .{};
        var f = try io.concurrent(Probe.run, .{ &sim, &probe, i });
        f.await(io);
        last_probe = probe;
    }

    // Fiber #300 (> max_slots = 256) must have recycled a slot, stayed visible, and kept active_fiber_id == 300!
    try testing.expect(last_probe.slot_seen);
    try testing.expectEqual(@as(u64, 300), last_probe.slot_fiber_id);
    try testing.expectEqual(@as(u64, 300), last_probe.active_id_before_io);
    try testing.expectEqual(@as(u64, 300), last_probe.active_id_after_io);
}
