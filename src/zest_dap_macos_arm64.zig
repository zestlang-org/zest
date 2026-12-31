//! Native macOS Apple Silicon (`aarch64-macos`) debugger backend via Apple `debugserver`
//! (or `lldb-server`) speaking GDB Remote Serial Protocol (`src/zest_dap_rsp.zest`).
//!
//! Why: macOS restricts `task_for_pid()` to Apple-signed binaries with the
//! `com.apple.security.cs.debugger` entitlement, so spawning Apple's built-in signed
//! `debugserver` over localhost TCP delivers zero-CodeLLDB, zero-entitlement native
//! debugging on Apple Silicon. All packet encoding, checksum verification, escaping,
//! stop-reply parsing, and `arm64` register decoding live in 100% `-fzest`-verified
//! Core Zest (`src/zest_dap_rsp.zest`).
//!
//! How:
//! - Spawns `debugserver 127.0.0.1:<port> -- <program> [args...]` and connects via TCP.
//! - Negotiates `qSupported` + `QStartNoAckMode`, sets/clears ARM64 breakpoints via
//!   `Z0,<addr>,4` / `z0,<addr>,4`, resumes/steps via `vCont;c` / `vCont;s`, reads target
//!   memory via `m<addr>,<len>`, and decodes `x0..x30`, `sp`, `pc`, `cpsr` via `g`.
//! - Parses the target Mach-O 64-bit binary (`LC_SYMTAB` + `nlist_64`) to locate
//!   `___zest_debug_fiber_registry` (accounting for Mach-O leading underscore prefix and
//!   ASLR slide) and expose every active and parked async fiber in DAP `threads`,
//!   `stackTrace`, and `Fiber Inspector`.

const std = @import("std");
const builtin = @import("builtin");
const Io = std.Io;
const mem = std.mem;
const macho = std.macho;
const process = std.process;
const Allocator = std.mem.Allocator;

pub const proto = @import("zest_dap_proto.zest");
pub const rsp = @import("zest_dap_rsp.zest");

const is_macos_aarch64 = builtin.os.tag == .macos and builtin.cpu.arch == .aarch64;

const max_breakpoints: usize = 256;
const max_cached_fibers: usize = 256;
const max_output_queue: usize = 16;
const max_large_rsp_bytes: usize = 4 * 1024 * 1024;

const Breakpoint = struct {
    id: u32 = 0,
    runtime_addr: u64 = 0,
    line: u32 = 0,
    source_path: proto.TextBuf(proto.max_path_bytes) = .empty(),
};

const MachoSymbol = struct {
    name: proto.TextBuf(proto.max_name_bytes) = .empty(),
    addr: u64 = 0,
};

/// Native macOS `aarch64` `debugserver` GDB RSP + Mach-O + Async Fiber Inspector backend.
///
/// Structurally satisfies `proto.DebuggerBackend`.
pub const MacosAarch64DebugserverBackend = struct {
    gpa: Allocator,
    io: Io,
    environ_map: ?*const process.Environ.Map,

    child: if (is_macos_aarch64) ?process.Child else void = if (is_macos_aarch64) null else {},
    sock_fd: i32 = -1,
    no_ack_mode: bool = false,
    image_slide: u64 = 0,
    text_vmaddr: u64 = 0,
    raw_fiber_sym_vaddr: ?u64 = null,
    slide_resolved: bool = false,
    program_basename: proto.TextBuf(proto.max_name_bytes) = .empty(),
    fiber_registry_addr: ?u64 = null,

    breakpoints: [max_breakpoints]Breakpoint = @splat(.{}),
    breakpoint_count: usize = 0,
    next_bp_id: u32 = 1,

    active_fiber_id: u64 = 0,
    fibers: [max_cached_fibers]proto.FiberEntryView = @splat(.{}),
    fiber_count: usize = 0,

    pending_outputs: [max_output_queue]proto.OutputChunk = @splat(.{}),
    pending_output_count: usize = 0,

    rx_buf: [rsp.max_packet_bytes * 2]u8 = @splat(0),
    rx_len: usize = 0,

    /// Initializes a macOS `aarch64` backend handle ready for `launch`.
    pub fn init(gpa: Allocator, io: Io, environ_map: ?*const process.Environ.Map) MacosAarch64DebugserverBackend {
        return .{ .gpa = gpa, .io = io, .environ_map = environ_map };
    }

    /// Terminates any active `debugserver` session and closes the RSP socket.
    pub fn deinit(self: *MacosAarch64DebugserverBackend) void {
        if (comptime !is_macos_aarch64) return;
        self.terminateMacos();
    }

    /// Launches `program` under Apple `debugserver` (or `lldb-server`), connects over
    /// localhost TCP, negotiates GDB RSP features, and scans Mach-O symbols for
    /// `___zest_debug_fiber_registry`.
    pub fn launch(
        self: *MacosAarch64DebugserverBackend,
        program: []const u8,
        cwd: ?[]const u8,
        args: []const proto.LaunchArg,
    ) proto.BackendError!void {
        if (comptime !is_macos_aarch64) return error.UnsupportedPlatform;
        return self.launchMacos(program, cwd, args);
    }

    /// Clears prior breakpoints for `source_path` via GDB RSP `z0,<addr>,4` and returns
    /// requested lines as `.unverified` until Mach-O dSYM `.debug_line` resolution is wired.
    pub fn setBreakpoints(
        self: *MacosAarch64DebugserverBackend,
        source_path: []const u8,
        lines: []const u32,
        out_resolved: []proto.ResolvedBreakpoint,
    ) proto.BackendError!usize {
        if (comptime !is_macos_aarch64) return error.UnsupportedPlatform;
        return self.setBreakpointsMacos(source_path, lines, out_resolved);
    }

    /// Resumes or single-steps the debuggee via GDB RSP `vCont;c` / `vCont;s`.
    pub fn resumeTarget(self: *MacosAarch64DebugserverBackend, mode: proto.StepMode) proto.BackendError!proto.StopEvent {
        if (comptime !is_macos_aarch64) return error.UnsupportedPlatform;
        return self.resumeTargetMacos(mode);
    }

    /// Lists the main OS thread plus all active and parked Zest async fibers read from
    /// `___zest_debug_fiber_registry` via GDB RSP `m` packets.
    pub fn listThreads(self: *MacosAarch64DebugserverBackend, out_threads: []proto.ThreadInfo) proto.BackendError!usize {
        if (comptime !is_macos_aarch64) return error.UnsupportedPlatform;
        if (out_threads.len == 0) return 0;
        out_threads[0] = .{
            .id = 1,
            .name = proto.TextBuf(proto.max_name_bytes).fromSliceTrunc("main"),
        };
        var count: usize = 1;
        self.refreshFibersMacos();
        for (self.fibers[0..self.fiber_count]) |*fib| {
            if (count >= out_threads.len) break;
            out_threads[count] = .{
                .id = proto.fiber_thread_id_base + fib.slot_idx,
                .name = proto.formatFiberThreadName(fib),
            };
            count += 1;
        }
        return count;
    }

    /// Unwinds the main thread's `arm64` frame-pointer chain (`x29`/`pc`).
    pub fn stackTrace(self: *MacosAarch64DebugserverBackend, out_frames: []proto.StackFrame) proto.BackendError!usize {
        return self.stackTraceForThread(1, out_frames);
    }

    /// Unwinds either the active thread (`thread_id == 1`) or a virtual async fiber
    /// (`thread_id >= 1000`) via GDB RSP memory reads (`m`).
    pub fn stackTraceForThread(
        self: *MacosAarch64DebugserverBackend,
        thread_id: u32,
        out_frames: []proto.StackFrame,
    ) proto.BackendError!usize {
        if (comptime !is_macos_aarch64) return error.UnsupportedPlatform;
        return self.stackTraceForThreadMacos(thread_id, out_frames);
    }

    /// Reports whether Fiber Inspector metadata is available for `frame_id`.
    pub fn hasFiberContext(self: *MacosAarch64DebugserverBackend, frame_id: u32) bool {
        if (comptime !is_macos_aarch64) return false;
        if (proto.decodeFrameId(frame_id).thread_id >= proto.fiber_thread_id_base) return true;
        self.refreshFibersMacos();
        return self.fiber_count > 0;
    }

    /// Reads `arm64` CPU registers (`x0..x30`, `sp`, `pc`, `cpsr`) via RSP `g` or
    /// Fiber Inspector fields for `frame_id`.
    pub fn readVariables(
        self: *MacosAarch64DebugserverBackend,
        scope: proto.VariableScope,
        frame_id: u32,
        out_vars: []proto.VariableEntry,
    ) proto.BackendError!usize {
        if (comptime !is_macos_aarch64) return error.UnsupportedPlatform;
        return self.readVariablesMacos(scope, frame_id, out_vars);
    }

    /// Drains any target console output chunks received via GDB RSP `O<hex>` packets.
    pub fn drainOutput(self: *MacosAarch64DebugserverBackend, out_chunks: []proto.OutputChunk) usize {
        if (comptime !is_macos_aarch64) return 0;
        const n = @min(self.pending_output_count, out_chunks.len);
        for (0..n) |i| {
            out_chunks[i] = self.pending_outputs[i];
        }
        const rem = self.pending_output_count - n;
        for (0..rem) |i| {
            self.pending_outputs[i] = self.pending_outputs[i + n];
        }
        self.pending_output_count = rem;
        return n;
    }

    /// Sends GDB RSP `$k#6b` kill, closes the TCP socket, and reaps `debugserver`.
    pub fn terminate(self: *MacosAarch64DebugserverBackend) void {
        if (comptime !is_macos_aarch64) return;
        self.terminateMacos();
    }

    // ------------------------------------------------------------------------
    // macOS aarch64 debugserver / GDB RSP Implementation
    // ------------------------------------------------------------------------

    fn findDebugserverPath(self: *const MacosAarch64DebugserverBackend) ?[]const u8 {
        const candidates = [_][]const u8{
            "/Library/Developer/CommandLineTools/Library/PrivateFrameworks/LLDB.framework/Versions/A/Resources/debugserver",
            "/Applications/Xcode.app/Contents/SharedFrameworks/LLDB.framework/Versions/A/Resources/debugserver",
            "/usr/bin/lldb-server",
        };
        for (candidates) |p| {
            if (Io.Dir.cwd().access(self.io, p, .{})) |_| return p else |_| {}
        }
        return null;
    }

    fn launchMacos(
        self: *MacosAarch64DebugserverBackend,
        program: []const u8,
        cwd: ?[]const u8,
        args: []const proto.LaunchArg,
    ) proto.BackendError!void {
        self.terminateMacos();
        self.breakpoint_count = 0;
        self.fiber_registry_addr = null;
        self.raw_fiber_sym_vaddr = null;
        self.slide_resolved = false;
        self.program_basename = proto.TextBuf(proto.max_name_bytes).fromSliceTrunc(proto.pathBasename(program));
        self.fiber_count = 0;
        self.image_slide = 0;
        self.text_vmaddr = 0;
        self.rx_len = 0;
        self.no_ack_mode = false;

        // Verify program exists and scan Mach-O symtab for `___zest_debug_fiber_registry`.
        self.raw_fiber_sym_vaddr = self.scanMachoFiberRegistry(program) catch null;

        const dbg_bin = self.findDebugserverPath() orelse return error.LaunchFailed;
        const port = pickEphemeralLoopbackPort() orelse 43210;

        var host_port_buf: [32]u8 = undefined;
        const host_port = std.fmt.bufPrint(&host_port_buf, "127.0.0.1:{d}", .{port}) catch return error.LaunchFailed;

        var argv: std.ArrayList([]const u8) = .empty;
        defer argv.deinit(self.gpa);
        try argv.appendSlice(self.gpa, &.{ dbg_bin, host_port, "--", program });
        for (args) |*a| {
            try argv.append(self.gpa, a.slice());
        }

        const child = process.spawn(self.io, .{
            .argv = argv.items,
            .cwd = if (cwd) |c| .{ .path = c } else .inherit,
            .stdin = .ignore,
            .stdout = .ignore,
            .stderr = .ignore,
        }) catch return error.LaunchFailed;
        self.child = child;
        // Clean up both the `debugserver` child and TCP socket if connect or handshake fails.
        errdefer self.terminateMacos();

        // Connect to `debugserver` with bounded retries while it initializes the target.
        const fd = connectLoopbackWithRetry(port) orelse return error.LaunchFailed;
        self.sock_fd = fd;

        // Negotiate GDB RSP capabilities and switch to QStartNoAckMode for fast localhost RPC.
        var wire: [rsp.max_packet_bytes]u8 = @splat(0);
        var reply: [rsp.max_packet_bytes]u8 = @splat(0);
        const sup_pkt = rsp.buildSupported(&wire) catch return error.LaunchFailed;
        _ = self.rpcExchange(sup_pkt, &reply) catch return error.LaunchFailed;

        const noack_pkt = rsp.buildStartNoAckMode(&wire) catch return error.LaunchFailed;
        if (self.rpcExchange(noack_pkt, &reply)) |n| {
            if (mem.eql(u8, reply[0..n], "OK")) self.no_ack_mode = true;
        } else |_| {}

        // Resolve exact main-image ASLR slide via `jGetLoadedDynamicLibrariesInfos` (and retry
        // lazily in `refreshFibersMacos` if `debugserver` is initially paused at `_dyld_start`).
        self.resolveImageSlideMacos();
    }

    /// Queries `debugserver` via `jGetLoadedDynamicLibrariesInfos` using a growable
    /// 4 MiB-capped RSP buffer (macOS dylib lists routinely exceed 100+ KiB) to obtain
    /// the main executable's exact runtime `load_address` and compute `image_slide`.
    fn resolveImageSlideMacos(self: *MacosAarch64DebugserverBackend) void {
        if (self.slide_resolved or self.sock_fd < 0 or self.text_vmaddr == 0) return;
        const sym_vaddr = self.raw_fiber_sym_vaddr orelse return;
        var wire: [256]u8 = @splat(0);
        const pkt = rsp.buildGetLoadedLibraries(&wire) catch return;
        const reply = self.rpcExchangeAlloc(pkt, max_large_rsp_bytes) catch return;
        defer self.gpa.free(reply);
        const load_addr = rsp.parseMainImageLoadAddress(reply, self.program_basename.slice()) orelse return;
        self.image_slide = load_addr -% self.text_vmaddr;
        self.fiber_registry_addr = sym_vaddr +% self.image_slide;
        self.slide_resolved = true;
    }

    /// Scans a 64-bit Mach-O executable's `LC_SEGMENT_64` and `LC_SYMTAB` load commands
    /// for `___zest_debug_fiber_registry` (or `__zest_debug_fiber_registry`).
    fn scanMachoFiberRegistry(self: *MacosAarch64DebugserverBackend, program: []const u8) !?u64 {
        const file = Io.Dir.cwd().openFile(self.io, program, .{}) catch return error.BinaryNotFound;
        defer file.close(self.io);

        var data_buf: Io.Writer.Allocating = .init(self.gpa);
        defer data_buf.deinit();
        var rbuf: [4096]u8 = undefined;
        var reader = file.reader(self.io, &rbuf);
        while (true) {
            var chunk: [4096]u8 = undefined;
            const n = reader.interface.readSliceShort(&chunk) catch break;
            if (n == 0) break;
            try data_buf.writer.writeAll(chunk[0..n]);
            if (data_buf.written().len > 128 * 1024 * 1024) break;
        }
        const bytes = data_buf.written();
        if (bytes.len < @sizeOf(macho.mach_header_64)) return null;

        const hdr: *align(1) const macho.mach_header_64 = @ptrCast(bytes.ptr);
        if (hdr.magic != macho.MH_MAGIC_64) return null;

        var off: usize = @sizeOf(macho.mach_header_64);
        var symtab_cmd: ?macho.symtab_command = null;
        var cmd_i: u32 = 0;
        while (cmd_i < hdr.ncmds and off + @sizeOf(macho.load_command) <= bytes.len) : (cmd_i += 1) {
            const lc: *align(1) const macho.load_command = @ptrCast(bytes.ptr + off);
            if (lc.cmdsize < @sizeOf(macho.load_command) or off + lc.cmdsize > bytes.len) break;
            if (lc.cmd == .SEGMENT_64 and lc.cmdsize >= @sizeOf(macho.segment_command_64)) {
                const seg: *align(1) const macho.segment_command_64 = @ptrCast(bytes.ptr + off);
                if (mem.eql(u8, mem.sliceTo(&seg.segname, 0), "__TEXT")) {
                    self.text_vmaddr = seg.vmaddr;
                }
            } else if (lc.cmd == .SYMTAB and lc.cmdsize >= @sizeOf(macho.symtab_command)) {
                const sc: *align(1) const macho.symtab_command = @ptrCast(bytes.ptr + off);
                symtab_cmd = sc.*;
            }
            off += lc.cmdsize;
        }

        const sc = symtab_cmd orelse return null;
        const sym_end = @as(usize, sc.symoff) + @as(usize, sc.nsyms) * @sizeOf(macho.nlist_64);
        const str_end = @as(usize, sc.stroff) + @as(usize, sc.strsize);
        if (sym_end > bytes.len or str_end > bytes.len) return null;

        const strtab = bytes[sc.stroff..str_end];
        const syms: []align(1) const macho.nlist_64 = @ptrCast(bytes[sc.symoff..sym_end]);
        for (syms) |sym| {
            if (sym.n_strx >= strtab.len or sym.n_value == 0) continue;
            const name = mem.sliceTo(strtab[sym.n_strx..], 0);
            if (mem.eql(u8, name, "___zest_debug_fiber_registry") or
                mem.eql(u8, name, "__zest_debug_fiber_registry"))
            {
                return sym.n_value;
            }
        }
        return null;
    }

    fn setBreakpointsMacos(
        self: *MacosAarch64DebugserverBackend,
        source_path: []const u8,
        lines: []const u32,
        out_resolved: []proto.ResolvedBreakpoint,
    ) proto.BackendError!usize {
        if (self.sock_fd < 0) return error.NotRunning;

        var wire: [rsp.max_packet_bytes]u8 = @splat(0);
        var reply: [rsp.max_packet_bytes]u8 = @splat(0);

        // Remove prior breakpoints for this source file via `z0,<addr>,4`.
        var i: usize = 0;
        while (i < self.breakpoint_count) {
            if (mem.eql(u8, self.breakpoints[i].source_path.slice(), source_path)) {
                if (rsp.buildBreakpoint(.remove, self.breakpoints[i].runtime_addr, 4, &wire)) |pkt| {
                    _ = self.rpcExchange(pkt, &reply) catch {};
                } else |_| {}
                self.breakpoints[i] = self.breakpoints[self.breakpoint_count - 1];
                self.breakpoint_count -= 1;
            } else {
                i += 1;
            }
        }

        const count = @min(lines.len, out_resolved.len);
        for (0..count) |idx| {
            out_resolved[idx] = .{
                .id = 0,
                .requested_line = lines[idx],
                .resolved_line = lines[idx],
                .status = .unverified,
                .message = proto.TextBuf(proto.max_name_bytes).fromSliceTrunc("Mach-O dSYM line map pending"),
            };
        }
        return count;
    }

    fn resumeTargetMacos(self: *MacosAarch64DebugserverBackend, mode: proto.StepMode) proto.BackendError!proto.StopEvent {
        if (self.sock_fd < 0) return error.NotRunning;
        var wire: [rsp.max_packet_bytes]u8 = @splat(0);
        var reply: [rsp.max_packet_bytes]u8 = @splat(0);

        const pkt = switch (mode) {
            .run => rsp.buildVContContinue(&wire) catch return error.PtraceFailed,
            .step_in, .step_over, .step_out => rsp.buildVContStep(&wire) catch return error.PtraceFailed,
        };
        try self.sendAll(pkt);

        // Loop over `O<hex>` console output packets until a stop/exit reply arrives.
        while (true) {
            const n = try self.recvPacket(&reply);
            const parsed = rsp.parseStopReply(reply[0..n]);
            switch (parsed) {
                .console_output => |o| {
                    if (self.pending_output_count < max_output_queue and o.len > 0) {
                        self.pending_outputs[self.pending_output_count] = .{
                            .category = .stdout,
                            .text = proto.TextBuf(proto.max_output_chunk_bytes).fromSliceTrunc(o.slice()),
                        };
                        self.pending_output_count += 1;
                    }
                    continue;
                },
                .exited => |e| return .{ .exited = .{ .exit_code = @intCast(e.exit_code) } },
                .terminated => |t| return .{ .terminated = .{ .signal = t.signal } },
                .signal_stop => |s| {
                    const pc = s.pc orelse if (self.readRegsMacos()) |r| r.pc else |_| 0;
                    // POSIX macOS signal numbers: 5=SIGTRAP, 6=SIGABRT, 4=SIGILL, 8=SIGFPE, 10=SIGBUS, 11=SIGSEGV.
                    if (s.signal == 5) {
                        const reason: proto.StopReason = if (s.has_swbreak or mode == .run) .breakpoint else .step;
                        return .{ .stopped = .{ .reason = reason, .thread_id = 1, .pc = pc } };
                    }
                    const is_exc = (s.signal == 6 or s.signal == 11 or s.signal == 10 or s.signal == 4 or s.signal == 8);
                    return .{
                        .stopped = .{
                            .reason = if (is_exc) .exception else .signal,
                            .thread_id = 1,
                            .pc = pc,
                            .signal = s.signal,
                            .description = proto.TextBuf(proto.max_name_bytes).fromFmt(
                                "{s} (signal {d})",
                                .{ if (is_exc) "exception" else "signal", s.signal },
                            ),
                        },
                    };
                },
                else => return error.PtraceFailed,
            }
        }
    }

    fn readRegsMacos(self: *MacosAarch64DebugserverBackend) proto.BackendError!rsp.Arm64Regs {
        var wire: [64]u8 = @splat(0);
        var reply: [rsp.max_packet_bytes]u8 = @splat(0);
        const pkt = rsp.buildReadRegs(&wire) catch return error.PtraceFailed;
        const n = try self.rpcExchange(pkt, &reply);
        return rsp.decodeArm64RegPacket(reply[0..n]) orelse error.PtraceFailed;
    }

    fn readTargetMem(self: *MacosAarch64DebugserverBackend, addr: u64, out: []u8) proto.BackendError!void {
        var wire: [128]u8 = @splat(0);
        var reply: [rsp.max_packet_bytes]u8 = @splat(0);
        var off: usize = 0;
        while (off < out.len) {
            const chunk = @min(out.len - off, 1024);
            const pkt = rsp.buildReadMem(addr +% off, chunk, &wire) catch return error.MemoryReadFailed;
            const n = self.rpcExchange(pkt, &reply) catch return error.MemoryReadFailed;
            if (n > 0 and reply[0] == 'E') return error.MemoryReadFailed;
            const decoded = rsp.decodeHexBytes(reply[0..n], out[off .. off + chunk]) orelse return error.MemoryReadFailed;
            if (decoded == 0) return error.MemoryReadFailed;
            off += decoded;
        }
    }

    fn readWord(self: *MacosAarch64DebugserverBackend, addr: u64) proto.BackendError!u64 {
        var raw: [8]u8 = @splat(0);
        try self.readTargetMem(addr, &raw);
        return mem.readInt(u64, &raw, .little);
    }

    fn refreshFibersMacos(self: *MacosAarch64DebugserverBackend) void {
        self.fiber_count = 0;
        if (!self.slide_resolved) self.resolveImageSlideMacos();
        const reg_addr = self.fiber_registry_addr orelse return;
        if (self.sock_fd < 0) return;

        var hdr_bytes: [proto.fiber_header_size]u8 = @splat(0);
        self.readTargetMem(reg_addr, &hdr_bytes) catch return;
        const hdr = proto.decodeFiberHeader(&hdr_bytes) orelse return;
        self.active_fiber_id = hdr.active_fiber_id;
        if (hdr.entries_ptr == 0) return;

        const n_slots: usize = @min(hdr.slot_count, max_cached_fibers);
        var ent_bytes: [proto.fiber_entry_size]u8 = @splat(0);
        for (0..n_slots) |idx| {
            const addr = hdr.entries_ptr +% @as(u64, idx) * hdr.entry_stride;
            self.readTargetMem(addr, &ent_bytes) catch break;
            var entry = proto.decodeFiberEntry(&ent_bytes) orelse continue;
            entry.slot_idx = @intCast(idx);
            if (entry.spawn_file_ptr != 0 and entry.spawn_file_len > 0) {
                var path_tmp: [proto.max_path_bytes]u8 = @splat(0);
                const rlen: usize = @intCast(@min(entry.spawn_file_len, proto.max_path_bytes));
                if (self.readTargetMem(entry.spawn_file_ptr, path_tmp[0..rlen])) |_| {
                    entry.spawn_file = proto.TextBuf(proto.max_path_bytes).fromSliceTrunc(path_tmp[0..rlen]);
                } else |_| {}
            }
            if (self.fiber_count < max_cached_fibers) {
                self.fibers[self.fiber_count] = entry;
                self.fiber_count += 1;
            }
        }
    }

    fn unwindArm64Chain(
        self: *MacosAarch64DebugserverBackend,
        thread_id: u32,
        start_pc: u64,
        start_fp: u64,
        start_sp: u64,
        out_frames: []proto.StackFrame,
    ) usize {
        const max_out = @min(out_frames.len, proto.max_stack_frames);
        if (max_out == 0 or start_pc == 0) return 0;

        out_frames[0] = .{
            .id = proto.encodeFrameId(thread_id, 0),
            .name = proto.TextBuf(proto.max_name_bytes).fromFmt("0x{x}", .{start_pc}),
            .pc = start_pc,
        };
        var count: usize = 1;
        var cur_fp = start_fp;
        var prev_sp = start_sp;
        while (count < max_out) {
            if (cur_fp == 0 or cur_fp < prev_sp or (cur_fp & 7) != 0) break;
            const saved_fp = self.readWord(cur_fp) catch break;
            const saved_lr = self.readWord(cur_fp +% 8) catch break;
            if (saved_lr == 0) break;
            out_frames[count] = .{
                .id = proto.encodeFrameId(thread_id, @intCast(count)),
                .name = proto.TextBuf(proto.max_name_bytes).fromFmt("0x{x}", .{saved_lr}),
                .pc = saved_lr,
            };
            count += 1;
            if (saved_fp <= cur_fp or (saved_fp - cur_fp) > 16 * 1024 * 1024) break;
            prev_sp = cur_fp;
            cur_fp = saved_fp;
        }
        return count;
    }

    fn stackTraceForThreadMacos(
        self: *MacosAarch64DebugserverBackend,
        thread_id: u32,
        out_frames: []proto.StackFrame,
    ) proto.BackendError!usize {
        if (self.sock_fd < 0) return error.NotRunning;
        const regs = try self.readRegsMacos();
        if (thread_id < proto.fiber_thread_id_base) {
            return self.unwindArm64Chain(1, regs.pc, regs.x[29], regs.sp, out_frames);
        }
        self.refreshFibersMacos();
        const target_slot: u32 = thread_id - proto.fiber_thread_id_base;
        for (self.fibers[0..self.fiber_count]) |*fib| {
            if (fib.slot_idx != target_slot) continue;
            var count = if (fib.state == .running or fib.id == self.active_fiber_id)
                self.unwindArm64Chain(thread_id, regs.pc, regs.x[29], regs.sp, out_frames)
            else
                self.unwindArm64Chain(thread_id, fib.saved_ip, fib.saved_fp, fib.saved_sp, out_frames);
            if (count < out_frames.len and count < proto.max_stack_frames and (!fib.spawn_file.isEmpty() or fib.spawn_pc != 0)) {
                out_frames[count] = .{
                    .id = proto.encodeFrameId(thread_id, @intCast(count)),
                    .name = proto.TextBuf(proto.max_name_bytes).fromSliceTrunc("<fiber spawn site>"),
                    .source_path = fib.spawn_file,
                    .line = fib.spawn_line,
                    .pc = fib.spawn_pc,
                };
                count += 1;
            }
            return count;
        }
        return 0;
    }

    fn readVariablesMacos(
        self: *MacosAarch64DebugserverBackend,
        scope: proto.VariableScope,
        frame_id: u32,
        out_vars: []proto.VariableEntry,
    ) proto.BackendError!usize {
        if (self.sock_fd < 0) return error.NotRunning;
        const decoded = proto.decodeFrameId(frame_id);

        switch (scope) {
            .fiber => {
                self.refreshFibersMacos();
                if (decoded.thread_id >= proto.fiber_thread_id_base) {
                    const target_slot: u32 = decoded.thread_id - proto.fiber_thread_id_base;
                    for (self.fibers[0..self.fiber_count]) |*fib| {
                        if (fib.slot_idx == target_slot) return proto.formatFiberInspectorVars(fib, out_vars);
                    }
                    return 0;
                }
                for (self.fibers[0..self.fiber_count]) |*fib| {
                    if (fib.id == self.active_fiber_id) return proto.formatFiberInspectorVars(fib, out_vars);
                }
                return 0;
            },
            .registers => {
                const regs = try self.readRegsMacos();
                var count: usize = 0;
                for (0..31) |i| {
                    if (count >= out_vars.len) break;
                    out_vars[count] = .{
                        .name = proto.TextBuf(proto.max_name_bytes).fromFmt("x{d}", .{i}),
                        .value = proto.TextBuf(proto.max_value_bytes).fromFmt("0x{x:0>16}", .{regs.x[i]}),
                        .type_name = proto.TextBuf(proto.max_type_bytes).fromSliceTrunc("u64"),
                    };
                    count += 1;
                }
                const specials = [_]struct { name: []const u8, val: u64 }{
                    .{ .name = "sp", .val = regs.sp },
                    .{ .name = "pc", .val = regs.pc },
                    .{ .name = "cpsr", .val = regs.cpsr },
                };
                for (specials) |s| {
                    if (count >= out_vars.len) break;
                    out_vars[count] = .{
                        .name = proto.TextBuf(proto.max_name_bytes).fromSliceTrunc(s.name),
                        .value = proto.TextBuf(proto.max_value_bytes).fromFmt("0x{x:0>16}", .{s.val}),
                        .type_name = proto.TextBuf(proto.max_type_bytes).fromSliceTrunc("u64"),
                    };
                    count += 1;
                }
                return count;
            },
            .locals => return 0,
        }
    }

    fn rpcExchange(self: *MacosAarch64DebugserverBackend, pkt: []const u8, out_reply: []u8) proto.BackendError!usize {
        try self.sendAll(pkt);
        return self.recvPacket(out_reply);
    }

    /// Sends `pkt` and receives a potentially large GDB RSP reply into a heap-allocated
    /// buffer (up to `max_bytes`), draining any oversized frame cleanly through `#xx`
    /// so the RSP TCP stream never wedges or desynchronizes.
    fn rpcExchangeAlloc(self: *MacosAarch64DebugserverBackend, pkt: []const u8, max_bytes: usize) proto.BackendError![]u8 {
        try self.sendAll(pkt);
        return self.recvPacketAlloc(max_bytes);
    }

    /// Drains an oversized RSP packet from `sock_fd` through its unescaped `#xx` trailer
    /// and preserves any trailing bytes of a subsequent packet in `rx_buf` so the wire
    /// stream never desynchronizes.
    fn drainOversizedPacket(self: *MacosAarch64DebugserverBackend, already_read: []const u8) void {
        var in_escape = false;
        var hash_seen = false;
        var csum_left: u8 = 0;

        for (already_read, 0..) |b, idx| {
            if (hash_seen) {
                if (csum_left > 0) csum_left -= 1;
                if (csum_left == 0) {
                    const rem = already_read.len - (idx + 1);
                    const copy_n = @min(rem, self.rx_buf.len);
                    if (copy_n > 0) mem.copyForwards(u8, self.rx_buf[0..copy_n], already_read[idx + 1 .. idx + 1 + copy_n]);
                    self.rx_len = copy_n;
                    if (!self.no_ack_mode) _ = self.sendAll("+") catch {};
                    return;
                }
                continue;
            }
            if (in_escape) {
                in_escape = false;
                continue;
            }
            if (b == '}') {
                in_escape = true;
            } else if (b == '#') {
                hash_seen = true;
                csum_left = 2;
            }
        }

        var scratch: [4096]u8 = undefined;
        while (self.sock_fd >= 0) {
            const rc = std.c.recv(self.sock_fd, &scratch, scratch.len, 0);
            if (rc < 0) {
                if (std.c._errno().* == @intFromEnum(std.c.E.INTR)) continue;
                break;
            }
            if (rc == 0) break;
            const n: usize = @intCast(rc);
            for (scratch[0..n], 0..) |b, idx| {
                if (hash_seen) {
                    if (csum_left > 0) csum_left -= 1;
                    if (csum_left == 0) {
                        const rem = n - (idx + 1);
                        const copy_n = @min(rem, self.rx_buf.len);
                        if (copy_n > 0) @memcpy(self.rx_buf[0..copy_n], scratch[idx + 1 .. idx + 1 + copy_n]);
                        self.rx_len = copy_n;
                        if (!self.no_ack_mode) _ = self.sendAll("+") catch {};
                        return;
                    }
                    continue;
                }
                if (in_escape) {
                    in_escape = false;
                    continue;
                }
                if (b == '}') {
                    in_escape = true;
                } else if (b == '#') {
                    hash_seen = true;
                    csum_left = 2;
                }
            }
        }
        self.rx_len = 0;
    }

    fn recvPacketAlloc(self: *MacosAarch64DebugserverBackend, max_bytes: usize) proto.BackendError![]u8 {
        if (self.sock_fd < 0) return error.NotRunning;

        var wire_buf: std.ArrayList(u8) = .empty;
        defer wire_buf.deinit(self.gpa);

        if (self.rx_len > 0) {
            try wire_buf.appendSlice(self.gpa, self.rx_buf[0..self.rx_len]);
            self.rx_len = 0;
        }

        var chunk: [4096]u8 = undefined;
        while (true) {
            var payload_buf: ?[]u8 = try self.gpa.alloc(u8, @max(wire_buf.items.len, 64));
            defer if (payload_buf) |b| self.gpa.free(b);

            const parsed = rsp.decodeFrame(wire_buf.items, payload_buf.?) catch |err| switch (err) {
                error.BufferTooSmall => blk: {
                    // RLE expansion can exceed wire length; grow up to `max_bytes` cleanly.
                    self.gpa.free(payload_buf.?);
                    payload_buf = null;
                    payload_buf = try self.gpa.alloc(u8, max_bytes);
                    break :blk rsp.decodeFrame(wire_buf.items, payload_buf.?) catch return error.PtraceFailed;
                },
            };

            switch (parsed) {
                .ack => |consumed| {
                    const rem = wire_buf.items.len - consumed;
                    mem.copyForwards(u8, wire_buf.items[0..rem], wire_buf.items[consumed..]);
                    wire_buf.items.len = rem;
                },
                .nack => |consumed| {
                    const rem = wire_buf.items.len - consumed;
                    const copy_n = @min(rem, self.rx_buf.len);
                    if (copy_n > 0) @memcpy(self.rx_buf[0..copy_n], wire_buf.items[consumed .. consumed + copy_n]);
                    self.rx_len = copy_n;
                    return error.PtraceFailed;
                },
                .checksum_mismatch => |m| {
                    const rem = wire_buf.items.len - m.consumed;
                    const copy_n = @min(rem, self.rx_buf.len);
                    if (copy_n > 0) @memcpy(self.rx_buf[0..copy_n], wire_buf.items[m.consumed .. m.consumed + copy_n]);
                    self.rx_len = copy_n;
                    if (!self.no_ack_mode) _ = self.sendAll("-") catch {};
                    return error.PtraceFailed;
                },
                .packet => |p| {
                    const rem = wire_buf.items.len - p.consumed;
                    const copy_n = @min(rem, self.rx_buf.len);
                    if (copy_n > 0) @memcpy(self.rx_buf[0..copy_n], wire_buf.items[p.consumed .. p.consumed + copy_n]);
                    self.rx_len = copy_n;
                    if (!self.no_ack_mode) _ = self.sendAll("+") catch {};
                    return try self.gpa.dupe(u8, payload_buf.?[0..p.payload_len]);
                },
                .incomplete => {
                    if (wire_buf.items.len >= max_bytes) {
                        self.drainOversizedPacket(wire_buf.items);
                        return error.PtraceFailed;
                    }
                    const rc = std.c.recv(self.sock_fd, &chunk, chunk.len, 0);
                    if (rc < 0) {
                        if (std.c._errno().* == @intFromEnum(std.c.E.INTR)) continue;
                        return error.ProcessExited;
                    }
                    if (rc == 0) return error.ProcessExited;
                    try wire_buf.appendSlice(self.gpa, chunk[0..@intCast(rc)]);
                },
            }
        }
    }

    fn sendAll(self: *MacosAarch64DebugserverBackend, data: []const u8) proto.BackendError!void {
        if (self.sock_fd < 0) return error.NotRunning;
        var sent: usize = 0;
        while (sent < data.len) {
            const rc = std.c.send(self.sock_fd, data.ptr + sent, data.len - sent, 0);
            if (rc < 0) {
                if (std.c._errno().* == @intFromEnum(std.c.E.INTR)) continue;
                return error.PtraceFailed;
            }
            if (rc == 0) return error.PtraceFailed;
            sent += @intCast(rc);
        }
    }

    fn recvPacket(self: *MacosAarch64DebugserverBackend, out_payload: []u8) proto.BackendError!usize {
        if (self.sock_fd < 0) return error.NotRunning;
        while (true) {
            const parsed = rsp.decodeFrame(self.rx_buf[0..self.rx_len], out_payload) catch return error.PtraceFailed;
            switch (parsed) {
                .ack => |consumed| self.consumeRx(consumed),
                .nack => |consumed| {
                    self.consumeRx(consumed);
                    return error.PtraceFailed;
                },
                .checksum_mismatch => |m| {
                    self.consumeRx(m.consumed);
                    if (!self.no_ack_mode) _ = self.sendAll("-") catch {};
                    return error.PtraceFailed;
                },
                .packet => |p| {
                    self.consumeRx(p.consumed);
                    if (!self.no_ack_mode) _ = self.sendAll("+") catch {};
                    return p.payload_len;
                },
                .incomplete => {
                    if (self.rx_len >= self.rx_buf.len) {
                        self.drainOversizedPacket(self.rx_buf[0..self.rx_len]);
                        return error.PtraceFailed;
                    }
                    const rc = std.c.recv(self.sock_fd, self.rx_buf[self.rx_len..].ptr, self.rx_buf.len - self.rx_len, 0);
                    if (rc < 0) {
                        if (std.c._errno().* == @intFromEnum(std.c.E.INTR)) continue;
                        return error.ProcessExited;
                    }
                    if (rc == 0) return error.ProcessExited;
                    self.rx_len += @intCast(rc);
                },
            }
        }
    }

    fn consumeRx(self: *MacosAarch64DebugserverBackend, n: usize) void {
        if (n >= self.rx_len) {
            self.rx_len = 0;
            return;
        }
        const rem = self.rx_len - n;
        mem.copyForwards(u8, self.rx_buf[0..rem], self.rx_buf[n..self.rx_len]);
        self.rx_len = rem;
    }

    fn terminateMacos(self: *MacosAarch64DebugserverBackend) void {
        if (self.sock_fd >= 0) {
            var wire: [16]u8 = @splat(0);
            if (rsp.buildKill(&wire)) |pkt| {
                self.sendAll(pkt) catch {};
            } else |_| {}
            _ = std.c.close(self.sock_fd);
            self.sock_fd = -1;
        }
        if (self.child) |*ch| {
            ch.kill(self.io);
            self.child = null;
        }
        self.breakpoint_count = 0;
        self.fiber_count = 0;
        self.pending_output_count = 0;
    }
};

comptime {
    proto.DebuggerBackend.assertImpl(MacosAarch64DebugserverBackend);
}

fn pickEphemeralLoopbackPort() ?u16 {
    if (comptime !is_macos_aarch64) return null;
    const fd = std.c.socket(std.c.AF.INET, std.c.SOCK.STREAM, 0);
    if (fd < 0) return null;
    defer _ = std.c.close(fd);

    var addr: std.c.sockaddr.in = .{
        .family = std.c.AF.INET,
        .port = 0,
        .addr = mem.nativeToBig(u32, 0x7f000001),
    };
    if (std.c.bind(fd, @ptrCast(&addr), @sizeOf(std.c.sockaddr.in)) != 0) return null;
    var len: std.c.socklen_t = @sizeOf(std.c.sockaddr.in);
    if (std.c.getsockname(fd, @ptrCast(&addr), &len) != 0) return null;
    return mem.bigToNative(u16, addr.port);
}

fn connectLoopbackWithRetry(port: u16) ?i32 {
    if (comptime !is_macos_aarch64) return null;
    var addr: std.c.sockaddr.in = .{
        .family = std.c.AF.INET,
        .port = mem.nativeToBig(u16, port),
        .addr = mem.nativeToBig(u32, 0x7f000001),
    };
    var attempt: usize = 0;
    while (attempt < 50) : (attempt += 1) {
        const fd = std.c.socket(std.c.AF.INET, std.c.SOCK.STREAM, 0);
        if (fd < 0) return null;
        if (std.c.connect(fd, @ptrCast(&addr), @sizeOf(std.c.sockaddr.in)) == 0) {
            return fd;
        }
        _ = std.c.close(fd);
        var ts: std.c.timespec = .{ .sec = 0, .nsec = 20 * std.time.ns_per_ms };
        _ = std.c.nanosleep(&ts, null);
    }
    return null;
}
