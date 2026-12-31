//! Native Linux `aarch64` debugger backend (`ptrace` + ELF/DWARF + Async Fiber Inspector).
//!
//! Why: Brings full Tier-1 debugging parity to Linux ARM64 servers and devboxes without
//! requiring GDB or LLDB, implementing `proto.DebuggerBackend` structurally.
//!
//! How:
//! - Uses `PTRACE_GETREGSET` / `PTRACE_SETREGSET` with `NT_PRSTATUS` (`1`) and the exact
//!   Linux `user_pt_regs` ABI (`x0..x30`, `sp`, `pc`, `pstate`).
//! - Software breakpoints patch a 4-byte little-endian `brk #0` (`0xd4200000`) instruction
//!   via `PTRACE_PEEKDATA`/`PTRACE_POKEDATA`. Unlike x86_64 `INT3`, ARM64 `brk #0` traps
//!   with `pc` already pointing AT the trapped instruction (no `pc - 1` rewind).
//! - Unwinds both live threads and parked Zest async fibers (`__zest_debug_fiber_registry`)
//!   by walking the `x29` (`fp`) frame-pointer chain (`[fp] = saved_fp`, `[fp + 8] = saved_lr`).
//! - Comptime-gated on `builtin.os.tag == .linux and builtin.cpu.arch == .aarch64` so all
//!   other targets compile cleanly with zero references to ARM64-only syscalls.

const std = @import("std");
const builtin = @import("builtin");
const Io = std.Io;
const mem = std.mem;
const elf = std.elf;
const process = std.process;
const Allocator = std.mem.Allocator;
const ElfFile = std.debug.ElfFile;

pub const proto = @import("zest_dap_proto.zest");

const is_linux_aarch64 = builtin.os.tag == .linux and builtin.cpu.arch == .aarch64;

/// Exact Linux `aarch64` `user_pt_regs` ABI layout for `PTRACE_GETREGSET`/`SETREGSET` (`NT_PRSTATUS`).
pub const UserPtRegs = extern struct {
    regs: [31]u64 = @splat(0),
    sp: u64 = 0,
    pc: u64 = 0,
    pstate: u64 = 0,
};

const Iovec = extern struct {
    base: usize,
    len: usize,
};

const nt_prstatus: usize = 1;
const brk_zero_insn: u32 = 0xd4200000;
const max_breakpoints: usize = 256;
const max_pt_loads: usize = 16;
const max_step_instructions: usize = 8192;
const max_line_snap_delta: u32 = 16;
const max_cached_fibers: usize = 256;

const BreakpointKind = enum { user, temp };

const Breakpoint = struct {
    id: u32 = 0,
    runtime_addr: u64 = 0,
    orig_insn: u32 = 0,
    line: u32 = 0,
    source_path: proto.TextBuf(proto.max_path_bytes) = .empty(),
    kind: BreakpointKind = .user,
    armed: bool = false,
};

const PtLoadSegment = struct {
    p_offset: u64 = 0,
    p_vaddr: u64 = 0,
};

const SourceLocationInfo = struct {
    func_name: proto.TextBuf(proto.max_name_bytes) = .empty(),
    source_path: proto.TextBuf(proto.max_path_bytes) = .empty(),
    line: u32 = 0,
    column: u32 = 0,
};

/// Native Linux `aarch64` `ptrace` + ELF/DWARF + Async Fiber Inspector backend.
///
/// Structurally satisfies `proto.DebuggerBackend`.
pub const LinuxAarch64PtraceBackend = struct {
    gpa: Allocator,
    io: Io,
    environ_map: ?*const process.Environ.Map,

    pid: ?i32 = null,
    stdout_fd: ?i32 = null,
    stderr_fd: ?i32 = null,
    elf_file: if (is_linux_aarch64) ?ElfFile else void = if (is_linux_aarch64) null else {},
    is_pie: bool = false,
    load_bias: u64 = 0,
    pt_loads: [max_pt_loads]PtLoadSegment = @splat(.{}),
    pt_load_count: usize = 0,

    breakpoints: [max_breakpoints]Breakpoint = @splat(.{}),
    breakpoint_count: usize = 0,
    next_bp_id: u32 = 1,
    pending_rearm_addr: ?u64 = null,
    pending_signal: u32 = 0,

    fiber_registry_addr: ?u64 = null,
    active_fiber_id: u64 = 0,
    fibers: [max_cached_fibers]proto.FiberEntryView = @splat(.{}),
    fiber_count: usize = 0,

    /// Initializes a Linux `aarch64` backend handle ready for `launch`.
    pub fn init(gpa: Allocator, io: Io, environ_map: ?*const process.Environ.Map) LinuxAarch64PtraceBackend {
        return .{ .gpa = gpa, .io = io, .environ_map = environ_map };
    }

    /// Terminates any running tracee and releases mapped ELF/DWARF memory.
    pub fn deinit(self: *LinuxAarch64PtraceBackend) void {
        if (comptime !is_linux_aarch64) return;
        self.terminateLinux();
        if (self.elf_file) |*ef| {
            ef.deinit(self.gpa);
            self.elf_file = null;
        }
    }

    /// Launches `program` under `PTRACE_TRACEME`, loads ELF/DWARF metadata, computes
    /// PIE load bias, and locates `__zest_debug_fiber_registry` if linked.
    pub fn launch(
        self: *LinuxAarch64PtraceBackend,
        program: []const u8,
        cwd: ?[]const u8,
        args: []const proto.LaunchArg,
    ) proto.BackendError!void {
        if (comptime !is_linux_aarch64) return error.UnsupportedPlatform;
        return self.launchLinux(program, cwd, args);
    }

    /// Replaces user breakpoints for `source_path` with `lines`, patching 4-byte `brk #0`
    /// instructions at resolved DWARF addresses.
    pub fn setBreakpoints(
        self: *LinuxAarch64PtraceBackend,
        source_path: []const u8,
        lines: []const u32,
        out_resolved: []proto.ResolvedBreakpoint,
    ) proto.BackendError!usize {
        if (comptime !is_linux_aarch64) return error.UnsupportedPlatform;
        return self.setBreakpointsLinux(source_path, lines, out_resolved);
    }

    /// Resumes target execution (`run`, `step_over`, `step_in`, `step_out`) until hitting a
    /// breakpoint, completing the source step, stopping on a signal/exception, or exiting.
    pub fn resumeTarget(self: *LinuxAarch64PtraceBackend, mode: proto.StepMode) proto.BackendError!proto.StopEvent {
        if (comptime !is_linux_aarch64) return error.UnsupportedPlatform;
        return self.resumeTargetLinux(mode);
    }

    /// Lists the main OS thread plus all active and parked Zest async fibers from
    /// `__zest_debug_fiber_registry`.
    pub fn listThreads(self: *LinuxAarch64PtraceBackend, out_threads: []proto.ThreadInfo) proto.BackendError!usize {
        if (comptime !is_linux_aarch64) return error.UnsupportedPlatform;
        if (out_threads.len == 0) return 0;
        out_threads[0] = .{
            .id = 1,
            .name = proto.TextBuf(proto.max_name_bytes).fromSliceTrunc("main"),
        };
        var count: usize = 1;
        self.refreshFibersLinux();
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

    /// Unwinds the main thread's call stack via `x29` (`fp`) frame-pointer traversal.
    pub fn stackTrace(self: *LinuxAarch64PtraceBackend, out_frames: []proto.StackFrame) proto.BackendError!usize {
        return self.stackTraceForThread(1, out_frames);
    }

    /// Unwinds either the active OS thread (`thread_id == 1`) or a virtual async fiber
    /// (`thread_id >= 1000`), including parked fibers' saved `x29`/`pc` chains and spawn site.
    pub fn stackTraceForThread(
        self: *LinuxAarch64PtraceBackend,
        thread_id: u32,
        out_frames: []proto.StackFrame,
    ) proto.BackendError!usize {
        if (comptime !is_linux_aarch64) return error.UnsupportedPlatform;
        return self.stackTraceForThreadLinux(thread_id, out_frames);
    }

    /// Reports whether Fiber Inspector metadata is available for `frame_id`.
    pub fn hasFiberContext(self: *LinuxAarch64PtraceBackend, frame_id: u32) bool {
        if (comptime !is_linux_aarch64) return false;
        if (proto.decodeFrameId(frame_id).thread_id >= proto.fiber_thread_id_base) return true;
        self.refreshFibersLinux();
        return self.fiber_count > 0;
    }

    /// Reads CPU registers (`x0..x30`, `sp`, `pc`, `pstate`), Fiber Inspector variables,
    /// or locals for `frame_id`.
    pub fn readVariables(
        self: *LinuxAarch64PtraceBackend,
        scope: proto.VariableScope,
        frame_id: u32,
        out_vars: []proto.VariableEntry,
    ) proto.BackendError!usize {
        if (comptime !is_linux_aarch64) return error.UnsupportedPlatform;
        return self.readVariablesLinux(scope, frame_id, out_vars);
    }

    /// Drains non-blocking stdout/stderr chunks captured from the tracee pipes.
    pub fn drainOutput(self: *LinuxAarch64PtraceBackend, out_chunks: []proto.OutputChunk) usize {
        if (comptime !is_linux_aarch64) return 0;
        return self.drainOutputLinux(out_chunks);
    }

    /// Kills and reaps the child tracee and closes capture pipes idempotently.
    pub fn terminate(self: *LinuxAarch64PtraceBackend) void {
        if (comptime !is_linux_aarch64) return;
        self.terminateLinux();
    }

    // ------------------------------------------------------------------------
    // Linux aarch64 Implementation
    // ------------------------------------------------------------------------

    fn launchLinux(
        self: *LinuxAarch64PtraceBackend,
        program: []const u8,
        cwd: ?[]const u8,
        args: []const proto.LaunchArg,
    ) proto.BackendError!void {
        const linux = std.os.linux;

        self.terminateLinux();
        if (self.elf_file) |*ef| {
            ef.deinit(self.gpa);
            self.elf_file = null;
        }
        self.breakpoint_count = 0;
        self.pending_rearm_addr = null;
        self.pending_signal = 0;
        self.load_bias = 0;
        self.is_pie = false;
        self.pt_load_count = 0;
        self.fiber_registry_addr = null;
        self.fiber_count = 0;

        const file = Io.Dir.cwd().openFile(self.io, program, .{}) catch |err| switch (err) {
            error.FileNotFound => return error.BinaryNotFound,
            else => return error.LaunchFailed,
        };
        defer file.close(self.io);

        const file_stat = file.stat(self.io) catch return error.LaunchFailed;
        const elf_inode: u64 = @intCast(file_stat.inode);

        var loaded_elf = ElfFile.load(
            self.gpa,
            self.io,
            file,
            null,
            &ElfFile.DebugInfoSearchPaths.none,
        ) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => return error.InvalidElf,
        };
        errdefer loaded_elf.deinit(self.gpa);

        self.parseElfProgramHeaders(loaded_elf.mapped_file);
        if (loaded_elf.dwarf) |*dwarf| {
            dwarf.open(self.gpa, loaded_elf.endian) catch {};
            dwarf.populateRanges(self.gpa, loaded_elf.endian) catch {};
            for (dwarf.compile_unit_list.items) |*cu| {
                dwarf.populateSrcLocCache(self.gpa, loaded_elf.endian, cu) catch continue;
            }
        }

        var exec_arena_inst = std.heap.ArenaAllocator.init(self.gpa);
        defer exec_arena_inst.deinit();
        const exec_arena = exec_arena_inst.allocator();

        const prog_z = try exec_arena.dupeSentinel(u8, program, 0);
        const cwd_z: ?[*:0]const u8 = if (cwd) |c| (try exec_arena.dupeSentinel(u8, c, 0)).ptr else null;

        const argv_buf = try exec_arena.alloc(?[*:0]const u8, args.len + 2);
        argv_buf[0] = prog_z.ptr;
        for (args, 0..) |*a, idx| {
            argv_buf[idx + 1] = (try exec_arena.dupeSentinel(u8, a.slice(), 0)).ptr;
        }
        argv_buf[args.len + 1] = null;
        const argv_ptr: [*:null]const ?[*:0]const u8 = @ptrCast(argv_buf.ptr);

        var env_list: std.ArrayList(?[*:0]const u8) = .empty;
        if (self.environ_map) |emap| {
            var it = emap.iterator();
            while (it.next()) |entry| {
                const kv = try std.fmt.allocPrintSentinel(exec_arena, "{s}={s}", .{ entry.key_ptr.*, entry.value_ptr.* }, 0);
                try env_list.append(exec_arena, kv.ptr);
            }
        }
        try env_list.append(exec_arena, null);
        const envp_ptr: [*:null]const ?[*:0]const u8 = @ptrCast(env_list.items.ptr);

        var stdout_pipe: [2]i32 = .{ -1, -1 };
        var stderr_pipe: [2]i32 = .{ -1, -1 };
        if (linux.errno(linux.pipe2(&stdout_pipe, .{ .CLOEXEC = true })) != .SUCCESS) {
            return error.LaunchFailed;
        }
        if (linux.errno(linux.pipe2(&stderr_pipe, .{ .CLOEXEC = true })) != .SUCCESS) {
            _ = linux.close(stdout_pipe[0]);
            _ = linux.close(stdout_pipe[1]);
            return error.LaunchFailed;
        }

        // `linux.fork()` uses `clone(SIGCHLD, 0)` automatically on aarch64.
        const fork_rc = linux.fork();
        if (linux.errno(fork_rc) != .SUCCESS) {
            _ = linux.close(stdout_pipe[0]);
            _ = linux.close(stdout_pipe[1]);
            _ = linux.close(stderr_pipe[0]);
            _ = linux.close(stderr_pipe[1]);
            return error.LaunchFailed;
        }

        if (fork_rc == 0) {
            const devnull_rc = linux.openat(linux.AT.FDCWD, "/dev/null", .{ .ACCMODE = .RDONLY }, 0);
            if (linux.errno(devnull_rc) == .SUCCESS) {
                const null_fd: i32 = @intCast(devnull_rc);
                if (null_fd != 0) {
                    _ = linux.dup3(null_fd, 0, 0);
                    _ = linux.close(null_fd);
                }
            }
            redirectChildFd(stdout_pipe[1], 1);
            redirectChildFd(stderr_pipe[1], 2);
            if (stdout_pipe[0] > 2) _ = linux.close(stdout_pipe[0]);
            if (stdout_pipe[1] > 2) _ = linux.close(stdout_pipe[1]);
            if (stderr_pipe[0] > 2) _ = linux.close(stderr_pipe[0]);
            if (stderr_pipe[1] > 2) _ = linux.close(stderr_pipe[1]);

            if (cwd_z) |cz| {
                if (linux.errno(linux.chdir(cz)) != .SUCCESS) linux.exit_group(126);
            }
            if (linux.errno(linux.ptrace(linux.PTRACE.TRACEME, 0, 0, 0, 0)) != .SUCCESS) {
                linux.exit_group(125);
            }
            _ = linux.execve(prog_z.ptr, argv_ptr, envp_ptr);
            linux.exit_group(127);
        }

        const child_pid: i32 = @intCast(fork_rc);
        _ = linux.close(stdout_pipe[1]);
        _ = linux.close(stderr_pipe[1]);
        setNonBlocking(stdout_pipe[0]);
        setNonBlocking(stderr_pipe[0]);

        self.pid = child_pid;
        self.stdout_fd = stdout_pipe[0];
        self.stderr_fd = stderr_pipe[0];

        const status = waitPidRetry(child_pid) catch {
            self.terminateLinux();
            return error.LaunchFailed;
        };
        if (!linux.W.IFSTOPPED(status) or linux.W.STOPSIG(status) != .TRAP) {
            if (linux.W.IFSTOPPED(status)) {
                self.terminateLinux();
            } else {
                self.pid = null;
                self.closePipes();
            }
            return error.LaunchFailed;
        }

        _ = linux.ptrace(linux.PTRACE.SETOPTIONS, child_pid, 0, linux.PTRACE.O.EXITKILL, 0);

        if (self.is_pie) {
            self.load_bias = self.resolvePieLoadBias(child_pid, elf_inode, program) catch 0;
        } else {
            self.load_bias = 0;
        }

        self.elf_file = loaded_elf;
        self.fiber_registry_addr = self.findElfSymbolAddr("__zest_debug_fiber_registry");
    }

    fn findElfSymbolAddr(self: *const LinuxAarch64PtraceBackend, sym_name: []const u8) ?u64 {
        const ef = if (self.elf_file) |*e| e else return null;
        const symtab = ef.symtab orelse return null;
        const strtab = ef.strtab orelse return null;
        if (symtab.entry_size != @sizeOf(elf.Elf64_Sym) or symtab.bytes.len % symtab.entry_size != 0) return null;
        const syms: []align(1) const elf.Elf64_Sym = @ptrCast(symtab.bytes);
        for (syms) |sym| {
            if (sym.st_name >= strtab.len or sym.st_value == 0) continue;
            const name = mem.sliceTo(strtab[sym.st_name..], 0);
            if (mem.eql(u8, name, sym_name)) {
                return sym.st_value +% self.load_bias;
            }
        }
        return null;
    }

    fn refreshFibersLinux(self: *LinuxAarch64PtraceBackend) void {
        self.fiber_count = 0;
        const reg_addr = self.fiber_registry_addr orelse return;
        if (self.pid == null) return;

        var hdr_bytes: [proto.fiber_header_size]u8 = @splat(0);
        self.peekBytes(reg_addr, &hdr_bytes) catch return;
        const hdr = proto.decodeFiberHeader(&hdr_bytes) orelse return;
        self.active_fiber_id = hdr.active_fiber_id;
        if (hdr.entries_ptr == 0) return;

        const n_slots: usize = @min(hdr.slot_count, max_cached_fibers);
        var ent_bytes: [proto.fiber_entry_size]u8 = @splat(0);
        for (0..n_slots) |idx| {
            const addr = hdr.entries_ptr +% @as(u64, idx) * hdr.entry_stride;
            self.peekBytes(addr, &ent_bytes) catch break;
            var entry = proto.decodeFiberEntry(&ent_bytes) orelse continue;
            entry.slot_idx = @intCast(idx);
            if (entry.spawn_file_ptr != 0 and entry.spawn_file_len > 0) {
                var path_tmp: [proto.max_path_bytes]u8 = @splat(0);
                const rlen: usize = @intCast(@min(entry.spawn_file_len, proto.max_path_bytes));
                if (self.peekBytes(entry.spawn_file_ptr, path_tmp[0..rlen])) |_| {
                    entry.spawn_file = proto.TextBuf(proto.max_path_bytes).fromSliceTrunc(path_tmp[0..rlen]);
                } else |_| {}
            } else if (entry.spawn_pc != 0) {
                const loc = self.resolveRuntimePc(entry.spawn_pc -| 4);
                if (!loc.source_path.isEmpty()) {
                    entry.spawn_file = loc.source_path;
                    entry.spawn_line = loc.line;
                }
            }
            if (self.fiber_count < max_cached_fibers) {
                self.fibers[self.fiber_count] = entry;
                self.fiber_count += 1;
            }
        }
    }

    fn parseElfProgramHeaders(self: *LinuxAarch64PtraceBackend, mapped: []const u8) void {
        var fr: Io.Reader = .fixed(mapped);
        const hdr = elf.Header.read(&fr) catch return;
        self.is_pie = (hdr.type == .DYN);
        var it = hdr.iterateProgramHeadersBuffer(mapped);
        while (it.next() catch null) |phdr| {
            if (phdr.type != .LOAD) continue;
            if (self.pt_load_count < max_pt_loads) {
                self.pt_loads[self.pt_load_count] = .{ .p_offset = phdr.offset, .p_vaddr = phdr.vaddr };
                self.pt_load_count += 1;
            }
        }
    }

    fn resolvePieLoadBias(self: *const LinuxAarch64PtraceBackend, pid: i32, elf_inode: u64, program: []const u8) !u64 {
        var path_buf: [64]u8 = undefined;
        const maps_path = try std.fmt.bufPrint(&path_buf, "/proc/{d}/maps", .{pid});
        const maps_file = try Io.Dir.cwd().openFile(self.io, maps_path, .{});
        defer maps_file.close(self.io);

        var maps_buf: Io.Writer.Allocating = .init(self.gpa);
        defer maps_buf.deinit();
        var read_buf: [4096]u8 = undefined;
        var reader = maps_file.reader(self.io, &read_buf);
        while (true) {
            var chunk: [4096]u8 = undefined;
            const n = reader.interface.readSliceShort(&chunk) catch break;
            if (n == 0) break;
            try maps_buf.writer.writeAll(chunk[0..n]);
            if (maps_buf.written().len > 4 * 1024 * 1024) break;
        }

        const prog_base = proto.pathBasename(program);
        var fallback_bias: ?u64 = null;
        var lines = mem.splitScalar(u8, maps_buf.written(), '\n');
        while (lines.next()) |line| {
            if (line.len == 0) continue;
            var fields = mem.tokenizeAny(u8, line, " \t");
            const range_str = fields.next() orelse continue;
            _ = fields.next() orelse continue;
            const off_str = fields.next() orelse continue;
            _ = fields.next() orelse continue;
            const ino_str = fields.next() orelse continue;
            const pathname = mem.trim(u8, fields.rest(), " \t");

            const dash = mem.indexOfScalar(u8, range_str, '-') orelse continue;
            const map_start = std.fmt.parseInt(u64, range_str[0..dash], 16) catch continue;
            const map_offset = std.fmt.parseInt(u64, off_str, 16) catch continue;
            const map_ino = std.fmt.parseInt(u64, ino_str, 10) catch continue;

            const inode_match = (elf_inode != 0 and map_ino == elf_inode);
            const path_match = pathname.len > 0 and (mem.eql(u8, pathname, program) or
                mem.eql(u8, proto.pathBasename(pathname), prog_base));
            if (!inode_match and !path_match) continue;

            const bias = self.computeBiasForMapping(map_start, map_offset);
            if (inode_match) return bias;
            if (fallback_bias == null) fallback_bias = bias;
        }
        return fallback_bias orelse 0;
    }

    fn computeBiasForMapping(self: *const LinuxAarch64PtraceBackend, map_start: u64, map_offset: u64) u64 {
        const page_mask: u64 = ~@as(u64, 0xFFF);
        for (self.pt_loads[0..self.pt_load_count]) |seg| {
            if ((seg.p_offset & page_mask) == (map_offset & page_mask)) {
                return map_start -% (seg.p_vaddr & page_mask);
            }
        }
        // Fallback for 16 KiB / 64 KiB ARM64 page kernels where mapping offset is wider-aligned:
        // compute bias relative to the lowest PT_LOAD vaddr.
        if (self.pt_load_count > 0) {
            var lowest = self.pt_loads[0].p_vaddr & page_mask;
            for (self.pt_loads[1..self.pt_load_count]) |seg| {
                const v = seg.p_vaddr & page_mask;
                if (v < lowest) lowest = v;
            }
            return map_start -% lowest;
        }
        return map_start;
    }

    fn setBreakpointsLinux(
        self: *LinuxAarch64PtraceBackend,
        source_path: []const u8,
        lines: []const u32,
        out_resolved: []proto.ResolvedBreakpoint,
    ) proto.BackendError!usize {
        if (self.pid == null) return error.NotRunning;

        var i: usize = 0;
        while (i < self.breakpoint_count) {
            const bp = &self.breakpoints[i];
            if (bp.kind == .user and pathsMatchFile(bp.source_path.slice(), source_path)) {
                if (bp.armed) self.disarmBreakpoint(bp) catch {};
                if (self.pending_rearm_addr) |pending| {
                    if (pending == bp.runtime_addr) self.pending_rearm_addr = null;
                }
                self.removeBreakpointAt(i);
            } else {
                i += 1;
            }
        }

        const count = @min(lines.len, out_resolved.len);
        for (0..count) |idx| {
            const req_line = lines[idx];
            const maybe_loc = self.resolveLineToElfPc(source_path, req_line);
            if (maybe_loc == null) {
                out_resolved[idx] = .{
                    .id = 0,
                    .requested_line = req_line,
                    .resolved_line = req_line,
                    .status = .unverified,
                    .message = proto.TextBuf(proto.max_name_bytes).fromSliceTrunc("no executable line found in DWARF info"),
                };
                continue;
            }
            const resolved = maybe_loc.?;
            const runtime_addr = resolved.elf_pc +% self.load_bias;

            if (self.findBreakpointByAddr(runtime_addr, .user)) |existing| {
                out_resolved[idx] = .{
                    .id = existing.id,
                    .requested_line = req_line,
                    .resolved_line = resolved.line,
                    .address = runtime_addr,
                    .status = .verified,
                };
                continue;
            }

            if (self.breakpoint_count >= max_breakpoints) return error.BreakpointLimitReached;
            const bp_id = self.next_bp_id;
            self.next_bp_id +%= 1;

            var bp: Breakpoint = .{
                .id = bp_id,
                .runtime_addr = runtime_addr,
                .line = resolved.line,
                .source_path = proto.TextBuf(proto.max_path_bytes).fromSliceTrunc(source_path),
                .kind = .user,
                .armed = false,
            };
            self.armBreakpoint(&bp) catch {
                out_resolved[idx] = .{
                    .id = bp_id,
                    .requested_line = req_line,
                    .resolved_line = resolved.line,
                    .address = runtime_addr,
                    .status = .unverified,
                    .message = proto.TextBuf(proto.max_name_bytes).fromSliceTrunc("failed to patch brk #0 at target address"),
                };
                continue;
            };

            self.breakpoints[self.breakpoint_count] = bp;
            self.breakpoint_count += 1;
            out_resolved[idx] = .{
                .id = bp_id,
                .requested_line = req_line,
                .resolved_line = resolved.line,
                .address = runtime_addr,
                .status = .verified,
            };
        }
        return count;
    }

    const ResolvedLinePc = struct { elf_pc: u64, line: u32 };

    fn resolveLineToElfPc(self: *LinuxAarch64PtraceBackend, source_path: []const u8, requested_line: u32) ?ResolvedLinePc {
        const ef = if (self.elf_file) |*e| e else return null;
        const dwarf = if (ef.dwarf) |*d| d else return null;
        var best_score: u8 = 0;
        var best_line: u32 = std.math.maxInt(u32);
        var best_pc: u64 = std.math.maxInt(u64);
        var found = false;
        var full_path_buf: [1024]u8 = undefined;

        for (dwarf.compile_unit_list.items) |*cu| {
            const slc = if (cu.src_loc_cache) |*s| s else continue;
            if (slc.files.len == 0) continue;
            const file_scores = self.gpa.alloc(u8, slc.files.len) catch continue;
            defer self.gpa.free(file_scores);
            var cu_max_score: u8 = 0;
            for (slc.files, 0..) |*fentry, fidx| {
                const dir_name = if (fentry.dir_index < slc.directories.len) slc.directories[fentry.dir_index].path else "";
                const joined = joinDwarfPath(&full_path_buf, dir_name, fentry.path);
                const score = matchPathScore(joined, source_path);
                file_scores[fidx] = score;
                if (score > cu_max_score) cu_max_score = score;
            }
            if (cu_max_score == 0 or cu_max_score < best_score) continue;

            const keys = slc.line_table.keys();
            const vals = slc.line_table.values();
            const file_offset: u32 = @intFromBool(slc.version < 5);
            for (keys, vals) |pc, entry| {
                if (entry.isInvalid() or entry.line == 0 or entry.file < file_offset) continue;
                const fidx = entry.file - file_offset;
                if (fidx >= file_scores.len) continue;
                const score = file_scores[fidx];
                if (score == 0 or score < best_score or entry.line < requested_line) continue;
                if (entry.line - requested_line > max_line_snap_delta) continue;
                if (score > best_score or entry.line < best_line or (entry.line == best_line and pc < best_pc)) {
                    best_score = score;
                    best_line = entry.line;
                    best_pc = pc;
                    found = true;
                }
            }
        }
        if (!found) return null;
        return .{ .elf_pc = best_pc, .line = best_line };
    }

    fn resolveRuntimePc(self: *LinuxAarch64PtraceBackend, runtime_pc: u64) SourceLocationInfo {
        var info: SourceLocationInfo = .{};
        const ef = if (self.elf_file) |*e| e else return info;
        const elf_vaddr = runtime_pc -% self.load_bias;

        if (ef.dwarf) |*dwarf| {
            if (dwarf.getSymbolName(elf_vaddr)) |sym_name| {
                info.func_name = proto.TextBuf(proto.max_name_bytes).fromSliceTrunc(sym_name);
            }
            if (dwarf.findCompileUnit(ef.endian, elf_vaddr)) |cu| {
                if (cu.src_loc_cache) |*slc| {
                    if (slc.findSource(elf_vaddr)) |entry| {
                        const file_offset: u32 = @intFromBool(slc.version < 5);
                        if (!entry.isInvalid() and entry.file >= file_offset) {
                            const fidx = entry.file - file_offset;
                            if (fidx < slc.files.len) {
                                const fentry = &slc.files[fidx];
                                const dir_name = if (fentry.dir_index < slc.directories.len) slc.directories[fentry.dir_index].path else "";
                                var path_buf: [1024]u8 = undefined;
                                const joined = joinDwarfPath(&path_buf, dir_name, fentry.path);
                                info.source_path = proto.TextBuf(proto.max_path_bytes).fromSliceTrunc(joined);
                                info.line = entry.line;
                                info.column = entry.column;
                            }
                        }
                    } else |_| {}
                }
            } else |_| {}
        }
        if (info.func_name.isEmpty()) {
            if (ef.searchSymtab(self.gpa, elf_vaddr)) |sym| {
                if (sym.name) |n| info.func_name = proto.TextBuf(proto.max_name_bytes).fromSliceTrunc(n);
            } else |_| {}
        }
        return info;
    }

    fn resumeTargetLinux(self: *LinuxAarch64PtraceBackend, mode: proto.StepMode) proto.BackendError!proto.StopEvent {
        if (self.pid == null) return error.NotRunning;
        return switch (mode) {
            .run => self.continueUntilStop(),
            .step_in, .step_over => self.stepSource(mode),
            .step_out => self.stepOut(),
        };
    }

    const SingleStepOutcome = union(enum) {
        stepped: UserPtRegs,
        stop_event: proto.StopEvent,
    };

    fn stepOneInstruction(self: *LinuxAarch64PtraceBackend) proto.BackendError!SingleStepOutcome {
        const linux = std.os.linux;
        const pid = self.pid orelse return error.NotRunning;
        const regs_before = try self.getRegs();

        var rearm_addr: ?u64 = null;
        if (self.pending_rearm_addr) |pending| {
            self.pending_rearm_addr = null;
            if (pending == regs_before.pc) {
                rearm_addr = pending;
            } else if (self.findBreakpointByAddr(pending, .user)) |bp| {
                self.armBreakpoint(bp) catch {};
            }
        }
        if (self.findArmedBreakpointByAddr(regs_before.pc)) |bp| {
            try self.disarmBreakpoint(bp);
            rearm_addr = bp.runtime_addr;
        }

        const sig_to_deliver: usize = self.pending_signal;
        self.pending_signal = 0;

        if (linux.errno(linux.ptrace(linux.PTRACE.SINGLESTEP, pid, 0, sig_to_deliver, 0)) != .SUCCESS) {
            self.pending_signal = @intCast(sig_to_deliver);
            if (rearm_addr) |addr| {
                if (self.findAnyBreakpointByAddr(addr)) |bp| self.armBreakpoint(bp) catch {};
            }
            return error.PtraceFailed;
        }

        const status = waitPidRetry(pid) catch return error.PtraceFailed;
        if (linux.W.IFSTOPPED(status)) {
            if (rearm_addr) |addr| {
                if (self.findAnyBreakpointByAddr(addr)) |bp| self.armBreakpoint(bp) catch {};
            }
        }
        if (linux.W.IFEXITED(status)) {
            self.pid = null;
            return .{ .stop_event = .{ .exited = .{ .exit_code = linux.W.EXITSTATUS(status) } } };
        }
        if (linux.W.IFSIGNALED(status)) {
            const sig = @backingInt(linux.W.TERMSIG(status));
            self.pid = null;
            return .{ .stop_event = .{ .terminated = .{ .signal = sig } } };
        }
        if (linux.W.IFSTOPPED(status)) {
            const sig = linux.W.STOPSIG(status);
            const regs_after = try self.getRegs();
            if (sig != .TRAP) {
                self.pending_signal = @backingInt(sig);
                return .{ .stop_event = self.makeSignalStopEvent(sig, regs_after.pc) };
            }
            return .{ .stepped = regs_after };
        }
        return error.PtraceFailed;
    }

    fn continueUntilStop(self: *LinuxAarch64PtraceBackend) proto.BackendError!proto.StopEvent {
        const linux = std.os.linux;
        const pid = self.pid orelse return error.NotRunning;
        const regs_start = try self.getRegs();

        if (self.pending_rearm_addr != null or self.findArmedBreakpointByAddr(regs_start.pc) != null) {
            switch (try self.stepOneInstruction()) {
                .stop_event => |ev| return ev,
                .stepped => |regs_after| {
                    if (self.findBreakpointByAddr(regs_after.pc, .user)) |bp| {
                        return .{ .stopped = .{ .reason = .breakpoint, .thread_id = 1, .pc = regs_after.pc, .breakpoint_id = bp.id } };
                    }
                },
            }
        }

        const sig_to_deliver: usize = self.pending_signal;
        self.pending_signal = 0;
        if (linux.errno(linux.ptrace(linux.PTRACE.CONT, pid, 0, sig_to_deliver, 0)) != .SUCCESS) {
            self.pending_signal = @intCast(sig_to_deliver);
            return error.PtraceFailed;
        }

        const status = waitPidRetry(pid) catch return error.PtraceFailed;
        if (linux.W.IFEXITED(status)) {
            self.pid = null;
            return .{ .exited = .{ .exit_code = linux.W.EXITSTATUS(status) } };
        }
        if (linux.W.IFSIGNALED(status)) {
            const sig = @backingInt(linux.W.TERMSIG(status));
            self.pid = null;
            return .{ .terminated = .{ .signal = sig } };
        }
        if (linux.W.IFSTOPPED(status)) {
            const sig = linux.W.STOPSIG(status);
            const regs = try self.getRegs();
            if (sig == .TRAP) {
                // On ARM64, `brk #0` stops with `pc` pointing directly at the trapped instruction.
                if (self.findArmedBreakpointByAddr(regs.pc)) |bp| {
                    try self.disarmBreakpoint(bp);
                    if (bp.kind == .temp) {
                        self.removeTempBreakpoints();
                        return .{ .stopped = .{ .reason = .step, .thread_id = 1, .pc = regs.pc } };
                    }
                    self.pending_rearm_addr = regs.pc;
                    return .{ .stopped = .{ .reason = .breakpoint, .thread_id = 1, .pc = regs.pc, .breakpoint_id = bp.id } };
                }
                return .{ .stopped = .{ .reason = .step, .thread_id = 1, .pc = regs.pc } };
            }
            self.pending_signal = @backingInt(sig);
            return self.makeSignalStopEvent(sig, regs.pc);
        }
        return error.PtraceFailed;
    }

    fn makeSignalStopEvent(self: *LinuxAarch64PtraceBackend, sig: std.os.linux.SIG, pc: u64) proto.StopEvent {
        const is_exception = switch (sig) {
            .ABRT, .SEGV, .BUS, .ILL, .FPE => true,
            else => false,
        };
        const reason: proto.StopReason = if (is_exception) .exception else .signal;
        const loc = self.resolveRuntimePc(pc);
        const is_panic = sig == .ABRT or mem.indexOf(u8, loc.func_name.slice(), "panic") != null;
        const desc = if (is_exception and is_panic)
            proto.TextBuf(proto.max_name_bytes).fromFmt("panic ({s})", .{@tagName(sig)})
        else if (is_exception)
            proto.TextBuf(proto.max_name_bytes).fromFmt("exception: {s}", .{@tagName(sig)})
        else
            proto.TextBuf(proto.max_name_bytes).fromFmt("signal {s}", .{@tagName(sig)});
        return .{
            .stopped = .{
                .reason = reason,
                .thread_id = 1,
                .pc = pc,
                .signal = @backingInt(sig),
                .description = desc,
            },
        };
    }

    /// Continues until a temporary return breakpoint at `ret_addr` fires at or above
    /// `expected_caller_sp` (handling recursive ARM64 calls cleanly without stopping in
    /// inner invocations), or until a user breakpoint / signal / exception / exit occurs.
    fn continueToReturnFrame(
        self: *LinuxAarch64PtraceBackend,
        ret_addr: u64,
        expected_caller_sp: u64,
    ) proto.BackendError!proto.StopEvent {
        defer self.removeTempBreakpoints();

        var recursion_hops: usize = 0;
        while (recursion_hops < max_step_instructions) : (recursion_hops += 1) {
            if (self.findBreakpointByAddr(ret_addr, .user) == null) {
                try self.plantTempBreakpoint(ret_addr);
            }
            const ev = try self.continueUntilStop();
            switch (ev) {
                .stopped => |s| {
                    if (s.reason == .breakpoint or s.reason == .signal or s.reason == .exception) {
                        return ev;
                    }
                    const cur_regs = try self.getRegs();
                    if (cur_regs.pc == ret_addr and cur_regs.sp < expected_caller_sp) {
                        continue;
                    }
                    return ev;
                },
                .exited, .terminated => return ev,
            }
        }
        const regs = try self.getRegs();
        return .{ .stopped = .{ .reason = .step, .thread_id = 1, .pc = regs.pc } };
    }

    fn stepSource(self: *LinuxAarch64PtraceBackend, mode: proto.StepMode) proto.BackendError!proto.StopEvent {
        defer self.removeTempBreakpoints();
        const start_regs = try self.getRegs();
        const start_loc = self.resolveRuntimePc(start_regs.pc);
        var prev_regs = start_regs;

        var steps: usize = 0;
        while (steps < max_step_instructions) : (steps += 1) {
            var cur_regs: UserPtRegs = undefined;
            switch (try self.stepOneInstruction()) {
                .stop_event => |ev| return ev,
                .stepped => |r| cur_regs = r,
            }
            // On `step_over`, if `bl`/`blr` jumped away setting `x30 == prev_pc + 4`, skip the callee
            // only if we successfully armed a return breakpoint (never letting PTRACE_CONT run free).
            if (mode == .step_over and cur_regs.regs[30] == prev_regs.pc +% 4 and cur_regs.pc != prev_regs.pc +% 4) {
                const ret_addr = prev_regs.pc +% 4;
                const can_skip = if (self.findBreakpointByAddr(ret_addr, .user) != null)
                    true
                else blk: {
                    self.plantTempBreakpoint(ret_addr) catch break :blk false;
                    break :blk true;
                };
                if (can_skip) {
                    const ev = try self.continueToReturnFrame(ret_addr, prev_regs.sp);
                    switch (ev) {
                        .stopped => |s| {
                            if (s.reason == .breakpoint or s.reason == .signal or s.reason == .exception) return ev;
                            cur_regs = try self.getRegs();
                        },
                        .exited, .terminated => return ev,
                    }
                }
            }
            if (self.findBreakpointByAddr(cur_regs.pc, .user)) |bp| {
                return .{ .stopped = .{ .reason = .breakpoint, .thread_id = 1, .pc = cur_regs.pc, .breakpoint_id = bp.id } };
            }
            const cur_loc = self.resolveRuntimePc(cur_regs.pc);
            if (cur_loc.line != 0 and (cur_loc.line != start_loc.line or !mem.eql(u8, cur_loc.source_path.slice(), start_loc.source_path.slice()))) {
                return .{ .stopped = .{ .reason = .step, .thread_id = 1, .pc = cur_regs.pc } };
            }
            prev_regs = cur_regs;
        }
        const final_regs = try self.getRegs();
        return .{ .stopped = .{ .reason = .step, .thread_id = 1, .pc = final_regs.pc } };
    }

    fn stepOut(self: *LinuxAarch64PtraceBackend) proto.BackendError!proto.StopEvent {
        defer self.removeTempBreakpoints();
        const regs = try self.getRegs();
        const fp = regs.regs[29];
        const has_fp_frame = (fp != 0 and fp >= regs.sp and (fp & 7) == 0);
        const ret_addr = if (has_fp_frame)
            self.peekWord(fp +% 8) catch regs.regs[30]
        else
            regs.regs[30];
        if (ret_addr == 0) return self.stepSource(.step_over);
        if (self.findBreakpointByAddr(ret_addr, .user) == null) {
            self.plantTempBreakpoint(ret_addr) catch return self.stepSource(.step_over);
        }
        const expected_caller_sp = if (has_fp_frame) fp +% 16 else regs.sp;
        return self.continueToReturnFrame(ret_addr, expected_caller_sp);
    }

    fn unwindChain(
        self: *LinuxAarch64PtraceBackend,
        thread_id: u32,
        start_pc: u64,
        start_fp: u64,
        start_sp: u64,
        out_frames: []proto.StackFrame,
    ) usize {
        const max_out = @min(out_frames.len, proto.max_stack_frames);
        if (max_out == 0 or start_pc == 0) return 0;

        const top_loc = self.resolveRuntimePc(start_pc);
        out_frames[0] = .{
            .id = proto.encodeFrameId(thread_id, 0),
            .name = top_loc.func_name,
            .source_path = top_loc.source_path,
            .line = top_loc.line,
            .column = top_loc.column,
            .pc = start_pc,
        };
        var count: usize = 1;
        var cur_fp = start_fp;
        var prev_sp = start_sp;
        while (count < max_out) {
            if (cur_fp == 0 or cur_fp < prev_sp or (cur_fp & 7) != 0) break;
            const saved_fp = self.peekWord(cur_fp) catch break;
            const saved_lr = self.peekWord(cur_fp +% 8) catch break;
            if (saved_lr == 0) break;
            const lookup_pc = saved_lr -| 4;
            const loc = self.resolveRuntimePc(lookup_pc);
            out_frames[count] = .{
                .id = proto.encodeFrameId(thread_id, @intCast(count)),
                .name = loc.func_name,
                .source_path = loc.source_path,
                .line = loc.line,
                .column = loc.column,
                .pc = saved_lr,
            };
            count += 1;
            if (saved_fp <= cur_fp or (saved_fp - cur_fp) > 16 * 1024 * 1024) break;
            prev_sp = cur_fp;
            cur_fp = saved_fp;
        }
        return count;
    }

    fn stackTraceForThreadLinux(
        self: *LinuxAarch64PtraceBackend,
        thread_id: u32,
        out_frames: []proto.StackFrame,
    ) proto.BackendError!usize {
        if (self.pid == null) return error.NotRunning;
        const regs = try self.getRegs();

        if (thread_id < proto.fiber_thread_id_base) {
            return self.unwindChain(1, regs.pc, regs.regs[29], regs.sp, out_frames);
        }

        self.refreshFibersLinux();
        const target_slot: u32 = thread_id - proto.fiber_thread_id_base;
        for (self.fibers[0..self.fiber_count]) |*fib| {
            if (fib.slot_idx != target_slot) continue;
            var count = if (fib.state == .running or fib.id == self.active_fiber_id)
                self.unwindChain(thread_id, regs.pc, regs.regs[29], regs.sp, out_frames)
            else
                self.unwindChain(thread_id, fib.saved_ip, fib.saved_fp, fib.saved_sp, out_frames);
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

    fn readVariablesLinux(
        self: *LinuxAarch64PtraceBackend,
        scope: proto.VariableScope,
        frame_id: u32,
        out_vars: []proto.VariableEntry,
    ) proto.BackendError!usize {
        if (self.pid == null) return error.NotRunning;
        const decoded = proto.decodeFrameId(frame_id);

        switch (scope) {
            .fiber => {
                self.refreshFibersLinux();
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
                const regs = try self.getRegs();
                var count: usize = 0;
                for (0..31) |i| {
                    if (count >= out_vars.len) break;
                    out_vars[count] = .{
                        .name = proto.TextBuf(proto.max_name_bytes).fromFmt("x{d}", .{i}),
                        .value = proto.TextBuf(proto.max_value_bytes).fromFmt("0x{x:0>16}", .{regs.regs[i]}),
                        .type_name = proto.TextBuf(proto.max_type_bytes).fromSliceTrunc("u64"),
                    };
                    count += 1;
                }
                const specials = [_]struct { name: []const u8, val: u64 }{
                    .{ .name = "sp", .val = regs.sp },
                    .{ .name = "pc", .val = regs.pc },
                    .{ .name = "pstate", .val = regs.pstate },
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

    fn drainOutputLinux(self: *LinuxAarch64PtraceBackend, out_chunks: []proto.OutputChunk) usize {
        var count: usize = 0;
        if (count < out_chunks.len) {
            if (self.stdout_fd) |fd| {
                if (readNonBlockingChunk(fd)) |res| {
                    if (res.eof) {
                        _ = std.os.linux.close(fd);
                        self.stdout_fd = null;
                    } else if (!res.text.isEmpty()) {
                        out_chunks[count] = .{ .category = .stdout, .text = res.text };
                        count += 1;
                    }
                }
            }
        }
        if (count < out_chunks.len) {
            if (self.stderr_fd) |fd| {
                if (readNonBlockingChunk(fd)) |res| {
                    if (res.eof) {
                        _ = std.os.linux.close(fd);
                        self.stderr_fd = null;
                    } else if (!res.text.isEmpty()) {
                        out_chunks[count] = .{ .category = .stderr, .text = res.text };
                        count += 1;
                    }
                }
            }
        }
        return count;
    }

    fn terminateLinux(self: *LinuxAarch64PtraceBackend) void {
        const linux = std.os.linux;
        if (self.pid) |pid| {
            _ = linux.kill(pid, .KILL);
            while (true) {
                const status = waitPidRetry(pid) catch break;
                if (linux.W.IFEXITED(status) or linux.W.IFSIGNALED(status)) break;
            }
            self.pid = null;
        }
        self.closePipes();
        self.breakpoint_count = 0;
        self.pending_rearm_addr = null;
        self.pending_signal = 0;
        self.fiber_count = 0;
    }

    fn closePipes(self: *LinuxAarch64PtraceBackend) void {
        const linux = std.os.linux;
        if (self.stdout_fd) |fd| {
            _ = linux.close(fd);
            self.stdout_fd = null;
        }
        if (self.stderr_fd) |fd| {
            _ = linux.close(fd);
            self.stderr_fd = null;
        }
    }

    // ------------------------------------------------------------------------
    // Low-Level ARM64 PTRACE_GETREGSET / PEEKDATA / brk #0 Helpers
    // ------------------------------------------------------------------------

    fn getRegs(self: *const LinuxAarch64PtraceBackend) proto.BackendError!UserPtRegs {
        const linux = std.os.linux;
        const pid = self.pid orelse return error.NotRunning;
        var regs: UserPtRegs = .{};
        var iov: Iovec = .{ .base = @intFromPtr(&regs), .len = @sizeOf(UserPtRegs) };
        if (linux.errno(linux.ptrace(linux.PTRACE.GETREGSET, pid, nt_prstatus, @intFromPtr(&iov), 0)) != .SUCCESS) {
            return error.PtraceFailed;
        }
        return regs;
    }

    fn setRegs(self: *const LinuxAarch64PtraceBackend, regs: *const UserPtRegs) proto.BackendError!void {
        const linux = std.os.linux;
        const pid = self.pid orelse return error.NotRunning;
        var iov: Iovec = .{ .base = @intFromPtr(regs), .len = @sizeOf(UserPtRegs) };
        if (linux.errno(linux.ptrace(linux.PTRACE.SETREGSET, pid, nt_prstatus, @intFromPtr(&iov), 0)) != .SUCCESS) {
            return error.PtraceFailed;
        }
    }

    fn peekWord(self: *const LinuxAarch64PtraceBackend, addr: u64) proto.BackendError!u64 {
        const linux = std.os.linux;
        const pid = self.pid orelse return error.NotRunning;
        var word: u64 = 0;
        if (linux.errno(linux.ptrace(linux.PTRACE.PEEKDATA, pid, @intCast(addr), @intFromPtr(&word), 0)) != .SUCCESS) {
            return error.MemoryReadFailed;
        }
        return word;
    }

    fn pokeWord(self: *const LinuxAarch64PtraceBackend, addr: u64, word: u64) proto.BackendError!void {
        const linux = std.os.linux;
        const pid = self.pid orelse return error.NotRunning;
        if (linux.errno(linux.ptrace(linux.PTRACE.POKEDATA, pid, @intCast(addr), @intCast(word), 0)) != .SUCCESS) {
            return error.MemoryWriteFailed;
        }
    }

    fn peekBytes(self: *const LinuxAarch64PtraceBackend, addr: u64, out: []u8) proto.BackendError!void {
        var offset: usize = 0;
        while (offset < out.len) {
            const cur_addr = addr +% offset;
            const aligned = cur_addr & ~@as(u64, 7);
            const byte_in_word: usize = @intCast(cur_addr & 7);
            const word = try self.peekWord(aligned);
            const word_bytes = mem.toBytes(word);
            const take = @min(out.len - offset, 8 - byte_in_word);
            @memcpy(out[offset .. offset + take], word_bytes[byte_in_word .. byte_in_word + take]);
            offset += take;
        }
    }

    fn armBreakpoint(self: *LinuxAarch64PtraceBackend, bp: *Breakpoint) proto.BackendError!void {
        if (bp.armed) return;
        // ARM64 instructions are strictly 4-byte aligned; refuse unaligned patch addresses.
        if ((bp.runtime_addr & 3) != 0) return error.MemoryWriteFailed;
        const aligned = bp.runtime_addr & ~@as(u64, 7);
        const shift: u6 = @intCast((bp.runtime_addr & 4) * 8);
        const word = try self.peekWord(aligned);
        bp.orig_insn = @truncate(word >> shift);
        const patched = (word & ~(@as(u64, 0xFFFF_FFFF) << shift)) | (@as(u64, brk_zero_insn) << shift);
        try self.pokeWord(aligned, patched);
        bp.armed = true;
    }

    fn disarmBreakpoint(self: *LinuxAarch64PtraceBackend, bp: *Breakpoint) proto.BackendError!void {
        if (!bp.armed) return;
        const aligned = bp.runtime_addr & ~@as(u64, 7);
        const shift: u6 = @intCast((bp.runtime_addr & 4) * 8);
        const word = try self.peekWord(aligned);
        const restored = (word & ~(@as(u64, 0xFFFF_FFFF) << shift)) | (@as(u64, bp.orig_insn) << shift);
        try self.pokeWord(aligned, restored);
        bp.armed = false;
    }

    fn plantTempBreakpoint(self: *LinuxAarch64PtraceBackend, runtime_addr: u64) proto.BackendError!void {
        if (self.findAnyBreakpointByAddr(runtime_addr) != null) return;
        if (self.breakpoint_count >= max_breakpoints) return error.BreakpointLimitReached;
        var bp: Breakpoint = .{ .id = 0, .runtime_addr = runtime_addr, .kind = .temp };
        try self.armBreakpoint(&bp);
        self.breakpoints[self.breakpoint_count] = bp;
        self.breakpoint_count += 1;
    }

    fn removeTempBreakpoints(self: *LinuxAarch64PtraceBackend) void {
        var i: usize = 0;
        while (i < self.breakpoint_count) {
            const bp = &self.breakpoints[i];
            if (bp.kind == .temp) {
                if (bp.armed) self.disarmBreakpoint(bp) catch {};
                self.removeBreakpointAt(i);
            } else {
                i += 1;
            }
        }
    }

    fn removeBreakpointAt(self: *LinuxAarch64PtraceBackend, idx: usize) void {
        if (idx >= self.breakpoint_count) return;
        self.breakpoints[idx] = self.breakpoints[self.breakpoint_count - 1];
        self.breakpoint_count -= 1;
    }

    fn findBreakpointByAddr(self: *LinuxAarch64PtraceBackend, addr: u64, kind: BreakpointKind) ?*Breakpoint {
        for (self.breakpoints[0..self.breakpoint_count]) |*bp| {
            if (bp.runtime_addr == addr and bp.kind == kind) return bp;
        }
        return null;
    }

    fn findAnyBreakpointByAddr(self: *LinuxAarch64PtraceBackend, addr: u64) ?*Breakpoint {
        for (self.breakpoints[0..self.breakpoint_count]) |*bp| {
            if (bp.runtime_addr == addr) return bp;
        }
        return null;
    }

    fn findArmedBreakpointByAddr(self: *LinuxAarch64PtraceBackend, addr: u64) ?*Breakpoint {
        for (self.breakpoints[0..self.breakpoint_count]) |*bp| {
            if (bp.runtime_addr == addr and bp.armed) return bp;
        }
        return null;
    }
};

comptime {
    proto.DebuggerBackend.assertImpl(LinuxAarch64PtraceBackend);
}

fn redirectChildFd(old_fd: i32, target_fd: i32) void {
    const linux = std.os.linux;
    if (old_fd == target_fd) {
        _ = linux.fcntl(target_fd, linux.F.SETFD, 0);
    } else {
        _ = linux.dup3(old_fd, target_fd, 0);
    }
}

fn setNonBlocking(fd: i32) void {
    const linux = std.os.linux;
    const flags_rc = linux.fcntl(fd, linux.F.GETFL, 0);
    if (linux.errno(flags_rc) != .SUCCESS) return;
    const nonblock_flag: usize = @as(u32, @bitCast(linux.O{ .NONBLOCK = true }));
    _ = linux.fcntl(fd, linux.F.SETFL, flags_rc | nonblock_flag);
}

fn waitPidRetry(pid: i32) error{WaitFailed}!u32 {
    const linux = std.os.linux;
    while (true) {
        var status: u32 = 0;
        const rc = linux.waitpid(pid, @ptrCast(&status), 0);
        switch (linux.errno(rc)) {
            .SUCCESS => return status,
            .INTR => continue,
            else => return error.WaitFailed,
        }
    }
}

const NonBlockingReadResult = struct {
    text: proto.TextBuf(proto.max_output_chunk_bytes) = .empty(),
    eof: bool = false,
};

fn readNonBlockingChunk(fd: i32) ?NonBlockingReadResult {
    const linux = std.os.linux;
    var buf: [proto.max_output_chunk_bytes]u8 = undefined;
    while (true) {
        const rc = linux.read(fd, &buf, buf.len);
        switch (linux.errno(rc)) {
            .SUCCESS => {
                if (rc == 0) return .{ .eof = true };
                return .{ .text = proto.TextBuf(proto.max_output_chunk_bytes).fromSliceTrunc(buf[0..rc]) };
            },
            .INTR => continue,
            .AGAIN => return null,
            else => return .{ .eof = true },
        }
    }
}

fn joinDwarfPath(buf: []u8, dir_name: []const u8, file_name: []const u8) []const u8 {
    if (file_name.len > 0 and file_name[0] == '/') {
        const n = @min(file_name.len, buf.len);
        @memcpy(buf[0..n], file_name[0..n]);
        return buf[0..n];
    }
    if (dir_name.len == 0) {
        const n = @min(file_name.len, buf.len);
        @memcpy(buf[0..n], file_name[0..n]);
        return buf[0..n];
    }
    const trimmed_dir = mem.trimEnd(u8, dir_name, "/");
    const trimmed_file = if (mem.startsWith(u8, file_name, "./")) file_name[2..] else file_name;
    return std.fmt.bufPrint(buf, "{s}/{s}", .{ trimmed_dir, trimmed_file }) catch {
        const n = @min(file_name.len, buf.len);
        @memcpy(buf[0..n], file_name[0..n]);
        return buf[0..n];
    };
}

fn matchPathScore(dwarf_path: []const u8, requested_path: []const u8) u8 {
    if (dwarf_path.len == 0 or requested_path.len == 0) return 0;
    if (mem.eql(u8, dwarf_path, requested_path)) return 3;
    if (isPathSuffix(dwarf_path, requested_path) or isPathSuffix(requested_path, dwarf_path)) return 2;
    if (mem.eql(u8, proto.pathBasename(dwarf_path), proto.pathBasename(requested_path))) return 1;
    return 0;
}

fn isPathSuffix(full: []const u8, suffix: []const u8) bool {
    if (full.len <= suffix.len) return false;
    if (!mem.endsWith(u8, full, suffix)) return false;
    return full[full.len - suffix.len - 1] == '/';
}

fn pathsMatchFile(a: []const u8, b: []const u8) bool {
    return matchPathScore(a, b) >= 2 or mem.eql(u8, a, b);
}
