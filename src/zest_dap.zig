//! In-tree Zest Native Debugger & Debug Adapter Protocol (DAP) Server (`zest dap`).
//!
//! Architecture:
//! - Protocol framing, JSON decoding, and DAP session state live in pure `-fzest`-verified
//!   Core Zest (`src/zest_dap_proto.zest`).
//! - This module provides the thin unsafe Linux `x86_64` `ptrace` + ELF/DWARF backend
//!   (`LinuxX86PtraceBackend`), structurally implementing `dap_proto.DebuggerBackend`,
//!   plus the `zest dap` CLI entry point.
//! - On non-Linux or non-`x86_64` hosts, `LinuxX86PtraceBackend` still compiles cleanly
//!   and reports `error.UnsupportedPlatform` on launch so cross-platform compiler builds
//!   always succeed.

const std = @import("std");
const builtin = @import("builtin");
const Io = std.Io;
const mem = std.mem;
const elf = std.elf;
const DW = std.dwarf;
const process = std.process;
const Allocator = std.mem.Allocator;
const ElfFile = std.debug.ElfFile;
const Dwarf = std.debug.Dwarf;

pub const proto = @import("zest_dap_proto.zest");
pub const rsp = @import("zest_dap_rsp.zest");
pub const LinuxAarch64PtraceBackend = @import("zest_dap_linux_arm64.zig").LinuxAarch64PtraceBackend;
pub const MacosAarch64DebugserverBackend = @import("zest_dap_macos_arm64.zig").MacosAarch64DebugserverBackend;
pub const WindowsX86DebugBackend = @import("zest_dap_windows_x86.zig").WindowsX86DebugBackend;

const is_linux_x86_64 = builtin.os.tag == .linux and builtin.cpu.arch == .x86_64;

/// Comptime-selected native debugger backend for the current host OS and architecture.
///
/// Supports Linux `x86_64` (`ptrace`), Linux `aarch64` (`ptrace` + `PTRACE_GETREGSET`),
/// macOS `aarch64` (`debugserver`/`lldb-server` GDB RSP), and Windows `x86_64` (Win32 Debug API),
/// all structurally implementing `proto.DebuggerBackend`.
pub const NativeBackend = if (builtin.os.tag == .linux and builtin.cpu.arch == .x86_64)
    LinuxX86PtraceBackend
else if (builtin.os.tag == .linux and builtin.cpu.arch == .aarch64)
    LinuxAarch64PtraceBackend
else if (builtin.os.tag == .macos and builtin.cpu.arch == .aarch64)
    MacosAarch64DebugserverBackend
else if (builtin.os.tag == .windows and builtin.cpu.arch == .x86_64)
    WindowsX86DebugBackend
else
    LinuxX86PtraceBackend;

const usage_dap =
    \\Usage: zest dap [options]
    \\
    \\  Start the in-tree Zest Debug Adapter Protocol (DAP) server over stdio.
    \\  Supports native debugging on Linux (x86_64/aarch64), macOS (aarch64),
    \\  and Windows (x86_64), including first-class Zest Async Fiber Inspection.
    \\
    \\Options:
    \\  --stdio          Speak DAP JSON over stdin/stdout (default)
    \\  -h, --help       Print this help and exit
    \\
;

const CliAction = union(enum) {
    serve,
    help,
    unknown_arg: []const u8,
};

fn parseCliArgs(args: []const []const u8) CliAction {
    for (args) |arg| {
        if (mem.eql(u8, arg, "-h") or mem.eql(u8, arg, "--help")) {
            return .help;
        }
        if (mem.eql(u8, arg, "--stdio")) {
            continue;
        }
        return .{ .unknown_arg = arg };
    }
    return .serve;
}

/// CLI entry point for `zest dap`.
/// Serves Debug Adapter Protocol JSON messages over stdin/stdout until `disconnect` or EOF.
pub fn run(
    gpa: Allocator,
    arena: Allocator,
    io: Io,
    args: []const []const u8,
    environ_map: *const process.Environ.Map,
    zest_version: []const u8,
) !void {
    _ = arena;
    _ = zest_version;

    switch (parseCliArgs(args)) {
        .serve => {},
        .help => {
            try Io.File.stdout().writeStreamingAll(io, usage_dap);
            return process.cleanExit(io);
        },
        .unknown_arg => |arg| {
            var err_buf: [256]u8 = undefined;
            const msg = std.fmt.bufPrint(
                &err_buf,
                "error: unrecognized parameter for 'zest dap': '{s}'\n",
                .{arg},
            ) catch "error: unrecognized parameter for 'zest dap'\n";
            try Io.File.stderr().writeStreamingAll(io, msg);
            process.exit(1);
        },
    }

    var backend = NativeBackend.init(gpa, io, environ_map);
    defer backend.deinit();

    var session = proto.DapSession.init();
    var stdin_buf: [8192]u8 = undefined;
    var stdout_buf: [8192]u8 = undefined;
    var stdin_reader = Io.File.stdin().reader(io, &stdin_buf);
    var stdout_writer = Io.File.stdout().writer(io, &stdout_buf);

    try session.serve(gpa, &backend, &stdin_reader.interface, &stdout_writer.interface);
}

// ============================================================================
// Linux x86_64 User Registers & Breakpoint / Frame Tables
// ============================================================================

/// Exact Linux `x86_64` `user_regs_struct` ABI layout for `PTRACE_GETREGS` / `PTRACE_SETREGS`.
pub const UserRegs = extern struct {
    r15: u64 = 0,
    r14: u64 = 0,
    r13: u64 = 0,
    r12: u64 = 0,
    rbp: u64 = 0,
    rbx: u64 = 0,
    r11: u64 = 0,
    r10: u64 = 0,
    r9: u64 = 0,
    r8: u64 = 0,
    rax: u64 = 0,
    rcx: u64 = 0,
    rdx: u64 = 0,
    rsi: u64 = 0,
    rdi: u64 = 0,
    orig_rax: u64 = 0,
    rip: u64 = 0,
    cs: u64 = 0,
    eflags: u64 = 0,
    rsp: u64 = 0,
    ss: u64 = 0,
    fs_base: u64 = 0,
    gs_base: u64 = 0,
    ds: u64 = 0,
    es: u64 = 0,
    fs: u64 = 0,
    gs: u64 = 0,
};

const BreakpointKind = enum {
    user,
    temp,
};

const Breakpoint = struct {
    id: u32 = 0,
    runtime_addr: u64 = 0,
    orig_byte: u8 = 0,
    line: u32 = 0,
    source_path: proto.TextBuf(proto.max_path_bytes) = .empty(),
    kind: BreakpointKind = .user,
    armed: bool = false,
};

const PtLoadSegment = struct {
    p_offset: u64 = 0,
    p_vaddr: u64 = 0,
};

const FrameContext = struct {
    pc: u64 = 0,
    rbp: u64 = 0,
    rsp: u64 = 0,
    is_top_frame: bool = false,
};

const SourceLocationInfo = struct {
    func_name: proto.TextBuf(proto.max_name_bytes) = .empty(),
    source_path: proto.TextBuf(proto.max_path_bytes) = .empty(),
    line: u32 = 0,
    column: u32 = 0,
};

const max_breakpoints: usize = 256;
const max_pt_loads: usize = 16;
const max_step_instructions: usize = 8192;
const max_line_snap_delta: u32 = 16;
const max_cached_fibers: usize = 256;
const int3_opcode: u8 = 0xCC;

/// Native Linux `x86_64` debugger backend using `ptrace` syscalls, `/proc/<pid>/maps`
/// PIE relocation, and Zig 0.17 `std.debug.ElfFile` + `std.debug.Dwarf`.
///
/// Structurally satisfies `proto.DebuggerBackend`.
pub const LinuxX86PtraceBackend = struct {
    gpa: Allocator,
    io: Io,
    environ_map: ?*const process.Environ.Map,

    pid: ?i32 = null,
    stdout_fd: ?i32 = null,
    stderr_fd: ?i32 = null,
    elf_file: if (is_linux_x86_64) ?ElfFile else void = if (is_linux_x86_64) null else {},
    is_pie: bool = false,
    load_bias: u64 = 0,
    pt_loads: [max_pt_loads]PtLoadSegment = @splat(.{}),
    pt_load_count: usize = 0,

    breakpoints: [max_breakpoints]Breakpoint = @splat(.{}),
    breakpoint_count: usize = 0,
    next_bp_id: u32 = 1,
    pending_rearm_addr: ?u64 = null,
    pending_signal: u32 = 0,

    frames: [proto.max_stack_frames]FrameContext = @splat(.{}),
    frame_count: usize = 0,

    // Native Async Fiber Inspector state (`__zest_debug_fiber_registry` in target memory).
    fiber_registry_addr: ?u64 = null,
    active_fiber_id: u64 = 0,
    fibers: [max_cached_fibers]proto.FiberEntryView = @splat(.{}),
    fiber_count: usize = 0,
    cached_fiber_thread_id: u32 = 0,
    fiber_frames: [proto.max_stack_frames]FrameContext = @splat(.{}),
    fiber_frame_count: usize = 0,

    /// Initializes a backend handle ready for `launch`.
    pub fn init(gpa: Allocator, io: Io, environ_map: ?*const process.Environ.Map) LinuxX86PtraceBackend {
        return .{
            .gpa = gpa,
            .io = io,
            .environ_map = environ_map,
        };
    }

    /// Terminates any running child process and releases mapped ELF/DWARF memory.
    /// Comptime-gated on Linux `x86_64` so cross-platform builds (Windows/macOS) never
    /// reference POSIX `ElfFile.deinit` -> `munmap`.
    pub fn deinit(self: *LinuxX86PtraceBackend) void {
        if (comptime !is_linux_x86_64) return;
        self.terminateLinux();
        if (self.elf_file) |*ef| {
            ef.deinit(self.gpa);
            self.elf_file = null;
        }
    }

    /// Launches `program` under `PTRACE_TRACEME`, waits for initial `execve` `SIGTRAP`,
    /// loads ELF/DWARF metadata, and resolves the runtime PIE load bias.
    pub fn launch(
        self: *LinuxX86PtraceBackend,
        program: []const u8,
        cwd: ?[]const u8,
        args: []const proto.LaunchArg,
    ) proto.BackendError!void {
        if (comptime !is_linux_x86_64) {
            return error.UnsupportedPlatform;
        }
        return self.launchLinux(program, cwd, args);
    }

    /// Replaces user breakpoints for `source_path` with `lines`, resolving each line to
    /// an executable address via DWARF and patching `0xCC` (`INT3`) into target memory.
    pub fn setBreakpoints(
        self: *LinuxX86PtraceBackend,
        source_path: []const u8,
        lines: []const u32,
        out_resolved: []proto.ResolvedBreakpoint,
    ) proto.BackendError!usize {
        if (comptime !is_linux_x86_64) {
            return error.UnsupportedPlatform;
        }
        return self.setBreakpointsLinux(source_path, lines, out_resolved);
    }

    /// Resumes target execution according to `mode` (`run`, `step_over`, `step_in`, `step_out`)
    /// until hitting a breakpoint, completing the source step, receiving a signal, or exiting.
    pub fn resumeTarget(self: *LinuxX86PtraceBackend, mode: proto.StepMode) proto.BackendError!proto.StopEvent {
        if (comptime !is_linux_x86_64) {
            return error.UnsupportedPlatform;
        }
        return self.resumeTargetLinux(mode);
    }

    /// Lists the main OS thread (`id = 1`) plus every active and parked Zest async fiber
    /// discovered via `__zest_debug_fiber_registry` as virtual DAP threads (`id >= 1000`).
    pub fn listThreads(self: *LinuxX86PtraceBackend, out_threads: []proto.ThreadInfo) proto.BackendError!usize {
        if (comptime !is_linux_x86_64) return error.UnsupportedPlatform;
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

    /// Unwinds the current call stack via `rip` + `rbp` frame-pointer traversal and
    /// resolves symbol names and source locations through DWARF/symtab.
    pub fn stackTrace(self: *LinuxX86PtraceBackend, out_frames: []proto.StackFrame) proto.BackendError!usize {
        if (comptime !is_linux_x86_64) {
            return error.UnsupportedPlatform;
        }
        return self.stackTraceForThreadLinux(1, out_frames);
    }

    /// Unwinds either the active OS thread (`thread_id == 1`) or a virtual Zest async fiber
    /// (`thread_id >= 1000`), walking each parked fiber's saved `rbp`/`rip` chain and
    /// appending its resolved DWARF spawn site.
    pub fn stackTraceForThread(
        self: *LinuxX86PtraceBackend,
        thread_id: u32,
        out_frames: []proto.StackFrame,
    ) proto.BackendError!usize {
        if (comptime !is_linux_x86_64) return error.UnsupportedPlatform;
        return self.stackTraceForThreadLinux(thread_id, out_frames);
    }

    /// Returns `true` when Fiber Inspector metadata is available for `frame_id`.
    pub fn hasFiberContext(self: *LinuxX86PtraceBackend, frame_id: u32) bool {
        if (comptime !is_linux_x86_64) return false;
        if (proto.decodeFrameId(frame_id).thread_id >= proto.fiber_thread_id_base) return true;
        self.refreshFibersLinux();
        return self.fiber_count > 0;
    }

    /// Reads either CPU registers (`.registers`) or DWARF local variables/parameters
    /// (`.locals`) for `frame_id`.
    pub fn readVariables(
        self: *LinuxX86PtraceBackend,
        scope: proto.VariableScope,
        frame_id: u32,
        out_vars: []proto.VariableEntry,
    ) proto.BackendError!usize {
        if (comptime !is_linux_x86_64) {
            return error.UnsupportedPlatform;
        }
        return self.readVariablesLinux(scope, frame_id, out_vars);
    }

    /// Drains any pending non-blocking stdout/stderr bytes from the child pipes.
    pub fn drainOutput(self: *LinuxX86PtraceBackend, out_chunks: []proto.OutputChunk) usize {
        if (comptime !is_linux_x86_64) {
            return 0;
        }
        return self.drainOutputLinux(out_chunks);
    }

    /// Idempotently kills and reaps the child tracee and closes pipe descriptors so no
    /// zombie processes or leaked fds remain.
    pub fn terminate(self: *LinuxX86PtraceBackend) void {
        if (comptime !is_linux_x86_64) return;
        self.terminateLinux();
    }

    // ------------------------------------------------------------------------
    // Linux x86_64 Implementation
    // ------------------------------------------------------------------------

    fn launchLinux(
        self: *LinuxX86PtraceBackend,
        program: []const u8,
        cwd: ?[]const u8,
        args: []const proto.LaunchArg,
    ) proto.BackendError!void {
        const linux = std.os.linux;

        // Tear down any previous session cleanly before launching a new binary.
        self.terminateLinux();
        if (self.elf_file) |*ef| {
            ef.deinit(self.gpa);
            self.elf_file = null;
        }
        self.breakpoint_count = 0;
        self.pending_rearm_addr = null;
        self.pending_signal = 0;
        self.frame_count = 0;
        self.load_bias = 0;
        self.is_pie = false;
        self.pt_load_count = 0;
        self.fiber_registry_addr = null;
        self.active_fiber_id = 0;
        self.fiber_count = 0;
        self.cached_fiber_thread_id = 0;
        self.fiber_frame_count = 0;

        // 1. Open and load ELF + DWARF debug info.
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

        // 2. Prepare null-terminated execve arguments and environment BEFORE fork().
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

        // 3. Create stdout/stderr capture pipes with O_CLOEXEC.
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

        // 4. Fork tracee.
        const fork_rc = linux.fork();
        if (linux.errno(fork_rc) != .SUCCESS) {
            _ = linux.close(stdout_pipe[0]);
            _ = linux.close(stdout_pipe[1]);
            _ = linux.close(stderr_pipe[0]);
            _ = linux.close(stderr_pipe[1]);
            return error.LaunchFailed;
        }

        if (fork_rc == 0) {
            // Child process: isolate stdin on /dev/null so the tracee never steals DAP
            // frames from the adapter's stdin, redirect stdout/stderr onto the capture
            // pipes (guarding against old == new), request tracing, and exec target.
            const devnull_rc = linux.open("/dev/null", .{ .ACCMODE = .RDONLY }, 0);
            if (linux.errno(devnull_rc) == .SUCCESS) {
                const null_fd: i32 = @intCast(devnull_rc);
                if (null_fd != 0) {
                    _ = linux.dup2(null_fd, 0);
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
                if (linux.errno(linux.chdir(cz)) != .SUCCESS) {
                    linux.exit_group(126);
                }
            }
            if (linux.errno(linux.ptrace(linux.PTRACE.TRACEME, 0, 0, 0, 0)) != .SUCCESS) {
                linux.exit_group(125);
            }
            _ = linux.execve(prog_z.ptr, argv_ptr, envp_ptr);
            linux.exit_group(127);
        }

        // Parent process: close write ends, make read ends non-blocking, wait for initial SIGTRAP.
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
                // Child is still alive in a stopped state on a non-TRAP signal: kill & reap it.
                self.terminateLinux();
            } else {
                // Child already exited or died by signal during execve.
                self.pid = null;
                self.closePipes();
            }
            return error.LaunchFailed;
        }

        // Ensure kernel kills the tracee if the debugger exits abnormally.
        _ = linux.ptrace(linux.PTRACE.SETOPTIONS, child_pid, 0, linux.PTRACE.O.EXITKILL, 0);

        // 5. Resolve PIE load bias from /proc/<pid>/maps.
        if (self.is_pie) {
            self.load_bias = self.resolvePieLoadBias(child_pid, elf_inode, program) catch 0;
        } else {
            self.load_bias = 0;
        }

        // Transfer ownership of `loaded_elf` only after all fallible launch steps succeed
        // so `errdefer loaded_elf.deinit(self.gpa)` can never double-free `self.elf_file`.
        self.elf_file = loaded_elf;
        self.fiber_registry_addr = self.findElfSymbolAddr("__zest_debug_fiber_registry");
    }

    /// Searches the loaded ELF `.symtab` for `sym_name` and returns its PIE-relocated
    /// runtime virtual address, or `null` if not linked into this binary.
    fn findElfSymbolAddr(self: *const LinuxX86PtraceBackend, sym_name: []const u8) ?u64 {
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

    /// Reads live and parked async fibers from `__zest_debug_fiber_registry` in target memory.
    fn refreshFibersLinux(self: *LinuxX86PtraceBackend) void {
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
                const loc = self.resolveRuntimePc(entry.spawn_pc -| 1);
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

    fn parseElfProgramHeaders(self: *LinuxX86PtraceBackend, mapped: []const u8) void {
        var fr: Io.Reader = .fixed(mapped);
        const hdr = elf.Header.read(&fr) catch return;
        self.is_pie = (hdr.type == .DYN);
        var it = hdr.iterateProgramHeadersBuffer(mapped);
        while (it.next() catch null) |phdr| {
            if (phdr.type != .LOAD) continue;
            if (self.pt_load_count < max_pt_loads) {
                self.pt_loads[self.pt_load_count] = .{
                    .p_offset = phdr.offset,
                    .p_vaddr = phdr.vaddr,
                };
                self.pt_load_count += 1;
            }
        }
    }

    /// Reads `/proc/<pid>/maps` and computes the runtime PIE load bias:
    /// `runtime_mapping_start - (matching_pt_load.p_vaddr & ~0xFFF)`.
    fn resolvePieLoadBias(
        self: *const LinuxX86PtraceBackend,
        pid: i32,
        elf_inode: u64,
        program: []const u8,
    ) !u64 {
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
            // Format: start-end perms offset dev inode [pathname]
            var fields = mem.tokenizeAny(u8, line, " \t");
            const range_str = fields.next() orelse continue;
            _ = fields.next() orelse continue; // perms
            const off_str = fields.next() orelse continue;
            _ = fields.next() orelse continue; // dev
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

    fn computeBiasForMapping(self: *const LinuxX86PtraceBackend, map_start: u64, map_offset: u64) u64 {
        const page_mask: u64 = ~@as(u64, 0xFFF);
        // Prefer the PT_LOAD whose page-aligned file offset matches the mapping offset.
        for (self.pt_loads[0..self.pt_load_count]) |seg| {
            if ((seg.p_offset & page_mask) == (map_offset & page_mask)) {
                return map_start -% (seg.p_vaddr & page_mask);
            }
        }
        // Fallback: lowest PT_LOAD vaddr.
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
        self: *LinuxX86PtraceBackend,
        source_path: []const u8,
        lines: []const u32,
        out_resolved: []proto.ResolvedBreakpoint,
    ) proto.BackendError!usize {
        if (self.pid == null) return error.NotRunning;

        // 1. Disarm and remove all existing user breakpoints for this source file.
        var i: usize = 0;
        while (i < self.breakpoint_count) {
            const bp = &self.breakpoints[i];
            if (bp.kind == .user and pathsMatchFile(bp.source_path.slice(), source_path)) {
                if (bp.armed) {
                    self.disarmBreakpoint(bp) catch {};
                }
                if (self.pending_rearm_addr) |pending| {
                    if (pending == bp.runtime_addr) self.pending_rearm_addr = null;
                }
                self.removeBreakpointAt(i);
            } else {
                i += 1;
            }
        }

        // 2. Resolve and arm each requested breakpoint line.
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

            // Deduplicate: if another active user breakpoint already owns this exact PC,
            // reuse it without double-patching `0xCC` over `0xCC`.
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

            if (self.breakpoint_count >= max_breakpoints) {
                return error.BreakpointLimitReached;
            }

            const bp_id = self.next_bp_id;
            self.next_bp_id +%= 1;

            var bp: Breakpoint = .{
                .id = bp_id,
                .runtime_addr = runtime_addr,
                .orig_byte = 0,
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
                    .message = proto.TextBuf(proto.max_name_bytes).fromSliceTrunc("failed to patch INT3 at target address"),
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

    const ResolvedLinePc = struct {
        elf_pc: u64,
        line: u32,
    };

    /// Maps `(source_path, requested_line)` to the best matching ELF virtual PC using
    /// DWARF `.debug_line` tables across all compile units.
    fn resolveLineToElfPc(
        self: *LinuxX86PtraceBackend,
        source_path: []const u8,
        requested_line: u32,
    ) ?ResolvedLinePc {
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

            // Dynamically allocate file scores for the entire DWARF file table (std-importing
            // binaries routinely contain 300-1000+ file entries in a single compile unit).
            const file_scores = self.gpa.alloc(u8, slc.files.len) catch continue;
            defer self.gpa.free(file_scores);
            var cu_max_score: u8 = 0;
            for (slc.files, 0..) |*fentry, fidx| {
                const dir_name = if (fentry.dir_index < slc.directories.len)
                    slc.directories[fentry.dir_index].path
                else
                    "";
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
                if (entry.isInvalid() or entry.line == 0) continue;
                if (entry.file < file_offset) continue;
                const fidx = entry.file - file_offset;
                if (fidx >= file_scores.len) continue;
                const score = file_scores[fidx];
                if (score == 0 or score < best_score) continue;
                if (entry.line < requested_line) continue;
                if (entry.line - requested_line > max_line_snap_delta) continue;

                if (score > best_score or
                    entry.line < best_line or
                    (entry.line == best_line and pc < best_pc))
                {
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

    /// Resolves a runtime instruction pointer to `(func_name, source_path, line, col)`.
    fn resolveRuntimePc(self: *LinuxX86PtraceBackend, runtime_pc: u64) SourceLocationInfo {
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
                                const dir_name = if (fentry.dir_index < slc.directories.len)
                                    slc.directories[fentry.dir_index].path
                                else
                                    "";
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
                if (sym.name) |n| {
                    info.func_name = proto.TextBuf(proto.max_name_bytes).fromSliceTrunc(n);
                }
            } else |_| {}
        }

        return info;
    }

    fn resumeTargetLinux(self: *LinuxX86PtraceBackend, mode: proto.StepMode) proto.BackendError!proto.StopEvent {
        if (self.pid == null) return error.NotRunning;
        // Invalidate cached stack frames from the previous stop so conditional breakpoints
        // and logpoints at the next stop always read live frame-0 registers/locals.
        self.frame_count = 0;
        self.fiber_frame_count = 0;
        self.cached_fiber_thread_id = 0;
        return switch (mode) {
            .run => self.continueUntilStop(),
            .step_in => self.stepSource(.step_in),
            .step_over => self.stepSource(.step_over),
            .step_out => self.stepOut(),
        };
    }

    const SingleStepOutcome = union(enum) {
        stepped: UserRegs,
        stop_event: proto.StopEvent,
    };

    /// Executes exactly one hardware single-step instruction, safely stepping over any
    /// armed or pending-rearm software breakpoint at the current `rip`.
    fn stepOneInstruction(self: *LinuxX86PtraceBackend) proto.BackendError!SingleStepOutcome {
        const linux = std.os.linux;
        const pid = self.pid orelse return error.NotRunning;
        const regs_before = try self.getRegs();

        // Determine if a breakpoint at `regs_before.rip` needs disarming before stepping
        // and re-arming afterwards.
        var rearm_addr: ?u64 = null;
        if (self.pending_rearm_addr) |pending| {
            self.pending_rearm_addr = null;
            if (pending == regs_before.rip) {
                rearm_addr = pending;
            } else if (self.findBreakpointByAddr(pending, .user)) |bp| {
                self.armBreakpoint(bp) catch {};
            }
        }
        if (self.findArmedBreakpointByAddr(regs_before.rip)) |bp| {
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

        // Re-arm the breakpoint we just stepped over (if the process is still alive).
        if (linux.W.IFSTOPPED(status)) {
            if (rearm_addr) |addr| {
                if (self.findAnyBreakpointByAddr(addr)) |bp| {
                    self.armBreakpoint(bp) catch {};
                }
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
                return .{ .stop_event = self.makeSignalStopEvent(sig, regs_after) };
            }
            return .{ .stepped = regs_after };
        }
        return error.PtraceFailed;
    }

    /// Runs the target with `PTRACE_CONT` until a breakpoint, signal, or exit occurs.
    fn continueUntilStop(self: *LinuxX86PtraceBackend) proto.BackendError!proto.StopEvent {
        const linux = std.os.linux;
        const pid = self.pid orelse return error.NotRunning;

        // If we are sitting on a breakpoint (either disarmed pending re-arm or armed right
        // at `rip`), step past it by 1 instruction first so we don't immediately re-hit it.
        const regs_start = try self.getRegs();
        if (self.pending_rearm_addr != null or self.findArmedBreakpointByAddr(regs_start.rip) != null) {
            switch (try self.stepOneInstruction()) {
                .stop_event => |ev| return ev,
                .stepped => |regs_after| {
                    // If the very next instruction already holds a user breakpoint, stop on it.
                    if (self.findBreakpointByAddr(regs_after.rip, .user)) |bp| {
                        return .{
                            .stopped = .{
                                .reason = .breakpoint,
                                .thread_id = 1,
                                .pc = regs_after.rip,
                                .breakpoint_id = bp.id,
                            },
                        };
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
            var regs = try self.getRegs();
            if (sig == .TRAP) {
                if (regs.rip > 0) {
                    const trap_pc = regs.rip - 1;
                    if (self.findArmedBreakpointByAddr(trap_pc)) |bp| {
                        // Rewind RIP over the 1-byte `0xCC` instruction and restore original opcode.
                        regs.rip = trap_pc;
                        try self.setRegs(&regs);
                        try self.disarmBreakpoint(bp);

                        if (bp.kind == .temp) {
                            self.removeTempBreakpoints();
                            return .{
                                .stopped = .{
                                    .reason = .step,
                                    .thread_id = 1,
                                    .pc = trap_pc,
                                },
                            };
                        }

                        self.pending_rearm_addr = trap_pc;
                        return .{
                            .stopped = .{
                                .reason = .breakpoint,
                                .thread_id = 1,
                                .pc = trap_pc,
                                .breakpoint_id = bp.id,
                            },
                        };
                    }
                }
                return .{
                    .stopped = .{
                        .reason = .step,
                        .thread_id = 1,
                        .pc = regs.rip,
                    },
                };
            }

            self.pending_signal = @backingInt(sig);
            return self.makeSignalStopEvent(sig, regs);
        }
        return error.PtraceFailed;
    }

    /// Maps fatal Linux signals (`SIGABRT`, `SIGSEGV`, `SIGBUS`, `SIGILL`, `SIGFPE`) to
    /// DAP `StopReason.exception` with a human-readable description (detecting Zest/Zig
    /// `@panic` frames on the stack so crashes stop cleanly instead of silently dying).
    fn makeSignalStopEvent(self: *LinuxX86PtraceBackend, sig: std.os.linux.SIG, regs: UserRegs) proto.StopEvent {
        const is_exception = switch (sig) {
            .ABRT, .SEGV, .BUS, .ILL, .FPE => true,
            else => false,
        };
        const reason: proto.StopReason = if (is_exception) .exception else .signal;
        var is_panic = (sig == .ABRT);
        if (!is_panic and is_exception) {
            const top = self.resolveRuntimePc(regs.rip);
            if (mem.indexOf(u8, top.func_name.slice(), "panic") != null or
                mem.indexOf(u8, top.func_name.slice(), "abort") != null)
            {
                is_panic = true;
            }
        }
        // Walk up to 6 caller frames to recognize `@panic` when stopped inside libc/syscall `tgkill`.
        if (!is_panic and is_exception) {
            var cur_rbp = regs.rbp;
            var prev_sp = regs.rsp;
            var depth: usize = 0;
            while (depth < 6) : (depth += 1) {
                if (cur_rbp == 0 or cur_rbp < prev_sp or (cur_rbp & 7) != 0) break;
                const saved_rbp = self.peekWord(cur_rbp) catch break;
                const ret_addr = self.peekWord(cur_rbp +% 8) catch break;
                if (ret_addr == 0) break;
                const loc = self.resolveRuntimePc(ret_addr -| 1);
                if (mem.indexOf(u8, loc.func_name.slice(), "panic") != null) {
                    is_panic = true;
                    break;
                }
                if (saved_rbp <= cur_rbp or (saved_rbp - cur_rbp) > 16 * 1024 * 1024) break;
                prev_sp = cur_rbp;
                cur_rbp = saved_rbp;
            }
        }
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
                .pc = regs.rip,
                .signal = @backingInt(sig),
                .description = desc,
            },
        };
    }

    /// Continues until a temporary return breakpoint at `ret_addr` fires at or above
    /// `expected_caller_rsp` (handling recursive calls cleanly without stopping prematurely
    /// in an inner invocation), or until a user breakpoint / signal / exit occurs.
    fn continueToReturnFrame(
        self: *LinuxX86PtraceBackend,
        ret_addr: u64,
        expected_caller_rsp: u64,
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
                    if (cur_regs.rip == ret_addr and cur_regs.rsp < expected_caller_rsp) {
                        // Recursive inner frame returned to the same call site; step past
                        // and keep running until the stack unwinds to `expected_caller_rsp`.
                        continue;
                    }
                    return ev;
                },
                .exited, .terminated => return ev,
            }
        }
        const regs = try self.getRegs();
        return .{
            .stopped = .{
                .reason = .step,
                .thread_id = 1,
                .pc = regs.rip,
            },
        };
    }

    /// Source-level `step_in` and `step_over` (`next`) loop with bounded instruction cap.
    ///
    /// How `step_over` detects calls without an x86 disassembler:
    /// After single-stepping from `prev_rip` to `cur_rip`, any `call` instruction (direct
    /// `E8`, indirect `FF /2`, REX-prefixed, PLT, or interface vtable call) decrements `rsp`
    /// by 8, pushes a return address in `(prev_rip, prev_rip + 15]`, and transfers control
    /// outside `[prev_rip, prev_rip + 15]`. When detected, we plant a one-shot `.temp`
    /// breakpoint at the return address and continue back to the caller frame (`rsp >= prev_rsp`).
    fn stepSource(self: *LinuxX86PtraceBackend, mode: proto.StepMode) proto.BackendError!proto.StopEvent {
        defer self.removeTempBreakpoints();
        const start_regs = try self.getRegs();
        const start_loc = self.resolveRuntimePc(start_regs.rip);

        var prev_regs = start_regs;
        var steps: usize = 0;
        while (steps < max_step_instructions) : (steps += 1) {
            var cur_regs: UserRegs = undefined;
            switch (try self.stepOneInstruction()) {
                .stop_event => |ev| return ev,
                .stepped => |r| cur_regs = r,
            }

            // On `step_over`, jump back over any callee entered via a `call` instruction.
            if (mode == .step_over and cur_regs.rsp == prev_regs.rsp -% 8) {
                const maybe_ret = self.peekWord(cur_regs.rsp) catch 0;
                const is_call_return = maybe_ret > prev_regs.rip and
                    maybe_ret <= prev_regs.rip +% 15 and
                    (cur_regs.rip < prev_regs.rip or cur_regs.rip > prev_regs.rip +% 15);
                if (is_call_return) {
                    // Only continue if we successfully armed the return breakpoint (or a user
                    // breakpoint already exists there); otherwise fall back to single-stepping
                    // instead of letting `PTRACE_CONT` run the program to exit!
                    const can_skip = if (self.findBreakpointByAddr(maybe_ret, .user) != null)
                        true
                    else blk: {
                        self.plantTempBreakpoint(maybe_ret) catch break :blk false;
                        break :blk true;
                    };
                    if (can_skip) {
                        const cont_ev = try self.continueToReturnFrame(maybe_ret, prev_regs.rsp);
                        switch (cont_ev) {
                            .stopped => |s| {
                                if (s.reason == .breakpoint or s.reason == .signal or s.reason == .exception) {
                                    return cont_ev;
                                }
                                cur_regs = try self.getRegs();
                            },
                            .exited, .terminated => return cont_ev,
                        }
                    }
                }
            }

            // Stop if we landed directly on a user breakpoint.
            if (self.findBreakpointByAddr(cur_regs.rip, .user)) |bp| {
                return .{
                    .stopped = .{
                        .reason = .breakpoint,
                        .thread_id = 1,
                        .pc = cur_regs.rip,
                        .breakpoint_id = bp.id,
                    },
                };
            }

            const cur_loc = self.resolveRuntimePc(cur_regs.rip);
            if (cur_loc.line != 0) {
                const same_line = cur_loc.line == start_loc.line and
                    mem.eql(u8, cur_loc.source_path.slice(), start_loc.source_path.slice());
                if (!same_line) {
                    // When `stepIn` lands on a callee's frame-pointer prologue (`push rbp; mov rbp, rsp`),
                    // advance past the prologue so `rbp`, stack unwinding, locals, and `stepOut` all see
                    // the established callee frame — while stopping before any epilogue/ret so 1-line
                    // functions never step back out into the caller!
                    if (mode == .step_in and self.isAtFunctionPrologue(cur_regs.rip)) {
                        var prologue_steps: usize = 0;
                        const prologue_line = cur_loc.line;
                        const entry_rsp = cur_regs.rsp;
                        var frame_established = false;
                        while (prologue_steps < 16) : (prologue_steps += 1) {
                            // Never execute a `leave`/`pop rbp`/`ret` during prologue skipping.
                            if (frame_established and self.isAtEpilogueOrRet(cur_regs.rip)) break;
                            switch (try self.stepOneInstruction()) {
                                .stop_event => |ev| return ev,
                                .stepped => |r| cur_regs = r,
                            }
                            if (cur_regs.rsp > entry_rsp) break; // Guard: never cross a `ret`.
                            if (cur_regs.rbp == cur_regs.rsp) frame_established = true;
                            if (self.findBreakpointByAddr(cur_regs.rip, .user)) |bp| {
                                return .{
                                    .stopped = .{
                                        .reason = .breakpoint,
                                        .thread_id = 1,
                                        .pc = cur_regs.rip,
                                        .breakpoint_id = bp.id,
                                    },
                                };
                            }
                            const post_loc = self.resolveRuntimePc(cur_regs.rip);
                            if (frame_established and post_loc.line != 0 and post_loc.line != prologue_line) break;
                            if (frame_established and self.isAtEpilogueOrRet(cur_regs.rip)) break;
                        }
                    }
                    return .{
                        .stopped = .{
                            .reason = .step,
                            .thread_id = 1,
                            .pc = cur_regs.rip,
                        },
                    };
                }
            }

            prev_regs = cur_regs;
        }

        const final_regs = try self.getRegs();
        return .{
            .stopped = .{
                .reason = .step,
                .thread_id = 1,
                .pc = final_regs.rip,
            },
        };
    }

    /// Steps out of the current frame by planting a temporary `0xCC` breakpoint at the
    /// caller return address stored at `[rbp + 8]` and continuing until `rsp >= rbp + 16`.
    fn stepOut(self: *LinuxX86PtraceBackend) proto.BackendError!proto.StopEvent {
        defer self.removeTempBreakpoints();
        const regs = try self.getRegs();
        if (regs.rbp == 0 or regs.rbp < regs.rsp or (regs.rbp & 7) != 0) {
            return self.stepSource(.step_over);
        }
        const ret_addr = self.peekWord(regs.rbp +% 8) catch return self.stepSource(.step_over);
        if (ret_addr == 0) {
            return self.stepSource(.step_over);
        }

        if (self.findBreakpointByAddr(ret_addr, .user) == null) {
            self.plantTempBreakpoint(ret_addr) catch return self.stepSource(.step_over);
        }
        const expected_caller_rsp = regs.rbp +% 16;
        return self.continueToReturnFrame(ret_addr, expected_caller_rsp);
    }

    /// Returns `true` when the bytes at `pc` start a standard x86_64 frame-pointer
    /// prologue (`push rbp; mov rbp, rsp`, optionally preceded by `endbr64`).
    fn isAtFunctionPrologue(self: *const LinuxX86PtraceBackend, pc: u64) bool {
        var bytes: [8]u8 = @splat(0);
        self.peekBytes(pc, &bytes) catch return false;
        // Direct `push rbp (55); mov rbp, rsp (48 89 e5)`
        if (bytes[0] == 0x55 and bytes[1] == 0x48 and bytes[2] == 0x89 and bytes[3] == 0xe5) {
            return true;
        }
        // `endbr64 (f3 0f 1e fa); push rbp (55); mov rbp, rsp (48 89 e5)`
        if (bytes[0] == 0xf3 and bytes[1] == 0x0f and bytes[2] == 0x1e and bytes[3] == 0xfa and
            bytes[4] == 0x55 and bytes[5] == 0x48 and bytes[6] == 0x89 and bytes[7] == 0xe5)
        {
            return true;
        }
        return false;
    }

    /// Returns `true` when the instruction at `pc` begins a function epilogue or return
    /// (`pop rbp` = `0x5D`, `leave` = `0xC9`, `ret` = `0xC3`, `ret imm16` = `0xC2`).
    fn isAtEpilogueOrRet(self: *const LinuxX86PtraceBackend, pc: u64) bool {
        var byte: [1]u8 = .{0};
        self.peekBytes(pc, &byte) catch return false;
        return byte[0] == 0x5d or byte[0] == 0xc9 or byte[0] == 0xc3 or byte[0] == 0xc2;
    }

    /// Unwinds an x86_64 `(rip, rbp, rsp)` chain for either OS thread `1` or a virtual
    /// async fiber (`thread_id >= 1000`), populating `out_frames` and `out_ctx`.
    fn unwindX86Chain(
        self: *LinuxX86PtraceBackend,
        thread_id: u32,
        start_rip: u64,
        start_rbp: u64,
        start_rsp: u64,
        is_live_top: bool,
        out_frames: []proto.StackFrame,
        out_ctx: []FrameContext,
    ) usize {
        const max_out = @min(@min(out_frames.len, out_ctx.len), proto.max_stack_frames);
        if (max_out == 0 or start_rip == 0) return 0;

        const top_loc = self.resolveRuntimePc(start_rip);
        out_frames[0] = .{
            .id = proto.encodeFrameId(thread_id, 0),
            .name = top_loc.func_name,
            .source_path = top_loc.source_path,
            .line = top_loc.line,
            .column = top_loc.column,
            .pc = start_rip,
        };
        out_ctx[0] = .{
            .pc = start_rip,
            .rbp = start_rbp,
            .rsp = start_rsp,
            .is_top_frame = is_live_top,
        };
        var count: usize = 1;

        // Walk the `rbp` frame-pointer chain with alignment, monotonicity, and span guards.
        var cur_rbp = start_rbp;
        var prev_sp = start_rsp;
        while (count < max_out) {
            if (cur_rbp == 0 or cur_rbp < prev_sp or (cur_rbp & 7) != 0) break;
            const saved_rbp = self.peekWord(cur_rbp) catch break;
            const ret_addr = self.peekWord(cur_rbp +% 8) catch break;
            if (ret_addr == 0) break;

            const lookup_pc = if (ret_addr > 0) ret_addr - 1 else ret_addr;
            const loc = self.resolveRuntimePc(lookup_pc);
            out_frames[count] = .{
                .id = proto.encodeFrameId(thread_id, @intCast(count)),
                .name = loc.func_name,
                .source_path = loc.source_path,
                .line = loc.line,
                .column = loc.column,
                .pc = ret_addr,
            };
            out_ctx[count] = .{
                .pc = lookup_pc,
                .rbp = saved_rbp,
                .rsp = cur_rbp +% 16,
                .is_top_frame = false,
            };
            count += 1;

            // Enforce strictly ascending stack frames within a 16 MiB step.
            if (saved_rbp <= cur_rbp or (saved_rbp - cur_rbp) > 16 * 1024 * 1024) break;
            prev_sp = cur_rbp;
            cur_rbp = saved_rbp;
        }
        return count;
    }

    fn stackTraceForThreadLinux(
        self: *LinuxX86PtraceBackend,
        thread_id: u32,
        out_frames: []proto.StackFrame,
    ) proto.BackendError!usize {
        if (self.pid == null) return error.NotRunning;
        const regs = try self.getRegs();

        if (thread_id < proto.fiber_thread_id_base) {
            self.frame_count = self.unwindX86Chain(1, regs.rip, regs.rbp, regs.rsp, true, out_frames, &self.frames);
            return self.frame_count;
        }

        self.refreshFibersLinux();
        const target_slot: u32 = thread_id - proto.fiber_thread_id_base;
        for (self.fibers[0..self.fiber_count]) |*fib| {
            if (fib.slot_idx != target_slot) continue;
            const is_active = (fib.state == .running or fib.id == self.active_fiber_id);
            var count = if (is_active)
                self.unwindX86Chain(thread_id, regs.rip, regs.rbp, regs.rsp, true, out_frames, &self.fiber_frames)
            else
                self.unwindX86Chain(thread_id, fib.saved_ip, fib.saved_fp, fib.saved_sp, false, out_frames, &self.fiber_frames);

            if (count < out_frames.len and count < self.fiber_frames.len and count < proto.max_stack_frames and (!fib.spawn_file.isEmpty() or fib.spawn_pc != 0)) {
                out_frames[count] = .{
                    .id = proto.encodeFrameId(thread_id, @intCast(count)),
                    .name = proto.TextBuf(proto.max_name_bytes).fromSliceTrunc("<fiber spawn site>"),
                    .source_path = fib.spawn_file,
                    .line = fib.spawn_line,
                    .pc = fib.spawn_pc,
                };
                self.fiber_frames[count] = .{
                    .pc = fib.spawn_pc,
                    .rbp = 0,
                    .rsp = 0,
                    .is_top_frame = false,
                };
                count += 1;
            }
            self.cached_fiber_thread_id = thread_id;
            self.fiber_frame_count = count;
            return count;
        }
        return 0;
    }

    fn readVariablesLinux(
        self: *LinuxX86PtraceBackend,
        scope: proto.VariableScope,
        frame_id: u32,
        out_vars: []proto.VariableEntry,
    ) proto.BackendError!usize {
        if (self.pid == null) return error.NotRunning;
        const regs = try self.getRegs();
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
                if (decoded.thread_id >= proto.fiber_thread_id_base) {
                    self.refreshFibersLinux();
                    const target_slot: u32 = decoded.thread_id - proto.fiber_thread_id_base;
                    for (self.fibers[0..self.fiber_count]) |*fib| {
                        if (fib.slot_idx != target_slot) continue;
                        if (fib.state != .running and fib.id != self.active_fiber_id) {
                            const saved_list = [_]struct { name: []const u8, val: u64 }{
                                .{ .name = "rip", .val = fib.saved_ip },
                                .{ .name = "rsp", .val = fib.saved_sp },
                                .{ .name = "rbp", .val = fib.saved_fp },
                            };
                            const n = @min(saved_list.len, out_vars.len);
                            for (0..n) |i| {
                                out_vars[i] = .{
                                    .name = proto.TextBuf(proto.max_name_bytes).fromSliceTrunc(saved_list[i].name),
                                    .value = proto.TextBuf(proto.max_value_bytes).fromFmt("0x{x:0>16}", .{saved_list[i].val}),
                                    .type_name = proto.TextBuf(proto.max_type_bytes).fromSliceTrunc("u64"),
                                };
                            }
                            return n;
                        }
                    }
                }
                const reg_list = [_]struct { name: []const u8, val: u64 }{
                    .{ .name = "rip", .val = regs.rip },
                    .{ .name = "rsp", .val = regs.rsp },
                    .{ .name = "rbp", .val = regs.rbp },
                    .{ .name = "rax", .val = regs.rax },
                    .{ .name = "rbx", .val = regs.rbx },
                    .{ .name = "rcx", .val = regs.rcx },
                    .{ .name = "rdx", .val = regs.rdx },
                    .{ .name = "rsi", .val = regs.rsi },
                    .{ .name = "rdi", .val = regs.rdi },
                    .{ .name = "r8", .val = regs.r8 },
                    .{ .name = "r9", .val = regs.r9 },
                    .{ .name = "r10", .val = regs.r10 },
                    .{ .name = "r11", .val = regs.r11 },
                    .{ .name = "r12", .val = regs.r12 },
                    .{ .name = "r13", .val = regs.r13 },
                    .{ .name = "r14", .val = regs.r14 },
                    .{ .name = "r15", .val = regs.r15 },
                    .{ .name = "eflags", .val = regs.eflags },
                };
                const n = @min(reg_list.len, out_vars.len);
                for (0..n) |i| {
                    out_vars[i] = .{
                        .name = proto.TextBuf(proto.max_name_bytes).fromSliceTrunc(reg_list[i].name),
                        .value = proto.TextBuf(proto.max_value_bytes).fromFmt("0x{x:0>16}", .{reg_list[i].val}),
                        .type_name = proto.TextBuf(proto.max_type_bytes).fromSliceTrunc("u64"),
                        .variables_reference = 0,
                    };
                }
                return n;
            },
            .locals => {
                if (decoded.thread_id >= proto.fiber_thread_id_base) {
                    if (decoded.thread_id != self.cached_fiber_thread_id) {
                        var tmp_frames: [proto.max_stack_frames]proto.StackFrame = @splat(.{});
                        _ = self.stackTraceForThreadLinux(decoded.thread_id, &tmp_frames) catch return 0;
                    }
                    if (decoded.depth < self.fiber_frame_count) {
                        return self.readDwarfLocals(self.fiber_frames[decoded.depth], &regs, out_vars);
                    }
                    return 0;
                }
                const frame_ctx: FrameContext = if (decoded.depth < self.frame_count)
                    self.frames[decoded.depth]
                else if (decoded.depth == 0)
                    .{ .pc = regs.rip, .rbp = regs.rbp, .rsp = regs.rsp, .is_top_frame = true }
                else
                    return error.InvalidFrame;
                return self.readDwarfLocals(frame_ctx, &regs, out_vars);
            },
        }
    }

    fn drainOutputLinux(self: *LinuxX86PtraceBackend, out_chunks: []proto.OutputChunk) usize {
        var count: usize = 0;
        if (count < out_chunks.len) {
            if (self.stdout_fd) |fd| {
                if (readNonBlockingChunk(fd)) |chunk_text| {
                    if (chunk_text.eof) {
                        _ = std.os.linux.close(fd);
                        self.stdout_fd = null;
                    } else if (!chunk_text.text.isEmpty()) {
                        out_chunks[count] = .{
                            .category = .stdout,
                            .text = chunk_text.text,
                        };
                        count += 1;
                    }
                }
            }
        }
        if (count < out_chunks.len) {
            if (self.stderr_fd) |fd| {
                if (readNonBlockingChunk(fd)) |chunk_text| {
                    if (chunk_text.eof) {
                        _ = std.os.linux.close(fd);
                        self.stderr_fd = null;
                    } else if (!chunk_text.text.isEmpty()) {
                        out_chunks[count] = .{
                            .category = .stderr,
                            .text = chunk_text.text,
                        };
                        count += 1;
                    }
                }
            }
        }
        return count;
    }

    fn terminateLinux(self: *LinuxX86PtraceBackend) void {
        const linux = std.os.linux;
        if (self.pid) |pid| {
            _ = linux.kill(pid, .KILL);
            // Loop `waitpid` until the tracee actually exits or dies by signal so a queued
            // `WIFSTOPPED` ptrace status never leaves an unreaped zombie behind.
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
        self.frame_count = 0;
        self.fiber_frame_count = 0;
        self.cached_fiber_thread_id = 0;
        self.fiber_count = 0;
    }

    fn closePipes(self: *LinuxX86PtraceBackend) void {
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
    // Low-Level ptrace Memory & Register Helpers
    // ------------------------------------------------------------------------

    fn getRegs(self: *const LinuxX86PtraceBackend) proto.BackendError!UserRegs {
        const linux = std.os.linux;
        const pid = self.pid orelse return error.NotRunning;
        var regs: UserRegs = .{};
        if (linux.errno(linux.ptrace(linux.PTRACE.GETREGS, pid, 0, @intFromPtr(&regs), 0)) != .SUCCESS) {
            return error.PtraceFailed;
        }
        return regs;
    }

    fn setRegs(self: *const LinuxX86PtraceBackend, regs: *const UserRegs) proto.BackendError!void {
        const linux = std.os.linux;
        const pid = self.pid orelse return error.NotRunning;
        if (linux.errno(linux.ptrace(linux.PTRACE.SETREGS, pid, 0, @intFromPtr(regs), 0)) != .SUCCESS) {
            return error.PtraceFailed;
        }
    }

    /// Reads an 8-byte word from tracee address `addr` via raw Linux `PTRACE_PEEKDATA`.
    fn peekWord(self: *const LinuxX86PtraceBackend, addr: u64) proto.BackendError!u64 {
        const linux = std.os.linux;
        const pid = self.pid orelse return error.NotRunning;
        var word: u64 = 0;
        if (linux.errno(linux.ptrace(linux.PTRACE.PEEKDATA, pid, @intCast(addr), @intFromPtr(&word), 0)) != .SUCCESS) {
            return error.MemoryReadFailed;
        }
        return word;
    }

    /// Writes an 8-byte word to tracee address `addr` via raw Linux `PTRACE_POKEDATA`.
    fn pokeWord(self: *const LinuxX86PtraceBackend, addr: u64, word: u64) proto.BackendError!void {
        const linux = std.os.linux;
        const pid = self.pid orelse return error.NotRunning;
        if (linux.errno(linux.ptrace(linux.PTRACE.POKEDATA, pid, @intCast(addr), @intCast(word), 0)) != .SUCCESS) {
            return error.MemoryWriteFailed;
        }
    }

    /// Reads `out.len` bytes from tracee virtual address `addr` across arbitrary alignments.
    fn peekBytes(self: *const LinuxX86PtraceBackend, addr: u64, out: []u8) proto.BackendError!void {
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

    fn armBreakpoint(self: *LinuxX86PtraceBackend, bp: *Breakpoint) proto.BackendError!void {
        if (bp.armed) return;
        const aligned = bp.runtime_addr & ~@as(u64, 7);
        const shift: u6 = @intCast((bp.runtime_addr & 7) * 8);
        const word = try self.peekWord(aligned);
        bp.orig_byte = @truncate(word >> shift);
        const patched = (word & ~(@as(u64, 0xFF) << shift)) | (@as(u64, int3_opcode) << shift);
        try self.pokeWord(aligned, patched);
        bp.armed = true;
    }

    fn disarmBreakpoint(self: *LinuxX86PtraceBackend, bp: *Breakpoint) proto.BackendError!void {
        if (!bp.armed) return;
        const aligned = bp.runtime_addr & ~@as(u64, 7);
        const shift: u6 = @intCast((bp.runtime_addr & 7) * 8);
        const word = try self.peekWord(aligned);
        const restored = (word & ~(@as(u64, 0xFF) << shift)) | (@as(u64, bp.orig_byte) << shift);
        try self.pokeWord(aligned, restored);
        bp.armed = false;
    }

    fn plantTempBreakpoint(self: *LinuxX86PtraceBackend, runtime_addr: u64) proto.BackendError!void {
        if (self.findAnyBreakpointByAddr(runtime_addr) != null) return;
        if (self.breakpoint_count >= max_breakpoints) return error.BreakpointLimitReached;
        var bp: Breakpoint = .{
            .id = 0,
            .runtime_addr = runtime_addr,
            .kind = .temp,
            .armed = false,
        };
        try self.armBreakpoint(&bp);
        self.breakpoints[self.breakpoint_count] = bp;
        self.breakpoint_count += 1;
    }

    fn removeTempBreakpoints(self: *LinuxX86PtraceBackend) void {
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

    fn removeBreakpointAt(self: *LinuxX86PtraceBackend, idx: usize) void {
        if (idx >= self.breakpoint_count) return;
        self.breakpoints[idx] = self.breakpoints[self.breakpoint_count - 1];
        self.breakpoint_count -= 1;
    }

    fn findBreakpointByAddr(self: *LinuxX86PtraceBackend, addr: u64, kind: BreakpointKind) ?*Breakpoint {
        for (self.breakpoints[0..self.breakpoint_count]) |*bp| {
            if (bp.runtime_addr == addr and bp.kind == kind) return bp;
        }
        return null;
    }

    fn findAnyBreakpointByAddr(self: *LinuxX86PtraceBackend, addr: u64) ?*Breakpoint {
        for (self.breakpoints[0..self.breakpoint_count]) |*bp| {
            if (bp.runtime_addr == addr) return bp;
        }
        return null;
    }

    fn findArmedBreakpointByAddr(self: *LinuxX86PtraceBackend, addr: u64) ?*Breakpoint {
        for (self.breakpoints[0..self.breakpoint_count]) |*bp| {
            if (bp.runtime_addr == addr and bp.armed) return bp;
        }
        return null;
    }

    // ------------------------------------------------------------------------
    // DWARF .debug_info Local Variable & Parameter Reader
    // ------------------------------------------------------------------------

    fn readDwarfLocals(
        self: *LinuxX86PtraceBackend,
        frame: FrameContext,
        top_regs: *const UserRegs,
        out_vars: []proto.VariableEntry,
    ) usize {
        const ef = if (self.elf_file) |*e| e else return 0;
        const dwarf = if (ef.dwarf) |*d| d else return 0;
        const debug_info = dwarf.section(.debug_info) orelse return 0;
        const debug_abbrev = dwarf.section(.debug_abbrev) orelse return 0;
        const elf_vaddr = frame.pc -% self.load_bias;

        const cu = dwarf.findCompileUnit(ef.endian, elf_vaddr) catch return 0;
        var abbrev_table = parseAbbrevTableLocal(self.gpa, debug_abbrev, cu.abbrev_offset) catch return 0;
        defer abbrev_table.deinit(self.gpa);

        var fr: Io.Reader = .fixed(debug_info);
        if (cu.offset >= debug_info.len) return 0;
        fr.seek = @intCast(cu.offset);

        const unit_hdr = Dwarf.readUnitHeader(&fr, ef.endian) catch return 0;
        const unit_span = std.math.add(u64, unit_hdr.header_length, unit_hdr.unit_length) catch return 0;
        const unit_end_u64 = std.math.add(u64, cu.offset, unit_span) catch return 0;
        const unit_end: usize = @min(debug_info.len, std.math.cast(usize, unit_end_u64) orelse debug_info.len);
        const version = fr.takeInt(u16, ef.endian) catch return 0;
        if (version == 5) {
            _ = fr.takeByte() catch return 0; // unit_type
            _ = fr.takeByte() catch return 0; // addr_size
            _ = readFormatSizedIntLocal(&fr, unit_hdr.format, ef.endian) catch return 0; // abbrev_off
        } else if (version >= 2 and version < 5) {
            _ = readFormatSizedIntLocal(&fr, unit_hdr.format, ef.endian) catch return 0;
            _ = fr.takeByte() catch return 0;
        } else {
            return 0;
        }

        // Walk DIE tree in this compile unit to locate the matching subprogram and its locals.
        var depth: i32 = 0;
        var in_target_subprogram = false;
        var subprogram_depth: i32 = 0;
        var subprogram_frame_base: ?u64 = null;
        var skipped_block_depth: ?i32 = null;
        var out_count: usize = 0;

        while (fr.seek < unit_end and out_count < out_vars.len) {
            const abbrev_code = fr.takeLeb128(u64) catch break;
            if (abbrev_code == 0) {
                if (depth > 0) depth -= 1;
                if (skipped_block_depth) |sbd| {
                    if (depth < sbd) skipped_block_depth = null;
                }
                if (in_target_subprogram and depth < subprogram_depth) {
                    // Finished walking the active subprogram.
                    break;
                }
                continue;
            }
            const abbrev = abbrev_table.get(abbrev_code) orelse break;

            var die_attrs: [32]LocalDieAttr = undefined;
            var attr_count: usize = 0;
            for (abbrev.attrs) |a| {
                const val = parseFormValueLocal(
                    &fr,
                    a.form_id,
                    unit_hdr.format,
                    ef.endian,
                    cu.addr_size_bytes,
                    a.payload,
                    version,
                    0,
                ) catch return out_count;
                if (attr_count < die_attrs.len) {
                    die_attrs[attr_count] = .{ .id = a.id, .val = val };
                    attr_count += 1;
                }
            }
            const attrs = die_attrs[0..attr_count];

            const this_depth = depth;
            if (abbrev.has_children) depth += 1;

            if (abbrev.tag_id == DW.TAG.subprogram) {
                if (abbrev.has_children and dieContainsPc(attrs, dwarf, ef.endian, cu, elf_vaddr)) {
                    in_target_subprogram = true;
                    subprogram_depth = this_depth + 1;
                    skipped_block_depth = null;
                    subprogram_frame_base = evalFrameBase(attrs, frame, top_regs);
                }
            } else if (in_target_subprogram and skipped_block_depth == null) {
                if (abbrev.tag_id == DW.TAG.lexical_block) {
                    if (dieHasPcRange(attrs) and !dieContainsPc(attrs, dwarf, ef.endian, cu, elf_vaddr)) {
                        if (abbrev.has_children) skipped_block_depth = this_depth + 1;
                    }
                } else if (abbrev.tag_id == DW.TAG.formal_parameter or abbrev.tag_id == DW.TAG.variable) {
                    if (self.decodeLocalVariable(
                        attrs,
                        dwarf,
                        ef.endian,
                        cu,
                        &abbrev_table,
                        unit_hdr.format,
                        version,
                        subprogram_frame_base,
                        frame,
                        top_regs,
                    )) |var_entry| {
                        out_vars[out_count] = var_entry;
                        out_count += 1;
                    }
                }
            }
        }

        return out_count;
    }

    fn decodeLocalVariable(
        self: *const LinuxX86PtraceBackend,
        attrs: []const LocalDieAttr,
        dwarf: *const Dwarf,
        endian: std.builtin.Endian,
        cu: *const Dwarf.CompileUnit,
        abbrev_table: *const LocalAbbrevTable,
        format: DW.Format,
        version: u16,
        frame_base: ?u64,
        frame: FrameContext,
        top_regs: *const UserRegs,
    ) ?proto.VariableEntry {
        const name = getLocalAttrString(attrs, DW.AT.name, dwarf, endian, cu) orelse return null;
        if (name.len == 0) return null;

        const loc_attr = findLocalAttr(attrs, DW.AT.location) orelse return null;
        const loc_bytes: []const u8 = switch (loc_attr.val) {
            .exprloc => |b| b,
            .block => |b| b,
            else => return null,
        };
        if (loc_bytes.len == 0) return null;

        const resolved_loc = evalSimpleLocationExpr(
            loc_bytes,
            frame_base,
            frame,
            top_regs,
            self.load_bias,
        ) orelse return null;

        const type_info = resolveTypeDieInfo(
            attrs,
            dwarf,
            endian,
            cu,
            abbrev_table,
            format,
            version,
        );

        var entry: proto.VariableEntry = .{
            .name = proto.TextBuf(proto.max_name_bytes).fromSliceTrunc(name),
            .type_name = type_info.name,
            .variables_reference = 0,
        };

        switch (resolved_loc) {
            .reg_val => |val| {
                entry.value = formatScalarValue(val, type_info);
            },
            .mem_addr => |addr| {
                if (type_info.kind == .struct_type and type_info.byte_size == 16) {
                    var slice_bytes: [16]u8 = @splat(0);
                    self.peekBytes(addr, &slice_bytes) catch return null;
                    const ptr_val = mem.readInt(u64, slice_bytes[0..8], .little);
                    const len_val = mem.readInt(u64, slice_bytes[8..16], .little);
                    if (isByteSliceType(type_info.name.slice()) and ptr_val != 0 and len_val <= 64) {
                        var preview: [64]u8 = @splat(0);
                        const plen: usize = @intCast(len_val);
                        if (plen == 0) {
                            entry.value = proto.TextBuf(proto.max_value_bytes).fromSliceTrunc("\"\"");
                        } else if (self.peekBytes(ptr_val, preview[0..plen])) |_| {
                            if (isPrintableAscii(preview[0..plen])) {
                                entry.value = proto.TextBuf(proto.max_value_bytes).fromFmt("\"{s}\" (len={d})", .{ preview[0..plen], len_val });
                            } else {
                                entry.value = proto.TextBuf(proto.max_value_bytes).fromFmt("len={d} ptr=0x{x}", .{ len_val, ptr_val });
                            }
                        } else |_| {
                            entry.value = proto.TextBuf(proto.max_value_bytes).fromFmt("len={d} ptr=0x{x}", .{ len_val, ptr_val });
                        }
                    } else {
                        entry.value = proto.TextBuf(proto.max_value_bytes).fromFmt("len={d} ptr=0x{x}", .{ len_val, ptr_val });
                    }
                } else {
                    const read_size: usize = if (type_info.byte_size > 0 and type_info.byte_size <= 8)
                        type_info.byte_size
                    else
                        8;
                    var raw: [8]u8 = @splat(0);
                    self.peekBytes(addr, raw[0..read_size]) catch return null;
                    const val = mem.readInt(u64, &raw, .little);
                    entry.value = formatScalarValue(val, type_info);
                }
            },
        }

        return entry;
    }
};

comptime {
    proto.DebuggerBackend.assertImpl(LinuxX86PtraceBackend);
    proto.DebuggerBackend.assertImpl(NativeBackend);
    // Force full semantic analysis of every active platform backend method during cross-compiles.
    _ = &NativeBackend.init;
    _ = &NativeBackend.deinit;
    _ = &NativeBackend.launch;
    _ = &NativeBackend.setBreakpoints;
    _ = &NativeBackend.resumeTarget;
    _ = &NativeBackend.listThreads;
    _ = &NativeBackend.stackTrace;
    _ = &NativeBackend.stackTraceForThread;
    _ = &NativeBackend.hasFiberContext;
    _ = &NativeBackend.readVariables;
    _ = &NativeBackend.drainOutput;
    _ = &NativeBackend.terminate;
}

// ============================================================================
// Linux Syscall / Path / DWARF DIE Helpers
// ============================================================================

/// Redirects `old_fd` onto `target_fd` in the forked child before `execve`.
/// When `old_fd == target_fd`, clears `FD_CLOEXEC` so the pipe end survives `execve`.
fn redirectChildFd(old_fd: i32, target_fd: i32) void {
    const linux = std.os.linux;
    if (old_fd == target_fd) {
        _ = linux.fcntl(target_fd, linux.F.SETFD, 0);
    } else {
        _ = linux.dup2(old_fd, target_fd);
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
                return .{
                    .text = proto.TextBuf(proto.max_output_chunk_bytes).fromSliceTrunc(buf[0..rc]),
                };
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

/// Scores how closely a DWARF path matches a requested source path:
/// 3 = exact path match, 2 = slash-delimited suffix match, 1 = basename match, 0 = no match.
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

// ----------------------------------------------------------------------------
// Minimal Self-Contained DWARF .debug_info / .debug_abbrev Decoder for Locals
// ----------------------------------------------------------------------------

const LocalAbbrevAttr = struct {
    id: u64,
    form_id: u64,
    payload: i64,
};

const LocalAbbrev = struct {
    code: u64,
    tag_id: u64,
    has_children: bool,
    attrs: []LocalAbbrevAttr,
};

const LocalAbbrevTable = struct {
    entries: []LocalAbbrev,

    fn deinit(self: *LocalAbbrevTable, gpa: Allocator) void {
        for (self.entries) |e| gpa.free(e.attrs);
        gpa.free(self.entries);
    }

    fn get(self: *const LocalAbbrevTable, code: u64) ?*const LocalAbbrev {
        for (self.entries) |*e| {
            if (e.code == code) return e;
        }
        return null;
    }
};

const LocalFormVal = union(enum) {
    addr: u64,
    addrx: u64,
    udata: u64,
    sdata: i64,
    sec_offset: u64,
    ref: u64,
    ref_addr: u64,
    string: [:0]const u8,
    strp: u64,
    strx: u64,
    line_strp: u64,
    exprloc: []const u8,
    block: []const u8,
    other,
};

const LocalDieAttr = struct {
    id: u64,
    val: LocalFormVal,
};

fn parseAbbrevTableLocal(gpa: Allocator, debug_abbrev: []const u8, offset: u64) !LocalAbbrevTable {
    var fr: Io.Reader = .fixed(debug_abbrev);
    if (offset >= debug_abbrev.len) return error.InvalidDebugInfo;
    fr.seek = @intCast(offset);

    var entries: std.ArrayList(LocalAbbrev) = .empty;
    errdefer {
        for (entries.items) |e| gpa.free(e.attrs);
        entries.deinit(gpa);
    }

    while (true) {
        const code = try fr.takeLeb128(u64);
        if (code == 0) break;
        const tag_id = try fr.takeLeb128(u64);
        const has_children = (try fr.takeByte()) == DW.CHILDREN.yes;

        var attrs: std.ArrayList(LocalAbbrevAttr) = .empty;
        errdefer attrs.deinit(gpa);
        while (true) {
            const attr_id = try fr.takeLeb128(u64);
            const form_id = try fr.takeLeb128(u64);
            if (attr_id == 0 and form_id == 0) break;
            const payload: i64 = if (form_id == DW.FORM.implicit_const)
                try fr.takeLeb128(i64)
            else
                0;
            try attrs.append(gpa, .{ .id = attr_id, .form_id = form_id, .payload = payload });
        }

        const owned_attrs = try attrs.toOwnedSlice(gpa);
        errdefer gpa.free(owned_attrs);

        try entries.append(gpa, .{
            .code = code,
            .tag_id = tag_id,
            .has_children = has_children,
            .attrs = owned_attrs,
        });
    }

    return .{ .entries = try entries.toOwnedSlice(gpa) };
}

fn readFormatSizedIntLocal(r: *Io.Reader, format: DW.Format, endian: std.builtin.Endian) !u64 {
    return switch (format) {
        .@"32" => try r.takeInt(u32, endian),
        .@"64" => try r.takeInt(u64, endian),
    };
}

fn readAddrLocal(r: *Io.Reader, endian: std.builtin.Endian, addr_size: u8) !u64 {
    return switch (addr_size) {
        2 => try r.takeInt(u16, endian),
        4 => try r.takeInt(u32, endian),
        8 => try r.takeInt(u64, endian),
        else => error.InvalidDebugInfo,
    };
}

const max_form_indirect_depth: u8 = 8;

fn parseFormValueLocal(
    r: *Io.Reader,
    form_id: u64,
    format: DW.Format,
    endian: std.builtin.Endian,
    addr_size: u8,
    implicit_const: i64,
    version: u16,
    depth: u8,
) !LocalFormVal {
    if (depth >= max_form_indirect_depth) return error.InvalidDebugInfo;
    return switch (form_id) {
        DW.FORM.addr => .{ .addr = try readAddrLocal(r, endian, addr_size) },
        DW.FORM.addrx1 => .{ .addrx = try r.takeByte() },
        DW.FORM.addrx2 => .{ .addrx = try r.takeInt(u16, endian) },
        DW.FORM.addrx3 => .{ .addrx = try r.takeInt(u24, endian) },
        DW.FORM.addrx4 => .{ .addrx = try r.takeInt(u32, endian) },
        DW.FORM.addrx => .{ .addrx = try r.takeLeb128(u64) },

        DW.FORM.block1 => .{ .block = try r.take(try r.takeByte()) },
        DW.FORM.block2 => .{ .block = try r.take(try r.takeInt(u16, endian)) },
        DW.FORM.block4 => .{ .block = try r.take(try r.takeInt(u32, endian)) },
        DW.FORM.block => .{ .block = try r.take(try r.takeLeb128(usize)) },

        DW.FORM.data1 => .{ .udata = try r.takeByte() },
        DW.FORM.data2 => .{ .udata = try r.takeInt(u16, endian) },
        DW.FORM.data4 => .{ .udata = try r.takeInt(u32, endian) },
        DW.FORM.data8 => .{ .udata = try r.takeInt(u64, endian) },
        DW.FORM.data16 => blk: {
            _ = try r.takeArray(16);
            break :blk .other;
        },
        DW.FORM.udata => .{ .udata = try r.takeLeb128(u64) },
        DW.FORM.sdata => .{ .sdata = try r.takeLeb128(i64) },
        DW.FORM.exprloc => .{ .exprloc = try r.take(try r.takeLeb128(usize)) },
        DW.FORM.flag => blk: {
            _ = try r.takeByte();
            break :blk .other;
        },
        DW.FORM.flag_present => .other,
        DW.FORM.sec_offset => .{ .sec_offset = try readFormatSizedIntLocal(r, format, endian) },

        DW.FORM.ref1 => .{ .ref = try r.takeByte() },
        DW.FORM.ref2 => .{ .ref = try r.takeInt(u16, endian) },
        DW.FORM.ref4 => .{ .ref = try r.takeInt(u32, endian) },
        DW.FORM.ref8 => .{ .ref = try r.takeInt(u64, endian) },
        DW.FORM.ref_udata => .{ .ref = try r.takeLeb128(u64) },
        DW.FORM.ref_addr => .{
            .ref_addr = if (version == 2)
                try readAddrLocal(r, endian, addr_size)
            else
                try readFormatSizedIntLocal(r, format, endian),
        },
        // `DW_FORM_ref_sig8` is an 8-byte type-unit hash signature, NOT a CU-relative offset.
        DW.FORM.ref_sig8 => blk: {
            _ = try r.takeInt(u64, endian);
            break :blk .other;
        },

        DW.FORM.string => .{ .string = try r.takeSentinel(0) },
        DW.FORM.strp => .{ .strp = try readFormatSizedIntLocal(r, format, endian) },
        DW.FORM.strx1 => .{ .strx = try r.takeByte() },
        DW.FORM.strx2 => .{ .strx = try r.takeInt(u16, endian) },
        DW.FORM.strx3 => .{ .strx = try r.takeInt(u24, endian) },
        DW.FORM.strx4 => .{ .strx = try r.takeInt(u32, endian) },
        DW.FORM.strx => .{ .strx = try r.takeLeb128(u64) },
        DW.FORM.line_strp => .{ .line_strp = try readFormatSizedIntLocal(r, format, endian) },
        DW.FORM.indirect => parseFormValueLocal(r, try r.takeLeb128(u64), format, endian, addr_size, implicit_const, version, depth + 1),
        DW.FORM.implicit_const => .{ .sdata = implicit_const },
        DW.FORM.loclistx, DW.FORM.rnglistx => blk: {
            _ = try r.takeLeb128(u64);
            break :blk .other;
        },
        else => error.InvalidDebugInfo,
    };
}

fn findLocalAttr(attrs: []const LocalDieAttr, id: u64) ?*const LocalDieAttr {
    for (attrs) |*a| {
        if (a.id == id) return a;
    }
    return null;
}

fn readDebugAddrLocal(dwarf: *const Dwarf, endian: std.builtin.Endian, cu: *const Dwarf.CompileUnit, index: u64) ?u64 {
    const debug_addr = dwarf.section(.debug_addr) orelse return null;
    if (cu.addr_base < 8 or cu.addr_base > debug_addr.len) return null;
    const addr_size: usize = debug_addr[cu.addr_base - 2];
    const seg_size: usize = debug_addr[cu.addr_base - 1];
    const stride = std.math.add(u64, addr_size, seg_size) catch return null;
    if (stride == 0 or addr_size == 0) return null;
    const delta = std.math.mul(u64, stride, index) catch return null;
    const byte_off_u64 = std.math.add(u64, cu.addr_base, delta) catch return null;
    const byte_off = std.math.cast(usize, byte_off_u64) orelse return null;
    if (byte_off > debug_addr.len or debug_addr.len - byte_off < addr_size) return null;
    return switch (addr_size) {
        4 => mem.readInt(u32, debug_addr[byte_off..][0..4], endian),
        8 => mem.readInt(u64, debug_addr[byte_off..][0..8], endian),
        else => null,
    };
}

fn getLocalAttrAddr(attrs: []const LocalDieAttr, id: u64, dwarf: *const Dwarf, endian: std.builtin.Endian, cu: *const Dwarf.CompileUnit) ?u64 {
    const a = findLocalAttr(attrs, id) orelse return null;
    return switch (a.val) {
        .addr => |v| v,
        .addrx => |idx| readDebugAddrLocal(dwarf, endian, cu, idx),
        else => null,
    };
}

fn getLocalAttrU64(attrs: []const LocalDieAttr, id: u64) ?u64 {
    const a = findLocalAttr(attrs, id) orelse return null;
    return switch (a.val) {
        .udata => |v| v,
        .sdata => |v| if (v >= 0) @intCast(v) else null,
        .sec_offset => |v| v,
        else => null,
    };
}

fn getLocalAttrString(
    attrs: []const LocalDieAttr,
    id: u64,
    dwarf: *const Dwarf,
    endian: std.builtin.Endian,
    cu: *const Dwarf.CompileUnit,
) ?[]const u8 {
    const a = findLocalAttr(attrs, id) orelse return null;
    return switch (a.val) {
        .string => |s| s,
        .strp => |off| sliceZAt(dwarf.section(.debug_str), off),
        .line_strp => |off| sliceZAt(dwarf.section(.debug_line_str), off),
        .strx => |idx| blk: {
            const offsets = dwarf.section(.debug_str_offsets) orelse break :blk null;
            if (cu.str_offsets_base == 0 or cu.str_offsets_base > offsets.len) break :blk null;
            switch (cu.format) {
                .@"32" => {
                    const delta = std.math.mul(u64, 4, idx) catch break :blk null;
                    const pos_u64 = std.math.add(u64, cu.str_offsets_base, delta) catch break :blk null;
                    const pos = std.math.cast(usize, pos_u64) orelse break :blk null;
                    if (pos > offsets.len or offsets.len - pos < 4) break :blk null;
                    const str_off = mem.readInt(u32, offsets[pos..][0..4], endian);
                    break :blk sliceZAt(dwarf.section(.debug_str), str_off);
                },
                .@"64" => {
                    const delta = std.math.mul(u64, 8, idx) catch break :blk null;
                    const pos_u64 = std.math.add(u64, cu.str_offsets_base, delta) catch break :blk null;
                    const pos = std.math.cast(usize, pos_u64) orelse break :blk null;
                    if (pos > offsets.len or offsets.len - pos < 8) break :blk null;
                    const str_off = mem.readInt(u64, offsets[pos..][0..8], endian);
                    break :blk sliceZAt(dwarf.section(.debug_str), str_off);
                },
            }
        },
        else => null,
    };
}

fn sliceZAt(opt_sec: ?[]const u8, off: u64) ?[]const u8 {
    const sec = opt_sec orelse return null;
    const pos = std.math.cast(usize, off) orelse return null;
    if (pos >= sec.len) return null;
    return mem.sliceTo(sec[pos..], 0);
}

fn dieHasPcRange(attrs: []const LocalDieAttr) bool {
    return findLocalAttr(attrs, DW.AT.low_pc) != null;
}

fn dieContainsPc(
    attrs: []const LocalDieAttr,
    dwarf: *const Dwarf,
    endian: std.builtin.Endian,
    cu: *const Dwarf.CompileUnit,
    elf_vaddr: u64,
) bool {
    const low_pc = getLocalAttrAddr(attrs, DW.AT.low_pc, dwarf, endian, cu) orelse return false;
    const high_attr = findLocalAttr(attrs, DW.AT.high_pc) orelse return false;
    const high_pc: u64 = switch (high_attr.val) {
        .addr => |v| v,
        .udata => |delta| low_pc +% delta,
        else => return false,
    };
    return elf_vaddr >= low_pc and elf_vaddr < high_pc;
}

fn getDwarfRegVal(reg_num: u16, frame: FrameContext, top_regs: *const UserRegs) ?u64 {
    if (!frame.is_top_frame) {
        return switch (reg_num) {
            6 => frame.rbp,
            7 => frame.rsp,
            16 => frame.pc,
            else => null,
        };
    }
    return switch (reg_num) {
        0 => top_regs.rax,
        1 => top_regs.rdx,
        2 => top_regs.rcx,
        3 => top_regs.rbx,
        4 => top_regs.rsi,
        5 => top_regs.rdi,
        6 => top_regs.rbp,
        7 => top_regs.rsp,
        8 => top_regs.r8,
        9 => top_regs.r9,
        10 => top_regs.r10,
        11 => top_regs.r11,
        12 => top_regs.r12,
        13 => top_regs.r13,
        14 => top_regs.r14,
        15 => top_regs.r15,
        16 => top_regs.rip,
        else => null,
    };
}

fn evalFrameBase(attrs: []const LocalDieAttr, frame: FrameContext, top_regs: *const UserRegs) ?u64 {
    const fb_attr = findLocalAttr(attrs, DW.AT.frame_base) orelse return frame.rbp;
    const expr: []const u8 = switch (fb_attr.val) {
        .exprloc => |b| b,
        .block => |b| b,
        else => return frame.rbp,
    };
    if (expr.len == 0) return frame.rbp;
    var r: Io.Reader = .fixed(expr);
    const op = r.takeByte() catch return frame.rbp;
    if (op >= DW.OP.reg0 and op <= DW.OP.reg0 + 15) {
        return getDwarfRegVal(op - DW.OP.reg0, frame, top_regs);
    }
    if (op >= DW.OP.breg0 and op <= DW.OP.breg0 + 15) {
        const base = getDwarfRegVal(op - DW.OP.breg0, frame, top_regs) orelse return null;
        const off = r.takeLeb128(i64) catch return null;
        return addSignedOffset(base, off);
    }
    if (op == DW.OP.call_frame_cfa) {
        // On frame-pointer x86_64 code, CFA is saved_rbp_slot + 16 (`rbp + 16`).
        return frame.rbp +% 16;
    }
    return frame.rbp;
}

const ResolvedLocation = union(enum) {
    mem_addr: u64,
    reg_val: u64,
};

fn evalSimpleLocationExpr(
    expr: []const u8,
    frame_base: ?u64,
    frame: FrameContext,
    top_regs: *const UserRegs,
    load_bias: u64,
) ?ResolvedLocation {
    var r: Io.Reader = .fixed(expr);
    const op = r.takeByte() catch return null;
    if (op == DW.OP.fbreg) {
        const base = frame_base orelse return null;
        const off = r.takeLeb128(i64) catch return null;
        if (r.seek != expr.len) return null;
        return .{ .mem_addr = addSignedOffset(base, off) };
    }
    if (op >= DW.OP.reg0 and op <= DW.OP.reg0 + 15) {
        if (r.seek != expr.len) return null;
        const val = getDwarfRegVal(op - DW.OP.reg0, frame, top_regs) orelse return null;
        return .{ .reg_val = val };
    }
    if (op >= DW.OP.breg0 and op <= DW.OP.breg0 + 15) {
        const base = getDwarfRegVal(op - DW.OP.breg0, frame, top_regs) orelse return null;
        const off = r.takeLeb128(i64) catch return null;
        if (r.seek != expr.len) return null;
        return .{ .mem_addr = addSignedOffset(base, off) };
    }
    if (op == DW.OP.addr) {
        if (expr.len < 9) return null;
        const addr = r.takeInt(u64, .little) catch return null;
        if (r.seek != expr.len) return null;
        return .{ .mem_addr = addr +% load_bias };
    }
    return null;
}

/// Adds a signed 64-bit DWARF offset to `base` using two's-complement wrapping arithmetic,
/// avoiding negation overflow on `std.math.minInt(i64)`.
fn addSignedOffset(base: u64, off: i64) u64 {
    return base +% @as(u64, @bitCast(off));
}

const LocalTypeKind = enum {
    unknown,
    signed_int,
    unsigned_int,
    boolean,
    float,
    pointer,
    struct_type,
};

const LocalTypeInfo = struct {
    name: proto.TextBuf(proto.max_type_bytes) = .empty(),
    byte_size: usize = 8,
    kind: LocalTypeKind = .unknown,
};

fn resolveTypeDieInfo(
    attrs: []const LocalDieAttr,
    dwarf: *const Dwarf,
    endian: std.builtin.Endian,
    cu: *const Dwarf.CompileUnit,
    abbrev_table: *const LocalAbbrevTable,
    format: DW.Format,
    version: u16,
) LocalTypeInfo {
    var info: LocalTypeInfo = .{};
    const debug_info = dwarf.section(.debug_info) orelse return info;
    // Copy the `LocalFormVal` by value so following wrapper DIEs across loop iterations
    // never holds a dangling pointer into a previous iteration's stack-local `type_attrs`.
    var cur_type_val: LocalFormVal = (findLocalAttr(attrs, DW.AT.type) orelse return info).val;

    var hops: usize = 0;
    while (hops < 4) : (hops += 1) {
        const die_off_u64: u64 = switch (cur_type_val) {
            .ref => |rel| std.math.add(u64, cu.offset, rel) catch break,
            .ref_addr => |abs| abs,
            else => break,
        };
        const die_off = std.math.cast(usize, die_off_u64) orelse break;
        if (die_off >= debug_info.len) break;
        var fr: Io.Reader = .fixed(debug_info);
        fr.seek = die_off;
        const code = fr.takeLeb128(u64) catch break;
        if (code == 0) break;
        const abbrev = abbrev_table.get(code) orelse break;

        var type_attrs: [16]LocalDieAttr = undefined;
        var count: usize = 0;
        for (abbrev.attrs) |a| {
            const val = parseFormValueLocal(&fr, a.form_id, format, endian, cu.addr_size_bytes, a.payload, version, 0) catch break;
            if (count < type_attrs.len) {
                type_attrs[count] = .{ .id = a.id, .val = val };
                count += 1;
            }
        }
        const tattrs = type_attrs[0..count];

        if (info.name.isEmpty()) {
            if (getLocalAttrString(tattrs, DW.AT.name, dwarf, endian, cu)) |tname| {
                info.name = proto.TextBuf(proto.max_type_bytes).fromSliceTrunc(tname);
            }
        }

        switch (abbrev.tag_id) {
            DW.TAG.const_type, DW.TAG.typedef, 0x35 => {
                // Follow wrapper DIE (const / typedef / volatile).
                const next_attr = findLocalAttr(tattrs, DW.AT.type) orelse break;
                cur_type_val = next_attr.val;
                continue;
            },
            DW.TAG.base_type => {
                if (getLocalAttrU64(tattrs, DW.AT.byte_size)) |sz| info.byte_size = @intCast(@min(sz, 16));
                if (getLocalAttrU64(tattrs, DW.AT.encoding)) |enc| {
                    info.kind = switch (enc) {
                        DW.ATE.boolean => .boolean,
                        DW.ATE.signed, DW.ATE.signed_char => .signed_int,
                        DW.ATE.unsigned, DW.ATE.unsigned_char => .unsigned_int,
                        DW.ATE.float => .float,
                        else => .unknown,
                    };
                }
                break;
            },
            DW.TAG.pointer_type => {
                info.byte_size = 8;
                info.kind = .pointer;
                if (info.name.isEmpty()) {
                    info.name = proto.TextBuf(proto.max_type_bytes).fromSliceTrunc("*anyopaque");
                }
                break;
            },
            DW.TAG.structure_type => {
                if (getLocalAttrU64(tattrs, DW.AT.byte_size)) |sz| info.byte_size = @intCast(@min(sz, 64));
                info.kind = .struct_type;
                break;
            },
            else => {
                if (getLocalAttrU64(tattrs, DW.AT.byte_size)) |sz| info.byte_size = @intCast(@min(sz, 16));
                break;
            },
        }
    }
    return info;
}

fn formatScalarValue(raw_u64: u64, info: LocalTypeInfo) proto.TextBuf(proto.max_value_bytes) {
    return switch (info.kind) {
        .boolean => proto.TextBuf(proto.max_value_bytes).fromSliceTrunc(if ((raw_u64 & 0xFF) != 0) "true" else "false"),
        .signed_int => switch (info.byte_size) {
            1 => proto.TextBuf(proto.max_value_bytes).fromFmt("{d}", .{@as(i8, @bitCast(@as(u8, @truncate(raw_u64))))}),
            2 => proto.TextBuf(proto.max_value_bytes).fromFmt("{d}", .{@as(i16, @bitCast(@as(u16, @truncate(raw_u64))))}),
            4 => proto.TextBuf(proto.max_value_bytes).fromFmt("{d}", .{@as(i32, @bitCast(@as(u32, @truncate(raw_u64))))}),
            else => proto.TextBuf(proto.max_value_bytes).fromFmt("{d}", .{@as(i64, @bitCast(raw_u64))}),
        },
        .unsigned_int => switch (info.byte_size) {
            1 => proto.TextBuf(proto.max_value_bytes).fromFmt("{d}", .{@as(u8, @truncate(raw_u64))}),
            2 => proto.TextBuf(proto.max_value_bytes).fromFmt("{d}", .{@as(u16, @truncate(raw_u64))}),
            4 => proto.TextBuf(proto.max_value_bytes).fromFmt("{d}", .{@as(u32, @truncate(raw_u64))}),
            else => proto.TextBuf(proto.max_value_bytes).fromFmt("{d}", .{raw_u64}),
        },
        .float => switch (info.byte_size) {
            4 => proto.TextBuf(proto.max_value_bytes).fromFmt("{d}", .{@as(f32, @bitCast(@as(u32, @truncate(raw_u64))))}),
            else => proto.TextBuf(proto.max_value_bytes).fromFmt("{d}", .{@as(f64, @bitCast(raw_u64))}),
        },
        .pointer => proto.TextBuf(proto.max_value_bytes).fromFmt("0x{x}", .{raw_u64}),
        else => proto.TextBuf(proto.max_value_bytes).fromFmt("0x{x}", .{raw_u64}),
    };
}

fn isByteSliceType(type_name: []const u8) bool {
    return mem.eql(u8, type_name, "[]const u8") or mem.eql(u8, type_name, "[]u8");
}

fn isPrintableAscii(bytes: []const u8) bool {
    for (bytes) |b| {
        if (b < 0x20 or b > 0x7e) return false;
    }
    return true;
}

// ============================================================================
// Live Linux x86_64 ptrace + DWARF Integration & Safety Regression Tests
// ============================================================================

const TestToolchain = struct {
    zest_bin: []u8,
    lib_dir: ?[]u8,

    fn deinit(self: *TestToolchain, gpa: Allocator) void {
        gpa.free(self.zest_bin);
        if (self.lib_dir) |ld| gpa.free(ld);
    }
};

/// Resolves a usable `zest` compiler binary (and optional `--zig-lib-dir`) for live
/// ptrace tests without hardcoding machine-specific checkout paths.
fn resolveTestToolchain(gpa: Allocator, io: Io) !?TestToolchain {
    const candidates = [_]?[]const u8{
        std.testing.environ.getPosix("ZEST_BIN"),
        "zest-out/bin/zest",
        ".tmp/zest-04-out/bin/zest",
        "zig-out/bin/zest",
    };

    var found_bin: ?[]u8 = null;
    for (candidates) |maybe_path| {
        const p = maybe_path orelse continue;
        if (p.len == 0) continue;
        Io.Dir.cwd().access(io, p, .{}) catch continue;
        found_bin = try gpa.dupe(u8, p);
        break;
    }
    const zest_bin = found_bin orelse return null;
    errdefer gpa.free(zest_bin);

    var lib_dir: ?[]u8 = null;
    if (std.testing.environ.getPosix("ZEST_LIB_DIR")) |env_lib| {
        if (env_lib.len > 0) lib_dir = try gpa.dupe(u8, env_lib);
    } else if (Io.Dir.cwd().access(io, "lib/std/std.zig", .{})) |_| {
        lib_dir = try gpa.dupe(u8, "lib");
    } else |_| {}

    return .{ .zest_bin = zest_bin, .lib_dir = lib_dir };
}

fn compileTestTarget(
    gpa: Allocator,
    io: Io,
    tc: *const TestToolchain,
    cache_dir: []const u8,
    bin_path: []const u8,
    src_path: []const u8,
) !void {
    const emit_arg = try std.fmt.allocPrint(gpa, "-femit-bin={s}", .{bin_path});
    defer gpa.free(emit_arg);

    var argv: std.ArrayList([]const u8) = .empty;
    defer argv.deinit(gpa);
    try argv.appendSlice(gpa, &.{ tc.zest_bin, "build-exe" });
    if (tc.lib_dir) |ld| {
        try argv.appendSlice(gpa, &.{ "--zig-lib-dir", ld });
    }
    try argv.appendSlice(gpa, &.{ "--cache-dir", cache_dir, emit_arg, src_path });

    const res = try process.run(gpa, io, .{ .argv = argv.items });
    defer gpa.free(res.stdout);
    defer gpa.free(res.stderr);
    if (!std.meta.eql(res.term, process.Child.Term{ .exited = 0 })) {
        std.debug.print("compileTestTarget failed:\n{s}\n", .{res.stderr});
    }
    try std.testing.expectEqual(process.Child.Term{ .exited = 0 }, res.term);
}

test "path matching scores exact, suffix, and basename accurately" {
    try std.testing.expectEqual(@as(u8, 3), matchPathScore("/a/b/foo.zest", "/a/b/foo.zest"));
    try std.testing.expectEqual(@as(u8, 2), matchPathScore("/a/b/src/foo.zest", "src/foo.zest"));
    try std.testing.expectEqual(@as(u8, 2), matchPathScore("src/foo.zest", "/a/b/src/foo.zest"));
    try std.testing.expectEqual(@as(u8, 1), matchPathScore("/x/y/foo.zest", "/p/q/foo.zest"));
    try std.testing.expectEqual(@as(u8, 0), matchPathScore("/a/b/bar.zest", "/a/b/foo.zest"));
}

test "DWARF safety helpers handle minInt(i64) offsets, ref_sig8, and indirect recursion cap" {
    // 1. addSignedOffset handles minInt(i64) without overflow panic.
    try std.testing.expectEqual(@as(u64, 0x8000_0000_0000_0000), addSignedOffset(0, std.math.minInt(i64)));
    try std.testing.expectEqual(@as(u64, 0x1000 - 16), addSignedOffset(0x1000, -16));
    try std.testing.expectEqual(@as(u64, 0x1000 + 24), addSignedOffset(0x1000, 24));

    // 2. DW_FORM_ref_sig8 parses as `.other` (not a CU-relative `.ref`) and consumes 8 bytes.
    const sig8_bytes = [_]u8{ 1, 2, 3, 4, 5, 6, 7, 8 };
    var sig8_reader: Io.Reader = .fixed(&sig8_bytes);
    const sig8_val = try parseFormValueLocal(&sig8_reader, DW.FORM.ref_sig8, .@"32", .little, 8, 0, 5, 0);
    try std.testing.expectEqual(LocalFormVal.other, sig8_val);
    try std.testing.expectEqual(@as(usize, 8), sig8_reader.seek);

    // 3. Recursive DW_FORM_indirect chain hits the depth cap cleanly instead of overflowing the stack.
    const nested_indirect: [12]u8 = @splat(DW.FORM.indirect);
    var ind_reader: Io.Reader = .fixed(&nested_indirect);
    try std.testing.expectError(
        error.InvalidDebugInfo,
        parseFormValueLocal(&ind_reader, DW.FORM.indirect, .@"32", .little, 8, 0, 5, 0),
    );
}

test "live Linux x86_64 ptrace DAP session hits breakpoint, unwinds stack, steps, reads vars/regs, and exits cleanly" {
    if (comptime !is_linux_x86_64) return error.SkipZigTest;

    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var tc = (try resolveTestToolchain(gpa, io)) orelse return error.SkipZigTest;
    defer tc.deinit(gpa);

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    var dir_buf: [std.fs.max_path_bytes]u8 = undefined;
    const abs_dir = dir_buf[0..try tmp.dir.realPath(io, &dir_buf)];

    const src_path = try std.fmt.allocPrint(gpa, "{s}/sample_target.zest", .{abs_dir});
    defer gpa.free(src_path);
    const bin_path = try std.fmt.allocPrint(gpa, "{s}/sample_target", .{abs_dir});
    defer gpa.free(bin_path);
    const zig_cache = try std.fmt.allocPrint(gpa, "{s}/zig-cache", .{abs_dir});
    defer gpa.free(zig_cache);

    // Line numbers in sample_target.zest:
    // 1: const std = @import("std");
    // 2:
    // 3: noinline fn computeSum(a: i64, b: i64) i64 {
    // 4:     const total: i64 = a + b;
    // 5:     const doubled: i64 = total * 2;
    // 6:     return doubled;
    // 7: }
    // 8:
    // 9: pub fn main() !void {
    // 10:     const result = computeSum(17, 25);
    // 11:     if (result != 84) return error.BadSum;
    // 12: }
    const sample_source =
        \\const std = @import("std");
        \\
        \\noinline fn computeSum(a: i64, b: i64) i64 {
        \\    const total: i64 = a + b;
        \\    const doubled: i64 = total * 2;
        \\    return doubled;
        \\}
        \\
        \\pub fn main() !void {
        \\    const result = computeSum(17, 25);
        \\    if (result != 84) return error.BadSum;
        \\}
        \\
    ;
    try tmp.dir.writeFile(io, .{ .sub_path = "sample_target.zest", .data = sample_source });
    try compileTestTarget(gpa, io, &tc, zig_cache, bin_path, src_path);

    // Drive DapSession + LinuxX86PtraceBackend through a full DAP transcript.
    var req_stream: Io.Writer.Allocating = .init(gpa);
    defer req_stream.deinit();

    const launch_req = try std.fmt.allocPrint(
        gpa,
        "{{\"seq\":2,\"type\":\"request\",\"command\":\"launch\",\"arguments\":{{\"program\":\"{s}\"}}}}",
        .{bin_path},
    );
    defer gpa.free(launch_req);
    const bp_req = try std.fmt.allocPrint(
        gpa,
        "{{\"seq\":3,\"type\":\"request\",\"command\":\"setBreakpoints\",\"arguments\":{{\"source\":{{\"path\":\"{s}\"}},\"breakpoints\":[{{\"line\":5}}]}}}}",
        .{src_path},
    );
    defer gpa.free(bp_req);

    const requests = [_][]const u8{
        "{\"seq\":1,\"type\":\"request\",\"command\":\"initialize\",\"arguments\":{\"adapterID\":\"zest\"}}",
        launch_req,
        bp_req,
        "{\"seq\":4,\"type\":\"request\",\"command\":\"setExceptionBreakpoints\",\"arguments\":{\"filters\":[]}}",
        "{\"seq\":5,\"type\":\"request\",\"command\":\"configurationDone\"}",
        "{\"seq\":6,\"type\":\"request\",\"command\":\"threads\"}",
        "{\"seq\":7,\"type\":\"request\",\"command\":\"stackTrace\",\"arguments\":{\"threadId\":1}}",
        "{\"seq\":8,\"type\":\"request\",\"command\":\"scopes\",\"arguments\":{\"frameId\":0}}",
        "{\"seq\":9,\"type\":\"request\",\"command\":\"variables\",\"arguments\":{\"variablesReference\":1}}",
        "{\"seq\":10,\"type\":\"request\",\"command\":\"variables\",\"arguments\":{\"variablesReference\":2}}",
        "{\"seq\":11,\"type\":\"request\",\"command\":\"next\",\"arguments\":{\"threadId\":1}}",
        "{\"seq\":12,\"type\":\"request\",\"command\":\"stackTrace\",\"arguments\":{\"threadId\":1}}",
        "{\"seq\":13,\"type\":\"request\",\"command\":\"continue\",\"arguments\":{\"threadId\":1}}",
        "{\"seq\":14,\"type\":\"request\",\"command\":\"disconnect\"}",
    };
    for (requests) |r| {
        try proto.writeMessage(&req_stream.writer, r);
    }

    var backend = LinuxX86PtraceBackend.init(gpa, io, null);
    defer backend.deinit();

    var session = proto.DapSession.init();
    var reader: Io.Reader = .fixed(req_stream.written());
    var out_stream: Io.Writer.Allocating = .init(gpa);
    defer out_stream.deinit();

    try session.serve(gpa, &backend, &reader, &out_stream.writer);

    // Parse every emitted DAP message and verify breakpoint hit, stackTrace, next, regs/locals, and clean exit.
    var out_reader: Io.Reader = .fixed(out_stream.written());
    var saw_bp_verified = false;
    var saw_bp_stopped = false;
    var saw_step_stopped = false;
    var saw_exited_zero = false;
    var saw_terminated = false;
    var saw_reg_rip = false;
    var saw_local_total_42 = false;
    var first_stack_line: u32 = 0;
    var second_stack_line: u32 = 0;
    var saw_compute_sum_frame = false;
    var saw_sample_zest_source = false;

    while (try proto.readMessage(gpa, &out_reader)) |msg_val| {
        var msg = msg_val;
        defer msg.deinit(gpa);
        const raw = msg.constSlice();

        var parsed = try std.json.parseFromSlice(std.json.Value, gpa, raw, .{});
        defer parsed.deinit();
        const obj = parsed.value.object;
        const msg_type = obj.get("type").?.string;

        if (mem.eql(u8, msg_type, "event")) {
            const ev = obj.get("event").?.string;
            if (mem.eql(u8, ev, "stopped")) {
                const reason = obj.get("body").?.object.get("reason").?.string;
                if (mem.eql(u8, reason, "breakpoint")) saw_bp_stopped = true;
                if (mem.eql(u8, reason, "step")) saw_step_stopped = true;
            } else if (mem.eql(u8, ev, "exited")) {
                if (obj.get("body").?.object.get("exitCode").?.integer == 0) saw_exited_zero = true;
            } else if (mem.eql(u8, ev, "terminated")) {
                saw_terminated = true;
            }
        } else if (mem.eql(u8, msg_type, "response")) {
            const cmd = obj.get("command").?.string;
            const req_seq = obj.get("request_seq").?.integer;
            try std.testing.expect(obj.get("success").?.bool);

            if (mem.eql(u8, cmd, "setBreakpoints")) {
                const bps = obj.get("body").?.object.get("breakpoints").?.array.items;
                try std.testing.expectEqual(@as(usize, 1), bps.len);
                if (bps[0].object.get("verified").?.bool) saw_bp_verified = true;
            } else if (mem.eql(u8, cmd, "stackTrace")) {
                const frames = obj.get("body").?.object.get("stackFrames").?.array.items;
                try std.testing.expect(frames.len >= 1);
                const top = frames[0].object;
                const line_num: u32 = @intCast(top.get("line").?.integer);
                if (req_seq == 7) {
                    first_stack_line = line_num;
                    const name = top.get("name").?.string;
                    if (mem.indexOf(u8, name, "computeSum") != null) saw_compute_sum_frame = true;
                    if (top.get("source")) |src_val| {
                        const src_name = src_val.object.get("name").?.string;
                        if (mem.eql(u8, src_name, "sample_target.zest")) saw_sample_zest_source = true;
                    }
                } else if (req_seq == 12) {
                    second_stack_line = line_num;
                }
            } else if (mem.eql(u8, cmd, "variables")) {
                const vars = obj.get("body").?.object.get("variables").?.array.items;
                if (req_seq == 10) {
                    for (vars) |v| {
                        if (mem.eql(u8, v.object.get("name").?.string, "rip")) {
                            const val = v.object.get("value").?.string;
                            if (mem.startsWith(u8, val, "0x")) saw_reg_rip = true;
                        }
                    }
                } else if (req_seq == 9) {
                    for (vars) |v| {
                        if (mem.eql(u8, v.object.get("name").?.string, "total") and
                            mem.eql(u8, v.object.get("value").?.string, "42"))
                        {
                            saw_local_total_42 = true;
                        }
                    }
                }
            }
        }
    }

    try std.testing.expect(saw_bp_verified);
    try std.testing.expect(saw_bp_stopped);
    try std.testing.expect(saw_compute_sum_frame);
    try std.testing.expect(saw_sample_zest_source);
    try std.testing.expectEqual(@as(u32, 5), first_stack_line);
    try std.testing.expect(saw_step_stopped);
    try std.testing.expect(second_stack_line > first_stack_line);
    try std.testing.expect(saw_reg_rip);
    try std.testing.expect(saw_local_total_42);
    try std.testing.expect(saw_exited_zero);
    try std.testing.expect(saw_terminated);
}

test "live Linux x86_64 ptrace DAP stepIn (1-line + multi-line), stepOut, multi-frame unwind, and output capture" {
    if (comptime !is_linux_x86_64) return error.SkipZigTest;

    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var tc = (try resolveTestToolchain(gpa, io)) orelse return error.SkipZigTest;
    defer tc.deinit(gpa);

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    var dir_buf: [std.fs.max_path_bytes]u8 = undefined;
    const abs_dir = dir_buf[0..try tmp.dir.realPath(io, &dir_buf)];

    const src_path = try std.fmt.allocPrint(gpa, "{s}/step_target.zest", .{abs_dir});
    defer gpa.free(src_path);
    const bin_path = try std.fmt.allocPrint(gpa, "{s}/step_target", .{abs_dir});
    defer gpa.free(bin_path);
    const zig_cache = try std.fmt.allocPrint(gpa, "{s}/zig-cache", .{abs_dir});
    defer gpa.free(zig_cache);

    // Line numbers in step_target.zest:
    // 1: const std = @import("std");
    // 2:
    // 3: noinline fn incOneLine(x: i64) i64 { return x + 1; }
    // 4:
    // 5: noinline fn leafFn(x: i64) i64 {
    // 6:     const y: i64 = x + 10;
    // 7:     return y;
    // 8: }
    // 9:
    // 10: noinline fn outerFn(v: i64) i64 {
    // 11:     const a = incOneLine(v);
    // 12:     const res = leafFn(a);
    // 13:     return res;
    // 14: }
    // 15:
    // 16: pub fn main() !void {
    // 17:     const ans = outerFn(31);
    // 18:     if (ans != 42) return error.WrongAnswer;
    // 19:     std.debug.print("dap-live-ok\n", .{});
    // 20: }
    const sample_source =
        \\const std = @import("std");
        \\
        \\noinline fn incOneLine(x: i64) i64 { return x + 1; }
        \\
        \\noinline fn leafFn(x: i64) i64 {
        \\    const y: i64 = x + 10;
        \\    return y;
        \\}
        \\
        \\noinline fn outerFn(v: i64) i64 {
        \\    const a = incOneLine(v);
        \\    const res = leafFn(a);
        \\    return res;
        \\}
        \\
        \\pub fn main() !void {
        \\    const ans = outerFn(31);
        \\    if (ans != 42) return error.WrongAnswer;
        \\    std.debug.print("dap-live-ok\n", .{});
        \\}
        \\
    ;
    try tmp.dir.writeFile(io, .{ .sub_path = "step_target.zest", .data = sample_source });
    try compileTestTarget(gpa, io, &tc, zig_cache, bin_path, src_path);

    var req_stream: Io.Writer.Allocating = .init(gpa);
    defer req_stream.deinit();

    const launch_req = try std.fmt.allocPrint(
        gpa,
        "{{\"seq\":2,\"type\":\"request\",\"command\":\"launch\",\"arguments\":{{\"program\":\"{s}\"}}}}",
        .{bin_path},
    );
    defer gpa.free(launch_req);
    const bp_req = try std.fmt.allocPrint(
        gpa,
        "{{\"seq\":3,\"type\":\"request\",\"command\":\"setBreakpoints\",\"arguments\":{{\"source\":{{\"path\":\"{s}\"}},\"breakpoints\":[{{\"line\":11}},{{\"line\":12}}]}}}}",
        .{src_path},
    );
    defer gpa.free(bp_req);

    // 1. Hit line 11 (`incOneLine(v)`), stepIn into the 1-line function -> verify inside `incOneLine`!
    // 2. Continue to line 12 (`leafFn(a)`), stepIn -> verify `[0] leafFn -> [1] outerFn`, stepOut -> `outerFn`, continue to exit!
    const requests = [_][]const u8{
        "{\"seq\":1,\"type\":\"request\",\"command\":\"initialize\"}",
        launch_req,
        bp_req,
        "{\"seq\":4,\"type\":\"request\",\"command\":\"configurationDone\"}",
        "{\"seq\":5,\"type\":\"request\",\"command\":\"stepIn\",\"arguments\":{\"threadId\":1}}",
        "{\"seq\":6,\"type\":\"request\",\"command\":\"stackTrace\",\"arguments\":{\"threadId\":1}}",
        "{\"seq\":7,\"type\":\"request\",\"command\":\"continue\",\"arguments\":{\"threadId\":1}}",
        "{\"seq\":8,\"type\":\"request\",\"command\":\"stepIn\",\"arguments\":{\"threadId\":1}}",
        "{\"seq\":9,\"type\":\"request\",\"command\":\"stackTrace\",\"arguments\":{\"threadId\":1}}",
        "{\"seq\":10,\"type\":\"request\",\"command\":\"stepOut\",\"arguments\":{\"threadId\":1}}",
        "{\"seq\":11,\"type\":\"request\",\"command\":\"stackTrace\",\"arguments\":{\"threadId\":1}}",
        "{\"seq\":12,\"type\":\"request\",\"command\":\"continue\",\"arguments\":{\"threadId\":1}}",
        "{\"seq\":13,\"type\":\"request\",\"command\":\"disconnect\"}",
    };
    for (requests) |r| {
        try proto.writeMessage(&req_stream.writer, r);
    }

    var backend = LinuxX86PtraceBackend.init(gpa, io, null);
    defer backend.deinit();

    var session = proto.DapSession.init();
    var reader: Io.Reader = .fixed(req_stream.written());
    var out_stream: Io.Writer.Allocating = .init(gpa);
    defer out_stream.deinit();

    try session.serve(gpa, &backend, &reader, &out_stream.writer);

    var out_reader: Io.Reader = .fixed(out_stream.written());
    var saw_one_line_callee = false;
    var saw_leaf_top = false;
    var saw_outer_caller = false;
    var saw_returned_to_outer = false;
    var saw_output = false;
    var saw_exited_zero = false;

    while (try proto.readMessage(gpa, &out_reader)) |msg_val| {
        var msg = msg_val;
        defer msg.deinit(gpa);
        const raw = msg.constSlice();

        var parsed = try std.json.parseFromSlice(std.json.Value, gpa, raw, .{});
        defer parsed.deinit();
        const obj = parsed.value.object;
        const msg_type = obj.get("type").?.string;

        if (mem.eql(u8, msg_type, "event")) {
            const ev = obj.get("event").?.string;
            if (mem.eql(u8, ev, "output")) {
                const body = obj.get("body").?.object;
                if (mem.indexOf(u8, body.get("output").?.string, "dap-live-ok") != null) {
                    saw_output = true;
                }
            } else if (mem.eql(u8, ev, "exited")) {
                if (obj.get("body").?.object.get("exitCode").?.integer == 0) saw_exited_zero = true;
            }
        } else if (mem.eql(u8, msg_type, "response")) {
            const cmd = obj.get("command").?.string;
            const req_seq = obj.get("request_seq").?.integer;
            try std.testing.expect(obj.get("success").?.bool);

            if (mem.eql(u8, cmd, "stackTrace")) {
                const frames = obj.get("body").?.object.get("stackFrames").?.array.items;
                if (req_seq == 6) {
                    try std.testing.expect(frames.len >= 2);
                    if (mem.indexOf(u8, frames[0].object.get("name").?.string, "incOneLine") != null) {
                        saw_one_line_callee = true;
                    }
                } else if (req_seq == 9) {
                    try std.testing.expect(frames.len >= 2);
                    if (mem.indexOf(u8, frames[0].object.get("name").?.string, "leafFn") != null) {
                        saw_leaf_top = true;
                    }
                    if (mem.indexOf(u8, frames[1].object.get("name").?.string, "outerFn") != null) {
                        saw_outer_caller = true;
                    }
                } else if (req_seq == 11) {
                    try std.testing.expect(frames.len >= 1);
                    if (mem.indexOf(u8, frames[0].object.get("name").?.string, "outerFn") != null) {
                        saw_returned_to_outer = true;
                    }
                }
            }
        }
    }

    try std.testing.expect(saw_one_line_callee);
    try std.testing.expect(saw_leaf_top);
    try std.testing.expect(saw_outer_caller);
    try std.testing.expect(saw_returned_to_outer);
    try std.testing.expect(saw_output);
    try std.testing.expect(saw_exited_zero);
}

test "live Linux x86_64 ptrace DAP Native Async Fiber Inspector exposes active + parked fibers, parked stack traces, and Fiber Inspector scope" {
    if (comptime !is_linux_x86_64) return error.SkipZigTest;

    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var tc = (try resolveTestToolchain(gpa, io)) orelse return error.SkipZigTest;
    defer tc.deinit(gpa);

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    var dir_buf: [std.fs.max_path_bytes]u8 = undefined;
    const abs_dir = dir_buf[0..try tmp.dir.realPath(io, &dir_buf)];

    const src_path = try std.fmt.allocPrint(gpa, "{s}/fiber_target.zest", .{abs_dir});
    defer gpa.free(src_path);
    const bin_path = try std.fmt.allocPrint(gpa, "{s}/fiber_target", .{abs_dir});
    defer gpa.free(bin_path);
    const zig_cache = try std.fmt.allocPrint(gpa, "{s}/zig-cache", .{abs_dir});
    defer gpa.free(zig_cache);

    // Deterministic FIFO SimIo multi-fiber target:
    // - Fiber #0 (root) spawns Fiber #1 (`parkedSleepWorker`) and Fiber #2 (`activeBreakWorker`),
    //   then awaits Fiber #1 -> root parks in `waiting_await`!
    // - Fiber #1 (`parkedSleepWorker`) calls `helperBeforeSleep(io)` which sleeps 50ms ->
    //   Fiber #1 parks in `waiting_timer` with `helperBeforeSleep` -> `parkedSleepWorker` on its stack!
    // - Fiber #2 (`activeBreakWorker`) hits our breakpoint at line 15 while Fiber #0 is
    //   `waiting_await` AND Fiber #1 is `waiting_timer`!
    //
    // Line numbers:
    // 1: const std = @import("std");
    // 2:
    // 3: noinline fn helperBeforeSleep(io: std.Io) void {
    // 4:     io.sleep(.fromMilliseconds(50), .awake) catch {};
    // 5: }
    // 6:
    // 7: noinline fn parkedSleepWorker(io: std.Io) i64 {
    // 8:     std.zest.fiber_debug.setSpawnInfo(1, "fiber_target.zest", 21, "sleeper");
    // 9:     helperBeforeSleep(io);
    // 10:    return 11;
    // 11: }
    // 12:
    // 13: noinline fn activeBreakWorker(x: i64) i64 {
    // 14:    const doubled: i64 = x * 2;
    // 15:    const result: i64 = doubled + 1;
    // 16:    return result;
    // 17: }
    // 18:
    // 19: pub fn main() !void {
    // 20:    var sim = std.zest.SimIo.init(std.heap.page_allocator, .{ .schedule_strategy = .fifo });
    // 21:    defer sim.deinit();
    // 22:    const io = sim.io();
    // 23:    var f1 = try io.concurrent(parkedSleepWorker, .{io});
    // 24:    var f2 = try io.concurrent(activeBreakWorker, .{@as(i64, 20)});
    // 25:    const a = f1.await(io);
    // 26:    const b = f2.await(io);
    // 27:    if (a + b != 52) return error.BadFiberSum;
    // 28: }
    const fiber_source =
        \\const std = @import("std");
        \\
        \\noinline fn helperBeforeSleep(io: std.Io) void {
        \\    io.sleep(.fromMilliseconds(50), .awake) catch {};
        \\}
        \\
        \\noinline fn parkedSleepWorker(io: std.Io) i64 {
        \\    std.zest.fiber_debug.setSpawnInfo(1, "fiber_target.zest", 23, "sleeper");
        \\    helperBeforeSleep(io);
        \\    return 11;
        \\}
        \\
        \\noinline fn activeBreakWorker(x: i64) i64 {
        \\    const doubled: i64 = x * 2;
        \\    const result: i64 = doubled + 1;
        \\    return result;
        \\}
        \\
        \\pub fn main() !void {
        \\    var sim = std.zest.SimIo.init(std.heap.page_allocator, .{ .schedule_strategy = .fifo });
        \\    defer sim.deinit();
        \\    const io = sim.io();
        \\    var f1 = try io.concurrent(parkedSleepWorker, .{io});
        \\    defer _ = f1.cancel(io);
        \\    var f2 = try io.concurrent(activeBreakWorker, .{@as(i64, 20)});
        \\    defer _ = f2.cancel(io);
        \\    const a = f1.await(io);
        \\    const b = f2.await(io);
        \\    if (a + b != 52) return error.BadFiberSum;
        \\}
        \\
    ;
    try tmp.dir.writeFile(io, .{ .sub_path = "fiber_target.zest", .data = fiber_source });
    try compileTestTarget(gpa, io, &tc, zig_cache, bin_path, src_path);

    const parked_tid = proto.fiber_thread_id_base + 1;
    const active_tid = proto.fiber_thread_id_base + 2;
    const parked_frame0 = proto.encodeFrameId(parked_tid, 0);
    const parked_fiber_ref = proto.encodeScopeRef(parked_frame0, .fiber);

    var req_stream: Io.Writer.Allocating = .init(gpa);
    defer req_stream.deinit();

    const launch_req = try std.fmt.allocPrint(
        gpa,
        "{{\"seq\":2,\"type\":\"request\",\"command\":\"launch\",\"arguments\":{{\"program\":\"{s}\"}}}}",
        .{bin_path},
    );
    defer gpa.free(launch_req);
    const bp_req = try std.fmt.allocPrint(
        gpa,
        "{{\"seq\":3,\"type\":\"request\",\"command\":\"setBreakpoints\",\"arguments\":{{\"source\":{{\"path\":\"{s}\"}},\"breakpoints\":[{{\"line\":15}}]}}}}",
        .{src_path},
    );
    defer gpa.free(bp_req);
    const stack_active_req = try std.fmt.allocPrint(
        gpa,
        "{{\"seq\":6,\"type\":\"request\",\"command\":\"stackTrace\",\"arguments\":{{\"threadId\":{d}}}}}",
        .{active_tid},
    );
    defer gpa.free(stack_active_req);
    const stack_parked_req = try std.fmt.allocPrint(
        gpa,
        "{{\"seq\":7,\"type\":\"request\",\"command\":\"stackTrace\",\"arguments\":{{\"threadId\":{d}}}}}",
        .{parked_tid},
    );
    defer gpa.free(stack_parked_req);
    const scopes_parked_req = try std.fmt.allocPrint(
        gpa,
        "{{\"seq\":8,\"type\":\"request\",\"command\":\"scopes\",\"arguments\":{{\"frameId\":{d}}}}}",
        .{parked_frame0},
    );
    defer gpa.free(scopes_parked_req);
    const vars_parked_req = try std.fmt.allocPrint(
        gpa,
        "{{\"seq\":9,\"type\":\"request\",\"command\":\"variables\",\"arguments\":{{\"variablesReference\":{d}}}}}",
        .{parked_fiber_ref},
    );
    defer gpa.free(vars_parked_req);

    const requests = [_][]const u8{
        "{\"seq\":1,\"type\":\"request\",\"command\":\"initialize\"}",
        launch_req,
        bp_req,
        "{\"seq\":4,\"type\":\"request\",\"command\":\"configurationDone\"}",
        "{\"seq\":5,\"type\":\"request\",\"command\":\"threads\"}",
        stack_active_req,
        stack_parked_req,
        scopes_parked_req,
        vars_parked_req,
        "{\"seq\":10,\"type\":\"request\",\"command\":\"continue\",\"arguments\":{\"threadId\":1}}",
        "{\"seq\":11,\"type\":\"request\",\"command\":\"disconnect\"}",
    };
    for (requests) |r| try proto.writeMessage(&req_stream.writer, r);

    var backend = LinuxX86PtraceBackend.init(gpa, io, null);
    defer backend.deinit();
    var session = proto.DapSession.init();
    var reader: Io.Reader = .fixed(req_stream.written());
    var out_stream: Io.Writer.Allocating = .init(gpa);
    defer out_stream.deinit();

    try session.serve(gpa, &backend, &reader, &out_stream.writer);

    var out_reader: Io.Reader = .fixed(out_stream.written());
    var saw_root_await_thread = false;
    var saw_parked_timer_thread = false;
    var saw_active_running_thread = false;
    var thread_count: usize = 0;
    var saw_active_worker_frame = false;
    var saw_parked_helper_frame = false;
    var saw_parked_worker_frame = false;
    var saw_spawn_site_frame = false;
    var saw_fiber_inspector_scope = false;
    var saw_state_waiting_timer = false;
    var saw_wait_reason_timer_ns = false;
    var saw_spawn_location = false;
    var saw_exited_zero = false;

    while (try proto.readMessage(gpa, &out_reader)) |msg_val| {
        var msg = msg_val;
        defer msg.deinit(gpa);
        var parsed = try std.json.parseFromSlice(std.json.Value, gpa, msg.constSlice(), .{});
        defer parsed.deinit();
        const obj = parsed.value.object;
        const msg_type = obj.get("type").?.string;

        if (mem.eql(u8, msg_type, "event")) {
            if (mem.eql(u8, obj.get("event").?.string, "exited")) {
                if (obj.get("body").?.object.get("exitCode").?.integer == 0) saw_exited_zero = true;
            }
        } else if (mem.eql(u8, msg_type, "response")) {
            try std.testing.expect(obj.get("success").?.bool);
            const req_seq = obj.get("request_seq").?.integer;
            const cmd = obj.get("command").?.string;

            if (mem.eql(u8, cmd, "threads") and req_seq == 5) {
                const threads = obj.get("body").?.object.get("threads").?.array.items;
                thread_count = threads.len;
                for (threads) |t| {
                    const name = t.object.get("name").?.string;
                    if (mem.indexOf(u8, name, "Fiber #0") != null and mem.indexOf(u8, name, "waiting_await") != null) {
                        saw_root_await_thread = true;
                    }
                    if (mem.indexOf(u8, name, "Fiber #1") != null and mem.indexOf(u8, name, "sleeper") != null and mem.indexOf(u8, name, "waiting_timer") != null) {
                        saw_parked_timer_thread = true;
                    }
                    if (mem.indexOf(u8, name, "Fiber #2") != null and mem.indexOf(u8, name, "running") != null) {
                        saw_active_running_thread = true;
                    }
                }
            } else if (mem.eql(u8, cmd, "stackTrace") and req_seq == 6) {
                for (obj.get("body").?.object.get("stackFrames").?.array.items) |f| {
                    if (mem.indexOf(u8, f.object.get("name").?.string, "activeBreakWorker") != null) {
                        saw_active_worker_frame = true;
                    }
                }
            } else if (mem.eql(u8, cmd, "stackTrace") and req_seq == 7) {
                for (obj.get("body").?.object.get("stackFrames").?.array.items) |f| {
                    const fname = f.object.get("name").?.string;
                    if (mem.indexOf(u8, fname, "helperBeforeSleep") != null) saw_parked_helper_frame = true;
                    if (mem.indexOf(u8, fname, "parkedSleepWorker") != null) saw_parked_worker_frame = true;
                    if (mem.eql(u8, fname, "<fiber spawn site>")) saw_spawn_site_frame = true;
                }
            } else if (mem.eql(u8, cmd, "scopes") and req_seq == 8) {
                for (obj.get("body").?.object.get("scopes").?.array.items) |sc| {
                    if (mem.eql(u8, sc.object.get("name").?.string, "Fiber Inspector")) {
                        saw_fiber_inspector_scope = true;
                    }
                }
            } else if (mem.eql(u8, cmd, "variables") and req_seq == 9) {
                for (obj.get("body").?.object.get("variables").?.array.items) |v| {
                    const vname = v.object.get("name").?.string;
                    const vval = v.object.get("value").?.string;
                    if (mem.eql(u8, vname, "state") and mem.eql(u8, vval, "waiting_timer")) saw_state_waiting_timer = true;
                    if (mem.eql(u8, vname, "wait_reason") and mem.eql(u8, vval, "timer_ns")) saw_wait_reason_timer_ns = true;
                    if (mem.eql(u8, vname, "spawn_location") and mem.eql(u8, vval, "fiber_target.zest:23")) saw_spawn_location = true;
                }
            }
        }
    }

    // Assert exact fiber count (main OS thread + 3 fibers = 4 threads), wait states,
    // symbolicated active & parked stack unwinding, spawn site, and Fiber Inspector fields!
    try std.testing.expectEqual(@as(usize, 4), thread_count);
    try std.testing.expect(saw_root_await_thread);
    try std.testing.expect(saw_parked_timer_thread);
    try std.testing.expect(saw_active_running_thread);
    try std.testing.expect(saw_active_worker_frame);
    try std.testing.expect(saw_parked_helper_frame);
    try std.testing.expect(saw_parked_worker_frame);
    try std.testing.expect(saw_spawn_site_frame);
    try std.testing.expect(saw_fiber_inspector_scope);
    try std.testing.expect(saw_state_waiting_timer);
    try std.testing.expect(saw_wait_reason_timer_ns);
    try std.testing.expect(saw_spawn_location);
    try std.testing.expect(saw_exited_zero);
}

test "live Linux x86_64 ptrace DAP conditional breakpoints and logpoints" {
    if (comptime !is_linux_x86_64) return error.SkipZigTest;

    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var tc = (try resolveTestToolchain(gpa, io)) orelse return error.SkipZigTest;
    defer tc.deinit(gpa);

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    var dir_buf: [std.fs.max_path_bytes]u8 = undefined;
    const abs_dir = dir_buf[0..try tmp.dir.realPath(io, &dir_buf)];

    const src_path = try std.fmt.allocPrint(gpa, "{s}/cond_target.zest", .{abs_dir});
    defer gpa.free(src_path);
    const bin_path = try std.fmt.allocPrint(gpa, "{s}/cond_target", .{abs_dir});
    defer gpa.free(bin_path);
    const zig_cache = try std.fmt.allocPrint(gpa, "{s}/zig-cache", .{abs_dir});
    defer gpa.free(zig_cache);

    // Line numbers:
    // 1: noinline fn stepLoop(i: i64) i64 {
    // 2:     const doubled: i64 = i * 2;
    // 3:     const out: i64 = doubled + 1;
    // 4:     return out;
    // 5: }
    // 6:
    // 7: pub fn main() !void {
    // 8:     var total: i64 = 0;
    // 9:     var n: i64 = 0;
    // 10:    while (n < 5) : (n += 1) {
    // 11:        total += stepLoop(n);
    // 12:    }
    // 13:    if (total != 25) return error.BadLoop;
    // 14: }
    const cond_source =
        \\noinline fn stepLoop(i: i64) i64 {
        \\    const doubled: i64 = i * 2;
        \\    const out: i64 = doubled + 1;
        \\    return out;
        \\}
        \\
        \\pub fn main() !void {
        \\    var total: i64 = 0;
        \\    var n: i64 = 0;
        \\    while (n < 5) : (n += 1) {
        \\        total += stepLoop(n);
        \\    }
        \\    if (total != 25) return error.BadLoop;
        \\}
        \\
    ;
    try tmp.dir.writeFile(io, .{ .sub_path = "cond_target.zest", .data = cond_source });
    try compileTestTarget(gpa, io, &tc, zig_cache, bin_path, src_path);

    var req_stream: Io.Writer.Allocating = .init(gpa);
    defer req_stream.deinit();

    const launch_req = try std.fmt.allocPrint(
        gpa,
        "{{\"seq\":2,\"type\":\"request\",\"command\":\"launch\",\"arguments\":{{\"program\":\"{s}\"}}}}",
        .{bin_path},
    );
    defer gpa.free(launch_req);
    // Line 3: logpoint `doubled={doubled}` (auto-resumes on every iteration without stopping).
    // Line 4: conditional breakpoint `i == 3` (skips i=0,1,2 and pauses ONLY on i=3!).
    const bp_req = try std.fmt.allocPrint(
        gpa,
        "{{\"seq\":3,\"type\":\"request\",\"command\":\"setBreakpoints\",\"arguments\":{{\"source\":{{\"path\":\"{s}\"}},\"breakpoints\":[{{\"line\":3,\"logMessage\":\"log-doubled={{doubled}}\"}},{{\"line\":4,\"condition\":\"i == 3\"}}]}}}}",
        .{src_path},
    );
    defer gpa.free(bp_req);

    const requests = [_][]const u8{
        "{\"seq\":1,\"type\":\"request\",\"command\":\"initialize\"}",
        launch_req,
        bp_req,
        "{\"seq\":4,\"type\":\"request\",\"command\":\"configurationDone\"}",
        "{\"seq\":5,\"type\":\"request\",\"command\":\"variables\",\"arguments\":{\"variablesReference\":1}}",
        "{\"seq\":6,\"type\":\"request\",\"command\":\"continue\",\"arguments\":{\"threadId\":1}}",
        "{\"seq\":7,\"type\":\"request\",\"command\":\"disconnect\"}",
    };
    for (requests) |r| try proto.writeMessage(&req_stream.writer, r);

    var backend = LinuxX86PtraceBackend.init(gpa, io, null);
    defer backend.deinit();
    var session = proto.DapSession.init();
    var reader: Io.Reader = .fixed(req_stream.written());
    var out_stream: Io.Writer.Allocating = .init(gpa);
    defer out_stream.deinit();

    try session.serve(gpa, &backend, &reader, &out_stream.writer);

    var out_reader: Io.Reader = .fixed(out_stream.written());
    var stop_count: usize = 0;
    var saw_i_eq_3 = false;
    var saw_log_0 = false;
    var saw_log_6 = false;
    var saw_log_8 = false;
    var saw_exited_zero = false;

    while (try proto.readMessage(gpa, &out_reader)) |msg_val| {
        var msg = msg_val;
        defer msg.deinit(gpa);
        var parsed = try std.json.parseFromSlice(std.json.Value, gpa, msg.constSlice(), .{});
        defer parsed.deinit();
        const obj = parsed.value.object;
        const msg_type = obj.get("type").?.string;

        if (mem.eql(u8, msg_type, "event")) {
            const ev = obj.get("event").?.string;
            if (mem.eql(u8, ev, "stopped")) {
                stop_count += 1;
            } else if (mem.eql(u8, ev, "output")) {
                const txt = obj.get("body").?.object.get("output").?.string;
                if (mem.indexOf(u8, txt, "log-doubled=0") != null) saw_log_0 = true;
                if (mem.indexOf(u8, txt, "log-doubled=6") != null) saw_log_6 = true;
                if (mem.indexOf(u8, txt, "log-doubled=8") != null) saw_log_8 = true;
            } else if (mem.eql(u8, ev, "exited")) {
                if (obj.get("body").?.object.get("exitCode").?.integer == 0) saw_exited_zero = true;
            }
        } else if (mem.eql(u8, msg_type, "response")) {
            try std.testing.expect(obj.get("success").?.bool);
            if (obj.get("request_seq").?.integer == 5) {
                for (obj.get("body").?.object.get("variables").?.array.items) |v| {
                    if (mem.eql(u8, v.object.get("name").?.string, "i") and
                        mem.eql(u8, v.object.get("value").?.string, "3"))
                    {
                        saw_i_eq_3 = true;
                    }
                }
            }
        }
    }

    // Exactly ONE breakpoint stop (at i==3), while logpoints fired for all iterations 0..4!
    try std.testing.expectEqual(@as(usize, 1), stop_count);
    try std.testing.expect(saw_i_eq_3);
    try std.testing.expect(saw_log_0);
    try std.testing.expect(saw_log_6);
    try std.testing.expect(saw_log_8);
    try std.testing.expect(saw_exited_zero);
}

test "live Linux x86_64 ptrace DAP auto-breaks on @panic / SIGABRT with reason exception" {
    if (comptime !is_linux_x86_64) return error.SkipZigTest;

    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var tc = (try resolveTestToolchain(gpa, io)) orelse return error.SkipZigTest;
    defer tc.deinit(gpa);

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    var dir_buf: [std.fs.max_path_bytes]u8 = undefined;
    const abs_dir = dir_buf[0..try tmp.dir.realPath(io, &dir_buf)];

    const src_path = try std.fmt.allocPrint(gpa, "{s}/panic_target.zest", .{abs_dir});
    defer gpa.free(src_path);
    const bin_path = try std.fmt.allocPrint(gpa, "{s}/panic_target", .{abs_dir});
    defer gpa.free(bin_path);
    const zig_cache = try std.fmt.allocPrint(gpa, "{s}/zig-cache", .{abs_dir});
    defer gpa.free(zig_cache);

    const panic_source =
        \\noinline fn triggerPanic() noreturn {
        \\    @panic("dap exception stop test");
        \\}
        \\
        \\pub fn main() void {
        \\    triggerPanic();
        \\}
        \\
    ;
    try tmp.dir.writeFile(io, .{ .sub_path = "panic_target.zest", .data = panic_source });
    try compileTestTarget(gpa, io, &tc, zig_cache, bin_path, src_path);

    var req_stream: Io.Writer.Allocating = .init(gpa);
    defer req_stream.deinit();

    const launch_req = try std.fmt.allocPrint(
        gpa,
        "{{\"seq\":2,\"type\":\"request\",\"command\":\"launch\",\"arguments\":{{\"program\":\"{s}\"}}}}",
        .{bin_path},
    );
    defer gpa.free(launch_req);

    const requests = [_][]const u8{
        "{\"seq\":1,\"type\":\"request\",\"command\":\"initialize\"}",
        launch_req,
        "{\"seq\":3,\"type\":\"request\",\"command\":\"configurationDone\"}",
        "{\"seq\":4,\"type\":\"request\",\"command\":\"stackTrace\",\"arguments\":{\"threadId\":1}}",
        "{\"seq\":5,\"type\":\"request\",\"command\":\"terminate\"}",
        "{\"seq\":6,\"type\":\"request\",\"command\":\"disconnect\"}",
    };
    for (requests) |r| try proto.writeMessage(&req_stream.writer, r);

    var backend = LinuxX86PtraceBackend.init(gpa, io, null);
    defer backend.deinit();
    var session = proto.DapSession.init();
    var reader: Io.Reader = .fixed(req_stream.written());
    var out_stream: Io.Writer.Allocating = .init(gpa);
    defer out_stream.deinit();

    try session.serve(gpa, &backend, &reader, &out_stream.writer);

    var out_reader: Io.Reader = .fixed(out_stream.written());
    var saw_exception_stop = false;
    var saw_panic_desc = false;
    var saw_stack_frames = false;

    while (try proto.readMessage(gpa, &out_reader)) |msg_val| {
        var msg = msg_val;
        defer msg.deinit(gpa);
        var parsed = try std.json.parseFromSlice(std.json.Value, gpa, msg.constSlice(), .{});
        defer parsed.deinit();
        const obj = parsed.value.object;
        const msg_type = obj.get("type").?.string;

        if (mem.eql(u8, msg_type, "event") and mem.eql(u8, obj.get("event").?.string, "stopped")) {
            const body = obj.get("body").?.object;
            if (mem.eql(u8, body.get("reason").?.string, "exception")) {
                saw_exception_stop = true;
            }
            if (body.get("description")) |desc_val| {
                const d = desc_val.string;
                if (mem.indexOf(u8, d, "panic") != null or mem.indexOf(u8, d, "ABRT") != null) {
                    saw_panic_desc = true;
                }
            }
        } else if (mem.eql(u8, msg_type, "response") and obj.get("request_seq").?.integer == 4) {
            const frames = obj.get("body").?.object.get("stackFrames").?.array.items;
            if (frames.len >= 1) saw_stack_frames = true;
        }
    }

    try std.testing.expect(saw_exception_stop);
    try std.testing.expect(saw_panic_desc);
    try std.testing.expect(saw_stack_frames);
}

test "live Linux x86_64 ptrace DAP invalidates frame cache across resume so conditional bp/logpoint in another function reads fresh locals" {
    if (comptime !is_linux_x86_64) return error.SkipZigTest;

    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var tc = (try resolveTestToolchain(gpa, io)) orelse return error.SkipZigTest;
    defer tc.deinit(gpa);

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    var dir_buf: [std.fs.max_path_bytes]u8 = undefined;
    const abs_dir = dir_buf[0..try tmp.dir.realPath(io, &dir_buf)];

    const src_path = try std.fmt.allocPrint(gpa, "{s}/stale_frame_target.zest", .{abs_dir});
    defer gpa.free(src_path);
    const bin_path = try std.fmt.allocPrint(gpa, "{s}/stale_frame_target", .{abs_dir});
    defer gpa.free(bin_path);
    const zig_cache = try std.fmt.allocPrint(gpa, "{s}/zig-cache", .{abs_dir});
    defer gpa.free(zig_cache);

    // Line numbers:
    // 1: noinline fn firstStop(a: i64) i64 {
    // 2:     const x: i64 = a + 1;
    // 3:     return x;
    // 4: }
    // 5:
    // 6: noinline fn secondStop(val: i64) i64 {
    // 7:     const out: i64 = val * 2;
    // 8:     return out;
    // 9: }
    // 10:
    // 11: pub fn main() !void {
    // 12:     const r1 = firstStop(10);
    // 13:     const r2 = secondStop(50);
    // 14:     const r3 = secondStop(99);
    // 15:     if (r1 + r2 + r3 != 309) return error.BadSum;
    // 16: }
    const target_source =
        \\noinline fn firstStop(a: i64) i64 {
        \\    const x: i64 = a + 1;
        \\    return x;
        \\}
        \\
        \\noinline fn secondStop(val: i64) i64 {
        \\    const out: i64 = val * 2;
        \\    return out;
        \\}
        \\
        \\pub fn main() !void {
        \\    const r1 = firstStop(10);
        \\    const r2 = secondStop(50);
        \\    const r3 = secondStop(99);
        \\    if (r1 + r2 + r3 != 309) return error.BadSum;
        \\}
        \\
    ;
    try tmp.dir.writeFile(io, .{ .sub_path = "stale_frame_target.zest", .data = target_source });
    try compileTestTarget(gpa, io, &tc, zig_cache, bin_path, src_path);

    var req_stream: Io.Writer.Allocating = .init(gpa);
    defer req_stream.deinit();

    const launch_req = try std.fmt.allocPrint(
        gpa,
        "{{\"seq\":2,\"type\":\"request\",\"command\":\"launch\",\"arguments\":{{\"program\":\"{s}\"}}}}",
        .{bin_path},
    );
    defer gpa.free(launch_req);
    // Stop #1 at line 3 (`firstStop`), call `stackTrace` (populates frame cache!), then continue
    // into `secondStop` with logpoint on line 7 (`seen={val}`) and conditional bp on line 8 (`val == 99`)!
    const bp_req = try std.fmt.allocPrint(
        gpa,
        "{{\"seq\":3,\"type\":\"request\",\"command\":\"setBreakpoints\",\"arguments\":{{\"source\":{{\"path\":\"{s}\"}},\"breakpoints\":[{{\"line\":3}},{{\"line\":7,\"logMessage\":\"seen={{val}}\"}},{{\"line\":8,\"condition\":\"val == 99\"}}]}}}}",
        .{src_path},
    );
    defer gpa.free(bp_req);

    const requests = [_][]const u8{
        "{\"seq\":1,\"type\":\"request\",\"command\":\"initialize\"}",
        launch_req,
        bp_req,
        "{\"seq\":4,\"type\":\"request\",\"command\":\"configurationDone\"}",
        "{\"seq\":5,\"type\":\"request\",\"command\":\"stackTrace\",\"arguments\":{\"threadId\":1}}",
        "{\"seq\":6,\"type\":\"request\",\"command\":\"continue\",\"arguments\":{\"threadId\":1}}",
        "{\"seq\":7,\"type\":\"request\",\"command\":\"variables\",\"arguments\":{\"variablesReference\":1}}",
        "{\"seq\":8,\"type\":\"request\",\"command\":\"continue\",\"arguments\":{\"threadId\":1}}",
        "{\"seq\":9,\"type\":\"request\",\"command\":\"disconnect\"}",
    };
    for (requests) |r| try proto.writeMessage(&req_stream.writer, r);

    var backend = LinuxX86PtraceBackend.init(gpa, io, null);
    defer backend.deinit();
    var session = proto.DapSession.init();
    var reader: Io.Reader = .fixed(req_stream.written());
    var out_stream: Io.Writer.Allocating = .init(gpa);
    defer out_stream.deinit();

    try session.serve(gpa, &backend, &reader, &out_stream.writer);

    var out_reader: Io.Reader = .fixed(out_stream.written());
    var stop_count: usize = 0;
    var saw_seen_50 = false;
    var saw_seen_99 = false;
    var saw_val_99_at_stop2 = false;
    var saw_exited_zero = false;

    while (try proto.readMessage(gpa, &out_reader)) |msg_val| {
        var msg = msg_val;
        defer msg.deinit(gpa);
        var parsed = try std.json.parseFromSlice(std.json.Value, gpa, msg.constSlice(), .{});
        defer parsed.deinit();
        const obj = parsed.value.object;
        const msg_type = obj.get("type").?.string;

        if (mem.eql(u8, msg_type, "event")) {
            const ev = obj.get("event").?.string;
            if (mem.eql(u8, ev, "stopped")) {
                stop_count += 1;
            } else if (mem.eql(u8, ev, "output")) {
                const txt = obj.get("body").?.object.get("output").?.string;
                if (mem.indexOf(u8, txt, "seen=50") != null) saw_seen_50 = true;
                if (mem.indexOf(u8, txt, "seen=99") != null) saw_seen_99 = true;
            } else if (mem.eql(u8, ev, "exited")) {
                if (obj.get("body").?.object.get("exitCode").?.integer == 0) saw_exited_zero = true;
            }
        } else if (mem.eql(u8, msg_type, "response") and obj.get("request_seq").?.integer == 7) {
            for (obj.get("body").?.object.get("variables").?.array.items) |v| {
                if (mem.eql(u8, v.object.get("name").?.string, "val") and
                    mem.eql(u8, v.object.get("value").?.string, "99"))
                {
                    saw_val_99_at_stop2 = true;
                }
            }
        }
    }

    // Must stop twice (firstStop, then secondStop with val==99, skipping val==50!),
    // with both logpoints seeing fresh `secondStop` locals after `stackTrace` at Stop #1!
    try std.testing.expectEqual(@as(usize, 2), stop_count);
    try std.testing.expect(saw_seen_50);
    try std.testing.expect(saw_seen_99);
    try std.testing.expect(saw_val_99_at_stop2);
    try std.testing.expect(saw_exited_zero);
}
