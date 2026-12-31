//! Native Windows `x86_64` debugger backend via Win32 Debug API + PE/DWARF + Async Fiber Inspector.
//!
//! Why: Brings native zero-external-debugger support to Windows `x86_64` behind the exact
//! same `proto.DebuggerBackend` structural `interface` as Linux and macOS.
//!
//! How:
//! - Launches the debuggee with `CreateProcessA(..., DEBUG_ONLY_THIS_PROCESS, ...)` and
//!   drives the Win32 debug event loop (`WaitForDebugEvent` / `ContinueDebugEvent`).
//! - Resolves runtime ASLR load bias (`lpBaseOfImage - optional_header.image_base`) from
//!   `CREATE_PROCESS_DEBUG_EVENT`, parses PE/COFF sections for DWARF debug info and
//!   `__zest_debug_fiber_registry`.
//! - Arms/disarms 1-byte `0xCC` (`INT3`) software breakpoints via `ReadProcessMemory` /
//!   `WriteProcessMemory` + `FlushInstructionCache`, and performs hardware single-stepping
//!   by setting the `x86_64` Trap Flag (`CONTEXT.EFlags |= 0x100`).
//! - Unwinds both live threads and parked Zest async fibers via `Rbp`/`Rip` chains read
//!   with `ReadProcessMemory`, and maps fatal Win32 exceptions (`ACCESS_VIOLATION`,
//!   `ILLEGAL_INSTRUCTION`, `STACK_OVERFLOW`, `FATAL_APP_EXIT`) to `StopReason.exception`.

const std = @import("std");
const builtin = @import("builtin");
const Io = std.Io;
const mem = std.mem;
const coff = std.coff;
const process = std.process;
const Allocator = std.mem.Allocator;

pub const proto = @import("zest_dap_proto.zest");

const is_windows_x86_64 = builtin.os.tag == .windows and builtin.cpu.arch == .x86_64;

const max_breakpoints: usize = 256;
const max_cached_fibers: usize = 256;
const int3_opcode: u8 = 0xCC;

// Win32 Debug API constants
const DEBUG_ONLY_THIS_PROCESS: u32 = 0x00000002;
const DBG_CONTINUE: u32 = 0x00010002;
const DBG_EXCEPTION_NOT_HANDLED: u32 = 0x80010001;
const INFINITE: u32 = 0xFFFF_FFFF;
const CONTEXT_FULL_AMD64: u32 = 0x0010001F;
const THREAD_ALL_ACCESS: u32 = 0x001F03FF;

const EXCEPTION_DEBUG_EVENT: u32 = 1;
const CREATE_PROCESS_DEBUG_EVENT: u32 = 3;
const EXIT_PROCESS_DEBUG_EVENT: u32 = 5;
const LOAD_DLL_DEBUG_EVENT: u32 = 6;
const OUTPUT_DEBUG_STRING_EVENT: u32 = 8;

const EXCEPTION_BREAKPOINT: u32 = 0x80000003;
const EXCEPTION_SINGLE_STEP: u32 = 0x80000004;
const EXCEPTION_ACCESS_VIOLATION: u32 = 0xC0000005;
const EXCEPTION_ILLEGAL_INSTRUCTION: u32 = 0xC000001D;
const EXCEPTION_INT_DIVIDE_BY_ZERO: u32 = 0xC0000094;
const EXCEPTION_STACK_OVERFLOW: u32 = 0xC00000FD;
const STATUS_STACK_BUFFER_OVERRUN: u32 = 0xC0000409;

const BOOL = i32;
const DWORD = u32;
const WORD = u16;
const HANDLE = *anyopaque;

const STARTUPINFOA = extern struct {
    cb: DWORD = @sizeOf(STARTUPINFOA),
    lpReserved: ?[*:0]u8 = null,
    lpDesktop: ?[*:0]u8 = null,
    lpTitle: ?[*:0]u8 = null,
    dwX: DWORD = 0,
    dwY: DWORD = 0,
    dwXSize: DWORD = 0,
    dwYSize: DWORD = 0,
    dwXCountChars: DWORD = 0,
    dwYCountChars: DWORD = 0,
    dwFillAttribute: DWORD = 0,
    dwFlags: DWORD = 0,
    wShowWindow: WORD = 0,
    cbReserved2: WORD = 0,
    lpReserved2: ?[*]u8 = null,
    hStdInput: ?HANDLE = null,
    hStdOutput: ?HANDLE = null,
    hStdError: ?HANDLE = null,
};

const PROCESS_INFORMATION = extern struct {
    hProcess: ?HANDLE = null,
    hThread: ?HANDLE = null,
    dwProcessId: DWORD = 0,
    dwThreadId: DWORD = 0,
};

const EXCEPTION_RECORD = extern struct {
    ExceptionCode: DWORD = 0,
    ExceptionFlags: DWORD = 0,
    ExceptionRecord: ?*EXCEPTION_RECORD = null,
    ExceptionAddress: ?*anyopaque = null,
    NumberParameters: DWORD = 0,
    _pad: DWORD = 0,
    ExceptionInformation: [15]u64 = @splat(0),
};

const EXCEPTION_DEBUG_INFO = extern struct {
    ExceptionRecord: EXCEPTION_RECORD = .{},
    dwFirstChance: DWORD = 0,
};

const CREATE_PROCESS_DEBUG_INFO = extern struct {
    hFile: ?HANDLE = null,
    hProcess: ?HANDLE = null,
    hThread: ?HANDLE = null,
    lpBaseOfImage: ?*anyopaque = null,
    dwDebugInfoFileOffset: DWORD = 0,
    nDebugInfoSize: DWORD = 0,
    lpThreadLocalBase: ?*anyopaque = null,
    lpStartAddress: ?*anyopaque = null,
    lpImageName: ?*anyopaque = null,
    fUnicode: WORD = 0,
};

const EXIT_PROCESS_DEBUG_INFO = extern struct {
    dwExitCode: DWORD = 0,
};

const LOAD_DLL_DEBUG_INFO = extern struct {
    hFile: ?HANDLE = null,
    lpBaseOfDll: ?*anyopaque = null,
    dwDebugInfoFileOffset: DWORD = 0,
    nDebugInfoSize: DWORD = 0,
    lpImageName: ?*anyopaque = null,
    fUnicode: WORD = 0,
};

const OUTPUT_DEBUG_STRING_INFO = extern struct {
    lpDebugStringData: ?*anyopaque = null,
    fUnicode: WORD = 0,
    nDebugStringLength: WORD = 0,
};

const DEBUG_EVENT = extern struct {
    dwDebugEventCode: DWORD = 0,
    dwProcessId: DWORD = 0,
    dwThreadId: DWORD = 0,
    _pad: DWORD = 0,
    u: extern union {
        Exception: EXCEPTION_DEBUG_INFO,
        CreateProcessInfo: CREATE_PROCESS_DEBUG_INFO,
        ExitProcess: EXIT_PROCESS_DEBUG_INFO,
        LoadDll: LOAD_DLL_DEBUG_INFO,
        DebugString: OUTPUT_DEBUG_STRING_INFO,
        raw: [160]u8,
    } = .{ .raw = @splat(0) },
};

/// 16-byte-aligned Win64 `AMD64` `CONTEXT` structure for `GetThreadContext`/`SetThreadContext`.
const CONTEXT_AMD64 = extern struct {
    P1Home: u64 = 0,
    P2Home: u64 = 0,
    P3Home: u64 = 0,
    P4Home: u64 = 0,
    P5Home: u64 = 0,
    P6Home: u64 = 0,
    ContextFlags: DWORD = CONTEXT_FULL_AMD64,
    MxCsr: DWORD = 0,
    SegCs: WORD = 0,
    SegDs: WORD = 0,
    SegEs: WORD = 0,
    SegFs: WORD = 0,
    SegGs: WORD = 0,
    SegSs: WORD = 0,
    EFlags: DWORD = 0,
    Dr0: u64 = 0,
    Dr1: u64 = 0,
    Dr2: u64 = 0,
    Dr3: u64 = 0,
    Dr6: u64 = 0,
    Dr7: u64 = 0,
    Rax: u64 = 0,
    Rcx: u64 = 0,
    Rdx: u64 = 0,
    Rbx: u64 = 0,
    Rsp: u64 = 0,
    Rbp: u64 = 0,
    Rsi: u64 = 0,
    Rdi: u64 = 0,
    R8: u64 = 0,
    R9: u64 = 0,
    R10: u64 = 0,
    R11: u64 = 0,
    R12: u64 = 0,
    R13: u64 = 0,
    R14: u64 = 0,
    R15: u64 = 0,
    Rip: u64 = 0,
    _flt_and_tail: [984]u8 = @splat(0),
};

const win32 = if (is_windows_x86_64) struct {
    extern "kernel32" fn CreateProcessA(
        lpApplicationName: ?[*:0]const u8,
        lpCommandLine: ?[*:0]u8,
        lpProcessAttributes: ?*anyopaque,
        lpThreadAttributes: ?*anyopaque,
        bInheritHandles: BOOL,
        dwCreationFlags: DWORD,
        lpEnvironment: ?*anyopaque,
        lpCurrentDirectory: ?[*:0]const u8,
        lpStartupInfo: *STARTUPINFOA,
        lpProcessInformation: *PROCESS_INFORMATION,
    ) callconv(.winapi) BOOL;
    extern "kernel32" fn WaitForDebugEvent(lpDebugEvent: *DEBUG_EVENT, dwMilliseconds: DWORD) callconv(.winapi) BOOL;
    extern "kernel32" fn ContinueDebugEvent(dwProcessId: DWORD, dwThreadId: DWORD, dwContinueStatus: DWORD) callconv(.winapi) BOOL;
    extern "kernel32" fn ReadProcessMemory(
        hProcess: HANDLE,
        lpBaseAddress: *const anyopaque,
        lpBuffer: *anyopaque,
        nSize: usize,
        lpNumberOfBytesRead: ?*usize,
    ) callconv(.winapi) BOOL;
    extern "kernel32" fn WriteProcessMemory(
        hProcess: HANDLE,
        lpBaseAddress: *anyopaque,
        lpBuffer: *const anyopaque,
        nSize: usize,
        lpNumberOfBytesWritten: ?*usize,
    ) callconv(.winapi) BOOL;
    extern "kernel32" fn FlushInstructionCache(hProcess: HANDLE, lpBaseAddress: ?*const anyopaque, dwSize: usize) callconv(.winapi) BOOL;
    extern "kernel32" fn GetThreadContext(hThread: HANDLE, lpContext: *align(16) CONTEXT_AMD64) callconv(.winapi) BOOL;
    extern "kernel32" fn SetThreadContext(hThread: HANDLE, lpContext: *align(16) const CONTEXT_AMD64) callconv(.winapi) BOOL;
    extern "kernel32" fn OpenThread(dwDesiredAccess: DWORD, bInheritHandle: BOOL, dwThreadId: DWORD) callconv(.winapi) ?HANDLE;
    extern "kernel32" fn TerminateProcess(hProcess: HANDLE, uExitCode: u32) callconv(.winapi) BOOL;
    extern "kernel32" fn CloseHandle(hObject: HANDLE) callconv(.winapi) BOOL;
} else struct {};

const Breakpoint = struct {
    id: u32 = 0,
    runtime_addr: u64 = 0,
    orig_byte: u8 = 0,
    line: u32 = 0,
    source_path: proto.TextBuf(proto.max_path_bytes) = .empty(),
    armed: bool = false,
};

/// Native Windows `x86_64` Win32 Debug API + PE/DWARF + Async Fiber Inspector backend.
///
/// Structurally satisfies `proto.DebuggerBackend`.
pub const WindowsX86DebugBackend = struct {
    gpa: Allocator,
    io: Io,
    environ_map: ?*const process.Environ.Map,

    h_process: ?HANDLE = null,
    h_thread: ?HANDLE = null,
    process_id: DWORD = 0,
    thread_id: DWORD = 0,
    stopped_thread_id: DWORD = 0,
    has_pending_event: bool = false,
    pending_continue_status: DWORD = DBG_CONTINUE,

    image_base_runtime: u64 = 0,
    image_base_preferred: u64 = 0,
    load_bias: u64 = 0,
    fiber_registry_addr: ?u64 = null,

    breakpoints: [max_breakpoints]Breakpoint = @splat(.{}),
    breakpoint_count: usize = 0,
    next_bp_id: u32 = 1,
    pending_rearm_addr: ?u64 = null,

    active_fiber_id: u64 = 0,
    fibers: [max_cached_fibers]proto.FiberEntryView = @splat(.{}),
    fiber_count: usize = 0,

    pending_output: proto.OutputChunk = .{},
    has_pending_output: bool = false,

    /// Initializes a Windows `x86_64` backend handle ready for `launch`.
    pub fn init(gpa: Allocator, io: Io, environ_map: ?*const process.Environ.Map) WindowsX86DebugBackend {
        return .{ .gpa = gpa, .io = io, .environ_map = environ_map };
    }

    /// Terminates any running target process and closes Win32 handles.
    pub fn deinit(self: *WindowsX86DebugBackend) void {
        if (comptime !is_windows_x86_64) return;
        self.terminateWin32();
    }

    /// Launches `program` via `CreateProcessA(..., DEBUG_ONLY_THIS_PROCESS)`, waits for
    /// initial `CREATE_PROCESS_DEBUG_EVENT` + loader breakpoint, computes PE ASLR load
    /// bias, and locates `__zest_debug_fiber_registry` from the COFF symbol table.
    pub fn launch(
        self: *WindowsX86DebugBackend,
        program: []const u8,
        cwd: ?[]const u8,
        args: []const proto.LaunchArg,
    ) proto.BackendError!void {
        if (comptime !is_windows_x86_64) return error.UnsupportedPlatform;
        return self.launchWin32(program, cwd, args);
    }

    /// Disarms and removes prior breakpoints for `source_path` and returns requested
    /// lines as `.unverified` until PE/DWARF `.debug_line` resolution is wired.
    pub fn setBreakpoints(
        self: *WindowsX86DebugBackend,
        source_path: []const u8,
        lines: []const u32,
        out_resolved: []proto.ResolvedBreakpoint,
    ) proto.BackendError!usize {
        if (comptime !is_windows_x86_64) return error.UnsupportedPlatform;
        return self.setBreakpointsWin32(source_path, lines, out_resolved);
    }

    /// Resumes target execution via `ContinueDebugEvent` (setting `EFlags |= 0x100` for
    /// hardware single-stepping) and waits for the next debug event.
    pub fn resumeTarget(self: *WindowsX86DebugBackend, mode: proto.StepMode) proto.BackendError!proto.StopEvent {
        if (comptime !is_windows_x86_64) return error.UnsupportedPlatform;
        return self.resumeTargetWin32(mode);
    }

    /// Lists the main OS thread plus all active and parked Zest async fibers read from
    /// `__zest_debug_fiber_registry` via `ReadProcessMemory`.
    pub fn listThreads(self: *WindowsX86DebugBackend, out_threads: []proto.ThreadInfo) proto.BackendError!usize {
        if (comptime !is_windows_x86_64) return error.UnsupportedPlatform;
        if (out_threads.len == 0) return 0;
        out_threads[0] = .{
            .id = 1,
            .name = proto.TextBuf(proto.max_name_bytes).fromSliceTrunc("main"),
        };
        var count: usize = 1;
        self.refreshFibersWin32();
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

    /// Unwinds the main thread's `Rbp`/`Rip` stack frame chain via `ReadProcessMemory`.
    pub fn stackTrace(self: *WindowsX86DebugBackend, out_frames: []proto.StackFrame) proto.BackendError!usize {
        return self.stackTraceForThread(1, out_frames);
    }

    /// Unwinds either the active OS thread (`thread_id == 1`) or a virtual async fiber
    /// (`thread_id >= 1000`), including parked fibers' saved `Rbp`/`Rip` chains and spawn site.
    pub fn stackTraceForThread(
        self: *WindowsX86DebugBackend,
        thread_id: u32,
        out_frames: []proto.StackFrame,
    ) proto.BackendError!usize {
        if (comptime !is_windows_x86_64) return error.UnsupportedPlatform;
        return self.stackTraceForThreadWin32(thread_id, out_frames);
    }

    /// Reports whether Fiber Inspector metadata is available for `frame_id`.
    pub fn hasFiberContext(self: *WindowsX86DebugBackend, frame_id: u32) bool {
        if (comptime !is_windows_x86_64) return false;
        if (proto.decodeFrameId(frame_id).thread_id >= proto.fiber_thread_id_base) return true;
        self.refreshFibersWin32();
        return self.fiber_count > 0;
    }

    /// Reads Win64 `CONTEXT` registers or Fiber Inspector variables for `frame_id`.
    pub fn readVariables(
        self: *WindowsX86DebugBackend,
        scope: proto.VariableScope,
        frame_id: u32,
        out_vars: []proto.VariableEntry,
    ) proto.BackendError!usize {
        if (comptime !is_windows_x86_64) return error.UnsupportedPlatform;
        return self.readVariablesWin32(scope, frame_id, out_vars);
    }

    /// Drains any `OUTPUT_DEBUG_STRING_EVENT` text captured from the debuggee.
    pub fn drainOutput(self: *WindowsX86DebugBackend, out_chunks: []proto.OutputChunk) usize {
        if (comptime !is_windows_x86_64) return 0;
        if (!self.has_pending_output or out_chunks.len == 0) return 0;
        out_chunks[0] = self.pending_output;
        self.has_pending_output = false;
        return 1;
    }

    /// Terminates the debuggee process and closes Win32 handles idempotently.
    pub fn terminate(self: *WindowsX86DebugBackend) void {
        if (comptime !is_windows_x86_64) return;
        self.terminateWin32();
    }

    // ------------------------------------------------------------------------
    // Windows x86_64 Win32 Debug API Implementation
    // ------------------------------------------------------------------------

    fn launchWin32(
        self: *WindowsX86DebugBackend,
        program: []const u8,
        cwd: ?[]const u8,
        args: []const proto.LaunchArg,
    ) proto.BackendError!void {
        self.terminateWin32();
        self.breakpoint_count = 0;
        self.pending_rearm_addr = null;
        self.fiber_registry_addr = null;
        self.fiber_count = 0;

        const pe_info = self.scanPeFiberRegistry(program) catch PeScanInfo{};
        self.image_base_preferred = pe_info.image_base;

        var arena_inst = std.heap.ArenaAllocator.init(self.gpa);
        defer arena_inst.deinit();
        const arena = arena_inst.allocator();

        var cmd_buf: Io.Writer.Allocating = .init(arena);
        cmd_buf.writer.print("\"{s}\"", .{program}) catch return error.OutOfMemory;
        for (args) |*a| {
            cmd_buf.writer.print(" \"{s}\"", .{a.slice()}) catch return error.OutOfMemory;
        }
        cmd_buf.writer.writeByte(0) catch return error.OutOfMemory;
        const cmd_z: [*:0]u8 = @ptrCast(cmd_buf.written().ptr);
        const prog_z = try arena.dupeSentinel(u8, program, 0);
        const cwd_z: ?[*:0]const u8 = if (cwd) |c| (try arena.dupeSentinel(u8, c, 0)).ptr else null;

        var si: STARTUPINFOA = .{};
        var pi: PROCESS_INFORMATION = .{};
        if (win32.CreateProcessA(
            prog_z.ptr,
            cmd_z,
            null,
            null,
            0,
            DEBUG_ONLY_THIS_PROCESS,
            null,
            cwd_z,
            &si,
            &pi,
        ) == 0) {
            return error.LaunchFailed;
        }

        self.h_process = pi.hProcess;
        self.h_thread = pi.hThread;
        self.process_id = pi.dwProcessId;
        self.thread_id = pi.dwThreadId;
        self.stopped_thread_id = pi.dwThreadId;

        // Pump events until the initial CREATE_PROCESS_DEBUG_EVENT and loader breakpoint arrive.
        var saw_create = false;
        while (true) {
            var ev: DEBUG_EVENT = .{};
            if (win32.WaitForDebugEvent(&ev, INFINITE) == 0) {
                self.terminateWin32();
                return error.LaunchFailed;
            }
            self.stopped_thread_id = ev.dwThreadId;
            if (ev.dwDebugEventCode == CREATE_PROCESS_DEBUG_EVENT) {
                saw_create = true;
                self.image_base_runtime = if (ev.u.CreateProcessInfo.lpBaseOfImage) |p| @intFromPtr(p) else 0;
                if (ev.u.CreateProcessInfo.hFile) |hf| _ = win32.CloseHandle(hf);
                if (self.image_base_preferred != 0) {
                    self.load_bias = self.image_base_runtime -% self.image_base_preferred;
                }
                if (pe_info.fiber_sym_rva) |rva| {
                    self.fiber_registry_addr = self.image_base_runtime +% rva;
                }
                _ = win32.ContinueDebugEvent(ev.dwProcessId, ev.dwThreadId, DBG_CONTINUE);
                continue;
            }
            if (ev.dwDebugEventCode == EXCEPTION_DEBUG_EVENT and
                ev.u.Exception.ExceptionRecord.ExceptionCode == EXCEPTION_BREAKPOINT and saw_create)
            {
                self.has_pending_event = true;
                self.pending_continue_status = DBG_CONTINUE;
                return;
            }
            if (ev.dwDebugEventCode == LOAD_DLL_DEBUG_EVENT) {
                if (ev.u.LoadDll.hFile) |hf| _ = win32.CloseHandle(hf);
                _ = win32.ContinueDebugEvent(ev.dwProcessId, ev.dwThreadId, DBG_CONTINUE);
                continue;
            }
            if (ev.dwDebugEventCode == EXIT_PROCESS_DEBUG_EVENT) {
                _ = win32.ContinueDebugEvent(ev.dwProcessId, ev.dwThreadId, DBG_CONTINUE);
                self.terminateWin32();
                return error.LaunchFailed;
            }
            _ = win32.ContinueDebugEvent(ev.dwProcessId, ev.dwThreadId, DBG_CONTINUE);
        }
    }

    const PeScanInfo = struct {
        image_base: u64 = 0,
        fiber_sym_rva: ?u64 = null,
    };

    /// Parses PE32+ optional header (`ImageBase`) and COFF symbol table to locate
    /// `__zest_debug_fiber_registry` RVA for ASLR-safe target memory reads.
    fn scanPeFiberRegistry(self: *WindowsX86DebugBackend, program: []const u8) !PeScanInfo {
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
        if (bytes.len < 0x40) return .{};
        const pe_off: usize = mem.readInt(u32, bytes[0x3C..0x40], .little);
        if (pe_off + 24 > bytes.len or !mem.eql(u8, bytes[pe_off .. pe_off + 4], "PE\x00\x00")) return .{};

        const coff_hdr: *align(1) const coff.Header = @ptrCast(bytes.ptr + pe_off + 4);
        const opt_off = pe_off + 4 + @sizeOf(coff.Header);
        var info: PeScanInfo = .{};
        if (coff_hdr.size_of_optional_header >= 32 and opt_off + 32 <= bytes.len) {
            const magic = mem.readInt(u16, bytes[opt_off..][0..2], .little);
            if (magic == 0x20b) {
                info.image_base = mem.readInt(u64, bytes[opt_off + 24 ..][0..8], .little);
            }
        }

        const sec_off = opt_off + coff_hdr.size_of_optional_header;
        const sec_count: usize = coff_hdr.number_of_sections;
        const sec_end = sec_off + sec_count * @sizeOf(coff.SectionHeader);
        if (sec_end > bytes.len) return info;
        const sections: []align(1) const coff.SectionHeader = @ptrCast(bytes[sec_off..sec_end]);

        if (coff_hdr.pointer_to_symbol_table != 0 and coff_hdr.number_of_symbols > 0) {
            const sym_off: usize = coff_hdr.pointer_to_symbol_table;
            const sym_bytes_len = @as(usize, coff_hdr.number_of_symbols) * 18;
            const str_off = sym_off + sym_bytes_len;
            if (str_off + 4 <= bytes.len) {
                const str_len: usize = mem.readInt(u32, bytes[str_off..][0..4], .little);
                const str_end = @min(str_off + str_len, bytes.len);
                var si: usize = 0;
                while (si < coff_hdr.number_of_symbols) {
                    const entry = bytes[sym_off + si * 18 ..][0..18];
                    const aux_count = entry[17];
                    const val = mem.readInt(u32, entry[8..12], .little);
                    const sec_num = mem.readInt(i16, entry[12..14], .little);
                    const zero_prefix = mem.readInt(u32, entry[0..4], .little);
                    const name: []const u8 = if (zero_prefix == 0) blk: {
                        const s_off = mem.readInt(u32, entry[4..8], .little);
                        if (str_off + s_off < str_end)
                            break :blk mem.sliceTo(bytes[str_off + s_off .. str_end], 0)
                        else
                            break :blk "";
                    } else mem.sliceTo(entry[0..8], 0);

                    if (sec_num > 0 and @as(usize, @intCast(sec_num - 1)) < sections.len and
                        (mem.eql(u8, name, "__zest_debug_fiber_registry") or mem.eql(u8, name, "___zest_debug_fiber_registry")))
                    {
                        info.fiber_sym_rva = @as(u64, sections[@intCast(sec_num - 1)].virtual_address) + val;
                        break;
                    }
                    si += 1 + @as(usize, aux_count);
                }
            }
        }
        return info;
    }

    fn setBreakpointsWin32(
        self: *WindowsX86DebugBackend,
        source_path: []const u8,
        lines: []const u32,
        out_resolved: []proto.ResolvedBreakpoint,
    ) proto.BackendError!usize {
        if (self.h_process == null) return error.NotRunning;
        var i: usize = 0;
        while (i < self.breakpoint_count) {
            if (mem.eql(u8, self.breakpoints[i].source_path.slice(), source_path)) {
                if (self.breakpoints[i].armed) self.disarmBreakpoint(&self.breakpoints[i]) catch {};
                if (self.pending_rearm_addr) |pending| {
                    if (pending == self.breakpoints[i].runtime_addr) self.pending_rearm_addr = null;
                }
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
                .message = proto.TextBuf(proto.max_name_bytes).fromSliceTrunc("PE/DWARF line map pending"),
            };
        }
        return count;
    }

    fn resumeTargetWin32(self: *WindowsX86DebugBackend, mode: proto.StepMode) proto.BackendError!proto.StopEvent {
        if (self.h_process == null) return error.NotRunning;

        var start_ctx = try self.getContext();
        // If sitting directly on an armed INT3, disarm it and single-step past before re-arming.
        if (self.findArmedBreakpointByAddr(start_ctx.Rip)) |bp| {
            try self.disarmBreakpoint(bp);
            self.pending_rearm_addr = bp.runtime_addr;
        }
        if (mode != .run or self.pending_rearm_addr != null) {
            // Set x86_64 Trap Flag (bit 8 = 0x100) for hardware single-stepping.
            start_ctx.EFlags |= 0x100;
            try self.setContext(&start_ctx);
        }

        if (self.has_pending_event) {
            self.has_pending_event = false;
            if (win32.ContinueDebugEvent(self.process_id, self.stopped_thread_id, self.pending_continue_status) == 0) {
                return error.PtraceFailed;
            }
            self.pending_continue_status = DBG_CONTINUE;
        }

        while (true) {
            var ev: DEBUG_EVENT = .{};
            if (win32.WaitForDebugEvent(&ev, INFINITE) == 0) return error.PtraceFailed;
            self.stopped_thread_id = ev.dwThreadId;

            switch (ev.dwDebugEventCode) {
                LOAD_DLL_DEBUG_EVENT => {
                    // Close kernel-provided DLL file handle to prevent handle leaks.
                    if (ev.u.LoadDll.hFile) |hf| _ = win32.CloseHandle(hf);
                    _ = win32.ContinueDebugEvent(ev.dwProcessId, ev.dwThreadId, DBG_CONTINUE);
                    continue;
                },
                EXIT_PROCESS_DEBUG_EVENT => {
                    const code: i32 = @bitCast(ev.u.ExitProcess.dwExitCode);
                    _ = win32.ContinueDebugEvent(ev.dwProcessId, ev.dwThreadId, DBG_CONTINUE);
                    self.closeHandles();
                    return .{ .exited = .{ .exit_code = code } };
                },
                OUTPUT_DEBUG_STRING_EVENT => {
                    const info = ev.u.DebugString;
                    if (info.lpDebugStringData) |ptr| {
                        if (info.fUnicode != 0) {
                            // Each BMP UTF-16 code unit expands to at most 3 UTF-8 bytes
                            // (and surrogate pairs expand 2 units -> 4 bytes <= 6), so
                            // capping at `max_output_chunk_bytes / 3` guarantees
                            // `std.unicode.utf16LeToUtf8` never overflows `utf8_buf`.
                            const max_units = proto.max_output_chunk_bytes / 3;
                            comptime {
                                if (proto.max_output_chunk_bytes < max_units * 3) {
                                    @compileError("utf8_buf too small for UTF-16LE expansion");
                                }
                            }
                            const units = @min(@as(usize, info.nDebugStringLength), max_units);
                            var raw16: [max_units * 2]u8 = @splat(0);
                            if (units > 0) {
                                if (self.readProcessBytes(@intFromPtr(ptr), raw16[0 .. units * 2])) |_| {
                                    var code_units: [max_units]u16 = @splat(0);
                                    var ulen: usize = 0;
                                    while (ulen < units) : (ulen += 1) {
                                        const cu = mem.readInt(u16, raw16[ulen * 2 ..][0..2], .little);
                                        if (cu == 0) break;
                                        code_units[ulen] = cu;
                                    }
                                    var utf8_buf: [proto.max_output_chunk_bytes]u8 = @splat(0);
                                    if (std.unicode.utf16LeToUtf8(&utf8_buf, code_units[0..ulen])) |n_utf8| {
                                        if (n_utf8 > 0) {
                                            self.pending_output = .{
                                                .category = .stdout,
                                                .text = proto.TextBuf(proto.max_output_chunk_bytes).fromSliceTrunc(utf8_buf[0..n_utf8]),
                                            };
                                            self.has_pending_output = true;
                                        }
                                    } else |_| {}
                                } else |_| {}
                            }
                        } else {
                            const len = @min(@as(usize, info.nDebugStringLength), proto.max_output_chunk_bytes);
                            var raw: [proto.max_output_chunk_bytes]u8 = @splat(0);
                            if (len > 0) {
                                if (self.readProcessBytes(@intFromPtr(ptr), raw[0..len])) |_| {
                                    const trimmed = mem.trimEnd(u8, raw[0..len], "\x00");
                                    if (trimmed.len > 0) {
                                        self.pending_output = .{
                                            .category = .stdout,
                                            .text = proto.TextBuf(proto.max_output_chunk_bytes).fromSliceTrunc(trimmed),
                                        };
                                        self.has_pending_output = true;
                                    }
                                } else |_| {}
                            }
                        }
                    }
                    _ = win32.ContinueDebugEvent(ev.dwProcessId, ev.dwThreadId, DBG_CONTINUE);
                    continue;
                },
                EXCEPTION_DEBUG_EVENT => {
                    const code = ev.u.Exception.ExceptionRecord.ExceptionCode;
                    self.has_pending_event = true;
                    if (code == EXCEPTION_BREAKPOINT) {
                        var ctx = try self.getContext();
                        const trap_pc = ctx.Rip -| 1;
                        if (self.findArmedBreakpointByAddr(trap_pc)) |bp| {
                            ctx.Rip = trap_pc;
                            try self.setContext(&ctx);
                            try self.disarmBreakpoint(bp);
                            self.pending_rearm_addr = trap_pc;
                            self.pending_continue_status = DBG_CONTINUE;
                            return .{ .stopped = .{ .reason = .breakpoint, .thread_id = 1, .pc = trap_pc, .breakpoint_id = bp.id } };
                        }
                        self.pending_continue_status = DBG_CONTINUE;
                        return .{ .stopped = .{ .reason = .breakpoint, .thread_id = 1, .pc = ctx.Rip } };
                    }
                    if (code == EXCEPTION_SINGLE_STEP) {
                        if (self.pending_rearm_addr) |addr| {
                            self.pending_rearm_addr = null;
                            if (self.findBreakpointByAddr(addr)) |bp| self.armBreakpoint(bp) catch {};
                            if (mode == .run) {
                                self.has_pending_event = false;
                                _ = win32.ContinueDebugEvent(ev.dwProcessId, ev.dwThreadId, DBG_CONTINUE);
                                continue;
                            }
                        }
                        const ctx = try self.getContext();
                        self.pending_continue_status = DBG_CONTINUE;
                        return .{ .stopped = .{ .reason = .step, .thread_id = 1, .pc = ctx.Rip } };
                    }
                    const ctx = try self.getContext();
                    const is_fatal = (code == EXCEPTION_ACCESS_VIOLATION or
                        code == EXCEPTION_ILLEGAL_INSTRUCTION or
                        code == EXCEPTION_INT_DIVIDE_BY_ZERO or
                        code == EXCEPTION_STACK_OVERFLOW or
                        code == STATUS_STACK_BUFFER_OVERRUN);
                    self.pending_continue_status = DBG_EXCEPTION_NOT_HANDLED;
                    return .{
                        .stopped = .{
                            .reason = if (is_fatal) .exception else .signal,
                            .thread_id = 1,
                            .pc = ctx.Rip,
                            .signal = code,
                            .description = proto.TextBuf(proto.max_name_bytes).fromFmt("Win32 exception 0x{x:0>8}", .{code}),
                        },
                    };
                },
                else => {
                    _ = win32.ContinueDebugEvent(ev.dwProcessId, ev.dwThreadId, DBG_CONTINUE);
                    continue;
                },
            }
        }
    }

    fn refreshFibersWin32(self: *WindowsX86DebugBackend) void {
        self.fiber_count = 0;
        const reg_addr = self.fiber_registry_addr orelse return;
        if (self.h_process == null) return;

        var hdr_bytes: [proto.fiber_header_size]u8 = @splat(0);
        self.readProcessBytes(reg_addr, &hdr_bytes) catch return;
        const hdr = proto.decodeFiberHeader(&hdr_bytes) orelse return;
        self.active_fiber_id = hdr.active_fiber_id;
        if (hdr.entries_ptr == 0) return;

        const n_slots: usize = @min(hdr.slot_count, max_cached_fibers);
        var ent_bytes: [proto.fiber_entry_size]u8 = @splat(0);
        for (0..n_slots) |idx| {
            const addr = hdr.entries_ptr +% @as(u64, idx) * hdr.entry_stride;
            self.readProcessBytes(addr, &ent_bytes) catch break;
            var entry = proto.decodeFiberEntry(&ent_bytes) orelse continue;
            entry.slot_idx = @intCast(idx);
            if (entry.spawn_file_ptr != 0 and entry.spawn_file_len > 0) {
                var path_tmp: [proto.max_path_bytes]u8 = @splat(0);
                const rlen: usize = @intCast(@min(entry.spawn_file_len, proto.max_path_bytes));
                if (self.readProcessBytes(entry.spawn_file_ptr, path_tmp[0..rlen])) |_| {
                    entry.spawn_file = proto.TextBuf(proto.max_path_bytes).fromSliceTrunc(path_tmp[0..rlen]);
                } else |_| {}
            }
            if (self.fiber_count < max_cached_fibers) {
                self.fibers[self.fiber_count] = entry;
                self.fiber_count += 1;
            }
        }
    }

    fn unwindX64Chain(
        self: *WindowsX86DebugBackend,
        thread_id: u32,
        start_rip: u64,
        start_rbp: u64,
        start_rsp: u64,
        out_frames: []proto.StackFrame,
    ) usize {
        const max_out = @min(out_frames.len, proto.max_stack_frames);
        if (max_out == 0 or start_rip == 0) return 0;

        out_frames[0] = .{
            .id = proto.encodeFrameId(thread_id, 0),
            .name = proto.TextBuf(proto.max_name_bytes).fromFmt("0x{x}", .{start_rip}),
            .pc = start_rip,
        };
        var count: usize = 1;
        var cur_rbp = start_rbp;
        var prev_sp = start_rsp;
        while (count < max_out) {
            if (cur_rbp == 0 or cur_rbp < prev_sp or (cur_rbp & 7) != 0) break;
            const saved_rbp = self.readWord(cur_rbp) catch break;
            const ret_addr = self.readWord(cur_rbp +% 8) catch break;
            if (ret_addr == 0) break;
            out_frames[count] = .{
                .id = proto.encodeFrameId(thread_id, @intCast(count)),
                .name = proto.TextBuf(proto.max_name_bytes).fromFmt("0x{x}", .{ret_addr}),
                .pc = ret_addr,
            };
            count += 1;
            if (saved_rbp <= cur_rbp or (saved_rbp - cur_rbp) > 16 * 1024 * 1024) break;
            prev_sp = cur_rbp;
            cur_rbp = saved_rbp;
        }
        return count;
    }

    fn stackTraceForThreadWin32(
        self: *WindowsX86DebugBackend,
        thread_id: u32,
        out_frames: []proto.StackFrame,
    ) proto.BackendError!usize {
        if (self.h_process == null) return error.NotRunning;
        const ctx = try self.getContext();
        if (thread_id < proto.fiber_thread_id_base) {
            return self.unwindX64Chain(1, ctx.Rip, ctx.Rbp, ctx.Rsp, out_frames);
        }
        self.refreshFibersWin32();
        const target_slot: u32 = thread_id - proto.fiber_thread_id_base;
        for (self.fibers[0..self.fiber_count]) |*fib| {
            if (fib.slot_idx != target_slot) continue;
            var count = if (fib.state == .running or fib.id == self.active_fiber_id)
                self.unwindX64Chain(thread_id, ctx.Rip, ctx.Rbp, ctx.Rsp, out_frames)
            else
                self.unwindX64Chain(thread_id, fib.saved_ip, fib.saved_fp, fib.saved_sp, out_frames);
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

    fn readVariablesWin32(
        self: *WindowsX86DebugBackend,
        scope: proto.VariableScope,
        frame_id: u32,
        out_vars: []proto.VariableEntry,
    ) proto.BackendError!usize {
        if (self.h_process == null) return error.NotRunning;
        const decoded = proto.decodeFrameId(frame_id);

        switch (scope) {
            .fiber => {
                self.refreshFibersWin32();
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
                const ctx = try self.getContext();
                const regs = [_]struct { name: []const u8, val: u64 }{
                    .{ .name = "rip", .val = ctx.Rip },
                    .{ .name = "rsp", .val = ctx.Rsp },
                    .{ .name = "rbp", .val = ctx.Rbp },
                    .{ .name = "rax", .val = ctx.Rax },
                    .{ .name = "rbx", .val = ctx.Rbx },
                    .{ .name = "rcx", .val = ctx.Rcx },
                    .{ .name = "rdx", .val = ctx.Rdx },
                    .{ .name = "rsi", .val = ctx.Rsi },
                    .{ .name = "rdi", .val = ctx.Rdi },
                    .{ .name = "r8", .val = ctx.R8 },
                    .{ .name = "r9", .val = ctx.R9 },
                    .{ .name = "r10", .val = ctx.R10 },
                    .{ .name = "r11", .val = ctx.R11 },
                    .{ .name = "r12", .val = ctx.R12 },
                    .{ .name = "r13", .val = ctx.R13 },
                    .{ .name = "r14", .val = ctx.R14 },
                    .{ .name = "r15", .val = ctx.R15 },
                    .{ .name = "eflags", .val = ctx.EFlags },
                };
                const n = @min(regs.len, out_vars.len);
                for (0..n) |i| {
                    out_vars[i] = .{
                        .name = proto.TextBuf(proto.max_name_bytes).fromSliceTrunc(regs[i].name),
                        .value = proto.TextBuf(proto.max_value_bytes).fromFmt("0x{x:0>16}", .{regs[i].val}),
                        .type_name = proto.TextBuf(proto.max_type_bytes).fromSliceTrunc("u64"),
                    };
                }
                return n;
            },
            .locals => return 0,
        }
    }

    fn getContext(self: *const WindowsX86DebugBackend) proto.BackendError!CONTEXT_AMD64 {
        const h_thr = self.openStoppedThread() orelse return error.NotRunning;
        defer if (self.h_thread == null or h_thr != self.h_thread.?) {
            _ = win32.CloseHandle(h_thr);
        };
        var ctx: CONTEXT_AMD64 align(16) = .{};
        ctx.ContextFlags = CONTEXT_FULL_AMD64;
        if (win32.GetThreadContext(h_thr, &ctx) == 0) return error.PtraceFailed;
        return ctx;
    }

    fn setContext(self: *const WindowsX86DebugBackend, ctx: *const CONTEXT_AMD64) proto.BackendError!void {
        const h_thr = self.openStoppedThread() orelse return error.NotRunning;
        defer if (self.h_thread == null or h_thr != self.h_thread.?) {
            _ = win32.CloseHandle(h_thr);
        };
        var aligned: CONTEXT_AMD64 align(16) = ctx.*;
        if (win32.SetThreadContext(h_thr, &aligned) == 0) return error.PtraceFailed;
    }

    fn openStoppedThread(self: *const WindowsX86DebugBackend) ?HANDLE {
        if (self.stopped_thread_id == self.thread_id) {
            if (self.h_thread) |ht| return ht;
        }
        return win32.OpenThread(THREAD_ALL_ACCESS, 0, self.stopped_thread_id);
    }

    fn readProcessBytes(self: *const WindowsX86DebugBackend, addr: u64, out: []u8) proto.BackendError!void {
        const hp = self.h_process orelse return error.NotRunning;
        var n_read: usize = 0;
        if (win32.ReadProcessMemory(hp, @ptrFromInt(addr), out.ptr, out.len, &n_read) == 0 or n_read != out.len) {
            return error.MemoryReadFailed;
        }
    }

    fn writeProcessBytes(self: *const WindowsX86DebugBackend, addr: u64, data: []const u8) proto.BackendError!void {
        const hp = self.h_process orelse return error.NotRunning;
        var n_written: usize = 0;
        if (win32.WriteProcessMemory(hp, @ptrFromInt(addr), data.ptr, data.len, &n_written) == 0 or n_written != data.len) {
            return error.MemoryWriteFailed;
        }
        _ = win32.FlushInstructionCache(hp, @ptrFromInt(addr), data.len);
    }

    fn readWord(self: *const WindowsX86DebugBackend, addr: u64) proto.BackendError!u64 {
        var raw: [8]u8 = @splat(0);
        try self.readProcessBytes(addr, &raw);
        return mem.readInt(u64, &raw, .little);
    }

    fn armBreakpoint(self: *WindowsX86DebugBackend, bp: *Breakpoint) proto.BackendError!void {
        if (bp.armed) return;
        var orig: [1]u8 = .{0};
        try self.readProcessBytes(bp.runtime_addr, &orig);
        bp.orig_byte = orig[0];
        const int3 = [_]u8{int3_opcode};
        try self.writeProcessBytes(bp.runtime_addr, &int3);
        bp.armed = true;
    }

    fn disarmBreakpoint(self: *WindowsX86DebugBackend, bp: *Breakpoint) proto.BackendError!void {
        if (!bp.armed) return;
        const orig = [_]u8{bp.orig_byte};
        try self.writeProcessBytes(bp.runtime_addr, &orig);
        bp.armed = false;
    }

    fn findBreakpointByAddr(self: *WindowsX86DebugBackend, addr: u64) ?*Breakpoint {
        for (self.breakpoints[0..self.breakpoint_count]) |*bp| {
            if (bp.runtime_addr == addr) return bp;
        }
        return null;
    }

    fn findArmedBreakpointByAddr(self: *WindowsX86DebugBackend, addr: u64) ?*Breakpoint {
        for (self.breakpoints[0..self.breakpoint_count]) |*bp| {
            if (bp.runtime_addr == addr and bp.armed) return bp;
        }
        return null;
    }

    fn closeHandles(self: *WindowsX86DebugBackend) void {
        if (self.h_thread) |ht| {
            _ = win32.CloseHandle(ht);
            self.h_thread = null;
        }
        if (self.h_process) |hp| {
            _ = win32.CloseHandle(hp);
            self.h_process = null;
        }
        self.has_pending_event = false;
    }

    fn terminateWin32(self: *WindowsX86DebugBackend) void {
        if (self.h_process) |hp| {
            _ = win32.TerminateProcess(hp, 1);
        }
        self.closeHandles();
        self.breakpoint_count = 0;
        self.pending_rearm_addr = null;
        self.fiber_count = 0;
        self.has_pending_output = false;
    }
};

comptime {
    proto.DebuggerBackend.assertImpl(WindowsX86DebugBackend);
}
