//! See the render function implementation for documentation of the fields.
const LibCInstallation = @This();

const builtin = @import("builtin");
const is_darwin = builtin.target.os.tag.isDarwin();
const is_windows = builtin.target.os.tag == .windows;
const is_haiku = builtin.target.os.tag == .haiku;
const is_serenity = builtin.target.os.tag == .serenity;

const std = @import("std");
const Io = std.Io;
const Target = std.Target;
const fs = std.fs;
const Allocator = std.mem.Allocator;
const Path = std.Build.Cache.Path;
const Cache = std.Build.Cache;
const log = std.log.scoped(.libc_installation);
const Environ = std.process.Environ;

include_dir: ?[]const u8 = null,
sys_include_dir: ?[]const u8 = null,
crt_dir: ?[]const u8 = null,
msvc_lib_dir: ?[]const u8 = null,
kernel32_lib_dir: ?[]const u8 = null,
cc_dir: ?[]const u8 = null,
darwin_sdk_dir: ?[]const u8 = null,

pub const FindError = error{
    OutOfMemory,
    FileSystem,
    UnableToSpawnCCompiler,
    CCompilerExitCode,
    CCompilerCrashed,
    CCompilerCannotFindHeaders,
    LibCRuntimeNotFound,
    LibCStdLibHeaderNotFound,
    LibCKernel32LibNotFound,
    UnsupportedArchitecture,
    WindowsSdkNotFound,
    DarwinSdkNotFound,
    ZigIsTheCCompiler,
};

pub fn parse(allocator: Allocator, io: Io, libc_file: []const u8, target: *const std.Target) !LibCInstallation {
    const contents = try Io.Dir.cwd().readFileAlloc(io, libc_file, allocator, .limited(std.math.maxInt(usize)));
    defer allocator.free(contents);
    return parseContents(allocator, contents, target, true);
}

fn parseContents(allocator: Allocator, contents: []const u8, target: *const std.Target, log_errors: bool) !LibCInstallation {
    var self: LibCInstallation = .{};

    const field_names = @typeInfo(LibCInstallation).@"struct".field_names;
    const FoundKey = struct {
        found: bool,
        allocated: ?[]u8,
    };

    var found_keys: [field_names.len]FoundKey = @splat(.{ .found = false, .allocated = null });
    errdefer {
        self = .{};
        for (found_keys) |found_key| {
            if (found_key.allocated) |s| allocator.free(s);
        }
    }

    var it = std.mem.tokenizeAny(u8, contents, "\n\r");
    while (it.next()) |line| {
        if (line.len == 0 or line[0] == '#') continue;
        var line_it = std.mem.splitScalar(u8, line, '=');
        const name = line_it.first();
        const value = line_it.rest();
        inline for (field_names, 0..) |field_name, i| {
            // Allow `gcc_dir` as an alias for `cc_dir` for compatibility with older files.
            if (std.mem.eql(u8, name, field_name) or
                (std.mem.eql(u8, name, "gcc_dir") and std.mem.eql(u8, field_name, "cc_dir")))
            {
                if (found_keys[i].allocated) |prev| {
                    allocator.free(prev);
                    found_keys[i].allocated = null;
                }
                found_keys[i].found = true;
                if (value.len == 0) {
                    @field(self, field_name) = null;
                } else {
                    found_keys[i].allocated = try allocator.dupe(u8, value);
                    @field(self, field_name) = found_keys[i].allocated;
                }
                break;
            }
        }
    }
    inline for (field_names, 0..) |field_name, i| {
        if (!found_keys[i].found) {
            if (log_errors) log.err("missing field: {s}", .{field_name});
            return error.ParseError;
        }
    }
    if (self.include_dir == null) {
        if (log_errors) log.err("include_dir may not be empty", .{});
        return error.ParseError;
    }
    if (self.sys_include_dir == null) {
        if (log_errors) log.err("sys_include_dir may not be empty", .{});
        return error.ParseError;
    }
    if (self.crt_dir == null) {
        if (log_errors) log.err("crt_dir may not be empty", .{});
        return error.ParseError;
    }

    const os_tag = target.os.tag;

    if (self.cc_dir == null and (os_tag == .haiku or os_tag == .serenity or os_tag == .linux)) {
        if (log_errors) log.err("cc_dir may not be empty for {s}", .{@tagName(os_tag)});
        return error.ParseError;
    }
    if (self.msvc_lib_dir == null and os_tag == .windows and (target.abi == .msvc or target.abi == .itanium)) {
        if (log_errors) log.err("msvc_lib_dir may not be empty for {s}-{s}", .{
            @tagName(os_tag),
            @tagName(target.abi),
        });
        return error.ParseError;
    }
    if (self.kernel32_lib_dir == null and os_tag == .windows and (target.abi == .msvc or target.abi == .itanium)) {
        if (log_errors) log.err("kernel32_lib_dir may not be empty for {s}-{s}", .{
            @tagName(os_tag),
            @tagName(target.abi),
        });
        return error.ParseError;
    }
    if (self.darwin_sdk_dir == null and os_tag.isDarwin()) {
        if (log_errors) log.err("darwin_sdk_dir may not be empty for {t}", .{os_tag});
        return error.ParseError;
    }

    return self;
}

pub fn render(self: LibCInstallation, out: *std.Io.Writer) !void {
    @setEvalBranchQuota(4000);
    try out.print(
        \\# The directory that contains `stdlib.h`.
        \\# On POSIX, can be found with: `cc -E -Wp,-v -xc /dev/null`
        \\include_dir={s}
        \\
        \\# The system-specific include directory. May be the same as `include_dir`.
        \\# On Windows, it's the directory that includes `vcruntime.h`.
        \\# On POSIX, it's the directory that includes `sys/errno.h`.
        \\sys_include_dir={s}
        \\
        \\# The directory that contains `crtbegin.o` and `crtend.o`. May be the same as `crt_dir`.
        \\# On POSIX, can be found with `cc -print-file-name=crtbegin.o`.
        \\# Only needed when targeting Haiku, Linux, or SerenityOS.
        \\cc_dir={s}
        \\
        \\# The directory that contains `crt1.o` or `crt2.o`.
        \\# On POSIX, can be found with `cc -print-file-name=crt1.o`.
        \\crt_dir={s}
        \\
        \\# The directory that contains `vcruntime.lib`.
        \\# Only needed when targeting MSVC on Windows.
        \\msvc_lib_dir={s}
        \\
        \\# The directory that contains `kernel32.lib`.
        \\# Only needed when targeting MSVC on Windows.
        \\kernel32_lib_dir={s}
        \\
        \\# The directory that contains `SDKSettings.json`
        \\# Only needed when targeting Darwin.
        \\darwin_sdk_dir={s}
        \\
    , .{
        self.include_dir orelse "",
        self.sys_include_dir orelse "",
        self.cc_dir orelse "",
        self.crt_dir orelse "",
        self.msvc_lib_dir orelse "",
        self.kernel32_lib_dir orelse "",
        self.darwin_sdk_dir orelse "",
    });
}

pub const FindNativeOptions = struct {
    target: *const std.Target,
    environ_map: *const Environ.Map,

    /// If enabled, will print human-friendly errors to stderr.
    verbose: bool = false,

    /// Optional cache directory (typically `global_cache`) used to cache native
    /// libc discovery across compiler invocations so repeated builds avoid
    /// spawning `cc` subprocesses.
    cache_dir: ?Cache.Directory = null,
};

/// Finds the default, native libc, consulting and populating an optional on-disk
/// cache in `args.cache_dir` when available.
pub fn findNative(gpa: Allocator, io: Io, args: FindNativeOptions) FindError!LibCInstallation {
    const use_cache = args.cache_dir != null and args.environ_map.get(inf_loop_env_key) == null;
    var cache_name_buf: [64]u8 = undefined;
    var cache_name: ?[]const u8 = null;

    if (use_cache) {
        const cache_dir = args.cache_dir.?;
        if (computeNativeCacheKey(gpa, io, args)) |hex_digest| {
            const name = std.fmt.bufPrint(&cache_name_buf, "libc-native-{s}.txt", .{&hex_digest}) catch unreachable;
            cache_name = name;
            if (tryLoadCachedNative(gpa, io, cache_dir, name, args.target)) |cached| {
                return cached;
            }
        } else |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
        }
    }

    const result = try findNativeUncached(gpa, io, args);

    if (use_cache) {
        if (cache_name) |name| {
            saveCachedNative(gpa, io, args.cache_dir.?, name, result);
        }
    }

    return result;
}

/// Computes a content-addressed cache key for native libc discovery covering the
/// host and target triples, compiler/search environment variables, and the resolved
/// `cc` executable's path and stat metadata (mtime, size, inode).
fn computeNativeCacheKey(gpa: Allocator, io: Io, args: FindNativeOptions) Allocator.Error!Cache.HexDigest {
    var h: Cache.HashHelper = .{};
    h.addBytes("zest-libc-native-v1");
    h.add(builtin.target.cpu.arch);
    h.add(builtin.target.os.tag);
    h.add(builtin.target.abi);

    const triple = try args.target.zigTriple(gpa);
    defer gpa.free(triple);
    h.addBytes(triple);

    const env_keys = [_][]const u8{
        "CC",
        "C_INCLUDE_PATH",
        "CPATH",
        "LIBRARY_PATH",
        "PATH",
        "GCC_EXEC_PREFIX",
        "COMPILER_PATH",
        "SYSROOT",
        "SDKROOT",
        "DEVELOPER_DIR",
        "INCLUDE",
        "LIB",
        "NIX_CFLAGS_COMPILE",
        "NIX_LDFLAGS",
        "NIX_ENFORCE_NO_NATIVE",
        "PROGRAMDATA",
        "LOCALAPPDATA",
        "VS140COMNTOOLS",
    };
    for (env_keys) |key| {
        h.addOptionalBytes(args.environ_map.get(key));
    }

    // On POSIX hosts where `findNative` invokes `cc`, hash every non-flag, non-assignment
    // token in `CC` (e.g. `ccache -M 5G gcc`) or default `cc` so wrapper/compiler upgrades
    // invalidate the cache even when flags precede the underlying compiler binary.
    if (!is_darwin and !is_windows and builtin.target.os.tag != .illumos and std.process.can_spawn) {
        if (std.zig.EnvVar.CC.get(args.environ_map)) |cc_env| {
            var it = std.mem.tokenizeScalar(u8, cc_env, ' ');
            while (it.next()) |tok| {
                if (tok.len == 0 or tok[0] == '-') continue;
                if (std.mem.indexOfScalar(u8, tok, '=') != null) continue;
                try hashResolvedExecutable(gpa, io, &h, tok, args.environ_map);
            }
        } else {
            try hashResolvedExecutable(gpa, io, &h, "cc", args.environ_map);
        }
    }

    return h.final();
}

/// Resolves `exe_name` directly (when it contains a path separator) or via `PATH`
/// (treating empty `PATH` segments as `"."` per POSIX and requiring execute permission
/// so non-executable files do not shadow real compilers), then hashes the resolved path
/// and stat metadata (`size`, `mtime`, `inode`) into `h`.
fn hashResolvedExecutable(
    gpa: Allocator,
    io: Io,
    h: *Cache.HashHelper,
    exe_name: []const u8,
    environ_map: *const Environ.Map,
) Allocator.Error!void {
    if (std.mem.indexOfScalar(u8, exe_name, fs.path.sep) != null) {
        if (isExecutableFile(io, exe_name)) |stat| {
            h.addBytes(exe_name);
            h.add(stat.size);
            h.add(stat.mtime.nanoseconds);
            h.add(stat.inode);
            return;
        }
        h.addBytes("<unresolved>");
        return;
    }

    const path_env = environ_map.get("PATH") orelse {
        h.addBytes("<no-path>");
        return;
    };
    var it = std.mem.splitScalar(u8, path_env, fs.path.delimiter);
    var path_buf: std.ArrayList(u8) = .empty;
    defer path_buf.deinit(gpa);
    while (it.next()) |raw_entry| {
        const dir_entry = if (raw_entry.len == 0) "." else raw_entry;
        path_buf.clearRetainingCapacity();
        try path_buf.ensureUnusedCapacity(gpa, dir_entry.len + 1 + exe_name.len);
        path_buf.appendSliceAssumeCapacity(dir_entry);
        if (dir_entry[dir_entry.len - 1] != fs.path.sep) {
            path_buf.appendAssumeCapacity(fs.path.sep);
        }
        path_buf.appendSliceAssumeCapacity(exe_name);
        if (isExecutableFile(io, path_buf.items)) |stat| {
            h.addBytes(path_buf.items);
            h.add(stat.size);
            h.add(stat.mtime.nanoseconds);
            h.add(stat.inode);
            return;
        }
    }
    h.addBytes("<unresolved>");
}

fn isExecutableFile(io: Io, path: []const u8) ?Io.File.Stat {
    const stat = Io.Dir.cwd().statFile(io, path, .{}) catch return null;
    if (stat.kind != .file and stat.kind != .sym_link) return null;
    Io.Dir.cwd().access(io, path, .{ .execute = true }) catch return null;
    return stat;
}

/// Attempts to load and validate a cached native `LibCInstallation` from `cache_dir`.
/// Returns `null` silently (without logging parse errors) on cache miss, corrupt/truncated
/// content, or failed sentinel validation so `findNative` seamlessly falls back to probing.
fn tryLoadCachedNative(
    gpa: Allocator,
    io: Io,
    cache_dir: Cache.Directory,
    cache_name: []const u8,
    target: *const std.Target,
) ?LibCInstallation {
    const contents = cache_dir.handle.readFileAlloc(io, cache_name, gpa, .limited(64 * 1024)) catch return null;
    defer gpa.free(contents);

    var parsed = parseContents(gpa, contents, target, false) catch return null;
    if (!validateCachedNative(parsed, io, target)) {
        parsed.deinit(gpa);
        return null;
    }
    return parsed;
}

/// Verifies that the key directories and sentinel files recorded in a cached
/// `LibCInstallation` still exist on disk before trusting the cache entry.
fn validateCachedNative(self: LibCInstallation, io: Io, target: *const std.Target) bool {
    const include_sentinel = if (target.os.tag == .haiku) "posix/stdlib.h" else "stdlib.h";
    if (!dirContainsFile(io, self.include_dir, include_sentinel)) return false;

    const sys_include_sentinel = if (target.os.tag == .windows)
        "vcruntime.h"
    else if (target.os.tag == .haiku or target.os.tag == .serenity)
        "errno.h"
    else
        "sys/errno.h";
    if (!dirContainsFile(io, self.sys_include_dir, sys_include_sentinel)) return false;

    if (target.os.tag.isDarwin()) {
        if (!dirContainsFile(io, self.darwin_sdk_dir, "SDKSettings.json")) return false;
    } else if (target.os.tag == .linux) {
        const crt_sentinel = if (target.abi.isAndroid()) "crtbegin_dynamic.o" else "crt1.o";
        if (!dirContainsFile(io, self.crt_dir, crt_sentinel)) return false;
        if (!dirContainsFile(io, self.cc_dir, "crtbeginS.o")) return false;
    } else if (target.os.tag == .haiku or target.os.tag == .serenity) {
        const crt_dir = self.crt_dir orelse return false;
        var dir = Io.Dir.cwd().openDir(io, crt_dir, .{}) catch return false;
        dir.close(io);
        if (!dirContainsFile(io, self.cc_dir, "crtbeginS.o")) return false;
    } else if (target.os.tag == .windows) {
        if (!dirContainsFile(io, self.crt_dir, "ucrt.lib")) return false;
        if (self.msvc_lib_dir != null and !dirContainsFile(io, self.msvc_lib_dir, "vcruntime.lib")) return false;
        if (self.kernel32_lib_dir != null and !dirContainsFile(io, self.kernel32_lib_dir, "kernel32.lib")) return false;
    } else {
        const crt_dir = self.crt_dir orelse return false;
        var dir = Io.Dir.cwd().openDir(io, crt_dir, .{}) catch return false;
        dir.close(io);
    }
    return true;
}

fn dirContainsFile(io: Io, opt_dir: ?[]const u8, file_name: []const u8) bool {
    const dir_path = opt_dir orelse return false;
    var dir = Io.Dir.cwd().openDir(io, dir_path, .{}) catch return false;
    defer dir.close(io);
    dir.access(io, file_name, .{}) catch return false;
    return true;
}

/// Atomically writes a rendered `LibCInstallation` cache file via temp-file + rename
/// so concurrent compiler workers never observe partial writes. Errors are ignored
/// so unwritable cache directories seamlessly fall back to uncached behavior.
fn saveCachedNative(
    gpa: Allocator,
    io: Io,
    cache_dir: Cache.Directory,
    cache_name: []const u8,
    self: LibCInstallation,
) void {
    var aw: std.Io.Writer.Allocating = .init(gpa);
    defer aw.deinit();
    self.render(&aw.writer) catch return;

    var rand_int: u64 = undefined;
    io.random(@ptrCast(&rand_int));
    var tmp_name_buf: [96]u8 = undefined;
    const tmp_name = std.fmt.bufPrint(&tmp_name_buf, "{s}.tmp.{x}", .{ cache_name, rand_int }) catch return;

    cache_dir.handle.writeFile(io, .{
        .sub_path = tmp_name,
        .data = aw.written(),
    }) catch {
        cache_dir.handle.deleteFile(io, tmp_name) catch {};
        return;
    };

    Io.Dir.rename(cache_dir.handle, tmp_name, cache_dir.handle, cache_name, io) catch {
        cache_dir.handle.deleteFile(io, tmp_name) catch {};
    };
}

fn findNativeUncached(gpa: Allocator, io: Io, args: FindNativeOptions) FindError!LibCInstallation {
    var self: LibCInstallation = .{};

    if (is_darwin and args.target.os.tag.isDarwin()) {
        if (!std.zig.system.darwin.isSdkInstalled(gpa, io))
            return error.DarwinSdkNotFound;
        self.darwin_sdk_dir = std.zig.system.darwin.getSdk(gpa, io, args.target) orelse
            return error.DarwinSdkNotFound;

        const sdk = self.darwin_sdk_dir.?;
        self.include_dir = try fs.path.join(gpa, &.{ sdk, "usr/include" });
        self.sys_include_dir = try fs.path.join(gpa, &.{ sdk, "usr/include" });
        self.crt_dir = try fs.path.join(gpa, &.{ sdk, "usr/lib" });
        return self;
    } else if (is_windows) {
        const sdk = std.zig.WindowsSdk.find(gpa, io, args.target.cpu.arch, args.environ_map) catch |err| switch (err) {
            error.NotFound => return error.WindowsSdkNotFound,
            error.PathTooLong => return error.WindowsSdkNotFound,
            error.OutOfMemory => |e| return e,
        };
        defer sdk.free(gpa);

        try self.findNativeMsvcIncludeDir(gpa, io, sdk);
        try self.findNativeMsvcLibDir(gpa, sdk);
        try self.findNativeKernel32LibDir(gpa, io, args, sdk);
        try self.findNativeIncludeDirWindows(gpa, io, sdk);
        try self.findNativeCrtDirWindows(gpa, io, args.target, sdk);
    } else if (is_haiku) {
        try self.findNativeIncludeDirPosix(gpa, io, args);
        try self.findNativeGccDirPosix(gpa, io, args);
        self.crt_dir = try gpa.dupe(u8, "/system/develop/lib");
    } else if (is_serenity) {
        try self.findNativeIncludeDirPosix(gpa, io, args);
        try self.findNativeGccDirPosix(gpa, io, args);
        self.crt_dir = try gpa.dupe(u8, "/usr/lib");
    } else if (builtin.target.os.tag == .illumos) {
        // There is only one libc, and its headers/libraries are always in the same spot.
        self.include_dir = try gpa.dupe(u8, "/usr/include");
        self.sys_include_dir = try gpa.dupe(u8, "/usr/include");
        self.crt_dir = try gpa.dupe(u8, "/usr/lib/64");
    } else if (std.process.can_spawn) {
        try self.findNativeIncludeDirPosix(gpa, io, args);
        switch (builtin.target.os.tag) {
            .freebsd, .netbsd, .openbsd, .dragonfly => self.crt_dir = try gpa.dupe(u8, "/usr/lib"),
            .linux => {
                try self.findNativeCrtDirPosix(gpa, io, args);
                try self.findNativeGccDirPosix(gpa, io, args);
            },
            else => {},
        }
    } else {
        return error.LibCRuntimeNotFound;
    }
    return self;
}

/// Must be the same allocator passed to `parse` or `findNative`.
pub fn deinit(self: *LibCInstallation, allocator: Allocator) void {
    inline for (@typeInfo(LibCInstallation).@"struct".field_names) |field_name| {
        if (@field(self, field_name)) |payload| {
            allocator.free(payload);
        }
    }
    self.* = undefined;
}

fn findNativeIncludeDirPosix(self: *LibCInstallation, gpa: Allocator, io: Io, args: FindNativeOptions) FindError!void {
    // Detect infinite loops.
    var environ_map = try args.environ_map.clone(gpa);
    defer environ_map.deinit();
    const skip_cc_env_var = if (environ_map.get(inf_loop_env_key)) |phase| blk: {
        if (std.mem.eql(u8, phase, "1")) {
            try environ_map.put(inf_loop_env_key, "2");
            break :blk true;
        } else {
            return error.ZigIsTheCCompiler;
        }
    } else blk: {
        try environ_map.put(inf_loop_env_key, "1");
        break :blk false;
    };

    const dev_null = if (is_windows) "nul" else "/dev/null";

    var argv = std.array_list.Managed([]const u8).init(gpa);
    defer argv.deinit();

    try appendCcExe(&argv, skip_cc_env_var, &environ_map);
    try argv.appendSlice(&.{
        "-E",
        "-Wp,-v",
        "-xc",
        dev_null,
    });

    const run_res = std.process.run(gpa, io, .{
        .stdout_limit = .limited(1024 * 1024),
        .stderr_limit = .limited(1024 * 1024),
        .argv = argv.items,
        .environ_map = &environ_map,
        // Some C compilers, such as Clang, are known to rely on argv[0] to find the path
        // to their own executable, without even bothering to resolve PATH. This results in the message:
        // error: unable to execute command: Executable "" doesn't exist!
        // So we use the expandArg0 variant of ChildProcess to give them a helping hand.
        .expand_arg0 = .expand,
    }) catch |err| switch (err) {
        error.OutOfMemory => |e| return e,
        else => {
            printVerboseInvocation(argv.items, null, args.verbose, null);
            return error.UnableToSpawnCCompiler;
        },
    };
    defer {
        gpa.free(run_res.stdout);
        gpa.free(run_res.stderr);
    }
    switch (run_res.term) {
        .exited => |code| if (code != 0) {
            printVerboseInvocation(argv.items, null, args.verbose, run_res.stderr);
            return error.CCompilerExitCode;
        },
        else => {
            printVerboseInvocation(argv.items, null, args.verbose, run_res.stderr);
            return error.CCompilerCrashed;
        },
    }

    var it = std.mem.tokenizeAny(u8, run_res.stderr, "\n\r");
    var search_paths = std.array_list.Managed([]const u8).init(gpa);
    defer search_paths.deinit();
    while (it.next()) |line| {
        if (line.len != 0 and line[0] == ' ') {
            try search_paths.append(line);
        }
    }
    if (search_paths.items.len == 0) {
        return error.CCompilerCannotFindHeaders;
    }

    const include_dir_example_file = if (is_haiku) "posix/stdlib.h" else "stdlib.h";
    const sys_include_dir_example_file = if (is_windows)
        "sys\\types.h"
    else if (is_haiku or is_serenity)
        "errno.h"
    else
        "sys/errno.h";

    var path_i: usize = 0;
    while (path_i < search_paths.items.len) : (path_i += 1) {
        // search in reverse order
        const search_path_untrimmed = search_paths.items[search_paths.items.len - path_i - 1];
        const search_path = std.mem.trimStart(u8, search_path_untrimmed, " ");
        var search_dir = Io.Dir.cwd().openDir(io, search_path, .{}) catch |err| switch (err) {
            error.FileNotFound,
            error.NotDir,
            error.NoDevice,
            => continue,

            else => return error.FileSystem,
        };
        defer search_dir.close(io);

        if (self.include_dir == null) {
            if (search_dir.access(io, include_dir_example_file, .{})) |_| {
                self.include_dir = try gpa.dupe(u8, search_path);
            } else |err| switch (err) {
                error.FileNotFound => {},
                else => return error.FileSystem,
            }
        }

        if (self.sys_include_dir == null) {
            if (search_dir.access(io, sys_include_dir_example_file, .{})) |_| {
                self.sys_include_dir = try gpa.dupe(u8, search_path);
            } else |err| switch (err) {
                error.FileNotFound => {},
                else => return error.FileSystem,
            }
        }

        if (self.include_dir != null and self.sys_include_dir != null) {
            // Success.
            return;
        }
    }

    return error.LibCStdLibHeaderNotFound;
}

fn findNativeIncludeDirWindows(
    self: *LibCInstallation,
    gpa: Allocator,
    io: Io,
    sdk: std.zig.WindowsSdk,
) FindError!void {
    var install_buf: [2]std.zig.WindowsSdk.Installation = undefined;
    const installs = fillInstallations(&install_buf, sdk);

    var result_buf = std.array_list.Managed(u8).init(gpa);
    defer result_buf.deinit();

    for (installs) |install| {
        result_buf.shrinkAndFree(0);
        try result_buf.print("{s}\\Include\\{s}\\ucrt", .{ install.path, install.version });

        var dir = Io.Dir.cwd().openDir(io, result_buf.items, .{}) catch |err| switch (err) {
            error.FileNotFound,
            error.NotDir,
            error.NoDevice,
            => continue,

            else => return error.FileSystem,
        };
        defer dir.close(io);

        dir.access(io, "stdlib.h", .{}) catch |err| switch (err) {
            error.FileNotFound => continue,
            else => return error.FileSystem,
        };

        self.include_dir = try result_buf.toOwnedSlice();
        return;
    }

    return error.LibCStdLibHeaderNotFound;
}

fn findNativeCrtDirWindows(
    self: *LibCInstallation,
    gpa: Allocator,
    io: Io,
    target: *const std.Target,
    sdk: std.zig.WindowsSdk,
) FindError!void {
    var install_buf: [2]std.zig.WindowsSdk.Installation = undefined;
    const installs = fillInstallations(&install_buf, sdk);

    var result_buf = std.array_list.Managed(u8).init(gpa);
    defer result_buf.deinit();

    const arch_sub_dir = switch (target.cpu.arch) {
        .x86 => "x86",
        .x86_64 => "x64",
        .thumb => "arm",
        .aarch64 => "arm64",
        else => return error.UnsupportedArchitecture,
    };

    for (installs) |install| {
        result_buf.shrinkAndFree(0);
        try result_buf.print("{s}\\Lib\\{s}\\ucrt\\{s}", .{ install.path, install.version, arch_sub_dir });

        var dir = Io.Dir.cwd().openDir(io, result_buf.items, .{}) catch |err| switch (err) {
            error.FileNotFound,
            error.NotDir,
            error.NoDevice,
            => continue,

            else => return error.FileSystem,
        };
        defer dir.close(io);

        dir.access(io, "ucrt.lib", .{}) catch |err| switch (err) {
            error.FileNotFound => continue,
            else => return error.FileSystem,
        };

        self.crt_dir = try result_buf.toOwnedSlice();
        return;
    }
    return error.LibCRuntimeNotFound;
}

fn findNativeCrtDirPosix(self: *LibCInstallation, gpa: Allocator, io: Io, args: FindNativeOptions) FindError!void {
    self.crt_dir = try ccPrintFileName(gpa, io, .{
        .environ_map = args.environ_map,
        .search_basename = switch (args.target.os.tag) {
            .linux => if (args.target.abi.isAndroid()) "crtbegin_dynamic.o" else "crt1.o",
            else => "crt1.o",
        },
        .want_dirname = .only_dir,
        .verbose = args.verbose,
    });
}

fn findNativeGccDirPosix(self: *LibCInstallation, gpa: Allocator, io: Io, args: FindNativeOptions) FindError!void {
    self.cc_dir = try ccPrintFileName(gpa, io, .{
        .environ_map = args.environ_map,
        .search_basename = "crtbeginS.o",
        .want_dirname = .only_dir,
        .verbose = args.verbose,
    });
}

fn findNativeKernel32LibDir(
    self: *LibCInstallation,
    gpa: Allocator,
    io: Io,
    args: FindNativeOptions,
    sdk: std.zig.WindowsSdk,
) FindError!void {
    var install_buf: [2]std.zig.WindowsSdk.Installation = undefined;
    const installs = fillInstallations(&install_buf, sdk);

    var result_buf = std.array_list.Managed(u8).init(gpa);
    defer result_buf.deinit();

    const arch_sub_dir = switch (args.target.cpu.arch) {
        .x86 => "x86",
        .x86_64 => "x64",
        .thumb => "arm",
        .aarch64 => "arm64",
        else => return error.UnsupportedArchitecture,
    };

    for (installs) |install| {
        result_buf.shrinkAndFree(0);
        try result_buf.print("{s}\\Lib\\{s}\\um\\{s}", .{ install.path, install.version, arch_sub_dir });

        var dir = Io.Dir.cwd().openDir(io, result_buf.items, .{}) catch |err| switch (err) {
            error.FileNotFound,
            error.NotDir,
            error.NoDevice,
            => continue,

            else => return error.FileSystem,
        };
        defer dir.close(io);

        dir.access(io, "kernel32.lib", .{}) catch |err| switch (err) {
            error.FileNotFound => continue,
            else => return error.FileSystem,
        };

        self.kernel32_lib_dir = try result_buf.toOwnedSlice();
        return;
    }
    return error.LibCKernel32LibNotFound;
}

fn findNativeMsvcIncludeDir(
    self: *LibCInstallation,
    gpa: Allocator,
    io: Io,
    sdk: std.zig.WindowsSdk,
) FindError!void {
    const msvc_lib_dir = sdk.msvc_lib_dir orelse return error.LibCStdLibHeaderNotFound;
    const up1 = fs.path.dirname(msvc_lib_dir) orelse return error.LibCStdLibHeaderNotFound;
    const up2 = fs.path.dirname(up1) orelse return error.LibCStdLibHeaderNotFound;

    const dir_path = try fs.path.join(gpa, &[_][]const u8{ up2, "include" });
    errdefer gpa.free(dir_path);

    var dir = Io.Dir.cwd().openDir(io, dir_path, .{}) catch |err| switch (err) {
        error.FileNotFound,
        error.NotDir,
        error.NoDevice,
        => return error.LibCStdLibHeaderNotFound,

        else => return error.FileSystem,
    };
    defer dir.close(io);

    dir.access(io, "vcruntime.h", .{}) catch |err| switch (err) {
        error.FileNotFound => return error.LibCStdLibHeaderNotFound,
        else => return error.FileSystem,
    };

    self.sys_include_dir = dir_path;
}

fn findNativeMsvcLibDir(
    self: *LibCInstallation,
    gpa: Allocator,
    sdk: std.zig.WindowsSdk,
) FindError!void {
    const msvc_lib_dir = sdk.msvc_lib_dir orelse return error.LibCRuntimeNotFound;
    self.msvc_lib_dir = try gpa.dupe(u8, msvc_lib_dir);
}

pub const CCPrintFileNameOptions = struct {
    environ_map: *const Environ.Map,
    search_basename: []const u8,
    want_dirname: enum { full_path, only_dir },
    verbose: bool = false,
};

/// caller owns returned memory
fn ccPrintFileName(gpa: Allocator, io: Io, args: CCPrintFileNameOptions) ![]u8 {
    // Detect infinite loops.
    var environ_map = try args.environ_map.clone(gpa);
    defer environ_map.deinit();
    const skip_cc_env_var = if (environ_map.get(inf_loop_env_key)) |phase| blk: {
        if (std.mem.eql(u8, phase, "1")) {
            try environ_map.put(inf_loop_env_key, "2");
            break :blk true;
        } else {
            return error.ZigIsTheCCompiler;
        }
    } else blk: {
        try environ_map.put(inf_loop_env_key, "1");
        break :blk false;
    };

    var argv = std.array_list.Managed([]const u8).init(gpa);
    defer argv.deinit();

    const arg1 = try std.fmt.allocPrint(gpa, "-print-file-name={s}", .{args.search_basename});
    defer gpa.free(arg1);

    try appendCcExe(&argv, skip_cc_env_var, &environ_map);
    try argv.append(arg1);

    const run_res = std.process.run(gpa, io, .{
        .stdout_limit = .limited(1024 * 1024),
        .stderr_limit = .limited(1024 * 1024),
        .argv = argv.items,
        .environ_map = &environ_map,
        // Some C compilers, such as Clang, are known to rely on argv[0] to find the path
        // to their own executable, without even bothering to resolve PATH. This results in the message:
        // error: unable to execute command: Executable "" doesn't exist!
        // So we use the expandArg0 variant of ChildProcess to give them a helping hand.
        .expand_arg0 = .expand,
    }) catch |err| switch (err) {
        error.OutOfMemory => |e| return e,
        else => return error.UnableToSpawnCCompiler,
    };
    defer {
        gpa.free(run_res.stdout);
        gpa.free(run_res.stderr);
    }
    switch (run_res.term) {
        .exited => |code| if (code != 0) {
            printVerboseInvocation(argv.items, args.search_basename, args.verbose, run_res.stderr);
            return error.CCompilerExitCode;
        },
        else => {
            printVerboseInvocation(argv.items, args.search_basename, args.verbose, run_res.stderr);
            return error.CCompilerCrashed;
        },
    }

    var it = std.mem.tokenizeAny(u8, run_res.stdout, "\n\r");
    const line = it.next() orelse return error.LibCRuntimeNotFound;
    // When this command fails, it returns exit code 0 and duplicates the input file name.
    // So we detect failure by checking if the output matches exactly the input.
    if (std.mem.eql(u8, line, args.search_basename)) return error.LibCRuntimeNotFound;
    switch (args.want_dirname) {
        .full_path => return gpa.dupe(u8, line),
        .only_dir => {
            const dirname = fs.path.dirname(line) orelse return error.LibCRuntimeNotFound;
            return gpa.dupe(u8, dirname);
        },
    }
}

fn printVerboseInvocation(
    argv: []const []const u8,
    search_basename: ?[]const u8,
    verbose: bool,
    stderr: ?[]const u8,
) void {
    if (!verbose) return;

    if (search_basename) |s| {
        std.debug.print("Zig attempted to find the file '{s}' by executing this command:\n", .{s});
    } else {
        std.debug.print("Zig attempted to find the path to native system libc headers by executing this command:\n", .{});
    }
    for (argv, 0..) |arg, i| {
        if (i != 0) std.debug.print(" ", .{});
        std.debug.print("{s}", .{arg});
    }
    std.debug.print("\n", .{});
    if (stderr) |s| {
        std.debug.print("Output:\n==========\n{s}\n==========\n", .{s});
    }
}

fn fillInstallations(
    installs: *[2]std.zig.WindowsSdk.Installation,
    sdk: std.zig.WindowsSdk,
) []std.zig.WindowsSdk.Installation {
    var installs_len: usize = 0;
    if (sdk.windows10sdk) |windows10sdk| {
        installs[installs_len] = windows10sdk;
        installs_len += 1;
    }
    if (sdk.windows81sdk) |windows81sdk| {
        installs[installs_len] = windows81sdk;
        installs_len += 1;
    }
    return installs[0..installs_len];
}

const inf_loop_env_key = "ZIG_IS_DETECTING_LIBC_PATHS";

fn appendCcExe(
    args: *std.array_list.Managed([]const u8),
    skip_cc_env_var: bool,
    environ_map: *const Environ.Map,
) !void {
    const default_cc_exe = if (is_windows) "cc.exe" else "cc";
    try args.ensureUnusedCapacity(1);
    if (skip_cc_env_var) {
        args.appendAssumeCapacity(default_cc_exe);
        return;
    }
    const cc_env_var = std.zig.EnvVar.CC.get(environ_map) orelse {
        args.appendAssumeCapacity(default_cc_exe);
        return;
    };
    // Respect space-separated flags to the C compiler.
    var it = std.mem.tokenizeScalar(u8, cc_env_var, ' ');
    while (it.next()) |arg| {
        try args.append(arg);
    }
}

/// These are basenames. This data is produced with a pure function. See also
/// `CsuPaths`.
pub const CrtBasenames = struct {
    crt0: ?[]const u8 = null,
    crti: ?[]const u8 = null,
    crtbegin: ?[]const u8 = null,
    crtend: ?[]const u8 = null,
    crtn: ?[]const u8 = null,

    pub const GetArgs = struct {
        target: *const std.Target,
        link_libc: bool,
        output_mode: std.lang.OutputMode,
        link_mode: std.lang.LinkMode,
        pie: bool,
    };

    /// Determine file system path names of C runtime startup objects for supported
    /// link modes.
    pub fn get(args: GetArgs) CrtBasenames {
        // crt objects are only required for libc.
        if (!args.link_libc) return .{};

        // Flatten crt cases.
        const mode: enum {
            dynamic_lib,
            dynamic_exe,
            dynamic_pie,
            static_exe,
            static_pie,
        } = switch (args.output_mode) {
            .Obj => return .{},
            .Lib => switch (args.link_mode) {
                .dynamic => .dynamic_lib,
                .static => return .{},
            },
            .Exe => switch (args.link_mode) {
                .dynamic => if (args.pie) .dynamic_pie else .dynamic_exe,
                .static => if (args.pie) .static_pie else .static_exe,
            },
        };

        const target = args.target;

        if (target.abi.isAndroid()) return switch (mode) {
            .dynamic_lib => .{
                .crtbegin = "crtbegin_so.o",
                .crtend = "crtend_so.o",
            },
            .dynamic_exe, .dynamic_pie => .{
                .crtbegin = "crtbegin_dynamic.o",
                .crtend = "crtend_android.o",
            },
            .static_exe, .static_pie => .{
                .crtbegin = "crtbegin_static.o",
                .crtend = "crtend_android.o",
            },
        };

        return switch (target.os.tag) {
            .linux => switch (mode) {
                .dynamic_lib => .{
                    .crti = "crti.o",
                    .crtbegin = "crtbeginS.o",
                    .crtend = "crtendS.o",
                    .crtn = "crtn.o",
                },
                .dynamic_exe => .{
                    .crt0 = "crt1.o",
                    .crti = "crti.o",
                    .crtbegin = "crtbegin.o",
                    .crtend = "crtend.o",
                    .crtn = "crtn.o",
                },
                .dynamic_pie => .{
                    .crt0 = "Scrt1.o",
                    .crti = "crti.o",
                    .crtbegin = "crtbeginS.o",
                    .crtend = "crtendS.o",
                    .crtn = "crtn.o",
                },
                .static_exe => .{
                    .crt0 = "crt1.o",
                    .crti = "crti.o",
                    .crtbegin = "crtbegin.o",
                    .crtend = "crtend.o",
                    .crtn = "crtn.o",
                },
                .static_pie => .{
                    .crt0 = "rcrt1.o",
                    .crti = "crti.o",
                    .crtbegin = "crtbeginS.o",
                    .crtend = "crtendS.o",
                    .crtn = "crtn.o",
                },
            },
            .dragonfly => switch (mode) {
                .dynamic_lib => .{
                    .crti = "crti.o",
                    .crtbegin = "crtbeginS.o",
                    .crtend = "crtendS.o",
                    .crtn = "crtn.o",
                },
                .dynamic_exe => .{
                    .crt0 = "crt1.o",
                    .crti = "crti.o",
                    .crtbegin = "crtbegin.o",
                    .crtend = "crtend.o",
                    .crtn = "crtn.o",
                },
                .dynamic_pie => .{
                    .crt0 = "Scrt1.o",
                    .crti = "crti.o",
                    .crtbegin = "crtbeginS.o",
                    .crtend = "crtendS.o",
                    .crtn = "crtn.o",
                },
                .static_exe => .{
                    .crt0 = "crt1.o",
                    .crti = "crti.o",
                    .crtbegin = "crtbegin.o",
                    .crtend = "crtend.o",
                    .crtn = "crtn.o",
                },
                .static_pie => .{
                    .crt0 = "Scrt1.o",
                    .crti = "crti.o",
                    .crtbegin = "crtbeginS.o",
                    .crtend = "crtendS.o",
                    .crtn = "crtn.o",
                },
            },
            .freebsd => switch (mode) {
                .dynamic_lib => .{
                    .crti = "crti.o",
                    .crtbegin = "crtbeginS.o",
                    .crtend = "crtendS.o",
                    .crtn = "crtn.o",
                },
                .dynamic_exe => .{
                    .crt0 = "crt1.o",
                    .crti = "crti.o",
                    .crtbegin = "crtbegin.o",
                    .crtend = "crtend.o",
                    .crtn = "crtn.o",
                },
                .dynamic_pie => .{
                    .crt0 = "Scrt1.o",
                    .crti = "crti.o",
                    .crtbegin = "crtbeginS.o",
                    .crtend = "crtendS.o",
                    .crtn = "crtn.o",
                },
                .static_exe => .{
                    .crt0 = "crt1.o",
                    .crti = "crti.o",
                    .crtbegin = "crtbeginT.o",
                    .crtend = "crtend.o",
                    .crtn = "crtn.o",
                },
                .static_pie => .{
                    .crt0 = "Scrt1.o",
                    .crti = "crti.o",
                    .crtbegin = "crtbeginS.o",
                    .crtend = "crtendS.o",
                    .crtn = "crtn.o",
                },
            },
            .netbsd => switch (mode) {
                .dynamic_lib => .{
                    .crti = "crti.o",
                    .crtbegin = "crtbeginS.o",
                    .crtend = "crtendS.o",
                    .crtn = "crtn.o",
                },
                .dynamic_exe => .{
                    .crt0 = "crt0.o",
                    .crti = "crti.o",
                    .crtbegin = "crtbegin.o",
                    .crtend = "crtend.o",
                    .crtn = "crtn.o",
                },
                .dynamic_pie => .{
                    .crt0 = "crt0.o",
                    .crti = "crti.o",
                    .crtbegin = "crtbeginS.o",
                    .crtend = "crtendS.o",
                    .crtn = "crtn.o",
                },
                .static_exe => .{
                    .crt0 = "crt0.o",
                    .crti = "crti.o",
                    .crtbegin = "crtbeginT.o",
                    .crtend = "crtend.o",
                    .crtn = "crtn.o",
                },
                .static_pie => .{
                    .crt0 = "crt0.o",
                    .crti = "crti.o",
                    .crtbegin = "crtbeginT.o",
                    .crtend = "crtendS.o",
                    .crtn = "crtn.o",
                },
            },
            .openbsd => switch (mode) {
                .dynamic_lib => .{
                    .crtbegin = "crtbeginS.o",
                    .crtend = "crtendS.o",
                },
                .dynamic_exe, .dynamic_pie => .{
                    .crt0 = "crt0.o",
                    .crtbegin = "crtbegin.o",
                    .crtend = "crtend.o",
                },
                .static_exe, .static_pie => .{
                    .crt0 = "rcrt0.o",
                    .crtbegin = "crtbegin.o",
                    .crtend = "crtend.o",
                },
            },
            .haiku => switch (mode) {
                .dynamic_lib => .{
                    .crti = "crti.o",
                    .crtbegin = "crtbeginS.o",
                    .crtend = "crtendS.o",
                    .crtn = "crtn.o",
                },
                .dynamic_exe => .{
                    .crt0 = "start_dyn.o",
                    .crti = "crti.o",
                    .crtbegin = "crtbegin.o",
                    .crtend = "crtend.o",
                    .crtn = "crtn.o",
                },
                .dynamic_pie => .{
                    .crt0 = "start_dyn.o",
                    .crti = "crti.o",
                    .crtbegin = "crtbeginS.o",
                    .crtend = "crtendS.o",
                    .crtn = "crtn.o",
                },
                .static_exe => .{
                    .crt0 = "start_dyn.o",
                    .crti = "crti.o",
                    .crtbegin = "crtbegin.o",
                    .crtend = "crtend.o",
                    .crtn = "crtn.o",
                },
                .static_pie => .{
                    .crt0 = "start_dyn.o",
                    .crti = "crti.o",
                    .crtbegin = "crtbeginS.o",
                    .crtend = "crtendS.o",
                    .crtn = "crtn.o",
                },
            },
            .illumos => switch (mode) {
                .dynamic_lib => .{
                    .crti = "crti.o",
                    .crtn = "crtn.o",
                },
                .dynamic_exe, .dynamic_pie => .{
                    .crt0 = "crt1.o",
                    .crti = "crti.o",
                    .crtn = "crtn.o",
                },
                .static_exe, .static_pie => .{},
            },
            .serenity => switch (mode) {
                .dynamic_lib => .{
                    .crtbegin = "crtbeginS.o",
                    .crtend = "crtendS.o",
                },
                .dynamic_exe, .static_exe => .{
                    .crt0 = "crt0.o",
                    .crtbegin = "crtbegin.o",
                    .crtend = "crtend.o",
                },
                .dynamic_pie, .static_pie => .{
                    .crt0 = "crt0.o",
                    .crtbegin = "crtbeginS.o",
                    .crtend = "crtendS.o",
                },
            },
            else => .{},
        };
    }
};

pub const CrtPaths = struct {
    crt0: ?Path = null,
    crti: ?Path = null,
    crtbegin: ?Path = null,
    crtend: ?Path = null,
    crtn: ?Path = null,
};

pub fn resolveCrtPaths(
    lci: LibCInstallation,
    arena: Allocator,
    crt_basenames: CrtBasenames,
    target: *const std.Target,
) error{ OutOfMemory, LibCInstallationMissingCcDir, LibCInstallationMissingCrtDir }!CrtPaths {
    const crt_dir_path: Path = .{
        .root_dir = Cache.Directory.cwd(),
        .sub_path = lci.crt_dir orelse return error.LibCInstallationMissingCrtDir,
    };

    switch (target.os.tag) {
        .dragonfly => {
            const gccv: []const u8 = if (target.os.version_range.semver.isAtLeast(.{
                .major = 5,
                .minor = 4,
                .patch = 0,
            }) orelse true) "gcc80" else "gcc54";
            return .{
                .crt0 = if (crt_basenames.crt0) |basename| try crt_dir_path.join(arena, basename) else null,
                .crti = if (crt_basenames.crti) |basename| try crt_dir_path.join(arena, basename) else null,
                .crtbegin = if (crt_basenames.crtbegin) |basename| .{
                    .root_dir = crt_dir_path.root_dir,
                    .sub_path = try fs.path.join(arena, &.{ crt_dir_path.sub_path, gccv, basename }),
                } else null,
                .crtend = if (crt_basenames.crtend) |basename| .{
                    .root_dir = crt_dir_path.root_dir,
                    .sub_path = try fs.path.join(arena, &.{ crt_dir_path.sub_path, gccv, basename }),
                } else null,
                .crtn = if (crt_basenames.crtn) |basename| try crt_dir_path.join(arena, basename) else null,
            };
        },
        .haiku, .serenity, .linux => {
            const cc_dir_path: Path = .{
                .root_dir = Cache.Directory.cwd(),
                .sub_path = lci.cc_dir orelse return error.LibCInstallationMissingCcDir,
            };
            return .{
                .crt0 = if (crt_basenames.crt0) |basename| try crt_dir_path.join(arena, basename) else null,
                .crti = if (crt_basenames.crti) |basename| try crt_dir_path.join(arena, basename) else null,
                .crtbegin = if (crt_basenames.crtbegin) |basename| try cc_dir_path.join(arena, basename) else null,
                .crtend = if (crt_basenames.crtend) |basename| try cc_dir_path.join(arena, basename) else null,
                .crtn = if (crt_basenames.crtn) |basename| try crt_dir_path.join(arena, basename) else null,
            };
        },
        else => {
            return .{
                .crt0 = if (crt_basenames.crt0) |basename| try crt_dir_path.join(arena, basename) else null,
                .crti = if (crt_basenames.crti) |basename| try crt_dir_path.join(arena, basename) else null,
                .crtbegin = if (crt_basenames.crtbegin) |basename| try crt_dir_path.join(arena, basename) else null,
                .crtend = if (crt_basenames.crtend) |basename| try crt_dir_path.join(arena, basename) else null,
                .crtn = if (crt_basenames.crtn) |basename| try crt_dir_path.join(arena, basename) else null,
            };
        },
    }
}

pub fn addToHash(opt_lci: ?*const LibCInstallation, hh: *Cache.HashHelper, abi: std.Target.Abi) void {
    const lci = opt_lci orelse return hh.add(false);
    hh.add(true);
    hh.addOptionalBytes(lci.crt_dir);
    switch (abi) {
        .msvc, .itanium => {
            hh.addOptionalBytes(lci.msvc_lib_dir);
            hh.addOptionalBytes(lci.kernel32_lib_dir);
        },
        else => {},
    }
}

test "parseContents duplicate key frees prior allocation without leaking" {
    const testing = std.testing;
    const linux_os: std.Target.Os = .{ .tag = .linux, .version_range = .default(.x86_64, .linux, .gnu) };
    const linux_target: std.Target = .{
        .cpu = std.Target.Cpu.baseline(.x86_64, linux_os),
        .os = linux_os,
        .abi = .gnu,
        .ofmt = .elf,
        .dynamic_linker = .none,
    };
    const dup_contents =
        \\include_dir=/old/include
        \\include_dir=/new/include
        \\sys_include_dir=/sys/include
        \\cc_dir=/cc
        \\crt_dir=/crt
        \\msvc_lib_dir=
        \\kernel32_lib_dir=
        \\darwin_sdk_dir=
        \\
    ;
    var parsed = try parseContents(testing.allocator, dup_contents, &linux_target, false);
    defer parsed.deinit(testing.allocator);
    try testing.expectEqualStrings("/new/include", parsed.include_dir.?);
}

test "validateCachedNative checks Windows vcruntime.h and Haiku cc_dir" {
    const testing = std.testing;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    const base_path = try tmp.dir.realPathFileAlloc(io, ".", testing.allocator);
    defer testing.allocator.free(base_path);

    // Windows layout: ucrt (stdlib.h + ucrt.lib), msvc (vcruntime.h + vcruntime.lib), um (kernel32.lib)
    try tmp.dir.createDirPath(io, "win/ucrt_inc");
    try tmp.dir.createDirPath(io, "win/msvc_inc");
    try tmp.dir.createDirPath(io, "win/ucrt_lib");
    try tmp.dir.createDirPath(io, "win/msvc_lib");
    try tmp.dir.createDirPath(io, "win/um_lib");
    try tmp.dir.writeFile(io, .{ .sub_path = "win/ucrt_inc/stdlib.h", .data = "" });
    try tmp.dir.writeFile(io, .{ .sub_path = "win/msvc_inc/vcruntime.h", .data = "" });
    try tmp.dir.writeFile(io, .{ .sub_path = "win/ucrt_lib/ucrt.lib", .data = "" });
    try tmp.dir.writeFile(io, .{ .sub_path = "win/msvc_lib/vcruntime.lib", .data = "" });
    try tmp.dir.writeFile(io, .{ .sub_path = "win/um_lib/kernel32.lib", .data = "" });

    const win_inc = try fs.path.join(testing.allocator, &.{ base_path, "win/ucrt_inc" });
    defer testing.allocator.free(win_inc);
    const win_sys = try fs.path.join(testing.allocator, &.{ base_path, "win/msvc_inc" });
    defer testing.allocator.free(win_sys);
    const win_crt = try fs.path.join(testing.allocator, &.{ base_path, "win/ucrt_lib" });
    defer testing.allocator.free(win_crt);
    const win_msvc = try fs.path.join(testing.allocator, &.{ base_path, "win/msvc_lib" });
    defer testing.allocator.free(win_msvc);
    const win_k32 = try fs.path.join(testing.allocator, &.{ base_path, "win/um_lib" });
    defer testing.allocator.free(win_k32);

    const win_os: std.Target.Os = .{ .tag = .windows, .version_range = .{ .windows = .{ .min = .win10, .max = .win10 } } };
    const win_target: std.Target = .{
        .cpu = std.Target.Cpu.baseline(.x86_64, win_os),
        .os = win_os,
        .abi = .msvc,
        .ofmt = .coff,
        .dynamic_linker = .none,
    };
    const win_lci: LibCInstallation = .{
        .include_dir = win_inc,
        .sys_include_dir = win_sys,
        .crt_dir = win_crt,
        .msvc_lib_dir = win_msvc,
        .kernel32_lib_dir = win_k32,
    };
    try testing.expect(validateCachedNative(win_lci, io, &win_target));
    // Deleting vcruntime.h must invalidate the cached Windows installation.
    try tmp.dir.deleteFile(io, "win/msvc_inc/vcruntime.h");
    try testing.expect(!validateCachedNative(win_lci, io, &win_target));

    // Haiku layout: posix/stdlib.h, errno.h, crt_dir, and cc_dir/crtbeginS.o
    try tmp.dir.createDirPath(io, "haiku/inc/posix");
    try tmp.dir.createDirPath(io, "haiku/crt");
    try tmp.dir.createDirPath(io, "haiku/cc");
    try tmp.dir.writeFile(io, .{ .sub_path = "haiku/inc/posix/stdlib.h", .data = "" });
    try tmp.dir.writeFile(io, .{ .sub_path = "haiku/inc/errno.h", .data = "" });
    const h_inc = try fs.path.join(testing.allocator, &.{ base_path, "haiku/inc" });
    defer testing.allocator.free(h_inc);
    const h_crt = try fs.path.join(testing.allocator, &.{ base_path, "haiku/crt" });
    defer testing.allocator.free(h_crt);
    const h_cc = try fs.path.join(testing.allocator, &.{ base_path, "haiku/cc" });
    defer testing.allocator.free(h_cc);

    const haiku_os: std.Target.Os = .{ .tag = .haiku, .version_range = .{ .none = {} } };
    const haiku_target: std.Target = .{
        .cpu = std.Target.Cpu.baseline(.x86_64, haiku_os),
        .os = haiku_os,
        .abi = .gnu,
        .ofmt = .elf,
        .dynamic_linker = .none,
    };
    const haiku_lci: LibCInstallation = .{
        .include_dir = h_inc,
        .sys_include_dir = h_inc,
        .crt_dir = h_crt,
        .cc_dir = h_cc,
    };
    // Missing crtbeginS.o in cc_dir must fail validation.
    try testing.expect(!validateCachedNative(haiku_lci, io, &haiku_target));
    try tmp.dir.writeFile(io, .{ .sub_path = "haiku/cc/crtbeginS.o", .data = "" });
    try testing.expect(validateCachedNative(haiku_lci, io, &haiku_target));
}

test "computeNativeCacheKey invalidates on Nix env vars, multi-token CC, and non-executable PATH shadow" {
    const testing = std.testing;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    const base_path = try tmp.dir.realPathFileAlloc(io, ".", testing.allocator);
    defer testing.allocator.free(base_path);

    const linux_os: std.Target.Os = .{ .tag = .linux, .version_range = .default(.x86_64, .linux, .gnu) };
    const linux_target: std.Target = .{
        .cpu = std.Target.Cpu.baseline(.x86_64, linux_os),
        .os = linux_os,
        .abi = .gnu,
        .ofmt = .elf,
        .dynamic_linker = .none,
    };

    // 1. NIX_CFLAGS_COMPILE changes cache key.
    var env1: Environ.Map = .init(testing.allocator);
    defer env1.deinit();
    const k1 = try computeNativeCacheKey(testing.allocator, io, .{ .target = &linux_target, .environ_map = &env1 });
    try env1.put("NIX_CFLAGS_COMPILE", "-isystem /nix/store/foo/include");
    const k2 = try computeNativeCacheKey(testing.allocator, io, .{ .target = &linux_target, .environ_map = &env1 });
    try testing.expect(!std.mem.eql(u8, &k1, &k2));

    // 2. Multi-token CC with flag before compiler: `ccache -M 5G <real_cc>` must hash `<real_cc>`.
    if (builtin.os.tag != .windows) {
        try tmp.dir.createDirPath(io, "bin1");
        try tmp.dir.createDirPath(io, "bin2");
        {
            const f = try tmp.dir.createFile(io, "bin1/fake_wrap", .{ .permissions = .fromMode(0o755) });
            defer f.close(io);
            try f.writePositionalAll(io, "#!/bin/sh\n", 0);
        }
        {
            const f = try tmp.dir.createFile(io, "bin1/real_cc", .{ .permissions = .fromMode(0o755) });
            defer f.close(io);
            try f.writePositionalAll(io, "#!/bin/sh\n# v1\n", 0);
        }
        const wrap_path = try fs.path.join(testing.allocator, &.{ base_path, "bin1/fake_wrap" });
        defer testing.allocator.free(wrap_path);
        const cc_path = try fs.path.join(testing.allocator, &.{ base_path, "bin1/real_cc" });
        defer testing.allocator.free(cc_path);
        const cc_val = try std.fmt.allocPrint(testing.allocator, "{s} -M 5G {s}", .{ wrap_path, cc_path });
        defer testing.allocator.free(cc_val);

        var env_cc: Environ.Map = .init(testing.allocator);
        defer env_cc.deinit();
        try env_cc.put("CC", cc_val);
        const kc1 = try computeNativeCacheKey(testing.allocator, io, .{ .target = &linux_target, .environ_map = &env_cc });

        // Change size of real_cc -> must invalidate key even though it is token #3 after flags!
        {
            const f = try tmp.dir.createFile(io, "bin1/real_cc", .{ .truncate = true, .permissions = .fromMode(0o755) });
            defer f.close(io);
            try f.writePositionalAll(io, "#!/bin/sh\n# v2 with larger payload size\n", 0);
        }
        const kc2 = try computeNativeCacheKey(testing.allocator, io, .{ .target = &linux_target, .environ_map = &env_cc });
        try testing.expect(!std.mem.eql(u8, &kc1, &kc2));

        // 3. Non-executable file earlier in PATH must NOT shadow executable cc later in PATH.
        {
            const f = try tmp.dir.createFile(io, "bin1/cc", .{ .permissions = .fromMode(0o644) });
            defer f.close(io);
            try f.writePositionalAll(io, "not executable", 0);
        }
        {
            const f = try tmp.dir.createFile(io, "bin2/cc", .{ .permissions = .fromMode(0o755) });
            defer f.close(io);
            try f.writePositionalAll(io, "#!/bin/sh\n# exec v1\n", 0);
        }
        const path_val = try std.fmt.allocPrint(testing.allocator, "{s}/bin1:{s}/bin2", .{ base_path, base_path });
        defer testing.allocator.free(path_val);
        var env_path: Environ.Map = .init(testing.allocator);
        defer env_path.deinit();
        try env_path.put("PATH", path_val);
        const kp1 = try computeNativeCacheKey(testing.allocator, io, .{ .target = &linux_target, .environ_map = &env_path });

        // Modifying bin2/cc must change key (proving bin1/cc did not shadow it).
        {
            const f = try tmp.dir.createFile(io, "bin2/cc", .{ .truncate = true, .permissions = .fromMode(0o755) });
            defer f.close(io);
            try f.writePositionalAll(io, "#!/bin/sh\n# exec v2 larger\n", 0);
        }
        const kp2 = try computeNativeCacheKey(testing.allocator, io, .{ .target = &linux_target, .environ_map = &env_path });
        try testing.expect(!std.mem.eql(u8, &kp1, &kp2));
    }
}

test "tryLoadCachedNative and saveCachedNative roundtrip, corrupt recovery, and sentinel invalidation" {
    const testing = std.testing;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    const base_path = try tmp.dir.realPathFileAlloc(io, ".", testing.allocator);
    defer testing.allocator.free(base_path);

    try tmp.dir.createDirPath(io, "inc/sys");
    try tmp.dir.createDirPath(io, "crt");
    try tmp.dir.createDirPath(io, "cc");
    try tmp.dir.createDirPath(io, "cache");
    try tmp.dir.writeFile(io, .{ .sub_path = "inc/stdlib.h", .data = "" });
    try tmp.dir.writeFile(io, .{ .sub_path = "inc/sys/errno.h", .data = "" });
    try tmp.dir.writeFile(io, .{ .sub_path = "crt/crt1.o", .data = "" });
    try tmp.dir.writeFile(io, .{ .sub_path = "cc/crtbeginS.o", .data = "" });

    const inc_dir = try fs.path.join(testing.allocator, &.{ base_path, "inc" });
    defer testing.allocator.free(inc_dir);
    const crt_dir = try fs.path.join(testing.allocator, &.{ base_path, "crt" });
    defer testing.allocator.free(crt_dir);
    const cc_dir = try fs.path.join(testing.allocator, &.{ base_path, "cc" });
    defer testing.allocator.free(cc_dir);

    var cache_handle = try tmp.dir.openDir(io, "cache", .{});
    defer cache_handle.close(io);
    const cache_dir: Cache.Directory = .{ .path = null, .handle = cache_handle };

    const linux_os: std.Target.Os = .{ .tag = .linux, .version_range = .default(.x86_64, .linux, .gnu) };
    const linux_target: std.Target = .{
        .cpu = std.Target.Cpu.baseline(.x86_64, linux_os),
        .os = linux_os,
        .abi = .gnu,
        .ofmt = .elf,
        .dynamic_linker = .none,
    };

    // Miss on empty cache.
    try testing.expect(tryLoadCachedNative(testing.allocator, io, cache_dir, "entry.txt", &linux_target) == null);

    // Save + roundtrip hit.
    const lci: LibCInstallation = .{
        .include_dir = inc_dir,
        .sys_include_dir = inc_dir,
        .crt_dir = crt_dir,
        .cc_dir = cc_dir,
    };
    saveCachedNative(testing.allocator, io, cache_dir, "entry.txt", lci);
    var loaded = tryLoadCachedNative(testing.allocator, io, cache_dir, "entry.txt", &linux_target) orelse return error.TestUnexpectedResult;
    defer loaded.deinit(testing.allocator);
    try testing.expectEqualStrings(inc_dir, loaded.include_dir.?);
    try testing.expectEqualStrings(crt_dir, loaded.crt_dir.?);
    try testing.expectEqualStrings(cc_dir, loaded.cc_dir.?);

    // Corrupt cache file returns null with zero leak.
    try cache_handle.writeFile(io, .{ .sub_path = "corrupt.txt", .data = "include_dir=/a\ninclude_dir=/b\ngarbage\n" });
    try testing.expect(tryLoadCachedNative(testing.allocator, io, cache_dir, "corrupt.txt", &linux_target) == null);

    // Deleting sentinel invalidates cached entry.
    try tmp.dir.deleteFile(io, "cc/crtbeginS.o");
    try testing.expect(tryLoadCachedNative(testing.allocator, io, cache_dir, "entry.txt", &linux_target) == null);
}
