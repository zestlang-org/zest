//! `zest init` — Instant in-process package scaffolding.
//!
//! Why: Previously `zest init` routed through `jitCmd(..., Maker.zig)`, which
//! triggered a ~27 s cold-cache compilation of `Maker.zig` (pulling in
//! `std.http`, TLS, tar/xz, and `std.Build`) just to write four starter files.
//! Running `init` directly inside the compiler binary eliminates the JIT build
//! entirely and completes in a few milliseconds even with a cold cache.
//!
//! How:
//! - All pure logic (CLI flag scanning, directory-name sanitization, CRC32
//!   package fingerprint generation/formatting, and template placeholder
//!   expansion) lives in the `-fzest`-verified Core Zest module
//!   `src/zest_init_core.zest`.
//! - This thin `.zig` substrate resolves `cwd` and `zig_lib` (without touching
//!   global or local build caches), generates cryptographic randomness for the
//!   package ID via `std.Random.IoSource`, reads template files from
//!   `lib/init` or `lib/init-zest`, and writes outputs atomically using
//!   `exclusive = true` (`O_CREAT | O_EXCL`) so existing user files are never
//!   clobbered.

const builtin = @import("builtin");
const native_os = builtin.os.tag;

const std = @import("std");
const Io = std.Io;
const Dir = Io.Dir;
const process = std.process;
const Allocator = std.mem.Allocator;
const Cache = std.Build.Cache;
const EnvVar = std.zig.EnvVar;
const fatal = std.process.fatal;

pub const core = @import("zest_init_core.zest");

test {
    _ = core;
}

const s = Dir.path.sep_str;

/// Template file list for default `zest init` (`lib/init/`).
pub const example_template_paths = [_][]const u8{
    core.build_zig_basename,
    core.manifest_basename,
    "src" ++ s ++ "main.zig",
    "src" ++ s ++ "root.zig",
};

/// Template file list for `zest init --zest` / `-z` (`lib/init-zest/`).
pub const zest_template_paths = [_][]const u8{
    core.zest_build_basename,
    core.zest_manifest_basename,
    "src" ++ s ++ "main.zest",
    "src" ++ s ++ "root.zest",
};

/// Maximum template file size accepted from `lib/init*` (matches `Maker.zig`).
const max_template_bytes: usize = 10 * 1024 * 1024;

/// Controls whether `initTemplateDir` emits status lines to stderr.
pub const LogMode = enum {
    stderr,
    silent,
};

/// Validated execution options produced by `parseCliArgs`.
pub const RunOptions = struct {
    template: core.TemplateKind,
    /// Optional `--zig-lib=<path>` override stripped when present as the first
    /// argument (matching `src/main.zig:jitCmdInner`), taking precedence over
    /// `ZIG_LIB_DIR` and self-executable discovery.
    override_zig_lib: ?[]const u8 = null,
};

/// Parsed CLI action returned by `parseCliArgs`.
pub const ParsedCli = union(enum) {
    run: RunOptions,
    help,
    unrecognized_flag: []const u8,
    unexpected_arg: []const u8,
};

/// Summary of files processed by `initTemplateDir`.
pub const TemplateInitReport = struct {
    created_count: usize = 0,
    preserved_count: usize = 0,
    failed_count: usize = 0,
};

/// Fatal failure detail from `initTemplateDir` (matching `Maker.zig` error sites).
pub const TemplateInitFailure = union(enum) {
    make_dir: struct {
        path: []const u8,
        err: anyerror,
    },
    read_template: struct {
        path: []const u8,
        err: anyerror,
    },
};

/// Outcome of `initMinimalDir`, distinguishing fatal manifest collisions from
/// non-fatal preservation of an existing `build.zig`.
pub const MinimalOutcome = union(enum) {
    created_both,
    preserved_build_zig,
    manifest_already_exists,
    manifest_create_failed: anyerror,
    build_zig_create_failed: anyerror,
};

/// Emits an `info:` log line to stderr unconditionally (including in
/// `ReleaseSmall` builds where `std.options.log_level` is `.err`), matching
/// `Maker.zig`'s stderr formatting and TTY color handling.
fn emitInfo(log_mode: LogMode, comptime format: []const u8, args: anytype) void {
    switch (log_mode) {
        .stderr => std.log.defaultLog(.info, .default, format, args),
        .silent => {},
    }
}

/// Emits an `error:` log line to stderr unconditionally, matching `Maker.zig`.
fn emitErr(log_mode: LogMode, comptime format: []const u8, args: anytype) void {
    switch (log_mode) {
        .stderr => std.log.defaultLog(.err, .default, format, args),
        .silent => {},
    }
}

/// Parses `zest init` CLI arguments via `core.ArgParser` with exact
/// left-to-right precedence matching `Maker.zig:cmdInit` and `jitCmdInner`'s
/// optional leading `--zig-lib=<path>` override.
pub fn parseCliArgs(args: []const []const u8) ParsedCli {
    var override_zig_lib: ?[]const u8 = null;
    var rest = args;
    if (rest.len != 0) {
        if (std.mem.cutPrefix(u8, rest[0], "--zig-lib=")) |path| {
            override_zig_lib = path;
            rest = rest[1..];
        }
    }

    var parser: core.ArgParser = .{};
    for (rest) |arg| {
        switch (parser.feed(arg)) {
            .accepted => {},
            .help => return .help,
            .unrecognized_flag => return .{ .unrecognized_flag = arg },
            .unexpected_arg => return .{ .unexpected_arg = arg },
        }
    }
    return .{ .run = .{
        .template = parser.template,
        .override_zig_lib = override_zig_lib,
    } };
}

/// Renders and exclusively writes each file in `template_paths` from
/// `template_dir` into `out_dir`.
///
/// How: Reuses a single contiguous expansion buffer across all template files
/// and uses atomic exclusive file creation (`O_CREAT | O_EXCL`) so existing
/// user files are preserved without TOCTOU races.
pub fn initTemplateDir(
    gpa: Allocator,
    io: Io,
    template_dir: Io.Dir,
    out_dir: Io.Dir,
    template_paths: []const []const u8,
    params: core.TemplateParams,
    log_mode: LogMode,
    failure_out: *?TemplateInitFailure,
) error{ OutOfMemory, InitFailed }!TemplateInitReport {
    failure_out.* = null;

    var expand_buf: std.ArrayList(u8) = .empty;
    defer expand_buf.deinit(gpa);

    var report: TemplateInitReport = .{};
    for (template_paths) |template_path| {
        if (Dir.path.dirname(template_path)) |dirname| {
            out_dir.createDirPath(io, dirname) catch |err| {
                failure_out.* = .{ .make_dir = .{ .path = dirname, .err = err } };
                return error.InitFailed;
            };
        }

        const contents = template_dir.readFileAlloc(
            io,
            template_path,
            gpa,
            .limited(max_template_bytes),
        ) catch |err| {
            failure_out.* = .{ .read_template = .{ .path = template_path, .err = err } };
            return error.InitFailed;
        };
        defer gpa.free(contents);

        const out_len = core.expandedLen(contents, params);
        expand_buf.clearRetainingCapacity();
        try expand_buf.resize(gpa, out_len);
        const written = core.expandTemplate(contents, params, expand_buf.items);
        std.debug.assert(written == out_len);

        if (out_dir.writeFile(io, .{
            .sub_path = template_path,
            .data = expand_buf.items[0..written],
            .flags = .{ .exclusive = true },
        })) |_| {
            emitInfo(log_mode, "created {s}", .{template_path});
            report.created_count += 1;
        } else |err| switch (err) {
            error.PathAlreadyExists => {
                emitInfo(log_mode, "preserving already existing file: {s}", .{template_path});
                report.preserved_count += 1;
            },
            else => {
                emitErr(log_mode, "unable to write {s}: {t}", .{ template_path, err });
                report.failed_count += 1;
            },
        }
    }

    if (report.created_count == template_paths.len) {
        emitInfo(log_mode, "see `zest build --help` for a menu of options", .{});
    }
    return report;
}

/// Writes the minimal `build.zig.zon` and stub `build.zig` into `out_dir`
/// using atomic exclusive file creation (`O_CREAT | O_EXCL`).
///
/// How: Matches `Maker.zig` exactly — a pre-existing `build.zig.zon` is
/// reported as `.manifest_already_exists` before touching `build.zig`, while a
/// pre-existing `build.zig` is preserved non-fatally (`.preserved_build_zig`).
pub fn initMinimalDir(
    gpa: Allocator,
    io: Io,
    out_dir: Io.Dir,
    params: core.TemplateParams,
) error{OutOfMemory}!MinimalOutcome {
    const zon_len = core.expandedLen(core.minimal_build_zig_zon_template, params);
    var stack_buf: [512]u8 = undefined;
    var heap_buf: ?[]u8 = null;
    defer if (heap_buf) |b| gpa.free(b);

    const zon_buf: []u8 = if (zon_len <= stack_buf.len)
        stack_buf[0..zon_len]
    else blk: {
        const b = try gpa.alloc(u8, zon_len);
        heap_buf = b;
        break :blk b;
    };

    const written = core.expandTemplate(core.minimal_build_zig_zon_template, params, zon_buf);
    std.debug.assert(written == zon_len);

    out_dir.writeFile(io, .{
        .sub_path = core.manifest_basename,
        .data = zon_buf[0..written],
        .flags = .{ .exclusive = true },
    }) catch |err| switch (err) {
        error.PathAlreadyExists => return .manifest_already_exists,
        else => return .{ .manifest_create_failed = err },
    };

    out_dir.writeFile(io, .{
        .sub_path = core.build_zig_basename,
        .data = core.minimal_build_zig,
        .flags = .{ .exclusive = true },
    }) catch |err| switch (err) {
        error.PathAlreadyExists => return .preserved_build_zig,
        else => return .{ .build_zig_create_failed = err },
    };

    return .created_both;
}

/// Ownership state of an opened `zig_lib` directory handle.
///
/// Why: On WASI, a borrowed preopen handle (`/lib`) must not be closed by us,
/// whereas handles opened via `openUnresolved` (`--zig-lib=` / `ZIG_LIB_DIR`)
/// or `findZigLibDirFromSelfExe` are owned and must always be closed — even on
/// WASI — to avoid descriptor leaks.
const HandleOwnership = enum {
    owned,
    borrowed_preopen,
};

/// Opened `zig_lib` directory paired with explicit handle ownership.
const OpenedZigLib = struct {
    dir: Cache.Directory,
    ownership: HandleOwnership,

    /// Closes the underlying directory handle iff owned by this caller.
    fn deinit(self: OpenedZigLib, io: Io) void {
        switch (self.ownership) {
            .owned => self.dir.handle.close(io),
            .borrowed_preopen => {},
        }
    }
};

/// Resolves and opens only the `zig_lib` directory (without creating or
/// opening global/local build caches) so `zest init` stays cache-free.
///
/// Precedence matches `jitCmdInner`: CLI `--zig-lib=` > `ZIG_LIB_DIR` > WASI
/// `/lib` preopen or self-executable discovery.
fn openZigLibDir(
    arena: Allocator,
    io: Io,
    cwd_path: []const u8,
    override_zig_lib: ?[]const u8,
    environ_map: *const process.Environ.Map,
    preopens: process.Preopens,
) OpenedZigLib {
    if (override_zig_lib orelse EnvVar.ZIG_LIB_DIR.get(environ_map)) |path| {
        return .{
            .dir = std.zig.Directories.openUnresolved(arena, io, cwd_path, path, .@"zig lib"),
            .ownership = .owned,
        };
    }
    if (native_os == .wasi) {
        return switch (preopens.get("/lib") orelse fatal("preopen not found: {q}", .{"/lib"})) {
            .file => fatal("preopen {q} is not a directory", .{"/lib"}),
            .dir => |d| .{
                .dir = .{ .path = "/lib", .handle = d },
                .ownership = .borrowed_preopen,
            },
        };
    }
    const self_exe_path = process.executablePathAlloc(io, arena) catch |err|
        fatal("unable to find zig self exe path: {t}", .{err});
    return .{
        .dir = std.zig.findZigLibDirFromSelfExe(arena, io, cwd_path, self_exe_path) catch |err|
            fatal("unable to find zig installation directory from executable path {q}: {t}", .{
                self_exe_path, err,
            }),
        .ownership = .owned,
    };
}

/// CLI entry point for `zest init`, invoked directly from `src/main.zig`.
///
/// Passes `zig_version` (`build_options.version`) and `zest_version`
/// (`build_options.zest_version`) rather than `builtin.zig_version_string` so
/// cross-stage compiler builds emit this compiler's own versions in
/// `.minimum_zig_version` and `.minimum_zest_version`, matching `Maker.zig`.
pub fn run(
    gpa: Allocator,
    arena: Allocator,
    io: Io,
    args: []const []const u8,
    environ_map: *const process.Environ.Map,
    preopens: process.Preopens,
    zig_version: []const u8,
    zest_version: []const u8,
) !void {
    const opts: RunOptions = switch (parseCliArgs(args)) {
        .run => |r| r,
        .help => {
            try Io.File.stdout().writeStreamingAll(io, core.usage_init);
            return process.cleanExit(io);
        },
        .unrecognized_flag => |arg| fatal("unrecognized parameter: {q}", .{arg}),
        .unexpected_arg => |arg| fatal("unexpected extra parameter: {q}", .{arg}),
    };

    const cwd_path = try std.zig.getResolvedCwd(io, arena);
    const cwd_basename = Dir.path.basename(cwd_path);
    const sanitized = core.sanitizeExampleName(cwd_basename);
    const root_name = sanitized.slice();

    const rng: std.Random.IoSource = .{ .io = io };
    const id = rng.interface().intRangeLessThan(u32, 1, 0xffffffff);
    const fingerprint = core.Fingerprint.fromIdAndName(id, root_name);

    var fp_buf: [18]u8 = undefined;
    const params: core.TemplateParams = .{
        .root_name = root_name,
        .fingerprint_hex = fingerprint.formatHex(&fp_buf),
        .zig_version = zig_version,
        .zest_version = core.stripBuildMetadata(zest_version),
    };

    switch (opts.template) {
        .example, .zest => {
            const sub_dir = opts.template.templateSubdir().?;
            const zig_lib = openZigLibDir(arena, io, cwd_path, opts.override_zig_lib, environ_map, preopens);
            defer zig_lib.deinit(io);

            const template_dir_path: Cache.Path = .{
                .root_dir = zig_lib.dir,
                .sub_path = sub_dir,
            };
            var template_dir = template_dir_path.root_dir.handle.openDir(io, template_dir_path.sub_path, .{}) catch |err|
                fatal("unable to open zig project template directory {f}: {t}", .{ template_dir_path, err });
            defer template_dir.close(io);

            const template_paths: []const []const u8 = switch (opts.template) {
                .example => &example_template_paths,
                .zest => &zest_template_paths,
                .minimal => unreachable,
            };

            var failure: ?TemplateInitFailure = null;
            _ = initTemplateDir(
                gpa,
                io,
                template_dir,
                Dir.cwd(),
                template_paths,
                params,
                .stderr,
                &failure,
            ) catch |err| switch (err) {
                error.InitFailed => switch (failure.?) {
                    .make_dir => |d| fatal("unable to make path {q}: {t}", .{ d.path, d.err }),
                    .read_template => |r| fatal("unable to read template file {q}: {t}", .{ r.path, r.err }),
                },
                else => |e| return e,
            };
            return process.cleanExit(io);
        },
        .minimal => {
            switch (try initMinimalDir(gpa, io, Dir.cwd(), params)) {
                .manifest_already_exists => fatal("refusing to overwrite {q}", .{core.manifest_basename}),
                .manifest_create_failed => |err| fatal("failed to create {q}: {t}", .{ core.manifest_basename, err }),
                .build_zig_create_failed => |err| fatal("failed to create {q}: {t}", .{ core.build_zig_basename, err }),
                .preserved_build_zig => {
                    emitInfo(.stderr, "successfully populated {q}, preserving existing {q}", .{
                        core.manifest_basename,
                        core.build_zig_basename,
                    });
                    return process.cleanExit(io);
                },
                .created_both => {
                    emitInfo(.stderr, "successfully populated {q} and {q}", .{
                        core.manifest_basename,
                        core.build_zig_basename,
                    });
                    return process.cleanExit(io);
                },
            }
        },
    }
}

test "parseCliArgs delegates to Core ArgParser with exact precedence" {
    const testing = std.testing;
    try testing.expectEqual(ParsedCli{ .run = .{ .template = .example } }, parseCliArgs(&.{}));
    try testing.expectEqual(ParsedCli{ .run = .{ .template = .zest } }, parseCliArgs(&.{"--zest"}));
    try testing.expectEqual(ParsedCli{ .run = .{ .template = .zest } }, parseCliArgs(&.{"-z"}));
    try testing.expectEqual(ParsedCli{ .run = .{ .template = .minimal } }, parseCliArgs(&.{"-m"}));
    try testing.expectEqual(ParsedCli{ .run = .{ .template = .minimal } }, parseCliArgs(&.{"--minimal"}));
    try testing.expectEqual(ParsedCli{ .run = .{ .template = .zest } }, parseCliArgs(&.{ "-m", "-z" }));
    try testing.expectEqual(ParsedCli.help, parseCliArgs(&.{ "--zest", "--help" }));

    switch (parseCliArgs(&.{ "--unknown", "-h" })) {
        .unrecognized_flag => |f| try testing.expectEqualStrings("--unknown", f),
        else => return error.TestUnexpectedResult,
    }
    switch (parseCliArgs(&.{"extra"})) {
        .unexpected_arg => |a| try testing.expectEqualStrings("extra", a),
        else => return error.TestUnexpectedResult,
    }
    // Leading --zig-lib= is accepted (parity with jitCmdInner); non-leading is rejected.
    switch (parseCliArgs(&.{"--zig-lib=/custom/lib"})) {
        .run => |opts| {
            try testing.expectEqual(core.TemplateKind.example, opts.template);
            try testing.expectEqualStrings("/custom/lib", opts.override_zig_lib.?);
        },
        else => return error.TestUnexpectedResult,
    }
    switch (parseCliArgs(&.{ "--zig-lib=/custom/lib", "--zest" })) {
        .run => |opts| {
            try testing.expectEqual(core.TemplateKind.zest, opts.template);
            try testing.expectEqualStrings("/custom/lib", opts.override_zig_lib.?);
        },
        else => return error.TestUnexpectedResult,
    }
    switch (parseCliArgs(&.{ "--zig-lib=/custom/lib", "-m" })) {
        .run => |opts| {
            try testing.expectEqual(core.TemplateKind.minimal, opts.template);
            try testing.expectEqualStrings("/custom/lib", opts.override_zig_lib.?);
        },
        else => return error.TestUnexpectedResult,
    }
    try testing.expectEqual(ParsedCli.help, parseCliArgs(&.{ "--zig-lib=/custom/lib", "-h" }));
    switch (parseCliArgs(&.{ "--zest", "--zig-lib=/custom/lib" })) {
        .unrecognized_flag => |f| try testing.expectEqualStrings("--zig-lib=/custom/lib", f),
        else => return error.TestUnexpectedResult,
    }
}

test "OpenedZigLib.deinit closes owned handles and preserves borrowed preopens" {
    const testing = std.testing;
    const io = testing.io;

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    // Borrowed preopen must not be closed by deinit (so tmp.cleanup still succeeds).
    const borrowed: OpenedZigLib = .{
        .dir = .{ .path = "/lib", .handle = tmp.dir },
        .ownership = .borrowed_preopen,
    };
    borrowed.deinit(io);
    try tmp.dir.writeFile(io, .{ .sub_path = "still_open.txt", .data = "ok" });

    // Owned handle is closed cleanly by deinit.
    const dup_handle = try tmp.dir.openDir(io, ".", .{});
    const owned: OpenedZigLib = .{
        .dir = .{ .path = ".", .handle = dup_handle },
        .ownership = .owned,
    };
    owned.deinit(io);
}

test "initTemplateDir writes default Zig starter files with sanitized name and valid fingerprint" {
    const testing = std.testing;
    const io = testing.io;
    const gpa = testing.allocator;

    var template_dir = try Io.Dir.cwd().openDir(io, "lib/init", .{});
    defer template_dir.close(io);

    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();

    const sanitized = core.sanitizeExampleName("my-demo app!");
    const fp = core.Fingerprint.fromIdAndName(0x2468ace0, sanitized.slice());
    try testing.expect(fp.isValid(sanitized.slice()));
    try testing.expect(fp.int() != 0);

    var fp_buf: [18]u8 = undefined;
    const fp_hex = fp.formatHex(&fp_buf);
    const params: core.TemplateParams = .{
        .root_name = sanitized.slice(),
        .fingerprint_hex = fp_hex,
        .zig_version = "0.17.1",
    };

    var failure: ?TemplateInitFailure = null;
    const rep = try initTemplateDir(gpa, io, template_dir, tmp.dir, &example_template_paths, params, .silent, &failure);
    try testing.expectEqual(@as(usize, 4), rep.created_count);
    try testing.expectEqual(@as(usize, 0), rep.preserved_count);
    try testing.expectEqual(@as(usize, 0), rep.failed_count);
    try testing.expect(failure == null);

    // Check every expected file exists and has placeholders substituted.
    for (example_template_paths) |path| {
        const content = try tmp.dir.readFileAlloc(io, path, gpa, .limited(1024 * 1024));
        defer gpa.free(content);
        try testing.expect(content.len > 0);
        try testing.expect(std.mem.indexOf(u8, content, "_NAME") == null);
        try testing.expect(std.mem.indexOf(u8, content, ".NAME") == null);
        try testing.expect(std.mem.indexOf(u8, content, ".FINGERPRINT") == null);
        try testing.expect(std.mem.indexOf(u8, content, "_ZIGVER") == null);
    }

    const zon = try tmp.dir.readFileAlloc(io, "build.zig.zon", gpa, .limited(64 * 1024));
    defer gpa.free(zon);
    try testing.expect(std.mem.indexOf(u8, zon, ".name = .my_demo_app,") != null);
    try testing.expect(std.mem.indexOf(u8, zon, fp_hex) != null);
    try testing.expect(std.mem.indexOf(u8, zon, ".minimum_zig_version = \"0.17.1\",") != null);
}

test "initTemplateDir writes Core Zest (--zest) starter files" {
    const testing = std.testing;
    const io = testing.io;
    const gpa = testing.allocator;

    var template_dir = try Io.Dir.cwd().openDir(io, "lib/init-zest", .{});
    defer template_dir.close(io);

    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();

    const sanitized = core.sanitizeExampleName("01-hello-zest");
    const fp = core.Fingerprint.fromIdAndName(0x13579bdf, sanitized.slice());
    var fp_buf: [18]u8 = undefined;
    const fp_hex = fp.formatHex(&fp_buf);

    const params: core.TemplateParams = .{
        .root_name = sanitized.slice(),
        .fingerprint_hex = fp_hex,
        .zig_version = "0.17.1",
        .zest_version = core.stripBuildMetadata("0.4.0-dev.3+zig.0.17.1"),
    };

    var failure: ?TemplateInitFailure = null;
    const rep = try initTemplateDir(gpa, io, template_dir, tmp.dir, &zest_template_paths, params, .silent, &failure);
    try testing.expectEqual(@as(usize, 4), rep.created_count);
    try testing.expectEqual(@as(usize, 0), rep.preserved_count);

    const build_zest = try tmp.dir.readFileAlloc(io, "build.zest", gpa, .limited(64 * 1024));
    defer gpa.free(build_zest);
    try testing.expect(std.mem.indexOf(u8, build_zest, "*std.zest.Build") != null);
    try testing.expect(std.mem.indexOf(u8, build_zest, "\"_01_hello_zest\"") != null);
    try testing.expect(std.mem.indexOf(u8, build_zest, "src/main.zest") != null);
    try testing.expect(std.mem.indexOf(u8, build_zest, "src/root.zest") != null);

    const main_zest = try tmp.dir.readFileAlloc(io, "src" ++ s ++ "main.zest", gpa, .limited(64 * 1024));
    defer gpa.free(main_zest);
    try testing.expect(std.mem.indexOf(u8, main_zest, "const _01_hello_zest = @import(\"_01_hello_zest\");") != null);

    const zon = try tmp.dir.readFileAlloc(io, "build.zest.zon", gpa, .limited(64 * 1024));
    defer gpa.free(zon);
    try testing.expect(std.mem.indexOf(u8, zon, ".name = ._01_hello_zest,") != null);
    try testing.expect(std.mem.indexOf(u8, zon, fp_hex) != null);
    try testing.expect(std.mem.indexOf(u8, zon, ".minimum_zest_version = \"0.4.0-dev.3\",") != null);
    try testing.expect(std.mem.indexOf(u8, zon, "_ZESTVER") == null);
}

test "initTemplateDir preserves existing files without clobbering" {
    const testing = std.testing;
    const io = testing.io;
    const gpa = testing.allocator;

    var template_dir = try Io.Dir.cwd().openDir(io, "lib/init-zest", .{});
    defer template_dir.close(io);

    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();

    // Seed pre-existing build.zest and src/main.zest that must not be clobbered.
    try tmp.dir.writeFile(io, .{ .sub_path = "build.zest", .data = "// custom build.zest\n" });
    try tmp.dir.createDirPath(io, "src");
    try tmp.dir.writeFile(io, .{ .sub_path = "src" ++ s ++ "main.zest", .data = "// custom main.zest\n" });

    const params: core.TemplateParams = .{
        .root_name = "keep_me",
        .fingerprint_hex = "0xabcdef12345678",
        .zig_version = "0.17.1",
        .zest_version = "0.4.0",
    };

    var failure: ?TemplateInitFailure = null;
    const rep = try initTemplateDir(gpa, io, template_dir, tmp.dir, &zest_template_paths, params, .silent, &failure);
    try testing.expectEqual(@as(usize, 2), rep.created_count);
    try testing.expectEqual(@as(usize, 2), rep.preserved_count);
    try testing.expectEqual(@as(usize, 0), rep.failed_count);

    // Existing files remain byte-for-byte untouched.
    const kept_build = try tmp.dir.readFileAlloc(io, "build.zest", gpa, .limited(1024));
    defer gpa.free(kept_build);
    try testing.expectEqualStrings("// custom build.zest\n", kept_build);

    const kept_main = try tmp.dir.readFileAlloc(io, "src" ++ s ++ "main.zest", gpa, .limited(1024));
    defer gpa.free(kept_main);
    try testing.expectEqualStrings("// custom main.zest\n", kept_main);

    // Missing files were created cleanly.
    const created_zon = try tmp.dir.readFileAlloc(io, "build.zest.zon", gpa, .limited(64 * 1024));
    defer gpa.free(created_zon);
    try testing.expect(std.mem.indexOf(u8, created_zon, ".name = .keep_me,") != null);
    try testing.expect(std.mem.indexOf(u8, created_zon, ".minimum_zest_version = \"0.4.0\",") != null);

    const created_root = try tmp.dir.readFileAlloc(io, "src" ++ s ++ "root.zest", gpa, .limited(64 * 1024));
    defer gpa.free(created_root);
    try testing.expect(std.mem.indexOf(u8, created_root, "sumRange") != null);
}

test "initMinimalDir creates files and enforces Maker.zig overwrite rules" {
    const testing = std.testing;
    const io = testing.io;
    const gpa = testing.allocator;

    const params: core.TemplateParams = .{
        .root_name = "mini_pkg",
        .fingerprint_hex = "0x123456789abcdef",
        .zig_version = "0.17.1",
    };

    // Case 1: Empty directory creates both files byte-for-byte matching Maker.zig.
    {
        var tmp = testing.tmpDir(.{ .iterate = true });
        defer tmp.cleanup();

        const out = try initMinimalDir(gpa, io, tmp.dir, params);
        try testing.expectEqual(MinimalOutcome.created_both, out);

        const zon = try tmp.dir.readFileAlloc(io, "build.zig.zon", gpa, .limited(4096));
        defer gpa.free(zon);
        try testing.expectEqualStrings(
            \\.{
            \\    .name = .mini_pkg,
            \\    .version = "0.0.1",
            \\    .minimum_zig_version = "0.17.1",
            \\    .paths = .{""},
            \\    .fingerprint = 0x123456789abcdef,
            \\}
            \\
        , zon);

        const build_zig = try tmp.dir.readFileAlloc(io, "build.zig", gpa, .limited(4096));
        defer gpa.free(build_zig);
        try testing.expectEqualStrings(core.minimal_build_zig, build_zig);
    }

    // Case 2: Pre-existing build.zig.zon refuses to overwrite and does not create build.zig.
    {
        var tmp = testing.tmpDir(.{ .iterate = true });
        defer tmp.cleanup();

        try tmp.dir.writeFile(io, .{ .sub_path = "build.zig.zon", .data = "// existing zon\n" });
        const out = try initMinimalDir(gpa, io, tmp.dir, params);
        try testing.expectEqual(MinimalOutcome.manifest_already_exists, out);

        const zon = try tmp.dir.readFileAlloc(io, "build.zig.zon", gpa, .limited(1024));
        defer gpa.free(zon);
        try testing.expectEqualStrings("// existing zon\n", zon);
        try testing.expectError(error.FileNotFound, tmp.dir.openFile(io, "build.zig", .{}));
    }

    // Case 3: Pre-existing build.zig is preserved while build.zig.zon is created.
    {
        var tmp = testing.tmpDir(.{ .iterate = true });
        defer tmp.cleanup();

        try tmp.dir.writeFile(io, .{ .sub_path = "build.zig", .data = "// existing build\n" });
        const out = try initMinimalDir(gpa, io, tmp.dir, params);
        try testing.expectEqual(MinimalOutcome.preserved_build_zig, out);

        const build_zig = try tmp.dir.readFileAlloc(io, "build.zig", gpa, .limited(1024));
        defer gpa.free(build_zig);
        try testing.expectEqualStrings("// existing build\n", build_zig);

        const zon = try tmp.dir.readFileAlloc(io, "build.zig.zon", gpa, .limited(4096));
        defer gpa.free(zon);
        try testing.expect(std.mem.indexOf(u8, zon, ".name = .mini_pkg,") != null);
    }
}
