const Manifest = @This();

const std = @import("std");
const Io = std.Io;
const mem = std.mem;
const Allocator = std.mem.Allocator;
const assert = std.debug.assert;
const Ast = std.zig.Ast;
const testing = std.testing;

const Package = @import("../Package.zig");

pub const max_bytes = 10 * 1024 * 1024;
pub const basename = "build.zig.zon";
pub const zest_basename = "build.zest.zon";
pub const max_name_len = 32;
pub const max_version_len = 32;

/// Returns the manifest basename present in `dir`, preferring `build.zest.zon`
/// over `build.zig.zon`. Returns `null` if neither manifest file exists.
pub fn findExistingBasename(io: Io, dir: Io.Dir) ?[]const u8 {
    if (dir.access(io, zest_basename, .{})) |_| {
        return zest_basename;
    } else |_| {}
    if (dir.access(io, basename, .{})) |_| {
        return basename;
    } else |_| {}
    return null;
}

pub const Dependency = struct {
    location: Location,
    location_tok: Ast.TokenIndex,
    location_node: Ast.Node.Index,
    hash: ?[]const u8,
    hash_tok: Ast.OptionalTokenIndex,
    hash_node: Ast.Node.OptionalIndex,
    node: Ast.Node.Index,
    name_tok: Ast.TokenIndex,
    lazy: bool,

    pub const Location = union(enum) {
        url: []const u8,
        path: []const u8,
    };
};

pub const ErrorMessage = struct {
    msg: []const u8,
    tok: Ast.TokenIndex,
    off: u32,
};

/// Result of checking a package's declared `minimum_zest_version` against
/// the active Zest toolchain version.
pub const VersionCheck = enum {
    /// No requirement was declared, or the active Zest version satisfies it.
    compatible,
    /// The active Zest version is older than the package requires.
    incompatible,
};

name: []const u8,
id: u32,
version: std.SemanticVersion,
version_node: Ast.Node.Index,
dependencies: std.array_hash_map.String(Dependency),
dependencies_node: Ast.Node.OptionalIndex,
paths: std.array_hash_map.String(void),
minimum_zig_version: ?std.SemanticVersion,
minimum_zest_version: ?std.SemanticVersion,
/// Token index of the `minimum_zest_version` string literal, retained so
/// version mismatch diagnostics can point directly at the declared value.
minimum_zest_version_tok: Ast.OptionalTokenIndex,

errors: []ErrorMessage,
arena_state: std.heap.ArenaAllocator.State,

pub const ParseOptions = struct {
    allow_missing_paths_field: bool = false,
};

pub const Error = Allocator.Error;

pub fn parse(gpa: Allocator, ast: *const Ast, rng: std.Random, options: ParseOptions) Error!Manifest {
    const main_node_index = ast.nodeData(.root).node;

    var arena_instance = std.heap.ArenaAllocator.init(gpa);
    errdefer arena_instance.deinit();

    var p: Parse = .{
        .gpa = gpa,
        .ast = ast.*,
        .arena = arena_instance.allocator(),
        .errors = .empty,

        .name = undefined,
        .id = 0,
        .version = undefined,
        .version_node = undefined,
        .dependencies = .{},
        .dependencies_node = .none,
        .paths = .empty,
        .allow_missing_paths_field = options.allow_missing_paths_field,
        .minimum_zig_version = null,
        .minimum_zest_version = null,
        .minimum_zest_version_tok = .none,
        .buf = .empty,
    };
    defer p.buf.deinit(gpa);
    defer p.errors.deinit(gpa);
    defer p.dependencies.deinit(gpa);
    defer p.paths.deinit(gpa);

    p.parseRoot(main_node_index, rng) catch |err| switch (err) {
        error.ParseFailure => assert(p.errors.items.len > 0),
        else => |e| return e,
    };

    return .{
        .name = p.name,
        .id = p.id,
        .version = p.version,
        .version_node = p.version_node,
        .dependencies = try p.dependencies.clone(p.arena),
        .dependencies_node = p.dependencies_node,
        .paths = try p.paths.clone(p.arena),
        .minimum_zig_version = p.minimum_zig_version,
        .minimum_zest_version = p.minimum_zest_version,
        .minimum_zest_version_tok = p.minimum_zest_version_tok,
        .errors = try p.arena.dupe(ErrorMessage, p.errors.items),
        .arena_state = arena_instance.state,
    };
}

pub fn deinit(man: *Manifest, gpa: Allocator) void {
    man.arena_state.promote(gpa).deinit();
    man.* = undefined;
}

/// Returns whether `actual` satisfies a package's declared `required`
/// `minimum_zest_version` using strict SemVer 2.0 ordering (build metadata
/// such as `+zig.0.17.1` is ignored per spec).
///
/// Strictly monotonic:
/// `0.4.0-dev.3 < 0.4.0-dev.4 < 0.4.0-dev.10 < 0.4.0-rc.1 < 0.4.0`.
pub fn checkMinimumZestVersion(
    required: std.SemanticVersion,
    actual: std.SemanticVersion,
) VersionCheck {
    return if (actual.order(required) == .lt) .incompatible else .compatible;
}

/// Validates `man.minimum_zest_version` (when declared) against `actual`,
/// appending a source-located diagnostic to `eb` when incompatible.
///
/// Returns `.incompatible` after recording the error so callers (`Maker.zig`
/// and fork/fetch validators) can fail fast with a single message naming both
/// the required and active Zest versions.
pub fn validateMinimumZestVersion(
    man: Manifest,
    ast: Ast,
    /// ErrorBundle null-terminated string index
    src_path: u32,
    actual: std.SemanticVersion,
    eb: *std.zig.ErrorBundle.Wip,
) Allocator.Error!VersionCheck {
    const required = man.minimum_zest_version orelse return .compatible;
    if (checkMinimumZestVersion(required, actual) == .compatible) return .compatible;

    const tok = man.minimum_zest_version_tok.unwrap() orelse 0;
    const start_loc = ast.tokenLocation(0, tok);
    const tok_start = ast.tokenStart(tok);
    try eb.addRootErrorMessage(.{
        .msg = try eb.printString(
            "package requires minimum_zest_version '{f}', but active Zest version is '{f}'",
            .{ required, actual },
        ),
        .src_loc = try eb.addSourceLocation(.{
            .src_path = src_path,
            .span_start = tok_start,
            .span_end = @intCast(tok_start + ast.tokenSlice(tok).len),
            .span_main = tok_start,
            .line = @intCast(start_loc.line),
            .column = @intCast(start_loc.column),
            .source_line = try eb.addString(ast.source[start_loc.line_start..start_loc.line_end]),
        }),
    });
    return .incompatible;
}

pub fn copyErrorsIntoBundle(
    man: Manifest,
    ast: Ast,
    /// ErrorBundle null-terminated string index
    src_path: u32,
    eb: *std.zig.ErrorBundle.Wip,
) Allocator.Error!void {
    for (man.errors) |msg| {
        const start_loc = ast.tokenLocation(0, msg.tok);

        try eb.addRootErrorMessage(.{
            .msg = try eb.addString(msg.msg),
            .src_loc = try eb.addSourceLocation(.{
                .src_path = src_path,
                .span_start = ast.tokenStart(msg.tok),
                .span_end = @intCast(ast.tokenStart(msg.tok) + ast.tokenSlice(msg.tok).len),
                .span_main = ast.tokenStart(msg.tok) + msg.off,
                .line = @intCast(start_loc.line),
                .column = @intCast(start_loc.column),
                .source_line = try eb.addString(ast.source[start_loc.line_start..start_loc.line_end]),
            }),
        });
    }
}

const Parse = struct {
    gpa: Allocator,
    ast: Ast,
    arena: Allocator,
    buf: std.ArrayList(u8),
    errors: std.ArrayList(ErrorMessage),

    name: []const u8,
    id: u32,
    version: std.SemanticVersion,
    version_node: Ast.Node.Index,
    dependencies: std.array_hash_map.String(Dependency),
    dependencies_node: Ast.Node.OptionalIndex,
    paths: std.array_hash_map.String(void),
    allow_missing_paths_field: bool,
    minimum_zig_version: ?std.SemanticVersion,
    minimum_zest_version: ?std.SemanticVersion,
    minimum_zest_version_tok: Ast.OptionalTokenIndex,

    const InnerError = error{ ParseFailure, OutOfMemory };

    fn parseRoot(p: *Parse, node: Ast.Node.Index, rng: std.Random) !void {
        const ast = p.ast;
        const main_token = ast.nodeMainToken(node);

        var buf: [2]Ast.Node.Index = undefined;
        const struct_init = ast.fullStructInit(&buf, node) orelse {
            return fail(p, main_token, "expected top level expression to be a struct", .{});
        };

        var have_name = false;
        var have_version = false;
        var have_included_paths = false;
        var fingerprint: ?Package.Fingerprint = null;

        for (struct_init.ast.fields) |field_init| {
            const name_token = ast.firstToken(field_init) - 2;
            const field_name = try identifierTokenString(p, name_token);
            // We could get fancy with reflection and comptime logic here but doing
            // things manually provides an opportunity to do any additional verification
            // that is desirable on a per-field basis.
            if (mem.eql(u8, field_name, "dependencies")) {
                p.dependencies_node = field_init.toOptional();
                try parseDependencies(p, field_init);
            } else if (mem.eql(u8, field_name, "paths")) {
                have_included_paths = true;
                try parseIncludedPaths(p, field_init);
            } else if (mem.eql(u8, field_name, "name")) {
                p.name = try parseName(p, field_init);
                have_name = true;
            } else if (mem.eql(u8, field_name, "fingerprint")) {
                fingerprint = try parseFingerprint(p, field_init);
            } else if (mem.eql(u8, field_name, "version")) {
                p.version_node = field_init;
                const version_text = try parseString(p, field_init);
                if (version_text.len > max_version_len) {
                    try appendError(p, ast.nodeMainToken(field_init), "version string length {d} exceeds maximum of {d}", .{ version_text.len, max_version_len });
                }
                p.version = std.SemanticVersion.parse(version_text) catch |err| v: {
                    try appendError(p, ast.nodeMainToken(field_init), "unable to parse semantic version: {s}", .{@errorName(err)});
                    break :v undefined;
                };
                have_version = true;
            } else if (mem.eql(u8, field_name, "minimum_zig_version")) {
                const version_text = try parseString(p, field_init);
                p.minimum_zig_version = std.SemanticVersion.parse(version_text) catch |err| v: {
                    try appendError(p, ast.nodeMainToken(field_init), "unable to parse semantic version: {s}", .{@errorName(err)});
                    break :v null;
                };
            } else if (mem.eql(u8, field_name, "minimum_zest_version")) {
                if (p.minimum_zest_version_tok != .none) {
                    try appendError(p, name_token, "duplicate field: 'minimum_zest_version'", .{});
                    continue;
                }
                const version_text = try parseString(p, field_init);
                const version_tok = ast.nodeMainToken(field_init);
                p.minimum_zest_version_tok = .fromToken(version_tok);
                p.minimum_zest_version = std.SemanticVersion.parse(version_text) catch |err| v: {
                    try appendError(
                        p,
                        version_tok,
                        "unable to parse minimum_zest_version semantic version: {s}",
                        .{@errorName(err)},
                    );
                    break :v null;
                };
            } else {
                // Ignore unknown fields so that we can add fields in future zig
                // versions without breaking older zig versions.
            }
        }

        if (!have_name) {
            try appendError(p, main_token, "missing top-level 'name' field", .{});
        } else {
            if (fingerprint) |n| {
                if (!n.validate(p.name)) {
                    return fail(p, main_token, "invalid fingerprint: 0x{x}; if this is a new or forked package, use this value: 0x{x}", .{
                        n.int(), Package.Fingerprint.generate(rng, p.name).int(),
                    });
                }
                p.id = n.id;
            } else {
                try appendError(p, main_token, "missing top-level 'fingerprint' field; suggested value: 0x{x}", .{
                    Package.Fingerprint.generate(rng, p.name).int(),
                });
            }
        }

        if (!have_version) {
            try appendError(p, main_token, "missing top-level 'version' field", .{});
        }

        if (!have_included_paths) {
            if (p.allow_missing_paths_field) {
                try p.paths.put(p.gpa, "", {});
            } else {
                try appendError(p, main_token, "missing top-level 'paths' field", .{});
            }
        }
    }

    fn parseDependencies(p: *Parse, node: Ast.Node.Index) !void {
        const ast = p.ast;

        var buf: [2]Ast.Node.Index = undefined;
        const struct_init = ast.fullStructInit(&buf, node) orelse {
            const tok = ast.nodeMainToken(node);
            return fail(p, tok, "expected dependencies expression to be a struct", .{});
        };

        for (struct_init.ast.fields) |field_init| {
            const name_token = ast.firstToken(field_init) - 2;
            const dep_name = try identifierTokenString(p, name_token);
            const dep = try parseDependency(p, field_init);
            try p.dependencies.put(p.gpa, dep_name, dep);
        }
    }

    fn parseDependency(p: *Parse, node: Ast.Node.Index) !Dependency {
        const ast = p.ast;

        var buf: [2]Ast.Node.Index = undefined;
        const struct_init = ast.fullStructInit(&buf, node) orelse {
            const tok = ast.nodeMainToken(node);
            return fail(p, tok, "expected dependency expression to be a struct", .{});
        };

        var dep: Dependency = .{
            .location = undefined,
            .location_tok = undefined,
            .location_node = undefined,
            .hash = null,
            .hash_tok = .none,
            .hash_node = .none,
            .node = node,
            .name_tok = undefined,
            .lazy = false,
        };
        var has_location = false;

        for (struct_init.ast.fields) |field_init| {
            const name_token = ast.firstToken(field_init) - 2;
            dep.name_tok = name_token;
            const field_name = try identifierTokenString(p, name_token);
            // We could get fancy with reflection and comptime logic here but doing
            // things manually provides an opportunity to do any additional verification
            // that is desirable on a per-field basis.
            if (mem.eql(u8, field_name, "url")) {
                if (has_location) {
                    return fail(p, ast.nodeMainToken(field_init), "dependency should specify only one of 'url' and 'path' fields.", .{});
                }
                dep.location = .{
                    .url = parseString(p, field_init) catch |err| switch (err) {
                        error.ParseFailure => continue,
                        else => |e| return e,
                    },
                };
                has_location = true;
                dep.location_tok = ast.nodeMainToken(field_init);
                dep.location_node = field_init;
            } else if (mem.eql(u8, field_name, "path")) {
                if (has_location) {
                    return fail(p, ast.nodeMainToken(field_init), "dependency should specify only one of 'url' and 'path' fields.", .{});
                }
                dep.location = .{
                    .path = parseString(p, field_init) catch |err| switch (err) {
                        error.ParseFailure => continue,
                        else => |e| return e,
                    },
                };
                has_location = true;
                dep.location_tok = ast.nodeMainToken(field_init);
                dep.location_node = field_init;
            } else if (mem.eql(u8, field_name, "hash")) {
                dep.hash = parseHash(p, field_init) catch |err| switch (err) {
                    error.ParseFailure => continue,
                    else => |e| return e,
                };
                dep.hash_tok = .fromToken(ast.nodeMainToken(field_init));
                dep.hash_node = field_init.toOptional();
            } else if (mem.eql(u8, field_name, "lazy")) {
                dep.lazy = parseBool(p, field_init) catch |err| switch (err) {
                    error.ParseFailure => continue,
                    else => |e| return e,
                };
            } else {
                // Ignore unknown fields so that we can add fields in future zig
                // versions without breaking older zig versions.
            }
        }

        if (!has_location) {
            try appendError(p, ast.nodeMainToken(node), "dependency requires location field, one of 'url' or 'path'.", .{});
        }

        return dep;
    }

    fn parseIncludedPaths(p: *Parse, node: Ast.Node.Index) !void {
        const ast = p.ast;

        var buf: [2]Ast.Node.Index = undefined;
        const array_init = ast.fullArrayInit(&buf, node) orelse {
            const tok = ast.nodeMainToken(node);
            return fail(p, tok, "expected paths expression to be a list of strings", .{});
        };

        for (array_init.ast.elements) |elem_node| {
            const path_string = try parseString(p, elem_node);
            // This is normalized so that it can be used in string comparisons
            // against file system paths.
            const normalized = try std.fs.path.resolve(p.arena, &.{path_string});
            try p.paths.put(p.gpa, normalized, {});
        }
    }

    fn parseBool(p: *Parse, node: Ast.Node.Index) !bool {
        const ast = p.ast;
        if (ast.nodeTag(node) != .identifier) {
            return fail(p, ast.nodeMainToken(node), "expected identifier", .{});
        }
        const ident_token = ast.nodeMainToken(node);
        const token_bytes = ast.tokenSlice(ident_token);
        if (mem.eql(u8, token_bytes, "true")) {
            return true;
        } else if (mem.eql(u8, token_bytes, "false")) {
            return false;
        } else {
            return fail(p, ident_token, "expected boolean", .{});
        }
    }

    fn parseFingerprint(p: *Parse, node: Ast.Node.Index) !Package.Fingerprint {
        const ast = p.ast;
        const main_token = ast.nodeMainToken(node);
        if (ast.nodeTag(node) != .number_literal) {
            return fail(p, main_token, "expected integer literal", .{});
        }
        const token_bytes = ast.tokenSlice(main_token);
        const parsed = std.zig.parseNumberLiteral(token_bytes);
        switch (parsed) {
            .int => |n| return @bitCast(n),
            .big_int, .float => return fail(p, main_token, "expected u64 integer literal, found {s}", .{
                @tagName(parsed),
            }),
            .failure => |err| return fail(p, main_token, "bad integer literal: {s}", .{@tagName(err)}),
        }
    }

    fn parseName(p: *Parse, node: Ast.Node.Index) ![]const u8 {
        const ast = p.ast;
        const main_token = ast.nodeMainToken(node);

        if (ast.nodeTag(node) != .enum_literal)
            return fail(p, main_token, "expected enum literal", .{});

        const ident_name = ast.tokenSlice(main_token);
        if (mem.startsWith(u8, ident_name, "@"))
            return fail(p, main_token, "name must be a valid bare zig identifier", .{});

        if (ident_name.len > max_name_len)
            return fail(p, main_token, "name '{f}' exceeds max length of {d}", .{
                std.zig.fmtId(ident_name), max_name_len,
            });

        return ident_name;
    }

    fn parseString(p: *Parse, node: Ast.Node.Index) ![]const u8 {
        const ast = p.ast;
        if (ast.nodeTag(node) != .string_literal) {
            return fail(p, ast.nodeMainToken(node), "expected string literal", .{});
        }
        const str_lit_token = ast.nodeMainToken(node);
        const token_bytes = ast.tokenSlice(str_lit_token);
        p.buf.clearRetainingCapacity();
        try parseStrLit(p, str_lit_token, &p.buf, token_bytes, 0);
        const duped = try p.arena.dupe(u8, p.buf.items);
        return duped;
    }

    fn parseHash(p: *Parse, node: Ast.Node.Index) ![]const u8 {
        const ast = p.ast;
        const tok = ast.nodeMainToken(node);
        const h = try parseString(p, node);
        switch (Package.Hash.validate(h)) {
            .ok => return h,
            else => |t| return fail(p, tok, "invalid hash: {t}", .{t}),
        }
    }

    /// TODO: try to DRY this with AstGen.identifierTokenString
    fn identifierTokenString(p: *Parse, token: Ast.TokenIndex) InnerError![]const u8 {
        const ast = p.ast;
        assert(ast.tokenTag(token) == .identifier);
        const ident_name = ast.tokenSlice(token);
        if (!mem.startsWith(u8, ident_name, "@")) {
            return ident_name;
        }
        p.buf.clearRetainingCapacity();
        try parseStrLit(p, token, &p.buf, ident_name, 1);
        const duped = try p.arena.dupe(u8, p.buf.items);
        return duped;
    }

    /// TODO: try to DRY this with AstGen.parseStrLit
    fn parseStrLit(
        p: *Parse,
        token: Ast.TokenIndex,
        buf: *std.ArrayList(u8),
        bytes: []const u8,
        offset: u32,
    ) InnerError!void {
        const raw_string = bytes[offset..];
        const result = r: {
            var aw: std.Io.Writer.Allocating = .fromArrayList(p.gpa, buf);
            defer buf.* = aw.toArrayList();
            break :r std.zig.string_literal.parseWrite(&aw.writer, raw_string) catch |err| switch (err) {
                error.WriteFailed => return error.OutOfMemory,
            };
        };
        switch (result) {
            .success => {},
            .failure => |err| try p.appendStrLitError(err, token, bytes, offset),
        }
    }

    /// TODO: try to DRY this with AstGen.failWithStrLitError
    fn appendStrLitError(
        p: *Parse,
        err: std.zig.string_literal.Error,
        token: Ast.TokenIndex,
        bytes: []const u8,
        offset: u32,
    ) Allocator.Error!void {
        const raw_string = bytes[offset..];
        switch (err) {
            .invalid_escape_character => |bad_index| {
                try p.appendErrorOff(
                    token,
                    offset + @as(u32, @intCast(bad_index)),
                    "invalid escape character: '{c}'",
                    .{raw_string[bad_index]},
                );
            },
            .expected_hex_digit => |bad_index| {
                try p.appendErrorOff(
                    token,
                    offset + @as(u32, @intCast(bad_index)),
                    "expected hex digit, found '{c}'",
                    .{raw_string[bad_index]},
                );
            },
            .empty_unicode_escape_sequence => |bad_index| {
                try p.appendErrorOff(
                    token,
                    offset + @as(u32, @intCast(bad_index)),
                    "empty unicode escape sequence",
                    .{},
                );
            },
            .expected_hex_digit_or_rbrace => |bad_index| {
                try p.appendErrorOff(
                    token,
                    offset + @as(u32, @intCast(bad_index)),
                    "expected hex digit or '}}', found '{c}'",
                    .{raw_string[bad_index]},
                );
            },
            .invalid_unicode_codepoint => |bad_index| {
                try p.appendErrorOff(
                    token,
                    offset + @as(u32, @intCast(bad_index)),
                    "unicode escape does not correspond to a valid unicode scalar value",
                    .{},
                );
            },
            .expected_lbrace => |bad_index| {
                try p.appendErrorOff(
                    token,
                    offset + @as(u32, @intCast(bad_index)),
                    "expected '{{', found '{c}",
                    .{raw_string[bad_index]},
                );
            },
            .expected_rbrace => |bad_index| {
                try p.appendErrorOff(
                    token,
                    offset + @as(u32, @intCast(bad_index)),
                    "expected '}}', found '{c}",
                    .{raw_string[bad_index]},
                );
            },
            .expected_single_quote => |bad_index| {
                try p.appendErrorOff(
                    token,
                    offset + @as(u32, @intCast(bad_index)),
                    "expected single quote ('), found '{c}",
                    .{raw_string[bad_index]},
                );
            },
            .invalid_character => |bad_index| {
                try p.appendErrorOff(
                    token,
                    offset + @as(u32, @intCast(bad_index)),
                    "invalid byte in string or character literal: '{c}'",
                    .{raw_string[bad_index]},
                );
            },
            .empty_char_literal => {
                try p.appendErrorOff(token, offset, "empty character literal", .{});
            },
        }
    }

    fn fail(
        p: *Parse,
        tok: Ast.TokenIndex,
        comptime fmt: []const u8,
        args: anytype,
    ) InnerError {
        try appendError(p, tok, fmt, args);
        return error.ParseFailure;
    }

    fn appendError(p: *Parse, tok: Ast.TokenIndex, comptime fmt: []const u8, args: anytype) !void {
        return appendErrorOff(p, tok, 0, fmt, args);
    }

    fn appendErrorOff(
        p: *Parse,
        tok: Ast.TokenIndex,
        byte_offset: u32,
        comptime fmt: []const u8,
        args: anytype,
    ) Allocator.Error!void {
        try p.errors.append(p.gpa, .{
            .msg = try std.fmt.allocPrint(p.arena, fmt, args),
            .tok = tok,
            .off = byte_offset,
        });
    }
};

pub fn load(
    io: Io,
    arena: Allocator,
    manifest_path: std.Build.Cache.Path,
    ast: *std.zig.Ast,
    error_bundle: *std.zig.ErrorBundle.Wip,
    manifest: *Manifest,
    allow_missing_paths_field: bool,
    actual_zest_version: ?std.SemanticVersion,
) !void {
    const manifest_bytes = try manifest_path.root_dir.handle.readFileAllocOptions(
        io,
        manifest_path.sub_path,
        arena,
        .limited(max_bytes),
        .@"1",
        0,
    );

    ast.* = try std.zig.Ast.parse(arena, manifest_bytes, .{ .mode = .zon });

    if (ast.errors.len > 0) {
        const file_path = try manifest_path.joinString(arena, "");
        try std.zig.putAstErrorsIntoBundle(arena, ast.*, file_path, error_bundle);
        return error.ErrorsBundled;
    }

    const rng: std.Random.IoSource = .{ .io = io };

    manifest.* = try parse(arena, ast, rng.interface(), .{
        .allow_missing_paths_field = allow_missing_paths_field,
    });

    const zest_incompatible = if (actual_zest_version) |actual_zest|
        if (manifest.minimum_zest_version) |required|
            checkMinimumZestVersion(required, actual_zest) == .incompatible
        else
            false
    else
        false;
    if (manifest.errors.len > 0 or zest_incompatible) {
        const src_path = try error_bundle.printString("{f}", .{manifest_path});
        try manifest.copyErrorsIntoBundle(ast.*, src_path, error_bundle);
        if (actual_zest_version) |actual_zest| {
            _ = try manifest.validateMinimumZestVersion(ast.*, src_path, actual_zest, error_bundle);
        }
        return error.ErrorsBundled;
    }
}

test "basic" {
    const gpa = testing.allocator;

    const example =
        \\.{
        \\    .name = .foo,
        \\    .fingerprint = 0x8c736521490b23df,
        \\    .version = "3.2.1",
        \\    .paths = .{""},
        \\    .dependencies = .{
        \\        .bar = .{
        \\            .url = "https://example.com/baz.tar.gz",
        \\            .hash = "libmp3lame-3.100.1-6-67wlF_KvEwDRCT3pTpcDzi5KGntWCEoM-WtvVPEWdlk5",
        \\        },
        \\    },
        \\}
    ;

    var ast = try Ast.parse(gpa, example, .{ .mode = .zon });
    defer ast.deinit(gpa);

    try testing.expect(ast.errors.len == 0);

    var rng = std.Random.DefaultPrng.init(0);

    var manifest = try Manifest.parse(gpa, &ast, rng.random(), .{});
    defer manifest.deinit(gpa);

    try testing.expect(manifest.errors.len == 0);
    try testing.expectEqualStrings("foo", manifest.name);

    try testing.expectEqual(@as(std.SemanticVersion, .{
        .major = 3,
        .minor = 2,
        .patch = 1,
    }), manifest.version);

    try testing.expect(manifest.dependencies.count() == 1);
    try testing.expectEqualStrings("bar", manifest.dependencies.keys()[0]);
    try testing.expectEqualStrings(
        "https://example.com/baz.tar.gz",
        manifest.dependencies.values()[0].location.url,
    );
    try testing.expectEqualStrings(
        "libmp3lame-3.100.1-6-67wlF_KvEwDRCT3pTpcDzi5KGntWCEoM-WtvVPEWdlk5",
        manifest.dependencies.values()[0].hash orelse return error.TestFailed,
    );

    try testing.expect(manifest.minimum_zig_version == null);
    try testing.expect(manifest.minimum_zest_version == null);
}

test "minimum_zig_version" {
    const gpa = testing.allocator;

    const example =
        \\.{
        \\    .name = .foo,
        \\    .fingerprint = 0x8c736521490b23df,
        \\    .version = "3.2.1",
        \\    .paths = .{""},
        \\    .minimum_zig_version = "0.11.1",
        \\}
    ;

    var ast = try Ast.parse(gpa, example, .{ .mode = .zon });
    defer ast.deinit(gpa);

    try testing.expect(ast.errors.len == 0);

    var rng = std.Random.DefaultPrng.init(0);

    var manifest = try Manifest.parse(gpa, &ast, rng.random(), .{});
    defer manifest.deinit(gpa);

    try testing.expect(manifest.errors.len == 0);
    try testing.expect(manifest.dependencies.count() == 0);

    try testing.expect(manifest.minimum_zig_version != null);

    try testing.expectEqual(@as(std.SemanticVersion, .{
        .major = 0,
        .minor = 11,
        .patch = 1,
    }), manifest.minimum_zig_version.?);
}

test "minimum_zig_version - invalid version" {
    const gpa = testing.allocator;

    const example =
        \\.{
        \\    .name = .foo,
        \\    .fingerprint = 0x8c736521490b23df,
        \\    .version = "3.2.1",
        \\    .minimum_zig_version = "X.11.1",
        \\    .paths = .{""},
        \\}
    ;

    var ast = try Ast.parse(gpa, example, .{ .mode = .zon });
    defer ast.deinit(gpa);

    try testing.expect(ast.errors.len == 0);

    var rng = std.Random.DefaultPrng.init(0);

    var manifest = try Manifest.parse(gpa, &ast, rng.random(), .{});
    defer manifest.deinit(gpa);

    try testing.expect(manifest.errors.len == 1);
    try testing.expect(manifest.dependencies.count() == 0);

    try testing.expect(manifest.minimum_zig_version == null);
}

test "minimum_zest_version - valid and compatible" {
    const gpa = testing.allocator;

    const example =
        \\.{
        \\    .name = .foo,
        \\    .fingerprint = 0x8c736521490b23df,
        \\    .version = "0.1.0",
        \\    .paths = .{""},
        \\    .minimum_zest_version = "0.4.0",
        \\}
    ;

    var ast = try Ast.parse(gpa, example, .{ .mode = .zon });
    defer ast.deinit(gpa);
    try testing.expect(ast.errors.len == 0);

    var rng = std.Random.DefaultPrng.init(0);
    var manifest = try Manifest.parse(gpa, &ast, rng.random(), .{});
    defer manifest.deinit(gpa);

    try testing.expect(manifest.errors.len == 0);
    try testing.expectEqual(@as(?std.SemanticVersion, .{
        .major = 0,
        .minor = 4,
        .patch = 0,
    }), manifest.minimum_zest_version);

    const dev3 = try std.SemanticVersion.parse("0.4.0-dev.3+zig.0.17.1.ecac9cab2");
    const dev10 = try std.SemanticVersion.parse("0.4.0-dev.10+zig.0.17.1.deadbeef0");
    const rel_040 = try std.SemanticVersion.parse("0.4.0+zig.0.17.1");
    const rel_040_other = try std.SemanticVersion.parse("0.4.0+other.meta");
    const older_039 = try std.SemanticVersion.parse("0.3.9+zig.0.17.1");

    // Strict SemVer 2.0 monotonic ordering:
    // 0.3.9 < 0.4.0-dev.2 < 0.4.0-dev.3 < 0.4.0-dev.4 < 0.4.0-dev.10 < 0.4.0-rc.1 < 0.4.0 < 0.4.1 < 0.5.0 < 1.0.0
    try testing.expectEqual(VersionCheck.incompatible, checkMinimumZestVersion(manifest.minimum_zest_version.?, dev3));
    try testing.expectEqual(VersionCheck.compatible, checkMinimumZestVersion(manifest.minimum_zest_version.?, rel_040));
    try testing.expectEqual(VersionCheck.compatible, checkMinimumZestVersion(rel_040_other, rel_040));
    try testing.expectEqual(VersionCheck.incompatible, checkMinimumZestVersion(manifest.minimum_zest_version.?, older_039));

    try testing.expectEqual(VersionCheck.compatible, checkMinimumZestVersion(try std.SemanticVersion.parse("0.4.0-rc.1"), rel_040));
    try testing.expectEqual(VersionCheck.compatible, checkMinimumZestVersion(try std.SemanticVersion.parse("0.4.0-dev.2"), dev10));
    try testing.expectEqual(VersionCheck.compatible, checkMinimumZestVersion(try std.SemanticVersion.parse("0.4.0-dev.2"), dev3));
    try testing.expectEqual(VersionCheck.compatible, checkMinimumZestVersion(try std.SemanticVersion.parse("0.4.0-dev.3"), dev3));
    try testing.expectEqual(VersionCheck.incompatible, checkMinimumZestVersion(try std.SemanticVersion.parse("0.4.0-dev.4"), dev3));
    try testing.expectEqual(VersionCheck.incompatible, checkMinimumZestVersion(try std.SemanticVersion.parse("0.4.0-rc.1"), dev3));
    try testing.expectEqual(VersionCheck.compatible, checkMinimumZestVersion(try std.SemanticVersion.parse("0.4.0-dev.3+zig.0.17.1.ecac9cab2"), rel_040));

    // Major/minor/patch ordering.
    try testing.expectEqual(VersionCheck.compatible, checkMinimumZestVersion(try std.SemanticVersion.parse("0.4.9"), try std.SemanticVersion.parse("0.5.0")));
    try testing.expectEqual(VersionCheck.incompatible, checkMinimumZestVersion(try std.SemanticVersion.parse("0.4.2"), try std.SemanticVersion.parse("0.4.1")));
    try testing.expectEqual(VersionCheck.compatible, checkMinimumZestVersion(try std.SemanticVersion.parse("0.99.99"), try std.SemanticVersion.parse("1.0.0")));

    var eb: std.zig.ErrorBundle.Wip = try .init(gpa);
    defer eb.deinit();
    const src_path = try eb.addString("build.zig.zon");
    try testing.expectEqual(VersionCheck.compatible, try manifest.validateMinimumZestVersion(ast, src_path, rel_040, &eb));
    try testing.expectEqual(@as(usize, 0), eb.root_list.items.len);
}

test "minimum_zest_version - incompatible diagnostic" {
    const gpa = testing.allocator;

    const example =
        \\.{
        \\    .name = .foo,
        \\    .fingerprint = 0x8c736521490b23df,
        \\    .version = "0.1.0",
        \\    .paths = .{""},
        \\    .minimum_zest_version = "99.0.0",
        \\}
    ;

    var ast = try Ast.parse(gpa, example, .{ .mode = .zon });
    defer ast.deinit(gpa);
    try testing.expect(ast.errors.len == 0);

    var rng = std.Random.DefaultPrng.init(0);
    var manifest = try Manifest.parse(gpa, &ast, rng.random(), .{});
    defer manifest.deinit(gpa);

    try testing.expect(manifest.errors.len == 0);
    const actual = try std.SemanticVersion.parse("0.4.0-dev.3+zig.0.17.1.ecac9cab2");

    var eb: std.zig.ErrorBundle.Wip = try .init(gpa);
    defer eb.deinit();
    const src_path = try eb.addString("build.zig.zon");
    try testing.expectEqual(VersionCheck.incompatible, try manifest.validateMinimumZestVersion(ast, src_path, actual, &eb));
    try testing.expectEqual(@as(usize, 1), eb.root_list.items.len);

    var bundle = try eb.toOwnedBundle("");
    defer bundle.deinit(gpa);
    const err_msg = bundle.getErrorMessage(bundle.getMessages()[0]);
    const text = bundle.nullTerminatedString(err_msg.msg);
    try testing.expect(mem.indexOf(u8, text, "minimum_zest_version") != null);
    try testing.expect(mem.indexOf(u8, text, "99.0.0") != null);
    try testing.expect(mem.indexOf(u8, text, "0.4.0-dev.3+zig.0.17.1.ecac9cab2") != null);
    try testing.expect(err_msg.src_loc != .none);
}

test "minimum_zest_version - invalid version" {
    const gpa = testing.allocator;

    const example =
        \\.{
        \\    .name = .foo,
        \\    .fingerprint = 0x8c736521490b23df,
        \\    .version = "0.1.0",
        \\    .minimum_zest_version = "X.4.0",
        \\    .paths = .{""},
        \\}
    ;

    var ast = try Ast.parse(gpa, example, .{ .mode = .zon });
    defer ast.deinit(gpa);
    try testing.expect(ast.errors.len == 0);

    var rng = std.Random.DefaultPrng.init(0);
    var manifest = try Manifest.parse(gpa, &ast, rng.random(), .{});
    defer manifest.deinit(gpa);

    try testing.expectEqual(@as(usize, 1), manifest.errors.len);
    try testing.expect(manifest.minimum_zest_version == null);
    try testing.expect(mem.indexOf(u8, manifest.errors[0].msg, "minimum_zest_version") != null);
    try testing.expect(mem.indexOf(u8, manifest.errors[0].msg, "InvalidVersion") != null);
}

test "minimum_zest_version - empty string" {
    const gpa = testing.allocator;

    const example =
        \\.{
        \\    .name = .foo,
        \\    .fingerprint = 0x8c736521490b23df,
        \\    .version = "0.1.0",
        \\    .minimum_zest_version = "",
        \\    .paths = .{""},
        \\}
    ;

    var ast = try Ast.parse(gpa, example, .{ .mode = .zon });
    defer ast.deinit(gpa);
    try testing.expect(ast.errors.len == 0);

    var rng = std.Random.DefaultPrng.init(0);
    var manifest = try Manifest.parse(gpa, &ast, rng.random(), .{});
    defer manifest.deinit(gpa);

    try testing.expectEqual(@as(usize, 1), manifest.errors.len);
    try testing.expect(manifest.minimum_zest_version == null);
    try testing.expect(mem.indexOf(u8, manifest.errors[0].msg, "minimum_zest_version") != null);
    try testing.expect(mem.indexOf(u8, manifest.errors[0].msg, "InvalidVersion") != null);
}

test "minimum_zest_version - duplicate field" {
    const gpa = testing.allocator;

    const example =
        \\.{
        \\    .name = .foo,
        \\    .fingerprint = 0x8c736521490b23df,
        \\    .version = "0.1.0",
        \\    .minimum_zest_version = "0.3.0",
        \\    .minimum_zest_version = "0.4.0",
        \\    .paths = .{""},
        \\}
    ;

    var ast = try Ast.parse(gpa, example, .{ .mode = .zon });
    defer ast.deinit(gpa);
    // Zig AST mode .zon itself does not reject duplicate struct init fields at parse time.
    try testing.expect(ast.errors.len == 0);

    var rng = std.Random.DefaultPrng.init(0);
    var manifest = try Manifest.parse(gpa, &ast, rng.random(), .{});
    defer manifest.deinit(gpa);

    try testing.expectEqual(@as(usize, 1), manifest.errors.len);
    try testing.expect(mem.indexOf(u8, manifest.errors[0].msg, "duplicate field") != null);
    try testing.expect(mem.indexOf(u8, manifest.errors[0].msg, "minimum_zest_version") != null);
    try testing.expectEqual(@as(?std.SemanticVersion, .{
        .major = 0,
        .minor = 3,
        .patch = 0,
    }), manifest.minimum_zest_version);
}

test "minimum_zest_version - non-string literal" {
    const gpa = testing.allocator;

    const example =
        \\.{
        \\    .name = .foo,
        \\    .fingerprint = 0x8c736521490b23df,
        \\    .version = "0.1.0",
        \\    .minimum_zest_version = 42,
        \\    .paths = .{""},
        \\}
    ;

    var ast = try Ast.parse(gpa, example, .{ .mode = .zon });
    defer ast.deinit(gpa);
    try testing.expect(ast.errors.len == 0);

    var rng = std.Random.DefaultPrng.init(0);
    var manifest = try Manifest.parse(gpa, &ast, rng.random(), .{});
    defer manifest.deinit(gpa);

    try testing.expectEqual(@as(usize, 1), manifest.errors.len);
    try testing.expect(manifest.minimum_zest_version == null);
    try testing.expect(mem.indexOf(u8, manifest.errors[0].msg, "expected string literal") != null);
}

test "minimum_zest_version - load validates against actual version" {
    const gpa = testing.allocator;
    const io = testing.io;

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    const zon =
        \\.{
        \\    .name = .foo,
        \\    .fingerprint = 0x8c736521490b23df,
        \\    .version = "0.1.0",
        \\    .minimum_zest_version = "0.4.0",
        \\    .paths = .{""},
        \\}
    ;
    try tmp.dir.writeFile(io, .{ .sub_path = basename, .data = zon });

    var arena_instance = std.heap.ArenaAllocator.init(gpa);
    defer arena_instance.deinit();
    const arena = arena_instance.allocator();

    const manifest_path: std.Build.Cache.Path = .{
        .root_dir = .{ .path = "tmp", .handle = tmp.dir },
        .sub_path = basename,
    };

    // Incompatible version fails inside Manifest.load with ErrorBundle populated.
    {
        var ast: Ast = undefined;
        var manifest: Manifest = undefined;
        var eb: std.zig.ErrorBundle.Wip = try .init(gpa);
        defer eb.deinit();
        const older = try std.SemanticVersion.parse("0.4.0-dev.3+zig.0.17.1.ecac9cab2");
        try testing.expectError(error.ErrorsBundled, load(io, arena, manifest_path, &ast, &eb, &manifest, false, older));
        try testing.expectEqual(@as(usize, 1), eb.root_list.items.len);
    }

    // Compatible version succeeds.
    {
        var ast: Ast = undefined;
        var manifest: Manifest = undefined;
        var eb: std.zig.ErrorBundle.Wip = try .init(gpa);
        defer eb.deinit();
        const matching = try std.SemanticVersion.parse("0.4.0+zig.0.17.1");
        try load(io, arena, manifest_path, &ast, &eb, &manifest, false, matching);
        try testing.expectEqual(@as(usize, 0), eb.root_list.items.len);
    }

    // Null actual_zest_version skips version enforcement.
    {
        var ast: Ast = undefined;
        var manifest: Manifest = undefined;
        var eb: std.zig.ErrorBundle.Wip = try .init(gpa);
        defer eb.deinit();
        try load(io, arena, manifest_path, &ast, &eb, &manifest, false, null);
        try testing.expectEqual(@as(usize, 0), eb.root_list.items.len);
    }
}

test "minimum_zig_version and minimum_zest_version together" {
    const gpa = testing.allocator;

    const example =
        \\.{
        \\    .name = .foo,
        \\    .fingerprint = 0x8c736521490b23df,
        \\    .version = "0.1.0",
        \\    .minimum_zig_version = "0.17.1",
        \\    .minimum_zest_version = "0.4.0-dev.3",
        \\    .paths = .{""},
        \\}
    ;

    var ast = try Ast.parse(gpa, example, .{ .mode = .zon });
    defer ast.deinit(gpa);
    try testing.expect(ast.errors.len == 0);

    var rng = std.Random.DefaultPrng.init(0);
    var manifest = try Manifest.parse(gpa, &ast, rng.random(), .{});
    defer manifest.deinit(gpa);

    try testing.expectEqual(@as(usize, 0), manifest.errors.len);
    try testing.expectEqual(@as(?std.SemanticVersion, .{
        .major = 0,
        .minor = 17,
        .patch = 1,
    }), manifest.minimum_zig_version);
    const zest_ver = manifest.minimum_zest_version orelse return error.TestFailed;
    try testing.expectEqual(@as(usize, 0), zest_ver.major);
    try testing.expectEqual(@as(usize, 4), zest_ver.minor);
    try testing.expectEqual(@as(usize, 0), zest_ver.patch);
    try testing.expectEqualStrings("dev.3", zest_ver.pre.?);
    try testing.expect(zest_ver.build == null);

    const actual = try std.SemanticVersion.parse("0.4.0-dev.3+zig.0.17.1.ecac9cab2");
    var eb: std.zig.ErrorBundle.Wip = try .init(gpa);
    defer eb.deinit();
    const src_path = try eb.addString("build.zig.zon");
    try testing.expectEqual(VersionCheck.compatible, try manifest.validateMinimumZestVersion(ast, src_path, actual, &eb));
    try testing.expectEqual(@as(usize, 0), eb.root_list.items.len);
}

test "findExistingBasename prefers build.zest.zon over build.zig.zon" {
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    try testing.expectEqual(@as(?[]const u8, null), findExistingBasename(io, tmp.dir));

    {
        const f = try tmp.dir.createFile(io, basename, .{});
        f.close(io);
    }
    try testing.expectEqualStrings(basename, findExistingBasename(io, tmp.dir).?);

    {
        const f = try tmp.dir.createFile(io, zest_basename, .{});
        f.close(io);
    }
    try testing.expectEqualStrings(zest_basename, findExistingBasename(io, tmp.dir).?);
}
