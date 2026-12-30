//! `zest tool pprof` — Zero-dependency native Google `perftools.profiles.Profile`
//! decoder, profiler analyzer, interactive SVG flamegraph generator, TTY REPL,
//! and embedded dark-mode web UI (`-http`).
//!
//! Why: Zest emits standard `.pb` and `.pb.gz` profiles via `std.zest.pprof` (and
//! users also collect profiles from Go, Rust, perf, and jemalloc). Shipping a
//! self-contained `zest tool pprof` eliminates any external Go/Graphviz/Perl
//! dependency while preserving `go tool pprof` CLI muscle memory.
//!
//! How:
//! - Auto-detects RFC 1952 gzip magic (`0x1f 0x8b`) and inflates with a strict
//!   bounded output cap (`max_decompressed_bytes = 128 MiB`) to prevent gzip-bomb
//!   OOMs, then decodes protobuf wire format directly into flat contiguous slices.
//! - Resolves arbitrary/sparse `Location.id`, `Function.id`, and `Mapping.id`
//!   values in O(1) via hash maps, and aggregates per-function flat/cum metrics
//!   with per-sample stamp deduplication so recursive calls never double-count `cum`.
//! - Builds an intrusive flat-array folded stack trie (`TrieNode`) and caller/callee
//!   edge table in a single pass, powering `-top`, `-tree`, `-peek`, `-flamegraph`,
//!   `-diff_base`, REPL, and `/api/profile` JSON with zero per-node heap allocations.

const std = @import("std");
const Io = std.Io;
const net = Io.net;
const http = std.http;
const mem = std.mem;
const math = std.math;
const flate = std.compress.flate;
const Allocator = mem.Allocator;

/// Maximum uncompressed profile size (128 MiB) enforced during decoding to guard
/// against gzip bombs or corrupted length prefixes.
pub const max_decompressed_bytes: usize = 128 * 1024 * 1024;

/// Upper bound on elements per decoded protobuf table to guard against crafted
/// input amplification attacks.
pub const max_elements_per_table: usize = 4 * 1024 * 1024;

/// Sentinel `fn_idx` used by the synthetic root node of the flamegraph trie.
const root_fn_sentinel: u32 = math.maxInt(u32);
/// Sentinel child/sibling index meaning "no node".
const no_node: u32 = math.maxInt(u32);

/// `(type, unit)` pair indexing `DecodedProfile.string_spans`, matching
/// `perftools.profiles.ValueType`.
pub const ValueType = struct {
    type: i64 = 0,
    unit: i64 = 0,
};

/// Contiguous byte slice descriptor inside a flat string buffer.
pub const Span = struct {
    start: u32,
    len: u32,
};

/// Decoded stack sample referencing flat spans in `sample_loc_ids` (leaf-first)
/// and `sample_values`.
pub const Sample = struct {
    loc_start: u32,
    loc_len: u32,
    val_start: u32,
    val_len: u32,
};

/// Decoded memory mapping entry matching `perftools.profiles.Mapping`.
pub const Mapping = struct {
    id: u64 = 0,
    memory_start: u64 = 0,
    memory_limit: u64 = 0,
    file_offset: u64 = 0,
    filename: i64 = 0,
    build_id: i64 = 0,
    has_functions: bool = false,
    has_filenames: bool = false,
    has_line_numbers: bool = false,
    has_inline_frames: bool = false,
};

/// Decoded source line attribution within a `Location`, matching `perftools.profiles.Line`.
pub const Line = struct {
    function_id: u64 = 0,
    line: i64 = 0,
};

/// Decoded instruction address entry matching `perftools.profiles.Location`.
pub const Location = struct {
    id: u64 = 0,
    mapping_id: u64 = 0,
    address: u64 = 0,
    line_start: u32 = 0,
    line_len: u32 = 0,
    is_folded: bool = false,
};

/// Decoded function symbol metadata matching `perftools.profiles.Function`.
pub const Function = struct {
    id: u64 = 0,
    name: i64 = 0,
    system_name: i64 = 0,
    filename: i64 = 0,
    start_line: i64 = 0,
};

/// Errors returned when decompressing or decoding a `.pb` / `.pb.gz` profile.
pub const DecodeError = error{
    InvalidGzip,
    ProfileTooLarge,
    TruncatedInput,
    InvalidVarint,
    InvalidWireType,
    UnsupportedWireType,
    InvalidFieldType,
    TooManyElements,
} || Allocator.Error;

// ============================================================================
// Protobuf Wire Cursor & Bounded Gzip Decompressor
// ============================================================================

/// Zero-allocation cursor over a protobuf wire-format byte slice.
const PbCursor = struct {
    bytes: []const u8,
    pos: usize = 0,

    fn isEof(self: *const PbCursor) bool {
        return self.pos >= self.bytes.len;
    }

    fn readByte(self: *PbCursor) DecodeError!u8 {
        if (self.pos >= self.bytes.len) return error.TruncatedInput;
        const b = self.bytes[self.pos];
        self.pos += 1;
        return b;
    }

    /// Reads an unsigned base-128 varint (up to 64 bits / 10 bytes).
    fn readVarint(self: *PbCursor) DecodeError!u64 {
        var result: u64 = 0;
        var shift: u6 = 0;
        var count: u8 = 0;
        while (count < 10) : (count += 1) {
            const b = try self.readByte();
            if (count == 9 and b > 1) return error.InvalidVarint;
            result |= @as(u64, b & 0x7f) << shift;
            if ((b & 0x80) == 0) return result;
            if (count < 9) shift += 7;
        }
        return error.InvalidVarint;
    }

    const Tag = struct {
        field_num: u32,
        wire_type: u3,
    };

    /// Reads a protobuf `(field_number, wire_type)` tag, rejecting field 0 and
    /// reserved/group wire types cleanly.
    fn readTag(self: *PbCursor) DecodeError!Tag {
        const raw = try self.readVarint();
        const wire_raw: u3 = @truncate(raw & 0x7);
        const field_raw = raw >> 3;
        if (field_raw == 0 or field_raw > math.maxInt(u32)) return error.InvalidFieldType;
        switch (wire_raw) {
            0, 1, 2, 5 => {},
            3, 4 => return error.UnsupportedWireType,
            6, 7 => return error.InvalidWireType,
        }
        return .{
            .field_num = @intCast(field_raw),
            .wire_type = wire_raw,
        };
    }

    /// Reads a length-delimited byte slice without copying.
    fn readBytes(self: *PbCursor) DecodeError![]const u8 {
        const len_u64 = try self.readVarint();
        if (len_u64 > self.bytes.len - self.pos) return error.TruncatedInput;
        const len: usize = @intCast(len_u64);
        const slice = self.bytes[self.pos .. self.pos + len];
        self.pos += len;
        return slice;
    }

    /// Safely skips an unknown field payload according to its protobuf wire type.
    fn skipField(self: *PbCursor, wire_type: u3) DecodeError!void {
        switch (wire_type) {
            0 => _ = try self.readVarint(),
            1 => {
                if (self.bytes.len - self.pos < 8) return error.TruncatedInput;
                self.pos += 8;
            },
            2 => _ = try self.readBytes(),
            5 => {
                if (self.bytes.len - self.pos < 4) return error.TruncatedInput;
                self.pos += 4;
            },
            3, 4 => return error.UnsupportedWireType,
            6, 7 => return error.InvalidWireType,
        }
    }
};

/// Inflates RFC 1952 gzip streams (including concatenated multi-member streams)
/// into a newly allocated buffer bounded by `max_bytes`, verifying each member's
/// CRC32 and ISIZE (mod 2^32) trailer before accepting the output.
/// Allocates the 64 KiB inflate window on `gpa` to keep stack usage tiny.
fn decompressGzipBounded(gpa: Allocator, raw: []const u8, max_bytes: usize) DecodeError![]u8 {
    // RFC 1952 requires at least a 10-byte header and an 8-byte CRC32+ISIZE trailer.
    if (raw.len < 18) return error.InvalidGzip;

    const window = try gpa.alloc(u8, flate.max_window_len);
    defer gpa.free(window);

    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);

    var in_reader: Io.Reader = .fixed(raw);
    var chunk: [16384]u8 = undefined;

    while (in_reader.seek < in_reader.end) {
        const remaining = in_reader.end - in_reader.seek;
        if (remaining < 18) return error.InvalidGzip;
        if (raw[in_reader.seek] != 0x1f or raw[in_reader.seek + 1] != 0x8b) {
            return error.InvalidGzip;
        }
        var decomp: flate.Decompress = .init(&in_reader, .gzip, window);
        var crc = std.hash.Crc32.init();
        var member_len: u32 = 0;
        while (true) {
            const n = decomp.reader.readSliceShort(&chunk) catch {
                return error.InvalidGzip;
            };
            if (n == 0) break;
            if (n > max_bytes or out.items.len > max_bytes - n) {
                return error.ProfileTooLarge;
            }
            crc.update(chunk[0..n]);
            member_len +%= @truncate(n);
            try out.appendSlice(gpa, chunk[0..n]);
        }
        if (decomp.err != null) return error.InvalidGzip;
        // flate.Decompress parses the 8-byte RFC 1952 trailer into container_metadata.gzip
        // without checking it; verify both CRC32 and ISIZE (mod 2^32) per member.
        if (crc.final() != decomp.container_metadata.gzip.crc or
            member_len != decomp.container_metadata.gzip.count)
        {
            return error.InvalidGzip;
        }
    }
    return try out.toOwnedSlice(gpa);
}

// ============================================================================
// DecodedProfile
// ============================================================================

/// Owned, decoded representation of a `perftools.profiles.Profile` message in
/// flat contiguous arrays with O(1) ID lookup hash maps.
pub const DecodedProfile = struct {
    gpa: Allocator,

    sample_types: []ValueType = &.{},
    samples: []Sample = &.{},
    sample_loc_ids: []u64 = &.{},
    sample_values: []i64 = &.{},
    mappings: []Mapping = &.{},
    locations: []Location = &.{},
    lines: []Line = &.{},
    functions: []Function = &.{},
    string_bytes: []u8 = &.{},
    string_spans: []Span = &.{},
    comments: []i64 = &.{},

    loc_id_to_idx: std.AutoHashMapUnmanaged(u64, u32) = .empty,
    fn_id_to_idx: std.AutoHashMapUnmanaged(u64, u32) = .empty,
    map_id_to_idx: std.AutoHashMapUnmanaged(u64, u32) = .empty,

    drop_frames: i64 = 0,
    keep_frames: i64 = 0,
    time_nanos: i64 = 0,
    duration_nanos: i64 = 0,
    period_type: ValueType = .{},
    period: i64 = 0,
    default_sample_type: i64 = 0,

    /// Releases all buffers and index maps owned by this decoded profile.
    pub fn deinit(self: *DecodedProfile) void {
        self.gpa.free(self.sample_types);
        self.gpa.free(self.samples);
        self.gpa.free(self.sample_loc_ids);
        self.gpa.free(self.sample_values);
        self.gpa.free(self.mappings);
        self.gpa.free(self.locations);
        self.gpa.free(self.lines);
        self.gpa.free(self.functions);
        self.gpa.free(self.string_bytes);
        self.gpa.free(self.string_spans);
        self.gpa.free(self.comments);
        self.loc_id_to_idx.deinit(self.gpa);
        self.fn_id_to_idx.deinit(self.gpa);
        self.map_id_to_idx.deinit(self.gpa);
        self.* = undefined;
    }

    /// Returns the string stored at `idx` in `string_table`, or `""` if out of range.
    pub fn string(self: *const DecodedProfile, idx: i64) []const u8 {
        if (idx < 0) return "";
        const u: usize = @intCast(idx);
        if (u >= self.string_spans.len) return "";
        const sp = self.string_spans[u];
        return self.string_bytes[sp.start..][0..sp.len];
    }

    /// Looks up a `Location` by its arbitrary non-zero `Location.id`.
    pub fn findLocation(self: *const DecodedProfile, id: u64) ?Location {
        const idx = self.loc_id_to_idx.get(id) orelse return null;
        return self.locations[idx];
    }

    /// Looks up a `Function` by its arbitrary non-zero `Function.id`.
    pub fn findFunction(self: *const DecodedProfile, id: u64) ?Function {
        const idx = self.fn_id_to_idx.get(id) orelse return null;
        return self.functions[idx];
    }

    /// Looks up a `Mapping` by its arbitrary non-zero `Mapping.id`.
    pub fn findMapping(self: *const DecodedProfile, id: u64) ?Mapping {
        const idx = self.map_id_to_idx.get(id) orelse return null;
        return self.mappings[idx];
    }

    /// Decodes a `.pb` or gzipped `.pb.gz` profile using the default 128 MiB limit.
    pub fn decode(gpa: Allocator, raw: []const u8) DecodeError!DecodedProfile {
        return decodeWithLimit(gpa, raw, max_decompressed_bytes);
    }

    /// Decodes a `.pb` or gzipped `.pb.gz` profile enforcing an explicit uncompressed
    /// byte cap `max_bytes`.
    pub fn decodeWithLimit(gpa: Allocator, raw: []const u8, max_bytes: usize) DecodeError!DecodedProfile {
        const is_gzip = raw.len >= 2 and raw[0] == 0x1f and raw[1] == 0x8b;
        const owned_plain: ?[]u8 = if (is_gzip)
            try decompressGzipBounded(gpa, raw, max_bytes)
        else
            null;
        defer if (owned_plain) |buf| gpa.free(buf);

        const pb_bytes = owned_plain orelse raw;
        if (pb_bytes.len > max_bytes) return error.ProfileTooLarge;

        return decodeProtobuf(gpa, pb_bytes);
    }

    fn decodeProtobuf(gpa: Allocator, pb_bytes: []const u8) DecodeError!DecodedProfile {
        var sample_types: std.ArrayList(ValueType) = .empty;
        errdefer sample_types.deinit(gpa);
        var samples: std.ArrayList(Sample) = .empty;
        errdefer samples.deinit(gpa);
        var sample_loc_ids: std.ArrayList(u64) = .empty;
        errdefer sample_loc_ids.deinit(gpa);
        var sample_values: std.ArrayList(i64) = .empty;
        errdefer sample_values.deinit(gpa);
        var mappings: std.ArrayList(Mapping) = .empty;
        errdefer mappings.deinit(gpa);
        var locations: std.ArrayList(Location) = .empty;
        errdefer locations.deinit(gpa);
        var lines: std.ArrayList(Line) = .empty;
        errdefer lines.deinit(gpa);
        var functions: std.ArrayList(Function) = .empty;
        errdefer functions.deinit(gpa);
        var string_bytes: std.ArrayList(u8) = .empty;
        errdefer string_bytes.deinit(gpa);
        var string_spans: std.ArrayList(Span) = .empty;
        errdefer string_spans.deinit(gpa);
        var comments: std.ArrayList(i64) = .empty;
        errdefer comments.deinit(gpa);

        var loc_id_to_idx: std.AutoHashMapUnmanaged(u64, u32) = .empty;
        errdefer loc_id_to_idx.deinit(gpa);
        var fn_id_to_idx: std.AutoHashMapUnmanaged(u64, u32) = .empty;
        errdefer fn_id_to_idx.deinit(gpa);
        var map_id_to_idx: std.AutoHashMapUnmanaged(u64, u32) = .empty;
        errdefer map_id_to_idx.deinit(gpa);

        var drop_frames: i64 = 0;
        var keep_frames: i64 = 0;
        var time_nanos: i64 = 0;
        var duration_nanos: i64 = 0;
        var period_type: ValueType = .{};
        var period: i64 = 0;
        var default_sample_type: i64 = 0;

        var cur: PbCursor = .{ .bytes = pb_bytes };
        while (!cur.isEof()) {
            const tag = try cur.readTag();
            switch (tag.field_num) {
                1 => { // repeated ValueType sample_type
                    if (tag.wire_type != 2) return error.InvalidFieldType;
                    if (sample_types.items.len >= max_elements_per_table) return error.TooManyElements;
                    const sub = try cur.readBytes();
                    try sample_types.append(gpa, try decodeValueType(sub));
                },
                2 => { // repeated Sample sample
                    if (tag.wire_type != 2) return error.InvalidFieldType;
                    if (samples.items.len >= max_elements_per_table) return error.TooManyElements;
                    const sub = try cur.readBytes();
                    try decodeSample(gpa, sub, &samples, &sample_loc_ids, &sample_values);
                },
                3 => { // repeated Mapping mapping
                    if (tag.wire_type != 2) return error.InvalidFieldType;
                    if (mappings.items.len >= max_elements_per_table) return error.TooManyElements;
                    const sub = try cur.readBytes();
                    const m = try decodeMapping(sub);
                    const idx: u32 = @intCast(mappings.items.len);
                    try mappings.append(gpa, m);
                    if (m.id != 0) try map_id_to_idx.put(gpa, m.id, idx);
                },
                4 => { // repeated Location location
                    if (tag.wire_type != 2) return error.InvalidFieldType;
                    if (locations.items.len >= max_elements_per_table) return error.TooManyElements;
                    const sub = try cur.readBytes();
                    const loc = try decodeLocation(gpa, sub, &lines);
                    const idx: u32 = @intCast(locations.items.len);
                    try locations.append(gpa, loc);
                    if (loc.id != 0) try loc_id_to_idx.put(gpa, loc.id, idx);
                },
                5 => { // repeated Function function
                    if (tag.wire_type != 2) return error.InvalidFieldType;
                    if (functions.items.len >= max_elements_per_table) return error.TooManyElements;
                    const sub = try cur.readBytes();
                    const f = try decodeFunction(sub);
                    const idx: u32 = @intCast(functions.items.len);
                    try functions.append(gpa, f);
                    if (f.id != 0) try fn_id_to_idx.put(gpa, f.id, idx);
                },
                6 => { // repeated string string_table
                    if (tag.wire_type != 2) return error.InvalidFieldType;
                    if (string_spans.items.len >= max_elements_per_table) return error.TooManyElements;
                    const s = try cur.readBytes();
                    if (s.len > math.maxInt(u32) or string_bytes.items.len > math.maxInt(u32) - s.len) {
                        return error.ProfileTooLarge;
                    }
                    const start: u32 = @intCast(string_bytes.items.len);
                    try string_bytes.appendSlice(gpa, s);
                    try string_spans.append(gpa, .{ .start = start, .len = @intCast(s.len) });
                },
                7 => { // int64 drop_frames
                    if (tag.wire_type != 0) return error.InvalidFieldType;
                    drop_frames = @bitCast(try cur.readVarint());
                },
                8 => { // int64 keep_frames
                    if (tag.wire_type != 0) return error.InvalidFieldType;
                    keep_frames = @bitCast(try cur.readVarint());
                },
                9 => { // int64 time_nanos
                    if (tag.wire_type != 0) return error.InvalidFieldType;
                    time_nanos = @bitCast(try cur.readVarint());
                },
                10 => { // int64 duration_nanos
                    if (tag.wire_type != 0) return error.InvalidFieldType;
                    duration_nanos = @bitCast(try cur.readVarint());
                },
                11 => { // ValueType period_type
                    if (tag.wire_type != 2) return error.InvalidFieldType;
                    period_type = try decodeValueType(try cur.readBytes());
                },
                12 => { // int64 period
                    if (tag.wire_type != 0) return error.InvalidFieldType;
                    period = @bitCast(try cur.readVarint());
                },
                13 => { // repeated int64 comment (packed or unpacked)
                    if (tag.wire_type == 0) {
                        if (comments.items.len >= max_elements_per_table) return error.TooManyElements;
                        try comments.append(gpa, @bitCast(try cur.readVarint()));
                    } else if (tag.wire_type == 2) {
                        var packed_cur: PbCursor = .{ .bytes = try cur.readBytes() };
                        while (!packed_cur.isEof()) {
                            if (comments.items.len >= max_elements_per_table) return error.TooManyElements;
                            try comments.append(gpa, @bitCast(try packed_cur.readVarint()));
                        }
                    } else {
                        return error.InvalidFieldType;
                    }
                },
                14 => { // int64 default_sample_type
                    if (tag.wire_type != 0) return error.InvalidFieldType;
                    default_sample_type = @bitCast(try cur.readVarint());
                },
                else => try cur.skipField(tag.wire_type),
            }
        }

        const owned_sample_types = try sample_types.toOwnedSlice(gpa);
        errdefer gpa.free(owned_sample_types);
        const owned_samples = try samples.toOwnedSlice(gpa);
        errdefer gpa.free(owned_samples);
        const owned_sample_loc_ids = try sample_loc_ids.toOwnedSlice(gpa);
        errdefer gpa.free(owned_sample_loc_ids);
        const owned_sample_values = try sample_values.toOwnedSlice(gpa);
        errdefer gpa.free(owned_sample_values);
        const owned_mappings = try mappings.toOwnedSlice(gpa);
        errdefer gpa.free(owned_mappings);
        const owned_locations = try locations.toOwnedSlice(gpa);
        errdefer gpa.free(owned_locations);
        const owned_lines = try lines.toOwnedSlice(gpa);
        errdefer gpa.free(owned_lines);
        const owned_functions = try functions.toOwnedSlice(gpa);
        errdefer gpa.free(owned_functions);
        const owned_string_bytes = try string_bytes.toOwnedSlice(gpa);
        errdefer gpa.free(owned_string_bytes);
        const owned_string_spans = try string_spans.toOwnedSlice(gpa);
        errdefer gpa.free(owned_string_spans);
        const owned_comments = try comments.toOwnedSlice(gpa);
        errdefer gpa.free(owned_comments);

        return .{
            .gpa = gpa,
            .sample_types = owned_sample_types,
            .samples = owned_samples,
            .sample_loc_ids = owned_sample_loc_ids,
            .sample_values = owned_sample_values,
            .mappings = owned_mappings,
            .locations = owned_locations,
            .lines = owned_lines,
            .functions = owned_functions,
            .string_bytes = owned_string_bytes,
            .string_spans = owned_string_spans,
            .comments = owned_comments,
            .loc_id_to_idx = loc_id_to_idx,
            .fn_id_to_idx = fn_id_to_idx,
            .map_id_to_idx = map_id_to_idx,
            .drop_frames = drop_frames,
            .keep_frames = keep_frames,
            .time_nanos = time_nanos,
            .duration_nanos = duration_nanos,
            .period_type = period_type,
            .period = period,
            .default_sample_type = default_sample_type,
        };
    }

    fn decodeValueType(bytes: []const u8) DecodeError!ValueType {
        var vt: ValueType = .{};
        var cur: PbCursor = .{ .bytes = bytes };
        while (!cur.isEof()) {
            const tag = try cur.readTag();
            switch (tag.field_num) {
                1 => {
                    if (tag.wire_type != 0) return error.InvalidFieldType;
                    vt.type = @bitCast(try cur.readVarint());
                },
                2 => {
                    if (tag.wire_type != 0) return error.InvalidFieldType;
                    vt.unit = @bitCast(try cur.readVarint());
                },
                else => try cur.skipField(tag.wire_type),
            }
        }
        return vt;
    }

    fn decodeSample(
        gpa: Allocator,
        bytes: []const u8,
        samples: *std.ArrayList(Sample),
        sample_loc_ids: *std.ArrayList(u64),
        sample_values: *std.ArrayList(i64),
    ) DecodeError!void {
        const loc_start: u32 = @intCast(sample_loc_ids.items.len);
        const val_start: u32 = @intCast(sample_values.items.len);
        var cur: PbCursor = .{ .bytes = bytes };
        while (!cur.isEof()) {
            const tag = try cur.readTag();
            switch (tag.field_num) {
                1 => { // repeated uint64 location_id (packed or unpacked)
                    if (tag.wire_type == 0) {
                        if (sample_loc_ids.items.len >= max_elements_per_table) return error.TooManyElements;
                        try sample_loc_ids.append(gpa, try cur.readVarint());
                    } else if (tag.wire_type == 2) {
                        var packed_cur: PbCursor = .{ .bytes = try cur.readBytes() };
                        while (!packed_cur.isEof()) {
                            if (sample_loc_ids.items.len >= max_elements_per_table) return error.TooManyElements;
                            try sample_loc_ids.append(gpa, try packed_cur.readVarint());
                        }
                    } else {
                        return error.InvalidFieldType;
                    }
                },
                2 => { // repeated int64 value (packed or unpacked)
                    if (tag.wire_type == 0) {
                        if (sample_values.items.len >= max_elements_per_table) return error.TooManyElements;
                        try sample_values.append(gpa, @bitCast(try cur.readVarint()));
                    } else if (tag.wire_type == 2) {
                        var packed_cur: PbCursor = .{ .bytes = try cur.readBytes() };
                        while (!packed_cur.isEof()) {
                            if (sample_values.items.len >= max_elements_per_table) return error.TooManyElements;
                            try sample_values.append(gpa, @bitCast(try packed_cur.readVarint()));
                        }
                    } else {
                        return error.InvalidFieldType;
                    }
                },
                else => try cur.skipField(tag.wire_type),
            }
        }
        try samples.append(gpa, .{
            .loc_start = loc_start,
            .loc_len = @intCast(sample_loc_ids.items.len - loc_start),
            .val_start = val_start,
            .val_len = @intCast(sample_values.items.len - val_start),
        });
    }

    fn decodeMapping(bytes: []const u8) DecodeError!Mapping {
        var m: Mapping = .{};
        var cur: PbCursor = .{ .bytes = bytes };
        while (!cur.isEof()) {
            const tag = try cur.readTag();
            switch (tag.field_num) {
                1 => {
                    if (tag.wire_type != 0) return error.InvalidFieldType;
                    m.id = try cur.readVarint();
                },
                2 => {
                    if (tag.wire_type != 0) return error.InvalidFieldType;
                    m.memory_start = try cur.readVarint();
                },
                3 => {
                    if (tag.wire_type != 0) return error.InvalidFieldType;
                    m.memory_limit = try cur.readVarint();
                },
                4 => {
                    if (tag.wire_type != 0) return error.InvalidFieldType;
                    m.file_offset = try cur.readVarint();
                },
                5 => {
                    if (tag.wire_type != 0) return error.InvalidFieldType;
                    m.filename = @bitCast(try cur.readVarint());
                },
                6 => {
                    if (tag.wire_type != 0) return error.InvalidFieldType;
                    m.build_id = @bitCast(try cur.readVarint());
                },
                7 => {
                    if (tag.wire_type != 0) return error.InvalidFieldType;
                    m.has_functions = (try cur.readVarint()) != 0;
                },
                8 => {
                    if (tag.wire_type != 0) return error.InvalidFieldType;
                    m.has_filenames = (try cur.readVarint()) != 0;
                },
                9 => {
                    if (tag.wire_type != 0) return error.InvalidFieldType;
                    m.has_line_numbers = (try cur.readVarint()) != 0;
                },
                10 => {
                    if (tag.wire_type != 0) return error.InvalidFieldType;
                    m.has_inline_frames = (try cur.readVarint()) != 0;
                },
                else => try cur.skipField(tag.wire_type),
            }
        }
        return m;
    }

    fn decodeLine(bytes: []const u8) DecodeError!Line {
        var ln: Line = .{};
        var cur: PbCursor = .{ .bytes = bytes };
        while (!cur.isEof()) {
            const tag = try cur.readTag();
            switch (tag.field_num) {
                1 => {
                    if (tag.wire_type != 0) return error.InvalidFieldType;
                    ln.function_id = try cur.readVarint();
                },
                2 => {
                    if (tag.wire_type != 0) return error.InvalidFieldType;
                    ln.line = @bitCast(try cur.readVarint());
                },
                else => try cur.skipField(tag.wire_type),
            }
        }
        return ln;
    }

    fn decodeLocation(gpa: Allocator, bytes: []const u8, lines: *std.ArrayList(Line)) DecodeError!Location {
        const line_start: u32 = @intCast(lines.items.len);
        var loc: Location = .{ .line_start = line_start };
        var cur: PbCursor = .{ .bytes = bytes };
        while (!cur.isEof()) {
            const tag = try cur.readTag();
            switch (tag.field_num) {
                1 => {
                    if (tag.wire_type != 0) return error.InvalidFieldType;
                    loc.id = try cur.readVarint();
                },
                2 => {
                    if (tag.wire_type != 0) return error.InvalidFieldType;
                    loc.mapping_id = try cur.readVarint();
                },
                3 => {
                    if (tag.wire_type != 0) return error.InvalidFieldType;
                    loc.address = try cur.readVarint();
                },
                4 => {
                    if (tag.wire_type != 2) return error.InvalidFieldType;
                    if (lines.items.len >= max_elements_per_table) return error.TooManyElements;
                    try lines.append(gpa, try decodeLine(try cur.readBytes()));
                },
                5 => {
                    if (tag.wire_type != 0) return error.InvalidFieldType;
                    loc.is_folded = (try cur.readVarint()) != 0;
                },
                else => try cur.skipField(tag.wire_type),
            }
        }
        loc.line_len = @intCast(lines.items.len - line_start);
        return loc;
    }

    fn decodeFunction(bytes: []const u8) DecodeError!Function {
        var f: Function = .{};
        var cur: PbCursor = .{ .bytes = bytes };
        while (!cur.isEof()) {
            const tag = try cur.readTag();
            switch (tag.field_num) {
                1 => {
                    if (tag.wire_type != 0) return error.InvalidFieldType;
                    f.id = try cur.readVarint();
                },
                2 => {
                    if (tag.wire_type != 0) return error.InvalidFieldType;
                    f.name = @bitCast(try cur.readVarint());
                },
                3 => {
                    if (tag.wire_type != 0) return error.InvalidFieldType;
                    f.system_name = @bitCast(try cur.readVarint());
                },
                4 => {
                    if (tag.wire_type != 0) return error.InvalidFieldType;
                    f.filename = @bitCast(try cur.readVarint());
                },
                5 => {
                    if (tag.wire_type != 0) return error.InvalidFieldType;
                    f.start_line = @bitCast(try cur.readVarint());
                },
                else => try cur.skipField(tag.wire_type),
            }
        }
        return f;
    }
};

// ============================================================================
// Unit Formatting
// ============================================================================

/// Formats a signed sample value with clean pprof units (`ns`/`us`/`ms`/`s`,
/// `B`/`KiB`/`MiB`/`GiB`, or counts) into `buf` without heap allocation.
///
/// Uses `@abs` so `math.minInt(i64)` never overflows. When `force_sign` is true
/// (e.g. in `-diff_base` mode), positive values receive an explicit `+` prefix.
pub fn formatUnitValue(buf: []u8, value: i64, unit: []const u8, force_sign: bool) []const u8 {
    const sign_str: []const u8 = if (value < 0)
        "-"
    else if (force_sign and value > 0)
        "+"
    else
        "";
    const abs_u: u64 = @abs(value);

    if (mem.eql(u8, unit, "nanoseconds") or mem.eql(u8, unit, "ns")) {
        return formatDurationNs(buf, sign_str, abs_u);
    }
    if (mem.eql(u8, unit, "microseconds") or mem.eql(u8, unit, "us")) {
        const f: f64 = @floatFromInt(abs_u);
        if (abs_u < 1_000) return std.fmt.bufPrint(buf, "{s}{d}us", .{ sign_str, abs_u }) catch "";
        if (abs_u < 1_000_000) return std.fmt.bufPrint(buf, "{s}{d:.2}ms", .{ sign_str, f / 1_000.0 }) catch "";
        return std.fmt.bufPrint(buf, "{s}{d:.2}s", .{ sign_str, f / 1_000_000.0 }) catch "";
    }
    if (mem.eql(u8, unit, "milliseconds") or mem.eql(u8, unit, "ms")) {
        const f: f64 = @floatFromInt(abs_u);
        if (abs_u < 1_000) return std.fmt.bufPrint(buf, "{s}{d}ms", .{ sign_str, abs_u }) catch "";
        return std.fmt.bufPrint(buf, "{s}{d:.2}s", .{ sign_str, f / 1_000.0 }) catch "";
    }
    if (mem.eql(u8, unit, "seconds") or mem.eql(u8, unit, "s")) {
        return std.fmt.bufPrint(buf, "{s}{d}s", .{ sign_str, abs_u }) catch "";
    }
    if (mem.eql(u8, unit, "bytes") or mem.eql(u8, unit, "B")) {
        const f: f64 = @floatFromInt(abs_u);
        if (abs_u < 1024) return std.fmt.bufPrint(buf, "{s}{d}B", .{ sign_str, abs_u }) catch "";
        if (abs_u < 1024 * 1024) return std.fmt.bufPrint(buf, "{s}{d:.2}KiB", .{ sign_str, f / 1024.0 }) catch "";
        if (abs_u < 1024 * 1024 * 1024) return std.fmt.bufPrint(buf, "{s}{d:.2}MiB", .{ sign_str, f / (1024.0 * 1024.0) }) catch "";
        return std.fmt.bufPrint(buf, "{s}{d:.2}GiB", .{ sign_str, f / (1024.0 * 1024.0 * 1024.0) }) catch "";
    }

    return std.fmt.bufPrint(buf, "{s}{d}", .{ sign_str, abs_u }) catch "";
}

fn formatDurationNs(buf: []u8, sign_str: []const u8, abs_ns: u64) []const u8 {
    const f: f64 = @floatFromInt(abs_ns);
    if (abs_ns < 1_000) return std.fmt.bufPrint(buf, "{s}{d}ns", .{ sign_str, abs_ns }) catch "";
    if (abs_ns < 1_000_000) return std.fmt.bufPrint(buf, "{s}{d:.2}us", .{ sign_str, f / 1_000.0 }) catch "";
    if (abs_ns < 1_000_000_000) return std.fmt.bufPrint(buf, "{s}{d:.2}ms", .{ sign_str, f / 1_000_000.0 }) catch "";
    return std.fmt.bufPrint(buf, "{s}{d:.2}s", .{ sign_str, f / 1_000_000_000.0 }) catch "";
}

/// Formats a signed or unsigned percentage (`+12.34%`, `-5.00%`, `42.10%`).
fn formatPercent(buf: []u8, value: i64, denom_abs: f64, force_sign: bool) []const u8 {
    if (denom_abs <= 0.0) return std.fmt.bufPrint(buf, "0.00%", .{}) catch "";
    const pct = (@as(f64, @floatFromInt(value)) * 100.0) / denom_abs;
    if (force_sign and pct > 0.0) {
        return std.fmt.bufPrint(buf, "+{d:.2}%", .{pct}) catch "";
    }
    return std.fmt.bufPrint(buf, "{d:.2}%", .{pct}) catch "";
}

// ============================================================================
// Sample Type Resolution & Aggregation Engine
// ============================================================================

/// Options controlling metric selection and stack filtering during aggregation.
pub const AggregateOptions = struct {
    sample_index: ?[]const u8 = null,
    focus: ?[]const u8 = null,
    ignore: ?[]const u8 = null,
};

/// Errors produced when selecting sample types or building aggregated views.
pub const AggregateError = error{
    UnknownSampleType,
    SampleIndexOutOfRange,
    IncompatibleDiffSampleType,
} || Allocator.Error;

/// Resolves `-sample_index=<name|index>` against `profile.sample_types`.
///
/// When `spec` is null or empty, follows `go tool pprof` semantics: uses
/// `default_sample_type` (string table index) if it matches a `sample_type`,
/// otherwise defaults to the last `sample_type` column (or `0` when the profile
/// has no `sample_types`). Explicit non-empty `spec` values on an empty
/// `sample_types` table are rejected so callers never index out of bounds.
pub fn resolveSampleIndex(profile: *const DecodedProfile, spec: ?[]const u8) AggregateError!usize {
    if (profile.sample_types.len == 0) {
        if (spec) |s| {
            if (s.len > 0) {
                if (std.fmt.parseInt(usize, s, 10)) |_| {
                    return error.SampleIndexOutOfRange;
                } else |_| {
                    return error.UnknownSampleType;
                }
            }
        }
        return 0;
    }

    if (spec) |s| {
        if (s.len > 0) {
            if (std.fmt.parseInt(usize, s, 10)) |idx| {
                if (idx >= profile.sample_types.len) return error.SampleIndexOutOfRange;
                return idx;
            } else |_| {}

            for (profile.sample_types, 0..) |st, i| {
                if (mem.eql(u8, profile.string(st.type), s)) return i;
            }
            for (profile.sample_types, 0..) |st, i| {
                if (std.ascii.eqlIgnoreCase(profile.string(st.type), s)) return i;
            }
            return error.UnknownSampleType;
        }
    }

    if (profile.default_sample_type > 0) {
        const def_name = profile.string(profile.default_sample_type);
        if (def_name.len > 0) {
            for (profile.sample_types, 0..) |st, i| {
                if (mem.eql(u8, profile.string(st.type), def_name)) return i;
            }
        }
    }
    return profile.sample_types.len - 1;
}

/// Resolves the matching sample column in a `-diff_base` profile by sample type
/// name and unit. Always matches by name (never raw column index, since base and
/// target profiles may order `sample_types` differently) and rejects missing
/// sample types or mismatched units rather than silently subtracting apples from
/// oranges.
fn resolveDiffBaseSampleIndex(
    bp: *const DecodedProfile,
    type_name: []const u8,
    unit: []const u8,
) AggregateError!usize {
    for (bp.sample_types, 0..) |st, i| {
        if (mem.eql(u8, bp.string(st.type), type_name)) {
            if (!mem.eql(u8, bp.string(st.unit), unit)) return error.IncompatibleDiffSampleType;
            return i;
        }
    }
    for (bp.sample_types, 0..) |st, i| {
        if (std.ascii.eqlIgnoreCase(bp.string(st.type), type_name)) {
            if (!mem.eql(u8, bp.string(st.unit), unit)) return error.IncompatibleDiffSampleType;
            return i;
        }
    }
    return error.IncompatibleDiffSampleType;
}

/// Evaluates `-focus` and `-ignore` substring filters directly against a raw
/// sample's location stack without interning functions or allocating heap memory.
/// Used by both `AggregatedProfile.Builder` (so filtered-out zero-count functions
/// never bloat `agg.functions`) and `renderTraces` (guaranteeing identical filter
/// semantics across all views).
fn samplePassesFilter(
    profile: *const DecodedProfile,
    loc_ids: []const u64,
    focus: ?[]const u8,
    ignore: ?[]const u8,
) bool {
    const focus_pat = if (focus) |p| (if (p.len > 0) p else null) else null;
    const ignore_pat = if (ignore) |p| (if (p.len > 0) p else null) else null;
    if (focus_pat == null and ignore_pat == null) return true;

    var focus_ok = (focus_pat == null);
    var addr_buf: [64]u8 = undefined;

    for (loc_ids) |loc_id| {
        if (profile.findLocation(loc_id)) |loc| {
            if (loc.line_len > 0) {
                const loc_lines = profile.lines[loc.line_start..][0..loc.line_len];
                for (loc_lines) |ln| {
                    const disp: []const u8 = if (profile.findFunction(ln.function_id)) |f| blk: {
                        const raw_name = profile.string(f.name);
                        const sys_name = profile.string(f.system_name);
                        break :blk if (raw_name.len > 0)
                            raw_name
                        else if (sys_name.len > 0)
                            sys_name
                        else
                            std.fmt.bufPrint(&addr_buf, "0x{x}", .{loc.address}) catch "unknown";
                    } else std.fmt.bufPrint(&addr_buf, "0x{x}", .{loc.address}) catch "unknown";
                    const fname: []const u8 = if (profile.findFunction(ln.function_id)) |f|
                        profile.string(f.filename)
                    else
                        "";

                    if (ignore_pat) |pat| {
                        if (mem.indexOf(u8, disp, pat) != null or
                            (fname.len > 0 and mem.indexOf(u8, fname, pat) != null))
                        {
                            return false;
                        }
                    }
                    if (!focus_ok) {
                        const pat = focus_pat.?;
                        if (mem.indexOf(u8, disp, pat) != null or
                            (fname.len > 0 and mem.indexOf(u8, fname, pat) != null))
                        {
                            focus_ok = true;
                        }
                    }
                }
            } else {
                const disp = std.fmt.bufPrint(&addr_buf, "0x{x}", .{loc.address}) catch "unknown";
                const mfile = if (profile.findMapping(loc.mapping_id)) |m| profile.string(m.filename) else "";
                if (ignore_pat) |pat| {
                    if (mem.indexOf(u8, disp, pat) != null or
                        (mfile.len > 0 and mem.indexOf(u8, mfile, pat) != null))
                    {
                        return false;
                    }
                }
                if (!focus_ok) {
                    const pat = focus_pat.?;
                    if (mem.indexOf(u8, disp, pat) != null or
                        (mfile.len > 0 and mem.indexOf(u8, mfile, pat) != null))
                    {
                        focus_ok = true;
                    }
                }
            }
        } else {
            const disp = std.fmt.bufPrint(&addr_buf, "loc#{d}", .{loc_id}) catch "unknown";
            if (ignore_pat) |pat| {
                if (mem.indexOf(u8, disp, pat) != null) return false;
            }
            if (!focus_ok) {
                if (mem.indexOf(u8, disp, focus_pat.?) != null) focus_ok = true;
            }
        }
    }

    return focus_ok;
}

/// Aggregated per-function statistics (flat/cum and optional diff-base values).
pub const FunctionStat = struct {
    name: []const u8,
    filename: []const u8,
    start_line: i64,
    flat: i64 = 0,
    cum: i64 = 0,
    base_flat: i64 = 0,
    base_cum: i64 = 0,
};

/// Aggregated directed call edge `caller -> callee` for `-tree`, `-peek`, and web UI.
pub const CallEdge = struct {
    caller: u32,
    callee: u32,
    value: i64 = 0,
    base_value: i64 = 0,
};

/// Flat-array folded stack trie node for O(N) SVG flamegraph & JSON generation.
pub const TrieNode = struct {
    fn_idx: u32,
    parent: u32,
    first_child: u32 = no_node,
    next_sibling: u32 = no_node,
    depth: u32 = 0,
    self_val: i64 = 0,
    total_val: i64 = 0,
    base_total_val: i64 = 0,
};

/// Self-contained, data-oriented aggregation of a profile (or `target - base` diff).
///
/// Owns its interned string arena (`string_bytes`), function stats, caller/callee
/// edges, and folded stack trie so all views (`-top`, `-tree`, `-peek`, `-flamegraph`,
/// `/api/profile`) operate over cache-friendly contiguous arrays.
pub const AggregatedProfile = struct {
    gpa: Allocator,

    sample_type_index: usize = 0,
    sample_type_name: []const u8 = "",
    sample_unit: []const u8 = "",
    total: i64 = 0,
    filtered_total: i64 = 0,
    base_total: i64 = 0,
    target_total: i64 = 0,
    duration_nanos: i64 = 0,
    time_nanos: i64 = 0,
    is_diff: bool = false,

    string_bytes: []u8 = &.{},
    functions: []FunctionStat = &.{},
    edges: []CallEdge = &.{},
    trie: []TrieNode = &.{},

    /// Releases all owned flat buffers.
    pub fn deinit(self: *AggregatedProfile) void {
        self.gpa.free(self.string_bytes);
        self.gpa.free(self.functions);
        self.gpa.free(self.edges);
        self.gpa.free(self.trie);
        self.* = undefined;
    }

    const RawFnStat = struct {
        name_span: Span,
        file_span: Span,
        start_line: i64,
        flat: i64 = 0,
        cum: i64 = 0,
        base_flat: i64 = 0,
        base_cum: i64 = 0,
    };

    const StringSpanCtx = struct {
        bytes: *const std.ArrayList(u8),
        spans: *const std.ArrayList(Span),

        pub fn hash(ctx: @This(), idx: u32) u64 {
            const sp = ctx.spans.items[idx];
            return std.hash.Wyhash.hash(0, ctx.bytes.items[sp.start..][0..sp.len]);
        }

        pub fn eql(ctx: @This(), a: u32, b: u32) bool {
            const sa = ctx.spans.items[a];
            const sb = ctx.spans.items[b];
            return mem.eql(
                u8,
                ctx.bytes.items[sa.start..][0..sa.len],
                ctx.bytes.items[sb.start..][0..sb.len],
            );
        }
    };

    const StringSliceAdapter = struct {
        bytes: *const std.ArrayList(u8),
        spans: *const std.ArrayList(Span),

        pub fn hash(_: @This(), s: []const u8) u64 {
            return std.hash.Wyhash.hash(0, s);
        }

        pub fn eql(ctx: @This(), s: []const u8, idx: u32) bool {
            const sp = ctx.spans.items[idx];
            return mem.eql(u8, s, ctx.bytes.items[sp.start..][0..sp.len]);
        }
    };

    const EdgeKey = struct {
        caller: u32,
        callee: u32,
    };

    const Builder = struct {
        gpa: Allocator,
        string_bytes: std.ArrayList(u8) = .empty,
        fn_name_spans: std.ArrayList(Span) = .empty,
        fn_map: std.HashMapUnmanaged(u32, u32, StringSpanCtx, std.hash_map.default_max_load_percentage) = .empty,
        raw_fns: std.ArrayList(RawFnStat) = .empty,
        edges: std.ArrayList(CallEdge) = .empty,
        edge_map: std.AutoHashMapUnmanaged(EdgeKey, u32) = .empty,
        trie: std.ArrayList(TrieNode) = .empty,
        seen_fn: std.ArrayList(u32) = .empty,
        seen_edge: std.ArrayList(u32) = .empty,
        frame_scratch: std.ArrayList(u32) = .empty,
        stamp: u32 = 0,

        fn deinit(self: *Builder) void {
            self.string_bytes.deinit(self.gpa);
            self.fn_name_spans.deinit(self.gpa);
            self.fn_map.deinit(self.gpa);
            self.raw_fns.deinit(self.gpa);
            self.edges.deinit(self.gpa);
            self.edge_map.deinit(self.gpa);
            self.trie.deinit(self.gpa);
            self.seen_fn.deinit(self.gpa);
            self.seen_edge.deinit(self.gpa);
            self.frame_scratch.deinit(self.gpa);
        }

        fn appendString(self: *Builder, s: []const u8) Allocator.Error!Span {
            const start: u32 = @intCast(self.string_bytes.items.len);
            try self.string_bytes.appendSlice(self.gpa, s);
            return .{ .start = start, .len = @intCast(s.len) };
        }

        fn internFunction(self: *Builder, name: []const u8, filename: []const u8, start_line: i64) Allocator.Error!u32 {
            const adapter: StringSliceAdapter = .{
                .bytes = &self.string_bytes,
                .spans = &self.fn_name_spans,
            };
            if (self.fn_map.getAdapted(name, adapter)) |existing_idx| {
                // Backfill filename/line if previously created without source info.
                var rf = &self.raw_fns.items[existing_idx];
                if (rf.file_span.len == 0 and filename.len > 0) {
                    rf.file_span = try self.appendString(filename);
                }
                if (rf.start_line == 0 and start_line != 0) {
                    rf.start_line = start_line;
                }
                return existing_idx;
            }

            const name_span = try self.appendString(name);
            const file_span = try self.appendString(filename);
            const idx: u32 = @intCast(self.raw_fns.items.len);
            try self.fn_name_spans.append(self.gpa, name_span);
            try self.raw_fns.append(self.gpa, .{
                .name_span = name_span,
                .file_span = file_span,
                .start_line = start_line,
            });
            try self.seen_fn.append(self.gpa, 0);

            const ctx: StringSpanCtx = .{
                .bytes = &self.string_bytes,
                .spans = &self.fn_name_spans,
            };
            try self.fn_map.putContext(self.gpa, idx, idx, ctx);
            return idx;
        }

        fn getOrAddEdge(self: *Builder, caller: u32, callee: u32) Allocator.Error!u32 {
            const key: EdgeKey = .{ .caller = caller, .callee = callee };
            const gop = try self.edge_map.getOrPut(self.gpa, key);
            if (!gop.found_existing) {
                const idx: u32 = @intCast(self.edges.items.len);
                try self.edges.append(self.gpa, .{ .caller = caller, .callee = callee });
                try self.seen_edge.append(self.gpa, 0);
                gop.value_ptr.* = idx;
            }
            return gop.value_ptr.*;
        }

        fn getOrAddTrieChild(self: *Builder, parent_idx: u32, fn_idx: u32) Allocator.Error!u32 {
            var cur = self.trie.items[parent_idx].first_child;
            while (cur != no_node) {
                if (self.trie.items[cur].fn_idx == fn_idx) return cur;
                cur = self.trie.items[cur].next_sibling;
            }
            const new_idx: u32 = @intCast(self.trie.items.len);
            const parent_depth = self.trie.items[parent_idx].depth;
            const prev_first = self.trie.items[parent_idx].first_child;
            try self.trie.append(self.gpa, .{
                .fn_idx = fn_idx,
                .parent = parent_idx,
                .first_child = no_node,
                .next_sibling = prev_first,
                .depth = parent_depth + 1,
            });
            self.trie.items[parent_idx].first_child = new_idx;
            return new_idx;
        }

        fn nextStamp(self: *Builder) u32 {
            self.stamp +%= 1;
            if (self.stamp == 0) {
                @memset(self.seen_fn.items, 0);
                @memset(self.seen_edge.items, 0);
                self.stamp = 1;
            }
            return self.stamp;
        }

        fn accumulateProfile(
            self: *Builder,
            profile: *const DecodedProfile,
            sample_idx: usize,
            focus: ?[]const u8,
            ignore: ?[]const u8,
            is_base: bool,
        ) Allocator.Error!struct { total: i64, filtered: i64 } {
            var total: i64 = 0;
            var filtered: i64 = 0;
            var addr_buf: [64]u8 = undefined;

            for (profile.samples) |s| {
                if (sample_idx >= s.val_len) continue;
                const raw_val = profile.sample_values[s.val_start + sample_idx];
                if (raw_val == 0) continue;
                total +|= raw_val;

                const loc_ids = profile.sample_loc_ids[s.loc_start..][0..s.loc_len];
                if (loc_ids.len == 0) continue;

                // Check focus/ignore BEFORE interning functions so filtered-out samples
                // never pollute `agg.functions`, `/api/profile`, or Web UI function counts.
                if (!samplePassesFilter(profile, loc_ids, focus, ignore)) continue;

                self.frame_scratch.clearRetainingCapacity();
                for (loc_ids) |loc_id| {
                    if (profile.findLocation(loc_id)) |loc| {
                        if (loc.line_len > 0) {
                            const loc_lines = profile.lines[loc.line_start..][0..loc.line_len];
                            for (loc_lines) |ln| {
                                if (profile.findFunction(ln.function_id)) |f| {
                                    const raw_name = profile.string(f.name);
                                    const sys_name = profile.string(f.system_name);
                                    const disp = if (raw_name.len > 0)
                                        raw_name
                                    else if (sys_name.len > 0)
                                        sys_name
                                    else
                                        std.fmt.bufPrint(&addr_buf, "0x{x}", .{loc.address}) catch "unknown";
                                    const fname = profile.string(f.filename);
                                    const line_no = if (ln.line != 0) ln.line else f.start_line;
                                    const fn_idx = try self.internFunction(disp, fname, line_no);
                                    try self.frame_scratch.append(self.gpa, fn_idx);
                                } else {
                                    const disp = std.fmt.bufPrint(&addr_buf, "0x{x}", .{loc.address}) catch "unknown";
                                    const fn_idx = try self.internFunction(disp, "", 0);
                                    try self.frame_scratch.append(self.gpa, fn_idx);
                                }
                            }
                        } else {
                            const disp = std.fmt.bufPrint(&addr_buf, "0x{x}", .{loc.address}) catch "unknown";
                            const mfile = if (profile.findMapping(loc.mapping_id)) |m| profile.string(m.filename) else "";
                            const fn_idx = try self.internFunction(disp, mfile, 0);
                            try self.frame_scratch.append(self.gpa, fn_idx);
                        }
                    } else {
                        const disp = std.fmt.bufPrint(&addr_buf, "loc#{d}", .{loc_id}) catch "unknown";
                        const fn_idx = try self.internFunction(disp, "", 0);
                        try self.frame_scratch.append(self.gpa, fn_idx);
                    }
                }

                const frames = self.frame_scratch.items;
                if (frames.len == 0) continue;

                filtered +|= raw_val;
                const delta: i64 = if (is_base) (0 -| raw_val) else raw_val;

                // Leaf flat attribution
                const leaf_fn = frames[0];
                self.raw_fns.items[leaf_fn].flat +|= delta;
                if (is_base) self.raw_fns.items[leaf_fn].base_flat +|= raw_val;

                // Deduplicated cum attribution across recursive frames
                const stamp = self.nextStamp();
                for (frames) |fn_idx| {
                    if (self.seen_fn.items[fn_idx] != stamp) {
                        self.seen_fn.items[fn_idx] = stamp;
                        self.raw_fns.items[fn_idx].cum +|= delta;
                        if (is_base) self.raw_fns.items[fn_idx].base_cum +|= raw_val;
                    }
                }

                // Deduplicated caller -> callee edges (frames are leaf-first: caller = frames[i+1], callee = frames[i])
                if (frames.len >= 2) {
                    var i: usize = 0;
                    while (i + 1 < frames.len) : (i += 1) {
                        const callee = frames[i];
                        const caller = frames[i + 1];
                        const edge_idx = try self.getOrAddEdge(caller, callee);
                        if (self.seen_edge.items[edge_idx] != stamp) {
                            self.seen_edge.items[edge_idx] = stamp;
                            self.edges.items[edge_idx].value +|= delta;
                            if (is_base) self.edges.items[edge_idx].base_value +|= raw_val;
                        }
                    }
                }

                // Folded stack trie insertion (walk root -> leaf)
                self.trie.items[0].total_val +|= delta;
                if (is_base) self.trie.items[0].base_total_val +|= raw_val;

                var node_idx: u32 = 0;
                var rev: usize = frames.len;
                while (rev > 0) {
                    rev -= 1;
                    const fn_idx = frames[rev];
                    node_idx = try self.getOrAddTrieChild(node_idx, fn_idx);
                    self.trie.items[node_idx].total_val +|= delta;
                    if (is_base) self.trie.items[node_idx].base_total_val +|= raw_val;
                }
                self.trie.items[node_idx].self_val +|= delta;
            }

            return .{ .total = total, .filtered = filtered };
        }
    };

    /// Builds an `AggregatedProfile` from `profile` and optional `base_profile` (diff mode).
    pub fn build(
        gpa: Allocator,
        profile: *const DecodedProfile,
        base_profile: ?*const DecodedProfile,
        opts: AggregateOptions,
    ) AggregateError!AggregatedProfile {
        const target_sample_idx = try resolveSampleIndex(profile, opts.sample_index);
        const type_name_src = if (target_sample_idx < profile.sample_types.len)
            profile.string(profile.sample_types[target_sample_idx].type)
        else
            "value";
        const unit_src = if (target_sample_idx < profile.sample_types.len)
            profile.string(profile.sample_types[target_sample_idx].unit)
        else
            "count";

        // Validate and resolve the diff base sample column upfront by target sample
        // type name & unit (even when opts.sample_index was numeric, e.g. `?sample=0`)
        // so incompatible base profiles fail fast with an explicit error.
        const base_sample_idx_opt: ?usize = if (base_profile) |bp| blk: {
            if (profile.sample_types.len == 0) {
                break :blk try resolveSampleIndex(bp, null);
            }
            break :blk try resolveDiffBaseSampleIndex(bp, type_name_src, unit_src);
        } else null;

        var b: Builder = .{ .gpa = gpa };
        defer b.deinit();

        // Reserve root node 0 in flamegraph trie.
        try b.trie.append(gpa, .{
            .fn_idx = root_fn_sentinel,
            .parent = no_node,
            .depth = 0,
        });

        // Intern sample type name & unit into the owned string pool so AggregatedProfile
        // has no dangling references even if callers inspect it standalone.
        const type_span = try b.appendString(type_name_src);
        const unit_span = try b.appendString(unit_src);

        const target_totals = try b.accumulateProfile(
            profile,
            target_sample_idx,
            opts.focus,
            opts.ignore,
            false,
        );

        var base_total: i64 = 0;
        var base_filtered: i64 = 0;
        var is_diff = false;
        if (base_profile) |bp| {
            is_diff = true;
            const bt = try b.accumulateProfile(bp, base_sample_idx_opt.?, opts.focus, opts.ignore, true);
            base_total = bt.total;
            base_filtered = bt.filtered;
        }

        const owned_strings = try b.string_bytes.toOwnedSlice(gpa);
        errdefer gpa.free(owned_strings);
        const owned_edges = try b.edges.toOwnedSlice(gpa);
        errdefer gpa.free(owned_edges);
        const owned_trie = try b.trie.toOwnedSlice(gpa);
        errdefer gpa.free(owned_trie);

        const owned_fns = try gpa.alloc(FunctionStat, b.raw_fns.items.len);
        errdefer gpa.free(owned_fns);
        for (b.raw_fns.items, 0..) |rf, i| {
            owned_fns[i] = .{
                .name = owned_strings[rf.name_span.start..][0..rf.name_span.len],
                .filename = owned_strings[rf.file_span.start..][0..rf.file_span.len],
                .start_line = rf.start_line,
                .flat = rf.flat,
                .cum = rf.cum,
                .base_flat = rf.base_flat,
                .base_cum = rf.base_cum,
            };
        }

        const effective_total = if (is_diff) (target_totals.total -| base_total) else target_totals.total;
        const effective_filtered = if (is_diff) (target_totals.filtered -| base_filtered) else target_totals.filtered;

        return .{
            .gpa = gpa,
            .sample_type_index = target_sample_idx,
            .sample_type_name = owned_strings[type_span.start..][0..type_span.len],
            .sample_unit = owned_strings[unit_span.start..][0..unit_span.len],
            .total = effective_total,
            .filtered_total = effective_filtered,
            .base_total = base_total,
            .target_total = target_totals.total,
            .duration_nanos = profile.duration_nanos,
            .time_nanos = profile.time_nanos,
            .is_diff = is_diff,
            .string_bytes = owned_strings,
            .functions = owned_fns,
            .edges = owned_edges,
            .trie = owned_trie,
        };
    }

    /// Returns a freshly allocated slice of function indices sorted descending by
    /// magnitude of `flat` (or `cum` when `sort_cum == true`).
    fn sortedFunctionIndices(self: *const AggregatedProfile, sort_cum: bool) Allocator.Error![]u32 {
        const indices = try self.gpa.alloc(u32, self.functions.len);
        for (indices, 0..) |*slot, i| slot.* = @intCast(i);

        const Ctx = struct {
            fns: []const FunctionStat,
            sort_cum: bool,
            is_diff: bool,

            fn primary(ctx: @This(), f: FunctionStat) u64 {
                const v = if (ctx.sort_cum) f.cum else f.flat;
                return if (ctx.is_diff) @abs(v) else @intCast(@max(v, 0));
            }

            fn secondary(ctx: @This(), f: FunctionStat) u64 {
                const v = if (ctx.sort_cum) f.flat else f.cum;
                return if (ctx.is_diff) @abs(v) else @intCast(@max(v, 0));
            }

            fn lessThan(ctx: @This(), a_idx: u32, b_idx: u32) bool {
                const a = ctx.fns[a_idx];
                const b = ctx.fns[b_idx];
                const pa = ctx.primary(a);
                const pb = ctx.primary(b);
                if (pa != pb) return pa > pb;
                const sa = ctx.secondary(a);
                const sb = ctx.secondary(b);
                if (sa != sb) return sa > sb;
                return mem.order(u8, a.name, b.name) == .lt;
            }
        };

        std.mem.sort(u32, indices, Ctx{
            .fns = self.functions,
            .sort_cum = sort_cum,
            .is_diff = self.is_diff,
        }, Ctx.lessThan);
        return indices;
    }

    /// Computes the percentage denominator matching Go `pprof`:
    /// `base_total` in diff mode (falling back to `target_total`), or `total` in normal mode.
    fn percentDenom(self: *const AggregatedProfile) f64 {
        const ref_i64 = if (self.is_diff)
            (if (self.base_total != 0) self.base_total else self.target_total)
        else
            self.total;
        const abs_u: u64 = @abs(ref_i64);
        return @floatFromInt(abs_u);
    }

    fn writeHeader(self: *const AggregatedProfile, w: *Io.Writer) Io.Writer.Error!void {
        var b1: [48]u8 = undefined;
        var b2: [48]u8 = undefined;
        var b3: [48]u8 = undefined;
        if (self.is_diff) {
            const base_s = formatUnitValue(&b1, self.base_total, self.sample_unit, false);
            const target_s = formatUnitValue(&b2, self.target_total, self.sample_unit, false);
            const delta_s = formatUnitValue(&b3, self.total, self.sample_unit, true);
            try w.print("Type: {s} ({s}) [DIFF: base={s}, target={s}, delta={s}]\n", .{
                self.sample_type_name,
                self.sample_unit,
                base_s,
                target_s,
                delta_s,
            });
        } else {
            const total_s = formatUnitValue(&b1, self.total, self.sample_unit, false);
            const filt_s = formatUnitValue(&b2, self.filtered_total, self.sample_unit, false);
            try w.print("Type: {s} ({s})\n", .{ self.sample_type_name, self.sample_unit });
            if (self.filtered_total != self.total) {
                var pbuf: [24]u8 = undefined;
                const pct = formatPercent(&pbuf, self.filtered_total, self.percentDenom(), false);
                try w.print("Showing nodes accounting for {s}, {s} of {s} total\n", .{ filt_s, pct, total_s });
            } else {
                try w.print("Total: {s}\n", .{total_s});
            }
        }
    }

    /// Renders a Go-style `pprof -top` table (with `-cum` and `-diff_base` support).
    pub fn renderTop(self: *const AggregatedProfile, w: *Io.Writer, sort_cum: bool, nodecount: usize) !void {
        try self.writeHeader(w);
        try w.print("{s:>12} {s:>8} {s:>8} {s:>12} {s:>8}  {s}\n", .{
            "flat", "flat%", "sum%", "cum", "cum%", "function",
        });

        const indices = try self.sortedFunctionIndices(sort_cum);
        defer self.gpa.free(indices);

        const denom = self.percentDenom();
        const limit = if (nodecount == 0) indices.len else @min(nodecount, indices.len);

        var running_flat: i64 = 0;
        var printed: usize = 0;
        var flat_buf: [48]u8 = undefined;
        var fpct_buf: [24]u8 = undefined;
        var spct_buf: [24]u8 = undefined;
        var cum_buf: [48]u8 = undefined;
        var cpct_buf: [24]u8 = undefined;

        for (indices) |idx| {
            if (printed >= limit) break;
            const f = self.functions[idx];
            if (f.flat == 0 and f.cum == 0) continue;
            running_flat +|= f.flat;

            const flat_s = formatUnitValue(&flat_buf, f.flat, self.sample_unit, self.is_diff);
            const fpct_s = formatPercent(&fpct_buf, f.flat, denom, self.is_diff);
            const spct_s = formatPercent(&spct_buf, running_flat, denom, self.is_diff);
            const cum_s = formatUnitValue(&cum_buf, f.cum, self.sample_unit, self.is_diff);
            const cpct_s = formatPercent(&cpct_buf, f.cum, denom, self.is_diff);

            try w.print("{s:>12} {s:>8} {s:>8} {s:>12} {s:>8}  {s}\n", .{
                flat_s, fpct_s, spct_s, cum_s, cpct_s, f.name,
            });
            printed += 1;
        }
    }

    /// Renders a Go-style `pprof -tree` caller → function → callee breakdown.
    pub fn renderTree(self: *const AggregatedProfile, w: *Io.Writer, sort_cum: bool, nodecount: usize) !void {
        try self.writeHeader(w);
        const indices = try self.sortedFunctionIndices(sort_cum);
        defer self.gpa.free(indices);

        const limit = if (nodecount == 0) indices.len else @min(nodecount, indices.len);
        var printed: usize = 0;
        for (indices) |fn_idx| {
            if (printed >= limit) break;
            const f = self.functions[fn_idx];
            if (f.flat == 0 and f.cum == 0) continue;
            try self.renderFunctionNeighborhood(w, fn_idx);
            printed += 1;
        }
    }

    /// Renders detailed callers and callees for all functions matching `pattern`
    /// (case-sensitive substring match on function name or filename).
    pub fn renderPeek(self: *const AggregatedProfile, w: *Io.Writer, pattern: []const u8) !void {
        try self.writeHeader(w);
        const indices = try self.sortedFunctionIndices(true);
        defer self.gpa.free(indices);

        var matched: usize = 0;
        for (indices) |fn_idx| {
            const f = self.functions[fn_idx];
            if (f.flat == 0 and f.cum == 0) continue;
            if (mem.indexOf(u8, f.name, pattern) == null and
                (f.filename.len == 0 or mem.indexOf(u8, f.filename, pattern) == null))
            {
                continue;
            }
            try self.renderFunctionNeighborhood(w, fn_idx);
            matched += 1;
        }
        if (matched == 0) {
            try w.print("(no functions matched '{s}')\n", .{pattern});
        }
    }

    fn renderFunctionNeighborhood(self: *const AggregatedProfile, w: *Io.Writer, fn_idx: u32) !void {
        const denom = self.percentDenom();
        const f = self.functions[fn_idx];

        // Collect callers (edges where callee == fn_idx) and callees (caller == fn_idx).
        var callers: std.ArrayList(CallEdge) = .empty;
        defer callers.deinit(self.gpa);
        var callees: std.ArrayList(CallEdge) = .empty;
        defer callees.deinit(self.gpa);

        for (self.edges) |e| {
            if (e.value == 0) continue;
            if (e.callee == fn_idx) try callers.append(self.gpa, e);
            if (e.caller == fn_idx) try callees.append(self.gpa, e);
        }

        const EdgeSort = struct {
            fn lessThan(_: void, a: CallEdge, b: CallEdge) bool {
                return @abs(a.value) > @abs(b.value);
            }
        };
        std.mem.sort(CallEdge, callers.items, {}, EdgeSort.lessThan);
        std.mem.sort(CallEdge, callees.items, {}, EdgeSort.lessThan);

        try w.writeAll("----------------------------------------------------------+-------------\n");
        var vbuf: [48]u8 = undefined;
        var pbuf: [24]u8 = undefined;
        var fbuf: [48]u8 = undefined;
        var fpbuf: [24]u8 = undefined;

        for (callers.items) |e| {
            const val_s = formatUnitValue(&vbuf, e.value, self.sample_unit, self.is_diff);
            const pct_s = formatPercent(&pbuf, e.value, denom, self.is_diff);
            try w.print("                              {s:>12} {s:>8} |   {s}\n", .{
                val_s, pct_s, self.functions[e.caller].name,
            });
        }

        const flat_s = formatUnitValue(&fbuf, f.flat, self.sample_unit, self.is_diff);
        const fpct_s = formatPercent(&fpbuf, f.flat, denom, self.is_diff);
        const cum_s = formatUnitValue(&vbuf, f.cum, self.sample_unit, self.is_diff);
        const cpct_s = formatPercent(&pbuf, f.cum, denom, self.is_diff);
        try w.print("{s:>12} {s:>8}  {s:>12} {s:>8} | {s}\n", .{
            flat_s, fpct_s, cum_s, cpct_s, f.name,
        });

        for (callees.items) |e| {
            const val_s = formatUnitValue(&vbuf, e.value, self.sample_unit, self.is_diff);
            const pct_s = formatPercent(&pbuf, e.value, denom, self.is_diff);
            try w.print("                              {s:>12} {s:>8} |   -> {s}\n", .{
                val_s, pct_s, self.functions[e.callee].name,
            });
        }
    }

    /// Renders a self-contained, interactive SVG flamegraph with click-to-zoom JS,
    /// hover tooltips, deterministic flame palette (or green/red diff palette), and
    /// strict XML escaping of all dynamic strings.
    pub fn renderFlamegraphSvg(self: *const AggregatedProfile, w: *Io.Writer) !void {
        // Compute bottom-up layout weights so children never overflow parent width
        // even in diff mode where positive and negative children can cancel out.
        const n_nodes = self.trie.len;
        const weights = try self.gpa.alloc(u64, n_nodes);
        defer self.gpa.free(weights);
        @memset(weights, 0);

        var max_depth: u32 = 0;
        var idx: usize = n_nodes;
        while (idx > 0) {
            idx -= 1;
            const node = self.trie[idx];
            if (node.depth > max_depth) max_depth = node.depth;
            var child_sum: u64 = 0;
            var c = node.first_child;
            while (c != no_node) : (c = self.trie[c].next_sibling) {
                child_sum +|= weights[c];
            }
            const own: u64 = if (self.is_diff)
                @abs(node.total_val)
            else
                @intCast(@max(node.total_val, 0));
            weights[idx] = @max(own, child_sum);
        }

        const svg_width: f64 = 1200.0;
        const margin_x: f64 = 16.0;
        const inner_width: f64 = svg_width - 2.0 * margin_x;
        const frame_h: u32 = 18;
        const header_h: u32 = 54;
        const footer_h: u32 = 30;
        const chart_h: u32 = (max_depth + 1) * frame_h + 12;
        const svg_height: u32 = header_h + chart_h + footer_h;

        try w.print(
            \\<?xml version="1.0" standalone="no"?>
            \\<!DOCTYPE svg PUBLIC "-//W3C//DTD SVG 1.1//EN" "http://www.w3.org/Graphics/SVG/1.1/DTD/svg11.dtd">
            \\<svg version="1.1" width="{d:.0}" height="{d}" viewBox="0 0 {d:.0} {d}" xmlns="http://www.w3.org/2000/svg">
            \\<style type="text/css">
            \\  text {{ font-family: Iosevka, 'JetBrains Mono', ui-monospace, monospace; font-size: 11px; }}
            \\  .title {{ font-size: 15px; font-weight: bold; fill: #e6edf3; }}
            \\  .sub {{ font-size: 11px; fill: #8b949e; }}
            \\  .fg-g {{ cursor: pointer; }}
            \\  .fg-g:hover rect {{ stroke: #ffffff; stroke-width: 1; }}
            \\  .btn {{ cursor: pointer; fill: #58a6ff; font-size: 12px; }}
            \\</style>
            \\<rect x="0" y="0" width="{d:.0}" height="{d}" fill="#0d1117"/>
            \\
        , .{ svg_width, svg_height, svg_width, svg_height, svg_width, svg_height });

        var total_buf: [48]u8 = undefined;
        const total_s = formatUnitValue(&total_buf, self.filtered_total, self.sample_unit, self.is_diff);
        try w.writeAll("<text class=\"title\" x=\"16\" y=\"24\">Zest pprof Flame Graph — ");
        try writeXmlEscaped(w, self.sample_type_name);
        try w.writeAll(" (");
        try writeXmlEscaped(w, total_s);
        if (self.is_diff) try w.writeAll(", DIFF");
        try w.writeAll(")</text>\n");
        try w.print(
            \\<text class="btn" id="reset-btn" x="{d:.0}" y="24" text-anchor="end" onclick="resetZoom()">Reset Zoom</text>
            \\<text class="sub" id="details" x="16" y="{d}">Hover a frame for details; click any frame to zoom.</text>
            \\<g id="frames">
            \\
        , .{ svg_width - 16.0, svg_height - 10 });

        const root_weight = if (n_nodes > 0) weights[0] else 0;
        if (root_weight > 0) {
            // Iterative DFS stack for deterministic emission without recursion risk.
            const LayoutItem = struct {
                node_idx: u32,
                x: f64,
                w: f64,
            };
            var stack: std.ArrayList(LayoutItem) = .empty;
            defer stack.deinit(self.gpa);
            var child_list: std.ArrayList(u32) = .empty;
            defer child_list.deinit(self.gpa);

            try stack.append(self.gpa, .{ .node_idx = 0, .x = margin_x, .w = inner_width });
            const denom = self.percentDenom();

            while (stack.pop()) |item| {
                const node = self.trie[item.node_idx];
                const node_w = weights[item.node_idx];
                if (node_w == 0 or item.w < 0.25) continue;

                const y: u32 = header_h + chart_h - (node.depth + 1) * frame_h;
                const name = if (node.fn_idx == root_fn_sentinel)
                    "all"
                else
                    self.functions[node.fn_idx].name;
                const fname = if (node.fn_idx == root_fn_sentinel)
                    ""
                else
                    self.functions[node.fn_idx].filename;

                var color_buf: [24]u8 = undefined;
                const fill = flameColor(&color_buf, name, node.total_val, self.is_diff, node.fn_idx == root_fn_sentinel);

                var val_buf: [48]u8 = undefined;
                var self_buf: [48]u8 = undefined;
                var pct_buf: [24]u8 = undefined;
                const val_s = formatUnitValue(&val_buf, node.total_val, self.sample_unit, self.is_diff);
                const self_s = formatUnitValue(&self_buf, node.self_val, self.sample_unit, self.is_diff);
                const pct_s = formatPercent(&pct_buf, node.total_val, denom, self.is_diff);

                try w.print(
                    "<g class=\"fg-g\" data-x=\"{d:.2}\" data-w=\"{d:.2}\" data-name=\"",
                    .{ item.x, item.w },
                );
                try writeXmlEscaped(w, name);
                try w.writeAll("\" data-info=\"");
                try writeXmlEscaped(w, name);
                if (fname.len > 0) {
                    try w.writeAll(" [");
                    try writeXmlEscaped(w, fname);
                    try w.writeAll("]");
                }
                try w.writeAll(" — total: ");
                try writeXmlEscaped(w, val_s);
                try w.writeAll(" (");
                try writeXmlEscaped(w, pct_s);
                try w.writeAll("), self: ");
                try writeXmlEscaped(w, self_s);
                try w.writeAll("\" onclick=\"zoom(this)\" onmouseover=\"showInfo(this)\">");

                try w.writeAll("<title>");
                try writeXmlEscaped(w, name);
                try w.writeAll(" (");
                try writeXmlEscaped(w, val_s);
                try w.writeAll(", ");
                try writeXmlEscaped(w, pct_s);
                try w.writeAll(")</title>");

                try w.print(
                    "<rect x=\"{d:.2}\" y=\"{d}\" width=\"{d:.2}\" height=\"{d}\" rx=\"2\" fill=\"{s}\"/>",
                    .{ item.x, y, @max(item.w - 0.5, 0.5), frame_h - 1, fill },
                );

                // Emit a <text> element for every emitted frame so zooming into a parent
                // always reveals child labels, even for frames narrower than 4px initially.
                const visible = item.w >= 28.0;
                try w.print(
                    "<text x=\"{d:.2}\" y=\"{d}\" fill=\"#0d1117\"{s}>",
                    .{ item.x + 3.0, y + 13, if (visible) "" else " style=\"display:none\"" },
                );
                if (visible) {
                    const max_bytes: usize = @intFromFloat(@max(1.0, (item.w - 6.0) / 6.8));
                    try writeXmlEscaped(w, truncateUtf8(name, max_bytes));
                }
                try w.writeAll("</text></g>\n");

                // Collect and sort children alphabetically by name for deterministic visual layout.
                child_list.clearRetainingCapacity();
                var c = node.first_child;
                while (c != no_node) : (c = self.trie[c].next_sibling) {
                    if (weights[c] > 0) try child_list.append(self.gpa, c);
                }
                const ChildSort = struct {
                    trie: []const TrieNode,
                    fns: []const FunctionStat,
                    fn lessThan(ctx: @This(), a: u32, b: u32) bool {
                        const na = ctx.fns[ctx.trie[a].fn_idx].name;
                        const nb = ctx.fns[ctx.trie[b].fn_idx].name;
                        return mem.order(u8, na, nb) == .lt;
                    }
                };
                std.mem.sort(u32, child_list.items, ChildSort{ .trie = self.trie, .fns = self.functions }, ChildSort.lessThan);

                // Push children directly onto `stack` (zero per-node heap allocations) and
                // reverse the newly appended slice so the first child is popped first.
                var cx = item.x;
                const parent_wf: f64 = @floatFromInt(node_w);
                const stack_start = stack.items.len;
                for (child_list.items) |c_idx| {
                    const cw = item.w * (@as(f64, @floatFromInt(weights[c_idx])) / parent_wf);
                    try stack.append(self.gpa, .{
                        .node_idx = c_idx,
                        .x = cx,
                        .w = cw,
                    });
                    cx += cw;
                }
                std.mem.reverse(LayoutItem, stack.items[stack_start..]);
            }
        }

        try w.print(
            \\</g>
            \\<script type="text/ecmascript"><![CDATA[
            \\  var MARGIN_X = {d:.2};
            \\  var INNER_W = {d:.2};
            \\  function showInfo(g) {{
            \\    var el = document.getElementById('details');
            \\    if (el) el.textContent = g.getAttribute('data-info') || '';
            \\  }}
            \\  function zoom(target) {{
            \\    var tx = parseFloat(target.getAttribute('data-x'));
            \\    var tw = parseFloat(target.getAttribute('data-w'));
            \\    if (!tw || tw <= 0) return;
            \\    var scale = INNER_W / tw;
            \\    var groups = document.querySelectorAll('#frames g.fg-g');
            \\    for (var i = 0; i < groups.length; i++) {{
            \\      var g = groups[i];
            \\      var ox = parseFloat(g.getAttribute('data-x'));
            \\      var ow = parseFloat(g.getAttribute('data-w'));
            \\      var nx = MARGIN_X + (ox - tx) * scale;
            \\      var nw = ow * scale;
            \\      var rect = g.querySelector('rect');
            \\      var txt = g.querySelector('text');
            \\      if (nx + nw <= MARGIN_X || nx >= MARGIN_X + INNER_W || nw < 0.5) {{
            \\        g.style.display = 'none';
            \\      }} else {{
            \\        g.style.display = '';
            \\        var cx = Math.max(MARGIN_X, nx);
            \\        var cw = Math.min(MARGIN_X + INNER_W, nx + nw) - cx;
            \\        rect.setAttribute('x', cx.toFixed(2));
            \\        rect.setAttribute('width', Math.max(0.5, cw - 0.5).toFixed(2));
            \\        if (txt) {{
            \\          txt.setAttribute('x', (cx + 3).toFixed(2));
            \\          if (cw >= 28) {{
            \\            var full = g.getAttribute('data-name') || '';
            \\            var mc = Math.max(1, Math.floor((cw - 6) / 6.8));
            \\            txt.textContent = full.length <= mc ? full : full.slice(0, mc);
            \\            txt.style.display = '';
            \\          }} else {{
            \\            txt.style.display = 'none';
            \\          }}
            \\        }}
            \\      }}
            \\    }}
            \\  }}
            \\  function resetZoom() {{
            \\    var groups = document.querySelectorAll('#frames g.fg-g');
            \\    for (var i = 0; i < groups.length; i++) {{
            \\      var g = groups[i];
            \\      g.style.display = '';
            \\      var ox = parseFloat(g.getAttribute('data-x'));
            \\      var ow = parseFloat(g.getAttribute('data-w'));
            \\      var rect = g.querySelector('rect');
            \\      var txt = g.querySelector('text');
            \\      rect.setAttribute('x', ox.toFixed(2));
            \\      rect.setAttribute('width', Math.max(0.5, ow - 0.5).toFixed(2));
            \\      if (txt) {{
            \\        txt.setAttribute('x', (ox + 3).toFixed(2));
            \\        if (ow >= 28) {{
            \\          var full = g.getAttribute('data-name') || '';
            \\          var mc = Math.max(1, Math.floor((ow - 6) / 6.8));
            \\          txt.textContent = full.length <= mc ? full : full.slice(0, mc);
            \\          txt.style.display = '';
            \\        }} else {{
            \\          txt.style.display = 'none';
            \\        }}
            \\      }}
            \\    }}
            \\  }}
            \\]]></script>
            \\</svg>
            \\
        , .{ margin_x, inner_width });
    }
};

/// Truncates `s` to at most `max_bytes` bytes on a UTF-8 codepoint boundary so
/// SVG text labels never split multi-byte characters into invalid UTF-8.
fn truncateUtf8(s: []const u8, max_bytes: usize) []const u8 {
    if (s.len <= max_bytes) return s;
    var end = max_bytes;
    while (end > 0 and (s[end] & 0xc0) == 0x80) {
        end -= 1;
    }
    return s[0..end];
}

/// Computes a deterministic RGB hex fill color for a flamegraph frame.
/// Warm red/orange/gold in normal mode; emerald green (improvement) or crimson
/// (regression) in `-diff_base` mode.
fn flameColor(buf: []u8, name: []const u8, val: i64, is_diff: bool, is_root: bool) []const u8 {
    if (is_root) return std.fmt.bufPrint(buf, "#484f58", .{}) catch "#484f58";
    const h = std.hash.Wyhash.hash(0x9e3779b9, name);
    const v1: u8 = @truncate(h);
    const v2: u8 = @truncate(h >> 8);
    if (is_diff) {
        if (val < 0) {
            // Improvement: cool emerald/teal shades
            const r: u8 = 46 + (v1 % 30);
            const g: u8 = 170 + (v2 % 55);
            const b: u8 = 110 + (v1 % 45);
            return std.fmt.bufPrint(buf, "rgb({d},{d},{d})", .{ r, g, b }) catch "#3fb950";
        } else if (val > 0) {
            // Regression: warm crimson/coral shades
            const r: u8 = 215 + (v1 % 35);
            const g: u8 = 75 + (v2 % 55);
            const b: u8 = 65 + (v1 % 35);
            return std.fmt.bufPrint(buf, "rgb({d},{d},{d})", .{ r, g, b }) catch "#f85149";
        }
        return std.fmt.bufPrint(buf, "#6e7681", .{}) catch "#6e7681";
    }
    // Classic warm flame palette (red -> orange -> amber -> yellow)
    const r: u8 = 210 + (v1 % 45);
    const g: u8 = 85 + (v2 % 125);
    const b: u8 = 35 + ((v1 ^ v2) % 45);
    return std.fmt.bufPrint(buf, "rgb({d},{d},{d})", .{ r, g, b }) catch "#f0883e";
}

/// Writes `s` to `w` with strict XML entity escaping (`&`, `<`, `>`, `"`, `'`).
pub fn writeXmlEscaped(w: *Io.Writer, s: []const u8) Io.Writer.Error!void {
    for (s) |c| {
        switch (c) {
            '&' => try w.writeAll("&amp;"),
            '<' => try w.writeAll("&lt;"),
            '>' => try w.writeAll("&gt;"),
            '"' => try w.writeAll("&quot;"),
            '\'' => try w.writeAll("&apos;"),
            else => {
                // Strip illegal XML 1.0 control characters below 0x20 except tab/LF/CR.
                if (c < 0x20 and c != '\t' and c != '\n' and c != '\r') {
                    try w.writeByte(' ');
                } else {
                    try w.writeByte(c);
                }
            },
        }
    }
}

/// Writes `s` as a JSON string literal (including surrounding quotes) with full
/// RFC 8259 control-character escaping.
pub fn writeJsonString(w: *Io.Writer, s: []const u8) Io.Writer.Error!void {
    try w.writeByte('"');
    for (s) |c| {
        switch (c) {
            '"' => try w.writeAll("\\\""),
            '\\' => try w.writeAll("\\\\"),
            '\x08' => try w.writeAll("\\b"),
            '\x0c' => try w.writeAll("\\f"),
            '\n' => try w.writeAll("\\n"),
            '\r' => try w.writeAll("\\r"),
            '\t' => try w.writeAll("\\t"),
            else => {
                if (c < 0x20) {
                    try w.print("\\u{x:0>4}", .{c});
                } else {
                    try w.writeByte(c);
                }
            },
        }
    }
    try w.writeByte('"');
}

// ============================================================================
// Traces View
// ============================================================================

/// Renders sampled call stacks (`-traces`) sorted descending by sample value,
/// respecting `-sample_index`, `-focus`, `-ignore`, and `-nodecount`.
pub fn renderTraces(
    gpa: Allocator,
    profile: *const DecodedProfile,
    opts: AggregateOptions,
    nodecount: usize,
    w: *Io.Writer,
) !void {
    const sample_idx = try resolveSampleIndex(profile, opts.sample_index);
    const type_name = if (sample_idx < profile.sample_types.len)
        profile.string(profile.sample_types[sample_idx].type)
    else
        "value";
    const unit = if (sample_idx < profile.sample_types.len)
        profile.string(profile.sample_types[sample_idx].unit)
    else
        "count";

    const TraceRow = struct {
        sample_i: usize,
        val: i64,
    };

    var rows: std.ArrayList(TraceRow) = .empty;
    defer rows.deinit(gpa);

    for (profile.samples, 0..) |s, si| {
        if (sample_idx >= s.val_len) continue;
        const val = profile.sample_values[s.val_start + sample_idx];
        if (val == 0) continue;

        const loc_ids = profile.sample_loc_ids[s.loc_start..][0..s.loc_len];
        if (!samplePassesFilter(profile, loc_ids, opts.focus, opts.ignore)) continue;
        try rows.append(gpa, .{ .sample_i = si, .val = val });
    }

    std.mem.sort(TraceRow, rows.items, {}, struct {
        fn lessThan(_: void, a: TraceRow, b: TraceRow) bool {
            return @abs(a.val) > @abs(b.val);
        }
    }.lessThan);

    try w.print("Type: {s} ({s}) | Traces: {d}\n", .{ type_name, unit, rows.items.len });
    const limit = if (nodecount == 0) rows.items.len else @min(nodecount, rows.items.len);
    var vbuf: [48]u8 = undefined;
    var abuf: [64]u8 = undefined;

    for (rows.items[0..limit]) |row| {
        const s = profile.samples[row.sample_i];
        try w.print("-----------+-------------------------------------------------------\n", .{});
        const val_s = formatUnitValue(&vbuf, row.val, unit, false);
        const loc_ids = profile.sample_loc_ids[s.loc_start..][0..s.loc_len];
        var first = true;
        for (loc_ids) |loc_id| {
            if (profile.findLocation(loc_id)) |loc| {
                if (loc.line_len > 0) {
                    const loc_lines = profile.lines[loc.line_start..][0..loc.line_len];
                    for (loc_lines) |ln| {
                        const name = if (profile.findFunction(ln.function_id)) |f| blk: {
                            const n = profile.string(f.name);
                            break :blk if (n.len > 0) n else profile.string(f.system_name);
                        } else std.fmt.bufPrint(&abuf, "0x{x}", .{loc.address}) catch "unknown";
                        if (first) {
                            try w.print("{s:>10} | {s}\n", .{ val_s, name });
                            first = false;
                        } else {
                            try w.print("{s:>10} |   {s}\n", .{ "", name });
                        }
                    }
                } else {
                    const name = std.fmt.bufPrint(&abuf, "0x{x}", .{loc.address}) catch "unknown";
                    if (first) {
                        try w.print("{s:>10} | {s}\n", .{ val_s, name });
                        first = false;
                    } else {
                        try w.print("{s:>10} |   {s}\n", .{ "", name });
                    }
                }
            }
        }
    }
}

// ============================================================================
// Embedded Web UI & HTTP Server (-http)
// ============================================================================

/// Shared immutable state held by the `-http` web server.
pub const ServerState = struct {
    profile: *const DecodedProfile,
    base_profile: ?*const DecodedProfile = null,
    default_sample: ?[]const u8 = null,
    default_focus: ?[]const u8 = null,
    default_ignore: ?[]const u8 = null,
    profile_label: []const u8 = "profile",
};

/// Materialized HTTP response returned by `handleHttpRequest` for clean unit testing
/// and zero-copy transmission over `std.http.Server`.
pub const HttpResponse = struct {
    status: http.Status,
    content_type: []const u8,
    body: []u8,

    pub fn deinit(self: *HttpResponse, gpa: Allocator) void {
        gpa.free(self.body);
    }
};

/// URL percent-decodes a query parameter (`%XX` and `+` -> space) into a newly
/// allocated slice owned by `gpa`.
fn decodeUrlComponent(gpa: Allocator, input: []const u8) Allocator.Error![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    try out.ensureTotalCapacity(gpa, input.len);

    var i: usize = 0;
    while (i < input.len) {
        if (input[i] == '+') {
            try out.append(gpa, ' ');
            i += 1;
        } else if (input[i] == '%' and i + 2 < input.len) {
            if (hexVal(input[i + 1])) |hi| {
                if (hexVal(input[i + 2])) |lo| {
                    try out.append(gpa, (hi << 4) | lo);
                    i += 3;
                    continue;
                }
            }
            try out.append(gpa, input[i]);
            i += 1;
        } else {
            try out.append(gpa, input[i]);
            i += 1;
        }
    }
    return try out.toOwnedSlice(gpa);
}

fn hexVal(c: u8) ?u8 {
    return switch (c) {
        '0'...'9' => c - '0',
        'a'...'f' => c - 'a' + 10,
        'A'...'F' => c - 'A' + 10,
        else => null,
    };
}

/// Pure HTTP request router handling `/` (embedded dark-mode SPA), `/api/profile`
/// (JSON profile data with live `sample`, `focus`, `ignore` query params), 404, and 405.
pub fn handleHttpRequest(
    gpa: Allocator,
    state: *const ServerState,
    method: http.Method,
    target: []const u8,
) Allocator.Error!HttpResponse {
    if (method != .GET and method != .HEAD) {
        return .{
            .status = .method_not_allowed,
            .content_type = "text/plain; charset=utf-8",
            .body = try gpa.dupe(u8, "405 Method Not Allowed\n"),
        };
    }

    const q_pos = mem.indexOfScalar(u8, target, '?');
    const path = if (q_pos) |idx| target[0..idx] else target;
    const query = if (q_pos) |idx| target[idx + 1 ..] else "";

    if (mem.eql(u8, path, "/") or mem.eql(u8, path, "/index.html")) {
        return .{
            .status = .ok,
            .content_type = "text/html; charset=utf-8",
            .body = try gpa.dupe(u8, web_ui_html),
        };
    }

    if (mem.eql(u8, path, "/api/profile")) {
        return buildApiProfileJson(gpa, state, query);
    }

    return .{
        .status = .not_found,
        .content_type = "text/plain; charset=utf-8",
        .body = try gpa.dupe(u8, "404 Not Found\n"),
    };
}

fn buildApiProfileJson(gpa: Allocator, state: *const ServerState, query: []const u8) Allocator.Error!HttpResponse {
    var sample_param: ?[]u8 = null;
    defer if (sample_param) |s| gpa.free(s);
    var focus_param: ?[]u8 = null;
    defer if (focus_param) |s| gpa.free(s);
    var ignore_param: ?[]u8 = null;
    defer if (ignore_param) |s| gpa.free(s);
    var has_focus_param = false;
    var has_ignore_param = false;

    if (query.len > 0) {
        var pairs = mem.splitScalar(u8, query, '&');
        while (pairs.next()) |pair| {
            if (pair.len == 0) continue;
            const eq = mem.indexOfScalar(u8, pair, '=');
            const k = if (eq) |idx| pair[0..idx] else pair;
            const v_raw = if (eq) |idx| pair[idx + 1 ..] else "";
            if (mem.eql(u8, k, "sample")) {
                const decoded = try decodeUrlComponent(gpa, v_raw);
                if (sample_param) |old| gpa.free(old);
                sample_param = decoded;
            } else if (mem.eql(u8, k, "focus")) {
                const decoded = try decodeUrlComponent(gpa, v_raw);
                has_focus_param = true;
                if (focus_param) |old| gpa.free(old);
                focus_param = decoded;
            } else if (mem.eql(u8, k, "ignore")) {
                const decoded = try decodeUrlComponent(gpa, v_raw);
                has_ignore_param = true;
                if (ignore_param) |old| gpa.free(old);
                ignore_param = decoded;
            }
        }
    }

    const eff_sample: ?[]const u8 = if (sample_param) |s|
        (if (s.len > 0) s else state.default_sample)
    else
        state.default_sample;
    const eff_focus: ?[]const u8 = if (has_focus_param)
        (if (focus_param) |s| (if (s.len > 0) s else null) else null)
    else
        state.default_focus;
    const eff_ignore: ?[]const u8 = if (has_ignore_param)
        (if (ignore_param) |s| (if (s.len > 0) s else null) else null)
    else
        state.default_ignore;

    var agg = AggregatedProfile.build(gpa, state.profile, state.base_profile, .{
        .sample_index = eff_sample,
        .focus = eff_focus,
        .ignore = eff_ignore,
    }) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.UnknownSampleType, error.SampleIndexOutOfRange => {
            return .{
                .status = .bad_request,
                .content_type = "application/json; charset=utf-8",
                .body = try gpa.dupe(u8, "{\"error\":\"unknown sample type\"}"),
            };
        },
        error.IncompatibleDiffSampleType => {
            return .{
                .status = .bad_request,
                .content_type = "application/json; charset=utf-8",
                .body = try gpa.dupe(u8, "{\"error\":\"incompatible diff_base sample type or unit\"}"),
            };
        },
    };
    defer agg.deinit();

    var aw: Io.Writer.Allocating = .init(gpa);
    errdefer aw.deinit();
    const w = &aw.writer;

    writeApiProfileJsonBody(gpa, w, state, &agg, eff_focus orelse "", eff_ignore orelse "") catch |err| switch (err) {
        error.OutOfMemory, error.WriteFailed => return error.OutOfMemory,
    };

    const body = try aw.toOwnedSlice();
    return .{
        .status = .ok,
        .content_type = "application/json; charset=utf-8",
        .body = body,
    };
}

fn writeApiProfileJsonBody(
    gpa: Allocator,
    w: *Io.Writer,
    state: *const ServerState,
    agg: *const AggregatedProfile,
    focus_str: []const u8,
    ignore_str: []const u8,
) (Allocator.Error || Io.Writer.Error)!void {
    const denom = agg.percentDenom();

    try w.writeAll("{\"label\":");
    try writeJsonString(w, state.profile_label);
    try w.print(",\"is_diff\":{s},\"active_sample\":{d},\"sample_type\":", .{
        if (agg.is_diff) "true" else "false",
        agg.sample_type_index,
    });
    try writeJsonString(w, agg.sample_type_name);
    try w.writeAll(",\"unit\":");
    try writeJsonString(w, agg.sample_unit);
    try w.writeAll(",\"focus\":");
    try writeJsonString(w, focus_str);
    try w.writeAll(",\"ignore\":");
    try writeJsonString(w, ignore_str);
    try w.print(
        ",\"total\":{d},\"filtered_total\":{d},\"base_total\":{d},\"target_total\":{d},\"duration_nanos\":{d},\"time_nanos\":{d}",
        .{ agg.total, agg.filtered_total, agg.base_total, agg.target_total, agg.duration_nanos, agg.time_nanos },
    );

    // Sample types list
    try w.writeAll(",\"sample_types\":[");
    for (state.profile.sample_types, 0..) |st, i| {
        if (i > 0) try w.writeByte(',');
        try w.print("{{\"index\":{d},\"type\":", .{i});
        try writeJsonString(w, state.profile.string(st.type));
        try w.writeAll(",\"unit\":");
        try writeJsonString(w, state.profile.string(st.unit));
        try w.writeByte('}');
    }
    try w.writeAll("]");

    // Functions array
    try w.writeAll(",\"functions\":[");
    for (agg.functions, 0..) |f, i| {
        if (i > 0) try w.writeByte(',');
        const flat_pct = if (denom > 0.0) (@as(f64, @floatFromInt(f.flat)) * 100.0) / denom else 0.0;
        const cum_pct = if (denom > 0.0) (@as(f64, @floatFromInt(f.cum)) * 100.0) / denom else 0.0;
        try w.print("{{\"id\":{d},\"name\":", .{i});
        try writeJsonString(w, f.name);
        try w.writeAll(",\"file\":");
        try writeJsonString(w, f.filename);
        try w.print(
            ",\"line\":{d},\"flat\":{d},\"cum\":{d},\"flat_pct\":{d:.2},\"cum_pct\":{d:.2},\"base_flat\":{d},\"base_cum\":{d}}}",
            .{ f.start_line, f.flat, f.cum, flat_pct, cum_pct, f.base_flat, f.base_cum },
        );
    }
    try w.writeAll("]");

    // Edges array (caller -> callee)
    try w.writeAll(",\"edges\":[");
    var first_edge = true;
    for (agg.edges) |e| {
        if (e.value == 0) continue;
        if (!first_edge) try w.writeByte(',');
        first_edge = false;
        try w.print("{{\"caller\":{d},\"callee\":{d},\"value\":{d},\"base\":{d}}}", .{
            e.caller, e.callee, e.value, e.base_value,
        });
    }
    try w.writeAll("]");

    // Folded stack trie nodes for instant client-side flamegraph rendering
    const weights = try gpa.alloc(u64, agg.trie.len);
    defer gpa.free(weights);
    @memset(weights, 0);
    var idx: usize = agg.trie.len;
    while (idx > 0) {
        idx -= 1;
        const node = agg.trie[idx];
        var csum: u64 = 0;
        var c = node.first_child;
        while (c != no_node) : (c = agg.trie[c].next_sibling) {
            csum +|= weights[c];
        }
        const own: u64 = if (agg.is_diff) @abs(node.total_val) else @intCast(@max(node.total_val, 0));
        weights[idx] = @max(own, csum);
    }

    try w.writeAll(",\"flame\":[");
    for (agg.trie, 0..) |node, ni| {
        if (ni > 0) try w.writeByte(',');
        const parent_i: i64 = if (node.parent == no_node) -1 else @intCast(node.parent);
        const fn_i: i64 = if (node.fn_idx == root_fn_sentinel) -1 else @intCast(node.fn_idx);
        try w.print(
            "{{\"id\":{d},\"parent\":{d},\"fn\":{d},\"depth\":{d},\"self\":{d},\"total\":{d},\"base\":{d},\"weight\":{d}}}",
            .{ ni, parent_i, fn_i, node.depth, node.self_val, node.total_val, node.base_total_val, weights[ni] },
        );
    }
    try w.writeAll("]}");
}

/// Parses an `-http=<addr>` listen address.
/// Supports `:8080` (binds `127.0.0.1:8080`), `localhost:8080`, `127.0.0.1:8080`,
/// `127.0.0.1:0`, `0.0.0.0:8080`, and `[::1]:8080`.
pub fn parseHttpListenAddr(spec: []const u8) error{InvalidListenAddress}!net.IpAddress {
    if (spec.len == 0) return error.InvalidListenAddress;
    if (spec[0] == ':') {
        const port = std.fmt.parseInt(u16, spec[1..], 10) catch return error.InvalidListenAddress;
        return .{ .ip4 = .loopback(port) };
    }
    if (mem.startsWith(u8, spec, "localhost:")) {
        const port = std.fmt.parseInt(u16, spec["localhost:".len..], 10) catch return error.InvalidListenAddress;
        return .{ .ip4 = .loopback(port) };
    }
    return net.IpAddress.parseLiteral(spec) catch error.InvalidListenAddress;
}

/// Accepts and serves a single HTTP/1.1 connection on `server`.
/// Intentionally responds with `keep_alive = false` (`Connection: close`) so a
/// single-threaded accept loop cannot be head-of-line blocked by an idle browser socket.
pub fn serveOneHttpConnection(
    io: Io,
    gpa: Allocator,
    server: *net.Server,
    state: *const ServerState,
) !void {
    var stream = try server.accept(io);
    defer stream.close(io);

    var rbuf: [8192]u8 = undefined;
    var wbuf: [8192]u8 = undefined;
    var sr = stream.reader(io, &rbuf);
    var sw = stream.writer(io, &wbuf);
    var http_server: http.Server = .init(&sr.interface, &sw.interface);

    while (true) {
        var req = http_server.receiveHead() catch |err| switch (err) {
            error.HttpConnectionClosing => break,
            else => break,
        };
        var resp = try handleHttpRequest(gpa, state, req.head.method, req.head.target);
        defer resp.deinit(gpa);

        req.respond(resp.body, .{
            .status = resp.status,
            .keep_alive = false,
            .extra_headers = &.{
                .{ .name = "content-type", .value = resp.content_type },
                .{ .name = "cache-control", .value = "no-store" },
            },
        }) catch break;
        break;
    }
}

/// Runs the blocking HTTP/1.1 web UI server on `listen_addr`.
pub fn serveHttp(
    io: Io,
    gpa: Allocator,
    listen_addr: net.IpAddress,
    state: *const ServerState,
) !void {
    var server = try listen_addr.listen(io, .{ .reuse_address = true });
    defer server.deinit(io);

    var err_buf: [512]u8 = undefined;
    var stderr = Io.File.stderr().writer(io, &err_buf);
    try stderr.interface.print("Serving pprof web UI at http://{f}\nPress Ctrl-C to stop.\n", .{
        server.socket.address,
    });
    try stderr.interface.flush();

    while (true) {
        serveOneHttpConnection(io, gpa, &server, state) catch |err| switch (err) {
            error.Canceled => return,
            else => continue,
        };
    }
}

// ============================================================================
// Interactive TTY REPL
// ============================================================================

/// Runs an interactive `go tool pprof`-style REPL over arbitrary `reader`/`writer`
/// streams (TTY in CLI mode, in-memory buffers in unit tests).
pub fn runRepl(
    gpa: Allocator,
    profile: *const DecodedProfile,
    base_profile: ?*const DecodedProfile,
    initial_opts: AggregateOptions,
    reader: *Io.Reader,
    writer: *Io.Writer,
) !void {
    var sample_owned: ?[]u8 = if (initial_opts.sample_index) |s| try gpa.dupe(u8, s) else null;
    defer if (sample_owned) |s| gpa.free(s);
    var focus_owned: ?[]u8 = if (initial_opts.focus) |s| try gpa.dupe(u8, s) else null;
    defer if (focus_owned) |s| gpa.free(s);
    var ignore_owned: ?[]u8 = if (initial_opts.ignore) |s| try gpa.dupe(u8, s) else null;
    defer if (ignore_owned) |s| gpa.free(s);

    try writer.writeAll("Entering interactive pprof mode (type \"help\" for commands, \"quit\" to exit)\n");
    try writer.flush();

    var line_buf: std.ArrayList(u8) = .empty;
    defer line_buf.deinit(gpa);

    while (true) {
        try writer.writeAll("(pprof) ");
        try writer.flush();

        line_buf.clearRetainingCapacity();
        const got_line = readLineAlloc(gpa, reader, &line_buf) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => break,
        };
        if (!got_line) break;

        const trimmed = mem.trim(u8, line_buf.items, " \t\r\n");
        if (trimmed.len == 0) continue;

        var toks = mem.tokenizeAny(u8, trimmed, " \t");
        const cmd = toks.next() orelse continue;

        const cur_opts: AggregateOptions = .{
            .sample_index = sample_owned,
            .focus = focus_owned,
            .ignore = ignore_owned,
        };

        if (mem.eql(u8, cmd, "quit") or mem.eql(u8, cmd, "exit") or mem.eql(u8, cmd, "q")) {
            break;
        } else if (mem.eql(u8, cmd, "help") or mem.eql(u8, cmd, "?")) {
            try writer.writeAll(
                \\Commands:
                \\  top [-cum] [N]      Show top functions by flat (or cum) value
                \\  tree [-cum] [N]     Show caller -> function -> callee call graph
                \\  peek <substr>       Inspect callers/callees of matching functions
                \\  traces [N]          Show sampled call stacks
                \\  focus [substr]      Filter to stacks matching substr (empty clears)
                \\  ignore [substr]     Exclude stacks matching substr (empty clears)
                \\  sample [name|idx]   Show or switch active sample type
                \\  samples             List available sample types
                \\  help                Show this help
                \\  quit / exit         Exit interactive mode
                \\
            );
        } else if (mem.eql(u8, cmd, "samples")) {
            const active = resolveSampleIndex(profile, cur_opts.sample_index) catch 0;
            for (profile.sample_types, 0..) |st, i| {
                const marker: []const u8 = if (i == active) "*" else " ";
                try writer.print(" {s} [{d}] {s} ({s})\n", .{
                    marker, i, profile.string(st.type), profile.string(st.unit),
                });
            }
        } else if (mem.eql(u8, cmd, "sample")) {
            if (toks.next()) |arg| {
                if (resolveSampleIndex(profile, arg)) |idx| {
                    // Allocate before freeing `sample_owned` so an OOM cannot cause a
                    // double-free in the enclosing `defer`.
                    const dup = try gpa.dupe(u8, arg);
                    if (sample_owned) |old| gpa.free(old);
                    sample_owned = dup;
                    if (idx < profile.sample_types.len) {
                        const st = profile.sample_types[idx];
                        try writer.print("Active sample: [{d}] {s} ({s})\n", .{
                            idx, profile.string(st.type), profile.string(st.unit),
                        });
                    } else {
                        try writer.writeAll("Active sample: (none)\n");
                    }
                } else |err| switch (err) {
                    error.SampleIndexOutOfRange => try writer.print("Sample index out of range: '{s}'\n", .{arg}),
                    error.UnknownSampleType => try writer.print("Unknown sample type: '{s}'\n", .{arg}),
                    else => return err,
                }
            } else {
                const idx = resolveSampleIndex(profile, cur_opts.sample_index) catch 0;
                if (idx < profile.sample_types.len) {
                    const st = profile.sample_types[idx];
                    try writer.print("Active sample: [{d}] {s} ({s})\n", .{
                        idx, profile.string(st.type), profile.string(st.unit),
                    });
                } else {
                    try writer.writeAll("Active sample: (none)\n");
                }
            }
        } else if (mem.eql(u8, cmd, "focus")) {
            const rest = mem.trim(u8, toks.rest(), " \t");
            if (rest.len == 0) {
                if (focus_owned) |old| {
                    gpa.free(old);
                    focus_owned = null;
                }
                try writer.writeAll("Cleared focus filter.\n");
            } else {
                const dup = try gpa.dupe(u8, rest);
                if (focus_owned) |old| gpa.free(old);
                focus_owned = dup;
                try writer.print("Focus set to: {s}\n", .{rest});
            }
        } else if (mem.eql(u8, cmd, "ignore")) {
            const rest = mem.trim(u8, toks.rest(), " \t");
            if (rest.len == 0) {
                if (ignore_owned) |old| {
                    gpa.free(old);
                    ignore_owned = null;
                }
                try writer.writeAll("Cleared ignore filter.\n");
            } else {
                const dup = try gpa.dupe(u8, rest);
                if (ignore_owned) |old| gpa.free(old);
                ignore_owned = dup;
                try writer.print("Ignore set to: {s}\n", .{rest});
            }
        } else if (mem.eql(u8, cmd, "top") or mem.eql(u8, cmd, "tree")) {
            var sort_cum = false;
            var limit: usize = 30;
            while (toks.next()) |arg| {
                if (mem.eql(u8, arg, "-cum") or mem.eql(u8, arg, "--cum")) {
                    sort_cum = true;
                } else if (mem.startsWith(u8, arg, "-nodecount=")) {
                    limit = std.fmt.parseInt(usize, arg["-nodecount=".len..], 10) catch limit;
                } else if (std.fmt.parseInt(usize, arg, 10)) |n| {
                    limit = n;
                } else |_| {}
            }
            var agg = AggregatedProfile.build(gpa, profile, base_profile, cur_opts) catch |err| {
                try writeReplAggregateError(writer, err);
                try writer.flush();
                continue;
            };
            defer agg.deinit();
            if (mem.eql(u8, cmd, "top")) {
                try agg.renderTop(writer, sort_cum, limit);
            } else {
                try agg.renderTree(writer, sort_cum, limit);
            }
        } else if (mem.eql(u8, cmd, "peek")) {
            const pat = mem.trim(u8, toks.rest(), " \t");
            if (pat.len == 0) {
                try writer.writeAll("Usage: peek <substr>\n");
            } else {
                var agg = AggregatedProfile.build(gpa, profile, base_profile, cur_opts) catch |err| {
                    try writeReplAggregateError(writer, err);
                    try writer.flush();
                    continue;
                };
                defer agg.deinit();
                try agg.renderPeek(writer, pat);
            }
        } else if (mem.eql(u8, cmd, "traces")) {
            var limit: usize = 30;
            if (toks.next()) |arg| {
                limit = std.fmt.parseInt(usize, arg, 10) catch limit;
            }
            renderTraces(gpa, profile, cur_opts, limit, writer) catch |err| {
                try writeReplAggregateError(writer, err);
                try writer.flush();
                continue;
            };
        } else {
            try writer.print("Unknown command '{s}'. Type 'help' for available commands.\n", .{cmd});
        }
        try writer.flush();
    }
}

/// Formats recoverable `AggregateError`s as interactive REPL error lines while
/// propagating fatal errors (e.g. `OutOfMemory`, `WriteFailed`).
fn writeReplAggregateError(writer: *Io.Writer, err: anyerror) !void {
    switch (err) {
        error.UnknownSampleType => try writer.writeAll("Error: unknown sample type\n"),
        error.SampleIndexOutOfRange => try writer.writeAll("Error: sample index out of range\n"),
        error.IncompatibleDiffSampleType => try writer.writeAll("Error: diff_base profile has incompatible sample type or unit\n"),
        else => return err,
    }
}

/// Reads a single `\n`-terminated line from `reader` into `out`, returning `false` on
/// clean EOF with zero bytes read.
fn readLineAlloc(gpa: Allocator, reader: *Io.Reader, out: *std.ArrayList(u8)) !bool {
    var byte_buf: [1]u8 = undefined;
    var read_any = false;
    while (true) {
        const n = try reader.readSliceShort(&byte_buf);
        if (n == 0) return read_any;
        read_any = true;
        if (byte_buf[0] == '\n') return true;
        if (out.items.len < 65536) {
            try out.append(gpa, byte_buf[0]);
        }
    }
}

// ============================================================================
// CLI Argument Parsing & Main Entrypoint
// ============================================================================

/// Selected output mode for `zest tool pprof`.
pub const ViewMode = enum {
    auto,
    top,
    tree,
    peek,
    traces,
    flamegraph,
    http_server,
};

/// Parsed CLI options for `zest tool pprof`.
pub const CliOptions = struct {
    help: bool = false,
    view: ViewMode = .auto,
    cum: bool = false,
    nodecount: usize = 30,
    peek_pattern: ?[]const u8 = null,
    sample_index: ?[]const u8 = null,
    focus: ?[]const u8 = null,
    ignore: ?[]const u8 = null,
    diff_base: ?[]const u8 = null,
    output_path: ?[]const u8 = null,
    http_addr: ?[]const u8 = null,
    profile_path: ?[]const u8 = null,
};

/// Errors produced when parsing `zest tool pprof` CLI flags.
pub const ParseCliError = error{
    UnknownFlag,
    MissingFlagValue,
    InvalidNumber,
    InvalidFlagValue,
    MissingProfilePath,
    TooManyProfiles,
};

/// Parses an optional `=true`/`=false`/`=1`/`=0` value on boolean and view flags,
/// rejecting invalid payloads like `-top=bogus` or `-cum=maybe`.
fn parseBoolFlagVal(eq_val: ?[]const u8) ParseCliError!bool {
    const v = eq_val orelse return true;
    if (mem.eql(u8, v, "true") or mem.eql(u8, v, "1")) return true;
    if (mem.eql(u8, v, "false") or mem.eql(u8, v, "0")) return false;
    return error.InvalidFlagValue;
}

/// Splits `-flag=val` or `--flag=val` into `(canonical_name_without_leading_dashes, ?val)`.
fn splitFlag(arg: []const u8) struct { name: []const u8, eq_val: ?[]const u8 } {
    var s = arg;
    if (mem.startsWith(u8, s, "--")) {
        s = s[2..];
    } else if (mem.startsWith(u8, s, "-")) {
        s = s[1..];
    }
    if (mem.indexOfScalar(u8, s, '=')) |idx| {
        return .{ .name = s[0..idx], .eq_val = s[idx + 1 ..] };
    }
    return .{ .name = s, .eq_val = null };
}

/// Parses `zest tool pprof` CLI arguments without side effects.
/// Accepts both Go-style single-dash (`-top`, `-diff_base=a.pb`) and GNU double-dash
/// (`--top`, `--diff_base a.pb`) forms, plus `--` to terminate flag parsing.
pub fn parseCliArgs(args: []const []const u8) ParseCliError!CliOptions {
    var opts: CliOptions = .{};
    var end_of_opts = false;
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        if (!end_of_opts) {
            if (mem.eql(u8, arg, "--")) {
                end_of_opts = true;
                continue;
            }
            if (mem.eql(u8, arg, "-h") or mem.eql(u8, arg, "--help") or
                (opts.profile_path == null and mem.eql(u8, arg, "help")))
            {
                opts.help = true;
                return opts;
            }
        }
        if (!end_of_opts and arg.len > 1 and arg[0] == '-') {
            const f = splitFlag(arg);
            if (mem.eql(u8, f.name, "top")) {
                if (try parseBoolFlagVal(f.eq_val)) {
                    opts.view = .top;
                } else if (opts.view == .top) {
                    opts.view = .auto;
                }
            } else if (mem.eql(u8, f.name, "cum")) {
                opts.cum = try parseBoolFlagVal(f.eq_val);
            } else if (mem.eql(u8, f.name, "tree")) {
                if (try parseBoolFlagVal(f.eq_val)) {
                    opts.view = .tree;
                } else if (opts.view == .tree) {
                    opts.view = .auto;
                }
            } else if (mem.eql(u8, f.name, "traces")) {
                if (try parseBoolFlagVal(f.eq_val)) {
                    opts.view = .traces;
                } else if (opts.view == .traces) {
                    opts.view = .auto;
                }
            } else if (mem.eql(u8, f.name, "flamegraph") or mem.eql(u8, f.name, "svg")) {
                if (try parseBoolFlagVal(f.eq_val)) {
                    opts.view = .flamegraph;
                } else if (opts.view == .flamegraph) {
                    opts.view = .auto;
                }
            } else if (mem.eql(u8, f.name, "nodecount")) {
                const val = try takeFlagVal(args, &i, f.eq_val);
                opts.nodecount = std.fmt.parseInt(usize, val, 10) catch return error.InvalidNumber;
            } else if (mem.eql(u8, f.name, "peek")) {
                opts.view = .peek;
                opts.peek_pattern = try takeFlagVal(args, &i, f.eq_val);
            } else if (mem.eql(u8, f.name, "sample_index")) {
                opts.sample_index = try takeFlagVal(args, &i, f.eq_val);
            } else if (mem.eql(u8, f.name, "focus")) {
                opts.focus = try takeFlagVal(args, &i, f.eq_val);
            } else if (mem.eql(u8, f.name, "ignore")) {
                opts.ignore = try takeFlagVal(args, &i, f.eq_val);
            } else if (mem.eql(u8, f.name, "diff_base")) {
                opts.diff_base = try takeFlagVal(args, &i, f.eq_val);
            } else if (mem.eql(u8, f.name, "output") or mem.eql(u8, f.name, "o")) {
                opts.output_path = try takeFlagVal(args, &i, f.eq_val);
            } else if (mem.eql(u8, f.name, "http")) {
                opts.view = .http_server;
                opts.http_addr = try takeFlagVal(args, &i, f.eq_val);
            } else {
                return error.UnknownFlag;
            }
        } else {
            if (opts.profile_path != null) return error.TooManyProfiles;
            opts.profile_path = arg;
        }
    }

    if (opts.profile_path == null) return error.MissingProfilePath;
    return opts;
}

fn takeFlagVal(args: []const []const u8, i: *usize, eq_val: ?[]const u8) ParseCliError![]const u8 {
    if (eq_val) |v| return v;
    if (i.* + 1 >= args.len) return error.MissingFlagValue;
    i.* += 1;
    return args[i.*];
}

const usage_pprof =
    \\Usage: zest tool pprof [options] <profile.pb[.gz]>
    \\
    \\Views:
    \\  -top                     Show top functions by flat (default when piped)
    \\  -cum                     Sort -top / -tree by cumulative value
    \\  -tree                    Show caller -> function -> callee breakdown
    \\  -peek=<substr>           Show detailed callers/callees matching <substr>
    \\  -traces                  Show sampled call stacks with values
    \\  -flamegraph, -svg        Emit self-contained interactive SVG flamegraph
    \\  -http=<addr>             Start zero-dependency web UI (e.g. :8080, 127.0.0.1:8080)
    \\
    \\Filtering & Diff:
    \\  -sample_index=<name|idx> Select metric column (default: default_sample_type or last)
    \\  -focus=<substr>          Keep only stacks containing a matching frame
    \\  -ignore=<substr>         Drop stacks containing a matching frame
    \\  -diff_base=<base.pb.gz>  Subtract base profile to show +/- deltas
    \\  -nodecount=<N>           Max entries to print (default: 30, 0 = all)
    \\  -output=<file>           Write view output to <file> instead of stdout
    \\  -h, --help               Print this help and exit
    \\
    \\When run on a TTY with no explicit view flag, starts an interactive REPL.
    \\
;

fn readProfileFile(gpa: Allocator, io: Io, path: []const u8) !DecodedProfile {
    const raw = if (std.fs.path.isAbsolute(path)) blk: {
        var file = try Io.Dir.openFileAbsolute(io, path, .{});
        defer file.close(io);
        var rbuf: [8192]u8 = undefined;
        var fr = file.reader(io, &rbuf);
        break :blk try fr.interface.allocRemaining(gpa, .limited(max_decompressed_bytes));
    } else try Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(max_decompressed_bytes));
    defer gpa.free(raw);

    return try DecodedProfile.decode(gpa, raw);
}

fn writeOutputFile(io: Io, path: []const u8, data: []const u8) !void {
    if (std.fs.path.isAbsolute(path)) {
        var file = try Io.Dir.createFileAbsolute(io, path, .{});
        defer file.close(io);
        try file.writeStreamingAll(io, data);
    } else {
        try Io.Dir.cwd().writeFile(io, .{
            .sub_path = path,
            .data = data,
        });
    }
}

/// CLI entrypoint for `zest tool pprof [options] <profile.pb[.gz]>`.
pub fn run(gpa: Allocator, arena: Allocator, io: Io, args: []const []const u8) !void {
    _ = arena;

    const opts = parseCliArgs(args) catch |err| {
        if (args.len == 0) {
            try Io.File.stdout().writeStreamingAll(io, usage_pprof);
            return;
        }
        std.process.fatal("invalid pprof arguments ({t})\n{s}", .{ err, usage_pprof });
    };

    if (opts.help) {
        try Io.File.stdout().writeStreamingAll(io, usage_pprof);
        return;
    }

    const profile_path = opts.profile_path.?;
    var profile = readProfileFile(gpa, io, profile_path) catch |err| {
        std.process.fatal("failed to load profile '{s}': {t}", .{ profile_path, err });
    };
    defer profile.deinit();

    var base_profile: ?DecodedProfile = null;
    defer if (base_profile) |*bp| bp.deinit();
    if (opts.diff_base) |base_path| {
        base_profile = readProfileFile(gpa, io, base_path) catch |err| {
            std.process.fatal("failed to load diff base '{s}': {t}", .{ base_path, err });
        };
    }

    const base_ptr: ?*const DecodedProfile = if (base_profile) |*bp| bp else null;
    const agg_opts: AggregateOptions = .{
        .sample_index = opts.sample_index,
        .focus = opts.focus,
        .ignore = opts.ignore,
    };

    if (opts.view == .http_server) {
        const addr_str = opts.http_addr.?;
        const listen_addr = parseHttpListenAddr(addr_str) catch {
            std.process.fatal("invalid -http address '{s}' (expected e.g. :8080 or 127.0.0.1:8080)", .{addr_str});
        };
        const state: ServerState = .{
            .profile = &profile,
            .base_profile = base_ptr,
            .default_sample = opts.sample_index,
            .default_focus = opts.focus,
            .default_ignore = opts.ignore,
            .profile_label = std.fs.path.basename(profile_path),
        };
        try serveHttp(io, gpa, listen_addr, &state);
        return;
    }

    const effective_view: ViewMode = if (opts.view == .auto) blk: {
        const is_tty = Io.File.stdin().isTty(io) catch false;
        break :blk if (is_tty and opts.output_path == null) .auto else .top;
    } else opts.view;

    if (effective_view == .auto) {
        var in_buf: [4096]u8 = undefined;
        var out_buf: [4096]u8 = undefined;
        var stdin = Io.File.stdin().reader(io, &in_buf);
        var stdout = Io.File.stdout().writer(io, &out_buf);
        try runRepl(gpa, &profile, base_ptr, agg_opts, &stdin.interface, &stdout.interface);
        try stdout.interface.flush();
        return;
    }

    var out_alloc: Io.Writer.Allocating = .init(gpa);
    defer out_alloc.deinit();

    switch (effective_view) {
        .traces => {
            renderTraces(gpa, &profile, agg_opts, opts.nodecount, &out_alloc.writer) catch |err| switch (err) {
                error.UnknownSampleType, error.SampleIndexOutOfRange, error.IncompatibleDiffSampleType => {
                    std.process.fatal("failed to render traces: {t}", .{err});
                },
                else => return err,
            };
        },
        .top, .tree, .peek, .flamegraph => {
            var agg = AggregatedProfile.build(gpa, &profile, base_ptr, agg_opts) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.UnknownSampleType, error.SampleIndexOutOfRange, error.IncompatibleDiffSampleType => {
                    std.process.fatal("failed to aggregate profile: {t}", .{err});
                },
            };
            defer agg.deinit();
            switch (effective_view) {
                .top => try agg.renderTop(&out_alloc.writer, opts.cum, opts.nodecount),
                .tree => try agg.renderTree(&out_alloc.writer, opts.cum, opts.nodecount),
                .peek => try agg.renderPeek(&out_alloc.writer, opts.peek_pattern.?),
                .flamegraph => try agg.renderFlamegraphSvg(&out_alloc.writer),
                else => unreachable,
            }
        },
        else => unreachable,
    }

    if (opts.output_path) |out_path| {
        try writeOutputFile(io, out_path, out_alloc.written());
    } else {
        try Io.File.stdout().writeStreamingAll(io, out_alloc.written());
    }
}

// ============================================================================
// Embedded Zero-Dependency Dark-Mode Web UI (HTML + CSS + JS)
// ============================================================================

const web_ui_html =
    \\<!DOCTYPE html>
    \\<html lang="en">
    \\<head>
    \\<meta charset="utf-8">
    \\<meta name="viewport" content="width=device-width, initial-scale=1">
    \\<title>Zest pprof</title>
    \\<style>
    \\  :root {
    \\    --bg: #0d1117; --panel: #161b22; --border: #30363d; --text: #e6edf3;
    \\    --muted: #8b949e; --accent: #f0883e; --link: #58a6ff;
    \\    --green: #3fb950; --red: #f85149; --row-hover: #1f2630;
    \\  }
    \\  * { box-sizing: border-box; }
    \\  body {
    \\    margin: 0; background: var(--bg); color: var(--text);
    \\    font-family: Iosevka, 'JetBrains Mono', 'Fira Code', ui-monospace, SFMono-Regular, monospace;
    \\    font-size: 13px; line-height: 1.45;
    \\  }
    \\  header {
    \\    display: flex; flex-wrap: wrap; align-items: center; gap: 10px;
    \\    padding: 10px 16px; background: var(--panel); border-bottom: 1px solid var(--border);
    \\  }
    \\  .brand { font-weight: 700; color: var(--accent); letter-spacing: 0.03em; }
    \\  .badge {
    \\    font-size: 11px; padding: 2px 7px; border-radius: 999px;
    \\    background: rgba(248, 81, 73, 0.18); color: var(--red); border: 1px solid rgba(248,81,73,0.45);
    \\    display: none;
    \\  }
    \\  .badge.on { display: inline-block; }
    \\  .controls { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; margin-left: auto; }
    \\  select, input, button {
    \\    background: var(--bg); color: var(--text); border: 1px solid var(--border);
    \\    border-radius: 6px; padding: 5px 8px; font-family: inherit; font-size: 12px;
    \\  }
    \\  button { cursor: pointer; }
    \\  button:hover { border-color: var(--link); color: var(--link); }
    \\  .tabs {
    \\    display: flex; gap: 4px; padding: 8px 16px 0; background: var(--panel);
    \\    border-bottom: 1px solid var(--border);
    \\  }
    \\  .tab {
    \\    padding: 7px 14px; border: 1px solid transparent; border-bottom: none;
    \\    border-radius: 6px 6px 0 0; cursor: pointer; color: var(--muted); background: transparent;
    \\  }
    \\  .tab.active {
    \\    color: var(--text); background: var(--bg); border-color: var(--border);
    \\    position: relative; top: 1px;
    \\  }
    \\  .summary {
    \\    padding: 8px 16px; color: var(--muted); font-size: 12px;
    \\    display: flex; flex-wrap: wrap; gap: 16px; border-bottom: 1px solid var(--border);
    \\  }
    \\  main { padding: 14px 16px; }
    \\  .view { display: none; }
    \\  .view.active { display: block; }
    \\  .flame-bar {
    \\    display: flex; flex-wrap: wrap; align-items: center; gap: 10px; margin-bottom: 10px;
    \\  }
    \\  #flame-canvas {
    \\    width: 100%; display: block; background: var(--panel);
    \\    border: 1px solid var(--border); border-radius: 6px; cursor: pointer;
    \\  }
    \\  #tooltip {
    \\    position: fixed; pointer-events: none; z-index: 50; display: none;
    \\    background: rgba(13,17,23,0.96); border: 1px solid var(--border);
    \\    border-radius: 6px; padding: 8px 10px; max-width: 520px; font-size: 12px;
    \\    box-shadow: 0 8px 24px rgba(0,0,0,0.45);
    \\  }
    \\  table { width: 100%; border-collapse: collapse; background: var(--panel); border: 1px solid var(--border); }
    \\  th, td { padding: 6px 10px; border-bottom: 1px solid var(--border); text-align: right; }
    \\  th:last-child, td:last-child { text-align: left; }
    \\  th { cursor: pointer; color: var(--muted); user-select: none; position: sticky; top: 0; background: var(--panel); }
    \\  th:hover { color: var(--text); }
    \\  tbody tr:hover { background: var(--row-hover); cursor: pointer; }
    \\  .pos { color: var(--red); }
    \\  .neg { color: var(--green); }
    \\  .peek-grid { display: grid; grid-template-columns: 1fr; gap: 12px; }
    \\  .card { background: var(--panel); border: 1px solid var(--border); border-radius: 6px; padding: 12px; }
    \\  .card h3 { margin: 0 0 8px; font-size: 13px; color: var(--muted); }
    \\  .edge-row {
    \\    display: flex; justify-content: space-between; padding: 4px 6px; border-radius: 4px; cursor: pointer;
    \\  }
    \\  .edge-row:hover { background: var(--row-hover); }
    \\</style>
    \\</head>
    \\<body>
    \\<header>
    \\  <span class="brand">ZEST PPROF</span>
    \\  <span id="profile-label" style="color:var(--muted)"></span>
    \\  <span id="diff-badge" class="badge">DIFF MODE</span>
    \\  <div class="controls">
    \\    <label>Sample <select id="sample-select"></select></label>
    \\    <input id="focus-input" placeholder="focus..." size="14">
    \\    <input id="ignore-input" placeholder="ignore..." size="14">
    \\    <button id="apply-filters">Apply</button>
    \\    <button id="clear-filters">Reset</button>
    \\  </div>
    \\</header>
    \\<div class="tabs">
    \\  <button class="tab active" data-tab="flame">Flame Graph</button>
    \\  <button class="tab" data-tab="top">Top Table</button>
    \\  <button class="tab" data-tab="peek">Call Tree / Peek</button>
    \\</div>
    \\<div class="summary" id="summary-bar">Loading profile...</div>
    \\<main>
    \\  <section id="view-flame" class="view active">
    \\    <div class="flame-bar">
    \\      <button id="reset-zoom">Reset Zoom</button>
    \\      <input id="flame-search" placeholder="Highlight regex/substring..." size="26">
    \\      <span id="match-readout" style="color:var(--muted)"></span>
    \\    </div>
    \\    <canvas id="flame-canvas" height="420"></canvas>
    \\  </section>
    \\  <section id="view-top" class="view">
    \\    <div class="flame-bar">
    \\      <input id="top-filter" placeholder="Filter functions..." size="28">
    \\    </div>
    \\    <table>
    \\      <thead>
    \\        <tr>
    \\          <th data-sort="flat">Flat</th>
    \\          <th data-sort="flat_pct">Flat%</th>
    \\          <th data-sort="cum">Cum</th>
    \\          <th data-sort="cum_pct">Cum%</th>
    \\          <th data-sort="name">Function</th>
    \\        </tr>
    \\      </thead>
    \\      <tbody id="top-body"></tbody>
    \\    </table>
    \\  </section>
    \\  <section id="view-peek" class="view">
    \\    <div class="peek-grid" id="peek-content">
    \\      <div class="card">Select a function from the Top Table or Flame Graph to inspect callers and callees.</div>
    \\    </div>
    \\  </section>
    \\</main>
    \\<div id="tooltip"></div>
    \\<script>
    \\let DATA = null;
    \\let sortKey = 'flat';
    \\let sortDir = -1;
    \\let selectedFnName = null;
    \\let zoomNodeId = 0;
    \\let rects = [];
    \\
    \\function fmtVal(v, unit, forceSign) {
    \\  const sign = v < 0 ? '-' : (forceSign && v > 0 ? '+' : '');
    \\  const a = Math.abs(v);
    \\  if (unit === 'nanoseconds' || unit === 'ns') {
    \\    if (a < 1e3) return sign + a + 'ns';
    \\    if (a < 1e6) return sign + (a / 1e3).toFixed(2) + 'us';
    \\    if (a < 1e9) return sign + (a / 1e6).toFixed(2) + 'ms';
    \\    return sign + (a / 1e9).toFixed(2) + 's';
    \\  }
    \\  if (unit === 'bytes' || unit === 'B') {
    \\    if (a < 1024) return sign + a + 'B';
    \\    if (a < 1048576) return sign + (a / 1024).toFixed(2) + 'KiB';
    \\    if (a < 1073741824) return sign + (a / 1048576).toFixed(2) + 'MiB';
    \\    return sign + (a / 1073741824).toFixed(2) + 'GiB';
    \\  }
    \\  return sign + a;
    \\}
    \\function fmtPct(p, isDiff) {
    \\  return (isDiff && p > 0 ? '+' : '') + p.toFixed(2) + '%';
    \\}
    \\function hashStr(s) {
    \\  let h = 2166136261;
    \\  for (let i = 0; i < s.length; i++) { h ^= s.charCodeAt(i); h = Math.imul(h, 16777619); }
    \\  return h >>> 0;
    \\}
    \\function frameColor(name, val, isDiff, isRoot, matched) {
    \\  if (matched) return '#a371f7';
    \\  if (isRoot) return '#484f58';
    \\  const h = hashStr(name);
    \\  if (isDiff) {
    \\    if (val < 0) return `rgb(${46 + (h % 30)},${170 + ((h >> 8) % 55)},${110 + (h % 40)})`;
    \\    if (val > 0) return `rgb(${215 + (h % 35)},${75 + ((h >> 8) % 50)},${65 + (h % 35)})`;
    \\    return '#6e7681';
    \\  }
    \\  return `rgb(${210 + (h % 45)},${85 + ((h >> 8) % 120)},${35 + ((h >> 16) % 45)})`;
    \\}
    \\async function loadProfile(isInitial = false) {
    \\  const qs = new URLSearchParams();
    \\  if (!isInitial) {
    \\    const sample = document.getElementById('sample-select').value;
    \\    const focus = document.getElementById('focus-input').value;
    \\    const ignore = document.getElementById('ignore-input').value;
    \\    if (sample !== '') qs.set('sample', sample);
    \\    qs.set('focus', focus);
    \\    qs.set('ignore', ignore);
    \\  }
    \\  const url = qs.toString() ? ('/api/profile?' + qs.toString()) : '/api/profile';
    \\  const resp = await fetch(url);
    \\  const payload = await resp.json().catch(() => ({ error: `HTTP ${resp.status}` }));
    \\  if (!resp.ok) {
    \\    const msg = (payload && payload.error) ? payload.error : `HTTP ${resp.status}`;
    \\    document.getElementById('summary-bar').innerHTML = `<span class="pos">Error: <b>${escHtml(msg)}</b></span>`;
    \\    return;
    \\  }
    \\  DATA = payload;
    \\  if (isInitial) {
    \\    document.getElementById('focus-input').value = DATA.focus || '';
    \\    document.getElementById('ignore-input').value = DATA.ignore || '';
    \\  }
    \\  zoomNodeId = 0;
    \\  renderAll();
    \\}
    \\function renderAll() {
    \\  document.getElementById('profile-label').textContent = DATA.label || '';
    \\  document.getElementById('diff-badge').classList.toggle('on', !!DATA.is_diff);
    \\  const sel = document.getElementById('sample-select');
    \\  if (sel.options.length !== DATA.sample_types.length) {
    \\    sel.innerHTML = '';
    \\    for (const st of DATA.sample_types) {
    \\      const opt = document.createElement('option');
    \\      opt.value = String(st.index);
    \\      opt.textContent = `${st.type} (${st.unit})`;
    \\      sel.appendChild(opt);
    \\    }
    \\  }
    \\  sel.value = String(DATA.active_sample);
    \\  const u = DATA.unit;
    \\  const sumEl = document.getElementById('summary-bar');
    \\  if (DATA.is_diff) {
    \\    sumEl.innerHTML = `<span>Metric: <b>${escHtml(DATA.sample_type)}</b></span>`
    \\      + `<span>Base: <b>${escHtml(fmtVal(DATA.base_total, u, false))}</b></span>`
    \\      + `<span>Target: <b>${escHtml(fmtVal(DATA.target_total, u, false))}</b></span>`
    \\      + `<span class="${DATA.total > 0 ? 'pos' : 'neg'}">Delta: <b>${escHtml(fmtVal(DATA.total, u, true))}</b></span>`;
    \\  } else {
    \\    sumEl.innerHTML = `<span>Metric: <b>${escHtml(DATA.sample_type)} (${escHtml(u)})</b></span>`
    \\      + `<span>Total: <b>${escHtml(fmtVal(DATA.total, u, false))}</b></span>`
    \\      + `<span>Shown: <b>${escHtml(fmtVal(DATA.filtered_total, u, false))}</b></span>`
    \\      + `<span>Functions: <b>${DATA.functions.length}</b></span>`;
    \\  }
    \\  renderFlame();
    \\  renderTop();
    \\  if (selectedFnName !== null) {
    \\    const match = DATA.functions.find(f => f.name === selectedFnName);
    \\    if (match) {
    \\      renderPeek(match.id);
    \\    } else {
    \\      document.getElementById('peek-content').innerHTML =
    \\        `<div class="card">Function <b>${escHtml(selectedFnName)}</b> is not present in the current filter/sample view.</div>`;
    \\    }
    \\  }
    \\}
    \\function renderFlame() {
    \\  if (!DATA) return;
    \\  const canvas = document.getElementById('flame-canvas');
    \\  const dpr = window.devicePixelRatio || 1;
    \\  const width = canvas.clientWidth || 1000;
    \\  const nodes = DATA.flame || [];
    \\  if (!nodes.length) return;
    \\  const children = Array.from({ length: nodes.length }, () => []);
    \\  let maxDepth = 0;
    \\  for (const n of nodes) {
    \\    if (n.depth > maxDepth) maxDepth = n.depth;
    \\    if (n.parent >= 0) children[n.parent].push(n.id);
    \\  }
    \\  const rowH = 20;
    \\  const height = Math.max(240, (maxDepth + 2) * rowH + 16);
    \\  canvas.width = Math.floor(width * dpr);
    \\  canvas.height = Math.floor(height * dpr);
    \\  canvas.style.height = height + 'px';
    \\  const ctx = canvas.getContext('2d');
    \\  ctx.scale(dpr, dpr);
    \\  ctx.fillStyle = '#161b22';
    \\  ctx.fillRect(0, 0, width, height);
    \\  ctx.font = '11px Iosevka, ui-monospace, monospace';
    \\
    \\  const search = document.getElementById('flame-search').value.trim().toLowerCase();
    \\  const zNode = nodes[zoomNodeId] || nodes[0];
    \\  const ancestors = new Set();
    \\  let p = zNode.parent;
    \\  while (p >= 0) { ancestors.add(p); p = nodes[p].parent; }
    \\  rects = [];
    \\  let matchedWeight = 0;
    \\  const rootWeight = nodes[0].weight || 1;
    \\
    \\  function drawNode(id, x, w, dimmed, ancestorMatched) {
    \\    const n = nodes[id];
    \\    if (!n || w < 0.5) return;
    \\    const fn = n.fn >= 0 ? DATA.functions[n.fn] : null;
    \\    const name = fn ? fn.name : 'all';
    \\    const matched = search.length > 0 && name.toLowerCase().includes(search);
    \\    if (matched && !ancestorMatched) matchedWeight += n.weight;
    \\    const y = height - 8 - (n.depth + 1) * rowH;
    \\    ctx.globalAlpha = dimmed ? 0.45 : 1.0;
    \\    ctx.fillStyle = frameColor(name, n.total, DATA.is_diff, n.fn < 0, matched);
    \\    ctx.fillRect(x, y, Math.max(0.5, w - 1), rowH - 2);
    \\    if (w > 26) {
    \\      ctx.fillStyle = '#0d1117';
    \\      const maxChars = Math.floor((w - 6) / 6.8);
    \\      const label = name.length <= maxChars ? name : name.slice(0, Math.max(1, maxChars - 1)) + '…';
    \\      ctx.fillText(label, x + 3, y + 13);
    \\    }
    \\    ctx.globalAlpha = 1.0;
    \\    rects.push({ id, x, y, w, h: rowH - 2, n, fn, name });
    \\    const kids = children[id].slice().sort((a, b) => {
    \\      const fa = nodes[a].fn >= 0 ? DATA.functions[nodes[a].fn].name : '';
    \\      const fb = nodes[b].fn >= 0 ? DATA.functions[nodes[b].fn].name : '';
    \\      return fa.localeCompare(fb);
    \\    });
    \\    let cx = x;
    \\    const denom = n.weight || 1;
    \\    for (const cid of kids) {
    \\      const cw = w * (nodes[cid].weight / denom);
    \\      drawNode(cid, cx, cw, dimmed, ancestorMatched || matched);
    \\      cx += cw;
    \\    }
    \\  }
    \\  // Draw zoomed ancestors full width below zoomed frame, then zoomed subtree
    \\  const ancList = [];
    \\  let ap = zNode.parent;
    \\  while (ap >= 0) { ancList.push(ap); ap = nodes[ap].parent; }
    \\  for (const aid of ancList) {
    \\    const n = nodes[aid];
    \\    const fn = n.fn >= 0 ? DATA.functions[n.fn] : null;
    \\    const name = fn ? fn.name : 'all';
    \\    const y = height - 8 - (n.depth + 1) * rowH;
    \\    ctx.globalAlpha = 0.45;
    \\    ctx.fillStyle = frameColor(name, n.total, DATA.is_diff, n.fn < 0, false);
    \\    ctx.fillRect(4, y, width - 8, rowH - 2);
    \\    ctx.fillStyle = '#0d1117';
    \\    ctx.fillText(name, 8, y + 13);
    \\    ctx.globalAlpha = 1.0;
    \\    rects.push({ id: aid, x: 4, y, w: width - 8, h: rowH - 2, n, fn, name });
    \\  }
    \\  drawNode(zNode.id, 4, width - 8, false, false);
    \\  const readout = document.getElementById('match-readout');
    \\  readout.textContent = search ? `Matched: ${((matchedWeight * 100) / rootWeight).toFixed(2)}%` : '';
    \\}
    \\function renderTop() {
    \\  if (!DATA) return;
    \\  const q = document.getElementById('top-filter').value.trim().toLowerCase();
    \\  const rows = DATA.functions.filter(f => (f.flat !== 0 || f.cum !== 0) && (!q || f.name.toLowerCase().includes(q) || (f.file || '').toLowerCase().includes(q)));
    \\  rows.sort((a, b) => {
    \\    if (sortKey === 'name') return sortDir * a.name.localeCompare(b.name);
    \\    const va = DATA.is_diff ? Math.abs(a[sortKey]) : a[sortKey];
    \\    const vb = DATA.is_diff ? Math.abs(b[sortKey]) : b[sortKey];
    \\    return sortDir * (va - vb);
    \\  });
    \\  const tb = document.getElementById('top-body');
    \\  tb.innerHTML = '';
    \\  for (const f of rows) {
    \\    const tr = document.createElement('tr');
    \\    const cls = DATA.is_diff ? (f.flat > 0 ? 'pos' : (f.flat < 0 ? 'neg' : '')) : '';
    \\    const ccls = DATA.is_diff ? (f.cum > 0 ? 'pos' : (f.cum < 0 ? 'neg' : '')) : '';
    \\    tr.innerHTML = `<td class="${cls}">${fmtVal(f.flat, DATA.unit, DATA.is_diff)}</td>`
    \\      + `<td class="${cls}">${fmtPct(f.flat_pct, DATA.is_diff)}</td>`
    \\      + `<td class="${ccls}">${fmtVal(f.cum, DATA.unit, DATA.is_diff)}</td>`
    \\      + `<td class="${ccls}">${fmtPct(f.cum_pct, DATA.is_diff)}</td>`
    \\      + `<td><div>${escHtml(f.name)}</div><div style="color:var(--muted);font-size:11px">${escHtml(f.file || '')}${f.line ? ':' + f.line : ''}</div></td>`;
    \\    tr.onclick = () => { selectedFnName = f.name; switchTab('peek'); renderPeek(f.id); };
    \\    tb.appendChild(tr);
    \\  }
    \\}
    \\function renderPeek(fnId) {
    \\  const f = DATA.functions[fnId];
    \\  if (!f) return;
    \\  selectedFnName = f.name;
    \\  const callers = DATA.edges.filter(e => e.callee === fnId).sort((a, b) => Math.abs(b.value) - Math.abs(a.value));
    \\  const callees = DATA.edges.filter(e => e.caller === fnId).sort((a, b) => Math.abs(b.value) - Math.abs(a.value));
    \\  const el = document.getElementById('peek-content');
    \\  const mkRows = (list, key) => list.length ? list.map(e => {
    \\    const other = DATA.functions[e[key]];
    \\    const cls = DATA.is_diff ? (e.value > 0 ? 'pos' : 'neg') : '';
    \\    return `<div class="edge-row" data-fn="${other.id}"><span>${escHtml(other.name)}</span><span class="${cls}">${fmtVal(e.value, DATA.unit, DATA.is_diff)}</span></div>`;
    \\  }).join('') : '<div style="color:var(--muted)">(none)</div>';
    \\  el.innerHTML = `<div class="card"><h3>Callers (${callers.length})</h3>${mkRows(callers, 'caller')}</div>`
    \\    + `<div class="card" style="border-color:var(--accent)"><h3>Selected Function</h3>`
    \\    + `<div><b>${escHtml(f.name)}</b> <span style="color:var(--muted)">${escHtml(f.file || '')}${f.line ? ':' + f.line : ''}</span></div>`
    \\    + `<div style="margin-top:6px">Flat: <b>${fmtVal(f.flat, DATA.unit, DATA.is_diff)}</b> (${fmtPct(f.flat_pct, DATA.is_diff)}) | Cum: <b>${fmtVal(f.cum, DATA.unit, DATA.is_diff)}</b> (${fmtPct(f.cum_pct, DATA.is_diff)})</div></div>`
    \\    + `<div class="card"><h3>Callees (${callees.length})</h3>${mkRows(callees, 'callee')}</div>`;
    \\  el.querySelectorAll('.edge-row').forEach(r => {
    \\    r.onclick = () => {
    \\      const nextId = Number(r.dataset.fn);
    \\      if (DATA.functions[nextId]) {
    \\        selectedFnName = DATA.functions[nextId].name;
    \\        renderPeek(nextId);
    \\      }
    \\    };
    \\  });
    \\}
    \\function escHtml(s) {
    \\  return String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;');
    \\}
    \\function switchTab(name) {
    \\  document.querySelectorAll('.tab').forEach(t => t.classList.toggle('active', t.dataset.tab === name));
    \\  document.querySelectorAll('.view').forEach(v => v.classList.toggle('active', v.id === 'view-' + name));
    \\  if (name === 'flame') renderFlame();
    \\}
    \\document.querySelectorAll('.tab').forEach(t => t.onclick = () => switchTab(t.dataset.tab));
    \\document.querySelectorAll('th[data-sort]').forEach(th => th.onclick = () => {
    \\  const k = th.dataset.sort;
    \\  if (sortKey === k) sortDir *= -1; else { sortKey = k; sortDir = k === 'name' ? 1 : -1; }
    \\  renderTop();
    \\});
    \\document.getElementById('sample-select').onchange = () => loadProfile(false);
    \\document.getElementById('apply-filters').onclick = () => loadProfile(false);
    \\document.getElementById('clear-filters').onclick = () => {
    \\  document.getElementById('focus-input').value = '';
    \\  document.getElementById('ignore-input').value = '';
    \\  loadProfile(false);
    \\};
    \\document.getElementById('reset-zoom').onclick = () => { zoomNodeId = 0; renderFlame(); };
    \\document.getElementById('flame-search').oninput = renderFlame;
    \\document.getElementById('top-filter').oninput = renderTop;
    \\const canvas = document.getElementById('flame-canvas');
    \\const tip = document.getElementById('tooltip');
    \\canvas.onmousemove = (ev) => {
    \\  const br = canvas.getBoundingClientRect();
    \\  const mx = ev.clientX - br.left, my = ev.clientY - br.top;
    \\  const hit = rects.find(r => mx >= r.x && mx <= r.x + r.w && my >= r.y && my <= r.y + r.h);
    \\  if (!hit) { tip.style.display = 'none'; return; }
    \\  const denom = Math.abs(DATA.is_diff ? (DATA.base_total || DATA.target_total) : DATA.total) || 1;
    \\  const pct = (hit.n.total * 100) / denom;
    \\  tip.style.display = 'block';
    \\  tip.style.left = Math.min(window.innerWidth - 360, ev.clientX + 14) + 'px';
    \\  tip.style.top = (ev.clientY + 14) + 'px';
    \\  const loc = hit.fn && hit.fn.file ? `${hit.fn.file}${hit.fn.line ? ':' + hit.fn.line : ''}` : '';
    \\  tip.innerHTML = `<div><b>${escHtml(hit.name)}</b></div>`
    \\    + (loc ? `<div style="color:var(--muted)">${escHtml(loc)}</div>` : '')
    \\    + `<div>Cum: <b>${fmtVal(hit.n.total, DATA.unit, DATA.is_diff)}</b> (${fmtPct(pct, DATA.is_diff)}) | Self: <b>${fmtVal(hit.n.self, DATA.unit, DATA.is_diff)}</b></div>`;
    \\};
    \\canvas.onmouseleave = () => { tip.style.display = 'none'; };
    \\canvas.onclick = (ev) => {
    \\  const br = canvas.getBoundingClientRect();
    \\  const mx = ev.clientX - br.left, my = ev.clientY - br.top;
    \\  const hit = rects.find(r => mx >= r.x && mx <= r.x + r.w && my >= r.y && my <= r.y + r.h);
    \\  if (hit) { zoomNodeId = hit.id; renderFlame(); }
    \\};
    \\window.onresize = () => { if (DATA) renderFlame(); };
    \\loadProfile(true);
    \\</script>
    \\</body>
    \\</html>
;

// ============================================================================
// Unit Tests (TDD)
// ============================================================================

const testing = std.testing;

/// Helper to build a realistic sample profile using `std.zest.pprof.ProfileBuilder`.
fn buildTestProfile(gpa: Allocator) !std.zest.pprof.Profile {
    var b = try std.zest.pprof.ProfileBuilder.init(gpa);
    defer b.deinit();

    try b.addSampleType("samples", "count");
    try b.addSampleType("cpu", "nanoseconds");
    try b.setPeriod("cpu", "nanoseconds", 10_000_000);
    b.setTimeNanos(1_700_000_000_000_000_000);
    b.setDurationNanos(2_500_000_000);

    const map_id = try b.addMapping(0x1000, 0x9000, 0, "/usr/bin/app");

    const fn_main = try b.addFunction("main", "main", "src/main.zest", 10);
    const fn_work = try b.addFunction("worker", "worker", "src/work.zest", 25);
    const fn_hot = try b.addFunction("hotLeaf", "hotLeaf", "src/hot.zest", 42);
    const fn_rec = try b.addFunction("recurse", "recurse", "src/rec.zest", 7);

    const loc_main = try b.addLocation(map_id, 0x1100, fn_main, 12);
    const loc_work = try b.addLocation(map_id, 0x1200, fn_work, 30);
    const loc_hot = try b.addLocation(map_id, 0x1300, fn_hot, 55);
    const loc_rec1 = try b.addLocation(map_id, 0x1400, fn_rec, 11);
    const loc_rec2 = try b.addLocation(map_id, 0x1410, fn_rec, 15);

    // Leaf-first: hotLeaf <- worker <- main (value: 10 samples, 100ms)
    try b.addSample(&.{ loc_hot, loc_work, loc_main }, &.{ 10, 100_000_000 });
    // Leaf-first with recursion: recurse <- recurse <- worker <- main (value: 5 samples, 50ms)
    try b.addSample(&.{ loc_rec2, loc_rec1, loc_work, loc_main }, &.{ 5, 50_000_000 });

    return try b.finish();
}

test "round-trip decode uncompressed .pb and gzipped .pb.gz from std.zest.pprof" {
    const gpa = testing.allocator;
    var prof = try buildTestProfile(gpa);
    defer prof.deinit();

    // 1. Raw uncompressed .pb
    var pb_buf: Io.Writer.Allocating = .init(gpa);
    defer pb_buf.deinit();
    try prof.writePb(&pb_buf.writer);

    var dec_pb = try DecodedProfile.decode(gpa, pb_buf.written());
    defer dec_pb.deinit();

    try testing.expectEqual(@as(usize, 2), dec_pb.sample_types.len);
    try testing.expectEqualStrings("samples", dec_pb.string(dec_pb.sample_types[0].type));
    try testing.expectEqualStrings("cpu", dec_pb.string(dec_pb.sample_types[1].type));
    try testing.expectEqualStrings("nanoseconds", dec_pb.string(dec_pb.sample_types[1].unit));
    try testing.expectEqual(@as(usize, 2), dec_pb.samples.len);
    try testing.expectEqual(@as(usize, 4), dec_pb.functions.len);
    try testing.expectEqual(@as(usize, 5), dec_pb.locations.len);
    try testing.expectEqual(@as(usize, 1), dec_pb.mappings.len);
    try testing.expectEqual(@as(i64, 2_500_000_000), dec_pb.duration_nanos);
    try testing.expectEqual(@as(i64, 10_000_000), dec_pb.period);

    // 2. Gzipped .pb.gz
    var gz_buf: Io.Writer.Allocating = .init(gpa);
    defer gz_buf.deinit();
    try prof.writePbGz(&gz_buf.writer);
    try testing.expect(gz_buf.written().len >= 2);
    try testing.expectEqual(@as(u8, 0x1f), gz_buf.written()[0]);
    try testing.expectEqual(@as(u8, 0x8b), gz_buf.written()[1]);

    var dec_gz = try DecodedProfile.decode(gpa, gz_buf.written());
    defer dec_gz.deinit();

    try testing.expectEqual(@as(usize, 2), dec_gz.samples.len);
    try testing.expectEqualStrings("hotLeaf", dec_gz.string(dec_gz.functions[2].name));
}

test "decode unpacked repeated varints, sparse IDs, comments, default_sample_type, and unknown fields" {
    const gpa = testing.allocator;

    var raw: std.ArrayList(u8) = .empty;
    defer raw.deinit(gpa);

    const strings = [_][]const u8{ "", "alloc_space", "bytes", "foo", "note" };
    for (strings) |s| {
        try raw.append(gpa, (6 << 3) | 2);
        try raw.append(gpa, @intCast(s.len));
        try raw.appendSlice(gpa, s);
    }
    // sample_type { type=1, unit=2 }
    try raw.appendSlice(gpa, &.{ (1 << 3) | 2, 4, (1 << 3) | 0, 1, (2 << 3) | 0, 2 });
    // function { id=99, name=3 }
    try raw.appendSlice(gpa, &.{ (5 << 3) | 2, 4, (1 << 3) | 0, 99, (2 << 3) | 0, 3 });
    // location { id=777 (varint 0x89, 0x06), line { function_id=99, line=42 } }
    try raw.appendSlice(gpa, &.{ (4 << 3) | 2, 9, (1 << 3) | 0, 0x89, 0x06, (4 << 3) | 2, 4, (1 << 3) | 0, 99, (2 << 3) | 0, 42 });
    // sample with unpacked location_id=777, unpacked value=4096 (0x80, 0x20), unknown fixed32 field 30, unknown fixed64 field 31
    const sample_body = [_]u8{
        (1 << 3) | 0, 0x89, 0x06, // unpacked location_id = 777
        (2 << 3) | 0, 0x80, 0x20, // unpacked value = 4096
        0xf5, 0x01, 1, 2, 3, 4, // unknown field 30 (wire 5 = fixed32)
        0xf9, 0x01, 1, 2, 3, 4, 5, 6, 7, 8, // unknown field 31 (wire 1 = fixed64)
    };
    try raw.appendSlice(gpa, &.{ (2 << 3) | 2, sample_body.len });
    try raw.appendSlice(gpa, &sample_body);
    // comment (field 13, unpacked varint = 4)
    try raw.appendSlice(gpa, &.{ (13 << 3) | 0, 4 });
    // default_sample_type (field 14, varint = 1)
    try raw.appendSlice(gpa, &.{ (14 << 3) | 0, 1 });
    // top-level unknown length-delimited field 50
    try raw.appendSlice(gpa, &.{ 0x92, 0x03, 3, 'x', 'y', 'z' });

    var dec = try DecodedProfile.decode(gpa, raw.items);
    defer dec.deinit();

    try testing.expectEqual(@as(usize, 1), dec.samples.len);
    try testing.expectEqual(@as(usize, 1), dec.comments.len);
    try testing.expectEqualStrings("note", dec.string(dec.comments[0]));
    try testing.expectEqual(@as(i64, 1), dec.default_sample_type);

    var agg = try AggregatedProfile.build(gpa, &dec, null, .{});
    defer agg.deinit();
    try testing.expectEqual(@as(i64, 4096), agg.total);
    try testing.expectEqual(@as(usize, 1), agg.functions.len);
    try testing.expectEqualStrings("foo", agg.functions[0].name);
    try testing.expectEqual(@as(i64, 4096), agg.functions[0].flat);
}

test "decoder rejects corrupt gzip, truncated protobuf, invalid wire type, and oversized profiles" {
    const gpa = testing.allocator;

    // Bad gzip header (short and full-length bad CM)
    try testing.expectError(error.InvalidGzip, DecodedProfile.decode(gpa, &.{ 0x1f, 0x8b, 0x09, 0x00, 0x00 }));
    try testing.expectError(error.InvalidGzip, DecodedProfile.decode(gpa, &.{
        0x1f, 0x8b, 0x09, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x03,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    }));
    // Truncated varint on a valid varint field (field 9: time_nanos)
    try testing.expectError(error.TruncatedInput, DecodedProfile.decode(gpa, &.{ (9 << 3) | 0, 0x80 }));
    // Wrong wire type for a known field (field 1: sample_type expects wire 2, got wire 0)
    try testing.expectError(error.InvalidFieldType, DecodedProfile.decode(gpa, &.{ (1 << 3) | 0, 0x01 }));
    // Overlong varint (>10 bytes / 10th byte > 1)
    try testing.expectError(error.InvalidVarint, DecodedProfile.decode(gpa, &.{
        (9 << 3) | 0, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x02,
    }));
    // Truncated length-delimited field
    try testing.expectError(error.TruncatedInput, DecodedProfile.decode(gpa, &.{ (6 << 3) | 2, 10, 'a', 'b' }));
    // Invalid wire type 6
    try testing.expectError(error.InvalidWireType, DecodedProfile.decode(gpa, &.{(1 << 3) | 6}));
    // Oversized raw profile cap
    try testing.expectError(error.ProfileTooLarge, DecodedProfile.decodeWithLimit(gpa, "abcdefghij", 4));

    // Oversized gzip decompression cap (gzip bomb defense)
    var prof = try buildTestProfile(gpa);
    defer prof.deinit();
    var gz_buf: Io.Writer.Allocating = .init(gpa);
    defer gz_buf.deinit();
    try prof.writePbGz(&gz_buf.writer);
    try testing.expectError(error.ProfileTooLarge, DecodedProfile.decodeWithLimit(gpa, gz_buf.written(), 16));
}

test "recursive stack cum deduplication, focus, ignore, and sample_index" {
    const gpa = testing.allocator;
    var prof = try buildTestProfile(gpa);
    defer prof.deinit();

    var pb_buf: Io.Writer.Allocating = .init(gpa);
    defer pb_buf.deinit();
    try prof.writePb(&pb_buf.writer);

    var dec = try DecodedProfile.decode(gpa, pb_buf.written());
    defer dec.deinit();

    // Default sample index should be last sample type ("cpu", nanoseconds): total 150ms
    var agg = try AggregatedProfile.build(gpa, &dec, null, .{});
    defer agg.deinit();

    try testing.expectEqualStrings("cpu", agg.sample_type_name);
    try testing.expectEqual(@as(i64, 150_000_000), agg.total);

    var found_recurse = false;
    var found_worker = false;
    for (agg.functions) |f| {
        if (mem.eql(u8, f.name, "recurse")) {
            found_recurse = true;
            // Recursive frame appeared twice in the same stack (50ms), MUST count cum ONCE!
            try testing.expectEqual(@as(i64, 50_000_000), f.flat);
            try testing.expectEqual(@as(i64, 50_000_000), f.cum);
        } else if (mem.eql(u8, f.name, "worker")) {
            found_worker = true;
            try testing.expectEqual(@as(i64, 0), f.flat);
            try testing.expectEqual(@as(i64, 150_000_000), f.cum);
        }
    }
    try testing.expect(found_recurse);
    try testing.expect(found_worker);

    // Focus on "hotLeaf" keeps only 100ms sample
    var agg_focus = try AggregatedProfile.build(gpa, &dec, null, .{
        .sample_index = "samples",
        .focus = "hotLeaf",
    });
    defer agg_focus.deinit();
    try testing.expectEqualStrings("samples", agg_focus.sample_type_name);
    try testing.expectEqual(@as(i64, 15), agg_focus.total);
    try testing.expectEqual(@as(i64, 10), agg_focus.filtered_total);

    // Ignore "recurse" drops the 50ms recursive sample
    var agg_ignore = try AggregatedProfile.build(gpa, &dec, null, .{
        .ignore = "recurse",
    });
    defer agg_ignore.deinit();
    try testing.expectEqual(@as(i64, 100_000_000), agg_ignore.filtered_total);
}

test "CLI views: top, cum, tree, peek, traces, and diff_base" {
    const gpa = testing.allocator;

    // Base profile: hotLeaf=100ms, recurse=50ms
    var base_prof = try buildTestProfile(gpa);
    defer base_prof.deinit();
    var base_pb: Io.Writer.Allocating = .init(gpa);
    defer base_pb.deinit();
    try base_prof.writePb(&base_pb.writer);
    var dec_base = try DecodedProfile.decode(gpa, base_pb.written());
    defer dec_base.deinit();

    // Target profile: hotLeaf=40ms (-60ms improvement), newFunc=80ms (+80ms regression)
    var b = try std.zest.pprof.ProfileBuilder.init(gpa);
    defer b.deinit();
    try b.addSampleType("samples", "count");
    try b.addSampleType("cpu", "nanoseconds");
    const fn_main = try b.addFunction("main", "main", "src/main.zest", 10);
    const fn_work = try b.addFunction("worker", "worker", "src/work.zest", 25);
    const fn_hot = try b.addFunction("hotLeaf", "hotLeaf", "src/hot.zest", 42);
    const fn_new = try b.addFunction("newFunc", "newFunc", "src/new.zest", 5);
    const loc_main = try b.addLocation(0, 0x100, fn_main, 12);
    const loc_work = try b.addLocation(0, 0x200, fn_work, 30);
    const loc_hot = try b.addLocation(0, 0x300, fn_hot, 55);
    const loc_new = try b.addLocation(0, 0x400, fn_new, 9);
    try b.addSample(&.{ loc_hot, loc_work, loc_main }, &.{ 4, 40_000_000 });
    try b.addSample(&.{ loc_new, loc_main }, &.{ 8, 80_000_000 });
    var target_prof = try b.finish();
    defer target_prof.deinit();

    var target_pb: Io.Writer.Allocating = .init(gpa);
    defer target_pb.deinit();
    try target_prof.writePb(&target_pb.writer);
    var dec_target = try DecodedProfile.decode(gpa, target_pb.written());
    defer dec_target.deinit();

    // Single profile views
    var agg = try AggregatedProfile.build(gpa, &dec_base, null, .{});
    defer agg.deinit();

    var out: Io.Writer.Allocating = .init(gpa);
    defer out.deinit();

    try agg.renderTop(&out.writer, false, 10);
    try testing.expect(mem.indexOf(u8, out.written(), "hotLeaf") != null);
    try testing.expect(mem.indexOf(u8, out.written(), "100.00ms") != null);

    out.clearRetainingCapacity();
    try agg.renderTop(&out.writer, true, 10);
    // In -cum mode, main/worker (150ms) should appear before hotLeaf (100ms)
    const worker_pos = mem.indexOf(u8, out.written(), "worker") orelse return error.TestUnexpectedResult;
    const hot_pos = mem.indexOf(u8, out.written(), "hotLeaf") orelse return error.TestUnexpectedResult;
    try testing.expect(worker_pos < hot_pos);

    out.clearRetainingCapacity();
    try agg.renderTree(&out.writer, false, 10);
    try testing.expect(mem.indexOf(u8, out.written(), "worker") != null);
    try testing.expect(mem.indexOf(u8, out.written(), "hotLeaf") != null);

    out.clearRetainingCapacity();
    try agg.renderPeek(&out.writer, "worker");
    try testing.expect(mem.indexOf(u8, out.written(), "main") != null);
    try testing.expect(mem.indexOf(u8, out.written(), "hotLeaf") != null);

    out.clearRetainingCapacity();
    try renderTraces(gpa, &dec_base, .{}, 10, &out.writer);
    try testing.expect(mem.indexOf(u8, out.written(), "hotLeaf") != null);
    try testing.expect(mem.indexOf(u8, out.written(), "recurse") != null);

    // Diff mode: target - base (works in -top, -tree, -flamegraph, AND -http JSON)
    var diff_agg = try AggregatedProfile.build(gpa, &dec_target, &dec_base, .{});
    defer diff_agg.deinit();
    try testing.expect(diff_agg.is_diff);

    out.clearRetainingCapacity();
    try diff_agg.renderTop(&out.writer, false, 10);
    const diff_text = out.written();
    try testing.expect(mem.indexOf(u8, diff_text, "+80.00ms") != null);
    try testing.expect(mem.indexOf(u8, diff_text, "-60.00ms") != null);
    try testing.expect(mem.indexOf(u8, diff_text, "-50.00ms") != null);

    out.clearRetainingCapacity();
    try diff_agg.renderTree(&out.writer, false, 10);
    try testing.expect(mem.indexOf(u8, out.written(), "DIFF:") != null);

    out.clearRetainingCapacity();
    try diff_agg.renderFlamegraphSvg(&out.writer);
    try testing.expect(mem.indexOf(u8, out.written(), ", DIFF") != null);
}

test "flamegraph SVG generation and strict XML escaping" {
    const gpa = testing.allocator;
    var b = try std.zest.pprof.ProfileBuilder.init(gpa);
    defer b.deinit();
    try b.addSampleType("alloc_space", "bytes");
    const fn_weird = try b.addFunction("Vec<T>&\"'<>", "Vec<T>&\"'<>", "src/a&b<c>.zest", 1);
    const loc = try b.addLocation(0, 0x100, fn_weird, 2);
    try b.addSample(&.{loc}, &.{8192});
    var prof = try b.finish();
    defer prof.deinit();

    var pb_buf: Io.Writer.Allocating = .init(gpa);
    defer pb_buf.deinit();
    try prof.writePb(&pb_buf.writer);

    var dec = try DecodedProfile.decode(gpa, pb_buf.written());
    defer dec.deinit();

    var agg = try AggregatedProfile.build(gpa, &dec, null, .{});
    defer agg.deinit();

    var svg: Io.Writer.Allocating = .init(gpa);
    defer svg.deinit();
    try agg.renderFlamegraphSvg(&svg.writer);

    const text = svg.written();
    try testing.expect(mem.indexOf(u8, text, "<svg") != null);
    try testing.expect(mem.indexOf(u8, text, "</svg>") != null);
    try testing.expect(mem.indexOf(u8, text, "Vec&lt;T&gt;&amp;&quot;&apos;&lt;&gt;") != null);
    try testing.expect(mem.indexOf(u8, text, "Vec<T>") == null);
    try testing.expect(mem.indexOf(u8, text, "8.00KiB") != null);
}

test "HTTP handler routing, query params, JSON escaping, 404, and loopback TCP smoke test" {
    const gpa = testing.allocator;
    var b = try std.zest.pprof.ProfileBuilder.init(gpa);
    defer b.deinit();
    try b.addSampleType("cpu", "nanoseconds");
    const fn_esc = try b.addFunction("fn\"quote\\slash\nline", "fn", "file.zest", 3);
    const loc = try b.addLocation(0, 0x100, fn_esc, 3);
    try b.addSample(&.{loc}, &.{1_500_000});
    var prof = try b.finish();
    defer prof.deinit();

    var pb_buf: Io.Writer.Allocating = .init(gpa);
    defer pb_buf.deinit();
    try prof.writePb(&pb_buf.writer);

    var dec = try DecodedProfile.decode(gpa, pb_buf.written());
    defer dec.deinit();

    const state: ServerState = .{ .profile = &dec, .profile_label = "test.pb" };

    // GET /
    var res_root = try handleHttpRequest(gpa, &state, .GET, "/");
    defer res_root.deinit(gpa);
    try testing.expectEqual(http.Status.ok, res_root.status);
    try testing.expect(mem.indexOf(u8, res_root.content_type, "text/html") != null);
    try testing.expect(mem.indexOf(u8, res_root.body, "<!DOCTYPE html>") != null);

    // GET /api/profile?sample=cpu&focus=quote%5Cslash
    var res_api = try handleHttpRequest(gpa, &state, .GET, "/api/profile?sample=cpu&focus=quote%5Cslash");
    defer res_api.deinit(gpa);
    try testing.expectEqual(http.Status.ok, res_api.status);
    try testing.expect(mem.indexOf(u8, res_api.content_type, "application/json") != null);
    // Verify valid JSON escaping and parseability via std.json!
    var parsed = try std.json.parseFromSlice(std.json.Value, gpa, res_api.body, .{});
    defer parsed.deinit();
    try testing.expect(mem.indexOf(u8, res_api.body, "fn\\\"quote\\\\slash\\nline") != null);

    // GET /missing -> 404
    var res_404 = try handleHttpRequest(gpa, &state, .GET, "/does-not-exist");
    defer res_404.deinit(gpa);
    try testing.expectEqual(http.Status.not_found, res_404.status);

    // POST / -> 405
    var res_405 = try handleHttpRequest(gpa, &state, .POST, "/");
    defer res_405.deinit(gpa);
    try testing.expectEqual(http.Status.method_not_allowed, res_405.status);

    // Real loopback 127.0.0.1:0 TCP smoke test
    const io = testing.io;
    const localhost: net.IpAddress = .{ .ip4 = .loopback(0) };
    var server = localhost.listen(io, .{ .reuse_address = true }) catch |err| switch (err) {
        error.NetworkDown => return error.SkipZigTest,
        else => |e| return e,
    };
    defer server.deinit(io);

    const bound_addr = server.socket.address;
    const ClientCtx = struct {
        fn runClient(client_io: Io, addr: net.IpAddress) !void {
            var stream = try addr.connect(client_io, .{ .mode = .stream });
            defer stream.close(client_io);

            var wbuf: [256]u8 = undefined;
            var sw = stream.writer(client_io, &wbuf);
            try sw.interface.writeAll("GET /api/profile HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n");
            try sw.interface.flush();

            var rbuf: [4096]u8 = undefined;
            var sr = stream.reader(client_io, &rbuf);
            var resp_buf: [4096]u8 = undefined;
            const n = try sr.interface.readSliceShort(&resp_buf);
            const resp = resp_buf[0..n];
            try testing.expect(mem.indexOf(u8, resp, "HTTP/1.1 200 OK") != null);
            try testing.expect(mem.indexOf(u8, resp, "application/json") != null);
        }
    };

    var client_task = io.concurrent(ClientCtx.runClient, .{ io, bound_addr }) catch |err| switch (err) {
        error.ConcurrencyUnavailable => return error.SkipZigTest,
    };
    defer client_task.cancel(io) catch {};

    try serveOneHttpConnection(io, gpa, &server, &state);
    try client_task.await(io);
}

test "interactive REPL command dispatch" {
    const gpa = testing.allocator;
    var prof = try buildTestProfile(gpa);
    defer prof.deinit();

    var pb_buf: Io.Writer.Allocating = .init(gpa);
    defer pb_buf.deinit();
    try prof.writePb(&pb_buf.writer);

    var dec = try DecodedProfile.decode(gpa, pb_buf.written());
    defer dec.deinit();

    const script =
        \\samples
        \\sample samples
        \\top 5
        \\top -cum 5
        \\tree 5
        \\peek worker
        \\traces 5
        \\focus hotLeaf
        \\top 5
        \\focus
        \\ignore recurse
        \\top 5
        \\help
        \\quit
        \\
    ;
    var reader: Io.Reader = .fixed(script);
    var out: Io.Writer.Allocating = .init(gpa);
    defer out.deinit();

    try runRepl(gpa, &dec, null, .{}, &reader, &out.writer);
    const text = out.written();
    try testing.expect(mem.indexOf(u8, text, "samples") != null);
    try testing.expect(mem.indexOf(u8, text, "hotLeaf") != null);
    try testing.expect(mem.indexOf(u8, text, "Commands:") != null);
}

test "CLI flag parsing, unit formatting, and HTTP listen address parsing" {
    const opts = try parseCliArgs(&.{
        "-flamegraph",
        "-sample_index=cpu",
        "-focus=worker",
        "-ignore",
        "runtime",
        "-diff_base=base.pb.gz",
        "-nodecount=15",
        "-output=out.svg",
        "target.pb.gz",
    });
    try testing.expectEqual(ViewMode.flamegraph, opts.view);
    try testing.expectEqualStrings("cpu", opts.sample_index.?);
    try testing.expectEqualStrings("worker", opts.focus.?);
    try testing.expectEqualStrings("runtime", opts.ignore.?);
    try testing.expectEqualStrings("base.pb.gz", opts.diff_base.?);
    try testing.expectEqual(@as(usize, 15), opts.nodecount);
    try testing.expectEqualStrings("out.svg", opts.output_path.?);
    try testing.expectEqualStrings("target.pb.gz", opts.profile_path.?);

    try testing.expectError(error.UnknownFlag, parseCliArgs(&.{ "-bogus", "a.pb" }));
    try testing.expectError(error.MissingProfilePath, parseCliArgs(&.{"-top"}));
    try testing.expectError(error.TooManyProfiles, parseCliArgs(&.{ "a.pb", "b.pb" }));

    var buf: [64]u8 = undefined;
    try testing.expectEqualStrings("500ns", formatUnitValue(&buf, 500, "nanoseconds", false));
    try testing.expectEqualStrings("1.50us", formatUnitValue(&buf, 1500, "nanoseconds", false));
    try testing.expectEqualStrings("+2.50ms", formatUnitValue(&buf, 2_500_000, "nanoseconds", true));
    try testing.expectEqualStrings("-3.00s", formatUnitValue(&buf, -3_000_000_000, "nanoseconds", true));
    try testing.expectEqualStrings("512B", formatUnitValue(&buf, 512, "bytes", false));
    try testing.expectEqualStrings("2.00KiB", formatUnitValue(&buf, 2048, "bytes", false));
    try testing.expectEqualStrings("1.00MiB", formatUnitValue(&buf, 1024 * 1024, "bytes", false));
    try testing.expectEqualStrings("1.00GiB", formatUnitValue(&buf, 1024 * 1024 * 1024, "bytes", false));
    // Verify minInt(i64) does not overflow
    try testing.expect(formatUnitValue(&buf, math.minInt(i64), "count", true).len > 0);

    const a1 = try parseHttpListenAddr(":8080");
    try testing.expectEqual(@as(u16, 8080), a1.getPort());
    const a2 = try parseHttpListenAddr("localhost:9090");
    try testing.expectEqual(@as(u16, 9090), a2.getPort());
    const a3 = try parseHttpListenAddr("127.0.0.1:0");
    try testing.expectEqual(@as(u16, 0), a3.getPort());
    try testing.expectError(error.InvalidListenAddress, parseHttpListenAddr(""));
}

test "empty profile, unsymboled locations, multi-member gzip, and diff JSON API" {
    const gpa = testing.allocator;

    // 1. Empty profile must not panic or produce NaN in any view
    var empty_dec = try DecodedProfile.decode(gpa, &.{});
    defer empty_dec.deinit();

    var empty_agg = try AggregatedProfile.build(gpa, &empty_dec, null, .{});
    defer empty_agg.deinit();

    var out: Io.Writer.Allocating = .init(gpa);
    defer out.deinit();
    try empty_agg.renderTop(&out.writer, false, 10);
    try empty_agg.renderTree(&out.writer, false, 10);
    try empty_agg.renderPeek(&out.writer, "anything");
    try empty_agg.renderFlamegraphSvg(&out.writer);
    try renderTraces(gpa, &empty_dec, .{}, 10, &out.writer);
    try testing.expect(mem.indexOf(u8, out.written(), "nan") == null);
    try testing.expect(mem.indexOf(u8, out.written(), "NaN") == null);

    // 2. Unsymboled location falls back to 0x<hex>
    var ub = try std.zest.pprof.ProfileBuilder.init(gpa);
    defer ub.deinit();
    try ub.addSampleType("samples", "count");
    const loc_raw = try ub.addLocation(0, 0xdeadbeef, 0, 0);
    try ub.addSample(&.{loc_raw}, &.{7});
    var uprof = try ub.finish();
    defer uprof.deinit();

    var upb: Io.Writer.Allocating = .init(gpa);
    defer upb.deinit();
    try uprof.writePb(&upb.writer);

    var udec = try DecodedProfile.decode(gpa, upb.written());
    defer udec.deinit();
    var uagg = try AggregatedProfile.build(gpa, &udec, null, .{ .focus = "deadbeef" });
    defer uagg.deinit();
    try testing.expectEqual(@as(usize, 1), uagg.functions.len);
    try testing.expectEqualStrings("0xdeadbeef", uagg.functions[0].name);
    try testing.expectEqual(@as(i64, 7), uagg.filtered_total);

    out.clearRetainingCapacity();
    try renderTraces(gpa, &udec, .{ .focus = "deadbeef" }, 10, &out.writer);
    try testing.expect(mem.indexOf(u8, out.written(), "0xdeadbeef") != null);

    // 3. Multi-member concatenated gzip stream (two gzipped halves of a valid protobuf)
    var prof = try buildTestProfile(gpa);
    defer prof.deinit();
    var pb_full: Io.Writer.Allocating = .init(gpa);
    defer pb_full.deinit();
    try prof.writePb(&pb_full.writer);
    const full = pb_full.written();
    const mid = full.len / 2;

    var concat_gz: Io.Writer.Allocating = .init(gpa);
    defer concat_gz.deinit();
    const comp = try gpa.create(flate.Compress);
    defer gpa.destroy(comp);
    const win = try gpa.alloc(u8, flate.max_window_len);
    defer gpa.free(win);
    for ([_][]const u8{ full[0..mid], full[mid..] }) |part| {
        var part_gz = try Io.Writer.Allocating.initCapacity(gpa, 512);
        defer part_gz.deinit();
        comp.* = try flate.Compress.init(&part_gz.writer, win, .gzip, .default);
        try comp.writer.writeAll(part);
        try comp.finish();
        try concat_gz.writer.writeAll(part_gz.written());
    }

    var multi_dec = try DecodedProfile.decode(gpa, concat_gz.written());
    defer multi_dec.deinit();
    try testing.expectEqual(@as(usize, 2), multi_dec.samples.len);

    // 4. Diff mode over HTTP /api/profile JSON
    const diff_state: ServerState = .{
        .profile = &multi_dec,
        .base_profile = &multi_dec,
        .profile_label = "diff.pb.gz",
    };
    var diff_resp = try handleHttpRequest(gpa, &diff_state, .GET, "/api/profile?sample=cpu");
    defer diff_resp.deinit(gpa);
    try testing.expectEqual(http.Status.ok, diff_resp.status);
    var parsed = try std.json.parseFromSlice(std.json.Value, gpa, diff_resp.body, .{});
    defer parsed.deinit();
    try testing.expectEqual(true, parsed.value.object.get("is_diff").?.bool);
    try testing.expectEqual(@as(i64, 0), parsed.value.object.get("total").?.integer);
    try testing.expectEqual(@as(i64, 150_000_000), parsed.value.object.get("base_total").?.integer);
}

test "OOM leak safety via checkAllAllocationFailures on decoder, aggregator, views, and HTTP" {
    var prof = try buildTestProfile(testing.allocator);
    defer prof.deinit();

    var gz_buf: Io.Writer.Allocating = .init(testing.allocator);
    defer gz_buf.deinit();
    try prof.writePbGz(&gz_buf.writer);

    const bytes = gz_buf.written();
    try testing.checkAllAllocationFailures(testing.allocator, struct {
        fn check(gpa: Allocator, raw: []const u8) !void {
            var dec = try DecodedProfile.decode(gpa, raw);
            defer dec.deinit();

            var agg = try AggregatedProfile.build(gpa, &dec, null, .{});
            defer agg.deinit();

            var out: Io.Writer.Allocating = .init(gpa);
            defer out.deinit();
            agg.renderTop(&out.writer, false, 10) catch |err| switch (err) {
                error.WriteFailed => return error.OutOfMemory,
                else => |e| return e,
            };

            out.clearRetainingCapacity();
            agg.renderFlamegraphSvg(&out.writer) catch |err| switch (err) {
                error.WriteFailed => return error.OutOfMemory,
                else => |e| return e,
            };

            const state: ServerState = .{ .profile = &dec, .profile_label = "oom.pb.gz" };
            var resp = try handleHttpRequest(gpa, &state, .GET, "/api/profile?sample=samples&sample=cpu&focus=hot&focus=hotLeaf&ignore=x&ignore=y");
            defer resp.deinit(gpa);

            const repl_script =
                \\sample samples
                \\sample cpu
                \\focus hotLeaf
                \\focus worker
                \\focus
                \\ignore recurse
                \\ignore worker
                \\ignore
                \\top 5
                \\quit
                \\
            ;
            var repl_in: Io.Reader = .fixed(repl_script);
            out.clearRetainingCapacity();
            runRepl(gpa, &dec, null, .{}, &repl_in, &out.writer) catch |err| switch (err) {
                error.WriteFailed => return error.OutOfMemory,
                else => |e| return e,
            };
        }
    }.check, .{bytes});
}

test "diff_base matches sample type by name and unit, rejects missing or unit-mismatched base" {
    const gpa = testing.allocator;

    // Target: [0] cpu (nanoseconds) = 100ms, [1] samples (count) = 10
    var tb = try std.zest.pprof.ProfileBuilder.init(gpa);
    defer tb.deinit();
    try tb.addSampleType("cpu", "nanoseconds");
    try tb.addSampleType("samples", "count");
    const t_fn = try tb.addFunction("hotLeaf", "hotLeaf", "src/hot.zest", 10);
    const t_loc = try tb.addLocation(0, 0x100, t_fn, 10);
    try tb.addSample(&.{t_loc}, &.{ 100_000_000, 10 });
    var t_prof = try tb.finish();
    defer t_prof.deinit();
    var t_pb: Io.Writer.Allocating = .init(gpa);
    defer t_pb.deinit();
    try t_prof.writePb(&t_pb.writer);
    var dec_target = try DecodedProfile.decode(gpa, t_pb.written());
    defer dec_target.deinit();

    // (a) Reordered base: [0] samples (count) = 4, [1] cpu (nanoseconds) = 40ms
    var rb = try std.zest.pprof.ProfileBuilder.init(gpa);
    defer rb.deinit();
    try rb.addSampleType("samples", "count");
    try rb.addSampleType("cpu", "nanoseconds");
    const r_fn = try rb.addFunction("hotLeaf", "hotLeaf", "src/hot.zest", 10);
    const r_loc = try rb.addLocation(0, 0x100, r_fn, 10);
    try rb.addSample(&.{r_loc}, &.{ 4, 40_000_000 });
    var r_prof = try rb.finish();
    defer r_prof.deinit();
    var r_pb: Io.Writer.Allocating = .init(gpa);
    defer r_pb.deinit();
    try r_prof.writePb(&r_pb.writer);
    var dec_reordered = try DecodedProfile.decode(gpa, r_pb.written());
    defer dec_reordered.deinit();

    // Numeric sample_index="0" (e.g. Web UI ?sample=0) selects target[0]="cpu" and
    // MUST match base[1]="cpu" (40ms), NOT base[0]="samples" (4)!
    var diff_reordered = try AggregatedProfile.build(gpa, &dec_target, &dec_reordered, .{
        .sample_index = "0",
    });
    defer diff_reordered.deinit();
    try testing.expectEqualStrings("cpu", diff_reordered.sample_type_name);
    try testing.expectEqualStrings("nanoseconds", diff_reordered.sample_unit);
    try testing.expectEqual(@as(i64, 40_000_000), diff_reordered.base_total);
    try testing.expectEqual(@as(i64, 60_000_000), diff_reordered.total);

    // (b) Missing sample_type in base: only has alloc_space (bytes)
    var mb = try std.zest.pprof.ProfileBuilder.init(gpa);
    defer mb.deinit();
    try mb.addSampleType("alloc_space", "bytes");
    const m_fn = try mb.addFunction("hotLeaf", "hotLeaf", "src/hot.zest", 10);
    const m_loc = try mb.addLocation(0, 0x100, m_fn, 10);
    try mb.addSample(&.{m_loc}, &.{4096});
    var m_prof = try mb.finish();
    defer m_prof.deinit();
    var m_pb: Io.Writer.Allocating = .init(gpa);
    defer m_pb.deinit();
    try m_prof.writePb(&m_pb.writer);
    var dec_missing = try DecodedProfile.decode(gpa, m_pb.written());
    defer dec_missing.deinit();

    try testing.expectError(
        error.IncompatibleDiffSampleType,
        AggregatedProfile.build(gpa, &dec_target, &dec_missing, .{ .sample_index = "cpu" }),
    );
    try testing.expectError(
        error.IncompatibleDiffSampleType,
        AggregatedProfile.build(gpa, &dec_target, &dec_missing, .{}),
    );

    // HTTP /api/profile maps IncompatibleDiffSampleType -> 400 JSON error
    const bad_diff_state: ServerState = .{
        .profile = &dec_target,
        .base_profile = &dec_missing,
        .profile_label = "bad-diff.pb",
    };
    var bad_resp = try handleHttpRequest(gpa, &bad_diff_state, .GET, "/api/profile?sample=0");
    defer bad_resp.deinit(gpa);
    try testing.expectEqual(http.Status.bad_request, bad_resp.status);
    try testing.expect(mem.indexOf(u8, bad_resp.body, "\"error\"") != null);

    // REPL prints an error line instead of aborting on IncompatibleDiffSampleType
    var repl_in: Io.Reader = .fixed("top\nquit\n");
    var repl_out: Io.Writer.Allocating = .init(gpa);
    defer repl_out.deinit();
    try runRepl(gpa, &dec_target, &dec_missing, .{ .sample_index = "cpu" }, &repl_in, &repl_out.writer);
    try testing.expect(mem.indexOf(u8, repl_out.written(), "incompatible") != null);

    // (c) Matching sample name ("cpu") with mismatched unit ("microseconds" != "nanoseconds")
    var ub = try std.zest.pprof.ProfileBuilder.init(gpa);
    defer ub.deinit();
    try ub.addSampleType("cpu", "microseconds");
    const u_fn = try ub.addFunction("hotLeaf", "hotLeaf", "src/hot.zest", 10);
    const u_loc = try ub.addLocation(0, 0x100, u_fn, 10);
    try ub.addSample(&.{u_loc}, &.{40_000});
    var u_prof = try ub.finish();
    defer u_prof.deinit();
    var u_pb: Io.Writer.Allocating = .init(gpa);
    defer u_pb.deinit();
    try u_prof.writePb(&u_pb.writer);
    var dec_unit_mismatch = try DecodedProfile.decode(gpa, u_pb.written());
    defer dec_unit_mismatch.deinit();

    try testing.expectError(
        error.IncompatibleDiffSampleType,
        AggregatedProfile.build(gpa, &dec_target, &dec_unit_mismatch, .{ .sample_index = "cpu" }),
    );
}

test "empty sample_types rejects explicit sample_index and REPL sample command does not panic" {
    const gpa = testing.allocator;
    var empty_dec = try DecodedProfile.decode(gpa, &.{});
    defer empty_dec.deinit();

    try testing.expectEqual(@as(usize, 0), try resolveSampleIndex(&empty_dec, null));
    try testing.expectEqual(@as(usize, 0), try resolveSampleIndex(&empty_dec, ""));
    try testing.expectError(error.SampleIndexOutOfRange, resolveSampleIndex(&empty_dec, "0"));
    try testing.expectError(error.UnknownSampleType, resolveSampleIndex(&empty_dec, "cpu"));

    var repl_in: Io.Reader = .fixed("sample cpu\nsample 0\nsample\nquit\n");
    var repl_out: Io.Writer.Allocating = .init(gpa);
    defer repl_out.deinit();
    try runRepl(gpa, &empty_dec, null, .{}, &repl_in, &repl_out.writer);
    try testing.expect(mem.indexOf(u8, repl_out.written(), "Unknown sample type") != null);
    try testing.expect(mem.indexOf(u8, repl_out.written(), "out of range") != null);
}

test "Web UI preserves CLI default focus/ignore, handles HTTP errors, and tracks selectedFnName" {
    const gpa = testing.allocator;
    var prof = try buildTestProfile(gpa);
    defer prof.deinit();
    var pb_buf: Io.Writer.Allocating = .init(gpa);
    defer pb_buf.deinit();
    try prof.writePb(&pb_buf.writer);
    var dec = try DecodedProfile.decode(gpa, pb_buf.written());
    defer dec.deinit();

    const state: ServerState = .{
        .profile = &dec,
        .default_focus = "hotLeaf",
        .default_ignore = "recurse",
        .profile_label = "defaults.pb",
    };

    // Omitting focus/ignore params preserves server defaults and excludes filtered-out zero-count functions
    var resp_def = try handleHttpRequest(gpa, &state, .GET, "/api/profile");
    defer resp_def.deinit(gpa);
    try testing.expectEqual(http.Status.ok, resp_def.status);
    var parsed = try std.json.parseFromSlice(std.json.Value, gpa, resp_def.body, .{});
    defer parsed.deinit();
    try testing.expectEqualStrings("hotLeaf", parsed.value.object.get("focus").?.string);
    try testing.expectEqualStrings("recurse", parsed.value.object.get("ignore").?.string);
    try testing.expectEqual(@as(i64, 100_000_000), parsed.value.object.get("filtered_total").?.integer);
    // Hygiene: filtered-out function "recurse" must NOT appear in functions array
    for (parsed.value.object.get("functions").?.array.items) |fn_val| {
        try testing.expect(!mem.eql(u8, fn_val.object.get("name").?.string, "recurse"));
    }

    // Explicit empty focus/ignore params clear defaults
    var resp_clear = try handleHttpRequest(gpa, &state, .GET, "/api/profile?focus=&ignore=");
    defer resp_clear.deinit(gpa);
    try testing.expectEqual(http.Status.ok, resp_clear.status);
    var parsed_clear = try std.json.parseFromSlice(std.json.Value, gpa, resp_clear.body, .{});
    defer parsed_clear.deinit();
    try testing.expectEqualStrings("", parsed_clear.value.object.get("focus").?.string);
    try testing.expectEqual(@as(i64, 150_000_000), parsed_clear.value.object.get("filtered_total").?.integer);

    // Served HTML/JS checks: initial load omits filters, checks !resp.ok, tracks selectedFnName
    var resp_html = try handleHttpRequest(gpa, &state, .GET, "/");
    defer resp_html.deinit(gpa);
    try testing.expectEqual(http.Status.ok, resp_html.status);
    try testing.expect(mem.indexOf(u8, resp_html.body, "loadProfile(true)") != null);
    try testing.expect(mem.indexOf(u8, resp_html.body, "!resp.ok") != null);
    try testing.expect(mem.indexOf(u8, resp_html.body, "selectedFnName") != null);
    try testing.expect(mem.indexOf(u8, resp_html.body, "selectedFnId") == null);
}

test "gzip decoder verifies RFC 1952 CRC32 and ISIZE trailers" {
    const gpa = testing.allocator;
    var prof = try buildTestProfile(gpa);
    defer prof.deinit();

    var gz_buf: Io.Writer.Allocating = .init(gpa);
    defer gz_buf.deinit();
    try prof.writePbGz(&gz_buf.writer);
    const valid = gz_buf.written();
    try testing.expect(valid.len >= 18);

    // (a) Corrupt CRC32 trailer (last 8 bytes are [crc32: u32le, isize: u32le])
    const bad_crc = try gpa.dupe(u8, valid);
    defer gpa.free(bad_crc);
    bad_crc[bad_crc.len - 8] ^= 0x01;
    try testing.expectError(error.InvalidGzip, DecodedProfile.decode(gpa, bad_crc));

    // (b) Corrupt compressed payload bit
    const bad_payload = try gpa.dupe(u8, valid);
    defer gpa.free(bad_payload);
    bad_payload[10 + (valid.len - 18) / 2] ^= 0x01;
    try testing.expectError(error.InvalidGzip, DecodedProfile.decode(gpa, bad_payload));

    // (c) Corrupt ISIZE trailer
    const bad_isize = try gpa.dupe(u8, valid);
    defer gpa.free(bad_isize);
    bad_isize[bad_isize.len - 4] ^= 0x01;
    try testing.expectError(error.InvalidGzip, DecodedProfile.decode(gpa, bad_isize));
}

test "SVG flamegraph preserves valid UTF-8 truncation and emits zoomable text for narrow frames" {
    const gpa = testing.allocator;
    var b = try std.zest.pprof.ProfileBuilder.init(gpa);
    defer b.deinit();
    try b.addSampleType("samples", "count");

    const fn_big = try b.addFunction("bigFunc", "bigFunc", "src/a.zest", 1);
    const fn_narrow = try b.addFunction("foo::λ_bar_αβγ", "foo::λ_bar_αβγ", "src/b.zest", 2);
    const fn_med = try b.addFunction("foo::λ_bar_αβγ_suffix", "foo::λ_bar_αβγ_suffix", "src/c.zest", 3);

    const loc_big = try b.addLocation(0, 0x100, fn_big, 1);
    const loc_narrow = try b.addLocation(0, 0x200, fn_narrow, 2);
    const loc_med = try b.addLocation(0, 0x300, fn_med, 3);

    // big=9566, med=424 (~50.0px -> max_bytes=6, slicing right across 2-byte 'λ' at bytes 5..7),
    // narrow=10 (~1.18px -> 0.25 <= w < 4.0)
    try b.addSample(&.{loc_big}, &.{9566});
    try b.addSample(&.{loc_med}, &.{424});
    try b.addSample(&.{loc_narrow}, &.{10});

    var prof = try b.finish();
    defer prof.deinit();
    var pb_buf: Io.Writer.Allocating = .init(gpa);
    defer pb_buf.deinit();
    try prof.writePb(&pb_buf.writer);
    var dec = try DecodedProfile.decode(gpa, pb_buf.written());
    defer dec.deinit();

    var agg = try AggregatedProfile.build(gpa, &dec, null, .{});
    defer agg.deinit();

    var svg: Io.Writer.Allocating = .init(gpa);
    defer svg.deinit();
    try agg.renderFlamegraphSvg(&svg.writer);
    const text = svg.written();

    // Must be strictly valid UTF-8 (no split multi-byte codepoints!)
    try testing.expect(std.unicode.utf8ValidateSlice(text));

    // Narrow emitted frame (< 4px wide) must still contain a hidden <text> tag for zoom()
    const narrow_marker = "data-name=\"foo::λ_bar_αβγ\"";
    const start = mem.indexOf(u8, text, narrow_marker) orelse return error.TestUnexpectedResult;
    const end = mem.indexOfPos(u8, text, start, "</g>") orelse return error.TestUnexpectedResult;
    const narrow_group = text[start..end];
    try testing.expect(mem.indexOf(u8, narrow_group, "<text ") != null);
    try testing.expect(mem.indexOf(u8, narrow_group, "style=\"display:none\"") != null);
}

test "CLI flag parsing supports -- separator, bool =val validation, and REPL catches aggregate errors" {
    // `--` end-of-options allows filenames starting with `-`
    const opts_sep = try parseCliArgs(&.{ "-top", "--", "-weird-profile.pb" });
    try testing.expectEqual(ViewMode.top, opts_sep.view);
    try testing.expectEqualStrings("-weird-profile.pb", opts_sep.profile_path.?);

    // Boolean =true / =false handling
    const opts_cum_false = try parseCliArgs(&.{ "-cum", "-cum=false", "a.pb" });
    try testing.expectEqual(false, opts_cum_false.cum);
    const opts_cum_true = try parseCliArgs(&.{ "-cum=true", "a.pb" });
    try testing.expectEqual(true, opts_cum_true.cum);

    // Invalid =val on boolean/view flags rejected
    try testing.expectError(error.InvalidFlagValue, parseCliArgs(&.{ "-top=bogus", "a.pb" }));
    try testing.expectError(error.InvalidFlagValue, parseCliArgs(&.{ "-cum=bogus", "a.pb" }));

    // REPL catches non-OOM AggregateError cleanly across top, tree, peek, and traces
    const gpa = testing.allocator;
    var prof = try buildTestProfile(gpa);
    defer prof.deinit();
    var pb_buf: Io.Writer.Allocating = .init(gpa);
    defer pb_buf.deinit();
    try prof.writePb(&pb_buf.writer);
    var dec = try DecodedProfile.decode(gpa, pb_buf.written());
    defer dec.deinit();

    var repl_in: Io.Reader = .fixed("top\ntree\npeek main\ntraces\nquit\n");
    var repl_out: Io.Writer.Allocating = .init(gpa);
    defer repl_out.deinit();
    try runRepl(gpa, &dec, null, .{ .sample_index = "nonexistent" }, &repl_in, &repl_out.writer);
    try testing.expect(mem.indexOf(u8, repl_out.written(), "unknown sample type") != null);
}
