//! Zero-privilege Go-style CPU and heap/allocator profiler for Zest.
//!
//! Produces standard Google `perftools.profiles.Profile` (`profile.proto`) output in
//! uncompressed protobuf (`.pb`), RFC 1952 gzip-compressed protobuf (`.pb.gz`, directly
//! consumable by `go tool pprof`), and a built-in `pprof -top` text summary table.
//!
//! Supported operating systems:
//! - **Linux**: libc-free raw syscalls (`SIGPROF` + `ITIMER_PROF`, `/proc/self/maps`,
//!   `/proc/self/exe` ELF64 `.symtab`/`.dynsym`, `clock_gettime`).
//! - **macOS**: POSIX `SIGPROF` + `ITIMER_PROF` with PAC-safe ARM64/x86_64 frame unwinding,
//!   dyld image discovery (`_dyld_*`), `_NSGetExecutablePath` Mach-O 64 symbolization,
//!   and `clock_gettime`.
//! - **Windows**: libc-free Win32 dedicated high-resolution sampler thread with on-CPU
//!   `QueryThreadCycleTime` / `GetThreadTimes` filtering, TEB-bounded deadlock-free
//!   `SuspendThread` / `GetThreadContext` unwinding, `K32EnumProcessModules` mappings,
//!   PE/COFF + Export Directory symbolization, and `RtlQueryPerformanceCounter` /
//!   `RtlGetSystemTimePrecise` timestamps.
//! - **FreeBSD / NetBSD / OpenBSD / DragonFly**: POSIX `SIGPROF` + `ITIMER_PROF`
//!   (using NetBSD's versioned `__sigaction14` / `__setitimer50` / `__clock_gettime50` ABI),
//!   `dl_iterate_phdr` mappings, and ELF64 symbolization.
//!
//! Components:
//! - `Profile` / `ProfileBuilder`: data-oriented protobuf + gzip encoder with cross-OS
//!   mapping discovery, lock-free native symbolization (ELF64, Mach-O 64, PE/COFF + Exports,
//!   graceful hex fallback when stripped), and `formatTop` text reporting.
//! - `CpuProfile`: zero-privilege CPU sampler with a lock-free static BSS ring buffer and
//!   safe monotonic frame-pointer unwinding on verified `[0]=prev_fp, [1]=ret_addr` ABIs
//!   (`x86`, `x86_64`, `aarch64`) when frame pointers are enabled. Works under
//!   `perf_event_paranoid=4` and inside unprivileged containers.
//! - `AllocProfiler`: thread-safe `std.mem.Allocator` wrapper tracking `alloc_objects`,
//!   `alloc_space`, `inuse_objects`, and `inuse_space` per call stack in exact (100%) or
//!   Go-style Poisson byte-interval sampled mode with zero float dependency.

const std = @import("std");
const builtin = @import("builtin");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;
const Writer = std.Io.Writer;

/// True when targeting a BSD family OS supported via POSIX `std.c` + `dl_iterate_phdr`.
const is_bsd: bool = switch (builtin.os.tag) {
    .freebsd, .netbsd, .openbsd, .dragonfly => true,
    else => false,
};

/// True when targeting macOS or a BSD OS that drives `CpuProfile` via `std.c` signals/timers.
const is_posix_libc_os: bool = builtin.os.tag == .macos or is_bsd;

/// Maximum stack frames captured per CPU or allocation sample.
pub const max_stack_depth: usize = 64;

/// A `(type, unit)` pair stored as indices into `Profile.string_table`, matching
/// `perftools.profiles.ValueType`.
pub const ValueType = struct {
    /// String table index for the measurement name (e.g. `"samples"`, `"cpu"`, `"inuse_space"`).
    type: i64 = 0,
    /// String table index for the measurement unit (e.g. `"count"`, `"nanoseconds"`, `"bytes"`).
    unit: i64 = 0,
};

/// Contiguous slice descriptor into a `Profile`'s flat pools, avoiding per-sample or
/// per-string heap allocations for cache-friendly encoding and zero-overhead cleanup.
const Span = struct {
    start: u32,
    len: u32,
};

/// An aggregated stack sample referencing spans in `Profile.sample_loc_ids` (leaf-first)
/// and `Profile.sample_values`.
pub const Sample = struct {
    loc_start: u32,
    loc_len: u32,
    val_start: u32,
    val_len: u32,
};

/// An executable memory mapping (typically parsed from `/proc/self/maps` on Linux),
/// matching `perftools.profiles.Mapping`.
pub const Mapping = struct {
    /// Unique 1-based mapping identifier.
    id: u64,
    /// Inclusive virtual address where this mapping starts.
    memory_start: u64,
    /// Exclusive virtual address where this mapping ends.
    memory_limit: u64,
    /// File offset in bytes corresponding to `memory_start`.
    file_offset: u64,
    /// String table index for the mapped binary/shared-object path.
    filename: i64,
    has_functions: bool = false,
    has_filenames: bool = false,
    has_line_numbers: bool = false,
};

/// Source line attribution within a `Location`, matching `perftools.profiles.Line`.
pub const Line = struct {
    /// 1-based `Function.id`.
    function_id: u64,
    /// 1-based source line number (`0` if unknown).
    line: i64,
};

/// A unique instruction address observed in samples, matching `perftools.profiles.Location`.
pub const Location = struct {
    /// Unique 1-based location identifier.
    id: u64,
    /// Associated `Mapping.id`, or `0` if unmapped.
    mapping_id: u64,
    /// Virtual program counter address.
    address: u64,
    /// Span of `Line` entries in `Profile.lines`.
    line_start: u32,
    line_len: u32,
};

/// Symbol metadata for a function, matching `perftools.profiles.Function`.
pub const Function = struct {
    /// Unique 1-based function identifier.
    id: u64,
    /// String table index for human-readable function name.
    name: i64,
    /// String table index for mangled/system function name.
    system_name: i64,
    /// String table index for source file path.
    filename: i64,
    /// 1-based starting line number of the function (`0` if unknown).
    start_line: i64,
};

// ============================================================================
// Pure-Zig Protobuf Wire Encoder (perftools.profiles.Profile)
// ============================================================================

/// Low-level protobuf wire-format helpers.
///
/// Protobuf `int64` fields use standard two's-complement 64-bit unsigned varints
/// (never zigzag, which is only for `sint64`). Length-delimited submessages compute
/// their exact encoded byte length up front so emission streams in a single pass with
/// zero intermediate heap buffers.
const pb = struct {
    fn varintLen(v: u64) usize {
        if (v == 0) return 1;
        const bits = 64 - @clz(v);
        return (bits + 6) / 7;
    }

    fn writeVarint(w: *Writer, value: u64) Writer.Error!void {
        var v = value;
        var buf: [10]u8 = undefined;
        var i: usize = 0;
        while (v >= 0x80) {
            buf[i] = @as(u8, @truncate(v)) | 0x80;
            v >>= 7;
            i += 1;
        }
        buf[i] = @truncate(v);
        i += 1;
        try w.writeAll(buf[0..i]);
    }

    fn tagVal(field_num: u32, wire_type: u3) u64 {
        return (@as(u64, field_num) << 3) | @as(u64, wire_type);
    }

    fn fieldVarintLen(field_num: u32, v: u64) usize {
        if (v == 0) return 0;
        return varintLen(tagVal(field_num, 0)) + varintLen(v);
    }

    fn writeFieldVarint(w: *Writer, field_num: u32, v: u64) Writer.Error!void {
        if (v == 0) return;
        try writeVarint(w, tagVal(field_num, 0));
        try writeVarint(w, v);
    }

    fn writeFieldSignedVarint(w: *Writer, field_num: u32, v: i64) Writer.Error!void {
        if (v == 0) return;
        try writeVarint(w, tagVal(field_num, 0));
        try writeVarint(w, @bitCast(v));
    }

    fn fieldSignedVarintLen(field_num: u32, v: i64) usize {
        if (v == 0) return 0;
        return varintLen(tagVal(field_num, 0)) + varintLen(@bitCast(v));
    }

    fn fieldBytesLen(field_num: u32, payload_len: usize) usize {
        return varintLen(tagVal(field_num, 2)) + varintLen(payload_len) + payload_len;
    }

    fn writeFieldHeader(w: *Writer, field_num: u32, payload_len: usize) Writer.Error!void {
        try writeVarint(w, tagVal(field_num, 2));
        try writeVarint(w, payload_len);
    }

    fn valueTypeLen(vt: ValueType) usize {
        return fieldSignedVarintLen(1, vt.type) + fieldSignedVarintLen(2, vt.unit);
    }

    fn writeValueType(w: *Writer, field_num: u32, vt: ValueType) Writer.Error!void {
        const len = valueTypeLen(vt);
        try writeFieldHeader(w, field_num, len);
        try writeFieldSignedVarint(w, 1, vt.type);
        try writeFieldSignedVarint(w, 2, vt.unit);
    }

    fn lineLen(line: Line) usize {
        return fieldVarintLen(1, line.function_id) + fieldSignedVarintLen(2, line.line);
    }

    fn writeLine(w: *Writer, line: Line) Writer.Error!void {
        const len = lineLen(line);
        try writeFieldHeader(w, 4, len);
        try writeFieldVarint(w, 1, line.function_id);
        try writeFieldSignedVarint(w, 2, line.line);
    }
};

// ============================================================================
// Profile & ProfileBuilder
// ============================================================================

/// Owned, self-contained `pprof` profile stored in flat contiguous arrays.
///
/// Created by `ProfileBuilder.finish()`, `CpuProfile.stop()`, or `AllocProfiler.snapshot()`.
/// Supports emitting uncompressed protobuf (`writePb`), gzipped `.pb.gz` (`writePbGz`),
/// writing directly to disk (`writeFile`), and formatting a Go-style `pprof -top` table
/// (`formatTop`). Call `deinit()` to release all backing storage with zero leaks.
pub const Profile = struct {
    gpa: Allocator,

    sample_types: []ValueType,
    samples: []Sample,
    sample_loc_ids: []u64,
    sample_values: []i64,
    mappings: []Mapping,
    locations: []Location,
    lines: []Line,
    functions: []Function,
    string_bytes: []u8,
    string_spans: []Span,

    time_nanos: i64,
    duration_nanos: i64,
    period_type: ValueType,
    period: i64,
    /// Total raw sample count (for CPU profiles) or recorded sample groups.
    total_samples: u64,
    /// Number of samples dropped due to ring-buffer saturation (CPU profiles).
    dropped_samples: u64,

    /// Releases all memory owned by this `Profile`.
    pub fn deinit(self: *Profile) void {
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
        self.* = undefined;
    }

    /// Returns the string stored at `idx` in `string_table`, or `""` if out of range.
    /// Per the pprof specification, index `0` is always `""`.
    pub fn string(self: *const Profile, idx: i64) []const u8 {
        if (idx < 0) return "";
        const i: usize = @intCast(idx);
        if (i >= self.string_spans.len) return "";
        const sp = self.string_spans[i];
        return self.string_bytes[sp.start..][0..sp.len];
    }

    /// Encodes the profile in uncompressed `perftools.profiles.Profile` protobuf wire format.
    pub fn writePb(self: *const Profile, w: *Writer) Writer.Error!void {
        // Field 1: repeated ValueType sample_type
        for (self.sample_types) |st| {
            try pb.writeValueType(w, 1, st);
        }

        // Field 2: repeated Sample sample
        for (self.samples) |s| {
            const loc_ids = self.sample_loc_ids[s.loc_start..][0..s.loc_len];
            const values = self.sample_values[s.val_start..][0..s.val_len];

            var loc_packed_len: usize = 0;
            for (loc_ids) |id| loc_packed_len += pb.varintLen(id);
            var val_packed_len: usize = 0;
            for (values) |v| val_packed_len += pb.varintLen(@bitCast(v));

            var sample_len: usize = 0;
            if (loc_ids.len > 0) sample_len += pb.fieldBytesLen(1, loc_packed_len);
            if (values.len > 0) sample_len += pb.fieldBytesLen(2, val_packed_len);

            try pb.writeFieldHeader(w, 2, sample_len);
            if (loc_ids.len > 0) {
                try pb.writeFieldHeader(w, 1, loc_packed_len);
                for (loc_ids) |id| try pb.writeVarint(w, id);
            }
            if (values.len > 0) {
                try pb.writeFieldHeader(w, 2, val_packed_len);
                for (values) |v| try pb.writeVarint(w, @bitCast(v));
            }
        }

        // Field 3: repeated Mapping mapping
        for (self.mappings) |m| {
            const len = pb.fieldVarintLen(1, m.id) +
                pb.fieldVarintLen(2, m.memory_start) +
                pb.fieldVarintLen(3, m.memory_limit) +
                pb.fieldVarintLen(4, m.file_offset) +
                pb.fieldSignedVarintLen(5, m.filename) +
                pb.fieldVarintLen(7, @intFromBool(m.has_functions)) +
                pb.fieldVarintLen(8, @intFromBool(m.has_filenames)) +
                pb.fieldVarintLen(9, @intFromBool(m.has_line_numbers));
            try pb.writeFieldHeader(w, 3, len);
            try pb.writeFieldVarint(w, 1, m.id);
            try pb.writeFieldVarint(w, 2, m.memory_start);
            try pb.writeFieldVarint(w, 3, m.memory_limit);
            try pb.writeFieldVarint(w, 4, m.file_offset);
            try pb.writeFieldSignedVarint(w, 5, m.filename);
            try pb.writeFieldVarint(w, 7, @intFromBool(m.has_functions));
            try pb.writeFieldVarint(w, 8, @intFromBool(m.has_filenames));
            try pb.writeFieldVarint(w, 9, @intFromBool(m.has_line_numbers));
        }

        // Field 4: repeated Location location
        for (self.locations) |loc| {
            const loc_lines = self.lines[loc.line_start..][0..loc.line_len];
            var len = pb.fieldVarintLen(1, loc.id) +
                pb.fieldVarintLen(2, loc.mapping_id) +
                pb.fieldVarintLen(3, loc.address);
            for (loc_lines) |ln| {
                len += pb.fieldBytesLen(4, pb.lineLen(ln));
            }
            try pb.writeFieldHeader(w, 4, len);
            try pb.writeFieldVarint(w, 1, loc.id);
            try pb.writeFieldVarint(w, 2, loc.mapping_id);
            try pb.writeFieldVarint(w, 3, loc.address);
            for (loc_lines) |ln| {
                try pb.writeLine(w, ln);
            }
        }

        // Field 5: repeated Function function
        for (self.functions) |f| {
            const len = pb.fieldVarintLen(1, f.id) +
                pb.fieldSignedVarintLen(2, f.name) +
                pb.fieldSignedVarintLen(3, f.system_name) +
                pb.fieldSignedVarintLen(4, f.filename) +
                pb.fieldSignedVarintLen(5, f.start_line);
            try pb.writeFieldHeader(w, 5, len);
            try pb.writeFieldVarint(w, 1, f.id);
            try pb.writeFieldSignedVarint(w, 2, f.name);
            try pb.writeFieldSignedVarint(w, 3, f.system_name);
            try pb.writeFieldSignedVarint(w, 4, f.filename);
            try pb.writeFieldSignedVarint(w, 5, f.start_line);
        }

        // Field 6: repeated string string_table (index 0 MUST be emitted as empty string)
        for (self.string_spans) |sp| {
            const s = self.string_bytes[sp.start..][0..sp.len];
            try pb.writeFieldHeader(w, 6, s.len);
            try w.writeAll(s);
        }

        // Field 9: int64 time_nanos
        try pb.writeFieldSignedVarint(w, 9, self.time_nanos);
        // Field 10: int64 duration_nanos
        try pb.writeFieldSignedVarint(w, 10, self.duration_nanos);
        // Field 11: ValueType period_type
        if (self.period_type.type != 0 or self.period_type.unit != 0) {
            try pb.writeValueType(w, 11, self.period_type);
        }
        // Field 12: int64 period
        try pb.writeFieldSignedVarint(w, 12, self.period);
    }

    /// Encodes the profile as an RFC 1952 gzip-compressed `.pb.gz` stream compatible
    /// with `go tool pprof`.
    ///
    /// Allocates the ~224 KiB `flate.Compress` state and its 64 KiB sliding window on
    /// `self.gpa` so callers with small stacks never risk stack overflow, and buffers
    /// through an intermediate `Writer.Allocating` so `flate.Compress`'s minimum output
    /// buffer invariant (`output.buffer.len > 8`) is always satisfied.
    pub fn writePbGz(self: *const Profile, w: *Writer) (Writer.Error || Allocator.Error)!void {
        const comp = try self.gpa.create(std.compress.flate.Compress);
        defer self.gpa.destroy(comp);

        const window = try self.gpa.alloc(u8, std.compress.flate.max_window_len);
        defer self.gpa.free(window);

        var gz_buf = try Writer.Allocating.initCapacity(self.gpa, 4096);
        defer gz_buf.deinit();

        comp.* = try std.compress.flate.Compress.init(
            &gz_buf.writer,
            window,
            .gzip,
            .default,
        );
        try self.writePb(&comp.writer);
        try comp.finish();

        try w.writeAll(gz_buf.written());
    }

    /// Writes the gzip-compressed `.pb.gz` profile directly to `path` via `std.Io`.
    pub fn writeFile(self: *const Profile, io: std.Io, path: []const u8) !void {
        var gz_out: Writer.Allocating = .init(self.gpa);
        defer gz_out.deinit();
        try self.writePbGz(&gz_out.writer);

        if (std.fs.path.isAbsolute(path)) {
            var file = try std.Io.Dir.createFileAbsolute(io, path, .{});
            defer file.close(io);
            try file.writeStreamingAll(io, gz_out.written());
        } else {
            try std.Io.Dir.cwd().writeFile(io, .{
                .sub_path = path,
                .data = gz_out.written(),
            });
        }
    }

    /// Formats a Go-style `pprof -top` summary table sorted descending by flat value
    /// (breaking ties by cumulative value), using sample value index `0` (e.g. `samples`
    /// for CPU profiles or `alloc_objects` / primary metric for heap profiles).
    pub fn formatTop(self: *const Profile, w: *Writer, max_entries: usize) !void {
        const Entry = struct {
            func_idx: usize,
            flat: i64 = 0,
            cum: i64 = 0,
        };

        var entries = try self.gpa.alloc(Entry, self.functions.len);
        defer self.gpa.free(entries);
        for (entries, 0..) |*e, i| {
            e.* = .{ .func_idx = i };
        }

        // Track per-sample deduplication so recursive functions are only counted once in `cum`.
        var seen = try self.gpa.alloc(u32, self.functions.len);
        defer self.gpa.free(seen);
        @memset(seen, 0);

        var total_val: i64 = 0;
        for (self.samples, 0..) |s, sample_idx| {
            if (s.val_len == 0 or s.loc_len == 0) continue;
            const val = self.sample_values[s.val_start];
            total_val += val;

            const stamp: u32 = @intCast(sample_idx + 1);
            const loc_ids = self.sample_loc_ids[s.loc_start..][0..s.loc_len];
            for (loc_ids, 0..) |loc_id, depth| {
                if (loc_id == 0 or loc_id > self.locations.len) continue;
                const loc = self.locations[@intCast(loc_id - 1)];
                if (loc.line_len == 0) continue;
                const fn_id = self.lines[loc.line_start].function_id;
                if (fn_id == 0 or fn_id > self.functions.len) continue;
                const fn_idx: usize = @intCast(fn_id - 1);

                if (depth == 0) {
                    entries[fn_idx].flat += val;
                }
                if (seen[fn_idx] != stamp) {
                    seen[fn_idx] = stamp;
                    entries[fn_idx].cum += val;
                }
            }
        }

        std.mem.sort(Entry, entries, {}, struct {
            fn lessThan(_: void, a: Entry, b: Entry) bool {
                if (a.flat != b.flat) return a.flat > b.flat;
                return a.cum > b.cum;
            }
        }.lessThan);

        const type_name = if (self.sample_types.len > 0) self.string(self.sample_types[0].type) else "value";
        const unit_name = if (self.sample_types.len > 0) self.string(self.sample_types[0].unit) else "count";
        try w.print("Type: {s} ({s}) | Total: {d} | Dropped: {d}\n", .{
            type_name,
            unit_name,
            total_val,
            self.dropped_samples,
        });
        try w.print("{s:>10} {s:>7} {s:>10} {s:>7}  {s}\n", .{ "flat", "flat%", "cum", "cum%", "function" });

        const denom: f64 = if (total_val > 0) @floatFromInt(total_val) else 1.0;
        var printed: usize = 0;
        for (entries) |e| {
            if (printed >= max_entries) break;
            if (e.flat == 0 and e.cum == 0) continue;
            const flat_pct = (@as(f64, @floatFromInt(e.flat)) * 100.0) / denom;
            const cum_pct = (@as(f64, @floatFromInt(e.cum)) * 100.0) / denom;
            const fn_name = self.string(self.functions[e.func_idx].name);
            try w.print("{d:>10} {d:>6.2}% {d:>10} {d:>6.2}%  {s}\n", .{
                e.flat,
                flat_pct,
                e.cum,
                cum_pct,
                fn_name,
            });
            printed += 1;
        }
    }
};

/// Incremental builder for constructing a `Profile` with string interning and flat pools.
///
/// Guarantees `string_table[0] == ""` on initialization as required by `profile.proto`.
pub const ProfileBuilder = struct {
    gpa: Allocator,

    sample_types: std.ArrayList(ValueType) = .empty,
    samples: std.ArrayList(Sample) = .empty,
    sample_loc_ids: std.ArrayList(u64) = .empty,
    sample_values: std.ArrayList(i64) = .empty,
    mappings: std.ArrayList(Mapping) = .empty,
    locations: std.ArrayList(Location) = .empty,
    lines: std.ArrayList(Line) = .empty,
    functions: std.ArrayList(Function) = .empty,

    string_bytes: std.ArrayList(u8) = .empty,
    string_spans: std.ArrayList(Span) = .empty,
    string_map: std.HashMapUnmanaged(u32, i64, StringIndexContext, std.hash_map.default_max_load_percentage) = .empty,

    time_nanos: i64 = 0,
    duration_nanos: i64 = 0,
    period_type: ValueType = .{},
    period: i64 = 0,
    total_samples: u64 = 0,
    dropped_samples: u64 = 0,

    const StringIndexContext = struct {
        bytes: *const std.ArrayList(u8),
        spans: *const std.ArrayList(Span),

        pub fn hash(ctx: @This(), idx: u32) u64 {
            const sp = ctx.spans.items[idx];
            return std.hash.Wyhash.hash(0, ctx.bytes.items[sp.start..][0..sp.len]);
        }

        pub fn eql(ctx: @This(), a: u32, b: u32) bool {
            const sa = ctx.spans.items[a];
            const sb = ctx.spans.items[b];
            return std.mem.eql(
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
            return std.mem.eql(u8, s, ctx.bytes.items[sp.start..][0..sp.len]);
        }
    };

    /// Creates a new `ProfileBuilder` and seeds `string_table[0] = ""`.
    pub fn init(gpa: Allocator) Allocator.Error!ProfileBuilder {
        var b: ProfileBuilder = .{ .gpa = gpa };
        errdefer b.deinit();
        // Per profile.proto, string_table[0] MUST always be the empty string "".
        _ = try b.internString("");
        return b;
    }

    /// Frees any builder-owned memory not transferred via `finish()`.
    pub fn deinit(self: *ProfileBuilder) void {
        self.sample_types.deinit(self.gpa);
        self.samples.deinit(self.gpa);
        self.sample_loc_ids.deinit(self.gpa);
        self.sample_values.deinit(self.gpa);
        self.mappings.deinit(self.gpa);
        self.locations.deinit(self.gpa);
        self.lines.deinit(self.gpa);
        self.functions.deinit(self.gpa);
        self.string_bytes.deinit(self.gpa);
        self.string_spans.deinit(self.gpa);
        self.string_map.deinit(self.gpa);
    }

    /// Interns `s` into `string_table` and returns its stable index.
    pub fn internString(self: *ProfileBuilder, s: []const u8) Allocator.Error!i64 {
        const adapter: StringSliceAdapter = .{
            .bytes = &self.string_bytes,
            .spans = &self.string_spans,
        };
        if (self.string_map.getAdapted(s, adapter)) |existing| {
            return existing;
        }

        const start: u32 = @intCast(self.string_bytes.items.len);
        const len: u32 = @intCast(s.len);
        try self.string_bytes.appendSlice(self.gpa, s);
        const idx: u32 = @intCast(self.string_spans.items.len);
        try self.string_spans.append(self.gpa, .{ .start = start, .len = len });

        const ctx: StringIndexContext = .{
            .bytes = &self.string_bytes,
            .spans = &self.string_spans,
        };
        try self.string_map.putContext(self.gpa, idx, @intCast(idx), ctx);
        return @intCast(idx);
    }

    /// Returns the interned string at `idx`, or `""` if out of bounds.
    pub fn string(self: *const ProfileBuilder, idx: i64) []const u8 {
        if (idx < 0) return "";
        const u: usize = @intCast(idx);
        if (u >= self.string_spans.items.len) return "";
        const sp = self.string_spans.items[u];
        return self.string_bytes.items[sp.start..][0..sp.len];
    }

    /// Appends a `(type_name, unit_name)` column definition to `sample_type`.
    pub fn addSampleType(self: *ProfileBuilder, type_name: []const u8, unit_name: []const u8) Allocator.Error!void {
        const t = try self.internString(type_name);
        const u = try self.internString(unit_name);
        try self.sample_types.append(self.gpa, .{ .type = t, .unit = u });
    }

    /// Sets the profile's sampling period type and interval value.
    pub fn setPeriod(self: *ProfileBuilder, type_name: []const u8, unit_name: []const u8, period: i64) Allocator.Error!void {
        self.period_type = .{
            .type = try self.internString(type_name),
            .unit = try self.internString(unit_name),
        };
        self.period = period;
    }

    /// Sets the profile's collection timestamp in Unix nanoseconds.
    pub fn setTimeNanos(self: *ProfileBuilder, nanos: i64) void {
        self.time_nanos = nanos;
    }

    /// Sets the profile's collection duration in nanoseconds.
    pub fn setDurationNanos(self: *ProfileBuilder, nanos: i64) void {
        self.duration_nanos = nanos;
    }

    /// Adds a memory mapping and returns its 1-based `Mapping.id`.
    pub fn addMapping(
        self: *ProfileBuilder,
        memory_start: u64,
        memory_limit: u64,
        file_offset: u64,
        filename: []const u8,
    ) Allocator.Error!u64 {
        const id: u64 = self.mappings.items.len + 1;
        const fname_idx = try self.internString(filename);
        try self.mappings.append(self.gpa, .{
            .id = id,
            .memory_start = memory_start,
            .memory_limit = memory_limit,
            .file_offset = file_offset,
            .filename = fname_idx,
            .has_functions = true,
            .has_filenames = true,
            .has_line_numbers = true,
        });
        return id;
    }

    /// Adds a function symbol entry and returns its 1-based `Function.id`.
    pub fn addFunction(
        self: *ProfileBuilder,
        name: []const u8,
        system_name: []const u8,
        filename: []const u8,
        start_line: i64,
    ) Allocator.Error!u64 {
        const id: u64 = self.functions.items.len + 1;
        const name_idx = try self.internString(name);
        const sys_idx = try self.internString(system_name);
        const file_idx = try self.internString(filename);
        try self.functions.append(self.gpa, .{
            .id = id,
            .name = name_idx,
            .system_name = sys_idx,
            .filename = file_idx,
            .start_line = start_line,
        });
        return id;
    }

    /// Adds a location referencing `mapping_id`, `address`, and optional `(function_id, line_no)`,
    /// returning its 1-based `Location.id`.
    pub fn addLocation(
        self: *ProfileBuilder,
        mapping_id: u64,
        address: u64,
        function_id: u64,
        line_no: i64,
    ) Allocator.Error!u64 {
        const id: u64 = self.locations.items.len + 1;
        const line_start: u32 = @intCast(self.lines.items.len);
        var line_len: u32 = 0;
        if (function_id != 0) {
            try self.lines.append(self.gpa, .{
                .function_id = function_id,
                .line = line_no,
            });
            line_len = 1;
        }
        try self.locations.append(self.gpa, .{
            .id = id,
            .mapping_id = mapping_id,
            .address = address,
            .line_start = line_start,
            .line_len = line_len,
        });
        return id;
    }

    /// Appends a sample with leaf-first `location_ids` and `values` matching `sample_types`.
    pub fn addSample(
        self: *ProfileBuilder,
        location_ids: []const u64,
        values: []const i64,
    ) Allocator.Error!void {
        const loc_start: u32 = @intCast(self.sample_loc_ids.items.len);
        try self.sample_loc_ids.appendSlice(self.gpa, location_ids);
        const val_start: u32 = @intCast(self.sample_values.items.len);
        try self.sample_values.appendSlice(self.gpa, values);
        try self.samples.append(self.gpa, .{
            .loc_start = loc_start,
            .loc_len = @intCast(location_ids.len),
            .val_start = val_start,
            .val_len = @intCast(values.len),
        });
    }

    /// Transfers ownership of all flat buffers into an immutable `Profile`.
    /// The builder's `deinit()` remains safe to call afterwards.
    pub fn finish(self: *ProfileBuilder) Allocator.Error!Profile {
        const sample_types = try self.sample_types.toOwnedSlice(self.gpa);
        errdefer self.gpa.free(sample_types);
        const samples = try self.samples.toOwnedSlice(self.gpa);
        errdefer self.gpa.free(samples);
        const sample_loc_ids = try self.sample_loc_ids.toOwnedSlice(self.gpa);
        errdefer self.gpa.free(sample_loc_ids);
        const sample_values = try self.sample_values.toOwnedSlice(self.gpa);
        errdefer self.gpa.free(sample_values);
        const mappings = try self.mappings.toOwnedSlice(self.gpa);
        errdefer self.gpa.free(mappings);
        const locations = try self.locations.toOwnedSlice(self.gpa);
        errdefer self.gpa.free(locations);
        const lines = try self.lines.toOwnedSlice(self.gpa);
        errdefer self.gpa.free(lines);
        const functions = try self.functions.toOwnedSlice(self.gpa);
        errdefer self.gpa.free(functions);
        const string_bytes = try self.string_bytes.toOwnedSlice(self.gpa);
        errdefer self.gpa.free(string_bytes);
        const string_spans = try self.string_spans.toOwnedSlice(self.gpa);

        self.string_map.clearAndFree(self.gpa);

        return .{
            .gpa = self.gpa,
            .sample_types = sample_types,
            .samples = samples,
            .sample_loc_ids = sample_loc_ids,
            .sample_values = sample_values,
            .mappings = mappings,
            .locations = locations,
            .lines = lines,
            .functions = functions,
            .string_bytes = string_bytes,
            .string_spans = string_spans,
            .time_nanos = self.time_nanos,
            .duration_nanos = self.duration_nanos,
            .period_type = self.period_type,
            .period = self.period,
            .total_samples = self.total_samples,
            .dropped_samples = self.dropped_samples,
        };
    }
};

// ============================================================================
// Cross-OS Native Win32 / POSIX Extern Declarations
// ============================================================================

/// Direct Win32 `kernel32.dll` declarations used exclusively when targeting Windows.
/// Keeps the Windows backend 100% libc-free and zero-privilege.
const win32 = if (builtin.os.tag == .windows) struct {
    const w = std.os.windows;

    const THREAD_SUSPEND_RESUME: w.DWORD = 0x0002;
    const THREAD_GET_CONTEXT: w.DWORD = 0x0008;
    const THREAD_QUERY_INFORMATION: w.DWORD = 0x0040;
    const TH32CS_SNAPTHREAD: w.DWORD = 0x00000004;
    const THREAD_PRIORITY_HIGHEST: c_int = 2;
    const CREATE_WAITABLE_TIMER_HIGH_RESOLUTION: w.DWORD = 0x00000002;
    const TIMER_ALL_ACCESS: w.DWORD = 0x001F0003;
    const WAIT_OBJECT_0: w.DWORD = 0x00000000;
    const INFINITE: w.DWORD = 0xFFFFFFFF;

    const GENERIC_READ: w.DWORD = 0x80000000;
    const FILE_SHARE_READ: w.DWORD = 0x00000001;
    const FILE_SHARE_WRITE: w.DWORD = 0x00000002;
    const FILE_SHARE_DELETE: w.DWORD = 0x00000004;
    const OPEN_EXISTING: w.DWORD = 3;
    const FILE_ATTRIBUTE_NORMAL: w.DWORD = 0x00000080;

    /// Architecture-specific `CONTEXT_CONTROL | CONTEXT_INTEGER` mask for `GetThreadContext`.
    const context_flags: w.DWORD = switch (builtin.cpu.arch) {
        .x86_64 => 0x00100000 | 0x1 | 0x2,
        .aarch64 => 0x00400000 | 0x1 | 0x2,
        .x86 => 0x00010000 | 0x1 | 0x2,
        .thumb => 0x00200000 | 0x1 | 0x2,
        else => 0,
    };

    comptime {
        // Verify raw word offsets used to read `NT_TIB.{StackBase, StackLimit}` safely
        // without materializing non-optional pointers during thread teardown.
        assert(@offsetOf(w.TEB, "NtTib") == 0);
        assert(@offsetOf(w.NT_TIB, "StackBase") == @sizeOf(usize));
        assert(@offsetOf(w.NT_TIB, "StackLimit") == 2 * @sizeOf(usize));
    }

    const THREADENTRY32 = extern struct {
        dwSize: w.DWORD,
        cntUsage: w.DWORD,
        th32ThreadID: w.DWORD,
        th32OwnerProcessID: w.DWORD,
        tpBasePri: i32,
        tpDeltaPri: i32,
        dwFlags: w.DWORD,
    };

    const MODULEINFO = extern struct {
        lpBaseOfDll: ?*anyopaque,
        SizeOfImage: w.DWORD,
        EntryPoint: ?*anyopaque,
    };

    /// Undocumented-but-stable NT `THREAD_BASIC_INFORMATION` layout used with
    /// `ntdll.NtQueryInformationThread(.BasicInformation)` inside the suspended sampling
    /// window to verify `ExitStatus == .PENDING` and locate a thread's TEB
    /// (`NtTib.StackBase` / `NtTib.StackLimit`) before unwinding its stack.
    const THREAD_BASIC_INFORMATION = extern struct {
        ExitStatus: w.NTSTATUS,
        TebBaseAddress: ?*const anyopaque,
        ClientId: w.CLIENT_ID,
        AffinityMask: usize,
        Priority: i32,
        BasePriority: i32,
    };

    extern "kernel32" fn GetCurrentProcess() callconv(.winapi) w.HANDLE;
    extern "kernel32" fn GetCurrentProcessId() callconv(.winapi) w.DWORD;
    extern "kernel32" fn GetCurrentThread() callconv(.winapi) w.HANDLE;
    extern "kernel32" fn GetCurrentThreadId() callconv(.winapi) w.DWORD;
    extern "kernel32" fn SetThreadPriority(hThread: w.HANDLE, nPriority: c_int) callconv(.winapi) w.BOOL;

    extern "kernel32" fn CreateThread(
        lpThreadAttributes: ?*w.SECURITY_ATTRIBUTES,
        dwStackSize: w.SIZE_T,
        lpStartAddress: *const w.THREAD_START_ROUTINE,
        lpParameter: ?w.LPVOID,
        dwCreationFlags: w.DWORD,
        lpThreadId: ?*w.DWORD,
    ) callconv(.winapi) ?w.HANDLE;

    extern "kernel32" fn CreateEventW(
        lpEventAttributes: ?*w.SECURITY_ATTRIBUTES,
        bManualReset: w.BOOL,
        bInitialState: w.BOOL,
        lpName: ?w.LPCWSTR,
    ) callconv(.winapi) ?w.HANDLE;

    extern "kernel32" fn SetEvent(hEvent: w.HANDLE) callconv(.winapi) w.BOOL;

    extern "kernel32" fn CreateWaitableTimerW(
        lpTimerAttributes: ?*w.SECURITY_ATTRIBUTES,
        bManualReset: w.BOOL,
        lpTimerName: ?w.LPCWSTR,
    ) callconv(.winapi) ?w.HANDLE;

    extern "kernel32" fn CreateWaitableTimerExW(
        lpTimerAttributes: ?*w.SECURITY_ATTRIBUTES,
        lpTimerName: ?w.LPCWSTR,
        dwFlags: w.DWORD,
        dwDesiredAccess: w.DWORD,
    ) callconv(.winapi) ?w.HANDLE;

    extern "kernel32" fn SetWaitableTimer(
        hTimer: w.HANDLE,
        lpDueTime: *const w.LARGE_INTEGER,
        lPeriod: i32,
        pfnCompletionRoutine: ?*const anyopaque,
        lpArgToCompletionRoutine: ?w.LPVOID,
        fResume: w.BOOL,
    ) callconv(.winapi) w.BOOL;

    extern "kernel32" fn CancelWaitableTimer(hTimer: w.HANDLE) callconv(.winapi) w.BOOL;

    extern "kernel32" fn WaitForSingleObject(hHandle: w.HANDLE, dwMilliseconds: w.DWORD) callconv(.winapi) w.DWORD;

    extern "kernel32" fn WaitForMultipleObjects(
        nCount: w.DWORD,
        lpHandles: [*]const w.HANDLE,
        bWaitAll: w.BOOL,
        dwMilliseconds: w.DWORD,
    ) callconv(.winapi) w.DWORD;

    extern "kernel32" fn CreateToolhelp32Snapshot(dwFlags: w.DWORD, th32ProcessID: w.DWORD) callconv(.winapi) w.HANDLE;
    extern "kernel32" fn Thread32First(hSnapshot: w.HANDLE, lpte: *THREADENTRY32) callconv(.winapi) w.BOOL;
    extern "kernel32" fn Thread32Next(hSnapshot: w.HANDLE, lpte: *THREADENTRY32) callconv(.winapi) w.BOOL;

    extern "kernel32" fn OpenThread(
        dwDesiredAccess: w.DWORD,
        bInheritHandle: w.BOOL,
        dwThreadId: w.DWORD,
    ) callconv(.winapi) ?w.HANDLE;

    extern "kernel32" fn SuspendThread(hThread: w.HANDLE) callconv(.winapi) w.DWORD;
    extern "kernel32" fn ResumeThread(hThread: w.HANDLE) callconv(.winapi) w.DWORD;
    extern "kernel32" fn GetThreadContext(hThread: w.HANDLE, lpContext: *w.CONTEXT) callconv(.winapi) w.BOOL;

    extern "kernel32" fn QueryThreadCycleTime(ThreadHandle: w.HANDLE, CycleTime: *u64) callconv(.winapi) w.BOOL;
    extern "kernel32" fn GetThreadTimes(
        hThread: w.HANDLE,
        lpCreationTime: *w.FILETIME,
        lpExitTime: *w.FILETIME,
        lpKernelTime: *w.FILETIME,
        lpUserTime: *w.FILETIME,
    ) callconv(.winapi) w.BOOL;

    extern "kernel32" fn GetModuleHandleW(lpModuleName: ?w.LPCWSTR) callconv(.winapi) ?w.HMODULE;
    extern "kernel32" fn GetModuleFileNameW(
        hModule: ?w.HMODULE,
        lpFilename: [*]w.WCHAR,
        nSize: w.DWORD,
    ) callconv(.winapi) w.DWORD;

    extern "kernel32" fn K32EnumProcessModules(
        hProcess: w.HANDLE,
        lphModule: [*]w.HMODULE,
        cb: w.DWORD,
        lpcbNeeded: *w.DWORD,
    ) callconv(.winapi) w.BOOL;

    extern "kernel32" fn K32GetModuleInformation(
        hProcess: w.HANDLE,
        hModule: w.HMODULE,
        lpmodinfo: *MODULEINFO,
        cb: w.DWORD,
    ) callconv(.winapi) w.BOOL;

    extern "kernel32" fn K32GetModuleFileNameExW(
        hProcess: w.HANDLE,
        hModule: ?w.HMODULE,
        lpFilename: [*]w.WCHAR,
        nSize: w.DWORD,
    ) callconv(.winapi) w.DWORD;

    extern "kernel32" fn CreateFileW(
        lpFileName: [*:0]const w.WCHAR,
        dwDesiredAccess: w.DWORD,
        dwShareMode: w.DWORD,
        lpSecurityAttributes: ?*w.SECURITY_ATTRIBUTES,
        dwCreationDisposition: w.DWORD,
        dwFlagsAndAttributes: w.DWORD,
        hTemplateFile: ?w.HANDLE,
    ) callconv(.winapi) w.HANDLE;

    extern "kernel32" fn GetFileSizeEx(hFile: w.HANDLE, lpFileSize: *w.LARGE_INTEGER) callconv(.winapi) w.BOOL;

    extern "kernel32" fn ReadFile(
        hFile: w.HANDLE,
        lpBuffer: [*]u8,
        nNumberOfBytesToRead: w.DWORD,
        lpNumberOfBytesRead: ?*w.DWORD,
        lpOverlapped: ?*anyopaque,
    ) callconv(.winapi) w.BOOL;
} else struct {};

/// POSIX `setitimer` binding for macOS and BSDs (`__setitimer50` on NetBSD to match
/// 64-bit `time_t` in `std.c.timeval`).
const posix_timer = if (is_posix_libc_os) struct {
    const ITIMER_PROF: c_int = 2;

    const Itimerval = extern struct {
        it_interval: std.c.timeval,
        it_value: std.c.timeval,
    };

    const setitimer = switch (builtin.os.tag) {
        .netbsd => struct {
            extern "c" fn __setitimer50(which: c_int, value: *const Itimerval, ovalue: ?*Itimerval) c_int;
        }.__setitimer50,
        else => struct {
            extern "c" fn setitimer(which: c_int, value: *const Itimerval, ovalue: ?*Itimerval) c_int;
        }.setitimer,
    };
} else struct {};

// ============================================================================
// Cross-OS Memory Mapping Discovery & Native Binary Symbolization
// ============================================================================

/// Discovers executable memory mappings for the current process across Linux, macOS,
/// Windows, and BSDs. Silently degrades to zero mappings on unsupported platforms or I/O error.
fn populateSelfMappings(builder: *ProfileBuilder) Allocator.Error!void {
    if (builtin.os.tag == .linux) {
        return populateLinuxMappings(builder);
    } else if (builtin.os.tag == .macos) {
        return populateMacosMappings(builder);
    } else if (builtin.os.tag == .windows) {
        return populateWindowsMappings(builder);
    } else if (is_bsd) {
        return populateBsdMappings(builder);
    }
}

/// Discovers executable memory mappings from `/proc/self/maps` on Linux using raw
/// syscalls (no libc, no `std.Io` dependency). Silently no-ops on failure or non-Linux.
fn populateLinuxMappings(builder: *ProfileBuilder) Allocator.Error!void {
    if (builtin.os.tag != .linux) return;

    const linux = std.os.linux;
    const fd_rc = linux.open("/proc/self/maps", .{ .ACCMODE = .RDONLY, .CLOEXEC = true }, 0);
    if (linux.errno(fd_rc) != .SUCCESS) return;
    const fd: linux.fd_t = @intCast(fd_rc);
    defer _ = linux.close(fd);

    var raw: std.ArrayList(u8) = .empty;
    defer raw.deinit(builder.gpa);

    var chunk: [4096]u8 = undefined;
    while (true) {
        const n_rc = linux.read(fd, &chunk, chunk.len);
        const err = linux.errno(n_rc);
        if (err == .INTR) continue;
        if (err != .SUCCESS) break;
        if (n_rc == 0) break;
        try raw.appendSlice(builder.gpa, chunk[0..n_rc]);
        // Guard against absurdly huge proc maps in pathological environments.
        if (raw.items.len >= 4 * 1024 * 1024) break;
    }

    var line_it = std.mem.splitScalar(u8, raw.items, '\n');
    while (line_it.next()) |line| {
        if (line.len == 0) continue;
        // Format: start-end perms offset dev inode pathname
        var tok = std.mem.tokenizeScalar(u8, line, ' ');
        const range = tok.next() orelse continue;
        const perms = tok.next() orelse continue;
        const offset_str = tok.next() orelse continue;
        _ = tok.next() orelse continue; // dev
        _ = tok.next() orelse continue; // inode
        const path = std.mem.trim(u8, tok.rest(), " \t");

        // Only record executable mappings (`r-xp`, `--xp`, etc.).
        if (perms.len < 3 or perms[2] != 'x') continue;

        const dash = std.mem.indexOfScalar(u8, range, '-') orelse continue;
        const start = std.fmt.parseInt(u64, range[0..dash], 16) catch continue;
        const limit = std.fmt.parseInt(u64, range[dash + 1 ..], 16) catch continue;
        const file_off = std.fmt.parseInt(u64, offset_str, 16) catch 0;

        _ = try builder.addMapping(start, limit, file_off, if (path.len > 0) path else "[anon]");
    }
}

/// Discovers executable Mach-O 64 `__TEXT` segments across all loaded dyld images on macOS.
///
/// How: iterates `_dyld_image_count()`, inspects each image's in-memory `mach_header_64`
/// load commands for executable `LC_SEGMENT_64` regions, and applies `_dyld_get_image_vmaddr_slide`.
fn populateMacosMappings(builder: *ProfileBuilder) Allocator.Error!void {
    if (builtin.os.tag != .macos) return;

    const count = std.c._dyld_image_count();
    var idx: u32 = 0;
    while (idx < count) : (idx += 1) {
        const raw_hdr = std.c._dyld_get_image_header(idx) orelse continue;
        const slide_u: u64 = @intCast(std.c._dyld_get_image_vmaddr_slide(idx));
        const name = std.mem.span(std.c._dyld_get_image_name(idx));

        const hdr64: *const std.macho.mach_header_64 = @ptrCast(@alignCast(raw_hdr));
        if (hdr64.magic != std.macho.MH_MAGIC_64) continue;

        const base_ptr: [*]const u8 = @ptrCast(raw_hdr);
        const cmds_start: usize = @sizeOf(std.macho.mach_header_64);
        const cmds_end: usize = cmds_start + @as(usize, hdr64.sizeofcmds);
        var pos: usize = cmds_start;

        var ci: u32 = 0;
        while (ci < hdr64.ncmds) : (ci += 1) {
            if (pos + @sizeOf(std.macho.load_command) > cmds_end) break;
            const lc = std.mem.bytesToValue(
                std.macho.load_command,
                base_ptr[pos .. pos + @sizeOf(std.macho.load_command)],
            );
            if (lc.cmdsize < @sizeOf(std.macho.load_command)) break;
            if (pos + @as(usize, lc.cmdsize) > cmds_end) break;

            if (lc.cmd == .SEGMENT_64 and lc.cmdsize >= @sizeOf(std.macho.segment_command_64)) {
                const seg = std.mem.bytesToValue(
                    std.macho.segment_command_64,
                    base_ptr[pos .. pos + @sizeOf(std.macho.segment_command_64)],
                );
                if ((seg.initprot.EXEC or std.mem.eql(u8, trimFixedName(&seg.segname), "__TEXT")) and seg.vmsize > 0) {
                    const start = seg.vmaddr +% slide_u;
                    const limit = std.math.add(u64, start, seg.vmsize) catch continue;
                    _ = try builder.addMapping(start, limit, seg.fileoff, if (name.len > 0) name else "[macho]");
                }
            }
            pos += @as(usize, lc.cmdsize);
        }
    }
}

/// Discovers loaded executable and DLL module ranges on Windows using `kernel32` PSAPI
/// (`K32EnumProcessModules` / `K32GetModuleInformation` / `K32GetModuleFileNameExW`).
fn populateWindowsMappings(builder: *ProfileBuilder) Allocator.Error!void {
    if (builtin.os.tag != .windows) return;

    const proc = win32.GetCurrentProcess();
    var mods: [512]std.os.windows.HMODULE = undefined;
    var needed: std.os.windows.DWORD = 0;
    if (!win32.K32EnumProcessModules(
        proc,
        &mods,
        @intCast(@sizeOf(@TypeOf(mods))),
        &needed,
    ).toBool()) return;

    const count: usize = @min(@as(usize, needed) / @sizeOf(std.os.windows.HMODULE), mods.len);
    var path_w: [512]std.os.windows.WCHAR = undefined;
    var path_u8: [1536]u8 = undefined;

    for (mods[0..count]) |mod| {
        var info: win32.MODULEINFO = std.mem.zeroes(win32.MODULEINFO);
        if (!win32.K32GetModuleInformation(proc, mod, &info, @sizeOf(win32.MODULEINFO)).toBool()) continue;
        const base = @intFromPtr(info.lpBaseOfDll orelse continue);
        if (info.SizeOfImage == 0) continue;

        const wlen = win32.K32GetModuleFileNameExW(proc, mod, &path_w, path_w.len);
        const name: []const u8 = if (wlen > 0 and wlen < path_w.len) blk: {
            const n = std.unicode.utf16LeToUtf8(&path_u8, path_w[0..wlen]) catch break :blk "[module]";
            break :blk path_u8[0..n];
        } else "[module]";

        const start: u64 = @intCast(base);
        const limit = std.math.add(u64, start, info.SizeOfImage) catch continue;
        _ = try builder.addMapping(start, limit, 0, name);
    }
}

/// Retrieves the current executable's filesystem path on FreeBSD, NetBSD, and DragonFly via
/// `sysctl` (returns empty slice on OpenBSD or failure).
fn getBsdExecutablePath(out_buf: []u8) []const u8 {
    if (!is_bsd or out_buf.len == 0) return "";
    switch (builtin.os.tag) {
        .freebsd, .dragonfly => {
            const mib: [4]c_int = .{ std.c.CTL.KERN, std.c.KERN.PROC, std.c.KERN.PROC_PATHNAME, -1 };
            var out_len: usize = out_buf.len;
            if (std.c.sysctl(&mib, mib.len, out_buf.ptr, &out_len, null, 0) != 0) return "";
            if (out_len == 0 or out_len > out_buf.len) return "";
            const trimmed = if (out_buf[out_len - 1] == 0) out_len - 1 else out_len;
            return out_buf[0..trimmed];
        },
        .netbsd => {
            const mib: [4]c_int = .{ std.c.CTL.KERN, std.c.KERN.PROC_ARGS, -1, std.c.KERN.PROC_PATHNAME };
            var out_len: usize = out_buf.len;
            if (std.c.sysctl(&mib, mib.len, out_buf.ptr, &out_len, null, 0) != 0) return "";
            if (out_len == 0 or out_len > out_buf.len) return "";
            const trimmed = if (out_buf[out_len - 1] == 0) out_len - 1 else out_len;
            return out_buf[0..trimmed];
        },
        else => return "",
    }
}

/// Discovers executable ELF `PT_LOAD` segments on FreeBSD, NetBSD, OpenBSD, and DragonFly
/// using `std.c.dl_iterate_phdr`.
fn populateBsdMappings(builder: *ProfileBuilder) Allocator.Error!void {
    if (!is_bsd) return;

    var exe_buf: [std.fs.max_path_bytes]u8 = undefined;
    const exe_path = getBsdExecutablePath(&exe_buf);

    const Ctx = struct {
        builder: *ProfileBuilder,
        exe_path: []const u8,
        err: ?Allocator.Error = null,
    };
    var ctx: Ctx = .{
        .builder = builder,
        .exe_path = exe_path,
    };

    const cb = struct {
        fn visit(info: *std.c.dl_phdr_info, _: usize, data: ?*anyopaque) callconv(.c) c_int {
            const c: *Ctx = @ptrCast(@alignCast(data orelse return 0));
            const raw_name: []const u8 = if (info.name) |n| std.mem.span(n) else "";
            const name: []const u8 = if (raw_name.len > 0)
                raw_name
            else if (c.exe_path.len > 0)
                c.exe_path
            else
                "[exe]";

            const phdrs = info.phdr[0..info.phnum];
            for (phdrs) |ph| {
                if (ph.type != .LOAD or !ph.flags.X or ph.memsz == 0) continue;
                const start: u64 = @as(u64, info.addr) +% @as(u64, ph.vaddr);
                const limit = std.math.add(u64, start, ph.memsz) catch continue;
                _ = c.builder.addMapping(start, limit, ph.offset, name) catch |e| {
                    c.err = e;
                    return 1;
                };
            }
            return 0;
        }
    }.visit;

    _ = std.c.dl_iterate_phdr(cb, &ctx);
    if (ctx.err) |e| return e;
}

/// Finds the `Mapping.id` whose `[memory_start, memory_limit)` contains `addr`, or `0`.
fn findMappingId(mappings: []const Mapping, addr: u64) u64 {
    for (mappings) |m| {
        if (addr >= m.memory_start and addr < m.memory_limit) return m.id;
    }
    return 0;
}

/// Trims trailing NUL padding from a fixed-width section or symbol name field.
fn trimFixedName(raw: []const u8) []const u8 {
    const end = std.mem.indexOfScalar(u8, raw, 0) orelse raw.len;
    return raw[0..end];
}

/// Half-open byte range `[start, end)` validated against a binary buffer's length.
pub const ElfRange = struct {
    start: usize,
    end: usize,
};

/// Overflow-checked byte range validation for a binary table (`offset + count * entsize <= data_len`).
///
/// Why: corrupt or adversarial binary headers can supply `u64` offsets, entry counts, or entry sizes
/// whose sum or product wraps around 64-bit arithmetic; using checked `std.math.mul`/`add`
/// guarantees every subsequent slice into `data` is in bounds without panic or wraparound.
pub fn checkedElfTableRange(offset: u64, count: u64, entsize: u64, data_len: usize) ?ElfRange {
    const total_bytes = std.math.mul(u64, count, entsize) catch return null;
    const end_u64 = std.math.add(u64, offset, total_bytes) catch return null;
    if (end_u64 > data_len) return null;
    return .{
        .start = @intCast(offset),
        .end = @intCast(end_u64),
    };
}

/// Computes the PIE relocation load bias for an executable `PT_LOAD` segment `(ph_vaddr, ph_offset)`
/// by finding the mapping in `builder` whose path matches `exe_path` and whose mapped file range
/// `[m.file_offset, m.file_offset + (m.memory_limit - m.memory_start))` covers `ph_offset`.
///
/// How: for any byte at file offset `ph_offset`, its runtime address is
/// `m.memory_start + (ph_offset - m.file_offset)`, while its link-time virtual address is
/// `ph_vaddr`; subtracting gives `load_bias = (m.memory_start -% m.file_offset) -% (ph_vaddr -% ph_offset)`.
pub fn computePieLoadBias(
    builder: *const ProfileBuilder,
    exe_path: []const u8,
    ph_vaddr: u64,
    ph_offset: u64,
) ?u64 {
    if (exe_path.len == 0) return null;
    for (builder.mappings.items) |m| {
        if (!std.mem.eql(u8, builder.string(m.filename), exe_path)) continue;
        if (m.memory_limit <= m.memory_start) continue;
        const map_len = m.memory_limit - m.memory_start;
        const map_file_end = std.math.add(u64, m.file_offset, map_len) catch continue;
        if (ph_offset >= m.file_offset and ph_offset < map_file_end) {
            return (m.memory_start -% m.file_offset) -% (ph_vaddr -% ph_offset);
        }
    }
    return null;
}

/// A resolved function symbol covering runtime virtual address range `[start, end)`.
/// `name` borrows directly from the backing binary buffer passed to `parse*Symbols`.
pub const SymbolEntry = struct {
    start: u64,
    end: u64,
    name: []const u8,
};

/// Binary-searches a `start`-sorted slice of `SymbolEntry` in O(log N) for the symbol
/// whose half-open runtime address range `[start, end)` contains `addr`, or returns `null`.
pub fn lookupSymbol(syms: []const SymbolEntry, addr: u64) ?[]const u8 {
    if (syms.len == 0) return null;
    var lo: usize = 0;
    var hi: usize = syms.len;
    while (lo < hi) {
        const mid = lo + (hi - lo) / 2;
        if (syms[mid].start <= addr) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    if (lo == 0) return null;
    const cand = syms[lo - 1];
    if (addr >= cand.start and addr < cand.end) return cand.name;
    return null;
}

/// Sorts `syms` ascending by `start` and synthesizes half-open `[start, end)` ranges from
/// neighboring symbol addresses for container formats (Mach-O, PE/COFF) that omit per-symbol
/// byte sizes.
///
/// How: symbols sharing the same `start` address (aliases) all inherit the next strictly
/// greater `start` address so `lookupSymbol` never observes an empty `[start, start)` range.
/// Ranges are clamped to `region_end` (when `region_end > start`) or a bounded `64 KiB` tail
/// so addresses past the end of code sections are never falsely attributed to the last symbol.
fn finalizeNeighborSymbolRanges(syms: []SymbolEntry, region_end: u64) void {
    std.mem.sortUnstable(SymbolEntry, syms, {}, struct {
        fn lessThan(_: void, a: SymbolEntry, b: SymbolEntry) bool {
            return a.start < b.start;
        }
    }.lessThan);

    var i: usize = 0;
    while (i < syms.len) {
        const cur_start = syms[i].start;
        var j = i + 1;
        while (j < syms.len and syms[j].start == cur_start) : (j += 1) {}

        const raw_end: u64 = if (j < syms.len)
            syms[j].start
        else if (region_end > cur_start)
            region_end
        else
            cur_start +| 0x10000;

        const clamped_end: u64 = if (region_end > cur_start and raw_end > region_end)
            region_end
        else
            raw_end;

        var k = i;
        while (k < j) : (k += 1) {
            syms[k].end = clamped_end;
        }
        i = j;
    }
}

/// Pure, OS-independent ELF64 symbol parser extracting sorted `STT_FUNC` entries from
/// `.symtab`/`.strtab` (falling back to `.dynsym`/`.dynstr` when stripped) with `load_bias`
/// applied to every symbol address.
///
/// All offsets, counts, and strides are overflow-checked via `checkedElfTableRange` so
/// truncated or adversarial ELF files return cleanly with zero panics.
pub fn parseElf64Symbols(
    gpa: Allocator,
    elf_bytes: []const u8,
    load_bias: u64,
    out_syms: *std.ArrayList(SymbolEntry),
) Allocator.Error!void {
    if (elf_bytes.len < @sizeOf(std.elf.Elf64.Ehdr)) return;
    const ehdr = std.mem.bytesToValue(std.elf.Elf64.Ehdr, elf_bytes[0..@sizeOf(std.elf.Elf64.Ehdr)]);
    if (!std.mem.eql(u8, &ehdr.ident.magic, std.elf.MAGIC)) return;
    if (ehdr.ident.class != .@"64" or ehdr.ident.data != .@"2LSB") return;
    if (ehdr.shoff == 0 or ehdr.shnum == 0 or ehdr.shentsize < @sizeOf(std.elf.Elf64.Shdr)) return;

    const sh_range = checkedElfTableRange(ehdr.shoff, ehdr.shnum, ehdr.shentsize, elf_bytes.len) orelse return;
    const shentsize: usize = ehdr.shentsize;

    const table_types = [_]std.elf.SHT{ .SYMTAB, .DYNSYM };
    for (table_types) |wanted_type| {
        const before_len = out_syms.items.len;
        var si: usize = 0;
        while (si < ehdr.shnum) : (si += 1) {
            const soff = sh_range.start + si * shentsize;
            const sh = std.mem.bytesToValue(std.elf.Elf64.Shdr, elf_bytes[soff .. soff + @sizeOf(std.elf.Elf64.Shdr)]);
            if (sh.type != wanted_type or sh.entsize < @sizeOf(std.elf.Elf64.Sym)) continue;
            if (sh.link >= ehdr.shnum) continue;
            const sym_range = checkedElfTableRange(sh.offset, 1, sh.size, elf_bytes.len) orelse continue;

            const str_soff = sh_range.start + @as(usize, @intCast(sh.link)) * shentsize;
            const str_sh = std.mem.bytesToValue(std.elf.Elf64.Shdr, elf_bytes[str_soff .. str_soff + @sizeOf(std.elf.Elf64.Shdr)]);
            const str_range = checkedElfTableRange(str_sh.offset, 1, str_sh.size, elf_bytes.len) orelse continue;
            const strtab = elf_bytes[str_range.start..str_range.end];

            const sym_entsize = std.math.cast(usize, sh.entsize) orelse continue;
            if (sym_entsize > sym_range.end - sym_range.start) continue;
            const count: usize = (sym_range.end - sym_range.start) / sym_entsize;
            var ei: usize = 0;
            while (ei < count) : (ei += 1) {
                const eoff = sym_range.start + ei * sym_entsize;
                const sym = std.mem.bytesToValue(std.elf.Elf64.Sym, elf_bytes[eoff .. eoff + @sizeOf(std.elf.Elf64.Sym)]);
                if (sym.info.type != .FUNC or sym.value == 0 or sym.size == 0) continue;
                if (sym.name >= strtab.len) continue;
                const name_z = std.mem.sliceTo(strtab[sym.name..], 0);
                if (name_z.len == 0) continue;
                const start = sym.value +% load_bias;
                const end = std.math.add(u64, start, sym.size) catch continue;
                try out_syms.append(gpa, .{
                    .start = start,
                    .end = end,
                    .name = name_z,
                });
            }
            break;
        }
        if (out_syms.items.len > before_len) break;
    }

    std.mem.sortUnstable(SymbolEntry, out_syms.items, {}, struct {
        fn lessThan(_: void, a: SymbolEntry, b: SymbolEntry) bool {
            return a.start < b.start;
        }
    }.lessThan);
}

/// Pure, OS-independent Mach-O 64-bit symbol parser extracting sorted section symbols from
/// `LC_SYMTAB` (`nlist_64`), handling both thin `MH_MAGIC_64` and universal (fat) binaries.
///
/// How:
/// - Rejects `N_STAB` debug records and undefined symbols (`(n_type & N_TYPE) != N_SECT`).
/// - Strips a single leading `'_'` (Darwin C/Zig/Zest ABI symbol prefix) for clean display.
/// - Applies signed ASLR `vmaddr_slide` to every `n_value` and clamps neighbor-synthesized
///   symbol ranges to the slid `__TEXT` segment limit.
pub fn parseMachO64Symbols(
    gpa: Allocator,
    macho_bytes: []const u8,
    vmaddr_slide: i64,
    out_syms: *std.ArrayList(SymbolEntry),
) Allocator.Error!void {
    if (macho_bytes.len < 4) return;
    var data = macho_bytes;

    // Unwrap universal (fat) Mach-O archives by selecting the matching 64-bit slice.
    const magic_be = std.mem.readInt(u32, data[0..4], .big);
    if (magic_be == std.macho.FAT_MAGIC) {
        if (data.len < @sizeOf(std.macho.fat_header)) return;
        const nfat = std.mem.readInt(u32, data[4..8], .big);
        const capped = @min(nfat, 64);
        const arch_range = checkedElfTableRange(@sizeOf(std.macho.fat_header), capped, @sizeOf(std.macho.fat_arch), data.len) orelse return;
        const want_cpu: i32 = switch (builtin.cpu.arch) {
            .aarch64 => std.macho.CPU_TYPE_ARM64,
            .x86_64 => std.macho.CPU_TYPE_X86_64,
            else => std.macho.CPU_TYPE_ARM64,
        };
        var picked: ?[]const u8 = null;
        var first_64: ?[]const u8 = null;
        var ai: usize = 0;
        while (ai < capped) : (ai += 1) {
            const aoff = arch_range.start + ai * @sizeOf(std.macho.fat_arch);
            const cputype = std.mem.readInt(i32, data[aoff..][0..4], .big);
            const slice_off = std.mem.readInt(u32, data[aoff + 8 ..][0..4], .big);
            const slice_size = std.mem.readInt(u32, data[aoff + 12 ..][0..4], .big);
            const srange = checkedElfTableRange(slice_off, 1, slice_size, data.len) orelse continue;
            const candidate = data[srange.start..srange.end];
            if (cputype == want_cpu) {
                picked = candidate;
                break;
            }
            if (first_64 == null and (cputype == std.macho.CPU_TYPE_ARM64 or cputype == std.macho.CPU_TYPE_X86_64)) {
                first_64 = candidate;
            }
        }
        data = picked orelse first_64 orelse return;
    }

    if (data.len < @sizeOf(std.macho.mach_header_64)) return;
    const hdr = std.mem.bytesToValue(std.macho.mach_header_64, data[0..@sizeOf(std.macho.mach_header_64)]);
    if (hdr.magic != std.macho.MH_MAGIC_64) return;

    const cmds_start: usize = @sizeOf(std.macho.mach_header_64);
    const cmds_range = checkedElfTableRange(cmds_start, 1, hdr.sizeofcmds, data.len) orelse return;

    var text_start_unslid: u64 = 0;
    var text_end_unslid: u64 = 0;
    var has_named_text: bool = false;
    var symtab_opt: ?std.macho.symtab_command = null;
    var pos: usize = cmds_range.start;

    var ci: u32 = 0;
    while (ci < hdr.ncmds) : (ci += 1) {
        if (pos + @sizeOf(std.macho.load_command) > cmds_range.end) break;
        const lc = std.mem.bytesToValue(
            std.macho.load_command,
            data[pos .. pos + @sizeOf(std.macho.load_command)],
        );
        if (lc.cmdsize < @sizeOf(std.macho.load_command)) break;
        const next_pos = std.math.add(usize, pos, lc.cmdsize) catch break;
        if (next_pos > cmds_range.end) break;

        if (lc.cmd == .SEGMENT_64 and lc.cmdsize >= @sizeOf(std.macho.segment_command_64)) {
            const seg = std.mem.bytesToValue(
                std.macho.segment_command_64,
                data[pos .. pos + @sizeOf(std.macho.segment_command_64)],
            );
            const is_named_text = std.mem.eql(u8, trimFixedName(&seg.segname), "__TEXT");
            if (is_named_text or (!has_named_text and seg.initprot.EXEC and text_end_unslid == 0)) {
                if (std.math.add(u64, seg.vmaddr, seg.vmsize)) |seg_end| {
                    if (seg_end > seg.vmaddr) {
                        text_start_unslid = seg.vmaddr;
                        text_end_unslid = seg_end;
                        if (is_named_text) has_named_text = true;
                    }
                } else |_| {}
            }
        } else if (lc.cmd == .SYMTAB and lc.cmdsize >= @sizeOf(std.macho.symtab_command)) {
            symtab_opt = std.mem.bytesToValue(
                std.macho.symtab_command,
                data[pos .. pos + @sizeOf(std.macho.symtab_command)],
            );
        }

        pos = next_pos;
    }

    const symtab = symtab_opt orelse return;
    if (symtab.nsyms == 0 or symtab.nsyms > 4 * 1024 * 1024) return;
    const sym_range = checkedElfTableRange(symtab.symoff, symtab.nsyms, @sizeOf(std.macho.nlist_64), data.len) orelse return;
    const str_range = checkedElfTableRange(symtab.stroff, 1, symtab.strsize, data.len) orelse return;
    const strtab = data[str_range.start..str_range.end];
    const slide_u: u64 = @bitCast(vmaddr_slide);
    const before_len = out_syms.items.len;

    var i: usize = 0;
    while (i < symtab.nsyms) : (i += 1) {
        const eoff = sym_range.start + i * @sizeOf(std.macho.nlist_64);
        const nl = std.mem.bytesToValue(std.macho.nlist_64, data[eoff .. eoff + @sizeOf(std.macho.nlist_64)]);
        const n_type_raw: u8 = @bitCast(nl.n_type);
        if ((n_type_raw & std.macho.N_STAB) != 0) continue;
        if ((n_type_raw & std.macho.N_TYPE) != std.macho.N_SECT) continue;
        if (nl.n_value == 0 or nl.n_strx >= strtab.len) continue;
        // Restrict to executable text range when present so __DATA globals never pollute code symbols.
        if (text_end_unslid > text_start_unslid) {
            if (nl.n_value < text_start_unslid or nl.n_value >= text_end_unslid) continue;
        }

        const raw_name = std.mem.sliceTo(strtab[nl.n_strx..], 0);
        if (raw_name.len == 0) continue;
        const clean_name = if (raw_name.len > 1 and raw_name[0] == '_') raw_name[1..] else raw_name;

        try out_syms.append(gpa, .{
            .start = nl.n_value +% slide_u,
            .end = 0,
            .name = clean_name,
        });
    }

    const region_end = if (text_end_unslid > text_start_unslid) text_end_unslid +% slide_u else 0;
    finalizeNeighborSymbolRanges(out_syms.items[before_len..], region_end);
    if (before_len > 0) {
        std.mem.sortUnstable(SymbolEntry, out_syms.items, {}, struct {
            fn lessThan(_: void, a: SymbolEntry, b: SymbolEntry) bool {
                return a.start < b.start;
            }
        }.lessThan);
    }
}

/// Pure, OS-independent PE32 / PE32+ symbol parser supporting both the COFF symbol table
/// (MinGW/Zig/Zest unstripped binaries, inline 8-byte names + COFF string table) and the
/// PE Export Directory fallback (stripped / MSVC binaries and DLLs).
///
/// When `runtime_image_base != 0`, symbol addresses are relocated to `runtime_image_base + rva`
/// (accounting for Windows ASLR); otherwise the PE optional header's preferred `ImageBase` is used.
pub fn parsePeCoffSymbols(
    gpa: Allocator,
    pe_bytes: []const u8,
    runtime_image_base: u64,
    out_syms: *std.ArrayList(SymbolEntry),
) Allocator.Error!void {
    if (pe_bytes.len < 64) return;
    if (pe_bytes[0] != 'M' or pe_bytes[1] != 'Z') return;

    const pe_off = std.mem.readInt(u32, pe_bytes[0x3c..0x40], .little);
    const sig_range = checkedElfTableRange(pe_off, 1, 4 + @sizeOf(std.coff.Header), pe_bytes.len) orelse return;
    if (!std.mem.eql(u8, pe_bytes[sig_range.start..][0..4], "PE\x00\x00")) return;

    const coff_off = sig_range.start + 4;
    const coff_hdr = std.mem.bytesToValue(std.coff.Header, pe_bytes[coff_off .. coff_off + @sizeOf(std.coff.Header)]);
    const opt_off = coff_off + @sizeOf(std.coff.Header);
    const opt_range = checkedElfTableRange(opt_off, 1, coff_hdr.size_of_optional_header, pe_bytes.len) orelse return;
    if (coff_hdr.size_of_optional_header < 68) return;

    const opt_magic = std.mem.readInt(u16, pe_bytes[opt_range.start..][0..2], .little);
    var preferred_base: u64 = 0;
    var size_of_image: u32 = 0;
    var export_rva: u32 = 0;
    var export_size: u32 = 0;

    if (opt_magic == 0x20b) {
        // PE32+ (64-bit)
        if (coff_hdr.size_of_optional_header < 112) return;
        preferred_base = std.mem.readInt(u64, pe_bytes[opt_range.start + 24 ..][0..8], .little);
        size_of_image = std.mem.readInt(u32, pe_bytes[opt_range.start + 56 ..][0..4], .little);
        const num_rva = std.mem.readInt(u32, pe_bytes[opt_range.start + 108 ..][0..4], .little);
        if (num_rva >= 1 and coff_hdr.size_of_optional_header >= 120) {
            export_rva = std.mem.readInt(u32, pe_bytes[opt_range.start + 112 ..][0..4], .little);
            export_size = std.mem.readInt(u32, pe_bytes[opt_range.start + 116 ..][0..4], .little);
        }
    } else if (opt_magic == 0x10b) {
        // PE32 (32-bit)
        if (coff_hdr.size_of_optional_header < 96) return;
        preferred_base = std.mem.readInt(u32, pe_bytes[opt_range.start + 28 ..][0..4], .little);
        size_of_image = std.mem.readInt(u32, pe_bytes[opt_range.start + 56 ..][0..4], .little);
        const num_rva = std.mem.readInt(u32, pe_bytes[opt_range.start + 92 ..][0..4], .little);
        if (num_rva >= 1 and coff_hdr.size_of_optional_header >= 104) {
            export_rva = std.mem.readInt(u32, pe_bytes[opt_range.start + 96 ..][0..4], .little);
            export_size = std.mem.readInt(u32, pe_bytes[opt_range.start + 100 ..][0..4], .little);
        }
    } else {
        return;
    }

    const image_base = if (runtime_image_base != 0) runtime_image_base else preferred_base;
    const sec_range = checkedElfTableRange(opt_range.end, coff_hdr.number_of_sections, 40, pe_bytes.len) orelse return;
    const num_secs: usize = coff_hdr.number_of_sections;
    const before_len = out_syms.items.len;

    // 1. Primary source: COFF symbol table (present in unstripped GNU/Clang/Zig PE binaries).
    if (coff_hdr.pointer_to_symbol_table != 0 and coff_hdr.number_of_symbols != 0 and
        coff_hdr.number_of_symbols <= 4 * 1024 * 1024)
    {
        if (checkedElfTableRange(coff_hdr.pointer_to_symbol_table, coff_hdr.number_of_symbols, 18, pe_bytes.len)) |sym_range| {
            const strtab: []const u8 = blk: {
                if (sym_range.end + 4 > pe_bytes.len) break :blk &.{};
                const st_len = std.mem.readInt(u32, pe_bytes[sym_range.end..][0..4], .little);
                if (st_len < 4) break :blk &.{};
                const st_range = checkedElfTableRange(sym_range.end, 1, st_len, pe_bytes.len) orelse break :blk &.{};
                break :blk pe_bytes[st_range.start..st_range.end];
            };

            var idx: usize = 0;
            while (idx < coff_hdr.number_of_symbols) {
                const eoff = sym_range.start + idx * 18;
                const name_raw = pe_bytes[eoff..][0..8];
                const sym_val = std.mem.readInt(u32, pe_bytes[eoff + 8 ..][0..4], .little);
                const sec_num = std.mem.readInt(i16, pe_bytes[eoff + 12 ..][0..2], .little);
                const sym_type = std.mem.readInt(u16, pe_bytes[eoff + 14 ..][0..2], .little);
                const storage_class = pe_bytes[eoff + 16];
                const num_aux = pe_bytes[eoff + 17];
                idx += 1 + @as(usize, num_aux);

                // Skip section definition records (STATIC with aux records) and non-section symbols.
                if (sec_num < 1 or sec_num > num_secs) continue;
                if (storage_class != 2 and storage_class != 3) continue;
                if (storage_class == 3 and num_aux > 0) continue;

                const sec_off = sec_range.start + @as(usize, @intCast(sec_num - 1)) * 40;
                const sec_rva = std.mem.readInt(u32, pe_bytes[sec_off + 12 ..][0..4], .little);
                const sec_chars = std.mem.readInt(u32, pe_bytes[sec_off + 36 ..][0..4], .little);
                const is_exec_sec = (sec_chars & 0x2000_0000) != 0;
                const is_func_type = sym_type == 0x20;
                if (!is_func_type and !is_exec_sec) continue;

                const name: []const u8 = if (std.mem.eql(u8, name_raw[0..4], "\x00\x00\x00\x00")) blk: {
                    const str_off = std.mem.readInt(u32, name_raw[4..8], .little);
                    if (str_off < 4 or str_off >= strtab.len) continue;
                    break :blk std.mem.sliceTo(strtab[str_off..], 0);
                } else trimFixedName(name_raw);

                if (name.len == 0) continue;
                if (storage_class == 3 and name[0] == '.') continue;

                const rva = std.math.add(u64, sec_rva, sym_val) catch continue;
                try out_syms.append(gpa, .{
                    .start = image_base +% rva,
                    .end = 0,
                    .name = name,
                });
            }
        }
    }

    // 2. Fallback source: PE Export Directory (for stripped / MSVC executables and DLLs).
    if (out_syms.items.len == before_len and export_rva != 0 and export_size >= @sizeOf(std.coff.ExportDirectoryTable)) {
        const peRvaToFileOffset = struct {
            fn resolve(bytes: []const u8, srange: ElfRange, count: usize, rva: u32) ?usize {
                var si: usize = 0;
                while (si < count) : (si += 1) {
                    const soff = srange.start + si * 40;
                    const vsize = std.mem.readInt(u32, bytes[soff + 8 ..][0..4], .little);
                    const vaddr = std.mem.readInt(u32, bytes[soff + 12 ..][0..4], .little);
                    const raw_size = std.mem.readInt(u32, bytes[soff + 16 ..][0..4], .little);
                    const raw_ptr = std.mem.readInt(u32, bytes[soff + 20 ..][0..4], .little);
                    const span = @max(vsize, raw_size);
                    if (rva < vaddr) continue;
                    const delta = rva - vaddr;
                    if (delta >= span or delta >= raw_size) continue;
                    const foff = std.math.add(u64, raw_ptr, delta) catch return null;
                    if (foff >= bytes.len) return null;
                    return @intCast(foff);
                }
                return null;
            }
        }.resolve;

        if (peRvaToFileOffset(pe_bytes, sec_range, num_secs, export_rva)) |edt_off| {
            if (checkedElfTableRange(edt_off, 1, @sizeOf(std.coff.ExportDirectoryTable), pe_bytes.len)) |edt_range| {
                const edt = std.mem.bytesToValue(
                    std.coff.ExportDirectoryTable,
                    pe_bytes[edt_range.start..edt_range.end],
                );
                const exp_end = std.math.add(u64, export_rva, export_size) catch 0;
                if (edt.number_of_names > 0 and edt.number_of_names <= 1_048_576 and edt.number_of_entries > 0) {
                    const eat_off = peRvaToFileOffset(pe_bytes, sec_range, num_secs, edt.export_address_table_rva);
                    const npt_off = peRvaToFileOffset(pe_bytes, sec_range, num_secs, edt.name_pointer_table_rva);
                    const ord_off = peRvaToFileOffset(pe_bytes, sec_range, num_secs, edt.ordinal_table_rva);
                    if (eat_off != null and npt_off != null and ord_off != null) {
                        const eat_range = checkedElfTableRange(eat_off.?, edt.number_of_entries, 4, pe_bytes.len);
                        const npt_range = checkedElfTableRange(npt_off.?, edt.number_of_names, 4, pe_bytes.len);
                        const ord_range = checkedElfTableRange(ord_off.?, edt.number_of_names, 2, pe_bytes.len);
                        if (eat_range != null and npt_range != null and ord_range != null) {
                            var k: usize = 0;
                            while (k < edt.number_of_names) : (k += 1) {
                                const name_rva = std.mem.readInt(u32, pe_bytes[npt_range.?.start + k * 4 ..][0..4], .little);
                                const ord = std.mem.readInt(u16, pe_bytes[ord_range.?.start + k * 2 ..][0..2], .little);
                                if (ord >= edt.number_of_entries) continue;
                                const func_rva = std.mem.readInt(u32, pe_bytes[eat_range.?.start + @as(usize, ord) * 4 ..][0..4], .little);
                                if (func_rva == 0) continue;
                                // Skip forwarded exports (RVA points inside the Export Directory).
                                if (func_rva >= export_rva and func_rva < exp_end) continue;

                                const name_off = peRvaToFileOffset(pe_bytes, sec_range, num_secs, name_rva) orelse continue;
                                const name = std.mem.sliceTo(pe_bytes[name_off..], 0);
                                if (name.len == 0) continue;

                                try out_syms.append(gpa, .{
                                    .start = image_base +% func_rva,
                                    .end = 0,
                                    .name = name,
                                });
                            }
                        }
                    }
                }
            }
        }
    }

    const region_end: u64 = if (size_of_image > 0) (std.math.add(u64, image_base, size_of_image) catch 0) else 0;
    finalizeNeighborSymbolRanges(out_syms.items[before_len..], region_end);
    if (before_len > 0) {
        std.mem.sortUnstable(SymbolEntry, out_syms.items, {}, struct {
            fn lessThan(_: void, a: SymbolEntry, b: SymbolEntry) bool {
                return a.start < b.start;
            }
        }.lessThan);
    }
}

/// Owned file allocation paired with the exact byte count populated by `readPosixFileAlloc`.
/// Preserving the original `buf` slice guarantees `gpa.free(buf)` passes the exact allocation
/// size even when a short read populates fewer bytes than `lseek(SEEK_END)` reported.
const PosixFileBytes = struct {
    buf: []u8,
    len: usize,
};

/// Reads up to `max_bytes` from a filesystem path via `std.c` (`open`/`lseek`/`read`/`close`)
/// on macOS and BSDs, retrying on `EINTR` and returning the exact populated length alongside
/// the backing allocation so short reads never expose uninitialized tail bytes.
fn readPosixFileAlloc(gpa: Allocator, path_z: [*:0]const u8, max_bytes: usize) ?PosixFileBytes {
    if (!is_posix_libc_os) return null;

    const fd = std.c.open(path_z, .{ .ACCMODE = .RDONLY, .CLOEXEC = true });
    if (fd < 0) return null;
    defer _ = std.c.close(fd);

    const end_off = std.c.lseek(fd, 0, std.c.SEEK.END);
    if (end_off <= 0 or end_off > max_bytes) return null;
    if (std.c.lseek(fd, 0, std.c.SEEK.SET) < 0) return null;
    const file_len: usize = @intCast(end_off);

    const buf = gpa.alloc(u8, file_len) catch return null;
    var total: usize = 0;
    while (total < file_len) {
        const n = std.c.read(fd, buf.ptr + total, file_len - total);
        if (n < 0) {
            if (std.c.errno(n) == .INTR) continue;
            gpa.free(buf);
            return null;
        }
        if (n == 0) break;
        total += @intCast(n);
    }
    return .{ .buf = buf, .len = total };
}

/// Resolves unique PCs into deduplicated `Location` and `Function` records inside `builder`.
///
/// Reads the current process's executable binary once into a sorted flat `SymbolEntry` table
/// (ELF64 on Linux/BSDs, Mach-O 64 on macOS, PE/COFF + Exports on Windows) and binary-searches
/// addresses in O(log N) time.
///
/// Why not `std.debug.SelfInfo.getSymbols`: `SelfInfo` acquires global debug-info locks that can
/// self-deadlock under Debug `SafeAllocator` and parses full DWARF (~100x slower). Direct table
/// parsing is lock-free, works in Debug/ReleaseSafe/ReleaseFast, and gracefully falls back to
/// `"0x<hex>"` when the binary is stripped or unreadable.
const Symbolizer = struct {
    const max_exe_bytes: usize = 256 * 1024 * 1024;

    gpa: Allocator,
    builder: *ProfileBuilder,
    symbolize: bool,
    addr_to_loc: std.AutoHashMapUnmanaged(usize, u64) = .empty,
    fn_key_to_id: std.AutoHashMapUnmanaged(u64, u64) = .empty,
    exe_bytes: ?[]u8 = null,
    syms: std.ArrayList(SymbolEntry) = .empty,
    load_bias: u64 = 0,
    loaded_syms: bool = false,

    fn init(gpa: Allocator, builder: *ProfileBuilder, symbolize: bool) Symbolizer {
        return .{
            .gpa = gpa,
            .builder = builder,
            .symbolize = symbolize,
        };
    }

    fn deinit(self: *Symbolizer) void {
        self.addr_to_loc.deinit(self.gpa);
        self.fn_key_to_id.deinit(self.gpa);
        self.syms.deinit(self.gpa);
        if (self.exe_bytes) |buf| self.gpa.free(buf);
    }

    /// Lazily loads the current executable's symbol table once using the native OS backend.
    /// Any I/O error, stripped binary, or corrupt/truncated table degrades cleanly to hex PCs.
    fn loadSelfSymbols(self: *Symbolizer) void {
        if (self.loaded_syms) return;
        self.loaded_syms = true;
        if (!self.symbolize) return;

        if (builtin.os.tag == .linux) {
            self.loadLinuxSelfElf();
        } else if (builtin.os.tag == .macos) {
            self.loadMacosSelfMachO();
        } else if (builtin.os.tag == .windows) {
            self.loadWindowsSelfPe();
        } else if (is_bsd) {
            self.loadBsdSelfElf();
        }
    }

    /// Computes ELF64 PIE `load_bias` by matching the first executable `PT_LOAD` segment in
    /// `data` against `self.builder.mappings` for `exe_path`.
    fn computeElfPieBias(self: *const Symbolizer, data: []const u8, exe_path: []const u8) u64 {
        if (data.len < @sizeOf(std.elf.Elf64.Ehdr)) return 0;
        const ehdr = std.mem.bytesToValue(std.elf.Elf64.Ehdr, data[0..@sizeOf(std.elf.Elf64.Ehdr)]);
        if (!std.mem.eql(u8, &ehdr.ident.magic, std.elf.MAGIC)) return 0;
        if (ehdr.type != .DYN or ehdr.phentsize < @sizeOf(std.elf.Elf64.Phdr)) return 0;
        const ph_range = checkedElfTableRange(ehdr.phoff, ehdr.phnum, ehdr.phentsize, data.len) orelse return 0;

        const phentsize: usize = ehdr.phentsize;
        var pi: usize = 0;
        while (pi < ehdr.phnum) : (pi += 1) {
            const poff = ph_range.start + pi * phentsize;
            const ph = std.mem.bytesToValue(std.elf.Elf64.Phdr, data[poff .. poff + @sizeOf(std.elf.Elf64.Phdr)]);
            if (ph.type == .LOAD and ph.flags.X) {
                return computePieLoadBias(self.builder, exe_path, ph.vaddr, ph.offset) orelse 0;
            }
        }
        return 0;
    }

    /// Linux backend: reads `/proc/self/exe` via raw syscalls and parses ELF64 `.symtab`/`.dynsym`.
    fn loadLinuxSelfElf(self: *Symbolizer) void {
        if (builtin.os.tag != .linux) return;

        const linux = std.os.linux;
        var exe_path_buf: [std.fs.max_path_bytes]u8 = undefined;
        const rl_rc = linux.readlink("/proc/self/exe", &exe_path_buf, exe_path_buf.len);
        const exe_path: []const u8 = if (linux.errno(rl_rc) == .SUCCESS and rl_rc <= exe_path_buf.len)
            exe_path_buf[0..rl_rc]
        else
            "";

        const fd_rc = linux.open("/proc/self/exe", .{ .ACCMODE = .RDONLY, .CLOEXEC = true }, 0);
        if (linux.errno(fd_rc) != .SUCCESS) return;
        const fd: i32 = @intCast(fd_rc);
        defer _ = linux.close(fd);

        const end_rc = linux.lseek(fd, 0, linux.SEEK.END);
        if (linux.errno(end_rc) != .SUCCESS) return;
        const size_i64: i64 = @bitCast(end_rc);
        if (size_i64 <= 0 or size_i64 > max_exe_bytes) return;
        if (linux.errno(linux.lseek(fd, 0, linux.SEEK.SET)) != .SUCCESS) return;
        const file_len: usize = @intCast(size_i64);

        const buf = self.gpa.alloc(u8, file_len) catch return;
        var total: usize = 0;
        while (total < file_len) {
            const n_rc = linux.read(fd, buf.ptr + total, file_len - total);
            const err = linux.errno(n_rc);
            if (err == .INTR) continue;
            if (err != .SUCCESS) {
                self.gpa.free(buf);
                return;
            }
            if (n_rc == 0) break;
            total += n_rc;
        }
        self.exe_bytes = buf;
        const data = buf[0..total];
        self.load_bias = self.computeElfPieBias(data, exe_path);
        parseElf64Symbols(self.gpa, data, self.load_bias, &self.syms) catch return;
    }

    /// macOS backend: reads the main executable from `_NSGetExecutablePath` and parses Mach-O 64
    /// `LC_SYMTAB` with `_dyld_get_image_vmaddr_slide(0)`.
    fn loadMacosSelfMachO(self: *Symbolizer) void {
        if (builtin.os.tag != .macos) return;

        var path_buf: [std.fs.max_path_bytes + 1]u8 = undefined;
        var path_len: u32 = @intCast(path_buf.len - 1);
        if (std.c._NSGetExecutablePath(&path_buf, &path_len) != 0) return;
        path_buf[path_buf.len - 1] = 0;

        const res = readPosixFileAlloc(self.gpa, @ptrCast(&path_buf), max_exe_bytes) orelse return;
        self.exe_bytes = res.buf;

        const slide: i64 = if (std.c._dyld_image_count() > 0)
            @bitCast(@as(u64, std.c._dyld_get_image_vmaddr_slide(0)))
        else
            0;
        parseMachO64Symbols(self.gpa, res.buf[0..res.len], slide, &self.syms) catch return;
    }

    /// Windows backend: reads the main `.exe` via `GetModuleFileNameW` + `CreateFileW`/`ReadFile`
    /// and parses COFF symbols / PE Export Directory relocated by `GetModuleHandleW(null)`.
    fn loadWindowsSelfPe(self: *Symbolizer) void {
        if (builtin.os.tag != .windows) return;

        const main_mod = win32.GetModuleHandleW(null) orelse return;
        const runtime_base: u64 = @intCast(@intFromPtr(main_mod));

        var path_w: [512:0]std.os.windows.WCHAR = std.mem.zeroes([512:0]std.os.windows.WCHAR);
        const wlen = win32.GetModuleFileNameW(main_mod, &path_w, 511);
        if (wlen == 0 or wlen >= 511) return;
        path_w[wlen] = 0;

        const fh = win32.CreateFileW(
            &path_w,
            win32.GENERIC_READ,
            win32.FILE_SHARE_READ | win32.FILE_SHARE_WRITE | win32.FILE_SHARE_DELETE,
            null,
            win32.OPEN_EXISTING,
            win32.FILE_ATTRIBUTE_NORMAL,
            null,
        );
        if (fh == std.os.windows.INVALID_HANDLE_VALUE) return;
        defer std.os.windows.CloseHandle(fh);

        var file_size: std.os.windows.LARGE_INTEGER = 0;
        if (!win32.GetFileSizeEx(fh, &file_size).toBool()) return;
        if (file_size <= 0 or file_size > max_exe_bytes) return;
        const total_len: usize = @intCast(file_size);

        const buf = self.gpa.alloc(u8, total_len) catch return;
        var total_read: usize = 0;
        while (total_read < total_len) {
            const chunk: std.os.windows.DWORD = @intCast(@min(total_len - total_read, 16 * 1024 * 1024));
            var got: std.os.windows.DWORD = 0;
            if (!win32.ReadFile(fh, buf.ptr + total_read, chunk, &got, null).toBool()) {
                self.gpa.free(buf);
                return;
            }
            if (got == 0) break;
            total_read += got;
        }
        self.exe_bytes = buf;
        parsePeCoffSymbols(self.gpa, buf[0..total_read], runtime_base, &self.syms) catch return;
    }

    /// Returns the main executable's exact ELF relocation bias from the first entry yielded
    /// by `std.c.dl_iterate_phdr` (`info.addr`), which BSD dynamic linkers always emit for the
    /// main program object regardless of whether `info.name` differs from `KERN_PROC_PATHNAME`.
    fn queryBsdMainLoadBias() ?u64 {
        if (!is_bsd) return null;

        const Ctx = struct {
            found: bool = false,
            addr: u64 = 0,
        };
        var ctx: Ctx = .{};
        const cb = struct {
            fn visit(info: *std.c.dl_phdr_info, _: usize, data: ?*anyopaque) callconv(.c) c_int {
                const c: *Ctx = @ptrCast(@alignCast(data orelse return 1));
                c.addr = @as(u64, info.addr);
                c.found = true;
                return 1;
            }
        }.visit;
        _ = std.c.dl_iterate_phdr(cb, &ctx);
        return if (ctx.found) ctx.addr else null;
    }

    /// BSD backend: locates the main executable via `sysctl` (`KERN_PROC_PATHNAME`) and parses
    /// its ELF64 `.symtab`/`.dynsym` using the exact PIE load bias from `dl_iterate_phdr`
    /// (falling back to `computeElfPieBias` only if `dl_iterate_phdr` visits zero entries).
    fn loadBsdSelfElf(self: *Symbolizer) void {
        if (!is_bsd) return;

        var path_buf: [std.fs.max_path_bytes + 1]u8 = undefined;
        const exe_path = getBsdExecutablePath(path_buf[0 .. path_buf.len - 1]);
        if (exe_path.len == 0) return;
        path_buf[exe_path.len] = 0;

        const res = readPosixFileAlloc(self.gpa, @ptrCast(&path_buf), max_exe_bytes) orelse return;
        self.exe_bytes = res.buf;
        const data = res.buf[0..res.len];
        self.load_bias = queryBsdMainLoadBias() orelse self.computeElfPieBias(data, exe_path);
        parseElf64Symbols(self.gpa, data, self.load_bias, &self.syms) catch return;
    }

    /// Binary-searches the sorted `self.syms` table in O(log N) for the symbol covering `addr`.
    fn lookupSym(self: *const Symbolizer, addr: u64) ?[]const u8 {
        return lookupSymbol(self.syms.items, addr);
    }

    /// Maps a virtual instruction address `addr` to a deduplicated 1-based `Location.id` in
    /// `self.builder`, lazily loading native symbols on first call and falling back to
    /// `"0x<hex>"` when no symbol covers `addr`.
    fn resolveAddress(self: *Symbolizer, addr: usize) Allocator.Error!u64 {
        if (self.addr_to_loc.get(addr)) |loc_id| return loc_id;
        self.loadSelfSymbols();

        var hex_buf: [24]u8 = undefined;
        const fn_name: []const u8 = self.lookupSym(@intCast(addr)) orelse
            (std.fmt.bufPrint(&hex_buf, "0x{x}", .{addr}) catch "0x0");
        const file_name: []const u8 = "";
        const line_no: i64 = 0;

        // Deduplicate functions by `(name, filename)`.
        var hasher = std.hash.Wyhash.init(0);
        hasher.update(fn_name);
        hasher.update(&.{0});
        hasher.update(file_name);
        const fn_key = hasher.final();

        const fn_id = if (self.fn_key_to_id.get(fn_key)) |existing|
            existing
        else blk: {
            const id = try self.builder.addFunction(fn_name, fn_name, file_name, line_no);
            try self.fn_key_to_id.put(self.gpa, fn_key, id);
            break :blk id;
        };

        const map_id = findMappingId(self.builder.mappings.items, @intCast(addr));
        const loc_id = try self.builder.addLocation(map_id, @intCast(addr), fn_id, line_no);
        try self.addr_to_loc.put(self.gpa, addr, loc_id);
        return loc_id;
    }
};

// ============================================================================
// Safe Frame-Pointer Unwinder (Async-Signal-Safe & Allocation-Free)
// ============================================================================

/// True only when the target ABI uses the standard `[0] = prev_fp, [1] = ret_addr` frame record
/// layout and frame pointers are not omitted. On all other targets or when `-fomit-frame-pointer`
/// is enabled, unwinding records `first_pc` alone without dereferencing `fp`.
const has_standard_fp_chain: bool = !builtin.omit_frame_pointer and switch (builtin.cpu.arch) {
    .x86, .x86_64, .aarch64 => true,
    else => false,
};

/// Strips ARM64e Pointer Authentication Code (PAC) signature bits from user-space return
/// addresses on macOS AArch64 so symbolized PCs match un-signed `__TEXT` addresses.
inline fn stripReturnAddrPac(addr: usize) usize {
    if (builtin.os.tag == .macos and builtin.cpu.arch == .aarch64) {
        return addr & 0x0000_7fff_ffff_ffff;
    }
    return addr;
}

/// Validates that `fp` is a plausibly dereferenceable user-space stack frame pointer before
/// reading `[fp + 0]` and `[fp + @sizeOf(usize)]`.
///
/// When explicit stack bounds `(stack_lo, stack_hi)` are provided (non-zero, e.g. from a
/// Windows thread's TEB `NtTib.{StackLimit, StackBase}`), `fp` MUST satisfy
/// `stack_lo <= fp` and `fp + 2 * @sizeOf(usize) <= stack_hi`.
///
/// Always guards against null-page dereferences, misalignment, address wraparound near
/// `maxInt(usize)`, non-canonical / kernel-space 64-bit addresses (`>= 0x0000_8000_0000_0000`),
/// and out-of-stack pointers (`fp < sp` or `fp - sp >= 4 MiB` when `sp != 0`).
fn isValidFramePointerBounded(fp: usize, sp: usize, stack_lo: usize, stack_hi: usize) bool {
    if (fp < 0x10000) return false;
    if ((fp & (@alignOf(usize) - 1)) != 0) return false;
    if (fp > std.math.maxInt(usize) - 2 * @sizeOf(usize)) return false;
    if (@sizeOf(usize) == 8 and fp >= 0x0000_8000_0000_0000) return false;
    if (stack_lo != 0 or stack_hi != 0) {
        if (stack_hi <= stack_lo) return false;
        if (fp < stack_lo) return false;
        if (fp + 2 * @sizeOf(usize) > stack_hi) return false;
    }
    if (sp != 0) {
        if (fp < sp) return false;
        if (fp - sp >= 4 * 1024 * 1024) return false;
    }
    return true;
}

/// Safely advances one frame from `cur_fp` to its caller's frame pointer, or returns `0` if
/// frame-pointer walking is disabled or `cur_fp` fails stack bounds validation.
fn callerFramePointer(cur_fp: usize) usize {
    if (!has_standard_fp_chain) return 0;
    if (!isValidFramePointerBounded(cur_fp, cur_fp, 0, 0)) return 0;
    const frame: [*]const usize = @ptrFromInt(cur_fp);
    const next_fp = frame[0];
    if (next_fp <= cur_fp) return 0;
    if (next_fp - cur_fp >= 1024 * 1024) return 0;
    return next_fp;
}

/// Extracts the interrupted thread's stack pointer (`SP`) from a POSIX signal `cpu_context` on
/// supported frame-pointer architectures, or returns `0` when unavailable.
fn extractSp(ctx: *const std.debug.cpu_context.Native) usize {
    return switch (builtin.cpu.arch) {
        .x86_64 => @intCast(ctx.gprs.get(.rsp)),
        .x86 => ctx.gprs.get(.esp),
        .aarch64 => ctx.sp,
        else => 0,
    };
}

/// Walks the native frame-pointer chain starting from `(first_pc, start_fp)` bounded by `sp`
/// and optional explicit `[stack_lo, stack_hi)` stack limits into `out_pcs`, returning the
/// number of PCs written.
///
/// Safety invariants (critical inside POSIX `SIGPROF` handlers and Windows suspended-thread
/// sampling windows):
/// - Zero allocations, zero locks, zero syscalls, zero DWARF/debug-info calls.
/// - Only dereferences frame pointers on verified `[0] = prev_fp, [1] = ret_addr` ABIs
///   (`x86`, `x86_64`, `aarch64`) when `!builtin.omit_frame_pointer`; otherwise records
///   `first_pc` alone.
/// - When `stack_lo != 0 or stack_hi != 0` (such as a Windows thread's TEB `StackLimit` and
///   `StackBase`), refuses every frame read outside `[stack_lo, stack_hi - 2*sizeof(usize)]`,
///   preventing access violations when unwinding another thread's stack.
/// - Enforces strict monotonic upward stack progression (`next_fp > fp and
///   next_fp - fp < 1 MiB`) so omitted or corrupted frame pointers terminate immediately.
pub fn walkFramePointersBounded(
    first_pc: usize,
    start_fp: usize,
    sp: usize,
    stack_lo: usize,
    stack_hi: usize,
    out_pcs: []usize,
) usize {
    if (out_pcs.len == 0 or first_pc == 0) return 0;

    out_pcs[0] = stripReturnAddrPac(first_pc);
    var depth: usize = 1;
    if (!has_standard_fp_chain) return depth;

    var fp = start_fp;

    while (depth < out_pcs.len) {
        if (!isValidFramePointerBounded(fp, sp, stack_lo, stack_hi)) break;

        // Verified ABI frame record layout: [0] = prev_fp, [1] = ret_addr.
        const frame: [*]const usize = @ptrFromInt(fp);
        const next_fp = frame[0];
        const ret_addr = stripReturnAddrPac(frame[1]);

        if (ret_addr < 0x1000) break;
        // Subtract 1 so the return address points inside the call instruction for accurate
        // symbol/line attribution (matching Go pprof and std.debug).
        out_pcs[depth] = ret_addr -| 1;
        depth += 1;

        if (next_fp <= fp) break;
        if (next_fp - fp >= 1024 * 1024) break;
        fp = next_fp;
    }

    return depth;
}

/// Convenience wrapper around `walkFramePointersBounded` using heuristic `sp` bounds
/// (`stack_lo = 0, stack_hi = 0`).
pub fn walkFramePointers(first_pc: usize, start_fp: usize, sp: usize, out_pcs: []usize) usize {
    return walkFramePointersBounded(first_pc, start_fp, sp, 0, 0, out_pcs);
}

/// Returns current wall-clock Unix nanoseconds and monotonic nanoseconds across Linux,
/// macOS, Windows, and BSDs (falls back to 0 on unsupported platforms).
fn readClocksNs() struct { real_ns: i64, mono_ns: i64 } {
    if (builtin.os.tag == .linux) {
        const linux = std.os.linux;
        var rt: linux.timespec = .{ .sec = 0, .nsec = 0 };
        var mt: linux.timespec = .{ .sec = 0, .nsec = 0 };
        _ = linux.clock_gettime(linux.CLOCK.REALTIME, &rt);
        _ = linux.clock_gettime(linux.CLOCK.MONOTONIC, &mt);
        return .{
            .real_ns = @as(i64, @intCast(rt.sec)) * 1_000_000_000 + @as(i64, @intCast(rt.nsec)),
            .mono_ns = @as(i64, @intCast(mt.sec)) * 1_000_000_000 + @as(i64, @intCast(mt.nsec)),
        };
    } else if (is_posix_libc_os) {
        var rt: std.c.timespec = .{ .sec = 0, .nsec = 0 };
        var mt: std.c.timespec = .{ .sec = 0, .nsec = 0 };
        _ = std.c.clock_gettime(std.c.CLOCK.REALTIME, &rt);
        _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &mt);
        const real_ns: i128 = @as(i128, rt.sec) * 1_000_000_000 + @as(i128, rt.nsec);
        const mono_ns: i128 = @as(i128, mt.sec) * 1_000_000_000 + @as(i128, mt.nsec);
        return .{
            .real_ns = @intCast(std.math.clamp(real_ns, std.math.minInt(i64), std.math.maxInt(i64))),
            .mono_ns = @intCast(std.math.clamp(mono_ns, std.math.minInt(i64), std.math.maxInt(i64))),
        };
    } else if (builtin.os.tag == .windows) {
        const ntdll = std.os.windows.ntdll;
        var counter: std.os.windows.LARGE_INTEGER = 0;
        var freq: std.os.windows.LARGE_INTEGER = 0;
        _ = ntdll.RtlQueryPerformanceCounter(&counter);
        _ = ntdll.RtlQueryPerformanceFrequency(&freq);
        const mono_ns: i64 = if (freq > 0 and counter > 0) blk: {
            const scaled = @divTrunc(@as(i128, counter) * 1_000_000_000, @as(i128, freq));
            break :blk @intCast(std.math.clamp(scaled, 0, std.math.maxInt(i64)));
        } else 0;

        // Windows FILETIME epoch (1601-01-01) -> Unix epoch (1970-01-01): 11,644,473,600 s.
        const win_to_unix_100ns: i128 = 116_444_736_000_000_000;
        const sys_100ns: i128 = @as(i128, ntdll.RtlGetSystemTimePrecise());
        const real_128: i128 = (sys_100ns - win_to_unix_100ns) * 100;
        return .{
            .real_ns = @intCast(std.math.clamp(real_128, std.math.minInt(i64), std.math.maxInt(i64))),
            .mono_ns = mono_ns,
        };
    }
    return .{ .real_ns = 0, .mono_ns = 0 };
}

/// Fixed-capacity, allocation-free per-thread CPU progress tracker used by the Windows
/// `CpuProfile` sampler to skip idle/blocked threads while avoiding dead-thread saturation,
/// `tid % 256` collision livelocks (Windows TIDs are multiples of 4), recycled-TID misreads,
/// and thrashing when more than 256 threads are simultaneously active.
///
/// How:
/// - Each slot records `(tid, last_work, last_seen_tick)` where `tick` increments once per
///   `CreateToolhelp32Snapshot` sweep.
/// - On hit: refreshes `last_seen_tick`, updates `last_work`, and returns `true` only when
///   `cur_work > prev_work` (a smaller `cur_work` indicates a recycled TID and re-seeds cleanly).
/// - On miss when full: reclaims the stalest slot with `last_seen_tick < tick` (an exited
///   thread not present in the current sweep). If all 256 slots were already seen during the
///   *current* tick (>256 live threads), falls back to `cur_work > 0` without evicting live slots.
pub const WinThreadTracker = struct {
    pub const capacity: usize = 256;

    pub const Entry = struct {
        tid: u32 = 0,
        last_work: u64 = 0,
        last_seen_tick: u64 = 0,
    };

    entries: [capacity]Entry = @splat(.{}),
    len: usize = 0,

    /// Evaluates whether thread `tid` with cumulative CPU work `cur_work` on sweep `tick`
    /// made forward CPU progress and should be sampled.
    pub fn shouldSample(self: *WinThreadTracker, tid: u32, cur_work: u64, tick: u64) bool {
        for (self.entries[0..self.len]) |*entry| {
            if (entry.tid == tid) {
                entry.last_seen_tick = tick;
                if (cur_work <= entry.last_work) {
                    // Idle/sleeping thread (`==`) or recycled TID with smaller counter (`<`).
                    entry.last_work = cur_work;
                    return false;
                }
                entry.last_work = cur_work;
                return true;
            }
        }

        // Seed newly discovered thread without sampling on tick 0 so long-idle background pool
        // threads are not spuriously attributed on first sight.
        if (self.len < self.entries.len) {
            self.entries[self.len] = .{
                .tid = tid,
                .last_work = cur_work,
                .last_seen_tick = tick,
            };
            self.len += 1;
            return false;
        }

        // Table is full: find the stalest slot by `last_seen_tick`.
        var min_idx: usize = 0;
        var min_tick: u64 = self.entries[0].last_seen_tick;
        var i: usize = 1;
        while (i < self.entries.len) : (i += 1) {
            if (self.entries[i].last_seen_tick < min_tick) {
                min_tick = self.entries[i].last_seen_tick;
                min_idx = i;
            }
        }

        // Reclaim dead/exited thread slot from an earlier sweep.
        if (min_tick < tick) {
            self.entries[min_idx] = .{
                .tid = tid,
                .last_work = cur_work,
                .last_seen_tick = tick,
            };
            return false;
        }

        // All 256 tracked threads were seen on this exact tick (>256 simultaneously live threads):
        // avoid thrashing live slots and sample iff the thread has non-zero work.
        return cur_work > 0;
    }
};

// ============================================================================
// Zero-Privilege Cross-OS CPU Profiler (`CpuProfile`)
// ============================================================================

/// Zero-privilege cross-OS CPU profiler.
///
/// Platform backends:
/// - **Linux**: raw `SIGPROF` + `ITIMER_PROF` syscalls (zero libc, works under
///   `perf_event_paranoid = 4` and unprivileged containers).
/// - **macOS & BSDs (`freebsd`, `netbsd`, `openbsd`, `dragonfly`)**: POSIX `std.c.sigaction` +
///   `setitimer(ITIMER_PROF)` (versioned `__sigaction14`/`__setitimer50` on NetBSD). Why
///   `SIGPROF`/`ITIMER_PROF` on macOS instead of Mach `thread_suspend`: matches Go's
///   `runtime/pprof`, never suspends threads holding dyld/libmalloc locks (deadlock-impossible),
///   and naturally samples only on-CPU time without polluting profiles with sleeping threads.
/// - **Windows**: dedicated high-resolution Win32 sampler thread (`CreateWaitableTimerExW`
///   with `CREATE_WAITABLE_TIMER_HIGH_RESOLUTION` fallback to `CreateWaitableTimerW`, manual-reset
///   stop event for instant `stop()` wakeup, `QueryThreadCycleTime` / `GetThreadTimes` delta
///   filtering so sleeping threads are skipped, and deadlock-free TEB-bounded `SuspendThread` ->
///   `GetThreadContext` -> `ResumeThread` sampling).
///
/// All backends publish into the same static BSS lock-free ring buffer (`g_slots`, per-slot
/// atomic state `0=free`, `1=writing`, `2=ready`) and share the exact same `ProfileBuilder`
/// aggregation, cross-OS mapping discovery, and native symbolization pipeline.
pub const CpuProfile = struct {
    /// Configuration for `CpuProfile.start`.
    pub const Options = struct {
        /// Sampling frequency in Hz (valid range: `1..4000`, default `250`).
        hz: u32 = 250,
        /// Resolve PCs via lock-free native symbolization (ELF64 on Linux/BSDs, Mach-O 64 on
        /// macOS, PE/COFF + Exports on Windows) and process mapping discovery on `stop()`.
        symbolize: bool = true,
    };

    /// Errors returned when starting the sampling profiler fails.
    pub const StartError = error{
        Unsupported,
        InvalidFrequency,
        AlreadyRunning,
        SigactionFailed,
        SetitimerFailed,
        SamplerThreadFailed,
    };

    /// Errors returned when stopping the profiler or finalizing the profile snapshot fails.
    pub const StopError = Allocator.Error || error{
        AlreadyStopped,
    };

    /// Returns `true` when `CpuProfile` has a native zero-privilege sampling backend for `os_tag`
    /// (`linux`, `macos`, `windows`, `freebsd`, `netbsd`, `openbsd`, `dragonfly`).
    pub fn isOsSupported(os_tag: std.Target.Os.Tag) bool {
        return switch (os_tag) {
            .linux, .macos, .windows, .freebsd, .netbsd, .openbsd, .dragonfly => true,
            else => false,
        };
    }

    /// Returns `true` when `CpuProfile` has a native zero-privilege sampling backend on the
    /// current target OS (`linux`, `macos`, `windows`, `freebsd`, `netbsd`, `openbsd`, `dragonfly`).
    pub fn isSupported() bool {
        return isOsSupported(builtin.os.tag);
    }

    const ring_capacity: usize = 4096;
    const ring_mask: usize = ring_capacity - 1;

    const SampleSlot = struct {
        /// Slot publication state: `0 = free`, `1 = writing`, `2 = ready`.
        state: std.atomic.Value(u32) = .init(0),
        depth: u32 = 0,
        pcs: [max_stack_depth]usize = undefined,
    };

    /// Exact Linux kernel `struct __kernel_old_timeval` layout (`__kernel_long_t` = `isize`).
    /// Using `isize` matches the `setitimer` syscall ABI on both 32-bit and 64-bit Linux.
    const KernelOldTimeval = extern struct {
        sec: isize,
        usec: isize,
    };

    /// Exact Linux kernel `struct __kernel_old_itimerval` layout (`__kernel_old_timeval`, NOT
    /// `itimerspec`!). `std.os.linux.setitimer` is typed with `itimerspec` (`nsec`), whereas the
    /// kernel expects microseconds and returns `EINVAL` if `usec >= 1_000_000`.
    const Itimerval = extern struct {
        it_interval: KernelOldTimeval,
        it_value: KernelOldTimeval,
    };

    const WinSamplerState = if (builtin.os.tag == .windows) struct {
        thread_handle: ?std.os.windows.HANDLE = null,
        timer_handle: ?std.os.windows.HANDLE = null,
        stop_event: ?std.os.windows.HANDLE = null,
        hz: u32 = 250,
    } else void;

    // Static BSS ring buffer & state (demand-paged; zero RSS until CpuProfile.start is called).
    // State: 0 = idle, 1 = running, 2 = stopping, 3 = initializing.
    var g_active: std.atomic.Value(u32) = .init(0);
    var g_in_handler: std.atomic.Value(u32) = .init(0);
    var g_write_idx: std.atomic.Value(u64) = .init(0);
    var g_dropped: std.atomic.Value(u64) = .init(0);
    var g_slots: [ring_capacity]SampleSlot = @splat(.{});
    var g_prev_sigaction: if (builtin.os.tag == .linux)
        std.os.linux.Sigaction
    else if (is_posix_libc_os)
        std.c.Sigaction
    else
        void = undefined;
    var g_win_state: WinSamplerState = if (builtin.os.tag == .windows) .{} else {};

    gpa: Allocator,
    options: Options,
    start_real_ns: i64,
    start_mono_ns: i64,
    stopped: bool = false,

    /// Publishes a stack trace slice `pcs` into the lock-free `g_slots` ring buffer.
    /// Safe to call from async signal handlers and non-allocating sampler threads alike.
    fn recordSamplePcs(pcs: []const usize) void {
        if (pcs.len == 0) return;
        const cur_w = g_write_idx.load(.monotonic);
        if (cur_w >= ring_capacity) {
            _ = g_dropped.fetchAdd(1, .monotonic);
            return;
        }
        const idx = g_write_idx.fetchAdd(1, .acq_rel);
        if (idx >= ring_capacity) {
            _ = g_dropped.fetchAdd(1, .monotonic);
            return;
        }

        const slot = &g_slots[@intCast(idx & ring_mask)];
        if (slot.state.cmpxchgStrong(0, 1, .acquire, .monotonic) != null) {
            _ = g_dropped.fetchAdd(1, .monotonic);
            return;
        }

        const n: usize = @min(pcs.len, max_stack_depth);
        @memcpy(slot.pcs[0..n], pcs[0..n]);
        slot.depth = @intCast(n);
        slot.state.store(2, .release);
    }

    /// Safely restores the previous `SIGPROF` action without ever re-installing `SIG_DFL`.
    ///
    /// Why: `SIG_DFL` for `SIGPROF` terminates the process. Even after disarming `ITIMER_PROF`,
    /// another thread may still have an in-flight `SIGPROF` pending delivery; keeping
    /// `sigprofHandler` installed is completely safe because it returns immediately when
    /// `g_active != 1`.
    fn restoreSigprofAction() void {
        if (builtin.os.tag == .linux) {
            const linux = std.os.linux;
            if (g_prev_sigaction.handler.handler == linux.SIG.DFL) return;
            if (g_prev_sigaction.handler.sigaction == sigprofHandler) return;
            _ = linux.sigaction(linux.SIG.PROF, &g_prev_sigaction, null);
        } else if (is_posix_libc_os) {
            if (g_prev_sigaction.handler.handler == std.c.SIG.DFL) return;
            if (g_prev_sigaction.handler.sigaction == sigprofHandler) return;
            _ = std.c.sigaction(std.c.SIG.PROF, &g_prev_sigaction, null);
        }
    }

    /// Starts CPU sampling at `options.hz` using the current target OS's native backend.
    ///
    /// Rejects invalid frequencies (`< 1` or `> 4000`), concurrent active profilers
    /// (`error.AlreadyRunning`), and unsupported target OSes (`error.Unsupported`).
    pub fn start(gpa: Allocator, options: Options) StartError!CpuProfile {
        if (!isSupported()) return error.Unsupported;
        if (options.hz < 1 or options.hz > 4000) return error.InvalidFrequency;

        // Transition idle (0) -> initializing (3) so any stray signal/worker observed while
        // resetting the ring buffer sees state != 1 and exits immediately.
        if (g_active.cmpxchgStrong(0, 3, .seq_cst, .seq_cst) != null) {
            return error.AlreadyRunning;
        }

        // Reset ring buffer cleanly while in state 3 before publishing running state.
        g_write_idx.store(0, .monotonic);
        g_dropped.store(0, .monotonic);
        for (&g_slots) |*slot| {
            slot.state.store(0, .monotonic);
            slot.depth = 0;
        }

        if (builtin.os.tag == .linux) {
            const linux = std.os.linux;
            const sa: linux.Sigaction = .{
                .handler = .{ .sigaction = sigprofHandler },
                .mask = linux.sigemptyset(),
                .flags = linux.SA.SIGINFO | linux.SA.RESTART,
            };
            if (linux.errno(linux.sigaction(linux.SIG.PROF, &sa, &g_prev_sigaction)) != .SUCCESS) {
                g_active.store(0, .seq_cst);
                return error.SigactionFailed;
            }

            const interval_us: i64 = @divTrunc(1_000_000, @as(i64, options.hz));
            const tv: KernelOldTimeval = if (interval_us >= 1_000_000)
                .{ .sec = @intCast(@divTrunc(interval_us, 1_000_000)), .usec = @intCast(@mod(interval_us, 1_000_000)) }
            else
                .{ .sec = 0, .usec = @intCast(interval_us) };

            // Publish running state (1) with seq_cst right before arming ITIMER_PROF.
            g_active.store(1, .seq_cst);

            const itv: Itimerval = .{ .it_interval = tv, .it_value = tv };
            const timer_rc = linux.syscall3(
                .setitimer,
                @as(u32, @bitCast(@backingInt(linux.ITIMER.PROF))),
                @intFromPtr(&itv),
                0,
            );
            if (linux.errno(timer_rc) != .SUCCESS) {
                g_active.store(2, .seq_cst);
                restoreSigprofAction();
                while (g_in_handler.load(.seq_cst) != 0) {
                    std.atomic.spinLoopHint();
                }
                g_active.store(0, .seq_cst);
                return error.SetitimerFailed;
            }
        } else if (is_posix_libc_os) {
            var mask: std.c.sigset_t = undefined;
            _ = std.c.sigemptyset(&mask);
            const sa: std.c.Sigaction = .{
                .handler = .{ .sigaction = sigprofHandler },
                .mask = mask,
                .flags = std.c.SA.SIGINFO | std.c.SA.RESTART,
            };
            if (std.c.sigaction(std.c.SIG.PROF, &sa, &g_prev_sigaction) != 0) {
                g_active.store(0, .seq_cst);
                return error.SigactionFailed;
            }

            const interval_us: i64 = @divTrunc(1_000_000, @as(i64, options.hz));
            const tv: std.c.timeval = if (interval_us >= 1_000_000)
                .{ .sec = @intCast(@divTrunc(interval_us, 1_000_000)), .usec = @intCast(@mod(interval_us, 1_000_000)) }
            else
                .{ .sec = 0, .usec = @intCast(interval_us) };

            g_active.store(1, .seq_cst);

            const itv: posix_timer.Itimerval = .{ .it_interval = tv, .it_value = tv };
            if (posix_timer.setitimer(posix_timer.ITIMER_PROF, &itv, null) != 0) {
                g_active.store(2, .seq_cst);
                restoreSigprofAction();
                while (g_in_handler.load(.seq_cst) != 0) {
                    std.atomic.spinLoopHint();
                }
                g_active.store(0, .seq_cst);
                return error.SetitimerFailed;
            }
        } else if (builtin.os.tag == .windows) {
            const stop_event = win32.CreateEventW(null, .TRUE, .FALSE, null) orelse {
                g_active.store(0, .seq_cst);
                return error.SamplerThreadFailed;
            };
            const timer_handle = win32.CreateWaitableTimerExW(
                null,
                null,
                win32.CREATE_WAITABLE_TIMER_HIGH_RESOLUTION,
                win32.TIMER_ALL_ACCESS,
            ) orelse win32.CreateWaitableTimerW(null, .FALSE, null) orelse {
                std.os.windows.CloseHandle(stop_event);
                g_active.store(0, .seq_cst);
                return error.SamplerThreadFailed;
            };

            g_win_state = .{
                .thread_handle = null,
                .timer_handle = timer_handle,
                .stop_event = stop_event,
                .hz = options.hz,
            };
            g_active.store(1, .seq_cst);

            var tid: std.os.windows.DWORD = 0;
            const thread_handle = win32.CreateThread(null, 0, winSamplerThreadProc, &g_win_state, 0, &tid) orelse {
                g_active.store(0, .seq_cst);
                std.os.windows.CloseHandle(timer_handle);
                std.os.windows.CloseHandle(stop_event);
                g_win_state = .{};
                return error.SamplerThreadFailed;
            };
            g_win_state.thread_handle = thread_handle;
        } else {
            g_active.store(0, .seq_cst);
            return error.Unsupported;
        }

        const clocks = readClocksNs();
        return .{
            .gpa = gpa,
            .options = options,
            .start_real_ns = clocks.real_ns,
            .start_mono_ns = clocks.mono_ns,
            .stopped = false,
        };
    }

    /// Stops CPU sampling cleanly, drains any in-flight signal handler or sampler thread,
    /// aggregates all captured stacks, discovers executable mappings, symbolizes PCs, and
    /// returns an owned `Profile`.
    pub fn stop(self: *CpuProfile) StopError!Profile {
        if (self.stopped) return error.AlreadyStopped;
        self.stopped = true;

        // 1. Publish stopping state (2) with seq_cst so every handler/sampler tick observing
        //    this state exits immediately without touching ring slots.
        g_active.store(2, .seq_cst);

        // 2. OS-specific disarm + drain.
        if (builtin.os.tag == .linux) {
            const linux = std.os.linux;
            const zero_itv: Itimerval = .{
                .it_interval = .{ .sec = 0, .usec = 0 },
                .it_value = .{ .sec = 0, .usec = 0 },
            };
            _ = linux.syscall3(
                .setitimer,
                @as(u32, @bitCast(@backingInt(linux.ITIMER.PROF))),
                @intFromPtr(&zero_itv),
                0,
            );
            restoreSigprofAction();

            // Dekker handshake step 2: wait until all threads already inside `sigprofHandler` exit.
            while (g_in_handler.load(.seq_cst) != 0) {
                std.atomic.spinLoopHint();
            }
        } else if (is_posix_libc_os) {
            const zero_itv: posix_timer.Itimerval = .{
                .it_interval = .{ .sec = 0, .usec = 0 },
                .it_value = .{ .sec = 0, .usec = 0 },
            };
            _ = posix_timer.setitimer(posix_timer.ITIMER_PROF, &zero_itv, null);
            restoreSigprofAction();

            while (g_in_handler.load(.seq_cst) != 0) {
                std.atomic.spinLoopHint();
            }
        } else if (builtin.os.tag == .windows) {
            if (g_win_state.stop_event) |ev| _ = win32.SetEvent(ev);
            if (g_win_state.timer_handle) |tm| _ = win32.CancelWaitableTimer(tm);
            if (g_win_state.thread_handle) |th| {
                _ = win32.WaitForSingleObject(th, win32.INFINITE);
                std.os.windows.CloseHandle(th);
            }
            if (g_win_state.timer_handle) |tm| std.os.windows.CloseHandle(tm);
            if (g_win_state.stop_event) |ev| std.os.windows.CloseHandle(ev);
            g_win_state = .{};
        } else {
            unreachable;
        }

        const end_clocks = readClocksNs();
        const duration_ns = @max(@as(i64, 1), end_clocks.mono_ns - self.start_mono_ns);
        const written_total = g_write_idx.load(.acquire);
        const dropped_total = g_dropped.load(.acquire);
        const slot_count: usize = @intCast(@min(written_total, ring_capacity));

        // 3. Aggregate identical stack traces from the ring buffer into local storage,
        //    then release `g_active` so another profiler session can start immediately.
        const StackEntry = struct {
            pcs: [max_stack_depth]usize,
            depth: u32,
            count: i64,
        };
        var agg_stacks: std.ArrayList(StackEntry) = .empty;
        defer agg_stacks.deinit(self.gpa);

        const StackHashCtx = struct {
            entries: *const std.ArrayList(StackEntry),
            pub fn hash(ctx: @This(), idx: u32) u64 {
                const e = ctx.entries.items[idx];
                return std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(e.pcs[0..e.depth]));
            }
            pub fn eql(ctx: @This(), a: u32, b: u32) bool {
                const ea = ctx.entries.items[a];
                const eb = ctx.entries.items[b];
                return std.mem.eql(usize, ea.pcs[0..ea.depth], eb.pcs[0..eb.depth]);
            }
        };
        const StackSliceAdapter = struct {
            entries: *const std.ArrayList(StackEntry),
            pub fn hash(_: @This(), pcs: []const usize) u64 {
                return std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(pcs));
            }
            pub fn eql(ctx: @This(), pcs: []const usize, idx: u32) bool {
                const e = ctx.entries.items[idx];
                return std.mem.eql(usize, pcs, e.pcs[0..e.depth]);
            }
        };

        var stack_map: std.HashMapUnmanaged(u32, void, StackHashCtx, std.hash_map.default_max_load_percentage) = .empty;
        defer stack_map.deinit(self.gpa);

        var total_samples: u64 = 0;
        {
            defer g_active.store(0, .seq_cst);

            var i: usize = 0;
            while (i < slot_count) : (i += 1) {
                const slot = &g_slots[i];
                if (slot.state.load(.acquire) != 2) continue;
                const depth: usize = @min(@as(usize, slot.depth), max_stack_depth);
                if (depth == 0) {
                    slot.state.store(0, .release);
                    continue;
                }
                const pcs = slot.pcs[0..depth];
                total_samples += 1;

                const adapter: StackSliceAdapter = .{ .entries = &agg_stacks };
                if (stack_map.getKeyAdapted(pcs, adapter)) |existing_idx| {
                    agg_stacks.items[existing_idx].count += 1;
                } else {
                    var entry: StackEntry = .{
                        .pcs = undefined,
                        .depth = @intCast(depth),
                        .count = 1,
                    };
                    @memcpy(entry.pcs[0..depth], pcs);
                    const new_idx: u32 = @intCast(agg_stacks.items.len);
                    try agg_stacks.append(self.gpa, entry);
                    try stack_map.putContext(self.gpa, new_idx, {}, .{ .entries = &agg_stacks });
                }

                slot.state.store(0, .release);
            }
        }

        // 4. Build standard pprof Profile with cross-OS mappings and native symbolization.
        var builder = try ProfileBuilder.init(self.gpa);
        errdefer builder.deinit();

        const period_ns: i64 = @divTrunc(1_000_000_000, @as(i64, self.options.hz));
        try builder.addSampleType("samples", "count");
        try builder.addSampleType("cpu", "nanoseconds");
        try builder.setPeriod("cpu", "nanoseconds", period_ns);
        builder.setTimeNanos(self.start_real_ns);
        builder.setDurationNanos(duration_ns);
        builder.total_samples = total_samples;
        builder.dropped_samples = dropped_total;

        if (self.options.symbolize) {
            try populateSelfMappings(&builder);
        }

        var sym = Symbolizer.init(self.gpa, &builder, self.options.symbolize);
        defer sym.deinit();

        var loc_buf: [max_stack_depth]u64 = undefined;
        for (agg_stacks.items) |entry| {
            const pcs = entry.pcs[0..entry.depth];
            for (pcs, 0..) |pc, k| {
                loc_buf[k] = try sym.resolveAddress(pc);
            }
            try builder.addSample(
                loc_buf[0..pcs.len],
                &.{ entry.count, entry.count * period_ns },
            );
        }

        return builder.finish();
    }

    const SigType = if (builtin.os.tag == .linux)
        std.os.linux.SIG
    else if (is_posix_libc_os)
        std.c.SIG
    else
        u32;

    const SigInfoType = if (builtin.os.tag == .linux)
        std.os.linux.siginfo_t
    else if (is_posix_libc_os)
        std.c.siginfo_t
    else
        anyopaque;

    /// Async-signal-safe `SIGPROF` handler shared across Linux, macOS, and BSDs.
    ///
    /// Performs zero allocations, zero locks, and zero syscalls. Extracts the interrupted
    /// register state via `std.debug.cpu_context.fromPosixSignalContext`, claims a slot in
    /// `g_slots` with atomic CAS, unwinds frame pointers safely, and publishes the slot.
    fn sigprofHandler(
        sig: SigType,
        info: *const SigInfoType,
        uctx_ptr: ?*anyopaque,
    ) callconv(.c) void {
        _ = sig;
        _ = info;

        // Dekker handshake: unconditionally increment `g_in_handler` with seq_cst BEFORE reading
        // `g_active` with seq_cst so `stop()` can never observe `g_in_handler == 0` while this
        // handler observes `g_active == 1`.
        _ = g_in_handler.fetchAdd(1, .seq_cst);
        defer _ = g_in_handler.fetchSub(1, .seq_cst);

        if (g_active.load(.seq_cst) != 1) return;
        const raw_uctx = uctx_ptr orelse return;

        const ctx = std.debug.cpu_context.fromPosixSignalContext(raw_uctx) orelse return;
        const pc = ctx.getPc();
        const fp = ctx.getFp();
        const sp = extractSp(&ctx);
        if (pc == 0) return;

        var local_pcs: [max_stack_depth]usize = undefined;
        const depth = walkFramePointers(pc, fp, sp, &local_pcs);
        recordSamplePcs(local_pcs[0..depth]);
    }

    /// Dedicated Win32 zero-privilege sampling thread.
    ///
    /// Critical deadlock-free & access-violation-free invariants:
    /// - Sleeps on `WaitForMultipleObjects(&.{ stop_event, timer_handle })` so `stop()` wakes
    ///   it immediately with zero delay.
    /// - Filters out idle/blocked threads before suspension by comparing per-thread CPU work
    ///   (`QueryThreadCycleTime` with `GetThreadTimes` fallback) in a stack-local 256-slot table
    ///   (zero heap allocations on the sampling loop).
    /// - While a target thread is suspended (`SuspendThread`..`ResumeThread`), executes ZERO
    ///   allocations, ZERO locks, and ZERO CRT/debug calls: only reads `GetThreadContext` and
    ///   walks frame pointers strictly within `[TEB.NtTib.StackLimit, TEB.NtTib.StackBase)`
    ///   into a stack-local buffer. Only AFTER `ResumeThread` completes does it publish into
    ///   the lock-free `g_slots` ring buffer.
    fn winSamplerThreadProc(param: std.os.windows.LPVOID) callconv(.winapi) std.os.windows.DWORD {
        if (builtin.os.tag != .windows) return 0;

        const state: *WinSamplerState = @ptrCast(@alignCast(param));
        const stop_event = state.stop_event orelse return 0;
        const timer_handle = state.timer_handle orelse return 0;

        _ = win32.SetThreadPriority(win32.GetCurrentThread(), win32.THREAD_PRIORITY_HIGHEST);

        const self_pid = win32.GetCurrentProcessId();
        const self_tid = win32.GetCurrentThreadId();
        const period_100ns: i64 = @max(@as(i64, 1000), @divTrunc(10_000_000, @as(i64, state.hz)));

        var tracker: WinThreadTracker = .{};
        var tick: u64 = 0;

        const wait_handles = [2]std.os.windows.HANDLE{ stop_event, timer_handle };

        while (g_active.load(.seq_cst) == 1) {
            var due: std.os.windows.LARGE_INTEGER = -period_100ns;
            if (!win32.SetWaitableTimer(timer_handle, &due, 0, null, null, .FALSE).toBool()) break;

            const wait_rc = win32.WaitForMultipleObjects(2, &wait_handles, .FALSE, win32.INFINITE);
            if (wait_rc != win32.WAIT_OBJECT_0 + 1) break;
            if (g_active.load(.seq_cst) != 1) break;

            const snap = win32.CreateToolhelp32Snapshot(win32.TH32CS_SNAPTHREAD, 0);
            if (snap == std.os.windows.INVALID_HANDLE_VALUE) continue;
            defer std.os.windows.CloseHandle(snap);

            var te: win32.THREADENTRY32 = std.mem.zeroes(win32.THREADENTRY32);
            te.dwSize = @sizeOf(win32.THREADENTRY32);
            if (!win32.Thread32First(snap, &te).toBool()) continue;

            tick += 1;
            while (true) {
                if (g_active.load(.seq_cst) != 1) break;
                if (te.th32OwnerProcessID == self_pid and te.th32ThreadID != self_tid) {
                    sampleWindowsThread(te.th32ThreadID, &tracker, tick);
                }
                te.dwSize = @sizeOf(win32.THREADENTRY32);
                if (!win32.Thread32Next(snap, &te).toBool()) break;
            }
        }
        return 0;
    }

    /// Samples a single Windows worker thread if its CPU cycle/time counter advanced since the
    /// previous tick, verifying `ExitStatus == .PENDING` and performing TEB-bounded unwinding
    /// strictly inside the suspend window, and publishing into `g_slots` strictly after `ResumeThread`.
    fn sampleWindowsThread(tid: u32, tracker: *WinThreadTracker, tick: u64) void {
        if (builtin.os.tag != .windows) return;

        const access = win32.THREAD_SUSPEND_RESUME | win32.THREAD_GET_CONTEXT | win32.THREAD_QUERY_INFORMATION;
        const h_thread = win32.OpenThread(access, .FALSE, tid) orelse return;
        defer std.os.windows.CloseHandle(h_thread);

        // Query CPU progress (preferring cycle-accurate `QueryThreadCycleTime` over 15.6 ms
        // scheduler-quantized `GetThreadTimes`) so idle/blocked threads never pollute profiles.
        var cur_work: u64 = 0;
        var got_work = win32.QueryThreadCycleTime(h_thread, &cur_work).toBool();
        if (!got_work) {
            var c_ft: std.os.windows.FILETIME = undefined;
            var e_ft: std.os.windows.FILETIME = undefined;
            var k_ft: std.os.windows.FILETIME = undefined;
            var u_ft: std.os.windows.FILETIME = undefined;
            if (win32.GetThreadTimes(h_thread, &c_ft, &e_ft, &k_ft, &u_ft).toBool()) {
                const k64 = (@as(u64, k_ft.dwHighDateTime) << 32) | k_ft.dwLowDateTime;
                const u64_t = (@as(u64, u_ft.dwHighDateTime) << 32) | u_ft.dwLowDateTime;
                cur_work = k64 +% u64_t;
                got_work = true;
            }
        }
        if (got_work) {
            if (!tracker.shouldSample(tid, cur_work, tick)) return;
        }

        var local_pcs: [max_stack_depth]usize = undefined;
        var depth: usize = 0;

        // --- STRICT DEADLOCK-FREE SUSPENDED WINDOW (ZERO ALLOCATIONS, ZERO LOCKS) ---
        if (win32.SuspendThread(h_thread) != 0xFFFFFFFF) {
            defer _ = win32.ResumeThread(h_thread);

            // Query `THREAD_BASIC_INFORMATION` while suspended (pure kernel syscall: zero user
            // locks, zero allocations) so the target thread cannot exit and unmap its TEB between
            // the liveness check and the stack read.
            var tbi: win32.THREAD_BASIC_INFORMATION = std.mem.zeroes(win32.THREAD_BASIC_INFORMATION);
            const tbi_ok = std.os.windows.ntdll.NtQueryInformationThread(
                h_thread,
                .BasicInformation,
                &tbi,
                @sizeOf(win32.THREAD_BASIC_INFORMATION),
                null,
            ) == .SUCCESS;

            if (tbi_ok and tbi.ExitStatus == .PENDING) {
                var ctx: std.os.windows.CONTEXT = std.mem.zeroes(std.os.windows.CONTEXT);
                ctx.ContextFlags = win32.context_flags;
                if (win32.GetThreadContext(h_thread, &ctx).toBool()) {
                    const regs = ctx.getRegs();
                    if (regs.ip != 0) {
                        var stack_lo: usize = 0;
                        var stack_hi: usize = 0;
                        if (tbi.TebBaseAddress) |teb_ptr| {
                            const teb_addr = @intFromPtr(teb_ptr);
                            if (teb_addr >= 0x10000 and (teb_addr & (@alignOf(usize) - 1)) == 0) {
                                // Read NT_TIB.{StackBase, StackLimit} as raw usize words so a
                                // zeroed slot during teardown never materializes a null non-optional
                                // pointer (UB).
                                const tib_words: *const [3]usize = @ptrFromInt(teb_addr);
                                stack_hi = tib_words[1];
                                stack_lo = tib_words[2];
                            }
                        }

                        if (stack_lo != 0 and stack_hi > stack_lo) {
                            depth = walkFramePointersBounded(regs.ip, regs.bp, regs.sp, stack_lo, stack_hi, &local_pcs);
                        } else {
                            // Without verified TEB bounds, record interrupted PC alone (zero AV risk).
                            local_pcs[0] = regs.ip;
                            depth = 1;
                        }
                    }
                }
            }
        }
        // --- END SUSPENDED WINDOW ---

        if (depth > 0) {
            recordSamplePcs(local_pcs[0..depth]);
        }
    }
};

// ============================================================================
// Lightweight Futex/Spin Mutex (Zero `std.Io` Dependency Inside Allocator)
// ============================================================================

/// Minimal 4-byte atomic mutex usable inside `Allocator.VTable` callbacks where no
/// `std.Io` handle is available. Uses `linux.futex` wait/wake on contention on Linux
/// and spin-hint fallback on other platforms.
const RawMutex = struct {
    /// `0` = unlocked, `1` = locked (uncontended), `2` = locked (contended).
    state: std.atomic.Value(u32) = .init(0),

    fn lock(self: *RawMutex) void {
        if (self.state.cmpxchgWeak(0, 1, .acquire, .monotonic) == null) return;
        self.lockSlow();
    }

    fn lockSlow(self: *RawMutex) void {
        if (builtin.os.tag == .linux) {
            const linux = std.os.linux;
            while (true) {
                var c = self.state.load(.monotonic);
                if (c == 0) {
                    if (self.state.cmpxchgWeak(0, 2, .acquire, .monotonic) == null) return;
                    continue;
                }
                if (c != 2) {
                    c = self.state.swap(2, .acquire);
                    if (c == 0) return;
                }
                _ = linux.futex_4arg(
                    &self.state.raw,
                    .{ .cmd = .WAIT, .private = true },
                    2,
                    null,
                );
            }
        } else {
            while (self.state.cmpxchgWeak(0, 1, .acquire, .monotonic) != null) {
                std.atomic.spinLoopHint();
            }
        }
    }

    fn unlock(self: *RawMutex) void {
        if (self.state.swap(0, .release) == 2) {
            if (builtin.os.tag == .linux) {
                const linux = std.os.linux;
                _ = linux.futex_3arg(
                    &self.state.raw,
                    .{ .cmd = .WAKE, .private = true },
                    1,
                );
            }
        }
    }
};

// ============================================================================
// Heap / Allocator Profiler (`AllocProfiler`)
// ============================================================================

/// Thread-safe `std.mem.Allocator` wrapper that tracks Go-style heap profiles per call stack.
///
/// Tracks all 4 standard Go pprof heap metrics:
/// 1. `alloc_objects` (`count`)
/// 2. `alloc_space` (`bytes`)
/// 3. `inuse_objects` (`count`)
/// 4. `inuse_space` (`bytes`)
///
/// Modes:
/// - `sample_rate == 0`: exact 100% accounting of every `alloc`, `resize`, `remap`, and `free`.
/// - `sample_rate > 0`: Go-style Poisson/geometric byte-interval sampling (e.g. `512 * 1024`)
///   using a deterministic integer xorshift64* PRNG with zero float dependency.
///
/// All internal tracking tables allocate directly from `backing`, never re-entering
/// `AllocProfiler`, guaranteeing freedom from infinite recursion.
pub const AllocProfiler = struct {
    /// Configuration for `AllocProfiler.init`.
    pub const Options = struct {
        /// `0` = exact 100% mode; `> 0` = average bytes between sampled allocations.
        sample_rate: usize = 0,
        /// Deterministic seed for Poisson byte-interval sampling (must be non-zero; 0 uses default).
        seed: u64 = 0x9e37_79b9_7f4a_7c15,
        /// Maximum stack frames recorded per allocation site (clamped to `1..max_stack_depth`).
        max_stack_depth: u32 = 32,
        /// Resolve PCs via lock-free native symbolization (ELF64 on Linux/BSDs, Mach-O 64 on
        /// macOS, PE/COFF + Exports on Windows) and process mapping discovery on `snapshot()`.
        symbolize: bool = true,
    };

    /// Aggregate heap counters across all recorded call stacks.
    pub const Totals = struct {
        alloc_objects: i64 = 0,
        alloc_space: i64 = 0,
        inuse_objects: i64 = 0,
        inuse_space: i64 = 0,
    };

    const StackRecord = struct {
        pc_start: u32,
        pc_len: u16,
        alloc_objects: i64 = 0,
        alloc_space: i64 = 0,
        inuse_objects: i64 = 0,
        inuse_space: i64 = 0,
    };

    const LiveAlloc = struct {
        stack_idx: u32,
        /// Actual byte size of the allocation (for resize/remap delta calculation).
        raw_size: usize,
        /// Attributed object count (1 in exact mode, upscaled in sampled mode).
        objects: i64,
        /// Attributed byte size (`raw_size` in exact mode, upscaled in sampled mode).
        attributed_size: i64,
    };

    const StackIndexCtx = struct {
        pc_pool: *const std.ArrayList(usize),
        records: *const std.ArrayList(StackRecord),

        pub fn hash(ctx: @This(), idx: u32) u64 {
            const r = ctx.records.items[idx];
            const pcs = ctx.pc_pool.items[r.pc_start..][0..r.pc_len];
            return std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(pcs));
        }

        pub fn eql(ctx: @This(), a: u32, b: u32) bool {
            const ra = ctx.records.items[a];
            const rb = ctx.records.items[b];
            return std.mem.eql(
                usize,
                ctx.pc_pool.items[ra.pc_start..][0..ra.pc_len],
                ctx.pc_pool.items[rb.pc_start..][0..rb.pc_len],
            );
        }
    };

    const StackSliceAdapter = struct {
        pc_pool: *const std.ArrayList(usize),
        records: *const std.ArrayList(StackRecord),

        pub fn hash(_: @This(), pcs: []const usize) u64 {
            return std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(pcs));
        }

        pub fn eql(ctx: @This(), pcs: []const usize, idx: u32) bool {
            const r = ctx.records.items[idx];
            return std.mem.eql(usize, pcs, ctx.pc_pool.items[r.pc_start..][0..r.pc_len]);
        }
    };

    backing: Allocator,
    options: Options,
    mutex: RawMutex = .{},
    rng_state: u64,
    next_sample_bytes: isize,
    start_real_ns: i64,
    start_mono_ns: i64,

    pc_pool: std.ArrayList(usize) = .empty,
    records: std.ArrayList(StackRecord) = .empty,
    stack_map: std.HashMapUnmanaged(u32, void, StackIndexCtx, std.hash_map.default_max_load_percentage) = .empty,
    live_allocs: std.AutoHashMapUnmanaged(usize, LiveAlloc) = .empty,

    /// Initializes an `AllocProfiler` wrapping `backing`.
    pub fn init(backing: Allocator, options: Options) AllocProfiler {
        const seed = if (options.seed == 0) 0x9e37_79b9_7f4a_7c15 else options.seed;
        const clocks = readClocksNs();
        var self: AllocProfiler = .{
            .backing = backing,
            .options = options,
            .rng_state = seed,
            .next_sample_bytes = 0,
            .start_real_ns = clocks.real_ns,
            .start_mono_ns = clocks.mono_ns,
        };
        if (options.sample_rate > 0) {
            self.next_sample_bytes = self.drawSampleInterval();
        }
        return self;
    }

    /// Releases all internal tracking tables back to `self.backing`.
    pub fn deinit(self: *AllocProfiler) void {
        self.mutex.lock();
        defer self.mutex.unlock();
        self.live_allocs.deinit(self.backing);
        self.stack_map.deinit(self.backing);
        self.records.deinit(self.backing);
        self.pc_pool.deinit(self.backing);
    }

    /// Returns the instrumented `std.mem.Allocator` interface.
    pub fn allocator(self: *AllocProfiler) Allocator {
        return .{
            .ptr = self,
            .vtable = &vtable,
        };
    }

    /// Saturating signed 64-bit addition implemented via `@addWithOverflow` so `AllocProfiler`
    /// compiles cleanly on self-hosted AArch64 backends that lack native `add_sat i64` lowering.
    inline fn addSatI64(a: i64, b: i64) i64 {
        const res = @addWithOverflow(a, b);
        if (res[1] != 0) {
            return if (b >= 0) std.math.maxInt(i64) else std.math.minInt(i64);
        }
        return res[0];
    }

    /// Returns aggregate `alloc_objects`, `alloc_space`, `inuse_objects`, and `inuse_space`.
    pub fn stats(self: *AllocProfiler) Totals {
        self.mutex.lock();
        defer self.mutex.unlock();

        var totals: Totals = .{};
        for (self.records.items) |r| {
            totals.alloc_objects = addSatI64(totals.alloc_objects, r.alloc_objects);
            totals.alloc_space = addSatI64(totals.alloc_space, r.alloc_space);
            totals.inuse_objects = addSatI64(totals.inuse_objects, r.inuse_objects);
            totals.inuse_space = addSatI64(totals.inuse_space, r.inuse_space);
        }
        return totals;
    }

    /// Builds a standard Go-compatible heap `Profile` snapshot containing all 4 sample types
    /// (`alloc_objects`, `alloc_space`, `inuse_objects`, `inuse_space`).
    ///
    /// Copies the stack records under the mutex and releases the lock before performing
    /// symbolization so concurrent allocations on other threads are never stalled by ELF I/O.
    pub fn snapshot(self: *AllocProfiler, gpa: Allocator) Allocator.Error!Profile {
        var records_copy: std.ArrayList(StackRecord) = .empty;
        defer records_copy.deinit(gpa);
        var pcs_copy: std.ArrayList(usize) = .empty;
        defer pcs_copy.deinit(gpa);

        {
            self.mutex.lock();
            defer self.mutex.unlock();
            try records_copy.appendSlice(gpa, self.records.items);
            try pcs_copy.appendSlice(gpa, self.pc_pool.items);
        }

        const now_clocks = readClocksNs();
        const duration_ns = @max(@as(i64, 1), now_clocks.mono_ns - self.start_mono_ns);

        var builder = try ProfileBuilder.init(gpa);
        errdefer builder.deinit();

        try builder.addSampleType("alloc_objects", "count");
        try builder.addSampleType("alloc_space", "bytes");
        try builder.addSampleType("inuse_objects", "count");
        try builder.addSampleType("inuse_space", "bytes");
        try builder.setPeriod("space", "bytes", if (self.options.sample_rate == 0) 1 else @intCast(self.options.sample_rate));
        builder.setTimeNanos(now_clocks.real_ns);
        builder.setDurationNanos(duration_ns);

        if (self.options.symbolize) {
            try populateSelfMappings(&builder);
        }

        var sym = Symbolizer.init(gpa, &builder, self.options.symbolize);
        defer sym.deinit();

        var loc_buf: [max_stack_depth]u64 = undefined;
        var total_groups: u64 = 0;

        for (records_copy.items) |r| {
            if (r.alloc_objects == 0 and r.inuse_objects == 0) continue;
            const pcs = pcs_copy.items[r.pc_start..][0..r.pc_len];
            for (pcs, 0..) |pc, k| {
                loc_buf[k] = try sym.resolveAddress(pc);
            }
            try builder.addSample(
                loc_buf[0..pcs.len],
                &.{ r.alloc_objects, r.alloc_space, r.inuse_objects, r.inuse_space },
            );
            total_groups += 1;
        }
        builder.total_samples = total_groups;

        return builder.finish();
    }

    /// Deterministic xorshift64* PRNG (zero float dependency).
    fn nextRand(self: *AllocProfiler) u64 {
        var x = self.rng_state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.rng_state = x;
        return x *% 2685821657736338717;
    }

    /// Draws an integer approximation of an exponential (Poisson inter-arrival) byte count
    /// with mean `sample_rate`, using zero floating-point operations:
    /// `-ln(U) = ln(2) * (-log2(U))`, where `-log2(U)` is approximated from `@clz(r)` plus
    /// 8 bits of linear mantissa interpolation.
    fn drawSampleInterval(self: *AllocProfiler) isize {
        const rate: u64 = @max(@as(u64, 1), @as(u64, self.options.sample_rate));
        const r = self.nextRand() | 1;
        // Integer part of -log2(U) in [0..63], scaled by 256 for 8-bit fractional precision.
        const lz: u64 = @clz(r);
        // Extract 8 bits below the leading 1 for smooth fractional interpolation.
        const shifted = r << @intCast(lz);
        const frac: u64 = 255 - ((shifted >> 55) & 0xff);
        const neg_log2_fp8: u64 = (lz << 8) + frac;
        // Multiply by ln(2) ≈ 177 / 256 (0.6914 vs 0.6931), clamped to at least 1 byte.
        const scaled: u128 = (@as(u128, rate) * @as(u128, neg_log2_fp8) * 177) >> 16;
        const clamped: u64 = @intCast(@min(@max(scaled, 1), @as(u128, std.math.maxInt(isize) / 2)));
        return @intCast(clamped);
    }

    /// Looks up or inserts `pcs` into `self.records` (caller must hold `self.mutex`).
    fn internStackLocked(self: *AllocProfiler, pcs: []const usize) ?u32 {
        const adapter: StackSliceAdapter = .{
            .pc_pool = &self.pc_pool,
            .records = &self.records,
        };
        if (self.stack_map.getKeyAdapted(pcs, adapter)) |idx| return idx;

        const pc_start: u32 = @intCast(self.pc_pool.items.len);
        self.pc_pool.appendSlice(self.backing, pcs) catch return null;
        const new_idx: u32 = @intCast(self.records.items.len);
        self.records.append(self.backing, .{
            .pc_start = pc_start,
            .pc_len = @intCast(pcs.len),
        }) catch {
            self.pc_pool.items.len = pc_start;
            return null;
        };
        self.stack_map.putContext(self.backing, new_idx, {}, .{
            .pc_pool = &self.pc_pool,
            .records = &self.records,
        }) catch {
            _ = self.records.pop();
            self.pc_pool.items.len = pc_start;
            return null;
        };
        return new_idx;
    }

    /// Computes the updated attributed byte size for a live allocation resized/remapped from
    /// `old_raw` bytes (currently attributed `old_attr` bytes) to `new_len` bytes.
    ///
    /// Why: in sampled mode, a small sampled allocation (e.g. 8 B with `objects = 65536` at
    /// `sample_rate = 512 KiB`) grown to 16 MiB must NOT multiply `objects * new_len` (which
    /// would overflow `i64` or attribute 1 TiB). Adding the raw growth delta (`new_len - old_raw`)
    /// when growing and scaling proportionally when shrinking is exact when `old_attr == old_raw`
    /// (exact mode) and overflow-free via `u128` clamping in sampled mode.
    fn computeResizedAttribution(old_raw: usize, old_attr: i64, new_len: usize) i64 {
        const max_i64: u128 = @intCast(std.math.maxInt(i64));
        const old_attr_u: u128 = @intCast(@max(@as(i64, 0), old_attr));
        if (new_len == 0) return 0;
        if (new_len >= old_raw) {
            const delta: u128 = @as(u128, new_len - old_raw);
            return @intCast(@min(old_attr_u + delta, max_i64));
        }
        if (old_raw == 0) return @intCast(@min(@as(u128, new_len), max_i64));
        const scaled: u128 = (old_attr_u * @as(u128, new_len)) / @as(u128, old_raw);
        return @intCast(@min(scaled, max_i64));
    }

    const vtable: Allocator.VTable = .{
        .alloc = allocFn,
        .resize = resizeFn,
        .remap = remapFn,
        .free = freeFn,
    };

    fn allocFn(ctx: *anyopaque, len: usize, alignment: std.mem.Alignment, ret_addr: usize) ?[*]u8 {
        const self: *AllocProfiler = @ptrCast(@alignCast(ctx));
        const ptr = self.backing.rawAlloc(len, alignment, ret_addr) orelse return null;
        if (len == 0) return ptr;

        const max_d: usize = @max(@as(usize, 1), @min(@as(usize, self.options.max_stack_depth), max_stack_depth));
        var pcs_buf: [max_stack_depth]usize = undefined;

        self.mutex.lock();
        defer self.mutex.unlock();

        const max_i64_u128: u128 = @intCast(std.math.maxInt(i64));
        var objects: i64 = 1;
        var attributed_size: i64 = @intCast(@min(@as(u128, len), max_i64_u128));

        if (self.options.sample_rate > 0) {
            self.next_sample_bytes -= @intCast(@min(len, std.math.maxInt(isize) / 2));
            if (self.next_sample_bytes > 0) {
                return ptr;
            }
            // Memoryless Poisson reset: a single O(1) draw avoids spinning `len / rate` times
            // under `self.mutex` when a large allocation exceeds `sample_rate`.
            self.next_sample_bytes = self.drawSampleInterval();
            const rate_u128: u128 = self.options.sample_rate;
            const len_u128: u128 = len;
            if (len_u128 < rate_u128) {
                const obj_u128 = @max(@as(u128, 1), (rate_u128 + (len_u128 >> 1)) / len_u128);
                const attr_u128 = obj_u128 * len_u128;
                objects = @intCast(@min(obj_u128, max_i64_u128));
                attributed_size = @intCast(@min(attr_u128, max_i64_u128));
            }
        }

        const my_fp = @frameAddress();
        const first_pc = if (ret_addr != 0) ret_addr -| 1 else @returnAddress() -| 1;
        // Advance one frame past `allocFn` so `allocFn`'s own return address is not duplicated
        // behind `first_pc` when walking caller frames.
        const start_fp = if (max_d > 1) callerFramePointer(my_fp) else 0;
        var depth = walkFramePointers(first_pc, start_fp, my_fp, pcs_buf[0..max_d]);
        if (depth == 0) {
            pcs_buf[0] = first_pc;
            depth = 1;
        }
        const stack_idx = self.internStackLocked(pcs_buf[0..depth]) orelse return ptr;

        self.live_allocs.put(self.backing, @intFromPtr(ptr), .{
            .stack_idx = stack_idx,
            .raw_size = len,
            .objects = objects,
            .attributed_size = attributed_size,
        }) catch return ptr;

        const rec = &self.records.items[stack_idx];
        rec.alloc_objects = addSatI64(rec.alloc_objects, objects);
        rec.alloc_space = addSatI64(rec.alloc_space, attributed_size);
        rec.inuse_objects = addSatI64(rec.inuse_objects, objects);
        rec.inuse_space = addSatI64(rec.inuse_space, attributed_size);
        return ptr;
    }

    fn resizeFn(
        ctx: *anyopaque,
        memory: []u8,
        alignment: std.mem.Alignment,
        new_len: usize,
        ret_addr: usize,
    ) bool {
        const self: *AllocProfiler = @ptrCast(@alignCast(ctx));
        if (!self.backing.rawResize(memory, alignment, new_len, ret_addr)) return false;

        self.mutex.lock();
        defer self.mutex.unlock();

        if (self.live_allocs.getPtr(@intFromPtr(memory.ptr))) |live| {
            const rec = &self.records.items[live.stack_idx];
            const old_attr = live.attributed_size;
            const new_attr = computeResizedAttribution(live.raw_size, old_attr, new_len);

            if (new_attr > old_attr) {
                const delta = new_attr - old_attr;
                rec.alloc_space = addSatI64(rec.alloc_space, delta);
                rec.inuse_space = addSatI64(rec.inuse_space, delta);
            } else if (old_attr > new_attr) {
                const delta = old_attr - new_attr;
                rec.inuse_space = @max(@as(i64, 0), rec.inuse_space - delta);
            }
            live.raw_size = new_len;
            live.attributed_size = new_attr;
        }
        return true;
    }

    fn remapFn(
        ctx: *anyopaque,
        memory: []u8,
        alignment: std.mem.Alignment,
        new_len: usize,
        ret_addr: usize,
    ) ?[*]u8 {
        const self: *AllocProfiler = @ptrCast(@alignCast(ctx));
        const old_addr = @intFromPtr(memory.ptr);

        // Remove the old pointer entry BEFORE calling `backing.rawRemap` so that if `rawRemap`
        // moves the allocation and another thread immediately reuses `old_addr`, we cannot
        // mistakenly remove the other thread's new `live_allocs` entry (pointer-reuse ABA).
        const saved_live: ?LiveAlloc = blk: {
            self.mutex.lock();
            defer self.mutex.unlock();
            break :blk if (self.live_allocs.fetchRemove(old_addr)) |kv| kv.value else null;
        };

        const new_ptr = self.backing.rawRemap(memory, alignment, new_len, ret_addr) orelse {
            if (saved_live) |live| {
                self.mutex.lock();
                defer self.mutex.unlock();
                self.live_allocs.put(self.backing, old_addr, live) catch {
                    const rec = &self.records.items[live.stack_idx];
                    rec.inuse_objects = @max(@as(i64, 0), rec.inuse_objects - live.objects);
                    rec.inuse_space = @max(@as(i64, 0), rec.inuse_space - live.attributed_size);
                };
            }
            return null;
        };

        if (saved_live) |orig| {
            self.mutex.lock();
            defer self.mutex.unlock();

            var live = orig;
            const rec = &self.records.items[live.stack_idx];
            const old_attr = live.attributed_size;
            const new_attr = computeResizedAttribution(live.raw_size, old_attr, new_len);

            if (new_attr > old_attr) {
                const delta = new_attr - old_attr;
                rec.alloc_space = addSatI64(rec.alloc_space, delta);
                rec.inuse_space = addSatI64(rec.inuse_space, delta);
            } else if (old_attr > new_attr) {
                const delta = old_attr - new_attr;
                rec.inuse_space = @max(@as(i64, 0), rec.inuse_space - delta);
            }
            live.raw_size = new_len;
            live.attributed_size = new_attr;

            self.live_allocs.put(self.backing, @intFromPtr(new_ptr), live) catch {
                // If tracking table OOMs, undo inuse attribution so stats never drift permanently.
                rec.inuse_objects = @max(@as(i64, 0), rec.inuse_objects - live.objects);
                rec.inuse_space = @max(@as(i64, 0), rec.inuse_space - live.attributed_size);
            };
        }
        return new_ptr;
    }

    fn freeFn(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, ret_addr: usize) void {
        const self: *AllocProfiler = @ptrCast(@alignCast(ctx));

        // Remove `memory.ptr` from `live_allocs` and decrement `inuse_*` BEFORE returning the
        // address to `backing.rawFree`, preventing another thread from reusing the address and
        // having its freshly-inserted tracking entry deleted (pointer-reuse ABA).
        {
            self.mutex.lock();
            defer self.mutex.unlock();

            if (self.live_allocs.fetchRemove(@intFromPtr(memory.ptr))) |kv| {
                const live = kv.value;
                const rec = &self.records.items[live.stack_idx];
                rec.inuse_objects = @max(@as(i64, 0), rec.inuse_objects - live.objects);
                rec.inuse_space = @max(@as(i64, 0), rec.inuse_space - live.attributed_size);
            }
        }

        self.backing.rawFree(memory, alignment, ret_addr);
    }
};
