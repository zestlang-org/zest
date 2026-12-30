/// A list of long file names, delimited by a LF character (0x0a).
/// This is stored as a single slice of bytes, as the header-names
/// point to the character index of a file name, rather than the index
/// in the list.
/// Points into `file_contents`.
long_file_names: RelativeSlice,

/// Parsed table of contents.
/// Each symbol name points to a list of all definition
/// sites within the current static archive.
toc: Toc,

/// Key points into `LazyArchive` `file_contents`.
/// Value is allocated with gpa.
const Toc = std.array_hash_map.String(std.ArrayList(u32));

const ARMAG = std.elf.ARMAG;
const ARFMAG = std.elf.ARFMAG;
const SYMNAME = std.elf.SYMNAME;
const STRNAME = std.elf.STRNAME;
const SYM64NAME = std.elf.SYM64NAME;

/// Maximum direct member filename length before spilling to the `//` table
/// (16-byte `Header.name` minus the mandatory trailing `/`).
const max_direct_name_len = 15;

/// Largest member body size representable in both the 10-byte ASCII
/// `Header.size` field and `Header.parsedSize()`'s `u32` return type.
/// Typed as `u64` so 32-bit hosts compile cleanly without truncation.
const max_member_size: u64 = std.math.maxInt(u32);

const RelativeSlice = struct {
    off: u32,
    len: u32,
};

const Header = extern struct {
    /// Member file name, sometimes / terminated.
    name: [16]u8,
    /// File date, decimal seconds since Epoch.
    date: [12]u8,
    /// User ID, in ASCII format.
    uid: [6]u8,
    /// Group ID, in ASCII format.
    gid: [6]u8,
    /// File mode, in ASCII octal.
    mode: [8]u8,
    /// File size, in ASCII decimal.
    size: [10]u8,
    /// Always contains ARFMAG.
    fmag: [2]u8,

    const NameOrIndex = union(enum) {
        name: []const u8,
        index: u32,
    };

    const InitName = union(enum) {
        symtab,
        strtab,
        direct: []const u8,
        strtab_off: u32,
    };

    /// Constructs a fixed 60-byte GNU/SysV `ar` header with space-padded ASCII
    /// metadata fields and deterministic zero timestamps/ownership.
    fn init(name_spec: InitName, mode: []const u8, size: u64) Header {
        assert(size <= max_member_size);
        var hdr: Header = undefined;
        @memset(mem.asBytes(&hdr), ' ');

        var name_w: std.Io.Writer = .fixed(&hdr.name);
        switch (name_spec) {
            .symtab => name_w.writeByte('/') catch unreachable,
            .strtab => name_w.writeAll("//") catch unreachable,
            .direct => |name| {
                assert(name.len <= max_direct_name_len);
                name_w.print("{s}/", .{name}) catch unreachable;
            },
            .strtab_off => |off| name_w.print("/{d}", .{off}) catch unreachable,
        }

        hdr.date[0] = '0';
        hdr.uid[0] = '0';
        hdr.gid[0] = '0';
        assert(mode.len <= hdr.mode.len);
        @memcpy(hdr.mode[0..mode.len], mode);

        var size_w: std.Io.Writer = .fixed(&hdr.size);
        size_w.print("{d}", .{size}) catch unreachable;

        hdr.fmag = ARFMAG.*;
        return hdr;
    }

    /// Decodes a GNU/SysV `ar` member name field into either a direct
    /// `/`-terminated name (`"foo.o/"`) or a `//` string-table offset (`"/0"`).
    /// Rejects bare `"/"` (empty name / symbol-table marker) and trailing
    /// characters after an interior slash (e.g. `"foo/0"`).
    fn nameOrIndex(archive: Header) !NameOrIndex {
        const value = getValue(&archive.name);
        const slash_index = mem.findScalar(u8, value, '/') orelse return error.MalformedArchive;
        if (slash_index == 0) {
            if (value.len == 1) return error.MalformedArchive;
            // Name offset into the `//` extended filename table follows the leading `/`.
            const index = try std.fmt.parseInt(u32, value[1..], 10);
            return .{ .index = index };
        }
        if (slash_index != value.len - 1) return error.MalformedArchive;
        // Name stored directly.
        return .{ .name = value };
    }

    fn parsedSize(archive: Header) !u32 {
        const value = mem.trim(u8, &archive.size, " ");
        return std.fmt.parseInt(u32, value, 10);
    }

    fn getValue(raw: []const u8) []const u8 {
        return mem.trimEnd(u8, raw, &[_]u8{@as(u8, 0x20)});
    }
};

pub fn deinit(archive: *Archive, gpa: Allocator) void {
    deinitToc(gpa, &archive.toc);
    archive.* = undefined;
}

fn deinitToc(gpa: Allocator, toc: *Toc) void {
    for (toc.values()) |*value| value.deinit(gpa);
    toc.deinit(gpa);
}

/// Parses the symbol table (`/` or `/SYM64/`) and optional extended filename
/// table (`//`) from a GNU/SysV `ar` archive buffer.
///
/// All bounds and header delimiters are validated before slicing so corrupt,
/// truncated, or non-archive inputs return structured errors instead of
/// panicking.
pub fn parse(gpa: Allocator, file_contents: []const u8) !Archive {
    if (file_contents.len < ARMAG.len or !mem.eql(u8, file_contents[0..ARMAG.len], ARMAG)) {
        return error.BadArchiveMagic;
    }

    var pos: usize = ARMAG.len;
    var toc: Toc = .empty;
    errdefer deinitToc(gpa, &toc);
    var long_file_names: RelativeSlice = .{ .off = 0, .len = 0 };

    if (pos == file_contents.len) {
        return .{
            .toc = toc,
            .long_file_names = long_file_names,
        };
    }

    if (file_contents.len - pos < @sizeOf(Header)) return error.UnexpectedEndOfFile;
    const header = mem.bytesAsValue(Header, file_contents[pos..][0..@sizeOf(Header)]);
    if (!mem.eql(u8, &header.fmag, ARFMAG)) return error.BadHeaderDelimiter;

    const symtab_ptr_size: ?usize = if (mem.eql(u8, &header.name, SYMNAME))
        4
    else if (mem.eql(u8, &header.name, SYM64NAME))
        8
    else
        null;

    if (symtab_ptr_size) |ptr_size| {
        pos += @sizeOf(Header);
        const sym_tab_size = try header.parsedSize();
        if (sym_tab_size < ptr_size or file_contents.len - pos < sym_tab_size) {
            return error.UnexpectedEndOfFile;
        }
        const sym_tab_end = pos + sym_tab_size;

        const num_symbols_u64: u64 = switch (ptr_size) {
            4 => mem.readInt(u32, file_contents[pos..][0..4], .big),
            8 => mem.readInt(u64, file_contents[pos..][0..8], .big),
            else => unreachable,
        };
        const num_symbols = std.math.cast(usize, num_symbols_u64) orelse return error.MalformedArchive;
        pos += ptr_size;

        const symbol_positions_size = std.math.mul(usize, ptr_size, num_symbols) catch return error.MalformedArchive;
        if (symbol_positions_size > sym_tab_size - ptr_size) return error.MalformedArchive;
        const positions_bytes = file_contents[pos..][0..symbol_positions_size];
        pos += symbol_positions_size;

        const sym_tab = file_contents[pos..sym_tab_end];
        var sym_tab_pos: usize = 0;
        for (0..num_symbols) |i| {
            if (sym_tab_pos >= sym_tab.len) return error.MalformedArchive;
            const remaining = sym_tab[sym_tab_pos..];
            const nul_idx = mem.findScalar(u8, remaining, 0) orelse return error.MalformedArchive;
            const name = remaining[0..nul_idx];
            sym_tab_pos += nul_idx + 1;
            if (name.len == 0) continue;

            const member_off: u32 = switch (ptr_size) {
                4 => mem.readInt(u32, positions_bytes[i * 4 ..][0..4], .big),
                8 => std.math.cast(u32, mem.readInt(u64, positions_bytes[i * 8 ..][0..8], .big)) orelse
                    return error.FileTooBig,
                else => unreachable,
            };

            const gop = try toc.getOrPut(gpa, name);
            if (!gop.found_existing) gop.value_ptr.* = .empty;
            try gop.value_ptr.append(gpa, member_off);
        }

        // GNU `ar` pads odd-sized members with a single byte so the following
        // member header always starts at an even file offset.
        pos = sym_tab_end;
        if (pos % 2 == 1 and pos < file_contents.len) pos += 1;
    }

    // Parse the optional `//` extended filename table if it immediately follows.
    if (pos < file_contents.len) {
        if (file_contents.len - pos < @sizeOf(Header)) return error.UnexpectedEndOfFile;
        const sub_header = mem.bytesAsValue(Header, file_contents[pos..][0..@sizeOf(Header)]);
        if (!mem.eql(u8, &sub_header.fmag, ARFMAG)) return error.BadHeaderDelimiter;
        if (mem.eql(u8, &sub_header.name, STRNAME)) {
            pos += @sizeOf(Header);
            const table_size = try sub_header.parsedSize();
            if (file_contents.len - pos < table_size) return error.UnexpectedEndOfFile;
            const table_off = std.math.cast(u32, pos) orelse return error.FileTooBig;
            long_file_names = .{
                .off = table_off,
                .len = table_size,
            };
        }
    }

    return .{
        .toc = toc,
        .long_file_names = long_file_names,
    };
}

/// Writes a GNU/SysV `ar` archive containing a single relocatable object member
/// and a 32-bit big-endian `/` symbol table mapping every entry in `symbols` to
/// that member's header offset.
///
/// Emits a `//` extended filename table automatically when `member_name` exceeds
/// the 15-byte direct header limit (e.g. `libcompiler_rt.o`), and pads every
/// odd-sized member body with `\n` so every header sits on an even byte offset.
pub fn writeSingleMember(
    gpa: Allocator,
    out: *std.ArrayList(u8),
    member_name: []const u8,
    object_bytes: []const u8,
    symbols: []const []const u8,
) (Allocator.Error || error{FileTooBig})!void {
    assert(member_name.len > 0);
    assert(mem.findAny(u8, member_name, "/\n\x00") == null);

    const num_symbols = std.math.cast(u32, symbols.len) orelse return error.FileTooBig;
    const needs_strtab = member_name.len > max_direct_name_len;

    // Accumulate all section sizes and offsets in `u64` with checked arithmetic
    // so neither 32-bit nor 64-bit hosts can wrap on oversized inputs, and bound
    // every member body by `max_member_size` (`u32`) so `Header.parsedSize()`
    // always round-trips.
    const symtab_offsets_len = std.math.mul(u64, @as(u64, num_symbols), 4) catch return error.FileTooBig;
    var symtab_body_len = std.math.add(u64, 4, symtab_offsets_len) catch return error.FileTooBig;
    for (symbols) |sym| {
        assert(mem.findScalar(u8, sym, 0) == null);
        const sym_entry_len = std.math.add(u64, sym.len, 1) catch return error.FileTooBig;
        symtab_body_len = std.math.add(u64, symtab_body_len, sym_entry_len) catch return error.FileTooBig;
    }
    if (symtab_body_len > max_member_size) return error.FileTooBig;
    const symtab_padded_len = mem.alignForward(u64, symtab_body_len, 2);

    const strtab_body_len: u64 = if (needs_strtab)
        std.math.add(u64, member_name.len, 2) catch return error.FileTooBig // "<name>/\n"
    else
        0;
    if (strtab_body_len > max_member_size) return error.FileTooBig;
    const strtab_padded_len = mem.alignForward(u64, strtab_body_len, 2);

    const obj_body_len: u64 = object_bytes.len;
    if (obj_body_len > max_member_size) return error.FileTooBig;
    const obj_padded_len = mem.alignForward(u64, obj_body_len, 2);

    var member_offset_u64 = std.math.add(u64, ARMAG.len + @sizeOf(Header), symtab_padded_len) catch return error.FileTooBig;
    if (needs_strtab) {
        const strtab_total = std.math.add(u64, @sizeOf(Header), strtab_padded_len) catch return error.FileTooBig;
        member_offset_u64 = std.math.add(u64, member_offset_u64, strtab_total) catch return error.FileTooBig;
    }
    const member_offset = std.math.cast(u32, member_offset_u64) orelse return error.FileTooBig;
    const member_total = std.math.add(u64, @sizeOf(Header), obj_padded_len) catch return error.FileTooBig;
    const total_len_u64 = std.math.add(u64, member_offset_u64, member_total) catch return error.FileTooBig;
    const total_len = std.math.cast(usize, total_len_u64) orelse return error.FileTooBig;

    const start_len = out.items.len;
    try out.ensureUnusedCapacity(gpa, total_len);

    // 1. Archive magic.
    out.appendSliceAssumeCapacity(ARMAG);

    // 2. 32-bit big-endian `/` symbol table.
    const symtab_hdr = Header.init(.symtab, "0", symtab_body_len);
    out.appendSliceAssumeCapacity(mem.asBytes(&symtab_hdr));
    mem.writeInt(u32, out.addManyAsArrayAssumeCapacity(4), num_symbols, .big);
    for (0..symbols.len) |_| {
        mem.writeInt(u32, out.addManyAsArrayAssumeCapacity(4), member_offset, .big);
    }
    for (symbols) |sym| {
        out.appendSliceAssumeCapacity(sym);
        out.appendAssumeCapacity(0);
    }
    if (symtab_body_len % 2 == 1) out.appendAssumeCapacity('\n');

    // 3. Optional `//` extended filename table for member names > 15 bytes.
    if (needs_strtab) {
        const strtab_hdr = Header.init(.strtab, "0", strtab_body_len);
        out.appendSliceAssumeCapacity(mem.asBytes(&strtab_hdr));
        out.appendSliceAssumeCapacity(member_name);
        out.appendSliceAssumeCapacity("/\n");
        if (strtab_body_len % 2 == 1) out.appendAssumeCapacity('\n');
    }

    assert(out.items.len == start_len + @as(usize, member_offset));

    // 4. Relocatable object member.
    const member_hdr = Header.init(
        if (needs_strtab) .{ .strtab_off = 0 } else .{ .direct = member_name },
        "644",
        obj_body_len,
    );
    out.appendSliceAssumeCapacity(mem.asBytes(&member_hdr));
    out.appendSliceAssumeCapacity(object_bytes);
    if (obj_body_len % 2 == 1) out.appendAssumeCapacity('\n');

    assert(out.items.len == start_len + total_len);
}

/// From a given file offset, starts reading for a file header.
/// When found, parses the object file into an `Object` and returns it.
pub fn parseObject(
    archive: Archive,
    wasm: *Wasm,
    file_contents: []const u8,
    object_offset: u32,
    path: Path,
    host_name: Wasm.OptionalString,
    scratch_space: *Object.ScratchSpace,
    must_link: bool,
    gc_sections: bool,
) !Object {
    const off: usize = object_offset;
    if (off > file_contents.len or file_contents.len - off < @sizeOf(Header)) {
        return error.UnexpectedEndOfFile;
    }
    const header = mem.bytesAsValue(Header, file_contents[off..][0..@sizeOf(Header)]);
    if (!mem.eql(u8, &header.fmag, ARFMAG)) return error.BadHeaderDelimiter;

    const name_or_index = try header.nameOrIndex();
    const object_name = switch (name_or_index) {
        .name => |name| mem.trimEnd(u8, name, "/"),
        .index => |index| n: {
            const table_off: usize = archive.long_file_names.off;
            const table_len: usize = archive.long_file_names.len;
            if (table_off > file_contents.len or file_contents.len - table_off < table_len or index >= table_len) {
                return error.MalformedArchive;
            }
            const long_file_names = file_contents[table_off..][0..table_len];
            const name = mem.sliceTo(long_file_names[index..], 0x0a);
            break :n mem.trimEnd(u8, name, "/");
        },
    };

    const object_file_size = try header.parsedSize();
    const contents_start = off + @sizeOf(Header);
    if (file_contents.len - contents_start < object_file_size) return error.UnexpectedEndOfFile;
    const contents = file_contents[contents_start..][0..object_file_size];

    return Object.parse(wasm, contents, path, object_name, host_name, scratch_space, must_link, gc_sections);
}

const Archive = @This();

const std = @import("std");
const assert = std.debug.assert;
const mem = std.mem;
const Allocator = std.mem.Allocator;
const Path = std.Build.Cache.Path;

const Wasm = @import("../Wasm.zig");
const Object = @import("Object.zig");

test "Wasm Archive parse rejects short and non-archive inputs without panic" {
    const testing = std.testing;
    try testing.expectError(error.BadArchiveMagic, parse(testing.allocator, ""));
    try testing.expectError(error.BadArchiveMagic, parse(testing.allocator, "short"));
    try testing.expectError(error.BadArchiveMagic, parse(testing.allocator, "\x00asm\x01\x00\x00\x00"));
    try testing.expectError(error.UnexpectedEndOfFile, parse(testing.allocator, ARMAG ++ "short"));

    // An archive with only magic and zero members is valid and yields an empty TOC.
    var empty_ar = try parse(testing.allocator, ARMAG);
    defer empty_ar.deinit(testing.allocator);
    try testing.expectEqual(@as(usize, 0), empty_ar.toc.count());
}

test "Wasm Archive writeSingleMember and parse round-trip (short name, odd sizes, multiple symbols)" {
    const testing = std.testing;
    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(testing.allocator);

    // Symbol table body size = 4 + 2*4 + 3 + 2 = 17 (odd -> tests 2-byte alignment padding).
    // Object payload size = 5 (odd -> tests trailing \n padding).
    const payload = "hello";
    try writeSingleMember(testing.allocator, &buf, "foo.o", payload, &.{ "ab", "c" });
    try testing.expectEqual(@as(usize, 0), buf.items.len % 2);

    var archive = try parse(testing.allocator, buf.items);
    defer archive.deinit(testing.allocator);

    try testing.expectEqual(@as(u32, 0), archive.long_file_names.len);
    try testing.expectEqual(@as(usize, 2), archive.toc.count());

    const ab_offs = archive.toc.get("ab").?;
    const c_offs = archive.toc.get("c").?;
    try testing.expectEqual(@as(usize, 1), ab_offs.items.len);
    try testing.expectEqual(@as(usize, 1), c_offs.items.len);
    try testing.expectEqual(ab_offs.items[0], c_offs.items[0]);

    const member_off = ab_offs.items[0];
    try testing.expectEqual(@as(u32, 0), member_off % 2);
    const hdr = mem.bytesAsValue(Header, buf.items[member_off..][0..@sizeOf(Header)]);
    try testing.expectEqualStrings(ARFMAG, &hdr.fmag);
    try testing.expectEqual(@as(u32, payload.len), try hdr.parsedSize());
    switch (try hdr.nameOrIndex()) {
        .name => |n| try testing.expectEqualStrings("foo.o/", n),
        .index => return error.TestUnexpectedResult,
    }
    try testing.expectEqualStrings(payload, buf.items[member_off + @sizeOf(Header) ..][0..payload.len]);
}

test "Wasm Archive writeSingleMember and parse round-trip (long name > 15 chars)" {
    const testing = std.testing;
    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(testing.allocator);

    // "libcompiler_rt.o" is 16 bytes (> 15), requiring the `//` extended filename table.
    const member_name = "libcompiler_rt.o";
    const payload = "\x00asm\x01\x00\x00\x00";
    try writeSingleMember(testing.allocator, &buf, member_name, payload, &.{ "__addtf3", "memcpy" });

    var archive = try parse(testing.allocator, buf.items);
    defer archive.deinit(testing.allocator);

    try testing.expect(archive.long_file_names.len >= member_name.len);
    try testing.expectEqual(@as(usize, 2), archive.toc.count());

    const member_off = archive.toc.get("memcpy").?.items[0];
    try testing.expectEqual(@as(u32, 0), member_off % 2);
    const hdr = mem.bytesAsValue(Header, buf.items[member_off..][0..@sizeOf(Header)]);
    const idx = switch (try hdr.nameOrIndex()) {
        .index => |i| i,
        .name => return error.TestUnexpectedResult,
    };
    const long_names = buf.items[archive.long_file_names.off..][0..archive.long_file_names.len];
    const resolved_name = mem.trimEnd(u8, mem.sliceTo(long_names[idx..], '\n'), "/");
    try testing.expectEqualStrings(member_name, resolved_name);
    try testing.expectEqualStrings(payload, buf.items[member_off + @sizeOf(Header) ..][0..payload.len]);
}

test "Wasm Archive writeSingleMember and parse round-trip (zero symbols)" {
    const testing = std.testing;
    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(testing.allocator);

    const payload = "\x00asm\x01\x00\x00\x00";
    try writeSingleMember(testing.allocator, &buf, "empty.o", payload, &.{});

    var archive = try parse(testing.allocator, buf.items);
    defer archive.deinit(testing.allocator);

    try testing.expectEqual(@as(usize, 0), archive.toc.count());
    try testing.expectEqual(@as(u32, 0), archive.long_file_names.len);
}

test "Wasm Archive parse catches corrupt sub-header delimiter and truncated symtab" {
    const testing = std.testing;
    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(testing.allocator);

    try writeSingleMember(testing.allocator, &buf, "libcompiler_rt.o", "1234", &.{"foo"});

    // Corrupt the `//` sub-header delimiter (regression test for checking `&header.fmag`
    // instead of `&sub_header.fmag`).
    const symtab_hdr = mem.bytesAsValue(Header, buf.items[ARMAG.len..][0..@sizeOf(Header)]);
    const symtab_size = try symtab_hdr.parsedSize();
    const sub_hdr_off = mem.alignForward(usize, ARMAG.len + @sizeOf(Header) + symtab_size, 2);
    buf.items[sub_hdr_off + @offsetOf(Header, "fmag")] = '!';
    try testing.expectError(error.BadHeaderDelimiter, parse(testing.allocator, buf.items));

    // Truncate inside the symbol table body.
    try testing.expectError(error.UnexpectedEndOfFile, parse(testing.allocator, buf.items[0 .. ARMAG.len + @sizeOf(Header) + 2]));
}

test "Wasm Archive writeSingleMember odd-length strtab padding (17-char member name)" {
    const testing = std.testing;
    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(testing.allocator);

    // 17-byte name -> `//` body is `"libcompiler_rt1.o/\n"` (19 bytes, odd),
    // which must be followed by a `\n` pad byte so the member header is even-aligned.
    const member_name = "libcompiler_rt1.o";
    comptime assert(member_name.len == 17);
    const payload = "abcd";
    try writeSingleMember(testing.allocator, &buf, member_name, payload, &.{"sym1"});
    try testing.expectEqual(@as(usize, 0), buf.items.len % 2);

    var archive = try parse(testing.allocator, buf.items);
    defer archive.deinit(testing.allocator);

    try testing.expectEqual(@as(u32, member_name.len + 2), archive.long_file_names.len);
    const pad_off = @as(usize, archive.long_file_names.off) + @as(usize, archive.long_file_names.len);
    try testing.expectEqual(@as(u8, '\n'), buf.items[pad_off]);

    const member_off = archive.toc.get("sym1").?.items[0];
    try testing.expectEqual(@as(u32, 0), member_off % 2);
    try testing.expectEqual(pad_off + 1, @as(usize, member_off));

    const hdr = mem.bytesAsValue(Header, buf.items[member_off..][0..@sizeOf(Header)]);
    try testing.expectEqualStrings(ARFMAG, &hdr.fmag);
    const idx = switch (try hdr.nameOrIndex()) {
        .index => |i| i,
        .name => return error.TestUnexpectedResult,
    };
    const long_names = buf.items[archive.long_file_names.off..][0..archive.long_file_names.len];
    const resolved_name = mem.trimEnd(u8, mem.sliceTo(long_names[idx..], '\n'), "/");
    try testing.expectEqualStrings(member_name, resolved_name);
    try testing.expectEqualStrings(payload, buf.items[member_off + @sizeOf(Header) ..][0..payload.len]);
}

test "Wasm Archive writeSingleMember exact 15-byte direct name boundary" {
    const testing = std.testing;
    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(testing.allocator);

    // 15 bytes + trailing `/` fills all 16 bytes of `Header.name` without emitting `//`.
    const member_name = "exactly_15_ch.o";
    comptime assert(member_name.len == max_direct_name_len);
    const payload = "wasm";
    try writeSingleMember(testing.allocator, &buf, member_name, payload, &.{"entry"});

    var archive = try parse(testing.allocator, buf.items);
    defer archive.deinit(testing.allocator);

    try testing.expectEqual(@as(u32, 0), archive.long_file_names.len);
    const member_off = archive.toc.get("entry").?.items[0];
    const hdr = mem.bytesAsValue(Header, buf.items[member_off..][0..@sizeOf(Header)]);
    try testing.expectEqualStrings(member_name ++ "/", &hdr.name);
    switch (try hdr.nameOrIndex()) {
        .name => |n| try testing.expectEqualStrings(member_name ++ "/", n),
        .index => return error.TestUnexpectedResult,
    }
    try testing.expectEqualStrings(payload, buf.items[member_off + @sizeOf(Header) ..][0..payload.len]);
}

test "Wasm Archive parse /SYM64/ symbol table" {
    const testing = std.testing;
    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(testing.allocator);

    const names = "sym_a\x00sym_b\x00";
    const symtab_body_len: usize = 8 + 2 * 8 + names.len;
    const symtab_padded_len = mem.alignForward(usize, symtab_body_len, 2);
    const member_off: u64 = ARMAG.len + @sizeOf(Header) + symtab_padded_len;

    try buf.appendSlice(testing.allocator, ARMAG);

    var sym64_hdr = Header.init(.symtab, "0", symtab_body_len);
    @memset(&sym64_hdr.name, ' ');
    @memcpy(sym64_hdr.name[0..SYM64NAME.len], SYM64NAME);
    try buf.appendSlice(testing.allocator, mem.asBytes(&sym64_hdr));

    var tmp: [8]u8 = undefined;
    mem.writeInt(u64, &tmp, 2, .big);
    try buf.appendSlice(testing.allocator, &tmp);
    mem.writeInt(u64, &tmp, member_off, .big);
    try buf.appendSlice(testing.allocator, &tmp);
    try buf.appendSlice(testing.allocator, &tmp);
    try buf.appendSlice(testing.allocator, names);
    if (symtab_body_len % 2 == 1) try buf.append(testing.allocator, '\n');

    const payload = "ok";
    const member_hdr = Header.init(.{ .direct = "m.o" }, "644", payload.len);
    try buf.appendSlice(testing.allocator, mem.asBytes(&member_hdr));
    try buf.appendSlice(testing.allocator, payload);

    var archive = try parse(testing.allocator, buf.items);
    defer archive.deinit(testing.allocator);

    try testing.expectEqual(@as(usize, 2), archive.toc.count());
    try testing.expectEqual(@as(u32, @intCast(member_off)), archive.toc.get("sym_a").?.items[0]);
    try testing.expectEqual(@as(u32, @intCast(member_off)), archive.toc.get("sym_b").?.items[0]);

    // A 64-bit member offset > maxInt(u32) must fail with FileTooBig rather than truncating.
    const first_off_pos = ARMAG.len + @sizeOf(Header) + 8;
    mem.writeInt(u64, buf.items[first_off_pos..][0..8], @as(u64, std.math.maxInt(u32)) + 1, .big);
    try testing.expectError(error.FileTooBig, parse(testing.allocator, buf.items));
}

test "Wasm Archive parse without / symbol table (direct member and leading // table)" {
    const testing = std.testing;

    // Case 1: archive starting directly with a regular member (no `/` or `//`).
    {
        var buf: std.ArrayList(u8) = .empty;
        defer buf.deinit(testing.allocator);

        const payload = "data";
        try buf.appendSlice(testing.allocator, ARMAG);
        const hdr = Header.init(.{ .direct = "only.o" }, "644", payload.len);
        try buf.appendSlice(testing.allocator, mem.asBytes(&hdr));
        try buf.appendSlice(testing.allocator, payload);

        var archive = try parse(testing.allocator, buf.items);
        defer archive.deinit(testing.allocator);

        try testing.expectEqual(@as(usize, 0), archive.toc.count());
        try testing.expectEqual(@as(u32, 0), archive.long_file_names.len);
    }

    // Case 2: archive starting directly with a `//` extended filename table.
    {
        var buf: std.ArrayList(u8) = .empty;
        defer buf.deinit(testing.allocator);

        const strtab = "very_long_member_name.o/\n";
        const payload = "data";
        try buf.appendSlice(testing.allocator, ARMAG);
        const strtab_hdr = Header.init(.strtab, "0", strtab.len);
        try buf.appendSlice(testing.allocator, mem.asBytes(&strtab_hdr));
        try buf.appendSlice(testing.allocator, strtab);
        if (strtab.len % 2 == 1) try buf.append(testing.allocator, '\n');

        const member_hdr = Header.init(.{ .strtab_off = 0 }, "644", payload.len);
        try buf.appendSlice(testing.allocator, mem.asBytes(&member_hdr));
        try buf.appendSlice(testing.allocator, payload);

        var archive = try parse(testing.allocator, buf.items);
        defer archive.deinit(testing.allocator);

        try testing.expectEqual(@as(usize, 0), archive.toc.count());
        try testing.expectEqual(@as(u32, ARMAG.len + @sizeOf(Header)), archive.long_file_names.off);
        try testing.expectEqual(@as(u32, strtab.len), archive.long_file_names.len);
    }
}

test "Wasm Archive rejects malformed nameOrIndex and malformed symtab" {
    const testing = std.testing;

    // Malformed `Header.nameOrIndex()`:
    // - `"foo/0"` has trailing characters after an interior slash (must NOT parse `"0"` as strtab index).
    // - `"/"` is a bare slash with no name or index.
    // - `"no_slash"` has no slash delimiter at all.
    for ([_][]const u8{ "foo/0", "/", "no_slash" }) |bad_name| {
        var hdr = Header.init(.symtab, "644", 0);
        @memset(&hdr.name, ' ');
        @memcpy(hdr.name[0..bad_name.len], bad_name);
        try testing.expectError(error.MalformedArchive, hdr.nameOrIndex());
    }

    // Malformed symtab: `num_symbols` claims more offset entries than fit in `sym_tab_size`.
    {
        var buf: std.ArrayList(u8) = .empty;
        defer buf.deinit(testing.allocator);

        try buf.appendSlice(testing.allocator, ARMAG);
        const hdr = Header.init(.symtab, "0", 8);
        try buf.appendSlice(testing.allocator, mem.asBytes(&hdr));
        var body: [8]u8 = undefined;
        mem.writeInt(u32, body[0..4], 10, .big); // 10 * 4 = 40 > (8 - 4)
        mem.writeInt(u32, body[4..8], 0, .big);
        try buf.appendSlice(testing.allocator, &body);

        try testing.expectError(error.MalformedArchive, parse(testing.allocator, buf.items));
    }

    // Malformed symtab: symbol name table missing NUL terminator.
    {
        var buf: std.ArrayList(u8) = .empty;
        defer buf.deinit(testing.allocator);

        const bad_names = "unterminated";
        const body_len = 4 + 4 + bad_names.len;
        try buf.appendSlice(testing.allocator, ARMAG);
        const hdr = Header.init(.symtab, "0", body_len);
        try buf.appendSlice(testing.allocator, mem.asBytes(&hdr));
        var counts: [8]u8 = undefined;
        mem.writeInt(u32, counts[0..4], 1, .big);
        mem.writeInt(u32, counts[4..8], 0, .big);
        try buf.appendSlice(testing.allocator, &counts);
        try buf.appendSlice(testing.allocator, bad_names);

        try testing.expectError(error.MalformedArchive, parse(testing.allocator, buf.items));
    }
}
