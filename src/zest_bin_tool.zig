//! `zest tool nm` & `zest tool objdump` — Zero-dependency native binary object
//! inspector and disassembler for ELF64, Mach-O 64-bit, and PE/COFF binaries.
//!
//! Why: Gives Zest developers instant `go tool nm` / `go tool objdump` muscle memory
//! for hunting code bloat, `.text.unlikely` cold splits, and inspecting emitted
//! x86_64/AArch64 assembly without depending on external binutils or LLVM tools.
//!
//! How:
//! - Parses ELF64 (`.symtab`/`.strtab` with `.dynsym`/`.dynstr` fallback), Mach-O
//!   64-bit (`LC_SEGMENT_64` + `LC_SYMTAB`), and PE/COFF (sections + COFF symbols +
//!   string table) into a flat, cache-friendly `BinaryImage` with strict checked
//!   arithmetic on every offset, stride, and count so malformed binaries return clean
//!   errors instead of panicking.
//! - Computes neighbor-address symbol sizes for formats without explicit symbol size
//!   fields (Mach-O, PE/COFF) in O(N log N) and maintains an address-sorted index for
//!   O(log N) branch/call/RIP-relative target symbol resolution during disassembly.
//! - Ships self-contained x86_64 (legacy/REX/VEX2/VEX3, ModRM/SIB/RIP-relative,
//!   ALU, control flow, SSE2/AVX/AVX2/FMA3) and AArch64 (branch, ALU, load/store,
//!   pair, FP) decoders with guaranteed forward progress on unknown opcodes.

const std = @import("std");
const builtin = @import("builtin");
const Io = std.Io;
const mem = std.mem;
const math = std.math;
const Allocator = mem.Allocator;

/// Maximum binary file size accepted by `zest tool nm` and `zest tool objdump` (512 MiB).
pub const max_binary_bytes: usize = 512 * 1024 * 1024;

/// Upper bound on section headers accepted during binary parsing.
pub const max_sections: usize = 65_536;

/// Upper bound on symbol table entries accepted during binary parsing.
pub const max_symbols: usize = 4 * 1024 * 1024;

/// Errors returned when parsing an object file or executable.
pub const ParseError = error{
    InvalidBinary,
    TruncatedBinary,
    UnsupportedFormat,
    BinaryTooLarge,
    TooManySections,
    TooManySymbols,
} || Allocator.Error;

/// Supported executable / object file container formats.
pub const Format = enum {
    elf64,
    macho64,
    pe_coff,

    /// Returns the lowercase machine-readable format name (used in `-json` output).
    pub fn name(self: Format) []const u8 {
        return switch (self) {
            .elf64 => "elf64",
            .macho64 => "macho64",
            .pe_coff => "pe_coff",
        };
    }
};

/// Target CPU instruction set architecture detected from the binary header.
pub const Arch = enum {
    x86_64,
    aarch64,
    unknown,

    /// Returns the lowercase machine-readable architecture name (used in `-json` output).
    pub fn name(self: Arch) []const u8 {
        return switch (self) {
            .x86_64 => "x86_64",
            .aarch64 => "aarch64",
            .unknown => "unknown",
        };
    }
};

/// Contiguous section metadata extracted from ELF64, Mach-O 64, or PE/COFF.
pub const Section = struct {
    name_start: u32,
    name_len: u32,
    vaddr: u64,
    size: u64,
    file_offset: u64,
    file_size: u64,
    is_exec: bool,
    is_writable: bool,
    is_alloc: bool,
    is_nobits: bool,
};

/// Flattened symbol record stored contiguously inside `BinaryImage.symbols`.
pub const Symbol = struct {
    addr: u64,
    size: u64,
    name_start: u32,
    name_len: u32,
    section_index: ?u32,
    kind: u8,
    is_func: bool,
    is_defined: bool,
};

/// Result of resolving a virtual address against defined symbols.
pub const ResolvedSymbol = struct {
    symbol_index: u32,
    offset: u64,
};

// ============================================================================
// Checked Binary Reading & Flat String Pool Helpers
// ============================================================================

/// Checked `a + b` returning `error.TruncatedBinary` on `u64` overflow.
fn checkedAdd(a: u64, b: u64) ParseError!u64 {
    const res = @addWithOverflow(a, b);
    if (res[1] != 0) return error.TruncatedBinary;
    return res[0];
}

/// Checked `a * b` returning `error.TruncatedBinary` on `u64` overflow.
fn checkedMul(a: u64, b: u64) ParseError!u64 {
    const res = @mulWithOverflow(a, b);
    if (res[1] != 0) return error.TruncatedBinary;
    return res[0];
}

/// Returns `bytes[offset .. offset + len]` after checking overflow and bounds.
fn checkedSlice(bytes: []const u8, offset: u64, len: u64) ParseError![]const u8 {
    const end = try checkedAdd(offset, len);
    if (end > bytes.len) return error.TruncatedBinary;
    return bytes[@intCast(offset)..@intCast(end)];
}

fn readU16Le(bytes: []const u8, offset: u64) ParseError!u16 {
    const s = try checkedSlice(bytes, offset, 2);
    return mem.readInt(u16, s[0..2], .little);
}

fn readI16Le(bytes: []const u8, offset: u64) ParseError!i16 {
    const s = try checkedSlice(bytes, offset, 2);
    return mem.readInt(i16, s[0..2], .little);
}

fn readU32Le(bytes: []const u8, offset: u64) ParseError!u32 {
    const s = try checkedSlice(bytes, offset, 4);
    return mem.readInt(u32, s[0..4], .little);
}

fn readU64Le(bytes: []const u8, offset: u64) ParseError!u64 {
    const s = try checkedSlice(bytes, offset, 8);
    return mem.readInt(u64, s[0..8], .little);
}

/// Extracts a NUL-terminated string starting at `offset` inside `table`.
fn readCString(table: []const u8, offset: u64) ParseError![]const u8 {
    if (offset >= table.len) return error.TruncatedBinary;
    const start: usize = @intCast(offset);
    const end = mem.indexOfScalarPos(u8, table, start, 0) orelse return error.TruncatedBinary;
    return table[start..end];
}

/// Trims trailing NUL padding from a fixed-width section or symbol name field.
fn trimFixedName(raw: []const u8) []const u8 {
    const end = mem.indexOfScalar(u8, raw, 0) orelse raw.len;
    return raw[0..end];
}

/// Flat contiguous string storage used during parsing so `BinaryImage` makes zero
/// per-symbol heap allocations and frees all names in a single slice release.
const StringPool = struct {
    buf: std.ArrayList(u8) = .empty,

    const Span = struct {
        start: u32,
        len: u32,
    };

    fn deinit(self: *StringPool, gpa: Allocator) void {
        self.buf.deinit(gpa);
    }

    fn append(self: *StringPool, gpa: Allocator, s: []const u8) ParseError!Span {
        const start64: u64 = self.buf.items.len;
        const end64 = try checkedAdd(start64, s.len);
        if (end64 > math.maxInt(u32)) return error.BinaryTooLarge;
        try self.buf.appendSlice(gpa, s);
        return .{
            .start = @intCast(start64),
            .len = @intCast(s.len),
        };
    }
};

// ============================================================================
// BinaryImage — Shared Bounded ELF64 / Mach-O 64 / PE/COFF Parser
// ============================================================================

/// Parsed, flat representation of an ELF64, Mach-O 64, or PE/COFF binary.
///
/// Borrows `raw` for on-demand section code slicing during disassembly while owning
/// flat `sections`, `symbols`, `addr_order`, and `string_pool` buffers.
pub const BinaryImage = struct {
    gpa: Allocator,
    raw: []const u8,
    format: Format,
    arch: Arch,
    /// True for relocatable object files (`ET_REL`, Mach-O `MH_OBJECT`, raw COFF `.obj`,
    /// or binaries with multiple allocated sections overlapping at `vaddr == 0`) where
    /// target symbol resolution must stay scoped to the current function's section.
    is_relocatable: bool = false,
    sections: []Section,
    symbols: []Symbol,
    /// Indices of defined symbols into `symbols`, sorted by `(addr, !is_func, index)`.
    addr_order: []u32,
    /// Flat contiguous UTF-8 byte storage backing all section and symbol names.
    string_pool: []u8,

    /// Parses an ELF64, Mach-O 64-bit, or PE/COFF binary buffer with strict bounds
    /// and integer overflow checking.
    pub fn parse(gpa: Allocator, bytes: []const u8) ParseError!BinaryImage {
        if (bytes.len > max_binary_bytes) return error.BinaryTooLarge;
        if (bytes.len < 4) return error.TruncatedBinary;

        // ELF magic: 0x7f 'E' 'L' 'F'
        if (mem.eql(u8, bytes[0..4], "\x7fELF")) {
            return parseElf64(gpa, bytes);
        }

        // Mach-O 64-bit little-endian (MH_MAGIC_64 = 0xfeedfacf) or unsupported Mach-O variants
        const magic32 = mem.readInt(u32, bytes[0..4], .little);
        if (magic32 == 0xfeedfacf) {
            return parseMachO64(gpa, bytes);
        }
        if (magic32 == 0xfeedface or magic32 == 0xcffaedfe or magic32 == 0xcefaedfe or
            magic32 == 0xbebafeca or magic32 == 0xcafebabe)
        {
            return error.UnsupportedFormat;
        }

        // PE ("MZ") or raw COFF (.obj for AMD64 / ARM64)
        if (bytes[0] == 'M' and bytes[1] == 'Z') {
            return parsePeCoff(gpa, bytes, true);
        }
        const magic16 = mem.readInt(u16, bytes[0..2], .little);
        if (magic16 == 0x8664 or magic16 == 0xaa64) {
            return parsePeCoff(gpa, bytes, false);
        }

        return error.InvalidBinary;
    }

    /// Releases all flat buffers owned by this `BinaryImage`.
    pub fn deinit(self: *BinaryImage) void {
        self.gpa.free(self.sections);
        self.gpa.free(self.symbols);
        self.gpa.free(self.addr_order);
        self.gpa.free(self.string_pool);
        self.* = undefined;
    }

    /// Returns the name of section `sec_idx`, or `"-"` if `null`.
    pub fn sectionName(self: *const BinaryImage, sec_idx: ?u32) []const u8 {
        const idx = sec_idx orelse return "-";
        if (idx >= self.sections.len) return "-";
        const sec = self.sections[idx];
        return self.string_pool[sec.name_start..][0..sec.name_len];
    }

    /// Returns the name of `sym`.
    pub fn symbolName(self: *const BinaryImage, sym: Symbol) []const u8 {
        return self.string_pool[sym.name_start..][0..sym.name_len];
    }

    /// Returns the file-backed byte slice for section `sec_idx`, or `null` if NOBITS or OOB.
    pub fn sectionBytes(self: *const BinaryImage, sec_idx: u32) ?[]const u8 {
        if (sec_idx >= self.sections.len) return null;
        const sec = self.sections[sec_idx];
        if (sec.is_nobits or sec.file_size == 0) return null;
        const end = checkedAdd(sec.file_offset, sec.file_size) catch return null;
        if (end > self.raw.len) return null;
        return self.raw[@intCast(sec.file_offset)..@intCast(end)];
    }

    /// Resolves `addr` to the nearest preceding defined symbol via O(log N) binary search.
    /// Prefers exact matches and avoids attributing addresses far outside a sized symbol.
    pub fn resolveSymbol(self: *const BinaryImage, addr: u64) ?ResolvedSymbol {
        if (self.addr_order.len == 0) return null;

        // Upper-bound binary search: first index whose symbol address > addr.
        var lo: usize = 0;
        var hi: usize = self.addr_order.len;
        while (lo < hi) {
            const mid = lo + (hi - lo) / 2;
            const sym = self.symbols[self.addr_order[mid]];
            if (sym.addr <= addr) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        if (lo == 0) return null;

        // Walk back across any aliases sharing the same address to pick the best primary
        // symbol (preferring functions / first in addr_order).
        var idx = lo - 1;
        const match_addr = self.symbols[self.addr_order[idx]].addr;
        while (idx > 0 and self.symbols[self.addr_order[idx - 1]].addr == match_addr) {
            idx -= 1;
        }

        const sym_idx = self.addr_order[idx];
        const sym = self.symbols[sym_idx];
        const offset = addr - sym.addr;

        // Exact hit always resolves. For interior offsets, require the address to lie
        // within the symbol's extent (if sized) or within the same section.
        if (offset == 0) {
            return .{ .symbol_index = sym_idx, .offset = 0 };
        }
        if (sym.size > 0) {
            if (offset < sym.size) {
                return .{ .symbol_index = sym_idx, .offset = offset };
            }
            return null;
        }
        if (sym.section_index) |sec_idx| {
            const sec = self.sections[sec_idx];
            const sec_end = checkedAdd(sec.vaddr, sec.size) catch return null;
            if (addr >= sec.vaddr and addr < sec_end) {
                return .{ .symbol_index = sym_idx, .offset = offset };
            }
        }
        return null;
    }

    /// Resolves `addr` to the nearest preceding defined symbol restricted to
    /// `section_index`. Used for relocatable object files (`ET_REL`, Mach-O `MH_OBJECT`,
    /// raw COFF `.obj`) where multiple sections share `vaddr == 0`, preventing
    /// cross-section symbol misattribution during disassembly.
    pub fn resolveSymbolInSection(self: *const BinaryImage, addr: u64, section_index: u32) ?ResolvedSymbol {
        if (self.addr_order.len == 0 or section_index >= self.sections.len) return null;

        // Upper-bound binary search: first index whose symbol address > addr.
        var lo: usize = 0;
        var hi: usize = self.addr_order.len;
        while (lo < hi) {
            const mid = lo + (hi - lo) / 2;
            if (self.symbols[self.addr_order[mid]].addr <= addr) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        if (lo == 0) return null;

        // Walk backwards to locate the nearest preceding symbol in `section_index`,
        // then continue across any same-address aliases in `section_index` to pick
        // the primary symbol (earliest in `addr_order`).
        var i = lo;
        var best_sym_idx: ?u32 = null;
        var match_addr: u64 = 0;
        while (i > 0) {
            i -= 1;
            const sym_idx = self.addr_order[i];
            const sym = self.symbols[sym_idx];
            if (best_sym_idx != null and sym.addr < match_addr) break;
            if (sym.section_index != section_index) continue;
            best_sym_idx = sym_idx;
            match_addr = sym.addr;
        }

        const sym_idx = best_sym_idx orelse return null;
        const sym = self.symbols[sym_idx];
        const offset = addr - sym.addr;

        if (offset == 0) {
            return .{ .symbol_index = sym_idx, .offset = 0 };
        }
        if (sym.size > 0) {
            if (offset < sym.size) {
                return .{ .symbol_index = sym_idx, .offset = offset };
            }
            return null;
        }
        const sec = self.sections[section_index];
        const sec_end = checkedAdd(sec.vaddr, sec.size) catch return null;
        if (addr >= sec.vaddr and addr < sec_end) {
            return .{ .symbol_index = sym_idx, .offset = offset };
        }
        return null;
    }

    /// Maps a function symbol's code bytes inside its owning section.
    /// If an ELF function has `size == 0` (common for hand-written asm labels), infers
    /// its span up to the next defined symbol in the same section.
    fn symbolCodeSlice(self: *const BinaryImage, sym: Symbol) ?[]const u8 {
        const sec_idx = sym.section_index orelse return null;
        if (sec_idx >= self.sections.len) return null;
        const sec = self.sections[sec_idx];
        const sec_bytes = self.sectionBytes(sec_idx) orelse return null;
        if (sym.addr < sec.vaddr) return null;
        const rel_off = sym.addr - sec.vaddr;
        if (rel_off >= sec_bytes.len) return null;

        var span_len: u64 = sym.size;
        if (span_len == 0) {
            // Infer end via O(log N) upper-bound binary search for the next strictly
            // greater defined symbol in the same section.
            const sec_end = checkedAdd(sec.vaddr, sec_bytes.len) catch return null;
            var lo: usize = 0;
            var hi: usize = self.addr_order.len;
            while (lo < hi) {
                const mid = lo + (hi - lo) / 2;
                if (self.symbols[self.addr_order[mid]].addr <= sym.addr) {
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            }
            var next_addr = sec_end;
            for (self.addr_order[lo..]) |other_idx| {
                const other = self.symbols[other_idx];
                if (other.section_index == sec_idx) {
                    next_addr = @min(next_addr, other.addr);
                    break;
                }
            }
            span_len = next_addr - sym.addr;
        }

        const avail: u64 = sec_bytes.len - @as(usize, @intCast(rel_off));
        const clamped = @min(span_len, avail);
        if (clamped == 0) return null;
        const start: usize = @intCast(rel_off);
        return sec_bytes[start .. start + @as(usize, @intCast(clamped))];
    }
};

/// Builds the address-sorted defined-symbol index table used by `resolveSymbol` and
/// `symbolCodeSlice`.
fn buildAddrOrder(gpa: Allocator, symbols: []const Symbol) Allocator.Error![]u32 {
    var order: std.ArrayList(u32) = .empty;
    errdefer order.deinit(gpa);

    var count: usize = 0;
    for (symbols) |sym| {
        if (sym.is_defined) count += 1;
    }
    try order.ensureTotalCapacity(gpa, count);
    for (symbols, 0..) |sym, i| {
        if (sym.is_defined) order.appendAssumeCapacity(@intCast(i));
    }

    const Ctx = struct {
        syms: []const Symbol,
        pub fn lessThan(ctx: @This(), a: u32, b: u32) bool {
            const sa = ctx.syms[a];
            const sb = ctx.syms[b];
            if (sa.addr != sb.addr) return sa.addr < sb.addr;
            if (sa.is_func != sb.is_func) return sa.is_func;
            if (sa.size != sb.size) return sa.size > sb.size;
            return a < b;
        }
    };
    mem.sort(u32, order.items, Ctx{ .syms = symbols }, Ctx.lessThan);
    return order.toOwnedSlice(gpa);
}

/// Computes symbol sizes from neighbor addresses within each section in O(N log N).
/// Used for Mach-O and PE/COFF, whose symbol tables omit explicit byte sizes.
/// Aliases sharing an identical address receive the distance to the next strictly
/// greater symbol in the same section (or to the section end).
fn computeNeighborSymbolSizes(gpa: Allocator, sections: []const Section, symbols: []Symbol) Allocator.Error!void {
    var indices: std.ArrayList(u32) = .empty;
    defer indices.deinit(gpa);

    for (symbols, 0..) |sym, i| {
        if (sym.is_defined and sym.section_index != null) {
            try indices.append(gpa, @intCast(i));
        }
    }
    if (indices.items.len == 0) return;

    const Ctx = struct {
        syms: []const Symbol,
        pub fn lessThan(ctx: @This(), a: u32, b: u32) bool {
            const sa = ctx.syms[a];
            const sb = ctx.syms[b];
            const sec_a = sa.section_index.?;
            const sec_b = sb.section_index.?;
            if (sec_a != sec_b) return sec_a < sec_b;
            if (sa.addr != sb.addr) return sa.addr < sb.addr;
            return a < b;
        }
    };
    mem.sort(u32, indices.items, Ctx{ .syms = symbols }, Ctx.lessThan);

    // Reverse scan per section in O(N) so alias runs share the exact next distinct address.
    // Symbols outside `[sec.vaddr, sec_end)` receive size 0 and never update `prev_addr` so
    // an out-of-section symbol cannot inflate the inferred size of an in-section neighbor.
    var i: usize = indices.items.len;
    var cur_sec: ?u32 = null;
    var next_distinct_addr: u64 = 0;
    var prev_addr: u64 = 0;
    var has_in_sec = false;

    while (i > 0) {
        i -= 1;
        const sym_idx = indices.items[i];
        const sec_idx = symbols[sym_idx].section_index.?;
        const sec = sections[sec_idx];
        const sec_end = checkedAdd(sec.vaddr, sec.size) catch sec.vaddr;
        const addr = symbols[sym_idx].addr;

        if (cur_sec == null or cur_sec.? != sec_idx) {
            cur_sec = sec_idx;
            next_distinct_addr = sec_end;
            prev_addr = sec_end;
            has_in_sec = false;
        }

        if (addr < sec.vaddr or addr >= sec_end) {
            symbols[sym_idx].size = 0;
            continue;
        }

        if (!has_in_sec) {
            has_in_sec = true;
            next_distinct_addr = sec_end;
            prev_addr = addr;
        } else if (addr < prev_addr) {
            next_distinct_addr = @min(prev_addr, sec_end);
            prev_addr = addr;
        }

        symbols[sym_idx].size = next_distinct_addr - addr;
    }
}

/// Returns true when at least two allocated non-empty sections overlap at `vaddr == 0`,
/// indicating an unlinked/relocatable layout where virtual addresses are section-local.
fn hasOverlappingZeroVaddrSections(sections: []const Section) bool {
    var count: usize = 0;
    for (sections) |sec| {
        if (sec.is_alloc and sec.vaddr == 0 and sec.size > 0) {
            count += 1;
            if (count >= 2) return true;
        }
    }
    return false;
}

/// Classifies a defined section symbol into its standard `nm` single-letter type code.
fn classifySectionKind(sec: Section, is_global: bool, is_weak: bool) u8 {
    if (is_weak) return 'W';
    const base: u8 = if (sec.is_exec)
        'T'
    else if (sec.is_nobits)
        'B'
    else if (sec.is_writable)
        'D'
    else if (sec.is_alloc)
        'R'
    else
        'N';
    return if (is_global) base else std.ascii.toLower(base);
}

// ----------------------------------------------------------------------------
// ELF64 Parser
// ----------------------------------------------------------------------------

fn parseElf64(gpa: Allocator, bytes: []const u8) ParseError!BinaryImage {
    if (bytes.len < 64) return error.TruncatedBinary;
    if (bytes[4] != 2 or bytes[5] != 1) return error.UnsupportedFormat; // Require ELFCLASS64 + ELFDATA2LSB

    const e_type = try readU16Le(bytes, 16);
    const e_machine = try readU16Le(bytes, 18);
    const arch: Arch = switch (e_machine) {
        62 => .x86_64,
        183 => .aarch64,
        else => .unknown,
    };

    const e_shoff = try readU64Le(bytes, 40);
    const e_shentsize = try readU16Le(bytes, 58);
    const e_shnum_raw = try readU16Le(bytes, 60);
    const e_shstrndx_raw = try readU16Le(bytes, 62);

    var sections: std.ArrayList(Section) = .empty;
    errdefer sections.deinit(gpa);
    var symbols: std.ArrayList(Symbol) = .empty;
    errdefer symbols.deinit(gpa);
    var pool: StringPool = .{};
    errdefer pool.deinit(gpa);

    if (e_shoff != 0) {
        if (e_shentsize < 64) return error.InvalidBinary;

        const SHT_NULL = 0;
        const SHT_SYMTAB = 2;
        const SHT_NOBITS = 8;
        const SHT_DYNSYM = 11;
        const SHT_SYMTAB_SHNDX = 18;

        // Resolve ELF extended section count / shstrtab index if needed.
        var shnum: u64 = e_shnum_raw;
        var shstrndx: u64 = e_shstrndx_raw;
        if (shnum == 0) {
            shnum = try readU64Le(bytes, try checkedAdd(e_shoff, 32));
        }
        if (shnum > max_sections) return error.TooManySections;

        const sh_table_bytes = try checkedMul(shnum, e_shentsize);
        _ = try checkedSlice(bytes, e_shoff, sh_table_bytes);

        if (shstrndx == 0xffff and shnum > 0) {
            shstrndx = try readU32Le(bytes, try checkedAdd(e_shoff, 40));
        }

        // Locate .shstrtab bytes if present.
        var shstrtab: []const u8 = &.{};
        if (shstrndx != 0) {
            if (shstrndx >= shnum) return error.InvalidBinary;
            const shstr_hdr_off = try checkedAdd(e_shoff, try checkedMul(shstrndx, e_shentsize));
            const shstr_type = try readU32Le(bytes, try checkedAdd(shstr_hdr_off, 4));
            if (shstr_type == SHT_NULL or shstr_type == SHT_NOBITS) return error.InvalidBinary;
            const shstr_off = try readU64Le(bytes, try checkedAdd(shstr_hdr_off, 24));
            const shstr_size = try readU64Le(bytes, try checkedAdd(shstr_hdr_off, 32));
            shstrtab = try checkedSlice(bytes, shstr_off, shstr_size);
        }

        try sections.ensureTotalCapacity(gpa, @intCast(shnum));

        const SymtabInfo = struct {
            sec_index: u32,
            off: u64,
            size: u64,
            entsize: u64,
            link: u32,
        };
        const ShndxInfo = struct {
            off: u64,
            size: u64,
            entsize: u64,
            link: u32,
        };
        var symtab_info: ?SymtabInfo = null;
        var dynsym_info: ?SymtabInfo = null;
        var shndx_infos: std.ArrayList(ShndxInfo) = .empty;
        defer shndx_infos.deinit(gpa);

        var si: u64 = 0;
        while (si < shnum) : (si += 1) {
            const hdr_off = try checkedAdd(e_shoff, try checkedMul(si, e_shentsize));
            const sh_name = try readU32Le(bytes, hdr_off);
            const sh_type = try readU32Le(bytes, try checkedAdd(hdr_off, 4));
            const sh_flags = try readU64Le(bytes, try checkedAdd(hdr_off, 8));
            const sh_addr = try readU64Le(bytes, try checkedAdd(hdr_off, 16));
            const sh_offset = try readU64Le(bytes, try checkedAdd(hdr_off, 24));
            const sh_size = try readU64Le(bytes, try checkedAdd(hdr_off, 32));
            const sh_link = try readU32Le(bytes, try checkedAdd(hdr_off, 40));
            const sh_entsize = try readU64Le(bytes, try checkedAdd(hdr_off, 56));

            const is_null = sh_type == SHT_NULL;
            const is_nobits = sh_type == SHT_NOBITS;
            if (!is_null and !is_nobits) {
                _ = try checkedSlice(bytes, sh_offset, sh_size);
            }

            const name_slice = if (shstrtab.len > 0 and sh_name > 0)
                try readCString(shstrtab, sh_name)
            else
                "";
            const name_span = try pool.append(gpa, name_slice);

            sections.appendAssumeCapacity(.{
                .name_start = name_span.start,
                .name_len = name_span.len,
                .vaddr = sh_addr,
                .size = sh_size,
                .file_offset = sh_offset,
                .file_size = if (is_null or is_nobits) 0 else sh_size,
                .is_exec = (sh_flags & 0x4) != 0,
                .is_writable = (sh_flags & 0x1) != 0,
                .is_alloc = (sh_flags & 0x2) != 0,
                .is_nobits = is_nobits,
            });

            if (sh_type == SHT_SYMTAB) {
                symtab_info = .{ .sec_index = @intCast(si), .off = sh_offset, .size = sh_size, .entsize = sh_entsize, .link = sh_link };
            } else if (sh_type == SHT_DYNSYM) {
                dynsym_info = .{ .sec_index = @intCast(si), .off = sh_offset, .size = sh_size, .entsize = sh_entsize, .link = sh_link };
            } else if (sh_type == SHT_SYMTAB_SHNDX) {
                try shndx_infos.append(gpa, .{ .off = sh_offset, .size = sh_size, .entsize = sh_entsize, .link = sh_link });
            }
        }

        // Prefer full .symtab; fall back to .dynsym when stripped.
        if (symtab_info orelse dynsym_info) |st| {
            if (st.entsize < 24 or st.size % st.entsize != 0) return error.InvalidBinary;
            const sym_count = st.size / st.entsize;
            if (sym_count > max_symbols) return error.TooManySymbols;
            if (st.link == 0 or st.link >= sections.items.len) return error.InvalidBinary;

            const str_hdr_off = try checkedAdd(e_shoff, try checkedMul(st.link, e_shentsize));
            const str_sh_type = try readU32Le(bytes, try checkedAdd(str_hdr_off, 4));
            if (str_sh_type == SHT_NULL or str_sh_type == SHT_NOBITS) return error.InvalidBinary;
            const str_sec = sections.items[st.link];
            const strtab = try checkedSlice(bytes, str_sec.file_offset, str_sec.file_size);

            // Locate optional SHT_SYMTAB_SHNDX table linked to the chosen symbol table
            // so symbols with st_shndx == SHN_XINDEX resolve their 32-bit section index.
            var symtab_shndx: ?[]const u8 = null;
            for (shndx_infos.items) |info| {
                if (info.link == st.sec_index) {
                    if ((info.entsize != 0 and info.entsize != 4) or info.size % 4 != 0) {
                        return error.InvalidBinary;
                    }
                    symtab_shndx = try checkedSlice(bytes, info.off, info.size);
                    break;
                }
            }

            const STB_LOCAL = 0;
            const STB_WEAK = 2;
            const STT_NOTYPE = 0;
            const STT_FUNC = 2;
            const STT_SECTION = 3;
            const STT_FILE = 4;
            const STT_GNU_IFUNC = 10;
            const SHN_UNDEF: u16 = 0;
            const SHN_LORESERVE: u16 = 0xff00;
            const SHN_ABS: u16 = 0xfff1;
            const SHN_COMMON: u16 = 0xfff2;
            const SHN_XINDEX: u16 = 0xffff;

            var idx: u64 = 1; // Skip STN_UNDEF at index 0
            while (idx < sym_count) : (idx += 1) {
                const ent_off = try checkedAdd(st.off, try checkedMul(idx, st.entsize));
                const st_name = try readU32Le(bytes, ent_off);
                const st_info = (try checkedSlice(bytes, try checkedAdd(ent_off, 4), 1))[0];
                const st_shndx = try readU16Le(bytes, try checkedAdd(ent_off, 6));
                const st_value = try readU64Le(bytes, try checkedAdd(ent_off, 8));
                const st_size = try readU64Le(bytes, try checkedAdd(ent_off, 16));

                const bind = st_info >> 4;
                const st_type = st_info & 0x0f;
                if (st_type == STT_SECTION or st_type == STT_FILE) continue;
                if (st_name == 0) continue;

                const sym_name = try readCString(strtab, st_name);
                if (sym_name.len == 0) continue;

                var sec_idx: ?u32 = null;
                var kind: u8 = '?';
                var is_defined = false;
                var is_func = false;

                if (st_shndx == SHN_UNDEF) {
                    kind = if (bind == STB_WEAK) 'w' else 'U';
                } else if (st_shndx == SHN_ABS) {
                    is_defined = true;
                    kind = if (bind == STB_LOCAL) 'a' else 'A';
                } else if (st_shndx == SHN_COMMON) {
                    is_defined = true;
                    kind = 'C';
                } else {
                    const resolved_shndx: u32 = if (st_shndx == SHN_XINDEX) blk: {
                        const shndx_bytes = symtab_shndx orelse return error.InvalidBinary;
                        const shndx_off = try checkedMul(idx, 4);
                        if (try checkedAdd(shndx_off, 4) > shndx_bytes.len) return error.InvalidBinary;
                        const ext = try readU32Le(shndx_bytes, shndx_off);
                        if (ext == 0 or ext >= sections.items.len) return error.InvalidBinary;
                        break :blk ext;
                    } else if (st_shndx >= SHN_LORESERVE) {
                        // Reserved special section indices (0xff00..0xffff) must never
                        // index directly into `sections` even when `shnum > 0xff00`.
                        continue;
                    } else if (st_shndx < sections.items.len) blk: {
                        break :blk st_shndx;
                    } else {
                        continue;
                    };

                    const sec = sections.items[resolved_shndx];
                    sec_idx = resolved_shndx;
                    is_defined = true;
                    kind = classifySectionKind(sec, bind != STB_LOCAL, bind == STB_WEAK);
                    is_func = st_type == STT_FUNC or st_type == STT_GNU_IFUNC or
                        (sec.is_exec and st_type == STT_NOTYPE and st_size > 0);
                }

                const name_span = try pool.append(gpa, sym_name);
                try symbols.append(gpa, .{
                    .addr = st_value,
                    .size = st_size,
                    .name_start = name_span.start,
                    .name_len = name_span.len,
                    .section_index = sec_idx,
                    .kind = kind,
                    .is_func = is_func,
                    .is_defined = is_defined,
                });
            }
        }
    }

    const is_relocatable = (e_type == 1) or hasOverlappingZeroVaddrSections(sections.items);
    const addr_order = try buildAddrOrder(gpa, symbols.items);
    errdefer gpa.free(addr_order);
    const owned_sections = try sections.toOwnedSlice(gpa);
    errdefer gpa.free(owned_sections);
    const owned_symbols = try symbols.toOwnedSlice(gpa);
    errdefer gpa.free(owned_symbols);
    const owned_strings = try pool.buf.toOwnedSlice(gpa);

    return .{
        .gpa = gpa,
        .raw = bytes,
        .format = .elf64,
        .arch = arch,
        .is_relocatable = is_relocatable,
        .sections = owned_sections,
        .symbols = owned_symbols,
        .addr_order = addr_order,
        .string_pool = owned_strings,
    };
}

// ----------------------------------------------------------------------------
// Mach-O 64-bit Parser
// ----------------------------------------------------------------------------

fn parseMachO64(gpa: Allocator, bytes: []const u8) ParseError!BinaryImage {
    if (bytes.len < 32) return error.TruncatedBinary;

    const cputype = try readU32Le(bytes, 4);
    const arch: Arch = switch (cputype) {
        0x01000007 => .x86_64,
        0x0100000c => .aarch64,
        else => .unknown,
    };
    const filetype = try readU32Le(bytes, 12);
    const ncmds = try readU32Le(bytes, 16);
    const sizeofcmds = try readU32Le(bytes, 20);
    const cmds_end = try checkedAdd(32, sizeofcmds);
    if (cmds_end > bytes.len) return error.TruncatedBinary;

    var sections: std.ArrayList(Section) = .empty;
    errdefer sections.deinit(gpa);
    var symbols: std.ArrayList(Symbol) = .empty;
    errdefer symbols.deinit(gpa);
    var pool: StringPool = .{};
    errdefer pool.deinit(gpa);

    const SymtabCmd = struct {
        symoff: u32,
        nsyms: u32,
        stroff: u32,
        strsize: u32,
    };
    var symtab_cmd: ?SymtabCmd = null;

    var cmd_off: u64 = 32;
    var ci: u32 = 0;
    while (ci < ncmds) : (ci += 1) {
        if (try checkedAdd(cmd_off, 8) > cmds_end) return error.TruncatedBinary;
        const cmd = try readU32Le(bytes, cmd_off);
        const cmdsize = try readU32Le(bytes, try checkedAdd(cmd_off, 4));
        if (cmdsize < 8) return error.InvalidBinary;
        const next_cmd_off = try checkedAdd(cmd_off, cmdsize);
        if (next_cmd_off > cmds_end) return error.TruncatedBinary;

        if (cmd == 0x19) { // LC_SEGMENT_64
            if (cmdsize < 72) return error.TruncatedBinary;
            const initprot = try readU32Le(bytes, try checkedAdd(cmd_off, 60));
            const nsects = try readU32Le(bytes, try checkedAdd(cmd_off, 64));
            if (try checkedAdd(sections.items.len, nsects) > max_sections) return error.TooManySections;

            const sects_bytes = try checkedMul(nsects, 80);
            if (try checkedAdd(72, sects_bytes) > cmdsize) return error.TruncatedBinary;

            try sections.ensureUnusedCapacity(gpa, nsects);
            var si: u32 = 0;
            while (si < nsects) : (si += 1) {
                const sec_hdr_off = try checkedAdd(try checkedAdd(cmd_off, 72), try checkedMul(si, 80));
                const sectname = trimFixedName(try checkedSlice(bytes, sec_hdr_off, 16));
                const segname = trimFixedName(try checkedSlice(bytes, try checkedAdd(sec_hdr_off, 16), 16));
                const sec_addr = try readU64Le(bytes, try checkedAdd(sec_hdr_off, 32));
                const sec_size = try readU64Le(bytes, try checkedAdd(sec_hdr_off, 40));
                const sec_fileoff = try readU32Le(bytes, try checkedAdd(sec_hdr_off, 48));
                const sec_flags = try readU32Le(bytes, try checkedAdd(sec_hdr_off, 64));

                const sec_type = sec_flags & 0xff;
                // S_ZEROFILL (0x01), S_GB_ZEROFILL (0x0c), S_THREAD_LOCAL_ZEROFILL (0x12)
                const is_nobits = sec_type == 0x01 or sec_type == 0x0c or sec_type == 0x12;
                if (!is_nobits and sec_size > 0) {
                    _ = try checkedSlice(bytes, sec_fileoff, sec_size);
                }

                const is_exec = (sec_flags & 0x80000400) != 0; // PURE_INSTRUCTIONS | SOME_INSTRUCTIONS
                const is_writable = (initprot & 2) != 0 or
                    mem.eql(u8, segname, "__DATA") or mem.eql(u8, segname, "__DATA_CONST");

                const name_span = try pool.append(gpa, sectname);
                sections.appendAssumeCapacity(.{
                    .name_start = name_span.start,
                    .name_len = name_span.len,
                    .vaddr = sec_addr,
                    .size = sec_size,
                    .file_offset = sec_fileoff,
                    .file_size = if (is_nobits) 0 else sec_size,
                    .is_exec = is_exec,
                    .is_writable = is_writable,
                    .is_alloc = true,
                    .is_nobits = is_nobits,
                });
            }
        } else if (cmd == 0x02) { // LC_SYMTAB
            if (cmdsize < 24) return error.TruncatedBinary;
            symtab_cmd = .{
                .symoff = try readU32Le(bytes, try checkedAdd(cmd_off, 8)),
                .nsyms = try readU32Le(bytes, try checkedAdd(cmd_off, 12)),
                .stroff = try readU32Le(bytes, try checkedAdd(cmd_off, 16)),
                .strsize = try readU32Le(bytes, try checkedAdd(cmd_off, 20)),
            };
        }

        cmd_off = next_cmd_off;
    }

    if (symtab_cmd) |sc| {
        if (sc.nsyms > max_symbols) return error.TooManySymbols;
        const sym_bytes_len = try checkedMul(sc.nsyms, 16);
        _ = try checkedSlice(bytes, sc.symoff, sym_bytes_len);
        const strtab = try checkedSlice(bytes, sc.stroff, sc.strsize);

        var si: u32 = 0;
        while (si < sc.nsyms) : (si += 1) {
            const off = try checkedAdd(sc.symoff, try checkedMul(si, 16));
            const n_strx = try readU32Le(bytes, off);
            const n_type = (try checkedSlice(bytes, try checkedAdd(off, 4), 1))[0];
            const n_sect = (try checkedSlice(bytes, try checkedAdd(off, 5), 1))[0];
            const n_value = try readU64Le(bytes, try checkedAdd(off, 8));

            // Skip STAB debug records.
            if ((n_type & 0xe0) != 0) continue;
            if (n_strx == 0) continue;

            const sym_name = try readCString(strtab, n_strx);
            if (sym_name.len == 0) continue;

            const is_ext = (n_type & 0x01) != 0;
            const kind_bits = n_type & 0x0e;

            var sec_idx: ?u32 = null;
            var kind: u8 = '?';
            var is_defined = false;
            var is_func = false;

            if (kind_bits == 0x00) { // N_UNDF
                if (is_ext and n_value != 0) {
                    is_defined = true;
                    kind = 'C';
                } else {
                    kind = 'U';
                }
            } else if (kind_bits == 0x02) { // N_ABS
                is_defined = true;
                kind = if (is_ext) 'A' else 'a';
            } else if (kind_bits == 0x0e) { // N_SECT
                if (n_sect == 0 or n_sect > sections.items.len) return error.InvalidBinary;
                const sidx: u32 = n_sect - 1;
                const sec = sections.items[sidx];
                sec_idx = sidx;
                is_defined = true;
                kind = classifySectionKind(sec, is_ext, false);
                is_func = sec.is_exec;
            } else {
                continue;
            }

            const name_span = try pool.append(gpa, sym_name);
            try symbols.append(gpa, .{
                .addr = n_value,
                .size = 0,
                .name_start = name_span.start,
                .name_len = name_span.len,
                .section_index = sec_idx,
                .kind = kind,
                .is_func = is_func,
                .is_defined = is_defined,
            });
        }
    }

    try computeNeighborSymbolSizes(gpa, sections.items, symbols.items);

    const is_relocatable = (filetype == 1) or hasOverlappingZeroVaddrSections(sections.items);
    const addr_order = try buildAddrOrder(gpa, symbols.items);
    errdefer gpa.free(addr_order);
    const owned_sections = try sections.toOwnedSlice(gpa);
    errdefer gpa.free(owned_sections);
    const owned_symbols = try symbols.toOwnedSlice(gpa);
    errdefer gpa.free(owned_symbols);
    const owned_strings = try pool.buf.toOwnedSlice(gpa);

    return .{
        .gpa = gpa,
        .raw = bytes,
        .format = .macho64,
        .arch = arch,
        .is_relocatable = is_relocatable,
        .sections = owned_sections,
        .symbols = owned_symbols,
        .addr_order = addr_order,
        .string_pool = owned_strings,
    };
}

// ----------------------------------------------------------------------------
// PE/COFF Parser
// ----------------------------------------------------------------------------

fn parsePeCoff(gpa: Allocator, bytes: []const u8, has_dos_header: bool) ParseError!BinaryImage {
    var coff_off: u64 = 0;
    if (has_dos_header) {
        if (bytes.len < 0x40) return error.TruncatedBinary;
        const pe_off: u64 = try readU32Le(bytes, 0x3c);
        const sig = try checkedSlice(bytes, pe_off, 4);
        if (!mem.eql(u8, sig, "PE\x00\x00")) return error.InvalidBinary;
        coff_off = try checkedAdd(pe_off, 4);
    }

    // 20-byte COFF FileHeader
    _ = try checkedSlice(bytes, coff_off, 20);
    const machine = try readU16Le(bytes, coff_off);
    const num_sections = try readU16Le(bytes, try checkedAdd(coff_off, 2));
    const symtab_off: u64 = try readU32Le(bytes, try checkedAdd(coff_off, 8));
    const num_symbols: u64 = try readU32Le(bytes, try checkedAdd(coff_off, 12));
    const opt_hdr_size: u64 = try readU16Le(bytes, try checkedAdd(coff_off, 16));

    if (num_sections > max_sections) return error.TooManySections;
    if (num_symbols > max_symbols) return error.TooManySymbols;

    const arch: Arch = switch (machine) {
        0x8664 => .x86_64,
        0xaa64 => .aarch64,
        else => .unknown,
    };

    const opt_off = try checkedAdd(coff_off, 20);
    var image_base: u64 = 0;
    if (opt_hdr_size > 0) {
        _ = try checkedSlice(bytes, opt_off, opt_hdr_size);
        if (opt_hdr_size >= 2) {
            const opt_magic = try readU16Le(bytes, opt_off);
            if (opt_magic == 0x020b and opt_hdr_size >= 32) { // PE32+
                image_base = try readU64Le(bytes, try checkedAdd(opt_off, 24));
            } else if (opt_magic == 0x010b and opt_hdr_size >= 32) { // PE32
                image_base = try readU32Le(bytes, try checkedAdd(opt_off, 28));
            }
        }
    }

    // Validate COFF symbol table + optional trailing COFF string table.
    var strtab: []const u8 = &.{};
    if (symtab_off != 0 and num_symbols > 0) {
        const symtab_len = try checkedMul(num_symbols, 18);
        const symtab_end = try checkedAdd(symtab_off, symtab_len);
        if (symtab_end > bytes.len) return error.TruncatedBinary;
        if (try checkedAdd(symtab_end, 4) <= bytes.len) {
            const strtab_size: u64 = try readU32Le(bytes, symtab_end);
            if (strtab_size < 4) return error.InvalidBinary;
            strtab = try checkedSlice(bytes, symtab_end, strtab_size);
        }
    }

    var sections: std.ArrayList(Section) = .empty;
    errdefer sections.deinit(gpa);
    var symbols: std.ArrayList(Symbol) = .empty;
    errdefer symbols.deinit(gpa);
    var pool: StringPool = .{};
    errdefer pool.deinit(gpa);

    // Parse Section Headers (40 bytes each).
    const sec_table_off = try checkedAdd(opt_off, opt_hdr_size);
    _ = try checkedSlice(bytes, sec_table_off, try checkedMul(num_sections, 40));
    try sections.ensureTotalCapacity(gpa, num_sections);

    var si: u16 = 0;
    while (si < num_sections) : (si += 1) {
        const sh_off = try checkedAdd(sec_table_off, try checkedMul(si, 40));
        const raw_name = try checkedSlice(bytes, sh_off, 8);
        const name_slice = if (raw_name[0] == '/' and strtab.len > 4) blk: {
            const digits = trimFixedName(raw_name[1..]);
            const str_off = std.fmt.parseInt(u64, digits, 10) catch return error.InvalidBinary;
            if (str_off < 4) return error.InvalidBinary;
            break :blk try readCString(strtab, str_off);
        } else trimFixedName(raw_name);

        const virt_size: u64 = try readU32Le(bytes, try checkedAdd(sh_off, 8));
        const virt_addr: u64 = try readU32Le(bytes, try checkedAdd(sh_off, 12));
        const raw_size: u64 = try readU32Le(bytes, try checkedAdd(sh_off, 16));
        const raw_ptr: u64 = try readU32Le(bytes, try checkedAdd(sh_off, 20));
        const chars = try readU32Le(bytes, try checkedAdd(sh_off, 36));

        const is_nobits = ((chars & 0x00000080) != 0 and raw_size == 0) or raw_ptr == 0;
        if (!is_nobits and raw_size > 0) {
            _ = try checkedSlice(bytes, raw_ptr, raw_size);
        }

        const vaddr = try checkedAdd(image_base, virt_addr);
        const name_span = try pool.append(gpa, name_slice);
        sections.appendAssumeCapacity(.{
            .name_start = name_span.start,
            .name_len = name_span.len,
            .vaddr = vaddr,
            .size = if (virt_size != 0) virt_size else raw_size,
            .file_offset = raw_ptr,
            .file_size = if (is_nobits) 0 else raw_size,
            .is_exec = (chars & 0x20000000) != 0,
            .is_writable = (chars & 0x80000000) != 0,
            .is_alloc = true,
            .is_nobits = is_nobits,
        });
    }

    // Parse COFF Symbol Table (18 bytes per entry + auxiliary records).
    if (symtab_off != 0 and num_symbols > 0) {
        var idx: u64 = 0;
        while (idx < num_symbols) {
            const ent_off = try checkedAdd(symtab_off, try checkedMul(idx, 18));
            const ent = try checkedSlice(bytes, ent_off, 18);
            const aux_count: u64 = ent[17];
            const next_idx = try checkedAdd(idx, try checkedAdd(1, aux_count));
            if (next_idx > num_symbols) return error.TruncatedBinary;
            defer idx = next_idx;

            const value: u64 = mem.readInt(u32, ent[8..12], .little);
            const sec_num = try readI16Le(bytes, try checkedAdd(ent_off, 12));
            const sym_type = mem.readInt(u16, ent[14..16], .little);
            const storage_class = ent[16];

            // Skip FILE (103) and DEBUG (-2) symbols.
            if (storage_class == 103 or sec_num == -2) continue;

            const zero_prefix = mem.readInt(u32, ent[0..4], .little);
            const sym_name = if (zero_prefix == 0) blk: {
                const str_off: u64 = mem.readInt(u32, ent[4..8], .little);
                if (str_off < 4 or strtab.len < 4) return error.InvalidBinary;
                break :blk try readCString(strtab, str_off);
            } else trimFixedName(ent[0..8]);

            if (sym_name.len == 0) continue;

            // Skip COFF section-definition static symbols (value == 0, aux > 0, name == section name).
            if (storage_class == 3 and value == 0 and aux_count > 0 and sec_num >= 1) {
                const sidx: usize = @intCast(sec_num - 1);
                if (sidx < sections.items.len) {
                    const sec = sections.items[sidx];
                    const sec_name = pool.buf.items[sec.name_start..][0..sec.name_len];
                    if (mem.eql(u8, sym_name, sec_name)) continue;
                }
            }

            const is_external = storage_class == 2; // IMAGE_SYM_CLASS_EXTERNAL
            var sec_idx: ?u32 = null;
            var addr: u64 = value;
            var kind: u8 = '?';
            var is_defined = false;
            var is_func = false;

            if (sec_num == 0) {
                if (value != 0) {
                    is_defined = true;
                    kind = 'C';
                } else {
                    kind = 'U';
                }
            } else if (sec_num == -1) {
                is_defined = true;
                kind = if (is_external) 'A' else 'a';
            } else if (sec_num >= 1) {
                const sidx: u32 = @intCast(sec_num - 1);
                if (sidx >= sections.items.len) return error.InvalidBinary;
                const sec = sections.items[sidx];
                sec_idx = sidx;
                addr = try checkedAdd(sec.vaddr, value);
                is_defined = true;
                kind = classifySectionKind(sec, is_external, false);
                is_func = ((sym_type >> 4) == 2) or sec.is_exec;
            } else {
                continue;
            }

            const name_span = try pool.append(gpa, sym_name);
            try symbols.append(gpa, .{
                .addr = addr,
                .size = 0,
                .name_start = name_span.start,
                .name_len = name_span.len,
                .section_index = sec_idx,
                .kind = kind,
                .is_func = is_func,
                .is_defined = is_defined,
            });
        }
    }

    try computeNeighborSymbolSizes(gpa, sections.items, symbols.items);

    const is_relocatable = (!has_dos_header and opt_hdr_size == 0) or hasOverlappingZeroVaddrSections(sections.items);
    const addr_order = try buildAddrOrder(gpa, symbols.items);
    errdefer gpa.free(addr_order);
    const owned_sections = try sections.toOwnedSlice(gpa);
    errdefer gpa.free(owned_sections);
    const owned_symbols = try symbols.toOwnedSlice(gpa);
    errdefer gpa.free(owned_symbols);
    const owned_strings = try pool.buf.toOwnedSlice(gpa);

    return .{
        .gpa = gpa,
        .raw = bytes,
        .format = .pe_coff,
        .arch = arch,
        .is_relocatable = is_relocatable,
        .sections = owned_sections,
        .symbols = owned_symbols,
        .addr_order = addr_order,
        .string_pool = owned_strings,
    };
}

// ============================================================================
// Shared CLI & JSON Helpers
// ============================================================================

/// Errors returned while parsing `nm` or `objdump` CLI flags.
pub const CliError = error{
    UnknownFlag,
    InvalidFlagValue,
    MissingBinaryPath,
    UnexpectedExtraArg,
};

/// Writes `s` as an RFC 8259 JSON string literal including surrounding quotes.
fn writeJsonString(w: *Io.Writer, s: []const u8) Io.Writer.Error!void {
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

/// Reads a binary file from `path` with a strict `max_binary_bytes` cap.
fn readBinaryFile(gpa: Allocator, io: Io, path: []const u8) ![]u8 {
    if (std.fs.path.isAbsolute(path)) {
        var file = try Io.Dir.openFileAbsolute(io, path, .{});
        defer file.close(io);
        var rbuf: [8192]u8 = undefined;
        var fr = file.reader(io, &rbuf);
        return try fr.interface.allocRemaining(gpa, .limited(max_binary_bytes));
    }
    return try Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(max_binary_bytes));
}

// ============================================================================
// `zest tool nm`
// ============================================================================

/// Sort order for `zest tool nm` output.
pub const NmSortMode = enum {
    name,
    addr,
    size,
    none,
};

/// Parsed CLI options for `zest tool nm`.
pub const NmOptions = struct {
    sort: NmSortMode = .name,
    show_size: bool = false,
    show_section: bool = false,
    filter: ?[]const u8 = null,
    limit: ?usize = null,
    json: bool = false,
    help: bool = false,
    binary_path: ?[]const u8 = null,
};

const usage_nm =
    \\Usage: zest tool nm [options] <binary>
    \\
    \\List symbols and byte sizes from ELF64, Mach-O 64-bit, and PE/COFF binaries.
    \\
    \\Options:
    \\  -sort=addr|name|size|none  Sort order (default: name; size sorts largest-first)
    \\  -size                      Show symbol byte sizes (implied by -sort=size)
    \\  -section, -S               Show section name (e.g. .text, .text.unlikely)
    \\  -s=<substr>, -filter=<str> Filter symbols whose name contains <substr>
    \\  -n=<count>, -top=<count>   Limit output to the first <count> symbols
    \\  -json                      Emit structured JSON output
    \\  --                         End of options
    \\  -h, -help, --help          Print this help and exit
    \\
;

fn parseSortMode(val: []const u8) CliError!NmSortMode {
    if (mem.eql(u8, val, "name")) return .name;
    if (mem.eql(u8, val, "addr") or mem.eql(u8, val, "address")) return .addr;
    if (mem.eql(u8, val, "size")) return .size;
    if (mem.eql(u8, val, "none")) return .none;
    return error.InvalidFlagValue;
}

/// Parses `zest tool nm` arguments without side effects.
pub fn parseNmArgs(args: []const []const u8) CliError!NmOptions {
    var opts: NmOptions = .{};
    var end_of_opts = false;
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        if (!end_of_opts and mem.eql(u8, arg, "--")) {
            end_of_opts = true;
            continue;
        }
        if (!end_of_opts and arg.len > 1 and arg[0] == '-') {
            if (mem.eql(u8, arg, "-h") or mem.eql(u8, arg, "-help") or mem.eql(u8, arg, "--help")) {
                opts.help = true;
                return opts;
            } else if (mem.eql(u8, arg, "-size") or mem.eql(u8, arg, "--size")) {
                opts.show_size = true;
            } else if (mem.eql(u8, arg, "-section") or mem.eql(u8, arg, "--section") or mem.eql(u8, arg, "-S")) {
                opts.show_section = true;
            } else if (mem.eql(u8, arg, "-json") or mem.eql(u8, arg, "--json")) {
                opts.json = true;
            } else if (mem.startsWith(u8, arg, "-sort=")) {
                opts.sort = try parseSortMode(arg["-sort=".len..]);
            } else if (mem.startsWith(u8, arg, "--sort=")) {
                opts.sort = try parseSortMode(arg["--sort=".len..]);
            } else if (mem.eql(u8, arg, "-sort") or mem.eql(u8, arg, "--sort")) {
                i += 1;
                if (i >= args.len) return error.InvalidFlagValue;
                opts.sort = try parseSortMode(args[i]);
            } else if (mem.startsWith(u8, arg, "-s=")) {
                opts.filter = arg["-s=".len..];
            } else if (mem.startsWith(u8, arg, "-filter=")) {
                opts.filter = arg["-filter=".len..];
            } else if (mem.startsWith(u8, arg, "--filter=")) {
                opts.filter = arg["--filter=".len..];
            } else if (mem.eql(u8, arg, "-s") or mem.eql(u8, arg, "-filter") or mem.eql(u8, arg, "--filter")) {
                i += 1;
                if (i >= args.len) return error.InvalidFlagValue;
                opts.filter = args[i];
            } else if (mem.startsWith(u8, arg, "-n=")) {
                opts.limit = std.fmt.parseInt(usize, arg["-n=".len..], 10) catch return error.InvalidFlagValue;
            } else if (mem.startsWith(u8, arg, "-top=")) {
                opts.limit = std.fmt.parseInt(usize, arg["-top=".len..], 10) catch return error.InvalidFlagValue;
            } else if (mem.startsWith(u8, arg, "--top=")) {
                opts.limit = std.fmt.parseInt(usize, arg["--top=".len..], 10) catch return error.InvalidFlagValue;
            } else if (mem.eql(u8, arg, "-n") or mem.eql(u8, arg, "-top") or mem.eql(u8, arg, "--top")) {
                i += 1;
                if (i >= args.len) return error.InvalidFlagValue;
                opts.limit = std.fmt.parseInt(usize, args[i], 10) catch return error.InvalidFlagValue;
            } else {
                return error.UnknownFlag;
            }
        } else {
            if (opts.binary_path != null) return error.UnexpectedExtraArg;
            opts.binary_path = arg;
        }
    }

    if (!opts.help and opts.binary_path == null) return error.MissingBinaryPath;
    return opts;
}

/// Renders `zest tool nm` output (aligned text or structured JSON) to `w`.
pub fn renderNm(gpa: Allocator, image: *const BinaryImage, opts: NmOptions, w: *Io.Writer) !void {
    var indices: std.ArrayList(u32) = .empty;
    defer indices.deinit(gpa);

    for (image.symbols, 0..) |sym, i| {
        if (opts.filter) |flt| {
            if (flt.len > 0 and mem.indexOf(u8, image.symbolName(sym), flt) == null) continue;
        }
        try indices.append(gpa, @intCast(i));
    }

    const SortCtx = struct {
        img: *const BinaryImage,
        mode: NmSortMode,

        pub fn lessThan(ctx: @This(), a: u32, b: u32) bool {
            const sa = ctx.img.symbols[a];
            const sb = ctx.img.symbols[b];
            switch (ctx.mode) {
                .none => return a < b,
                .name => {
                    const ord = mem.order(u8, ctx.img.symbolName(sa), ctx.img.symbolName(sb));
                    if (ord != .eq) return ord == .lt;
                    if (sa.addr != sb.addr) return sa.addr < sb.addr;
                    return a < b;
                },
                .addr => {
                    if (sa.is_defined != sb.is_defined) return sa.is_defined;
                    if (sa.addr != sb.addr) return sa.addr < sb.addr;
                    const ord = mem.order(u8, ctx.img.symbolName(sa), ctx.img.symbolName(sb));
                    if (ord != .eq) return ord == .lt;
                    return a < b;
                },
                .size => {
                    if (sa.size != sb.size) return sa.size > sb.size;
                    if (sa.is_defined != sb.is_defined) return sa.is_defined;
                    if (sa.addr != sb.addr) return sa.addr < sb.addr;
                    return mem.order(u8, ctx.img.symbolName(sa), ctx.img.symbolName(sb)) == .lt;
                },
            }
        }
    };
    if (opts.sort != .none) {
        mem.sort(u32, indices.items, SortCtx{ .img = image, .mode = opts.sort }, SortCtx.lessThan);
    }

    const shown = if (opts.limit) |lim| @min(lim, indices.items.len) else indices.items.len;
    const slice = indices.items[0..shown];

    if (opts.json) {
        try w.writeAll("{\"format\":");
        try writeJsonString(w, image.format.name());
        try w.writeAll(",\"arch\":");
        try writeJsonString(w, image.arch.name());
        try w.print(",\"total_symbols\":{d},\"shown_symbols\":{d},\"symbols\":[", .{
            image.symbols.len,
            shown,
        });
        for (slice, 0..) |sym_idx, pos| {
            if (pos > 0) try w.writeByte(',');
            const sym = image.symbols[sym_idx];
            const sec_name = image.sectionName(sym.section_index);
            try w.print("{{\"address\":\"0x{x:0>16}\",\"address_int\":{d},\"size\":{d},\"type\":\"{c}\",\"section\":", .{
                sym.addr,
                sym.addr,
                sym.size,
                sym.kind,
            });
            try writeJsonString(w, sec_name);
            try w.writeAll(",\"name\":");
            try writeJsonString(w, image.symbolName(sym));
            try w.writeByte('}');
        }
        try w.writeAll("]}\n");
        return;
    }

    const show_size = opts.show_size or opts.sort == .size;
    for (slice) |sym_idx| {
        const sym = image.symbols[sym_idx];
        if (sym.is_defined) {
            try w.print("{x:0>16}", .{sym.addr});
        } else {
            try w.writeAll("                ");
        }
        if (show_size) {
            if (sym.is_defined) {
                try w.print(" {d:>8}", .{sym.size});
            } else {
                try w.writeAll("         ");
            }
        }
        try w.print(" {c}", .{sym.kind});
        if (opts.show_section) {
            try w.print(" {s:<14}", .{image.sectionName(sym.section_index)});
        }
        try w.print(" {s}\n", .{image.symbolName(sym)});
    }
}

/// CLI entrypoint for `zest tool nm [options] <binary>`.
pub fn runNm(gpa: Allocator, arena: Allocator, io: Io, args: []const []const u8) !void {
    _ = arena;

    const opts = parseNmArgs(args) catch |err| {
        if (args.len == 0) {
            try Io.File.stdout().writeStreamingAll(io, usage_nm);
            return;
        }
        std.process.fatal("invalid nm arguments ({t})\n{s}", .{ err, usage_nm });
    };

    if (opts.help) {
        try Io.File.stdout().writeStreamingAll(io, usage_nm);
        return;
    }

    const path = opts.binary_path.?;
    const raw = readBinaryFile(gpa, io, path) catch |err| {
        std.process.fatal("failed to read binary '{s}': {t}", .{ path, err });
    };
    defer gpa.free(raw);

    var image = BinaryImage.parse(gpa, raw) catch |err| {
        std.process.fatal("failed to parse binary '{s}': {t}", .{ path, err });
    };
    defer image.deinit();

    var out_buf: [8192]u8 = undefined;
    var stdout = Io.File.stdout().writer(io, &out_buf);
    try renderNm(gpa, &image, opts, &stdout.interface);
    try stdout.interface.flush();
}

// ============================================================================
// `zest tool objdump` — CLI & Self-Contained x86_64 / AArch64 Disassemblers
// ============================================================================

/// Parsed CLI options for `zest tool objdump`.
pub const ObjdumpOptions = struct {
    filter: ?[]const u8 = null,
    section_filter: ?[]const u8 = null,
    show_bytes: bool = true,
    max_insns: ?usize = null,
    help: bool = false,
    binary_path: ?[]const u8 = null,
};

const usage_objdump =
    \\Usage: zest tool objdump [options] <binary>
    \\
    \\Disassemble x86_64 and AArch64 functions from ELF64, Mach-O 64-bit, and PE/COFF binaries.
    \\
    \\Options:
    \\  -s=<substr>          Disassemble only functions whose name contains <substr>
    \\  -section=<name>      Disassemble only functions in section <name> (e.g. .text.unlikely)
    \\  -raw-bytes           Show hex machine-code bytes (default)
    \\  -no-bytes            Hide hex machine-code bytes
    \\  -max-insns=<N>       Cap instructions disassembled per function
    \\  --                   End of options
    \\  -h, -help, --help    Print this help and exit
    \\
;

/// Parses `zest tool objdump` arguments without side effects.
pub fn parseObjdumpArgs(args: []const []const u8) CliError!ObjdumpOptions {
    var opts: ObjdumpOptions = .{};
    var end_of_opts = false;
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        if (!end_of_opts and mem.eql(u8, arg, "--")) {
            end_of_opts = true;
            continue;
        }
        if (!end_of_opts and arg.len > 1 and arg[0] == '-') {
            if (mem.eql(u8, arg, "-h") or mem.eql(u8, arg, "-help") or mem.eql(u8, arg, "--help")) {
                opts.help = true;
                return opts;
            } else if (mem.eql(u8, arg, "-raw-bytes") or mem.eql(u8, arg, "--raw-bytes")) {
                opts.show_bytes = true;
            } else if (mem.eql(u8, arg, "-no-bytes") or mem.eql(u8, arg, "--no-bytes")) {
                opts.show_bytes = false;
            } else if (mem.startsWith(u8, arg, "-s=")) {
                opts.filter = arg["-s=".len..];
            } else if (mem.eql(u8, arg, "-s")) {
                i += 1;
                if (i >= args.len) return error.InvalidFlagValue;
                opts.filter = args[i];
            } else if (mem.startsWith(u8, arg, "-section=")) {
                opts.section_filter = arg["-section=".len..];
            } else if (mem.startsWith(u8, arg, "--section=")) {
                opts.section_filter = arg["--section=".len..];
            } else if (mem.eql(u8, arg, "-section") or mem.eql(u8, arg, "--section")) {
                i += 1;
                if (i >= args.len) return error.InvalidFlagValue;
                opts.section_filter = args[i];
            } else if (mem.startsWith(u8, arg, "-max-insns=")) {
                opts.max_insns = std.fmt.parseInt(usize, arg["-max-insns=".len..], 10) catch return error.InvalidFlagValue;
            } else if (mem.startsWith(u8, arg, "--max-insns=")) {
                opts.max_insns = std.fmt.parseInt(usize, arg["--max-insns=".len..], 10) catch return error.InvalidFlagValue;
            } else if (mem.eql(u8, arg, "-max-insns") or mem.eql(u8, arg, "--max-insns")) {
                i += 1;
                if (i >= args.len) return error.InvalidFlagValue;
                opts.max_insns = std.fmt.parseInt(usize, args[i], 10) catch return error.InvalidFlagValue;
            } else {
                return error.UnknownFlag;
            }
        } else {
            if (opts.binary_path != null) return error.UnexpectedExtraArg;
            opts.binary_path = arg;
        }
    }

    if (!opts.help and opts.binary_path == null) return error.MissingBinaryPath;
    return opts;
}

/// Decoded single machine instruction formatted into fixed stack storage so inner
/// disassembly loops perform zero heap allocations.
pub const DecodedInsn = struct {
    len: u8 = 0,
    text_buf: [128]u8 = undefined,
    text_len: u8 = 0,
    branch_target: ?u64 = null,
    pc_rel_target: ?u64 = null,

    /// Returns the formatted assembly text slice.
    pub fn text(self: *const DecodedInsn) []const u8 {
        return self.text_buf[0..self.text_len];
    }

    fn setFmt(self: *DecodedInsn, comptime fmt: []const u8, args: anytype) void {
        const res = std.fmt.bufPrint(&self.text_buf, fmt, args) catch self.text_buf[0..0];
        self.text_len = @intCast(res.len);
    }
};

/// Tiny non-allocating string builder backed by a fixed stack buffer.
fn StackFmt(comptime cap: usize) type {
    return struct {
        buf: [cap]u8 = undefined,
        len: usize = 0,

        fn slice(self: *const @This()) []const u8 {
            return self.buf[0..self.len];
        }

        fn append(self: *@This(), s: []const u8) void {
            const avail = cap - self.len;
            const n = @min(avail, s.len);
            @memcpy(self.buf[self.len..][0..n], s[0..n]);
            self.len += n;
        }

        fn print(self: *@This(), comptime fmt: []const u8, args: anytype) void {
            const out = std.fmt.bufPrint(self.buf[self.len..], fmt, args) catch return;
            self.len += out.len;
        }
    };
}

// ----------------------------------------------------------------------------
// x86_64 Native Instruction Decoder
// ----------------------------------------------------------------------------

const x86_reg64 = [16][]const u8{
    "rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi",
    "r8",  "r9",  "r10", "r11", "r12", "r13", "r14", "r15",
};
const x86_reg32 = [16][]const u8{
    "eax", "ecx", "edx",  "ebx",  "esp",  "ebp",  "esi",  "edi",
    "r8d", "r9d", "r10d", "r11d", "r12d", "r13d", "r14d", "r15d",
};
const x86_reg16 = [16][]const u8{
    "ax",  "cx",  "dx",   "bx",   "sp",   "bp",   "si",   "di",
    "r8w", "r9w", "r10w", "r11w", "r12w", "r13w", "r14w", "r15w",
};
const x86_reg8_rex = [16][]const u8{
    "al",  "cl",  "dl",   "bl",   "spl",  "bpl",  "sil",  "dil",
    "r8b", "r9b", "r10b", "r11b", "r12b", "r13b", "r14b", "r15b",
};
const x86_reg8_norex = [8][]const u8{
    "al", "cl", "dl", "bl", "ah", "ch", "dh", "bh",
};
const x86_xmm = [16][]const u8{
    "xmm0", "xmm1", "xmm2",  "xmm3",  "xmm4",  "xmm5",  "xmm6",  "xmm7",
    "xmm8", "xmm9", "xmm10", "xmm11", "xmm12", "xmm13", "xmm14", "xmm15",
};
const x86_ymm = [16][]const u8{
    "ymm0", "ymm1", "ymm2",  "ymm3",  "ymm4",  "ymm5",  "ymm6",  "ymm7",
    "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15",
};
const x86_cc = [16][]const u8{
    "o", "no", "b", "ae", "e", "ne", "be", "a",
    "s", "ns", "p", "np", "l", "ge", "le", "g",
};
const x86_alu = [8][]const u8{
    "add", "or", "adc", "sbb", "and", "sub", "xor", "cmp",
};
const x86_shift = [8][]const u8{
    "rol", "ror", "rcl", "rcr", "shl", "shr", "sal", "sar",
};

fn x86GprName(reg: u4, width: u8, has_rex: bool) []const u8 {
    return switch (width) {
        8 => if (has_rex or reg >= 8) x86_reg8_rex[reg] else x86_reg8_norex[@intCast(reg)],
        16 => x86_reg16[reg],
        32 => x86_reg32[reg],
        else => x86_reg64[reg],
    };
}

fn x86VecName(reg: u4, is_ymm: bool) []const u8 {
    return if (is_ymm) x86_ymm[reg] else x86_xmm[reg];
}

fn x86MemSizePrefix(width: u16) []const u8 {
    return switch (width) {
        0 => "",
        8 => "byte ptr ",
        16 => "word ptr ",
        32 => "dword ptr ",
        64 => "qword ptr ",
        128 => "xmmword ptr ",
        256 => "ymmword ptr ",
        else => "",
    };
}

const X86Prefixes = struct {
    lock: bool = false,
    p66: bool = false,
    p67: bool = false,
    pf2: bool = false,
    pf3: bool = false,
    seg_fs: bool = false,
    seg_gs: bool = false,
    has_rex: bool = false,
    rex_w: bool = false,
    rex_r: bool = false,
    rex_x: bool = false,
    rex_b: bool = false,
    is_vex: bool = false,
    vex_map: u8 = 0, // 1=0F, 2=0F38, 3=0F3A
    vex_vvvv: u4 = 0,
    vex_l: bool = false, // true=256-bit (ymm)
    vex_pp: u8 = 0, // 0=none, 1=66, 2=F3, 3=F2

    fn opWidth(self: X86Prefixes) u8 {
        if (self.rex_w) return 64;
        if (self.p66) return 16;
        return 32;
    }

    fn simdPp(self: X86Prefixes) u8 {
        if (self.is_vex) return self.vex_pp;
        if (self.pf2) return 3;
        if (self.pf3) return 2;
        if (self.p66) return 1;
        return 0;
    }
};

const X86ModRm = struct {
    mod: u2,
    reg: u4,
    rm: u4,
    reg_raw: u3,
    is_rip_rel: bool = false,
    rip_disp: i32 = 0,
    next_pos: usize,
    rm_text: StackFmt(64) = .{},
};

fn decodeX86ModRm(
    bytes: []const u8,
    pos: usize,
    p: X86Prefixes,
    rm_width: u16,
    rm_is_vec: bool,
    rm_is_ymm: bool,
) ?X86ModRm {
    if (pos >= bytes.len) return null;
    const modrm = bytes[pos];
    const mod: u2 = @intCast(modrm >> 6);
    const reg_raw: u3 = @intCast((modrm >> 3) & 7);
    const rm_raw: u3 = @intCast(modrm & 7);
    const reg: u4 = @as(u4, reg_raw) | (if (p.rex_r) @as(u4, 8) else 0);
    const rm: u4 = @as(u4, rm_raw) | (if (p.rex_b) @as(u4, 8) else 0);

    var res: X86ModRm = .{
        .mod = mod,
        .reg = reg,
        .rm = rm,
        .reg_raw = reg_raw,
        .next_pos = pos + 1,
    };

    if (mod == 3) {
        if (rm_is_vec) {
            res.rm_text.append(x86VecName(rm, rm_is_ymm));
        } else {
            const w: u8 = if (rm_width == 0) 64 else @intCast(@min(rm_width, 64));
            res.rm_text.append(x86GprName(rm, w, p.has_rex));
        }
        return res;
    }

    var cur = pos + 1;
    res.rm_text.append(x86MemSizePrefix(rm_width));
    if (p.seg_fs) {
        res.rm_text.append("fs:");
    } else if (p.seg_gs) {
        res.rm_text.append("gs:");
    }
    res.rm_text.append("[");

    if (mod == 0 and rm_raw == 5) {
        // RIP-relative addressing: [rip + disp32]
        if (cur + 4 > bytes.len) return null;
        const disp = mem.readInt(i32, bytes[cur..][0..4], .little);
        cur += 4;
        res.is_rip_rel = true;
        res.rip_disp = disp;
        if (disp >= 0) {
            res.rm_text.print("rip + 0x{x}", .{@as(u32, @intCast(disp))});
        } else {
            const mag: u64 = @intCast(-@as(i64, disp));
            res.rm_text.print("rip - 0x{x}", .{mag});
        }
        res.rm_text.append("]");
        res.next_pos = cur;
        return res;
    }

    var has_term = false;
    if (rm_raw == 4) {
        // SIB byte present
        if (cur >= bytes.len) return null;
        const sib = bytes[cur];
        cur += 1;
        const scale: u8 = @as(u8, 1) << @as(u2, @intCast(sib >> 6));
        const idx_raw: u3 = @intCast((sib >> 3) & 7);
        const base_raw: u3 = @intCast(sib & 7);
        const idx_reg: u4 = @as(u4, idx_raw) | (if (p.rex_x) @as(u4, 8) else 0);
        const base_reg: u4 = @as(u4, base_raw) | (if (p.rex_b) @as(u4, 8) else 0);

        const base_is_disp32 = (mod == 0 and base_raw == 5);
        if (!base_is_disp32) {
            res.rm_text.append(x86_reg64[base_reg]);
            has_term = true;
        }
        if (idx_reg != 4) { // RSP cannot be an index register
            if (has_term) res.rm_text.append(" + ");
            res.rm_text.append(x86_reg64[idx_reg]);
            if (scale > 1) res.rm_text.print("*{d}", .{scale});
            has_term = true;
        }
        if (base_is_disp32) {
            if (cur + 4 > bytes.len) return null;
            const disp = mem.readInt(i32, bytes[cur..][0..4], .little);
            cur += 4;
            if (has_term) {
                if (disp >= 0) {
                    res.rm_text.print(" + 0x{x}", .{@as(u32, @intCast(disp))});
                } else {
                    res.rm_text.print(" - 0x{x}", .{@as(u64, @intCast(-@as(i64, disp)))});
                }
            } else {
                res.rm_text.print("0x{x}", .{@as(u32, @bitCast(disp))});
            }
        }
    } else {
        res.rm_text.append(x86_reg64[rm]);
        has_term = true;
    }

    if (mod == 1) {
        if (cur + 1 > bytes.len) return null;
        const disp: i8 = @bitCast(bytes[cur]);
        cur += 1;
        if (disp > 0) {
            res.rm_text.print(" + 0x{x}", .{@as(u8, @intCast(disp))});
        } else if (disp < 0) {
            res.rm_text.print(" - 0x{x}", .{@as(u16, @intCast(-@as(i16, disp)))});
        }
    } else if (mod == 2) {
        if (cur + 4 > bytes.len) return null;
        const disp = mem.readInt(i32, bytes[cur..][0..4], .little);
        cur += 4;
        if (disp > 0) {
            res.rm_text.print(" + 0x{x}", .{@as(u32, @intCast(disp))});
        } else if (disp < 0) {
            res.rm_text.print(" - 0x{x}", .{@as(u64, @intCast(-@as(i64, disp)))});
        }
    }

    res.rm_text.append("]");
    res.next_pos = cur;
    return res;
}

fn finishX86(
    pc: u64,
    len: usize,
    mrm: ?X86ModRm,
    comptime fmt: []const u8,
    args: anytype,
) DecodedInsn {
    var out: DecodedInsn = .{ .len = @intCast(len) };
    out.setFmt(fmt, args);
    if (mrm) |m| {
        if (m.is_rip_rel) {
            const next_pc = pc +% len;
            out.pc_rel_target = @bitCast(@as(i64, @bitCast(next_pc)) +% @as(i64, m.rip_disp));
        }
    }
    return out;
}

fn x86FallbackByte(bytes: []const u8) DecodedInsn {
    var out: DecodedInsn = .{ .len = 1 };
    out.setFmt(".byte 0x{x:0>2}", .{bytes[0]});
    return out;
}

fn x86SimdSuffix(pp: u8) []const u8 {
    return switch (pp) {
        0 => "ps",
        1 => "pd",
        2 => "ss",
        3 => "sd",
        else => "ps",
    };
}

fn x86SimdMemWidth(pp: u8, is_ymm: bool) u16 {
    return switch (pp) {
        2 => 32,
        3 => 64,
        else => if (is_ymm) 256 else 128,
    };
}

/// Result of decoding an x86_64 immediate operand whose encoding width and
/// sign-extension semantics follow the instruction's operand width.
const X86Imm = struct {
    val: u64,
    next_pos: usize,
};

/// Reads an x86_64 immediate at `pos` for operand width `w` (8, 16, 32, or 64).
/// Per Intel SDM Vol. 2, 64-bit immediate-taking encodings (`0x05..0x3D`, `0x68`,
/// `0x81`, `0xA9`, `0xC7`, `0xF7 /0..1`) carry a 32-bit immediate that hardware
/// sign-extends to 64 bits, while 32-bit, 16-bit, and 8-bit encodings use their
/// raw unsigned width without 64-bit sign extension. Returns `null` if `bytes`
/// has fewer than the required immediate bytes remaining at `pos`.
fn readX86Imm(bytes: []const u8, pos: usize, w: u8) ?X86Imm {
    const imm_len: usize = switch (w) {
        8 => 1,
        16 => 2,
        32, 64 => 4,
        else => unreachable,
    };
    if (pos > bytes.len or bytes.len - pos < imm_len) return null;
    const val: u64 = switch (w) {
        8 => bytes[pos],
        16 => mem.readInt(u16, bytes[pos..][0..2], .little),
        32 => mem.readInt(u32, bytes[pos..][0..4], .little),
        64 => @bitCast(@as(i64, mem.readInt(i32, bytes[pos..][0..4], .little))),
        else => unreachable,
    };
    return .{ .val = val, .next_pos = pos + imm_len };
}

/// Decodes a single x86_64 instruction at `pc` from `bytes`.
/// Guarantees forward progress: always returns `len >= 1` (falling back to `.byte 0x..`
/// on unknown or truncated opcodes so disassembly loops never hang).
pub fn decodeX86_64(bytes: []const u8, pc: u64) DecodedInsn {
    if (bytes.len == 0) return .{};

    var p: X86Prefixes = .{};
    var pos: usize = 0;

    // 1. Legacy prefixes (bounded by max 15-byte x86 instruction length)
    while (pos < bytes.len and pos < 14) {
        switch (bytes[pos]) {
            0xf0 => {
                p.lock = true;
                pos += 1;
            },
            0xf2 => {
                p.pf2 = true;
                pos += 1;
            },
            0xf3 => {
                p.pf3 = true;
                pos += 1;
            },
            0x66 => {
                p.p66 = true;
                pos += 1;
            },
            0x67 => {
                p.p67 = true;
                pos += 1;
            },
            0x64 => {
                p.seg_fs = true;
                pos += 1;
            },
            0x65 => {
                p.seg_gs = true;
                pos += 1;
            },
            0x26, 0x2e, 0x36, 0x3e => pos += 1,
            else => break,
        }
    }
    if (pos >= bytes.len) return x86FallbackByte(bytes);

    // 2. VEX2 (0xC5) / VEX3 (0xC4) or REX (0x40..0x4F)
    const no_vex_conflict = !p.has_rex and !p.p66 and !p.pf2 and !p.pf3 and !p.lock;
    if (bytes[pos] == 0xc5 and pos + 2 < bytes.len and no_vex_conflict) {
        const b1 = bytes[pos + 1];
        p.is_vex = true;
        p.vex_map = 1;
        p.rex_r = (b1 & 0x80) == 0;
        p.vex_vvvv = @intCast((~b1 >> 3) & 0x0f);
        p.vex_l = (b1 & 0x04) != 0;
        p.vex_pp = b1 & 0x03;
        pos += 2;
        return decodeX86Vex(bytes, pos, pc, p) orelse x86FallbackByte(bytes);
    }
    if (bytes[pos] == 0xc4 and pos + 3 < bytes.len and no_vex_conflict) {
        const b1 = bytes[pos + 1];
        const b2 = bytes[pos + 2];
        const map = b1 & 0x1f;
        if (map >= 1 and map <= 3) {
            p.is_vex = true;
            p.vex_map = map;
            p.rex_r = (b1 & 0x80) == 0;
            p.rex_x = (b1 & 0x40) == 0;
            p.rex_b = (b1 & 0x20) == 0;
            p.rex_w = (b2 & 0x80) != 0;
            p.vex_vvvv = @intCast((~b2 >> 3) & 0x0f);
            p.vex_l = (b2 & 0x04) != 0;
            p.vex_pp = b2 & 0x03;
            pos += 3;
            return decodeX86Vex(bytes, pos, pc, p) orelse x86FallbackByte(bytes);
        }
    }
    if ((bytes[pos] & 0xf0) == 0x40) {
        const rex = bytes[pos];
        p.has_rex = true;
        p.rex_w = (rex & 0x08) != 0;
        p.rex_r = (rex & 0x04) != 0;
        p.rex_x = (rex & 0x02) != 0;
        p.rex_b = (rex & 0x01) != 0;
        pos += 1;
        if (pos >= bytes.len) return x86FallbackByte(bytes);
    }

    const op = bytes[pos];
    pos += 1;

    // 3. Two-byte & three-byte opcodes (0x0F ...)
    if (op == 0x0f) {
        return decodeX86TwoByte(bytes, pos, pc, p) orelse x86FallbackByte(bytes);
    }

    // 4. Primary 1-byte opcodes
    const w = p.opWidth();
    const lock_pfx: []const u8 = if (p.lock) "lock " else "";

    // ALU ops 0x00..0x3D (add, or, adc, sbb, and, sub, xor, cmp)
    if (op < 0x40 and (op & 0x07) < 6) {
        const alu_op = x86_alu[op >> 3];
        switch (op & 0x07) {
            0 => { // r/m8, r8
                const m = decodeX86ModRm(bytes, pos, p, 8, false, false) orelse return x86FallbackByte(bytes);
                return finishX86(pc, m.next_pos, m, "{s}{s} {s}, {s}", .{
                    lock_pfx, alu_op, m.rm_text.slice(), x86GprName(m.reg, 8, p.has_rex),
                });
            },
            1 => { // r/m, r
                const m = decodeX86ModRm(bytes, pos, p, w, false, false) orelse return x86FallbackByte(bytes);
                return finishX86(pc, m.next_pos, m, "{s}{s} {s}, {s}", .{
                    lock_pfx, alu_op, m.rm_text.slice(), x86GprName(m.reg, w, p.has_rex),
                });
            },
            2 => { // r8, r/m8
                const m = decodeX86ModRm(bytes, pos, p, 8, false, false) orelse return x86FallbackByte(bytes);
                return finishX86(pc, m.next_pos, m, "{s} {s}, {s}", .{
                    alu_op, x86GprName(m.reg, 8, p.has_rex), m.rm_text.slice(),
                });
            },
            3 => { // r, r/m
                const m = decodeX86ModRm(bytes, pos, p, w, false, false) orelse return x86FallbackByte(bytes);
                return finishX86(pc, m.next_pos, m, "{s} {s}, {s}", .{
                    alu_op, x86GprName(m.reg, w, p.has_rex), m.rm_text.slice(),
                });
            },
            4 => { // al, imm8
                if (pos + 1 > bytes.len) return x86FallbackByte(bytes);
                return finishX86(pc, pos + 1, null, "{s} al, 0x{x}", .{ alu_op, bytes[pos] });
            },
            5 => { // rax/eax/ax, imm16/32
                const imm = readX86Imm(bytes, pos, w) orelse return x86FallbackByte(bytes);
                return finishX86(pc, imm.next_pos, null, "{s} {s}, 0x{x}", .{
                    alu_op, x86GprName(0, w, p.has_rex), imm.val,
                });
            },
            else => unreachable,
        }
    }

    switch (op) {
        0x50...0x57 => {
            const reg: u4 = @as(u4, @intCast(op - 0x50)) | (if (p.rex_b) @as(u4, 8) else 0);
            return finishX86(pc, pos, null, "push {s}", .{x86_reg64[reg]});
        },
        0x58...0x5f => {
            const reg: u4 = @as(u4, @intCast(op - 0x58)) | (if (p.rex_b) @as(u4, 8) else 0);
            return finishX86(pc, pos, null, "pop {s}", .{x86_reg64[reg]});
        },
        0x63 => { // movsxd
            const m = decodeX86ModRm(bytes, pos, p, 32, false, false) orelse return x86FallbackByte(bytes);
            return finishX86(pc, m.next_pos, m, "movsxd {s}, {s}", .{
                x86GprName(m.reg, w, p.has_rex), m.rm_text.slice(),
            });
        },
        0x68 => { // push imm16/32 (defaults to 64-bit sign-extended in 64-bit mode)
            const push_w: u8 = if (p.p66 and !p.rex_w) 16 else 64;
            const imm = readX86Imm(bytes, pos, push_w) orelse return x86FallbackByte(bytes);
            return finishX86(pc, imm.next_pos, null, "push 0x{x}", .{imm.val});
        },
        0x6a => { // push imm8
            if (pos + 1 > bytes.len) return x86FallbackByte(bytes);
            return finishX86(pc, pos + 1, null, "push 0x{x}", .{bytes[pos]});
        },
        0x69, 0x6b => { // imul r, r/m, imm32/imm8
            const m = decodeX86ModRm(bytes, pos, p, w, false, false) orelse return x86FallbackByte(bytes);
            const imm_len: usize = if (op == 0x6b) 1 else if (w == 16) 2 else 4;
            if (m.next_pos + imm_len > bytes.len) return x86FallbackByte(bytes);
            const imm: i64 = switch (imm_len) {
                1 => @as(i8, @bitCast(bytes[m.next_pos])),
                2 => mem.readInt(i16, bytes[m.next_pos..][0..2], .little),
                else => mem.readInt(i32, bytes[m.next_pos..][0..4], .little),
            };
            return finishX86(pc, m.next_pos + imm_len, m, "imul {s}, {s}, {d}", .{
                x86GprName(m.reg, w, p.has_rex), m.rm_text.slice(), imm,
            });
        },
        0x70...0x7f => { // jcc rel8
            if (pos + 1 > bytes.len) return x86FallbackByte(bytes);
            const rel: i8 = @bitCast(bytes[pos]);
            const target: u64 = @bitCast(@as(i64, @bitCast(pc +% (pos + 1))) +% @as(i64, rel));
            var out = finishX86(pc, pos + 1, null, "j{s} 0x{x}", .{ x86_cc[op & 0x0f], target });
            out.branch_target = target;
            return out;
        },
        0x80, 0x81, 0x83 => { // Grp1 ALU r/m, imm
            const op_w: u8 = if (op == 0x80) 8 else w;
            const m = decodeX86ModRm(bytes, pos, p, op_w, false, false) orelse return x86FallbackByte(bytes);
            if (op == 0x83) {
                if (m.next_pos + 1 > bytes.len) return x86FallbackByte(bytes);
                const s8: i8 = @bitCast(bytes[m.next_pos]);
                if (s8 < 0) {
                    const mag: u16 = @intCast(-@as(i16, s8));
                    return finishX86(pc, m.next_pos + 1, m, "{s}{s} {s}, -0x{x}", .{
                        lock_pfx, x86_alu[m.reg_raw], m.rm_text.slice(), mag,
                    });
                }
                return finishX86(pc, m.next_pos + 1, m, "{s}{s} {s}, 0x{x}", .{
                    lock_pfx, x86_alu[m.reg_raw], m.rm_text.slice(), @as(u8, @intCast(s8)),
                });
            }
            const imm = readX86Imm(bytes, m.next_pos, op_w) orelse return x86FallbackByte(bytes);
            return finishX86(pc, imm.next_pos, m, "{s}{s} {s}, 0x{x}", .{
                lock_pfx, x86_alu[m.reg_raw], m.rm_text.slice(), imm.val,
            });
        },
        0x84, 0x85 => { // test r/m, r
            const op_w: u8 = if (op == 0x84) 8 else w;
            const m = decodeX86ModRm(bytes, pos, p, op_w, false, false) orelse return x86FallbackByte(bytes);
            return finishX86(pc, m.next_pos, m, "test {s}, {s}", .{
                m.rm_text.slice(), x86GprName(m.reg, op_w, p.has_rex),
            });
        },
        0x86, 0x87 => { // xchg r, r/m
            const op_w: u8 = if (op == 0x86) 8 else w;
            const m = decodeX86ModRm(bytes, pos, p, op_w, false, false) orelse return x86FallbackByte(bytes);
            return finishX86(pc, m.next_pos, m, "{s}xchg {s}, {s}", .{
                lock_pfx, x86GprName(m.reg, op_w, p.has_rex), m.rm_text.slice(),
            });
        },
        0x88, 0x89 => { // mov r/m, r
            const op_w: u8 = if (op == 0x88) 8 else w;
            const m = decodeX86ModRm(bytes, pos, p, op_w, false, false) orelse return x86FallbackByte(bytes);
            return finishX86(pc, m.next_pos, m, "mov {s}, {s}", .{
                m.rm_text.slice(), x86GprName(m.reg, op_w, p.has_rex),
            });
        },
        0x8a, 0x8b => { // mov r, r/m
            const op_w: u8 = if (op == 0x8a) 8 else w;
            const m = decodeX86ModRm(bytes, pos, p, op_w, false, false) orelse return x86FallbackByte(bytes);
            return finishX86(pc, m.next_pos, m, "mov {s}, {s}", .{
                x86GprName(m.reg, op_w, p.has_rex), m.rm_text.slice(),
            });
        },
        0x8d => { // lea r, m
            const m = decodeX86ModRm(bytes, pos, p, 0, false, false) orelse return x86FallbackByte(bytes);
            return finishX86(pc, m.next_pos, m, "lea {s}, {s}", .{
                x86GprName(m.reg, w, p.has_rex), m.rm_text.slice(),
            });
        },
        0x8f => { // pop r/m64
            const m = decodeX86ModRm(bytes, pos, p, 64, false, false) orelse return x86FallbackByte(bytes);
            if (m.reg_raw != 0) return x86FallbackByte(bytes);
            return finishX86(pc, m.next_pos, m, "pop {s}", .{m.rm_text.slice()});
        },
        0x90 => {
            if (p.rex_b) {
                return finishX86(pc, pos, null, "xchg {s}, {s}", .{
                    x86GprName(0, w, p.has_rex), x86GprName(8, w, p.has_rex),
                });
            }
            if (p.pf3) return finishX86(pc, pos, null, "pause", .{});
            return finishX86(pc, pos, null, "nop", .{});
        },
        0x91...0x97 => {
            const reg: u4 = @as(u4, @intCast(op - 0x90)) | (if (p.rex_b) @as(u4, 8) else 0);
            return finishX86(pc, pos, null, "xchg {s}, {s}", .{
                x86GprName(0, w, p.has_rex), x86GprName(reg, w, p.has_rex),
            });
        },
        0x98 => return finishX86(pc, pos, null, "{s}", .{if (p.rex_w) "cdqe" else if (p.p66) "cbw" else "cwde"}),
        0x99 => return finishX86(pc, pos, null, "{s}", .{if (p.rex_w) "cqo" else if (p.p66) "cwd" else "cdq"}),
        0xa8 => {
            if (pos + 1 > bytes.len) return x86FallbackByte(bytes);
            return finishX86(pc, pos + 1, null, "test al, 0x{x}", .{bytes[pos]});
        },
        0xa9 => {
            const imm = readX86Imm(bytes, pos, w) orelse return x86FallbackByte(bytes);
            return finishX86(pc, imm.next_pos, null, "test {s}, 0x{x}", .{ x86GprName(0, w, p.has_rex), imm.val });
        },
        0xb0...0xb7 => {
            if (pos + 1 > bytes.len) return x86FallbackByte(bytes);
            const reg: u4 = @as(u4, @intCast(op - 0xb0)) | (if (p.rex_b) @as(u4, 8) else 0);
            return finishX86(pc, pos + 1, null, "mov {s}, 0x{x}", .{ x86GprName(reg, 8, p.has_rex), bytes[pos] });
        },
        0xb8...0xbf => {
            const reg: u4 = @as(u4, @intCast(op - 0xb8)) | (if (p.rex_b) @as(u4, 8) else 0);
            if (p.rex_w) {
                if (pos + 8 > bytes.len) return x86FallbackByte(bytes);
                const imm = mem.readInt(u64, bytes[pos..][0..8], .little);
                return finishX86(pc, pos + 8, null, "movabs {s}, 0x{x}", .{ x86_reg64[reg], imm });
            }
            const imm_len: usize = if (p.p66) 2 else 4;
            if (pos + imm_len > bytes.len) return x86FallbackByte(bytes);
            const imm: u32 = if (imm_len == 2) mem.readInt(u16, bytes[pos..][0..2], .little) else mem.readInt(u32, bytes[pos..][0..4], .little);
            return finishX86(pc, pos + imm_len, null, "mov {s}, 0x{x}", .{ x86GprName(reg, w, p.has_rex), imm });
        },
        0xc0, 0xc1, 0xd0, 0xd1, 0xd2, 0xd3 => { // Grp2 shifts/rotates
            const op_w: u8 = if ((op & 1) == 0) 8 else w;
            const m = decodeX86ModRm(bytes, pos, p, op_w, false, false) orelse return x86FallbackByte(bytes);
            if (op == 0xc0 or op == 0xc1) {
                if (m.next_pos + 1 > bytes.len) return x86FallbackByte(bytes);
                return finishX86(pc, m.next_pos + 1, m, "{s} {s}, 0x{x}", .{
                    x86_shift[m.reg_raw], m.rm_text.slice(), bytes[m.next_pos],
                });
            } else if (op == 0xd0 or op == 0xd1) {
                return finishX86(pc, m.next_pos, m, "{s} {s}, 1", .{ x86_shift[m.reg_raw], m.rm_text.slice() });
            } else {
                return finishX86(pc, m.next_pos, m, "{s} {s}, cl", .{ x86_shift[m.reg_raw], m.rm_text.slice() });
            }
        },
        0xc2 => {
            if (pos + 2 > bytes.len) return x86FallbackByte(bytes);
            return finishX86(pc, pos + 2, null, "ret 0x{x}", .{mem.readInt(u16, bytes[pos..][0..2], .little)});
        },
        0xc3 => return finishX86(pc, pos, null, "ret", .{}),
        0xc6, 0xc7 => { // mov r/m, imm
            const op_w: u8 = if (op == 0xc6) 8 else w;
            const m = decodeX86ModRm(bytes, pos, p, op_w, false, false) orelse return x86FallbackByte(bytes);
            if (m.reg_raw != 0) return x86FallbackByte(bytes);
            const imm = readX86Imm(bytes, m.next_pos, op_w) orelse return x86FallbackByte(bytes);
            return finishX86(pc, imm.next_pos, m, "mov {s}, 0x{x}", .{ m.rm_text.slice(), imm.val });
        },
        0xc9 => return finishX86(pc, pos, null, "leave", .{}),
        0xcc => return finishX86(pc, pos, null, "int3", .{}),
        0xcd => {
            if (pos + 1 > bytes.len) return x86FallbackByte(bytes);
            return finishX86(pc, pos + 1, null, "int 0x{x}", .{bytes[pos]});
        },
        0xe8 => { // call rel32
            if (pos + 4 > bytes.len) return x86FallbackByte(bytes);
            const rel = mem.readInt(i32, bytes[pos..][0..4], .little);
            const target: u64 = @bitCast(@as(i64, @bitCast(pc +% (pos + 4))) +% @as(i64, rel));
            var out = finishX86(pc, pos + 4, null, "call 0x{x}", .{target});
            out.branch_target = target;
            return out;
        },
        0xe9 => { // jmp rel32
            if (pos + 4 > bytes.len) return x86FallbackByte(bytes);
            const rel = mem.readInt(i32, bytes[pos..][0..4], .little);
            const target: u64 = @bitCast(@as(i64, @bitCast(pc +% (pos + 4))) +% @as(i64, rel));
            var out = finishX86(pc, pos + 4, null, "jmp 0x{x}", .{target});
            out.branch_target = target;
            return out;
        },
        0xeb => { // jmp rel8
            if (pos + 1 > bytes.len) return x86FallbackByte(bytes);
            const rel: i8 = @bitCast(bytes[pos]);
            const target: u64 = @bitCast(@as(i64, @bitCast(pc +% (pos + 1))) +% @as(i64, rel));
            var out = finishX86(pc, pos + 1, null, "jmp 0x{x}", .{target});
            out.branch_target = target;
            return out;
        },
        0xf6, 0xf7 => { // Grp3: test/not/neg/mul/imul/div/idiv
            const op_w: u8 = if (op == 0xf6) 8 else w;
            const m = decodeX86ModRm(bytes, pos, p, op_w, false, false) orelse return x86FallbackByte(bytes);
            switch (m.reg_raw) {
                0, 1 => {
                    const imm = readX86Imm(bytes, m.next_pos, op_w) orelse return x86FallbackByte(bytes);
                    return finishX86(pc, imm.next_pos, m, "test {s}, 0x{x}", .{ m.rm_text.slice(), imm.val });
                },
                2 => return finishX86(pc, m.next_pos, m, "{s}not {s}", .{ lock_pfx, m.rm_text.slice() }),
                3 => return finishX86(pc, m.next_pos, m, "{s}neg {s}", .{ lock_pfx, m.rm_text.slice() }),
                4 => return finishX86(pc, m.next_pos, m, "mul {s}", .{m.rm_text.slice()}),
                5 => return finishX86(pc, m.next_pos, m, "imul {s}", .{m.rm_text.slice()}),
                6 => return finishX86(pc, m.next_pos, m, "div {s}", .{m.rm_text.slice()}),
                7 => return finishX86(pc, m.next_pos, m, "idiv {s}", .{m.rm_text.slice()}),
            }
        },
        0xfe, 0xff => { // Grp4/5: inc/dec/call/jmp/push
            if (pos >= bytes.len) return x86FallbackByte(bytes);
            // Peek ModRM.reg before decoding r/m so /0 (inc) and /1 (dec) use the
            // operand width (`w`), 0x66 /6 (push) uses 16-bit, and /2, /4, /6 default to 64-bit.
            const reg_raw: u3 = @intCast((bytes[pos] >> 3) & 7);
            const op_w: u8 = if (op == 0xfe) 8 else w;
            const rm_w: u16 = if (op == 0xfe)
                8
            else switch (reg_raw) {
                0, 1 => op_w,
                2, 4 => 64,
                6 => if (p.p66 and !p.rex_w) 16 else 64,
                else => return x86FallbackByte(bytes),
            };
            const m = decodeX86ModRm(bytes, pos, p, rm_w, false, false) orelse return x86FallbackByte(bytes);
            switch (m.reg_raw) {
                0 => return finishX86(pc, m.next_pos, m, "{s}inc {s}", .{ lock_pfx, m.rm_text.slice() }),
                1 => return finishX86(pc, m.next_pos, m, "{s}dec {s}", .{ lock_pfx, m.rm_text.slice() }),
                2 => if (op == 0xff) return finishX86(pc, m.next_pos, m, "call {s}", .{m.rm_text.slice()}),
                4 => if (op == 0xff) return finishX86(pc, m.next_pos, m, "jmp {s}", .{m.rm_text.slice()}),
                6 => if (op == 0xff) return finishX86(pc, m.next_pos, m, "push {s}", .{m.rm_text.slice()}),
                else => {},
            }
            return x86FallbackByte(bytes);
        },
        else => return x86FallbackByte(bytes),
    }
}

fn decodeX86TwoByte(bytes: []const u8, pos: usize, pc: u64, p: X86Prefixes) ?DecodedInsn {
    if (pos >= bytes.len) return null;
    const op2 = bytes[pos];
    const next = pos + 1;
    const w = p.opWidth();
    const pp = p.simdPp();
    const lock_pfx: []const u8 = if (p.lock) "lock " else "";

    // Special 3-byte CET instruction: F3 0F 1E FA = endbr64
    if (p.pf3 and op2 == 0x1e and next < bytes.len and bytes[next] == 0xfa) {
        return finishX86(pc, next + 1, null, "endbr64", .{});
    }

    switch (op2) {
        0x05 => return finishX86(pc, next, null, "syscall", .{}),
        0x0b => return finishX86(pc, next, null, "ud2", .{}),
        0x31 => return finishX86(pc, next, null, "rdtsc", .{}),
        0xa2 => return finishX86(pc, next, null, "cpuid", .{}),
        0x1f => { // multi-byte nop
            const m = decodeX86ModRm(bytes, next, p, w, false, false) orelse return null;
            return finishX86(pc, m.next_pos, m, "nop {s}", .{m.rm_text.slice()});
        },
        0x40...0x4f => { // cmovcc
            const m = decodeX86ModRm(bytes, next, p, w, false, false) orelse return null;
            return finishX86(pc, m.next_pos, m, "cmov{s} {s}, {s}", .{
                x86_cc[op2 & 0x0f], x86GprName(m.reg, w, p.has_rex), m.rm_text.slice(),
            });
        },
        0x80...0x8f => { // jcc rel32
            if (next + 4 > bytes.len) return null;
            const rel = mem.readInt(i32, bytes[next..][0..4], .little);
            const target: u64 = @bitCast(@as(i64, @bitCast(pc +% (next + 4))) +% @as(i64, rel));
            var out = finishX86(pc, next + 4, null, "j{s} 0x{x}", .{ x86_cc[op2 & 0x0f], target });
            out.branch_target = target;
            return out;
        },
        0x90...0x9f => { // setcc r/m8
            const m = decodeX86ModRm(bytes, next, p, 8, false, false) orelse return null;
            return finishX86(pc, m.next_pos, m, "set{s} {s}", .{ x86_cc[op2 & 0x0f], m.rm_text.slice() });
        },
        0xa3 => {
            const m = decodeX86ModRm(bytes, next, p, w, false, false) orelse return null;
            return finishX86(pc, m.next_pos, m, "bt {s}, {s}", .{
                m.rm_text.slice(), x86GprName(m.reg, w, p.has_rex),
            });
        },
        0xaf => { // imul r, r/m
            const m = decodeX86ModRm(bytes, next, p, w, false, false) orelse return null;
            return finishX86(pc, m.next_pos, m, "imul {s}, {s}", .{
                x86GprName(m.reg, w, p.has_rex), m.rm_text.slice(),
            });
        },
        0xb0, 0xb1 => { // cmpxchg
            const op_w: u8 = if (op2 == 0xb0) 8 else w;
            const m = decodeX86ModRm(bytes, next, p, op_w, false, false) orelse return null;
            return finishX86(pc, m.next_pos, m, "{s}cmpxchg {s}, {s}", .{
                lock_pfx, m.rm_text.slice(), x86GprName(m.reg, op_w, p.has_rex),
            });
        },
        0xc0, 0xc1 => { // xadd
            const op_w: u8 = if (op2 == 0xc0) 8 else w;
            const m = decodeX86ModRm(bytes, next, p, op_w, false, false) orelse return null;
            return finishX86(pc, m.next_pos, m, "{s}xadd {s}, {s}", .{
                lock_pfx, m.rm_text.slice(), x86GprName(m.reg, op_w, p.has_rex),
            });
        },
        0xb6, 0xb7 => { // movzx
            const src_w: u16 = if (op2 == 0xb6) 8 else 16;
            const m = decodeX86ModRm(bytes, next, p, src_w, false, false) orelse return null;
            return finishX86(pc, m.next_pos, m, "movzx {s}, {s}", .{
                x86GprName(m.reg, w, p.has_rex), m.rm_text.slice(),
            });
        },
        0xbe, 0xbf => { // movsx
            const src_w: u16 = if (op2 == 0xbe) 8 else 16;
            const m = decodeX86ModRm(bytes, next, p, src_w, false, false) orelse return null;
            return finishX86(pc, m.next_pos, m, "movsx {s}, {s}", .{
                x86GprName(m.reg, w, p.has_rex), m.rm_text.slice(),
            });
        },
        0xb8 => { // popcnt (F3)
            if (!p.pf3) return null;
            const m = decodeX86ModRm(bytes, next, p, w, false, false) orelse return null;
            return finishX86(pc, m.next_pos, m, "popcnt {s}, {s}", .{
                x86GprName(m.reg, w, p.has_rex), m.rm_text.slice(),
            });
        },
        0xbc, 0xbd => { // bsf/tzcnt, bsr/lzcnt
            const m = decodeX86ModRm(bytes, next, p, w, false, false) orelse return null;
            const mnem = if (op2 == 0xbc) (if (p.pf3) "tzcnt" else "bsf") else (if (p.pf3) "lzcnt" else "bsr");
            return finishX86(pc, m.next_pos, m, "{s} {s}, {s}", .{
                mnem, x86GprName(m.reg, w, p.has_rex), m.rm_text.slice(),
            });
        },
        0xc8...0xcf => { // bswap
            const reg: u4 = @as(u4, @intCast(op2 - 0xc8)) | (if (p.rex_b) @as(u4, 8) else 0);
            return finishX86(pc, next, null, "bswap {s}", .{x86GprName(reg, w, p.has_rex)});
        },

        // SSE / SSE2 scalar & packed operations
        0x10, 0x11 => { // movups/movupd/movss/movsd
            const mnem: []const u8 = switch (pp) {
                0 => "movups",
                1 => "movupd",
                2 => "movss",
                else => "movsd",
            };
            const m = decodeX86ModRm(bytes, next, p, x86SimdMemWidth(pp, false), true, false) orelse return null;
            if (op2 == 0x10) {
                return finishX86(pc, m.next_pos, m, "{s} {s}, {s}", .{ mnem, x86_xmm[m.reg], m.rm_text.slice() });
            }
            return finishX86(pc, m.next_pos, m, "{s} {s}, {s}", .{ mnem, m.rm_text.slice(), x86_xmm[m.reg] });
        },
        0x28, 0x29 => { // movaps / movapd
            const mnem = if (pp == 1) "movapd" else "movaps";
            const m = decodeX86ModRm(bytes, next, p, 128, true, false) orelse return null;
            if (op2 == 0x28) {
                return finishX86(pc, m.next_pos, m, "{s} {s}, {s}", .{ mnem, x86_xmm[m.reg], m.rm_text.slice() });
            }
            return finishX86(pc, m.next_pos, m, "{s} {s}, {s}", .{ mnem, m.rm_text.slice(), x86_xmm[m.reg] });
        },
        0x2a => { // cvtsi2ss / cvtsi2sd
            const mnem = if (pp == 3) "cvtsi2sd" else if (pp == 2) "cvtsi2ss" else return null;
            const gpr_w: u8 = if (p.rex_w) 64 else 32;
            const m = decodeX86ModRm(bytes, next, p, gpr_w, false, false) orelse return null;
            return finishX86(pc, m.next_pos, m, "{s} {s}, {s}", .{ mnem, x86_xmm[m.reg], m.rm_text.slice() });
        },
        0x2c => { // cvttss2si / cvttsd2si
            const mnem = if (pp == 3) "cvttsd2si" else if (pp == 2) "cvttss2si" else return null;
            const gpr_w: u8 = if (p.rex_w) 64 else 32;
            const m = decodeX86ModRm(bytes, next, p, x86SimdMemWidth(pp, false), true, false) orelse return null;
            return finishX86(pc, m.next_pos, m, "{s} {s}, {s}", .{ mnem, x86GprName(m.reg, gpr_w, p.has_rex), m.rm_text.slice() });
        },
        0x2e, 0x2f => { // ucomiss/d, comiss/d
            const base = if (op2 == 0x2e) "ucomis" else "comis";
            const suf = if (pp == 1) "d" else "s";
            const m = decodeX86ModRm(bytes, next, p, if (pp == 1) 64 else 32, true, false) orelse return null;
            return finishX86(pc, m.next_pos, m, "{s}{s} {s}, {s}", .{ base, suf, x86_xmm[m.reg], m.rm_text.slice() });
        },
        0x5a => { // cvtps2pd / cvtpd2ps / cvtss2sd / cvtsd2ss
            const mnem: []const u8 = switch (pp) {
                0 => "cvtps2pd",
                1 => "cvtpd2ps",
                2 => "cvtss2sd",
                else => "cvtsd2ss",
            };
            const m = decodeX86ModRm(bytes, next, p, x86SimdMemWidth(pp, false), true, false) orelse return null;
            return finishX86(pc, m.next_pos, m, "{s} {s}, {s}", .{ mnem, x86_xmm[m.reg], m.rm_text.slice() });
        },
        0x51, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5c, 0x5d, 0x5e, 0x5f => {
            const base: []const u8 = switch (op2) {
                0x51 => "sqrt",
                0x54 => "and",
                0x55 => "andn",
                0x56 => "or",
                0x57 => "xor",
                0x58 => "add",
                0x59 => "mul",
                0x5c => "sub",
                0x5d => "min",
                0x5e => "div",
                0x5f => "max",
                else => unreachable,
            };
            const m = decodeX86ModRm(bytes, next, p, x86SimdMemWidth(pp, false), true, false) orelse return null;
            return finishX86(pc, m.next_pos, m, "{s}{s} {s}, {s}", .{
                base, x86SimdSuffix(pp), x86_xmm[m.reg], m.rm_text.slice(),
            });
        },
        0x6e, 0x7e => { // movd / movq (gpr <-> xmm)
            const gpr_w: u8 = if (p.rex_w) 64 else 32;
            const mnem = if (p.rex_w) "movq" else "movd";
            if (op2 == 0x7e and p.pf3) {
                const m = decodeX86ModRm(bytes, next, p, 64, true, false) orelse return null;
                return finishX86(pc, m.next_pos, m, "movq {s}, {s}", .{ x86_xmm[m.reg], m.rm_text.slice() });
            }
            const m = decodeX86ModRm(bytes, next, p, gpr_w, false, false) orelse return null;
            if (op2 == 0x6e) {
                return finishX86(pc, m.next_pos, m, "{s} {s}, {s}", .{ mnem, x86_xmm[m.reg], m.rm_text.slice() });
            }
            return finishX86(pc, m.next_pos, m, "{s} {s}, {s}", .{ mnem, m.rm_text.slice(), x86_xmm[m.reg] });
        },
        0x6f, 0x7f => { // movdqa / movdqu
            const mnem = if (p.pf3) "movdqu" else if (p.p66) "movdqa" else return null;
            const m = decodeX86ModRm(bytes, next, p, 128, true, false) orelse return null;
            if (op2 == 0x6f) {
                return finishX86(pc, m.next_pos, m, "{s} {s}, {s}", .{ mnem, x86_xmm[m.reg], m.rm_text.slice() });
            }
            return finishX86(pc, m.next_pos, m, "{s} {s}, {s}", .{ mnem, m.rm_text.slice(), x86_xmm[m.reg] });
        },
        0xd4, 0xd6, 0xdb, 0xeb, 0xef, 0xfa, 0xfb, 0xfe => {
            if (op2 == 0xd6 and p.p66) {
                const m = decodeX86ModRm(bytes, next, p, 64, true, false) orelse return null;
                return finishX86(pc, m.next_pos, m, "movq {s}, {s}", .{ m.rm_text.slice(), x86_xmm[m.reg] });
            }
            const mnem: []const u8 = switch (op2) {
                0xd4 => "paddq",
                0xdb => "pand",
                0xeb => "por",
                0xef => "pxor",
                0xfa => "psubd",
                0xfb => "psubq",
                0xfe => "paddd",
                else => return null,
            };
            const m = decodeX86ModRm(bytes, next, p, 128, true, false) orelse return null;
            return finishX86(pc, m.next_pos, m, "{s} {s}, {s}", .{ mnem, x86_xmm[m.reg], m.rm_text.slice() });
        },
        0x70 => {
            const mnem = if (p.p66) "pshufd" else if (p.pf2) "pshuflw" else if (p.pf3) "pshufhw" else return null;
            const m = decodeX86ModRm(bytes, next, p, 128, true, false) orelse return null;
            if (m.next_pos + 1 > bytes.len) return null;
            return finishX86(pc, m.next_pos + 1, m, "{s} {s}, {s}, 0x{x}", .{
                mnem, x86_xmm[m.reg], m.rm_text.slice(), bytes[m.next_pos],
            });
        },
        0x38 => { // 0F 38 xx (SSSE3 / SSE4.1)
            if (next >= bytes.len) return null;
            const op3 = bytes[next];
            const mnem: []const u8 = switch (op3) {
                0x00 => "pshufb",
                0x40 => "pmulld",
                else => return null,
            };
            const m = decodeX86ModRm(bytes, next + 1, p, 128, true, false) orelse return null;
            return finishX86(pc, m.next_pos, m, "{s} {s}, {s}", .{ mnem, x86_xmm[m.reg], m.rm_text.slice() });
        },
        else => return null,
    }
}

fn decodeX86Vex(bytes: []const u8, pos: usize, pc: u64, p: X86Prefixes) ?DecodedInsn {
    if (pos >= bytes.len) return null;
    const op = bytes[pos];
    const next = pos + 1;
    const is_ymm = p.vex_l;
    const pp = p.vex_pp;

    switch (p.vex_map) {
        1 => { // 0F map
            if (op == 0x77) {
                return finishX86(pc, next, null, "{s}", .{if (is_ymm) "vzeroall" else "vzeroupper"});
            }
            if (op == 0x10 or op == 0x11) {
                const mnem: []const u8 = switch (pp) {
                    0 => "vmovups",
                    1 => "vmovupd",
                    2 => "vmovss",
                    else => "vmovsd",
                };
                // Scalar vmovss/vmovsd ignore VEX.L (always xmm operands) and use 3-operand
                // register-to-register form for both 0x10 and 0x11.
                const vec_ymm = is_ymm and pp < 2;
                const m = decodeX86ModRm(bytes, next, p, x86SimdMemWidth(pp, vec_ymm), true, vec_ymm) orelse return null;
                if (op == 0x10) {
                    if ((pp == 2 or pp == 3) and m.mod == 3) {
                        return finishX86(pc, m.next_pos, m, "{s} {s}, {s}, {s}", .{
                            mnem, x86_xmm[m.reg], x86_xmm[p.vex_vvvv], m.rm_text.slice(),
                        });
                    }
                    return finishX86(pc, m.next_pos, m, "{s} {s}, {s}", .{
                        mnem, x86VecName(m.reg, vec_ymm), m.rm_text.slice(),
                    });
                }
                if ((pp == 2 or pp == 3) and m.mod == 3) {
                    return finishX86(pc, m.next_pos, m, "{s} {s}, {s}, {s}", .{
                        mnem, m.rm_text.slice(), x86_xmm[p.vex_vvvv], x86_xmm[m.reg],
                    });
                }
                return finishX86(pc, m.next_pos, m, "{s} {s}, {s}", .{
                    mnem, m.rm_text.slice(), x86VecName(m.reg, vec_ymm),
                });
            }
            if (op == 0x28 or op == 0x29) {
                const mnem = if (pp == 1) "vmovapd" else "vmovaps";
                const m = decodeX86ModRm(bytes, next, p, if (is_ymm) 256 else 128, true, is_ymm) orelse return null;
                if (op == 0x28) {
                    return finishX86(pc, m.next_pos, m, "{s} {s}, {s}", .{ mnem, x86VecName(m.reg, is_ymm), m.rm_text.slice() });
                }
                return finishX86(pc, m.next_pos, m, "{s} {s}, {s}", .{ mnem, m.rm_text.slice(), x86VecName(m.reg, is_ymm) });
            }
            if (op == 0x2e or op == 0x2f) {
                const base = if (op == 0x2e) "vucomis" else "vcomis";
                const suf = if (pp == 1) "d" else "s";
                const m = decodeX86ModRm(bytes, next, p, if (pp == 1) 64 else 32, true, false) orelse return null;
                return finishX86(pc, m.next_pos, m, "{s}{s} {s}, {s}", .{ base, suf, x86_xmm[m.reg], m.rm_text.slice() });
            }
            if (op == 0x6e or op == 0x7e) {
                if (op == 0x7e and pp == 2) {
                    const m = decodeX86ModRm(bytes, next, p, 64, true, false) orelse return null;
                    return finishX86(pc, m.next_pos, m, "vmovq {s}, {s}", .{ x86_xmm[m.reg], m.rm_text.slice() });
                }
                const gpr_w: u8 = if (p.rex_w) 64 else 32;
                const mnem = if (p.rex_w) "vmovq" else "vmovd";
                const m = decodeX86ModRm(bytes, next, p, gpr_w, false, false) orelse return null;
                if (op == 0x6e) {
                    return finishX86(pc, m.next_pos, m, "{s} {s}, {s}", .{ mnem, x86_xmm[m.reg], m.rm_text.slice() });
                }
                return finishX86(pc, m.next_pos, m, "{s} {s}, {s}", .{ mnem, m.rm_text.slice(), x86_xmm[m.reg] });
            }
            if (op == 0x6f or op == 0x7f) {
                const mnem = if (pp == 2) "vmovdqu" else if (pp == 1) "vmovdqa" else return null;
                const m = decodeX86ModRm(bytes, next, p, if (is_ymm) 256 else 128, true, is_ymm) orelse return null;
                if (op == 0x6f) {
                    return finishX86(pc, m.next_pos, m, "{s} {s}, {s}", .{ mnem, x86VecName(m.reg, is_ymm), m.rm_text.slice() });
                }
                return finishX86(pc, m.next_pos, m, "{s} {s}, {s}", .{ mnem, m.rm_text.slice(), x86VecName(m.reg, is_ymm) });
            }
            if (op == 0x51) {
                const scalar = pp >= 2;
                const m = decodeX86ModRm(bytes, next, p, x86SimdMemWidth(pp, is_ymm), true, is_ymm and !scalar) orelse return null;
                if (scalar) {
                    return finishX86(pc, m.next_pos, m, "vsqrt{s} {s}, {s}, {s}", .{
                        x86SimdSuffix(pp), x86_xmm[m.reg], x86_xmm[p.vex_vvvv], m.rm_text.slice(),
                    });
                }
                return finishX86(pc, m.next_pos, m, "vsqrt{s} {s}, {s}", .{
                    x86SimdSuffix(pp), x86VecName(m.reg, is_ymm), m.rm_text.slice(),
                });
            }
            switch (op) {
                0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5c, 0x5d, 0x5e, 0x5f => {
                    const base: []const u8 = switch (op) {
                        0x54 => "vand",
                        0x55 => "vandn",
                        0x56 => "vor",
                        0x57 => "vxor",
                        0x58 => "vadd",
                        0x59 => "vmul",
                        0x5c => "vsub",
                        0x5d => "vmin",
                        0x5e => "vdiv",
                        0x5f => "vmax",
                        else => unreachable,
                    };
                    const vec_ymm = is_ymm and pp < 2;
                    const m = decodeX86ModRm(bytes, next, p, x86SimdMemWidth(pp, vec_ymm), true, vec_ymm) orelse return null;
                    return finishX86(pc, m.next_pos, m, "{s}{s} {s}, {s}, {s}", .{
                        base, x86SimdSuffix(pp), x86VecName(m.reg, vec_ymm), x86VecName(p.vex_vvvv, vec_ymm), m.rm_text.slice(),
                    });
                },
                0xd4, 0xdb, 0xeb, 0xef, 0xfa, 0xfb, 0xfe => {
                    const mnem: []const u8 = switch (op) {
                        0xd4 => "vpaddq",
                        0xdb => "vpand",
                        0xeb => "vpor",
                        0xef => "vpxor",
                        0xfa => "vpsubd",
                        0xfb => "vpsubq",
                        0xfe => "vpaddd",
                        else => unreachable,
                    };
                    const m = decodeX86ModRm(bytes, next, p, if (is_ymm) 256 else 128, true, is_ymm) orelse return null;
                    return finishX86(pc, m.next_pos, m, "{s} {s}, {s}, {s}", .{
                        mnem, x86VecName(m.reg, is_ymm), x86VecName(p.vex_vvvv, is_ymm), m.rm_text.slice(),
                    });
                },
                else => return null,
            }
        },
        2 => { // 0F 38 map (AVX2 / FMA3)
            // FMA3 (pp == 1): W=0 -> ps/ss, W=1 -> pd/sd
            if (pp == 1) {
                const fma_base: ?[]const u8 = switch (op) {
                    0x98 => "vfmadd132p",
                    0xa8 => "vfmadd213p",
                    0xb8 => "vfmadd231p",
                    0x99 => "vfmadd132s",
                    0xa9 => "vfmadd213s",
                    0xb9 => "vfmadd231s",
                    0x9a => "vfmsub132p",
                    0xaa => "vfmsub213p",
                    0xba => "vfmsub231p",
                    0x9c => "vfnmadd132p",
                    0xac => "vfnmadd213p",
                    0xbc => "vfnmadd231p",
                    else => null,
                };
                if (fma_base) |base| {
                    const is_scalar = (op & 1) == 1;
                    const vec_ymm = is_ymm and !is_scalar;
                    const mem_w: u16 = if (is_scalar) (if (p.rex_w) 64 else 32) else (if (vec_ymm) 256 else 128);
                    const m = decodeX86ModRm(bytes, next, p, mem_w, true, vec_ymm) orelse return null;
                    const suf: []const u8 = if (p.rex_w) "d" else "s";
                    return finishX86(pc, m.next_pos, m, "{s}{s} {s}, {s}, {s}", .{
                        base, suf, x86VecName(m.reg, vec_ymm), x86VecName(p.vex_vvvv, vec_ymm), m.rm_text.slice(),
                    });
                }
                switch (op) {
                    0x18, 0x19, 0x58, 0x59 => {
                        const mnem: []const u8 = switch (op) {
                            0x18 => "vbroadcastss",
                            0x19 => "vbroadcastsd",
                            0x58 => "vpbroadcastd",
                            else => "vpbroadcastq",
                        };
                        const mw: u16 = if (op == 0x18 or op == 0x58) 32 else 64;
                        const m = decodeX86ModRm(bytes, next, p, mw, true, false) orelse return null;
                        return finishX86(pc, m.next_pos, m, "{s} {s}, {s}", .{
                            mnem, x86VecName(m.reg, is_ymm), m.rm_text.slice(),
                        });
                    },
                    0x40 => {
                        const m = decodeX86ModRm(bytes, next, p, if (is_ymm) 256 else 128, true, is_ymm) orelse return null;
                        return finishX86(pc, m.next_pos, m, "vpmulld {s}, {s}, {s}", .{
                            x86VecName(m.reg, is_ymm), x86VecName(p.vex_vvvv, is_ymm), m.rm_text.slice(),
                        });
                    },
                    else => return null,
                }
            }
            return null;
        },
        3 => { // 0F 3A map
            if (pp == 1) {
                const mnem: ?[]const u8 = switch (op) {
                    0x00 => "vpermq",
                    0x01 => "vpermpd",
                    0x18 => "vinsertf128",
                    0x19 => "vextractf128",
                    0x38 => "vinserti128",
                    0x39 => "vextracti128",
                    else => null,
                };
                if (mnem) |mname| {
                    // vinsertf128/vextractf128/vinserti128/vextracti128 always take a 128-bit
                    // r/m operand (xmm / xmmword ptr), never 256-bit ymm.
                    const is_128_rm = op == 0x18 or op == 0x19 or op == 0x38 or op == 0x39;
                    const rm_width: u16 = if (is_128_rm) 128 else (if (is_ymm) 256 else 128);
                    const rm_is_ymm = !is_128_rm and is_ymm;
                    const m = decodeX86ModRm(bytes, next, p, rm_width, true, rm_is_ymm) orelse return null;
                    if (m.next_pos + 1 > bytes.len) return null;
                    const imm = bytes[m.next_pos];
                    if (op == 0x00 or op == 0x01) {
                        return finishX86(pc, m.next_pos + 1, m, "{s} {s}, {s}, 0x{x}", .{
                            mname, x86VecName(m.reg, is_ymm), m.rm_text.slice(), imm,
                        });
                    }
                    if (op == 0x19 or op == 0x39) {
                        return finishX86(pc, m.next_pos + 1, m, "{s} {s}, {s}, 0x{x}", .{
                            mname, m.rm_text.slice(), x86VecName(m.reg, is_ymm), imm,
                        });
                    }
                    return finishX86(pc, m.next_pos + 1, m, "{s} {s}, {s}, {s}, 0x{x}", .{
                        mname, x86VecName(m.reg, is_ymm), x86VecName(p.vex_vvvv, is_ymm), m.rm_text.slice(), imm,
                    });
                }
            }
            return null;
        },
        else => return null,
    }
}

// ----------------------------------------------------------------------------
// AArch64 Native Instruction Decoder
// ----------------------------------------------------------------------------

const a64_xregs = [32][]const u8{
    "x0",  "x1",  "x2",  "x3",  "x4",  "x5",  "x6",  "x7",
    "x8",  "x9",  "x10", "x11", "x12", "x13", "x14", "x15",
    "x16", "x17", "x18", "x19", "x20", "x21", "x22", "x23",
    "x24", "x25", "x26", "x27", "x28", "x29", "x30", "xzr",
};
const a64_wregs = [32][]const u8{
    "w0",  "w1",  "w2",  "w3",  "w4",  "w5",  "w6",  "w7",
    "w8",  "w9",  "w10", "w11", "w12", "w13", "w14", "w15",
    "w16", "w17", "w18", "w19", "w20", "w21", "w22", "w23",
    "w24", "w25", "w26", "w27", "w28", "w29", "w30", "wzr",
};
const a64_dregs = [32][]const u8{
    "d0",  "d1",  "d2",  "d3",  "d4",  "d5",  "d6",  "d7",
    "d8",  "d9",  "d10", "d11", "d12", "d13", "d14", "d15",
    "d16", "d17", "d18", "d19", "d20", "d21", "d22", "d23",
    "d24", "d25", "d26", "d27", "d28", "d29", "d30", "d31",
};
const a64_sregs = [32][]const u8{
    "s0",  "s1",  "s2",  "s3",  "s4",  "s5",  "s6",  "s7",
    "s8",  "s9",  "s10", "s11", "s12", "s13", "s14", "s15",
    "s16", "s17", "s18", "s19", "s20", "s21", "s22", "s23",
    "s24", "s25", "s26", "s27", "s28", "s29", "s30", "s31",
};
const a64_cond = [16][]const u8{
    "eq", "ne", "cs", "cc", "mi", "pl", "vs", "vc",
    "hi", "ls", "ge", "lt", "gt", "le", "al", "nv",
};
const a64_shifts = [4][]const u8{ "lsl", "lsr", "asr", "ror" };

fn a64Reg(idx: u5, is64: bool, allow_sp: bool) []const u8 {
    if (allow_sp and idx == 31) return if (is64) "sp" else "wsp";
    return if (is64) a64_xregs[idx] else a64_wregs[idx];
}

fn signExtend(comptime bits: u6, val: u64) i64 {
    const shift: u6 = @intCast(64 - @as(u7, bits));
    return @as(i64, @bitCast(val << shift)) >> shift;
}

/// Decodes a single AArch64 fixed 32-bit instruction at `pc` from `bytes`.
/// Falls back cleanly to `.word 0x........` (or `.byte 0x..` if `< 4` bytes remain).
pub fn decodeAArch64(bytes: []const u8, pc: u64) DecodedInsn {
    if (bytes.len == 0) return .{};
    if (bytes.len < 4) return x86FallbackByte(bytes);

    const insn = mem.readInt(u32, bytes[0..4], .little);
    var out: DecodedInsn = .{ .len = 4 };

    // System / hints
    if (insn == 0xd503201f) {
        out.setFmt("nop", .{});
        return out;
    }
    if ((insn & 0xffe0001f) == 0xd4200000) {
        const imm16 = (insn >> 5) & 0xffff;
        out.setFmt("brk #0x{x}", .{imm16});
        return out;
    }
    if ((insn & 0xffe0001f) == 0xd4000001) {
        const imm16 = (insn >> 5) & 0xffff;
        out.setFmt("svc #0x{x}", .{imm16});
        return out;
    }

    // Unconditional branch immediate: b / bl
    if ((insn & 0x7c000000) == 0x14000000) {
        const is_link = (insn >> 31) != 0;
        const imm26 = signExtend(26, insn & 0x03ffffff) << 2;
        const target: u64 = @bitCast(@as(i64, @bitCast(pc)) +% imm26);
        out.branch_target = target;
        out.setFmt("{s} 0x{x}", .{ if (is_link) "bl" else "b", target });
        return out;
    }

    // Conditional branch immediate: b.cond
    if ((insn & 0xff000010) == 0x54000000) {
        const cond: u4 = @intCast(insn & 0x0f);
        const imm19 = signExtend(19, (insn >> 5) & 0x7ffff) << 2;
        const target: u64 = @bitCast(@as(i64, @bitCast(pc)) +% imm19);
        out.branch_target = target;
        out.setFmt("b.{s} 0x{x}", .{ a64_cond[cond], target });
        return out;
    }

    // Compare and branch: cbz / cbnz
    if ((insn & 0x7e000000) == 0x34000000) {
        const is64 = (insn >> 31) != 0;
        const is_nz = ((insn >> 24) & 1) != 0;
        const rt: u5 = @intCast(insn & 0x1f);
        const imm19 = signExtend(19, (insn >> 5) & 0x7ffff) << 2;
        const target: u64 = @bitCast(@as(i64, @bitCast(pc)) +% imm19);
        out.branch_target = target;
        out.setFmt("{s} {s}, 0x{x}", .{ if (is_nz) "cbnz" else "cbz", a64Reg(rt, is64, false), target });
        return out;
    }

    // Unconditional branch register: ret / br / blr
    if ((insn & 0xfffffc1f) == 0xd65f0000) {
        const rn: u5 = @intCast((insn >> 5) & 0x1f);
        if (rn == 30) {
            out.setFmt("ret", .{});
        } else {
            out.setFmt("ret {s}", .{a64_xregs[rn]});
        }
        return out;
    }
    if ((insn & 0xfffffc1f) == 0xd61f0000 or (insn & 0xfffffc1f) == 0xd63f0000) {
        const rn: u5 = @intCast((insn >> 5) & 0x1f);
        const is_link = ((insn >> 21) & 1) != 0;
        out.setFmt("{s} {s}", .{ if (is_link) "blr" else "br", a64_xregs[rn] });
        return out;
    }

    // PC-relative addressing: adr / adrp
    if ((insn & 0x1f000000) == 0x10000000) {
        const is_page = (insn >> 31) != 0;
        const rd: u5 = @intCast(insn & 0x1f);
        const immlo: u64 = (insn >> 29) & 0x3;
        const immhi: u64 = (insn >> 5) & 0x7ffff;
        const imm21 = signExtend(21, (immhi << 2) | immlo);
        const target: u64 = if (is_page)
            @bitCast(@as(i64, @bitCast(pc & ~@as(u64, 0xfff))) +% (imm21 << 12))
        else
            @bitCast(@as(i64, @bitCast(pc)) +% imm21);
        out.pc_rel_target = target;
        out.setFmt("{s} {s}, 0x{x}", .{ if (is_page) "adrp" else "adr", a64_xregs[rd], target });
        return out;
    }

    // Move wide immediate: movn / movz / movk
    if ((insn & 0x1f800000) == 0x12800000) {
        const is64 = (insn >> 31) != 0;
        const opc = (insn >> 29) & 0x3;
        const hw = (insn >> 21) & 0x3;
        const imm16 = (insn >> 5) & 0xffff;
        const rd: u5 = @intCast(insn & 0x1f);
        const mnem: ?[]const u8 = switch (opc) {
            0 => "movn",
            2 => "movz",
            3 => "movk",
            else => null,
        };
        if (mnem) |m| {
            if (is64 or hw < 2) {
                if (hw == 0) {
                    out.setFmt("{s} {s}, #0x{x}", .{ m, a64Reg(rd, is64, false), imm16 });
                } else {
                    out.setFmt("{s} {s}, #0x{x}, lsl #{d}", .{ m, a64Reg(rd, is64, false), imm16, hw * 16 });
                }
                return out;
            }
        }
    }

    // Add / subtract immediate (bit 23 must be 0; bit 23 == 1 is MTE ADDG/SUBG)
    if ((insn & 0x1f800000) == 0x11000000) {
        const is64 = (insn >> 31) != 0;
        const is_sub = ((insn >> 30) & 1) != 0;
        const sets_flags = ((insn >> 29) & 1) != 0;
        const sh = ((insn >> 22) & 1) != 0;
        const imm12: u32 = ((insn >> 10) & 0xfff) << (if (sh) @as(u5, 12) else 0);
        const rn: u5 = @intCast((insn >> 5) & 0x1f);
        const rd: u5 = @intCast(insn & 0x1f);

        if (is_sub and sets_flags and rd == 31) {
            out.setFmt("cmp {s}, #0x{x}", .{ a64Reg(rn, is64, true), imm12 });
            return out;
        }
        if (!is_sub and !sets_flags and imm12 == 0 and (rd == 31 or rn == 31)) {
            out.setFmt("mov {s}, {s}", .{ a64Reg(rd, is64, true), a64Reg(rn, is64, true) });
            return out;
        }
        const mnem = if (is_sub) (if (sets_flags) "subs" else "sub") else (if (sets_flags) "adds" else "add");
        out.setFmt("{s} {s}, {s}, #0x{x}", .{
            mnem, a64Reg(rd, is64, !sets_flags), a64Reg(rn, is64, true), imm12,
        });
        return out;
    }

    // Add / subtract shifted register (shift == 3 and 32-bit imm6 >= 32 are unallocated)
    if ((insn & 0x1f200000) == 0x0b000000) {
        const is64 = (insn >> 31) != 0;
        const is_sub = ((insn >> 30) & 1) != 0;
        const sets_flags = ((insn >> 29) & 1) != 0;
        const shift: u2 = @intCast((insn >> 22) & 0x3);
        const rm: u5 = @intCast((insn >> 16) & 0x1f);
        const imm6 = (insn >> 10) & 0x3f;
        const rn: u5 = @intCast((insn >> 5) & 0x1f);
        const rd: u5 = @intCast(insn & 0x1f);
        if (shift != 3 and (is64 or imm6 < 32)) {
            if (is_sub and sets_flags and rd == 31) {
                if (imm6 != 0) {
                    out.setFmt("cmp {s}, {s}, {s} #{d}", .{
                        a64Reg(rn, is64, false), a64Reg(rm, is64, false), a64_shifts[shift], imm6,
                    });
                } else {
                    out.setFmt("cmp {s}, {s}", .{ a64Reg(rn, is64, false), a64Reg(rm, is64, false) });
                }
                return out;
            }
            const mnem = if (is_sub) (if (sets_flags) "subs" else "sub") else (if (sets_flags) "adds" else "add");
            if (imm6 != 0) {
                out.setFmt("{s} {s}, {s}, {s}, {s} #{d}", .{
                    mnem, a64Reg(rd, is64, false), a64Reg(rn, is64, false), a64Reg(rm, is64, false), a64_shifts[shift], imm6,
                });
            } else {
                out.setFmt("{s} {s}, {s}, {s}", .{
                    mnem, a64Reg(rd, is64, false), a64Reg(rn, is64, false), a64Reg(rm, is64, false),
                });
            }
            return out;
        }
    }

    // Logical shifted register: and / orr / eor / ands / mov (32-bit imm6 >= 32 is unallocated)
    if ((insn & 0x1f000000) == 0x0a000000) {
        const is64 = (insn >> 31) != 0;
        const opc = (insn >> 29) & 0x3;
        const shift: u2 = @intCast((insn >> 22) & 0x3);
        const n_bit = ((insn >> 21) & 1) != 0;
        const rm: u5 = @intCast((insn >> 16) & 0x1f);
        const imm6 = (insn >> 10) & 0x3f;
        const rn: u5 = @intCast((insn >> 5) & 0x1f);
        const rd: u5 = @intCast(insn & 0x1f);
        if (is64 or imm6 < 32) {
            if (opc == 1 and !n_bit and rn == 31 and shift == 0 and imm6 == 0) {
                out.setFmt("mov {s}, {s}", .{ a64Reg(rd, is64, false), a64Reg(rm, is64, false) });
                return out;
            }
            const mnem: []const u8 = switch (opc) {
                0 => if (n_bit) "bic" else "and",
                1 => if (n_bit) "orn" else "orr",
                2 => if (n_bit) "eon" else "eor",
                else => if (n_bit) "bics" else "ands",
            };
            if (imm6 != 0) {
                out.setFmt("{s} {s}, {s}, {s}, {s} #{d}", .{
                    mnem, a64Reg(rd, is64, false), a64Reg(rn, is64, false), a64Reg(rm, is64, false), a64_shifts[shift], imm6,
                });
            } else {
                out.setFmt("{s} {s}, {s}, {s}", .{
                    mnem, a64Reg(rd, is64, false), a64Reg(rn, is64, false), a64Reg(rm, is64, false),
                });
            }
            return out;
        }
    }

    // 3-source integer multiply: mul / madd / msub
    if ((insn & 0x7fe00000) == 0x1b000000) {
        const is64 = (insn >> 31) != 0;
        const o0 = ((insn >> 15) & 1) != 0;
        const rm: u5 = @intCast((insn >> 16) & 0x1f);
        const ra: u5 = @intCast((insn >> 10) & 0x1f);
        const rn: u5 = @intCast((insn >> 5) & 0x1f);
        const rd: u5 = @intCast(insn & 0x1f);
        if (!o0 and ra == 31) {
            out.setFmt("mul {s}, {s}, {s}", .{
                a64Reg(rd, is64, false), a64Reg(rn, is64, false), a64Reg(rm, is64, false),
            });
        } else {
            out.setFmt("{s} {s}, {s}, {s}, {s}", .{
                if (o0) "msub" else "madd",
                a64Reg(rd, is64, false),
                a64Reg(rn, is64, false),
                a64Reg(rm, is64, false),
                a64Reg(ra, is64, false),
            });
        }
        return out;
    }

    // Conditional select: csel / csinc / csinv / csneg (bit 29 S must be 0)
    if ((insn & 0x3fe00800) == 0x1a800000) {
        const is64 = (insn >> 31) != 0;
        const op_bit = ((insn >> 30) & 1) != 0;
        const o2 = ((insn >> 10) & 1) != 0;
        const cond: u4 = @intCast((insn >> 12) & 0x0f);
        const rm: u5 = @intCast((insn >> 16) & 0x1f);
        const rn: u5 = @intCast((insn >> 5) & 0x1f);
        const rd: u5 = @intCast(insn & 0x1f);
        const mnem = if (!op_bit) (if (o2) "csinc" else "csel") else (if (o2) "csneg" else "csinv");
        out.setFmt("{s} {s}, {s}, {s}, {s}", .{
            mnem, a64Reg(rd, is64, false), a64Reg(rn, is64, false), a64Reg(rm, is64, false), a64_cond[cond],
        });
        return out;
    }

    // Load/Store Pair: ldp / stp (offset, pre-index, post-index)
    if ((insn & 0x3a000000) == 0x28000000) {
        const opc = (insn >> 30) & 0x3;
        const is_fp = ((insn >> 26) & 1) != 0;
        const mode = (insn >> 23) & 0x3; // 1=post, 2=signed-off, 3=pre
        const is_load = ((insn >> 22) & 1) != 0;
        if (!is_fp and (opc == 0 or opc == 2) and mode >= 1 and mode <= 3) {
            const is64 = opc == 2;
            const scale: i64 = if (is64) 8 else 4;
            const imm7 = signExtend(7, (insn >> 15) & 0x7f) * scale;
            const rt2: u5 = @intCast((insn >> 10) & 0x1f);
            const rn: u5 = @intCast((insn >> 5) & 0x1f);
            const rt: u5 = @intCast(insn & 0x1f);
            const mnem = if (is_load) "ldp" else "stp";
            const r1 = a64Reg(rt, is64, false);
            const r2 = a64Reg(rt2, is64, false);
            const base = a64Reg(rn, true, true);
            if (mode == 1) {
                out.setFmt("{s} {s}, {s}, [{s}], #{d}", .{ mnem, r1, r2, base, imm7 });
            } else if (mode == 3) {
                out.setFmt("{s} {s}, {s}, [{s}, #{d}]!", .{ mnem, r1, r2, base, imm7 });
            } else if (imm7 == 0) {
                out.setFmt("{s} {s}, {s}, [{s}]", .{ mnem, r1, r2, base });
            } else {
                out.setFmt("{s} {s}, {s}, [{s}, #{d}]", .{ mnem, r1, r2, base, imm7 });
            }
            return out;
        }
    }

    // Load/Store Register (unsigned immediate): ldr / str
    if ((insn & 0x3b000000) == 0x39000000) {
        const size_bits = (insn >> 30) & 0x3;
        const is_fp = ((insn >> 26) & 1) != 0;
        const opc = (insn >> 22) & 0x3;
        const imm12: u64 = @as(u64, (insn >> 10) & 0xfff) << @as(u6, @intCast(size_bits));
        const rn: u5 = @intCast((insn >> 5) & 0x1f);
        const rt: u5 = @intCast(insn & 0x1f);
        if (!is_fp and (opc == 0 or opc == 1)) {
            const is_load = opc == 1;
            const mnem: []const u8 = switch (size_bits) {
                0 => if (is_load) "ldrb" else "strb",
                1 => if (is_load) "ldrh" else "strh",
                else => if (is_load) "ldr" else "str",
            };
            const reg = a64Reg(rt, size_bits == 3, false);
            const base = a64Reg(rn, true, true);
            if (imm12 == 0) {
                out.setFmt("{s} {s}, [{s}]", .{ mnem, reg, base });
            } else {
                out.setFmt("{s} {s}, [{s}, #0x{x}]", .{ mnem, reg, base, imm12 });
            }
            return out;
        }
        if (is_fp and (opc == 0 or opc == 1) and (size_bits == 2 or size_bits == 3)) {
            const mnem = if (opc == 1) "ldr" else "str";
            const freg = if (size_bits == 3) a64_dregs[rt] else a64_sregs[rt];
            const base = a64Reg(rn, true, true);
            if (imm12 == 0) {
                out.setFmt("{s} {s}, [{s}]", .{ mnem, freg, base });
            } else {
                out.setFmt("{s} {s}, [{s}, #0x{x}]", .{ mnem, freg, base, imm12 });
            }
            return out;
        }
    }

    // Scalar FP 2-source: fmul / fdiv / fadd / fsub
    if ((insn & 0xff200c00) == 0x1e200800) {
        const ftype = (insn >> 22) & 0x3;
        const fp_op = (insn >> 12) & 0x0f;
        const rm: u5 = @intCast((insn >> 16) & 0x1f);
        const rn: u5 = @intCast((insn >> 5) & 0x1f);
        const rd: u5 = @intCast(insn & 0x1f);
        if (ftype == 0 or ftype == 1) {
            const mnem: ?[]const u8 = switch (fp_op) {
                0 => "fmul",
                1 => "fdiv",
                2 => "fadd",
                3 => "fsub",
                else => null,
            };
            if (mnem) |m| {
                const regs = if (ftype == 1) a64_dregs else a64_sregs;
                out.setFmt("{s} {s}, {s}, {s}", .{ m, regs[rd], regs[rn], regs[rm] });
                return out;
            }
        }
    }

    // Scalar FP 3-source: fmadd / fmsub
    if ((insn & 0xff000000) == 0x1f000000) {
        const ftype = (insn >> 22) & 0x3;
        const o1 = ((insn >> 21) & 1) != 0;
        const o0 = ((insn >> 15) & 1) != 0;
        if (!o1 and (ftype == 0 or ftype == 1)) {
            const rm: u5 = @intCast((insn >> 16) & 0x1f);
            const ra: u5 = @intCast((insn >> 10) & 0x1f);
            const rn: u5 = @intCast((insn >> 5) & 0x1f);
            const rd: u5 = @intCast(insn & 0x1f);
            const regs = if (ftype == 1) a64_dregs else a64_sregs;
            out.setFmt("{s} {s}, {s}, {s}, {s}", .{
                if (o0) "fmsub" else "fmadd", regs[rd], regs[rn], regs[rm], regs[ra],
            });
            return out;
        }
    }

    // Fallback: emit raw 32-bit word
    out.setFmt(".word 0x{x:0>8}", .{insn});
    return out;
}

/// Resolves a branch or PC-relative target during disassembly, scoping resolution to
/// `section_index` when `image.is_relocatable` is set.
fn resolveObjdumpTarget(image: *const BinaryImage, target: u64, section_index: ?u32) ?ResolvedSymbol {
    if (image.is_relocatable) {
        const sec_idx = section_index orelse return null;
        return image.resolveSymbolInSection(target, sec_idx);
    }
    return image.resolveSymbol(target);
}

/// Formats a resolved target symbol annotation (`<name>` or `<name+0xoff>`).
fn writeResolvedAnnotation(image: *const BinaryImage, resolved: ResolvedSymbol, w: *Io.Writer) Io.Writer.Error!void {
    const sym = image.symbols[resolved.symbol_index];
    if (resolved.offset == 0) {
        try w.print(" <{s}>", .{image.symbolName(sym)});
    } else {
        try w.print(" <{s}+0x{x}>", .{ image.symbolName(sym), resolved.offset });
    }
}

/// Renders `zest tool objdump` disassembly to `w`.
pub fn renderObjdump(gpa: Allocator, image: *const BinaryImage, opts: ObjdumpOptions, w: *Io.Writer) !void {
    if (image.arch == .unknown) {
        try w.writeAll("unsupported architecture for disassembly\n");
        return;
    }

    // Collect matching function symbols in ascending address order.
    var funcs: std.ArrayList(u32) = .empty;
    defer funcs.deinit(gpa);

    for (image.addr_order) |sym_idx| {
        const sym = image.symbols[sym_idx];
        if (!sym.is_func) continue;
        const sec_idx = sym.section_index orelse continue;
        if (sec_idx >= image.sections.len or !image.sections[sec_idx].is_exec) continue;
        if (opts.section_filter) |sflt| {
            if (!mem.eql(u8, image.sectionName(sym.section_index), sflt)) continue;
        }
        if (opts.filter) |flt| {
            if (flt.len > 0 and mem.indexOf(u8, image.symbolName(sym), flt) == null) continue;
        }
        try funcs.append(gpa, sym_idx);
    }

    var emitted = false;
    for (funcs.items) |sym_idx| {
        const sym = image.symbols[sym_idx];
        const code = image.symbolCodeSlice(sym) orelse continue;
        if (emitted) try w.writeByte('\n');
        emitted = true;

        try w.print("TEXT {s} ({s}) 0x{x:0>16} ({d} bytes)\n", .{
            image.symbolName(sym),
            image.sectionName(sym.section_index),
            sym.addr,
            code.len,
        });

        var off: usize = 0;
        var insn_count: usize = 0;
        while (off < code.len) {
            if (opts.max_insns) |cap| {
                if (insn_count >= cap) {
                    try w.print("  ... (truncated at {d} instructions)\n", .{cap});
                    break;
                }
            }

            const pc = sym.addr +% off;
            const decoded = switch (image.arch) {
                .x86_64 => decodeX86_64(code[off..], pc),
                .aarch64 => decodeAArch64(code[off..], pc),
                .unknown => unreachable,
            };
            const step: usize = @max(@as(usize, 1), @as(usize, decoded.len));
            const raw_slice = code[off..@min(code.len, off + step)];

            try w.print("  0x{x}: ", .{pc});
            if (opts.show_bytes) {
                const max_col: usize = 8;
                const shown_bytes = @min(raw_slice.len, max_col);
                for (raw_slice[0..shown_bytes]) |b| {
                    try w.print("{x:0>2} ", .{b});
                }
                var pad = shown_bytes;
                while (pad < max_col) : (pad += 1) {
                    try w.writeAll("   ");
                }
                try w.writeByte(' ');
            }
            try w.writeAll(decoded.text());

            if (decoded.branch_target) |target| {
                if (resolveObjdumpTarget(image, target, sym.section_index)) |resolved| {
                    try writeResolvedAnnotation(image, resolved, w);
                }
            } else if (decoded.pc_rel_target) |target| {
                try w.print(" ; 0x{x}", .{target});
                if (resolveObjdumpTarget(image, target, sym.section_index)) |resolved| {
                    try writeResolvedAnnotation(image, resolved, w);
                }
            }
            try w.writeByte('\n');

            off += step;
            insn_count += 1;
        }
    }
}

/// CLI entrypoint for `zest tool objdump [options] <binary>`.
pub fn runObjdump(gpa: Allocator, arena: Allocator, io: Io, args: []const []const u8) !void {
    _ = arena;

    const opts = parseObjdumpArgs(args) catch |err| {
        if (args.len == 0) {
            try Io.File.stdout().writeStreamingAll(io, usage_objdump);
            return;
        }
        std.process.fatal("invalid objdump arguments ({t})\n{s}", .{ err, usage_objdump });
    };

    if (opts.help) {
        try Io.File.stdout().writeStreamingAll(io, usage_objdump);
        return;
    }

    const path = opts.binary_path.?;
    const raw = readBinaryFile(gpa, io, path) catch |err| {
        std.process.fatal("failed to read binary '{s}': {t}", .{ path, err });
    };
    defer gpa.free(raw);

    var image = BinaryImage.parse(gpa, raw) catch |err| {
        std.process.fatal("failed to parse binary '{s}': {t}", .{ path, err });
    };
    defer image.deinit();

    var out_buf: [8192]u8 = undefined;
    var stdout = Io.File.stdout().writer(io, &out_buf);
    try renderObjdump(gpa, &image, opts, &stdout.interface);
    try stdout.interface.flush();
}

// ============================================================================
// Unit Tests
// ============================================================================

const testing = std.testing;

fn appendInt(comptime T: type, list: *std.ArrayList(u8), gpa: Allocator, val: T) !void {
    var buf: [@sizeOf(T)]u8 = undefined;
    mem.writeInt(T, &buf, val, .little);
    try list.appendSlice(gpa, &buf);
}

fn appendZeros(list: *std.ArrayList(u8), gpa: Allocator, count: usize) !void {
    try list.appendNTimes(gpa, 0, count);
}

fn appendFixedName(list: *std.ArrayList(u8), gpa: Allocator, name: []const u8, comptime width: usize) !void {
    var buf: [width]u8 = @splat(0);
    const n = @min(name.len, width);
    @memcpy(buf[0..n], name[0..n]);
    try list.appendSlice(gpa, &buf);
}

/// Builds a synthetic little-endian ELF64 binary with `.text`, `.text.unlikely`,
/// `.rodata`, `.data`, `.bss`, `.shstrtab`, and either `.symtab`/`.strtab` or
/// stripped `.dynsym`/`.dynstr`.
fn buildSyntheticElf64(gpa: Allocator, stripped: bool) ![]u8 {
    var buf: std.ArrayList(u8) = .empty;
    errdefer buf.deinit(gpa);

    // Reserve 64-byte ELF64 header at offset 0.
    try appendZeros(&buf, gpa, 64);

    // .text machine code at vaddr 0x401000:
    //   hot_add (0x401000, size 24):
    //     55                          push rbp
    //     48 89 e5                    mov rbp, rsp
    //     48 8b 44 f7 10              mov rax, qword ptr [rdi + rsi*8 + 0x10]
    //     e8 0a 00 00 00              call 0x401018 (helper_fn)
    //     48 8d 05 eb 0f 00 00        lea rax, [rip + 0xfeb] -> 0x402000 (kConstTable)
    //     5d                          pop rbp
    //     c3                          ret
    //     90                          nop
    //   helper_fn (0x401018, size 5):
    //     31 c0                       xor eax, eax
    //     74 00                       je 0x40101c
    //     c3                          ret
    const text_bytes = [_]u8{
        // hot_add (24 bytes)
        0x55,
        0x48,
        0x89,
        0xe5,
        0x48,
        0x8b,
        0x44,
        0xf7,
        0x10,
        0xe8,
        0x0a,
        0x00,
        0x00,
        0x00,
        0x48,
        0x8d,
        0x05,
        0xeb,
        0x0f,
        0x00,
        0x00,
        0x5d,
        0xc3,
        0x90,
        // helper_fn (5 bytes) at 0x401018
        0x31,
        0xc0,
        0x74,
        0x00,
        0xc3,
    };
    const text_off = buf.items.len;
    try buf.appendSlice(gpa, &text_bytes);

    // .text.unlikely at vaddr 0x401800:
    //   cold_panic (0x401800, size 3): 0f 0b c3 (ud2; ret)
    const unlikely_bytes = [_]u8{ 0x0f, 0x0b, 0xc3 };
    const unlikely_off = buf.items.len;
    try buf.appendSlice(gpa, &unlikely_bytes);

    // .rodata at vaddr 0x402000 (16 bytes)
    const rodata_off = buf.items.len;
    try appendZeros(&buf, gpa, 16);

    // .data at vaddr 0x403000 (8 bytes)
    const data_off = buf.items.len;
    try appendZeros(&buf, gpa, 8);

    // .shstrtab
    const shstrtab_off = buf.items.len;
    var shstr: std.ArrayList(u8) = .empty;
    defer shstr.deinit(gpa);
    try shstr.append(gpa, 0);
    const sh_text_name: u32 = @intCast(shstr.items.len);
    try shstr.appendSlice(gpa, ".text\x00");
    const sh_unlikely_name: u32 = @intCast(shstr.items.len);
    try shstr.appendSlice(gpa, ".text.unlikely\x00");
    const sh_rodata_name: u32 = @intCast(shstr.items.len);
    try shstr.appendSlice(gpa, ".rodata\x00");
    const sh_data_name: u32 = @intCast(shstr.items.len);
    try shstr.appendSlice(gpa, ".data\x00");
    const sh_bss_name: u32 = @intCast(shstr.items.len);
    try shstr.appendSlice(gpa, ".bss\x00");
    const sh_symtab_name: u32 = @intCast(shstr.items.len);
    try shstr.appendSlice(gpa, if (stripped) ".dynsym\x00" else ".symtab\x00");
    const sh_strtab_name: u32 = @intCast(shstr.items.len);
    try shstr.appendSlice(gpa, if (stripped) ".dynstr\x00" else ".strtab\x00");
    const sh_shstrtab_name: u32 = @intCast(shstr.items.len);
    try shstr.appendSlice(gpa, ".shstrtab\x00");
    try buf.appendSlice(gpa, shstr.items);

    // .strtab / .dynstr
    const strtab_off = buf.items.len;
    var strtab: std.ArrayList(u8) = .empty;
    defer strtab.deinit(gpa);
    try strtab.append(gpa, 0);
    const sym_hot_name: u32 = @intCast(strtab.items.len);
    try strtab.appendSlice(gpa, "hot_add\x00");
    const sym_helper_name: u32 = @intCast(strtab.items.len);
    try strtab.appendSlice(gpa, "helper_fn\x00");
    const sym_cold_name: u32 = @intCast(strtab.items.len);
    try strtab.appendSlice(gpa, "cold_panic\x00");
    const sym_const_name: u32 = @intCast(strtab.items.len);
    try strtab.appendSlice(gpa, "kConstTable\x00");
    const sym_global_name: u32 = @intCast(strtab.items.len);
    try strtab.appendSlice(gpa, "gCounter\x00");
    const sym_bss_name: u32 = @intCast(strtab.items.len);
    try strtab.appendSlice(gpa, "gScratch\x00");
    const sym_undef_name: u32 = @intCast(strtab.items.len);
    try strtab.appendSlice(gpa, "external_printf\x00");
    try buf.appendSlice(gpa, strtab.items);

    // Align to 8 bytes before symtab.
    while (buf.items.len % 8 != 0) try buf.append(gpa, 0);
    const symtab_off = buf.items.len;
    const writeSym = struct {
        fn put(
            l: *std.ArrayList(u8),
            a: Allocator,
            name_off: u32,
            bind: u8,
            typ: u8,
            shndx: u16,
            val: u64,
            size: u64,
        ) !void {
            try appendInt(u32, l, a, name_off);
            try l.append(a, (bind << 4) | (typ & 0x0f));
            try l.append(a, 0);
            try appendInt(u16, l, a, shndx);
            try appendInt(u64, l, a, val);
            try appendInt(u64, l, a, size);
        }
    }.put;

    try writeSym(&buf, gpa, 0, 0, 0, 0, 0, 0);
    try writeSym(&buf, gpa, sym_hot_name, 1, 2, 1, 0x401000, 24);
    try writeSym(&buf, gpa, sym_helper_name, 0, 2, 1, 0x401018, 5);
    try writeSym(&buf, gpa, sym_cold_name, 1, 2, 2, 0x401800, 3);
    try writeSym(&buf, gpa, sym_const_name, 0, 1, 3, 0x402000, 16);
    try writeSym(&buf, gpa, sym_global_name, 1, 1, 4, 0x403000, 8);
    try writeSym(&buf, gpa, sym_bss_name, 1, 1, 5, 0x404000, 64);
    try writeSym(&buf, gpa, sym_undef_name, 1, 2, 0, 0, 0);
    const symtab_size = buf.items.len - symtab_off;

    // Align to 8 bytes before section headers.
    while (buf.items.len % 8 != 0) try buf.append(gpa, 0);
    const shoff = buf.items.len;
    const writeShdr = struct {
        fn put(
            l: *std.ArrayList(u8),
            a: Allocator,
            name_off: u32,
            sh_type: u32,
            flags: u64,
            addr: u64,
            off: u64,
            size: u64,
            link: u32,
            entsize: u64,
        ) !void {
            try appendInt(u32, l, a, name_off);
            try appendInt(u32, l, a, sh_type);
            try appendInt(u64, l, a, flags);
            try appendInt(u64, l, a, addr);
            try appendInt(u64, l, a, off);
            try appendInt(u64, l, a, size);
            try appendInt(u32, l, a, link);
            try appendInt(u32, l, a, 0);
            try appendInt(u64, l, a, 8);
            try appendInt(u64, l, a, entsize);
        }
    }.put;

    try writeShdr(&buf, gpa, 0, 0, 0, 0, 0, 0, 0, 0);
    try writeShdr(&buf, gpa, sh_text_name, 1, 0x6, 0x401000, text_off, text_bytes.len, 0, 0);
    try writeShdr(&buf, gpa, sh_unlikely_name, 1, 0x6, 0x401800, unlikely_off, unlikely_bytes.len, 0, 0);
    try writeShdr(&buf, gpa, sh_rodata_name, 1, 0x2, 0x402000, rodata_off, 16, 0, 0);
    try writeShdr(&buf, gpa, sh_data_name, 1, 0x3, 0x403000, data_off, 8, 0, 0);
    try writeShdr(&buf, gpa, sh_bss_name, 8, 0x3, 0x404000, data_off + 8, 64, 0, 0);
    try writeShdr(&buf, gpa, sh_symtab_name, if (stripped) 11 else 2, 0, 0, symtab_off, symtab_size, 7, 24);
    try writeShdr(&buf, gpa, sh_strtab_name, 3, 0, 0, strtab_off, strtab.items.len, 0, 0);
    try writeShdr(&buf, gpa, sh_shstrtab_name, 3, 0, 0, shstrtab_off, shstr.items.len, 0, 0);

    @memcpy(buf.items[0..4], "\x7fELF");
    buf.items[4] = 2;
    buf.items[5] = 1;
    buf.items[6] = 1;
    mem.writeInt(u16, buf.items[16..18], 2, .little);
    mem.writeInt(u16, buf.items[18..20], 62, .little);
    mem.writeInt(u32, buf.items[20..24], 1, .little);
    mem.writeInt(u64, buf.items[40..48], shoff, .little);
    mem.writeInt(u16, buf.items[52..54], 64, .little);
    mem.writeInt(u16, buf.items[58..60], 64, .little);
    mem.writeInt(u16, buf.items[60..62], 9, .little);
    mem.writeInt(u16, buf.items[62..64], 8, .little);

    return try buf.toOwnedSlice(gpa);
}

/// Builds a synthetic Mach-O 64-bit AArch64 binary with `__text` and `__data`
/// plus `LC_SYMTAB` symbols to test neighbor-address size calculation and AArch64 disassembly.
fn buildSyntheticMachO64Arm64(gpa: Allocator) ![]u8 {
    var buf: std.ArrayList(u8) = .empty;
    errdefer buf.deinit(gpa);

    const sizeofcmds: u32 = 232 + 24;
    const text_off: u32 = 32 + sizeofcmds;

    const code_words = [_]u32{
        0x94000003, // bl 0x10000100c (_leaf)
        0xd503201f, // nop
        0xd65f03c0, // ret
        0x8b010000, // add x0, x0, x1
        0xd65f03c0, // ret
    };
    const text_size: u64 = code_words.len * 4;
    const data_off: u32 = text_off + @as(u32, @intCast(text_size));
    const data_size: u64 = 16;

    const sym_off: u32 = data_off + @as(u32, @intCast(data_size));
    const nsyms: u32 = 4;
    const str_off: u32 = sym_off + nsyms * 16;

    var strtab: std.ArrayList(u8) = .empty;
    defer strtab.deinit(gpa);
    try strtab.append(gpa, 0);
    const s_entry: u32 = @intCast(strtab.items.len);
    try strtab.appendSlice(gpa, "_entry\x00");
    const s_alias: u32 = @intCast(strtab.items.len);
    try strtab.appendSlice(gpa, "_entry_alias\x00");
    const s_leaf: u32 = @intCast(strtab.items.len);
    try strtab.appendSlice(gpa, "_leaf\x00");
    const s_data: u32 = @intCast(strtab.items.len);
    try strtab.appendSlice(gpa, "_global_var\x00");

    // Mach-O 64 header
    try appendInt(u32, &buf, gpa, 0xfeedfacf);
    try appendInt(u32, &buf, gpa, 0x0100000c);
    try appendInt(u32, &buf, gpa, 0);
    try appendInt(u32, &buf, gpa, 2);
    try appendInt(u32, &buf, gpa, 2);
    try appendInt(u32, &buf, gpa, sizeofcmds);
    try appendInt(u32, &buf, gpa, 0);
    try appendInt(u32, &buf, gpa, 0);

    // LC_SEGMENT_64
    try appendInt(u32, &buf, gpa, 0x19);
    try appendInt(u32, &buf, gpa, 232);
    try appendFixedName(&buf, gpa, "__TEXT", 16);
    try appendInt(u64, &buf, gpa, 0x100001000);
    try appendInt(u64, &buf, gpa, 0x2000);
    try appendInt(u64, &buf, gpa, text_off);
    try appendInt(u64, &buf, gpa, text_size + data_size);
    try appendInt(u32, &buf, gpa, 7);
    try appendInt(u32, &buf, gpa, 5);
    try appendInt(u32, &buf, gpa, 2);
    try appendInt(u32, &buf, gpa, 0);

    // Section 1: __text
    try appendFixedName(&buf, gpa, "__text", 16);
    try appendFixedName(&buf, gpa, "__TEXT", 16);
    try appendInt(u64, &buf, gpa, 0x100001000);
    try appendInt(u64, &buf, gpa, text_size);
    try appendInt(u32, &buf, gpa, text_off);
    try appendInt(u32, &buf, gpa, 2);
    try appendInt(u32, &buf, gpa, 0);
    try appendInt(u32, &buf, gpa, 0);
    try appendInt(u32, &buf, gpa, 0x80000400);
    try appendInt(u32, &buf, gpa, 0);
    try appendInt(u32, &buf, gpa, 0);
    try appendInt(u32, &buf, gpa, 0);

    // Section 2: __data
    try appendFixedName(&buf, gpa, "__data", 16);
    try appendFixedName(&buf, gpa, "__DATA", 16);
    try appendInt(u64, &buf, gpa, 0x100002000);
    try appendInt(u64, &buf, gpa, data_size);
    try appendInt(u32, &buf, gpa, data_off);
    try appendInt(u32, &buf, gpa, 3);
    try appendInt(u32, &buf, gpa, 0);
    try appendInt(u32, &buf, gpa, 0);
    try appendInt(u32, &buf, gpa, 0);
    try appendInt(u32, &buf, gpa, 0);
    try appendInt(u32, &buf, gpa, 0);
    try appendInt(u32, &buf, gpa, 0);

    // LC_SYMTAB
    try appendInt(u32, &buf, gpa, 0x2);
    try appendInt(u32, &buf, gpa, 24);
    try appendInt(u32, &buf, gpa, sym_off);
    try appendInt(u32, &buf, gpa, nsyms);
    try appendInt(u32, &buf, gpa, str_off);
    try appendInt(u32, &buf, gpa, @intCast(strtab.items.len));

    for (code_words) |w| try appendInt(u32, &buf, gpa, w);
    try appendZeros(&buf, gpa, data_size);

    // nlist_64 entries
    try appendInt(u32, &buf, gpa, s_entry);
    try buf.append(gpa, 0x0f);
    try buf.append(gpa, 1);
    try appendInt(u16, &buf, gpa, 0);
    try appendInt(u64, &buf, gpa, 0x100001000);

    try appendInt(u32, &buf, gpa, s_alias);
    try buf.append(gpa, 0x0e);
    try buf.append(gpa, 1);
    try appendInt(u16, &buf, gpa, 0);
    try appendInt(u64, &buf, gpa, 0x100001000);

    try appendInt(u32, &buf, gpa, s_leaf);
    try buf.append(gpa, 0x0e);
    try buf.append(gpa, 1);
    try appendInt(u16, &buf, gpa, 0);
    try appendInt(u64, &buf, gpa, 0x10000100c);

    try appendInt(u32, &buf, gpa, s_data);
    try buf.append(gpa, 0x0f);
    try buf.append(gpa, 2);
    try appendInt(u16, &buf, gpa, 0);
    try appendInt(u64, &buf, gpa, 0x100002000);

    try buf.appendSlice(gpa, strtab.items);
    return try buf.toOwnedSlice(gpa);
}

/// Builds a synthetic PE32+ (x86_64) binary with `.text` and `.rdata` plus COFF
/// symbol table + long-name string table.
fn buildSyntheticPeCoff(gpa: Allocator) ![]u8 {
    var buf: std.ArrayList(u8) = .empty;
    errdefer buf.deinit(gpa);

    try appendZeros(&buf, gpa, 0x40);
    buf.items[0] = 'M';
    buf.items[1] = 'Z';
    mem.writeInt(u32, buf.items[0x3c..0x40], 0x40, .little);

    const code_off: u32 = 0x120;
    const code_bytes = [_]u8{
        0x48, 0x89, 0xc8,
        0xc3, 0x90, 0x90,
        0x90, 0x90,
    };
    const rdata_off: u32 = code_off + code_bytes.len;
    const rdata_len: u32 = 16;
    const symtab_off: u32 = rdata_off + rdata_len;

    var strtab: std.ArrayList(u8) = .empty;
    defer strtab.deinit(gpa);
    try appendInt(u32, &strtab, gpa, 0);
    const long_sym_off: u32 = @intCast(strtab.items.len);
    try strtab.appendSlice(gpa, "very_long_pe_symbol_name\x00");
    mem.writeInt(u32, strtab.items[0..4], @intCast(strtab.items.len), .little);

    try buf.appendSlice(gpa, "PE\x00\x00");
    try appendInt(u16, &buf, gpa, 0x8664);
    try appendInt(u16, &buf, gpa, 2);
    try appendInt(u32, &buf, gpa, 0);
    try appendInt(u32, &buf, gpa, symtab_off);
    try appendInt(u32, &buf, gpa, 3);
    try appendInt(u16, &buf, gpa, 112);
    try appendInt(u16, &buf, gpa, 0x0022);

    const opt_start = buf.items.len;
    try appendZeros(&buf, gpa, 112);
    mem.writeInt(u16, buf.items[opt_start..][0..2], 0x020b, .little);
    mem.writeInt(u64, buf.items[opt_start + 24 ..][0..8], 0x140000000, .little);

    try appendFixedName(&buf, gpa, ".text", 8);
    try appendInt(u32, &buf, gpa, code_bytes.len);
    try appendInt(u32, &buf, gpa, 0x1000);
    try appendInt(u32, &buf, gpa, code_bytes.len);
    try appendInt(u32, &buf, gpa, code_off);
    try appendZeros(&buf, gpa, 12);
    try appendInt(u32, &buf, gpa, 0x60000020);

    try appendFixedName(&buf, gpa, ".rdata", 8);
    try appendInt(u32, &buf, gpa, rdata_len);
    try appendInt(u32, &buf, gpa, 0x2000);
    try appendInt(u32, &buf, gpa, rdata_len);
    try appendInt(u32, &buf, gpa, rdata_off);
    try appendZeros(&buf, gpa, 12);
    try appendInt(u32, &buf, gpa, 0x40000040);

    while (buf.items.len < code_off) try buf.append(gpa, 0);
    try buf.appendSlice(gpa, &code_bytes);
    try appendZeros(&buf, gpa, rdata_len);

    try appendFixedName(&buf, gpa, "pe_main", 8);
    try appendInt(u32, &buf, gpa, 0);
    try appendInt(u16, &buf, gpa, 1);
    try appendInt(u16, &buf, gpa, 0x20);
    try buf.append(gpa, 2);
    try buf.append(gpa, 1);
    try appendZeros(&buf, gpa, 18);

    try appendInt(u32, &buf, gpa, 0);
    try appendInt(u32, &buf, gpa, long_sym_off);
    try appendInt(u32, &buf, gpa, 0);
    try appendInt(u16, &buf, gpa, 2);
    try appendInt(u16, &buf, gpa, 0);
    try buf.append(gpa, 3);
    try buf.append(gpa, 0);

    try buf.appendSlice(gpa, strtab.items);
    return try buf.toOwnedSlice(gpa);
}

test "ELF64 parser extracts sections including .text.unlikely, symbol sizes, kinds, and stripped .dynsym fallback" {
    const elf = try buildSyntheticElf64(testing.allocator, false);
    defer testing.allocator.free(elf);

    var img = try BinaryImage.parse(testing.allocator, elf);
    defer img.deinit();

    try testing.expectEqual(Format.elf64, img.format);
    try testing.expectEqual(Arch.x86_64, img.arch);
    try testing.expectEqual(@as(usize, 7), img.symbols.len);

    var saw_cold = false;
    var saw_hot = false;
    var saw_undef = false;
    for (img.symbols) |sym| {
        const name = img.symbolName(sym);
        if (mem.eql(u8, name, "hot_add")) {
            saw_hot = true;
            try testing.expectEqual(@as(u64, 0x401000), sym.addr);
            try testing.expectEqual(@as(u64, 24), sym.size);
            try testing.expectEqual(@as(u8, 'T'), sym.kind);
            try testing.expectEqualStrings(".text", img.sectionName(sym.section_index));
        } else if (mem.eql(u8, name, "cold_panic")) {
            saw_cold = true;
            try testing.expectEqual(@as(u64, 0x401800), sym.addr);
            try testing.expectEqual(@as(u64, 3), sym.size);
            try testing.expectEqual(@as(u8, 'T'), sym.kind);
            try testing.expectEqualStrings(".text.unlikely", img.sectionName(sym.section_index));
        } else if (mem.eql(u8, name, "external_printf")) {
            saw_undef = true;
            try testing.expectEqual(@as(u8, 'U'), sym.kind);
            try testing.expect(!sym.is_defined);
        }
    }
    try testing.expect(saw_hot and saw_cold and saw_undef);

    const stripped = try buildSyntheticElf64(testing.allocator, true);
    defer testing.allocator.free(stripped);
    var stripped_img = try BinaryImage.parse(testing.allocator, stripped);
    defer stripped_img.deinit();
    try testing.expectEqual(@as(usize, 7), stripped_img.symbols.len);
}

test "Mach-O 64 parser computes neighbor-address symbol sizes including aliases" {
    const macho = try buildSyntheticMachO64Arm64(testing.allocator);
    defer testing.allocator.free(macho);

    var img = try BinaryImage.parse(testing.allocator, macho);
    defer img.deinit();

    try testing.expectEqual(Format.macho64, img.format);
    try testing.expectEqual(Arch.aarch64, img.arch);
    try testing.expectEqual(@as(usize, 4), img.symbols.len);

    for (img.symbols) |sym| {
        const name = img.symbolName(sym);
        if (mem.eql(u8, name, "_entry")) {
            try testing.expectEqual(@as(u64, 12), sym.size);
            try testing.expectEqual(@as(u8, 'T'), sym.kind);
            try testing.expectEqualStrings("__text", img.sectionName(sym.section_index));
        } else if (mem.eql(u8, name, "_entry_alias")) {
            try testing.expectEqual(@as(u64, 12), sym.size);
            try testing.expectEqual(@as(u8, 't'), sym.kind);
        } else if (mem.eql(u8, name, "_leaf")) {
            try testing.expectEqual(@as(u64, 8), sym.size);
            try testing.expectEqual(@as(u8, 't'), sym.kind);
        } else if (mem.eql(u8, name, "_global_var")) {
            try testing.expectEqual(@as(u64, 16), sym.size);
            try testing.expectEqual(@as(u8, 'D'), sym.kind);
        }
    }
}

test "PE/COFF parser extracts ImageBase-rebased addresses, aux-skipped symbols, and long names" {
    const pe = try buildSyntheticPeCoff(testing.allocator);
    defer testing.allocator.free(pe);

    var img = try BinaryImage.parse(testing.allocator, pe);
    defer img.deinit();

    try testing.expectEqual(Format.pe_coff, img.format);
    try testing.expectEqual(Arch.x86_64, img.arch);
    try testing.expectEqual(@as(usize, 2), img.symbols.len);

    try testing.expectEqualStrings("pe_main", img.symbolName(img.symbols[0]));
    try testing.expectEqual(@as(u64, 0x140001000), img.symbols[0].addr);
    try testing.expectEqual(@as(u64, 8), img.symbols[0].size);
    try testing.expectEqual(@as(u8, 'T'), img.symbols[0].kind);

    try testing.expectEqualStrings("very_long_pe_symbol_name", img.symbolName(img.symbols[1]));
    try testing.expectEqual(@as(u64, 0x140002000), img.symbols[1].addr);
    try testing.expectEqual(@as(u64, 16), img.symbols[1].size);
    try testing.expectEqual(@as(u8, 'r'), img.symbols[1].kind);
}

test "malformed, truncated, and integer-overflowing ELF64, Mach-O 64, and PE/COFF inputs return clean errors" {
    try testing.expectError(error.TruncatedBinary, BinaryImage.parse(testing.allocator, ""));
    try testing.expectError(error.InvalidBinary, BinaryImage.parse(testing.allocator, "NOT_A_BINARY_HEADER_1234"));

    // ELF64 with u64 overflow in e_shoff + e_shnum * e_shentsize
    {
        var bad: [64]u8 = @splat(0);
        @memcpy(bad[0..4], "\x7fELF");
        bad[4] = 2;
        bad[5] = 1;
        mem.writeInt(u64, bad[40..48], math.maxInt(u64) - 16, .little);
        mem.writeInt(u16, bad[58..60], 64, .little);
        mem.writeInt(u16, bad[60..62], 4, .little);
        try testing.expectError(error.TruncatedBinary, BinaryImage.parse(testing.allocator, &bad));
    }

    // Mach-O 64 with cmdsize == 0 (infinite loop hazard)
    {
        var bad: [64]u8 = @splat(0);
        mem.writeInt(u32, bad[0..4], 0xfeedfacf, .little);
        mem.writeInt(u32, bad[16..20], 1, .little);
        mem.writeInt(u32, bad[20..24], 32, .little);
        mem.writeInt(u32, bad[32..36], 0x19, .little);
        mem.writeInt(u32, bad[36..40], 0, .little);
        try testing.expectError(error.InvalidBinary, BinaryImage.parse(testing.allocator, &bad));
    }

    // PE with overflowing e_lfanew
    {
        var bad: [64]u8 = @splat(0);
        bad[0] = 'M';
        bad[1] = 'Z';
        mem.writeInt(u32, bad[0x3c..0x40], math.maxInt(u32), .little);
        try testing.expectError(error.TruncatedBinary, BinaryImage.parse(testing.allocator, &bad));
    }

    // Truncated prefixes of valid synthetic ELF, Mach-O, and PE must never panic
    const valid_elf = try buildSyntheticElf64(testing.allocator, false);
    defer testing.allocator.free(valid_elf);
    for ([_]usize{ 4, 16, 63, 80, valid_elf.len - 10 }) |cut| {
        const res = BinaryImage.parse(testing.allocator, valid_elf[0..cut]);
        if (res) |*img| {
            var copy = img.*;
            copy.deinit();
        } else |_| {}
    }

    const valid_macho = try buildSyntheticMachO64Arm64(testing.allocator);
    defer testing.allocator.free(valid_macho);
    for ([_]usize{ 4, 31, 60, valid_macho.len - 5 }) |cut| {
        const res = BinaryImage.parse(testing.allocator, valid_macho[0..cut]);
        if (res) |*img| {
            var copy = img.*;
            copy.deinit();
        } else |_| {}
    }

    const valid_pe = try buildSyntheticPeCoff(testing.allocator);
    defer testing.allocator.free(valid_pe);
    for ([_]usize{ 2, 0x3f, 0x44, 0x60, valid_pe.len - 5 }) |cut| {
        const res = BinaryImage.parse(testing.allocator, valid_pe[0..cut]);
        if (res) |*img| {
            var copy = img.*;
            copy.deinit();
        } else |_| {}
    }
}

test "nm CLI parsing and rendering: sort modes, size, section, filter, top-n, json, and --" {
    const opts = try parseNmArgs(&.{ "-sort=size", "-section", "-s=hot", "-n=5", "--", "-weird-bin" });
    try testing.expectEqual(NmSortMode.size, opts.sort);
    try testing.expect(opts.show_section);
    try testing.expectEqualStrings("hot", opts.filter.?);
    try testing.expectEqual(@as(?usize, 5), opts.limit);
    try testing.expectEqualStrings("-weird-bin", opts.binary_path.?);

    const elf = try buildSyntheticElf64(testing.allocator, false);
    defer testing.allocator.free(elf);
    var img = try BinaryImage.parse(testing.allocator, elf);
    defer img.deinit();

    {
        var aw: Io.Writer.Allocating = .init(testing.allocator);
        defer aw.deinit();
        try renderNm(testing.allocator, &img, .{ .sort = .size, .show_section = true, .limit = 3 }, &aw.writer);
        const out = aw.written();
        const pos_scratch = mem.indexOf(u8, out, "gScratch") orelse return error.TestUnexpectedResult;
        const pos_hot = mem.indexOf(u8, out, "hot_add") orelse return error.TestUnexpectedResult;
        const pos_const = mem.indexOf(u8, out, "kConstTable") orelse return error.TestUnexpectedResult;
        try testing.expect(pos_scratch < pos_hot and pos_hot < pos_const);
        try testing.expect(mem.indexOf(u8, out, "64") != null);
        try testing.expect(mem.indexOf(u8, out, ".bss") != null);
        try testing.expect(mem.indexOf(u8, out, ".text") != null);
        try testing.expect(mem.indexOf(u8, out, "helper_fn") == null);
    }

    {
        var aw: Io.Writer.Allocating = .init(testing.allocator);
        defer aw.deinit();
        try renderNm(testing.allocator, &img, .{ .sort = .name, .show_section = true, .filter = "cold" }, &aw.writer);
        const out = aw.written();
        try testing.expect(mem.indexOf(u8, out, "cold_panic") != null);
        try testing.expect(mem.indexOf(u8, out, ".text.unlikely") != null);
        try testing.expect(mem.indexOf(u8, out, "hot_add") == null);
    }

    {
        var aw: Io.Writer.Allocating = .init(testing.allocator);
        defer aw.deinit();
        try renderNm(testing.allocator, &img, .{ .sort = .addr, .json = true }, &aw.writer);
        const out = aw.written();
        try testing.expect(mem.indexOf(u8, out, "\"format\":\"elf64\"") != null);
        try testing.expect(mem.indexOf(u8, out, "\"arch\":\"x86_64\"") != null);
        try testing.expect(mem.indexOf(u8, out, "\"section\":\".text.unlikely\"") != null);
    }
}

test "x86_64 decoder covers REX, SIB, RIP-relative, SSE2, AVX2/VEX/FMA3, and unknown opcode fallback" {
    {
        const insn = decodeX86_64(&.{0x55}, 0x401000);
        try testing.expectEqual(@as(u8, 1), insn.len);
        try testing.expectEqualStrings("push rbp", insn.text());
    }
    {
        const insn = decodeX86_64(&.{ 0x48, 0x8b, 0x44, 0xf7, 0x10 }, 0x401000);
        try testing.expectEqual(@as(u8, 5), insn.len);
        try testing.expect(mem.indexOf(u8, insn.text(), "mov rax,") != null);
        try testing.expect(mem.indexOf(u8, insn.text(), "rdi + rsi*8 + 0x10") != null);
    }
    {
        const insn = decodeX86_64(&.{ 0x48, 0x8d, 0x05, 0x00, 0x01, 0x00, 0x00 }, 0x401000);
        try testing.expectEqual(@as(u8, 7), insn.len);
        try testing.expectEqual(@as(?u64, 0x401107), insn.pc_rel_target);
        try testing.expect(mem.indexOf(u8, insn.text(), "lea rax,") != null);
    }
    {
        const insn = decodeX86_64(&.{ 0xf2, 0x0f, 0x58, 0xc1 }, 0x401000);
        try testing.expectEqual(@as(u8, 4), insn.len);
        try testing.expectEqualStrings("addsd xmm0, xmm1", insn.text());
    }
    {
        const insn = decodeX86_64(&.{ 0xc5, 0xf5, 0x58, 0xc2 }, 0x401000);
        try testing.expectEqual(@as(u8, 4), insn.len);
        try testing.expectEqualStrings("vaddpd ymm0, ymm1, ymm2", insn.text());
    }
    {
        const insn = decodeX86_64(&.{ 0xc4, 0xe2, 0xf5, 0xb8, 0xc2 }, 0x401000);
        try testing.expectEqual(@as(u8, 5), insn.len);
        try testing.expectEqualStrings("vfmadd231pd ymm0, ymm1, ymm2", insn.text());
    }
    {
        const insn = decodeX86_64(&.{ 0xc5, 0xf8, 0x77 }, 0x401000);
        try testing.expectEqual(@as(u8, 3), insn.len);
        try testing.expectEqualStrings("vzeroupper", insn.text());
    }
    {
        const insn = decodeX86_64(&.{ 0x06, 0x90 }, 0x401000);
        try testing.expectEqual(@as(u8, 1), insn.len);
        try testing.expectEqualStrings(".byte 0x06", insn.text());
    }
}

test "AArch64 decoder covers branches, ALU, load/store pairs, FP, and unknown word fallback" {
    const putWord = struct {
        fn w(v: u32) [4]u8 {
            var b: [4]u8 = undefined;
            mem.writeInt(u32, &b, v, .little);
            return b;
        }
    }.w;

    {
        const b = putWord(0x94000003);
        const insn = decodeAArch64(&b, 0x1000);
        try testing.expectEqual(@as(u8, 4), insn.len);
        try testing.expectEqual(@as(?u64, 0x100c), insn.branch_target);
        try testing.expect(mem.indexOf(u8, insn.text(), "bl 0x100c") != null);
    }
    {
        const b = putWord(0xa9bf7bfd);
        const insn = decodeAArch64(&b, 0x1000);
        try testing.expectEqual(@as(u8, 4), insn.len);
        try testing.expect(mem.indexOf(u8, insn.text(), "stp x29, x30") != null);
    }
    {
        const b = putWord(0x8b010000);
        const insn = decodeAArch64(&b, 0x1000);
        try testing.expectEqualStrings("add x0, x0, x1", insn.text());
    }
    {
        const b = putWord(0x1e622820);
        const insn = decodeAArch64(&b, 0x1000);
        try testing.expectEqualStrings("fadd d0, d1, d2", insn.text());
    }
    {
        const b = putWord(0x00000000);
        const insn = decodeAArch64(&b, 0x1000);
        try testing.expectEqual(@as(u8, 4), insn.len);
        try testing.expectEqualStrings(".word 0x00000000", insn.text());
    }
}

test "objdump renders x86_64 ELF64 and AArch64 Mach-O 64 with symbol resolution and filters" {
    const opts = try parseObjdumpArgs(&.{ "-s=hot", "-no-bytes", "-max-insns=10", "--", "app" });
    try testing.expectEqualStrings("hot", opts.filter.?);
    try testing.expect(!opts.show_bytes);
    try testing.expectEqual(@as(?usize, 10), opts.max_insns);
    try testing.expectEqualStrings("app", opts.binary_path.?);

    {
        const elf = try buildSyntheticElf64(testing.allocator, false);
        defer testing.allocator.free(elf);
        var img = try BinaryImage.parse(testing.allocator, elf);
        defer img.deinit();

        var aw: Io.Writer.Allocating = .init(testing.allocator);
        defer aw.deinit();
        try renderObjdump(testing.allocator, &img, .{ .filter = "hot_add" }, &aw.writer);
        const out = aw.written();
        try testing.expect(mem.indexOf(u8, out, "TEXT hot_add (.text)") != null);
        try testing.expect(mem.indexOf(u8, out, "call 0x401018 <helper_fn>") != null);
        try testing.expect(mem.indexOf(u8, out, "<kConstTable>") != null);
        try testing.expect(mem.indexOf(u8, out, "TEXT cold_panic") == null);
    }

    {
        const macho = try buildSyntheticMachO64Arm64(testing.allocator);
        defer testing.allocator.free(macho);
        var img = try BinaryImage.parse(testing.allocator, macho);
        defer img.deinit();

        var aw: Io.Writer.Allocating = .init(testing.allocator);
        defer aw.deinit();
        try renderObjdump(testing.allocator, &img, .{ .filter = "_entry" }, &aw.writer);
        const out = aw.written();
        try testing.expect(mem.indexOf(u8, out, "TEXT _entry (__text)") != null);
        try testing.expect(mem.indexOf(u8, out, "bl 0x10000100c <_leaf>") != null);
    }
}

test "real Zest-compiled ELF64 binary dogfood via /proc/self/exe" {
    if (builtin.os.tag != .linux) return;

    const io = testing.io;
    var file = try Io.Dir.openFileAbsolute(io, "/proc/self/exe", .{});
    defer file.close(io);
    var rbuf: [8192]u8 = undefined;
    var fr = file.reader(io, &rbuf);
    const raw = try fr.interface.allocRemaining(testing.allocator, .limited(max_binary_bytes));
    defer testing.allocator.free(raw);

    var img = try BinaryImage.parse(testing.allocator, raw);
    defer img.deinit();

    try testing.expectEqual(Format.elf64, img.format);
    try testing.expect(img.symbols.len > 10);

    {
        var aw: Io.Writer.Allocating = .init(testing.allocator);
        defer aw.deinit();
        try renderNm(testing.allocator, &img, .{ .sort = .size, .show_section = true, .limit = 10 }, &aw.writer);
        try testing.expect(aw.written().len > 50);
    }

    {
        var aw: Io.Writer.Allocating = .init(testing.allocator);
        defer aw.deinit();
        try renderObjdump(testing.allocator, &img, .{ .filter = "decodeX86_64", .max_insns = 40 }, &aw.writer);
        const out = aw.written();
        try testing.expect(mem.indexOf(u8, out, "TEXT ") != null);
        try testing.expect(mem.indexOf(u8, out, "decodeX86_64") != null);
    }
}

test "expanded CLI flags, x86_64/AArch64 instruction coverage, and malformed binary edge cases" {
    // nm CLI error and flag paths
    try testing.expectError(error.MissingBinaryPath, parseNmArgs(&.{}));
    try testing.expectError(error.UnknownFlag, parseNmArgs(&.{ "-bogus", "bin" }));
    try testing.expectError(error.InvalidFlagValue, parseNmArgs(&.{ "-sort=bogus", "bin" }));
    try testing.expectError(error.InvalidFlagValue, parseNmArgs(&.{ "-n=abc", "bin" }));
    try testing.expectError(error.UnexpectedExtraArg, parseNmArgs(&.{ "bin1", "bin2" }));
    try testing.expect((try parseNmArgs(&.{"--help"})).help);
    try testing.expect((try parseNmArgs(&.{ "-S", "-size", "-filter=foo", "-top=3", "bin" })).show_size);

    // objdump CLI error and flag paths
    try testing.expectError(error.MissingBinaryPath, parseObjdumpArgs(&.{}));
    try testing.expectError(error.UnknownFlag, parseObjdumpArgs(&.{ "-bogus", "bin" }));
    try testing.expectError(error.InvalidFlagValue, parseObjdumpArgs(&.{ "-max-insns=nope", "bin" }));
    try testing.expect((try parseObjdumpArgs(&.{"-help"})).help);

    // objdump -section=.text.unlikely + -max-insns truncation + -no-bytes
    {
        const elf = try buildSyntheticElf64(testing.allocator, false);
        defer testing.allocator.free(elf);
        var img = try BinaryImage.parse(testing.allocator, elf);
        defer img.deinit();

        var aw: Io.Writer.Allocating = .init(testing.allocator);
        defer aw.deinit();
        try renderObjdump(testing.allocator, &img, .{
            .section_filter = ".text.unlikely",
            .show_bytes = false,
            .max_insns = 1,
        }, &aw.writer);
        const out = aw.written();
        try testing.expect(mem.indexOf(u8, out, "TEXT cold_panic (.text.unlikely)") != null);
        try testing.expect(mem.indexOf(u8, out, "0x401800: ud2") != null);
        try testing.expect(mem.indexOf(u8, out, "truncated at 1 instructions") != null);
        try testing.expect(mem.indexOf(u8, out, "hot_add") == null);
    }

    // Additional x86_64 instruction coverage (endbr64, bit-ops, SSE2, AVX2, fs:, truncated prefixes)
    try testing.expectEqualStrings("endbr64", decodeX86_64(&.{ 0xf3, 0x0f, 0x1e, 0xfa }, 0x1000).text());
    try testing.expectEqualStrings("popcnt rax, rdi", decodeX86_64(&.{ 0xf3, 0x48, 0x0f, 0xb8, 0xc7 }, 0x1000).text());
    try testing.expectEqualStrings("tzcnt rax, rdi", decodeX86_64(&.{ 0xf3, 0x48, 0x0f, 0xbc, 0xc7 }, 0x1000).text());
    try testing.expectEqualStrings("lzcnt rax, rdi", decodeX86_64(&.{ 0xf3, 0x48, 0x0f, 0xbd, 0xc7 }, 0x1000).text());
    try testing.expectEqualStrings("cmovg rax, rdx", decodeX86_64(&.{ 0x48, 0x0f, 0x4f, 0xc2 }, 0x1000).text());
    try testing.expectEqualStrings("sete al", decodeX86_64(&.{ 0x0f, 0x94, 0xc0 }, 0x1000).text());
    try testing.expectEqualStrings("movzx eax, byte ptr [rdi]", decodeX86_64(&.{ 0x0f, 0xb6, 0x07 }, 0x1000).text());
    try testing.expectEqualStrings("movsxd rax, ecx", decodeX86_64(&.{ 0x48, 0x63, 0xc1 }, 0x1000).text());
    try testing.expectEqualStrings("vpxor xmm0, xmm0, xmm0", decodeX86_64(&.{ 0xc5, 0xf9, 0xef, 0xc0 }, 0x1000).text());
    try testing.expectEqualStrings("vpaddd ymm0, ymm1, ymm2", decodeX86_64(&.{ 0xc5, 0xf5, 0xfe, 0xc2 }, 0x1000).text());
    try testing.expectEqualStrings("vfmadd231ps ymm0, ymm1, ymm2", decodeX86_64(&.{ 0xc4, 0xe2, 0x75, 0xb8, 0xc2 }, 0x1000).text());
    try testing.expectEqualStrings("mov rax, qword ptr fs:[0x28]", decodeX86_64(&.{ 0x64, 0x48, 0x8b, 0x04, 0x25, 0x28, 0x00, 0x00, 0x00 }, 0x1000).text());
    // Truncated prefixes always advance >= 1 byte
    try testing.expectEqual(@as(u8, 1), decodeX86_64(&.{0x48}, 0x1000).len);
    try testing.expectEqual(@as(u8, 1), decodeX86_64(&.{0x0f}, 0x1000).len);
    try testing.expectEqual(@as(u8, 1), decodeX86_64(&.{ 0xc4, 0xe2 }, 0x1000).len);

    // Additional AArch64 instruction coverage
    const putWord = struct {
        fn w(v: u32) [4]u8 {
            var b: [4]u8 = undefined;
            mem.writeInt(u32, &b, v, .little);
            return b;
        }
    }.w;
    try testing.expectEqualStrings("b.eq 0x1008", decodeAArch64(&putWord(0x54000040), 0x1000).text());
    try testing.expectEqualStrings("cbz x0, 0x1010", decodeAArch64(&putWord(0xb4000080), 0x1000).text());
    try testing.expectEqualStrings("cbnz w1, 0x1010", decodeAArch64(&putWord(0x35000081), 0x1000).text());
    try testing.expectEqualStrings("ret", decodeAArch64(&putWord(0xd65f03c0), 0x1000).text());
    try testing.expectEqualStrings("movz x0, #0x2a", decodeAArch64(&putWord(0xd2800540), 0x1000).text());
    try testing.expectEqualStrings("mul x0, x1, x2", decodeAArch64(&putWord(0x9b027c20), 0x1000).text());
    try testing.expectEqualStrings("cmp x0, x1", decodeAArch64(&putWord(0xeb01001f), 0x1000).text());
    try testing.expectEqualStrings("csel x0, x1, x2, eq", decodeAArch64(&putWord(0x9a820020), 0x1000).text());
    try testing.expectEqualStrings("fmul d0, d1, d2", decodeAArch64(&putWord(0x1e620820), 0x1000).text());
    try testing.expectEqualStrings("fmadd d0, d1, d2, d3", decodeAArch64(&putWord(0x1f420c20), 0x1000).text());
    try testing.expectEqualStrings("ldp x29, x30, [sp], #16", decodeAArch64(&putWord(0xa8c17bfd), 0x1000).text());
    try testing.expectEqualStrings("ldr x0, [x1, #0x10]", decodeAArch64(&putWord(0xf9400820), 0x1000).text());
    try testing.expectEqualStrings("str x0, [sp, #0x8]", decodeAArch64(&putWord(0xf90007e0), 0x1000).text());
    try testing.expectEqualStrings(".byte 0xab", decodeAArch64(&.{ 0xab, 0xcd }, 0x1000).text());

    // Additional malformed binary edge cases
    // Unsupported Mach-O fat / 32-bit magic
    {
        var fat: [8]u8 = @splat(0);
        mem.writeInt(u32, fat[0..4], 0xbebafeca, .little);
        try testing.expectError(error.UnsupportedFormat, BinaryImage.parse(testing.allocator, &fat));
    }
    // ELF64 with invalid e_shentsize < 64
    {
        var bad: [64]u8 = @splat(0);
        @memcpy(bad[0..4], "\x7fELF");
        bad[4] = 2;
        bad[5] = 1;
        mem.writeInt(u64, bad[40..48], 64, .little);
        mem.writeInt(u16, bad[58..60], 16, .little); // < 64
        mem.writeInt(u16, bad[60..62], 1, .little);
        try testing.expectError(error.InvalidBinary, BinaryImage.parse(testing.allocator, &bad));
    }
}

test "OOM leak safety via checkAllAllocationFailures on ELF64, Mach-O 64, PE/COFF, nm, and objdump" {
    const elf = try buildSyntheticElf64(testing.allocator, false);
    defer testing.allocator.free(elf);
    const macho = try buildSyntheticMachO64Arm64(testing.allocator);
    defer testing.allocator.free(macho);
    const pe = try buildSyntheticPeCoff(testing.allocator);
    defer testing.allocator.free(pe);

    const payloads = [_][]const u8{ elf, macho, pe };
    for (payloads) |payload| {
        try testing.checkAllAllocationFailures(testing.allocator, struct {
            fn run(alloc: Allocator, data: []const u8) !void {
                var img = try BinaryImage.parse(alloc, data);
                defer img.deinit();

                var nm_text: Io.Writer.Allocating = .init(alloc);
                defer nm_text.deinit();
                renderNm(alloc, &img, .{ .sort = .size, .show_section = true }, &nm_text.writer) catch |err| switch (err) {
                    error.WriteFailed => return error.OutOfMemory,
                    else => |e| return e,
                };

                var nm_json: Io.Writer.Allocating = .init(alloc);
                defer nm_json.deinit();
                renderNm(alloc, &img, .{ .sort = .name, .json = true }, &nm_json.writer) catch |err| switch (err) {
                    error.WriteFailed => return error.OutOfMemory,
                    else => |e| return e,
                };

                var od: Io.Writer.Allocating = .init(alloc);
                defer od.deinit();
                renderObjdump(alloc, &img, .{ .show_bytes = true, .max_insns = 32 }, &od.writer) catch |err| switch (err) {
                    error.WriteFailed => return error.OutOfMemory,
                    else => |e| return e,
                };
            }
        }.run, .{payload});
    }
}

test "regression 1: ELF64 SHN_LORESERVE guard, SHT_SYMTAB_SHNDX resolution, and SHT_NULL sh_link rejection" {
    const writeSym = struct {
        fn put(
            l: *std.ArrayList(u8),
            a: Allocator,
            name_off: u32,
            bind: u8,
            typ: u8,
            shndx: u16,
            val: u64,
            size: u64,
        ) !void {
            try appendInt(u32, l, a, name_off);
            try l.append(a, (bind << 4) | (typ & 0x0f));
            try l.append(a, 0);
            try appendInt(u16, l, a, shndx);
            try appendInt(u64, l, a, val);
            try appendInt(u64, l, a, size);
        }
    }.put;

    const writeShdr = struct {
        fn put(
            l: *std.ArrayList(u8),
            a: Allocator,
            name_off: u32,
            sh_type: u32,
            flags: u64,
            addr: u64,
            off: u64,
            size: u64,
            link: u32,
            entsize: u64,
        ) !void {
            try appendInt(u32, l, a, name_off);
            try appendInt(u32, l, a, sh_type);
            try appendInt(u64, l, a, flags);
            try appendInt(u64, l, a, addr);
            try appendInt(u64, l, a, off);
            try appendInt(u64, l, a, size);
            try appendInt(u32, l, a, link);
            try appendInt(u32, l, a, 0);
            try appendInt(u64, l, a, 8);
            try appendInt(u64, l, a, entsize);
        }
    }.put;

    // 1a: ELF64 with > 0xff00 sections: st_shndx == 0xff00 (SHN_LORESERVE) must NOT
    // directly index section 0xff00, while st_shndx == 0xffff (SHN_XINDEX) resolves
    // via SHT_SYMTAB_SHNDX to section 0xff01.
    {
        const shnum: u32 = 0xff06;
        const sec_res_idx: u32 = 0xff00;
        const sec_hi_idx: u32 = 0xff01;
        const sec_symtab_idx: u32 = 0xff02;
        const sec_strtab_idx: u32 = 0xff03;
        const sec_shstrtab_idx: u32 = 0xff04;

        var buf: std.ArrayList(u8) = .empty;
        defer buf.deinit(testing.allocator);
        try appendZeros(&buf, testing.allocator, 64);

        const code_off = buf.items.len;
        try buf.appendSlice(testing.allocator, &.{ 0xc3, 0x90, 0x90, 0x90 });

        var shstr: std.ArrayList(u8) = .empty;
        defer shstr.deinit(testing.allocator);
        try shstr.append(testing.allocator, 0);
        const sh_res_name: u32 = @intCast(shstr.items.len);
        try shstr.appendSlice(testing.allocator, ".text_res\x00");
        const sh_hi_name: u32 = @intCast(shstr.items.len);
        try shstr.appendSlice(testing.allocator, ".text_hi\x00");
        const shstr_off = buf.items.len;
        try buf.appendSlice(testing.allocator, shstr.items);

        var strtab: std.ArrayList(u8) = .empty;
        defer strtab.deinit(testing.allocator);
        try strtab.append(testing.allocator, 0);
        const s_reserved: u32 = @intCast(strtab.items.len);
        try strtab.appendSlice(testing.allocator, "reserved_sym\x00");
        const s_xindex: u32 = @intCast(strtab.items.len);
        try strtab.appendSlice(testing.allocator, "xindex_sym\x00");
        const strtab_off = buf.items.len;
        try buf.appendSlice(testing.allocator, strtab.items);

        while (buf.items.len % 8 != 0) try buf.append(testing.allocator, 0);
        const symtab_off = buf.items.len;
        try writeSym(&buf, testing.allocator, 0, 0, 0, 0, 0, 0);
        try writeSym(&buf, testing.allocator, s_reserved, 1, 2, 0xff00, 0x401000, 4);
        try writeSym(&buf, testing.allocator, s_xindex, 1, 2, 0xffff, 0x402000, 4);
        const symtab_size = buf.items.len - symtab_off;

        const shndx_off = buf.items.len;
        try appendInt(u32, &buf, testing.allocator, 0);
        try appendInt(u32, &buf, testing.allocator, 0);
        try appendInt(u32, &buf, testing.allocator, sec_hi_idx);
        const shndx_size = buf.items.len - shndx_off;

        while (buf.items.len % 8 != 0) try buf.append(testing.allocator, 0);
        const shoff = buf.items.len;
        // Section 0 (SHT_NULL): sh_size = shnum, sh_link = sec_shstrtab_idx
        try writeShdr(&buf, testing.allocator, 0, 0, 0, 0, 0, shnum, sec_shstrtab_idx, 0);
        // Sections 1 .. 0xfeff: empty SHT_NULL placeholders
        try appendZeros(&buf, testing.allocator, (@as(usize, sec_res_idx) - 1) * 64);
        // 0xff00: .text_res
        try writeShdr(&buf, testing.allocator, sh_res_name, 1, 0x6, 0x401000, code_off, 4, 0, 0);
        // 0xff01: .text_hi
        try writeShdr(&buf, testing.allocator, sh_hi_name, 1, 0x6, 0x402000, code_off, 4, 0, 0);
        // 0xff02: .symtab
        try writeShdr(&buf, testing.allocator, 0, 2, 0, 0, symtab_off, symtab_size, sec_strtab_idx, 24);
        // 0xff03: .strtab
        try writeShdr(&buf, testing.allocator, 0, 3, 0, 0, strtab_off, strtab.items.len, 0, 0);
        // 0xff04: .shstrtab
        try writeShdr(&buf, testing.allocator, 0, 3, 0, 0, shstr_off, shstr.items.len, 0, 0);
        // 0xff05: SHT_SYMTAB_SHNDX (sh_type == 18) linked to .symtab
        try writeShdr(&buf, testing.allocator, 0, 18, 0, 0, shndx_off, shndx_size, sec_symtab_idx, 4);

        @memcpy(buf.items[0..4], "\x7fELF");
        buf.items[4] = 2;
        buf.items[5] = 1;
        buf.items[6] = 1;
        mem.writeInt(u16, buf.items[16..18], 2, .little);
        mem.writeInt(u16, buf.items[18..20], 62, .little);
        mem.writeInt(u32, buf.items[20..24], 1, .little);
        mem.writeInt(u64, buf.items[40..48], shoff, .little);
        mem.writeInt(u16, buf.items[52..54], 64, .little);
        mem.writeInt(u16, buf.items[58..60], 64, .little);
        mem.writeInt(u16, buf.items[60..62], 0, .little); // extended shnum in shdr[0].sh_size
        mem.writeInt(u16, buf.items[62..64], 0xffff, .little); // extended shstrndx in shdr[0].sh_link

        var img = try BinaryImage.parse(testing.allocator, buf.items);
        defer img.deinit();

        try testing.expectEqual(@as(u64, 0), img.sections[0].file_size);
        try testing.expectEqual(@as(usize, 1), img.symbols.len);
        try testing.expectEqualStrings("xindex_sym", img.symbolName(img.symbols[0]));
        try testing.expectEqual(@as(?u32, sec_hi_idx), img.symbols[0].section_index);
        try testing.expectEqualStrings(".text_hi", img.sectionName(img.symbols[0].section_index));
        try testing.expectEqual(@as(u8, 'T'), img.symbols[0].kind);
    }

    // 1b: ELF64 with symtab sh_link == 0 (pointing to SHT_NULL) must return error.InvalidBinary.
    {
        var buf: std.ArrayList(u8) = .empty;
        defer buf.deinit(testing.allocator);
        try appendZeros(&buf, testing.allocator, 64);

        const symtab_off = buf.items.len;
        try writeSym(&buf, testing.allocator, 0, 0, 0, 0, 0, 0);
        try writeSym(&buf, testing.allocator, 1, 1, 2, 0, 0, 0);
        const symtab_size = buf.items.len - symtab_off;

        const shoff = buf.items.len;
        try writeShdr(&buf, testing.allocator, 0, 0, 0, 0, 0, 64, 0, 0); // SHT_NULL with non-zero sh_size
        try writeShdr(&buf, testing.allocator, 0, 2, 0, 0, symtab_off, symtab_size, 0, 24); // sh_link == 0

        @memcpy(buf.items[0..4], "\x7fELF");
        buf.items[4] = 2;
        buf.items[5] = 1;
        buf.items[6] = 1;
        mem.writeInt(u16, buf.items[16..18], 2, .little);
        mem.writeInt(u16, buf.items[18..20], 62, .little);
        mem.writeInt(u64, buf.items[40..48], shoff, .little);
        mem.writeInt(u16, buf.items[58..60], 64, .little);
        mem.writeInt(u16, buf.items[60..62], 2, .little);
        mem.writeInt(u16, buf.items[62..64], 0, .little);

        try testing.expectError(error.InvalidBinary, BinaryImage.parse(testing.allocator, buf.items));
    }

    // 1c: ELF64 with SHN_XINDEX but no SHT_SYMTAB_SHNDX must return error.InvalidBinary.
    {
        var buf: std.ArrayList(u8) = .empty;
        defer buf.deinit(testing.allocator);
        try appendZeros(&buf, testing.allocator, 64);

        const strtab_off = buf.items.len;
        try buf.appendSlice(testing.allocator, "\x00orphan_xindex\x00");

        while (buf.items.len % 8 != 0) try buf.append(testing.allocator, 0);
        const symtab_off = buf.items.len;
        try writeSym(&buf, testing.allocator, 0, 0, 0, 0, 0, 0);
        try writeSym(&buf, testing.allocator, 1, 1, 2, 0xffff, 0x401000, 4);
        const symtab_size = buf.items.len - symtab_off;

        while (buf.items.len % 8 != 0) try buf.append(testing.allocator, 0);
        const shoff = buf.items.len;
        try writeShdr(&buf, testing.allocator, 0, 0, 0, 0, 0, 0, 0, 0);
        try writeShdr(&buf, testing.allocator, 0, 2, 0, 0, symtab_off, symtab_size, 2, 24);
        try writeShdr(&buf, testing.allocator, 0, 3, 0, 0, strtab_off, 15, 0, 0);

        @memcpy(buf.items[0..4], "\x7fELF");
        buf.items[4] = 2;
        buf.items[5] = 1;
        buf.items[6] = 1;
        mem.writeInt(u16, buf.items[16..18], 2, .little);
        mem.writeInt(u16, buf.items[18..20], 62, .little);
        mem.writeInt(u64, buf.items[40..48], shoff, .little);
        mem.writeInt(u16, buf.items[58..60], 64, .little);
        mem.writeInt(u16, buf.items[60..62], 3, .little);
        mem.writeInt(u16, buf.items[62..64], 0, .little);

        try testing.expectError(error.InvalidBinary, BinaryImage.parse(testing.allocator, buf.items));
    }
}

test "regression 2: computeNeighborSymbolSizes clamps out-of-section symbols" {
    const secs = [_]Section{.{
        .name_start = 0,
        .name_len = 0,
        .vaddr = 0x1000,
        .size = 0x20,
        .file_offset = 0,
        .file_size = 0x20,
        .is_exec = true,
        .is_writable = false,
        .is_alloc = true,
        .is_nobits = false,
    }};
    var syms = [_]Symbol{
        .{ .addr = 0x1000, .size = 0, .name_start = 0, .name_len = 0, .section_index = 0, .kind = 'T', .is_func = true, .is_defined = true },
        .{ .addr = 0x5000, .size = 0, .name_start = 0, .name_len = 0, .section_index = 0, .kind = 'T', .is_func = true, .is_defined = true },
        .{ .addr = 0x1000, .size = 0, .name_start = 0, .name_len = 0, .section_index = 0, .kind = 't', .is_func = true, .is_defined = true },
        .{ .addr = 0x0800, .size = 0, .name_start = 0, .name_len = 0, .section_index = 0, .kind = 't', .is_func = true, .is_defined = true },
    };

    try computeNeighborSymbolSizes(testing.allocator, &secs, &syms);

    try testing.expectEqual(@as(u64, 0x20), syms[0].size);
    try testing.expectEqual(@as(u64, 0), syms[1].size);
    try testing.expectEqual(@as(u64, 0x20), syms[2].size);
    try testing.expectEqual(@as(u64, 0), syms[3].size);
}

test "regression 3: ELF64 ET_REL relocatable object isolates per-section symbol resolution in nm and objdump" {
    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(testing.allocator);
    try appendZeros(&buf, testing.allocator, 64);

    // .text.foo (vaddr=0, size=16): 0x0: jmp 0x8; 0x2..0x7: nop; 0x8: ret; 0x9..0xf: nop
    const foo_bytes = [_]u8{
        0xeb, 0x06, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90,
        0xc3, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90,
    };
    const foo_off = buf.items.len;
    try buf.appendSlice(testing.allocator, &foo_bytes);

    // .text.bar (vaddr=0, size=32):
    //   bar (0x0, size 8): call 0x8; nop x3
    //   bar_inner (0x8, size 24): jmp 0x0; ret; nop x21
    var bar_bytes: [32]u8 = @splat(0x90);
    bar_bytes[0] = 0xe8; // call rel32 -> 0x0 + 5 + 3 = 0x8
    bar_bytes[1] = 0x03;
    bar_bytes[2] = 0x00;
    bar_bytes[3] = 0x00;
    bar_bytes[4] = 0x00;
    bar_bytes[8] = 0xeb; // jmp rel8 -> 0x8 + 2 - 10 = 0x0
    bar_bytes[9] = 0xf6;
    bar_bytes[10] = 0xc3;
    const bar_off = buf.items.len;
    try buf.appendSlice(testing.allocator, &bar_bytes);

    var shstr: std.ArrayList(u8) = .empty;
    defer shstr.deinit(testing.allocator);
    try shstr.append(testing.allocator, 0);
    const sh_foo_name: u32 = @intCast(shstr.items.len);
    try shstr.appendSlice(testing.allocator, ".text.foo\x00");
    const sh_bar_name: u32 = @intCast(shstr.items.len);
    try shstr.appendSlice(testing.allocator, ".text.bar\x00");
    const sh_symtab_name: u32 = @intCast(shstr.items.len);
    try shstr.appendSlice(testing.allocator, ".symtab\x00");
    const sh_strtab_name: u32 = @intCast(shstr.items.len);
    try shstr.appendSlice(testing.allocator, ".strtab\x00");
    const sh_shstr_name: u32 = @intCast(shstr.items.len);
    try shstr.appendSlice(testing.allocator, ".shstrtab\x00");
    const shstr_off = buf.items.len;
    try buf.appendSlice(testing.allocator, shstr.items);

    var strtab: std.ArrayList(u8) = .empty;
    defer strtab.deinit(testing.allocator);
    try strtab.append(testing.allocator, 0);
    const s_foo: u32 = @intCast(strtab.items.len);
    try strtab.appendSlice(testing.allocator, "foo\x00");
    const s_bar: u32 = @intCast(strtab.items.len);
    try strtab.appendSlice(testing.allocator, "bar\x00");
    const s_bar_inner: u32 = @intCast(strtab.items.len);
    try strtab.appendSlice(testing.allocator, "bar_inner\x00");
    const strtab_off = buf.items.len;
    try buf.appendSlice(testing.allocator, strtab.items);

    while (buf.items.len % 8 != 0) try buf.append(testing.allocator, 0);
    const symtab_off = buf.items.len;
    const writeSym = struct {
        fn put(l: *std.ArrayList(u8), a: Allocator, n: u32, bind: u8, typ: u8, shndx: u16, val: u64, sz: u64) !void {
            try appendInt(u32, l, a, n);
            try l.append(a, (bind << 4) | (typ & 0x0f));
            try l.append(a, 0);
            try appendInt(u16, l, a, shndx);
            try appendInt(u64, l, a, val);
            try appendInt(u64, l, a, sz);
        }
    }.put;
    try writeSym(&buf, testing.allocator, 0, 0, 0, 0, 0, 0);
    try writeSym(&buf, testing.allocator, s_foo, 1, 2, 1, 0, 16);
    try writeSym(&buf, testing.allocator, s_bar, 1, 2, 2, 0, 8);
    try writeSym(&buf, testing.allocator, s_bar_inner, 0, 2, 2, 8, 24);
    const symtab_size = buf.items.len - symtab_off;

    while (buf.items.len % 8 != 0) try buf.append(testing.allocator, 0);
    const shoff = buf.items.len;
    const writeShdr = struct {
        fn put(l: *std.ArrayList(u8), a: Allocator, n: u32, t: u32, f: u64, addr: u64, off: u64, sz: u64, link: u32, es: u64) !void {
            try appendInt(u32, l, a, n);
            try appendInt(u32, l, a, t);
            try appendInt(u64, l, a, f);
            try appendInt(u64, l, a, addr);
            try appendInt(u64, l, a, off);
            try appendInt(u64, l, a, sz);
            try appendInt(u32, l, a, link);
            try appendInt(u32, l, a, 0);
            try appendInt(u64, l, a, 8);
            try appendInt(u64, l, a, es);
        }
    }.put;
    try writeShdr(&buf, testing.allocator, 0, 0, 0, 0, 0, 0, 0, 0);
    try writeShdr(&buf, testing.allocator, sh_foo_name, 1, 0x6, 0, foo_off, foo_bytes.len, 0, 0);
    try writeShdr(&buf, testing.allocator, sh_bar_name, 1, 0x6, 0, bar_off, bar_bytes.len, 0, 0);
    try writeShdr(&buf, testing.allocator, sh_symtab_name, 2, 0, 0, symtab_off, symtab_size, 4, 24);
    try writeShdr(&buf, testing.allocator, sh_strtab_name, 3, 0, 0, strtab_off, strtab.items.len, 0, 0);
    try writeShdr(&buf, testing.allocator, sh_shstr_name, 3, 0, 0, shstr_off, shstr.items.len, 0, 0);

    @memcpy(buf.items[0..4], "\x7fELF");
    buf.items[4] = 2;
    buf.items[5] = 1;
    buf.items[6] = 1;
    mem.writeInt(u16, buf.items[16..18], 1, .little); // ET_REL
    mem.writeInt(u16, buf.items[18..20], 62, .little);
    mem.writeInt(u32, buf.items[20..24], 1, .little);
    mem.writeInt(u64, buf.items[40..48], shoff, .little);
    mem.writeInt(u16, buf.items[52..54], 64, .little);
    mem.writeInt(u16, buf.items[58..60], 64, .little);
    mem.writeInt(u16, buf.items[60..62], 6, .little);
    mem.writeInt(u16, buf.items[62..64], 5, .little);

    var img = try BinaryImage.parse(testing.allocator, buf.items);
    defer img.deinit();

    try testing.expect(img.is_relocatable);
    const res_foo = img.resolveSymbolInSection(0x8, 1) orelse return error.TestUnexpectedResult;
    try testing.expectEqualStrings("foo", img.symbolName(img.symbols[res_foo.symbol_index]));
    try testing.expectEqual(@as(u64, 0x8), res_foo.offset);
    const res_bar = img.resolveSymbolInSection(0x8, 2) orelse return error.TestUnexpectedResult;
    try testing.expectEqualStrings("bar_inner", img.symbolName(img.symbols[res_bar.symbol_index]));
    try testing.expectEqual(@as(u64, 0), res_bar.offset);

    // nm output keeps sections distinct
    {
        var aw: Io.Writer.Allocating = .init(testing.allocator);
        defer aw.deinit();
        try renderNm(testing.allocator, &img, .{ .sort = .name, .show_section = true }, &aw.writer);
        const out = aw.written();
        try testing.expect(mem.indexOf(u8, out, ".text.foo") != null);
        try testing.expect(mem.indexOf(u8, out, ".text.bar") != null);
    }

    // objdump of foo must resolve 0x8 within .text.foo (<foo+0x8>), NOT <bar_inner>
    {
        var aw: Io.Writer.Allocating = .init(testing.allocator);
        defer aw.deinit();
        try renderObjdump(testing.allocator, &img, .{ .filter = "foo" }, &aw.writer);
        const out = aw.written();
        try testing.expect(mem.indexOf(u8, out, "jmp 0x8 <foo+0x8>") != null);
        try testing.expect(mem.indexOf(u8, out, "<bar") == null);
    }

    // objdump of bar/bar_inner must resolve targets within .text.bar, NOT <foo>
    {
        var aw: Io.Writer.Allocating = .init(testing.allocator);
        defer aw.deinit();
        try renderObjdump(testing.allocator, &img, .{ .filter = "bar" }, &aw.writer);
        const out = aw.written();
        try testing.expect(mem.indexOf(u8, out, "call 0x8 <bar_inner>") != null);
        try testing.expect(mem.indexOf(u8, out, "jmp 0x0 <bar>") != null);
        try testing.expect(mem.indexOf(u8, out, "<foo") == null);
    }
}

test "regression 4: AArch64 shifted-register ADD/SUB/CMP, Logical, mov alias guard, and reserved encodings" {
    const putWord = struct {
        fn w(v: u32) [4]u8 {
            var b: [4]u8 = undefined;
            mem.writeInt(u32, &b, v, .little);
            return b;
        }
    }.w;

    try testing.expectEqualStrings("add x0, x1, x2, lsl #3", decodeAArch64(&putWord(0x8b020c20), 0x1000).text());
    try testing.expectEqualStrings("cmp x1, x2, asr #4", decodeAArch64(&putWord(0xeb82103f), 0x1000).text());
    try testing.expectEqualStrings("orr x0, x1, x2, lsr #5", decodeAArch64(&putWord(0xaa421420), 0x1000).text());
    try testing.expectEqualStrings("eor x0, x1, x2, ror #7", decodeAArch64(&putWord(0xcac21c20), 0x1000).text());
    // ORR with rn=xzr, imm6=0, shift!=0 must NOT emit mov alias
    try testing.expectEqualStrings("orr x0, xzr, x2", decodeAArch64(&putWord(0xaa4203e0), 0x1000).text());
    // Reserved encodings must fall back to .word
    try testing.expectEqualStrings(".word 0x8bc20020", decodeAArch64(&putWord(0x8bc20020), 0x1000).text());
    try testing.expectEqualStrings(".word 0x0b028020", decodeAArch64(&putWord(0x0b028020), 0x1000).text());
    try testing.expectEqualStrings(".word 0x0a028020", decodeAArch64(&putWord(0x0a028020), 0x1000).text());
}

test "regression 5: x86_64 0xFF /0 inc, /1 dec, /6 push, and /2 call operand widths" {
    try testing.expectEqualStrings("inc eax", decodeX86_64(&.{ 0xff, 0xc0 }, 0x1000).text());
    try testing.expectEqualStrings("inc rax", decodeX86_64(&.{ 0x48, 0xff, 0xc0 }, 0x1000).text());
    try testing.expectEqualStrings("inc ax", decodeX86_64(&.{ 0x66, 0xff, 0xc0 }, 0x1000).text());
    try testing.expectEqualStrings("inc dword ptr [rdi]", decodeX86_64(&.{ 0xff, 0x07 }, 0x1000).text());
    try testing.expectEqualStrings("dec dword ptr [rdi]", decodeX86_64(&.{ 0xff, 0x0f }, 0x1000).text());
    try testing.expectEqualStrings("call rax", decodeX86_64(&.{ 0xff, 0xd0 }, 0x1000).text());
    try testing.expectEqualStrings("push ax", decodeX86_64(&.{ 0x66, 0xff, 0xf0 }, 0x1000).text());
}

test "regression 6: AArch64 ADD/SUB imm and CSEL tightened bitmasks reject MTE and S==1" {
    const putWord = struct {
        fn w(v: u32) [4]u8 {
            var b: [4]u8 = undefined;
            mem.writeInt(u32, &b, v, .little);
            return b;
        }
    }.w;

    try testing.expectEqualStrings(".word 0x91800000", decodeAArch64(&putWord(0x91800000), 0x1000).text());
    try testing.expectEqualStrings(".word 0xba820020", decodeAArch64(&putWord(0xba820020), 0x1000).text());
}

test "regression 7: x86_64 VEX 128-bit lane insert/extract and scalar vmovsd 0x11 3-operand form" {
    try testing.expectEqualStrings("vextractf128 xmm0, ymm1, 0x1", decodeX86_64(&.{ 0xc4, 0xe3, 0x7d, 0x19, 0xc8, 0x01 }, 0x1000).text());
    try testing.expectEqualStrings("vinserti128 ymm0, ymm1, xmm2, 0x1", decodeX86_64(&.{ 0xc4, 0xe3, 0x75, 0x38, 0xc2, 0x01 }, 0x1000).text());
    try testing.expectEqualStrings("vmovsd xmm0, xmm1, xmm2", decodeX86_64(&.{ 0xc5, 0xf3, 0x11, 0xd0 }, 0x1000).text());
    try testing.expectEqualStrings("vmovsd xmm0, xmm1, xmm2", decodeX86_64(&.{ 0xc5, 0xf7, 0x11, 0xd0 }, 0x1000).text());
}

test "regression 8: x86_64 64-bit 0xC7 and 0x81 sign-extend imm32 to 64 bits" {
    try testing.expectEqualStrings("mov rax, 0xffffffffffffffff", decodeX86_64(&.{ 0x48, 0xc7, 0xc0, 0xff, 0xff, 0xff, 0xff }, 0x1000).text());
    try testing.expectEqualStrings("mov eax, 0xffffffff", decodeX86_64(&.{ 0xc7, 0xc0, 0xff, 0xff, 0xff, 0xff }, 0x1000).text());
    try testing.expectEqualStrings("add rax, 0xffffffffffffffff", decodeX86_64(&.{ 0x48, 0x81, 0xc0, 0xff, 0xff, 0xff, 0xff }, 0x1000).text());
    try testing.expectEqualStrings("add eax, 0xffffffff", decodeX86_64(&.{ 0x81, 0xc0, 0xff, 0xff, 0xff, 0xff }, 0x1000).text());
}

test "regression 9: Mach-O S_THREAD_LOCAL_ZEROFILL is_nobits and renderObjdump blank-line guard" {
    // 9a: Mach-O 64 with S_THREAD_LOCAL_ZEROFILL (sec_type == 0x12, fileoff=0, size=64)
    {
        var buf: std.ArrayList(u8) = .empty;
        defer buf.deinit(testing.allocator);

        const seg_cmd_size: u32 = 72 + 80;
        const sym_cmd_size: u32 = 24;
        const sizeofcmds: u32 = seg_cmd_size + sym_cmd_size;
        const sym_off: u32 = 32 + sizeofcmds;
        const str_off: u32 = sym_off + 16;

        var strtab: std.ArrayList(u8) = .empty;
        defer strtab.deinit(testing.allocator);
        try strtab.append(testing.allocator, 0);
        const s_tls: u32 = @intCast(strtab.items.len);
        try strtab.appendSlice(testing.allocator, "_tls_zero\x00");

        try appendInt(u32, &buf, testing.allocator, 0xfeedfacf);
        try appendInt(u32, &buf, testing.allocator, 0x01000007);
        try appendInt(u32, &buf, testing.allocator, 0);
        try appendInt(u32, &buf, testing.allocator, 2);
        try appendInt(u32, &buf, testing.allocator, 2);
        try appendInt(u32, &buf, testing.allocator, sizeofcmds);
        try appendInt(u32, &buf, testing.allocator, 0);
        try appendInt(u32, &buf, testing.allocator, 0);

        // LC_SEGMENT_64
        try appendInt(u32, &buf, testing.allocator, 0x19);
        try appendInt(u32, &buf, testing.allocator, seg_cmd_size);
        try appendFixedName(&buf, testing.allocator, "__DATA", 16);
        try appendInt(u64, &buf, testing.allocator, 0x100004000);
        try appendInt(u64, &buf, testing.allocator, 0x1000);
        try appendInt(u64, &buf, testing.allocator, 0);
        try appendInt(u64, &buf, testing.allocator, 0);
        try appendInt(u32, &buf, testing.allocator, 3);
        try appendInt(u32, &buf, testing.allocator, 3);
        try appendInt(u32, &buf, testing.allocator, 1);
        try appendInt(u32, &buf, testing.allocator, 0);

        // Section 1: __thread_bss with S_THREAD_LOCAL_ZEROFILL (0x12) and huge size > file len
        try appendFixedName(&buf, testing.allocator, "__thread_bss", 16);
        try appendFixedName(&buf, testing.allocator, "__DATA", 16);
        try appendInt(u64, &buf, testing.allocator, 0x100004000);
        try appendInt(u64, &buf, testing.allocator, 4096);
        try appendInt(u32, &buf, testing.allocator, 0);
        try appendInt(u32, &buf, testing.allocator, 3);
        try appendInt(u32, &buf, testing.allocator, 0);
        try appendInt(u32, &buf, testing.allocator, 0);
        try appendInt(u32, &buf, testing.allocator, 0x12); // S_THREAD_LOCAL_ZEROFILL
        try appendInt(u32, &buf, testing.allocator, 0);
        try appendInt(u32, &buf, testing.allocator, 0);
        try appendInt(u32, &buf, testing.allocator, 0);

        // LC_SYMTAB
        try appendInt(u32, &buf, testing.allocator, 0x2);
        try appendInt(u32, &buf, testing.allocator, sym_cmd_size);
        try appendInt(u32, &buf, testing.allocator, sym_off);
        try appendInt(u32, &buf, testing.allocator, 1);
        try appendInt(u32, &buf, testing.allocator, str_off);
        try appendInt(u32, &buf, testing.allocator, @intCast(strtab.items.len));

        // nlist_64
        try appendInt(u32, &buf, testing.allocator, s_tls);
        try buf.append(testing.allocator, 0x0f);
        try buf.append(testing.allocator, 1);
        try appendInt(u16, &buf, testing.allocator, 0);
        try appendInt(u64, &buf, testing.allocator, 0x100004000);
        try buf.appendSlice(testing.allocator, strtab.items);

        var img = try BinaryImage.parse(testing.allocator, buf.items);
        defer img.deinit();

        try testing.expectEqual(@as(usize, 1), img.sections.len);
        try testing.expect(img.sections[0].is_nobits);
        try testing.expectEqual(@as(u64, 0), img.sections[0].file_size);
        try testing.expectEqual(@as(usize, 1), img.symbols.len);
        try testing.expectEqual(@as(u8, 'B'), img.symbols[0].kind);
    }

    // 9b: renderObjdump skips unsliceable functions without emitting leading or duplicate blank lines.
    {
        const raw_code = [_]u8{ 0xc3, 0x90, 0xc3 };
        const pool = ".textfn_skip_firstfn_afn_skip_midfn_b";
        const sections = try testing.allocator.dupe(Section, &.{
            .{
                .name_start = 0,
                .name_len = 5,
                .vaddr = 0x1000,
                .size = 3,
                .file_offset = 0,
                .file_size = 3,
                .is_exec = true,
                .is_writable = false,
                .is_alloc = true,
                .is_nobits = false,
            },
            .{
                .name_start = 0,
                .name_len = 5,
                .vaddr = 0x1001,
                .size = 1,
                .file_offset = 0,
                .file_size = 0,
                .is_exec = true,
                .is_writable = false,
                .is_alloc = true,
                .is_nobits = true,
            },
        });
        const symbols = try testing.allocator.dupe(Symbol, &.{
            .{ .addr = 0x0f00, .size = 1, .name_start = 5, .name_len = 13, .section_index = 0, .kind = 'T', .is_func = true, .is_defined = true },
            .{ .addr = 0x1000, .size = 1, .name_start = 18, .name_len = 4, .section_index = 0, .kind = 'T', .is_func = true, .is_defined = true },
            .{ .addr = 0x1001, .size = 1, .name_start = 22, .name_len = 11, .section_index = 1, .kind = 'T', .is_func = true, .is_defined = true },
            .{ .addr = 0x1002, .size = 1, .name_start = 33, .name_len = 4, .section_index = 0, .kind = 'T', .is_func = true, .is_defined = true },
        });
        const addr_order = try testing.allocator.dupe(u32, &.{ 0, 1, 2, 3 });
        const owned_pool = try testing.allocator.dupe(u8, pool);
        var img: BinaryImage = .{
            .gpa = testing.allocator,
            .raw = &raw_code,
            .format = .elf64,
            .arch = .x86_64,
            .sections = sections,
            .symbols = symbols,
            .addr_order = addr_order,
            .string_pool = owned_pool,
        };
        defer img.deinit();

        var aw: Io.Writer.Allocating = .init(testing.allocator);
        defer aw.deinit();
        try renderObjdump(testing.allocator, &img, .{}, &aw.writer);
        const out = aw.written();
        try testing.expect(mem.startsWith(u8, out, "TEXT fn_a "));
        try testing.expect(mem.indexOf(u8, out, "\n\nTEXT fn_b ") != null);
        try testing.expect(mem.indexOf(u8, out, "\n\n\n") == null);
    }
}

test "regression 10: x86_64 imm32 sign-extension across ALU accumulator, TEST, PUSH, and IMUL" {
    // ALU accumulator (0x05/0x25/.../0x3D): sign-extend imm32 only when w == 64
    try testing.expectEqualStrings("and eax, 0xffff0000", decodeX86_64(&.{ 0x25, 0x00, 0x00, 0xff, 0xff }, 0x1000).text());
    try testing.expectEqualStrings("add eax, 0xffffffff", decodeX86_64(&.{ 0x05, 0xff, 0xff, 0xff, 0xff }, 0x1000).text());
    try testing.expectEqualStrings("add rax, 0xffffffffffffffff", decodeX86_64(&.{ 0x48, 0x05, 0xff, 0xff, 0xff, 0xff }, 0x1000).text());
    try testing.expectEqualStrings("add ax, 0xffff", decodeX86_64(&.{ 0x66, 0x05, 0xff, 0xff }, 0x1000).text());

    // TEST accumulator (0xA9): sign-extend imm32 when w == 64
    try testing.expectEqualStrings("test rax, 0xffffffffffffffff", decodeX86_64(&.{ 0x48, 0xa9, 0xff, 0xff, 0xff, 0xff }, 0x1000).text());
    try testing.expectEqualStrings("test eax, 0xffffffff", decodeX86_64(&.{ 0xa9, 0xff, 0xff, 0xff, 0xff }, 0x1000).text());
    try testing.expectEqualStrings("test ax, 0xffff", decodeX86_64(&.{ 0x66, 0xa9, 0xff, 0xff }, 0x1000).text());

    // TEST r/m (0xF7 /0 and /1): sign-extend imm32 when w == 64
    try testing.expectEqualStrings("test rax, 0xffffffffffffffff", decodeX86_64(&.{ 0x48, 0xf7, 0xc0, 0xff, 0xff, 0xff, 0xff }, 0x1000).text());
    try testing.expectEqualStrings("test rax, 0xffffffffffffffff", decodeX86_64(&.{ 0x48, 0xf7, 0xc8, 0xff, 0xff, 0xff, 0xff }, 0x1000).text());
    try testing.expectEqualStrings("test eax, 0xffffffff", decodeX86_64(&.{ 0xf7, 0xc0, 0xff, 0xff, 0xff, 0xff }, 0x1000).text());
    try testing.expectEqualStrings("test ax, 0xffff", decodeX86_64(&.{ 0x66, 0xf7, 0xc0, 0xff, 0xff }, 0x1000).text());

    // PUSH imm32/imm16 (0x68): defaults to 64-bit sign-extended in 64-bit mode, 16-bit with 0x66
    try testing.expectEqualStrings("push 0xffffffffffffffff", decodeX86_64(&.{ 0x68, 0xff, 0xff, 0xff, 0xff }, 0x1000).text());
    const push16 = decodeX86_64(&.{ 0x66, 0x68, 0xff, 0xff }, 0x1000);
    try testing.expectEqual(@as(u8, 4), push16.len);
    try testing.expectEqualStrings("push 0xffff", push16.text());

    // IMUL r, r/m, imm32 (0x69): signed decimal for both 32-bit and 64-bit
    try testing.expectEqualStrings("imul rax, rcx, -1", decodeX86_64(&.{ 0x48, 0x69, 0xc1, 0xff, 0xff, 0xff, 0xff }, 0x1000).text());
    try testing.expectEqualStrings("imul eax, ecx, -1", decodeX86_64(&.{ 0x69, 0xc1, 0xff, 0xff, 0xff, 0xff }, 0x1000).text());
}
