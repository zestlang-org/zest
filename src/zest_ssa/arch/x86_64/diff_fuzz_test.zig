//! Clean-room Live x86_64 Hardware Differential Fuzzer & SysV ABI Canary Suite.
//!
//! Why: Proves end-to-end semantic parity between the pure ZestSSA IR interpreter
//! (`eval.zig`) and live x86_64 machine code emitted through the full backend
//! (`isel` -> `splitCriticalEdges` -> `mach_licm` -> `regalloc` -> `emit_mir` ->
//! `Lower` -> native execution on real hardware) under BOTH baseline `-mcpu=x86_64`
//! (SSE2-only) and full Zen 3 ISA profiles (BMI1/BMI2/LZCNT/POPCNT/SSE4.2/AVX2/FMA/F16C).
//! Also proves SysV AMD64 callee-saved register (`rbx`, `rbp`, `r12`..`r15`) and `rsp`
//! preservation via a naked canary trampoline across spill-heavy, `rbp`-unlocked,
//! call-containing, and shrink-wrapped JIT functions.
//!
//! How: Uses a single reusable RWX `JitArena` slab per test to avoid per-function
//! `mmap`/`munmap` TLB shootdown overhead, running 150+ deterministically seeded
//! functions across thousands of adversarial corner-case inputs in < 1.5 seconds.

const std = @import("std");
const builtin = @import("builtin");
const testing = std.testing;
const Allocator = std.mem.Allocator;

const Mir = @import("../../../codegen/x86_64/Mir.zig");
const Lower = @import("../../../codegen/x86_64/Lower.zig");

const ir = @import("../../ir.zig");
const cfg_mod = @import("../../cfg.zig");
const verify_mod = @import("../../verify.zig");
const gvn = @import("../../gvn.zig");
const simplify_cfg = @import("../../simplify_cfg.zig");
const range = @import("../../range.zig");
const licm = @import("../../licm.zig");
const mach = @import("../../mach.zig");
const mach_licm = @import("../../mach_licm.zig");
const regalloc = @import("../../regalloc.zig");
const eval_mod = @import("../../eval.zig");
const isel = @import("isel.zig");
const emit_mir = @import("emit_mir.zig");

const Func = ir.Func;
const BlockId = ir.BlockId;
const InstId = ir.InstId;
const ScalarType = ir.ScalarType;
const ICmpCond = ir.ICmpCond;
const FCmpCond = ir.FCmpCond;
const MemFlags = ir.MemFlags;
const EvalResult = eval_mod.EvalResult;

const t64: ir.TargetConfig = .{ .ptr_bits = 64, .endian = .little };

/// Reusable RWX executable slab for fast multi-function JIT differential testing.
///
/// Why: Mapping one 512 KB slab once per test and bump-allocating 16-byte-aligned
/// functions avoids hundreds of `mmap`/`munmap` kernel TLB shootdowns so 200+ live
/// hardware JIT compilations complete in tens of milliseconds.
const JitArena = struct {
    mem: []align(std.heap.page_size_min) u8,
    cursor: usize = 0,

    fn init(size: usize) !JitArena {
        const alloc_len = std.mem.alignForward(usize, @max(size, std.heap.page_size_min), std.heap.page_size_min);
        const mem = try std.posix.mmap(
            null,
            alloc_len,
            .{ .READ = true, .WRITE = true, .EXEC = true },
            .{ .TYPE = .PRIVATE, .ANONYMOUS = true },
            -1,
            0,
        );
        return .{ .mem = mem, .cursor = 0 };
    }

    fn deinit(self: *JitArena) void {
        std.posix.munmap(self.mem);
    }

    fn reset(self: *JitArena) void {
        self.cursor = 0;
    }

    fn resetTo(self: *JitArena, saved_cursor: usize) void {
        std.debug.assert(saved_cursor <= self.mem.len);
        self.cursor = saved_cursor;
    }

    /// Appends 16-byte-aligned machine code into the RWX slab without ever wrapping.
    ///
    /// Why: Failing closed with `error.JitArenaExhausted` prevents silent overwrite of
    /// live pinned stubs (such as the SysV canary trampoline) or paired ISA compilations.
    fn appendBytes(self: *JitArena, bytes: []const u8) error{JitArenaExhausted}!usize {
        const aligned = std.mem.alignForward(usize, self.cursor, 16);
        if (aligned > self.mem.len or bytes.len > self.mem.len - aligned) {
            return error.JitArenaExhausted;
        }
        @memcpy(self.mem[aligned..][0..bytes.len], bytes);
        self.cursor = aligned + bytes.len;
        return @intFromPtr(self.mem.ptr) + aligned;
    }

    /// Lowers `mir` into machine bytes, resolves intra-function rel32 branches,
    /// copies into the executable slab, and returns the entry address.
    fn compileMir(self: *JitArena, gpa: Allocator, mir: Mir, tgt: *const std.Target) !usize {
        var lower: Lower = .{
            .target = tgt,
            .allocator = gpa,
            .mir = mir,
            .cc = .c,
            .src_loc = undefined,
        };

        const n = mir.instructions.len;
        const inst_offs = try gpa.alloc(usize, n + 1);
        defer gpa.free(inst_offs);

        const Patch = struct {
            patch_off: usize,
            next_ip: usize,
            target: Mir.Inst.Index,
            addend: i32,
        };
        var patches: std.ArrayListUnmanaged(Patch) = .empty;
        defer patches.deinit(gpa);
        var code: std.ArrayListUnmanaged(u8) = .empty;
        defer code.deinit(gpa);

        var buf: [64]u8 = undefined;
        for (0..n) |mi_idx| {
            inst_offs[mi_idx] = code.items.len;
            const mi = mir.instructions.get(mi_idx);
            if (mi.tag == .pseudo) {
                switch (mi.ops) {
                    .pseudo_dead_none,
                    .pseudo_dbg_prologue_end_none,
                    .pseudo_dbg_line_line_column,
                    .pseudo_cfi_def_cfa_ri_s,
                    .pseudo_cfi_def_cfa_register_r,
                    .pseudo_cfi_def_cfa_offset_i_s,
                    .pseudo_cfi_adjust_cfa_offset_i_s,
                    .pseudo_cfi_offset_ri_s,
                    .pseudo_cfi_val_offset_ri_s,
                    .pseudo_cfi_rel_offset_ri_s,
                    .pseudo_cfi_register_rr,
                    .pseudo_cfi_restore_r,
                    .pseudo_cfi_remember_state_none,
                    .pseudo_cfi_restore_state_none,
                    .pseudo_cfi_escape_bytes,
                    => continue,
                    else => {},
                }
            }
            const lowered = try lower.lowerMir(@intCast(mi_idx));
            for (lowered.insts, 0..) |enc, li| {
                var w = std.Io.Writer.fixed(&buf);
                try enc.encode(&w, .{});
                const bytes = w.buffered();
                try code.appendSlice(gpa, bytes);
                const end = code.items.len;
                for (lowered.relocs) |rel| {
                    if (rel.lowered_inst_index == li) {
                        switch (rel.target) {
                            .inst => |tgt_idx| {
                                try patches.append(gpa, .{
                                    .patch_off = end - 4,
                                    .next_ip = end,
                                    .target = tgt_idx,
                                    .addend = rel.off,
                                });
                            },
                            else => return error.UnsupportedReloc,
                        }
                    }
                }
            }
        }
        inst_offs[n] = code.items.len;

        for (patches.items) |p| {
            const rel32: i32 = @intCast(@as(i64, @intCast(inst_offs[p.target])) - @as(i64, @intCast(p.next_ip)) + p.addend);
            std.mem.writeInt(i32, code.items[p.patch_off..][0..4], rel32, .little);
        }

        return try self.appendBytes(code.items);
    }
};

const IsaProfile = struct {
    name: []const u8,
    isel_opts: isel.IselOptions,
    emit_opts: emit_mir.EmitOptions,
    target: std.Target,
};

fn makeBaselineProfile(omit_fp: bool) IsaProfile {
    const q = std.Target.Query.parse(.{
        .arch_os_abi = "x86_64-linux-gnu",
        .cpu_features = "x86_64",
    }) catch unreachable;
    return .{
        .name = if (omit_fp) "baseline_no_fp" else "baseline_fp",
        .isel_opts = .{ .omit_frame_pointer = omit_fp },
        .emit_opts = .{ .strip = true, .omit_frame_pointer = omit_fp },
        .target = std.zig.system.resolveTargetQuery(std.testing.io, q) catch unreachable,
    };
}

fn hostSupportsZen3Profile() bool {
    if (comptime builtin.cpu.arch != .x86_64) return false;
    const f = builtin.cpu.features;
    return std.Target.x86.featureSetHas(f, .bmi) and
        std.Target.x86.featureSetHas(f, .bmi2) and
        std.Target.x86.featureSetHas(f, .lzcnt) and
        std.Target.x86.featureSetHas(f, .popcnt) and
        std.Target.x86.featureSetHas(f, .ssse3) and
        std.Target.x86.featureSetHas(f, .sse4_1) and
        std.Target.x86.featureSetHas(f, .sse4_2) and
        std.Target.x86.featureSetHas(f, .avx) and
        std.Target.x86.featureSetHas(f, .avx2) and
        std.Target.x86.featureSetHas(f, .fma) and
        std.Target.x86.featureSetHas(f, .f16c) and
        std.Target.x86.featureSetHas(f, .movbe);
}

fn makeZen3Profile(omit_fp: bool) IsaProfile {
    const q = std.Target.Query.parse(.{
        .arch_os_abi = "x86_64-linux-gnu",
        .cpu_features = "x86_64+sse2+ssse3+sse4_1+sse4_2+avx+avx2+fma+f16c+bmi+bmi2+lzcnt+popcnt+movbe",
    }) catch unreachable;
    return .{
        .name = if (omit_fp) "zen3_no_fp" else "zen3_fp",
        .isel_opts = .{
            .has_lzcnt = true,
            .has_bmi = true,
            .has_bmi2 = true,
            .has_popcnt = true,
            .has_ssse3 = true,
            .has_sse4_1 = true,
            .has_sse4_2 = true,
            .has_avx = true,
            .has_avx2 = true,
            .has_fma = true,
            .has_f16c = true,
            .has_movbe = true,
            .has_fast_shld_imm = true,
            .omit_frame_pointer = omit_fp,
        },
        .emit_opts = .{
            .has_ssse3 = true,
            .has_sse4_1 = true,
            .has_sse4_2 = true,
            .has_avx = true,
            .has_avx2 = true,
            .strip = true,
            .omit_frame_pointer = omit_fp,
        },
        .target = std.zig.system.resolveTargetQuery(std.testing.io, q) catch unreachable,
    };
}

/// Runs a compact mid-end optimization pipeline on `func` before x86_64 codegen.
fn runMidEndOpt(gpa: Allocator, func: *Func) !void {
    var cfg = try cfg_mod.Cfg.compute(gpa, func);
    defer cfg.deinit(gpa);
    _ = try gvn.run(gpa, func, &cfg);
    if ((try simplify_cfg.run(gpa, func)).changedAny()) {
        cfg.deinit(gpa);
        cfg = try cfg_mod.Cfg.compute(gpa, func);
    }
    if ((try range.run(gpa, func, &cfg)).changedAny()) {
        if ((try simplify_cfg.run(gpa, func)).changedAny()) {
            cfg.deinit(gpa);
            cfg = try cfg_mod.Cfg.compute(gpa, func);
        }
        _ = try gvn.run(gpa, func, &cfg);
    }
    if ((try licm.run(gpa, func, &cfg)).changedAny()) {
        if ((try simplify_cfg.run(gpa, func)).changedAny()) {
            cfg.deinit(gpa);
            cfg = try cfg_mod.Cfg.compute(gpa, func);
        }
        _ = try gvn.run(gpa, func, &cfg);
    }
    try verify_mod.verify(gpa, func);
}

const CompiledFn = struct {
    addr: usize,
    spill_count: usize,
    shrink_wrapped: bool,
};

fn compileFuncToJit(
    gpa: Allocator,
    arena: *JitArena,
    func: *const Func,
    prof: *const IsaProfile,
) !CompiledFn {
    var cfg = try cfg_mod.Cfg.compute(gpa, func);
    defer cfg.deinit(gpa);
    var isel_res = try isel.select(gpa, func, &cfg, prof.isel_opts);
    defer isel_res.deinit(gpa);
    _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
    _ = try mach_licm.run(gpa, &isel_res.vfunc);
    var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
    defer alloc.deinit(gpa);
    var emit_res = try emit_mir.emitMir(gpa, func, &isel_res, &alloc, prof.emit_opts);
    defer emit_res.mir.deinit(gpa);
    const addr = try arena.compileMir(gpa, emit_res.mir, &prof.target);
    return .{
        .addr = addr,
        .spill_count = alloc.spill_slots.len,
        .shrink_wrapped = emit_res.shrink_wrapped,
    };
}

const all_icmps = [_]ICmpCond{ .eq, .ne, .slt, .sle, .sgt, .sge, .ult, .ule, .ugt, .uge };
const all_fcmps = [_]FCmpCond{ .oeq, .one, .olt, .ole, .ogt, .oge, .ord, .ueq, .une, .ult, .ule, .ugt, .uge, .uno };

const int_corner_quads = [_][4]u64{
    .{ 0, 0, 0, 0 },
    .{ 1, 2, 3, 4 },
    .{ 0xFFFF_FFFF_FFFF_FFFF, 1, 0, 0xFFFF_FFFF_FFFF_FFFF },
    .{ 0x8000_0000_0000_0000, 0x7FFF_FFFF_FFFF_FFFF, 31, 63 },
    .{ 0x8000_0000, 0x7FFF_FFFF, 32, 64 },
    .{ 0xdead_beef_cafe_babe, 0x0123_4567_89ab_cdef, 0x100, 0x13f },
    .{ 0x5555_5555_5555_5555, 0xAAAA_AAAA_AAAA_AAAA, 7, 17 },
    .{ 0x0000_0000_FFFF_FFFF, 0xFFFF_FFFF_0000_0000, 15, 33 },
    .{ 0x80, 0xFF, 0x7F, 8 },
    .{ 0x8000, 0xFFFF, 0x7FFF, 16 },
};

fn nastyShiftImm(rng: std.Random, ty: ScalarType) u64 {
    const bits: u16 = ty.bitSize(t64);
    const mask = eval_mod.maskBits(std.math.maxInt(u64), bits);
    const vals = [_]u64{ 0, 1, bits - 1, bits, bits + 1, 31, 32, 63, 64, 0x100, 0x13f };
    return vals[rng.uintLessThan(usize, vals.len)] & mask;
}

fn nastyConst(rng: std.Random, ty: ScalarType) u64 {
    const bits: u16 = ty.bitSize(t64);
    const mask = eval_mod.maskBits(std.math.maxInt(u64), bits);
    const sign: u64 = @as(u64, 1) << @intCast(bits - 1);
    const vals = [_]u64{
        0,
        1,
        3,
        5,
        9,
        15,
        mask,
        sign,
        sign - 1,
        0x100 & mask,
        0x13f & mask,
        rng.int(u64) & mask,
    };
    return vals[rng.uintLessThan(usize, vals.len)];
}

/// Generates a randomized x86_64 integer function exercising widths `i8`/`i16`/`i32`/`i64`,
/// BMI1/BMI2 patterns (`andn`, `blsr`, `blsi`, `blsmsk`, `bzhi`, `bextr`), bit-mod
/// (`bts`/`btr`/`btc`), funnel shifts (`shld`/`shrd`), `mul_hi_u`/`mulx`, carry/borrow
/// chains, `bswap`, `bit_reverse`, `clz`/`ctz`, optional `popcnt`, `cmov`/`select`,
/// and CFG diamonds.
fn buildSeededX86IntFunc(gpa: Allocator, seed: u64, ty: ScalarType, allow_popcnt: bool) !Func {
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    const bits: u16 = ty.bitSize(t64);
    const mask = eval_mod.maskBits(std.math.maxInt(u64), bits);

    var f = Func.init("fuzz_x86_int", t64);
    errdefer f.deinit(gpa);
    f.abi_cc = .sysv;
    try f.addRetType(gpa, ty);

    const bb0 = try f.addBlock(gpa);
    var pool: [80]InstId = undefined;
    var n: usize = 0;
    for (0..4) |_| {
        pool[n] = try f.addBlockParam(gpa, bb0, ty);
        n += 1;
    }

    const sign_bit: u64 = @as(u64, 1) << @intCast(bits - 1);
    const c_one = try f.addIconst(gpa, bb0, ty, 1);
    const c_zero = try f.addIconst(gpa, bb0, ty, 0);
    const c_w = try f.addIconst(gpa, bb0, ty, @as(u64, bits) & mask);
    const c_min = try f.addIconst(gpa, bb0, ty, sign_bit);
    const c_neg1 = try f.addIconst(gpa, bb0, ty, mask);

    const num_ops: usize = 14 + rng.uintLessThan(usize, 10);
    for (0..num_ops) |_| {
        if (n + 6 >= pool.len) break;
        const a = pool[rng.uintLessThan(usize, n)];
        const b = pool[rng.uintLessThan(usize, n)];
        const c = pool[rng.uintLessThan(usize, n)];
        const kind = rng.uintLessThan(u32, 28);

        const res: InstId = switch (kind) {
            0 => try f.appendInst(gpa, bb0, .add, ty, .{ .bin = .{ .a = a, .b = b } }),
            1 => try f.appendInst(gpa, bb0, .sub, ty, .{ .bin = .{ .a = a, .b = b } }),
            2 => try f.appendInst(gpa, bb0, .mul, ty, .{ .bin = .{ .a = a, .b = b } }),
            3 => blk_andn: {
                // BMI1 `andn`: (~a) & b
                const na = try f.appendInst(gpa, bb0, .bit_not, ty, .{ .un = .{ .a = a } });
                break :blk_andn try f.appendInst(gpa, bb0, .bit_and, ty, .{ .bin = .{ .a = na, .b = b } });
            },
            4 => blk_blsr: {
                // BMI1 `blsr`: a & (a - 1)
                const am1 = try f.appendInst(gpa, bb0, .sub, ty, .{ .bin = .{ .a = a, .b = c_one } });
                break :blk_blsr try f.appendInst(gpa, bb0, .bit_and, ty, .{ .bin = .{ .a = a, .b = am1 } });
            },
            5 => blk_blsi: {
                // BMI1 `blsi`: a & (-a)
                const neg_a = try f.appendInst(gpa, bb0, .neg, ty, .{ .un = .{ .a = a } });
                break :blk_blsi try f.appendInst(gpa, bb0, .bit_and, ty, .{ .bin = .{ .a = a, .b = neg_a } });
            },
            6 => blk_blsmsk: {
                // BMI1 `blsmsk`: a ^ (a - 1)
                const am1 = try f.appendInst(gpa, bb0, .sub, ty, .{ .bin = .{ .a = a, .b = c_one } });
                break :blk_blsmsk try f.appendInst(gpa, bb0, .bit_xor, ty, .{ .bin = .{ .a = a, .b = am1 } });
            },
            7, 8, 9 => blk_bt: {
                // Bit-modify idioms (`bts`, `btr`, `btc`): `a | (1 << k)`, `a & ~(1 << k)`, `a ^ (1 << k)`
                const k = if (rng.boolean())
                    try f.addIconst(gpa, bb0, ty, rng.uintLessThan(u64, bits))
                else
                    b;
                const bit = try f.appendInst(gpa, bb0, .shl, ty, .{ .bin = .{ .a = c_one, .b = k } });
                if (kind == 7) {
                    break :blk_bt try f.appendInst(gpa, bb0, .bit_or, ty, .{ .bin = .{ .a = a, .b = bit } });
                } else if (kind == 8) {
                    const nbit = try f.appendInst(gpa, bb0, .bit_not, ty, .{ .un = .{ .a = bit } });
                    break :blk_bt try f.appendInst(gpa, bb0, .bit_and, ty, .{ .bin = .{ .a = a, .b = nbit } });
                } else {
                    break :blk_bt try f.appendInst(gpa, bb0, .bit_xor, ty, .{ .bin = .{ .a = a, .b = bit } });
                }
            },
            10 => blk_bzhi_bextr: {
                // BMI2 `bzhi` / `bextr` pattern: `(a >> start) & ((1 << len) - 1)`
                const start_k: u64 = rng.uintLessThan(u64, bits);
                const max_len: u64 = @max(@as(u64, 1), bits - start_k);
                const len_k: u64 = 1 + rng.uintLessThan(u64, max_len);
                const m_val: u64 = if (len_k >= bits) mask else (@as(u64, 1) << @intCast(len_k)) - 1;
                const cs = try f.addIconst(gpa, bb0, ty, start_k);
                const cm = try f.addIconst(gpa, bb0, ty, m_val & mask);
                const sh = try f.appendInst(gpa, bb0, .shr_u, ty, .{ .bin = .{ .a = a, .b = cs } });
                break :blk_bzhi_bextr try f.appendInst(gpa, bb0, .bit_and, ty, .{ .bin = .{ .a = sh, .b = cm } });
            },
            11, 12, 13 => blk_sh: {
                const cnt = if (rng.boolean())
                    try f.addIconst(gpa, bb0, ty, nastyShiftImm(rng, ty))
                else
                    b;
                const op: ir.Opcode = switch (kind) {
                    11 => .shl,
                    12 => .shr_u,
                    else => .shr_s,
                };
                break :blk_sh try f.appendInst(gpa, bb0, op, ty, .{ .bin = .{ .a = a, .b = cnt } });
            },
            14, 15 => blk_rot: {
                const cnt = if (rng.boolean())
                    try f.addIconst(gpa, bb0, ty, nastyShiftImm(rng, ty))
                else
                    b;
                const op: ir.Opcode = if (kind == 14) .rotl else .rotr;
                break :blk_rot try f.appendInst(gpa, bb0, op, ty, .{ .bin = .{ .a = a, .b = cnt } });
            },
            16 => blk_funnel: {
                // Funnel shift (`shld`/`shrd`): `(a << k) | (b >> (W - k))` for `1 <= k < W`.
                if (bits >= 32 and rng.boolean()) {
                    const k: u64 = 1 + rng.uintLessThan(u64, bits - 1);
                    const ck = try f.addIconst(gpa, bb0, ty, k);
                    const cwk = try f.addIconst(gpa, bb0, ty, bits - k);
                    if (rng.boolean()) {
                        const hi = try f.appendInst(gpa, bb0, .shl, ty, .{ .bin = .{ .a = a, .b = ck } });
                        const lo = try f.appendInst(gpa, bb0, .shr_u, ty, .{ .bin = .{ .a = b, .b = cwk } });
                        break :blk_funnel try f.appendInst(gpa, bb0, .bit_or, ty, .{ .bin = .{ .a = hi, .b = lo } });
                    } else {
                        const lo = try f.appendInst(gpa, bb0, .shr_u, ty, .{ .bin = .{ .a = a, .b = ck } });
                        const hi = try f.appendInst(gpa, bb0, .shl, ty, .{ .bin = .{ .a = b, .b = cwk } });
                        break :blk_funnel try f.appendInst(gpa, bb0, .bit_or, ty, .{ .bin = .{ .a = lo, .b = hi } });
                    }
                } else {
                    // Dynamic funnel shift guarded against `k == 0` via `(k & (W-1)) | 1`.
                    const cmask = try f.addIconst(gpa, bb0, ty, bits - 1);
                    const km = try f.appendInst(gpa, bb0, .bit_and, ty, .{ .bin = .{ .a = c, .b = cmask } });
                    const k = try f.appendInst(gpa, bb0, .bit_or, ty, .{ .bin = .{ .a = km, .b = c_one } });
                    const wk = try f.appendInst(gpa, bb0, .sub, ty, .{ .bin = .{ .a = c_w, .b = k } });
                    const hi = try f.appendInst(gpa, bb0, .shl, ty, .{ .bin = .{ .a = a, .b = k } });
                    const lo = try f.appendInst(gpa, bb0, .shr_u, ty, .{ .bin = .{ .a = b, .b = wk } });
                    break :blk_funnel try f.appendInst(gpa, bb0, .bit_or, ty, .{ .bin = .{ .a = hi, .b = lo } });
                }
            },
            17 => blk_carry: {
                // 2-limb carry/borrow pattern (`add; adc` / `sub; sbb`).
                if (rng.boolean()) {
                    const lo = try f.appendInst(gpa, bb0, .add, ty, .{ .bin = .{ .a = a, .b = b } });
                    const cf = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = lo, .b = a } });
                    const cext = try f.appendInst(gpa, bb0, .zext, ty, .{ .un = .{ .a = cf } });
                    const hi0 = try f.appendInst(gpa, bb0, .add, ty, .{ .bin = .{ .a = c, .b = b } });
                    const hi = try f.appendInst(gpa, bb0, .add, ty, .{ .bin = .{ .a = hi0, .b = cext } });
                    break :blk_carry try f.appendInst(gpa, bb0, .bit_xor, ty, .{ .bin = .{ .a = lo, .b = hi } });
                } else {
                    const lo = try f.appendInst(gpa, bb0, .sub, ty, .{ .bin = .{ .a = a, .b = b } });
                    const bw = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = a, .b = b } });
                    const bext = try f.appendInst(gpa, bb0, .zext, ty, .{ .un = .{ .a = bw } });
                    const hi0 = try f.appendInst(gpa, bb0, .sub, ty, .{ .bin = .{ .a = c, .b = b } });
                    const hi = try f.appendInst(gpa, bb0, .sub, ty, .{ .bin = .{ .a = hi0, .b = bext } });
                    break :blk_carry try f.appendInst(gpa, bb0, .bit_xor, ty, .{ .bin = .{ .a = lo, .b = hi } });
                }
            },
            18 => blk_mulhi: {
                if (ty == .i64) {
                    const op: ir.Opcode = if (rng.boolean()) .mul_hi_u else .mul_hi_s;
                    const hi = try f.appendInst(gpa, bb0, op, .i64, .{ .bin = .{ .a = a, .b = b } });
                    if (rng.boolean()) {
                        // Fused wide multiply (`mul` + `mul_hi_u`)!
                        const lo = try f.appendInst(gpa, bb0, .mul, .i64, .{ .bin = .{ .a = a, .b = b } });
                        break :blk_mulhi try f.appendInst(gpa, bb0, .bit_xor, .i64, .{ .bin = .{ .a = lo, .b = hi } });
                    }
                    break :blk_mulhi hi;
                } else {
                    break :blk_mulhi try f.appendInst(gpa, bb0, .mul, ty, .{ .bin = .{ .a = a, .b = b } });
                }
            },
            19 => try f.appendInst(gpa, bb0, .bswap, ty, .{ .un = .{ .a = a } }),
            20 => try f.appendInst(gpa, bb0, .bit_reverse, ty, .{ .un = .{ .a = a } }),
            21, 22 => blk_bitcnt: {
                if (ty == .i32 or ty == .i64) {
                    const op: ir.Opcode = if (kind == 21) .clz else .ctz;
                    break :blk_bitcnt try f.appendInst(gpa, bb0, op, ty, .{ .un = .{ .a = a } });
                } else {
                    break :blk_bitcnt try f.appendInst(gpa, bb0, .bit_xor, ty, .{ .bin = .{ .a = a, .b = b } });
                }
            },
            23 => blk_pop: {
                if (allow_popcnt and (ty == .i32 or ty == .i64)) {
                    break :blk_pop try f.appendInst(gpa, bb0, .popcnt, ty, .{ .un = .{ .a = a } });
                } else {
                    const k = try f.addIconst(gpa, bb0, ty, nastyConst(rng, ty));
                    break :blk_pop try f.appendInst(gpa, bb0, .add, ty, .{ .bin = .{ .a = a, .b = k } });
                }
            },
            24 => blk_sel: {
                const cond = all_icmps[rng.uintLessThan(usize, all_icmps.len)];
                const cmp = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = cond, .a = a, .b = b } });
                break :blk_sel try f.appendInst(gpa, bb0, .select, ty, .{ .select = .{ .cond = cmp, .t = c, .f = a } });
            },
            25 => blk_udiv: {
                // Guard ONLY `b == 0` so even, power-of-2, and high-bit divisors hit hardware `div`!
                const is_z = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = b, .b = c_zero } });
                const div = try f.appendInst(gpa, bb0, .select, ty, .{ .select = .{ .cond = is_z, .t = c_one, .f = b } });
                const op: ir.Opcode = if (rng.boolean()) .div_u else .rem_u;
                break :blk_udiv try f.appendInst(gpa, bb0, op, ty, .{ .bin = .{ .a = a, .b = div } });
            },
            else => blk_sdiv: {
                // Guard `b == 0 || (a == INT_MIN && b == -1)` to exercise hardware `cbw`/`cwd`/`cdq`/`cqo` + `idiv`!
                const is_z = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = b, .b = c_zero } });
                const is_min = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = a, .b = c_min } });
                const is_n1 = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = b, .b = c_neg1 } });
                const is_ovf = try f.appendInst(gpa, bb0, .bit_and, .i1, .{ .bin = .{ .a = is_min, .b = is_n1 } });
                const bad = try f.appendInst(gpa, bb0, .bit_or, .i1, .{ .bin = .{ .a = is_z, .b = is_ovf } });
                const div = try f.appendInst(gpa, bb0, .select, ty, .{ .select = .{ .cond = bad, .t = c_one, .f = b } });
                const op: ir.Opcode = if (kind == 26) .div_s else .rem_s;
                break :blk_sdiv try f.appendInst(gpa, bb0, op, ty, .{ .bin = .{ .a = a, .b = div } });
            },
        };
        pool[n] = res;
        n += 1;
    }

    // Add a real branch diamond at the tail on half of the seeds so CFG + phi copies are fuzzed too!
    if (rng.boolean()) {
        const b_t = try f.addBlock(gpa);
        const b_f = try f.addBlock(gpa);
        const b_join = try f.addBlock(gpa);
        const cond = all_icmps[rng.uintLessThan(usize, all_icmps.len)];
        const cmp = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = cond, .a = pool[n - 1], .b = pool[0] } });
        _ = try f.addBrIf(gpa, bb0, cmp, b_t, &.{}, b_f, &.{});

        const vt = try f.appendInst(gpa, b_t, .add, ty, .{ .bin = .{ .a = pool[n - 1], .b = pool[n - 2] } });
        _ = try f.addJmp(gpa, b_t, b_join, &.{vt});
        const vf = try f.appendInst(gpa, b_f, .bit_xor, ty, .{ .bin = .{ .a = pool[n - 1], .b = pool[n - 3] } });
        _ = try f.addJmp(gpa, b_f, b_join, &.{vf});

        const out = try f.addBlockParam(gpa, b_join, ty);
        _ = try f.addRet(gpa, b_join, &.{out});
    } else {
        var acc = pool[n - 1];
        var k: usize = if (n > 6) n - 6 else 0;
        while (k + 1 < n) : (k += 1) {
            acc = try f.appendInst(gpa, bb0, .bit_xor, ty, .{ .bin = .{ .a = acc, .b = pool[k] } });
        }
        _ = try f.addRet(gpa, bb0, &.{acc});
    }

    return f;
}

/// Generates a high-register-pressure function with 24 simultaneously live non-rematerializable
/// GP values derived from 4 entry params, forcing heavy stack spills, `spill_fold`, and
/// `regalloc_legalize`!
fn buildHighPressureGpFunc(gpa: Allocator, seed: u64) !Func {
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();

    var f = Func.init("fuzz_x86_pressure_gp", t64);
    errdefer f.deinit(gpa);
    f.abi_cc = .sysv;
    try f.addRetType(gpa, .i64);

    const bb0 = try f.addBlock(gpa);
    const p0 = try f.addBlockParam(gpa, bb0, .i64);
    const p1 = try f.addBlockParam(gpa, bb0, .i64);
    const p2 = try f.addBlockParam(gpa, bb0, .i64);
    const p3 = try f.addBlockParam(gpa, bb0, .i64);
    const params = [4]InstId{ p0, p1, p2, p3 };

    // Define 24 distinct live values BEFORE consuming any of them in the reduction tree.
    var live: [24]InstId = undefined;
    for (0..24) |i| {
        const a = params[i & 3];
        const b = if (i < 4) params[(i + 1) & 3] else live[i - 4];
        const k = try f.addIconst(gpa, bb0, .i64, nastyConst(rng, .i64) | 1);
        live[i] = switch (rng.uintLessThan(u32, 7)) {
            0 => try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = a, .b = b } }),
            1 => try f.appendInst(gpa, bb0, .sub, .i64, .{ .bin = .{ .a = b, .b = a } }),
            2 => try f.appendInst(gpa, bb0, .mul, .i64, .{ .bin = .{ .a = a, .b = k } }),
            3 => try f.appendInst(gpa, bb0, .bit_xor, .i64, .{ .bin = .{ .a = b, .b = k } }),
            4 => try f.appendInst(gpa, bb0, .rotl, .i64, .{ .bin = .{ .a = a, .b = k } }),
            5 => try f.appendInst(gpa, bb0, .mul_hi_u, .i64, .{ .bin = .{ .a = a, .b = b } }),
            else => try f.appendInst(gpa, bb0, .bswap, .i64, .{ .un = .{ .a = b } }),
        };
    }

    // Consume all 24 live values in reverse/shuffled order using ops that trigger `spill_fold`
    // (add, sub, mul, bit_and, bit_or, bit_xor, icmp+select, clz, ctz, mul_hi_u).
    var acc = live[23];
    var i: usize = 0;
    while (i < 23) : (i += 1) {
        const v = live[i];
        acc = switch (rng.uintLessThan(u32, 8)) {
            0 => try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = acc, .b = v } }),
            1 => try f.appendInst(gpa, bb0, .sub, .i64, .{ .bin = .{ .a = acc, .b = v } }),
            2 => try f.appendInst(gpa, bb0, .mul, .i64, .{ .bin = .{ .a = acc, .b = v } }),
            3 => try f.appendInst(gpa, bb0, .bit_xor, .i64, .{ .bin = .{ .a = acc, .b = v } }),
            4 => try f.appendInst(gpa, bb0, .bit_or, .i64, .{ .bin = .{ .a = acc, .b = v } }),
            5 => blk_sel: {
                const cmp = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = acc, .b = v } });
                break :blk_sel try f.appendInst(gpa, bb0, .select, .i64, .{ .select = .{ .cond = cmp, .t = acc, .f = v } });
            },
            6 => blk_clz: {
                const lz = try f.appendInst(gpa, bb0, .clz, .i64, .{ .un = .{ .a = v } });
                break :blk_clz try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = acc, .b = lz } });
            },
            else => blk_sh: {
                const sh = try f.appendInst(gpa, bb0, .shr_u, .i64, .{ .bin = .{ .a = v, .b = p2 } });
                break :blk_sh try f.appendInst(gpa, bb0, .bit_xor, .i64, .{ .bin = .{ .a = acc, .b = sh } });
            },
        };
    }

    _ = try f.addRet(gpa, bb0, &.{acc});
    return f;
}

/// Generates a randomized IEEE-754 `f32`/`f64` function for hardware differential fuzzing.
/// When `use_zen3_ext` is true, also generates `fma`, `fneg(fma)`, `fround_even`, `ffloor`,
/// `fceil`, `ftrunc`, `f16_to_f32`, and `f32_to_f16`. When `high_pressure` is true, holds
/// 20+ live XMM values simultaneously to force FP spills and FP `spill_fold`!
fn buildSeededX86FloatFunc(gpa: Allocator, seed: u64, ty: ScalarType, use_zen3_ext: bool, high_pressure: bool) !Func {
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    const int_ty: ScalarType = if (ty == .f32) .i32 else .i64;

    var f = Func.init("fuzz_x86_fp", t64);
    errdefer f.deinit(gpa);
    f.abi_cc = .sysv;
    try f.addRetType(gpa, int_ty);

    const bb0 = try f.addBlock(gpa);
    var pool: [40]InstId = undefined;
    var n: usize = 0;
    for (0..4) |_| {
        pool[n] = try f.addBlockParam(gpa, bb0, ty);
        n += 1;
    }

    if (high_pressure) {
        // Materialize 20 simultaneously live non-constant FP values (> 15 allocatable XMMs).
        var live: [20]InstId = undefined;
        for (0..20) |i| {
            const a = pool[i & 3];
            const b = if (i < 4) pool[(i + 1) & 3] else live[i - 4];
            live[i] = switch (i % 4) {
                0 => try f.appendInst(gpa, bb0, .fadd, ty, .{ .bin = .{ .a = a, .b = b } }),
                1 => try f.appendInst(gpa, bb0, .fsub, ty, .{ .bin = .{ .a = a, .b = b } }),
                2 => try f.appendInst(gpa, bb0, .fmul, ty, .{ .bin = .{ .a = a, .b = b } }),
                else => try f.appendInst(gpa, bb0, .fmin, ty, .{ .bin = .{ .a = a, .b = b } }),
            };
        }
        var acc = live[19];
        for (0..19) |i| {
            const v = live[i];
            if (use_zen3_ext and (i % 3 == 0)) {
                acc = try f.appendInst(gpa, bb0, .fma, ty, .{ .fma = .{ .a = v, .b = live[(i + 7) % 20], .c = acc } });
            } else {
                const op: ir.Opcode = switch (i % 3) {
                    0 => .fadd,
                    1 => .fmax,
                    else => .fsub,
                };
                acc = try f.appendInst(gpa, bb0, op, ty, .{ .bin = .{ .a = acc, .b = v } });
            }
        }
        const raw = try f.appendInst(gpa, bb0, .bitcast, int_ty, .{ .un = .{ .a = acc } });
        _ = try f.addRet(gpa, bb0, &.{raw});
        return f;
    }

    const num_ops: usize = 10 + rng.uintLessThan(usize, 8);
    const max_kind: u32 = if (use_zen3_ext) 18 else 11;
    for (0..num_ops) |_| {
        if (n + 3 >= pool.len) break;
        const a = pool[rng.uintLessThan(usize, n)];
        const b = pool[rng.uintLessThan(usize, n)];
        const c = pool[rng.uintLessThan(usize, n)];
        const res: InstId = switch (rng.uintLessThan(u32, max_kind)) {
            0 => try f.appendInst(gpa, bb0, .fadd, ty, .{ .bin = .{ .a = a, .b = b } }),
            1 => try f.appendInst(gpa, bb0, .fsub, ty, .{ .bin = .{ .a = a, .b = b } }),
            2 => try f.appendInst(gpa, bb0, .fmul, ty, .{ .bin = .{ .a = a, .b = b } }),
            3 => try f.appendInst(gpa, bb0, .fdiv, ty, .{ .bin = .{ .a = a, .b = b } }),
            4 => try f.appendInst(gpa, bb0, .fsqrt, ty, .{ .un = .{ .a = a } }),
            5 => try f.appendInst(gpa, bb0, .fneg, ty, .{ .un = .{ .a = a } }),
            6 => try f.appendInst(gpa, bb0, .fabs, ty, .{ .un = .{ .a = a } }),
            7 => try f.appendInst(gpa, bb0, .fmin, ty, .{ .bin = .{ .a = a, .b = b } }),
            8 => try f.appendInst(gpa, bb0, .fmax, ty, .{ .bin = .{ .a = a, .b = b } }),
            9 => blk_fcmp: {
                const cond = all_fcmps[rng.uintLessThan(usize, all_fcmps.len)];
                const cmp = try f.appendInst(gpa, bb0, .fcmp, .i1, .{ .fcmp = .{ .cond = cond, .a = a, .b = b } });
                break :blk_fcmp try f.appendInst(gpa, bb0, .select, ty, .{ .select = .{ .cond = cmp, .t = a, .f = c } });
            },
            10 => blk_fcast: {
                const other: ScalarType = if (ty == .f32) .f64 else .f32;
                const w = try f.appendInst(gpa, bb0, .float_cast, other, .{ .un = .{ .a = a } });
                break :blk_fcast try f.appendInst(gpa, bb0, .float_cast, ty, .{ .un = .{ .a = w } });
            },
            11 => try f.appendInst(gpa, bb0, .fma, ty, .{ .fma = .{ .a = a, .b = b, .c = c } }),
            12 => blk_nfma: {
                const fm = try f.appendInst(gpa, bb0, .fma, ty, .{ .fma = .{ .a = a, .b = b, .c = c } });
                break :blk_nfma try f.appendInst(gpa, bb0, .fneg, ty, .{ .un = .{ .a = fm } });
            },
            13 => try f.appendInst(gpa, bb0, .fround_even, ty, .{ .un = .{ .a = a } }),
            14 => try f.appendInst(gpa, bb0, .ffloor, ty, .{ .un = .{ .a = a } }),
            15 => try f.appendInst(gpa, bb0, .fceil, ty, .{ .un = .{ .a = a } }),
            16 => try f.appendInst(gpa, bb0, .ftrunc, ty, .{ .un = .{ .a = a } }),
            else => blk_f16: {
                const as_f32 = if (ty == .f32) a else try f.appendInst(gpa, bb0, .float_cast, .f32, .{ .un = .{ .a = a } });
                const h = try f.appendInst(gpa, bb0, .f32_to_f16, .i16, .{ .un = .{ .a = as_f32 } });
                const back32 = try f.appendInst(gpa, bb0, .f16_to_f32, .f32, .{ .un = .{ .a = h } });
                break :blk_f16 if (ty == .f32) back32 else try f.appendInst(gpa, bb0, .float_cast, .f64, .{ .un = .{ .a = back32 } });
            },
        };
        pool[n] = res;
        n += 1;
    }

    const raw = try f.appendInst(gpa, bb0, .bitcast, int_ty, .{ .un = .{ .a = pool[n - 1] } });
    _ = try f.addRet(gpa, bb0, &.{raw});
    return f;
}

fn callIntJit4(addr: usize, ty: ScalarType, args: [4]u64) u64 {
    return switch (ty) {
        .i8 => blk: {
            const fp: *const fn (u8, u8, u8, u8) callconv(.c) u8 = @ptrFromInt(addr);
            break :blk fp(@truncate(args[0]), @truncate(args[1]), @truncate(args[2]), @truncate(args[3]));
        },
        .i16 => blk: {
            const fp: *const fn (u16, u16, u16, u16) callconv(.c) u16 = @ptrFromInt(addr);
            break :blk fp(@truncate(args[0]), @truncate(args[1]), @truncate(args[2]), @truncate(args[3]));
        },
        .i32 => blk: {
            const fp: *const fn (u32, u32, u32, u32) callconv(.c) u32 = @ptrFromInt(addr);
            break :blk fp(@truncate(args[0]), @truncate(args[1]), @truncate(args[2]), @truncate(args[3]));
        },
        .i64 => blk: {
            const fp: *const fn (u64, u64, u64, u64) callconv(.c) u64 = @ptrFromInt(addr);
            break :blk fp(args[0], args[1], args[2], args[3]);
        },
        else => unreachable,
    };
}

fn callFloatJit4(addr: usize, ty: ScalarType, args: [4]u64) u64 {
    return switch (ty) {
        .f32 => blk: {
            const fp: *const fn (f32, f32, f32, f32) callconv(.c) u32 = @ptrFromInt(addr);
            break :blk fp(
                @bitCast(@as(u32, @truncate(args[0]))),
                @bitCast(@as(u32, @truncate(args[1]))),
                @bitCast(@as(u32, @truncate(args[2]))),
                @bitCast(@as(u32, @truncate(args[3]))),
            );
        },
        .f64 => blk: {
            const fp: *const fn (f64, f64, f64, f64) callconv(.c) u64 = @ptrFromInt(addr);
            break :blk fp(@bitCast(args[0]), @bitCast(args[1]), @bitCast(args[2]), @bitCast(args[3]));
        },
        else => unreachable,
    };
}

fn floatBitsEq(ty: ScalarType, expected: u64, actual: u64) bool {
    if (expected == actual) return true;
    return switch (ty) {
        .f32 => std.math.isNan(@as(f32, @bitCast(@as(u32, @truncate(expected))))) and
            std.math.isNan(@as(f32, @bitCast(@as(u32, @truncate(actual))))),
        .f64 => std.math.isNan(@as(f64, @bitCast(expected))) and std.math.isNan(@as(f64, @bitCast(actual))),
        else => false,
    };
}

// ---------------------------------------------------------------------------
// Test 1: Seeded Integer / Bit-op / Shift / Funnel / MULX / Carry / CFG Fuzzer
// ---------------------------------------------------------------------------

test "zest_ssa.arch.x86_64 diff_fuzz: 80 seeded integer/bit-op/shift/funnel/mulx/carry/CFG functions (baseline SSE2 + Zen 3)" {
    if (comptime builtin.cpu.arch != .x86_64 or builtin.os.tag != .linux) return error.SkipZigTest;
    var scratch = std.heap.ArenaAllocator.init(testing.allocator);
    defer scratch.deinit();

    var arena = try JitArena.init(512 * 1024);
    defer arena.deinit();

    const base_fp = makeBaselineProfile(false);
    const base_nofp = makeBaselineProfile(true);
    const has_zen3 = hostSupportsZen3Profile();
    const zen3_fp = makeZen3Profile(false);
    const zen3_nofp = makeZen3Profile(true);

    const widths = [_]ScalarType{ .i8, .i16, .i32, .i64 };
    const master_seed: u64 = 0x8664_1001_0000_0001;

    // 60 functions tested on BOTH baseline SSE2 AND Zen 3!
    for (0..60) |ci| {
        arena.reset();
        const use_gpa = ci < 4;
        if (!use_gpa) _ = scratch.reset(.retain_capacity);
        const gpa = if (use_gpa) testing.allocator else scratch.allocator();

        const seed = master_seed +% (@as(u64, ci) *% 0x9E37_79B9_7F4A_7C15);
        const ty = widths[ci % widths.len];
        const omit_fp = (ci & 1) != 0;

        var f = try buildSeededX86IntFunc(gpa, seed, ty, false);
        defer if (use_gpa) f.deinit(gpa);
        try verify_mod.verify(gpa, &f);
        if ((ci % 2) == 0) try runMidEndOpt(gpa, &f);

        const base_prof = if (omit_fp) &base_nofp else &base_fp;
        const base_c = try compileFuncToJit(gpa, &arena, &f, base_prof);

        var zen3_addr: usize = 0;
        if (has_zen3) {
            const zen_prof = if (omit_fp) &zen3_nofp else &zen3_fp;
            zen3_addr = (try compileFuncToJit(gpa, &arena, &f, zen_prof)).addr;
        }

        for (int_corner_quads, 0..) |inp, ii| {
            const ev = eval_mod.evalSsaFunc(&f, &inp);
            try testing.expect(ev == .ok);

            const got_base = callIntJit4(base_c.addr, ty, inp);
            if (got_base != ev.ok) {
                std.debug.print(
                    "X86 DIFF FAIL ({s}) case={d} seed=0x{x} ty={s} inp#{d}: eval=0x{x} jit=0x{x}\n",
                    .{ base_prof.name, ci, seed, @tagName(ty), ii, ev.ok, got_base },
                );
                return error.TestUnexpectedResult;
            }
            if (has_zen3) {
                const got_zen = callIntJit4(zen3_addr, ty, inp);
                if (got_zen != ev.ok) {
                    std.debug.print(
                        "X86 DIFF FAIL (zen3) case={d} seed=0x{x} ty={s} inp#{d}: eval=0x{x} jit=0x{x}\n",
                        .{ ci, seed, @tagName(ty), ii, ev.ok, got_zen },
                    );
                    return error.TestUnexpectedResult;
                }
            }
        }
    }

    // 20 additional Zen 3 functions including `popcnt` (`i32`/`i64`) + full BMI2/MULX/LZCNT/TZCNT!
    if (has_zen3) {
        const pop_widths = [_]ScalarType{ .i32, .i64 };
        for (0..20) |ci| {
            arena.reset();
            const use_gpa = ci < 2;
            if (!use_gpa) _ = scratch.reset(.retain_capacity);
            const gpa = if (use_gpa) testing.allocator else scratch.allocator();

            const seed = (master_seed ^ 0x5555_AAAA) +% (@as(u64, ci) *% 0x9E37_79B9_7F4A_7C15);
            const ty = pop_widths[ci & 1];
            const zen_prof = if ((ci & 1) == 0) &zen3_fp else &zen3_nofp;

            var f = try buildSeededX86IntFunc(gpa, seed, ty, true);
            defer if (use_gpa) f.deinit(gpa);
            try verify_mod.verify(gpa, &f);
            if ((ci % 2) == 0) try runMidEndOpt(gpa, &f);

            const zen_c = try compileFuncToJit(gpa, &arena, &f, zen_prof);
            for (int_corner_quads, 0..) |inp, ii| {
                const ev = eval_mod.evalSsaFunc(&f, &inp);
                try testing.expect(ev == .ok);
                const got = callIntJit4(zen_c.addr, ty, inp);
                if (got != ev.ok) {
                    std.debug.print(
                        "X86 ZEN3 POPCNT DIFF FAIL case={d} seed=0x{x} ty={s} inp#{d}: eval=0x{x} jit=0x{x}\n",
                        .{ ci, seed, @tagName(ty), ii, ev.ok, got },
                    );
                    return error.TestUnexpectedResult;
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Test 2: High Register Pressure & Spill-Fold / Regalloc-Legalize Torture
// ---------------------------------------------------------------------------

test "zest_ssa.arch.x86_64 diff_fuzz: 30 seeded high-pressure 24-live-value spill-fold functions (baseline + Zen 3)" {
    if (comptime builtin.cpu.arch != .x86_64 or builtin.os.tag != .linux) return error.SkipZigTest;
    var scratch = std.heap.ArenaAllocator.init(testing.allocator);
    defer scratch.deinit();

    var arena = try JitArena.init(512 * 1024);
    defer arena.deinit();

    const base_fp = makeBaselineProfile(false);
    const base_nofp = makeBaselineProfile(true);
    const has_zen3 = hostSupportsZen3Profile();
    const zen3_fp = makeZen3Profile(false);
    const zen3_nofp = makeZen3Profile(true);

    const master_seed: u64 = 0x8664_2002_0000_0001;
    var total_spills: usize = 0;

    for (0..30) |ci| {
        arena.reset();
        const use_gpa = ci < 2;
        if (!use_gpa) _ = scratch.reset(.retain_capacity);
        const gpa = if (use_gpa) testing.allocator else scratch.allocator();

        const seed = master_seed +% (@as(u64, ci) *% 0x9E37_79B9_7F4A_7C15);
        const omit_fp = (ci & 1) != 0;

        var f = try buildHighPressureGpFunc(gpa, seed);
        defer if (use_gpa) f.deinit(gpa);
        try verify_mod.verify(gpa, &f);

        const base_prof = if (omit_fp) &base_nofp else &base_fp;
        const base_c = try compileFuncToJit(gpa, &arena, &f, base_prof);
        try testing.expect(base_c.spill_count > 0);
        total_spills += base_c.spill_count;

        var zen3_addr: usize = 0;
        if (has_zen3) {
            const zen_prof = if (omit_fp) &zen3_nofp else &zen3_fp;
            const zen_c = try compileFuncToJit(gpa, &arena, &f, zen_prof);
            try testing.expect(zen_c.spill_count > 0);
            zen3_addr = zen_c.addr;
        }

        for (int_corner_quads, 0..) |inp, ii| {
            const ev = eval_mod.evalSsaFunc(&f, &inp);
            try testing.expect(ev == .ok);

            const got_base = callIntJit4(base_c.addr, .i64, inp);
            if (got_base != ev.ok) {
                std.debug.print(
                    "X86 PRESSURE FAIL ({s}) case={d} seed=0x{x} inp#{d}: eval=0x{x} jit=0x{x}\n",
                    .{ base_prof.name, ci, seed, ii, ev.ok, got_base },
                );
                return error.TestUnexpectedResult;
            }
            if (has_zen3) {
                const got_zen = callIntJit4(zen3_addr, .i64, inp);
                if (got_zen != ev.ok) {
                    std.debug.print(
                        "X86 PRESSURE FAIL (zen3) case={d} seed=0x{x} inp#{d}: eval=0x{x} jit=0x{x}\n",
                        .{ ci, seed, ii, ev.ok, got_zen },
                    );
                    return error.TestUnexpectedResult;
                }
            }
        }
    }
    try testing.expect(total_spills >= 30);
}

// ---------------------------------------------------------------------------
// Test 3: IEEE-754 f32 / f64 Hardware Differential Fuzzer (Baseline + Zen 3)
// ---------------------------------------------------------------------------

test "zest_ssa.arch.x86_64 diff_fuzz: 40 seeded IEEE-754 f32/f64 functions (baseline SSE2 + Zen 3 FMA/F16C/SSE4.1)" {
    if (comptime builtin.cpu.arch != .x86_64 or builtin.os.tag != .linux) return error.SkipZigTest;
    var scratch = std.heap.ArenaAllocator.init(testing.allocator);
    defer scratch.deinit();

    var arena = try JitArena.init(512 * 1024);
    defer arena.deinit();

    const base_fp = makeBaselineProfile(false);
    const base_nofp = makeBaselineProfile(true);
    const has_zen3 = hostSupportsZen3Profile();
    const zen3_fp = makeZen3Profile(false);
    const zen3_nofp = makeZen3Profile(true);

    const f32_quads = [_][4]u64{
        .{ 0x0000_0000, 0x8000_0000, 0x3f80_0000, 0xbf80_0000 }, // +0, -0, +1, -1
        .{ 0x3f00_0000, 0xbf00_0000, 0x3fc0_0000, 0xbfc0_0000 }, // +0.5, -0.5, +1.5, -1.5
        .{ 0x4020_0000, 0xc020_0000, 0x7f80_0000, 0xff80_0000 }, // +2.5, -2.5, +Inf, -Inf
        .{ 0x7fc0_1234, 0x0000_0001, 0x8000_0001, 0x007f_ffff }, // qNaN, +subnorm, -subnorm, max subnorm
        .{ 0x8000_0000, 0x0000_0000, 0x8000_0000, 0x3f00_0000 }, // -0, +0, -0, +0.5
        .{ @as(u32, @bitCast(@as(f32, 65504.0))), @as(u32, @bitCast(@as(f32, -65504.0))), @as(u32, @bitCast(@as(f32, 0.125))), @as(u32, @bitCast(@as(f32, -3.75))) },
    };
    const eps64: f64 = @as(f64, 1.0) / @as(f64, 1 << 27);
    const f64_quads = [_][4]u64{
        .{ 0x0000_0000_0000_0000, 0x8000_0000_0000_0000, 0x3ff0_0000_0000_0000, 0xbff0_0000_0000_0000 },
        .{ 0x3fe0_0000_0000_0000, 0xbfe0_0000_0000_0000, 0x3ff8_0000_0000_0000, 0xbff8_0000_0000_0000 },
        .{ 0x4004_0000_0000_0000, 0xc004_0000_0000_0000, 0x7ff0_0000_0000_0000, 0xfff0_0000_0000_0000 },
        .{ 0x7ff8_0000_1234_5678, 0x0000_0000_0000_0001, 0x8000_0000_0000_0001, 0x000f_ffff_ffff_ffff },
        .{ @bitCast(1.0 + eps64), @bitCast(1.0 - eps64), @bitCast(@as(f64, -1.0)), 0x8000_0000_0000_0000 },
        .{ 0x8000_0000_0000_0000, 0x0000_0000_0000_0000, 0x8000_0000_0000_0000, 0x3fe0_0000_0000_0000 },
    };

    const master_seed: u64 = 0x8664_3003_F000_0001;

    // 20 baseline-compatible FP functions tested on BOTH baseline SSE2 AND Zen 3 (incl. 6 high FP pressure).
    for (0..20) |ci| {
        arena.reset();
        const use_gpa = ci < 2;
        if (!use_gpa) _ = scratch.reset(.retain_capacity);
        const gpa = if (use_gpa) testing.allocator else scratch.allocator();

        const seed = master_seed +% (@as(u64, ci) *% 0x9E37_79B9_7F4A_7C15);
        const ty: ScalarType = if ((ci & 1) == 0) .f32 else .f64;
        const high_p = (ci >= 14);
        const omit_fp = (ci & 2) != 0;

        var f = try buildSeededX86FloatFunc(gpa, seed, ty, false, high_p);
        defer if (use_gpa) f.deinit(gpa);
        try verify_mod.verify(gpa, &f);

        const base_prof = if (omit_fp) &base_nofp else &base_fp;
        const base_c = try compileFuncToJit(gpa, &arena, &f, base_prof);
        if (high_p) try testing.expect(base_c.spill_count > 0);

        var zen3_addr: usize = 0;
        if (has_zen3) {
            const zen_prof = if (omit_fp) &zen3_nofp else &zen3_fp;
            zen3_addr = (try compileFuncToJit(gpa, &arena, &f, zen_prof)).addr;
        }

        const quads = if (ty == .f32) &f32_quads else &f64_quads;
        for (quads, 0..) |inp, ii| {
            const ev = eval_mod.evalSsaFunc(&f, &inp);
            try testing.expect(ev == .ok);

            const got_base = callFloatJit4(base_c.addr, ty, inp);
            if (!floatBitsEq(ty, ev.ok, got_base)) {
                std.debug.print(
                    "X86 FP DIFF FAIL ({s}) case={d} seed=0x{x} ty={s} inp#{d}: eval=0x{x} jit=0x{x}\n",
                    .{ base_prof.name, ci, seed, @tagName(ty), ii, ev.ok, got_base },
                );
                return error.TestUnexpectedResult;
            }
            if (has_zen3) {
                const got_zen = callFloatJit4(zen3_addr, ty, inp);
                if (!floatBitsEq(ty, ev.ok, got_zen)) {
                    std.debug.print(
                        "X86 FP DIFF FAIL (zen3) case={d} seed=0x{x} ty={s} inp#{d}: eval=0x{x} jit=0x{x}\n",
                        .{ ci, seed, @tagName(ty), ii, ev.ok, got_zen },
                    );
                    return error.TestUnexpectedResult;
                }
            }
        }
    }

    // 20 Zen 3 extended FP functions: FMA, fneg(fma), fround_even, ffloor, fceil, ftrunc, f16<->f32 (incl. 6 high FP pressure).
    if (has_zen3) {
        for (0..20) |ci| {
            arena.reset();
            const use_gpa = ci < 2;
            if (!use_gpa) _ = scratch.reset(.retain_capacity);
            const gpa = if (use_gpa) testing.allocator else scratch.allocator();

            const seed = (master_seed ^ 0xF16C_F4A3) +% (@as(u64, ci) *% 0x9E37_79B9_7F4A_7C15);
            const ty: ScalarType = if ((ci & 1) == 0) .f32 else .f64;
            const high_p = (ci >= 14);
            const zen_prof = if ((ci & 2) == 0) &zen3_fp else &zen3_nofp;

            var f = try buildSeededX86FloatFunc(gpa, seed, ty, true, high_p);
            defer if (use_gpa) f.deinit(gpa);
            try verify_mod.verify(gpa, &f);

            const zen_c = try compileFuncToJit(gpa, &arena, &f, zen_prof);
            if (high_p) try testing.expect(zen_c.spill_count > 0);

            const quads = if (ty == .f32) &f32_quads else &f64_quads;
            for (quads, 0..) |inp, ii| {
                const ev = eval_mod.evalSsaFunc(&f, &inp);
                try testing.expect(ev == .ok);
                const got = callFloatJit4(zen_c.addr, ty, inp);
                if (!floatBitsEq(ty, ev.ok, got)) {
                    std.debug.print(
                        "X86 ZEN3 EXT-FP DIFF FAIL case={d} seed=0x{x} ty={s} inp#{d}: eval=0x{x} jit=0x{x}\n",
                        .{ ci, seed, @tagName(ty), ii, ev.ok, got },
                    );
                    return error.TestUnexpectedResult;
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Test 3b: Live Hardware JIT Boundary Torture (i64/u64<->f64, cyclic phi swaps,
//          memcpy dynamic rep_movsq_fast, and inline overlap-safe memmove)
// ---------------------------------------------------------------------------

test "zest_ssa.arch.x86_64 diff_fuzz: live HW boundary torture (i64/u64<->f64, cyclic phi loop, memcpy & overlapping memmove)" {
    if (comptime builtin.cpu.arch != .x86_64 or builtin.os.tag != .linux) return error.SkipZigTest;
    const gpa = testing.allocator;

    var arena = try JitArena.init(256 * 1024);
    defer arena.deinit();

    const profiles = [_]IsaProfile{
        makeBaselineProfile(false),
        makeZen3Profile(true),
    };
    const active: usize = if (hostSupportsZen3Profile()) 2 else 1;

    // 1. u64/i64 <-> f64 exact boundary conversions (2^53 ± 1, 2^63 - 1, 2^63, 2^64 - 1, INT64_MIN, -0.0).
    {
        var fu = Func.init("hw_u64_to_f64", t64);
        defer fu.deinit(gpa);
        fu.abi_cc = .sysv;
        try fu.addRetType(gpa, .i64);
        const bbu = try fu.addBlock(gpa);
        const pu = try fu.addBlockParam(gpa, bbu, .i64);
        const du = try fu.appendInst(gpa, bbu, .int_to_float_u, .f64, .{ .un = .{ .a = pu } });
        const bu = try fu.appendInst(gpa, bbu, .bitcast, .i64, .{ .un = .{ .a = du } });
        _ = try fu.addRet(gpa, bbu, &.{bu});

        var f2u = Func.init("hw_f64_to_u64", t64);
        defer f2u.deinit(gpa);
        f2u.abi_cc = .sysv;
        try f2u.addRetType(gpa, .i64);
        const bb2u = try f2u.addBlock(gpa);
        const p2u = try f2u.addBlockParam(gpa, bb2u, .f64);
        const r2u = try f2u.appendInst(gpa, bb2u, .float_to_int_u, .i64, .{ .un = .{ .a = p2u } });
        _ = try f2u.addRet(gpa, bb2u, &.{r2u});

        const u64_edges = [_]u64{
            0,
            1,
            (@as(u64, 1) << 53) - 1,
            (@as(u64, 1) << 53),
            (@as(u64, 1) << 53) + 1,
            (@as(u64, 1) << 63) - 1,
            (@as(u64, 1) << 63),
            (@as(u64, 1) << 63) + 1,
            std.math.maxInt(u64),
        };
        const f64_u_edges = [_]u64{
            0x0000_0000_0000_0000, // +0.0
            0x8000_0000_0000_0000, // -0.0 -> 0
            @bitCast(@as(f64, (@as(u64, 1) << 53) - 1)),
            @bitCast(@as(f64, @as(u64, 1) << 63)),
            @bitCast(@as(f64, (@as(u64, 1) << 63) + 2048)),
            @bitCast(@as(f64, 18446744073709549568.0)), // largest f64 < 2^64
        };

        for (profiles[0..active]) |*prof| {
            const cu = try compileFuncToJit(gpa, &arena, &fu, prof);
            const fpu: *const fn (u64) callconv(.c) u64 = @ptrFromInt(cu.addr);
            for (u64_edges) |u| {
                const ev = eval_mod.evalSsaFunc(&fu, &.{u});
                try testing.expectEqual(ev.ok, fpu(u));
            }

            const c2u = try compileFuncToJit(gpa, &arena, &f2u, prof);
            const fp2u: *const fn (f64) callconv(.c) u64 = @ptrFromInt(c2u.addr);
            for (f64_u_edges) |fb| {
                const ev = eval_mod.evalSsaFunc(&f2u, &.{fb});
                try testing.expectEqual(ev.ok, fp2u(@bitCast(fb)));
            }
        }
    }

    // 2. Cyclic 3-way parallel block-parameter rotation loop `(a, b, c) -> (b, c, a + b)`!
    {
        var f = Func.init("hw_cyclic_phi3", t64);
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_body = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);

        const n = try f.addBlockParam(gpa, bb0, .i64);
        const a0 = try f.addBlockParam(gpa, bb0, .i64);
        const b0 = try f.addBlockParam(gpa, bb0, .i64);
        const c0 = try f.addBlockParam(gpa, bb0, .i64);
        const zero = try f.addIconst(gpa, bb0, .i64, 0);
        _ = try f.addJmp(gpa, bb0, bb_hdr, &.{ zero, a0, b0, c0 });

        const iv = try f.addBlockParam(gpa, bb_hdr, .i64);
        const a = try f.addBlockParam(gpa, bb_hdr, .i64);
        const b = try f.addBlockParam(gpa, bb_hdr, .i64);
        const c = try f.addBlockParam(gpa, bb_hdr, .i64);
        const cmp = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = iv, .b = n } });
        _ = try f.addBrIf(gpa, bb_hdr, cmp, bb_body, &.{}, bb_exit, &.{ a, b, c });

        const one = try f.addIconst(gpa, bb_body, .i64, 1);
        const next_iv = try f.appendInst(gpa, bb_body, .add, .i64, .{ .bin = .{ .a = iv, .b = one } });
        const ab = try f.appendInst(gpa, bb_body, .add, .i64, .{ .bin = .{ .a = a, .b = b } });
        // True 3-cycle permutation on backedge: a' = b, b' = c, c' = a + b!
        _ = try f.addJmp(gpa, bb_body, bb_hdr, &.{ next_iv, b, c, ab });

        const ea = try f.addBlockParam(gpa, bb_exit, .i64);
        const eb = try f.addBlockParam(gpa, bb_exit, .i64);
        const ec = try f.addBlockParam(gpa, bb_exit, .i64);
        const m1 = try f.appendInst(gpa, bb_exit, .bit_xor, .i64, .{ .bin = .{ .a = ea, .b = eb } });
        const m2 = try f.appendInst(gpa, bb_exit, .add, .i64, .{ .bin = .{ .a = m1, .b = ec } });
        _ = try f.addRet(gpa, bb_exit, &.{m2});

        for (profiles[0..active]) |*prof| {
            const comp = try compileFuncToJit(gpa, &arena, &f, prof);
            for ([_]u64{ 0, 1, 2, 7, 15, 33 }) |trips| {
                const inp = [4]u64{ trips, 0x1111_2222_3333_4444, 0x5555_6666_7777_8888, 0x9999_AAAA_BBBB_CCCC };
                const ev = eval_mod.evalSsaFunc(&f, &inp);
                try testing.expectEqual(ev.ok, callIntJit4(comp.addr, .i64, inp));
            }
        }
    }

    // 3. Live HW dynamic `memcpy` (`rep_movsq_fast`) across ALL sizes {0,1,7,8,15,16,17,31,32,33,64,129,257}.
    {
        var f = Func.init("hw_dyn_memcpy", t64);
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        const bb0 = try f.addBlock(gpa);
        const dst = try f.addBlockParam(gpa, bb0, .ptr);
        const src = try f.addBlockParam(gpa, bb0, .ptr);
        const len = try f.addBlockParam(gpa, bb0, .i64);
        _ = try f.appendInst(gpa, bb0, .memcpy, .void, .{ .mem_op = .{
            .dst = dst,
            .src_or_byte = src,
            .len = len,
            .flags = MemFlags.fromAlign(1),
        } });
        _ = try f.addRet(gpa, bb0, &.{});

        const sizes = [_]usize{ 0, 1, 7, 8, 15, 16, 17, 31, 32, 33, 64, 129, 257 };
        for (profiles[0..active]) |*prof| {
            const comp = try compileFuncToJit(gpa, &arena, &f, prof);
            const fptr: *const fn ([*]u8, [*]const u8, u64) callconv(.c) void = @ptrFromInt(comp.addr);
            for (sizes) |sz| {
                var src_buf: [300]u8 = undefined;
                var dst_buf: [300]u8 = @splat(0xCC);
                var exp_buf: [300]u8 = @splat(0xCC);
                for (0..src_buf.len) |bi| src_buf[bi] = @truncate((bi *% 41 +% 7) ^ 0x5A);
                if (sz > 0) @memcpy(exp_buf[3..][0..sz], src_buf[5..][0..sz]);
                fptr(dst_buf[3..].ptr, src_buf[5..].ptr, sz);
                try testing.expectEqualSlices(u8, &exp_buf, &dst_buf);
            }
        }
    }

    // 4. Live HW overlap-safe inline `memmove` (sizes {0,1,7,8,15,16,17,31,32}) across ALL overlap directions!
    {
        const mm_sizes = [_]usize{ 0, 1, 7, 8, 15, 16, 17, 31, 32 };
        const shifts = [_][2]usize{
            .{ 0, 64 }, // disjoint
            .{ 16, 21 }, // forward overlap (dst < src)
            .{ 21, 16 }, // backward overlap (dst > src)
            .{ 24, 24 }, // identical (dst == src)
        };
        for (mm_sizes) |sz| {
            var f = Func.init("hw_inline_memmove", t64);
            defer f.deinit(gpa);
            f.abi_cc = .sysv;
            const bb0 = try f.addBlock(gpa);
            const dst = try f.addBlockParam(gpa, bb0, .ptr);
            const src = try f.addBlockParam(gpa, bb0, .ptr);
            const c_len = try f.addIconst(gpa, bb0, .i64, sz);
            _ = try f.appendInst(gpa, bb0, .memmove, .void, .{ .mem_op = .{
                .dst = dst,
                .src_or_byte = src,
                .len = c_len,
                .flags = MemFlags.fromAlign(1),
            } });
            _ = try f.addRet(gpa, bb0, &.{});

            for (profiles[0..active]) |*prof| {
                const comp = try compileFuncToJit(gpa, &arena, &f, prof);
                const fptr: *const fn ([*]u8, [*]const u8) callconv(.c) void = @ptrFromInt(comp.addr);
                for (shifts) |sh| {
                    var actual: [128]u8 = undefined;
                    var expected: [128]u8 = undefined;
                    for (0..actual.len) |bi| {
                        const v: u8 = @truncate(bi *% 29 +% 3);
                        actual[bi] = v;
                        expected[bi] = v;
                    }
                    if (sz > 0) @memmove(expected[sh[0]..][0..sz], expected[sh[1]..][0..sz]);
                    fptr(actual[sh[0]..].ptr, actual[sh[1]..].ptr);
                    try testing.expectEqualSlices(u8, &expected, &actual);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Test 4: SysV ABI Callee-Saved Register & RSP Canary Verification
// ---------------------------------------------------------------------------

const CanaryCtx = extern struct {
    fn_ptr: usize,
    args: [4]u64,
    ret_val: u64 = 0,
    saved_out: [6]u64 = @splat(0),
    rsp_before: u64 = 0,
    rsp_after: u64 = 0,
};

const CANARY_RBX: u64 = 0xC001_CAFE_0001_BEEF;
const CANARY_RBP: u64 = 0xC001_CAFE_0002_BEEF;
const CANARY_R12: u64 = 0xC001_CAFE_0003_BEEF;
const CANARY_R13: u64 = 0xC001_CAFE_0004_BEEF;
const CANARY_R14: u64 = 0xC001_CAFE_0005_BEEF;
const CANARY_R15: u64 = 0xC001_CAFE_0006_BEEF;

/// Emits the SysV AMD64 callee-saved canary trampoline into `arena` and returns its entry address.
///
/// Why: Emitting the trampoline directly into our RWX `JitArena` avoids inline-asm /
/// `callconv(.naked)` backend quirks while guaranteeing exact 16-byte stack alignment
/// before `call *%r11`, loading 6 distinctive 64-bit canary patterns into ALL SysV
/// callee-saved GP registers (`rbx`, `rbp`, `r12`..`r15`), capturing their post-call
/// values + `rsp_after` + `rax`, and restoring the caller's registers cleanly.
fn emitSysVCanaryTrampoline(arena: *JitArena) error{JitArenaExhausted}!usize {
    var code: [160]u8 = undefined;
    var n: usize = 0;
    const emit = struct {
        fn bytes(buf: []u8, pos: *usize, bs: []const u8) void {
            @memcpy(buf[pos.*..][0..bs.len], bs);
            pos.* += bs.len;
        }
        fn movabs(buf: []u8, pos: *usize, rex: u8, op: u8, imm: u64) void {
            buf[pos.*] = rex;
            buf[pos.* + 1] = op;
            std.mem.writeInt(u64, buf[pos.* + 2 ..][0..8], imm, .little);
            pos.* += 10;
        }
    };

    // Save caller callee-saved regs + ctx ptr in rdi (7 pushes from rsp%16==8 -> rsp%16==0).
    emit.bytes(&code, &n, &.{ 0x53, 0x55, 0x41, 0x54, 0x41, 0x55, 0x41, 0x56, 0x41, 0x57, 0x57 });
    // mov [rdi + 96], rsp  (ctx.rsp_before)
    emit.bytes(&code, &n, &.{ 0x48, 0x89, 0x67, 96 });
    // Load target fn_ptr -> r11 and SysV args -> rsi, rdx, rcx, rdi
    emit.bytes(&code, &n, &.{ 0x4C, 0x8B, 0x1F }); // mov r11, [rdi]
    emit.bytes(&code, &n, &.{ 0x48, 0x8B, 0x77, 16 }); // mov rsi, [rdi + 16]
    emit.bytes(&code, &n, &.{ 0x48, 0x8B, 0x57, 24 }); // mov rdx, [rdi + 24]
    emit.bytes(&code, &n, &.{ 0x48, 0x8B, 0x4F, 32 }); // mov rcx, [rdi + 32]
    emit.bytes(&code, &n, &.{ 0x48, 0x8B, 0x7F, 8 }); // mov rdi, [rdi + 8]
    // Load 6 distinct 64-bit canaries into rbx, rbp, r12, r13, r14, r15.
    emit.movabs(&code, &n, 0x48, 0xBB, CANARY_RBX);
    emit.movabs(&code, &n, 0x48, 0xBD, CANARY_RBP);
    emit.movabs(&code, &n, 0x49, 0xBC, CANARY_R12);
    emit.movabs(&code, &n, 0x49, 0xBD, CANARY_R13);
    emit.movabs(&code, &n, 0x49, 0xBE, CANARY_R14);
    emit.movabs(&code, &n, 0x49, 0xBF, CANARY_R15);
    // call *r11
    emit.bytes(&code, &n, &.{ 0x41, 0xFF, 0xD3 });
    // Snapshot rsp_after -> r10, reload ctx ptr from [rsp] -> r9
    emit.bytes(&code, &n, &.{ 0x49, 0x89, 0xE2 }); // mov r10, rsp
    emit.bytes(&code, &n, &.{ 0x4C, 0x8B, 0x0C, 0x24 }); // mov r9, [rsp]
    // Store rax, rbx, rbp, r12..r15, rsp_after into ctx
    emit.bytes(&code, &n, &.{ 0x49, 0x89, 0x41, 40 }); // mov [r9 + 40], rax
    emit.bytes(&code, &n, &.{ 0x49, 0x89, 0x59, 48 }); // mov [r9 + 48], rbx
    emit.bytes(&code, &n, &.{ 0x49, 0x89, 0x69, 56 }); // mov [r9 + 56], rbp
    emit.bytes(&code, &n, &.{ 0x4D, 0x89, 0x61, 64 }); // mov [r9 + 64], r12
    emit.bytes(&code, &n, &.{ 0x4D, 0x89, 0x69, 72 }); // mov [r9 + 72], r13
    emit.bytes(&code, &n, &.{ 0x4D, 0x89, 0x71, 80 }); // mov [r9 + 80], r14
    emit.bytes(&code, &n, &.{ 0x4D, 0x89, 0x79, 88 }); // mov [r9 + 88], r15
    emit.bytes(&code, &n, &.{ 0x4D, 0x89, 0x51, 104 }); // mov [r9 + 104], r10
    // Restore caller's registers & return
    emit.bytes(&code, &n, &.{ 0x5F, 0x41, 0x5F, 0x41, 0x5E, 0x41, 0x5D, 0x41, 0x5C, 0x5D, 0x5B, 0xC3 });

    return try arena.appendBytes(code[0..n]);
}

fn verifyCanaryCall(tramp_addr: usize, fn_addr: usize, args: [4]u64, expected_ret: u64) !void {
    const trampoline: *const fn (*CanaryCtx) callconv(.c) void = @ptrFromInt(tramp_addr);
    var ctx: CanaryCtx = .{
        .fn_ptr = fn_addr,
        .args = args,
    };
    trampoline(&ctx);
    try testing.expectEqual(expected_ret, ctx.ret_val);
    try testing.expectEqual(ctx.rsp_before, ctx.rsp_after);
    try testing.expectEqual(CANARY_RBX, ctx.saved_out[0]);
    try testing.expectEqual(CANARY_RBP, ctx.saved_out[1]);
    try testing.expectEqual(CANARY_R12, ctx.saved_out[2]);
    try testing.expectEqual(CANARY_R13, ctx.saved_out[3]);
    try testing.expectEqual(CANARY_R14, ctx.saved_out[4]);
    try testing.expectEqual(CANARY_R15, ctx.saved_out[5]);
}

/// Real C-ABI callee invoked via `call_indirect` inside canary-tested JIT functions.
/// Aggressively trashes caller-saved registers while returning a deterministic mix of its args.
fn clobberingCallee(a: u64, b: u64) callconv(.c) u64 {
    return (a *% 0x9E37_79B9_7F4A_7C15) ^ (b +% 0xDEAD_BEEF_CAFE_BABE);
}

test "zest_ssa.arch.x86_64 diff_fuzz: SysV ABI callee-saved register canary (high-pressure, rbp-unlocked, call-containing, shrink-wrapped)" {
    if (comptime builtin.cpu.arch != .x86_64 or builtin.os.tag != .linux) return error.SkipZigTest;
    const gpa = testing.allocator;
    const sysv_cc: u8 = @intCast(@backingInt(std.builtin.CallingConvention.Tag.x86_64_sysv));

    var arena = try JitArena.init(256 * 1024);
    defer arena.deinit();
    const tramp_addr = try emitSysVCanaryTrampoline(&arena);
    const pinned_cursor = arena.cursor;

    // Self-check: verify trampoline actually detects a deliberate rbx clobber (`xor ebx, ebx; ret`).
    {
        arena.resetTo(pinned_cursor);
        const bad_stub = [_]u8{ 0x31, 0xDB, 0xC3 }; // xor ebx, ebx; ret
        const bad_addr = try arena.appendBytes(&bad_stub);
        const tramp: *const fn (*CanaryCtx) callconv(.c) void = @ptrFromInt(tramp_addr);
        var ctx: CanaryCtx = .{ .fn_ptr = bad_addr, .args = .{ 0, 0, 0, 0 } };
        tramp(&ctx);
        try testing.expectEqual(@as(u64, 0), ctx.saved_out[0]);
        try testing.expectEqual(CANARY_RBP, ctx.saved_out[1]);
        try testing.expectEqual(CANARY_R15, ctx.saved_out[5]);
        try testing.expectEqual(ctx.rsp_before, ctx.rsp_after);
    }

    const profiles_all = [_]IsaProfile{
        makeBaselineProfile(false),
        makeBaselineProfile(true),
        makeZen3Profile(false),
        makeZen3Profile(true),
    };
    const active_count: usize = if (hostSupportsZen3Profile()) 4 else 2;

    // 1. High-pressure 24-live-value spill-heavy function (both framed and `rbp`-unlocked!).
    {
        var f = try buildHighPressureGpFunc(gpa, 0xCAAA_1111_2222_3333);
        defer f.deinit(gpa);
        try verify_mod.verify(gpa, &f);

        for (profiles_all[0..active_count]) |*prof| {
            arena.resetTo(pinned_cursor);
            const c = try compileFuncToJit(gpa, &arena, &f, prof);
            try testing.expect(c.spill_count > 0);
            for (int_corner_quads[0..4]) |inp| {
                const ev = eval_mod.evalSsaFunc(&f, &inp);
                try testing.expect(ev == .ok);
                try verifyCanaryCall(tramp_addr, c.addr, inp, ev.ok);
            }
        }
    }

    // 2. Call-containing function with 12 live values across `call_indirect` (forces ALL 5/6
    //    callee-saved GP regs + stack spills + `rbp`-unlocked save/restore!).
    {
        var f = Func.init("canary_call_live12", t64);
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const fn_p = try f.addBlockParam(gpa, bb0, .ptr);
        const p1 = try f.addBlockParam(gpa, bb0, .i64);
        const p2 = try f.addBlockParam(gpa, bb0, .i64);
        const p3 = try f.addBlockParam(gpa, bb0, .i64);

        var live: [12]InstId = undefined;
        live[0] = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = p1, .b = p2 } });
        live[1] = try f.appendInst(gpa, bb0, .sub, .i64, .{ .bin = .{ .a = p2, .b = p3 } });
        live[2] = try f.appendInst(gpa, bb0, .bit_xor, .i64, .{ .bin = .{ .a = p1, .b = p3 } });
        live[3] = try f.appendInst(gpa, bb0, .mul, .i64, .{ .bin = .{ .a = p1, .b = p2 } });
        for (4..12) |k| {
            live[k] = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = live[k - 4], .b = live[k - 1] } });
        }

        const cargs = try f.addInstList(gpa, &.{ fn_p, p1, p2 });
        var acc = try f.appendInst(gpa, bb0, .call_indirect, .i64, .{
            .call = .{ .sym_kind = .nav, .sym_id = 0, .args = cargs, .cc = sysv_cc },
        });
        for (live) |v| {
            acc = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = acc, .b = v } });
        }
        _ = try f.addRet(gpa, bb0, &.{acc});
        try verify_mod.verify(gpa, &f);

        const callee_addr = @intFromPtr(&clobberingCallee);
        const a1: u64 = 0x1111_2222_3333_4444;
        const a2: u64 = 0x5555_6666_7777_8888;
        const a3: u64 = 0x9999_AAAA_BBBB_CCCC;
        var lv: [12]u64 = undefined;
        lv[0] = a1 +% a2;
        lv[1] = a2 -% a3;
        lv[2] = a1 ^ a3;
        lv[3] = a1 *% a2;
        for (4..12) |k| lv[k] = lv[k - 4] +% lv[k - 1];
        var expected = clobberingCallee(a1, a2);
        for (lv) |v| expected +%= v;

        for (profiles_all[0..active_count]) |*prof| {
            arena.resetTo(pinned_cursor);
            const c = try compileFuncToJit(gpa, &arena, &f, prof);
            try verifyCanaryCall(tramp_addr, c.addr, .{ callee_addr, a1, a2, a3 }, expected);
        }
    }

    // 3. Shrink-wrapped cold-call function (fast path executes ZERO pushes/pops; cold path
    //    saves callee-saved regs, invokes `call_indirect`, restores callee-saved regs, rejoins!).
    {
        var f = Func.init("canary_shrink_wrap", t64);
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const bb_cold = try f.addBlock(gpa);
        const bb_hot = try f.addBlock(gpa);
        f.blockPtr(bb_cold).is_cold = true;

        const flag = try f.addBlockParam(gpa, bb0, .i64);
        const fn_p = try f.addBlockParam(gpa, bb0, .ptr);
        const x = try f.addBlockParam(gpa, bb0, .i64);
        const y = try f.addBlockParam(gpa, bb0, .i64);

        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const take_cold = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = flag, .b = c0 } });
        _ = try f.addBrIf(gpa, bb0, take_cold, bb_cold, &.{}, bb_hot, &.{x});

        const cargs = try f.addInstList(gpa, &.{ fn_p, x, y });
        const cr = try f.appendInst(gpa, bb_cold, .call_indirect, .i64, .{
            .call = .{ .sym_kind = .nav, .sym_id = 0, .args = cargs, .cc = sysv_cc },
        });
        _ = try f.addJmp(gpa, bb_cold, bb_hot, &.{cr});

        const v = try f.addBlockParam(gpa, bb_hot, .i64);
        const out = try f.appendInst(gpa, bb_hot, .add, .i64, .{ .bin = .{ .a = v, .b = y } });
        _ = try f.addRet(gpa, bb_hot, &.{out});
        try verify_mod.verify(gpa, &f);

        const callee_addr = @intFromPtr(&clobberingCallee);
        const xv: u64 = 0x1234_5678_9abc_def0;
        const yv: u64 = 0x0fed_cba9_8765_4321;

        for (profiles_all[0..active_count]) |*prof| {
            arena.resetTo(pinned_cursor);
            const c = try compileFuncToJit(gpa, &arena, &f, prof);
            if (prof.isel_opts.omit_frame_pointer) {
                try testing.expect(c.shrink_wrapped);
            }
            // Fast path (`flag == 0`) AND cold path (`flag == 1`): BOTH must preserve all 6 canaries!
            try verifyCanaryCall(tramp_addr, c.addr, .{ 0, callee_addr, xv, yv }, xv +% yv);
            try verifyCanaryCall(tramp_addr, c.addr, .{ 1, callee_addr, xv, yv }, clobberingCallee(xv, yv) +% yv);
        }
    }
}

test "zest_ssa.arch.x86_64 diff_fuzz: JitArena returns JitArenaExhausted instead of silently wrapping" {
    if (comptime builtin.cpu.arch != .x86_64 or builtin.os.tag != .linux) return error.SkipZigTest;
    var arena = try JitArena.init(std.heap.page_size_min);
    defer arena.deinit();

    const marker = [_]u8{ 0x90, 0xC3 };
    const first_addr = try arena.appendBytes(&marker);
    const pinned = arena.cursor;

    // Fill the remaining capacity with 64-byte chunks until full, verifying overflow fails closed
    // with `error.JitArenaExhausted` and NEVER overwrites the pinned bytes at offset 0.
    const chunk: [64]u8 = @splat(0xCC);
    while (arena.appendBytes(&chunk)) |_| {} else |err| {
        try testing.expectEqual(error.JitArenaExhausted, err);
    }
    try testing.expectEqualSlices(u8, &marker, @as([*]const u8, @ptrFromInt(first_addr))[0..marker.len]);

    // `resetTo(pinned)` reclaims space after the pinned stub while keeping the stub intact.
    arena.resetTo(pinned);
    _ = try arena.appendBytes(&chunk);
    try testing.expectEqualSlices(u8, &marker, @as([*]const u8, @ptrFromInt(first_addr))[0..marker.len]);
}
